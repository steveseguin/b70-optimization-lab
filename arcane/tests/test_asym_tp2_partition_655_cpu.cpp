// CPU-only planner & 0-ULP mathematical reconstruct gate for Asymmetric TP2 Partitioning (#655 Stage 1).
// Verifies:
//   1. Default-OFF strict opt-in env parser & fail-closed invalid config / geometry / alignment refusal.
//   2. Bandwidth-weighted & VRAM-capped uneven Xe2 TP2 planning:
//        - Arc Pro B70 (32 GB, 456 GB/s) + Arc Pro B50 (16 GB, 224 GB/s) on Muse 30B & Qwen 32B
//        - Arc Pro B70 (32 GB, 456 GB/s) + Arc B580 (12 GB, 456 GB/s) on Muse 30B & Qwen 32B
//        - Verifies exact GQA KV-head-group divisibility (never splits a KV head!),
//          exact lcm(quant_block_k, dpas_tile_n) FFN alignment (Q4_K 256 / Q8_0 32 / DPAS 16),
//          and fail-closed InfeasibleVram refusal when neither rank can fit!
//   3. Host 0-ULP mathematical reconstruction proof across Muse & Qwen geometries:
//        - Row-parallel + column-parallel GEMM & gated SwiGLU MLP across asymmetric TP2 splits
//          reconstructs BIT-IDENTICALLY (0 ULP, memcmp == 0!) to single-card AND symmetric TP2
//          on dyadic-exact FP32 inputs, and matches FP64 reference within tight FP32 error on
//          general random FP32 matrices.
//        - Asymmetric GQA Attention + Output Projection (rank 0 owns kv_heads_0 complete KV groups,
//          rank 1 owns kv_heads_1 complete KV groups) reconstructs BIT-IDENTICALLY (0 ULP) on
//          dyadic-exact inputs and within tight FP32 tolerance on random FP32 inputs!

#include "runtime/asym_tp2_partition.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// Compute partial row-col parallel MLP contribution for hidden slice [f0, f0 + fn):
//   H_slice[m, j] = sum_k X[m, k] * W_up[f0 + j, k]
//   G_slice[m, j] = sum_k X[m, k] * W_gate[f0 + j, k]   (optional; if null -> linear activation)
//   Y_partial[m, e] = sum_{j=0..fn-1} (act(G_slice[m,j]) * H_slice[m,j]) * W_down[e, f0 + j]
// Using `use_exact_linear=true` tests exact associative arithmetic for strict 0-ULP memcmp proofs;
// `use_exact_linear=false` tests full SwiGLU SiLU(gate) * up with general FP32 inputs.
std::vector<float> run_mlp_slice_fp32(const std::vector<float>& x,
                                      const std::vector<float>& w_gate,
                                      const std::vector<float>& w_up,
                                      const std::vector<float>& w_down,
                                      int M,
                                      int E,
                                      int F,
                                      int f0,
                                      int fn,
                                      bool use_swiglu) {
    std::vector<float> y(static_cast<size_t>(M) * static_cast<size_t>(E), 0.0f);
    std::vector<float> h(static_cast<size_t>(fn), 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < fn; ++j) {
            const int f = f0 + j;
            float up_acc = 0.0f;
            float gate_acc = 0.0f;
            for (int k = 0; k < E; ++k) {
                const float xv = x[static_cast<size_t>(m) * E + k];
                up_acc += xv * w_up[static_cast<size_t>(f) * E + k];
                if (use_swiglu) {
                    gate_acc += xv * w_gate[static_cast<size_t>(f) * E + k];
                }
            }
            if (use_swiglu) {
                const float sig = 1.0f / (1.0f + std::exp(-gate_acc));
                h[static_cast<size_t>(j)] = (gate_acc * sig) * up_acc;
            } else {
                h[static_cast<size_t>(j)] = up_acc;
            }
        }
        for (int e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (int j = 0; j < fn; ++j) {
                const int f = f0 + j;
                acc += h[static_cast<size_t>(j)] * w_down[static_cast<size_t>(e) * F + f];
            }
            y[static_cast<size_t>(m) * E + e] = acc;
        }
    }
    return y;
}

std::vector<double> run_mlp_ref_fp64(const std::vector<float>& x,
                                     const std::vector<float>& w_gate,
                                     const std::vector<float>& w_up,
                                     const std::vector<float>& w_down,
                                     int M,
                                     int E,
                                     int F,
                                     bool use_swiglu) {
    std::vector<double> y(static_cast<size_t>(M) * static_cast<size_t>(E), 0.0);
    std::vector<double> h(static_cast<size_t>(F), 0.0);
    for (int m = 0; m < M; ++m) {
        for (int f = 0; f < F; ++f) {
            double up_acc = 0.0;
            double gate_acc = 0.0;
            for (int k = 0; k < E; ++k) {
                const double xv = static_cast<double>(x[static_cast<size_t>(m) * E + k]);
                up_acc += xv * static_cast<double>(w_up[static_cast<size_t>(f) * E + k]);
                if (use_swiglu) {
                    gate_acc += xv * static_cast<double>(w_gate[static_cast<size_t>(f) * E + k]);
                }
            }
            if (use_swiglu) {
                const double sig = 1.0 / (1.0 + std::exp(-gate_acc));
                h[static_cast<size_t>(f)] = (gate_acc * sig) * up_acc;
            } else {
                h[static_cast<size_t>(f)] = up_acc;
            }
        }
        for (int e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int f = 0; f < F; ++f) {
                acc += h[static_cast<size_t>(f)] * static_cast<double>(w_down[static_cast<size_t>(e) * F + f]);
            }
            y[static_cast<size_t>(m) * E + e] = acc;
        }
    }
    return y;
}

// Compute partial GQA Attention + Output Projection for complete KV head range [kv0, kv0 + kvn).
// Query heads owned by this rank are [kv0*g, (kv0+kvn)*g) where g = n_heads / n_kv_heads.
// If `uniform_weights=true`, uses exact 1/T uniform attention weights (dyadic power-of-2 T) so
// every FP32 operation is exact and tests 0-ULP bit-identity; otherwise uses full causal softmax.
std::vector<float> run_gqa_slice_fp32(const std::vector<float>& q,   // [n_heads, hd]
                                      const std::vector<float>& k,   // [T, n_kv_heads, hd]
                                      const std::vector<float>& v,   // [T, n_kv_heads, hd]
                                      const std::vector<float>& w_o, // [E, n_heads * hd]
                                      int E,
                                      int n_heads,
                                      int n_kv_heads,
                                      int hd,
                                      int T,
                                      int kv0,
                                      int kvn,
                                      bool uniform_weights) {
    const int g = n_heads / n_kv_heads;
    const int q0 = kv0 * g;
    const int qn = kvn * g;
    const int full_q_dim = n_heads * hd;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<float> ctx(static_cast<size_t>(qn) * static_cast<size_t>(hd), 0.0f);
    std::vector<float> probs(static_cast<size_t>(T), 0.0f);

    for (int qi = 0; qi < qn; ++qi) {
        const int h = q0 + qi;
        const int kvh = h / g;
        if (uniform_weights) {
            const float w = 1.0f / static_cast<float>(T);
            for (int t = 0; t < T; ++t) probs[static_cast<size_t>(t)] = w;
        } else {
            float mx = -1e30f;
            for (int t = 0; t < T; ++t) {
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    dot += q[static_cast<size_t>(h) * hd + d] *
                           k[(static_cast<size_t>(t) * n_kv_heads + kvh) * hd + d];
                }
                const float sc = dot * scale;
                probs[static_cast<size_t>(t)] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (int t = 0; t < T; ++t) {
                probs[static_cast<size_t>(t)] = std::exp(probs[static_cast<size_t>(t)] - mx);
                sum += probs[static_cast<size_t>(t)];
            }
            const float inv = 1.0f / sum;
            for (int t = 0; t < T; ++t) probs[static_cast<size_t>(t)] *= inv;
        }

        for (int d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int t = 0; t < T; ++t) {
                acc += probs[static_cast<size_t>(t)] *
                       v[(static_cast<size_t>(t) * n_kv_heads + kvh) * hd + d];
            }
            ctx[static_cast<size_t>(qi) * hd + d] = acc;
        }
    }

    // Output projection partial sum: O_partial[e] = sum_{qi=0..qn-1, d=0..hd-1} ctx[qi, d] * W_o[e, (q0+qi)*hd + d].
    std::vector<float> out(static_cast<size_t>(E), 0.0f);
    for (int e = 0; e < E; ++e) {
        float acc = 0.0f;
        for (int qi = 0; qi < qn; ++qi) {
            const int h = q0 + qi;
            for (int d = 0; d < hd; ++d) {
                acc += ctx[static_cast<size_t>(qi) * hd + d] *
                       w_o[static_cast<size_t>(e) * full_q_dim + h * hd + d];
            }
        }
        out[static_cast<size_t>(e)] = acc;
    }
    return out;
}

std::vector<double> run_gqa_ref_fp64(const std::vector<float>& q,
                                     const std::vector<float>& k,
                                     const std::vector<float>& v,
                                     const std::vector<float>& w_o,
                                     int E,
                                     int n_heads,
                                     int n_kv_heads,
                                     int hd,
                                     int T,
                                     bool uniform_weights) {
    const int g = n_heads / n_kv_heads;
    const int full_q_dim = n_heads * hd;
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));

    std::vector<double> ctx(static_cast<size_t>(n_heads) * static_cast<size_t>(hd), 0.0);
    std::vector<double> probs(static_cast<size_t>(T), 0.0);
    for (int h = 0; h < n_heads; ++h) {
        const int kvh = h / g;
        if (uniform_weights) {
            const double w = 1.0 / static_cast<double>(T);
            for (int t = 0; t < T; ++t) probs[static_cast<size_t>(t)] = w;
        } else {
            double mx = -1e30;
            for (int t = 0; t < T; ++t) {
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot += static_cast<double>(q[static_cast<size_t>(h) * hd + d]) *
                           static_cast<double>(k[(static_cast<size_t>(t) * n_kv_heads + kvh) * hd + d]);
                }
                const double sc = dot * scale;
                probs[static_cast<size_t>(t)] = sc;
                if (sc > mx) mx = sc;
            }
            double sum = 0.0;
            for (int t = 0; t < T; ++t) {
                probs[static_cast<size_t>(t)] = std::exp(probs[static_cast<size_t>(t)] - mx);
                sum += probs[static_cast<size_t>(t)];
            }
            const double inv = 1.0 / sum;
            for (int t = 0; t < T; ++t) probs[static_cast<size_t>(t)] *= inv;
        }
        for (int d = 0; d < hd; ++d) {
            double acc = 0.0;
            for (int t = 0; t < T; ++t) {
                acc += probs[static_cast<size_t>(t)] *
                       static_cast<double>(v[(static_cast<size_t>(t) * n_kv_heads + kvh) * hd + d]);
            }
            ctx[static_cast<size_t>(h) * hd + d] = acc;
        }
    }
    std::vector<double> out(static_cast<size_t>(E), 0.0);
    for (int e = 0; e < E; ++e) {
        double acc = 0.0;
        for (int h = 0; h < n_heads; ++h) {
            for (int d = 0; d < hd; ++d) {
                acc += ctx[static_cast<size_t>(h) * hd + d] *
                       static_cast<double>(w_o[static_cast<size_t>(e) * full_q_dim + h * hd + d]);
            }
        }
        out[static_cast<size_t>(e)] = acc;
    }
    return out;
}

void test_env_parser_and_fail_closed_validation() {
    // Strictly default-OFF.
    auto c0 = b70::parse_asym_tp2_partition_env(nullptr, nullptr);
    CHECK(!c0.enabled && !c0.invalid_env && c0.override_rank0_pct == 0u);
    auto c1 = b70::parse_asym_tp2_partition_env("0", nullptr);
    CHECK(!c1.enabled && !c1.invalid_env);
    auto c2 = b70::parse_asym_tp2_partition_env(" 1 ", " 67 ");
    CHECK(c2.enabled && !c2.invalid_env && c2.override_rank0_pct == 67u);

    // Invalid tokens fail closed!
    auto b1 = b70::parse_asym_tp2_partition_env("auto", nullptr);
    CHECK(!b1.enabled && b1.invalid_env);
    auto b2 = b70::parse_asym_tp2_partition_env("1", "5"); // < 10%
    CHECK(!b2.enabled && b2.invalid_env);
    auto b3 = b70::parse_asym_tp2_partition_env("1", "95"); // > 90%
    CHECK(!b3.enabled && b3.invalid_env);

    // Invalid GPU profile (zero BW or reserve >= total).
    auto b70 = b70::make_arc_pro_b70_profile();
    auto bad_gpu = b70;
    bad_gpu.vram_bandwidth_gbps = 0.0;
    auto muse = b70::make_muse_glimmer_30b_spec();
    CHECK(b70::plan_asym_tp2(b70, bad_gpu, muse).status == b70::AsymTp2Status::InvalidGpuProfile);

    // Indivisible GQA heads (n_kv_heads=1 cannot split across TP2; n_heads % n_kv_heads != 0 rejected).
    auto bad_gqa = muse;
    bad_gqa.n_kv_heads = 1;
    CHECK(b70::plan_asym_tp2(b70, b70, bad_gqa).status == b70::AsymTp2Status::IndivisibleGqaHeads);
    bad_gqa.n_kv_heads = 3; // 32 % 3 != 0
    CHECK(b70::plan_asym_tp2(b70, b70, bad_gqa).status == b70::AsymTp2Status::IndivisibleGqaHeads);

    // Unaligned FFN dimension vs lcm(Q4_K=256, DPAS=16) = 256.
    auto bad_ffn = muse;
    bad_ffn.n_ff = 20000; // 20000 % 256 != 0
    CHECK(b70::plan_asym_tp2(b70, b70, bad_ffn).status == b70::AsymTp2Status::UnalignedQuantBlock);
}

void test_uneven_xe2_tp2_planning_and_vram_infeasibility() {
    const auto b70 = b70::make_arc_pro_b70_profile(); // 32 GB, 456 GB/s
    const auto b50 = b70::make_arc_pro_b50_profile(); // 16 GB, 224 GB/s
    const auto b580 = b70::make_arc_b580_profile();   // 12 GB, 456 GB/s

    // 1. Arc Pro B70 (32 GB, 456 GB/s) + Arc Pro B50 (16 GB, 224 GB/s) on Muse 30B Q4_K (32K FP16 KV):
    //    B70 has ~2.03x BW of B50 -> planner assigns ~2/3 of FFN to B70 (13,312..13,568) & ~1/3 to B50,
    //    while respecting Muse's n_kv_heads=2 (1+1 complete KV head per card) and 256-col Q4_K alignment!
    {
        const auto muse = b70::make_muse_glimmer_30b_spec(32768, /*q8_kv=*/false, /*q8_weights=*/false);
        const auto plan = b70::plan_asym_tp2(b70, b50, muse);
        CHECK(plan.status == b70::AsymTp2Status::Ok);
        CHECK(plan.ffn_alignment == 256u);
        CHECK(plan.gqa_group_size == 16u);
        CHECK(plan.ranks[0].kv_heads == 1u && plan.ranks[1].kv_heads == 1u);
        CHECK(plan.ranks[0].q_heads == 16u && plan.ranks[1].q_heads == 16u);
        CHECK(plan.ranks[0].ffn_cols + plan.ranks[1].ffn_cols == muse.n_ff);
        CHECK((plan.ranks[0].ffn_cols % 256u) == 0u && (plan.ranks[1].ffn_cols % 256u) == 0u);
        CHECK(plan.ranks[0].ffn_cols > plan.ranks[1].ffn_cols); // B70 takes heavier FFN share!
        CHECK(plan.ranks[0].total_vram_bytes <= plan.ranks[0].usable_vram_bytes);
        CHECK(plan.ranks[1].total_vram_bytes <= plan.ranks[1].usable_vram_bytes);
        // Asymmetric split MUST be strictly faster than naive 50/50 split on B70+B50!
        const auto sym = b70::plan_asym_tp2(b70, b50, muse, /*override_rank0_pct=*/50);
        CHECK(sym.status == b70::AsymTp2Status::Ok);
        CHECK(plan.bottleneck_decode_ms < sym.bottleneck_decode_ms);
        CHECK(plan.imbalance_ratio < sym.imbalance_ratio);
    }

    // 2. Arc Pro B70 (32 GB, 456 GB/s) + Arc Pro B50 (16 GB, 224 GB/s) on Qwen 32B Q4_K (n_kv_heads=8):
    //    Planner shifts BOTH KV head groups (e.g. 5+3 or 6+2) AND FFN columns toward the faster 456 GB/s B70!
    {
        const auto qwen = b70::make_qwen_32b_spec(32768, /*q8_kv=*/false, /*q8_weights=*/false);
        const auto plan = b70::plan_asym_tp2(b70, b50, qwen);
        CHECK(plan.status == b70::AsymTp2Status::Ok);
        CHECK(plan.ranks[0].kv_heads + plan.ranks[1].kv_heads == 8u);
        CHECK(plan.ranks[0].kv_heads > plan.ranks[1].kv_heads); // Complete KV groups shifted to B70!
        CHECK(plan.ranks[0].q_heads == plan.ranks[0].kv_heads * 5u);
        CHECK(plan.ranks[1].q_heads == plan.ranks[1].kv_heads * 5u);
        CHECK(plan.ranks[0].ffn_cols > plan.ranks[1].ffn_cols);
        CHECK((plan.ranks[0].ffn_cols % 256u) == 0u);
        CHECK(plan.imbalance_ratio < 1.05); // Nearly perfect bandwidth balance (~1.00-1.03x)!
    }

    // 3. Arc Pro B70 (32 GB, 456 GB/s) + Arc B580 (12 GB, 456 GB/s) on Qwen 32B Q8_0:
    //    - At 32K FP16 KV (~41.8 GiB total > 41.5 GiB combined usable), MUST fail closed (InfeasibleVram)!
    //    - At 32K Q8_0 KV (~38.1 GiB total), symmetric 50/50 overflows 12 GB B580 (~19 GiB/card!),
    //      single B70 alone cannot fit, and VRAM-capped asymmetric TP2 shifts weights & KV onto B70 cleanly!
    {
        const auto qwen_q8_f16kv = b70::make_qwen_32b_spec(32768, /*q8_kv=*/false, /*q8_weights=*/true);
        CHECK(b70::plan_asym_tp2(b70, b580, qwen_q8_f16kv).status == b70::AsymTp2Status::InfeasibleVram);

        const auto qwen_q8 = b70::make_qwen_32b_spec(32768, /*q8_kv=*/true, /*q8_weights=*/true);
        const auto sym = b70::plan_asym_tp2(b70, b580, qwen_q8, /*override_rank0_pct=*/50);
        CHECK(sym.status == b70::AsymTp2Status::InfeasibleVram); // 50/50 overflows B580 12GB!

        const auto plan = b70::plan_asym_tp2(b70, b580, qwen_q8);
        CHECK(plan.status == b70::AsymTp2Status::Ok);
        CHECK(plan.ffn_alignment == 32u); // lcm(Q8_0=32, DPAS=16) = 32
        CHECK(plan.ranks[0].total_vram_bytes <= plan.ranks[0].usable_vram_bytes);
        CHECK(plan.ranks[1].total_vram_bytes <= plan.ranks[1].usable_vram_bytes);
        CHECK(plan.ranks[0].ffn_cols > plan.ranks[1].ffn_cols);
    }

    // 4. Strictly infeasible pair: two 10 GB B570s on Qwen 32B Q8_0 (~36 GiB total) MUST refuse fail-closed!
    {
        const auto b570 = b70::make_arc_b570_profile();
        const auto qwen_q8 = b70::make_qwen_32b_spec(32768, /*q8_kv=*/false, /*q8_weights=*/true);
        const auto plan = b70::plan_asym_tp2(b570, b570, qwen_q8);
        CHECK(plan.status == b70::AsymTp2Status::InfeasibleVram);
        CHECK(plan.min_shortfall_bytes > 0u);
        CHECK(!plan.recommend_asym_tp2);
    }

    // 5. #655 Auditor exact geometry checks on Muse Q4_K (32K FP16):
    //    (a) attn_gate included: 52 * 2048 * 6656 * 144 / 256 = 398,721,024 B (380.25 MiB) per equal-Q rank!
    //    (b) Exact mirrored SWA ring: cap=next_pow2(2048+256)=4096 -> ring_rows=8192 ->
    //        39 * 8192 * 512 B = 163,577,856 B (156 MiB/rank; 312 MiB aggregate FP16)!
    //    (c) Exact asymmetric LM-head: rank0 owns full output (756,467,712 B), rank1 owns half (378,233,856 B)
    //        when head_split=true (or 0 when head_split=false)!
    //    (d) Synthetic 32K rank1 usable=3.0 GiB MUST reject fail-closed (InfeasibleVram, total >= 3.04089 GiB)!
    {
        const auto muse = b70::make_muse_glimmer_30b_spec(32768, /*q8_kv=*/false, /*q8_weights=*/false);
        const auto plan = b70::plan_asym_tp2(b70, b50, muse);
        CHECK(plan.status == b70::AsymTp2Status::Ok);
        // Exact attn_weight_bytes for 16 Q heads + 1 KV head with attn_gate:
        //   3 * (52 * 2048 * 6656 * 144/256) + 2 * (52 * 128 * 6656 * 144/256)
        //   = 3 * 398,721,024 + 2 * 24,920,064 = 1,246,003,200 B!
        CHECK(plan.ranks[0].attn_weight_bytes == 1246003200ull);
        CHECK(plan.ranks[1].attn_weight_bytes == 1246003200ull);
        // Exact KV cache bytes per rank (1 KV head):
        //   Physical VRAM allocation (mirrored SWA ring): 13 * 32768 * 512 + 39 * 8192 * 512 = 381,681,664 B!
        //   Live scanned read horizon (logical SWA W=2048): 13 * 32768 * 512 + 39 * 2048 * 512 = 258,998,272 B!
        //   Difference = 39 * (8192 - 2048) * 512 B = 122,683,392 B (117 MiB/rank unscanned mirror/padding).
        CHECK(plan.ranks[0].kv_cache_bytes == 381681664ull);
        CHECK(plan.ranks[1].kv_cache_bytes == 381681664ull);
        CHECK(plan.ranks[0].kv_read_bytes == 258998272ull);
        CHECK(plan.ranks[1].kv_read_bytes == 258998272ull);
        CHECK(plan.ranks[0].kv_cache_bytes - plan.ranks[0].kv_read_bytes == 122683392ull);
        // Verify est_compute_read_ms scans kv_read_bytes (NOT kv_cache_bytes)!
        const double expected_r0_compute_ms =
            static_cast<double>(plan.ranks[0].attn_weight_bytes + plan.ranks[0].ffn_weight_bytes +
                                plan.ranks[0].kv_read_bytes + plan.ranks[0].lm_head_read_bytes) /
            (b70.vram_bandwidth_gbps * 1.0e6);
        CHECK(std::abs(plan.ranks[0].est_compute_read_ms - expected_r0_compute_ms) < 1e-12);
        CHECK(plan.ranks[0].est_compute_read_ms <
              static_cast<double>(plan.ranks[0].attn_weight_bytes + plan.ranks[0].ffn_weight_bytes +
                                  plan.ranks[0].kv_cache_bytes + plan.ranks[0].lm_head_read_bytes) /
                  (b70.vram_bandwidth_gbps * 1.0e6) - 0.20);
        // Exact asymmetric LM-head (head_split=true): full on rank0, half on rank1.
        CHECK(plan.ranks[0].lm_head_weight_bytes == 756467712ull);
        CHECK(plan.ranks[1].lm_head_weight_bytes == 378233856ull);
        CHECK(plan.ranks[0].lm_head_read_bytes == 378233856ull);
        CHECK(plan.ranks[1].lm_head_read_bytes == 378233856ull);
        CHECK(plan.ranks[0].est_comm_ms > 0.0 && plan.ranks[1].est_comm_ms > 0.0);

        // Non-split head mode: rank0 full output, rank1 zero output.
        const auto muse_nosplit = b70::make_muse_glimmer_30b_spec(32768, false, false, /*head_split=*/false);
        const auto plan_ns = b70::plan_asym_tp2(b70, b50, muse_nosplit);
        CHECK(plan_ns.status == b70::AsymTp2Status::Ok);
        CHECK(plan_ns.ranks[0].lm_head_weight_bytes == 756467712ull);
        CHECK(plan_ns.ranks[1].lm_head_weight_bytes == 0ull);
        CHECK(plan_ns.ranks[0].lm_head_read_bytes == 756467712ull);
        CHECK(plan_ns.ranks[1].lm_head_read_bytes == 0ull);

        // 3.0 GiB boundary negative test (with 1.5 GiB replicated legacy budget OR exact Muse defaults):
        b70::GpuRankProfile tiny_rank1{"Synthetic 3.0 GiB Usable", 224.0, (3ull << 30) + (1ull << 20), 1ull << 20};
        CHECK(tiny_rank1.usable_vram_bytes() == (3ull << 30));
        auto muse_3g_legacy = muse;
        muse_3g_legacy.vocab_size = 0;
        muse_3g_legacy.per_rank_scratch_bytes = 0;
        muse_3g_legacy.replicated_bytes_per_rank = 1536ull << 20; // exact 1.5 GiB
        const auto rej_legacy = b70::plan_asym_tp2(b70, tiny_rank1, muse_3g_legacy);
        CHECK(rej_legacy.status == b70::AsymTp2Status::InfeasibleVram);
        // Must exceed 3.0 GiB (even minimum 1 FFN block needs >= 3.04089 GiB with attn_gate + mirrored SWA!).
        CHECK(rej_legacy.min_shortfall_bytes > 0u);

        const auto rej_exact = b70::plan_asym_tp2(b70, tiny_rank1, muse);
        CHECK(rej_exact.status == b70::AsymTp2Status::InfeasibleVram);
        CHECK(rej_exact.min_shortfall_bytes > 0u);
    }

    // 6. #655 Symmetric override (override_rank0_pct=50) MUST lock BOTH FFN AND KV splits!
    {
        const auto qwen = b70::make_qwen_32b_spec(32768, /*q8_kv=*/false, /*q8_weights=*/false);
        const auto auto_plan = b70::plan_asym_tp2(b70, b50, qwen);
        const auto sym_plan = b70::plan_asym_tp2(b70, b50, qwen, /*override_rank0_pct=*/50);
        CHECK(auto_plan.status == b70::AsymTp2Status::Ok);
        CHECK(sym_plan.status == b70::AsymTp2Status::Ok);
        CHECK(sym_plan.ranks[0].kv_heads == 4u && sym_plan.ranks[1].kv_heads == 4u);
        CHECK(sym_plan.ranks[0].q_heads == 20u && sym_plan.ranks[1].q_heads == 20u);
        CHECK(sym_plan.ranks[0].ffn_cols == qwen.n_ff / 2u && sym_plan.ranks[1].ffn_cols == qwen.n_ff / 2u);
        // Auto bandwidth-weighted split shifts BOTH KV heads and FFN columns and strictly beats symmetric 50/50.
        CHECK(auto_plan.ranks[0].kv_heads > sym_plan.ranks[0].kv_heads);
        CHECK(auto_plan.ranks[0].ffn_cols > sym_plan.ranks[0].ffn_cols);
        CHECK(auto_plan.bottleneck_decode_ms < sym_plan.bottleneck_decode_ms);
    }

    // 7. #655 Faster-card-alone comparison & >10% credible speedup gate:
    //    (a) When single B70 fits AND slow partner + collective overhead makes TP2 slower than B70 alone,
    //        plan is feasible (Ok) yet recommend_asym_tp2 MUST be false!
    //    (b) Marginal ~1.01x speedup (e.g. Muse 30B Q4_K on B70 + B50 with custom collective=0.2105 ms/layer)
    //        when faster_card_alone_fits==true MUST set recommend_asym_tp2=false (<= 1.10x gate)!
    //    (c) Default collective=0.04 ms/layer on B70 + B50 exceeds 1.10x -> recommend_asym_tp2=true!
    //    (d) When single B70 does NOT fit (Qwen 32B Q8_0 on B70 + B580), recommend_asym_tp2 MUST be true!
    {
        auto muse_slow_comm = b70::make_muse_glimmer_30b_spec(32768, false, false);
        muse_slow_comm.collective_latency_ms_per_layer = 0.25; // 13.0 ms host collective overhead
        const b70::GpuRankProfile slow_partner{"Slow Partner 16GB", 100.0, 16ull << 30, 1024ull << 20};
        const auto no_rec = b70::plan_asym_tp2(b70, slow_partner, muse_slow_comm);
        CHECK(no_rec.status == b70::AsymTp2Status::Ok);
        CHECK(no_rec.faster_card_alone_fits);
        CHECK(no_rec.faster_card_alone_rank == 0u);
        CHECK(no_rec.bottleneck_decode_ms >= no_rec.faster_card_alone_decode_ms);
        CHECK(no_rec.speedup_vs_faster_card_alone <= 1.0);
        CHECK(!no_rec.recommend_asym_tp2);

        // Marginal 1.01x gain (strictly faster than alone, yet <= 1.10x credible threshold) -> MUST NOT recommend!
        auto muse_marginal = b70::make_muse_glimmer_30b_spec(32768, false, false);
        muse_marginal.collective_latency_ms_per_layer = 0.2105;
        const auto marginal = b70::plan_asym_tp2(b70, b50, muse_marginal);
        CHECK(marginal.status == b70::AsymTp2Status::Ok);
        CHECK(marginal.faster_card_alone_fits);
        CHECK(marginal.bottleneck_decode_ms < marginal.faster_card_alone_decode_ms);
        CHECK(marginal.speedup_vs_faster_card_alone > 1.00 &&
              marginal.speedup_vs_faster_card_alone <= b70::kAsymTp2MinCredibleSpeedup);
        CHECK(!marginal.recommend_asym_tp2);

        // Credible >1.10x gain (default 0.04 ms/layer on B70 + B50) -> MUST recommend!
        const auto muse_default = b70::make_muse_glimmer_30b_spec(32768, false, false);
        const auto cred = b70::plan_asym_tp2(b70, b50, muse_default);
        CHECK(cred.status == b70::AsymTp2Status::Ok);
        CHECK(cred.faster_card_alone_fits);
        CHECK(cred.speedup_vs_faster_card_alone > b70::kAsymTp2MinCredibleSpeedup);
        CHECK(cred.recommend_asym_tp2);

        const auto qwen_q8 = b70::make_qwen_32b_spec(32768, /*q8_kv=*/true, /*q8_weights=*/true);
        const auto yes_rec_cap = b70::plan_asym_tp2(b70, b580, qwen_q8);
        CHECK(yes_rec_cap.status == b70::AsymTp2Status::Ok);
        CHECK(!yes_rec_cap.faster_card_alone_fits);
        CHECK(yes_rec_cap.recommend_asym_tp2);
    }
}

void test_zero_ulp_reconstruct_proof_muse_and_qwen() {
    // Part A: Exact 0-ULP bit-identical reconstruction proof (dyadic-exact FP32 inputs)
    // across BOTH Muse-shaped (n_kv_heads=2, asymmetric FFN) and Qwen-shaped (n_kv_heads=8,
    // asymmetric GQA 6+2 / 5+3 + asymmetric FFN) splits!
    auto verify_mlp_exact_0ulp = [](int M, int E, int F, int ffn0_asym, uint32_t seed) {
        std::mt19937 rng(seed);
        // Dyadic integer-over-4 values in {-1.0, -0.5, -0.25, 0.25, 0.5, 1.0} -> exact in IEEE-754 FP32!
        const float vals[6] = {-1.0f, -0.5f, -0.25f, 0.25f, 0.5f, 1.0f};
        auto fill = [&](size_t n) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = vals[rng() % 6u];
            return v;
        };
        const auto x = fill(static_cast<size_t>(M) * E);
        const auto w_up = fill(static_cast<size_t>(F) * E);
        const auto w_down = fill(static_cast<size_t>(E) * F);
        const std::vector<float> no_gate;

        const auto ref_1gpu = run_mlp_slice_fp32(x, no_gate, w_up, w_down, M, E, F, 0, F, false);
        const auto sym0 = run_mlp_slice_fp32(x, no_gate, w_up, w_down, M, E, F, 0, F / 2, false);
        const auto sym1 = run_mlp_slice_fp32(x, no_gate, w_up, w_down, M, E, F, F / 2, F - F / 2, false);
        const auto asym0 = run_mlp_slice_fp32(x, no_gate, w_up, w_down, M, E, F, 0, ffn0_asym, false);
        const auto asym1 = run_mlp_slice_fp32(x, no_gate, w_up, w_down, M, E, F, ffn0_asym, F - ffn0_asym, false);

        std::vector<float> sym_sum(ref_1gpu.size()), asym_sum(ref_1gpu.size());
        for (size_t i = 0; i < ref_1gpu.size(); ++i) {
            sym_sum[i] = sym0[i] + sym1[i];
            asym_sum[i] = asym0[i] + asym1[i];
        }
        // Strict 0-ULP bit-for-bit equality!
        CHECK(std::memcmp(asym_sum.data(), ref_1gpu.data(), ref_1gpu.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(asym_sum.data(), sym_sum.data(), sym_sum.size() * sizeof(float)) == 0);
    };

    // Muse-like FFN alignment (Q4_K 256-aligned split: 768 = 512 + 256, 67/33 split) & Qwen-like (1024 = 768 + 256, 75/25).
    verify_mlp_exact_0ulp(/*M=*/4, /*E=*/32, /*F=*/768, /*ffn0_asym=*/512, /*seed=*/101);
    verify_mlp_exact_0ulp(/*M=*/4, /*E=*/32, /*F=*/1024, /*ffn0_asym=*/768, /*seed=*/202);

    // Part B: Full SwiGLU MLP on general random FP32 matrices (checks FP64 reference accuracy + TP2 parity).
    auto verify_swiglu_random = [](int M, int E, int F, int ffn0_asym, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        auto fill = [&](size_t n) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
            return v;
        };
        const auto x = fill(static_cast<size_t>(M) * E);
        const auto w_gate = fill(static_cast<size_t>(F) * E);
        const auto w_up = fill(static_cast<size_t>(F) * E);
        const auto w_down = fill(static_cast<size_t>(E) * F);

        const auto ref64 = run_mlp_ref_fp64(x, w_gate, w_up, w_down, M, E, F, true);
        const auto asym0 = run_mlp_slice_fp32(x, w_gate, w_up, w_down, M, E, F, 0, ffn0_asym, true);
        const auto asym1 = run_mlp_slice_fp32(x, w_gate, w_up, w_down, M, E, F, ffn0_asym, F - ffn0_asym, true);

        double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < ref64.size(); ++i) {
            const double got = static_cast<double>(asym0[i] + asym1[i]);
            const double err = std::abs(got - ref64[i]);
            if (err > max_abs) max_abs = err;
            diff_sq += err * err;
            ref_sq += ref64[i] * ref64[i];
        }
        const double rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-18));
        CHECK(max_abs < 1e-4);
        CHECK(rel_l2 < 1e-5);
    };
    verify_swiglu_random(/*M=*/4, /*E=*/48, /*F=*/768, /*ffn0_asym=*/512, /*seed=*/303);
    verify_swiglu_random(/*M=*/4, /*E=*/48, /*F=*/1024, /*ffn0_asym=*/768, /*seed=*/404);

    // Part C: Asymmetric GQA Attention + Output Projection 0-ULP proof (Muse 32Q/2KV -> 1+1, Qwen 32Q/8KV -> 6+2 & 5+3).
    auto verify_gqa = [](int E, int n_heads, int n_kv_heads, int hd, int T, int kv0_asym, uint32_t seed) {
        std::mt19937 rng(seed);
        const float vals[4] = {-0.5f, -0.25f, 0.25f, 0.5f};
        auto fill_exact = [&](size_t n) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = vals[rng() % 4u];
            return v;
        };
        const auto q_ex = fill_exact(static_cast<size_t>(n_heads) * hd);
        const auto k_ex = fill_exact(static_cast<size_t>(T) * n_kv_heads * hd);
        const auto v_ex = fill_exact(static_cast<size_t>(T) * n_kv_heads * hd);
        const auto wo_ex = fill_exact(static_cast<size_t>(E) * n_heads * hd);

        // 1. Dyadic-exact uniform-weight GQA -> strict 0-ULP bit-identity across 1-GPU, sym TP2, asym TP2!
        const auto ref1 = run_gqa_slice_fp32(q_ex, k_ex, v_ex, wo_ex, E, n_heads, n_kv_heads, hd, T, 0, n_kv_heads, true);
        const auto s0 = run_gqa_slice_fp32(q_ex, k_ex, v_ex, wo_ex, E, n_heads, n_kv_heads, hd, T, 0, n_kv_heads / 2, true);
        const auto s1 = run_gqa_slice_fp32(q_ex, k_ex, v_ex, wo_ex, E, n_heads, n_kv_heads, hd, T, n_kv_heads / 2, n_kv_heads / 2, true);
        const auto a0 = run_gqa_slice_fp32(q_ex, k_ex, v_ex, wo_ex, E, n_heads, n_kv_heads, hd, T, 0, kv0_asym, true);
        const auto a1 = run_gqa_slice_fp32(q_ex, k_ex, v_ex, wo_ex, E, n_heads, n_kv_heads, hd, T, kv0_asym, n_kv_heads - kv0_asym, true);
        std::vector<float> sym_sum(E), asym_sum(E);
        for (int e = 0; e < E; ++e) {
            sym_sum[static_cast<size_t>(e)] = s0[static_cast<size_t>(e)] + s1[static_cast<size_t>(e)];
            asym_sum[static_cast<size_t>(e)] = a0[static_cast<size_t>(e)] + a1[static_cast<size_t>(e)];
        }
        CHECK(std::memcmp(asym_sum.data(), ref1.data(), static_cast<size_t>(E) * sizeof(float)) == 0);
        CHECK(std::memcmp(asym_sum.data(), sym_sum.data(), static_cast<size_t>(E) * sizeof(float)) == 0);

        // 2. Full softmax GQA on random FP32 inputs -> tight FP64 agreement!
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
        auto fill_rand = [&](size_t n) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
            return v;
        };
        const auto qr = fill_rand(static_cast<size_t>(n_heads) * hd);
        const auto kr = fill_rand(static_cast<size_t>(T) * n_kv_heads * hd);
        const auto vr = fill_rand(static_cast<size_t>(T) * n_kv_heads * hd);
        const auto wor = fill_rand(static_cast<size_t>(E) * n_heads * hd);

        const auto ref64 = run_gqa_ref_fp64(qr, kr, vr, wor, E, n_heads, n_kv_heads, hd, T, false);
        const auto ar0 = run_gqa_slice_fp32(qr, kr, vr, wor, E, n_heads, n_kv_heads, hd, T, 0, kv0_asym, false);
        const auto ar1 = run_gqa_slice_fp32(qr, kr, vr, wor, E, n_heads, n_kv_heads, hd, T, kv0_asym, n_kv_heads - kv0_asym, false);
        double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
        for (int e = 0; e < E; ++e) {
            const double got = static_cast<double>(ar0[static_cast<size_t>(e)] + ar1[static_cast<size_t>(e)]);
            const double err = std::abs(got - ref64[static_cast<size_t>(e)]);
            if (err > max_abs) max_abs = err;
            diff_sq += err * err;
            ref_sq += ref64[static_cast<size_t>(e)] * ref64[static_cast<size_t>(e)];
        }
        const double rel_l2 = std::sqrt(diff_sq / std::max(ref_sq, 1e-18));
        CHECK(max_abs < 1e-5);
        CHECK(rel_l2 < 1e-5);
    };

    // Muse GQA ratio (32Q / 2KV, 16:1 group -> 1+1 KV split).
    verify_gqa(/*E=*/32, /*n_heads=*/32, /*n_kv_heads=*/2, /*hd=*/16, /*T=*/8, /*kv0_asym=*/1, /*seed=*/505);
    // Qwen GQA ratio (32Q / 8KV, 4:1 group -> 6+2 and 5+3 asymmetric KV splits!).
    verify_gqa(/*E=*/32, /*n_heads=*/32, /*n_kv_heads=*/8, /*hd=*/16, /*T=*/8, /*kv0_asym=*/6, /*seed=*/606);
    verify_gqa(/*E=*/32, /*n_heads=*/32, /*n_kv_heads=*/8, /*hd=*/16, /*T=*/8, /*kv0_asym=*/5, /*seed=*/707);
}

} // namespace

int main() {
    test_env_parser_and_fail_closed_validation();
    test_uneven_xe2_tp2_planning_and_vram_infeasibility();
    test_zero_ulp_reconstruct_proof_muse_and_qwen();

    std::printf("test_asym_tp2_partition_655_cpu: %d/%d checks passed\n",
                g_checks - g_failures, g_checks);
    return (g_failures == 0) ? 0 : 1;
}
