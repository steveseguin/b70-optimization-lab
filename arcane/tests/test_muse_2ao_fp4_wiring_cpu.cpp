// Wave-2AO Track B pure-CPU wiring gate: KvFmt resolution, fail-closed guards, HostCacheKey partitioning,
// and slots_kv_bytes VRAM math for 39xF16 SWA + 13xFP4 global KV on Muse Glimmer 1.5 (52 layers, window 2048).
// Pure host C++20 (no SYCL, no GPU). Includes real muse_glimmer_graph.hpp under B70_SHARED_HOST_ONLY and cross-checks
// real is_q8_kv_layer / hybrid_kv_enabled / slots_kv_bytes / kv_pair_bytes / hc_plan / Quality helpers.
//
// Build & run (from repo root):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -DB70_SHARED_HOST_ONLY -DB70_W2AO_CHECK_TRACK_A_KVFMT=1 -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe -Iarcane/include/kernels/attention -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/quant -Iarcane/include/kernels/sampling arcane/tests/test_muse_2ao_fp4_wiring_cpu.cpp -o /tmp/test_muse_2ao_fp4_wiring_cpu && /tmp/test_muse_2ao_fp4_wiring_cpu

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#ifndef B70_W2AO_CHECK_TRACK_A_KVFMT
#define B70_W2AO_CHECK_TRACK_A_KVFMT 1
#endif
#include "../src/models/muse_glimmer_graph.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace muse = b70::muse;

namespace {

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 80) std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

using u128 = unsigned __int128;
size_t to_size_t_checked(u128 v, bool& overflow) {
    if (v > static_cast<u128>(std::numeric_limits<size_t>::max())) { overflow = true; return 0; }
    return static_cast<size_t>(v);
}

// 3-way global KV format on Muse: F16 (lossless/global), Q8 (q8_0 global), Fp4 (opt-in global FP4; scale variant tracked separately).
enum class KvFmt { F16, Q8, Fp4 };

struct KvResolveSpec {
    bool ok = false;
    const char* reason = "";
    KvFmt global_fmt = KvFmt::F16;
    KvFmt swa_fmt = KvFmt::F16;
    bool hybrid_active = false;   // true when SWA differs from global (q8_0 hybrid or fp4 global-only hybrid)
    bool fp4_e8m0 = false;        // scale sub-format selector (default FP4-G32-F16 18 B/32; E8M0 17 B/32 opt-in)
};

// Specification contract model for Wave-2AO KvFmt resolution:
//   mode: b70::QualityMode (Lossless=0, Balanced=1, Speed=2); kv_flag: --kv q8_0 vs --kv f16;
//   hybrid_env: B70_MUSE_HYBRID_KV; fp4_env: B70_MUSE_GLOBAL_KV_FP4; tp: tensor-parallel rank count.
// TODO(w2ao-wire): If Track A's final resolver refuses hybrid_env=false instead of forcing global-only 39xf16+13xfp4,
// update the hybrid_env=false row expectation here to match the owner-approved final table.
KvResolveSpec resolve_kv_fmt_spec(int mode, bool kv_flag, bool hybrid_env, bool fp4_env, int tp, bool e8m0_scale = false) {
    KvResolveSpec r{};
    r.fp4_e8m0 = e8m0_scale;
    if (mode < int(b70::QualityMode::Lossless) || mode > int(b70::QualityMode::Speed) || tp < 1) {
        r.reason = "invalid mode or tp"; return r;
    }
    if (fp4_env) {
        if (mode == int(b70::QualityMode::Lossless)) { r.reason = "fp4 refuses lossless mode"; return r; }
        if (!kv_flag) { r.reason = "fp4 refuses --kv f16"; return r; }
        if (tp != 1) { r.reason = "fp4 refuses tp != 1"; return r; }
        r.ok = true;
        r.global_fmt = KvFmt::Fp4;
        r.swa_fmt = KvFmt::F16;      // 39 SWA layers ALWAYS stay F16; global-only hybrid forced even if hybrid_env=false
        r.hybrid_active = true;
        return r;
    }
    // No FP4: q8_0 flag cannot run in Lossless (matches muse::Quality::set refusal).
    if (kv_flag && mode == int(b70::QualityMode::Lossless)) {
        r.reason = "q8_0 kv refuses lossless mode"; return r;
    }
    const bool hyb = muse::hybrid_kv_enabled(kv_flag, hybrid_env);
    r.ok = true;
    r.global_fmt = kv_flag ? KvFmt::Q8 : KvFmt::F16;
    r.swa_fmt = (muse::is_q8_kv_layer(kv_flag, hyb, 2048) ? KvFmt::Q8 : KvFmt::F16);
    r.hybrid_active = hyb;
    check(r.swa_fmt == (muse::is_q8_kv_layer(kv_flag, hyb, 2048) ? KvFmt::Q8 : KvFmt::F16), "swa matches is_q8_kv_layer");
    check(r.global_fmt == (muse::is_q8_kv_layer(kv_flag, hyb, 0) ? KvFmt::Q8 : KvFmt::F16), "global matches is_q8_kv_layer");
    return r;
}

b70::ModelConfig make_muse_cfg() {
    b70::ModelConfig c{};
    c.arch = "muse-glimmer";
    c.n_layers = 52;
    c.n_embd = 6656;
    c.n_ff = 19968;
    c.n_heads = 32;
    c.n_kv_heads = 2;
    c.head_dim = 128;
    c.head_dim_swa = 128;
    c.rope_dim = 128;
    c.rope_dim_swa = 128;
    c.rope_neox = false;
    c.vocab_size = 202048;
    c.max_ctx_train = 1048576;
    c.swa_window = 2048;
    c.rms_eps = 1e-5f;
    c.rope_theta_swa = 500000.0f;
    c.final_logit_softcap = 20.0f;
    c.logit_scale = 1.0f;
    c.layer_is_swa.resize(52, false);
    c.layer_kv_heads.assign(52, 2);
    int nswa = 0;
    for (int l = 0; l < 52; ++l) {
        c.layer_is_swa[l] = (l % 4 != 3);  // 3:1 SWA:global pattern -> 39 SWA, 13 global
        nswa += c.layer_is_swa[l] ? 1 : 0;
    }
    check(nswa == 39, "fixture config has 39 SWA layers and 13 global layers");
    muse::validate_config(c);  // must not throw
    return c;
}

size_t pad4_rows(size_t rows) noexcept { return rows ? (rows + 3u) / 4u * 4u : 0u; }

// Independent exact K/V byte formulas (K and V two sides, kv_dim elements per side, 32-value scale groups).
u128 exact_kv_pair_bytes(u128 rows, u128 kv_dim, int per_group_bytes) {
    // per_group_bytes: 18 (FP4-G32-F16), 17 (FP4-G32-E8M0), 34 (q8_0 = 32 codes + 2 scale bytes), 64 (f16 = 32*2)
    u128 groups_per_row_side = kv_dim / 32u;
    u128 side_bytes = rows * groups_per_row_side * static_cast<u128>(per_group_bytes);
    return 2u * side_bytes;
}

// Spec slots_kv_bytes for global KvFmt + fp4_e8m0 sub-format.
u128 spec_slots_kv_bytes_u128(const b70::ModelConfig& cfg, int kv_dim, int ctx, int slots, KvFmt global_fmt, bool e8m0_scale) {
    u128 total = 0;
    const size_t s = static_cast<size_t>(slots);
    for (int l = 0; l < cfg.n_layers; ++l) {
        const bool swa = cfg.layer_is_swa[size_t(l)];
        const size_t raw_rows = swa ? 8192u : static_cast<size_t>(ctx);
        const u128 rows = slots == 1 ? raw_rows : pad4_rows(raw_rows);
        KvFmt layer_fmt = swa ? KvFmt::F16 : global_fmt;
        int bpg = 64;
        if (layer_fmt == KvFmt::Q8) bpg = 34;
        else if (layer_fmt == KvFmt::Fp4) bpg = e8m0_scale ? 17 : 18;
        total += static_cast<u128>(s) * exact_kv_pair_bytes(rows, static_cast<u128>(kv_dim), bpg);
    }
    return total;
}

void test_kv_fmt_truth_table_and_refusal() {
    using b70::QualityMode;
    int fp4_true_ok = 0, fp4_false_ok = 0, total_rows = 0;
    for (int mode = 0; mode <= 2; ++mode) {
        for (int kv_i = 0; kv_i < 2; ++kv_i) {
            for (int hyb = 0; hyb < 2; ++hyb) {
                for (int fp4 = 0; fp4 < 2; ++fp4) {
                    for (int tp : {1, 2, 4}) {
                        ++total_rows;
                        const bool kv_flag = kv_i != 0, hyb_env = hyb != 0, fp4_env = fp4 != 0;
                        const auto r = resolve_kv_fmt_spec(mode, kv_flag, hyb_env, fp4_env, tp);
                        bool expected_ok = true;
                        if (mode == int(QualityMode::Lossless) && (fp4_env || kv_flag)) expected_ok = false;
                        if (fp4_env && (!kv_flag || tp != 1)) expected_ok = false;
                        check(r.ok == expected_ok,
                              "truth table ok mismatch mode=" + std::to_string(mode) + " kv=" + std::to_string(kv_i) +
                                  " hyb=" + std::to_string(hyb) + " fp4=" + std::to_string(fp4) + " tp=" + std::to_string(tp));
                        if (fp4_env) {
                            if (r.ok) ++fp4_true_ok;
                            if (!r.ok) {
                                // Explicit fail-closed reason must be one of the three guard classes.
                                const std::string why = r.reason;
                                check(why.find("lossless") != std::string::npos || why.find("f16") != std::string::npos ||
                                          why.find("tp != 1") != std::string::npos,
                                      "fail-closed reason is explicit and specific");
                            }
                        } else if (r.ok) {
                            ++fp4_false_ok;
                        }
                        if (r.ok) {
                            if (fp4_env) {
                                check(r.global_fmt == KvFmt::Fp4 && r.swa_fmt == KvFmt::F16 && r.hybrid_active,
                                      "valid fp4 resolves to 13xFp4 global + 39xF16 SWA regardless of hybrid_env");
                            } else if (!kv_flag) {
                                check(r.global_fmt == KvFmt::F16 && r.swa_fmt == KvFmt::F16 && !r.hybrid_active,
                                      "f16 kv_flag=false always resolves full F16 (hybrid_env ignored)");
                            } else {
                                check(r.global_fmt == KvFmt::Q8, "q8_0 global resolves Q8");
                                check(r.swa_fmt == (hyb_env ? KvFmt::F16 : KvFmt::Q8), "q8_0 SWA follows hybrid_env");
                            }
                        } else {
                            check(r.reason != nullptr && r.reason[0] != '\0', "refusal carries non-empty reason");
                        }
                    }
                }
            }
        }
    }
    check(total_rows == 72, "enumerated full 3x2x2x2x3 = 72 truth-table rows");
    check(fp4_true_ok == 4, "fp4_env=1 allows exactly 4 rows (Balanced/Speed x q8_0 x hybrid_env 0/1 x tp=1)");
    check(fp4_false_ok == 30, "fp4_env=0 allows 30 rows (refuses only q8_0 + Lossless 6 rows)");

    // Targeted single-fault flips from the all-valid FP4 row (mode=Balanced, kv_flag=1, hybrid_env=1, fp4_env=1, tp=1).
    check(resolve_kv_fmt_spec(1, true, true, true, 1).ok, "baseline FP4 row valid");
    check(!resolve_kv_fmt_spec(int(b70::QualityMode::Lossless), true, true, true, 1).ok, "B70_MUSE_GLOBAL_KV_FP4=1 + --mode lossless refused");
    check(!resolve_kv_fmt_spec(1, false, true, true, 1).ok, "B70_MUSE_GLOBAL_KV_FP4=1 + --kv f16 refused");
    check(!resolve_kv_fmt_spec(1, true, true, true, 2).ok, "B70_MUSE_GLOBAL_KV_FP4=1 + tp=2 refused");
    check(!resolve_kv_fmt_spec(1, true, true, true, 4).ok, "B70_MUSE_GLOBAL_KV_FP4=1 + tp=4 refused");
    check(!resolve_kv_fmt_spec(-1, true, true, true, 1).ok, "out-of-range mode refused");
    check(!resolve_kv_fmt_spec(1, true, true, false, 0).ok, "tp=0 refused");

    // Real muse::Quality guard cross-check (production class from muse_glimmer_graph.hpp).
    muse::Quality q_f16(false);
    check(!q_f16.q8_kv && q_f16.mode == b70::QualityMode::Lossless, "f16 Quality defaults Lossless and !q8_kv");
    muse::Quality q_q8(true);
    check(q_q8.q8_kv && q_q8.mode == b70::QualityMode::Balanced, "q8_0 Quality defaults Balanced");
    check(!q_q8.set(int(b70::QualityMode::Lossless)), "real Quality::set refuses Lossless with q8_0 KV");
    check(q_q8.set(int(b70::QualityMode::Speed)) && q_q8.mode == b70::QualityMode::Speed, "Quality::set accepts Speed with q8_0");
}

b70::HostCacheKey build_hc_key(KvFmt variant_kind, bool hyb_bit, bool is_fp4, int quality_mode, uint32_t vision_epoch, bool has_df2) {
    b70::HostCacheKey k{};
    k.quality_mode = quality_mode;
    k.q8_kv = (variant_kind != KvFmt::F16);
    k.moe_top_k = 1;               // tp = 1
    k.has_df2 = has_df2;
    k.has_mtp = is_fp4;            // Scout partitioning: has_mtp is always false on Muse except FP4 global KV
    k.esimd_hc_up = true;          // Fixed identical values across variants so KV bits alone carry separation.
    k.xebit4_int8 = false;
    k.bf16_wire = false;
    k.decode_wire_req = muse::hc_plan::with_vision_epoch(muse::hc_plan::key_bits(false, hyb_bit), vision_epoch);
    return k;
}

void test_host_cache_key_collisions() {
    using muse::hc_plan::kVisionEpochMax;
    const uint32_t epochs[] = {0u, 1u, 2u, kVisionEpochMax};
    // Variant encodings: 0=f16 (q8=false,hyb=false,mtp=false), 1=q8_0 all-layers (q8=true,hyb=false,mtp=false),
    // 2=hyb_q8 (q8=true,hyb=true,mtp=false), 3=hyb_fp4 (q8=true,hyb=true,mtp=true).
    struct Variant { KvFmt fmt; bool hyb; bool fp4; const char* name; };
    const Variant vars[4] = {{KvFmt::F16, false, false, "f16"}, {KvFmt::Q8, false, false, "q8_0"},
                             {KvFmt::Q8, true, false, "hyb_q8"}, {KvFmt::Q8, true, true, "hyb_fp4"}};

    for (int qmode : {0, 1, 2}) {
        for (int has_df2 = 0; has_df2 < 2; ++has_df2) {
            std::vector<b70::HostCacheKey> keys;
            for (uint32_t ep : epochs) {
                for (const auto& v : vars) {
                    keys.push_back(build_hc_key(v.fmt, v.hyb, v.fp4, qmode, ep, has_df2 != 0));
                }
            }
            bool all_distinct = true, epochs_preserved = true;
            for (size_t i = 0; i < keys.size(); ++i) {
                for (size_t j = i + 1; j < keys.size(); ++j)
                    if (keys[i] == keys[j]) all_distinct = false;
            }
            size_t idx = 0;
            for (uint32_t ep : epochs)
                for (int v = 0; v < 4; ++v, ++idx)
                    if (muse::hc_plan::vision_epoch_from_wire(keys[idx].decode_wire_req) != ep) epochs_preserved = false;
            check(all_distinct, std::string("HostCacheKey 4 KV variants x 4 vision_epochs pairwise distinct (qmode=") +
                                    std::to_string(qmode) + ", df2=" + std::to_string(has_df2) + ")");
            check(epochs_preserved, "HostCacheKey vision_epoch bits [2..31] never clobbered by hyb_fp4 has_mtp flag");
        }
    }
    // Also verify the exact spec statement at fixed quality_mode=1 and has_df2=true (all four same mode/drafter).
    for (uint32_t ep : epochs) {
        const auto f16 = build_hc_key(KvFmt::F16, false, false, 1, ep, true);
        const auto q8 = build_hc_key(KvFmt::Q8, false, false, 1, ep, true);
        const auto hq8 = build_hc_key(KvFmt::Q8, true, false, 1, ep, true);
        const auto hfp4 = build_hc_key(KvFmt::Q8, true, true, 1, ep, true);
        check(f16 != q8 && f16 != hq8 && f16 != hfp4 && q8 != hq8 && q8 != hfp4 && hq8 != hfp4,
              "f16 vs q8_0 vs hyb_q8 vs hyb_fp4 pairwise unequal at epoch " + std::to_string(ep));
        check(muse::hc_plan::with_vision_epoch(muse::hc_plan::key_bits(false, true), ep) ==
                  muse::hc_plan::with_vision_epoch(muse::hc_plan::key_bits(false, true), ep),
              "key_bits deterministic");
    }
    check(muse::hc_plan::next_vision_epoch(kVisionEpochMax) == 1u && muse::hc_plan::next_vision_epoch(0u) == 1u &&
              muse::hc_plan::next_vision_epoch(1u) == 2u,
          "vision_epoch wrap and zero-skip rules intact");
}

void test_real_and_fp4_slots_kv_bytes() {
    const auto cfg = make_muse_cfg();
    const auto shard = muse::layout(cfg, 1, 0);
    check(shard.heads.kv_dim_loc == 256, "TP=1 kv_dim_loc is 2 KV heads * 128 = 256");

    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t kSwaPerSlot = 39u * 8192u * 256u * 2u * 2u;  // 39 layers * 8192 rows * 512 vals * 2B * K,V = 312 MiB
    check(kSwaPerSlot == 312u * MiB, "39 SWA layers fixed at exact 312 MiB/slot FP16");

    int layer_is_swa_count = 0, layer_global_count = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto p = muse::layer_plan(cfg, l, 262144);
        if (cfg.layer_is_swa[l]) { ++layer_is_swa_count; check(p.window == 2048 && p.kv_rows == 8192, "SWA layer plan window/ring rows"); }
        else { ++layer_global_count; check(p.window == 0 && p.kv_rows == 262144, "global layer plan NoPE window=0 rows=ctx"); }
    }
    check(layer_is_swa_count == 39 && layer_global_count == 13, "39 SWA and 13 global layers verified via layer_plan");

    struct QuantLabel { const char* name; size_t dummy_non_kv_salt; };
    // Geometry of KV is identical across weight quants; labels verify the math is reported/checked per quant family.
    const QuantLabel quants[3] = {{"UD-Q5_K_XL", 0}, {"UD-Q4_K_XL", 0}, {"GSQ-RCO-IQ3_XXS", 0}};

    for (const auto& ql : quants) {
        std::printf("VRAM_MATRIX quant=%s (KV geometry shared across quants; 39 SWA fixed 312 MiB/slot)\n", ql.name);
        for (int S : {1, 4, 8}) {
            for (int ctx : {262144, 524288, 1048576}) {
                // Real muse::slots_kv_bytes for f16, all-q8, hyb_q8 vs independent __int128 formulas.
                const size_t real_f16 = muse::slots_kv_bytes(cfg, shard, ctx, S, false, false);
                const size_t real_q8_all = muse::slots_kv_bytes(cfg, shard, ctx, S, true, false);
                const size_t real_hyb_q8 = muse::slots_kv_bytes(cfg, shard, ctx, S, true, true);

                const u128 exp_f16_u = spec_slots_kv_bytes_u128(cfg, 256, ctx, S, KvFmt::F16, false);
                // Exact all-q8, hyb_q8 and FP4 independent sums:
                u128 allq_u = 0, hybq_u = 0, f16_u = 0, fp418_u = 0, fp417_u = 0;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    const bool swa = cfg.layer_is_swa[l];
                    const size_t raw_rows = swa ? 8192u : static_cast<size_t>(ctx);
                    const u128 rows = S == 1 ? raw_rows : pad4_rows(raw_rows);
                    const u128 kvd = 256;
                    allq_u += u128(S) * exact_kv_pair_bytes(rows, kvd, 34);
                    hybq_u += u128(S) * exact_kv_pair_bytes(rows, kvd, swa ? 64 : 34);
                    f16_u += u128(S) * exact_kv_pair_bytes(rows, kvd, 64);
                    if (swa) {
                        fp418_u += u128(S) * exact_kv_pair_bytes(rows, kvd, 64);
                        fp417_u += u128(S) * exact_kv_pair_bytes(rows, kvd, 64);
                    } else {
                        fp418_u += u128(S) * exact_kv_pair_bytes(rows, kvd, 18);
                        fp417_u += u128(S) * exact_kv_pair_bytes(rows, kvd, 17);
                    }
                }
                bool ov = false;
                const size_t e_allq = to_size_t_checked(allq_u, ov); check(!ov, "allq fits size_t");
                const size_t e_hybq = to_size_t_checked(hybq_u, ov); check(!ov, "hybq fits size_t");
                const size_t e_f16 = to_size_t_checked(f16_u, ov); check(!ov, "f16 fits size_t");
                const size_t e_fp418 = to_size_t_checked(fp418_u, ov); check(!ov, "fp418 fits size_t");
                const size_t e_fp417 = to_size_t_checked(fp417_u, ov); check(!ov, "fp417 fits size_t");

                check(real_f16 == e_f16 && real_f16 == exp_f16_u, ql.name + std::string(" real slots_kv_bytes f16 exact"));
                check(real_q8_all == e_allq, ql.name + std::string(" real slots_kv_bytes all-q8 exact"));
                check(real_hyb_q8 == e_hybq, ql.name + std::string(" real slots_kv_bytes hyb_q8 exact"));

                // SWA fixed portion and 13-global-layer isolated components.
                const size_t swa_total = static_cast<size_t>(S) * kSwaPerSlot;
                check(real_hyb_q8 - swa_total == (hybq_u - swa_total), "hyb_q8 minus fixed SWA equals global q8 bytes");
                const size_t global_q8 = static_cast<size_t>(hybq_u - swa_total);
                const size_t global_fp418 = e_fp418 - swa_total;
                const size_t global_fp417 = e_fp417 - swa_total;
                const size_t global_f16 = e_f16 - swa_total;
                check(global_q8 == size_t(S) * 13u * size_t(ctx) * 544u, "global q8 bytes = S*13*ctx*544");
                check(global_fp418 == size_t(S) * 13u * size_t(ctx) * 288u, "global FP4-G32-F16 bytes = S*13*ctx*288");
                check(global_fp417 == size_t(S) * 13u * size_t(ctx) * 272u, "global FP4-G32-E8M0 bytes = S*13*ctx*272");
                check(global_f16 == size_t(S) * 13u * size_t(ctx) * 1024u, "global f16 bytes = S*13*ctx*1024");

                // Exact integer compression identities on the 13 global layers + rounded ratio labels 1.89x and 2.00x.
                check(global_q8 * 9u == global_fp418 * 17u, "global q8 / FP4-G32-F16 exact ratio 17:9 (1.89x)");
                check(global_q8 == 2u * global_fp417, "global q8 / FP4-G32-E8M0 exact ratio 2:1 (2.00x)");
                const double r18 = double(global_q8) / double(global_fp418);
                const double r17 = double(global_q8) / double(global_fp417);
                const double rf18 = double(global_f16) / double(global_fp418);
                const double rf17 = double(global_f16) / double(global_fp417);
                check(std::round(r18 * 100.0) == 189.0 && std::round(r17 * 100.0) == 200.0, "ratios round to 1.89x and 2.00x");
                check(std::round(rf18 * 100.0) == 356.0 && std::round(rf17 * 100.0) == 376.0, "ratios vs f16 round to 3.56x and 3.76x");

                // Zero overflow on computed totals: also verify e_fp418 == real_f16 - global_f16 + global_fp418 via __int128.
                check(fp418_u == f16_u - global_f16 + global_fp418 && fp417_u == f16_u - global_f16 + global_fp417,
                      "FP4 totals derive from f16 by exact global swap without size_t wrap");

                std::printf("SLOTS_KV quant=%s S=%d ctx=%d f16_MiB=%.2f hyb_q8_MiB=%.2f fp4_18_MiB=%.2f fp4_17_MiB=%.2f "
                            "swa_MiB=%.2f global_ratio_18=%.6f global_ratio_17=%.6f\n",
                            ql.name, S, ctx, double(real_f16) / double(MiB), double(real_hyb_q8) / double(MiB),
                            double(e_fp418) / double(MiB), double(e_fp417) / double(MiB),
                            double(swa_total) / double(MiB), r18, r17);
            }
        }
    }

    // Non-multiple-of-4 ctx with multi-slot pad4 alignment: exact pad4 behavior cross-checked against real slots_kv_bytes.
    for (int S : {4, 8}) {
        const int ctx = 262145;  // pad4 -> 262148 rows per slot on global layers
        const size_t real_hyb = muse::slots_kv_bytes(cfg, shard, ctx, S, true, true);
        const u128 exp_hyb = spec_slots_kv_bytes_u128(cfg, 256, ctx, S, KvFmt::Q8, false);
        check(real_hyb == exp_hyb, "pad4 non-multiple-of-4 ctx matches real slots_kv_bytes");
    }

    // Overflow / invalid-input fail-closed checks on real muse::slots_kv_bytes and muse::kv_pair_bytes.
    auto must_throw = [](auto fn, const char* label) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        check(threw, std::string("fail-closed overflow/invalid guard threw: ") + label);
    };
    must_throw([&] { (void)muse::kv_pair_bytes(std::numeric_limits<size_t>::max(), false); }, "kv_pair_bytes SIZE_MAX f16");
    must_throw([&] { (void)muse::kv_pair_bytes(std::numeric_limits<size_t>::max(), true); }, "kv_pair_bytes SIZE_MAX q8 wrap guard");
    must_throw([&] { (void)muse::kv_pair_bytes((std::numeric_limits<size_t>::max() / 2u) + 1u, false); }, "kv_pair_bytes > SIZE_MAX/2 f16");
    must_throw([&] { (void)muse::slots_kv_bytes(cfg, shard, -1, 1, false, false); }, "slots_kv_bytes negative ctx S=1");
    must_throw([&] { (void)muse::slots_kv_bytes(cfg, shard, -1, 8, true, true); }, "slots_kv_bytes negative ctx S=8");
    must_throw([&] { (void)muse::slots_kv_bytes(cfg, shard, 262144, 0, true, true); }, "slots_kv_bytes slots=0 invalid");
    must_throw([&] { (void)muse::slots_kv_bytes(cfg, shard, 262144, 17, true, true); }, "slots_kv_bytes slots=17 > kMaxWideSlots");
    {
        const size_t s16 = muse::slots_kv_bytes(cfg, shard, 262144, 16, true, true);
        const size_t s1_256k = muse::slots_kv_bytes(cfg, shard, 262144, 1, true, true);
        check(u128(s1_256k) * 16u == s16 && s16 > s1_256k, "slots_kv_bytes slots=16 valid and exact 16x S=1");
    }

    // Large but valid 1M x S=8 values must not wrap and must scale linearly in S (1M hyb_q8 S=1 ~7.23 GiB).
    const size_t s1 = muse::slots_kv_bytes(cfg, shard, 1048576, 1, true, true);
    const size_t s8 = muse::slots_kv_bytes(cfg, shard, 1048576, 8, true, true);
    check(u128(s1) * 8u == s8 && s8 > s1 && s1 > (size_t(7) << 30), "1M hyb_q8 S=8 exact linear 8x S=1 with no size_t wrap");
}

void test_track_a_crosscheck_hook(const b70::ModelConfig& cfg, const muse::Layout& shard) {
#if B70_W2AO_CHECK_TRACK_A_KVFMT
    for (int mode = 0; mode <= 2; ++mode)
        for (int kv_i = 0; kv_i < 2; ++kv_i)
            for (int hyb = 0; hyb < 2; ++hyb)
                for (int fp4 = 0; fp4 < 2; ++fp4)
                    for (int tp : {1, 2, 4}) {
                        const bool lossless = (mode == int(b70::QualityMode::Lossless));
                        const bool kv_q8 = (kv_i != 0);
                        bool threw = false;
                        muse::fp4kv::KvFmt got = muse::fp4kv::KvFmt::F16;
                        try {
                            got = muse::fp4kv::resolve_kv_fmt(lossless, kv_q8, hyb != 0, fp4 != 0, tp, 0);
                        } catch (const std::exception&) {
                            threw = true;
                        }
                        if (fp4) {
                            const bool exp_ok = !lossless && kv_q8 && tp == 1;
                            check(!threw == exp_ok, "Track A resolve_kv_fmt FP4 fail-closed matches spec");
                            if (exp_ok) check(got == muse::fp4kv::KvFmt::Fp4, "Track A resolve_kv_fmt global==Fp4");
                        } else {
                            check(!threw, "Track A resolve_kv_fmt non-FP4 does not throw");
                        }
                    }
    for (int S : {1, 4, 8})
        for (int ctx : {262144, 524288, 1048576}) {
            for (auto fmt : {muse::fp4kv::Fp4ScaleFmt::F16, muse::fp4kv::Fp4ScaleFmt::E8M0}) {
                const bool e8m0 = (fmt == muse::fp4kv::Fp4ScaleFmt::E8M0);
                const muse::fp4kv::GlobalFp4 gfp4{fmt};
                const size_t real_fp4 = muse::slots_kv_bytes(cfg, shard, ctx, S, true, true, gfp4);
                const u128 exp_u = spec_slots_kv_bytes_u128(cfg, shard.heads.kv_dim_loc, ctx, S, KvFmt::Fp4, e8m0);
                check(real_fp4 == exp_u, "Track A slots_kv_bytes FP4 matches spec");
                // Snapshot sizing for S=1 snapshots min(ctx, swa_window) rows per SWA layer (vs ring_rows=4*swa_window in VRAM).
                if (S == 1) {
                    const size_t snap = muse::hc_plan::rank_snapshot_bytes(cfg, shard, ctx, true, false, 0, true, gfp4);
                    const size_t swa_ring = muse::layer_kv_pair_bytes(size_t(4 * cfg.swa_window) * size_t(shard.heads.kv_dim_loc), true, true, gfp4, cfg.swa_window);
                    const size_t swa_snap = muse::layer_kv_pair_bytes(size_t(cfg.swa_window) * size_t(shard.heads.kv_dim_loc), true, true, gfp4, cfg.swa_window);
                    check(snap == real_fp4 - size_t(39) * (swa_ring - swa_snap), "Track A rank_snapshot_bytes FP4 matches S=1 active KV bytes");
                }
            }
        }
    // Verify SWA window=2048 stays F16 when FP4 global is enabled (even with hybrid_env=false).
    check(muse::fp4kv::resolve_kv_fmt(false, true, false, true, 1, 2048) == muse::fp4kv::KvFmt::F16,
          "Track A resolve_kv_fmt keeps SWA window=2048 in F16");
    // Verify production fp4_hc_key_fields() preserves vision_epoch and separates all 4 variants.
    for (uint32_t ep : {0u, 1u, 2u, muse::hc_plan::kVisionEpochMax}) {
        b70::HostCacheKey base{};
        base.quality_mode = 1; base.moe_top_k = 1; base.has_df2 = true;
        base.decode_wire_req = muse::hc_plan::with_vision_epoch(muse::hc_plan::key_bits(false, true), ep);
        auto k_hybq8 = muse::fp4kv::fp4_hc_key_fields(base, false); k_hybq8.q8_kv = true;
        auto k_fp4 = muse::fp4kv::fp4_hc_key_fields(base, true);
        check(k_fp4.has_mtp && k_fp4.q8_kv && !(k_hybq8 == k_fp4), "fp4_hc_key_fields separates hyb_fp4 vs hyb_q8");
        check(muse::hc_plan::vision_epoch_from_wire(k_fp4.decode_wire_req) == ep, "fp4_hc_key_fields preserves vision_epoch");
    }
    // Verify Fp4SlotLayout odd-length pad4 alignment across S=1..16 and parse helpers fail closed.
    for (int S = 1; S <= 16; ++S) {
        for (int rows : {1, 2, 3, 4, 5, 127, 129}) {
            for (auto fmt : {muse::fp4kv::Fp4ScaleFmt::F16, muse::fp4kv::Fp4ScaleFmt::E8M0}) {
                const muse::fp4kv::Fp4SlotLayout lay{S, rows, shard.heads.kv_dim_loc, fmt};
                check(lay.valid() && (lay.kv_rows_pad4() % 4 == 0) && (lay.slot_code_bytes() % 64 == 0) &&
                      (lay.slot_scale_bytes() % 8 == 0), "Fp4SlotLayout odd-row alignment valid");
            }
        }
    }
    check(muse::fp4kv::parse_fp4_fmt("f16") == muse::fp4kv::Fp4ScaleFmt::F16 &&
          muse::fp4kv::parse_fp4_fmt("e8m0") == muse::fp4kv::Fp4ScaleFmt::E8M0 &&
          muse::fp4kv::parse_fp4_switch("1") && !muse::fp4kv::parse_fp4_switch("0"),
          "parse_fp4_fmt / parse_fp4_switch valid inputs");
    bool bad_threw = false;
    try { (void)muse::fp4kv::parse_fp4_fmt("bf16"); } catch (const std::exception&) { bad_threw = true; }
    check(bad_threw, "parse_fp4_fmt rejects unknown format");
    bad_threw = false;
    try { (void)muse::fp4kv::parse_fp4_switch("maybe"); } catch (const std::exception&) { bad_threw = true; }
    check(bad_threw, "parse_fp4_switch rejects unknown switch");
#else
    (void)cfg; (void)shard;
#endif
}

}  // namespace

int main() {
    try {
        test_kv_fmt_truth_table_and_refusal();
        test_host_cache_key_collisions();
        test_real_and_fp4_slots_kv_bytes();
        const auto cfg = make_muse_cfg();
        const auto shard = muse::layout(cfg, 1, 0);
        test_track_a_crosscheck_hook(cfg, shard);
    } catch (const std::exception& e) {
        std::printf("test_muse_2ao_fp4_wiring_cpu EXCEPTION %s\n", e.what());
        return 1;
    }
    std::printf("test_muse_2ao_fp4_wiring_cpu: checks=%d failures=%d -> %s\n", checks, failures, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
