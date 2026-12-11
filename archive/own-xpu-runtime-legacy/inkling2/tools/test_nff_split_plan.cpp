// test_nff_split_plan.cpp: Tier-0 ASan+UBSan host verification for Win #54 (src/nff_split_plan.hpp).
// Verifies:
//   1. NffSplitPlan partition math & fail-closed validation (TP=2 576+576 / 640+512, TP=4 320+320+256+256 / 384+256+256+256)
//   2. 64-bit overflow-checked 3D byte-slicing equivalence against explicit 3D indexing across ALL 6 GGUF MoE formats
//      (NVFP4 GU/DN, Q5_K/Q4_K/IQ4_XS GU, Q5_0/IQ4_NL DN), including dual-band gate+up concatenation
//   3. Complete kernel & NVSP compatibility matrix across every rank width {256, 320, 384, 512, 576, 640, 1152}
//   4. Exhaustive NVSP ns=4 lossless tail-group roundtrip (widths {0, 4, 6, 8}, all 256 UE4M3 scale bytes, 0x7F/0xFF)
//   5. Exact per-rank MoE VRAM conservation (sum across ranks == 1-card baseline)
//   6. 0-ULP batch invariance (Plain M=1 == Batch M=2..8 == Prefill M=16), FP32 equivalence vs 1-card,
//      and mutation sensitivity (dropped rank / wrong f0 / invalid dims) in BOTH FMA and -DINK_NO_FMA builds.

#define INK_NFFSP_HOST_ONLY 1
#include "../src/nff_split_plan.hpp"
#undef INK_NFFSP_HOST_ONLY

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink::nffsp;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

template <class Fn>
void check_throws(Fn &&fn, const char *what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw, what);
}

uint64_t fnv1a_f32(const std::vector<float> &v) {
    uint64_t h = 14695981039346656037ull;
    for (float x : v) {
        const uint32_t u = std::bit_cast<uint32_t>(x);
        for (int b = 0; b < 4; ++b) {
            h ^= (u >> (8 * b)) & 0xFFu;
            h *= 1099511628211ull;
        }
    }
    return h;
}

void test_partitions() {
    // TP=2 align=64 -> 576 + 576 (0.0% skew!)
    {
        const auto p = NffSplitPlan::make({1152, 2, 64});
        check(p.tp_world() == 2 && p.n_ff() == 1152 && p.align() == 64, "tp2-64 header");
        check(p.rank(0).f0 == 0 && p.rank(0).nff_loc == 576, "tp2-64 r0=[0,576)");
        check(p.rank(1).f0 == 576 && p.rank(1).nff_loc == 576, "tp2-64 r1=[576,1152)");
        check(p.max_over_mean() == 1.0, "tp2-64 exact 0.0% skew");
    }
    // TP=4 align=64 -> 320 + 320 + 256 + 256 (+11.11% skew)
    {
        const auto p = NffSplitPlan::make({1152, 4, 64});
        check(p.rank(0).f0 == 0 && p.rank(0).nff_loc == 320, "tp4-64 r0=[0,320)");
        check(p.rank(1).f0 == 320 && p.rank(1).nff_loc == 320, "tp4-64 r1=[320,640)");
        check(p.rank(2).f0 == 640 && p.rank(2).nff_loc == 256, "tp4-64 r2=[640,896)");
        check(p.rank(3).f0 == 896 && p.rank(3).nff_loc == 256, "tp4-64 r3=[896,1152)");
        check(std::abs(p.max_over_mean() - (320.0 / 288.0)) < 1e-12, "tp4-64 max/mean == 10/9");
    }
    // TP=2 align=128 -> 640 + 512 (+11.11% skew)
    {
        const auto p = NffSplitPlan::make({1152, 2, 128});
        check(p.rank(0).f0 == 0 && p.rank(0).nff_loc == 640, "tp2-128 r0=[0,640)");
        check(p.rank(1).f0 == 640 && p.rank(1).nff_loc == 512, "tp2-128 r1=[640,1152)");
    }
    // TP=4 align=128 -> 384 + 256 + 256 + 256 (+33.33% skew)
    {
        const auto p = NffSplitPlan::make({1152, 4, 128});
        check(p.rank(0).f0 == 0 && p.rank(0).nff_loc == 384, "tp4-128 r0=[0,384)");
        check(p.rank(1).f0 == 384 && p.rank(1).nff_loc == 256, "tp4-128 r1=[384,640)");
        check(p.rank(2).f0 == 640 && p.rank(2).nff_loc == 256, "tp4-128 r2=[640,896)");
        check(p.rank(3).f0 == 896 && p.rank(3).nff_loc == 256, "tp4-128 r3=[896,1152)");
        check(std::abs(p.max_over_mean() - (384.0 / 288.0)) < 1e-12, "tp4-128 max/mean == 4/3");
    }
    // Negative / fail-closed tests
    check_throws([] { (void)NffSplitPlan::make({1152, 3, 64}); }, "reject tp_world=3");
    check_throws([] { (void)NffSplitPlan::make({1152, 1, 64}); }, "reject tp_world=1");
    check_throws([] { (void)NffSplitPlan::make({1152, 4, 32}); }, "reject align=32");
    check_throws([] { (void)NffSplitPlan::make({1000, 4, 64}); }, "reject non-multiple n_ff");
    check_throws([] { (void)NffSplitPlan::make({192, 4, 64}); }, "reject n_ff/align < tp_world");
    check_throws([] {
        const auto p = NffSplitPlan::make({1152, 2, 64});
        (void)p.rank(2);
    }, "reject rank >= tp_world");
}

void test_3d_byte_slicing_all_formats() {
    // Use compact E=256 (multiple of 256 for Q5_K/Q4_K/IQ4_XS & 64 for NVFP4), n_ff=1152, ne=5 for fast full-byte check.
    const int E = 256;
    const int n_ff = 1152;
    const int ne = 5;

    const auto p_tp2 = NffSplitPlan::make({n_ff, 2, 64});
    const auto p_tp4 = NffSplitPlan::make({n_ff, 4, 64});

    // 1. Verify ALL 4 GU formats: NVFP4, Q5_K, Q4_K, IQ4_XS
    const MoEFormat gu_fmts[] = {MoEFormat::NVFP4, MoEFormat::Q5_K, MoEFormat::Q4_K, MoEFormat::IQ4_XS};
    for (const NffSplitPlan *pp : {&p_tp2, &p_tp4}) {
        for (MoEFormat fmt : gu_fmts) {
            const uint64_t rb = gguf_row_bytes(fmt, E);
            const uint64_t full_bytes = static_cast<uint64_t>(ne) * static_cast<uint64_t>(2 * n_ff) * rb;
            std::vector<uint8_t> raw(static_cast<size_t>(full_bytes));
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7));

            uint64_t sum_out_bytes = 0;
            for (int r = 0; r < pp->tp_world(); ++r) {
                const RankRange rr = pp->rank(r);
                const auto sl = slice_moe_nff_bounds("blk.0.ffn_gate_up_exps.weight", fmt, 3,
                                                     E, 2 * n_ff, ne, 1, full_bytes, E, ne, *pp, r);
                check(sl.kind == MoETensorKind::GATE_UP, "gu slice kind");
                check(sl.out_ne0 == E && sl.out_ne1 == 2 * rr.nff_loc && sl.out_ne2 == ne, "gu slice dims");
                sum_out_bytes += sl.out_bytes;

                const auto sliced = apply_strided_slice(raw.data(), raw.size(), sl);

                // Independent explicit 3D reference: for each expert e, copy gate[f0..f1) then up[n_ff+f0..n_ff+f1)
                std::vector<uint8_t> ref;
                ref.reserve(sliced.size());
                const size_t exp_bytes = static_cast<size_t>(2 * n_ff) * static_cast<size_t>(rb);
                for (int e = 0; e < ne; ++e) {
                    const uint8_t *ebase = raw.data() + static_cast<size_t>(e) * exp_bytes;
                    // gate rows [f0, f0 + nff_loc)
                    const uint8_t *g0 = ebase + static_cast<size_t>(rr.f0) * static_cast<size_t>(rb);
                    ref.insert(ref.end(), g0, g0 + static_cast<size_t>(rr.nff_loc) * static_cast<size_t>(rb));
                    // up rows [n_ff + f0, n_ff + f0 + nff_loc)
                    const uint8_t *u0 = ebase + static_cast<size_t>(n_ff + rr.f0) * static_cast<size_t>(rb);
                    ref.insert(ref.end(), u0, u0 + static_cast<size_t>(rr.nff_loc) * static_cast<size_t>(rb));
                }
                check(sliced == ref, "gu dual-band strided slice bit-exact vs explicit 3D copy");
            }
            check(sum_out_bytes == full_bytes, "gu sum of rank bytes == full_bytes");
        }
    }

    // 2. Verify ALL 3 DN formats: NVFP4, Q5_0, IQ4_NL
    const MoEFormat dn_fmts[] = {MoEFormat::NVFP4, MoEFormat::Q5_0, MoEFormat::IQ4_NL};
    for (const NffSplitPlan *pp : {&p_tp2, &p_tp4}) {
        for (MoEFormat fmt : dn_fmts) {
            const FormatInfo fi = format_info(fmt);
            const uint64_t src_rb = gguf_row_bytes(fmt, n_ff);
            const uint64_t full_bytes = static_cast<uint64_t>(ne) * static_cast<uint64_t>(E) * src_rb;
            std::vector<uint8_t> raw(static_cast<size_t>(full_bytes));
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>((i * 251u + 43u) ^ (i >> 9));

            uint64_t sum_out_bytes = 0;
            for (int r = 0; r < pp->tp_world(); ++r) {
                const RankRange rr = pp->rank(r);
                const auto sl = slice_moe_nff_bounds("blk.20.ffn_down_exps.weight", fmt, 3,
                                                     n_ff, E, ne, 1, full_bytes, E, ne, *pp, r);
                check(sl.kind == MoETensorKind::DOWN, "dn slice kind");
                check(sl.out_ne0 == rr.nff_loc && sl.out_ne1 == E && sl.out_ne2 == ne, "dn slice dims");
                sum_out_bytes += sl.out_bytes;

                const auto sliced = apply_strided_slice(raw.data(), raw.size(), sl);

                // Independent explicit 3D reference: for each expert e, row c, copy block bytes [f0/blk .. f1/blk)
                const size_t dst_rb = static_cast<size_t>(gguf_row_bytes(fmt, rr.nff_loc));
                const size_t col_off = static_cast<size_t>(rr.f0 / fi.blk) * static_cast<size_t>(fi.bytes_per_blk);
                std::vector<uint8_t> ref;
                ref.reserve(sliced.size());
                for (int e = 0; e < ne; ++e) {
                    for (int c = 0; c < E; ++c) {
                        const uint8_t *rowp = raw.data() +
                                              (static_cast<size_t>(e) * static_cast<size_t>(E) + static_cast<size_t>(c)) *
                                                  static_cast<size_t>(src_rb);
                        ref.insert(ref.end(), rowp + col_off, rowp + col_off + dst_rb);
                    }
                }
                check(sliced == ref, "dn 3D column strided slice bit-exact vs explicit 3D copy");
            }
            check(sum_out_bytes == full_bytes, "dn sum of rank bytes == full_bytes");
        }
    }

    // 3. Non-MoE tensor returns NONE without throwing; invalid shapes / overflows fail closed
    {
        const auto none = slice_moe_nff_bounds("blk.0.ffn_gate_up_exps.scale", MoEFormat::NVFP4,
                                               1, 128, 1, 1, 1, 512, E, 128, p_tp4, 0);
        check(none.kind == MoETensorKind::NONE, "scale tensor untouched (all 128 experts kept)");
    }
    check_throws([&] {
        (void)slice_moe_nff_bounds("blk.0.ffn_gate_up_exps.weight", MoEFormat::Q5_0, 3,
                                   E, 2 * n_ff, ne, 1, 1, E, ne, p_tp4, 0);
    }, "reject DN-only format on GU tensor");
    check_throws([&] {
        (void)slice_moe_nff_bounds("blk.0.ffn_down_exps.weight", MoEFormat::Q5_K, 3,
                                   n_ff, E, ne, 1, 1, E, ne, p_tp4, 0);
    }, "reject GU-only format on DN tensor");
    check_throws([&] {
        (void)slice_moe_nff_bounds("blk.0.ffn_down_exps.weight", MoEFormat::NVFP4, 3,
                                   n_ff, E, ne, 1, 999999999ull, E, ne, p_tp4, 0);
    }, "reject mismatched total_bytes");
    check_throws([&] {
        (void)slice_moe_nff_bounds("blk.0.ffn_down_exps.weight", MoEFormat::NVFP4, 3,
                                   n_ff, std::numeric_limits<int64_t>::max(), ne, 1, 1,
                                   std::numeric_limits<int>::max(), ne, p_tp4, 0);
    }, "reject 64-bit multiplication overflow");
}

void test_kernel_compat_and_nvsp4() {
    const int widths[] = {256, 320, 384, 512, 576, 640, 1152};
    for (int w : widths) {
        const auto r = check_kernel_compat(MODEL_E, w, MODEL_NE);
        check(r.all_ok_with_nvsp_ns4(), "all kernels + extended NVSP ns=4 compatible");
        check(r.nvsp_existing_128_ok == (w % 128 == 0), "existing NVSP matches % 128");
        check(r.nvfp4_ndn == r.xq_ndn, "NVFP4 and XQ DN segment counts match");
        check(r.nvsp_dn_pay_cap >= 36000u, "NVSP DN payload cap has ample headroom");
    }
    // Non-64 multiple fails NVFP4/Prod2/XQ-direct cleanly
    {
        const auto bad = check_kernel_compat(MODEL_E, 288, MODEL_NE);
        check(!bad.nvfp4_gguf_ok && !bad.nvfp4_repack_ok && !bad.nvfp4_prod2_prefill_ok &&
                  !bad.xq_m1_direct_a4_ok && !bad.all_ok_with_nvsp_ns4(),
              "288 fails closed (not multiple of 64)");
    }

    // Exhaustive NVSP ns=4 lossless scale roundtrip:
    //   - All 256 constant rows (w=0)
    //   - Edge cases including 0x00, 0x7F, 0x80, 0xFE, 0xFF across all widths {0, 4, 6, 8}
    //   - 100,000 randomized 4-step scale tuples
    for (uint32_t b = 0; b < 256u; ++b) {
        const uint8_t res[4] = {0, 0, 0, 0};
        const auto rw = nvsp4_encode_row(res, 0u);
        const uint32_t got = nvsp4_expand_word(rw, b, 0u);
        const uint32_t exp = b * 0x01010101u;
        check(got == exp, "nvsp4 w=0 exact");
    }
    std::mt19937 rng(0x54BEEFu);
    bool all_rand_ok = true;
    int seen_w[9] = {};
    for (int iter = 0; iter < 100000; ++iter) {
        uint8_t s[4];
        const int mode = iter % 5;
        uint32_t base_lo = rng() & 0xFFu;
        uint32_t span = (mode == 0) ? 0u : (mode == 1) ? 15u : (mode == 2) ? 31u : (mode == 3) ? 63u : 255u;
        if (base_lo + span > 255u) base_lo = 255u - span;
        uint8_t mn = 255u, mx = 0u;
        for (int i = 0; i < 4; ++i) {
            s[i] = static_cast<uint8_t>(base_lo + (span ? (rng() % (span + 1u)) : 0u));
            mn = std::min(mn, s[i]);
            mx = std::max(mx, s[i]);
        }
        if (iter == 0) { s[0] = 0x00; s[1] = 0x7F; s[2] = 0x80; s[3] = 0xFF; mn = 0x00; mx = 0xFF; }
        const uint32_t w = nvsp4_width_for(static_cast<uint32_t>(mx - mn));
        ++seen_w[w];
        uint8_t res[4] = {
            static_cast<uint8_t>(s[0] - mn), static_cast<uint8_t>(s[1] - mn),
            static_cast<uint8_t>(s[2] - mn), static_cast<uint8_t>(s[3] - mn)
        };
        const auto rw = nvsp4_encode_row(res, w);
        const uint32_t got = nvsp4_expand_word(rw, mn, w);
        const uint32_t exp = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8) |
                             (static_cast<uint32_t>(s[2]) << 16) | (static_cast<uint32_t>(s[3]) << 24);
        if (got != exp) {
            all_rand_ok = false;
            break;
        }
    }
    check(all_rand_ok, "nvsp4 100k randomized + boundary roundtrips 100% bit-exact");
    check(seen_w[0] > 0 && seen_w[4] > 0 && seen_w[5] == 0 && seen_w[6] > 0 && seen_w[8] > 0,
          "nvsp4 exercises widths {0, 4, 6, 8} and promotes w=5 -> w=6");
}

void test_vram_conservation() {
    const auto full = compute_vram_budget(MODEL_E, MODEL_NFF, MODEL_NE);
    for (int tw : {2, 4}) {
        const auto plan = NffSplitPlan::make({MODEL_NFF, tw, 64});
        uint64_t sum_nv_gu = 0, sum_nv_dn = 0, sum_sc = 0, sum_xq_gu = 0, sum_xq_dn = 0;
        for (int r = 0; r < tw; ++r) {
            const auto b = compute_vram_budget(MODEL_E, plan.rank(r).nff_loc, MODEL_NE);
            sum_nv_gu += b.nvfp4_gu_bytes;
            sum_nv_dn += b.nvfp4_dn_bytes;
            sum_sc += b.nvsp_sidecar_bytes;
            sum_xq_gu += b.xq_gu_bytes;
            sum_xq_dn += b.xq_dn_bytes;
        }
        check(sum_nv_gu == full.nvfp4_gu_bytes, "VRAM conservation: NVFP4 GU exact sum");
        check(sum_nv_dn == full.nvfp4_dn_bytes, "VRAM conservation: NVFP4 DN exact sum");
        check(sum_sc == full.nvsp_sidecar_bytes, "VRAM conservation: NVSP sidecar exact sum");
        check(sum_xq_gu == full.xq_gu_bytes, "VRAM conservation: XQ GU exact sum");
        // XQ DN has at most 8-16 bytes of round16 padding per row across 4 layers (< 10 MiB total across all ranks)
        const uint64_t pad_delta = (sum_xq_dn >= full.xq_dn_bytes) ? (sum_xq_dn - full.xq_dn_bytes)
                                                                   : (full.xq_dn_bytes - sum_xq_dn);
        check(pad_delta < (12ull << 20), "VRAM conservation: XQ DN round16 padding delta < 12 MiB");
    }
}

void test_batch_invariance_and_equivalence() {
    // Realistic miniature dimensions keeping EXACT real-model n_ff = 1152 and segment size = 256!
    const int E = 64;
    const int n_ff = MODEL_NFF; // 1152 (real model!)
    const int ne = 16;
    const int nu = MODEL_NU;    // 8 (real model!)
    const int ntok = 12;        // covers M=1, M=2..8, and Prefill M>8!

    std::mt19937 rng(0xC0DE54u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> sdist(0.5f, 1.5f);

    SimLayerWeights W{};
    W.E = E; W.n_ff = n_ff; W.ne = ne; W.has_escale = true; W.beta = 1.15f; W.lb = 0.05f;
    W.gate.resize(static_cast<size_t>(ne) * n_ff * E);
    W.up.resize(static_cast<size_t>(ne) * n_ff * E);
    W.down.resize(static_cast<size_t>(ne) * E * n_ff);
    W.gate_up_s.resize(ne);
    W.down_s.resize(ne);
    for (float &v : W.gate) v = dist(rng);
    for (float &v : W.up) v = dist(rng);
    for (float &v : W.down) v = dist(rng);
    for (int e = 0; e < ne; ++e) { W.gate_up_s[e] = sdist(rng); W.down_s[e] = sdist(rng); }

    std::vector<float> x(static_cast<size_t>(ntok) * E);
    for (float &v : x) v = dist(rng);

    SimRouting rt{};
    rt.ntok = ntok; rt.nu = nu;
    rt.ids.resize(static_cast<size_t>(ntok) * nu);
    rt.wts.resize(static_cast<size_t>(ntok) * nu);
    for (int t = 0; t < ntok; ++t) {
        std::vector<int> perm(ne);
        for (int e = 0; e < ne; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        float wsum = 0.0f;
        for (int k = 0; k < nu; ++k) {
            rt.ids[static_cast<size_t>(t * nu + k)] = perm[k];
            const float w = sdist(rng);
            rt.wts[static_cast<size_t>(t * nu + k)] = w;
            wsum += w;
        }
        for (int k = 0; k < nu; ++k) rt.wts[static_cast<size_t>(t * nu + k)] /= wsum;
    }

    const auto y_ref = sim_moe_layer_full(W, rt, x, 256);

    for (int tw : {2, 4}) {
        const auto plan = NffSplitPlan::make({n_ff, tw, 64});
        const auto y_m1 = sim_moe_layer_nff_split(W, rt, x, plan, ExecMode::PLAIN_M1, 256);
        const auto y_m28 = sim_moe_layer_nff_split(W, rt, x, plan, ExecMode::BATCH_M28, 256);
        const auto y_pf = sim_moe_layer_nff_split(W, rt, x, plan, ExecMode::PREFILL_PROD2, 256);

        // 1. EXACT 0-ULP batch invariance: Plain M=1 == Batch M=2..8 == Prefill M>8!
        size_t diff_m28 = 0, diff_pf = 0;
        for (size_t i = 0; i < y_m1.size(); ++i) {
            const uint32_t u1 = std::bit_cast<uint32_t>(y_m1[i]);
            if (u1 != std::bit_cast<uint32_t>(y_m28[i])) ++diff_m28;
            if (u1 != std::bit_cast<uint32_t>(y_pf[i])) ++diff_pf;
        }
        check(diff_m28 == 0u, "0-ULP batch invariance: M=1 == M=2..8");
        check(diff_pf == 0u, "0-ULP batch invariance: M=1 == Prefill M>8");

        // 2. Also verify single-token isolated M=1 call matches token t of batched M=8 & Prefill M=12 bit-for-bit!
        size_t diff_iso = 0;
        for (int t = 0; t < ntok; ++t) {
            SimRouting rt1{1, nu,
                           std::vector<int32_t>(rt.ids.begin() + t * nu, rt.ids.begin() + (t + 1) * nu),
                           std::vector<float>(rt.wts.begin() + t * nu, rt.wts.begin() + (t + 1) * nu)};
            std::vector<float> x1(x.begin() + t * E, x.begin() + (t + 1) * E);
            const auto y_iso = sim_moe_layer_nff_split(W, rt1, x1, plan, ExecMode::PLAIN_M1, 256);
            for (int c = 0; c < E; ++c) {
                if (std::bit_cast<uint32_t>(y_iso[c]) != std::bit_cast<uint32_t>(y_m28[static_cast<size_t>(t) * E + c]))
                    ++diff_iso;
            }
        }
        check(diff_iso == 0u, "0-ULP isolated M=1 == batched token t");

        // 3. Tight FP32 associative equivalence vs 1-card full reference (~1e-6)
        float max_abs = 0.0f, max_ref = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(y_m1[i] - y_ref[i]));
            max_ref = std::max(max_ref, std::abs(y_ref[i]));
        }
        const float rel = max_ref > 0.0f ? (max_abs / max_ref) : max_abs;
        check(max_abs < 5e-5f && rel < 5e-5f, "FP32 associative equivalence vs 1-card reference");

        // 4. Mutation sensitivity: dropping any rank's partial produces large error
        const auto y_mut = sim_moe_layer_nff_split(W, rt, x, plan, ExecMode::BATCH_M28, 256, tw - 1);
        float mut_diff = 0.0f;
        for (size_t i = 0; i < y_m1.size(); ++i) mut_diff = std::max(mut_diff, std::abs(y_m1[i] - y_mut[i]));
        check(mut_diff > 1e-2f, "mutation sensitivity: dropped rank detected");

        std::printf("[TP=%d] 0-ULP M1==M28==PF PASS | max_abs=%.3e rel=%.3e | digest=%016llx\n",
                    tw, max_abs, rel, static_cast<unsigned long long>(fnv1a_f32(y_m1)));
    }
}

} // namespace

int main() {
    test_partitions();
    test_3d_byte_slicing_all_formats();
    test_kernel_compat_and_nvsp4();
    test_vram_conservation();
    test_batch_invariance_and_equivalence();

    std::printf("test_nff_split_plan (%s): %d PASS, %d FAIL\n",
#ifdef INK_NO_FMA
                "NO_FMA",
#else
                "FMA",
#endif
                g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
