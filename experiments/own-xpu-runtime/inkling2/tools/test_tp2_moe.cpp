// test_tp2_moe.cpp: Host ASan+UBSan verification for Win #45 (src/tp2_moe.hpp).
// Numerical contract under opt-in INK_TP2=<c0>,<c1>:
//   - Default 1xB70 remains 100% bit-exact (0 ULP).
//   - Opt-in INK_TP2 uses local weighted partial reduction + identical (card0 + card1) add-reduce:
//     guarantees 0-ULP batch invariance across M=1..8 (both NVFP4 segmented and XQ flat) and 0-ULP Card0==Card1
//     lockstep identity, with expected ~1e-7 associative FP32 rounding vs 1-card sequential 0..7 slot order.
#define INK_TP2M_HOST_ONLY 1
#include "../src/tp2_moe.hpp"
#undef INK_TP2M_HOST_ONLY

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tp2m = ink::tp2m;

static uint64_t g_checks = 0;
static uint64_t g_words = 0;
static uint64_t g_fails = 0;
static uint64_t g_digest = 0xcbf29ce484222325ull;

static void mix_u64(uint64_t v) noexcept {
    g_digest ^= v;
    g_digest *= 0x100000001b3ull;
}

static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

template <class F>
static void must_throw_msg(F &&f, const char *substr, const char *what) {
    bool matched = false;
    std::string got;
    try {
        f();
    } catch (const std::exception &e) {
        got = e.what();
        matched = (std::strstr(e.what(), substr) != nullptr);
    }
    ++g_checks;
    if (!matched) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s (expected substr '%s', got '%s')\n", what, substr, got.c_str());
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

// Verbatim fz::ffn_tail reference (src/fused.hpp:29-39, 376-395) from pre-combined moe_sum[t, c].
static void ref_ffn_tail_from_comb(const float *moe_sum, const float *st_in, float *st_out, int off,
                                   const float *cw, float scale, float *ffn_out, const float *fi,
                                   float *out, int E, int ntok, float *st_tok, size_t sst) {
    for (int t = 0; t < ntok; ++t) {
        for (int c = 0; c < E; ++c) {
            float win[4];
            for (int i = 0; i < 4; ++i) {
                const int tt = t - 3 + i;
                win[i] = tt >= 0 ? moe_sum[static_cast<size_t>(tt) * E + c]
                                 : st_in[static_cast<size_t>(off + c) * 3 + (3 + tt)];
            }
            float s = 0.0f;
            for (int i = 0; i < 4; ++i) s = tp2m::mac_f32(s, win[i], cw[c * 4 + i]);
            const float o = tp2m::mul_f32(tp2m::add_f32(win[3], s), scale);
            const size_t idx = static_cast<size_t>(t) * E + c;
            ffn_out[idx] = o;
            out[idx] = tp2m::add_f32(fi[idx], o);
            if (t == ntok - 1) {
                for (int k = 0; k < 3; ++k) st_out[static_cast<size_t>(off + c) * 3 + k] = win[1 + k];
            } else if (st_tok) {
                for (int k = 0; k < 3; ++k) st_tok[static_cast<size_t>(t) * sst + static_cast<size_t>(off + c) * 3 + k] = win[1 + k];
            }
        }
    }
}

static void gen_routes(int ntok, std::vector<int32_t> &ids, std::vector<float> &wts, Rng &rng, int mode) {
    ids.assign(static_cast<size_t>(ntok * tp2m::NU_SLOTS), 0);
    wts.assign(static_cast<size_t>(ntok * tp2m::NU_SLOTS), 0.0f);
    for (int t = 0; t < ntok; ++t) {
        std::array<bool, tp2m::NE_EXPERTS> used{};
        float sum = 0.0f;
        for (int k = 0; k < tp2m::NU_SLOTS; ++k) {
            int e = 0;
            if (mode == 1) {
                do { e = static_cast<int>(rng.next() % 64u); } while (used[e]);
            } else if (mode == 2) {
                do { e = 64 + static_cast<int>(rng.next() % 64u); } while (used[e]);
            } else {
                do {
                    e = (rng.next() % 100u < 70u) ? static_cast<int>((rng.next() % 32u) * 4u + (rng.next() % 2u))
                                                  : static_cast<int>(rng.next() % 128u);
                } while (used[e]);
            }
            used[e] = true;
            ids[static_cast<size_t>(t * tp2m::NU_SLOTS + k)] = e;
            const float w = rng.uniform(0.05f, 1.0f);
            wts[static_cast<size_t>(t * tp2m::NU_SLOTS + k)] = w;
            sum += w;
        }
        for (int k = 0; k < tp2m::NU_SLOTS; ++k) wts[static_cast<size_t>(t * tp2m::NU_SLOTS + k)] /= sum;
    }
}

static void run_half_host(int M, int E, int NSEG, int e_lo, int e_hi,
                          const std::vector<int32_t> &ids, const std::vector<float> &wts,
                          const std::vector<float> &escale, const std::vector<float> &seg_val_slice,
                          std::vector<float> &y_half, int &out_ntiles,
                          int mut_filter = 0, int mut_comb = 0, bool force_flat = false) {
    const int K = M * tp2m::NU_SLOTS;
    const bool seg = (!force_flat && M > 1);
    std::vector<int32_t> ntiles(1, -99), tile_exp(K, -1), tile_s0(K, -1), tile_n(K, -1), slots(K, -1), sloc(K, -99);
    const auto fp = tp2m::FilterPlan::make({ids.data(), ids.size(), ntiles.data(), 1, tile_exp.data(), (size_t)K,
                                          tile_s0.data(), (size_t)K, tile_n.data(), (size_t)K, slots.data(), (size_t)K,
                                          sloc.data(), (size_t)K, M, e_lo, e_hi});
    if (mut_filter == 4) tp2m::eval_filter_host<4>(fp);
    else tp2m::eval_filter_host<0>(fp);
    out_ntiles = ntiles[0];

    std::vector<float> y_src;
    if (!seg) {
        y_src.assign(static_cast<size_t>(K * E), 0.0f);
        for (int s = 0; s < K; ++s) {
            if (sloc[s] < 0) continue;
            for (int c = 0; c < E; ++c) {
                float tot = 0.0f;
                for (int g = 0; g < NSEG; ++g)
                    tot = tp2m::add_f32(tot, seg_val_slice[(static_cast<size_t>(s) * NSEG + g) * E + c]);
                y_src[static_cast<size_t>(s) * E + c] = tot;
            }
        }
    } else {
        y_src.assign(static_cast<size_t>(K) * NSEG * tp2m::M_MAX * E, 0.0f);
        for (int s = 0; s < K; ++s) {
            const int loc = sloc[s];
            if (loc < 0) continue;
            const int tl = loc >> 4, r = loc & 15;
            for (int g = 0; g < NSEG; ++g)
                for (int c = 0; c < E; ++c)
                    y_src[(static_cast<size_t>(tl * NSEG + g) * tp2m::M_MAX + r) * E + c] =
                        seg_val_slice[(static_cast<size_t>(s) * NSEG + g) * E + c];
        }
    }

    y_half.assign(static_cast<size_t>(M * E), std::bit_cast<float>(0x7FC06B6Bu));
    const auto cp = tp2m::CombinePlan::make({y_src.data(), y_src.size(), sloc.data(), sloc.size(), ids.data(), ids.size(),
                                           wts.data(), wts.size(), escale.data(), escale.size(), y_half.data(), y_half.size(),
                                           M, E, seg ? K : 0, seg ? NSEG : 0, seg ? tp2m::M_MAX : 0, seg});
    if (mut_comb == 1) tp2m::eval_combine_host<1>(cp);
    else if (mut_comb == 2) tp2m::eval_combine_host<2>(cp);
    else tp2m::eval_combine_host<0>(cp);
}

static void test_conv_tail_exactness() {
    constexpr int E = 64, OFF = 48;
    const size_t st_len = static_cast<size_t>(OFF + E) * 3u;
    const size_t sst = st_len + 16u;
    const float scale = 1.0f / std::sqrt(5.0f); // fz::conv_scale(false)
    Rng rng(0x45C00001ull);

    std::vector<float> st_in(st_len), cw(static_cast<size_t>(E * 4));
    for (float &v : st_in) v = rng.uniform(-1.0f, 1.0f);
    for (float &v : cw) v = rng.uniform(-0.5f, 0.5f);

    for (int M = 1; M <= tp2m::M_MAX; ++M) {
        std::vector<float> ms(static_cast<size_t>(M * E)), fi(static_cast<size_t>(M * E));
        for (float &v : ms) v = rng.uniform(-2.0f, 2.0f);
        for (float &v : fi) v = rng.uniform(-2.0f, 2.0f);
        ms[0] = -0.0f;

        for (bool use_st_tok : {false, true}) {
            if (M == 1 && use_st_tok) continue;
            const size_t stk_cap = use_st_tok ? static_cast<size_t>(M - 1) * sst : 0u;
            const float sent = std::bit_cast<float>(0x7FC0A1A1u);
            std::vector<float> so_ref(st_len, sent), fo_ref(ms.size(), sent), out_ref(ms.size(), sent), stk_ref(stk_cap, sent);
            std::vector<float> so_got(st_len, sent), fo_got(ms.size(), sent), out_got(ms.size(), sent), stk_got(stk_cap, sent);

            ref_ffn_tail_from_comb(ms.data(), st_in.data(), so_ref.data(), OFF, cw.data(), scale,
                                   fo_ref.data(), fi.data(), out_ref.data(), E, M,
                                   use_st_tok ? stk_ref.data() : nullptr, use_st_tok ? sst : 0u);

            tp2m::ConvTailSpec cs{};
            cs.moe_sum = ms.data(); cs.moe_sum_cap = ms.size();
            cs.st_in = st_in.data(); cs.st_in_cap = st_in.size();
            cs.st_out = so_got.data(); cs.st_out_cap = so_got.size();
            cs.cw = cw.data(); cs.cw_cap = cw.size();
            cs.fi = fi.data(); cs.fi_cap = fi.size();
            cs.ffn_out = fo_got.data(); cs.ffn_out_cap = fo_got.size();
            cs.out = out_got.data(); cs.out_cap = out_got.size();
            cs.st_tok = use_st_tok ? stk_got.data() : nullptr;
            cs.st_tok_cap = stk_cap;
            cs.sst = use_st_tok ? sst : 0u;
            cs.off = OFF; cs.E = E; cs.ntok = M; cs.scale = scale;

            const auto plan = tp2m::ConvTailPlan::make(cs);
            tp2m::eval_conv_tail_host<0>(plan);

            const bool exact =
                std::memcmp(fo_got.data(), fo_ref.data(), fo_ref.size() * sizeof(float)) == 0 &&
                std::memcmp(out_got.data(), out_ref.data(), out_ref.size() * sizeof(float)) == 0 &&
                std::memcmp(so_got.data(), so_ref.data(), so_ref.size() * sizeof(float)) == 0 &&
                (!use_st_tok || std::memcmp(stk_got.data(), stk_ref.data(), stk_ref.size() * sizeof(float)) == 0);
            check(exact, "TP2ConvTailK 0-ULP bit-identical to fz::ffn_tail (incl. st_out & st_tok sentinels)");
            for (float v : out_got) { mix_u64(std::bit_cast<uint32_t>(v)); ++g_words; }

            if (M == 4 && use_st_tok) {
                std::vector<float> fo_m(ms.size()), out_m(ms.size()), so_m(st_len), stk_m(stk_cap);
                auto cm = cs;
                cm.ffn_out = fo_m.data(); cm.out = out_m.data(); cm.st_out = so_m.data(); cm.st_tok = stk_m.data();
                tp2m::eval_conv_tail_host<5>(tp2m::ConvTailPlan::make(cm));
                check(std::memcmp(out_m.data(), out_ref.data(), out_ref.size() * sizeof(float)) != 0,
                      "MUT=5 (drop conv tap 3) caught");
            }
        }
    }
}

static void test_tp2_moe_and_batch_invariance() {
    constexpr int E = 64, NSEG = 5;
    Rng rng(0x45A00001ull);
    std::vector<float> escale(tp2m::NE_EXPERTS);
    for (float &v : escale) v = rng.uniform(0.5f, 2.0f);
    std::vector<int32_t> ids8;
    std::vector<float> wts8;
    gen_routes(8, ids8, wts8, rng, 0);
    std::vector<float> seg_val(static_cast<size_t>(8 * 8 * NSEG * E));
    for (float &v : seg_val) v = rng.uniform(-1.5f, 1.5f);
    seg_val[0] = -0.0f;

    std::array<std::vector<float>, 8> tok_m1_ref;
    for (int t = 0; t < 8; ++t) {
        const size_t s0 = static_cast<size_t>(t * tp2m::NU_SLOTS);
        std::vector<int32_t> id1(ids8.begin() + s0, ids8.begin() + s0 + tp2m::NU_SLOTS);
        std::vector<float> wt1(wts8.begin() + s0, wts8.begin() + s0 + tp2m::NU_SLOTS);
        std::vector<float> sv1(seg_val.begin() + static_cast<size_t>(s0 * NSEG * E),
                               seg_val.begin() + static_cast<size_t>((s0 + tp2m::NU_SLOTS) * NSEG * E));
        std::vector<float> ya1, yb1;
        int nta = 0, ntb = 0;
        run_half_host(1, E, NSEG, 0, 64, id1, wt1, escale, sv1, ya1, nta);
        run_half_host(1, E, NSEG, 64, tp2m::NE_EXPERTS, id1, wt1, escale, sv1, yb1, ntb);
        tok_m1_ref[t].assign(E, 0.0f);
        tp2m::eval_add_host<0>(tp2m::AddPlan::make({ya1.data(), ya1.size(), yb1.data(), yb1.size(),
                                                tok_m1_ref[t].data(), tok_m1_ref[t].size(), tok_m1_ref[t].size()}));
    }

    for (int M = 1; M <= tp2m::M_MAX; ++M) {
        const int K = M * tp2m::NU_SLOTS;
        std::vector<int32_t> ids(ids8.begin(), ids8.begin() + K);
        std::vector<float> wts(wts8.begin(), wts8.begin() + K);
        std::vector<float> sv(seg_val.begin(), seg_val.begin() + static_cast<size_t>(K * NSEG * E));
        std::vector<float> ya, yb, y_tp2(static_cast<size_t>(M * E)), y_ctrl;
        int nta = 0, ntb = 0, ntc = 0;
        run_half_host(M, E, NSEG, 0, 64, ids, wts, escale, sv, ya, nta);
        run_half_host(M, E, NSEG, 64, tp2m::NE_EXPERTS, ids, wts, escale, sv, yb, ntb);
        run_half_host(M, E, NSEG, 0, tp2m::NE_EXPERTS, ids, wts, escale, sv, y_ctrl, ntc);
        tp2m::eval_add_host<0>(tp2m::AddPlan::make({ya.data(), ya.size(), yb.data(), yb.size(), y_tp2.data(), y_tp2.size(), y_tp2.size()}));

        size_t diffs = 0;
        for (int t = 0; t < M; ++t)
            for (int c = 0; c < E; ++c)
                diffs += (std::bit_cast<uint32_t>(y_tp2[static_cast<size_t>(t * E + c)]) != std::bit_cast<uint32_t>(tok_m1_ref[t][c]));
        check(diffs == 0, "0 ULP batch-invariance ALL M=1..8 ALL tokens");

        float max_abs = 0.0f;
        bool fin = true;
        for (size_t i = 0; i < y_tp2.size(); ++i) {
            if (!std::isfinite(y_tp2[i]) || !std::isfinite(y_ctrl[i])) fin = false;
            max_abs = std::max(max_abs, std::fabs(y_tp2[i] - y_ctrl[i]));
            mix_u64(std::bit_cast<uint32_t>(y_tp2[i]));
            ++g_words;
        }
        check(fin && max_abs < 1e-5f, "TP2 split sum close to 1-card sequential");

        if (M == 4) {
            std::vector<float> ya_m, yb_m, y_m(y_tp2.size());
            run_half_host(M, E, NSEG, 0, 64, ids, wts, escale, sv, ya_m, nta, 0, 1);
            run_half_host(M, E, NSEG, 64, 128, ids, wts, escale, sv, yb_m, ntb, 0, 1);
            tp2m::eval_add_host<0>(tp2m::AddPlan::make({ya_m.data(), ya_m.size(), yb_m.data(), yb_m.size(), y_m.data(), y_m.size(), y_m.size()}));
            check(std::memcmp(y_m.data(), y_tp2.data(), y_m.size() * sizeof(float)) != 0, "MUT=1 caught");

            run_half_host(M, E, NSEG, 0, 64, ids, wts, escale, sv, ya_m, nta, 0, 2);
            run_half_host(M, E, NSEG, 64, 128, ids, wts, escale, sv, yb_m, ntb, 0, 2);
            tp2m::eval_add_host<0>(tp2m::AddPlan::make({ya_m.data(), ya_m.size(), yb_m.data(), yb_m.size(), y_m.data(), y_m.size(), y_m.size()}));
            check(std::memcmp(y_m.data(), y_tp2.data(), y_m.size() * sizeof(float)) != 0, "MUT=2 caught");

            tp2m::eval_add_host<3>(tp2m::AddPlan::make({ya.data(), ya.size(), yb.data(), yb.size(), y_m.data(), y_m.size(), y_m.size()}));
            check(std::memcmp(y_m.data(), y_tp2.data(), y_m.size() * sizeof(float)) != 0, "MUT=3 caught");
        }

        // Also test flat multi-row M=2..8 (segmented=false, covering XQ layers 20-23!)
        if (M >= 2) {
            std::vector<float> ya_f, yb_f, y_tp2_f(static_cast<size_t>(M * E));
            int ntaf = 0, ntbf = 0;
            run_half_host(M, E, NSEG, 0, 64, ids, wts, escale, sv, ya_f, ntaf, 0, 0, true);
            run_half_host(M, E, NSEG, 64, tp2m::NE_EXPERTS, ids, wts, escale, sv, yb_f, ntbf, 0, 0, true);
            tp2m::eval_add_host<0>(tp2m::AddPlan::make({ya_f.data(), ya_f.size(), yb_f.data(), yb_f.size(),
                                                        y_tp2_f.data(), y_tp2_f.size(), y_tp2_f.size()}));
            size_t diffs_f = 0;
            for (int t = 0; t < M; ++t)
                for (int c = 0; c < E; ++c)
                    diffs_f += (std::bit_cast<uint32_t>(y_tp2_f[static_cast<size_t>(t * E + c)]) !=
                                std::bit_cast<uint32_t>(tok_m1_ref[t][c]));
            check(diffs_f == 0, "0 ULP batch-invariance flat multi-row M=2..8 (XQ layers 20-23)");
        }
    }

    // Empty-partition exactness (both segmented NVFP4 and flat XQ multi-row)
    for (bool flat_mode : {false, true}) {
        for (int mode : {1, 2}) {
            std::vector<int32_t> ids;
            std::vector<float> wts;
            gen_routes(4, ids, wts, rng, mode);
            const int K = 4 * tp2m::NU_SLOTS;
            std::vector<float> sv(seg_val.begin(), seg_val.begin() + static_cast<size_t>(K * NSEG * E));
            std::vector<float> ya, yb, y_tp2(static_cast<size_t>(4 * E)), y_ctrl;
            int nta = 0, ntb = 0, ntc = 0;
            run_half_host(4, E, NSEG, 0, 64, ids, wts, escale, sv, ya, nta, 0, 0, flat_mode);
            run_half_host(4, E, NSEG, 64, 128, ids, wts, escale, sv, yb, ntb, 0, 0, flat_mode);
            run_half_host(4, E, NSEG, 0, 128, ids, wts, escale, sv, y_ctrl, ntc, 0, 0, flat_mode);
            tp2m::eval_add_host<0>(tp2m::AddPlan::make({ya.data(), ya.size(), yb.data(), yb.size(), y_tp2.data(), y_tp2.size(), y_tp2.size()}));
            bool eq = true;
            for (size_t i = 0; i < y_tp2.size(); ++i)
                if (!std::isfinite(y_tp2[i]) || !std::isfinite(y_ctrl[i]) || y_tp2[i] != y_ctrl[i]) eq = false;
            check(eq && (mode == 1 ? ntb == 0 : nta == 0), "empty-partition exact value equality");
            if (!flat_mode && mode == 2) {
                ids[0] = 64;
                int nt_mut = 0;
                std::vector<float> ym;
                run_half_host(4, E, NSEG, 0, 64, ids, wts, escale, sv, ym, nt_mut, 4, 0, false);
                check(nt_mut > 0, "MUT=4 caught");
            }
        }
    }
}

static void test_argmax_merge_and_parser() {
    // Argmax tie-break: Card 0 lower index wins exact ties, Card 1 strictly larger wins
    check(tp2m::merge_argmax_pair(5.0f, 12, 4.9f, 99, 100512) == 12, "argmax Card 0 higher wins");
    check(tp2m::merge_argmax_pair(5.0f, 12, 5.0f, 0, 100512) == 12, "argmax exact tie -> Card 0 lower index wins");
    check(tp2m::merge_argmax_pair(5.0f, 12, 5.1f, 7, 100512) == 100519, "argmax Card 1 strictly higher wins");
    check(tp2m::merge_argmax_pair(-100.0f, 3, -50.0f, 10, 100512) == 100522, "argmax negative values handled");

    // Strict INK_TP2 parser
    int c0 = -1, c1 = -1;
    check(!tp2m::parse_tp2_cards(nullptr, 6, c0, c1), "null INK_TP2 disabled");
    check(!tp2m::parse_tp2_cards("", 6, c0, c1), "empty INK_TP2 disabled");
    check(!tp2m::parse_tp2_cards("0", 6, c0, c1), "0 INK_TP2 disabled");
    check(tp2m::parse_tp2_cards("0,1", 6, c0, c1) && c0 == 0 && c1 == 1, "parse 0,1");
    check(tp2m::parse_tp2_cards("2,5", 6, c0, c1) && c0 == 2 && c1 == 5, "parse 2,5");
    must_throw_msg([&] { (void)tp2m::parse_tp2_cards("1", 6, c0, c1); }, "expected '<card0>,<card1>'", "reject single card");
    must_throw_msg([&] { (void)tp2m::parse_tp2_cards("0,1,2", 6, c0, c1); }, "expected '<card0>,<card1>'", "reject 3 cards");
    must_throw_msg([&] { (void)tp2m::parse_tp2_cards("2,2", 6, c0, c1); }, "distinct", "reject equal cards");
    must_throw_msg([&] { (void)tp2m::parse_tp2_cards("0,6", 6, c0, c1); }, "out of range", "reject card >= n_gpus");
    must_throw_msg([&] { (void)tp2m::parse_tp2_cards("a,1", 6, c0, c1); }, "non-digit", "reject non-digit");
    must_throw_msg([&] { (void)tp2m::parse_tp2_cards("-1,1", 6, c0, c1); }, "non-digit", "reject negative");
}

static void test_bridge_concurrency_and_abort() {
    tp2m::Bridge br;
    br.init(64, 100512, 64);

    // 1. 48-layer mixed TP/replicated alternation stress test (1-barrier-per-exchange with (exch_idx++) & 1)
    bool ok = true;
    br.bar.reset();
    br.worker.run_pair(
        [&]() {
            int exch_idx = 0;
            for (int l = 0; l < 48; ++l) {
                // Skip non-uniform subset (replicated layers) so l & 1 would collide, while (exch_idx++) & 1 alternates cleanly!
                if ((l % 3) == 1 || l == 10 || l == 27) continue;
                const int buf = tp2m::next_exchange_slot(exch_idx);
                br.h_y[0][buf][0] = static_cast<float>(l * 2 + 1);
                br.bar.arrive("mixed_tp2_rank0");
                const float peer = br.h_y[1][buf][0];
                if (peer != static_cast<float>(l * 2 + 2)) ok = false;
            }
            br.h_amx_v[0][0] = 3.0f; br.h_amx_i[0][0] = 42;
        },
        [&]() {
            int exch_idx = 0;
            for (int l = 0; l < 48; ++l) {
                if ((l % 3) == 1 || l == 10 || l == 27) continue;
                const int buf = tp2m::next_exchange_slot(exch_idx);
                br.h_y[1][buf][0] = static_cast<float>(l * 2 + 2);
                br.bar.arrive("mixed_tp2_rank1");
                const float peer = br.h_y[0][buf][0];
                if (peer != static_cast<float>(l * 2 + 1)) ok = false;
            }
            br.h_amx_v[1][0] = 4.0f; br.h_amx_i[1][0] = 9;
        });
    br.merge_greedy(1);
    check(ok && br.merged_ids[0] == 100521, "48-layer mixed TP/replicated 1-barrier alternation + merge_greedy");

    // 2. Abort-on-error deadlock test: Rank 1 throws root cause -> aborts barrier -> Rank 0 wakes with PeerAbortedError ->
    //    run_pair MUST propagate Rank 1's originating root cause (NOT mask it with Rank 0's PeerAbortedError)!
    br.bar.reset();
    must_throw_msg(
        [&]() {
            br.worker.run_pair(
                [&]() {
                    br.bar.arrive("rank0_secondary_abort");
                },
                [&]() {
                    br.bar.abort();
                    throw std::runtime_error("rank1_root_cause");
                });
        },
        "rank1_root_cause", "abort-on-error propagates Rank 1 originating root cause");

    // 3. Reverse abort-on-error: Rank 0 throws root cause -> aborts barrier -> Rank 1 wakes with PeerAbortedError ->
    //    run_pair MUST propagate Rank 0's originating root cause!
    br.bar.reset();
    must_throw_msg(
        [&]() {
            br.worker.run_pair(
                [&]() {
                    br.bar.abort();
                    throw std::runtime_error("rank0_root_cause");
                },
                [&]() {
                    br.bar.arrive("rank1_secondary_abort");
                });
        },
        "rank0_root_cause", "abort-on-error propagates Rank 0 originating root cause");
}

static void test_negative_plans() {
    constexpr int M = 4, E = 64, OFF = 16;
    const size_t st_len = static_cast<size_t>(OFF + E) * 3u;
    alignas(64) float ms[M * E]{}, si[240]{}, so[240]{}, cw[E * 4]{}, fi[M * E]{}, fo[M * E]{}, out[M * E]{}, stk[3 * 240]{};
    alignas(64) uint8_t misbuf[64]{};

    tp2m::ConvTailSpec cs{ms, M * E, si, st_len, so, st_len, cw, E * 4, fi, M * E, fo, M * E, out, M * E, stk, 3 * st_len, st_len, OFF, E, M, 0.5f};
    check(tp2m::ConvTailPlan::make(cs).valid(), "baseline ConvTailPlan valid");
    { auto x = cs; x.st_tok = nullptr; x.st_tok_cap = 0; x.sst = 0; check(tp2m::ConvTailPlan::make(x).valid(), "null st_tok valid"); }
    { auto x = cs; x.st_tok = nullptr; x.st_tok_cap = 1; x.sst = 0; must_throw_msg([&] { (void)tp2m::ConvTailPlan::make(x); }, "null st_tok", "reject null st_tok nonzero cap"); }
    { auto x = cs; x.st_out = si; must_throw_msg([&] { (void)tp2m::ConvTailPlan::make(x); }, "overlaps input", "reject st_out == st_in"); }
    { auto x = cs; x.out = fo; must_throw_msg([&] { (void)tp2m::ConvTailPlan::make(x); }, "outputs overlap", "reject out == ffn_out"); }
    { auto x = cs; x.out = reinterpret_cast<float *>(misbuf + 1); must_throw_msg([&] { (void)tp2m::ConvTailPlan::make(x); }, "misaligned", "reject misaligned out"); }
    { auto x = cs; x.scale = std::numeric_limits<float>::quiet_NaN(); must_throw_msg([&] { (void)tp2m::ConvTailPlan::make(x); }, "finite", "reject NaN scale"); }
    { auto x = cs; x.moe_sum_cap = std::numeric_limits<size_t>::max(); must_throw_msg([&] { (void)tp2m::ConvTailPlan::make(x); }, "span overflow", "reject SIZE_MAX"); }
}

int main() {
    test_conv_tail_exactness();
    test_tp2_moe_and_batch_invariance();
    test_argmax_merge_and_parser();
    test_bridge_concurrency_and_abort();
    test_negative_plans();
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "FMA";
#endif
    std::printf("test_tp2_moe (%s): checks=%llu words=%llu digest=%016llx fails=%llu\n",
                mode, (unsigned long long)g_checks, (unsigned long long)g_words,
                (unsigned long long)g_digest, (unsigned long long)g_fails);
    return g_fails == 0 ? 0 : 1;
}
