// test_tp2_moe.cpp: Host ASan+UBSan verification for Win #45 (src/tp2_moe.hpp).
// Numerical contract under opt-in INK_TP2=<c0>,<c1>:
//   - Default 1xB70 remains 100% bit-exact (0 ULP).
//   - Opt-in INK_TP2 uses local weighted partial reduction + identical (card0 + card1) add-reduce:
//     guarantees 0-ULP batch invariance across M=1..8 (both NVFP4 segmented and XQ flat) and 0-ULP Card0==Card1
//     lockstep identity, with expected ~1e-7 associative FP32 rounding vs 1-card sequential 0..7 slot order.
#define INK_TP2M_HOST_ONLY 1
#include "../src/tp2_moe.hpp"
#undef INK_TP2M_HOST_ONLY

#define INK_DF2Q4_HOST_ONLY 1
#include "../src/df2_q4_reg.hpp"
#undef INK_DF2Q4_HOST_ONLY

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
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

static void test_route_filter_exactness() {
    Rng rng(0x4601cafe0001ull);
    const int NE = tp2m::NE_EXPERTS;
    const int NU = tp2m::NU_SLOTS;
    // Verbatim ops::moe_route_sg / moe_route_group incumbent reference (16 lanes x 8 experts/lane)
    auto ref_route_sg = [&](const float *logits, const float *bias, int ntok, float wscale,
                            std::vector<int32_t> &ids, std::vector<float> &wts) {
        ids.assign(static_cast<size_t>(ntok * NU), 0);
        wts.assign(static_cast<size_t>(ntok * NU), 0.0f);
        for (int t = 0; t < ntok; ++t) {
            std::array<std::array<float, 8>, 16> pr{}, sel{};
            for (int lane = 0; lane < 16; ++lane) {
                for (int u = 0; u < 8; ++u) {
                    const int e = lane + 16 * u;
                    const float lg = logits[static_cast<size_t>(t) * NE + e];
                    pr[lane][u] = 1.0f / (1.0f + std::exp(-lg));
                    sel[lane][u] = bias ? tp2m::add_f32(pr[lane][u], bias[e]) : pr[lane][u];
                }
            }
            int pick[tp2m::NU_SLOTS]{};
            for (int k = 0; k < NU; ++k) {
                std::array<float, 16> lm{};
                std::array<int, 16> le{};
                for (int lane = 0; lane < 16; ++lane) {
                    float v = sel[lane][0];
                    int lu = 0;
                    for (int u = 1; u < 8; ++u) {
                        if (sel[lane][u] > v) { v = sel[lane][u]; lu = u; }
                    }
                    lm[lane] = v;
                    le[lane] = lane + 16 * lu;
                }
                float m = -std::numeric_limits<float>::infinity();
                bool has_v = false;
                for (int lane = 0; lane < 16; ++lane) {
                    if (!std::isnan(lm[lane]) && (!has_v || lm[lane] > m)) { m = lm[lane]; has_v = true; }
                }
                int b = ink::ro::NONE;
                for (int lane = 0; lane < 16; ++lane) {
                    if (lm[lane] == m && le[lane] < b) b = le[lane];
                }
                for (int lane = 0; lane < 16; ++lane)
                    for (int u = 0; u < 8; ++u)
                        if (lane + 16 * u == b) sel[lane][u] = -std::numeric_limits<float>::infinity();
                pick[k] = b;
            }
            float w[tp2m::NU_SLOTS]{};
            for (int k = 0; k < NU; ++k) {
                const int b = pick[k], bu = b / 16, bl = b % 16;
                float pv = pr[bl][0];
                for (int u = 1; u < 8; ++u) if (u == bu) pv = pr[bl][u];
                w[k] = pv;
            }
            const float sum = ink::ro::wsum(w);
            for (int k = 0; k < NU; ++k) {
                ids[static_cast<size_t>(t * NU + k)] = pick[k];
                wts[static_cast<size_t>(t * NU + k)] = ink::ro::wnorm(w[k], sum, wscale);
            }
        }
    };

    for (int ntok = 1; ntok <= tp2m::M_MAX; ++ntok) {
        for (int use_bias = 0; use_bias <= 1; ++use_bias) {
            for (int edge = 0; edge < 4; ++edge) {
                const int K = ntok * NU;
                std::vector<float> logits(static_cast<size_t>(ntok * NE));
                std::vector<float> bias(NE);
                for (int e = 0; e < NE; ++e) bias[e] = rng.uniform(-0.25f, 0.25f);
                for (int t = 0; t < ntok; ++t) {
                    for (int e = 0; e < NE; ++e) {
                        if (edge == 0) logits[static_cast<size_t>(t) * NE + e] = rng.uniform(-4.0f, 4.0f);
                        else if (edge == 1) logits[static_cast<size_t>(t) * NE + e] = (e < 64) ? 5.0f : -5.0f; // all card 0 + ties
                        else if (edge == 2) logits[static_cast<size_t>(t) * NE + e] = (e >= 64) ? 5.0f : -5.0f; // all card 1 + ties
                        else {
                            // Adversarial ties, +/-0, +/-Inf, partial NaN
                            if (e == 3 || e == 67) logits[static_cast<size_t>(t) * NE + e] = std::numeric_limits<float>::quiet_NaN();
                            else if (e == 10 || e == 74) logits[static_cast<size_t>(t) * NE + e] = std::numeric_limits<float>::infinity();
                            else if (e == 20) logits[static_cast<size_t>(t) * NE + e] = -0.0f;
                            else if (e == 21) logits[static_cast<size_t>(t) * NE + e] = +0.0f;
                            else logits[static_cast<size_t>(t) * NE + e] = rng.uniform(-2.0f, 2.0f);
                        }
                    }
                }
                const float wscale = 2.5f;
                const float *bp = use_bias ? bias.data() : nullptr;

                std::vector<int32_t> ref_ids;
                std::vector<float> ref_wts;
                ref_route_sg(logits.data(), bp, ntok, wscale, ref_ids, ref_wts);

                for (int rank = 0; rank < 2; ++rank) {
                    const int e_lo = rank ? 64 : 0;
                    const int e_hi = rank ? 128 : 64;
                    for (int local_idx = 0; local_idx <= 1; ++local_idx) {
                        const int e_base = local_idx ? e_lo : 0;

                        std::vector<int32_t> ids(K), ntiles(1), tile_exp(K), tile_s0(K), tile_n(K), slots(K), sloc(K);
                        std::vector<float> wts(K);
                        tp2m::RouteFilterSpec rfs{};
                        rfs.logits = logits.data(); rfs.logits_cap = logits.size();
                        rfs.bias = bp; rfs.bias_cap = bp ? bias.size() : 0;
                        rfs.wscale = wscale;
                        rfs.ids = ids.data(); rfs.ids_cap = ids.size();
                        rfs.wts = wts.data(); rfs.wts_cap = wts.size();
                        rfs.ntiles = ntiles.data(); rfs.ntiles_cap = 1;
                        rfs.tile_exp = tile_exp.data(); rfs.tile_exp_cap = tile_exp.size();
                        rfs.tile_s0 = tile_s0.data(); rfs.tile_s0_cap = tile_s0.size();
                        rfs.tile_n = tile_n.data(); rfs.tile_n_cap = tile_n.size();
                        rfs.slots = slots.data(); rfs.slots_cap = slots.size();
                        rfs.sloc = sloc.data(); rfs.sloc_cap = sloc.size();
                        rfs.ntok = ntok; rfs.e_lo = e_lo; rfs.e_hi = e_hi; rfs.e_base = e_base;
                        const auto rfp = tp2m::RouteFilterPlan::make(rfs);
                        tp2m::eval_route_filter_host(rfp);

                        // Reference filter on naive_route IDs
                        std::vector<int32_t> f_nt(1), f_te(K), f_ts0(K), f_tn(K), f_sl(K), f_sloc(K);
                        tp2m::FilterSpec fs{};
                        fs.ids = ref_ids.data(); fs.ids_cap = ref_ids.size();
                        fs.ntiles = f_nt.data(); fs.ntiles_cap = 1;
                        fs.tile_exp = f_te.data(); fs.tile_exp_cap = f_te.size();
                        fs.tile_s0 = f_ts0.data(); fs.tile_s0_cap = f_ts0.size();
                        fs.tile_n = f_tn.data(); fs.tile_n_cap = f_tn.size();
                        fs.slots = f_sl.data(); fs.slots_cap = f_sl.size();
                        fs.sloc = f_sloc.data(); fs.sloc_cap = f_sloc.size();
                        fs.ntok = ntok; fs.e_lo = e_lo; fs.e_hi = e_hi;
                        tp2m::eval_filter_host(tp2m::FilterPlan::make(fs));

                        bool ok = (ids == ref_ids) && (ntiles[0] == f_nt[0]) && (sloc == f_sloc);
                        for (int i = 0; i < K && ok; ++i) {
                            ok = (std::bit_cast<uint32_t>(wts[i]) == std::bit_cast<uint32_t>(ref_wts[i]));
                            mix_u64(std::bit_cast<uint32_t>(wts[i]));
                            ++g_words;
                        }
                        for (int tl = 0; tl < ntiles[0] && ok; ++tl) {
                            ok = (tile_exp[tl] == f_te[tl] - e_base) &&
                                 (tile_s0[tl] == f_ts0[tl]) && (tile_n[tl] == f_tn[tl]);
                            for (int r = 0; r < tile_n[tl] && ok; ++r)
                                ok = (slots[tile_s0[tl] + r] == f_sl[f_ts0[tl] + r]);
                        }
                        check(ok, "TP2RouteFilterK 0-ULP bit-exact vs naive_route + TP2FilterGroupK");
                    }
                }
            }
        }
    }

    // Mutation trap MUT=4 (leaks expert e_hi = 64 into rank 0)
    {
        const int ntok = 2, K = ntok * NU;
        std::vector<float> logits(ntok * NE, -10.0f);
        for (int t = 0; t < ntok; ++t)
            for (int k = 0; k < NU; ++k) logits[t * NE + 64 + k] = 10.0f - 0.1f * k;
        std::vector<int32_t> ids(K), ntiles(1), te(K), ts0(K), tn(K), sl(K), sloc(K);
        std::vector<float> wts(K);
        tp2m::RouteFilterSpec rfs{};
        rfs.logits = logits.data(); rfs.logits_cap = logits.size(); rfs.wscale = 1.0f;
        rfs.ids = ids.data(); rfs.ids_cap = K; rfs.wts = wts.data(); rfs.wts_cap = K;
        rfs.ntiles = ntiles.data(); rfs.ntiles_cap = 1;
        rfs.tile_exp = te.data(); rfs.tile_exp_cap = K;
        rfs.tile_s0 = ts0.data(); rfs.tile_s0_cap = K;
        rfs.tile_n = tn.data(); rfs.tile_n_cap = K;
        rfs.slots = sl.data(); rfs.slots_cap = K;
        rfs.sloc = sloc.data(); rfs.sloc_cap = K;
        rfs.ntok = ntok; rfs.e_lo = 0; rfs.e_hi = 64; rfs.e_base = 0;
        const auto p = tp2m::RouteFilterPlan::make(rfs);
        tp2m::eval_route_filter_host<0>(p);
        check(ntiles[0] == 0, "RouteFilter empty partition has ntiles==0");
        tp2m::eval_route_filter_host<4>(p);
        check(ntiles[0] > 0, "RouteFilter MUT=4 trap leaks boundary expert e_hi");
    }

    // Blocker #1 regression: finite logits + all-(-Inf) bias causes repeated picks of expert 0 (cnt=8 at ntok=1, cnt=24 at ntok=3).
    // Verify tile_n <= (ntok==1 ? 1 : 8), sloc local row < tile_n, and exact combine output (flat for ntok=1, seg for ntok=3).
    for (int ntok : {1, 3}) {
        const int K = ntok * NU;
        const int max_h = (ntok == 1) ? 1 : tp2m::M_MAX;
        const int E = 32;
        std::vector<float> logits(static_cast<size_t>(ntok * NE));
        for (int i = 0; i < ntok * NE; ++i) logits[i] = rng.uniform(-2.0f, 2.0f);
        std::vector<float> neg_inf_bias(NE, -std::numeric_limits<float>::infinity());
        std::vector<int32_t> ids(K), ntiles(1), te(K), ts0(K), tn(K), sl(K), sloc(K);
        std::vector<float> wts(K);
        tp2m::RouteFilterSpec rfs{};
        rfs.logits = logits.data(); rfs.logits_cap = logits.size();
        rfs.bias = neg_inf_bias.data(); rfs.bias_cap = neg_inf_bias.size();
        rfs.wscale = 1.75f;
        rfs.ids = ids.data(); rfs.ids_cap = K;
        rfs.wts = wts.data(); rfs.wts_cap = K;
        rfs.ntiles = ntiles.data(); rfs.ntiles_cap = 1;
        rfs.tile_exp = te.data(); rfs.tile_exp_cap = K;
        rfs.tile_s0 = ts0.data(); rfs.tile_s0_cap = K;
        rfs.tile_n = tn.data(); rfs.tile_n_cap = K;
        rfs.slots = sl.data(); rfs.slots_cap = K;
        rfs.sloc = sloc.data(); rfs.sloc_cap = K;
        rfs.ntok = ntok; rfs.e_lo = 0; rfs.e_hi = 64; rfs.e_base = 0;
        tp2m::eval_route_filter_host(tp2m::RouteFilterPlan::make(rfs));

        const int exp_nt = (K + max_h - 1) / max_h; // all K slots pick expert 0
        bool ok = (ntiles[0] == exp_nt);
        for (int t = 0; t < ntiles[0] && ok; ++t) {
            ok = (te[t] == 0 && tn[t] >= 1 && tn[t] <= max_h);
        }
        for (int s = 0; s < K && ok; ++s) {
            const int loc = sloc[s];
            const int tl = loc >> 4, row = loc & 15;
            ok = (ids[s] == 0 && loc >= 0 && tl >= 0 && tl < ntiles[0] && row >= 0 && row < tn[tl] && row < max_h);
        }
        check(ok, "RouteFilter all-(-Inf) bias caps tile_n <= max_h and keeps sloc row in-bounds");

        // Verify combine output matches direct weighted sum across all repeated picks
        std::vector<float> esc(NE, 1.25f);
        std::vector<float> y_out(static_cast<size_t>(ntok) * E, 0.0f);
        std::vector<float> ref_out(static_cast<size_t>(ntok) * E, 0.0f);
        if (ntok == 1) {
            std::vector<float> y_flat(static_cast<size_t>(K) * E);
            for (auto &x : y_flat) x = rng.uniform(-1.5f, 1.5f);
            tp2m::CombineSpec cs{};
            cs.y_src = y_flat.data(); cs.y_src_cap = y_flat.size();
            cs.sloc = sloc.data(); cs.sloc_cap = K;
            cs.ids = ids.data(); cs.ids_cap = K;
            cs.wts = wts.data(); cs.wts_cap = K;
            cs.escale = esc.data(); cs.escale_cap = NE;
            cs.y_out = y_out.data(); cs.y_out_cap = y_out.size();
            cs.ntok = ntok; cs.E = E; cs.segmented = false;
            tp2m::eval_combine_host(tp2m::CombinePlan::make(cs));
            for (int c = 0; c < E; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < NU; ++k) {
                    const float v = tp2m::mul_f32(tp2m::mul_f32(y_flat[static_cast<size_t>(k) * E + c], esc[0]), wts[k]);
                    acc = (k == 0) ? v : tp2m::add_f32(acc, v);
                }
                ref_out[c] = acc;
            }
            check(std::memcmp(y_out.data(), ref_out.data(), y_out.size() * sizeof(float)) == 0,
                  "RouteFilter all-(-Inf) bias ntok=1 flat combine 0-ULP exact");
        } else {
            const int nseg = 5, mmax = tp2m::M_MAX;
            std::vector<float> y_seg(static_cast<size_t>(K) * nseg * mmax * E);
            for (auto &x : y_seg) x = rng.uniform(-1.0f, 1.0f);
            tp2m::CombineSpec cs{};
            cs.y_src = y_seg.data(); cs.y_src_cap = y_seg.size();
            cs.sloc = sloc.data(); cs.sloc_cap = K;
            cs.ids = ids.data(); cs.ids_cap = K;
            cs.wts = wts.data(); cs.wts_cap = K;
            cs.escale = esc.data(); cs.escale_cap = NE;
            cs.y_out = y_out.data(); cs.y_out_cap = y_out.size();
            cs.ntok = ntok; cs.E = E; cs.segmented = true;
            cs.tiles = K; cs.nseg = nseg; cs.mmax = mmax;
            tp2m::eval_combine_host(tp2m::CombinePlan::make(cs));
            // Independent oracle: all 24 slots pick expert 0 in slot order 0..23 -> tile = s / 8, row = s % 8
            for (int t = 0; t < ntok; ++t) {
                for (int c = 0; c < E; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < NU; ++k) {
                        const int s = t * NU + k;
                        const int tl = s / tp2m::M_MAX, r = s % tp2m::M_MAX;
                        float v = 0.0f;
                        for (int g = 0; g < nseg; ++g)
                            v = tp2m::add_f32(v, y_seg[(static_cast<size_t>(tl * nseg + g) * mmax + r) * E + c]);
                        v = tp2m::mul_f32(tp2m::mul_f32(v, esc[0]), wts[s]);
                        acc = (k == 0) ? v : tp2m::add_f32(acc, v);
                    }
                    ref_out[static_cast<size_t>(t) * E + c] = acc;
                }
            }
            check(std::memcmp(y_out.data(), ref_out.data(), y_out.size() * sizeof(float)) == 0,
                  "RouteFilter all-(-Inf) bias ntok=3 segmented combine 0-ULP exact");
        }
    }
}

static void test_add_conv_tail_exactness() {
    Rng rng(0x4602beef0002ull);
    const int E = 128;
    const int off = 32;
    const size_t st_need = static_cast<size_t>(off + E) * 3u;
    const size_t sst = st_need + 16u;
    const float scale = 0.70710678f;

    for (int ntok = 1; ntok <= tp2m::M_MAX; ++ntok) {
        for (int with_st_tok = 0; with_st_tok <= 1; ++with_st_tok) {
            if (with_st_tok && ntok == 1) continue;
            const size_t n = static_cast<size_t>(ntok) * E;
            std::vector<float> ya(n), yb(n), st_in(st_need), cw(E * 4), fi(n);
            for (auto &x : ya) x = rng.uniform(-2.0f, 2.0f);
            for (auto &x : yb) x = rng.uniform(-2.0f, 2.0f);
            for (auto &x : st_in) x = rng.uniform(-1.5f, 1.5f);
            for (auto &x : cw) x = rng.uniform(-0.5f, 0.5f);
            for (auto &x : fi) x = rng.uniform(-3.0f, 3.0f);

            // Reference: AddPlan + ConvTailPlan + verbatim fz::ffn_tail
            std::vector<float> msum(n), ref_fo(n), ref_o(n), ref_so(st_need, 0.0f);
            std::vector<float> ref_stk(with_st_tok ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
            tp2m::AddSpec as{ya.data(), n, yb.data(), n, msum.data(), n, n};
            tp2m::eval_add_host(tp2m::AddPlan::make(as));
            ref_ffn_tail_from_comb(msum.data(), st_in.data(), ref_so.data(), off, cw.data(), scale,
                                   ref_fo.data(), fi.data(), ref_o.data(), E, ntok,
                                   with_st_tok ? ref_stk.data() : nullptr, with_st_tok ? sst : 0u);

            std::vector<float> got_fo(n), got_o(n), got_so(st_need, 0.0f);
            std::vector<float> got_stk(with_st_tok ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
            tp2m::AddConvTailSpec ats{};
            ats.y_a = ya.data(); ats.y_a_cap = n;
            ats.y_b = yb.data(); ats.y_b_cap = n;
            ats.st_in = st_in.data(); ats.st_in_cap = st_need;
            ats.st_out = got_so.data(); ats.st_out_cap = st_need;
            ats.cw = cw.data(); ats.cw_cap = cw.size();
            ats.fi = fi.data(); ats.fi_cap = n;
            ats.ffn_out = got_fo.data(); ats.ffn_out_cap = n;
            ats.out = got_o.data(); ats.out_cap = n;
            ats.st_tok = with_st_tok ? got_stk.data() : nullptr;
            ats.st_tok_cap = got_stk.size();
            ats.sst = with_st_tok ? sst : 0u;
            ats.off = off; ats.E = E; ats.ntok = ntok; ats.scale = scale;
            const auto plan = tp2m::AddConvTailPlan::make(ats);
            tp2m::eval_add_conv_tail_host<0>(plan);

            bool ok = (std::memcmp(got_fo.data(), ref_fo.data(), n * sizeof(float)) == 0) &&
                      (std::memcmp(got_o.data(), ref_o.data(), n * sizeof(float)) == 0) &&
                      (std::memcmp(got_so.data(), ref_so.data(), st_need * sizeof(float)) == 0) &&
                      (!with_st_tok || std::memcmp(got_stk.data(), ref_stk.data(), ref_stk.size() * sizeof(float)) == 0);
            for (size_t i = 0; i < n; ++i) {
                mix_u64(std::bit_cast<uint32_t>(got_o[i]));
                ++g_words;
            }
            check(ok, "TP2AddConvTailK 0-ULP bit-identical to TP2AddReduceK + fz::ffn_tail");

            if (ntok == 4 && !with_st_tok) {
                std::vector<float> mut_o(n);
                ats.out = mut_o.data();
                const auto mp = tp2m::AddConvTailPlan::make(ats);
                tp2m::eval_add_conv_tail_host<3>(mp);
                check(std::memcmp(mut_o.data(), ref_o.data(), n * sizeof(float)) != 0, "AddConvTail MUT=3 trap fires");
                tp2m::eval_add_conv_tail_host<5>(mp);
                check(std::memcmp(mut_o.data(), ref_o.data(), n * sizeof(float)) != 0, "AddConvTail MUT=5 trap fires");
            }
        }
    }
}

static void test_prefill_pipeline_and_decode_parity() {
    Rng rng(0x4603f00d0003ull);
    const int E = 64;
    const int off = 16;
    const int NU = tp2m::NU_SLOTS;
    const size_t st_need = static_cast<size_t>(off + E) * 3u;
    const float scale = 0.70710678f;

    // 1. Exact 0-ULP prefill == decode parity for ALL M = 1..8 (including empty-partition cases)
    for (int ntok = 1; ntok <= tp2m::M_MAX; ++ntok) {
        for (int pat = 0; pat < 3; ++pat) {
            const int K = ntok * NU;
            const size_t n = static_cast<size_t>(ntok) * E;
            std::vector<int32_t> ids(K);
            std::vector<float> wts(K), esc(tp2m::NE_EXPERTS), yk(static_cast<size_t>(K) * E);
            std::vector<float> st_in(st_need), cw(E * 4), fi(n);
            for (auto &x : esc) x = rng.uniform(0.5f, 1.5f);
            for (auto &x : wts) x = rng.uniform(0.05f, 0.3f);
            for (auto &x : yk) x = rng.uniform(-2.0f, 2.0f);
            for (auto &x : st_in) x = rng.uniform(-1.0f, 1.0f);
            for (auto &x : cw) x = rng.uniform(-0.5f, 0.5f);
            for (auto &x : fi) x = rng.uniform(-2.0f, 2.0f);
            for (int t = 0; t < ntok; ++t) {
                for (int k = 0; k < NU; ++k) {
                    if (pat == 0) ids[t * NU + k] = static_cast<int32_t>(rng.next() % tp2m::NE_EXPERTS);
                    else if (pat == 1) ids[t * NU + k] = static_cast<int32_t>(rng.next() % 64); // all card 0
                    else ids[t * NU + k] = static_cast<int32_t>(64 + (rng.next() % 64));       // all card 1
                }
            }

            // Decode path on Card 0 + Card 1
            std::vector<float> dec_yl[2] = {std::vector<float>(n), std::vector<float>(n)};
            for (int r = 0; r < 2; ++r) {
                std::vector<int32_t> nt(1), te(K), ts0(K), tn(K), sl(K), sloc(K);
                tp2m::FilterSpec fs{ids.data(), (size_t)K, nt.data(), 1, te.data(), (size_t)K, ts0.data(), (size_t)K,
                                    tn.data(), (size_t)K, sl.data(), (size_t)K, sloc.data(), (size_t)K,
                                    ntok, r ? 64 : 0, r ? 128 : 64};
                tp2m::eval_filter_host(tp2m::FilterPlan::make(fs));
                tp2m::CombineSpec cs{};
                cs.y_src = yk.data(); cs.y_src_cap = yk.size();
                cs.sloc = sloc.data(); cs.sloc_cap = K;
                cs.ids = ids.data(); cs.ids_cap = K;
                cs.wts = wts.data(); cs.wts_cap = K;
                cs.escale = esc.data(); cs.escale_cap = esc.size();
                cs.y_out = dec_yl[r].data(); cs.y_out_cap = n;
                cs.ntok = ntok; cs.E = E; cs.segmented = false;
                tp2m::eval_combine_host(tp2m::CombinePlan::make(cs));
            }
            std::vector<float> dec_fo(n), dec_o(n), dec_so(st_need);
            tp2m::AddConvTailSpec ats{};
            ats.y_a = dec_yl[0].data(); ats.y_a_cap = n;
            ats.y_b = dec_yl[1].data(); ats.y_b_cap = n;
            ats.st_in = st_in.data(); ats.st_in_cap = st_need;
            ats.st_out = dec_so.data(); ats.st_out_cap = st_need;
            ats.cw = cw.data(); ats.cw_cap = cw.size();
            ats.fi = fi.data(); ats.fi_cap = n;
            ats.ffn_out = dec_fo.data(); ats.ffn_out_cap = n;
            ats.out = dec_o.data(); ats.out_cap = n;
            ats.off = off; ats.E = E; ats.ntok = ntok; ats.scale = scale;
            tp2m::eval_add_conv_tail_host(tp2m::AddConvTailPlan::make(ats));

            // Prefill path on Card 0 and Card 1
            std::vector<float> pf_yl[2] = {std::vector<float>(n), std::vector<float>(n)};
            for (int r = 0; r < 2; ++r) {
                tp2m::PrefillCombineSpec pcs{};
                pcs.y_src = yk.data(); pcs.y_src_cap = yk.size();
                pcs.ids = ids.data(); pcs.ids_cap = K;
                pcs.wts = wts.data(); pcs.wts_cap = K;
                pcs.escale = esc.data(); pcs.escale_cap = esc.size();
                pcs.y_out = pf_yl[r].data(); pcs.y_out_cap = n;
                pcs.ntok = ntok; pcs.E = E; pcs.e_lo = r ? 64 : 0; pcs.e_hi = r ? 128 : 64;
                tp2m::eval_prefill_combine_host(tp2m::PrefillCombinePlan::make(pcs));
            }
            for (int r = 0; r < 2; ++r) {
                std::vector<float> dst = pf_yl[r];
                const std::vector<float> &peer = pf_yl[r ^ 1];
                tp2m::AddInPlaceSpec ais{dst.data(), n, peer.data(), n, n, r == 1};
                tp2m::eval_add_inplace_host(tp2m::AddInPlacePlan::make(ais));

                std::vector<float> pf_fo(n), pf_o(n), pf_so(st_need);
                tp2m::ConvTailLargeSpec cts{};
                cts.moe_sum = dst.data(); cts.moe_sum_cap = n;
                cts.st_in = st_in.data(); cts.st_in_cap = st_need;
                cts.st_out = pf_so.data(); cts.st_out_cap = st_need;
                cts.cw = cw.data(); cts.cw_cap = cw.size();
                cts.fi = fi.data(); cts.fi_cap = n;
                cts.ffn_out = pf_fo.data(); cts.ffn_out_cap = n;
                cts.out = pf_o.data(); cts.out_cap = n;
                cts.off = off; cts.E = E; cts.ntok = ntok; cts.scale = scale;
                tp2m::eval_conv_tail_large_host(tp2m::ConvTailLargePlan::make(cts));

                bool ok = (std::memcmp(pf_fo.data(), dec_fo.data(), n * sizeof(float)) == 0) &&
                          (std::memcmp(pf_o.data(), dec_o.data(), n * sizeof(float)) == 0) &&
                          (std::memcmp(pf_so.data(), dec_so.data(), st_need * sizeof(float)) == 0);
                check(ok, "Prefill pipeline 0-ULP bit-identical to Decode pipeline on both ranks");
            }
        }
    }

    // 2. Multi-stripe prefill (ntok = 17, 64, 65, 131 across PF_TT=64 stripes) + multi-tile PrefillGroup (>16 slots/expert)
    for (int ntok : {17, 64, 65, 131}) {
        const int K = ntok * NU;
        const size_t n = static_cast<size_t>(ntok) * E;
        std::vector<int32_t> ids(K);
        for (int i = 0; i < K; ++i) ids[i] = static_cast<int32_t>((i % 3 == 0) ? (rng.next() % 4) : (rng.next() % 128));
        for (int r = 0; r < 2; ++r) {
            const int e_lo = r ? 64 : 0, e_hi = r ? 128 : 64, ne_loc = e_hi - e_lo;
            const size_t tmax = static_cast<size_t>(ne_loc) + static_cast<size_t>(K) / tp2m::PF_MOE_TS;
            std::vector<int32_t> ec(ne_loc), nt(1), te(tmax), ts0(tmax), tn(tmax), sl(K);
            tp2m::PrefillGroupSpec pgs{ids.data(), (size_t)K, ec.data(), (size_t)ne_loc, nt.data(), 1,
                                       te.data(), tmax, ts0.data(), tmax, tn.data(), tmax, sl.data(), (size_t)K,
                                       K, e_lo, e_hi};
            tp2m::eval_prefill_group_host(tp2m::PrefillGroupPlan::make(pgs));
            int total_slots = 0, seen_multi_tile = 0;
            bool ok = (nt[0] >= 0 && static_cast<size_t>(nt[0]) <= tmax);
            for (int el = 0; el < ne_loc && ok; ++el) {
                total_slots += ec[el];
                if (ec[el] > tp2m::PF_MOE_TS) ++seen_multi_tile;
            }
            int covered = 0;
            for (int t = 0; t < nt[0] && ok; ++t) {
                ok = (te[t] >= 0 && te[t] < ne_loc && tn[t] >= 1 && tn[t] <= tp2m::PF_MOE_TS);
                for (int j = 0; j < tn[t] && ok; ++j) {
                    const int s = sl[ts0[t] + j];
                    ok = (s >= 0 && s < K && ids[s] == te[t] + e_lo);
                    if (j > 0) ok = ok && (sl[ts0[t] + j] > sl[ts0[t] + j - 1]);
                }
                covered += tn[t];
            }
            check(ok && covered == total_slots, "PrefillGroup local tile_exp/slots exactness");
            if (r == 0 && ntok == 131) check(seen_multi_tile > 0, "PrefillGroup exercised >16 slots multi-tile split");
        }

        // Verify ConvTailLargeK across PF_TT=64 stripe boundaries (both st_tok=nullptr and non-null st_tok across t0=64,128)
        std::vector<float> msum(n), st_in(st_need), cw(E * 4), fi(n);
        for (auto &x : msum) x = rng.uniform(-2.0f, 2.0f);
        for (auto &x : st_in) x = rng.uniform(-1.0f, 1.0f);
        for (auto &x : cw) x = rng.uniform(-0.5f, 0.5f);
        for (auto &x : fi) x = rng.uniform(-2.0f, 2.0f);
        const size_t sst = st_need + 16u;
        for (int with_st_tok = 0; with_st_tok <= 1; ++with_st_tok) {
            std::vector<float> ref_fo(n), ref_o(n), ref_so(st_need, 0.0f);
            std::vector<float> ref_stk(with_st_tok ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
            ref_ffn_tail_from_comb(msum.data(), st_in.data(), ref_so.data(), off, cw.data(), scale,
                                   ref_fo.data(), fi.data(), ref_o.data(), E, ntok,
                                   with_st_tok ? ref_stk.data() : nullptr, with_st_tok ? sst : 0u);
            std::vector<float> got_fo(n), got_o(n), got_so(st_need, 0.0f);
            std::vector<float> got_stk(with_st_tok ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
            tp2m::ConvTailLargeSpec cts{msum.data(), n, st_in.data(), st_need, got_so.data(), st_need,
                                        cw.data(), cw.size(), fi.data(), n, got_fo.data(), n, got_o.data(), n,
                                        with_st_tok ? got_stk.data() : nullptr, got_stk.size(),
                                        with_st_tok ? sst : 0u, off, E, ntok, scale};
            tp2m::eval_conv_tail_large_host(tp2m::ConvTailLargePlan::make(cts));
            bool ok = (std::memcmp(got_fo.data(), ref_fo.data(), n * sizeof(float)) == 0) &&
                      (std::memcmp(got_o.data(), ref_o.data(), n * sizeof(float)) == 0) &&
                      (std::memcmp(got_so.data(), ref_so.data(), st_need * sizeof(float)) == 0) &&
                      (!with_st_tok || std::memcmp(got_stk.data(), ref_stk.data(), ref_stk.size() * sizeof(float)) == 0);
            check(ok, "TP2ConvTailLargeK multi-stripe 0-ULP bit-identical to fz::ffn_tail");
        }
    }
}

static void test_slice_tensor_bounds() {
    uint64_t off = 0, len = 0;
    int64_t ne1 = 0, ne2 = 0;

    // 3D NVFP4 gate_up [2304, 1536, 128], row_bytes = 2304/16 * 9 = 1296
    const uint64_t rb_gu = 1296u, rows_gu = 1536u;
    const uint64_t tot_gu = rb_gu * rows_gu * 128u;
    check(tp2m::slice_tensor_bounds("blk.0.ffn_gate_up_exps.weight", 3, 2304, rows_gu, 128, 1, rb_gu, tot_gu,
                                    0, 64, 201024, off, len, ne1, ne2) &&
          off == 0 && len == rb_gu * rows_gu * 64u && ne1 == (int64_t)rows_gu && ne2 == 64,
          "slice_tensor_bounds rank 0 gate_up [0,64)");
    check(tp2m::slice_tensor_bounds("blk.0.ffn_gate_up_exps.weight", 3, 2304, rows_gu, 128, 1, rb_gu, tot_gu,
                                    1, 64, 201024, off, len, ne1, ne2) &&
          off == rb_gu * rows_gu * 64u && len == rb_gu * rows_gu * 64u && ne1 == (int64_t)rows_gu && ne2 == 64,
          "slice_tensor_bounds rank 1 gate_up [64,128)");
    // Asymmetric cut = 48
    check(tp2m::slice_tensor_bounds("blk.20.ffn_down_exps.weight", 3, 768, 2304, 128, 1, 528u, 528ull * 2304u * 128u,
                                    1, 48, 201024, off, len, ne1, ne2) &&
          off == 528ull * 2304u * 48u && len == 528ull * 2304u * 80u && ne2 == 80,
          "slice_tensor_bounds asymmetric cut=48 rank 1 down");

    // output.weight: rank 0 stays unsliced (false), rank 1 takes upper half [100512, 201024)
    const uint64_t rb_out = 1890u, vpad = 201024u;
    const uint64_t tot_out = rb_out * vpad;
    check(!tp2m::slice_tensor_bounds("output.weight", 2, 2304, vpad, 1, 1, rb_out, tot_out,
                                     0, 64, (int)vpad, off, len, ne1, ne2) &&
          off == 0 && len == tot_out && ne1 == (int64_t)vpad,
          "slice_tensor_bounds rank 0 keeps full output.weight");
    check(tp2m::slice_tensor_bounds("output.weight", 2, 2304, vpad, 1, 1, rb_out, tot_out,
                                    1, 64, (int)vpad, off, len, ne1, ne2) &&
          off == rb_out * (vpad / 2u) && len == rb_out * (vpad / 2u) && ne1 == (int64_t)(vpad / 2u),
          "slice_tensor_bounds rank 1 slices upper half output.weight");

    // Non-expert tensors & expert scales stay unsliced
    check(!tp2m::slice_tensor_bounds("blk.0.ffn_gate_up_exps.scale", 1, 128, 1, 1, 1, 512u, 512u,
                                     1, 64, 201024, off, len, ne1, ne2),
          "slice_tensor_bounds keeps gate_up_exps.scale unsliced");
    check(!tp2m::slice_tensor_bounds("blk.0.attn_q.weight", 2, 2304, 3072, 1, 1, 2448u, 2448ull * 3072u,
                                     0, 64, 201024, off, len, ne1, ne2),
          "slice_tensor_bounds keeps attn_q.weight unsliced");

    // Adversarial corrupted shapes / overflow
    must_throw_msg([&]() {
        tp2m::slice_tensor_bounds("blk.0.ffn_gate_up_exps.weight", 3, 2304, rows_gu, 64, 1, rb_gu, tot_gu / 2u,
                                  0, 64, 201024, off, len, ne1, ne2);
    }, "unexpected expert", "slice_tensor_bounds rejects ne2 != 128");
    must_throw_msg([&]() {
        tp2m::slice_tensor_bounds("blk.0.ffn_gate_up_exps.weight", 3, 2304, rows_gu, 128, 1, rb_gu, tot_gu - 1u,
                                  0, 64, 201024, off, len, ne1, ne2);
    }, "mismatch/overflow", "slice_tensor_bounds rejects total_bytes mismatch");
    must_throw_msg([&]() {
        tp2m::slice_tensor_bounds("output.weight", 2, 2304, 201023, 1, 1, rb_out, rb_out * 201023u,
                                  1, 64, 201023, off, len, ne1, ne2);
    }, "unexpected output", "slice_tensor_bounds rejects odd vocab_padded");
    must_throw_msg([&]() {
        tp2m::slice_tensor_bounds("output.weight", 2, 2304, vpad, 1, 1, rb_out, tot_out,
                                  2, 64, (int)vpad, off, len, ne1, ne2);
    }, "invalid rank", "slice_tensor_bounds rejects invalid rank");
}

static void test_win46_negative_plans_and_prefill_bridge() {
    // 1. Negative plan tests for all 6 new Win #46 Plans
    std::vector<float> fbuf(256 * 128, 0.0f);
    std::vector<int32_t> ibuf(2048, 0);

    // RouteFilterPlan negative checks
    {
        tp2m::RouteFilterSpec base{};
        base.logits = fbuf.data(); base.logits_cap = 128 * 8;
        base.wscale = 1.0f;
        base.ids = ibuf.data(); base.ids_cap = 64;
        base.wts = fbuf.data() + 1024; base.wts_cap = 64;
        base.ntiles = ibuf.data() + 64; base.ntiles_cap = 1;
        base.tile_exp = ibuf.data() + 128; base.tile_exp_cap = 64;
        base.tile_s0 = ibuf.data() + 192; base.tile_s0_cap = 64;
        base.tile_n = ibuf.data() + 256; base.tile_n_cap = 64;
        base.slots = ibuf.data() + 320; base.slots_cap = 64;
        base.sloc = ibuf.data() + 384; base.sloc_cap = 64;
        base.ntok = 4; base.e_lo = 64; base.e_hi = 128; base.e_base = 64;
        check(tp2m::RouteFilterPlan::make(base).valid(), "RouteFilterPlan valid baseline");

        auto bad = base; bad.e_base = 32;
        must_throw_msg([&]() { (void)tp2m::RouteFilterPlan::make(bad); }, "e_base", "RouteFilter rejects bad e_base");
        bad = base; bad.wscale = std::numeric_limits<float>::quiet_NaN();
        must_throw_msg([&]() { (void)tp2m::RouteFilterPlan::make(bad); }, "wscale", "RouteFilter rejects NaN wscale");
        bad = base; bad.ntok = 9;
        must_throw_msg([&]() { (void)tp2m::RouteFilterPlan::make(bad); }, "ntok", "RouteFilter rejects ntok=9");
        bad = base; bad.tile_exp = base.tile_s0;
        must_throw_msg([&]() { (void)tp2m::RouteFilterPlan::make(bad); }, "overlap", "RouteFilter rejects overlap");
    }

    // AddConvTailPlan negative checks
    {
        const int E = 32, off = 0, ntok = 2;
        const size_t n = ntok * E, stn = E * 3;
        tp2m::AddConvTailSpec base{};
        base.y_a = fbuf.data(); base.y_a_cap = n;
        base.y_b = fbuf.data() + 128; base.y_b_cap = n;
        base.st_in = fbuf.data() + 256; base.st_in_cap = stn;
        base.st_out = fbuf.data() + 512; base.st_out_cap = stn;
        base.cw = fbuf.data() + 768; base.cw_cap = E * 4;
        base.fi = fbuf.data() + 1024; base.fi_cap = n;
        base.ffn_out = fbuf.data() + 1280; base.ffn_out_cap = n;
        base.out = fbuf.data() + 1536; base.out_cap = n;
        base.off = off; base.E = E; base.ntok = ntok; base.scale = 1.0f;
        check(tp2m::AddConvTailPlan::make(base).valid(), "AddConvTailPlan valid baseline");

        auto bad = base; bad.y_a = base.ffn_out;
        must_throw_msg([&]() { (void)tp2m::AddConvTailPlan::make(bad); }, "overlaps", "AddConvTail rejects y_a==ffn_out");
        bad = base; bad.y_b_cap = n - 1;
        must_throw_msg([&]() { (void)tp2m::AddConvTailPlan::make(bad); }, "AddConvTail capacity", "AddConvTail rejects short y_b");
    }

    // PrefillGroupPlan, PrefillCombinePlan, AddInPlacePlan, ConvTailLargePlan negative checks
    {
        tp2m::PrefillGroupSpec pg{ibuf.data(), 64, ibuf.data() + 64, 64, ibuf.data() + 128, 1,
                                  ibuf.data() + 140, 68, ibuf.data() + 220, 68, ibuf.data() + 300, 68,
                                  ibuf.data() + 380, 64, 64, 0, 64};
        check(tp2m::PrefillGroupPlan::make(pg).valid(), "PrefillGroupPlan valid baseline");
        auto pgb = pg; pgb.K = 7;
        must_throw_msg([&]() { (void)tp2m::PrefillGroupPlan::make(pgb); }, "K out of range", "PrefillGroup rejects K%8!=0");
        pgb = pg; pgb.tile_exp_cap = 67;
        must_throw_msg([&]() { (void)tp2m::PrefillGroupPlan::make(pgb); }, "capacity", "PrefillGroup rejects short tile_exp");

        tp2m::PrefillCombineSpec pc{fbuf.data(), 8 * 32, ibuf.data(), 8, fbuf.data() + 512, 8, nullptr, 0,
                                    fbuf.data() + 640, 32, 1, 32, 0, 64};
        check(tp2m::PrefillCombinePlan::make(pc).valid(), "PrefillCombinePlan valid baseline");
        auto pcb = pc; pcb.y_out = const_cast<float *>(pc.y_src);
        must_throw_msg([&]() { (void)tp2m::PrefillCombinePlan::make(pcb); }, "overlaps", "PrefillCombine rejects overlap");

        tp2m::AddInPlaceSpec ai{fbuf.data(), 64, fbuf.data() + 64, 64, 64, true};
        check(tp2m::AddInPlacePlan::make(ai).valid(), "AddInPlacePlan valid baseline");
        auto aib = ai; aib.peer = ai.dst + 32;
        must_throw_msg([&]() { (void)tp2m::AddInPlacePlan::make(aib); }, "overlaps", "AddInPlace rejects overlap");

        tp2m::ConvTailLargeSpec ct{fbuf.data(), 32, fbuf.data() + 128, 96, fbuf.data() + 256, 96,
                                   fbuf.data() + 384, 128, fbuf.data() + 512, 32, fbuf.data() + 640, 32,
                                   fbuf.data() + 768, 32, nullptr, 0, 0, 0, 32, 1, 1.0f};
        check(tp2m::ConvTailLargePlan::make(ct).valid(), "ConvTailLargePlan valid baseline");
        auto ctb = ct; ctb.ntok = tp2m::PF_MAX_TOK + 1;
        must_throw_msg([&]() { (void)tp2m::ConvTailLargePlan::make(ctb); }, "ntok", "ConvTailLarge rejects ntok>PF_MAX_TOK");
    }

    // 2. Multi-chunk prefill Bridge::h_y_pf 2-thread exchange matching EXACT production single-rendezvous ordering
    //    (ONE barrier per chunk, NO second release barrier, plus delayed reader on rank 1 while rank 0 advances to buf^1).
    {
        const int E = 64;
        const int an = 2 * tp2m::PF_CHUNK + 404; // 2048 + 2048 + 404 -> tests double-buffer reuse (0, 1, 0)
        tp2m::Bridge br;
        br.init(E, 512);
        std::vector<float> r0_out(static_cast<size_t>(an) * E, 0.0f);
        std::vector<float> r1_out(static_cast<size_t>(an) * E, 0.0f);
        std::atomic<bool> rank0_staged_chunk1{false};
        auto run_rank = [&](int rank, std::vector<float> &out) {
            int exch = 0;
            for (int p0 = 0; p0 < an; p0 += tp2m::PF_CHUNK) {
                const int pn = std::min(tp2m::PF_CHUNK, an - p0);
                const int buf = tp2m::next_exchange_slot(exch);
                float *mine = br.h_y_pf[rank][buf].data();
                for (int t = 0; t < pn; ++t)
                    for (int c = 0; c < E; ++c)
                        mine[static_cast<size_t>(t) * E + c] = static_cast<float>((rank + 1) * 10000 + (p0 + t) * 3 + c);
                if (rank == 0 && p0 == tp2m::PF_CHUNK) rank0_staged_chunk1.store(true, std::memory_order_release);
                br.bar.arrive("prefill chunk exchange");
                // Deterministically wait until rank 0 has ALREADY staged chunk 1 (buf=1) before rank 1 reads chunk 0
                // (buf=0), proving single-rendezvous double-buffering never overwrites buf=0 while rank 1 is reading it.
                if (rank == 1 && p0 == 0) {
                    while (!rank0_staged_chunk1.load(std::memory_order_acquire)) std::this_thread::yield();
                }
                const float *peer = br.h_y_pf[rank ^ 1][buf].data();
                for (int t = 0; t < pn; ++t)
                    for (int c = 0; c < E; ++c) {
                        const float a = (rank == 0) ? mine[static_cast<size_t>(t) * E + c] : peer[static_cast<size_t>(t) * E + c];
                        const float b = (rank == 0) ? peer[static_cast<size_t>(t) * E + c] : mine[static_cast<size_t>(t) * E + c];
                        out[static_cast<size_t>(p0 + t) * E + c] = tp2m::add_f32(a, b);
                    }
            }
        };
        br.worker.run_pair(
            [&]() { try { run_rank(0, r0_out); } catch (...) { br.bar.abort(); throw; } },
            [&]() { try { run_rank(1, r1_out); } catch (...) { br.bar.abort(); throw; } });
        check(std::memcmp(r0_out.data(), r1_out.data(), r0_out.size() * sizeof(float)) == 0 &&
              r0_out[0] == 30000.0f && r0_out.back() == static_cast<float>(30000 + 2 * ((an - 1) * 3 + (E - 1))),
              "Bridge h_y_pf 3-chunk (PF_CHUNK=2048) double-buffered 2-thread exchange exactness");

        // Root-cause propagation when rank 1 throws on chunk 2
        must_throw_msg([&]() {
            br.bar.reset();
            br.worker.run_pair(
                [&]() {
                    try {
                        br.bar.arrive("c0");
                        br.bar.arrive("c1");
                    } catch (...) { br.bar.abort(); throw; }
                },
                [&]() {
                    try {
                        br.bar.arrive("c0");
                        throw std::runtime_error("rank1_pf_chunk1_root_cause");
                    } catch (...) { br.bar.abort(); throw; }
                });
        }, "rank1_pf_chunk1_root_cause", "Bridge h_y_pf propagates rank 1 root-cause over rank 0 PeerAbortedError");
    }
}

static void test_win47_full_attn_and_bstart() {
    // 1. parse_blk_layer & slice_full_attn_bounds positive + negative tests
    {
        int ip_out = -1;
        std::string_view suffix;
        check(tp2m::parse_blk_layer("blk.5.attn_q.weight", ip_out, suffix) && ip_out == 5 && suffix == "attn_q.weight",
              "parse_blk_layer blk.5.attn_q.weight");
        check(tp2m::parse_blk_layer("blk.23.attn_output.weight", ip_out, suffix) && ip_out == 23 && suffix == "attn_output.weight",
              "parse_blk_layer blk.23.attn_output.weight");
        check(!tp2m::parse_blk_layer("output.weight", ip_out, suffix), "parse_blk_layer rejects non-blk");
        check(!tp2m::parse_blk_layer("blk..attn_q.weight", ip_out, suffix), "parse_blk_layer rejects empty idx");
        check(!tp2m::parse_blk_layer("blk.64.attn_q.weight", ip_out, suffix), "parse_blk_layer rejects idx >= 64");
        check(!tp2m::parse_blk_layer("blk.5x.attn_q.weight", ip_out, suffix), "parse_blk_layer rejects non-digit");

        tp2m::FullAttnSliceCfg cfg{};
        cfg.enabled = true;
        cfg.full_phys_mask = (uint64_t{1} << 5) | (uint64_t{1} << 11) | (uint64_t{1} << 17) | (uint64_t{1} << 23);
        cfg.n_embd = 2304; cfg.n_head = 24; cfg.n_head_kv = 8; cfg.head_dim = 128; cfg.n_conv = 4;

        uint64_t off = 0, len = 0, srb = 0, cbo = 0, drb = 0;
        int64_t ne0 = 0, ne1 = 0;

        // Disabled config returns NONE
        {
            auto off_cfg = cfg; off_cfg.enabled = false;
            check(tp2m::slice_full_attn_bounds("blk.5.attn_q.weight", false, 2, 2304, 3072, 1, 1,
                                               2448u, 2448ull * 3072u, 0, off_cfg,
                                               off, len, ne0, ne1, srb, cbo, drb) == tp2m::AttnSliceKind::NONE,
                  "slice_full_attn_bounds disabled cfg returns NONE");
        }

        // ROW_HALF: attn_q / attn_gate (Q8_0: rb=2448, Q6_K on blk.23: rb=1890)
        for (int rank = 0; rank < 2; ++rank) {
            auto k = tp2m::slice_full_attn_bounds("blk.5.attn_q.weight", false, 2, 2304, 3072, 1, 1,
                                                  2448u, 2448ull * 3072u, rank, cfg,
                                                  off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::ROW_HALF && off == (uint64_t)rank * 2448ull * 1536u &&
                  len == 2448ull * 1536u && ne0 == 2304 && ne1 == 1536,
                  "slice_full_attn_bounds ROW_HALF blk.5 attn_q");

            k = tp2m::slice_full_attn_bounds("blk.23.attn_gate.weight", false, 2, 2304, 3072, 1, 1,
                                             1890u, 1890ull * 3072u, rank, cfg,
                                             off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::ROW_HALF && off == (uint64_t)rank * 1890ull * 1536u &&
                  len == 1890ull * 1536u && ne0 == 2304 && ne1 == 1536,
                  "slice_full_attn_bounds ROW_HALF blk.23 Q6_K attn_gate");

            k = tp2m::slice_full_attn_bounds("blk.11.attn_k.weight", false, 2, 2304, 1024, 1, 1,
                                             2448u, 2448ull * 1024u, rank, cfg,
                                             off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::ROW_HALF && off == (uint64_t)rank * 2448ull * 512u &&
                  len == 2448ull * 512u && ne0 == 2304 && ne1 == 512,
                  "slice_full_attn_bounds ROW_HALF blk.11 attn_k");

            k = tp2m::slice_full_attn_bounds("blk.17.attn_v_conv_proj.weight", false, 2, 2304, 32, 1, 1,
                                             4608u, 4608ull * 32u, rank, cfg,
                                             off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::ROW_HALF && off == (uint64_t)rank * 4608ull * 16u &&
                  len == 4608ull * 16u && ne0 == 2304 && ne1 == 16,
                  "slice_full_attn_bounds ROW_HALF blk.17 BF16 attn_v_conv_proj");

            // COL_Q8_HALF: attn_output [3072, 2304] Q8_0 (src_row_bytes=3264 -> dst_row_bytes=1632)
            k = tp2m::slice_full_attn_bounds("blk.23.attn_output.weight", true, 2, 3072, 2304, 1, 1,
                                             3264u, 3264ull * 2304u, rank, cfg,
                                             off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::COL_Q8_HALF && ne0 == 1536 && ne1 == 2304 &&
                  srb == 3264u && drb == 1632u && cbo == (uint64_t)rank * 1632u &&
                  len == 1632ull * 2304u,
                  "slice_full_attn_bounds COL_Q8_HALF blk.23 attn_output");
        }

        // Unsliced tensors: sink_proj, rel, F32 clips/convs, and all SWA layers
        check(tp2m::slice_full_attn_bounds("blk.5.attn_sink_proj.weight", false, 2, 2304, 24, 1, 1,
                                           4608u, 4608ull * 24u, 1, cfg,
                                           off, len, ne0, ne1, srb, cbo, drb) == tp2m::AttnSliceKind::NONE,
              "slice_full_attn_bounds keeps attn_sink_proj unsliced");
        check(tp2m::slice_full_attn_bounds("blk.5.attn_rel.weight", false, 2, 2304, 384, 1, 1,
                                           1890u, 1890ull * 384u, 1, cfg,
                                           off, len, ne0, ne1, srb, cbo, drb) == tp2m::AttnSliceKind::NONE,
              "slice_full_attn_bounds keeps attn_rel unsliced");
        check(tp2m::slice_full_attn_bounds("blk.0.attn_q.weight", false, 2, 2304, 3072, 1, 1,
                                           2448u, 2448ull * 3072u, 1, cfg,
                                           off, len, ne0, ne1, srb, cbo, drb) == tp2m::AttnSliceKind::NONE,
              "slice_full_attn_bounds keeps SWA blk.0 attn_q unsliced");
        check(tp2m::slice_full_attn_bounds("blk.12.attn_output.weight", true, 2, 3072, 2304, 1, 1,
                                           3264u, 3264ull * 2304u, 1, cfg,
                                           off, len, ne0, ne1, srb, cbo, drb) == tp2m::AttnSliceKind::NONE,
              "slice_full_attn_bounds keeps SWA blk.12 attn_output unsliced");

        // Adversarial negatives
        must_throw_msg([&]() {
            (void)tp2m::slice_full_attn_bounds("blk.5.attn_output.weight", false, 2, 3072, 2304, 1, 1,
                                               3264u, 3264ull * 2304u, 0, cfg,
                                               off, len, ne0, ne1, srb, cbo, drb);
        }, "Q8_0", "slice_full_attn_bounds rejects non-Q8_0 attn_output");
        must_throw_msg([&]() {
            (void)tp2m::slice_full_attn_bounds("blk.5.attn_output.weight", true, 2, 3072, 2304, 1, 1,
                                               3263u, 3263ull * 2304u, 0, cfg,
                                               off, len, ne0, ne1, srb, cbo, drb);
        }, "byte mismatch/overflow", "slice_full_attn_bounds rejects bad Q8_0 row_bytes");
        must_throw_msg([&]() {
            (void)tp2m::slice_full_attn_bounds("blk.5.attn_q.weight", false, 2, 2304, 3070, 1, 1,
                                               2448u, 2448ull * 3070u, 0, cfg,
                                               off, len, ne0, ne1, srb, cbo, drb);
        }, "unexpected row-slice shape", "slice_full_attn_bounds rejects mismatched ne1");
        must_throw_msg([&]() {
            auto bad_cfg = cfg; bad_cfg.n_head = 23;
            (void)tp2m::slice_full_attn_bounds("blk.5.attn_q.weight", false, 2, 2304, 3072, 1, 1,
                                               2448u, 2448ull * 3072u, 0, bad_cfg,
                                               off, len, ne0, ne1, srb, cbo, drb);
        }, "invalid FullAttnSliceCfg", "slice_full_attn_bounds rejects odd n_head");
    }

    // 2. End-to-end 3072->1536+1536 Q8_0 column-split dot-product + strided byte-pack + tail-combiner (bstart=0/1)
    //    across ALL M=1..8 on a shared fixed input slice (verifies Q8_0 column-slice exactness, decode==prefill,
    //    rank0==rank1, and M=1..8 prefix batch-invariance).
    {
        Rng rng(0x47475032ull);
        const int E = 64, kd_full = 32, off = 2 * kd_full; // mimics off = 2 * kd_full = 2048
        const int cols_full = 3072, cols_half = 1536, nblk_full = cols_full / 32, nblk_half = cols_half / 32;
        const size_t q8_blk_b = 34u; // 2-byte FP16 scale + 32 int8 quants
        const size_t full_rb = static_cast<size_t>(nblk_full) * q8_blk_b; // 3264 B
        const size_t half_rb = static_cast<size_t>(nblk_half) * q8_blk_b; // 1632 B
        const size_t st_need = static_cast<size_t>(off + E) * 3u;
        const float scale = 0.70710678f;

        // Pack a real Q8_0 [3072, E] matrix (using exact power-of-two FP16 scales for crisp bit decoding)
        auto f16_to_f32 = [](uint16_t h) -> float {
            const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
            const uint32_t e = (h >> 10) & 0x1fu;
            const uint32_t m = h & 0x3ffu;
            uint32_t bits = 0;
            if (e == 0) bits = s; // test only uses normal scales
            else bits = s | ((e + 112u) << 23) | (m << 13);
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            return f;
        };
        const uint16_t fp16_scales[4] = {0x2c00u, 0x3000u, 0x3400u, 0x3800u}; // 1/16, 1/8, 1/4, 1/2
        std::vector<uint8_t> w_full(static_cast<size_t>(E) * full_rb);
        for (int r = 0; r < E; ++r) {
            for (int b = 0; b < nblk_full; ++b) {
                uint8_t *dst = w_full.data() + static_cast<size_t>(r) * full_rb + static_cast<size_t>(b) * q8_blk_b;
                const uint16_t sc = fp16_scales[rng.next() & 3u];
                dst[0] = static_cast<uint8_t>(sc & 0xffu);
                dst[1] = static_cast<uint8_t>(sc >> 8);
                for (int j = 0; j < 32; ++j)
                    dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next() % 17u) - 8));
            }
        }
        // Validate strided column-slice bounds & pack rank 0 [0..1632) and rank 1 [1632..3264) exactly as Weights::copy_strided_items
        tp2m::FullAttnSliceCfg wcfg{true, (uint64_t{1} << 5), E, 24, 8, 128, 4};
        std::vector<uint8_t> w_rank[2];
        for (int rank = 0; rank < 2; ++rank) {
            uint64_t s_off = 0, s_len = 0, s_srb = 0, s_cbo = 0, s_drb = 0;
            int64_t s_ne0 = 0, s_ne1 = 0;
            const auto sk = tp2m::slice_full_attn_bounds("blk.5.attn_output.weight", true, 2,
                                                         cols_full, E, 1, 1, full_rb, static_cast<uint64_t>(w_full.size()),
                                                         rank, wcfg, s_off, s_len, s_ne0, s_ne1, s_srb, s_cbo, s_drb);
            check(sk == tp2m::AttnSliceKind::COL_Q8_HALF && s_ne0 == cols_half && s_ne1 == E &&
                  s_srb == full_rb && s_drb == half_rb && s_cbo == static_cast<uint64_t>(rank) * half_rb,
                  "Q8_0 column-split slice_full_attn_bounds geometry");
            w_rank[rank].resize(static_cast<size_t>(s_len));
            for (int r = 0; r < E; ++r)
                std::memcpy(w_rank[rank].data() + static_cast<size_t>(r) * static_cast<size_t>(s_drb),
                            w_full.data() + static_cast<size_t>(r) * static_cast<size_t>(s_srb) + static_cast<size_t>(s_cbo),
                            static_cast<size_t>(s_drb));
        }

        auto q8_matvec = [&](const std::vector<uint8_t> &w, int cols, size_t rb,
                             const float *x, int x_stride, int x_off, int ntok, std::vector<float> &y) {
            y.assign(static_cast<size_t>(ntok) * E, 0.0f);
            const int nb = cols / 32;
            for (int t = 0; t < ntok; ++t) {
                const float *xt = x + static_cast<size_t>(t) * x_stride + x_off;
                for (int r = 0; r < E; ++r) {
                    float acc = 0.0f;
                    const uint8_t *row = w.data() + static_cast<size_t>(r) * rb;
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t *blk = row + static_cast<size_t>(b) * q8_blk_b;
                        const uint16_t sc_bits = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
                        const float d = f16_to_f32(sc_bits);
                        float bsum = 0.0f;
                        for (int j = 0; j < 32; ++j)
                            bsum = tp2m::mac_f32(bsum, static_cast<float>(static_cast<int8_t>(blk[2 + j])), xt[b * 32 + j]);
                        acc = tp2m::mac_f32(acc, d, bsum);
                    }
                    y[static_cast<size_t>(t) * E + r] = acc;
                }
            }
        };

        // Shared fixed inputs across M=1..8 for tail-combiner + column-split + bstart parity
        const int M_MAX_T = tp2m::M_MAX;
        std::vector<float> att_all(static_cast<size_t>(M_MAX_T) * cols_full);
        std::vector<float> st_in(st_need), cw(E * 4), fi_all(static_cast<size_t>(M_MAX_T) * E);
        for (auto &x : att_all) x = rng.uniform(-1.0f, 1.0f);
        for (auto &x : st_in) x = rng.uniform(-1.0f, 1.0f);
        for (auto &x : cw) x = rng.uniform(-0.5f, 0.5f);
        for (auto &x : fi_all) x = rng.uniform(-2.0f, 2.0f);

        std::vector<float> ya_all, yb_all, yfull_all;
        q8_matvec(w_rank[0], cols_half, half_rb, att_all.data(), cols_full, 0, M_MAX_T, ya_all);
        q8_matvec(w_rank[1], cols_half, half_rb, att_all.data(), cols_full, cols_half, M_MAX_T, yb_all);
        q8_matvec(w_full, cols_full, full_rb, att_all.data(), cols_full, 0, M_MAX_T, yfull_all);
        float max_split_err = 0.0f;
        for (size_t i = 0; i < yfull_all.size(); ++i)
            max_split_err = std::max(max_split_err, std::fabs(tp2m::add_f32(ya_all[i], yb_all[i]) - yfull_all[i]));
        check(max_split_err < 1e-4f, "3072->1536+1536 Q8_0 column-split sum matches full 3072-col Q8_0 matmul");

        for (int bstart = 0; bstart <= 1; ++bstart) {
            std::vector<float> m8_fo, m8_o;
            for (int ntok = M_MAX_T; ntok >= 1; --ntok) {
                const size_t n = static_cast<size_t>(ntok) * E;
                const size_t sst = st_need + 16u;
                std::vector<float> ya_n, yb_n, yfull_n;
                q8_matvec(w_rank[0], cols_half, half_rb, att_all.data(), cols_full, 0, ntok, ya_n);
                q8_matvec(w_rank[1], cols_half, half_rb, att_all.data(), cols_full, cols_half, ntok, yb_n);
                q8_matvec(w_full, cols_full, full_rb, att_all.data(), cols_full, 0, ntok, yfull_n);
                if (bstart == 0) {
                    float m_err = 0.0f;
                    for (size_t i = 0; i < yfull_n.size(); ++i)
                        m_err = std::max(m_err, std::fabs(tp2m::add_f32(ya_n[i], yb_n[i]) - yfull_n[i]));
                    check(m_err < 1e-4f && std::memcmp(ya_n.data(), ya_all.data(), n * sizeof(float)) == 0 &&
                          std::memcmp(yb_n.data(), yb_all.data(), n * sizeof(float)) == 0,
                          "per-M Q8_0 1536+1536 projection matches M=8 prefix and full 3072-col matmul");
                }

                // Decode AddConvTail on both ranks (y_a = rank0, y_b = rank1)
                std::vector<float> dec_fo(n), dec_o(bstart ? 0u : n, 0.0f), dec_so(st_need, 0.0f);
                std::vector<float> dec_stk(ntok > 1 ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
                tp2m::AddConvTailSpec ats{ya_n.data(), n, yb_n.data(), n, st_in.data(), st_need, dec_so.data(), st_need,
                                          cw.data(), cw.size(),
                                          bstart ? nullptr : fi_all.data(), bstart ? 0u : n,
                                          dec_fo.data(), n,
                                          bstart ? nullptr : dec_o.data(), bstart ? 0u : n,
                                          ntok > 1 ? dec_stk.data() : nullptr, dec_stk.size(),
                                          ntok > 1 ? sst : 0u, off, E, ntok, scale};
                tp2m::eval_add_conv_tail_host(tp2m::AddConvTailPlan::make(ats));

                // Prefill path on rank 0 (swap_order=false: dst(ya) + peer(yb)) AND rank 1 (swap_order=true: peer(ya) + dst(yb))
                std::vector<float> pf0_sum(ya_n.begin(), ya_n.end());
                tp2m::eval_add_inplace_host(tp2m::AddInPlacePlan::make(tp2m::AddInPlaceSpec{pf0_sum.data(), n, yb_n.data(), n, n, false}));
                std::vector<float> pf1_sum(yb_n.begin(), yb_n.end());
                tp2m::eval_add_inplace_host(tp2m::AddInPlacePlan::make(tp2m::AddInPlaceSpec{pf1_sum.data(), n, ya_n.data(), n, n, true}));
                check(std::memcmp(pf0_sum.data(), pf1_sum.data(), n * sizeof(float)) == 0,
                      "Win #47 Q8_0 column-split prefill rank0 == rank1 0-ULP");

                std::vector<float> pf_fo(n), pf_o(bstart ? 0u : n, 0.0f), pf_so(st_need, 0.0f);
                std::vector<float> pf_stk(ntok > 1 ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
                tp2m::ConvTailLargeSpec cts{pf1_sum.data(), n, st_in.data(), st_need, pf_so.data(), st_need,
                                            cw.data(), cw.size(),
                                            bstart ? nullptr : fi_all.data(), bstart ? 0u : n,
                                            pf_fo.data(), n,
                                            bstart ? nullptr : pf_o.data(), bstart ? 0u : n,
                                            ntok > 1 ? pf_stk.data() : nullptr, pf_stk.size(),
                                            ntok > 1 ? sst : 0u, off, E, ntok, scale};
                tp2m::eval_conv_tail_large_host(tp2m::ConvTailLargePlan::make(cts));

                // Also verify ConvTailPlan with nullable fi/out
                std::vector<float> ct_fo(n), ct_o(bstart ? 0u : n, 0.0f), ct_so(st_need, 0.0f);
                std::vector<float> ct_stk(ntok > 1 ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
                tp2m::ConvTailSpec ct{pf1_sum.data(), n, st_in.data(), st_need, ct_so.data(), st_need,
                                      cw.data(), cw.size(),
                                      bstart ? nullptr : fi_all.data(), bstart ? 0u : n,
                                      ct_fo.data(), n,
                                      bstart ? nullptr : ct_o.data(), bstart ? 0u : n,
                                      ntok > 1 ? ct_stk.data() : nullptr, ct_stk.size(),
                                      ntok > 1 ? sst : 0u, off, E, ntok, scale};
                tp2m::eval_conv_tail_host(tp2m::ConvTailPlan::make(ct));

                bool ok = (std::memcmp(dec_fo.data(), pf_fo.data(), n * sizeof(float)) == 0) &&
                          (std::memcmp(dec_so.data(), pf_so.data(), st_need * sizeof(float)) == 0) &&
                          (std::memcmp(dec_fo.data(), ct_fo.data(), n * sizeof(float)) == 0) &&
                          (std::memcmp(dec_so.data(), ct_so.data(), st_need * sizeof(float)) == 0) &&
                          (bstart || (std::memcmp(dec_o.data(), pf_o.data(), n * sizeof(float)) == 0 &&
                                      std::memcmp(dec_o.data(), ct_o.data(), n * sizeof(float)) == 0)) &&
                          (ntok == 1 || (std::memcmp(dec_stk.data(), pf_stk.data(), dec_stk.size() * sizeof(float)) == 0 &&
                                         std::memcmp(dec_stk.data(), ct_stk.data(), dec_stk.size() * sizeof(float)) == 0));
                if (ntok == M_MAX_T) {
                    m8_fo = dec_fo;
                    m8_o = dec_o;
                } else {
                    ok = ok && (std::memcmp(dec_fo.data(), m8_fo.data(), n * sizeof(float)) == 0) &&
                         (bstart || std::memcmp(dec_o.data(), m8_o.data(), n * sizeof(float)) == 0);
                }
                check(ok, "Win #47 tail-combiner + bstart=0/1 decode==prefill & M=1..8 prefix 0-ULP");
            }
        }

        // Negative checks: mismatched nullable fi/out must throw across all 3 tail plans
        std::vector<float> buf(4096, 0.0f);
        {
            tp2m::AddConvTailSpec bad{buf.data(), 64, buf.data() + 128, 64, buf.data() + 256, 384,
                                      buf.data() + 768, 384, buf.data() + 1280, 256,
                                      nullptr, 0, buf.data() + 1600, 64, buf.data() + 1728, 64,
                                      nullptr, 0, 0, 64, 64, 1, 1.0f};
            must_throw_msg([&]() { (void)tp2m::AddConvTailPlan::make(bad); }, "both be null",
                           "AddConvTailPlan rejects null fi with non-null out");
            bad.out = nullptr; bad.out_cap = 0; bad.fi_cap = 64;
            must_throw_msg([&]() { (void)tp2m::AddConvTailPlan::make(bad); }, "zero cap",
                           "AddConvTailPlan rejects null fi with nonzero fi_cap");
        }
        {
            tp2m::ConvTailLargeSpec bad{buf.data(), 64, buf.data() + 256, 384, buf.data() + 768, 384,
                                        buf.data() + 1280, 256, buf.data() + 1728, 64, buf.data() + 1600, 64,
                                        nullptr, 0, nullptr, 0, 0, 64, 64, 1, 1.0f};
            must_throw_msg([&]() { (void)tp2m::ConvTailLargePlan::make(bad); }, "both be null",
                           "ConvTailLargePlan rejects non-null fi with null out");
        }
        {
            tp2m::ConvTailSpec bad{buf.data(), 64, buf.data() + 256, 384, buf.data() + 768, 384,
                                   buf.data() + 1280, 256, nullptr, 0, buf.data() + 1600, 64,
                                   buf.data() + 1728, 64, nullptr, 0, 0, 64, 64, 1, 1.0f};
            must_throw_msg([&]() { (void)tp2m::ConvTailPlan::make(bad); }, "both be null",
                           "ConvTailPlan rejects null fi with non-null out");
        }
    }

    // 3. sink_stride & r_head_off/r_head_stride disjoint union parity across ntok=1..8 and q0 > 0
    {
        const int nh_full = 24, nh_loc = 12, nr = 16;
        for (int ntok : {1, 4, 8}) {
            for (int q0 : {0, 3}) {
                if (q0 >= ntok) continue;
                std::vector<float> full_sinks((size_t)ntok * nh_full), full_R((size_t)ntok * nh_full * nr);
                for (size_t i = 0; i < full_sinks.size(); ++i) full_sinks[i] = static_cast<float>(i + 1);
                for (size_t i = 0; i < full_R.size(); ++i) full_R[i] = static_cast<float>(i + 1000);

                std::vector<float> recon_sinks((size_t)(ntok - q0) * nh_full, -1.0f);
                std::vector<float> recon_R((size_t)(ntok - q0) * nh_full * nr, -1.0f);
                for (int rank = 0; rank < 2; ++rank) {
                    const int sink_off = rank * nh_loc;
                    const int r_off = rank * nh_loc;
                    const float *lsk = full_sinks.data() + (size_t)q0 * nh_full + sink_off;
                    const float *R_q0 = full_R.data() + (size_t)q0 * nh_full * nr;
                    for (int t = 0; t < ntok - q0; ++t) {
                        for (int hh = 0; hh < nh_loc; ++hh) {
                            recon_sinks[(size_t)t * nh_full + (size_t)(rank * nh_loc + hh)] =
                                lsk[(size_t)t * nh_full + (size_t)hh];
                            for (int l = 0; l < nr; ++l) {
                                recon_R[((size_t)t * nh_full + (size_t)(rank * nh_loc + hh)) * nr + l] =
                                    R_q0[((size_t)t * nh_full + (size_t)(r_off + hh)) * nr + l];
                            }
                        }
                    }
                }
                const bool sk_ok = std::memcmp(recon_sinks.data(), full_sinks.data() + (size_t)q0 * nh_full,
                                               recon_sinks.size() * sizeof(float)) == 0;
                const bool r_ok = std::memcmp(recon_R.data(), full_R.data() + (size_t)q0 * nh_full * nr,
                                              recon_R.size() * sizeof(float)) == 0;
                check(sk_ok && r_ok, "Win #47 sink_stride & r_head_off/stride exact disjoint union parity");
            }
        }
    }
}

static void test_win48_tp4() {
    // 1. SyncBarrier(4) + WorkerPool(3) multi-chunk prefill (PF_CHUNK=2048, 3 chunks = 4500 tokens: 2048+2048+404),
    //    deterministic delayed reader (rank 3 waits until rank 0 stages chunk 1 before reading chunk 0),
    //    hybrid spin-then-futex-park wakeup test, 48-layer mixed alternation, and 4-rank root-cause abort propagation.
    {
        tp2m::Bridge br;
        const int E = 64;
        br.init(E, 50256, 32, 4);
        check(br.tp_world == 4 && br.chunk_vocab == 50256 && br.half_vocab == 50256 &&
              br.h_lg_peer[0].empty() && br.h_lg_peer[1].size() == (size_t)tp2m::M_MAX * 50256u &&
              br.h_lg_peer[2].size() == (size_t)tp2m::M_MAX * 50256u &&
              br.h_lg_peer[3].size() == (size_t)tp2m::M_MAX * 50256u &&
              br.h_sum[3][1].size() == (size_t)tp2m::M_MAX * E &&
              br.h_sum_pf[0].size() == (size_t)tp2m::PF_CHUNK * E &&
              br.h_sum_pf[1].size() == (size_t)tp2m::PF_CHUNK * E,
              "Win #48/#49 Bridge::init(world=4) allocates all 4 ranks & h_sum/shared h_sum_pf[2]/h_lg_peer[1..3]");

        // 1a. Multi-chunk prefill 4-thread partitioned double-buffered exchange with deterministic delayed reader
        const int total_tok = 2 * tp2m::PF_CHUNK + 404; // 4500 = 2048 + 2048 + 404
        std::vector<float> got[4];
        for (int r = 0; r < 4; ++r) got[r].assign(static_cast<size_t>(total_tok) * E, 0.0f);
        std::atomic<bool> rank0_staged_chunk1{false};
        br.bar.reset();
        br.worker.run_all(4, [&](int r) {
            int exch = 0;
            for (int p0 = 0; p0 < total_tok; p0 += tp2m::PF_CHUNK) {
                const int pn = std::min(tp2m::PF_CHUNK, total_tok - p0);
                const int buf = tp2m::next_exchange_slot(exch);
                const size_t elems = static_cast<size_t>(pn) * E;
                for (size_t i = 0; i < elems; ++i)
                    br.h_y_pf[r][buf][i] = static_cast<float>((r + 1) * 1000000 + p0 * 17 + static_cast<int>(i % 97u));
                if (r == 0 && p0 == tp2m::PF_CHUNK)
                    rank0_staged_chunk1.store(true, std::memory_order_release);
                br.bar.arrive("win49_pf_4rank_exch");
                size_t lo = 0, hi = 0;
                tp2m::partition_range_16(elems, r, 4, lo, hi);
                if (hi > lo) {
                    tp2m::reduce_sum_f32_4(br.h_y_pf[0][buf].data() + lo, br.h_y_pf[1][buf].data() + lo,
                                           br.h_y_pf[2][buf].data() + lo, br.h_y_pf[3][buf].data() + lo,
                                           br.h_sum_pf[buf].data() + lo, hi - lo);
                }
                br.bar.arrive("win49_pf_4rank_reduce");
                // Deterministic delayed reader: rank 3 waits until rank 0 has already staged chunk 1 (buf=1)
                // before reading chunk 0 from shared h_sum_pf[0] — proving chunk 1 staging never clobbers chunk 0!
                if (r == 3 && p0 == 0) {
                    while (!rank0_staged_chunk1.load(std::memory_order_acquire)) std::this_thread::yield();
                }
                std::memcpy(got[r].data() + static_cast<size_t>(p0) * E, br.h_sum_pf[buf].data(), elems * sizeof(float));
            }
        });
        bool pf4_ok = true;
        for (int r = 1; r < 4; ++r)
            if (std::memcmp(got[0].data(), got[r].data(), got[0].size() * sizeof(float)) != 0) pf4_ok = false;
        for (int t = 0; t < total_tok && pf4_ok; ++t) {
            const int p0 = (t / tp2m::PF_CHUNK) * tp2m::PF_CHUNK;
            const size_t base = static_cast<size_t>(t - p0) * E;
            for (int c = 0; c < E; ++c) {
                const size_t i = base + static_cast<size_t>(c);
                const float v0 = static_cast<float>(1000000 + p0 * 17 + static_cast<int>(i % 97u));
                const float v1 = static_cast<float>(2000000 + p0 * 17 + static_cast<int>(i % 97u));
                const float v2 = static_cast<float>(3000000 + p0 * 17 + static_cast<int>(i % 97u));
                const float v3 = static_cast<float>(4000000 + p0 * 17 + static_cast<int>(i % 97u));
                const float exp_v = tp2m::add_f32(tp2m::add_f32(v0, v1), tp2m::add_f32(v2, v3));
                if (std::bit_cast<uint32_t>(got[0][static_cast<size_t>(t) * E + c]) != std::bit_cast<uint32_t>(exp_v)) {
                    pf4_ok = false;
                    break;
                }
            }
        }
        check(pf4_ok, "Win #48 4-rank 3-chunk PF_CHUNK=2048 delayed-reader single-rendezvous pairwise-tree 0-ULP");

        // 1b. Hybrid spin-then-futex-park test: let workers genuinely park on cv (> 15 ms idle), then wake & verify
        bool parked_ok = true;
        for (int round = 0; round < 3; ++round) {
            // Wait up to 200 ms for all 3 workers to exhaust SPIN_WORKER_ITERS and enter parked=true
            const auto t0 = std::chrono::steady_clock::now();
            while (true) {
                bool all_parked = true;
                for (int w = 0; w < 3; ++w)
                    if (!br.worker.slots[w]->parked.load(std::memory_order_acquire)) all_parked = false;
                if (all_parked) break;
                if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(500)) {
                    parked_ok = false;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            std::atomic<int> sum_ranks{0};
            br.bar.reset();
            br.worker.run_all(4, [&](int r) {
                br.bar.arrive("win48_wake_from_park");
                sum_ranks.fetch_add((r + 1) * (round + 1), std::memory_order_relaxed);
            });
            if (sum_ranks.load() != 10 * (round + 1)) parked_ok = false;
        }
        check(parked_ok, "Win #48 WorkerPool(3) hybrid spin-then-futex-park parks idle & wakes cleanly across 3 rounds");

        // 1c. 48-layer mixed TP/replicated 1-barrier alternation stress test on 4 ranks (per-rank status, zero race)
        bool mix4_ok[4] = {true, true, true, true};
        br.bar.reset();
        br.worker.run_all(4, [&](int r) {
            int exch = 0;
            for (int l = 0; l < 48; ++l) {
                if ((l % 3) == 1 || l == 10 || l == 27) continue;
                const int buf = tp2m::next_exchange_slot(exch);
                for (int c = 0; c < E; ++c) br.h_y[r][buf][c] = static_cast<float>(l * 10 + r + 1 + c * 0.25f);
                br.bar.arrive("win48_mixed48");
                tp2m::reduce_sum_f32_4(br.h_y[0][buf].data(), br.h_y[1][buf].data(),
                                       br.h_y[2][buf].data(), br.h_y[3][buf].data(),
                                       br.h_sum[r][buf].data(), E);
                const float a0 = static_cast<float>(l * 10 + 1);
                const float a1 = static_cast<float>(l * 10 + 2);
                const float a2 = static_cast<float>(l * 10 + 3);
                const float a3 = static_cast<float>(l * 10 + 4);
                const float exp0 = tp2m::add_f32(tp2m::add_f32(a0, a1), tp2m::add_f32(a2, a3));
                if (std::bit_cast<uint32_t>(br.h_sum[r][buf][0]) != std::bit_cast<uint32_t>(exp0)) mix4_ok[r] = false;
            }
        });
        check(mix4_ok[0] && mix4_ok[1] && mix4_ok[2] && mix4_ok[3],
              "Win #48 48-layer mixed TP/replicated 4-rank 1-barrier alternation + reduce_sum_f32_4");

        // 1c2. Explicit SyncBarrier(4) constructor & rounding-sensitive pairwise-tree order check
        {
            tp2m::SyncBarrier b4(4);
            check(b4.n_ranks == 4 && b4.phase.load() == 0 && b4.arrived.load() == 0 && !b4.aborted.load(),
                  "Win #48 explicit SyncBarrier(4) initializes n_ranks=4 (not phase=4)");
            must_throw_msg([&]() { tp2m::SyncBarrier bad_b(3); (void)bad_b; }, "2 or 4",
                           "Win #48 SyncBarrier(3) throws");

            // Rounding-sensitive pairwise-tree order check:
            //   ((2^30 + 1.0f) + (-2^30 + 1.0f)) == 0.0f  vs  left-fold (((2^30 + 1.0f) - 2^30) + 1.0f) == 1.0f
            constexpr float big = 1073741824.0f; // 2^30
            const float p0[3] = {big,  1.0f, big};
            const float p1[3] = {1.0f, big,  -big};
            const float p2[3] = {-big, 1.0f, 1.0f};
            const float p3[3] = {1.0f, -big, 1.0f};
            float out[3] = {-99.0f, -99.0f, -99.0f};
            tp2m::reduce_sum_f32_4(p0, p1, p2, p3, out, 3);
            const float left_fold_0 = tp2m::add_f32(tp2m::add_f32(tp2m::add_f32(p0[0], p1[0]), p2[0]), p3[0]);
            check(std::bit_cast<uint32_t>(out[0]) == std::bit_cast<uint32_t>(0.0f) &&
                  std::bit_cast<uint32_t>(left_fold_0) == std::bit_cast<uint32_t>(1.0f) &&
                  std::bit_cast<uint32_t>(out[1]) == std::bit_cast<uint32_t>(0.0f) &&
                  std::bit_cast<uint32_t>(out[2]) == std::bit_cast<uint32_t>(2.0f),
                  "Win #48 reduce_sum_f32_4 enforces strict pairwise tree ((p0+p1)+(p2+p3)) vs left-fold");
        }

        // 1d. 4-rank root-cause abort propagation: Rank 2 throws, then Rank 3 throws (must NOT be masked by PeerAbortedError)
        br.bar.reset();
        must_throw_msg([&]() {
            br.worker.run_all(4, [&](int r) {
                if (r == 2) {
                    br.bar.abort();
                    throw std::runtime_error("win48_rank2_root_cause");
                }
                br.bar.arrive("win48_secondary_abort_r2");
            });
        }, "win48_rank2_root_cause", "Win #48 4-rank abort propagates Rank 2 originating root cause");

        br.bar.reset();
        must_throw_msg([&]() {
            br.worker.run_all(4, [&](int r) {
                if (r == 3) {
                    br.bar.abort();
                    throw std::runtime_error("win48_rank3_root_cause");
                }
                br.bar.arrive("win48_secondary_abort_r3");
            });
        }, "win48_rank3_root_cause", "Win #48 4-rank abort propagates Rank 3 originating root cause");
    }

    // 2. slice_tensor_bounds & slice_full_attn_bounds for tp_world = 4 (r = 0..3) + adversarial negatives
    {
        const uint64_t rb_gu = 1224u, rows_gu = 1536u, tot_gu = rb_gu * rows_gu * 128u;
        const uint64_t rb_dn = 528u, rows_dn = 2304u, tot_dn = rb_dn * rows_dn * 128u;
        const uint64_t rb_out = 1890u;
        const int vpad = 201024, chunk_v = 50256;
        const uint64_t tot_out = rb_out * static_cast<uint64_t>(vpad);

        uint64_t off = 0, len = 0, srb = 0, cbo = 0, drb = 0;
        int64_t ne0 = 0, ne1 = 0, ne2 = 0;

        for (int r = 0; r < 4; ++r) {
            check(tp2m::slice_tensor_bounds("blk.0.ffn_gate_up_exps.weight", 3, 2304, rows_gu, 128, 1, rb_gu, tot_gu,
                                            r, 32, vpad, off, len, ne1, ne2, 4) &&
                  off == static_cast<uint64_t>(r) * 32u * rows_gu * rb_gu &&
                  len == 32u * rows_gu * rb_gu && ne2 == 32,
                  "Win #48 slice_tensor_bounds TP=4 gate_up [r*32, (r+1)*32)");

            check(tp2m::slice_tensor_bounds("blk.20.ffn_down_exps.weight", 3, 768, rows_dn, 128, 1, rb_dn, tot_dn,
                                            r, 32, vpad, off, len, ne1, ne2, 4) &&
                  off == static_cast<uint64_t>(r) * 32u * rows_dn * rb_dn &&
                  len == 32u * rows_dn * rb_dn && ne2 == 32,
                  "Win #48 slice_tensor_bounds TP=4 down [r*32, (r+1)*32)");

            const bool out_sl = tp2m::slice_tensor_bounds("output.weight", 2, 2304, vpad, 1, 1, rb_out, tot_out,
                                                          r, 32, vpad, off, len, ne1, ne2, 4);
            if (r == 0) {
                check(!out_sl && off == 0 && len == tot_out && ne1 == vpad,
                      "Win #48 slice_tensor_bounds TP=4 rank 0 keeps full output.weight");
            } else {
                check(out_sl && off == static_cast<uint64_t>(r) * static_cast<uint64_t>(chunk_v) * rb_out &&
                      len == static_cast<uint64_t>(chunk_v) * rb_out && ne1 == chunk_v,
                      "Win #48 slice_tensor_bounds TP=4 peer rank slices 50256-row output.weight");
            }
        }

        // Full-app attention slicing for tp_world = 4
        const uint64_t mask = (1ull << 5) | (1ull << 11) | (1ull << 17) | (1ull << 23);
        const tp2m::FullAttnSliceCfg cfg4{true, mask, 2304, 24, 8, 128, 4, 4};
        for (int r = 0; r < 4; ++r) {
            auto k = tp2m::slice_full_attn_bounds("blk.5.attn_q.weight", false, 2, 2304, 3072, 1, 1,
                                                  2448u, 2448ull * 3072u, r, cfg4,
                                                  off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::ROW_HALF && off == static_cast<uint64_t>(r) * 2448ull * 768u &&
                  len == 2448ull * 768u && ne0 == 2304 && ne1 == 768,
                  "Win #48 slice_full_attn_bounds TP=4 ROW_HALF attn_q (768 rows)");

            k = tp2m::slice_full_attn_bounds("blk.23.attn_gate.weight", false, 2, 2304, 3072, 1, 1,
                                             1890u, 1890ull * 3072u, r, cfg4,
                                             off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::ROW_HALF && off == static_cast<uint64_t>(r) * 1890ull * 768u &&
                  len == 1890ull * 768u && ne0 == 2304 && ne1 == 768,
                  "Win #48 slice_full_attn_bounds TP=4 ROW_HALF Q6_K attn_gate (768 rows)");

            k = tp2m::slice_full_attn_bounds("blk.11.attn_k.weight", false, 2, 2304, 1024, 1, 1,
                                             2448u, 2448ull * 1024u, r, cfg4,
                                             off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::ROW_HALF && off == static_cast<uint64_t>(r) * 2448ull * 256u &&
                  len == 2448ull * 256u && ne0 == 2304 && ne1 == 256,
                  "Win #48 slice_full_attn_bounds TP=4 ROW_HALF attn_k (256 rows)");

            k = tp2m::slice_full_attn_bounds("blk.17.attn_v_conv_proj.weight", false, 2, 2304, 32, 1, 1,
                                             4608u, 4608ull * 32u, r, cfg4,
                                             off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::ROW_HALF && off == static_cast<uint64_t>(r) * 4608ull * 8u &&
                  len == 4608ull * 8u && ne0 == 2304 && ne1 == 8,
                  "Win #48 slice_full_attn_bounds TP=4 ROW_HALF attn_v_conv_proj (8 rows)");

            k = tp2m::slice_full_attn_bounds("blk.23.attn_output.weight", true, 2, 3072, 2304, 1, 1,
                                             3264u, 3264ull * 2304u, r, cfg4,
                                             off, len, ne0, ne1, srb, cbo, drb);
            check(k == tp2m::AttnSliceKind::COL_Q8_HALF && ne0 == 768 && ne1 == 2304 &&
                  srb == 3264u && drb == 816u && cbo == static_cast<uint64_t>(r) * 816u &&
                  len == 816ull * 2304u,
                  "Win #48 slice_full_attn_bounds TP=4 COL_Q8_HALF attn_output (768 cols, 816 B/row)");
        }
        check(tp2m::slice_full_attn_bounds("blk.5.attn_sink_proj.weight", false, 2, 2304, 24, 1, 1,
                                           4608u, 4608ull * 24u, 3, cfg4,
                                           off, len, ne0, ne1, srb, cbo, drb) == tp2m::AttnSliceKind::NONE,
              "Win #48 TP=4 keeps attn_sink_proj unsliced");
        check(tp2m::slice_full_attn_bounds("blk.5.attn_rel.weight", false, 2, 2304, 384, 1, 1,
                                           1890u, 1890ull * 384u, 3, cfg4,
                                           off, len, ne0, ne1, srb, cbo, drb) == tp2m::AttnSliceKind::NONE,
              "Win #48 TP=4 keeps attn_rel unsliced");
        check(tp2m::slice_full_attn_bounds("blk.0.attn_q.weight", false, 2, 2304, 3072, 1, 1,
                                           2448u, 2448ull * 3072u, 3, cfg4,
                                           off, len, ne0, ne1, srb, cbo, drb) == tp2m::AttnSliceKind::NONE,
              "Win #48 TP=4 keeps SWA blk.0 attn_q unsliced");

        // Adversarial negatives
        must_throw_msg([&]() {
            (void)tp2m::slice_tensor_bounds("blk.0.ffn_gate_up_exps.weight", 3, 2304, rows_gu, 128, 1, rb_gu, tot_gu,
                                            0, 64, vpad, off, len, ne1, ne2, 4);
        }, "cut=32", "Win #48 slice_tensor_bounds rejects TP=4 with cut!=32");
        must_throw_msg([&]() {
            (void)tp2m::slice_tensor_bounds("output.weight", 2, 2304, vpad, 1, 1, rb_out, tot_out,
                                            4, 32, vpad, off, len, ne1, ne2, 4);
        }, "invalid rank", "Win #48 slice_tensor_bounds rejects rank==4");
        must_throw_msg([&]() {
            (void)tp2m::slice_tensor_bounds("output.weight", 2, 2304, vpad, 1, 1, rb_out, tot_out,
                                            0, 32, vpad, off, len, ne1, ne2, 3);
        }, "invalid tp_world", "Win #48 slice_tensor_bounds rejects tp_world==3");
        must_throw_msg([&]() {
            (void)tp2m::slice_tensor_bounds("output.weight", 2, 2304, 201022, 1, 1, rb_out, rb_out * 201022u,
                                            1, 32, 201022, off, len, ne1, ne2, 4);
        }, "unexpected output", "Win #48 slice_tensor_bounds rejects vocab_padded % 4 != 0");
        must_throw_msg([&]() {
            auto bad = cfg4; bad.n_head = 20; // 20*128=2560, 2560 % 1024 != 0
            (void)tp2m::slice_full_attn_bounds("blk.5.attn_output.weight", true, 2, 2560, 2304, 1, 1,
                                               2720u, 2720ull * 2304u, 0, bad,
                                               off, len, ne0, ne1, srb, cbo, drb);
        }, "unexpected Q8_0", "Win #48 slice_full_attn_bounds rejects TP=4 exp_cols % 1024 != 0");
        must_throw_msg([&]() {
            auto bad = cfg4; bad.n_head = 22; // 22 % 4 != 0
            (void)tp2m::slice_full_attn_bounds("blk.5.attn_q.weight", false, 2, 2304, 22 * 128, 1, 1,
                                               2448u, 2448ull * 22u * 128u, 0, bad,
                                               off, len, ne0, ne1, srb, cbo, drb);
        }, "invalid FullAttnSliceCfg", "Win #48 slice_full_attn_bounds rejects TP=4 n_head % 4 != 0");
        must_throw_msg([&]() {
            auto bad = cfg4; bad.tp_world = 3;
            (void)tp2m::slice_full_attn_bounds("blk.5.attn_q.weight", false, 2, 2304, 3072, 1, 1,
                                               2448u, 2448ull * 3072u, 0, bad,
                                               off, len, ne0, ne1, srb, cbo, drb);
        }, "invalid tp_world", "Win #48 slice_full_attn_bounds rejects tp_world==3");
        must_throw_msg([&]() {
            tp2m::Bridge bad_br;
            bad_br.init(64, 50256, 64, 4);
        }, "expert_cut=32", "Win #48 Bridge::init rejects world=4 with cut!=32");
        must_throw_msg([&]() {
            tp2m::Bridge bad_br;
            bad_br.init(64, 50256, 32, 3);
        }, "2 or 4", "Win #48 Bridge::init rejects world=3");
    }

    // 3. End-to-end 4-way Q8_0 3072->4x768 column-split + strided byte-pack (816 B/row) + reduce_sum_f32_4
    //    + TP2ConvTail (decode) / TP2ConvTailLarge (prefill) across bstart=0/1 and ALL M=1..8 on shared fixed inputs
    {
        Rng rng(0x48485034ull);
        const int E = 64, kd_full = 32, off = 2 * kd_full;
        const int cols_full = 3072, cols_q = 768, nblk_full = cols_full / 32, nblk_q = cols_q / 32;
        const size_t q8_blk_b = 34u;
        const size_t full_rb = static_cast<size_t>(nblk_full) * q8_blk_b; // 3264 B
        const size_t q_rb = static_cast<size_t>(nblk_q) * q8_blk_b;       // 816 B
        const size_t st_need = static_cast<size_t>(off + E) * 3u;
        const float scale = 0.70710678f;

        auto f16_to_f32 = [](uint16_t h) -> float {
            const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
            const uint32_t e = (h >> 10) & 0x1fu;
            const uint32_t m = h & 0x3ffu;
            uint32_t bits = (e == 0) ? s : (s | ((e + 112u) << 23) | (m << 13));
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            return f;
        };
        const uint16_t fp16_scales[4] = {0x2c00u, 0x3000u, 0x3400u, 0x3800u};
        std::vector<uint8_t> w_full(static_cast<size_t>(E) * full_rb);
        for (int r = 0; r < E; ++r) {
            for (int b = 0; b < nblk_full; ++b) {
                uint8_t *dst = w_full.data() + static_cast<size_t>(r) * full_rb + static_cast<size_t>(b) * q8_blk_b;
                const uint16_t sc = fp16_scales[rng.next() & 3u];
                dst[0] = static_cast<uint8_t>(sc & 0xffu);
                dst[1] = static_cast<uint8_t>(sc >> 8);
                for (int j = 0; j < 32; ++j)
                    dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next() % 17u) - 8));
            }
        }
        const tp2m::FullAttnSliceCfg wcfg4{true, (uint64_t{1} << 5), E, 24, 8, 128, 4, 4};
        std::vector<uint8_t> w_rank[4];
        for (int rank = 0; rank < 4; ++rank) {
            uint64_t s_off = 0, s_len = 0, s_srb = 0, s_cbo = 0, s_drb = 0;
            int64_t s_ne0 = 0, s_ne1 = 0;
            const auto sk = tp2m::slice_full_attn_bounds("blk.5.attn_output.weight", true, 2,
                                                         cols_full, E, 1, 1, full_rb, static_cast<uint64_t>(w_full.size()),
                                                         rank, wcfg4, s_off, s_len, s_ne0, s_ne1, s_srb, s_cbo, s_drb);
            check(sk == tp2m::AttnSliceKind::COL_Q8_HALF && s_ne0 == cols_q && s_ne1 == E &&
                  s_srb == full_rb && s_drb == q_rb && s_cbo == static_cast<uint64_t>(rank) * q_rb,
                  "Win #48 4-way Q8_0 column-split slice_full_attn_bounds geometry");
            w_rank[rank].resize(static_cast<size_t>(s_len));
            for (int r = 0; r < E; ++r)
                std::memcpy(w_rank[rank].data() + static_cast<size_t>(r) * static_cast<size_t>(s_drb),
                            w_full.data() + static_cast<size_t>(r) * static_cast<size_t>(s_srb) + static_cast<size_t>(s_cbo),
                            static_cast<size_t>(s_drb));
        }

        auto q8_matvec = [&](const std::vector<uint8_t> &w, int cols, size_t rb,
                             const float *x, int x_stride, int x_off, int ntok, std::vector<float> &y) {
            y.assign(static_cast<size_t>(ntok) * E, 0.0f);
            const int nb = cols / 32;
            for (int t = 0; t < ntok; ++t) {
                const float *xt = x + static_cast<size_t>(t) * x_stride + x_off;
                for (int r = 0; r < E; ++r) {
                    float acc = 0.0f;
                    const uint8_t *row = w.data() + static_cast<size_t>(r) * rb;
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t *blk = row + static_cast<size_t>(b) * q8_blk_b;
                        const uint16_t sc_bits = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
                        const float d = f16_to_f32(sc_bits);
                        float bsum = 0.0f;
                        for (int j = 0; j < 32; ++j)
                            bsum = tp2m::mac_f32(bsum, static_cast<float>(static_cast<int8_t>(blk[2 + j])), xt[b * 32 + j]);
                        acc = tp2m::mac_f32(acc, d, bsum);
                    }
                    y[static_cast<size_t>(t) * E + r] = acc;
                }
            }
        };

        const int M_MAX_T = tp2m::M_MAX;
        const int PF_NTOK = 16; // > SB_MAX (= 8) prefill path coverage
        std::vector<float> att_all(static_cast<size_t>(PF_NTOK) * cols_full);
        std::vector<float> st_in(st_need), cw(E * 4), fi_all(static_cast<size_t>(PF_NTOK) * E);
        for (auto &x : att_all) x = rng.uniform(-1.0f, 1.0f);
        for (auto &x : st_in) x = rng.uniform(-1.0f, 1.0f);
        for (auto &x : cw) x = rng.uniform(-0.5f, 0.5f);
        for (auto &x : fi_all) x = rng.uniform(-2.0f, 2.0f);

        std::vector<float> yr_all[4], yfull_all, ysum_all(static_cast<size_t>(PF_NTOK) * E);
        for (int rank = 0; rank < 4; ++rank)
            q8_matvec(w_rank[rank], cols_q, q_rb, att_all.data(), cols_full, rank * cols_q, PF_NTOK, yr_all[rank]);
        q8_matvec(w_full, cols_full, full_rb, att_all.data(), cols_full, 0, PF_NTOK, yfull_all);
        tp2m::reduce_sum_f32_4(yr_all[0].data(), yr_all[1].data(), yr_all[2].data(), yr_all[3].data(),
                               ysum_all.data(), ysum_all.size());
        float max_err4 = 0.0f;
        for (size_t i = 0; i < yfull_all.size(); ++i)
            max_err4 = std::max(max_err4, std::fabs(ysum_all[i] - yfull_all[i]));
        check(max_err4 < 1e-4f, "Win #48 3072->4x768 Q8_0 column-split reduce_sum_f32_4 matches full 3072-col matmul (16 tok)");

        for (int bstart = 0; bstart <= 1; ++bstart) {
            std::vector<float> m8_fo, m8_o, m8_so, m8_stk;
            for (int ntok = M_MAX_T; ntok >= 1; --ntok) {
                const size_t n = static_cast<size_t>(ntok) * E;
                const size_t sst = st_need + 16u;
                std::vector<float> yr_n[4], rsum[4];
                for (int rank = 0; rank < 4; ++rank)
                    q8_matvec(w_rank[rank], cols_q, q_rb, att_all.data(), cols_full, rank * cols_q, ntok, yr_n[rank]);
                for (int rank = 0; rank < 4; ++rank) {
                    rsum[rank].resize(n);
                    tp2m::reduce_sum_f32_4(yr_n[0].data(), yr_n[1].data(), yr_n[2].data(), yr_n[3].data(),
                                           rsum[rank].data(), n);
                }
                bool r_eq = true;
                for (int rank = 1; rank < 4; ++rank)
                    if (std::memcmp(rsum[0].data(), rsum[rank].data(), n * sizeof(float)) != 0) r_eq = false;
                check(r_eq, "Win #48 TP=4 reduce_sum_f32_4 rank0==rank1==rank2==rank3 0-ULP");

                // Decode path: TP2ConvTailPlan (2D WG=32) on rank 0..3
                std::vector<float> dec_fo(n), dec_o(bstart ? 0u : n, 0.0f), dec_so(st_need, 0.0f);
                std::vector<float> dec_stk(ntok > 1 ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
                tp2m::ConvTailSpec ct{rsum[0].data(), n, st_in.data(), st_need, dec_so.data(), st_need,
                                      cw.data(), cw.size(),
                                      bstart ? nullptr : fi_all.data(), bstart ? 0u : n,
                                      dec_fo.data(), n,
                                      bstart ? nullptr : dec_o.data(), bstart ? 0u : n,
                                      ntok > 1 ? dec_stk.data() : nullptr, dec_stk.size(),
                                      ntok > 1 ? sst : 0u, off, E, ntok, scale};
                tp2m::eval_conv_tail_host(tp2m::ConvTailPlan::make(ct));

                // Prefill path: TP2ConvTailLargePlan on rank 3's reduced buffer
                std::vector<float> pf_fo(n), pf_o(bstart ? 0u : n, 0.0f), pf_so(st_need, 0.0f);
                std::vector<float> pf_stk(ntok > 1 ? static_cast<size_t>(ntok - 1) * sst : 0u, 0.0f);
                tp2m::ConvTailLargeSpec ctl{rsum[3].data(), n, st_in.data(), st_need, pf_so.data(), st_need,
                                            cw.data(), cw.size(),
                                            bstart ? nullptr : fi_all.data(), bstart ? 0u : n,
                                            pf_fo.data(), n,
                                            bstart ? nullptr : pf_o.data(), bstart ? 0u : n,
                                            ntok > 1 ? pf_stk.data() : nullptr, pf_stk.size(),
                                            ntok > 1 ? sst : 0u, off, E, ntok, scale};
                tp2m::eval_conv_tail_large_host(tp2m::ConvTailLargePlan::make(ctl));

                bool ok = (std::memcmp(dec_fo.data(), pf_fo.data(), n * sizeof(float)) == 0) &&
                          (std::memcmp(dec_so.data(), pf_so.data(), st_need * sizeof(float)) == 0) &&
                          (bstart || std::memcmp(dec_o.data(), pf_o.data(), n * sizeof(float)) == 0) &&
                          (ntok == 1 || std::memcmp(dec_stk.data(), pf_stk.data(), dec_stk.size() * sizeof(float)) == 0);
                if (ntok == M_MAX_T) {
                    m8_fo = dec_fo;
                    m8_o = dec_o;
                    m8_so = dec_so;
                    m8_stk = dec_stk;
                } else {
                    ok = ok && (std::memcmp(dec_fo.data(), m8_fo.data(), n * sizeof(float)) == 0) &&
                         (bstart || std::memcmp(dec_o.data(), m8_o.data(), n * sizeof(float)) == 0);
                }
                check(ok, "Win #48 TP=4 decode==prefill & M=1..8 prefix batch-invariance (bstart=0/1) 0-ULP");
            }

            // Explicit ntok = 16 (> SB_MAX = 8) prefill test: 4-way Q8_0 + reduce_sum_f32_4 + TP2ConvTailLarge + st_tok
            const size_t n16 = static_cast<size_t>(PF_NTOK) * E;
            const size_t sst16 = st_need + 16u;
            std::vector<float> rsum16[4], pf16_fo[4], pf16_o[4], pf16_so[4], pf16_stk[4];
            for (int rank = 0; rank < 4; ++rank) {
                rsum16[rank].resize(n16);
                tp2m::reduce_sum_f32_4(yr_all[0].data(), yr_all[1].data(), yr_all[2].data(), yr_all[3].data(),
                                       rsum16[rank].data(), n16);
                pf16_fo[rank].assign(n16, 0.0f);
                pf16_o[rank].assign(bstart ? 0u : n16, 0.0f);
                pf16_so[rank].assign(st_need, 0.0f);
                pf16_stk[rank].assign(static_cast<size_t>(PF_NTOK - 1) * sst16, 0.0f);
                tp2m::ConvTailLargeSpec ctl16{rsum16[rank].data(), n16, st_in.data(), st_need,
                                              pf16_so[rank].data(), st_need, cw.data(), cw.size(),
                                              bstart ? nullptr : fi_all.data(), bstart ? 0u : n16,
                                              pf16_fo[rank].data(), n16,
                                              bstart ? nullptr : pf16_o[rank].data(), bstart ? 0u : n16,
                                              pf16_stk[rank].data(), pf16_stk[rank].size(), sst16,
                                              off, E, PF_NTOK, scale};
                tp2m::eval_conv_tail_large_host(tp2m::ConvTailLargePlan::make(ctl16));
            }
            bool pf16_ok = true;
            for (int rank = 1; rank < 4; ++rank) {
                if (std::memcmp(pf16_fo[0].data(), pf16_fo[rank].data(), n16 * sizeof(float)) != 0 ||
                    std::memcmp(pf16_so[0].data(), pf16_so[rank].data(), st_need * sizeof(float)) != 0 ||
                    std::memcmp(pf16_stk[0].data(), pf16_stk[rank].data(), pf16_stk[0].size() * sizeof(float)) != 0 ||
                    (!bstart && std::memcmp(pf16_o[0].data(), pf16_o[rank].data(), n16 * sizeof(float)) != 0))
                    pf16_ok = false;
            }
            // Verify exact 0-ULP prefix match against M=8 decode (first 8 tokens, st_tok[0..6], and st_tok[7] == m8_so!)
            const size_t n8 = static_cast<size_t>(M_MAX_T) * E;
            pf16_ok = pf16_ok &&
                      std::memcmp(pf16_fo[0].data(), m8_fo.data(), n8 * sizeof(float)) == 0 &&
                      (bstart || std::memcmp(pf16_o[0].data(), m8_o.data(), n8 * sizeof(float)) == 0) &&
                      std::memcmp(pf16_stk[0].data(), m8_stk.data(), m8_stk.size() * sizeof(float)) == 0 &&
                      std::memcmp(pf16_stk[0].data() + static_cast<size_t>(M_MAX_T - 1) * sst16 + static_cast<size_t>(off) * 3u,
                                  m8_so.data() + static_cast<size_t>(off) * 3u,
                                  static_cast<size_t>(E) * 3u * sizeof(float)) == 0;
            // Verify remaining tokens 8..15 by feeding m8_so as st_in into a second M=8 ConvTailPlan!
            {
                std::vector<float> second8_fo(n8), second8_o(bstart ? 0u : n8, 0.0f), second8_so(st_need, 0.0f);
                std::vector<float> second8_stk(static_cast<size_t>(M_MAX_T - 1) * sst16, 0.0f);
                tp2m::ConvTailSpec ct2{rsum16[0].data() + n8, n8, m8_so.data(), st_need,
                                       second8_so.data(), st_need, cw.data(), cw.size(),
                                       bstart ? nullptr : (fi_all.data() + n8), bstart ? 0u : n8,
                                       second8_fo.data(), n8,
                                       bstart ? nullptr : second8_o.data(), bstart ? 0u : n8,
                                       second8_stk.data(), second8_stk.size(), sst16,
                                       off, E, M_MAX_T, scale};
                tp2m::eval_conv_tail_host(tp2m::ConvTailPlan::make(ct2));
                pf16_ok = pf16_ok &&
                          std::memcmp(pf16_fo[0].data() + n8, second8_fo.data(), n8 * sizeof(float)) == 0 &&
                          (bstart || std::memcmp(pf16_o[0].data() + n8, second8_o.data(), n8 * sizeof(float)) == 0) &&
                          std::memcmp(pf16_so[0].data(), second8_so.data(), st_need * sizeof(float)) == 0 &&
                          std::memcmp(pf16_stk[0].data() + static_cast<size_t>(M_MAX_T) * sst16,
                                      second8_stk.data(), second8_stk.size() * sizeof(float)) == 0;
            }
            check(pf16_ok, "Win #48 TP=4 ntok=16 (>SB_MAX) prefill rank0==1==2==3 & exact 8+8 decode state continuity (bstart=0/1) 0-ULP");
        }

        // 4-way sink_stride & r_head_off/r_head_stride disjoint union parity (nh=24 -> 4x6)
        const int nh_full = 24, nh_loc = 6, nr = 16;
        for (int ntok : {1, 4, 8}) {
            for (int q0 : {0, 3}) {
                if (q0 >= ntok) continue;
                std::vector<float> full_sinks((size_t)ntok * nh_full), full_R((size_t)ntok * nh_full * nr);
                for (size_t i = 0; i < full_sinks.size(); ++i) full_sinks[i] = static_cast<float>(i + 1);
                for (size_t i = 0; i < full_R.size(); ++i) full_R[i] = static_cast<float>(i + 1000);
                std::vector<float> recon_sinks((size_t)(ntok - q0) * nh_full, -1.0f);
                std::vector<float> recon_R((size_t)(ntok - q0) * nh_full * nr, -1.0f);
                for (int rank = 0; rank < 4; ++rank) {
                    const int sink_off = rank * nh_loc;
                    const int r_off = rank * nh_loc;
                    const float *lsk = full_sinks.data() + (size_t)q0 * nh_full + sink_off;
                    const float *R_q0 = full_R.data() + (size_t)q0 * nh_full * nr;
                    for (int t = 0; t < ntok - q0; ++t) {
                        for (int hh = 0; hh < nh_loc; ++hh) {
                            recon_sinks[(size_t)t * nh_full + (size_t)(rank * nh_loc + hh)] =
                                lsk[(size_t)t * nh_full + (size_t)hh];
                            for (int l = 0; l < nr; ++l)
                                recon_R[((size_t)t * nh_full + (size_t)(rank * nh_loc + hh)) * nr + l] =
                                    R_q0[((size_t)t * nh_full + (size_t)(r_off + hh)) * nr + l];
                        }
                    }
                }
                check(std::memcmp(recon_sinks.data(), full_sinks.data() + (size_t)q0 * nh_full,
                                  recon_sinks.size() * sizeof(float)) == 0 &&
                      std::memcmp(recon_R.data(), full_R.data() + (size_t)q0 * nh_full * nr,
                                  recon_R.size() * sizeof(float)) == 0,
                      "Win #48 TP=4 sink_stride & r_head_off/stride 4-way disjoint union parity");
            }
        }
    }

    // 4. merge_argmax_n 4-way tie-breaking & boundary (vocab=200960, vpad=201024, chunk=50256, rank3 valid=50192)
    //    + parse_tp4_cards / parse_tp_cards positive & negative tests
    {
        constexpr int32_t chunk_v = 50256; // 201024 / 4; rank 3 owns [150768, 200960) (50192 valid rows)
        {
            const float v[4] = {1.5f, 1.5f, 1.5f, 1.5f};
            const int32_t i[4] = {7, 3, 2, 1};
            check(tp2m::merge_argmax_n(v, i, 4, chunk_v) == 7,
                  "Win #48 merge_argmax_n 4-way tie prefers rank 0 (lowest global ID)");
        }
        {
            const float v[4] = {1.0f, 2.5f, 2.5f, 2.5f};
            const int32_t i[4] = {99, 123, 0, 0};
            check(tp2m::merge_argmax_n(v, i, 4, chunk_v) == chunk_v + 123,
                  "Win #48 merge_argmax_n tie among ranks 1/2/3 prefers rank 1");
        }
        {
            const float v[4] = {1.0f, 2.0f, 3.5f, 3.5f};
            const int32_t i[4] = {1, 2, 40000, 10};
            check(tp2m::merge_argmax_n(v, i, 4, chunk_v) == 2 * chunk_v + 40000,
                  "Win #48 merge_argmax_n tie between ranks 2/3 prefers rank 2");
        }
        {
            const float v[4] = {-1.0f, -0.5f, 0.25f, 4.0f};
            const int32_t i[4] = {0, 0, 0, 50191}; // last valid token = 150768 + 50191 = 200959 = vocab - 1
            check(tp2m::merge_argmax_n(v, i, 4, chunk_v) == 200959,
                  "Win #48 merge_argmax_n rank 3 last valid vocab boundary (200959)");
        }
        {
            // Verify Bridge::merge_greedy(nl=8) with world=4
            tp2m::Bridge br;
            br.init(64, chunk_v, 32, 4);
            for (int t = 0; t < tp2m::M_MAX; ++t) {
                for (int r = 0; r < 4; ++r) {
                    br.h_amx_v[r][t] = (r == (t % 4)) ? 9.0f : 1.0f;
                    br.h_amx_i[r][t] = 100 + t;
                }
            }
            br.merge_greedy(tp2m::M_MAX);
            bool mg_ok = true;
            for (int t = 0; t < tp2m::M_MAX; ++t)
                if (br.merged_ids[t] != (t % 4) * chunk_v + 100 + t) mg_ok = false;
            check(mg_ok, "Win #48 Bridge::merge_greedy(world=4) across M=8 tokens");
        }

        // parse_tp4_cards / parse_tp_cards positive & negative tests
        int cards[4] = {-1, -1, -1, -1};
        check(!tp2m::parse_tp4_cards(nullptr, 6, cards), "parse_tp4_cards nullptr disables");
        check(!tp2m::parse_tp4_cards("", 6, cards), "parse_tp4_cards empty disables");
        check(!tp2m::parse_tp4_cards("0", 6, cards), "parse_tp4_cards '0' disables");
        check(tp2m::parse_tp4_cards("0,1,2,3", 6, cards) &&
              cards[0] == 0 && cards[1] == 1 && cards[2] == 2 && cards[3] == 3,
              "parse_tp4_cards accepts '0,1,2,3'");
        check(tp2m::parse_tp4_cards("5,3,1,0", 6, cards) &&
              cards[0] == 5 && cards[1] == 3 && cards[2] == 1 && cards[3] == 0,
              "parse_tp4_cards accepts '5,3,1,0'");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("0,1,2,1", 6, cards); }, "distinct", "parse_tp4_cards rejects duplicate");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("0,1,2", 6, cards); }, "expected 4", "parse_tp4_cards rejects 3 cards");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("0,1,2,3,4", 6, cards); }, "too many", "parse_tp4_cards rejects 5 cards");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("0,1,2,3,", 6, cards); }, "too many", "parse_tp4_cards rejects trailing comma");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("0,,2,3", 6, cards); }, "empty", "parse_tp4_cards rejects empty slot");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("0,a,2,3", 6, cards); }, "non-digit", "parse_tp4_cards rejects non-digit");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("-1,1,2,3", 6, cards); }, "non-digit", "parse_tp4_cards rejects negative");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("0,1,2,6", 6, cards); }, "out of range", "parse_tp4_cards rejects card >= n_gpus");
        must_throw_msg([&] { (void)tp2m::parse_tp4_cards("0,1,2,3", 3, cards); }, "out of range", "parse_tp4_cards rejects card >= 3 GPUs");
        must_throw_msg([&] { (void)tp2m::parse_tp_cards("0,1,2", 3, 6, cards); }, "2 or 4", "parse_tp_cards rejects world=3");
        must_throw_msg([&] { (void)tp2m::parse_tp_cards("0,1,2,3", 4, 6, nullptr); }, "null", "parse_tp_cards rejects null cards_out");
    }
}

static void test_win49() {
    // 1. Runtime-dispatched AVX-512F / AVX2 / scalar reduce_sum_f32_4 strict 0-ULP IEEE-754 bit-identity
    //    across all finite, signed-zero, subnormal, infinite, and rounding-sensitive pairwise-tree inputs.
    {
        Rng rng(0x49495349ull);
        const int tier = tp2m::reduce_sum_simd_tier();
        const size_t sizes[] = {0u, 1u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 33u, 2304u, 18432u, 65553u};
        const float specials[10] = {
            0.0f, -0.0f, 1.0f, -1.0f,
            1073741824.0f, -1073741824.0f, // 2^30, -2^30 (rounding-sensitive pairwise tree!)
            1.40129846e-45f, -5.87747175e-39f, // subnormals
            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()
        };
        for (size_t n : sizes) {
            std::vector<float> p0(n), p1(n), p2(n), p3(n);
            for (size_t i = 0; i < n; ++i) {
                if (i < 16u) {
                    p0[i] = specials[(i + 0u) % 10u];
                    p1[i] = specials[(i + 2u) % 10u];
                    p2[i] = specials[(i + 5u) % 10u];
                    p3[i] = specials[(i + 7u) % 10u];
                } else {
                    const float exp_sc = (i % 7u == 0u) ? 1e12f : (i % 7u == 1u) ? 1e-38f : 1.0f;
                    p0[i] = rng.uniform(-4.0f, 4.0f) * exp_sc;
                    p1[i] = rng.uniform(-4.0f, 4.0f) * exp_sc;
                    p2[i] = rng.uniform(-4.0f, 4.0f) * exp_sc;
                    p3[i] = rng.uniform(-4.0f, 4.0f) * exp_sc;
                }
            }
            // Pin index 4 (if present) to exact (2^30, 1.0f, -2^30, 1.0f) -> must yield +0.0f (NOT 1.0f)
            if (n > 4u) {
                p0[4] = 1073741824.0f; p1[4] = 1.0f; p2[4] = -1073741824.0f; p3[4] = 1.0f;
            }
            // Pin index 0 (if present) to (-0.0f, -0.0f, -0.0f, -0.0f) -> must preserve -0.0f sign bit!
            if (n > 0u) {
                p0[0] = -0.0f; p1[0] = -0.0f; p2[0] = -0.0f; p3[0] = -0.0f;
            }
            std::vector<float> ref(n, 0.0f), got(n, 0.0f);
            tp2m::reduce_sum_f32_4_scalar(p0.data(), p1.data(), p2.data(), p3.data(), ref.data(), n);
            tp2m::reduce_sum_f32_4(p0.data(), p1.data(), p2.data(), p3.data(), got.data(), n);
            bool eq = (n == 0u) || (std::memcmp(ref.data(), got.data(), n * sizeof(float)) == 0);
            if (n > 0u && std::bit_cast<uint32_t>(got[0]) != 0x80000000u) eq = false;
            if (n > 4u && std::bit_cast<uint32_t>(got[4]) != 0x00000000u) eq = false;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__SYCL_DEVICE_ONLY__)
            if (tier >= 1) {
                std::vector<float> v2(n, 0.0f);
                tp2m::reduce_sum_f32_4_avx2(p0.data(), p1.data(), p2.data(), p3.data(), v2.data(), n);
                if (n > 0u && std::memcmp(ref.data(), v2.data(), n * sizeof(float)) != 0) eq = false;
            }
            if (tier >= 2) {
                std::vector<float> v512(n, 0.0f);
                tp2m::reduce_sum_f32_4_avx512(p0.data(), p1.data(), p2.data(), p3.data(), v512.data(), n);
                if (n > 0u && std::memcmp(ref.data(), v512.data(), n * sizeof(float)) != 0) eq = false;
            }
#endif
            check(eq, "Win #49 SIMD AVX-512F/AVX2/scalar reduce_sum_f32_4 0-ULP bit-identity");
        }
    }

    // 2. partition_range_16 exact disjoint union + 16-float alignment across edge sizes
    {
        const size_t totals[] = {0u, 1u, 2u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 100u, 2304u, 2304u * 2048u};
        for (int world : {1, 2, 4}) {
            for (size_t tot : totals) {
                size_t prev_hi = 0;
                bool ok = true;
                for (int r = 0; r < world; ++r) {
                    size_t lo = 999999u, hi = 999999u;
                    tp2m::partition_range_16(tot, r, world, lo, hi);
                    if (lo != prev_hi || hi < lo || hi > tot) ok = false;
                    if (lo < tot && (lo % 16u) != 0u) ok = false;
                    if (r + 1 < world && hi < tot && (hi % 16u) != 0u) ok = false;
                    prev_hi = hi;
                }
                if (prev_hi != tot) ok = false;
                check(ok, "Win #49 partition_range_16 exact disjoint 16-aligned union");
            }
        }
    }

    // 3. 4-rank partitioned prefill abort propagation between bar #1 and bar #2
    {
        tp2m::Bridge br;
        br.init(64, 50256, 32, 4);
        br.bar.reset();
        must_throw_msg([&]() {
            br.worker.run_all(4, [&](int r) {
                br.bar.arrive("win49_abort_bar1");
                if (r == 2) {
                    br.bar.abort();
                    throw std::runtime_error("win49_rank2_mid_reduce_abort");
                }
                br.bar.arrive("win49_abort_bar2");
            });
        }, "win49_rank2_mid_reduce_abort", "Win #49 2-barrier partitioned prefill abort propagates root cause");
    }

    // 4. Multi-threaded vs single-threaded (n_threads = 1 vs 8 vs 4 vs 0) bit-identical repack verification
    //    for dspreg::repack_from_gguf_q8, df2q4::repack_q4_from_gguf_q8, and df2q4::repack_q4_from_q6_rows!
    {
        Rng rng(0x49444632ull);
        auto fnv_bytes = [](const std::vector<uint8_t> &v) noexcept -> uint64_t {
            uint64_t h = 0xcbf29ce484222325ull;
            for (uint8_t b : v) {
                h ^= static_cast<uint64_t>(b);
                h *= 0x100000001b3ull;
            }
            return h;
        };

        // 4a. Q8_0 -> dspreg_q8 and Q8_0 -> df2q4 (LS_MSE & SYM_MAX7)
        const int N = 256, K = 256;
        const size_t raw_q8_b = static_cast<size_t>(N) * static_cast<size_t>(K / 32) * 34u;
        std::vector<uint8_t> raw_q8(raw_q8_b);
        const uint16_t fp16_sc[4] = {0x2c00u, 0x3000u, 0x3400u, 0x3800u};
        for (size_t blk = 0; blk < raw_q8_b / 34u; ++blk) {
            uint8_t *p = raw_q8.data() + blk * 34u;
            const uint16_t sc = fp16_sc[rng.next() & 3u];
            p[0] = static_cast<uint8_t>(sc & 0xFFu);
            p[1] = static_cast<uint8_t>(sc >> 8);
            for (int j = 0; j < 32; ++j)
                p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next() % 255u) - 127));
        }

        const size_t q8_rp_b = ink::dspreg::repack_q8_bytes(N, K);
        std::vector<uint8_t> q8_t1(q8_rp_b, 0u), q8_t8(q8_rp_b, 0xA5u), q8_t0(q8_rp_b, 0x5Au);
        ink::dspreg::repack_from_gguf_q8(raw_q8.data(), raw_q8.size(), q8_t1.data(), q8_t1.size(), N, K, 1);
        ink::dspreg::repack_from_gguf_q8(raw_q8.data(), raw_q8.size(), q8_t8.data(), q8_t8.size(), N, K, 8);
        ink::dspreg::repack_from_gguf_q8(raw_q8.data(), raw_q8.size(), q8_t0.data(), q8_t0.size(), N, K, 0);
        check(std::memcmp(q8_t1.data(), q8_t8.data(), q8_rp_b) == 0 &&
              std::memcmp(q8_t1.data(), q8_t0.data(), q8_rp_b) == 0,
              "Win #49 dspreg::repack_from_gguf_q8 1-thread == 8-thread == auto 0-bit diff");
        mix_u64(fnv_bytes(q8_t1));

        const size_t q4_rp_b = ink::df2q4::repack_q4_bytes(N, K);
        for (auto rule : {ink::df2q4::Q4Rule::LS_MSE, ink::df2q4::Q4Rule::SYM_MAX7}) {
            std::vector<uint8_t> q4_t1(q4_rp_b, 0u), q4_t4(q4_rp_b, 0xA5u), q4_t8(q4_rp_b, 0x5Au);
            ink::df2q4::repack_q4_from_gguf_q8(raw_q8.data(), raw_q8.size(), q4_t1.data(), q4_t1.size(), N, K, rule, 1);
            ink::df2q4::repack_q4_from_gguf_q8(raw_q8.data(), raw_q8.size(), q4_t4.data(), q4_t4.size(), N, K, rule, 4);
            ink::df2q4::repack_q4_from_gguf_q8(raw_q8.data(), raw_q8.size(), q4_t8.data(), q4_t8.size(), N, K, rule, 8);
            check(std::memcmp(q4_t1.data(), q4_t4.data(), q4_rp_b) == 0 &&
                  std::memcmp(q4_t1.data(), q4_t8.data(), q4_rp_b) == 0,
                  "Win #49 df2q4::repack_q4_from_gguf_q8 1-thread == 4-thread == 8-thread 0-bit diff");
            mix_u64(fnv_bytes(q4_t1));
        }

        // 4b. Q6_K (raw & planar, sequential & shuffled row_ids, padded tail rows [247..256)) -> df2q4
        const int src_rows = 300, n_rows = 247, pad_rows = 256, K6 = 512;
        std::vector<int32_t> rids(static_cast<size_t>(n_rows));
        for (int r = 0; r < n_rows; ++r) rids[static_cast<size_t>(r)] = (r * 37 + 13) % src_rows;
        for (bool planar : {false, true}) {
            const size_t rb = planar
                ? (static_cast<size_t>(K6) / 2u + static_cast<size_t>(K6) / 4u +
                   static_cast<size_t>(K6) / 16u + static_cast<size_t>(K6) / 128u + 16u)
                : (static_cast<size_t>(K6 / 256) * 210u);
            std::vector<uint8_t> src_q6(static_cast<size_t>(src_rows) * rb);
            for (size_t i = 0; i < src_q6.size(); ++i) src_q6[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
            // Force valid finite FP16 scales in the d slots
            for (int r = 0; r < src_rows; ++r) {
                uint8_t *row = src_q6.data() + static_cast<size_t>(r) * rb;
                for (int sb = 0; sb < K6 / 256; ++sb) {
                    const uint16_t sc = fp16_sc[rng.next() & 3u];
                    uint8_t *dp = planar
                        ? (row + K6 / 2 + K6 / 4 + K6 / 16 + 2 * sb)
                        : (row + static_cast<size_t>(sb) * 210u + 208u);
                    dp[0] = static_cast<uint8_t>(sc & 0xFFu);
                    dp[1] = static_cast<uint8_t>(sc >> 8);
                }
            }
            const size_t dst_b = ink::df2q4::repack_q4_bytes(pad_rows, K6);
            for (const int32_t *ids : {static_cast<const int32_t *>(nullptr), static_cast<const int32_t *>(rids.data())}) {
                std::vector<uint8_t> d1(dst_b, 0u), d8(dst_b, 0xCCu), d0(dst_b, 0x33u);
                ink::df2q4::repack_q4_from_q6_rows(src_q6.data(), src_q6.size(), rb, src_rows, planar,
                                                   ids, n_rows, pad_rows, K6, d1.data(), d1.size(),
                                                   ink::df2q4::Q4Rule::LS_MSE, 1);
                ink::df2q4::repack_q4_from_q6_rows(src_q6.data(), src_q6.size(), rb, src_rows, planar,
                                                   ids, n_rows, pad_rows, K6, d8.data(), d8.size(),
                                                   ink::df2q4::Q4Rule::LS_MSE, 8);
                ink::df2q4::repack_q4_from_q6_rows(src_q6.data(), src_q6.size(), rb, src_rows, planar,
                                                   ids, n_rows, pad_rows, K6, d0.data(), d0.size(),
                                                   ink::df2q4::Q4Rule::LS_MSE, 0);
                check(std::memcmp(d1.data(), d8.data(), dst_b) == 0 &&
                      std::memcmp(d1.data(), d0.data(), dst_b) == 0,
                      "Win #49 df2q4::repack_q4_from_q6_rows 1-thread == 8-thread == auto 0-bit diff");
                mix_u64(fnv_bytes(d1));
            }
        }
    }
}

static void test_win53c_tp_sync() {
    Rng rng(0x53C053C0ull);

    // 1. REDUCE4_SIMD_MIN == 4096 & REDUCE4_AVX2_MIN == 4096 + 0-ULP scalar == dispatch parity across M=1..8 + tails
    check(tp2m::REDUCE4_SIMD_MIN == 4096u && tp2m::REDUCE4_AVX2_MIN == 4096u && tp2m::SHARED_SUM_MIN == 4096u,
          "Win #53C thresholds (REDUCE4_SIMD_MIN=4096, REDUCE4_AVX2_MIN=4096, SHARED_SUM_MIN=4096)");
    const size_t lens[] = {1u, 7u, 15u, 16u, 17u, 2047u, 2048u, 2304u, 2319u, 4095u, 4096u, 4608u, 9216u, 18432u, 65537u};
    for (size_t n : lens) {
        tp2m::PageAlignedVec<float> p0(n), p1(n), p2(n), p3(n), ref(n), got(n);
        for (size_t i = 0; i < n; ++i) {
            p0[i] = rng.uniform(-3.0f, 3.0f);
            p1[i] = rng.uniform(-3.0f, 3.0f);
            p2[i] = rng.uniform(-3.0f, 3.0f);
            p3[i] = rng.uniform(-3.0f, 3.0f);
        }
        tp2m::reduce_sum_f32_4_scalar(p0.data(), p1.data(), p2.data(), p3.data(), ref.data(), n);
        tp2m::reduce_sum_f32_4(p0.data(), p1.data(), p2.data(), p3.data(), got.data(), n);
        bool eq = (std::memcmp(ref.data(), got.data(), n * sizeof(float)) == 0);
        for (size_t i = 0; i < n; ++i) {
            mix_u64(std::bit_cast<uint32_t>(got[i]));
            ++g_words;
        }
        check(eq, "Win #53C reduce_sum_f32_4 0-ULP bit-exact vs scalar (incl. n=2048..18432 & tails)");
    }

    // 2. Bridge TP=4 staging buffer extents + PageAlignedAllocator helper alignment & overflow guard
    {
        tp2m::Bridge br;
        br.init(2304, 50256, 32, 4);
        bool sized_ok = true;
        for (int b = 0; b < 2; ++b) {
            if (br.h_sum_shared[b].size() != static_cast<size_t>(tp2m::M_MAX) * 2304u) sized_ok = false;
            if (br.h_sum_pf[b].size() != static_cast<size_t>(tp2m::PF_CHUNK) * 2304u) sized_ok = false;
            for (int r = 0; r < 4; ++r) {
                if (br.h_y[r][b].size() != static_cast<size_t>(tp2m::M_MAX) * 2304u) sized_ok = false;
                if (br.h_sum[r][b].size() != static_cast<size_t>(tp2m::M_MAX) * 2304u) sized_ok = false;
                if (br.h_y_pf[r][b].size() != static_cast<size_t>(tp2m::PF_CHUNK) * 2304u) sized_ok = false;
            }
        }
        check(sized_ok, "Win #53C Bridge TP=4 staging buffers allocated with expected extents");
        tp2m::PageAlignedVec<float> pv(4096u, 1.0f);
        check((reinterpret_cast<std::uintptr_t>(pv.data()) % tp2m::PAGE_ALIGN) == 0u,
              "Win #53C PageAlignedVec helper returns 4096B aligned ordinary pageable RAM");

        bool bad_alloc_ok = false;
        try {
            tp2m::PageAlignedAllocator<float, tp2m::PAGE_ALIGN> alloc;
            (void)alloc.allocate(std::numeric_limits<size_t>::max() / sizeof(float) + 1u);
        } catch (const std::bad_alloc &) {
            bad_alloc_ok = true;
        }
        check(bad_alloc_ok, "Win #53C PageAlignedAllocator rejects size overflow with bad_alloc");
    }

    // 3. 4-thread concurrent SHARED_SUM double-buffered ping-pong parity across M=2, 4, 8 & non-multiple of 16
    {
        tp2m::Bridge br;
        br.init(2304, 50256, 32, 4);
        const size_t test_ns[] = {4608u, 4623u, 9216u, 18432u};
        for (size_t n : test_ns) {
            std::vector<float> rank_out[4];
            for (int r = 0; r < 4; ++r) rank_out[r].assign(n, 0.0f);
            bool all_steps_ok = true;
            for (int step = 0; step < 6; ++step) {
                br.bar.reset();
                br.worker.run_all(4, [&](int rank) {
                    int exch = 0;
                    for (int s = 0; s < 16; ++s) {
                        const int buf = tp2m::next_exchange_slot(exch);
                        const uint32_t seed = static_cast<uint32_t>(step * 16 + s);
                        for (size_t i = 0; i < n; ++i) {
                            const int32_t v = static_cast<int32_t>(((i * 17u + seed * 31u + static_cast<uint32_t>(rank) * 7u) % 2001u)) - 1000;
                            br.h_y[rank][buf][i] = static_cast<float>(v) * 0.001f;
                        }
                        br.bar.arrive("win53c_shared_sum_bar1");
                        size_t lo = 0, hi = 0;
                        tp2m::partition_range_16(n, rank, 4, lo, hi);
                        if (hi > lo) {
                            tp2m::reduce_sum_f32_4(br.h_y[0][buf].data() + lo, br.h_y[1][buf].data() + lo,
                                                   br.h_y[2][buf].data() + lo, br.h_y[3][buf].data() + lo,
                                                   br.h_sum_shared[buf].data() + lo, hi - lo);
                        }
                        br.bar.arrive("win53c_shared_sum_bar2");
                        if (s == 15) {
                            std::memcpy(rank_out[rank].data(), br.h_sum_shared[buf].data(), n * sizeof(float));
                        }
                    }
                });
                const uint32_t seed = static_cast<uint32_t>(step * 16 + 15);
                for (size_t i = 0; i < n; ++i) {
                    float vals[4];
                    for (int r = 0; r < 4; ++r) {
                        const int32_t v = static_cast<int32_t>(((i * 17u + seed * 31u + static_cast<uint32_t>(r) * 7u) % 2001u)) - 1000;
                        vals[r] = static_cast<float>(v) * 0.001f;
                    }
                    const float ref_v = tp2m::add_f32(tp2m::add_f32(vals[0], vals[1]), tp2m::add_f32(vals[2], vals[3]));
                    const uint32_t ref_b = std::bit_cast<uint32_t>(ref_v);
                    for (int r = 0; r < 4; ++r) {
                        if (std::bit_cast<uint32_t>(rank_out[r][i]) != ref_b) all_steps_ok = false;
                    }
                }
            }
            check(all_steps_ok, "Win #53C 4-thread SHARED_SUM double-buffered ping-pong 0-ULP parity");
        }
    }

    // 4. poll_complete_bounded state machine + throw-fence + lock-free AsyncErrState + parse_tp_poll_us
    {
        int wait_calls = 0, poll_calls = 0;
        const auto o0 = tp2m::poll_complete_bounded([&]() { ++poll_calls; return true; }, [&]() { ++wait_calls; }, 300);
        check(o0 == tp2m::PollOutcome::IMMEDIATE && poll_calls == 1 && wait_calls == 1,
              "Win #53C poll_complete_bounded IMMEDIATE executes wait fence");

        wait_calls = 0; poll_calls = 0;
        const auto o1 = tp2m::poll_complete_bounded([&]() { return ++poll_calls >= 5; }, [&]() { ++wait_calls; }, 5000);
        check(o1 == tp2m::PollOutcome::POLLED && poll_calls == 5 && wait_calls == 1,
              "Win #53C poll_complete_bounded POLLED completes in user space + wait fence");

        wait_calls = 0; poll_calls = 0;
        const auto o2 = tp2m::poll_complete_bounded([&]() { ++poll_calls; return true; }, [&]() { ++wait_calls; }, 0);
        check(o2 == tp2m::PollOutcome::WAITED && poll_calls == 0 && wait_calls == 1,
              "Win #53C poll_complete_bounded(poll_us=0) skips poll and waits directly");

        wait_calls = 0;
        bool caught = false;
        try {
            (void)tp2m::poll_complete_bounded(
                []() -> bool { throw std::runtime_error("poll_fail"); },
                [&]() { ++wait_calls; }, 300);
        } catch (const std::runtime_error &e) {
            caught = (std::string(e.what()) == "poll_fail");
        }
        check(caught && wait_calls == 1,
              "Win #53C poll_complete_bounded runs wait fence even when is_complete_fn throws");

        tp2m::AsyncErrState st;
        st.rethrow();
        check(!st.has_err.load(std::memory_order_acquire), "Win #53C AsyncErrState starts clear");
        st.latch(std::make_exception_ptr(std::runtime_error("latched_async_err")));
        check(st.has_err.load(std::memory_order_acquire), "Win #53C AsyncErrState::latch sets atomic has_err");
        bool async_caught = false;
        try {
            st.rethrow();
        } catch (const std::runtime_error &e) {
            async_caught = (std::string(e.what()) == "latched_async_err");
        }
        check(async_caught && !st.has_err.load(std::memory_order_acquire),
              "Win #53C AsyncErrState::rethrow delivers error and resets atomic flag");

        // Combined poll_and_check_async: polling throws + wait succeeds + async latch set -> BOTH wait & latch clear run!
        {
            tp2m::AsyncErrState st_comb;
            st_comb.latch(std::make_exception_ptr(std::runtime_error("async_latched_during_poll")));
            int comb_wait = 0;
            bool comb_caught = false;
            try {
                (void)tp2m::poll_and_check_async(
                    []() -> bool { throw std::runtime_error("poll_query_err"); },
                    [&]() { ++comb_wait; },
                    &st_comb, 300);
            } catch (const std::runtime_error &e) {
                comb_caught = (std::string(e.what()) == "poll_query_err");
            }
            check(comb_caught && comb_wait == 1 && !st_comb.has_err.load(std::memory_order_acquire),
                  "Win #53C poll_and_check_async runs wait fence & clears async latch even when poll throws");
        }
        // Combined poll_and_check_async: poll succeeds + wait throws + async latch set -> async latch consumed & rethrown!
        {
            tp2m::AsyncErrState st_comb;
            st_comb.latch(std::make_exception_ptr(std::runtime_error("async_root_err")));
            int comb_wait = 0;
            bool comb_caught = false;
            try {
                (void)tp2m::poll_and_check_async(
                    []() { return true; },
                    [&]() { ++comb_wait; throw std::runtime_error("wait_err"); },
                    &st_comb, 300);
            } catch (const std::runtime_error &e) {
                comb_caught = (std::string(e.what()) == "async_root_err");
            }
            check(comb_caught && comb_wait == 1 && !st_comb.has_err.load(std::memory_order_acquire),
                  "Win #53C poll_and_check_async checks & clears async latch even when wait_fn throws");
        }

        check(tp2m::parse_tp_poll_us(nullptr) == tp2m::POLL_US_DEFAULT &&
                  tp2m::parse_tp_poll_us("") == tp2m::POLL_US_DEFAULT &&
                  tp2m::parse_tp_poll_us("0") == 0 &&
                  tp2m::parse_tp_poll_us("300") == 300 &&
                  tp2m::parse_tp_poll_us("100000") == 100000,
              "Win #53C parse_tp_poll_us accepts valid bounds");
        for (const char *bad : {"-1", "100001", "abc", "300us", " 300"}) {
            bool threw = false;
            try {
                (void)tp2m::parse_tp_poll_us(bad);
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            check(threw, "Win #53C parse_tp_poll_us rejects invalid input");
        }
    }
}

void test_win54_nff_split_combine_and_all_experts() {
    // Verify CombinePlan + eval_combine_host for nseg in {1, 2, 3, 5} (nff_loc in {256, 320, 576, 1152})
    // AND all_experts (e_lo = 0, e_hi = 128, e_base = 0) across RouteFilterPlan, FilterPlan, PrefillGroupPlan,
    // and PrefillCombinePlan -> exact 0-ULP decode == prefill parity!
    constexpr int E = 64;
    Rng rng(202654ull);

    std::vector<float> escale(tp2m::NE_EXPERTS);
    for (float &v : escale) v = 0.5f + 0.25f * rng.uniform(-2.0f, 2.0f);

    for (const int ntok : {1, 2, 4, 8}) {
        const int K = ntok * tp2m::NU_SLOTS;
        std::vector<float> logits(static_cast<size_t>(ntok) * tp2m::NE_EXPERTS);
        std::vector<float> bias(tp2m::NE_EXPERTS);
        for (float &v : logits) v = rng.uniform(-2.0f, 2.0f);
        for (float &v : bias) v = 0.1f * rng.uniform(-2.0f, 2.0f);

        std::vector<int32_t> ids(K, 0), tile_exp(K, 0), tile_s0(K, 0), tile_n(K, 0), slots(K, 0), sloc(K, -1);
        std::vector<float> wts(K, 0.0f);
        int32_t ntiles = 0;

        tp2m::RouteFilterSpec rfs{};
        rfs.logits = logits.data(); rfs.logits_cap = logits.size();
        rfs.bias = bias.data(); rfs.bias_cap = bias.size();
        rfs.ids = ids.data(); rfs.ids_cap = ids.size();
        rfs.wts = wts.data(); rfs.wts_cap = wts.size();
        rfs.ntiles = &ntiles; rfs.ntiles_cap = 1;
        rfs.tile_exp = tile_exp.data(); rfs.tile_exp_cap = tile_exp.size();
        rfs.tile_s0 = tile_s0.data(); rfs.tile_s0_cap = tile_s0.size();
        rfs.tile_n = tile_n.data(); rfs.tile_n_cap = tile_n.size();
        rfs.slots = slots.data(); rfs.slots_cap = slots.size();
        rfs.sloc = sloc.data(); rfs.sloc_cap = sloc.size();
        rfs.ntok = ntok;
        rfs.e_lo = 0;
        rfs.e_hi = tp2m::NE_EXPERTS;
        rfs.e_base = 0;
        rfs.wscale = 1.0f;
        tp2m::eval_route_filter_host(tp2m::RouteFilterPlan::make(rfs));

        // Every single routed slot must be mapped (sloc[s] >= 0) under all_experts [0, 128)
        bool all_mapped = true;
        int total_rows = 0;
        for (int s = 0; s < K; ++s) {
            if (sloc[s] < 0) all_mapped = false;
        }
        for (int tl = 0; tl < ntiles; ++tl) {
            total_rows += tile_n[tl];
            if (tile_exp[tl] < 0 || tile_exp[tl] >= tp2m::NE_EXPERTS) all_mapped = false;
        }
        check(all_mapped && total_rows == K && ntiles >= 1 && ntiles <= K,
              "Win #54 RouteFilterPlan all_experts [0,128) maps all K slots cleanly");

        // PrefillGroupPlan with [0, 128) must also map all K slots with exact tile_exp in [0, 128)
        std::vector<int32_t> ec(tp2m::NE_EXPERTS, 0);
        const size_t pf_tmax = static_cast<size_t>(tp2m::NE_EXPERTS) + static_cast<size_t>(K) / tp2m::PF_MOE_TS;
        std::vector<int32_t> pf_te(pf_tmax, 0), pf_ts0(pf_tmax, 0), pf_tn(pf_tmax, 0), pf_sl(K, 0);
        int32_t pf_nt = 0;
        tp2m::PrefillGroupSpec pgs{};
        pgs.ids = ids.data(); pgs.ids_cap = ids.size();
        pgs.ecount = ec.data(); pgs.ecount_cap = ec.size();
        pgs.ntiles = &pf_nt; pgs.ntiles_cap = 1;
        pgs.tile_exp = pf_te.data(); pgs.tile_exp_cap = pf_te.size();
        pgs.tile_s0 = pf_ts0.data(); pgs.tile_s0_cap = pf_ts0.size();
        pgs.tile_n = pf_tn.data(); pgs.tile_n_cap = pf_tn.size();
        pgs.slots = pf_sl.data(); pgs.slots_cap = pf_sl.size();
        pgs.K = K; pgs.e_lo = 0; pgs.e_hi = tp2m::NE_EXPERTS;
        tp2m::eval_prefill_group_host(tp2m::PrefillGroupPlan::make(pgs));
        int pf_sum = 0;
        for (int tl = 0; tl < pf_nt; ++tl) pf_sum += pf_tn[tl];
        check(pf_sum == K && pf_nt >= 1, "Win #54 PrefillGroupPlan all_experts [0,128) covers all K slots");

        // Test segmented CombinePlan for nseg in {1, 2, 3, 5} against flat CombinePlan & PrefillCombinePlan [0,128)
        for (const int nseg : {1, 2, 3, 5}) {
            std::vector<float> y_seg(static_cast<size_t>(K) * static_cast<size_t>(nseg) * tp2m::M_MAX * E, 0.0f);
            std::vector<float> y_flat(static_cast<size_t>(K) * E, 0.0f);
            for (int s = 0; s < K; ++s) {
                const int loc = sloc[s];
                const int tl = loc >> 4;
                const int r = loc & 15;
                for (int c = 0; c < E; ++c) {
                    float sum = 0.0f;
                    for (int g = 0; g < nseg; ++g) {
                        const float v = rng.uniform(-2.0f, 2.0f);
                        y_seg[(static_cast<size_t>(tl * nseg + g) * tp2m::M_MAX + static_cast<size_t>(r)) * E + c] = v;
                        sum = tp2m::add_f32(sum, v);
                    }
                    y_flat[static_cast<size_t>(s) * E + c] = sum;
                }
            }
            std::vector<float> out_seg(static_cast<size_t>(ntok) * E, 0.0f);
            std::vector<float> out_flat(static_cast<size_t>(ntok) * E, 0.0f);
            std::vector<float> out_pf(static_cast<size_t>(ntok) * E, 0.0f);

            tp2m::CombineSpec cs_seg{};
            cs_seg.y_src = y_seg.data(); cs_seg.y_src_cap = y_seg.size();
            cs_seg.sloc = sloc.data(); cs_seg.sloc_cap = sloc.size();
            cs_seg.ids = ids.data(); cs_seg.ids_cap = ids.size();
            cs_seg.wts = wts.data(); cs_seg.wts_cap = wts.size();
            cs_seg.escale = escale.data(); cs_seg.escale_cap = escale.size();
            cs_seg.y_out = out_seg.data(); cs_seg.y_out_cap = out_seg.size();
            cs_seg.ntok = ntok; cs_seg.E = E;
            cs_seg.tiles = K; cs_seg.nseg = nseg; cs_seg.mmax = tp2m::M_MAX;
            cs_seg.segmented = true;
            tp2m::eval_combine_host(tp2m::CombinePlan::make(cs_seg));

            tp2m::CombineSpec cs_flat = cs_seg;
            cs_flat.y_src = y_flat.data(); cs_flat.y_src_cap = y_flat.size();
            cs_flat.y_out = out_flat.data(); cs_flat.y_out_cap = out_flat.size();
            cs_flat.tiles = 0; cs_flat.nseg = 0; cs_flat.mmax = 0; cs_flat.segmented = false;
            tp2m::eval_combine_host(tp2m::CombinePlan::make(cs_flat));

            tp2m::PrefillCombineSpec pcs{};
            pcs.y_src = y_flat.data(); pcs.y_src_cap = y_flat.size();
            pcs.ids = ids.data(); pcs.ids_cap = ids.size();
            pcs.wts = wts.data(); pcs.wts_cap = wts.size();
            pcs.escale = escale.data(); pcs.escale_cap = escale.size();
            pcs.y_out = out_pf.data(); pcs.y_out_cap = out_pf.size();
            pcs.ntok = ntok; pcs.E = E; pcs.e_lo = 0; pcs.e_hi = tp2m::NE_EXPERTS;
            tp2m::eval_prefill_combine_host(tp2m::PrefillCombinePlan::make(pcs));

            bool exact_seg_flat = true, exact_pf_flat = true;
            for (size_t i = 0; i < out_seg.size(); ++i) {
                const uint32_t bs = std::bit_cast<uint32_t>(out_seg[i]);
                const uint32_t bf = std::bit_cast<uint32_t>(out_flat[i]);
                const uint32_t bp = std::bit_cast<uint32_t>(out_pf[i]);
                if (bs != bf) exact_seg_flat = false;
                if (bp != bf) exact_pf_flat = false;
                mix_u64(bs);
                ++g_words;
            }
            check(exact_seg_flat && exact_pf_flat,
                  "Win #54 segmented(nseg in {1,2,3,5}) == flat == PrefillCombine [0,128) 0-ULP parity");
        }
    }

    // Hostile metadata bounds checks (Audit #160): sloc with tl >= tiles or r >= mmax, and OOB ids[slot] with escale
    {
        constexpr int ntok = 1, K = tp2m::NU_SLOTS, tiles = 2, nseg = 2, mmax = tp2m::M_MAX;
        std::vector<float> y_seg(static_cast<size_t>(tiles) * nseg * mmax * E, 0.0f);
        std::vector<float> y_flat(static_cast<size_t>(K) * E, 0.0f);
        for (int c = 0; c < E; ++c) {
            y_seg[(static_cast<size_t>(0 * nseg + 0) * mmax + 0u) * E + c] = 1.5f;
            y_seg[(static_cast<size_t>(0 * nseg + 1) * mmax + 0u) * E + c] = 2.5f;
            y_flat[0u * E + c] = 4.0f;
        }
        // Slot 0 valid (tl=0, r=0, e=3); slots 1..5 hostile (tl==tiles, r==mmax, e=-1, e==128, loc=-1); slots 6..7 inactive
        std::array<int32_t, K> sloc = {(0 << 4) | 0, (tiles << 4) | 0, (0 << 4) | mmax,
                                       (0 << 4) | 0, (0 << 4) | 0, -1, -1, -1};
        std::array<int32_t, K> ids = {3, 4, 5, -1, tp2m::NE_EXPERTS, 6, 7, 8};
        std::array<float, K> wts = {0.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> out_seg(E, 0.0f), out_flat(E, 0.0f);

        tp2m::CombineSpec cs{};
        cs.y_src = y_seg.data(); cs.y_src_cap = y_seg.size();
        cs.sloc = sloc.data(); cs.sloc_cap = sloc.size();
        cs.ids = ids.data(); cs.ids_cap = ids.size();
        cs.wts = wts.data(); cs.wts_cap = wts.size();
        cs.escale = escale.data(); cs.escale_cap = escale.size();
        cs.y_out = out_seg.data(); cs.y_out_cap = out_seg.size();
        cs.ntok = ntok; cs.E = E; cs.tiles = tiles; cs.nseg = nseg; cs.mmax = mmax; cs.segmented = true;
        tp2m::eval_combine_host(tp2m::CombinePlan::make(cs));

        // Flat hostile check: valid slot 0 + OOB ids (-1, NE_EXPERTS) on active sloc slots 3, 4
        std::array<int32_t, K> sloc_flat = {0, -1, -1, 0, 0, -1, -1, -1};
        tp2m::CombineSpec csf = cs;
        csf.y_src = y_flat.data(); csf.y_src_cap = y_flat.size();
        csf.sloc = sloc_flat.data(); csf.sloc_cap = sloc_flat.size();
        csf.y_out = out_flat.data(); csf.y_out_cap = out_flat.size();
        csf.tiles = 0; csf.nseg = 0; csf.mmax = 0; csf.segmented = false;
        tp2m::eval_combine_host(tp2m::CombinePlan::make(csf));

        // Also verify escale == nullptr STILL unconditionally skips OOB expert ids (-1, NE_EXPERTS), matching TP2PrefillCombineK
        std::vector<float> out_seg_noes(E, 0.0f), out_flat_noes(E, 0.0f);
        auto cs_noes = cs;
        cs_noes.escale = nullptr; cs_noes.escale_cap = 0;
        cs_noes.y_out = out_seg_noes.data(); cs_noes.y_out_cap = out_seg_noes.size();
        tp2m::eval_combine_host(tp2m::CombinePlan::make(cs_noes));

        auto csf_noes = csf;
        csf_noes.escale = nullptr; csf_noes.escale_cap = 0;
        csf_noes.y_out = out_flat_noes.data(); csf_noes.y_out_cap = out_flat_noes.size();
        tp2m::eval_combine_host(tp2m::CombinePlan::make(csf_noes));

        const float exp_v = tp2m::mul_f32(tp2m::mul_f32(4.0f, escale[3]), 0.5f);
        const float exp_v_noes = tp2m::mul_f32(4.0f, 0.5f);
        bool hostile_ok = true;
        for (int c = 0; c < E; ++c) {
            if (std::bit_cast<uint32_t>(out_seg[c]) != std::bit_cast<uint32_t>(exp_v) ||
                std::bit_cast<uint32_t>(out_flat[c]) != std::bit_cast<uint32_t>(exp_v) ||
                std::bit_cast<uint32_t>(out_seg_noes[c]) != std::bit_cast<uint32_t>(exp_v_noes) ||
                std::bit_cast<uint32_t>(out_flat_noes[c]) != std::bit_cast<uint32_t>(exp_v_noes)) {
                hostile_ok = false;
            }
        }
        check(hostile_ok, "Win #54 Combine safely skips hostile sloc (tl>=tiles, r>=mmax) and OOB expert ids (with & without escale)");
    }
}

int main() {
    test_conv_tail_exactness();
    test_tp2_moe_and_batch_invariance();
    test_argmax_merge_and_parser();
    test_bridge_concurrency_and_abort();
    test_negative_plans();
    test_route_filter_exactness();
    test_add_conv_tail_exactness();
    test_prefill_pipeline_and_decode_parity();
    test_slice_tensor_bounds();
    test_win46_negative_plans_and_prefill_bridge();
    test_win47_full_attn_and_bstart();
    test_win48_tp4();
    test_win49();
    test_win53c_tp_sync();
    test_win54_nff_split_combine_and_all_experts();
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
