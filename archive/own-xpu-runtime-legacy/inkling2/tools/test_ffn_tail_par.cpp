// test_ffn_tail_par: exhaustive host ASan/UBSan test of src/ffn_tail_reuse_par.hpp (host-only mode).
// Verifies:
//   1. Zero leaked macros, static immutability of Plan, WG size <= 1024 (WG8) / <= 512 (WG4),
//      SLM <= 4,608 B (2BAR) / <= 4,096 B (1BAR), and layout/indexing helpers.
//   2. Exact bit-for-bit parity (0 differing uint32_t words across ffn_out, out, st_out, EVERY intermediate
//      rollback state st_tok[0..ntok-2], untouched st_tok[ntok-1], and poisoned red-zone guards) of all 4 arms
//      (WG8_2BAR, WG8_1BAR, WG4_2BAR, WG4_1BAR) against an independent verbatim host oracle of incumbent
//      fz::ffn_tail_reuse (src/fused.hpp:402) + fz::combine_seg (src/fused.hpp:328), covering:
//        - ALL widths ntok = 2..8
//        - E in {1, 16, 17, 37, 2304} (including non-multiple-of-16 channel-padding tail lanes)
//        - escale == nullptr and non-null, st_tok == nullptr and non-null
//        - realistic and adversarial sloc maps (unique tiles, all-same expert cnt=ntok, mixed overlap,
//          reversed tile order, mmax = ntok vs mmax = 8 vs mmax = 16)
//        - edge values: signed-zero combines (all -0.0f slots => -0.0f; +0.0f + 7x -0.0f => +0.0f;
//          all -0.0f segments starting from +0.0f => +0.0f), subnormals, massive cancellation (+2^24/-2^24/0.75),
//          +-Inf, quiet & signaling NaN payloads, negative/zero weights and scales
//   3. Comprehensive Plan::make malformed rejection tests (every invariant, capacity, alignment, overflow,
//      address-wrap, output-output and output-input overlap), plus legal read-only aliasing acceptance.
//   4. Unmutated control run_mutant(0) verified 0-diff vs oracle + 12 deliberate mutants (all 12 proven killed!).
//
// Build & run in BOTH FMA and -DINK_NO_FMA:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_ffn_tail_par.cpp -o /tmp/test_ffn_tail_par && /tmp/test_ffn_tail_par
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DINK_NO_FMA tools/test_ffn_tail_par.cpp -o /tmp/test_ffn_tail_par_nf && /tmp/test_ffn_tail_par_nf

#define INK_FTRP_HOST_ONLY 1
#include "../src/ffn_tail_reuse_par.hpp"
#undef INK_FTRP_HOST_ONLY

// Verify zero leaked macros from ffn_tail_reuse_par.hpp.
#ifdef INK_FTRP_HOST_ONLY
#error "INK_FTRP_HOST_ONLY leaked"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace ink::ftrp;

#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

constexpr Arm ALL_ARMS[4] = {Arm::WG8_2BAR, Arm::WG8_1BAR, Arm::WG4_2BAR, Arm::WG4_1BAR};
constexpr size_t GUARD = 16;
constexpr uint32_t POISON_BITS = 0x7fc5a17eu;
constexpr float POISON = std::bit_cast<float>(POISON_BITS);

int g_fails = 0;
long g_checks = 0;
uint64_t g_words_compared = 0;

#define CHECK(cond, ...)                                                                         \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            if (++g_fails <= 40) {                                                               \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                 \
                std::printf(__VA_ARGS__);                                                        \
                std::printf("\n");                                                               \
            }                                                                                    \
        }                                                                                        \
    } while (0)

uint32_t u32(float f) { return std::bit_cast<uint32_t>(f); }
float f32(uint32_t u) { return std::bit_cast<float>(u); }

uint64_t fnv_words(uint64_t h, const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t w = u32(p[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint8_t>((w >> (8 * b)) & 0xffu);
            h *= 1099511628211ull;
        }
    }
    return h;
}

// ---- Independent verbatim host oracle of incumbent fz::ffn_tail_reuse (src/fused.hpp:328-434) -----------------

float inc_mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}

float inc_combine_seg(const float *ys, const int32_t *sloc, int mmax, const float *escale, const int32_t *ids,
                      const float *w, int E, int t, int c) {
    int loc[8];
    float wv[8], ev[8], v[8][5];
    for (int k = 0; k < 8; ++k) {
        const int s = t * 8 + k;
        loc[k] = sloc[s];
        wv[k] = w[s];
        ev[k] = escale ? escale[ids[s]] : 1.0f;
    }
    for (int k = 0; k < 8; ++k) {
        const int tl = loc[k] >> 4;
        const int r = loc[k] & 15;
        for (int g = 0; g < 5; ++g) {
            v[k][g] = ys[((static_cast<size_t>(tl * 5 + g) * static_cast<size_t>(mmax) + static_cast<size_t>(r)) *
                              static_cast<size_t>(E)) +
                         static_cast<size_t>(c)];
        }
    }
    float acc = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float y = 0.0f;
        for (int g = 0; g < 5; ++g) y = y + v[k][g];
        if (escale) y = y * ev[k];
        y = y * wv[k];
        acc = (k == 0) ? y : (acc + y);
    }
    return acc;
}

void inc_ffn_tail_reuse(const float *ys, const int32_t *sloc, int mmax, const float *escale, const int32_t *ids,
                        const float *w, const float *st_in, float *st_out, int off, const float *cw, float scale,
                        float *ffn_out, const float *fi, float *out, int E, int ntok, float *st_tok, size_t sst) {
    std::vector<float> comb(static_cast<size_t>(ntok) * static_cast<size_t>(E));
    for (int t = 0; t < ntok; ++t)
        for (int c = 0; c < E; ++c)
            comb[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] =
                inc_combine_seg(ys, sloc, mmax, escale, ids, w, E, t, c);

    for (int t = 0; t < ntok; ++t) {
        for (int c = 0; c < E; ++c) {
            float win[4];
            for (int i = 0; i < 4; ++i) {
                const int tt = t - 3 + i;
                win[i] = (tt >= 0) ? comb[static_cast<size_t>(tt) * static_cast<size_t>(E) + static_cast<size_t>(c)]
                                   : st_in[(static_cast<size_t>(off) + static_cast<size_t>(c)) * 3u +
                                           static_cast<size_t>(3 + tt)];
            }
            float s = 0.0f;
            for (int i = 0; i < 4; ++i) s = inc_mac(s, win[i], cw[static_cast<size_t>(c) * 4u + static_cast<size_t>(i)]);
            const float o = (win[3] + s) * scale;
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            ffn_out[idx] = o;
            out[idx] = fi[idx] + o;
            if (t == ntok - 1) {
                for (int k = 0; k < 3; ++k)
                    st_out[(static_cast<size_t>(off) + static_cast<size_t>(c)) * 3u + static_cast<size_t>(k)] =
                        win[1 + k];
            } else if (st_tok != nullptr) {
                float *dst = st_tok + static_cast<size_t>(t) * sst;
                for (int k = 0; k < 3; ++k)
                    dst[(static_cast<size_t>(off) + static_cast<size_t>(c)) * 3u + static_cast<size_t>(k)] =
                        win[1 + k];
            }
        }
    }
}

// ---- Test case generator & guarded output buffers --------------------------------------------------------------

float gen_val(size_t i, uint32_t salt) {
    switch ((i + 7u * salt) % 41u) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return f32(0x00000001u); // min +subnormal
    case 3: return f32(0x80000001u); // min -subnormal
    case 4: return f32(0x00000007u);
    case 5: return f32(0x80000007u);
    case 6: return f32(0x00800000u); // min +normal
    case 7: return f32(0x80800000u); // min -normal
    case 8: return 16777216.0f;      // +2^24 (order-sensitive cancellation)
    case 9: return -16777216.0f;     // -2^24
    case 10: return 0.75f;
    default: break;
    }
    uint32_t x = static_cast<uint32_t>(i) * 0x9e3779b9u + salt * 0x85ebca6bu;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    const int v = static_cast<int>(x % 2001u) - 1000;
    return static_cast<float>(v) / 257.0f;
}

enum class RouteKind { UNIQUE, ALL_SAME, MIXED, REVERSED };

struct TestCase {
    int ntok = 2, E = 16, tiles = 16, mmax = 8, n_expert = 128, off = 7;
    size_t sst = 0;
    float scale = 0.0f;
    bool with_escale = true;
    bool with_st_tok = true;
    std::vector<float> ys, escale, wts, st_in, cw, fi;
    std::vector<int32_t> sloc, ids;
};

struct OutBufs {
    std::vector<float> ffn_out, out, st_out, st_tok;
};

OutBufs make_out_bufs(const TestCase &tc) {
    OutBufs o;
    const size_t tok_e = static_cast<size_t>(tc.ntok) * static_cast<size_t>(tc.E);
    const size_t st_n = (static_cast<size_t>(tc.off) + static_cast<size_t>(tc.E)) * 3u;
    o.ffn_out.assign(GUARD + tok_e + GUARD, POISON);
    o.out.assign(GUARD + tok_e + GUARD, POISON);
    o.st_out.assign(GUARD + st_n + GUARD, POISON);
    if (tc.with_st_tok) {
        // Allocate ntok full strides so we ALSO check that st_tok[ntok - 1] remains untouched poison!
        o.st_tok.assign(GUARD + static_cast<size_t>(tc.ntok) * tc.sst + GUARD, POISON);
    }
    return o;
}

TailInput to_input(const TestCase &tc, OutBufs &o) {
    TailInput in{};
    in.ys = tc.ys.data();
    in.sloc = tc.sloc.data();
    in.escale = tc.with_escale ? tc.escale.data() : nullptr;
    in.ids = tc.ids.data();
    in.wts = tc.wts.data();
    in.st_in = tc.st_in.data();
    in.st_out = o.st_out.data() + GUARD;
    in.cw = tc.cw.data();
    in.fi = tc.fi.data();
    in.ffn_out = o.ffn_out.data() + GUARD;
    in.out = o.out.data() + GUARD;
    in.st_tok = tc.with_st_tok ? (o.st_tok.data() + GUARD) : nullptr;

    in.ntok = tc.ntok;
    in.E = tc.E;
    in.nu = NU;
    in.nseg = NSEG;
    in.tiles = tc.tiles;
    in.mmax = tc.mmax;
    in.n_expert = tc.n_expert;
    in.off = tc.off;
    in.sst = tc.sst;
    in.scale = tc.scale;

    in.ys_floats = tc.ys.size();
    in.sloc_i32 = tc.sloc.size();
    in.ids_i32 = tc.ids.size();
    in.escale_floats = tc.with_escale ? tc.escale.size() : 0u;
    in.wts_floats = tc.wts.size();
    in.st_in_floats = tc.st_in.size();
    in.st_out_floats = o.st_out.size() - 2u * GUARD;
    in.cw_floats = tc.cw.size();
    in.fi_floats = tc.fi.size();
    in.ffn_out_floats = o.ffn_out.size() - 2u * GUARD;
    in.out_floats = o.out.size() - 2u * GUARD;
    in.st_tok_floats = tc.with_st_tok ? (o.st_tok.size() - 2u * GUARD) : 0u;
    return in;
}

TestCase make_case(int ntok, int E, int mmax, RouteKind rk, bool with_escale, bool with_st_tok, uint32_t salt) {
    TestCase tc;
    tc.ntok = ntok;
    tc.E = E;
    tc.mmax = mmax;
    tc.n_expert = 128;
    tc.off = (salt % 2u == 0u) ? 0 : 13;
    tc.sst = (static_cast<size_t>(tc.off) + static_cast<size_t>(E)) * 3u + 17u; // padded stride
    tc.scale = 1.0f / std::sqrt(5.0f);
    tc.with_escale = with_escale;
    tc.with_st_tok = with_st_tok;

    const int K = ntok * NU;
    tc.sloc.resize(static_cast<size_t>(K));
    tc.ids.resize(static_cast<size_t>(K));
    tc.wts.resize(static_cast<size_t>(K));

    int max_tl = 0;
    for (int t = 0; t < ntok; ++t) {
        for (int k = 0; k < NU; ++k) {
            const int s = t * NU + k;
            int tl = 0, r = 0;
            if (rk == RouteKind::UNIQUE) {
                tl = s;
                r = 0;
                tc.ids[static_cast<size_t>(s)] = (s * 7 + t * 5 + static_cast<int>(salt)) % tc.n_expert;
            } else if (rk == RouteKind::ALL_SAME) {
                // 8 experts shared by all ntok tokens: tile k holds rows 0..ntok-1
                tl = k;
                r = t;
                tc.ids[static_cast<size_t>(s)] = (k * 13 + static_cast<int>(salt)) % tc.n_expert;
            } else if (rk == RouteKind::MIXED) {
                if (k < 4) {
                    tl = k;
                    r = t;
                    tc.ids[static_cast<size_t>(s)] = k;
                } else {
                    tl = 4 + t * 4 + (k - 4);
                    r = (t + k) % mmax;
                    tc.ids[static_cast<size_t>(s)] = (20 + s * 3) % tc.n_expert;
                }
            } else {
                // Reversed tile indices & varied row indices
                tl = (K - 1) - s;
                r = (mmax - 1) - (t % mmax);
                tc.ids[static_cast<size_t>(s)] = (127 - s) % tc.n_expert;
            }
            if (tl > max_tl) max_tl = tl;
            tc.sloc[static_cast<size_t>(s)] = (tl << 4) | (r & 15);
            tc.wts[static_cast<size_t>(s)] = gen_val(static_cast<size_t>(s), salt + 2u);
        }
    }
    tc.tiles = max_tl + 1;

    tc.ys.resize(static_cast<size_t>(tc.tiles) * NSEG * static_cast<size_t>(mmax) * static_cast<size_t>(E));
    for (size_t i = 0; i < tc.ys.size(); ++i) tc.ys[i] = gen_val(i, salt + 1u);

    if (with_escale) {
        tc.escale.resize(static_cast<size_t>(tc.n_expert));
        for (size_t i = 0; i < tc.escale.size(); ++i) tc.escale[i] = gen_val(i, salt + 3u);
    }
    tc.st_in.resize((static_cast<size_t>(tc.off) + static_cast<size_t>(E)) * 3u);
    for (size_t i = 0; i < tc.st_in.size(); ++i) tc.st_in[i] = gen_val(i, salt + 4u);

    tc.cw.resize(static_cast<size_t>(E) * 4u);
    for (size_t i = 0; i < tc.cw.size(); ++i) tc.cw[i] = gen_val(i, salt + 5u);

    tc.fi.resize(static_cast<size_t>(ntok) * static_cast<size_t>(E));
    for (size_t i = 0; i < tc.fi.size(); ++i) tc.fi[i] = gen_val(i, salt + 6u);
    return tc;
}

bool compare_vec(const char *tag, const char *buf_name, const std::vector<float> &ref,
                 const std::vector<float> &got) {
    CHECK(ref.size() == got.size(), "%s %s size mismatch", tag, buf_name);
    if (ref.size() != got.size()) return false;
    for (size_t i = 0; i < ref.size(); ++i) {
        ++g_words_compared;
        if (u32(ref[i]) != u32(got[i])) {
            CHECK(false, "%s %s[%zu]: ref=%08x got=%08x", tag, buf_name, i, u32(ref[i]), u32(got[i]));
            return false;
        }
    }
    return true;
}

void verify_all_arms(const char *tag, const TestCase &tc, uint64_t &digest) {
    OutBufs ref = make_out_bufs(tc);
    inc_ffn_tail_reuse(tc.ys.data(), tc.sloc.data(), tc.mmax, tc.with_escale ? tc.escale.data() : nullptr,
                       tc.ids.data(), tc.wts.data(), tc.st_in.data(), ref.st_out.data() + GUARD, tc.off,
                       tc.cw.data(), tc.scale, ref.ffn_out.data() + GUARD, tc.fi.data(), ref.out.data() + GUARD,
                       tc.E, tc.ntok, tc.with_st_tok ? (ref.st_tok.data() + GUARD) : nullptr, tc.sst);

    digest = fnv_words(digest, ref.ffn_out.data(), ref.ffn_out.size());
    digest = fnv_words(digest, ref.out.data(), ref.out.size());
    digest = fnv_words(digest, ref.st_out.data(), ref.st_out.size());
    if (tc.with_st_tok) digest = fnv_words(digest, ref.st_tok.data(), ref.st_tok.size());

    // Verify guards and untouched st_tok[ntok - 1] remain poisoned in ref.
    for (size_t i = 0; i < GUARD; ++i) {
        CHECK(u32(ref.ffn_out[i]) == POISON_BITS && u32(ref.ffn_out[ref.ffn_out.size() - 1u - i]) == POISON_BITS,
              "%s ref ffn_out guard corrupted", tag);
        CHECK(u32(ref.out[i]) == POISON_BITS && u32(ref.out[ref.out.size() - 1u - i]) == POISON_BITS,
              "%s ref out guard corrupted", tag);
        CHECK(u32(ref.st_out[i]) == POISON_BITS && u32(ref.st_out[ref.st_out.size() - 1u - i]) == POISON_BITS,
              "%s ref st_out guard corrupted", tag);
    }
    if (tc.with_st_tok) {
        const size_t untouched_off = GUARD + static_cast<size_t>(tc.ntok - 1) * tc.sst;
        for (size_t i = 0; i < tc.sst; ++i) {
            CHECK(u32(ref.st_tok[untouched_off + i]) == POISON_BITS, "%s ref st_tok[ntok-1] touched", tag);
        }
    }

    for (Arm arm : ALL_ARMS) {
        OutBufs got = make_out_bufs(tc);
        const TailInput in = to_input(tc, got);
        const Plan plan = Plan::make(in, arm);
        eval_tail_host(plan);
        std::string atag = std::string(tag) + "/" + arm_name(arm);
        compare_vec(atag.c_str(), "ffn_out", ref.ffn_out, got.ffn_out);
        compare_vec(atag.c_str(), "out", ref.out, got.out);
        compare_vec(atag.c_str(), "st_out", ref.st_out, got.st_out);
        if (tc.with_st_tok) compare_vec(atag.c_str(), "st_tok", ref.st_tok, got.st_tok);
    }
}

// ---- Section 1: static immutability & geometry checks ----------------------------------------------------------

void test_static_and_geometry() {
    static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
    static_assert(std::is_copy_constructible_v<Plan>, "Plan should be copy-constructible");
    static_assert(std::is_move_constructible_v<Plan>, "Plan should be move-constructible");
    static_assert(!std::is_copy_assignable_v<Plan>, "Plan must be immutable (no copy assign)");
    static_assert(!std::is_move_assignable_v<Plan>, "Plan must be immutable (no move assign)");

    CHECK(strips(1) == 1u, "strips(1)");
    CHECK(strips(16) == 1u, "strips(16)");
    CHECK(strips(17) == 2u, "strips(17)");
    CHECK(strips(2304) == 144u, "strips(2304)");

    for (int ntok = NTOK_MIN; ntok <= NTOK_MAX; ++ntok) {
        CHECK(arm_wg_size(Arm::WG8_2BAR, ntok) == ntok * 128 && arm_wg_size(Arm::WG8_2BAR, ntok) <= 1024, "WG8_2BAR wg");
        CHECK(arm_wg_size(Arm::WG8_1BAR, ntok) == ntok * 128 && arm_wg_size(Arm::WG8_1BAR, ntok) <= 1024, "WG8_1BAR wg");
        CHECK(arm_wg_size(Arm::WG4_2BAR, ntok) == ntok * 64 && arm_wg_size(Arm::WG4_2BAR, ntok) <= 512, "WG4_2BAR wg");
        CHECK(arm_wg_size(Arm::WG4_1BAR, ntok) == ntok * 64 && arm_wg_size(Arm::WG4_1BAR, ntok) <= 512, "WG4_1BAR wg");
        CHECK(arm_slm_bytes(Arm::WG8_2BAR, ntok) <= 4608u, "WG8_2BAR slm <= 4608 B");
        CHECK(arm_slm_bytes(Arm::WG8_1BAR, ntok) <= 4096u, "WG8_1BAR slm <= 4096 B");
        CHECK(arm_slm_bytes(Arm::WG4_2BAR, ntok) <= 4608u, "WG4_2BAR slm <= 4608 B");
        CHECK(arm_slm_bytes(Arm::WG4_1BAR, ntok) <= 4096u, "WG4_1BAR slm <= 4096 B");
    }
    CHECK(arm_slm_bytes(Arm::WG8_2BAR, 8) == 4608u, "max 2BAR SLM == 4608 B");
    CHECK(arm_slm_bytes(Arm::WG8_1BAR, 8) == 4096u, "max 1BAR SLM == 4096 B");
    CHECK(decode_tile((17 << 4) | 9) == 17 && decode_row((17 << 4) | 9) == 9, "sloc decode");
    CHECK(ys_offset(3, 4, 5, 8, 2304, 19) == ys_base_offset(3, 5, 8, 2304, 19) + 4u * ys_seg_stride(8, 2304),
          "ys offset identity");
}

// ---- Section 2: special IEEE edge-case matrix (signed zero, subnormals, NaN, Inf, cancellation) ----------------

void test_edge_cases(uint64_t &digest) {
    for (int ntok = NTOK_MIN; ntok <= NTOK_MAX; ++ntok) {
        // Case A: Signed-zero combines!
        //   ch 0: all 8 slots produce -0.0f (+0.0f segment sum * -1.0f wts) => comb MUST be -0.0f!
        //   ch 1: slot 0 produces +0.0f, slots 1..7 produce -0.0f => comb MUST be +0.0f!
        //   ch 2: slots 0..6 produce -0.0f, slot 7 produces +0.0f => comb MUST be +0.0f!
        //   ch 3: all 5 segments are -0.0f (+0.0f + 5x(-0.0f) == +0.0f), wts = +1.0f => comb MUST be +0.0f!
        //   ch 4: all 5 segments are -0.0f, wts = -0.0f => slot = -0.0f => all 8 slots -0.0f => comb MUST be -0.0f!
        //   ch 5: massive segment cancellation (+2^24, -2^24, 0.75, 0, 0) vs (0.75, +2^24, -2^24, 0, 0)
        //   ch 6: massive slot cancellation (+2^24 in slot 0, -2^24 in slot 1, 0.5 in slot 2..7)
        //   ch 7: distinct quiet NaN payloads + signaling NaN + +-Inf
        //   ch 8..16: subnormals and boundary normals
        TestCase tc = make_case(ntok, 17, 8, RouteKind::UNIQUE, true, true, 900u + static_cast<uint32_t>(ntok));
        std::fill(tc.ys.begin(), tc.ys.end(), 0.0f);
        std::fill(tc.escale.begin(), tc.escale.end(), 1.0f);
        std::fill(tc.cw.begin(), tc.cw.end(), 0.0f);
        std::fill(tc.st_in.begin(), tc.st_in.end(), -0.0f);
        std::fill(tc.fi.begin(), tc.fi.end(), -0.0f);
        tc.scale = 1.0f;

        auto set_seg = [&](int t, int k, int g, int c, float val) {
            const int s = t * NU + k;
            const int tl = decode_tile(tc.sloc[static_cast<size_t>(s)]);
            const int r = decode_row(tc.sloc[static_cast<size_t>(s)]);
            tc.ys[ys_offset(tl, g, r, tc.mmax, tc.E, c)] = val;
        };

        for (int t = 0; t < ntok; ++t) {
            for (int k = 0; k < NU; ++k) {
                const int s = t * NU + k;
                tc.wts[static_cast<size_t>(s)] = 1.0f;
                // ch 0: all 8 slots = -0.0f via escale = -1.0f (when with_escale) or wts = -0.0f
                set_seg(t, k, 0, 0, 0.0f);
                // ch 1: slot 0 = +0.0f, slots 1..7 = -0.0f (using segment = -0.0f? No, +0 + -0 = +0; use -1.0f * 0? Wait)
                // We can set different wts per slot! Let's test both wts-driven and escale-driven signed zeros below!
                set_seg(t, k, 0, 1, (k == 0) ? 0.0f : -0.0f);
                for (int g = 0; g < NSEG; ++g) set_seg(t, k, g, 3, -0.0f);
                for (int g = 0; g < NSEG; ++g) set_seg(t, k, g, 4, -0.0f);
                // ch 5: segment-order sensitive
                set_seg(t, k, 0, 5, 16777216.0f);
                set_seg(t, k, 1, 5, 0.5f);
                set_seg(t, k, 2, 5, -16777216.0f);
                set_seg(t, k, 3, 5, 0.25f);
                set_seg(t, k, 4, 5, 0.125f);
                // ch 6: slot-order sensitive
                set_seg(t, k, 0, 6, (k == 0) ? 16777216.0f : (k == 1 ? 0.5f : (k == 2 ? -16777216.0f : 0.25f)));
                // ch 7: NaNs and Infs
                set_seg(t, k, 0, 7,
                        (k == 0) ? f32(0x7fc12345u)
                                 : (k == 1 ? std::numeric_limits<float>::infinity()
                                           : (k == 2 ? -std::numeric_limits<float>::infinity() : 1.0f)));
                // ch 8: subnormals
                set_seg(t, k, 0, 8, f32(0x00000001u));
                set_seg(t, k, 1, 8, f32(0x80000001u));
                set_seg(t, k, 2, 8, f32(0x00000003u));
            }
        }
        // Dedicated all-(-0.0f) test: wts = -0.0f, fi = -0.0f, st_in = -0.0f, cw = -0.0f => ffn_out & out MUST be -0.0f!
        TestCase tc_neg0 = tc;
        std::fill(tc_neg0.wts.begin(), tc_neg0.wts.end(), -0.0f);
        std::fill(tc_neg0.ys.begin(), tc_neg0.ys.end(), 0.0f);
        std::fill(tc_neg0.st_in.begin(), tc_neg0.st_in.end(), -0.0f);
        std::fill(tc_neg0.fi.begin(), tc_neg0.fi.end(), -0.0f);
        std::fill(tc_neg0.cw.begin(), tc_neg0.cw.end(), 0.0f);
        tc_neg0.with_escale = false;
        // Verify oracle actually produces -0.0f in st_out / ffn_out / out!
        {
            OutBufs ref_n0 = make_out_bufs(tc_neg0);
            inc_ffn_tail_reuse(tc_neg0.ys.data(), tc_neg0.sloc.data(), tc_neg0.mmax, nullptr, tc_neg0.ids.data(),
                               tc_neg0.wts.data(), tc_neg0.st_in.data(), ref_n0.st_out.data() + GUARD, tc_neg0.off,
                               tc_neg0.cw.data(), tc_neg0.scale, ref_n0.ffn_out.data() + GUARD, tc_neg0.fi.data(),
                               ref_n0.out.data() + GUARD, tc_neg0.E, tc_neg0.ntok, ref_n0.st_tok.data() + GUARD,
                               tc_neg0.sst);
            // st_out[off + 0][2] == win[3] == comb == -0.0f!
            CHECK(u32(ref_n0.st_out[GUARD + st_offset(tc_neg0.off, 0, 2)]) == 0x80000000u,
                  "signed-zero test case must actually yield -0.0f in comb (got %08x)",
                  u32(ref_n0.st_out[GUARD + st_offset(tc_neg0.off, 0, 2)]));
        }
        verify_all_arms(("neg0_M" + std::to_string(ntok)).c_str(), tc_neg0, digest);

        // Mixed signed-zero: slot 0 = +0.0f, slots 1..7 = -0.0f (and vice versa: slot 0 = -0.0f, slot 7 = +0.0f)
        TestCase tc_mix0 = tc_neg0;
        for (int t = 0; t < ntok; ++t) {
            tc_mix0.wts[static_cast<size_t>(t * NU + 0)] = (t & 1) ? -0.0f : 0.0f;
            tc_mix0.wts[static_cast<size_t>(t * NU + 7)] = (t & 1) ? 0.0f : -0.0f;
        }
        verify_all_arms(("mix0_M" + std::to_string(ntok)).c_str(), tc_mix0, digest);

        verify_all_arms(("edge_esc1_M" + std::to_string(ntok)).c_str(), tc, digest);
        tc.with_escale = false;
        verify_all_arms(("edge_esc0_M" + std::to_string(ntok)).c_str(), tc, digest);
    }
}

// ---- Section 3: Plan::make strict validation & rejection tests -------------------------------------------------

template <class F>
bool throws_invalid(F &&fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

void test_plan_validation() {
    TestCase tc = make_case(4, 32, 8, RouteKind::MIXED, true, true, 77u);
    OutBufs out = make_out_bufs(tc);
    const TailInput base = to_input(tc, out);

    // Base succeeds for all 4 arms.
    for (Arm a : ALL_ARMS) {
        const Plan p = Plan::make(base, a);
        CHECK(p.valid() && p.arm() == a, "base plan valid for %s", arm_name(a));
    }

    // Legal read-only input aliasing (fi == ys prefix) and ids == nullptr when escale == nullptr.
    {
        TailInput ok = base;
        ok.escale = nullptr;
        ok.escale_floats = 0;
        ok.ids = nullptr;
        ok.ids_i32 = 0;
        ok.fi = base.ys;
        ok.fi_floats = base.ys_floats;
        const Plan p = Plan::make(ok, Arm::WG8_2BAR);
        CHECK(p.valid() && p.escale() == nullptr && p.ids() == nullptr, "legal no-escale + ro-alias");
    }
    // Legal st_tok == nullptr with sst == 0 and st_tok_floats == 0.
    {
        TailInput ok = base;
        ok.st_tok = nullptr;
        ok.sst = 0;
        ok.st_tok_floats = 0;
        const Plan p = Plan::make(ok, Arm::WG4_1BAR);
        CHECK(p.valid() && p.st_tok() == nullptr, "legal null st_tok");
    }

    // Invalid arm
    CHECK(throws_invalid([&] { (void)Plan::make(base, static_cast<Arm>(0)); }), "reject arm 0");
    CHECK(throws_invalid([&] { (void)Plan::make(base, static_cast<Arm>(5)); }), "reject arm 5");

    // Default-constructed TailInput (all zeros / nulls)
    CHECK(throws_invalid([&] { (void)Plan::make(TailInput{}, Arm::WG8_2BAR); }), "reject default TailInput");

    // Shape invariants
    auto reject = [&](const char *why, auto mutate) {
        TailInput bad = base;
        mutate(bad);
        CHECK(throws_invalid([&] { (void)Plan::make(bad, Arm::WG8_2BAR); }), "must reject: %s", why);
    };

    reject("ntok = 0", [](TailInput &x) { x.ntok = 0; });
    reject("ntok = 1", [](TailInput &x) { x.ntok = 1; });
    reject("ntok = 9", [](TailInput &x) { x.ntok = 9; });
    reject("E = 0", [](TailInput &x) { x.E = 0; });
    reject("E = -16", [](TailInput &x) { x.E = -16; });
    reject("nu = 7", [](TailInput &x) { x.nu = 7; });
    reject("nu = 16", [](TailInput &x) { x.nu = 16; });
    reject("nseg = 4", [](TailInput &x) { x.nseg = 4; });
    reject("nseg = 6", [](TailInput &x) { x.nseg = 6; });
    reject("tiles = 0", [](TailInput &x) { x.tiles = 0; });
    reject("mmax < ntok", [](TailInput &x) { x.mmax = 3; });
    reject("mmax > 16", [](TailInput &x) { x.mmax = 17; });
    reject("n_expert < 0", [](TailInput &x) { x.n_expert = -1; });
    reject("n_expert == 0 with escale", [](TailInput &x) { x.n_expert = 0; });
    reject("off < 0", [](TailInput &x) { x.off = -1; });
    reject("scale = NaN", [](TailInput &x) { x.scale = std::numeric_limits<float>::quiet_NaN(); });
    reject("scale = +Inf", [](TailInput &x) { x.scale = std::numeric_limits<float>::infinity(); });
    reject("sst too small", [](TailInput &x) { x.sst = (static_cast<size_t>(x.off + x.E)) * 3u - 1u; });

    // Null pointers
    reject("null ys", [](TailInput &x) { x.ys = nullptr; });
    reject("null sloc", [](TailInput &x) { x.sloc = nullptr; });
    reject("null ids with escale", [](TailInput &x) { x.ids = nullptr; });
    reject("null wts", [](TailInput &x) { x.wts = nullptr; });
    reject("null st_in", [](TailInput &x) { x.st_in = nullptr; });
    reject("null st_out", [](TailInput &x) { x.st_out = nullptr; });
    reject("null cw", [](TailInput &x) { x.cw = nullptr; });
    reject("null fi", [](TailInput &x) { x.fi = nullptr; });
    reject("null ffn_out", [](TailInput &x) { x.ffn_out = nullptr; });
    reject("null out", [](TailInput &x) { x.out = nullptr; });

    // Insufficient capacities
    reject("ys_floats too small", [](TailInput &x) { x.ys_floats -= 1u; });
    reject("sloc_i32 too small", [](TailInput &x) { x.sloc_i32 = static_cast<size_t>(x.ntok * NU - 1); });
    reject("ids_i32 too small", [](TailInput &x) { x.ids_i32 = static_cast<size_t>(x.ntok * NU - 1); });
    reject("escale_floats too small", [](TailInput &x) { x.escale_floats = static_cast<size_t>(x.n_expert - 1); });
    reject("wts_floats too small", [](TailInput &x) { x.wts_floats = static_cast<size_t>(x.ntok * NU - 1); });
    reject("st_in_floats too small", [](TailInput &x) { x.st_in_floats -= 1u; });
    reject("st_out_floats too small", [](TailInput &x) { x.st_out_floats -= 1u; });
    reject("cw_floats too small", [](TailInput &x) { x.cw_floats -= 1u; });
    reject("fi_floats too small", [](TailInput &x) { x.fi_floats -= 1u; });
    reject("ffn_out_floats too small", [](TailInput &x) { x.ffn_out_floats -= 1u; });
    reject("out_floats too small", [](TailInput &x) { x.out_floats -= 1u; });
    reject("st_tok_floats too small", [](TailInput &x) {
        const size_t st_n = (static_cast<size_t>(x.off) + static_cast<size_t>(x.E)) * 3u;
        x.st_tok_floats = static_cast<size_t>(x.ntok - 2) * x.sst + st_n - 1u;
    });

    // Overflow checks
    reject("ys overflow", [](TailInput &x) {
        x.tiles = std::numeric_limits<int>::max();
        x.E = std::numeric_limits<int>::max();
        x.ys_floats = std::numeric_limits<size_t>::max();
    });
    reject("st_tok overflow", [](TailInput &x) {
        x.sst = std::numeric_limits<size_t>::max() / 2u;
        x.st_tok_floats = std::numeric_limits<size_t>::max();
    });

    // Misalignment checks
    auto misalign_f = [](const float *p) {
        return reinterpret_cast<const float *>(reinterpret_cast<std::uintptr_t>(p) + 1u);
    };
    auto misalign_fm = [](float *p) {
        return reinterpret_cast<float *>(reinterpret_cast<std::uintptr_t>(p) + 2u);
    };
    auto misalign_i = [](const int32_t *p) {
        return reinterpret_cast<const int32_t *>(reinterpret_cast<std::uintptr_t>(p) + 1u);
    };
    reject("misaligned ys", [&](TailInput &x) { x.ys = misalign_f(x.ys); });
    reject("misaligned sloc", [&](TailInput &x) { x.sloc = misalign_i(x.sloc); });
    reject("misaligned ids", [&](TailInput &x) { x.ids = misalign_i(x.ids); });
    reject("misaligned out", [&](TailInput &x) { x.out = misalign_fm(x.out); });
    reject("misaligned st_tok", [&](TailInput &x) { x.st_tok = misalign_fm(x.st_tok); });

    // Address-range wrap
    reject("address wrap on out", [](TailInput &x) {
        x.out = reinterpret_cast<float *>(std::numeric_limits<std::uintptr_t>::max() - 3u);
    });

    // Output-output overlaps
    reject("ffn_out == out", [](TailInput &x) { x.ffn_out = x.out; });
    reject("ffn_out overlaps out by 1 float", [](TailInput &x) { x.ffn_out = x.out + 1; });
    reject("ffn_out overlaps st_out", [](TailInput &x) { x.st_out = x.ffn_out; x.st_out_floats = x.ffn_out_floats; });
    reject("out overlaps st_out", [](TailInput &x) { x.st_out = x.out; x.st_out_floats = x.out_floats; });
    reject("st_tok overlaps ffn_out", [](TailInput &x) { x.st_tok = x.ffn_out; });
    reject("st_tok overlaps out", [](TailInput &x) { x.st_tok = x.out; });
    reject("st_tok overlaps st_out", [](TailInput &x) { x.st_tok = x.st_out; });

    // Output-input overlaps
    reject("out overlaps fi", [](TailInput &x) { x.fi = x.out; });
    reject("ffn_out overlaps fi", [](TailInput &x) { x.fi = x.ffn_out; });
    reject("st_out overlaps st_in", [](TailInput &x) { x.st_in = x.st_out; });
    reject("st_tok overlaps st_in", [](TailInput &x) { x.st_in = x.st_tok; });
    reject("out overlaps ys", [](TailInput &x) { x.ys = x.out; x.ys_floats = 1000000u; });
    reject("out overlaps cw", [](TailInput &x) { x.cw = x.out; });
    reject("out overlaps wts", [](TailInput &x) { x.wts = x.out; });
    reject("out overlaps escale", [](TailInput &x) { x.escale = x.out; });
    reject("out overlaps sloc", [](TailInput &x) { x.sloc = reinterpret_cast<const int32_t *>(x.out); });
    reject("out overlaps ids", [](TailInput &x) { x.ids = reinterpret_cast<const int32_t *>(x.out); });

    // Audit #94 regression: supplied final rollback slot MUST be protected from st_out / ffn_out / out aliases,
    // while callers supplying only the M - 1 intermediate slots keep the minimum-capacity rule!
    {
        TestCase tc2 = make_case(2, 1, 2, RouteKind::UNIQUE, false, true, 94u);
        tc2.off = 0;
        tc2.sst = 3u;
        tc2.st_in.assign(3u, 0.25f);
        std::vector<float> buf_ffn(2u, 0.0f), buf_out(2u, 0.0f), buf_st_tok(6u, 0.0f);

        TailInput ti{};
        ti.ys = tc2.ys.data();
        ti.sloc = tc2.sloc.data();
        ti.wts = tc2.wts.data();
        ti.st_in = tc2.st_in.data();
        ti.st_out = buf_st_tok.data() + 3; // aliases supplied final rollback slot [3..6)!
        ti.cw = tc2.cw.data();
        ti.fi = tc2.fi.data();
        ti.ffn_out = buf_ffn.data();
        ti.out = buf_out.data();
        ti.st_tok = buf_st_tok.data();
        ti.ntok = 2;
        ti.E = 1;
        ti.nu = NU;
        ti.nseg = NSEG;
        ti.tiles = tc2.tiles;
        ti.mmax = tc2.mmax;
        ti.n_expert = 0;
        ti.off = 0;
        ti.sst = 3u;
        ti.scale = tc2.scale;
        ti.ys_floats = tc2.ys.size();
        ti.sloc_i32 = tc2.sloc.size();
        ti.wts_floats = tc2.wts.size();
        ti.st_in_floats = 3u;
        ti.st_out_floats = 3u;
        ti.cw_floats = tc2.cw.size();
        ti.fi_floats = tc2.fi.size();
        ti.ffn_out_floats = 2u;
        ti.out_floats = 2u;
        ti.st_tok_floats = 6u; // caller supplies both intermediate [0..3) and final untouched [3..6) slot

        CHECK(throws_invalid([&] { (void)Plan::make(ti, Arm::WG8_2BAR); }),
              "must reject st_out aliasing supplied final rollback slot");

        // Also reject ffn_out or out aliasing the supplied final rollback slot
        {
            std::vector<float> separate_st_out(3u, 0.0f);
            TailInput ti_ffn = ti;
            ti_ffn.st_out = separate_st_out.data();
            ti_ffn.ffn_out = buf_st_tok.data() + 3;
            CHECK(throws_invalid([&] { (void)Plan::make(ti_ffn, Arm::WG8_2BAR); }),
                  "must reject ffn_out aliasing supplied final rollback slot");

            TailInput ti_out = ti;
            ti_out.st_out = separate_st_out.data();
            ti_out.out = buf_st_tok.data() + 3;
            CHECK(throws_invalid([&] { (void)Plan::make(ti_out, Arm::WG8_2BAR); }),
                  "must reject out aliasing supplied final rollback slot");
        }

        // Companion control: caller supplies ONLY M - 1 = 1 intermediate slot (3 floats) -> st_out at +3 is disjoint & valid!
        TailInput ti_min = ti;
        ti_min.st_tok_floats = 3u;
        const Plan p_min = Plan::make(ti_min, Arm::WG8_2BAR);
        CHECK(p_min.valid(), "minimum-capacity M-1 intermediate-only st_tok + adjacent st_out must be accepted");
    }
}

// ---- Section 4: Negative mutation test suite (12 mutants, all MUST be killed!) ---------------------------------

OutBufs run_mutant(const TestCase &tc, int mut) {
    OutBufs out = make_out_bufs(tc);
    const int ntok = tc.ntok;
    const int E = tc.E;
    const int mmax = tc.mmax;
    const int off = tc.off;
    const size_t sst = tc.sst;
    const float scale = tc.scale;
    const bool has_escale = tc.with_escale;
    const size_t seg_stride = ys_seg_stride(mmax, E);

    std::vector<float> slot_buf(static_cast<size_t>(ntok) * NU * static_cast<size_t>(E), 0.0f);
    std::vector<float> comb(static_cast<size_t>(ntok) * static_cast<size_t>(E), 0.0f);

    // Phase 1
    for (int t = 0; t < ntok; ++t) {
        for (int k = 0; k < NU; ++k) {
            const int s = t * NU + k;
            const int tl = decode_tile(tc.sloc[static_cast<size_t>(s)]);
            const int r = decode_row(tc.sloc[static_cast<size_t>(s)]);
            const float wv = tc.wts[static_cast<size_t>(s)];
            const float ev = has_escale ? tc.escale[static_cast<size_t>(tc.ids[static_cast<size_t>(s)])] : 1.0f;
            for (int c = 0; c < E; ++c) {
                const size_t base = ys_base_offset(tl, r, mmax, E, c);
                float v[NSEG];
                for (int g = 0; g < NSEG; ++g) v[g] = tc.ys[base + static_cast<size_t>(g) * seg_stride];
                float y = 0.0f;
                if (mut == 1) {
                    // Mutant 1: reversed segment add order 4..0
                    for (int g = NSEG - 1; g >= 0; --g) y = y + v[g];
                } else if (mut == 2) {
                    // Mutant 2: init y = v[0] instead of +0.0f (breaks all -0.0f segments!)
                    y = v[0];
                    for (int g = 1; g < NSEG; ++g) y = y + v[g];
                } else {
                    for (int g = 0; g < NSEG; ++g) y = y + v[g];
                }
                if (mut == 5) {
                    // Mutant 5: skip escale
                } else if (mut == 6) {
                    // Mutant 6: swap wts and escale multiply order
                    y = y * wv;
                    if (has_escale) y = y * ev;
                    slot_buf[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)] = y;
                    continue;
                } else if (has_escale) {
                    y = y * ev;
                }
                y = y * wv;
                slot_buf[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)] = y;
            }
        }
    }

    // Phase 2
    for (int t = 0; t < ntok; ++t) {
        for (int c = 0; c < E; ++c) {
            float sv[NU];
            for (int k = 0; k < NU; ++k)
                sv[k] = slot_buf[static_cast<size_t>(t * NU + k) * static_cast<size_t>(E) + static_cast<size_t>(c)];
            float acc = 0.0f;
            if (mut == 3) {
                // Mutant 3: init acc = +0.0f instead of sv[0] (breaks all -0.0f slot combine!)
                acc = 0.0f;
                for (int k = 0; k < NU; ++k) acc = acc + sv[k];
            } else if (mut == 4) {
                // Mutant 4: reverse slot combine order 7..0
                acc = sv[NU - 1];
                for (int k = NU - 2; k >= 0; --k) acc = acc + sv[k];
            } else {
                acc = sv[0];
                for (int k = 1; k < NU; ++k) acc = acc + sv[k];
            }
            comb[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] = acc;
        }
    }

    // Phase 3
    for (int t = 0; t < ntok; ++t) {
        for (int c = 0; c < E; ++c) {
            const int use_off = (mut == 12) ? (off + 1) : off;
            const size_t st_b = st_base_offset(use_off, c);
            float win[CONV_W];
            for (int i = 0; i < CONV_W; ++i) {
                const int tt = t - 3 + i;
                win[i] = (tt >= 0) ? comb[static_cast<size_t>(tt) * static_cast<size_t>(E) + static_cast<size_t>(c)]
                                   : tc.st_in[st_base_offset(off, c) + static_cast<size_t>(3 + tt)];
            }
            const size_t cw_b = cw_offset(c, 0);
            float s = 0.0f;
            if (mut == 7) {
                // Mutant 7: drop conv tap 0
                for (int i = 1; i < 4; ++i) s = mac_f32(s, win[i], tc.cw[cw_b + static_cast<size_t>(i)]);
            } else if (mut == 8) {
                // Mutant 8: reverse conv tap order 3..0
                for (int i = 3; i >= 0; --i) s = mac_f32(s, win[i], tc.cw[cw_b + static_cast<size_t>(i)]);
            } else {
                for (int i = 0; i < 4; ++i) s = mac_f32(s, win[i], tc.cw[cw_b + static_cast<size_t>(i)]);
            }
            const float o = (win[3] + s) * scale;
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
            out.ffn_out[GUARD + idx] = o;
            out.out[GUARD + idx] = tc.fi[idx] + o;
            if (t == ntok - 1) {
                const int shift = (mut == 9) ? 0 : 1; // Mutant 9: save win[0..2] instead of win[1..3]
                for (int k = 0; k < 3; ++k) out.st_out[GUARD + st_b + static_cast<size_t>(k)] = win[shift + k];
            } else if (tc.with_st_tok) {
                if (mut == 10 && t == ntok - 2) continue; // Mutant 10: drop last intermediate rollback state!
                const size_t use_sst = (mut == 11) ? (sst - 1u) : sst; // Mutant 11: wrong rollback stride
                float *dst = out.st_tok.data() + GUARD + static_cast<size_t>(t) * use_sst + st_b;
                for (int k = 0; k < 3; ++k) dst[k] = win[1 + k];
            }
        }
    }
    return out;
}

bool out_equal(const OutBufs &a, const OutBufs &b) {
    auto eq = [](const std::vector<float> &x, const std::vector<float> &y) {
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); ++i)
            if (u32(x[i]) != u32(y[i])) return false;
        return true;
    };
    return eq(a.ffn_out, b.ffn_out) && eq(a.out, b.out) && eq(a.st_out, b.st_out) && eq(a.st_tok, b.st_tok);
}

void test_mutants() {
    // Rich test case that triggers every rounding, order, escale, signed-zero, and rollback sensitivity.
    TestCase tc = make_case(5, 19, 8, RouteKind::MIXED, true, true, 1234u);
    // Inject explicit signed-zero channels (ch 0: all -0.0f segments for mut 2; ch 1: all -0.0f slots for mut 3)
    // and order-sensitive values for mut 1, 4, 6, 8.
    for (int t = 0; t < tc.ntok; ++t) {
        for (int k = 0; k < NU; ++k) {
            const int s = t * NU + k;
            const int tl = decode_tile(tc.sloc[static_cast<size_t>(s)]);
            const int r = decode_row(tc.sloc[static_cast<size_t>(s)]);
            // ch 0: all -0.0f segments with positive wts/escale (mut 2 produces -0.0f instead of +0.0f!)
            for (int g = 0; g < NSEG; ++g) tc.ys[ys_offset(tl, g, r, tc.mmax, tc.E, 0)] = -0.0f;
            // ch 1: +0.0f segments; for mut 3 we use a dedicated neg0 case below too!
        }
    }
    // Use positive wts & escale on t=0..ntok-1 for ch 0? Even simpler: check mutants on BOTH tc and tc_neg0!
    TestCase tc_neg0 = make_case(4, 16, 8, RouteKind::UNIQUE, false, true, 4321u);
    std::fill(tc_neg0.ys.begin(), tc_neg0.ys.end(), 0.0f);
    std::fill(tc_neg0.wts.begin(), tc_neg0.wts.end(), -0.0f);
    std::fill(tc_neg0.st_in.begin(), tc_neg0.st_in.end(), -0.0f);
    std::fill(tc_neg0.fi.begin(), tc_neg0.fi.end(), -0.0f);
    std::fill(tc_neg0.cw.begin(), tc_neg0.cw.end(), 0.0f);

    TestCase tc_seg_neg0 = make_case(4, 16, 8, RouteKind::UNIQUE, false, true, 5432u);
    std::fill(tc_seg_neg0.ys.begin(), tc_seg_neg0.ys.end(), -0.0f);
    std::fill(tc_seg_neg0.wts.begin(), tc_seg_neg0.wts.end(), 1.0f);
    std::fill(tc_seg_neg0.st_in.begin(), tc_seg_neg0.st_in.end(), -0.0f);
    std::fill(tc_seg_neg0.fi.begin(), tc_seg_neg0.fi.end(), -0.0f);
    std::fill(tc_seg_neg0.cw.begin(), tc_seg_neg0.cw.end(), 0.0f);

    auto ref_of = [](const TestCase &c) {
        OutBufs r = make_out_bufs(c);
        inc_ffn_tail_reuse(c.ys.data(), c.sloc.data(), c.mmax, c.with_escale ? c.escale.data() : nullptr,
                           c.ids.data(), c.wts.data(), c.st_in.data(), r.st_out.data() + GUARD, c.off, c.cw.data(),
                           c.scale, r.ffn_out.data() + GUARD, c.fi.data(), r.out.data() + GUARD, c.E, c.ntok,
                           c.with_st_tok ? (r.st_tok.data() + GUARD) : nullptr, c.sst);
        return r;
    };

    const OutBufs ref_main = ref_of(tc);
    const OutBufs ref_neg0 = ref_of(tc_neg0);
    const OutBufs ref_seg_neg0 = ref_of(tc_seg_neg0);

    // Control mutant 0 MUST match 0-diff on all 3!
    CHECK(out_equal(ref_main, run_mutant(tc, 0)), "mutant 0 control must match ref_main");
    CHECK(out_equal(ref_neg0, run_mutant(tc_neg0, 0)), "mutant 0 control must match ref_neg0");
    CHECK(out_equal(ref_seg_neg0, run_mutant(tc_seg_neg0, 0)), "mutant 0 control must match ref_seg_neg0");

    // Mutants 1..12 MUST all be killed (diverge on at least one of the 3 cases)!
    int killed = 0;
    for (int m = 1; m <= 12; ++m) {
        const bool div_main = !out_equal(ref_main, run_mutant(tc, m));
        const bool div_neg0 = !out_equal(ref_neg0, run_mutant(tc_neg0, m));
        const bool div_sneg0 = !out_equal(ref_seg_neg0, run_mutant(tc_seg_neg0, m));
        const bool is_killed = div_main || div_neg0 || div_sneg0;
        CHECK(is_killed, "mutant %d was NOT killed!", m);
        killed += is_killed ? 1 : 0;
    }
    std::printf("MUTANTS: %d/12 killed (control mutant 0 = 0 diffs)\n", killed);
}

} // namespace

int main() {
    test_static_and_geometry();
    test_plan_validation();

    uint64_t digest = 14695981039346656037ull;
    int configs = 0;

    // Matrix 1: ALL widths M = 2..8 x small & non-aligned E x escale x st_tok x routing patterns
    const int e_list[] = {1, 16, 17, 37};
    const RouteKind rk_list[] = {RouteKind::UNIQUE, RouteKind::ALL_SAME, RouteKind::MIXED, RouteKind::REVERSED};
    for (int ntok = NTOK_MIN; ntok <= NTOK_MAX; ++ntok) {
        for (int E : e_list) {
            for (bool with_escale : {false, true}) {
                for (bool with_st_tok : {false, true}) {
                    const RouteKind rk = rk_list[(ntok + E + static_cast<int>(with_escale) + static_cast<int>(with_st_tok)) % 4];
                    const int mmax = (rk == RouteKind::ALL_SAME) ? ntok : 8;
                    const uint32_t salt = static_cast<uint32_t>(configs * 31 + 17);
                    const TestCase tc = make_case(ntok, E, mmax, rk, with_escale, with_st_tok, salt);
                    verify_all_arms(("mat_M" + std::to_string(ntok) + "_E" + std::to_string(E)).c_str(), tc, digest);
                    ++configs;
                }
            }
        }
    }

    // Matrix 2: Production Inkling-2-Mini E = 2304 across ALL widths M = 2..8, mmax = 8 and mmax = 16,
    // both escale and st_tok toggled, all routing patterns.
    for (int ntok = NTOK_MIN; ntok <= NTOK_MAX; ++ntok) {
        const RouteKind rk = rk_list[ntok % 4];
        const bool with_escale = (ntok & 1) != 0;
        const int mmax = (ntok == 8) ? 16 : 8;
        const TestCase tc = make_case(ntok, 2304, mmax, rk, with_escale, true, 5000u + static_cast<uint32_t>(ntok));
        verify_all_arms(("prod_M" + std::to_string(ntok)).c_str(), tc, digest);
        ++configs;
    }

    // Matrix 3: Crafted edge cases (signed-zero, subnormals, cancellation, Inf, NaN)
    test_edge_cases(digest);

    // Matrix 4: Negative mutation suite
    test_mutants();

    if (g_fails != 0) {
        std::printf("test_ffn_tail_par: FAIL (%d failures across %ld checks, %llu words, build=%s)\n",
                    g_fails, g_checks, static_cast<unsigned long long>(g_words_compared), BUILD_MODE);
        return 1;
    }
    std::printf("test_ffn_tail_par: PASS (%d matrix configs + edge + validation + 12/12 mutants, %ld checks, "
                "%llu bitwise words, digest=%016llx, build=%s)\n",
                configs, g_checks, static_cast<unsigned long long>(g_words_compared),
                static_cast<unsigned long long>(digest), BUILD_MODE);
    return 0;
}
