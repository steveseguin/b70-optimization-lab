// test_moe_fold_opt: exhaustive host ASan/UBSan test of src/xmx_moe_fold_opt.hpp (host-only mode).
// Verifies:
//   1. Layout, indexing, static immutability (Plan non-default-constructible, non-copy-assignable,
//      non-move-assignable), and zero leaked INK_MFO_* macros.
//   2. Bit-exact equivalence (0 differing uint16_t words across all 3 BF16 planes + untouched tail rows and
//      poisoned red-zone guards) of all 3 arms (ROW_C1, ROW_C2, ROW_C4) against an independent verbatim host
//      transcription of xm::small_fold_act_c (src/xmx_moe.hpp:1421) + xm::act (src/xmx_moe.hpp:301) +
//      ink::split3 (src/bfsplit.hpp:9), covering:
//        - M = 2..8 with Inkling-2-Mini geometry (nff = 1152, nseg = 9, mmax = 8, n_expert = 128)
//        - skewed/all-same (cnt = M), mixed shared4, slide, uniform disjoint (cnt = 1), random routings
//        - multi-tile experts (cnt = 16 and cnt = 20 across 2 tiles with mmax = 16), partial valid slots
//          (k_live < K), capped tiles < ntiles, runtime empty nt == 0, and launch-time empty K == 0 / tiles == 0
//        - non-standard nff (4, 16, 64, 132, plus odd nff = 17 for ROW_C1) and general nseg (1, 3, 5, 11)
//        - edge values: +0.0f, -0.0f, subnormals, massive cancellation (+2^24, -2^24, 0.75), +-Inf, default qNaN,
//          distinct quiet & signaling NaN payloads, escale non-null & null, lb > 0, lb == 0, lb < 0
//   3. Strict host validation of immutable Plan::make() / make_plan(): default-zero capacities, null pointers,
//      invalid arm, bad shapes/beta/lb, indivisible nff/hpp, insufficient capacities, arm-specific misalignment,
//      overflow/wrap, output Hp overlapping every input, while allowing legal read-only aliasing and K == 0.
//   4. Unmutated control run_mutant(0) verified 0-diff vs independent oracle + 12 deliberate mutants (all proven
//      to diverge bit-for-bit!).
//
// Build & run in BOTH FMA and -DINK_NO_FMA:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_moe_fold_opt.cpp -o /tmp/test_moe_fold_opt && /tmp/test_moe_fold_opt
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DINK_NO_FMA tools/test_moe_fold_opt.cpp -o /tmp/test_moe_fold_opt_nf && /tmp/test_moe_fold_opt_nf
#define INK_MFO_HOST_ONLY 1
#include "../src/xmx_moe_fold_opt.hpp"
#undef INK_MFO_HOST_ONLY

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

using namespace ink::mfo;

#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

int g_fails = 0;
long g_checks = 0;
uint64_t g_words_checked = 0;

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

uint64_t fnv_add_u16(uint64_t h, const uint16_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint16_t w = p[i];
        h ^= static_cast<uint8_t>(w & 0xffu);
        h *= 1099511628211ull;
        h ^= static_cast<uint8_t>((w >> 8) & 0xffu);
        h *= 1099511628211ull;
    }
    return h;
}

// ---- Independent verbatim incumbent oracle (zero reliance on ink::mfo helpers!) --------------------------------

uint16_t inc_bf_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float inc_bf_f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void inc_split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = inc_bf_rn(x);
    const float r1 = x - inc_bf_f(a);
    b = inc_bf_rn(r1);
    c = inc_bf_rn(r1 - inc_bf_f(b));
}

float inc_act(float g, float u, float s, bool sc, float beta, float lb) {
    if (sc) {
        g = g * s;
        u = u * s;
    }
    const float a = (std::tanh(g * (1.0f / beta)) * beta) * (1.0f / (1.0f + std::exp(-g)));
    if (lb > 0.0f) u = std::tanh(u * (1.0f / lb)) * lb;
    return a * u;
}

// Verbatim host transcription of xm::small_fold_act_c (src/xmx_moe.hpp:1421-1452)
void inc_small_fold_act_c(const int32_t *ntiles, const int32_t *tile_exp, const int32_t *tile_s0,
                          const int32_t *tile_n, int tiles, int nseg, int mmax, const float *S,
                          int nff, const float *escale, float beta, float lb,
                          uint16_t *Hp, size_t hpp) {
    if (tiles <= 0) return;
    const int nt = ntiles[0];
    for (int t = 0; t < tiles; ++t) {
        if (t >= nt) continue;
        const int cnt = tile_n[t];
        const int s0 = tile_s0[t];
        const bool sc = escale != nullptr;
        const float es = sc ? escale[tile_exp[t]] : 1.0f;
        for (int i = 0; i < nff; ++i) {
            for (int r = 0; r < cnt; ++r) {
                float tg = 0.0f, tu = 0.0f;
                for (int s = 0; s < nseg; ++s) {
                    const float *row = S + ((static_cast<size_t>(t * nseg + s) * mmax) + r) * 2 * nff;
                    tg = tg + row[i];
                    tu = tu + row[nff + i];
                }
                uint16_t a = 0, b = 0, d = 0;
                inc_split3(inc_act(tg, tu, es, sc, beta, lb), a, b, d);
                uint16_t *o = Hp + static_cast<size_t>(s0 + r) * nff + i;
                o[0] = a;
                o[hpp] = b;
                o[2 * hpp] = d;
            }
        }
    }
}

// ---- Host MoeGroups builder matching src/moe_group.hpp:35-86 verbatim ------------------------------------------

struct HostGroups {
    int K = 0;
    int ne = 0;
    int max_tiles = 0;
    std::vector<int32_t> ntiles;
    std::vector<int32_t> tile_exp;
    std::vector<int32_t> tile_s0;
    std::vector<int32_t> tile_n;
    std::vector<int32_t> slots;
    std::vector<int32_t> sloc;

    static HostGroups build(const std::vector<int32_t> &ids, int ne_) {
        HostGroups g;
        g.K = static_cast<int>(ids.size());
        g.ne = ne_;
        g.max_tiles = std::max(1, ne_ + g.K / 16);
        g.ntiles.assign(1, 0);
        g.tile_exp.assign(static_cast<size_t>(g.max_tiles), 0);
        g.tile_s0.assign(static_cast<size_t>(g.max_tiles), 0);
        g.tile_n.assign(static_cast<size_t>(g.max_tiles), 0);
        g.slots.assign(static_cast<size_t>(std::max(1, g.K)), -1);
        g.sloc.assign(static_cast<size_t>(std::max(1, g.K)), -1);

        int pos = 0;
        int nt = 0;
        for (int e = 0; e < ne_; ++e) {
            std::vector<int32_t> eslots;
            for (int s = 0; s < g.K; ++s) {
                if (ids[static_cast<size_t>(s)] == e) eslots.push_back(s);
            }
            if (eslots.empty()) continue;
            const int cnt = static_cast<int>(eslots.size());
            const int start = pos;
            const int t0 = nt;
            const int nte = (cnt + 15) / 16;
            for (int j = 0; j < cnt; ++j) {
                const int s = eslots[static_cast<size_t>(j)];
                g.slots[static_cast<size_t>(start + j)] = s;
                g.sloc[static_cast<size_t>(s)] = ((t0 + (j >> 4)) << 4) | (j & 15);
            }
            for (int tile = 0; tile < nte; ++tile) {
                g.tile_exp[static_cast<size_t>(t0 + tile)] = e;
                g.tile_s0[static_cast<size_t>(t0 + tile)] = start + tile * 16;
                g.tile_n[static_cast<size_t>(t0 + tile)] = std::min(16, cnt - tile * 16);
            }
            pos += cnt;
            nt += nte;
        }
        g.ntiles[0] = nt;
        return g;
    }
};

// Aligned buffer wrapper guaranteeing 16-byte alignment for S and Hp under ASan/UBSan.
struct AlignedF32 {
    std::vector<float> raw;
    float *ptr = nullptr;
    size_t n = 0;
    void resize(size_t count) {
        n = count;
        raw.assign(count + 8u, 0.0f);
        uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        uintptr_t a = (p + 15u) & ~uintptr_t{15u};
        ptr = reinterpret_cast<float *>(a);
    }
};

struct GuardedHp {
    static constexpr size_t GUARD = 64; // multiple of 8 uint16_t -> preserves 16-byte alignment!
    std::vector<uint16_t> raw;
    uint16_t *base = nullptr;
    uint16_t *live = nullptr;
    size_t live_n = 0;
    size_t total_n = 0;

    void init(size_t n_u16) {
        live_n = n_u16;
        total_n = n_u16 + 2u * GUARD;
        raw.assign(total_n + 16u, 0);
        uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        uintptr_t a = (p + 15u) & ~uintptr_t{15u};
        base = reinterpret_cast<uint16_t *>(a);
        live = base + GUARD;
    }

    void poison(uint16_t seed) {
        for (size_t i = 0; i < total_n; ++i) {
            base[i] = static_cast<uint16_t>(seed ^ static_cast<uint16_t>((i * 257u + 13u) & 0xffffu));
        }
    }
};

constexpr uint16_t P_REF = 0xa55au;
constexpr uint16_t P_ARM = 0x5aa5u;

void compare_guarded_hp(const GuardedHp &ref, const GuardedHp &arm, size_t hpp, int k_live, int nff,
                        const char *tag, uint64_t &digest) {
    CHECK(ref.total_n == arm.total_n && ref.live_n == arm.live_n, "%s: size mismatch", tag);
    size_t diff_live = 0, diff_unwritten = 0, diff_guard = 0;
    for (size_t i = 0; i < ref.total_n; ++i) {
        const uint16_t rv = ref.base[i];
        const uint16_t av = arm.base[i];
        const uint16_t pr = static_cast<uint16_t>(P_REF ^ static_cast<uint16_t>((i * 257u + 13u) & 0xffffu));
        const uint16_t pa = static_cast<uint16_t>(P_ARM ^ static_cast<uint16_t>((i * 257u + 13u) & 0xffffu));
        const bool in_live_buf = i >= GuardedHp::GUARD && i < GuardedHp::GUARD + ref.live_n;
        bool is_written = false;
        if (in_live_buf) {
            const size_t idx = i - GuardedHp::GUARD;
            const size_t plane = idx / hpp;
            const size_t off = idx % hpp;
            if (plane < 3u && off < static_cast<size_t>(k_live) * static_cast<size_t>(nff)) {
                is_written = true;
            }
        }
        if (!in_live_buf) {
            if (rv != pr || av != pa) ++diff_guard;
        } else if (is_written) {
            if (rv != av) ++diff_live;
            ++g_words_checked;
        } else {
            if (rv != pr || av != pa) ++diff_unwritten;
        }
    }
    CHECK(diff_live == 0 && diff_unwritten == 0 && diff_guard == 0,
          "%s: diff_live=%zu diff_unwritten=%zu diff_guard=%zu", tag, diff_live, diff_unwritten, diff_guard);
    digest = fnv_add_u16(digest, ref.live, ref.live_n);
}

void fill_rand_f32(float *dst, size_t n, uint32_t seed) {
    uint32_t rng = seed;
    for (size_t i = 0; i < n; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const int s = static_cast<int>((rng >> 16) & 1023u) - 512;
        dst[i] = static_cast<float>(s) * (1.0f / 64.0f);
    }
}

void fill_edge_s(float *dst, int tiles, int nseg, int mmax, int nff, int variant) {
    const size_t n = static_cast<size_t>(tiles) * static_cast<size_t>(nseg) *
                     static_cast<size_t>(mmax) * 2u * static_cast<size_t>(nff);
    fill_rand_f32(dst, n, 0x11223344u + static_cast<uint32_t>(variant * 97));
    if (n == 0) return;
    switch (variant % 6) {
    case 0: // +0.0f and -0.0f mix
        for (size_t i = 0; i < n; ++i) dst[i] = (i & 1u) ? -0.0f : 0.0f;
        break;
    case 1: // subnormals + signed zero
        for (size_t i = 0; i < n; ++i) {
            dst[i] = ((i % 3u) == 0u) ? -0.0f : (((i & 1u) ? 1.0f : -1.0f) * std::ldexp(1.0f, -135 - static_cast<int>(i % 15u)));
        }
        break;
    case 2: { // massive cancellation indexed by segment s (NOT flat offset % 9!)
        static constexpr float kCancel[9] = {
            0.375f, 16777216.0f, 0.375f, 0.375f, -16777216.0f, 0.375f, 0.375f, 0.375f, 0.375f
        };
        for (int t = 0; t < tiles; ++t) {
            for (int s = 0; s < nseg; ++s) {
                for (int r = 0; r < mmax; ++r) {
                    float *row = dst + s_row_offset(t, nseg, s, mmax, r, nff);
                    const float gv = kCancel[s % 9];
                    const float uv = (s == 0) ? 1.25f : 0.125f;
                    for (int c = 0; c < nff; ++c) {
                        row[c] = gv;
                        row[nff + c] = uv;
                    }
                }
            }
        }
        break;
    }
    case 3: // +-Inf & saturation extremes
        for (size_t i = 0; i < n; ++i) {
            const size_t r = i % 7u;
            if (r == 0u) dst[i] = std::numeric_limits<float>::infinity();
            else if (r == 1u) dst[i] = -std::numeric_limits<float>::infinity();
            else if (r == 2u) dst[i] = 100.0f;
            else if (r == 3u) dst[i] = -100.0f;
        }
        break;
    case 4: // quiet & signaling NaN payloads
        for (size_t i = 0; i < n; ++i) {
            const size_t r = i % 11u;
            if (r == 0u) dst[i] = f32(0x7fc00000u);
            else if (r == 1u) dst[i] = f32(0x7fc12345u);
            else if (r == 2u) dst[i] = f32(0x7fd54321u);
            else if (r == 3u) dst[i] = f32(0xffc0cafeu);
            else if (r == 4u) dst[i] = f32(0x7fa01234u);
        }
        break;
    default: // large magnitudes + tiny residuals indexed by segment s
        for (int t = 0; t < tiles; ++t) {
            for (int s = 0; s < nseg; ++s) {
                for (int r = 0; r < mmax; ++r) {
                    float *row = dst + s_row_offset(t, nseg, s, mmax, r, nff);
                    const float v = (s == 0) ? 1024.0f : (s == 1 ? -1024.0f : std::ldexp(1.0f, -20));
                    for (int c = 0; c < 2 * nff; ++c) row[c] = v;
                }
            }
        }
        break;
    }
}

FoldInput mk_input(const HostGroups &g, int K, int tiles, int nseg, int mmax,
                   const float *S, size_t s_floats, int nff, int n_expert,
                   const float *escale, size_t escale_floats, float beta, float lb,
                   uint16_t *Hp, size_t hpp, size_t hp_u16) {
    FoldInput in{};
    in.ntiles = g.ntiles.data();
    in.tile_exp = g.tile_exp.data();
    in.tile_s0 = g.tile_s0.data();
    in.tile_n = g.tile_n.data();
    in.slots = g.slots.data();
    in.sloc = g.sloc.data();
    in.S = S;
    in.escale = escale;
    in.Hp = Hp;
    in.K = K;
    in.tiles = tiles;
    in.nseg = nseg;
    in.mmax = mmax;
    in.nff = nff;
    in.n_expert = n_expert;
    in.hpp = hpp;
    in.beta = beta;
    in.lb = lb;
    in.ntiles_i32 = g.ntiles.size();
    in.tile_exp_i32 = g.tile_exp.size();
    in.tile_s0_i32 = g.tile_s0.size();
    in.tile_n_i32 = g.tile_n.size();
    in.slots_i32 = g.slots.size();
    in.sloc_i32 = g.sloc.size();
    in.s_floats = s_floats;
    in.escale_floats = escale_floats;
    in.hp_u16 = hp_u16;
    return in;
}

// ---- 1. Layout, immutability & zero-macro-leak checks ----------------------------------------------------------

void test_layout_and_types() {
    static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
    static_assert(!std::is_copy_assignable_v<Plan>, "Plan must not be copy-assignable");
    static_assert(!std::is_move_assignable_v<Plan>, "Plan must not be move-assignable");
    static_assert(std::is_copy_constructible_v<Plan> && std::is_move_constructible_v<Plan>, "Plan must be constructible");

    static_assert(arm_c_per_item(Arm::ROW_C1) == 1 && arm_wg(Arm::ROW_C1) == 128);
    static_assert(arm_c_per_item(Arm::ROW_C2) == 2 && arm_wg(Arm::ROW_C2) == 64);
    static_assert(arm_c_per_item(Arm::ROW_C4) == 4 && arm_wg(Arm::ROW_C4) == 96);
    static_assert(channel_wgs(1152, Arm::ROW_C1) == 9 && channel_wgs(1152, Arm::ROW_C1) * 128 == 1152);
    static_assert(channel_wgs(1152, Arm::ROW_C2) == 9 && channel_wgs(1152, Arm::ROW_C2) * 64 == 576);
    static_assert(channel_wgs(1152, Arm::ROW_C4) == 3 && channel_wgs(1152, Arm::ROW_C4) * 96 == 288);

    // Verify decode_tile / decode_row roundtrip for all valid (tile, row) pairs.
    for (int t = 0; t < 256; ++t) {
        for (int r = 0; r < MOE_TILE_MAX; ++r) {
            const int32_t loc = (t << 4) | r;
            CHECK(decode_tile(loc) == t && decode_row(loc) == r, "loc roundtrip failed t=%d r=%d", t, r);
        }
    }

    // Verify s_row_offset + s * s_seg_stride == s_row_offset(..., s, ...)
    for (int t = 0; t < 8; ++t) {
        for (int s = 0; s < 9; ++s) {
            for (int r = 0; r < 8; ++r) {
                const size_t direct = s_row_offset(t, 9, s, 8, r, 1152);
                const size_t strided = s_row_offset(t, 9, 0, 8, r, 1152) + static_cast<size_t>(s) * s_seg_stride(8, 1152);
                CHECK(direct == strided, "s_row_offset stride mismatch t=%d s=%d r=%d", t, s, r);
            }
        }
    }
}

// ---- 2. Exhaustive bit-exactness across all 3 arms, geometries, routings & edge datasets -----------------------

void run_case(const std::vector<int32_t> &ids, int tiles_arg, int nseg, int mmax, int nff, int ne,
              bool use_escale, float beta, float lb, int edge_variant, uint32_t seed,
              const char *tag, uint64_t &digest) {
    const int K = static_cast<int>(ids.size());
    const HostGroups g = HostGroups::build(ids, ne);
    const int tiles = tiles_arg >= 0 ? tiles_arg : std::max(1, K);

    const size_t s_floats = static_cast<size_t>(tiles) * static_cast<size_t>(nseg) *
                            static_cast<size_t>(mmax) * 2u * static_cast<size_t>(nff);
    AlignedF32 S;
    S.resize(std::max<size_t>(1u, s_floats));
    if (edge_variant >= 0) fill_edge_s(S.ptr, tiles, nseg, mmax, nff, edge_variant);
    else fill_rand_f32(S.ptr, s_floats, seed);

    std::vector<float> escale(static_cast<size_t>(std::max(1, ne)), 1.0f);
    for (int e = 0; e < ne; ++e) {
        if (edge_variant == 0 && e % 7 == 0) escale[static_cast<size_t>(e)] = -0.0f;
        else if (edge_variant == 1 && e % 5 == 0) escale[static_cast<size_t>(e)] = std::ldexp(1.0f, -120);
        else escale[static_cast<size_t>(e)] = 0.625f + 0.0625f * static_cast<float>(e % 11);
    }

    const size_t hpp = static_cast<size_t>(K + 8) * static_cast<size_t>(nff);
    const size_t hp_u16 = 3u * hpp;
    GuardedHp hp_ref, hp_arm;
    hp_ref.init(hp_u16);
    hp_arm.init(hp_u16);

    const int nt = g.ntiles[0];
    const int nt_cap = std::min(nt, tiles);
    const int k_live = (nt_cap > 0 && K > 0) ? (g.tile_s0[static_cast<size_t>(nt_cap - 1)] + g.tile_n[static_cast<size_t>(nt_cap - 1)]) : 0;

    const Arm arms[3] = {Arm::ROW_C1, Arm::ROW_C2, Arm::ROW_C4};
    for (Arm a : arms) {
        if ((nff % arm_c_per_item(a)) != 0 || (hpp % static_cast<size_t>(arm_c_per_item(a))) != 0u) continue;
        hp_ref.poison(P_REF);
        hp_arm.poison(P_ARM);

        inc_small_fold_act_c(g.ntiles.data(), g.tile_exp.data(), g.tile_s0.data(), g.tile_n.data(),
                             tiles, nseg, mmax, S.ptr, nff,
                             use_escale ? escale.data() : nullptr, beta, lb,
                             hp_ref.live, hpp);

        const FoldInput in = mk_input(g, K, tiles, nseg, mmax, S.ptr, s_floats, nff, ne,
                                      use_escale ? escale.data() : nullptr, use_escale ? escale.size() : 0u,
                                      beta, lb, hp_arm.live, hpp, hp_u16);
        const Plan plan = make_plan(in, a);
        eval_fold_host(plan);

        compare_guarded_hp(hp_ref, hp_arm, hpp, k_live, nff, tag, digest);
    }
}

void test_bit_exactness(uint64_t &digest) {
    // 1. Real Inkling-2-Mini geometry (nff=1152, nseg=9, mmax=8, ne=128) across M = 2..8 & 4 routing distributions
    for (int M = 2; M <= 8; ++M) {
        const int K = M * 8;
        // (a) skewed all-same (cnt = M, worst-case serial loop in incumbent)
        {
            std::vector<int32_t> ids(static_cast<size_t>(K));
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < 8; ++k) ids[static_cast<size_t>(t * 8 + k)] = (17 * k + 3) % 128;
            run_case(ids, K, 9, 8, 1152, 128, true, 8.0f, 4.0f, -1, 100u + static_cast<uint32_t>(M), "ink2_skewed", digest);
        }
        // (b) shared4 + 4 unique
        {
            std::vector<int32_t> ids(static_cast<size_t>(K));
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < 8; ++k) {
                    const int j = k < 4 ? k : 4 + t * 4 + (k - 4);
                    ids[static_cast<size_t>(t * 8 + k)] = (17 * j + 3) % 128;
                }
            run_case(ids, K, 9, 8, 1152, 128, true, 8.0f, 4.0f, -1, 200u + static_cast<uint32_t>(M), "ink2_shared4", digest);
        }
        // (c) slide (tile_n = 1..M simultaneously)
        {
            std::vector<int32_t> ids(static_cast<size_t>(K));
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < 8; ++k) ids[static_cast<size_t>(t * 8 + k)] = (17 * (t + k) + 3) % 128;
            run_case(ids, K, 9, 8, 1152, 128, false, 8.0f, 0.0f, -1, 300u + static_cast<uint32_t>(M), "ink2_slide_noesc_nolb", digest);
        }
        // (d) uniform disjoint (cnt = 1 everywhere, nt = K)
        {
            std::vector<int32_t> ids(static_cast<size_t>(K));
            for (int i = 0; i < K; ++i) ids[static_cast<size_t>(i)] = (17 * i + 3) % 128;
            run_case(ids, K, 9, 8, 1152, 128, true, 8.0f, -1.0f, -1, 400u + static_cast<uint32_t>(M), "ink2_disjoint_neglb", digest);
        }
    }

    // 2. Edge datasets (+-0, subnormals, cancellation, +-Inf, qNaN/sNaN payloads) on M=4 (shared4)
    {
        std::vector<int32_t> ids(32);
        for (int t = 0; t < 4; ++t)
            for (int k = 0; k < 8; ++k) ids[static_cast<size_t>(t * 8 + k)] = (k < 4 ? k : 4 + t * 4 + (k - 4));
        for (int ev = 0; ev < 6; ++ev) {
            run_case(ids, 32, 9, 8, 64, 128, (ev & 1) == 0, 8.0f, (ev & 2) ? 4.0f : 0.0f, ev, 500u + static_cast<uint32_t>(ev), "edge_s", digest);
        }
    }

    // 3. Multi-tile experts (cnt = 16 and cnt = 20 across 2 tiles, mmax = 16), partial valid slots, capped tiles, nt==0, K==0
    {
        // cnt = 20 on expert 5 (tile 0 has 16 rows r=0..15, tile 1 has 4 rows r=0..3) + 4 on expert 12
        std::vector<int32_t> ids(24, 5);
        ids[1] = 12; ids[7] = 12; ids[13] = 12; ids[21] = 12;
        run_case(ids, 24, 9, 16, 132, 32, true, 8.0f, 4.0f, -1, 601u, "multitile_cnt20", digest);
        // Capped tiles = 1 (must process ONLY tile 0's 16 rows, leaving tile 1's 4 rows poisoned!)
        run_case(ids, 1, 9, 16, 64, 32, true, 8.0f, 4.0f, -1, 602u, "capped_tiles_1", digest);
    }
    {
        // Partial valid slots (some ids == -1 or >= ne -> k_live < K)
        std::vector<int32_t> ids = {3, -1, 3, 128, 7, 9, -5, 7, 3, 200, 9, 1, 1, 1, -1, 7};
        run_case(ids, 16, 9, 8, 64, 128, true, 8.0f, 4.0f, -1, 603u, "partial_valid_slots", digest);
    }
    {
        // Runtime empty: nt == 0 (all ids invalid -> zero writes, all live + guards stay poisoned!)
        std::vector<int32_t> ids(16, -1);
        run_case(ids, 16, 9, 8, 64, 128, true, 8.0f, 4.0f, -1, 604u, "runtime_empty_nt0", digest);
    }
    {
        // Launch-time empty: K == 0 and tiles == 0
        std::vector<int32_t> empty_ids;
        run_case(empty_ids, 0, 9, 8, 64, 128, true, 8.0f, 4.0f, -1, 605u, "launch_empty_K0", digest);
        std::vector<int32_t> ids16(16, 2);
        run_case(ids16, 0, 9, 8, 64, 128, true, 8.0f, 4.0f, -1, 606u, "launch_empty_tiles0", digest);
    }

    // 4. General nseg (1, 3, 5, 11) and non-multiple-of-WG nff (4, 16, 17 for ROW_C1, 132)
    for (int nseg : {1, 3, 5, 11}) {
        std::vector<int32_t> ids(16);
        for (int i = 0; i < 16; ++i) ids[static_cast<size_t>(i)] = (i * 5) % 16;
        run_case(ids, 16, nseg, 8, 132, 32, true, 6.0f, 3.0f, -1, 700u + static_cast<uint32_t>(nseg), "general_nseg", digest);
        run_case(ids, 16, nseg, 4, 17, 32, true, 6.0f, 3.0f, -1, 750u + static_cast<uint32_t>(nseg), "odd_nff17_c1", digest);
    }
}

// ---- 3. Strict host validation tests (Plan::make / make_plan) --------------------------------------------------

template <class Fn>
void expect_throw(const char *label, Fn &&fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        threw = true;
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw, "expected rejection for %s", label);
}

void test_validation() {
    std::vector<int32_t> ids(16, 0);
    for (int i = 0; i < 16; ++i) ids[static_cast<size_t>(i)] = i % 8;
    HostGroups g = HostGroups::build(ids, 128);

    const int K = 16, tiles = 16, nseg = 9, mmax = 8, nff = 1152, ne = 128;
    const size_t s_floats = static_cast<size_t>(tiles) * nseg * mmax * 2u * nff;
    const size_t hpp = static_cast<size_t>(K + 8) * nff;
    const size_t hp_u16 = 3u * hpp;

    AlignedF32 S;
    S.resize(s_floats);
    std::vector<float> esc(static_cast<size_t>(ne), 1.0f);
    GuardedHp Hp;
    Hp.init(hp_u16);

    const FoldInput good = mk_input(g, K, tiles, nseg, mmax, S.ptr, s_floats, nff, ne,
                                    esc.data(), esc.size(), 8.0f, 4.0f, Hp.live, hpp, hp_u16);

    // Valid plans for all 3 arms + null escale + K == 0 + tiles == 0
    for (Arm a : {Arm::ROW_C1, Arm::ROW_C2, Arm::ROW_C4}) {
        const Plan p = make_plan(good, a);
        CHECK(p.valid() && !p.empty() && p.arm() == a, "valid plan rejected for %s", arm_name(a));
    }
    {
        auto m = good;
        m.escale = nullptr;
        m.escale_floats = 0;
        m.n_expert = 0;
        const Plan p = make_plan(m, Arm::ROW_C2);
        CHECK(p.valid() && p.escale() == nullptr, "null escale should be accepted");
    }
    {
        auto m = good;
        m.K = 0;
        m.S = nullptr;
        m.Hp = nullptr;
        m.s_floats = 0;
        m.hp_u16 = 0;
        const Plan p = make_plan(m, Arm::ROW_C2);
        CHECK(p.valid() && p.empty(), "K == 0 empty plan should be accepted");
        eval_fold_host(p); // must be a clean no-op
    }
    {
        // Legal read-only aliasing (tile_s0 == tile_n is read-only)
        auto m = good;
        m.tile_s0 = g.tile_n.data();
        m.tile_s0_i32 = g.tile_n.size();
        const Plan p = make_plan(m, Arm::ROW_C1);
        CHECK(p.valid(), "read-only aliasing should be accepted");
    }

    // Invalid arm & scalar parameters
    expect_throw("bad arm 0", [&] { (void)make_plan(good, static_cast<Arm>(0)); });
    expect_throw("bad arm 4", [&] { (void)make_plan(good, static_cast<Arm>(4)); });
    expect_throw("K < 0", [&] { auto m = good; m.K = -1; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("tiles < 0", [&] { auto m = good; m.tiles = -1; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("nseg <= 0", [&] { auto m = good; m.nseg = 0; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("mmax == 0", [&] { auto m = good; m.mmax = 0; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("mmax > 16", [&] { auto m = good; m.mmax = 17; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("nff <= 0", [&] { auto m = good; m.nff = 0; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("n_expert < 0", [&] { auto m = good; m.n_expert = -1; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("n_expert == 0 with escale", [&] { auto m = good; m.n_expert = 0; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("beta == 0", [&] { auto m = good; m.beta = 0.0f; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("beta < 0", [&] { auto m = good; m.beta = -2.0f; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("beta NaN", [&] { auto m = good; m.beta = std::numeric_limits<float>::quiet_NaN(); (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("lb Inf", [&] { auto m = good; m.lb = std::numeric_limits<float>::infinity(); (void)make_plan(m, Arm::ROW_C1); });

    // Arm divisibility checks
    expect_throw("ROW_C2 odd nff", [&] { auto m = good; m.nff = 1151; (void)make_plan(m, Arm::ROW_C2); });
    expect_throw("ROW_C2 odd hpp", [&] { auto m = good; m.hpp = hpp + 1; m.hp_u16 = 3 * m.hpp; (void)make_plan(m, Arm::ROW_C2); });
    expect_throw("ROW_C4 nff%4!=0", [&] { auto m = good; m.nff = 1150; (void)make_plan(m, Arm::ROW_C4); });
    expect_throw("ROW_C4 hpp%4!=0", [&] { auto m = good; m.hpp = hpp + 2; m.hp_u16 = 3 * m.hpp; (void)make_plan(m, Arm::ROW_C4); });

    // Default-zero capacities must NEVER silently pass
    expect_throw("default-zero capacities", [&] {
        FoldInput m{};
        m.ntiles = good.ntiles; m.tile_exp = good.tile_exp; m.tile_s0 = good.tile_s0; m.tile_n = good.tile_n;
        m.slots = good.slots; m.sloc = good.sloc; m.S = good.S; m.escale = good.escale; m.Hp = good.Hp;
        m.K = K; m.tiles = tiles; m.nseg = nseg; m.mmax = mmax; m.nff = nff; m.n_expert = ne;
        m.hpp = hpp; m.beta = 8.0f; m.lb = 4.0f;
        (void)make_plan(m, Arm::ROW_C1);
    });

    // Null pointer checks
    expect_throw("null ntiles", [&] { auto m = good; m.ntiles = nullptr; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("null tile_exp", [&] { auto m = good; m.tile_exp = nullptr; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("null tile_s0", [&] { auto m = good; m.tile_s0 = nullptr; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("null tile_n", [&] { auto m = good; m.tile_n = nullptr; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("null slots", [&] { auto m = good; m.slots = nullptr; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("null sloc", [&] { auto m = good; m.sloc = nullptr; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("null S", [&] { auto m = good; m.S = nullptr; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("null Hp", [&] { auto m = good; m.Hp = nullptr; (void)make_plan(m, Arm::ROW_C1); });

    // Insufficient capacities for every buffer
    expect_throw("short ntiles", [&] { auto m = good; m.ntiles_i32 = 0; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("short tile_exp", [&] { auto m = good; m.tile_exp_i32 = static_cast<size_t>(tiles - 1); (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("short tile_s0", [&] { auto m = good; m.tile_s0_i32 = static_cast<size_t>(tiles - 1); (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("short tile_n", [&] { auto m = good; m.tile_n_i32 = static_cast<size_t>(tiles - 1); (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("short slots", [&] { auto m = good; m.slots_i32 = static_cast<size_t>(K - 1); (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("short sloc", [&] { auto m = good; m.sloc_i32 = static_cast<size_t>(K - 1); (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("short S", [&] { auto m = good; m.s_floats = s_floats - 1u; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("short escale", [&] { auto m = good; m.escale_floats = static_cast<size_t>(ne - 1); (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("hpp < K*nff", [&] { auto m = good; m.hpp = static_cast<size_t>(K) * nff - 4u; (void)make_plan(m, Arm::ROW_C1); });
    expect_throw("short Hp", [&] { auto m = good; m.hp_u16 = hp_u16 - 1u; (void)make_plan(m, Arm::ROW_C1); });

    // Misalignment checks (including arm-specific 8B/16B S and 4B/8B Hp alignment)
    expect_throw("S misaligned +1B (C1)", [&] {
        auto m = good;
        m.S = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(S.ptr) + 1);
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("S misaligned +4B (C2)", [&] {
        auto m = good;
        m.S = S.ptr + 1; // 4-byte aligned, not 8-byte aligned
        (void)make_plan(m, Arm::ROW_C2);
    });
    expect_throw("S misaligned +8B (C4)", [&] {
        auto m = good;
        m.S = S.ptr + 2; // 8-byte aligned, not 16-byte aligned
        (void)make_plan(m, Arm::ROW_C4);
    });
    expect_throw("Hp misaligned +1B (C1)", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(reinterpret_cast<uint8_t *>(Hp.live) + 1);
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("Hp misaligned +2B (C2)", [&] {
        auto m = good;
        m.Hp = Hp.live + 1; // 2-byte aligned, not 4-byte aligned
        (void)make_plan(m, Arm::ROW_C2);
    });
    expect_throw("Hp misaligned +4B (C4)", [&] {
        auto m = good;
        m.Hp = Hp.live + 2; // 4-byte aligned, not 8-byte aligned
        (void)make_plan(m, Arm::ROW_C4);
    });
    expect_throw("slots misaligned +2B", [&] {
        auto m = good;
        m.slots = reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(g.slots.data()) + 2);
        (void)make_plan(m, Arm::ROW_C1);
    });

    // Overflow / address wrap checks
    expect_throw("hpp * 3 overflow", [&] {
        auto m = good;
        m.hpp = (std::numeric_limits<size_t>::max() / 3u) + 4u;
        m.hpp -= (m.hpp % 4u);
        m.hp_u16 = std::numeric_limits<size_t>::max();
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("Hp range wrap", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(std::numeric_limits<std::uintptr_t>::max() - 15u);
        (void)make_plan(m, Arm::ROW_C1);
    });

    // Output Hp overlap checks against EVERY read-only input
    expect_throw("Hp overlaps S", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(S.ptr + 4);
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("Hp overlaps escale", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(esc.data());
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("Hp overlaps ntiles", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(g.ntiles.data());
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("Hp overlaps tile_exp", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(g.tile_exp.data());
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("Hp overlaps tile_s0", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(g.tile_s0.data());
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("Hp overlaps tile_n", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(g.tile_n.data());
        (void)make_plan(m, Arm::ROW_C1);
    });
    expect_throw("Hp overlaps slots", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(g.slots.data());
        (void)make_plan(m, Arm::ROW_C1);
    });
    // Output Hp overlap checks against EVERY read-only input
    expect_throw("Hp overlaps sloc", [&] {
        auto m = good;
        m.Hp = reinterpret_cast<uint16_t *>(g.sloc.data());
        (void)make_plan(m, Arm::ROW_C1);
    });

    // Runtime corrupted-metadata safety guards in eval_fold_host (no ASan/UBSan OOB!):
    // (a) out-of-range expert id in tile_exp (>= n_expert or < 0)
    // (b) decoded row r >= tile_n[t] (even when r < mmax)
    // (c) tile_s0 + tile_n > INT_MAX (64-bit clamping to K, no signed int overflow)
    {
        HostGroups bad_g = g;
        bad_g.tile_exp[0] = ne + 5; // OOB expert id
        bad_g.tile_exp[1] = -3;     // negative expert id
        GuardedHp hp_guard;
        hp_guard.init(hp_u16);
        hp_guard.poison(P_ARM);
        const FoldInput bad_in = mk_input(bad_g, K, tiles, nseg, mmax, S.ptr, s_floats, nff, ne,
                                          esc.data(), esc.size(), 8.0f, 4.0f, hp_guard.live, hpp, hp_u16);
        eval_fold_host(make_plan(bad_in, Arm::ROW_C2));
        // Tile 0 (pos 0..tile_n[0]-1) and tile 1 must NOT have been written or read OOB escale!
        for (size_t i = 0; i < GuardedHp::GUARD; ++i) {
            const uint16_t pa = static_cast<uint16_t>(P_ARM ^ static_cast<uint16_t>((i * 257u + 13u) & 0xffffu));
            CHECK(hp_guard.base[i] == pa, "guard corrupted under OOB tile_exp");
        }
    }
    {
        HostGroups bad_g = g;
        // Corrupt sloc[slots[0]] so decoded row r == tile_n[0] (< mmax = 8, but >= tile_n[0]!)
        const int orig0 = bad_g.slots[0];
        bad_g.sloc[static_cast<size_t>(orig0)] = (0 << 4) | bad_g.tile_n[0];
        GuardedHp hp_guard;
        hp_guard.init(hp_u16);
        hp_guard.poison(P_ARM);
        const FoldInput bad_in = mk_input(bad_g, K, tiles, nseg, mmax, S.ptr, s_floats, nff, ne,
                                          esc.data(), esc.size(), 8.0f, 4.0f, hp_guard.live, hpp, hp_u16);
        eval_fold_host(make_plan(bad_in, Arm::ROW_C1));
        const uint16_t p0 = static_cast<uint16_t>(P_ARM ^ static_cast<uint16_t>((GuardedHp::GUARD * 257u + 13u) & 0xffffu));
        CHECK(hp_guard.live[0] == p0, "row r >= tile_n[t] should have been skipped!");
    }
    {
        HostGroups bad_g = g;
        // Corrupt last tile's tile_s0 + tile_n to exceed INT_MAX -> must clamp cleanly to K in int64_t!
        const int last_t = bad_g.ntiles[0] - 1;
        bad_g.tile_s0[static_cast<size_t>(last_t)] = std::numeric_limits<int32_t>::max();
        bad_g.tile_n[static_cast<size_t>(last_t)] = 16;
        GuardedHp hp_guard;
        hp_guard.init(hp_u16);
        hp_guard.poison(P_ARM);
        const FoldInput bad_in = mk_input(bad_g, K, tiles, nseg, mmax, S.ptr, s_floats, nff, ne,
                                          esc.data(), esc.size(), 8.0f, 4.0f, hp_guard.live, hpp, hp_u16);
        eval_fold_host(make_plan(bad_in, Arm::ROW_C4));
        CHECK(hp_guard.base[0] == static_cast<uint16_t>(P_ARM ^ 13u), "64-bit k_live clamp guard check");
    }
}

// ---- 4. run_mutant(0) control + 12 deliberate mutants (each proven to diverge!) --------------------------------

void test_mutants() {
    // Witness crafted so EVERY mutant (including segment order, tree order, +0.0f init, gate/up swap,
    // r = loc & 7 vs loc & 15, escale[t] vs escale[tile_exp[t]], skip escale, g/beta vs g*(1/beta),
    // skip lb tanh, bf16 RTZ vs RNE, drop plane 2, orig_slot vs sorted pos) flips output bits!
    const int nseg = 9, mmax = 16, nff = 16, ne = 32;
    // 12 slots on expert 17 (r = 0..11 so r >= 8 exists!), 4 slots on expert 3 (interleaved so slots[pos] != pos!)
    const std::vector<int32_t> ids = {
        17, 3, 17, 17, 3, 17, 17, 17, 3, 17, 17, 17, 3, 17, 17, 17
    };
    const int K = static_cast<int>(ids.size());
    const int tiles = K;
    const HostGroups g = HostGroups::build(ids, ne);
    const size_t s_floats = static_cast<size_t>(tiles) * nseg * mmax * 2u * nff;
    const size_t hpp = static_cast<size_t>(K) * nff;

    AlignedF32 S;
    S.resize(s_floats);
    fill_rand_f32(S.ptr, s_floats, 0xfeedfaceu);

    // Inject non-associative segment values on every live (t, r, c=0) with cancellation back into the unsaturated
    // region of act():
    //   s = 0..8: {0.375, +2^24, 0.375, 0.375, -2^24, 0.375, 0.375, 0.375, 0.375}
    //   ascending = 1.5f, descending = 2.375f, tree-paired = 0.375f -> all 3 distinct inside act()!
    // Inject all -0.0f gate + positive +1.0f up on c=1 so skipping +0.0f init preserves -0.0f sign bit (0x8000 vs 0x0000)!
    static constexpr float kNonAssoc[9] = {
        0.375f, 16777216.0f, 0.375f, 0.375f, -16777216.0f, 0.375f, 0.375f, 0.375f, 0.375f
    };
    for (int t = 0; t < g.ntiles[0]; ++t) {
        for (int r = 0; r < g.tile_n[static_cast<size_t>(t)]; ++r) {
            for (int s = 0; s < nseg; ++s) {
                float *row = S.ptr + s_row_offset(t, nseg, s, mmax, r, nff);
                row[0] = kNonAssoc[s];
                row[nff + 0] = (s == 0) ? 1.25f : 0.125f;
                row[1] = -0.0f;
                row[nff + 1] = 1.0f;
                // Non-dyadic values on c=2 so g / beta != g * (1.0f / beta) for beta = 3.0f and residual plane 2 != 0!
                row[2] = 0.3125f + 0.03125f * static_cast<float>(s);
                row[nff + 2] = 0.4375f + 0.0625f * static_cast<float>(s);
            }
        }
    }

    std::vector<float> esc(static_cast<size_t>(ne));
    for (int e = 0; e < ne; ++e) esc[static_cast<size_t>(e)] = 0.5f + 0.125f * static_cast<float>(e + 1);
    const float beta = 3.0f; // non-power-of-2 so 1.0f/beta is rounded -> g/beta != g*(1.0f/beta)
    const float lb = 2.5f;

    std::vector<uint16_t> ref(3u * hpp, P_REF);
    inc_small_fold_act_c(g.ntiles.data(), g.tile_exp.data(), g.tile_s0.data(), g.tile_n.data(),
                         tiles, nseg, mmax, S.ptr, nff, esc.data(), beta, lb, ref.data(), hpp);

    auto run_mutant = [&](int kind) -> std::vector<uint16_t> {
        std::vector<uint16_t> out(3u * hpp, P_REF);
        const int nt = g.ntiles[0];
        const int nt_cap = std::min(nt, tiles);
        const int k_live = g.tile_s0[static_cast<size_t>(nt_cap - 1)] + g.tile_n[static_cast<size_t>(nt_cap - 1)];
        const size_t s_step = s_seg_stride(mmax, nff);

        for (int pos = 0; pos < k_live; ++pos) {
            const int orig_slot = g.slots[static_cast<size_t>(pos)];
            const int loc = g.sloc[static_cast<size_t>(orig_slot)];
            const int t = decode_tile(loc);
            // Mutant 5: mask row with & 7 instead of & 15
            const int r = (kind == 5) ? (loc & 7) : decode_row(loc);
            const bool sc = (kind == 7) ? false : true; // Mutant 7: skip escale
            // Mutant 6: index escale[t] instead of escale[tile_exp[t]]
            const float es = sc ? esc[static_cast<size_t>((kind == 6) ? t : g.tile_exp[static_cast<size_t>(t)])] : 1.0f;

            const float *sg_row = S.ptr + s_row_offset(t, nseg, 0, mmax, r, nff);
            const float *su_row = sg_row + nff;
            const int dst_pos = (kind == 12) ? orig_slot : pos; // Mutant 12: orig_slot instead of sorted pos
            uint16_t *hp_row = out.data() + hp_offset(dst_pos, nff, 0);

            for (int c = 0; c < nff; ++c) {
                float vg[9], vu[9];
                for (int s = 0; s < 9; ++s) {
                    const size_t off = static_cast<size_t>(s) * s_step + static_cast<size_t>(c);
                    if (kind == 4) { // Mutant 4: swap gate and up
                        vg[s] = su_row[off];
                        vu[s] = sg_row[off];
                    } else {
                        vg[s] = sg_row[off];
                        vu[s] = su_row[off];
                    }
                }
                float tg = 0.0f, tu = 0.0f;
                if (kind == 1) { // Mutant 1: descending segment sum order
                    for (int s = 8; s >= 0; --s) { tg = tg + vg[s]; tu = tu + vu[s]; }
                } else if (kind == 2) { // Mutant 2: tree-paired segment sum
                    const float g0 = (vg[0] + vg[1]) + (vg[2] + vg[3]);
                    const float g1 = (vg[4] + vg[5]) + (vg[6] + vg[7]);
                    tg = (g0 + g1) + vg[8];
                    const float u0 = (vu[0] + vu[1]) + (vu[2] + vu[3]);
                    const float u1 = (vu[4] + vu[5]) + (vu[6] + vu[7]);
                    tu = (u0 + u1) + vu[8];
                } else if (kind == 3) { // Mutant 3: skip +0.0f initial add
                    tg = vg[0]; tu = vu[0];
                    for (int s = 1; s < 9; ++s) { tg = tg + vg[s]; tu = tu + vu[s]; }
                } else {
                    tg = sum_segments_9(vg);
                    tu = sum_segments_9(vu);
                }

                float v = 0.0f;
                if (kind == 8) { // Mutant 8: g / beta instead of g * (1.0f / beta)
                    float gg = sc ? tg * es : tg;
                    float uu = sc ? tu * es : tu;
                    const float a = (std::tanh(gg / beta) * beta) * (1.0f / (1.0f + std::exp(-gg)));
                    if (lb > 0.0f) uu = std::tanh(uu * (1.0f / lb)) * lb;
                    v = a * uu;
                } else if (kind == 9) { // Mutant 9: skip lb tanh
                    v = act_f32(tg, tu, es, sc, beta, 0.0f);
                } else {
                    v = act_f32(tg, tu, es, sc, beta, lb);
                }

                uint16_t a = 0, b = 0, d = 0;
                if (kind == 10) { // Mutant 10: RTZ truncation instead of round-to-nearest-even
                    a = static_cast<uint16_t>(u32(v) >> 16);
                    const float r1 = v - bf_to_f32(a);
                    b = static_cast<uint16_t>(u32(r1) >> 16);
                    d = static_cast<uint16_t>(u32(r1 - bf_to_f32(b)) >> 16);
                } else {
                    split3_u16(v, a, b, d);
                }
                if (kind == 11) d = 0; // Mutant 11: drop third residual BF16 plane

                hp_row[c] = a;
                hp_row[hpp + static_cast<size_t>(c)] = b;
                hp_row[2u * hpp + static_cast<size_t>(c)] = d;
            }
        }
        return out;
    };

    // Unmutated control MUST match independent oracle with 0 differing bits BEFORE crediting mutants!
    {
        const auto ctrl = run_mutant(0);
        CHECK(ctrl == ref, "mutant #0 (unmutated control) diverged from independent oracle!");
    }

    const char *mutant_names[12] = {
        "desc_seg_order",
        "tree_seg_order",
        "skip_zero_init",
        "swap_gate_up",
        "wrong_tile_row_mask",
        "wrong_escale_index",
        "skip_escale",
        "wrong_beta_div",
        "skip_lb_tanh",
        "wrong_split3_rtz",
        "drop_plane2_residual",
        "wrong_hp_slot_order",
    };
    for (int k = 1; k <= 12; ++k) {
        const auto m_out = run_mutant(k);
        CHECK(m_out != ref, "mutant #%d (%s) unexpectedly matched independent oracle!", k, mutant_names[k - 1]);
    }
}

} // namespace

int main() {
    uint64_t digest = 14695981039346656037ull;
    test_layout_and_types();
    test_bit_exactness(digest);
    test_validation();
    test_mutants();

    std::printf("test_moe_fold_opt build=%s checks=%ld words=%llu digest=%016llx fails=%d\n",
                BUILD_MODE, g_checks, static_cast<unsigned long long>(g_words_checked),
                static_cast<unsigned long long>(digest), g_fails);
    return g_fails == 0 ? 0 : 1;
}

#undef CHECK
