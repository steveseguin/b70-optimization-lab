// test_route_group_opt: host-only checks of src/moe_route_group_opt.hpp (built with -DINK_ROUTE_GRP_HOST_ONLY: no SYCL,
// no card). The arms' device kernel (rgo::detail::route_group_arm<1 / 2 / 3>) is emulated for its 8 sub-groups x 16
// lanes with the header's very lane functions (ro::build / head_v / head_e / wsrc / pop / wsum / wnorm from
// moe_route_opt.hpp, rgo::mask_add / mask_byte / mask_at / mask_word / packed) and its collectives modelled; the pick
// bytes are the kernel's representation (1,024 distinct uint8_t elements at mask_at(e, t), each expert's mask assembled
// with rgo::mask_word's shifts after barrier 1); the incumbent is a line-for-line host
// model of moe_group.hpp moe_route_group (16 explicit lanes per token, pick[16] / w[16], lane 0's epilogue, selected[],
// barrier 1, 128 grouping lanes with the K-step selected[] scan, packed scan, totals, barrier 2, scatter). Both write
// into one arena per launch (every output array with poisoned guard words around it; untouched words keep a distinct
// poison each), compared word for word: ids, weight bits, count, exp, off, slots, ecount, ntiles, tile_exp, tile_s0,
// tile_n, sloc (allocated and null), every guard and every word the incumbent leaves unwritten. A write counter per
// word flags any word written twice in one launch (a race on the card) or written outside its array; a write counter
// per pick byte flags any byte element not written exactly once.
//   G1 shapes: launch_check's domain == moe_route_group's throw condition on a grid of (ne, nu, ntok) incl. ntok 0, 1,
//      9, 16, 32 (M = 1, 16, 32 are rejected by both, nothing launched); the arms run only for ne 128 / nu 8.
//   G2 validation: every null member (sloc / bias optional), misalignment, wrapping, every overlapping pair of buffers
//      (and the allowed input / input overlap) refused / accepted as documented.
//   G2c capacities: for every accepted shape (arms and moe_route_group fallback) exact-fit capacities (the test's own
//      extents: this file's Layout plus logits ntok ne, bias ne) accepted and every buffer one word short (and empty)
//      refused, naming it; null optional buffers need no capacity; rgo::caps_in on interior pointers carved out of one
//      allocation (each buffer in turn the last one: exact pool accepted, pool one word / one byte short refused,
//      pointers outside every allocation refused); the incumbent model (the fallback's kernel) writes only inside
//      exact-fit arrays on every shape.
//   G3 lemmas: mask_add + mask_byte + mask_at + mask_word place bit k of (b, t) at expert b's mask bit 8t + k for every b
//      in 0..128, lane, round and token, and nothing for b = 128 or a losing lane; mask_word bit i of expert e == bit
//      i % 8 of byte 8 e + i / 8; packed == moe_route_group's mine expression for every count 0..64; the queue == the
//      incumbent lane scan for every lane over {NaN, -Inf, -1, -0, +0, 1}^8.
//   G4 launches: M = 2..8 tokens, real-like (sigmoid of N(0, s) logits, biases in the model's range), DSpark-like
//      shared rows, tie-heavy, all-same / all-distinct experts, +-0, +-Inf, NaN (logits, biases, payloads), subnormal
//      scores, zero p (logits -100..-104: exp overflows) and subnormal p (logits -88..-88.5: every p in 3.6e-39 ..
//      6.1e-39, checked), FLT_MAX, all -Inf (expert 0 picked K times: 4 tiles of 16 at M = 8), all-NaN tokens (b = 128
//      sentinel ids), NaN / 0 / negative wscale, random exceptional alphabets, picks concentrated in one lane; under 5
//      models of the card's float max x 3 reduction trees (both kernels always see the same one), each arm, sloc
//      allocated and null.
//   G5 sensitivity: mutants of the arms (mask on the wrong lanes, transposed words, inactive sub-groups not clearing,
//      prefix off by its own / all lower blocks, packed without tiles, sum order, id lane shift, selected[] order,
//      weight source after the pop, every matching lane popping, b = 128 weight source, sloc tile index, off[A],
//      ecount of idle experts) each change >= 1 output word.
//   Build mode: dt::MacBuild canary (-DINK_NO_FMA reached the compile); neither kernel uses mac(), so the DIGEST line
//   (FNV-1a/64 of every incumbent arena of G4's first max model) must be the same in both builds.
// Build and run from inkling2, both modes (0 failures each, identical DIGEST lines):
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_route_group_opt.cpp -o /tmp/test_route_group_opt && /tmp/test_route_group_opt
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     -DINK_NO_FMA tools/test_route_group_opt.cpp -o /tmp/test_route_group_opt_nofma && /tmp/test_route_group_opt_nofma
// The two host-only switches are defined for their include only (no macro of this file reaches its end: CHECK is
// removed after main as well; g++ -E -dM of this file adds no macro to its system headers' set).
#define INK_ROUTE_GRP_HOST_ONLY 1
#include "../src/moe_route_group_opt.hpp"
#undef INK_ROUTE_GRP_HOST_ONLY
#define INK_DOWN_TAIL_HOST_ONLY 1
#include "../src/xmx_moe_down_tail.hpp" // dt::MacFma / MacSep / MacBuild (the build-mode canary)
#undef INK_DOWN_TAIL_HOST_ONLY
// the header's helper macros must not reach the includer
#ifdef INK_ROUTE_OPT_HOST_ONLY
#error "moe_route_group_opt.hpp leaked INK_ROUTE_OPT_HOST_ONLY"
#endif
#ifdef INK_RGO_SET_RO_HOST_ONLY
#error "moe_route_group_opt.hpp leaked INK_RGO_SET_RO_HOST_ONLY"
#endif
#ifdef INK_RO_UNROLL
#error "moe_route_opt.hpp leaked INK_RO_UNROLL"
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace ink;

static int fails = 0;
static long long checks = 0;
#define CHECK(c, ...)                                                                                                      \
    do {                                                                                                                   \
        ++checks;                                                                                                          \
        if (!(c)) {                                                                                                        \
            if (++fails <= 40) {                                                                                           \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                           \
                std::printf(__VA_ARGS__);                                                                                  \
                std::puts("");                                                                                             \
            }                                                                                                              \
        }                                                                                                                  \
    } while (0)

static uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
static float fl(uint32_t u) { return std::bit_cast<float>(u); }
struct Fnv { // FNV-1a 64
    uint64_t h = 0xcbf29ce484222325ull;
    void w32(uint32_t w) {
        for (int i = 0; i < 4; ++i) { h ^= (w >> (8 * i)) & 0xFFu; h *= 0x100000001B3ull; }
    }
};
static const float QNAN = std::numeric_limits<float>::quiet_NaN();
static const float PINF = std::numeric_limits<float>::infinity();
static const float NINF = -std::numeric_limits<float>::infinity();

constexpr int SGL = 16, PERL = 8, NEX = 128, NUX = 8, MAXT = 8, TSX = 16;
static_assert(rgo::SGL == SGL && rgo::PER == PERL && rgo::NE == NEX && rgo::NU == NUX && rgo::MAXTOK == MAXT &&
                  rgo::TS == TSX && rgo::WG == 128 && rgo::KMAX == 64 && ro::NONE == 128,
              "rgo constants");

// ---- models of the card's sub-group float max (both kernels always use the same one) ----
enum { MX_LT, MX_GT, MX_NUM_A, MX_NUM_B, MX_PROP, MX_N };
static const char *const MX_NAME[MX_N] = {"a<b?b:a", "a>b?a:b", "maxNum(a on tie)", "maxNum(b on tie)", "NaN-propagating"};
static float fmax_model(int mm, float a, float b) {
    const bool na = a != a, nb = b != b;
    switch (mm) {
    case MX_LT: return a < b ? b : a;
    case MX_GT: return a > b ? a : b;
    case MX_NUM_A: return na ? b : nb ? a : (a < b ? b : a);
    case MX_NUM_B: return na ? b : nb ? a : (b < a ? a : b);
    default: return na ? a : nb ? b : (a < b ? b : a);
    }
}
enum { TR_PAIR, TR_LEFT, TR_RIGHT, TR_N };
static float reduce_max(int mm, int tree, const float *v) {
    if (tree == TR_LEFT) { float m = v[0]; for (int l = 1; l < SGL; ++l) m = fmax_model(mm, m, v[l]); return m; }
    if (tree == TR_RIGHT) { float m = v[SGL - 1]; for (int l = SGL - 2; l >= 0; --l) m = fmax_model(mm, m, v[l]); return m; }
    float t[SGL];
    std::copy(v, v + SGL, t);
    for (int w = SGL; w > 1; w /= 2)
        for (int l = 0; l < w / 2; ++l) t[l] = fmax_model(mm, t[2 * l], t[2 * l + 1]);
    return t[0];
}
static int reduce_min(const int *v) { int m = v[0]; for (int l = 1; l < SGL; ++l) m = v[l] < m ? v[l] : m; return m; }
static int reduce_sum(const int *v) { int s = 0; for (int l = 0; l < SGL; ++l) s += v[l]; return s; }
static void inclusive_scan(const int *v, int *o) { int s = 0; for (int l = 0; l < SGL; ++l) { s += v[l]; o[l] = s; } }

// one token's expert-indexed selection scores and probabilities (what both kernels compute from logits / bias with the
// same expressions: p = 1 / (1 + exp(-logit)), sel = bias ? p + bias : p; host std::exp here for both)
struct Tok {
    float sel[NEX], p[NEX];
};
static Tok make_tok(const float *logits, const float *bias) {
    Tok t;
    for (int e = 0; e < NEX; ++e) {
        t.p[e] = 1.0f / (1.0f + std::exp(-logits[e]));
        t.sel[e] = bias ? t.p[e] + bias[e] : t.p[e];
    }
    return t;
}

// ---- the output arena: every array between guard words; untouched words keep a distinct poison ----
constexpr size_t GUARD = 3;
enum { A_IDS, A_WTS, A_COUNT, A_EXP, A_OFF, A_SLOTS, A_ECOUNT, A_NTILES, A_TEXP, A_TS0, A_TN, A_SLOC, A_N };
static const char *const A_NAME[A_N] = {"ids", "weights", "count", "exp", "off", "slots", "ecount", "ntiles",
                                        "tile_exp", "tile_s0", "tile_n", "sloc"};
struct Layout {
    int ne = 0, nu = 0, ntok = 0, K = 0;
    bool sloc = false;
    size_t base[A_N] = {}, n[A_N] = {}, total = 0;
};
static Layout make_layout(int ne, int nu, int ntok, bool sloc) {
    Layout L;
    L.ne = ne; L.nu = nu; L.ntok = ntok; L.K = ntok * nu; L.sloc = sloc;
    const size_t K = (size_t)L.K, T = (size_t)ne + K / TSX;
    const size_t n[A_N] = {K, K, 1, (size_t)ne, (size_t)ne + 1, K, (size_t)ne, 1, T, T, T, sloc ? K : 0};
    size_t at = GUARD;
    for (int a = 0; a < A_N; ++a) { L.base[a] = at; L.n[a] = n[a]; at += n[a] + GUARD; }
    L.total = at;
    return L;
}
struct Arena {
    const Layout *L = nullptr;
    std::vector<uint32_t> w;
    std::vector<uint8_t> nw; // writes per word in this launch
    long bad_index = 0;      // writes outside their array
    explicit Arena(const Layout &lay) : L(&lay), w(lay.total), nw(lay.total, 0) {
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0x7fa00000u | (uint32_t)((i * 2654435761u) & 0xFFFFFu); // NaN-like poison
    }
    void put(int a, long idx, uint32_t v) {
        if (idx < 0 || (size_t)idx >= L->n[a]) {
            ++bad_index;
            if (idx < 0 || (size_t)idx >= L->n[a] + GUARD) return; // (the comparison still sees a guard write)
        }
        const size_t at = L->base[a] + (size_t)idx;
        w[at] = v;
        if (nw[at] < 255) ++nw[at];
    }
    void puti(int a, long idx, int v) { put(a, idx, (uint32_t)v); }
    void putf(int a, long idx, float v) { put(a, idx, bits(v)); }
    long races() const { long r = 0; for (uint8_t c : nw) r += c > 1; return r; }
    int32_t geti(int a, long idx) const { return (int32_t)w[L->base[a] + (size_t)idx]; }
};
// first differing word: array name and index (or "guard")
static std::string first_diff(const Arena &x, const Arena &y) {
    for (size_t i = 0; i < x.w.size(); ++i) {
        if (x.w[i] == y.w[i]) continue;
        for (int a = 0; a < A_N; ++a)
            if (i >= x.L->base[a] && i < x.L->base[a] + x.L->n[a]) {
                char b[160];
                std::snprintf(b, sizeof b, "%s[%zu]: 0x%08x vs 0x%08x", A_NAME[a], i - x.L->base[a], x.w[i], y.w[i]);
                return b;
            }
        char b[96];
        std::snprintf(b, sizeof b, "guard word %zu: 0x%08x vs 0x%08x", i, x.w[i], y.w[i]);
        return b;
    }
    return "";
}

// =====================================================================================================================
// the incumbent: moe_group.hpp moe_route_group, line for line (general ne / nu; 16 explicit lanes per sub-group)
// =====================================================================================================================
static void run_incumbent(const Tok *toks, int ne, int nu, float wscale, int ntok, int mm, int tree, Arena &A) {
    const int K = ntok * nu;
    int32_t selected[MAXT * 8];
    for (int i = 0; i < MAXT * 8; ++i) selected[i] = (int32_t)0x5e1ec7edu; // local memory: never read past K
    for (int t = 0; t < MAXT; ++t) {
        if (!(t < ntok)) continue;
        float p[SGL][PERL], sel[SGL][PERL];
        for (int lane = 0; lane < SGL; ++lane)
            for (int u = 0; u < PERL; ++u) {
                const int e = lane + SGL * u;
                p[lane][u] = 0.0f; sel[lane][u] = NINF;
                if (e < ne) { p[lane][u] = toks[t].p[e]; sel[lane][u] = toks[t].sel[e]; }
            }
        int pick[16];
        for (int k = 0; k < nu; ++k) {
            float lm[SGL];
            int le[SGL], cand[SGL];
            for (int lane = 0; lane < SGL; ++lane) {
                lm[lane] = sel[lane][0];
                int lu = 0;
                for (int u = 1; u < PERL; ++u) if (sel[lane][u] > lm[lane]) { lm[lane] = sel[lane][u]; lu = u; }
                le[lane] = lane + SGL * lu;
            }
            const float m = reduce_max(mm, tree, lm);
            for (int lane = 0; lane < SGL; ++lane) cand[lane] = (le[lane] < ne && lm[lane] == m) ? le[lane] : PERL * SGL;
            const int b = reduce_min(cand);
            for (int lane = 0; lane < SGL; ++lane)
                for (int u = 0; u < PERL; ++u) if (lane + SGL * u == b) sel[lane][u] = NINF;
            pick[k] = b;
        }
        float w[16];
        for (int k = 0; k < nu; ++k) {
            const int b = pick[k], bu = b / SGL;
            float pv[SGL];
            for (int lane = 0; lane < SGL; ++lane) {
                pv[lane] = p[lane][0];
                for (int u = 1; u < PERL; ++u) if (u == bu) pv[lane] = p[lane][u];
            }
            w[k] = pv[b % SGL]; // select_from_group(sg, pv, b % SG)
        }
        float s = 0.0f; // lane 0
        for (int k = 0; k < nu; ++k) {
            A.puti(A_IDS, (long)t * nu + k, pick[k]);
            selected[t * nu + k] = pick[k];
            s += w[k];
        }
        s = s * 1.0f + 1e-20f;
        for (int k = 0; k < nu; ++k) A.putf(A_WTS, (long)t * nu + k, (w[k] / s) * wscale);
    }
    // group_barrier 1
    uint64_t mask[128];
    int cnt[128], act[128], ntl[128], scan[128], sums[MAXT];
    for (int t = 0; t < MAXT; ++t) {
        int mine[SGL];
        for (int lane = 0; lane < SGL; ++lane) {
            const int e = t * SGL + lane;
            uint64_t m = 0;
            if (e < ne)
                for (int s = 0; s < K; ++s)
                    if (selected[s] == e) m |= uint64_t{1} << s;
            mask[e] = m;
            cnt[e] = std::popcount(m);
            if (e < ne) A.puti(A_ECOUNT, e, cnt[e]);
            act[e] = cnt[e] > 0 ? 1 : 0;
            ntl[e] = (cnt[e] + TSX - 1) / TSX;
            mine[lane] = act[e] | (cnt[e] << 7) | (ntl[e] << 14);
        }
        inclusive_scan(mine, scan + t * SGL);
        sums[t] = scan[t * SGL + SGL - 1]; // lane SG - 1
    }
    // group_barrier 2
    for (int e = 0; e < 128; ++e) {
        const int t = e / SGL, lane = e % SGL;
        int prefix = scan[e];
        for (int j = 0; j < t; ++j) prefix += sums[j];
        const int a = (prefix & 127) - act[e], start = ((prefix >> 7) & 127) - cnt[e], t0 = ((prefix >> 14) & 127) - ntl[e];
        if (t == MAXT - 1 && lane == SGL - 1) {
            const int total_active = prefix & 127;
            A.puti(A_COUNT, 0, total_active);
            A.puti(A_OFF, total_active, K);
            A.puti(A_NTILES, 0, (prefix >> 14) & 127);
        }
        if (!cnt[e]) continue;
        A.puti(A_EXP, a, e);
        A.puti(A_OFF, a, start);
        for (int tile = 0; tile < ntl[e]; ++tile) {
            A.puti(A_TEXP, t0 + tile, e);
            A.puti(A_TS0, t0 + tile, start + tile * TSX);
            A.puti(A_TN, t0 + tile, std::min(TSX, cnt[e] - tile * TSX));
        }
        uint64_t m = mask[e];
        int r = 0;
        while (m) {
            const int s = std::countr_zero(m);
            A.puti(A_SLOTS, start + r, s);
            if (A.L->sloc) A.puti(A_SLOC, s, ((t0 + (r >> 4)) << 4) | (r & 15));
            ++r;
            m &= m - 1;
        }
    }
}

// =====================================================================================================================
// the arms: rgo::route_group_arm<A>'s kernel, sub-groups and lanes explicit, the header's functions (ne 128, nu 8)
// =====================================================================================================================
enum Mut {
    MU_NONE = 0,
    MU_MASK_TIES,      // pick bits on every lane whose head equals m (not only the popping lane)
    MU_MASK_TRANSPOSE, // pick words written [token][expert] but read [expert][token]
    MU_MASK_IDLE,      // sub-groups t >= ntok do not clear their bytes (stale bytes of an earlier launch stay)
    MU_PREFIX_OWN,     // arm 2: the lower-block sum includes the own block
    MU_PREFIX_NONE,    // arm 2: no lower-block sum (scan only)
    MU_PACKED_NOTILE,  // arm 2: the lower blocks' packed fields without the tile count
    MU_SUM_DESC,       // lanes 0-7: weight sum in descending order
    MU_ID_SHIFT,       // lane k stores pick k + 1 (mod 8)
    MU_SEL_REVERSE,    // arm 1: selected[t * 8 + k] = pick 7 - k
    MU_WSRC_LATE,      // the weight source read after the pop
    MU_POP_ALL,        // every lane whose head equals m pops
    MU_NONE_SRC,       // b = 128: the weight from the head's p, not lane 0's p[0]
    MU_SLOC_TILE,      // sloc tile index t0 + r instead of t0 + r / 16
    MU_OFF_MATCHED,    // off[A] = matched slots instead of K
    MU_ECOUNT_ACTIVE,  // ecount written only for active experts
    MU_N
};
static const char *const MU_NAME[MU_N] = {"none", "pick bits on tied lanes", "transposed pick words", "idle sub-groups keep stale bytes",
                                          "prefix includes own block", "prefix without lower blocks", "lower packed without tiles",
                                          "weight sum descending", "id lane shift", "selected[] reversed", "weight source after pop",
                                          "every tied lane pops", "b = 128 takes the head's p", "sloc tile index t0 + r",
                                          "off[A] = matched slots", "ecount only for active experts"};
// the arms a mutant applies to (bit a: arm a)
static int mut_arms(int mut) {
    switch (mut) {
    case MU_MASK_TIES: case MU_MASK_TRANSPOSE: case MU_MASK_IDLE: return 0b1100;
    case MU_PREFIX_OWN: case MU_PREFIX_NONE: case MU_PACKED_NOTILE: return 0b0100;
    case MU_SEL_REVERSE: return 0b0010;
    default: return 0b1110;
    }
}

// the kernel's pick bytes: local_accessor<uint8_t, 1>(128 * 8), byte t of expert e at rgo::mask_at(e, t)
constexpr int NBYTES = rgo::NE * rgo::MAXTOK;
static_assert(NBYTES == 1024, "pick bytes");
using PickBytes = std::array<uint8_t, NBYTES>;
// local memory left by an earlier launch (MU_MASK_IDLE: what idle sub-groups would leave in place)
static PickBytes stale_bytes() {
    PickBytes b{};
    for (int i = 0; i < NBYTES; ++i) b[(size_t)i] = (uint8_t)((i * 37 + 11) & 0xFF);
    return b;
}

struct OptStats { long word_bytes_bad = 0; };
static void run_arm(int arm, int mut, const Tok *toks, float wscale, int ntok, int mm, int tree, Arena &A, OptStats &st) {
    const int K = ntok * NUX;
    const bool SEL = arm == 1, MW = arm != 1, BAR2 = arm != 2;
    int32_t selected[rgo::KMAX];
    for (int i = 0; i < rgo::KMAX; ++i) selected[i] = (int32_t)0x5e1ec7edu;
    PickBytes wbytes = stale_bytes(); // the kernel's bytes accessor
    std::array<uint8_t, NBYTES> wcount{};
    for (int t = 0; t < MAXT; ++t) {
        uint32_t mlo[SGL] = {}, mhi[SGL] = {};
        if (t < ntok) {
            ro::LaneQ q[SGL];
            float p0[SGL];
            for (int lane = 0; lane < SGL; ++lane) {
                float sel[PERL], p[PERL];
                for (int u = 0; u < PERL; ++u) { sel[u] = toks[t].sel[lane + SGL * u]; p[u] = toks[t].p[lane + SGL * u]; }
                ro::build(q[lane], sel, p, lane);
                p0[lane] = p[0];
            }
            float w[NUX];
            int mine[SGL] = {};
            int pick[NUX];
            for (int k = 0; k < NUX; ++k) {
                float lm[SGL];
                int le[SGL], cand[SGL];
                for (int lane = 0; lane < SGL; ++lane) { lm[lane] = ro::head_v(q[lane]); le[lane] = ro::head_e(q[lane], lane); }
                const float m = reduce_max(mm, tree, lm);
                for (int lane = 0; lane < SGL; ++lane) cand[lane] = lm[lane] == m ? le[lane] : ro::NONE;
                const int b = reduce_min(cand);
                float src[SGL];
                for (int lane = 0; lane < SGL; ++lane)
                    src[lane] = mut == MU_NONE_SRC ? ro::head_p(q[lane], p0[lane]) : ro::wsrc(q[lane], b, p0[lane]);
                if (mut != MU_WSRC_LATE) w[k] = src[b % SGL];
                for (int lane = 0; lane < SGL; ++lane) {
                    const bool win = mut == MU_POP_ALL ? lm[lane] == m : le[lane] == b;
                    ro::pop(q[lane], win);
                    mine[lane] = lane == k ? b : mine[lane];
                    if (MW) rgo::mask_add(mlo[lane], mhi[lane], mut == MU_MASK_TIES ? lm[lane] == m : win, b, k);
                }
                if (mut == MU_WSRC_LATE) {
                    for (int lane = 0; lane < SGL; ++lane) src[lane] = ro::wsrc(q[lane], b, p0[lane]);
                    w[k] = src[b % SGL];
                }
                pick[k] = b;
            }
            for (int lane = 0; lane < NUX; ++lane) { // lanes 0-7, each its own sum
                float s;
                if (mut == MU_SUM_DESC) {
                    s = 0.0f;
                    for (int k = NUX - 1; k >= 0; --k) s += w[k];
                    s = s * 1.0f + 1e-20f;
                } else {
                    s = ro::wsum(w);
                }
                float wm = 0.0f;
                for (int k = 0; k < NUX; ++k) wm = lane == k ? w[k] : wm;
                const int id = mut == MU_ID_SHIFT ? pick[(lane + 1) % NUX] : mine[lane];
                A.puti(A_IDS, (long)t * NUX + lane, id);
                A.putf(A_WTS, (long)t * NUX + lane, ro::wnorm(wm, s, wscale));
                if (SEL) selected[t * NUX + lane] = mut == MU_SEL_REVERSE ? pick[NUX - 1 - lane] : mine[lane];
            }
        }
        if (MW && !(mut == MU_MASK_IDLE && t >= ntok))
            for (int lane = 0; lane < SGL; ++lane)
                for (int u = 0; u < PERL; ++u) {
                    const int e = lane + SGL * u;
                    const int at = mut == MU_MASK_TRANSPOSE ? t * 128 + e : rgo::mask_at(e, t);
                    wbytes[(size_t)at] = (uint8_t)rgo::mask_byte(mlo[lane], mhi[lane], u);
                    ++wcount[(size_t)at];
                }
    }
    // group_barrier 1
    if (MW && mut == MU_NONE)
        for (int i = 0; i < NBYTES; ++i) st.word_bytes_bad += wcount[(size_t)i] != 1; // every byte written exactly once
    // (after barrier 1 nothing writes wbytes: the reads below see what the kernel's reads see)
    uint64_t mask[128];
    int cnt[128], act[128], ntl[128], scan[128], sums[MAXT];
    for (int t = 0; t < MAXT; ++t) {
        int mine[SGL];
        for (int lane = 0; lane < SGL; ++lane) {
            const int e = t * SGL + lane;
            uint64_t m = 0;
            if (SEL) {
                for (int s = 0; s < K; ++s)
                    if (selected[s] == e) m |= uint64_t{1} << s;
            } else {
                m = rgo::mask_word(wbytes, e); // the kernel's assembly of expert e's 8 pick bytes
            }
            mask[e] = m;
            cnt[e] = std::popcount(m);
            if (!(mut == MU_ECOUNT_ACTIVE && cnt[e] == 0)) A.puti(A_ECOUNT, e, cnt[e]);
            act[e] = cnt[e] > 0 ? 1 : 0;
            ntl[e] = (cnt[e] + rgo::TS - 1) / rgo::TS;
            mine[lane] = act[e] | (cnt[e] << 7) | (ntl[e] << 14);
        }
        inclusive_scan(mine, scan + t * SGL);
        if (BAR2) sums[t] = scan[t * SGL + SGL - 1];
    }
    // arm 2: the lower blocks' totals from the words (computed before any barrier-2 equivalent; there is none)
    int below_total[MAXT] = {};
    if (!BAR2)
        for (int t = 0; t < MAXT; ++t) {
            int below[SGL];
            for (int lane = 0; lane < SGL; ++lane) {
                below[lane] = 0;
                for (int j = 0; j < MAXT - 1; ++j) {
                    const int cj = std::popcount(rgo::mask_word(wbytes, j * SGL + lane));
                    const bool use = mut == MU_PREFIX_OWN ? j <= t : mut == MU_PREFIX_NONE ? false : j < t;
                    const int pk = mut == MU_PACKED_NOTILE ? ((cj > 0 ? 1 : 0) | (cj << 7)) : rgo::packed(cj);
                    below[lane] += use ? pk : 0;
                }
                if (mut == MU_PREFIX_OWN && t == MAXT - 1) below[lane] += rgo::packed(cnt[t * SGL + lane]); // (j < 7 loop)
            }
            below_total[t] = reduce_sum(below);
        }
    // (arms 1, 3: group_barrier 2)
    for (int e = 0; e < 128; ++e) {
        const int t = e / SGL, lane = e % SGL;
        int prefix = scan[e];
        if (BAR2) for (int j = 0; j < t; ++j) prefix += sums[j];
        else prefix += below_total[t];
        const int a = (prefix & 127) - act[e], start = ((prefix >> 7) & 127) - cnt[e], t0 = ((prefix >> 14) & 127) - ntl[e];
        if (t == MAXT - 1 && lane == SGL - 1) {
            const int total_active = prefix & 127;
            A.puti(A_COUNT, 0, total_active);
            int matched = 0;
            for (int f = 0; f < 128; ++f) matched += cnt[f];
            A.puti(A_OFF, total_active, mut == MU_OFF_MATCHED ? matched : K);
            A.puti(A_NTILES, 0, (prefix >> 14) & 127);
        }
        if (!cnt[e]) continue;
        A.puti(A_EXP, a, e);
        A.puti(A_OFF, a, start);
        for (int tile = 0; tile < ntl[e]; ++tile) {
            A.puti(A_TEXP, t0 + tile, e);
            A.puti(A_TS0, t0 + tile, start + tile * rgo::TS);
            A.puti(A_TN, t0 + tile, std::min(rgo::TS, cnt[e] - tile * rgo::TS));
        }
        uint64_t m = mask[e];
        int r = 0;
        while (m) {
            const int s = std::countr_zero(m);
            A.puti(A_SLOTS, start + r, s);
            if (A.L->sloc) A.puti(A_SLOC, s, mut == MU_SLOC_TILE ? ((t0 + r) << 4) | (r & 15) : ((t0 + (r >> 4)) << 4) | (r & 15));
            ++r;
            m &= m - 1;
        }
    }
}

// =====================================================================================================================
// G1 / G2: shapes and validation
// =====================================================================================================================
static bool incumbent_throws(int ne, int nu, int ntok) { // moe_route_group's condition, copied
    constexpr int PER = 8, SG = 16, MAXTOK = 8, MAXPICK = 8;
    return ne <= 0 || ne > PER * SG || nu <= 0 || nu > MAXPICK || nu > ne || ntok < 2 || ntok > MAXTOK;
}
static void test_shapes() {
    long n = 0, accepted = 0, arms = 0;
    alignas(16) static float lg[32 * 129];
    alignas(16) static int32_t buf[16][600];
    const rgo::GroupPtrs gp{buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], buf[8], buf[9], buf[10], buf[11]};
    rgo::BufCaps cap; // the arrays' real capacities (bias null)
    cap.logits = 32 * 129;
    cap.ids = cap.weights = cap.count = cap.exp = cap.off = cap.slots = cap.ecount = cap.ntiles = cap.tile_exp = cap.tile_s0 =
        cap.tile_n = cap.sloc = 600;
    for (int ne : {-1, 0, 1, 7, 8, 9, 64, 127, 128, 129, 256})
        for (int nu : {-1, 0, 1, 2, 7, 8, 9, 16})
            for (int ntok : {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32}) {
                const rgo::Check c = rgo::launch_check(lg, nullptr, ne, nu, ntok, buf[0], (const float *)buf[1], gp, cap);
                const bool rej = incumbent_throws(ne, nu, ntok);
                CHECK(rgo::incumbent_domain(ne, nu, ntok) == !rej, "domain ne=%d nu=%d ntok=%d", ne, nu, ntok);
                CHECK((c.what != nullptr) == rej, "launch_check ne=%d nu=%d ntok=%d: %s", ne, nu, ntok, rgo::check_text(c).c_str());
                if (rej) CHECK(c.what && !std::strcmp(c.what, rgo::DOMAIN_MSG), "domain message ne=%d nu=%d ntok=%d", ne, nu, ntok);
                accepted += !rej;
                arms += !rej && rgo::arm_shape(ne, nu);
                ++n;
            }
    CHECK(arms == 7, "arms run for exactly ne 128 / nu 8 / ntok 2..8 (%ld)", arms);
    for (int m : {1, 16, 32})
        CHECK(incumbent_throws(128, 8, m) && rgo::launch_check(lg, nullptr, 128, 8, m, buf[0], (const float *)buf[1], gp, cap).what,
              "M = %d must be rejected by both", m);
    std::printf("G1 shapes: %ld (ne, nu, ntok) points, %ld accepted (== moe_route_group's), arms on %ld (128 / 8 / 2..8); "
                "M = 1, 16, 32 rejected by both\n", n, accepted, arms);
}
// the test's own extents of one launch, as capacities (Layout: this file's arena arrays; logits ntok x ne; bias ne)
static rgo::BufCaps fit_caps(int ne, int nu, int ntok) {
    const Layout L = make_layout(ne, nu, ntok, true);
    rgo::BufCaps c;
    c.logits = (size_t)ntok * (size_t)ne; c.bias = (size_t)ne;
    c.ids = L.n[A_IDS]; c.weights = L.n[A_WTS]; c.count = L.n[A_COUNT]; c.exp = L.n[A_EXP]; c.off = L.n[A_OFF];
    c.slots = L.n[A_SLOTS]; c.ecount = L.n[A_ECOUNT]; c.ntiles = L.n[A_NTILES]; c.tile_exp = L.n[A_TEXP];
    c.tile_s0 = L.n[A_TS0]; c.tile_n = L.n[A_TN]; c.sloc = L.n[A_SLOC];
    return c;
}
// BufCaps members in launch_check's order, with the names it reports
static size_t rgo::BufCaps::*const CAP_MEM[14] = {&rgo::BufCaps::logits, &rgo::BufCaps::bias, &rgo::BufCaps::ids,
                                                  &rgo::BufCaps::weights, &rgo::BufCaps::count, &rgo::BufCaps::exp,
                                                  &rgo::BufCaps::off, &rgo::BufCaps::slots, &rgo::BufCaps::ecount,
                                                  &rgo::BufCaps::ntiles, &rgo::BufCaps::tile_exp, &rgo::BufCaps::tile_s0,
                                                  &rgo::BufCaps::tile_n, &rgo::BufCaps::sloc};
static const char *const CAP_NAME[14] = {"logits", "bias", "ids", "weights", "count", "exp", "off", "slots", "ecount",
                                         "ntiles", "tile_exp", "tile_s0", "tile_n", "sloc"};

static void test_validation() {
    constexpr int ne = 128, nu = 8, ntok = 8, K = 64, T = ne + K / 16;
    alignas(64) static float logits[ntok * ne], bias[ne], wts[K];
    alignas(64) static int32_t ids[K], count[1], exp_[ne], off[ne + 1], slots[K], ecount[ne], ntiles[1], te[T], ts[T], tn[T], sloc[K];
    const rgo::GroupPtrs good{count, exp_, off, slots, ecount, ntiles, te, ts, tn, sloc};
    const rgo::BufCaps fit = fit_caps(ne, nu, ntok); // == the arrays above, exactly
    CHECK(fit.logits == ntok * ne && fit.tile_n == (size_t)T && fit.off == ne + 1 && fit.sloc == K, "fit_caps");
    CHECK(!rgo::launch_check(logits, bias, ne, nu, ntok, ids, wts, good, fit).what, "valid set refused: %s",
          rgo::check_text(rgo::launch_check(logits, bias, ne, nu, ntok, ids, wts, good, fit)).c_str());
    rgo::GroupPtrs nos = good; nos.sloc = nullptr;
    rgo::BufCaps fit0 = fit; fit0.bias = 0; fit0.sloc = 0; // null optional buffers need no capacity
    CHECK(!rgo::launch_check(logits, nullptr, ne, nu, ntok, ids, wts, nos, fit0).what, "null bias / sloc refused");
    CHECK(!rgo::launch_check(logits, logits, ne, nu, ntok, ids, wts, good, fit).what, "bias inside logits (inputs only) refused");
    long n = 0;
    // every required pointer null
    CHECK(rgo::launch_check(nullptr, bias, ne, nu, ntok, ids, wts, good, fit).what, "null logits accepted"); ++n;
    CHECK(rgo::launch_check(logits, bias, ne, nu, ntok, nullptr, wts, good, fit).what, "null ids accepted"); ++n;
    CHECK(rgo::launch_check(logits, bias, ne, nu, ntok, ids, nullptr, good, fit).what, "null weights accepted"); ++n;
    const void *rgo::GroupPtrs::*mem[] = {&rgo::GroupPtrs::count, &rgo::GroupPtrs::exp, &rgo::GroupPtrs::off, &rgo::GroupPtrs::slots,
                                          &rgo::GroupPtrs::ecount, &rgo::GroupPtrs::ntiles, &rgo::GroupPtrs::tile_exp,
                                          &rgo::GroupPtrs::tile_s0, &rgo::GroupPtrs::tile_n};
    for (auto m : mem) {
        rgo::GroupPtrs g = good; g.*m = nullptr;
        CHECK(rgo::launch_check(logits, bias, ne, nu, ntok, ids, wts, g, fit).what, "a null MoeGroups member accepted"); ++n;
        g = good; g.*m = (const char *)(good.*m) + 2;
        CHECK(rgo::launch_check(logits, bias, ne, nu, ntok, ids, wts, g, fit).what, "a misaligned MoeGroups member accepted"); ++n;
    }
    CHECK(rgo::launch_check((const float *)((const char *)logits + 1), bias, ne, nu, ntok, ids, wts, good, fit).what, "misaligned logits"); ++n;
    CHECK(rgo::launch_check(logits, (const float *)((const char *)bias + 2), ne, nu, ntok, ids, wts, good, fit).what, "misaligned bias"); ++n;
    {   // a range that wraps the address space (never dereferenced)
        const float *top = (const float *)(UINTPTR_MAX - 63);
        CHECK(rgo::launch_check(top, bias, ne, nu, ntok, ids, wts, good, fit).what, "wrapping logits accepted"); ++n;
    }
    // every overlapping pair (each buffer moved onto each other one's first word) that involves an output; the
    // capacities stay exact fit, so the overlap check is the one that must refuse
    struct P { const char *name; const void *p; bool out; };
    const P all[] = {{"logits", logits, false}, {"bias", bias, false}, {"ids", ids, true}, {"weights", wts, true},
                     {"count", count, true}, {"exp", exp_, true}, {"off", off, true}, {"slots", slots, true},
                     {"ecount", ecount, true}, {"ntiles", ntiles, true}, {"tile_exp", te, true}, {"tile_s0", ts, true},
                     {"tile_n", tn, true}, {"sloc", sloc, true}};
    long pairs = 0;
    for (size_t i = 0; i < 14; ++i)
        for (size_t j = 0; j < 14; ++j) {
            if (i == j || (!all[i].out && !all[j].out)) continue;
            const void *v[14];
            for (size_t k = 0; k < 14; ++k) v[k] = all[k].p;
            v[i] = v[j]; // buffer i starts where buffer j starts
            const rgo::GroupPtrs g{v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13]};
            const rgo::Check c = rgo::launch_check((const float *)v[0], (const float *)v[1], ne, nu, ntok, (const int32_t *)v[2],
                                                   (const float *)v[3], g, fit);
            CHECK(c.what && !std::strcmp(c.what, "overlapping buffers"), "overlap %s onto %s not refused (%s)", all[i].name, all[j].name,
                  rgo::check_text(c).c_str());
            ++pairs;
        }
    // adjacent (touching, not overlapping) buffers are fine: ids directly after logits' last word
    {
        alignas(64) static int32_t arena[ntok * ne + K];
        const rgo::Check c = rgo::launch_check((const float *)arena, nullptr, ne, nu, ntok, arena + ntok * ne, wts, nos, fit0);
        CHECK(!c.what, "touching buffers refused: %s", rgo::check_text(c).c_str());
        const rgo::Check d = rgo::launch_check((const float *)arena, nullptr, ne, nu, ntok, arena + ntok * ne - 1, wts, nos, fit0);
        CHECK(d.what, "a one-word overlap accepted");
    }
    std::printf("G2 validation: %ld null / misaligned / wrapping cases and %ld overlapping pairs refused; optional and touching "
                "buffers accepted\n", n, pairs);
}

// G2c: capacities against the test's own extents, for the arm shapes and every moe_route_group fallback shape
static bool short_ok(const rgo::Check &c, const char *name, size_t have, size_t need) {
    return c.what && !std::strcmp(c.what, rgo::SHORT_MSG) && c.a && !std::strcmp(c.a, name) && !c.b && c.have == have && c.need == need;
}
static void test_capacity() {
    alignas(64) static float logits[8 * 128], bias[128], wts[64];
    alignas(64) static int32_t ids[64], count[1], exp_[128], off[129], slots[64], ecount[128], ntiles[1], te[132], ts[132], tn[132],
        sloc[64];
    const rgo::GroupPtrs g{count, exp_, off, slots, ecount, ntiles, te, ts, tn, sloc};
    rgo::GroupPtrs gn = g; gn.sloc = nullptr;
    long shapes = 0, fallback = 0, shorts = 0;
    for (int ne : {1, 2, 7, 8, 9, 16, 63, 64, 100, 127, 128})
        for (int nu = 1; nu <= 8 && nu <= ne; ++nu)
            for (int ntok = 2; ntok <= MAXT; ++ntok) {
                const rgo::BufCaps fit = fit_caps(ne, nu, ntok);
                const rgo::Check c = rgo::launch_check(logits, bias, ne, nu, ntok, ids, wts, g, fit);
                CHECK(!c.what, "exact fit refused ne=%d nu=%d ntok=%d: %s", ne, nu, ntok, rgo::check_text(c).c_str());
                rgo::BufCaps fit0 = fit; fit0.bias = 0; fit0.sloc = 0;
                const rgo::Check c0 = rgo::launch_check(logits, nullptr, ne, nu, ntok, ids, wts, gn, fit0);
                CHECK(!c0.what, "null bias / sloc with capacity 0 refused ne=%d nu=%d ntok=%d: %s", ne, nu, ntok, rgo::check_text(c0).c_str());
                for (int i = 0; i < 14; ++i) {
                    const size_t want = fit.*CAP_MEM[i];
                    rgo::BufCaps s1 = fit; s1.*CAP_MEM[i] = want - 1; // one word short
                    const rgo::Check d = rgo::launch_check(logits, bias, ne, nu, ntok, ids, wts, g, s1);
                    CHECK(short_ok(d, CAP_NAME[i], want - 1, want), "%s one word short accepted ne=%d nu=%d ntok=%d: %s", CAP_NAME[i], ne,
                          nu, ntok, rgo::check_text(d).c_str());
                    rgo::BufCaps s0 = fit; s0.*CAP_MEM[i] = 0; // nothing (e.g. a pointer outside every allocation)
                    const rgo::Check z = rgo::launch_check(logits, bias, ne, nu, ntok, ids, wts, g, s0);
                    CHECK(short_ok(z, CAP_NAME[i], 0, want), "%s with capacity 0 accepted ne=%d nu=%d ntok=%d", CAP_NAME[i], ne, nu, ntok);
                    shorts += 2;
                }
                ++shapes;
                fallback += !rgo::arm_shape(ne, nu);
            }
    // interior pointers: every buffer carved out of one pool, back to back, buffer `last` at the end; caps_in gives each
    // the rest of the pool. Exact pool accepted; the pool one word or one byte short refuses exactly the last buffer.
    long pools = 0;
    {
        constexpr int ne = 128, nu = 8, ntok = 8;
        const rgo::BufCaps fit = fit_caps(ne, nu, ntok);
        size_t total = 0;
        for (int i = 0; i < 14; ++i) total += fit.*CAP_MEM[i];
        std::vector<uint32_t> pool(total + 16);
        for (int last = 0; last < 14; ++last) {
            const void *p[14];
            size_t at = 0;
            for (int k = 0; k < 14; ++k) {
                const int i = k < last ? k : (k == 13 ? last : k + 1); // the order with `last` moved to the end
                p[i] = pool.data() + at;
                at += fit.*CAP_MEM[i];
            }
            CHECK(at == total, "pool layout");
            const rgo::GroupPtrs gp{p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13]};
            for (int cut : {0, 1, 4}) { // bytes missing at the pool's end
                const rgo::Extent ex[2] = {{logits, sizeof logits}, {pool.data(), total * 4 - (size_t)cut}};
                const rgo::BufCaps cap = rgo::caps_in(ex, 2, p[0], p[1], p[2], p[3], gp);
                size_t at2 = 0;
                bool rest_ok = true; // every buffer's capacity is the rest of the pool after it
                for (int k = 0; k < 14; ++k) {
                    const int i = k < last ? k : (k == 13 ? last : k + 1);
                    rest_ok = rest_ok && cap.*CAP_MEM[i] == (total * 4 - (size_t)cut - at2 * 4) / 4;
                    at2 += fit.*CAP_MEM[i];
                }
                CHECK(rest_ok, "caps_in: interior capacities (last %s, cut %d)", CAP_NAME[last], cut);
                const rgo::Check c = rgo::launch_check((const float *)p[0], (const float *)p[1], ne, nu, ntok, (const int32_t *)p[2],
                                                       (const float *)p[3], gp, cap);
                if (cut == 0) CHECK(!c.what, "exact pool refused (last %s): %s", CAP_NAME[last], rgo::check_text(c).c_str());
                else CHECK(short_ok(c, CAP_NAME[last], fit.*CAP_MEM[last] - 1, fit.*CAP_MEM[last]), "pool %d bytes short (last %s): %s", cut,
                           CAP_NAME[last], rgo::check_text(c).c_str());
                ++pools;
            }
        }
        // pointers outside every allocation, one past the end, before the start; null
        const rgo::Extent ex[1] = {{pool.data(), total * 4}};
        CHECK(rgo::words_in(ex, 1, pool.data()) == total, "words_in base");
        CHECK(rgo::words_in(ex, 1, pool.data() + total - 1) == 1, "words_in last word");
        CHECK(rgo::words_in(ex, 1, pool.data() + total) == 0, "words_in one past the end");
        CHECK(rgo::words_in(ex, 1, (const char *)pool.data() - 4) == 0, "words_in before the start");
        CHECK(rgo::words_in(ex, 1, logits) == 0, "words_in another allocation");
        CHECK(rgo::words_in(ex, 1, nullptr) == 0, "words_in null");
        CHECK(rgo::words_in(ex, 0, pool.data()) == 0, "words_in no allocations");
        const rgo::BufCaps cap = rgo::caps_in(ex, 1, logits, bias, ids, wts, g); // none of these is in the pool
        const rgo::Check c = rgo::launch_check(logits, bias, ne, nu, ntok, ids, wts, g, cap);
        CHECK(short_ok(c, "logits", 0, fit.logits), "buffers outside every allocation accepted: %s", rgo::check_text(c).c_str());
    }
    // the fallback's kernel (moe_route_group, the incumbent model) and the arms' shape: writes only inside exact-fit arrays
    long runs = 0;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int ne : {1, 2, 7, 9, 16, 64, 100, 127, 128})
        for (int nu = 1; nu <= 8 && nu <= ne; ++nu)
            for (int ntok = 2; ntok <= MAXT; ++ntok)
                for (int kind = 0; kind < 3; ++kind) { // random, all -Inf scores (expert 0 x K), all NaN (id 128)
                    std::vector<Tok> toks((size_t)ntok);
                    for (Tok &tk : toks)
                        for (int e = 0; e < NEX; ++e) {
                            tk.p[e] = 1.0f / (1.0f + std::exp(-nd(rng)));
                            tk.sel[e] = kind == 0 ? tk.p[e] : kind == 1 ? NINF : QNAN;
                        }
                    const Layout L = make_layout(ne, nu, ntok, true);
                    Arena A(L);
                    run_incumbent(toks.data(), ne, nu, 8.0f, ntok, MX_LT, TR_PAIR, A);
                    CHECK(A.bad_index == 0 && A.races() == 0, "incumbent ne=%d nu=%d ntok=%d kind %d: %ld writes past exact fit, %ld races", ne,
                          nu, ntok, kind, A.bad_index, A.races());
                    ++runs;
                }
    std::printf("G2c capacities: %ld shapes (%ld fallback) exact fit accepted, %ld one-word-short / empty buffers refused by name; "
                "%ld interior-pointer pools (exact accepted, 1 word / 1 byte short refused); %ld incumbent runs inside exact fit\n",
                shapes, fallback, shorts, pools, runs);
}

// =====================================================================================================================
// G3: lemmas
// =====================================================================================================================
static void test_lemmas() {
    long n = 0;
    for (int b = 0; b <= 128; ++b)
        for (int lane = 0; lane < SGL; ++lane)
            for (int k = 0; k < NUX; ++k)
                for (int t = 0; t < MAXT; ++t) {
                    const int le = b < 128 ? b : lane; // a lane whose head is b (when b is its expert)
                    const bool win = le == b && b % SGL == lane;
                    uint32_t lo = 0x00u, hi = 0x00u;
                    rgo::mask_add(lo, hi, win, b, k);
                    PickBytes by{};
                    for (int u = 0; u < PERL; ++u) by[(size_t)rgo::mask_at(lane + SGL * u, t)] = (uint8_t)rgo::mask_byte(lo, hi, u);
                    bool ok = true;
                    for (int e = 0; e < 128; ++e) {
                        const uint64_t want = (b < 128 && e == b && b % SGL == lane) ? uint64_t{1} << (8 * t + k) : 0;
                        ok = ok && rgo::mask_word(by, e) == want;
                    }
                    CHECK(ok, "mask lemma: b=%d lane=%d k=%d t=%d", b, lane, k, t);
                    ++n;
                }
    // accumulation over rounds: OR of distinct bits (one per round), any b sequence
    std::mt19937 rng(5);
    for (int it = 0; it < 20000; ++it) {
        const int lane = (int)(rng() % SGL);
        uint32_t lo = 0, hi = 0;
        uint64_t want[PERL] = {};
        for (int k = 0; k < NUX; ++k) {
            const int b = (int)(rng() % 129);
            const bool win = b < 128 && b % SGL == lane;
            rgo::mask_add(lo, hi, win, b, k);
            if (win) want[b / SGL] |= 1u << k;
        }
        bool ok = true;
        for (int u = 0; u < PERL; ++u) ok = ok && rgo::mask_byte(lo, hi, u) == want[u];
        CHECK(ok, "mask accumulation lane %d", lane);
        ++n;
    }
    // mask_word bit by bit: bit i of expert e's mask is bit i % 8 of byte element 8 e + i / 8 (and mask_at(e, t) = 8 e + t)
    for (int e = 0; e < 128; ++e)
        for (int t = 0; t < MAXT; ++t) CHECK(rgo::mask_at(e, t) == 8 * e + t, "mask_at(%d, %d)", e, t);
    for (int it = 0; it < 200; ++it) {
        PickBytes by{};
        for (uint8_t &x : by) x = (uint8_t)(it == 0 ? 0xFF : it == 1 ? 0x00 : rng() & 0xFF);
        bool ok = true;
        for (int e = 0; e < 128; ++e) {
            const uint64_t w = rgo::mask_word(by, e);
            for (int i = 0; i < 64; ++i) ok = ok && ((w >> i) & 1u) == ((by[(size_t)(8 * e + i / 8)] >> (i % 8)) & 1u);
        }
        CHECK(ok, "mask_word bits, pattern %d", it);
        ++n;
    }
    for (int c = 0; c <= 64; ++c) {
        const int active = c > 0 ? 1 : 0, nt = (c + 16 - 1) / 16;
        CHECK(rgo::packed(c) == (active | (c << 7) | (nt << 14)), "packed(%d)", c);
        ++n;
    }
    // the lane lemma inside this header's use: queue (head bits, expert, p) == the incumbent's scan after j own wins
    const float AL[6] = {QNAN, NINF, -1.0f, -0.0f, 0.0f, 1.0f};
    long lanes = 0;
    for (int code = 0; code < 1679616; ++code) { // 6^8
        float sel[PERL], p[PERL], s[PERL];
        int c = code;
        for (int u = 0; u < PERL; ++u) { sel[u] = AL[c % 6]; c /= 6; p[u] = 0.0625f * (float)(u + 1); }
        const int lane = code % SGL;
        std::copy(sel, sel + PERL, s);
        ro::LaneQ q;
        ro::build(q, sel, p, lane);
        bool ok = true;
        for (int j = 0; j < 9 && ok; ++j) {
            float lm = s[0];
            int lu = 0;
            for (int u = 1; u < PERL; ++u) if (s[u] > lm) { lm = s[u]; lu = u; }
            const float hv = ro::head_v(q);
            ok = bits(hv) == bits(lm) && (lm != lm || (ro::head_e(q, lane) == lane + SGL * lu && bits(ro::head_p(q, p[0])) == bits(p[lu])));
            if (lm != lm) break; // a stuck lane never wins
            s[lu] = NINF;
            ro::pop(q, true);
        }
        CHECK(ok, "lane lemma: code %d", code);
        ++lanes;
    }
    std::printf("G3 lemmas: %ld mask / packed placements exact; lane queue == incumbent scan on %ld lanes ({NaN,-Inf,-1,-0,+0,1}^8)\n",
                n, lanes);
}

// =====================================================================================================================
// G4 / G5: launches
// =====================================================================================================================
struct Case {
    std::vector<Tok> toks; // ntok tokens
    float wscale;
    const char *kind;
    bool exceptional;
};
static void add(std::vector<Case> &c, std::vector<Tok> toks, float ws, const char *kind, bool exc) {
    c.push_back(Case{std::move(toks), ws, kind, exc});
}
static std::vector<Case> make_corpus() {
    std::vector<Case> c;
    std::mt19937 rng(20261129);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    const float WS = 8.0f; // Inkling-2-Mini expert_weights_scale
    std::vector<float> bias_real(NEX);
    for (float &b : bias_real) b = -std::fabs(nd(rng)) * 0.12f + 0.01f; // the model's biases: [-0.98, 0.1], mostly small negative
    for (int M = 2; M <= MAXT; ++M) {
        std::vector<float> lg((size_t)M * NEX), bs(NEX);
        auto toks_of = [&](const float *bias) {
            std::vector<Tok> t((size_t)M);
            for (int i = 0; i < M; ++i) t[(size_t)i] = make_tok(lg.data() + (size_t)i * NEX, bias);
            return t;
        };
        // real-like: independent rows
        for (float sd : {0.5f, 1.0f, 2.0f, 4.0f, 8.0f})
            for (int r = 0; r < 40; ++r) {
                for (float &x : lg) x = nd(rng) * sd;
                add(c, toks_of(r % 7 ? bias_real.data() : nullptr), WS, "real", false);
            }
        // DSpark-like: the check's tokens share most of their route (a base row plus small per-token noise)
        for (float noise : {0.0f, 0.05f, 0.2f, 0.5f})
            for (int r = 0; r < 40; ++r) {
                std::vector<float> base(NEX);
                for (float &x : base) x = nd(rng) * 2.0f;
                for (int i = 0; i < M; ++i)
                    for (int e = 0; e < NEX; ++e) lg[(size_t)i * NEX + e] = base[e] + noise * nd(rng);
                add(c, toks_of(bias_real.data()), WS, "shared", false);
            }
        // tie-heavy: small alphabets
        for (int r = 0; r < 60; ++r) {
            const int na = 1 + (int)(rng() % 4);
            for (float &x : lg) x = (float)((int)(rng() % na) - 1);
            for (float &b : bs) b = (rng() % 3) ? 0.0f : 0.25f * (float)((int)(rng() % 3) - 1);
            add(c, toks_of(bs.data()), WS, "ties", true);
        }
        // all-same expert set (identical rows) and all-distinct experts (token i's top 8 = 8i..8i+7)
        for (float &x : lg) x = 0.0f;
        for (int i = 0; i < M; ++i)
            for (int e = 0; e < NEX; ++e) lg[(size_t)i * NEX + e] = (float)((e * 37) % 128) * 0.01f;
        add(c, toks_of(nullptr), WS, "all-same experts", true);
        for (int i = 0; i < M; ++i)
            for (int e = 0; e < NEX; ++e) lg[(size_t)i * NEX + e] = (e / 8 == i) ? 6.0f - 0.125f * (float)(e % 8) : -6.0f + 0.01f * (float)e;
        add(c, toks_of(nullptr), WS, "all-distinct experts", true);
        // all equal logits (ties everywhere: lowest experts first), signed zeros, +-Inf, NaN
        std::fill(lg.begin(), lg.end(), 0.25f);
        add(c, toks_of(nullptr), WS, "all equal", true);
        for (int i = 0; i < M; ++i)
            for (int e = 0; e < NEX; ++e) lg[(size_t)i * NEX + e] = (e + i) & 1 ? -0.0f : 0.0f;
        for (int e = 0; e < NEX; ++e) bs[e] = (e % 3 == 0) ? -0.0f : 0.0f;
        add(c, toks_of(bs.data()), WS, "signed zeros", true);
        for (int i = 0; i < M; ++i)
            for (int e = 0; e < NEX; ++e) {
                const int r = (e * 7 + i * 3) % 11;
                lg[(size_t)i * NEX + e] = r == 0 ? QNAN : r == 1 ? PINF : r == 2 ? NINF : (float)(e % 13) * 0.25f - 1.5f;
            }
        add(c, toks_of(nullptr), WS, "NaN / Inf logits", true);
        add(c, toks_of(bias_real.data()), WS, "NaN / Inf logits + bias", true);
        // all -Inf scores: every pick is expert 0 (K slots on one expert: up to 4 tiles)
        for (float &x : lg) x = nd(rng);
        std::fill(bs.begin(), bs.end(), NINF);
        add(c, toks_of(bs.data()), WS, "all -Inf biases", true);
        // >= 121 -Inf biases: a few real picks, then repeated expert 0 (several bits per token byte)
        for (int nfin : {1, 3, 7}) {
            std::fill(bs.begin(), bs.end(), NINF);
            for (int j = 0; j < nfin; ++j) bs[(size_t)((j * 41 + M * 5) % NEX)] = 0.0f;
            add(c, toks_of(bs.data()), WS, "-Inf biases, few finite", true);
            for (int e = 0; e < NEX; e += 16) bs[(size_t)e] = QNAN;
            add(c, toks_of(bs.data()), WS, "-Inf biases + NaN heads", true);
        }
        // an all-NaN token (b = 128 sentinel ids under a NaN-propagating max) between ordinary ones
        for (int i = 0; i < M; ++i)
            for (int e = 0; e < NEX; ++e) lg[(size_t)i * NEX + e] = (i == M / 2) ? QNAN : nd(rng);
        add(c, toks_of(nullptr), WS, "an all-NaN token", true);
        for (float &x : lg) x = QNAN;
        add(c, toks_of(nullptr), WS, "all NaN", true);
        // zero p (logits -100..-104: exp(-logit) >= e^100 overflows to +Inf, p = 1 / Inf = +0 exactly)
        for (int i = 0; i < M; ++i)
            for (int e = 0; e < NEX; ++e) lg[(size_t)i * NEX + e] = -100.0f - (float)((e + i) % 5);
        add(c, toks_of(nullptr), WS, "zero p (logits -100..-104)", true);
        for (const Tok &tk : c.back().toks)
            for (int e = 0; e < NEX; ++e) CHECK(bits(tk.p[e]) == 0u, "zero p case: p[%d] = %a", e, (double)tk.p[e]);
        // subnormal p (logits -88 .. -88.5: exp(-logit) <= e^88.5 ~ 2.7e38 < FLT_MAX, p = 1 / (1 + exp(-logit)) in
        // ~3.7e-39 .. ~6.05e-39 < FLT_MIN: gradual underflow, five distinct subnormal scores per token)
        for (int i = 0; i < M; ++i)
            for (int e = 0; e < NEX; ++e) lg[(size_t)i * NEX + e] = -88.0f - 0.125f * (float)((e + i) % 5);
        add(c, toks_of(nullptr), WS, "subnormal p (logits -88..-88.5)", true);
        for (const Tok &tk : c.back().toks)
            for (int e = 0; e < NEX; ++e)
                CHECK(std::fpclassify(tk.p[e]) == FP_SUBNORMAL && tk.p[e] > 0.0f, "subnormal p case: p[%d] = %a", e, (double)tk.p[e]);
        // FLT_MAX biases, NaN / zero / negative wscale
        for (int i = 0; i < M; ++i)
            for (int e = 0; e < NEX; ++e) lg[(size_t)i * NEX + e] = nd(rng);
        for (int e = 0; e < NEX; ++e) bs[e] = (e % 29 == 0) ? FLT_MAX : (e % 31 == 0 ? -FLT_MAX : 0.01f * nd(rng));
        add(c, toks_of(bs.data()), WS, "FLT_MAX biases", true);
        add(c, toks_of(bias_real.data()), QNAN, "NaN wscale", true);
        add(c, toks_of(bias_real.data()), 0.0f, "zero wscale", true);
        add(c, toks_of(bias_real.data()), -2.5f, "negative wscale", true);
        // scores and p directly: exceptional alphabets (states the formula cannot reach too: -0 scores, NaN payloads)
        const float AL[14] = {QNAN, fl(0xFFC00001u), NINF, PINF, -FLT_MAX, FLT_MAX, -1.0f, -0.0f, 0.0f, FLT_TRUE_MIN, -FLT_TRUE_MIN,
                              0.5f, 1.0f, 2.0f};
        for (int r = 0; r < 60; ++r) {
            std::vector<Tok> t((size_t)M);
            const int na = 2 + (int)(rng() % 13);
            for (int i = 0; i < M; ++i)
                for (int e = 0; e < NEX; ++e) {
                    t[(size_t)i].sel[e] = AL[rng() % (unsigned)na];
                    t[(size_t)i].p[e] = rng() % 16 == 0 ? AL[rng() % 14] : sig(nd(rng));
                }
            add(c, std::move(t), r % 17 == 0 ? 0.0f : WS, "alphabet", true);
        }
        // concentrated: the top picks in one or two lanes (a lane wins up to 8 rounds), ties and NaN / -Inf among them
        for (int r = 0; r < 40; ++r) {
            std::vector<Tok> t((size_t)M);
            for (int i = 0; i < M; ++i) {
                Tok &tk = t[(size_t)i];
                for (int e = 0; e < NEX; ++e) { tk.sel[e] = nd(rng) * 0.1f - 1.0f; tk.p[e] = sig(nd(rng)); }
                const int nl = 1 + (int)(rng() % 2), l0 = (int)(rng() % SGL), l1 = (int)(rng() % SGL);
                for (int u = 0; u < PERL; ++u) {
                    const int la = (nl == 1 || u % 2 == 0) ? l0 : l1;
                    const int q = (int)(rng() % 8);
                    tk.sel[la + SGL * u] = q == 0 ? QNAN : q == 1 ? NINF : 2.0f + (float)(rng() % (r % 3 == 0 ? 3 : 1000));
                }
            }
            add(c, std::move(t), WS, "concentrated", true);
        }
    }
    return c;
}

static void test_launches(const std::vector<Case> &corpus, Fnv &dg) {
    long launches = 0, bad = 0, races = 0, oob = 0, bytes_bad = 0;
    long sentinel = 0, multi_tile = 0, repeated = 0, nan_w = 0;
    for (size_t ci = 0; ci < corpus.size(); ++ci) {
        const Case &cs = corpus[ci];
        const int M = (int)cs.toks.size();
        for (int sl = 0; sl < 2; ++sl) {
            const Layout L = make_layout(NEX, NUX, M, sl != 0);
            for (int mm = 0; mm < MX_N; ++mm)
                for (int tree = 0; tree < TR_N; ++tree) {
                    if (!cs.exceptional && !(tree == TR_PAIR && (mm == MX_LT || mm == MX_NUM_A || mm == MX_PROP))) continue;
                    Arena ref(L);
                    run_incumbent(cs.toks.data(), NEX, NUX, cs.wscale, M, mm, tree, ref);
                    CHECK(ref.races() == 0 && ref.bad_index == 0, "incumbent model: %ld races, %ld out-of-range writes (%s)", ref.races(),
                          ref.bad_index, cs.kind);
                    if (mm == MX_LT && tree == TR_PAIR) {
                        for (uint32_t w : ref.w) dg.w32(w);
                        if (sl) { // what the corpus exercised (incumbent outputs)
                            bool s128 = false, rep = false, nw = false;
                            for (int i = 0; i < L.K; ++i) {
                                s128 |= ref.geti(A_IDS, i) == 128;
                                nw |= fl((uint32_t)ref.geti(A_WTS, i)) != fl((uint32_t)ref.geti(A_WTS, i));
                                for (int j = i / NUX * NUX; j < i; ++j) rep |= ref.geti(A_IDS, j) == ref.geti(A_IDS, i);
                            }
                            sentinel += s128; repeated += rep; nan_w += nw; multi_tile += ref.geti(A_NTILES, 0) > ref.geti(A_COUNT, 0);
                        }
                    }
                    for (int arm = 1; arm <= 3; ++arm) {
                        Arena got(L);
                        OptStats st;
                        run_arm(arm, MU_NONE, cs.toks.data(), cs.wscale, M, mm, tree, got, st);
                        const bool same = got.w == ref.w;
                        CHECK(same, "arm %d %s M=%d sloc=%d max %s tree %d case %zu: %s", arm, cs.kind, M, sl, MX_NAME[mm], tree, ci,
                              first_diff(ref, got).c_str());
                        CHECK(got.races() == 0 && got.bad_index == 0, "arm %d: %ld races, %ld out-of-range writes", arm, got.races(), got.bad_index);
                        CHECK(st.word_bytes_bad == 0, "arm %d: %ld pick-word bytes not written exactly once", arm, st.word_bytes_bad);
                        bad += !same; races += got.races(); oob += got.bad_index; bytes_bad += st.word_bytes_bad;
                        ++launches;
                    }
                }
        }
    }
    std::printf("G4 launches: %zu cases (M = 2..8) x sloc {null, allocated} x max models / trees x 3 arms = %ld arm launches, %ld "
                "different, %ld races, %ld out-of-range writes, %ld pick-word byte faults\n", corpus.size(), launches, bad, races, oob, bytes_bad);
    std::printf("   exercised (incumbent, first max model): %ld cases with id 128, %ld with a repeated id, %ld with a NaN weight, %ld "
                "with more tiles than groups\n", sentinel, repeated, nan_w, multi_tile);
    CHECK(sentinel > 0 && repeated > 0 && nan_w > 0 && multi_tile > 0, "the corpus misses an exceptional path");
}

static void test_mutants(const std::vector<Case> &corpus) {
    int caught = 0, applicable = 0;
    for (int mut = 1; mut < MU_N; ++mut) {
        long diff = 0, runs = 0;
        for (int arm = 1; arm <= 3; ++arm) {
            if (!(mut_arms(mut) >> arm & 1)) continue;
            for (size_t ci = 0; ci < corpus.size(); ci += 3) {
                const Case &cs = corpus[ci];
                const int M = (int)cs.toks.size();
                const Layout L = make_layout(NEX, NUX, M, true);
                for (int mm : {MX_LT, MX_PROP}) {
                    Arena ref(L), got(L);
                    OptStats st;
                    run_incumbent(cs.toks.data(), NEX, NUX, cs.wscale, M, mm, TR_PAIR, ref);
                    run_arm(arm, mut, cs.toks.data(), cs.wscale, M, mm, TR_PAIR, got, st);
                    diff += got.w != ref.w;
                    ++runs;
                }
            }
        }
        ++applicable;
        CHECK(diff > 0, "mutant %d (%s) not detected", mut, MU_NAME[mut]);
        caught += diff > 0;
        std::printf("   G5 mutant %2d %-36s differs on %ld / %ld launches\n", mut, MU_NAME[mut], diff, runs);
    }
    std::printf("G5 sensitivity: %d/%d mutants detected\n", caught, applicable);
}

int main() {
#ifdef INK_NO_FMA
    std::puts("build mode=INK_NO_FMA (dt::MacBuild = MacSep)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacSep>, "MacBuild");
#else
    std::puts("build mode=fma (dt::MacBuild = MacFma)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacFma>, "MacBuild");
#endif
    { // the canary: (1 + 2^-23)^2 - its rounded square differs between a fused and a separate multiply-add
        const float a = 1.0f + FLT_EPSILON, c = -(a * a);
        const float f = dt::MacFma{}(c, a, a), s = dt::MacSep{}(c, a, a), m = dt::MacBuild{}(c, a, a);
        CHECK(bits(f) != bits(s), "canary: fused and separate agree (0x%08x)", bits(f));
#ifdef INK_NO_FMA
        CHECK(bits(m) == bits(s), "canary: MacBuild is not the separate form");
#else
        CHECK(bits(m) == bits(f), "canary: MacBuild is not the fused form");
#endif
        std::printf("canary: fused 0x%08x, separate 0x%08x, this build 0x%08x\n", bits(f), bits(s), bits(m));
    }
    test_shapes();
    test_validation();
    test_capacity();
    test_lemmas();
    const std::vector<Case> corpus = make_corpus();
    Fnv dg;
    test_launches(corpus, dg);
    test_mutants(corpus);
    std::printf("DIGEST route_group=%016llx\n", (unsigned long long)dg.h);
    if (fails) std::printf("test_route_group_opt: %d of %lld checks FAILED\n", fails, checks);
    else std::printf("test_route_group_opt: PASS (%lld checks, 0 failures)\n", checks);
    return fails != 0;
}
#undef CHECK // its last use is above: this file leaves no macro of its own defined
