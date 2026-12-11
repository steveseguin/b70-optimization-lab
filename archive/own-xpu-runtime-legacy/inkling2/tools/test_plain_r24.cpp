// test_plain_r24: host-only checks of the Round 15 R24 study headers (no SYCL, no card).
//   src/moe_route_opt.hpp  (-DINK_ROUTE_OPT_HOST_ONLY): ro::build / sort8 / head_* / pop / wsrc / wsum / wnorm, the very
//                          code the card's RouteOpt runs, for 16 emulated lanes, against a line-for-line host model of
//                          ops::moe_route_sg (ops.hpp), ids and weights compared bit for bit:
//     R1 network: sort8 sorts all 256 0-1 inputs and all 40,320 permutations of distinct keys (unique output);
//     R2 lane lemma: for EVERY lane over the alphabet {NaN, -Inf, -1, -0, +0, 1}^8 (1,679,616 lanes) and 2^20 random
//        lanes, the queue's (head bits, head expert, head p) after j pops == the incumbent scan's (lm bits, le, p[le])
//        after j self-clears, j = 0..9 (stops when the head is NaN: a stuck lane never wins);
//     R3 whole routes: real-like (sigmoid of N(0, s) logits + small biases), tie-heavy, structured exceptional cases
//        (all NaN, NaN at u = 0, all -Inf, >= 121 -Inf biases: repeated expert 0, all equal, -0 / +0, subnormals,
//        +-Inf logits, FLT_MAX biases) and random exceptional alphabets, through 5 models of the card's float max
//        (a < b ? b : a, a > b ? a : b, maxNum keeping either operand on ties, NaN-propagating) x 3 reduction trees
//        (both kernels always see the same model: m and b depend only on the lanes' (lm, le), which must match);
//     R4 sensitivity: 9 mutants of the new kernel (tie order, NaN map, -Inf rule, stuck lane, p rule, b = 128 source,
//        sum order, pop rule, a dropped comparator) each give >= 1 different id or weight on the R3 corpus.
//   src/xmx_q_direct.hpp (-DINK_XQ_DIRECT_HOST_ONLY): the schedule the card's XFullQD uses (CHAIN, fold_after, a1_off,
//                          a4_off / a4_elem, a4_ok) and the operand pack, against host copies of xmx_q.hpp:
//     X1 schedule: CHAIN == XFullQ's (h { x0, x1, x2 }) order; fold points == (b & 7) == 7 || b == nb - 1 (nb 36 / 72);
//        every us4 element (all b0, i, h, part, lane; cols 1152 / 2304; engine part strides) == the scalar read's
//        halfword, the 4 elements a bijection, ALD 5's clamped look-ahead read inside the row; the engine's strides
//        pass a4_ok;
//     X2 B pack: for every format and every code-pair table index (256 / 1,024) at every word place j, the direct
//        B word == pack(bits16 v[2j], v[2j + 1]) (joint_matrix_apply's element order) == an independent reference
//        (bf16 of the centred code from the format's definition, kvalues_iq4nl written out);
//     X3 blocks: random planar rows of every layer-20-23 format (gate|up Q5_K, Q4_K, IQ4_XS at 2,304 inputs = 72
//        blocks; down Q5_0, IQ4_NL at 1,152 = 36 blocks; also Q5_0 / IQ4_NL at 2,304), host xq::repack_t, the planar
//        decode checked against the XQ fetch / scale, then whole 16-row blocks through the incumbent's delivery
//        (joint_matrix: A element k = input k, B element e = k) and the direct one (B words, A by ALD 0 / 1 / 4 / 5),
//        a model DPAS (16 products in k order) shared by both: the 16 row sums bit for bit;
//     X4 sensitivity: 7 mutants (two chains, us4 element order, swapped word halves, a fold every 4 blocks, offset
//        before scale, a chain per step, part order) each change >= 1 sum.
//   Build mode: dt::MacBuild canary (the -DINK_NO_FMA flag reached the compile); neither kernel uses formats.hpp mac(),
//   so the DIGEST line (every id, weight and sum) must be the same in both builds.
// Build from inkling2, both modes (0 failures each, identical DIGEST lines):
//   g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_plain_r24.cpp -o /tmp/test_plain_r24 && /tmp/test_plain_r24
//   g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     -DINK_NO_FMA tools/test_plain_r24.cpp -o /tmp/test_plain_r24_nofma && /tmp/test_plain_r24_nofma
#define INK_ROUTE_OPT_HOST_ONLY 1
#define INK_XQ_DIRECT_HOST_ONLY 1
#define INK_DOWN_TAIL_HOST_ONLY 1
#include "../src/moe_route_opt.hpp"
#include "../src/xmx_q_direct.hpp"
#include "../src/xmx_moe_down_tail.hpp" // dt::MacFma / MacSep / MacBuild (the build-mode canary)
#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

using namespace ink;

static int fails = 0;
static long long cases = 0;
#define CHECK(c, ...)                                                                                                      \
    do {                                                                                                                   \
        ++cases;                                                                                                           \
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

// =====================================================================================================================
// Part R: the router
// =====================================================================================================================
constexpr int SGL = 16, PERL = 8, NEX = 128, NUX = 8;
static_assert(ro::RSG == SGL && ro::PER == PERL && ro::NE == NEX && ro::NU == NUX && ro::NONE == 128, "ro constants");

// models of the card's sub-group float max (reduce_over_group(sg, x, sycl::maximum<float>)); both kernels always use
// the same one, so the comparison holds whichever the card's is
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

struct RouteOut {
    int32_t ids[NUX];
    float wts[NUX];
};
static bool same(const RouteOut &a, const RouteOut &b) {
    return !std::memcmp(a.ids, b.ids, sizeof a.ids) && !std::memcmp(a.wts, b.wts, sizeof a.wts);
}
// one token's expert-indexed inputs: sel[e], p[e] (the full model computes them from logits / bias first)
struct Tok {
    float sel[NEX], p[NEX];
};
// ops::moe_route_sg's p / sel (lane l, u: expert l + 16u; ne = 128, so min(e, ne - 1) = e; host std::exp in both)
static Tok make_tok(const float *logits, const float *bias) {
    Tok t;
    for (int lane = 0; lane < SGL; ++lane)
        for (int u = 0; u < PERL; ++u) {
            const int e = std::min(lane + SGL * u, NEX - 1);
            const float lg = logits[e], bs = bias ? bias[e] : 0.0f;
            float p = 0.0f, sel = NINF;
            if (lane + SGL * u < NEX) {
                p = 1.0f / (1.0f + std::exp(-lg));
                sel = bias ? p + bs : p;
            }
            t.p[e] = p;
            t.sel[e] = sel;
        }
    return t;
}

// ---- the incumbent: ops::moe_route_sg after its p / sel loops, line for line, the 16 lanes explicit ----
static RouteOut inc_route(const Tok &tk, float wscale, int mm, int tree) {
    const int ne = NEX, nu = NUX;
    float p[SGL][PERL], sel[SGL][PERL];
    for (int lane = 0; lane < SGL; ++lane)
        for (int u = 0; u < PERL; ++u) { p[lane][u] = tk.p[lane + SGL * u]; sel[lane][u] = tk.sel[lane + SGL * u]; }
    int pick[16];
    for (int k = 0; k < nu; ++k) {
        float lmv[SGL];
        int cand[SGL];
        for (int lane = 0; lane < SGL; ++lane) {
            float lm = sel[lane][0];
            int lu = 0;
            for (int u = 1; u < PERL; ++u) if (sel[lane][u] > lm) { lm = sel[lane][u]; lu = u; }
            lmv[lane] = lm;
            cand[lane] = lane + SGL * lu; // le
        }
        const float m = reduce_max(mm, tree, lmv);
        for (int lane = 0; lane < SGL; ++lane) cand[lane] = (cand[lane] < ne && lmv[lane] == m) ? cand[lane] : PERL * SGL;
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
    RouteOut o;
    float s = 0.0f; // lane 0
    for (int k = 0; k < nu; ++k) { o.ids[k] = pick[k]; s += w[k]; }
    s = s * 1.0f + 1e-20f;
    for (int k = 0; k < nu; ++k) o.wts[k] = (w[k] / s) * wscale;
    return o;
}

// ---- the new kernel: RouteOpt's rounds with the header's lane functions, collectives emulated ----
static RouteOut opt_route(const Tok &tk, float wscale, int mm, int tree) {
    ro::LaneQ q[SGL];
    float p0[SGL];
    for (int lane = 0; lane < SGL; ++lane) {
        float sel[PERL], p[PERL];
        for (int u = 0; u < PERL; ++u) { sel[u] = tk.sel[lane + SGL * u]; p[u] = tk.p[lane + SGL * u]; }
        ro::build(q[lane], sel, p, lane);
        p0[lane] = p[0];
    }
    float w[NUX];
    int pick[NUX];
    for (int k = 0; k < NUX; ++k) {
        float lm[SGL];
        int le[SGL], cand[SGL];
        for (int lane = 0; lane < SGL; ++lane) { lm[lane] = ro::head_v(q[lane]); le[lane] = ro::head_e(q[lane], lane); }
        const float m = reduce_max(mm, tree, lm);
        for (int lane = 0; lane < SGL; ++lane) cand[lane] = lm[lane] == m ? le[lane] : ro::NONE;
        const int b = reduce_min(cand);
        float src[SGL];
        for (int lane = 0; lane < SGL; ++lane) src[lane] = ro::wsrc(q[lane], b, p0[lane]);
        w[k] = src[b % ro::RSG];
        for (int lane = 0; lane < SGL; ++lane) ro::pop(q[lane], le[lane] == b);
        pick[k] = b;
    }
    RouteOut o;
    for (int lane = 0; lane < NUX; ++lane) { // lanes 0-7, each its own sum
        const float s = ro::wsum(w);
        o.ids[lane] = pick[lane];
        o.wts[lane] = ro::wnorm(w[lane], s, wscale);
    }
    return o;
}

// ---- mutants: a local copy of the new kernel's logic with one defect each (MUT 0: none; it must equal opt_route) ----
static RouteOut mut_route(int mut, const Tok &tk, float wscale, int mm, int tree) {
    struct Q { float v[PERL]; int e[PERL]; float p[PERL]; } q[SGL];
    float p0[SGL];
    static const int NET[19][2] = {{0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {0, 1}, {2, 3},
                                   {4, 5}, {6, 7}, {2, 4}, {3, 5}, {1, 4}, {3, 6}, {1, 2}, {3, 4}, {5, 6}};
    auto before = [mut](float va, int ea, float vb, int eb) {
        if (mut == 1) return va > vb || (va == vb && ea > eb); // ties: higher expert first
        return va > vb || (va == vb && ea < eb);
    };
    for (int lane = 0; lane < SGL; ++lane) {
        Q &x = q[lane];
        for (int u = 0; u < PERL; ++u) {
            const float s = tk.sel[lane + SGL * u];
            x.v[u] = (mut != 2 && s != s) ? NINF : s; // MUT 2: NaN kept in the sort
            x.e[u] = lane + SGL * u;
            x.p[u] = tk.p[lane + SGL * u];
        }
        for (int c = 0; c < 19; ++c) {
            if (mut == 9 && c == 18) continue; // MUT 9: the network's last comparator dropped
            const int i = NET[c][0], j = NET[c][1];
            if (before(x.v[j], x.e[j], x.v[i], x.e[i])) { std::swap(x.v[i], x.v[j]); std::swap(x.e[i], x.e[j]); std::swap(x.p[i], x.p[j]); }
        }
        if (mut != 4 && tk.sel[lane] != tk.sel[lane]) x.v[0] = tk.sel[lane]; // MUT 4: no stuck lane
        p0[lane] = tk.p[lane];
    }
    float w[NUX];
    int pick[NUX];
    for (int k = 0; k < NUX; ++k) {
        float lm[SGL];
        int le[SGL], cand[SGL];
        for (int lane = 0; lane < SGL; ++lane) {
            lm[lane] = q[lane].v[0];
            le[lane] = (mut != 3 && q[lane].v[0] == NINF) ? lane : q[lane].e[0]; // MUT 3: no -Inf -> lane rule
        }
        const float m = reduce_max(mm, tree, lm);
        for (int lane = 0; lane < SGL; ++lane) cand[lane] = lm[lane] == m ? le[lane] : 128;
        const int b = reduce_min(cand);
        float src[SGL];
        for (int lane = 0; lane < SGL; ++lane) {
            const float hp = (mut != 5 && q[lane].v[0] == NINF) ? p0[lane] : q[lane].p[0]; // MUT 5: -Inf head's p
            src[lane] = (mut != 6 && b == 128) ? p0[lane] : hp;                             // MUT 6: b = 128 source
        }
        w[k] = src[b % SGL];
        for (int lane = 0; lane < SGL; ++lane) {
            const bool win = mut == 8 ? lm[lane] == m : le[lane] == b; // MUT 8: every matching lane pops
            if (!win) continue;
            for (int j = 0; j < PERL - 1; ++j) { q[lane].v[j] = q[lane].v[j + 1]; q[lane].e[j] = q[lane].e[j + 1]; q[lane].p[j] = q[lane].p[j + 1]; }
            q[lane].v[PERL - 1] = NINF;
        }
        pick[k] = b;
    }
    RouteOut o;
    float s = 0.0f;
    if (mut == 7) for (int k = NUX - 1; k >= 0; --k) s += w[k]; // MUT 7: the sum in descending order
    else for (int k = 0; k < NUX; ++k) s += w[k];
    s = s * 1.0f + 1e-20f;
    for (int k = 0; k < NUX; ++k) { o.ids[k] = pick[k]; o.wts[k] = (w[k] / s) * wscale; }
    return o;
}
constexpr int NMUT = 9;
static const char *const MUT_NAME[NMUT + 1] = {"none", "ties: higher expert first", "NaN kept in the sort", "no -Inf -> (lane, u 0) rule",
                                               "no stuck NaN head", "-Inf head takes the queue's p", "b = 128 takes the head's p",
                                               "sum in descending order", "every matching lane pops", "last comparator dropped"};

// ---- R1: the network ----
static void test_network() {
    long nsorted = 0;
    for (int m = 0; m < 256; ++m) { // 0-1 principle
        ro::LaneQ q;
        for (int u = 0; u < PERL; ++u) { q.v[u] = (float)((m >> u) & 1); q.e[u] = u; q.p[u] = 0.0f; }
        ro::sort8(q);
        bool ok = true;
        for (int u = 1; u < PERL; ++u) ok = ok && q.v[u - 1] >= q.v[u];
        CHECK(ok, "sort8: 0-1 input 0x%02x not sorted", m);
        nsorted += ok;
    }
    std::array<int, PERL> perm;
    std::iota(perm.begin(), perm.end(), 0);
    long nperm = 0;
    do { // distinct keys: the one sorted order, values, experts and p moved together
        ro::LaneQ q;
        for (int u = 0; u < PERL; ++u) { q.v[u] = (float)perm[u]; q.e[u] = 100 + u; q.p[u] = (float)(1000 + u); }
        ro::sort8(q);
        bool ok = true;
        for (int s = 0; s < PERL; ++s) {
            const int u = (int)(std::find(perm.begin(), perm.end(), PERL - 1 - s) - perm.begin());
            ok = ok && q.v[s] == (float)(PERL - 1 - s) && q.e[s] == 100 + u && q.p[s] == (float)(1000 + u);
        }
        CHECK(ok, "sort8: a permutation not sorted");
        ++nperm;
    } while (std::next_permutation(perm.begin(), perm.end()));
    std::printf("R1 network: %ld/256 0-1 inputs, %ld/40320 permutations sorted (values, experts, p together)\n", nsorted, nperm);
}

// ---- R2: the lane lemma ----
// the incumbent's lane over its own wins: (lm bits, le, p[lu]) then sel[lu] = -Inf, until lm is NaN (never wins)
static long lane_check(const float *sel, const float *p, int lane, Fnv &dg) {
    float s[PERL];
    std::copy(sel, sel + PERL, s);
    ro::LaneQ q;
    ro::build(q, sel, p, lane);
    long n = 0;
    for (int j = 0; j < 10; ++j) {
        float lm = s[0];
        int lu = 0;
        for (int u = 1; u < PERL; ++u) if (s[u] > lm) { lm = s[u]; lu = u; }
        const int le = lane + SGL * lu;
        const float hv = ro::head_v(q);
        const int he = ro::head_e(q, lane);
        const bool ok = bits(hv) == bits(lm) && (lm != lm || (he == le && bits(ro::head_p(q, p[0])) == bits(p[lu])));
        CHECK(ok, "lane lemma: lane %d pop %d: queue (0x%08x, %d) vs scan (0x%08x, %d)", lane, j, bits(hv), he, bits(lm), le);
        dg.w32(bits(hv)); dg.w32((uint32_t)he);
        ++n;
        if (!ok || lm != lm) break; // stuck: never wins
        s[lu] = NINF;
        ro::pop(q, true);
    }
    return n;
}
static void test_lane_lemma(Fnv &dg) {
    const float A[6] = {QNAN, NINF, -1.0f, -0.0f, 0.0f, 1.0f};
    long nl = 0, np = 0;
    float sel[PERL], p[PERL];
    for (int u = 0; u < PERL; ++u) p[u] = 0.125f * (float)(u + 1);
    for (int code = 0; code < 1679616; ++code) { // 6^8
        int c = code;
        for (int u = 0; u < PERL; ++u) { sel[u] = A[c % 6]; c /= 6; }
        np += lane_check(sel, p, code % SGL, dg);
        ++nl;
    }
    std::mt19937 rng(91);
    const float B[12] = {QNAN, fl(0x7FC00001u), fl(0xFFC00000u), NINF, PINF, -FLT_MAX, FLT_MAX, -FLT_TRUE_MIN, FLT_TRUE_MIN, 0.5f, -0.0f, 0.0f};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int it = 0; it < (1 << 20); ++it) {
        for (int u = 0; u < PERL; ++u) {
            const int k = (int)(rng() % 16);
            sel[u] = k < 12 ? B[k] : (k == 12 ? (float)(rng() % 3) : nd(rng));
            p[u] = (rng() % 8) ? 1.0f / (1.0f + std::exp(-nd(rng))) : B[rng() % 12];
        }
        np += lane_check(sel, p, (int)(rng() % SGL), dg);
        ++nl;
    }
    std::printf("R2 lane lemma: %ld lanes (6^8 exhaustive + 2^20 random), %ld pops: queue == incumbent scan\n", nl, np);
}

// ---- R3 / R4: whole routes ----
struct Corpus {
    std::vector<Tok> toks;
    std::vector<float> wscale;
    std::vector<const char *> kind;
};
static void add(Corpus &c, const Tok &t, float ws, const char *kind) { c.toks.push_back(t); c.wscale.push_back(ws); c.kind.push_back(kind); }
static Corpus make_corpus() {
    Corpus c;
    std::mt19937 rng(2024);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float lg[NEX], bs[NEX];
    const float wsc = 2.5f; // inkling2 expert_weights_scale-like
    // real-like: sigmoid of N(0, s) logits, small biases (the engine's exp_probs_b are O(1e-2))
    for (float sd : {0.5f, 1.0f, 2.0f, 4.0f, 8.0f})
        for (int t = 0; t < 2500; ++t) {
            for (int e = 0; e < NEX; ++e) { lg[e] = nd(rng) * sd; bs[e] = nd(rng) * 0.02f; }
            add(c, make_tok(lg, bs), wsc, "real");
            if (t % 5 == 0) add(c, make_tok(lg, nullptr), wsc, "real, no bias");
        }
    // tie-heavy: small alphabets (equal selection scores within and across lanes)
    for (int t = 0; t < 8000; ++t) {
        const int na = 1 + (int)(rng() % 4);
        for (int e = 0; e < NEX; ++e) { lg[e] = (float)((int)(rng() % na) - 1); bs[e] = (rng() % 3) ? 0.0f : 0.25f * (float)((int)(rng() % 3) - 1); }
        add(c, make_tok(lg, bs), wsc, "ties");
    }
    // structured exceptional tokens (directly as sel / p, and through logits / biases)
    auto tok_sel = [&](auto &&fs, auto &&fp, const char *kind) {
        Tok t;
        for (int e = 0; e < NEX; ++e) { t.sel[e] = fs(e); t.p[e] = fp(e); }
        add(c, t, wsc, kind);
    };
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    tok_sel([](int) { return QNAN; }, [](int e) { return 0.01f * (float)e; }, "all NaN");
    tok_sel([](int) { return 0.5f; }, [](int) { return 0.5f; }, "all equal");
    tok_sel([](int) { return NINF; }, [](int e) { return 0.01f * (float)(e + 1); }, "all -Inf");
    tok_sel([](int e) { return (e & 1) ? -0.0f : 0.0f; }, [](int) { return 0.0f; }, "signed zeros");
    tok_sel([](int e) { return e < 16 ? QNAN : 1.0f; }, [&](int e) { return sig((float)e * 0.01f); }, "NaN at u = 0, rest equal");
    tok_sel([](int e) { return e % 16 == 3 ? QNAN : (float)(e % 7); }, [&](int e) { return sig((float)e * 0.03f); }, "NaN in one lane");
    tok_sel([](int e) { return e >= 16 && e % 16 == 0 ? QNAN : (float)(e % 5) - 2.0f; }, [&](int e) { return sig((float)e * 0.02f); }, "NaN at u > 0");
    tok_sel([](int e) { return e % 3 == 0 ? NINF : -1.0f; }, [&](int e) { return sig((float)e); }, "all negative");
    tok_sel([](int e) { return FLT_TRUE_MIN * (float)(e % 4); }, [](int e) { return FLT_TRUE_MIN * (float)e; }, "subnormal scores and p");
    for (int nfin = 0; nfin <= 10; ++nfin) // >= 121 -Inf biases: the incumbent repeats expert 0 once the rest are gone
        for (int rep = 0; rep < 6; ++rep) {
            std::vector<int> fin(NEX);
            std::iota(fin.begin(), fin.end(), 0);
            std::shuffle(fin.begin(), fin.end(), rng);
            fin.resize(nfin);
            for (int e = 0; e < NEX; ++e) { lg[e] = nd(rng); bs[e] = NINF; }
            for (int e : fin) bs[e] = nd(rng) * 0.1f;
            if (rep & 1) for (int e = 0; e < NEX; e += 16) bs[e] = QNAN; // and NaN heads among them
            add(c, make_tok(lg, bs), wsc, "-Inf biases");
        }
    {   // logits / biases at the edges: +-Inf logits (p 1 / 0), NaN logits, FLT_MAX biases
        for (int e = 0; e < NEX; ++e) { lg[e] = (e % 3 == 0) ? PINF : (e % 3 == 1 ? NINF : 0.0f); bs[e] = 0.0f; }
        add(c, make_tok(lg, bs), wsc, "inf logits");
        for (int e = 0; e < NEX; ++e) { lg[e] = (e % 17 == 0) ? QNAN : nd(rng); bs[e] = (e % 29 == 0) ? FLT_MAX : -0.0f; }
        add(c, make_tok(lg, bs), wsc, "NaN logits, FLT_MAX bias");
        for (int e = 0; e < NEX; ++e) { lg[e] = -104.0f - (float)(e % 4); bs[e] = 0.0f; } // p = 0 / subnormal
        add(c, make_tok(lg, bs), wsc, "p underflow");
        for (int e = 0; e < NEX; ++e) { lg[e] = 88.0f + (float)(e % 4); bs[e] = PINF * ((e % 2) ? 1.0f : -1.0f); }
        add(c, make_tok(lg, bs), wsc, "+-Inf biases");
        add(c, make_tok(lg, bs), QNAN, "NaN wscale");
    }
    // random exceptional alphabets (sel and p directly)
    const float AL[14] = {QNAN, fl(0xFFC00001u), NINF, PINF, -FLT_MAX, FLT_MAX, -1.0f, -0.0f, 0.0f, FLT_TRUE_MIN, -FLT_TRUE_MIN, 0.5f, 1.0f, 2.0f};
    for (int t = 0; t < 30000; ++t) {
        Tok tk;
        const int na = 2 + (int)(rng() % 13), pnan = (int)(rng() % 4);
        for (int e = 0; e < NEX; ++e) {
            tk.sel[e] = AL[rng() % na];
            tk.p[e] = (pnan == 0 && rng() % 16 == 0) ? AL[rng() % 14] : sig(nd(rng));
        }
        add(c, tk, (t % 97 == 0) ? 0.0f : wsc, "alphabet");
    }
    // concentrated: the top picks in one or two lanes (a lane wins up to 8 rounds: every queue slot is handed out),
    // in random order inside the lane, with ties among them and NaN / -Inf neighbours
    for (int t = 0; t < 12000; ++t) {
        Tok tk;
        const int nl = 1 + (int)(rng() % 2), l0 = (int)(rng() % SGL), l1 = (int)(rng() % SGL);
        for (int e = 0; e < NEX; ++e) { tk.sel[e] = nd(rng) * 0.1f - 1.0f; tk.p[e] = sig(nd(rng)); }
        for (int u = 0; u < PERL; ++u) {
            const int la = (nl == 1 || u % 2 == 0) ? l0 : l1;
            const int r = (int)(rng() % 8);
            tk.sel[la + SGL * u] = r == 0 ? QNAN : r == 1 ? NINF : 2.0f + (float)(rng() % (t % 3 == 0 ? 3 : 1000));
        }
        add(c, tk, wsc, "concentrated");
    }
    return c;
}
static void test_routes(const Corpus &c, Fnv &dg) {
    long n = 0, bad = 0;
    for (int mm = 0; mm < MX_N; ++mm)
        for (int tree = 0; tree < TR_N; ++tree) {
            long bad_here = 0;
            for (size_t i = 0; i < c.toks.size(); ++i) {
                const RouteOut a = inc_route(c.toks[i], c.wscale[i], mm, tree), b = opt_route(c.toks[i], c.wscale[i], mm, tree);
                const bool ok = same(a, b);
                CHECK(ok, "route (%s, max %s, tree %d) token %zu: ids %d..%d vs %d..%d", c.kind[i], MX_NAME[mm], tree, i, a.ids[0], a.ids[7], b.ids[0], b.ids[7]);
                bad_here += !ok;
                if (mm == MX_LT && tree == TR_PAIR) for (int k = 0; k < NUX; ++k) { dg.w32((uint32_t)a.ids[k]); dg.w32(bits(a.wts[k])); }
                ++n;
            }
            bad += bad_here;
        }
    // how often the exceptional paths actually ran (b = 128, repeated picks, NaN weights)
    long none = 0, rep = 0, nanw = 0;
    for (size_t i = 0; i < c.toks.size(); ++i) {
        const RouteOut a = inc_route(c.toks[i], c.wscale[i], MX_NUM_A, TR_PAIR);
        bool r = false, nn = false, nw = false;
        for (int k = 0; k < NUX; ++k) {
            nn |= a.ids[k] == 128;
            nw |= a.wts[k] != a.wts[k];
            for (int j = 0; j < k; ++j) r |= a.ids[j] == a.ids[k];
        }
        none += nn; rep += r; nanw += nw;
    }
    std::printf("R3 routes: %zu tokens x %d max models x %d trees = %ld routes, %ld different (tokens with id 128: %ld, a repeated "
                "id: %ld, a NaN weight: %ld)\n", c.toks.size(), MX_N, TR_N, n, bad, none, rep, nanw);
}
static void test_mutants(const Corpus &c) {
    for (size_t i = 0; i < c.toks.size(); ++i) // the mutants' common copy is the header's logic
        for (int mm : {MX_LT, MX_NUM_A, MX_PROP})
            CHECK(same(mut_route(0, c.toks[i], c.wscale[i], mm, TR_PAIR), opt_route(c.toks[i], c.wscale[i], mm, TR_PAIR)),
                  "mutant copy differs from the header at token %zu", i);
    int caught = 0;
    for (int mut = 1; mut <= NMUT; ++mut) {
        long diff = 0;
        for (size_t i = 0; i < c.toks.size(); ++i)
            for (int mm : {MX_LT, MX_NUM_A, MX_PROP})
                diff += !same(mut_route(mut, c.toks[i], c.wscale[i], mm, TR_PAIR), inc_route(c.toks[i], c.wscale[i], mm, TR_PAIR));
        CHECK(diff > 0, "route mutant %d (%s) not detected", mut, MUT_NAME[mut]);
        caught += diff > 0;
        std::printf("   R4 mutant %d %-34s differs on %ld routes\n", mut, MUT_NAME[mut], diff);
    }
    std::printf("R4 sensitivity: %d/%d route mutants detected\n", caught, NMUT);
}

// =====================================================================================================================
// Part X: the layer-20-23 experts (xmx_q.hpp host copy, line for line where the card's code is shared)
// =====================================================================================================================
namespace hq {
enum Fmt { F_Q5_0 = 0, F_IQ4_NL = 1, F_IQ4_XS = 2, F_Q4_K = 3, F_Q5_K = 4 };
static const char *const FNAME[5] = {"Q5_0", "IQ4_NL", "IQ4_XS", "Q4_K", "Q5_K"};
template <int F> struct Lay { // xq::Lay
    static constexpr bool HB = F == F_Q5_0 || F == F_Q5_K;
    static constexpr bool KQ = F == F_Q4_K || F == F_Q5_K;
    static constexpr bool NL = F == F_IQ4_NL || F == F_IQ4_XS;
    static constexpr bool GD = KQ || F == F_IQ4_XS;
    static constexpr int RD0 = 256 + (HB ? 64 : 0);
    static constexpr int UB = RD0 + (F == F_IQ4_XS ? 16 : 32);
    static constexpr int GX = KQ ? 64 : F == F_IQ4_XS ? 32 : 0;
    static constexpr int GB = 8 * UB + GX;
    static size_t rb16(int cols) { return cols % 256 == 0 ? (size_t)(cols / 256) * GB : (size_t)(cols / 32) * UB; }
    static size_t unit(int b) { return (size_t)(b >> 3) * GB + (size_t)(b & 7) * UB; }
    static size_t garea(int b) { return (size_t)(b >> 3) * GB + 8 * UB; }
};
inline int kv_nl_sel(int i) { // pl::kv_nl_sel
    const uint32_t w = (i & 8) ? ((i & 4) ? 0x71594535u : 0x26190D01u) : ((i & 4) ? 0xF6EADDCFu : 0xBFAD9881u);
    return (int8_t)(uint8_t)(w >> (8 * (i & 3)));
}
static uint32_t rd32(const uint8_t *p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static uint32_t rd16(const uint8_t *p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
// nvd::HostOps::h2f: IEEE binary16 -> binary32 exactly (subnormals kept)
static float h2f(uint32_t hb) {
    const uint16_t h = (uint16_t)hb;
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) return fl(bits((float)m * 0x1p-24f) | s);
    if (e == 31) return fl(s | 0x7F800000u | (m << 13));
    return fl(s | ((e + 112u) << 23) | (m << 13));
}
struct QRaw { uint32_t c[4]; uint32_t hb, rd, gd; };
template <int F> QRaw fetch(const uint8_t *u, const uint8_t *ga, int ln) { // xq::fetch
    using LF = Lay<F>;
    QRaw r;
    r.c[0] = rd32(u + 8 * ln); r.c[1] = rd32(u + 8 * ln + 4); r.c[2] = rd32(u + 128 + 8 * ln); r.c[3] = rd32(u + 128 + 8 * ln + 4);
    r.hb = LF::HB ? rd32(u + 256 + 4 * ln) : 0u;
    if constexpr (F == F_IQ4_XS) r.rd = u[LF::RD0 + ln];
    else r.rd = rd16(u + LF::RD0 + 2 * ln);
    if constexpr (LF::KQ) r.gd = rd32(ga + 4 * ln);
    else if constexpr (F == F_IQ4_XS) r.gd = rd16(ga + 2 * ln);
    else r.gd = 0u;
    return r;
}
template <int F> void scale(const QRaw &r, float &s, float &nm) { // xq::scale
    if constexpr (F == F_Q5_0 || F == F_IQ4_NL) { s = h2f(r.rd); nm = 0.0f; }
    else if constexpr (F == F_IQ4_XS) { s = h2f(r.gd) * (float)(int)(int8_t)(uint8_t)r.rd; nm = 0.0f; }
    else {
        s = h2f(r.gd) * (float)(int)(r.rd & 0xFFu);
        const float m1 = h2f(r.gd >> 16) * (float)(int)(r.rd >> 8);
        nm = std::fma(s, F == F_Q5_K ? 16.0f : 8.0f, -m1);
    }
}
template <int F> struct Lut { static constexpr int N = Lay<F>::HB ? 1024 : 256; };
template <int F> int pval(int nib, int h) {
    if constexpr (Lay<F>::NL) return kv_nl_sel(nib);
    else if constexpr (F == F_Q4_K) return nib - 8;
    else return (nib | (h << 4)) - 16;
}
template <int F> uint32_t lut_pair(int i) {
    const int b = i & 255, h = i >> 8;
    return (bits((float)pval<F>(b & 15, h & 1)) >> 16) | (bits((float)pval<F>(b >> 4, h >> 1)) & 0xFFFF0000u);
}
template <int F> uint32_t pair_of(uint32_t lo, uint32_t hi, uint32_t h16, int j, const uint32_t *lut) {
    uint32_t i = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xFFu;
    if constexpr (Lay<F>::HB) i |= ((h16 >> (2 * j)) & 3u) << 8;
    return lut[i];
}
template <int F> void bits16(const QRaw &r, int st, uint32_t *v, const uint32_t *lut) { // the incumbent's B values
    const uint32_t lo = r.c[2 * st], hi = r.c[2 * st + 1], h16 = r.hb >> (16 * st);
    for (int j = 0; j < 8; ++j) {
        const uint32_t p = pair_of<F>(lo, hi, h16, j, lut);
        v[2 * j] = p & 0xFFFFu;
        v[2 * j + 1] = p >> 16;
    }
}
template <int F> void words(const QRaw &r, int st, uint32_t *o, const uint32_t *lut) { // xq::words<F, true>, os 1
    const uint32_t lo = r.c[2 * st], hi = r.c[2 * st + 1], h16 = r.hb >> (16 * st);
    for (int j = 0; j < 8; ++j) o[j] = pair_of<F>(lo, hi, h16, j, lut);
}
// xq::repack_t's kernel body for one block of 16 planar rows (row n at rows + n srb) into blk (rb16 bytes)
template <int F> void repack16(const uint8_t *rows, size_t srb, int cols, uint8_t *blk) {
    using LF = Lay<F>;
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b)
        for (int n = 0; n < 16; ++n) {
            const uint8_t *row = rows + (size_t)n * srb;
            uint8_t *u = blk + LF::unit(b);
            const uint8_t *nib = row + 16 * b;
            for (int s = 0; s < 2; ++s)
                for (int j = 0; j < 8; ++j) {
                    const int k0 = 16 * s + 2 * j, k1 = k0 + 1;
                    const int c0 = k0 < 16 ? (nib[k0] & 0xF) : (nib[k0 - 16] >> 4);
                    const int c1 = k1 < 16 ? (nib[k1] & 0xF) : (nib[k1 - 16] >> 4);
                    u[128 * s + 8 * n + j] = (uint8_t)(c0 | (c1 << 4));
                }
            if constexpr (LF::HB)
                for (int j = 0; j < 4; ++j) u[256 + 4 * n + j] = row[cols / 2 + 4 * b + j];
            uint8_t *rd = u + LF::RD0;
            if constexpr (F == F_Q5_0) {
                rd[2 * n] = row[cols / 2 + cols / 8 + 2 * b];
                rd[2 * n + 1] = row[cols / 2 + cols / 8 + 2 * b + 1];
            } else if constexpr (F == F_IQ4_NL) {
                rd[2 * n] = row[cols / 2 + 2 * b];
                rd[2 * n + 1] = row[cols / 2 + 2 * b + 1];
            } else if constexpr (F == F_IQ4_XS) {
                rd[n] = row[cols / 2 + b];
                if (b % 8 == 0) {
                    uint8_t *g = blk + LF::garea(b);
                    g[2 * n] = row[cols / 2 + cols / 32 + 2 * (b >> 3)];
                    g[2 * n + 1] = row[cols / 2 + cols / 32 + 2 * (b >> 3) + 1];
                }
            } else {
                const size_t sm = (size_t)cols / 2 + (LF::HB ? cols / 8 : 0);
                rd[2 * n] = row[sm + 2 * b];
                rd[2 * n + 1] = row[sm + 2 * b + 1];
                if (b % 8 == 0) {
                    uint8_t *g = blk + LF::garea(b);
                    for (int j = 0; j < 4; ++j) g[4 * n + j] = row[sm + cols / 16 + 4 * (b >> 3) + j];
                }
            }
        }
}
// planar row strides (planar.hpp, unrounded parts + round16)
template <int F> size_t planar_stride(int cols) {
    size_t b = (size_t)cols / 2;
    if (F == F_Q5_0) b += cols / 8 + cols / 16;
    else if (F == F_IQ4_NL) b += cols / 16;
    else if (F == F_IQ4_XS) b += cols / 32 + cols / 128;
    else b += (F == F_Q5_K ? cols / 8 : 0) + cols / 16 + cols / 64;
    return (b + 15) / 16 * 16;
}
} // namespace hq

// ---- the independent reference (from the formats' definitions, the planar row itself) ----
static const int KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// centred integer code of input k (0..31) of block b of a planar row
template <int F> static int ref_code(const uint8_t *row, int cols, int b, int k) {
    const uint8_t byte = row[16 * b + (k & 15)];
    const int nib = k < 16 ? (byte & 0xF) : (byte >> 4);
    int hbit = 0;
    if (F == hq::F_Q5_0 || F == hq::F_Q5_K) hbit = (int)((hq::rd32(row + cols / 2 + 4 * b) >> k) & 1u);
    if (F == hq::F_IQ4_NL || F == hq::F_IQ4_XS) return KV_IQ4NL[nib];
    if (F == hq::F_Q4_K) return nib - 8;
    return (nib + 16 * hbit) - 16;
}
static uint32_t bf_of_int(int c) { return bits((float)c) >> 16; } // exact for |c| < 256
// the block's scale and offset by the planar decoders' fields (planar.hpp Q5_0P / IQ4_NLP / IQ4_XSP / QK_P)
template <int F> static void ref_scale(const uint8_t *row, int cols, int b, float &s, float &nm) {
    nm = 0.0f;
    if (F == hq::F_Q5_0) s = hq::h2f(hq::rd16(row + cols / 2 + cols / 8 + 2 * b));
    else if (F == hq::F_IQ4_NL) s = hq::h2f(hq::rd16(row + cols / 2 + 2 * b));
    else if (F == hq::F_IQ4_XS) s = hq::h2f(hq::rd16(row + cols / 2 + cols / 32 + 2 * (b >> 3))) * (float)(int8_t)row[cols / 2 + b];
    else {
        const size_t sm = (size_t)cols / 2 + (F == hq::F_Q5_K ? cols / 8 : 0);
        const uint32_t dm = hq::rd32(row + sm + cols / 16 + 4 * (b >> 3));
        s = hq::h2f(dm & 0xFFFFu) * (float)row[sm + 2 * b];
        const float m1 = hq::h2f(dm >> 16) * (float)row[sm + 2 * b + 1];
        nm = std::fma(s, F == hq::F_Q5_K ? 16.0f : 8.0f, -m1);
    }
}

static uint16_t bf_rn(float f) { const uint32_t u = bits(f); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static float bf_f(uint32_t b) { return fl((b & 0xFFFFu) << 16); }
// the model DPAS step (one row of A, one column of B, 16 products in k order); both deliveries use this one
static float dpas_model(float c, const uint16_t *a, const uint16_t *b) {
    for (int k = 0; k < 16; ++k) c = std::fma(bf_f(a[k]), bf_f(b[k]), c);
    return c;
}

// ---- X1: the schedule ----
static void test_schedule() {
    int idx = 0; // XFullQ: for h { load x0, x1, x2; mad x0, x1, x2 }
    for (int h = 0; h < 2; ++h)
        for (int q = 0; q < 3; ++q) {
            CHECK(xqd::chain_h(idx) == h && xqd::chain_q(idx) == q && xqd::chain_index(h, q) == idx, "CHAIN %d", idx);
            ++idx;
        }
    CHECK(idx == xqd::CHAIN_N, "CHAIN length");
    for (int nb : {36, 72}) {
        int folds = 0;
        for (int b = 0; b < nb; ++b) {
            CHECK(xqd::fold_after(b, nb) == ((b & 7) == 7 || b == nb - 1), "fold %d/%d", b, nb);
            folds += xqd::fold_after(b, nb);
        }
        CHECK(folds == (nb + 7) / 8, "folds %d for nb %d", folds, nb);
    }
    long n = 0;
    for (int cols : {1152, 2304}) {
        const int nb = cols / 32;
        // part strides: xP one token (E), xHp (km + 8) nff with km = 64, a padded one, the bench's
        for (size_t pp : {(size_t)cols, (size_t)72 * 1152, (size_t)72 * 2304, (size_t)cols + 64, (size_t)3 * cols + 8}) {
            for (int b0 = 0; b0 < nb; b0 += 2)
                for (int q = 0; q < 3; ++q) {
                    bool used[4] = {false, false, false, false};
                    for (int i = 0; i < 2; ++i)
                        for (int h = 0; h < 2; ++h) {
                            const int e = xqd::a4_elem(i, h);
                            CHECK(e >= 0 && e < 4 && !used[e], "a4_elem(%d, %d) = %d", i, h, e);
                            if (e >= 0 && e < 4) used[e] = true;
                            for (int l = 0; l < 16; ++l) {
                                CHECK(xqd::a4_off(b0, q, pp) + 16 * (size_t)e + l == xqd::a1_off(b0 + i, h, q, pp) + l,
                                      "us4 b0 %d i %d h %d q %d lane %d", b0, i, h, q, l);
                                ++n;
                            }
                        }
                    const int b1 = std::min(b0 + 2, nb - 2); // ALD 5's look-ahead read: inside the part's row
                    CHECK(b1 >= 0 && xqd::a4_off(b1, q, pp) >= (size_t)q * pp && xqd::a4_off(b1, q, pp) + 64 <= (size_t)q * pp + cols,
                          "ALD 5 read b0 %d", b0);
                    CHECK(xqd::a1_off(b0, 0, q, pp) == (size_t)q * pp + (size_t)(2 * b0) * 16, "a1_off");
                }
        }
    }
    alignas(64) static uint16_t buf[64];
    CHECK(xqd::a4_ok(buf, 2304, 2304) && xqd::a4_ok(buf, (size_t)72 * 1152, 1152), "a4_ok: the engine's strides");
    CHECK(!xqd::a4_ok(buf + 1, 2304, 2304) && !xqd::a4_ok(buf, 2306, 2304) && !xqd::a4_ok(buf, 2304, 2272) && !xqd::a4_ok(nullptr, 2304, 2304),
          "a4_ok: misaligned / odd strides rejected");
    CHECK(xqd::pack_pair(0x1234u, 0xABCDu) == 0xABCD1234u && xqd::pack_pair(0x1FFFFu, 1u) == 0x1FFFFu, "pack_pair");
    std::printf("X1 schedule: CHAIN, folds (nb 36 / 72), %ld us4 halfword addresses == the scalar reads', ALD 5 bounds, a4_ok\n", n);
}

// ---- X2: the B pack, every table index at every word place ----
template <int F> static long test_bpack_f(Fnv &dg) {
    using LF = hq::Lay<F>;
    std::vector<uint32_t> lut(hq::Lut<F>::N);
    for (int i = 0; i < hq::Lut<F>::N; ++i) lut[i] = hq::lut_pair<F>(i);
    long n = 0;
    std::mt19937 rng(5 + F);
    for (int j = 0; j < 8; ++j)
        for (int idx = 0; idx < hq::Lut<F>::N; ++idx)
            for (int st = 0; st < 2; ++st) {
                hq::QRaw r;
                for (int w = 0; w < 4; ++w) r.c[w] = (uint32_t)rng();
                r.hb = (uint32_t)rng(); r.rd = 0; r.gd = 0;
                // put idx's byte at word place j of step st, its two high bits at bits 2j, 2j + 1 of the step's half
                uint32_t &cw = r.c[2 * st + (j < 4 ? 0 : 1)];
                cw = (cw & ~(0xFFu << (8 * (j & 3)))) | ((uint32_t)(idx & 0xFF) << (8 * (j & 3)));
                if (LF::HB) r.hb = (r.hb & ~(3u << (16 * st + 2 * j))) | ((uint32_t)(idx >> 8) << (16 * st + 2 * j));
                uint32_t v[16], o[8];
                hq::bits16<F>(r, st, v, lut.data());
                hq::words<F>(r, st, o, lut.data());
                const int nlo = idx & 15, nhi = (idx >> 4) & 15, hlo = (idx >> 8) & 1, hhi = (idx >> 9) & 1;
                auto refc = [&](int nib, int hb) {
                    if (LF::NL) return KV_IQ4NL[nib];
                    if (F == hq::F_Q4_K) return nib - 8;
                    return nib + 16 * (LF::HB ? hb : 0) - 16;
                };
                const uint32_t ref = bf_of_int(refc(nlo, hlo)) | (bf_of_int(refc(nhi, hhi)) << 16);
                CHECK(o[j] == xqd::pack_pair(v[2 * j], v[2 * j + 1]), "%s B word %d idx %d: direct 0x%08x vs bits16 pack", hq::FNAME[F], j, idx, o[j]);
                CHECK(o[j] == ref, "%s B word %d idx %d: 0x%08x vs reference 0x%08x", hq::FNAME[F], j, idx, o[j], ref);
                for (int jj = 0; jj < 8; ++jj) CHECK(o[jj] == xqd::pack_pair(v[2 * jj], v[2 * jj + 1]), "%s B word %d", hq::FNAME[F], jj);
                dg.w32(o[j]);
                ++n;
            }
    return n;
}
static void test_bpack(Fnv &dg) {
    long n = test_bpack_f<hq::F_Q5_0>(dg) + test_bpack_f<hq::F_IQ4_NL>(dg) + test_bpack_f<hq::F_IQ4_XS>(dg) +
             test_bpack_f<hq::F_Q4_K>(dg) + test_bpack_f<hq::F_Q5_K>(dg);
    std::printf("X2 B pack: %ld (format, index, word place, step) cases: direct words == bits16's element pairs == reference\n", n);
}

// ---- X3 / X4: whole 16-row blocks through both deliveries ----
enum { XM_NONE, XM_TWO_CHAINS, XM_US4_ORDER, XM_HALVES, XM_FOLD4, XM_OFFSET_FIRST, XM_CHAIN_PER_STEP, XM_PART_ORDER, XM_N };
static const char *const XM_NAME[XM_N] = {"none", "two chains (c1 / c23)", "us4 element order 2h + i", "word halves swapped",
                                         "fold every 4 blocks", "offset fma before scale fma", "a chain per step", "parts x2, x1, x0"};
struct Blk {
    int cols;
    size_t pp;
    std::vector<uint8_t> xq;    // the 16-row block in the XQ layout
    std::vector<uint16_t> P;    // 3 parts at pp
    std::vector<float> X;       // block sums (KQ gate|up)
    bool kx;                    // apply the offset term (KQ and MODE != 1)
};
// the incumbent (XFullQ::body<1>): B element e of lane n = bits16 v[e] (input k = e), A element k = pk[k] per part
template <int F> static void inc_block(const Blk &bk, const uint32_t *lut, float *out) {
    using LF = hq::Lay<F>;
    const int nb = bk.cols / 32;
    float tot[16] = {}, gs[16] = {};
    for (int b = 0; b < nb; ++b) {
        hq::QRaw r[16];
        float s[16], nm[16], c[16];
        for (int n = 0; n < 16; ++n) { r[n] = hq::fetch<F>(bk.xq.data() + LF::unit(b), LF::GD ? (bk.xq.data() + LF::garea(b)) : nullptr, n); hq::scale<F>(r[n], s[n], nm[n]); c[n] = 0.0f; }
        for (int h = 0; h < 2; ++h) {
            uint16_t B[16][16]; // [lane n][k]
            for (int n = 0; n < 16; ++n) { uint32_t v[16]; hq::bits16<F>(r[n], h, v, lut); for (int e = 0; e < 16; ++e) B[n][e] = (uint16_t)v[e]; }
            uint16_t A[3][16];
            for (int q = 0; q < 3; ++q) for (int k = 0; k < 16; ++k) A[q][k] = bk.P[(size_t)q * bk.pp + (size_t)(2 * b + h) * 16 + k];
            for (int q = 0; q < 3; ++q) for (int n = 0; n < 16; ++n) c[n] = dpas_model(c[n], A[q], B[n]);
        }
        for (int n = 0; n < 16; ++n) {
            gs[n] = std::fma(s[n], c[n], gs[n]);
            if (bk.kx) gs[n] = std::fma(nm[n], bk.X[b], gs[n]);
        }
        if ((b & 7) == 7 || b == nb - 1) for (int n = 0; n < 16; ++n) { tot[n] = tot[n] + gs[n]; gs[n] = 0.0f; }
    }
    std::copy(tot, tot + 16, out);
}
// the direct body (XFullQD::body): B = the 8 words (k even: low half of word k / 2), A by ALD; xqd's schedule
template <int F> static void dir_block(const Blk &bk, const uint32_t *lut, int ald, int mut, float *out) {
    using LF = hq::Lay<F>;
    const int nb = bk.cols / 32;
    const uint16_t *pa = bk.P.data();
    float tot[16] = {}, gs[16] = {};
    uint16_t an[3][16][4] = {}, au[3][16][4] = {}; // [part][lane][element]
    auto read4 = [&](int b0, uint16_t (*dst)[16][4]) {
        for (int q = 0; q < 3; ++q) for (int l = 0; l < 16; ++l) for (int e = 0; e < 4; ++e) dst[q][l][e] = pa[xqd::a4_off(b0, q, bk.pp) + 16 * (size_t)e + l];
    };
    if (ald == 5) read4(0, an);
    for (int b0 = 0; b0 < nb; b0 += 2) {
        if (ald == 5) { std::memcpy(au, an, sizeof au); read4(std::min(b0 + 2, nb - 2), an); }
        if (ald == 4) read4(b0, au);
        for (int i = 0; i < 2; ++i) {
            const int b = b0 + i;
            hq::QRaw r[16];
            float s[16], nm[16], c[16], c23[16];
            for (int n = 0; n < 16; ++n) { r[n] = hq::fetch<F>(bk.xq.data() + LF::unit(b), LF::GD ? (bk.xq.data() + LF::garea(b)) : nullptr, n); hq::scale<F>(r[n], s[n], nm[n]); c[n] = 0.0f; c23[n] = 0.0f; }
            for (int h = 0; h < 2; ++h) {
                if (mut == XM_CHAIN_PER_STEP && h == 1) for (int n = 0; n < 16; ++n) { gs[n] = std::fma(s[n], c[n], gs[n]); c[n] = 0.0f; }
                uint16_t B[16][16];
                for (int n = 0; n < 16; ++n) {
                    uint32_t o[8];
                    hq::words<F>(r[n], h, o, lut);
                    for (int k = 0; k < 16; ++k) {
                        const uint32_t w = o[k / 2];
                        const bool hi = (k & 1) != (mut == XM_HALVES);
                        B[n][k] = (uint16_t)(hi ? w >> 16 : w & 0xFFFFu);
                    }
                }
                uint16_t A[3][16];
                for (int q = 0; q < 3; ++q)
                    for (int l = 0; l < 16; ++l) { // lane l = input l of the step
                        if (ald >= 4) {
                            const int e = mut == XM_US4_ORDER ? 2 * h + i : xqd::a4_elem(i, h);
                            A[q][l] = au[q][l][e];
                        } else A[q][l] = pa[xqd::a1_off(b, h, q, bk.pp) + l]; // ALD 0 (joint_matrix_load) and 1 (block read)
                    }
                for (int q = 0; q < 3; ++q) {
                    const int ci = xqd::chain_index(h, q), qq = mut == XM_PART_ORDER ? 2 - xqd::chain_q(ci) : xqd::chain_q(ci);
                    for (int n = 0; n < 16; ++n) {
                        if (mut == XM_TWO_CHAINS && qq != 0) c23[n] = dpas_model(c23[n], A[qq], B[n]);
                        else c[n] = dpas_model(c[n], A[qq], B[n]);
                    }
                }
            }
            for (int n = 0; n < 16; ++n) {
                if (mut == XM_TWO_CHAINS) c[n] = c[n] + c23[n];
                if (mut == XM_OFFSET_FIRST && bk.kx) { gs[n] = std::fma(nm[n], bk.X[b], gs[n]); gs[n] = std::fma(s[n], c[n], gs[n]); continue; }
                gs[n] = std::fma(s[n], c[n], gs[n]);
                if (bk.kx) gs[n] = std::fma(nm[n], bk.X[b], gs[n]);
            }
            const bool fold = mut == XM_FOLD4 ? ((b & 3) == 3 || b == nb - 1) : xqd::fold_after(b, nb);
            if (fold) for (int n = 0; n < 16; ++n) { tot[n] = tot[n] + gs[n]; gs[n] = 0.0f; }
        }
    }
    std::copy(tot, tot + 16, out);
}
// a random 16-row planar block of format F (realistic half scales, some extremes), its XQ layout, the decode check
template <int F> static Blk make_blk(int cols, bool kx, std::mt19937 &rng, int variant) {
    using LF = hq::Lay<F>;
    const size_t srb = hq::planar_stride<F>(cols);
    std::vector<uint8_t> rows(16 * srb);
    for (auto &x : rows) x = (uint8_t)rng();
    auto put_half = [&](uint8_t *p) { // a half in [2^-14, 2^-2] or (variant 1) any bits but Inf / NaN, sign random
        uint16_t h;
        if (variant == 1) { do h = (uint16_t)rng(); while (((h >> 10) & 31) == 31); }
        else h = (uint16_t)(((1 + rng() % 13) << 10) | (rng() & 0x3FF) | ((rng() & 1) << 15));
        std::memcpy(p, &h, 2);
    };
    for (int n = 0; n < 16; ++n) {
        uint8_t *row = rows.data() + n * srb;
        const int nb = cols / 32;
        if (F == hq::F_Q5_0) for (int b = 0; b < nb; ++b) put_half(row + cols / 2 + cols / 8 + 2 * b);
        if (F == hq::F_IQ4_NL) for (int b = 0; b < nb; ++b) put_half(row + cols / 2 + 2 * b);
        if (F == hq::F_IQ4_XS) for (int g = 0; g < cols / 256; ++g) put_half(row + cols / 2 + cols / 32 + 2 * g);
        if (F == hq::F_Q4_K || F == hq::F_Q5_K) {
            const size_t sm = (size_t)cols / 2 + (F == hq::F_Q5_K ? cols / 8 : 0);
            for (int b = 0; b < nb; ++b) { row[sm + 2 * b] &= 63; row[sm + 2 * b + 1] &= 63; } // 6-bit sc and m
            for (int g = 0; g < cols / 256; ++g) { put_half(row + sm + cols / 16 + 4 * g); put_half(row + sm + cols / 16 + 4 * g + 2); }
        }
    }
    Blk bk;
    bk.cols = cols;
    bk.pp = (size_t)cols + 64 * (size_t)(1 + variant);
    bk.xq.assign(LF::rb16(cols), 0);
    hq::repack16<F>(rows.data(), srb, cols, bk.xq.data());
    { // the XQ fetch / scale / B values == the planar row's definitions (every row, block, input)
        std::vector<uint32_t> lut(hq::Lut<F>::N);
        for (int i = 0; i < hq::Lut<F>::N; ++i) lut[i] = hq::lut_pair<F>(i);
        bool ok = true;
        for (int b = 0; b < cols / 32 && ok; ++b)
            for (int n = 0; n < 16 && ok; ++n) {
                const hq::QRaw r = hq::fetch<F>(bk.xq.data() + LF::unit(b), LF::GD ? (bk.xq.data() + LF::garea(b)) : nullptr, n);
                float s, nm, rs, rnm;
                hq::scale<F>(r, s, nm);
                ref_scale<F>(rows.data() + n * srb, cols, b, rs, rnm);
                ok = bits(s) == bits(rs) && bits(nm) == bits(rnm);
                for (int st = 0; st < 2 && ok; ++st) {
                    uint32_t v[16];
                    hq::bits16<F>(r, st, v, lut.data());
                    for (int k = 0; k < 16; ++k) ok = ok && v[k] == bf_of_int(ref_code<F>(rows.data() + n * srb, cols, b, 16 * st + k));
                }
                CHECK(ok, "%s cols %d: XQ layout block %d row %d != planar definition", hq::FNAME[F], cols, b, n);
            }
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    bk.P.assign(3 * bk.pp, 0xDEAD); // the gaps between parts hold poison (a wrong part stride reads it)
    for (int k = 0; k < cols; ++k) {
        float x = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f);
        if (k % 257 == 3) x = -0.0f;
        if (k % 263 == 7) x = std::ldexp(1.0f, -130);
        const uint16_t a = bf_rn(x);
        const float r1 = x - bf_f(a);
        const uint16_t b2 = bf_rn(r1), c2 = bf_rn(r1 - bf_f(b2));
        bk.P[k] = a; bk.P[bk.pp + k] = b2; bk.P[2 * bk.pp + k] = c2;
    }
    bk.kx = kx;
    bk.X.resize(cols / 32);
    for (auto &x : bk.X) x = nd(rng) * 4.0f;
    return bk;
}
struct XStat { long blocks = 0, sums = 0; };
template <int F> static void test_blocks_f(int cols, bool kx, int nblk, Fnv &dg, XStat &st, std::array<long, XM_N> &mut_diff) {
    std::vector<uint32_t> lut(hq::Lut<F>::N);
    for (int i = 0; i < hq::Lut<F>::N; ++i) lut[i] = hq::lut_pair<F>(i);
    std::mt19937 rng(1000 + 10 * F + cols);
    for (int it = 0; it < nblk; ++it) {
        const Blk bk = make_blk<F>(cols, kx, rng, it % 2);
        float ref[16], got[16];
        inc_block<F>(bk, lut.data(), ref);
        for (int n = 0; n < 16; ++n) dg.w32(bits(ref[n]));
        for (int ald : {0, 1, 4, 5}) {
            dir_block<F>(bk, lut.data(), ald, XM_NONE, got);
            const bool ok = !std::memcmp(ref, got, sizeof ref);
            CHECK(ok, "%s cols %d ALD %d block %d: direct sums differ (row 0: 0x%08x vs 0x%08x)", hq::FNAME[F], cols, ald, it, bits(ref[0]), bits(got[0]));
            st.sums += 16;
        }
        for (int mut = 1; mut < XM_N; ++mut) {
            dir_block<F>(bk, lut.data(), mut == XM_US4_ORDER ? 4 : 1, mut, got);
            mut_diff[mut] += std::memcmp(ref, got, sizeof ref) != 0;
        }
        ++st.blocks;
    }
}
static void test_blocks(Fnv &dg) {
    XStat st;
    std::array<long, XM_N> md{};
    // the engine's layers: gate|up (2,304 inputs, offsets for Q4_K / Q5_K), down (1,152)
    test_blocks_f<hq::F_Q5_K>(2304, true, 12, dg, st, md);  // layers 20, 21 gate|up
    test_blocks_f<hq::F_Q4_K>(2304, true, 12, dg, st, md);  // layer 22 gate|up
    test_blocks_f<hq::F_IQ4_XS>(2304, false, 12, dg, st, md); // layer 23 gate|up
    test_blocks_f<hq::F_Q5_0>(1152, false, 12, dg, st, md);  // layers 20-22 down
    test_blocks_f<hq::F_IQ4_NL>(1152, false, 12, dg, st, md); // layer 23 down
    test_blocks_f<hq::F_Q5_K>(2304, false, 4, dg, st, md);   // MODE 1-like (no offset) and the other shapes
    test_blocks_f<hq::F_Q5_0>(2304, false, 4, dg, st, md);
    test_blocks_f<hq::F_IQ4_NL>(2304, false, 4, dg, st, md);
    std::printf("X3 blocks: %ld blocks x ALD {0, 1, 4, 5}: %ld row sums, direct == incumbent bit for bit\n", st.blocks, st.sums);
    int caught = 0;
    for (int mut = 1; mut < XM_N; ++mut) {
        CHECK(md[mut] > 0, "XQ mutant %d (%s) not detected", mut, XM_NAME[mut]);
        caught += md[mut] > 0;
        std::printf("   X4 mutant %d %-30s differs on %ld/%ld blocks\n", mut, XM_NAME[mut], md[mut], st.blocks);
    }
    std::printf("X4 sensitivity: %d/%d XQ mutants detected\n", caught, XM_N - 1);
}

int main() {
#ifdef INK_NO_FMA
    std::puts("build mode=INK_NO_FMA (dt::MacBuild = MacSep)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacSep>, "MacBuild");
#else
    std::puts("build mode=fma (dt::MacBuild = MacFma)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacFma>, "MacBuild");
#endif
    { // the canary: 1 + 2^-23 squared minus its rounded square differs between a fused and a separate multiply-add
        volatile float a = 1.0f + 0x1p-23f, c = -(1.0f + 0x1p-22f);
        const float f = dt::MacFma{}(c, a, a), s = dt::MacSep{}(c, a, a), m = dt::MacBuild{}(c, a, a);
        CHECK(bits(f) != bits(s), "canary: fused and separate agree (0x%08x)", bits(f));
#ifdef INK_NO_FMA
        CHECK(bits(m) == bits(s), "canary: MacBuild is not the separate form");
#else
        CHECK(bits(m) == bits(f), "canary: MacBuild is not the fused form");
#endif
        std::printf("canary: fused 0x%08x, separate 0x%08x, this build 0x%08x\n", bits(f), bits(s), bits(m));
    }
    Fnv dr, dl, dx, db;
    test_network();
    test_lane_lemma(dl);
    const Corpus corpus = make_corpus();
    test_routes(corpus, dr);
    test_mutants(corpus);
    test_schedule();
    test_bpack(db);
    test_blocks(dx);
    std::printf("DIGEST route=%016llx lane=%016llx bpack=%016llx xq=%016llx\n", (unsigned long long)dr.h, (unsigned long long)dl.h,
                (unsigned long long)db.h, (unsigned long long)dx.h);
    std::printf("test_plain_r24: %lld checks, %d failures\n", cases, fails);
    std::puts(fails ? "test_plain_r24: FAIL" : "test_plain_r24: PASS");
    return fails ? 1 : 0;
}
