// Host-only ASan/UBSan checks for src/mix_live_opt.hpp (R16 Rank #1: MIX_NS_EXACT / MIX_NS_RMS). Nothing runs on a card.
// Build from inkling2, twice (FMA and -DINK_NO_FMA), and run both:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_mix_live.cpp -o /tmp/test_mix_live && /tmp/test_mix_live
//   g++ ... -DINK_NO_FMA tools/test_mix_live.cpp -o /tmp/test_mix_live_nofma && /tmp/test_mix_live_nofma
// The header is built with -DINK_MIX_LIVE_HOST_ONLY: its guards (live_reject, live_grid, live_kind, parse_arm) and its
// per-lane kernel phases (lane_load .. lane_norm_store) are the code under test; the phases run here lane by lane with
// a host Ops policy, the work-group sums between them modelled as the card does them (gemv.hpp sg_sum's xor butterfly
// lane by lane, lane 0's value per sub-group, the 16 added from 0.0f in sub-group order: fz::wg_sum_c), and the
// KIND_NORM_V4 transpose through a modelled local memory. The reference is an independent mirror of the incumbent,
// fz::mix_fused_v<9>'s INK_MIX_FAST branch (fused.hpp, role A, line by line: its 4 table pairs and 4 + 1 float4 reads
// per chunk, the clamped chunk 2, the run-time state selects, the direct float4 stores or the transpose).
// Checks:
//  1. guards: live_decide's route (ROUTE_MALFORMED / ROUTE_FALLBACK / ROUTE_LIVE) and live_reject for one changed field
//     at a time (arm, n, ns, ntok, nq, save role (slot, qall, a live block's slot), stride, alignment and presence of
//     states / query / table / outputs, table geometry, slot capacity incl. the entries past the blocks, warm work-groups
//     (sink, ranges: null, misaligned, empty), yp with several tokens, a query without a destination); every output
//     against every input range and the other outputs at byte granularity incl. touching-but-not-overlapping (a warm
//     range: the incumbent's; a query / weight / table entry, or one word over a state row: malformed); in place: an
//     output exactly on a state row is the incumbent's only with one work-group reading the states (1 query, 1 token,
//     no save role), malformed with 2-3 queries, 2-3 tokens or a save role (cross-group: Codex Audit #80b's nq 2,
//     ntok 1, out = st[0]) and for yl / yp / out off the row; the incumbent's grid in 64 bits (inc_groups: 2^31 role-B
//     groups of ntok 2^18 x NQA 2^16 malformed, INT_MAX well-formed, INT_MAX + 1 malformed); wrap-around; live_grid = the
//     incumbent's grid (nA + nB + nW, nB = 0) with the warm work-items a bijection, live_kind, parse_arm.
//  1b. the public dispatch decision: live_desc of host mirrors of fz::MixF / NormOut / Warm (the fields mix_live reads)
//     over real buffers, live_admit (a malformed call throws, *path set) and live_call; the bits below run the arms on
//     the Call of live_call after live_admit took the call, the incumbent mirror on its own Call.
//  2. bits: incumbent mirror vs MIX_NS_EXACT vs MIX_NS_RMS, NS 2..5 x ntok 1..8 x nq 1, 3 x 6 output modes (out; norm
//     y; y + yl; yl + yp; y + yl + yp + out; y without weight), t0 0 / 3 / 5, row stride 2304 / 2308, qi0 rotated, on
//     6 data sets (random with crafted channels; zeros / subnormals / overflow; +-Inf; one-payload NaN; NaN of several
//     payloads incl. signalling and negative; a zero current state with Inf / NaN scores), every output word (out, y,
//     yl, yp as 16-bit words) incl. red zones, each run under two poisons (untouched words must keep the poison).
//  3. loads: per lane, the arms read exactly the live channels of each live state once (no dummy read: no clamped
//     chunk, no current-state substitute, no table entry past the live blocks); the incumbent's extra reads counted.
//  4. sensitivity: 12 mutants of the incumbent mirror (state order reversed, st * (iv * p), descending sub-group fold,
//     lane 15 instead of lane 0, yl in plain order, o * (rs * w), no chunk 2, softmax sum reversed, table row without
//     t0, cis with eps, ss in reverse, mx from 0), each run on 8 configurations and again on them with only lane 0's
//     channels non-zero (the norm's sum is then one lane's: a one-ulp change of it reaches rs), and 2 of the arms'
//     policy (the other mac rounding; an extra dummy float4 read): each must be caught.
// Digests (FNV-1a/64 over every compared word): equal across the three in one build; FMA and -DINK_NO_FMA builds differ.
// INK_MIX_LIVE_HOST_ONLY is this file's, around the header's include only (not from the command line: -D would leave it
// defined for the whole file)
#ifdef INK_MIX_LIVE_HOST_ONLY
#error "test_mix_live.cpp defines INK_MIX_LIVE_HOST_ONLY itself around the include; build without -DINK_MIX_LIVE_HOST_ONLY"
#endif
#define INK_MIX_LIVE_HOST_ONLY 1
// (the header's #pragma unroll is clang's, for icpx; g++ ignores it, -Werror would refuse the unknown pragma)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#include "../src/mix_live_opt.hpp"
#pragma GCC diagnostic pop
#undef INK_MIX_LIVE_HOST_ONLY
// the header defines no macro (only its include guard pragma); these names would collide if it did
#if defined(MIX_NS_EXACT) || defined(MIX_NS_RMS) || defined(MIX_INCUMBENT) || defined(E) || defined(WG) || defined(LN) || \
    defined(NSG) || defined(MAXV) || defined(N4) || defined(NC4) || defined(NC4F) || defined(NS_MIN) || defined(NS_MAX) ||  \
    defined(KIND_OUT) || defined(KIND_NORM_V4) || defined(KIND_NORM_RMS) || defined(INK_NO_FMA_HOST) || defined(UNROLL) ||  \
    defined(MIXN) || defined(N_INC_MAX) || defined(T_LIM) || defined(SLOT_LIM) || defined(ROUTE_LIVE) || defined(ROUTE_FALLBACK) || \
    defined(ROUTE_MALFORMED) || defined(INK_MIX_LIVE_HOST_ONLY)
#error "mix_live_opt.hpp leaked a macro"
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using namespace ink::mlo;
int fails = 0;
long long nwords = 0, nconfigs = 0;
void fail(const char *file, int line, const std::string &m) {
    ++fails;
    if (fails <= 60) std::printf("FAIL %s:%d: %s\n", file, line, m.c_str());
}
#define CHECK(c, m) do { if (!(c)) fail(__FILE__, __LINE__, (m)); } while (0)
float bf(u32 u) { return std::bit_cast<float>(u); }
u32 fb(float f) { return std::bit_cast<u32>(f); }

// ---- the card's arithmetic -------------------------------------------------------------------------------------
float mac_fma(float acc, float a, float b) { return std::fma(a, b, acc); }
// acc + p with acc's NaN first (x86 addss acc, p), a * b likewise: g++ commutes an inlined float addition as it likes, and with two
// NaN operands of different payloads the result's payload then depends on each call site's operand order, not on the
// operation order under test (std::fma, a libm call, has no such freedom). The card's own payload rule is bench_mix_live's.
float add_lr(float acc, float p) {
    if (std::isnan(acc)) return bf(fb(acc) | 0x00400000u);
    if (std::isnan(p)) return bf(fb(p) | 0x00400000u);
    return acc + p;
}
float mul_lr(float a, float b) { // a * b with a's NaN first (likewise)
    if (std::isnan(a)) return bf(fb(a) | 0x00400000u);
    if (std::isnan(b)) return bf(fb(b) | 0x00400000u);
    return a * b;
}
float mac_sep(float acc, float a, float b) {
    volatile float p = mul_lr(a, b); // (a rounded product, then the addition: no contraction whatever the flags)
    return add_lr(acc, p);
}
#ifdef INK_NO_FMA
float mac(float acc, float a, float b) { return mac_sep(acc, a, b); }
float mac_other(float acc, float a, float b) { return mac_fma(acc, a, b); }
const char *BUILD = "INK_NO_FMA";
#else
float mac(float acc, float a, float b) { return mac_fma(acc, a, b); }
float mac_other(float acc, float a, float b) { return mac_sep(acc, a, b); }
const char *BUILD = "FMA";
#endif
u16 bf_rn(float f) { const u32 u = fb(f); return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); } // bfsplit.hpp
float bf_f(u16 b) { return bf((u32)b << 16); }
void split3_store(float v, u16 *p, size_t ps) {
    const u16 a = bf_rn(v);
    const float r1 = v - bf_f(a);
    const u16 b = bf_rn(r1);
    const u16 c = bf_rn(r1 - bf_f(b));
    p[0] = a; p[ps] = b; p[2 * ps] = c;
}
// gemv.hpp sg_sum, every lane: v += permute_group_by_xor(sg, v, o) for o = 8, 4, 2, 1 (own value first)
void butterfly(const float *in, float *out) {
    float v[LN];
    std::copy_n(in, LN, v);
    for (int o = LN / 2; o > 0; o >>= 1) {
        float nx[LN];
        for (int l = 0; l < LN; ++l) nx[l] = v[l] + v[l ^ o];
        std::copy_n(nx, LN, v);
    }
    std::copy_n(v, LN, out);
}
struct Mut; // incumbent-mirror mutants (below)
// fz::wg_sum_c / the score's fold: lane `pick` (0 on the card) of each sub-group's butterfly into slot sid, then
// t = 0.0f + slot 0 + ... + slot 15 (desc: the mutant's descending order)
float wg_fold(const float *v, int pick = 0, bool desc = false) {
    float slot[NSG];
    for (int k = 0; k < NSG; ++k) {
        float o[LN];
        butterfly(v + LN * k, o);
        slot[k] = o[pick];
    }
    float t = 0.0f;
    for (int i = 0; i < NSG; ++i) t += slot[desc ? NSG - 1 - i : i];
    return t;
}

// ---- load recording (the audit of check 3) -----------------------------------------------------------------------
struct Rec {
    bool on = false;
    int lane = -1;
    struct L { const float *p; int nf; int lane; };
    std::vector<L> loads;
    void note(const float *p, int nf) { if (on) loads.push_back({p, nf, lane}); }
} rec;

// the host policy (check 2 / 3): the card's operations, every read recorded
template <bool OTHER_MAC = false, bool EXTRA = false> struct HostOpsT {
    static float mac(float acc, float a, float b) { return OTHER_MAC ? mac_other(acc, a, b) : ::mac(acc, a, b); }
    static float exp(float v) { return std::exp(v); }
    static float fmax(float a, float b) { return std::fmax(a, b); }
    static float sqrt(float v) { return std::sqrt(v); }
    template <class I> static float ld(const float *p, I i) { rec.note(p + i, 1); return p[i]; }
    static void ld4(const float *p, size_t c4, float (&o)[4]) {
        rec.note(p + 4 * c4, 4);
        if (EXTRA) rec.note(p + 4 * c4, 4); // the mutant: one more read of the same float4 (a dummy load)
        for (int k = 0; k < 4; ++k) o[k] = p[4 * c4 + k];
    }
    template <class I> static void st(float *p, I i, float v) { p[i] = v; }
    static void st4(float *p, size_t c4, const float (&o)[4]) { for (int k = 0; k < 4; ++k) p[4 * c4 + k] = o[k]; }
    static void split3(float v, u16 *p, size_t ps) { split3_store(v, p, ps); }
};
using HostOps = HostOpsT<>;

// ---- buffers -----------------------------------------------------------------------------------------------------
template <class T> struct Buf {
    T *p = nullptr;
    size_t n = 0;
    Buf() = default;
    explicit Buf(size_t count) : n(count) {
        const size_t bytes = (count * sizeof(T) + 63) / 64 * 64;
        p = static_cast<T *>(std::aligned_alloc(64, bytes ? bytes : 64));
        if (!p) std::abort();
        std::memset(p, 0, count * sizeof(T));
    }
    Buf(const Buf &) = delete;
    Buf &operator=(const Buf &) = delete;
    Buf(Buf &&o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Buf &operator=(Buf &&o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
    ~Buf() { std::free(p); }
};
constexpr int T_ROWS = 16, NQA = 9, NSLOT = 6, RZ = 32, LDMAX = E + 4;
constexpr size_t XLF = 2560; // xlane_floats(2304)
struct World {
    Buf<float> st[NS_MAX], query, tinv, tsc, wts;
    Buf<float> out, y[NQ_MAX], yl[NQ_MAX];
    Buf<u16> yp[NQ_MAX];
    World() {
        for (auto &s : st) s = Buf<float>((size_t)T_ROWS * LDMAX + 64);
        query = Buf<float>((size_t)NQA * E);
        tinv = Buf<float>((size_t)NSLOT * T_ROWS);
        tsc = Buf<float>((size_t)NSLOT * T_ROWS * NQA);
        wts = Buf<float>((size_t)NQ_MAX * E);
        out = Buf<float>((size_t)NQ_MAX * NTOK_MAX * E + 2 * RZ);
        for (int j = 0; j < NQ_MAX; ++j) {
            y[j] = Buf<float>((size_t)NTOK_MAX * E + 2 * RZ);
            yl[j] = Buf<float>((size_t)NTOK_MAX * XLF + 2 * RZ);
            yp[j] = Buf<u16>((size_t)3 * E + 2 * RZ);
        }
    }
    void poison(u32 pw) {
        auto f = [&](Buf<float> &b) { for (size_t i = 0; i < b.n; ++i) b.p[i] = bf(pw); };
        f(out);
        for (int j = 0; j < NQ_MAX; ++j) {
            f(y[j]); f(yl[j]);
            for (size_t i = 0; i < yp[j].n; ++i) yp[j].p[i] = (u16)(pw ^ (u32)i);
        }
    }
    std::vector<u32> snap() const { // every output word (yp as 16-bit words)
        std::vector<u32> v;
        auto f = [&](const Buf<float> &b) { for (size_t i = 0; i < b.n; ++i) v.push_back(fb(b.p[i])); };
        f(out);
        for (int j = 0; j < NQ_MAX; ++j) {
            f(y[j]); f(yl[j]);
            for (size_t i = 0; i < yp[j].n; ++i) v.push_back(yp[j].p[i]);
        }
        return v;
    }
};

// ---- data sets -----------------------------------------------------------------------------------------------------
constexpr int ND = 6;
const char *dname[ND] = {"random + crafted", "zeros / subnormal / overflow", "+-Inf", "NaN (one payload)", "NaN (payloads)",
                         "zero current state, Inf / NaN scores"};
void fill(World &W, int data, int ld, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float sub = std::ldexp(1.0f, -140), dn = std::ldexp(1.0f, -149), tn = 1.5f * std::ldexp(1.0f, -126);
    const float qn = bf(0x7fc00000u), n1 = bf(0x7fc00001u), n2 = bf(0xffc00002u), sn = bf(0x7f800001u), inf = INFINITY;
    for (int s = 0; s < NS_MAX; ++s) {
        Buf<float> &b = W.st[s];
        for (size_t i = 0; i < b.n; ++i) b.p[i] = bf(0x5eadbeefu ^ (u32)i); // past the rows: never read
        const float sc = 0.25f + 0.5f * (float)(s % 5);
        for (int r = 0; r < T_ROWS; ++r)
            for (int c = 0; c < E; ++c) {
                float v = nd(rng) * sc;
                switch (c % 97) {
                case 5: v = -0.0f; break;
                case 17: v = (s + r) % 2 ? -0.0f : 0.0f; break;
                case 29: v = (s % 3 == 0 ? sub : -sub) * (float)(1 + r); break;
                case 41: v = s % 2 ? tn : -tn; break;
                case 53: v = s % 4 == 0 ? dn : (s % 4 == 1 ? -dn : 0.0f); break;
                default: break;
                }
                if (data == 1) {
                    if (c % 7 == 0) v = 0.0f;
                    else if (c % 7 == 1) v = (c & 8 ? -dn : dn) * (float)(1 + c % 5);
                    else if (c == 300 + s) v = 3e19f; // squares overflow: tot = Inf for this state
                }
                // +-Inf in block 0 only (state 0 is a block for every ns; an infinite current state makes every weight NaN)
                if (data == 2 && s == 0 && (c == 77 || c == 1500 || c == 2303)) v = (c + r) % 2 ? inf : -inf;
                if (data == 3 && s == 0 && c == 1000) v = qn;
                if (data == 4 && c % 401 == 3 + s) v = (s % 3 == 0) ? n1 : (s % 3 == 1 ? n2 : sn);
                if (data == 4 && c < 2) v = c == 0 ? n1 : n2; // two payloads in sub-group 0 of every state
                b.p[(size_t)r * ld + c] = v;
            }
    }
    for (size_t i = 0; i < W.query.n; ++i) W.query.p[i] = nd(rng);
    if (data == 3) W.query.p[E + 12] = qn;
    if (data == 4) { W.query.p[5] = n2; W.query.p[E + 7] = n1; }
    for (size_t i = 0; i < W.wts.n; ++i)
        W.wts.p[i] = i % 89 == 7 ? -0.0f : (i % 89 == 13 ? std::ldexp(1.0f, -130) : 1.0f + 0.1f * nd(rng));
    if (data == 4) W.wts.p[33] = sn;
    for (size_t i = 0; i < W.tinv.n; ++i) W.tinv.p[i] = 0.02f + 0.01f * std::fabs(nd(rng));
    for (size_t i = 0; i < W.tsc.n; ++i) W.tsc.p[i] = 40.0f * nd(rng); // scores of order 1 after 1 / sqrt(n)
    if (data == 5) {
        for (int s = 0; s < NS_MAX; ++s)
            if (s % 2 == 1)
                for (int r = 0; r < T_ROWS; ++r) std::fill_n(W.st[s].p + (size_t)r * ld, E, 0.0f);
        for (size_t i = 0; i < W.tsc.n; ++i) W.tsc.p[i] = i % 5 == 0 ? inf : (i % 5 == 1 ? -inf : (i % 5 == 2 ? qn : W.tsc.p[i]));
        for (size_t i = 0; i < W.tinv.n; ++i) W.tinv.p[i] = i % 3 == 0 ? -0.0f : (i % 3 == 1 ? std::ldexp(1.0f, -135) : W.tinv.p[i]);
    }
}

// the sensitivity runs' extra data set: every state zero except lane 0's nine channels (values 2^-11 .. 2^11), so the
// norm's sum of squares is lane 0's alone (a one-ulp change of one lane's sum, e.g. the ss order, is otherwise mostly
// lost in the 256 lanes' total). Its own generator: the other data streams are unchanged
void fill_one_lane(World &W, int ld) {
    std::mt19937 r(7);
    std::uniform_real_distribution<float> ud(0.5f, 2.0f);
    for (int s = 0; s < NS_MAX; ++s) {
        Buf<float> &b = W.st[s];
        std::fill_n(b.p, b.n, 0.0f);
        for (int row = 0; row < T_ROWS; ++row)
            for (int u = 0; u < MAXV; ++u) b.p[(size_t)row * ld + WG * u] = ud(r) * std::ldexp(1.0f, (u * 7) % 23 - 11);
    }
}

// ---- configurations ------------------------------------------------------------------------------------------------
enum Mode { M_OUT, M_NY, M_NYL, M_NFFN, M_NALL, M_NNOW, M_COUNT };
const char *mname[M_COUNT] = {"out", "norm y", "norm y+yl", "norm yl+yp", "norm all+out", "norm no weight"};
struct Cfg { int ns, nq, ntok, t0, mode, ld, qi0, data; float eps; };
bool normed(const Cfg &c) { return c.mode != M_OUT; }
bool has_out(const Cfg &c) { return c.mode == M_OUT || c.mode == M_NALL; }
float *outp(World &W, const Cfg &c) { return has_out(c) ? W.out.p + RZ : nullptr; }
Call call_of(World &W, const Cfg &c) {
    Call k;
    for (int s = 0; s < c.ns; ++s) k.st[s] = W.st[s].p;
    for (int b = 0; b + 1 < c.ns; ++b) k.slot[b] = b + 1;
    k.query = W.query.p + (size_t)c.qi0 * E;
    k.tinv = W.tinv.p; k.tsc = W.tsc.p; k.T = T_ROWS; k.NQA = NQA; k.qi0 = c.qi0; k.t0 = c.t0; k.ntok = c.ntok; k.n = E;
    k.ld = (size_t)c.ld; k.out = outp(W, c); k.eps = c.eps;
    if (normed(c))
        for (int j = 0; j < c.nq; ++j) {
            k.w[j] = c.mode == M_NNOW ? nullptr : W.wts.p + (size_t)j * E;
            if (c.mode != M_NFFN) k.y[j] = W.y[j].p + RZ;
            if (c.mode == M_NYL || c.mode == M_NFFN || c.mode == M_NALL) k.yl[j] = W.yl[j].p + RZ;
            if ((c.mode == M_NFFN || c.mode == M_NALL) && c.ntok == 1) k.yp[j] = W.yp[j].p + RZ;
        }
    return k;
}
LiveDesc desc_of(const Call &k, int arm, int ns, int nq, bool norm) {
    LiveDesc d;
    d.arm = arm; d.ns = ns; d.nq = nq; d.ntok = k.ntok; d.n = k.n; d.t0 = k.t0; d.mk_slot = -1; d.T = k.T; d.NQA = k.NQA;
    d.qi0 = k.qi0; d.slot_cap = NSLOT; d.ld = k.ld; d.norm = norm;
    auto u = [](const void *p) { return reinterpret_cast<uintptr_t>(p); };
    for (int s = 0; s < ns; ++s) d.st[s] = u(k.st[s]);
    for (int b = 0; b + 1 < ns; ++b) d.slot[b] = k.slot[b];
    d.query = u(k.query); d.tinv = u(k.tinv); d.tsc = u(k.tsc); d.out = u(k.out);
    for (int j = 0; j < NQ_MAX; ++j) { d.y[j] = u(k.y[j]); d.w[j] = u(k.w[j]); d.yl[j] = u(k.yl[j]); d.yp[j] = u(k.yp[j]); }
    return d;
}
// host mirrors of fz::MixF, fz::NormOut and fz::WarmSet / fz::Warm (fused.hpp, warm.hpp: the fields live_desc /
// live_call read, the same names and array lengths)
struct HMixF {
    const float *st[MIXN] = {}; int ns = 0;
    int slot[MIXN] = {};
    const float *query = nullptr; int nq = 0, qi0 = 0;
    float *tinv = nullptr, *tsc = nullptr; int T = 0, NQA = 0;
    int t0 = 0;
    int mk_slot = -1;
    const u64 *qall = nullptr;
};
struct HNormOut { float *y[NQ_MAX]; const float *w[NQ_MAX]; float *yl[NQ_MAX]; u16 *yp[NQ_MAX]; };
struct HWarmSet { const std::uint8_t *p[WARM_MAX] = {}; size_t n[WARM_MAX] = {}; int k = 0; };
struct HWarm { HWarmSet s; int nwg = 0; u32 *sink = nullptr; };
// the call of a configuration as an engine caller builds it (the arms' input: live_desc / live_admit / live_call)
HMixF mixf_of(World &W, const Cfg &c) {
    HMixF a;
    for (int s = 0; s < c.ns; ++s) a.st[s] = W.st[s].p;
    for (int b = 0; b + 1 < c.ns; ++b) a.slot[b] = b + 1;
    a.ns = c.ns;
    a.query = W.query.p + (size_t)c.qi0 * E; a.nq = c.nq; a.qi0 = c.qi0;
    a.tinv = W.tinv.p; a.tsc = W.tsc.p; a.T = T_ROWS; a.NQA = NQA; a.t0 = c.t0;
    return a;
}
HNormOut normout_of(World &W, const Cfg &c) {
    HNormOut o{};
    for (int j = 0; j < c.nq; ++j) {
        o.w[j] = c.mode == M_NNOW ? nullptr : W.wts.p + (size_t)j * E;
        if (c.mode != M_NFFN) o.y[j] = W.y[j].p + RZ;
        if (c.mode == M_NYL || c.mode == M_NFFN || c.mode == M_NALL) o.yl[j] = W.yl[j].p + RZ;
        if ((c.mode == M_NFFN || c.mode == M_NALL) && c.ntok == 1) o.yp[j] = W.yp[j].p + RZ;
    }
    return o;
}

// ---- the incumbent: fz::mix_fused_v<9>'s fast branch for role A (mk_slot < 0), line by line ----------------------
struct Mut {
    bool rev_states = false, fuse_prod = false, fold_desc = false, lane15 = false, yl_plain = false, w_order = false,
         no_tail = false, sum_rev = false, table_no_t0 = false, cis_eps = false, ss_rev = false, mx_zero = false;
};
struct IncCount { long st_f4 = 0, st_dummy_f4 = 0, tab = 0, tab_dummy = 0; };
void incumbent(const Call &k, int ns, int nq, bool norm, const Mut &m, IncCount *cnt = nullptr) {
    constexpr int MIX_LIVE = 5, NB = MIX_LIVE - 1, MV = 9;
    const int n = k.n, ntok = k.ntok, cs = ns - 1, nA = nq * ntok;
    const size_t ld = k.ld;
    float *out = k.out;
    // direct: fv, no norm, a 16-byte aligned out not overlapping a state (the arms' calls: always when !norm)
    const bool direct = !norm && out && reinterpret_cast<uintptr_t>(out) % 16 == 0;
    const int pick = m.lane15 ? LN - 1 : 0;
    for (int g = 0; g < nA; ++g) {
        struct L { float xv[MV], qv0[MV], wv[MV], tiv[MIX_LIVE], tsv[MIX_LIVE], o[3][4], ov[MV]; };
        std::vector<L> Ls(WG);
        std::vector<float> part(WG);
        const int t = g % ntok, at = k.t0 + t, j = g / ntok;
        const float *x = k.st[cs] + (size_t)at * ld;
        const float *qp0 = k.query ? k.query + (size_t)j * n : x;
        const float *w = norm ? k.w[j] : nullptr;
        for (int l = 0; l < WG; ++l) {
            L &s = Ls[l];
            for (int u = 0; u < MV; ++u) {
                const int i = l + WG * u;
                s.xv[u] = i < n ? x[i] : 0.0f;
                s.qv0[u] = i < n ? qp0[i] : 0.0f;
                s.wv[u] = (w && i < n) ? w[i] : 0.0f;
            }
            for (int b = 0; b < NB; ++b) { // fv: the MIX_LIVE - 1 blocks it can have (slot 0 past them)
                const int slot = b < cs ? k.slot[b] : 0;
                const size_t row = (size_t)slot * k.T + (m.table_no_t0 ? t : at);
                s.tiv[b] = k.tinv[row];
                s.tsv[b] = k.tsc[row * k.NQA + k.qi0 + j];
                if (cnt) { cnt->tab += 2; cnt->tab_dummy += b < cs ? 0 : 2; }
            }
            float acc = 0.0f;
            for (int u = 0; u < MV; ++u) if (l + WG * u < n) acc = mac(acc, s.xv[u], s.xv[u]);
            part[l] = acc;
        }
        const float tot = wg_fold(part.data(), pick);
        const float cis = 1.0f / std::sqrt(tot / n + (m.cis_eps ? k.eps : 1e-6f));
        float iv[MIX_LIVE], scr[MIX_LIVE];
        for (int l = 0; l < WG; ++l) {
            float dd = 0.0f;
            for (int u = 0; u < MV; ++u) if (l + WG * u < n) dd = mac(dd, (Ls[l].xv[u] * cis), Ls[l].qv0[u]);
            part[l] = dd;
        }
        const float csc = wg_fold(part.data(), pick);
        // (iv / scr / p are uniform: lane 0's table reads stand for every lane's, they read the same words)
        for (int s = 0; s < MIX_LIVE; ++s) {
            iv[s] = (s < NB && s < cs) ? Ls[0].tiv[s] : 0.0f;
            scr[s] = (s < NB && s < cs) ? Ls[0].tsv[s] : 0.0f;
        }
        for (int s = 0; s < MIX_LIVE; ++s) if (s == cs) { iv[s] = cis; scr[s] = csc; }
        float scale = 1.0f / std::sqrt((float)n), mx = m.mx_zero ? 0.0f : -INFINITY;
        for (int s = 0; s < MIX_LIVE; ++s) if (s < ns) mx = std::fmax(mx, scr[s] * scale);
        float p[MIX_LIVE], sum = 0.0f;
        for (int s = 0; s < MIX_LIVE; ++s) { p[s] = 0.0f; if (s < ns) p[s] = std::exp(scr[s] * scale - mx); }
        for (int q = 0; q < MIX_LIVE; ++q) {
            const int s = m.sum_rev ? MIX_LIVE - 1 - q : q;
            if (s < ns) sum += p[s];
        }
        float isum = 1.0f / sum;
        for (int s = 0; s < MIX_LIVE; ++s) p[s] *= isum;
        constexpr int NCI = (MV * WG / 4 + WG - 1) / WG;
        const int n4 = n / 4;
        const size_t ro = (size_t)at * ld;
        std::vector<float> slo((size_t)MV * WG, bf(0x7fbadbadu));
        for (int l = 0; l < WG; ++l) {
            L &s = Ls[l];
            float sv[NCI][NB][4];
            for (int c = 0; c < NCI; ++c) {
                const int c4 = l + WG * c;
                const size_t c4c = (size_t)(c4 < n4 ? c4 : n4 - 1);
                for (int b = 0; b < NB; ++b) {
                    const float *src = b < cs ? k.st[b] + ro : x;
                    for (int q = 0; q < 4; ++q) sv[c][b][q] = src[4 * c4c + q];
                    if (cnt) { ++cnt->st_f4; cnt->st_dummy_f4 += (c4 >= n4 || b > cs) ? 1 : 0; }
                }
            }
            // the current state of MIX_LIVE states: its own second batch (sw), read after the first
            float sw[NCI][4];
            if (cs == NB)
                for (int c = 0; c < NCI; ++c) {
                    const int c4 = l + WG * c;
                    const size_t c4c = (size_t)(c4 < n4 ? c4 : n4 - 1);
                    for (int q = 0; q < 4; ++q) sw[c][q] = x[4 * c4c + q];
                    if (cnt) { ++cnt->st_f4; cnt->st_dummy_f4 += c4 >= n4 ? 1 : 0; }
                }
            // o = mac(o, st_b * iv_b, p_b) for b = 0 .. cs (the mutant: the first two swapped)
            for (int c = 0; c < NCI; ++c)
                for (int q = 0; q < 4; ++q) {
                    float o = 0.0f;
                    for (int bb = 0; bb <= cs; ++bb) {
                        const int b = m.rev_states ? (cs - bb) : bb;
                        const float v = b < NB ? sv[c][b][q] : sw[c][q];
                        o = m.fuse_prod ? mac(o, v, iv[b] * p[b]) : mac(o, (v * iv[b]), p[b]);
                    }
                    s.o[c][q] = o;
                }
        }
        if (direct) {
            float *orow = out + ((size_t)j * ntok + t) * n;
            for (int l = 0; l < WG; ++l)
                for (int c = 0; c < NCI; ++c) {
                    const int c4 = l + WG * c;
                    if (m.no_tail && c == NCI - 1) continue;
                    if (c4 < n4) for (int q = 0; q < 4; ++q) orow[4 * c4 + q] = Ls[l].o[c][q];
                }
            continue;
        }
        for (int l = 0; l < WG; ++l)
            for (int c = 0; c < NCI; ++c) {
                const int c4 = l + WG * c;
                if (m.no_tail && c == NCI - 1) continue;
                if (c4 < n4) for (int q = 0; q < 4; ++q) slo[4 * c4 + q] = Ls[l].o[c][q];
            }
        // (barrier)
        for (int l = 0; l < WG; ++l) {
            L &s = Ls[l];
            for (int u = 0; u < MV; ++u) { const int i = l + WG * u; s.ov[u] = i < n ? slo[i] : 0.0f; }
            float ss = 0.0f;
            for (int uu = 0; uu < MV; ++uu) {
                const int u = m.ss_rev ? MV - 1 - uu : uu;
                const int i = l + WG * u;
                if (i < n) {
                    if (out) out[((size_t)j * ntok + t) * n + i] = s.ov[u];
                    ss = mac(ss, s.ov[u], s.ov[u]);
                }
            }
            part[l] = ss;
        }
        if (!norm) continue;
        const float tot2 = wg_fold(part.data(), pick, m.fold_desc);
        const float rs = 1.0f / std::sqrt(tot2 / n + k.eps);
        float *yr = k.y[j] ? k.y[j] + (size_t)t * n : nullptr;
        float *ylr = k.yl[j] ? k.yl[j] + (size_t)t * ink::xlane_floats(n) : nullptr;
        for (int l = 0; l < WG; ++l)
            for (int u = 0; u < MV; ++u) {
                const int i = l + WG * u;
                if (i < n) {
                    const float v = w ? (m.w_order ? Ls[l].ov[u] * (rs * Ls[l].wv[u]) : (Ls[l].ov[u] * rs) * Ls[l].wv[u]) : Ls[l].ov[u] * rs;
                    if (yr) yr[i] = v;
                    if (ylr) ylr[m.yl_plain ? (size_t)i : ink::xlane_at(i)] = v;
                    if (k.yp[j]) split3_store(v, k.yp[j] + i, (size_t)n);
                }
            }
    }
}

// ---- the arms: the header's phases, the kernel's sequence (mix_live_opt.hpp live_launch) ------------------------
template <class Ops, int NS> void arm_run(const Call &k, int kind, int nA, bool audit) {
    std::vector<Lane<NS>> Ls(WG);
    std::vector<float> part(WG);
    for (int g = 0; g < nA; ++g) {
        auto lane = [&](int l) { rec.lane = audit ? g * WG + l : -1; };
        for (int l = 0; l < WG; ++l) {
            lane(l);
            part[l] = kind == KIND_OUT ? lane_load<Ops, NS, false>(k, g, l, Ls[l]) : lane_load<Ops, NS, true>(k, g, l, Ls[l]);
        }
        const float tot = wg_fold(part.data());
        for (int l = 0; l < WG; ++l) { lane(l); part[l] = lane_cur_dot<Ops, NS>(k, tot, Ls[l]); }
        const float csc = wg_fold(part.data());
        for (int l = 0; l < WG; ++l) lane_softmax<Ops, NS>(k, csc, Ls[l]);
        if (kind == KIND_OUT) {
            for (int l = 0; l < WG; ++l) { lane(l); lane_mix_v4<Ops, NS>(k, g, l, Ls[l]); }
            for (int l = 0; l < WG; ++l) lane_store_v4<Ops, NS>(k, g, l, Ls[l]);
            continue;
        }
        if (kind == KIND_NORM_V4) {
            std::vector<float> slo(E, bf(0x7fbadbadu));
            for (int l = 0; l < WG; ++l) { lane(l); lane_mix_v4<Ops, NS>(k, g, l, Ls[l]); }
            for (int l = 0; l < WG; ++l)
                for (int cc = 0; cc < NC4; ++cc) {
                    if (!chunk_live(cc, l)) continue;
                    for (int q = 0; q < 4; ++q) slo[4 * (l + WG * cc) + q] = Ls[l].o4[cc][q];
                }
            // (barrier)
            for (int l = 0; l < WG; ++l)
                for (int u = 0; u < MAXV; ++u) Ls[l].ov[u] = slo[l + WG * u];
        } else {
            for (int l = 0; l < WG; ++l) { lane(l); lane_mix_rms<Ops, NS>(k, g, l, Ls[l]); }
        }
        for (int l = 0; l < WG; ++l) part[l] = lane_out_ss<Ops, NS>(k, g, l, Ls[l]);
        const float tot2 = wg_fold(part.data());
        for (int l = 0; l < WG; ++l) lane_norm_store<Ops, NS>(k, g, l, Ls[l], tot2);
    }
    rec.lane = -1;
}
template <class Ops> void arm_dispatch(const Call &k, int ns, int kind, int nA, bool audit = false) {
    switch (ns) {
    case 2: arm_run<Ops, 2>(k, kind, nA, audit); break;
    case 3: arm_run<Ops, 3>(k, kind, nA, audit); break;
    case 4: arm_run<Ops, 4>(k, kind, nA, audit); break;
    case 5: arm_run<Ops, 5>(k, kind, nA, audit); break;
    default: std::abort();
    }
}

u64 fnv(u64 h, const std::vector<u32> &v) {
    for (u32 w : v)
        for (int b = 0; b < 4; ++b) { h ^= (w >> (8 * b)) & 0xffu; h *= 0x100000001b3ull; }
    return h;
}
long diff_words(const std::vector<u32> &a, const std::vector<u32> &b) {
    long n = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) n += a[i] != b[i];
    return n;
}
const u32 POISON[2] = {0xffffffffu, 0x5a5a5a5au};

// one configuration: the incumbent and both arms under both poisons; returns the incumbent's words (poison 0)
struct RunOut { std::vector<u32> inc[2], ex[2], rms[2]; };
RunOut run_all(World &W, const Cfg &c, const Mut &m = {}, int mut_arm = 0) {
    RunOut r;
    const Call k = call_of(W, c);
    const int nA = c.nq * c.ntok;
    for (int pz = 0; pz < 2; ++pz) {
        W.poison(POISON[pz]);
        incumbent(k, c.ns, c.nq, normed(c), m);
        r.inc[pz] = W.snap();
        for (int arm : {MIX_NS_EXACT, MIX_NS_RMS}) {
            W.poison(POISON[pz]);
            // the public decision on the caller's structs (mix_live's sequence without the submission)
            const HMixF hm = mixf_of(W, c);
            const HNormOut hn = normout_of(W, c);
            const HNormOut *hp = normed(c) ? &hn : nullptr;
            MixLivePath p;
            try {
                p = live_admit(live_desc(arm, hm, NSLOT, (size_t)c.ld, outp(W, c), hp, E, c.ntok, HWarm{}));
            } catch (const std::exception &e) {
                CHECK(false, std::string("test call malformed: ") + e.what());
                continue;
            }
            CHECK(p.live && p.route == ROUTE_LIVE && p.ns == c.ns, std::string("test call not taken: ") + (p.why ? p.why : ""));
            CHECK(p.kind == (!normed(c) ? KIND_OUT : arm == MIX_NS_RMS ? KIND_NORM_RMS : KIND_NORM_V4), "test call kind");
            CHECK(live_reject(desc_of(k, arm, c.ns, c.nq, normed(c))) == nullptr, "desc_of call refused");
            if (!p.live) continue;
            const Call kc = live_call(hm, (size_t)c.ld, outp(W, c), hp, c.eps, E, c.ntok);
            if (mut_arm == 1) arm_dispatch<HostOpsT<true, false>>(kc, c.ns, p.kind, nA);
            else arm_dispatch<HostOps>(kc, c.ns, p.kind, nA);
            (arm == MIX_NS_EXACT ? r.ex : r.rms)[pz] = W.snap();
        }
    }
    return r;
}

// ---- 1. guards -----------------------------------------------------------------------------------------------------
const char *route_name(int r) { return r == ROUTE_LIVE ? "live" : r == ROUTE_FALLBACK ? "fallback" : r == ROUTE_MALFORMED ? "malformed" : "?"; }
// d's route (live_decide) is want; live_reject and live_admit agree with it
void expect_route(const LiveDesc &d, int want, const std::string &what) {
    const MixLivePath p = live_decide(d);
    CHECK(p.route == want, what + ": route " + route_name(p.route) + " (" + (p.why ? p.why : "-") + "), want " + route_name(want));
    const char *rj = live_reject(d);
    CHECK((p.route == ROUTE_LIVE) == (rj == nullptr), what + ": live_reject disagrees");
    CHECK(p.live == (p.route == ROUTE_LIVE) && (p.route == ROUTE_LIVE) == (p.why == nullptr), what + ": path fields");
    bool threw = false;
    MixLivePath q;
    try { (void)live_admit(d, &q); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw == (p.route == ROUTE_MALFORMED) && q.route == p.route, what + ": live_admit threw " + (threw ? "" : "not ") + "for route " +
                                                                           route_name(p.route));
}
void test_guards() {
    const int f0 = fails;
    // a valid call on synthetic addresses (nothing is read): 12 state slots at 1 MiB apart from 256 MiB, the rest below
    const uintptr_t B = (uintptr_t)1 << 32;
    constexpr int CAP = 8;
    auto base = [&](int arm, int ns, int nq, int ntok, bool norm) {
        LiveDesc d;
        d.arm = arm; d.ns = ns; d.nq = nq; d.ntok = ntok; d.n = E; d.t0 = 2; d.mk_slot = -1; d.T = 16; d.NQA = 9; d.qi0 = 1;
        d.slot_cap = CAP; d.ld = E; d.norm = norm;
        for (int s = 0; s < ns; ++s) d.st[s] = B + 0x10000000 + (uintptr_t)s * (1 << 20);
        for (int b = 0; b + 1 < ns; ++b) d.slot[b] = b + 1;
        d.query = B + 0x800000; d.tinv = B + 0x900000; d.tsc = B + 0xa00000; d.qall = B + 0xb00000;
        if (!norm) d.out = B + 0x1000000;
        else
            for (int j = 0; j < nq; ++j) {
                d.y[j] = B + 0x2000000 + (uintptr_t)j * 0x100000; d.w[j] = B + 0x3000000 + (uintptr_t)j * 0x10000;
                d.yl[j] = B + 0x4000000 + (uintptr_t)j * 0x100000;
                if (ntok == 1) d.yp[j] = B + 0x5000000 + (uintptr_t)j * 0x10000;
            }
        d.nW = 12; d.sink = B + 0x6000000; d.wk = 2; d.wp[0] = B + 0x7000000; d.wn[0] = 2 << 20; d.wp[1] = B + 0x8000000; d.wn[1] = 1 << 20;
        return d;
    };
    int nacc = 0;
    for (int arm : {MIX_NS_EXACT, MIX_NS_RMS})
        for (int ns = NS_MIN; ns <= NS_MAX; ++ns)
            for (int nq : {1, 2, 3})
                for (int ntok = 1; ntok <= NTOK_MAX; ++ntok)
                    for (bool norm : {false, true}) {
                        const LiveDesc d = base(arm, ns, nq, ntok, norm);
                        const char *why = live_reject(d);
                        CHECK(!why, std::string("valid call refused: ") + (why ? why : ""));
                        expect_route(d, ROUTE_LIVE, "valid call");
                        nacc += !why;
                        const LiveGrid gr = live_grid(d);
                        // the incumbent: nA + nB + nW, nB = mk_slot >= 0 ? ntok * ngq : 0
                        CHECK(gr.nA == nq * ntok && gr.nW == d.nW && gr.groups == nq * ntok + 0 + d.nW, "grid");
                        CHECK(live_kind(d) == (!norm ? KIND_OUT : arm == MIX_NS_RMS ? KIND_NORM_RMS : KIND_NORM_V4), "kind");
                    }
    // the warm work-items: g in [nA, nA + nW), l in [0, 256) -> (g - nA) * 256 + l covers [0, nW * 256) once
    for (int nA : {1, 3, 24})
        for (int nW : {0, 1, 12}) {
            std::vector<int> seen((size_t)nW * WG, 0);
            for (int g = nA; g < nA + nW; ++g)
                for (int l = 0; l < WG; ++l) ++seen[(size_t)(g - nA) * WG + l];
            CHECK(std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }), "warm work-items");
        }
    // one field at a time: the route each change must take
    constexpr int M = ROUTE_MALFORMED, F = ROUTE_FALLBACK, L = ROUTE_LIVE;
    auto all_states = [&](LiveDesc &d, int ns) { // ns states and their blocks' slots, all well-formed
        d.ns = ns;
        for (int s = 0; s < ns; ++s) d.st[s] = B + 0x10000000 + (uintptr_t)s * (1 << 20);
        for (int b = 0; b < MIXN; ++b) d.slot[b] = b + 1 < ns ? (b % (CAP - 1)) + 1 : 0;
    };
    struct R { const char *what; std::function<void(LiveDesc &)> f; bool norm; int route; };
    std::vector<R> rs = {
        // fallbacks: well-formed calls outside the arms' domain (fz::mix_fused runs them)
        {"arm 0", [](LiveDesc &d) { d.arm = MIX_INCUMBENT; }, false, F},
        {"n 2300", [](LiveDesc &d) { d.n = 2300; }, false, F},
        {"n 3072", [](LiveDesc &d) { d.n = 3072; }, true, F},
        {"ns 1", [](LiveDesc &d) { d.ns = 1; }, false, F},
        {"ns 6", [&](LiveDesc &d) { all_states(d, 6); }, true, F},
        {"ns 12", [&](LiveDesc &d) { all_states(d, 12); }, false, F},
        {"ntok 9", [](LiveDesc &d) { d.ntok = 9; }, false, F},
        {"ntok 14", [](LiveDesc &d) { d.ntok = 14; }, false, F},
        {"save role", [](LiveDesc &d) { d.mk_slot = CAP - 1; }, true, F},
        {"save role at slot 0 (past the blocks)", [](LiveDesc &d) { d.mk_slot = 0; }, false, F},
        {"save only (nq 0)", [](LiveDesc &d) { d.nq = 0; d.mk_slot = CAP - 1; }, false, F},
        {"ld 2300", [](LiveDesc &d) { d.ld = 2300; }, false, F},
        {"ld 2306", [](LiveDesc &d) { d.ld = 2306; }, true, F},
        {"ld 0", [](LiveDesc &d) { d.ld = 0; }, false, F},
        {"state 0 +4 B", [](LiveDesc &d) { d.st[0] += 4; }, false, F},
        {"current +8 B", [](LiveDesc &d) { d.st[d.ns - 1] += 8; }, true, F},
        {"state 1 +12 B", [](LiveDesc &d) { d.st[1] += 12; }, true, F},
        {"mix_out without out", [](LiveDesc &d) { d.out = 0; }, false, F},
        {"mix_out out +4 B", [](LiveDesc &d) { d.out += 4; }, false, F},
        {"mix_out out +8 B", [](LiveDesc &d) { d.out += 8; }, false, F},
        {"norm without a destination for query 0", [](LiveDesc &d) { d.y[0] = d.yl[0] = d.yp[0] = 0; }, true, F},
        {"norm without any destination", [](LiveDesc &d) { for (int j = 0; j < NQ_MAX; ++j) d.y[j] = d.yl[j] = d.yp[j] = 0; }, true, F},
        // taken: no destination for query 0 but out (every query's rows), no warm work-groups (the ranges unread)
        {"norm with only out for query 0", [](LiveDesc &d) { d.y[0] = d.yl[0] = d.yp[0] = 0; d.out = (uintptr_t)1 << 40; }, true, L},
        {"no warm work-groups, junk ranges", [](LiveDesc &d) { d.nW = 0; d.sink = 0; d.wk = 11; d.wp[0] = 0; d.wn[1] = 0; }, false, L},
        // malformed: refused before any launch in every arm
        {"arm 3", [](LiveDesc &d) { d.arm = 3; }, true, M},
        {"arm -1", [](LiveDesc &d) { d.arm = -1; }, false, M},
        {"n 0", [](LiveDesc &d) { d.n = 0; }, false, M},
        {"n 3073", [](LiveDesc &d) { d.n = 3073; }, true, M},
        {"ns 0", [](LiveDesc &d) { d.ns = 0; }, false, M},
        {"ns 13", [](LiveDesc &d) { d.ns = 13; }, false, M},
        {"ns 6, state 5 missing", [](LiveDesc &d) { d.ns = 6; d.st[4] = d.st[3] + (1 << 20); }, true, M},
        {"ntok 0", [](LiveDesc &d) { d.ntok = 0; }, false, M},
        {"nq 0 without a save role", [](LiveDesc &d) { d.nq = 0; }, false, M},
        {"nq 4", [](LiveDesc &d) { d.nq = 4; }, true, M},
        {"nq -1", [](LiveDesc &d) { d.nq = -1; }, false, M},
        {"ld huge", [](LiveDesc &d) { d.ld = ((size_t)1 << 33); }, true, M},
        {"state 0 null", [](LiveDesc &d) { d.st[0] = 0; }, false, M},
        {"current null", [](LiveDesc &d) { d.st[d.ns - 1] = 0; }, true, M},
        {"state 0 +2 B", [](LiveDesc &d) { d.st[0] += 2; }, false, M},
        {"no query", [](LiveDesc &d) { d.query = 0; }, false, M},
        {"query +2 B", [](LiveDesc &d) { d.query += 2; }, true, M},
        {"no tinv", [](LiveDesc &d) { d.tinv = 0; }, false, M},
        {"no tsc", [](LiveDesc &d) { d.tsc = 0; }, true, M},
        {"tinv +2 B", [](LiveDesc &d) { d.tinv += 2; }, true, M},
        {"T 0", [](LiveDesc &d) { d.T = 0; }, false, M},
        {"NQA 0", [](LiveDesc &d) { d.NQA = 0; }, false, M},
        {"NQA < qi0 + nq", [](LiveDesc &d) { d.qi0 = d.NQA - d.nq + 1; }, true, M},
        {"qi0 -1", [](LiveDesc &d) { d.qi0 = -1; }, false, M},
        {"t0 -1", [](LiveDesc &d) { d.t0 = -1; }, false, M},
        {"t0 + ntok > T", [](LiveDesc &d) { d.t0 = d.T - d.ntok + 1; }, true, M},
        {"slot capacity 0", [](LiveDesc &d) { d.slot_cap = 0; }, false, M},
        {"slot -1", [](LiveDesc &d) { d.slot[0] = -1; }, false, M},
        {"slot = slot_cap", [](LiveDesc &d) { d.slot[1] = d.slot_cap; }, true, M},
        {"slot 1 << 20", [](LiveDesc &d) { d.slot[0] = 1 << 20; }, false, M},
        {"slot past the blocks >= slot_cap", [](LiveDesc &d) { d.slot[MIXN - 1] = d.slot_cap; }, false, M},
        {"save slot = slot_cap", [](LiveDesc &d) { d.mk_slot = d.slot_cap; }, false, M},
        {"save role without qall", [](LiveDesc &d) { d.mk_slot = CAP - 1; d.qall = 0; }, false, M},
        {"save role, qall +4 B", [](LiveDesc &d) { d.mk_slot = CAP - 1; d.qall += 4; }, true, M},
        {"save slot = a live block's slot", [](LiveDesc &d) { d.mk_slot = d.slot[0]; }, false, M},
        {"warm without sink", [](LiveDesc &d) { d.sink = 0; }, false, M},
        {"warm sink +2 B", [](LiveDesc &d) { d.sink += 2; }, false, M},
        {"warm -1", [](LiveDesc &d) { d.nW = -1; }, true, M},
        {"warm ranges 11", [](LiveDesc &d) { d.wk = 11; }, true, M},
        {"warm ranges -1", [](LiveDesc &d) { d.wk = -1; }, true, M},
        {"warm range 0 null (32 bytes)", [](LiveDesc &d) { d.wp[0] = 0; d.wn[0] = 32; }, false, M},
        {"warm range 1 +2 B", [](LiveDesc &d) { d.wp[1] += 2; }, true, M},
        {"warm range 0 empty", [](LiveDesc &d) { d.wn[0] = 0; }, false, M},
        {"norm out +2 B", [](LiveDesc &d) { d.out = (uintptr_t)1 << 40 | 2; }, true, M},
        {"mix_out out +2 B", [](LiveDesc &d) { d.out += 2; }, false, M},
        {"yp with 2 tokens", [](LiveDesc &d) { d.ntok = 2; d.yp[0] = (uintptr_t)1 << 41; }, true, M},
        {"y +2 B", [](LiveDesc &d) { d.y[0] += 2; }, true, M},
        {"yl +2 B", [](LiveDesc &d) { d.yl[0] += 2; }, true, M},
        {"w +2 B", [](LiveDesc &d) { d.w[0] += 2; }, true, M},
        {"yp +1 B", [](LiveDesc &d) { d.yp[0] += 1; }, true, M},
    };
    int nm = 0, nf = 0, nl = 0;
    for (const R &r : rs) {
        LiveDesc d = base(MIX_NS_EXACT, 4, 1, 1, r.norm);
        r.f(d);
        expect_route(d, r.route, r.what);
        nm += r.route == M; nf += r.route == F; nl += r.route == L;
    }
    // ranges: each output against each input (byte-exact: touching is fine, one word of overlap is not). The incumbent
    // runs an output over a warm range (whose values it discards); an output over a query row, weight or table entry, or
    // over another output, is malformed, and so is one word of an output over a state row (a row of another work-group
    // or, in a one-work-group call, not exactly the row: only an output exactly on the row is the incumbent's in place)
    {
        int nov = 0;
        for (int arm : {MIX_NS_EXACT, MIX_NS_RMS})
            for (bool norm : {false, true})
                for (int ntok : {1, 3}) {
                    const LiveDesc d0 = base(arm, 5, norm ? 3 : 1, ntok, norm);
                    struct In { uintptr_t lo, hi; int route; };
                    std::vector<In> ins;
                    const size_t F4 = 4;
                    for (int s = 0; s < d0.ns; ++s)
                        ins.push_back({d0.st[s] + (size_t)d0.t0 * d0.ld * F4, d0.st[s] + ((size_t)(d0.t0 + ntok - 1) * d0.ld + E) * F4, M});
                    ins.push_back({d0.query, d0.query + (size_t)d0.nq * E * F4, M});
                    if (norm) for (int j = 0; j < d0.nq; ++j) ins.push_back({d0.w[j], d0.w[j] + E * F4, M});
                    for (int b = 0; b + 1 < d0.ns; ++b) {
                        const size_t r0 = (size_t)d0.slot[b] * d0.T + d0.t0;
                        ins.push_back({d0.tinv + r0 * F4, d0.tinv + (r0 + ntok) * F4, M});
                        ins.push_back({d0.tsc + (r0 * d0.NQA + d0.qi0) * F4, d0.tsc + ((r0 + ntok - 1) * d0.NQA + d0.qi0 + d0.nq) * F4, M});
                    }
                    for (int r = 0; r < d0.wk; ++r) ins.push_back({d0.wp[r], d0.wp[r] + d0.wn[r], M});
                    // each output moved to end just before / start just past each input (fine), then one 4-byte step in
                    struct O { uintptr_t LiveDesc::*one; uintptr_t (LiveDesc::*arr)[NQ_MAX]; size_t bytes; };
                    std::vector<O> outs;
                    if (!norm) outs.push_back({&LiveDesc::out, nullptr, (size_t)d0.nq * ntok * E * F4});
                    else {
                        outs.push_back({nullptr, &LiveDesc::y, (size_t)ntok * E * F4});
                        outs.push_back({nullptr, &LiveDesc::yl, (size_t)ntok * XLF * F4});
                        if (ntok == 1) outs.push_back({nullptr, &LiveDesc::yp, (size_t)3 * E * 2});
                    }
                    for (const O &o : outs)
                        for (const In &in : ins) {
                            for (int side = 0; side < 2; ++side) {
                                LiveDesc d = d0;
                                uintptr_t &op = o.one ? d.*(o.one) : (d.*(o.arr))[d0.nq - 1];
                                const uintptr_t at = side == 0 ? in.lo - o.bytes : in.hi; // touching
                                op = at;
                                bool other = false; // (the moved output may land on a neighbouring input: no claim then)
                                for (const In &i2 : ins) other |= (i2.lo != in.lo || i2.hi != in.hi) && at < i2.hi && i2.lo < at + o.bytes;
                                const MixLivePath p = live_decide(d); // (taken, or refused for the moved pointer's alignment)
                                CHECK(other || p.route == ROUTE_LIVE || std::string(p.why).find("overlap") == std::string::npos,
                                      std::string("touching ranges refused: ") + (p.why ? p.why : ""));
                                op = side == 0 ? at + 4 : at - 4; // one word of overlap
                                const MixLivePath p2 = live_decide(d);
                                CHECK(p2.route != ROUTE_LIVE, "overlap not refused");
                                CHECK(other || p2.route == in.route, std::string("overlap routed ") + route_name(p2.route) + " (" +
                                                                         (p2.why ? p2.why : "-") + "), want " + route_name(in.route));
                                nov += p2.route != ROUTE_LIVE;
                            }
                        }
                    // two outputs overlapping; the sink overlapping an output or a state row; role B's rows over out
                    if (norm) {
                        LiveDesc d = d0;
                        d.yl[0] = d.y[0] + 4;
                        expect_route(d, M, "y / yl overlap");
                        d = d0;
                        d.y[1] = d.y[0] + (size_t)ntok * E * F4 - 4;
                        expect_route(d, M, "y[0] / y[1] overlap");
                        d = d0;
                        d.sink = d.yl[2];
                        expect_route(d, M, "sink / yl overlap");
                    } else {
                        LiveDesc d = d0;
                        d.sink = d.out + 64;
                        expect_route(d, M, "sink / out overlap");
                        d = d0;
                        d.mk_slot = CAP - 1;
                        d.out = d.tinv + ((size_t)d.mk_slot * d.T + d.t0) * F4 - 16;
                        expect_route(d, M, "role B's table row / out overlap");
                    }
                    LiveDesc d = d0;
                    d.sink = d.st[1] + (size_t)d.t0 * d.ld * F4 + 8;
                    expect_route(d, M, "sink / state row overlap");
                }
        // in place, an output exactly on a state row (out, or the last query's y; rows t0 .. t0 + ntok - 1 at ld = E): the
        // incumbent's only with one work-group reading the states (1 query, 1 token, no save role); 2-3 queries, 2-3
        // tokens or a save role (role B's groups read the current state's rows) put other work-groups on the row:
        // malformed. In a one-work-group call: yl (2560 floats a row) and yp (3 x 2304 halfwords) are never exactly the
        // row, nor is out 16 bytes off it: malformed
        int nip = 0, nip_f = 0;
        for (int arm : {MIX_NS_EXACT, MIX_NS_RMS})
            for (bool norm : {false, true})
                for (int nq = 1; nq <= NQ_MAX; ++nq)
                    for (int ntok = 1; ntok <= 3; ++ntok)
                        for (bool save : {false, true})
                            for (int s = 0; s < 5; ++s) {
                                LiveDesc d = base(arm, 5, nq, ntok, norm);
                                if (save) d.mk_slot = CAP - 1;
                                const uintptr_t row = d.st[s] + (size_t)d.t0 * d.ld * 4;
                                if (norm) d.y[nq - 1] = row;
                                else d.out = row;
                                const bool one = nq == 1 && ntok == 1 && !save;
                                CHECK(one_reader(d) == one, "one_reader");
                                const std::string what = std::string(norm ? "y" : "out") + " exactly on state " + std::to_string(s) + "'s row, nq " +
                                                         std::to_string(nq) + ", ntok " + std::to_string(ntok) + (save ? ", save role" : "");
                                expect_route(d, one ? F : M, what);
                                const char *why = live_decide(d).why;
                                CHECK(one || (why && std::string(why).find("cross-group") != std::string::npos), what + ": not refused as cross-group");
                                ++nip;
                                nip_f += one;
                            }
        for (int s = 0; s < 5; ++s) {
            LiveDesc d = base(MIX_NS_EXACT, 5, 1, 1, false);
            const uintptr_t row = d.st[s] + (size_t)d.t0 * d.ld * 4;
            d.out = row + 16;
            expect_route(d, M, "one work-group, out 16 bytes past a state row's start");
            d.out = row - 16;
            expect_route(d, M, "one work-group, out 16 bytes before a state row's start");
            d = base(MIX_NS_RMS, 5, 1, 1, true);
            d.yl[0] = row;
            expect_route(d, M, "one work-group, yl on a state row (2560 floats: not the row)");
            d = base(MIX_NS_RMS, 5, 1, 1, true);
            d.yp[0] = row;
            expect_route(d, M, "one work-group, yp on a state row (not the row)");
            nip += 4;
        }
        {
            // Codex Audit #80b's case: 2 queries, 1 token, out = st[0] (t0 0): query 1's work-group reads the row query 0's
            // stores over
            LiveDesc d;
            d.arm = MIX_NS_EXACT; d.n = E; d.ld = E; d.ns = 2; d.nq = 2; d.ntok = 1; d.T = 1; d.NQA = 2; d.slot_cap = 4;
            d.st[0] = 0x100000; d.st[1] = 0x200000; d.query = 0x300000; d.tinv = 0x400000; d.tsc = 0x500000; d.out = d.st[0];
            expect_route(d, M, "nq 2, ntok 1, out = st[0] (cross-group)");
            CHECK(live_decide(d).why && std::string(live_decide(d).why).find("cross-group") != std::string::npos, "nq 2, out = st[0]: reason");
            d.nq = 1;
            expect_route(d, F, "nq 1, ntok 1, out = st[0] (one work-group, the row: in place)");
            // Codex Audit #80c's case: 1 query, 1 token, no save role, out = st[0], AND 1 warm group reading 32 B of out:
            // warm group reads concurrently with output group -> cross-group race -> MUST reject as malformed, not fallback
            d.nW = 1; d.sink = 0x600000; d.wk = 1; d.wp[0] = d.out; d.wn[0] = 32;
            expect_route(d, M, "nq 1, ntok 1, out = st[0] with warm reading out (cross-group)");
            CHECK(live_decide(d).why && std::string(live_decide(d).why).find("warm") != std::string::npos, "warm/out overlap reason");
            nip += 3;
            ++nip_f;
        }
        // the incumbent's grid in 64 bits (inc_groups): nq * ntok + ntok * ceil(NQA / 8) (save role) + nW. Codex Audit
        // #80b's case: ntok = T = 2^18, NQA = 2^16, a save role: 2^18 * 2^13 = 2^31 role-B groups (int overflow): malformed;
        // INT_MAX exactly: well-formed (the incumbent's: a save role); one more warm work-group: malformed
        int ngr = 0;
        {
            LiveDesc d;
            d.arm = MIX_NS_EXACT; d.n = 1; d.ns = 1; d.ld = 1; d.out = 0; d.tinv = 0x100000000; d.tsc = 0x1000000000; d.nq = 0;
            d.T = d.ntok = 262144; d.NQA = 65536; d.qall = 0x3000000000; d.mk_slot = 0; d.slot_cap = 4; d.st[0] = 0x100000;
            CHECK(inc_groups(d) == (int64_t)1 << 31, "inc_groups 2^31");
            expect_route(d, M, "save role, ntok 262144 x NQA 65536: 2^31 work-groups");
            CHECK(live_decide(d).why && std::string(live_decide(d).why).find("INT_MAX") != std::string::npos, "2^31 work-groups: reason");
            d.T = d.ntok = 262143; // 262143 * 8192 = 2^31 - 8192 role-B groups
            d.nW = 8191; d.sink = 0x4000000000; d.wk = 1; d.wp[0] = 0x5000000000; d.wn[0] = 4;
            CHECK(inc_groups(d) == (int64_t)std::numeric_limits<int>::max(), "inc_groups INT_MAX");
            expect_route(d, F, "save role, INT_MAX work-groups (the incumbent's)");
            d.nW = 8192;
            expect_route(d, M, "save role, INT_MAX + 1 work-groups");
            d.nW = 0; d.wk = 0; d.mk_slot = -1; d.nq = 3; d.query = 0x6000000000; d.out = 0x7000000000; // role A alone: 786429, int
            CHECK(inc_groups(d) == 3 * (int64_t)262143, "inc_groups role A");
            expect_route(d, F, "3 x 262143 role-A groups (n 1: the incumbent's)");
            ngr = 4;
        }
        std::printf("1. in place: %d outputs exactly on or partly over a state row, %d of them one-work-group same-row calls (fallback), the "
                    "rest malformed (cross-group or not the row); grid: %d 64-bit checks (2^31 and INT_MAX + 1 malformed, INT_MAX well-formed: "
                    "fallback): %s\n",
                    nip, nip_f, ngr, fails == f0 ? "ok" : "FAIL");
        // wrap-around
        LiveDesc d = base(MIX_NS_RMS, 3, 1, 1, false);
        d.st[0] = std::numeric_limits<uintptr_t>::max() - 4095;
        d.st[0] -= d.st[0] % 16;
        expect_route(d, M, "wrapping state range");
        d = base(MIX_NS_EXACT, 3, 1, 1, false);
        d.out = (std::numeric_limits<uintptr_t>::max() - 1000) & ~(uintptr_t)15;
        expect_route(d, M, "wrapping output range");
        // ns > NS_MAX with every state present: the incumbent's (no read past st[] / slot[]: MIXN entries)
        d = base(MIX_NS_EXACT, 5, 1, 1, true);
        all_states(d, 12);
        CHECK(live_reject(d) && std::string(live_reject(d)) == "live states outside 2..5", "ns 12 reason");
        std::printf("1. guards: %d valid calls taken (grid = incumbent nA + nB + nW, nB = 0; warm work-items a bijection); one field "
                    "at a time: %d malformed (thrown), %d fallbacks, %d taken; %d one-word overlaps refused, each routed by its "
                    "input (touching taken): %s\n",
                    nacc, nm, nf, nl, nov, fails == f0 ? "ok" : "FAIL");
    }
    // parse_arm
    CHECK(parse_arm(nullptr) == MIX_INCUMBENT && parse_arm(nullptr, MIX_NS_RMS) == MIX_NS_RMS, "parse_arm default");
    CHECK(parse_arm("0") == MIX_INCUMBENT && parse_arm("1") == MIX_NS_EXACT && parse_arm("2") == MIX_NS_RMS, "parse_arm digits");
    CHECK(parse_arm("MIX_NS_EXACT") == MIX_NS_EXACT && parse_arm("MIX_NS_RMS") == MIX_NS_RMS && parse_arm("incumbent") == 0, "parse_arm names");
    for (const char *bad : {"", "3", "-1", "01", "1 ", "rms", "true"}) {
        bool threw = false;
        try { (void)parse_arm(bad); } catch (const std::exception &) { threw = true; }
        CHECK(threw, std::string("parse_arm accepted '") + bad + "'");
    }
}

// ---- 1b. the public dispatch decision ------------------------------------------------------------------------------
// mix_live's host part on an engine caller's structs (mirrors of fz::MixF / NormOut / Warm) over real buffers:
// live_desc -> live_admit (malformed: std::runtime_error, *path set; else the route) -> live_call (taken calls)
void test_dispatch(World &W) {
    const int f0 = fails;
    std::vector<u64> qall(NQA);
    for (int k = 0; k < NQA; ++k) qall[k] = (u64)reinterpret_cast<uintptr_t>(W.query.p + (size_t)k * E);
    constexpr int NB = 3072; // (outputs for up to 16 tokens of n 3072)
    Buf<std::uint8_t> warm((size_t)1 << 20);
    Buf<u32> sink(4);
    Buf<float> outB((size_t)16 * NB), yB((size_t)16 * NB), ylB((size_t)16 * NB);
    Buf<u16> ypB((size_t)3 * NB);
    using A = HMixF; using N = HNormOut; using Wm = HWarm;
    using Fn = std::function<void(A &, N &, Wm &, float *&, int &cap, int &n, int &ntok, bool norm)>;
    struct Case { const char *what; int route[2]; Fn f; }; // route[norm]; -1: not run for that kind
    // base: NS 4 (slots 1..3 of NSLOT), 1 query, one token at t0 2; mix_out to out, or norm y + yl + yp + out; 12 warm
    // work-groups over a 1 MiB range
    auto run = [&](const Case &cs, bool norm, int arm, int &nthrow) {
        const Cfg c{4, 1, 1, 2, norm ? M_NALL : M_OUT, E, 1, 0, 1e-6f};
        HMixF a = mixf_of(W, c);
        HNormOut no = normout_of(W, c);
        float *out = outB.p;
        if (norm) { no.y[0] = yB.p; no.yl[0] = ylB.p; no.yp[0] = ypB.p; }
        HWarm wm;
        wm.s.p[0] = warm.p; wm.s.n[0] = warm.n; wm.s.k = 1; wm.nwg = 12; wm.sink = sink.p;
        int slot_cap = NSLOT, n = E, ntok = 1;
        cs.f(a, no, wm, out, slot_cap, n, ntok, norm);
        int want = cs.route[norm];
        if (arm == MIX_INCUMBENT && want == ROUTE_LIVE) want = ROUTE_FALLBACK; // (the incumbent arm: fz::mix_fused)
        MixLivePath p;
        bool threw = false;
        try {
            const MixLivePath r = live_admit(live_desc(arm, a, slot_cap, (size_t)E, out, norm ? &no : nullptr, n, ntok, wm), &p);
            CHECK(r.route == p.route && r.kind == p.kind && r.why == p.why, std::string(cs.what) + ": returned path != *path");
            if (r.live) { // the Call the kernels get: the caller's fields
                const Call k = live_call(a, (size_t)E, out, norm ? &no : nullptr, 1e-6f, n, ntok);
                bool same = k.query == a.query && k.tinv == a.tinv && k.tsc == a.tsc && k.T == a.T && k.NQA == a.NQA && k.qi0 == a.qi0 &&
                            k.t0 == a.t0 && k.ntok == ntok && k.n == n && k.ld == (size_t)E && k.out == out && k.eps == 1e-6f;
                for (int s = 0; s < a.ns; ++s) same = same && k.st[s] == a.st[s];
                for (int b = 0; b + 1 < a.ns; ++b) same = same && k.slot[b] == a.slot[b];
                for (int j = 0; j < NQ_MAX; ++j)
                    same = same && (norm ? k.y[j] == no.y[j] && k.w[j] == no.w[j] && k.yl[j] == no.yl[j] && k.yp[j] == no.yp[j]
                                         : !k.y[j] && !k.w[j] && !k.yl[j] && !k.yp[j]);
                CHECK(same, std::string(cs.what) + ": live_call lost a field");
            }
        } catch (const std::runtime_error &e) {
            threw = true;
            CHECK(p.why && std::string(e.what()).find(p.why) != std::string::npos, std::string(cs.what) + ": message without the reason");
        }
        nthrow += threw;
        CHECK(p.route == want, std::string(cs.what) + " (arm " + std::to_string(arm) + ", " + (norm ? "norm" : "out") + "): route " +
                                   route_name(p.route) + " (" + (p.why ? p.why : "-") + "), want " + route_name(want));
        CHECK(threw == (want == ROUTE_MALFORMED), std::string(cs.what) + ": throw / route mismatch");
        if (want == ROUTE_LIVE)
            CHECK(p.ns == a.ns && p.kind == (!norm ? KIND_OUT : arm == MIX_NS_RMS ? KIND_NORM_RMS : KIND_NORM_V4), std::string(cs.what) + ": kind");
    };
    const int LV = ROUTE_LIVE, FB = ROUTE_FALLBACK, MF = ROUTE_MALFORMED;
    std::vector<Case> cases = {
        {"valid", {LV, LV}, [](A &, N &, Wm &, float *&, int &, int &, int &, bool) {}},
        {"valid without warm", {LV, LV}, [](A &, N &, Wm &w, float *&, int &, int &, int &, bool) { w = HWarm{}; }},
        {"valid, 8 tokens (no yp)", {LV, LV}, [](A &a, N &no, Wm &, float *&, int &, int &, int &ntok, bool) { ntok = 8; a.t0 = 8; no.yp[0] = nullptr; }},
        {"norm without out", {-1, LV}, [](A &, N &, Wm &, float *&out, int &, int &, int &, bool) { out = nullptr; }},
        // fallbacks (fz::mix_fused runs them)
        {"save role", {FB, FB}, [&](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.mk_slot = NSLOT - 1; a.qall = qall.data(); }},
        {"NS 1", {FB, FB}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) {
             a.ns = 1; a.st[0] = a.st[3]; a.st[1] = a.st[2] = a.st[3] = nullptr; a.slot[0] = a.slot[1] = a.slot[2] = 0; }},
        {"NS 6", {FB, FB}, [&](A &a, N &, Wm &, float *&, int &, int &, int &, bool) {
             a.st[5] = a.st[3]; a.st[3] = W.st[4].p; a.st[4] = W.st[4].p + 32; a.slot[3] = 4; a.slot[4] = 5; a.ns = 6; }},
        {"9 tokens", {FB, FB}, [](A &a, N &no, Wm &, float *&, int &, int &, int &ntok, bool) { ntok = 9; a.t0 = 0; no.yp[0] = nullptr; }},
        {"n 3072", {FB, FB}, [](A &, N &, Wm &, float *&, int &, int &n, int &, bool) { n = 3072; }},
        {"state +4 B", {FB, FB}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.st[1] += 1; }},
        {"out +4 B", {FB, LV}, [](A &, N &, Wm &, float *&out, int &, int &, int &, bool) { out += 1; }},
        {"output on the current state's row (in place)", {FB, FB}, [](A &a, N &no, Wm &, float *&out, int &, int &, int &, bool norm) {
             float *x = const_cast<float *>(a.st[a.ns - 1]) + (size_t)a.t0 * E;
             if (norm) { no.y[0] = x; out = nullptr; } else out = x; }},
        {"output on the warm range", {MF, MF}, [](A &, N &no, Wm &w, float *&out, int &, int &, int &, bool norm) {
             float *x = reinterpret_cast<float *>(const_cast<std::uint8_t *>(w.s.p[0]));
             if (norm) no.yl[0] = x; else out = x; }},
        {"no destination", {FB, FB}, [](A &, N &no, Wm &, float *&out, int &, int &, int &, bool) {
             out = nullptr; no.y[0] = no.yl[0] = nullptr; no.yp[0] = nullptr; }},
        // malformed (std::runtime_error, nothing launched)
        {"block state null", {MF, MF}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.st[0] = nullptr; }},
        {"current state null", {MF, MF}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.st[a.ns - 1] = nullptr; }},
        {"query null", {MF, MF}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.query = nullptr; }},
        {"tinv null", {MF, MF}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.tinv = nullptr; }},
        {"tsc null", {MF, MF}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.tsc = nullptr; }},
        {"yp with 2 tokens", {-1, MF}, [](A &, N &, Wm &, float *&, int &, int &, int &ntok, bool) { ntok = 2; }},
        {"save role without qall", {MF, MF}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.mk_slot = NSLOT - 1; }},
        {"save role, qall +4 B", {MF, MF}, [&](A &a, N &, Wm &, float *&, int &, int &, int &, bool) {
             a.mk_slot = NSLOT - 1; a.qall = reinterpret_cast<const u64 *>(reinterpret_cast<const std::uint8_t *>(qall.data()) + 4); }},
        {"save slot = slot_cap", {MF, MF}, [&](A &a, N &, Wm &, float *&, int &cap, int &, int &, bool) { a.mk_slot = cap; a.qall = qall.data(); }},
        {"save slot = a live block's", {MF, MF}, [&](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.mk_slot = a.slot[1]; a.qall = qall.data(); }},
        {"block slot = slot_cap", {MF, MF}, [](A &a, N &, Wm &, float *&, int &cap, int &, int &, bool) { a.slot[2] = cap; }},
        {"block slot 1 << 20", {MF, MF}, [](A &a, N &, Wm &, float *&, int &, int &, int &, bool) { a.slot[0] = 1 << 20; }},
        {"slot past the blocks = slot_cap", {MF, MF}, [](A &a, N &, Wm &, float *&, int &cap, int &, int &, bool) { a.slot[MIXN - 1] = cap; }},
        {"slot capacity 0", {MF, MF}, [](A &, N &, Wm &, float *&, int &cap, int &, int &, bool) { cap = 0; }},
        {"slot capacity below the blocks' slots", {MF, MF}, [](A &, N &, Wm &, float *&, int &cap, int &, int &, bool) { cap = 3; }},
        {"warm range null (32 bytes)", {MF, MF}, [](A &, N &, Wm &w, float *&, int &, int &, int &, bool) { w.s.p[0] = nullptr; w.s.n[0] = 32; }},
        {"warm range +2 B", {MF, MF}, [](A &, N &, Wm &w, float *&, int &, int &, int &, bool) { w.s.p[0] += 2; }},
        {"warm range empty", {MF, MF}, [](A &, N &, Wm &w, float *&, int &, int &, int &, bool) { w.s.n[0] = 0; }},
        {"warm without sink", {MF, MF}, [](A &, N &, Wm &w, float *&, int &, int &, int &, bool) { w.sink = nullptr; }},
        {"output on a query row", {MF, MF}, [](A &a, N &no, Wm &, float *&out, int &, int &, int &, bool norm) {
             float *x = const_cast<float *>(a.query); if (norm) no.y[0] = x + 8; else out = x; }},
        {"output on a block's table entry", {MF, MF}, [](A &a, N &no, Wm &, float *&out, int &, int &, int &, bool norm) {
             float *x = a.tinv + (size_t)a.slot[0] * a.T; if (norm) no.yl[0] = x + a.t0; else out = x; }},
        {"two outputs overlapping", {MF, MF}, [](A &, N &no, Wm &w, float *&out, int &, int &, int &, bool norm) {
             if (norm) no.yl[0] = no.y[0] + 4; else w.sink = reinterpret_cast<u32 *>(out + 4); }},
        // in place with other work-groups on the row (Codex Audit #80b): malformed, not the incumbent's in-place case
        {"output on the current state's rows, 2 tokens (cross-group)", {MF, MF}, [](A &a, N &no, Wm &, float *&out, int &, int &, int &ntok, bool norm) {
             ntok = 2; no.yp[0] = nullptr;
             float *x = const_cast<float *>(a.st[a.ns - 1]) + (size_t)a.t0 * E;
             if (norm) { no.y[0] = x; out = nullptr; } else out = x; }},
        {"output on block 0's row, 2 queries (cross-group)", {MF, MF}, [&](A &a, N &no, Wm &, float *&out, int &, int &, int &, bool norm) {
             a.nq = 2;
             float *x = const_cast<float *>(a.st[0]) + (size_t)a.t0 * E;
             if (norm) { no.y[0] = x; no.y[1] = yB.p; out = nullptr; } else out = x; }},
        {"output on the current state's row, save role (role B reads it)", {MF, MF}, [&](A &a, N &no, Wm &, float *&out, int &, int &, int &, bool norm) {
             a.mk_slot = NSLOT - 1; a.qall = qall.data();
             float *x = const_cast<float *>(a.st[a.ns - 1]) + (size_t)a.t0 * E;
             if (norm) { no.y[0] = x; out = nullptr; } else out = x; }},
        {"output 16 bytes into the current state's row (one work-group, not the row)", {MF, MF}, [](A &a, N &no, Wm &, float *&out, int &, int &, int &, bool norm) {
             float *x = const_cast<float *>(a.st[a.ns - 1]) + (size_t)a.t0 * E + 4;
             if (norm) { no.y[0] = x; out = nullptr; } else out = x; }},
        {"n 0", {MF, MF}, [](A &, N &, Wm &, float *&, int &, int &n, int &, bool) { n = 0; }},
        {"no token", {MF, MF}, [](A &, N &, Wm &, float *&, int &, int &, int &ntok, bool) { ntok = 0; }},
    };
    int nthrow = 0, nrun = 0;
    for (const Case &cs : cases)
        for (bool norm : {false, true})
            for (int arm : {MIX_INCUMBENT, MIX_NS_EXACT, MIX_NS_RMS}) {
                if (cs.route[norm] < 0) continue;
                run(cs, norm, arm, nthrow);
                ++nrun;
            }
    std::printf("1b. dispatch: %d public decisions (live_desc on fz::MixF / NormOut / Warm mirrors over real buffers, live_admit, "
                "live_call), %d malformed ones thrown before any launch, the rest taken or sent to fz::mix_fused as expected: %s\n",
                nrun, nthrow, fails == f0 ? "ok" : "FAIL");
}

// ---- 3. load audit -------------------------------------------------------------------------------------------------
struct Audit { long st_f4 = 0, st_scalar = 0, tab = 0, bad = 0; };
// the recorded reads of one arm run: per lane, each live state's channels exactly once (current state: its 9 scalar
// channels once in phase 1, plus its float4 chunks once in the float4 kinds), the live blocks' table entries once
Audit audit(const World &W, const Call &k, const Cfg &c, int kind) {
    Audit a;
    const int nA = c.nq * c.ntok;
    std::map<std::pair<int, int>, std::vector<int>> seen; // (lane id, state) -> channel counts
    std::map<int, int> tabs;                             // lane id -> table reads
    for (const auto &L : rec.loads) {
        int s = -1;
        for (int q = 0; q < c.ns; ++q)
            if (L.p >= W.st[q].p && L.p < W.st[q].p + W.st[q].n) s = q;
        if (L.p >= W.tinv.p && L.p < W.tinv.p + W.tinv.n) { ++tabs[L.lane]; ++a.tab; continue; }
        if (L.p >= W.tsc.p && L.p < W.tsc.p + W.tsc.n) { ++tabs[L.lane]; ++a.tab; continue; }
        if (s < 0) continue; // query / weights
        const int g = L.lane / WG, t = g % c.ntok;
        const ptrdiff_t off = L.p - (W.st[s].p + (size_t)(c.t0 + t) * c.ld);
        if (off < 0 || off + L.nf > E) { ++a.bad; continue; } // a read outside the row the lane works on
        auto &v = seen[{L.lane, s}];
        if (v.empty()) v.assign(E, 0);
        for (int q = 0; q < L.nf; ++q) ++v[(size_t)off + q];
        (L.nf == 4 ? a.st_f4 : a.st_scalar) += 1;
    }
    for (int g = 0; g < nA; ++g)
        for (int l = 0; l < WG; ++l) {
            const int id = g * WG + l;
            if (tabs[id] != 2 * (c.ns - 1)) ++a.bad;
            for (int s = 0; s < c.ns; ++s) {
                const bool cur = s == c.ns - 1;
                auto it = seen.find({id, s});
                std::vector<int> want(E, 0);
                if (cur) for (int u = 0; u < MAXV; ++u) ++want[(size_t)l + WG * u];
                if (kind == KIND_NORM_RMS) {
                    if (!cur) for (int u = 0; u < MAXV; ++u) ++want[(size_t)l + WG * u];
                } else {
                    for (int cc = 0; cc < NC4; ++cc)
                        if (chunk_live(cc, l)) for (int q = 0; q < 4; ++q) ++want[4 * ((size_t)l + WG * cc) + q];
                }
                const std::vector<int> &got = it == seen.end() ? std::vector<int>(E, 0) : it->second;
                if (got != want) ++a.bad;
            }
        }
    (void)k;
    return a;
}

} // namespace

int main() {
    std::printf("test_mix_live (%s build): E %d, %d lanes, %d channels per lane, %d float4 slots (%d full)\n", BUILD, E, WG, MAXV, NC4, NC4F);
    test_guards();

    World W;
    {
        std::mt19937 rng_d(80); // (its own stream: the bits and the mutants below see the same data as before)
        fill(W, 0, E, rng_d);
        test_dispatch(W);
    }
    std::mt19937 rng(16);
    // ---- 2. bits ----
    u64 hd[3] = {0xcbf29ce484222325ull, 0xcbf29ce484222325ull, 0xcbf29ce484222325ull};
    {
        const int f0 = fails;
        long per_data[ND] = {}, per_mode[M_COUNT] = {}, ndiff = 0, nzero = 0, nnan = 0, nsub = 0, ninf = 0;
        int rot = 0, cur_data = -1, cur_ld = -1, cov_md[M_COUNT][ND] = {}, cov_mt[M_COUNT][3] = {}, cov_ml[M_COUNT][2] = {};
        for (int ns = NS_MIN; ns <= NS_MAX; ++ns)
            for (int ntok = 1; ntok <= NTOK_MAX; ++ntok)
                for (int nq : {1, 3})
                    for (int mode = 0; mode < M_COUNT; ++mode) {
                        // (rotations decorrelated from the mode loop: every mode meets every data set, t0 and stride)
                        const int k = rot++, grp = k / M_COUNT;
                        const int t0s = (k + 2 * grp) % 3, data = (k + grp) % ND;
                        Cfg c{ns, nq, ntok, t0s == 0 ? 0 : (t0s == 1 ? 3 : 5), mode, (k + grp / 2) % 4 == 3 ? E + 4 : E,
                              (k * 5) % (NQA - nq + 1), data, (k * 7 + grp) % 2 ? 1e-5f : 1e-6f};
                        ++cov_md[mode][data];
                        ++cov_mt[mode][t0s];
                        ++cov_ml[mode][c.ld != E];
                        if (c.t0 + ntok > T_ROWS) c.t0 = T_ROWS - ntok;
                        if (c.data != cur_data || c.ld != cur_ld) { fill(W, c.data, c.ld, rng); cur_data = c.data; cur_ld = c.ld; }
                        const RunOut r = run_all(W, c);
                        ++nconfigs;
                        long n = 0;
                        for (int pz = 0; pz < 2; ++pz) {
                            n += diff_words(r.ex[pz], r.inc[pz]) + diff_words(r.rms[pz], r.inc[pz]);
                            nwords += (long long)r.inc[pz].size() * 2;
                        }
                        // untouched words: equal to the poison in both runs; written words: the same in both
                        long written = 0;
                        for (size_t i = 0; i < r.inc[0].size(); ++i) {
                            const bool w0 = r.inc[0][i] != r.inc[1][i];
                            written += !w0;
                            const u32 v = r.inc[0][i];
                            if (!w0 && i < r.inc[0].size()) {
                                const float f = bf(v);
                                nzero += v == 0u || v == 0x80000000u;
                                nnan += std::isnan(f);
                                ninf += std::isinf(f);
                                nsub += std::fpclassify(f) == FP_SUBNORMAL;
                            }
                        }
                        (void)written;
                        hd[0] = fnv(hd[0], r.inc[0]);
                        hd[1] = fnv(hd[1], r.ex[0]);
                        hd[2] = fnv(hd[2], r.rms[0]);
                        if (n) {
                            per_data[c.data] += n;
                            per_mode[c.mode] += n;
                            ndiff += n;
                            CHECK(false, "DIFF ns " + std::to_string(ns) + " ntok " + std::to_string(ntok) + " nq " + std::to_string(nq) + " " +
                                             mname[mode] + " t0 " + std::to_string(c.t0) + " ld " + std::to_string(c.ld) + " data " +
                                             dname[c.data] + ": " + std::to_string(n) + " words");
                        }
                    }
        std::printf("2. bits: %lld configurations (NS 2-5 x ntok 1-8 x nq 1,3 x %d modes; t0 0/3/5, ld 2304/2308, %d data sets), "
                    "%lld words x 2 poisons, incumbent = MIX_NS_EXACT = MIX_NS_RMS: %s (%ld differing; written: %ld +-0, %ld subnormal, "
                    "%ld Inf, %ld NaN)\n",
                    nconfigs, M_COUNT, ND, nwords / 2, fails == f0 ? "same bits" : "DIFF", ndiff, nzero, nsub, ninf, nnan);
        for (int q = 0; q < ND; ++q) if (per_data[q]) std::printf("     data %s: %ld words differ\n", dname[q], per_data[q]);
        for (int q = 0; q < M_COUNT; ++q) if (per_mode[q]) std::printf("     mode %s: %ld words differ\n", mname[q], per_mode[q]);
        CHECK(nzero > 0 && nsub > 0 && ninf > 0 && nnan > 0, "edge values not all written");
        int holes = 0;
        for (int m = 0; m < M_COUNT; ++m) {
            for (int q = 0; q < ND; ++q) holes += cov_md[m][q] == 0;
            for (int q = 0; q < 3; ++q) holes += cov_mt[m][q] == 0;
            for (int q = 0; q < 2; ++q) holes += cov_ml[m][q] == 0;
        }
        CHECK(holes == 0, "coverage: " + std::to_string(holes) + " (mode, data / t0 / stride) pairs never run");
        std::printf("   coverage: every (mode, data set), (mode, t0) and (mode, stride) pair run: %s\n", holes ? "NO" : "yes");
    }
    std::printf("   digests (FNV-1a/64, %s): incumbent %016llx, MIX_NS_EXACT %016llx, MIX_NS_RMS %016llx%s\n", BUILD,
                (unsigned long long)hd[0], (unsigned long long)hd[1], (unsigned long long)hd[2],
                hd[0] == hd[1] && hd[1] == hd[2] ? " (equal)" : " (DIFFER)");
    CHECK(hd[0] == hd[1] && hd[1] == hd[2], "digests differ");

    // ---- 3. loads ----
    {
        const int f0 = fails;
        long n_audit = 0, bad = 0, arm_f4 = 0, arm_sc = 0, arm_tab = 0;
        IncCount ic;
        fill(W, 0, E, rng);
        for (int ns = NS_MIN; ns <= NS_MAX; ++ns)
            for (int kind : {KIND_OUT, KIND_NORM_V4, KIND_NORM_RMS})
                for (int ntok : {1, 3}) {
                    const Cfg c{ns, ntok == 1 ? 3 : 1, ntok, 2, kind == KIND_OUT ? M_OUT : M_NALL, E, 1, 0, 1e-6f};
                    const Call k = call_of(W, c);
                    W.poison(POISON[0]);
                    rec.loads.clear();
                    rec.on = true;
                    arm_dispatch<HostOps>(k, ns, kind, c.nq * ntok, true);
                    rec.on = false;
                    const Audit a = audit(W, k, c, kind);
                    ++n_audit;
                    bad += a.bad;
                    arm_f4 += a.st_f4; arm_sc += a.st_scalar; arm_tab += a.tab;
                    CHECK(a.bad == 0, "load audit: NS " + std::to_string(ns) + " " + kind_name(kind) + ": " + std::to_string(a.bad) + " lanes / reads wrong");
                    if (kind != KIND_NORM_RMS) {
                        W.poison(POISON[0]);
                        incumbent(k, ns, c.nq, kind != KIND_OUT, Mut{}, &ic);
                    }
                }
        // the incumbent mirror's float4 state reads and table entries over the same float4 runs, and the dummy share
        std::printf("3. loads: %ld arm runs audited (per lane: each live state's live channels read exactly once, table entries "
                    "2 (NS - 1), nothing outside the row): %s; arms read %ld float4 + %ld scalar state words, %ld table entries; the "
                    "incumbent mirror on the float4 runs: %ld float4 state reads of which %ld dummy (%.1f %%), %ld table entries of "
                    "which %ld dummy\n",
                    n_audit, fails == f0 ? "ok" : "FAIL", arm_f4, arm_sc, arm_tab, ic.st_f4, ic.st_dummy_f4,
                    ic.st_f4 ? 100.0 * ic.st_dummy_f4 / ic.st_f4 : 0.0, ic.tab, ic.tab_dummy);
        CHECK(ic.st_dummy_f4 > 0 && ic.tab_dummy > 0, "the incumbent mirror shows no dummy reads");
        (void)bad;
    }

    // ---- 4. sensitivity ----
    {
        const int f0 = fails;
        std::vector<std::pair<const char *, Mut>> muts;
        auto add = [&](const char *nm, auto f) { Mut m; f(m); muts.push_back({nm, m}); };
        add("state order reversed", [](Mut &m) { m.rev_states = true; });
        add("st * (iv * p)", [](Mut &m) { m.fuse_prod = true; });
        add("descending sub-group fold (norm)", [](Mut &m) { m.fold_desc = true; });
        add("lane 15's butterfly value", [](Mut &m) { m.lane15 = true; });
        add("yl in plain order", [](Mut &m) { m.yl_plain = true; });
        add("o * (rs * w)", [](Mut &m) { m.w_order = true; });
        add("no chunk 2", [](Mut &m) { m.no_tail = true; });
        add("softmax sum reversed", [](Mut &m) { m.sum_rev = true; });
        add("table row without t0", [](Mut &m) { m.table_no_t0 = true; });
        add("cis with eps", [](Mut &m) { m.cis_eps = true; });
        add("ss in reverse", [](Mut &m) { m.ss_rev = true; });
        add("mx from 0", [](Mut &m) { m.mx_zero = true; });
        // configurations each mutant is run on (it must differ from the arms in at least one)
        const std::vector<Cfg> cs = {
            {2, 1, 1, 0, M_OUT, E, 0, 0, 1e-5f},  {3, 3, 2, 3, M_NALL, E, 2, 0, 1e-5f}, {4, 1, 1, 5, M_NFFN, E + 4, 1, 4, 1e-5f},
            {5, 3, 1, 2, M_NY, E, 3, 4, 1e-5f},   {5, 1, 3, 4, M_OUT, E, 5, 0, 1e-5f},  {3, 1, 1, 0, M_NNOW, E, 0, 1, 1e-5f},
            {4, 3, 1, 1, M_NYL, E, 1, 5, 1e-5f},  {2, 1, 8, 7, M_NALL, E, 4, 0, 1e-5f},
        };
        int caught = 0;
        for (auto &[nm, m] : muts) {
            long n = 0;
            int cur = -1;
            for (const Cfg &c : cs) {
                if (c.data != cur) { fill(W, c.data, E + 4, rng); cur = c.data; }
                Cfg cc = c;
                cc.ld = E + 4; // (fill wrote rows at stride E + 4)
                const RunOut r = run_all(W, cc, m);
                for (int pz = 0; pz < 2; ++pz) n += diff_words(r.ex[pz], r.inc[pz]) + diff_words(r.rms[pz], r.inc[pz]);
            }
            fill_one_lane(W, E + 4); // (the same configurations on the one-lane data set)
            for (const Cfg &c : cs) {
                Cfg cc = c;
                cc.ld = E + 4;
                const RunOut r = run_all(W, cc, m);
                for (int pz = 0; pz < 2; ++pz) n += diff_words(r.ex[pz], r.inc[pz]) + diff_words(r.rms[pz], r.inc[pz]);
            }
            caught += n > 0;
            CHECK(n > 0, std::string("mutant not caught: ") + nm);
        }
        // the arms' policy: the other mac rounding
        {
            long n = 0;
            fill(W, 0, E + 4, rng);
            for (const Cfg &c0 : cs) {
                Cfg c = c0;
                c.ld = E + 4;
                c.data = 0;
                const RunOut r = run_all(W, c, Mut{}, 1);
                for (int pz = 0; pz < 2; ++pz) n += diff_words(r.ex[pz], r.inc[pz]) + diff_words(r.rms[pz], r.inc[pz]);
            }
            caught += n > 0;
            CHECK(n > 0, "mutant not caught: the other mac rounding");
        }
        // the arms' policy: a dummy float4 read (the load audit must see it)
        {
            const Cfg c{3, 1, 1, 0, M_OUT, E + 4, 0, 0, 1e-6f};
            const Call k = call_of(W, c);
            rec.loads.clear();
            rec.on = true;
            arm_dispatch<HostOpsT<false, true>>(k, c.ns, KIND_OUT, 1, true);
            rec.on = false;
            const Audit a = audit(W, k, c, KIND_OUT);
            caught += a.bad > 0;
            CHECK(a.bad > 0, "mutant not caught: a dummy float4 read");
        }
        std::printf("4. sensitivity: %d / %zu mutants caught: %s\n", caught, muts.size() + 2, fails == f0 ? "ok" : "FAIL");
    }

    if (fails) { std::printf("test_mix_live (%s): %d FAILURES\n", BUILD, fails); return 1; }
    std::printf("test_mix_live (%s): all checks passed (%lld configurations)\n", BUILD, nconfigs);
    return 0;
}
#undef CHECK // (its last use is above: the file leaves no macro of its own defined)
#if defined(CHECK) || defined(INK_MIX_LIVE_HOST_ONLY)
#error "test_mix_live.cpp leaked a macro"
#endif
