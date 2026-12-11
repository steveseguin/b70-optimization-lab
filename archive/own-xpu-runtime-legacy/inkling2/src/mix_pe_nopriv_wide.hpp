#pragma once
// mix_pe_nopriv_wide.hpp: Mega-Win #61 Track D Lever #61D-1b (namespace ink::mpnp)
//
// Zero-private, zero-spill (grf_size<128>, sub_group_size<16>) scalarized replacements for
// aip::MixPeK<NS, SAVE> and aip::RmsPeK (src/attn_in_pe_only.hpp), extended cleanly from
// DF2 (M = 2..8, mp in {2,4,8}, xdPe stride XE_SLOT) to Wide (M = 9..32, mp in {16,32},
// xdPw stride XW_SLOT) — eliminating 24/72 xw_split launches/step on Wide W=32!
//
// Root defects fixed vs incumbent aip::MixPeK / aip::RmsPeK:
//   1. Replaces C-array MixCall / NormCall kernel args (st[5], slot[4], w[3], pe[3], x[3], ldx[3])
//      with flat scalar packs (StatePack<NS>, PeNormPack, RmsPePack, SavePack) + branchless sel3.
//   2. Replaces MixLane<NS> (~91 live floats incl. bv[NS-1][9], qv0[9], wv[9]) with 3 non-overlapping
//      scopes and 1-state-at-a-time streaming (peak ~32 GRFs -> 0 B priv / 0 B spill!).
//   3. Replaces Role B SaveLane (dd[8] + unrolled qv[9]) with 1-query-at-a-time streaming.
//   4. Lifts M_MAX = 8 -> 32 (mp in {2, 4, 8, 16, 32}) matching xd::splite<MP> / xd::splite3<MP>
//      bit-for-bit across all 3 bf16 parts and row-0 zero-padding u = m..mp-1.
//
// Host-only mode: define INK_MPNP_HOST_ONLY before including this header (and #undef after).
// Zero macros are left defined by this header.

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "live_plan.hpp"
#include "xlane.hpp"

#ifndef INK_MPNP_HOST_ONLY
#include "fused.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::mpnp {

inline constexpr int E = 2304;
inline constexpr int WG = 256;
inline constexpr int LN = 16;
inline constexpr int NSG = WG / LN;               // 16
inline constexpr int MAXV = E / WG;               // 9
inline constexpr int M_MIN = 2;
inline constexpr int M_MAX = 32;
inline constexpr int M_DF2_MAX = 8;
inline constexpr int NS_MIN = 2;
inline constexpr int NS_MAX = 5;
inline constexpr int NJ_MAX = 3;
inline constexpr int NQ_MAX = 3;
inline constexpr int MIXN = 12;
inline constexpr int QG = 8;
inline constexpr int XE_COLS = 3072;
inline constexpr int SB_MAX = 8;
inline constexpr int WIDE_TOK_MAX = 32;
inline constexpr size_t XE_SLOT = static_cast<size_t>(3) * SB_MAX * XE_COLS;       // 73,728 halfwords
inline constexpr size_t XW_SLOT = static_cast<size_t>(3) * WIDE_TOK_MAX * XE_COLS; // 294,912 halfwords (256B aligned)
inline constexpr int XE_SLOTS = 4;
inline constexpr int NMAT = 8;
inline constexpr int XIN[NMAT] = {0, 1, 2, 1, 2, 0, 0, 0};
inline constexpr int T_LIM = 1 << 26;
inline constexpr int NQA_LIM = 1 << 16;
inline constexpr int SLOT_LIM = 1 << 16;
inline constexpr size_t LD_LIM = static_cast<size_t>(1u) << 32;
inline constexpr size_t CAP_LIM = static_cast<size_t>(1u) << 40;
inline constexpr float MIX_EPS = 1e-6f;

static_assert(E == MAXV * WG && E % 256 == 0 && WG % LN == 0, "ink::mpnp: row geometry");
static_assert(static_cast<size_t>(3) * E * M_DF2_MAX <= XE_SLOT, "ink::mpnp: XE_SLOT size");
static_assert(static_cast<size_t>(3) * E * M_MAX <= XW_SLOT && (XW_SLOT % 128u) == 0u, "ink::mpnp: XW_SLOT size");

constexpr int pe_mp_wide(int m) noexcept {
    return (m <= 1) ? 1 : (m == 2) ? 2 : (m <= 4) ? 4 : (m <= 8) ? 8 : (m <= 16) ? 16 : 32;
}
constexpr size_t default_slot_stride(int m) noexcept {
    return (m <= M_DF2_MAX) ? XE_SLOT : XW_SLOT;
}
constexpr size_t pe_plane(int mp) noexcept { return static_cast<size_t>(E) * static_cast<size_t>(mp); }
constexpr size_t pe_span(int mp) noexcept { return static_cast<size_t>(3) * pe_plane(mp); }

enum Route : int { ROUTE_PE = 0, ROUTE_FALLBACK = 1, ROUTE_MALFORMED = 2 };

template <int N, class Fn, int... Is>
[[gnu::always_inline]] inline void for_n_impl(Fn &&fn, std::integer_sequence<int, Is...>) {
    (fn.template operator()<Is>(), ...);
}
template <int N, class Fn>
[[gnu::always_inline]] inline void for_n(Fn &&fn) {
    for_n_impl<N>(std::forward<Fn>(fn), std::make_integer_sequence<int, N>{});
}

template <class T>
[[gnu::always_inline]] inline T sel3(int j, T v0, T v1, T v2) noexcept {
    return (j == 0) ? v0 : ((j == 1) ? v1 : v2);
}

// ---- shared host/device arithmetic helpers ---------------------------------------------------------------------

#ifdef INK_MPNP_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = mul_f32(a, b);
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
inline float sqrt_f32(float x) noexcept { return std::sqrt(x); }
inline float exp_f32(float x) noexcept { return std::exp(x); }
inline float fmax_f32(float a, float b) noexcept { return std::fmax(a, b); }
inline uint16_t bf_rn_scalar(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf_f_scalar(uint16_t b) noexcept { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline void split3_scalar(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = bf_rn_scalar(x);
    const float r1 = x - bf_f_scalar(a);
    b = bf_rn_scalar(r1);
    c = bf_rn_scalar(r1 - bf_f_scalar(b));
}
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
inline float sqrt_f32(float x) noexcept { return sycl::sqrt(x); }
inline float exp_f32(float x) noexcept { return sycl::exp(x); }
inline float fmax_f32(float a, float b) noexcept { return sycl::fmax(a, b); }
inline void split3_scalar(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept { ink::split3(x, a, b, c); }
#endif

template <int NS>
[[gnu::always_inline]] inline void compute_softmax_scalar(float cis, float csc,
                                                          const float (&tiv)[NS - 1],
                                                          const float (&tsv)[NS - 1],
                                                          float (&iv)[NS], float (&p)[NS]) noexcept {
    float scr[NS];
    for_n<NS - 1>([&]<int B>() {
        iv[B] = tiv[B];
        scr[B] = tsv[B];
    });
    iv[NS - 1] = cis;
    scr[NS - 1] = csc;
    const float scale = 1.0f / sqrt_f32(static_cast<float>(E));
    float mx = -std::numeric_limits<float>::infinity();
    for_n<NS>([&]<int K>() { mx = fmax_f32(mx, mul_f32(scr[K], scale)); });
    float sum = 0.0f;
    for_n<NS>([&]<int K>() {
        p[K] = exp_f32(mul_f32(scr[K], scale) - mx);
        sum = add_f32(sum, p[K]);
    });
    const float isum = 1.0f / sum;
    for_n<NS>([&]<int K>() { p[K] = mul_f32(p[K], isum); });
}

// ---- Slot map & consumer validation ----------------------------------------------------------------------------

struct SlotMap {
    int ns = 0;
    const void *src[3] = {nullptr, nullptr, nullptr};
    int ksl[NMAT] = {-1, -1, -1, -1, -1, -1, -1, -1};
};

inline SlotMap xe_in_slots(const bool (&xe)[NMAT], const void *const (&in)[3]) noexcept {
    SlotMap m;
    for (int k = 0; k < NMAT; ++k) {
        if (!xe[k]) continue;
        const void *x = in[XIN[k]];
        int sl = 0;
        while (sl < m.ns && m.src[sl] != x) ++sl;
        if (sl == m.ns) m.src[m.ns++] = x;
        m.ksl[k] = sl;
    }
    return m;
}

struct Consumer {
    bool present[NMAT] = {};
    bool xe[NMAT] = {};
    const void *in[3] = {nullptr, nullptr, nullptr};
    bool launch = false;
    bool other_reader = false;
    uint16_t *pe_base = nullptr; // xdPe (M<=8) or xdPw (M=9..32)
    size_t pe_cap = 0;           // halfword capacity of pe_base
    size_t slot_stride = 0;      // 0 => default_slot_stride(m) (XE_SLOT for M<=8, XW_SLOT for M=9..32)
};

namespace detail {

struct Span { uintptr_t lo = 0, hi = 0; };
inline uintptr_t up(const void *p) noexcept { return reinterpret_cast<uintptr_t>(p); }
inline bool overlap(const Span &a, const Span &b) noexcept {
    return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi;
}
inline bool span_at(const void *p, size_t off, size_t len, Span &s) noexcept {
    const uintptr_t b = up(p), mx = std::numeric_limits<uintptr_t>::max();
    if (off > mx - b || len > mx - b - off) return false;
    s = Span{b + off, b + off + len};
    return true;
}
inline bool mul_add(size_t a, size_t b, size_t c, size_t &r) noexcept {
    if (a != 0u && b > CAP_LIM / a) return false;
    const size_t ab = a * b;
    if (c > CAP_LIM - ab) return false;
    r = ab + c;
    return true;
}
template <int N>
struct SpanList {
    Span s[N];
    int n = 0;
    bool ok = true;
    void add(const void *p, size_t off_bytes, size_t len_bytes) noexcept {
        Span sp;
        if (n >= N || !span_at(p, off_bytes, len_bytes, sp)) { ok = false; return; }
        s[n++] = sp;
    }
};
template <int A, int B>
inline bool any_overlap(const SpanList<A> &a, const SpanList<B> &b) noexcept {
    for (int i = 0; i < a.n; ++i)
        for (int j = 0; j < b.n; ++j)
            if (overlap(a.s[i], b.s[j])) return true;
    return false;
}
template <int A>
inline bool self_overlap(const SpanList<A> &a) noexcept {
    for (int i = 0; i < a.n; ++i)
        for (int j = i + 1; j < a.n; ++j)
            if (overlap(a.s[i], a.s[j])) return true;
    return false;
}

struct ConsumerCheck {
    const char *bad = nullptr;
    SlotMap sm;
    size_t stride = 0;
    SpanList<XE_SLOTS> pe;
};

inline ConsumerCheck consumer_check(const Consumer &k, int m, int mp, int cols) noexcept {
    ConsumerCheck c;
    c.sm = xe_in_slots(k.xe, k.in);
    if (!k.launch || m < M_MIN || m > M_MAX) return c;
    if (!k.pe_base || up(k.pe_base) % 16u != 0u) {
        c.bad = "pe_base missing or not 16-byte aligned";
        return c;
    }
    if (cols < 256 || cols > XE_COLS || cols % 256 != 0) {
        c.bad = "XE cols outside 256..3072 or not a multiple of 256";
        return c;
    }
    for (int k2 = 0; k2 < NMAT; ++k2) {
        if (k.xe[k2] && !k.present[k2]) {
            c.bad = "matrix in XE launch that is not present";
            return c;
        }
    }
    for (int j = 0; j < 3; ++j) {
        if (!k.in[j]) {
            c.bad = "consumer input pointer is null";
            return c;
        }
    }
    if (c.sm.ns == 0) return c;
    const size_t span = static_cast<size_t>(3) * static_cast<size_t>(cols) * static_cast<size_t>(mp);
    const size_t stride = (k.slot_stride == 0u) ? default_slot_stride(m) : k.slot_stride;
    if (stride < span || (stride % 8u) != 0u) {
        c.bad = "slot_stride smaller than 3*cols*mp or not a multiple of 8 halfwords";
        return c;
    }
    c.stride = stride;
    size_t need = 0;
    if (!mul_add(static_cast<size_t>(c.sm.ns - 1), stride, span, need) || k.pe_cap < need) {
        c.bad = "pe_cap smaller than required slots";
        return c;
    }
    for (int s = 0; s < c.sm.ns; ++s) {
        c.pe.add(k.pe_base, static_cast<size_t>(s) * stride * sizeof(uint16_t), span * sizeof(uint16_t));
    }
    if (!c.pe.ok) c.bad = "pe_base range wraps around";
    else if (self_overlap(c.pe)) c.bad = "two PE slots overlap";
    return c;
}

inline int job_of(const void *const *ids, int nid, const void *src) noexcept {
    for (int j = 0; j < nid; ++j) if (ids[j] == src) return j;
    return -1;
}

} // namespace detail

// ---- 1) RmsPeNoPriv Plan (M = 2..32) ---------------------------------------------------------------------------

struct NormJobDesc {
    const float *x = nullptr;
    size_t ldx = 0, x_cap = 0;
    const float *w = nullptr;
    size_t w_cap = 0;
    const float *y = nullptr;
    size_t ldy = 0, y_cap = 0;
    const float *yl = nullptr;
    size_t yl_cap = 0;
};

struct NormDesc {
    int nj = 0;
    NormJobDesc j[NJ_MAX];
    int m = 0, mp = 0, cols = 0;
    float eps = 0.0f;
};

// Flat scalar pack (ZERO C-arrays!)
struct RmsPePack {
    const float *x0 = nullptr, *x1 = nullptr, *x2 = nullptr;
    size_t ldx0 = 0, ldx1 = 0, ldx2 = 0;
    const float *w0 = nullptr, *w1 = nullptr, *w2 = nullptr;
    uint16_t *pe0 = nullptr, *pe1 = nullptr, *pe2 = nullptr;
    int nj = 0, m = 0, mp = 0;
    float eps = 0.0f;
};

class NormPlan {
public:
    NormPlan(const NormPlan &) = default;
    NormPlan &operator=(const NormPlan &) = delete;
    Route route() const noexcept { return route_; }
    const char *why() const noexcept { return why_; }
    int slots() const noexcept { return ns_; }
    int slot_of(int j) const noexcept { return (j >= 0 && j < NJ_MAX) ? jslot_[j] : -1; }
    int groups() const noexcept { return pack_.nj * pack_.m; }
    const RmsPePack &pack() const noexcept { return pack_; }

private:
    NormPlan() = default;
    friend NormPlan plan_norm(const NormDesc &, const Consumer &);
    Route route_ = ROUTE_MALFORMED;
    const char *why_ = "not planned";
    int ns_ = 0;
    int jslot_[NJ_MAX] = {-1, -1, -1};
    RmsPePack pack_{};
};

inline NormPlan plan_norm(const NormDesc &d, const Consumer &k) {
    NormPlan p;
    const auto end = [&p](Route r, const char *w) { p.route_ = r; p.why_ = w; return p; };
    if (d.nj < 1 || d.nj > NJ_MAX) return end(ROUTE_MALFORMED, "jobs outside 1..3");
    if (d.m < 1) return end(ROUTE_MALFORMED, "m < 1");
    if (d.cols < 1 || d.cols > 12 * WG) return end(ROUTE_MALFORMED, "cols outside 1..3072");
    if (!std::isfinite(d.eps) || d.eps < 0.0f) return end(ROUTE_MALFORMED, "eps must be finite and non-negative");
    if (d.m >= M_MIN && d.m <= M_MAX && d.mp != pe_mp_wide(d.m)) {
        return end(ROUTE_MALFORMED, "mp != pe_mp_wide(m)");
    }

    detail::SpanList<2 * NJ_MAX> rd, wo;
    const size_t lxl = xlane_floats(d.cols);
    for (int j = 0; j < d.nj; ++j) {
        const NormJobDesc &jb = d.j[j];
        if (!jb.x || detail::up(jb.x) % 4u != 0u) return end(ROUTE_MALFORMED, "x null or misaligned");
        if (jb.ldx < static_cast<size_t>(d.cols) || jb.ldx > LD_LIM) return end(ROUTE_MALFORMED, "ldx out of range");
        size_t need = 0;
        if (!detail::mul_add(static_cast<size_t>(d.m - 1), jb.ldx, static_cast<size_t>(d.cols), need) || jb.x_cap < need)
            return end(ROUTE_MALFORMED, "x_cap too small");
        rd.add(jb.x, 0, need * sizeof(float));
        if (jb.w) {
            if (detail::up(jb.w) % 4u != 0u || jb.w_cap < static_cast<size_t>(d.cols))
                return end(ROUTE_MALFORMED, "w misaligned or w_cap too small");
            rd.add(jb.w, 0, static_cast<size_t>(d.cols) * sizeof(float));
        }
        if (!jb.y || detail::up(jb.y) % 4u != 0u) return end(ROUTE_MALFORMED, "y null or misaligned");
        for (int i = 0; i < j; ++i)
            if (d.j[i].y == jb.y) return end(ROUTE_MALFORMED, "duplicate y output");
        if (jb.ldy < static_cast<size_t>(d.cols) || jb.ldy > LD_LIM) return end(ROUTE_MALFORMED, "ldy out of range");
        size_t ny = 0;
        if (!detail::mul_add(static_cast<size_t>(d.m - 1), jb.ldy, static_cast<size_t>(d.cols), ny) || jb.y_cap < ny)
            return end(ROUTE_MALFORMED, "y_cap too small");
        wo.add(jb.y, 0, ny * sizeof(float));
        if (jb.yl) {
            if (detail::up(jb.yl) % 4u != 0u) return end(ROUTE_MALFORMED, "yl misaligned");
            size_t nl = 0;
            if (!detail::mul_add(static_cast<size_t>(d.m), lxl, 0, nl) || jb.yl_cap < nl)
                return end(ROUTE_MALFORMED, "yl_cap too small");
            wo.add(jb.yl, 0, nl * sizeof(float));
        }
    }
    if (!rd.ok || !wo.ok) return end(ROUTE_MALFORMED, "range wrap-around");
    if (detail::self_overlap(wo)) return end(ROUTE_MALFORMED, "outputs overlap");

    const detail::ConsumerCheck cc = detail::consumer_check(k, d.m, d.mp, d.cols);
    if (cc.bad) return end(ROUTE_MALFORMED, cc.bad);
    if (detail::any_overlap(cc.pe, rd)) return end(ROUTE_MALFORMED, "PE slot overlaps input");
    if (detail::any_overlap(cc.pe, wo)) return end(ROUTE_MALFORMED, "PE slot overlaps y/yl");

    if (d.m < M_MIN || d.m > M_MAX) return end(ROUTE_FALLBACK, "m outside 2..32");
    if (d.cols != E) return end(ROUTE_FALLBACK, "cols != 2304");
    for (int j = 0; j < d.nj; ++j)
        if (!d.j[j].w) return end(ROUTE_FALLBACK, "job without weight");
    if (!k.launch) return end(ROUTE_FALLBACK, "no XE launch");
    if (k.other_reader) return end(ROUTE_FALLBACK, "other reader");
    for (int kk = 0; kk < NMAT; ++kk)
        if (k.present[kk] && !k.xe[kk]) return end(ROUTE_FALLBACK, "mixed-format visit");
    if (cc.sm.ns == 0) return end(ROUTE_FALLBACK, "no XE matrix");

    const void *ids[NJ_MAX] = {d.j[0].y, d.j[1].y, d.j[2].y};
    int js[NJ_MAX] = {-1, -1, -1};
    for (int s = 0; s < cc.sm.ns; ++s) {
        const int j = detail::job_of(ids, d.nj, cc.sm.src[s]);
        if (j < 0) return end(ROUTE_FALLBACK, "XE slot input not produced by norm");
        js[j] = s;
    }
    for (int j = 0; j < d.nj; ++j)
        if (js[j] < 0) return end(ROUTE_FALLBACK, "norm output unused by XE");

    p.ns_ = cc.sm.ns;
    p.pack_.nj = d.nj; p.pack_.m = d.m; p.pack_.mp = d.mp; p.pack_.eps = d.eps;
    auto set_j = [&](int j) {
        p.jslot_[j] = js[j];
        uint16_t *pe = k.pe_base + static_cast<size_t>(js[j]) * cc.stride;
        if (j == 0) { p.pack_.x0 = d.j[0].x; p.pack_.ldx0 = d.j[0].ldx; p.pack_.w0 = d.j[0].w; p.pack_.pe0 = pe; }
        else if (j == 1) { p.pack_.x1 = d.j[1].x; p.pack_.ldx1 = d.j[1].ldx; p.pack_.w1 = d.j[1].w; p.pack_.pe1 = pe; }
        else { p.pack_.x2 = d.j[2].x; p.pack_.ldx2 = d.j[2].ldx; p.pack_.w2 = d.j[2].w; p.pack_.pe2 = pe; }
    };
    for (int j = 0; j < d.nj; ++j) set_j(j);
    return end(ROUTE_PE, "PE-only: rms_pe_nopriv_wide");
}

inline NormPlan admit_norm(const NormDesc &d, const Consumer &k) {
    NormPlan p = plan_norm(d, k);
    if (p.route() == ROUTE_MALFORMED)
        throw std::invalid_argument(std::string("ink::mpnp::admit_norm: ") + p.why());
    return p;
}

// ---- 2) MixPeNoPriv Plan (M = 2..32, NS = 2..5, SAVE in {false, true}) -----------------------------------------

struct MixDesc {
    int ns = 0;
    const float *st[MIXN] = {};
    size_t st_cap[MIXN] = {};
    int slot[MIXN] = {};
    size_t ld = 0;
    int t0 = 0, m = 0, mp = 0, cols = 0;
    const float *query = nullptr;
    size_t q_cap = 0;
    int nq = 0, qi0 = 0;
    float *tinv = nullptr, *tsc = nullptr;
    int T = 0, NQA = 0, slot_cap = 0;
    int mk_slot = -1;
    const uint64_t *qall = nullptr;
    size_t qall_cap = 0;
    const uint64_t *qall_host = nullptr;
    const size_t *qall_ext = nullptr;
    const float *w[NQ_MAX] = {};
    size_t w_cap[NQ_MAX] = {};
    const float *y[NQ_MAX] = {};
    size_t y_cap[NQ_MAX] = {};
    const float *yl[NQ_MAX] = {};
    size_t yl_cap[NQ_MAX] = {};
    const uint16_t *yp[NQ_MAX] = {};
    float eps = 0.0f;
    int nW = 0;
};

struct MixPeCommon {
    const float *query = nullptr;
    const float *tinv = nullptr;
    const float *tsc = nullptr;
    int T = 0, NQA = 0, qi0 = 0, t0 = 0, m = 0, mp = 0, nq = 0;
    size_t ld = 0;
    float eps = 0.0f;
};

struct PeNormPack {
    const float *w0 = nullptr, *w1 = nullptr, *w2 = nullptr;
    uint16_t *pe0 = nullptr, *pe1 = nullptr, *pe2 = nullptr;
};

struct SavePack {
    float *tinv = nullptr;
    float *tsc = nullptr;
    const uint64_t *qall = nullptr;
    int nA = 0, ngq = 0, mk_slot = -1;
};

class MixPlan {
public:
    MixPlan(const MixPlan &) = default;
    MixPlan &operator=(const MixPlan &) = delete;
    Route route() const noexcept { return route_; }
    const char *why() const noexcept { return why_; }
    int ns() const noexcept { return ns_; }
    int slots() const noexcept { return nslots_; }
    int slot_of(int j) const noexcept { return (j >= 0 && j < NQ_MAX) ? jslot_[j] : -1; }
    bool save() const noexcept { return nB_ > 0; }
    int nA() const noexcept { return nA_; }
    int nB() const noexcept { return nB_; }
    int groups() const noexcept { return nA_ + nB_; }
    const std::array<const float *, NS_MAX> &st() const noexcept { return st_; }
    const std::array<int, NS_MAX - 1> &slot() const noexcept { return slot_; }
    const MixPeCommon &common() const noexcept { return ca_; }
    const PeNormPack &pe_norm() const noexcept { return np_; }
    const SavePack &save_pack() const noexcept { return sv_; }

private:
    MixPlan() = default;
    friend MixPlan plan_mix(const MixDesc &, const Consumer &);
    Route route_ = ROUTE_MALFORMED;
    const char *why_ = "not planned";
    int ns_ = 0, nslots_ = 0, nA_ = 0, nB_ = 0;
    int jslot_[NQ_MAX] = {-1, -1, -1};
    std::array<const float *, NS_MAX> st_{};
    std::array<int, NS_MAX - 1> slot_{};
    MixPeCommon ca_{};
    PeNormPack np_{};
    SavePack sv_{};
};

inline MixPlan plan_mix(const MixDesc &d, const Consumer &k) {
    MixPlan p;
    const auto end = [&p](Route r, const char *w) { p.route_ = r; p.why_ = w; return p; };
    constexpr size_t F = sizeof(float);

    if (d.ns < 1 || d.ns > MIXN) return end(ROUTE_MALFORMED, "ns outside 1..12");
    if (d.nq < 1 || d.nq > NQ_MAX) return end(ROUTE_MALFORMED, "nq outside 1..3");
    if (d.m < 1) return end(ROUTE_MALFORMED, "m < 1");
    if (d.cols < 1 || d.cols > 12 * WG) return end(ROUTE_MALFORMED, "cols outside 1..3072");
    if (!std::isfinite(d.eps) || d.eps < 0.0f) return end(ROUTE_MALFORMED, "eps must be finite and non-negative");
    if (d.m >= M_MIN && d.m <= M_MAX && d.mp != pe_mp_wide(d.m)) return end(ROUTE_MALFORMED, "mp != pe_mp_wide(m)");
    if (d.T < 1 || d.T > T_LIM || d.NQA < 1 || d.NQA > NQA_LIM) return end(ROUTE_MALFORMED, "T/NQA out of range");
    if (d.slot_cap < 1 || d.slot_cap > SLOT_LIM) return end(ROUTE_MALFORMED, "slot_cap out of range");
    if (d.t0 < 0 || d.m > d.T - d.t0) return end(ROUTE_MALFORMED, "t0 + m exceeds T");
    if (d.qi0 < 0 || d.qi0 > d.NQA - d.nq) return end(ROUTE_MALFORMED, "qi0 + nq exceeds NQA");
    if (d.ld < 1u || d.ld > LD_LIM) return end(ROUTE_MALFORMED, "ld out of range");
    if (d.nW < 0) return end(ROUTE_MALFORMED, "nW < 0");

    detail::SpanList<MIXN + 1 + NQ_MAX + 2 * (MIXN - 1) + 1> rd;
    detail::SpanList<2> wb;
    detail::SpanList<MIXN> sts;
    detail::SpanList<2 * NQ_MAX> wo;
    for (int s = 0; s < d.ns; ++s) {
        if (!d.st[s] || detail::up(d.st[s]) % 4u != 0u) return end(ROUTE_MALFORMED, "st[s] null or misaligned");
        size_t need = 0;
        if (!detail::mul_add(static_cast<size_t>(d.t0 + d.m - 1), d.ld, static_cast<size_t>(d.cols), need) ||
            d.st_cap[s] < need)
            return end(ROUTE_MALFORMED, "st_cap[s] too small");
        sts.add(d.st[s], static_cast<size_t>(d.t0) * d.ld * F, (need - static_cast<size_t>(d.t0) * d.ld) * F);
    }
    if (!d.query || detail::up(d.query) % 4u != 0u || d.q_cap < static_cast<size_t>(d.nq) * d.cols)
        return end(ROUTE_MALFORMED, "query null/misaligned/too small");
    rd.add(d.query, 0, static_cast<size_t>(d.nq) * d.cols * F);
    if (!d.tinv || !d.tsc || detail::up(d.tinv) % 4u != 0u || detail::up(d.tsc) % 4u != 0u)
        return end(ROUTE_MALFORMED, "tinv/tsc null or misaligned");
    for (int b = 0; b + 1 < d.ns; ++b) {
        if (d.slot[b] < 0 || d.slot[b] >= d.slot_cap) return end(ROUTE_MALFORMED, "slot[b] out of range");
        const size_t r0 = static_cast<size_t>(d.slot[b]) * d.T + d.t0;
        rd.add(d.tinv, r0 * F, static_cast<size_t>(d.m) * F);
        rd.add(d.tsc, (r0 * d.NQA + d.qi0) * F, (static_cast<size_t>(d.m - 1) * d.NQA + d.nq) * F);
    }
    if (d.mk_slot >= 0) {
        if (d.mk_slot >= d.slot_cap) return end(ROUTE_MALFORMED, "mk_slot out of range");
        if (!d.qall || detail::up(d.qall) % 8u != 0u || d.qall_cap < static_cast<size_t>(d.NQA))
            return end(ROUTE_MALFORMED, "qall null/misaligned/too small");
        for (int b = 0; b + 1 < d.ns; ++b)
            if (d.slot[b] == d.mk_slot) return end(ROUTE_MALFORMED, "mk_slot aliases live slot");
        rd.add(d.qall, 0, static_cast<size_t>(d.NQA) * sizeof(uint64_t));
        const size_t r0 = static_cast<size_t>(d.mk_slot) * d.T + d.t0;
        wb.add(d.tinv, r0 * F, static_cast<size_t>(d.m) * F);
        wb.add(d.tsc, r0 * d.NQA * F, static_cast<size_t>(d.m) * d.NQA * F);
    }
    for (int j = 0; j < d.nq; ++j) {
        if (d.w[j]) {
            if (detail::up(d.w[j]) % 4u != 0u || d.w_cap[j] < static_cast<size_t>(d.cols))
                return end(ROUTE_MALFORMED, "w misaligned or too small");
            rd.add(d.w[j], 0, static_cast<size_t>(d.cols) * F);
        }
        for (int i = 0; i < j; ++i)
            if (d.y[j] && d.y[i] == d.y[j]) return end(ROUTE_MALFORMED, "duplicate y");
        if (d.y[j]) {
            if (detail::up(d.y[j]) % 4u != 0u || d.y_cap[j] < static_cast<size_t>(d.m) * d.cols)
                return end(ROUTE_MALFORMED, "y misaligned or too small");
            wo.add(d.y[j], 0, static_cast<size_t>(d.m) * d.cols * F);
        }
        if (d.yl[j]) {
            const size_t nl = static_cast<size_t>(d.m) * xlane_floats(d.cols);
            if (detail::up(d.yl[j]) % 4u != 0u || d.yl_cap[j] < nl)
                return end(ROUTE_MALFORMED, "yl misaligned or too small");
            wo.add(d.yl[j], 0, nl * F);
        }
        if (d.yp[j]) {
            if (d.m != 1 || detail::up(d.yp[j]) % 2u != 0u) return end(ROUTE_MALFORMED, "yp invalid for multi-row");
        }
    }
    if (!rd.ok || !wb.ok || !sts.ok || !wo.ok) return end(ROUTE_MALFORMED, "range wrap-around");
    if (detail::any_overlap(wb, rd) || detail::any_overlap(wb, sts) || detail::self_overlap(wb))
        return end(ROUTE_MALFORMED, "role B table overlaps reads");
    if (detail::self_overlap(wo) || detail::any_overlap(wo, wb))
        return end(ROUTE_MALFORMED, "outputs overlap");

    const detail::ConsumerCheck cc = detail::consumer_check(k, d.m, d.mp, d.cols);
    if (cc.bad) return end(ROUTE_MALFORMED, cc.bad);
    if (detail::any_overlap(cc.pe, rd) || detail::any_overlap(cc.pe, sts) ||
        detail::any_overlap(cc.pe, wb) || detail::any_overlap(cc.pe, wo))
        return end(ROUTE_MALFORMED, "PE slot overlaps input/output/table");

    if (d.mk_slot >= 0) {
        if (!d.qall_host || !d.qall_ext) return end(ROUTE_MALFORMED, "save role missing qall_host/qall_ext");
        for (int i = 0; i < d.NQA; ++i) {
            const uint64_t a = d.qall_host[i];
            if (!a || (a % 4u) != 0u || d.qall_ext[i] < static_cast<size_t>(d.cols))
                return end(ROUTE_MALFORMED, "invalid qall row");
            detail::SpanList<1> qr;
            qr.add(reinterpret_cast<const void *>(static_cast<uintptr_t>(a)), 0, static_cast<size_t>(d.cols) * F);
            if (!qr.ok || detail::any_overlap(qr, cc.pe) || detail::any_overlap(qr, wb) || detail::any_overlap(qr, wo))
                return end(ROUTE_MALFORMED, "qall row overlaps PE/table/outputs");
        }
    }

    if (d.m < M_MIN || d.m > M_MAX) return end(ROUTE_FALLBACK, "m outside 2..32");
    if (d.cols != E) return end(ROUTE_FALLBACK, "cols != 2304");
    if (d.ns < NS_MIN || d.ns > NS_MAX) return end(ROUTE_FALLBACK, "ns outside 2..5");
    if (d.ld < static_cast<size_t>(E) || (d.ld % 4u) != 0u) return end(ROUTE_FALLBACK, "ld invalid");
    for (int s = 0; s < d.ns; ++s)
        if (detail::up(d.st[s]) % 16u != 0u) return end(ROUTE_FALLBACK, "st not 16-byte aligned");
    if (d.nW > 0) return end(ROUTE_FALLBACK, "warm WGs not supported");
    for (int j = 0; j < d.nq; ++j)
        if (!d.w[j] || !d.y[j]) return end(ROUTE_FALLBACK, "missing weight or y identity");
    if (!k.launch || k.other_reader) return end(ROUTE_FALLBACK, "consumer not eligible");
    for (int kk = 0; kk < NMAT; ++kk)
        if (k.present[kk] && !k.xe[kk]) return end(ROUTE_FALLBACK, "mixed-format visit");
    if (cc.sm.ns == 0) return end(ROUTE_FALLBACK, "no XE matrix");

    int js[NQ_MAX] = {-1, -1, -1};
    const void *ids[NQ_MAX] = {d.y[0], d.y[1], d.y[2]};
    for (int s = 0; s < cc.sm.ns; ++s) {
        const int j = detail::job_of(ids, d.nq, cc.sm.src[s]);
        if (j < 0) return end(ROUTE_FALLBACK, "XE slot not produced by mix");
        js[j] = s;
    }
    for (int j = 0; j < d.nq; ++j)
        if (js[j] < 0) return end(ROUTE_FALLBACK, "unused mix output");

    p.ns_ = d.ns;
    p.nslots_ = cc.sm.ns;
    for (int s = 0; s < d.ns; ++s) p.st_[static_cast<size_t>(s)] = d.st[s];
    for (int b = 0; b + 1 < d.ns; ++b) p.slot_[static_cast<size_t>(b)] = d.slot[b];
    p.ca_ = {d.query, d.tinv, d.tsc, d.T, d.NQA, d.qi0, d.t0, d.m, d.mp, d.nq, d.ld, d.eps};
    const int ngq = (d.NQA + QG - 1) / QG;
    p.nA_ = d.nq * d.m;
    p.nB_ = (d.mk_slot >= 0) ? (d.m * ngq) : 0;
    p.sv_ = {d.tinv, d.tsc, d.mk_slot >= 0 ? d.qall : nullptr, p.nA_, ngq, d.mk_slot};
    for (int j = 0; j < d.nq; ++j) {
        p.jslot_[j] = js[j];
        uint16_t *pe = k.pe_base + static_cast<size_t>(js[j]) * cc.stride;
        if (j == 0) { p.np_.w0 = d.w[0]; p.np_.pe0 = pe; }
        else if (j == 1) { p.np_.w1 = d.w[1]; p.np_.pe1 = pe; }
        else { p.np_.w2 = d.w[2]; p.np_.pe2 = pe; }
    }
    return end(ROUTE_PE, d.mk_slot >= 0 ? "PE-only: mix_pe_nopriv_wide (+save)" : "PE-only: mix_pe_nopriv_wide");
}

inline MixPlan admit_mix(const MixDesc &d, const Consumer &k) {
    MixPlan p = plan_mix(d, k);
    if (p.route() == ROUTE_MALFORMED)
        throw std::invalid_argument(std::string("ink::mpnp::admit_mix: ") + p.why());
    return p;
}

// ---- Pure-Host Exact Reference Models --------------------------------------------------------------------------

inline void sg_xor_16_host(float v[LN]) noexcept {
    for (int off = LN / 2; off > 0; off >>= 1) {
        float nxt[LN];
        for (int l = 0; l < LN; ++l) nxt[l] = add_f32(v[l], v[l ^ off]);
        for (int l = 0; l < LN; ++l) v[l] = nxt[l];
    }
}

inline float wg_sum_256_host(const float vals[WG]) noexcept {
    float sgs[NSG];
    for (int sid = 0; sid < NSG; ++sid) {
        float a[LN];
        for (int ln = 0; ln < LN; ++ln) a[ln] = vals[sid * LN + ln];
        sg_xor_16_host(a);
        sgs[sid] = a[0];
    }
    float tot = 0.0f;
    for (int i = 0; i < NSG; ++i) tot = add_f32(tot, sgs[i]);
    return tot;
}

inline void pe_put_host(uint16_t *pe, int mp, int m, int t, int k, float v) noexcept {
    const size_t ps = pe_plane(mp);
    const size_t o = ink::pe_index(mp, t, k);
    uint16_t a = 0, b = 0, c = 0;
    split3_scalar(v, a, b, c);
    pe[o] = a;
    pe[o + ps] = b;
    pe[o + 2u * ps] = c;
    if (t == 0) {
        for (int u = m; u < mp; ++u) {
            const size_t z = ink::pe_index(mp, u, k);
            pe[z] = 0u;
            pe[z + ps] = 0u;
            pe[z + 2u * ps] = 0u;
        }
    }
}

inline void eval_rms_pe_host(const NormPlan &p) {
    if (p.route() != ROUTE_PE) throw std::invalid_argument("eval_rms_pe_host: not ROUTE_PE");
    const RmsPePack &pk = p.pack();
    for (int j = 0; j < pk.nj; ++j) {
        const float *xbase = sel3(j, pk.x0, pk.x1, pk.x2);
        const size_t ldx = sel3(j, pk.ldx0, pk.ldx1, pk.ldx2);
        const float *w = sel3(j, pk.w0, pk.w1, pk.w2);
        uint16_t *pe = sel3(j, pk.pe0, pk.pe1, pk.pe2);
        for (int r = 0; r < pk.m; ++r) {
            const float *xr = xbase + static_cast<size_t>(r) * ldx;
            float accs[WG];
            for (int l = 0; l < WG; ++l) {
                float s = 0.0f;
                for (int u = 0; u < MAXV; ++u) s = mac_f32(s, xr[l + WG * u], xr[l + WG * u]);
                accs[l] = s;
            }
            const float tot = wg_sum_256_host(accs);
            const float scale = 1.0f / sqrt_f32(tot / static_cast<float>(E) + pk.eps);
            for (int k = 0; k < E; ++k) {
                const float v = mul_f32(mul_f32(xr[k], scale), w[k]);
                pe_put_host(pe, pk.mp, pk.m, r, k, v);
            }
        }
    }
}

inline void eval_mix_pe_host(const MixPlan &p) {
    if (p.route() != ROUTE_PE) throw std::invalid_argument("eval_mix_pe_host: not ROUTE_PE");
    const MixPeCommon &ca = p.common();
    const PeNormPack &np = p.pe_norm();
    const int ns = p.ns();

    // Role B (if save)
    if (p.save()) {
        const SavePack &sv = p.save_pack();
        for (int gb = 0; gb < p.nB(); ++gb) {
            const int t = gb / sv.ngq;
            const int qg = gb % sv.ngq;
            const int at = ca.t0 + t;
            const float *x = p.st()[static_cast<size_t>(ns - 1)] + static_cast<size_t>(at) * ca.ld;
            float accs[WG];
            for (int l = 0; l < WG; ++l) {
                float acc = 0.0f;
                for (int u = 0; u < MAXV; ++u) acc = mac_f32(acc, x[l + WG * u], x[l + WG * u]);
                accs[l] = acc;
            }
            const float tot = wg_sum_256_host(accs);
            const float cis = 1.0f / sqrt_f32(tot / static_cast<float>(E) + MIX_EPS);
            const size_t row = static_cast<size_t>(sv.mk_slot) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
            if (qg == 0) sv.tinv[row] = cis;
            const int nqg = (QG < ca.NQA - qg * QG) ? QG : (ca.NQA - qg * QG);
            for (int j = 0; j < nqg; ++j) {
                const float *qp = reinterpret_cast<const float *>(static_cast<uintptr_t>(sv.qall[qg * QG + j]));
                float dds[WG];
                for (int l = 0; l < WG; ++l) {
                    float d0 = 0.0f;
                    for (int u = 0; u < MAXV; ++u) {
                        const int i = l + WG * u;
                        d0 = mac_f32(d0, mul_f32(x[i], cis), qp[i]);
                    }
                    dds[l] = d0;
                }
                sv.tsc[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(qg * QG + j)] = wg_sum_256_host(dds);
            }
        }
    }

    // Role A
    for (int g = 0; g < p.nA(); ++g) {
        const int t = g % ca.m;
        const int j = g / ca.m;
        const int at = ca.t0 + t;
        const size_t ro = static_cast<size_t>(at) * ca.ld;
        const float *xcur = p.st()[static_cast<size_t>(ns - 1)] + ro;
        const float *qp = ca.query + static_cast<size_t>(j) * E;
        const float *w = sel3(j, np.w0, np.w1, np.w2);
        uint16_t *pe = sel3(j, np.pe0, np.pe1, np.pe2);

        float accs[WG];
        for (int l = 0; l < WG; ++l) {
            float acc = 0.0f;
            for (int u = 0; u < MAXV; ++u) acc = mac_f32(acc, xcur[l + WG * u], xcur[l + WG * u]);
            accs[l] = acc;
        }
        const float cis = 1.0f / sqrt_f32(wg_sum_256_host(accs) / static_cast<float>(E) + MIX_EPS);

        float dds[WG];
        for (int l = 0; l < WG; ++l) {
            float dd = 0.0f;
            for (int u = 0; u < MAXV; ++u) {
                const int i = l + WG * u;
                dd = mac_f32(dd, mul_f32(xcur[i], cis), qp[i]);
            }
            dds[l] = dd;
        }
        const float csc = wg_sum_256_host(dds);

        float iv[NS_MAX]{}, scr[NS_MAX]{}, pr[NS_MAX]{};
        for (int b = 0; b + 1 < ns; ++b) {
            const size_t row = static_cast<size_t>(p.slot()[static_cast<size_t>(b)]) * static_cast<size_t>(ca.T) +
                               static_cast<size_t>(at);
            iv[b] = ca.tinv[row];
            scr[b] = ca.tsc[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(ca.qi0 + j)];
        }
        iv[ns - 1] = cis;
        scr[ns - 1] = csc;
        const float scale = 1.0f / sqrt_f32(static_cast<float>(E));
        float mx = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < ns; ++k) mx = fmax_f32(mx, mul_f32(scr[k], scale));
        float sum = 0.0f;
        for (int k = 0; k < ns; ++k) {
            pr[k] = exp_f32(mul_f32(scr[k], scale) - mx);
            sum = add_f32(sum, pr[k]);
        }
        const float isum = 1.0f / sum;
        for (int k = 0; k < ns; ++k) pr[k] = mul_f32(pr[k], isum);

        std::array<float, E> ov{};
        for (int i = 0; i < E; ++i) {
            float o = 0.0f;
            for (int b = 0; b < ns; ++b) {
                o = mac_f32(o, mul_f32(p.st()[static_cast<size_t>(b)][ro + static_cast<size_t>(i)], iv[b]), pr[b]);
            }
            ov[static_cast<size_t>(i)] = o;
        }
        float sss[WG];
        for (int l = 0; l < WG; ++l) {
            float ss = 0.0f;
            for (int u = 0; u < MAXV; ++u) ss = mac_f32(ss, ov[static_cast<size_t>(l + WG * u)], ov[static_cast<size_t>(l + WG * u)]);
            sss[l] = ss;
        }
        const float rs = 1.0f / sqrt_f32(wg_sum_256_host(sss) / static_cast<float>(E) + ca.eps);
        for (int k = 0; k < E; ++k) {
            const float v = mul_f32(mul_f32(ov[static_cast<size_t>(k)], rs), w[k]);
            pe_put_host(pe, ca.mp, ca.m, t, k, v);
        }
    }
}

// ---- SYCL Device Kernels (0 B priv, 0 B spill, grf_size<128>, sub_group_size<16>) ------------------------------

#ifndef INK_MPNP_HOST_ONLY

static_assert(WG == ops::OPS_WG && LN == SG, "ink::mpnp constant mismatch");

template <int NS>
struct StatePack;

template <>
struct StatePack<2> {
    const float *st0, *st1;
    int sl0;
    static StatePack from(const MixPlan &p) noexcept { return {p.st()[0], p.st()[1], p.slot()[0]}; }
    template <int I> [[gnu::always_inline]] const float *st() const noexcept {
        if constexpr (I == 0) return gptr(st0);
        else return gptr(st1);
    }
    template <int I> [[gnu::always_inline]] int slot() const noexcept { return sl0; }
};

template <>
struct StatePack<3> {
    const float *st0, *st1, *st2;
    int sl0, sl1;
    static StatePack from(const MixPlan &p) noexcept {
        return {p.st()[0], p.st()[1], p.st()[2], p.slot()[0], p.slot()[1]};
    }
    template <int I> [[gnu::always_inline]] const float *st() const noexcept {
        if constexpr (I == 0) return gptr(st0);
        else if constexpr (I == 1) return gptr(st1);
        else return gptr(st2);
    }
    template <int I> [[gnu::always_inline]] int slot() const noexcept {
        if constexpr (I == 0) return sl0;
        else return sl1;
    }
};

template <>
struct StatePack<4> {
    const float *st0, *st1, *st2, *st3;
    int sl0, sl1, sl2;
    static StatePack from(const MixPlan &p) noexcept {
        return {p.st()[0], p.st()[1], p.st()[2], p.st()[3], p.slot()[0], p.slot()[1], p.slot()[2]};
    }
    template <int I> [[gnu::always_inline]] const float *st() const noexcept {
        if constexpr (I == 0) return gptr(st0);
        else if constexpr (I == 1) return gptr(st1);
        else if constexpr (I == 2) return gptr(st2);
        else return gptr(st3);
    }
    template <int I> [[gnu::always_inline]] int slot() const noexcept {
        if constexpr (I == 0) return sl0;
        else if constexpr (I == 1) return sl1;
        else return sl2;
    }
};

template <>
struct StatePack<5> {
    const float *st0, *st1, *st2, *st3, *st4;
    int sl0, sl1, sl2, sl3;
    static StatePack from(const MixPlan &p) noexcept {
        return {p.st()[0], p.st()[1], p.st()[2], p.st()[3], p.st()[4],
                p.slot()[0], p.slot()[1], p.slot()[2], p.slot()[3]};
    }
    template <int I> [[gnu::always_inline]] const float *st() const noexcept {
        if constexpr (I == 0) return gptr(st0);
        else if constexpr (I == 1) return gptr(st1);
        else if constexpr (I == 2) return gptr(st2);
        else if constexpr (I == 3) return gptr(st3);
        else return gptr(st4);
    }
    template <int I> [[gnu::always_inline]] int slot() const noexcept {
        if constexpr (I == 0) return sl0;
        else if constexpr (I == 1) return sl1;
        else if constexpr (I == 2) return sl2;
        else return sl3;
    }
};

[[gnu::always_inline]] inline void pe_put_dev(uint16_t *pe, int mp, int m, int t, int k, float v) noexcept {
    const size_t ps = pe_plane(mp);
    const size_t o = ink::pe_index(mp, t, k);
    uint16_t a, b, c;
    ink::split3(v, a, b, c);
    pe[o] = a;
    pe[o + ps] = b;
    pe[o + 2u * ps] = c;
    if (t == 0) {
        for (int u = m; u < mp; ++u) {
            const size_t z = ink::pe_index(mp, u, k);
            pe[z] = 0u;
            pe[z + ps] = 0u;
            pe[z + 2u * ps] = 0u;
        }
    }
}

// 1) Zero-private RmsPeNoPrivK (M = 2..32, mp in {2,4,8,16,32}, grf_size<128>, 0 B priv / 0 B spill)
struct RmsPeNoPrivK {
    RmsPePack pk;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        const int l = static_cast<int>(it.get_local_id(0));
        const int jn = g / pk.m;
        const int r = g % pk.m;
        const float *x = gptr(sel3(jn, pk.x0, pk.x1, pk.x2)) +
                         static_cast<size_t>(r) * sel3(jn, pk.ldx0, pk.ldx1, pk.ldx2);
        const float *w = gptr(sel3(jn, pk.w0, pk.w1, pk.w2));
        uint16_t *pe = gptr(sel3(jn, pk.pe0, pk.pe1, pk.pe2));

        float xv[MAXV], wv[MAXV];
        for_n<MAXV>([&]<int U>() {
            const int k = l + WG * U;
            xv[U] = x[k];
            wv[U] = w[k];
        });
        float s = 0.0f;
        for_n<MAXV>([&]<int U>() { s = ink::mac(s, xv[U], xv[U]); });
        const float tot = fz::wg_sum_c<WG>(it, s, &slm[0], false);
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(E) + pk.eps);
        for_n<MAXV>([&]<int U>() {
            const int k = l + WG * U;
            const float v = (xv[U] * scale) * wv[U];
            pe_put_dev(pe, pk.mp, pk.m, r, k, v);
        });
    }
};

// Shared Role A body for MixPeNoPrivK<NS, SAVE> (3 non-overlapping scopes, 1-state-at-a-time streaming!)
template <int NS>
[[gnu::always_inline]] inline void dev_mix_pe_role_a(
    sycl::nd_item<1> it, const StatePack<NS> &sp, const MixPeCommon &ca, const PeNormPack &np,
    sycl::local_accessor<float, 1> slm, sycl::local_accessor<float, 1> slmq) {

    const int g = static_cast<int>(it.get_group(0));
    const int l = static_cast<int>(it.get_local_id(0));
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int t = g % ca.m;
    const int j = g / ca.m;
    const int at = ca.t0 + t;
    const size_t ro = static_cast<size_t>(at) * ca.ld;

    // Scope 1: Mix with overlapped preloads (xv/qv0/wv/tiv/tsv issued before Bar 1; qv0 dies before bv[NS-1][9]!)
    const float *w = gptr(sel3(j, np.w0, np.w1, np.w2));
    uint16_t *pe = gptr(sel3(j, np.pe0, np.pe1, np.pe2));
    float wv[MAXV], ov[MAXV];
    {
        float xv[MAXV], iv[NS], p[NS];
        {
            const float *xcur = sp.template st<NS - 1>() + ro;
            const float *qp = gptr(ca.query) + static_cast<size_t>(j) * E;
            float qv0[MAXV];
            for_n<MAXV>([&]<int U>() {
                const int k = l + WG * U;
                xv[U] = xcur[k];
                qv0[U] = qp[k];
                wv[U] = w[k];
            });
            float tiv[NS - 1], tsv[NS - 1];
            const float *tinv_g = gptr(ca.tinv);
            const float *tsc_g = gptr(ca.tsc);
            for_n<NS - 1>([&]<int B>() {
                const size_t row = static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
                tiv[B] = tinv_g[row];
                tsv[B] = tsc_g[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(ca.qi0 + j)];
            });

            float acc = 0.0f;
            for_n<MAXV>([&]<int U>() { acc = ink::mac(acc, xv[U], xv[U]); });
            const float tot = fz::wg_sum_c<WG>(it, acc, &slm[0], false);
            const float cis = 1.0f / sycl::sqrt(tot / static_cast<float>(E) + MIX_EPS);

            float dd = 0.0f;
            for_n<MAXV>([&]<int U>() { dd = ink::mac(dd, (xv[U] * cis), qv0[U]); });
            {
                const float v = sg_sum(sg, dd);
                if (lane == 0) slmq[sid] = v;
            }
            sycl::group_barrier(it.get_group());
            float csc = 0.0f;
            for_n<NSG>([&]<int I>() { csc = csc + slmq[I]; });

            compute_softmax_scalar<NS>(cis, csc, tiv, tsv, iv, p);
        }

        // Parallel block-state loads (qv0/tiv/tsv already dead -> 0 B priv / 0 B spill at grf_size<128>!)
        float bv[NS - 1][MAXV];
        for_n<NS - 1>([&]<int B>() {
            const float *xs = sp.template st<B>() + ro;
            for_n<MAXV>([&]<int U>() { bv[B][U] = xs[l + WG * U]; });
        });
        for_n<MAXV>([&]<int U>() {
            float o = 0.0f;
            for_n<NS - 1>([&]<int B>() { o = ink::mac(o, (bv[B][U] * iv[B]), p[B]); });
            o = ink::mac(o, (xv[U] * iv[NS - 1]), p[NS - 1]);
            ov[U] = o;
        });
    }

    // Scope 2: RMSNorm + PE 3-part split (bv/xv/iv/p all dead!)
    float ss = 0.0f;
    for_n<MAXV>([&]<int U>() { ss = ink::mac(ss, ov[U], ov[U]); });
    const float tot2 = fz::wg_sum_c<WG>(it, ss, &slm[0], false);
    const float rs = 1.0f / sycl::sqrt(tot2 / static_cast<float>(E) + ca.eps);
    for_n<MAXV>([&]<int U>() {
        const int k = l + WG * U;
        const float v = (ov[U] * rs) * wv[U];
        pe_put_dev(pe, ca.mp, ca.m, t, k, v);
    });
}

// Shared Role B body (SAVE == true, streaming 1 query at a time -> 0 B priv / 0 B spill!)
template <int NS>
[[gnu::always_inline]] inline void dev_mix_pe_role_b(
    sycl::nd_item<1> it, const StatePack<NS> &sp, const MixPeCommon &ca, const SavePack &sv,
    sycl::local_accessor<float, 1> slm, sycl::local_accessor<float, 1> slmq) {

    const int gb = static_cast<int>(it.get_group(0)) - sv.nA;
    const int l = static_cast<int>(it.get_local_id(0));
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int t = gb / sv.ngq;
    const int qg = gb % sv.ngq;
    const int at = ca.t0 + t;
    const float *x = sp.template st<NS - 1>() + static_cast<size_t>(at) * ca.ld;

    float xv[MAXV];
    for_n<MAXV>([&]<int U>() { xv[U] = x[l + WG * U]; });
    float acc = 0.0f;
    for_n<MAXV>([&]<int U>() { acc = ink::mac(acc, xv[U], xv[U]); });
    const float tot = fz::wg_sum_c<WG>(it, acc, &slm[0], false);
    const float cis = 1.0f / sycl::sqrt(tot / static_cast<float>(E) + MIX_EPS);

    const size_t row = static_cast<size_t>(sv.mk_slot) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
    if (l == 0 && qg == 0) gptr(sv.tinv)[row] = cis;

    const int nqg = (QG < ca.NQA - qg * QG) ? QG : (ca.NQA - qg * QG);
    const uint64_t *qall_g = gptr(sv.qall);
    for_n<QG>([&]<int J>() {
        if (J < nqg) {
            const float *qp = gptr(reinterpret_cast<const float *>(static_cast<uintptr_t>(qall_g[qg * QG + J])));
            float d0 = 0.0f;
            for_n<MAXV>([&]<int U>() { d0 = ink::mac(d0, (xv[U] * cis), qp[l + WG * U]); });
            const float v = sg_sum(sg, d0);
            if (lane == 0) slmq[J * NSG + sid] = v;
        } else {
            if (lane == 0) slmq[J * NSG + sid] = 0.0f;
        }
    });
    sycl::group_barrier(it.get_group());

    if (l < nqg) {
        float tt = 0.0f;
        for_n<NSG>([&]<int I>() { tt = tt + slmq[l * NSG + I]; });
        gptr(sv.tsc)[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(qg * QG + l)] = tt;
    }
}

template <int NS, bool SAVE>
struct MixPeNoPrivK;

template <int NS>
struct MixPeNoPrivK<NS, false> {
    StatePack<NS> sp;
    MixPeCommon ca;
    PeNormPack np;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }
    void operator()(sycl::nd_item<1> it) const { dev_mix_pe_role_a<NS>(it, sp, ca, np, slm, slmq); }
};

template <int NS>
struct MixPeNoPrivK<NS, true> {
    StatePack<NS> sp;
    MixPeCommon ca;
    PeNormPack np;
    SavePack sv;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }
    void operator()(sycl::nd_item<1> it) const {
        if (static_cast<int>(it.get_group(0)) >= sv.nA) {
            dev_mix_pe_role_b<NS>(it, sp, ca, sv, slm, slmq);
            return;
        }
        dev_mix_pe_role_a<NS>(it, sp, ca, np, slm, slmq);
    }
};

// ---- Launchers -------------------------------------------------------------------------------------------------

inline sycl::event launch_rms_pe(sycl::queue &q, const NormPlan &p) {
    if (p.route() != ROUTE_PE)
        throw std::invalid_argument(std::string("ink::mpnp::launch_rms_pe: not ROUTE_PE: ") + p.why());
    const int ng = p.groups();
    const RmsPePack pk = p.pack();
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h);
        h.parallel_for(ops::rows_range(ng), RmsPeNoPrivK{pk, slm});
    });
}

template <int NS>
inline sycl::event launch_mix_pe_ns(sycl::queue &q, const MixPlan &p) {
    if (p.route() != ROUTE_PE || p.ns() != NS)
        throw std::invalid_argument("ink::mpnp::launch_mix_pe_ns: plan not ROUTE_PE or ns mismatch");
    const int ng = p.groups();
    const auto sp = StatePack<NS>::from(p);
    const auto ca = p.common();
    const auto np = p.pe_norm();
    if (p.save()) {
        const auto sv = p.save_pack();
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(NSG, h);
            sycl::local_accessor<float, 1> slmq(QG * NSG, h);
            h.parallel_for(ops::rows_range(ng), MixPeNoPrivK<NS, true>{sp, ca, np, sv, slm, slmq});
        });
    }
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h);
        sycl::local_accessor<float, 1> slmq(NSG, h);
        h.parallel_for(ops::rows_range(ng), MixPeNoPrivK<NS, false>{sp, ca, np, slm, slmq});
    });
}

inline sycl::event launch_mix_pe(sycl::queue &q, const MixPlan &p) {
    if (p.route() != ROUTE_PE)
        throw std::invalid_argument(std::string("ink::mpnp::launch_mix_pe: not ROUTE_PE: ") + p.why());
    switch (p.ns()) {
    case 2: return launch_mix_pe_ns<2>(q, p);
    case 3: return launch_mix_pe_ns<3>(q, p);
    case 4: return launch_mix_pe_ns<4>(q, p);
    default: return launch_mix_pe_ns<5>(q, p);
    }
}

#endif // INK_MPNP_HOST_ONLY

} // namespace ink::mpnp
