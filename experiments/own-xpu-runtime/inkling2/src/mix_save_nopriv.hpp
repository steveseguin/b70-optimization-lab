#pragma once
// mix_save_nopriv.hpp: Mega-Win #58C — Zero-Private-Stack Save-Bearing Mix Kernels (namespace ink::mixsnp).
//
// Motivation:
//   Even after Mega-Win #56C (MixLiveNoPrivK), every save-bearing mix call (mk_slot >= 0) falls back to legacy
//   fz::mix_fused_v<9> (src/fused.hpp:1648-1955), which declares 10,496 B private stack per lane (grf=128, bar=1):
//     - Standalone mix_save at app 0 (engine.hpp:4324),
//     - 3 save-bearing mix_norm calls at apps 6, 12, 42 (M=1; or when attn_in_pe is off),
//     - 4 save-bearing mix_out calls at apps 18, 24, 30, 36.
//
// Design (0 B private / 0 B spill acceptance criterion, enforced by Stage 1 resource gate; grf_size<128>, sub_group_size<16>, bar=1, 0-ULP):
//   - Three specialized kernel families with ZERO C-arrays in kernel functor args and ZERO [&] this captures
//     (compile-time-indexed locals via for_n<N>; 0 B private / 0 B spill acceptance criterion enforced by Stage 1 gate):
//       1. MixSaveOnlyNoPrivK<HAS_WARM>: standalone Role B save (app 0 mix_save; nA=0, nB=ntok*ceil(NQA/8)).
//       2. MixOutSaveNoPrivK<NS, HAS_WARM>  (NS in 2..5, HAS_WARM in {false,true}): Role A float4 mix_out + Role B save.
//       3. MixNormSaveNoPrivK<NS, HAS_WARM> (NS in 2..5, HAS_WARM in {false,true}): Role A lane-owned mix_norm + Role B save.
//   - Standalone [[gnu::always_inline]] wg_sum_1bar helper + compile-time for_n<N> unrolling.
//   - Immutable fail-closed SavePlan::make validating bounds, alignment, 64-bit overflow/wrap, full tinv/tsc non-overlap,
//     incumbent fast-path slot[0..3] disjointness, and optional counted host-mirrored qall query pointers/extents.
//   - Strict 0-ULP bit-exact match vs fz::mix_fused_v<9> across tinv, tsc, out, y, yl, yp, and warm sink (relaxed
//     device-scope atomic store on GPU) in BOTH FMA and -DINK_NO_FMA (-ffp-contract=off).
//   - Generic multi-variant dispatchers are lazy-templated (template <class = void>) so ink_run instantiates ONLY live shapes.
//
// Host-only mode: define INK_MIXSNP_HOST_ONLY before including (and #undef after). Zero macros are left defined.

#if defined(INK_MIXSNP_HOST_ONLY) && !defined(INK_MIXNP_HOST_ONLY)
#define INK_MIXNP_HOST_ONLY 1
#define INK_MIXSNP_SET_MIXNP_HOST 1
#endif

#include "mix_live_nopriv.hpp"

#ifdef INK_MIXSNP_SET_MIXNP_HOST
#undef INK_MIXNP_HOST_ONLY
#undef INK_MIXSNP_SET_MIXNP_HOST
#endif

#ifndef INK_MIXSNP_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace ink::mixsnp {

inline constexpr int E = mlo::E;               // 2304
inline constexpr int WG = mlo::WG;             // 256
inline constexpr int LN = mlo::LN;             // 16
inline constexpr int NSG = mlo::NSG;           // 16
inline constexpr int MAXV = mlo::MAXV;         // 9
inline constexpr int N4 = mlo::N4;             // 576
inline constexpr int NC4 = mlo::NC4;           // 3
inline constexpr int QG = 8;                   // queries per Role B work-group (matches fz::mix_fused_v)
inline constexpr int NS_MIN = mlo::NS_MIN;     // 2
inline constexpr int NS_MAX = mlo::NS_MAX;     // 5
inline constexpr int NQ_MAX = mlo::NQ_MAX;     // 3
inline constexpr int WARM_MAX = mlo::WARM_MAX; // 10
inline constexpr int NTOK_MAX = mlo::NTOK_MAX; // 8 (32 under INK_WIDE_MULTI)

static_assert(E == MAXV * WG && N4 * 4 == E && WG == NSG * LN && QG == 8, "mixsnp: geometry mismatch");

enum class SaveKind : int {
    SAVE_ONLY = 0, // nq == 0, ns == 1, mk_slot >= 0
    OUT_SAVE = 1,  // nq in 1..3, ns in 2..5, mk_slot >= 0, !norm
    NORM_SAVE = 2  // nq in 1..3, ns in 2..5, mk_slot >= 0, norm
};

enum class SaveRouteKind : int {
    LIVE = 0,
    FALLBACK = 1,
    MALFORMED = 2
};

struct SaveRoute {
    bool live = false;
    int ns = 0;
    SaveKind kind = SaveKind::SAVE_ONLY;
    bool has_warm = false;
    const char *why = nullptr;
    SaveRouteKind route = SaveRouteKind::FALLBACK;
};

// ---- Host-Only Specification & Immutable Fail-Closed Plan ------------------------------------------------------

struct SaveSpec {
    int ns = 0;
    int nq = 0;
    int qi0 = 0;
    int t0 = 0;
    int ntok = 0;
    int n = 0;
    int T = 0;
    int NQA = 0;
    int slot_cap = 0;
    int mk_slot = -1;
    size_t ld = 0;
    bool norm = false;
    float eps = 1e-6f;

    const float *st[mlo::MIXN] = {};
    int slot[mlo::MIXN] = {};
    const float *query = nullptr;
    float *tinv = nullptr;
    float *tsc = nullptr;
    const uint64_t *qall = nullptr; // device (or host in host-only tests) array of NQA query row pointers
    float *out = nullptr;

    float *y[NQ_MAX] = {};
    const float *w[NQ_MAX] = {};
    float *yl[NQ_MAX] = {};
    uint16_t *yp[NQ_MAX] = {};

    int nW = 0;
    uint32_t *sink = nullptr;
    int wk = 0;
    const uint8_t *wp[WARM_MAX] = {};
    size_t wn[WARM_MAX] = {};

    // Optional host-readable mirror of qall[0..qall_host_count-1] and per-query float extents (must have count >= NQA).
    const uint64_t *qall_host = nullptr;
    size_t qall_host_count = 0;
    const size_t *qall_ext = nullptr;
};

template <class MixFT, class NormOutT, class WarmT>
inline SaveSpec make_spec(const MixFT &a, int slot_cap, size_t ld, float *out, const NormOutT *nop, float eps, int n,
                          int ntok, const WarmT &wm, const uint64_t *qall_host = nullptr, size_t qall_host_count = 0,
                          const size_t *qall_ext = nullptr) noexcept {
    static_assert(sizeof(a.st) / sizeof(a.st[0]) == mlo::MIXN && sizeof(a.slot) / sizeof(a.slot[0]) == mlo::MIXN,
                  "mixsnp: MixF holds 12 states");
    static_assert(sizeof(nop->y) / sizeof(nop->y[0]) == NQ_MAX, "mixsnp: NormOut holds 3 queries");
    static_assert(sizeof(wm.s.p) / sizeof(wm.s.p[0]) == WARM_MAX && sizeof(wm.s.n) / sizeof(wm.s.n[0]) == WARM_MAX,
                  "mixsnp: WarmSet holds 10 ranges");
    SaveSpec s{};
    s.ns = a.ns;
    s.nq = a.nq;
    s.qi0 = a.qi0;
    s.t0 = a.t0;
    s.ntok = ntok;
    s.n = n;
    s.T = a.T;
    s.NQA = a.NQA;
    s.slot_cap = slot_cap;
    s.mk_slot = a.mk_slot;
    s.ld = ld;
    s.norm = (nop != nullptr);
    s.eps = eps;
    for (int i = 0; i < mlo::MIXN; ++i) {
        s.st[i] = a.st[i];
        s.slot[i] = a.slot[i];
    }
    s.query = a.query;
    s.tinv = a.tinv;
    s.tsc = a.tsc;
    s.qall = a.qall;
    s.out = out;
    if (nop) {
        for (int j = 0; j < NQ_MAX; ++j) {
            s.y[j] = nop->y[j];
            s.w[j] = nop->w[j];
            s.yl[j] = nop->yl[j];
            s.yp[j] = nop->yp[j];
        }
    }
    s.nW = wm.nwg;
    s.sink = wm.sink;
    s.wk = wm.s.k;
    for (int r = 0; r < WARM_MAX; ++r) {
        s.wp[r] = wm.s.p[r];
        s.wn[r] = wm.s.n[r];
    }
    s.qall_host = qall_host;
    s.qall_host_count = qall_host_count;
    s.qall_ext = qall_ext;
    return s;
}

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline mlo::LiveDesc to_live_desc(const SaveSpec &s) noexcept {
    mlo::LiveDesc d{};
    d.arm = mlo::MIX_NS_RMS;
    d.ns = s.ns;
    d.nq = s.nq;
    d.ntok = s.ntok;
    d.n = s.n;
    d.t0 = s.t0;
    d.mk_slot = s.mk_slot;
    d.T = s.T;
    d.NQA = s.NQA;
    d.qi0 = s.qi0;
    d.slot_cap = s.slot_cap;
    d.ld = s.ld;
    d.norm = s.norm;
    for (int i = 0; i < mlo::MIXN; ++i) {
        d.st[i] = mlo::uptr(s.st[i]);
        d.slot[i] = s.slot[i];
    }
    d.query = mlo::uptr(s.query);
    d.tinv = mlo::uptr(s.tinv);
    d.tsc = mlo::uptr(s.tsc);
    d.qall = mlo::uptr(s.qall);
    d.out = mlo::uptr(s.out);
    if (s.norm) {
        for (int j = 0; j < NQ_MAX; ++j) {
            d.y[j] = mlo::uptr(s.y[j]);
            d.w[j] = mlo::uptr(s.w[j]);
            d.yl[j] = mlo::uptr(s.yl[j]);
            d.yp[j] = mlo::uptr(s.yp[j]);
        }
    }
    d.nW = s.nW;
    d.sink = mlo::uptr(s.sink);
    d.wk = s.wk;
    for (int r = 0; r < WARM_MAX; ++r) {
        d.wp[r] = mlo::uptr(s.wp[r]);
        d.wn[r] = s.wn[r];
    }
    return d;
}

} // namespace detail

// Checks malformed conditions (including optional qall_host/qall_ext overlap checks). Returns nullptr if well-formed.
inline const char *save_malformed(const SaveSpec &s) noexcept {
    const mlo::LiveDesc d = detail::to_live_desc(s);
    if (const char *m = mlo::live_malformed(d)) return m;
    if (std::isnan(s.eps) || (s.norm && (!std::isfinite(s.eps) || s.eps < 0.0f))) {
        return "eps is NaN or invalid for norm";
    }
    // Check full table address extents do not overflow size_t or wrap 64-bit address space.
    size_t st_rows = 0u, tinv_b = 0u, tsc_el = 0u, tsc_b = 0u;
    if (!detail::mul_ok(static_cast<size_t>(s.slot_cap), static_cast<size_t>(s.T), st_rows) ||
        !detail::mul_ok(st_rows, sizeof(float), tinv_b) ||
        !detail::mul_ok(st_rows, static_cast<size_t>(s.NQA), tsc_el) ||
        !detail::mul_ok(tsc_el, sizeof(float), tsc_b)) {
        return "table byte size overflow";
    }
    mlo::Span sp_tinv{}, sp_tsc{};
    if (!mlo::span_of(mlo::uptr(s.tinv), tinv_b, sp_tinv) || !mlo::span_of(mlo::uptr(s.tsc), tsc_b, sp_tsc)) {
        return "table extent wraps address space";
    }
    if (mlo::spans_overlap(sp_tinv, sp_tsc)) {
        return "tinv and tsc table extents overlap";
    }
    // Incumbent fz::mix_fused_v<9> fast path reads slot[0..NS_MAX-2] unconditionally when nq > 0; reject mk_slot
    // colliding with any of those 4 slots so neither mixsnp nor incumbent fallback can race between Role A & Role B.
    if (s.mk_slot >= 0 && s.nq > 0) {
        for (int b = 0; b < NS_MAX - 1; ++b) {
            if (s.slot[b] == s.mk_slot) {
                return "save slot collides with incumbent fast-path slot[0..3]";
            }
        }
    }
    // Optional strict verification of every query row referenced by qall (when counted host mirror is provided).
    if (s.qall_host == nullptr && s.qall_ext != nullptr) {
        return "qall_ext provided without qall_host";
    }
    if (s.mk_slot >= 0 && s.qall_host != nullptr) {
        if (s.qall_host_count < static_cast<size_t>(s.NQA)) {
            return "qall_host_count smaller than NQA";
        }
        mlo::LiveSpans ls{};
        if (!mlo::live_spans(d, ls)) return "address range wraps around";
        const size_t q_bytes = static_cast<size_t>(s.n) * sizeof(float);
        for (int q = 0; q < s.NQA; ++q) {
            const uint64_t raw = s.qall_host[q];
            if (raw == 0u || (raw % alignof(float)) != 0u) return "qall entry null or misaligned";
            if (s.qall_ext != nullptr && s.qall_ext[q] < static_cast<size_t>(s.n)) {
                return "qall entry extent smaller than n";
            }
            mlo::Span qsp{};
            if (!mlo::span_of(static_cast<uintptr_t>(raw), q_bytes, qsp)) {
                return "qall query row wraps address space";
            }
            for (int a = 0; a < ls.nwo; ++a) {
                if (mlo::spans_overlap(qsp, ls.wo[a])) return "qall query row overlaps output buffer";
            }
            for (int a = 0; a < ls.nwx; ++a) {
                if (mlo::spans_overlap(qsp, ls.wx[a])) return "qall query row overlaps saved table or warm sink";
            }
        }
    }
    return nullptr;
}

// Checks whether a well-formed SaveSpec is in the mixsnp accelerated domain. Returns nullptr if admitted.
inline const char *save_domain(const SaveSpec &s, SaveKind *kind_out = nullptr) noexcept {
    if (s.mk_slot < 0) return "not a save-bearing call (mk_slot < 0)";
    if (s.n != E) return "row length is not 2304";
    if (s.ntok < 1 || s.ntok > NTOK_MAX) return "ntok outside supported range";
    if (s.ld < static_cast<size_t>(E) || (s.ld % 4u) != 0u) return "row stride (ld < 2304 or ld % 4)";

    const int64_t nA64 = static_cast<int64_t>(s.nq) * static_cast<int64_t>(s.ntok);
    const int64_t ngq64 = (static_cast<int64_t>(s.NQA) + QG - 1) / QG;
    const int64_t nB64 = static_cast<int64_t>(s.ntok) * ngq64;
    const int64_t grp64 = nA64 + nB64 + static_cast<int64_t>(s.nW);
    size_t wi = 0u;
    if (grp64 <= 0 || grp64 > static_cast<int64_t>(std::numeric_limits<int>::max()) ||
        !detail::mul_ok(static_cast<size_t>(grp64), static_cast<size_t>(WG), wi)) {
        return "grid work-group/work-item count overflow";
    }

    if (s.nq == 0) {
        if (s.ns != 1) return "save-only requires ns == 1";
        if (s.norm) return "save-only requires norm == false";
        if (s.out != nullptr) return "save-only requires out == nullptr";
        if (kind_out) *kind_out = SaveKind::SAVE_ONLY;
        return nullptr;
    }

    if (s.ns < NS_MIN || s.ns > NS_MAX) return "live states outside 2..5";
    for (int i = 0; i < s.ns; ++i) {
        if ((mlo::uptr(s.st[i]) % 16u) != 0u) return "state row not 16-byte aligned";
    }
    if (!s.norm) {
        if (!s.out) return "mix_out save without output buffer";
        if ((mlo::uptr(s.out) % 16u) != 0u) return "mix_out save output not 16-byte aligned";
        if (kind_out) *kind_out = SaveKind::OUT_SAVE;
        return nullptr;
    }
    if (!s.out) {
        for (int j = 0; j < s.nq; ++j) {
            if (!s.y[j] && !s.yl[j] && !s.yp[j]) return "norm save without destination for a query";
        }
    }
    if (kind_out) *kind_out = SaveKind::NORM_SAVE;
    return nullptr;
}

inline SaveRoute save_decide(const SaveSpec &s) noexcept {
    SaveRoute r{};
    r.ns = s.ns;
    r.has_warm = (s.nW > 0);
    if (const char *m = save_malformed(s)) {
        r.route = SaveRouteKind::MALFORMED;
        r.why = m;
        return r;
    }
    SaveKind k = SaveKind::SAVE_ONLY;
    if (const char *w = save_domain(s, &k)) {
        r.route = SaveRouteKind::FALLBACK;
        r.why = w;
        return r;
    }
    r.route = SaveRouteKind::LIVE;
    r.live = true;
    r.kind = k;
    return r;
}

class SavePlan {
  public:
    SavePlan() = delete;
    SavePlan(const SavePlan &) = default;
    SavePlan(SavePlan &&) = default;
    SavePlan &operator=(const SavePlan &) = delete;
    SavePlan &operator=(SavePlan &&) = delete;

    static bool validate(const SaveSpec &s, const char **why = nullptr) noexcept {
        const SaveRoute r = save_decide(s);
        if (!r.live) {
            if (why) *why = r.why;
            return false;
        }
        return true;
    }

    static SavePlan make(const SaveSpec &s) {
        const SaveRoute r = save_decide(s);
        if (!r.live) {
            throw std::invalid_argument(std::string("ink::mixsnp::SavePlan::make: ") +
                                        (r.why ? r.why : "invalid spec"));
        }
        const int ngq = (s.NQA + QG - 1) / QG;
        const int nA = s.nq * s.ntok;
        const int nB = s.ntok * ngq;
        const int nW = s.nW;
        return SavePlan(s, r.kind, ngq, nA, nB, nW);
    }

    const SaveSpec &spec() const noexcept { return s_; }
    SaveKind kind() const noexcept { return kind_; }
    int ns() const noexcept { return s_.ns; }
    int ngq() const noexcept { return ngq_; }
    int nA() const noexcept { return nA_; }
    int nB() const noexcept { return nB_; }
    int nW() const noexcept { return nW_; }
    int groups() const noexcept { return nA_ + nB_ + nW_; }
    bool has_warm() const noexcept { return nW_ > 0; }

  private:
    SavePlan(const SaveSpec &s, SaveKind k, int ngq, int nA, int nB, int nW) noexcept
        : s_(s), kind_(k), ngq_(ngq), nA_(nA), nB_(nB), nW_(nW) {}
    SaveSpec s_;
    SaveKind kind_;
    int ngq_;
    int nA_;
    int nB_;
    int nW_;
};

static_assert(!std::is_default_constructible_v<SavePlan> && !std::is_copy_assignable_v<SavePlan>,
              "SavePlan must be immutable");

// ---- Array-Free Scalar Kernel Argument Packs (0 B private stack!) ----------------------------------------------

template <int NS>
using StatePack = mixnp::StatePack<NS>;

template <int NS>
inline StatePack<NS> make_state_pack(const SaveSpec &s) noexcept {
    mlo::Call c{};
    for (int i = 0; i < NS; ++i) c.st[i] = s.st[i];
    for (int i = 0; i < NS - 1; ++i) c.slot[i] = s.slot[i];
    return StatePack<NS>::from(c);
}

inline mixnp::NormPack make_norm_pack(const SaveSpec &s) noexcept {
    return {s.eps, s.y[0], s.y[1], s.y[2], s.w[0], s.w[1], s.w[2], s.yl[0], s.yl[1], s.yl[2], s.yp[0], s.yp[1], s.yp[2]};
}

// Standalone Role B save-only args (zero arrays, zero unused Role A / Norm fields!).
struct SaveOnlyArgs {
    const float *x_base = nullptr;
    float *tinv = nullptr;
    float *tsc = nullptr;
    const uint64_t *qall = nullptr;
    size_t ld = 0;
    int T = 0, NQA = 0, t0 = 0, ntok = 0, n = 0, mk_slot = 0, ngq = 0;

    static SaveOnlyArgs from(const SavePlan &p) noexcept {
        const SaveSpec &s = p.spec();
        return {s.st[s.ns - 1], s.tinv, s.tsc, s.qall, s.ld, s.T, s.NQA, s.t0, s.ntok, s.n, s.mk_slot, p.ngq()};
    }
};

// Shared Role A + Role B scalar args for MixOutSaveNoPrivK and MixNormSaveNoPrivK (zero arrays!).
struct SaveCommonArgs {
    const float *query = nullptr;
    float *tinv = nullptr;
    float *tsc = nullptr;
    const uint64_t *qall = nullptr;
    float *out = nullptr;
    size_t ld = 0;
    int T = 0, NQA = 0, qi0 = 0, t0 = 0, ntok = 0, n = 0, mk_slot = 0, nA = 0, ngq = 0;

    static SaveCommonArgs from(const SavePlan &p) noexcept {
        const SaveSpec &s = p.spec();
        return {s.query, s.tinv, s.tsc, s.qall, s.out, s.ld, s.T, s.NQA, s.qi0, s.t0, s.ntok, s.n, s.mk_slot, p.nA(), p.ngq()};
    }
};

// Warm-only scalar args (ONLY captured when HAS_WARM == true; zero arrays -> 0 B private stack!).
struct SaveWarmPack {
    int nAB = 0, nW = 0, k = 0;
    uint32_t *sink = nullptr;
    const uint8_t *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr, *p4 = nullptr;
    const uint8_t *p5 = nullptr, *p6 = nullptr, *p7 = nullptr, *p8 = nullptr, *p9 = nullptr;
    size_t n0 = 0, n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, n6 = 0, n7 = 0, n8 = 0, n9 = 0;

    static SaveWarmPack from(const SavePlan &p) noexcept {
        const SaveSpec &s = p.spec();
        return {p.nA() + p.nB(), p.nW(), s.wk,   s.sink, s.wp[0], s.wp[1], s.wp[2], s.wp[3],
                s.wp[4],         s.wp[5], s.wp[6], s.wp[7], s.wp[8], s.wp[9], s.wn[0], s.wn[1],
                s.wn[2],         s.wn[3], s.wn[4], s.wn[5], s.wn[6], s.wn[7], s.wn[8], s.wn[9]};
    }
};

// Array-free warm scan using constant-index switch (exact semantic match to fz::warm_part, 0 B private stack!).
[[gnu::always_inline]] inline void warm_part_nopriv(const SaveWarmPack &wp, size_t gid, size_t N) {
    uint32_t acc = 0u;
    for (int r = 0; r < wp.k; ++r) {
        const uint8_t *ptr = nullptr;
        size_t bytes = 0u;
        switch (r) {
        case 0: ptr = wp.p0; bytes = wp.n0; break;
        case 1: ptr = wp.p1; bytes = wp.n1; break;
        case 2: ptr = wp.p2; bytes = wp.n2; break;
        case 3: ptr = wp.p3; bytes = wp.n3; break;
        case 4: ptr = wp.p4; bytes = wp.n4; break;
        case 5: ptr = wp.p5; bytes = wp.n5; break;
        case 6: ptr = wp.p6; bytes = wp.n6; break;
        case 7: ptr = wp.p7; bytes = wp.n7; break;
        case 8: ptr = wp.p8; bytes = wp.n8; break;
        default: ptr = wp.p9; bytes = wp.n9; break;
        }
        const uint32_t *w = reinterpret_cast<const uint32_t *>(ptr);
        const size_t np = bytes / 32u;
        size_t i = gid;
        for (; i + 3u * N < np; i += 4u * N) {
            const uint32_t a0 = w[i * 8u];
            const uint32_t a1 = w[(i + N) * 8u];
            const uint32_t a2 = w[(i + 2u * N) * 8u];
            const uint32_t a3 = w[(i + 3u * N) * 8u];
            acc ^= a0 ^ a1 ^ a2 ^ a3;
        }
        for (; i < np; i += N) acc ^= w[i * 8u];
    }
    if (acc == 0x9e3779b9u) {
#if defined(__SYCL_DEVICE_ONLY__)
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(wp.sink[0])
            .store(acc);
#else
        wp.sink[0] = acc;
#endif
    }
}

// ---- Pure-Host 0-ULP Reference & Emulation (Tier-0 ASan+UBSan, with 4 mutation hooks) --------------------------

namespace host {

inline float host_mac(float acc, float a, float b) noexcept { return mixnp::host::host_mac(acc, a, b); }

inline float sg_sum_16(const std::array<float, LN> &vals) noexcept {
    std::array<float, LN> a = vals;
    for (int off : {8, 4, 2, 1}) {
        std::array<float, LN> b{};
        for (int ln = 0; ln < LN; ++ln) {
            b[static_cast<size_t>(ln)] = a[static_cast<size_t>(ln)] + a[static_cast<size_t>(ln ^ off)];
        }
        a = b;
    }
    return a[0];
}

inline float wg_sum_256(const std::array<float, WG> &lane_vals) noexcept {
    return mixnp::host::wg_sum_256(lane_vals);
}

// Exact host mirror of fz::mix_fused_v<9> Role B + Role A + Role W (incumbent 0-ULP reference).
inline void eval_incumbent_ref(const SavePlan &p) {
    const SaveSpec &s = p.spec();
    const int nA = p.nA();
    const int nB = p.nB();
    const int nW = p.nW();
    const int ngq = p.ngq();
    const int cs = s.ns - 1;

    // Role W (warm)
    if (nW > 0) {
        const SaveWarmPack wp = SaveWarmPack::from(p);
        const size_t N = static_cast<size_t>(nW) * static_cast<size_t>(WG);
        for (int g = nA + nB; g < nA + nB + nW; ++g) {
            for (int l = 0; l < WG; ++l) {
                warm_part_nopriv(wp, static_cast<size_t>(g - nA - nB) * static_cast<size_t>(WG) + static_cast<size_t>(l), N);
            }
        }
    }

    // Role B (save into tinv / tsc)
    for (int gb = 0; gb < nB; ++gb) {
        const int t = gb / ngq;
        const int qg = gb % ngq;
        const int at = s.t0 + t;
        const float *x = s.st[cs] + static_cast<size_t>(at) * s.ld;
        std::array<std::array<float, MAXV>, WG> xv{};
        std::array<float, WG> accs{};
        for (int l = 0; l < WG; ++l) {
            float acc = 0.0f;
            for (int u = 0; u < MAXV; ++u) {
                const float v = x[l + WG * u];
                xv[static_cast<size_t>(l)][static_cast<size_t>(u)] = v;
                acc = host_mac(acc, v, v);
            }
            accs[static_cast<size_t>(l)] = acc;
        }
        const float tot = wg_sum_256(accs);
        const float cis = 1.0f / std::sqrt(tot / static_cast<float>(s.n) + 1e-6f);
        const size_t row = static_cast<size_t>(s.mk_slot) * static_cast<size_t>(s.T) + static_cast<size_t>(at);
        if (qg == 0) s.tinv[row] = cis;
        const int nqg = (s.NQA - qg * QG < QG) ? (s.NQA - qg * QG) : QG;
        std::array<float, QG * NSG> slmq{};
        for (int j = 0; j < QG; ++j) {
            const int qidx = (qg * QG + j < s.NQA) ? (qg * QG + j) : (s.NQA - 1);
            const float *qp = reinterpret_cast<const float *>(static_cast<uintptr_t>(s.qall[qidx]));
            for (int sid = 0; sid < NSG; ++sid) {
                std::array<float, LN> dd_sg{};
                for (int ln = 0; ln < LN; ++ln) {
                    const int l = sid * LN + ln;
                    float d0 = 0.0f;
                    for (int u = 0; u < MAXV; ++u) {
                        d0 = host_mac(d0, xv[static_cast<size_t>(l)][static_cast<size_t>(u)] * cis, qp[l + WG * u]);
                    }
                    dd_sg[static_cast<size_t>(ln)] = d0;
                }
                slmq[static_cast<size_t>(j * NSG + sid)] = (j < nqg) ? sg_sum_16(dd_sg) : 0.0f;
            }
        }
        for (int l = 0; l < nqg; ++l) {
            float tt = 0.0f;
            for (int i = 0; i < NSG; ++i) tt = tt + slmq[static_cast<size_t>(l * NSG + i)];
            s.tsc[row * static_cast<size_t>(s.NQA) + static_cast<size_t>(qg * QG + l)] = tt;
        }
    }

    // Role A (mix_out or mix_norm)
    for (int g = 0; g < nA; ++g) {
        const int t = g % s.ntok;
        const int j = g / s.ntok;
        const int at = s.t0 + t;
        const size_t ro = static_cast<size_t>(at) * s.ld;
        const float *x = s.st[cs] + ro;
        const float *qp0 = s.query + static_cast<size_t>(j) * static_cast<size_t>(s.n);
        const float *wptr = s.norm ? s.w[j] : nullptr;

        std::array<std::array<float, MAXV>, WG> xv{};
        std::array<float, WG> accs{};
        for (int l = 0; l < WG; ++l) {
            float acc = 0.0f;
            for (int u = 0; u < MAXV; ++u) {
                const float v = x[l + WG * u];
                xv[static_cast<size_t>(l)][static_cast<size_t>(u)] = v;
                acc = host_mac(acc, v, v);
            }
            accs[static_cast<size_t>(l)] = acc;
        }
        const float tot = wg_sum_256(accs);
        const float cis = 1.0f / std::sqrt(tot / static_cast<float>(s.n) + 1e-6f);
        std::array<float, WG> dds{};
        for (int l = 0; l < WG; ++l) {
            float dd = 0.0f;
            for (int u = 0; u < MAXV; ++u) {
                dd = host_mac(dd, xv[static_cast<size_t>(l)][static_cast<size_t>(u)] * cis, qp0[l + WG * u]);
            }
            dds[static_cast<size_t>(l)] = dd;
        }
        const float csc = wg_sum_256(dds);

        std::array<float, NS_MAX> iv{}, scr{}, pr{};
        for (int b = 0; b < cs; ++b) {
            const size_t row = static_cast<size_t>(s.slot[b]) * static_cast<size_t>(s.T) + static_cast<size_t>(at);
            iv[static_cast<size_t>(b)] = s.tinv[row];
            scr[static_cast<size_t>(b)] = s.tsc[row * static_cast<size_t>(s.NQA) + static_cast<size_t>(s.qi0 + j)];
        }
        iv[static_cast<size_t>(cs)] = cis;
        scr[static_cast<size_t>(cs)] = csc;
        const float scale = 1.0f / std::sqrt(static_cast<float>(s.n));
        float mx = -INFINITY;
        for (int b = 0; b < s.ns; ++b) mx = std::fmax(mx, scr[static_cast<size_t>(b)] * scale);
        float sum = 0.0f;
        for (int b = 0; b < s.ns; ++b) {
            pr[static_cast<size_t>(b)] = std::exp(scr[static_cast<size_t>(b)] * scale - mx);
            sum = sum + pr[static_cast<size_t>(b)];
        }
        const float isum = 1.0f / sum;
        for (int b = 0; b < s.ns; ++b) pr[static_cast<size_t>(b)] *= isum;

        std::array<float, E> ov_row{};
        for (int i = 0; i < s.n; ++i) {
            float o = 0.0f;
            for (int b = 0; b < s.ns; ++b) {
                o = host_mac(o, s.st[b][ro + static_cast<size_t>(i)] * iv[static_cast<size_t>(b)], pr[static_cast<size_t>(b)]);
            }
            ov_row[static_cast<size_t>(i)] = o;
            if (s.out) {
                s.out[(static_cast<size_t>(j) * static_cast<size_t>(s.ntok) + static_cast<size_t>(t)) *
                          static_cast<size_t>(s.n) +
                      static_cast<size_t>(i)] = o;
            }
        }
        if (!s.norm) continue;
        std::array<float, WG> sss{};
        for (int l = 0; l < WG; ++l) {
            float ss = 0.0f;
            for (int u = 0; u < MAXV; ++u) {
                const float v = ov_row[static_cast<size_t>(l + WG * u)];
                ss = host_mac(ss, v, v);
            }
            sss[static_cast<size_t>(l)] = ss;
        }
        const float tot2 = wg_sum_256(sss);
        const float rs = 1.0f / std::sqrt(tot2 / static_cast<float>(s.n) + s.eps);
        float *yr = s.y[j] ? s.y[j] + static_cast<size_t>(t) * static_cast<size_t>(s.n) : nullptr;
        float *ylr = s.yl[j] ? s.yl[j] + static_cast<size_t>(t) * xlane_floats(s.n) : nullptr;
        uint16_t *yp = s.yp[j];
        for (int i = 0; i < s.n; ++i) {
            const float o = ov_row[static_cast<size_t>(i)];
            const float v = wptr ? (o * rs) * wptr[i] : (o * rs);
            if (yr) yr[i] = v;
            if (ylr) ylr[xlane_at(i)] = v;
            if (yp) mixnp::host::split3_host(v, yp + i, static_cast<size_t>(s.n));
        }
    }
}

// Host emulation of MixSaveOnlyNoPrivK / MixOutSaveNoPrivK / MixNormSaveNoPrivK using the exact scalar packs & for_n.
// MUT (host test only; never instantiated on GPU):
//   1 = skip last query (nqg - 1) in Role B tsc store
//   2 = drop 1e-6f eps inside Role B cis
//   3 = reverse state accumulation order in Role A
//   4 = wrong sel3 query selection (picks query 0 for j == 1) in Role A NormSave
template <int MUT = 0>
inline void eval_nopriv_ref(const SavePlan &p) {
    const SaveSpec &s = p.spec();
    const int nA = p.nA();
    const int nB = p.nB();
    const int nW = p.nW();

    if (nW > 0) {
        const SaveWarmPack wp = SaveWarmPack::from(p);
        const size_t N = static_cast<size_t>(wp.nW) * static_cast<size_t>(WG);
        for (int g = wp.nAB; g < wp.nAB + wp.nW; ++g) {
            for (int l = 0; l < WG; ++l) {
                warm_part_nopriv(wp, static_cast<size_t>(g - wp.nAB) * static_cast<size_t>(WG) + static_cast<size_t>(l), N);
            }
        }
    }

    // Role B (SaveOnlyArgs / SaveCommonArgs)
    {
        const SaveOnlyArgs sa = SaveOnlyArgs::from(p);
        for (int gb = 0; gb < nB; ++gb) {
            const int t = gb / sa.ngq;
            const int qg = gb % sa.ngq;
            const int at = sa.t0 + t;
            const float *x = sa.x_base + static_cast<size_t>(at) * sa.ld;
            std::array<std::array<float, MAXV>, WG> xv{};
            std::array<float, WG> accs{};
            for (int l = 0; l < WG; ++l) {
                float acc = 0.0f;
                mixnp::for_n<MAXV>([&]<int U>() {
                    const float v = x[l + WG * U];
                    xv[static_cast<size_t>(l)][static_cast<size_t>(U)] = v;
                    acc = host_mac(acc, v, v);
                });
                accs[static_cast<size_t>(l)] = acc;
            }
            const float tot = wg_sum_256(accs);
            const float eps_b = (MUT == 2) ? 0.0f : 1e-6f;
            const float cis = 1.0f / std::sqrt(tot / static_cast<float>(sa.n) + eps_b);
            const size_t row = static_cast<size_t>(sa.mk_slot) * static_cast<size_t>(sa.T) + static_cast<size_t>(at);
            if (qg == 0) sa.tinv[row] = cis;
            const int nqg = (sa.NQA - qg * QG < QG) ? (sa.NQA - qg * QG) : QG;
            std::array<float, QG * NSG> slmq{};
            mixnp::for_n<QG>([&]<int J>() {
                if (J < nqg) {
                    const float *qp = reinterpret_cast<const float *>(static_cast<uintptr_t>(sa.qall[qg * QG + J]));
                    for (int sid = 0; sid < NSG; ++sid) {
                        std::array<float, LN> dd_sg{};
                        for (int ln = 0; ln < LN; ++ln) {
                            const int l = sid * LN + ln;
                            float d0 = 0.0f;
                            mixnp::for_n<MAXV>([&]<int U>() {
                                d0 = host_mac(d0, xv[static_cast<size_t>(l)][static_cast<size_t>(U)] * cis, qp[l + WG * U]);
                            });
                            dd_sg[static_cast<size_t>(ln)] = d0;
                        }
                        slmq[static_cast<size_t>(J * NSG + sid)] = sg_sum_16(dd_sg);
                    }
                } else {
                    for (int sid = 0; sid < NSG; ++sid) slmq[static_cast<size_t>(J * NSG + sid)] = 0.0f;
                }
            });
            const int nqg_store = (MUT == 1 && nqg > 0) ? (nqg - 1) : nqg;
            for (int l = 0; l < nqg_store; ++l) {
                float tt = 0.0f;
                for (int i = 0; i < NSG; ++i) tt = tt + slmq[static_cast<size_t>(l * NSG + i)];
                sa.tsc[row * static_cast<size_t>(sa.NQA) + static_cast<size_t>(qg * QG + l)] = tt;
            }
        }
    }

    if (p.kind() == SaveKind::SAVE_ONLY) return;

    auto run_role_a = [&]<int NS>() {
        const StatePack<NS> sp = make_state_pack<NS>(s);
        const SaveCommonArgs ca = SaveCommonArgs::from(p);
        const mixnp::NormPack np = make_norm_pack(s);
        const bool is_norm = (p.kind() == SaveKind::NORM_SAVE);
        for (int g = 0; g < nA; ++g) {
            const int t = g % ca.ntok;
            const int j = g / ca.ntok;
            const int jsel = (MUT == 4 && j == 1) ? 0 : j;
            const int at = ca.t0 + t;
            const size_t ro = static_cast<size_t>(at) * ca.ld;
            const float *x = sp.template st<NS - 1>() + ro;
            const float *qp0 = ca.query + static_cast<size_t>(j) * static_cast<size_t>(ca.n);
            const float *wptr = is_norm ? mixnp::sel3(jsel, np.w0, np.w1, np.w2) : nullptr;

            struct LaneBuf {
                float xv[MAXV]{};
                float qv0[MAXV]{};
                float wv[MAXV]{};
                float tiv[NS - 1]{};
                float tsv[NS - 1]{};
                float cis = 0.0f;
                float iv[NS]{};
                float p[NS]{};
                float ov[MAXV]{};
            };
            std::array<LaneBuf, WG> lb{};
            std::array<float, WG> accs{};
            for (int l = 0; l < WG; ++l) {
                auto &ln = lb[static_cast<size_t>(l)];
                mixnp::for_n<MAXV>([&]<int U>() {
                    const int i = l + WG * U;
                    ln.xv[U] = x[i];
                    ln.qv0[U] = qp0[i];
                    if (is_norm) ln.wv[U] = wptr ? wptr[i] : 0.0f;
                });
                mixnp::for_n<NS - 1>([&]<int B>() {
                    const size_t row =
                        static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
                    ln.tiv[B] = ca.tinv[row];
                    ln.tsv[B] = ca.tsc[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(ca.qi0 + j)];
                });
                float acc = 0.0f;
                mixnp::for_n<MAXV>([&]<int U>() { acc = host_mac(acc, ln.xv[U], ln.xv[U]); });
                accs[static_cast<size_t>(l)] = acc;
            }
            const float tot = wg_sum_256(accs);
            std::array<float, WG> dds{};
            for (int l = 0; l < WG; ++l) {
                auto &ln = lb[static_cast<size_t>(l)];
                ln.cis = 1.0f / std::sqrt(tot / static_cast<float>(ca.n) + 1e-6f);
                float dd = 0.0f;
                mixnp::for_n<MAXV>([&]<int U>() { dd = host_mac(dd, ln.xv[U] * ln.cis, ln.qv0[U]); });
                dds[static_cast<size_t>(l)] = dd;
            }
            const float csc = wg_sum_256(dds);
            for (int l = 0; l < WG; ++l) {
                auto &ln = lb[static_cast<size_t>(l)];
                mixnp::compute_softmax<mixnp::host::HostOps, NS>(ca.n, ln.cis, csc, ln.tiv, ln.tsv, ln.iv, ln.p);
            }

            if (!is_norm) {
                float *orow = ca.out + (static_cast<size_t>(j) * static_cast<size_t>(ca.ntok) + static_cast<size_t>(t)) *
                                           static_cast<size_t>(ca.n);
                for (int l = 0; l < WG; ++l) {
                    const auto &ln = lb[static_cast<size_t>(l)];
                    float sv[NC4][NS][4]{};
                    mixnp::for_n<NC4>([&]<int CC>() {
                        if (!mlo::chunk_live(CC, l)) return;
                        const size_t c4 = static_cast<size_t>(l + WG * CC);
                        mixnp::for_n<NS>([&]<int B>() { mixnp::host::HostOps::ld4(sp.template st<B>() + ro, c4, sv[CC][B]); });
                    });
                    mixnp::for_n<NC4>([&]<int CC>() {
                        if (!mlo::chunk_live(CC, l)) return;
                        float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        if constexpr (MUT == 3) {
                            mixnp::for_n<NS>([&]<int RI>() {
                                constexpr int B = NS - 1 - RI;
                                mixnp::for_n<4>([&]<int K>() { o4[K] = host_mac(o4[K], sv[CC][B][K] * ln.iv[B], ln.p[B]); });
                            });
                        } else {
                            mixnp::for_n<NS>([&]<int B>() {
                                mixnp::for_n<4>([&]<int K>() { o4[K] = host_mac(o4[K], sv[CC][B][K] * ln.iv[B], ln.p[B]); });
                            });
                        }
                        mixnp::host::HostOps::st4(orow, static_cast<size_t>(l + WG * CC), o4);
                    });
                }
            } else {
                std::array<float, WG> sss{};
                for (int l = 0; l < WG; ++l) {
                    auto &ln = lb[static_cast<size_t>(l)];
                    float bv[NS - 1][MAXV]{};
                    mixnp::for_n<NS - 1>([&]<int B>() {
                        const float *xs = sp.template st<B>() + ro;
                        mixnp::for_n<MAXV>([&]<int U>() { bv[B][U] = xs[l + WG * U]; });
                    });
                    float ss = 0.0f;
                    mixnp::for_n<MAXV>([&]<int U>() {
                        float o = 0.0f;
                        if constexpr (MUT == 3) {
                            o = host_mac(o, ln.xv[U] * ln.iv[NS - 1], ln.p[NS - 1]);
                            mixnp::for_n<NS - 1>([&]<int RI>() {
                                constexpr int B = NS - 2 - RI;
                                o = host_mac(o, bv[B][U] * ln.iv[B], ln.p[B]);
                            });
                        } else {
                            mixnp::for_n<NS - 1>([&]<int B>() { o = host_mac(o, bv[B][U] * ln.iv[B], ln.p[B]); });
                            o = host_mac(o, ln.xv[U] * ln.iv[NS - 1], ln.p[NS - 1]);
                        }
                        ln.ov[U] = o;
                        const int i = l + WG * U;
                        if (ca.out) {
                            ca.out[(static_cast<size_t>(j) * static_cast<size_t>(ca.ntok) + static_cast<size_t>(t)) *
                                       static_cast<size_t>(ca.n) +
                                   static_cast<size_t>(i)] = o;
                        }
                        ss = host_mac(ss, o, o);
                    });
                    sss[static_cast<size_t>(l)] = ss;
                }
                const float tot2 = wg_sum_256(sss);
                const float rs = 1.0f / std::sqrt(tot2 / static_cast<float>(ca.n) + np.eps);
                float *y_base = mixnp::sel3(jsel, np.y0, np.y1, np.y2);
                float *yl_base = mixnp::sel3(jsel, np.yl0, np.yl1, np.yl2);
                uint16_t *yp = mixnp::sel3(jsel, np.yp0, np.yp1, np.yp2);
                float *yr = y_base ? y_base + static_cast<size_t>(t) * static_cast<size_t>(ca.n) : nullptr;
                float *ylr = yl_base ? yl_base + static_cast<size_t>(t) * xlane_floats(ca.n) : nullptr;
                for (int l = 0; l < WG; ++l) {
                    const auto &ln = lb[static_cast<size_t>(l)];
                    mixnp::for_n<MAXV>([&]<int U>() {
                        const int i = l + WG * U;
                        const float v = wptr ? (ln.ov[U] * rs) * ln.wv[U] : (ln.ov[U] * rs);
                        if (yr) yr[i] = v;
                        if (ylr) ylr[xlane_at(i)] = v;
                        if (yp) mixnp::host::split3_host(v, yp + i, static_cast<size_t>(ca.n));
                    });
                }
            }
        }
    };

    switch (p.ns()) {
    case 2: run_role_a.template operator()<2>(); break;
    case 3: run_role_a.template operator()<3>(); break;
    case 4: run_role_a.template operator()<4>(); break;
    default: run_role_a.template operator()<5>(); break;
    }
}

} // namespace host

// ---- SYCL Device Kernels & Launchers (0 B private, 0 B spill, grf_size<128>, sub_group_size<16>, bar=1) --------

#ifndef INK_MIXSNP_HOST_ONLY

// Standalone 1-barrier work-group sum (exact 0-ULP match to fz::wg_sum_c<256>(..., false)).
[[gnu::always_inline]] inline float wg_sum_1bar(sycl::nd_item<1> it, float v, sycl::local_accessor<float, 1> slm) {
    const auto sg = it.get_sub_group();
    v = ink::sg_sum(sg, v);
    const int sid = static_cast<int>(sg.get_group_linear_id());
    if (sg.get_local_linear_id() == 0) slm[sid] = v;
    sycl::group_barrier(it.get_group());
    float tot = 0.0f;
    for (int i = 0; i < NSG; ++i) tot = tot + slm[i];
    return tot;
}

// Shared Role B device body (0-ULP identical to fz::mix_fused_v<9> Role B; ZERO C-arrays, ZERO private stack!).
[[gnu::always_inline]] inline void dev_body_save(sycl::nd_item<1> it, int gb, const float *x_base, size_t ld, int n,
                                                 int t0, int T, int NQA, int mk_slot, int ngq, float *tinv, float *tsc,
                                                 const uint64_t *qall, sycl::local_accessor<float, 1> slm,
                                                 sycl::local_accessor<float, 1> slmq) {
    const int l = static_cast<int>(it.get_local_id(0));
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int t = gb / ngq;
    const int qg = gb % ngq;
    const int at = t0 + t;
    const float *x = x_base + static_cast<size_t>(at) * ld;

    float xv[MAXV];
    mixnp::for_n<MAXV>([&]<int U>() { xv[U] = x[l + WG * U]; });

    float acc = 0.0f;
    mixnp::for_n<MAXV>([&]<int U>() { acc = ink::mac(acc, xv[U], xv[U]); });
    const float tot = wg_sum_1bar(it, acc, slm);
    const float cis = 1.0f / sycl::sqrt(tot / static_cast<float>(n) + 1e-6f);

    const size_t row = static_cast<size_t>(mk_slot) * static_cast<size_t>(T) + static_cast<size_t>(at);
    if (l == 0 && qg == 0) tinv[row] = cis;

    const int nqg = (NQA - qg * QG < QG) ? (NQA - qg * QG) : QG;
    mixnp::for_n<QG>([&]<int J>() {
        float v = 0.0f;
        if (J < nqg) {
            const float *qp = reinterpret_cast<const float *>(static_cast<uintptr_t>(qall[qg * QG + J]));
            float qv[MAXV];
            mixnp::for_n<MAXV>([&]<int U>() { qv[U] = qp[l + WG * U]; });
            float d0 = 0.0f;
            mixnp::for_n<MAXV>([&]<int U>() { d0 = ink::mac(d0, (xv[U] * cis), qv[U]); });
            v = ink::sg_sum(sg, d0);
        }
        if (sg.get_local_linear_id() == 0) slmq[J * NSG + sid] = v;
    });
    sycl::group_barrier(it.get_group());
    if (l < nqg) {
        float tt = 0.0f;
        for (int i = 0; i < NSG; ++i) tt = tt + slmq[l * NSG + i];
        tsc[row * static_cast<size_t>(NQA) + static_cast<size_t>(qg * QG + l)] = tt;
    }
}

// Shared Role A mix_out device body (0-ULP identical to fz::mix_fused_v<9> & MixLiveNoPrivK; ZERO private stack!).
template <int NS>
[[gnu::always_inline]] inline void dev_body_out(sycl::nd_item<1> it, const StatePack<NS> &sp, const SaveCommonArgs &ca,
                                                sycl::local_accessor<float, 1> slm,
                                                sycl::local_accessor<float, 1> slmq) {
    const int g = static_cast<int>(it.get_group(0));
    const int l = static_cast<int>(it.get_local_id(0));
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int t = g % ca.ntok;
    const int j = g / ca.ntok;
    const int at = ca.t0 + t;
    const size_t ro = static_cast<size_t>(at) * ca.ld;

    float iv[NS], p[NS];
    {
        const float *x = sp.template st<NS - 1>() + ro;
        const float *qp0 = ca.query + static_cast<size_t>(j) * static_cast<size_t>(ca.n);
        float xv[MAXV], qv0[MAXV];
        mixnp::for_n<MAXV>([&]<int U>() {
            const int i = l + WG * U;
            xv[U] = x[i];
            qv0[U] = qp0[i];
        });
        float tiv[NS - 1], tsv[NS - 1];
        mixnp::for_n<NS - 1>([&]<int B>() {
            const size_t row =
                static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
            tiv[B] = ca.tinv[row];
            tsv[B] = ca.tsc[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(ca.qi0 + j)];
        });
        float acc = 0.0f;
        mixnp::for_n<MAXV>([&]<int U>() { acc = ink::mac(acc, xv[U], xv[U]); });
        const float tot = wg_sum_1bar(it, acc, slm);
        const float cis = 1.0f / sycl::sqrt(tot / static_cast<float>(ca.n) + 1e-6f);
        float dd = 0.0f;
        mixnp::for_n<MAXV>([&]<int U>() { dd = ink::mac(dd, (xv[U] * cis), qv0[U]); });
        {
            const float v = ink::sg_sum(sg, dd);
            if (sg.get_local_linear_id() == 0) slmq[sid] = v;
        }
        sycl::group_barrier(it.get_group());
        float csc = 0.0f;
        for (int i = 0; i < NSG; ++i) csc = csc + slmq[i];
        mixnp::compute_softmax<mlo::DevOps, NS>(ca.n, cis, csc, tiv, tsv, iv, p);
    }

    float sv[NC4][NS][4];
    mixnp::for_n<NC4>([&]<int CC>() {
        if (!mlo::chunk_live(CC, l)) return;
        const size_t c4 = static_cast<size_t>(l + WG * CC);
        mixnp::for_n<NS>([&]<int B>() { mlo::DevOps::ld4(sp.template st<B>() + ro, c4, sv[CC][B]); });
    });
    float *orow = ca.out + (static_cast<size_t>(j) * static_cast<size_t>(ca.ntok) + static_cast<size_t>(t)) *
                               static_cast<size_t>(ca.n);
    mixnp::for_n<NC4>([&]<int CC>() {
        if (!mlo::chunk_live(CC, l)) return;
        float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mixnp::for_n<NS>([&]<int B>() {
            mixnp::for_n<4>([&]<int K>() { o4[K] = ink::mac(o4[K], (sv[CC][B][K] * iv[B]), p[B]); });
        });
        mlo::DevOps::st4(orow, static_cast<size_t>(l + WG * CC), o4);
    });
}

// Shared Role A mix_norm device body (0-ULP identical to fz::mix_fused_v<9> & MixLiveNoPrivK; ZERO private stack!).
template <int NS>
[[gnu::always_inline]] inline void dev_body_norm(sycl::nd_item<1> it, const StatePack<NS> &sp, const SaveCommonArgs &ca,
                                                 const mixnp::NormPack &np, sycl::local_accessor<float, 1> slm,
                                                 sycl::local_accessor<float, 1> slmq) {
    const int g = static_cast<int>(it.get_group(0));
    const int l = static_cast<int>(it.get_local_id(0));
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int t = g % ca.ntok;
    const int j = g / ca.ntok;
    const int at = ca.t0 + t;
    const size_t ro = static_cast<size_t>(at) * ca.ld;
    const float *w = mixnp::sel3(j, np.w0, np.w1, np.w2);

    float wv[MAXV], ov[MAXV];
    {
        float xv[MAXV], iv[NS], p[NS];
        {
            const float *x = sp.template st<NS - 1>() + ro;
            const float *qp0 = ca.query + static_cast<size_t>(j) * static_cast<size_t>(ca.n);
            float qv0[MAXV];
            mixnp::for_n<MAXV>([&]<int U>() {
                const int i = l + WG * U;
                xv[U] = x[i];
                qv0[U] = qp0[i];
                wv[U] = w ? w[i] : 0.0f;
            });
            float tiv[NS - 1], tsv[NS - 1];
            mixnp::for_n<NS - 1>([&]<int B>() {
                const size_t row =
                    static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
                tiv[B] = ca.tinv[row];
                tsv[B] = ca.tsc[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(ca.qi0 + j)];
            });
            float acc = 0.0f;
            mixnp::for_n<MAXV>([&]<int U>() { acc = ink::mac(acc, xv[U], xv[U]); });
            const float tot = wg_sum_1bar(it, acc, slm);
            const float cis = 1.0f / sycl::sqrt(tot / static_cast<float>(ca.n) + 1e-6f);
            float dd = 0.0f;
            mixnp::for_n<MAXV>([&]<int U>() { dd = ink::mac(dd, (xv[U] * cis), qv0[U]); });
            {
                const float v = ink::sg_sum(sg, dd);
                if (sg.get_local_linear_id() == 0) slmq[sid] = v;
            }
            sycl::group_barrier(it.get_group());
            float csc = 0.0f;
            for (int i = 0; i < NSG; ++i) csc = csc + slmq[i];
            mixnp::compute_softmax<mlo::DevOps, NS>(ca.n, cis, csc, tiv, tsv, iv, p);
        }

        float bv[NS - 1][MAXV];
        mixnp::for_n<NS - 1>([&]<int B>() {
            const float *xs = sp.template st<B>() + ro;
            mixnp::for_n<MAXV>([&]<int U>() { bv[B][U] = xs[l + WG * U]; });
        });
        mixnp::for_n<MAXV>([&]<int U>() {
            float o = 0.0f;
            mixnp::for_n<NS - 1>([&]<int B>() { o = ink::mac(o, (bv[B][U] * iv[B]), p[B]); });
            o = ink::mac(o, (xv[U] * iv[NS - 1]), p[NS - 1]);
            ov[U] = o;
        });
    }

    float ss = 0.0f;
    mixnp::for_n<MAXV>([&]<int U>() {
        const int i = l + WG * U;
        if (ca.out) {
            ca.out[(static_cast<size_t>(j) * static_cast<size_t>(ca.ntok) + static_cast<size_t>(t)) *
                       static_cast<size_t>(ca.n) +
                   static_cast<size_t>(i)] = ov[U];
        }
        ss = ink::mac(ss, ov[U], ov[U]);
    });
    const float tot2 = wg_sum_1bar(it, ss, slm);
    const float rs = 1.0f / sycl::sqrt(tot2 / static_cast<float>(ca.n) + np.eps);
    float *y_base = mixnp::sel3(j, np.y0, np.y1, np.y2);
    float *yl_base = mixnp::sel3(j, np.yl0, np.yl1, np.yl2);
    uint16_t *yp = mixnp::sel3(j, np.yp0, np.yp1, np.yp2);
    float *yr = y_base ? y_base + static_cast<size_t>(t) * static_cast<size_t>(ca.n) : nullptr;
    float *ylr = yl_base ? yl_base + static_cast<size_t>(t) * xlane_floats(ca.n) : nullptr;
    mixnp::for_n<MAXV>([&]<int U>() {
        const int i = l + WG * U;
        const float v = w ? (ov[U] * rs) * wv[U] : (ov[U] * rs);
        if (yr) yr[i] = v;
        if (ylr) ylr[xlane_at(i)] = v;
        if (yp) split3_store(v, yp + i, static_cast<size_t>(ca.n));
    });
}

// ---- Kernel Family 1: Standalone MixSaveOnlyNoPrivK<HAS_WARM> (app 0 mix_save) ---------------------------------

template <bool HAS_WARM = false>
struct MixSaveOnlyNoPrivK;

template <>
struct MixSaveOnlyNoPrivK<false> {
    SaveOnlyArgs sa;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int gb = static_cast<int>(it.get_group(0));
        dev_body_save(it, gb, sa.x_base, sa.ld, sa.n, sa.t0, sa.T, sa.NQA, sa.mk_slot, sa.ngq, sa.tinv, sa.tsc,
                      sa.qall, slm, slmq);
    }
};

template <>
struct MixSaveOnlyNoPrivK<true> {
    SaveOnlyArgs sa;
    SaveWarmPack wp;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= wp.nAB) {
            const int l = static_cast<int>(it.get_local_id(0));
            warm_part_nopriv(wp, static_cast<size_t>(g - wp.nAB) * static_cast<size_t>(WG) + static_cast<size_t>(l),
                             static_cast<size_t>(wp.nW) * static_cast<size_t>(WG));
            return;
        }
        dev_body_save(it, g, sa.x_base, sa.ld, sa.n, sa.t0, sa.T, sa.NQA, sa.mk_slot, sa.ngq, sa.tinv, sa.tsc,
                      sa.qall, slm, slmq);
    }
};

// ---- Kernel Family 2: Save-Bearing MixOutSaveNoPrivK<NS, HAS_WARM> (apps 18, 24, 30, 36) -----------------------

template <int NS, bool HAS_WARM>
struct MixOutSaveNoPrivK;

template <int NS>
struct MixOutSaveNoPrivK<NS, false> {
    StatePack<NS> sp;
    SaveCommonArgs ca;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= ca.nA) {
            dev_body_save(it, g - ca.nA, sp.template st<NS - 1>(), ca.ld, ca.n, ca.t0, ca.T, ca.NQA, ca.mk_slot,
                          ca.ngq, ca.tinv, ca.tsc, ca.qall, slm, slmq);
            return;
        }
        dev_body_out<NS>(it, sp, ca, slm, slmq);
    }
};

template <int NS>
struct MixOutSaveNoPrivK<NS, true> {
    StatePack<NS> sp;
    SaveCommonArgs ca;
    SaveWarmPack wp;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= wp.nAB) {
            const int l = static_cast<int>(it.get_local_id(0));
            warm_part_nopriv(wp, static_cast<size_t>(g - wp.nAB) * static_cast<size_t>(WG) + static_cast<size_t>(l),
                             static_cast<size_t>(wp.nW) * static_cast<size_t>(WG));
            return;
        }
        if (g >= ca.nA) {
            dev_body_save(it, g - ca.nA, sp.template st<NS - 1>(), ca.ld, ca.n, ca.t0, ca.T, ca.NQA, ca.mk_slot,
                          ca.ngq, ca.tinv, ca.tsc, ca.qall, slm, slmq);
            return;
        }
        dev_body_out<NS>(it, sp, ca, slm, slmq);
    }
};

// ---- Kernel Family 3: Save-Bearing MixNormSaveNoPrivK<NS, HAS_WARM> (apps 6, 12, 42) ---------------------------

template <int NS, bool HAS_WARM>
struct MixNormSaveNoPrivK;

template <int NS>
struct MixNormSaveNoPrivK<NS, false> {
    StatePack<NS> sp;
    SaveCommonArgs ca;
    mixnp::NormPack np;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= ca.nA) {
            dev_body_save(it, g - ca.nA, sp.template st<NS - 1>(), ca.ld, ca.n, ca.t0, ca.T, ca.NQA, ca.mk_slot,
                          ca.ngq, ca.tinv, ca.tsc, ca.qall, slm, slmq);
            return;
        }
        dev_body_norm<NS>(it, sp, ca, np, slm, slmq);
    }
};

template <int NS>
struct MixNormSaveNoPrivK<NS, true> {
    StatePack<NS> sp;
    SaveCommonArgs ca;
    mixnp::NormPack np;
    SaveWarmPack wp;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= wp.nAB) {
            const int l = static_cast<int>(it.get_local_id(0));
            warm_part_nopriv(wp, static_cast<size_t>(g - wp.nAB) * static_cast<size_t>(WG) + static_cast<size_t>(l),
                             static_cast<size_t>(wp.nW) * static_cast<size_t>(WG));
            return;
        }
        if (g >= ca.nA) {
            dev_body_save(it, g - ca.nA, sp.template st<NS - 1>(), ca.ld, ca.n, ca.t0, ca.T, ca.NQA, ca.mk_slot,
                          ca.ngq, ca.tinv, ca.tsc, ca.qall, slm, slmq);
            return;
        }
        dev_body_norm<NS>(it, sp, ca, np, slm, slmq);
    }
};

// ---- Single-Variant Launchers (instantiate ONLY the exact kernel called!) --------------------------------------

template <bool HAS_WARM = false>
inline sycl::event launch_save_only(sycl::queue &q, const SavePlan &p) {
    if (p.kind() != SaveKind::SAVE_ONLY || p.has_warm() != HAS_WARM) {
        throw std::invalid_argument("mixsnp::launch_save_only: plan kind/warm mismatch");
    }
    const SaveOnlyArgs sa = SaveOnlyArgs::from(p);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h);
        sycl::local_accessor<float, 1> slmq(QG * NSG, h);
        if constexpr (!HAS_WARM) {
            h.parallel_for(ops::rows_range(p.groups()), MixSaveOnlyNoPrivK<false>{sa, slm, slmq});
        } else {
            const SaveWarmPack wp = SaveWarmPack::from(p);
            h.parallel_for(ops::rows_range(p.groups()), MixSaveOnlyNoPrivK<true>{sa, wp, slm, slmq});
        }
    });
}

template <int NS, bool HAS_WARM>
inline sycl::event launch_out_save(sycl::queue &q, const SavePlan &p) {
    static_assert(NS >= NS_MIN && NS <= NS_MAX, "mixsnp: NS must be in 2..5");
    if (p.kind() != SaveKind::OUT_SAVE || p.ns() != NS || p.has_warm() != HAS_WARM) {
        throw std::invalid_argument("mixsnp::launch_out_save: plan kind/ns/warm mismatch");
    }
    const StatePack<NS> sp = make_state_pack<NS>(p.spec());
    const SaveCommonArgs ca = SaveCommonArgs::from(p);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h);
        sycl::local_accessor<float, 1> slmq(QG * NSG, h);
        if constexpr (!HAS_WARM) {
            h.parallel_for(ops::rows_range(p.groups()), MixOutSaveNoPrivK<NS, false>{sp, ca, slm, slmq});
        } else {
            const SaveWarmPack wp = SaveWarmPack::from(p);
            h.parallel_for(ops::rows_range(p.groups()), MixOutSaveNoPrivK<NS, true>{sp, ca, wp, slm, slmq});
        }
    });
}

template <int NS, bool HAS_WARM>
inline sycl::event launch_norm_save(sycl::queue &q, const SavePlan &p) {
    static_assert(NS >= NS_MIN && NS <= NS_MAX, "mixsnp: NS must be in 2..5");
    if (p.kind() != SaveKind::NORM_SAVE || p.ns() != NS || p.has_warm() != HAS_WARM) {
        throw std::invalid_argument("mixsnp::launch_norm_save: plan kind/ns/warm mismatch");
    }
    const StatePack<NS> sp = make_state_pack<NS>(p.spec());
    const SaveCommonArgs ca = SaveCommonArgs::from(p);
    const mixnp::NormPack np = make_norm_pack(p.spec());
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h);
        sycl::local_accessor<float, 1> slmq(QG * NSG, h);
        if constexpr (!HAS_WARM) {
            h.parallel_for(ops::rows_range(p.groups()), MixNormSaveNoPrivK<NS, false>{sp, ca, np, slm, slmq});
        } else {
            const SaveWarmPack wp = SaveWarmPack::from(p);
            h.parallel_for(ops::rows_range(p.groups()), MixNormSaveNoPrivK<NS, true>{sp, ca, np, wp, slm, slmq});
        }
    });
}

// ---- Lazy Generic Multi-Variant Dispatchers (only instantiated if explicitly called!) --------------------------

template <class = void>
inline sycl::event launch_save_plan(sycl::queue &q, const SavePlan &p) {
    if (p.kind() == SaveKind::SAVE_ONLY) {
        return p.has_warm() ? launch_save_only<true>(q, p) : launch_save_only<false>(q, p);
    }
    if (p.kind() == SaveKind::OUT_SAVE) {
        if (p.has_warm()) {
            switch (p.ns()) {
            case 2: return launch_out_save<2, true>(q, p);
            case 3: return launch_out_save<3, true>(q, p);
            case 4: return launch_out_save<4, true>(q, p);
            default: return launch_out_save<5, true>(q, p);
            }
        }
        switch (p.ns()) {
        case 2: return launch_out_save<2, false>(q, p);
        case 3: return launch_out_save<3, false>(q, p);
        case 4: return launch_out_save<4, false>(q, p);
        default: return launch_out_save<5, false>(q, p);
        }
    }
    if (p.has_warm()) {
        switch (p.ns()) {
        case 2: return launch_norm_save<2, true>(q, p);
        case 3: return launch_norm_save<3, true>(q, p);
        case 4: return launch_norm_save<4, true>(q, p);
        default: return launch_norm_save<5, true>(q, p);
        }
    }
    switch (p.ns()) {
    case 2: return launch_norm_save<2, false>(q, p);
    case 3: return launch_norm_save<3, false>(q, p);
    case 4: return launch_norm_save<4, false>(q, p);
    default: return launch_norm_save<5, false>(q, p);
    }
}

// Drop-in zero-private-stack dispatcher for save-bearing fz::mix_fused calls (lazy-templated!).
template <class = void>
inline sycl::event mix_save_nopriv(sycl::queue &q, const fz::MixF &a, int slot_cap, size_t ld, float *out,
                                   const fz::NormOut *nop, float eps, int n, int ntok, const fz::Warm &wm = {},
                                   int fast = -1, const uint64_t *qall_host = nullptr, size_t qall_host_count = 0,
                                   const size_t *qall_ext = nullptr, SaveRoute *route_out = nullptr) {
    const SaveSpec spec = make_spec(a, slot_cap, ld, out, nop, eps, n, ntok, wm, qall_host, qall_host_count, qall_ext);
    const SaveRoute r = save_decide(spec);
    if (route_out) *route_out = r;
    if (r.route == SaveRouteKind::MALFORMED) {
        throw std::runtime_error(std::string("mix_save_nopriv: malformed call, nothing launched: ") +
                                 (r.why ? r.why : "invalid"));
    }
    if (!r.live) return fz::mix_fused(q, a, ld, out, nop, eps, n, ntok, wm, fast);
    return launch_save_plan<>(q, SavePlan::make(spec));
}

#endif // INK_MIXSNP_HOST_ONLY

} // namespace ink::mixsnp
