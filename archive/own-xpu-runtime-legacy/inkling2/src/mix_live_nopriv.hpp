#pragma once
// mix_live_nopriv.hpp: Mega-Win #56C — Zero-Private-Stack MixLive Kernels (namespace ink::mixnp).
//
// Motivation:
//   Production mlo::MixLiveK<NS=2..5, KIND=0/2> (src/mix_live_opt.hpp) declares 480 B/lane of private stack
//   and executes 12 unconditional prologue stores (444 B/SIMD16 thread, ~4.43 MB/step across 70 launches/step)
//   even when nW == 0! Root causes:
//     1. Capturing 224-byte mlo::Call containing runtime-indexed arrays y[3], w[3], yl[3], yp[3] forces LLVM/IGC
//        to materialize Call into per-lane private stack (alloca) at the kernel prologue.
//     2. Capturing 168-byte fz::WarmSet containing runtime-indexed p[10], n[10] forces a second prologue alloca
//        even on the 100% hot M=2..8 (and ~85% M=1) nW == 0 path!
//
// Design (0 B private_mem_size, 0 B spill_memory_size, grf_size<128>, 0-ULP bit-exact in FMA & -DINK_NO_FMA):
//   - Specializes HAS_WARM = false (nW == 0: omits WarmPack/wsink/nA/nW completely!) vs HAS_WARM = true.
//   - Specializes KIND_OUT (0, mix_out: omits NormPack/eps/wv/ov/slo) vs KIND_NORM_RMS (2, mix_norm: omits o4/slo).
//   - Passes ZERO C-arrays in kernel arguments: exact NS scalar state pointers & NS-1 slots (StatePack<NS>),
//     scalarized 3-query outputs (NormPack, selected by branchless sel3), and scalarized WarmPack (selected by
//     scalar chain, zero alloca even when HAS_WARM == true!).
//   - Uses C++20 compile-time integer-sequence unrolling (for_n<N>) so EVERY local array index is a constexpr
//     literal at AST time -> guaranteed 100% SROA register promotion, 0 B private, 0 B spill!
//   - Reuses mlo::live_desc / mlo::live_admit / mlo::live_call / mlo::live_grid directly (100% identical
//     malformed-call rejection, domain admission, and fallback to fz::mix_fused).
//
// Host-only mode: define INK_MIXNP_HOST_ONLY before including (and #undef after). Zero macros are left defined.

#if defined(INK_MIXNP_HOST_ONLY) && !defined(INK_MIX_LIVE_HOST_ONLY)
#define INK_MIX_LIVE_HOST_ONLY 1
#define INK_MIXNP_SET_MLO_HOST 1
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "mix_live_opt.hpp"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#ifdef INK_MIXNP_SET_MLO_HOST
#undef INK_MIX_LIVE_HOST_ONLY
#undef INK_MIXNP_SET_MLO_HOST
#endif

#if defined(__clang__)
#define INK_MIXNP_UNROLL _Pragma("unroll")
#else
#define INK_MIXNP_UNROLL
#endif

#ifndef INK_MIXNP_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace ink::mixnp {

using mlo::Call;
using mlo::E;
using mlo::KIND_NORM_RMS;
using mlo::KIND_NORM_V4;
using mlo::KIND_OUT;
using mlo::LN;
using mlo::LiveDesc;
using mlo::LiveGrid;
using mlo::MAXV;
using mlo::MIX_INCUMBENT;
using mlo::MIX_NS_EXACT;
using mlo::MIX_NS_RMS;
using mlo::MixLivePath;
using mlo::N4;
using mlo::NC4;
using mlo::NC4F;
using mlo::NQ_MAX;
using mlo::NSG;
using mlo::NS_MAX;
using mlo::NS_MIN;
using mlo::WARM_MAX;
using mlo::WG;

// Compile-time integer sequence unroller: makes every state/channel/chunk index a true constexpr literal (0 alloca).
template <int N, class Fn, int... Is>
[[gnu::always_inline]] inline void for_n_impl(Fn &&fn, std::integer_sequence<int, Is...>) {
    (fn.template operator()<Is>(), ...);
}
template <int N, class Fn>
[[gnu::always_inline]] inline void for_n(Fn &&fn) {
    for_n_impl<N>(std::forward<Fn>(fn), std::make_integer_sequence<int, N>{});
}

// Branchless scalar 3-way selector for runtime query index j in {0, 1, 2} (ZERO runtime array subscript!).
template <class T>
[[gnu::always_inline]] inline T sel3(int j, T a0, T a1, T a2) noexcept {
    return (j == 0) ? a0 : ((j == 1) ? a1 : a2);
}

// ---- Array-free scalar kernel argument packs (0 B private stack!) ----------------------------------------------

template <int NS>
struct StatePack;

template <>
struct StatePack<2> {
    const float *st0 = nullptr, *st1 = nullptr;
    int sl0 = 0;
    static StatePack from(const Call &c) noexcept { return {c.st[0], c.st[1], c.slot[0]}; }
    template <int I>
    [[gnu::always_inline]] const float *st() const noexcept {
        static_assert(I >= 0 && I < 2);
        if constexpr (I == 0) return st0;
        else return st1;
    }
    template <int I>
    [[gnu::always_inline]] int slot() const noexcept {
        static_assert(I == 0);
        return sl0;
    }
};

template <>
struct StatePack<3> {
    const float *st0 = nullptr, *st1 = nullptr, *st2 = nullptr;
    int sl0 = 0, sl1 = 0;
    static StatePack from(const Call &c) noexcept { return {c.st[0], c.st[1], c.st[2], c.slot[0], c.slot[1]}; }
    template <int I>
    [[gnu::always_inline]] const float *st() const noexcept {
        static_assert(I >= 0 && I < 3);
        if constexpr (I == 0) return st0;
        else if constexpr (I == 1) return st1;
        else return st2;
    }
    template <int I>
    [[gnu::always_inline]] int slot() const noexcept {
        static_assert(I >= 0 && I < 2);
        if constexpr (I == 0) return sl0;
        else return sl1;
    }
};

template <>
struct StatePack<4> {
    const float *st0 = nullptr, *st1 = nullptr, *st2 = nullptr, *st3 = nullptr;
    int sl0 = 0, sl1 = 0, sl2 = 0;
    static StatePack from(const Call &c) noexcept {
        return {c.st[0], c.st[1], c.st[2], c.st[3], c.slot[0], c.slot[1], c.slot[2]};
    }
    template <int I>
    [[gnu::always_inline]] const float *st() const noexcept {
        static_assert(I >= 0 && I < 4);
        if constexpr (I == 0) return st0;
        else if constexpr (I == 1) return st1;
        else if constexpr (I == 2) return st2;
        else return st3;
    }
    template <int I>
    [[gnu::always_inline]] int slot() const noexcept {
        static_assert(I >= 0 && I < 3);
        if constexpr (I == 0) return sl0;
        else if constexpr (I == 1) return sl1;
        else return sl2;
    }
};

template <>
struct StatePack<5> {
    const float *st0 = nullptr, *st1 = nullptr, *st2 = nullptr, *st3 = nullptr, *st4 = nullptr;
    int sl0 = 0, sl1 = 0, sl2 = 0, sl3 = 0;
    static StatePack from(const Call &c) noexcept {
        return {c.st[0], c.st[1], c.st[2], c.st[3], c.st[4], c.slot[0], c.slot[1], c.slot[2], c.slot[3]};
    }
    template <int I>
    [[gnu::always_inline]] const float *st() const noexcept {
        static_assert(I >= 0 && I < 5);
        if constexpr (I == 0) return st0;
        else if constexpr (I == 1) return st1;
        else if constexpr (I == 2) return st2;
        else if constexpr (I == 3) return st3;
        else return st4;
    }
    template <int I>
    [[gnu::always_inline]] int slot() const noexcept {
        static_assert(I >= 0 && I < 4);
        if constexpr (I == 0) return sl0;
        else if constexpr (I == 1) return sl1;
        else if constexpr (I == 2) return sl2;
        else return sl3;
    }
};

// Common scalar arguments shared by KIND_OUT and KIND_NORM_RMS (zero arrays!).
struct CommonArgs {
    const float *query = nullptr;
    const float *tinv = nullptr;
    const float *tsc = nullptr;
    int T = 0, NQA = 0, qi0 = 0, t0 = 0, ntok = 0, n = 0;
    size_t ld = 0;
    float *out = nullptr;

    static CommonArgs from(const Call &c) noexcept {
        return {c.query, c.tinv, c.tsc, c.T, c.NQA, c.qi0, c.t0, c.ntok, c.n, c.ld, c.out};
    }
};

// Norm-only scalarized 3-query arguments (ONLY captured by KIND_NORM_RMS; zero arrays!).
struct NormPack {
    float eps = 0.0f;
    float *y0 = nullptr, *y1 = nullptr, *y2 = nullptr;
    const float *w0 = nullptr, *w1 = nullptr, *w2 = nullptr;
    float *yl0 = nullptr, *yl1 = nullptr, *yl2 = nullptr;
    uint16_t *yp0 = nullptr, *yp1 = nullptr, *yp2 = nullptr;

    static NormPack from(const Call &c) noexcept {
        return {c.eps, c.y[0], c.y[1], c.y[2], c.w[0], c.w[1], c.w[2], c.yl[0], c.yl[1], c.yl[2], c.yp[0], c.yp[1], c.yp[2]};
    }
};

// Warm-only scalarized arguments (ONLY captured when HAS_WARM == true; zero arrays -> 0 B private stack!).
struct WarmPack {
    int nA = 0, nW = 0, k = 0;
    uint32_t *sink = nullptr;
    const uint8_t *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr, *p4 = nullptr;
    const uint8_t *p5 = nullptr, *p6 = nullptr, *p7 = nullptr, *p8 = nullptr, *p9 = nullptr;
    size_t n0 = 0, n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, n6 = 0, n7 = 0, n8 = 0, n9 = 0;

    template <class WarmT>
    static WarmPack from(const LiveGrid &gr, const WarmT &wm) noexcept {
        return {gr.nA,      gr.nW,      wm.s.k,    wm.sink,   wm.s.p[0], wm.s.p[1], wm.s.p[2], wm.s.p[3],
                wm.s.p[4],  wm.s.p[5],  wm.s.p[6], wm.s.p[7], wm.s.p[8], wm.s.p[9], wm.s.n[0], wm.s.n[1],
                wm.s.n[2],  wm.s.n[3],  wm.s.n[4], wm.s.n[5], wm.s.n[6], wm.s.n[7], wm.s.n[8], wm.s.n[9]};
    }
};

// Array-free warm scan: exact semantic match to fz::warm_part with ZERO private stack allocation!
inline void warm_part_nopriv(const WarmPack &wp, size_t gid, size_t N) {
    uint32_t acc = 0u;
    for (int r = 0; r < wp.k; ++r) {
        const uint8_t *ptr = (r == 0) ? wp.p0 : (r == 1) ? wp.p1 : (r == 2) ? wp.p2 : (r == 3) ? wp.p3 : (r == 4) ? wp.p4
                           : (r == 5) ? wp.p5 : (r == 6) ? wp.p6 : (r == 7) ? wp.p7 : (r == 8) ? wp.p8 : wp.p9;
        const size_t bytes = (r == 0) ? wp.n0 : (r == 1) ? wp.n1 : (r == 2) ? wp.n2 : (r == 3) ? wp.n3 : (r == 4) ? wp.n4
                           : (r == 5) ? wp.n5 : (r == 6) ? wp.n6 : (r == 7) ? wp.n7 : (r == 8) ? wp.n8 : wp.n9;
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
    if (acc == 0x9e3779b9u) wp.sink[0] = acc;
}

// ---- Shared SYCL-free core phase functions (0-ULP identical to mlo::lane_* in FMA & -DINK_NO_FMA) --------------

template <class Ops, int NS>
[[gnu::always_inline]] inline void compute_softmax(int n, float cis, float csc, const float (&tiv)[NS - 1],
                                                   const float (&tsv)[NS - 1], float (&iv)[NS], float (&p)[NS]) {
    float scr[NS];
    for_n<NS - 1>([&]<int B>() {
        iv[B] = tiv[B];
        scr[B] = tsv[B];
    });
    iv[NS - 1] = cis;
    scr[NS - 1] = csc;
    const float scale = 1.0f / Ops::sqrt(static_cast<float>(n));
    float mx = -INFINITY;
    for_n<NS>([&]<int K>() { mx = Ops::fmax(mx, scr[K] * scale); });
    float sum = 0.0f;
    for_n<NS>([&]<int K>() {
        p[K] = Ops::exp(scr[K] * scale - mx);
        sum = sum + p[K];
    });
    const float isum = 1.0f / sum;
    for_n<NS>([&]<int K>() { p[K] = p[K] * isum; });
}

// ---- Pure-Host 0-ULP Reference & Emulation (Tier-0 ASan+UBSan, with 4 mutation hooks) --------------------------

namespace host {

inline float host_mac(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    return acc + (a * b);
#else
    return std::fma(a, b, acc);
#endif
}

inline uint16_t bf_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf_f(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
inline void split3_host(float v, uint16_t *p, size_t ps) noexcept {
    const uint16_t a = bf_rn(v);
    const float r1 = v - bf_f(a);
    const uint16_t b = bf_rn(r1);
    const uint16_t c = bf_rn(r1 - bf_f(b));
    p[0] = a;
    p[ps] = b;
    p[2u * ps] = c;
}

struct HostOps {
    static float mac(float acc, float a, float b) noexcept { return host_mac(acc, a, b); }
    static float exp(float v) noexcept { return std::exp(v); }
    static float fmax(float a, float b) noexcept { return std::fmax(a, b); }
    static float sqrt(float v) noexcept { return std::sqrt(v); }
    template <class I>
    static float ld(const float *p, I i) noexcept { return p[i]; }
    static void ld4(const float *p, size_t c4, float (&o)[4]) noexcept {
        for (int k = 0; k < 4; ++k) o[k] = p[4u * c4 + static_cast<size_t>(k)];
    }
    template <class I>
    static void st(float *p, I i, float v) noexcept { p[i] = v; }
    static void st4(float *p, size_t c4, const float (&o)[4]) noexcept {
        for (int k = 0; k < 4; ++k) p[4u * c4 + static_cast<size_t>(k)] = o[k];
    }
    static void split3(float v, uint16_t *p, size_t ps) noexcept { split3_host(v, p, ps); }
};

// Exact 16-lane XOR butterfly sum matching ink::sg_sum + ascending 16-SG sum matching fz::wg_sum_c<256>.
inline float wg_sum_256(const std::array<float, WG> &lane_vals) noexcept {
    std::array<float, NSG> sgs{};
    for (int sid = 0; sid < NSG; ++sid) {
        std::array<float, LN> a{};
        for (int ln = 0; ln < LN; ++ln) a[static_cast<size_t>(ln)] = lane_vals[static_cast<size_t>(sid * LN + ln)];
        for (int off : {8, 4, 2, 1}) {
            std::array<float, LN> b{};
            for (int ln = 0; ln < LN; ++ln) {
                b[static_cast<size_t>(ln)] = a[static_cast<size_t>(ln)] + a[static_cast<size_t>(ln ^ off)];
            }
            a = b;
        }
        sgs[static_cast<size_t>(sid)] = a[0];
    }
    float tot = 0.0f;
    for (int sid = 0; sid < NSG; ++sid) tot = tot + sgs[static_cast<size_t>(sid)];
    return tot;
}

// Exact host emulation of mlo::MixLiveK<NS, KIND> (incumbent reference using mlo::lane_*).
template <int NS, int KIND>
inline void eval_mlo_ref(const Call &c, const LiveGrid &gr) {
    static_assert(NS >= NS_MIN && NS <= NS_MAX && (KIND == KIND_OUT || KIND == KIND_NORM_RMS));
    constexpr bool NORM = (KIND != KIND_OUT);
    for (int g = 0; g < gr.nA; ++g) {
        std::array<mlo::Lane<NS>, WG> lanes{};
        std::array<float, WG> accs{};
        for (int l = 0; l < WG; ++l) {
            accs[static_cast<size_t>(l)] = mlo::lane_load<HostOps, NS, NORM>(c, g, l, lanes[static_cast<size_t>(l)]);
        }
        const float tot = wg_sum_256(accs);
        std::array<float, WG> dds{};
        for (int l = 0; l < WG; ++l) {
            dds[static_cast<size_t>(l)] = mlo::lane_cur_dot<HostOps, NS>(c, tot, lanes[static_cast<size_t>(l)]);
        }
        const float csc = wg_sum_256(dds);
        for (int l = 0; l < WG; ++l) mlo::lane_softmax<HostOps, NS>(c, csc, lanes[static_cast<size_t>(l)]);

        if constexpr (KIND == KIND_OUT) {
            for (int l = 0; l < WG; ++l) {
                mlo::lane_mix_v4<HostOps, NS>(c, g, l, lanes[static_cast<size_t>(l)]);
                mlo::lane_store_v4<HostOps, NS>(c, g, l, lanes[static_cast<size_t>(l)]);
            }
        } else {
            std::array<float, WG> sss{};
            for (int l = 0; l < WG; ++l) {
                mlo::lane_mix_rms<HostOps, NS>(c, g, l, lanes[static_cast<size_t>(l)]);
                sss[static_cast<size_t>(l)] = mlo::lane_out_ss<HostOps, NS>(c, g, l, lanes[static_cast<size_t>(l)]);
            }
            const float tot2 = wg_sum_256(sss);
            for (int l = 0; l < WG; ++l) mlo::lane_norm_store<HostOps, NS>(c, g, l, lanes[static_cast<size_t>(l)], tot2);
        }
    }
}

// Exact host emulation of MixLiveNoPrivK<NS, KIND, HAS_WARM> (uses StatePack/CommonArgs/NormPack/WarmPack + sel3 + for_n).
// MUT (host test only; never instantiated on GPU):
//   1 = wrong query selector sel3 (picks query 0 for j==1)
//   2 = drop last block state NS-2 in mix
//   3 = reverse state accumulation order (NS-1 down to 0)
//   4 = skip chunk 2 (lanes 0..63) in KIND_OUT / drop eps in KIND_NORM_RMS
template <int NS, int KIND, bool HAS_WARM = false, int MUT = 0, class WarmT = int>
inline void eval_nopriv(const Call &c, const LiveGrid &gr, const WarmT *wm = nullptr) {
    static_assert(NS >= NS_MIN && NS <= NS_MAX && (KIND == KIND_OUT || KIND == KIND_NORM_RMS));
    const StatePack<NS> sp = StatePack<NS>::from(c);
    const CommonArgs ca = CommonArgs::from(c);
    const NormPack np = NormPack::from(c);

    if constexpr (HAS_WARM) {
        if (wm != nullptr && gr.nW > 0) {
            const WarmPack wp = WarmPack::from(gr, *wm);
            const size_t N = static_cast<size_t>(wp.nW) * static_cast<size_t>(WG);
            for (int g = wp.nA; g < wp.nA + wp.nW; ++g) {
                for (int l = 0; l < WG; ++l) {
                    warm_part_nopriv(wp, static_cast<size_t>(g - wp.nA) * static_cast<size_t>(WG) + static_cast<size_t>(l), N);
                }
            }
        }
    }

    for (int g = 0; g < gr.nA; ++g) {
        const int t = g % ca.ntok;
        const int j = g / ca.ntok;
        const int jsel = (MUT == 1 && j == 1) ? 0 : j;
        const int at = ca.t0 + t;
        const size_t ro = static_cast<size_t>(at) * ca.ld;
        const float *x = sp.template st<NS - 1>() + ro;
        const float *qp0 = ca.query + static_cast<size_t>(j) * static_cast<size_t>(ca.n);
        const float *wptr = (KIND == KIND_NORM_RMS) ? sel3(jsel, np.w0, np.w1, np.w2) : nullptr;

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
            auto &s = lb[static_cast<size_t>(l)];
            for_n<MAXV>([&]<int U>() {
                const int i = l + WG * U;
                s.xv[U] = x[i];
                s.qv0[U] = qp0[i];
                if constexpr (KIND == KIND_NORM_RMS) s.wv[U] = wptr ? wptr[i] : 0.0f;
            });
            for_n<NS - 1>([&]<int B>() {
                const size_t row = static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
                s.tiv[B] = ca.tinv[row];
                s.tsv[B] = ca.tsc[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(ca.qi0 + j)];
            });
            float acc = 0.0f;
            for_n<MAXV>([&]<int U>() { acc = host_mac(acc, s.xv[U], s.xv[U]); });
            accs[static_cast<size_t>(l)] = acc;
        }
        const float tot = wg_sum_256(accs);
        std::array<float, WG> dds{};
        for (int l = 0; l < WG; ++l) {
            auto &s = lb[static_cast<size_t>(l)];
            s.cis = 1.0f / std::sqrt(tot / static_cast<float>(ca.n) + 1e-6f);
            float dd = 0.0f;
            for_n<MAXV>([&]<int U>() { dd = host_mac(dd, s.xv[U] * s.cis, s.qv0[U]); });
            dds[static_cast<size_t>(l)] = dd;
        }
        const float csc = wg_sum_256(dds);
        for (int l = 0; l < WG; ++l) {
            auto &s = lb[static_cast<size_t>(l)];
            compute_softmax<HostOps, NS>(ca.n, s.cis, csc, s.tiv, s.tsv, s.iv, s.p);
        }

        if constexpr (KIND == KIND_OUT) {
            float *orow = ca.out + (static_cast<size_t>(j) * static_cast<size_t>(ca.ntok) + static_cast<size_t>(t)) *
                                       static_cast<size_t>(ca.n);
            for (int l = 0; l < WG; ++l) {
                const auto &s = lb[static_cast<size_t>(l)];
                float sv[NC4][NS][4]{};
                for_n<NC4>([&]<int CC>() {
                    if (MUT == 4 && CC == 2) return;
                    if (!mlo::chunk_live(CC, l)) return;
                    const size_t c4 = static_cast<size_t>(l + WG * CC);
                    for_n<NS>([&]<int B>() { HostOps::ld4(sp.template st<B>() + ro, c4, sv[CC][B]); });
                });
                for_n<NC4>([&]<int CC>() {
                    if (MUT == 4 && CC == 2) return;
                    if (!mlo::chunk_live(CC, l)) return;
                    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (MUT == 3) {
                        for_n<NS>([&]<int RI>() {
                            constexpr int B = NS - 1 - RI;
                            for_n<4>([&]<int K>() { o4[K] = host_mac(o4[K], sv[CC][B][K] * s.iv[B], s.p[B]); });
                        });
                    } else {
                        for_n<NS>([&]<int B>() {
                            if (MUT == 2 && B == NS - 2) return;
                            for_n<4>([&]<int K>() { o4[K] = host_mac(o4[K], sv[CC][B][K] * s.iv[B], s.p[B]); });
                        });
                    }
                    HostOps::st4(orow, static_cast<size_t>(l + WG * CC), o4);
                });
            }
        } else {
            std::array<float, WG> sss{};
            for (int l = 0; l < WG; ++l) {
                auto &s = lb[static_cast<size_t>(l)];
                float bv[NS - 1][MAXV]{};
                for_n<NS - 1>([&]<int B>() {
                    const float *xs = sp.template st<B>() + ro;
                    for_n<MAXV>([&]<int U>() { bv[B][U] = xs[l + WG * U]; });
                });
                float ss = 0.0f;
                for_n<MAXV>([&]<int U>() {
                    float o = 0.0f;
                    if constexpr (MUT == 3) {
                        o = host_mac(o, s.xv[U] * s.iv[NS - 1], s.p[NS - 1]);
                        for_n<NS - 1>([&]<int RI>() {
                            constexpr int B = NS - 2 - RI;
                            o = host_mac(o, bv[B][U] * s.iv[B], s.p[B]);
                        });
                    } else {
                        for_n<NS - 1>([&]<int B>() {
                            if (MUT == 2 && B == NS - 2) return;
                            o = host_mac(o, bv[B][U] * s.iv[B], s.p[B]);
                        });
                        o = host_mac(o, s.xv[U] * s.iv[NS - 1], s.p[NS - 1]);
                    }
                    s.ov[U] = o;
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
            const float eps_use = (MUT == 4) ? 0.0f : np.eps;
            const float rs = 1.0f / std::sqrt(tot2 / static_cast<float>(ca.n) + eps_use);
            float *y_base = sel3(jsel, np.y0, np.y1, np.y2);
            float *yl_base = sel3(jsel, np.yl0, np.yl1, np.yl2);
            uint16_t *yp = sel3(jsel, np.yp0, np.yp1, np.yp2);
            float *yr = y_base ? y_base + static_cast<size_t>(t) * static_cast<size_t>(ca.n) : nullptr;
            float *ylr = yl_base ? yl_base + static_cast<size_t>(t) * xlane_floats(ca.n) : nullptr;
            for (int l = 0; l < WG; ++l) {
                const auto &s = lb[static_cast<size_t>(l)];
                for_n<MAXV>([&]<int U>() {
                    const int i = l + WG * U;
                    const float v = wptr ? (s.ov[U] * rs) * s.wv[U] : (s.ov[U] * rs);
                    if (yr) yr[i] = v;
                    if (ylr) ylr[xlane_at(i)] = v;
                    if (yp) split3_host(v, yp + i, static_cast<size_t>(ca.n));
                });
            }
        }
    }
}

} // namespace host

// ---- SYCL Device Kernels & Launchers (0 B private, 0 B spill, grf_size<128>, sub_group_size<16>) ---------------

#ifndef INK_MIXNP_HOST_ONLY

// Shared device body for KIND_OUT (0-ULP identical to mlo::MixLiveK<NS, KIND_OUT>, ZERO private stack!)
template <int NS>
[[gnu::always_inline]] inline void dev_body_out(sycl::nd_item<1> it, const StatePack<NS> &sp, const CommonArgs &ca,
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
    // Phase 1-3 scoped so xv[9] & qv0[9] die BEFORE Phase 4's float4 loads (keeps peak GRFs << 128 -> 0 spill!)
    {
        const float *x = sp.template st<NS - 1>() + ro;
        const float *qp0 = ca.query + static_cast<size_t>(j) * static_cast<size_t>(ca.n);
        float xv[MAXV], qv0[MAXV];
        for_n<MAXV>([&]<int U>() {
            const int i = l + WG * U;
            xv[U] = x[i];
            qv0[U] = qp0[i];
        });
        float tiv[NS - 1], tsv[NS - 1];
        for_n<NS - 1>([&]<int B>() {
            const size_t row = static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
            tiv[B] = ca.tinv[row];
            tsv[B] = ca.tsc[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(ca.qi0 + j)];
        });
        float acc = 0.0f;
        for_n<MAXV>([&]<int U>() { acc = ink::mac(acc, xv[U], xv[U]); });
        const float tot = fz::wg_sum_c<ops::OPS_WG>(it, acc, &slm[0], false);
        const float cis = 1.0f / sycl::sqrt(tot / static_cast<float>(ca.n) + 1e-6f);
        float dd = 0.0f;
        for_n<MAXV>([&]<int U>() { dd = ink::mac(dd, (xv[U] * cis), qv0[U]); });
        {
            const float v = sg_sum(sg, dd);
            if (sg.get_local_linear_id() == 0) slmq[sid] = v;
        }
        sycl::group_barrier(it.get_group());
        float csc = 0.0f;
        for (int i = 0; i < NSG; ++i) csc = csc + slmq[i];
        compute_softmax<mlo::DevOps, NS>(ca.n, cis, csc, tiv, tsv, iv, p);
    }

    // Phase 4: exact float4 reads + state-order MACs + direct float4 stores
    float sv[NC4][NS][4];
    for_n<NC4>([&]<int CC>() {
        if (!mlo::chunk_live(CC, l)) return;
        const size_t c4 = static_cast<size_t>(l + WG * CC);
        for_n<NS>([&]<int B>() { mlo::DevOps::ld4(sp.template st<B>() + ro, c4, sv[CC][B]); });
    });
    float *orow = ca.out + (static_cast<size_t>(j) * static_cast<size_t>(ca.ntok) + static_cast<size_t>(t)) *
                               static_cast<size_t>(ca.n);
    for_n<NC4>([&]<int CC>() {
        if (!mlo::chunk_live(CC, l)) return;
        float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for_n<NS>([&]<int B>() {
            for_n<4>([&]<int K>() { o4[K] = ink::mac(o4[K], (sv[CC][B][K] * iv[B]), p[B]); });
        });
        mlo::DevOps::st4(orow, static_cast<size_t>(l + WG * CC), o4);
    });
}

// Shared device body for KIND_NORM_RMS (0-ULP identical to mlo::MixLiveK<NS, KIND_NORM_RMS>, ZERO private stack!)
template <int NS>
[[gnu::always_inline]] inline void dev_body_norm(sycl::nd_item<1> it, const StatePack<NS> &sp, const CommonArgs &ca,
                                                 const NormPack &np, sycl::local_accessor<float, 1> slm,
                                                 sycl::local_accessor<float, 1> slmq) {
    const int g = static_cast<int>(it.get_group(0));
    const int l = static_cast<int>(it.get_local_id(0));
    const auto sg = it.get_sub_group();
    const int sid = static_cast<int>(sg.get_group_linear_id());
    const int t = g % ca.ntok;
    const int j = g / ca.ntok;
    const int at = ca.t0 + t;
    const size_t ro = static_cast<size_t>(at) * ca.ld;
    const float *w = sel3(j, np.w0, np.w1, np.w2);

    float wv[MAXV], ov[MAXV];
    {
        float xv[MAXV], iv[NS], p[NS];
        {
            const float *x = sp.template st<NS - 1>() + ro;
            const float *qp0 = ca.query + static_cast<size_t>(j) * static_cast<size_t>(ca.n);
            float qv0[MAXV];
            for_n<MAXV>([&]<int U>() {
                const int i = l + WG * U;
                xv[U] = x[i];
                qv0[U] = qp0[i];
                wv[U] = w ? w[i] : 0.0f;
            });
            float tiv[NS - 1], tsv[NS - 1];
            for_n<NS - 1>([&]<int B>() {
                const size_t row = static_cast<size_t>(sp.template slot<B>()) * static_cast<size_t>(ca.T) + static_cast<size_t>(at);
                tiv[B] = ca.tinv[row];
                tsv[B] = ca.tsc[row * static_cast<size_t>(ca.NQA) + static_cast<size_t>(ca.qi0 + j)];
            });
            float acc = 0.0f;
            for_n<MAXV>([&]<int U>() { acc = ink::mac(acc, xv[U], xv[U]); });
            const float tot = fz::wg_sum_c<ops::OPS_WG>(it, acc, &slm[0], false);
            const float cis = 1.0f / sycl::sqrt(tot / static_cast<float>(ca.n) + 1e-6f);
            float dd = 0.0f;
            for_n<MAXV>([&]<int U>() { dd = ink::mac(dd, (xv[U] * cis), qv0[U]); });
            {
                const float v = sg_sum(sg, dd);
                if (sg.get_local_linear_id() == 0) slmq[sid] = v;
            }
            sycl::group_barrier(it.get_group());
            float csc = 0.0f;
            for (int i = 0; i < NSG; ++i) csc = csc + slmq[i];
            compute_softmax<mlo::DevOps, NS>(ca.n, cis, csc, tiv, tsv, iv, p);
        }

        // Phase 4: scalar block reads + exact ascending state-order MACs (qv0/tiv/tsv already dead!)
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

    // Phase 5-6: optional raw out store + RMSNorm + y / yl / yp stores (bv/xv/iv/p all dead!)
    float ss = 0.0f;
    for_n<MAXV>([&]<int U>() {
        const int i = l + WG * U;
        if (ca.out) {
            ca.out[(static_cast<size_t>(j) * static_cast<size_t>(ca.ntok) + static_cast<size_t>(t)) *
                       static_cast<size_t>(ca.n) +
                   static_cast<size_t>(i)] = ov[U];
        }
        ss = ink::mac(ss, ov[U], ov[U]);
    });
    const float tot2 = fz::wg_sum_c<ops::OPS_WG>(it, ss, &slm[0], false);
    const float rs = 1.0f / sycl::sqrt(tot2 / static_cast<float>(ca.n) + np.eps);
    float *y_base = sel3(j, np.y0, np.y1, np.y2);
    float *yl_base = sel3(j, np.yl0, np.yl1, np.yl2);
    uint16_t *yp = sel3(j, np.yp0, np.yp1, np.yp2);
    float *yr = y_base ? y_base + static_cast<size_t>(t) * static_cast<size_t>(ca.n) : nullptr;
    float *ylr = yl_base ? yl_base + static_cast<size_t>(t) * xlane_floats(ca.n) : nullptr;
    for_n<MAXV>([&]<int U>() {
        const int i = l + WG * U;
        const float v = w ? (ov[U] * rs) * wv[U] : (ov[U] * rs);
        if (yr) yr[i] = v;
        if (ylr) ylr[xlane_at(i)] = v;
        if (yp) split3_store(v, yp + i, static_cast<size_t>(ca.n));
    });
}

// Kernel family MixLiveNoPrivK<NS, KIND, HAS_WARM> (specialized so HAS_WARM=false has ZERO warm args,
// and KIND_OUT has ZERO norm args!). Every specialization requests grf_size<128> & sub_group_size<16>.
template <int NS, int KIND, bool HAS_WARM>
struct MixLiveNoPrivK;

// 1. KIND_OUT, HAS_WARM = false (hot path for M=2..8 and non-warm M=1 mix_out)
template <int NS>
struct MixLiveNoPrivK<NS, KIND_OUT, false> {
    StatePack<NS> sp;
    CommonArgs ca;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const { dev_body_out<NS>(it, sp, ca, slm, slmq); }
};

// 2. KIND_OUT, HAS_WARM = true (warm-carrying M=1 mix_out)
template <int NS>
struct MixLiveNoPrivK<NS, KIND_OUT, true> {
    StatePack<NS> sp;
    CommonArgs ca;
    WarmPack wp;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= wp.nA) {
            const int l = static_cast<int>(it.get_local_id(0));
            warm_part_nopriv(wp, static_cast<size_t>(g - wp.nA) * ops::OPS_WG + static_cast<size_t>(l),
                             static_cast<size_t>(wp.nW) * ops::OPS_WG);
            return;
        }
        dev_body_out<NS>(it, sp, ca, slm, slmq);
    }
};

// 3. KIND_NORM_RMS, HAS_WARM = false (hot path for M=2..8 and non-warm M=1 mix_norm)
template <int NS>
struct MixLiveNoPrivK<NS, KIND_NORM_RMS, false> {
    StatePack<NS> sp;
    CommonArgs ca;
    NormPack np;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const { dev_body_norm<NS>(it, sp, ca, np, slm, slmq); }
};

// 4. KIND_NORM_RMS, HAS_WARM = true (warm-carrying M=1 mix_norm)
template <int NS>
struct MixLiveNoPrivK<NS, KIND_NORM_RMS, true> {
    StatePack<NS> sp;
    CommonArgs ca;
    NormPack np;
    WarmPack wp;
    sycl::local_accessor<float, 1> slm;
    sycl::local_accessor<float, 1> slmq;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<LN>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        if (g >= wp.nA) {
            const int l = static_cast<int>(it.get_local_id(0));
            warm_part_nopriv(wp, static_cast<size_t>(g - wp.nA) * ops::OPS_WG + static_cast<size_t>(l),
                             static_cast<size_t>(wp.nW) * ops::OPS_WG);
            return;
        }
        dev_body_norm<NS>(it, sp, ca, np, slm, slmq);
    }
};

// ---- Launchers -------------------------------------------------------------------------------------------------

template <int NS, int KIND>
inline sycl::event launch_ns_kind(sycl::queue &q, const Call &c, const LiveGrid &gr, const fz::Warm &wm) {
    static_assert(NS >= NS_MIN && NS <= NS_MAX && (KIND == KIND_OUT || KIND == KIND_NORM_RMS));
    const StatePack<NS> sp = StatePack<NS>::from(c);
    const CommonArgs ca = CommonArgs::from(c);
    if (gr.nW == 0) {
        return q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float, 1> slm(NSG, h);
            sycl::local_accessor<float, 1> slmq(NSG, h);
            if constexpr (KIND == KIND_OUT) {
                h.parallel_for(ops::rows_range(gr.nA), MixLiveNoPrivK<NS, KIND_OUT, false>{sp, ca, slm, slmq});
            } else {
                const NormPack np = NormPack::from(c);
                h.parallel_for(ops::rows_range(gr.nA), MixLiveNoPrivK<NS, KIND_NORM_RMS, false>{sp, ca, np, slm, slmq});
            }
        });
    }
    const WarmPack wp = WarmPack::from(gr, wm);
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(NSG, h);
        sycl::local_accessor<float, 1> slmq(NSG, h);
        if constexpr (KIND == KIND_OUT) {
            h.parallel_for(ops::rows_range(gr.nA + gr.nW), MixLiveNoPrivK<NS, KIND_OUT, true>{sp, ca, wp, slm, slmq});
        } else {
            const NormPack np = NormPack::from(c);
            h.parallel_for(ops::rows_range(gr.nA + gr.nW), MixLiveNoPrivK<NS, KIND_NORM_RMS, true>{sp, ca, np, wp, slm, slmq});
        }
    });
}

template <int NS>
inline sycl::event launch_ns(sycl::queue &q, int kind, const Call &c, const LiveGrid &gr, const fz::Warm &wm) {
    if (kind == KIND_OUT) return launch_ns_kind<NS, KIND_OUT>(q, c, gr, wm);
    if (kind == KIND_NORM_RMS) return launch_ns_kind<NS, KIND_NORM_RMS>(q, c, gr, wm);
    return mlo::live_launch<NS, KIND_NORM_V4>(q, c, gr, wm);
}

// Drop-in zero-private-stack replacement for mlo::mix_live (identical admission & fallback contract).
inline sycl::event mix_live_nopriv(sycl::queue &q, int arm, const fz::MixF &a, int slot_cap, size_t ld, float *out,
                                   const fz::NormOut *nop, float eps, int n, int ntok, const fz::Warm &wm = {},
                                   int fast = -1, MixLivePath *path = nullptr) {
    const LiveDesc d = mlo::live_desc(arm, a, slot_cap, ld, out, nop, n, ntok, wm);
    const MixLivePath p = mlo::live_admit(d, path);
    if (!p.live) return fz::mix_fused(q, a, ld, out, nop, eps, n, ntok, wm, fast);
    const Call c = mlo::live_call(a, ld, out, nop, eps, n, ntok);
    const LiveGrid gr = mlo::live_grid(d);
    switch (d.ns) {
    case 2: return launch_ns<2>(q, p.kind, c, gr, wm);
    case 3: return launch_ns<3>(q, p.kind, c, gr, wm);
    case 4: return launch_ns<4>(q, p.kind, c, gr, wm);
    default: return launch_ns<5>(q, p.kind, c, gr, wm);
    }
}

#endif // INK_MIXNP_HOST_ONLY

} // namespace ink::mixnp

#undef INK_MIXNP_UNROLL
