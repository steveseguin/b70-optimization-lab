#pragma once
// xmx_q_wide_direct.hpp: Mega-Win #62 Track B Lever #2a (#62B-2a) — Direct-B Wide XQ MoE Kernels
// for Layers 20-23 (Q5_K, Q4_K, IQ4_XS gate|up; Q5_0, IQ4_NL down; namespace ink::xqwd).
//
// Exact direct-B upgrade of incumbent xqw::XSmallQWide (keeping NB=1 = 144 SGs/chunk, PB=2 2-block weight
// lookahead, and the proven SLM pair table lt[Lut<F>::N], while replacing bits16 + joint_matrix_apply B-fill +
// joint_matrix_mad + joint_matrix_apply scale/fold with):
//   - Win #29 direct-B packed BF16-pair words (8 LUT uint32 reads -> xqwd_int8 directly, zero unpack/jm_apply)
//   - Direct SG16 BF16 DPAS builtins (dpas_m<M> for M in {1, 2, 4, 8})
//   - Win #29 ALD=5 one-pass-ahead us4 A block reads for M=1 (3 reads per 2 blocks = 4 steps)
//   - V3 COMB_ABR3 hybrid A loads for M>=2 (load_a_rows<2> for M=2; load_a_jm<M> for M=4, 8)
//   - Direct register scatter on MODE == 1 (down: 0 st SLM, 0 epilogue barrier!)
//   - Compact 1 KiB st SLM on MODE == 0 (gate|up: 2 * 8 * 16 floats, matching XSmallQWide)
//   - grf_size<128>, sub_group_size<16>, 0 B private memory, 0 B spill across all 5 formats.
//
// Exact 0-ULP contract (bit-identical to xqw::XSmallQWide / xq::XFullQ in BOTH FMA and -DINK_NO_FMA builds):
//   - Per 32-element block b: ONE DPAS chain from +0.0f across h=0..1, input parts 0, 1, 2 (6 DPAS/block).
//   - Block scale & Q4_K/Q5_K compensated X sum: gs = sycl::fma(s, c, gs), then gs = sycl::fma(nm, X[tok[r]*nb + b], gs).
//   - Group fold at (b & 7) == 7 || b == nb - 1: tot += gs; gs = +0.0f.
//   - Epilogue: MODE 0 xm::act(gate, up, es, sc, beta, lb) -> split3_store to Hp (padded tails = +0 BF16);
//               MODE 1 direct scatter Y[slots[s0 + r] * ldy + row] = tot.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "moe_wide_plan.hpp"

#ifndef INK_XQWD_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/address_cast.hpp>
#include "xmx_q.hpp"

typedef int xqwd_int8 __attribute__((ext_vector_type(8)));
typedef unsigned short xqwd_us4 __attribute__((ext_vector_type(4)));
typedef short xqwd_short2 __attribute__((ext_vector_type(2)));
typedef short xqwd_short4 __attribute__((ext_vector_type(4)));
typedef short xqwd_short8 __attribute__((ext_vector_type(8)));
typedef float xqwd_float2 __attribute__((ext_vector_type(2)));
typedef float xqwd_float4 __attribute__((ext_vector_type(4)));
typedef float xqwd_float8 __attribute__((ext_vector_type(8)));
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL float intel_sub_group_bf16_bf16_matrix_mad_k16(short a, xqwd_int8 b, float acc);
SYCL_EXTERNAL xqwd_float2 intel_sub_group_bf16_bf16_matrix_mad_k16(xqwd_short2 a, xqwd_int8 b, xqwd_float2 acc);
SYCL_EXTERNAL xqwd_float4 intel_sub_group_bf16_bf16_matrix_mad_k16(xqwd_short4 a, xqwd_int8 b, xqwd_float4 acc);
SYCL_EXTERNAL xqwd_float8 intel_sub_group_bf16_bf16_matrix_mad_k16(xqwd_short8 a, xqwd_int8 b, xqwd_float8 acc);
#endif
#endif

namespace ink::xqwd {

inline constexpr size_t a4_off(int b0, int q, size_t pp) noexcept {
    return static_cast<size_t>(q) * pp + static_cast<size_t>(b0) * 32u;
}
inline constexpr int a4_elem(int i, int h) noexcept { return 2 * i + h; }
inline constexpr bool fold_after(int b, int nb) noexcept { return (b & 7) == 7 || b == nb - 1; }
inline bool a4_ok(const void *P, size_t pp, int cols) noexcept {
    return P != nullptr && (reinterpret_cast<uintptr_t>(P) & 15u) == 0 && pp % 8 == 0 && cols > 0 && cols % 64 == 0;
}

#ifndef INK_XQWD_HOST_ONLY

namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf = sycl::ext::oneapi::bfloat16;

template <int M> struct AType;
template <> struct AType<1> { using T = short; };
template <> struct AType<2> { using T = xqwd_short2; };
template <> struct AType<4> { using T = xqwd_short4; };
template <> struct AType<8> { using T = xqwd_short8; };
template <int M> struct FType;
template <> struct FType<1> { using T = float; };
template <> struct FType<2> { using T = xqwd_float2; };
template <> struct FType<4> { using T = xqwd_float4; };
template <> struct FType<8> { using T = xqwd_float8; };
template <int M> using AVec = typename AType<M>::T;
template <int M> using FVec = typename FType<M>::T;

template <int M, class V> inline auto get_elem(const V &v, int r) {
    if constexpr (M == 1) return v;
    else return v[r];
}
template <int M, class V, class X> inline void set_elem(V &v, int r, X x) {
    if constexpr (M == 1) v = x;
    else v[r] = x;
}
template <int M> inline FVec<M> zero_acc() {
    FVec<M> v{};
#pragma unroll
    for (int r = 0; r < M; ++r) set_elem<M>(v, r, 0.0f);
    return v;
}

template <int M> inline FVec<M> dpas_m(AVec<M> a, xqwd_int8 b, FVec<M> acc) {
#ifdef __SYCL_DEVICE_ONLY__
    return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
#else
    (void)a; (void)b;
    return acc;
#endif
}

struct A4 { uint16_t e[4]; };
inline A4 load_a4(const uint16_t *p) {
    A4 r;
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(p);
    const xqwd_us4 v = __spirv_SubgroupBlockReadINTEL<xqwd_us4>(mp.get_decorated());
#pragma unroll
    for (int e = 0; e < 4; ++e) r.e[e] = static_cast<uint16_t>(v[e]);
#else
    for (int e = 0; e < 4; ++e) r.e[e] = p[16 * e];
#endif
    return r;
}

inline short block_a(const uint16_t *p) {
#ifdef __SYCL_DEVICE_ONLY__
    const auto mp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(p);
    return static_cast<short>(__spirv_SubgroupBlockReadINTEL<uint16_t>(mp.get_decorated()));
#else
    return static_cast<short>(p[0]);
#endif
}

template <int M> inline AVec<M> load_a_rows(const uint16_t *p, int cols) {
    AVec<M> a{};
#pragma unroll
    for (int r = 0; r < M; ++r) set_elem<M>(a, r, block_a(p + static_cast<size_t>(r) * cols));
    return a;
}

template <int M> inline AVec<M> load_a_jm(sycl::sub_group sg, const uint16_t *p, int cols) {
    if constexpr (M == 1) {
        return block_a(p);
    } else {
        using JA = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, M, 16, jm::layout::row_major>;
        JA x;
        jm::joint_matrix_load(sg, x,
                              sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                  reinterpret_cast<const bf *>(p)),
                              cols);
        short t[M] = {};
        int e = 0;
        jm::joint_matrix_apply(sg, x, [&](bf &y) {
            if (e < M) t[e] = sycl::bit_cast<short>(y);
            ++e;
        });
        AVec<M> a{};
#pragma unroll
        for (int r = 0; r < M; ++r) set_elem<M>(a, r, t[r]);
        return a;
    }
}

// Direct packed BF16-pair B operand (8 uint32 words = xqwd_int8) from SLM pair table (0 B private memory).
template <int F>
inline xqwd_int8 b_words_lut(const xq::QRaw &r, int st, const uint32_t *lut) {
    const uint32_t lo = r.c[2 * st];
    const uint32_t hi = r.c[2 * st + 1];
    const uint32_t h16 = r.hb >> (16 * st);
    xqwd_int8 b;
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = static_cast<int>(xq::pair_of<F>(lo, hi, h16, j, lut));
    return b;
}

template <int F, int MODE, int PB = 2, int SRF = 4, int GRF = 128>
struct XSmallQWideD {
    static_assert(MODE == 0 || MODE == 1, "xqwd::XSmallQWideD: MODE 0 (gate|up) or 1 (down)");
    static_assert(PB == 2, "xqwd::XSmallQWideD: PB=2 for ALD=5 us4 lookahead");
    using LF = xq::Lay<F>;

    const uint8_t *W;
    size_t estride;
    int cols;
    int nff;
    MoeGroups g;
    xw::Plan w;
    const uint16_t *P;
    size_t pp;
    const float *X;
    int xdiv;
    xm::ActOp op;
    uint16_t *Hp;
    size_t hpp;
    float *Y;
    int ldy;
    sycl::local_accessor<float, 1> st;   // MODE 0: 2 * 8 * 16 floats (1 KiB); MODE 1: 1 float (unused)
    sycl::local_accessor<uint32_t, 1> lt; // Lut<F>::N pair table (1 KiB / 4 KiB)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    template <int M>
    FVec<M> body(sycl::sub_group sg, int ln, const uint8_t *wb, int p0, int s0, int cnt) const {
        constexpr bool USE_JM_A = (M >= 4);
        const int nb = cols / 32;
        const uint16_t *pa = P + static_cast<size_t>(p0) * cols;
        const uint32_t *lut = &lt[0];

        int tok[M];
#pragma unroll
        for (int q = 0; q < M; ++q)
            tok[q] = (!LF::KQ || MODE == 1) ? 0 : g.slots[s0 + sycl::min(q, cnt - 1)] / xdiv;

        xq::QRaw r[PB];
#pragma unroll
        for (int i = 0; i < PB; ++i)
            r[i] = xq::fetch<F>(wb + LF::unit(i), LF::GD ? (wb + LF::garea(i)) : nullptr, ln);

        FVec<M> tot = zero_acc<M>();
        FVec<M> gs = zero_acc<M>();

        [[maybe_unused]] A4 an[3];
        if constexpr (M == 1) {
#pragma unroll
            for (int q = 0; q < 3; ++q) an[q] = load_a4(pa + a4_off(0, q, pp));
        }

        for (int b0 = 0; b0 < nb; b0 += PB) {
            [[maybe_unused]] A4 au[3];
            if constexpr (M == 1) {
#pragma unroll
                for (int q = 0; q < 3; ++q) au[q] = an[q];
            }
            xq::QRaw n[PB];
#pragma unroll
            for (int i = 0; i < PB; ++i) {
                const int bn = sycl::min(b0 + PB + i, nb - 1);
                n[i] = xq::fetch<F>(wb + LF::unit(bn), LF::GD ? (wb + LF::garea(bn)) : nullptr, ln);
            }
            if constexpr (M == 1) {
                const int b1 = sycl::min(b0 + PB, nb - PB);
#pragma unroll
                for (int q = 0; q < 3; ++q) an[q] = load_a4(pa + a4_off(b1, q, pp));
            }
#pragma unroll
            for (int i = 0; i < PB; ++i) {
                const int b = b0 + i;
                float s_v, nm_v;
                xq::scale<F>(r[i], s_v, nm_v);
                FVec<M> c = zero_acc<M>();
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const xqwd_int8 bw = b_words_lut<F>(r[i], h, lut);
                    if constexpr (M == 1) {
                        const int ae = a4_elem(i, h);
                        const short x0 = static_cast<short>(au[0].e[ae]);
                        const short x1 = static_cast<short>(au[1].e[ae]);
                        const short x2 = static_cast<short>(au[2].e[ae]);
                        c = dpas_m<1>(x0, bw, c);
                        c = dpas_m<1>(x1, bw, c);
                        c = dpas_m<1>(x2, bw, c);
                    } else {
                        const uint16_t *pk = pa + static_cast<size_t>(2 * b + h) * 16;
                        const AVec<M> x0 = USE_JM_A ? load_a_jm<M>(sg, pk, cols) : load_a_rows<M>(pk, cols);
                        const AVec<M> x1 = USE_JM_A ? load_a_jm<M>(sg, pk + pp, cols) : load_a_rows<M>(pk + pp, cols);
                        const AVec<M> x2 = USE_JM_A ? load_a_jm<M>(sg, pk + 2 * pp, cols) : load_a_rows<M>(pk + 2 * pp, cols);
                        c = dpas_m<M>(x0, bw, c);
                        c = dpas_m<M>(x1, bw, c);
                        c = dpas_m<M>(x2, bw, c);
                    }
                }
#pragma unroll
                for (int q = 0; q < M; ++q)
                    set_elem<M>(gs, q, sycl::fma(s_v, get_elem<M>(c, q), get_elem<M>(gs, q)));
                if constexpr (LF::KQ && MODE != 1) {
#pragma unroll
                    for (int q = 0; q < M; ++q)
                        set_elem<M>(gs, q, sycl::fma(nm_v, X[static_cast<size_t>(tok[q]) * nb + b], get_elem<M>(gs, q)));
                }
                if (fold_after(b, nb)) {
#pragma unroll
                    for (int q = 0; q < M; ++q) {
                        set_elem<M>(tot, q, get_elem<M>(tot, q) + get_elem<M>(gs, q));
                        set_elem<M>(gs, q, 0.0f);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < PB; ++i) r[i] = n[i];
        }
        return tot;
    }

    template <int M>
    void store_or_scatter(int sgi, int ln, int blk, int s0, int cnt, const FVec<M> &tot) const {
        if constexpr (MODE == 0) {
            float *dst = &st[0] + static_cast<size_t>(sgi) * xw::CH * 16 + ln;
#pragma unroll
            for (int q = 0; q < M; ++q) dst[q * 16] = get_elem<M>(tot, q);
        } else {
            const int row = blk * 16 + ln;
#pragma unroll
            for (int q = 0; q < M; ++q)
                if (q < cnt) Y[static_cast<size_t>(g.slots[s0 + q]) * ldy + row] = get_elem<M>(tot, q);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_group(0));
        if (t >= w.count[xw::C_CHUNKS]) return;
        const auto sg = it.get_sub_group();
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int ln = static_cast<int>(sg.get_local_linear_id());
        const int gi = static_cast<int>(it.get_group(1));
        const int cnt = w.cn[t];
        const int s0 = w.cs0[t];
        const int p0 = w.cp0[t];
        const int e = w.cexp[t];
        const int blk = (MODE != 1) ? (sgi * (nff / 16) + gi) : (gi * SRF + sgi);
        const uint8_t *wb = W + static_cast<size_t>(e) * estride + static_cast<size_t>(blk) * LF::rb16(cols);

        {
            const int lid = static_cast<int>(it.get_local_linear_id());
            const int nl = static_cast<int>(it.get_local_range(1));
            for (int i = lid; i < xq::Lut<F>::N; i += nl) lt[i] = xq::lut_pair<F>(i);
            sycl::group_barrier(it.get_group());
        }

        if (cnt <= 1) store_or_scatter<1>(sgi, ln, blk, s0, cnt, body<1>(sg, ln, wb, p0, s0, cnt));
        else if (cnt <= 2) store_or_scatter<2>(sgi, ln, blk, s0, cnt, body<2>(sg, ln, wb, p0, s0, cnt));
        else if (cnt <= 4) store_or_scatter<4>(sgi, ln, blk, s0, cnt, body<4>(sg, ln, wb, p0, s0, cnt));
        else store_or_scatter<8>(sgi, ln, blk, s0, cnt, body<8>(sg, ln, wb, p0, s0, cnt));

        if constexpr (MODE == 0) {
            sycl::group_barrier(it.get_group());
            const float *sp = &st[0];
            const int lid = static_cast<int>(it.get_local_linear_id());
            const int m = xw::body_rows(cnt);
            const bool sc = op.escale != nullptr;
            const float es = sc ? op.escale[e] : 1.0f;
            for (int id = lid; id < m * 16; id += 32) {
                const int r = id / 16, c = id % 16;
                uint16_t *o = Hp + static_cast<size_t>(p0 + r) * nff + gi * 16 + c;
                if (r < cnt)
                    split3_store(xm::act(sp[r * 16 + c], sp[xw::CH * 16 + r * 16 + c], es, sc, op.beta, op.lb), o, hpp);
                else {
                    o[0] = 0;
                    o[hpp] = 0;
                    o[2 * hpp] = 0;
                }
            }
        }
    }
};

template <int F, int MODE, int PB = 2, int SRF = 4, int GRF = 128>
inline sycl::event small_q_wide_direct_f(sycl::queue &q, const uint8_t *W, size_t estride, int cols, int nff, int rows,
                                         MoeGroups g, xw::Plan w, int chmax, int prs, const uint16_t *P, size_t pp,
                                         const float *X, int xdiv, xm::ActOp op, uint16_t *Hp, size_t hpp, float *Y, int ldy) {
    static_assert(MODE == 0 || MODE == 1, "xqwd::small_q_wide_direct_f: MODE 0 or 1");
    if (nff <= 0 || nff > std::numeric_limits<int>::max() / 2) throw std::runtime_error("xqwd: nff");
    const int gate_rows = 2 * nff;
    if (!W || !P || cols <= 0 || cols % 64 || (cols / 32) % PB || nff % 16 || rows <= 0 || chmax <= 0 || prs <= 0 ||
        (MODE == 0 && (cols % 256 || rows != gate_rows)) || (MODE == 1 && ((rows / 16) % SRF || rows % 64)) ||
        pp < static_cast<size_t>(prs) * cols || !a4_ok(P, pp, cols) ||
        (MODE == 0 && xq::Lay<F>::KQ && (!X || xdiv <= 0)) ||
        (MODE == 0 && (!Hp || hpp < static_cast<size_t>(prs) * nff)) ||
        (MODE == 1 && (!Y || ldy < rows)))
        throw std::runtime_error("xqwd::small_q_wide_direct_f: invalid shape, alignment, or buffer");

    const int sgw = (MODE != 1) ? 2 : SRF;
    const int ngr = (MODE != 1) ? (nff / 16) : (rows / 16 / SRF);
    const size_t st_elems = (MODE != 1) ? (static_cast<size_t>(sgw) * xw::CH * 16) : 1u;
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> st(st_elems, h);
        sycl::local_accessor<uint32_t, 1> lt(xq::Lut<F>::N, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(chmax), static_cast<size_t>(ngr) * sgw * 16),
                                         sycl::range<2>(1, static_cast<size_t>(sgw) * 16)),
                       XSmallQWideD<F, MODE, PB, SRF, GRF>{W, estride, cols, nff, g, w, P, pp, X, xdiv, op, Hp, hpp, Y, ldy, st, lt});
    });
}

template <int MODE>
inline sycl::event small_q_wide_direct(sycl::queue &q, int f, const uint8_t *W, size_t estride, int cols, int nff, int rows,
                                       MoeGroups g, xw::Plan w, int chmax, int prs, const uint16_t *P, size_t pp,
                                       const float *X, int xdiv, xm::ActOp op, uint16_t *Hp, size_t hpp, float *Y, int ldy) {
    if constexpr (MODE == 1) {
        if (f == xq::F_Q5_0) return small_q_wide_direct_f<xq::F_Q5_0, 1>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_IQ4_NL) return small_q_wide_direct_f<xq::F_IQ4_NL, 1>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
    } else {
        if (f == xq::F_Q5_K) return small_q_wide_direct_f<xq::F_Q5_K, 0>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_Q4_K) return small_q_wide_direct_f<xq::F_Q4_K, 0>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
        if (f == xq::F_IQ4_XS) return small_q_wide_direct_f<xq::F_IQ4_XS, 0>(q, W, estride, cols, nff, rows, g, w, chmax, prs, P, pp, X, xdiv, op, Hp, hpp, Y, ldy);
    }
    throw std::runtime_error("xqwd::small_q_wide_direct: unsupported format");
}

#endif // !INK_XQWD_HOST_ONLY
} // namespace ink::xqwd
