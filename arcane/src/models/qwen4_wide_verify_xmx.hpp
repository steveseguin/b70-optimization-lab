#pragma once
// Wave-40 A: FP16 / BF16x2 DPAS projections of a multi-slot verify step (VerifyScope), for its 9..64 rows. They replace the FP32
// kernels of qwen4_wide_verify_{fast,xb,p3}.hpp in Balanced and Speed:
//   HcDownVerify, HcUpMeanVerify      hyper-connection down / inject and up + gate + mean      Q8_0_P
//   DenseVerify                       GDN Q/K/V/Z and out, QSA Q/K/V and gate + out            XeBit4, Q8_0_P
//   ShexpGateUpVerify, *ShexpDown*    shared expert                                            XeBit4, Q8_0_P
//   RouterVerify                      expert logits                                            BF16
// A row does not have the bits of a serial M = 1 step: never in Lossless. Its bits do not depend on the other rows. They depend
// on M only where the split of K does (XeBit4 at K = 2048: M <= 32 or more). Finite activations saturate to FP16; Inf and NaN stay.
// The caller checks shapes, 64-byte alignment, one card and the queue order. Rollback: B70_QWEN4_WIDE_VERIFY_XMX=0, or
// B70_QWEN4_WIDE_VERIFY_{HC,XB,Q8,ROUTER}_XMX=0 for one group.
#include "platform.hpp"
#include "qwen4_wide_fast.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>

namespace b70::qwen4_wvxmx {

inline constexpr int kMinRows = 9, kMaxRows = 64;

inline bool base_enabled() {
#ifndef B70_XE_LPG
    static const bool on = ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_XMX", true) && ::b70::env_flag("B70_XMX_PREFILL", true) &&
                           ::b70::env_flag("B70_ESIMD_XMX", true) && ::b70::env_flag("B70_ESIMD_DECODE", true);
    return on;
#else
    return false;
#endif
}
inline bool hc_enabled() {
    static const bool on = base_enabled() && ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_HC_XMX", true);
    return on;
}
inline bool xb_enabled() {
    static const bool on = base_enabled() && ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_XB_XMX", true);
    return on;
}
inline bool q8_enabled() {
    static const bool on = base_enabled() && ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_Q8_XMX", true);
    return on;
}
inline bool router_enabled() {
    static const bool on = base_enabled() && ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_ROUTER_XMX", true);
    return on;
}

#ifndef B70_XE_LPG

namespace xw  = ::b70::qwen4_wide::xmx_wide;
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
using hf = sycl::half;
using bf = sycl::ext::oneapi::bfloat16;
using xw::Grf128;
using xw::Q8W;
using xw::XbW;

// FP32 -> FP16. Finite values saturate at +-65504; Inf and NaN stay.
template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<hf, N> to_half_keep_nf(es::simd<float, N> v) {
    es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, N> a = u & 0x7fffffffu, top = (u & 0x80000000u) | 0x477fe000u;
    u.merge(top, (a > 0x477fe000u) & (a < 0x7f800000u));
    return es::simd<hf, N>(u.template bit_cast_view<float>());
}

// ---------------------------------------------------------------------------------------------------------------------------
// Activations to FP16
// ---------------------------------------------------------------------------------------------------------------------------

// p [M][K] = FP16(x). K is a multiple of 256.
struct PackF16KeepNf : Grf128 {
    const float* x; hf* p;
    PackF16KeepNf(const float* x_, hf* p_) : x(x_), p(p_) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t at = it.get_global_id(0) * 256;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            es::block_store<hf, 64>(p + at + i * 64, to_half_keep_nf<64>(es::block_load<float, 64>(x + at + i * 64, al)), al);
    }
};
inline void launch_pack(sycl::queue& q, const float* x, hf* p, int M, int K) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M) * K / 256, 8), PackF16KeepNf(x, p)));
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 128> load_gated(const float* x, const float* gate, size_t at) {
    constexpr auto al = es::properties{es::alignment<64>};
    const es::simd<float, 128> v = es::block_load<float, 128>(x + at, al), g = es::block_load<float, 128>(gate + at, al);
    return v * es::simd<float, 128>(1.0f / es::simd<float, 128>(1.0f + es::exp(es::simd<float, 128>(-g))));
}

// p [M][K] = FP16(x * sigmoid(gate)). K is a multiple of 128.
struct GatePackF16KeepNf : Grf128 {
    const float *x, *gate; hf* p;
    GatePackF16KeepNf(const float* x_, const float* g, hf* p_) : x(x_), gate(g), p(p_) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t at = it.get_global_id(0) * 128;
        es::block_store<hf, 128>(p + at, to_half_keep_nf<128>(load_gated(x, gate, at)), es::properties{es::alignment<64>});
    }
};
inline void launch_gate_pack(sycl::queue& q, const float* x, const float* gate, hf* p, int M, int K) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M) * K / 128, 16), GatePackF16KeepNf(x, gate, p)));
}

// p [mpad][K] = FP16(FWHT-128(signs * v)), v = x or x * sigmoid(gate), and zero in the rows from M. signs: the K signs of
// the weight's columns (the caller adds had_k_off). K is a multiple of 2048.
template <bool GATE>
struct FwhtPackKeepNf : Grf128 {
    const float *x, *gate; const int8_t* signs; hf* p; int M, K;
    FwhtPackKeepNf(const float* x_, const float* g, const int8_t* s, hf* p_, int m, int k) : x(x_), gate(g), signs(s), p(p_), M(m), K(k) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = static_cast<int>(it.get_global_id(0)), row = id / (K / 128), k0 = id % (K / 128) * 128;
        const size_t at = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(k0);
        if (row >= M) {
            es::block_store<hf, 128>(p + at, es::simd<hf, 128>(hf(0.0f)), al);
            return;
        }
        es::simd<float, 128> v;
        if constexpr (GATE) v = load_gated(x, gate, at);
        else                v = es::block_load<float, 128>(x + at, al);
        ::b70::detail::fwht_inplace_esimd<128>(v, es::block_load<int8_t, 128>(signs + k0, es::properties{es::alignment<4>}));
        es::block_store<hf, 128>(p + at, to_half_keep_nf<128>(v), al);
    }
};
using FwhtPackF16KeepNf = FwhtPackKeepNf<false>;
using MulSigmoidGateFwhtF16KeepNf = FwhtPackKeepNf<true>;
inline void launch_fwht_pack(sycl::queue& q, const float* x, const int8_t* signs, hf* p, int M, int mpad, int K) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(mpad) * K / 128, 16), FwhtPackF16KeepNf(x, nullptr, signs, p, M, K)));
}
inline void launch_gate_fwht_pack(sycl::queue& q, const float* x, const float* gate, const int8_t* signs, hf* p, int M, int mpad, int K) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(mpad) * K / 128, 16), MulSigmoidGateFwhtF16KeepNf(x, gate, signs, p, M, K)));
}

// ---------------------------------------------------------------------------------------------------------------------------
// Hyper-connections, both models
// ---------------------------------------------------------------------------------------------------------------------------

// v = Xn . down^T / 4: lo [M][256] = SiLU(v), up = FP16(lo), and with inject [M][4] the four rows after them. down: Q8_0_P
// [260 with inject, else 256][8192]. A group is 16 outputs x 16 rows, 16 splits of K.
struct HcDownVerify : Grf128 {
    const uint8_t* w; const hf* p; float *lo, *inject; hf* up; int rows;
    HcDownVerify(const uint8_t* w_, const hf* p_, float* l, float* j, hf* u, int m) : w(w_), p(p_), lo(l), inject(j), up(u), rows(m) {}
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int K = 8192, MT = 2, S = 16, C = K / S;
        es::slm_init<S * MT * 512>();
        const int col = static_cast<int>(it.get_group(0)) * 16, t = static_cast<int>(it.get_local_id(0));
        const int base = static_cast<int>(it.get_group(1)) * MT * 8;
        es::simd<float, 128> acc[MT];
        xw::q8_acc<MT, K, C>(acc, Q8W{w, inject ? 260 : 256, 0}, xw::ActF16{p, rows, K}, col, t * C, base);
        xw::slm_put<S, MT>(acc, t);
        es::barrier();
        const int row = base + t;
        if (row >= rows) return;
        es::simd<float, 16> v = xw::slm_sum<S>(t) * 0.25f;
        if (col < 256) {
            const es::simd<float, 16> y = v / es::simd<float, 16>(1.0f + es::exp(es::simd<float, 16>(-v)));
            es::block_store<float, 16>(lo + row * 256 + col, y, es::properties{es::alignment<64>});
            es::block_store<hf, 16>(up + row * 256 + col, to_half_keep_nf<16>(y), es::properties{es::alignment<32>});
        } else {
            es::block_store<float, 4>(inject + row * 4, v.template select<4, 1>(0), es::properties{es::alignment<16>});
        }
    }
};
// p [M][8192] = FP16(Xn). up: [M][256] FP16 for launch_hc_up. inject may be null.
inline void launch_hc_down(sycl::queue& q, const uint8_t* w, const hf* p, float* lo, float* inject, hf* up, int M) {
    prof_emit(q.parallel_for(sycl::nd_range<2>({size_t((inject ? 17 : 16) * 16), size_t((M + 15) / 16)}, {16, 1}), HcDownVerify(w, p, lo, inject, up, M)));
}

// acc[i] = lo [rows][256] . w^T for the 16 rows of a Q8_0_P [n][256] weight from r, activation rows from m0 + i * 8.
template <int MT>
SYCL_ESIMD_FUNCTION inline void sum_k256(es::simd<float, 128> (&acc)[MT], const uint8_t* w, int n, const hf* lo, int rows, int r, int m0) {
    constexpr int K = 256;
    // Eight scales per row: too narrow for a 2D surface, but the 16 rows are contiguous.
    es::simd<uint32_t, 64> d = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w + size_t(n) * K + size_t(r) * (K / 16)), es::properties{es::alignment<64>});
    #pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
    for (int b = 0; b < K / 32; ++b) {
        es::simd<uint32_t, 128> v = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(reinterpret_cast<const uint32_t*>(w), K - 1, n - 1, K - 1, b * 8, r);
        const es::simd<uint32_t, 16> dp = d.template select<16, 4>(b >> 1);
        es::simd<uint16_t, 16> d16 = (dp >> ((b & 1) * 16)) & 0xFFFFu;
        const es::simd<hf, 16> scale = d16.template bit_cast_view<hf>();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            es::simd<hf, 128> a[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i) a[i] = xw::ActF16{lo, rows, K}(b * 32 + h * 16, m0 + i * 8);
            const es::simd<hf, 256> bv = xw::q8p_vnni(v.template select<64, 1>(h * 64), scale);
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, a[i]);
        }
    }
}

// cur [M][2048] = mean over the four streams of Xn * sigmoid(lo . up^T), up: Q8_0_P [8192][256]. out (optional) is its FP16 copy:
// FWHT: signed FWHT-128, [mpad][2048] with zero rows from M. Otherwise as it is, [M][2048].
// A group is 128 outputs x MT * 8 rows, 4 streams x 8 tiles of 16 columns.
template <int MT, bool FWHT>
struct HcUpMeanVerify : Grf128 {
    const uint8_t* w; const hf* lo; const float* xn; const int8_t* signs; float* cur; hf* out; int rows, mpad;
    HcUpMeanVerify(const uint8_t* w_, const hf* l, const float* x, const int8_t* s, float* c, hf* o, int m, int mp)
        : w(w_), lo(l), xn(x), signs(s), cur(c), out(o), rows(m), mpad(mp) {}
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int E = 2048, N = 8192, R = MT * 8;
        constexpr auto al = es::properties{es::alignment<64>};
        es::slm_init<32 * MT * 512>();
        const int base = static_cast<int>(it.get_group(0)) * 128, t = static_cast<int>(it.get_local_id(0));
        const int m0 = static_cast<int>(it.get_group(1)) * R, s = t >> 3, c = (t & 7) * 16, n = s * E + base + c;
        es::simd<float, 128> acc[MT];
        sum_k256<MT>(acc, w, N, lo, rows, n, m0);
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            es::simd<float, 128> v = esx::lsc_load_2d<float, 16, 8, 1, false, false>(xn, N * 4 - 1, rows - 1, N * 4 - 1, n, m0 + i * 8);
            v *= es::simd<float, 128>(1.0f / es::simd<float, 128>(1.0f + es::exp(es::simd<float, 128>(-acc[i]))));
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                es::slm_block_store<float, 16>(uint32_t((((i * 8 + r) * 4 + s) * 128 + c) * 4), v.template select<16, 1>(r * 16));
        }
        es::barrier();
        const int row = m0 + t;
        if (t < R && row < rows) {
            es::simd<float, 128> sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                es::simd<float, 128> v;
                v.template select<64, 1>(0) = es::slm_block_load<float, 64>(uint32_t((t * 4 + j) * 512));
                v.template select<64, 1>(64) = es::slm_block_load<float, 64>(uint32_t((t * 4 + j) * 512 + 256));
                sum += v;
            }
            sum *= 0.25f;
            const size_t at = static_cast<size_t>(row) * E + static_cast<size_t>(base);
            es::block_store<float, 128>(cur + at, sum, al);
            if (!out) return;
            if constexpr (FWHT)
                ::b70::detail::fwht_inplace_esimd<128>(sum, es::block_load<int8_t, 128>(signs + base, es::properties{es::alignment<4>}));
            es::block_store<hf, 128>(out + at, to_half_keep_nf<128>(sum), al);
            return;
        }
        if constexpr (FWHT) {
            // Padding rows: those of the tile, and up to 16 more by the free threads of the last group.
            if (out && m0 + R >= rows && row >= rows && row < mpad)
                es::block_store<hf, 128>(out + static_cast<size_t>(row) * E + static_cast<size_t>(base), es::simd<hf, 128>(hf(0.0f)), al);
        }
    }
};
template <bool FWHT>
inline void launch_hc_up(sycl::queue& q, const uint8_t* w, const hf* lo, const float* xn, const int8_t* signs, float* cur, hf* out, int M, int mpad) {
    const auto go = [&]<int MT>() {
        const size_t tiles = static_cast<size_t>((M + MT * 8 - 1) / (MT * 8));
        prof_emit(q.parallel_for(sycl::nd_range<2>({16 * 32, tiles}, {32, 1}), HcUpMeanVerify<MT, FWHT>(w, lo, xn, signs, cur, out, M, mpad)));
    };
    if (M <= 32) go.template operator()<2>();
    else         go.template operator()<4>();
}

// ---------------------------------------------------------------------------------------------------------------------------
// XeBit4 and Q8_0_P projections
// ---------------------------------------------------------------------------------------------------------------------------

// acc[n][i] = the sum over K in [k0, k0 + C) for the 16 columns from col + n * gap and the eight rows from m0 + i * 8, without
// the XeBit4 column scale. SR > 0: the activations are SLM tiles [K / 16][SR rows][16] at byte 0, else the plane p [rows][K].
template <int NT, int MT, int K, int C, int SR = 0>
SYCL_ESIMD_FUNCTION inline void sum_k(es::simd<float, 128> (&acc)[NT][MT], const XbW& w, const hf* p, int rows, int col, int gap, int k0, int m0) {
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[n][i] = 0.0f;
    for (int k = k0; k < k0 + C; k += 64) {
        es::simd<uint32_t, 128> q[NT];
        es::simd<uint16_t, 16> u[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            q[n] = esx::lsc_load_2d<uint32_t, 16, 8, 1, false, false>(w.q, w.n * 4 - 1, K / 8 - 1, w.n * 4 - 1, col + n * gap, k / 8);
            u[n] = es::block_load<uint16_t, 16>(w.u + size_t(k / 64) * w.n + col + n * gap, es::properties{es::alignment<32>});
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            es::simd<hf, 128> a[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                if constexpr (SR > 0) a[i] = es::slm_block_load<hf, 128>(uint32_t(((k / 16 + g) * SR + m0 + i * 8) * 32));
                else a[i] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(p, K * 2 - 1, rows - 1, K * 2 - 1, k + g * 16, m0 + i * 8);
            }
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const es::simd<hf, 256> b = xw::xb_vnni(q[n].template select<32, 1>(g * 32), u[n], g);
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[n][i] = es::xmx::dpas<8, 8, float>(acc[n][i], b, a[i]);
            }
        }
    }
}
template <int NT, int MT, int K, int C>
SYCL_ESIMD_FUNCTION inline void sum_k(es::simd<float, 128> (&acc)[NT][MT], const Q8W& w, const hf* p, int rows, int col, int gap, int k0, int m0) {
    #pragma unroll
    for (int n = 0; n < NT; ++n) xw::q8_acc<MT, K, C>(acc[n], w, xw::ActF16{p, rows, K}, col + n * gap, k0, m0);
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> col_scale(const XbW& w, int col, es::simd<float, 16> v) {
    return v * es::block_load<float, 16>(w.d + col, es::properties{es::alignment<64>});
}
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> col_scale(const Q8W&, int, es::simd<float, 16> v) { return v; }

// Member by member: indexing an array of weights would put them in scratch memory.
SYCL_ESIMD_FUNCTION inline XbW pick(bool b, bool c, const XbW& w0, const XbW& w1, const XbW& w2) {
    XbW w;
    w.q = c ? w2.q : b ? w1.q : w0.q;
    w.u = c ? w2.u : b ? w1.u : w0.u;
    w.d = c ? w2.d : b ? w1.d : w0.d;
    w.n = c ? w2.n : b ? w1.n : w0.n;
    return w;
}
SYCL_ESIMD_FUNCTION inline Q8W pick(bool b, bool c, const Q8W& w0, const Q8W& w1, const Q8W& w2) {
    Q8W w;
    w.p = c ? w2.p : b ? w1.p : w0.p;
    w.n = c ? w2.n : b ? w1.n : w0.n;
    return w;
}

// Up to three projections y [M][n] of one FP16 input [M][K]. A group is 16 columns of one weight and all M <= WM * MT * 8 rows:
// S splits of K x WM row parts, whose threads read the same weight tile. The splits meet in SLM.
template <class W, int MT, int S, int K, int WM>
struct DenseVerify : Grf128 {
    W w0, w1, w2; float *y0, *y1, *y2; const hf* p; int rows, g1, g2;
    DenseVerify(const W (&w)[3], float* const (&y)[3], const hf* p_, int m)
        : w0(w[0]), w1(w[1]), w2(w[2]), y0(y[0]), y1(y[1]), y2(y[2]), p(p_), rows(m), g1(w0.n / 16), g2(g1 + w1.n / 16) {}
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int R = MT * 8;
        constexpr auto al = es::properties{es::alignment<64>};
        if constexpr (S > 1) es::slm_init<WM * R * S * 64>();
        const int g = static_cast<int>(it.get_group(0)), split = static_cast<int>(it.get_local_id(0)), part = static_cast<int>(it.get_local_id(1));
        const int m0 = part * R;
        const bool b = g >= g1, c = g >= g2;
        const int col = (g - (c ? g2 : b ? g1 : 0)) * 16;
        const W w = pick(b, c, w0, w1, w2);
        float* const y = c ? y2 : b ? y1 : y0;
        es::simd<float, 128> acc[1][MT];
        if (m0 < rows) sum_k<1, MT, K, K / S>(acc, w, p, rows, col, 16, split * (K / S), m0);
        if constexpr (S == 1) {
            #pragma unroll
            for (int r = 0; r < R; ++r)
                if (m0 + r < rows)
                    es::block_store<float, 16>(y + size_t(m0 + r) * w.n + col, col_scale(w, col, acc[0][r / 8].template select<16, 1>(r % 8 * 16)), al);
        } else {
            if (m0 < rows) xw::xb_put<16, S>(acc, 0, split, 0, m0);
            es::barrier();
            for (int r = split * WM + part; r < rows; r += S * WM)
                es::block_store<float, 16>(y + size_t(r) * w.n + col, col_scale(w, col, xw::xb_sum<16, S>(0, r)), al);
        }
    }
};
template <int MT, int S, int K, int WM = 1> using XbDenseVerify = DenseVerify<XbW, MT, S, K, WM>;
template <int MT, int S, int K, int WM = 1> using Q8DenseVerify = DenseVerify<Q8W, MT, S, K, WM>;

template <class W, int MT, int S, int K, int WM>
inline void launch_dense(sycl::queue& q, const W (&w)[3], float* const (&y)[3], const hf* p, int M) {
    const size_t cols = static_cast<size_t>(w[0].n + w[1].n + w[2].n) / 16;
    prof_emit(q.parallel_for(sycl::nd_range<2>({cols * S, WM}, {S, WM}), DenseVerify<W, MT, S, K, WM>(w, y, p, M)));
}
// y [M][n] = p [M][K] . w^T for up to three weights with the same input. p: rotated for XeBit4. n % 16 == 0; n == 0: unused.
// The shapes are the fastest of a Card 4 sweep over 8 .. 32 rows per thread, 1 .. 8 splits and one or two row parts.
template <int K>
inline void launch_xb_dense_verify(sycl::queue& q, const XbW (&w)[3], float* const (&y)[3], const hf* p, int M) {
    static_assert(K == 2048 || K == 4096);
    constexpr int S = K == 4096 ? 8 : 2, SW = K == 4096 ? 8 : 1;
    if (M <= 16)      launch_dense<XbW, 2, S, K, 1>(q, w, y, p, M);
    else if (M <= 32) launch_dense<XbW, 4, S, K, 1>(q, w, y, p, M);
    else if (M <= 48) launch_dense<XbW, 3, SW, K, 2>(q, w, y, p, M);
    else              launch_dense<XbW, 4, SW, K, 2>(q, w, y, p, M);
}
template <int K>
inline void launch_q8_dense_verify(sycl::queue& q, const Q8W (&w)[3], float* const (&y)[3], const hf* p, int M) {
    static_assert(K == 2048 || K == 4096);
    constexpr int S = K == 4096 ? 4 : 1;
    if (M <= 16)      launch_dense<Q8W, 2, S, K, 1>(q, w, y, p, M);
    else if (M <= 32) launch_dense<Q8W, 2, S, K, 2>(q, w, y, p, M);
    else if (M <= 48) launch_dense<Q8W, 3, S, K, 2>(q, w, y, p, M);
    else              launch_dense<Q8W, 4, S, K, 2>(q, w, y, p, M);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Shared expert
// ---------------------------------------------------------------------------------------------------------------------------

// act [M][512] = SiLU(x . gate^T) * (x . up^T), w = [gate | up] [1024][2048], and gate [M] = sigmoid(cur . w_gate).
// A group is 16 + 16 columns x 16 rows, 16 splits of K. Groups 0..15 also make the gate of one row each, in 32 parts.
template <class W>
struct ShexpGateUpVerify : Grf128 {
    static constexpr int MT = 2, R = MT * 8, S = 16;
    W w; const hf* p; const float *cur, *w_gate; float *act, *gate; int rows;
    ShexpGateUpVerify(const W& w_, const hf* p_, const float* c, const float* wg, float* a, float* g, int m)
        : w(w_), p(p_), cur(c), w_gate(wg), act(a), gate(g), rows(m) {}
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int K = 2048, FF = 512;
        constexpr auto al = es::properties{es::alignment<64>};
        es::slm_init<R * S * 128>();
        const int g = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0)), col = g * 16;
        const int base = static_cast<int>(it.get_group(1)) * R;
        const bool gated = g < R && base + g < rows;
        es::simd<float, 2> dot = 0.0f;
        if (gated) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int k = (t * 2 + i) * 64;
                const es::simd<float, 64> v = es::block_load<float, 64>(cur + size_t(base + g) * K + k, al) *
                                              es::block_load<float, 64>(w_gate + k, es::properties{es::alignment<16>});
                dot[i] = es::reduce<float>(v, std::plus<>());
            }
        }
        es::simd<float, 128> acc[2][MT];
        sum_k<2, MT, K, K / S>(acc, w, p, rows, col, FF, t * (K / S), base);
        xw::xb_put<32, S>(acc, 0, t, 0, 0);
        es::barrier();
        if (base + t < rows) {
            es::simd<float, 32> v = xw::xb_sum<32, S>(0, t);
            const es::simd<float, 16> a = col_scale(w, col, v.template select<16, 1>(0)), b = col_scale(w, FF + col, v.template select<16, 1>(16));
            es::block_store<float, 16>(act + size_t(base + t) * FF + col, es::simd<float, 16>(a / es::simd<float, 16>(1.0f + es::exp(es::simd<float, 16>(-a))) * b), al);
        }
        if (!gated) return;
        // Row t of the SLM is free now. With the dots in it a group stays at 32 KiB, four groups per Xe core.
        es::slm_scalar_store<float>(uint32_t(t * S * 128), float(dot[0]));
        es::slm_scalar_store<float>(uint32_t(t * S * 128 + 4), float(dot[1]));
        es::barrier();
        if (t != 0) return;
        const es::simd<uint32_t, 32> i(0u, 1u);
        const es::simd<uint32_t, 32> at = (i >> 1u) * uint32_t(S * 128) + (i & 1u) * 4u;
        const float sum = es::reduce<float>(es::simd<float, 32>(es::slm_gather<float, 32>(at)), std::plus<>());
        es::block_store<float, 1>(gate + base + g, es::simd<float, 1>(1.0f / (1.0f + es::exp(es::simd<float, 1>(-sum)))), es::properties{es::alignment<4>});
    }
};
using XbShexpGateUpVerify = ShexpGateUpVerify<XbW>;
using Q8ShexpGateUpVerify = ShexpGateUpVerify<Q8W>;

inline sycl::nd_range<2> shexp_range(int threads, int M) { return {{size_t(32 * threads), size_t((M + 15) / 16)}, {size_t(threads), 1}}; }

// p [M][2048]: the FP16 rows, rotated for XeBit4. cur: the FP32 rows.
inline void launch_xb_shexp_gate_up(sycl::queue& q, const uint8_t* w, const hf* p, const float* cur, const float* w_gate, float* act, float* gate, int M) {
    prof_emit(q.parallel_for(shexp_range(16, M), XbShexpGateUpVerify(XbW::of(w, 1024, 2048), p, cur, w_gate, act, gate, M)));
}
inline void launch_q8_shexp_gate_up(sycl::queue& q, const uint8_t* w, const hf* p, const float* cur, const float* w_gate, float* act, float* gate, int M) {
    prof_emit(q.parallel_for(shexp_range(16, M), Q8ShexpGateUpVerify(Q8W{w, 1024, 0}, p, cur, w_gate, act, gate, M)));
}

// out [M][2048] += gate * (H(act) . w^T), w: XeBit4 [2048][512]. A group is 64 columns x 16 rows, 8 splits of K; its rows
// of act are rotated in SLM first.
struct XbShexpDownVerify : Grf128 {
    XbW w; const float *act, *gate; const int8_t* signs; float* out; int rows;
    XbShexpDownVerify(const XbW& w_, const float* a, const float* g, const int8_t* s, float* o, int m) : w(w_), act(a), gate(g), signs(s), out(o), rows(m) {}
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int K = 512, MT = 2, R = MT * 8, S = 8, T = 32;
        constexpr uint32_t P = R * K * 2;
        constexpr auto al = es::properties{es::alignment<64>};
        es::slm_init<P + R * S * 256>();
        const int t = static_cast<int>(it.get_local_id(0)), col = static_cast<int>(it.get_group(0)) * 64, base = static_cast<int>(it.get_group(1)) * R;
        for (int j = t; j < R * 4; j += T) {
            const int r = j / 4, k = j % 4 * 128;
            es::simd<hf, 128> h = hf(0.0f);
            if (base + r < rows) {
                es::simd<float, 128> v = es::block_load<float, 128>(act + size_t(base + r) * K + k, al);
                ::b70::detail::fwht_inplace_esimd<128>(v, es::block_load<int8_t, 128>(signs + k, es::properties{es::alignment<4>}));
                h = to_half_keep_nf<128>(v);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c)
                es::slm_block_store<hf, 16>(uint32_t(((k / 16 + c) * R + r) * 32), h.template select<16, 1>(c * 16));
        }
        es::barrier();
        const int split = t % S, c = t / S * 16;
        es::simd<float, 128> acc[1][MT];
        sum_k<1, MT, K, K / S, R>(acc, w, nullptr, rows, col + c, 16, split * (K / S), 0);
        xw::xb_put<64, S>(acc, P, split, c, 0);
        es::barrier();
        if (t >= R || base + t >= rows) return;
        const es::simd<float, 1> gv = es::block_load<float, 1>(gate + base + t, es::properties{es::alignment<4>});
        float* o = out + size_t(base + t) * w.n + col;
        es::simd<float, 64> v = es::block_load<float, 64>(o, al);
        v += xw::xb_sum<64, S>(P, t) * es::block_load<float, 64>(w.d + col, al) * float(gv[0]);
        es::block_store<float, 64>(o, v, al);
    }
};

// FP16 tile [8 rows][16 K] of FP32 rows. Rows past the surface read as zero.
struct ActF32KeepNf {
    const float* p; int rows, k;
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> operator()(int x, int m) const {
        return to_half_keep_nf<128>(esx::lsc_load_2d<float, 16, 8, 1, false, false>(p, k * 4 - 1, rows - 1, k * 4 - 1, x, m));
    }
};
// The same for Q8_0_P, which has no rotation.
struct Q8ShexpDownVerify : Grf128 {
    const uint8_t* w; const float *act, *gate; float* out; int rows;
    Q8ShexpDownVerify(const uint8_t* w_, const float* a, const float* g, float* o, int m) : w(w_), act(a), gate(g), out(o), rows(m) {}
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int N = 2048, K = 512, MT = 2, R = MT * 8, S = 8;
        constexpr auto al = es::properties{es::alignment<64>};
        es::slm_init<R * S * 256>();
        const int t = static_cast<int>(it.get_local_id(0)), col = static_cast<int>(it.get_group(0)) * 64, base = static_cast<int>(it.get_group(1)) * R;
        const int c = t / S * 16;
        es::simd<float, 128> acc[1][MT];
        xw::q8_acc<MT, K, K / S>(acc[0], Q8W{w, N, 0}, ActF32KeepNf{act, rows, K}, col + c, t % S * (K / S), base);
        xw::xb_put<64, S>(acc, 0, t % S, c, 0);
        es::barrier();
        if (t >= R || base + t >= rows) return;
        const es::simd<float, 1> gv = es::block_load<float, 1>(gate + base + t, es::properties{es::alignment<4>});
        float* o = out + size_t(base + t) * N + col;
        es::simd<float, 64> v = es::block_load<float, 64>(o, al);
        v += xw::xb_sum<64, S>(0, t) * float(gv[0]);
        es::block_store<float, 64>(o, v, al);
    }
};

inline void launch_xb_shexp_down(sycl::queue& q, const uint8_t* w, const float* act, const float* gate, const int8_t* signs, float* out, int M) {
    prof_emit(q.parallel_for(shexp_range(32, M), XbShexpDownVerify(XbW::of(w, 2048, 512), act, gate, signs, out, M)));
}
inline void launch_q8_shexp_down(sycl::queue& q, const uint8_t* w, const float* act, const float* gate, float* out, int M) {
    prof_emit(q.parallel_for(shexp_range(32, M), Q8ShexpDownVerify(w, act, gate, out, M)));
}

// ---------------------------------------------------------------------------------------------------------------------------
// Router, both models
// ---------------------------------------------------------------------------------------------------------------------------

// v = hi + low as two BF16. Inf and NaN are in hi alone.
SYCL_ESIMD_FUNCTION inline void bf_split(es::simd<float, 128> v, es::simd<uint16_t, 128>& hi, es::simd<uint16_t, 128>& low) {
    hi = xw::bf_round(v);
    const es::simd<uint32_t, 128> u = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, 128> a = u & 0x7fffffffu;
    // Finite inputs in [0x7f7f8000, 0x7f7fffff] round up to ±Inf; truncate to ±0x7f7f so v - hw stays finite.
    hi.merge(es::simd<uint16_t, 128>(u >> 16u), ((hi & uint16_t(0x7f80)) == uint16_t(0x7f80)) & (a < 0x7f800000u));
    hi.merge(es::simd<uint16_t, 128>(uint16_t(0x7fc0)), a > 0x7f800000u);
    es::simd<uint32_t, 128> hw = es::simd<uint32_t, 128>(hi) << 16u;
    low = xw::bf_round(es::simd<float, 128>(v - hw.template bit_cast_view<float>()));
    low.merge(es::simd<uint16_t, 128>(uint16_t(0)), a >= 0x7f800000u);
}

// logits [M][256] = x [M][2048] . w^T, w: BF16. A group is 16 outputs x MT * 8 rows, 32 splits of K.
template <int MT>
struct RouterVerify : Grf128 {
    const uint32_t* w; const float* x; float* logits; int rows;
    RouterVerify(const uint8_t* w_, const float* x_, float* y, int m) : w(reinterpret_cast<const uint32_t*>(w_)), x(x_), logits(y), rows(m) {}
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int K = 2048, N = 256, S = 32, C = K / S;
        es::slm_init<S * MT * 512>();
        const int col = static_cast<int>(it.get_group(0)) * 16, t = static_cast<int>(it.get_local_id(0)), base = static_cast<int>(it.get_group(1)) * MT * 8;
        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        for (int k = t * C; k < t * C + C; k += 16) {
            es::simd<uint32_t, 128> wv = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(w, K * 2 - 1, N - 1, K * 2 - 1, k / 2, col);
            const es::simd<bf, 256> bv = wv.template bit_cast_view<bf>();
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                es::simd<uint16_t, 128> hi, low;
                bf_split(esx::lsc_load_2d<float, 16, 8, 1, false, false>(x, K * 4 - 1, rows - 1, K * 4 - 1, k, base + i * 8), hi, low);
                acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, es::simd<bf, 128>(hi.template bit_cast_view<bf>()));
                acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, es::simd<bf, 128>(low.template bit_cast_view<bf>()));
            }
        }
        xw::slm_put<S, MT>(acc, t);
        es::barrier();
        if (t < MT * 8 && base + t < rows)
            es::block_store<float, 16>(logits + (base + t) * N + col, xw::slm_sum<S>(t), es::properties{es::alignment<64>});
    }
};
inline void launch_router(sycl::queue& q, const uint8_t* w, const float* x, float* logits, int M) {
    if (M <= 32) prof_emit(q.parallel_for(sycl::nd_range<2>({16 * 32, size_t((M + 7) / 8)}, {32, 1}), RouterVerify<1>(w, x, logits, M)));
    else         prof_emit(q.parallel_for(sycl::nd_range<2>({16 * 32, size_t((M + 15) / 16)}, {32, 1}), RouterVerify<2>(w, x, logits, M)));
}

#endif  // !B70_XE_LPG

}  // namespace b70::qwen4_wvxmx
