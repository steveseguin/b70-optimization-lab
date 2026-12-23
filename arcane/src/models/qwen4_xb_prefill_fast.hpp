#pragma once
// Wave-26K: dense XeBit4 projections of the Qwen4 prefill (GDN qkv+gate / out, QSA qkv / out, shared expert gate+up).
//
// Balanced and Speed run these as s8 x s8 -> s32 XMX: weights (q - 8) * (u + 1) are exact signed bytes, activations are
// the signed FWHT-128 rows quantized per row. An FP16 kernel of the same shape is 1.4-1.9x slower than that path, so
// this file keeps the arithmetic of EsimdXeBit4Int8XmxKernel (xe2_xebit4.hpp) and changes how the operands move:
//   - the integer sums do not depend on tiling, and scale * d is applied as before, so outputs keep their bits;
//   - two weights are decoded per 16-bit lane, up to 256 K per step instead of 64;
//   - three SLM buffers and a split barrier: a thread only waits when a neighbour is a whole step behind;
//   - the GDN norm and the QSA gate quantize their rotated rows themselves instead of a round trip through an FP16 plane;
//   - shared-expert gate, up, SwiGLU and the FWHT for its down projection are one launch.
// NaN: the former path clamps the rotated activations to +-65504 before it quantizes them, which hides a NaN. So does this one.
//
// Launchers take raw pointers and return the last event. B70_QWEN4_XB_PREFILL_FAST=0 restores the former path.
#include "qwen4_df2_fast.hpp"
#include "qwen4_prefill_fusion_fast.hpp"

#ifndef B70_XE_LPG
namespace b70::qwen4_xb {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr auto kAl64 = es::properties{es::alignment<64>};
inline constexpr int kSff = 512;

// ---------------------------------------------------------------------------------------------------------------------
// Rotated rows -> int8 with one scale per row, bit-identical to XeBit4RotInt8QuantKernel.

SYCL_ESIMD_FUNCTION inline float abs_max(es::simd<hf, 128> h, float top) {
    return std::max(top, es::hmax<float>(es::abs(es::simd<float, 128>(h))));
}
SYCL_ESIMD_FUNCTION inline es::simd<int8_t, 128> to_int8(es::simd<hf, 128> h, float inv) {
    es::simd<float, 128> r = es::rnde<float>(es::simd<float, 128>(h) * inv);
    r = es::min(es::max(r, -127.0f), 127.0f);
    return es::simd<int8_t, 128>(r);
}

// Where the rows come from. load(m, k) returns 128 rotated FP16 values.
struct FromPlane {   // an FP16 plane [M, K] that a producer left
    static constexpr int CH = 2048;   // K per thread
    const hf* x;
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> load(size_t o, int) const { return es::block_load<hf, 128>(x + o, kAl64); }
};
struct FromGate {    // x * sigmoid(gate), then the FWHT: MulSigmoidGateFwhtEsimdKernel
    static constexpr int CH = 512;
    const float *x, *gate;
    const int8_t* signs;
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> load(size_t o, int k) const {
        const es::simd<float, 128> xv = es::block_load<float, 128>(x + o, kAl64), gv = es::block_load<float, 128>(gate + o, kAl64);
        es::simd<float, 128> v = xv * (1.0f / (1.0f + es::exp(-gv)));
        ::b70::detail::fwht_inplace_esimd<128>(v, es::block_load<int8_t, 128>(signs + k));
        return es::simd<hf, 128>(es::min(es::max(v, -65504.0f), 65504.0f));
    }
};

template <class Z = float>   // the type of z: float, or half (Wave-26W)
struct FromNorm {    // per head: rmsnorm(x) * weight * sigmoid(z), then the FWHT: launch_gated_rmsnorm_sigmoid_fwht_f16_strided
    static constexpr int CH = 512;
    const float* x;
    const Z* z;               // x, z [M, K]; z starts at its first column of row 0 and has its own row stride
    int z_stride, K;
    const float* weight;      // [128]
    const int8_t* signs;
    float eps;
    // EXACT: round every square before it is added, as launch_gated_rmsnorm_sigmoid_strided does. The compiler otherwise
    // contracts the pair to a mad whatever -ffp-contract says; it cannot see that the sign bit of eps is 0.
    template <bool EXACT>
    SYCL_ESIMD_FUNCTION es::simd<float, 128> gated(size_t o, int k) const {
        es::simd<float, 128> v = es::block_load<float, 128>(x + o, kAl64);
        const es::simd<float, 128> zv = es::block_load<Z, 128>(z + (o - k) / K * z_stride + k, kAl64);
        es::simd<float, 16> s = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const es::simd<float, 16> a = v.template select<16, 1>(p * 16);
            if constexpr (EXACT) {
                es::simd<float, 16> aa = a * a;
                aa.template bit_cast_view<uint32_t>() ^= sycl::bit_cast<uint32_t>(eps) >> 31;
                s += aa;
            } else {
                s += a * a;
            }
        }
        // The order of reduce_over_group; es::reduce adds in another one.
        es::simd<float, 8> s8 = s.template select<8, 1>(0) + s.template select<8, 1>(8);
        es::simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
        es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
        const es::simd<float, 1> inv = es::rsqrt(es::simd<float, 1>((float(s2[0]) + float(s2[1])) * (1.0f / 128.0f) + eps));
        const es::simd<float, 128> den = 1.0f + qdf2_fast::exp_simt<128>(-zv);
        return v * float(inv[0]) * es::block_load<float, 128>(weight) * es::div_ieee(es::simd<float, 128>(1.0f), den);
    }
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> load(size_t o, int k) const {
        es::simd<float, 128> v = gated<false>(o, k);
        ::b70::detail::fwht_inplace_esimd<128>(v, es::block_load<int8_t, 128>(signs + k));
        return es::simd<hf, 128>(es::min(es::max(v, -65504.0f), 65504.0f));
    }
};

template <class Src>
struct Quant {
    static constexpr int CH = Src::CH;
    Src src;
    int8_t* y;      // [M, K]
    float* scale;   // [M]
    int K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<64>();
        const int m = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0)), n = K / CH;
        const size_t o = static_cast<size_t>(m) * K + t * CH;
        es::simd<hf, CH> h;
        float top = 0.0f;
        #pragma unroll
        for (int k = 0; k < CH; k += 128) {
            const es::simd<hf, 128> v = src.load(o + k, t * CH + k);
            h.template select<128, 1>(k) = v;
            top = abs_max(v, top);
        }
        if (n > 1) {
            es::slm_block_store<float, 1>(t * 4, es::simd<float, 1>(top));
            es::barrier();
            const es::simd<float, 16> a = es::slm_block_load<float, 16>(0, kAl64);
            #pragma unroll 1
            for (int i = 0; i < n; ++i) top = std::max(top, float(a[i]));
        }
        const float inv = top > 0.0f ? 127.0f / top : 0.0f;
        if (t == 0) scale[m] = top / 127.0f;
        #pragma unroll
        for (int k = 0; k < CH; k += 128) es::block_store<int8_t, 128>(y + o + k, to_int8(h.template select<128, 1>(k), inv), kAl64);
    }
};

template <class Src>
inline sycl::event launch_quant_from(sycl::queue& q, const Src& src, int8_t* y, float* scale, int K, int M) {
    const size_t wg = static_cast<size_t>(K / Src::CH);
    return q.parallel_for(sycl::nd_range<1>(wg * M, wg), Quant<Src>{src, y, scale, K});
}
// y [M, K], scale [M] from the rotated plane x. K = 2048 or 4096.
inline sycl::event launch_quant(sycl::queue& q, const hf* x, int8_t* y, float* scale, int K, int M) {
    return launch_quant_from(q, FromPlane{x}, y, scale, K, M);
}
// The same from x * sigmoid(gate); signs start at the first of the K columns.
inline sycl::event launch_gate_quant(sycl::queue& q, const float* x, const float* gate, const int8_t* signs, int8_t* y, float* scale, int K, int M) {
    return launch_quant_from(q, FromGate{x, gate, signs}, y, scale, K, M);
}

// And from the gated GDN norm.
template <class Z>
inline sycl::event launch_gdn_norm_quant(sycl::queue& q, const float* x, const Z* z, int z_stride, const float* weight,
                                         const int8_t* signs, int8_t* y, float* scale, int K, int M, float eps) {
    return launch_quant_from(q, FromNorm<Z>{x, z, z_stride, K, weight, signs, eps}, y, scale, K, M);
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave-26V: the same two producers for a Q8_0_P output projection (GDN out, QSA out), which has no FWHT. They write the
// INT8 rows and scales of qwen4_q8p::launch_quant directly. The former path wrote FP32 rows (33 MB at 2048 x 4096) in one
// launch and read them back in the next. The values are the same ones, so the INT8 rows keep their bits.

template <class Z>
struct NormRows {   // launch_gated_rmsnorm_sigmoid_strided for 128-wide heads
    using T = float;
    FromNorm<Z> n;  // without signs
    SYCL_ESIMD_FUNCTION es::simd<float, 128> load(size_t o, int k) const { return n.template gated<true>(o, k); }
};
struct GateRows {   // launch_mul_sigmoid_gate, but x stays as it is
    using T = float;
    const float *x, *gate;
    SYCL_ESIMD_FUNCTION es::simd<float, 128> load(size_t o, int) const {
        const es::simd<float, 128> den = 1.0f + qdf2_fast::exp_simt<128>(-es::block_load<float, 128>(gate + o, kAl64));
        return es::block_load<float, 128>(x + o, kAl64) * es::div_ieee(es::simd<float, 128>(1.0f), den);
    }
};
// x, z and gate are 64-byte aligned, z_stride is a multiple of 16, K of 512 and at most 8192.
template <class Z>
inline sycl::event launch_gdn_norm_quant_q8p(sycl::queue& q, const float* x, const Z* z, int z_stride, const float* weight,
                                             int8_t* y, float* scale, int K, int M, float eps) {
    return qwen4_q8p::launch_quant_from<512>(q, NormRows<Z>{{x, z, z_stride, K, weight, nullptr, eps}}, y, scale, K, M);
}
inline sycl::event launch_gate_quant_q8p(sycl::queue& q, const float* x, const float* gate, int8_t* y, float* scale, int K, int M) {
    return qwen4_q8p::launch_quant_from<512>(q, GateRows{x, gate}, y, scale, K, M);
}

// Wave-26W: y [M, width] FP32 = the FP16 columns z [M, width] with a row stride of z_stride, for a gated norm that has no
// FP16 reader. width is a multiple of 128; z and y do not overlap.
struct WidenRows {
    const hf* z;
    float* y;
    int z_stride, width;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t i = it.get_id(0), n = static_cast<size_t>(width / 128), m = i / n, k = i % n * 128;
        es::block_store<float, 128>(y + m * width + k, es::simd<float, 128>(es::block_load<hf, 128>(z + m * z_stride + k, kAl64)), kAl64);
    }
};
inline sycl::event launch_widen(sycl::queue& q, const hf* z, int z_stride, float* y, int width, int M) {
    return q.parallel_for(sycl::range<1>(static_cast<size_t>(width / 128) * M), WidenRows{z, y, z_stride, width});
}

// ---------------------------------------------------------------------------------------------------------------------
// 16 columns x 32 K of (q - 8) * (u + 1) as int8 VNNI, two weights per 16-bit lane: q * s <= 240, and q * s - 8 * s + 128
// lies in [0, 240], so no byte carries into the next one. The XOR takes the 128 away.
SYCL_ESIMD_FUNCTION inline es::simd<uint16_t, 256> vnni8(es::simd<uint16_t, 128> w, es::simd<uint16_t, 16> u, int g) {
    es::simd<uint16_t, 256> b;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {   // 8 K per dword row, 16 K per nibble of u
        const es::simd<uint16_t, 16> s = ((u >> uint16_t(4 * (g + j / 2))) & uint16_t(15)) + uint16_t(1);
        es::simd<uint16_t, 32> s2;
        s2.template select<16, 2>(0) = s;
        s2.template select<16, 2>(1) = s;
        const es::simd<uint16_t, 32> z = uint16_t(0x8080) - s2 * uint16_t(0x0808);
        const es::simd<uint16_t, 32> v = w.template select<32, 1>(j * 32);
        b.template select<32, 1>(j * 64)      = es::simd<uint16_t, 32>((v & uint16_t(0x0F0F)) * s2 + z) ^ uint16_t(0x8080);
        b.template select<32, 1>(j * 64 + 32) = es::simd<uint16_t, 32>(((v >> uint16_t(4)) & uint16_t(0x0F0F)) * s2 + z) ^ uint16_t(0x8080);
    }
    return b;
}

// acc = X [32 rows, K] . weights of 2 x 16 columns, s32. WM x WN threads own 32 WM rows x 32 WN columns and share the
// decoded weights through SLM, KC columns of K per step. SPLIT: the second 16 columns of a thread lie kSff further.
template <int WM, int WN, int KC, bool SPLIT>
struct Core {
    static constexpr int MT = 4, NT = 2, WG = WM * WN, ROWS = MT * 8 * WM, CT = NT * WN, NB = 3;
    static constexpr uint32_t BUF = CT * 16 * KC, SLM = NB * BUF;
    static_assert(KC % 64 == 0 && SLM <= 128 * 1024 && WG <= 64);
    const uint8_t* W;
    const int8_t* X;      // [M, K]
    const float* scale;   // [M], readable up to a multiple of 32
    int N, K, M;

    SYCL_ESIMD_FUNCTION static int tile(int ln, int c) { return SPLIT ? c * WN + ln : ln * NT + c; }
    SYCL_ESIMD_FUNCTION static int column(int n0, int tile) { return n0 + tile * 16 + (SPLIT && tile >= WN ? kSff - WN * 16 : 0); }

    // Buffer: [KC / 32][CT] VNNI tiles of 32 K x 16 columns. Threads take units of 64 K.
    SYCL_ESIMD_FUNCTION void stage(int t, int n0, int k0, uint32_t buf) const {
        const auto* U = reinterpret_cast<const uint16_t*>(W + ::b70::xebit4_u_offset(N, K));
        const unsigned p = static_cast<unsigned>(N) * 4u - 1u;
        #pragma unroll 1
        for (int u = t; u < CT * (KC / 64); u += WG) {
            const int c = u % CT, kb = u / CT, n = column(n0, c);
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 16, 8, 1, false, false>(
                reinterpret_cast<const uint32_t*>(W), p, static_cast<unsigned>(K / 8) - 1u, p, n, k0 / 8 + kb * 8);
            const es::simd<uint16_t, 16> s = es::block_load<uint16_t, 16>(U + static_cast<size_t>(k0 / 64 + kb) * N + n);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<uint16_t, 256> v = vnni8(w.template bit_cast_view<uint16_t>().template select<128, 1>(h * 128), s, h * 2);
                const uint32_t o = buf + static_cast<uint32_t>((kb * 2 + h) * CT + c) * 512u;
                es::slm_block_store<uint16_t, 128>(o, v.template select<128, 1>(0), kAl64);
                es::slm_block_store<uint16_t, 128>(o + 256u, v.template select<128, 1>(128), kAl64);
            }
        }
    }

    // t: thread, ln: its column share, n0: first column of the work-group, m0: first row of the thread.
    SYCL_ESIMD_FUNCTION void run(es::simd<int32_t, 128> (&acc)[MT * NT], int t, int ln, int n0, int m0) const {
        const bool live = m0 < M;   // the others still decode and meet every barrier
        const unsigned p = static_cast<unsigned>(K) - 1u, mh = static_cast<unsigned>(M) - 1u;
        #pragma unroll
        for (int i = 0; i < MT * NT; ++i) acc[i] = 0;
        const int blocks = K / KC;
        stage(t, n0, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            // Step b + 1 goes to the buffer of step b - 2: every thread was done with that one when it signalled in
            // step b - 1, and this thread has waited for all of those signals.
            if (b + 1 < blocks) stage(t, n0, (b + 1) * KC, static_cast<uint32_t>((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = static_cast<uint32_t>(b % NB) * BUF;
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KC / 64; ++j) {
                    es::simd<uint32_t, 128> a2[MT];   // [K, K + 32][8 rows][32]; rows from M on read as zero
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi)
                        a2[mi] = esx::lsc_load_2d<uint32_t, 8, 8, 2, false, false>(reinterpret_cast<const uint32_t*>(X), p, mh, p,
                                                                                  (b * KC + j * 64) / 4, m0 + mi * 8);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        #pragma unroll
                        for (int c = 0; c < NT; ++c) {
                            const uint32_t o = buf + static_cast<uint32_t>((j * 2 + h) * CT + tile(ln, c)) * 512u;
                            es::simd<int8_t, 512> v;
                            v.template select<256, 1>(0)   = es::slm_block_load<int8_t, 256>(o, kAl64);
                            v.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(o + 256u, kAl64);
                            #pragma unroll
                            for (int mi = 0; mi < MT; ++mi) {
                                const es::simd<int8_t, 256> a = a2[mi].template bit_cast_view<int8_t>().template select<256, 1>(h * 256);
                                acc[c * MT + mi] = xmx::dpas<8, 8, int32_t>(acc[c * MT + mi], v, a);
                            }
                        }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
    }

    // FP32 rows m .. m + 7 of 16 columns from n.
    SYCL_ESIMD_FUNCTION es::simd<float, 128> scaled(es::simd<int32_t, 128> acc, int m, int n) const {
        const es::simd<float, 16> d = es::block_load<float, 16>(reinterpret_cast<const float*>(W + ::b70::xebit4_d_offset(N, K)) + n);
        const es::simd<float, 8> s = es::block_load<float, 8>(scale + m);
        es::simd<float, 128> y = acc;
        #pragma unroll
        for (int r = 0; r < 8; ++r) y.template select<16, 1>(r * 16) *= float(s[r]) * d;
        return y;
    }
};

template <int WM, int WN, int KC, class T>   // T: float, or half with the clamp of qwen4_hc::to_half (Wave-26W)
struct Gemm {
    using C = Core<WM, WN, KC, false>;
    static constexpr int COLS = 32 * WN;
    C core;
    T* Y;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<C::SLM>();
        const int ln = static_cast<int>(it.get_local_id(0)), lm = static_cast<int>(it.get_local_id(1));
        const int n0 = static_cast<int>(it.get_group(0)) * COLS, m0 = static_cast<int>(it.get_group(1)) * C::ROWS + lm * 32;
        es::simd<int32_t, 128> acc[C::MT * C::NT];
        core.run(acc, lm * WN + ln, ln, n0, m0);
        if (m0 >= core.M) return;
        if constexpr (std::is_same_v<T, float>) {
            #pragma unroll
            for (int i = 0; i < C::MT * C::NT; ++i) {
                const int m = m0 + i % C::MT * 8, n = n0 + ln * 32 + i / C::MT * 16;
                qwen4_hc::store_tile<float>(Y, core.N, core.M, m, n, core.scaled(acc[i], m, n));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) {
                const int m = m0 + i * 8, n = n0 + ln * 32;
                const es::simd<hf, 128> a = qwen4_hc::to_half<128>(core.scaled(acc[i], m, n));
                const es::simd<hf, 128> b = qwen4_hc::to_half<128>(core.scaled(acc[C::MT + i], m, n + 16));
                qwen4_hc::store_tile2(Y, core.N, core.M, m, n, a, b);
            }
        }
    }
};

// act [M, 512] = FP16(FWHT(silu(gate) * up)) with [gate, up] = X . W^T [M, 1024], for qwen4_pf::launch_down<true>.
// A work-group owns 128 gate and the matching up columns, which is one FWHT block.
template <int WM, int KC>
struct ShexpGateUp {
    static constexpr int WN = 8;
    using C = Core<WM, WN, KC, true>;
    static constexpr uint32_t ACT = C::ROWS * 128 * 4, SLM = C::SLM > ACT ? C::SLM : ACT;
    static_assert(SLM <= 128 * 1024 && C::ROWS / C::WG == 4);
    C core;
    const int8_t* signs;   // [512]
    hf* act;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int ln = static_cast<int>(it.get_local_id(0)), lm = static_cast<int>(it.get_local_id(1)), t = lm * WN + ln;
        const int n0 = static_cast<int>(it.get_group(0)) * 128, g0 = static_cast<int>(it.get_group(1)) * C::ROWS, m0 = g0 + lm * 32;
        es::simd<int32_t, 128> acc[C::MT * C::NT];
        core.run(acc, t, ln, n0, m0);
        es::barrier();   // the staging area becomes [row][128] FP32
        if (m0 < core.M) {
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) {
                const int m = m0 + i * 8, n = n0 + ln * 16;
                const es::simd<float, 128> g = core.scaled(acc[i], m, n), u = core.scaled(acc[C::MT + i], m, n + kSff);
                es::simd<float, 128> v = es::div_ieee(g, es::simd<float, 128>(1.0f + qdf2_fast::exp_simt<128>(-g))) * u;
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    es::slm_block_store<float, 16>(static_cast<uint32_t>(((lm * 32 + i * 8 + r) * 128 + ln * 16) * 4), v.template select<16, 1>(r * 16), kAl64);
            }
        }
        es::barrier();
        const es::simd<int8_t, 128> s = es::block_load<int8_t, 128>(signs + n0);
        #pragma unroll 1
        for (int r = t * 4; r < t * 4 + 4; ++r) {
            const int m = g0 + r;
            if (m >= core.M) return;
            es::simd<float, 128> v;
            v.template select<64, 1>(0)  = es::slm_block_load<float, 64>(static_cast<uint32_t>(r * 512), kAl64);
            v.template select<64, 1>(64) = es::slm_block_load<float, 64>(static_cast<uint32_t>(r * 512 + 256), kAl64);
            ::b70::detail::fwht_inplace_esimd<128>(v, s);
            es::block_store<hf, 128>(act + static_cast<size_t>(m) * kSff + n0, es::simd<hf, 128>(es::min(es::max(v, -65504.0f), 65504.0f)), kAl64);
        }
    }
};

template <int WM, int WN, int KC, class T>
inline sycl::event launch_gemm_tiled(sycl::queue& q, const uint8_t* W, const int8_t* X, const float* scale, T* Y, int N, int K, int M) {
    using G = Gemm<WM, WN, KC, T>;
    const size_t gn = static_cast<size_t>(N / G::COLS), gm = static_cast<size_t>((M + G::C::ROWS - 1) / G::C::ROWS);
    return q.parallel_for(sycl::nd_range<2>({gn * WN, gm * WM}, {WN, WM}), G{{W, X, scale, N, K, M}, Y});
}

// Fewer rows: at 64 to 128 the former path wins for N >= 4096, and for smaller N it is an FP16 kernel below 256.
inline int min_rows(int N) { return N >= 4096 ? 192 : 256; }
inline bool shape_ok(int N, int K, int M) {
    return N >= 512 && N % 32 == 0 && (K == 2048 || K == 4096) && M >= min_rows(N) && N < (1 << 22) && M < (1 << 24);   // 2D surface limits
}

// Y [M, N] = (scale . X) [M, K] . W^T. Pointers are 64-byte aligned; scale is readable up to a multiple of 32 rows.
inline sycl::event launch_gemm(sycl::queue& q, const uint8_t* W, const int8_t* X, const float* scale, float* Y, int N, int K, int M) {
    if (N >= 4096 && M <= 256) return launch_gemm_tiled<8, 1, 128>(q, W, X, scale, Y, N, K, M);
    return launch_gemm_tiled<16, 1, 256>(q, W, X, scale, Y, N, K, M);
}

// The same with FP16 results, for N >= 4096.
inline sycl::event launch_gemm_f16out(sycl::queue& q, const uint8_t* W, const int8_t* X, const float* scale, hf* Y, int N, int K, int M) {
    if (M <= 256) return launch_gemm_tiled<8, 1, 128>(q, W, X, scale, Y, N, K, M);
    return launch_gemm_tiled<16, 1, 256>(q, W, X, scale, Y, N, K, M);
}

// Fused [gate, up] weights [1024, 2048]; signs are those of the down projection.
inline sycl::event launch_shexp_gate_up(sycl::queue& q, const uint8_t* W, const int8_t* X, const float* scale, const int8_t* signs, hf* act, int M) {
    using G = ShexpGateUp<4, 64>;
    const size_t gm = static_cast<size_t>((M + G::C::ROWS - 1) / G::C::ROWS);
    return q.parallel_for(sycl::nd_range<2>({kSff / 128 * G::WN, gm * 4}, {G::WN, 4}), G{{W, X, scale, 2 * kSff, 2048, M}, signs, act});
}

} // namespace b70::qwen4_xb
#endif // B70_XE_LPG
