#pragma once
// Wave-26Z: FP16 q, k, v and recurrence output between the fused conv1d, gdn_step and the gated norm of the flat Qwen4
// prefill (S = 128, one card).
//
// The recurrence reads Q, K, V and writes its output: 100 MB of FP32 per layer at 2048 rows, which bounds the kernel
// (a bare copy of that volume takes 3/4 of its time). With FP16 on all four:
//   ConvF16   qwen4_pf::Conv on an FP16 projection, but q, k, v are stored as FP16. Same FP32 arithmetic, one rounding.
//   step      qwen4_gdn_fast::Kernel<32, half>. It rounded Q and K to FP16 already, so only V and the output lose bits.
//   NormF16   qwen4_xb::FromNorm on an FP16 recurrence output: same arithmetic, INT8 rows for either output projection.
// The FP16 rows take the first half of the FP32 buffers; no memory is added. Not bit-identical to the FP32 chain, so
// Lossless and verify modes never take it. B70_QWEN4_GDN_STEP_V2=0 restores the FP32 chain.
#include "qwen4_gdn_prefill_fast.hpp"
#include "qwen4_xb_prefill_fast.hpp"

#ifndef B70_XE_LPG
namespace b70::qwen4_gdn_v2 {

namespace es = sycl::ext::intel::esimd;
using hf = sycl::half;
using qwen4_gdn_fast::to_half;
using Step = qwen4_gdn_fast::ArgsT<hf>;
inline constexpr auto kAl64 = es::properties{es::alignment<64>};

// qwen4_pf::Conv<R, half> with FP16 results; a head is 256 B, so every store is made of whole cache lines.
template <int R = 8>
struct ConvF16 {
    static_assert(R % 4 == 0);
    static constexpr int S = 128;
    const hf* x;
    const float *w, *st;
    hf *q, *k, *v;
    int stride, M, hk, hv;
    float eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }

    SYCL_ESIMD_FUNCTION es::simd<float, S> row(int m, int c) const {
        return es::simd<float, S>(es::block_load<hf, S>(x + static_cast<size_t>(m) * stride + c, kAl64));
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int h = static_cast<int>(it.get_global_id(1)), m0 = static_cast<int>(it.get_global_id(0)) * R, c = h * S;
        if (m0 >= M || h >= 2 * hk + hv) return;
        es::simd<float, S> w0, w1, w2, w3;
        #pragma unroll 1
        for (int i = 0; i < S; i += 32) {
            es::simd<float, 128> t = es::block_load<float, 128>(w + static_cast<size_t>(c + i) * 4, kAl64);
            w0.template select<32, 1>(i) = t.template select<32, 4>(0);
            w1.template select<32, 1>(i) = t.template select<32, 4>(1);
            w2.template select<32, 1>(i) = t.template select<32, 4>(2);
            w3.template select<32, 1>(i) = t.template select<32, 4>(3);
        }
        // Row m lives in s[m & 3]; m0 is a multiple of 4, so every index below is a constant.
        es::simd<float, S> s[4];
        if (m0 == 0) {
            #pragma unroll 1
            for (int i = 0; i < S; i += 32) {
                es::simd<float, 96> t;
                t.template select<64, 1>(0)  = es::block_load<float, 64>(st + static_cast<size_t>(c + i) * 3);
                t.template select<32, 1>(64) = es::block_load<float, 32>(st + static_cast<size_t>(c + i) * 3 + 64);
                s[1].template select<32, 1>(i) = t.template select<32, 3>(0);
                s[2].template select<32, 1>(i) = t.template select<32, 3>(1);
                s[3].template select<32, 1>(i) = t.template select<32, 3>(2);
            }
        } else {
            s[1] = row(m0 - 3, c);
            s[2] = row(m0 - 2, c);
            s[3] = row(m0 - 1, c);
        }
        const bool norm = h < 2 * hk;
        const int width = (norm ? hk : hv) * S;
        hf* out = (h < hk ? q : norm ? k : v) + c - (h < hk ? 0 : norm ? hk : 2 * hk) * S;
        #pragma unroll 1
        for (int b = 0; b < R; b += 4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int m = m0 + b + j;
                if (m >= M) return;
                s[j] = row(m, c);
                const es::simd<float, S> y = s[(j + 1) & 3] * w0 + s[(j + 2) & 3] * w1 + s[(j + 3) & 3] * w2 + s[j] * w3;
                es::simd<float, S> act = y / (1.0f + es::exp(es::simd<float, S>(-y)));
                if (norm) {
                    const float sum = es::reduce<float>(es::simd<float, S>(act * act), std::plus<>());
                    act *= float(es::rsqrt(es::simd<float, 1>(sum + eps))[0]);
                }
                es::block_store<hf, S>(out + static_cast<size_t>(m) * width, to_half<S>(act), kAl64);
            }
        }
    }
};

// Like qwen4_pf::launch_conv: `emit` gets the convolution, the state update is returned.
template <int R, class Emit>
inline sycl::event launch_conv(sycl::queue& q, const ConvF16<R>& k, float* conv_state, Emit&& emit) {
    const size_t rows = static_cast<size_t>((k.M + R - 1) / R), heads = static_cast<size_t>(2 * k.hk + k.hv);
    emit(q.parallel_for(sycl::nd_range<2>({rows, (heads + 7) / 8 * 8}, {1, 8}), k));
    const int dim = static_cast<int>(heads) * ConvF16<R>::S;
    return q.parallel_for(sycl::nd_range<1>((dim / 64 + 7) / 8 * 8, 8), qwen4_pf::ConvState<hf>{k.x, conv_state, k.stride, k.M, dim});
}

// qwen4_xb::FromNorm (ROT: with the FWHT of a XeBit4 projection) and qwen4_xb::NormRows for FP16 x and z.
template <bool ROT>
struct NormF16 {
    using T = float;
    static constexpr int CH = 512;
    const hf *x, *z;          // [M, K]; z starts at its first column of row 0 and has its own row stride
    int z_stride, K;
    const float* weight;      // [128]
    const int8_t* signs;      // ROT only
    float eps;
    SYCL_ESIMD_FUNCTION auto load(size_t o, int k) const {
        const es::simd<float, 128> v = es::block_load<hf, 128>(x + o, kAl64);
        const es::simd<float, 128> zv = es::block_load<hf, 128>(z + (o - k) / K * z_stride + k, kAl64);
        const float sum = es::reduce<float>(es::simd<float, 128>(v * v), std::plus<>());
        const es::simd<float, 1> inv = es::rsqrt(es::simd<float, 1>(sum * (1.0f / 128.0f) + eps));
        const es::simd<float, 128> den = 1.0f + qdf2_fast::exp_simt<128>(-zv);
        es::simd<float, 128> y = v * float(inv[0]) * es::block_load<float, 128>(weight) * es::div_ieee(es::simd<float, 128>(1.0f), den);
        if constexpr (ROT) {
            ::b70::detail::fwht_inplace_esimd<128>(y, es::block_load<int8_t, 128>(signs + k));
            return es::simd<hf, 128>(es::min(es::max(y, -65504.0f), 65504.0f));
        } else {
            return y;
        }
    }
};
// INT8 rows y [M, K] and scales [M] for a XeBit4 (signs) or a Q8_0_P (no signs) output projection.
inline sycl::event launch_norm_quant(sycl::queue& q, const hf* x, const hf* z, int z_stride, const float* weight, const int8_t* signs,
                                     int8_t* y, float* scale, int K, int M, float eps) {
    if (signs) return qwen4_xb::launch_quant_from(q, NormF16<true>{x, z, z_stride, K, weight, signs, eps}, y, scale, K, M);
    return qwen4_q8p::launch_quant_from<512>(q, NormF16<false>{x, z, z_stride, K, weight, nullptr, eps}, y, scale, K, M);
}

} // namespace b70::qwen4_gdn_v2
#endif // B70_XE_LPG
