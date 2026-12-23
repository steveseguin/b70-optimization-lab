#pragma once
// Wave-26G: one-card Qwen4 prefill hyper-connection chain (combine -> down/inject -> up) on a single FP16 Xn.
//
// The former path wrote the normed residual twice (FP32 for hc_up, FP16 for hc_down), read the FP16 copy once per
// weight-column group, split K over work-groups and summed the parts in a second launch. Here:
//   - combine / norm write only the FP16 Xn, into the FP32 Xn buffer (first half of it);
//   - one work-group of hc_down owns a row tile and all 260 columns: it stages Xn in SLM once, sums its K split in
//     SLM, and writes FP16 SiLU(lo) into the FP32 lo buffer and the FP32 inject values directly;
//   - hc_up reads both, so the XMX scratch stays free for its own FP16 output (no relocation copy).
// The FP32 residual, the RMSNorm sums and cur stay FP32. Not bit-identical to the former path: hc_up multiplies the
// gate with the FP16 Xn, and K is summed in one or two parts.
// Xn outside the FP16 range is clamped to +-65504; NaN stays NaN.
//
// Launchers take raw pointers and return the event. The producer and the consumer of Xn must agree on its type:
// both ask Qwen4Graph::hc_prefill_fast(), and run_hc_mix_rank takes this path only when told that Xn is FP16.
// B70_QWEN4_HC_PREFILL_FAST=0 restores the former path.
#include "xe2_xebit4.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>

#ifndef B70_XE_LPG
namespace b70::qwen4_hc {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr int kE = 2048, kHc = 4, kXnK = kE * kHc, kLr = 256;
// Card 4, one combine + down + up cycle: 0.92-0.98x at 144..160 rows, 1.02-1.05x at 192, 1.11x at 224, 1.17-1.25x at
// 255..256, 1.3-1.45x at 512..1024, 1.56-1.63x at 2048.
inline constexpr int kMinRows = 192;

inline auto grf128() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
}

// Integer tests, so that no floating-point mode can fold the NaN case away.
inline constexpr uint32_t kHalfMaxBits = 0x477fe000u;   // 65504.0f

inline hf to_half(float v) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v), a = u & 0x7fffffffu;
    const bool clamp = a > kHalfMaxBits && a <= 0x7f800000u;
    return static_cast<hf>(clamp ? sycl::bit_cast<float>((u & 0x80000000u) | kHalfMaxBits) : v);
}

template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<hf, N> to_half(es::simd<float, N> v) {
    es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, N> a = u & 0x7fffffffu;
    const es::simd<uint32_t, N> top = (u & 0x80000000u) | kHalfMaxBits;
    u.merge(top, (a > kHalfMaxBits) & (a <= 0x7f800000u));
    const es::simd<float, N> c = u.template bit_cast_view<float>();
    return es::simd<hf, N>(c);
}

// Same polynomial as EsimdXmxHcUpPreMeanKernel (xe2_gemv.hpp).
SYCL_ESIMD_FUNCTION inline es::simd<float, 64> sigmoid64(es::simd<float, 64> x) {
    es::simd<float, 64> nx = es::min<float>(es::max<float>(-x, -88.0f), 88.0f);
    es::simd<float, 64> kf = es::rnde<float>(nx * 1.4426950408889634f);
    es::simd<int32_t, 64> ki(kf);
    es::simd<float, 64> r = (nx - kf * 0.693145751953125f) - kf * 1.4286068203094172e-6f;
    es::simd<float, 64> p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716337204f
        + r * (0.0416666679084301f + r * (0.008333333767950535f
        + r * (0.0013888889225199819f + r * 0.00019841270113829523f))))));
    es::simd<uint32_t, 64> sc = es::simd<uint32_t, 64>((ki + 127) << 23);
    es::simd<float, 64> ex = p * sc.bit_cast_view<float>();
    ex.merge(0.0f, -x < -88.0f);
    es::simd<float, 64> one = 1.0f;
    es::simd<float, 64> denom = one + ex;
    es::simd<float, 64> y = es::inv(denom);
    y = y + y * (one - denom * y);
    y.merge(0.0f, -x > 88.0f);
    return y;
}

// 16 K x 16 columns of int8 weights (4 transposed dwords per column) times d, in VNNI pairs. dd holds each column's d
// twice. The products round exactly as in EsimdXmxQ8PFp16Kernel.
SYCL_ESIMD_FUNCTION inline es::simd<hf, 256> vnni16(es::simd<uint32_t, 64> w4, es::simd<hf, 32> dd) {
    es::simd<hf, 256> b;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        es::simd<uint32_t, 16> u = w4.template select<16, 1>(w * 16);
        auto u16 = u.template bit_cast_view<uint16_t>();
        es::simd<uint16_t, 16> lo = u16.template select<16, 2>(0);
        es::simd<uint16_t, 16> hi = u16.template select<16, 2>(1);
        es::simd<int8_t, 32> lo8 = lo.template bit_cast_view<int8_t>();
        es::simd<int8_t, 32> hi8 = hi.template bit_cast_view<int8_t>();
        b.template select<32, 1>(w * 64)      = es::simd<hf, 32>(lo8) * dd;
        b.template select<32, 1>(w * 64 + 32) = es::simd<hf, 32>(hi8) * dd;
    }
    return b;
}

SYCL_ESIMD_FUNCTION inline es::simd<hf, 32> twice(es::simd<hf, 16> d) {
    es::simd<hf, 32> dd;
    dd.template select<16, 2>(0) = d;
    dd.template select<16, 2>(1) = d;
    return dd;
}

// 8 x 16 tile at (row m, column c) of a [M, width] matrix; rows from M on are not written.
template <class T>
SYCL_ESIMD_FUNCTION inline void store_tile(T* y, int width, int M, int m, int c, es::simd<T, 128> v) {
    if (m + 8 <= M) {
        const unsigned w = static_cast<unsigned>(width * sizeof(T)) - 1u;
        esx::lsc_store_2d<T, 16, 8>(y, w, static_cast<unsigned>(M) - 1u, w, c, m, v);
        return;
    }
    #pragma unroll 1
    for (int r = 0; r < 8; ++r)
        if (m + r < M)
            es::block_store<T, 16>(y + static_cast<size_t>(m + r) * width + c, es::simd<T, 16>(v.template select<16, 1>(r * 16)));
}

// Two such FP16 tiles side by side, a at column c and b at c + 16. c is a multiple of 32, so every store covers whole
// cache lines: a store of one 16-column tile is half a line, and two threads that share lines this way lose more than
// FP16 saves.
SYCL_ESIMD_FUNCTION inline void store_tile2(hf* y, int width, int M, int m, int c, es::simd<hf, 128> a, es::simd<hf, 128> b) {
    es::simd<hf, 256> v;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        v.template select<16, 1>(r * 32)      = a.template select<16, 1>(r * 16);
        v.template select<16, 1>(r * 32 + 16) = b.template select<16, 1>(r * 16);
    }
    if (m + 8 <= M) {
        const unsigned w = static_cast<unsigned>(width * sizeof(hf)) - 1u;
        esx::lsc_store_2d<hf, 32, 8>(y, w, static_cast<unsigned>(M) - 1u, w, c, m, v);
        return;
    }
    #pragma unroll 1
    for (int r = 0; r < 8; ++r)
        if (m + r < M)
            es::block_store<hf, 32>(y + static_cast<size_t>(m + r) * width + c, es::simd<hf, 32>(v.template select<32, 1>(r * 32)));
}

// ---------------------------------------------------------------------------------------------------------------------
// res[m, s] += block[m] * 2 sigmoid(inject[m, s]); xn[m, s] = rmsnorm(res[m, s]) * w[s]. Same arithmetic as
// HcPostCombineAndNorm2048Kernel (COMBINE) and launch_hc_grouped_rmsnorm (!COMBINE), so res keeps its bits.
template <bool COMBINE>
struct HcNormFp16Base {
    static constexpr int SG = 16, NSG = 16, WG = NSG * SG;
    float* res;
    const float *block, *inject, *w_norm;
    hf* xn;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int ms    = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int m = ms / kHc, s = ms % kHc;

        sycl::float4* r4       = reinterpret_cast<sycl::float4*>(res + static_cast<size_t>(ms) * kE);
        const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(w_norm + static_cast<size_t>(s) * kE);
        sycl::float4 v0 = r4[tid];
        sycl::float4 v1 = r4[tid + 256];
        if constexpr (COMBINE) {
            const float g = 2.0f / (1.0f + sycl::exp(-inject[ms]));
            const sycl::float4* b4 = reinterpret_cast<const sycl::float4*>(block + static_cast<size_t>(m) * kE);
            const sycl::float4 b0 = b4[tid];
            const sycl::float4 b1 = b4[tid + 256];
            v0 = sycl::float4(v0.x() + b0.x() * g, v0.y() + b0.y() * g, v0.z() + b0.z() * g, v0.w() + b0.w() * g);
            v1 = sycl::float4(v1.x() + b1.x() * g, v1.y() + b1.y() * g, v1.z() + b1.z() * g, v1.w() + b1.w() * g);
            r4[tid]       = v0;
            r4[tid + 256] = v1;
        }
        const float acc = v0.x() * v0.x() + v0.y() * v0.y() + v0.z() * v0.z() + v0.w() * v0.w()
                        + v1.x() * v1.x() + v1.y() * v1.y() + v1.z() * v1.z() + v1.w() * v1.w();
        const float part = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) ssum[sg_id] = part;
        it.barrier(sycl::access::fence_space::local_space);
        const float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
        const float inv = sycl::rsqrt(tot * (1.0f / 2048.0f) + eps);

        const sycl::float4 n0 = w4[tid];
        const sycl::float4 n1 = w4[tid + 256];
        sycl::half4* h4 = reinterpret_cast<sycl::half4*>(xn + static_cast<size_t>(ms) * kE);
        h4[tid]       = sycl::half4(to_half(v0.x() * inv * n0.x()), to_half(v0.y() * inv * n0.y()),
                                    to_half(v0.z() * inv * n0.z()), to_half(v0.w() * inv * n0.w()));
        h4[tid + 256] = sycl::half4(to_half(v1.x() * inv * n1.x()), to_half(v1.y() * inv * n1.y()),
                                    to_half(v1.z() * inv * n1.z()), to_half(v1.w() * inv * n1.w()));
    }
};
using HcCombineNormFp16OnlyKernel = HcNormFp16Base<true>;
using HcNormFp16OnlyKernel        = HcNormFp16Base<false>;

inline sycl::event launch_combine_norm(sycl::queue& q, float* res, const float* block, const float* inject,
                                       const float* w_norm, hf* xn, int M, float eps) {
    using K = HcCombineNormFp16OnlyKernel;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(K::NSG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kHc * K::WG, K::WG),
                       K{res, block, inject, w_norm, xn, eps, ssum});
    });
}

// Reads res only.
inline sycl::event launch_norm(sycl::queue& q, const float* res, const float* w_norm, hf* xn, int M, float eps) {
    using K = HcNormFp16OnlyKernel;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ssum(K::NSG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * kHc * K::WG, K::WG),
                       K{const_cast<float*>(res), nullptr, nullptr, w_norm, xn, eps, ssum});
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// [8 MT rows] x [all 256 lo columns, plus the 4 inject columns] of Xn . W^T. A work-group has KS teams of one thread
// per 16 CT columns; a team owns 1 / KS of K. It copies KB columns of Xn at a time into SLM, two buffers in turn, so the
// next block loads while the current one is multiplied and each block costs one barrier. CT = 2 feeds two DPAS from
// every SLM tile: with one, SLM reads are the limit.
// Rows from M on read as zero (2D surface bound) and are not written. No thread leaves before its last barrier.
template <int MT, int CT, int KS, int KB, bool INJECT>
struct HcDownInjectSlmFp16Kernel {
    static constexpr int COLS = CT * 16, LO_T = kLr / COLS, NT = LO_T + INJECT, WG = NT * KS, ROWS = MT * 8;
    static constexpr int N = INJECT ? kLr + kHc : kLr, BLOCKS = kXnK / KB, ROUNDS = (BLOCKS + KS - 1) / KS;
    static constexpr uint32_t A_BYTES = ROWS * KB * 2, PART_BYTES = MT * CT * 512;
    static constexpr uint32_t SLM_A = 2 * KS * A_BYTES, SLM_P = (KS - 1) * NT * PART_BYTES;
    static constexpr uint32_t SLM = SLM_A > SLM_P ? SLM_A : SLM_P;
    static_assert(WG <= 64 && SLM <= 128 * 1024 && (KB == 128 || KB == 256) && (CT == 1 || CT == 2));
    const uint8_t* W;
    const hf* xn;
    hf* lo;
    float* inject;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    // Units of 8 rows x 32 K, dealt to the lo threads of the team. SLM: [K / 16][MT] tiles of 8 x 16.
    SYCL_ESIMD_FUNCTION void stage(int cn, int m0, int k0, uint32_t buf) const {
        constexpr unsigned pitch = kXnK * 2 - 1u;
        if (cn >= LO_T) return;
        #pragma unroll 1
        for (int u = cn; u < MT * (KB / 32); u += LO_T) {
            const int mi = u % MT, kb = u / MT;
            es::simd<hf, 256> a = esx::lsc_load_2d<hf, 32, 8, 1, false, false>(
                xn, pitch, static_cast<unsigned>(M) - 1u, pitch, k0 + kb * 32, m0 + mi * 8);
            auto v = a.template bit_cast_view<hf, 8, 32>();
            es::simd<hf, 128> t0 = v.template select<8, 1, 16, 1>(0, 0);
            es::simd<hf, 128> t1 = v.template select<8, 1, 16, 1>(0, 16);
            es::slm_block_store<hf, 128>(buf + static_cast<uint32_t>((kb * 2 + 0) * MT + mi) * 256u, t0, es::properties{es::alignment<64>});
            es::slm_block_store<hf, 128>(buf + static_cast<uint32_t>((kb * 2 + 1) * MT + mi) * 256u, t1, es::properties{es::alignment<64>});
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int lid = static_cast<int>(it.get_local_id(0));
        const int cn = lid % NT, ks = lid / NT;
        const int m0 = static_cast<int>(it.get_group(0)) * ROWS, n0 = cn * COLS;
        const int b0 = ks * ROUNDS;
        const uint32_t abuf = static_cast<uint32_t>(ks) * 2u * A_BYTES;
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const uint32_t* D32 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * kXnK);
        constexpr unsigned wp = kXnK - 1u, dp = kXnK / 16 - 1u, wh = N - 1u;

        es::simd<float, 128> acc[MT * CT];
        #pragma unroll
        for (int i = 0; i < MT * CT; ++i) acc[i] = 0.0f;

        if (b0 < BLOCKS) stage(cn, m0, b0 * KB, abuf);
        es::barrier();
        #pragma unroll 1
        for (int i = 0; i < ROUNDS; ++i) {
            const int b = b0 + i;
            if (i + 1 < ROUNDS && b + 1 < BLOCKS) stage(cn, m0, (b + 1) * KB, abuf + static_cast<uint32_t>((i + 1) & 1) * A_BYTES);
            if (b < BLOCKS) {
                const uint32_t buf = abuf + static_cast<uint32_t>(i & 1) * A_BYTES;
                es::simd<uint32_t, KB / 64 * COLS> d = esx::lsc_load_2d<uint32_t, KB / 64, COLS, 1, true, false>(
                    D32, dp, wh, dp, b * (KB / 64), n0);
                #pragma unroll 1
                for (int j = 0; j < KB / 32; ++j) {
                    es::simd<uint32_t, 8 * COLS> w = esx::lsc_load_2d<uint32_t, 8, COLS, 1, true, false>(
                        W32, wp, wh, wp, b * (KB / 4) + j * 8, n0);   // [8 dwords of K][COLS]
                    es::simd<uint32_t, COLS> d2 = d.template select<COLS, 1>((j >> 1) * COLS);
                    es::simd<uint16_t, COLS> d16 = d2 >> ((j & 1) * 16);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<hf, 256> v[CT];
                        #pragma unroll
                        for (int c = 0; c < CT; ++c) {
                            es::simd<uint32_t, 64> w4;
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) w4.template select<16, 1>(k * 16) = w.template select<16, 1>((h * 4 + k) * COLS + c * 16);
                            es::simd<uint16_t, 16> dc = d16.template select<16, 1>(c * 16);
                            v[c] = vnni16(w4, twice(dc.template bit_cast_view<hf>()));
                        }
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            const es::simd<hf, 128> a = es::slm_block_load<hf, 128>(buf + static_cast<uint32_t>((j * 2 + h) * MT + mi) * 256u, al);
                            #pragma unroll
                            for (int c = 0; c < CT; ++c) acc[c * MT + mi] = xmx::dpas<8, 8, float>(acc[c * MT + mi], v[c], a);
                        }
                    }
                }
            }
            es::barrier();
        }

        if constexpr (KS > 1) {   // the activation buffers are free now
            if (ks > 0) {
                const uint32_t p = static_cast<uint32_t>((ks - 1) * NT + cn) * PART_BYTES;
                #pragma unroll
                for (int i = 0; i < MT * CT; ++i) es::slm_block_store<float, 128>(p + i * 512u, acc[i], al);
            }
            es::barrier();
            if (ks > 0) return;
            #pragma unroll 1
            for (int k = 1; k < KS; ++k)
                #pragma unroll
                for (int i = 0; i < MT * CT; ++i)
                    acc[i] += es::slm_block_load<float, 128>(static_cast<uint32_t>((k - 1) * NT + cn) * PART_BYTES + i * 512u, al);
        }
        #pragma unroll
        for (int i = 0; i < MT * CT; ++i) {
            const int m = m0 + (i % MT) * 8;
            es::simd<float, 128> sv = acc[i] * 0.25f;
            if (cn < LO_T) {
                es::simd<float, 128> g;
                g.template select<64, 1>(0)  = sigmoid64(sv.template select<64, 1>(0));
                g.template select<64, 1>(64) = sigmoid64(sv.template select<64, 1>(64));
                g *= sv;
                store_tile<hf>(lo, kLr, M, m, n0 + (i / MT) * 16, to_half<128>(g));
            } else if constexpr (INJECT) {
                if (i >= MT) return;
                es::simd<float, 32> v = sv.template bit_cast_view<float, 8, 16>().template select<8, 1, 4, 1>(0, 0);
                if (m + 8 <= M) {
                    es::block_store<float, 32>(inject + m * kHc, v);
                } else {
                    #pragma unroll 1
                    for (int r = 0; r < 8; ++r)
                        if (m + r < M) es::block_store<float, 4>(inject + (m + r) * kHc, es::simd<float, 4>(v.template select<4, 1>(r * 4)));
                }
            }
        }
    }
};

template <int MT, int CT, int KS, int KB>
inline sycl::event launch_down_tiled(sycl::queue& q, const uint8_t* W, const hf* xn, hf* lo, float* inject, int M) {
    const auto go = [&](auto k) {
        using K = decltype(k);
        const size_t groups = static_cast<size_t>((M + K::ROWS - 1) / K::ROWS);
        return q.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), k);
    };
    return inject ? go(HcDownInjectSlmFp16Kernel<MT, CT, KS, KB, true>{W, xn, lo, inject, M})
                  : go(HcDownInjectSlmFp16Kernel<MT, CT, KS, KB, false>{W, xn, lo, inject, M});
}

// Largest tile that still gives every Xe core of a B70 (32) a work-group.
inline sycl::event launch_down(sycl::queue& q, const uint8_t* W, const hf* xn, hf* lo, float* inject, int M) {
    if (M > 1024) return launch_down_tiled<8, 1, 2, 128>(q, W, xn, lo, inject, M);
    if (M > 512)  return launch_down_tiled<4, 1, 3, 256>(q, W, xn, lo, inject, M);
    if (M > 256)  return launch_down_tiled<2, 2, 4, 256>(q, W, xn, lo, inject, M);
    return launch_down_tiled<1, 1, 3, 256>(q, W, xn, lo, inject, M);
}

// ---------------------------------------------------------------------------------------------------------------------
// cur = mean over s of xn[s] * sigmoid(lo . up[s]). EsimdXmxHcUpPreMeanKernel (FWHT = false) and
// EsimdXmxHcUpPreMeanFwhtKernel (true) with an FP16 Xn and a cheaper weight decode; the gate bits are unchanged.
//   FWHT:  packed = rotated FP16 cur [Mpad, E], rows from M on are +0.
//   !FWHT: packed = FP16 cur [M, E], or null.
template <bool FWHT>
struct HcUpPreMeanFp16XnKernel {
    static constexpr int MT = 4, WG_N = 8, ROWS = MT * 8;
    const uint8_t* W;
    const hf *lo, *xn;
    const int8_t* signs;
    float* cur;
    hf* packed;
    int M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        if constexpr (FWHT) es::slm_init<8 * 128 * 4>();
        const int ln = static_cast<int>(it.get_local_id(0));
        const int c0 = static_cast<int>(it.get_group(0)) * (WG_N * 16), e0 = c0 + ln * 16;
        const int m0 = static_cast<int>(it.get_group(1)) * ROWS;
        if (m0 >= M) {   // the same for the whole work-group, before any barrier
            if constexpr (FWHT) {
                const es::simd<hf, 128> z = static_cast<hf>(0.0f);
                #pragma unroll 1
                for (int r = m0 + ln; r < m0 + ROWS; r += 8)
                    if (r < Mpad) es::block_store<hf, 128>(packed + static_cast<size_t>(r) * kE + c0, z, al);
            }
            return;
        }
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const hf* D = reinterpret_cast<const hf*>(W + static_cast<size_t>(kXnK) * kLr);
        constexpr unsigned wp = kLr - 1u, wh = kXnK - 1u, lp = kLr * 2 - 1u, xp = kXnK * 2 - 1u;
        const unsigned mh = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> sum[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) sum[mi] = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < kHc; ++s) {
            const int n0 = s * kE + e0;
            es::simd<float, 128> g[MT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) g[mi] = 0.0f;
            es::simd<hf, 128> d = es::block_load<hf, 128>(D + static_cast<size_t>(n0) * 8, al);   // [16 columns][8 blocks]
            #pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, wp, wh, wp, b * 8, n0);
                const es::simd<hf, 32> dd = twice(d.template select<16, 8>(b));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const es::simd<hf, 256> v = vnni16(w.template select<64, 1>(h * 64), dd);
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        const es::simd<hf, 128> a = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                            lo, lp, mh, lp, b * 32 + h * 16, m0 + mi * 8);
                        g[mi] = xmx::dpas<8, 8, float>(g[mi], v, a);
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const es::simd<hf, 128> xh = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(xn, xp, mh, xp, n0, m0 + mi * 8);
                es::simd<float, 128> x(xh);
                es::simd<float, 128> sig;
                sig.template select<64, 1>(0)  = sigmoid64(g[mi].template select<64, 1>(0));
                sig.template select<64, 1>(64) = sigmoid64(g[mi].template select<64, 1>(64));
                sum[mi] += x * sig;
            }
        }

        if constexpr (!FWHT) {
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                es::simd<float, 128> v = sum[mi] * 0.25f;
                store_tile<float>(cur, kE, M, m0 + mi * 8, e0, v);
                if (packed) store_tile<hf>(packed, kE, M, m0 + mi * 8, e0, to_half<128>(v));
            }
        } else {
            const es::simd<int8_t, 128> sg = es::block_load<int8_t, 128>(signs + c0);
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                es::simd<float, 128> v = sum[mi] * 0.25f;
                store_tile<float>(cur, kE, M, m0 + mi * 8, e0, v);
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    es::slm_block_store<float, 16>(static_cast<uint32_t>(r * 512 + ln * 64), es::simd<float, 16>(v.template select<16, 1>(r * 16)));
                es::barrier();
                const int m = m0 + mi * 8 + ln;   // this thread rotates one row of 128 columns
                if (m < Mpad) {
                    es::simd<hf, 128> out = static_cast<hf>(0.0f);
                    if (m < M) {
                        es::simd<float, 128> row = es::slm_block_load<float, 128>(static_cast<uint32_t>(ln * 512));
                        ::b70::detail::fwht_inplace_esimd<128>(row, sg);
                        out = to_half<128>(row);
                    }
                    es::block_store<hf, 128>(packed + static_cast<size_t>(m) * kE + c0, out, al);
                }
                if (mi + 1 < MT) es::barrier();   // the next tile overwrites the rows just read
            }
        }
    }
};

// FWHT: Mpad is a multiple of 32 (xebit4_xmx_mpad). Otherwise pass Mpad = M rounded up to 32.
template <bool FWHT>
inline sycl::event launch_up(sycl::queue& q, const uint8_t* W, const hf* lo, const hf* xn, const int8_t* signs,
                             float* cur, hf* packed, int M, int Mpad) {
    using K = HcUpPreMeanFp16XnKernel<FWHT>;
    return q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(kE / 16), static_cast<size_t>(Mpad / K::ROWS)}, {K::WG_N, 1}),
                          K{W, lo, xn, signs, cur, packed, M, Mpad});
}

} // namespace b70::qwen4_hc
#endif // B70_XE_LPG
