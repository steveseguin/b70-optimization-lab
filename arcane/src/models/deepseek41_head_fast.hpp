#pragma once
// Wave-28K: the 129,280 x 5,120 Q6_K output.weight of DeepSeek-V4.1 for 9..32 rows in one launch. The shipped
// launch_dense_dpas_m8 runs once per 8 rows and reads the 543 MB weight again each time. Here one thread owns 16 columns
// and two, three or four 8-row panels, so every weight byte is read once per call.
//
// Bit-identical (0-ULP) to the shipped kernel: same FP16 activations, same DPAS sums over 16 K, same order of additions.
// The shipped work-group gives K block b to thread b % 8 and adds the eight partial sums at the end; one thread forms
// them here one after another (the running total waits in SLM). The weight stays the in-place XMX tile layout.
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#endif
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace b70::dsv41_head_fast {

inline constexpr int kN = 129280, kK = 5120, kMinM = 9, kMaxM = 32;
inline constexpr size_t kWeightBytes = size_t(kN) * (kK / 256) * 210;

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)

namespace dp  = ::b70::dense_kquant_iq4xs_dpas;
namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

struct Grf128 {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// The clamp and rounding of dp::load_x_tile_hf, once per row instead of once per 16 columns. 256 values per thread.
struct PackKernel : Grf128 {
    const float* x;
    hf* p;
    PackKernel(const float* x_, hf* p_) : x(x_), p(p_) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t at = it.get_global_id(0) * 256;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const es::simd<float, 64> v = es::block_load<float, 64>(x + at + i * 64, al);
            es::block_store<hf, 64>(p + at + i * 64, es::simd<hf, 64>(es::min(es::max(v, -65504.0f), 65504.0f)), al);
        }
    }
};

// MT 8-row panels x 16 columns per thread. T: hf (packed rows) or float (converted in registers).
template <int MT, class T>
struct HeadKernel : Grf128 {
    static constexpr int NB = kK / 256, SPLIT = 8, TILE = 840;   // dwords: 512 low nibbles, 256 high pairs, 64 scales, 8 d
    const uint32_t* w;
    const T* x;      // [M][kK]
    float* y;        // [M][kN]
    int M;
    HeadKernel(const uint32_t* w_, const T* x_, float* y_, int m) : w(w_), x(x_), y(y_), M(m) {}

    ESIMD_INLINE es::simd<hf, 128> rows(unsigned xw, unsigned xh, int k, int m) const SYCL_ESIMD_FUNCTION {
        const es::simd<T, 128> v = esx::lsc_load_2d<T, 16, 8, 1, false, false>(x, xw, xh, xw, k, m);
        if constexpr (std::is_same_v<T, hf>) return v;
        else return es::simd<hf, 128>(es::min(es::max(v, -65504.0f), 65504.0f));
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<MT * 512>();
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t tile = it.get_global_id(0);
        const unsigned xw = unsigned(kK * sizeof(T)) - 1u, xh = unsigned(M) - 1u;
        es::simd<float, 128> acc[MT];
        #pragma unroll 1
        for (int s = 0; s < SPLIT; ++s) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
            #pragma unroll 1
            for (int g = s * 2; g < NB * 2; g = (g & 1) ? g + SPLIT * 2 - 1 : g + 1) {   // 128 K: both halves of block s, s + 8, ..
                const int h = g & 1;
                const uint32_t* t = w + (tile * NB + size_t(g >> 1)) * TILE;
                es::simd<uint32_t, 128> qh = dp::load_stream_cached<uint32_t, 128>(t + 512 + h * 128);
                es::simd<uint32_t, 32> sc = dp::load_stream_cached<uint32_t, 32>(t + 768 + h * 32);
                es::simd<uint32_t, 8> du = dp::load_stream_cached<uint32_t, 8>(t + 832);
                const es::simd<float, 16> dv = es::simd<hf, 16>(du.template bit_cast_view<hf>());
                es::simd<uint32_t, 128> ql[2];
                ql[0] = dp::load_stream_cached<uint32_t, 128>(t + h * 256);
                ql[1] = dp::load_stream_cached<uint32_t, 128>(t + h * 256 + 128);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {   // 16 K
                    const int hi = u >> 2, l = (u >> 1) & 1, e = (u & 1) * 64;
                    es::simd<hf, 128> a[MT];    // rows from M on read as zero and are not stored
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) a[i] = rows(xw, xh, g * 128 + u * 16, i * 8);
                    es::simd<hf, 256> b;
                    dp::unpack_q6k_vnni_16(ql[l].template select<16, 1>(e), ql[l].template select<16, 1>(e + 16),
                                           ql[l].template select<16, 1>(e + 32), ql[l].template select<16, 1>(e + 48),
                                           qh.template select<16, 1>(e), qh.template select<16, 1>(e + 16),
                                           qh.template select<16, 1>(e + 32), qh.template select<16, 1>(e + 48),
                                           hi * 4, hi * 4 + l * 2, b);
                    const es::simd<int8_t, 16> s8 =
                        sc.template bit_cast_view<int8_t>().template select<16, 4>(hi * 64 + l * 2 + (u & 1));
                    const es::simd<float, 16> sd = es::simd<float, 16>(s8) * dv;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        dp::scale_acc_rc<8>(acc[i], xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), b, a[i]), sd);
                }
            }
            // total = partial 0, then += partial 1 .. 7.
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                const uint32_t o = uint32_t(i) * 512u;
                if (s > 0) {
                    acc[i].template select<64, 1>(0) += es::slm_block_load<float, 64>(o, al);
                    acc[i].template select<64, 1>(64) += es::slm_block_load<float, 64>(o + 256u, al);
                }
                if (s + 1 < SPLIT) {
                    es::slm_block_store<float, 64>(o, acc[i].template select<64, 1>(0), al);
                    es::slm_block_store<float, 64>(o + 256u, acc[i].template select<64, 1>(64), al);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MT * 8; ++m)
            if (m < M)
                es::block_store<float, 16>(y + size_t(m) * kN + tile * 16, acc[m / 8].template select<16, 1>(m % 8 * 16), al);
    }
};

template <class T>
inline void launch(sycl::queue& q, const uint32_t* w, const T* x, float* y, int M) {
    const sycl::nd_range<1> r(size_t(kN / 16), 1);
    if (M <= 16)      ::b70::prof_emit(q.parallel_for(r, HeadKernel<2, T>(w, x, y, M)));
    else if (M <= 24) ::b70::prof_emit(q.parallel_for(r, HeadKernel<3, T>(w, x, y, M)));
    else              ::b70::prof_emit(q.parallel_for(r, HeadKernel<4, T>(w, x, y, M)));
}

inline bool span_ok(const void* p, size_t n) noexcept {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return a != 0 && (a & 63u) == 0 && n <= std::numeric_limits<uintptr_t>::max() - a;
}
inline bool apart(const void* p, size_t n, const void* r, size_t m) noexcept {   // after span_ok on both
    const uintptr_t a = reinterpret_cast<uintptr_t>(p), b = reinterpret_cast<uintptr_t>(r);
    return a + n <= b || b + m <= a;
}

#endif

// y [M][129280] = x [M][5120] . W^T, W the XMX-repacked Q6_K output.weight, M = 9 .. 32. scratch: M * 5120 FP16.
// All pointers 64-byte aligned, nothing overlaps y or scratch. False: nothing was submitted.
[[nodiscard]] inline bool try_head(sycl::queue& q, const uint8_t* W, const float* x, sycl::half* scratch, float* y, int M,
                                   int N, int K) {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
    (void)q; (void)W; (void)x; (void)scratch; (void)y; (void)M; (void)N; (void)K;
    return false;
#else
    if (M < kMinM || M > kMaxM || N != kN || K != kK || !q.is_in_order()) return false;
    const size_t xb = size_t(M) * kK * sizeof(float), sb = size_t(M) * kK * sizeof(hf), yb = size_t(M) * kN * sizeof(float);
    if (!span_ok(W, kWeightBytes) || !span_ok(x, xb) || !span_ok(scratch, sb) || !span_ok(y, yb) ||
        !apart(y, yb, W, kWeightBytes) || !apart(y, yb, x, xb) || !apart(y, yb, scratch, sb) ||
        !apart(scratch, sb, W, kWeightBytes) || !apart(scratch, sb, x, xb))
        return false;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M) * (kK / 256), 4), PackKernel(x, scratch)));
    launch<hf>(q, reinterpret_cast<const uint32_t*>(W), scratch, y, M);
    return true;
#endif
}

}  // namespace b70::dsv41_head_fast
