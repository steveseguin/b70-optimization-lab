#pragma once
// TensorFold #7484 motivates local quarter sums. Arcane's two BF16 activation
// planes, not the MLX activation format, define the DPAS stream.
#include <cstddef>
#include <cstdint>
#ifndef B70_SHARED_HOST_ONLY
#include "platform.hpp"
#include "xe2_gemv.hpp"
#endif

namespace b70::m7::router {
inline constexpr int N = 256, K = 2048, KT = 16, Q = K / 4, MT = 16, NT = 32;
constexpr int padded(int m) { return ((m + MT - 1) / MT) * MT; }
constexpr int groups(int m) { return (m + 2 * MT - 1) / (2 * MT); }
constexpr bool shape(int m, int n, int k) { return m >= 33 && m <= 2048 && n == N && k == K; }

#ifndef B70_SHARED_HOST_ONLY
using BF = sycl::ext::oneapi::bfloat16;
struct Quarters {
    const uint32_t* w;
    const BF* planes;
    float* out;
    size_t plane;
    int m;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace mem = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        const int col = int(it.get_global_id(0)) * NT;
        const int row = int(it.get_global_id(1)) * MT;
        if (row >= m) return;
        constexpr unsigned pitch = K * sizeof(BF) - 1;
        constexpr unsigned yp = N * sizeof(float) - 1;
        const unsigned height = unsigned(m) - 1;
        using Tile = es::simd<float, 128>;
        Tile sum[2][2];
        // Never carry a DPAS accumulator over a K-quarter boundary.
        #pragma nounroll
        for (int part = 0; part < 4; ++part) {
            Tile acc[2][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                acc[i][0] = 0.0f;
                acc[i][1] = 0.0f;
            }
            #pragma nounroll
            for (int j = 0; j < Q; j += KT) {
                const int k = part * Q + j;
                // Each transposed uint32 holds two adjacent BF16 weights.
                es::simd<uint32_t,128> lo = mem::lsc_load_2d<uint32_t,8,16,1,true,false>(
                    w, pitch, N-1, pitch, k/2, col);
                es::simd<uint32_t,128> hi = mem::lsc_load_2d<uint32_t,8,16,1,true,false>(
                    w, pitch, N-1, pitch, k/2, col+16);
                const es::simd<BF,256> b0 = lo.bit_cast_view<BF>();
                const es::simd<BF,256> b1 = hi.bit_cast_view<BF>();
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const auto a = mem::lsc_load_2d<BF,16,8,1,false,false>(
                            planes + p*plane, pitch, height, pitch, k, row + 8*i);
                        acc[i][0] = xmx::dpas<8,8,float>(acc[i][0], b0, a);
                        acc[i][1] = xmx::dpas<8,8,float>(acc[i][1], b1, a);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (part == 0) sum[i][j] = acc[i][j];
                    else sum[i][j] += acc[i][j];
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = row + i*8, c = col + j*16;
                if (r + 8 <= m) {
                    mem::lsc_store_2d<float,16,8>(out, yp, height, yp, c, r, sum[i][j]);
                } else {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (r + t < m) {
                            es::simd<float,16> v = sum[i][j].select<16,1>(16*t);
                            es::block_store<float,16>(out + size_t(r+t)*N + c, v);
                        }
                    }
                }
            }
        }
    }
};

// Inside the graph's existing !wide, Md>=33, BF16 branch, without bias,
// add_to_y or pack reuse. Keep the entire existing route/top-k epilogue.
inline bool try_launch(sycl::queue& q, const uint8_t* w, const float* x, float* y,
                       int m, int n, int k) {
    static const bool enabled = env_flag("B70_M7_ROUTER", false) &&
        env_flag("B70_ESIMD_XMX", true) && env_flag("B70_XMX_PREFILL", true);
    if (!enabled || !shape(m,n,k) || !q.is_in_order() || !w || !x || !y ||
        ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y)) & 63u)) return false;
    const size_t plane = size_t(padded(m)) * K;
    BF* p = nullptr;
    float* sx = nullptr;
    xmx_scratch_pool().acquire(q, 2*plane, 0, p, sx);
    if (!p || (reinterpret_cast<uintptr_t>(p) & 63u)) return false;
    launch_xmx_split_x<2>(q, x, p, nullptr, m, padded(m), K);
    prof_emit(q.parallel_for(sycl::nd_range<2>({N / NT, size_t(groups(m)) * 2}, {2,2}),
        Quarters{reinterpret_cast<const uint32_t*>(w), p, y, plane, m}));
    return true;
}
#endif
} // namespace b70::m7::router
