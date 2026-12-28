#pragma once
#if defined(_WIN32) && defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
// Native GGUF Q8_0 projections for dense Gemma 4 on the measured Windows Xe-LPG GPU.
// Keep the existing dispatch for everything outside the policy, including decoding.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace b70::gemma_xe1 {
template <int T, int R, int B> struct Tile {
    // T tokens, R output rows per SIMD16 subgroup, B adjacent token tiles per band.
    // The last grid dimension visits the same weights for consecutive token tiles.
    static_assert(T == 8 && (R == 2 || R == 4) && B == 4);
    const uint8_t* weights;
    const float* input;
    float* output;
    int n, k, tokens;
    static constexpr int wg = 8;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<3> it) const {
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = (int(it.get_group(1)) * wg + int(sg.get_group_linear_id())) * R;
        const int first = (int(it.get_group(0)) * B + int(it.get_group(2))) * T;
        if (first >= tokens || row >= n) return;
        // Keep the original lane pairing, block order, FP32 MAC and reduction.
        const int nb = k / 32;
        const size_t stride = size_t(nb) * 34;
        auto w = weights + row * stride;
        auto x = input + size_t(first) * k;
        float acc[R][T] = {};
        for (int b = 0; b < nb; ++b) {
            float d[R], lo[R], hi[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                auto p = w + r * stride + b * 34;
                // GGUF stores a little-endian half scale before the 32 signed bytes.
                const uint16_t bits = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
                d[r] = static_cast<float>(sycl::bit_cast<sycl::half>(bits));
                auto q = reinterpret_cast<const int8_t*>(p + 2);
                lo[r] = float(q[lane]);
                hi[r] = float(q[lane + 16]);
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                // The last tile reuses its first valid input for masked positions.
                // All lanes participate in the reduction. Only valid tokens store.
                auto v = x + (first + t < tokens ? t * k : 0) + 32 * b + lane;
                const float a = v[0], c = v[16];
#pragma unroll
                for (int r = 0; r < R; ++r)
                    acc[r][t] = sycl::fma(d[r], lo[r] * a + hi[r] * c, acc[r][t]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float value = sycl::reduce_over_group(sg, acc[r][t], sycl::plus<float>());
                if (!lane && first + t < tokens) output[size_t(first + t) * n + row + r] = value;
            }
        }
    }
};

template <int T, int R, int B>
sycl::event submit(sycl::queue& q, const uint8_t* w, const float* x, float* y, int n, int k, int m) {
    if (n % R || k % 32 || m < 1) throw std::invalid_argument("invalid tile");
    constexpr size_t wg = Tile<T, R, B>::wg;
    const size_t tiles = (m + T - 1) / T;
    const size_t groups = (n + R * wg - 1) / (R * wg);
    sycl::range<3> grid{(tiles + B - 1) / B, groups * wg, std::min(tiles, size_t(B)) * 16};
    return q.parallel_for(sycl::nd_range<3>(grid, {1, wg, 16}), Tile<T, R, B>{w, x, y, n, k, m});
}
} // namespace b70::gemma_xe1
#endif
