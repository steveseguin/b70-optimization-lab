#pragma once
// Windows Xe-LPG, raw uniform Q4_K only. No change to the Xe2 tile policy.
#if !defined(_WIN32) || !defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
#error "Select these kernels only in the Windows Xe-LPG worker"
#endif
#include "xe2_q4k_uniform.hpp"

namespace b70::xe_lpg_muse {

// The current Xe-LPG prompt projection pairs lane l with l+16 and adds
// four groups per block, without FMA. The existing uniform *decode* kernel
// has a different dot product. Retain the prefill order even for a tail of 1.
// Reuse each set of weight rows across a band of four token tiles. A whole
// 155-token prompt would leave 12 MB of activation rows live at K=19968.
template<int T, int R>
struct Prompt {
    const uint32_t* weights;
    const float* input;
    float* output;
    int n, k, tokens;

    static constexpr int wg = 8;
    static constexpr int band = 4;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = (int(it.get_group(1)) * wg + int(sg.get_group_linear_id())) * R;
        const int first = (int(it.get_group(0)) * band + int(it.get_group(2))) * T;
        if (row >= n || first >= tokens) return; // caller checked n % R
        const int blocks = k / 256;
        const size_t stride = size_t(blocks) * 36;
        const uint32_t* base = weights + size_t(row) * stride;
        const float* x = input + size_t(first) * k;
        float acc[R][T] = {};
        for (int b = 0; b < blocks; ++b) {
            const uint32_t* block = base + b * 36;
            float d[R], dm[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* p = block + r * stride;
                d[r] = f16_bits_to_f32(uint16_t(p[0]));
                dm[r] = f16_bits_to_f32(uint16_t(p[0] >> 16)) * float(p[2] & 63u);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float lo0[R], lo1[R], hi0[R], hi1[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* q = reinterpret_cast<const uint8_t*>(block + r * stride + 4);
                    const uint8_t a = q[g * 32 + lane], c = q[g * 32 + lane + 16];
                    lo0[r] = float(a & 15u);
                    lo1[r] = float(c & 15u);
                    hi0[r] = float(a >> 4);
                    hi1[r] = float(c >> 4);
                }
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    // Inactive rows read the first valid row in their tile.
                    const float* v = x + (first + t < tokens ? t * k : 0) + b * 256 + g * 64 + lane;
                    const float x0 = v[0], x1 = v[16], x2 = v[32], x3 = v[48];
                    #pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r][t] += d[r] * (lo0[r] * x0 + lo1[r] * x1) - dm[r] * (x0 + x1)
                                   + d[r] * (hi0[r] * x2 + hi1[r] * x3) - dm[r] * (x2 + x3);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const float value = sycl::reduce_over_group(sg, acc[r][t], sycl::plus<float>());
                if (lane == 0 && first + t < tokens)
                    output[size_t(first + t) * n + row + r] = value + 0.f;
            }
        }
    }
};

// Only after q4k_uniform::check has verified the same device bytes. Caller
// dispatches this at prompt projection sites without bias or accumulation.
template<int R>
inline bool try_prefill(sycl::queue& q, const DevWeight& w, const float* x, float* y, int m, bool uniform,
                        ProfEmitFn emit = nullptr) {
    static_assert(R == 1 || R == 2 || R == 4);
    if (!uniform || w.type != GGML_Q4_K || !w.ptr || !x || !y ||
        w.N < 1 || w.N % R || w.K < 1 || w.K % 256 || m < 1 || m > 256 ||
        (uintptr_t(w.ptr) & 3u) || w.nbytes != size_t(w.N) * (w.K / 256) * 144)
        return false;
#if defined(_WIN32) && defined(B70_XE_LPG) && defined(B70_XE_LPG_MUSE_SELECTIVE_R2)
    // #709. On the 265K, only the 256-row K/V projection lost at 16/17 or
    // had an inconclusive 32-token result. Return to the graph's lossless
    // SIMD path before submitting work. The 31-token tail benefits from R2.
    if constexpr (R == 2) {
        if (w.N == 256 && w.K == 6656 && (m == 16 || m == 17 || m == 32))
            return false;
    }
#endif
    auto run = [&]<int T>() {
        constexpr int wg = Prompt<T, R>::wg;
        constexpr size_t band = Prompt<T, R>::band;
        const size_t groups = (size_t(w.N) + wg * R - 1) / (wg * R);
        const size_t tiles = (m + T - 1) / T;
        const sycl::range<3> grid{(tiles + band - 1) / band, groups * wg, std::min(tiles, band) * 16};
        const sycl::event ev = q.parallel_for(sycl::nd_range<3>(grid, {1, wg, 16}),
                                              Prompt<T, R>{reinterpret_cast<const uint32_t*>(w.ptr), x, y, w.N, w.K, m});
        (void)(emit ? emit(ev) : ev);
    };
    if (m <= 2) run.template operator()<2>();
    else if (m <= 4) run.template operator()<4>();
    else run.template operator()<8>();
    return true;
}

} // namespace b70::xe_lpg_muse
