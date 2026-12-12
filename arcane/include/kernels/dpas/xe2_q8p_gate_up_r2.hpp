#pragma once
// #306: one LFM dense dispatch, two independent Q8_0_P matrices. Keep the
// accumulator order and odd-row handling of GemvQ8PR2EsimdKernel in xe2_gemv.hpp.
#include "../../loaders/gguf.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_gemv.hpp"
#endif

#include <cstddef>
#include <cstdint>

namespace b70 {

namespace q8p_gate_up_detail {
inline constexpr int WG = 16;

struct RowOffsets {
    size_t quants, scales;  // byte offsets within one matrix
};

constexpr RowOffsets row_offsets(int row, int N, int K) noexcept {
    return {static_cast<size_t>(row) * K,
            static_cast<size_t>(N) * K + static_cast<size_t>(row) * (K / 32) * sizeof(uint16_t)};
}
} // namespace q8p_gate_up_detail

constexpr int q8p_gate_up_wg_per_mat(int N) noexcept {
    using q8p_gate_up_detail::WG;
    const size_t n_pairs = (static_cast<size_t>(N) + 1) / 2;
    return static_cast<int>((n_pairs + WG - 1) / WG);
}

inline bool q8p_ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) noexcept {
    const uintptr_t ax = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bx = reinterpret_cast<uintptr_t>(b);
    if (a_bytes > UINTPTR_MAX - ax || b_bytes > UINTPTR_MAX - bx) return true;
    return ax < bx + b_bytes && bx < ax + a_bytes;
}

inline bool can_launch_q8p_gate_up_r2(
    int M, uint32_t gate_type, const void* gate_ptr, uint32_t up_type, const void* up_ptr,
    const float* x, const float* y_gate, const float* y_up, int N, int K
) noexcept {
    if ((M != 1 && M != 2) || gate_type != GGML_Q8_0_P || up_type != GGML_Q8_0_P ||
        !gate_ptr || !up_ptr || !x || !y_gate || !y_up || N < 4096 || K < 2048 || (K % 256) != 0)
        return false;
    if (((reinterpret_cast<uintptr_t>(gate_ptr) | reinterpret_cast<uintptr_t>(up_ptr) |
          reinterpret_cast<uintptr_t>(x)) & 15u) != 0u)
        return false;
    const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
    return !q8p_ranges_overlap(y_gate, y_bytes, y_up, y_bytes) &&
           !q8p_ranges_overlap(x, x_bytes, y_gate, y_bytes) &&
           !q8p_ranges_overlap(x, x_bytes, y_up, y_bytes);
}

#ifndef B70_SHARED_HOST_ONLY
template <int M_CONST>
struct GemvQ8PGateUpR2EsimdKernel {
    static_assert(M_CONST == 1 || M_CONST == 2);
    const uint8_t* W_gate;
    const uint8_t* W_up;
    const float* X;
    float* Y_gate;
    float* Y_up;
    int N, K, n_blocks, wg_per_mat;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        using q8p_gate_up_detail::WG;
        const size_t gid = it.get_group(0);
        const bool is_up = gid >= static_cast<size_t>(wg_per_mat);
        const size_t local_group = is_up ? (gid - static_cast<size_t>(wg_per_mat)) : gid;
        const uint8_t* const W = is_up ? W_up : W_gate;
        float* const Y = is_up ? Y_up : Y_gate;
        const int row0 = static_cast<int>(local_group * WG + it.get_local_id(0)) * 2;
        if (row0 >= N) return;
        const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;

        const auto off0 = q8p_gate_up_detail::row_offsets(row0, N, K);
        const auto off1 = q8p_gate_up_detail::row_offsets(row1, N, K);
        const uint8_t* qr0 = W + off0.quants;
        const uint8_t* qr1 = W + off1.quants;
        const uint16_t* dr0 = reinterpret_cast<const uint16_t*>(W + off0.scales);
        const uint16_t* dr1 = reinterpret_cast<const uint16_t*>(W + off1.scales);

        es::simd<float, 32> acc0[M_CONST], acc1[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (int b0 = 0; b0 < n_blocks; b0 += 8) {
            es::simd<uint16_t, 8> d0_u = es::block_load<uint16_t, 8>(dr0 + b0, al);
            es::simd<uint16_t, 8> d1_u = es::block_load<uint16_t, 8>(dr1 + b0, al);
            const es::simd<float, 8> df0 = es::simd<sycl::half, 8>(d0_u.bit_cast_view<sycl::half>());
            const es::simd<float, 8> df1 = es::simd<sycl::half, 8>(d1_u.bit_cast_view<sycl::half>());
            #pragma unroll
            for (int s4 = 0; s4 < 2; ++s4) {
                const int b_base = b0 + s4 * 4;
                es::simd<uint32_t, 32> qw0 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qr0 + static_cast<size_t>(b_base) * 32u), al);
                es::simd<uint32_t, 32> qw1 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qr1 + static_cast<size_t>(b_base) * 32u), al);
                auto cb0 = qw0.bit_cast_view<int8_t>();
                auto cb1 = qw1.bit_cast_view<int8_t>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const es::simd<float, 32> w0 = es::simd<float, 32>(cb0.template select<32, 1>(j * 32)) * float(df0[s4 * 4 + j]);
                    const es::simd<float, 32> w1 = es::simd<float, 32>(cb1.template select<32, 1>(j * 32)) * float(df1[s4 * 4 + j]);
                    const int k_off = (b_base + j) * 32;
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const es::simd<float, 32> xf = es::block_load<float, 32>(X + static_cast<size_t>(m) * K + k_off, al);
                        acc0[m] += w0 * xf;
                        acc1[m] += w1 * xf;
                    }
                }
            }
        }

        // Retain the split kernel's zero bias addition even for signed zero.
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const size_t i0 = static_cast<size_t>(m) * N + row0;
            Y[i0] = es::reduce<float>(acc0[m], std::plus<>{}) + 0.0f;
            if (row0 + 1 < N)
                Y[i0 + 1] = es::reduce<float>(acc1[m], std::plus<>{}) + 0.0f;
        }
    }
};

inline void launch_gemv_q8p_gate_up_r2(
    sycl::queue& q, const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, float* Y_gate, float* Y_up, int N, int K, int M
) {
    using q8p_gate_up_detail::WG;
    if (!q.is_in_order()) throw std::invalid_argument("Q8_0_P Gate/Up requires an in-order queue");
    const int wg_per_mat = q8p_gate_up_wg_per_mat(N);
    auto submit = [&]<int M_CONST>() {
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(2) * static_cast<size_t>(wg_per_mat) * WG, WG),
            GemvQ8PGateUpR2EsimdKernel<M_CONST>{W_gate, W_up, X, Y_gate, Y_up, N, K, K / 32, wg_per_mat}
        ));
    };
    if (M == 1) submit.template operator()<1>();
    else if (M == 2) submit.template operator()<2>();
    else throw std::invalid_argument("Q8_0_P Gate/Up requires M=1 or M=2");
}
#endif // B70_SHARED_HOST_ONLY

} // namespace b70
