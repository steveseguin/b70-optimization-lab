#pragma once
// Gemini Carbon Pro, Wave-15R Track C, Card 5. ESIMD F32 small-N multi-row GEMM.
// Submitted header SHA-256 2195fa9bbd68adc4932ef66f39e2e236b7052cdc65ae3042876e6485865a448e.
// Targets the Gemma-4 26B-A4B F32 moe_router (N=128, K=2816). Carbon measured zero scratch
// and zero spill in the standalone Card-5 kernels at grf_size<128>.

#include "device.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace b70::f32_smalln {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

inline bool is_f32_smalln_eligible(const float* W, const float* X, const float* Y,
                                   int N, int K, int M, const float* bias = nullptr) noexcept {
    constexpr int max_surface_k = (1 << 24) / static_cast<int>(sizeof(float));
    if (!W || !X || !Y || N <= 0 || N > 512 || K < 16 || (K % 16) != 0 || K > max_surface_k || M <= 0) {
        return false;
    }
    const auto a64 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; };
    const auto a16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    return a64(W) && a64(X) && a16(Y) && (!bias || a16(bias));
}

template <int M_SLICE, int WG_K>
struct EsimdF32SmallNKernel {
    static_assert(M_SLICE == 4 || M_SLICE == 8);
    static_assert(WG_K >= 1 && WG_K <= 24);

    const float* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (WG_K > 1) es::slm_init<static_cast<uint32_t>(WG_K * M_SLICE * 16 * 4)>();
        const int tid      = static_cast<int>(it.get_local_id(1));
        const int n0       = static_cast<int>(it.get_group(0)) * 16;
        const int n_chunks = K / 16;
        const unsigned w_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned w_h = static_cast<unsigned>(N) - 1u;
        const unsigned x_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, M_SLICE * 16> acc = 0.0f;
        if (n0 < N) {
            #pragma nounroll
            for (int c = tid; c < n_chunks; c += WG_K) {
                const int k0 = c * 16;
                es::simd<float, 8 * 16> wt0 = esx::lsc_load_2d<float, 8, 16, 1, true, false>(
                    W, w_w, w_h, w_w, k0, n0);
                es::simd<float, 8 * 16> wt1 = esx::lsc_load_2d<float, 8, 16, 1, true, false>(
                    W, w_w, w_h, w_w, k0 + 8, n0);
                const es::simd<float, M_SLICE * 16> xv = esx::lsc_load_2d<float, 16, M_SLICE, 1, false, false>(
                    X, w_w, x_h, w_w, k0, 0);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const es::simd<float, 16> wk = wt0.template select<16, 1>(k * 16);
                    #pragma unroll
                    for (int m = 0; m < M_SLICE; ++m) {
                        const float xmk = xv[m * 16 + k];
                        acc.template select<16, 1>(m * 16) = esx::fma(
                            wk, es::simd<float, 16>(xmk), acc.template select<16, 1>(m * 16).read());
                    }
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const es::simd<float, 16> wk = wt1.template select<16, 1>(k * 16);
                    #pragma unroll
                    for (int m = 0; m < M_SLICE; ++m) {
                        const float xmk = xv[m * 16 + 8 + k];
                        acc.template select<16, 1>(m * 16) = esx::fma(
                            wk, es::simd<float, 16>(xmk), acc.template select<16, 1>(m * 16).read());
                    }
                }
            }
        }

        const size_t N_sz = static_cast<size_t>(N);
        auto write_row = [&](int m, es::simd<float, 16> rv) SYCL_ESIMD_FUNCTION {
            if (n0 >= N) return;
            const int n_rem = (N - n0 < 16) ? (N - n0) : 16;
            float* dst = Y + static_cast<size_t>(m) * N_sz + n0;
            if (n_rem == 16 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
                if (bias != nullptr) rv += es::block_load<float, 16>(bias + n0);
                if (add_to_y)        rv += es::block_load<float, 16>(dst);
                es::block_store<float, 16>(dst, rv);
            } else {
                for (int i = 0; i < n_rem; ++i) {
                    float v = rv[i];
                    if (bias != nullptr) v += bias[n0 + i];
                    if (add_to_y)        v += dst[i];
                    dst[i] = v;
                }
            }
        };

        if constexpr (WG_K == 1) {
            for (int m = 0; m < M; ++m) write_row(m, acc.template select<16, 1>(m * 16));
        } else {
            constexpr uint32_t SB = static_cast<uint32_t>(M_SLICE * 16 * 4);
            es::slm_block_store<float, M_SLICE * 16>(static_cast<uint32_t>(tid) * SB, acc);
            es::barrier();
            if (n0 >= N) return;
            for (int m = tid; m < M; m += WG_K) {
                es::simd<float, 16> sum = es::slm_block_load<float, 16>(static_cast<uint32_t>(m) * 64u);
                #pragma unroll
                for (int t = 1; t < WG_K; ++t) {
                    sum += es::slm_block_load<float, 16>(static_cast<uint32_t>(t) * SB + static_cast<uint32_t>(m) * 64u);
                }
                write_row(m, sum);
            }
        }
    }
};

inline bool launch_f32_smalln(
    sycl::queue& q, const float* W, const float* X, float* Y,
    int N, int K, int M, const float* bias = nullptr, bool add_to_y = false
) {
    static const bool enabled = env_flag("B70_F32_SMALLN", true);
    if (!enabled || !q.is_in_order() || !is_f32_smalln_eligible(W, X, Y, N, K, M, bias)) return false;
    const size_t gn = static_cast<size_t>((N + 15) / 16);
    const int n_chunks = K / 16;
    const int wg_k = (n_chunks % 22 == 0) ? 22 : ((n_chunks % 16 == 0) ? 16 : ((n_chunks % 8 == 0) ? 8 : 1));
    for (int row = 0; row < M;) {
        const int count = std::min(8, M - row);
        const float* xp = X + static_cast<size_t>(row) * static_cast<size_t>(K);
        float* yp = Y + static_cast<size_t>(row) * static_cast<size_t>(N);
        auto run = [&]<int MS, int WK>() {
            ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>(sycl::range<2>(gn, WK), sycl::range<2>(1u, WK)),
                           EsimdF32SmallNKernel<MS, WK>{W, xp, yp, bias, N, K, count, add_to_y}));
        };
        if (count <= 4) {
            if (wg_k == 22)      run.template operator()<4, 22>();
            else if (wg_k == 16) run.template operator()<4, 16>();
            else if (wg_k == 8)  run.template operator()<4, 8>();
            else                 run.template operator()<4, 1>();
        } else {
            if (wg_k == 22)      run.template operator()<8, 22>();
            else if (wg_k == 16) run.template operator()<8, 16>();
            else if (wg_k == 8)  run.template operator()<8, 8>();
            else                 run.template operator()<8, 1>();
        }
        row += count;
    }
    return true;
}

} // namespace b70::f32_smalln
