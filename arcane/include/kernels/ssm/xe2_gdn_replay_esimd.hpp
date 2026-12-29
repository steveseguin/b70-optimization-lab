#pragma once

#include "prof_sink.hpp"
#include "xe2_ops.hpp"  // ddt_nib
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

namespace b70 {

// Each ESIMD thread replays four contiguous state rows in registers.
template <int S_CONST, int M_CONST>
struct GdnReplayEsimdKernel {
    static_assert(S_CONST == 128 && M_CONST >= 1 && M_CONST <= 8);
    static constexpr int R = 4;
    const float* Q;
    const float* K;
    const float* V;
    const float* g;
    const float* beta;
    float* ssm_state;
    float* out;
    int H_k, H_v, hv_offset, hf_v_per_k;
    float q_scale;
    uint32_t row_map4;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto aligned = es::properties{es::alignment<16>};
        const size_t row0 = it.get_global_linear_id() * R;
        const int h_v = row0 / S_CONST;
        const int j0  = row0 % S_CONST;
        const int h_k = (hf_v_per_k > 0) ? (((hv_offset + h_v) / hf_v_per_k) % H_k) : ((hv_offset + h_v) % H_k);

        float* mp = ssm_state + row0 * S_CONST;
        es::simd<float, 64> ml[R], mh[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            ml[r] = es::block_load<float, 64>(mp + static_cast<size_t>(r) * S_CONST, aligned);
            mh[r] = es::block_load<float, 64>(mp + static_cast<size_t>(r) * S_CONST + 64, aligned);
        }

        // Evaluate the decay for all replay steps with one vector exponential.
        es::simd<float, M_CONST> gv, bv;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const int mi = (row_map4 != 0u) ? b70::ddt_nib(row_map4, m) : m;
            gv[m] = g[static_cast<size_t>(mi) * H_v + h_v];
            bv[m] = beta[static_cast<size_t>(mi) * H_v + h_v];
        }
        const es::simd<float, M_CONST> decv = es::exp(gv);

        for (int m = 0; m < M_CONST; ++m) {
            const int mi = (row_map4 != 0u) ? b70::ddt_nib(row_map4, m) : m;
            const float decay = float(decv[m]);
            const float bval  = float(bv[m]);
            const es::simd<float, R> vv = es::block_load<float, R>(V + (static_cast<size_t>(mi) * H_v + h_v) * S_CONST + j0, aligned);
            const float* kp = K + (static_cast<size_t>(mi) * H_k + h_k) * S_CONST;
            const float* qp = Q + (static_cast<size_t>(mi) * H_k + h_k) * S_CONST;
            const es::simd<float, 64> kl = es::block_load<float, 64>(kp, aligned);
            const es::simd<float, 64> kh = es::block_load<float, 64>(kp + 64, aligned);
            const es::simd<float, 64> ql = es::block_load<float, 64>(qp, aligned);
            const es::simd<float, 64> qh = es::block_load<float, 64>(qp + 64, aligned);

            es::simd<float, 64> pk[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                ml[r] *= decay;
                mh[r] *= decay;
                pk[r] = ml[r] * kl + mh[r] * kh;
            }
            es::simd<float, R> delta;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                es::simd<float, 32> s32 = pk[r].template select<32, 1>(0) + pk[r].template select<32, 1>(32);
                es::simd<float, 16> s16 = s32.template select<16, 1>(0) + s32.template select<16, 1>(16);
                delta[r] = (float(vv[r]) - es::reduce<float>(s16, std::plus<>{})) * bval;
            }
            es::simd<float, 64> pq[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = float(delta[r]);
                ml[r] += d * kl;
                mh[r] += d * kh;
                pq[r] = ml[r] * ql + mh[r] * qh;
            }
            es::simd<float, R> ov;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                es::simd<float, 32> s32 = pq[r].template select<32, 1>(0) + pq[r].template select<32, 1>(32);
                es::simd<float, 16> s16 = s32.template select<16, 1>(0) + s32.template select<16, 1>(16);
                ov[r] = es::reduce<float>(s16, std::plus<>{}) * q_scale;
            }
            if (out) es::block_store<float, R>(out + (static_cast<size_t>(m) * H_v + h_v) * S_CONST + j0, ov, aligned);
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            es::block_store<float, 64>(mp + static_cast<size_t>(r) * S_CONST, ml[r], aligned);
            es::block_store<float, 64>(mp + static_cast<size_t>(r) * S_CONST + 64, mh[r], aligned);
        }
    }
};

// Packed Q/K use H_k * S floats per token, V/out use H_v * S, and g/beta use H_v.
// row_map4 selects input rows only. Output rows follow accepted-path order.
inline bool launch_gdn_replay_esimd(
    sycl::queue& q, const float* Q, const float* K, const float* V, const float* g, const float* beta,
    float* ssm_state, float* out, int M, int S, int H_k, int H_v,
    int hv_offset, int hf_v_per_k, uint32_t row_map4
) {
    if (S != 128 || M < 1 || M > 8 || H_k <= 0 || H_v <= 0 || hv_offset < 0 ||
        hv_offset > std::numeric_limits<int>::max() - (H_v - 1) || hf_v_per_k < 0 ||
        !Q || !K || !V || !g || !beta || !ssm_state || !q.is_in_order()) return false;

    // S == 128 aligns each state and head row. H_v sets the shorter g/beta row stride.
    const uintptr_t bases = reinterpret_cast<uintptr_t>(Q) | reinterpret_cast<uintptr_t>(K) |
                            reinterpret_cast<uintptr_t>(V) | reinterpret_cast<uintptr_t>(g) |
                            reinterpret_cast<uintptr_t>(beta) | reinterpret_cast<uintptr_t>(ssm_state) |
                            reinterpret_cast<uintptr_t>(out);
    if ((bases & 15u) != 0 || (static_cast<size_t>(H_v) * sizeof(float)) % 16 != 0) return false;

    const float q_scale = 1.0f / std::sqrt(128.0f);
    auto submit = [&]<int Rows>() {
        using Kernel = GdnReplayEsimdKernel<128, Rows>;
        const size_t threads = static_cast<size_t>(H_v) * (128 / Kernel::R);
        prof_emit(q.parallel_for(sycl::nd_range<1>(threads, 16),
            Kernel{Q, K, V, g, beta, ssm_state, out, H_k, H_v, hv_offset, hf_v_per_k, q_scale, row_map4}));
    };
    switch (M) {
        case 1: submit.template operator()<1>(); break;
        case 2: submit.template operator()<2>(); break;
        case 3: submit.template operator()<3>(); break;
        case 4: submit.template operator()<4>(); break;
        case 5: submit.template operator()<5>(); break;
        case 6: submit.template operator()<6>(); break;
        case 7: submit.template operator()<7>(); break;
        case 8: submit.template operator()<8>(); break;
    }
    return true;
}

} // namespace b70
