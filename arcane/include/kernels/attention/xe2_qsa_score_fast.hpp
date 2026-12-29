#pragma once

#include "kernel_plan_types.hpp"
#include "prof_sink.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70 {
namespace detail {

template <int B_TILE_V, int B_CHUNK_V>
struct QsaScore128FastKernel {
    static constexpr int SG = 16;
    static constexpr int D = 128;
    static constexpr int N_P = D / SG;
    static constexpr int WG_SG = 16;
    static constexpr int B_TILE = B_TILE_V;
    static constexpr int B_CHUNK = B_CHUNK_V;

    sycl::local_accessor<sycl::half, 1> slm_k;
    const float* q_idx;
    const sycl::half* k_pooled;
    float* scores;
    int M;
    int pos0;
    int kpool;
    int n_top_pool;
    int n_pool_stride;
    int max_nv;
    int b_chunks;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const auto wg = it.get_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const size_t linear_wg = it.get_group_linear_id();
        const int b_chunk = static_cast<int>(linear_wg % static_cast<size_t>(b_chunks));
        const int m_tile = static_cast<int>(linear_wg / static_cast<size_t>(b_chunks));
        const int m = m_tile * WG_SG + sg_id;
        const bool valid_m = m < M;
        const int nv = valid_m ? (pos0 + m + 1) / kpool : 0;

        float qreg[4][N_P];
        if (valid_m) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float* qp = q_idx + (static_cast<size_t>(m) * 4 + h) * D;
                #pragma unroll
                for (int p = 0; p < N_P; ++p) qreg[h][p] = qp[lane + p * SG];
            }
        }

        const int lid = static_cast<int>(it.get_local_linear_id());
        constexpr int WG_THREADS = WG_SG * SG;
        constexpr int TILE_ELEMS = B_TILE * D;
        for (int tile = 0; tile < B_CHUNK / B_TILE; ++tile) {
            const int b0 = b_chunk * B_CHUNK + tile * B_TILE;
            #pragma unroll
            for (int i = lid; i < TILE_ELEMS; i += WG_THREADS) {
                const int b = b0 + i / D;
                slm_k[i] = (b < max_nv) ? k_pooled[static_cast<size_t>(b) * D + i % D]
                                        : sycl::half(0.0f);
            }
            sycl::group_barrier(wg);

            if (nv > n_top_pool) {
                const int bt_end = (max_nv - b0 < B_TILE) ? max_nv - b0 : B_TILE;
                for (int bt = 0; bt < bt_end; ++bt) {
                    if (b0 + bt >= nv) break;
                    float kv[N_P];
                    #pragma unroll
                    for (int p = 0; p < N_P; ++p)
                        kv[p] = static_cast<float>(slm_k[bt * D + lane + p * SG]);

                    float total_s = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int p = 0; p < N_P; ++p) dot += qreg[h][p] * kv[p];
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                        if (dot > 0.0f) total_s += dot;
                    }
                    if (lane == 0) scores[static_cast<size_t>(m) * n_pool_stride + b0 + bt] = total_s * scale;
                }
            }
            sycl::group_barrier(wg);
        }
    }
};

struct QsaScore128M1Kernel {
    static constexpr int SG = 16;
    static constexpr int D = 128;
    static constexpr int N_P = D / SG;
    static constexpr int WG_SG = 16;

    sycl::local_accessor<float, 1> slm_q;
    const float* q_idx;
    const sycl::half* k_pooled;
    float* scores;
    int pos0;
    int kpool;
    int n_top_pool;
    int n_pool_stride;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int lid = static_cast<int>(it.get_local_linear_id());
        #pragma unroll
        for (int i = lid; i < 4 * D; i += WG_SG * SG) slm_q[i] = q_idx[i];
        sycl::group_barrier(it.get_group());

        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int b = static_cast<int>(it.get_group(0)) * WG_SG +
                      static_cast<int>(sg.get_group_linear_id());
        const int nv = (pos0 + 1) / kpool;
        if (nv <= n_top_pool || b >= nv) return;
        const sycl::half* kp = k_pooled + static_cast<size_t>(b) * D;
        float kv[N_P];
        #pragma unroll
        for (int p = 0; p < N_P; ++p) kv[p] = static_cast<float>(kp[lane + p * SG]);
        float total_s = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) dot += slm_q[h * D + lane + p * SG] * kv[p];
            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            if (dot > 0.0f) total_s += dot;
        }
        if (lane == 0) scores[b] = total_s * scale;
    }
};

inline void launch_qsa_score_128_m1(
    sycl::queue& q, const float* q_idx, const sycl::half* k_pooled, float* scores,
    int pos0, int kpool, int n_top_pool, int n_pool_stride, int max_nv, float scale) {
    using K = QsaScore128M1Kernel;
    const size_t groups = (static_cast<size_t>(max_nv) + K::WG_SG - 1u) / K::WG_SG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm_q(4 * K::D, h);
        h.parallel_for(
            sycl::nd_range<1>(groups * static_cast<size_t>(K::WG_SG) * K::SG,
                              static_cast<size_t>(K::WG_SG) * K::SG),
            K{slm_q, q_idx, k_pooled, scores, pos0, kpool, n_top_pool, n_pool_stride, scale});
    }));
}

template <typename K>
inline void launch_qsa_score_128_fast_kernel(
    sycl::queue& q, const float* q_idx, const sycl::half* k_pooled, float* scores,
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride, int max_nv,
    int m_tiles, int b_chunks, float scale) {
    const size_t groups = static_cast<size_t>(m_tiles) * static_cast<size_t>(b_chunks);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> slm_k(K::B_TILE * K::D, h);
        h.parallel_for(
            sycl::nd_range<1>(groups * K::WG_SG * K::SG, K::WG_SG * K::SG),
            K{slm_k, q_idx, k_pooled, scores, M, pos0, kpool, n_top_pool,
              n_pool_stride, max_nv, b_chunks, scale});
    }));
}

} // namespace detail

inline bool launch_qsa_score_128_fast_if_applicable(
    sycl::queue& q,
    const float* q_idx,
    const sycl::half* k_pooled,
    float* scores,
    int M, int pos0, int kpool, int n_top_pool, int n_pool_stride, int idx_n_head,
    const QsaPlan& plan = {}) {
    if (!plan.score_fast || !q.is_in_order() || q_idx == nullptr || k_pooled == nullptr || scores == nullptr ||
        idx_n_head != 4 || kpool <= 0 || M < 1 || pos0 < 0 ||
        pos0 > std::numeric_limits<int>::max() - M || n_top_pool < 0 ||
        n_pool_stride <= n_top_pool) return false;
    const int max_nv = (pos0 + M) / kpool;
    if (max_nv <= n_top_pool || max_nv > n_pool_stride ||
        max_nv > std::numeric_limits<int>::max() - 64) return false;
    if (M == 1 && max_nv <= 2048) return false;

    const float scale = 1.0f / std::sqrt(128.0f);
    if (M == 1) {
        detail::launch_qsa_score_128_m1(q, q_idx, k_pooled, scores, pos0, kpool,
                                        n_top_pool, n_pool_stride, max_nv, scale);
    } else if (M <= 8) {
        using K = detail::QsaScore128FastKernel<16, 16>;
        const int m_tiles = 1;
        const int b_chunks = 1 + (max_nv - 1) / K::B_CHUNK;
        detail::launch_qsa_score_128_fast_kernel<K>(q, q_idx, k_pooled, scores, M, pos0, kpool,
            n_top_pool, n_pool_stride, max_nv, m_tiles, b_chunks, scale);
    } else {
        using K = detail::QsaScore128FastKernel<32, 64>;
        const int m_tiles = 1 + (M - 1) / K::WG_SG;
        const int b_chunks = 1 + (max_nv - 1) / K::B_CHUNK;
        detail::launch_qsa_score_128_fast_kernel<K>(q, q_idx, k_pooled, scores, M, pos0, kpool,
            n_top_pool, n_pool_stride, max_nv, m_tiles, b_chunks, scale);
    }
    return true;
}

} // namespace b70
