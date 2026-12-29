#pragma once

#include "kernel_plan_types.hpp"
#include "prof_sink.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70 {
namespace detail {

template <bool Q8_KV, int GQA, int SPLITS>
struct QsaSparseAttn256FastKernel {
    static constexpr int SG = 16;
    static constexpr int HD = 256;
    static constexpr int CHUNKS = HD / (SG * 8);

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    const int32_t* top_blocks;
    float* out;
    sycl::local_accessor<float, 1> part_o;
    sycl::local_accessor<float, 1> part_ms;
    int M, pos0, n_top_pool, n_heads, n_kv_heads;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using h8 = sycl::vec<sycl::half, 8>;
        using i8x8 = sycl::vec<int8_t, 8>;
        const auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int m = wg / n_kv_heads;
        const int kvh = wg % n_kv_heads;
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int h = sg_id % GQA;
        const int split = sg_id / GQA;
        const int qh = kvh * GQA + h;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int seq_len = pos0 + m + 1;
        const int nv = seq_len / 4;
        const int n_tail = seq_len % 4;
        const bool use_sparse = nv > n_top_pool;
        const int n_top_toks = use_sparse ? (n_top_pool * 4) : 0;
        const int n_attend = use_sparse ? n_top_toks + n_tail : seq_len;
        const int32_t* tb = top_blocks + static_cast<size_t>(m) * n_top_pool;
        const int kv_dim = n_kv_heads * HD;
        const int kv_blks = kv_dim / 32;

        const float* qp = Q + (static_cast<size_t>(m) * n_heads + qh) * HD;
        float q_reg[CHUNKS * 8];
        float acc[CHUNKS * 8];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = c * 128 + lane * 8 + e;
                q_reg[c * 8 + e] = qp[d];
                acc[c * 8 + e] = 0.0f;
            }
        }
        float max_s = -1e38f;
        float sum_e = 0.0f;

        auto attend = [&](int t) {
            const size_t tg = static_cast<size_t>(t);
            const size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * HD;
            float dot = 0.0f;
            if constexpr (!Q8_KV) {
                const sycl::half* kp = k_f16 + kv_off;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const h8 kv = *reinterpret_cast<const h8*>(kp + c * 128 + lane * 8);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        dot += q_reg[c * 8 + e] * static_cast<float>(kv[e]);
                }
            } else {
                const int8_t* kp = k_q8 + kv_off;
                const sycl::half* ksp = k_sc + tg * kv_blks + kvh * 8;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const float ks = static_cast<float>(ksp[c * 4 + (lane >> 2)]);
                    const i8x8 kv = *reinterpret_cast<const i8x8*>(kp + c * 128 + lane * 8);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        dot += q_reg[c * 8 + e] * (ks * static_cast<float>(kv[e]));
                }
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            const float new_max = score > max_s ? score : max_s;
            const float alpha = sum_e > 0.0f ? sycl::exp(max_s - new_max) : 0.0f;
            const float beta = sycl::exp(score - new_max);
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
            if constexpr (!Q8_KV) {
                const sycl::half* vp = v_f16 + kv_off;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const h8 vv = *reinterpret_cast<const h8*>(vp + c * 128 + lane * 8);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        acc[c * 8 + e] = acc[c * 8 + e] * alpha + beta * static_cast<float>(vv[e]);
                }
            } else {
                const int8_t* vp = v_q8 + kv_off;
                const sycl::half* vsp = v_sc + tg * kv_blks + kvh * 8;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const float vs = static_cast<float>(vsp[c * 4 + (lane >> 2)]);
                    const i8x8 vv = *reinterpret_cast<const i8x8*>(vp + c * 128 + lane * 8);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        acc[c * 8 + e] = acc[c * 8 + e] * alpha + beta * (vs * static_cast<float>(vv[e]));
                }
            }
        };

        if (use_sparse) {
            for (int b = split; b < n_top_pool; b += SPLITS) {
                const int base_t = tb[b] * 4;
                #pragma unroll
                for (int c = 0; c < 4; ++c) attend(base_t + c);
            }
            for (int i = split; i < n_tail; i += SPLITS) attend(nv * 4 + i);
        } else {
            for (int t = split; t < n_attend; t += SPLITS) attend(t);
        }

        float* op = out + (static_cast<size_t>(m) * n_heads + qh) * HD;
        if constexpr (SPLITS == 1) {
            const float inv_sum = sum_e > 0.0f ? 1.0f / sum_e : 0.0f;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    op[c * 128 + lane * 8 + e] = acc[c * 8 + e] * inv_sum;
            }
        } else {
            const int part = h * SPLITS + split;
            if (lane == 0) {
                part_ms[part * 3] = max_s;
                part_ms[part * 3 + 1] = sum_e;
            }
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                #pragma unroll
                for (int e = 0; e < 8; ++e)
                    part_o[part * HD + c * 128 + lane * 8 + e] = acc[c * 8 + e];
            }
            sycl::group_barrier(it.get_group());
            if (split == 0) {
                float g_max = -1e38f;
                #pragma unroll
                for (int s = 0; s < SPLITS; ++s) {
                    const int p = h * SPLITS + s;
                    if (part_ms[p * 3 + 1] > 0.0f && part_ms[p * 3] > g_max) g_max = part_ms[p * 3];
                }
                float g_sum = 0.0f;
                #pragma unroll
                for (int s = 0; s < SPLITS; ++s) {
                    const int p = h * SPLITS + s;
                    const float ws = part_ms[p * 3 + 1] > 0.0f ? sycl::exp(part_ms[p * 3] - g_max) : 0.0f;
                    if (lane == 0) part_ms[p * 3 + 2] = ws;
                    g_sum += part_ms[p * 3 + 1] * ws;
                }
                sycl::group_barrier(sg);
                const float inv_sum = g_sum > 0.0f ? 1.0f / g_sum : 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int d = c * 128 + lane * 8 + e;
                        float val = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < SPLITS; ++s) {
                            const int p = h * SPLITS + s;
                            val += part_o[p * HD + d] * part_ms[p * 3 + 2];
                        }
                        op[d] = val * inv_sum;
                    }
                }
            }
        }
    }
};

template <bool Q8_KV, int GQA, int SPLITS>
inline void launch_qsa_sparse_attn_256_fast_kernel(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    const int32_t* top_blocks, float* out,
    int M, int pos0, int n_top_pool, int n_heads, int n_kv_heads, float scale) {
    using K = QsaSparseAttn256FastKernel<Q8_KV, GQA, SPLITS>;
    const size_t groups = static_cast<size_t>(M) * n_kv_heads;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part_o(SPLITS == 1 ? 0 : GQA * SPLITS * K::HD, h);
        sycl::local_accessor<float, 1> part_ms(SPLITS == 1 ? 0 : GQA * SPLITS * 3, h);
        h.parallel_for(
            sycl::nd_range<1>(groups * GQA * SPLITS * K::SG, GQA * SPLITS * K::SG),
            K{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, out, part_o, part_ms,
              M, pos0, n_top_pool, n_heads, n_kv_heads, scale});
    }));
}

} // namespace detail

template <bool Q8_KV>
inline bool launch_qsa_sparse_attn_256_fast_if_applicable(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    const int32_t* top_blocks,
    float* out,
    int M, int pos0, int kpool, int n_top_pool,
    int n_heads, int n_kv_heads, float scale, const QsaPlan& plan = {}) {
    // The Q8 candidate is numerically clean but measured 0.82-0.86x; retain the incumbent by default.
    if constexpr (Q8_KV) return false;
    if (!plan.sparse_fast || Q == nullptr || out == nullptr || top_blocks == nullptr ||
        !q.is_in_order() || kpool != 4 || M < 16 || pos0 < 0 ||
        pos0 > std::numeric_limits<int>::max() - M || n_top_pool < 0 ||
        n_top_pool > std::numeric_limits<int>::max() / 4 ||
        n_kv_heads <= 0 || n_heads <= 0 || n_heads % n_kv_heads != 0) return false;
    const int gqa = n_heads / n_kv_heads;
    if (gqa != 4 && gqa != 8) return false;
    if constexpr (!Q8_KV) {
        if (k_f16 == nullptr || v_f16 == nullptr ||
            (reinterpret_cast<uintptr_t>(k_f16) & 15u) != 0 ||
            (reinterpret_cast<uintptr_t>(v_f16) & 15u) != 0) return false;
    } else {
        if (k_q8 == nullptr || k_sc == nullptr || v_q8 == nullptr || v_sc == nullptr ||
            (reinterpret_cast<uintptr_t>(k_q8) & 7u) != 0 ||
            (reinterpret_cast<uintptr_t>(v_q8) & 7u) != 0) return false;
    }
    if (gqa == 4) {
        detail::launch_qsa_sparse_attn_256_fast_kernel<Q8_KV, 4, 4>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, out,
            M, pos0, n_top_pool, n_heads, n_kv_heads, scale);
    } else {
        detail::launch_qsa_sparse_attn_256_fast_kernel<Q8_KV, 8, 4>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, out,
            M, pos0, n_top_pool, n_heads, n_kv_heads, scale);
    }
    return true;
}

} // namespace b70
