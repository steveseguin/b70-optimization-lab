#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>

namespace b70 {

// Only for a shared raw K/V projection. Each lane owns the same elements
// in both loops; finish the subgroup reduction before overwriting raw K.
inline sycl::event launch_gemma4_shared_kv_rmsnorm(
    sycl::queue& q, float* k, float* v, const float* k_weight,
    int M, int n_heads, int head_dim, float eps
) {
    constexpr int SG = 16;
    constexpr int wg_heads = 16;
    const int total_heads = M * n_heads;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    return q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane = static_cast<int>(sg.get_local_linear_id());
            int idx = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            float* kp = k + static_cast<std::size_t>(idx) * head_dim;
            float* vp = v + static_cast<std::size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) {
                float x = kp[i];
                s += x * x;
            }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float inv = sycl::rsqrt(s / static_cast<float>(head_dim) + eps);
            for (int i = lane; i < head_dim; i += SG) {
                const float x = kp[i] * inv;
                kp[i] = x * (k_weight ? k_weight[i] : 1.0f);
                vp[i] = x * 1.0f;
            }
        }
    );
}

} // namespace b70
