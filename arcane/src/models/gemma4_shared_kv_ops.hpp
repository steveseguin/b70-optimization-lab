#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <stdexcept>

namespace b70 {

struct Gemma4SharedKvRmsNormKernel {
    static constexpr int SG = 16;
    static constexpr int WG_HEADS = 16;
    float* k;
    float* v;
    const float* k_weight;
    std::size_t total_heads;
    int head_dim;
    float eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const std::size_t sg_id = static_cast<std::size_t>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const std::size_t idx = it.get_group(0) * WG_HEADS + sg_id;
        if (idx >= total_heads) return;
        float* kp = k + idx * static_cast<std::size_t>(head_dim);
        float* vp = v + idx * static_cast<std::size_t>(head_dim);
        float s = 0.0f;
        for (int i = lane; i < head_dim; i += SG) {
            const float x = kp[i];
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
};

// Only for a shared raw K/V projection. Each lane owns the same elements
// in both loops; finish the subgroup reduction before overwriting raw K.
inline sycl::event launch_gemma4_shared_kv_rmsnorm(
    sycl::queue& q, float* k, float* v, const float* k_weight,
    int M, int n_heads, int head_dim, float eps
) {
    if (!q.is_in_order()) throw std::invalid_argument("Gemma-4 shared KV norm needs an in-order queue");
    if (M <= 0 || n_heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("Invalid Gemma-4 shared KV norm dimensions");
    }
    if (!k || !v || k == v) {
        throw std::invalid_argument("Gemma-4 shared KV norm requires distinct non-null K and V buffers");
    }
    constexpr int wg_heads = Gemma4SharedKvRmsNormKernel::WG_HEADS;
    constexpr int wg = wg_heads * Gemma4SharedKvRmsNormKernel::SG;
    const std::size_t total_heads = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_heads);
    const std::size_t num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    return q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg, wg),
        Gemma4SharedKvRmsNormKernel{k, v, k_weight, total_heads, head_dim, eps}
    );
}

} // namespace b70
