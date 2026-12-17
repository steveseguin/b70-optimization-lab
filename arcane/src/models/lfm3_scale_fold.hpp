#pragma once
// Issue #216 / Wave-22Q: fold NVFP4 projection scales into their existing LFM3 consumers.
// The scaled temporary is rounded before residual addition or sigmoid, exactly as with the separate scale launch.

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include "xe2_ops.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70 {

inline constexpr bool kLfm3ScaleFoldDefault = true;

inline bool lfm3_scale_fold_env_enabled() noexcept {
    const char* value = std::getenv("B70_LFM3_SCALE_FOLD");
    if (!value || value[0] == '\0') return kLfm3ScaleFoldDefault;
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "FALSE") != 0 && std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "OFF") != 0;
}

namespace lfm3_scale_fold_detail {

// Unit scale is a true bypass, including signed-zero and signaling-NaN payloads. With -ffp-contract=off,
// storing this result in the caller's named temporary prevents reassociation into residual FMA.
inline float scale_preserving_unit(float x, float scale) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    return (scale == 1.0f) ? x : x * scale;
}

#ifndef B70_SHARED_HOST_ONLY

inline auto kernel_properties() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>
    };
}

inline void require_in_order(const sycl::queue& q) {
    if (!q.is_in_order()) throw std::invalid_argument("LFM3 scale folding requires an in-order SYCL queue");
}

struct PostNormResidualKernel {
    static constexpr int WG = 256;
    const float* op;
    float scale;
    const float* weight;
    float* x;
    int M, E;
    float eps;
    sycl::local_accessor<float, 1> partial;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
        const size_t m = it.get_group(0);
        const size_t tid = it.get_local_id(0);
        const size_t width = static_cast<size_t>(E);
        const float* row = op + m * width;
        float ss = 0.0f;
        for (size_t i = tid; i < width; i += WG) {
            const float v = scale_preserving_unit(row[i], scale);
            ss += v * v;
        }
        partial[tid] = ss;
        it.barrier(sycl::access::fence_space::local_space);
        for (size_t st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) partial[tid] += partial[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(partial[0] / static_cast<float>(E) + eps);
        float* dst = x + m * width;
        for (size_t i = tid; i < width; i += WG) {
            const float scaled = scale_preserving_unit(row[i], scale);
            // Keep the rounded product separate: dst[i] + scaled must not become fma(row[i], scale, dst[i]).
            dst[i] += weight ? (scaled * inv * weight[i]) : scaled;
        }
    }
};

struct AttentionGateKernel {
    float* attn;
    const float* gate;
    int M, n_heads, head_dim;
    float s_gate;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t count = static_cast<size_t>(M) * n_heads * head_dim;
        const size_t g = it.get_global_id(0);
        if (g >= count) return;
        const float z0 = gate[g / head_dim];
        const float z = scale_preserving_unit(z0, s_gate);
        attn[g] *= 1.0f / (1.0f + sycl::exp(-z));
    }
};

#endif // B70_SHARED_HOST_ONLY
} // namespace lfm3_scale_fold_detail

#ifndef B70_SHARED_HOST_ONLY

inline void launch_lfm3_post_norm_residual_fold(
    sycl::queue& q, const float* op, float scale, const float* weight,
    float* x, int M, int E, float eps
) {
    using Kernel = lfm3_scale_fold_detail::PostNormResidualKernel;
    lfm3_scale_fold_detail::require_in_order(q);
    if (!op || !x || M <= 0 || E <= 0)
        throw std::invalid_argument("launch_lfm3_post_norm_residual_fold: invalid arguments");
    constexpr int WG = Kernel::WG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                       Kernel{op, scale, weight, x, M, E, eps, partial});
    }));
}

inline void launch_lfm3_attention_gate_fold(
    sycl::queue& q, float* attn, const float* gate, int M, int n_heads, int head_dim, float s_gate
) {
    lfm3_scale_fold_detail::require_in_order(q);
    if (!attn || !gate || M <= 0 || n_heads <= 0 || head_dim <= 0)
        throw std::invalid_argument("launch_lfm3_attention_gate_fold: invalid arguments");
    constexpr int WG = 128;
    const size_t count = static_cast<size_t>(M) * n_heads * head_dim;
    const size_t glob = ((count + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG),
        lfm3_scale_fold_detail::AttentionGateKernel{attn, gate, M, n_heads, head_dim, s_gate}));
}

#endif // B70_SHARED_HOST_ONLY
} // namespace b70
