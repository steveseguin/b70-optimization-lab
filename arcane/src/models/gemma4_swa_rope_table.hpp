#pragma once
// Issue #247 / Wave-22N: exact position-major sliding-window RoPE angle table.
// The table is rebuilt for every qualifying prefill chunk and is shared only by that layer's Q and K launches.

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include "xe2_ops.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70 {

inline bool gemma4_swa_rope_table_env_enabled() noexcept {
    const char* value = std::getenv("B70_GEMMA4_SWA_ROPE_TABLE");
    if (!value || value[0] == '\0') return false;
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "FALSE") != 0 && std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "OFF") != 0;
}

inline bool gemma4_swa_rope_table_eligible(
    bool enabled, bool wide, bool is_swa, bool has_rope_factors, bool queue_in_order,
    int M, int max_M, int head_dim, int rope_dim, float theta, const void* table
) noexcept {
    return enabled && !wide && is_swa && !has_rope_factors && queue_in_order && table &&
           M >= 256 && M <= max_M && head_dim >= rope_dim && rope_dim > 0 && (rope_dim & 1) == 0 &&
           theta > 0.0f && std::isfinite(theta);
}

#ifndef B70_SHARED_HOST_ONLY

struct Gemma4SwaRopeTableBuildKernel {
    sycl::float2* table;
    int M, rope_dim, pos0;
    float theta;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>,
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int half = rope_dim / 2;
        const int total = M * half;
        const int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        const int i = g % half;
        const int m = g / half;
        // Keep launch_rope's exact expression order and SYCL math entry points.
        const float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float angle = static_cast<float>(pos0 + m) * freq;
        table[g] = sycl::float2(sycl::cos(angle), sycl::sin(angle));
    }
};

struct Gemma4SwaRopeTableApplyKernel {
    float* buf;
    const sycl::float2* table;
    int M, n_heads, head_dim, rope_dim;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>,
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int half = rope_dim / 2;
        const int total = M * n_heads * half;
        const int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        const int i = g % half;
        const int tmp = g / half;
        const int h = tmp % n_heads;
        const int m = tmp / n_heads;
        const sycl::float2 cs = table[m * half + i];
        float* p = buf + (static_cast<size_t>(m) * n_heads + h) * head_dim;
        const float x0 = p[i], x1 = p[i + half];
        p[i] = x0 * cs.x() - x1 * cs.y();
        p[i + half] = x0 * cs.y() + x1 * cs.x();
    }
};

inline sycl::event launch_gemma4_swa_rope_table_build(
    sycl::queue& q, sycl::float2* table, int M, int rope_dim, int pos0, float theta
) {
    if (!table || M <= 0 || rope_dim <= 0 || (rope_dim & 1) != 0)
        throw std::invalid_argument("Invalid Gemma-4 SWA RoPE table build");
    const int total = M * (rope_dim / 2);
    constexpr int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    return q.parallel_for(sycl::nd_range<1>(glob, wg),
        Gemma4SwaRopeTableBuildKernel{table, M, rope_dim, pos0, theta});
}

inline sycl::event launch_gemma4_swa_rope_table_apply(
    sycl::queue& q, float* buf, const sycl::float2* table,
    int M, int n_heads, int head_dim, int rope_dim
) {
    if (!buf || !table || M <= 0 || n_heads <= 0 || rope_dim <= 0 ||
        (rope_dim & 1) != 0 || head_dim < rope_dim)
        throw std::invalid_argument("Invalid Gemma-4 SWA RoPE table apply");
    const int total = M * n_heads * (rope_dim / 2);
    constexpr int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    return q.parallel_for(sycl::nd_range<1>(glob, wg),
        Gemma4SwaRopeTableApplyKernel{buf, table, M, n_heads, head_dim, rope_dim});
}

#endif // B70_SHARED_HOST_ONLY
} // namespace b70
