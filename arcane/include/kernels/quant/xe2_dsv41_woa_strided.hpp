#pragma once
// DeepSeek V4.1 lossless wo_a, raw GGUF Q5_K only (#440).
#include <cstddef>
#include <cstdint>

#ifndef B70_SHARED_HOST_ONLY
#include "dispatch_m.hpp"
#include "xe2_gemv.hpp"
#endif

namespace b70::dsv41_prefill_fast {
namespace woa_1launch {
inline constexpr int groups = 8, k = 4096, n = 1024;
inline constexpr int x_pitch = groups * k, y_pitch = groups * n;
inline constexpr int blocks = k / 256, row_bytes = blocks * 176;
inline constexpr int wg_rows = 8;
static_assert(n % wg_rows == 0);

// No work-group straddles a group boundary. Only X needs a group base.
constexpr size_t x_base(size_t wg) noexcept { return (wg / (n / wg_rows)) * k; }

inline bool valid_io(const void* weights, const void* attn, const void* cat, int M) noexcept {
    if (M < 1 || M > 8 || !weights || !attn || !cat) return false;
    const uintptr_t w = uintptr_t(weights), x = uintptr_t(attn), y = uintptr_t(cat);
    if ((w & 15u) || ((x | y) & 63u)) return false;
    constexpr size_t wb = size_t(y_pitch) * row_bytes;
    const size_t xb = size_t(M) * x_pitch * sizeof(float);
    const size_t yb = size_t(M) * y_pitch * sizeof(float);
    if (wb > UINTPTR_MAX - w || xb > UINTPTR_MAX - x || yb > UINTPTR_MAX - y) return false;
    return (y + yb <= x || x + xb <= y) && (y + yb <= w || w + wb <= y);
}

#ifndef B70_SHARED_HOST_ONLY
template<int M>
struct Dsv41LosslessWoA1LaunchKernel {
    using Raw = GemvMRKernel<GGML_Q5_K, M, 1>;
    static_assert(Raw::WG_ROWS == wg_rows && Raw::WG_SG == wg_rows && Raw::GRF == 128 && B70_SG == 16);
    const uint8_t* weights;
    const float* attn;
    float* cat;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const {
        return Raw{}.get(tag);  // grf_size<128>, sub_group_size<16>
    }

    void operator()(sycl::nd_item<1> it) const {
        // Aligned project_rows selects R=1 for N=1024, including M=1.
        // In the raw Q5_K branch n_blocks alone bounds K. K is the X
        // stride, N is both the global row bound and the Y stride. Keep
        // the original lane map, both half-block mac chains, SIMD16
        // reduction and final +0.0f (null bias) inside the same operator.
        Raw{.W = weights, .X = attn + x_base(it.get_group(0)), .Y = cat, .bias = nullptr,
            .row_bytes = row_bytes, .N = y_pitch, .K = x_pitch, .n_blocks = blocks, .add_to_y = false}(it);
    }
};
#endif
} // namespace woa_1launch

#ifndef B70_SHARED_HOST_ONLY
// False means nothing was submitted. The graph's row-invariant lossless
// VerifyScope keeps M=8 on raw GEMV. Preserve the caller's XMX fallback
// outside that scope, where launch_gemm can instead split K four ways.
[[nodiscard]] inline bool launch_dsv41_lossless_strided_woa_1launch_q5k(
    sycl::queue& q, const void* weights, const float* attn, float* cat, int M) {
    if (!q.is_in_order() || !woa_1launch::valid_io(weights, attn, cat, M)) return false;
#ifdef B70_XE_LPG
    // Xe-LPG uses launch_gemm_typed<Q5_K, 8> with a different lane map.
    return false;
#else
    if (dispatch_m(M) == 8) {
        static const bool use_xmx = env_flag("B70_XMX_PREFILL", true);
        if (use_xmx) return false;
    }
    with_rows_1to8(M, [&](auto rows) {
        using Kernel = woa_1launch::Dsv41LosslessWoA1LaunchKernel<decltype(rows)::value>;
        constexpr size_t local = woa_1launch::wg_rows * B70_SG;
        constexpr size_t global = woa_1launch::y_pitch * B70_SG;
        auto ev = q.parallel_for(sycl::nd_range<1>(global, local),
                                 Kernel{static_cast<const uint8_t*>(weights), attn, cat});
        ::b70::prof_emit(ev);
    });
    return true;
#endif
}
#endif
} // namespace b70::dsv41_prefill_fast
