#pragma once
// arcane/voice/tensor_ops.hpp
// Thin backend vtable (function-pointer table) decoupling voice model/IO code
// from CPU vs future SYCL (Xe2/Xe1 libarcane_voice_sycl.so) implementations.
//
// C ABI note: all function pointer typedefs below have pure C-compatible signatures
// (POD scalars/pointers only, no references, exceptions, or C++ objects). Shared-library
// backend factories and context destructors exported for dynamic loading MUST be
// declared with `extern "C"` linkage and must not let C++ exceptions cross the boundary.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "simd_avx2.hpp"

namespace arcane::voice::tensor_ops {

inline constexpr uint32_t kBackendAbiVersion = 1u;

struct Backend {
    uint32_t abi_version = kBackendAbiVersion;
    uint32_t struct_size = sizeof(Backend);
    const char* name = "cpu";
    void* ctx = nullptr;

    using GemvF32Fn = void (*)(void* ctx, const float* w, const float* x, float* y,
                               size_t rows, size_t cols, bool accum);
    using GemvF16Fn = void (*)(void* ctx, const uint16_t* w, const float* x, float* y,
                               size_t rows, size_t cols, bool accum);
    using Conv1dFn = void (*)(void* ctx, const float* in, size_t in_channels, size_t in_len,
                              const float* weight, size_t out_channels, size_t kernel_size,
                              float* out, size_t stride, size_t dilation, size_t pad,
                              size_t groups, const float* bias);
    using LayerNormFn = void (*)(void* ctx, const float* x, float* y, size_t rows, size_t cols,
                                 const float* weight, const float* bias, float eps);
    using GroupNormFn = void (*)(void* ctx, const float* x, float* y, size_t N, size_t C, size_t L,
                                 size_t num_groups, const float* weight, const float* bias, float eps);
    using UnaryFn = void (*)(void* ctx, const float* x, float* y, size_t n);
    using SnakeFn = void (*)(void* ctx, const float* x, float* y, size_t n, float alpha);
    using DestroyFn = void (*)(void* ctx);

    GemvF32Fn gemv_f32 = nullptr;
    GemvF16Fn gemv_f32_f16 = nullptr;
    Conv1dFn conv1d = nullptr;
    LayerNormFn layernorm = nullptr;
    UnaryFn silu = nullptr;
    UnaryFn gelu = nullptr;
    SnakeFn snake = nullptr;

    // Appended after the original core slots for layout stability. Optional for
    // backwards-compatible custom vtables: valid() checks the original core slots.
    GroupNormFn groupnorm = nullptr;
    DestroyFn destroy = nullptr; // optional context cleanup hook

    bool valid() const noexcept {
        return gemv_f32 && gemv_f32_f16 && conv1d && layernorm && silu && gelu && snake;
    }
};

namespace detail {

inline void require_nonnull(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("tensor_ops backend: null pointer for ") + what);
}

inline void cpu_gemv_f32(void*, const float* w, const float* x, float* y,
                         size_t rows, size_t cols, bool accum) {
    if (rows == 0) return;
    require_nonnull(y != nullptr, "gemv_f32 y");
    require_nonnull(w != nullptr && (cols == 0 || x != nullptr), "gemv_f32 w/x");
    simd::gemv_f32(w, x, y, rows, cols, accum);
}

inline void cpu_gemv_f32_f16(void*, const uint16_t* w, const float* x, float* y,
                             size_t rows, size_t cols, bool accum) {
    if (rows == 0) return;
    require_nonnull(y != nullptr, "gemv_f32_f16 y");
    require_nonnull(w != nullptr && (cols == 0 || x != nullptr), "gemv_f32_f16 w/x");
    simd::gemv_f32_f16(w, x, y, rows, cols, accum);
}

inline void cpu_conv1d(void*, const float* in, size_t in_channels, size_t in_len,
                       const float* weight, size_t out_channels, size_t kernel_size,
                       float* out, size_t stride, size_t dilation, size_t pad,
                       size_t groups, const float* bias) {
    const size_t out_len = simd::conv1d_out_len(in_len, kernel_size, stride, dilation, pad);
    if (out_channels == 0 || out_len == 0) return;
    require_nonnull(in != nullptr && weight != nullptr && out != nullptr, "conv1d buffers");
    simd::conv1d_f32(in, in_channels, in_len, weight, out_channels, kernel_size,
                     out, stride, dilation, pad, groups, bias);
}

inline void cpu_layernorm(void*, const float* x, float* y, size_t rows, size_t cols,
                          const float* weight, const float* bias, float eps) {
    if (cols == 0) throw std::invalid_argument("layernorm: cols must be > 0");
    if (rows == 0) return;
    require_nonnull(x != nullptr && y != nullptr, "layernorm x/y");
    simd::layernorm_f32(x, y, rows, cols, weight, bias, eps);
}

inline void cpu_groupnorm(void*, const float* x, float* y, size_t N, size_t C, size_t L,
                          size_t num_groups, const float* weight, const float* bias, float eps) {
    if (N == 0) {
        if (num_groups == 0 || C == 0 || C % num_groups != 0 || L == 0 || !(eps > 0.0f)) {
            throw std::invalid_argument("groupnorm: invalid shape or eps");
        }
        return;
    }
    require_nonnull(x != nullptr && y != nullptr, "groupnorm x/y");
    simd::groupnorm_f32(x, y, N, C, L, num_groups, weight, bias, eps);
}

inline void cpu_silu(void*, const float* x, float* y, size_t n) {
    if (n == 0) return;
    require_nonnull(x != nullptr && y != nullptr, "silu x/y");
    simd::silu_f32(x, y, n);
}

inline void cpu_gelu(void*, const float* x, float* y, size_t n) {
    if (n == 0) return;
    require_nonnull(x != nullptr && y != nullptr, "gelu x/y");
    simd::gelu_f32(x, y, n);
}

inline void cpu_snake(void*, const float* x, float* y, size_t n, float alpha) {
    if (n == 0) return;
    require_nonnull(x != nullptr && y != nullptr, "snake x/y");
    simd::snake_f32(x, y, n, alpha);
}

} // namespace detail

inline const Backend& cpu_backend() {
    static const Backend b = []() {
        Backend v;
        v.abi_version = kBackendAbiVersion;
        v.struct_size = sizeof(Backend);
        v.name = "cpu-avx2-dispatch";
        v.ctx = nullptr;
        v.gemv_f32 = detail::cpu_gemv_f32;
        v.gemv_f32_f16 = detail::cpu_gemv_f32_f16;
        v.conv1d = detail::cpu_conv1d;
        v.layernorm = detail::cpu_layernorm;
        v.silu = detail::cpu_silu;
        v.gelu = detail::cpu_gelu;
        v.snake = detail::cpu_snake;
        v.groupnorm = detail::cpu_groupnorm;
        v.destroy = nullptr; // ctx is not heap-owned by cpu_backend
        return v;
    }();
    return b;
}

} // namespace arcane::voice::tensor_ops
