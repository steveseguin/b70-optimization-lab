#pragma once
// Raw, row-invariant DeepSeek 4.1 prefill. The graph owns the mode/layout
// checks (!balanced_mode, !dense_xmx_packed, verify_rows == 0, row_invariant).
// Its VerifyScope also keeps Q5_K at M=8 on the decode arithmetic.
#include "dispatch_m.hpp"
#include "gguf.hpp"
#include "xe2_dsv41_lossless_q5k.hpp"
#include "xe2_dsv41_lossless_q6k.hpp"
#include "xe2_dsv41_lossless_q8_0.hpp"
#include "xe2_dsv41_lossless_shexp.hpp"
#include "xe2_dsv41_woa_strided.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>

namespace b70::dsv41_lossless_pf_slice {

template<class Fn>
bool run_row_slices(int M, int cap, Fn&& fn) {
    if (M <= 0 || cap <= 0 || cap > 8) return false;
    for (int off = 0; off < M;) {
        const int s = verify_chunk_cap(std::min(M - off, cap), kVerifyChunkMax);
        if constexpr (std::is_void_v<std::invoke_result_t<Fn&, int, int>>)
            fn(off, s);
        else if (!fn(off, s))
            return false;
        off += s;
    }
    return true;
}

struct SlicePlan {
    int total_rows = 0;
    int max_slice = 0;
    const float* x = nullptr;
    float* y = nullptr;
    int x_pitch = 0, y_pitch = 0;
    float* kv = nullptr;
    int kv_pitch = 0;

    // Only a rejected plan returns false. Never ask the caller to fall back
    // over already submitted rows if a kernel's contract changes.
    template<class Fn>
    bool run(Fn&& launch) const {
        return run_row_slices(total_rows, max_slice, [&](int off, int s) {
            const size_t row = size_t(off);
            if (!launch(x + row * x_pitch, y + row * y_pitch, kv ? kv + row * kv_pitch : nullptr, s))
                throw std::logic_error("DeepSeek41: validated lossless prefill slice rejected");
        });
    }
};

namespace detail {
struct Buffer {
    const void* ptr;
    size_t rows, row_bytes, alignment;
};

// Compare complete ranges, including read/read pairs. Per-slice validation
// alone misses an early output aliasing a later input. Every supported float
// pitch is a multiple of 64 bytes, so alignment holds at every row boundary.
inline bool valid_buffers(bool in_order, int M, std::initializer_list<Buffer> buffers) noexcept {
#ifdef B70_XE_LPG
    (void)in_order; (void)M; (void)buffers;
    return false;
#else
    if (!in_order || M <= 8 || !verify_mode_on()) return false;
    for (auto a = buffers.begin(); a != buffers.end(); ++a) {
        const uintptr_t start = uintptr_t(a->ptr);
        if (!start || start % a->alignment || !a->row_bytes ||
            a->rows > (UINTPTR_MAX - start) / a->row_bytes) return false;
        const uintptr_t end = start + a->rows * a->row_bytes;
        for (auto b = buffers.begin(); b != a; ++b) {
            const uintptr_t other = uintptr_t(b->ptr);
            if (other < end && start < other + b->rows * b->row_bytes) return false;
        }
    }
    return true;
#endif
}

inline Buffer weight(uint32_t type, const void* ptr, int N, size_t rb) noexcept {
    return {ptr, size_t(N), rb, type == GGML_Q8_0 ? 2u : 16u};
}
inline Buffer rows(const float* ptr, int M, int pitch) noexcept {
    return {ptr, size_t(M), size_t(pitch) * sizeof(float), 64};
}
inline bool supported_type(uint32_t type, bool q8_enabled) noexcept {
    return type == GGML_Q5_K || type == GGML_Q6_K || (type == GGML_Q8_0 && q8_enabled);
}

// Decode's tuned Q6_K table returns 0 for some widths, including short
// wq_b tails. R=2 is already instantiated for every M and keeps the same
// per-output lane map and accumulation order. R=4 remains selected for wo_b.
inline int q6k_rows(int N, int K, int s) noexcept {
    const int r = dsv41_lossless_q6k::detail::q6k_mr_cfg(N, K, s);
    return r ? r : 2;
}
} // namespace detail

inline SlicePlan plan_strided_woa(bool in_order, uint32_t type, const void* w, size_t rb, int K, int N,
                                  const float* attn, float* cat, int M, bool lossless_q8_mr) {
    namespace woa = dsv41_prefill_fast::woa_1launch;
    if (!detail::supported_type(type, lossless_q8_mr) || K != woa::k || N != woa::y_pitch ||
        rb != ggml_row_bytes(type, K) ||
        !detail::valid_buffers(in_order, M, {detail::weight(type, w, N, rb),
            detail::rows(attn, M, woa::x_pitch), detail::rows(cat, M, N)})) return {};
    return {M, 8, attn, cat, woa::x_pitch, N};
}

inline SlicePlan plan_dual_shexp(bool in_order, uint32_t gate_type, uint32_t up_type,
                                 const void* gate, const void* up, size_t gate_rb, size_t up_rb,
                                 const float* x, float* sh_a, float limit, int M, int FF, int K,
                                 bool lossless_q8_mr) {
    if (gate_type != up_type || !(gate_type == GGML_Q5_K || (gate_type == GGML_Q8_0 && lossless_q8_mr)) ||
        FF != 2304 || K != 5120 || !(limit > 0.0f) || !std::isfinite(limit) ||
        gate_rb != ggml_row_bytes(gate_type, K) || up_rb != gate_rb ||
        !detail::valid_buffers(in_order, M, {detail::weight(gate_type, gate, FF, gate_rb),
            detail::weight(up_type, up, FF, up_rb), detail::rows(x, M, K), detail::rows(sh_a, M, FF)})) return {};
    return {M, 8, x, sh_a, K, FF};
}

inline SlicePlan plan_dual_qkv(bool in_order, uint32_t q_type, uint32_t kv_type,
                               const void* wq, const void* wkv, size_t q_rb, size_t kv_rb,
                               const float* x, float* qa, float* kv_raw, int M, int Nq, int Nkv, int K,
                               bool lossless_q8_dual_qkv = false) {
    if (q_type != kv_type || !detail::supported_type(q_type, lossless_q8_dual_qkv) ||
        Nq != 1280 || Nkv != 512 || K != 5120 || q_rb != ggml_row_bytes(q_type, K) || kv_rb != q_rb ||
        !detail::valid_buffers(in_order, M, {detail::weight(q_type, wq, Nq, q_rb),
            detail::weight(kv_type, wkv, Nkv, kv_rb), detail::rows(x, M, K),
            detail::rows(qa, M, Nq), detail::rows(kv_raw, M, Nkv)})) return {};
    return {M, q_type == GGML_Q5_K ? 6 : 8, x, qa, K, Nq, kv_raw, Nkv};
}

inline SlicePlan plan_multirow(bool in_order, uint32_t type, const void* w, size_t rb, const float* x,
                               float* y, int M, int N, int K, bool lossless_q8_mr) {
    const bool supported =
        (type == GGML_Q5_K && dsv41_lossless_q5k::detail::supported_shape(N, K)) ||
        (type == GGML_Q6_K && dsv41_lossless_q6k::detail::supported_shape(N, K)) ||
        (type == GGML_Q8_0 && lossless_q8_mr && dsv41_lossless_q8_0::detail::supported_shape(N, K));
    if (!supported || rb != ggml_row_bytes(type, K) ||
        !detail::valid_buffers(in_order, M, {detail::weight(type, w, N, rb),
            detail::rows(x, M, K), detail::rows(y, M, N)})) return {};
    return {M, type == GGML_Q5_K ? 6 : 8, x, y, K, N};
}

#ifndef B70_SHARED_HOST_ONLY
[[nodiscard]] inline bool try_launch_sliced_strided_woa_lossless(
    sycl::queue& q, uint32_t type, const void* w, size_t rb, int K, int N, const float* attn,
    float* cat, int M, bool lossless_q8_mr) {
    const auto plan = plan_strided_woa(q.is_in_order(), type, w, rb, K, N, attn, cat, M, lossless_q8_mr);
    return plan.run([&](const float* a, float* c, float*, int s) {
        if (type == GGML_Q8_0)
            return dsv41_lossless_q8_0::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, w, a, c, s);
        if (type == GGML_Q6_K)
            return dsv41_lossless_q6k::launch_dsv41_lossless_strided_woa_1launch_q6k(q, w, a, c, s);
        return dsv41_prefill_fast::launch_dsv41_lossless_strided_woa_1launch_q5k(q, w, a, c, s);
    });
}

[[nodiscard]] inline bool try_launch_sliced_dual_shexp_lossless(
    sycl::queue& q, uint32_t gate_type, uint32_t up_type, const void* gate, const void* up,
    size_t gate_rb, size_t up_rb, const float* x, float* sh_a, float limit, int M, int FF, int K,
    bool lossless_q8_mr) {
    const auto plan = plan_dual_shexp(q.is_in_order(), gate_type, up_type, gate, up, gate_rb, up_rb,
                                      x, sh_a, limit, M, FF, K, lossless_q8_mr);
    return plan.run([&](const float* in, float* out, float*, int s) {
        if (gate_type == GGML_Q8_0)
            return dsv41_lossless_q8_0::try_launch_dsv41_lossless_dual_shexp_q8_0(
                q, gate, up, in, out, limit, s, FF, K);
        return dsv41_lossless_shexp::try_launch_dsv41_lossless_dual_shexp(q, gate, up, in, out, limit, s, FF, K);
    });
}

[[nodiscard]] inline bool try_launch_sliced_dual_qkv_lossless(
    sycl::queue& q, uint32_t q_type, uint32_t kv_type, const void* wq, const void* wkv,
    size_t q_rb, size_t kv_rb, const float* x, float* qa, float* kv_raw, int M, int Nq, int Nkv, int K,
    bool lossless_q8_dual_qkv = false) {
    const auto plan = plan_dual_qkv(q.is_in_order(), q_type, kv_type, wq, wkv, q_rb, kv_rb,
                                    x, qa, kv_raw, M, Nq, Nkv, K, lossless_q8_dual_qkv);
    return plan.run([&](const float* in, float* a, float* kv, int s) {
        if (q_type == GGML_Q8_0)
            return dsv41_lossless_q8_0::try_launch_dsv41_lossless_dual_qkv_q8_0(q, wq, wkv, in, a, kv, s);
        if (q_type == GGML_Q6_K)
            return dsv41_lossless_q6k::try_launch_dsv41_lossless_dual_qkv_q6k(q, wq, wkv, in, a, kv, s);
        return dsv41_lossless_q5k::try_launch_dsv41_lossless_dual_qkv(q, wq, wkv, in, a, kv, s);
    });
}

[[nodiscard]] inline bool try_launch_sliced_multirow_lossless(
    sycl::queue& q, uint32_t type, const void* w, size_t rb, const float* x, float* y,
    int M, int N, int K, bool lossless_q8_mr) {
    const auto plan = plan_multirow(q.is_in_order(), type, w, rb, x, y, M, N, K, lossless_q8_mr);
    return plan.run([&](const float* in, float* out, float*, int s) {
        if (type == GGML_Q8_0)
            return dsv41_lossless_q8_0::try_launch_dsv41_lossless_multirow_q8_0(q, w, in, out, s, N, K);
        if (type == GGML_Q6_K)
            return dsv41_lossless_q6k::try_launch_dsv41_lossless_multirow_q6k(
                q, w, in, out, s, N, K, detail::q6k_rows(N, K, s));
        return dsv41_lossless_q5k::try_launch_dsv41_lossless_q5k_multi_row(q, w, in, out, s, N, K);
    });
}
#endif
} // namespace b70::dsv41_lossless_pf_slice
