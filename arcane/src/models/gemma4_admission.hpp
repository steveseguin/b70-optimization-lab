#pragma once
// Shared Gemma-4 Wave-20G admission rules (#239 PLE projection trim, #250 M=256 Q4_K Q/K/V split reuse)
// and exclusive private-scratch Q4_K/Q4_K_P M=256 XMX launcher. Kept model-local to other_models_tu.cpp.

#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "xe2_gemv.hpp"
#endif

namespace b70 {

// #239: Allow prefix-width PLE model projection on unrepacked row-major weights only (planar *_P packs
// scales/headers past N * ... so output row count must not be truncated). On Xe2 keep M >= 33 with XMX
// prefill active and N > 512, K > 512 so dispatch_xmx_wide runs the identical M-tile kernel at both widths.
inline bool gemma4_ple_can_trim_model_proj(
    uint32_t wtype, const void* wptr, int w_n_experts, int w_k, int w_n,
    size_t w_row_bytes, size_t w_nbytes,
    int full_dim, int prefix_dim, int K, int M,
    bool verify_mode_active, bool xmx_prefill_on, bool xe_lpg_mode
) noexcept {
    if (!wptr || w_n_experts != 1 || w_k != K || w_n != full_dim) return false;
    if (prefix_dim <= 512 || prefix_dim >= full_dim || (prefix_dim % 128) != 0) return false;
    if (K <= 512 || (K % 32) != 0 || M < 33 || verify_mode_active) return false;
    if (!xe_lpg_mode && !xmx_prefill_on) return false;
    switch (wtype) {
        case GGML_BF16:
        case GGML_F16:
        case GGML_F32:
        case GGML_Q8_0:
            break;
        case GGML_Q4_K:
        case GGML_Q5_K:
        case GGML_Q6_K:
            if ((K % 256) != 0) return false;
            break;
        default:
            return false;
    }
    try {
        const size_t bl = ggml_block_elems(wtype);
        if (bl == 0 || (static_cast<uint64_t>(K) % bl) != 0u) return false;
        const size_t expected_rb = ggml_row_bytes(wtype, static_cast<uint64_t>(K));
        return expected_rb > 0 && w_row_bytes == expected_rb &&
               w_nbytes == expected_rb * static_cast<size_t>(full_dim);
    } catch (...) {
        return false;
    }
}

// #250: Admit M=256 Q4_K / Q4_K_P Q/K/V split-activation reuse only when single-rank, non-image, non-wide,
// write_kv && has_wv && !last_write_only, private (d_qkv_p_, d_qkv_sx_) is allocated on dev, queue is in-order,
// verify mode is off, B70_XMX_PREFILL is enabled, K > 512 divisible by 256, and all three projections match type/shape.
inline bool gemma4_qkv_can_reuse_q4k_split(
    bool flag_on, bool is_image, int tp, bool wide, bool last_write_only, bool write_kv, bool has_wv,
    bool has_private_scratch, int M, int K, int q_dim, int kv_dim,
    bool q_in_order, bool verify_mode_active, bool xmx_prefill_on, int simd_wide_max,
    uint32_t wq_t, int wq_exp, int wq_k, int wq_n,
    uint32_t wk_t, int wk_exp, int wk_k, int wk_n,
    uint32_t wv_t, int wv_exp, int wv_k, int wv_n
) noexcept {
    if (!flag_on || is_image || tp != 1 || wide || last_write_only || !write_kv || !has_wv) return false;
    if (!has_private_scratch || M != 256 || !q_in_order || verify_mode_active || !xmx_prefill_on) return false;
    if (K <= 512 || (K % 256) != 0 || q_dim < 16 || kv_dim < 16) return false;
    // Mirror xe2_gemv.hpp prefer_simd_wide guard: if B70_SIMD_WIDE_MAX >= 256 and kv_dim <= 256 && K <= 2048,
    // ordinary launch_gemm routes wk/wv through SIMD rather than XMX.
    if (simd_wide_max >= 256 && kv_dim <= 256 && K <= 2048) return false;
    if (wq_t != GGML_Q4_K && wq_t != GGML_Q4_K_P) return false;
    if (wk_t != wq_t || wv_t != wq_t) return false;
    if (wq_exp != 1 || wk_exp != 1 || wv_exp != 1) return false;
    return wq_k == K && wk_k == K && wv_k == K &&
           wq_n == q_dim && wk_n == kv_dim && wv_n == kv_dim;
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
// Identical arithmetic & dispatch geometry to launch_gemm_xmx_dpas<WType, 4, 8, false, false>,
// reading Gemma4Graph-exclusive private (dP, dSX) instead of the global xmx_scratch_pool().
template <uint32_t WType>
inline void launch_gemma4_q4k_m256_xmx_prepared(
    sycl::queue& q,
    const uint8_t* W,
    const sycl::ext::oneapi::bfloat16* dP,
    const float* dSX,
    float* Y,
    int N,
    int K
) {
    static_assert(WType == GGML_Q4_K || WType == GGML_Q4_K_P, "Unsupported Q4_K type for Gemma4 M256 prepared XMX");
    if (!q.is_in_order()) throw std::invalid_argument("Gemma4 prepared Q4_K XMX requires an in-order queue");
    if (!W || !dP || !dSX || !Y || N < 16 || K <= 512 || (K % 256) != 0)
        throw std::invalid_argument("Invalid arguments to launch_gemma4_q4k_m256_xmx_prepared");
    using KType = XmxExactGemmKernel<WType, 4, 8, false, false>;
    constexpr int SG = KType::SG;
    constexpr int NSG = 8;
    constexpr int M = 256;
    constexpr int Mpad = 256;
    const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(K);
    const size_t row_bytes = ggml_row_bytes(WType, static_cast<uint64_t>(K));
    const int gm = Mpad / KType::M_TILE;
    const int gn = (N + NSG * 16 - 1) / (NSG * 16);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn), static_cast<size_t>(gm) * NSG * SG),
                              sycl::range<2>(1, NSG * SG)),
            KType{W, dP, dSX, Y, nullptr, row_bytes, plane, N, K, M, Mpad, false, c_slm, gn, 1}
        );
    }));
}

inline void launch_gemma4_q4k_m256_xmx_prepared_typed(
    sycl::queue& q,
    uint32_t wtype,
    const uint8_t* W,
    const sycl::ext::oneapi::bfloat16* dP,
    const float* dSX,
    float* Y,
    int N,
    int K
) {
    if (wtype == GGML_Q4_K)        launch_gemma4_q4k_m256_xmx_prepared<GGML_Q4_K>(q, W, dP, dSX, Y, N, K);
    else if (wtype == GGML_Q4_K_P) launch_gemma4_q4k_m256_xmx_prepared<GGML_Q4_K_P>(q, W, dP, dSX, Y, N, K);
    else throw std::invalid_argument("Unsupported weight type in launch_gemma4_q4k_m256_xmx_prepared_typed");
}
#endif

} // namespace b70
