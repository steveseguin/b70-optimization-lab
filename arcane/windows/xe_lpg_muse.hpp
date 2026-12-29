#pragma once
#if !defined(_WIN32) || !defined(B70_XE_LPG)
#error "Only the Windows Xe-LPG Muse graph uses this dispatch"
#endif

#include "ggml_types.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "xe_lpg_muse_tiles.hpp"
#include "xe_lpg_muse_upload.hpp"
#include "iquant_lut_cache.hpp"
#endif

namespace b70::xe_lpg_muse {

// Unsloth UD-IQ3_XXS uses all three. Embeddings have their own eligibility check.
inline constexpr bool raw_iquant(uint32_t t) noexcept {
    return t == GGML_IQ3_XXS || t == GGML_IQ3_S || t == GGML_IQ2_S;
}

#ifndef B70_SHARED_HOST_ONLY
// Reuse the FP32 SIMD16 kernel on original GGUF bytes for both prompt and decode.
inline bool try_iquant(sycl::queue& q, const DevWeight& w, const float* src, float* dst, int m) {
    if (!raw_iquant(w.type)) return false;
    if (!try_launch_iquant_gemm(q, iquant_detail::device_lut(q), w.type, w.ptr, src, dst, w.N, w.K, m))
        throw std::runtime_error("Muse: Xe-LPG raw I-quant projection failed for " +
                                 std::string(ggml_type_name(w.type)));
    return true;
}
#endif

} // namespace b70::xe_lpg_muse
