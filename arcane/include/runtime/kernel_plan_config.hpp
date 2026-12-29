// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/kernel_plan_config.hpp — host-side parsing of the environment options of env-free kernel headers.
// Kernel headers under kernels/ take the results as plain arguments and never include this file, except the
// older dispatchers (xe2_ops.hpp, xe2_gemv.hpp) that still read other variables themselves.
//
// Each reader keeps the lifetime and spelling rules of the kernel header it came from:
//   latched  : read once per process, at the first call
//   per call : read again on every call, so a test may change the variable between launches

#include "dispatch_m.hpp"
#include "kernel_plan_types.hpp"
#include "platform.hpp"

#include <cstdlib>
#include <cstring>

namespace b70 {
namespace kernel_plan {
namespace detail {

// Only the exact text "0" turns the option off. Unset and empty are on.
inline bool not_zero_text(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !v || std::strcmp(v, "0") != 0;
}

// Unset and empty keep the default. 0 / false / FALSE / off / OFF turn the option off, anything else on.
inline bool kquant_flag(const char* name, bool def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
           std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0;
}

} // namespace detail

// B70_VIT_GPU_PREPROC, per call.
inline bool vit_gpu_preproc_enabled() noexcept { return detail::not_zero_text("B70_VIT_GPU_PREPROC"); }

// B70_VIT_XMX, per call. The 1-pass precision switch is ::b70::vit_fast_fp16_enabled() (dispatch_m.hpp).
inline bool vit_xmx_enabled() noexcept { return detail::not_zero_text("B70_VIT_XMX"); }

// B70_FA2_ESIMD, latched per Q8_KV specialization (matching HEAD's xe2_fa2_esimd.hpp cache lifetime).
template <bool Q8_KV = false>
inline bool fa2_esimd_enabled() noexcept {
    static const bool on = detail::not_zero_text("B70_FA2_ESIMD");
    return on;
}

// B70_GQA_SPLITK, latched. Off when the text starts with 0, f or F.
inline bool gqa_splitk_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("B70_GQA_SPLITK");
        return !v || (v[0] != '0' && v[0] != 'f' && v[0] != 'F');
    }();
    return on;
}

// B70_FA_XMX, B70_FA_XMX_EXT, and (when Q8_KV) B70_FA_XMX_Q8, latched per Q8_KV specialization
// (matching HEAD's xe2_gqa_fa_xmx_ext.hpp cache lifetime; Q8_KV=false does not read B70_FA_XMX_Q8).
template <bool Q8_KV = false>
inline GqaFaXmxPlan gqa_fa_xmx_plan() noexcept {
    static const GqaFaXmxPlan p = [] {
        const bool fa_xmx = env_flag("B70_FA_XMX", true);
        const bool ext = env_flag("B70_FA_XMX_EXT", true);
        const bool q8 = Q8_KV ? env_flag("B70_FA_XMX_Q8", true) : true;
        return GqaFaXmxPlan{fa_xmx, ext, q8};
    }();
    return p;
}

// B70_GGUF_FAST_ESIMD, latched.
inline bool gguf_fast_esimd_enabled() noexcept {
    static const bool on = env_flag("B70_GGUF_FAST_ESIMD", true);
    return on;
}

// B70_KQUANT_GROUPED_DOWN_NT2, B70_KQUANT_K45_DOWN_NT2, per call.
inline KquantDownPlan kquant_down_plan() noexcept {
    return {detail::kquant_flag("B70_KQUANT_GROUPED_DOWN_NT2", true),
            detail::kquant_flag("B70_KQUANT_K45_DOWN_NT2", true)};
}

// B70_DENSE_DPAS_PREFILL_MT, B70_DENSE_DPAS_BOUNDED_TAIL, per call, plus the calling thread's verify state.
// Only launches of 16 or more rows outside verification look at the two options, so decode reads no variable.
inline DenseDpasPlan dense_dpas_plan(int M) noexcept {
    DenseDpasPlan p;
    p.verify = verify_mode_on();
    if (M >= 16 && !p.verify) {
        p.prefill_mt = env_flag("B70_DENSE_DPAS_PREFILL_MT", true);
        p.bounded_tail = env_flag("B70_DENSE_DPAS_BOUNDED_TAIL", true);
    }
    return p;
}

} // namespace kernel_plan

namespace detail {
// The name that the model graphs use.
inline bool gqa_splitk_enabled() noexcept { return kernel_plan::gqa_splitk_enabled(); }
} // namespace detail

} // namespace b70
