// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/kernel_plan_config.hpp — host-side parsing of the environment options of env-free kernel headers.
// Kernel headers under kernels/ take the results as plain arguments and never include this file.
//
// Each reader keeps the lifetime and spelling rules of the kernel header it came from:
//   latched  : read once per process, at the first call
//   per call : read again on every call, so a test may change the variable between launches

#include "dispatch_m.hpp"
#include "kernel_plan_types.hpp"
#include "platform.hpp"
#include "xebit4_int8_mode.hpp"
#include "xebit4_tp_mode.hpp"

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

// Off when the text starts with 0. Unset and empty are on.
inline bool not_leading_zero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !(v && v[0] == '0');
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

// B70_IQ3S_MOE_FAST, B70_IQ3S_DOWN_ODD8, B70_IQ_MOE_FAST, B70_IQ_MOE_UNROLL (off when the text starts with 0),
// B70_IQ3S_SKIP_NONLOCAL_SLM (on for exactly 1 / true / on / yes), B70_IQ3S_GU_STATS (on for exactly 1). Latched.
inline const IquantMoePlan& iquant_moe_plan() noexcept {
    static const IquantMoePlan p = [] {
        IquantMoePlan r;
        r.iq3s_moe_fast = detail::not_leading_zero("B70_IQ3S_MOE_FAST");
        r.iq3s_down_odd8 = detail::not_leading_zero("B70_IQ3S_DOWN_ODD8");
        r.iq_moe_fast = detail::not_leading_zero("B70_IQ_MOE_FAST");
        r.iq_moe_unroll = detail::not_leading_zero("B70_IQ_MOE_UNROLL");
        const char* skip = std::getenv("B70_IQ3S_SKIP_NONLOCAL_SLM");
        r.iq3s_skip_nonlocal_slm = skip && (std::strcmp(skip, "1") == 0 || std::strcmp(skip, "true") == 0 ||
                                            std::strcmp(skip, "on") == 0 || std::strcmp(skip, "yes") == 0);
        const char* stats = std::getenv("B70_IQ3S_GU_STATS");
        r.iq3s_gu_stats = stats && std::strcmp(stats, "1") == 0;
        return r;
    }();
    return p;
}

// The B70_* switches of XeBit4Plan are latched together at the first call. int8_prefill, multi_gpu, verify and
// verify_chunk are read again on every call, so never keep the result across launches.
inline XeBit4Plan xebit4_plan() noexcept {
    static const XeBit4Plan latched = [] {
        XeBit4Plan r;
        const bool w8g = env_flag("B70_XEBIT4_W8G", true);
        r.w8g_dense = w8g && env_flag("B70_XEBIT4_W8G_DENSE", true);
        r.w8g_shexp = w8g && env_flag("B70_XEBIT4_W8G_SHEXP", true);
        r.w8g_moe = w8g && env_flag("B70_XEBIT4_W8G_MOE", true);
        r.xmx_prefill = env_flag("B70_XMX_PREFILL", true);
        r.xmx_nt2 = env_flag("B70_XEBIT4_XMX_NT2", true);
        r.esimd_xmx = env_flag("B70_XEBIT4_ESIMD_XMX", true);
        r.esimd_xmx_v2 = env_flag("B70_XEBIT4_ESIMD_XMX_V2", true);
        r.coop_xmx = env_flag("B70_XEBIT4_COOP_XMX", true);
        r.coop_ks_lossless = env_flag("B70_XEBIT4_COOP_KS_LOSSLESS", false);
        r.fuse_hc_up_prefill = env_flag("B70_ESIMD_XMX", true) && env_flag("B70_XEBIT4_FUSE_HC_UP_PREFILL", true);
        r.fuse_hc_fwht = env_int("B70_XEBIT4_FUSE_HC_FWHT", -1);
        return r;
    }();
    XeBit4Plan p = latched;
    p.int8_prefill = ::b70::xebit4_int8_prefill_enabled();
    p.multi_gpu = ::b70::xebit4_is_multi_gpu();
    p.verify = verify_mode_on();
    p.verify_chunk = verify_chunk_width();
    return p;
}

// B70_GDN_XMX, _MIN_M, _PREC, _NPAIR, _SEG, _FUSED, latched.
inline const GdnXmxPlan& gdn_xmx_plan() noexcept {
    static const GdnXmxPlan p = [] {
        GdnXmxPlan r;
        r.enabled = env_flag("B70_GDN_XMX", true);
        r.min_m = env_int("B70_GDN_XMX_MIN_M", 64);
        r.prec = env_int("B70_GDN_XMX_PREC", 1);
        r.npair = env_int("B70_GDN_XMX_NPAIR", 0);
        r.seg_tokens = env_int("B70_GDN_XMX_SEG", 4096);
        r.fused = env_flag("B70_GDN_XMX_FUSED", false);
        return r;
    }();
    return p;
}

// B70_QSA_SCORE_FAST, latched.
inline bool qsa_score_fast_enabled() noexcept {
    static const bool on = env_flag("B70_QSA_SCORE_FAST", true);
    return on;
}

// B70_QSA_SPARSE_FAST, latched per Q8_KV specialization, plus qsa_score_fast_enabled().
template <bool Q8_KV = false>
inline QsaPlan qsa_plan() noexcept {
    static const bool sparse_fast = env_flag("B70_QSA_SPARSE_FAST", true);
    return {qsa_score_fast_enabled(), sparse_fast};
}

namespace detail {

// B70_XMX_SPARSE_ATTN when set, else B70_XMX_PREFILL when set, else on. Off only for a number equal to 0; text
// that is no number is on.
inline bool xmx_sparse_attn() noexcept {
    const auto parse_flag = [](const char* s) {
        if (!s || !*s) return true;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        return !(end != s && v == 0);
    };
    if (const char* e = std::getenv("B70_XMX_SPARSE_ATTN")) return parse_flag(e);
    if (const char* ep = std::getenv("B70_XMX_PREFILL")) return parse_flag(ep);
    return true;
}

// The switches of OpsDispatchPlan that no Q8_KV template read: one latch for the process.
inline const OpsDispatchPlan& ops_shared_switches() noexcept {
    static const OpsDispatchPlan p = [] {
        OpsDispatchPlan r;
        r.esimd_decode = env_flag("B70_ESIMD_DECODE", true);
        r.esimd_gdn = env_flag("B70_ESIMD_GDN", true);
        r.gdn_chunk = env_flag("B70_GDN_CHUNK", true);
        r.xmx_sparse_attn = xmx_sparse_attn();
        return r;
    }();
    return p;
}

} // namespace detail

// Latched once per process; set B70_GQA_SPLITK_ESIMD before the first call (or restart process).
// Only enabled explicitly by non-Lossless callers (e.g. qwen35_graph.hpp).
inline bool gqa_splitk_esimd_enabled() noexcept {
    static const bool v = env_flag("B70_GQA_SPLITK_ESIMD", true);
    return v;
}

// B70_FA2_XMX, B70_FD_GQA8, B70_FLASH_DECODE, B70_FLASH_DECODE_WIDE, latched per Q8_KV specialization, plus the
// readers above for the other fields. verify is read again on every call, so never keep the result across launches.
template <bool Q8_KV = false>
inline OpsDispatchPlan ops_dispatch_plan() noexcept {
    static const OpsDispatchPlan latched = [] {
        OpsDispatchPlan r = detail::ops_shared_switches();
        r.fa2_xmx = env_flag("B70_FA2_XMX", true);
        r.fa2_esimd = fa2_esimd_enabled<Q8_KV>();
        r.fa_xmx = gqa_fa_xmx_plan<Q8_KV>();
        r.splitk = gqa_splitk_enabled();
        r.splitk_esimd = false; // opt-in per non-Lossless caller via gqa_splitk_esimd_enabled()
        r.splitk_dpas = env_flag("B70_GQA_SPLITK_DPAS", true); // rollback B70_GQA_SPLITK_DPAS=0 -> E7 SLM
        r.fd_gqa8 = env_flag("B70_FD_GQA8", true);
        r.flash_decode = env_flag("B70_FLASH_DECODE", true);
        r.flash_decode_wide = env_flag("B70_FLASH_DECODE_WIDE", true);
        r.gdn_xmx = gdn_xmx_plan();
        r.qsa = qsa_plan<Q8_KV>();
        return r;
    }();
    OpsDispatchPlan p = latched;
    p.verify = verify_mode_on();
    return p;
}

// All 23 B70_* switches of xe2_gemv.hpp, latched once per process. Sub-plans (xebit4, verify) are refreshed on
// every call so never cache the returned GemvPlan across launches. SYCL pools are attached by gemv_runtime_plan().
inline GemvPlan gemv_plan() noexcept {
    static const GemvPlan latched = [] {
        GemvPlan r;
        r.df2_esimd_m8 = env_flag("B70_DF2_ESIMD_M8", true);
        r.esimd_decode = env_flag("B70_ESIMD_DECODE", true);
        r.esimd_gdn_ba = env_flag("B70_ESIMD_GDN_BA", true);
        r.esimd_hc_up_bf16 = env_flag("B70_ESIMD_HC_UP_BF16", true);
        r.esimd_moe_down = env_flag("B70_ESIMD_MOE_DOWN", true);
        r.esimd_xmx = env_flag("B70_ESIMD_XMX", true);
        r.hc_down_q8p_fast = env_flag("B70_HC_DOWN_Q8P_FAST", true);
        r.iq3s_xmx_wide = env_flag("B70_IQ3S_XMX_WIDE", true);
        r.iq4xs_dec_fast = env_flag("B70_IQ4XS_DEC_FAST", true);
        r.iq_dense_fast = env_flag("B70_IQ_DENSE_FAST", true);
        r.iq_xmx_fast = env_flag("B70_IQ_XMX_FAST", true);
        r.iq_xmx_wide = env_flag("B70_IQ_XMX_WIDE", true);
        r.moe_mt = env_int("B70_MOE_MT", 0);
        r.moe_small_m_max = env_int("B70_MOE_SMALL_M_MAX", 32);
        r.moe_small_n_nsg = env_int("B70_MOE_SMALL_N_NSG", 4);
        r.moe_xmx = env_flag("B70_MOE_XMX", true);
        r.rx_verify_wide = env_flag("B70_RX_VERIFY_WIDE", true);
        r.simd_wide_max = env_int("B70_SIMD_WIDE_MAX", 32);
        r.xebit4_moe_mt = env_int("B70_XEBIT4_MOE_MT", 0);
        r.xebit4_xmx_nt2 = env_int("B70_XEBIT4_XMX_NT2", 2);
        r.xe_lpg_full_tiles = env_flag("B70_XE_LPG_FULL_TILES", true);
        r.xe_lpg_q8_r4 = env_flag("B70_XE_LPG_Q8_R4", true);
        r.xmx_prefill = env_flag("B70_XMX_PREFILL", true);
        return r;
    }();
    GemvPlan p = latched;
    p.xebit4 = xebit4_plan();
    p.iquant_moe = iquant_moe_plan();
    p.gguf_fast_esimd = gguf_fast_esimd_enabled();
    p.verify = verify_mode_on();
    return p;
}

static_assert(kPlanVerifyRows == kVerifyChunkMax);
static_assert(plan_verify_grf(8, 6) == verify_wide_grf(8, 6) && plan_verify_grf(6, 6) == verify_wide_grf(6, 6));

} // namespace kernel_plan

namespace detail {
// The name that the model graphs use.
inline bool gqa_splitk_enabled() noexcept { return kernel_plan::gqa_splitk_enabled(); }
} // namespace detail

} // namespace b70
