// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/dsv41_plan_config.hpp — host-side environment readers for DeepSeek-V4.1 kernel headers.
// Kernel headers under kernels/ take Dsv41Plan by const reference and never include this file.
// Each reader preserves the original spelling rule and lifetime (latched vs per call).

#include "dsv41_plan_types.hpp"
#include "platform.hpp"

#if __has_include("dispatch_m.hpp")
#include "dispatch_m.hpp"
#define B70_DSV41_PLAN_HAS_DISPATCH_M 1
#endif

#include <cstdlib>
#include <cstring>

namespace b70::kernel_plan {
namespace dsv41_detail {

// Exact text "0" turns the option off; unset, empty, and "00" stay on.
inline bool not_exact_zero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !v || std::strcmp(v, "0") != 0;
}

// Single-digit '1'..'3' override for QTileArm; -1 otherwise.
inline int parse_mla_qtile_arm(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v && v[0] && !v[1]) {
        const int a = v[0] - '0';
        if (a >= 1 && a <= 3) return a;
    }
    return -1;
}

} // namespace dsv41_detail

// Per-call readers.
inline bool dsv41_lossless_mla_w22b() noexcept { return dsv41_detail::not_exact_zero("B70_DSV41_LOSSLESS_MLA_W22B"); }
inline bool dsv41_lossless_mla_w22e() noexcept { return dsv41_detail::not_exact_zero("B70_DSV41_LOSSLESS_MLA_W22E"); }
inline bool dsv41_lossless_mla_w22i() noexcept { return dsv41_detail::not_exact_zero("B70_DSV41_LOSSLESS_MLA_W22I"); }
inline int  dsv41_mla_qtile_arm()     noexcept { return dsv41_detail::parse_mla_qtile_arm("B70_DSV41_MLA_QTILE_ARM"); }

inline bool dsv41_moe_dpas_ksplit()     noexcept { return env_flag("B70_DSV41_MOE_DPAS_KSPLIT", false); }
inline bool dsv41_moe_dpas_dec_ksplit() noexcept { return env_flag("B70_DSV41_MOE_DEC_KSPLIT", false); }
inline bool dsv41_moe_dpas_w22m()       noexcept { return env_flag("B70_DSV41_MOE_DPAS_W22M", true); }
inline bool dsv41_moe_dpas_wgn16()      noexcept { return env_flag("B70_DSV41_MOE_DPAS_WGN16", true); }
inline bool dsv41_moe_dpas_m16_all()    noexcept { return env_flag("B70_DSV41_MOE_M16_ALL", true); }
inline bool dsv41_iq1_packed_lut()      noexcept { return env_flag("B70_DSV41_IQ1_PACKED_LUT", true); }
inline bool dsv41_moe_dpas_m16()        noexcept { return env_flag("B70_DSV41_MOE_DPAS_M16", true); }
inline bool dsv41_w20w_moe_pf()         noexcept { return env_flag("B70_DSV41_W20W_MOE_PF", true); }
inline bool dsv41_w21a_gu_nt2()         noexcept { return env_flag("B70_DSV41_W21A_GU_NT2", false); }

inline bool dsv41_mxfp4_fast_dec() noexcept { return dsv41_detail::not_exact_zero("B70_DSV41_MXFP4_FAST_DEC"); }
inline bool dsv41_mxfp4_striped()  noexcept { return dsv41_detail::not_exact_zero("B70_DSV41_MXFP4_STRIPED"); }

// Latched readers (exact original process-lifetime latches).
inline bool dsv41_lossless_q5k_w22l() noexcept {
    static const bool on = dsv41_detail::not_exact_zero("B70_DSV41_LOSSLESS_Q5K_W22L");
    return on;
}
inline bool dsv41_lossless_kquant_wg16() noexcept {
    static const bool on = dsv41_detail::not_exact_zero("B70_DSV41_LOSSLESS_KQUANT_WG16");
    return on;
}
inline bool dsv41_lossless_q6k_dec_w22j() noexcept {
    static const bool on = dsv41_detail::not_exact_zero("B70_DSV41_LOSSLESS_Q6K_DEC_W22J");
    return on;
}
inline bool dsv41_lossless_q6k_mt16() noexcept {
    static const bool on = dsv41_detail::not_exact_zero("B70_DSV41_LOSSLESS_Q6K_MT16");
    return on;
}
inline bool dsv41_lossless_q8_w22k() noexcept {
    static const bool on = dsv41_detail::not_exact_zero("B70_DSV41_LOSSLESS_Q8_W22K");
    return on;
}
inline bool dsv41_dspark_fast_mxfp4() noexcept {
    static const bool on = dsv41_detail::not_exact_zero("B70_DSV41_DSPARK_FAST_MXFP4");
    return on;
}
inline bool dsv41_xmx_prefill() noexcept {
    static const bool on = env_flag("B70_XMX_PREFILL", true);
    return on;
}

inline Dsv41Plan dsv41_plan() noexcept {
    Dsv41Plan p;
    p.lossless_mla_w22b = dsv41_lossless_mla_w22b();
    p.lossless_mla_w22e = dsv41_lossless_mla_w22e();
    p.lossless_mla_w22i = dsv41_lossless_mla_w22i();
    p.mla_qtile_arm = dsv41_mla_qtile_arm();

    p.moe_dpas_ksplit = dsv41_moe_dpas_ksplit();
    p.moe_dpas_dec_ksplit = dsv41_moe_dpas_dec_ksplit();
    p.moe_dpas_w22m = dsv41_moe_dpas_w22m();
    p.moe_dpas_wgn16 = dsv41_moe_dpas_wgn16();
    p.moe_dpas_m16_all = dsv41_moe_dpas_m16_all();
    p.iq1_packed_lut = dsv41_iq1_packed_lut();
    p.moe_dpas_m16 = dsv41_moe_dpas_m16();
    p.w20w_moe_pf = dsv41_w20w_moe_pf();
    p.w21a_gu_nt2 = dsv41_w21a_gu_nt2();

    p.lossless_q5k_w22l = dsv41_lossless_q5k_w22l();
    p.lossless_kquant_wg16 = dsv41_lossless_kquant_wg16();
    p.lossless_q6k_dec_w22j = dsv41_lossless_q6k_dec_w22j();
    p.lossless_q6k_mt16 = dsv41_lossless_q6k_mt16();
    p.lossless_q8_w22k = dsv41_lossless_q8_w22k();

    p.dspark_fast_mxfp4 = dsv41_dspark_fast_mxfp4();
    p.mxfp4_fast_dec = dsv41_mxfp4_fast_dec();
    p.mxfp4_striped = dsv41_mxfp4_striped();

    p.xmx_prefill = dsv41_xmx_prefill();
#if defined(B70_DSV41_PLAN_HAS_DISPATCH_M)
    p.verify = ::b70::verify_mode_on();
#endif
    return p;
}

} // namespace b70::kernel_plan
