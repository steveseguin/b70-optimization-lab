// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/dsv41_plan_types.hpp — plain option values that callers hand to DeepSeek-V4.1 kernel launchers.
// Env-free and SYCL-free, so kernel headers under kernels/ may include it. Defaults match an unset environment;
// runtime/dsv41_plan_config.hpp fills this struct from the B70_DSV41_* / B70_XMX_PREFILL variables.

namespace b70 {

struct Dsv41Plan {
    // attention/xe2_dsv41_lossless_mla_fast.hpp (per-call, exact "0" disables)
    bool lossless_mla_w22b = true;
    bool lossless_mla_w22e = true;
    bool lossless_mla_w22i = true;

    // attention/xe2_dsv41_mla_qtile.hpp (per-call, single-digit 1..3 override; -1 = keep requested)
    int mla_qtile_arm = -1;

    // moe/xe2_dsv41_iquant_moe_dpas.hpp (per-call env_flag)
    bool moe_dpas_ksplit = false;
    bool moe_dpas_dec_ksplit = false;
    bool moe_dpas_w22m = true;
    bool moe_dpas_wgn16 = true;
    bool moe_dpas_m16_all = true;
    bool iq1_packed_lut = true;
    bool moe_dpas_m16 = true;
    bool w20w_moe_pf = true;
    bool w21a_gu_nt2 = false;

    // moe/xe2_dsv41_lossless_{q5k,q6k,q8_0}.hpp (latched, exact "0" disables)
    bool lossless_q5k_w22l = true;
    bool lossless_kquant_wg16 = true;
    bool lossless_q6k_dec_w22j = true;
    bool lossless_q6k_mt16 = true;
    bool lossless_q8_w22k = true;

    // quant/xe2_dsv41_mxfp4.hpp (latched, exact "0" disables)
    bool dspark_fast_mxfp4 = true;

    // moe/xe2_dsv41_mxfp4_moe.hpp (per-call, exact "0" disables; "00" stays true)
    bool mxfp4_fast_dec = true;
    bool mxfp4_striped = true;

    // moe/xe2_dsv41_lossless_shexp.hpp & quant/xe2_dsv41_woa_strided.hpp (latched B70_XMX_PREFILL)
    bool xmx_prefill = true;

    // Caller's thread-local VerifyScope state (read fresh per launch).
    bool verify = false;

    // Row count for kernel-family selection, matching dispatch_m().
    constexpr int family_rows(int M) const noexcept { return (verify && M > 1) ? 1 : M; }
};

} // namespace b70
