// SPDX-License-Identifier: MIT-0
#pragma once
// runtime/kernel_plan_types.hpp — plain option values that callers hand to kernel launchers.
// Env-free and SYCL-free, so kernel headers may include it. The defaults are the values an unset environment
// gives; runtime/kernel_plan_config.hpp fills these structs from the B70_* variables.

namespace b70 {

// XMX FlashAttention prefill (kernels/attention/xe2_gqa_fa_xmx_ext.hpp).
struct GqaFaXmxPlan {
    bool fa_xmx = true;   // B70_FA_XMX: the whole family
    bool ext = true;      // B70_FA_XMX_EXT: HD 128 / 256 SWA / 512
    bool q8 = true;       // B70_FA_XMX_Q8: Q8_0 KV
    constexpr bool allows(bool q8_kv) const noexcept { return fa_xmx && ext && (!q8_kv || q8); }
};

// Dense K-quant DPAS (kernels/dpas/xe2_dense_kquant_iq4xs_dpas_m8.hpp).
struct DenseDpasPlan {
    bool prefill_mt = true;     // B70_DENSE_DPAS_PREFILL_MT: multi-panel launches from 16 rows on
    bool bounded_tail = true;   // B70_DENSE_DPAS_BOUNDED_TAIL: one bounded panel for a tail of 17..23 rows
    bool verify = false;        // the caller runs inside a VerifyScope: keep the serial K split
};

// Grouped K-quant MoE down projection (kernels/moe/xe2_kquant_moe_dpas_m8.hpp).
struct KquantDownPlan {
    bool grouped_nt2 = true;   // B70_KQUANT_GROUPED_DOWN_NT2: two N tiles per thread in grouped prefill
    bool k45_nt2 = true;       // B70_KQUANT_K45_DOWN_NT2: the same for Q4_K / Q5_K
};

} // namespace b70
