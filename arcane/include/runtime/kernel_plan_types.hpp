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

// I-quant MoE launchers (kernels/quant/xe2_iquant_gguf.hpp).
struct IquantMoePlan {
    bool iq3s_moe_fast = true;             // B70_IQ3S_MOE_FAST: IQ3_S gate/up and down readers with SLM grids
    bool iq3s_down_odd8 = true;            // B70_IQ3S_DOWN_ODD8: 8-row down groups for odd M >= 3
    bool iq3s_skip_nonlocal_slm = false;   // B70_IQ3S_SKIP_NONLOCAL_SLM: opt-in
    bool iq3s_gu_stats = false;            // B70_IQ3S_GU_STATS: count the gate/up readers (forces router readbacks)
    bool iq_moe_fast = true;               // B70_IQ_MOE_FAST: the other I-quant types
    bool iq_moe_unroll = true;             // B70_IQ_MOE_UNROLL: unrolled gate/up of those types
};

// Rows of the widest verify block, as in dispatch_m.hpp (kVerifyChunkMax; kernel_plan_config.hpp checks that).
inline constexpr int kPlanVerifyRows = 8;

// GRF mode of an M_CONST instantiation, as verify_wide_grf() in dispatch_m.hpp.
#ifndef B70_VERIFY_WIDE_GRF
#define B70_VERIFY_WIDE_GRF 128
#endif
constexpr int plan_verify_grf(int m_const, int narrow_max) noexcept {
    return (m_const > narrow_max) ? B70_VERIFY_WIDE_GRF : 128;
}

// XeBit4 launchers (kernels/quant/xe2_xebit4.hpp). The switches of the first group are fixed for the process; the
// second group is the caller's state at the launch, so build the plan again for every launch.
struct XeBit4Plan {
    bool w8g_dense = true;           // B70_XEBIT4_W8G and B70_XEBIT4_W8G_DENSE: paired-row decode kernels
    bool w8g_shexp = true;           // B70_XEBIT4_W8G and B70_XEBIT4_W8G_SHEXP
    bool w8g_moe = true;             // B70_XEBIT4_W8G and B70_XEBIT4_W8G_MOE
    bool xmx_prefill = true;         // B70_XMX_PREFILL
    bool xmx_nt2 = true;             // B70_XEBIT4_XMX_NT2
    bool esimd_xmx = true;           // B70_XEBIT4_ESIMD_XMX
    bool esimd_xmx_v2 = true;        // B70_XEBIT4_ESIMD_XMX_V2
    bool coop_xmx = true;            // B70_XEBIT4_COOP_XMX
    bool coop_ks_lossless = false;   // B70_XEBIT4_COOP_KS_LOSSLESS
    bool fuse_hc_up_prefill = true;  // B70_ESIMD_XMX and B70_XEBIT4_FUSE_HC_UP_PREFILL
    int fuse_hc_fwht = -1;           // B70_XEBIT4_FUSE_HC_FWHT: -1 picks by multi_gpu

    bool int8_prefill = false;       // xebit4_int8_prefill_enabled() (xebit4_int8_mode.hpp)
    bool multi_gpu = false;          // xebit4_is_multi_gpu() (xebit4_tp_mode.hpp)
    bool verify = false;             // the caller runs inside a VerifyScope
    int verify_chunk = kPlanVerifyRows;   // verify_chunk_width(): B70_VERIFY_CHUNK

    // Row count for kernel-family selection, as dispatch_m().
    constexpr int family_rows(int M) const noexcept { return (verify && M > 1) ? 1 : M; }
    // Internal row-chunk width, as verify_chunk_cap().
    constexpr int chunk_cap(int chunk, int vmax) const noexcept {
        if (!verify) return chunk;
        int w = verify_chunk;
        if (vmax < w) w = vmax;
        if (w < 1) w = 1;
        return (chunk > w) ? w : chunk;
    }
};

// S = 128 GDN prefill on XMX (kernels/ssm/xe2_gdn_xmx.hpp).
struct GdnXmxPlan {
    bool enabled = true;     // B70_GDN_XMX
    int min_m = 64;          // B70_GDN_XMX_MIN_M
    int prec = 1;            // B70_GDN_XMX_PREC: GDN_XMX_F16X3
    int npair = 0;           // B70_GDN_XMX_NPAIR: 4 | 8 | 16, anything else is automatic
    int seg_tokens = 4096;   // B70_GDN_XMX_SEG
    bool fused = false;      // B70_GDN_XMX_FUSED
};

// Sparse attention (kernels/attention/xe2_qsa_score_fast.hpp, xe2_qsa_sparse_fast.hpp).
struct QsaPlan {
    bool score_fast = true;    // B70_QSA_SCORE_FAST
    bool sparse_fast = true;   // B70_QSA_SPARSE_FAST
};

// Attention, router and GDN dispatchers of kernels/norm_hc/xe2_ops.hpp.
struct OpsDispatchPlan {
    bool fa2_xmx = true;             // B70_FA2_XMX: the 8-head FlashAttention prefill kernels
    bool fa2_esimd = true;           // B70_FA2_ESIMD
    GqaFaXmxPlan fa_xmx{};           // B70_FA_XMX, B70_FA_XMX_EXT, B70_FA_XMX_Q8
    bool splitk = true;              // B70_GQA_SPLITK
    bool fd_gqa8 = true;             // B70_FD_GQA8
    bool flash_decode = true;        // B70_FLASH_DECODE
    bool flash_decode_wide = true;   // B70_FLASH_DECODE_WIDE
    bool esimd_decode = true;        // B70_ESIMD_DECODE: the ESIMD router
    bool esimd_gdn = true;           // B70_ESIMD_GDN
    bool gdn_chunk = true;           // B70_GDN_CHUNK
    bool xmx_sparse_attn = true;     // B70_XMX_SPARSE_ATTN, else B70_XMX_PREFILL
    GdnXmxPlan gdn_xmx{};
    QsaPlan qsa{};
    bool verify = false;             // the caller runs inside a VerifyScope: build the plan again for every launch
    // Row count for kernel-family selection, as dispatch_m().
    constexpr int family_rows(int M) const noexcept { return (verify && M > 1) ? 1 : M; }
};

} // namespace b70
