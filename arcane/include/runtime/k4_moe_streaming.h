/*
 * k4_moe_streaming.h — K4 12-16 GiB B580/B50 MoE Streaming, ik_llama PR 2901
 *                      CPU-Resident MoE Combine, --ctx auto Residency Floor,
 *                      XCPU=0 PCIe-Link Policy & Lazy mmproj Accounting Oracle
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Pure freestanding ISO C99 reference oracle:
 *   - ZERO heap allocation (no malloc/calloc/realloc/free)
 *   - ZERO libm / libc dependencies (only <stddef.h>, <stdint.h>, <limits.h>)
 *   - nm -u is completely empty under -ffreestanding -fno-stack-protector
 *     at -O0, -O2, and -O3
 *   - Overflow-safe uint64_t integer math and fail-closed validation
 *
 * Honesty & provenance notice:
 *   - Byte-accounting ratios and ideal bytes/BW link-time floors are tagged
 *     [MODEL_ASSUMPTION]. They do NOT claim or simulate native B580/B50/B60
 *     silicon throughput (native B580/B50/B60 receipts remain N/A).
 *   - Policy constants reflect BACKLOG_2027.md (K4 + Trap #11),
 *     research/spec_xe2_runtime_and_kernel_wins.md (Upgrade #5a),
 *     research/community_models_watch_feb2027.md (ik_llama PR 2901), and the
 *     Wave U / V3-GPU RX 9060 XT measured link-cap lesson (~1.73/1.60 GB/s).
 */

#ifndef K4_MOE_STREAMING_H
#define K4_MOE_STREAMING_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define K4_ABI_VERSION 1u

/* -------------------------------------------------------------------------
 * Common binary/decimal unit constants
 * ------------------------------------------------------------------------- */
#define K4_BYTES_PER_KIB 1024ULL
#define K4_BYTES_PER_MIB 1048576ULL
#define K4_MIB_PER_GIB   1024ULL
#define K4_BYTES_PER_MB  1000000ULL /* Decimal MB for PCIe GB/s (1000 MB/s = 1 GB/s) */
#define K4_MBPS_PER_GBPS 1000ULL
#define K4_PERMILLE_ONE  1000ULL    /* Fixed-point 1.000x */

/* Provenance tag values (no fabricated hardware claims). */
#define K4_PROVENANCE_MODEL_ASSUMPTION 1u

/* -------------------------------------------------------------------------
 * Spec constants (BACKLOG K4, Xe2 Blueprint §5A, Wave U / V3-GPU)
 * ------------------------------------------------------------------------- */
#define K4_SMALL_VRAM_CAP_MIB                  16384ULL /* <= 16 GiB (B580 12G, B50 16G) */
#define K4_RESERVE_SMALL_VRAM_MIB              640ULL   /* RED floor on <= 16 GiB */
#define K4_RESERVE_LARGE_VRAM_MIB              1536ULL  /* RED floor on > 16 GiB */
#define K4_DEFAULT_CTX_ALIGN                   256ULL
#define K4_DEFAULT_EXPERT_AFTER_DENSE_PERMILLE 650u     /* 0.65 * V_after_dense */

/* Conservative ceil(1.4 * 1024 MiB) = 1434 MiB (~1.4004 GiB) default mmproj size. */
#define K4_DEFAULT_MMPROJ_MIB   1434ULL
#define K4_DEFAULT_MMPROJ_BYTES (K4_DEFAULT_MMPROJ_MIB * K4_BYTES_PER_MIB)

/* XCPU=0 / PCIe-link policy defaults (decimal MB/s: 1000 MB/s = 1.0 GB/s). */
#define K4_XCPU_DEFAULT                         0
#define K4_DEFAULT_PCIE_BW_THRESHOLD_MBPS       10000ULL  /* 10.0 GB/s (§5A.2) */
#define K4_DEFAULT_NARROW_BW_MBPS               2500ULL   /* [MODEL_ASSUMPTION] captures ~1.73 GB/s cap */
#define K4_DEFAULT_XCPU_MIN_EXPERT_BYTES        1572864ULL /* 1.5 MiB (§5A.2) */
#define K4_DEFAULT_XCPU_MAX_GPU_DECODE_BW_MBPS  480000ULL /* 480.0 GB/s (§5A.2) */
#define K4_DEFAULT_MASSIVE_MOE_RATIO_PERMILLE   4000u     /* [MODEL_ASSUMPTION] >= 4.0x usable VRAM */

/* Reference measured Wave U / V3-GPU bandwidth anchors (decimal MB/s, Win11 host). */
#define K4_REF_B70_NEO_H2D_MBPS        56970ULL /* Track V3-GPU: 56.97 GB/s */
#define K4_REF_B70_NEO_D2H_MBPS        39410ULL /* Track V3-GPU: 39.41 GB/s */
#define K4_REF_RX9060XT_CAP_H2D_MBPS   1730ULL  /* Wave U / V3-GPU: 1.72-1.76 GB/s */
#define K4_REF_RX9060XT_CAP_D2H_MBPS   1600ULL  /* Wave U / V3-GPU: 1.58-1.62 GB/s */

/* XBUF, PLE_WARM & HostPinBudget constants (§5A.1-5A.2). */
#define K4_XBUF_MIN_FREE_RAM_MIB       16384ULL /* max(16 GiB, tier + 8 GiB) */
#define K4_XBUF_TIER_HEADROOM_MIB      8192ULL
#define K4_PLE_WARM_HEADROOM_MIB       4096ULL  /* table + 4 GiB */
#define K4_SMALL_RAM_CAP_MIB           16384ULL /* <= 16 GiB system RAM */
#define K4_HOST_PIN_RESERVE_FLOOR_MIB  12288ULL /* 12 GiB */
#define K4_HOST_PIN_RESERVE_PERMILLE   220u     /* 22% of total RAM */
#define K4_HOST_PIN_CAP_16G_MIB        4096ULL  /* <= 4 GiB cap on <= 16 GiB RAM */

/* -------------------------------------------------------------------------
 * Status & enum definitions (int flags used instead of <stdbool.h>)
 * ------------------------------------------------------------------------- */
typedef enum k4_status {
    K4_OK = 0,
    K4_ERR_NULL_ARG = 1,
    K4_ERR_INVALID_ARG = 2,
    K4_ERR_OVERFLOW = 3,
    K4_ERR_UNDERFLOW = 4,
    K4_ERR_NON_FINITE = 5,
    K4_ERR_INSUFFICIENT_VRAM = 6,
    K4_ERR_INSUFFICIENT_RAM = 7,
    K4_ERR_ALREADY_ATTACHED = 8,
    K4_ERR_NOT_ATTACHED = 9,
    K4_ERR_INVALID_STATE = 10
} k4_status_t;

const char *k4_status_str(k4_status_t status);

/* -------------------------------------------------------------------------
 * Subsystem 1: CPU-Resident MoE Combine (ik_llama PR 2901 pattern)
 *              & PCIe Byte-Accounting Calculator [MODEL_ASSUMPTION]
 * ------------------------------------------------------------------------- */
typedef enum k4_accum_mode {
    K4_ACCUM_FP64_SEQ = 0,      /* Strict sequential k=0..K-1 FP64 accumulation */
    K4_ACCUM_FP64_NEUMAIER = 1  /* Neumaier compensated FP64 summation */
} k4_accum_mode_t;

typedef struct k4_combine_opts {
    k4_accum_mode_t accum_mode;
    int             require_nonneg_weights; /* 1 -> reject w_k < 0 */
    int             check_weight_sum;       /* 1 -> enforce |sum(w)-1| <= tol */
    double          weight_sum_tol;         /* Must be finite and >= 0 if enabled */
} k4_combine_opts_t;

typedef struct k4_combine_stats {
    double   router_weight_sum;    /* Sum of routed (+ shared, if any) weights */
    double   max_abs_output;       /* max |out_sum[d]| */
    uint32_t zero_weight_skipped;  /* Routed experts with exact 0.0 weight */
} k4_combine_stats_t;

/*
 * Exact FP64 accumulation oracle for host-resident MoE combine:
 *   out_sum[d] = sum_{k=0}^{active_experts-1} (router_weights[k] * expert_outputs[k*hidden_dim + d])
 *                + (shared_output != NULL ? shared_weight * shared_output[d] : 0)
 *
 * Fail-closed: rejects NULL required args, zero dimensions, index overflow,
 * NaN/Inf inputs, intermediate/final overflow, or violated weight constraints.
 */
k4_status_t k4_moe_combine_f64_oracle(
    const double            *expert_outputs,
    const double            *router_weights,
    uint32_t                 active_experts,
    uint32_t                 hidden_dim,
    const double            *shared_output,   /* NULL if no CPU-resident shared expert */
    double                   shared_weight,
    const k4_combine_opts_t *opts,            /* NULL -> Neumaier, no weight constraint */
    double                  *out_sum,
    k4_combine_stats_t      *out_stats        /* Optional (may be NULL) */
);

/*
 * FP32-input variant: widens each float activation/weight to IEEE 754 double
 * before multiplication and accumulation in FP64 (mirrors host/GPU runtime
 * activations verified against an FP64 oracle).
 */
k4_status_t k4_moe_combine_f32_to_f64_oracle(
    const float             *expert_outputs,
    const float             *router_weights,
    uint32_t                 active_experts,
    uint32_t                 hidden_dim,
    const float             *shared_output,   /* NULL if no CPU-resident shared expert */
    float                    shared_weight,
    const k4_combine_opts_t *opts,            /* NULL -> Neumaier, no weight constraint */
    double                  *out_sum,
    k4_combine_stats_t      *out_stats        /* Optional (may be NULL) */
);

/*
 * Compare a candidate FP64 output vector against the FP64 reference vector.
 * Fails closed on NULL args, zero len, or any NaN/Inf element.
 */
k4_status_t k4_moe_compare_f64(
    const double *ref,
    const double *cand,
    uint32_t      len,
    double       *out_max_abs_err,
    double       *out_max_rel_err
);

typedef struct k4_pcie_accounting_input {
    uint32_t top_k;                   /* Routed experts active per token/layer (>= 1) */
    uint32_t n_shared_cpu_experts;    /* Host-resident shared experts combined on CPU (0..64) */
    uint32_t hidden_dim;              /* Model hidden size H (>= 1) */
    uint32_t act_elem_bytes;          /* Bytes per activation element (e.g. 2=BF16/FP16, 4=FP32) */
    uint32_t expert_id_bytes;         /* Bytes per routed expert index (e.g. 4) */
    uint32_t router_weight_bytes;     /* Bytes per routed scalar weight (e.g. 4) */
    uint32_t naive_input_copies;      /* D2H input vector copies in naive GPU-combine (1..top_k) */
    int      gpu_applies_weights;     /* 1 -> naive H2D includes top_k * router_weight_bytes */
    uint64_t expert_weight_bytes;     /* Raw bytes of 1 expert weight tensor (0 if N/A) */
    uint32_t miss_experts_per_layer;  /* Experts missing VRAM in streaming mode (0..top_k) */
    uint64_t n_tokens;                /* Tokens accounted (>= 1) */
    uint64_t n_layers;                /* MoE layers accounted (>= 1) */
} k4_pcie_accounting_input_t;

typedef struct k4_pcie_accounting_result {
    uint32_t provenance_tag;              /* Always K4_PROVENANCE_MODEL_ASSUMPTION */

    /* Per (token, layer) bytes. */
    uint64_t pr2901_d2h_bytes_per_tl;     /* 1 * H * act_bytes + K * (id + weight) */
    uint64_t pr2901_h2d_bytes_per_tl;     /* 1 * H * act_bytes (combined result only) */
    uint64_t pr2901_total_bytes_per_tl;

    uint64_t gpu_comb_d2h_bytes_per_tl;   /* naive_input_copies * H * act_bytes + K * (id + weight) */
    uint64_t gpu_comb_h2d_bytes_per_tl;   /* (K + S) * H * act_bytes + optional K * weight */
    uint64_t gpu_comb_total_bytes_per_tl;

    uint64_t gpu_stream_h2d_bytes_per_tl; /* miss_experts * expert_weight_bytes */

    /* Total bytes across n_tokens * n_layers. */
    uint64_t pr2901_total_bytes;
    uint64_t gpu_comb_total_bytes;
    uint64_t gpu_stream_total_bytes;

    /* Exact integer reduction ratios * 1000 (floor and nearest-rounded permille).
     * e.g., 8000 = 8.000x, 9000 = 9.000x. */
    uint64_t h2d_reduction_permille;      /* gpu_comb_h2d / pr2901_h2d * 1000 */
    uint64_t total_reduction_permille;    /* gpu_comb_total / pr2901_total * 1000 */
    uint64_t stream_vs_pr2901_permille;   /* gpu_stream_h2d / pr2901_total * 1000 (0 if stream==0) */
} k4_pcie_accounting_result_t;

/*
 * Pure [MODEL_ASSUMPTION] PCIe byte calculator comparing:
 *   1. PR 2901 CPU-resident MoE combine (host sums K+S outputs, ships 1 vector H2D)
 *   2. Naive GPU-side combine of host-computed expert outputs (ships K+S vectors H2D)
 *   3. GPU-only raw expert weight streaming on cache miss (ships miss_experts * weight_bytes)
 */
k4_status_t k4_pcie_calc_moe_bytes(
    const k4_pcie_accounting_input_t *in,
    k4_pcie_accounting_result_t      *out
);

/*
 * [MODEL_ASSUMPTION] Ideal zero-latency roofline lower bound:
 *   floor_ns = ceil(bytes * 1000 / bw_mbps)
 * Because bw_mbps is decimal MB/s (10^6 B/s) and 1 s = 10^9 ns:
 *   bytes / (bw_mbps * 10^6 B/s) * 10^9 ns/s = bytes * 1000 / bw_mbps ns.
 * Never represents measured hardware latency or speedup.
 */
k4_status_t k4_pcie_roofline_ns(
    uint64_t  bytes,
    uint64_t  bw_mbps,
    uint64_t *out_ns
);

/* -------------------------------------------------------------------------
 * Subsystem 2: --ctx auto MoE-Residency Floor Calculator
 * ------------------------------------------------------------------------- */
typedef struct k4_ctx_auto_config {
    uint64_t total_vram_mib;          /* Physical card VRAM (e.g. 12288, 16384, 24576, 32768) */
    uint64_t free_vram_mib;           /* Reported free VRAM (<= total_vram_mib) */
    int      use_win11_dxgi;          /* 1 -> clamp by dxgi_budget_mib - dxgi_current_usage_mib */
    uint64_t dxgi_budget_mib;         /* Win11 DXGI budget (ignored if use_win11_dxgi == 0) */
    uint64_t dxgi_current_usage_mib;  /* Win11 DXGI current usage (must be <= dxgi_budget_mib) */
    uint64_t reserve_override_mib;    /* 0 -> auto (640 <= 16 GiB, 1536 > 16 GiB) */

    uint64_t dense_weights_mib;       /* Non-MoE spine weights */
    uint64_t scratch_mib;             /* Runtime scratch / activation buffers */
    uint64_t lmhead_mib;              /* Output head */
    uint64_t mtp_opt_mib;             /* Optional MTP / drafter VRAM */
    uint64_t kv_min_mib;              /* Minimum protected KV cache floor */
    uint64_t all_experts_mib;         /* Total MoE experts size (0 for pure dense) */

    uint32_t expert_floor_permille;       /* Min desired fraction of all_experts_mib (0..1000) */
    uint32_t expert_after_dense_permille; /* Share of V_after_dense protected (0 -> 650) */
    int      strict_expert_floor;         /* 1 -> fail if floor_frac*all_experts > V_after_dense */

    uint64_t bytes_per_kv_tok;        /* KV bytes per token (> 0) */
    uint64_t ctx_align;               /* Token alignment (0 -> 256) */
    uint64_t min_ctx_tokens;          /* Hard minimum ctx (0 -> none) */
    uint64_t max_ctx_tokens;          /* Optional model/user cap (0 -> uncapped) */

    uint64_t mmproj_mib;              /* Vision/audio projector size (e.g. 1434 MiB ~ 1.4 GiB) */
    int      mmproj_active;           /* 0 = lazy unloaded (saved!), 1 = active VRAM tax */
} k4_ctx_auto_config_t;

typedef struct k4_ctx_auto_plan {
    uint64_t card_reserve_mib;
    uint64_t usable_vram_mib;
    uint64_t fixed_mib;               /* dense + scratch + lmhead + mtp_opt */
    uint64_t after_dense_mib;         /* usable - fixed - kv_min */
    uint64_t reserved_moe_mib;        /* Protected MoE expert residency floor */
    uint64_t kv_budget_mib;           /* Total KV budget (kv_min + extra KV beyond experts) */
    uint64_t unallocated_mib;         /* Leftover after capping ctx or 100% expert fit */
    uint64_t lazy_mmproj_saved_mib;   /* mmproj_mib when detached, else 0 */
    uint64_t ctx_tokens;              /* Aligned auto-selected context tokens */
    uint32_t expert_residency_permille; /* 0..1000 (1000 if all_experts_mib == 0) */
    int      expert_floor_clamped;    /* 1 if soft floor was clamped to after_dense_mib */
    int      all_experts_fit;         /* 1 if reserved_moe_mib == all_experts_mib */
} k4_ctx_auto_plan_t;

/*
 * Computes --ctx auto protecting MoE expert residency inside 12/16/24/32 GiB VRAM.
 *
 * Conservation invariant (exact, verified by test suite):
 *   usable_vram_mib == fixed_mib + reserved_moe_mib + kv_budget_mib + unallocated_mib
 *
 * Note on spec_xe2_runtime_and_kernel_wins.md §5A.1 line 759/761:
 *   after_dense_mib = usable_vram_mib - fixed_mib - kv_min_mib
 *   extra_kv_mib    = after_dense_mib - reserved_moe_mib
 *   kv_budget_mib   = kv_min_mib + extra_kv_mib
 * This avoids double-counting/stranding kv_min_mib when extra_kv_mib >= kv_min_mib.
 */
k4_status_t k4_compute_ctx_auto_plan(
    const k4_ctx_auto_config_t *cfg,
    k4_ctx_auto_plan_t         *out
);

/* Card-class reserve floor (640 MiB <= 16 GiB; 1536 MiB > 16 GiB). */
uint64_t k4_card_reserve_mib(uint64_t total_vram_mib);

/* -------------------------------------------------------------------------
 * Subsystem 3: XCPU=0 PCIe-Link Decision Policy (+ Wave U / V3-GPU, XBUF, PLE)
 * ------------------------------------------------------------------------- */
typedef enum k4_link_class {
    K4_LINK_UNKNOWN = 0,
    K4_LINK_NARROW_CAPPED = 1, /* <= narrow_bw_mbps (e.g. ~1.73/1.60 GB/s Wave U / V3-GPU cap) */
    K4_LINK_SLOW = 2,          /* (narrow_bw_mbps, pcie_bw_threshold_mbps) e.g. Gen3 x4/x8 */
    K4_LINK_FAST = 3           /* >= pcie_bw_threshold_mbps e.g. Gen4/5 x8/x16 */
} k4_link_class_t;

/* Decision reason bitmask. */
#define K4_REASON_NONE                 0u
#define K4_REASON_DEFAULT_GPU_COPY     (1u << 0)
#define K4_REASON_USER_OVERRIDE        (1u << 1)
#define K4_REASON_LINK_UNKNOWN         (1u << 2)
#define K4_REASON_SLOW_LINK_SPEC_GATE  (1u << 3)
#define K4_REASON_MEASURED_LINK_CAP    (1u << 4)
#define K4_REASON_PLATFORM_CAP_OVERRIDE (1u << 5) /* Nominal Gen4/5 x8/x16 but measured narrow */
#define K4_REASON_MASSIVE_HOST_MOE     (1u << 6)
#define K4_REASON_SMALL_EXPERT_SKIP    (1u << 7)
#define K4_REASON_FAST_GPU_SKIP        (1u << 8)
#define K4_REASON_WARN_TRAP11_FAST_LINK (1u << 9) /* Forced XCPU=1 on fast link (Trap #11) */
#define K4_REASON_DENSE_MODEL          (1u << 10)
#define K4_REASON_XBUF_ENABLED         (1u << 11)
#define K4_REASON_PLE_WARM_ENABLED     (1u << 12)

typedef struct k4_link_policy_input {
    int      link_bw_known;        /* 0 -> BW unprobed, 1 -> h2d/d2h measured */
    uint64_t h2d_bw_mbps;          /* Measured H2D BW in decimal MB/s */
    uint64_t d2h_bw_mbps;          /* Measured D2H BW in decimal MB/s */
    uint32_t pcie_gen;             /* Nominal PCIe generation (0 if unknown) */
    uint32_t pcie_lanes;           /* Nominal PCIe width (0 if unknown) */

    uint64_t expert_bytes;         /* Bytes of one routed expert (0 for dense) */
    uint64_t total_moe_bytes;      /* Total MoE expert bytes (0 for dense) */
    uint64_t usable_vram_mib;      /* Usable card VRAM for MoE ratio check */
    uint64_t gpu_decode_bw_mbps;   /* GPU VRAM BW (e.g. 456000 B580, 224000 B50, 608000 B70) */
    int      experts_resident_in_ram; /* 1 -> experts already live in host RAM */

    uint64_t free_ram_mib;         /* Free system RAM (for XBUF / PLE_WARM) */
    uint64_t host_tier_mib;        /* Active RAM MoE tier size (for XBUF check) */
    uint64_t ple_table_bytes;      /* Disk-backed PLE/Engram size (0 if none) */

    /* Optional overrides (0 -> use spec default). */
    uint64_t pcie_bw_threshold_mbps;
    uint64_t narrow_bw_mbps;
    uint64_t min_expert_bytes_for_xcpu;
    uint64_t max_gpu_bw_for_xcpu_mbps;
    uint32_t massive_moe_ratio_permille;

    int      user_xcpu_override;   /* -1 = auto, 0 = force XCPU=0, 1 = force XCPU=1 */
} k4_link_policy_input_t;

typedef struct k4_link_policy_decision {
    k4_link_class_t link_class;
    uint64_t        effective_bw_mbps;          /* min(h2d, d2h) when known */
    int             xcpu_mode;                  /* 0 = GPU-only PCIe copy, 1 = CPU expert/combine */
    int             use_pr2901_cpu_combine;     /* 1 when XCPU=1 and experts live in host RAM */
    int             keep_wc_ring_off_narrow_link; /* 1 when narrow/capped (Wave U / V3-GPU rule) */
    int             xbuf_enabled;               /* 1 when OS page-cache hybrid tier engages */
    int             ple_warm_enabled;           /* 1 when background PLE pre-warm is safe */
    uint32_t        moe_to_vram_permille;       /* total_moe / usable_vram * 1000 (0 if N/A) */
    uint32_t        reason_flags;               /* Bitmask of K4_REASON_* */
} k4_link_policy_decision_t;

k4_status_t k4_xcpu_link_policy_eval(
    const k4_link_policy_input_t *in,
    k4_link_policy_decision_t    *out
);

/*
 * Win11/Linux HostPinBudget oracle (§5A.1):
 *   reserve_mib = max(12288, ceil(0.22 * ram_total_mib))
 *   raw_gib_mib = floor(max(0, ram_total_mib - reserve_mib) / 1024) * 1024
 *   cap <= 4096 MiB on <= 16384 MiB RAM; bounded by missing_expert_mib and
 *   optional wddm_desktop_cap_mib (0 = disabled).
 */
k4_status_t k4_compute_host_pin_budget_mib(
    uint64_t  ram_total_mib,
    uint64_t  missing_expert_mib,
    uint64_t  wddm_desktop_cap_mib,
    uint64_t *out_reserve_mib,
    uint64_t *out_budget_mib
);

/* -------------------------------------------------------------------------
 * Subsystem 4: Lazy mmproj Accounting State Machine (default 1.4 GiB)
 * ------------------------------------------------------------------------- */
typedef enum k4_mmproj_lifecycle {
    K4_MMPROJ_DISABLED = 0, /* Text-only model (mmproj_mib == 0) */
    K4_MMPROJ_DETACHED = 1, /* Lazy unloaded: 0 MiB active VRAM tax */
    K4_MMPROJ_ATTACHED = 2  /* Active in VRAM for image/audio requests */
} k4_mmproj_lifecycle_t;

typedef enum k4_request_modality {
    K4_MODALITY_TEXT_ONLY = 0,
    K4_MODALITY_IMAGE     = 1,
    K4_MODALITY_AUDIO     = 2,
    K4_MODALITY_OMNI      = 3
} k4_request_modality_t;

typedef struct k4_lazy_mmproj {
    uint64_t              mmproj_mib;
    k4_mmproj_lifecycle_t state;
    uint64_t              active_multimodal_inflight;
    uint64_t              attach_count;
    uint64_t              detach_count;
    uint64_t              text_requests_served;
    uint64_t              multimodal_requests_served;
    uint64_t              idle_ticks_since_last_mm;
    uint64_t              idle_detach_after_ticks; /* 0 = manual/pressure detach only */
} k4_lazy_mmproj_t;

k4_status_t k4_lazy_mmproj_init(
    k4_lazy_mmproj_t *m,
    uint64_t          mmproj_mib,               /* 0 = disabled, or e.g. K4_DEFAULT_MMPROJ_MIB */
    uint64_t          idle_detach_after_ticks   /* 0 = manual/pressure only */
);

uint64_t k4_lazy_mmproj_active_vram_mib(const k4_lazy_mmproj_t *m);
uint64_t k4_lazy_mmproj_saved_vram_mib(const k4_lazy_mmproj_t *m);

k4_status_t k4_lazy_mmproj_on_request_begin(
    k4_lazy_mmproj_t      *m,
    k4_request_modality_t  modality,
    uint64_t               available_vram_mib,
    int                   *out_did_attach       /* Optional (may be NULL) */
);

k4_status_t k4_lazy_mmproj_on_request_end(
    k4_lazy_mmproj_t      *m,
    k4_request_modality_t  modality
);

k4_status_t k4_lazy_mmproj_try_detach(k4_lazy_mmproj_t *m);

k4_status_t k4_lazy_mmproj_on_idle_tick(
    k4_lazy_mmproj_t *m,
    uint64_t          delta_ticks,
    int               force_pressure_detach,
    int              *out_did_detach            /* Optional (may be NULL) */
);

/*
 * Helper coupling lazy mmproj state directly into --ctx auto planning.
 * Overrides cfg->mmproj_mib and cfg->mmproj_active from m (without mutating cfg).
 */
k4_status_t k4_compute_ctx_auto_plan_with_mmproj(
    const k4_ctx_auto_config_t *cfg,
    const k4_lazy_mmproj_t     *mmproj,
    k4_ctx_auto_plan_t         *out
);

#ifdef __cplusplus
}
#endif

#endif /* K4_MOE_STREAMING_H */
