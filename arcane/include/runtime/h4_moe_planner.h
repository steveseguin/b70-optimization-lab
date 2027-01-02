/* SPDX-License-Identifier: MIT-0 */
/*
 * h4_moe_planner.h — Pure ISO C99 zero-heap reference oracle for Backlog H4:
 * AdaOffload 3-Tier Asymmetric MoE Residency & Activation-Shipping Planner.
 *
 * Distinct symbol namespace: `h4m_` / `H4M_` (no collisions with `kvq_`, `lkv_`,
 * `arc_kv_`, `arc_loom_`, `br_`, `coda_`, `hwr_`, or `ikc_`).
 *
 * Zero-heap & zero-libm contract:
 *   - Zero dynamic allocation (no malloc/calloc/realloc/free in implementation).
 *   - Zero libm calls (IEEE-754 bit inspection via memcpy).
 *   - All working memory comes from caller-provided scratch slabs.
 *   - Fail-closed validation & internal conservation audit complete BEFORE
 *     writing any byte to caller destination buffers (0xA5 sentinel preserved
 *     on every error path).
 *
 * Reference architecture notes:
 *   - AdaOffload (arXiv:2611.10219v1, Nov 2026): 3-tier asymmetric placement,
 *     4-point OLS linear regression latency profiler (1.99% WAPE reported in
 *     paper), and M >= 300..400 prefill switchover threshold.
 *   - Route Flip (2026): ~31% of 4-bit MoE loss arises from router top-k flips.
 *     Router weights MUST stay FP32 or FP16 on Tier 0; quantized routers (and
 *     BF16 routers, which lack native TC on sm_75) are strictly rejected.
 *   - xe-serve Union Law: exact conservation & zero-duplicate residency
 *     (tier0 + tier1 + tier2 == total_experts, every (layer, expert) in
 *     exactly one tier, VRAM budgets strictly respected minus reserve).
 *
 * Synthetic model dimensions in tests/README are tagged [MODEL_ASSUMPTION] and
 * are NOT live gguf_dump outputs or silicon receipts.
 */
#ifndef H4_MOE_PLANNER_H
#define H4_MOE_PLANNER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Policy Bounds
 * ========================================================================= */
#define H4M_API_VERSION             1u
#define H4M_MAX_LAYERS              256u
#define H4M_MAX_EXPERTS_PER_LAYER   4096u
#define H4M_MAX_TOTAL_EXPERTS       1048576u

/* AdaOffload prefill switchover threshold bounds (tokens M in [300, 400]). */
#define H4M_PREFILL_SWITCH_MIN_M    300u
#define H4M_PREFILL_SWITCH_MAX_M    400u
#define H4M_PREFILL_SWITCH_DEF_M    350u

/* 4-point ordinary least-squares profiler sample count. */
#define H4M_OLS_NUM_POINTS          4u

/* Bitmask helper for tier supported-dtype guards (explicit tag matching). */
#define H4M_DTYPE_BIT(dt)           (1u << (uint32_t)(dt))

/* =========================================================================
 * Status Codes (fail-closed)
 * ========================================================================= */
typedef enum h4m_status {
    H4M_OK                        = 0,
    H4M_ERR_NULL_ARG              = 1,
    H4M_ERR_INVALID_MODEL         = 2,
    H4M_ERR_INVALID_BUDGET        = 3,
    H4M_ERR_ROUTER_DTYPE_REJECTED = 4,
    H4M_ERR_INVALID_DTYPE         = 5,
    H4M_ERR_DTYPE_MISMATCH        = 6,
    H4M_ERR_OVERFLOW              = 7,
    H4M_ERR_BUDGET_UNDERFLOW      = 8,
    H4M_ERR_EXCEEDS_ALL_TIERS     = 9,
    H4M_ERR_BUFFER_TOO_SMALL      = 10,
    H4M_ERR_MISALIGNED_SCRATCH    = 11,
    H4M_ERR_EXPERT_OUT_OF_RANGE   = 12,
    H4M_ERR_DUPLICATE_EXPERT      = 13,
    H4M_ERR_MISSING_EXPERT        = 14,
    H4M_ERR_INVALID_EXPERT_SIZE   = 15,
    H4M_ERR_INVALID_FREQ          = 16,
    H4M_ERR_NON_FINITE            = 17,
    H4M_ERR_CONSERVATION_VIOLATED = 18,
    H4M_ERR_INVALID_SAMPLE        = 19,
    H4M_ERR_SINGULAR_X            = 20,
    H4M_ERR_DEGENERATE_FIT        = 21,
    H4M_ERR_NEGATIVE_SLOPE        = 22,
    H4M_ERR_INVALID_FIT           = 23,
    H4M_ERR_NEGATIVE_PREDICTION   = 24,
    H4M_ERR_INVALID_THRESHOLD     = 25,
    H4M_ERR_INVALID_DISPATCH      = 26
} h4m_status_t;

/* Explicit dtype tags — never conflate E4M3FN vs E4M3FNUZ or MXFP4 vs NVFP4. */
typedef enum h4m_dtype {
    H4M_DTYPE_INVALID      = 0,
    H4M_DTYPE_FP32         = 1,
    H4M_DTYPE_FP16         = 2,
    H4M_DTYPE_BF16         = 3,
    H4M_DTYPE_Q8_0         = 4,
    H4M_DTYPE_Q4_K         = 5,
    H4M_DTYPE_Q4_0         = 6,
    H4M_DTYPE_Q6_K         = 7,
    H4M_DTYPE_MXFP4        = 8,
    H4M_DTYPE_NVFP4        = 9,
    H4M_DTYPE_MXFP8        = 10,
    H4M_DTYPE_FP8_E4M3FN   = 11,
    H4M_DTYPE_FP8_E4M3FNUZ = 12,
    H4M_DTYPE_INT8         = 13,
    H4M_DTYPE_INT4         = 14,
    H4M_DTYPE_COUNT        = 15
} h4m_dtype_t;

typedef enum h4m_tier_id {
    H4M_TIER_0_FAST_GPU  = 0, /* Fastest-BW GPU: spine + FP32/FP16 router + hot K_0 experts */
    H4M_TIER_1_BULK_GPU  = 1, /* Bulk-VRAM GPU (e.g. 32 GiB B70 @ 608 GB/s): complement */
    H4M_TIER_2_HOST_NVME = 2  /* Host RAM / O_DIRECT NVMe: cold tail experts */
} h4m_tier_id_t;

typedef enum h4m_dispatch_mode {
    H4M_DISPATCH_LOCAL_ONLY            = 0, /* Zero Tier-1 experts hit in this layer */
    H4M_DISPATCH_ACTIVATION_SHIP       = 1, /* Ship [n_e, H] activations to Tier 1 */
    H4M_DISPATCH_WEIGHT_STREAM         = 2, /* Cost override: fetch weights to Tier 0 */
    H4M_DISPATCH_PREFILL_WEIGHT_STREAM = 3  /* M >= threshold and weight-stream <= act-ship */
} h4m_dispatch_mode_t;

/* =========================================================================
 * Data Structures
 * ========================================================================= */
typedef struct h4m_model_spec {
    uint32_t    num_layers;         /* [1, H4M_MAX_LAYERS] */
    uint32_t    experts_per_layer;  /* [1, H4M_MAX_EXPERTS_PER_LAYER] */
    uint32_t    top_k;              /* [1, experts_per_layer] */
    uint32_t    hidden_dim;         /* H > 0 */
    uint64_t    dense_spine_bytes;  /* Embed + norms + attn/GDN + shared experts on Tier 0 */
    uint64_t    router_bytes;       /* Router weights (> 0), mandatory on Tier 0 */
    uint64_t    hot_kv_bytes;       /* Hot KV cache reserved on Tier 0 */
    uint64_t    tier1_kv_bytes;     /* Optional KV / scratch reserve on Tier 1 */
    h4m_dtype_t router_dtype;       /* STRICTLY FP32 or FP16 only */
    h4m_dtype_t expert_dtype;       /* Any valid non-invalid dtype */
    h4m_dtype_t activation_dtype;   /* FP32, FP16, BF16, or Q8_0 (prefill) */
} h4m_model_spec_t;

typedef struct h4m_budget_spec {
    uint64_t tier0_total_bytes;
    uint64_t tier0_reserve_bytes;
    uint64_t tier1_total_bytes;
    uint64_t tier1_reserve_bytes;
    uint64_t tier2_total_bytes;
    uint64_t tier2_reserve_bytes;
    /* Optional explicit dtype masks (0 = skip mask check). */
    uint32_t tier0_supported_dtypes_mask;
    uint32_t tier1_supported_dtypes_mask;
    uint32_t tier2_supported_dtypes_mask;
} h4m_budget_spec_t;

typedef struct h4m_expert_entry {
    uint32_t layer_id;     /* [0, num_layers) */
    uint32_t expert_id;    /* [0, experts_per_layer) */
    uint64_t weight_bytes; /* > 0 */
    double   freq;         /* finite, >= 0.0 (offline/online EMA routing frequency) */
} h4m_expert_entry_t;

typedef struct h4m_assignment {
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t rank;         /* 0 = hottest overall, total_experts-1 = coldest */
    uint8_t  tier;         /* h4m_tier_id_t (0, 1, or 2) */
    uint8_t  reserved[3];
    uint64_t weight_bytes;
    double   freq;
} h4m_assignment_t;

typedef struct h4m_plan_summary {
    uint32_t total_experts;
    uint32_t tier0_experts;
    uint32_t tier1_experts;
    uint32_t tier2_experts;
    uint64_t tier0_fixed_bytes;
    uint64_t tier0_router_bytes;
    uint64_t tier0_expert_bytes;
    uint64_t tier0_used_bytes;
    uint64_t tier0_usable_bytes;
    uint64_t tier0_free_bytes;
    uint64_t tier1_kv_bytes;
    uint64_t tier1_expert_bytes;
    uint64_t tier1_used_bytes;
    uint64_t tier1_usable_bytes;
    uint64_t tier1_free_bytes;
    uint64_t tier2_expert_bytes;
    uint64_t tier2_usable_bytes;
    uint64_t tier2_free_bytes;
    double   tier0_freq_share;
    double   tier1_freq_share;
    double   tier2_freq_share;
    uint8_t  router_tier;
    uint8_t  router_dtype;
    uint8_t  conservation_verified;
    uint8_t  disjoint_verified;
    uint8_t  reserved[4];
} h4m_plan_summary_t;

typedef struct h4m_ols_sample {
    double bytes;   /* finite, >= 0.0 */
    double time_us; /* finite, >= 0.0 */
} h4m_ols_sample_t;

typedef struct h4m_ols_fit {
    double  intercept_us;       /* Fixed overhead alpha (us) */
    double  slope_us_per_byte;  /* Slope beta >= 0.0 (us / byte) */
    double  eff_bandwidth_gbps; /* SI GB/s = 1 / (beta * 1e3), 0 if beta == 0 */
    double  r_squared;          /* Coefficient of determination [0, 1] */
    double  wape_pct;           /* 100 * sum(|y - yhat|) / sum(|y|) */
    double  max_abs_err_us;     /* max |y - yhat| */
    uint8_t valid;              /* 1 when produced by h4m_ols_fit_4pt */
    uint8_t reserved[7];
} h4m_ols_fit_t;

typedef struct h4m_dispatch_input {
    uint32_t      batch_m;              /* M >= 1 tokens in current step */
    uint32_t      hidden_dim;           /* H > 0 */
    uint32_t      num_layer_experts;    /* E > 0 */
    uint32_t      top_k;                /* [1, E] */
    uint32_t      active_tier1_experts; /* U_1 in [0, E] */
    uint32_t      tier1_routed_tokens;  /* L_1: sum_{e in E_1} n_e (U_1 <= L_1 <= M * top_k) */
    uint32_t      prefill_switch_m;     /* Strictly inside [300, 400] */
    h4m_dtype_t   activation_dtype;     /* FP32, FP16, BF16, or Q8_0 (prefill) */
    uint64_t      expert_weight_bytes;  /* Bytes per single expert (> 0) */
    h4m_ols_fit_t link_act_fit;         /* Round-trip activation transfer model */
    h4m_ols_fit_t link_weight_fit;      /* Weight-fetch transfer model */
    h4m_ols_fit_t tier0_exec_fit;       /* Tier-0 weight-read compute model vs weight bytes */
    h4m_ols_fit_t tier1_exec_fit;       /* Tier-1 weight-read compute model vs weight bytes */
    /* Optional per-token FLOP/activation compute term in L_1 * act_row_bytes.
     * Set use_token_compute_fits = 1 to validate & include T(L, U) compute slope
     * (models compute-bound M >= 300..400 prefill crossover accurately). */
    uint8_t       use_token_compute_fits;
    uint8_t       reserved[7];
    h4m_ols_fit_t tier0_tok_exec_fit;   /* Tier-0 compute vs L_1 * act_row_bytes */
    h4m_ols_fit_t tier1_tok_exec_fit;   /* Tier-1 compute vs L_1 * act_row_bytes */
    double        tier0_local_busy_us;  /* Concurrent Tier-0 shared+hot compute (>= 0) */
    double        tier2_fetch_us;       /* Concurrent Tier-2 fetch on Tier-1/link path (>= 0) */
    double        tier2_cpu_us;         /* Concurrent Tier-2 CPU NUMA compute (>= 0) */
} h4m_dispatch_input_t;

typedef struct h4m_dispatch_plan {
    h4m_dispatch_mode_t mode;
    uint8_t  prefill_zone_entered;     /* 1 iff batch_m >= prefill_switch_m */
    uint8_t  act_bytes_smaller;        /* 1 iff act_bytes_roundtrip < weight_bytes_total */
    uint8_t  valid;
    uint8_t  reserved[5];
    uint64_t act_row_bytes;            /* Bytes for one [1, H] activation vector */
    uint64_t act_bytes_one_way;        /* L_1 * act_row_bytes */
    uint64_t act_bytes_roundtrip;      /* 2 * act_bytes_one_way (send + return) */
    uint64_t weight_bytes_total;       /* U_1 * expert_weight_bytes */
    uint64_t act_crossover_tokens;     /* Max n_e with 2 * n_e * row_bytes < expert_weight_bytes */
    double   act_link_us;
    double   tier1_compute_us;         /* Tier-1 weight-read + optional token compute */
    double   tier1_tok_compute_us;
    double   act_branch_us;            /* act_link + tier1_compute + tier2_fetch */
    double   act_layer_us;             /* max(tier0_local_busy, act_branch, tier2_cpu) */
    double   weight_link_us;
    double   tier0_extra_compute_us;   /* Tier-0 weight-read + optional token compute */
    double   tier0_tok_compute_us;
    double   weight_branch_us;         /* max(tier0_local_busy, weight_link + tier2_fetch) + tier0_extra */
    double   weight_layer_us;          /* max(weight_branch, tier2_cpu) */
    double   selected_layer_us;
    double   savings_vs_alt_us;        /* |alt - selected| */
    double   overlap_hidden_us;        /* min(tier0_local_busy, act_branch) when shipping activations */
} h4m_dispatch_plan_t;

/* =========================================================================
 * Public API
 * ========================================================================= */
const char *h4m_status_str(h4m_status_t st);
int h4m_is_router_dtype_allowed(h4m_dtype_t dt);

/* Exact activation row / tensor byte computation (checked uint64_t math). */
h4m_status_t h4m_activation_row_bytes(
    uint32_t hidden_dim,
    h4m_dtype_t act_dtype,
    uint64_t *out_bytes);

h4m_status_t h4m_activation_tensor_bytes(
    uint32_t n_tokens,
    uint32_t hidden_dim,
    h4m_dtype_t act_dtype,
    uint64_t *out_bytes);

/* Caller-provided scratch sizes (8-byte aligned base required). */
h4m_status_t h4m_plan_scratch_bytes(uint32_t total_experts, size_t *out_bytes);
h4m_status_t h4m_verify_scratch_bytes(uint32_t total_experts, size_t *out_bytes);

/*
 * Plan deterministic 3-tier disjoint expert residency:
 *   - Sorts experts by descending frequency, tie-broken by (layer_id, expert_id)
 *     ascending using iterative bottom-up mergesort (O(N log N), zero recursion,
 *     zero heap).
 *   - Packs strictly monotonic frequency prefixes into Tier 0 (after fixed
 *     dense spine + mandatory FP32/FP16 router + hot KV), then Tier 1 (after
 *     tier1_kv_bytes), then Tier 2.
 *   - Writes out_assignments in canonical (layer_id, expert_id) ascending order.
 *   - Runs full conservation, disjointness, and budget audit before writing any
 *     byte to out_assignments or out_summary.
 */
h4m_status_t h4m_plan_residency(
    const h4m_model_spec_t *model,
    const h4m_budget_spec_t *budget,
    const h4m_expert_entry_t *experts,
    uint32_t num_experts,
    void *scratch,
    size_t scratch_bytes,
    h4m_assignment_t *out_assignments,
    uint32_t out_assignments_cap,
    h4m_plan_summary_t *out_summary);

/* Standalone conservation, disjointness, and budget verifier for any plan. */
h4m_status_t h4m_verify_residency(
    const h4m_model_spec_t *model,
    const h4m_budget_spec_t *budget,
    const h4m_assignment_t *assignments,
    uint32_t num_assignments,
    void *scratch,
    size_t scratch_bytes);

/* 4-point centered ordinary least-squares fitter (fail-closed). */
h4m_status_t h4m_ols_fit_4pt(
    const h4m_ols_sample_t samples[H4M_OLS_NUM_POINTS],
    h4m_ols_fit_t *out_fit);

h4m_status_t h4m_ols_predict_us(
    const h4m_ols_fit_t *fit,
    double bytes,
    double *out_time_us);

/* Activation-shipping vs weight-streaming planner with M >= 300..400 gate. */
h4m_status_t h4m_plan_dispatch(
    const h4m_dispatch_input_t *in,
    h4m_dispatch_plan_t *out_plan);

#ifdef __cplusplus
}
#endif

#endif /* H4_MOE_PLANNER_H */
