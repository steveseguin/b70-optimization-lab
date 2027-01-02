/*
 * k2_never_oom.h — K2 Never-OOM Split-Axis Pressure Governor & Win11 Commit Oracle
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Pure ISO C99 reference oracle with zero heap allocation and zero libm usage.
 * All arithmetic uses overflow-checked uint64_t integer math.
 */

#ifndef K2_NEVER_OOM_H
#define K2_NEVER_OOM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define K2G_ABI_VERSION 1u

/* Default polling cadence and asymmetric recovery dwell (4 * 250 ms = 1.0 s/step, 3.0 s RED->GREEN). */
#define K2G_DEFAULT_POLL_MS              250u
#define K2G_MAX_POLL_MS                  60000u
#define K2G_DEFAULT_RECOVERY_CLEAN_POLLS 4u
#define K2G_DEFAULT_MIN_GUARANTEED_CTX   4096u

/* VRAM card-class boundary and calibrated headroom thresholds (MiB). */
#define K2G_SMALL_VRAM_CAP_MIB    16384ULL /* <= 16 GiB: B580, B50, A770 */
#define K2G_VRAM_SMALL_YELLOW_MIB 640ULL
#define K2G_VRAM_SMALL_ORANGE_MIB 384ULL
#define K2G_VRAM_SMALL_RED_MIB    192ULL
#define K2G_VRAM_LARGE_YELLOW_MIB 1536ULL
#define K2G_VRAM_LARGE_ORANGE_MIB 1024ULL
#define K2G_VRAM_LARGE_RED_MIB    512ULL

/* Host RAM class boundary and calibrated headroom thresholds (MiB). */
#define K2G_BIG_RAM_THRESHOLD_MIB 65536ULL /* >= 64 GiB */
#define K2G_RAM_STD_YELLOW_MIB    4096ULL  /* 4.0 GiB */
#define K2G_RAM_STD_ORANGE_MIB    2560ULL  /* 2.5 GiB */
#define K2G_RAM_STD_RED_MIB       1536ULL  /* 1.5 GiB */
#define K2G_RAM_BIG_YELLOW_MIB    5120ULL  /* 5.0 GiB */
#define K2G_RAM_BIG_ORANGE_MIB    3584ULL  /* 3.5 GiB */
#define K2G_RAM_BIG_RED_MIB       2048ULL  /* 2.0 GiB */

/* Win11 system commit headroom thresholds (MiB and integer permille = ratio * 1000). */
#define K2G_COMMIT_YELLOW_FREE_MIB 4608ULL /* 4.5 GiB */
#define K2G_COMMIT_ORANGE_FREE_MIB 3072ULL /* 3.0 GiB */
#define K2G_COMMIT_RED_FREE_MIB    1536ULL /* 1.5 GiB */
#define K2G_COMMIT_YELLOW_PERMILLE 820u    /* ratio >= 0.82 */
#define K2G_COMMIT_ORANGE_PERMILLE 900u    /* ratio >= 0.90 */
#define K2G_COMMIT_RED_PERMILLE    950u    /* ratio >= 0.95 */

/* Calibrated Win11 WDDM commit predictor constants (Dell T2 Round-6). */
#define K2G_WDDM_SCALE_NUM                 1011ULL
#define K2G_WDDM_SCALE_DEN                 1000ULL
#define K2G_WDDM_DEFAULT_INTERCEPT_MIB     1000ULL
#define K2G_WDDM_LEGACY_V1_INTERCEPT_MIB   825ULL
#define K2G_WIN11_PF_SINGLE_STEP_MAX_MIB   1106ULL
#define K2G_WIN11_PF_DOUBLE_STEP_MIN_MIB   2060ULL
#define K2G_WIN11_PF_DOUBLE_STEP_MIB       2086ULL
#define K2G_WIN11_RAM_WARN_PERMILLE        900u    /* 0.90 * ram_total_mib */
#define K2G_WIN11_VMM_RESERVE_WARN_MIB     2048ULL
#define K2G_HOST_PIN_RESERVE_FLOOR_MIB     12288ULL /* 12 GiB */
#define K2G_HOST_PIN_RESERVE_PERMILLE      220u     /* 22% of total RAM */
#define K2G_HOST_PIN_CAP_16G_MIB           4096ULL  /* <= 4 GiB on <= 16 GiB RAM */
#define K2G_MIB_PER_GIB                    1024ULL

typedef enum k2g_status {
    K2G_OK = 0,
    K2G_ERR_NULL_ARG = 1,
    K2G_ERR_INVALID_CONFIG = 2,
    K2G_ERR_INVALID_SAMPLE = 3,
    K2G_ERR_OVERFLOW = 4,
    K2G_ADMIT_REJECT_TOO_LARGE = 5
} k2g_status_t;

typedef enum k2g_pressure {
    K2G_PRESSURE_GREEN = 0,
    K2G_PRESSURE_YELLOW = 1,
    K2G_PRESSURE_ORANGE = 2,
    K2G_PRESSURE_RED = 3
} k2g_pressure_t;

typedef enum k2g_axis_id {
    K2G_AXIS_VRAM = 0,
    K2G_AXIS_RAM = 1,
    K2G_AXIS_COMMIT = 2,
    K2G_AXIS_COUNT = 3
} k2g_axis_id_t;

#define K2G_AXIS_BIT_VRAM   (1u << 0)
#define K2G_AXIS_BIT_RAM    (1u << 1)
#define K2G_AXIS_BIT_COMMIT (1u << 2)

typedef enum k2g_axis_status {
    K2G_AXIS_VOTED = 0,
    K2G_TELEMETRY_ABSENT = 1
} k2g_axis_status_t;

typedef enum k2g_reason {
    K2G_REASON_NONE = 0,
    K2G_REASON_IGPU_OR_WSL2 = 1,
    K2G_REASON_VRAM_MISSING = 2,
    K2G_REASON_RAM_MISSING = 3,
    K2G_REASON_NON_WINDOWS = 4,
    K2G_REASON_COMMIT_MISSING = 5,
    K2G_REASON_PDH_MISSING_PERFINFO_USED = 6,
    K2G_REASON_ALL_AXES_ABSTAINED = 7
} k2g_reason_t;

typedef enum k2g_admission_decision {
    K2G_ADMIT_NORMAL = 0,
    K2G_ADMIT_NO_PREFETCH = 1,
    K2G_ADMIT_QUEUE_CONCURRENCY = 2,
    K2G_ADMIT_SINGLE_CLAMPED_CTX = 3,
    K2G_ADMIT_SINGLE_AFTER_SHED = 4
} k2g_admission_decision_t;

/* Split-axis action bitmask emitted by k2g_governor_step(). */
#define K2G_ACT_NONE                        0u
#define K2G_ACT_PAUSE_PLE_WARM              (1u << 0)
#define K2G_ACT_STOP_PREFIX_PREFETCH        (1u << 1)
#define K2G_ACT_VRAM_EVICT_COLD_PREFIX_L1   (1u << 2)
#define K2G_ACT_VRAM_SHRINK_MOE_LRU_25      (1u << 3)
#define K2G_ACT_VRAM_SHED_ALL_PREFIX        (1u << 4)
#define K2G_ACT_VRAM_UNLOAD_IDLE_MMPROJ     (1u << 5)
#define K2G_ACT_VRAM_CAP_BATCH              (1u << 6)
#define K2G_ACT_HOST_PAUSE_PIN_GROWTH       (1u << 7)
#define K2G_ACT_HOST_DROP_PREFIX_CACHE      (1u << 8)
#define K2G_ACT_HOST_PREFER_UNBUFFERED_NVME (1u << 9)
#define K2G_ACT_HOST_SHED_ALL_RECLAIMABLE   (1u << 10)
#define K2G_ACT_COMMIT_TRIM_VMM_VA          (1u << 11)
#define K2G_ACT_COMMIT_WARN_PAGEFILE_GROWTH (1u << 12)
#define K2G_ACT_THROTTLE_NEW_CONCURRENCY    (1u << 13)

/* Grouped masks for caller convenience and split-axis verification. */
#define K2G_ACT_MASK_VRAM_AXIS \
    (K2G_ACT_VRAM_EVICT_COLD_PREFIX_L1 | K2G_ACT_VRAM_SHRINK_MOE_LRU_25 | \
     K2G_ACT_VRAM_SHED_ALL_PREFIX | K2G_ACT_VRAM_UNLOAD_IDLE_MMPROJ | \
     K2G_ACT_VRAM_CAP_BATCH)

#define K2G_ACT_MASK_HOST_AXIS \
    (K2G_ACT_HOST_PAUSE_PIN_GROWTH | K2G_ACT_HOST_DROP_PREFIX_CACHE | \
     K2G_ACT_HOST_PREFER_UNBUFFERED_NVME | K2G_ACT_HOST_SHED_ALL_RECLAIMABLE)

#define K2G_ACT_MASK_COMMIT_AXIS \
    (K2G_ACT_COMMIT_TRIM_VMM_VA | K2G_ACT_COMMIT_WARN_PAGEFILE_GROWTH)

/* Win11 commit advisory warning bitmask. */
#define K2G_WARN_NONE                             0u
#define K2G_WARN_PAGEFILE_AUTOGROW                (1u << 0)
#define K2G_WARN_COMMIT_LIMIT_EXCEEDED_WITH_STEP  (1u << 1)
#define K2G_WARN_HOST_PIN_CAPPED_4G               (1u << 2)
#define K2G_WARN_HOST_PIN_CLAMPED                 (1u << 3)
#define K2G_WARN_RING0_COMMIT_PENALTY             (1u << 4)

typedef struct k2g_free_thresholds {
    uint64_t yellow_mib;
    uint64_t orange_mib;
    uint64_t red_mib;
} k2g_free_thresholds_t;

typedef struct k2g_commit_thresholds {
    k2g_free_thresholds_t free_mib;
    uint32_t ratio_yellow_permille;
    uint32_t ratio_orange_permille;
    uint32_t ratio_red_permille;
} k2g_commit_thresholds_t;

typedef struct k2g_config {
    uint32_t                poll_ms;
    uint32_t                recovery_clean_polls;
    uint32_t                min_guaranteed_ctx;
    uint64_t                vram_total_mib;
    uint64_t                ram_total_mib;
    k2g_free_thresholds_t   vram_thr;
    k2g_free_thresholds_t   ram_thr;
    k2g_commit_thresholds_t commit_thr;
    bool                    is_windows;
    bool                    enabled;
    bool                    shadow_only;
} k2g_config_t;

typedef struct k2g_sample {
    bool     has_vram_total;
    uint64_t vram_total_mib;
    bool     has_vram_free;
    uint64_t vram_free_mib;

    bool     has_dxgi_budget;
    uint64_t dxgi_budget_mib;
    bool     has_dxgi_usage;
    uint64_t dxgi_usage_mib;

    /* Internal cumulative VRAM ledger (compute-runtime#1047 deferBacking guard). */
    bool     has_ledger_budget;
    uint64_t ledger_budget_mib;
    bool     has_ledger_committed;
    uint64_t ledger_committed_mib;

    bool     has_ram_total;
    uint64_t ram_total_mib;
    bool     has_ram_avail;
    uint64_t ram_avail_mib;

    bool     has_commit_limit;
    uint64_t commit_limit_mib;
    bool     has_commit_total;
    uint64_t commit_total_mib;
    bool     has_pdh_gpu_commit;
    uint64_t pdh_gpu_commit_mib;

    bool     is_windows;
    bool     is_igpu_or_wsl2;
} k2g_sample_t;

typedef struct k2g_axis_vote {
    k2g_axis_status_t status;
    k2g_pressure_t    level;
    k2g_reason_t      reason;
    uint64_t          free_mib;
    uint64_t          deficit_mib; /* Non-zero when usage exceeds budget/limit. */
} k2g_axis_vote_t;

typedef struct k2g_axis_state {
    k2g_pressure_t  current;
    uint32_t        clean_streak;
    k2g_axis_vote_t last_vote;
} k2g_axis_state_t;

typedef struct k2g_governor {
    k2g_config_t     cfg;
    k2g_axis_state_t axes[K2G_AXIS_COUNT];
    k2g_pressure_t   current_state;
    uint32_t         clean_streak;
    uint32_t         active_axes;
    uint32_t         last_voting_axes;
    uint64_t         total_polls;
    uint64_t         abstained_polls;
    uint64_t         escalations;
    uint64_t         recoveries;
    uint64_t         deadlocks_prevented_total;
    bool             initialized;
} k2g_governor_t;

typedef struct k2g_step_result {
    k2g_pressure_t    state;
    k2g_pressure_t    raw_state;
    k2g_axis_status_t telemetry_status; /* K2G_TELEMETRY_ABSENT when voting_axes == 0. */
    uint32_t          voting_axes;
    uint32_t          active_axes;      /* Bitmask of K2G_AXIS_BIT_* at current state. */
    uint32_t          actions;          /* Bitmask of K2G_ACT_*. */
    uint32_t          clean_streak;     /* Consecutive clean polls on bottleneck axis(es). */
    uint32_t          poll_ms;
    uint64_t          escalations;
    uint64_t          recoveries;
    k2g_axis_vote_t   vram_vote;
    k2g_axis_vote_t   ram_vote;
    k2g_axis_vote_t   commit_vote;
} k2g_step_result_t;

typedef struct k2g_admit_request {
    uint32_t running_requests;
    uint32_t requested_ctx;
    uint64_t req_vram_mib;
    uint64_t req_host_mib;
    uint64_t base_vram_used_mib;          /* Non-reclaimable resident VRAM. */
    uint64_t reclaimable_prefix_vram_mib; /* Shed FIRST. */
    uint64_t reclaimable_pools_vram_mib;  /* Shed SECOND (MoE LRU tail, idle mmproj, etc.). */
    uint64_t base_host_used_mib;          /* Non-reclaimable resident Host RAM. */
    uint64_t reclaimable_prefix_host_mib; /* Shed FIRST on host axis. */
    uint64_t reclaimable_pools_host_mib;  /* Shed SECOND on host axis. */
    uint64_t vram_ceiling_mib;            /* Physical VRAM or explicit cap (required > 0). */
    uint64_t host_ceiling_mib;            /* Physical RAM ceiling (0 = skip host ceiling check). */
    bool     request_needs_vision;
} k2g_admit_request_t;

typedef struct k2g_admit_plan {
    k2g_admission_decision_t decision;
    k2g_pressure_t           state_at_check;
    uint32_t                 admitted_ctx;
    bool                     ctx_clamped;
    bool                     shed_prefix_first;
    uint64_t                 shed_prefix_vram_mib;
    uint64_t                 shed_pools_vram_mib;
    uint64_t                 shed_prefix_host_mib;
    uint64_t                 shed_pools_host_mib;
    bool                     unload_idle_mmproj;
    bool                     pause_ple_and_prefetch;
    bool                     deadlock_prevented;
    uint64_t                 projected_free_vram_mib;
    uint64_t                 projected_free_host_mib;
} k2g_admit_plan_t;

typedef struct k2g_wddm_commit_input {
    uint64_t vram_mib;
    uint64_t vmm_reserved_va_mib;
    uint64_t hpc_budget_mib;
    uint64_t intercept_mib;      /* Pass K2G_WDDM_DEFAULT_INTERCEPT_MIB (1000) normally. */
    uint64_t ram_total_mib;      /* 0 disables RAM-relative PF auto-grow warnings. */
    uint64_t commit_limit_mib;   /* 0 disables commit-limit check. */
    uint64_t vram_offloaded_mib;
    uint64_t missing_expert_mib;
    uint32_t ring_mode;          /* 0 = legacy ring=0 (+329 MiB commit penalty @ >=32K), 1 = ring=1. */
    uint32_t effective_ctx;
} k2g_wddm_commit_input_t;

typedef struct k2g_wddm_commit_report {
    uint64_t predicted_commit_mib;
    uint64_t predicted_plus_pf_step_mib; /* Saturated to UINT64_MAX if pf_step_overflow is true. */
    bool     pf_step_overflow;
    uint64_t host_pin_reserve_mib;
    uint64_t host_pin_max_budget_mib;
    uint64_t host_pin_clamped_budget_mib;
    uint32_t warnings;                   /* Bitmask of K2G_WARN_*. */
} k2g_wddm_commit_report_t;

/* Threshold & configuration builders / validators (fail-closed). */
k2g_status_t k2g_thresholds_for_vram(uint64_t vram_total_mib, k2g_free_thresholds_t *out);
k2g_status_t k2g_thresholds_for_ram(uint64_t ram_total_mib, k2g_free_thresholds_t *out);
k2g_status_t k2g_commit_thresholds_default(k2g_commit_thresholds_t *out);
k2g_status_t k2g_config_default_for_card(uint64_t vram_total_mib,
                                         uint64_t ram_total_mib,
                                         bool is_windows,
                                         k2g_config_t *out);
k2g_status_t k2g_validate_config(const k2g_config_t *cfg);

/* Pure single-axis classifiers (stateless, zero GPU/OS calls). */
k2g_status_t k2g_classify_vram(const k2g_free_thresholds_t *thr,
                               const k2g_sample_t *sample,
                               k2g_axis_vote_t *out);
k2g_status_t k2g_classify_ram(const k2g_free_thresholds_t *thr,
                              const k2g_sample_t *sample,
                              k2g_axis_vote_t *out);
k2g_status_t k2g_classify_commit(const k2g_commit_thresholds_t *thr,
                                 const k2g_sample_t *sample,
                                 k2g_axis_vote_t *out);

/* Stateful governor API (caller owns struct; zero heap). */
k2g_status_t k2g_governor_init(k2g_governor_t *gov, const k2g_config_t *cfg);
k2g_status_t k2g_governor_step(k2g_governor_t *gov,
                               const k2g_sample_t *sample,
                               k2g_step_result_t *out);

/* Deadlock-free admission planner. Leaves *out untouched on error or K2G_ADMIT_REJECT_TOO_LARGE. */
k2g_status_t k2g_governor_plan_admission(k2g_governor_t *gov,
                                         const k2g_admit_request_t *req,
                                         k2g_admit_plan_t *out);

/* Win11 WDDM commit predictor & HostPinBudget guard (overflow-safe integer math). */
k2g_status_t k2g_predict_wddm_commit_mib(uint64_t vram_mib,
                                         uint64_t vmm_reserved_va_mib,
                                         uint64_t hpc_budget_mib,
                                         uint64_t intercept_mib,
                                         uint64_t *out_mib);

k2g_status_t k2g_compute_host_pin_budget_mib(uint64_t ram_total_mib,
                                             uint64_t missing_expert_mib,
                                             uint64_t *out_reserve_mib,
                                             uint64_t *out_max_budget_mib,
                                             uint64_t *out_clamped_mib,
                                             bool *out_capped_4g);

k2g_status_t k2g_evaluate_win11_commit(const k2g_wddm_commit_input_t *in,
                                       k2g_wddm_commit_report_t *out);

/* Human-readable constant string helpers. */
const char *k2g_status_str(k2g_status_t status);
const char *k2g_pressure_str(k2g_pressure_t level);
const char *k2g_decision_str(k2g_admission_decision_t decision);

#ifdef __cplusplus
}
#endif

#endif /* K2_NEVER_OOM_H */
