/*
 * k3_wddm_oracle.h — K3 Win11 WDDM Regular Cmdlist Batcher, Atomic Native-Binary
 *                    Cache State Machine & Calibrated Commit/Pin Guard Oracle
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Pure freestanding ISO C99 reference oracle:
 *   - ZERO heap allocation (no malloc/calloc/realloc/free)
 *   - ZERO libm usage (no floating-point math anywhere)
 *   - ZERO external runtime/SDK dependencies (only <stdbool.h>, <stddef.h>, <stdint.h>)
 *   - Overflow-safe uint64_t integer math and fail-closed error handling
 *
 * Scope:
 *   1. Static 8-slot regular cmdlist + zeFence ring (ARC_BATCH=64 default,
 *      clamped [1, 256]), DeviceOnly event slot tracking (rejecting host-visible
 *      events and hot-loop host resets), 3-phase adaptive poll + fault latch,
 *      and strict drain_before_imm_append() mixed-mode transition guard.
 *   2. Atomic zeModuleGetNativeBinary cache key descriptor & crash-safe write
 *      state machine (EMPTY -> STAGING -> VERIFIED_FSYNC -> ATOMIC_RENAME -> READY,
 *      quarantine on any error/mismatch/crash) with Castagnoli CRC32C integrity.
 *   3. Calibrated Win11 WDDM commit-charge formula:
 *        ceil(1.011 * (vram_mib + vmm_reserved_va_mib)) + hpc_budget_mib + 1000
 *      plus HostPinBudget (<= 4096 MiB on <= 16 GiB RAM), 2x moe_wave bounce ring
 *      sizing, WDDM < 50 ms GPU spin cap, and Traps #6/#7/#8/#10 hygiene checks.
 *
 * All Level Zero and Windows WDDM interactions are modeled purely as deterministic
 * state transitions and arithmetic invariants. No silicon benchmark numbers are
 * claimed or embedded by this oracle.
 */

#ifndef K3_WDDM_ORACLE_H
#define K3_WDDM_ORACLE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define K3W_ABI_VERSION 1u

/* -------------------------------------------------------------------------
 * Common constants
 * ------------------------------------------------------------------------- */
#define K3W_MIB_PER_GIB  1024ULL
#define K3W_BYTES_PER_KIB 1024ULL
#define K3W_BYTES_PER_MIB 1048576ULL
#define K3W_PAGE_4K_BYTES 4096ULL

/* -------------------------------------------------------------------------
 * Subsystem A: Regular cmdlist batcher & 8-slot zeFence ring constants
 * ------------------------------------------------------------------------- */
#define K3W_RING_SIZE                  8u
#define K3W_MIN_BATCH_LIMIT            1u
#define K3W_DEFAULT_BATCH_LIMIT        64u
#define K3W_MAX_BATCH_LIMIT            256u
#define K3W_MAX_DEVICE_EVENT_SLOTS     64u

#define K3W_DEFAULT_FENCE_TIMEOUT_NS   5000000000ULL /* 5 s hard hang -> fault latch */
#define K3W_WDDM_GPU_SPIN_CAP_NS       50000000ULL   /* strict < 50 ms WDDM TDR guard */
#define K3W_PP_MARK_INTERVAL_NS        1000000000ULL /* 1 Hz ARC_PP_MARKS early flush */

/* 3-phase adaptive poll schedule (mirrors spec_k1_k3_and_lossless_splitk_diffs.md §3.1). */
#define K3W_POLL_SPIN_ITERS            2000u
#define K3W_POLL_PAUSE_STRIDE          32u
#define K3W_POLL_YIELD_ITERS           8u

/* Stress-gate constants (spec §3.2). */
#define K3W_STRESS_MIN_TOTAL_CMDS      1500000ULL
#define K3W_STRESS_MIN_CMDS_PER_SUBMIT 40u

/* -------------------------------------------------------------------------
 * Subsystem B: Atomic zeModuleGetNativeBinary cache constants
 * ------------------------------------------------------------------------- */
#define K3W_CACHE_MAGIC                0x4B33434Du /* "K3CM" */
#define K3W_CACHE_SCHEMA_VERSION       1u
#define K3W_CACHE_DRIVER_VER_MAX       32u
#define K3W_CACHE_NEO_VER_MAX          32u
#define K3W_CACHE_BUILD_FLAGS_MAX      128u
#define K3W_CACHE_AOT_TARGET_MAX       32u
#define K3W_CACHE_SHA256_BYTES         32u
#define K3W_CACHE_MAX_NATIVE_BIN_BYTES (256ULL * K3W_BYTES_PER_MIB)
#define K3W_CRC32C_INIT                0xFFFFFFFFu
#define K3W_CACHE_MANIFEST_CANON_BYTES 309u

/* Cache key mismatch bitmask. */
#define K3W_KEY_DIFF_NONE              0u
#define K3W_KEY_DIFF_SCHEMA            (1u << 0)
#define K3W_KEY_DIFF_VENDOR_ID         (1u << 1)
#define K3W_KEY_DIFF_DEVICE_ID         (1u << 2)
#define K3W_KEY_DIFF_STEPPING          (1u << 3)
#define K3W_KEY_DIFF_DRIVER_VER        (1u << 4)
#define K3W_KEY_DIFF_NEO_VER           (1u << 5)
#define K3W_KEY_DIFF_IGC_HASH          (1u << 6)
#define K3W_KEY_DIFF_KERNEL_SHA256     (1u << 7)
#define K3W_KEY_DIFF_BUILD_FLAGS       (1u << 8)
#define K3W_KEY_DIFF_AOT_TARGET        (1u << 9)

/* -------------------------------------------------------------------------
 * Subsystem C: Calibrated Win11 commit & HostPinBudget constants
 * ------------------------------------------------------------------------- */
#define K3W_WDDM_SCALE_PERMILLE        1011u    /* 1.011 */
#define K3W_WDDM_DEFAULT_INTERCEPT_MIB 1000ULL  /* Dell T2 Round-6 calibrated intercept */
#define K3W_WDDM_LEGACY_INTERCEPT_MIB  825ULL
#define K3W_PF_SINGLE_STEP_MAX_MIB     1106ULL
#define K3W_PF_DOUBLE_STEP_MIN_MIB     2060ULL
#define K3W_PF_DOUBLE_STEP_MIB         2086ULL
#define K3W_WIN11_RAM_WARN_PERMILLE    900u     /* 0.90 * ram_total_mib */
#define K3W_WIN11_VMM_RESERVE_WARN_MIB 2048ULL

#define K3W_SMALL_RAM_CAP_MIB          16384ULL /* <= 16 GiB RAM */
#define K3W_HOST_PIN_RESERVE_FLOOR_MIB 12288ULL /* 12 GiB */
#define K3W_HOST_PIN_RESERVE_PERMILLE  220u     /* 22% of total RAM */
#define K3W_HOST_PIN_CAP_16G_MIB       4096ULL  /* <= 4 GiB cap on <= 16 GiB RAM */
#define K3W_MAX_STAGING_SLAB_MIB       2048ULL  /* <= 2 GiB single staging slab (Trap #3) */

/* WDDM guard warning bitmask. */
#define K3W_WARN_NONE                       0u
#define K3W_WARN_HOST_PIN_CAPPED_4G         (1u << 0)
#define K3W_WARN_HOST_PIN_CLAMPED           (1u << 1)
#define K3W_WARN_PIN_EXCEEDS_BUDGET         (1u << 2)
#define K3W_WARN_PAGEFILE_AUTOGROW          (1u << 3)
#define K3W_WARN_COMMIT_LIMIT_WITH_STEP     (1u << 4)
#define K3W_WARN_DXGI_BUDGET_EXCEEDED       (1u << 5)
#define K3W_WARN_PDH_COMMIT_EXCEEDS_PRED    (1u << 6)
#define K3W_WARN_VMM_RESERVE_HIGH           (1u << 7)
#define K3W_WARN_BOUNCE_RING_EXCEEDS_PIN    (1u << 8)
#define K3W_WARN_STAGING_SLAB_TOO_LARGE     (1u << 9)
#define K3W_WARN_SPIN_CAP_EXCEEDED          (1u << 10)
#define K3W_WARN_WIN11_UNBATCHED_0XD1       (1u << 11)
#define K3W_WARN_VMM_IPC_MIX                (1u << 12)
#define K3W_WARN_SYCL_CACHE_PERSISTENT_RISK (1u << 13)
#define K3W_WARN_NEO_CACHE_DIR_MISSING      (1u << 14)
#define K3W_WARN_ASPM_AC_0X2_WHEA17         (1u << 15)
#define K3W_WARN_INTERCEPT_BELOW_CALIBRATED (1u << 16)
#define K3W_WARN_COMMIT_RATIO_HIGH          (1u << 17)
#define K3W_WARN_PF_STEP_OVERFLOW           (1u << 18)

/* -------------------------------------------------------------------------
 * Status / error codes (fail-closed)
 * ------------------------------------------------------------------------- */
typedef enum k3w_status {
    K3W_OK = 0,
    K3W_ERR_NULL_ARG = 1,
    K3W_ERR_INVALID_CONFIG = 2,
    K3W_ERR_INVALID_STATE = 3,
    K3W_ERR_INVALID_TRANSITION = 4,
    K3W_ERR_OVERFLOW = 5,
    K3W_ERR_RING_FULL = 6,
    K3W_ERR_DRAIN_REQUIRED = 7,
    K3W_ERR_FAULTED = 8,
    K3W_ERR_TIMEOUT = 9,
    K3W_ERR_DEVICE_LOST = 10,
    K3W_ERR_INVALID_SLOT = 11,
    K3W_ERR_HOST_EVENT_IN_DEV_POOL = 12,
    K3W_ERR_HOT_HOST_RESET_FORBIDDEN = 13,
    K3W_ERR_EVENT_BUSY = 14,
    K3W_ERR_INVALID_KEY = 15,
    K3W_ERR_CACHE_BAD_MAGIC = 16,
    K3W_ERR_CACHE_SCHEMA_MISMATCH = 17,
    K3W_ERR_CACHE_KEY_MISMATCH = 18,
    K3W_ERR_CACHE_UNFSYNCED = 19,
    K3W_ERR_CACHE_CORRUPT_MANIFEST = 20,
    K3W_ERR_CACHE_CORRUPT_PAYLOAD = 21,
    K3W_ERR_CACHE_PARTIAL_PAYLOAD = 22,
    K3W_ERR_CACHE_FSYNC_FAILED = 23,
    K3W_ERR_CACHE_RENAME_FAILED = 24,
    K3W_ERR_CACHE_DIR_FSYNC_FAILED = 25,
    K3W_ERR_CACHE_SIZE_INVALID = 26,
    K3W_ERR_CACHE_GENERATION_STALE = 27,
    K3W_ERR_PIN_BUDGET_EXCEEDED = 28,
    K3W_ERR_WDDM_SPIN_CAP_EXCEEDED = 29,
    K3W_ERR_VMM_IPC_MIX_FORBIDDEN = 30,
    K3W_ERR_SYCL_CACHE_POLICY_UNSAFE = 31
} k3w_status_t;

/* -------------------------------------------------------------------------
 * Subsystem A types: Batcher & 8-slot zeFence ring
 * ------------------------------------------------------------------------- */
typedef enum k3w_cmdlist_mode {
    K3W_CMDLIST_IN_ORDER = 0,
    K3W_CMDLIST_UNORDERED = 1
} k3w_cmdlist_mode_t;

typedef enum k3w_submit_path {
    K3W_SUBMIT_EXECUTE_CMDLISTS = 0, /* Core Level Zero 1.0 default */
    K3W_SUBMIT_IMM_APPEND_EXP = 1    /* Optional _Exp sink [VERIFY_HDR] */
} k3w_submit_path_t;

typedef enum k3w_slot_state {
    K3W_SLOT_IDLE = 0,
    K3W_SLOT_RECORDING = 1,
    K3W_SLOT_SUBMITTED = 2
} k3w_slot_state_t;

typedef enum k3w_drain_state {
    K3W_DRAIN_CLEAN = 0,
    K3W_DRAIN_REQUIRED = 1,
    K3W_DRAIN_IN_PROGRESS = 2
} k3w_drain_state_t;

typedef enum k3w_dev_ev_state {
    K3W_DEV_EV_UNALLOCATED = 0,
    K3W_DEV_EV_RESET = 1,
    K3W_DEV_EV_SIGNAL_PENDING = 2,
    K3W_DEV_EV_SIGNALED = 3,
    K3W_DEV_EV_WAIT_PENDING = 4
} k3w_dev_ev_state_t;

typedef enum k3w_cmd_kind {
    K3W_CMD_KERNEL = 0,
    K3W_CMD_BARRIER = 1,
    K3W_CMD_COPY_BCS = 2,
    K3W_CMD_EVENT_RESET_GPU = 3,
    K3W_CMD_EVENT_SIGNAL_DEV = 4,
    K3W_CMD_EVENT_WAIT_DEV = 5
} k3w_cmd_kind_t;

typedef enum k3w_poll_result {
    K3W_POLL_READY = 0,
    K3W_POLL_NOT_READY = 1,
    K3W_POLL_TIMEOUT = 2,
    K3W_POLL_DEVICE_LOST = 3
} k3w_poll_result_t;

/* Optional poll callback for 3-phase fence/event reclamation (NULL => slot->fence_signaled). */
typedef k3w_poll_result_t (*k3w_poll_slot_fn)(void *user_ctx,
                                              uint32_t slot_index,
                                              uint64_t submit_seq,
                                              bool blocking,
                                              uint64_t timeout_ns);

typedef struct k3w_batcher_config {
    uint32_t batch_limit;         /* Requested ARC_BATCH; clamped to [1, 256]; 0 => default 64 */
    bool clamp_batch_limit;       /* true: clamp [1,256]; false: reject outside [1,256] */
    k3w_cmdlist_mode_t mode;      /* Default K3W_CMDLIST_IN_ORDER */
    k3w_submit_path_t submit_path;/* Default K3W_SUBMIT_EXECUTE_CMDLISTS */
    uint32_t dev_event_slot_count;/* 0..K3W_MAX_DEVICE_EVENT_SLOTS */
    uint64_t fence_timeout_ns;    /* 0 => K3W_DEFAULT_FENCE_TIMEOUT_NS */
    uint64_t pp_mark_interval_ns; /* 0 => K3W_PP_MARK_INTERVAL_NS */
    bool pp_marks_enabled;        /* ARC_PP_MARKS early flush >= 1 Hz */
    bool is_windows;              /* Enforce strict WDDM < 50 ms GPU spin cap */
    uint64_t gpu_spin_cap_ns;     /* Must be in (0, 50ms) when is_windows */
} k3w_batcher_config_t;

typedef struct k3w_batch_slot {
    uint32_t slot_index;
    k3w_slot_state_t state;
    uint32_t cmd_count;
    uint64_t submit_seq;          /* Monotonic 1-based sequence ID per submit */
    uint64_t submitted_ns;
    bool fence_signaled;          /* Deterministic completion flag when poll_fn == NULL */
    bool early_flushed;
    uint64_t dev_event_mask;      /* Bitmask of DeviceOnly event slots touched in this batch */
} k3w_batch_slot_t;

typedef struct k3w_dev_event_slot {
    k3w_dev_ev_state_t state;
    bool is_host_visible;         /* Always false in DeviceOnly pool */
    bool counter_based_non_imm;   /* Tracks [VERIFY_HDR] non-immediate CBE semantics */
    uint64_t last_submit_seq;
    uint8_t pending_ring_mask;    /* Bitmask of ring slots 0..7 referencing this event */
    uint64_t gpu_resets;
    uint64_t signals;
    uint64_t waits;
    uint64_t host_reset_rejections;
} k3w_dev_event_slot_t;

typedef struct k3w_batcher_stats {
    uint64_t total_submits;
    uint64_t total_cmds;
    uint64_t early_flushes;
    uint64_t max_in_flight;
    uint64_t poll_spins;
    uint64_t poll_yields;
    uint64_t poll_blocking_waits;
    uint64_t slots_reclaimed;
    uint64_t imm_appends_allowed;
    uint64_t drain_before_imm_violations;
    uint64_t drain_completions;
    uint64_t dev_event_host_rejects;
    uint64_t hot_host_reset_rejects;
    uint64_t fault_count;
} k3w_batcher_stats_t;

typedef struct k3w_batcher {
    k3w_batcher_config_t cfg;
    k3w_batch_slot_t slots[K3W_RING_SIZE];
    k3w_dev_event_slot_t dev_events[K3W_MAX_DEVICE_EVENT_SLOTS];
    k3w_batcher_stats_t stats;
    uint64_t head;                /* Next slot ordinal to record/submit (slot = head % 8) */
    uint64_t tail;                /* Oldest un-reclaimed slot ordinal */
    uint64_t in_flight;           /* Number of SUBMITTED slots (0..K3W_RING_SIZE) */
    uint64_t next_submit_seq;     /* Next 1-based submit sequence */
    uint64_t last_mark_ns;
    bool has_recording_slot;      /* True iff slots[head % 8].state == K3W_SLOT_RECORDING */
    k3w_drain_state_t drain_state;
    bool faulted;                 /* Sticky fault latch -> HTTP 503 until re-init */
    k3w_status_t fault_reason;
    bool initialized;
} k3w_batcher_t;

/* -------------------------------------------------------------------------
 * Subsystem B types: Atomic zeModuleGetNativeBinary cache & manifest
 * ------------------------------------------------------------------------- */
typedef enum k3w_cache_state {
    K3W_CACHE_EMPTY = 0,
    K3W_CACHE_STAGING = 1,
    K3W_CACHE_VERIFIED_FSYNC = 2,
    K3W_CACHE_ATOMIC_RENAME = 3,
    K3W_CACHE_READY = 4,
    K3W_CACHE_QUARANTINED = 5
} k3w_cache_state_t;

typedef struct k3w_cache_key {
    uint32_t schema_version;
    uint32_t device_vendor_id;
    uint32_t device_id;
    uint32_t device_stepping;
    char driver_version[K3W_CACHE_DRIVER_VER_MAX];
    char neo_version[K3W_CACHE_NEO_VER_MAX];
    uint64_t igc_build_hash;
    uint8_t kernel_sha256[K3W_CACHE_SHA256_BYTES];
    char build_flags[K3W_CACHE_BUILD_FLAGS_MAX];
    char aot_target[K3W_CACHE_AOT_TARGET_MAX];
} k3w_cache_key_t;

typedef struct k3w_cache_manifest {
    uint32_t magic;
    uint32_t schema_version;
    k3w_cache_key_t key;
    uint64_t generation;
    uint64_t payload_bytes;
    uint32_t payload_crc32c;
    bool fsync_verified;
    uint32_t manifest_crc32c;     /* CRC32C over canonical LE encoding of fields above */
} k3w_cache_manifest_t;

typedef struct k3w_cache_sm {
    k3w_cache_state_t state;
    bool initialized;
    bool has_committed_ready;
    k3w_cache_manifest_t committed_manifest;
    k3w_cache_manifest_t staging_manifest;
    uint64_t expected_payload_bytes;
    uint64_t staged_bytes;
    uint32_t running_crc32c;
    uint64_t last_generation;
    bool tmp_file_present;
    bool tmp_file_quarantined;
    bool rename_committed;
    uint64_t ready_commits;
    uint64_t quarantined_count;
    uint64_t rejected_loads;
    uint64_t invalid_transitions;
    uint32_t last_mismatch_mask;
    k3w_status_t last_error;
} k3w_cache_sm_t;

/* -------------------------------------------------------------------------
 * Subsystem C types: Win11 commit-charge, HostPinBudget & bounce ring
 * ------------------------------------------------------------------------- */
typedef struct k3w_moe_bounce_plan {
    uint64_t wave_bytes;
    uint64_t ring_bytes_raw;
    uint64_t ring_bytes_aligned_4k;
    uint64_t ring_mib_ceil;
    bool fits_pin_budget;
    bool exceeds_slab_cap_2g;
} k3w_moe_bounce_plan_t;

typedef struct k3w_wddm_guard_input {
    bool is_windows;
    uint64_t vram_mib;
    uint64_t vmm_reserved_va_mib;
    uint64_t hpc_budget_mib;
    uint64_t intercept_mib;            /* 0 => K3W_WDDM_DEFAULT_INTERCEPT_MIB (1000) */
    uint64_t ram_total_mib;            /* 0 => skip HostPinBudget & RAM ratio check */
    uint64_t missing_expert_mib;
    uint64_t wddm_desktop_cap_mib;     /* 0 => no extra cap beyond formula & 4 GiB cap */
    uint64_t requested_pin_mib;        /* Actual pin request to validate against budget */
    uint64_t staging_slab_mib;         /* Single staging alloc size (Trap #3: <= 2048 MiB) */
    uint64_t max_active_experts_per_layer;
    uint64_t max_expert_bytes;
    uint64_t gpu_spin_cap_ns;          /* Must be in (0, 50ms) when is_windows */
    uint32_t batch_limit;              /* Trap #10: warn if <= 1 on Win11 */
    bool is_vmm_expandable;            /* Trap #6 */
    bool used_for_ipc_allreduce;       /* Trap #6 */
    bool is_l0_v2_ur_or_readonly_fs;   /* Trap #7 */
    bool sycl_cache_persistent;        /* Trap #7 */
    bool neo_cache_persistent;         /* Trap #7 */
    bool has_neo_cache_dir;            /* Trap #7 */
    bool aspm_ac_0x2_detected;         /* Trap #8 / WHEA 17 */
    bool dxgi_available;
    uint64_t dxgi_usage_mib;
    uint64_t dxgi_budget_mib;
    bool pdh_available;
    uint64_t pdh_gpu_committed_mib;
    bool perfinfo_available;
    uint64_t perfinfo_commit_total_mib;
    uint64_t perfinfo_commit_limit_mib;
} k3w_wddm_guard_input_t;

typedef struct k3w_wddm_guard_report {
    uint64_t predicted_commit_mib;
    uint64_t predicted_plus_pf_step_mib;
    bool pf_step_overflow;
    uint64_t host_pin_reserve_mib;
    uint64_t host_pin_raw_mib;
    uint64_t host_pin_max_budget_mib;
    uint64_t host_pin_clamped_budget_mib;
    bool host_pin_capped_4g;
    k3w_moe_bounce_plan_t bounce_ring;
    uint32_t warnings;
} k3w_wddm_guard_report_t;

/* -------------------------------------------------------------------------
 * Pure math & CRC32C helpers
 * ------------------------------------------------------------------------- */
k3w_status_t k3w_mul_permille_ceil_u64(uint64_t value,
                                       uint32_t permille,
                                       uint64_t *out_ceil);

uint32_t k3w_crc32c_update(uint32_t crc_state, const void *data, size_t len);
uint32_t k3w_crc32c_finalize(uint32_t crc_state);
uint32_t k3w_crc32c(const void *data, size_t len);

/* 4-way 64-set Fibonacci dispatch hash helper from K3 spec §3.1. */
uint32_t k3w_dispatch_cache_set(uint64_t key);

/* -------------------------------------------------------------------------
 * Subsystem A API: Regular cmdlist batcher & drain_before_imm_append guard
 * ------------------------------------------------------------------------- */
void k3w_batcher_config_default(k3w_batcher_config_t *cfg, bool is_windows);

k3w_status_t k3w_batcher_init(k3w_batcher_t *b, const k3w_batcher_config_t *cfg);
void k3w_batcher_reset_stats(k3w_batcher_t *b);

/* Register a DeviceOnly event slot (rejects host-visible flag fail-closed!). */
k3w_status_t k3w_batcher_register_dev_event(k3w_batcher_t *b,
                                            uint32_t ev_idx,
                                            bool is_host_visible,
                                            bool counter_based_non_imm);

/* Reject hot-loop zeEventHostReset on DeviceOnly pool slots. */
k3w_status_t k3w_batcher_reject_host_reset_dev_event(k3w_batcher_t *b,
                                                     uint32_t ev_idx);

/* Append one command into the active regular cmdlist (auto-flushes at batch_limit
 * and on >= 1 Hz ARC_PP_MARKS boundary when pp_marks_enabled). */
k3w_status_t k3w_batcher_append_cmd(k3w_batcher_t *b,
                                    k3w_cmd_kind_t kind,
                                    uint32_t dev_ev_idx,
                                    uint64_t now_ns,
                                    uint32_t *out_slot_idx);

/* Explicit GPU-side reset helper for DeviceOnly events (records K3W_CMD_EVENT_RESET_GPU). */
k3w_status_t k3w_batcher_append_dev_event_reset(k3w_batcher_t *b,
                                                uint32_t dev_ev_idx,
                                                uint64_t now_ns,
                                                uint32_t *out_slot_idx);

/* Close & submit the currently recording regular cmdlist into the 8-slot ring. */
k3w_status_t k3w_batcher_flush(k3w_batcher_t *b, uint64_t now_ns, bool early);

/* Mark a submitted slot's fence signaled for deterministic callback-free testing. */
k3w_status_t k3w_batcher_signal_slot(k3w_batcher_t *b, uint32_t slot_idx);

/* Reclaim the oldest submitted slot using 3-phase adaptive polling (optional callback). */
k3w_status_t k3w_batcher_reclaim_oldest(k3w_batcher_t *b,
                                        k3w_poll_slot_fn poll_fn,
                                        void *user_ctx);

/* Strict mixed-mode guard: refuses immediate append if ANY regular cmdlist is
 * open/recording or submitted/pending (increments drain_before_imm_violations). */
k3w_status_t k3w_batcher_try_imm_append(k3w_batcher_t *b);

/* Flush any open regular cmdlist and reclaim ALL in-flight ring slots before
 * transitioning to an immediate command list append. */
k3w_status_t k3w_batcher_drain_before_imm_append(k3w_batcher_t *b,
                                                 uint64_t now_ns,
                                                 k3w_poll_slot_fn poll_fn,
                                                 void *user_ctx);

/* Flush and drain all pending slots (clean sync / teardown). */
k3w_status_t k3w_batcher_sync_all(k3w_batcher_t *b,
                                  uint64_t now_ns,
                                  k3w_poll_slot_fn poll_fn,
                                  void *user_ctx);

/* Query helpers. */
bool k3w_batcher_is_drained(const k3w_batcher_t *b);
uint64_t k3w_batcher_cmds_per_submit_permille(const k3w_batcher_t *b);
bool k3w_batcher_meets_stress_gate(const k3w_batcher_t *b);

/* -------------------------------------------------------------------------
 * Subsystem B API: Atomic native-binary cache & CRC32C manifest
 * ------------------------------------------------------------------------- */
void k3w_cache_sm_init(k3w_cache_sm_t *sm);

k3w_status_t k3w_cache_validate_key(const k3w_cache_key_t *key);
uint32_t k3w_cache_compare_keys(const k3w_cache_key_t *a, const k3w_cache_key_t *b);

k3w_status_t k3w_cache_compute_manifest_crc32c(const k3w_cache_manifest_t *m,
                                               uint32_t *out_crc);

k3w_status_t k3w_cache_begin_staging(k3w_cache_sm_t *sm,
                                     const k3w_cache_key_t *key,
                                     uint64_t expected_payload_bytes,
                                     uint64_t generation);

k3w_status_t k3w_cache_stage_chunk(k3w_cache_sm_t *sm,
                                   const void *data,
                                   size_t len);

k3w_status_t k3w_cache_verify_and_fsync(k3w_cache_sm_t *sm,
                                        bool fsync_ok,
                                        uint64_t readback_bytes,
                                        uint32_t readback_crc32c);

k3w_status_t k3w_cache_atomic_rename(k3w_cache_sm_t *sm, bool rename_ok);

k3w_status_t k3w_cache_commit_ready(k3w_cache_sm_t *sm, bool dir_fsync_ok);

k3w_status_t k3w_cache_abort_or_crash(k3w_cache_sm_t *sm);

k3w_status_t k3w_cache_validate_loaded_manifest(k3w_cache_sm_t *sm,
                                                const k3w_cache_manifest_t *manifest,
                                                const k3w_cache_key_t *expected_key,
                                                const void *payload,
                                                size_t payload_len,
                                                uint32_t *out_mismatch_mask);

/* -------------------------------------------------------------------------
 * Subsystem C API: Win11 commit-charge, HostPinBudget & hygiene guards
 * ------------------------------------------------------------------------- */
k3w_status_t k3w_predict_wddm_commit_mib(uint64_t vram_mib,
                                         uint64_t vmm_reserved_va_mib,
                                         uint64_t hpc_budget_mib,
                                         uint64_t intercept_mib,
                                         uint64_t *out_commit_mib);

k3w_status_t k3w_compute_host_pin_budget_mib(uint64_t ram_total_mib,
                                             uint64_t missing_expert_mib,
                                             uint64_t wddm_desktop_cap_mib,
                                             uint64_t *out_reserve_mib,
                                             uint64_t *out_raw_mib,
                                             uint64_t *out_max_budget_mib,
                                             uint64_t *out_clamped_mib,
                                             bool *out_capped_4g);

k3w_status_t k3w_check_host_pin_request_mib(uint64_t ram_total_mib,
                                            uint64_t wddm_desktop_cap_mib,
                                            uint64_t requested_pin_mib);

k3w_status_t k3w_compute_moe_bounce_ring(uint64_t max_active_experts_per_layer,
                                         uint64_t max_expert_bytes,
                                         uint64_t host_pin_budget_mib,
                                         k3w_moe_bounce_plan_t *out_plan);

k3w_status_t k3w_check_wddm_gpu_spin_cap_ns(bool is_windows, uint64_t spin_cap_ns);

k3w_status_t k3w_check_vmm_ipc_mix(bool is_vmm_expandable,
                                   bool used_for_ipc_allreduce);

k3w_status_t k3w_check_cache_env_policy(bool is_l0_v2_ur_or_readonly_fs,
                                        bool sycl_cache_persistent,
                                        bool neo_cache_persistent,
                                        bool has_neo_cache_dir);

k3w_status_t k3w_evaluate_wddm_guard(const k3w_wddm_guard_input_t *in,
                                     k3w_wddm_guard_report_t *out);

const char *k3w_status_str(k3w_status_t status);
const char *k3w_cache_state_str(k3w_cache_state_t state);
const char *k3w_slot_state_str(k3w_slot_state_t state);

#ifdef __cplusplus
}
#endif

#endif /* K3_WDDM_ORACLE_H */
