/*
 * SPDX-License-Identifier: MIT-0
 *
 * k9_prewarm_lru.h — Pure freestanding ISO C99 reference kit for BACKLOG K9:
 *   1. Standby PLE / Engram background pre-warm admission & sequential chunk
 *      planner (strictly skips if free RAM < table_bytes + headroom_bytes,
 *      default 4 GiB; cancels immediately on active decode pressure spikes or
 *      free RAM dropping below the hysteresis floor; emits bounded sequential
 *      IO chunk descriptors so background reads never stall live decode).
 *   2. Non-polluting dual-position LRU expert cache (caller-supplied node &
 *      hash-bucket pools, zero heap, O(1) insert/lookup/touch/pin/evict):
 *      DECODE_HOT admissions enter MRU head; PROMPT_SWEEP layer-by-layer
 *      admissions enter the probation zone (behind hot decode experts, never
 *      evicting pinned or hot decode experts unless zero probation slots
 *      remain); promotes to MRU hot head only on decode hits or configured
 *      repeated hits.
 *   3. Deterministic trace-replay stats collector & naive-vs-K9 comparator,
 *      explicitly tagging simulated savings as [MODEL_ASSUMPTION].
 *
 * Freestanding contract: <limits.h>, <stddef.h>, <stdint.h> only.
 * Zero heap (no malloc/calloc/realloc/free), zero libm, zero libc symbols
 * under -ffreestanding -fno-stack-protector -O2/-O3.
 * Collision-free namespace: k9pl_ / K9PL_.
 */

#ifndef K9PL_PREWARM_LRU_H_
#define K9PL_PREWARM_LRU_H_

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Defaults
 * ========================================================================= */

#define K9PL_API_VERSION                    1u
#define K9PL_MODEL_ASSUMPTION_TAG           "[MODEL_ASSUMPTION]"

#define K9PL_MIB_BYTES                      UINT64_C(1048576)
#define K9PL_GIB_BYTES                      UINT64_C(1073741824)

/* Spec defaults (spec_xe2_runtime_and_kernel_wins.md §5A.2 & K9) */
#define K9PL_DEFAULT_RAM_HEADROOM_BYTES     (UINT64_C(4) * K9PL_GIB_BYTES)
#define K9PL_DEFAULT_HYSTERESIS_BYTES       (UINT64_C(512) * K9PL_MIB_BYTES)
#define K9PL_DEFAULT_CHUNK_BYTES            (UINT64_C(4) * K9PL_MIB_BYTES)
#define K9PL_DEFAULT_ALIGN_BYTES            UINT64_C(4096)
#define K9PL_DEFAULT_RESUME_CLEAN_POLLS     4u

/* Invalid pool index sentinel */
#define K9PL_IDX_NONE                       UINT32_MAX

/* Maximum supported permille value (1000 = 100.0%) */
#define K9PL_PERMILLE_MAX                   1000u

/* Pre-warm configuration flags */
#define K9PL_PREWARM_FLAG_NONE                  0u
#define K9PL_PREWARM_FLAG_ALLOW_ZERO_HEADROOM   (1u << 0)
#define K9PL_PREWARM_FLAG_RESET_ON_RAM_CANCEL   (1u << 1)

/* Pre-warm reason / warning bitmask */
#define K9PL_REASON_NONE                    0u
#define K9PL_REASON_LOW_RAM                 (1u << 0)
#define K9PL_REASON_DECODE_PRESSURE         (1u << 1)
#define K9PL_REASON_HYSTERESIS_WAIT         (1u << 2)
#define K9PL_REASON_DISABLED                (1u << 3)
#define K9PL_REASON_NO_TELEMETRY            (1u << 4)
#define K9PL_REASON_LM4_DFLASH_WARN         (1u << 5)
#define K9PL_REASON_INFLIGHT_CHUNK          (1u << 6)
#define K9PL_REASON_OVERFLOW                (1u << 7)
#define K9PL_REASON_DONE                    (1u << 8)

/* LRU cache policy configuration flags */
#define K9PL_LRU_FLAG_NONE                          0u
/* If set, PROMPT_SWEEP misses bypass cache instead of evicting hot_tail
 * when prob_count == 0 (strict 0 hot evictions). */
#define K9PL_LRU_FLAG_NEVER_EVICT_HOT_ON_PROMPT     (1u << 0)
/* If set, fresh PROMPT_SWEEP admissions insert at prob_tail instead of
 * prob_head (strict 1-shot scan resistance; disable for layer-by-layer reuse). */
#define K9PL_LRU_FLAG_PROMPT_INSERT_TAIL            (1u << 1)
/* If set, repeated PROMPT_SWEEP hits may promote to hot ONLY while
 * hot_count < hot_cap (never demoting an existing hot decode expert). */
#define K9PL_LRU_FLAG_PROTECT_HOT_FROM_PROMOTE      (1u << 2)
/* If set, a PROMPT_SWEEP hit on an already-HOT node does NOT reorder hot list. */
#define K9PL_LRU_FLAG_NO_HOT_REFRESH_ON_PROMPT      (1u << 3)

/* Pin request values for trace replay events */
#define K9PL_TRACE_PIN_NONE                 0u
#define K9PL_TRACE_PIN_SET                  1u
#define K9PL_TRACE_PIN_CLEAR                2u

/* =========================================================================
 * Status Codes & Enumerations
 * ========================================================================= */

typedef enum k9pl_status {
    K9PL_OK = 0,
    K9PL_ERR_NULL_PTR = 1,
    K9PL_ERR_BAD_CONFIG = 2,
    K9PL_ERR_BAD_ARG = 3,
    K9PL_ERR_OVERFLOW = 4,
    K9PL_ERR_STATE = 5,
    K9PL_ERR_NO_CHUNK = 6,
    K9PL_ERR_ALL_PINNED = 7,
    K9PL_ERR_NOT_FOUND = 8,
    K9PL_ERR_SIZE_MISMATCH = 9,
    K9PL_ERR_INVARIANT = 10,
    K9PL_ERR_DIV_ZERO = 11
} k9pl_status_t;

typedef enum k9pl_pressure_level {
    K9PL_PRESSURE_GREEN = 0,
    K9PL_PRESSURE_YELLOW = 1,
    K9PL_PRESSURE_ORANGE = 2,
    K9PL_PRESSURE_RED = 3
} k9pl_pressure_level_t;

typedef enum k9pl_table_kind {
    K9PL_TABLE_PLE_INT8 = 0,
    K9PL_TABLE_PLE_LM4 = 1,
    K9PL_TABLE_ENGRAM = 2,
    K9PL_TABLE_OTHER = 3
} k9pl_table_kind_t;

typedef enum k9pl_prewarm_state {
    K9PL_PREWARM_IDLE = 0,
    K9PL_PREWARM_ACTIVE = 1,
    K9PL_PREWARM_SKIPPED_LOW_RAM = 2,
    K9PL_PREWARM_SKIPPED_DISABLED = 3,
    K9PL_PREWARM_SKIPPED_DECODE_BUSY = 4,
    K9PL_PREWARM_SKIPPED_NO_TELEMETRY = 5,
    K9PL_PREWARM_CANCELLED_LOW_RAM = 6,
    K9PL_PREWARM_CANCELLED_DECODE_PRESSURE = 7,
    K9PL_PREWARM_CANCELLED_DISABLED = 8,
    K9PL_PREWARM_DONE = 9
} k9pl_prewarm_state_t;

typedef enum k9pl_io_prio_hint {
    K9PL_IO_PRIO_IDLE = 0  /* Maps to SCHED_IDLE / IDLE_PRIORITY_CLASS */
} k9pl_io_prio_hint_t;

typedef enum k9pl_lru_policy {
    K9PL_POLICY_NON_POLLUTING = 0,
    K9PL_POLICY_NAIVE_LRU = 1
} k9pl_lru_policy_t;

typedef enum k9pl_access_class {
    K9PL_ACCESS_DECODE_HOT = 0,
    K9PL_ACCESS_PROMPT_SWEEP = 1
} k9pl_access_class_t;

typedef enum k9pl_lru_zone {
    K9PL_ZONE_NONE = 0,
    K9PL_ZONE_HOT = 1,
    K9PL_ZONE_PROBATION = 2
} k9pl_lru_zone_t;

typedef enum k9pl_access_outcome {
    K9PL_OUTCOME_NONE = 0,
    K9PL_OUTCOME_HIT_HOT = 1,
    K9PL_OUTCOME_HIT_PROB = 2,
    K9PL_OUTCOME_HIT_PROMOTED = 3,
    K9PL_OUTCOME_MISS_ADMIT_HOT = 4,
    K9PL_OUTCOME_MISS_ADMIT_PROB = 5,
    K9PL_OUTCOME_MISS_BYPASSED = 6
} k9pl_access_outcome_t;

/* =========================================================================
 * 1. Standby PLE / Engram Pre-Warm Planner Types
 * ========================================================================= */

typedef struct k9pl_prewarm_config {
    uint64_t table_bytes;
    uint64_t headroom_bytes;              /* Default 4 GiB */
    uint64_t hysteresis_bytes;            /* Must be <= headroom_bytes */
    uint64_t max_chunk_bytes;             /* Caller-capped sequential IO chunk */
    uint64_t chunk_align_bytes;           /* Power of two (e.g. 4096 or 1) */
    uint32_t max_active_decode_requests;  /* Default 0 (standby only) */
    uint32_t max_decode_pressure_permille;/* 0..1000; default 0 */
    uint32_t resume_clean_polls;          /* >= 1; dwell polls before re-admit */
    uint8_t  cancel_pressure_level;       /* 1=YELLOW .. 3=RED; default YELLOW */
    uint8_t  table_kind;                  /* k9pl_table_kind_t */
    uint8_t  enabled;                     /* 0=ARC_PLE_WARM=0, 1=enabled */
    uint8_t  flags;                       /* K9PL_PREWARM_FLAG_* */
} k9pl_prewarm_config_t;

typedef struct k9pl_prewarm_sample {
    uint64_t free_ram_bytes;
    uint32_t active_decode_requests;
    uint32_t decode_pressure_permille;    /* 0..1000 */
    uint8_t  pressure_level;              /* k9pl_pressure_level_t */
    uint8_t  telemetry_valid;             /* 0=absent (fail closed), 1=valid */
    uint8_t  reserved[6];
} k9pl_prewarm_sample_t;

typedef struct k9pl_prewarm_chunk {
    uint64_t offset_bytes;
    uint64_t length_bytes;
    uint64_t seq_index;
    uint8_t  is_final;
    uint8_t  priority_hint;               /* k9pl_io_prio_hint_t */
    uint8_t  direct_io_aligned;           /* 1 if offset & length % 4096 == 0 */
    uint8_t  reserved[5];
} k9pl_prewarm_chunk_t;

typedef struct k9pl_prewarm_planner {
    k9pl_prewarm_config_t cfg;
    uint64_t admit_floor_bytes;           /* table_bytes + headroom_bytes */
    uint64_t cancel_floor_bytes;          /* table_bytes + (headroom - hyst) */
    uint64_t cursor_bytes;                /* Committed sequential offset */
    uint64_t inflight_offset_bytes;
    uint64_t inflight_length_bytes;
    uint64_t inflight_seq_index;
    uint64_t next_seq_index;
    uint64_t chunks_emitted;
    uint64_t chunks_completed;
    uint64_t bytes_read_completed;
    uint64_t skip_low_ram_count;
    uint64_t cancel_low_ram_count;
    uint64_t cancel_decode_pressure_count;
    uint32_t clean_resume_streak;
    uint32_t last_reason_flags;
    uint8_t  state;                       /* k9pl_prewarm_state_t */
    uint8_t  chunk_inflight;              /* 0 or 1 */
    uint8_t  cancel_pending;              /* 1 if cancelled mid-chunk */
    uint8_t  initialized;                 /* 1 after k9pl_prewarm_init */
    uint8_t  reserved[4];
} k9pl_prewarm_planner_t;

/* =========================================================================
 * 2. Non-Polluting Dual-Position LRU Expert Cache Types
 * ========================================================================= */

typedef struct k9pl_lru_config {
    uint32_t capacity;                    /* >= 1, length of caller node pool */
    uint32_t hash_bucket_count;           /* Power of two >= capacity */
    uint32_t min_probation_slots;         /* 0 .. capacity - 1 */
    uint32_t prompt_promote_threshold;    /* 0=never, >=2=repeated prompt hit */
    uint32_t policy;                      /* k9pl_lru_policy_t */
    uint32_t flags;                       /* K9PL_LRU_FLAG_* */
} k9pl_lru_config_t;

typedef struct k9pl_lru_node {
    uint64_t key;
    uint64_t size_bytes;
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t hit_count;                   /* Saturating total hits while resident */
    uint32_t prev;                        /* Active list prev (hot/prob/pin/free) */
    uint32_t next;                        /* Active list next (hot/prob/pin/free) */
    uint32_t hash_prev;                   /* Bucket chain prev */
    uint32_t hash_next;                   /* Bucket chain next */
    uint8_t  in_use;                      /* 0=free, 1=resident */
    uint8_t  zone;                        /* k9pl_lru_zone_t */
    uint8_t  pinned;                      /* 0=evictable, 1=pinned */
    uint8_t  ever_decode_hot;             /* 1 if touched/admitted by DECODE_HOT */
} k9pl_lru_node_t;

typedef struct k9pl_replay_stats {
    uint64_t total_events;
    uint64_t decode_events;
    uint64_t prompt_events;
    uint64_t decode_hits;
    uint64_t decode_misses;
    uint64_t prompt_hits;
    uint64_t prompt_misses;
    uint64_t prompt_ssd_reads;            /* Prompt SSD read operations */
    uint64_t prompt_ssd_read_bytes;       /* Prompt SSD read bytes */
    uint64_t decode_ssd_reads;            /* Decode SSD read operations */
    uint64_t decode_ssd_read_bytes;       /* Decode SSD read bytes */
    uint64_t prompt_bypasses;
    uint64_t hot_evictions;               /* Evictions of decode-hot entries */
    uint64_t prob_evictions;              /* Evictions of prompt-only entries */
    uint64_t promotions_to_hot;
    uint64_t bytes_avoided;               /* decode + prompt hit bytes */
    uint64_t decode_bytes_avoided;
    uint64_t prompt_bytes_avoided;
    uint64_t hot_resident_end;
    uint64_t prob_resident_end;
    uint64_t all_pinned_rejects;
    uint8_t  is_simulated_model_assumption; /* Always 1: [MODEL_ASSUMPTION] */
    uint8_t  reserved[7];
} k9pl_replay_stats_t;

typedef struct k9pl_lru_cache {
    k9pl_lru_config_t cfg;
    k9pl_lru_node_t  *nodes;              /* Caller-owned array [capacity] */
    uint32_t         *hash_buckets;       /* Caller-owned [hash_bucket_count] */
    uint32_t          hash_mask;
    uint32_t          hot_cap;            /* capacity - min_probation_slots */
    uint32_t          hot_head;           /* MRU hot decode */
    uint32_t          hot_tail;           /* LRU hot decode */
    uint32_t          hot_count;
    uint32_t          prob_head;          /* Front of probation zone */
    uint32_t          prob_tail;          /* LRU victim of probation zone */
    uint32_t          prob_count;
    uint32_t          pin_head;
    uint32_t          pin_tail;
    uint32_t          pin_count;
    uint32_t          free_head;
    uint32_t          free_count;
    uint32_t          resident_count;
    uint32_t          initialized;
    uint64_t          resident_bytes;
    k9pl_replay_stats_t stats;
} k9pl_lru_cache_t;

typedef struct k9pl_access_result {
    uint64_t evicted_key;
    uint64_t evicted_bytes;
    uint32_t slot_index;
    uint8_t  outcome;                     /* k9pl_access_outcome_t */
    uint8_t  did_evict;
    uint8_t  evicted_was_hot;
    uint8_t  reserved;
} k9pl_access_result_t;

/* =========================================================================
 * 3. Deterministic Trace-Replay Types
 * ========================================================================= */

typedef struct k9pl_trace_event {
    uint32_t layer_id;
    uint32_t expert_id;
    uint64_t size_bytes;
    uint32_t chunk_id;
    uint8_t  access_class;                /* k9pl_access_class_t */
    uint8_t  pin_request;                 /* K9PL_TRACE_PIN_* */
    uint8_t  reserved[2];
} k9pl_trace_event_t;

typedef struct k9pl_replay_compare {
    k9pl_replay_stats_t baseline;
    k9pl_replay_stats_t candidate;
    uint64_t prompt_ssd_bytes_saved;
    uint64_t prompt_ssd_reads_saved;
    uint64_t hot_evictions_prevented;
    uint32_t prompt_ssd_reduction_permille;
    uint32_t baseline_decode_hit_permille;
    uint32_t candidate_decode_hit_permille;
    uint8_t  candidate_better_or_equal;
    uint8_t  is_simulated_model_assumption; /* Always 1: [MODEL_ASSUMPTION] */
    uint8_t  reserved[6];
} k9pl_replay_compare_t;

/* =========================================================================
 * Public API — Pre-Warm Planner
 * ========================================================================= */

k9pl_prewarm_config_t k9pl_prewarm_default_config(uint64_t table_bytes,
                                                  uint64_t max_chunk_bytes);

k9pl_status_t k9pl_prewarm_compute_floors(const k9pl_prewarm_config_t *cfg,
                                          uint64_t *out_admit_floor_bytes,
                                          uint64_t *out_cancel_floor_bytes);

k9pl_status_t k9pl_prewarm_plan_chunk_count(uint64_t table_bytes,
                                            uint64_t max_chunk_bytes,
                                            uint64_t chunk_align_bytes,
                                            uint64_t *out_chunk_count);

k9pl_status_t k9pl_prewarm_init(k9pl_prewarm_planner_t *planner,
                                const k9pl_prewarm_config_t *cfg);

k9pl_status_t k9pl_prewarm_reset(k9pl_prewarm_planner_t *planner);

k9pl_status_t k9pl_prewarm_evaluate(k9pl_prewarm_planner_t *planner,
                                    const k9pl_prewarm_sample_t *sample,
                                    uint8_t *out_can_issue_io);

k9pl_status_t k9pl_prewarm_next_chunk(k9pl_prewarm_planner_t *planner,
                                      k9pl_prewarm_chunk_t *out_chunk);

k9pl_status_t k9pl_prewarm_complete_chunk(k9pl_prewarm_planner_t *planner,
                                          uint64_t seq_index,
                                          uint64_t bytes_read);

k9pl_status_t k9pl_prewarm_abort_inflight(k9pl_prewarm_planner_t *planner);

/* =========================================================================
 * Public API — Non-Polluting Dual-Position LRU Expert Cache
 * ========================================================================= */

uint64_t k9pl_expert_key(uint32_t layer_id, uint32_t expert_id);

k9pl_status_t k9pl_lru_recommended_buckets(uint32_t capacity,
                                           uint32_t *out_bucket_count);

k9pl_status_t k9pl_lru_init(k9pl_lru_cache_t *cache,
                            const k9pl_lru_config_t *cfg,
                            k9pl_lru_node_t *nodes,
                            uint32_t *hash_buckets);

k9pl_status_t k9pl_lru_reset(k9pl_lru_cache_t *cache);

k9pl_status_t k9pl_lru_access(k9pl_lru_cache_t *cache,
                              uint32_t layer_id,
                              uint32_t expert_id,
                              uint64_t size_bytes,
                              uint8_t access_class,
                              k9pl_access_result_t *out_result);

k9pl_status_t k9pl_lru_set_pinned(k9pl_lru_cache_t *cache,
                                  uint64_t key,
                                  uint8_t pinned);

k9pl_status_t k9pl_lru_contains(const k9pl_lru_cache_t *cache,
                                uint64_t key,
                                uint8_t *out_present,
                                uint8_t *out_zone,
                                uint8_t *out_pinned);

k9pl_status_t k9pl_lru_snapshot_stats(const k9pl_lru_cache_t *cache,
                                      k9pl_replay_stats_t *out_stats);

k9pl_status_t k9pl_lru_verify_invariants(const k9pl_lru_cache_t *cache);

/* =========================================================================
 * Public API — Deterministic Trace Replay & Diagnostics
 * ========================================================================= */

k9pl_status_t k9pl_trace_replay(k9pl_lru_cache_t *cache,
                                const k9pl_trace_event_t *events,
                                size_t event_count,
                                uint8_t verify_each_step,
                                k9pl_replay_stats_t *out_stats);

k9pl_status_t k9pl_trace_compare(const k9pl_replay_stats_t *baseline,
                                 const k9pl_replay_stats_t *candidate,
                                 k9pl_replay_compare_t *out_compare);

const char *k9pl_status_str(k9pl_status_t status);
const char *k9pl_prewarm_state_str(uint8_t state);
const char *k9pl_outcome_str(uint8_t outcome);

#ifdef __cplusplus
}
#endif

#endif /* K9PL_PREWARM_LRU_H_ */
