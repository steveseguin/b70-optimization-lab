/* SPDX-License-Identifier: MIT-0 */
/*
 * plateautree_gdn.h — Pure ISO C99, zero-heap reference oracle and simulator
 * for Arcane K8:
 *   1. PlateauTree (arXiv:2612.40521v1) MoE expert-fanout tree pruner
 *   2. B<=3..4 Wide-MTP batch gate (Gemma 4 26B / Dell T2 R7 thresholds)
 *   3. CONF_GATE=0.85 confidence hysteresis state machine
 *   4. 257-float GDN recurrent state checkpoint / rollback / replay ring
 *      (Castagnoli CRC-32C + FNV-1a64 + monotonic generation ABA guard)
 *
 * Namespace: ptg_ / PTG_ (distinct from dmtp_gumbel_sampler_ref and
 * early_reduction_and_moe_cost_ref).
 *
 * Grounded citations (verbatim from BACKLOG_2027.md & research notes):
 *   - arXiv:2612.40521v1 (PlateauTree, Dec 24, 2026): Comb-16 [3,3,2,2],
 *     CONF_GATE=0.85, on-chip GDN verifier (257-float record, 63.8x less HBM
 *     vs snapshots); -13.6%..-39.5% regression on Qwen4-35B-A3B MoE (2.3x
 *     expert fanout = +41.8% step time); +15.7% E2E on Muse Glimmer 1.5;
 *     +6.0% on Qwen3.8-27B BF16 MTP-5; -1.9%..-9.4% on Qwen3.8-27B+DFlash2-8.
 *   - Gemma 4 26B 12x4K Wide MTP: 145.39 t/s (+91% at 1 slot; 0.52x at B=12).
 *   - Dell T2 R7 Codex-audited: B=1 +20-30% / B=4 -20-24% -> B<=3..4 gate.
 *   - arXiv:2612.32635 (Dec 19, 2026): unique_experts(tree, B) term lifts MoE
 *     cost model R^2 0.78 -> 0.92, collapsing fitted width cost median 76%.
 *
 * All synthetic simulator/policy parameters not from primary sources are
 * explicitly marked [MODEL_ASSUMPTION].
 *
 * Zero heap allocation: caller supplies all slabs/state structs.
 * Zero libm dependency: IEEE 754 binary32 classification via uint32_t bits.
 */
#ifndef PTG_PLATEAUTREE_GDN_H
#define PTG_PLATEAUTREE_GDN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compile-time assertion compatible with strict ISO C99 (-Wpedantic) */
#define PTG_STATIC_ASSERT(cond, name) \
    typedef char ptg_sa_##name[(cond) ? 1 : -1]

/* =========================================================================
 * Constants & Limits
 * ========================================================================= */
#define PTG_MAX_NODES                   64u
#define PTG_MAX_DEPTH                   16u
#define PTG_MAX_TOPK_EXPERTS            16u
#define PTG_MAX_EXPERTS                 512u
#define PTG_EXPERT_BITSET_WORDS         (PTG_MAX_EXPERTS / 64u) /* 8 x u64 */

/* Wide-MTP gate verified fleet constants (BACKLOG_2027.md lines 33, 97, 213) */
#define PTG_WIDE_MTP_DEFAULT_MAX_BATCH  3u  /* conservative: R7 B=4 is -20-24% */
#define PTG_WIDE_MTP_ALT_MAX_BATCH      4u  /* upper bound of B<=3..4 gate */
#define PTG_WIDE_MTP_MAX_CFG_BATCH      4u  /* hard ceiling for Wide-MTP gate */
#define PTG_WIDE_MTP_DEFAULT_WIDTH      4u  /* wide4 */

/* CONF_GATE=0.85 (arXiv:2612.40521v1 / BACKLOG_2027.md line 97) */
#define PTG_CONF_GATE_DEFAULT           0.85f
#define PTG_CONF_EXIT_DEFAULT           0.78f /* [MODEL_ASSUMPTION] Schmitt band */
#define PTG_CONF_ENTER_CONSEC_DEFAULT   2u    /* [MODEL_ASSUMPTION] */
#define PTG_CONF_EXIT_CONSEC_DEFAULT    3u    /* [MODEL_ASSUMPTION] */
#define PTG_CONF_DWELL_DEFAULT          4u    /* [MODEL_ASSUMPTION] */
#define PTG_CONF_RECOVER_CONSEC_DEFAULT 3u    /* [MODEL_ASSUMPTION] */

/* 257-float GDN recurrent state frame layout */
#define PTG_GDN_RECORD_FLOATS           257u
#define PTG_GDN_PAYLOAD_BYTES           (PTG_GDN_RECORD_FLOATS * 4u) /* 1028 B */
#define PTG_GDN_HEADER_BYTES            64u
#define PTG_GDN_FRAME_BYTES             (PTG_GDN_HEADER_BYTES + PTG_GDN_PAYLOAD_BYTES) /* 1092 B */
#define PTG_GDN_MAGIC                   0x50544731u /* "PTG1" */
#define PTG_GDN_VERSION                 1u
#define PTG_GDN_MIN_RING_SLOTS          1u
#define PTG_GDN_MAX_RING_SLOTS          64u
#define PTG_GDN_MAX_REPLAY_STEPS        64u

#define PTG_GDN_FLAG_COMMITTED          (1u << 0)
#define PTG_GDN_FLAG_CHECKPOINT         (1u << 1)
#define PTG_GDN_FLAG_REPLAY_DERIVED     (1u << 2)

/* Wide-MTP decision reason flags */
#define PTG_WMTP_REASON_OK              0u
#define PTG_WMTP_REASON_BATCH_OVER_GATE (1u << 0)
#define PTG_WMTP_REASON_DISABLED        (1u << 1)
#define PTG_WMTP_REASON_PERF_REGRESS    (1u << 2)
#define PTG_WMTP_REASON_NON_FINITE      (1u << 3)
#define PTG_WMTP_REASON_NARROW_FALLBACK (1u << 4)
#define PTG_WMTP_REASON_HYSTERESIS_HOLD (1u << 5)

/* =========================================================================
 * Status Codes (fail-closed negative errors)
 * ========================================================================= */
typedef enum ptg_status {
    PTG_OK                  =  0,
    PTG_ERR_INVALID_ARG     = -1,
    PTG_ERR_RANGE           = -2,
    PTG_ERR_OVERFLOW        = -3,
    PTG_ERR_NON_FINITE      = -4,
    PTG_ERR_TREE_TOPOLOGY   = -5,
    PTG_ERR_TREE_CYCLE      = -6,
    PTG_ERR_TREE_DEPTH      = -7,
    PTG_ERR_TREE_EXPERT_ID  = -8,
    PTG_ERR_TREE_BUDGET     = -9,
    PTG_ERR_TREE_SCORE      = -10,
    PTG_ERR_TRUNCATED       = -11,
    PTG_ERR_BAD_MAGIC       = -12,
    PTG_ERR_BAD_VERSION     = -13,
    PTG_ERR_BAD_HEADER      = -14,
    PTG_ERR_BAD_HDR_CRC     = -15,
    PTG_ERR_BAD_CRC32C      = -16,
    PTG_ERR_BAD_FNV64       = -17,
    PTG_ERR_ABA_MISMATCH    = -18,
    PTG_ERR_GEN_EXHAUSTED   = -19
} ptg_status_t;

const char *ptg_status_str(ptg_status_t st);

/* =========================================================================
 * Integrity Helpers (Castagnoli CRC-32C & FNV-1a 64-bit)
 * ========================================================================= */
uint32_t ptg_crc32c(const void *data, size_t len);
uint64_t ptg_fnv1a64(const void *data, size_t len);

/* Exact IEEE 754 binary32 predicates (zero libm dependency, preserves -0/subn) */
bool ptg_f32_is_finite(float x);
bool ptg_f64_is_finite(double x);

/* =========================================================================
 * 1. PlateauTree MoE Expert-Fanout Tree Pruner
 * ========================================================================= */
typedef enum ptg_tree_policy {
    PTG_TREE_POLICY_AUTO        = 0, /* pick best of AR / linear chain / tree */
    PTG_TREE_POLICY_TREE_CAP    = 1, /* allow branching up to expert cap */
    PTG_TREE_POLICY_LINEAR_ONLY = 2  /* width-1 chain only (CONF_GATE>=0.85) */
} ptg_tree_policy_t;

typedef enum ptg_tree_mode {
    PTG_TREE_MODE_AR     = 0, /* root only (plain autoregressive fallback) */
    PTG_TREE_MODE_LINEAR = 1, /* single-chain speculation (no fanout branch) */
    PTG_TREE_MODE_TREE   = 2  /* branching speculative tree */
} ptg_tree_mode_t;

typedef struct ptg_tree_node {
    int32_t  parent_idx;                      /* -1 for root 0; [0, idx) else */
    uint32_t token_id;
    uint16_t depth;                           /* 0 for root; parent.depth + 1 */
    uint16_t n_experts;                       /* <= max_experts_per_token */
    uint16_t experts[PTG_MAX_TOPK_EXPERTS];   /* routed expert IDs (< num_experts) */
    float    marginal_prob;                   /* edge accept prob in [0.0, 1.0] */
    float    score;                           /* optional non-neg finite score */
} ptg_tree_node_t;

typedef struct ptg_moe_cost_params {
    double   c_base;          /* [MODEL_ASSUMPTION] fixed layer/launch overhead */
    double   c_expert;        /* [MODEL_ASSUMPTION] cost per unique expert byte load */
    double   c_token;         /* [MODEL_ASSUMPTION] per-row verify compute cost */
    double   c_tile;          /* [MODEL_ASSUMPTION] extra cost per M-tile step */
    uint32_t tile_align;      /* Xe2 DPAS tile boundary (default 64, 0 disables) */
} ptg_moe_cost_params_t;

typedef struct ptg_tree_cfg {
    uint32_t              num_experts;            /* e.g. 256 for Qwen4-35B-A3B */
    uint32_t              max_experts_per_token;  /* e.g. 8 (+ shared accounted separately) */
    uint32_t              max_depth;              /* <= PTG_MAX_DEPTH */
    uint32_t              unique_expert_cap;      /* hard ceiling on unique routed experts */
    uint32_t              max_kept_nodes;         /* hard ceiling incl. root (<= PTG_MAX_NODES) */
    ptg_tree_policy_t     policy;                 /* AUTO / TREE_CAP / LINEAR_ONLY */
    bool                  use_caller_score;       /* false => exact path_prob product */
    bool                  enforce_speedup_guard;  /* true => never return simulated < 1.0x */
    bool                  require_monotone_scores;/* true => child.score <= parent.score */
    double                min_speedup_ratio;      /* >= 1.0 when guard enabled */
    ptg_moe_cost_params_t cost;                   /* [MODEL_ASSUMPTION] MoE cost model */
} ptg_tree_cfg_t;

typedef struct ptg_prune_result {
    uint64_t        kept_mask;                        /* bit i = original node i kept */
    uint32_t        kept_indices[PTG_MAX_NODES];      /* ascending original indices */
    int32_t         remapped_parent[PTG_MAX_NODES];   /* -1 for 0; [0, j) for j>0 */
    uint32_t        kept_count;                       /* >= 1 incl. root */
    uint32_t        pruned_count;                     /* n_nodes - kept_count */
    uint32_t        raw_unique_experts;               /* before pruning */
    uint32_t        unique_experts_total;             /* after pruning (<= cap) */
    uint32_t        unique_experts_added;             /* total - root_unique */
    uint32_t        root_unique_experts;              /* deduplicated root experts */
    uint32_t        budget_capped_stops;              /* frontier skips due to cap */
    uint32_t        speedup_guard_trips;              /* 1 if guard truncated/reverted */
    double          raw_expected_tokens;              /* 1 + sum path_prob(raw non-root) */
    double          pruned_expected_tokens;           /* 1 + sum path_prob(kept non-root) */
    double          raw_step_cost;                    /* C(raw) [MODEL_ASSUMPTION] */
    double          pruned_step_cost;                 /* C(kept) [MODEL_ASSUMPTION] */
    double          raw_estimated_speedup;            /* vs AR [MODEL_ASSUMPTION] */
    double          pruned_estimated_speedup;         /* vs AR [MODEL_ASSUMPTION] */
    double          linear_best_speedup;              /* best width-1 chain vs AR */
    double          fanout_ratio;                     /* kept unique / root unique */
    ptg_tree_mode_t mode_selected;
} ptg_prune_result_t;

/* Default Qwen4-like [MODEL_ASSUMPTION] config calibrated for oracle sims */
void ptg_tree_cfg_default_qwen4(ptg_tree_cfg_t *cfg, uint32_t unique_expert_cap);

/* Validate DAG/tree invariants strictly (fail-closed) */
ptg_status_t ptg_tree_validate(const ptg_tree_node_t *nodes,
                               uint32_t n_nodes,
                               const ptg_tree_cfg_t *cfg);

/* Prune speculative tree strictly within unique_expert_cap + speedup guard */
ptg_status_t ptg_tree_prune(const ptg_tree_node_t *nodes,
                            uint32_t n_nodes,
                            const ptg_tree_cfg_t *cfg,
                            ptg_prune_result_t *out);

/* Coupon-collector expected unique experts: E * (1 - (1 - k/E)^rows) */
ptg_status_t ptg_moe_coupon_collector(uint32_t num_experts,
                                      uint32_t top_k,
                                      uint32_t rows,
                                      double *out_expected_unique);

/* =========================================================================
 * 2. B<=3..4 Wide-MTP Batch Gate
 * ========================================================================= */
typedef enum ptg_spec_mode {
    PTG_SPEC_STANDARD_AR = 0, /* plain autoregressive (no Wide-MTP) */
    PTG_SPEC_NARROW_MTP  = 1, /* optional narrow MTP fallback when configured */
    PTG_SPEC_WIDE_MTP    = 2  /* Wide-MTP (e.g. wide4) allowed */
} ptg_spec_mode_t;

typedef struct ptg_wide_mtp_cfg {
    uint32_t max_wide_batch;       /* default 3 (alt 4); hard ceiling 4 */
    uint32_t reenable_batch;       /* <= max_wide_batch for hysteresis recovery */
    uint32_t reenable_dwell;       /* consecutive eligible steps before re-enable */
    uint32_t narrow_mtp_max_batch; /* 0 = skip narrow MTP straight to AR */
    uint32_t wide_width;           /* e.g. 4 for wide4 */
    double   min_speedup_ratio;    /* e.g. 1.02 when live perf sample supplied */
    bool     enabled;              /* master enable */
} ptg_wide_mtp_cfg_t;

typedef struct ptg_wide_mtp_gate {
    ptg_wide_mtp_cfg_t cfg;
    bool               wide_active;
    uint32_t           eligible_streak;
    uint32_t           last_batch_size;
    uint32_t           transitions;
    uint32_t           fast_cuts;
    uint32_t           perf_faults;
} ptg_wide_mtp_gate_t;

typedef struct ptg_wide_mtp_decision {
    bool            allow_wide_mtp;
    uint32_t        draft_width;
    ptg_spec_mode_t recommended_mode;
    uint32_t        reason_flags;
} ptg_wide_mtp_decision_t;

void ptg_wide_mtp_cfg_default(ptg_wide_mtp_cfg_t *cfg);

ptg_status_t ptg_wide_mtp_gate_init(ptg_wide_mtp_gate_t *gate,
                                    const ptg_wide_mtp_cfg_t *cfg);

/* Stateless batch gate check (optional measured_ratio <= 0 means unmeasured) */
ptg_status_t ptg_wide_mtp_gate_check(uint32_t batch_size,
                                     double measured_ratio,
                                     bool has_measured_ratio,
                                     const ptg_wide_mtp_cfg_t *cfg,
                                     ptg_wide_mtp_decision_t *out);

/* Stateful gate with immediate fast-cut on regression and dwell on recovery */
ptg_status_t ptg_wide_mtp_gate_step(ptg_wide_mtp_gate_t *gate,
                                    uint32_t batch_size,
                                    double measured_ratio,
                                    bool has_measured_ratio,
                                    ptg_wide_mtp_decision_t *out);

/* =========================================================================
 * 3. CONF_GATE=0.85 Confidence Hysteresis State Machine
 * ========================================================================= */
typedef enum ptg_conf_mode {
    PTG_CONF_MODE_TREE         = 0, /* branching tree allowed (subject to MoE guard) */
    PTG_CONF_MODE_LINEAR_CHAIN = 1, /* full-depth linear chain (conf >= 0.85) */
    PTG_CONF_MODE_FAIL_SAFE_AR = 2  /* fail-closed plain AR on NaN/Inf/OOB conf */
} ptg_conf_mode_t;

typedef struct ptg_conf_cfg {
    float    enter_linear_thresh; /* default 0.85f (CONF_GATE) */
    float    exit_linear_thresh;  /* [MODEL_ASSUMPTION] default 0.78f */
    float    ema_alpha;           /* 0.0f = raw; (0, 1] = EMA smoothing */
    uint32_t enter_consecutive;   /* [MODEL_ASSUMPTION] default 2 */
    uint32_t exit_consecutive;    /* [MODEL_ASSUMPTION] default 3 */
    uint32_t min_dwell_steps;     /* [MODEL_ASSUMPTION] default 4 */
    uint32_t recover_consecutive; /* [MODEL_ASSUMPTION] default 3 */
    bool     start_linear;        /* initial mode: false=TREE, true=LINEAR */
} ptg_conf_cfg_t;

typedef struct ptg_conf_sm {
    ptg_conf_cfg_t  cfg;
    ptg_conf_mode_t mode;
    ptg_conf_mode_t resume_mode;
    bool            ema_initialized;
    float           ema_conf;
    float           last_conf;
    uint32_t        consecutive_high;
    uint32_t        consecutive_low;
    uint32_t        consecutive_valid_recover;
    uint32_t        dwell_remaining;
    uint32_t        transitions;
    uint32_t        enter_linear_count;
    uint32_t        exit_linear_count;
    uint32_t        fault_count;
} ptg_conf_sm_t;

void ptg_conf_cfg_default(ptg_conf_cfg_t *cfg);
ptg_status_t ptg_conf_init(ptg_conf_sm_t *sm, const ptg_conf_cfg_t *cfg);

/*
 * Feed one draft confidence sample in [0.0f, 1.0f].
 * On NaN, Inf, or out-of-range input, transitions immediately to
 * PTG_CONF_MODE_FAIL_SAFE_AR, increments fault_count, writes *out_mode if
 * non-NULL, and returns PTG_ERR_NON_FINITE or PTG_ERR_RANGE.
 */
ptg_status_t ptg_conf_update(ptg_conf_sm_t *sm,
                             float confidence,
                             ptg_conf_mode_t *out_mode);

/* =========================================================================
 * 4. 257-Float GDN Recurrent State Checkpoint / Rollback / Replay Ring
 * ========================================================================= */
typedef struct ptg_gdn_hdr {
    uint32_t magic;            /* PTG_GDN_MAGIC ("PTG1") */
    uint32_t version;          /* PTG_GDN_VERSION (1) */
    uint64_t generation;       /* monotonic non-zero ABA guard */
    uint32_t seq_pos;          /* absolute token sequence position */
    uint32_t layer_id;         /* GDN layer index */
    uint32_t slot_index;       /* owning ring slot index */
    uint32_t payload_floats;   /* PTG_GDN_RECORD_FLOATS (257) */
    uint32_t payload_bytes;    /* PTG_GDN_PAYLOAD_BYTES (1028) */
    uint32_t flags;            /* PTG_GDN_FLAG_* */
    uint32_t reserved;         /* must be 0 */
    uint32_t payload_crc32c;   /* Castagnoli CRC-32C of 1028 B payload */
    uint64_t payload_fnv1a64;  /* FNV-1a 64-bit of 1028 B payload */
    uint32_t total_bytes;      /* PTG_GDN_FRAME_BYTES (1092) */
    uint32_t hdr_crc32c;       /* Castagnoli CRC-32C of header bytes 0..59 */
} ptg_gdn_hdr_t;

typedef struct ptg_gdn_handle {
    uint64_t generation;
    uint32_t slot_index;
    uint32_t seq_pos;
    uint32_t layer_id;
} ptg_gdn_handle_t;

/* Fixed-size serialized slot (zero struct padding, little-endian encoded) */
typedef struct ptg_gdn_slot {
    uint8_t frame[PTG_GDN_FRAME_BYTES];
} ptg_gdn_slot_t;

PTG_STATIC_ASSERT(sizeof(ptg_gdn_slot_t) == PTG_GDN_FRAME_BYTES, gdn_slot_size);
PTG_STATIC_ASSERT(PTG_GDN_HEADER_BYTES == 64u, gdn_header_64b);
PTG_STATIC_ASSERT(PTG_GDN_PAYLOAD_BYTES == 1028u, gdn_payload_1028b);
PTG_STATIC_ASSERT(PTG_GDN_FRAME_BYTES == 1092u, gdn_frame_1092b);

typedef struct ptg_gdn_ring {
    ptg_gdn_slot_t *slots;          /* caller-provided slab (zero heap!) */
    uint32_t        capacity;       /* [1, PTG_GDN_MAX_RING_SLOTS] */
    uint32_t        write_cursor;
    uint32_t        valid_count;
    uint64_t        next_generation;/* starts at 1; fails closed at UINT64_MAX */
} ptg_gdn_ring_t;

/*
 * [MODEL_ASSUMPTION] Synthetic accepted-path GDN step update descriptor:
 *   state[0..255] = 256-lane recurrent state slice
 *   state[256]    = scalar gate/norm accumulator
 * Replace with exact b70_engine GDN kernel layout during steve-b70s integration.
 */
typedef struct ptg_gdn_replay_step {
    uint32_t token_id;
    float    decay;       /* finite in [0.0f, 1.0f] */
    float    write_beta;  /* finite in [0.0f, 2.0f] */
    float    key_scale;   /* finite */
    float    value_scale; /* finite */
} ptg_gdn_replay_step_t;

ptg_status_t ptg_gdn_ring_init(ptg_gdn_ring_t *ring,
                               ptg_gdn_slot_t *slab,
                               uint32_t capacity);

/* Validate and checkpoint 257 finite floats into the ring (preserves -0.0/subn) */
ptg_status_t ptg_gdn_ring_save(ptg_gdn_ring_t *ring,
                               uint32_t seq_pos,
                               uint32_t layer_id,
                               uint32_t extra_flags,
                               const float state_257[PTG_GDN_RECORD_FLOATS],
                               ptg_gdn_handle_t *out_handle);

/* Raw frame serialization / fail-closed verification helpers */
ptg_status_t ptg_gdn_hdr_encode(const ptg_gdn_hdr_t *hdr,
                                uint8_t out_64[PTG_GDN_HEADER_BYTES]);
ptg_status_t ptg_gdn_hdr_decode(const uint8_t in_64[PTG_GDN_HEADER_BYTES],
                                ptg_gdn_hdr_t *out_hdr);

/*
 * Verify header, length, CRC-32C (hdr + payload), FNV-1a64, optional handle
 * (ABA guard), optional slot_index, and NaN/Inf across all 257 floats.
 * Atomically leaves out_state_257 100% untouched on ANY error.
 */
ptg_status_t ptg_gdn_frame_verify_and_load(
    const uint8_t *frame,
    size_t frame_len,
    const ptg_gdn_handle_t *expected_handle,
    bool check_slot_index,
    uint32_t expected_slot_index,
    float out_state_257[PTG_GDN_RECORD_FLOATS],
    ptg_gdn_hdr_t *out_hdr);

/* Atomic fail-closed rollback from ring handle (leaves destination untouched on fail) */
ptg_status_t ptg_gdn_ring_rollback(const ptg_gdn_ring_t *ring,
                                   const ptg_gdn_handle_t *handle,
                                   float out_state_257[PTG_GDN_RECORD_FLOATS],
                                   ptg_gdn_hdr_t *out_hdr);

/* Single [MODEL_ASSUMPTION] deterministic GDN delta-like step (atomic on error) */
ptg_status_t ptg_gdn_step_apply(float state_257[PTG_GDN_RECORD_FLOATS],
                                const ptg_gdn_replay_step_t *step);

/*
 * Atomic checkpoint rollback + sequential accepted-path replay onto stack
 * buffer. Destination out_state_257 (and optional new ring checkpoint) are
 * untouched if verification OR any replay step fails.
 */
ptg_status_t ptg_gdn_ring_replay(ptg_gdn_ring_t *ring,
                                 const ptg_gdn_handle_t *root_handle,
                                 const ptg_gdn_replay_step_t *steps,
                                 uint32_t n_steps,
                                 float out_state_257[PTG_GDN_RECORD_FLOATS],
                                 ptg_gdn_handle_t *out_new_handle);

#ifdef __cplusplus
}
#endif

#endif /* PTG_PLATEAUTREE_GDN_H */
