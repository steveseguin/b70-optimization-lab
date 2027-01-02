/*
 * SPDX-License-Identifier: MIT-0
 *
 * vmm_pool_coda.h — Pure ISO C99 Reference Oracle & Simulator for:
 *   1. BigRabbit (arXiv:2612.22935v2, Dec 14/18, 2026) zero-copy VMM
 *      KV <-> Expert pool resizing & 2-parameter right-sized MoE batching.
 *   2. Coda (arXiv:2612.22688, Dec 14, 2026) lossless sparse-draft /
 *      full-verify hierarchical KV offload aligned to hybrid 3:1 GDN blocks.
 *
 * Zero external dependencies, zero heap allocations (all backing slabs and
 * tables are caller-provided). Every parameter not reported verbatim in
 * research/swarm_tech_innovations_jan02_2027.md is explicitly marked
 * [MODEL_ASSUMPTION].
 *
 * Verified paper claims from research/swarm_tech_innovations_jan02_2027.md
 * (author-reported on their own hardware; NOT Arcane Xe2 silicon receipts):
 *   - BigRabbit (arXiv:2612.22935v2, Nengneng Yu et al.):
 *       Offloaded MoE decode throughput peaks at a unique interior batch size
 *       that shrinks as context grows; serial loses up to 6.35x and naive
 *       continuous batching loses up to 1.86x. Uses a 2-parameter expert-miss
 *       performance model, an online learner tracking the optimal batch size
 *       (within 1.4% of an offline clairvoyant schedule), and a VMM pool
 *       repurposing VRAM pages between request KV state and MoE expert cache
 *       with zero copy (pausing surplus requests to host RAM instead of
 *       recomputing). Author-reported (35B-320B MoEs, 3 consumer GPUs): up to
 *       1.75x decode throughput vs Strata; multi-agent build 1.13x faster than
 *       tuned Strata / 6.58x vs other local engines.
 *   - Coda (arXiv:2612.22688, Yikang Yue et al., UIUC / IBM):
 *       Drafts tokens using a small sparse KV subset resident in VRAM, then
 *       loads the full host-RAM KV cache once per verify pass for lossless
 *       quality while amortizing PCIe H2D traffic across multiple tokens.
 *       Explicitly supports GDN (GPU KV segment = 1 recurrent state block),
 *       SWA (fixed ring segments), and full attention. Three systems pillars:
 *       (1) log-structured large DMA segments with small logical draft pages,
 *       (2) bandwidth-aware mixed draft+verify batch scheduler, and
 *       (3) layer-pipelined H2D KV prefetch. Author-reported: 1.30-2.79x on
 *       PCIe H100 NVL and 2.16-3.44x on GH200 over vLLM; +23-48% over
 *       VeriCache.
 */

#ifndef VMM_POOL_CODA_H
#define VMM_POOL_CODA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Common constants & helpers                                                 */
/* -------------------------------------------------------------------------- */

#define BR_INVALID_IDX     UINT32_MAX
#define BR_POOL_MAGIC      UINT64_C(0x42525F564D4D3031) /* "BR_VMM01" */
#define CODA_STORE_MAGIC   UINT64_C(0x434F44415F535431) /* "CODA_ST1" */
#define CODA_KV_SLOT_MAGIC UINT64_C(0x434F44415F4B5631) /* "CODA_KV1" */
#define CODA_INVALID_SLOT  UINT64_MAX

#define BR_PAGE_FLAG_PINNED ((uint8_t)0x01u)

/* Default virtual address arena bases (disjoint, 4 MiB aligned).
 * [MODEL_ASSUMPTION]: illustrative 64-bit VMM reservation bases. */
#define BR_DEFAULT_KV_VA_BASE     UINT64_C(0x0000100000000000)
#define BR_DEFAULT_EXPERT_VA_BASE UINT64_C(0x0000200000000000)

/* Deterministic FNV-1a64 hash over raw bytes. */
uint64_t br_coda_fnv1a64(const void *data, size_t len);
uint64_t br_coda_fnv1a64_update(uint64_t h, const void *data, size_t len);

/* -------------------------------------------------------------------------- */
/* Part 1: BigRabbit Zero-Copy VMM KV <-> Expert Pool Resizer                 */
/* -------------------------------------------------------------------------- */

typedef enum br_status {
    BR_OK = 0,
    BR_ERR_INVALID_ARG,
    BR_ERR_UNINITIALIZED,
    BR_ERR_OVERFLOW,
    BR_ERR_BUDGET_EXCEEDED,
    BR_ERR_QUOTA_EXCEEDED,
    BR_ERR_OOM,
    BR_ERR_PINNED_EVICTION,
    BR_ERR_EVICTION_DISALLOWED,
    BR_ERR_VA_OVERLAP,
    BR_ERR_RANGE_TABLE_FULL,
    BR_ERR_RANGE_NOT_FOUND,
    BR_ERR_ABA_MISMATCH,
    BR_ERR_DOUBLE_FREE,
    BR_ERR_LEAK_DETECTED,
    BR_ERR_INVARIANT_BROKEN,
    BR_ERR_BAD_STATE
} br_status_t;

const char *br_status_str(br_status_t st);

typedef enum br_arena {
    BR_ARENA_KV = 1,
    BR_ARENA_EXPERT = 2
} br_arena_t;

typedef enum br_page_state {
    BR_PAGE_FREE = 0,
    BR_PAGE_KV = 1,
    BR_PAGE_EXPERT = 2
} br_page_state_t;

/* Target GPU VRAM topologies.
 * Note: 12/16/24/32 GiB sizes match B580/B50/B60/1x B70 SKUs; headroom_mib
 * mirrors Arcane K2 Never-OOM RED thresholds (640 MiB <=16 GiB, 1536 MiB >16 GiB).
 * [MODEL_ASSUMPTION]: page_bytes (4 MiB slab matching Trap #2 2-4 MiB rule),
 * pcie_h2d_gbps, and usable_pages are synthetic model assumptions (NOT native
 * B580/B50/B60 silicon receipts). */
typedef enum br_gpu_sku {
    BR_SKU_B580_12GIB = 0,
    BR_SKU_B50_16GIB  = 1,
    BR_SKU_B60_24GIB  = 2,
    BR_SKU_B70_32GIB  = 3
} br_gpu_sku_t;

typedef struct br_gpu_profile {
    br_gpu_sku_t sku;
    const char *name;
    uint32_t total_vram_mib;       /* Physical card VRAM in MiB */
    uint32_t k2_red_headroom_mib;  /* Arcane K2 RED guard [MODEL_ASSUMPTION mapping] */
    uint32_t page_bytes;           /* Slab bytes, e.g. 4 MiB [MODEL_ASSUMPTION] */
    uint32_t raw_pages;            /* total_vram_mib * 1 MiB / page_bytes */
    uint32_t usable_pages;         /* (total_vram_mib - headroom) / page_bytes */
    double pcie_h2d_gbps;          /* Effective H2D GB/s [MODEL_ASSUMPTION] */
} br_gpu_profile_t;

br_status_t br_get_gpu_profile(br_gpu_sku_t sku, br_gpu_profile_t *out);

typedef struct br_phys_page {
    uint32_t phys_id;          /* == index in phys_pages[] */
    uint32_t map_offset_bytes; /* INVARIANT: ALWAYS 0 (zeVirtualMemMap Trap #2) */
    uint32_t va_page_idx;      /* Logical page idx in arena, or BR_INVALID_IDX */
    uint32_t owner_id;         /* seq_id (KV) or expert slot id (EXPERT) */
    uint32_t range_id;         /* 0 if standalone paged slot; else active range_id */
    uint32_t reserved;
    uint64_t generation;       /* Monotonic ABA guard bumped on every remap/free */
    uint64_t last_touch_tick;  /* Logical LRU clock */
    uint64_t host_backup_tag;  /* Non-zero if KV page paused to host RAM */
    uint8_t state;             /* br_page_state_t */
    uint8_t flags;             /* BR_PAGE_FLAG_PINNED etc. */
    uint16_t pad;
} br_phys_page_t;

typedef struct br_va_range {
    uint32_t range_id;
    uint32_t owner_id;
    uint32_t va_start;
    uint32_t page_count;
    uint64_t generation;
    uint8_t arena;             /* br_arena_t */
    uint8_t pinned;
    uint8_t active;
    uint8_t pad;
} br_va_range_t;

typedef struct br_range_handle {
    uint32_t range_id;
    uint32_t va_start;
    uint32_t page_count;
    uint8_t arena;
    uint8_t pad[3];
    uint64_t generation;
} br_range_handle_t;

typedef struct br_pool_cfg {
    uint32_t total_pages;
    uint32_t page_bytes;           /* Power of two, >= 4096 */
    uint32_t kv_va_cap;            /* >= total_pages; VMM virtual slot capacity */
    uint32_t expert_va_cap;        /* >= total_pages; VMM virtual slot capacity */
    uint32_t range_cap;            /* Max simultaneous contiguous ranges */
    uint32_t initial_kv_quota;
    uint32_t initial_expert_quota;
    uint64_t kv_va_base_bytes;     /* Disjoint from expert VA arena */
    uint64_t expert_va_base_bytes;
} br_pool_cfg_t;

typedef struct br_pool_buffers {
    br_phys_page_t *phys_pages;    /* len >= total_pages */
    uint32_t *free_stack;          /* len >= total_pages */
    uint32_t *kv_va_to_phys;       /* len >= kv_va_cap */
    uint32_t *expert_va_to_phys;   /* len >= expert_va_cap */
    br_va_range_t *ranges;         /* len >= range_cap */
} br_pool_buffers_t;

typedef struct br_pool {
    uint64_t magic;
    int initialized;
    br_pool_cfg_t cfg;
    br_pool_buffers_t bufs;

    /* Live page budgets & counters */
    uint32_t kv_quota;
    uint32_t expert_quota;
    uint32_t kv_pages;
    uint32_t expert_pages;
    uint32_t kv_pinned_pages;
    uint32_t expert_pinned_pages;
    uint32_t free_count;
    uint32_t active_ranges;
    uint32_t next_range_id;

    uint64_t tick;
    uint64_t next_generation;
    uint64_t next_backup_tag;

    /* Telemetry counters */
    uint64_t total_zero_copy_remaps;
    uint64_t total_vram_bytes_copied; /* INVARIANT: ALWAYS 0 */
    uint64_t total_paused_kv_pages;
    uint64_t total_evicted_expert_pages;
    uint64_t total_resize_ops;
    uint64_t total_rejected_ops;
} br_pool_t;

typedef struct br_repartition_stats {
    uint32_t old_kv_quota;
    uint32_t old_expert_quota;
    uint32_t new_kv_quota;
    uint32_t new_expert_quota;
    uint32_t evicted_kv_pages;
    uint32_t evicted_expert_pages;
    uint32_t paused_kv_pages;      /* Evicted KV pages tagged for host resume */
    uint64_t vram_bytes_copied;    /* Always 0 */
} br_repartition_stats_t;

typedef struct br_transfer_stats {
    uint32_t transferred_pages;
    uint32_t old_kv_quota;
    uint32_t old_expert_quota;
    uint32_t new_kv_quota;
    uint32_t new_expert_quota;
    uint64_t vram_bytes_copied;    /* Always 0 */
} br_transfer_stats_t;

typedef struct br_invariant_report {
    uint32_t total_pages;
    uint32_t kv_quota;
    uint32_t expert_quota;
    uint32_t kv_pages;
    uint32_t expert_pages;
    uint32_t free_pages;
    uint32_t kv_pinned_pages;
    uint32_t expert_pinned_pages;
    uint32_t active_ranges;
    uint32_t nonzero_map_offsets;  /* Must be 0 (Trap #2) */
    uint32_t duplicate_mappings;   /* Must be 0 */
    uint32_t overlapping_ranges;   /* Must be 0 */
    uint64_t vram_bytes_copied;    /* Must be 0 */
} br_invariant_report_t;

typedef struct br_teardown_report {
    uint32_t total_pages;
    uint32_t free_pages_conserved;
    uint32_t leaked_kv_pages;
    uint32_t leaked_expert_pages;
    uint32_t leaked_pinned_pages;
    uint32_t leaked_active_ranges;
    uint64_t total_zero_copy_remaps;
    uint64_t total_vram_bytes_copied;
} br_teardown_report_t;

br_status_t br_pool_init(br_pool_t *pool,
                         const br_pool_cfg_t *cfg,
                         const br_pool_buffers_t *bufs);

/* Allocate `page_count` scattered standalone paged slots in `arena`.
 * Zero external fragmentation: guaranteed to succeed whenever
 * arena_pages + page_count <= arena_quota. */
br_status_t br_pool_alloc_pages(br_pool_t *pool,
                                br_arena_t arena,
                                uint32_t page_count,
                                uint32_t owner_id,
                                int pinned,
                                uint32_t *out_va_indices,
                                uint64_t *out_generations);

br_status_t br_pool_free_page(br_pool_t *pool,
                              br_arena_t arena,
                              uint32_t va_page_idx,
                              uint64_t expected_gen);

br_status_t br_pool_set_page_pinned(br_pool_t *pool,
                                    br_arena_t arena,
                                    uint32_t va_page_idx,
                                    uint64_t expected_gen,
                                    int pinned);

br_status_t br_pool_touch_page(br_pool_t *pool,
                               br_arena_t arena,
                               uint32_t va_page_idx,
                               uint64_t expected_gen);

/* Allocate a contiguous logical VA range backed by arbitrary scattered
 * physical slabs (zero physical fragmentation, zero copy). */
br_status_t br_pool_alloc_range(br_pool_t *pool,
                                br_arena_t arena,
                                uint32_t page_count,
                                uint32_t owner_id,
                                int pinned,
                                br_range_handle_t *out_handle);

/* Map an explicit caller-selected VA span; fails closed with BR_ERR_VA_OVERLAP
 * if any slot overlaps an existing mapping or active range. */
br_status_t br_pool_map_explicit_range(br_pool_t *pool,
                                       br_arena_t arena,
                                       uint32_t va_start,
                                       uint32_t page_count,
                                       uint32_t owner_id,
                                       int pinned,
                                       br_range_handle_t *out_handle);

br_status_t br_pool_set_range_pinned(br_pool_t *pool,
                                     const br_range_handle_t *handle,
                                     int pinned);

br_status_t br_pool_free_range(br_pool_t *pool,
                               const br_range_handle_t *handle);

/* Atomic 2-phase quota resize (fail-closed: leaves pool untouched on error). */
br_status_t br_pool_repartition(br_pool_t *pool,
                                uint32_t new_kv_quota,
                                uint32_t new_expert_quota,
                                int allow_evict,
                                br_repartition_stats_t *out_stats);

/* Directly repurpose `count` unpinned physical slabs from `src_arena` to
 * `dst_arena` with zero copy, preserving phys_id and map_offset_bytes == 0.
 * Atomically shifts quotas when needed; fails closed leaving state intact. */
br_status_t br_pool_transfer_zero_copy(br_pool_t *pool,
                                       br_arena_t src_arena,
                                       br_arena_t dst_arena,
                                       uint32_t count,
                                       uint32_t dst_owner_id,
                                       uint32_t *out_phys_ids,
                                       uint32_t *out_dst_va_indices,
                                       uint64_t *out_dst_generations,
                                       br_transfer_stats_t *out_stats);

/* Full O(total_pages + range_cap^2) invariant check using caller scratch
 * `seen_scratch` (length >= total_pages; zero heap). */
br_status_t br_pool_verify_invariants(const br_pool_t *pool,
                                      uint8_t *seen_scratch,
                                      size_t seen_cap,
                                      br_invariant_report_t *out_report);

/* Deterministic FNV-1a64 digest of full pool state (for atomicity proofs). */
uint64_t br_pool_state_digest(const br_pool_t *pool);

/* Fail-closed leak check & teardown. Returns BR_ERR_LEAK_DETECTED if any page
 * or range remains allocated or pinned (leaving pool intact for recovery). */
br_status_t br_pool_teardown(br_pool_t *pool,
                             uint8_t *seen_scratch,
                             size_t seen_cap,
                             br_teardown_report_t *out_report);

/* -------------------------------------------------------------------------- */
/* Part 1b: BigRabbit 2-Parameter Right-Sized MoE Batching Policy             */
/*                                                                            */
/* [MODEL_ASSUMPTION]: Concrete closed-form 2-parameter formula below is an   */
/* offline simulator model (the paper reports a 2-parameter expert-miss model */
/* + online learner, not printed verbatim in our local summary):              */
/*   U(B)        = E * (1 - (1 - k/E)^B)            (distinct routed experts) */
/*   kv_need     = ceil(B * kv_pages_per_tok * ctx)                           */
/*   expert_res  = total_pages - kv_need            (dynamic VMM pool split)  */
/*   cold(B,ctx) = clamp(1 - expert_res / total_expert_pages, 0, 1)           */
/*   M(B,ctx)    = cold(B,ctx) * U(B)               (expected cold misses)    */
/*   T_step      = beta_step + alpha_miss * M(B,ctx)                          */
/*   TPS(B,ctx)  = B / T_step                                                 */
/* Learned online via closed-form 2x2 forgetting RLS over (alpha_miss, beta). */
/* -------------------------------------------------------------------------- */

typedef struct br_moe_model_cfg {
    uint32_t total_pages;        /* Unified VRAM pool pages [MODEL_ASSUMPTION] */
    uint32_t min_expert_pages;   /* Pinned minimum expert floor [MODEL_ASSUMPTION] */
    uint32_t total_expert_pages; /* Pages for 100% of routed experts [MODEL_ASSUMPTION] */
    uint32_t num_experts;        /* Total routed experts E [MODEL_ASSUMPTION] */
    uint32_t active_experts;     /* Routed experts per token k [MODEL_ASSUMPTION] */
    uint32_t max_batch;          /* Search cap [MODEL_ASSUMPTION] */
    double kv_pages_per_token;   /* KV pages per token across layers [MODEL_ASSUMPTION] */
} br_moe_model_cfg_t;

typedef struct br_moe_policy {
    int initialized;
    br_moe_model_cfg_t cfg;
    double alpha_miss;     /* Learned param #1: ms per expected cold expert miss */
    double beta_step;      /* Learned param #2: base per-step ms */
    double lambda_forget;  /* RLS forgetting factor in (0, 1] */
    double p00;            /* Symmetric 2x2 inverse covariance matrix entries */
    double p01;
    double p11;
    uint64_t updates;
} br_moe_policy_t;

typedef struct br_batch_rec {
    uint32_t best_batch;
    uint32_t max_feasible_batch;
    uint32_t best_kv_quota;
    uint32_t best_expert_quota;
    double best_step_ms;
    double best_tps;             /* tokens/sec across batch (1000 * B / T_ms) */
    double serial_tps;           /* B = 1 */
    double max_batch_tps;        /* B = max_feasible_batch (naive continuous) */
    double best_cold_frac;
    double best_expected_misses;
} br_batch_rec_t;

br_status_t br_moe_policy_init(br_moe_policy_t *pol,
                               const br_moe_model_cfg_t *cfg,
                               double init_alpha_miss,
                               double init_beta_step,
                               double lambda_forget,
                               double init_cov_diag);

double br_moe_expected_unique_experts(uint32_t num_experts,
                                      uint32_t active_experts,
                                      uint32_t batch_size);

br_status_t br_moe_predict_step_ms(const br_moe_policy_t *pol,
                                   uint32_t batch_size,
                                   uint32_t ctx_tokens,
                                   uint32_t *out_kv_pages,
                                   uint32_t *out_expert_pages,
                                   double *out_cold_frac,
                                   double *out_expected_misses,
                                   double *out_step_ms);

br_status_t br_moe_predict_static_split(const br_moe_policy_t *pol,
                                        uint32_t static_kv_quota,
                                        uint32_t static_expert_quota,
                                        uint32_t ctx_tokens,
                                        uint32_t max_demand_batch,
                                        br_batch_rec_t *out_rec);

br_status_t br_moe_choose_optimal_batch(const br_moe_policy_t *pol,
                                        uint32_t ctx_tokens,
                                        uint32_t max_demand_batch,
                                        br_batch_rec_t *out_rec);

br_status_t br_moe_policy_update(br_moe_policy_t *pol,
                                 uint32_t batch_size,
                                 uint32_t ctx_tokens,
                                 double observed_step_ms);

/* -------------------------------------------------------------------------- */
/* Part 2: Coda Lossless Sparse-Draft / Full-Verify Hierarchical KV Offload   */
/* -------------------------------------------------------------------------- */

typedef enum coda_status {
    CODA_OK = 0,
    CODA_ERR_INVALID_ARG,
    CODA_ERR_UNINITIALIZED,
    CODA_ERR_OVERFLOW,
    CODA_ERR_INVALID_HYBRID_LAYOUT,
    CODA_ERR_GDN_EVICT_FORBIDDEN,
    CODA_ERR_UNALIGNED_GDN_SEGMENT,
    CODA_ERR_SWA_RING_PINNED,
    CODA_ERR_SLAB_FULL,
    CODA_ERR_SLOT_TABLE_FULL,
    CODA_ERR_PAGE_NOT_FOUND,
    CODA_ERR_PAGE_NOT_OFFLOADED,
    CODA_ERR_TRUNCATED_PAGE,
    CODA_ERR_INTEGRITY_MISMATCH,
    CODA_ERR_ABA_MISMATCH,
    CODA_ERR_SCRATCH_TOO_SMALL,
    CODA_ERR_NON_FINITE,
    CODA_ERR_GDN_STATE_CORRUPTED
} coda_status_t;

const char *coda_status_str(coda_status_t st);

typedef enum coda_dtype {
    CODA_DTYPE_FP32 = 1,
    CODA_DTYPE_FP64 = 2
} coda_dtype_t;

typedef enum coda_layer_kind {
    CODA_LAYER_GDN = 1,
    CODA_LAYER_SWA = 2,
    CODA_LAYER_FULL_ATTN = 3
} coda_layer_kind_t;

typedef enum coda_page_loc {
    CODA_LOC_VRAM = 1,
    CODA_LOC_HOST = 2,
    CODA_LOC_BOTH = 3 /* Offloaded to host AND mirrored in VRAM sparse subset */
} coda_page_loc_t;

typedef struct coda_model_cfg {
    uint32_t num_layers;        /* Must be multiple of (gdn_per_block + fa_per_block) */
    uint32_t gdn_per_block;     /* 3 for hybrid 3:1 GDN */
    uint32_t fa_per_block;      /* 1 for hybrid 3:1 GDN */
    uint32_t swa_window_pages;  /* Active trailing ring pages kept pinned (0 = none) */
    uint32_t tokens_per_page;   /* Small logical draft page size [MODEL_ASSUMPTION] */
    uint32_t pages_per_dma_seg; /* Large DMA segment alignment [MODEL_ASSUMPTION] */
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint8_t dtype;              /* CODA_DTYPE_FP32 or CODA_DTYPE_FP64 */
    uint8_t use_swa_for_fa;     /* 0 = FULL_ATTN, 1 = SWA (active ring pinned) */
    uint16_t pad;
} coda_model_cfg_t;

typedef struct coda_gdn_state_entry {
    uint32_t seq_id;
    uint32_t layer_idx;
    uint32_t segment_idx;
    uint32_t active;
    const void *state_ptr;      /* On-device FP32/FP64 state; never quantized/evicted */
    size_t state_bytes;
    uint64_t state_fnv1a;
} coda_gdn_state_entry_t;

typedef struct coda_host_slot {
    uint64_t magic;             /* CODA_KV_SLOT_MAGIC */
    uint32_t seq_id;
    uint32_t layer_idx;
    uint32_t segment_idx;       /* Hybrid 3:1 macro-block index */
    uint32_t page_idx;          /* Logical KV page index within layer */
    uint32_t token_count;       /* Valid tokens in [1, tokens_per_page] */
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t payload_bytes;     /* Actual stored payload bytes */
    uint32_t expected_payload_bytes;
    uint64_t generation;        /* Strictly monotonic ABA guard */
    uint64_t payload_offset;    /* Offset inside host_slab */
    uint64_t fnv1a_digest;      /* FNV-1a64 over canonical LE meta + payload */
    uint8_t dtype;              /* coda_dtype_t */
    uint8_t active;
    uint16_t pad;
} coda_host_slot_t;

typedef struct coda_page_entry {
    uint32_t seq_id;
    uint32_t layer_idx;
    uint32_t segment_idx;
    uint32_t dma_seg_idx;
    uint32_t page_idx;
    uint32_t token_count;
    uint64_t generation;
    uint64_t host_slot_idx;     /* CODA_INVALID_SLOT if VRAM-only */
    const void *vram_k;         /* NULL if evicted from VRAM */
    const void *vram_v;         /* NULL if evicted from VRAM */
    uint8_t location;           /* coda_page_loc_t */
    uint8_t pinned_in_vram;
    uint8_t layer_kind;         /* coda_layer_kind_t */
    uint8_t active;
} coda_page_entry_t;

typedef struct coda_store_buffers {
    uint8_t *host_slab;
    size_t host_slab_bytes;
    coda_host_slot_t *slots;
    size_t slot_cap;
    coda_page_entry_t *pages;
    size_t page_cap;
    coda_gdn_state_entry_t *gdn_states;
    size_t gdn_state_cap;
} coda_store_buffers_t;

typedef struct coda_store {
    uint64_t magic;
    int initialized;
    coda_model_cfg_t cfg;
    coda_store_buffers_t bufs;
    size_t host_slab_used;
    size_t slot_count;
    size_t page_count;
    size_t gdn_state_count;
    uint64_t next_generation;
    uint64_t total_offloaded_pages;
    uint64_t total_offloaded_segments;
    uint64_t total_h2d_fetched_pages;
    uint64_t total_h2d_fetched_bytes;
    uint64_t total_integrity_failures;
    uint64_t total_aba_failures;
    uint64_t total_rollbacks;
} coda_store_t;

typedef struct coda_offload_stats {
    uint32_t segment_idx;
    uint32_t dma_seg_start;
    uint32_t pages_offloaded;
    uint32_t pages_evicted_from_vram;
    uint64_t bytes_written_to_host;
} coda_offload_stats_t;

typedef struct coda_draft_stats {
    uint32_t total_pages;
    uint32_t draft_k_pages;
    uint32_t vram_hit_pages;
    uint32_t host_fetch_pages;
    uint64_t h2d_bytes_saved;
    uint64_t h2d_bytes_read;
} coda_draft_stats_t;

typedef struct coda_verify_stats {
    uint32_t total_pages;
    uint32_t vram_reused_pages;
    uint32_t host_fetched_pages;
    uint32_t host_verified_pages;
    uint64_t h2d_bytes_transferred;
    int gdn_states_intact;
    int rolled_back;
    coda_status_t fail_reason;
} coda_verify_stats_t;

/* Canonical hybrid 3:1 layer classifier: [GDN, GDN, GDN, FA]. */
coda_layer_kind_t coda_layer_kind_3to1(uint32_t layer_idx);

/* Compute canonical payload size (K + V contiguous) in bytes, overflow-safe. */
coda_status_t coda_page_payload_bytes(const coda_model_cfg_t *cfg,
                                      uint32_t token_count,
                                      size_t *out_bytes);

/* Compute canonical FNV-1a64 digest over serialized LE metadata + payload. */
uint64_t coda_compute_slot_digest(const coda_host_slot_t *slot,
                                  const uint8_t *payload,
                                  size_t payload_len);

coda_status_t coda_store_init(coda_store_t *store,
                              const coda_model_cfg_t *cfg,
                              const coda_store_buffers_t *bufs);

/* Register an on-device GDN recurrent state block (must be CODA_LAYER_GDN).
 * Protected from eviction/partial offload and integrity-checked on verify. */
coda_status_t coda_register_gdn_state(coda_store_t *store,
                                      uint32_t seq_id,
                                      uint32_t layer_idx,
                                      const void *state_ptr,
                                      size_t state_bytes,
                                      uint64_t *out_digest);

coda_status_t coda_verify_gdn_states_intact(const coda_store_t *store);

/* Register a logical KV page residing in VRAM.
 * Refuses CODA_LAYER_GDN (GDN states use coda_register_gdn_state). */
coda_status_t coda_register_vram_page(coda_store_t *store,
                                      uint32_t seq_id,
                                      uint32_t layer_idx,
                                      uint32_t page_idx,
                                      uint32_t token_count,
                                      const void *vram_k,
                                      const void *vram_v,
                                      int pinned_in_vram);

/* Offload a DMA-segment-aligned span [page_start, page_start + page_count)
 * of a non-GDN layer to the host-RAM slab with FNV-1a64 + ABA metadata.
 * Fails closed on GDN layers, unaligned/partial segments, SWA active ring,
 * pinned pages, or insufficient slab/slot capacity (state untouched). */
coda_status_t coda_offload_dma_segment(coda_store_t *store,
                                       uint32_t seq_id,
                                       uint32_t layer_idx,
                                       uint32_t page_start,
                                       uint32_t page_count,
                                       int evict_from_vram,
                                       coda_offload_stats_t *out_stats);

/* Fetch & verify a single offloaded host page with truncation/FNV-1a64/ABA
 * checks. Pass `wire_bytes_received` to simulate truncated DMA reads.
 * Destination buffers are untouched on any error. */
coda_status_t coda_fetch_page_verified(coda_store_t *store,
                                       uint32_t seq_id,
                                       uint32_t layer_idx,
                                       uint32_t page_idx,
                                       size_t wire_bytes_received,
                                       void *dst_k,
                                       void *dst_v,
                                       size_t dst_half_bytes);

/* Un-offloaded canonical full attention oracle over caller K/V page arrays
 * (page_idx = 0..num_pages-1). Uses strict dtype arithmetic (FP32 or FP64). */
coda_status_t coda_attention_reference(const coda_model_cfg_t *cfg,
                                       uint32_t num_pages,
                                       const uint32_t *token_counts,
                                       const void *const *k_pages,
                                       const void *const *v_pages,
                                       const void *query,
                                       void *out_attn,
                                       void *scratch_scores,
                                       size_t scratch_score_elems);

/* Sparse-draft block selection (top-k importance proxy, [MODEL_ASSUMPTION])
 * and approximate draft attention over the selected resident subset. */
coda_status_t coda_sparse_draft_select_and_attn(
    const coda_store_t *store,
    uint32_t seq_id,
    uint32_t layer_idx,
    uint32_t num_pages,
    uint32_t draft_k,
    int keep_sink_page0,
    int keep_recent_page,
    const void *query,
    uint32_t *out_selected_pages,
    void *out_draft_attn,
    void *scratch_scores,
    size_t scratch_score_elems,
    void *scratch_k_page,
    void *scratch_v_page,
    size_t scratch_page_half_bytes,
    coda_draft_stats_t *out_stats);

/* Full-verify pass: reuses VRAM-resident pages (including any draft-subset
 * mirrors), fetches & verifies every offloaded page from host RAM with
 * FNV-1a64 + truncation + ABA + GDN-state integrity checks, merges into
 * canonical page order 0..num_pages-1, and executes exact canonical attention
 * into staging before committing to `out_attn`.
 * On ANY error, `out_attn` is left 100% untouched and rolled_back = 1. */
typedef struct coda_verify_scratch {
    void *merged_k_buf;      /* Space for num_pages * max_page_half_bytes */
    void *merged_v_buf;      /* Space for num_pages * max_page_half_bytes */
    size_t max_page_half_bytes;
    void *score_buf;         /* Space for total_tokens doubles (or floats) */
    size_t score_cap_elems;
    void *attn_stage_buf;    /* Space for num_kv_heads * head_dim elems */
    size_t attn_stage_bytes;
} coda_verify_scratch_t;

coda_status_t coda_full_verify_attention(coda_store_t *store,
                                         uint32_t seq_id,
                                         uint32_t layer_idx,
                                         uint32_t num_pages,
                                         const void *query,
                                         const coda_verify_scratch_t *scratch,
                                         void *out_attn,
                                         coda_verify_stats_t *out_stats);

/* -------------------------------------------------------------------------- */
/* Part 2b: Coda Pillars 2 & 3 Analytical Bandwidth/Batch Scheduler Simulator   */
/* [MODEL_ASSUMPTION]: Pure synthetic roofline model (NOT paper H100/GH200    */
/* measurements and NOT Arcane Xe2 silicon receipts).                         */
/* -------------------------------------------------------------------------- */

typedef enum coda_sched_action {
    CODA_SCHED_DRAFT_BATCH   = 1,
    CODA_SCHED_VERIFY_BATCH  = 2,
    CODA_SCHED_MIXED_PREFETCH = 3
} coda_sched_action_t;

typedef struct coda_sim_cfg {
    double kv_total_bytes;         /* Full host-RAM KV bytes per verify pass */
    double sparse_vram_frac;       /* Fraction kept resident in VRAM for drafting */
    double draft_accept_tokens;    /* Mean tokens verified per H2D pass */
    double pcie_h2d_gbps;          /* Effective PCIe H2D GB/s */
    double draft_compute_ms;       /* Compute ms per draft token */
    double verify_compute_ms;      /* Compute ms per full-verify pass */
    double pipeline_overlap_frac;  /* [0, 1] fraction of H2D hidden by layer prefetch */
    double h2d_queue_util;         /* [0, 1] current H2D DMA queue saturation */
    uint32_t pending_draft_reqs;
    uint32_t pending_verify_reqs;
} coda_sim_cfg_t;

typedef struct coda_sim_result {
    double naive_h2d_bytes_per_tok;
    double coda_h2d_bytes_per_tok;
    double h2d_traffic_reduction_x;
    double naive_ms_per_tok;
    double coda_ms_per_tok;
    double sim_speedup_x;
    coda_sched_action_t action;
} coda_sim_result_t;

coda_status_t coda_simulate_step(const coda_sim_cfg_t *cfg,
                                 coda_sim_result_t *out);

#ifdef __cplusplus
}
#endif

#endif /* VMM_POOL_CODA_H */
