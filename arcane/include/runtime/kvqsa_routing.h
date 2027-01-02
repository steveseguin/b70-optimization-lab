/* SPDX-License-Identifier: MIT-0 */
/*
 * kvqsa_routing.h — Pure ISO C99 zero-heap reference oracle for Backlog K15:
 * KVQSA (arXiv:2612.38596v1, Dec 23–24, 2026) 128K–1M routing-head quantized
 * dot-product scoring & deterministic top-K sparse page selection.
 *
 * NOTE ON NAMING:
 *   The canonical academic method and paper is KVQSA (arXiv:2612.38596v1).
 *   There is NO "KVQSA-V3" paper; do not cite or name this oracle "KVQSA-V3".
 *
 * Distinct symbol namespace: `kvq_` / `KVQ_` (no collisions with `lkv_`,
 * `arc_kv_`, `arc_loom_`, `br_`, `coda_`, `hwr_`, or `ikc_`).
 *
 * Zero-heap & zero-libm contract:
 *   - No malloc/calloc/realloc/free anywhere in kvqsa_routing.c.
 *   - No libm calls (sqrt/fabs/round/isfinite implemented bit-level or exact
 *     fixed-iteration Newton-Raphson).
 *   - All scratch buffers are caller-provided slabs.
 *   - Fail-closed validation completes BEFORE writing any byte to destination
 *     buffers (guaranteed 0xA5 sentinel preservation on every error path).
 *
 * Verbatim paper references vs [MODEL_ASSUMPTION] markers are documented in
 * README.md and inline below.
 */
#ifndef KVQSA_ROUTING_H
#define KVQSA_ROUTING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Policy Bounds
 * ========================================================================= */
#define KVQ_MIN_CTX_LEN             131072u   /* 128K: strict lower gate for KVQSA */
#define KVQ_GPU_OPT_IN_MIN_CTX      1048576u  /* 1M: GPU-KV opt-in override floor */

/* Mandatory recent-window pin P_recent bounds [MODEL_ASSUMPTION policy]:
 * arXiv:2612.38596v1 evaluated benchmarks at P_recent = 0 and observed a
 * -3.03 pp (+0/-6) GPQA Diamond gap on ultra-long CoT traces (P90 = 19K).
 * K15 enforces P_recent in [2048, 4096] fail-closed. */
#define KVQ_P_RECENT_MIN_TOKENS     2048u
#define KVQ_P_RECENT_MAX_TOKENS     4096u
#define KVQ_P_RECENT_DEFAULT_TOKENS 2048u

/* Paper geometry (arXiv:2612.38596v1 Figure 1 & Section 3):
 *   - r = 4 incremental mean-pool block size
 *   - split-K guard when working block count exceeds 1,024 */
#define KVQ_POOL_FACTOR_R           4u
#define KVQ_SPLIT_K_BLOCK_THRESHOLD 1024u

/* Quantization & transform geometry */
#define KVQ_QUANT_BLOCK_SIZE        32u       /* ggml Q8_0 / Q4_0 block size */
#define KVQ_MAX_HEAD_DIM            1024u     /* power-of-2 cap for routing heads */
#define KVQ_MAX_FWHT_LEN            4096u     /* power-of-2 cap for FWHT/RHT */
#define KVQ_MAX_PAGES               16777216u /* 16M pages bound (overflow guard) */

/* =========================================================================
 * Fail-Closed Status Codes
 * ========================================================================= */
typedef enum kvq_status {
    KVQ_OK                      =   0,
    KVQ_ERR_INVALID_ARG         =  -1,
    KVQ_ERR_NULL_PTR            =  -2,
    KVQ_ERR_INVALID_P_RECENT    =  -3,
    KVQ_ERR_NOT_POW2            =  -4,
    KVQ_ERR_DIM_OUT_OF_RANGE    =  -5,
    KVQ_ERR_NON_FINITE          =  -6,
    KVQ_ERR_OVERFLOW            =  -7,
    KVQ_ERR_BUF_TOO_SMALL       =  -8,
    KVQ_ERR_K_OUT_OF_BOUNDS     =  -9,
    KVQ_ERR_STALE_GENERATION    = -10,
    KVQ_ERR_ABA_MISMATCH        = -11,
    KVQ_ERR_LAYER_MISMATCH      = -12,
    KVQ_ERR_SHAPE_MISMATCH      = -13,
    KVQ_ERR_BAD_SIGN            = -14,
    KVQ_ERR_GATE_DISABLED       = -15,
    KVQ_ERR_BAD_ORDER           = -16,
    KVQ_ERR_ALIAS_SCRATCH       = -17
} kvq_status_t;

const char *kvq_status_str(kvq_status_t status);

/* =========================================================================
 * Activation Gate (Strict: OFF at 32K single-slot; ON >=128K Host-KV or
 * explicit 1M GPU-KV opt-in, global full-attention layers only)
 * ========================================================================= */
typedef enum kvq_gate_reason {
    KVQ_GATE_OFF_CTX_BELOW_128K  = 0,
    KVQ_GATE_OFF_NON_GLOBAL      = 1,
    KVQ_GATE_OFF_NO_HOST_KV      = 2,
    KVQ_GATE_OFF_GPU_KV_BELOW_1M = 3,
    KVQ_GATE_ON_HOST_KV          = 4,
    KVQ_GATE_ON_GPU_KV_1M_OPT_IN = 5
} kvq_gate_reason_t;

const char *kvq_gate_reason_str(kvq_gate_reason_t reason);

typedef struct kvq_gate_cfg {
    uint32_t ctx_len;            /* active sequence/context length in tokens */
    uint32_t slot_count;         /* concurrent slots (>= 1) */
    uint32_t host_kv_active;     /* 1 if main global KV resides in Host RAM */
    uint32_t gpu_kv_1m_opt_in;   /* 1 for explicit opt-in override at >=1M GPU-KV */
    uint32_t is_swa_layer;       /* 1 if sliding-window attention layer (skip!) */
    uint32_t is_recurrent_layer; /* 1 if GDN/Mamba/SSM layer (skip!) */
    uint32_t p_recent_tokens;    /* mandatory pin in [2048, 4096] */
    uint32_t working_blocks;     /* optional candidate/working block count for split-K */
} kvq_gate_cfg_t;

typedef struct kvq_gate_decision {
    uint32_t          enabled;          /* 1 iff KVQSA is allowed to run */
    uint32_t          split_k_required; /* 1 iff working_blocks > 1024 */
    kvq_gate_reason_t reason;
} kvq_gate_decision_t;

kvq_status_t kvq_eval_gate(const kvq_gate_cfg_t *cfg,
                           kvq_gate_decision_t  *out_decision);

/* =========================================================================
 * IEEE-754 Binary16 / Scalar Helpers (Zero libm)
 * ========================================================================= */
uint16_t kvq_fp32_to_fp16(float f);
float    kvq_fp16_to_fp32(uint16_t h);
int      kvq_isfinite_f32(float f);
int      kvq_isfinite_f64(double d);
int      kvq_fp16_is_finite(uint16_t h);
double   kvq_sqrt_f64(double x);

/* =========================================================================
 * P_recent Pin Range Calculation
 * ========================================================================= */
typedef struct kvq_pin_range {
    uint32_t total_pages;
    uint32_t first_pinned_page; /* inclusive; pages [0, first_pinned_page) are older */
    uint32_t pinned_count;      /* total_pages - first_pinned_page */
    uint32_t older_count;       /* first_pinned_page */
} kvq_pin_range_t;

kvq_status_t kvq_compute_pin_range(uint32_t         ctx_len,
                                   uint32_t         page_size,
                                   uint32_t         p_recent_tokens,
                                   kvq_pin_range_t *out_range);

/* =========================================================================
 * Fast Walsh-Hadamard Transform (FWHT) & Randomized Hadamard Transform (RHT)
 * ========================================================================= */
typedef enum kvq_fwht_mode {
    KVQ_FWHT_UNNORM = 0, /* H_n * x                  (FWHT(FWHT(x)) / n == x) */
    KVQ_FWHT_ORTHO  = 1, /* (1 / sqrt(n)) * H_n * x  (involution, preserves dot) */
    KVQ_FWHT_INV_N  = 2  /* (1 / n) * H_n * x        (exact inverse of UNNORM) */
} kvq_fwht_mode_t;

/* Generates deterministic Rademacher signs in {-1, +1} via SplitMix64.
 * [MODEL_ASSUMPTION]: sign PRNG is a reference placeholder; production must
 * use the exact rotation sign vector paired with the checkpoint/kernel. */
kvq_status_t kvq_generate_rht_signs(uint64_t  seed,
                                    int8_t   *out_signs,
                                    size_t    n);

/* Pure FWHT in double precision. `scratch` must hold >= n doubles.
 * `src == dst` is permitted; `scratch` must NOT alias `src` or `dst`. */
kvq_status_t kvq_fwht_f64(const double    *src,
                          double          *dst,
                          size_t           n,
                          kvq_fwht_mode_t  mode,
                          double          *scratch,
                          size_t           scratch_elems);

/* Pure FWHT on float vectors (double internal butterfly, atomic commit). */
kvq_status_t kvq_fwht_f32(const float     *src,
                          float           *dst,
                          size_t           n,
                          kvq_fwht_mode_t  mode,
                          double          *scratch,
                          size_t           scratch_elems);

/* Orthonormal RHT: forward = (1/sqrt(n)) * H_n * diag(signs) * x
 *                  inverse = diag(signs) * (1/sqrt(n)) * H_n * y
 * If `rht_signs == NULL`, acts as pure orthonormal FWHT. */
kvq_status_t kvq_rht_forward_f32(const float  *src,
                                 const int8_t *rht_signs,
                                 float        *dst,
                                 size_t        n,
                                 double       *scratch,
                                 size_t        scratch_elems);

kvq_status_t kvq_rht_inverse_f32(const float  *src,
                                 const int8_t *rht_signs,
                                 float        *dst,
                                 size_t        n,
                                 double       *scratch,
                                 size_t        scratch_elems);

/* Incremental r = 4 block mean-pool + RMSNorm (arXiv:2612.38596v1 Figure 1).
 * Pools `count` raw keys (1 <= count <= 4) of dimension `head_dim`.
 * [MODEL_ASSUMPTION]: eps default is caller-supplied (e.g. 1e-6f). */
kvq_status_t kvq_pool_r4_rmsnorm_f32(const float *keys_raw,
                                     size_t       count,
                                     size_t       head_dim,
                                     float        eps,
                                     float       *out_pooled,
                                     double      *scratch,
                                     size_t       scratch_elems);

/* =========================================================================
 * ggml-Compatible Q8_0 (34 B) & Q4_0 (18 B) Block-32 Formats
 * ========================================================================= */
typedef struct kvq_block_q8_0 {
    uint16_t d_f16;                        /* FP16 block scale */
    int8_t   qs[KVQ_QUANT_BLOCK_SIZE];     /* signed int8 [-127..127] */
} kvq_block_q8_0_t;

typedef struct kvq_block_q4_0 {
    uint16_t d_f16;                        /* FP16 block scale (ggml signed_max / -8) */
    uint8_t  qs[KVQ_QUANT_BLOCK_SIZE / 2]; /* lo nibble=[0..15], hi nibble=[16..31], q+8 */
} kvq_block_q4_0_t;

/* ISO C99 compile-time layout assertions (no C11 _Static_assert). */
typedef char kvq_assert_q8_0_bytes[(sizeof(kvq_block_q8_0_t) == 34u) ? 1 : -1];
typedef char kvq_assert_q4_0_bytes[(sizeof(kvq_block_q4_0_t) == 18u) ? 1 : -1];

/* Helper to validate head_dim for quantized routing heads:
 * power-of-2, >= 32, <= KVQ_MAX_HEAD_DIM. */
kvq_status_t kvq_validate_quant_head_dim(size_t head_dim);

/* Q8_0 raw & Hadamard-rotated quantize / dequantize. */
kvq_status_t kvq_quantize_q8_0(const float      *src,
                               size_t            head_dim,
                               kvq_block_q8_0_t *dst_blocks,
                               size_t            dst_block_cap);

kvq_status_t kvq_quantize_q8_0_had(const float      *src,
                                   size_t            head_dim,
                                   const int8_t     *rht_signs,
                                   kvq_block_q8_0_t *dst_blocks,
                                   size_t            dst_block_cap,
                                   double           *scratch,
                                   size_t            scratch_elems);

kvq_status_t kvq_dequantize_q8_0(const kvq_block_q8_0_t *src_blocks,
                                 size_t                  head_dim,
                                 size_t                  src_block_count,
                                 float                  *dst,
                                 size_t                  dst_elem_cap);

kvq_status_t kvq_dequantize_q8_0_had(const kvq_block_q8_0_t *src_blocks,
                                     size_t                  head_dim,
                                     size_t                  src_block_count,
                                     const int8_t           *rht_signs,
                                     float                  *dst,
                                     size_t                  dst_elem_cap,
                                     double                 *scratch,
                                     size_t                  scratch_elems);

/* Q4_0 raw (for ablation vs rotated) & Hadamard-rotated quantize / dequantize. */
kvq_status_t kvq_quantize_q4_0_raw(const float      *src,
                                   size_t            head_dim,
                                   kvq_block_q4_0_t *dst_blocks,
                                   size_t            dst_block_cap);

kvq_status_t kvq_quantize_q4_0_had(const float      *src,
                                   size_t            head_dim,
                                   const int8_t     *rht_signs,
                                   kvq_block_q4_0_t *dst_blocks,
                                   size_t            dst_block_cap,
                                   double           *scratch,
                                   size_t            scratch_elems);

kvq_status_t kvq_dequantize_q4_0_raw(const kvq_block_q4_0_t *src_blocks,
                                     size_t                  head_dim,
                                     size_t                  src_block_count,
                                     float                  *dst,
                                     size_t                  dst_elem_cap);

kvq_status_t kvq_dequantize_q4_0_had(const kvq_block_q4_0_t *src_blocks,
                                     size_t                  head_dim,
                                     size_t                  src_block_count,
                                     const int8_t           *rht_signs,
                                     float                  *dst,
                                     size_t                  dst_elem_cap,
                                     double                 *scratch,
                                     size_t                  scratch_elems);

/* =========================================================================
 * Quantized Routing-Head Dot-Product & Multi-Head Page Scoring
 * ========================================================================= */
kvq_status_t kvq_dot_q8_0_q8_0(const kvq_block_q8_0_t *q_blocks,
                               const kvq_block_q8_0_t *k_blocks,
                               size_t                  head_dim,
                               size_t                  block_count,
                               float                  *out_dot);

kvq_status_t kvq_dot_f32_q8_0(const float            *q_vec,
                              const kvq_block_q8_0_t *k_blocks,
                              size_t                  head_dim,
                              size_t                  block_count,
                              float                  *out_dot);

kvq_status_t kvq_dot_q4_0_q4_0(const kvq_block_q4_0_t *q_blocks,
                               const kvq_block_q4_0_t *k_blocks,
                               size_t                  head_dim,
                               size_t                  block_count,
                               float                  *out_dot);

kvq_status_t kvq_dot_f32_q4_0(const float            *q_vec,
                              const kvq_block_q4_0_t *k_blocks,
                              size_t                  head_dim,
                              size_t                  block_count,
                              float                  *out_dot);

/* Multi-head MQA/GQA page scorers.
 * Keys layout: [num_pages, num_kv_heads, head_dim / 32] blocks.
 * Query layout: [num_q_heads, head_dim / 32] blocks (requires num_q_heads % num_kv_heads == 0).
 * [MODEL_ASSUMPTION]: When `use_relu != 0`, per-page score aggregates
 *   score[p] = sum_{h=0..H_q-1} max(0, dot(q_h, k_{p, h/g}) * inv_sqrt_d).
 * When `use_relu == 0`, aggregates raw unclipped sum(dot * inv_sqrt_d). */
kvq_status_t kvq_score_pages_q8_0(const kvq_block_q8_0_t *q_heads,
                                  size_t                  num_q_heads,
                                  const kvq_block_q8_0_t *k_pages,
                                  size_t                  num_pages,
                                  size_t                  num_kv_heads,
                                  size_t                  head_dim,
                                  int                     use_relu,
                                  float                  *out_scores,
                                  size_t                  out_scores_cap);

kvq_status_t kvq_score_pages_q4_0(const kvq_block_q4_0_t *q_heads,
                                  size_t                  num_q_heads,
                                  const kvq_block_q4_0_t *k_pages,
                                  size_t                  num_pages,
                                  size_t                  num_kv_heads,
                                  size_t                  head_dim,
                                  int                     use_relu,
                                  float                  *out_scores,
                                  size_t                  out_scores_cap);

/* =========================================================================
 * ABA / Generation Tag & Deterministic Top-K Sparse Page Selector
 * ========================================================================= */
typedef struct kvq_index_tag {
    uint64_t generation;      /* monotonic KV-index generation */
    uint32_t aba_tag;         /* slot reuse / ABA epoch tag */
    uint32_t layer_id;        /* global attention layer index */
    uint32_t ctx_len;         /* total tokens in context */
    uint32_t page_size;       /* tokens per page (must be > 0) */
    uint32_t num_pages;       /* must equal ceil(ctx_len / page_size) */
    uint32_t p_recent_tokens; /* mandatory pin in [2048, 4096] */
} kvq_index_tag_t;

typedef enum kvq_select_order {
    KVQ_ORDER_ASC_PAGE_ID            = 0, /* coalesced DMA order (older asc, pinned asc) */
    KVQ_ORDER_SCORE_DESC_THEN_PINNED = 1  /* older by (score desc, id asc), pinned asc */
} kvq_select_order_t;

typedef struct kvq_select_meta {
    uint32_t total_selected;    /* older_selected + pinned_count */
    uint32_t older_selected;    /* equals k_older on success */
    uint32_t pinned_count;      /* pinned tail pages retained unconditionally */
    uint32_t first_pinned_page; /* inclusive boundary of pinned tail */
    uint32_t split_k_required;  /* 1 iff total_selected > 1024 */
} kvq_select_meta_t;

/* Deterministic, zero-heap, zero-UB top-K selector.
 * - Rejects stale generation, ABA mismatch, layer mismatch, shape mismatch,
 *   page_size == 0, p_recent outside [2048, 4096], k_older > older_count,
 *   any NaN/Inf in scores[0..num_pages-1], or truncated output/scratch buffers.
 * - Tie-breaks strictly by ascending page_id using a total-order IEEE-754
 *   integer bijection (canonicalizing -0.0f == +0.0f).
 * - Unconditionally retains all pinned P_recent tail pages regardless of score.
 * - `out_scores` may be NULL if caller only needs `out_page_ids`.
 * - `scratch_ids` must hold >= k_older entries (may be NULL iff k_older == 0). */
kvq_status_t kvq_select_topk_pages(const kvq_index_tag_t *table_tag,
                                   const kvq_index_tag_t *expected_tag,
                                   const float           *scores,
                                   size_t                 scores_count,
                                   uint32_t               k_older,
                                   kvq_select_order_t     order,
                                   uint32_t              *out_page_ids,
                                   size_t                 out_page_ids_cap,
                                   float                 *out_scores,
                                   size_t                 out_scores_cap,
                                   kvq_select_meta_t     *out_meta,
                                   uint32_t              *scratch_ids,
                                   size_t                 scratch_cap);

/* End-to-end gated entry point: evaluates strict activation gate FIRST
 * (returning KVQ_ERR_GATE_DISABLED at 32K single-slot or without Host-KV /
 * 1M GPU-KV opt-in, leaving outputs untouched), then runs top-K selection. */
kvq_status_t kvq_run_gated_topk(const kvq_gate_cfg_t  *gate_cfg,
                                const kvq_index_tag_t *table_tag,
                                const kvq_index_tag_t *expected_tag,
                                const float           *scores,
                                size_t                 scores_count,
                                uint32_t               k_older,
                                kvq_select_order_t     order,
                                kvq_gate_decision_t   *out_decision,
                                uint32_t              *out_page_ids,
                                size_t                 out_page_ids_cap,
                                float                 *out_scores,
                                size_t                 out_scores_cap,
                                kvq_select_meta_t     *out_meta,
                                uint32_t              *scratch_ids,
                                size_t                 scratch_cap);

#ifdef __cplusplus
}
#endif

#endif /* KVQSA_ROUTING_H */
