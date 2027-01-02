/*
 * SPDX-License-Identifier: MIT-0
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is furnished to do
 * so.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * -----------------------------------------------------------------------------
 * ikc_flagship_ops.h — IKC v2 Flagship Operator Blueprints (BACKLOG I6)
 * -----------------------------------------------------------------------------
 * Pure freestanding ISO C99, ZERO heap allocation, ZERO libc/libm dependencies.
 * Only freestanding C99 headers are included (<limits.h>, <stdbool.h>,
 * <stddef.h>, <stdint.h>).
 *
 * Operators covered:
 *   1. IKC-GDN            : Causal conv1d+SiLU, L2-norm Q/K, chunkwise WY
 *                           prefill, sequential M=1 recurrence, exact state
 *                           snapshot/restore tree-rollback, and GGUF V-head
 *                           128-block grouped<->tiled permutation contract
 *                           (targets vllm#53480, llama.cpp#24168).
 *   2. IKC-MLA            : Absorbed vs materialized KV attention FP64
 *                           equivalence, block-4 top-512 sparse index
 *                           selection contract, and paged KV poisoned
 *                           tail-page sentinel guard (targets FlashInfer#6741,
 *                           #6860, #6861).
 *   3. IKC-GEMMA4-SWA-PLE : Hybrid SWA (head_dim=256, standard RoPE) & Global
 *                           (head_dim=512, proportional RoPE) checkpoint
 *                           save/restore, shared_kv_src_layer validation, plus
 *                           PLE 1/sqrt(d) gating reference with clean
 *                           is_ple_host_mapped metadata flag (targets
 *                           llama.cpp#21769, #22527, #21468, mlx-lm#1123).
 *   4. IKC-LORA-GGUF      : Shared-input LoRA merge (W*x + (alpha/r)*B*(A*x))
 *                           vs separate path equivalence, F32 & GGML Q4_K base
 *                           weights, multi-LoRA heterogeneous batch, and
 *                           explicit preserve_flash_attn == 1 contract flag
 *                           (targets ik_llama.cpp#2867).
 *   5. IKC-LOOPED-CDB     : Looped-depth gated residual recurrence sequential
 *                           vs compact-delta / checkpoint-batched (CDB) exact
 *                           bit-for-bit equivalence (max|h_seq - h_cdb| == 0.0)
 *                           plus cross-loop KV/sparse-index reuse checks.
 *
 * Numerical & Honesty Policy:
 *   - Explicit FP64 reference math using freestanding IEEE-754 helpers
 *     (ikc_fop_sqrt_f64, ikc_fop_exp_f64, ikc_fop_ln_f64, ikc_fop_sin_f64,
 *     ikc_fop_cos_f64) and explicit non-FMA mac (ikc_fop_mac_f64).
 *   - Fail-closed validation on NULL pointers, NaN/+Inf/-Inf, overflow,
 *     misalignment, out-of-bounds indices, invalid metadata flags, and
 *     insufficient caller-owned scratch/output buffers.
 *   - Caller output buffers are never mutated on validation errors.
 *   - [MODEL_ASSUMPTION]: Synthetic test dimensions, tolerance envelopes, and
 *     reference activation details explicitly tagged [MODEL_ASSUMPTION] are
 *     blueprint defaults, NOT vendor silicon measurements.
 */

#ifndef IKC_FLAGSHIP_OPS_H
#define IKC_FLAGSHIP_OPS_H

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C99-compatible compile-time assertion */
#define IKC_FOP_STATIC_ASSERT(cond, name) \
    typedef char ikc_fop_sa_##name[(cond) ? 1 : -1]

/* =========================================================================
 * Common Constants, Poison Sentinel & Status Codes
 * ========================================================================= */

#define IKC_FOP_API_VERSION_MAJOR 2u
#define IKC_FOP_API_VERSION_MINOR 0u

/* Quiet-NaN guard sentinel matching IKC v2 specification */
#define IKC_FOP_POISON_U32 0x7FC01234u
#define IKC_FOP_DIRTY_U32  0xA5A55A5Au

/* .ikcvec v2 binary container constants */
#define IKC_FOP_VEC_MAGIC_BYTES 8u
#define IKC_FOP_VEC_VERSION     2u
#define IKC_FOP_VEC_ENDIAN_TAG  0x01020304u
#define IKC_FOP_VEC_HDR_BYTES   64u
#define IKC_FOP_VEC_CASE_BYTES  64u
#define IKC_FOP_VEC_ALIGN_BYTES 64u

/* Canonical IKC v2 pack_id assignments (1..6 match spec_ikc_v2; 7..8 extend I6) */
#define IKC_FOP_PACK_GDN        4u
#define IKC_FOP_PACK_GEMMA4     5u
#define IKC_FOP_PACK_LORA       6u
#define IKC_FOP_PACK_MLA        7u
#define IKC_FOP_PACK_LOOPED_CDB 8u

/* Header & case flags */
#define IKC_FOP_VEC_FLAG_HAS_SPARSE_INT  (1u << 0)
#define IKC_FOP_VEC_FLAG_HAS_NEG_CONTROL (1u << 1)

#define IKC_FOP_CASE_FLAG_ODD_SHAPE    (1u << 0)
#define IKC_FOP_CASE_FLAG_NAN_PADDING  (1u << 1)
#define IKC_FOP_CASE_FLAG_SPARSE_EXACT (1u << 2)
#define IKC_FOP_CASE_FLAG_NO_FMA       (1u << 3)
#define IKC_FOP_CASE_FLAG_NEG_CONTROL  (1u << 4)

/* Operator IDs stored in .ikcvec case entries */
#define IKC_FOP_OP_GDN_STEP          5u
#define IKC_FOP_OP_GDN_CHUNK_WY      6u
#define IKC_FOP_OP_GDN_TREE_VERIFY   7u
#define IKC_FOP_OP_GEMMA4_SWA_ATTN   8u
#define IKC_FOP_OP_GEMMA4_PLE_INJECT 9u
#define IKC_FOP_OP_LORA_QUANT_FUSED  10u
#define IKC_FOP_OP_MLA_ABSORB_MAT    11u
#define IKC_FOP_OP_MLA_BLOCK4_TOPK   12u
#define IKC_FOP_OP_MLA_PAGED_GUARD   13u
#define IKC_FOP_OP_GDN_VHEAD_PERMUTE 14u
#define IKC_FOP_OP_GEMMA4_CKPT       15u
#define IKC_FOP_OP_LORA_SHARED_MERGE 16u
#define IKC_FOP_OP_LOOPED_CDB        17u

/* GGUF / Q4_K / MLA / Gemma 4 / LoRA / Loop constants */
#define IKC_FOP_GDN_VHEAD_BLOCK      128u
#define IKC_FOP_MLA_BLOCK_SIZE       4u
#define IKC_FOP_MLA_TOP_TOKENS_512   512u
#define IKC_FOP_MLA_TOP_BLOCKS_512   (IKC_FOP_MLA_TOP_TOKENS_512 / IKC_FOP_MLA_BLOCK_SIZE)
#define IKC_FOP_GEMMA4_HD_SWA        256u
#define IKC_FOP_GEMMA4_HD_GLOBAL     512u
#define IKC_FOP_GEMMA4_UNSHARED      0xFFFFFFFFu
#define IKC_FOP_LORA_NO_ADAPTER      0xFFFFFFFFu
#define IKC_FOP_LORA_MAX_SLICES      3u
#define IKC_FOP_LOOP_NO_REUSE        0xFFFFFFFFu
#define IKC_FOP_Q4K_SUPERBLOCK_ELEMS 256u
#define IKC_FOP_Q4K_SUPERBLOCK_BYTES 144u

typedef enum ikc_fop_status {
    IKC_FOP_OK                    = 0,
    IKC_FOP_ERR_NULL_PTR          = -1,
    IKC_FOP_ERR_INVALID_ARG       = -2,
    IKC_FOP_ERR_BAD_SHAPE         = -3,
    IKC_FOP_ERR_BAD_ALIGN         = -4,
    IKC_FOP_ERR_OVERFLOW          = -5,
    IKC_FOP_ERR_BUFFER_TOO_SMALL  = -6,
    IKC_FOP_ERR_NONFINITE         = -7,
    IKC_FOP_ERR_POISON_LEAK       = -8,
    IKC_FOP_ERR_OOB_INDEX         = -9,
    IKC_FOP_ERR_CRC_MISMATCH      = -10,
    IKC_FOP_ERR_TOLERANCE         = -11,
    IKC_FOP_ERR_CONTRACT_VIOLATION= -12,
    IKC_FOP_ERR_BAD_MAGIC         = -13,
    IKC_FOP_ERR_BAD_VERSION       = -14,
    IKC_FOP_ERR_BAD_DTYPE         = -15,
    IKC_FOP_ERR_CKPT_MISMATCH     = -16,
    IKC_FOP_ERR_ALIASING          = -17
} ikc_fop_status_t;

const char *ikc_fop_status_str(ikc_fop_status_t st);

/* =========================================================================
 * Verification Metrics & Freestanding Bit/Math Helpers
 * ========================================================================= */

typedef struct ikc_fop_cmp_metrics {
    double   max_abs;
    double   max_rel;
    double   rms_err;
    double   rms_ref;
    double   rel_rms;
    double   sqnr_db;
    uint64_t max_ulp;
    size_t   first_bad_idx; /* SIZE_MAX when all elements pass */
    uint32_t bad_count;
    uint8_t  bit_exact;     /* 1 iff every compared element matches bit-for-bit */
    uint8_t  passed;        /* 1 iff all configured tolerances satisfied */
} ikc_fop_cmp_metrics_t;

/* Explicit non-FMA multiply-accumulate helper (matches IKC_NO_FMA contract). */
double ikc_fop_mac_f64(double acc, double a, double b);

/* IEEE-754 bit inspection & freestanding FP64 elementary helpers (zero libm). */
uint64_t ikc_fop_f64_to_u64(double x);
double   ikc_fop_u64_to_f64(uint64_t u);
uint32_t ikc_fop_f32_to_u32(float x);
float    ikc_fop_u32_to_f32(uint32_t u);
int      ikc_fop_is_finite_f64(double x);
int      ikc_fop_is_finite_f32(float x);
int      ikc_fop_is_nan_f32(float x);
double   ikc_fop_fabs_f64(double x);
float    ikc_fop_fabs_f32(float x);
double   ikc_fop_sqrt_f64(double x);   /* 0-ULP IEEE-754 RNE bit-by-bit sqrt */
double   ikc_fop_exp_f64(double x);    /* Cody-Waite + deg-13 Taylor */
double   ikc_fop_ln_f64(double x);     /* atanh series, <2 ULP on finite >0 */
double   ikc_fop_sin_f64(double x);    /* range-reduced deg-15 Taylor */
double   ikc_fop_cos_f64(double x);    /* range-reduced deg-14 Taylor */
double   ikc_fop_sigmoid_f64(double x);/* overflow-safe sigmoid */
double   ikc_fop_silu_f64(double x);   /* overflow-safe x * sigmoid(x) */

/* CRC32C (Castagnoli, poly 0x82F63B78u). */
uint32_t ikc_fop_crc32c(uint32_t seed, const void *data, size_t bytes);

/* IEEE-754 binary16 decode/encode (RNE) for GGML Q4_K support. */
int      ikc_fop_fp16_is_finite(uint16_t h);
double   ikc_fop_fp16_to_f64(uint16_t h);
uint16_t ikc_fop_f32_to_fp16_rne(float f);

/* Freestanding comparison helpers (fail-closed on NaN/Inf/NULL/n==0). */
ikc_fop_status_t ikc_fop_compare_f64_vs_f64(const double *ref_f64,
                                            const double *cand_f64,
                                            size_t n,
                                            double max_abs_tol,
                                            double max_rel_rms_tol,
                                            ikc_fop_cmp_metrics_t *out_metrics);

ikc_fop_status_t ikc_fop_compare_exact_bit_f64(const double *ref_f64,
                                               const double *cand_f64,
                                               size_t n,
                                               ikc_fop_cmp_metrics_t *out_metrics);

ikc_fop_status_t ikc_fop_compare_f32_vs_f64(const double *ref_f64,
                                            const float *cand_f32,
                                            size_t n,
                                            uint64_t max_ulp_tol,
                                            double max_abs_tol,
                                            double max_rel_rms_tol,
                                            double min_sqnr_db,
                                            ikc_fop_cmp_metrics_t *out_metrics);

/* Output-buffer poison fill and guard verification (Oracle #3). */
void ikc_fop_poison_fill_u32(void *buf, size_t bytes, uint32_t sentinel_u32);
ikc_fop_status_t ikc_fop_poison_check_words(const uint32_t *words,
                                            size_t count,
                                            uint32_t sentinel_u32,
                                            size_t *out_corrupted_idx);

/* Helper: align check (returns 1 iff pointer is aligned to align_bytes). */
int ikc_fop_is_aligned(const void *ptr, size_t align_bytes);

/* =========================================================================
 * .ikcvec v2 Binary Container (64B Header + 64B Case TOC Entries)
 * =========================================================================
 * Little-endian wire encoding matching spec_ikc_v2_and_api_conformance.md.
 * Note: header_crc32c covers all 64 header bytes with bytes [28..32) zeroed
 * so payload_bytes, toc_offset, and reserved[16] are all integrity-protected.
 */

typedef struct ikc_fop_vec_hdr {
    char     magic[IKC_FOP_VEC_MAGIC_BYTES]; /* "IKCVEC2\0" */
    uint32_t version;                        /* 2 */
    uint32_t endian_tag;                     /* 0x01020304u */
    uint32_t pack_id;                        /* 4..8 */
    uint32_t num_cases;
    uint32_t flags;
    uint32_t header_crc32c;
    uint64_t payload_bytes;                  /* total file bytes - 64 */
    uint64_t toc_offset;                     /* byte offset of case table */
    uint8_t  reserved[16];                   /* must be all zeros */
} ikc_fop_vec_hdr_t;

typedef struct ikc_fop_vec_case {
    uint32_t case_id;
    uint32_t op;
    int32_t  expected_status;
    uint32_t shape_flags;
    uint64_t desc_offset;
    uint64_t input_offset;
    uint64_t input_bytes;
    uint64_t golden_f64_offset;
    uint64_t golden_f64_bytes;
    uint32_t golden_crc32c;
    uint32_t reserved;                       /* must be 0 */
} ikc_fop_vec_case_t;

IKC_FOP_STATIC_ASSERT(sizeof(ikc_fop_vec_hdr_t) == IKC_FOP_VEC_HDR_BYTES, vec_hdr_64);
IKC_FOP_STATIC_ASSERT(sizeof(ikc_fop_vec_case_t) == IKC_FOP_VEC_CASE_BYTES, vec_case_64);

/* Explicit little-endian encode/decode (zero unaligned casts, fail-closed). */
ikc_fop_status_t ikc_fop_vec_encode_hdr(const ikc_fop_vec_hdr_t *hdr,
                                        uint8_t out64[IKC_FOP_VEC_HDR_BYTES]);
ikc_fop_status_t ikc_fop_vec_encode_case(const ikc_fop_vec_case_t *entry,
                                         uint8_t out64[IKC_FOP_VEC_CASE_BYTES]);
ikc_fop_status_t ikc_fop_vec_parse_hdr(const uint8_t *blob,
                                       size_t blob_bytes,
                                       uint32_t expected_pack_id,
                                       ikc_fop_vec_hdr_t *out_hdr);
ikc_fop_status_t ikc_fop_vec_get_case(const uint8_t *blob,
                                      size_t blob_bytes,
                                      const ikc_fop_vec_hdr_t *hdr,
                                      uint32_t case_index,
                                      ikc_fop_vec_case_t *out_case);

/* Explicit little-endian scalar helpers for serialized .ikcvec descriptors. */
uint32_t ikc_fop_rd_u32_le(const uint8_t *p);
int32_t  ikc_fop_rd_i32_le(const uint8_t *p);
uint64_t ikc_fop_rd_u64_le(const uint8_t *p);
float    ikc_fop_rd_f32_le(const uint8_t *p);
double   ikc_fop_rd_f64_le(const uint8_t *p);
void     ikc_fop_wr_u32_le(uint8_t *p, uint32_t v);
void     ikc_fop_wr_i32_le(uint8_t *p, int32_t v);
void     ikc_fop_wr_u64_le(uint8_t *p, uint64_t v);
void     ikc_fop_wr_f32_le(uint8_t *p, float v);
void     ikc_fop_wr_f64_le(uint8_t *p, double v);

/* =========================================================================
 * Operator 1: IKC-GDN (Gated DeltaNet)
 * =========================================================================
 * Recurrence (Yang et al. Gated DeltaNet, decay-then-delta):
 *   S_dec = alpha_t * S_{t-1}
 *   delta = v_t - S_dec^T * k_t
 *   S_t   = S_dec + beta_t * outer(k_t, delta)
 *   o_t   = S_t^T * q_t
 * where:
 *   - Q, K L2-normalized per head with eps > 0: x / sqrt(sum(x^2) + eps)
 *     [MODEL_ASSUMPTION: eps added inside sqrt matching Qwen/FLA norm convention]
 *   - If apply_q_scale == 1, Q is additionally scaled by 1 / sqrt(head_dim_k).
 *   - If use_raw_gates == 1: alpha_t = exp(g_in[t, hv]) with g_in <= 0
 *     (fail-closed if g_in > 0 to prevent exponential state blowup), and
 *     beta_t = sigmoid(beta_in[t, hv]).
 *   - If use_raw_gates == 0: alpha_t = g_in[t, hv] in (0, 1],
 *     beta_t = beta_in[t, hv] in [0, 1].
 *   - V-head layout:
 *       G = num_v_heads / num_k_heads (must divide evenly).
 *       v_head_tiled == 0 (grouped): hv = hk * G + g   -> hk = hv / G
 *       v_head_tiled == 1 (tiled)  : hv = g * Hk + hk  -> hk = hv % Hk
 *   - S_state layout: [num_v_heads, head_dim_k, head_dim_v] strictly FP32/FP64.
 *     (Never quantize GDN S_state to INT4/NVFP4 per anti-pattern #19.)
 */

typedef struct ikc_fop_gdn_params {
    uint32_t seq_len;       /* T >= 1 */
    uint32_t num_k_heads;   /* Hk >= 1 */
    uint32_t num_v_heads;   /* Hv >= Hk, Hv % Hk == 0 */
    uint32_t head_dim_k;    /* Dk >= 1 (typically 128 in Qwen GDN) */
    uint32_t head_dim_v;    /* Dv >= 1 (typically 128 in Qwen GDN) */
    uint32_t conv_kernel;   /* 0 to skip conv1d; else 1..8 (typically 4) */
    uint32_t chunk_size;    /* 1 for step; 1..256 for chunkwise WY */
    double   eps;           /* L2 norm epsilon (> 0, e.g. 1e-6) */
    uint8_t  v_head_tiled;  /* 0=grouped, 1=tiled */
    uint8_t  use_raw_gates; /* 1: g_in=log_alpha<=0, b_in=logit; 0: pre-activated */
    uint8_t  apply_q_scale; /* 1: scale normalized Q by 1/sqrt(Dk) */
    uint8_t  reserved;      /* must be 0 */
} ikc_fop_gdn_params_t;

ikc_fop_status_t ikc_fop_gdn_validate(const ikc_fop_gdn_params_t *p);

/* Caller-owned scratch sizing in bytes (ZERO heap). */
ikc_fop_status_t ikc_fop_gdn_wy_scratch_bytes(const ikc_fop_gdn_params_t *p,
                                              size_t *out_bytes);
ikc_fop_status_t ikc_fop_gdn_tree_scratch_bytes(const ikc_fop_gdn_params_t *p,
                                                uint32_t tree_nodes,
                                                size_t *out_bytes);

/* Causal conv1d ring update + SiLU.
 * x: [seq_len, channels], conv_w: [channels, conv_kernel],
 * conv_bias_opt: [channels] or NULL, io_conv_state: [channels, conv_kernel-1]
 * (NULL allowed when conv_kernel == 1), out: [seq_len, channels]. */
ikc_fop_status_t ikc_fop_gdn_conv1d_silu_f64(uint32_t seq_len,
                                             uint32_t channels,
                                             uint32_t conv_kernel,
                                             const double *x,
                                             const double *conv_w,
                                             const double *conv_bias_opt,
                                             double *io_conv_state,
                                             double *out);

/* GGUF V-head 128-block permutation (grouped [Hk,G,128] <-> tiled [G,Hk,128]).
 * Fail-closed if num_v_heads % num_k_heads != 0 or block_dim != 128 when
 * require_block_128 == 1. out must not alias in. */
ikc_fop_status_t ikc_fop_gdn_permute_v_heads_f64(uint32_t num_k_heads,
                                                 uint32_t num_v_heads,
                                                 uint32_t block_dim,
                                                 uint8_t require_block_128,
                                                 uint8_t to_tiled,
                                                 const double *in,
                                                 double *out);

/* Sequential M=1 recurrence over seq_len tokens (advances io_s_state in place).
 * q, k: [seq_len, num_k_heads, head_dim_k]
 * v:    [seq_len, num_v_heads, head_dim_v]
 * g_in, beta_in: [seq_len, num_v_heads]
 * io_s_state: [num_v_heads, head_dim_k, head_dim_v]
 * out_f64: [seq_len, num_v_heads, head_dim_v]
 * Note: io_s_state is left unchanged on validation errors. */
ikc_fop_status_t ikc_fop_gdn_sequential_f64(const ikc_fop_gdn_params_t *p,
                                            const double *q,
                                            const double *k,
                                            const double *v,
                                            const double *g_in,
                                            const double *beta_in,
                                            double *io_s_state,
                                            double *out_f64);

/* Exact chunkwise WY prefill reference (same algebraic system as sequential).
 * scratch: caller-owned buffer >= ikc_fop_gdn_wy_scratch_bytes(). */
ikc_fop_status_t ikc_fop_gdn_chunk_wy_f64(const ikc_fop_gdn_params_t *p,
                                          const double *q,
                                          const double *k,
                                          const double *v,
                                          const double *g_in,
                                          const double *beta_in,
                                          double *io_s_state,
                                          double *out_f64,
                                          void *scratch,
                                          size_t scratch_bytes);

/* Speculative tree-verify with exact per-node state snapshot & rollback.
 * tree_nodes: >= 1. tree_parent[0] must be -1; tree_parent[u] must satisfy
 * 0 <= tree_parent[u] < u (fail-closed on cycles/OOB).
 * accept_path[0..accept_len-1]: valid root-to-node path starting at 0,
 * with tree_parent[accept_path[i]] == accept_path[i-1].
 * Final io_s_state and io_conv_state (if conv_kernel > 1) are committed to
 * accept_path[accept_len-1] — bit-identical to running only the accepted path.
 * If conv_kernel > 0, conv_w/conv_bias_opt apply causal conv1d to qkv or v_in;
 * for clarity, when conv_kernel > 1, io_conv_state covers [num_v_heads * head_dim_v]
 * and transforms v before the delta update. */
ikc_fop_status_t ikc_fop_gdn_tree_verify_rollback_f64(
    const ikc_fop_gdn_params_t *p,
    uint32_t tree_nodes,
    const int32_t *tree_parent,
    const uint32_t *accept_path,
    uint32_t accept_len,
    const double *q,
    const double *k,
    const double *v,
    const double *g_in,
    const double *beta_in,
    const double *conv_w_opt,
    const double *conv_bias_opt,
    double *io_conv_state_opt,
    double *io_s_state,
    double *out_all_nodes_f64,
    void *scratch,
    size_t scratch_bytes);

/* Exact state snapshot/restore helpers (zero-heap copy & bit-exact check). */
ikc_fop_status_t ikc_fop_gdn_state_snapshot(const double *src_state,
                                            size_t state_elems,
                                            double *dst_snap,
                                            uint32_t *out_crc32c);
ikc_fop_status_t ikc_fop_gdn_state_restore(const double *src_snap,
                                           size_t state_elems,
                                           uint32_t expected_crc32c,
                                           double *dst_state);

/* =========================================================================
 * Operator 2: IKC-MLA (Multi-Head Latent Attention + Block-4 Sparse + Guard)
 * =========================================================================
 * Dual-regime equivalence:
 *   Materialized (prefill):
 *     k_nope[t,h] = W_UK[h] @ c_kv[t],  v[t,h] = W_UV[h] @ c_kv[t]
 *     s[t] = scale * (<q_nope[h], k_nope[t,h]> + <q_rope[h], k_pe[t]>)
 *     out[h] = sum_t softmax(s)[t] * v[t,h]
 *   Absorbed (decode):
 *     q_abs[h] = W_UK[h]^T @ q_nope[h]
 *     s[t] = scale * (<q_abs[h], c_kv[t]> + <q_rope[h], k_pe[t]>)
 *     o_lat[h] = sum_t softmax(s)[t] * c_kv[t]
 *     out[h] = W_UV[h] @ o_lat[h]
 *
 * Sparse indexer contract:
 *   - Block-4 grouping: num_blocks = (num_tokens + 3) / 4.
 *   - Canonical tie-break: higher score first; exact ties select lower block_idx.
 *   - Standard DeepSeek/QSA budget: top-512 tokens == top-128 blocks of 4.
 *
 * Poisoned tail-page guard (FlashInfer#6741, #6860, #6861):
 *   - page_table entries must satisfy 0 <= page_table[lp] < num_phys_pages.
 *   - Unused slots [valid_len .. logical_cap) may hold IKC_FOP_POISON_U32
 *     (0x7FC01234 quiet NaN) or +Inf; enforce_tail_mask == 1 skips them
 *     completely. enforce_tail_mask == 0 simulates an unmasked buggy kernel
 *     and triggers immediate IKC_FOP_ERR_POISON_LEAK.
 */

typedef struct ikc_fop_mla_params {
    uint32_t num_heads;       /* H >= 1 */
    uint32_t kv_lora_rank;    /* R >= 1 (e.g. 512 real, 16..32 [MODEL_ASSUMPTION] vec) */
    uint32_t qk_nope_dim;     /* Dn >= 1 */
    uint32_t qk_rope_dim;     /* Dr >= 1 */
    uint32_t v_head_dim;      /* Dv >= 1 */
    uint32_t seq_len;         /* valid token count T >= 1 */
    double   scale;           /* 0.0 => 1 / sqrt(Dn + Dr) */
} ikc_fop_mla_params_t;

typedef struct ikc_fop_mla_paged_params {
    ikc_fop_mla_params_t base;
    uint32_t page_size;         /* tokens per page >= 1 (64 recommended) */
    uint32_t num_logical_pages; /* ceil(valid_len / page_size) or more */
    uint32_t num_phys_pages;    /* physical pool size */
    uint8_t  enforce_tail_mask; /* 1=normal safe guard; 0=negative-control bug sim */
    uint8_t  reserved[3];       /* must be 0 */
} ikc_fop_mla_paged_params_t;

ikc_fop_status_t ikc_fop_mla_validate(const ikc_fop_mla_params_t *p);
ikc_fop_status_t ikc_fop_mla_scratch_bytes(const ikc_fop_mla_params_t *p,
                                           size_t *out_bytes);

/* Layout:
 *   q_nope: [H, Dn], q_rope: [H, Dr]
 *   c_kv:   [T, R],  k_pe:   [T, Dr]
 *   w_uk:   [H, Dn, R], w_uv: [H, Dv, R]
 *   out_f64:[H, Dv] */
ikc_fop_status_t ikc_fop_mla_materialized_f64(const ikc_fop_mla_params_t *p,
                                              const double *q_nope,
                                              const double *q_rope,
                                              const double *c_kv,
                                              const double *k_pe,
                                              const double *w_uk,
                                              const double *w_uv,
                                              double *out_f64,
                                              void *scratch,
                                              size_t scratch_bytes);

ikc_fop_status_t ikc_fop_mla_absorbed_f64(const ikc_fop_mla_params_t *p,
                                          const double *q_nope,
                                          const double *q_rope,
                                          const double *c_kv,
                                          const double *k_pe,
                                          const double *w_uk,
                                          const double *w_uv,
                                          double *out_f64,
                                          void *scratch,
                                          size_t scratch_bytes);

/* Block-4 max-pool scoring over token_scores[num_tokens] -> block_scores[num_blocks]. */
ikc_fop_status_t ikc_fop_mla_score_blocks4_f64(const double *token_scores,
                                               uint32_t num_tokens,
                                               double *out_block_scores,
                                               uint32_t max_blocks,
                                               uint32_t *out_num_blocks);

/* Deterministic block-4 top-K token selection (top_k_tokens must be multiple of 4).
 * Canonical tie-break: descending score, then ascending block_idx.
 * Rejects NaN/Inf scores and OOB buffers fail-closed.
 * Returns selected block count = min(num_blocks, top_k_tokens / 4). */
ikc_fop_status_t ikc_fop_mla_select_block4_topk(const double *block_scores,
                                                uint32_t num_blocks,
                                                uint32_t top_k_tokens,
                                                uint32_t *out_block_indices,
                                                uint32_t *out_selected_blocks);

/* Validate page_table entries against num_phys_pages (catches FlashInfer#6741). */
ikc_fop_status_t ikc_fop_mla_validate_page_table(const int32_t *page_table,
                                                 uint32_t num_logical_pages,
                                                 uint32_t num_phys_pages,
                                                 uint32_t valid_len,
                                                 uint32_t page_size);

/* Fill unused tail slots [valid_len .. num_logical_pages*page_size) with sentinel. */
ikc_fop_status_t ikc_fop_mla_poison_tail_pages_f32(float *phys_c_kv,
                                                   float *phys_k_pe,
                                                   const ikc_fop_mla_paged_params_t *pp,
                                                   const int32_t *page_table,
                                                   uint32_t sentinel_u32);

/* Paged absorbed MLA on FP32 KV pages (accumulating in FP64).
 * phys_c_kv: [num_phys_pages, page_size, R]
 * phys_k_pe: [num_phys_pages, page_size, Dr]
 * With enforce_tail_mask==1, poisoned tail slots are skipped and output is exact.
 * With enforce_tail_mask==0, reading a poisoned/non-finite tail slot returns
 * IKC_FOP_ERR_POISON_LEAK immediately (negative control for FlashInfer#6860). */
ikc_fop_status_t ikc_fop_mla_paged_absorbed_f64(const ikc_fop_mla_paged_params_t *pp,
                                                const double *q_nope,
                                                const double *q_rope,
                                                const float *phys_c_kv,
                                                const float *phys_k_pe,
                                                const int32_t *page_table,
                                                const double *w_uk,
                                                const double *w_uv,
                                                double *out_f64,
                                                void *scratch,
                                                size_t scratch_bytes);

/* =========================================================================
 * Operator 3: IKC-GEMMA4-SWA-PLE
 * =========================================================================
 * SWA / Global / Shared-KV:
 *   - head_dim MUST be 256 (SWA) or 512 (Global).
 *   - is_swa == 1 requires swa_window >= 1 and circular ring capacity == swa_window.
 *   - is_swa == 0 requires swa_window == 0 and full global KV capacity.
 *   - shared_kv_src_layer must be IKC_FOP_GEMMA4_UNSHARED or < layer_idx.
 *   - Standard RoPE (partial_factor = 1.0) on SWA; proportional RoPE
 *     (0 < partial_factor <= 1.0, e.g. 0.25) on Global.
 *
 * PLE gating reference (spec_ikc_v2_and_api_conformance.md §5.5):
 *   proj = per_layer_model_proj @ hidden_in           [ple_dim]
 *   normed = RMSNorm(proj, rms_w, rms_eps) * (1/sqrt(hidden_dim))
 *   if include_hidden_residual == 1 (requires ple_dim == hidden_dim):
 *       out = (hidden_in + normed + ple_embed) * (1/sqrt(2))
 *   else:
 *       out = (normed + ple_embed) * (1/sqrt(2))
 *   Metadata flag is_ple_host_mapped (0 or 1) marks whether ple_embed resides
 *   in host RAM/mmap vs device VRAM; must be 0 or 1 and must NOT change math.
 */

typedef struct ikc_fop_gemma4_attn_params {
    uint32_t layer_idx;
    uint32_t shared_kv_src_layer; /* IKC_FOP_GEMMA4_UNSHARED or < layer_idx */
    uint32_t num_q_heads;
    uint32_t num_kv_heads;        /* num_q_heads % num_kv_heads == 0 */
    uint32_t head_dim;            /* strictly 256 (SWA) or 512 (Global) */
    uint32_t swa_window;          /* 0 for Global; >= 1 for SWA */
    uint32_t kv_capacity;         /* ring capacity (>= swa_window) or global cap */
    double   attn_scale;          /* 0.0 => 1/sqrt(head_dim) */
    double   rope_theta;          /* > 0, e.g. 10000.0 or 1000000.0 */
    double   rope_partial_factor; /* (0, 1], e.g. 1.0 SWA, 0.25 Global */
    uint8_t  is_swa;              /* 1=SWA ring, 0=Global full KV */
    uint8_t  apply_rope;          /* 1=apply RoPE inside attention/push */
    uint8_t  reserved[2];         /* must be 0 */
} ikc_fop_gemma4_attn_params_t;

/* Caller-owned KV cache / ring state (zero heap). */
typedef struct ikc_fop_gemma4_kv_cache {
    uint32_t head_dim;
    uint32_t num_kv_heads;
    uint32_t capacity;
    uint32_t swa_window;
    uint32_t total_tokens;
    uint32_t count;               /* valid entries currently stored <= capacity */
    uint32_t head;                /* next write slot in ring [0..capacity) */
    uint32_t shared_kv_src_layer;
    uint8_t  is_swa;
    uint8_t  reserved[3];
    double  *k_buf;               /* [capacity, num_kv_heads, head_dim] */
    double  *v_buf;               /* [capacity, num_kv_heads, head_dim] */
    int32_t *pos_buf;             /* [capacity] logical token positions */
} ikc_fop_gemma4_kv_cache_t;

/* Checkpoint metadata header (caller supplies backing k_snap, v_snap, pos_snap). */
typedef struct ikc_fop_gemma4_ckpt {
    uint32_t magic;               /* 0x4734434Bu "G4CK" */
    uint32_t head_dim;
    uint32_t num_kv_heads;
    uint32_t capacity;
    uint32_t swa_window;
    uint32_t total_tokens;
    uint32_t count;
    uint32_t head;
    uint32_t shared_kv_src_layer;
    uint32_t data_crc32c;
    uint8_t  is_swa;
    uint8_t  reserved[3];
    double  *k_snap;
    double  *v_snap;
    int32_t *pos_snap;
} ikc_fop_gemma4_ckpt_t;

typedef struct ikc_fop_gemma4_ple_params {
    uint32_t hidden_dim;              /* H >= 1 */
    uint32_t ple_dim;                 /* P >= 1 */
    double   rms_eps;                 /* > 0, e.g. 1e-6 */
    uint8_t  include_hidden_residual; /* 1 requires ple_dim == hidden_dim */
    uint8_t  is_ple_host_mapped;      /* metadata: 0=VRAM, 1=host RAM/mmap */
    uint8_t  reserved[2];             /* must be 0 */
} ikc_fop_gemma4_ple_params_t;

ikc_fop_status_t ikc_fop_gemma4_attn_validate(const ikc_fop_gemma4_attn_params_t *p);
ikc_fop_status_t ikc_fop_gemma4_cache_init(const ikc_fop_gemma4_attn_params_t *p,
                                           double *k_buf,
                                           double *v_buf,
                                           int32_t *pos_buf,
                                           size_t kv_buf_elems,
                                           size_t pos_buf_elems,
                                           ikc_fop_gemma4_kv_cache_t *out_cache);
ikc_fop_status_t ikc_fop_gemma4_apply_rope_f64(const double *in,
                                               uint32_t head_dim,
                                               int32_t position,
                                               double rope_theta,
                                               double partial_factor,
                                               double *out);
ikc_fop_status_t ikc_fop_gemma4_cache_append_f64(const ikc_fop_gemma4_attn_params_t *p,
                                                 ikc_fop_gemma4_kv_cache_t *cache,
                                                 const double *k_tok,
                                                 const double *v_tok,
                                                 int32_t pos);
ikc_fop_status_t ikc_fop_gemma4_attend_token_f64(const ikc_fop_gemma4_attn_params_t *p,
                                                 const ikc_fop_gemma4_kv_cache_t *cache,
                                                 const double *q_tok,
                                                 int32_t query_pos,
                                                 double *out_f64);
ikc_fop_status_t ikc_fop_gemma4_ckpt_save(const ikc_fop_gemma4_kv_cache_t *cache,
                                          double *k_snap,
                                          double *v_snap,
                                          int32_t *pos_snap,
                                          size_t kv_snap_elems,
                                          size_t pos_snap_elems,
                                          ikc_fop_gemma4_ckpt_t *out_ckpt);
ikc_fop_status_t ikc_fop_gemma4_ckpt_restore(const ikc_fop_gemma4_attn_params_t *p,
                                             const ikc_fop_gemma4_ckpt_t *ckpt,
                                             ikc_fop_gemma4_kv_cache_t *dst_cache);

ikc_fop_status_t ikc_fop_gemma4_ple_f64(const ikc_fop_gemma4_ple_params_t *p,
                                        const double *hidden_in,
                                        const double *ple_embed,
                                        const double *ple_proj_w,
                                        const double *rms_w,
                                        double *out_f64,
                                        double *scratch_proj,
                                        size_t scratch_elems);

/* =========================================================================
 * Operator 4: IKC-LORA-GGUF
 * =========================================================================
 * Canonical GGUF LoRA formula:
 *   y[m, n] = dot(W[n, :], x[m, :]) + (alpha / rank) * dot(B[n, :], A @ x[m, :])
 * Contract invariants:
 *   - preserve_flash_attn MUST equal 1 (ik_llama.cpp#2867). Any value != 1
 *     fails closed with IKC_FOP_ERR_CONTRACT_VIOLATION.
 *   - base_is_q4k == 1 requires K % 256 == 0 and reads 144B GGML Q4_K blocks.
 *   - req_adapter_idx_opt[m] selects adapter id [0..num_adapters-1], or
 *     IKC_FOP_LORA_NO_ADAPTER (0xFFFFFFFFu) for zero-adapter passthrough.
 *   - Shared-input merge: 2 slices (gate_up) or 3 slices (qkv) sharing A.
 */

typedef struct ikc_fop_lora_params {
    uint32_t batch_m;             /* M >= 1 (including odd M=5) */
    uint32_t in_k;                /* K >= 1 (multiple of 256 if base_is_q4k==1) */
    uint32_t rank;                /* r >= 1 */
    double   alpha;               /* scale = alpha / (double)rank */
    uint32_t num_adapters;        /* >= 1 */
    uint32_t num_slices;          /* 1..3 (1=plain, 2=gate_up, 3=qkv) */
    uint32_t slice_n[IKC_FOP_LORA_MAX_SLICES]; /* > 0 for active slices */
    uint8_t  base_is_q4k;         /* 0=FP64/F32 base helper, 1=GGML Q4_K bytes */
    uint8_t  preserve_flash_attn; /* MUST be 1 (ik_llama.cpp#2867) */
    uint8_t  reserved[2];         /* must be 0 */
} ikc_fop_lora_params_t;

ikc_fop_status_t ikc_fop_lora_validate(const ikc_fop_lora_params_t *p);

/* GGML Q4_K super-block helpers (144 B -> 256 FP64 values). */
ikc_fop_status_t ikc_fop_q4k_unpack_scale_min(const uint8_t scales12[12],
                                              uint8_t sc_out[8],
                                              uint8_t mn_out[8]);
ikc_fop_status_t ikc_fop_q4k_dequant_block_f64(const uint8_t block[IKC_FOP_Q4K_SUPERBLOCK_BYTES],
                                               double dst256[IKC_FOP_Q4K_SUPERBLOCK_ELEMS]);

/* Separate per-slice path (each slice has its own A_s[num_adapters, r, K],
 * B_s[num_adapters, slice_n[s], r], W_s[slice_n[s], K] in FP64 or Q4_K).
 * When base_is_q4k == 0, w_slices[s] is const double*; when 1, const uint8_t*.
 * scratch_z: caller-owned buffer of at least rank doubles. */
ikc_fop_status_t ikc_fop_lora_separate_f64(const ikc_fop_lora_params_t *p,
                                           const double *x,
                                           const void *const *w_slices,
                                           const double *const *lora_a_slices,
                                           const double *const *lora_b_slices,
                                           const uint32_t *req_adapter_idx_opt,
                                           double *out_f64,
                                           double *scratch_z,
                                           size_t scratch_z_elems);

/* Shared-input merged path (A_shared computed ONCE per token, B_merged stacked).
 * w_merged: [total_n, K] (FP64 or Q4_K),
 * lora_a_shared: [num_adapters, r, K],
 * lora_b_merged: [num_adapters, total_n, r],
 * scratch_z: caller-owned buffer of at least rank doubles. */
ikc_fop_status_t ikc_fop_lora_shared_merge_f64(const ikc_fop_lora_params_t *p,
                                               const double *x,
                                               const void *w_merged,
                                               const double *lora_a_shared,
                                               const double *lora_b_merged,
                                               const uint32_t *req_adapter_idx_opt,
                                               double *out_f64,
                                               double *scratch_z,
                                               size_t scratch_z_elems);

/* =========================================================================
 * Operator 5: IKC-LOOPED-CDB (Looped Depth Recurrence + CDB Equivalence)
 * =========================================================================
 * Gated progressive residual update per loop depth r in [0..num_loops-1]:
 *   u   = W_in @ h^(r) + b_in               [ffn_dim]
 *   act = silu(u)                           [ffn_dim]
 *   f   = W_out @ act                       [hidden_dim]
 *   g_r = sigmoid(dot(w_gate[r], h^(r)) + b_gate[r])   (scalar gate)
 *   delta_r = g_r * f                       [hidden_dim]
 *   h^(r+1) = h^(r) + delta_r               [hidden_dim]
 *
 * Cross-loop KV & sparse-index reuse invariants:
 *   reuse_kv_from_loop[r]     : IKC_FOP_LOOP_NO_REUSE or strictly < r.
 *   reuse_sparse_from_loop[r] : IKC_FOP_LOOP_NO_REUSE or strictly < r.
 *
 * Continuous Depth-wise Batching / Compact-Delta Batched (CDB):
 *   Token i executes loops [start_loop[i], end_loop[i]). In CDB mode, each
 *   depth wave compacts active tokens across heterogeneous start/end depths
 *   against shared (W_in, b_in, W_out) while preserving exact row-wise
 *   accumulation order so max|h_seq - h_cdb| == 0.0 (bit-for-bit identical!).
 *   Optional out_deltas stores compact per-token delta_r for checkpoint replay.
 */

#define IKC_FOP_LOOP_MAX_DEPTH 16u

typedef struct ikc_fop_loop_params {
    uint32_t num_tokens; /* B >= 1 */
    uint32_t hidden_dim; /* H >= 1 */
    uint32_t ffn_dim;    /* F >= 1 */
    uint32_t num_loops;  /* K in 1..IKC_FOP_LOOP_MAX_DEPTH */
    uint32_t reuse_kv_from_loop[IKC_FOP_LOOP_MAX_DEPTH];
    uint32_t reuse_sparse_from_loop[IKC_FOP_LOOP_MAX_DEPTH];
} ikc_fop_loop_params_t;

ikc_fop_status_t ikc_fop_loop_validate(const ikc_fop_loop_params_t *p,
                                       const uint32_t *start_loop,
                                       const uint32_t *end_loop);

ikc_fop_status_t ikc_fop_loop_scratch_bytes(const ikc_fop_loop_params_t *p,
                                            size_t *out_bytes);

/* Sequential token-by-token looped evaluation.
 * h_init: [B, H], w_in: [F, H], b_in: [F], w_out: [H, F],
 * w_gate: [num_loops, H], b_gate: [num_loops],
 * h_out: [B, H]. */
ikc_fop_status_t ikc_fop_loop_sequential_f64(const ikc_fop_loop_params_t *p,
                                             const uint32_t *start_loop,
                                             const uint32_t *end_loop,
                                             const double *h_init,
                                             const double *w_in,
                                             const double *b_in,
                                             const double *w_out,
                                             const double *w_gate,
                                             const double *b_gate,
                                             double *h_out,
                                             void *scratch,
                                             size_t scratch_bytes);

/* Compact-delta / checkpoint-batched (CDB) evaluation.
 * out_deltas_opt: if non-NULL, [B, num_loops, H] receives delta_r for active
 * loops (0.0 for inactive loops) so checkpoint + sum(delta_r) == h_out bit-exact. */
ikc_fop_status_t ikc_fop_loop_cdb_f64(const ikc_fop_loop_params_t *p,
                                      const uint32_t *start_loop,
                                      const uint32_t *end_loop,
                                      const double *h_init,
                                      const double *w_in,
                                      const double *b_in,
                                      const double *w_out,
                                      const double *w_gate,
                                      const double *b_gate,
                                      double *h_out,
                                      double *out_deltas_opt,
                                      void *scratch,
                                      size_t scratch_bytes);

/* Replay from checkpoint h_ckpt + compact deltas [B, num_loops, H]. */
ikc_fop_status_t ikc_fop_loop_replay_deltas_f64(const ikc_fop_loop_params_t *p,
                                                const uint32_t *start_loop,
                                                const uint32_t *end_loop,
                                                const double *h_ckpt,
                                                const double *deltas,
                                                double *h_out);

#ifdef __cplusplus
}
#endif

#endif /* IKC_FLAGSHIP_OPS_H */
