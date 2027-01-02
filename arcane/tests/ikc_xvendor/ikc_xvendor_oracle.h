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
 * ikc_xvendor_oracle.h — IKC Cross-Vendor Golden Reference Oracle (Pure C99)
 * -----------------------------------------------------------------------------
 * Targets:
 *   - Intel Xe2 (`bmg_g21` / `bmg_g31`) DPAS (FP16/BF16 -> FP32 accumulate)
 *   - AMD RDNA4 (`gfx1200`, e.g., RX 9060 XT) WMMA / sudot4 (Wave32)
 *   - NVIDIA CUDA (`sm_75`, e.g., TITAN RTX) MMA (FP16 TC; BF16 range clamp)
 *   - Same-vendor strict IEEE-754 FP32 reference (`strict_fp32_same_vendor`)
 *
 * Numerical Grounding:
 *   - arXiv:2612.37941 (XMX dual-chain, FTZ/denorm, TF32 low-13-bit truncation):
 *     DPAS vs WMMA vs MMA are NOT bit-exact across vendors. Never compute
 *     softmax running (m, l), RMSNorm variance, or block scales in binary16.
 *   - arXiv:2612.38215 (Seam): BF16/sketch checks admit adversarial spoofing;
 *     use FP32/FP64 replay checks for authoritative parity verification.
 *   - All vendor hardware tolerance envelopes are tagged `[MODEL_ASSUMPTION]`
 *     until replaced by per-SKU silicon receipts.
 *
 * Invariants:
 *   - Pure ISO C99, zero external dependencies (`-lm` only), zero malloc.
 *   - Fail-closed on NULL pointers, NaN/+Inf/-Inf, truncation, bad magic,
 *     bad version, SHA-256 mismatch, overflow, or invalid shapes/strides.
 *   - Never mutates caller output buffers on error.
 */

#ifndef IKC_XVENDOR_ORACLE_H
#define IKC_XVENDOR_ORACLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C99-compatible static assert */
#define IKC_XV_STATIC_ASSERT(cond, msg) \
    typedef char ikc_xv_static_assert_##msg[(cond) ? 1 : -1]

/* =========================================================================
 * Constants & Binary Container (`IKCXV01`)
 * ========================================================================= */

#define IKC_XV_MAGIC_BYTES    8u
#define IKC_XV_HEADER_BYTES   96u
#define IKC_XV_VERSION        1u
#define IKC_XV_SHA256_BYTES   32u
#define IKC_XV_MAX_DIMS       4u

#define IKC_XV_QK_K           256u  /* Elements per GGML Q4_K super-block */
#define IKC_XV_Q4K_BLOCK_BYTES 144u /* 2B d + 2B dmin + 12B scales + 128B qs */

/* Binary header bit flags */
#define IKC_XV_FLAG_GOLDEN_F64  (1u << 0)
#define IKC_XV_FLAG_REF_F32     (1u << 1)
#define IKC_XV_FLAG_LINEAR_SWA  (1u << 2)
#define IKC_XV_FLAG_CAUSAL      (1u << 3)
#define IKC_XV_FLAG_INPUT       (1u << 4)

/* =========================================================================
 * Status Codes (fail-closed; 0 == OK, negative == error)
 * ========================================================================= */

typedef enum ikc_xv_status {
    IKC_XV_OK               = 0,
    IKC_XV_ERR_NULL_PTR     = -1,
    IKC_XV_ERR_INVALID_ARG  = -2,
    IKC_XV_ERR_BAD_SHAPE    = -3,
    IKC_XV_ERR_OVERFLOW     = -4,
    IKC_XV_ERR_NONFINITE    = -5,
    IKC_XV_ERR_TRUNCATED    = -6,
    IKC_XV_ERR_BOUNDS       = -7,
    IKC_XV_ERR_BAD_MAGIC    = -8,
    IKC_XV_ERR_BAD_VERSION  = -9,
    IKC_XV_ERR_BAD_SHA256   = -10,
    IKC_XV_ERR_TOLERANCE    = -11,
    IKC_XV_ERR_BUFFER_SMALL = -12,
    IKC_XV_ERR_ALIASING     = -13
} ikc_xv_status_t;

const char *ikc_xv_status_str(ikc_xv_status_t st);

/* =========================================================================
 * Enums: Ops, Dtypes, Attention Modes, Tolerance Profiles
 * ========================================================================= */

typedef enum ikc_xv_op_kind {
    IKC_XV_OP_FLASH_GQA  = 1,
    IKC_XV_OP_Q4K_SWIGLU = 2
} ikc_xv_op_kind_t;

typedef enum ikc_xv_dtype {
    IKC_XV_DTYPE_FP64 = 1,
    IKC_XV_DTYPE_FP32 = 2,
    IKC_XV_DTYPE_Q4_K = 3
} ikc_xv_dtype_t;

typedef enum ikc_xv_attn_mode {
    IKC_XV_ATTN_LINEAR     = 0,
    IKC_XV_ATTN_LINEAR_SWA = 1
} ikc_xv_attn_mode_t;

typedef enum ikc_xv_profile_id {
    IKC_XV_PROFILE_STRICT_FP32_SAME_VENDOR = 0,
    IKC_XV_PROFILE_XE2_DPAS                = 1,
    IKC_XV_PROFILE_RDNA4_WMMA              = 2,
    IKC_XV_PROFILE_CUDA_MMA_SM75           = 3,
    IKC_XV_PROFILE_COUNT                   = 4
} ikc_xv_profile_id_t;

/* =========================================================================
 * Tolerance Envelope & Comparison Metrics
 * ========================================================================= */

typedef struct ikc_xv_tolerance_env {
    ikc_xv_profile_id_t profile_id;
    const char         *name;
    double              u_acc;              /* Accumulation unit roundoff (2^-24 FP32) */
    double              u_operand;          /* Input operand roundoff (model info) */
    double              gamma_mult;         /* Multiplier on Higham gamma_k(u_acc) */
    double              abs_tol;            /* Additive absolute error floor */
    double              rel_tol;            /* Additive relative tolerance */
    double              max_rel_rms;        /* Maximum allowed relative RMS error */
    double              min_sqnr_db;        /* Minimum allowed SQNR (dB) if rms_ref > 1e-12 */
    uint8_t             is_model_assumption;/* 1 => tagged [MODEL_ASSUMPTION] */
    uint8_t             require_fp32_accum; /* 1 => accumulator must be FP32+ */
    uint8_t             forbid_half_softmax_rmsnorm; /* 1 => never use half for m/l/RMSNorm */
    uint8_t             bf16_needs_fp16_range_clamp; /* 1 => sm_75 |x|>32768 -> FP32 */
    uint8_t             supports_fp8;       /* 1 => gfx1200 E4M3FN; 0 => BMG Xe2 / sm_75 */
    const char         *rationale;
} ikc_xv_tolerance_env_t;

typedef struct ikc_xv_metrics {
    double   max_abs;
    double   max_rel;
    double   max_bound_ratio; /* max_i (|cand[i]-ref[i]| / bound[i]); pass <= 1.0 */
    double   rms_err;
    double   rms_ref;
    double   rel_rms;
    double   sqnr_db;
    double   higham_gamma;
    size_t   first_bad_idx;   /* SIZE_MAX if all elements within pointwise bound */
    uint32_t bad_count;       /* Elements exceeding pointwise bound */
    uint8_t  passed;          /* 1 iff all checks pass */
} ikc_xv_metrics_t;

/* Retrieve profile tolerance envelope. Returns IKC_XV_OK or error; never mutates *out on error. */
ikc_xv_status_t ikc_xv_get_tolerance_env(ikc_xv_profile_id_t id,
                                         ikc_xv_tolerance_env_t *out_env);

/* Compute Higham gamma_n(u) = (n * u) / (1 - n * u). Fail-closed if n*u >= 1 or non-finite. */
ikc_xv_status_t ikc_xv_higham_gamma(uint32_t n, double u, double *out_gamma);

/* Compare FP32 candidate against FP64 golden reference under an envelope.
 * Fails closed on NULL, n==0, reduction_k==0, invalid profile, or any NaN/Inf.
 * On IKC_XV_ERR_TOLERANCE, *out_metrics (if non-NULL) is populated with diagnostics.
 * On any other error, *out_metrics is NOT modified. */
ikc_xv_status_t ikc_xv_compare_f64_vs_f32(const double *ref_f64,
                                          const float *cand_f32,
                                          size_t n,
                                          uint32_t reduction_k,
                                          ikc_xv_profile_id_t profile_id,
                                          ikc_xv_metrics_t *out_metrics);

/* Compare FP64 candidate against FP64 golden reference under an envelope (for oracle checks). */
ikc_xv_status_t ikc_xv_compare_f64_vs_f64(const double *ref_f64,
                                          const double *cand_f64,
                                          size_t n,
                                          uint32_t reduction_k,
                                          ikc_xv_profile_id_t profile_id,
                                          ikc_xv_metrics_t *out_metrics);

/* =========================================================================
 * IEEE-754 Binary16 RNE Codec, Q4_K Decode & SiLU Asymptotic Guard
 * ========================================================================= */

int      ikc_xv_fp16_is_finite(uint16_t h);
float    ikc_xv_fp16_to_f32(uint16_t h);
double   ikc_xv_fp16_to_f64(uint16_t h);
uint16_t ikc_xv_f32_to_fp16_rne(float f);

/* Exact GGML Q4_K 6-bit packed scale & min decoder (12 bytes -> 8 scales, 8 mins). */
ikc_xv_status_t ikc_xv_q4k_unpack_scale_min(const uint8_t scales12[12],
                                            uint8_t sc_out[8],
                                            uint8_t mn_out[8]);

/* Dequantize one 144-byte Q4_K super-block into 256 FP64 or FP32 elements.
 * Fails closed if fp16 d or dmin is non-finite. Never mutates dst on error. */
ikc_xv_status_t ikc_xv_q4k_dequant_block_f64(const uint8_t block[IKC_XV_Q4K_BLOCK_BYTES],
                                             double dst256[IKC_XV_QK_K]);
ikc_xv_status_t ikc_xv_q4k_dequant_block_f32(const uint8_t block[IKC_XV_Q4K_BLOCK_BYTES],
                                             float dst256[IKC_XV_QK_K]);

/* Asymptotically guarded SiLU(x) = x / (1 + exp(-x)); avoids exp overflow/NaN.
 * Fails closed (IKC_XV_ERR_NONFINITE) on NaN/+Inf/-Inf; never mutates *out on error. */
ikc_xv_status_t ikc_xv_silu_f64(double x, double *out);
ikc_xv_status_t ikc_xv_silu_f32(float x, float *out);

/* =========================================================================
 * Operator 1: Flash-GQA (`HD in {128, 256, 512}`, LINEAR & LINEAR_SWA)
 * =========================================================================
 * Row-major contiguous layouts [batch, seq, heads, head_dim]:
 *   q:   [batch, q_len, num_q_heads, head_dim]
 *   k:   [batch, past_len + q_len, num_kv_heads, head_dim]
 *   v:   [batch, past_len + q_len, num_kv_heads, head_dim]
 *   out: [batch, q_len, num_q_heads, head_dim]
 *
 * Contiguous GQA mapping: kv_head = q_head / (num_q_heads / num_kv_heads).
 * If params->scale == 0.0, defaults to 1.0 / sqrt((double)head_dim).
 * LINEAR requires swa_window == 0.
 * LINEAR_SWA requires causal == 1 and swa_window >= 1.
 */

typedef struct ikc_xv_flash_gqa_params {
    uint32_t           batch;
    uint32_t           q_len;
    uint32_t           past_len;
    uint32_t           num_q_heads;
    uint32_t           num_kv_heads;
    uint32_t           head_dim;     /* Must be 128, 256, or 512 */
    ikc_xv_attn_mode_t mode;         /* LINEAR or LINEAR_SWA */
    uint32_t           swa_window;   /* 0 for LINEAR; >= 1 for LINEAR_SWA */
    uint32_t           causal;       /* 1 (causal) or 0 (non-causal LINEAR only) */
    double             scale;        /* 0.0 => default 1.0 / sqrt(head_dim) */
} ikc_xv_flash_gqa_params_t;

ikc_xv_status_t ikc_xv_flash_gqa_validate(const ikc_xv_flash_gqa_params_t *p,
                                          size_t *out_q_elems,
                                          size_t *out_kv_elems);

/* Authoritative FP64 online-softmax oracle. Never mutates out_f64 on error. */
ikc_xv_status_t ikc_xv_flash_gqa_oracle_f64(const ikc_xv_flash_gqa_params_t *p,
                                            const float *q,
                                            size_t q_elems,
                                            const float *k,
                                            size_t kv_elems,
                                            const float *v,
                                            size_t v_elems,
                                            double *out_f64,
                                            size_t out_elems);

/* Deterministic FP32 online-softmax reference (m/l strictly in FP32, never half).
 * Never mutates out_f32 on error. */
ikc_xv_status_t ikc_xv_flash_gqa_ref_f32(const ikc_xv_flash_gqa_params_t *p,
                                         const float *q,
                                         size_t q_elems,
                                         const float *k,
                                         size_t kv_elems,
                                         const float *v,
                                         size_t v_elems,
                                         float *out_f32,
                                         size_t out_elems);

/* =========================================================================
 * Operator 2: Fused Q4_K SwiGLU (`gate + up + down + residual`)
 * =========================================================================
 *   h[t, i]   = SiLU(dot(dequant(w_gate[i, :]), x[t, :]))
 *             *      dot(dequant(w_up[i, :]),   x[t, :])
 *   out[t, j] = residual[t, j] + dot(dequant(w_down[j, :]), h[t, :])
 *
 * Weights are row-major raw 144-byte GGML Q4_K super-blocks:
 *   w_gate: [inter_dim, hidden_dim / 256] blocks
 *   w_up:   [inter_dim, hidden_dim / 256] blocks
 *   w_down: [hidden_dim, inter_dim / 256] blocks
 */

typedef struct ikc_xv_swiglu_q4k_params {
    uint32_t m;          /* Number of tokens/rows (>= 1) */
    uint32_t hidden_dim; /* H (>= 256, multiple of 256) */
    uint32_t inter_dim;  /* I (>= 256, multiple of 256) */
} ikc_xv_swiglu_q4k_params_t;

ikc_xv_status_t ikc_xv_swiglu_q4k_validate(const ikc_xv_swiglu_q4k_params_t *p,
                                           size_t *out_act_elems,
                                           size_t *out_gate_up_bytes,
                                           size_t *out_down_bytes);

/* Authoritative FP64 oracle. Never mutates out_f64 on error. */
ikc_xv_status_t ikc_xv_swiglu_q4k_oracle_f64(const ikc_xv_swiglu_q4k_params_t *p,
                                             const float *x,
                                             size_t x_elems,
                                             const float *residual,
                                             size_t res_elems,
                                             const uint8_t *w_gate,
                                             size_t w_gate_bytes,
                                             const uint8_t *w_up,
                                             size_t w_up_bytes,
                                             const uint8_t *w_down,
                                             size_t w_down_bytes,
                                             double *out_f64,
                                             size_t out_elems);

/* Deterministic FP32 reference (FP32 accumulation & SiLU, never half).
 * Never mutates out_f32 on error. */
ikc_xv_status_t ikc_xv_swiglu_q4k_ref_f32(const ikc_xv_swiglu_q4k_params_t *p,
                                          const float *x,
                                          size_t x_elems,
                                          const float *residual,
                                          size_t res_elems,
                                          const uint8_t *w_gate,
                                          size_t w_gate_bytes,
                                          const uint8_t *w_up,
                                          size_t w_up_bytes,
                                          const uint8_t *w_down,
                                          size_t w_down_bytes,
                                          float *out_f32,
                                          size_t out_elems);

/* =========================================================================
 * SHA-256 (FIPS 180-4) & Binary Container (`IKCXV01`, 96-byte LE header)
 * ========================================================================= */

void ikc_xv_sha256(const uint8_t *data, size_t len, uint8_t out_digest[IKC_XV_SHA256_BYTES]);

typedef struct ikc_xv_bin_header {
    uint8_t  magic[IKC_XV_MAGIC_BYTES];
    uint32_t version;
    uint32_t op_kind;
    uint32_t dtype;
    uint32_t flags;
    uint32_t ndim;
    uint32_t reserved;
    uint32_t dims[IKC_XV_MAX_DIMS];
    uint64_t elem_count;
    uint64_t payload_bytes;
    uint8_t  payload_sha256[IKC_XV_SHA256_BYTES];
} ikc_xv_bin_header_t;

/* Serialize a verified `IKCXV01` binary vector into caller buffer `out_buf`.
 * Fails closed on non-finite FP64/FP32/Q4_K scale payloads, shape mismatch, or small buffer.
 * Never mutates out_buf or *out_written on error. */
ikc_xv_status_t ikc_xv_encode_bin(uint32_t op_kind,
                                  uint32_t dtype,
                                  uint32_t flags,
                                  uint32_t ndim,
                                  const uint32_t dims[IKC_XV_MAX_DIMS],
                                  const void *payload,
                                  size_t payload_bytes,
                                  uint8_t *out_buf,
                                  size_t out_cap,
                                  size_t *out_written);

/* Parse and strictly verify an `IKCXV01` binary buffer (magic, version, reserved=0,
 * dims product overflow check, exact byte length, payload SHA-256 constant-time verify,
 * and finite payload scan for FP64/FP32/Q4_K d+dmin).
 * Never mutates *out_header or *out_payload on error. */
ikc_xv_status_t ikc_xv_parse_bin(const uint8_t *buf,
                                 size_t buf_len,
                                 ikc_xv_bin_header_t *out_header,
                                 const uint8_t **out_payload);

#ifdef __cplusplus
}
#endif

#endif /* IKC_XVENDOR_ORACLE_H */
