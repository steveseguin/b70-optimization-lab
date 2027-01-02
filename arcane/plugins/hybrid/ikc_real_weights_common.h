/*
 * ikc_real_weights_common.h — shared manifest and GGML tensor helpers for
 * Hybrid Phase 3A real GGUF weight execution (IKRW mode 2).
 *
 * Pure C99 and C++ compatible; depends only on <stddef.h>, <stdint.h>,
 * <string.h>, and "arcane_backend_abi.h". Finiteness checks use IEEE-754
 * bit inspection only.
 */
#ifndef IKC_REAL_WEIGHTS_COMMON_H
#define IKC_REAL_WEIGHTS_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "arcane_backend_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IKC_REAL_MANIFEST_MAGIC   UINT32_C(0x57524B49) /* "IKRW" */
#define IKC_REAL_MANIFEST_VERSION UINT32_C(4)
#define IKC_STAGE_MODE_REAL_TF    UINT32_C(2)
#define IKC_REAL_LAYOUT_TAG       UINT32_C(0x5245414C) /* "REAL" */

#define IKC_REAL_FLAG_ROPE_NEOX       UINT32_C(1) /* 1=split-half (Qwen2/3), 0=interleaved (Llama) */
#define IKC_REAL_FLAG_MOE_RENORM_TOPK UINT32_C(2) /* 1=renormalize top-k router probs (Qwen3-MoE) */

/* GGML tensor type IDs supported for real GGUF execution */
#define IKC_GGML_TYPE_F32   UINT32_C(0)
#define IKC_GGML_TYPE_F16   UINT32_C(1)
#define IKC_GGML_TYPE_Q5_0  UINT32_C(6) /* 22 bytes / 32 elems: F16 d + uint32 qh + uint8 qs[16] */
#define IKC_GGML_TYPE_Q5_1  UINT32_C(7) /* 24 bytes / 32 elems: F16 d + F16 m + uint32 qh + uint8 qs[16] */
#define IKC_GGML_TYPE_Q8_0  UINT32_C(8)
#define IKC_GGML_TYPE_Q4_K  UINT32_C(12)
#define IKC_GGML_TYPE_Q6_K  UINT32_C(14)

typedef struct IkcRealTensorDesc {
    const void *data;
    uint64_t bytes;
    uint32_t ggml_type;
    uint32_t rows;      /* out_rows (ne[1]) or length for 1D */
    uint32_t cols;      /* in_cols  (ne[0]) */
    uint32_t reserved;  /* must be 0 */
} IkcRealTensorDesc;

typedef struct IkcRealLayerDesc {
    IkcRealTensorDesc attn_norm; /* F32 [hidden] */
    IkcRealTensorDesc wq;        /* [hidden, hidden] */
    IkcRealTensorDesc bq;        /* optional F32 [hidden], or data=NULL,bytes=0 */
    IkcRealTensorDesc wk;        /* [kv_dim, hidden] */
    IkcRealTensorDesc bk;        /* optional F32 [kv_dim], or data=NULL,bytes=0 */
    IkcRealTensorDesc wv;        /* [kv_dim, hidden] */
    IkcRealTensorDesc bv;        /* optional F32 [kv_dim], or data=NULL,bytes=0 */
    IkcRealTensorDesc wo;           /* [hidden, hidden] */
    IkcRealTensorDesc ffn_norm;     /* F32 [hidden] */
    IkcRealTensorDesc w_gate;       /* [ffn_dim, hidden] */
    IkcRealTensorDesc w_up;         /* [ffn_dim, hidden] */
    IkcRealTensorDesc w_down;       /* [hidden, ffn_dim] */
    IkcRealTensorDesc attn_q_norm;  /* optional F32 [head_dim] (Qwen3/Qwen3MoE), or data=NULL,bytes=0 */
    IkcRealTensorDesc attn_k_norm;  /* optional F32 [head_dim] (Qwen3/Qwen3MoE), or data=NULL,bytes=0 */
    IkcRealTensorDesc ffn_router;   /* MoE only: F32 [n_experts, hidden] */
    IkcRealTensorDesc ffn_gate_exps;/* MoE only: [n_experts * expert_ffn_dim, hidden] */
    IkcRealTensorDesc ffn_up_exps;  /* MoE only: [n_experts * expert_ffn_dim, hidden] */
    IkcRealTensorDesc ffn_down_exps;/* MoE only: [n_experts * hidden, expert_ffn_dim] */
} IkcRealLayerDesc;

typedef struct IkcRealWeightManifest {
    uint32_t struct_size;
    uint32_t magic;       /* IKC_REAL_MANIFEST_MAGIC */
    uint32_t version;     /* IKC_REAL_MANIFEST_VERSION == 4 */
    uint32_t flags;       /* bitmask of IKC_REAL_FLAG_* */
    uint32_t n_layers;    /* total model layers */
    uint32_t hidden;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float rms_eps;
    float rope_theta;
    const IkcRealLayerDesc *layers; /* array of layer_count entries for [layer_begin, layer_end) */
    uint64_t layer_count;
    IkcRealTensorDesc output_norm;  /* optional F32 [hidden], or data=NULL,bytes=0 */
    IkcRealTensorDesc lm_head;      /* optional [vocab_size, hidden] (F32/F16/Q5_0/Q5_1/Q8_0/Q4_K/Q6_K), or data=NULL,bytes=0 */
    uint32_t n_experts;             /* 0 for dense; 2..256 for MoE */
    uint32_t top_k;                 /* 0 for dense; 1..16 and <= n_experts for MoE */
    uint32_t expert_ffn_dim;        /* 0 for dense; 1..65536 for MoE */
    uint32_t reserved_moe;          /* must be 0 */
} IkcRealWeightManifest;

#define IKC_LM_HEAD_CAP_KEY "lm_head_v1"

/* lm_head_v1 accumulation & tie-breaking contract:
 * - GPU plugins (OpenCL/CUDA/HIP) use 64-lane parallel FP32 dot-product
 *   reduction inside lm_head_v1 kernels (note: CUDA/HIP stage_forward matvecs
 *   use sequential F32; this 64-lane contract applies to LM reduction only).
 *   It is not guaranteed bit-identical to sequential scalar FP32 on
 *   ill-conditioned cancellation ties, while guaranteeing deterministic
 *   lowest-ID tie-breaking and strict nonfinite rejection.
 * - The CPU plugin lm_head_v1 implementation uses the exact same sequential
 *   accumulation order as host fallback lm_head_argmax() across all 7 GGML
 *   types (bit-identical). */
typedef struct IkcLmHeadV1 {
    uint32_t struct_size;
    uint32_t abi_version; /* ARCANE_BACKEND_ABI_V1 */
    ArcStatus (*argmax)(ArcStage stage, ArcBuffer activations, uint32_t rows,
                        ArcStream stream, ArcEvent done,
                        uint32_t *best_id_out, float *best_logit_out);
} IkcLmHeadV1;

/* Row byte size for supported GGML types; checks block alignment and overflow. */
static inline int ikc_real_row_bytes(uint32_t ggml_type, uint32_t cols, size_t *out) {
    size_t c = (size_t)cols, blocks;
    if (!out) return 0;
    *out = 0;
    switch (ggml_type) {
    case IKC_GGML_TYPE_F32:
        if (c > SIZE_MAX / 4u) return 0;
        *out = c * 4u;
        return 1;
    case IKC_GGML_TYPE_F16:
        if (c > SIZE_MAX / 2u) return 0;
        *out = c * 2u;
        return 1;
    case IKC_GGML_TYPE_Q5_0:
        if (cols % 32u != 0u) return 0;
        blocks = c / 32u;
        if (blocks > SIZE_MAX / 22u) return 0;
        *out = blocks * 22u;
        return 1;
    case IKC_GGML_TYPE_Q5_1:
        if (cols % 32u != 0u) return 0;
        blocks = c / 32u;
        if (blocks > SIZE_MAX / 24u) return 0;
        *out = blocks * 24u;
        return 1;
    case IKC_GGML_TYPE_Q8_0:
        if (cols % 32u != 0u) return 0;
        blocks = c / 32u;
        if (blocks > SIZE_MAX / 34u) return 0;
        *out = blocks * 34u;
        return 1;
    case IKC_GGML_TYPE_Q4_K:
        if (cols % 256u != 0u) return 0;
        blocks = c / 256u;
        if (blocks > SIZE_MAX / 144u) return 0;
        *out = blocks * 144u;
        return 1;
    case IKC_GGML_TYPE_Q6_K:
        if (cols % 256u != 0u) return 0;
        blocks = c / 256u;
        if (blocks > SIZE_MAX / 210u) return 0;
        *out = blocks * 210u;
        return 1;
    default:
        return 0;
    }
}

static inline int ikc_real_tensor_valid(const IkcRealTensorDesc *t, uint32_t rows,
                                        uint32_t cols, int f32_only) {
    size_t rb = 0;
    uint64_t need;
    if (!t || !rows || !cols || t->reserved != 0u || !t->data) return 0;
    if (t->rows != rows || t->cols != cols) return 0;
    if (f32_only) {
        if (t->ggml_type != IKC_GGML_TYPE_F32) return 0;
    } else if (t->ggml_type != IKC_GGML_TYPE_F32 && t->ggml_type != IKC_GGML_TYPE_F16 &&
               t->ggml_type != IKC_GGML_TYPE_Q5_0 && t->ggml_type != IKC_GGML_TYPE_Q5_1 &&
               t->ggml_type != IKC_GGML_TYPE_Q8_0 && t->ggml_type != IKC_GGML_TYPE_Q4_K &&
               t->ggml_type != IKC_GGML_TYPE_Q6_K) {
        return 0;
    }
    if (!ikc_real_row_bytes(t->ggml_type, cols, &rb)) return 0;
    if ((uint64_t)rows > UINT64_MAX / (uint64_t)rb) return 0;
    need = (uint64_t)rows * (uint64_t)rb;
    return t->bytes == need;
}

static inline int ikc_real_opt_bias_valid(const IkcRealTensorDesc *t, uint32_t len) {
    if (!t || t->reserved != 0u || len == 0u) return 0;
    if (!t->data) return t->bytes == 0u;
    if (t->ggml_type != IKC_GGML_TYPE_F32) return 0;
    if (!((t->rows == 1u && t->cols == len) || (t->rows == len && t->cols == 1u))) return 0;
    return t->bytes == (uint64_t)len * (uint64_t)sizeof(float);
}

static inline int ikc_real_opt_norm_valid(const IkcRealTensorDesc *t, uint32_t len) {
    return ikc_real_opt_bias_valid(t, len);
}

/* Optional paired output_norm + lm_head: either both absent (NULL, 0 bytes) or
 * both present and valid (strict F32 norm, supported quantized/F32/F16 lm_head). */
static inline int ikc_real_opt_lm_head_valid(const IkcRealWeightManifest *m) {
    size_t rb = 0;
    int on_absent, lm_absent;
    if (!m || m->hidden == 0u) return 0;
    on_absent = (m->output_norm.data == NULL && m->output_norm.bytes == 0u);
    lm_absent = (m->lm_head.data == NULL && m->lm_head.bytes == 0u);
    if (on_absent || lm_absent)
        return on_absent && lm_absent &&
               m->output_norm.reserved == 0u && m->lm_head.reserved == 0u;
    if (!ikc_real_opt_norm_valid(&m->output_norm, m->hidden)) return 0;
    if (!m->lm_head.data || m->lm_head.reserved != 0u) return 0;
    if (m->lm_head.cols != m->hidden) return 0;
    if (m->lm_head.rows == 0u || m->lm_head.rows > 1048576u) return 0;
    if (m->lm_head.ggml_type != IKC_GGML_TYPE_F32 && m->lm_head.ggml_type != IKC_GGML_TYPE_F16 &&
        m->lm_head.ggml_type != IKC_GGML_TYPE_Q5_0 && m->lm_head.ggml_type != IKC_GGML_TYPE_Q5_1 &&
        m->lm_head.ggml_type != IKC_GGML_TYPE_Q8_0 && m->lm_head.ggml_type != IKC_GGML_TYPE_Q4_K &&
        m->lm_head.ggml_type != IKC_GGML_TYPE_Q6_K) return 0;
    if (!ikc_real_row_bytes(m->lm_head.ggml_type, m->lm_head.cols, &rb)) return 0;
    if ((uint64_t)m->lm_head.rows > UINT64_MAX / (uint64_t)rb) return 0;
    return m->lm_head.bytes == (uint64_t)m->lm_head.rows * (uint64_t)rb;
}

/* Exact binary16 -> binary32 conversion via IEEE-754 bit manipulation. */
static inline float ikc_real_fp16_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    float out;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0u) { m <<= 1; ++shift; }
            m &= 0x3FFu;
            bits = s | ((uint32_t)(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
        if (m) bits |= 0x00400000u;
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* Dequantize one 22-byte Q5_0 block (32 elems) into w[0..31]. */
static inline void ikc_real_dequant_q5_0(const uint8_t *blk, float w[32]) {
    uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
    uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) |
                  ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
    float d = ikc_real_fp16_to_float(dh);
    const uint8_t *qs = blk + 6u;
    uint32_t j;
    for (j = 0; j < 16u; ++j) {
        uint32_t xh0 = ((qh >> j) & 1u) << 4;
        uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
        w[j]      = d * (float)((int)((qs[j] & 15u) | xh0) - 16);
        w[j + 16] = d * (float)((int)((qs[j] >> 4u) | xh1) - 16);
    }
}

/* Dequantize one 24-byte Q5_1 block (32 elems) into w[0..31]. */
static inline void ikc_real_dequant_q5_1(const uint8_t *blk, float w[32]) {
    uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
    uint16_t mh = (uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
    uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8) |
                  ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
    float d = ikc_real_fp16_to_float(dh), m = ikc_real_fp16_to_float(mh);
    const uint8_t *qs = blk + 8u;
    uint32_t j;
    for (j = 0; j < 16u; ++j) {
        uint32_t xh0 = ((qh >> j) & 1u) << 4;
        uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
        w[j]      = d * (float)((qs[j] & 15u) | xh0) + m;
        w[j + 16] = d * (float)((qs[j] >> 4u) | xh1) + m;
    }
}

/* Positive finite IEEE-754 float: +subnormals and +normals only (no 0, -0, inf, NaN). */
static inline int ikc_real_is_finite_pos(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u >= 1u && u < 0x7F800000u;
}

static inline int ikc_real_tensor_absent(const IkcRealTensorDesc *t) {
    return t && t->data == NULL && t->bytes == 0u && t->reserved == 0u;
}

static inline int ikc_real_moe_tensor_valid(const IkcRealTensorDesc *t, uint32_t n_experts,
                                            uint32_t rows_per_exp, uint32_t cols) {
    size_t rb = 0;
    uint64_t total_rows, need;
    if (!t || !n_experts || !rows_per_exp || !cols || t->reserved != 0u || !t->data) return 0;
    if ((uint64_t)n_experts > UINT32_MAX / (uint64_t)rows_per_exp) return 0;
    total_rows = (uint64_t)n_experts * (uint64_t)rows_per_exp;
    if (t->rows != (uint32_t)total_rows || t->cols != cols) return 0;
    if (t->ggml_type != IKC_GGML_TYPE_F32 && t->ggml_type != IKC_GGML_TYPE_F16 &&
        t->ggml_type != IKC_GGML_TYPE_Q5_0 && t->ggml_type != IKC_GGML_TYPE_Q5_1 &&
        t->ggml_type != IKC_GGML_TYPE_Q8_0 && t->ggml_type != IKC_GGML_TYPE_Q4_K &&
        t->ggml_type != IKC_GGML_TYPE_Q6_K) {
        return 0;
    }
    if (!ikc_real_row_bytes(t->ggml_type, cols, &rb)) return 0;
    if (total_rows > UINT64_MAX / (uint64_t)rb) return 0;
    need = total_rows * (uint64_t)rb;
    return t->bytes == need;
}

static inline int ikc_real_manifest_header_valid(const IkcRealWeightManifest *m,
                                                 uint32_t layer_begin, uint32_t layer_end,
                                                 uint32_t hidden, uint32_t kv_heads,
                                                 uint32_t head_dim, uint32_t kv_dtype) {
    uint64_t q_dim;
    if (!m) return 0;
    if (m->struct_size != sizeof(*m) || m->magic != IKC_REAL_MANIFEST_MAGIC ||
        m->version != IKC_REAL_MANIFEST_VERSION) return 0;
    if ((m->flags & ~(IKC_REAL_FLAG_ROPE_NEOX | IKC_REAL_FLAG_MOE_RENORM_TOPK)) != 0u) return 0;
    if (m->reserved_moe != 0u) return 0;
    if (!(layer_begin < layer_end) || layer_end > m->n_layers) return 0;
    if (m->hidden != hidden || m->n_kv_heads != kv_heads || m->head_dim != head_dim) return 0;
    if (!(m->hidden > 0u && m->hidden <= 32768u)) return 0;
    if (!(m->head_dim >= 2u && (m->head_dim % 2u) == 0u && m->head_dim <= 512u)) return 0;
    if (!(m->n_heads > 0u && m->n_kv_heads > 0u && (m->n_heads % m->n_kv_heads) == 0u)) return 0;
    q_dim = (uint64_t)m->n_heads * (uint64_t)m->head_dim;
    if (q_dim == 0u || q_dim > 32768u) return 0;
    if (m->n_experts == 0u) {
        if (m->top_k != 0u || m->expert_ffn_dim != 0u) return 0;
        if ((m->flags & IKC_REAL_FLAG_MOE_RENORM_TOPK) != 0u) return 0;
        if (!(m->ffn_dim > 0u && m->ffn_dim <= 65536u)) return 0;
    } else {
        if (m->n_experts < 2u || m->n_experts > 256u) return 0;
        if (m->top_k < 1u || m->top_k > 16u || m->top_k > m->n_experts) return 0;
        if (!(m->expert_ffn_dim > 0u && m->expert_ffn_dim <= 65536u)) return 0;
        if (m->ffn_dim > 65536u) return 0;
    }
    if (kv_dtype != 1u && kv_dtype != 2u) return 0;
    if (!ikc_real_is_finite_pos(m->rms_eps) || !ikc_real_is_finite_pos(m->rope_theta)) return 0;
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* IKC_REAL_WEIGHTS_COMMON_H */
