/*
 * ikc_moe_common.h — shared manifest, validation, and deterministic SplitMix64
 * weight generators for Hybrid Phase 4A Mixture-of-Experts (IKME mode 3).
 *
 * Pure C99 / C++ / CUDA / HIP compatible; depends only on <stddef.h>,
 * <stdint.h>, <string.h>, and the existing Q4_K/Q6_K/Transformer headers
 * (zero <math.h> dependency).
 */
#ifndef IKC_MOE_COMMON_H
#define IKC_MOE_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "ikc_q4_k_common.h"
#include "ikc_q6_k_common.h"
#include "ikc_transformer_common.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IKC_MOE_MANIFEST_MAGIC   UINT32_C(0x454D4B49) /* "IKME" */
#define IKC_MOE_MANIFEST_VERSION UINT32_C(1)
#define IKC_STAGE_MODE_MOE_TF    UINT32_C(3)
#define IKC_MOE_LAYOUT_Q4_K      UINT32_C(3) /* ARCANE_IKC_LAYOUT_Q4_K_PACKED */
#define IKC_MOE_LAYOUT_Q6_K      UINT32_C(7) /* ARCANE_IKC_LAYOUT_Q6_K_PACKED */
#define IKC_MOE_FLAG_RENORM_TOPK UINT32_C(1)

#define IKC_MOE_MIN_EXPERTS      UINT32_C(2)
#define IKC_MOE_MAX_EXPERTS      UINT32_C(64)
#define IKC_MOE_MAX_TOPK         UINT32_C(8)
#define IKC_MOE_MAX_LAYERS       UINT32_C(256)
#define IKC_MOE_MAX_DIM          UINT32_C(32768)

enum {
    IKC_MOE_ROLE_ATTN_NORM = 0u,
    IKC_MOE_ROLE_WQ        = 1u,
    IKC_MOE_ROLE_WK        = 2u,
    IKC_MOE_ROLE_WV        = 3u,
    IKC_MOE_ROLE_WO        = 4u,
    IKC_MOE_ROLE_FFN_NORM  = 5u,
    IKC_MOE_ROLE_ROUTER    = 6u,
    IKC_MOE_ROLE_WGATE     = 7u,
    IKC_MOE_ROLE_WUP       = 8u,
    IKC_MOE_ROLE_WDOWN     = 9u
};

/* Exact 64-byte POD, zero padding, copied by value at kv_pool_create & stage_open. */
typedef struct IkcMoeManifest {
    uint32_t struct_size; /* sizeof(IkcMoeManifest) == 64 */
    uint32_t magic;       /* IKC_MOE_MANIFEST_MAGIC */
    uint32_t version;     /* IKC_MOE_MANIFEST_VERSION == 1 */
    uint32_t layout;      /* 3 (Q4_K) or 7 (Q6_K) */
    uint32_t n_layers;    /* total model layers in [1, 256] */
    uint32_t hidden;      /* multiple of 256, in [256, 32768] */
    uint32_t expert_ffn;  /* multiple of 256, in [256, 32768] */
    uint32_t n_heads;     /* n_heads * head_dim == hidden */
    uint32_t n_kv_heads;  /* n_heads % n_kv_heads == 0 */
    uint32_t head_dim;    /* even, in [2, 512] */
    uint32_t n_experts;   /* E in [2, 64] */
    uint32_t top_k;       /* K in [1, min(8, E)] */
    uint32_t flags;       /* bitmask: IKC_MOE_FLAG_RENORM_TOPK only */
    float    rms_eps;     /* positive finite (bit-checked) */
    float    rope_theta;  /* positive finite (bit-checked) */
    uint32_t seed;        /* deterministic fixture seed */
} IkcMoeManifest;

/* Positive finite IEEE-754 float: +subnormals and +normals only (no 0, -0, inf, NaN). */
static inline int ikc_moe_is_finite_pos(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u >= 1u && u < 0x7F800000u;
}

static inline int ikc_moe_row_bytes(uint32_t layout, uint32_t k_cols, size_t *out) {
    if (!out || k_cols == 0u || (k_cols % 256u) != 0u || k_cols > IKC_MOE_MAX_DIM) return 0;
    if (layout == IKC_MOE_LAYOUT_Q4_K) {
        *out = (size_t)(k_cols / 256u) * 144u;
        return 1;
    }
    if (layout == IKC_MOE_LAYOUT_Q6_K) {
        *out = (size_t)(k_cols / 256u) * 210u;
        return 1;
    }
    return 0;
}

static inline int ikc_moe_mat_bytes(uint32_t layout, uint32_t n_out, uint32_t k_cols,
                                    uint64_t *out) {
    size_t rb = 0;
    if (!out || n_out == 0u || !ikc_moe_row_bytes(layout, k_cols, &rb)) return 0;
    if ((uint64_t)n_out > UINT64_MAX / (uint64_t)rb) return 0;
    *out = (uint64_t)n_out * (uint64_t)rb;
    return 1;
}

static inline int ikc_moe_manifest_valid(const IkcMoeManifest *m,
                                         uint32_t layer_begin, uint32_t layer_end,
                                         uint32_t hidden, uint32_t kv_heads,
                                         uint32_t head_dim, uint32_t kv_dtype) {
    if (!m) return 0;
    if (m->struct_size != sizeof(*m) || m->magic != IKC_MOE_MANIFEST_MAGIC ||
        m->version != IKC_MOE_MANIFEST_VERSION) return 0;
    if (m->layout != IKC_MOE_LAYOUT_Q4_K && m->layout != IKC_MOE_LAYOUT_Q6_K) return 0;
    if ((m->flags & ~IKC_MOE_FLAG_RENORM_TOPK) != 0u) return 0;
    if (m->n_layers == 0u || m->n_layers > IKC_MOE_MAX_LAYERS) return 0;
    if (!(layer_begin < layer_end) || layer_end > m->n_layers) return 0;
    if (m->hidden != hidden || m->n_kv_heads != kv_heads || m->head_dim != head_dim) return 0;
    if (m->hidden == 0u || m->hidden > IKC_MOE_MAX_DIM || (m->hidden % 256u) != 0u) return 0;
    if (m->expert_ffn == 0u || m->expert_ffn > IKC_MOE_MAX_DIM || (m->expert_ffn % 256u) != 0u) return 0;
    if (m->head_dim < 2u || (m->head_dim % 2u) != 0u || m->head_dim > IKC_TF_MAX_HEAD_DIM) return 0;
    if (m->n_heads == 0u || m->n_kv_heads == 0u || (m->n_heads % m->n_kv_heads) != 0u) return 0;
    if ((uint64_t)m->n_heads * (uint64_t)m->head_dim != (uint64_t)m->hidden) return 0;
    if (m->n_experts < IKC_MOE_MIN_EXPERTS || m->n_experts > IKC_MOE_MAX_EXPERTS) return 0;
    if (m->top_k == 0u || m->top_k > IKC_MOE_MAX_TOPK || m->top_k > m->n_experts) return 0;
    if (kv_dtype != 1u && kv_dtype != 2u) return 0; /* ARC_DT_BF16==1, ARC_DT_FP16==2 */
    if (!ikc_moe_is_finite_pos(m->rms_eps) || !ikc_moe_is_finite_pos(m->rope_theta)) return 0;
    return 1;
}

static inline uint64_t ikc_moe_mix64(uint64_t z) {
    z += UINT64_C(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static inline uint64_t ikc_moe_splitmix64(uint64_t *state) {
    *state += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static inline uint64_t ikc_moe_tensor_seed(uint32_t seed, uint32_t layer_idx,
                                           uint32_t role, uint32_t expert_idx) {
    uint64_t h = ((uint64_t)seed << 32) ^ UINT64_C(0x494B4D4500000001);
    h = ikc_moe_mix64(h ^ (uint64_t)layer_idx);
    return ikc_moe_mix64(h ^ ((uint64_t)role << 16) ^ (uint64_t)expert_idx);
}

/* Portable FP64 sqrt for positive finite inputs in [256, 32768] (no <math.h>). */
static inline double ikc_moe_sqrt_pos_f64(double x) {
    double r = 64.0;
    int i;
    if (x <= 0.0) return 1.0;
    for (i = 0; i < 12; ++i) r = 0.5 * (r + x / r);
    return r;
}

static inline int ikc_moe_fill_norm(float *dst, uint32_t layer_idx, uint32_t role,
                                    uint32_t hidden, uint32_t seed) {
    uint64_t st;
    uint32_t k;
    if (!dst || hidden == 0u || hidden > IKC_MOE_MAX_DIM) return 0;
    st = ikc_moe_tensor_seed(seed, layer_idx, role, 0u);
    for (k = 0; k < hidden; ++k) {
        uint32_t u = (uint32_t)(ikc_moe_splitmix64(&st) >> 40);
        dst[k] = 0.85f + 0.30f * ((float)u * (1.0f / 16777216.0f));
    }
    return 1;
}

static inline int ikc_moe_fill_router(float *dst, uint32_t layer_idx,
                                      uint32_t n_experts, uint32_t hidden,
                                      uint32_t seed) {
    uint64_t st;
    uint32_t e, k;
    float scale;
    if (!dst || n_experts < IKC_MOE_MIN_EXPERTS || n_experts > IKC_MOE_MAX_EXPERTS ||
        hidden == 0u || hidden > IKC_MOE_MAX_DIM) return 0;
    scale = (float)(2.5 / ikc_moe_sqrt_pos_f64((double)hidden));
    st = ikc_moe_tensor_seed(seed, layer_idx, IKC_MOE_ROLE_ROUTER, 0u);
    for (e = 0; e < n_experts; ++e) {
        for (k = 0; k < hidden; ++k) {
            uint32_t u = (uint32_t)(ikc_moe_splitmix64(&st) >> 40);
            dst[(size_t)e * hidden + k] = ((float)u * (2.0f / 16777216.0f) - 1.0f) * scale;
        }
    }
    return 1;
}

static inline int ikc_moe_fill_qmat(uint8_t *dst, uint32_t layout,
                                    uint32_t n_out, uint32_t k_cols,
                                    uint32_t layer_idx, uint32_t role,
                                    uint32_t expert_idx, uint32_t seed) {
    size_t rb = 0;
    uint64_t base;
    uint32_t n;
    if (!dst || n_out == 0u || !ikc_moe_row_bytes(layout, k_cols, &rb)) return 0;
    base = ikc_moe_tensor_seed(seed, layer_idx, role, expert_idx);
    for (n = 0; n < n_out; ++n) {
        uint64_t h = ikc_moe_mix64(base ^ (uint64_t)n);
        uint32_t rseed = (uint32_t)(h ^ (h >> 32));
        uint8_t *row = dst + (size_t)n * rb;
        if (layout == IKC_MOE_LAYOUT_Q4_K) {
            if (!ikc_tf_q4_k_fill_row(row, layer_idx, k_cols, rseed)) return 0;
        } else {
            if (!ikc_q6_k_fill_row(row, layer_idx, k_cols, rseed)) return 0;
        }
    }
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* IKC_MOE_COMMON_H */
