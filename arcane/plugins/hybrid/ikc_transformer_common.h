/*
 * ikc_transformer_common.h — shared manifest packing, IEEE-754 RNE 16-bit
 * conversions, and Transformer block constants/geometry helpers for Hybrid
 * Phase 2C across all four plugins and tests.
 *
 * Pure C99 and C++ compatible; depends only on <stddef.h>, <stdint.h>, <string.h>
 * (no <math.h> required). Backward compatible with Phase 2A/2B manifests:
 * reserved == 0 -> layout 1 (Q8_0), mode 0; reserved == 3 -> layout 3 (Q4_K), mode 0.
 */
#ifndef IKC_TRANSFORMER_COMMON_H
#define IKC_TRANSFORMER_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define IKC_STAGE_MODE_MATVEC 0u
#define IKC_STAGE_MODE_TRANSFORMER 1u

#define IKC_MANIFEST_PACK_RESERVED(layout, mode) \
    (((uint32_t)(mode) << 16) | ((uint32_t)(layout) & 0xFFFFu))
#define IKC_MANIFEST_LAYOUT_FIELD(reserved) ((uint32_t)(reserved) & 0xFFFFu)
#define IKC_MANIFEST_MODE_FIELD(reserved) (((uint32_t)(reserved) >> 16) & 0xFFFFu)

#define IKC_TF_RMS_EPS 1e-5f
#define IKC_TF_ROPE_THETA 10000.0f
#define IKC_TF_MAX_HEAD_DIM 512u

enum {
    IKC_TF_ROLE_ATTN_NORM = 0u,
    IKC_TF_ROLE_WQ = 1u,
    IKC_TF_ROLE_WK = 2u,
    IKC_TF_ROLE_WV = 3u,
    IKC_TF_ROLE_WO = 4u,
    IKC_TF_ROLE_FFN_NORM = 5u,
    IKC_TF_ROLE_WGATE = 6u,
    IKC_TF_ROLE_WUP = 7u,
    IKC_TF_ROLE_WDOWN = 8u
};

/* Per-layer quantized weight slots inside a stage layer's 7 matrices. */
enum {
    IKC_TF_M_WQ = 0,
    IKC_TF_M_WK,
    IKC_TF_M_WV,
    IKC_TF_M_WO,
    IKC_TF_M_WGATE,
    IKC_TF_M_WUP,
    IKC_TF_M_WDOWN,
    IKC_TF_M_COUNT
};

/* Decode reserved into layout/mode: returns 1 on success, 0 on invalid.
 * Layout field: 0->1 (Q8_0), 3->3 (Q4_K), 7->7 (Q6_K), else invalid.
 * Mode field: 0->MATVEC, 1->TRANSFORMER (only layout 3 or 7), else invalid. */
static inline int ikc_tf_decode_reserved(uint32_t reserved, uint32_t *layout_out,
                                         uint32_t *mode_out) {
    uint32_t lf = IKC_MANIFEST_LAYOUT_FIELD(reserved);
    uint32_t mf = IKC_MANIFEST_MODE_FIELD(reserved);
    uint32_t layout = 0, mode = 0;
    if (lf == 0u) layout = 1u;
    else if (lf == 3u) layout = 3u;
    else if (lf == 7u) layout = 7u;
    else return 0;
    if (mf == IKC_STAGE_MODE_MATVEC) mode = IKC_STAGE_MODE_MATVEC;
    else if (mf == IKC_STAGE_MODE_TRANSFORMER && (layout == 3u || layout == 7u))
        mode = IKC_STAGE_MODE_TRANSFORMER;
    else return 0;
    if (layout_out) *layout_out = layout;
    if (mode_out) *mode_out = mode;
    return 1;
}

/* Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (normals,
 * subnormals, +-0, +-Inf, quiet NaN preserving top payload bits). */
static inline uint16_t ikc_tf_fp32_to_fp16(float x) {
    uint32_t u, sign, exp, mant, full;
    int32_t e;
    memcpy(&u, &x, sizeof(u));
    sign = (u >> 16) & 0x8000u;
    exp = (u >> 23) & 0xFFu;
    mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | (mant >> 13) | 0x0200u);
    }
    if (exp == 0u) return (uint16_t)sign; /* FP32 subnormal < 2^-126 -> +-0 in FP16 */
    e = (int32_t)exp - 127;
    if (e > 15) return (uint16_t)(sign | 0x7C00u);
    full = 0x800000u | mant;
    if (e >= -14) {
        uint32_t sig = full >> 13;
        uint32_t rem = full & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (sig & 1u))) sig += 1u;
        if (sig >= 2048u) { sig = 1024u; e += 1; }
        if (e > 15) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | ((uint32_t)(e + 15) << 10) | (sig & 0x3FFu));
    }
    if (e < -25) return (uint16_t)sign;
    {
        uint32_t shift = (uint32_t)(-e - 1); /* 14..24 */
        uint32_t base = full >> shift;
        uint32_t rem = full & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (base & 1u))) base += 1u;
        return (uint16_t)(sign | base); /* base == 1024 -> 0x0400 min normal */
    }
}

static inline float ikc_tf_fp16_to_fp32(uint16_t h) {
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

/* Exact IEEE-754 binary32 -> bfloat16 round-to-nearest-even. BF16 shares FP32's
 * exponent width/bias so subnormal and normal rounding are one integer step. */
static inline uint16_t ikc_tf_fp32_to_bf16(float x) {
    uint32_t u, r;
    memcpy(&u, &x, sizeof(u));
    if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u)
        return (uint16_t)((u >> 16) | 0x0040u);
    r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static inline float ikc_tf_bf16_to_fp32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* Deterministic role-seed mixer (integer-only, C99/C++ identical). */
static inline uint32_t ikc_tf_role_seed(uint32_t base_seed, uint32_t role) {
    uint32_t z = base_seed ^ (role * 0x9E3779B9u + 0x7F4A7C15u);
    z ^= z >> 16;
    z *= 0x85EBCA6Bu;
    z ^= z >> 13;
    z *= 0xC2B2AE35u;
    return z ^ (z >> 16);
}

static inline uint32_t ikc_tf_norm_prng_(uint32_t *state) {
    uint32_t z = (*state += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}

/* Deterministic per-element norm weights in [0.85f, 1.15f). */
static inline void ikc_tf_fill_norm(float *dst, uint32_t layer_idx, uint32_t role,
                                    uint32_t hidden, uint32_t seed) {
    uint32_t state, i;
    if (!dst || !hidden) return;
    state = ikc_tf_role_seed(seed ^ (layer_idx * 0x85EBCA6Bu) ^ (hidden * 0xC2B2AE35u),
                             role ^ 0xA5A5u);
    for (i = 0; i < hidden; ++i) {
        uint32_t u = ikc_tf_norm_prng_(&state) >> 8; /* 24-bit */
        /* 0.85 + 0.30 * u / 2^24 in [0.85, 1.15). */
        dst[i] = 0.85f + 0.30f * ((float)u * (1.0f / 16777216.0f));
    }
}

static inline int ikc_tf_shape_valid(uint32_t hidden, uint32_t kv_heads,
                                     uint32_t head_dim, uint32_t kv_dtype) {
    uint32_t n_heads;
    if (!(hidden > 0u && hidden <= 32768u && (hidden % 256u) == 0u)) return 0;
    if (!(head_dim >= 2u && (head_dim % 2u) == 0u && head_dim <= IKC_TF_MAX_HEAD_DIM))
        return 0;
    if ((hidden % head_dim) != 0u) return 0;
    n_heads = hidden / head_dim;
    if (!(kv_heads > 0u && (n_heads % kv_heads) == 0u)) return 0;
    return kv_dtype == 1u || kv_dtype == 2u; /* ARC_DT_BF16 == 1, ARC_DT_FP16 == 2 */
}

static inline uint32_t ikc_tf_ffn_dim(uint32_t hidden) {
    return hidden;
}

static inline uint32_t ikc_tf_w_prng_(uint32_t *state) {
    uint32_t z = (*state += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}

/* Centered deterministic Q4_K row fixture for Transformer mode (mode 1).
 * Uses exact GGML block_q4_K layout (144 B per 256 columns). Per group of 32,
 * dmin = 16*d (exact FP16 exponent +4) and 6-bit min[g] is chosen from the
 * group's sum(q) so dmin*min[g] cancels the positive mean of d*scale*q. This
 * keeps unit-RMS projection std ~0.5-0.6 without DC runaway across residual
 * layers, while mode 0 keeps ikc_q4_k_fill_layer byte-identical. */
static inline int ikc_tf_q4_k_fill_row(uint8_t *dst, uint32_t layer_idx,
                                       uint32_t k_cols, uint32_t seed) {
    static const uint16_t d_choices[6] = {
        0x0A00u, 0x0A40u, 0x0A80u, 0x0AC0u, 0x0B00u, 0x0B40u
    };
    uint32_t state, b, blocks;
    if (!dst || k_cols == 0u || (k_cols % 256u) != 0u || k_cols > 32768u) return 0;
    state = (layer_idx * 0x9E3779B9u) ^ (k_cols * 0x85EBCA6Bu) ^
            (seed * 0xC2B2AE35u) ^ 0x51ED270Bu;
    blocks = k_cols / 256u;
    for (b = 0; b < blocks; ++b) {
        uint8_t *blk = dst + (size_t)b * 144u;
        uint8_t *sc = blk + 4u;
        uint8_t *qs = blk + 16u;
        uint16_t d = d_choices[ikc_tf_w_prng_(&state) % 6u];
        uint16_t dmin = (uint16_t)(d + 0x1000u); /* 16*d exact */
        uint32_t s[8], m[8], g;
        uint8_t qgrp[8][32];
        blk[0] = (uint8_t)(d & 0xFFu);
        blk[1] = (uint8_t)(d >> 8);
        blk[2] = (uint8_t)(dmin & 0xFFu);
        blk[3] = (uint8_t)(dmin >> 8);
        for (g = 0; g < 4u; ++g) {
            s[g] = 1u + (ikc_tf_w_prng_(&state) % 63u);
            s[g + 4u] = 16u + (ikc_tf_w_prng_(&state) % 48u);
        }
        for (g = 0; g < 8u; ++g) {
            uint32_t sum_q = 0u, l, min_g;
            for (l = 0; l < 32u; ++l) {
                uint32_t q = ikc_tf_w_prng_(&state) & 15u;
                qgrp[g][l] = (uint8_t)q;
                sum_q += q;
            }
            /* min[g] = round(scale[g] * sum_q / (16*32)) clamped to [0,63]. */
            min_g = (s[g] * sum_q + 256u) / 512u;
            if (min_g > 63u) min_g = 63u;
            m[g] = min_g;
        }
        /* Pack full 12-byte 6-bit scale/min encoding (GGML block_q4_K). */
        for (g = 0; g < 4u; ++g) {
            sc[g] = (uint8_t)((s[g] & 63u) | ((s[g + 4u] >> 4) << 6));
            sc[g + 4u] = (uint8_t)((m[g] & 63u) | (((m[g + 4u] >> 4) & 3u) << 6));
            sc[g + 8u] = (uint8_t)((s[g + 4u] & 15u) | ((m[g + 4u] & 15u) << 4));
        }
        /* qs byte (g/2)*32 + l holds low nibble of group 2*p and high of 2*p+1. */
        for (g = 0; g < 4u; ++g) {
            uint32_t l;
            for (l = 0; l < 32u; ++l)
                qs[g * 32u + l] = (uint8_t)(qgrp[2u * g][l] | (qgrp[2u * g + 1u][l] << 4));
        }
    }
    return 1;
}

#endif /* IKC_TRANSFORMER_COMMON_H */
