/*
 * SPDX-License-Identifier: MIT-0
 *
 * k6_swar_wave.c — Pure ISO C99 freestanding reference oracle for K6.
 * Zero heap, zero libm, zero libc calls (<stddef.h>, <stdint.h>, <limits.h> only).
 * Strictly unsigned shifts throughout (zero undefined behavior).
 */

#include "k6_swar_wave.h"

#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/* =========================================================================
 * Internal Byte-Copy & Constant Helpers (Avoids string.h / libc)
 * ========================================================================= */

static void k6sw_copy4(void *dst, const void *src) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    d[0] = s[0];
    d[1] = s[1];
    d[2] = s[2];
    d[3] = s[3];
}

uint32_t k6sw_f32_to_bits(float v) {
    uint32_t b = 0u;
    k6sw_copy4(&b, &v);
    return b;
}

float k6sw_bits_to_f32(uint32_t b) {
    float v = 0.0f;
    k6sw_copy4(&v, &b);
    return v;
}

const char *k6sw_status_str(k6sw_status_t st) {
    switch (st) {
        case K6SW_OK:                    return "K6SW_OK";
        case K6SW_ERR_NULL_PTR:          return "K6SW_ERR_NULL_PTR";
        case K6SW_ERR_INVALID_ARG:       return "K6SW_ERR_INVALID_ARG";
        case K6SW_ERR_MISSING_DIALECT:   return "K6SW_ERR_MISSING_DIALECT";
        case K6SW_ERR_AMBIGUOUS_DIALECT: return "K6SW_ERR_AMBIGUOUS_DIALECT";
        case K6SW_ERR_UNKNOWN_DIALECT:   return "K6SW_ERR_UNKNOWN_DIALECT";
        case K6SW_ERR_DIALECT_MISMATCH:  return "K6SW_ERR_DIALECT_MISMATCH";
        case K6SW_ERR_NAN_SCALE:         return "K6SW_ERR_NAN_SCALE";
        case K6SW_ERR_BAD_XE_CORES:      return "K6SW_ERR_BAD_XE_CORES";
        case K6SW_ERR_BAD_K_DIM:         return "K6SW_ERR_BAD_K_DIM";
        case K6SW_ERR_BAD_K_TILE:        return "K6SW_ERR_BAD_K_TILE";
        case K6SW_ERR_BAD_GRF:           return "K6SW_ERR_BAD_GRF";
        case K6SW_ERR_BAD_SIMD:          return "K6SW_ERR_BAD_SIMD";
        case K6SW_ERR_BAD_WG_SIZE:       return "K6SW_ERR_BAD_WG_SIZE";
        case K6SW_ERR_XE2_GRF256_WG512:  return "K6SW_ERR_XE2_GRF256_WG512";
        case K6SW_ERR_XE2_GRF128_WG1024: return "K6SW_ERR_XE2_GRF128_WG1024";
        case K6SW_ERR_OVERFLOW:          return "K6SW_ERR_OVERFLOW";
        case K6SW_ERR_OUT_OF_RANGE:      return "K6SW_ERR_OUT_OF_RANGE";
        case K6SW_ERR_INVALID_PLAN:      return "K6SW_ERR_INVALID_PLAN";
        default:                         return "K6SW_ERR_UNKNOWN";
    }
}

const char *k6sw_fp8_dialect_str(k6sw_fp8_dialect_t dialect) {
    switch (dialect) {
        case K6SW_FP8_DIALECT_NONE:      return "none";
        case K6SW_FP8_DIALECT_E4M3FN:    return "fp8_e4m3fn";
        case K6SW_FP8_DIALECT_E4M3FNUZ:  return "fp8_e4m3fnuz";
        case K6SW_FP8_DIALECT_AMBIGUOUS: return "fp8_ambiguous";
        default:                         return "unknown";
    }
}

uint32_t k6sw_fp16_bits_to_fp32_bits(uint16_t fp16_bits) {
    uint32_t h    = (uint32_t)fp16_bits;
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;

    if (exp == 0u) {
        uint32_t e = 113u; /* 127 - 14 */
        if (mant == 0u) {
            return sign; /* +/-0.0 preserved */
        }
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            e--;
        }
        mant &= 0x03FFu;
        return sign | (e << 23) | (mant << 13);
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return sign | K6SW_FP32_POS_INF;
        }
        return K6SW_FP32_QNAN;
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

uint32_t k6sw_fp32_bits_mul_pow2(uint32_t fp32_bits, int32_t exp2_delta) {
    uint32_t sign = fp32_bits & 0x80000000u;
    uint32_t exp  = (fp32_bits >> 23) & 0xFFu;
    uint32_t mant = fp32_bits & 0x007FFFFFu;
    int32_t  new_e = 0;
    uint32_t sig   = 0u;

    if (exp == 0xFFu) {
        return (mant != 0u) ? K6SW_FP32_QNAN : fp32_bits;
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return sign; /* +/-0.0 stays +/-0.0 */
        }
        /* Normalize FP32 subnormal into implicit-1 24-bit significand. */
        new_e = 1;
        sig = mant;
        while ((sig & 0x00800000u) == 0u) {
            sig <<= 1;
            new_e--;
        }
    } else {
        new_e = (int32_t)exp;
        sig = 0x00800000u | mant;
    }

    /* Use int64_t to prevent signed overflow for extreme exp2_delta inputs. */
    {
        int64_t target_e = (int64_t)new_e + (int64_t)exp2_delta;
        if (target_e >= 255) {
            return sign | K6SW_FP32_POS_INF;
        }
        if (target_e >= 1) {
            return sign | ((uint32_t)target_e << 23) | (sig & 0x007FFFFFu);
        }
        {
            int64_t rshift = 1 - target_e;
            uint32_t rs = 0u;
            uint32_t q = 0u;
            uint32_t rem = 0u;
            uint32_t half = 0u;
            if (rshift > 25) {
                return sign; /* Underflows cleanly to +/-0.0 */
            }
            rs = (uint32_t)rshift;
            q = sig >> rs;
            rem = sig & ((1u << rs) - 1u);
            half = 1u << (rs - 1u);
            if (rem > half || (rem == half && (q & 1u) != 0u)) {
                q++;
            }
            return sign | q; /* Carry into bit 23 naturally yields min normal */
        }
    }
}

/* =========================================================================
 * 1. Branchless 3-Op SWAR MXFP4 (E2M1) + UE8M0 Exponent-Bias Fold
 * ========================================================================= */

/*
 * Scatter 4 low nibbles (bits [15:0]) into four 16-bit lanes of uint64_t,
 * then apply the branchless 3-op SWAR E2M1 -> FP16 (* 2^-14) bit transform:
 *   Op 1: (x << 12) & 0x8000...  (S  -> bit 15)
 *   Op 2: (x <<  9) & 0x0E00...  (EM -> bits [11:9])
 *   Op 3: |                      (merge; +/-0.5 emitted as 0x0200/0x8200)
 */
static uint64_t k6sw_swar_e2m1_x4_to_fp16_scaled_u64(uint32_t packed_16) {
    uint64_t x = (uint64_t)(packed_16 & 0xFFFFu);
    x = (x | (x << 24)) & 0x000000FF000000FFULL;
    x = (x | (x << 12)) & 0x000F000F000F000FULL;
    return ((x << 12) & 0x8000800080008000ULL) |
           ((x << 9)  & 0x0E000E000E000E00ULL);
}

/*
 * Scatter 2 low nibbles (bits [7:0]) into two 32-bit lanes of uint64_t,
 * then apply the branchless 3-op SWAR E2M1 -> FP32 (* 2^-126) bit transform:
 *   Op 1: (x << 28) & 0x80000000...  (S  -> bit 31)
 *   Op 2: (x << 22) & 0x01C00000...  (EM -> bits [24:22])
 *   Op 3: |                          (merge; +/-0.5 emitted as 0x00400000/0x80400000)
 */
static uint64_t k6sw_swar_e2m1_x2_to_fp32_scaled_u64(uint32_t packed_8) {
    uint64_t x = (uint64_t)(packed_8 & 0xFFu);
    x = (x | (x << 28)) & 0x0000000F0000000FULL;
    return ((x << 28) & 0x8000000080000000ULL) |
           ((x << 22) & 0x01C0000001C00000ULL);
}

uint32_t k6sw_swar_mxfp4_pair_to_fp16x2_scaled(uint32_t pair_byte) {
    uint32_t x = (pair_byte & 0x0Fu) | ((pair_byte & 0xF0u) << 12);
    return ((x << 12) & 0x80008000u) | ((x << 9) & 0x0E000E00u);
}

k6sw_status_t k6sw_swar_mxfp4_x8_to_fp16_scaled_bits(uint32_t packed_8,
                                                     uint16_t out_fp16[8]) {
    uint64_t lo4 = 0u;
    uint64_t hi4 = 0u;

    if (out_fp16 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }

    lo4 = k6sw_swar_e2m1_x4_to_fp16_scaled_u64(packed_8 & 0xFFFFu);
    hi4 = k6sw_swar_e2m1_x4_to_fp16_scaled_u64((packed_8 >> 16) & 0xFFFFu);

    out_fp16[0] = (uint16_t)(lo4 & 0xFFFFu);
    out_fp16[1] = (uint16_t)((lo4 >> 16) & 0xFFFFu);
    out_fp16[2] = (uint16_t)((lo4 >> 32) & 0xFFFFu);
    out_fp16[3] = (uint16_t)((lo4 >> 48) & 0xFFFFu);
    out_fp16[4] = (uint16_t)(hi4 & 0xFFFFu);
    out_fp16[5] = (uint16_t)((hi4 >> 16) & 0xFFFFu);
    out_fp16[6] = (uint16_t)((hi4 >> 32) & 0xFFFFu);
    out_fp16[7] = (uint16_t)((hi4 >> 48) & 0xFFFFu);
    return K6SW_OK;
}

k6sw_status_t k6sw_swar_mxfp4_x8_to_fp32_scaled_bits(uint32_t packed_8,
                                                     uint32_t out_fp32[8]) {
    uint64_t p0 = 0u;
    uint64_t p1 = 0u;
    uint64_t p2 = 0u;
    uint64_t p3 = 0u;

    if (out_fp32 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }

    p0 = k6sw_swar_e2m1_x2_to_fp32_scaled_u64(packed_8 & 0xFFu);
    p1 = k6sw_swar_e2m1_x2_to_fp32_scaled_u64((packed_8 >> 8) & 0xFFu);
    p2 = k6sw_swar_e2m1_x2_to_fp32_scaled_u64((packed_8 >> 16) & 0xFFu);
    p3 = k6sw_swar_e2m1_x2_to_fp32_scaled_u64((packed_8 >> 24) & 0xFFu);

    out_fp32[0] = (uint32_t)(p0 & 0xFFFFFFFFu);
    out_fp32[1] = (uint32_t)((p0 >> 32) & 0xFFFFFFFFu);
    out_fp32[2] = (uint32_t)(p1 & 0xFFFFFFFFu);
    out_fp32[3] = (uint32_t)((p1 >> 32) & 0xFFFFFFFFu);
    out_fp32[4] = (uint32_t)(p2 & 0xFFFFFFFFu);
    out_fp32[5] = (uint32_t)((p2 >> 32) & 0xFFFFFFFFu);
    out_fp32[6] = (uint32_t)(p3 & 0xFFFFFFFFu);
    out_fp32[7] = (uint32_t)((p3 >> 32) & 0xFFFFFFFFu);
    return K6SW_OK;
}

static k6sw_status_t k6sw_ue8m0_fold_common(uint8_t e8m0,
                                            int32_t bias_fold,
                                            k6sw_folded_scale_t *out_scale) {
    uint32_t total_biased = 0u;
    uint32_t b1 = 0u;
    uint32_t b2 = 0u;

    if (out_scale == NULL) {
        return K6SW_ERR_NULL_PTR;
    }

    if (e8m0 == K6SW_UE8M0_NAN) {
        out_scale->unbiased_exp      = 0;
        out_scale->scale_direct_bits = K6SW_FP32_QNAN;
        out_scale->scale_s1_bits     = K6SW_FP32_QNAN;
        out_scale->scale_s2_bits     = K6SW_FP32_QNAN;
        out_scale->e8m0              = e8m0;
        out_scale->bias_fold         = (uint8_t)bias_fold;
        out_scale->direct_valid      = 0u;
        out_scale->is_nan            = 1u;
        return K6SW_OK;
    }

    /*
     * Desired combined exponent: (e8m0 - 127) + bias_fold.
     * Single normal FP32 biased exponent: b = e8m0 + bias_fold in [1..254].
     * Split normal pair: (b1 - 127) + (b2 - 127) = (e8m0 - 127) + bias_fold
     *   => b1 + b2 = e8m0 + bias_fold + 127.
     * For bias_fold = 14:  sum in [141..395] -> b1, b2 in [70..198] (strictly normal).
     * For bias_fold = 126: sum in [253..507] -> b1, b2 in [126..254] (strictly normal).
     */
    total_biased = (uint32_t)e8m0 + (uint32_t)bias_fold + 127u;
    b1 = total_biased >> 1;
    b2 = total_biased - b1;

    out_scale->unbiased_exp  = ((int32_t)e8m0 - K6SW_UE8M0_BIAS) + bias_fold;
    out_scale->scale_s1_bits = b1 << 23;
    out_scale->scale_s2_bits = b2 << 23;
    out_scale->e8m0          = e8m0;
    out_scale->bias_fold     = (uint8_t)bias_fold;
    out_scale->is_nan        = 0u;

    {
        uint32_t single_b = (uint32_t)e8m0 + (uint32_t)bias_fold;
        if (single_b >= 1u && single_b <= 254u) {
            out_scale->direct_valid      = 1u;
            out_scale->scale_direct_bits = single_b << 23;
        } else {
            out_scale->direct_valid      = 0u;
            out_scale->scale_direct_bits = 0u;
        }
    }
    return K6SW_OK;
}

k6sw_status_t k6sw_ue8m0_fold_fp16_scale(uint8_t e8m0,
                                         k6sw_folded_scale_t *out_scale) {
    return k6sw_ue8m0_fold_common(e8m0, K6SW_E2M1_FP16_BIAS_FOLD, out_scale);
}

k6sw_status_t k6sw_ue8m0_fold_fp32_scale(uint8_t e8m0,
                                         k6sw_folded_scale_t *out_scale) {
    return k6sw_ue8m0_fold_common(e8m0, K6SW_E2M1_FP32_BIAS_FOLD, out_scale);
}

k6sw_status_t k6sw_mxfp4_apply_ue8m0_from_fp16_scaled(
    const uint16_t scaled_fp16[8],
    uint8_t e8m0,
    uint32_t out_fp32[8]) {
    size_t i = 0u;
    int32_t exp_delta = 0;

    if (scaled_fp16 == NULL || out_fp32 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    if (e8m0 == K6SW_UE8M0_NAN) {
        for (i = 0u; i < 8u; i++) {
            out_fp32[i] = K6SW_FP32_QNAN;
        }
        return K6SW_OK;
    }

    exp_delta = ((int32_t)e8m0 - K6SW_UE8M0_BIAS) + K6SW_E2M1_FP16_BIAS_FOLD;
    for (i = 0u; i < 8u; i++) {
        uint32_t f32_scaled = k6sw_fp16_bits_to_fp32_bits(scaled_fp16[i]);
        out_fp32[i] = k6sw_fp32_bits_mul_pow2(f32_scaled, exp_delta);
    }
    return K6SW_OK;
}

k6sw_status_t k6sw_swar_mxfp4_x8_to_fp32_bits_ue8m0(uint32_t packed_8,
                                                    uint8_t e8m0,
                                                    uint32_t out_fp32[8]) {
    uint32_t scaled[8];
    size_t i = 0u;
    int32_t exp_delta = 0;

    if (out_fp32 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    if (e8m0 == K6SW_UE8M0_NAN) {
        for (i = 0u; i < 8u; i++) {
            out_fp32[i] = K6SW_FP32_QNAN;
        }
        return K6SW_OK;
    }

    (void)k6sw_swar_mxfp4_x8_to_fp32_scaled_bits(packed_8, scaled);
    exp_delta = ((int32_t)e8m0 - K6SW_UE8M0_BIAS) + K6SW_E2M1_FP32_BIAS_FOLD;
    for (i = 0u; i < 8u; i++) {
        out_fp32[i] = k6sw_fp32_bits_mul_pow2(scaled[i], exp_delta);
    }
    return K6SW_OK;
}

k6sw_status_t k6sw_mxfp4_decode_block32_fp32_bits(
    const uint8_t block[K6SW_MXFP4_BLOCK_BYTES],
    uint32_t reject_nan_scale,
    uint32_t out_fp32[K6SW_MXFP4_BLOCK_ELEMS]) {
    uint8_t e8m0 = 0u;
    size_t d = 0u;

    if (block == NULL || out_fp32 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    e8m0 = block[0];
    if (reject_nan_scale != 0u && e8m0 == K6SW_UE8M0_NAN) {
        return K6SW_ERR_NAN_SCALE; /* Fail-closed: out_fp32 untouched */
    }

    for (d = 0u; d < K6SW_MXFP4_DWORDS_PER_BLOCK; d++) {
        size_t off = 1u + d * 4u;
        uint32_t packed = ((uint32_t)block[off]) |
                          ((uint32_t)block[off + 1u] << 8) |
                          ((uint32_t)block[off + 2u] << 16) |
                          ((uint32_t)block[off + 3u] << 24);
        (void)k6sw_swar_mxfp4_x8_to_fp32_bits_ue8m0(packed, e8m0, &out_fp32[d * 8u]);
    }
    return K6SW_OK;
}

/* =========================================================================
 * 2. Branchless SWAR FP8 Unpackers (Fail-Closed Dialect Enforcement)
 * ========================================================================= */

static k6sw_status_t k6sw_validate_single_fp8_dialect(k6sw_fp8_dialect_t d) {
    if (d == K6SW_FP8_DIALECT_NONE) {
        return K6SW_ERR_MISSING_DIALECT;
    }
    if (d == K6SW_FP8_DIALECT_AMBIGUOUS) {
        return K6SW_ERR_AMBIGUOUS_DIALECT;
    }
    if (d != K6SW_FP8_DIALECT_E4M3FN && d != K6SW_FP8_DIALECT_E4M3FNUZ) {
        return K6SW_ERR_UNKNOWN_DIALECT;
    }
    return K6SW_OK;
}

k6sw_status_t k6sw_validate_fp8_dialect(k6sw_fp8_dialect_t src_dialect,
                                        k6sw_fp8_dialect_t expected_dialect) {
    k6sw_status_t st = k6sw_validate_single_fp8_dialect(src_dialect);
    if (st != K6SW_OK) {
        return st;
    }
    st = k6sw_validate_single_fp8_dialect(expected_dialect);
    if (st != K6SW_OK) {
        return st;
    }
    if (src_dialect != expected_dialect) {
        return K6SW_ERR_DIALECT_MISMATCH;
    }
    return K6SW_OK;
}

k6sw_status_t k6sw_fp8_dialect_scale_bits(k6sw_fp8_dialect_t dialect,
                                          uint32_t *out_fp16_fold_f32_bits,
                                          uint32_t *out_fp32_fold_f32_bits) {
    k6sw_status_t st = K6SW_OK;

    if (out_fp16_fold_f32_bits == NULL || out_fp32_fold_f32_bits == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_single_fp8_dialect(dialect);
    if (st != K6SW_OK) {
        return st; /* Fail-closed: outputs untouched */
    }
    if (dialect == K6SW_FP8_DIALECT_E4M3FN) {
        *out_fp16_fold_f32_bits = (uint32_t)(127 + K6SW_E4M3FN_FP16_BIAS_FOLD) << 23;   /* 256.0f */
        *out_fp32_fold_f32_bits = (uint32_t)(127 + K6SW_E4M3FN_FP32_BIAS_FOLD) << 23;   /* 2^120  */
    } else {
        *out_fp16_fold_f32_bits = (uint32_t)(127 + K6SW_E4M3FNUZ_FP16_BIAS_FOLD) << 23; /* 128.0f */
        *out_fp32_fold_f32_bits = (uint32_t)(127 + K6SW_E4M3FNUZ_FP32_BIAS_FOLD) << 23; /* 2^119  */
    }
    return K6SW_OK;
}

/* Scatter 4 packed bytes [31:0] into 4 x 16-bit lanes of uint64_t. */
static uint64_t k6sw_scatter_4b_to_u16x4(uint32_t packed_4) {
    uint64_t x = (uint64_t)packed_4;
    x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x << 8))  & 0x00FF00FF00FF00FFULL;
    return x;
}

/* Scatter 2 packed bytes [15:0] into 2 x 32-bit lanes of uint64_t. */
static uint64_t k6sw_scatter_2b_to_u32x2(uint32_t packed_2) {
    uint64_t x = (uint64_t)(packed_2 & 0xFFFFu);
    return (x | (x << 24)) & 0x000000FF000000FFULL;
}

/* Branchless 4-lane SWAR E4M3FN / E4M3FNUZ -> scaled FP16 bits. */
static uint64_t k6sw_swar_e4m3_x4_to_fp16_scaled_u64(uint32_t packed_4,
                                                     k6sw_fp8_dialect_t dialect) {
    uint64_t x   = k6sw_scatter_4b_to_u16x4(packed_4);
    uint64_t mag = x & 0x007F007F007F007FULL;
    uint64_t raw = ((x & 0x0080008000800080ULL) << 8) | (mag << 7);
    uint64_t nan_mask = 0u;

    if (dialect == K6SW_FP8_DIALECT_E4M3FN) {
        /* NaN iff mag == 0x7F (0x7F and 0xFF). 0x80 stays -0.0 (0x8000). */
        uint64_t nf = (mag + 0x0001000100010001ULL) & 0x0080008000800080ULL;
        nan_mask = (nf >> 7) * 0xFFFFULL;
    } else {
        /* E4M3FNUZ: NaN iff byte == 0x80. 0x7F/0xFF stay finite +/-240*2^-7. */
        uint64_t diff = x ^ 0x0080008000800080ULL;
        uint64_t nf = (0x0100010001000100ULL - diff) & 0x0100010001000100ULL;
        nan_mask = (nf >> 8) * 0xFFFFULL;
    }
    return (raw & ~nan_mask) | (0x7E007E007E007E00ULL & nan_mask);
}

/* Branchless 4-lane SWAR E4M3FN / E4M3FNUZ -> exact unscaled FP16 bits. */
static uint64_t k6sw_swar_e4m3_x4_to_fp16_unscaled_u64(uint32_t packed_4,
                                                       k6sw_fp8_dialect_t dialect) {
    uint64_t x    = k6sw_scatter_4b_to_u16x4(packed_4);
    uint64_t sign = (x & 0x0080008000800080ULL) << 8;
    uint64_t mag  = x & 0x007F007F007F007FULL;
    uint64_t exp  = (mag >> 3) & 0x000F000F000F000FULL;
    uint64_t mant = mag & 0x0007000700070007ULL;
    uint64_t bias_shift = (dialect == K6SW_FP8_DIALECT_E4M3FN)
        ? 0x0008000800080008ULL
        : 0x0007000700070007ULL;
    uint64_t norm_bits = ((exp + bias_shift) << 10) | (mant << 7);

    /* Branchless 3-bit subnormal normalization across 4 x 16-bit lanes. */
    uint64_t b2 = (mant >> 2) & 0x0001000100010001ULL;
    uint64_t b1 = (mant >> 1) & 0x0001000100010001ULL;
    uint64_t s  = 0x0002000200020002ULL - (b2 | b1) - b2; /* 2, 1, or 0 */
    uint64_t m_s0 = b2 * 0x0003ULL;
    uint64_t m_s1 = (b1 & (b2 ^ 0x0001000100010001ULL)) * 0x0003ULL;
    uint64_t sub_e = (bias_shift - s) << 10;
    uint64_t sub_m = ((mant & m_s0) | ((mant << 1) & m_s1)) << 8;
    uint64_t sub_bits = sub_e | sub_m;

    /* Per-lane masks with zero cross-lane carry. */
    uint64_t exp_nz_flag  = ((exp + 0x000F000F000F000FULL) & 0x0010001000100010ULL) >> 4;
    uint64_t mant_nz_flag = ((mant + 0x0007000700070007ULL) & 0x0008000800080008ULL) >> 3;
    uint64_t norm_mask    = exp_nz_flag * 0xFFFFULL;
    uint64_t sub_mask     = (~norm_mask) & (mant_nz_flag * 0xFFFFULL);
    uint64_t finite       = sign | (norm_bits & norm_mask) | (sub_bits & sub_mask);
    uint64_t nan_mask     = 0u;

    if (dialect == K6SW_FP8_DIALECT_E4M3FN) {
        uint64_t nf = (mag + 0x0001000100010001ULL) & 0x0080008000800080ULL;
        nan_mask = (nf >> 7) * 0xFFFFULL;
    } else {
        uint64_t diff = x ^ 0x0080008000800080ULL;
        uint64_t nf = (0x0100010001000100ULL - diff) & 0x0100010001000100ULL;
        nan_mask = (nf >> 8) * 0xFFFFULL;
    }
    return (finite & ~nan_mask) | (0x7E007E007E007E00ULL & nan_mask);
}

/* Branchless 2-lane SWAR E4M3FN / E4M3FNUZ -> scaled FP32 bits. */
static uint64_t k6sw_swar_e4m3_x2_to_fp32_scaled_u64(uint32_t packed_2,
                                                     k6sw_fp8_dialect_t dialect) {
    uint64_t x   = k6sw_scatter_2b_to_u32x2(packed_2);
    uint64_t mag = x & 0x0000007F0000007FULL;
    uint64_t raw = ((x & 0x0000008000000080ULL) << 24) | (mag << 20);
    uint64_t nan_mask = 0u;

    if (dialect == K6SW_FP8_DIALECT_E4M3FN) {
        uint64_t nf = (mag + 0x0000000100000001ULL) & 0x0000008000000080ULL;
        nan_mask = (nf >> 7) * 0xFFFFFFFFULL;
    } else {
        uint64_t diff = x ^ 0x0000008000000080ULL;
        uint64_t nf = (0x0000010000000100ULL - diff) & 0x0000010000000100ULL;
        nan_mask = (nf >> 8) * 0xFFFFFFFFULL;
    }
    return (raw & ~nan_mask) | (0x7FC000007FC00000ULL & nan_mask);
}

/* Branchless 2-lane SWAR E4M3FN / E4M3FNUZ -> exact unscaled FP32 bits. */
static uint64_t k6sw_swar_e4m3_x2_to_fp32_unscaled_u64(uint32_t packed_2,
                                                       k6sw_fp8_dialect_t dialect) {
    uint64_t x    = k6sw_scatter_2b_to_u32x2(packed_2);
    uint64_t sign = (x & 0x0000008000000080ULL) << 24;
    uint64_t mag  = x & 0x0000007F0000007FULL;
    uint64_t exp  = (mag >> 3) & 0x0000000F0000000FULL;
    uint64_t mant = mag & 0x0000000700000007ULL;
    uint64_t bias_shift = (dialect == K6SW_FP8_DIALECT_E4M3FN)
        ? 0x0000007800000078ULL  /* 127 - 7 = 120 */
        : 0x0000007700000077ULL; /* 127 - 8 = 119 */
    uint64_t norm_bits = ((exp + bias_shift) << 23) | (mant << 20);

    uint64_t b2 = (mant >> 2) & 0x0000000100000001ULL;
    uint64_t b1 = (mant >> 1) & 0x0000000100000001ULL;
    uint64_t s  = 0x0000000200000002ULL - (b2 | b1) - b2;
    uint64_t m_s0 = b2 * 0x00000003ULL;
    uint64_t m_s1 = (b1 & (b2 ^ 0x0000000100000001ULL)) * 0x00000003ULL;
    uint64_t sub_e = (bias_shift - s) << 23;
    uint64_t sub_m = ((mant & m_s0) | ((mant << 1) & m_s1)) << 21;
    uint64_t sub_bits = sub_e | sub_m;

    uint64_t exp_nz_flag  = ((exp + 0x0000000F0000000FULL) & 0x0000001000000010ULL) >> 4;
    uint64_t mant_nz_flag = ((mant + 0x0000000700000007ULL) & 0x0000000800000008ULL) >> 3;
    uint64_t norm_mask    = exp_nz_flag * 0xFFFFFFFFULL;
    uint64_t sub_mask     = (~norm_mask) & (mant_nz_flag * 0xFFFFFFFFULL);
    uint64_t finite       = sign | (norm_bits & norm_mask) | (sub_bits & sub_mask);
    uint64_t nan_mask     = 0u;

    if (dialect == K6SW_FP8_DIALECT_E4M3FN) {
        uint64_t nf = (mag + 0x0000000100000001ULL) & 0x0000008000000080ULL;
        nan_mask = (nf >> 7) * 0xFFFFFFFFULL;
    } else {
        uint64_t diff = x ^ 0x0000008000000080ULL;
        uint64_t nf = (0x0000010000000100ULL - diff) & 0x0000010000000100ULL;
        nan_mask = (nf >> 8) * 0xFFFFFFFFULL;
    }
    return (finite & ~nan_mask) | (0x7FC000007FC00000ULL & nan_mask);
}

k6sw_status_t k6sw_swar_fp8_x2_to_fp16x2_scaled_bits(
    uint32_t packed_2,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint32_t *out_fp16x2) {
    k6sw_status_t st = K6SW_OK;
    uint64_t v = 0u;

    if (out_fp16x2 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_fp8_dialect(src_dialect, expected_dialect);
    if (st != K6SW_OK) {
        return st;
    }

    v = k6sw_swar_e4m3_x4_to_fp16_scaled_u64(packed_2 & 0xFFFFu, src_dialect);
    *out_fp16x2 = (uint32_t)(v & 0xFFFFFFFFu);
    return K6SW_OK;
}

k6sw_status_t k6sw_swar_fp8_x4_to_fp16_scaled_bits(
    uint32_t packed_4,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint16_t out_fp16[4]) {
    k6sw_status_t st = K6SW_OK;
    uint64_t v = 0u;

    if (out_fp16 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_fp8_dialect(src_dialect, expected_dialect);
    if (st != K6SW_OK) {
        return st;
    }

    v = k6sw_swar_e4m3_x4_to_fp16_scaled_u64(packed_4, src_dialect);
    out_fp16[0] = (uint16_t)(v & 0xFFFFu);
    out_fp16[1] = (uint16_t)((v >> 16) & 0xFFFFu);
    out_fp16[2] = (uint16_t)((v >> 32) & 0xFFFFu);
    out_fp16[3] = (uint16_t)((v >> 48) & 0xFFFFu);
    return K6SW_OK;
}

k6sw_status_t k6sw_swar_fp8_x4_to_fp16_bits(
    uint32_t packed_4,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint16_t out_fp16[4]) {
    k6sw_status_t st = K6SW_OK;
    uint64_t v = 0u;

    if (out_fp16 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_fp8_dialect(src_dialect, expected_dialect);
    if (st != K6SW_OK) {
        return st;
    }

    v = k6sw_swar_e4m3_x4_to_fp16_unscaled_u64(packed_4, src_dialect);
    out_fp16[0] = (uint16_t)(v & 0xFFFFu);
    out_fp16[1] = (uint16_t)((v >> 16) & 0xFFFFu);
    out_fp16[2] = (uint16_t)((v >> 32) & 0xFFFFu);
    out_fp16[3] = (uint16_t)((v >> 48) & 0xFFFFu);
    return K6SW_OK;
}

k6sw_status_t k6sw_swar_fp8_x4_to_fp32_scaled_bits(
    uint32_t packed_4,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint32_t out_fp32[4]) {
    k6sw_status_t st = K6SW_OK;
    uint64_t lo2 = 0u;
    uint64_t hi2 = 0u;

    if (out_fp32 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_fp8_dialect(src_dialect, expected_dialect);
    if (st != K6SW_OK) {
        return st;
    }

    lo2 = k6sw_swar_e4m3_x2_to_fp32_scaled_u64(packed_4 & 0xFFFFu, src_dialect);
    hi2 = k6sw_swar_e4m3_x2_to_fp32_scaled_u64((packed_4 >> 16) & 0xFFFFu, src_dialect);
    out_fp32[0] = (uint32_t)(lo2 & 0xFFFFFFFFu);
    out_fp32[1] = (uint32_t)((lo2 >> 32) & 0xFFFFFFFFu);
    out_fp32[2] = (uint32_t)(hi2 & 0xFFFFFFFFu);
    out_fp32[3] = (uint32_t)((hi2 >> 32) & 0xFFFFFFFFu);
    return K6SW_OK;
}

k6sw_status_t k6sw_swar_fp8_x2_to_fp32_bits(
    uint32_t packed_2,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint32_t out_fp32[2]) {
    k6sw_status_t st = K6SW_OK;
    uint64_t lo2 = 0u;

    if (out_fp32 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_fp8_dialect(src_dialect, expected_dialect);
    if (st != K6SW_OK) {
        return st;
    }

    lo2 = k6sw_swar_e4m3_x2_to_fp32_unscaled_u64(packed_2 & 0xFFFFu, src_dialect);
    out_fp32[0] = (uint32_t)(lo2 & 0xFFFFFFFFu);
    out_fp32[1] = (uint32_t)((lo2 >> 32) & 0xFFFFFFFFu);
    return K6SW_OK;
}

k6sw_status_t k6sw_swar_fp8_x4_to_fp32_bits(
    uint32_t packed_4,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint32_t out_fp32[4]) {
    k6sw_status_t st = K6SW_OK;
    uint64_t lo2 = 0u;
    uint64_t hi2 = 0u;

    if (out_fp32 == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_fp8_dialect(src_dialect, expected_dialect);
    if (st != K6SW_OK) {
        return st;
    }

    lo2 = k6sw_swar_e4m3_x2_to_fp32_unscaled_u64(packed_4 & 0xFFFFu, src_dialect);
    hi2 = k6sw_swar_e4m3_x2_to_fp32_unscaled_u64((packed_4 >> 16) & 0xFFFFu, src_dialect);
    out_fp32[0] = (uint32_t)(lo2 & 0xFFFFFFFFu);
    out_fp32[1] = (uint32_t)((lo2 >> 32) & 0xFFFFFFFFu);
    out_fp32[2] = (uint32_t)(hi2 & 0xFFFFFFFFu);
    out_fp32[3] = (uint32_t)((hi2 >> 32) & 0xFFFFFFFFu);
    return K6SW_OK;
}

/* =========================================================================
 * 3. Runtime xe_core_count 2-K-Slice/SG Wave-Folding Dispatch Planner
 * ========================================================================= */

k6sw_status_t k6sw_check_xe2_launch(uint32_t grf_count,
                                    uint32_t simd_size,
                                    uint32_t wg_size) {
    if (grf_count != 128u && grf_count != 256u) {
        return K6SW_ERR_BAD_GRF;
    }
    if (simd_size != 16u && simd_size != 32u) {
        return K6SW_ERR_BAD_SIMD;
    }
    if (wg_size == 0u) {
        return K6SW_ERR_BAD_WG_SIZE;
    }
    /* Guards Level Zero zeKernelCreate 0x78000013 crash on Xe2 (SIMD16 & conservative SIMD32). */
    if (grf_count == 256u && wg_size > K6SW_XE2_GRF256_MAX_WG) {
        return K6SW_ERR_XE2_GRF256_WG512;
    }
    if (grf_count == 128u && wg_size > K6SW_XE2_GRF128_MAX_WG) {
        return K6SW_ERR_XE2_GRF128_WG1024;
    }
    return K6SW_OK;
}

static k6sw_status_t k6sw_validate_plan(const k6sw_wave_plan_t *plan) {
    uint64_t wg_size_64 = 0u;
    uint64_t wave_wgs_64 = 0u;
    uint64_t wave_sgs_64 = 0u;
    uint64_t wave_cap_64 = 0u;
    uint64_t expect_tiles = 0u;
    uint64_t expect_waves = 0u;
    k6sw_status_t st = K6SW_OK;

    if (plan == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    if (plan->xe_core_count < K6SW_MIN_XE_CORES || plan->xe_core_count > K6SW_MAX_XE_CORES) {
        return K6SW_ERR_INVALID_PLAN;
    }
    if (plan->sg_per_wg == 0u || plan->sg_per_wg > K6SW_MAX_SG_PER_WG) {
        return K6SW_ERR_INVALID_PLAN;
    }
    if (plan->wg_per_xc == 0u || plan->wg_per_xc > K6SW_MAX_WG_PER_XC) {
        return K6SW_ERR_INVALID_PLAN;
    }
    if (plan->max_k_slices_per_sg == 0u || plan->max_k_slices_per_sg > K6SW_MAX_K_SLICES_PER_SG) {
        return K6SW_ERR_INVALID_PLAN;
    }
    if (plan->k_dim == 0u || plan->k_tile == 0u || plan->k_tile > K6SW_MAX_K_TILE) {
        return K6SW_ERR_INVALID_PLAN;
    }

    wg_size_64 = (uint64_t)plan->sg_per_wg * (uint64_t)plan->simd_size;
    if (wg_size_64 > (uint64_t)UINT32_MAX || wg_size_64 != (uint64_t)plan->wg_size) {
        return K6SW_ERR_INVALID_PLAN;
    }
    st = k6sw_check_xe2_launch(plan->grf_count, plan->simd_size, plan->wg_size);
    if (st != K6SW_OK) {
        return K6SW_ERR_INVALID_PLAN;
    }

    wave_wgs_64 = (uint64_t)plan->xe_core_count * (uint64_t)plan->wg_per_xc;
    wave_sgs_64 = wave_wgs_64 * (uint64_t)plan->sg_per_wg;
    wave_cap_64 = wave_sgs_64 * (uint64_t)plan->max_k_slices_per_sg;
    if (wave_wgs_64 != (uint64_t)plan->wave_wgs ||
        wave_sgs_64 != (uint64_t)plan->active_sgs_per_wave ||
        wave_cap_64 != (uint64_t)plan->slices_per_wave_cap ||
        wave_cap_64 == 0u) {
        return K6SW_ERR_INVALID_PLAN;
    }

    expect_tiles = ((uint64_t)(plan->k_dim - 1u) / (uint64_t)plan->k_tile) + 1u;
    expect_waves = ((expect_tiles - 1u) / wave_cap_64) + 1u;
    if (expect_tiles != plan->total_k_tiles ||
        expect_waves > (uint64_t)UINT32_MAX ||
        expect_waves != (uint64_t)plan->num_waves) {
        return K6SW_ERR_INVALID_PLAN;
    }
    return K6SW_OK;
}

k6sw_status_t k6sw_wave_plan_dispatch(const k6sw_wave_config_t *cfg,
                                      k6sw_wave_plan_t *out_plan) {
    uint32_t wg_per_xc = 0u;
    uint32_t max_slices = 0u;
    uint32_t k_tile = 0u;
    uint64_t wg_size_64 = 0u;
    uint64_t wave_wgs_64 = 0u;
    uint64_t wave_sgs_64 = 0u;
    uint64_t wave_cap_64 = 0u;
    uint64_t total_tiles = 0u;
    uint64_t num_waves_64 = 0u;
    uint64_t total_cap_64 = 0u;
    uint64_t last_wave_tiles_64 = 0u;
    uint32_t last_wave_tiles = 0u;
    uint32_t last_active_sgs = 0u;
    uint32_t last_dual_sgs = 0u;
    uint32_t eff_slices = 0u;
    uint32_t tail_k = 0u;
    uint32_t occ_bp = 0u;
    k6sw_status_t st = K6SW_OK;

    if (cfg == NULL || out_plan == NULL) {
        return K6SW_ERR_NULL_PTR;
    }

    if (cfg->xe_core_count < K6SW_MIN_XE_CORES || cfg->xe_core_count > K6SW_MAX_XE_CORES) {
        return K6SW_ERR_BAD_XE_CORES;
    }
    if (cfg->k_dim == 0u) {
        return K6SW_ERR_BAD_K_DIM;
    }
    if (cfg->sg_per_wg == 0u) {
        return K6SW_ERR_BAD_WG_SIZE;
    }
    if (cfg->grf_count != 128u && cfg->grf_count != 256u) {
        return K6SW_ERR_BAD_GRF;
    }
    if (cfg->simd_size != 16u && cfg->simd_size != 32u) {
        return K6SW_ERR_BAD_SIMD;
    }

    /* Check sg_per_wg * simd_size overflow before limit comparison. */
    wg_size_64 = (uint64_t)cfg->sg_per_wg * (uint64_t)cfg->simd_size;
    if (wg_size_64 > (uint64_t)UINT32_MAX) {
        return K6SW_ERR_OVERFLOW;
    }
    if (cfg->sg_per_wg > K6SW_MAX_SG_PER_WG) {
        return K6SW_ERR_BAD_WG_SIZE;
    }
    st = k6sw_check_xe2_launch(cfg->grf_count, cfg->simd_size, (uint32_t)wg_size_64);
    if (st != K6SW_OK) {
        return st;
    }

    wg_per_xc = (cfg->wg_per_xc_hint == 0u) ? 1u : cfg->wg_per_xc_hint;
    if (wg_per_xc > K6SW_MAX_WG_PER_XC) {
        return K6SW_ERR_INVALID_ARG;
    }

    max_slices = (cfg->max_k_slices_per_sg == 0u)
        ? K6SW_DEFAULT_K_SLICES_PER_SG
        : cfg->max_k_slices_per_sg;
    if (max_slices > K6SW_MAX_K_SLICES_PER_SG) {
        return K6SW_ERR_INVALID_ARG;
    }

    k_tile = (cfg->k_tile == 0u) ? K6SW_DEFAULT_K_TILE : cfg->k_tile;
    if (k_tile > K6SW_MAX_K_TILE) {
        return K6SW_ERR_BAD_K_TILE;
    }

    wave_wgs_64 = (uint64_t)cfg->xe_core_count * (uint64_t)wg_per_xc;
    if (wave_wgs_64 > (uint64_t)UINT32_MAX) {
        return K6SW_ERR_OVERFLOW;
    }
    wave_sgs_64 = wave_wgs_64 * (uint64_t)cfg->sg_per_wg;
    if (wave_sgs_64 > (uint64_t)UINT32_MAX) {
        return K6SW_ERR_OVERFLOW;
    }
    wave_cap_64 = wave_sgs_64 * (uint64_t)max_slices;
    if (wave_cap_64 > (uint64_t)UINT32_MAX || wave_cap_64 == 0u) {
        return K6SW_ERR_OVERFLOW;
    }

    /* Overflow-safe ceil(k_dim / k_tile) using (k_dim - 1) / k_tile + 1. */
    total_tiles = ((uint64_t)(cfg->k_dim - 1u) / (uint64_t)k_tile) + 1u;
    num_waves_64 = ((total_tiles - 1u) / wave_cap_64) + 1u;
    if (num_waves_64 > (uint64_t)UINT32_MAX) {
        return K6SW_ERR_OVERFLOW;
    }

    /* Overflow-safe capacity = num_waves * slices_per_wave_cap. */
    if (num_waves_64 > ((uint64_t)UINT64_MAX / wave_cap_64)) {
        return K6SW_ERR_OVERFLOW;
    }
    total_cap_64 = num_waves_64 * wave_cap_64;

    last_wave_tiles_64 = total_tiles - ((num_waves_64 - 1u) * wave_cap_64);
    last_wave_tiles = (uint32_t)last_wave_tiles_64;
    last_active_sgs = (last_wave_tiles <= (uint32_t)wave_sgs_64)
        ? last_wave_tiles
        : (uint32_t)wave_sgs_64;
    last_dual_sgs = (last_wave_tiles > (uint32_t)wave_sgs_64)
        ? (last_wave_tiles - (uint32_t)wave_sgs_64)
        : 0u;
    eff_slices = (total_tiles <= wave_sgs_64) ? 1u : max_slices;
    tail_k = (uint32_t)((uint64_t)cfg->k_dim - ((total_tiles - 1u) * (uint64_t)k_tile));

    /* Integer basis points occupancy [0..10000] without FP/libm or overflow. */
    if (total_tiles <= ((uint64_t)UINT64_MAX / 10000u)) {
        occ_bp = (uint32_t)((total_tiles * 10000u) / total_cap_64);
    } else {
        occ_bp = (uint32_t)(total_tiles / (total_cap_64 / 10000u));
    }

    out_plan->xe_core_count             = cfg->xe_core_count;
    out_plan->sg_per_wg                 = cfg->sg_per_wg;
    out_plan->simd_size                 = cfg->simd_size;
    out_plan->grf_count                 = cfg->grf_count;
    out_plan->wg_per_xc                 = wg_per_xc;
    out_plan->wg_size                   = (uint32_t)wg_size_64;
    out_plan->wave_wgs                  = (uint32_t)wave_wgs_64;
    out_plan->active_sgs_per_wave       = (uint32_t)wave_sgs_64;
    out_plan->max_k_slices_per_sg       = max_slices;
    out_plan->effective_k_slices_per_sg = eff_slices;
    out_plan->slices_per_wave_cap       = (uint32_t)wave_cap_64;
    out_plan->k_dim                     = cfg->k_dim;
    out_plan->k_tile                    = k_tile;
    out_plan->tail_k_elems              = tail_k;
    out_plan->num_waves                 = (uint32_t)num_waves_64;
    out_plan->last_wave_tiles           = last_wave_tiles;
    out_plan->last_wave_active_sgs      = last_active_sgs;
    out_plan->last_wave_dual_slice_sgs  = last_dual_sgs;
    out_plan->wave_occupancy_bp         = occ_bp;
    out_plan->total_k_tiles             = total_tiles;
    return K6SW_OK;
}

static void k6sw_fill_slice(const k6sw_wave_plan_t *plan,
                            uint64_t tile_id,
                            uint32_t wave,
                            uint32_t global_sg,
                            uint32_t slice_slot,
                            k6sw_k_slice_t *out_slice) {
    uint32_t sg_in_wg  = global_sg % plan->sg_per_wg;
    uint32_t global_wg = global_sg / plan->sg_per_wg;
    /* Round-robin WGs across all runtime xe_core_count cores before stacking wg_in_xc. */
    uint32_t xe_core   = global_wg % plan->xe_core_count;
    uint32_t wg_in_xc  = global_wg / plan->xe_core_count;
    uint64_t k_start64 = tile_id * (uint64_t)plan->k_tile;
    uint64_t k_end64   = k_start64 + (uint64_t)plan->k_tile;

    if (k_end64 > (uint64_t)plan->k_dim) {
        k_end64 = (uint64_t)plan->k_dim;
    }

    out_slice->tile_id    = tile_id;
    out_slice->wave       = wave;
    out_slice->xe_core    = xe_core;
    out_slice->wg_in_xc   = wg_in_xc;
    out_slice->sg_in_wg   = sg_in_wg;
    out_slice->global_sg  = global_sg;
    out_slice->slice_slot = slice_slot;
    out_slice->k_start    = (uint32_t)k_start64;
    out_slice->k_end      = (uint32_t)k_end64;
}

k6sw_status_t k6sw_wave_map_tile(const k6sw_wave_plan_t *plan,
                                 uint64_t tile_id,
                                 k6sw_k_slice_t *out_slice) {
    k6sw_status_t st = K6SW_OK;
    uint64_t wave_cap = 0u;
    uint64_t wave_64 = 0u;
    uint64_t in_wave = 0u;
    uint32_t slice_slot = 0u;
    uint32_t global_sg = 0u;

    if (plan == NULL || out_slice == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_plan(plan);
    if (st != K6SW_OK) {
        return st;
    }
    if (tile_id >= plan->total_k_tiles) {
        return K6SW_ERR_OUT_OF_RANGE;
    }

    wave_cap   = (uint64_t)plan->slices_per_wave_cap;
    wave_64    = tile_id / wave_cap;
    in_wave    = tile_id % wave_cap;
    slice_slot = (uint32_t)(in_wave / (uint64_t)plan->active_sgs_per_wave);
    global_sg  = (uint32_t)(in_wave % (uint64_t)plan->active_sgs_per_wave);

    k6sw_fill_slice(plan, tile_id, (uint32_t)wave_64, global_sg, slice_slot, out_slice);
    return K6SW_OK;
}

k6sw_status_t k6sw_wave_lookup_slot(const k6sw_wave_plan_t *plan,
                                    uint32_t wave,
                                    uint32_t global_sg,
                                    uint32_t slice_slot,
                                    uint32_t *out_valid,
                                    k6sw_k_slice_t *out_slice) {
    k6sw_status_t st = K6SW_OK;
    uint64_t tile_id = 0u;

    if (plan == NULL || out_valid == NULL || out_slice == NULL) {
        return K6SW_ERR_NULL_PTR;
    }
    st = k6sw_validate_plan(plan);
    if (st != K6SW_OK) {
        return st;
    }
    if (wave >= plan->num_waves ||
        global_sg >= plan->active_sgs_per_wave ||
        slice_slot >= plan->max_k_slices_per_sg) {
        return K6SW_ERR_OUT_OF_RANGE;
    }

    tile_id = (uint64_t)wave * (uint64_t)plan->slices_per_wave_cap +
              (uint64_t)slice_slot * (uint64_t)plan->active_sgs_per_wave +
              (uint64_t)global_sg;
    if (tile_id >= plan->total_k_tiles) {
        *out_valid = 0u;
        return K6SW_OK;
    }

    *out_valid = 1u;
    k6sw_fill_slice(plan, tile_id, wave, global_sg, slice_slot, out_slice);
    return K6SW_OK;
}
