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
 * ikc_legacy_ocpmx.c — Pure Freestanding ISO C99 Implementation (Ticket I4)
 * -----------------------------------------------------------------------------
 * ZERO heap allocation, ZERO libm, ZERO hosted headers (<stddef.h>/<stdint.h> only).
 */

#include "ikc_legacy_ocpmx.h"

/* =========================================================================
 * Internal Utilities (No libc/libm calls)
 * ========================================================================= */

/* Byte-wise copy/zero helpers written to remain freestanding. */
static void lo_copy_bytes(uint8_t *dst, const uint8_t *src, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = src[i];
    }
}

static void lo_fill_bytes(uint8_t *dst, uint8_t val, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = val;
    }
}

static int lo_add_size(size_t a, size_t b, size_t *out) {
    if (b > (size_t)-1 - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int lo_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (size_t)-1 / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int lo_mul_u32(uint32_t a, uint32_t b, uint32_t *out) {
    if (a != 0u && b > UINT32_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int lo_ranges_overlap_or_wrap(const void *a, size_t a_len,
                                     const void *b, size_t b_len) {
    uintptr_t pa = (uintptr_t)a;
    uintptr_t pb = (uintptr_t)b;
    if (a_len > (uintptr_t)-1 - pa || b_len > (uintptr_t)-1 - pb) {
        return 1;
    }
    if (a_len == 0u || b_len == 0u) {
        return 0;
    }
    return (pa < pb + b_len) && (pb < pa + a_len);
}

static double lo_ldexp_pow2_f64(int32_t exp2) {
    /* Exact 2^exp2 for normal binary64 exponents [-1022..1023]. */
    uint64_t biased = (uint64_t)(exp2 + 1023) << 52;
    return ikc_u64_to_f64_bits(biased);
}

/* =========================================================================
 * Canonical Tables & Status / Dtype Metadata
 * ========================================================================= */

const int8_t ikc_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static const uint8_t lo_vec_magic[IKC_LO_VEC_MAGIC_BYTES] = {
    'I', 'K', 'C', 'V', 'E', 'C', '2', '\0'
};

const char *ikc_lo_status_str(ikc_lo_status_t st) {
    switch (st) {
        case IKC_LO_OK:                   return "IKC_LO_OK";
        case IKC_LO_ERR_INVALID_ARG:      return "IKC_LO_ERR_INVALID_ARG";
        case IKC_LO_ERR_UNSUPPORTED:      return "IKC_LO_ERR_UNSUPPORTED";
        case IKC_LO_ERR_BAD_ALIGN:        return "IKC_LO_ERR_BAD_ALIGN";
        case IKC_LO_ERR_BAD_DTYPE:        return "IKC_LO_ERR_BAD_DTYPE";
        case IKC_LO_ERR_BUFFER_TOO_SMALL: return "IKC_LO_ERR_BUFFER_TOO_SMALL";
        case IKC_LO_ERR_NAN_POISON:       return "IKC_LO_ERR_NAN_POISON";
        case IKC_LO_ERR_OOB_WRITE:        return "IKC_LO_ERR_OOB_WRITE";
        case IKC_LO_ERR_CRC_MISMATCH:     return "IKC_LO_ERR_CRC_MISMATCH";
        case IKC_LO_ERR_TOLERANCE:        return "IKC_LO_ERR_TOLERANCE";
        case IKC_LO_ERR_OVERFLOW:         return "IKC_LO_ERR_OVERFLOW";
        case IKC_LO_ERR_ALIASING:         return "IKC_LO_ERR_ALIASING";
        case IKC_LO_ERR_BAD_PAD:          return "IKC_LO_ERR_BAD_PAD";
        case IKC_LO_ERR_LAYOUT_MISMATCH:  return "IKC_LO_ERR_LAYOUT_MISMATCH";
        case IKC_LO_ERR_BAD_HEADER:       return "IKC_LO_ERR_BAD_HEADER";
        case IKC_LO_ERR_BAD_MAGIC:        return "IKC_LO_ERR_BAD_MAGIC";
        case IKC_LO_ERR_BAD_VERSION:      return "IKC_LO_ERR_BAD_VERSION";
        case IKC_LO_ERR_TRUNCATED:        return "IKC_LO_ERR_TRUNCATED";
    }
    return "IKC_LO_ERR_UNKNOWN";
}

const char *ikc_dtype_name(ikc_lo_dtype_t dtype) {
    switch (dtype) {
        case IKC_LO_DTYPE_F32:          return "F32";
        case IKC_LO_DTYPE_F16:          return "F16";
        case IKC_LO_DTYPE_BF16:         return "BF16";
        case IKC_LO_DTYPE_F64:          return "F64";
        case IKC_LO_DTYPE_I8:           return "I8";
        case IKC_LO_DTYPE_I32:          return "I32";
        case IKC_LO_DTYPE_FP8_E4M3FN:   return "FP8_E4M3FN";
        case IKC_LO_DTYPE_FP8_E4M3FNUZ: return "FP8_E4M3FNUZ";
        case IKC_LO_DTYPE_FP8_E5M2:     return "FP8_E5M2";
        case IKC_LO_DTYPE_Q4_K:         return "Q4_K";
        case IKC_LO_DTYPE_Q5_0:         return "Q5_0";
        case IKC_LO_DTYPE_Q5_1:         return "Q5_1";
        case IKC_LO_DTYPE_Q6_K:         return "Q6_K";
        case IKC_LO_DTYPE_Q8_0:         return "Q8_0";
        case IKC_LO_DTYPE_Q8_1:         return "Q8_1";
        case IKC_LO_DTYPE_IQ4_XS:       return "IQ4_XS";
        case IKC_LO_DTYPE_IQ4_NL:       return "IQ4_NL";
        case IKC_LO_DTYPE_OCP_MXFP4:    return "OCP_MXFP4";
        case IKC_LO_DTYPE_OCP_MXFP8:    return "OCP_MXFP8";
        case IKC_LO_DTYPE_NVFP4:        return "NVFP4";
        case IKC_LO_DTYPE_UE8M0:        return "UE8M0";
    }
    return "UNKNOWN";
}

ikc_lo_status_t ikc_gguf_dtype_info(ikc_lo_dtype_t dtype,
                                 uint32_t *out_block_elems,
                                 uint32_t *out_block_bytes) {
    uint32_t elems = 0u;
    uint32_t bytes = 0u;
    if (!out_block_elems || !out_block_bytes) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    switch (dtype) {
        case IKC_LO_DTYPE_Q4_K:
            elems = IKC_Q4K_BLOCK_ELEMS;
            bytes = IKC_Q4K_BLOCK_BYTES;
            break;
        case IKC_LO_DTYPE_Q5_0:
            elems = IKC_Q5_0_BLOCK_ELEMS;
            bytes = IKC_Q5_0_BLOCK_BYTES;
            break;
        case IKC_LO_DTYPE_Q5_1:
            elems = IKC_Q5_1_BLOCK_ELEMS;
            bytes = IKC_Q5_1_BLOCK_BYTES;
            break;
        case IKC_LO_DTYPE_Q6_K:
            elems = IKC_Q6K_BLOCK_ELEMS;
            bytes = IKC_Q6K_BLOCK_BYTES;
            break;
        case IKC_LO_DTYPE_Q8_0:
            elems = IKC_Q8_0_BLOCK_ELEMS;
            bytes = IKC_Q8_0_BLOCK_BYTES;
            break;
        case IKC_LO_DTYPE_Q8_1:
            elems = IKC_Q8_1_BLOCK_ELEMS;
            bytes = IKC_Q8_1_BLOCK_BYTES;
            break;
        case IKC_LO_DTYPE_IQ4_NL:
            elems = IKC_IQ4NL_BLOCK_ELEMS;
            bytes = IKC_IQ4NL_BLOCK_BYTES;
            break;
        default:
            return IKC_LO_ERR_BAD_DTYPE;
    }
    *out_block_elems = elems;
    *out_block_bytes = bytes;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_lo_dtype_to_xetile16_type(ikc_lo_dtype_t dt,
                                             uint32_t *out_type_id) {
    uint32_t type_id = 0u;
    if (!out_type_id) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    /* Canonical xetile16_v0 type IDs (spec/ikc/layouts/xetile16_v0.md:47). */
    switch (dt) {
        case IKC_LO_DTYPE_Q4_K:       type_id = 12u; break;
        case IKC_LO_DTYPE_Q6_K:       type_id = 14u; break;
        case IKC_LO_DTYPE_IQ4_XS:     type_id = 23u; break;
        case IKC_LO_DTYPE_OCP_MXFP4:  type_id = 39u; break;
        case IKC_LO_DTYPE_OCP_MXFP8:  type_id = 44u; break;
        default:
            return IKC_LO_ERR_UNSUPPORTED;
    }
    *out_type_id = type_id;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_lo_dtype_to_ggml_type(ikc_lo_dtype_t dt,
                                         uint32_t *out_ggml_id) {
    uint32_t ggml_id = 0u;
    if (!out_ggml_id) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    /* GGML type IDs (arcane/include/loaders/ggml_types.hpp): MXFP8 is 43 here,
     * distinct from canonical xetile16_v0 MXFP8 = 44. */
    switch (dt) {
        case IKC_LO_DTYPE_Q4_K:       ggml_id = 12u; break;
        case IKC_LO_DTYPE_Q5_0:       ggml_id = 6u;  break;
        case IKC_LO_DTYPE_Q5_1:       ggml_id = 7u;  break;
        case IKC_LO_DTYPE_Q6_K:       ggml_id = 14u; break;
        case IKC_LO_DTYPE_Q8_0:       ggml_id = 8u;  break;
        case IKC_LO_DTYPE_Q8_1:       ggml_id = 9u;  break;
        case IKC_LO_DTYPE_IQ4_NL:     ggml_id = 20u; break;
        case IKC_LO_DTYPE_OCP_MXFP4:  ggml_id = 39u; break;
        case IKC_LO_DTYPE_OCP_MXFP8:  ggml_id = 43u; break;
        default:
            return IKC_LO_ERR_UNSUPPORTED;
    }
    *out_ggml_id = ggml_id;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_get_tol_envelope(ikc_tol_profile_t profile,
                                  ikc_tol_envelope_t *out_env) {
    if (!out_env) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    switch (profile) {
        case IKC_TOL_EXACT_INT_NO_FMA:
            out_env->profile = profile;
            out_env->name = "exact_int_no_fma [MODEL_ASSUMPTION]";
            out_env->max_ulp = 0u;
            out_env->max_abs_err = 0.0;
            out_env->max_rel_rms = 0.0;
            out_env->min_sqnr_db = 999.0;
            out_env->is_model_assumption = 1u;
            return IKC_LO_OK;
        case IKC_TOL_MLX_AFFINE_F16:
            out_env->profile = profile;
            out_env->name = "mlx_affine_f16 [MODEL_ASSUMPTION]";
            out_env->max_ulp = 0u;
            out_env->max_abs_err = 1.0e-2;
            out_env->max_rel_rms = 1.0e-3;
            out_env->min_sqnr_db = 60.0;
            out_env->is_model_assumption = 1u;
            return IKC_LO_OK;
        case IKC_TOL_OCP_MX_CPU_REF:
            out_env->profile = profile;
            out_env->name = "ocp_mx_cpu_ref [MODEL_ASSUMPTION]";
            out_env->max_ulp = 2u;
            out_env->max_abs_err = 1.0e-6;
            out_env->max_rel_rms = 1.0e-6;
            out_env->min_sqnr_db = 80.0;
            out_env->is_model_assumption = 1u;
            return IKC_LO_OK;
        default:
            return IKC_LO_ERR_INVALID_ARG;
    }
}

/* =========================================================================
 * CRC32C (Castagnoli 0x82F63B78, Bit-by-Bit for Zero Table Bloat)
 * ========================================================================= */

uint32_t ikc_crc32c(uint32_t seed, const void *data, size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = ~seed;
    size_t i;
    uint32_t b;
    if (!p && bytes > 0u) {
        return seed;
    }
    for (i = 0u; i < bytes; ++i) {
        crc ^= (uint32_t)p[i];
        for (b = 0u; b < 8u; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

/* =========================================================================
 * Explicit Little-Endian Codecs & IEEE-754 Bit Helpers (Zero libm)
 * ========================================================================= */

uint16_t ikc_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

uint32_t ikc_rd_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0])
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

uint64_t ikc_rd_u64_le(const uint8_t *p) {
    return ((uint64_t)p[0])
         | ((uint64_t)p[1] << 8)
         | ((uint64_t)p[2] << 16)
         | ((uint64_t)p[3] << 24)
         | ((uint64_t)p[4] << 32)
         | ((uint64_t)p[5] << 40)
         | ((uint64_t)p[6] << 48)
         | ((uint64_t)p[7] << 56);
}

void ikc_wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

void ikc_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

void ikc_wr_u64_le(uint8_t *p, uint64_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    p[4] = (uint8_t)((v >> 32) & 0xFFu);
    p[5] = (uint8_t)((v >> 40) & 0xFFu);
    p[6] = (uint8_t)((v >> 48) & 0xFFu);
    p[7] = (uint8_t)((v >> 56) & 0xFFu);
}

float ikc_u32_to_f32_bits(uint32_t u) {
    union { uint32_t u; float f; } cvt;
    cvt.u = u;
    return cvt.f;
}

uint32_t ikc_f32_to_u32_bits(float f) {
    union { float f; uint32_t u; } cvt;
    cvt.f = f;
    return cvt.u;
}

double ikc_u64_to_f64_bits(uint64_t u) {
    union { uint64_t u; double d; } cvt;
    cvt.u = u;
    return cvt.d;
}

uint64_t ikc_f64_to_u64_bits(double d) {
    union { double d; uint64_t u; } cvt;
    cvt.d = d;
    return cvt.u;
}

int ikc_lo_f32_is_finite(float f) {
    uint32_t u = ikc_f32_to_u32_bits(f);
    return ((u & 0x7F800000u) != 0x7F800000u);
}

int ikc_lo_f64_is_finite(double d) {
    uint64_t u = ikc_f64_to_u64_bits(d);
    return ((u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
}

/* IEEE-754 binary16 */
int ikc_fp16_is_finite(uint16_t h) {
    return ((h & 0x7C00u) != 0x7C00u);
}

float ikc_lo_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out;

    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t e = 113u; /* 127 - 14 */
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e -= 1u;
            }
            mant &= 0x03FFu;
            out = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            out = sign | 0x7F800000u;
        } else {
            out = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return ikc_u32_to_f32_bits(out);
}

double ikc_fp16_to_f64(uint16_t h) {
    uint64_t sign = (uint64_t)(h & 0x8000u) << 48;
    uint64_t exp = (uint64_t)((h >> 10) & 0x1Fu);
    uint64_t mant = (uint64_t)(h & 0x03FFu);
    uint64_t out;

    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint64_t e = 1009ULL; /* 1023 - 14 */
            while ((mant & 0x0400ULL) == 0ULL) {
                mant <<= 1;
                e -= 1ULL;
            }
            mant &= 0x03FFULL;
            out = sign | (e << 52) | (mant << 42);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            out = sign | 0x7FF0000000000000ULL;
        } else {
            out = sign | 0x7FF8000000000000ULL | (mant << 42);
        }
    } else {
        out = sign | ((exp + 1008ULL) << 52) | (mant << 42);
    }
    return ikc_u64_to_f64_bits(out);
}

uint16_t ikc_lo_f32_to_fp16_rne(float f) {
    uint32_t u = ikc_f32_to_u32_bits(f);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp == 255u) {
        if (mant != 0u) {
            return (uint16_t)(sign | 0x7E00u);
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp == 0u) {
        return sign;
    }

    int32_t e16 = (int32_t)exp - 127 + 15;
    if (e16 >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (e16 <= 0) {
        if (e16 < -10) {
            return sign;
        }
        uint32_t sig = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - e16); /* 14..24 */
        uint32_t q = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            q += 1u;
        }
        return (uint16_t)(sign | (uint16_t)q);
    }

    uint32_t q = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        q += 1u;
        if (q == 0x0400u) {
            q = 0u;
            e16 += 1;
            if (e16 >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint16_t)e16 << 10) | (uint16_t)q);
}

uint16_t ikc_f64_to_fp16_rne(double d) {
    /* Direct binary64 -> binary16 RNE (no binary32 double-rounding). */
    uint64_t u = ikc_f64_to_u64_bits(d);
    uint16_t sign = (uint16_t)((u >> 48) & 0x8000u);
    uint64_t exp = (u >> 52) & 0x7FFULL;
    uint64_t mant = u & 0x000FFFFFFFFFFFFFULL;

    if (exp == 2047ULL) {
        if (mant != 0ULL) {
            return (uint16_t)(sign | 0x7E00u);
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp == 0ULL) {
        return sign;
    }

    int64_t e16 = (int64_t)exp - 1023 + 15;
    if (e16 >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (e16 <= 0) {
        if (e16 < -10) {
            return sign;
        }
        uint64_t sig = mant | 0x0010000000000000ULL;
        uint32_t shift = (uint32_t)(43 - e16); /* 43..53 */
        uint64_t q = sig >> shift;
        uint64_t rem = sig & ((1ULL << shift) - 1ULL);
        uint64_t half = 1ULL << (shift - 1u);
        if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) {
            q += 1ULL;
        }
        return (uint16_t)(sign | (uint16_t)q);
    }

    uint64_t q = mant >> 42;
    uint64_t rem = mant & 0x000003FFFFFFFFFFULL;
    uint64_t half = 0x0000020000000000ULL;
    if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) {
        q += 1ULL;
        if (q == 0x0400ULL) {
            q = 0ULL;
            e16 += 1;
            if (e16 >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint16_t)e16 << 10) | (uint16_t)q);
}

/* Explicit FP8 dialects */
int ikc_fp8_is_finite(uint8_t v, ikc_lo_dtype_t fp8_dtype) {
    switch (fp8_dtype) {
        case IKC_LO_DTYPE_FP8_E4M3FN:
            return ((v & 0x7Fu) != 0x7Fu);
        case IKC_LO_DTYPE_FP8_E4M3FNUZ:
            return (v != 0x80u);
        case IKC_LO_DTYPE_FP8_E5M2:
            return ((v & 0x7Cu) != 0x7Cu);
        default:
            return 0;
    }
}

ikc_lo_status_t ikc_fp8_decode_f64(uint8_t v, ikc_lo_dtype_t fp8_dtype,
                                uint32_t allow_nonfinite, double *out_val) {
    uint64_t sign_bit = ((uint64_t)(v & 0x80u)) << 56;
    double sign = (v & 0x80u) ? -1.0 : 1.0;

    if (!out_val) {
        return IKC_LO_ERR_INVALID_ARG;
    }

    switch (fp8_dtype) {
        case IKC_LO_DTYPE_FP8_E4M3FN: {
            uint32_t exp = (uint32_t)((v >> 3) & 0x0Fu);
            uint32_t mant = (uint32_t)(v & 0x07u);
            if (exp == 15u && mant == 7u) {
                if (!allow_nonfinite) {
                    return IKC_LO_ERR_NAN_POISON;
                }
                *out_val = ikc_u64_to_f64_bits(sign_bit | 0x7FF8000000000000ULL);
                return IKC_LO_OK;
            }
            if (exp == 0u) {
                if (mant == 0u) {
                    *out_val = ikc_u64_to_f64_bits(sign_bit); /* preserves -0.0 */
                    return IKC_LO_OK;
                }
                /* (-1)^s * mant * 2^-9 */
                *out_val = sign * (double)mant * lo_ldexp_pow2_f64(-9);
                return IKC_LO_OK;
            }
            /* (-1)^s * (1 + mant/8) * 2^(exp - 7) == (8 + mant) * 2^(exp - 10) */
            *out_val = sign * (double)(8u + mant) * lo_ldexp_pow2_f64((int32_t)exp - 10);
            return IKC_LO_OK;
        }
        case IKC_LO_DTYPE_FP8_E4M3FNUZ: {
            uint32_t exp = (uint32_t)((v >> 3) & 0x0Fu);
            uint32_t mant = (uint32_t)(v & 0x07u);
            if (v == 0x80u) {
                if (!allow_nonfinite) {
                    return IKC_LO_ERR_NAN_POISON;
                }
                *out_val = ikc_u64_to_f64_bits(0x7FF8000000000000ULL);
                return IKC_LO_OK;
            }
            if (v == 0x00u) {
                *out_val = 0.0; /* no negative zero in FNUZ */
                return IKC_LO_OK;
            }
            if (exp == 0u) {
                /* (-1)^s * mant * 2^-10 */
                *out_val = sign * (double)mant * lo_ldexp_pow2_f64(-10);
                return IKC_LO_OK;
            }
            /* (-1)^s * (1 + mant/8) * 2^(exp - 8) == (8 + mant) * 2^(exp - 11) */
            *out_val = sign * (double)(8u + mant) * lo_ldexp_pow2_f64((int32_t)exp - 11);
            return IKC_LO_OK;
        }
        case IKC_LO_DTYPE_FP8_E5M2: {
            uint32_t exp = (uint32_t)((v >> 2) & 0x1Fu);
            uint32_t mant = (uint32_t)(v & 0x03u);
            if (exp == 31u) {
                if (!allow_nonfinite) {
                    return IKC_LO_ERR_NAN_POISON;
                }
                if (mant == 0u) {
                    *out_val = ikc_u64_to_f64_bits(sign_bit | 0x7FF0000000000000ULL);
                } else {
                    *out_val = ikc_u64_to_f64_bits(sign_bit | 0x7FF8000000000000ULL);
                }
                return IKC_LO_OK;
            }
            if (exp == 0u) {
                if (mant == 0u) {
                    *out_val = ikc_u64_to_f64_bits(sign_bit);
                    return IKC_LO_OK;
                }
                /* (-1)^s * mant * 2^-16 */
                *out_val = sign * (double)mant * lo_ldexp_pow2_f64(-16);
                return IKC_LO_OK;
            }
            /* (-1)^s * (1 + mant/4) * 2^(exp - 15) == (4 + mant) * 2^(exp - 17) */
            *out_val = sign * (double)(4u + mant) * lo_ldexp_pow2_f64((int32_t)exp - 17);
            return IKC_LO_OK;
        }
        default:
            return IKC_LO_ERR_BAD_DTYPE;
    }
}

/* FP4 E2M1 */
double ikc_e2m1_to_f64(uint8_t nibble) {
    static const uint64_t lo_e2m1_f64_bits[16] = {
        0x0000000000000000ULL, /* +0.0 */
        0x3FE0000000000000ULL, /* +0.5 */
        0x3FF0000000000000ULL, /* +1.0 */
        0x3FF8000000000000ULL, /* +1.5 */
        0x4000000000000000ULL, /* +2.0 */
        0x4008000000000000ULL, /* +3.0 */
        0x4010000000000000ULL, /* +4.0 */
        0x4018000000000000ULL, /* +6.0 */
        0x8000000000000000ULL, /* -0.0 */
        0xBFE0000000000000ULL, /* -0.5 */
        0xBFF0000000000000ULL, /* -1.0 */
        0xBFF8000000000000ULL, /* -1.5 */
        0xC000000000000000ULL, /* -2.0 */
        0xC008000000000000ULL, /* -3.0 */
        0xC010000000000000ULL, /* -4.0 */
        0xC018000000000000ULL  /* -6.0 */
    };
    return ikc_u64_to_f64_bits(lo_e2m1_f64_bits[nibble & 0x0Fu]);
}

float ikc_e2m1_to_f32(uint8_t nibble) {
    static const uint32_t lo_e2m1_f32_bits[16] = {
        0x00000000u, 0x3F000000u, 0x3F800000u, 0x3FC00000u,
        0x40000000u, 0x40400000u, 0x40800000u, 0x40C00000u,
        0x80000000u, 0xBF000000u, 0xBF800000u, 0xBFC00000u,
        0xC0000000u, 0xC0400000u, 0xC0800000u, 0xC0C00000u
    };
    return ikc_u32_to_f32_bits(lo_e2m1_f32_bits[nibble & 0x0Fu]);
}

/* UE8M0 */
int ikc_ue8m0_is_nan(uint8_t exp_u8) {
    return (exp_u8 == IKC_UE8M0_NAN);
}

double ikc_ue8m0_to_f64(uint8_t exp_u8) {
    if (exp_u8 == IKC_UE8M0_NAN) {
        return ikc_u64_to_f64_bits(0x7FF8000000000000ULL);
    }
    return lo_ldexp_pow2_f64((int32_t)exp_u8 - IKC_UE8M0_BIAS);
}

float ikc_ue8m0_to_f32(uint8_t exp_u8) {
    if (exp_u8 == IKC_UE8M0_NAN) {
        return ikc_u32_to_f32_bits(0x7FC00000u);
    }
    if (exp_u8 == 0u) {
        /* 2^-127 is binary32 largest power-of-two subnormal: 0x00400000 */
        return ikc_u32_to_f32_bits(0x00400000u);
    }
    return ikc_u32_to_f32_bits((uint32_t)exp_u8 << 23);
}

ikc_lo_status_t ikc_iq4nl_lookup(uint8_t nibble, int8_t *out_val) {
    if (!out_val || nibble > 15u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    *out_val = ikc_kvalues_iq4nl[nibble];
    return IKC_LO_OK;
}

/* =========================================================================
 * Q4_K scale_min_k4 & MLX Affine (group_size=32, MLX#5131)
 * ========================================================================= */

ikc_lo_status_t ikc_unpack_scale_min_k4(const uint8_t scales12[12],
                                     uint8_t sc_out[8],
                                     uint8_t mn_out[8]) {
    uint32_t j;
    if (!scales12 || !sc_out || !mn_out) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    if (lo_ranges_overlap_or_wrap(scales12, 12u, sc_out, 8u) ||
        lo_ranges_overlap_or_wrap(scales12, 12u, mn_out, 8u) ||
        lo_ranges_overlap_or_wrap(sc_out, 8u, mn_out, 8u)) {
        return IKC_LO_ERR_ALIASING;
    }
    for (j = 0u; j < 4u; ++j) {
        sc_out[j] = (uint8_t)(scales12[j] & 63u);
        mn_out[j] = (uint8_t)(scales12[j + 4u] & 63u);
    }
    for (j = 4u; j < 8u; ++j) {
        sc_out[j] = (uint8_t)(((uint32_t)scales12[j + 4u] & 0x0Fu) |
                              (((uint32_t)scales12[j - 4u] >> 6) << 4));
        mn_out[j] = (uint8_t)(((uint32_t)scales12[j + 4u] >> 4) |
                              (((uint32_t)scales12[j] >> 6) << 4));
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_pack_scale_min_k4(const uint8_t sc[8],
                                   const uint8_t mn[8],
                                   uint8_t scales12_out[12]) {
    uint8_t tmp[12];
    uint32_t j;
    if (!sc || !mn || !scales12_out) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    for (j = 0u; j < 8u; ++j) {
        if (sc[j] > 63u || mn[j] > 63u) {
            return IKC_LO_ERR_INVALID_ARG;
        }
    }
    lo_fill_bytes(tmp, 0u, 12u);
    for (j = 0u; j < 4u; ++j) {
        tmp[j] = (uint8_t)(sc[j] & 63u);
        tmp[j + 4u] = (uint8_t)(mn[j] & 63u);
    }
    for (j = 4u; j < 8u; ++j) {
        tmp[j + 4u] = (uint8_t)(((uint32_t)sc[j] & 0x0Fu) |
                                (((uint32_t)mn[j] & 0x0Fu) << 4));
        tmp[j - 4u] = (uint8_t)((uint32_t)tmp[j - 4u] |
                                (((uint32_t)sc[j] >> 4) << 6));
        tmp[j] = (uint8_t)((uint32_t)tmp[j] |
                           (((uint32_t)mn[j] >> 4) << 6));
    }
    lo_copy_bytes(scales12_out, tmp, 12u);
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_q4k_to_mlx_affine(const uint8_t block[IKC_Q4K_BLOCK_BYTES],
                                   ikc_q4k_mlx_affine_t *out) {
    uint16_t d_h, dmin_h;
    double d, dmin;
    uint8_t sc[8], mn[8];
    ikc_lo_status_t st;
    uint32_t j, c, l;

    if (!block || !out) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 0u);
    dmin_h = ikc_rd_u16_le(block + 2u);
    if (!ikc_fp16_is_finite(d_h) || !ikc_fp16_is_finite(dmin_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    st = ikc_unpack_scale_min_k4(block + 4u, sc, mn);
    if (st != IKC_LO_OK) {
        return st;
    }
    d = ikc_fp16_to_f64(d_h);
    dmin = ikc_fp16_to_f64(dmin_h);
    for (j = 0u; j < 8u; ++j) {
        double s = d * (double)sc[j];
        double b = -(dmin * (double)mn[j]);
        if (!ikc_lo_f64_is_finite(s) || !ikc_lo_f64_is_finite(b)) {
            return IKC_LO_ERR_NAN_POISON;
        }
        out->scale_f64[j] = s;
        out->bias_f64[j] = b;
        out->scale_f16[j] = ikc_f64_to_fp16_rne(s);
        out->bias_f16[j] = ikc_f64_to_fp16_rne(b);
    }
    for (c = 0u; c < 4u; ++c) {
        const uint8_t *q = block + 16u + c * 32u;
        for (l = 0u; l < 32u; ++l) {
            out->q[c * 64u + l] = (uint8_t)(q[l] & 0x0Fu);
            out->q[c * 64u + 32u + l] = (uint8_t)(q[l] >> 4);
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_mlx_affine_dequant_f64(const ikc_q4k_mlx_affine_t *aff,
                                        double dst256[IKC_Q4K_BLOCK_ELEMS]) {
    uint32_t j, l;
    if (!aff || !dst256) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    for (j = 0u; j < 8u; ++j) {
        if (!ikc_lo_f64_is_finite(aff->scale_f64[j]) ||
            !ikc_lo_f64_is_finite(aff->bias_f64[j])) {
            return IKC_LO_ERR_NAN_POISON;
        }
    }
    for (j = 0u; j < 8u; ++j) {
        double s = aff->scale_f64[j];
        double b = aff->bias_f64[j];
        for (l = 0u; l < 32u; ++l) {
            dst256[j * 32u + l] = s * (double)(aff->q[j * 32u + l] & 0x0Fu) + b;
        }
    }
    return IKC_LO_OK;
}

/* =========================================================================
 * GGML Legacy & IQ4_NL Single-Block & Matrix FP64 Decoders
 * ========================================================================= */

ikc_lo_status_t ikc_dequant_q4k_block_f64(const uint8_t block[IKC_Q4K_BLOCK_BYTES],
                                       double dst256[IKC_Q4K_BLOCK_ELEMS]) {
    uint16_t d_h, dmin_h;
    double d, dmin;
    uint8_t sc[8], mn[8];
    uint32_t c, l;
    ikc_lo_status_t st;

    if (!block || !dst256) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 0u);
    dmin_h = ikc_rd_u16_le(block + 2u);
    if (!ikc_fp16_is_finite(d_h) || !ikc_fp16_is_finite(dmin_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    st = ikc_unpack_scale_min_k4(block + 4u, sc, mn);
    if (st != IKC_LO_OK) {
        return st;
    }
    d = ikc_fp16_to_f64(d_h);
    dmin = ikc_fp16_to_f64(dmin_h);
    for (c = 0u; c < 4u; ++c) {
        const uint8_t *q = block + 16u + c * 32u;
        double d1 = d * (double)sc[2u * c];
        double m1 = dmin * (double)mn[2u * c];
        double d2 = d * (double)sc[2u * c + 1u];
        double m2 = dmin * (double)mn[2u * c + 1u];
        for (l = 0u; l < 32u; ++l) {
            dst256[c * 64u + l] = d1 * (double)(q[l] & 0x0Fu) - m1;
            dst256[c * 64u + 32u + l] = d2 * (double)(q[l] >> 4) - m2;
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_dequant_q5_0_block_f64(const uint8_t block[IKC_Q5_0_BLOCK_BYTES],
                                        double dst32[IKC_Q5_0_BLOCK_ELEMS]) {
    uint16_t d_h;
    uint32_t qh;
    double d;
    uint32_t j;

    if (!block || !dst32) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 0u);
    if (!ikc_fp16_is_finite(d_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    d = ikc_fp16_to_f64(d_h);
    qh = ikc_rd_u32_le(block + 2u);
    for (j = 0u; j < 16u; ++j) {
        uint8_t qbyte = block[6u + j];
        uint32_t xh0 = ((qh >> j) & 1u) << 4;
        uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
        int32_t x0 = (int32_t)((qbyte & 0x0Fu) | xh0) - 16;
        int32_t x1 = (int32_t)((qbyte >> 4) | xh1) - 16;
        dst32[j] = (double)x0 * d;
        dst32[j + 16u] = (double)x1 * d;
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_dequant_q5_1_block_f64(const uint8_t block[IKC_Q5_1_BLOCK_BYTES],
                                        double dst32[IKC_Q5_1_BLOCK_ELEMS]) {
    uint16_t d_h, m_h;
    uint32_t qh;
    double d, m;
    uint32_t j;

    if (!block || !dst32) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 0u);
    m_h = ikc_rd_u16_le(block + 2u);
    if (!ikc_fp16_is_finite(d_h) || !ikc_fp16_is_finite(m_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    d = ikc_fp16_to_f64(d_h);
    m = ikc_fp16_to_f64(m_h);
    qh = ikc_rd_u32_le(block + 4u);
    for (j = 0u; j < 16u; ++j) {
        uint8_t qbyte = block[8u + j];
        uint32_t xh0 = ((qh >> j) & 1u) << 4;
        uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
        uint32_t x0 = (qbyte & 0x0Fu) | xh0;
        uint32_t x1 = (qbyte >> 4) | xh1;
        dst32[j] = (double)x0 * d + m;
        dst32[j + 16u] = (double)x1 * d + m;
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_dequant_q6k_block_f64(const uint8_t block[IKC_Q6K_BLOCK_BYTES],
                                       double dst256[IKC_Q6K_BLOCK_ELEMS]) {
    uint16_t d_h;
    double d;
    uint32_t n, l;

    if (!block || !dst256) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 208u);
    if (!ikc_fp16_is_finite(d_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    d = ikc_fp16_to_f64(d_h);
    for (n = 0u; n < 256u; n += 128u) {
        const uint8_t *ql = block + (n / 2u);
        const uint8_t *qh = block + 128u + (n / 4u);
        const uint8_t *sc = block + 192u + (n / 16u);
        for (l = 0u; l < 32u; ++l) {
            uint32_t is = l / 16u;
            int32_t q1 = (int32_t)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            int32_t q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            int32_t q3 = (int32_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            int32_t q4 = (int32_t)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            dst256[n + l +  0u] = d * (double)(int8_t)sc[is + 0u] * (double)q1;
            dst256[n + l + 32u] = d * (double)(int8_t)sc[is + 2u] * (double)q2;
            dst256[n + l + 64u] = d * (double)(int8_t)sc[is + 4u] * (double)q3;
            dst256[n + l + 96u] = d * (double)(int8_t)sc[is + 6u] * (double)q4;
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_dequant_q8_0_block_f64(const uint8_t block[IKC_Q8_0_BLOCK_BYTES],
                                        double dst32[IKC_Q8_0_BLOCK_ELEMS]) {
    uint16_t d_h;
    double d;
    uint32_t j;

    if (!block || !dst32) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 0u);
    if (!ikc_fp16_is_finite(d_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    d = ikc_fp16_to_f64(d_h);
    for (j = 0u; j < 32u; ++j) {
        dst32[j] = d * (double)(int8_t)block[2u + j];
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_dequant_q8_1_block_f64(const uint8_t block[IKC_Q8_1_BLOCK_BYTES],
                                        double dst32[IKC_Q8_1_BLOCK_ELEMS]) {
    uint16_t d_h, s_h;
    double d;
    uint32_t j;

    if (!block || !dst32) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 0u);
    s_h = ikc_rd_u16_le(block + 2u);
    if (!ikc_fp16_is_finite(d_h) || !ikc_fp16_is_finite(s_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    d = ikc_fp16_to_f64(d_h);
    for (j = 0u; j < 32u; ++j) {
        dst32[j] = d * (double)(int8_t)block[4u + j];
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_q8_1_check_sum_f64(const uint8_t block[IKC_Q8_1_BLOCK_BYTES],
                                    double *out_expected_s,
                                    double *out_stored_s,
                                    double *out_abs_err) {
    uint16_t d_h, s_h;
    double d, stored_s, exp_s, diff;
    int32_t sum_q = 0;
    uint32_t j;

    if (!block || !out_expected_s || !out_stored_s || !out_abs_err) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 0u);
    s_h = ikc_rd_u16_le(block + 2u);
    if (!ikc_fp16_is_finite(d_h) || !ikc_fp16_is_finite(s_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    d = ikc_fp16_to_f64(d_h);
    stored_s = ikc_fp16_to_f64(s_h);
    for (j = 0u; j < 32u; ++j) {
        sum_q += (int32_t)(int8_t)block[4u + j];
    }
    exp_s = d * (double)sum_q;
    diff = exp_s - stored_s;
    if (diff < 0.0) {
        diff = -diff;
    }
    *out_expected_s = exp_s;
    *out_stored_s = stored_s;
    *out_abs_err = diff;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_dequant_iq4nl_block_f64(const uint8_t block[IKC_IQ4NL_BLOCK_BYTES],
                                         double dst32[IKC_IQ4NL_BLOCK_ELEMS]) {
    uint16_t d_h;
    double d;
    uint32_t j;

    if (!block || !dst32) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    d_h = ikc_rd_u16_le(block + 0u);
    if (!ikc_fp16_is_finite(d_h)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    d = ikc_fp16_to_f64(d_h);
    for (j = 0u; j < 16u; ++j) {
        uint8_t qbyte = block[2u + j];
        dst32[j] = d * (double)ikc_kvalues_iq4nl[qbyte & 0x0Fu];
        dst32[j + 16u] = d * (double)ikc_kvalues_iq4nl[qbyte >> 4];
    }
    return IKC_LO_OK;
}

static ikc_lo_status_t lo_dequant_ggml_block_f64(ikc_lo_dtype_t dtype,
                                              const uint8_t *blk,
                                              double *dst) {
    switch (dtype) {
        case IKC_LO_DTYPE_Q4_K:   return ikc_dequant_q4k_block_f64(blk, dst);
        case IKC_LO_DTYPE_Q5_0:   return ikc_dequant_q5_0_block_f64(blk, dst);
        case IKC_LO_DTYPE_Q5_1:   return ikc_dequant_q5_1_block_f64(blk, dst);
        case IKC_LO_DTYPE_Q6_K:   return ikc_dequant_q6k_block_f64(blk, dst);
        case IKC_LO_DTYPE_Q8_0:   return ikc_dequant_q8_0_block_f64(blk, dst);
        case IKC_LO_DTYPE_Q8_1:   return ikc_dequant_q8_1_block_f64(blk, dst);
        case IKC_LO_DTYPE_IQ4_NL: return ikc_dequant_iq4nl_block_f64(blk, dst);
        default:               return IKC_LO_ERR_BAD_DTYPE;
    }
}

static ikc_lo_status_t lo_validate_ggml_block_scales(ikc_lo_dtype_t dtype,
                                                  const uint8_t *blk) {
    switch (dtype) {
        case IKC_LO_DTYPE_Q4_K:
            return (ikc_fp16_is_finite(ikc_rd_u16_le(blk + 0u)) &&
                    ikc_fp16_is_finite(ikc_rd_u16_le(blk + 2u)))
                   ? IKC_LO_OK : IKC_LO_ERR_NAN_POISON;
        case IKC_LO_DTYPE_Q5_0:
            return ikc_fp16_is_finite(ikc_rd_u16_le(blk + 0u))
                   ? IKC_LO_OK : IKC_LO_ERR_NAN_POISON;
        case IKC_LO_DTYPE_Q5_1:
            return (ikc_fp16_is_finite(ikc_rd_u16_le(blk + 0u)) &&
                    ikc_fp16_is_finite(ikc_rd_u16_le(blk + 2u)))
                   ? IKC_LO_OK : IKC_LO_ERR_NAN_POISON;
        case IKC_LO_DTYPE_Q6_K:
            return ikc_fp16_is_finite(ikc_rd_u16_le(blk + 208u))
                   ? IKC_LO_OK : IKC_LO_ERR_NAN_POISON;
        case IKC_LO_DTYPE_Q8_0:
            return ikc_fp16_is_finite(ikc_rd_u16_le(blk + 0u))
                   ? IKC_LO_OK : IKC_LO_ERR_NAN_POISON;
        case IKC_LO_DTYPE_Q8_1:
            return (ikc_fp16_is_finite(ikc_rd_u16_le(blk + 0u)) &&
                    ikc_fp16_is_finite(ikc_rd_u16_le(blk + 2u)))
                   ? IKC_LO_OK : IKC_LO_ERR_NAN_POISON;
        case IKC_LO_DTYPE_IQ4_NL:
            return ikc_fp16_is_finite(ikc_rd_u16_le(blk + 0u))
                   ? IKC_LO_OK : IKC_LO_ERR_NAN_POISON;
        default:
            return IKC_LO_ERR_BAD_DTYPE;
    }
}

ikc_lo_status_t ikc_ggml_raw_bytes(ikc_lo_dtype_t dtype,
                                uint32_t rows, uint32_t k,
                                size_t *out_bytes) {
    uint32_t blk_elems, blk_bytes;
    size_t k_blocks, total_blocks, total_bytes;
    ikc_lo_status_t st;

    if (!out_bytes) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    if (rows == 0u || k == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = ikc_gguf_dtype_info(dtype, &blk_elems, &blk_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    if ((k % blk_elems) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    k_blocks = (size_t)(k / blk_elems);
    if (!lo_mul_size((size_t)rows, k_blocks, &total_blocks) ||
        !lo_mul_size(total_blocks, (size_t)blk_bytes, &total_bytes)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    *out_bytes = total_bytes;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_dequant_ggml_matrix_f64(ikc_lo_dtype_t dtype,
                                         uint32_t rows, uint32_t k,
                                         const uint8_t *src_ggml, size_t src_bytes,
                                         double *dst_f64, size_t dst_elems) {
    uint32_t blk_elems, blk_bytes;
    size_t need_bytes, need_elems, n_blocks, b;
    ikc_lo_status_t st;

    if (!src_ggml || !dst_f64) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = ikc_ggml_raw_bytes(dtype, rows, k, &need_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (src_bytes < need_bytes) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k, &need_elems)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (dst_elems < need_elems) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    st = ikc_gguf_dtype_info(dtype, &blk_elems, &blk_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    n_blocks = need_bytes / (size_t)blk_bytes;

    /* Pass 1: validate all FP16 scales before mutating dst_f64. */
    for (b = 0u; b < n_blocks; ++b) {
        st = lo_validate_ggml_block_scales(dtype, src_ggml + b * (size_t)blk_bytes);
        if (st != IKC_LO_OK) {
            return st;
        }
    }
    /* Pass 2: exact FP64 decode. */
    for (b = 0u; b < n_blocks; ++b) {
        st = lo_dequant_ggml_block_f64(dtype,
                                       src_ggml + b * (size_t)blk_bytes,
                                       dst_f64 + b * (size_t)blk_elems);
        if (st != IKC_LO_OK) {
            return st;
        }
    }
    return IKC_LO_OK;
}

/* =========================================================================
 * Planar SoA `soatile16` Field Descriptor Table & Packers / Unpackers
 * ========================================================================= */

typedef struct lo_field_desc {
    uint16_t raw_off;
    uint16_t len;
    uint16_t plane_off; /* Offset within 16-row tile (plane_off == sum of prior 16*len) */
} lo_field_desc_t;

static uint32_t lo_xetile_fields(ikc_lo_dtype_t dtype, lo_field_desc_t out[4]) {
    switch (dtype) {
        case IKC_LO_DTYPE_Q4_K:
            /* [qs 2048 | scales 192 | d 32 | dmin 32] = 2304 B */
            out[0].raw_off = 16u;  out[0].len = 128u; out[0].plane_off = 0u;
            out[1].raw_off = 4u;   out[1].len = 12u;  out[1].plane_off = 2048u;
            out[2].raw_off = 0u;   out[2].len = 2u;   out[2].plane_off = 2240u;
            out[3].raw_off = 2u;   out[3].len = 2u;   out[3].plane_off = 2272u;
            return 4u;
        case IKC_LO_DTYPE_Q5_0:
            /* [qs 256 | qh 64 | d 32] = 352 B */
            out[0].raw_off = 6u;   out[0].len = 16u;  out[0].plane_off = 0u;
            out[1].raw_off = 2u;   out[1].len = 4u;   out[1].plane_off = 256u;
            out[2].raw_off = 0u;   out[2].len = 2u;   out[2].plane_off = 320u;
            return 3u;
        case IKC_LO_DTYPE_Q5_1:
            /* [qs 256 | qh 64 | d 32 | m 32] = 384 B */
            out[0].raw_off = 8u;   out[0].len = 16u;  out[0].plane_off = 0u;
            out[1].raw_off = 4u;   out[1].len = 4u;   out[1].plane_off = 256u;
            out[2].raw_off = 0u;   out[2].len = 2u;   out[2].plane_off = 320u;
            out[3].raw_off = 2u;   out[3].len = 2u;   out[3].plane_off = 352u;
            return 4u;
        case IKC_LO_DTYPE_Q6_K:
            /* [ql 2048 | qh 1024 | scales 256 | d 32] = 3360 B */
            out[0].raw_off = 0u;   out[0].len = 128u; out[0].plane_off = 0u;
            out[1].raw_off = 128u; out[1].len = 64u;  out[1].plane_off = 2048u;
            out[2].raw_off = 192u; out[2].len = 16u;  out[2].plane_off = 3072u;
            out[3].raw_off = 208u; out[3].len = 2u;   out[3].plane_off = 3328u;
            return 4u;
        case IKC_LO_DTYPE_Q8_0:
            /* [qs 512 | d 32] = 544 B */
            out[0].raw_off = 2u;   out[0].len = 32u;  out[0].plane_off = 0u;
            out[1].raw_off = 0u;   out[1].len = 2u;   out[1].plane_off = 512u;
            return 2u;
        case IKC_LO_DTYPE_Q8_1:
            /* [qs 512 | d 32 | s 32] = 576 B */
            out[0].raw_off = 4u;   out[0].len = 32u;  out[0].plane_off = 0u;
            out[1].raw_off = 0u;   out[1].len = 2u;   out[1].plane_off = 512u;
            out[2].raw_off = 2u;   out[2].len = 2u;   out[2].plane_off = 544u;
            return 3u;
        case IKC_LO_DTYPE_IQ4_NL:
            /* [qs 256 | d 32] = 288 B */
            out[0].raw_off = 2u;   out[0].len = 16u;  out[0].plane_off = 0u;
            out[1].raw_off = 0u;   out[1].len = 2u;   out[1].plane_off = 256u;
            return 2u;
        default:
            return 0u;
    }
}

ikc_lo_status_t ikc_lo_soatile16_bytes(ikc_lo_dtype_t dtype,
                                uint32_t rows, uint32_t k,
                                size_t *out_bytes) {
    uint32_t blk_elems, blk_bytes, n_tiles;
    size_t k_blocks, tile_bytes, num_tiles_k, total;
    ikc_lo_status_t st;

    if (!out_bytes || rows == 0u || k == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = ikc_gguf_dtype_info(dtype, &blk_elems, &blk_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    if ((k % blk_elems) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    if (rows > UINT32_MAX - 15u) {
        return IKC_LO_ERR_OVERFLOW;
    }
    n_tiles = (rows + 15u) / 16u;
    k_blocks = (size_t)(k / blk_elems);
    tile_bytes = (size_t)IKC_LO_SOATILE16_ROWS * (size_t)blk_bytes;
    if (!lo_mul_size((size_t)n_tiles, k_blocks, &num_tiles_k) ||
        !lo_mul_size(num_tiles_k, tile_bytes, &total)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    *out_bytes = total;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_lo_soatile16_pack(ikc_lo_dtype_t dtype,
                               uint32_t rows, uint32_t k,
                               const uint8_t *src_ggml, size_t src_bytes,
                               uint8_t *dst_planar, size_t dst_bytes) {
    uint32_t blk_elems, blk_bytes, n_tiles, nf, t, kb, r, f;
    size_t need_src, need_dst, k_blocks, tile_bytes;
    lo_field_desc_t fields[4];
    ikc_lo_status_t st;

    if (!src_ggml || !dst_planar) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = ikc_ggml_raw_bytes(dtype, rows, k, &need_src);
    if (st != IKC_LO_OK) {
        return st;
    }
    st = ikc_lo_soatile16_bytes(dtype, rows, k, &need_dst);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (src_bytes < need_src || dst_bytes < need_dst) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (lo_ranges_overlap_or_wrap(src_ggml, need_src, dst_planar, need_dst)) {
        return IKC_LO_ERR_ALIASING;
    }
    st = ikc_gguf_dtype_info(dtype, &blk_elems, &blk_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    nf = lo_xetile_fields(dtype, fields);
    if (nf == 0u) {
        return IKC_LO_ERR_BAD_DTYPE;
    }
    n_tiles = (rows + 15u) / 16u;
    k_blocks = (size_t)(k / blk_elems);
    tile_bytes = (size_t)IKC_LO_SOATILE16_ROWS * (size_t)blk_bytes;

    for (t = 0u; t < n_tiles; ++t) {
        for (kb = 0u; kb < (uint32_t)k_blocks; ++kb) {
            uint8_t *tile = dst_planar + (((size_t)t * k_blocks + (size_t)kb) * tile_bytes);
            for (r = 0u; r < IKC_LO_SOATILE16_ROWS; ++r) {
                uint32_t row = t * IKC_LO_SOATILE16_ROWS + r;
                if (row < rows) {
                    const uint8_t *blk = src_ggml +
                                         (((size_t)row * k_blocks + (size_t)kb) *
                                          (size_t)blk_bytes);
                    for (f = 0u; f < nf; ++f) {
                        uint8_t *dst_f = tile + (size_t)fields[f].plane_off +
                                         (size_t)r * (size_t)fields[f].len;
                        lo_copy_bytes(dst_f, blk + (size_t)fields[f].raw_off,
                                      (size_t)fields[f].len);
                    }
                } else {
                    /* Strict zero-fill for tail rows when rows % 16 != 0 */
                    for (f = 0u; f < nf; ++f) {
                        uint8_t *dst_f = tile + (size_t)fields[f].plane_off +
                                         (size_t)r * (size_t)fields[f].len;
                        lo_fill_bytes(dst_f, 0u, (size_t)fields[f].len);
                    }
                }
            }
        }
    }
    return IKC_LO_OK;
}

static ikc_lo_status_t lo_xetile16_check_zero_pad(const lo_field_desc_t fields[4],
                                               uint32_t nf,
                                               uint32_t rows,
                                               uint32_t n_tiles,
                                               size_t k_blocks,
                                               size_t tile_bytes,
                                               const uint8_t *src_planar) {
    uint32_t t, kb, r, f, i;
    if ((rows % IKC_LO_SOATILE16_ROWS) == 0u || n_tiles == 0u) {
        return IKC_LO_OK;
    }
    t = n_tiles - 1u;
    for (kb = 0u; kb < (uint32_t)k_blocks; ++kb) {
        const uint8_t *tile = src_planar +
                              (((size_t)t * k_blocks + (size_t)kb) * tile_bytes);
        for (r = rows % IKC_LO_SOATILE16_ROWS; r < IKC_LO_SOATILE16_ROWS; ++r) {
            for (f = 0u; f < nf; ++f) {
                const uint8_t *p = tile + (size_t)fields[f].plane_off +
                                   (size_t)r * (size_t)fields[f].len;
                for (i = 0u; i < (uint32_t)fields[f].len; ++i) {
                    if (p[i] != 0u) {
                        return IKC_LO_ERR_BAD_PAD;
                    }
                }
            }
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_lo_soatile16_unpack(ikc_lo_dtype_t dtype,
                                 uint32_t rows, uint32_t k,
                                 const uint8_t *src_planar, size_t src_bytes,
                                 uint8_t *dst_ggml, size_t dst_bytes,
                                 uint32_t flags) {
    uint32_t blk_elems, blk_bytes, n_tiles, nf, t, kb, r, f;
    size_t need_src, need_dst, k_blocks, tile_bytes;
    lo_field_desc_t fields[4];
    ikc_lo_status_t st;

    if (!src_planar || !dst_ggml) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = ikc_lo_soatile16_bytes(dtype, rows, k, &need_src);
    if (st != IKC_LO_OK) {
        return st;
    }
    st = ikc_ggml_raw_bytes(dtype, rows, k, &need_dst);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (src_bytes < need_src || dst_bytes < need_dst) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (lo_ranges_overlap_or_wrap(src_planar, need_src, dst_ggml, need_dst)) {
        return IKC_LO_ERR_ALIASING;
    }
    st = ikc_gguf_dtype_info(dtype, &blk_elems, &blk_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    nf = lo_xetile_fields(dtype, fields);
    if (nf == 0u) {
        return IKC_LO_ERR_BAD_DTYPE;
    }
    n_tiles = (rows + 15u) / 16u;
    k_blocks = (size_t)(k / blk_elems);
    tile_bytes = (size_t)IKC_LO_SOATILE16_ROWS * (size_t)blk_bytes;

    if ((flags & IKC_LO_SOATILE_FLAG_STRICT_ZERO_PAD) != 0u) {
        st = lo_xetile16_check_zero_pad(fields, nf, rows, n_tiles, k_blocks,
                                        tile_bytes, src_planar);
        if (st != IKC_LO_OK) {
            return st;
        }
    }

    for (t = 0u; t < n_tiles; ++t) {
        for (kb = 0u; kb < (uint32_t)k_blocks; ++kb) {
            const uint8_t *tile = src_planar +
                                  (((size_t)t * k_blocks + (size_t)kb) * tile_bytes);
            for (r = 0u; r < IKC_LO_SOATILE16_ROWS; ++r) {
                uint32_t row = t * IKC_LO_SOATILE16_ROWS + r;
                if (row >= rows) {
                    break;
                }
                uint8_t *blk = dst_ggml +
                               (((size_t)row * k_blocks + (size_t)kb) *
                                (size_t)blk_bytes);
                for (f = 0u; f < nf; ++f) {
                    const uint8_t *src_f = tile + (size_t)fields[f].plane_off +
                                           (size_t)r * (size_t)fields[f].len;
                    lo_copy_bytes(blk + (size_t)fields[f].raw_off, src_f,
                                  (size_t)fields[f].len);
                }
            }
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_lo_soatile16_dequant_f64(ikc_lo_dtype_t dtype,
                                      uint32_t rows, uint32_t k,
                                      const uint8_t *src_planar, size_t src_bytes,
                                      double *dst_f64, size_t dst_elems,
                                      uint32_t flags) {
    uint32_t blk_elems, blk_bytes, n_tiles, nf, t, kb, r, f;
    size_t need_src, need_elems, k_blocks, tile_bytes;
    lo_field_desc_t fields[4];
    uint8_t scratch_blk[IKC_Q6K_BLOCK_BYTES]; /* 210 B >= max GGML block size */
    ikc_lo_status_t st;

    if (!src_planar || !dst_f64) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = ikc_lo_soatile16_bytes(dtype, rows, k, &need_src);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (src_bytes < need_src) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k, &need_elems)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (dst_elems < need_elems) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    st = ikc_gguf_dtype_info(dtype, &blk_elems, &blk_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    nf = lo_xetile_fields(dtype, fields);
    if (nf == 0u) {
        return IKC_LO_ERR_BAD_DTYPE;
    }
    n_tiles = (rows + 15u) / 16u;
    k_blocks = (size_t)(k / blk_elems);
    tile_bytes = (size_t)IKC_LO_SOATILE16_ROWS * (size_t)blk_bytes;

    if ((flags & IKC_LO_SOATILE_FLAG_STRICT_ZERO_PAD) != 0u) {
        st = lo_xetile16_check_zero_pad(fields, nf, rows, n_tiles, k_blocks,
                                        tile_bytes, src_planar);
        if (st != IKC_LO_OK) {
            return st;
        }
    }

    /* Pass 1: validate every active block's FP16 scales before mutating dst_f64. */
    for (t = 0u; t < n_tiles; ++t) {
        for (kb = 0u; kb < (uint32_t)k_blocks; ++kb) {
            const uint8_t *tile = src_planar +
                                  (((size_t)t * k_blocks + (size_t)kb) * tile_bytes);
            for (r = 0u; r < IKC_LO_SOATILE16_ROWS; ++r) {
                uint32_t row = t * IKC_LO_SOATILE16_ROWS + r;
                if (row >= rows) {
                    break;
                }
                for (f = 0u; f < nf; ++f) {
                    const uint8_t *src_f = tile + (size_t)fields[f].plane_off +
                                           (size_t)r * (size_t)fields[f].len;
                    lo_copy_bytes(scratch_blk + (size_t)fields[f].raw_off, src_f,
                                  (size_t)fields[f].len);
                }
                st = lo_validate_ggml_block_scales(dtype, scratch_blk);
                if (st != IKC_LO_OK) {
                    return st;
                }
            }
        }
    }

    /* Pass 2: dequantize strictly into dst_f64. */
    for (t = 0u; t < n_tiles; ++t) {
        for (kb = 0u; kb < (uint32_t)k_blocks; ++kb) {
            const uint8_t *tile = src_planar +
                                  (((size_t)t * k_blocks + (size_t)kb) * tile_bytes);
            for (r = 0u; r < IKC_LO_SOATILE16_ROWS; ++r) {
                uint32_t row = t * IKC_LO_SOATILE16_ROWS + r;
                double *row_out;
                if (row >= rows) {
                    break;
                }
                for (f = 0u; f < nf; ++f) {
                    const uint8_t *src_f = tile + (size_t)fields[f].plane_off +
                                           (size_t)r * (size_t)fields[f].len;
                    lo_copy_bytes(scratch_blk + (size_t)fields[f].raw_off, src_f,
                                  (size_t)fields[f].len);
                }
                row_out = dst_f64 + ((size_t)row * (size_t)k + (size_t)kb * (size_t)blk_elems);
                st = lo_dequant_ggml_block_f64(dtype, scratch_blk, row_out);
                if (st != IKC_LO_OK) {
                    return st;
                }
            }
        }
    }
    return IKC_LO_OK;
}

/* =========================================================================
 * OCP-MX & NVFP4 128x4 Swizzled Scale Interleave
 * ========================================================================= */

ikc_lo_status_t ikc_mx_padded_rows(uint32_t rows, uint32_t *out_padded) {
    uint32_t m_tiles;
    if (!out_padded || rows == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    if (rows > UINT32_MAX - (IKC_MX_TILE_M - 1u)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    m_tiles = (rows + IKC_MX_TILE_M - 1u) / IKC_MX_TILE_M;
    if (!lo_mul_u32(m_tiles, IKC_MX_TILE_M, out_padded)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_mx_padded_kblocks(uint32_t k_blocks, uint32_t *out_padded) {
    uint32_t k_tiles;
    if (!out_padded || k_blocks == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    if (k_blocks > UINT32_MAX - (IKC_MX_TILE_K - 1u)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    k_tiles = (k_blocks + IKC_MX_TILE_K - 1u) / IKC_MX_TILE_K;
    if (!lo_mul_u32(k_tiles, IKC_MX_TILE_K, out_padded)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_mx_swizzled_scale_bytes_2d(uint32_t rows, uint32_t k_blocks,
                                            size_t *out_bytes) {
    uint32_t rows_p, kb_p;
    size_t total;
    ikc_lo_status_t st;

    if (!out_bytes) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = ikc_mx_padded_rows(rows, &rows_p);
    if (st != IKC_LO_OK) {
        return st;
    }
    st = ikc_mx_padded_kblocks(k_blocks, &kb_p);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)rows_p, (size_t)kb_p, &total)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    *out_bytes = total;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_mx_swizzled_scale_bytes_3d(uint32_t batch, uint32_t rows,
                                            uint32_t k_blocks, size_t *out_bytes) {
    size_t slice, total;
    ikc_lo_status_t st;

    if (!out_bytes || batch == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &slice);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)batch, slice, &total)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    *out_bytes = total;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_mx_swizzle_offset_128x4(uint32_t row, uint32_t k_blk,
                                         uint32_t k_tiles, size_t *out_offset) {
    uint32_t m_tile, k_tile, outer_m, inner_m, inner_k;
    size_t tile_idx, base, off;

    if (!out_offset || k_tiles == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    m_tile = row / IKC_MX_TILE_M;
    k_tile = k_blk / IKC_MX_TILE_K;
    if (k_tile >= k_tiles) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    outer_m = row % IKC_MX_ATOM_OUTER_M;
    inner_m = (row % IKC_MX_TILE_M) / IKC_MX_ATOM_OUTER_M;
    inner_k = k_blk % IKC_MX_TILE_K;

    if (!lo_mul_size((size_t)m_tile, (size_t)k_tiles, &tile_idx) ||
        !lo_add_size(tile_idx, (size_t)k_tile, &tile_idx) ||
        !lo_mul_size(tile_idx, (size_t)IKC_MX_TILE_BYTES, &base) ||
        !lo_add_size(base,
                     (size_t)outer_m * 16u + (size_t)inner_m * 4u + (size_t)inner_k,
                     &off)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    *out_offset = off;
    return IKC_LO_OK;
}

static int lo_scale_byte_is_nan(uint8_t b, uint32_t flags) {
    if ((flags & IKC_MX_FLAG_USE_E4M3FN_DOMAIN) != 0u) {
        return ((b & 0x7Fu) == 0x7Fu);
    }
    if ((flags & IKC_MX_FLAG_USE_UE8M0_DOMAIN) != 0u) {
        return (b == IKC_UE8M0_NAN);
    }
    return (b == IKC_UE8M0_NAN); /* Default: UE8M0 domain */
}

static ikc_lo_status_t lo_check_mx_scale_flags(uint32_t rows, uint32_t k_blocks,
                                            uint32_t flags) {
    if ((flags & IKC_MX_FLAG_REQUIRE_ALIGNED_ROWS) != 0u &&
        (rows % IKC_MX_TILE_M) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    if ((flags & IKC_MX_FLAG_REQUIRE_ALIGNED_K4) != 0u &&
        (k_blocks % IKC_MX_TILE_K) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    if ((flags & IKC_MX_FLAG_USE_UE8M0_DOMAIN) != 0u &&
        (flags & IKC_MX_FLAG_USE_E4M3FN_DOMAIN) != 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_ocp_mx_interleave_scales_128x4(uint32_t rows, uint32_t k_blocks,
                                                const uint8_t *src_rowmajor,
                                                size_t src_bytes,
                                                uint8_t *dst_swizzled,
                                                size_t dst_bytes,
                                                uint8_t pad_byte,
                                                uint32_t flags) {
    size_t rm_bytes, swiz_bytes, i;
    uint32_t rows_p, kb_p, k_tiles, r, kb;
    ikc_lo_status_t st;

    if (!src_rowmajor || !dst_swizzled || rows == 0u || k_blocks == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &rm_bytes)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &swiz_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (src_bytes < rm_bytes || dst_bytes < swiz_bytes) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (lo_ranges_overlap_or_wrap(src_rowmajor, rm_bytes, dst_swizzled, swiz_bytes)) {
        return IKC_LO_ERR_ALIASING;
    }
    if ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) == 0u) {
        if (lo_scale_byte_is_nan(pad_byte, flags)) {
            return IKC_LO_ERR_NAN_POISON;
        }
        for (i = 0u; i < rm_bytes; ++i) {
            if (lo_scale_byte_is_nan(src_rowmajor[i], flags)) {
                return IKC_LO_ERR_NAN_POISON;
            }
        }
    }

    (void)ikc_mx_padded_rows(rows, &rows_p);
    (void)ikc_mx_padded_kblocks(k_blocks, &kb_p);
    k_tiles = kb_p / IKC_MX_TILE_K;

    lo_fill_bytes(dst_swizzled, pad_byte, swiz_bytes);
    for (r = 0u; r < rows; ++r) {
        for (kb = 0u; kb < k_blocks; ++kb) {
            size_t off = 0u;
            (void)ikc_mx_swizzle_offset_128x4(r, kb, k_tiles, &off);
            dst_swizzled[off] = src_rowmajor[(size_t)r * (size_t)k_blocks + (size_t)kb];
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_ocp_mx_deinterleave_scales_128x4(uint32_t rows, uint32_t k_blocks,
                                                  const uint8_t *src_swizzled,
                                                  size_t src_bytes,
                                                  uint8_t *dst_rowmajor,
                                                  size_t dst_bytes,
                                                  uint8_t expected_pad_byte,
                                                  uint32_t flags) {
    size_t rm_bytes, swiz_bytes;
    uint32_t rows_p, kb_p, k_tiles, r, kb;
    ikc_lo_status_t st;

    if (!src_swizzled || !dst_rowmajor || rows == 0u || k_blocks == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &rm_bytes)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &swiz_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (src_bytes < swiz_bytes || dst_bytes < rm_bytes) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (lo_ranges_overlap_or_wrap(src_swizzled, swiz_bytes, dst_rowmajor, rm_bytes)) {
        return IKC_LO_ERR_ALIASING;
    }

    (void)ikc_mx_padded_rows(rows, &rows_p);
    (void)ikc_mx_padded_kblocks(k_blocks, &kb_p);
    k_tiles = kb_p / IKC_MX_TILE_K;

    /* Pass 1: validate active NaN scales & padding bytes before mutating dst_rowmajor. */
    for (r = 0u; r < rows_p; ++r) {
        for (kb = 0u; kb < kb_p; ++kb) {
            size_t off = 0u;
            uint8_t val;
            (void)ikc_mx_swizzle_offset_128x4(r, kb, k_tiles, &off);
            val = src_swizzled[off];
            if (r < rows && kb < k_blocks) {
                if ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) == 0u &&
                    lo_scale_byte_is_nan(val, flags)) {
                    return IKC_LO_ERR_NAN_POISON;
                }
            } else if ((flags & IKC_MX_FLAG_STRICT_ZERO_PAD) != 0u) {
                if (val != expected_pad_byte) {
                    return IKC_LO_ERR_BAD_PAD;
                }
            }
        }
    }

    /* Pass 2: scatter active values to row-major output. */
    for (r = 0u; r < rows; ++r) {
        for (kb = 0u; kb < k_blocks; ++kb) {
            size_t off = 0u;
            (void)ikc_mx_swizzle_offset_128x4(r, kb, k_tiles, &off);
            dst_rowmajor[(size_t)r * (size_t)k_blocks + (size_t)kb] = src_swizzled[off];
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_ocp_mx_interleave_scales_batched_128x4(uint32_t batch,
                                                        uint32_t rows,
                                                        uint32_t k_blocks,
                                                        const uint8_t *src_rowmajor,
                                                        size_t src_bytes,
                                                        uint8_t *dst_swizzled,
                                                        size_t dst_bytes,
                                                        uint8_t pad_byte,
                                                        uint32_t flags) {
    size_t rm_slice, swiz_slice, rm_total, swiz_total, i;
    uint32_t b;
    ikc_lo_status_t st;

    if (!src_rowmajor || !dst_swizzled || batch == 0u || rows == 0u || k_blocks == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &rm_slice) ||
        !lo_mul_size((size_t)batch, rm_slice, &rm_total)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &swiz_slice);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)batch, swiz_slice, &swiz_total)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (src_bytes < rm_total || dst_bytes < swiz_total) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (lo_ranges_overlap_or_wrap(src_rowmajor, rm_total, dst_swizzled, swiz_total)) {
        return IKC_LO_ERR_ALIASING;
    }
    /* Validate all batches before writing any batch slice */
    if ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) == 0u) {
        if (lo_scale_byte_is_nan(pad_byte, flags)) {
            return IKC_LO_ERR_NAN_POISON;
        }
        for (i = 0u; i < rm_total; ++i) {
            if (lo_scale_byte_is_nan(src_rowmajor[i], flags)) {
                return IKC_LO_ERR_NAN_POISON;
            }
        }
    }
    for (b = 0u; b < batch; ++b) {
        st = ikc_ocp_mx_interleave_scales_128x4(
            rows, k_blocks,
            src_rowmajor + (size_t)b * rm_slice, rm_slice,
            dst_swizzled + (size_t)b * swiz_slice, swiz_slice,
            pad_byte, flags);
        if (st != IKC_LO_OK) {
            return st;
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_ocp_mx_deinterleave_scales_batched_128x4(uint32_t batch,
                                                          uint32_t rows,
                                                          uint32_t k_blocks,
                                                          const uint8_t *src_swizzled,
                                                          size_t src_bytes,
                                                          uint8_t *dst_rowmajor,
                                                          size_t dst_bytes,
                                                          uint8_t expected_pad_byte,
                                                          uint32_t flags) {
    size_t rm_slice, swiz_slice, rm_total, swiz_total;
    uint32_t b, rows_p, kb_p, k_tiles, r, kb;
    ikc_lo_status_t st;

    if (!src_swizzled || !dst_rowmajor || batch == 0u || rows == 0u || k_blocks == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &rm_slice) ||
        !lo_mul_size((size_t)batch, rm_slice, &rm_total)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &swiz_slice);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)batch, swiz_slice, &swiz_total)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (src_bytes < swiz_total || dst_bytes < rm_total) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (lo_ranges_overlap_or_wrap(src_swizzled, swiz_total, dst_rowmajor, rm_total)) {
        return IKC_LO_ERR_ALIASING;
    }
    (void)ikc_mx_padded_rows(rows, &rows_p);
    (void)ikc_mx_padded_kblocks(k_blocks, &kb_p);
    k_tiles = kb_p / IKC_MX_TILE_K;

    /* Pass 1: validate every batch slice before mutating dst_rowmajor */
    for (b = 0u; b < batch; ++b) {
        const uint8_t *src_b = src_swizzled + (size_t)b * swiz_slice;
        for (r = 0u; r < rows_p; ++r) {
            for (kb = 0u; kb < kb_p; ++kb) {
                size_t off = 0u;
                uint8_t val;
                (void)ikc_mx_swizzle_offset_128x4(r, kb, k_tiles, &off);
                val = src_b[off];
                if (r < rows && kb < k_blocks) {
                    if ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) == 0u &&
                        lo_scale_byte_is_nan(val, flags)) {
                        return IKC_LO_ERR_NAN_POISON;
                    }
                } else if ((flags & IKC_MX_FLAG_STRICT_ZERO_PAD) != 0u) {
                    if (val != expected_pad_byte) {
                        return IKC_LO_ERR_BAD_PAD;
                    }
                }
            }
        }
    }
    for (b = 0u; b < batch; ++b) {
        st = ikc_ocp_mx_deinterleave_scales_128x4(
            rows, k_blocks,
            src_swizzled + (size_t)b * swiz_slice, swiz_slice,
            dst_rowmajor + (size_t)b * rm_slice, rm_slice,
            expected_pad_byte, flags);
        if (st != IKC_LO_OK) {
            return st;
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_ocp_mx_shuffle_rows_scales_128x4(uint32_t rows, uint32_t k_blocks,
                                                  const uint8_t *src_rowmajor,
                                                  size_t src_bytes,
                                                  const uint32_t *row_perm,
                                                  uint8_t *dst_swizzled,
                                                  size_t dst_bytes,
                                                  uint8_t pad_byte,
                                                  uint32_t flags) {
    uint8_t seen_bits[512]; /* Zero-heap bijection check up to 4096 rows */
    size_t rm_bytes, swiz_bytes, i;
    uint32_t kb_p, k_tiles, dst_r, src_r, kb;
    ikc_lo_status_t st;

    if (!src_rowmajor || !row_perm || !dst_swizzled || rows == 0u || k_blocks == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &rm_bytes)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &swiz_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (src_bytes < rm_bytes || dst_bytes < swiz_bytes) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (lo_ranges_overlap_or_wrap(src_rowmajor, rm_bytes, dst_swizzled, swiz_bytes)) {
        return IKC_LO_ERR_ALIASING;
    }
    /* Validate permutation is a bijection [0..rows-1] */
    if (rows <= 4096u) {
        lo_fill_bytes(seen_bits, 0u, sizeof(seen_bits));
        for (dst_r = 0u; dst_r < rows; ++dst_r) {
            uint32_t idx = row_perm[dst_r];
            uint8_t mask;
            if (idx >= rows) {
                return IKC_LO_ERR_INVALID_ARG;
            }
            mask = (uint8_t)(1u << (idx & 7u));
            if ((seen_bits[idx >> 3] & mask) != 0u) {
                return IKC_LO_ERR_INVALID_ARG;
            }
            seen_bits[idx >> 3] = (uint8_t)(seen_bits[idx >> 3] | mask);
        }
    } else {
        uint32_t j;
        for (dst_r = 0u; dst_r < rows; ++dst_r) {
            if (row_perm[dst_r] >= rows) {
                return IKC_LO_ERR_INVALID_ARG;
            }
            for (j = dst_r + 1u; j < rows; ++j) {
                if (row_perm[dst_r] == row_perm[j]) {
                    return IKC_LO_ERR_INVALID_ARG;
                }
            }
        }
    }
    if ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) == 0u) {
        if (lo_scale_byte_is_nan(pad_byte, flags)) {
            return IKC_LO_ERR_NAN_POISON;
        }
        for (i = 0u; i < rm_bytes; ++i) {
            if (lo_scale_byte_is_nan(src_rowmajor[i], flags)) {
                return IKC_LO_ERR_NAN_POISON;
            }
        }
    }

    (void)ikc_mx_padded_kblocks(k_blocks, &kb_p);
    k_tiles = kb_p / IKC_MX_TILE_K;

    lo_fill_bytes(dst_swizzled, pad_byte, swiz_bytes);
    for (dst_r = 0u; dst_r < rows; ++dst_r) {
        src_r = row_perm[dst_r];
        for (kb = 0u; kb < k_blocks; ++kb) {
            size_t off = 0u;
            (void)ikc_mx_swizzle_offset_128x4(dst_r, kb, k_tiles, &off);
            dst_swizzled[off] = src_rowmajor[(size_t)src_r * (size_t)k_blocks + (size_t)kb];
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_ocp_mx_verify_interleave_128x4(uint32_t rows, uint32_t k_blocks,
                                                const uint8_t *src_rowmajor,
                                                size_t src_bytes,
                                                const uint8_t *cand_swizzled,
                                                size_t cand_bytes,
                                                uint8_t expected_pad_byte,
                                                uint32_t flags,
                                                size_t *out_first_bad_offset) {
    size_t rm_bytes, swiz_bytes;
    uint32_t rows_p, kb_p, k_tiles, r, kb;
    ikc_lo_status_t st;

    if (!src_rowmajor || !cand_swizzled || rows == 0u || k_blocks == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &rm_bytes)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &swiz_bytes);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (src_bytes < rm_bytes || cand_bytes < swiz_bytes) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (cand_bytes != swiz_bytes) {
        return IKC_LO_ERR_BAD_PAD;
    }

    (void)ikc_mx_padded_rows(rows, &rows_p);
    (void)ikc_mx_padded_kblocks(k_blocks, &kb_p);
    k_tiles = kb_p / IKC_MX_TILE_K;

    for (r = 0u; r < rows_p; ++r) {
        for (kb = 0u; kb < kb_p; ++kb) {
            size_t off = 0u;
            uint8_t got;
            (void)ikc_mx_swizzle_offset_128x4(r, kb, k_tiles, &off);
            got = cand_swizzled[off];
            if (r < rows && kb < k_blocks) {
                uint8_t exp_val = src_rowmajor[(size_t)r * (size_t)k_blocks + (size_t)kb];
                if ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) == 0u &&
                    (lo_scale_byte_is_nan(got, flags) ||
                     lo_scale_byte_is_nan(exp_val, flags))) {
                    if (out_first_bad_offset) {
                        *out_first_bad_offset = off;
                    }
                    return IKC_LO_ERR_NAN_POISON;
                }
                if (got != exp_val) {
                    if (out_first_bad_offset) {
                        *out_first_bad_offset = off;
                    }
                    return IKC_LO_ERR_LAYOUT_MISMATCH;
                }
            } else if ((flags & IKC_MX_FLAG_STRICT_ZERO_PAD) != 0u) {
                if (got != expected_pad_byte) {
                    if (out_first_bad_offset) {
                        *out_first_bad_offset = off;
                    }
                    return IKC_LO_ERR_BAD_PAD;
                }
            }
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_ocp_mx_pad_moe_k(ikc_lo_dtype_t mx_dtype,
                                  uint32_t rows, uint32_t k_in, uint32_t k_pad,
                                  const uint8_t *src_weights, size_t src_w_bytes,
                                  const uint8_t *src_scales, size_t src_s_bytes,
                                  uint8_t *dst_weights, size_t dst_w_bytes,
                                  uint8_t *dst_scales, size_t dst_s_bytes,
                                  uint8_t scale_pad_byte, uint32_t flags) {
    size_t src_w_row, dst_w_row, src_s_row, dst_s_row;
    size_t need_sw, need_dw, need_ss, need_ds, i;
    uint32_t r;

    if (!src_weights || !src_scales || !dst_weights || !dst_scales ||
        rows == 0u || k_in == 0u || k_pad < k_in) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    if ((k_in % IKC_MX_BLOCK_ELEMS) != 0u || (k_pad % IKC_MX_BLOCK_ELEMS) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    if ((flags & IKC_MX_FLAG_REQUIRE_ALIGNED_K4) != 0u &&
        (k_pad % (IKC_MX_BLOCK_ELEMS * IKC_MX_TILE_K)) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    if (mx_dtype == IKC_LO_DTYPE_OCP_MXFP4) {
        src_w_row = (size_t)(k_in / 2u);
        dst_w_row = (size_t)(k_pad / 2u);
    } else if (mx_dtype == IKC_LO_DTYPE_OCP_MXFP8) {
        src_w_row = (size_t)k_in;
        dst_w_row = (size_t)k_pad;
    } else {
        return IKC_LO_ERR_BAD_DTYPE;
    }
    src_s_row = (size_t)(k_in / IKC_MX_BLOCK_ELEMS);
    dst_s_row = (size_t)(k_pad / IKC_MX_BLOCK_ELEMS);

    if (!lo_mul_size((size_t)rows, src_w_row, &need_sw) ||
        !lo_mul_size((size_t)rows, dst_w_row, &need_dw) ||
        !lo_mul_size((size_t)rows, src_s_row, &need_ss) ||
        !lo_mul_size((size_t)rows, dst_s_row, &need_ds)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (src_w_bytes < need_sw || dst_w_bytes < need_dw ||
        src_s_bytes < need_ss || dst_s_bytes < need_ds) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }
    if (lo_ranges_overlap_or_wrap(src_weights, need_sw, dst_weights, need_dw) ||
        lo_ranges_overlap_or_wrap(src_scales, need_ss, dst_scales, need_ds)) {
        return IKC_LO_ERR_ALIASING;
    }
    if ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) == 0u) {
        if (scale_pad_byte == IKC_UE8M0_NAN) {
            return IKC_LO_ERR_NAN_POISON;
        }
        for (i = 0u; i < need_ss; ++i) {
            if (src_scales[i] == IKC_UE8M0_NAN) {
                return IKC_LO_ERR_NAN_POISON;
            }
        }
    }
    for (r = 0u; r < rows; ++r) {
        uint8_t *dw = dst_weights + (size_t)r * dst_w_row;
        uint8_t *ds = dst_scales + (size_t)r * dst_s_row;
        lo_copy_bytes(dw, src_weights + (size_t)r * src_w_row, src_w_row);
        if (dst_w_row > src_w_row) {
            lo_fill_bytes(dw + src_w_row, 0u, dst_w_row - src_w_row);
        }
        lo_copy_bytes(ds, src_scales + (size_t)r * src_s_row, src_s_row);
        if (dst_s_row > src_s_row) {
            lo_fill_bytes(ds + src_s_row, scale_pad_byte, dst_s_row - src_s_row);
        }
    }
    return IKC_LO_OK;
}

/* =========================================================================
 * OCP-MX & NVFP4 FP64 Reference Decoders
 * ========================================================================= */

static ikc_lo_status_t lo_fetch_mx_scale(const uint8_t *scales,
                                      uint32_t row, uint32_t k_blk,
                                      uint32_t k_blocks, uint32_t k_tiles,
                                      ikc_layout_t layout,
                                      uint8_t *out_byte) {
    if (layout == IKC_LO_LAYOUT_ROW_MAJOR) {
        *out_byte = scales[(size_t)row * (size_t)k_blocks + (size_t)k_blk];
        return IKC_LO_OK;
    }
    if (layout == IKC_LO_LAYOUT_MX_INTERLEAVE_128X4) {
        size_t off = 0u;
        ikc_lo_status_t st = ikc_mx_swizzle_offset_128x4(row, k_blk, k_tiles, &off);
        if (st != IKC_LO_OK) {
            return st;
        }
        *out_byte = scales[off];
        return IKC_LO_OK;
    }
    return IKC_LO_ERR_UNSUPPORTED;
}

ikc_lo_status_t ikc_mxfp4_dequant_raw_block_f64(const uint8_t block[IKC_MXFP4_BLOCK_BYTES],
                                             uint32_t flags,
                                             double dst32[IKC_MX_BLOCK_ELEMS]) {
    uint8_t e8m0;
    double scale;
    uint32_t i;

    if (!block || !dst32) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    e8m0 = block[0];
    if (ikc_ue8m0_is_nan(e8m0) &&
        (flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) == 0u &&
        (flags & IKC_MX_FLAG_ALLOW_NONFINITE_OUT) == 0u) {
        return IKC_LO_ERR_NAN_POISON;
    }
    scale = ikc_ue8m0_to_f64(e8m0);
    for (i = 0u; i < IKC_MXFP4_PACKED_BYTES; ++i) {
        uint8_t byte = block[1u + i];
        dst32[2u * i] = ikc_e2m1_to_f64((uint8_t)(byte & 0x0Fu)) * scale;
        dst32[2u * i + 1u] = ikc_e2m1_to_f64((uint8_t)(byte >> 4)) * scale;
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_mxfp4_dequant_f64(uint32_t rows, uint32_t k,
                                   const uint8_t *packed_e2m1, size_t packed_bytes,
                                   const uint8_t *scales_ue8m0, size_t scales_bytes,
                                   ikc_layout_t scale_layout,
                                   ikc_lo_dtype_t scale_dtype,
                                   uint32_t flags,
                                   double *dst_f64, size_t dst_elems) {
    uint32_t k_blocks, kb_p, k_tiles, r, kb, i;
    size_t row_pbytes, need_pbytes, need_sbytes, need_elems;
    uint32_t allow_nf = ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) != 0u ||
                         (flags & IKC_MX_FLAG_ALLOW_NONFINITE_OUT) != 0u) ? 1u : 0u;
    ikc_lo_status_t st;

    if (!packed_e2m1 || !scales_ue8m0 || !dst_f64 || rows == 0u || k == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    if (scale_dtype != IKC_LO_DTYPE_UE8M0) {
        return IKC_LO_ERR_BAD_DTYPE;
    }
    if ((k % IKC_MX_BLOCK_ELEMS) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    k_blocks = k / IKC_MX_BLOCK_ELEMS;
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    row_pbytes = (size_t)(k / 2u);
    if (!lo_mul_size((size_t)rows, row_pbytes, &need_pbytes) ||
        !lo_mul_size((size_t)rows, (size_t)k, &need_elems)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (scale_layout == IKC_LO_LAYOUT_ROW_MAJOR) {
        if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &need_sbytes)) {
            return IKC_LO_ERR_OVERFLOW;
        }
        kb_p = k_blocks;
        k_tiles = 1u;
    } else if (scale_layout == IKC_LO_LAYOUT_MX_INTERLEAVE_128X4) {
        st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &need_sbytes);
        if (st != IKC_LO_OK) {
            return st;
        }
        (void)ikc_mx_padded_kblocks(k_blocks, &kb_p);
        k_tiles = kb_p / IKC_MX_TILE_K;
    } else {
        return IKC_LO_ERR_UNSUPPORTED;
    }
    if (packed_bytes < need_pbytes || scales_bytes < need_sbytes || dst_elems < need_elems) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }

    /* Pass 1: validate active scales */
    if (!allow_nf) {
        for (r = 0u; r < rows; ++r) {
            for (kb = 0u; kb < k_blocks; ++kb) {
                uint8_t s_byte = 0u;
                (void)lo_fetch_mx_scale(scales_ue8m0, r, kb, k_blocks, k_tiles,
                                        scale_layout, &s_byte);
                if (ikc_ue8m0_is_nan(s_byte)) {
                    return IKC_LO_ERR_NAN_POISON;
                }
            }
        }
    }
    /* Pass 2: dequantize */
    for (r = 0u; r < rows; ++r) {
        const uint8_t *rp = packed_e2m1 + (size_t)r * row_pbytes;
        double *rd = dst_f64 + (size_t)r * (size_t)k;
        for (kb = 0u; kb < k_blocks; ++kb) {
            uint8_t s_byte = 0u;
            double scale;
            (void)lo_fetch_mx_scale(scales_ue8m0, r, kb, k_blocks, k_tiles,
                                    scale_layout, &s_byte);
            scale = ikc_ue8m0_to_f64(s_byte);
            for (i = 0u; i < IKC_MXFP4_PACKED_BYTES; ++i) {
                uint8_t byte = rp[(size_t)kb * IKC_MXFP4_PACKED_BYTES + i];
                uint32_t c0 = kb * IKC_MX_BLOCK_ELEMS + 2u * i;
                rd[c0] = ikc_e2m1_to_f64((uint8_t)(byte & 0x0Fu)) * scale;
                rd[c0 + 1u] = ikc_e2m1_to_f64((uint8_t)(byte >> 4)) * scale;
            }
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_mxfp8_dequant_f64(uint32_t rows, uint32_t k,
                                   ikc_lo_dtype_t elem_dtype,
                                   const uint8_t *elems_fp8, size_t elems_bytes,
                                   const uint8_t *scales_ue8m0, size_t scales_bytes,
                                   ikc_layout_t scale_layout,
                                   ikc_lo_dtype_t scale_dtype,
                                   uint32_t flags,
                                   double *dst_f64, size_t dst_elems) {
    uint32_t k_blocks, kb_p, k_tiles, r, kb, i;
    size_t need_elems, need_sbytes;
    uint32_t allow_nf_scale = ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) != 0u ||
                               (flags & IKC_MX_FLAG_ALLOW_NONFINITE_OUT) != 0u) ? 1u : 0u;
    uint32_t allow_nf_elem = ((flags & IKC_MX_FLAG_ALLOW_NONFINITE_OUT) != 0u) ? 1u : 0u;
    ikc_lo_status_t st;

    if (!elems_fp8 || !scales_ue8m0 || !dst_f64 || rows == 0u || k == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    /* Explicit dialect enforcement: reject E4M3FNUZ (CDNA3) and non-MX FP8 tags */
    if (elem_dtype != IKC_LO_DTYPE_FP8_E4M3FN && elem_dtype != IKC_LO_DTYPE_FP8_E5M2) {
        return IKC_LO_ERR_BAD_DTYPE;
    }
    if (scale_dtype != IKC_LO_DTYPE_UE8M0) {
        return IKC_LO_ERR_BAD_DTYPE;
    }
    if ((k % IKC_MX_BLOCK_ELEMS) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    k_blocks = k / IKC_MX_BLOCK_ELEMS;
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (!lo_mul_size((size_t)rows, (size_t)k, &need_elems)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (scale_layout == IKC_LO_LAYOUT_ROW_MAJOR) {
        if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &need_sbytes)) {
            return IKC_LO_ERR_OVERFLOW;
        }
        kb_p = k_blocks;
        k_tiles = 1u;
    } else if (scale_layout == IKC_LO_LAYOUT_MX_INTERLEAVE_128X4) {
        st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &need_sbytes);
        if (st != IKC_LO_OK) {
            return st;
        }
        (void)ikc_mx_padded_kblocks(k_blocks, &kb_p);
        k_tiles = kb_p / IKC_MX_TILE_K;
    } else {
        return IKC_LO_ERR_UNSUPPORTED;
    }
    if (elems_bytes < need_elems || scales_bytes < need_sbytes || dst_elems < need_elems) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }

    /* Pass 1: validate active scales and FP8 elements before mutating dst_f64 */
    for (r = 0u; r < rows; ++r) {
        const uint8_t *re = elems_fp8 + (size_t)r * (size_t)k;
        for (kb = 0u; kb < k_blocks; ++kb) {
            uint8_t s_byte = 0u;
            (void)lo_fetch_mx_scale(scales_ue8m0, r, kb, k_blocks, k_tiles,
                                    scale_layout, &s_byte);
            if (!allow_nf_scale && ikc_ue8m0_is_nan(s_byte)) {
                return IKC_LO_ERR_NAN_POISON;
            }
            if (!allow_nf_elem) {
                for (i = 0u; i < IKC_MX_BLOCK_ELEMS; ++i) {
                    if (!ikc_fp8_is_finite(re[(size_t)kb * IKC_MX_BLOCK_ELEMS + i],
                                           elem_dtype)) {
                        return IKC_LO_ERR_NAN_POISON;
                    }
                }
            }
        }
    }

    /* Pass 2: exact FP64 decode */
    for (r = 0u; r < rows; ++r) {
        const uint8_t *re = elems_fp8 + (size_t)r * (size_t)k;
        double *rd = dst_f64 + (size_t)r * (size_t)k;
        for (kb = 0u; kb < k_blocks; ++kb) {
            uint8_t s_byte = 0u;
            double scale;
            (void)lo_fetch_mx_scale(scales_ue8m0, r, kb, k_blocks, k_tiles,
                                    scale_layout, &s_byte);
            scale = ikc_ue8m0_to_f64(s_byte);
            for (i = 0u; i < IKC_MX_BLOCK_ELEMS; ++i) {
                double ev = 0.0;
                uint32_t col = kb * IKC_MX_BLOCK_ELEMS + i;
                st = ikc_fp8_decode_f64(re[col], elem_dtype, allow_nf_elem, &ev);
                if (st != IKC_LO_OK) {
                    return st;
                }
                rd[col] = ev * scale;
            }
        }
    }
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_nvfp4_dequant_f64(uint32_t rows, uint32_t k,
                                   const uint8_t *packed_e2m1, size_t packed_bytes,
                                   const uint8_t *scales_e4m3fn, size_t scales_bytes,
                                   ikc_layout_t scale_layout,
                                   ikc_lo_dtype_t scale_dtype,
                                   float tensor_scale_f32,
                                   uint32_t flags,
                                   double *dst_f64, size_t dst_elems) {
    uint32_t k_blocks, kb_p, k_tiles, r, kb, i;
    size_t row_pbytes, need_pbytes, need_sbytes, need_elems;
    uint32_t allow_nf = ((flags & IKC_MX_FLAG_ALLOW_NAN_SCALE) != 0u ||
                         (flags & IKC_MX_FLAG_ALLOW_NONFINITE_OUT) != 0u) ? 1u : 0u;
    double gscale = (double)tensor_scale_f32;
    ikc_lo_status_t st;

    if (!packed_e2m1 || !scales_e4m3fn || !dst_f64 || rows == 0u || k == 0u) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    /* Explicit NVFP4 contract: block scale MUST be OCP E4M3FN (reject UE8M0/FNUZ) */
    if (scale_dtype != IKC_LO_DTYPE_FP8_E4M3FN) {
        return IKC_LO_ERR_BAD_DTYPE;
    }
    if (!allow_nf && !ikc_lo_f32_is_finite(tensor_scale_f32)) {
        return IKC_LO_ERR_NAN_POISON;
    }
    if ((k % IKC_NVFP4_GROUP_ELEMS) != 0u) {
        return IKC_LO_ERR_BAD_ALIGN;
    }
    k_blocks = k / IKC_NVFP4_GROUP_ELEMS;
    st = lo_check_mx_scale_flags(rows, k_blocks, flags);
    if (st != IKC_LO_OK) {
        return st;
    }
    row_pbytes = (size_t)(k / 2u);
    if (!lo_mul_size((size_t)rows, row_pbytes, &need_pbytes) ||
        !lo_mul_size((size_t)rows, (size_t)k, &need_elems)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (scale_layout == IKC_LO_LAYOUT_ROW_MAJOR) {
        if (!lo_mul_size((size_t)rows, (size_t)k_blocks, &need_sbytes)) {
            return IKC_LO_ERR_OVERFLOW;
        }
        kb_p = k_blocks;
        k_tiles = 1u;
    } else if (scale_layout == IKC_LO_LAYOUT_MX_INTERLEAVE_128X4) {
        st = ikc_mx_swizzled_scale_bytes_2d(rows, k_blocks, &need_sbytes);
        if (st != IKC_LO_OK) {
            return st;
        }
        (void)ikc_mx_padded_kblocks(k_blocks, &kb_p);
        k_tiles = kb_p / IKC_MX_TILE_K;
    } else {
        return IKC_LO_ERR_UNSUPPORTED;
    }
    if (packed_bytes < need_pbytes || scales_bytes < need_sbytes || dst_elems < need_elems) {
        return IKC_LO_ERR_BUFFER_TOO_SMALL;
    }

    /* Pass 1: validate active E4M3FN scales before mutating dst_f64 */
    if (!allow_nf) {
        for (r = 0u; r < rows; ++r) {
            for (kb = 0u; kb < k_blocks; ++kb) {
                uint8_t s_byte = 0u;
                (void)lo_fetch_mx_scale(scales_e4m3fn, r, kb, k_blocks, k_tiles,
                                        scale_layout, &s_byte);
                if (!ikc_fp8_is_finite(s_byte, IKC_LO_DTYPE_FP8_E4M3FN)) {
                    return IKC_LO_ERR_NAN_POISON;
                }
            }
        }
    }

    /* Pass 2: exact FP64 decode */
    for (r = 0u; r < rows; ++r) {
        const uint8_t *rp = packed_e2m1 + (size_t)r * row_pbytes;
        double *rd = dst_f64 + (size_t)r * (size_t)k;
        for (kb = 0u; kb < k_blocks; ++kb) {
            uint8_t s_byte = 0u;
            double bscale = 0.0;
            double combined;
            (void)lo_fetch_mx_scale(scales_e4m3fn, r, kb, k_blocks, k_tiles,
                                    scale_layout, &s_byte);
            st = ikc_fp8_decode_f64(s_byte, IKC_LO_DTYPE_FP8_E4M3FN, allow_nf, &bscale);
            if (st != IKC_LO_OK) {
                return st;
            }
            combined = bscale * gscale;
            for (i = 0u; i < IKC_NVFP4_PACKED_BYTES; ++i) {
                uint8_t byte = rp[(size_t)kb * IKC_NVFP4_PACKED_BYTES + i];
                uint32_t c0 = kb * IKC_NVFP4_GROUP_ELEMS + 2u * i;
                rd[c0] = ikc_e2m1_to_f64((uint8_t)(byte & 0x0Fu)) * combined;
                rd[c0 + 1u] = ikc_e2m1_to_f64((uint8_t)(byte >> 4)) * combined;
            }
        }
    }
    return IKC_LO_OK;
}

/* =========================================================================
 * IKCVEC2 Binary Pack Parser & Full Structural Validator
 * ========================================================================= */

ikc_lo_status_t ikc_vec_parse_header(const uint8_t *blob, size_t blob_bytes,
                                  ikc_vec_pack_hdr_t *out_hdr) {
    uint8_t tmp[IKC_LO_VEC_HDR_BYTES];
    ikc_vec_pack_hdr_t h;
    uint32_t i, calc_crc;
    size_t toc_end, toc_bytes, min_toc;

    if (!blob || !out_hdr) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    if (blob_bytes < IKC_LO_VEC_HDR_BYTES) {
        return IKC_LO_ERR_TRUNCATED;
    }
    for (i = 0u; i < IKC_LO_VEC_MAGIC_BYTES; ++i) {
        if (blob[i] != lo_vec_magic[i]) {
            return IKC_LO_ERR_BAD_MAGIC;
        }
        h.magic[i] = blob[i];
    }
    h.version = ikc_rd_u32_le(blob + 8u);
    if (h.version != IKC_LO_VEC_VERSION) {
        return IKC_LO_ERR_BAD_VERSION;
    }
    h.endian_tag = ikc_rd_u32_le(blob + 12u);
    if (h.endian_tag != IKC_LO_VEC_ENDIAN_TAG) {
        return IKC_LO_ERR_BAD_HEADER;
    }
    h.pack_id = ikc_rd_u32_le(blob + 16u);
    h.num_cases = ikc_rd_u32_le(blob + 20u);
    h.flags = ikc_rd_u32_le(blob + 24u);
    h.header_crc32c = ikc_rd_u32_le(blob + 28u);
    h.payload_bytes = ikc_rd_u64_le(blob + 32u);
    h.toc_offset = ikc_rd_u64_le(blob + 40u);
    for (i = 0u; i < 16u; ++i) {
        h.reserved[i] = blob[48u + i];
        if (h.reserved[i] != 0u) {
            return IKC_LO_ERR_BAD_HEADER;
        }
    }

    lo_copy_bytes(tmp, blob, IKC_LO_VEC_HDR_BYTES);
    lo_fill_bytes(tmp + 28u, 0u, 4u);
    calc_crc = ikc_crc32c(0u, tmp, IKC_LO_VEC_HDR_BYTES);
    if (calc_crc != h.header_crc32c) {
        return IKC_LO_ERR_CRC_MISMATCH;
    }

    if (h.payload_bytes > (uint64_t)(SIZE_MAX - IKC_LO_VEC_HDR_BYTES)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    min_toc = IKC_LO_VEC_HDR_BYTES + (size_t)h.payload_bytes;
    if ((uint64_t)h.toc_offset != (uint64_t)min_toc) {
        return IKC_LO_ERR_BAD_HEADER;
    }
    if (!lo_mul_size((size_t)h.num_cases, IKC_LO_VEC_ENTRY_BYTES, &toc_bytes) ||
        !lo_add_size(min_toc, toc_bytes, &toc_end)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (toc_end > blob_bytes) {
        return IKC_LO_ERR_TRUNCATED;
    }
    if (toc_end != blob_bytes) {
        return IKC_LO_ERR_BAD_HEADER; /* Reject trailing garbage */
    }
    *out_hdr = h;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_vec_parse_case(const uint8_t *blob, size_t blob_bytes,
                                const ikc_vec_pack_hdr_t *hdr, uint32_t idx,
                                ikc_vec_case_entry_t *out_entry) {
    size_t off, end;
    const uint8_t *p;
    ikc_vec_case_entry_t e;

    if (!blob || !hdr || !out_entry || idx >= hdr->num_cases) {
        return IKC_LO_ERR_INVALID_ARG;
    }
    if (hdr->toc_offset > (uint64_t)blob_bytes) {
        return IKC_LO_ERR_TRUNCATED;
    }
    if (!lo_mul_size((size_t)idx, IKC_LO_VEC_ENTRY_BYTES, &off) ||
        !lo_add_size((size_t)hdr->toc_offset, off, &off) ||
        !lo_add_size(off, IKC_LO_VEC_ENTRY_BYTES, &end)) {
        return IKC_LO_ERR_OVERFLOW;
    }
    if (end > blob_bytes) {
        return IKC_LO_ERR_TRUNCATED;
    }
    p = blob + off;
    e.case_id = ikc_rd_u32_le(p + 0u);
    e.op = ikc_rd_u32_le(p + 4u);
    e.expected_status = (int32_t)ikc_rd_u32_le(p + 8u);
    e.shape_flags = ikc_rd_u32_le(p + 12u);
    e.desc_offset = ikc_rd_u64_le(p + 16u);
    e.input_offset = ikc_rd_u64_le(p + 24u);
    e.input_bytes = ikc_rd_u64_le(p + 32u);
    e.golden_f64_offset = ikc_rd_u64_le(p + 40u);
    e.golden_f64_bytes = ikc_rd_u64_le(p + 48u);
    e.golden_crc32c = ikc_rd_u32_le(p + 56u);
    e.reserved = ikc_rd_u32_le(p + 60u);
    if (e.reserved != 0u) {
        return IKC_LO_ERR_BAD_HEADER;
    }
    *out_entry = e;
    return IKC_LO_OK;
}

ikc_lo_status_t ikc_vec_validate_pack(const uint8_t *blob, size_t blob_bytes,
                                   uint32_t expected_pack_id,
                                   ikc_vec_pack_hdr_t *out_hdr) {
    ikc_vec_pack_hdr_t h;
    uint32_t i;
    ikc_lo_status_t st;

    st = ikc_vec_parse_header(blob, blob_bytes, &h);
    if (st != IKC_LO_OK) {
        return st;
    }
    if (expected_pack_id != 0u && h.pack_id != expected_pack_id) {
        return IKC_LO_ERR_BAD_HEADER;
    }
    for (i = 0u; i < h.num_cases; ++i) {
        ikc_vec_case_entry_t e;
        size_t in_end, g_end;
        st = ikc_vec_parse_case(blob, blob_bytes, &h, i, &e);
        if (st != IKC_LO_OK) {
            return st;
        }
        if (h.toc_offset < IKC_LO_VEC_HDR_BYTES + 32u ||
            e.desc_offset < IKC_LO_VEC_HDR_BYTES ||
            e.desc_offset > h.toc_offset - 32u) {
            return IKC_LO_ERR_BAD_HEADER;
        }
        if (e.input_offset < IKC_LO_VEC_HDR_BYTES ||
            e.input_offset > h.toc_offset ||
            e.input_bytes > h.toc_offset - e.input_offset ||
            !lo_add_size((size_t)e.input_offset, (size_t)e.input_bytes, &in_end) ||
            in_end > (size_t)h.toc_offset) {
            return IKC_LO_ERR_TRUNCATED;
        }
        if (e.golden_f64_bytes > 0u) {
            if (e.golden_f64_offset < IKC_LO_VEC_HDR_BYTES ||
                e.golden_f64_offset > h.toc_offset ||
                e.golden_f64_bytes > h.toc_offset - e.golden_f64_offset ||
                !lo_add_size((size_t)e.golden_f64_offset, (size_t)e.golden_f64_bytes, &g_end) ||
                g_end > (size_t)h.toc_offset) {
                return IKC_LO_ERR_TRUNCATED;
            }
            if (ikc_crc32c(0u, blob + (size_t)e.golden_f64_offset, (size_t)e.golden_f64_bytes) !=
                e.golden_crc32c) {
                return IKC_LO_ERR_CRC_MISMATCH;
            }
        } else if (e.golden_f64_offset != 0u) {
            return IKC_LO_ERR_BAD_HEADER;
        } else if (e.golden_crc32c != 0u) {
            return IKC_LO_ERR_CRC_MISMATCH;
        }
    }
    if (out_hdr) {
        *out_hdr = h;
    }
    return IKC_LO_OK;
}
