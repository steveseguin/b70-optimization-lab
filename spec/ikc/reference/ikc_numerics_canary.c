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
 */

#include "ikc_numerics_canary.h"

#if !defined(_MSC_VER) && (!defined(__GNUC__) || defined(__clang__))
#pragma STDC FP_CONTRACT OFF
#endif

/* =========================================================================
 * Internal Zero-Dependency Helpers (No stdlib, no math.h, no heap)
 * ========================================================================= */

static void ikc_copy4(void *dst, const void *src) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    d[0] = s[0];
    d[1] = s[1];
    d[2] = s[2];
    d[3] = s[3];
}

static void ikc_copy8(void *dst, const void *src) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    d[0] = s[0];
    d[1] = s[1];
    d[2] = s[2];
    d[3] = s[3];
    d[4] = s[4];
    d[5] = s[5];
    d[6] = s[6];
    d[7] = s[7];
}

static char ikc_ascii_lower(char c) {
    if (c >= 'A' && c <= 'Z') {
        return (char)(c + ('a' - 'A'));
    }
    return c;
}

static bool ikc_streq_ci(const char *a, const char *b) {
    size_t i = 0u;
    if (a == NULL || b == NULL) {
        return false;
    }
    while (a[i] != '\0' && b[i] != '\0') {
        if (ikc_ascii_lower(a[i]) != ikc_ascii_lower(b[i])) {
            return false;
        }
        i++;
    }
    return a[i] == b[i];
}

/* Exact IEEE-754 binary64 power of two for exp in [-1022, 1023]. */
static double ikc_pow2_f64_normal(int32_t exp2_val) {
    uint64_t biased = (uint64_t)(exp2_val + 1023);
    return ikc_num_bits_to_f64(biased << 52);
}

static double ikc_qnan_f64(void) {
    return ikc_num_bits_to_f64(0x7FF8000000000000ULL);
}

static double ikc_inf_f64(uint32_t sign) {
    uint64_t bits = 0x7FF0000000000000ULL | ((uint64_t)(sign & 1u) << 63);
    return ikc_num_bits_to_f64(bits);
}

static double ikc_zero_f64(uint32_t sign) {
    uint64_t bits = (uint64_t)(sign & 1u) << 63;
    return ikc_num_bits_to_f64(bits);
}

/* =========================================================================
 * Status / Bit-Cast / Strings
 * ========================================================================= */

const char *ikc_num_status_str(ikc_num_status_t st) {
    switch (st) {
        case IKC_NUM_OK:                       return "IKC_NUM_OK";
        case IKC_NUM_ERR_NULL_PTR:             return "IKC_NUM_ERR_NULL_PTR";
        case IKC_NUM_ERR_INVALID_ARG:          return "IKC_NUM_ERR_INVALID_ARG";
        case IKC_NUM_ERR_AMBIGUOUS_DTYPE:      return "IKC_NUM_ERR_AMBIGUOUS_DTYPE";
        case IKC_NUM_ERR_UNKNOWN_DTYPE:        return "IKC_NUM_ERR_UNKNOWN_DTYPE";
        case IKC_NUM_ERR_DIALECT_MISMATCH:     return "IKC_NUM_ERR_DIALECT_MISMATCH";
        case IKC_NUM_ERR_SCALE_DTYPE_MISMATCH: return "IKC_NUM_ERR_SCALE_DTYPE_MISMATCH";
        case IKC_NUM_ERR_BLOCK_SIZE_MISMATCH:  return "IKC_NUM_ERR_BLOCK_SIZE_MISMATCH";
        case IKC_NUM_ERR_GLOBAL_SCALE_RULE:    return "IKC_NUM_ERR_GLOBAL_SCALE_RULE";
        case IKC_NUM_ERR_NAN_SCALE_OR_CODE:    return "IKC_NUM_ERR_NAN_SCALE_OR_CODE";
        case IKC_NUM_ERR_FTZ_DETECTED:         return "IKC_NUM_ERR_FTZ_DETECTED";
        case IKC_NUM_ERR_TF32_NAN_TO_INF:      return "IKC_NUM_ERR_TF32_NAN_TO_INF";
        case IKC_NUM_ERR_XE2_GRF256_WG512:     return "IKC_NUM_ERR_XE2_GRF256_WG512";
        case IKC_NUM_ERR_XE2_GRF128_WG1024:    return "IKC_NUM_ERR_XE2_GRF128_WG1024";
        case IKC_NUM_ERR_BUFFER_TOO_SMALL:     return "IKC_NUM_ERR_BUFFER_TOO_SMALL";
        case IKC_NUM_ERR_RANGE_CLAMP_REQUIRED: return "IKC_NUM_ERR_RANGE_CLAMP_REQUIRED";
        default:                               return "IKC_NUM_ERR_UNKNOWN";
    }
}

const char *ikc_num_dtype_str(ikc_num_dtype_t dt) {
    switch (dt) {
        case IKC_NUM_DTYPE_F32:           return "f32";
        case IKC_NUM_DTYPE_F16:           return "f16";
        case IKC_NUM_DTYPE_BF16:          return "bf16";
        case IKC_NUM_DTYPE_TF32:          return "tf32";
        case IKC_NUM_DTYPE_FP8_E4M3FN:    return "fp8_e4m3fn";
        case IKC_NUM_DTYPE_FP8_E4M3FNUZ:  return "fp8_e4m3fnuz";
        case IKC_NUM_DTYPE_FP8_E5M2:      return "fp8_e5m2";
        case IKC_NUM_DTYPE_UE8M0:         return "ue8m0";
        case IKC_NUM_DTYPE_MXFP4:         return "mxfp4";
        case IKC_NUM_DTYPE_NVFP4:         return "nvfp4";
        case IKC_NUM_DTYPE_FP8_AMBIGUOUS: return "fp8_ambiguous";
        case IKC_NUM_DTYPE_FP4_AMBIGUOUS: return "fp4_ambiguous";
        default:                          return "unknown";
    }
}

uint32_t ikc_num_f32_to_bits(float f) {
    uint32_t b = 0u;
    ikc_copy4(&b, &f);
    return b;
}

float ikc_num_bits_to_f32(uint32_t b) {
    float f = 0.0f;
    ikc_copy4(&f, &b);
    return f;
}

uint64_t ikc_num_f64_to_bits(double d) {
    uint64_t b = 0u;
    ikc_copy8(&b, &d);
    return b;
}

double ikc_num_bits_to_f64(uint64_t b) {
    double d = 0.0;
    ikc_copy8(&d, &b);
    return d;
}

/* =========================================================================
 * Tag Parsing & Fail-Closed Validation
 * ========================================================================= */

ikc_num_status_t ikc_num_parse_dtype_tag(const char *tag, ikc_num_dtype_t *out_dtype) {
    if (tag == NULL || out_dtype == NULL) {
        return IKC_NUM_ERR_NULL_PTR;
    }
    *out_dtype = IKC_NUM_DTYPE_UNKNOWN;
    if (tag[0] == '\0') {
        return IKC_NUM_ERR_UNKNOWN_DTYPE;
    }

    if (ikc_streq_ci(tag, "fp32") || ikc_streq_ci(tag, "f32")) {
        *out_dtype = IKC_NUM_DTYPE_F32;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "fp16") || ikc_streq_ci(tag, "f16")) {
        *out_dtype = IKC_NUM_DTYPE_F16;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "bf16")) {
        *out_dtype = IKC_NUM_DTYPE_BF16;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "tf32")) {
        *out_dtype = IKC_NUM_DTYPE_TF32;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "fp8_e4m3fn") || ikc_streq_ci(tag, "e4m3fn") ||
        ikc_streq_ci(tag, "ocp_e4m3fn") || ikc_streq_ci(tag, "float8_e4m3fn")) {
        *out_dtype = IKC_NUM_DTYPE_FP8_E4M3FN;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "fp8_e4m3fnuz") || ikc_streq_ci(tag, "e4m3fnuz") ||
        ikc_streq_ci(tag, "float8_e4m3fnuz")) {
        *out_dtype = IKC_NUM_DTYPE_FP8_E4M3FNUZ;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "fp8_e5m2") || ikc_streq_ci(tag, "e5m2") ||
        ikc_streq_ci(tag, "float8_e5m2")) {
        *out_dtype = IKC_NUM_DTYPE_FP8_E5M2;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "ue8m0") || ikc_streq_ci(tag, "e8m0")) {
        *out_dtype = IKC_NUM_DTYPE_UE8M0;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "mxfp4") || ikc_streq_ci(tag, "ocp_mxfp4")) {
        *out_dtype = IKC_NUM_DTYPE_MXFP4;
        return IKC_NUM_OK;
    }
    if (ikc_streq_ci(tag, "nvfp4")) {
        *out_dtype = IKC_NUM_DTYPE_NVFP4;
        return IKC_NUM_OK;
    }

    /* Fail closed on ambiguous generic aliases. */
    if (ikc_streq_ci(tag, "fp8") || ikc_streq_ci(tag, "float8") ||
        ikc_streq_ci(tag, "e4m3") || ikc_streq_ci(tag, "mxfp8") ||
        ikc_streq_ci(tag, "ocp_mxfp8")) {
        *out_dtype = IKC_NUM_DTYPE_FP8_AMBIGUOUS;
        return IKC_NUM_ERR_AMBIGUOUS_DTYPE;
    }
    if (ikc_streq_ci(tag, "fp4") || ikc_streq_ci(tag, "float4") ||
        ikc_streq_ci(tag, "e2m1")) {
        *out_dtype = IKC_NUM_DTYPE_FP4_AMBIGUOUS;
        return IKC_NUM_ERR_AMBIGUOUS_DTYPE;
    }

    return IKC_NUM_ERR_UNKNOWN_DTYPE;
}

ikc_num_status_t ikc_num_validate_pair(ikc_num_dtype_t producer, ikc_num_dtype_t consumer) {
    if (producer == IKC_NUM_DTYPE_FP8_AMBIGUOUS || consumer == IKC_NUM_DTYPE_FP8_AMBIGUOUS ||
        producer == IKC_NUM_DTYPE_FP4_AMBIGUOUS || consumer == IKC_NUM_DTYPE_FP4_AMBIGUOUS) {
        return IKC_NUM_ERR_AMBIGUOUS_DTYPE;
    }
    if (producer == IKC_NUM_DTYPE_UNKNOWN || consumer == IKC_NUM_DTYPE_UNKNOWN) {
        return IKC_NUM_ERR_UNKNOWN_DTYPE;
    }
    if (producer != consumer) {
        return IKC_NUM_ERR_DIALECT_MISMATCH;
    }
    return IKC_NUM_OK;
}

ikc_num_status_t ikc_num_validate_quant_desc(const ikc_num_quant_desc_t *desc) {
    if (desc == NULL) {
        return IKC_NUM_ERR_NULL_PTR;
    }
    if (desc->dtype == IKC_NUM_DTYPE_FP8_AMBIGUOUS ||
        desc->dtype == IKC_NUM_DTYPE_FP4_AMBIGUOUS) {
        return IKC_NUM_ERR_AMBIGUOUS_DTYPE;
    }
    switch (desc->dtype) {
        case IKC_NUM_DTYPE_MXFP4:
            if (desc->scale_dtype != IKC_NUM_DTYPE_UE8M0) {
                return IKC_NUM_ERR_SCALE_DTYPE_MISMATCH;
            }
            if (desc->block_size != IKC_NUM_MXFP4_BLOCK_ELEMS) {
                return IKC_NUM_ERR_BLOCK_SIZE_MISMATCH;
            }
            if (desc->has_global_scale != 0u) {
                return IKC_NUM_ERR_GLOBAL_SCALE_RULE;
            }
            return IKC_NUM_OK;

        case IKC_NUM_DTYPE_NVFP4:
            if (desc->scale_dtype != IKC_NUM_DTYPE_FP8_E4M3FN) {
                return IKC_NUM_ERR_SCALE_DTYPE_MISMATCH;
            }
            if (desc->block_size != IKC_NUM_NVFP4_BLOCK_ELEMS) {
                return IKC_NUM_ERR_BLOCK_SIZE_MISMATCH;
            }
            if (desc->has_global_scale == 0u) {
                return IKC_NUM_ERR_GLOBAL_SCALE_RULE;
            }
            return IKC_NUM_OK;

        case IKC_NUM_DTYPE_FP8_E4M3FN:
        case IKC_NUM_DTYPE_FP8_E4M3FNUZ:
        case IKC_NUM_DTYPE_FP8_E5M2:
            if (desc->scale_dtype != IKC_NUM_DTYPE_UNKNOWN &&
                desc->scale_dtype != IKC_NUM_DTYPE_F32 &&
                desc->scale_dtype != IKC_NUM_DTYPE_UE8M0) {
                return IKC_NUM_ERR_SCALE_DTYPE_MISMATCH;
            }
            if (desc->scale_dtype == IKC_NUM_DTYPE_UE8M0 && desc->block_size != 32u) {
                return IKC_NUM_ERR_BLOCK_SIZE_MISMATCH;
            }
            return IKC_NUM_OK;

        case IKC_NUM_DTYPE_F32:
        case IKC_NUM_DTYPE_F16:
        case IKC_NUM_DTYPE_BF16:
        case IKC_NUM_DTYPE_TF32:
            return IKC_NUM_OK;

        default:
            return IKC_NUM_ERR_UNKNOWN_DTYPE;
    }
}

ikc_num_status_t ikc_num_validate_backend_dtype(ikc_num_backend_t backend,
                                                ikc_num_dtype_t dtype) {
    if (dtype == IKC_NUM_DTYPE_FP8_AMBIGUOUS || dtype == IKC_NUM_DTYPE_FP4_AMBIGUOUS) {
        return IKC_NUM_ERR_AMBIGUOUS_DTYPE;
    }
    if (dtype == IKC_NUM_DTYPE_UNKNOWN) {
        return IKC_NUM_ERR_UNKNOWN_DTYPE;
    }
    switch (backend) {
        case IKC_NUM_BACKEND_XE2:
        case IKC_NUM_BACKEND_RDNA4:
        case IKC_NUM_BACKEND_SM120:
            if (dtype == IKC_NUM_DTYPE_FP8_E4M3FNUZ) {
                return IKC_NUM_ERR_DIALECT_MISMATCH;
            }
            return IKC_NUM_OK;

        case IKC_NUM_BACKEND_CDNA3:
            if (dtype == IKC_NUM_DTYPE_FP8_E4M3FN || dtype == IKC_NUM_DTYPE_NVFP4) {
                return IKC_NUM_ERR_DIALECT_MISMATCH;
            }
            return IKC_NUM_OK;

        case IKC_NUM_BACKEND_SM75:
            /* TITAN RTX has no native BF16 TC or native FP8 TC; reject FNUZ strictly. */
            if (dtype == IKC_NUM_DTYPE_FP8_E4M3FNUZ) {
                return IKC_NUM_ERR_DIALECT_MISMATCH;
            }
            return IKC_NUM_OK;

        case IKC_NUM_BACKEND_METAL:
            if (dtype == IKC_NUM_DTYPE_FP8_E4M3FNUZ) {
                return IKC_NUM_ERR_DIALECT_MISMATCH;
            }
            return IKC_NUM_OK;

        default:
            return IKC_NUM_ERR_INVALID_ARG;
    }
}

ikc_num_status_t ikc_num_check_xe2_launch(uint32_t grf_count,
                                          uint32_t simd_size,
                                          uint32_t wg_size) {
    if (wg_size == 0u || (grf_count != 128u && grf_count != 256u)) {
        return IKC_NUM_ERR_INVALID_ARG;
    }
    if (simd_size != 0u && simd_size != 8u && simd_size != 16u && simd_size != 32u) {
        return IKC_NUM_ERR_INVALID_ARG;
    }
    if (grf_count == 256u && wg_size > 512u && (simd_size == 16u || simd_size == 0u || simd_size == 32u)) {
        return IKC_NUM_ERR_XE2_GRF256_WG512;
    }
    if (grf_count == 128u && simd_size == 16u && wg_size > 1024u) {
        return IKC_NUM_ERR_XE2_GRF128_WG1024;
    }
    return IKC_NUM_OK;
}

/* =========================================================================
 * Bit-Exact Scalar Codecs
 * ========================================================================= */

double ikc_num_fp16_bits_to_f64(uint16_t h) {
    uint32_t sign = ((uint32_t)h >> 15) & 1u;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    double val = 0.0;

    if (exp == 0u) {
        if (mant == 0u) {
            return ikc_zero_f64(sign);
        }
        val = (double)mant * ikc_pow2_f64_normal(-24);
    } else if (exp == 31u) {
        if (mant == 0u) {
            return ikc_inf_f64(sign);
        }
        return ikc_qnan_f64();
    } else {
        val = (1.0 + (double)mant * ikc_pow2_f64_normal(-10)) *
              ikc_pow2_f64_normal((int32_t)exp - 15);
    }
    return sign ? -val : val;
}

double ikc_num_bf16_bits_to_f64(uint16_t b) {
    uint32_t f32_bits = (uint32_t)b << 16;
    return (double)ikc_num_bits_to_f32(f32_bits);
}

uint16_t ikc_num_f32_to_bf16_rne(float f, bool *out_exceeds_fp16_safe_32768) {
    uint32_t bits = ikc_num_f32_to_bits(f);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t round_bias = 0x00007FFFu + lsb;

    if (out_exceeds_fp16_safe_32768 != NULL) {
        /* |x| > 32768.0f: IEEE binary32 bits for 32768.0f is 0x47000000u. */
        *out_exceeds_fp16_safe_32768 =
            (abs_bits > 0x47000000u && abs_bits <= 0x7F800000u);
    }
    /* NaN -> canonical quiet BF16 NaN preserving sign. */
    if (abs_bits > 0x7F800000u) {
        return (uint16_t)(((bits >> 16) & 0x8000u) | 0x7FC0u);
    }
    return (uint16_t)((bits + round_bias) >> 16);
}

bool ikc_num_fp8_is_nan(uint8_t code, ikc_num_dtype_t fmt) {
    if (fmt == IKC_NUM_DTYPE_FP8_E4M3FN) {
        return (code & 0x7Fu) == 0x7Fu; /* 0x7F and 0xFF */
    }
    if (fmt == IKC_NUM_DTYPE_FP8_E4M3FNUZ) {
        return code == 0x80u; /* only 0x80 */
    }
    if (fmt == IKC_NUM_DTYPE_FP8_E5M2) {
        return ((code & 0x7Cu) == 0x7Cu) && ((code & 0x03u) != 0u);
    }
    return false;
}

bool ikc_num_fp8_is_neg_zero(uint8_t code, ikc_num_dtype_t fmt) {
    if (fmt == IKC_NUM_DTYPE_FP8_E4M3FN || fmt == IKC_NUM_DTYPE_FP8_E5M2) {
        return code == 0x80u;
    }
    /* E4M3FNUZ has NO negative zero (0x80 is NaN). */
    return false;
}

bool ikc_num_fp8_is_subnormal(uint8_t code, ikc_num_dtype_t fmt) {
    if (fmt == IKC_NUM_DTYPE_FP8_E4M3FN || fmt == IKC_NUM_DTYPE_FP8_E4M3FNUZ) {
        return ((code & 0x78u) == 0u) && ((code & 0x07u) != 0u);
    }
    if (fmt == IKC_NUM_DTYPE_FP8_E5M2) {
        return ((code & 0x7Cu) == 0u) && ((code & 0x03u) != 0u);
    }
    return false;
}

ikc_num_status_t ikc_num_fp8_to_f64(uint8_t code, ikc_num_dtype_t fmt, double *out_val) {
    uint32_t sign = ((uint32_t)code >> 7) & 1u;
    double val = 0.0;

    if (out_val == NULL) {
        return IKC_NUM_ERR_NULL_PTR;
    }
    if (fmt == IKC_NUM_DTYPE_FP8_AMBIGUOUS) {
        return IKC_NUM_ERR_AMBIGUOUS_DTYPE;
    }

    if (fmt == IKC_NUM_DTYPE_FP8_E4M3FN) {
        uint32_t exp  = ((uint32_t)code >> 3) & 0x0Fu;
        uint32_t mant = (uint32_t)code & 0x07u;
        if (exp == 15u && mant == 7u) {
            *out_val = ikc_qnan_f64();
            return IKC_NUM_OK;
        }
        if (exp == 0u) {
            if (mant == 0u) {
                *out_val = ikc_zero_f64(sign);
                return IKC_NUM_OK;
            }
            val = (double)mant * ikc_pow2_f64_normal(-9);
        } else {
            val = (1.0 + (double)mant * 0.125) * ikc_pow2_f64_normal((int32_t)exp - 7);
        }
        *out_val = sign ? -val : val;
        return IKC_NUM_OK;
    }

    if (fmt == IKC_NUM_DTYPE_FP8_E4M3FNUZ) {
        uint32_t exp  = ((uint32_t)code >> 3) & 0x0Fu;
        uint32_t mant = (uint32_t)code & 0x07u;
        if (code == 0x80u) {
            *out_val = ikc_qnan_f64();
            return IKC_NUM_OK;
        }
        if (exp == 0u) {
            if (mant == 0u) {
                *out_val = ikc_zero_f64(0u); /* +0.0 only */
                return IKC_NUM_OK;
            }
            val = (double)mant * ikc_pow2_f64_normal(-10);
        } else {
            val = (1.0 + (double)mant * 0.125) * ikc_pow2_f64_normal((int32_t)exp - 8);
        }
        *out_val = sign ? -val : val;
        return IKC_NUM_OK;
    }

    if (fmt == IKC_NUM_DTYPE_FP8_E5M2) {
        uint32_t exp  = ((uint32_t)code >> 2) & 0x1Fu;
        uint32_t mant = (uint32_t)code & 0x03u;
        if (exp == 31u) {
            *out_val = (mant == 0u) ? ikc_inf_f64(sign) : ikc_qnan_f64();
            return IKC_NUM_OK;
        }
        if (exp == 0u) {
            if (mant == 0u) {
                *out_val = ikc_zero_f64(sign);
                return IKC_NUM_OK;
            }
            val = (double)mant * ikc_pow2_f64_normal(-16);
        } else {
            val = (1.0 + (double)mant * 0.25) * ikc_pow2_f64_normal((int32_t)exp - 15);
        }
        *out_val = sign ? -val : val;
        return IKC_NUM_OK;
    }

    return IKC_NUM_ERR_UNKNOWN_DTYPE;
}

ikc_num_status_t ikc_num_e2m1_to_f64(uint8_t nibble, double *out_val) {
    static const double k_e2m1_mag[8] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    };
    uint32_t sign = 0u;
    double mag = 0.0;

    if (out_val == NULL) {
        return IKC_NUM_ERR_NULL_PTR;
    }
    if ((nibble & 0xF0u) != 0u) {
        return IKC_NUM_ERR_INVALID_ARG;
    }
    sign = ((uint32_t)nibble >> 3) & 1u;
    mag = k_e2m1_mag[nibble & 0x07u];
    if (mag == 0.0) {
        *out_val = ikc_zero_f64(sign);
    } else {
        *out_val = sign ? -mag : mag;
    }
    return IKC_NUM_OK;
}

ikc_num_status_t ikc_num_ue8m0_to_f64(uint8_t exp_byte, double *out_val) {
    if (out_val == NULL) {
        return IKC_NUM_ERR_NULL_PTR;
    }
    if (exp_byte == 0xFFu) {
        *out_val = ikc_qnan_f64();
        return IKC_NUM_OK;
    }
    *out_val = ikc_pow2_f64_normal((int32_t)exp_byte - 127);
    return IKC_NUM_OK;
}

uint16_t ikc_num_swar_e2m1_to_fp16_scaled(uint8_t nibble) {
    /* Pure unsigned ISO C99 equivalent of:
     *   short t = (short)(c4 << 12);
     *   return (ushort)(t >> 3) & 0x8E00u;
     * Places S at bit 15, E[1:0] at bits [11:10], M[0] at bit 9 => exact value * 2^-14. */
    uint32_t c4 = (uint32_t)(nibble & 0x0Fu);
    return (uint16_t)(((c4 & 0x08u) << 12) | ((c4 & 0x07u) << 9));
}

uint16_t ikc_num_swar_e4m3fn_to_fp16_scaled(uint8_t c8, bool strict_nan) {
    /* Pure unsigned ISO C99 equivalent of:
     *   short t = (short)(c8 << 8);
     *   return (ushort)(t >> 1) & 0xBF80u;
     * Places S at bit 15, E[3:0] at bits [13:10], M[2:0] at bits [9:7] => exact value * 2^-8. */
    uint32_t u = (uint32_t)c8;
    if (strict_nan && ((u & 0x7Fu) == 0x7Fu)) {
        return 0x7E00u;
    }
    return (uint16_t)(((u & 0x80u) << 8) | ((u & 0x7Fu) << 7));
}

ikc_num_status_t ikc_num_decode_mxfp4_block_f64(const uint8_t block[IKC_NUM_MXFP4_BLOCK_BYTES],
                                                double out_f64[IKC_NUM_MXFP4_BLOCK_ELEMS]) {
    uint8_t e8m0 = 0u;
    double scale = 0.0;
    size_t i = 0u;

    if (block == NULL || out_f64 == NULL) {
        return IKC_NUM_ERR_NULL_PTR;
    }
    e8m0 = block[0];
    if (e8m0 == 0xFFu) {
        return IKC_NUM_ERR_NAN_SCALE_OR_CODE;
    }
    (void)ikc_num_ue8m0_to_f64(e8m0, &scale);

    for (i = 0u; i < 16u; i++) {
        uint8_t packed = block[1u + i];
        double v_lo = 0.0;
        double v_hi = 0.0;
        (void)ikc_num_e2m1_to_f64((uint8_t)(packed & 0x0Fu), &v_lo);
        (void)ikc_num_e2m1_to_f64((uint8_t)((packed >> 4) & 0x0Fu), &v_hi);
        out_f64[2u * i]      = v_lo * scale;
        out_f64[2u * i + 1u] = v_hi * scale;
    }
    return IKC_NUM_OK;
}

ikc_num_status_t ikc_num_decode_nvfp4_block_f64(const uint8_t block[IKC_NUM_NVFP4_BLOCK_BYTES],
                                                float global_scale_f32,
                                                double out_f64[IKC_NUM_NVFP4_BLOCK_ELEMS]) {
    uint8_t e4m3_scale = 0u;
    uint32_t g_bits = 0u;
    double block_scale = 0.0;
    double combined = 0.0;
    size_t i = 0u;

    if (block == NULL || out_f64 == NULL) {
        return IKC_NUM_ERR_NULL_PTR;
    }
    g_bits = ikc_num_f32_to_bits(global_scale_f32);
    if ((g_bits & IKC_NUM_F32_EXP_MASK) == IKC_NUM_F32_EXP_MASK) {
        return IKC_NUM_ERR_NAN_SCALE_OR_CODE;
    }
    e4m3_scale = block[0];
    if (ikc_num_fp8_is_nan(e4m3_scale, IKC_NUM_DTYPE_FP8_E4M3FN)) {
        return IKC_NUM_ERR_NAN_SCALE_OR_CODE;
    }
    (void)ikc_num_fp8_to_f64(e4m3_scale, IKC_NUM_DTYPE_FP8_E4M3FN, &block_scale);
    combined = block_scale * (double)global_scale_f32;

    for (i = 0u; i < 8u; i++) {
        uint8_t packed = block[1u + i];
        double v_lo = 0.0;
        double v_hi = 0.0;
        (void)ikc_num_e2m1_to_f64((uint8_t)(packed & 0x0Fu), &v_lo);
        (void)ikc_num_e2m1_to_f64((uint8_t)((packed >> 4) & 0x0Fu), &v_hi);
        out_f64[2u * i]      = v_lo * combined;
        out_f64[2u * i + 1u] = v_hi * combined;
    }
    return IKC_NUM_OK;
}

/* =========================================================================
 * TF32-RZ, FTZ Canaries & Dual-Chain Probe
 * ========================================================================= */

uint32_t ikc_num_f32_bits_to_tf32_rz(uint32_t f32_bits) {
    return f32_bits & IKC_NUM_TF32_RZ_MASK;
}

ikc_num_tf32_class_t ikc_num_tf32_rz_classify(uint32_t f32_bits, uint32_t *out_tf32_bits) {
    uint32_t exp = f32_bits & IKC_NUM_F32_EXP_MASK;
    uint32_t mant = f32_bits & IKC_NUM_F32_MANT_MASK;
    uint32_t trunc = ikc_num_f32_bits_to_tf32_rz(f32_bits);

    if (out_tf32_bits != NULL) {
        *out_tf32_bits = trunc;
    }
    if (exp == 0u) {
        return (mant == 0u) ? IKC_TF32_ZERO : IKC_TF32_SUBNORMAL_FTZ;
    }
    if (exp == IKC_NUM_F32_EXP_MASK) {
        if (mant == 0u) {
            return IKC_TF32_INF;
        }
        /* If all payload bits sat in low 13 bits, RZ cleared mantissa to 0 => +/-Inf! */
        if ((trunc & IKC_NUM_F32_MANT_MASK) == 0u) {
            return IKC_TF32_NAN_MUTATED_INF;
        }
        return IKC_TF32_NAN_PRESERVED;
    }
    return IKC_TF32_NORMAL;
}

ikc_num_status_t ikc_num_check_ftz_canary_f32(uint32_t observed_min_subnorm_bits) {
    /* Expected exact identity of IEEE-754 binary32 0x00000001u (2^-149). */
    if ((observed_min_subnorm_bits & 0x7FFFFFFFu) == 0u) {
        return IKC_NUM_ERR_FTZ_DETECTED;
    }
    if (observed_min_subnorm_bits != IKC_NUM_F32_MIN_SUBNORM) {
        return IKC_NUM_ERR_INVALID_ARG;
    }
    return IKC_NUM_OK;
}

ikc_num_status_t ikc_num_check_ftz_canary_fp16_subnorm(uint16_t observed_fp16_bits) {
    /* Expected exact identity of SWAR E2M1 +0.5 * 2^-14 (0x0200u). */
    if ((observed_fp16_bits & 0x7FFFu) == 0u) {
        return IKC_NUM_ERR_FTZ_DETECTED;
    }
    if (observed_fp16_bits != IKC_NUM_F16_SUBNORM_HALF) {
        return IKC_NUM_ERR_INVALID_ARG;
    }
    return IKC_NUM_OK;
}

ikc_num_status_t ikc_num_probe_host_ftz_f32(void) {
    volatile float sub = ikc_num_bits_to_f32(IKC_NUM_F32_MIN_SUBNORM);
    volatile float one = 1.0f;
    volatile float out = sub * one;
    return ikc_num_check_ftz_canary_f32(ikc_num_f32_to_bits(out));
}

ikc_num_status_t ikc_num_dual_chain_probe(const float x[4],
                                          ikc_num_dual_chain_report_t *out_report) {
    volatile float seq = 0.0f;
    volatile float even_chain = 0.0f;
    volatile float odd_chain = 0.0f;
    volatile float dual = 0.0f;
    uint32_t seq_bits = 0u;
    uint32_t dual_bits = 0u;
    size_t i = 0u;

    if (x == NULL || out_report == NULL) {
        return IKC_NUM_ERR_NULL_PTR;
    }
    for (i = 0u; i < 4u; i++) {
        if ((ikc_num_f32_to_bits(x[i]) & IKC_NUM_F32_EXP_MASK) == IKC_NUM_F32_EXP_MASK) {
            return IKC_NUM_ERR_INVALID_ARG;
        }
    }

    seq = ((x[0] + x[1]) + x[2]) + x[3];
    even_chain = x[0] + x[2];
    odd_chain  = x[1] + x[3];
    dual       = even_chain + odd_chain;

    seq_bits  = ikc_num_f32_to_bits(seq);
    dual_bits = ikc_num_f32_to_bits(dual);

    out_report->sequential_bits = seq_bits;
    out_report->dual_chain_bits = dual_bits;
    out_report->golden_f64 = (((double)x[0] + (double)x[1]) + (double)x[2]) + (double)x[3];
    out_report->orders_differ = (seq_bits != dual_bits) ? 1u : 0u;
    out_report->reserved[0] = 0u;
    out_report->reserved[1] = 0u;
    out_report->reserved[2] = 0u;
    return IKC_NUM_OK;
}
