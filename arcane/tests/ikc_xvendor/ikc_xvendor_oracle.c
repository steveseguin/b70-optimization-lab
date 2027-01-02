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
 * Pure ISO C99 implementation of ikc_xvendor_oracle.h (zero malloc, -lm only).
 */

#include "ikc_xvendor_oracle.h"

#include <math.h>
#include <string.h>

/* =========================================================================
 * Internal Helpers: Endianness, Bit-Casts, Safe Arithmetic, Finite Checks
 * ========================================================================= */

static const uint8_t IKC_XV_MAGIC[IKC_XV_MAGIC_BYTES] = {
    'I', 'K', 'C', 'X', 'V', '0', '1', '\0'
};

static uint32_t u32_from_f32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static float f32_from_u32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint64_t u64_from_f64(double d) {
    uint64_t u = 0u;
    memcpy(&u, &d, sizeof(u));
    return u;
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0])       |
           ((uint32_t)p[1] << 8)  |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return ((uint64_t)p[0])       |
           ((uint64_t)p[1] << 8)  |
           ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) |
           ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) |
           ((uint64_t)p[7] << 56);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void write_u64_le(uint8_t *p, uint64_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    p[4] = (uint8_t)((v >> 32) & 0xFFu);
    p[5] = (uint8_t)((v >> 40) & 0xFFu);
    p[6] = (uint8_t)((v >> 48) & 0xFFu);
    p[7] = (uint8_t)((v >> 56) & 0xFFu);
}

static uint32_t read_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |
           ((uint32_t)p[3]);
}

static void write_u32_be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static void write_u64_be(uint8_t *p, uint64_t v) {
    write_u32_be(p, (uint32_t)(v >> 32));
    write_u32_be(p + 4, (uint32_t)(v & 0xFFFFFFFFu));
}

static int f32_bits_finite(uint32_t u) {
    return (u & 0x7F800000u) != 0x7F800000u;
}

static int f64_bits_finite(uint64_t u) {
    return (u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static int mul_size_checked(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > ((size_t)-1) / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int add_u32_checked(uint32_t a, uint32_t b, uint32_t *out) {
    if (b > UINT32_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int mul_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int check_f32_array_finite(const float *arr, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (!f32_bits_finite(u32_from_f32(arr[i]))) {
            return 0;
        }
    }
    return 1;
}

static int check_f64_array_finite(const double *arr, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (!f64_bits_finite(u64_from_f64(arr[i]))) {
            return 0;
        }
    }
    return 1;
}

static int check_q4k_bytes_finite(const uint8_t *blocks, size_t bytes) {
    size_t n_blocks;
    size_t b;
    if (bytes % IKC_XV_Q4K_BLOCK_BYTES != 0u) {
        return 0;
    }
    n_blocks = bytes / IKC_XV_Q4K_BLOCK_BYTES;
    for (b = 0u; b < n_blocks; ++b) {
        const uint8_t *blk = blocks + b * IKC_XV_Q4K_BLOCK_BYTES;
        uint16_t d_h    = read_u16_le(blk);
        uint16_t dmin_h = read_u16_le(blk + 2u);
        if (!ikc_xv_fp16_is_finite(d_h) || !ikc_xv_fp16_is_finite(dmin_h)) {
            return 0;
        }
    }
    return 1;
}

static int ct_mem_equal(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t diff = 0u;
    size_t i;
    for (i = 0u; i < n; ++i) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

/* =========================================================================
 * Status Strings
 * ========================================================================= */

const char *ikc_xv_status_str(ikc_xv_status_t st) {
    switch (st) {
        case IKC_XV_OK:               return "IKC_XV_OK";
        case IKC_XV_ERR_NULL_PTR:     return "IKC_XV_ERR_NULL_PTR";
        case IKC_XV_ERR_INVALID_ARG:  return "IKC_XV_ERR_INVALID_ARG";
        case IKC_XV_ERR_BAD_SHAPE:    return "IKC_XV_ERR_BAD_SHAPE";
        case IKC_XV_ERR_OVERFLOW:     return "IKC_XV_ERR_OVERFLOW";
        case IKC_XV_ERR_NONFINITE:    return "IKC_XV_ERR_NONFINITE";
        case IKC_XV_ERR_TRUNCATED:    return "IKC_XV_ERR_TRUNCATED";
        case IKC_XV_ERR_BOUNDS:       return "IKC_XV_ERR_BOUNDS";
        case IKC_XV_ERR_BAD_MAGIC:    return "IKC_XV_ERR_BAD_MAGIC";
        case IKC_XV_ERR_BAD_VERSION:  return "IKC_XV_ERR_BAD_VERSION";
        case IKC_XV_ERR_BAD_SHA256:   return "IKC_XV_ERR_BAD_SHA256";
        case IKC_XV_ERR_TOLERANCE:    return "IKC_XV_ERR_TOLERANCE";
        case IKC_XV_ERR_BUFFER_SMALL: return "IKC_XV_ERR_BUFFER_SMALL";
        case IKC_XV_ERR_ALIASING:     return "IKC_XV_ERR_ALIASING";
        default:                      return "IKC_XV_ERR_UNKNOWN";
    }
}

/* =========================================================================
 * Tolerance Envelopes (`[MODEL_ASSUMPTION]` & Higham Gamma Bounds)
 * ========================================================================= */

ikc_xv_status_t ikc_xv_get_tolerance_env(ikc_xv_profile_id_t id,
                                         ikc_xv_tolerance_env_t *out_env) {
    ikc_xv_tolerance_env_t env;
    const double u_fp32 = ldexp(1.0, -24); /* 5.9604644775390625e-8 */
    const double u_fp16 = ldexp(1.0, -11); /* 4.8828125e-4 */

    if (out_env == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }

    memset(&env, 0, sizeof(env));
    env.profile_id = id;
    env.require_fp32_accum = 1u;
    env.forbid_half_softmax_rmsnorm = 1u;
    env.is_model_assumption = 1u;

    switch (id) {
        case IKC_XV_PROFILE_STRICT_FP32_SAME_VENDOR:
            env.name        = "strict_fp32_same_vendor";
            env.u_acc       = u_fp32;
            env.u_operand   = u_fp32;
            env.gamma_mult  = 8.0;
            env.abs_tol     = 2.0e-6;
            env.rel_tol     = 1.0e-5;
            env.max_rel_rms = 5.0e-6;
            env.min_sqnr_db = 85.0;
            env.bf16_needs_fp16_range_clamp = 0u;
            env.supports_fp8 = 0u;
            env.rationale   =
                "[MODEL_ASSUMPTION] Same-vendor strict IEEE-754 FP32 (no fast-math, "
                "no FTZ, no half softmax/RMSNorm, no TF32 truncation). Multiplier 8x "
                "over Higham gamma_k(2^-24).";
            break;

        case IKC_XV_PROFILE_XE2_DPAS:
            env.name        = "xe2_dpas";
            env.u_acc       = u_fp32;
            env.u_operand   = u_fp16;
            env.gamma_mult  = 24.0;
            env.abs_tol     = 2.5e-3;
            env.rel_tol     = 5.0e-3;
            env.max_rel_rms = 2.0e-3;
            env.min_sqnr_db = 46.0;
            env.bf16_needs_fp16_range_clamp = 0u;
            env.supports_fp8 = 0u;
            env.rationale   =
                "[MODEL_ASSUMPTION] Intel Xe2 (bmg_g21/bmg_g31) DPAS with FP32 "
                "accumulate; covers arXiv:2612.37941 dual-chain/FTZ differences and "
                "non-strict FP16 split-K (1.625e-3 observed). Softmax m/l & RMSNorm "
                "must stay FP32; no native FP8 XMX on BMG.";
            break;

        case IKC_XV_PROFILE_RDNA4_WMMA:
            env.name        = "rdna4_wmma";
            env.u_acc       = u_fp32;
            env.u_operand   = u_fp16;
            env.gamma_mult  = 32.0;
            env.abs_tol     = 3.0e-3;
            env.rel_tol     = 6.0e-3;
            env.max_rel_rms = 2.5e-3;
            env.min_sqnr_db = 44.0;
            env.bf16_needs_fp16_range_clamp = 0u;
            env.supports_fp8 = 1u;
            env.rationale   =
                "[MODEL_ASSUMPTION] AMD RDNA4 (gfx1200) Wave32 WMMA with FP32 "
                "accumulate and sudot4 W4A8; NOT bit-exact vs Xe2 DPAS due to "
                "reduction-tree order & denorm modes. E4M3FN FP8 supported (never mix "
                "with CDNA3 E4M3FNUZ).";
            break;

        case IKC_XV_PROFILE_CUDA_MMA_SM75:
            env.name        = "cuda_mma_sm75";
            env.u_acc       = u_fp32;
            env.u_operand   = u_fp16;
            env.gamma_mult  = 32.0;
            env.abs_tol     = 3.0e-3;
            env.rel_tol     = 6.0e-3;
            env.max_rel_rms = 2.5e-3;
            env.min_sqnr_db = 44.0;
            env.bf16_needs_fp16_range_clamp = 1u;
            env.supports_fp8 = 0u;
            env.rationale   =
                "[MODEL_ASSUMPTION] NVIDIA Turing sm_75 (TITAN RTX) FP16 MMA Tensor "
                "Core with FP32 accumulate; NOT bit-exact vs DPAS/WMMA. No native "
                "BF16/FP8 TC: clamp |x|>32768 to FP32 on BF16->FP16 paths.";
            break;

        default:
            return IKC_XV_ERR_INVALID_ARG;
    }

    *out_env = env;
    return IKC_XV_OK;
}

ikc_xv_status_t ikc_xv_higham_gamma(uint32_t n, double u, double *out_gamma) {
    double nu;
    double denom;
    double g;

    if (out_gamma == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    if (!f64_bits_finite(u64_from_f64(u)) || u < 0.0) {
        return IKC_XV_ERR_INVALID_ARG;
    }
    nu = (double)n * u;
    if (!f64_bits_finite(u64_from_f64(nu)) || nu >= 1.0) {
        return IKC_XV_ERR_OVERFLOW;
    }
    denom = 1.0 - nu;
    if (denom <= 0.0 || !f64_bits_finite(u64_from_f64(denom))) {
        return IKC_XV_ERR_OVERFLOW;
    }
    g = nu / denom;
    if (!f64_bits_finite(u64_from_f64(g))) {
        return IKC_XV_ERR_OVERFLOW;
    }
    *out_gamma = g;
    return IKC_XV_OK;
}

static ikc_xv_status_t compare_impl(const double *ref_f64,
                                    const double *cand_f64,
                                    const float *cand_f32,
                                    size_t n,
                                    uint32_t reduction_k,
                                    ikc_xv_profile_id_t profile_id,
                                    ikc_xv_metrics_t *out_metrics) {
    ikc_xv_tolerance_env_t env;
    ikc_xv_metrics_t m;
    double gamma_k = 0.0;
    double eff_rel;
    double sum_err2 = 0.0;
    double sum_ref2 = 0.0;
    size_t i;
    ikc_xv_status_t st;

    if (ref_f64 == NULL || (cand_f64 == NULL && cand_f32 == NULL)) {
        return IKC_XV_ERR_NULL_PTR;
    }
    if (n == 0u || reduction_k == 0u) {
        return IKC_XV_ERR_INVALID_ARG;
    }

    st = ikc_xv_get_tolerance_env(profile_id, &env);
    if (st != IKC_XV_OK) {
        return st;
    }
    st = ikc_xv_higham_gamma(reduction_k, env.u_acc, &gamma_k);
    if (st != IKC_XV_OK) {
        return st;
    }

    /* Fail closed on any NaN / +Inf / -Inf before computing stats or mutating out_metrics. */
    if (!check_f64_array_finite(ref_f64, n)) {
        return IKC_XV_ERR_NONFINITE;
    }
    if (cand_f64 != NULL) {
        if (!check_f64_array_finite(cand_f64, n)) {
            return IKC_XV_ERR_NONFINITE;
        }
    } else {
        if (!check_f32_array_finite(cand_f32, n)) {
            return IKC_XV_ERR_NONFINITE;
        }
    }

    /* Pass 1: compute reference RMS so Higham accumulation term handles dot-product cancellation. */
    for (i = 0u; i < n; ++i) {
        double r = ref_f64[i];
        sum_ref2 += r * r;
    }
    if (!f64_bits_finite(u64_from_f64(sum_ref2))) {
        return IKC_XV_ERR_OVERFLOW;
    }

    eff_rel = env.gamma_mult * gamma_k;

    memset(&m, 0, sizeof(m));
    m.higham_gamma = gamma_k;
    m.first_bad_idx = (size_t)-1;
    m.rms_ref = sqrt(sum_ref2 / (double)n);

    for (i = 0u; i < n; ++i) {
        double r = ref_f64[i];
        double c = (cand_f64 != NULL) ? cand_f64[i] : (double)cand_f32[i];
        double diff = c - r;
        double abs_err = fabs(diff);
        double abs_ref = fabs(r);
        double rel_err = (abs_ref > 1e-12) ? (abs_err / abs_ref) : abs_err;
        double acc_scale = (abs_ref > m.rms_ref) ? abs_ref : m.rms_ref;
        double bound = env.abs_tol + env.rel_tol * abs_ref + eff_rel * acc_scale;
        double ratio = (bound > 0.0) ? (abs_err / bound) : ((abs_err > 0.0) ? 1e30 : 0.0);

        if (!f64_bits_finite(u64_from_f64(diff)) || !f64_bits_finite(u64_from_f64(abs_err))) {
            return IKC_XV_ERR_NONFINITE;
        }

        if (abs_err > m.max_abs) {
            m.max_abs = abs_err;
        }
        if (rel_err > m.max_rel) {
            m.max_rel = rel_err;
        }
        if (ratio > m.max_bound_ratio) {
            m.max_bound_ratio = ratio;
        }
        if (abs_err > bound) {
            if (m.first_bad_idx == (size_t)-1) {
                m.first_bad_idx = i;
            }
            m.bad_count++;
        }

        sum_err2 += diff * diff;
    }

    if (!f64_bits_finite(u64_from_f64(sum_err2))) {
        return IKC_XV_ERR_OVERFLOW;
    }

    m.rms_err = sqrt(sum_err2 / (double)n);
    m.rel_rms = (m.rms_ref > 1e-12) ? (m.rms_err / m.rms_ref) : m.rms_err;

    if (sum_err2 == 0.0) {
        m.sqnr_db = 200.0;
    } else if (sum_ref2 > 0.0) {
        m.sqnr_db = 10.0 * log10(sum_ref2 / sum_err2);
    } else {
        m.sqnr_db = -200.0;
    }

    m.passed = 1u;
    if (m.bad_count > 0u) {
        m.passed = 0u;
    }
    if (m.rel_rms > env.max_rel_rms) {
        m.passed = 0u;
    }
    if (m.rms_ref > 1e-12 && m.sqnr_db < env.min_sqnr_db) {
        m.passed = 0u;
    }

    if (out_metrics != NULL) {
        *out_metrics = m;
    }

    return m.passed ? IKC_XV_OK : IKC_XV_ERR_TOLERANCE;
}

ikc_xv_status_t ikc_xv_compare_f64_vs_f32(const double *ref_f64,
                                          const float *cand_f32,
                                          size_t n,
                                          uint32_t reduction_k,
                                          ikc_xv_profile_id_t profile_id,
                                          ikc_xv_metrics_t *out_metrics) {
    return compare_impl(ref_f64, NULL, cand_f32, n, reduction_k, profile_id, out_metrics);
}

ikc_xv_status_t ikc_xv_compare_f64_vs_f64(const double *ref_f64,
                                          const double *cand_f64,
                                          size_t n,
                                          uint32_t reduction_k,
                                          ikc_xv_profile_id_t profile_id,
                                          ikc_xv_metrics_t *out_metrics) {
    return compare_impl(ref_f64, cand_f64, NULL, n, reduction_k, profile_id, out_metrics);
}

/* =========================================================================
 * IEEE-754 Binary16 RNE Codec
 * ========================================================================= */

int ikc_xv_fp16_is_finite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

float ikc_xv_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15) & 1u) << 31;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t bits;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            bits = sign | 0x7F800000u;
        } else {
            bits = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    return f32_from_u32(bits);
}

double ikc_xv_fp16_to_f64(uint16_t h) {
    return (double)ikc_xv_fp16_to_f32(h);
}

uint16_t ikc_xv_f32_to_fp16_rne(float f) {
    uint32_t bits   = u32_from_f32(f);
    uint16_t sign   = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t  f_exp  = (int32_t)((bits >> 23) & 0xFFu);
    uint32_t f_mant = bits & 0x007FFFFFu;
    int32_t  exp;

    if (f_exp == 255) {
        if (f_mant == 0u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        return (uint16_t)(sign | 0x7E00u | (uint16_t)(f_mant >> 13));
    }

    if (f_exp == 0) {
        /* Binary32 zero or subnormal (<= 2^-126) underflows cleanly to signed zero in binary16. */
        return sign;
    }

    exp = f_exp - 127;
    if (exp > 15) {
        return (uint16_t)(sign | 0x7C00u);
    }

    if (exp >= -14) {
        uint32_t h_exp  = (uint32_t)(exp + 15);
        uint32_t h_mant = f_mant >> 13;
        uint32_t rem    = f_mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
            h_mant++;
            if (h_mant == 0x0400u) {
                h_mant = 0u;
                h_exp++;
                if (h_exp >= 31u) {
                    return (uint16_t)(sign | 0x7C00u);
                }
            }
        }
        return (uint16_t)(sign | (uint16_t)(h_exp << 10) | (uint16_t)h_mant);
    }

    if (exp < -25) {
        return sign;
    }

    /* Binary16 subnormal range: exp in [-25, -15], shift in [14, 24]. */
    {
        uint32_t full_mant = f_mant | 0x00800000u;
        uint32_t shift     = (uint32_t)((-14 - exp) + 13);
        uint32_t h_mant    = full_mant >> shift;
        uint32_t mask      = (1u << shift) - 1u;
        uint32_t rem       = full_mant & mask;
        uint32_t half      = 1u << (shift - 1u);

        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
            h_mant++;
        }
        /* Note: if exp == -15 and h_mant rounds up to 0x0400, that encodes min normal 2^-14. */
        return (uint16_t)(sign | (uint16_t)h_mant);
    }
}

/* =========================================================================
 * Q4_K 6-bit Packed Scale/Min Decode & Super-Block Dequant
 * ========================================================================= */

ikc_xv_status_t ikc_xv_q4k_unpack_scale_min(const uint8_t scales12[12],
                                            uint8_t sc_out[8],
                                            uint8_t mn_out[8]) {
    uint8_t sc[8];
    uint8_t mn[8];
    int j;

    if (scales12 == NULL || sc_out == NULL || mn_out == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }

    for (j = 0; j < 4; ++j) {
        sc[j] = (uint8_t)(scales12[j] & 63u);
        mn[j] = (uint8_t)(scales12[j + 4] & 63u);
    }
    for (j = 4; j < 8; ++j) {
        sc[j] = (uint8_t)((scales12[j + 4] & 0x0Fu) | ((scales12[j - 4] >> 6) << 4));
        mn[j] = (uint8_t)((scales12[j + 4] >> 4)    | ((scales12[j]     >> 6) << 4));
    }

    memcpy(sc_out, sc, 8u);
    memcpy(mn_out, mn, 8u);
    return IKC_XV_OK;
}

ikc_xv_status_t ikc_xv_q4k_dequant_block_f64(const uint8_t block[IKC_XV_Q4K_BLOCK_BYTES],
                                             double dst256[IKC_XV_QK_K]) {
    uint16_t d_h, dmin_h;
    double d, dmin;
    uint8_t sc[8], mn[8];
    double tmp[IKC_XV_QK_K];
    const uint8_t *qs;
    int chunk, l;

    if (block == NULL || dst256 == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }

    d_h    = read_u16_le(block);
    dmin_h = read_u16_le(block + 2u);
    if (!ikc_xv_fp16_is_finite(d_h) || !ikc_xv_fp16_is_finite(dmin_h)) {
        return IKC_XV_ERR_NONFINITE;
    }

    d    = ikc_xv_fp16_to_f64(d_h);
    dmin = ikc_xv_fp16_to_f64(dmin_h);
    (void)ikc_xv_q4k_unpack_scale_min(block + 4u, sc, mn);
    qs = block + 16u;

    for (chunk = 0; chunk < 4; ++chunk) {
        const uint8_t *q = qs + chunk * 32;
        int is = chunk * 2;
        double d1 = d * (double)sc[is];
        double m1 = dmin * (double)mn[is];
        double d2 = d * (double)sc[is + 1];
        double m2 = dmin * (double)mn[is + 1];
        int base = chunk * 64;

        for (l = 0; l < 32; ++l) {
            double v1 = d1 * (double)(q[l] & 0x0Fu) - m1;
            double v2 = d2 * (double)(q[l] >> 4)    - m2;
            if (!f64_bits_finite(u64_from_f64(v1)) || !f64_bits_finite(u64_from_f64(v2))) {
                return IKC_XV_ERR_NONFINITE;
            }
            tmp[base + l]      = v1;
            tmp[base + 32 + l] = v2;
        }
    }

    memcpy(dst256, tmp, sizeof(tmp));
    return IKC_XV_OK;
}

ikc_xv_status_t ikc_xv_q4k_dequant_block_f32(const uint8_t block[IKC_XV_Q4K_BLOCK_BYTES],
                                             float dst256[IKC_XV_QK_K]) {
    uint16_t d_h, dmin_h;
    float d, dmin;
    uint8_t sc[8], mn[8];
    float tmp[IKC_XV_QK_K];
    const uint8_t *qs;
    int chunk, l;

    if (block == NULL || dst256 == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }

    d_h    = read_u16_le(block);
    dmin_h = read_u16_le(block + 2u);
    if (!ikc_xv_fp16_is_finite(d_h) || !ikc_xv_fp16_is_finite(dmin_h)) {
        return IKC_XV_ERR_NONFINITE;
    }

    d    = ikc_xv_fp16_to_f32(d_h);
    dmin = ikc_xv_fp16_to_f32(dmin_h);
    (void)ikc_xv_q4k_unpack_scale_min(block + 4u, sc, mn);
    qs = block + 16u;

    for (chunk = 0; chunk < 4; ++chunk) {
        const uint8_t *q = qs + chunk * 32;
        int is = chunk * 2;
        float d1 = d * (float)sc[is];
        float m1 = dmin * (float)mn[is];
        float d2 = d * (float)sc[is + 1];
        float m2 = dmin * (float)mn[is + 1];
        int base = chunk * 64;

        for (l = 0; l < 32; ++l) {
            float v1 = d1 * (float)(q[l] & 0x0Fu) - m1;
            float v2 = d2 * (float)(q[l] >> 4)    - m2;
            if (!f32_bits_finite(u32_from_f32(v1)) || !f32_bits_finite(u32_from_f32(v2))) {
                return IKC_XV_ERR_NONFINITE;
            }
            tmp[base + l]      = v1;
            tmp[base + 32 + l] = v2;
        }
    }

    memcpy(dst256, tmp, sizeof(tmp));
    return IKC_XV_OK;
}

/* =========================================================================
 * SiLU Asymptotic Guard (overflow-free across full finite range)
 * ========================================================================= */

ikc_xv_status_t ikc_xv_silu_f64(double x, double *out) {
    double res;

    if (out == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    if (!f64_bits_finite(u64_from_f64(x))) {
        return IKC_XV_ERR_NONFINITE;
    }

    if (x >= 40.0) {
        res = x;
    } else if (x <= -745.0) {
        res = 0.0;
    } else if (x >= 0.0) {
        res = x / (1.0 + exp(-x));
    } else {
        double ex = exp(x);
        res = x * (ex / (1.0 + ex));
    }

    if (!f64_bits_finite(u64_from_f64(res))) {
        return IKC_XV_ERR_NONFINITE;
    }
    *out = res;
    return IKC_XV_OK;
}

ikc_xv_status_t ikc_xv_silu_f32(float x, float *out) {
    float res;

    if (out == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    if (!f32_bits_finite(u32_from_f32(x))) {
        return IKC_XV_ERR_NONFINITE;
    }

    if (x >= 20.0f) {
        res = x;
    } else if (x <= -104.0f) {
        res = 0.0f;
    } else if (x >= 0.0f) {
        res = x / (1.0f + expf(-x));
    } else {
        float ex = expf(x);
        res = x * (ex / (1.0f + ex));
    }

    if (!f32_bits_finite(u32_from_f32(res))) {
        return IKC_XV_ERR_NONFINITE;
    }
    *out = res;
    return IKC_XV_OK;
}

/* =========================================================================
 * Operator 1: Flash-GQA (`HD in {128, 256, 512}`, LINEAR & LINEAR_SWA)
 * ========================================================================= */

ikc_xv_status_t ikc_xv_flash_gqa_validate(const ikc_xv_flash_gqa_params_t *p,
                                          size_t *out_q_elems,
                                          size_t *out_kv_elems) {
    uint32_t kv_len = 0u;
    size_t q_elems = 0u;
    size_t kv_elems = 0u;

    if (p == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    if (p->batch == 0u || p->q_len == 0u || p->num_q_heads == 0u || p->num_kv_heads == 0u) {
        return IKC_XV_ERR_BAD_SHAPE;
    }
    if (p->head_dim != 128u && p->head_dim != 256u && p->head_dim != 512u) {
        return IKC_XV_ERR_BAD_SHAPE;
    }
    if (p->num_q_heads < p->num_kv_heads || (p->num_q_heads % p->num_kv_heads) != 0u) {
        return IKC_XV_ERR_BAD_SHAPE;
    }
    if (!add_u32_checked(p->past_len, p->q_len, &kv_len) || kv_len == 0u) {
        return IKC_XV_ERR_OVERFLOW;
    }
    if (p->causal > 1u) {
        return IKC_XV_ERR_INVALID_ARG;
    }
    if (p->mode == IKC_XV_ATTN_LINEAR) {
        if (p->swa_window != 0u) {
            return IKC_XV_ERR_INVALID_ARG;
        }
    } else if (p->mode == IKC_XV_ATTN_LINEAR_SWA) {
        if (p->swa_window == 0u || p->causal != 1u) {
            return IKC_XV_ERR_INVALID_ARG;
        }
    } else {
        return IKC_XV_ERR_INVALID_ARG;
    }
    if (p->scale != 0.0) {
        if (!f64_bits_finite(u64_from_f64(p->scale)) || p->scale < 0.0) {
            return IKC_XV_ERR_INVALID_ARG;
        }
    }

    if (!mul_size_checked((size_t)p->batch, (size_t)p->q_len, &q_elems) ||
        !mul_size_checked(q_elems, (size_t)p->num_q_heads, &q_elems) ||
        !mul_size_checked(q_elems, (size_t)p->head_dim, &q_elems)) {
        return IKC_XV_ERR_OVERFLOW;
    }
    if (!mul_size_checked((size_t)p->batch, (size_t)kv_len, &kv_elems) ||
        !mul_size_checked(kv_elems, (size_t)p->num_kv_heads, &kv_elems) ||
        !mul_size_checked(kv_elems, (size_t)p->head_dim, &kv_elems)) {
        return IKC_XV_ERR_OVERFLOW;
    }

    if (out_q_elems != NULL) {
        *out_q_elems = q_elems;
    }
    if (out_kv_elems != NULL) {
        *out_kv_elems = kv_elems;
    }
    return IKC_XV_OK;
}

static ikc_xv_status_t flash_gqa_pass_f64(const ikc_xv_flash_gqa_params_t *p,
                                          const float *q,
                                          const float *k,
                                          const float *v,
                                          double *out_f64,
                                          int write_out) {
    uint32_t kv_len = p->past_len + p->q_len;
    uint32_t hd = p->head_dim;
    uint32_t hq = p->num_q_heads;
    uint32_t hkv = p->num_kv_heads;
    uint32_t gqa_group = hq / hkv;
    double eff_scale = (p->scale == 0.0) ? (1.0 / sqrt((double)hd)) : p->scale;
    double acc[512];
    uint32_t b, qi, qh, ki, d;

    for (b = 0u; b < p->batch; ++b) {
        for (qi = 0u; qi < p->q_len; ++qi) {
            uint32_t kv_pos = p->past_len + qi;
            uint32_t k_start = 0u;
            uint32_t k_end = (p->causal == 1u) ? kv_pos : (kv_len - 1u);

            if (p->mode == IKC_XV_ATTN_LINEAR_SWA) {
                uint32_t win_m1 = p->swa_window - 1u;
                k_start = (kv_pos > win_m1) ? (kv_pos - win_m1) : 0u;
            }

            for (qh = 0u; qh < hq; ++qh) {
                uint32_t kvh = qh / gqa_group;
                size_t q_off = ((((size_t)b * p->q_len + qi) * hq) + qh) * hd;
                const float *q_row = q + q_off;
                double m = 0.0;
                double l = 0.0;
                int first = 1;

                for (d = 0u; d < hd; ++d) {
                    acc[d] = 0.0;
                }

                for (ki = k_start; ki <= k_end; ++ki) {
                    size_t kv_off = ((((size_t)b * kv_len + ki) * hkv) + kvh) * hd;
                    const float *k_row = k + kv_off;
                    const float *v_row = v + kv_off;
                    double dot = 0.0;
                    double s;

                    for (d = 0u; d < hd; ++d) {
                        dot += (double)q_row[d] * (double)k_row[d];
                    }
                    s = dot * eff_scale;
                    if (!f64_bits_finite(u64_from_f64(s))) {
                        return IKC_XV_ERR_NONFINITE;
                    }

                    if (first) {
                        m = s;
                        l = 1.0;
                        for (d = 0u; d < hd; ++d) {
                            acc[d] = (double)v_row[d];
                        }
                        first = 0;
                    } else if (s > m) {
                        double alpha = exp(m - s);
                        for (d = 0u; d < hd; ++d) {
                            acc[d] = acc[d] * alpha + (double)v_row[d];
                        }
                        l = l * alpha + 1.0;
                        m = s;
                    } else {
                        double w = exp(s - m);
                        for (d = 0u; d < hd; ++d) {
                            acc[d] += w * (double)v_row[d];
                        }
                        l += w;
                    }

                    if (!f64_bits_finite(u64_from_f64(l)) || l <= 0.0) {
                        return IKC_XV_ERR_NONFINITE;
                    }
                }

                if (first || l <= 0.0) {
                    return IKC_XV_ERR_NONFINITE;
                }

                for (d = 0u; d < hd; ++d) {
                    double val = acc[d] / l;
                    if (!f64_bits_finite(u64_from_f64(val))) {
                        return IKC_XV_ERR_NONFINITE;
                    }
                    if (write_out) {
                        out_f64[q_off + d] = val;
                    }
                }
            }
        }
    }
    return IKC_XV_OK;
}

static ikc_xv_status_t flash_gqa_pass_f32(const ikc_xv_flash_gqa_params_t *p,
                                          const float *q,
                                          const float *k,
                                          const float *v,
                                          float *out_f32,
                                          int write_out) {
    uint32_t kv_len = p->past_len + p->q_len;
    uint32_t hd = p->head_dim;
    uint32_t hq = p->num_q_heads;
    uint32_t hkv = p->num_kv_heads;
    uint32_t gqa_group = hq / hkv;
    float eff_scale = (p->scale == 0.0) ? (float)(1.0 / sqrt((double)hd)) : (float)p->scale;
    float acc[512];
    uint32_t b, qi, qh, ki, d;

    if (!f32_bits_finite(u32_from_f32(eff_scale)) || eff_scale <= 0.0f) {
        return IKC_XV_ERR_INVALID_ARG;
    }

    for (b = 0u; b < p->batch; ++b) {
        for (qi = 0u; qi < p->q_len; ++qi) {
            uint32_t kv_pos = p->past_len + qi;
            uint32_t k_start = 0u;
            uint32_t k_end = (p->causal == 1u) ? kv_pos : (kv_len - 1u);

            if (p->mode == IKC_XV_ATTN_LINEAR_SWA) {
                uint32_t win_m1 = p->swa_window - 1u;
                k_start = (kv_pos > win_m1) ? (kv_pos - win_m1) : 0u;
            }

            for (qh = 0u; qh < hq; ++qh) {
                uint32_t kvh = qh / gqa_group;
                size_t q_off = ((((size_t)b * p->q_len + qi) * hq) + qh) * hd;
                const float *q_row = q + q_off;
                /* Softmax running state m/l strictly in IEEE-754 FP32 (never binary16). */
                float m = 0.0f;
                float l = 0.0f;
                int first = 1;

                for (d = 0u; d < hd; ++d) {
                    acc[d] = 0.0f;
                }

                for (ki = k_start; ki <= k_end; ++ki) {
                    size_t kv_off = ((((size_t)b * kv_len + ki) * hkv) + kvh) * hd;
                    const float *k_row = k + kv_off;
                    const float *v_row = v + kv_off;
                    float dot = 0.0f;
                    float s;

                    for (d = 0u; d < hd; ++d) {
                        dot += q_row[d] * k_row[d];
                    }
                    s = dot * eff_scale;
                    if (!f32_bits_finite(u32_from_f32(s))) {
                        return IKC_XV_ERR_NONFINITE;
                    }

                    if (first) {
                        m = s;
                        l = 1.0f;
                        for (d = 0u; d < hd; ++d) {
                            acc[d] = v_row[d];
                        }
                        first = 0;
                    } else if (s > m) {
                        float alpha = expf(m - s);
                        for (d = 0u; d < hd; ++d) {
                            acc[d] = acc[d] * alpha + v_row[d];
                        }
                        l = l * alpha + 1.0f;
                        m = s;
                    } else {
                        float w = expf(s - m);
                        for (d = 0u; d < hd; ++d) {
                            acc[d] += w * v_row[d];
                        }
                        l += w;
                    }

                    if (!f32_bits_finite(u32_from_f32(l)) || l <= 0.0f) {
                        return IKC_XV_ERR_NONFINITE;
                    }
                }

                if (first || l <= 0.0f) {
                    return IKC_XV_ERR_NONFINITE;
                }

                for (d = 0u; d < hd; ++d) {
                    float val = acc[d] / l;
                    if (!f32_bits_finite(u32_from_f32(val))) {
                        return IKC_XV_ERR_NONFINITE;
                    }
                    if (write_out) {
                        out_f32[q_off + d] = val;
                    }
                }
            }
        }
    }
    return IKC_XV_OK;
}

ikc_xv_status_t ikc_xv_flash_gqa_oracle_f64(const ikc_xv_flash_gqa_params_t *p,
                                            const float *q,
                                            size_t q_elems,
                                            const float *k,
                                            size_t kv_elems,
                                            const float *v,
                                            size_t v_elems,
                                            double *out_f64,
                                            size_t out_elems) {
    size_t exp_q = 0u;
    size_t exp_kv = 0u;
    ikc_xv_status_t st;

    if (p == NULL || q == NULL || k == NULL || v == NULL || out_f64 == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    st = ikc_xv_flash_gqa_validate(p, &exp_q, &exp_kv);
    if (st != IKC_XV_OK) {
        return st;
    }
    if (q_elems != exp_q || out_elems != exp_q || kv_elems != exp_kv || v_elems != exp_kv) {
        return IKC_XV_ERR_BOUNDS;
    }
    if (!check_f32_array_finite(q, exp_q) ||
        !check_f32_array_finite(k, exp_kv) ||
        !check_f32_array_finite(v, exp_kv)) {
        return IKC_XV_ERR_NONFINITE;
    }

    /* Two-pass atomic guarantee: never mutates out_f64 if any intermediate overflows. */
    st = flash_gqa_pass_f64(p, q, k, v, NULL, 0);
    if (st != IKC_XV_OK) {
        return st;
    }
    return flash_gqa_pass_f64(p, q, k, v, out_f64, 1);
}

ikc_xv_status_t ikc_xv_flash_gqa_ref_f32(const ikc_xv_flash_gqa_params_t *p,
                                         const float *q,
                                         size_t q_elems,
                                         const float *k,
                                         size_t kv_elems,
                                         const float *v,
                                         size_t v_elems,
                                         float *out_f32,
                                         size_t out_elems) {
    size_t exp_q = 0u;
    size_t exp_kv = 0u;
    ikc_xv_status_t st;

    if (p == NULL || q == NULL || k == NULL || v == NULL || out_f32 == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    st = ikc_xv_flash_gqa_validate(p, &exp_q, &exp_kv);
    if (st != IKC_XV_OK) {
        return st;
    }
    if (q_elems != exp_q || out_elems != exp_q || kv_elems != exp_kv || v_elems != exp_kv) {
        return IKC_XV_ERR_BOUNDS;
    }
    if (!check_f32_array_finite(q, exp_q) ||
        !check_f32_array_finite(k, exp_kv) ||
        !check_f32_array_finite(v, exp_kv)) {
        return IKC_XV_ERR_NONFINITE;
    }

    st = flash_gqa_pass_f32(p, q, k, v, NULL, 0);
    if (st != IKC_XV_OK) {
        return st;
    }
    return flash_gqa_pass_f32(p, q, k, v, out_f32, 1);
}

/* =========================================================================
 * Operator 2: Fused Q4_K SwiGLU (`gate + up + down + residual`)
 * ========================================================================= */

ikc_xv_status_t ikc_xv_swiglu_q4k_validate(const ikc_xv_swiglu_q4k_params_t *p,
                                           size_t *out_act_elems,
                                           size_t *out_gate_up_bytes,
                                           size_t *out_down_bytes) {
    size_t act_elems = 0u;
    size_t gu_blocks = 0u;
    size_t gu_bytes = 0u;
    size_t dn_blocks = 0u;
    size_t dn_bytes = 0u;

    if (p == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    if (p->m == 0u || p->hidden_dim == 0u || p->inter_dim == 0u) {
        return IKC_XV_ERR_BAD_SHAPE;
    }
    if ((p->hidden_dim % IKC_XV_QK_K) != 0u || (p->inter_dim % IKC_XV_QK_K) != 0u) {
        return IKC_XV_ERR_BAD_SHAPE;
    }
    if (!mul_size_checked((size_t)p->m, (size_t)p->hidden_dim, &act_elems)) {
        return IKC_XV_ERR_OVERFLOW;
    }
    if (!mul_size_checked((size_t)p->inter_dim, (size_t)(p->hidden_dim / IKC_XV_QK_K), &gu_blocks) ||
        !mul_size_checked(gu_blocks, IKC_XV_Q4K_BLOCK_BYTES, &gu_bytes)) {
        return IKC_XV_ERR_OVERFLOW;
    }
    if (!mul_size_checked((size_t)p->hidden_dim, (size_t)(p->inter_dim / IKC_XV_QK_K), &dn_blocks) ||
        !mul_size_checked(dn_blocks, IKC_XV_Q4K_BLOCK_BYTES, &dn_bytes)) {
        return IKC_XV_ERR_OVERFLOW;
    }

    if (out_act_elems != NULL) {
        *out_act_elems = act_elems;
    }
    if (out_gate_up_bytes != NULL) {
        *out_gate_up_bytes = gu_bytes;
    }
    if (out_down_bytes != NULL) {
        *out_down_bytes = dn_bytes;
    }
    return IKC_XV_OK;
}

static ikc_xv_status_t q4k_dot_row_f64(const uint8_t *row_blocks,
                                       uint32_t n_blocks,
                                       const float *x_f32,
                                       const double *x_f64,
                                       double *out_dot) {
    double w_blk[IKC_XV_QK_K];
    double acc = 0.0;
    uint32_t b, l;

    for (b = 0u; b < n_blocks; ++b) {
        ikc_xv_status_t st = ikc_xv_q4k_dequant_block_f64(
            row_blocks + (size_t)b * IKC_XV_Q4K_BLOCK_BYTES, w_blk);
        size_t base = (size_t)b * IKC_XV_QK_K;
        if (st != IKC_XV_OK) {
            return st;
        }
        if (x_f64 != NULL) {
            for (l = 0u; l < IKC_XV_QK_K; ++l) {
                acc += w_blk[l] * x_f64[base + l];
            }
        } else {
            for (l = 0u; l < IKC_XV_QK_K; ++l) {
                acc += w_blk[l] * (double)x_f32[base + l];
            }
        }
    }
    if (!f64_bits_finite(u64_from_f64(acc))) {
        return IKC_XV_ERR_NONFINITE;
    }
    *out_dot = acc;
    return IKC_XV_OK;
}

static ikc_xv_status_t q4k_dot_row_f32(const uint8_t *row_blocks,
                                       uint32_t n_blocks,
                                       const float *x_f32,
                                       float *out_dot) {
    float w_blk[IKC_XV_QK_K];
    float acc = 0.0f;
    uint32_t b, l;

    for (b = 0u; b < n_blocks; ++b) {
        ikc_xv_status_t st = ikc_xv_q4k_dequant_block_f32(
            row_blocks + (size_t)b * IKC_XV_Q4K_BLOCK_BYTES, w_blk);
        size_t base = (size_t)b * IKC_XV_QK_K;
        if (st != IKC_XV_OK) {
            return st;
        }
        for (l = 0u; l < IKC_XV_QK_K; ++l) {
            acc += w_blk[l] * x_f32[base + l];
        }
    }
    if (!f32_bits_finite(u32_from_f32(acc))) {
        return IKC_XV_ERR_NONFINITE;
    }
    *out_dot = acc;
    return IKC_XV_OK;
}

static ikc_xv_status_t swiglu_q4k_pass_f64(const ikc_xv_swiglu_q4k_params_t *p,
                                           const float *x,
                                           const float *residual,
                                           const uint8_t *w_gate,
                                           const uint8_t *w_up,
                                           const uint8_t *w_down,
                                           double *out_f64,
                                           int write_out) {
    uint32_t h_blks = p->hidden_dim / IKC_XV_QK_K;
    uint32_t i_blks = p->inter_dim / IKC_XV_QK_K;
    size_t gu_row_bytes = (size_t)h_blks * IKC_XV_Q4K_BLOCK_BYTES;
    size_t dn_row_bytes = (size_t)i_blks * IKC_XV_Q4K_BLOCK_BYTES;
    double h_stack[1024];
    uint32_t t, i, j;

    for (t = 0u; t < p->m; ++t) {
        const float *x_row = x + (size_t)t * p->hidden_dim;
        const float *r_row = residual + (size_t)t * p->hidden_dim;

        if (p->inter_dim <= 1024u) {
            for (i = 0u; i < p->inter_dim; ++i) {
                double g = 0.0, u = 0.0, sg = 0.0, hi;
                ikc_xv_status_t st;
                st = q4k_dot_row_f64(w_gate + (size_t)i * gu_row_bytes, h_blks, x_row, NULL, &g);
                if (st != IKC_XV_OK) return st;
                st = q4k_dot_row_f64(w_up + (size_t)i * gu_row_bytes, h_blks, x_row, NULL, &u);
                if (st != IKC_XV_OK) return st;
                st = ikc_xv_silu_f64(g, &sg);
                if (st != IKC_XV_OK) return st;
                hi = sg * u;
                if (!f64_bits_finite(u64_from_f64(hi))) return IKC_XV_ERR_NONFINITE;
                h_stack[i] = hi;
            }
            for (j = 0u; j < p->hidden_dim; ++j) {
                double d_val = 0.0, y;
                ikc_xv_status_t st = q4k_dot_row_f64(
                    w_down + (size_t)j * dn_row_bytes, i_blks, NULL, h_stack, &d_val);
                if (st != IKC_XV_OK) return st;
                y = (double)r_row[j] + d_val;
                if (!f64_bits_finite(u64_from_f64(y))) return IKC_XV_ERR_NONFINITE;
                if (write_out) {
                    out_f64[(size_t)t * p->hidden_dim + j] = y;
                }
            }
        } else {
            /* Zero-malloc tiled fallback for arbitrarily large inter_dim. */
            for (j = 0u; j < p->hidden_dim; ++j) {
                double acc = (double)r_row[j];
                uint32_t blk;
                for (blk = 0u; blk < i_blks; ++blk) {
                    double h_tile[IKC_XV_QK_K];
                    double w_blk[IKC_XV_QK_K];
                    uint32_t l;
                    ikc_xv_status_t st;
                    for (l = 0u; l < IKC_XV_QK_K; ++l) {
                        uint32_t idx = blk * IKC_XV_QK_K + l;
                        double g = 0.0, u = 0.0, sg = 0.0;
                        st = q4k_dot_row_f64(w_gate + (size_t)idx * gu_row_bytes, h_blks, x_row, NULL, &g);
                        if (st != IKC_XV_OK) return st;
                        st = q4k_dot_row_f64(w_up + (size_t)idx * gu_row_bytes, h_blks, x_row, NULL, &u);
                        if (st != IKC_XV_OK) return st;
                        st = ikc_xv_silu_f64(g, &sg);
                        if (st != IKC_XV_OK) return st;
                        h_tile[l] = sg * u;
                        if (!f64_bits_finite(u64_from_f64(h_tile[l]))) return IKC_XV_ERR_NONFINITE;
                    }
                    st = ikc_xv_q4k_dequant_block_f64(
                        w_down + (size_t)j * dn_row_bytes + (size_t)blk * IKC_XV_Q4K_BLOCK_BYTES,
                        w_blk);
                    if (st != IKC_XV_OK) return st;
                    for (l = 0u; l < IKC_XV_QK_K; ++l) {
                        acc += w_blk[l] * h_tile[l];
                    }
                }
                if (!f64_bits_finite(u64_from_f64(acc))) return IKC_XV_ERR_NONFINITE;
                if (write_out) {
                    out_f64[(size_t)t * p->hidden_dim + j] = acc;
                }
            }
        }
    }
    return IKC_XV_OK;
}

static ikc_xv_status_t swiglu_q4k_pass_f32(const ikc_xv_swiglu_q4k_params_t *p,
                                           const float *x,
                                           const float *residual,
                                           const uint8_t *w_gate,
                                           const uint8_t *w_up,
                                           const uint8_t *w_down,
                                           float *out_f32,
                                           int write_out) {
    uint32_t h_blks = p->hidden_dim / IKC_XV_QK_K;
    uint32_t i_blks = p->inter_dim / IKC_XV_QK_K;
    size_t gu_row_bytes = (size_t)h_blks * IKC_XV_Q4K_BLOCK_BYTES;
    size_t dn_row_bytes = (size_t)i_blks * IKC_XV_Q4K_BLOCK_BYTES;
    float h_stack[1024];
    uint32_t t, i, j;

    for (t = 0u; t < p->m; ++t) {
        const float *x_row = x + (size_t)t * p->hidden_dim;
        const float *r_row = residual + (size_t)t * p->hidden_dim;

        if (p->inter_dim <= 1024u) {
            for (i = 0u; i < p->inter_dim; ++i) {
                float g = 0.0f, u = 0.0f, sg = 0.0f, hi;
                ikc_xv_status_t st;
                st = q4k_dot_row_f32(w_gate + (size_t)i * gu_row_bytes, h_blks, x_row, &g);
                if (st != IKC_XV_OK) return st;
                st = q4k_dot_row_f32(w_up + (size_t)i * gu_row_bytes, h_blks, x_row, &u);
                if (st != IKC_XV_OK) return st;
                st = ikc_xv_silu_f32(g, &sg);
                if (st != IKC_XV_OK) return st;
                hi = sg * u;
                if (!f32_bits_finite(u32_from_f32(hi))) return IKC_XV_ERR_NONFINITE;
                h_stack[i] = hi;
            }
            for (j = 0u; j < p->hidden_dim; ++j) {
                float d_val = 0.0f, y;
                ikc_xv_status_t st = q4k_dot_row_f32(
                    w_down + (size_t)j * dn_row_bytes, i_blks, h_stack, &d_val);
                if (st != IKC_XV_OK) return st;
                y = r_row[j] + d_val;
                if (!f32_bits_finite(u32_from_f32(y))) return IKC_XV_ERR_NONFINITE;
                if (write_out) {
                    out_f32[(size_t)t * p->hidden_dim + j] = y;
                }
            }
        } else {
            for (j = 0u; j < p->hidden_dim; ++j) {
                float acc = r_row[j];
                uint32_t blk;
                for (blk = 0u; blk < i_blks; ++blk) {
                    float h_tile[IKC_XV_QK_K];
                    float w_blk[IKC_XV_QK_K];
                    uint32_t l;
                    ikc_xv_status_t st;
                    for (l = 0u; l < IKC_XV_QK_K; ++l) {
                        uint32_t idx = blk * IKC_XV_QK_K + l;
                        float g = 0.0f, u = 0.0f, sg = 0.0f;
                        st = q4k_dot_row_f32(w_gate + (size_t)idx * gu_row_bytes, h_blks, x_row, &g);
                        if (st != IKC_XV_OK) return st;
                        st = q4k_dot_row_f32(w_up + (size_t)idx * gu_row_bytes, h_blks, x_row, &u);
                        if (st != IKC_XV_OK) return st;
                        st = ikc_xv_silu_f32(g, &sg);
                        if (st != IKC_XV_OK) return st;
                        h_tile[l] = sg * u;
                        if (!f32_bits_finite(u32_from_f32(h_tile[l]))) return IKC_XV_ERR_NONFINITE;
                    }
                    st = ikc_xv_q4k_dequant_block_f32(
                        w_down + (size_t)j * dn_row_bytes + (size_t)blk * IKC_XV_Q4K_BLOCK_BYTES,
                        w_blk);
                    if (st != IKC_XV_OK) return st;
                    for (l = 0u; l < IKC_XV_QK_K; ++l) {
                        acc += w_blk[l] * h_tile[l];
                    }
                }
                if (!f32_bits_finite(u32_from_f32(acc))) return IKC_XV_ERR_NONFINITE;
                if (write_out) {
                    out_f32[(size_t)t * p->hidden_dim + j] = acc;
                }
            }
        }
    }
    return IKC_XV_OK;
}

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
                                             size_t out_elems) {
    size_t act_elems = 0u, gu_bytes = 0u, dn_bytes = 0u;
    ikc_xv_status_t st;

    if (p == NULL || x == NULL || residual == NULL ||
        w_gate == NULL || w_up == NULL || w_down == NULL || out_f64 == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    st = ikc_xv_swiglu_q4k_validate(p, &act_elems, &gu_bytes, &dn_bytes);
    if (st != IKC_XV_OK) {
        return st;
    }
    if (x_elems != act_elems || res_elems != act_elems || out_elems != act_elems ||
        w_gate_bytes != gu_bytes || w_up_bytes != gu_bytes || w_down_bytes != dn_bytes) {
        return IKC_XV_ERR_BOUNDS;
    }
    if (!check_f32_array_finite(x, act_elems) ||
        !check_f32_array_finite(residual, act_elems) ||
        !check_q4k_bytes_finite(w_gate, gu_bytes) ||
        !check_q4k_bytes_finite(w_up, gu_bytes) ||
        !check_q4k_bytes_finite(w_down, dn_bytes)) {
        return IKC_XV_ERR_NONFINITE;
    }

    st = swiglu_q4k_pass_f64(p, x, residual, w_gate, w_up, w_down, NULL, 0);
    if (st != IKC_XV_OK) {
        return st;
    }
    return swiglu_q4k_pass_f64(p, x, residual, w_gate, w_up, w_down, out_f64, 1);
}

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
                                          size_t out_elems) {
    size_t act_elems = 0u, gu_bytes = 0u, dn_bytes = 0u;
    ikc_xv_status_t st;

    if (p == NULL || x == NULL || residual == NULL ||
        w_gate == NULL || w_up == NULL || w_down == NULL || out_f32 == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    st = ikc_xv_swiglu_q4k_validate(p, &act_elems, &gu_bytes, &dn_bytes);
    if (st != IKC_XV_OK) {
        return st;
    }
    if (x_elems != act_elems || res_elems != act_elems || out_elems != act_elems ||
        w_gate_bytes != gu_bytes || w_up_bytes != gu_bytes || w_down_bytes != dn_bytes) {
        return IKC_XV_ERR_BOUNDS;
    }
    if (!check_f32_array_finite(x, act_elems) ||
        !check_f32_array_finite(residual, act_elems) ||
        !check_q4k_bytes_finite(w_gate, gu_bytes) ||
        !check_q4k_bytes_finite(w_up, gu_bytes) ||
        !check_q4k_bytes_finite(w_down, dn_bytes)) {
        return IKC_XV_ERR_NONFINITE;
    }

    st = swiglu_q4k_pass_f32(p, x, residual, w_gate, w_up, w_down, NULL, 0);
    if (st != IKC_XV_OK) {
        return st;
    }
    return swiglu_q4k_pass_f32(p, x, residual, w_gate, w_up, w_down, out_f32, 1);
}

/* =========================================================================
 * FIPS 180-4 SHA-256 (Pure ISO C99, Zero External Deps)
 * ========================================================================= */

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    int t;

    for (t = 0; t < 16; ++t) {
        w[t] = read_u32_be(block + t * 4);
    }
    for (t = 16; t < 64; ++t) {
        uint32_t s0 = rotr32(w[t - 15], 7u) ^ rotr32(w[t - 15], 18u) ^ (w[t - 15] >> 3);
        uint32_t s1 = rotr32(w[t - 2], 17u) ^ rotr32(w[t - 2], 19u)  ^ (w[t - 2] >> 10);
        w[t] = w[t - 16] + s0 + w[t - 7] + s1;
    }

    a = state[0]; b = state[1]; c = state[2]; d = state[3];
    e = state[4]; f = state[5]; g = state[6]; h = state[7];

    for (t = 0; t < 64; ++t) {
        uint32_t S1  = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch  = (e & f) ^ ((~e) & g);
        uint32_t t1  = h + S1 + ch + SHA256_K[t] + w[t];
        uint32_t S0  = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2  = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void ikc_xv_sha256(const uint8_t *data, size_t len, uint8_t out_digest[IKC_XV_SHA256_BYTES]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t tail[64];
    size_t offset = 0u;
    size_t rem;
    uint64_t bit_len = (uint64_t)len * 8u;
    int i;

    if (out_digest == NULL) {
        return;
    }

    while (offset + 64u <= len) {
        sha256_transform(state, data + offset);
        offset += 64u;
    }

    rem = len - offset;
    memset(tail, 0, sizeof(tail));
    if (rem > 0u && data != NULL) {
        memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;

    if (rem >= 56u) {
        sha256_transform(state, tail);
        memset(tail, 0, sizeof(tail));
    }
    write_u64_be(tail + 56u, bit_len);
    sha256_transform(state, tail);

    for (i = 0; i < 8; ++i) {
        write_u32_be(out_digest + i * 4, state[i]);
    }
}

/* =========================================================================
 * Binary Container (`IKCXV01`, 96-byte LE header)
 * ========================================================================= */

static ikc_xv_status_t compute_expected_payload_bytes(uint32_t dtype,
                                                      uint64_t elem_count,
                                                      uint64_t *out_bytes) {
    uint64_t bytes = 0u;

    if (elem_count == 0u) {
        return IKC_XV_ERR_BAD_SHAPE;
    }
    if (dtype == IKC_XV_DTYPE_FP64) {
        if (!mul_u64_checked(elem_count, 8u, &bytes)) {
            return IKC_XV_ERR_OVERFLOW;
        }
    } else if (dtype == IKC_XV_DTYPE_FP32) {
        if (!mul_u64_checked(elem_count, 4u, &bytes)) {
            return IKC_XV_ERR_OVERFLOW;
        }
    } else if (dtype == IKC_XV_DTYPE_Q4_K) {
        if ((elem_count % (uint64_t)IKC_XV_QK_K) != 0u) {
            return IKC_XV_ERR_BAD_SHAPE;
        }
        if (!mul_u64_checked(elem_count / (uint64_t)IKC_XV_QK_K,
                             (uint64_t)IKC_XV_Q4K_BLOCK_BYTES, &bytes)) {
            return IKC_XV_ERR_OVERFLOW;
        }
    } else {
        return IKC_XV_ERR_INVALID_ARG;
    }

    *out_bytes = bytes;
    return IKC_XV_OK;
}

static int validate_raw_payload_finite(uint32_t dtype, const uint8_t *payload, size_t bytes) {
    size_t i;

    if (dtype == IKC_XV_DTYPE_FP64) {
        if ((bytes % 8u) != 0u) {
            return 0;
        }
        for (i = 0u; i < bytes; i += 8u) {
            if (!f64_bits_finite(read_u64_le(payload + i))) {
                return 0;
            }
        }
        return 1;
    }
    if (dtype == IKC_XV_DTYPE_FP32) {
        if ((bytes % 4u) != 0u) {
            return 0;
        }
        for (i = 0u; i < bytes; i += 4u) {
            if (!f32_bits_finite(read_u32_le(payload + i))) {
                return 0;
            }
        }
        return 1;
    }
    if (dtype == IKC_XV_DTYPE_Q4_K) {
        return check_q4k_bytes_finite(payload, bytes);
    }
    return 0;
}

ikc_xv_status_t ikc_xv_encode_bin(uint32_t op_kind,
                                  uint32_t dtype,
                                  uint32_t flags,
                                  uint32_t ndim,
                                  const uint32_t dims[IKC_XV_MAX_DIMS],
                                  const void *payload,
                                  size_t payload_bytes,
                                  uint8_t *out_buf,
                                  size_t out_cap,
                                  size_t *out_written) {
    uint64_t elem_count = 1u;
    uint64_t expected_bytes = 0u;
    uint8_t hdr[IKC_XV_HEADER_BYTES];
    uint8_t digest[IKC_XV_SHA256_BYTES];
    size_t total_bytes;
    uint32_t i;
    ikc_xv_status_t st;

    if (dims == NULL || payload == NULL || out_buf == NULL || out_written == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    if (op_kind != IKC_XV_OP_FLASH_GQA && op_kind != IKC_XV_OP_Q4K_SWIGLU) {
        return IKC_XV_ERR_INVALID_ARG;
    }
    if (ndim == 0u || ndim > IKC_XV_MAX_DIMS) {
        return IKC_XV_ERR_BAD_SHAPE;
    }
    for (i = 0u; i < ndim; ++i) {
        if (dims[i] == 0u || !mul_u64_checked(elem_count, (uint64_t)dims[i], &elem_count)) {
            return IKC_XV_ERR_BAD_SHAPE;
        }
    }
    for (i = ndim; i < IKC_XV_MAX_DIMS; ++i) {
        if (dims[i] != 0u) {
            return IKC_XV_ERR_BAD_SHAPE;
        }
    }

    st = compute_expected_payload_bytes(dtype, elem_count, &expected_bytes);
    if (st != IKC_XV_OK) {
        return st;
    }
    if ((uint64_t)payload_bytes != expected_bytes) {
        return IKC_XV_ERR_BOUNDS;
    }
    if (!validate_raw_payload_finite(dtype, (const uint8_t *)payload, payload_bytes)) {
        return IKC_XV_ERR_NONFINITE;
    }
    if (payload_bytes > ((size_t)-1) - IKC_XV_HEADER_BYTES) {
        return IKC_XV_ERR_OVERFLOW;
    }
    total_bytes = IKC_XV_HEADER_BYTES + payload_bytes;
    if (out_cap < total_bytes) {
        return IKC_XV_ERR_BUFFER_SMALL;
    }

    ikc_xv_sha256((const uint8_t *)payload, payload_bytes, digest);

    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, IKC_XV_MAGIC, IKC_XV_MAGIC_BYTES);
    write_u32_le(hdr + 8u,  IKC_XV_VERSION);
    write_u32_le(hdr + 12u, op_kind);
    write_u32_le(hdr + 16u, dtype);
    write_u32_le(hdr + 20u, flags);
    write_u32_le(hdr + 24u, ndim);
    write_u32_le(hdr + 28u, 0u);
    for (i = 0u; i < IKC_XV_MAX_DIMS; ++i) {
        write_u32_le(hdr + 32u + (size_t)i * 4u, dims[i]);
    }
    write_u64_le(hdr + 48u, elem_count);
    write_u64_le(hdr + 56u, expected_bytes);
    memcpy(hdr + 64u, digest, IKC_XV_SHA256_BYTES);

    memmove(out_buf + IKC_XV_HEADER_BYTES, payload, payload_bytes);
    memcpy(out_buf, hdr, IKC_XV_HEADER_BYTES);
    *out_written = total_bytes;
    return IKC_XV_OK;
}

ikc_xv_status_t ikc_xv_parse_bin(const uint8_t *buf,
                                 size_t buf_len,
                                 ikc_xv_bin_header_t *out_header,
                                 const uint8_t **out_payload) {
    ikc_xv_bin_header_t h;
    uint64_t elem_prod = 1u;
    uint64_t expected_bytes = 0u;
    uint8_t digest[IKC_XV_SHA256_BYTES];
    uint32_t i;
    ikc_xv_status_t st;

    if (buf == NULL || out_header == NULL || out_payload == NULL) {
        return IKC_XV_ERR_NULL_PTR;
    }
    if (buf_len < IKC_XV_HEADER_BYTES) {
        return IKC_XV_ERR_TRUNCATED;
    }

    memset(&h, 0, sizeof(h));
    memcpy(h.magic, buf, IKC_XV_MAGIC_BYTES);
    if (!ct_mem_equal(h.magic, IKC_XV_MAGIC, IKC_XV_MAGIC_BYTES)) {
        return IKC_XV_ERR_BAD_MAGIC;
    }

    h.version       = read_u32_le(buf + 8u);
    h.op_kind       = read_u32_le(buf + 12u);
    h.dtype         = read_u32_le(buf + 16u);
    h.flags         = read_u32_le(buf + 20u);
    h.ndim          = read_u32_le(buf + 24u);
    h.reserved      = read_u32_le(buf + 28u);
    for (i = 0u; i < IKC_XV_MAX_DIMS; ++i) {
        h.dims[i] = read_u32_le(buf + 32u + (size_t)i * 4u);
    }
    h.elem_count    = read_u64_le(buf + 48u);
    h.payload_bytes = read_u64_le(buf + 56u);
    memcpy(h.payload_sha256, buf + 64u, IKC_XV_SHA256_BYTES);

    if (h.version != IKC_XV_VERSION) {
        return IKC_XV_ERR_BAD_VERSION;
    }
    if (h.reserved != 0u) {
        return IKC_XV_ERR_INVALID_ARG;
    }
    if (h.op_kind != IKC_XV_OP_FLASH_GQA && h.op_kind != IKC_XV_OP_Q4K_SWIGLU) {
        return IKC_XV_ERR_INVALID_ARG;
    }
    if (h.ndim == 0u || h.ndim > IKC_XV_MAX_DIMS) {
        return IKC_XV_ERR_BAD_SHAPE;
    }
    for (i = 0u; i < h.ndim; ++i) {
        if (h.dims[i] == 0u || !mul_u64_checked(elem_prod, (uint64_t)h.dims[i], &elem_prod)) {
            return IKC_XV_ERR_OVERFLOW;
        }
    }
    for (i = h.ndim; i < IKC_XV_MAX_DIMS; ++i) {
        if (h.dims[i] != 0u) {
            return IKC_XV_ERR_BAD_SHAPE;
        }
    }
    if (elem_prod != h.elem_count) {
        return IKC_XV_ERR_BOUNDS;
    }

    st = compute_expected_payload_bytes(h.dtype, h.elem_count, &expected_bytes);
    if (st != IKC_XV_OK) {
        return st;
    }
    if (expected_bytes != h.payload_bytes) {
        return IKC_XV_ERR_BOUNDS;
    }

    /* Fail closed on BOTH truncated files and trailing unauthenticated bytes. */
    if ((uint64_t)(buf_len - IKC_XV_HEADER_BYTES) < h.payload_bytes) {
        return IKC_XV_ERR_TRUNCATED;
    }
    if ((uint64_t)(buf_len - IKC_XV_HEADER_BYTES) > h.payload_bytes) {
        return IKC_XV_ERR_BOUNDS;
    }

    ikc_xv_sha256(buf + IKC_XV_HEADER_BYTES, (size_t)h.payload_bytes, digest);
    if (!ct_mem_equal(digest, h.payload_sha256, IKC_XV_SHA256_BYTES)) {
        return IKC_XV_ERR_BAD_SHA256;
    }

    if (!validate_raw_payload_finite(h.dtype, buf + IKC_XV_HEADER_BYTES, (size_t)h.payload_bytes)) {
        return IKC_XV_ERR_NONFINITE;
    }

    *out_header  = h;
    *out_payload = buf + IKC_XV_HEADER_BYTES;
    return IKC_XV_OK;
}
