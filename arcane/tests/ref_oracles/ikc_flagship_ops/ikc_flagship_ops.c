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
 * ikc_flagship_ops.c — Pure Freestanding ISO C99 Implementation (BACKLOG I6)
 * -----------------------------------------------------------------------------
 * Zero heap allocation, zero libc, zero libm.
 */

#include "ikc_flagship_ops.h"

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#endif

/* =========================================================================
 * Internal Freestanding Utilities (Zero libc / Zero Heap)
 * ========================================================================= */

static void fop_memzero(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    size_t i;
    for (i = 0u; i < n; ++i) {
        p[i] = 0u;
    }
}

static void fop_memcopy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;
    for (i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
}

static int fop_ranges_overlap(const void *a, size_t a_bytes,
                              const void *b, size_t b_bytes) {
#ifdef UINTPTR_MAX
    uintptr_t sa;
    uintptr_t sb;
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    sa = (uintptr_t)a;
    sb = (uintptr_t)b;
    if (sa <= sb) {
        return (sb - sa) < a_bytes ? 1 : 0;
    }
    return (sa - sb) < b_bytes ? 1 : 0;
#else
    (void)a;
    (void)a_bytes;
    (void)b;
    (void)b_bytes;
    return 0;
#endif
}

static int fop_mul_size(size_t a, size_t b, size_t *out) {
    if (out == NULL) {
        return 0;
    }
    if (a != 0u && b > (SIZE_MAX / a)) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int fop_add_size(size_t a, size_t b, size_t *out) {
    if (out == NULL) {
        return 0;
    }
    if (b > (SIZE_MAX - a)) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int fop_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (out == NULL) {
        return 0;
    }
    if (b > (UINT64_MAX - a)) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static size_t fop_align_up(size_t v, size_t align) {
    size_t mask = align - 1u;
    if ((v & mask) == 0u) {
        return v;
    }
    if (v > (SIZE_MAX - (align - (v & mask)))) {
        return SIZE_MAX;
    }
    return v + (align - (v & mask));
}

static int fop_check_finite_f64_arr(const double *arr, size_t count) {
    size_t i;
    if (arr == NULL) {
        return 0;
    }
    for (i = 0u; i < count; ++i) {
        if (!ikc_fop_is_finite_f64(arr[i])) {
            return 0;
        }
    }
    return 1;
}

/* =========================================================================
 * Status String Table
 * ========================================================================= */

const char *ikc_fop_status_str(ikc_fop_status_t st) {
    switch (st) {
        case IKC_FOP_OK:                     return "IKC_FOP_OK";
        case IKC_FOP_ERR_NULL_PTR:           return "IKC_FOP_ERR_NULL_PTR";
        case IKC_FOP_ERR_INVALID_ARG:        return "IKC_FOP_ERR_INVALID_ARG";
        case IKC_FOP_ERR_BAD_SHAPE:          return "IKC_FOP_ERR_BAD_SHAPE";
        case IKC_FOP_ERR_BAD_ALIGN:          return "IKC_FOP_ERR_BAD_ALIGN";
        case IKC_FOP_ERR_OVERFLOW:           return "IKC_FOP_ERR_OVERFLOW";
        case IKC_FOP_ERR_BUFFER_TOO_SMALL:   return "IKC_FOP_ERR_BUFFER_TOO_SMALL";
        case IKC_FOP_ERR_NONFINITE:          return "IKC_FOP_ERR_NONFINITE";
        case IKC_FOP_ERR_POISON_LEAK:        return "IKC_FOP_ERR_POISON_LEAK";
        case IKC_FOP_ERR_OOB_INDEX:          return "IKC_FOP_ERR_OOB_INDEX";
        case IKC_FOP_ERR_CRC_MISMATCH:       return "IKC_FOP_ERR_CRC_MISMATCH";
        case IKC_FOP_ERR_TOLERANCE:          return "IKC_FOP_ERR_TOLERANCE";
        case IKC_FOP_ERR_CONTRACT_VIOLATION: return "IKC_FOP_ERR_CONTRACT_VIOLATION";
        case IKC_FOP_ERR_BAD_MAGIC:          return "IKC_FOP_ERR_BAD_MAGIC";
        case IKC_FOP_ERR_BAD_VERSION:        return "IKC_FOP_ERR_BAD_VERSION";
        case IKC_FOP_ERR_BAD_DTYPE:          return "IKC_FOP_ERR_BAD_DTYPE";
        case IKC_FOP_ERR_CKPT_MISMATCH:      return "IKC_FOP_ERR_CKPT_MISMATCH";
        case IKC_FOP_ERR_ALIASING:           return "IKC_FOP_ERR_ALIASING";
        default:                             return "IKC_FOP_ERR_UNKNOWN";
    }
}

/* =========================================================================
 * IEEE-754 Bit Helpers & Freestanding FP64 Elementary Math (Zero libm)
 * ========================================================================= */

double ikc_fop_mac_f64(double acc, double a, double b) {
    volatile double prod = a * b;
    return acc + prod;
}

uint64_t ikc_fop_f64_to_u64(double x) {
    union {
        double d;
        uint64_t u;
    } cvt;
    cvt.d = x;
    return cvt.u;
}

double ikc_fop_u64_to_f64(uint64_t u) {
    union {
        double d;
        uint64_t u;
    } cvt;
    cvt.u = u;
    return cvt.d;
}

uint32_t ikc_fop_f32_to_u32(float x) {
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.f = x;
    return cvt.u;
}

float ikc_fop_u32_to_f32(uint32_t u) {
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.u = u;
    return cvt.f;
}

int ikc_fop_is_finite_f64(double x) {
    uint64_t u = ikc_fop_f64_to_u64(x);
    return ((u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL) ? 1 : 0;
}

int ikc_fop_is_finite_f32(float x) {
    uint32_t u = ikc_fop_f32_to_u32(x);
    return ((u & 0x7F800000u) != 0x7F800000u) ? 1 : 0;
}

int ikc_fop_is_nan_f32(float x) {
    uint32_t u = ikc_fop_f32_to_u32(x);
    return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u) ? 1 : 0;
}

double ikc_fop_fabs_f64(double x) {
    return ikc_fop_u64_to_f64(ikc_fop_f64_to_u64(x) & 0x7FFFFFFFFFFFFFFFULL);
}

float ikc_fop_fabs_f32(float x) {
    return ikc_fop_u32_to_f32(ikc_fop_f32_to_u32(x) & 0x7FFFFFFFu);
}

static double fop_qnan_f64(void) {
    return ikc_fop_u64_to_f64(0x7FF8000000000000ULL);
}

static double fop_pinf_f64(void) {
    return ikc_fop_u64_to_f64(0x7FF0000000000000ULL);
}

static double fop_ldexp_pow2_f64(double x, int32_t k) {
    /* Multiply finite positive/zero x by 2^k cleanly without libm. */
    double res = x;
    int32_t rem = k;
    while (rem > 1000) {
        res *= ikc_fop_u64_to_f64(((uint64_t)(1023 + 1000)) << 52);
        rem -= 1000;
    }
    while (rem < -1000) {
        res *= ikc_fop_u64_to_f64(((uint64_t)(1023 - 1000)) << 52);
        rem += 1000;
    }
    if (rem >= -1022 && rem <= 1023) {
        res *= ikc_fop_u64_to_f64(((uint64_t)(1023 + rem)) << 52);
    } else if (rem < -1022) {
        /* Split into two safe sub-factors */
        int32_t half = rem / 2;
        res *= ikc_fop_u64_to_f64(((uint64_t)(1023 + half)) << 52);
        res *= ikc_fop_u64_to_f64(((uint64_t)(1023 + (rem - half))) << 52);
    } else {
        int32_t half = rem / 2;
        res *= ikc_fop_u64_to_f64(((uint64_t)(1023 + half)) << 52);
        res *= ikc_fop_u64_to_f64(((uint64_t)(1023 + (rem - half))) << 52);
    }
    return res;
}

static double fop_floor_f64(double x) {
    int64_t i;
    if (!ikc_fop_is_finite_f64(x)) {
        return x;
    }
    if (x >= 4503599627370496.0 || x <= -4503599627370496.0) {
        return x;
    }
    i = (int64_t)x;
    if ((double)i > x) {
        i -= 1;
    }
    return (double)i;
}

/* Exact 0-ULP IEEE-754 RNE bit-by-bit square root (handles normals & subnormals). */
double ikc_fop_sqrt_f64(double x) {
    uint64_t ix = ikc_fop_f64_to_u64(x);
    uint64_t sign = ix >> 63;
    int32_t exp_raw = (int32_t)((ix >> 52) & 0x7FFu);
    uint64_t sig = ix & 0x000FFFFFFFFFFFFFULL;
    int32_t e;
    uint64_t q = 0u;
    uint64_t s = 0u;
    uint64_t r = 0x0020000000000000ULL; /* 2^53 */
    uint64_t rem;
    uint64_t mant;
    int32_t out_exp;

    /* NaN or +Inf */
    if (exp_raw == 0x7FF) {
        if (sig != 0u) {
            return fop_qnan_f64();
        }
        return (sign != 0u) ? fop_qnan_f64() : x;
    }
    /* Zero (-0.0 or +0.0) */
    if (exp_raw == 0 && sig == 0u) {
        return x;
    }
    /* Negative finite */
    if (sign != 0u) {
        return fop_qnan_f64();
    }

    if (exp_raw == 0) {
        /* Subnormal: normalize to [2^52, 2^53) */
        e = -1022;
        while ((sig & 0x0010000000000000ULL) == 0u) {
            sig <<= 1;
            e -= 1;
        }
    } else {
        e = exp_raw - 1023;
        sig |= 0x0010000000000000ULL;
    }

    /* Make exponent even: sig in [2^52, 2^54) */
    if ((e & 1) != 0) {
        sig <<= 1;
        e -= 1;
    }
    out_exp = (e / 2) + 1023;

    /* Generate 54 bits (53 mantissa bits + 1 round bit) with exact sticky remainder */
    rem = sig << 1; /* in [2^53, 2^55) */
    while (r != 0u) {
        uint64_t t = s + r;
        if (t <= rem) {
            s = t + r;
            rem -= t;
            q += r;
        }
        rem <<= 1;
        r >>= 1;
    }

    /* Round-to-nearest-even using bit 0 (round) and rem != 0 (sticky). */
    mant = q >> 1;
    if ((q & 1u) != 0u && (rem != 0u || (mant & 1u) != 0u)) {
        mant += 1u;
    }
    /* Handle carry out of 53-bit significand (only when rounding up to 2.0) */
    if (mant == 0x0020000000000000ULL) {
        mant = 0x0010000000000000ULL;
        out_exp += 1;
    }
    return ikc_fop_u64_to_f64((((uint64_t)out_exp) << 52) | (mant & 0x000FFFFFFFFFFFFFULL));
}

/* Cody-Waite exp(x) for IEEE-754 binary64 (deg-13 Taylor on |r| <= ln(2)/2). */
double ikc_fop_exp_f64(double x) {
    static const double INV_LN2 = 1.44269504088896340736;
    static const double LN2_HI  = 0.69314718036912381649;
    static const double LN2_LO  = 1.90821492927058770002e-10;
    double kf;
    int32_t k;
    double r;
    double p;
    uint32_t n;

    if (!ikc_fop_is_finite_f64(x)) {
        if (ikc_fop_f64_to_u64(x) == 0xFFF0000000000000ULL) {
            return 0.0;
        }
        return x;
    }
    if (x > 709.78271289338397) {
        return fop_pinf_f64();
    }
    if (x < -745.13321910194122) {
        return 0.0;
    }

    kf = fop_floor_f64(x * INV_LN2 + 0.5);
    k = (int32_t)kf;
    r = (x - kf * LN2_HI) - kf * LN2_LO;

    /* Horner evaluation of sum_{n=0..14} r^n / n! */
    p = 1.0;
    for (n = 14u; n >= 1u; --n) {
        p = 1.0 + p * (r / (double)n);
    }
    return fop_ldexp_pow2_f64(p, k);
}

/* Natural logarithm ln(x) via exponent extraction and atanh series. */
double ikc_fop_ln_f64(double x) {
    static const double LN2_HI = 0.69314718036912381649;
    static const double LN2_LO = 1.90821492927058770002e-10;
    static const double SQRT2  = 1.41421356237309504880;
    uint64_t ix = ikc_fop_f64_to_u64(x);
    uint64_t sign = ix >> 63;
    int32_t exp_raw = (int32_t)((ix >> 52) & 0x7FFu);
    uint64_t sig = ix & 0x000FFFFFFFFFFFFFULL;
    int32_t e;
    double m;
    double t;
    double t2;
    double sum;
    double term;
    uint32_t k;

    if (exp_raw == 0x7FF) {
        if (sig != 0u) {
            return fop_qnan_f64();
        }
        return (sign != 0u) ? fop_qnan_f64() : x;
    }
    if (exp_raw == 0 && sig == 0u) {
        return ikc_fop_u64_to_f64(0xFFF0000000000000ULL); /* -Inf */
    }
    if (sign != 0u) {
        return fop_qnan_f64();
    }

    if (exp_raw == 0) {
        e = -1022;
        while ((sig & 0x0010000000000000ULL) == 0u) {
            sig <<= 1;
            e -= 1;
        }
    } else {
        e = exp_raw - 1023;
        sig |= 0x0010000000000000ULL;
    }

    m = ikc_fop_u64_to_f64((1023ULL << 52) | (sig & 0x000FFFFFFFFFFFFFULL));
    if (m > SQRT2) {
        m *= 0.5;
        e += 1;
    }
    t = (m - 1.0) / (m + 1.0);
    t2 = t * t;
    /* sum = 2 * t * sum_{k=0..12} t^(2k) / (2k+1) */
    term = 1.0;
    sum = 1.0;
    for (k = 1u; k <= 12u; ++k) {
        term *= t2;
        sum += term / (double)(2u * k + 1u);
    }
    return ((double)e * LN2_HI) + ((double)e * LN2_LO + 2.0 * t * sum);
}

static void fop_sincos_reduced(double x, double *out_sin, double *out_cos) {
    /* Cody-Waite reduction modulo pi/2 for |x| < 1e9 (RoPE & unit angles). */
    static const double INV_PIO2 = 0.63661977236758134308;
    static const double PIO2_1   = 1.57079632673412561417;
    static const double PIO2_2   = 6.07710050630396597660e-11;
    static const double PIO2_3   = 2.02226624879595063154e-21;
    double qf;
    int64_t q;
    int quad;
    double r;
    double r2;
    double s;
    double c;

    if (!ikc_fop_is_finite_f64(x) || ikc_fop_fabs_f64(x) > 1.0e9) {
        *out_sin = fop_qnan_f64();
        *out_cos = fop_qnan_f64();
        return;
    }

    qf = fop_floor_f64(x * INV_PIO2 + 0.5);
    q = (int64_t)qf;
    r = ((x - qf * PIO2_1) - qf * PIO2_2) - qf * PIO2_3;
    r2 = r * r;

    /* sin(r) Taylor through r^17/17! */
    s = 1.0;
    s = 1.0 - r2 * s / (16.0 * 17.0);
    s = 1.0 - r2 * s / (14.0 * 15.0);
    s = 1.0 - r2 * s / (12.0 * 13.0);
    s = 1.0 - r2 * s / (10.0 * 11.0);
    s = 1.0 - r2 * s / (8.0 * 9.0);
    s = 1.0 - r2 * s / (6.0 * 7.0);
    s = 1.0 - r2 * s / (4.0 * 5.0);
    s = 1.0 - r2 * s / (2.0 * 3.0);
    s = r * s;

    /* cos(r) Taylor through r^16/16! */
    c = 1.0;
    c = 1.0 - r2 * c / (15.0 * 16.0);
    c = 1.0 - r2 * c / (13.0 * 14.0);
    c = 1.0 - r2 * c / (11.0 * 12.0);
    c = 1.0 - r2 * c / (9.0 * 10.0);
    c = 1.0 - r2 * c / (7.0 * 8.0);
    c = 1.0 - r2 * c / (5.0 * 6.0);
    c = 1.0 - r2 * c / (3.0 * 4.0);
    c = 1.0 - r2 * c / (1.0 * 2.0);

    quad = (int)(q & 3);
    switch (quad) {
        case 0: *out_sin =  s; *out_cos =  c; break;
        case 1: *out_sin =  c; *out_cos = -s; break;
        case 2: *out_sin = -s; *out_cos = -c; break;
        default:*out_sin = -c; *out_cos =  s; break;
    }
}

double ikc_fop_sin_f64(double x) {
    double s = 0.0;
    double c = 0.0;
    fop_sincos_reduced(x, &s, &c);
    return s;
}

double ikc_fop_cos_f64(double x) {
    double s = 0.0;
    double c = 0.0;
    fop_sincos_reduced(x, &s, &c);
    return c;
}

double ikc_fop_sigmoid_f64(double x) {
    if (!ikc_fop_is_finite_f64(x)) {
        return fop_qnan_f64();
    }
    if (x >= 40.0) {
        return 1.0;
    }
    if (x <= -745.0) {
        return 0.0;
    }
    if (x >= 0.0) {
        return 1.0 / (1.0 + ikc_fop_exp_f64(-x));
    }
    {
        double e = ikc_fop_exp_f64(x);
        return e / (1.0 + e);
    }
}

double ikc_fop_silu_f64(double x) {
    if (!ikc_fop_is_finite_f64(x)) {
        return fop_qnan_f64();
    }
    if (x >= 40.0) {
        return x;
    }
    if (x <= -745.0) {
        return 0.0;
    }
    return x * ikc_fop_sigmoid_f64(x);
}

/* =========================================================================
 * CRC32C (Castagnoli) & IEEE-754 Binary16 RNE Codec
 * ========================================================================= */

uint32_t ikc_fop_crc32c(uint32_t seed, const void *data, size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = ~seed;
    size_t i;
    int bit;
    if (data == NULL && bytes > 0u) {
        return 0u;
    }
    for (i = 0u; i < bytes; ++i) {
        crc ^= (uint32_t)p[i];
        for (bit = 0; bit < 8; ++bit) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

int ikc_fop_fp16_is_finite(uint16_t h) {
    return ((h & 0x7C00u) != 0x7C00u) ? 1 : 0;
}

double ikc_fop_fp16_to_f64(uint16_t h) {
    uint32_t sign = ((uint32_t)h >> 15) & 1u;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint64_t out_sign = ((uint64_t)sign) << 63;

    if (exp == 0u) {
        double val;
        if (mant == 0u) {
            return ikc_fop_u64_to_f64(out_sign);
        }
        /* Subnormal: mant * 2^-24 */
        val = (double)mant * ikc_fop_u64_to_f64(((uint64_t)(1023 - 24)) << 52);
        return (sign != 0u) ? -val : val;
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return ikc_fop_u64_to_f64(out_sign | 0x7FF0000000000000ULL);
        }
        return fop_qnan_f64();
    }
    {
        uint64_t out_exp = ((uint64_t)(exp - 15u + 1023u)) << 52;
        uint64_t out_mant = ((uint64_t)mant) << 42;
        return ikc_fop_u64_to_f64(out_sign | out_exp | out_mant);
    }
}

uint16_t ikc_fop_f32_to_fp16_rne(float f) {
    uint32_t u = ikc_fop_f32_to_u32(f);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;

    if (((u >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0u) {
            return (uint16_t)(sign | 0x7E00u);
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp <= 0) {
        uint32_t full;
        uint32_t shift;
        uint32_t rem;
        uint32_t half_way;
        uint16_t out;
        if (exp < -10) {
            return sign;
        }
        full = mant | 0x00800000u;
        shift = (uint32_t)(14 - exp);
        out = (uint16_t)(full >> shift);
        rem = full & ((1u << shift) - 1u);
        half_way = 1u << (shift - 1u);
        if (rem > half_way || (rem == half_way && (out & 1u) != 0u)) {
            out = (uint16_t)(out + 1u);
        }
        return (uint16_t)(sign | out);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    {
        uint32_t r_mant = mant >> 13;
        uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (r_mant & 1u) != 0u)) {
            r_mant += 1u;
            if (r_mant == 0x400u) {
                r_mant = 0u;
                exp += 1;
                if (exp >= 31) {
                    return (uint16_t)(sign | 0x7C00u);
                }
            }
        }
        return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)r_mant);
    }
}

/* =========================================================================
 * Comparison, Poison & Alignment Helpers
 * ========================================================================= */

int ikc_fop_is_aligned(const void *ptr, size_t align_bytes) {
#ifdef UINTPTR_MAX
    if (ptr == NULL || align_bytes == 0u || (align_bytes & (align_bytes - 1u)) != 0u) {
        return 0;
    }
    return (((uintptr_t)ptr) & (align_bytes - 1u)) == 0u ? 1 : 0;
#else
    (void)ptr;
    (void)align_bytes;
    return 1;
#endif
}

static uint64_t fop_ulp_diff_f32(float a, float b) {
    uint32_t ua = ikc_fop_f32_to_u32(a);
    uint32_t ub = ikc_fop_f32_to_u32(b);
    uint32_t oa = (ua & 0x80000000u) != 0u ? (~ua) : (ua | 0x80000000u);
    uint32_t ob = (ub & 0x80000000u) != 0u ? (~ub) : (ub | 0x80000000u);
    /* Handle -0.0 vs +0.0 distance = 0 */
    if ((ua & 0x7FFFFFFFu) == 0u && (ub & 0x7FFFFFFFu) == 0u) {
        return 0u;
    }
    return (oa >= ob) ? (uint64_t)(oa - ob) : (uint64_t)(ob - oa);
}

static uint64_t fop_ulp_diff_f64(double a, double b) {
    uint64_t ua = ikc_fop_f64_to_u64(a);
    uint64_t ub = ikc_fop_f64_to_u64(b);
    uint64_t oa = (ua & 0x8000000000000000ULL) != 0u ? (~ua) : (ua | 0x8000000000000000ULL);
    uint64_t ob = (ub & 0x8000000000000000ULL) != 0u ? (~ub) : (ub | 0x8000000000000000ULL);
    if ((ua & 0x7FFFFFFFFFFFFFFFULL) == 0u && (ub & 0x7FFFFFFFFFFFFFFFULL) == 0u) {
        return 0u;
    }
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

static double fop_compute_sqnr_db(double sum_ref2, double sum_err2) {
    static const double LN10 = 2.30258509299404568402;
    if (sum_err2 == 0.0) {
        return 300.0; /* exact zero error sentinel */
    }
    if (sum_ref2 == 0.0) {
        return -300.0;
    }
    return 10.0 * (ikc_fop_ln_f64(sum_ref2 / sum_err2) / LN10);
}

ikc_fop_status_t ikc_fop_compare_f64_vs_f64(const double *ref_f64,
                                            const double *cand_f64,
                                            size_t n,
                                            double max_abs_tol,
                                            double max_rel_rms_tol,
                                            ikc_fop_cmp_metrics_t *out_metrics) {
    size_t i;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double sum_err2 = 0.0;
    double sum_ref2 = 0.0;
    uint64_t max_ulp = 0u;
    size_t first_bad = SIZE_MAX;
    uint32_t bad_count = 0u;
    uint8_t bit_exact = 1u;
    double rms_err;
    double rms_ref;
    double rel_rms;
    int pass;

    if (ref_f64 == NULL || cand_f64 == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (n == 0u || !ikc_fop_is_finite_f64(max_abs_tol) || max_abs_tol < 0.0 ||
        !ikc_fop_is_finite_f64(max_rel_rms_tol) || max_rel_rms_tol < 0.0) {
        return IKC_FOP_ERR_INVALID_ARG;
    }

    for (i = 0u; i < n; ++i) {
        double r = ref_f64[i];
        double c = cand_f64[i];
        double diff;
        double rel;
        uint64_t ulp;
        if (!ikc_fop_is_finite_f64(r) || !ikc_fop_is_finite_f64(c)) {
            return IKC_FOP_ERR_NONFINITE;
        }
        if (ikc_fop_f64_to_u64(r) != ikc_fop_f64_to_u64(c)) {
            bit_exact = 0u;
        }
        diff = ikc_fop_fabs_f64(c - r);
        ulp = fop_ulp_diff_f64(r, c);
        if (ulp > max_ulp) {
            max_ulp = ulp;
        }
        if (diff > max_abs) {
            max_abs = diff;
        }
        if (diff > max_abs_tol) {
            if (first_bad == SIZE_MAX) {
                first_bad = i;
            }
            bad_count += 1u;
        }
        rel = (ikc_fop_fabs_f64(r) > 0.0) ? (diff / ikc_fop_fabs_f64(r)) : diff;
        if (rel > max_rel) {
            max_rel = rel;
        }
        sum_err2 = ikc_fop_mac_f64(sum_err2, diff, diff);
        sum_ref2 = ikc_fop_mac_f64(sum_ref2, r, r);
    }

    rms_err = ikc_fop_sqrt_f64(sum_err2 / (double)n);
    rms_ref = ikc_fop_sqrt_f64(sum_ref2 / (double)n);
    rel_rms = (rms_ref > 1.0e-30) ? (rms_err / rms_ref) : rms_err;
    pass = (bad_count == 0u && rel_rms <= max_rel_rms_tol) ? 1 : 0;

    if (out_metrics != NULL) {
        out_metrics->max_abs = max_abs;
        out_metrics->max_rel = max_rel;
        out_metrics->rms_err = rms_err;
        out_metrics->rms_ref = rms_ref;
        out_metrics->rel_rms = rel_rms;
        out_metrics->sqnr_db = fop_compute_sqnr_db(sum_ref2, sum_err2);
        out_metrics->max_ulp = max_ulp;
        out_metrics->first_bad_idx = first_bad;
        out_metrics->bad_count = bad_count;
        out_metrics->bit_exact = bit_exact;
        out_metrics->passed = (uint8_t)pass;
    }
    return pass ? IKC_FOP_OK : IKC_FOP_ERR_TOLERANCE;
}

ikc_fop_status_t ikc_fop_compare_exact_bit_f64(const double *ref_f64,
                                               const double *cand_f64,
                                               size_t n,
                                               ikc_fop_cmp_metrics_t *out_metrics) {
    ikc_fop_cmp_metrics_t m;
    ikc_fop_status_t st;
    fop_memzero(&m, sizeof(m));
    st = ikc_fop_compare_f64_vs_f64(ref_f64, cand_f64, n, 0.0, 0.0, &m);
    if (st != IKC_FOP_OK) {
        if (st == IKC_FOP_ERR_TOLERANCE && out_metrics != NULL) {
            *out_metrics = m;
        }
        return st;
    }
    if (m.bit_exact == 0u) {
        size_t i;
        m.passed = 0u;
        for (i = 0u; i < n; ++i) {
            if (ikc_fop_f64_to_u64(ref_f64[i]) != ikc_fop_f64_to_u64(cand_f64[i])) {
                m.first_bad_idx = i;
                m.bad_count += 1u;
            }
        }
        if (out_metrics != NULL) {
            *out_metrics = m;
        }
        return IKC_FOP_ERR_TOLERANCE;
    }
    if (out_metrics != NULL) {
        *out_metrics = m;
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_compare_f32_vs_f64(const double *ref_f64,
                                            const float *cand_f32,
                                            size_t n,
                                            uint64_t max_ulp_tol,
                                            double max_abs_tol,
                                            double max_rel_rms_tol,
                                            double min_sqnr_db,
                                            ikc_fop_cmp_metrics_t *out_metrics) {
    size_t i;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double sum_err2 = 0.0;
    double sum_ref2 = 0.0;
    uint64_t max_ulp = 0u;
    size_t first_bad = SIZE_MAX;
    uint32_t bad_count = 0u;
    uint8_t bit_exact = 1u;
    double rms_err;
    double rms_ref;
    double rel_rms;
    double sqnr_db;
    int pass;

    if (ref_f64 == NULL || cand_f32 == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (n == 0u || !ikc_fop_is_finite_f64(max_abs_tol) || max_abs_tol < 0.0 ||
        !ikc_fop_is_finite_f64(max_rel_rms_tol) || max_rel_rms_tol < 0.0 ||
        !ikc_fop_is_finite_f64(min_sqnr_db)) {
        return IKC_FOP_ERR_INVALID_ARG;
    }

    for (i = 0u; i < n; ++i) {
        double r = ref_f64[i];
        float rf = (float)r;
        float cf = cand_f32[i];
        double c = (double)cf;
        double diff;
        double rel;
        uint64_t ulp;
        if (!ikc_fop_is_finite_f64(r) || !ikc_fop_is_finite_f32(cf)) {
            return IKC_FOP_ERR_NONFINITE;
        }
        ulp = fop_ulp_diff_f32(rf, cf);
        if (ikc_fop_f32_to_u32(rf) != ikc_fop_f32_to_u32(cf)) {
            bit_exact = 0u;
        }
        if (ulp > max_ulp) {
            max_ulp = ulp;
        }
        diff = ikc_fop_fabs_f64(c - r);
        if (diff > max_abs) {
            max_abs = diff;
        }
        if (ulp > max_ulp_tol || diff > max_abs_tol) {
            if (first_bad == SIZE_MAX) {
                first_bad = i;
            }
            bad_count += 1u;
        }
        rel = (ikc_fop_fabs_f64(r) > 0.0) ? (diff / ikc_fop_fabs_f64(r)) : diff;
        if (rel > max_rel) {
            max_rel = rel;
        }
        sum_err2 = ikc_fop_mac_f64(sum_err2, diff, diff);
        sum_ref2 = ikc_fop_mac_f64(sum_ref2, r, r);
    }

    rms_err = ikc_fop_sqrt_f64(sum_err2 / (double)n);
    rms_ref = ikc_fop_sqrt_f64(sum_ref2 / (double)n);
    rel_rms = (rms_ref > 1.0e-30) ? (rms_err / rms_ref) : rms_err;
    sqnr_db = fop_compute_sqnr_db(sum_ref2, sum_err2);
    pass = (bad_count == 0u && rel_rms <= max_rel_rms_tol &&
            (rms_ref <= 1.0e-12 || sqnr_db >= min_sqnr_db)) ? 1 : 0;

    if (out_metrics != NULL) {
        out_metrics->max_abs = max_abs;
        out_metrics->max_rel = max_rel;
        out_metrics->rms_err = rms_err;
        out_metrics->rms_ref = rms_ref;
        out_metrics->rel_rms = rel_rms;
        out_metrics->sqnr_db = sqnr_db;
        out_metrics->max_ulp = max_ulp;
        out_metrics->first_bad_idx = first_bad;
        out_metrics->bad_count = bad_count;
        out_metrics->bit_exact = bit_exact;
        out_metrics->passed = (uint8_t)pass;
    }
    return pass ? IKC_FOP_OK : IKC_FOP_ERR_TOLERANCE;
}

void ikc_fop_poison_fill_u32(void *buf, size_t bytes, uint32_t sentinel_u32) {
    uint8_t *p = (uint8_t *)buf;
    uint8_t s[4];
    size_t i;
    if (buf == NULL || bytes == 0u) {
        return;
    }
    s[0] = (uint8_t)(sentinel_u32 & 0xFFu);
    s[1] = (uint8_t)((sentinel_u32 >> 8) & 0xFFu);
    s[2] = (uint8_t)((sentinel_u32 >> 16) & 0xFFu);
    s[3] = (uint8_t)((sentinel_u32 >> 24) & 0xFFu);
    for (i = 0u; i < bytes; ++i) {
        p[i] = s[i & 3u];
    }
}

ikc_fop_status_t ikc_fop_poison_check_words(const uint32_t *words,
                                            size_t count,
                                            uint32_t sentinel_u32,
                                            size_t *out_corrupted_idx) {
    size_t i;
    if (words == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    for (i = 0u; i < count; ++i) {
        if (words[i] != sentinel_u32) {
            if (out_corrupted_idx != NULL) {
                *out_corrupted_idx = i;
            }
            return IKC_FOP_ERR_POISON_LEAK;
        }
    }
    return IKC_FOP_OK;
}

/* =========================================================================
 * Little-Endian Wire Helpers & .ikcvec v2 Container
 * ========================================================================= */

uint32_t ikc_fop_rd_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

int32_t ikc_fop_rd_i32_le(const uint8_t *p) {
    uint32_t u = ikc_fop_rd_u32_le(p);
    union {
        uint32_t u;
        int32_t i;
    } cvt;
    cvt.u = u;
    return cvt.i;
}

uint64_t ikc_fop_rd_u64_le(const uint8_t *p) {
    return ((uint64_t)ikc_fop_rd_u32_le(p)) |
           (((uint64_t)ikc_fop_rd_u32_le(p + 4u)) << 32);
}

float ikc_fop_rd_f32_le(const uint8_t *p) {
    return ikc_fop_u32_to_f32(ikc_fop_rd_u32_le(p));
}

double ikc_fop_rd_f64_le(const uint8_t *p) {
    return ikc_fop_u64_to_f64(ikc_fop_rd_u64_le(p));
}

void ikc_fop_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

void ikc_fop_wr_i32_le(uint8_t *p, int32_t v) {
    union {
        int32_t i;
        uint32_t u;
    } cvt;
    cvt.i = v;
    ikc_fop_wr_u32_le(p, cvt.u);
}

void ikc_fop_wr_u64_le(uint8_t *p, uint64_t v) {
    ikc_fop_wr_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    ikc_fop_wr_u32_le(p + 4u, (uint32_t)(v >> 32));
}

void ikc_fop_wr_f32_le(uint8_t *p, float v) {
    ikc_fop_wr_u32_le(p, ikc_fop_f32_to_u32(v));
}

void ikc_fop_wr_f64_le(uint8_t *p, double v) {
    ikc_fop_wr_u64_le(p, ikc_fop_f64_to_u64(v));
}

ikc_fop_status_t ikc_fop_vec_encode_hdr(const ikc_fop_vec_hdr_t *hdr,
                                        uint8_t out64[IKC_FOP_VEC_HDR_BYTES]) {
    static const char magic[8] = { 'I', 'K', 'C', 'V', 'E', 'C', '2', '\0' };
    uint32_t crc;
    size_t i;
    if (hdr == NULL || out64 == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    for (i = 0u; i < 8u; ++i) {
        out64[i] = (uint8_t)magic[i];
    }
    ikc_fop_wr_u32_le(out64 + 8u, IKC_FOP_VEC_VERSION);
    ikc_fop_wr_u32_le(out64 + 12u, IKC_FOP_VEC_ENDIAN_TAG);
    ikc_fop_wr_u32_le(out64 + 16u, hdr->pack_id);
    ikc_fop_wr_u32_le(out64 + 20u, hdr->num_cases);
    ikc_fop_wr_u32_le(out64 + 24u, hdr->flags);
    ikc_fop_wr_u32_le(out64 + 28u, 0u);
    ikc_fop_wr_u64_le(out64 + 32u, hdr->payload_bytes);
    ikc_fop_wr_u64_le(out64 + 40u, hdr->toc_offset);
    fop_memzero(out64 + 48u, 16u);
    crc = ikc_fop_crc32c(0u, out64, IKC_FOP_VEC_HDR_BYTES);
    ikc_fop_wr_u32_le(out64 + 28u, crc);
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_vec_encode_case(const ikc_fop_vec_case_t *entry,
                                         uint8_t out64[IKC_FOP_VEC_CASE_BYTES]) {
    if (entry == NULL || out64 == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    ikc_fop_wr_u32_le(out64 + 0u, entry->case_id);
    ikc_fop_wr_u32_le(out64 + 4u, entry->op);
    ikc_fop_wr_i32_le(out64 + 8u, entry->expected_status);
    ikc_fop_wr_u32_le(out64 + 12u, entry->shape_flags);
    ikc_fop_wr_u64_le(out64 + 16u, entry->desc_offset);
    ikc_fop_wr_u64_le(out64 + 24u, entry->input_offset);
    ikc_fop_wr_u64_le(out64 + 32u, entry->input_bytes);
    ikc_fop_wr_u64_le(out64 + 40u, entry->golden_f64_offset);
    ikc_fop_wr_u64_le(out64 + 48u, entry->golden_f64_bytes);
    ikc_fop_wr_u32_le(out64 + 56u, entry->golden_crc32c);
    ikc_fop_wr_u32_le(out64 + 60u, 0u);
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_vec_parse_hdr(const uint8_t *blob,
                                       size_t blob_bytes,
                                       uint32_t expected_pack_id,
                                       ikc_fop_vec_hdr_t *out_hdr) {
    static const uint8_t magic[8] = { 'I', 'K', 'C', 'V', 'E', 'C', '2', 0u };
    uint8_t tmp[IKC_FOP_VEC_HDR_BYTES];
    ikc_fop_vec_hdr_t h;
    uint32_t got_crc;
    uint32_t calc_crc;
    uint64_t toc_bytes;
    uint64_t toc_end;
    size_t i;

    if (blob == NULL || out_hdr == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (blob_bytes < IKC_FOP_VEC_HDR_BYTES) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    for (i = 0u; i < 8u; ++i) {
        if (blob[i] != magic[i]) {
            return IKC_FOP_ERR_BAD_MAGIC;
        }
    }
    fop_memzero(&h, sizeof(h));
    for (i = 0u; i < 8u; ++i) {
        h.magic[i] = (char)blob[i];
    }
    h.version = ikc_fop_rd_u32_le(blob + 8u);
    if (h.version != IKC_FOP_VEC_VERSION) {
        return IKC_FOP_ERR_BAD_VERSION;
    }
    h.endian_tag = ikc_fop_rd_u32_le(blob + 12u);
    if (h.endian_tag != IKC_FOP_VEC_ENDIAN_TAG) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    h.pack_id = ikc_fop_rd_u32_le(blob + 16u);
    if (expected_pack_id != 0u && h.pack_id != expected_pack_id) {
        return IKC_FOP_ERR_BAD_DTYPE;
    }
    h.num_cases = ikc_fop_rd_u32_le(blob + 20u);
    h.flags = ikc_fop_rd_u32_le(blob + 24u);
    got_crc = ikc_fop_rd_u32_le(blob + 28u);
    h.header_crc32c = got_crc;
    h.payload_bytes = ikc_fop_rd_u64_le(blob + 32u);
    h.toc_offset = ikc_fop_rd_u64_le(blob + 40u);
    for (i = 0u; i < 16u; ++i) {
        h.reserved[i] = blob[48u + i];
        if (h.reserved[i] != 0u) {
            return IKC_FOP_ERR_INVALID_ARG;
        }
    }

    fop_memcopy(tmp, blob, IKC_FOP_VEC_HDR_BYTES);
    ikc_fop_wr_u32_le(tmp + 28u, 0u);
    calc_crc = ikc_fop_crc32c(0u, tmp, IKC_FOP_VEC_HDR_BYTES);
    if (calc_crc != got_crc) {
        return IKC_FOP_ERR_CRC_MISMATCH;
    }
    if (h.payload_bytes != (uint64_t)(blob_bytes - IKC_FOP_VEC_HDR_BYTES)) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (h.toc_offset < IKC_FOP_VEC_HDR_BYTES || (h.toc_offset % 8u) != 0u) {
        return IKC_FOP_ERR_BAD_ALIGN;
    }
    toc_bytes = (uint64_t)h.num_cases * (uint64_t)IKC_FOP_VEC_CASE_BYTES;
    if (!fop_add_u64(h.toc_offset, toc_bytes, &toc_end) || toc_end > (uint64_t)blob_bytes) {
        return IKC_FOP_ERR_OOB_INDEX;
    }
    *out_hdr = h;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_vec_get_case(const uint8_t *blob,
                                      size_t blob_bytes,
                                      const ikc_fop_vec_hdr_t *hdr,
                                      uint32_t case_index,
                                      ikc_fop_vec_case_t *out_case) {
    uint64_t entry_off;
    uint64_t entry_end;
    uint64_t inp_end;
    uint64_t gld_end;
    const uint8_t *p;
    ikc_fop_vec_case_t c;

    if (blob == NULL || hdr == NULL || out_case == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (case_index >= hdr->num_cases) {
        return IKC_FOP_ERR_OOB_INDEX;
    }
    entry_off = hdr->toc_offset + (uint64_t)case_index * (uint64_t)IKC_FOP_VEC_CASE_BYTES;
    if (!fop_add_u64(entry_off, IKC_FOP_VEC_CASE_BYTES, &entry_end) ||
        entry_end > (uint64_t)blob_bytes) {
        return IKC_FOP_ERR_OOB_INDEX;
    }
    p = blob + (size_t)entry_off;
    c.case_id = ikc_fop_rd_u32_le(p + 0u);
    c.op = ikc_fop_rd_u32_le(p + 4u);
    c.expected_status = ikc_fop_rd_i32_le(p + 8u);
    c.shape_flags = ikc_fop_rd_u32_le(p + 12u);
    c.desc_offset = ikc_fop_rd_u64_le(p + 16u);
    c.input_offset = ikc_fop_rd_u64_le(p + 24u);
    c.input_bytes = ikc_fop_rd_u64_le(p + 32u);
    c.golden_f64_offset = ikc_fop_rd_u64_le(p + 40u);
    c.golden_f64_bytes = ikc_fop_rd_u64_le(p + 48u);
    c.golden_crc32c = ikc_fop_rd_u32_le(p + 56u);
    c.reserved = ikc_fop_rd_u32_le(p + 60u);
    if (c.reserved != 0u) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (c.desc_offset < IKC_FOP_VEC_HDR_BYTES || c.desc_offset > (uint64_t)blob_bytes) {
        return IKC_FOP_ERR_OOB_INDEX;
    }
    if (!fop_add_u64(c.input_offset, c.input_bytes, &inp_end) ||
        inp_end > (uint64_t)blob_bytes || c.input_offset < IKC_FOP_VEC_HDR_BYTES) {
        return IKC_FOP_ERR_OOB_INDEX;
    }
    if (!fop_add_u64(c.golden_f64_offset, c.golden_f64_bytes, &gld_end) ||
        gld_end > (uint64_t)blob_bytes || c.golden_f64_offset < IKC_FOP_VEC_HDR_BYTES) {
        return IKC_FOP_ERR_OOB_INDEX;
    }
    if (c.golden_f64_bytes > 0u) {
        uint32_t g_crc = ikc_fop_crc32c(0u, blob + (size_t)c.golden_f64_offset,
                                        (size_t)c.golden_f64_bytes);
        if (g_crc != c.golden_crc32c) {
            return IKC_FOP_ERR_CRC_MISMATCH;
        }
    }
    *out_case = c;
    return IKC_FOP_OK;
}

/* =========================================================================
 * Operator 1: IKC-GDN (Gated DeltaNet)
 * ========================================================================= */

static uint32_t fop_gdn_map_v_to_k(uint32_t hv, uint32_t hk_count,
                                   uint32_t hv_count, uint8_t v_head_tiled) {
    uint32_t g = hv_count / hk_count;
    return (v_head_tiled != 0u) ? (hv % hk_count) : (hv / g);
}

ikc_fop_status_t ikc_fop_gdn_validate(const ikc_fop_gdn_params_t *p) {
    if (p == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (p->seq_len == 0u || p->num_k_heads == 0u || p->num_v_heads == 0u ||
        p->head_dim_k == 0u || p->head_dim_v == 0u || p->chunk_size == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (p->num_v_heads < p->num_k_heads || (p->num_v_heads % p->num_k_heads) != 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (p->conv_kernel > 8u || p->chunk_size > 256u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!ikc_fop_is_finite_f64(p->eps) || p->eps <= 0.0) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (p->v_head_tiled > 1u || p->use_raw_gates > 1u ||
        p->apply_q_scale > 1u || p->reserved != 0u) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gdn_wy_scratch_bytes(const ikc_fop_gdn_params_t *p,
                                              size_t *out_bytes) {
    ikc_fop_status_t st = ikc_fop_gdn_validate(p);
    size_t c;
    size_t c_sq;
    size_t c_dk;
    size_t c_dv;
    size_t total = 0u;
    size_t tmp;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (out_bytes == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    c = (size_t)p->chunk_size;
    if (!fop_mul_size(c, c, &c_sq) ||
        !fop_mul_size(c, (size_t)p->head_dim_k, &c_dk) ||
        !fop_mul_size(c, (size_t)p->head_dim_v, &c_dv)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    /* Arrays: q_c(c*dk), k_c(c*dk), v_c(c*dv), beta_c(c), gamma_c(c),
     * t_mat(c*c), u_mat(c*dv), w_mat(c*dk), h_mat(c*dv), rhs_c(c) + align pad. */
    if (!fop_add_size(total, c_dk, &total) ||
        !fop_add_size(total, c_dk, &total) ||
        !fop_add_size(total, c_dv, &total) ||
        !fop_add_size(total, c, &total) ||
        !fop_add_size(total, c, &total) ||
        !fop_add_size(total, c_sq, &total) ||
        !fop_add_size(total, c_dv, &total) ||
        !fop_add_size(total, c_dk, &total) ||
        !fop_add_size(total, c_dv, &total) ||
        !fop_add_size(total, c_dv, &total) ||
        !fop_mul_size(total, sizeof(double), &tmp) ||
        !fop_add_size(tmp, 64u, &total)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    *out_bytes = total;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gdn_tree_scratch_bytes(const ikc_fop_gdn_params_t *p,
                                                uint32_t tree_nodes,
                                                size_t *out_bytes) {
    ikc_fop_status_t st = ikc_fop_gdn_validate(p);
    size_t s_elems;
    size_t c_elems;
    size_t v_elems;
    size_t per_node_elems;
    size_t all_nodes_elems;
    size_t total;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (out_bytes == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (tree_nodes == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!fop_mul_size((size_t)p->num_v_heads, (size_t)p->head_dim_k, &s_elems) ||
        !fop_mul_size(s_elems, (size_t)p->head_dim_v, &s_elems)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (!fop_mul_size((size_t)p->num_v_heads, (size_t)p->head_dim_v, &v_elems)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    c_elems = 0u;
    if (p->conv_kernel > 1u) {
        if (!fop_mul_size(v_elems, (size_t)(p->conv_kernel - 1u), &c_elems)) {
            return IKC_FOP_ERR_OVERFLOW;
        }
    }
    if (!fop_add_size(s_elems, c_elems, &per_node_elems) ||
        !fop_mul_size(per_node_elems, (size_t)tree_nodes, &all_nodes_elems) ||
        !fop_add_size(all_nodes_elems, v_elems, &all_nodes_elems) ||
        !fop_mul_size(all_nodes_elems, sizeof(double), &total) ||
        !fop_add_size(total, 64u, &total)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    *out_bytes = total;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gdn_conv1d_silu_f64(uint32_t seq_len,
                                             uint32_t channels,
                                             uint32_t conv_kernel,
                                             const double *x,
                                             const double *conv_w,
                                             const double *conv_bias_opt,
                                             double *io_conv_state,
                                             double *out) {
    size_t x_elems;
    size_t w_elems;
    size_t st_elems = 0u;
    uint32_t t;
    uint32_t c;
    uint32_t kk;

    if (x == NULL || conv_w == NULL || out == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (seq_len == 0u || channels == 0u || conv_kernel == 0u || conv_kernel > 8u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (conv_kernel > 1u && io_conv_state == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (!fop_mul_size((size_t)seq_len, (size_t)channels, &x_elems) ||
        !fop_mul_size((size_t)channels, (size_t)conv_kernel, &w_elems)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (conv_kernel > 1u) {
        if (!fop_mul_size((size_t)channels, (size_t)(conv_kernel - 1u), &st_elems)) {
            return IKC_FOP_ERR_OVERFLOW;
        }
        if (!fop_check_finite_f64_arr(io_conv_state, st_elems)) {
            return IKC_FOP_ERR_NONFINITE;
        }
    }
    if (fop_ranges_overlap(x, x_elems * sizeof(double), out, x_elems * sizeof(double))) {
        return IKC_FOP_ERR_ALIASING;
    }
    if (!fop_check_finite_f64_arr(x, x_elems) ||
        !fop_check_finite_f64_arr(conv_w, w_elems) ||
        (conv_bias_opt != NULL && !fop_check_finite_f64_arr(conv_bias_opt, (size_t)channels))) {
        return IKC_FOP_ERR_NONFINITE;
    }

    for (t = 0u; t < seq_len; ++t) {
        for (c = 0u; c < channels; ++c) {
            double acc = (conv_bias_opt != NULL) ? conv_bias_opt[c] : 0.0;
            const double *w_row = conv_w + (size_t)c * (size_t)conv_kernel;
            double *st_row = (conv_kernel > 1u) ? (io_conv_state + (size_t)c * (size_t)(conv_kernel - 1u)) : NULL;
            double x_cur = x[(size_t)t * (size_t)channels + (size_t)c];
            double y;
            for (kk = 0u; kk + 1u < conv_kernel; ++kk) {
                acc = ikc_fop_mac_f64(acc, st_row[kk], w_row[kk]);
            }
            acc = ikc_fop_mac_f64(acc, x_cur, w_row[conv_kernel - 1u]);
            y = ikc_fop_silu_f64(acc);
            if (!ikc_fop_is_finite_f64(y)) {
                return IKC_FOP_ERR_NONFINITE;
            }
            out[(size_t)t * (size_t)channels + (size_t)c] = y;
            if (conv_kernel > 1u) {
                for (kk = 0u; kk + 2u < conv_kernel; ++kk) {
                    st_row[kk] = st_row[kk + 1u];
                }
                st_row[conv_kernel - 2u] = x_cur;
            }
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gdn_permute_v_heads_f64(uint32_t num_k_heads,
                                                 uint32_t num_v_heads,
                                                 uint32_t block_dim,
                                                 uint8_t require_block_128,
                                                 uint8_t to_tiled,
                                                 const double *in,
                                                 double *out) {
    uint32_t group;
    size_t elems;
    uint32_t hk;
    uint32_t g;
    uint32_t d;

    if (in == NULL || out == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (num_k_heads == 0u || num_v_heads == 0u || block_dim == 0u ||
        num_v_heads < num_k_heads || (num_v_heads % num_k_heads) != 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (require_block_128 > 1u || to_tiled > 1u) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (require_block_128 != 0u && block_dim != IKC_FOP_GDN_VHEAD_BLOCK) {
        return IKC_FOP_ERR_BAD_ALIGN;
    }
    if (!fop_mul_size((size_t)num_v_heads, (size_t)block_dim, &elems)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (fop_ranges_overlap(in, elems * sizeof(double), out, elems * sizeof(double))) {
        return IKC_FOP_ERR_ALIASING;
    }
    if (!fop_check_finite_f64_arr(in, elems)) {
        return IKC_FOP_ERR_NONFINITE;
    }

    group = num_v_heads / num_k_heads;
    for (hk = 0u; hk < num_k_heads; ++hk) {
        for (g = 0u; g < group; ++g) {
            uint32_t hv_grouped = hk * group + g;
            uint32_t hv_tiled = g * num_k_heads + hk;
            uint32_t src_hv = (to_tiled != 0u) ? hv_grouped : hv_tiled;
            uint32_t dst_hv = (to_tiled != 0u) ? hv_tiled : hv_grouped;
            const double *src = in + (size_t)src_hv * (size_t)block_dim;
            double *dst = out + (size_t)dst_hv * (size_t)block_dim;
            for (d = 0u; d < block_dim; ++d) {
                dst[d] = src[d];
            }
        }
    }
    return IKC_FOP_OK;
}

static ikc_fop_status_t fop_gdn_resolve_gates(const ikc_fop_gdn_params_t *p,
                                              double g_raw,
                                              double b_raw,
                                              double *out_alpha,
                                              double *out_beta) {
    double alpha;
    double beta;
    if (!ikc_fop_is_finite_f64(g_raw) || !ikc_fop_is_finite_f64(b_raw)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    if (p->use_raw_gates != 0u) {
        if (g_raw > 0.0) {
            return IKC_FOP_ERR_INVALID_ARG;
        }
        alpha = ikc_fop_exp_f64(g_raw);
        beta = ikc_fop_sigmoid_f64(b_raw);
    } else {
        if (g_raw <= 0.0 || g_raw > 1.0 || b_raw < 0.0 || b_raw > 1.0) {
            return IKC_FOP_ERR_INVALID_ARG;
        }
        alpha = g_raw;
        beta = b_raw;
    }
    if (!ikc_fop_is_finite_f64(alpha) || !ikc_fop_is_finite_f64(beta)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    *out_alpha = alpha;
    *out_beta = beta;
    return IKC_FOP_OK;
}

static void fop_gdn_l2_norm_copy(const double *src, uint32_t dim,
                                 double eps, double extra_scale, double *dst) {
    double ss = 0.0;
    double inv;
    uint32_t i;
    for (i = 0u; i < dim; ++i) {
        ss = ikc_fop_mac_f64(ss, src[i], src[i]);
    }
    inv = extra_scale / ikc_fop_sqrt_f64(ss + eps);
    for (i = 0u; i < dim; ++i) {
        dst[i] = src[i] * inv;
    }
}

static ikc_fop_status_t fop_gdn_validate_arrays(const ikc_fop_gdn_params_t *p,
                                                const double *q,
                                                const double *k,
                                                const double *v,
                                                const double *g_in,
                                                const double *beta_in,
                                                const double *s_state,
                                                const double *out_f64) {
    size_t q_elems;
    size_t v_elems;
    size_t g_elems;
    size_t s_elems;
    size_t i;

    if (q == NULL || k == NULL || v == NULL || g_in == NULL ||
        beta_in == NULL || s_state == NULL || out_f64 == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (!fop_mul_size((size_t)p->seq_len, (size_t)p->num_k_heads, &q_elems) ||
        !fop_mul_size(q_elems, (size_t)p->head_dim_k, &q_elems) ||
        !fop_mul_size((size_t)p->seq_len, (size_t)p->num_v_heads, &v_elems) ||
        !fop_mul_size(v_elems, (size_t)p->head_dim_v, &v_elems) ||
        !fop_mul_size((size_t)p->seq_len, (size_t)p->num_v_heads, &g_elems) ||
        !fop_mul_size((size_t)p->num_v_heads, (size_t)p->head_dim_k, &s_elems) ||
        !fop_mul_size(s_elems, (size_t)p->head_dim_v, &s_elems)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (fop_ranges_overlap(s_state, s_elems * sizeof(double), out_f64, v_elems * sizeof(double))) {
        return IKC_FOP_ERR_ALIASING;
    }
    if (!fop_check_finite_f64_arr(q, q_elems) ||
        !fop_check_finite_f64_arr(k, q_elems) ||
        !fop_check_finite_f64_arr(v, v_elems) ||
        !fop_check_finite_f64_arr(s_state, s_elems)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    for (i = 0u; i < g_elems; ++i) {
        double a;
        double b;
        ikc_fop_status_t st = fop_gdn_resolve_gates(p, g_in[i], beta_in[i], &a, &b);
        if (st != IKC_FOP_OK) {
            return st;
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gdn_sequential_f64(const ikc_fop_gdn_params_t *p,
                                            const double *q,
                                            const double *k,
                                            const double *v,
                                            const double *g_in,
                                            const double *beta_in,
                                            double *io_s_state,
                                            double *out_f64) {
    ikc_fop_status_t st = ikc_fop_gdn_validate(p);
    double q_scale;
    uint32_t t;
    uint32_t hv;
    uint32_t dk;
    uint32_t dv;
    size_t dk_sz;
    size_t dv_sz;

    if (st != IKC_FOP_OK) {
        return st;
    }
    st = fop_gdn_validate_arrays(p, q, k, v, g_in, beta_in, io_s_state, out_f64);
    if (st != IKC_FOP_OK) {
        return st;
    }
    q_scale = (p->apply_q_scale != 0u) ? (1.0 / ikc_fop_sqrt_f64((double)p->head_dim_k)) : 1.0;
    dk_sz = (size_t)p->head_dim_k;
    dv_sz = (size_t)p->head_dim_v;

    for (t = 0u; t < p->seq_len; ++t) {
        for (hv = 0u; hv < p->num_v_heads; ++hv) {
            uint32_t hk = fop_gdn_map_v_to_k(hv, p->num_k_heads, p->num_v_heads, p->v_head_tiled);
            const double *q_raw = q + (((size_t)t * (size_t)p->num_k_heads + (size_t)hk) * dk_sz);
            const double *k_raw = k + (((size_t)t * (size_t)p->num_k_heads + (size_t)hk) * dk_sz);
            const double *v_raw = v + (((size_t)t * (size_t)p->num_v_heads + (size_t)hv) * dv_sz);
            double *s_mat = io_s_state + ((size_t)hv * dk_sz * dv_sz);
            double *o_row = out_f64 + (((size_t)t * (size_t)p->num_v_heads + (size_t)hv) * dv_sz);
            double alpha = 0.0;
            double beta = 0.0;
            double q_ss = 0.0;
            double k_ss = 0.0;
            double q_inv;
            double k_inv;

            (void)fop_gdn_resolve_gates(p,
                                        g_in[(size_t)t * (size_t)p->num_v_heads + (size_t)hv],
                                        beta_in[(size_t)t * (size_t)p->num_v_heads + (size_t)hv],
                                        &alpha, &beta);
            for (dk = 0u; dk < p->head_dim_k; ++dk) {
                q_ss = ikc_fop_mac_f64(q_ss, q_raw[dk], q_raw[dk]);
                k_ss = ikc_fop_mac_f64(k_ss, k_raw[dk], k_raw[dk]);
            }
            q_inv = q_scale / ikc_fop_sqrt_f64(q_ss + p->eps);
            k_inv = 1.0 / ikc_fop_sqrt_f64(k_ss + p->eps);

            for (dv = 0u; dv < p->head_dim_v; ++dv) {
                double pred = 0.0;
                double delta;
                double o_val = 0.0;
                for (dk = 0u; dk < p->head_dim_k; ++dk) {
                    size_t idx = (size_t)dk * dv_sz + (size_t)dv;
                    double s_dec = alpha * s_mat[idx];
                    s_mat[idx] = s_dec;
                    pred = ikc_fop_mac_f64(pred, s_dec, k_raw[dk] * k_inv);
                }
                delta = beta * (v_raw[dv] - pred);
                for (dk = 0u; dk < p->head_dim_k; ++dk) {
                    size_t idx = (size_t)dk * dv_sz + (size_t)dv;
                    double s_new = ikc_fop_mac_f64(s_mat[idx], k_raw[dk] * k_inv, delta);
                    s_mat[idx] = s_new;
                    o_val = ikc_fop_mac_f64(o_val, s_new, q_raw[dk] * q_inv);
                }
                o_row[dv] = o_val;
            }
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gdn_chunk_wy_f64(const ikc_fop_gdn_params_t *p,
                                          const double *q,
                                          const double *k,
                                          const double *v,
                                          const double *g_in,
                                          const double *beta_in,
                                          double *io_s_state,
                                          double *out_f64,
                                          void *scratch,
                                          size_t scratch_bytes) {
    ikc_fop_status_t st = ikc_fop_gdn_validate(p);
    size_t need_bytes = 0u;
    double *base;
    size_t c_max;
    size_t dk_sz;
    size_t dv_sz;
    double *q_c;
    double *k_c;
    double *v_c;
    double *beta_c;
    double *gamma_c;
    double *t_mat;
    double *u_mat;
    double *w_mat;
    double *h_mat;
    double *s_proj;
    double q_scale;
    uint32_t hv;

    if (st != IKC_FOP_OK) {
        return st;
    }
    st = fop_gdn_validate_arrays(p, q, k, v, g_in, beta_in, io_s_state, out_f64);
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (scratch == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    st = ikc_fop_gdn_wy_scratch_bytes(p, &need_bytes);
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (scratch_bytes < need_bytes) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    {
        uint8_t *raw = (uint8_t *)scratch;
        size_t pad = 0u;
#ifdef UINTPTR_MAX
        uintptr_t addr = (uintptr_t)raw;
        size_t mis = (size_t)(addr & 7u);
        if (mis != 0u) {
            pad = 8u - mis;
        }
#endif
        base = (double *)(raw + pad);
    }

    c_max = (size_t)p->chunk_size;
    dk_sz = (size_t)p->head_dim_k;
    dv_sz = (size_t)p->head_dim_v;
    q_c     = base;
    k_c     = q_c + c_max * dk_sz;
    v_c     = k_c + c_max * dk_sz;
    beta_c  = v_c + c_max * dv_sz;
    gamma_c = beta_c + c_max;
    t_mat   = gamma_c + c_max;
    u_mat   = t_mat + c_max * c_max;
    w_mat   = u_mat + c_max * dv_sz;
    h_mat   = w_mat + c_max * dk_sz;
    s_proj  = h_mat + c_max * dv_sz;

    q_scale = (p->apply_q_scale != 0u) ? (1.0 / ikc_fop_sqrt_f64((double)p->head_dim_k)) : 1.0;

    for (hv = 0u; hv < p->num_v_heads; ++hv) {
        uint32_t hk = fop_gdn_map_v_to_k(hv, p->num_k_heads, p->num_v_heads, p->v_head_tiled);
        double *s_mat = io_s_state + ((size_t)hv * dk_sz * dv_sz);
        uint32_t start = 0u;

        while (start < p->seq_len) {
            uint32_t clen = p->seq_len - start;
            uint32_t i;
            uint32_t j;
            uint32_t l;
            uint32_t dk;
            uint32_t dv;
            double cum_g = 0.0;
            double g_last;

            if (clen > p->chunk_size) {
                clen = p->chunk_size;
            }

            /* 1. Load normalized chunk Q, K, V and log-decay prefix sums gamma_c */
            for (i = 0u; i < clen; ++i) {
                uint32_t tok = start + i;
                double alpha = 0.0;
                double beta = 0.0;
                const double *q_raw = q + (((size_t)tok * (size_t)p->num_k_heads + (size_t)hk) * dk_sz);
                const double *k_raw = k + (((size_t)tok * (size_t)p->num_k_heads + (size_t)hk) * dk_sz);
                const double *v_raw = v + (((size_t)tok * (size_t)p->num_v_heads + (size_t)hv) * dv_sz);
                double g_val = g_in[(size_t)tok * (size_t)p->num_v_heads + (size_t)hv];
                double b_val = beta_in[(size_t)tok * (size_t)p->num_v_heads + (size_t)hv];
                double log_a;

                (void)fop_gdn_resolve_gates(p, g_val, b_val, &alpha, &beta);
                log_a = (p->use_raw_gates != 0u) ? g_val : ikc_fop_ln_f64(alpha);
                cum_g += log_a;
                gamma_c[i] = cum_g;
                beta_c[i] = beta;
                fop_gdn_l2_norm_copy(q_raw, p->head_dim_k, p->eps, q_scale, q_c + (size_t)i * dk_sz);
                fop_gdn_l2_norm_copy(k_raw, p->head_dim_k, p->eps, 1.0, k_c + (size_t)i * dk_sz);
                for (dv = 0u; dv < p->head_dim_v; ++dv) {
                    v_c[(size_t)i * dv_sz + (size_t)dv] = v_raw[dv];
                }
            }

            /* 2. Build unit lower-triangular inverse T = (I + M)^(-1) via forward subst.
             *    M[i, j] = beta[i] * exp(gamma[i] - gamma[j]) * dot(k[i], k[j]) for i > j. */
            for (i = 0u; i < clen; ++i) {
                for (j = 0u; j < clen; ++j) {
                    t_mat[(size_t)i * c_max + (size_t)j] = (i == j) ? 1.0 : 0.0;
                }
            }
            for (i = 1u; i < clen; ++i) {
                for (j = 0u; j < i; ++j) {
                    double kk = 0.0;
                    double m_ij;
                    for (dk = 0u; dk < p->head_dim_k; ++dk) {
                        kk = ikc_fop_mac_f64(kk,
                                             k_c[(size_t)i * dk_sz + (size_t)dk],
                                             k_c[(size_t)j * dk_sz + (size_t)dk]);
                    }
                    m_ij = beta_c[i] * ikc_fop_exp_f64(gamma_c[i] - gamma_c[j]) * kk;
                    /* Temporary store M[i, j] into strictly lower triangle */
                    t_mat[(size_t)i * c_max + (size_t)j] = m_ij;
                }
            }
            /* Invert (I + M) row-by-row: copy M[i, 0..i-1] into s_proj first so
             * updating t_mat[i, jj] never corrupts M[i, l] for l > jj. */
            for (i = 1u; i < clen; ++i) {
                for (l = 0u; l < i; ++l) {
                    s_proj[l] = t_mat[(size_t)i * c_max + (size_t)l];
                }
                for (j = 0u; j < i; ++j) {
                    double acc = 0.0;
                    for (l = j; l < i; ++l) {
                        double m_il = s_proj[l];
                        double t_lj = (l == j) ? 1.0 : t_mat[(size_t)l * c_max + (size_t)j];
                        acc = ikc_fop_mac_f64(acc, -m_il, t_lj);
                    }
                    t_mat[(size_t)i * c_max + (size_t)j] = acc;
                }
            }

            /* 3. Compute WY factors U = T * (diag(beta)*V) and W = T * (diag(beta*G)*K) */
            for (i = 0u; i < clen; ++i) {
                for (dv = 0u; dv < p->head_dim_v; ++dv) {
                    double acc = 0.0;
                    for (j = 0u; j <= i; ++j) {
                        acc = ikc_fop_mac_f64(acc,
                                              t_mat[(size_t)i * c_max + (size_t)j],
                                              beta_c[j] * v_c[(size_t)j * dv_sz + (size_t)dv]);
                    }
                    u_mat[(size_t)i * dv_sz + (size_t)dv] = acc;
                }
                for (dk = 0u; dk < p->head_dim_k; ++dk) {
                    double acc = 0.0;
                    for (j = 0u; j <= i; ++j) {
                        double bg = beta_c[j] * ikc_fop_exp_f64(gamma_c[j]);
                        acc = ikc_fop_mac_f64(acc,
                                              t_mat[(size_t)i * c_max + (size_t)j],
                                              bg * k_c[(size_t)j * dk_sz + (size_t)dk]);
                    }
                    w_mat[(size_t)i * dk_sz + (size_t)dk] = acc;
                }
            }

            /* 4. H = U - W * S_{prev} */
            for (i = 0u; i < clen; ++i) {
                for (dv = 0u; dv < p->head_dim_v; ++dv) {
                    double ws = 0.0;
                    for (dk = 0u; dk < p->head_dim_k; ++dk) {
                        ws = ikc_fop_mac_f64(ws,
                                             w_mat[(size_t)i * dk_sz + (size_t)dk],
                                             s_mat[(size_t)dk * dv_sz + (size_t)dv]);
                    }
                    h_mat[(size_t)i * dv_sz + (size_t)dv] =
                        u_mat[(size_t)i * dv_sz + (size_t)dv] - ws;
                }
            }

            /* 5. Output O[i] = exp(gamma[i]) * (Q[i] * S_{prev}) + sum_{j<=i} exp(gamma[i]-gamma[j]) * <Q[i],K[j]> * H[j] */
            for (i = 0u; i < clen; ++i) {
                double g_i = ikc_fop_exp_f64(gamma_c[i]);
                double *o_row = out_f64 + (((size_t)(start + i) * (size_t)p->num_v_heads + (size_t)hv) * dv_sz);
                for (dv = 0u; dv < p->head_dim_v; ++dv) {
                    double qs = 0.0;
                    for (dk = 0u; dk < p->head_dim_k; ++dk) {
                        qs = ikc_fop_mac_f64(qs,
                                             q_c[(size_t)i * dk_sz + (size_t)dk],
                                             s_mat[(size_t)dk * dv_sz + (size_t)dv]);
                    }
                    s_proj[(size_t)i * dv_sz + (size_t)dv] = g_i * qs;
                }
                for (dv = 0u; dv < p->head_dim_v; ++dv) {
                    double acc = s_proj[(size_t)i * dv_sz + (size_t)dv];
                    for (j = 0u; j <= i; ++j) {
                        double qk = 0.0;
                        double w_ij;
                        for (dk = 0u; dk < p->head_dim_k; ++dk) {
                            qk = ikc_fop_mac_f64(qk,
                                                 q_c[(size_t)i * dk_sz + (size_t)dk],
                                                 k_c[(size_t)j * dk_sz + (size_t)dk]);
                        }
                        w_ij = ikc_fop_exp_f64(gamma_c[i] - gamma_c[j]) * qk;
                        acc = ikc_fop_mac_f64(acc, w_ij, h_mat[(size_t)j * dv_sz + (size_t)dv]);
                    }
                    o_row[dv] = acc;
                }
            }

            /* 6. Advance chunk final state S_new = exp(gamma_last) * S_prev + sum_j exp(gamma_last-gamma_j) * outer(K[j], H[j]) */
            g_last = gamma_c[clen - 1u];
            {
                double dec_all = ikc_fop_exp_f64(g_last);
                for (dk = 0u; dk < p->head_dim_k; ++dk) {
                    for (dv = 0u; dv < p->head_dim_v; ++dv) {
                        double acc = dec_all * s_mat[(size_t)dk * dv_sz + (size_t)dv];
                        for (j = 0u; j < clen; ++j) {
                            double g_rj = ikc_fop_exp_f64(g_last - gamma_c[j]);
                            acc = ikc_fop_mac_f64(acc,
                                                  g_rj * k_c[(size_t)j * dk_sz + (size_t)dk],
                                                  h_mat[(size_t)j * dv_sz + (size_t)dv]);
                        }
                        s_mat[(size_t)dk * dv_sz + (size_t)dv] = acc;
                    }
                }
            }

            start += clen;
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gdn_state_snapshot(const double *src_state,
                                            size_t state_elems,
                                            double *dst_snap,
                                            uint32_t *out_crc32c) {
    size_t bytes;
    if (src_state == NULL || dst_snap == NULL || out_crc32c == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (state_elems == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!fop_mul_size(state_elems, sizeof(double), &bytes)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (fop_ranges_overlap(src_state, bytes, dst_snap, bytes)) {
        return IKC_FOP_ERR_ALIASING;
    }
    fop_memcopy(dst_snap, src_state, bytes);
    *out_crc32c = ikc_fop_crc32c(0u, dst_snap, bytes);
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gdn_state_restore(const double *src_snap,
                                           size_t state_elems,
                                           uint32_t expected_crc32c,
                                           double *dst_state) {
    size_t bytes;
    uint32_t crc;
    if (src_snap == NULL || dst_state == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (state_elems == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!fop_mul_size(state_elems, sizeof(double), &bytes)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (fop_ranges_overlap(src_snap, bytes, dst_state, bytes)) {
        return IKC_FOP_ERR_ALIASING;
    }
    crc = ikc_fop_crc32c(0u, src_snap, bytes);
    if (crc != expected_crc32c) {
        return IKC_FOP_ERR_CRC_MISMATCH;
    }
    fop_memcopy(dst_state, src_snap, bytes);
    return IKC_FOP_OK;
}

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
    size_t scratch_bytes) {
    {
        ikc_fop_gdn_params_t step_p;
        ikc_fop_status_t st;
        size_t need_bytes = 0u;
        size_t s_elems;
        size_t v_elems;
        size_t c_elems = 0u;
        double *node_s;
        double *node_c = NULL;
        double *v_eff;
        uint32_t u;
        uint32_t i;
        uint32_t tail_node;
        size_t dk_sz;
        size_t dv_sz;

        st = ikc_fop_gdn_validate(p);
        if (st != IKC_FOP_OK) {
            return st;
        }
        if (tree_parent == NULL || accept_path == NULL || q == NULL || k == NULL ||
            v == NULL || g_in == NULL || beta_in == NULL || io_s_state == NULL ||
            out_all_nodes_f64 == NULL || scratch == NULL) {
            return IKC_FOP_ERR_NULL_PTR;
        }
        if (tree_nodes == 0u || accept_len == 0u || accept_len > tree_nodes) {
            return IKC_FOP_ERR_BAD_SHAPE;
        }
        if (p->conv_kernel > 0u && conv_w_opt == NULL) {
            return IKC_FOP_ERR_NULL_PTR;
        }
        if (p->conv_kernel > 1u && io_conv_state_opt == NULL) {
            return IKC_FOP_ERR_NULL_PTR;
        }
        if (tree_parent[0] != -1) {
            return IKC_FOP_ERR_OOB_INDEX;
        }
        for (u = 1u; u < tree_nodes; ++u) {
            if (tree_parent[u] < 0 || (uint32_t)tree_parent[u] >= u) {
                return IKC_FOP_ERR_OOB_INDEX;
            }
        }
        if (accept_path[0] != 0u) {
            return IKC_FOP_ERR_OOB_INDEX;
        }
        for (i = 1u; i < accept_len; ++i) {
            if (accept_path[i] >= tree_nodes ||
                tree_parent[accept_path[i]] != (int32_t)accept_path[i - 1u]) {
                return IKC_FOP_ERR_OOB_INDEX;
            }
        }

        step_p = *p;
        step_p.seq_len = tree_nodes;
        st = fop_gdn_validate_arrays(&step_p, q, k, v, g_in, beta_in, io_s_state, out_all_nodes_f64);
        if (st != IKC_FOP_OK) {
            return st;
        }
        st = ikc_fop_gdn_tree_scratch_bytes(p, tree_nodes, &need_bytes);
        if (st != IKC_FOP_OK) {
            return st;
        }
        if (scratch_bytes < need_bytes) {
            return IKC_FOP_ERR_BUFFER_TOO_SMALL;
        }

        dk_sz = (size_t)p->head_dim_k;
        dv_sz = (size_t)p->head_dim_v;
        s_elems = (size_t)p->num_v_heads * dk_sz * dv_sz;
        v_elems = (size_t)p->num_v_heads * dv_sz;
        if (p->conv_kernel > 1u) {
            c_elems = v_elems * (size_t)(p->conv_kernel - 1u);
            if (!fop_check_finite_f64_arr(io_conv_state_opt, c_elems)) {
                return IKC_FOP_ERR_NONFINITE;
            }
        }
        if (p->conv_kernel > 0u) {
            if (!fop_check_finite_f64_arr(conv_w_opt, v_elems * (size_t)p->conv_kernel)) {
                return IKC_FOP_ERR_NONFINITE;
            }
            if (conv_bias_opt != NULL && !fop_check_finite_f64_arr(conv_bias_opt, v_elems)) {
                return IKC_FOP_ERR_NONFINITE;
            }
        }

        {
            uint8_t *raw = (uint8_t *)scratch;
            size_t pad = 0u;
#ifdef UINTPTR_MAX
            uintptr_t addr = (uintptr_t)raw;
            size_t mis = (size_t)(addr & 7u);
            if (mis != 0u) {
                pad = 8u - mis;
            }
#endif
            node_s = (double *)(raw + pad);
            if (c_elems > 0u) {
                node_c = node_s + s_elems * (size_t)tree_nodes;
                v_eff = node_c + c_elems * (size_t)tree_nodes;
            } else {
                v_eff = node_s + s_elems * (size_t)tree_nodes;
            }
        }

        step_p.seq_len = 1u;
        for (u = 0u; u < tree_nodes; ++u) {
            double *cur_s = node_s + (size_t)u * s_elems;
            const double *par_s = (u == 0u) ? io_s_state : (node_s + (size_t)tree_parent[u] * s_elems);
            const double *v_node_in = v + (size_t)u * v_elems;
            const double *v_step = v_node_in;

            fop_memcopy(cur_s, par_s, s_elems * sizeof(double));
            if (p->conv_kernel > 0u) {
                double *cur_c = NULL;
                if (c_elems > 0u) {
                    const double *par_c = (u == 0u) ? io_conv_state_opt
                                                    : (node_c + (size_t)tree_parent[u] * c_elems);
                    cur_c = node_c + (size_t)u * c_elems;
                    fop_memcopy(cur_c, par_c, c_elems * sizeof(double));
                }
                st = ikc_fop_gdn_conv1d_silu_f64(1u, (uint32_t)v_elems, p->conv_kernel,
                                                 v_node_in, conv_w_opt, conv_bias_opt,
                                                 cur_c, v_eff);
                if (st != IKC_FOP_OK) {
                    return st;
                }
                v_step = v_eff;
            }

            st = ikc_fop_gdn_sequential_f64(&step_p,
                                            q + (size_t)u * (size_t)p->num_k_heads * dk_sz,
                                            k + (size_t)u * (size_t)p->num_k_heads * dk_sz,
                                            v_step,
                                            g_in + (size_t)u * (size_t)p->num_v_heads,
                                            beta_in + (size_t)u * (size_t)p->num_v_heads,
                                            cur_s,
                                            out_all_nodes_f64 + (size_t)u * v_elems);
            if (st != IKC_FOP_OK) {
                return st;
            }
        }

        tail_node = accept_path[accept_len - 1u];
        fop_memcopy(io_s_state, node_s + (size_t)tail_node * s_elems, s_elems * sizeof(double));
        if (c_elems > 0u) {
            fop_memcopy(io_conv_state_opt, node_c + (size_t)tail_node * c_elems, c_elems * sizeof(double));
        }
        return IKC_FOP_OK;
    }
}

/* =========================================================================
 * Operator 2: IKC-MLA (Absorbed vs Materialized + Block-4 Top-512 + Guard)
 * ========================================================================= */

ikc_fop_status_t ikc_fop_mla_validate(const ikc_fop_mla_params_t *p) {
    if (p == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (p->num_heads == 0u || p->kv_lora_rank == 0u || p->qk_nope_dim == 0u ||
        p->qk_rope_dim == 0u || p->v_head_dim == 0u || p->seq_len == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!ikc_fop_is_finite_f64(p->scale) || p->scale < 0.0) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_mla_scratch_bytes(const ikc_fop_mla_params_t *p,
                                           size_t *out_bytes) {
    ikc_fop_status_t st = ikc_fop_mla_validate(p);
    size_t max_d = 0u;
    size_t elems = 0u;
    size_t total = 0u;
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (out_bytes == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    max_d = (size_t)p->kv_lora_rank;
    if ((size_t)p->qk_nope_dim > max_d) { max_d = (size_t)p->qk_nope_dim; }
    if ((size_t)p->v_head_dim > max_d)  { max_d = (size_t)p->v_head_dim; }
    /* scores[T] + probs[T] + vec1[max_d] + vec2[max_d] + vec3[max_d] */
    if (!fop_add_size((size_t)p->seq_len, (size_t)p->seq_len, &elems) ||
        !fop_add_size(elems, max_d, &elems) ||
        !fop_add_size(elems, max_d, &elems) ||
        !fop_add_size(elems, max_d, &elems) ||
        !fop_mul_size(elems, sizeof(double), &total) ||
        !fop_add_size(total, 64u, &total)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    *out_bytes = total;
    return IKC_FOP_OK;
}

static ikc_fop_status_t fop_mla_softmax_inplace(double *scores, uint32_t len, double *probs) {
    double m = scores[0];
    double denom = 0.0;
    uint32_t t;
    for (t = 1u; t < len; ++t) {
        if (scores[t] > m) {
            m = scores[t];
        }
    }
    if (!ikc_fop_is_finite_f64(m)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    for (t = 0u; t < len; ++t) {
        double e = ikc_fop_exp_f64(scores[t] - m);
        probs[t] = e;
        denom += e;
    }
    if (!ikc_fop_is_finite_f64(denom) || denom <= 0.0) {
        return IKC_FOP_ERR_NONFINITE;
    }
    for (t = 0u; t < len; ++t) {
        probs[t] /= denom;
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_mla_materialized_f64(const ikc_fop_mla_params_t *p,
                                              const double *q_nope,
                                              const double *q_rope,
                                              const double *c_kv,
                                              const double *k_pe,
                                              const double *w_uk,
                                              const double *w_uv,
                                              double *out_f64,
                                              void *scratch,
                                              size_t scratch_bytes) {
    ikc_fop_status_t st = ikc_fop_mla_validate(p);
    size_t need = 0u;
    size_t max_d;
    double *scores;
    double *probs;
    double *k_nope;
    double *v_tmp;
    double *acc_o;
    double scale;
    uint32_t h;
    uint32_t t;
    uint32_t dn;
    uint32_t dr;
    uint32_t dv;
    uint32_t r;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (q_nope == NULL || q_rope == NULL || c_kv == NULL || k_pe == NULL ||
        w_uk == NULL || w_uv == NULL || out_f64 == NULL || scratch == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    st = ikc_fop_mla_scratch_bytes(p, &need);
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (scratch_bytes < need) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    if (!fop_check_finite_f64_arr(q_nope, (size_t)p->num_heads * (size_t)p->qk_nope_dim) ||
        !fop_check_finite_f64_arr(q_rope, (size_t)p->num_heads * (size_t)p->qk_rope_dim) ||
        !fop_check_finite_f64_arr(c_kv, (size_t)p->seq_len * (size_t)p->kv_lora_rank) ||
        !fop_check_finite_f64_arr(k_pe, (size_t)p->seq_len * (size_t)p->qk_rope_dim) ||
        !fop_check_finite_f64_arr(w_uk, (size_t)p->num_heads * (size_t)p->qk_nope_dim * (size_t)p->kv_lora_rank) ||
        !fop_check_finite_f64_arr(w_uv, (size_t)p->num_heads * (size_t)p->v_head_dim * (size_t)p->kv_lora_rank)) {
        return IKC_FOP_ERR_NONFINITE;
    }

    max_d = (size_t)p->kv_lora_rank;
    if ((size_t)p->qk_nope_dim > max_d) { max_d = (size_t)p->qk_nope_dim; }
    if ((size_t)p->v_head_dim > max_d)  { max_d = (size_t)p->v_head_dim; }
    {
        uint8_t *raw = (uint8_t *)scratch;
        size_t pad = 0u;
#ifdef UINTPTR_MAX
        size_t mis = (size_t)(((uintptr_t)raw) & 7u);
        if (mis != 0u) {
            pad = 8u - mis;
        }
#endif
        scores = (double *)(raw + pad);
    }
    probs  = scores + (size_t)p->seq_len;
    k_nope = probs + (size_t)p->seq_len;
    v_tmp  = k_nope + max_d;
    acc_o  = v_tmp + max_d;
    scale = (p->scale > 0.0) ? p->scale : (1.0 / ikc_fop_sqrt_f64((double)(p->qk_nope_dim + p->qk_rope_dim)));

    for (h = 0u; h < p->num_heads; ++h) {
        const double *qn = q_nope + (size_t)h * (size_t)p->qk_nope_dim;
        const double *qr = q_rope + (size_t)h * (size_t)p->qk_rope_dim;
        const double *uk = w_uk + (size_t)h * (size_t)p->qk_nope_dim * (size_t)p->kv_lora_rank;
        const double *uv = w_uv + (size_t)h * (size_t)p->v_head_dim * (size_t)p->kv_lora_rank;

        for (t = 0u; t < p->seq_len; ++t) {
            const double *ct = c_kv + (size_t)t * (size_t)p->kv_lora_rank;
            const double *kt = k_pe + (size_t)t * (size_t)p->qk_rope_dim;
            double dot_n = 0.0;
            double dot_r = 0.0;
            for (dn = 0u; dn < p->qk_nope_dim; ++dn) {
                double val = 0.0;
                for (r = 0u; r < p->kv_lora_rank; ++r) {
                    val = ikc_fop_mac_f64(val, uk[(size_t)dn * (size_t)p->kv_lora_rank + (size_t)r], ct[r]);
                }
                k_nope[dn] = val;
                dot_n = ikc_fop_mac_f64(dot_n, qn[dn], k_nope[dn]);
            }
            for (dr = 0u; dr < p->qk_rope_dim; ++dr) {
                dot_r = ikc_fop_mac_f64(dot_r, qr[dr], kt[dr]);
            }
            scores[t] = (dot_n + dot_r) * scale;
        }
        st = fop_mla_softmax_inplace(scores, p->seq_len, probs);
        if (st != IKC_FOP_OK) {
            return st;
        }
        for (dv = 0u; dv < p->v_head_dim; ++dv) {
            acc_o[dv] = 0.0;
        }
        for (t = 0u; t < p->seq_len; ++t) {
            const double *ct = c_kv + (size_t)t * (size_t)p->kv_lora_rank;
            for (dv = 0u; dv < p->v_head_dim; ++dv) {
                double vt = 0.0;
                for (r = 0u; r < p->kv_lora_rank; ++r) {
                    vt = ikc_fop_mac_f64(vt, uv[(size_t)dv * (size_t)p->kv_lora_rank + (size_t)r], ct[r]);
                }
                v_tmp[dv] = vt;
                acc_o[dv] = ikc_fop_mac_f64(acc_o[dv], probs[t], v_tmp[dv]);
            }
        }
        for (dv = 0u; dv < p->v_head_dim; ++dv) {
            out_f64[(size_t)h * (size_t)p->v_head_dim + (size_t)dv] = acc_o[dv];
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_mla_absorbed_f64(const ikc_fop_mla_params_t *p,
                                          const double *q_nope,
                                          const double *q_rope,
                                          const double *c_kv,
                                          const double *k_pe,
                                          const double *w_uk,
                                          const double *w_uv,
                                          double *out_f64,
                                          void *scratch,
                                          size_t scratch_bytes) {
    ikc_fop_status_t st = ikc_fop_mla_validate(p);
    size_t need = 0u;
    size_t max_d;
    double *scores;
    double *probs;
    double *q_abs;
    double *o_lat;
    double scale;
    uint32_t h;
    uint32_t t;
    uint32_t dn;
    uint32_t dr;
    uint32_t dv;
    uint32_t r;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (q_nope == NULL || q_rope == NULL || c_kv == NULL || k_pe == NULL ||
        w_uk == NULL || w_uv == NULL || out_f64 == NULL || scratch == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    st = ikc_fop_mla_scratch_bytes(p, &need);
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (scratch_bytes < need) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    if (!fop_check_finite_f64_arr(q_nope, (size_t)p->num_heads * (size_t)p->qk_nope_dim) ||
        !fop_check_finite_f64_arr(q_rope, (size_t)p->num_heads * (size_t)p->qk_rope_dim) ||
        !fop_check_finite_f64_arr(c_kv, (size_t)p->seq_len * (size_t)p->kv_lora_rank) ||
        !fop_check_finite_f64_arr(k_pe, (size_t)p->seq_len * (size_t)p->qk_rope_dim) ||
        !fop_check_finite_f64_arr(w_uk, (size_t)p->num_heads * (size_t)p->qk_nope_dim * (size_t)p->kv_lora_rank) ||
        !fop_check_finite_f64_arr(w_uv, (size_t)p->num_heads * (size_t)p->v_head_dim * (size_t)p->kv_lora_rank)) {
        return IKC_FOP_ERR_NONFINITE;
    }

    max_d = (size_t)p->kv_lora_rank;
    if ((size_t)p->qk_nope_dim > max_d) { max_d = (size_t)p->qk_nope_dim; }
    if ((size_t)p->v_head_dim > max_d)  { max_d = (size_t)p->v_head_dim; }
    {
        uint8_t *raw = (uint8_t *)scratch;
        size_t pad = 0u;
#ifdef UINTPTR_MAX
        size_t mis = (size_t)(((uintptr_t)raw) & 7u);
        if (mis != 0u) {
            pad = 8u - mis;
        }
#endif
        scores = (double *)(raw + pad);
    }
    probs = scores + (size_t)p->seq_len;
    q_abs = probs + (size_t)p->seq_len;
    o_lat = q_abs + max_d;
    scale = (p->scale > 0.0) ? p->scale : (1.0 / ikc_fop_sqrt_f64((double)(p->qk_nope_dim + p->qk_rope_dim)));

    for (h = 0u; h < p->num_heads; ++h) {
        const double *qn = q_nope + (size_t)h * (size_t)p->qk_nope_dim;
        const double *qr = q_rope + (size_t)h * (size_t)p->qk_rope_dim;
        const double *uk = w_uk + (size_t)h * (size_t)p->qk_nope_dim * (size_t)p->kv_lora_rank;
        const double *uv = w_uv + (size_t)h * (size_t)p->v_head_dim * (size_t)p->kv_lora_rank;

        /* Absorb W_UK^T into query: q_abs[r] = sum_dn qn[dn] * W_UK[dn, r] */
        for (r = 0u; r < p->kv_lora_rank; ++r) {
            double acc = 0.0;
            for (dn = 0u; dn < p->qk_nope_dim; ++dn) {
                acc = ikc_fop_mac_f64(acc, qn[dn], uk[(size_t)dn * (size_t)p->kv_lora_rank + (size_t)r]);
            }
            q_abs[r] = acc;
        }
        for (t = 0u; t < p->seq_len; ++t) {
            const double *ct = c_kv + (size_t)t * (size_t)p->kv_lora_rank;
            const double *kt = k_pe + (size_t)t * (size_t)p->qk_rope_dim;
            double dot_n = 0.0;
            double dot_r = 0.0;
            for (r = 0u; r < p->kv_lora_rank; ++r) {
                dot_n = ikc_fop_mac_f64(dot_n, q_abs[r], ct[r]);
            }
            for (dr = 0u; dr < p->qk_rope_dim; ++dr) {
                dot_r = ikc_fop_mac_f64(dot_r, qr[dr], kt[dr]);
            }
            scores[t] = (dot_n + dot_r) * scale;
        }
        st = fop_mla_softmax_inplace(scores, p->seq_len, probs);
        if (st != IKC_FOP_OK) {
            return st;
        }
        for (r = 0u; r < p->kv_lora_rank; ++r) {
            double acc = 0.0;
            for (t = 0u; t < p->seq_len; ++t) {
                acc = ikc_fop_mac_f64(acc, probs[t], c_kv[(size_t)t * (size_t)p->kv_lora_rank + (size_t)r]);
            }
            o_lat[r] = acc;
        }
        for (dv = 0u; dv < p->v_head_dim; ++dv) {
            double acc = 0.0;
            for (r = 0u; r < p->kv_lora_rank; ++r) {
                acc = ikc_fop_mac_f64(acc, uv[(size_t)dv * (size_t)p->kv_lora_rank + (size_t)r], o_lat[r]);
            }
            out_f64[(size_t)h * (size_t)p->v_head_dim + (size_t)dv] = acc;
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_mla_score_blocks4_f64(const double *token_scores,
                                               uint32_t num_tokens,
                                               double *out_block_scores,
                                               uint32_t max_blocks,
                                               uint32_t *out_num_blocks) {
    uint32_t num_blocks;
    uint32_t b;
    if (token_scores == NULL || out_block_scores == NULL || out_num_blocks == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (num_tokens == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!fop_check_finite_f64_arr(token_scores, (size_t)num_tokens)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    num_blocks = (num_tokens + (IKC_FOP_MLA_BLOCK_SIZE - 1u)) / IKC_FOP_MLA_BLOCK_SIZE;
    if (max_blocks < num_blocks) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    for (b = 0u; b < num_blocks; ++b) {
        uint32_t base = b * IKC_FOP_MLA_BLOCK_SIZE;
        uint32_t end = base + IKC_FOP_MLA_BLOCK_SIZE;
        double mx = token_scores[base];
        uint32_t t;
        if (end > num_tokens) {
            end = num_tokens;
        }
        for (t = base + 1u; t < end; ++t) {
            if (token_scores[t] > mx) {
                mx = token_scores[t];
            }
        }
        out_block_scores[b] = mx;
    }
    *out_num_blocks = num_blocks;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_mla_select_block4_topk(const double *block_scores,
                                                uint32_t num_blocks,
                                                uint32_t top_k_tokens,
                                                uint32_t *out_block_indices,
                                                uint32_t *out_selected_blocks) {
    uint32_t want_blocks;
    uint32_t sel;
    uint32_t b;
    uint32_t s;
    if (block_scores == NULL || out_block_indices == NULL || out_selected_blocks == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (num_blocks == 0u || top_k_tokens == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if ((top_k_tokens % IKC_FOP_MLA_BLOCK_SIZE) != 0u) {
        return IKC_FOP_ERR_BAD_ALIGN;
    }
    if (!fop_check_finite_f64_arr(block_scores, (size_t)num_blocks)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    want_blocks = top_k_tokens / IKC_FOP_MLA_BLOCK_SIZE;
    sel = (num_blocks < want_blocks) ? num_blocks : want_blocks;

    /* Deterministic zero-heap selection (O(sel * num_blocks)):
     * Canonical order: descending score, tie-break ascending block_idx. */
    for (s = 0u; s < sel; ++s) {
        uint32_t best_idx = 0u;
        int have_best = 0;
        double best_score = 0.0;
        for (b = 0u; b < num_blocks; ++b) {
            uint32_t k;
            int already = 0;
            for (k = 0u; k < s; ++k) {
                if (out_block_indices[k] == b) {
                    already = 1;
                    break;
                }
            }
            if (already != 0) {
                continue;
            }
            if (have_best == 0 ||
                block_scores[b] > best_score ||
                (block_scores[b] == best_score && b < best_idx)) {
                have_best = 1;
                best_idx = b;
                best_score = block_scores[b];
            }
        }
        out_block_indices[s] = best_idx;
    }
    *out_selected_blocks = sel;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_mla_validate_page_table(const int32_t *page_table,
                                                 uint32_t num_logical_pages,
                                                 uint32_t num_phys_pages,
                                                 uint32_t valid_len,
                                                 uint32_t page_size) {
    uint64_t logical_cap;
    uint32_t lp;
    if (page_table == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (num_logical_pages == 0u || num_phys_pages == 0u || page_size == 0u || valid_len == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    logical_cap = (uint64_t)num_logical_pages * (uint64_t)page_size;
    if ((uint64_t)valid_len > logical_cap) {
        return IKC_FOP_ERR_OOB_INDEX;
    }
    for (lp = 0u; lp < num_logical_pages; ++lp) {
        if (page_table[lp] < 0 || (uint32_t)page_table[lp] >= num_phys_pages) {
            return IKC_FOP_ERR_OOB_INDEX;
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_mla_poison_tail_pages_f32(float *phys_c_kv,
                                                   float *phys_k_pe,
                                                   const ikc_fop_mla_paged_params_t *pp,
                                                   const int32_t *page_table,
                                                   uint32_t sentinel_u32) {
    ikc_fop_status_t st;
    uint32_t logical_cap;
    uint32_t t;
    uint32_t r;
    uint32_t dr;
    float sentinel_f32;
    if (phys_c_kv == NULL || phys_k_pe == NULL || pp == NULL || page_table == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    st = ikc_fop_mla_validate(&pp->base);
    if (st != IKC_FOP_OK) {
        return st;
    }
    st = ikc_fop_mla_validate_page_table(page_table, pp->num_logical_pages,
                                         pp->num_phys_pages, pp->base.seq_len, pp->page_size);
    if (st != IKC_FOP_OK) {
        return st;
    }
    logical_cap = pp->num_logical_pages * pp->page_size;
    sentinel_f32 = ikc_fop_u32_to_f32(sentinel_u32);
    for (t = pp->base.seq_len; t < logical_cap; ++t) {
        uint32_t lp = t / pp->page_size;
        uint32_t off = t % pp->page_size;
        uint32_t phys = (uint32_t)page_table[lp];
        float *c_row = phys_c_kv + (((size_t)phys * (size_t)pp->page_size + (size_t)off) * (size_t)pp->base.kv_lora_rank);
        float *k_row = phys_k_pe + (((size_t)phys * (size_t)pp->page_size + (size_t)off) * (size_t)pp->base.qk_rope_dim);
        for (r = 0u; r < pp->base.kv_lora_rank; ++r) {
            c_row[r] = sentinel_f32;
        }
        for (dr = 0u; dr < pp->base.qk_rope_dim; ++dr) {
            k_row[dr] = sentinel_f32;
        }
    }
    return IKC_FOP_OK;
}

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
                                                size_t scratch_bytes) {
    ikc_fop_status_t st;
    uint32_t logical_cap;
    uint32_t iter_len;
    size_t need;
    size_t max_d;
    double *scores;
    double *probs;
    double *q_abs;
    double *o_lat;
    double scale;
    uint32_t h;
    uint32_t t;
    uint32_t r;
    uint32_t dn;
    uint32_t dr;
    uint32_t dv;

    if (pp == NULL || q_nope == NULL || q_rope == NULL || phys_c_kv == NULL ||
        phys_k_pe == NULL || page_table == NULL || w_uk == NULL || w_uv == NULL ||
        out_f64 == NULL || scratch == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (pp->enforce_tail_mask > 1u || pp->reserved[0] != 0u ||
        pp->reserved[1] != 0u || pp->reserved[2] != 0u) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    st = ikc_fop_mla_validate(&pp->base);
    if (st != IKC_FOP_OK) {
        return st;
    }
    st = ikc_fop_mla_validate_page_table(page_table, pp->num_logical_pages,
                                         pp->num_phys_pages, pp->base.seq_len, pp->page_size);
    if (st != IKC_FOP_OK) {
        return st;
    }
    {
        uint64_t cap64 = (uint64_t)pp->num_logical_pages * (uint64_t)pp->page_size;
        if (cap64 > (uint64_t)UINT32_MAX) {
            return IKC_FOP_ERR_OVERFLOW;
        }
        logical_cap = (uint32_t)cap64;
    }
    iter_len = (pp->enforce_tail_mask != 0u) ? pp->base.seq_len : logical_cap;

    max_d = (size_t)pp->base.kv_lora_rank;
    if ((size_t)pp->base.qk_nope_dim > max_d) { max_d = (size_t)pp->base.qk_nope_dim; }
    if ((size_t)pp->base.v_head_dim > max_d)  { max_d = (size_t)pp->base.v_head_dim; }
    if (!fop_add_size((size_t)iter_len, (size_t)iter_len, &need) ||
        !fop_add_size(need, max_d, &need) ||
        !fop_add_size(need, max_d, &need) ||
        !fop_mul_size(need, sizeof(double), &need) ||
        !fop_add_size(need, 64u, &need)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (scratch_bytes < need) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    if (!fop_check_finite_f64_arr(q_nope, (size_t)pp->base.num_heads * (size_t)pp->base.qk_nope_dim) ||
        !fop_check_finite_f64_arr(q_rope, (size_t)pp->base.num_heads * (size_t)pp->base.qk_rope_dim) ||
        !fop_check_finite_f64_arr(w_uk, (size_t)pp->base.num_heads * (size_t)pp->base.qk_nope_dim * (size_t)pp->base.kv_lora_rank) ||
        !fop_check_finite_f64_arr(w_uv, (size_t)pp->base.num_heads * (size_t)pp->base.v_head_dim * (size_t)pp->base.kv_lora_rank)) {
        return IKC_FOP_ERR_NONFINITE;
    }

    /* Validate slots accessed (tail slots trigger IKC_FOP_ERR_POISON_LEAK when unmasked!). */
    for (t = 0u; t < iter_len; ++t) {
        uint32_t lp = t / pp->page_size;
        uint32_t off = t % pp->page_size;
        uint32_t phys = (uint32_t)page_table[lp];
        const float *c_row = phys_c_kv + (((size_t)phys * (size_t)pp->page_size + (size_t)off) * (size_t)pp->base.kv_lora_rank);
        const float *k_row = phys_k_pe + (((size_t)phys * (size_t)pp->page_size + (size_t)off) * (size_t)pp->base.qk_rope_dim);
        for (r = 0u; r < pp->base.kv_lora_rank; ++r) {
            if (!ikc_fop_is_finite_f32(c_row[r]) ||
                ikc_fop_f32_to_u32(c_row[r]) == IKC_FOP_POISON_U32) {
                return (t >= pp->base.seq_len) ? IKC_FOP_ERR_POISON_LEAK : IKC_FOP_ERR_NONFINITE;
            }
        }
        for (dr = 0u; dr < pp->base.qk_rope_dim; ++dr) {
            if (!ikc_fop_is_finite_f32(k_row[dr]) ||
                ikc_fop_f32_to_u32(k_row[dr]) == IKC_FOP_POISON_U32) {
                return (t >= pp->base.seq_len) ? IKC_FOP_ERR_POISON_LEAK : IKC_FOP_ERR_NONFINITE;
            }
        }
    }

    {
        uint8_t *raw = (uint8_t *)scratch;
        size_t pad = 0u;
#ifdef UINTPTR_MAX
        size_t mis = (size_t)(((uintptr_t)raw) & 7u);
        if (mis != 0u) {
            pad = 8u - mis;
        }
#endif
        scores = (double *)(raw + pad);
    }
    probs = scores + (size_t)iter_len;
    q_abs = probs + (size_t)iter_len;
    o_lat = q_abs + max_d;
    scale = (pp->base.scale > 0.0)
                ? pp->base.scale
                : (1.0 / ikc_fop_sqrt_f64((double)(pp->base.qk_nope_dim + pp->base.qk_rope_dim)));

    for (h = 0u; h < pp->base.num_heads; ++h) {
        const double *qn = q_nope + (size_t)h * (size_t)pp->base.qk_nope_dim;
        const double *qr = q_rope + (size_t)h * (size_t)pp->base.qk_rope_dim;
        const double *uk = w_uk + (size_t)h * (size_t)pp->base.qk_nope_dim * (size_t)pp->base.kv_lora_rank;
        const double *uv = w_uv + (size_t)h * (size_t)pp->base.v_head_dim * (size_t)pp->base.kv_lora_rank;

        for (r = 0u; r < pp->base.kv_lora_rank; ++r) {
            double acc = 0.0;
            for (dn = 0u; dn < pp->base.qk_nope_dim; ++dn) {
                acc = ikc_fop_mac_f64(acc, qn[dn], uk[(size_t)dn * (size_t)pp->base.kv_lora_rank + (size_t)r]);
            }
            q_abs[r] = acc;
        }
        for (t = 0u; t < iter_len; ++t) {
            uint32_t lp = t / pp->page_size;
            uint32_t off = t % pp->page_size;
            uint32_t phys = (uint32_t)page_table[lp];
            const float *c_row = phys_c_kv + (((size_t)phys * (size_t)pp->page_size + (size_t)off) * (size_t)pp->base.kv_lora_rank);
            const float *k_row = phys_k_pe + (((size_t)phys * (size_t)pp->page_size + (size_t)off) * (size_t)pp->base.qk_rope_dim);
            double dot_n = 0.0;
            double dot_r = 0.0;
            for (r = 0u; r < pp->base.kv_lora_rank; ++r) {
                dot_n = ikc_fop_mac_f64(dot_n, q_abs[r], (double)c_row[r]);
            }
            for (dr = 0u; dr < pp->base.qk_rope_dim; ++dr) {
                dot_r = ikc_fop_mac_f64(dot_r, qr[dr], (double)k_row[dr]);
            }
            scores[t] = (dot_n + dot_r) * scale;
        }
        st = fop_mla_softmax_inplace(scores, iter_len, probs);
        if (st != IKC_FOP_OK) {
            return st;
        }
        for (r = 0u; r < pp->base.kv_lora_rank; ++r) {
            double acc = 0.0;
            for (t = 0u; t < iter_len; ++t) {
                uint32_t lp = t / pp->page_size;
                uint32_t off = t % pp->page_size;
                uint32_t phys = (uint32_t)page_table[lp];
                const float *c_row = phys_c_kv + (((size_t)phys * (size_t)pp->page_size + (size_t)off) * (size_t)pp->base.kv_lora_rank);
                acc = ikc_fop_mac_f64(acc, probs[t], (double)c_row[r]);
            }
            o_lat[r] = acc;
        }
        for (dv = 0u; dv < pp->base.v_head_dim; ++dv) {
            double acc = 0.0;
            for (r = 0u; r < pp->base.kv_lora_rank; ++r) {
                acc = ikc_fop_mac_f64(acc, uv[(size_t)dv * (size_t)pp->base.kv_lora_rank + (size_t)r], o_lat[r]);
            }
            out_f64[(size_t)h * (size_t)pp->base.v_head_dim + (size_t)dv] = acc;
        }
    }
    return IKC_FOP_OK;
}

/* =========================================================================
 * Operator 3: IKC-GEMMA4-SWA-PLE
 * ========================================================================= */

#define IKC_FOP_G4_CKPT_MAGIC 0x4734434Bu /* "G4CK" */

static double fop_pow_f64(double base, double exponent) {
    /* Positive finite base only (used for RoPE inv_freq). */
    return ikc_fop_exp_f64(exponent * ikc_fop_ln_f64(base));
}

ikc_fop_status_t ikc_fop_gemma4_attn_validate(const ikc_fop_gemma4_attn_params_t *p) {
    if (p == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (p->head_dim != IKC_FOP_GEMMA4_HD_SWA && p->head_dim != IKC_FOP_GEMMA4_HD_GLOBAL) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (p->num_q_heads == 0u || p->num_kv_heads == 0u ||
        p->num_q_heads < p->num_kv_heads || (p->num_q_heads % p->num_kv_heads) != 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (p->is_swa > 1u || p->apply_rope > 1u ||
        p->reserved[0] != 0u || p->reserved[1] != 0u) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (p->is_swa != 0u) {
        if (p->swa_window == 0u || p->kv_capacity < p->swa_window) {
            return IKC_FOP_ERR_BAD_SHAPE;
        }
    } else {
        if (p->swa_window != 0u || p->kv_capacity == 0u) {
            return IKC_FOP_ERR_BAD_SHAPE;
        }
    }
    if (p->shared_kv_src_layer != IKC_FOP_GEMMA4_UNSHARED &&
        p->shared_kv_src_layer >= p->layer_idx) {
        return IKC_FOP_ERR_CONTRACT_VIOLATION;
    }
    if (!ikc_fop_is_finite_f64(p->attn_scale) || p->attn_scale < 0.0 ||
        !ikc_fop_is_finite_f64(p->rope_theta) || p->rope_theta <= 0.0 ||
        !ikc_fop_is_finite_f64(p->rope_partial_factor) ||
        p->rope_partial_factor <= 0.0 || p->rope_partial_factor > 1.0) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gemma4_cache_init(const ikc_fop_gemma4_attn_params_t *p,
                                           double *k_buf,
                                           double *v_buf,
                                           int32_t *pos_buf,
                                           size_t kv_buf_elems,
                                           size_t pos_buf_elems,
                                           ikc_fop_gemma4_kv_cache_t *out_cache) {
    ikc_fop_status_t st = ikc_fop_gemma4_attn_validate(p);
    size_t need_kv;
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (k_buf == NULL || v_buf == NULL || pos_buf == NULL || out_cache == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (!fop_mul_size((size_t)p->kv_capacity, (size_t)p->num_kv_heads, &need_kv) ||
        !fop_mul_size(need_kv, (size_t)p->head_dim, &need_kv)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (kv_buf_elems < need_kv || pos_buf_elems < (size_t)p->kv_capacity) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    fop_memzero(k_buf, need_kv * sizeof(double));
    fop_memzero(v_buf, need_kv * sizeof(double));
    fop_memzero(pos_buf, (size_t)p->kv_capacity * sizeof(int32_t));
    out_cache->head_dim = p->head_dim;
    out_cache->num_kv_heads = p->num_kv_heads;
    out_cache->capacity = p->kv_capacity;
    out_cache->swa_window = p->swa_window;
    out_cache->total_tokens = 0u;
    out_cache->count = 0u;
    out_cache->head = 0u;
    out_cache->shared_kv_src_layer = p->shared_kv_src_layer;
    out_cache->is_swa = p->is_swa;
    out_cache->reserved[0] = 0u;
    out_cache->reserved[1] = 0u;
    out_cache->reserved[2] = 0u;
    out_cache->k_buf = k_buf;
    out_cache->v_buf = v_buf;
    out_cache->pos_buf = pos_buf;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gemma4_apply_rope_f64(const double *in,
                                               uint32_t head_dim,
                                               int32_t position,
                                               double rope_theta,
                                               double partial_factor,
                                               double *out) {
    uint32_t rot_dim;
    uint32_t half_rot;
    uint32_t i;
    if (in == NULL || out == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (head_dim == 0u || (head_dim % 2u) != 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (position < 0 || !ikc_fop_is_finite_f64(rope_theta) || rope_theta <= 0.0 ||
        !ikc_fop_is_finite_f64(partial_factor) || partial_factor <= 0.0 || partial_factor > 1.0) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (!fop_check_finite_f64_arr(in, (size_t)head_dim)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    rot_dim = (uint32_t)((double)head_dim * partial_factor);
    rot_dim &= ~1u; /* even */
    half_rot = rot_dim / 2u;

    for (i = 0u; i < half_rot; ++i) {
        double exponent = (2.0 * (double)i) / (double)(rot_dim > 0u ? rot_dim : 1u);
        double inv_freq = 1.0 / fop_pow_f64(rope_theta, exponent);
        double angle = (double)position * inv_freq;
        double s = ikc_fop_sin_f64(angle);
        double c = ikc_fop_cos_f64(angle);
        double x0 = in[i];
        double x1 = in[i + half_rot];
        out[i]            = ikc_fop_mac_f64(x0 * c, -x1, s);
        out[i + half_rot] = ikc_fop_mac_f64(x0 * s,  x1, c);
    }
    for (i = rot_dim; i < head_dim; ++i) {
        out[i] = in[i];
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gemma4_cache_append_f64(const ikc_fop_gemma4_attn_params_t *p,
                                                 ikc_fop_gemma4_kv_cache_t *cache,
                                                 const double *k_tok,
                                                 const double *v_tok,
                                                 int32_t pos) {
    ikc_fop_status_t st = ikc_fop_gemma4_attn_validate(p);
    size_t tok_elems;
    uint32_t slot;
    uint32_t h;
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (cache == NULL || k_tok == NULL || v_tok == NULL ||
        cache->k_buf == NULL || cache->v_buf == NULL || cache->pos_buf == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (cache->head_dim != p->head_dim || cache->num_kv_heads != p->num_kv_heads ||
        cache->is_swa != p->is_swa || cache->capacity != p->kv_capacity) {
        return IKC_FOP_ERR_CKPT_MISMATCH;
    }
    if (pos < 0) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (p->is_swa == 0u && cache->count >= cache->capacity) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    tok_elems = (size_t)p->num_kv_heads * (size_t)p->head_dim;
    if (!fop_check_finite_f64_arr(k_tok, tok_elems) ||
        !fop_check_finite_f64_arr(v_tok, tok_elems)) {
        return IKC_FOP_ERR_NONFINITE;
    }

    slot = cache->head;
    for (h = 0u; h < p->num_kv_heads; ++h) {
        const double *ks = k_tok + (size_t)h * (size_t)p->head_dim;
        const double *vs = v_tok + (size_t)h * (size_t)p->head_dim;
        double *kd = cache->k_buf + (((size_t)slot * (size_t)p->num_kv_heads + (size_t)h) * (size_t)p->head_dim);
        double *vd = cache->v_buf + (((size_t)slot * (size_t)p->num_kv_heads + (size_t)h) * (size_t)p->head_dim);
        if (p->apply_rope != 0u) {
            st = ikc_fop_gemma4_apply_rope_f64(ks, p->head_dim, pos,
                                               p->rope_theta, p->rope_partial_factor, kd);
            if (st != IKC_FOP_OK) {
                return st;
            }
        } else {
            fop_memcopy(kd, ks, (size_t)p->head_dim * sizeof(double));
        }
        fop_memcopy(vd, vs, (size_t)p->head_dim * sizeof(double));
    }
    cache->pos_buf[slot] = pos;
    cache->head = (cache->head + 1u) % cache->capacity;
    if (cache->count < cache->capacity) {
        cache->count += 1u;
    }
    cache->total_tokens += 1u;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gemma4_attend_token_f64(const ikc_fop_gemma4_attn_params_t *p,
                                                 const ikc_fop_gemma4_kv_cache_t *cache,
                                                 const double *q_tok,
                                                 int32_t query_pos,
                                                 double *out_f64) {
    ikc_fop_status_t st = ikc_fop_gemma4_attn_validate(p);
    double q_rot[IKC_FOP_GEMMA4_HD_GLOBAL];
    uint32_t group;
    double scale;
    uint32_t qh;
    uint32_t i;
    uint32_t d;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (cache == NULL || q_tok == NULL || out_f64 == NULL ||
        cache->k_buf == NULL || cache->v_buf == NULL || cache->pos_buf == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (cache->head_dim != p->head_dim || cache->num_kv_heads != p->num_kv_heads ||
        cache->is_swa != p->is_swa || cache->capacity != p->kv_capacity) {
        return IKC_FOP_ERR_CKPT_MISMATCH;
    }
    if (cache->count == 0u || query_pos < 0) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!fop_check_finite_f64_arr(q_tok, (size_t)p->num_q_heads * (size_t)p->head_dim)) {
        return IKC_FOP_ERR_NONFINITE;
    }

    group = p->num_q_heads / p->num_kv_heads;
    scale = (p->attn_scale > 0.0) ? p->attn_scale : (1.0 / ikc_fop_sqrt_f64((double)p->head_dim));

    for (qh = 0u; qh < p->num_q_heads; ++qh) {
        uint32_t kvh = qh / group;
        const double *q_src = q_tok + (size_t)qh * (size_t)p->head_dim;
        const double *q_use = q_src;
        double m = 0.0;
        double denom = 0.0;
        int have_any = 0;
        double *o_row = out_f64 + (size_t)qh * (size_t)p->head_dim;

        if (p->apply_rope != 0u) {
            st = ikc_fop_gemma4_apply_rope_f64(q_src, p->head_dim, query_pos,
                                               p->rope_theta, p->rope_partial_factor, q_rot);
            if (st != IKC_FOP_OK) {
                return st;
            }
            q_use = q_rot;
        }
        for (d = 0u; d < p->head_dim; ++d) {
            o_row[d] = 0.0;
        }

        /* Walk in exact chronological logical order (oldest -> newest) so
         * checkpoint-restored ring slot index does NOT perturb FP order! */
        for (i = 0u; i < cache->count; ++i) {
            uint32_t oldest = (cache->count == cache->capacity) ? cache->head : 0u;
            uint32_t slot = (oldest + i) % cache->capacity;
            int32_t kpos = cache->pos_buf[slot];
            const double *k_row;
            const double *v_row;
            double score = 0.0;
            if (kpos > query_pos) {
                continue;
            }
            if (p->is_swa != 0u && (uint32_t)(query_pos - kpos) >= p->swa_window) {
                continue;
            }
            k_row = cache->k_buf + (((size_t)slot * (size_t)p->num_kv_heads + (size_t)kvh) * (size_t)p->head_dim);
            v_row = cache->v_buf + (((size_t)slot * (size_t)p->num_kv_heads + (size_t)kvh) * (size_t)p->head_dim);
            for (d = 0u; d < p->head_dim; ++d) {
                score = ikc_fop_mac_f64(score, q_use[d], k_row[d]);
            }
            score *= scale;
            if (have_any == 0) {
                m = score;
                denom = 1.0;
                for (d = 0u; d < p->head_dim; ++d) {
                    o_row[d] = v_row[d];
                }
                have_any = 1;
            } else if (score > m) {
                double corr = ikc_fop_exp_f64(m - score);
                denom = denom * corr + 1.0;
                for (d = 0u; d < p->head_dim; ++d) {
                    o_row[d] = o_row[d] * corr + v_row[d];
                }
                m = score;
            } else {
                double wt = ikc_fop_exp_f64(score - m);
                denom += wt;
                for (d = 0u; d < p->head_dim; ++d) {
                    o_row[d] = ikc_fop_mac_f64(o_row[d], wt, v_row[d]);
                }
            }
        }
        if (have_any == 0 || !ikc_fop_is_finite_f64(denom) || denom <= 0.0) {
            return IKC_FOP_ERR_BAD_SHAPE;
        }
        for (d = 0u; d < p->head_dim; ++d) {
            o_row[d] /= denom;
        }
    }
    return IKC_FOP_OK;
}

static uint32_t fop_g4_crc(const double *k_buf, const double *v_buf,
                           const int32_t *pos_buf, size_t kv_elems, size_t cap) {
    uint32_t crc = 0u;
    crc = ikc_fop_crc32c(crc, k_buf, kv_elems * sizeof(double));
    crc = ikc_fop_crc32c(crc, v_buf, kv_elems * sizeof(double));
    crc = ikc_fop_crc32c(crc, pos_buf, cap * sizeof(int32_t));
    return crc;
}

ikc_fop_status_t ikc_fop_gemma4_ckpt_save(const ikc_fop_gemma4_kv_cache_t *cache,
                                          double *k_snap,
                                          double *v_snap,
                                          int32_t *pos_snap,
                                          size_t kv_snap_elems,
                                          size_t pos_snap_elems,
                                          ikc_fop_gemma4_ckpt_t *out_ckpt) {
    size_t kv_elems;
    if (cache == NULL || k_snap == NULL || v_snap == NULL ||
        pos_snap == NULL || out_ckpt == NULL ||
        cache->k_buf == NULL || cache->v_buf == NULL || cache->pos_buf == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (!fop_mul_size((size_t)cache->capacity, (size_t)cache->num_kv_heads, &kv_elems) ||
        !fop_mul_size(kv_elems, (size_t)cache->head_dim, &kv_elems)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (kv_snap_elems < kv_elems || pos_snap_elems < (size_t)cache->capacity) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    fop_memcopy(k_snap, cache->k_buf, kv_elems * sizeof(double));
    fop_memcopy(v_snap, cache->v_buf, kv_elems * sizeof(double));
    fop_memcopy(pos_snap, cache->pos_buf, (size_t)cache->capacity * sizeof(int32_t));

    out_ckpt->magic = IKC_FOP_G4_CKPT_MAGIC;
    out_ckpt->head_dim = cache->head_dim;
    out_ckpt->num_kv_heads = cache->num_kv_heads;
    out_ckpt->capacity = cache->capacity;
    out_ckpt->swa_window = cache->swa_window;
    out_ckpt->total_tokens = cache->total_tokens;
    out_ckpt->count = cache->count;
    out_ckpt->head = cache->head;
    out_ckpt->shared_kv_src_layer = cache->shared_kv_src_layer;
    out_ckpt->data_crc32c = fop_g4_crc(k_snap, v_snap, pos_snap, kv_elems, (size_t)cache->capacity);
    out_ckpt->is_swa = cache->is_swa;
    out_ckpt->reserved[0] = 0u;
    out_ckpt->reserved[1] = 0u;
    out_ckpt->reserved[2] = 0u;
    out_ckpt->k_snap = k_snap;
    out_ckpt->v_snap = v_snap;
    out_ckpt->pos_snap = pos_snap;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gemma4_ckpt_restore(const ikc_fop_gemma4_attn_params_t *p,
                                             const ikc_fop_gemma4_ckpt_t *ckpt,
                                             ikc_fop_gemma4_kv_cache_t *dst_cache) {
    ikc_fop_status_t st = ikc_fop_gemma4_attn_validate(p);
    size_t kv_elems;
    uint32_t crc;
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (ckpt == NULL || dst_cache == NULL ||
        ckpt->k_snap == NULL || ckpt->v_snap == NULL || ckpt->pos_snap == NULL ||
        dst_cache->k_buf == NULL || dst_cache->v_buf == NULL || dst_cache->pos_buf == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (ckpt->magic != IKC_FOP_G4_CKPT_MAGIC) {
        return IKC_FOP_ERR_BAD_MAGIC;
    }
    /* Strict guard against head_dim 256 vs 512 / SWA vs Global mismatch (llama.cpp#22527/#21769). */
    if (ckpt->head_dim != p->head_dim ||
        ckpt->num_kv_heads != p->num_kv_heads ||
        ckpt->is_swa != p->is_swa ||
        ckpt->swa_window != p->swa_window ||
        ckpt->capacity != p->kv_capacity ||
        ckpt->shared_kv_src_layer != p->shared_kv_src_layer ||
        dst_cache->head_dim != p->head_dim ||
        dst_cache->capacity != p->kv_capacity) {
        return IKC_FOP_ERR_CKPT_MISMATCH;
    }
    if (ckpt->count > ckpt->capacity || ckpt->head >= ckpt->capacity) {
        return IKC_FOP_ERR_OOB_INDEX;
    }
    kv_elems = (size_t)ckpt->capacity * (size_t)ckpt->num_kv_heads * (size_t)ckpt->head_dim;
    crc = fop_g4_crc(ckpt->k_snap, ckpt->v_snap, ckpt->pos_snap, kv_elems, (size_t)ckpt->capacity);
    if (crc != ckpt->data_crc32c) {
        return IKC_FOP_ERR_CRC_MISMATCH;
    }
    fop_memcopy(dst_cache->k_buf, ckpt->k_snap, kv_elems * sizeof(double));
    fop_memcopy(dst_cache->v_buf, ckpt->v_snap, kv_elems * sizeof(double));
    fop_memcopy(dst_cache->pos_buf, ckpt->pos_snap, (size_t)ckpt->capacity * sizeof(int32_t));
    dst_cache->total_tokens = ckpt->total_tokens;
    dst_cache->count = ckpt->count;
    dst_cache->head = ckpt->head;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_gemma4_ple_f64(const ikc_fop_gemma4_ple_params_t *p,
                                        const double *hidden_in,
                                        const double *ple_embed,
                                        const double *ple_proj_w,
                                        const double *rms_w,
                                        double *out_f64,
                                        double *scratch_proj,
                                        size_t scratch_elems) {
    size_t w_elems;
    double mean_sq = 0.0;
    double inv_rms;
    double inv_sqrt_h;
    double inv_sqrt_2;
    uint32_t i;
    uint32_t j;

    if (p == NULL || hidden_in == NULL || ple_embed == NULL ||
        ple_proj_w == NULL || rms_w == NULL || out_f64 == NULL || scratch_proj == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (p->hidden_dim == 0u || p->ple_dim == 0u) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (p->include_hidden_residual > 1u || p->is_ple_host_mapped > 1u ||
        p->reserved[0] != 0u || p->reserved[1] != 0u) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (p->include_hidden_residual != 0u && p->ple_dim != p->hidden_dim) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!ikc_fop_is_finite_f64(p->rms_eps) || p->rms_eps <= 0.0) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (scratch_elems < (size_t)p->ple_dim) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    if (!fop_mul_size((size_t)p->ple_dim, (size_t)p->hidden_dim, &w_elems)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    if (!fop_check_finite_f64_arr(hidden_in, (size_t)p->hidden_dim) ||
        !fop_check_finite_f64_arr(ple_embed, (size_t)p->ple_dim) ||
        !fop_check_finite_f64_arr(ple_proj_w, w_elems) ||
        !fop_check_finite_f64_arr(rms_w, (size_t)p->ple_dim)) {
        return IKC_FOP_ERR_NONFINITE;
    }

    /* 1. proj = per_layer_model_proj @ hidden_in */
    for (i = 0u; i < p->ple_dim; ++i) {
        double acc = 0.0;
        const double *row = ple_proj_w + (size_t)i * (size_t)p->hidden_dim;
        for (j = 0u; j < p->hidden_dim; ++j) {
            acc = ikc_fop_mac_f64(acc, row[j], hidden_in[j]);
        }
        scratch_proj[i] = acc;
        mean_sq = ikc_fop_mac_f64(mean_sq, acc, acc);
    }

    /* 2. RMSNorm(proj, rms_w, rms_eps) * (1 / sqrt(hidden_dim)) */
    mean_sq /= (double)p->ple_dim;
    inv_rms = 1.0 / ikc_fop_sqrt_f64(mean_sq + p->rms_eps);
    inv_sqrt_h = 1.0 / ikc_fop_sqrt_f64((double)p->hidden_dim);
    inv_sqrt_2 = 1.0 / ikc_fop_sqrt_f64(2.0);

    for (i = 0u; i < p->ple_dim; ++i) {
        double normed = (scratch_proj[i] * inv_rms) * rms_w[i] * inv_sqrt_h;
        double sum = normed + ple_embed[i];
        if (p->include_hidden_residual != 0u) {
            sum = hidden_in[i] + sum;
        }
        out_f64[i] = sum * inv_sqrt_2;
    }
    return IKC_FOP_OK;
}

/* =========================================================================
 * Operator 4: IKC-LORA-GGUF
 * ========================================================================= */

ikc_fop_status_t ikc_fop_q4k_unpack_scale_min(const uint8_t scales12[12],
                                              uint8_t sc_out[8],
                                              uint8_t mn_out[8]) {
    uint32_t j;
    if (scales12 == NULL || sc_out == NULL || mn_out == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    for (j = 0u; j < 4u; ++j) {
        sc_out[j] = (uint8_t)(scales12[j] & 63u);
        mn_out[j] = (uint8_t)(scales12[j + 4u] & 63u);
    }
    for (j = 4u; j < 8u; ++j) {
        sc_out[j] = (uint8_t)((scales12[j + 4u] & 0x0Fu) | (((uint32_t)scales12[j - 4u] >> 6u) << 4u));
        mn_out[j] = (uint8_t)(((uint32_t)scales12[j + 4u] >> 4u) | (((uint32_t)scales12[j] >> 6u) << 4u));
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_q4k_dequant_block_f64(const uint8_t block[IKC_FOP_Q4K_SUPERBLOCK_BYTES],
                                               double dst256[IKC_FOP_Q4K_SUPERBLOCK_ELEMS]) {
    uint16_t d_bits;
    uint16_t dmin_bits;
    double d;
    double dmin;
    uint8_t sc[8];
    uint8_t mn[8];
    const uint8_t *qs;
    uint32_t is = 0u;
    uint32_t group;
    uint32_t l;

    if (block == NULL || dst256 == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    d_bits = (uint16_t)((uint16_t)block[0] | ((uint16_t)block[1] << 8));
    dmin_bits = (uint16_t)((uint16_t)block[2] | ((uint16_t)block[3] << 8));
    if (!ikc_fop_fp16_is_finite(d_bits) || !ikc_fop_fp16_is_finite(dmin_bits)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    d = ikc_fop_fp16_to_f64(d_bits);
    dmin = ikc_fop_fp16_to_f64(dmin_bits);
    (void)ikc_fop_q4k_unpack_scale_min(block + 4u, sc, mn);
    qs = block + 16u;

    for (group = 0u; group < 4u; ++group) {
        double d1 = d * (double)sc[is];
        double m1 = dmin * (double)mn[is];
        double d2 = d * (double)sc[is + 1u];
        double m2 = dmin * (double)mn[is + 1u];
        const uint8_t *qg = qs + group * 32u;
        double *out = dst256 + group * 64u;
        for (l = 0u; l < 32u; ++l) {
            double q_lo = (double)(qg[l] & 0x0Fu);
            double q_hi = (double)(qg[l] >> 4);
            out[l]       = ikc_fop_mac_f64(-m1, d1, q_lo);
            out[l + 32u] = ikc_fop_mac_f64(-m2, d2, q_hi);
        }
        is += 2u;
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_lora_validate(const ikc_fop_lora_params_t *p) {
    uint32_t s;
    if (p == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    /* Explicit non-disabled FlashAttention invariant (ik_llama.cpp#2867). */
    if (p->preserve_flash_attn != 1u) {
        return IKC_FOP_ERR_CONTRACT_VIOLATION;
    }
    if (p->batch_m == 0u || p->in_k == 0u || p->rank == 0u ||
        p->num_adapters == 0u || p->num_slices == 0u || p->num_slices > IKC_FOP_LORA_MAX_SLICES) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (p->base_is_q4k > 1u || p->reserved[0] != 0u || p->reserved[1] != 0u) {
        return IKC_FOP_ERR_INVALID_ARG;
    }
    if (p->base_is_q4k != 0u && (p->in_k % IKC_FOP_Q4K_SUPERBLOCK_ELEMS) != 0u) {
        return IKC_FOP_ERR_BAD_ALIGN;
    }
    if (!ikc_fop_is_finite_f64(p->alpha)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    for (s = 0u; s < p->num_slices; ++s) {
        if (p->slice_n[s] == 0u) {
            return IKC_FOP_ERR_BAD_SHAPE;
        }
    }
    return IKC_FOP_OK;
}

static ikc_fop_status_t fop_lora_dot_w_row(const void *w_base,
                                           uint32_t row_idx,
                                           uint32_t in_k,
                                           uint8_t base_is_q4k,
                                           const double *x_row,
                                           double *out_dot) {
    double acc = 0.0;
    if (base_is_q4k == 0u) {
        const double *w_row = ((const double *)w_base) + (size_t)row_idx * (size_t)in_k;
        uint32_t k;
        for (k = 0u; k < in_k; ++k) {
            if (!ikc_fop_is_finite_f64(w_row[k])) {
                return IKC_FOP_ERR_NONFINITE;
            }
            acc = ikc_fop_mac_f64(acc, w_row[k], x_row[k]);
        }
    } else {
        uint32_t nblk = in_k / IKC_FOP_Q4K_SUPERBLOCK_ELEMS;
        const uint8_t *w_row = ((const uint8_t *)w_base) +
                               (size_t)row_idx * (size_t)nblk * IKC_FOP_Q4K_SUPERBLOCK_BYTES;
        uint32_t b;
        uint32_t i;
        double dq[IKC_FOP_Q4K_SUPERBLOCK_ELEMS];
        for (b = 0u; b < nblk; ++b) {
            ikc_fop_status_t st = ikc_fop_q4k_dequant_block_f64(
                w_row + (size_t)b * IKC_FOP_Q4K_SUPERBLOCK_BYTES, dq);
            if (st != IKC_FOP_OK) {
                return st;
            }
            for (i = 0u; i < IKC_FOP_Q4K_SUPERBLOCK_ELEMS; ++i) {
                acc = ikc_fop_mac_f64(acc, dq[i], x_row[(size_t)b * IKC_FOP_Q4K_SUPERBLOCK_ELEMS + (size_t)i]);
            }
        }
    }
    *out_dot = acc;
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_lora_separate_f64(const ikc_fop_lora_params_t *p,
                                           const double *x,
                                           const void *const *w_slices,
                                           const double *const *lora_a_slices,
                                           const double *const *lora_b_slices,
                                           const uint32_t *req_adapter_idx_opt,
                                           double *out_f64,
                                           double *scratch_z,
                                           size_t scratch_z_elems) {
    ikc_fop_status_t st = ikc_fop_lora_validate(p);
    uint32_t total_n = 0u;
    uint32_t s;
    uint32_t m;
    double scale;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (x == NULL || w_slices == NULL || lora_a_slices == NULL ||
        lora_b_slices == NULL || out_f64 == NULL || scratch_z == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (scratch_z_elems < (size_t)p->rank) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    if (!fop_check_finite_f64_arr(x, (size_t)p->batch_m * (size_t)p->in_k)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    for (s = 0u; s < p->num_slices; ++s) {
        if (w_slices[s] == NULL || lora_a_slices[s] == NULL || lora_b_slices[s] == NULL) {
            return IKC_FOP_ERR_NULL_PTR;
        }
        if (!fop_check_finite_f64_arr(lora_a_slices[s], (size_t)p->num_adapters * (size_t)p->rank * (size_t)p->in_k) ||
            !fop_check_finite_f64_arr(lora_b_slices[s], (size_t)p->num_adapters * (size_t)p->slice_n[s] * (size_t)p->rank)) {
            return IKC_FOP_ERR_NONFINITE;
        }
        total_n += p->slice_n[s];
    }
    if (req_adapter_idx_opt != NULL) {
        for (m = 0u; m < p->batch_m; ++m) {
            uint32_t aid = req_adapter_idx_opt[m];
            if (aid != IKC_FOP_LORA_NO_ADAPTER && aid >= p->num_adapters) {
                return IKC_FOP_ERR_OOB_INDEX;
            }
        }
    }

    scale = p->alpha / (double)p->rank;
    for (m = 0u; m < p->batch_m; ++m) {
        uint32_t aid = (req_adapter_idx_opt != NULL) ? req_adapter_idx_opt[m] : 0u;
        const double *xm = x + (size_t)m * (size_t)p->in_k;
        uint32_t n_off = 0u;

        for (s = 0u; s < p->num_slices; ++s) {
            uint32_t ns = p->slice_n[s];
            uint32_t n;
            uint32_t r;
            uint32_t k;

            if (aid != IKC_FOP_LORA_NO_ADAPTER) {
                const double *a_mat = lora_a_slices[s] + (size_t)aid * (size_t)p->rank * (size_t)p->in_k;
                for (r = 0u; r < p->rank; ++r) {
                    double z = 0.0;
                    for (k = 0u; k < p->in_k; ++k) {
                        z = ikc_fop_mac_f64(z, a_mat[(size_t)r * (size_t)p->in_k + (size_t)k], xm[k]);
                    }
                    scratch_z[r] = z;
                }
            }
            for (n = 0u; n < ns; ++n) {
                double base_val = 0.0;
                double delta = 0.0;
                st = fop_lora_dot_w_row(w_slices[s], n, p->in_k, p->base_is_q4k, xm, &base_val);
                if (st != IKC_FOP_OK) {
                    return st;
                }
                if (aid != IKC_FOP_LORA_NO_ADAPTER) {
                    const double *b_row = lora_b_slices[s] +
                                          (((size_t)aid * (size_t)ns + (size_t)n) * (size_t)p->rank);
                    for (r = 0u; r < p->rank; ++r) {
                        delta = ikc_fop_mac_f64(delta, b_row[r], scratch_z[r]);
                    }
                    delta *= scale;
                }
                out_f64[(size_t)m * (size_t)total_n + (size_t)(n_off + n)] = base_val + delta;
            }
            n_off += ns;
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_lora_shared_merge_f64(const ikc_fop_lora_params_t *p,
                                               const double *x,
                                               const void *w_merged,
                                               const double *lora_a_shared,
                                               const double *lora_b_merged,
                                               const uint32_t *req_adapter_idx_opt,
                                               double *out_f64,
                                               double *scratch_z,
                                               size_t scratch_z_elems) {
    ikc_fop_status_t st = ikc_fop_lora_validate(p);
    uint32_t total_n = 0u;
    uint32_t s;
    uint32_t m;
    double scale;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (x == NULL || w_merged == NULL || lora_a_shared == NULL ||
        lora_b_merged == NULL || out_f64 == NULL || scratch_z == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (scratch_z_elems < (size_t)p->rank) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    for (s = 0u; s < p->num_slices; ++s) {
        total_n += p->slice_n[s];
    }
    if (!fop_check_finite_f64_arr(x, (size_t)p->batch_m * (size_t)p->in_k) ||
        !fop_check_finite_f64_arr(lora_a_shared, (size_t)p->num_adapters * (size_t)p->rank * (size_t)p->in_k) ||
        !fop_check_finite_f64_arr(lora_b_merged, (size_t)p->num_adapters * (size_t)total_n * (size_t)p->rank)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    if (req_adapter_idx_opt != NULL) {
        for (m = 0u; m < p->batch_m; ++m) {
            uint32_t aid = req_adapter_idx_opt[m];
            if (aid != IKC_FOP_LORA_NO_ADAPTER && aid >= p->num_adapters) {
                return IKC_FOP_ERR_OOB_INDEX;
            }
        }
    }

    scale = p->alpha / (double)p->rank;
    for (m = 0u; m < p->batch_m; ++m) {
        uint32_t aid = (req_adapter_idx_opt != NULL) ? req_adapter_idx_opt[m] : 0u;
        const double *xm = x + (size_t)m * (size_t)p->in_k;
        uint32_t n;
        uint32_t r;
        uint32_t k;

        /* Shared projection A_shared @ x computed ONCE across all merged slices. */
        if (aid != IKC_FOP_LORA_NO_ADAPTER) {
            const double *a_mat = lora_a_shared + (size_t)aid * (size_t)p->rank * (size_t)p->in_k;
            for (r = 0u; r < p->rank; ++r) {
                double z = 0.0;
                for (k = 0u; k < p->in_k; ++k) {
                    z = ikc_fop_mac_f64(z, a_mat[(size_t)r * (size_t)p->in_k + (size_t)k], xm[k]);
                }
                scratch_z[r] = z;
            }
        }
        for (n = 0u; n < total_n; ++n) {
            double base_val = 0.0;
            double delta = 0.0;
            st = fop_lora_dot_w_row(w_merged, n, p->in_k, p->base_is_q4k, xm, &base_val);
            if (st != IKC_FOP_OK) {
                return st;
            }
            if (aid != IKC_FOP_LORA_NO_ADAPTER) {
                const double *b_row = lora_b_merged +
                                      (((size_t)aid * (size_t)total_n + (size_t)n) * (size_t)p->rank);
                for (r = 0u; r < p->rank; ++r) {
                    delta = ikc_fop_mac_f64(delta, b_row[r], scratch_z[r]);
                }
                delta *= scale;
            }
            out_f64[(size_t)m * (size_t)total_n + (size_t)n] = base_val + delta;
        }
    }
    return IKC_FOP_OK;
}

/* =========================================================================
 * Operator 5: IKC-LOOPED-CDB
 * ========================================================================= */

ikc_fop_status_t ikc_fop_loop_validate(const ikc_fop_loop_params_t *p,
                                       const uint32_t *start_loop,
                                       const uint32_t *end_loop) {
    uint32_t r;
    uint32_t i;
    if (p == NULL || start_loop == NULL || end_loop == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (p->num_tokens == 0u || p->hidden_dim == 0u || p->ffn_dim == 0u ||
        p->num_loops == 0u || p->num_loops > IKC_FOP_LOOP_MAX_DEPTH) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    for (r = 0u; r < p->num_loops; ++r) {
        uint32_t kv_src = p->reuse_kv_from_loop[r];
        uint32_t sp_src = p->reuse_sparse_from_loop[r];
        if (kv_src != IKC_FOP_LOOP_NO_REUSE && kv_src >= r) {
            return IKC_FOP_ERR_CONTRACT_VIOLATION;
        }
        if (sp_src != IKC_FOP_LOOP_NO_REUSE && sp_src >= r) {
            return IKC_FOP_ERR_CONTRACT_VIOLATION;
        }
    }
    for (i = 0u; i < p->num_tokens; ++i) {
        if (start_loop[i] > end_loop[i] || end_loop[i] > p->num_loops) {
            return IKC_FOP_ERR_OOB_INDEX;
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_loop_scratch_bytes(const ikc_fop_loop_params_t *p,
                                            size_t *out_bytes) {
    size_t bf;
    size_t bh;
    size_t ids_bytes;
    size_t total;
    if (p == NULL || out_bytes == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (p->num_tokens == 0u || p->hidden_dim == 0u || p->ffn_dim == 0u ||
        p->num_loops == 0u || p->num_loops > IKC_FOP_LOOP_MAX_DEPTH) {
        return IKC_FOP_ERR_BAD_SHAPE;
    }
    if (!fop_mul_size((size_t)p->num_tokens, (size_t)p->ffn_dim, &bf) ||
        !fop_mul_size((size_t)p->num_tokens, (size_t)p->hidden_dim, &bh) ||
        !fop_mul_size((size_t)p->num_tokens, sizeof(uint32_t), &ids_bytes) ||
        !fop_add_size(bf, bh, &total) ||
        !fop_add_size(total, (size_t)p->num_tokens, &total) ||
        !fop_mul_size(total, sizeof(double), &total) ||
        !fop_add_size(total, fop_align_up(ids_bytes, 8u), &total) ||
        !fop_add_size(total, 64u, &total)) {
        return IKC_FOP_ERR_OVERFLOW;
    }
    *out_bytes = total;
    return IKC_FOP_OK;
}

static void fop_loop_token_step(uint32_t hidden_dim,
                                uint32_t ffn_dim,
                                uint32_t loop_idx,
                                const double *h_cur,
                                const double *w_in,
                                const double *b_in,
                                const double *w_out,
                                const double *w_gate,
                                const double *b_gate,
                                double *act_tmp,
                                double *delta_out) {
    uint32_t d;
    uint32_t k;
    double g_lin = b_gate[loop_idx];
    double g_val;
    const double *wg = w_gate + (size_t)loop_idx * (size_t)hidden_dim;

    for (d = 0u; d < ffn_dim; ++d) {
        double acc = b_in[d];
        const double *row = w_in + (size_t)d * (size_t)hidden_dim;
        for (k = 0u; k < hidden_dim; ++k) {
            acc = ikc_fop_mac_f64(acc, row[k], h_cur[k]);
        }
        act_tmp[d] = ikc_fop_silu_f64(acc);
    }
    for (k = 0u; k < hidden_dim; ++k) {
        g_lin = ikc_fop_mac_f64(g_lin, wg[k], h_cur[k]);
    }
    g_val = ikc_fop_sigmoid_f64(g_lin);
    for (k = 0u; k < hidden_dim; ++k) {
        double f_val = 0.0;
        const double *row = w_out + (size_t)k * (size_t)ffn_dim;
        for (d = 0u; d < ffn_dim; ++d) {
            f_val = ikc_fop_mac_f64(f_val, row[d], act_tmp[d]);
        }
        delta_out[k] = g_val * f_val;
    }
}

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
                                             size_t scratch_bytes) {
    ikc_fop_status_t st = ikc_fop_loop_validate(p, start_loop, end_loop);
    size_t need = 0u;
    double *act_tmp;
    double *delta_tmp;
    uint32_t i;
    uint32_t r;
    uint32_t k;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (h_init == NULL || w_in == NULL || b_in == NULL || w_out == NULL ||
        w_gate == NULL || b_gate == NULL || h_out == NULL || scratch == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    st = ikc_fop_loop_scratch_bytes(p, &need);
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (scratch_bytes < need) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    if (!fop_check_finite_f64_arr(h_init, (size_t)p->num_tokens * (size_t)p->hidden_dim) ||
        !fop_check_finite_f64_arr(w_in, (size_t)p->ffn_dim * (size_t)p->hidden_dim) ||
        !fop_check_finite_f64_arr(b_in, (size_t)p->ffn_dim) ||
        !fop_check_finite_f64_arr(w_out, (size_t)p->hidden_dim * (size_t)p->ffn_dim) ||
        !fop_check_finite_f64_arr(w_gate, (size_t)p->num_loops * (size_t)p->hidden_dim) ||
        !fop_check_finite_f64_arr(b_gate, (size_t)p->num_loops)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    {
        uint8_t *raw = (uint8_t *)scratch;
        size_t pad = 0u;
#ifdef UINTPTR_MAX
        size_t mis = (size_t)(((uintptr_t)raw) & 7u);
        if (mis != 0u) {
            pad = 8u - mis;
        }
#endif
        act_tmp = (double *)(raw + pad);
        delta_tmp = act_tmp + (size_t)p->ffn_dim;
    }

    for (i = 0u; i < p->num_tokens; ++i) {
        double *h_row = h_out + (size_t)i * (size_t)p->hidden_dim;
        fop_memcopy(h_row, h_init + (size_t)i * (size_t)p->hidden_dim,
                    (size_t)p->hidden_dim * sizeof(double));
        for (r = start_loop[i]; r < end_loop[i]; ++r) {
            fop_loop_token_step(p->hidden_dim, p->ffn_dim, r, h_row,
                                w_in, b_in, w_out, w_gate, b_gate,
                                act_tmp, delta_tmp);
            for (k = 0u; k < p->hidden_dim; ++k) {
                h_row[k] += delta_tmp[k];
            }
        }
    }
    return IKC_FOP_OK;
}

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
                                      size_t scratch_bytes) {
    ikc_fop_status_t st = ikc_fop_loop_validate(p, start_loop, end_loop);
    size_t need = 0u;
    double *act_batch;
    double *delta_batch;
    double *gate_batch;
    uint32_t *active_ids;
    uint32_t i;
    uint32_t wave;
    uint32_t d;
    uint32_t k;

    if (st != IKC_FOP_OK) {
        return st;
    }
    if (h_init == NULL || w_in == NULL || b_in == NULL || w_out == NULL ||
        w_gate == NULL || b_gate == NULL || h_out == NULL || scratch == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    st = ikc_fop_loop_scratch_bytes(p, &need);
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (scratch_bytes < need) {
        return IKC_FOP_ERR_BUFFER_TOO_SMALL;
    }
    if (!fop_check_finite_f64_arr(h_init, (size_t)p->num_tokens * (size_t)p->hidden_dim) ||
        !fop_check_finite_f64_arr(w_in, (size_t)p->ffn_dim * (size_t)p->hidden_dim) ||
        !fop_check_finite_f64_arr(b_in, (size_t)p->ffn_dim) ||
        !fop_check_finite_f64_arr(w_out, (size_t)p->hidden_dim * (size_t)p->ffn_dim) ||
        !fop_check_finite_f64_arr(w_gate, (size_t)p->num_loops * (size_t)p->hidden_dim) ||
        !fop_check_finite_f64_arr(b_gate, (size_t)p->num_loops)) {
        return IKC_FOP_ERR_NONFINITE;
    }

    {
        uint8_t *raw = (uint8_t *)scratch;
        size_t pad = 0u;
#ifdef UINTPTR_MAX
        size_t mis = (size_t)(((uintptr_t)raw) & 7u);
        if (mis != 0u) {
            pad = 8u - mis;
        }
#endif
        act_batch   = (double *)(raw + pad);
        delta_batch = act_batch + (size_t)p->num_tokens * (size_t)p->ffn_dim;
        gate_batch  = delta_batch + (size_t)p->num_tokens * (size_t)p->hidden_dim;
        active_ids  = (uint32_t *)(gate_batch + (size_t)p->num_tokens);
    }

    fop_memcopy(h_out, h_init, (size_t)p->num_tokens * (size_t)p->hidden_dim * sizeof(double));
    if (out_deltas_opt != NULL) {
        fop_memzero(out_deltas_opt,
                    (size_t)p->num_tokens * (size_t)p->num_loops * (size_t)p->hidden_dim * sizeof(double));
    }

    /* Compact-Delta / Continuous Depth-wise Batching across heterogeneous [start, end):
     * wave w executes every token whose step index (start[i] + w) < end[i] together
     * against shared (W_in, b_in, W_out) in one compact batch with per-token loop gate r. */
    for (wave = 0u; wave < p->num_loops; ++wave) {
        uint32_t n_act = 0u;
        uint32_t a;
        for (i = 0u; i < p->num_tokens; ++i) {
            if (start_loop[i] + wave < end_loop[i]) {
                active_ids[n_act] = i;
                n_act += 1u;
            }
        }
        if (n_act == 0u) {
            break;
        }

        /* Shared W_in + b_in + SiLU across compacted active batch */
        for (a = 0u; a < n_act; ++a) {
            uint32_t tid = active_ids[a];
            const double *h_row = h_out + (size_t)tid * (size_t)p->hidden_dim;
            double *act_row = act_batch + (size_t)a * (size_t)p->ffn_dim;
            for (d = 0u; d < p->ffn_dim; ++d) {
                double acc = b_in[d];
                const double *row = w_in + (size_t)d * (size_t)p->hidden_dim;
                for (k = 0u; k < p->hidden_dim; ++k) {
                    acc = ikc_fop_mac_f64(acc, row[k], h_row[k]);
                }
                act_row[d] = ikc_fop_silu_f64(acc);
            }
        }

        /* Per-token depth-specific gate g_r(h^(r)) */
        for (a = 0u; a < n_act; ++a) {
            uint32_t tid = active_ids[a];
            uint32_t r = start_loop[tid] + wave;
            const double *h_row = h_out + (size_t)tid * (size_t)p->hidden_dim;
            const double *wg = w_gate + (size_t)r * (size_t)p->hidden_dim;
            double g_lin = b_gate[r];
            for (k = 0u; k < p->hidden_dim; ++k) {
                g_lin = ikc_fop_mac_f64(g_lin, wg[k], h_row[k]);
            }
            gate_batch[a] = ikc_fop_sigmoid_f64(g_lin);
        }

        /* Shared W_out across compacted active batch -> compact delta_r */
        for (a = 0u; a < n_act; ++a) {
            double g_val = gate_batch[a];
            const double *act_row = act_batch + (size_t)a * (size_t)p->ffn_dim;
            double *d_row = delta_batch + (size_t)a * (size_t)p->hidden_dim;
            for (k = 0u; k < p->hidden_dim; ++k) {
                double f_val = 0.0;
                const double *row = w_out + (size_t)k * (size_t)p->ffn_dim;
                for (d = 0u; d < p->ffn_dim; ++d) {
                    f_val = ikc_fop_mac_f64(f_val, row[d], act_row[d]);
                }
                d_row[k] = g_val * f_val;
            }
        }

        /* Commit deltas in exact depth progression order */
        for (a = 0u; a < n_act; ++a) {
            uint32_t tid = active_ids[a];
            uint32_t r = start_loop[tid] + wave;
            double *h_row = h_out + (size_t)tid * (size_t)p->hidden_dim;
            const double *d_row = delta_batch + (size_t)a * (size_t)p->hidden_dim;
            for (k = 0u; k < p->hidden_dim; ++k) {
                h_row[k] += d_row[k];
            }
            if (out_deltas_opt != NULL) {
                double *dst = out_deltas_opt +
                              (((size_t)tid * (size_t)p->num_loops + (size_t)r) * (size_t)p->hidden_dim);
                fop_memcopy(dst, d_row, (size_t)p->hidden_dim * sizeof(double));
            }
        }
    }
    return IKC_FOP_OK;
}

ikc_fop_status_t ikc_fop_loop_replay_deltas_f64(const ikc_fop_loop_params_t *p,
                                                const uint32_t *start_loop,
                                                const uint32_t *end_loop,
                                                const double *h_ckpt,
                                                const double *deltas,
                                                double *h_out) {
    ikc_fop_status_t st = ikc_fop_loop_validate(p, start_loop, end_loop);
    uint32_t i;
    uint32_t r;
    uint32_t k;
    if (st != IKC_FOP_OK) {
        return st;
    }
    if (h_ckpt == NULL || deltas == NULL || h_out == NULL) {
        return IKC_FOP_ERR_NULL_PTR;
    }
    if (!fop_check_finite_f64_arr(h_ckpt, (size_t)p->num_tokens * (size_t)p->hidden_dim) ||
        !fop_check_finite_f64_arr(deltas, (size_t)p->num_tokens * (size_t)p->num_loops * (size_t)p->hidden_dim)) {
        return IKC_FOP_ERR_NONFINITE;
    }
    for (i = 0u; i < p->num_tokens; ++i) {
        double *h_row = h_out + (size_t)i * (size_t)p->hidden_dim;
        fop_memcopy(h_row, h_ckpt + (size_t)i * (size_t)p->hidden_dim,
                    (size_t)p->hidden_dim * sizeof(double));
        for (r = start_loop[i]; r < end_loop[i]; ++r) {
            const double *d_row = deltas +
                                  (((size_t)i * (size_t)p->num_loops + (size_t)r) * (size_t)p->hidden_dim);
            for (k = 0u; k < p->hidden_dim; ++k) {
                h_row[k] += d_row[k];
            }
        }
    }
    return IKC_FOP_OK;
}
