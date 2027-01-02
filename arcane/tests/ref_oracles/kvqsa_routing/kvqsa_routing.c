/* SPDX-License-Identifier: MIT-0 */
/*
 * kvqsa_routing.c — Pure ISO C99 zero-heap, zero-libm reference oracle for
 * Backlog K15: KVQSA (arXiv:2612.38596v1) 128K–1M routing-head quantized
 * dot-product scoring & deterministic top-K sparse page selection.
 */
#include "kvqsa_routing.h"

#include <float.h>
#include <limits.h>
#include <string.h>

/* Inv(sqrt(2)) and sqrt(2) to full IEEE-754 binary64 precision (zero libm). */
#define KVQ_SQRT2_F64     1.4142135623730950488016887242097
#define KVQ_INV_SQRT2_F64 0.70710678118654752440084436210485

/* =========================================================================
 * Internal Bit-Level Helpers (Strict Aliasing Safe, Zero libm)
 * ========================================================================= */
static uint32_t kvq_f32_to_bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static float kvq_bits_to_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint64_t kvq_f64_to_bits(double d)
{
    uint64_t u;
    memcpy(&u, &d, sizeof(u));
    return u;
}

static double kvq_bits_to_f64(uint64_t u)
{
    double d;
    memcpy(&d, &u, sizeof(d));
    return d;
}

static double kvq_abs_f64(double x)
{
    return kvq_bits_to_f64(kvq_f64_to_bits(x) & 0x7FFFFFFFFFFFFFFFULL);
}

static int kvq_is_pow2_size(size_t n)
{
    return (n > 0u) && ((n & (n - 1u)) == 0u);
}

static size_t kvq_log2_pow2(size_t n)
{
    size_t k = 0u;
    while (n > 1u) {
        n >>= 1u;
        k++;
    }
    return k;
}

/* Returns exact 2^exp for exp in [-1022, 1023] (normal binary64 exponent). */
static double kvq_pow2_normal_f64(int exp)
{
    uint64_t bits = ((uint64_t)(exp + 1023)) << 52u;
    return kvq_bits_to_f64(bits);
}

/* Exact 1 / sqrt(n) for power-of-2 n in [1, KVQ_MAX_FWHT_LEN]. */
static double kvq_inv_sqrt_pow2(size_t n)
{
    size_t k = kvq_log2_pow2(n);
    int half = (int)(k / 2u);
    double s = kvq_pow2_normal_f64(-half);
    if ((k % 2u) != 0u) {
        s *= KVQ_INV_SQRT2_F64;
    }
    return s;
}

static int kvq_ranges_overlap(const void *a, size_t a_bytes,
                              const void *b, size_t b_bytes)
{
    uintptr_t a0, b0, a1, b1;
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    a0 = (uintptr_t)a;
    b0 = (uintptr_t)b;
    /* Guard wraparound on end pointer arithmetic. */
    a1 = (a_bytes > (UINTPTR_MAX - a0)) ? UINTPTR_MAX : (a0 + a_bytes);
    b1 = (b_bytes > (UINTPTR_MAX - b0)) ? UINTPTR_MAX : (b0 + b_bytes);
    return (a0 < b1) && (b0 < a1);
}

static int kvq_mul_overflow_size(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > (SIZE_MAX / a)) {
        return 1;
    }
    *out = a * b;
    return 0;
}

/* Order-preserving bijection from finite IEEE-754 float32 -> uint32_t.
 * Canonicalizes -0.0f and +0.0f to 0x80000000u (zero signed-zero drift,
 * zero floating-point comparisons inside heap/sort loops). */
static uint32_t kvq_f32_canonical_key(float f)
{
    uint32_t u;
    if (f == 0.0f) {
        return 0x80000000u;
    }
    u = kvq_f32_to_bits(f);
    if ((u & 0x80000000u) != 0u) {
        return ~u;
    }
    return u ^ 0x80000000u;
}

static int32_t kvq_round_ties_away_clamped(double x, double lo, double hi)
{
    if (x < lo) {
        x = lo;
    } else if (x > hi) {
        x = hi;
    }
    if (x >= 0.0) {
        return (int32_t)(x + 0.5);
    }
    return (int32_t)(x - 0.5);
}

/* Deterministic SplitMix64 PRNG (reference RHT sign generator). */
static uint64_t kvq_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

/* =========================================================================
 * Status & Gate Strings
 * ========================================================================= */
const char *kvq_status_str(kvq_status_t status)
{
    switch (status) {
    case KVQ_OK:                   return "KVQ_OK";
    case KVQ_ERR_INVALID_ARG:      return "KVQ_ERR_INVALID_ARG";
    case KVQ_ERR_NULL_PTR:         return "KVQ_ERR_NULL_PTR";
    case KVQ_ERR_INVALID_P_RECENT: return "KVQ_ERR_INVALID_P_RECENT";
    case KVQ_ERR_NOT_POW2:         return "KVQ_ERR_NOT_POW2";
    case KVQ_ERR_DIM_OUT_OF_RANGE: return "KVQ_ERR_DIM_OUT_OF_RANGE";
    case KVQ_ERR_NON_FINITE:       return "KVQ_ERR_NON_FINITE";
    case KVQ_ERR_OVERFLOW:         return "KVQ_ERR_OVERFLOW";
    case KVQ_ERR_BUF_TOO_SMALL:    return "KVQ_ERR_BUF_TOO_SMALL";
    case KVQ_ERR_K_OUT_OF_BOUNDS:  return "KVQ_ERR_K_OUT_OF_BOUNDS";
    case KVQ_ERR_STALE_GENERATION: return "KVQ_ERR_STALE_GENERATION";
    case KVQ_ERR_ABA_MISMATCH:     return "KVQ_ERR_ABA_MISMATCH";
    case KVQ_ERR_LAYER_MISMATCH:   return "KVQ_ERR_LAYER_MISMATCH";
    case KVQ_ERR_SHAPE_MISMATCH:   return "KVQ_ERR_SHAPE_MISMATCH";
    case KVQ_ERR_BAD_SIGN:         return "KVQ_ERR_BAD_SIGN";
    case KVQ_ERR_GATE_DISABLED:    return "KVQ_ERR_GATE_DISABLED";
    case KVQ_ERR_BAD_ORDER:        return "KVQ_ERR_BAD_ORDER";
    case KVQ_ERR_ALIAS_SCRATCH:    return "KVQ_ERR_ALIAS_SCRATCH";
    default:                       return "KVQ_ERR_UNKNOWN";
    }
}

const char *kvq_gate_reason_str(kvq_gate_reason_t reason)
{
    switch (reason) {
    case KVQ_GATE_OFF_CTX_BELOW_128K:  return "OFF_CTX_BELOW_128K";
    case KVQ_GATE_OFF_NON_GLOBAL:      return "OFF_NON_GLOBAL_LAYER";
    case KVQ_GATE_OFF_NO_HOST_KV:      return "OFF_NO_HOST_KV";
    case KVQ_GATE_OFF_GPU_KV_BELOW_1M: return "OFF_GPU_KV_BELOW_1M";
    case KVQ_GATE_ON_HOST_KV:          return "ON_HOST_KV";
    case KVQ_GATE_ON_GPU_KV_1M_OPT_IN: return "ON_GPU_KV_1M_OPT_IN";
    default:                           return "UNKNOWN";
    }
}

/* =========================================================================
 * IEEE-754 Binary16 & Scalar Helpers (Zero libm)
 * ========================================================================= */
int kvq_isfinite_f32(float f)
{
    return (kvq_f32_to_bits(f) & 0x7F800000u) != 0x7F800000u;
}

int kvq_isfinite_f64(double d)
{
    return (kvq_f64_to_bits(d) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

int kvq_fp16_is_finite(uint16_t h)
{
    return (h & 0x7C00u) != 0x7C00u;
}

uint16_t kvq_fp32_to_fp16(float f)
{
    uint32_t u = kvq_f32_to_bits(f);
    uint16_t sign = (uint16_t)((u >> 16u) & 0x8000u);
    uint32_t exp = (u >> 23u) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) {
            return (uint16_t)(sign | 0x7E00u); /* quiet NaN */
        }
        return (uint16_t)(sign | 0x7C00u); /* +/- Inf */
    }

    if (exp == 0u) {
        return sign; /* +/- 0 or f32 subnormal -> f16 zero */
    }

    {
        int new_exp = (int)exp - 127 + 15;
        if (new_exp >= 31) {
            return (uint16_t)(sign | 0x7C00u); /* overflow -> +/- Inf */
        }
        if (new_exp <= 0) {
            uint32_t shift;
            uint32_t full_mant;
            uint32_t round_bit;
            uint32_t sticky;
            uint32_t h_mant;
            if (new_exp < -10) {
                return sign; /* underflow -> +/- 0 */
            }
            full_mant = mant | 0x00800000u;
            shift = (uint32_t)(14 - new_exp); /* in [14..24] */
            h_mant = full_mant >> shift;
            round_bit = (full_mant >> (shift - 1u)) & 1u;
            sticky = (full_mant & ((1u << (shift - 1u)) - 1u)) != 0u ? 1u : 0u;
            if (round_bit && (sticky || (h_mant & 1u))) {
                h_mant++;
            }
            return (uint16_t)(sign | h_mant); /* may carry cleanly into exp=1 */
        }
        {
            uint32_t h_exp = (uint32_t)new_exp;
            uint32_t h_mant = mant >> 13u;
            uint32_t round_bit = (mant >> 12u) & 1u;
            uint32_t sticky = (mant & 0x0FFFu) != 0u ? 1u : 0u;
            if (round_bit && (sticky || (h_mant & 1u))) {
                h_mant++;
                if (h_mant == 0x0400u) {
                    h_mant = 0u;
                    h_exp++;
                    if (h_exp >= 31u) {
                        return (uint16_t)(sign | 0x7C00u);
                    }
                }
            }
            return (uint16_t)(sign | (h_exp << 10u) | h_mant);
        }
    }
}

float kvq_fp16_to_fp32(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp = (uint32_t)((h >> 10u) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);

    if (exp == 0x1Fu) {
        if (mant != 0u) {
            return kvq_bits_to_f32(sign | 0x7FC00000u); /* quiet NaN */
        }
        return kvq_bits_to_f32(sign | 0x7F800000u); /* +/- Inf */
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return kvq_bits_to_f32(sign); /* +/- 0 */
        }
        /* Normalize binary16 subnormal */
        exp = 1u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1u;
            exp--;
        }
        mant &= 0x03FFu;
        exp = exp + (127u - 15u);
        return kvq_bits_to_f32(sign | (exp << 23u) | (mant << 13u));
    }
    exp = exp + (127u - 15u);
    return kvq_bits_to_f32(sign | (exp << 23u) | (mant << 13u));
}

/* Full 53-bit IEEE-754 square root via range reduction + Newton-Raphson.
 * Returns 0.0 for x <= 0.0 or non-finite inputs. Zero libm. */
double kvq_sqrt_f64(double x)
{
    uint64_t u;
    uint64_t exp_bits;
    int e;
    int half_e;
    int is_sub = 0;
    double m;
    double g;
    int iter;

    if (!kvq_isfinite_f64(x) || x <= 0.0) {
        return 0.0;
    }

    u = kvq_f64_to_bits(x);
    exp_bits = (u >> 52u) & 0x7FFu;
    if (exp_bits == 0u) {
        /* Scale subnormal into normal range by 2^54 (sqrt scaled by 2^27). */
        x *= 18014398509481984.0;
        u = kvq_f64_to_bits(x);
        exp_bits = (u >> 52u) & 0x7FFu;
        is_sub = 1;
    }

    e = (int)exp_bits - 1023;
    /* Mantissa m in [1, 2). */
    m = kvq_bits_to_f64((u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);
    g = 1.0 + 0.5 * (m - 1.0);
    for (iter = 0; iter < 6; iter++) {
        g = 0.5 * (g + m / g);
    }

    /* Floor division e / 2 so remainder is 0 or +1 even for negative e. */
    half_e = (e >= 0) ? (e / 2) : ((e - 1) / 2);
    if ((e - 2 * half_e) != 0) {
        g *= KVQ_SQRT2_F64;
    }
    g *= kvq_pow2_normal_f64(half_e);
    if (is_sub) {
        g *= kvq_pow2_normal_f64(-27);
    }
    return g;
}

/* =========================================================================
 * P_recent Pin Range & Activation Gate
 * ========================================================================= */
kvq_status_t kvq_compute_pin_range(uint32_t         ctx_len,
                                   uint32_t         page_size,
                                   uint32_t         p_recent_tokens,
                                   kvq_pin_range_t *out_range)
{
    uint32_t total_pages;
    uint32_t first_pinned;
    uint32_t pinned_count;

    if (out_range == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    if (p_recent_tokens < KVQ_P_RECENT_MIN_TOKENS ||
        p_recent_tokens > KVQ_P_RECENT_MAX_TOKENS) {
        return KVQ_ERR_INVALID_P_RECENT;
    }
    if (ctx_len == 0u || page_size == 0u) {
        return KVQ_ERR_INVALID_ARG;
    }

    total_pages = ((ctx_len - 1u) / page_size) + 1u;
    if (total_pages > KVQ_MAX_PAGES) {
        return KVQ_ERR_OVERFLOW;
    }

    if (ctx_len <= p_recent_tokens) {
        first_pinned = 0u;
    } else {
        uint32_t recent_start = ctx_len - p_recent_tokens;
        /* Floor division guarantees AT LEAST p_recent_tokens are pinned even
         * when p_recent_tokens is not an exact multiple of page_size. */
        first_pinned = recent_start / page_size;
    }
    pinned_count = total_pages - first_pinned;

    out_range->total_pages = total_pages;
    out_range->first_pinned_page = first_pinned;
    out_range->pinned_count = pinned_count;
    out_range->older_count = first_pinned;
    return KVQ_OK;
}

kvq_status_t kvq_eval_gate(const kvq_gate_cfg_t *cfg,
                           kvq_gate_decision_t  *out_decision)
{
    kvq_gate_decision_t dec;

    if (cfg == NULL || out_decision == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    if (cfg->slot_count == 0u) {
        return KVQ_ERR_INVALID_ARG;
    }
    if (cfg->p_recent_tokens < KVQ_P_RECENT_MIN_TOKENS ||
        cfg->p_recent_tokens > KVQ_P_RECENT_MAX_TOKENS) {
        return KVQ_ERR_INVALID_P_RECENT;
    }

    dec.enabled = 0u;
    dec.split_k_required = (cfg->working_blocks > KVQ_SPLIT_K_BLOCK_THRESHOLD) ? 1u : 0u;

    if (cfg->is_swa_layer != 0u || cfg->is_recurrent_layer != 0u) {
        dec.reason = KVQ_GATE_OFF_NON_GLOBAL;
    } else if (cfg->ctx_len < KVQ_MIN_CTX_LEN) {
        dec.reason = KVQ_GATE_OFF_CTX_BELOW_128K;
    } else if (cfg->host_kv_active != 0u) {
        dec.enabled = 1u;
        dec.reason = KVQ_GATE_ON_HOST_KV;
    } else if (cfg->gpu_kv_1m_opt_in != 0u) {
        if (cfg->ctx_len >= KVQ_GPU_OPT_IN_MIN_CTX) {
            dec.enabled = 1u;
            dec.reason = KVQ_GATE_ON_GPU_KV_1M_OPT_IN;
        } else {
            dec.reason = KVQ_GATE_OFF_GPU_KV_BELOW_1M;
        }
    } else {
        dec.reason = KVQ_GATE_OFF_NO_HOST_KV;
    }

    *out_decision = dec;
    return KVQ_OK;
}

/* =========================================================================
 * Fast Walsh-Hadamard Transform (FWHT) & Randomized Hadamard Transform (RHT)
 * ========================================================================= */
static kvq_status_t kvq_validate_fwht_len(size_t n)
{
    if (n == 0u || !kvq_is_pow2_size(n)) {
        return KVQ_ERR_NOT_POW2;
    }
    if (n > KVQ_MAX_FWHT_LEN) {
        return KVQ_ERR_DIM_OUT_OF_RANGE;
    }
    return KVQ_OK;
}

static kvq_status_t kvq_validate_signs(const int8_t *signs, size_t n)
{
    size_t i;
    if (signs == NULL) {
        return KVQ_OK;
    }
    for (i = 0u; i < n; i++) {
        if (signs[i] != 1 && signs[i] != -1) {
            return KVQ_ERR_BAD_SIGN;
        }
    }
    return KVQ_OK;
}

static void kvq_fwht_butterfly_inplace(double *buf, size_t n)
{
    size_t len;
    for (len = 1u; len < n; len <<= 1u) {
        size_t i;
        size_t step = len << 1u;
        for (i = 0u; i < n; i += step) {
            size_t j;
            for (j = 0u; j < len; j++) {
                double u = buf[i + j];
                double v = buf[i + j + len];
                buf[i + j] = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }
}

static double kvq_fwht_mode_scale(size_t n, kvq_fwht_mode_t mode)
{
    switch (mode) {
    case KVQ_FWHT_UNNORM: return 1.0;
    case KVQ_FWHT_ORTHO:  return kvq_inv_sqrt_pow2(n);
    case KVQ_FWHT_INV_N:  return kvq_pow2_normal_f64(-(int)kvq_log2_pow2(n));
    default:              return 0.0;
    }
}

kvq_status_t kvq_generate_rht_signs(uint64_t seed, int8_t *out_signs, size_t n)
{
    uint64_t st;
    size_t i;
    kvq_status_t rc;

    if (out_signs == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_fwht_len(n);
    if (rc != KVQ_OK) {
        return rc;
    }
    st = seed;
    for (i = 0u; i < n; i++) {
        uint64_t r = kvq_splitmix64(&st);
        out_signs[i] = ((r & 1ULL) != 0ULL) ? (int8_t)-1 : (int8_t)1;
    }
    return KVQ_OK;
}

kvq_status_t kvq_fwht_f64(const double    *src,
                          double          *dst,
                          size_t           n,
                          kvq_fwht_mode_t  mode,
                          double          *scratch,
                          size_t           scratch_elems)
{
    kvq_status_t rc;
    size_t i;
    double scale;

    if (src == NULL || dst == NULL || scratch == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_fwht_len(n);
    if (rc != KVQ_OK) {
        return rc;
    }
    if (mode != KVQ_FWHT_UNNORM && mode != KVQ_FWHT_ORTHO && mode != KVQ_FWHT_INV_N) {
        return KVQ_ERR_INVALID_ARG;
    }
    if (scratch_elems < n) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (kvq_ranges_overlap(scratch, n * sizeof(double), src, n * sizeof(double)) ||
        kvq_ranges_overlap(scratch, n * sizeof(double), dst, n * sizeof(double))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    for (i = 0u; i < n; i++) {
        if (!kvq_isfinite_f64(src[i])) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    for (i = 0u; i < n; i++) {
        scratch[i] = src[i];
    }
    kvq_fwht_butterfly_inplace(scratch, n);

    scale = kvq_fwht_mode_scale(n, mode);
    if (scale != 1.0) {
        for (i = 0u; i < n; i++) {
            scratch[i] *= scale;
        }
    }
    for (i = 0u; i < n; i++) {
        if (!kvq_isfinite_f64(scratch[i])) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    for (i = 0u; i < n; i++) {
        dst[i] = scratch[i];
    }
    return KVQ_OK;
}

kvq_status_t kvq_fwht_f32(const float     *src,
                          float           *dst,
                          size_t           n,
                          kvq_fwht_mode_t  mode,
                          double          *scratch,
                          size_t           scratch_elems)
{
    kvq_status_t rc;
    size_t i;
    double scale;

    if (src == NULL || dst == NULL || scratch == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_fwht_len(n);
    if (rc != KVQ_OK) {
        return rc;
    }
    if (mode != KVQ_FWHT_UNNORM && mode != KVQ_FWHT_ORTHO && mode != KVQ_FWHT_INV_N) {
        return KVQ_ERR_INVALID_ARG;
    }
    if (scratch_elems < n) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (kvq_ranges_overlap(scratch, n * sizeof(double), src, n * sizeof(float)) ||
        kvq_ranges_overlap(scratch, n * sizeof(double), dst, n * sizeof(float))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    for (i = 0u; i < n; i++) {
        if (!kvq_isfinite_f32(src[i])) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    for (i = 0u; i < n; i++) {
        scratch[i] = (double)src[i];
    }
    kvq_fwht_butterfly_inplace(scratch, n);

    scale = kvq_fwht_mode_scale(n, mode);
    if (scale != 1.0) {
        for (i = 0u; i < n; i++) {
            scratch[i] *= scale;
        }
    }
    for (i = 0u; i < n; i++) {
        float out_v = (float)scratch[i];
        if (!kvq_isfinite_f32(out_v)) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    for (i = 0u; i < n; i++) {
        dst[i] = (float)scratch[i];
    }
    return KVQ_OK;
}

static kvq_status_t kvq_rht_apply_f32(const float  *src,
                                      const int8_t *rht_signs,
                                      float        *dst,
                                      size_t        n,
                                      int           inverse,
                                      double       *scratch,
                                      size_t        scratch_elems)
{
    kvq_status_t rc;
    size_t i;
    double scale;

    if (src == NULL || dst == NULL || scratch == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_fwht_len(n);
    if (rc != KVQ_OK) {
        return rc;
    }
    if (scratch_elems < n) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (kvq_ranges_overlap(scratch, n * sizeof(double), src, n * sizeof(float)) ||
        kvq_ranges_overlap(scratch, n * sizeof(double), dst, n * sizeof(float)) ||
        (rht_signs != NULL &&
         kvq_ranges_overlap(scratch, n * sizeof(double), rht_signs, n))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    rc = kvq_validate_signs(rht_signs, n);
    if (rc != KVQ_OK) {
        return rc;
    }
    for (i = 0u; i < n; i++) {
        if (!kvq_isfinite_f32(src[i])) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    if (!inverse && rht_signs != NULL) {
        for (i = 0u; i < n; i++) {
            scratch[i] = (double)src[i] * (double)rht_signs[i];
        }
    } else {
        for (i = 0u; i < n; i++) {
            scratch[i] = (double)src[i];
        }
    }

    kvq_fwht_butterfly_inplace(scratch, n);
    scale = kvq_inv_sqrt_pow2(n);
    for (i = 0u; i < n; i++) {
        scratch[i] *= scale;
    }
    if (inverse && rht_signs != NULL) {
        for (i = 0u; i < n; i++) {
            scratch[i] *= (double)rht_signs[i];
        }
    }

    for (i = 0u; i < n; i++) {
        float out_v = (float)scratch[i];
        if (!kvq_isfinite_f32(out_v)) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    for (i = 0u; i < n; i++) {
        dst[i] = (float)scratch[i];
    }
    return KVQ_OK;
}

kvq_status_t kvq_rht_forward_f32(const float  *src,
                                 const int8_t *rht_signs,
                                 float        *dst,
                                 size_t        n,
                                 double       *scratch,
                                 size_t        scratch_elems)
{
    return kvq_rht_apply_f32(src, rht_signs, dst, n, 0, scratch, scratch_elems);
}

kvq_status_t kvq_rht_inverse_f32(const float  *src,
                                 const int8_t *rht_signs,
                                 float        *dst,
                                 size_t        n,
                                 double       *scratch,
                                 size_t        scratch_elems)
{
    return kvq_rht_apply_f32(src, rht_signs, dst, n, 1, scratch, scratch_elems);
}

kvq_status_t kvq_pool_r4_rmsnorm_f32(const float *keys_raw,
                                     size_t       count,
                                     size_t       head_dim,
                                     float        eps,
                                     float       *out_pooled,
                                     double      *scratch,
                                     size_t       scratch_elems)
{
    kvq_status_t rc;
    size_t total_elems;
    size_t t, d;
    double inv_count;
    double mean_sq = 0.0;
    double rms;
    double inv_rms;

    if (keys_raw == NULL || out_pooled == NULL || scratch == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    if (count == 0u || count > KVQ_POOL_FACTOR_R) {
        return KVQ_ERR_INVALID_ARG;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    if (!kvq_isfinite_f32(eps) || eps < 0.0f) {
        return KVQ_ERR_INVALID_ARG;
    }
    if (scratch_elems < head_dim) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (kvq_mul_overflow_size(count, head_dim, &total_elems)) {
        return KVQ_ERR_OVERFLOW;
    }
    if (kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           keys_raw, total_elems * sizeof(float)) ||
        kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           out_pooled, head_dim * sizeof(float))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    for (t = 0u; t < total_elems; t++) {
        if (!kvq_isfinite_f32(keys_raw[t])) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    inv_count = 1.0 / (double)count;
    for (d = 0u; d < head_dim; d++) {
        double acc = 0.0;
        for (t = 0u; t < count; t++) {
            acc += (double)keys_raw[t * head_dim + d];
        }
        scratch[d] = acc * inv_count;
        mean_sq += scratch[d] * scratch[d];
    }
    mean_sq = (mean_sq / (double)head_dim) + (double)eps;
    if (!kvq_isfinite_f64(mean_sq)) {
        return KVQ_ERR_OVERFLOW;
    }
    rms = kvq_sqrt_f64(mean_sq);
    inv_rms = (rms > 0.0) ? (1.0 / rms) : 0.0;

    for (d = 0u; d < head_dim; d++) {
        float v = (float)(scratch[d] * inv_rms);
        if (!kvq_isfinite_f32(v)) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    for (d = 0u; d < head_dim; d++) {
        out_pooled[d] = (float)(scratch[d] * inv_rms);
    }
    return KVQ_OK;
}

/* =========================================================================
 * Q8_0 / Q4_0 Quantizers & Dequantizers
 * ========================================================================= */
kvq_status_t kvq_validate_quant_head_dim(size_t head_dim)
{
    if (head_dim == 0u || !kvq_is_pow2_size(head_dim)) {
        return KVQ_ERR_NOT_POW2;
    }
    if (head_dim < KVQ_QUANT_BLOCK_SIZE || head_dim > KVQ_MAX_HEAD_DIM) {
        return KVQ_ERR_DIM_OUT_OF_RANGE;
    }
    return KVQ_OK;
}

static kvq_status_t kvq_quantize_q8_0_from_f64(const double     *src,
                                               size_t            n_blocks,
                                               kvq_block_q8_0_t *dst_blocks)
{
    size_t b, j;
    /* Pass 1: validate finite scales before mutating dst_blocks (atomic). */
    for (b = 0u; b < n_blocks; b++) {
        const double *blk = src + b * KVQ_QUANT_BLOCK_SIZE;
        double amax = 0.0;
        uint16_t d_f16;
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            double av = kvq_abs_f64(blk[j]);
            if (av > amax) {
                amax = av;
            }
        }
        d_f16 = kvq_fp32_to_fp16((float)(amax / 127.0));
        if (!kvq_fp16_is_finite(d_f16)) {
            return KVQ_ERR_OVERFLOW;
        }
    }

    /* Pass 2: commit quantized blocks. */
    for (b = 0u; b < n_blocks; b++) {
        const double *blk = src + b * KVQ_QUANT_BLOCK_SIZE;
        double amax = 0.0;
        uint16_t d_f16;
        double d_eff;
        kvq_block_q8_0_t out;

        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            double av = kvq_abs_f64(blk[j]);
            if (av > amax) {
                amax = av;
            }
        }
        d_f16 = kvq_fp32_to_fp16((float)(amax / 127.0));
        d_eff = (double)kvq_fp16_to_fp32(d_f16);
        out.d_f16 = d_f16;
        if (d_eff == 0.0) {
            memset(out.qs, 0, sizeof(out.qs));
        } else {
            double id = 1.0 / d_eff;
            for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
                int32_t q = kvq_round_ties_away_clamped(blk[j] * id, -127.0, 127.0);
                out.qs[j] = (int8_t)q;
            }
        }
        dst_blocks[b] = out;
    }
    return KVQ_OK;
}

static kvq_status_t kvq_quantize_q4_0_from_f64(const double     *src,
                                               size_t            n_blocks,
                                               kvq_block_q4_0_t *dst_blocks)
{
    size_t b, j;
    /* Pass 1: validate finite scales before mutating dst_blocks (atomic). */
    for (b = 0u; b < n_blocks; b++) {
        const double *blk = src + b * KVQ_QUANT_BLOCK_SIZE;
        double best_abs = 0.0;
        double max_signed = 0.0;
        uint16_t d_f16;
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            double av = kvq_abs_f64(blk[j]);
            if (av > best_abs) {
                best_abs = av;
                max_signed = blk[j];
            }
        }
        d_f16 = kvq_fp32_to_fp16((float)(max_signed / -8.0));
        if (!kvq_fp16_is_finite(d_f16)) {
            return KVQ_ERR_OVERFLOW;
        }
    }

    /* Pass 2: commit ggml Q4_0 blocks (lo nibble=[0..15], hi nibble=[16..31]). */
    for (b = 0u; b < n_blocks; b++) {
        const double *blk = src + b * KVQ_QUANT_BLOCK_SIZE;
        double best_abs = 0.0;
        double max_signed = 0.0;
        uint16_t d_f16;
        double d_eff;
        kvq_block_q4_0_t out;

        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            double av = kvq_abs_f64(blk[j]);
            if (av > best_abs) {
                best_abs = av;
                max_signed = blk[j];
            }
        }
        d_f16 = kvq_fp32_to_fp16((float)(max_signed / -8.0));
        d_eff = (double)kvq_fp16_to_fp32(d_f16);
        out.d_f16 = d_f16;
        if (d_eff == 0.0) {
            memset(out.qs, 0x88, sizeof(out.qs)); /* q = 0 -> nibble = 8 */
        } else {
            double id = 1.0 / d_eff;
            for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE / 2u; j++) {
                double v0 = blk[j] * id + 8.5;
                double v1 = blk[j + (KVQ_QUANT_BLOCK_SIZE / 2u)] * id + 8.5;
                uint8_t u0;
                uint8_t u1;
                if (v0 < 0.0) { v0 = 0.0; } else if (v0 > 15.0) { v0 = 15.0; }
                if (v1 < 0.0) { v1 = 0.0; } else if (v1 > 15.0) { v1 = 15.0; }
                u0 = (uint8_t)((int)v0);
                u1 = (uint8_t)((int)v1);
                out.qs[j] = (uint8_t)(u0 | (uint8_t)(u1 << 4u));
            }
        }
        dst_blocks[b] = out;
    }
    return KVQ_OK;
}

static kvq_status_t kvq_prepare_rht_scratch(const float  *src,
                                            size_t        head_dim,
                                            const int8_t *rht_signs,
                                            double       *scratch,
                                            size_t        scratch_elems)
{
    kvq_status_t rc;
    size_t i;
    double scale;

    if (src == NULL || scratch == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    if (scratch_elems < head_dim) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           src, head_dim * sizeof(float)) ||
        (rht_signs != NULL &&
         kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                            rht_signs, head_dim))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    rc = kvq_validate_signs(rht_signs, head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    for (i = 0u; i < head_dim; i++) {
        if (!kvq_isfinite_f32(src[i])) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    if (rht_signs != NULL) {
        for (i = 0u; i < head_dim; i++) {
            scratch[i] = (double)src[i] * (double)rht_signs[i];
        }
    } else {
        for (i = 0u; i < head_dim; i++) {
            scratch[i] = (double)src[i];
        }
    }
    kvq_fwht_butterfly_inplace(scratch, head_dim);
    scale = kvq_inv_sqrt_pow2(head_dim);
    for (i = 0u; i < head_dim; i++) {
        scratch[i] *= scale;
        if (!kvq_isfinite_f64(scratch[i])) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    return KVQ_OK;
}

kvq_status_t kvq_quantize_q8_0(const float      *src,
                               size_t            head_dim,
                               kvq_block_q8_0_t *dst_blocks,
                               size_t            dst_block_cap)
{
    kvq_status_t rc;
    size_t n_blocks, b, j;

    if (src == NULL || dst_blocks == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (dst_block_cap < n_blocks) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    for (j = 0u; j < head_dim; j++) {
        if (!kvq_isfinite_f32(src[j])) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    /* Pass 1: validate scales. */
    for (b = 0u; b < n_blocks; b++) {
        double amax = 0.0;
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            double av = kvq_abs_f64((double)src[b * KVQ_QUANT_BLOCK_SIZE + j]);
            if (av > amax) {
                amax = av;
            }
        }
        if (!kvq_fp16_is_finite(kvq_fp32_to_fp16((float)(amax / 127.0)))) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    /* Pass 2: commit. */
    for (b = 0u; b < n_blocks; b++) {
        double blk[KVQ_QUANT_BLOCK_SIZE];
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            blk[j] = (double)src[b * KVQ_QUANT_BLOCK_SIZE + j];
        }
        rc = kvq_quantize_q8_0_from_f64(blk, 1u, &dst_blocks[b]);
        if (rc != KVQ_OK) {
            return rc;
        }
    }
    return KVQ_OK;
}

kvq_status_t kvq_quantize_q8_0_had(const float      *src,
                                   size_t            head_dim,
                                   const int8_t     *rht_signs,
                                   kvq_block_q8_0_t *dst_blocks,
                                   size_t            dst_block_cap,
                                   double           *scratch,
                                   size_t            scratch_elems)
{
    kvq_status_t rc;
    size_t n_blocks;

    if (dst_blocks == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (dst_block_cap < n_blocks) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (scratch != NULL &&
        kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           dst_blocks, n_blocks * sizeof(kvq_block_q8_0_t))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    rc = kvq_prepare_rht_scratch(src, head_dim, rht_signs, scratch, scratch_elems);
    if (rc != KVQ_OK) {
        return rc;
    }
    return kvq_quantize_q8_0_from_f64(scratch, n_blocks, dst_blocks);
}

kvq_status_t kvq_dequantize_q8_0(const kvq_block_q8_0_t *src_blocks,
                                 size_t                  head_dim,
                                 size_t                  src_block_count,
                                 float                  *dst,
                                 size_t                  dst_elem_cap)
{
    kvq_status_t rc;
    size_t n_blocks, b, j;

    if (src_blocks == NULL || dst == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (src_block_count != n_blocks) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    if (dst_elem_cap < head_dim) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    for (b = 0u; b < n_blocks; b++) {
        if (!kvq_fp16_is_finite(src_blocks[b].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        double d = (double)kvq_fp16_to_fp32(src_blocks[b].d_f16);
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            dst[b * KVQ_QUANT_BLOCK_SIZE + j] = (float)(d * (double)src_blocks[b].qs[j]);
        }
    }
    return KVQ_OK;
}

kvq_status_t kvq_dequantize_q8_0_had(const kvq_block_q8_0_t *src_blocks,
                                     size_t                  head_dim,
                                     size_t                  src_block_count,
                                     const int8_t           *rht_signs,
                                     float                  *dst,
                                     size_t                  dst_elem_cap,
                                     double                 *scratch,
                                     size_t                  scratch_elems)
{
    kvq_status_t rc;
    size_t n_blocks, b, j, i;
    double scale;

    if (src_blocks == NULL || dst == NULL || scratch == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (src_block_count != n_blocks) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    if (dst_elem_cap < head_dim || scratch_elems < head_dim) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           src_blocks, n_blocks * sizeof(kvq_block_q8_0_t)) ||
        kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           dst, head_dim * sizeof(float)) ||
        (rht_signs != NULL &&
         kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                            rht_signs, head_dim))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    rc = kvq_validate_signs(rht_signs, head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    for (b = 0u; b < n_blocks; b++) {
        if (!kvq_fp16_is_finite(src_blocks[b].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    for (b = 0u; b < n_blocks; b++) {
        double d = (double)kvq_fp16_to_fp32(src_blocks[b].d_f16);
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            scratch[b * KVQ_QUANT_BLOCK_SIZE + j] = d * (double)src_blocks[b].qs[j];
        }
    }
    kvq_fwht_butterfly_inplace(scratch, head_dim);
    scale = kvq_inv_sqrt_pow2(head_dim);
    for (i = 0u; i < head_dim; i++) {
        double v = scratch[i] * scale;
        if (rht_signs != NULL) {
            v *= (double)rht_signs[i];
        }
        scratch[i] = v;
        if (!kvq_isfinite_f32((float)v)) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    for (i = 0u; i < head_dim; i++) {
        dst[i] = (float)scratch[i];
    }
    return KVQ_OK;
}

kvq_status_t kvq_quantize_q4_0_raw(const float      *src,
                                   size_t            head_dim,
                                   kvq_block_q4_0_t *dst_blocks,
                                   size_t            dst_block_cap)
{
    kvq_status_t rc;
    size_t n_blocks, b, j;

    if (src == NULL || dst_blocks == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (dst_block_cap < n_blocks) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    for (j = 0u; j < head_dim; j++) {
        if (!kvq_isfinite_f32(src[j])) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        double best_abs = 0.0;
        double max_signed = 0.0;
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            double v = (double)src[b * KVQ_QUANT_BLOCK_SIZE + j];
            double av = kvq_abs_f64(v);
            if (av > best_abs) {
                best_abs = av;
                max_signed = v;
            }
        }
        if (!kvq_fp16_is_finite(kvq_fp32_to_fp16((float)(max_signed / -8.0)))) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        double blk[KVQ_QUANT_BLOCK_SIZE];
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            blk[j] = (double)src[b * KVQ_QUANT_BLOCK_SIZE + j];
        }
        rc = kvq_quantize_q4_0_from_f64(blk, 1u, &dst_blocks[b]);
        if (rc != KVQ_OK) {
            return rc;
        }
    }
    return KVQ_OK;
}

kvq_status_t kvq_quantize_q4_0_had(const float      *src,
                                   size_t            head_dim,
                                   const int8_t     *rht_signs,
                                   kvq_block_q4_0_t *dst_blocks,
                                   size_t            dst_block_cap,
                                   double           *scratch,
                                   size_t            scratch_elems)
{
    kvq_status_t rc;
    size_t n_blocks;

    if (dst_blocks == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (dst_block_cap < n_blocks) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (scratch != NULL &&
        kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           dst_blocks, n_blocks * sizeof(kvq_block_q4_0_t))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    rc = kvq_prepare_rht_scratch(src, head_dim, rht_signs, scratch, scratch_elems);
    if (rc != KVQ_OK) {
        return rc;
    }
    return kvq_quantize_q4_0_from_f64(scratch, n_blocks, dst_blocks);
}

kvq_status_t kvq_dequantize_q4_0_raw(const kvq_block_q4_0_t *src_blocks,
                                     size_t                  head_dim,
                                     size_t                  src_block_count,
                                     float                  *dst,
                                     size_t                  dst_elem_cap)
{
    kvq_status_t rc;
    size_t n_blocks, b, j;

    if (src_blocks == NULL || dst == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (src_block_count != n_blocks) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    if (dst_elem_cap < head_dim) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    for (b = 0u; b < n_blocks; b++) {
        if (!kvq_fp16_is_finite(src_blocks[b].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        double d = (double)kvq_fp16_to_fp32(src_blocks[b].d_f16);
        size_t base = b * KVQ_QUANT_BLOCK_SIZE;
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE / 2u; j++) {
            uint8_t byte = src_blocks[b].qs[j];
            int q0 = (int)(byte & 0x0Fu) - 8;
            int q1 = (int)(byte >> 4u) - 8;
            dst[base + j] = (float)(d * (double)q0);
            dst[base + j + (KVQ_QUANT_BLOCK_SIZE / 2u)] = (float)(d * (double)q1);
        }
    }
    return KVQ_OK;
}

kvq_status_t kvq_dequantize_q4_0_had(const kvq_block_q4_0_t *src_blocks,
                                     size_t                  head_dim,
                                     size_t                  src_block_count,
                                     const int8_t           *rht_signs,
                                     float                  *dst,
                                     size_t                  dst_elem_cap,
                                     double                 *scratch,
                                     size_t                  scratch_elems)
{
    kvq_status_t rc;
    size_t n_blocks, b, j, i;
    double scale;

    if (src_blocks == NULL || dst == NULL || scratch == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (src_block_count != n_blocks) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    if (dst_elem_cap < head_dim || scratch_elems < head_dim) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           src_blocks, n_blocks * sizeof(kvq_block_q4_0_t)) ||
        kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                           dst, head_dim * sizeof(float)) ||
        (rht_signs != NULL &&
         kvq_ranges_overlap(scratch, head_dim * sizeof(double),
                            rht_signs, head_dim))) {
        return KVQ_ERR_ALIAS_SCRATCH;
    }
    rc = kvq_validate_signs(rht_signs, head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    for (b = 0u; b < n_blocks; b++) {
        if (!kvq_fp16_is_finite(src_blocks[b].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    for (b = 0u; b < n_blocks; b++) {
        double d = (double)kvq_fp16_to_fp32(src_blocks[b].d_f16);
        size_t base = b * KVQ_QUANT_BLOCK_SIZE;
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE / 2u; j++) {
            uint8_t byte = src_blocks[b].qs[j];
            int q0 = (int)(byte & 0x0Fu) - 8;
            int q1 = (int)(byte >> 4u) - 8;
            scratch[base + j] = d * (double)q0;
            scratch[base + j + (KVQ_QUANT_BLOCK_SIZE / 2u)] = d * (double)q1;
        }
    }
    kvq_fwht_butterfly_inplace(scratch, head_dim);
    scale = kvq_inv_sqrt_pow2(head_dim);
    for (i = 0u; i < head_dim; i++) {
        double v = scratch[i] * scale;
        if (rht_signs != NULL) {
            v *= (double)rht_signs[i];
        }
        scratch[i] = v;
        if (!kvq_isfinite_f32((float)v)) {
            return KVQ_ERR_OVERFLOW;
        }
    }
    for (i = 0u; i < head_dim; i++) {
        dst[i] = (float)scratch[i];
    }
    return KVQ_OK;
}

/* =========================================================================
 * Dot-Product Scorers (Exact Integer Block Accumulation + Binary64 Scaling)
 * ========================================================================= */
kvq_status_t kvq_dot_q8_0_q8_0(const kvq_block_q8_0_t *q_blocks,
                               const kvq_block_q8_0_t *k_blocks,
                               size_t                  head_dim,
                               size_t                  block_count,
                               float                  *out_dot)
{
    kvq_status_t rc;
    size_t n_blocks, b, j;
    double sum = 0.0;
    float out_v;

    if (q_blocks == NULL || k_blocks == NULL || out_dot == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (block_count != n_blocks) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    for (b = 0u; b < n_blocks; b++) {
        if (!kvq_fp16_is_finite(q_blocks[b].d_f16) ||
            !kvq_fp16_is_finite(k_blocks[b].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        int32_t acc = 0;
        double dq = (double)kvq_fp16_to_fp32(q_blocks[b].d_f16);
        double dk = (double)kvq_fp16_to_fp32(k_blocks[b].d_f16);
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            acc += (int32_t)q_blocks[b].qs[j] * (int32_t)k_blocks[b].qs[j];
        }
        sum += (dq * dk) * (double)acc;
    }
    out_v = (float)sum;
    if (!kvq_isfinite_f32(out_v)) {
        return KVQ_ERR_OVERFLOW;
    }
    *out_dot = out_v;
    return KVQ_OK;
}

kvq_status_t kvq_dot_f32_q8_0(const float            *q_vec,
                              const kvq_block_q8_0_t *k_blocks,
                              size_t                  head_dim,
                              size_t                  block_count,
                              float                  *out_dot)
{
    kvq_status_t rc;
    size_t n_blocks, b, j;
    double sum = 0.0;
    float out_v;

    if (q_vec == NULL || k_blocks == NULL || out_dot == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (block_count != n_blocks) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    for (j = 0u; j < head_dim; j++) {
        if (!kvq_isfinite_f32(q_vec[j])) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        if (!kvq_fp16_is_finite(k_blocks[b].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        double bsum = 0.0;
        double dk = (double)kvq_fp16_to_fp32(k_blocks[b].d_f16);
        size_t base = b * KVQ_QUANT_BLOCK_SIZE;
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
            bsum += (double)q_vec[base + j] * (double)k_blocks[b].qs[j];
        }
        sum += dk * bsum;
    }
    out_v = (float)sum;
    if (!kvq_isfinite_f32(out_v)) {
        return KVQ_ERR_OVERFLOW;
    }
    *out_dot = out_v;
    return KVQ_OK;
}

kvq_status_t kvq_dot_q4_0_q4_0(const kvq_block_q4_0_t *q_blocks,
                               const kvq_block_q4_0_t *k_blocks,
                               size_t                  head_dim,
                               size_t                  block_count,
                               float                  *out_dot)
{
    kvq_status_t rc;
    size_t n_blocks, b, j;
    double sum = 0.0;
    float out_v;

    if (q_blocks == NULL || k_blocks == NULL || out_dot == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (block_count != n_blocks) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    for (b = 0u; b < n_blocks; b++) {
        if (!kvq_fp16_is_finite(q_blocks[b].d_f16) ||
            !kvq_fp16_is_finite(k_blocks[b].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        int32_t acc = 0;
        double dq = (double)kvq_fp16_to_fp32(q_blocks[b].d_f16);
        double dk = (double)kvq_fp16_to_fp32(k_blocks[b].d_f16);
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE / 2u; j++) {
            uint8_t qb = q_blocks[b].qs[j];
            uint8_t kb = k_blocks[b].qs[j];
            int32_t q0 = (int32_t)(qb & 0x0Fu) - 8;
            int32_t q1 = (int32_t)(qb >> 4u) - 8;
            int32_t k0 = (int32_t)(kb & 0x0Fu) - 8;
            int32_t k1 = (int32_t)(kb >> 4u) - 8;
            acc += q0 * k0 + q1 * k1;
        }
        sum += (dq * dk) * (double)acc;
    }
    out_v = (float)sum;
    if (!kvq_isfinite_f32(out_v)) {
        return KVQ_ERR_OVERFLOW;
    }
    *out_dot = out_v;
    return KVQ_OK;
}

kvq_status_t kvq_dot_f32_q4_0(const float            *q_vec,
                              const kvq_block_q4_0_t *k_blocks,
                              size_t                  head_dim,
                              size_t                  block_count,
                              float                  *out_dot)
{
    kvq_status_t rc;
    size_t n_blocks, b, j;
    double sum = 0.0;
    float out_v;

    if (q_vec == NULL || k_blocks == NULL || out_dot == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (block_count != n_blocks) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    for (j = 0u; j < head_dim; j++) {
        if (!kvq_isfinite_f32(q_vec[j])) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        if (!kvq_fp16_is_finite(k_blocks[b].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (b = 0u; b < n_blocks; b++) {
        double bsum = 0.0;
        double dk = (double)kvq_fp16_to_fp32(k_blocks[b].d_f16);
        size_t base = b * KVQ_QUANT_BLOCK_SIZE;
        for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE / 2u; j++) {
            uint8_t kb = k_blocks[b].qs[j];
            int32_t k0 = (int32_t)(kb & 0x0Fu) - 8;
            int32_t k1 = (int32_t)(kb >> 4u) - 8;
            bsum += (double)q_vec[base + j] * (double)k0;
            bsum += (double)q_vec[base + j + (KVQ_QUANT_BLOCK_SIZE / 2u)] * (double)k1;
        }
        sum += dk * bsum;
    }
    out_v = (float)sum;
    if (!kvq_isfinite_f32(out_v)) {
        return KVQ_ERR_OVERFLOW;
    }
    *out_dot = out_v;
    return KVQ_OK;
}

/* =========================================================================
 * Multi-Head MQA/GQA Page Scorers
 * ========================================================================= */
static kvq_status_t kvq_validate_scorer_shape(size_t num_q_heads,
                                              size_t num_pages,
                                              size_t num_kv_heads,
                                              size_t head_dim,
                                              size_t out_scores_cap,
                                              size_t *out_n_blocks,
                                              size_t *out_q_blocks,
                                              size_t *out_k_blocks)
{
    kvq_status_t rc;
    size_t n_blocks, tmp;

    if (num_q_heads == 0u || num_kv_heads == 0u || num_pages == 0u) {
        return KVQ_ERR_INVALID_ARG;
    }
    if ((num_q_heads % num_kv_heads) != 0u) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    if (num_pages > KVQ_MAX_PAGES) {
        return KVQ_ERR_OVERFLOW;
    }
    rc = kvq_validate_quant_head_dim(head_dim);
    if (rc != KVQ_OK) {
        return rc;
    }
    n_blocks = head_dim / KVQ_QUANT_BLOCK_SIZE;
    if (kvq_mul_overflow_size(num_q_heads, n_blocks, out_q_blocks)) {
        return KVQ_ERR_OVERFLOW;
    }
    if (kvq_mul_overflow_size(num_pages, num_kv_heads, &tmp) ||
        kvq_mul_overflow_size(tmp, n_blocks, out_k_blocks)) {
        return KVQ_ERR_OVERFLOW;
    }
    if (out_scores_cap < num_pages) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    *out_n_blocks = n_blocks;
    return KVQ_OK;
}

kvq_status_t kvq_score_pages_q8_0(const kvq_block_q8_0_t *q_heads,
                                  size_t                  num_q_heads,
                                  const kvq_block_q8_0_t *k_pages,
                                  size_t                  num_pages,
                                  size_t                  num_kv_heads,
                                  size_t                  head_dim,
                                  int                     use_relu,
                                  float                  *out_scores,
                                  size_t                  out_scores_cap)
{
    kvq_status_t rc;
    size_t n_blocks, total_q_blocks, total_k_blocks, group, i, p, h, b, j;
    double inv_sqrt_d;

    if (q_heads == NULL || k_pages == NULL || out_scores == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_scorer_shape(num_q_heads, num_pages, num_kv_heads,
                                   head_dim, out_scores_cap,
                                   &n_blocks, &total_q_blocks, &total_k_blocks);
    if (rc != KVQ_OK) {
        return rc;
    }
    for (i = 0u; i < total_q_blocks; i++) {
        if (!kvq_fp16_is_finite(q_heads[i].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (i = 0u; i < total_k_blocks; i++) {
        if (!kvq_fp16_is_finite(k_pages[i].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    group = num_q_heads / num_kv_heads;
    inv_sqrt_d = kvq_inv_sqrt_pow2(head_dim);

    /* Validate all output scores fit in finite float32 before writing. */
    for (p = 0u; p < num_pages; p++) {
        double page_score = 0.0;
        for (h = 0u; h < num_q_heads; h++) {
            size_t kvh = h / group;
            const kvq_block_q8_0_t *qb = q_heads + h * n_blocks;
            const kvq_block_q8_0_t *kb = k_pages + (p * num_kv_heads + kvh) * n_blocks;
            double dot = 0.0;
            for (b = 0u; b < n_blocks; b++) {
                int32_t acc = 0;
                double dq = (double)kvq_fp16_to_fp32(qb[b].d_f16);
                double dk = (double)kvq_fp16_to_fp32(kb[b].d_f16);
                for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
                    acc += (int32_t)qb[b].qs[j] * (int32_t)kb[b].qs[j];
                }
                dot += (dq * dk) * (double)acc;
            }
            dot *= inv_sqrt_d;
            if (use_relu != 0 && dot < 0.0) {
                dot = 0.0;
            }
            page_score += dot;
        }
        if (!kvq_isfinite_f32((float)page_score)) {
            return KVQ_ERR_OVERFLOW;
        }
    }

    for (p = 0u; p < num_pages; p++) {
        double page_score = 0.0;
        for (h = 0u; h < num_q_heads; h++) {
            size_t kvh = h / group;
            const kvq_block_q8_0_t *qb = q_heads + h * n_blocks;
            const kvq_block_q8_0_t *kb = k_pages + (p * num_kv_heads + kvh) * n_blocks;
            double dot = 0.0;
            for (b = 0u; b < n_blocks; b++) {
                int32_t acc = 0;
                double dq = (double)kvq_fp16_to_fp32(qb[b].d_f16);
                double dk = (double)kvq_fp16_to_fp32(kb[b].d_f16);
                for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE; j++) {
                    acc += (int32_t)qb[b].qs[j] * (int32_t)kb[b].qs[j];
                }
                dot += (dq * dk) * (double)acc;
            }
            dot *= inv_sqrt_d;
            if (use_relu != 0 && dot < 0.0) {
                dot = 0.0;
            }
            page_score += dot;
        }
        out_scores[p] = (float)page_score;
    }
    return KVQ_OK;
}

kvq_status_t kvq_score_pages_q4_0(const kvq_block_q4_0_t *q_heads,
                                  size_t                  num_q_heads,
                                  const kvq_block_q4_0_t *k_pages,
                                  size_t                  num_pages,
                                  size_t                  num_kv_heads,
                                  size_t                  head_dim,
                                  int                     use_relu,
                                  float                  *out_scores,
                                  size_t                  out_scores_cap)
{
    kvq_status_t rc;
    size_t n_blocks, total_q_blocks, total_k_blocks, group, i, p, h, b, j;
    double inv_sqrt_d;

    if (q_heads == NULL || k_pages == NULL || out_scores == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_validate_scorer_shape(num_q_heads, num_pages, num_kv_heads,
                                   head_dim, out_scores_cap,
                                   &n_blocks, &total_q_blocks, &total_k_blocks);
    if (rc != KVQ_OK) {
        return rc;
    }
    for (i = 0u; i < total_q_blocks; i++) {
        if (!kvq_fp16_is_finite(q_heads[i].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }
    for (i = 0u; i < total_k_blocks; i++) {
        if (!kvq_fp16_is_finite(k_pages[i].d_f16)) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    group = num_q_heads / num_kv_heads;
    inv_sqrt_d = kvq_inv_sqrt_pow2(head_dim);

    for (p = 0u; p < num_pages; p++) {
        double page_score = 0.0;
        for (h = 0u; h < num_q_heads; h++) {
            size_t kvh = h / group;
            const kvq_block_q4_0_t *qb = q_heads + h * n_blocks;
            const kvq_block_q4_0_t *kb = k_pages + (p * num_kv_heads + kvh) * n_blocks;
            double dot = 0.0;
            for (b = 0u; b < n_blocks; b++) {
                int32_t acc = 0;
                double dq = (double)kvq_fp16_to_fp32(qb[b].d_f16);
                double dk = (double)kvq_fp16_to_fp32(kb[b].d_f16);
                for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE / 2u; j++) {
                    uint8_t qbyte = qb[b].qs[j];
                    uint8_t kbyte = kb[b].qs[j];
                    int32_t q0 = (int32_t)(qbyte & 0x0Fu) - 8;
                    int32_t q1 = (int32_t)(qbyte >> 4u) - 8;
                    int32_t k0 = (int32_t)(kbyte & 0x0Fu) - 8;
                    int32_t k1 = (int32_t)(kbyte >> 4u) - 8;
                    acc += q0 * k0 + q1 * k1;
                }
                dot += (dq * dk) * (double)acc;
            }
            dot *= inv_sqrt_d;
            if (use_relu != 0 && dot < 0.0) {
                dot = 0.0;
            }
            page_score += dot;
        }
        if (!kvq_isfinite_f32((float)page_score)) {
            return KVQ_ERR_OVERFLOW;
        }
    }

    for (p = 0u; p < num_pages; p++) {
        double page_score = 0.0;
        for (h = 0u; h < num_q_heads; h++) {
            size_t kvh = h / group;
            const kvq_block_q4_0_t *qb = q_heads + h * n_blocks;
            const kvq_block_q4_0_t *kb = k_pages + (p * num_kv_heads + kvh) * n_blocks;
            double dot = 0.0;
            for (b = 0u; b < n_blocks; b++) {
                int32_t acc = 0;
                double dq = (double)kvq_fp16_to_fp32(qb[b].d_f16);
                double dk = (double)kvq_fp16_to_fp32(kb[b].d_f16);
                for (j = 0u; j < KVQ_QUANT_BLOCK_SIZE / 2u; j++) {
                    uint8_t qbyte = qb[b].qs[j];
                    uint8_t kbyte = kb[b].qs[j];
                    int32_t q0 = (int32_t)(qbyte & 0x0Fu) - 8;
                    int32_t q1 = (int32_t)(qbyte >> 4u) - 8;
                    int32_t k0 = (int32_t)(kbyte & 0x0Fu) - 8;
                    int32_t k1 = (int32_t)(kbyte >> 4u) - 8;
                    acc += q0 * k0 + q1 * k1;
                }
                dot += (dq * dk) * (double)acc;
            }
            dot *= inv_sqrt_d;
            if (use_relu != 0 && dot < 0.0) {
                dot = 0.0;
            }
            page_score += dot;
        }
        out_scores[p] = (float)page_score;
    }
    return KVQ_OK;
}

/* =========================================================================
 * Deterministic Zero-Heap Top-K Sparse Page Selector
 * ========================================================================= */
static int kvq_page_worse(const float *scores, uint32_t id_a, uint32_t id_b)
{
    uint32_t ka = kvq_f32_canonical_key(scores[id_a]);
    uint32_t kb = kvq_f32_canonical_key(scores[id_b]);
    if (ka != kb) {
        return ka < kb;
    }
    /* Ascending page_id wins ties, so larger page_id is strictly worse. */
    return id_a > id_b;
}

static void kvq_minheap_sift_up(uint32_t *heap, size_t idx, const float *scores)
{
    while (idx > 0u) {
        size_t parent = (idx - 1u) / 2u;
        if (kvq_page_worse(scores, heap[idx], heap[parent])) {
            uint32_t tmp = heap[idx];
            heap[idx] = heap[parent];
            heap[parent] = tmp;
            idx = parent;
        } else {
            break;
        }
    }
}

static void kvq_minheap_sift_down(uint32_t *heap, size_t size, size_t idx,
                                  const float *scores)
{
    for (;;) {
        size_t left = 2u * idx + 1u;
        size_t right = left + 1u;
        size_t worst = idx;
        if (left < size && kvq_page_worse(scores, heap[left], heap[worst])) {
            worst = left;
        }
        if (right < size && kvq_page_worse(scores, heap[right], heap[worst])) {
            worst = right;
        }
        if (worst == idx) {
            break;
        }
        {
            uint32_t tmp = heap[idx];
            heap[idx] = heap[worst];
            heap[worst] = tmp;
            idx = worst;
        }
    }
}

static void kvq_id_maxheap_sift_down(uint32_t *arr, size_t size, size_t idx)
{
    for (;;) {
        size_t left = 2u * idx + 1u;
        size_t right = left + 1u;
        size_t largest = idx;
        if (left < size && arr[left] > arr[largest]) {
            largest = left;
        }
        if (right < size && arr[right] > arr[largest]) {
            largest = right;
        }
        if (largest == idx) {
            break;
        }
        {
            uint32_t tmp = arr[idx];
            arr[idx] = arr[largest];
            arr[largest] = tmp;
            idx = largest;
        }
    }
}

static void kvq_heapsort_asc_id(uint32_t *arr, size_t n)
{
    size_t i;
    if (n <= 1u) {
        return;
    }
    i = n / 2u;
    while (i > 0u) {
        i--;
        kvq_id_maxheap_sift_down(arr, n, i);
    }
    i = n;
    while (i > 1u) {
        uint32_t tmp;
        i--;
        tmp = arr[0];
        arr[0] = arr[i];
        arr[i] = tmp;
        kvq_id_maxheap_sift_down(arr, i, 0u);
    }
}

static void kvq_heapsort_score_desc(uint32_t *arr, size_t n, const float *scores)
{
    size_t i;
    if (n <= 1u) {
        return;
    }
    /* arr is already a min-heap (worst at root); still rebuild safely in case
     * caller convention changes, then pop worst to the end -> best-first. */
    i = n / 2u;
    while (i > 0u) {
        i--;
        kvq_minheap_sift_down(arr, n, i, scores);
    }
    i = n;
    while (i > 1u) {
        uint32_t tmp;
        i--;
        tmp = arr[0];
        arr[0] = arr[i];
        arr[i] = tmp;
        kvq_minheap_sift_down(arr, i, 0u, scores);
    }
}

kvq_status_t kvq_select_topk_pages(const kvq_index_tag_t *table_tag,
                                   const kvq_index_tag_t *expected_tag,
                                   const float           *scores,
                                   size_t                 scores_count,
                                   uint32_t               k_older,
                                   kvq_select_order_t     order,
                                   uint32_t              *out_page_ids,
                                   size_t                 out_page_ids_cap,
                                   float                 *out_scores,
                                   size_t                 out_scores_cap,
                                   kvq_select_meta_t     *out_meta,
                                   uint32_t              *scratch_ids,
                                   size_t                 scratch_cap)
{
    kvq_pin_range_t pin;
    kvq_status_t rc;
    uint32_t total_selected;
    uint32_t p;
    size_t i;

    if (table_tag == NULL || expected_tag == NULL ||
        scores == NULL || out_page_ids == NULL || out_meta == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    if (order != KVQ_ORDER_ASC_PAGE_ID && order != KVQ_ORDER_SCORE_DESC_THEN_PINNED) {
        return KVQ_ERR_BAD_ORDER;
    }

    /* Fail-closed generation / ABA / layer / shape tag checks. */
    if (table_tag->generation != expected_tag->generation) {
        return KVQ_ERR_STALE_GENERATION;
    }
    if (table_tag->aba_tag != expected_tag->aba_tag) {
        return KVQ_ERR_ABA_MISMATCH;
    }
    if (table_tag->layer_id != expected_tag->layer_id) {
        return KVQ_ERR_LAYER_MISMATCH;
    }
    if (table_tag->ctx_len != expected_tag->ctx_len ||
        table_tag->page_size != expected_tag->page_size ||
        table_tag->num_pages != expected_tag->num_pages ||
        table_tag->p_recent_tokens != expected_tag->p_recent_tokens) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }

    rc = kvq_compute_pin_range(table_tag->ctx_len,
                               table_tag->page_size,
                               table_tag->p_recent_tokens,
                               &pin);
    if (rc != KVQ_OK) {
        return rc;
    }
    if (table_tag->num_pages != pin.total_pages ||
        scores_count != (size_t)pin.total_pages) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }
    if (k_older > pin.older_count) {
        return KVQ_ERR_K_OUT_OF_BOUNDS;
    }

    total_selected = pin.pinned_count + k_older;
    if (out_page_ids_cap < (size_t)total_selected) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (out_scores != NULL && out_scores_cap < (size_t)total_selected) {
        return KVQ_ERR_BUF_TOO_SMALL;
    }
    if (k_older > 0u) {
        if (scratch_ids == NULL) {
            return KVQ_ERR_NULL_PTR;
        }
        if (scratch_cap < (size_t)k_older) {
            return KVQ_ERR_BUF_TOO_SMALL;
        }
        if (kvq_ranges_overlap(scratch_ids, (size_t)k_older * sizeof(uint32_t),
                               scores, scores_count * sizeof(float)) ||
            kvq_ranges_overlap(scratch_ids, (size_t)k_older * sizeof(uint32_t),
                               out_page_ids, (size_t)total_selected * sizeof(uint32_t)) ||
            (out_scores != NULL &&
             kvq_ranges_overlap(scratch_ids, (size_t)k_older * sizeof(uint32_t),
                                out_scores, (size_t)total_selected * sizeof(float))) ||
            kvq_ranges_overlap(scratch_ids, (size_t)k_older * sizeof(uint32_t),
                               out_meta, sizeof(*out_meta))) {
            return KVQ_ERR_ALIAS_SCRATCH;
        }
    }

    /* Validate EVERY score (including pinned tail) is finite before mutating
     * scratch or any destination buffer. */
    for (p = 0u; p < pin.total_pages; p++) {
        if (!kvq_isfinite_f32(scores[p])) {
            return KVQ_ERR_NON_FINITE;
        }
    }

    /* Step 1: select top k_older from [0, pin.older_count) via bounded min-heap. */
    if (k_older > 0u) {
        for (p = 0u; p < k_older; p++) {
            scratch_ids[p] = p;
            kvq_minheap_sift_up(scratch_ids, (size_t)p, scores);
        }
        for (p = k_older; p < pin.older_count; p++) {
            /* Candidate p beats root iff root is strictly worse than p. */
            if (kvq_page_worse(scores, scratch_ids[0], p)) {
                scratch_ids[0] = p;
                kvq_minheap_sift_down(scratch_ids, (size_t)k_older, 0u, scores);
            }
        }
        if (order == KVQ_ORDER_ASC_PAGE_ID) {
            kvq_heapsort_asc_id(scratch_ids, (size_t)k_older);
        } else {
            kvq_heapsort_score_desc(scratch_ids, (size_t)k_older, scores);
        }
        for (i = 0u; i < (size_t)k_older; i++) {
            out_page_ids[i] = scratch_ids[i];
        }
    }

    /* Step 2: unconditionally append ALL pinned P_recent tail pages ascending. */
    for (p = 0u; p < pin.pinned_count; p++) {
        out_page_ids[(size_t)k_older + (size_t)p] = pin.first_pinned_page + p;
    }

    if (out_scores != NULL) {
        for (i = 0u; i < (size_t)total_selected; i++) {
            out_scores[i] = scores[out_page_ids[i]];
        }
    }

    out_meta->total_selected = total_selected;
    out_meta->older_selected = k_older;
    out_meta->pinned_count = pin.pinned_count;
    out_meta->first_pinned_page = pin.first_pinned_page;
    out_meta->split_k_required = (total_selected > KVQ_SPLIT_K_BLOCK_THRESHOLD) ? 1u : 0u;
    return KVQ_OK;
}

kvq_status_t kvq_run_gated_topk(const kvq_gate_cfg_t  *gate_cfg,
                                const kvq_index_tag_t *table_tag,
                                const kvq_index_tag_t *expected_tag,
                                const float           *scores,
                                size_t                 scores_count,
                                uint32_t               k_older,
                                kvq_select_order_t     order,
                                kvq_gate_decision_t   *out_decision,
                                uint32_t              *out_page_ids,
                                size_t                 out_page_ids_cap,
                                float                 *out_scores,
                                size_t                 out_scores_cap,
                                kvq_select_meta_t     *out_meta,
                                uint32_t              *scratch_ids,
                                size_t                 scratch_cap)
{
    kvq_gate_decision_t dec;
    kvq_status_t rc;

    if (gate_cfg == NULL || table_tag == NULL || out_decision == NULL ||
        out_meta == NULL) {
        return KVQ_ERR_NULL_PTR;
    }
    rc = kvq_eval_gate(gate_cfg, &dec);
    if (rc != KVQ_OK) {
        return rc;
    }
    if (dec.enabled == 0u) {
        /* Leave ALL destination buffers 0xA5 sentinel-untouched on error. */
        return KVQ_ERR_GATE_DISABLED;
    }
    if (gate_cfg->ctx_len != table_tag->ctx_len ||
        gate_cfg->p_recent_tokens != table_tag->p_recent_tokens) {
        return KVQ_ERR_SHAPE_MISMATCH;
    }

    rc = kvq_select_topk_pages(table_tag, expected_tag, scores, scores_count,
                               k_older, order, out_page_ids, out_page_ids_cap,
                               out_scores, out_scores_cap, out_meta,
                               scratch_ids, scratch_cap);
    if (rc != KVQ_OK) {
        return rc;
    }

    if (out_meta->split_k_required != 0u) {
        dec.split_k_required = 1u;
    }
    *out_decision = dec;
    return KVQ_OK;
}
