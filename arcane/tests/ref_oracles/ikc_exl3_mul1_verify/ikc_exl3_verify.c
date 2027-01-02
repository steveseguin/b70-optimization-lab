/* SPDX-License-Identifier: MIT-0 */
/*
 * ikc_exl3_verify.c — Pure freestanding ISO C99 implementation for Ticket I5.
 * Zero heap allocation, zero libm, zero libc runtime calls.
 */

#include "ikc_exl3_verify.h"

/* Compile-time IEEE-754 width checks (pure C99). */
typedef char ikc5_chk_f32_size[sizeof(float) == 4u ? 1 : -1];
typedef char ikc5_chk_f64_size[sizeof(double) == 8u ? 1 : -1];
typedef char ikc5_chk_char_bit[CHAR_BIT == 8 ? 1 : -1];

/* =========================================================================
 * Internal Helpers (No libc/libm, No Struct-Copy Builtins)
 * ========================================================================= */

static void ikc5_zero_bytes(uint8_t *dst, size_t n)
{
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = 0u;
    }
}

static uint32_t ikc5_read_le32(const uint8_t *p)
{
    return ((uint32_t)p[0])
         | ((uint32_t)p[1] << 8u)
         | ((uint32_t)p[2] << 16u)
         | ((uint32_t)p[3] << 24u);
}

static void ikc5_write_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static int ikc5_add_u64_safe(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a > UINT64_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int ikc5_mul_u64_safe(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0u && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int ikc5_is_pow2_u32(uint32_t v)
{
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static uint32_t ikc5_popcount32(uint32_t x)
{
    uint32_t c = 0u;
    while (x != 0u) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

static int ikc5_magic_eq8(const uint8_t *a, const uint8_t b[8])
{
    size_t i;
    for (i = 0u; i < 8u; ++i) {
        if (a[i] != b[i]) {
            return 0;
        }
    }
    return 1;
}

static void ikc5_magic_copy8(uint8_t *dst, const uint8_t src[8])
{
    size_t i;
    for (i = 0u; i < 8u; ++i) {
        dst[i] = src[i];
    }
}

static uint32_t ikc5_bit_read_lsb(const uint8_t *buf, uint32_t bit_pos, uint32_t width)
{
    uint32_t val = 0u;
    uint32_t k;
    for (k = 0u; k < width; ++k) {
        uint32_t bp = bit_pos + k;
        uint32_t bit = ((uint32_t)buf[bp >> 3u] >> (bp & 7u)) & 1u;
        val |= (bit << k);
    }
    return val;
}

static void ikc5_bit_write_lsb(uint8_t *buf, uint32_t bit_pos, uint32_t width, uint32_t val)
{
    uint32_t k;
    for (k = 0u; k < width; ++k) {
        uint32_t bp = bit_pos + k;
        uint32_t bit = (val >> k) & 1u;
        if (bit != 0u) {
            buf[bp >> 3u] = (uint8_t)(buf[bp >> 3u] | (uint8_t)(1u << (bp & 7u)));
        }
    }
}

/* =========================================================================
 * Status & Class Strings
 * ========================================================================= */

const char *ikc5_status_str(ikc5_status_t st)
{
    switch (st) {
    case IKC5_OK:                       return "OK";
    case IKC5_ERR_NULL:                 return "ERR_NULL";
    case IKC5_ERR_INVALID_ARG:          return "ERR_INVALID_ARG";
    case IKC5_ERR_UNSUPPORTED_CODEBOOK: return "ERR_UNSUPPORTED_CODEBOOK";
    case IKC5_ERR_BAD_BPW:              return "ERR_BAD_BPW";
    case IKC5_ERR_BAD_ALIGN:            return "ERR_BAD_ALIGN";
    case IKC5_ERR_BUFFER_TOO_SMALL:     return "ERR_BUFFER_TOO_SMALL";
    case IKC5_ERR_OVERFLOW:             return "ERR_OVERFLOW";
    case IKC5_ERR_OOB_EXPERT:           return "ERR_OOB_EXPERT";
    case IKC5_ERR_NEG_EXPERT:           return "ERR_NEG_EXPERT";
    case IKC5_ERR_DUP_TOKEN_EXPERT:     return "ERR_DUP_TOKEN_EXPERT";
    case IKC5_ERR_BAD_MAGIC:            return "ERR_BAD_MAGIC";
    case IKC5_ERR_BAD_VERSION:          return "ERR_BAD_VERSION";
    case IKC5_ERR_BAD_FORMAT:           return "ERR_BAD_FORMAT";
    case IKC5_ERR_CRC_MISMATCH:         return "ERR_CRC_MISMATCH";
    case IKC5_ERR_LAYOUT_OVERLAP:       return "ERR_LAYOUT_OVERLAP";
    case IKC5_ERR_NON_FINITE:           return "ERR_NON_FINITE";
    case IKC5_ERR_BAD_FUSED_SLICES:     return "ERR_BAD_FUSED_SLICES";
    case IKC5_ERR_DST_COLLISION:        return "ERR_DST_COLLISION";
    default:                            return "ERR_UNKNOWN";
    }
}

const char *ikc5_flip_class_str(ikc5_flip_class_t fc)
{
    switch (fc) {
    case IKC5_FLIP_NONE_STABLE:        return "NONE_STABLE";
    case IKC5_FLIP_NEAR_TIE_STABLE:    return "NEAR_TIE_STABLE";
    case IKC5_FLIP_NEAR_TIE_EXACT:     return "NEAR_TIE_EXACT";
    case IKC5_FLIP_NEAR_TIE_PRECISION: return "NEAR_TIE_PRECISION";
    case IKC5_FLIP_QUANT_COLLAPSE:     return "QUANT_COLLAPSE";
    case IKC5_FLIP_HARD_DIVERGENCE:    return "HARD_DIVERGENCE";
    case IKC5_FLIP_NON_FINITE:         return "NON_FINITE";
    default:                           return "UNKNOWN";
    }
}

/* =========================================================================
 * CRC32C (Castagnoli, reflected polynomial 0x82F63B78)
 * ========================================================================= */

static uint32_t ikc5_crc32c_step_nibble(uint32_t crc, uint32_t nibble)
{
    uint32_t c = crc ^ (nibble & 0x0Fu);
    uint32_t b;
    for (b = 0u; b < 4u; ++b) {
        uint32_t mask = (uint32_t)-(int32_t)(c & 1u);
        c = (c >> 1u) ^ (0x82F63B78u & mask);
    }
    return c;
}

uint32_t ikc5_crc32c(uint32_t seed, const uint8_t *data, size_t len)
{
    uint32_t crc = ~seed;
    size_t i;
    if (data == NULL && len != 0u) {
        return seed;
    }
    for (i = 0u; i < len; ++i) {
        uint8_t byte = data[i];
        crc = ikc5_crc32c_step_nibble(crc, byte & 0x0Fu);
        crc = ikc5_crc32c_step_nibble(crc, (uint32_t)byte >> 4u);
    }
    return ~crc;
}

/* =========================================================================
 * IEEE-754 Bit Helpers, FP16/BF16 RNE, & Local ULP
 * ========================================================================= */

uint32_t ikc5_f32_to_bits(float v)
{
    union {
        float    f;
        uint32_t u;
    } conv;
    conv.f = v;
    return conv.u;
}

float ikc5_bits_to_f32(uint32_t bits)
{
    union {
        uint32_t u;
        float    f;
    } conv;
    conv.u = bits;
    return conv.f;
}

uint64_t ikc5_f64_to_bits(double v)
{
    union {
        double   d;
        uint64_t u;
    } conv;
    conv.d = v;
    return conv.u;
}

double ikc5_bits_to_f64(uint64_t bits)
{
    union {
        uint64_t u;
        double   d;
    } conv;
    conv.u = bits;
    return conv.d;
}

int ikc5_f32_is_finite(float v)
{
    uint32_t bits = ikc5_f32_to_bits(v);
    return ((bits & 0x7F800000u) != 0x7F800000u) ? 1 : 0;
}

int ikc5_f64_is_finite(double v)
{
    uint64_t bits = ikc5_f64_to_bits(v);
    return ((bits & UINT64_C(0x7FF0000000000000)) != UINT64_C(0x7FF0000000000000)) ? 1 : 0;
}

double ikc5_f64_abs(double v)
{
    return ikc5_bits_to_f64(ikc5_f64_to_bits(v) & UINT64_C(0x7FFFFFFFFFFFFFFF));
}

uint16_t ikc5_f32_to_fp16_rne_bits(float v)
{
    uint32_t bits = ikc5_f32_to_bits(v);
    uint32_t sign = (bits >> 16u) & 0x8000u;
    uint32_t exp  = (bits >> 23u) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) {
            return (uint16_t)(sign | 0x7E00u); /* canonical qNaN */
        }
        return (uint16_t)(sign | 0x7C00u);     /* +-Inf */
    }

    if (exp > 142u) {
        /* Overflow past max finite FP16 (65504 -> exp=142) */
        return (uint16_t)(sign | 0x7C00u);
    }

    if (exp < 113u) {
        /* Subnormal FP16 or underflow to signed zero. */
        if (exp < 102u) {
            return (uint16_t)sign;
        }
        {
            uint32_t full_mant = mant | 0x00800000u;
            uint32_t shift = 126u - exp; /* 14..24 */
            uint32_t half_mant = full_mant >> shift;
            uint32_t rem_mask = (1u << shift) - 1u;
            uint32_t rem = full_mant & rem_mask;
            uint32_t mid = 1u << (shift - 1u);
            if (rem > mid || (rem == mid && (half_mant & 1u) != 0u)) {
                ++half_mant;
            }
            /* Note: if half_mant reaches 1024 (0x0400), it carries cleanly into exp=1. */
            return (uint16_t)(sign | half_mant);
        }
    }

    /* Normal FP16 (exp 113..142 -> hexp 1..30). */
    {
        uint32_t hexp = exp - 112u;
        uint32_t hmant = mant >> 13u;
        uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) {
            ++hmant;
            if (hmant == 0x0400u) {
                hmant = 0u;
                ++hexp;
                if (hexp >= 31u) {
                    return (uint16_t)(sign | 0x7C00u);
                }
            }
        }
        return (uint16_t)(sign | (hexp << 10u) | hmant);
    }
}

double ikc5_fp16_bits_to_f64(uint16_t h)
{
    uint64_t sign = ((uint64_t)(h & 0x8000u)) << 48u;
    uint32_t exp  = ((uint32_t)h >> 10u) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return ikc5_bits_to_f64(sign);
        }
        {
            int32_t dexp = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --dexp;
            }
            mant &= 0x03FFu;
            {
                uint64_t f64_exp = (uint64_t)(dexp + 1023);
                return ikc5_bits_to_f64(sign | (f64_exp << 52u) | ((uint64_t)mant << 42u));
            }
        }
    }
    if (exp == 31u) {
        if (mant != 0u) {
            return ikc5_bits_to_f64(sign | UINT64_C(0x7FF8000000000000));
        }
        return ikc5_bits_to_f64(sign | UINT64_C(0x7FF0000000000000));
    }
    {
        uint64_t f64_exp = (uint64_t)(exp + (1023u - 15u));
        return ikc5_bits_to_f64(sign | (f64_exp << 52u) | ((uint64_t)mant << 42u));
    }
}

uint16_t ikc5_f32_to_bf16_rne_bits(float v, uint8_t *out_gt_32768)
{
    uint32_t bits = ikc5_f32_to_bits(v);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (out_gt_32768 != NULL) {
        /* 32768.0f = 0x47000000u; strictly greater check for finite values (sm_75 guard). */
        uint32_t is_nan_or_inf = ((abs_bits & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
        *out_gt_32768 = (is_nan_or_inf == 0u && abs_bits > 0x47000000u) ? 1u : 0u;
    }
    if ((abs_bits & 0x7F800000u) == 0x7F800000u && (abs_bits & 0x007FFFFFu) != 0u) {
        return (uint16_t)((bits >> 16u) | 0x0040u); /* preserve quiet NaN */
    }
    {
        uint32_t round_bias = 0x7FFFu + ((bits >> 16u) & 1u);
        return (uint16_t)((bits + round_bias) >> 16u);
    }
}

double ikc5_bf16_bits_to_f64(uint16_t b)
{
    uint32_t f32_bits = (uint32_t)b << 16u;
    return (double)ikc5_bits_to_f32(f32_bits);
}

static double ikc5_pow2_f64(int32_t exp2)
{
    /* Exact normal IEEE-754 binary64 power of two for exp2 in [-1022..1023]. */
    if (exp2 < -1022 || exp2 > 1023) {
        return 0.0;
    }
    return ikc5_bits_to_f64(((uint64_t)(exp2 + 1023)) << 52u);
}

double ikc5_local_ulp_f64(double x, uint32_t dtype)
{
    uint64_t bits;
    uint32_t bexp;
    int32_t exp2;
    int32_t min_exp;
    int32_t mant_bits;

    if (!ikc5_f64_is_finite(x)) {
        return 0.0;
    }
    switch (dtype) {
    case IKC5_DTYPE_FP16:
        min_exp = -14;
        mant_bits = 10;
        break;
    case IKC5_DTYPE_BF16:
        min_exp = -126;
        mant_bits = 7;
        break;
    case IKC5_DTYPE_FP32:
        min_exp = -126;
        mant_bits = 23;
        break;
    default:
        return 0.0;
    }

    bits = ikc5_f64_to_bits(ikc5_f64_abs(x));
    bexp = (uint32_t)((bits >> 52u) & 0x7FFu);
    if (bexp == 0u) {
        return ikc5_pow2_f64(min_exp - mant_bits);
    }
    exp2 = (int32_t)bexp - 1023;
    if (exp2 < min_exp) {
        return ikc5_pow2_f64(min_exp - mant_bits);
    }
    if (exp2 > 1023) {
        exp2 = 1023;
    }
    return ikc5_pow2_f64(exp2 - mant_bits);
}

/* =========================================================================
 * 1. Clean-Room WHT128 (N = 128)
 * ========================================================================= */

ikc5_status_t ikc5_wht128_butterfly_f64(const double in[IKC5_WHT_N],
                                          double out[IKC5_WHT_N],
                                          int normalize)
{
    uint32_t i;
    uint32_t step;
    double buf[IKC5_WHT_N];

    if (in == NULL || out == NULL) {
        return IKC5_ERR_NULL;
    }
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        if (!ikc5_f64_is_finite(in[i])) {
            return IKC5_ERR_NON_FINITE;
        }
        buf[i] = in[i];
    }

    for (step = 1u; step < IKC5_WHT_N; step <<= 1u) {
        uint32_t span = step << 1u;
        uint32_t base;
        for (base = 0u; base < IKC5_WHT_N; base += span) {
            uint32_t j;
            for (j = 0u; j < step; ++j) {
                double a = buf[base + j];
                double b = buf[base + j + step];
                buf[base + j]        = a + b;
                buf[base + j + step] = a - b;
            }
        }
    }

    if (normalize != 0) {
        double scale = ikc5_bits_to_f64(IKC5_INV_SQRT_128_BITS);
        for (i = 0u; i < IKC5_WHT_N; ++i) {
            buf[i] *= scale;
        }
    }

    for (i = 0u; i < IKC5_WHT_N; ++i) {
        out[i] = buf[i];
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_wht128_naive_ref_f64(const double in[IKC5_WHT_N],
                                          double out[IKC5_WHT_N],
                                          int normalize)
{
    uint32_t r;
    uint32_t c;
    double tmp[IKC5_WHT_N];
    double scale = (normalize != 0) ? ikc5_bits_to_f64(IKC5_INV_SQRT_128_BITS) : 1.0;

    if (in == NULL || out == NULL) {
        return IKC5_ERR_NULL;
    }
    for (c = 0u; c < IKC5_WHT_N; ++c) {
        if (!ikc5_f64_is_finite(in[c])) {
            return IKC5_ERR_NON_FINITE;
        }
    }

    for (r = 0u; r < IKC5_WHT_N; ++r) {
        double acc = 0.0;
        for (c = 0u; c < IKC5_WHT_N; ++c) {
            uint32_t parity = ikc5_popcount32(r & c) & 1u;
            acc = (parity == 0u) ? (acc + in[c]) : (acc - in[c]);
        }
        tmp[r] = acc * scale;
    }

    for (r = 0u; r < IKC5_WHT_N; ++r) {
        out[r] = tmp[r];
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_wht128_unpack_sign_bits(const uint32_t packed_bits[4],
                                             int8_t out_sign_pm1[IKC5_WHT_N])
{
    uint32_t w;
    uint32_t b;
    if (packed_bits == NULL || out_sign_pm1 == NULL) {
        return IKC5_ERR_NULL;
    }
    for (w = 0u; w < 4u; ++w) {
        uint32_t word = packed_bits[w];
        for (b = 0u; b < 32u; ++b) {
            out_sign_pm1[(w << 5u) + b] = (((word >> b) & 1u) != 0u) ? (int8_t)-1 : (int8_t)1;
        }
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_wht128_apply_signed_f64(const double in[IKC5_WHT_N],
                                             const int8_t sign_pm1[IKC5_WHT_N],
                                             int pre_sign,
                                             double out[IKC5_WHT_N],
                                             int normalize)
{
    uint32_t i;
    double tmp[IKC5_WHT_N];
    ikc5_status_t st;

    if (in == NULL || sign_pm1 == NULL || out == NULL) {
        return IKC5_ERR_NULL;
    }
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        if (sign_pm1[i] != (int8_t)1 && sign_pm1[i] != (int8_t)-1) {
            return IKC5_ERR_INVALID_ARG;
        }
        if (!ikc5_f64_is_finite(in[i])) {
            return IKC5_ERR_NON_FINITE;
        }
    }

    if (pre_sign != 0) {
        for (i = 0u; i < IKC5_WHT_N; ++i) {
            tmp[i] = (sign_pm1[i] > 0) ? in[i] : -in[i];
        }
        return ikc5_wht128_butterfly_f64(tmp, out, normalize);
    }

    st = ikc5_wht128_butterfly_f64(in, tmp, normalize);
    if (st != IKC5_OK) {
        return st;
    }
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        out[i] = (sign_pm1[i] > 0) ? tmp[i] : -tmp[i];
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_wht128_check_involution_f64(const double in[IKC5_WHT_N],
                                                 double *out_max_abs_err)
{
    double stage1[IKC5_WHT_N];
    double stage2[IKC5_WHT_N];
    double max_err = 0.0;
    uint32_t i;
    ikc5_status_t st;

    if (in == NULL || out_max_abs_err == NULL) {
        return IKC5_ERR_NULL;
    }
    st = ikc5_wht128_butterfly_f64(in, stage1, 0);
    if (st != IKC5_OK) {
        return st;
    }
    st = ikc5_wht128_butterfly_f64(stage1, stage2, 0);
    if (st != IKC5_OK) {
        return st;
    }
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        double err = ikc5_f64_abs(stage2[i] - (128.0 * in[i]));
        if (err > max_err) {
            max_err = err;
        }
    }
    *out_max_abs_err = max_err;
    return IKC5_OK;
}

/* =========================================================================
 * 2. EXL3 (mul1) Parameterized Trellis / Codebook 16x16 Reference
 * ========================================================================= */

void ikc5_exl3_init_synth_mul1_cfg(ikc5_exl3_mul1_cfg_t *out_cfg)
{
    if (out_cfg == NULL) {
        return;
    }
    out_cfg->codebook_id       = (uint32_t)IKC5_EXL3_CB_MUL1;
    out_cfg->mul_const         = IKC5_EXL3_SYNTH_MUL1_CONST;
    out_cfg->state_bits        = IKC5_EXL3_SYNTH_STATE_BITS;
    out_cfg->out_mant_bits     = IKC5_EXL3_SYNTH_MANT_BITS;
    out_cfg->scale             = ikc5_bits_to_f64(IKC5_EXL3_SYNTH_SCALE_BITS);
    out_cfg->is_synthetic_demo = 1u;
}

ikc5_status_t ikc5_exl3_validate_cfg(const ikc5_exl3_mul1_cfg_t *cfg)
{
    if (cfg == NULL) {
        return IKC5_ERR_NULL;
    }
    if (cfg->codebook_id != (uint32_t)IKC5_EXL3_CB_MUL1) {
        return IKC5_ERR_UNSUPPORTED_CODEBOOK;
    }
    if ((cfg->mul_const & 1u) == 0u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (cfg->state_bits < 8u || cfg->state_bits > 16u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (cfg->out_mant_bits < 1u || cfg->out_mant_bits > 16u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (!ikc5_f64_is_finite(cfg->scale) || cfg->scale <= 0.0) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (cfg->is_synthetic_demo > 1u) {
        return IKC5_ERR_INVALID_ARG;
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_tile_bits_and_bytes(uint32_t bpw_x100,
                                            uint32_t *out_total_bits,
                                            size_t *out_bytes)
{
    uint32_t total_bits;
    size_t bytes;

    if (out_total_bits == NULL || out_bytes == NULL) {
        return IKC5_ERR_NULL;
    }
    if (bpw_x100 < IKC5_EXL3_MIN_BPW_X100 || bpw_x100 > IKC5_EXL3_MAX_BPW_X100) {
        return IKC5_ERR_BAD_BPW;
    }
    /* Safe: max 256 * 800 + 99 = 204899 << UINT32_MAX. */
    total_bits = (IKC5_EXL3_TILE_ELEMS * bpw_x100 + 99u) / 100u;
    bytes = (size_t)((total_bits + 7u) / 8u);
    *out_total_bits = total_bits;
    *out_bytes = bytes;
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_pack_tile16x16_u8(uint32_t bpw,
                                          const uint8_t syms[IKC5_EXL3_TILE_ELEMS],
                                          uint8_t *out_tile,
                                          size_t out_tile_bytes)
{
    size_t req_bytes;
    uint32_t max_sym;
    uint32_t i;

    if (syms == NULL || out_tile == NULL) {
        return IKC5_ERR_NULL;
    }
    if (bpw < IKC5_EXL3_MIN_INT_BPW || bpw > IKC5_EXL3_MAX_INT_BPW) {
        return IKC5_ERR_BAD_BPW;
    }
    req_bytes = (size_t)bpw * 32u; /* 256 * bpw / 8 */
    if (out_tile_bytes < req_bytes) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }

    max_sym = (1u << bpw) - 1u;
    for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
        if ((uint32_t)syms[i] > max_sym) {
            return IKC5_ERR_INVALID_ARG;
        }
    }

    ikc5_zero_bytes(out_tile, req_bytes);
    for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
        ikc5_bit_write_lsb(out_tile, i * bpw, bpw, (uint32_t)syms[i]);
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_unpack_tile16x16_u8(uint32_t bpw,
                                            const uint8_t *tile,
                                            size_t tile_bytes,
                                            uint8_t out_syms[IKC5_EXL3_TILE_ELEMS])
{
    size_t req_bytes;
    uint32_t i;

    if (tile == NULL || out_syms == NULL) {
        return IKC5_ERR_NULL;
    }
    if (bpw < IKC5_EXL3_MIN_INT_BPW || bpw > IKC5_EXL3_MAX_INT_BPW) {
        return IKC5_ERR_BAD_BPW;
    }
    req_bytes = (size_t)bpw * 32u;
    if (tile_bytes < req_bytes) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }

    for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
        out_syms[i] = (uint8_t)ikc5_bit_read_lsb(tile, i * bpw, bpw);
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_pack_tile16x16_frac(uint32_t bpw_x100,
                                            const uint16_t syms[IKC5_EXL3_TILE_ELEMS],
                                            uint8_t *out_tile,
                                            size_t out_tile_bytes)
{
    uint32_t total_bits = 0u;
    size_t req_bytes = 0u;
    uint32_t i;
    ikc5_status_t st;

    if (syms == NULL || out_tile == NULL) {
        return IKC5_ERR_NULL;
    }
    st = ikc5_exl3_tile_bits_and_bytes(bpw_x100, &total_bits, &req_bytes);
    if (st != IKC5_OK) {
        return st;
    }
    if (out_tile_bytes < req_bytes) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }

    /* Pre-validate all symbol widths before touching out_tile. */
    for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
        uint32_t b0 = (i * total_bits) / IKC5_EXL3_TILE_ELEMS;
        uint32_t b1 = ((i + 1u) * total_bits) / IKC5_EXL3_TILE_ELEMS;
        uint32_t w = b1 - b0;
        uint32_t max_sym = (1u << w) - 1u;
        if ((uint32_t)syms[i] > max_sym) {
            return IKC5_ERR_INVALID_ARG;
        }
    }

    ikc5_zero_bytes(out_tile, req_bytes);
    for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
        uint32_t b0 = (i * total_bits) / IKC5_EXL3_TILE_ELEMS;
        uint32_t b1 = ((i + 1u) * total_bits) / IKC5_EXL3_TILE_ELEMS;
        ikc5_bit_write_lsb(out_tile, b0, b1 - b0, (uint32_t)syms[i]);
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_unpack_tile16x16_frac(uint32_t bpw_x100,
                                              const uint8_t *tile,
                                              size_t tile_bytes,
                                              uint16_t out_syms[IKC5_EXL3_TILE_ELEMS])
{
    uint32_t total_bits = 0u;
    size_t req_bytes = 0u;
    uint32_t i;
    ikc5_status_t st;

    if (tile == NULL || out_syms == NULL) {
        return IKC5_ERR_NULL;
    }
    st = ikc5_exl3_tile_bits_and_bytes(bpw_x100, &total_bits, &req_bytes);
    if (st != IKC5_OK) {
        return st;
    }
    if (tile_bytes < req_bytes) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }

    for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
        uint32_t b0 = (i * total_bits) / IKC5_EXL3_TILE_ELEMS;
        uint32_t b1 = ((i + 1u) * total_bits) / IKC5_EXL3_TILE_ELEMS;
        out_syms[i] = (uint16_t)ikc5_bit_read_lsb(tile, b0, b1 - b0);
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_mul1_decode_sym_f64(const ikc5_exl3_mul1_cfg_t *cfg,
                                            uint32_t trellis_state,
                                            double *out_val)
{
    uint32_t state_mask;
    uint32_t masked_state;
    uint32_t h;
    uint32_t top;
    uint32_t sign_bit;
    int32_t signed_q;
    ikc5_status_t st;

    if (cfg == NULL || out_val == NULL) {
        return IKC5_ERR_NULL;
    }
    st = ikc5_exl3_validate_cfg(cfg);
    if (st != IKC5_OK) {
        return st;
    }

    state_mask = (1u << cfg->state_bits) - 1u;
    masked_state = trellis_state & state_mask;
    h = masked_state * cfg->mul_const; /* modulo 2^32 wrap */
    top = h >> (32u - cfg->out_mant_bits);
    sign_bit = 1u << (cfg->out_mant_bits - 1u);
    signed_q = (int32_t)top - (int32_t)(top & sign_bit) - (int32_t)(top & sign_bit);
    *out_val = (double)signed_q * cfg->scale;
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_mul1_decode_tile16x16_f64(const ikc5_exl3_mul1_cfg_t *cfg,
                                                  uint32_t bpw_x100,
                                                  const uint8_t *tile_bytes,
                                                  size_t tile_bytes_len,
                                                  uint32_t initial_state,
                                                  double out_16x16[IKC5_EXL3_TILE_ELEMS])
{
    uint32_t total_bits = 0u;
    size_t req_bytes = 0u;
    uint32_t state_mask;
    uint32_t state;
    uint32_t i;
    ikc5_status_t st;

    if (cfg == NULL || tile_bytes == NULL || out_16x16 == NULL) {
        return IKC5_ERR_NULL;
    }
    st = ikc5_exl3_validate_cfg(cfg);
    if (st != IKC5_OK) {
        return st;
    }
    st = ikc5_exl3_tile_bits_and_bytes(bpw_x100, &total_bits, &req_bytes);
    if (st != IKC5_OK) {
        return st;
    }
    if (tile_bytes_len < req_bytes) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }

    state_mask = (1u << cfg->state_bits) - 1u;
    state = initial_state & state_mask;

    for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
        uint32_t b0 = (i * total_bits) / IKC5_EXL3_TILE_ELEMS;
        uint32_t b1 = ((i + 1u) * total_bits) / IKC5_EXL3_TILE_ELEMS;
        uint32_t w = b1 - b0;
        uint32_t sym = ikc5_bit_read_lsb(tile_bytes, b0, w);
        double decoded = 0.0;
        state = ((state << w) | sym) & state_mask;
        st = ikc5_exl3_mul1_decode_sym_f64(cfg, state, &decoded);
        if (st != IKC5_OK) {
            return st;
        }
        out_16x16[i] = decoded;
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_validate_fused_slices(const ikc5_exl3_fused_desc_t *desc,
                                              ikc5_exl3_fused_layout_t *out_layout)
{
    uint32_t s;
    uint64_t sum = 0u;
    uint32_t svh_off[IKC5_EXL3_MAX_FUSED_SLICES];
    uint32_t tile_off[IKC5_EXL3_MAX_FUSED_SLICES];

    if (desc == NULL || out_layout == NULL) {
        return IKC5_ERR_NULL;
    }
    if (desc->num_slices < 1u || desc->num_slices > IKC5_EXL3_MAX_FUSED_SLICES) {
        return IKC5_ERR_BAD_FUSED_SLICES;
    }
    if (desc->align_n == 0u || (desc->align_n % IKC5_EXL3_TILE_SIDE) != 0u) {
        return IKC5_ERR_BAD_ALIGN;
    }
    for (s = 0u; s < IKC5_EXL3_MAX_FUSED_SLICES; ++s) {
        svh_off[s] = 0u;
        tile_off[s] = 0u;
    }
    for (s = 0u; s < desc->num_slices; ++s) {
        uint32_t sn = desc->slice_n[s];
        if (sn == 0u) {
            return IKC5_ERR_BAD_FUSED_SLICES;
        }
        if ((sn % desc->align_n) != 0u) {
            return IKC5_ERR_BAD_ALIGN;
        }
        if (sum > (uint64_t)UINT32_MAX) {
            return IKC5_ERR_OVERFLOW;
        }
        svh_off[s] = (uint32_t)sum;
        tile_off[s] = (uint32_t)(sum / IKC5_EXL3_TILE_SIDE);
        if (!ikc5_add_u64_safe(sum, (uint64_t)sn, &sum)) {
            return IKC5_ERR_OVERFLOW;
        }
    }
    for (s = desc->num_slices; s < IKC5_EXL3_MAX_FUSED_SLICES; ++s) {
        if (desc->slice_n[s] != 0u) {
            return IKC5_ERR_BAD_FUSED_SLICES;
        }
    }
    if (sum != (uint64_t)desc->total_n) {
        return IKC5_ERR_BAD_FUSED_SLICES;
    }

    for (s = 0u; s < IKC5_EXL3_MAX_FUSED_SLICES; ++s) {
        out_layout->svh_offset[s] = svh_off[s];
        out_layout->tile_col_offset[s] = tile_off[s];
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_exl3_tile16x16_gemm_f64(uint32_t m_rows,
                                           const double *a_mx16,
                                           const double w_16x16[IKC5_EXL3_TILE_ELEMS],
                                           double *c_mx16)
{
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint64_t total_elems;

    if (a_mx16 == NULL || w_16x16 == NULL || c_mx16 == NULL) {
        return IKC5_ERR_NULL;
    }
    if (m_rows == 0u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (!ikc5_mul_u64_safe((uint64_t)m_rows, 16u, &total_elems) || total_elems > (uint64_t)SIZE_MAX) {
        return IKC5_ERR_OVERFLOW;
    }
    for (k = 0u; k < IKC5_EXL3_TILE_ELEMS; ++k) {
        if (!ikc5_f64_is_finite(w_16x16[k])) {
            return IKC5_ERR_NON_FINITE;
        }
    }
    for (m = 0u; m < m_rows; ++m) {
        for (k = 0u; k < IKC5_EXL3_TILE_SIDE; ++k) {
            if (!ikc5_f64_is_finite(a_mx16[(size_t)m * 16u + k])) {
                return IKC5_ERR_NON_FINITE;
            }
        }
    }

    for (m = 0u; m < m_rows; ++m) {
        const double *a_row = &a_mx16[(size_t)m * 16u];
        double *c_row = &c_mx16[(size_t)m * 16u];
        for (n = 0u; n < IKC5_EXL3_TILE_SIDE; ++n) {
            double acc = 0.0;
            for (k = 0u; k < IKC5_EXL3_TILE_SIDE; ++k) {
                acc += a_row[k] * w_16x16[k * 16u + n];
            }
            c_row[n] = acc;
        }
    }
    return IKC5_OK;
}

/* =========================================================================
 * 3. MoE MUL_MAT_ID src[2] Safe Bounds / Index Validation Contract
 * ========================================================================= */

static void ikc5_set_report_err(ikc5_mul_mat_id_report_t *rep,
                                ikc5_status_t st,
                                uint32_t bad_tok,
                                uint32_t bad_slot,
                                int32_t bad_eid,
                                uint64_t req_src2,
                                uint64_t req_w)
{
    rep->status = st;
    rep->bad_token = bad_tok;
    rep->bad_slot = bad_slot;
    rep->bad_expert_id = bad_eid;
    rep->required_src2_bytes = req_src2;
    rep->required_weights_bytes = req_w;
}

ikc5_status_t ikc5_validate_mul_mat_id_src2(const ikc5_mul_mat_id_desc_t *desc,
                                            const uint8_t *src2_bytes,
                                            uint8_t *seen_scratch,
                                            size_t seen_scratch_bytes,
                                            ikc5_mul_mat_id_report_t *out_report)
{
    uint64_t row_span = 0u;
    uint64_t last_row_off = 0u;
    uint64_t req_src2 = 0u;
    uint64_t req_w_rows = 0u;
    uint64_t min_exp_slab = 0u;
    uint64_t req_weights = 0u;
    uint64_t total_pairs = 0u;
    size_t   bitset_bytes = 0u;
    uint32_t tok;
    uint32_t slot;
    uint32_t dup_count = 0u;
    uint32_t masked_count = 0u;
    uint32_t active_pairs = 0u;
    uint32_t unique_experts = 0u;

    if (desc == NULL || src2_bytes == NULL || out_report == NULL) {
        return IKC5_ERR_NULL;
    }

    if (desc->num_tokens == 0u || desc->top_k == 0u || desc->num_experts == 0u ||
        desc->hidden_k == 0u || desc->out_n == 0u ||
        desc->align_k == 0u || desc->align_n == 0u ||
        desc->src2_elem_stride == 0u ||
        desc->reject_duplicates > 1u || desc->allow_neg1_sentinel > 1u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (desc->top_k > desc->num_experts) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (!ikc5_mul_u64_safe((uint64_t)desc->num_tokens, (uint64_t)desc->top_k, &total_pairs) ||
        total_pairs > (uint64_t)UINT32_MAX) {
        return IKC5_ERR_OVERFLOW;
    }
    if ((desc->hidden_k % desc->align_k) != 0u || (desc->out_n % desc->align_n) != 0u) {
        return IKC5_ERR_BAD_ALIGN;
    }
    if (!ikc5_is_pow2_u32(desc->weight_align_bytes)) {
        return IKC5_ERR_BAD_ALIGN;
    }

    /* src[2] stride & alignment checks (4-byte int32 elements). */
    if (desc->src2_row_stride_bytes == 0u || (desc->src2_row_stride_bytes % 4u) != 0u) {
        return IKC5_ERR_BAD_ALIGN;
    }
    {
        uint64_t off_last = 0u;
        if (!ikc5_mul_u64_safe((uint64_t)(desc->top_k - 1u), desc->src2_elem_stride, &off_last) ||
            !ikc5_mul_u64_safe(off_last, 4u, &off_last) ||
            !ikc5_add_u64_safe(off_last, 4u, &row_span)) {
            return IKC5_ERR_OVERFLOW;
        }
    }
    if (desc->src2_row_stride_bytes < row_span) {
        return IKC5_ERR_BAD_ALIGN;
    }
    if (!ikc5_mul_u64_safe((uint64_t)(desc->num_tokens - 1u), desc->src2_row_stride_bytes, &last_row_off) ||
        !ikc5_add_u64_safe(last_row_off, row_span, &req_src2) ||
        req_src2 > (uint64_t)SIZE_MAX) {
        return IKC5_ERR_OVERFLOW;
    }

    /* Weight slab stride & alignment checks. */
    if (desc->weight_row_stride_bytes < desc->min_row_bytes ||
        desc->weight_row_stride_bytes == 0u) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }
    if ((desc->weight_row_stride_bytes % (uint64_t)desc->weight_align_bytes) != 0u ||
        (desc->weight_expert_stride_bytes % (uint64_t)desc->weight_align_bytes) != 0u) {
        return IKC5_ERR_BAD_ALIGN;
    }
    if (!ikc5_mul_u64_safe((uint64_t)desc->out_n, desc->weight_row_stride_bytes, &req_w_rows)) {
        return IKC5_ERR_OVERFLOW;
    }
    min_exp_slab = (req_w_rows > desc->min_expert_bytes) ? req_w_rows : desc->min_expert_bytes;
    if (desc->weight_expert_stride_bytes < min_exp_slab) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }
    if (!ikc5_mul_u64_safe((uint64_t)(desc->num_experts - 1u), desc->weight_expert_stride_bytes, &req_weights) ||
        !ikc5_add_u64_safe(req_weights, min_exp_slab, &req_weights)) {
        return IKC5_ERR_OVERFLOW;
    }

    /* Caller-supplied bitset validation (2 bits per expert: bit in lower half = row, upper = global?
     * Keep simple: require 2*bitset_bytes if tracking both, OR 1 byte per 4 experts?
     * Contract states ceil(num_experts / 8) bytes: use 2-pass or 1-byte-per-8 row check?
     * Wait: we can track row duplicates with O(top_k) bitset AND track global unique experts
     * using a separate bit per expert ONLY if we clear row bits from global? No!
     * Actually in-place with just ceil(num_experts/8) bytes:
     *   - Check per-token duplicates using zero-heap O(top_k^2) if top_k<=32 OR clear/restore?
     *   - Even cleaner: mark global bitset during scan, and check per-token dup directly against
     *     previous slots in the same token? No, that's O(top_k^2) only when dup_check runs!
     *   - Better: mark bit in seen_scratch for global unique count; for row dup detection,
     *     if seen_scratch has >= 2*ceil(E/8) use both halves in O(1), otherwise use global bitset
     *     for unique count + exact zero-heap per-token dup check (fast for all real top_k <= 32). */
    bitset_bytes = ((size_t)(desc->num_experts - 1u) >> 3u) + 1u;
    if (seen_scratch != NULL) {
        if (seen_scratch_bytes < bitset_bytes) {
            return IKC5_ERR_BUFFER_TOO_SMALL;
        }
        ikc5_zero_bytes(seen_scratch, seen_scratch_bytes);
    }

    /* Populate initial report baseline now that structural preconditions passed. */
    out_report->status = IKC5_OK;
    out_report->bad_token = 0u;
    out_report->bad_slot = 0u;
    out_report->bad_expert_id = 0;
    out_report->duplicate_count = 0u;
    out_report->masked_count = 0u;
    out_report->active_pairs = 0u;
    out_report->unique_experts_used = 0u;
    out_report->required_src2_bytes = req_src2;
    out_report->required_weights_bytes = req_weights;

    if (desc->src2_total_bytes < req_src2 || desc->weights_total_bytes < req_weights) {
        ikc5_set_report_err(out_report, IKC5_ERR_BUFFER_TOO_SMALL, 0u, 0u, 0, req_src2, req_weights);
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }

    {
        int fast_row_bitset = (seen_scratch != NULL && seen_scratch_bytes >= (bitset_bytes * 2u)) ? 1 : 0;
        uint8_t *row_bits = fast_row_bitset ? (seen_scratch + bitset_bytes) : NULL;

        for (tok = 0u; tok < desc->num_tokens; ++tok) {
            size_t row_off = (size_t)((uint64_t)tok * desc->src2_row_stride_bytes);
            if (fast_row_bitset) {
                ikc5_zero_bytes(row_bits, bitset_bytes);
            }

            for (slot = 0u; slot < desc->top_k; ++slot) {
                size_t elem_off = row_off + (size_t)((uint64_t)slot * desc->src2_elem_stride * 4u);
                int32_t eid = (int32_t)ikc5_read_le32(src2_bytes + elem_off);

                if (eid < 0) {
                    if (desc->allow_neg1_sentinel != 0u && eid == -1) {
                        ++masked_count;
                        continue;
                    }
                    ikc5_set_report_err(out_report, IKC5_ERR_NEG_EXPERT, tok, slot, eid, req_src2, req_weights);
                    return IKC5_ERR_NEG_EXPERT;
                }
                if ((uint32_t)eid >= desc->num_experts) {
                    ikc5_set_report_err(out_report, IKC5_ERR_OOB_EXPERT, tok, slot, eid, req_src2, req_weights);
                    return IKC5_ERR_OOB_EXPERT;
                }

                /* Duplicate (token, expert) detection. */
                {
                    int is_dup = 0;
                    if (fast_row_bitset) {
                        size_t byte_i = (size_t)((uint32_t)eid >> 3u);
                        uint8_t mask = (uint8_t)(1u << ((uint32_t)eid & 7u));
                        if ((row_bits[byte_i] & mask) != 0u) {
                            is_dup = 1;
                        } else {
                            row_bits[byte_i] = (uint8_t)(row_bits[byte_i] | mask);
                        }
                    } else {
                        uint32_t prev;
                        for (prev = 0u; prev < slot; ++prev) {
                            size_t prev_off = row_off + (size_t)((uint64_t)prev * desc->src2_elem_stride * 4u);
                            int32_t peid = (int32_t)ikc5_read_le32(src2_bytes + prev_off);
                            if (peid == eid) {
                                is_dup = 1;
                                break;
                            }
                        }
                    }
                    if (is_dup) {
                        ++dup_count;
                        if (desc->reject_duplicates != 0u) {
                            out_report->duplicate_count = dup_count;
                            out_report->masked_count = masked_count;
                            out_report->active_pairs = active_pairs;
                            ikc5_set_report_err(out_report, IKC5_ERR_DUP_TOKEN_EXPERT,
                                                tok, slot, eid, req_src2, req_weights);
                            return IKC5_ERR_DUP_TOKEN_EXPERT;
                        }
                    }
                }

                if (seen_scratch != NULL) {
                    size_t byte_i = (size_t)((uint32_t)eid >> 3u);
                    uint8_t mask = (uint8_t)(1u << ((uint32_t)eid & 7u));
                    if ((seen_scratch[byte_i] & mask) == 0u) {
                        seen_scratch[byte_i] = (uint8_t)(seen_scratch[byte_i] | mask);
                        ++unique_experts;
                    }
                }
                ++active_pairs;
            }
        }
    }

    out_report->status = IKC5_OK;
    out_report->duplicate_count = dup_count;
    out_report->masked_count = masked_count;
    out_report->active_pairs = active_pairs;
    out_report->unique_experts_used = unique_experts;
    return IKC5_OK;
}

ikc5_status_t ikc5_validate_mul_mat_id_dst_map(uint32_t num_tokens,
                                               uint32_t top_k,
                                               uint32_t dst_rows,
                                               const int32_t *dst_row_map,
                                               uint8_t allow_neg1_sentinel,
                                               uint8_t *seen_dst_scratch,
                                               size_t seen_dst_scratch_bytes,
                                               uint32_t *out_bad_pair_idx)
{
    uint64_t total_pairs;
    size_t req_bytes;
    uint32_t i;

    if (dst_row_map == NULL || seen_dst_scratch == NULL || out_bad_pair_idx == NULL) {
        return IKC5_ERR_NULL;
    }
    if (num_tokens == 0u || top_k == 0u || dst_rows == 0u || allow_neg1_sentinel > 1u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (!ikc5_mul_u64_safe((uint64_t)num_tokens, (uint64_t)top_k, &total_pairs) ||
        total_pairs > (uint64_t)UINT32_MAX) {
        return IKC5_ERR_OVERFLOW;
    }
    req_bytes = ((size_t)(dst_rows - 1u) >> 3u) + 1u;
    if (seen_dst_scratch_bytes < req_bytes) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }
    ikc5_zero_bytes(seen_dst_scratch, req_bytes);

    for (i = 0u; i < (uint32_t)total_pairs; ++i) {
        int32_t row = dst_row_map[i];
        size_t byte_i;
        uint8_t mask;
        if (row < 0) {
            if (allow_neg1_sentinel != 0u && row == -1) {
                continue;
            }
            *out_bad_pair_idx = i;
            return IKC5_ERR_NEG_EXPERT;
        }
        if ((uint32_t)row >= dst_rows) {
            *out_bad_pair_idx = i;
            return IKC5_ERR_OOB_EXPERT;
        }
        byte_i = (size_t)((uint32_t)row >> 3u);
        mask = (uint8_t)(1u << ((uint32_t)row & 7u));
        if ((seen_dst_scratch[byte_i] & mask) != 0u) {
            *out_bad_pair_idx = i;
            return IKC5_ERR_DST_COLLISION;
        }
        seen_dst_scratch[byte_i] = (uint8_t)(seen_dst_scratch[byte_i] | mask);
    }
    return IKC5_OK;
}

/* =========================================================================
 * 4. K8V4 / KRQ1 KV Page Descriptor & DFlash-2 / DBlaze 4-Tap Draft ABI
 * ========================================================================= */

static const uint8_t IKC5_KV_PAGE_MAGIC[8] = {
    'I', 'K', 'C', 'K', 'V', 'P', '1', 0
};
static const uint8_t IKC5_DRAFT_4TAP_MAGIC[8] = {
    'I', 'K', 'C', 'D', '4', 'T', '1', 0
};

typedef struct ikc5_region {
    uint64_t start;
    uint64_t end;
} ikc5_region_t;

static ikc5_status_t ikc5_kv_compute_regions(const ikc5_kv_page_desc_t *desc,
                                             ikc5_region_t out_regs[6],
                                             uint32_t *out_count,
                                             uint64_t *out_active_bytes)
{
    uint64_t elems = 0u;
    uint64_t k_bytes = 0u;
    uint64_t v_bytes = 0u;
    uint64_t groups = 0u;
    uint64_t scale_bytes = 0u;
    uint32_t count = 0u;
    uint64_t active = 0u;
    uint32_t i;
    uint32_t j;
    int has_ks = ((desc->flags & IKC5_KV_FLAG_K_SCALES) != 0u);
    int has_kz = ((desc->flags & IKC5_KV_FLAG_K_ZEROS)  != 0u);
    int has_vs = ((desc->flags & IKC5_KV_FLAG_V_SCALES) != 0u);
    int has_vz = ((desc->flags & IKC5_KV_FLAG_V_ZEROS)  != 0u);
    int any_aux = has_ks || has_kz || has_vs || has_vz;

    if (desc->version != IKC5_KV_PAGE_VERSION) {
        return IKC5_ERR_BAD_VERSION;
    }
    if ((desc->flags & ~IKC5_KV_FLAG_KNOWN_MASK) != 0u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (desc->reserved != 0u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (desc->num_kv_heads == 0u || desc->num_kv_heads > IKC5_KV_MAX_HEADS ||
        desc->head_dim < 16u || desc->head_dim > IKC5_KV_MAX_HEAD_DIM ||
        desc->page_tokens == 0u || desc->page_tokens > IKC5_KV_MAX_PAGE_TOKENS ||
        desc->valid_tokens > desc->page_tokens) {
        return IKC5_ERR_INVALID_ARG;
    }

    switch (desc->format) {
    case IKC5_KV_FMT_FP16:
        if (desc->k_bits != 16u || desc->v_bits != 16u || desc->group_size != 0u || any_aux) {
            return IKC5_ERR_BAD_FORMAT;
        }
        if ((desc->head_dim % 16u) != 0u) {
            return IKC5_ERR_BAD_ALIGN;
        }
        break;
    case IKC5_KV_FMT_K8V4:
        if (desc->k_bits != 8u || desc->v_bits != 4u) {
            return IKC5_ERR_BAD_FORMAT;
        }
        if ((desc->head_dim % 32u) != 0u) {
            return IKC5_ERR_BAD_ALIGN;
        }
        break;
    case IKC5_KV_FMT_KRQ1:
        if (desc->k_bits < 2u || desc->k_bits > 8u || desc->v_bits < 2u || desc->v_bits > 8u) {
            return IKC5_ERR_BAD_FORMAT;
        }
        if ((desc->head_dim % 32u) != 0u) {
            return IKC5_ERR_BAD_ALIGN;
        }
        break;
    case IKC5_KV_FMT_INT4_ROT:
        if (desc->k_bits != 4u || desc->v_bits != 4u) {
            return IKC5_ERR_BAD_FORMAT;
        }
        if ((desc->head_dim % 32u) != 0u) {
            return IKC5_ERR_BAD_ALIGN;
        }
        break;
    default:
        return IKC5_ERR_BAD_FORMAT;
    }

    if (any_aux) {
        if (desc->group_size != 16u && desc->group_size != 32u &&
            desc->group_size != 64u && desc->group_size != 128u) {
            return IKC5_ERR_INVALID_ARG;
        }
        if ((desc->head_dim % desc->group_size) != 0u) {
            return IKC5_ERR_BAD_ALIGN;
        }
        if (desc->scale_elem_bytes != 1u && desc->scale_elem_bytes != 2u && desc->scale_elem_bytes != 4u) {
            return IKC5_ERR_INVALID_ARG;
        }
    } else {
        if (desc->scale_elem_bytes != 0u) {
            return IKC5_ERR_INVALID_ARG;
        }
        if (desc->format != IKC5_KV_FMT_FP16 && desc->group_size != 0u) {
            if (desc->group_size != 16u && desc->group_size != 32u &&
                desc->group_size != 64u && desc->group_size != 128u) {
                return IKC5_ERR_INVALID_ARG;
            }
        }
    }

    if (!ikc5_mul_u64_safe((uint64_t)desc->num_kv_heads, (uint64_t)desc->page_tokens, &elems) ||
        !ikc5_mul_u64_safe(elems, (uint64_t)desc->head_dim, &elems)) {
        return IKC5_ERR_OVERFLOW;
    }
    {
        uint64_t k_total_bits = 0u;
        uint64_t v_total_bits = 0u;
        if (!ikc5_mul_u64_safe(elems, (uint64_t)desc->k_bits, &k_total_bits) ||
            !ikc5_mul_u64_safe(elems, (uint64_t)desc->v_bits, &v_total_bits)) {
            return IKC5_ERR_OVERFLOW;
        }
        if ((k_total_bits & 7u) != 0u || (v_total_bits & 7u) != 0u) {
            return IKC5_ERR_BAD_ALIGN;
        }
        k_bytes = k_total_bits >> 3u;
        v_bytes = v_total_bits >> 3u;
    }

    if (any_aux) {
        groups = elems / (uint64_t)desc->group_size;
        if (!ikc5_mul_u64_safe(groups, (uint64_t)desc->scale_elem_bytes, &scale_bytes)) {
            return IKC5_ERR_OVERFLOW;
        }
    }

    /* Alignment & inactive-offset hygiene. */
    if ((desc->k_data_offset % 16u) != 0u || (desc->v_data_offset % 16u) != 0u) {
        return IKC5_ERR_BAD_ALIGN;
    }
    if (!has_ks && desc->k_scale_offset != 0u) { return IKC5_ERR_INVALID_ARG; }
    if (!has_kz && desc->k_zero_offset  != 0u) { return IKC5_ERR_INVALID_ARG; }
    if (!has_vs && desc->v_scale_offset != 0u) { return IKC5_ERR_INVALID_ARG; }
    if (!has_vz && desc->v_zero_offset  != 0u) { return IKC5_ERR_INVALID_ARG; }

    /* Populate active regions and check slab bounds. */
    {
        uint64_t end = 0u;
        if (!ikc5_add_u64_safe((uint64_t)desc->k_data_offset, k_bytes, &end) ||
            end > (uint64_t)desc->page_total_bytes) {
            return IKC5_ERR_BUFFER_TOO_SMALL;
        }
        out_regs[count].start = (uint64_t)desc->k_data_offset;
        out_regs[count].end   = end;
        ++count;
        active += k_bytes;

        if (!ikc5_add_u64_safe((uint64_t)desc->v_data_offset, v_bytes, &end) ||
            end > (uint64_t)desc->page_total_bytes) {
            return IKC5_ERR_BUFFER_TOO_SMALL;
        }
        out_regs[count].start = (uint64_t)desc->v_data_offset;
        out_regs[count].end   = end;
        ++count;
        active += v_bytes;

        if (has_ks) {
            if ((desc->k_scale_offset % desc->scale_elem_bytes) != 0u) {
                return IKC5_ERR_BAD_ALIGN;
            }
            if (!ikc5_add_u64_safe((uint64_t)desc->k_scale_offset, scale_bytes, &end) ||
                end > (uint64_t)desc->page_total_bytes) {
                return IKC5_ERR_BUFFER_TOO_SMALL;
            }
            out_regs[count].start = (uint64_t)desc->k_scale_offset;
            out_regs[count].end   = end;
            ++count;
            active += scale_bytes;
        }
        if (has_kz) {
            if ((desc->k_zero_offset % desc->scale_elem_bytes) != 0u) {
                return IKC5_ERR_BAD_ALIGN;
            }
            if (!ikc5_add_u64_safe((uint64_t)desc->k_zero_offset, scale_bytes, &end) ||
                end > (uint64_t)desc->page_total_bytes) {
                return IKC5_ERR_BUFFER_TOO_SMALL;
            }
            out_regs[count].start = (uint64_t)desc->k_zero_offset;
            out_regs[count].end   = end;
            ++count;
            active += scale_bytes;
        }
        if (has_vs) {
            if ((desc->v_scale_offset % desc->scale_elem_bytes) != 0u) {
                return IKC5_ERR_BAD_ALIGN;
            }
            if (!ikc5_add_u64_safe((uint64_t)desc->v_scale_offset, scale_bytes, &end) ||
                end > (uint64_t)desc->page_total_bytes) {
                return IKC5_ERR_BUFFER_TOO_SMALL;
            }
            out_regs[count].start = (uint64_t)desc->v_scale_offset;
            out_regs[count].end   = end;
            ++count;
            active += scale_bytes;
        }
        if (has_vz) {
            if ((desc->v_zero_offset % desc->scale_elem_bytes) != 0u) {
                return IKC5_ERR_BAD_ALIGN;
            }
            if (!ikc5_add_u64_safe((uint64_t)desc->v_zero_offset, scale_bytes, &end) ||
                end > (uint64_t)desc->page_total_bytes) {
                return IKC5_ERR_BUFFER_TOO_SMALL;
            }
            out_regs[count].start = (uint64_t)desc->v_zero_offset;
            out_regs[count].end   = end;
            ++count;
            active += scale_bytes;
        }
    }

    /* Pairwise non-overlap check. */
    for (i = 0u; i < count; ++i) {
        for (j = i + 1u; j < count; ++j) {
            if (!(out_regs[i].end <= out_regs[j].start || out_regs[j].end <= out_regs[i].start)) {
                return IKC5_ERR_LAYOUT_OVERLAP;
            }
        }
    }

    *out_count = count;
    *out_active_bytes = active;
    return IKC5_OK;
}

ikc5_status_t ikc5_kv_page_validate(const ikc5_kv_page_desc_t *desc)
{
    ikc5_region_t regs[6];
    uint32_t count = 0u;
    uint64_t active = 0u;
    if (desc == NULL) {
        return IKC5_ERR_NULL;
    }
    return ikc5_kv_compute_regions(desc, regs, &count, &active);
}

ikc5_status_t ikc5_kv_page_serialize_le(const ikc5_kv_page_desc_t *desc,
                                        uint8_t out_wire[IKC5_KV_PAGE_WIRE_BYTES],
                                        uint32_t *out_crc32c)
{
    uint32_t crc;
    ikc5_status_t st;

    if (desc == NULL || out_wire == NULL) {
        return IKC5_ERR_NULL;
    }
    st = ikc5_kv_page_validate(desc);
    if (st != IKC5_OK) {
        return st;
    }

    ikc5_magic_copy8(out_wire + 0u, IKC5_KV_PAGE_MAGIC);
    ikc5_write_le32(out_wire + 8u,  desc->version);
    ikc5_write_le32(out_wire + 12u, desc->format);
    ikc5_write_le32(out_wire + 16u, desc->flags);
    ikc5_write_le32(out_wire + 20u, desc->layer_id);
    ikc5_write_le32(out_wire + 24u, desc->page_id);
    ikc5_write_le32(out_wire + 28u, desc->num_kv_heads);
    ikc5_write_le32(out_wire + 32u, desc->head_dim);
    ikc5_write_le32(out_wire + 36u, desc->page_tokens);
    ikc5_write_le32(out_wire + 40u, desc->group_size);
    ikc5_write_le32(out_wire + 44u, desc->valid_tokens);
    ikc5_write_le32(out_wire + 48u, desc->k_bits);
    ikc5_write_le32(out_wire + 52u, desc->v_bits);
    ikc5_write_le32(out_wire + 56u, desc->scale_elem_bytes);
    ikc5_write_le32(out_wire + 60u, desc->k_data_offset);
    ikc5_write_le32(out_wire + 64u, desc->k_scale_offset);
    ikc5_write_le32(out_wire + 68u, desc->k_zero_offset);
    ikc5_write_le32(out_wire + 72u, desc->v_data_offset);
    ikc5_write_le32(out_wire + 76u, desc->v_scale_offset);
    ikc5_write_le32(out_wire + 80u, desc->v_zero_offset);
    ikc5_write_le32(out_wire + 84u, desc->page_total_bytes);
    ikc5_write_le32(out_wire + 88u, desc->reserved);

    crc = ikc5_crc32c(0u, out_wire, 92u);
    ikc5_write_le32(out_wire + 92u, crc);
    if (out_crc32c != NULL) {
        *out_crc32c = crc;
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_kv_page_deserialize_le(const uint8_t *wire,
                                          size_t wire_len,
                                          ikc5_kv_page_desc_t *out_desc)
{
    ikc5_kv_page_desc_t tmp;
    uint32_t expected_crc;
    uint32_t actual_crc;
    ikc5_status_t st;

    if (wire == NULL || out_desc == NULL) {
        return IKC5_ERR_NULL;
    }
    if (wire_len < IKC5_KV_PAGE_WIRE_BYTES) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }
    if (!ikc5_magic_eq8(wire, IKC5_KV_PAGE_MAGIC)) {
        return IKC5_ERR_BAD_MAGIC;
    }
    expected_crc = ikc5_read_le32(wire + 92u);
    actual_crc   = ikc5_crc32c(0u, wire, 92u);
    if (expected_crc != actual_crc) {
        return IKC5_ERR_CRC_MISMATCH;
    }

    tmp.version          = ikc5_read_le32(wire + 8u);
    tmp.format           = ikc5_read_le32(wire + 12u);
    tmp.flags            = ikc5_read_le32(wire + 16u);
    tmp.layer_id         = ikc5_read_le32(wire + 20u);
    tmp.page_id          = ikc5_read_le32(wire + 24u);
    tmp.num_kv_heads     = ikc5_read_le32(wire + 28u);
    tmp.head_dim         = ikc5_read_le32(wire + 32u);
    tmp.page_tokens      = ikc5_read_le32(wire + 36u);
    tmp.group_size       = ikc5_read_le32(wire + 40u);
    tmp.valid_tokens     = ikc5_read_le32(wire + 44u);
    tmp.k_bits           = ikc5_read_le32(wire + 48u);
    tmp.v_bits           = ikc5_read_le32(wire + 52u);
    tmp.scale_elem_bytes = ikc5_read_le32(wire + 56u);
    tmp.k_data_offset    = ikc5_read_le32(wire + 60u);
    tmp.k_scale_offset   = ikc5_read_le32(wire + 64u);
    tmp.k_zero_offset    = ikc5_read_le32(wire + 68u);
    tmp.v_data_offset    = ikc5_read_le32(wire + 72u);
    tmp.v_scale_offset   = ikc5_read_le32(wire + 76u);
    tmp.v_zero_offset    = ikc5_read_le32(wire + 80u);
    tmp.page_total_bytes = ikc5_read_le32(wire + 84u);
    tmp.reserved         = ikc5_read_le32(wire + 88u);
    tmp.crc32c           = expected_crc;

    st = ikc5_kv_page_validate(&tmp);
    if (st != IKC5_OK) {
        return st;
    }

    out_desc->version          = tmp.version;
    out_desc->format           = tmp.format;
    out_desc->flags            = tmp.flags;
    out_desc->layer_id         = tmp.layer_id;
    out_desc->page_id          = tmp.page_id;
    out_desc->num_kv_heads     = tmp.num_kv_heads;
    out_desc->head_dim         = tmp.head_dim;
    out_desc->page_tokens      = tmp.page_tokens;
    out_desc->group_size       = tmp.group_size;
    out_desc->valid_tokens     = tmp.valid_tokens;
    out_desc->k_bits           = tmp.k_bits;
    out_desc->v_bits           = tmp.v_bits;
    out_desc->scale_elem_bytes = tmp.scale_elem_bytes;
    out_desc->k_data_offset    = tmp.k_data_offset;
    out_desc->k_scale_offset   = tmp.k_scale_offset;
    out_desc->k_zero_offset    = tmp.k_zero_offset;
    out_desc->v_data_offset    = tmp.v_data_offset;
    out_desc->v_scale_offset   = tmp.v_scale_offset;
    out_desc->v_zero_offset    = tmp.v_zero_offset;
    out_desc->page_total_bytes = tmp.page_total_bytes;
    out_desc->reserved         = tmp.reserved;
    out_desc->crc32c           = tmp.crc32c;
    return IKC5_OK;
}

ikc5_status_t ikc5_kv_page_metrics(const ikc5_kv_page_desc_t *desc,
                                   uint64_t *out_active_bytes,
                                   double *out_bytes_per_token,
                                   double *out_ratio_vs_fp16)
{
    ikc5_region_t regs[6];
    uint32_t count = 0u;
    uint64_t active = 0u;
    uint64_t fp16_bytes;
    ikc5_status_t st;

    if (desc == NULL || out_active_bytes == NULL ||
        out_bytes_per_token == NULL || out_ratio_vs_fp16 == NULL) {
        return IKC5_ERR_NULL;
    }
    st = ikc5_kv_compute_regions(desc, regs, &count, &active);
    if (st != IKC5_OK) {
        return st;
    }
    fp16_bytes = (uint64_t)desc->num_kv_heads * (uint64_t)desc->page_tokens *
                 (uint64_t)desc->head_dim * 4u; /* K(2B) + V(2B) */
    *out_active_bytes = active;
    *out_bytes_per_token = (double)active / (double)desc->page_tokens;
    *out_ratio_vs_fp16 = (double)active / (double)fp16_bytes;
    return IKC5_OK;
}

/* DFlash-2 / DBlaze 4-tap draft ABI descriptor */

ikc5_status_t ikc5_draft_4tap_validate(const ikc5_draft_4tap_desc_t *desc,
                                       uint32_t *out_warnings)
{
    uint32_t elem_bytes;
    uint64_t min_stride = 0u;
    uint32_t warns = 0u;
    uint32_t i;

    if (desc == NULL) {
        return IKC5_ERR_NULL;
    }
    if (desc->version != IKC5_DRAFT_4TAP_VERSION) {
        return IKC5_ERR_BAD_VERSION;
    }
    if (desc->drafter_kind < (uint32_t)IKC5_DRAFTER_DFLASH2 ||
        desc->drafter_kind > (uint32_t)IKC5_DRAFTER_GENERIC_4TAP) {
        return IKC5_ERR_BAD_FORMAT;
    }
    if ((desc->flags & ~IKC5_DRAFT_FLAG_KNOWN_MASK) != 0u || desc->reserved != 0u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (desc->target_num_layers < 4u || desc->target_num_layers > IKC5_DRAFT_MAX_LAYERS) {
        return IKC5_ERR_INVALID_ARG;
    }
    for (i = 0u; i < 4u; ++i) {
        if (desc->tap_layers[i] >= desc->target_num_layers) {
            return IKC5_ERR_INVALID_ARG;
        }
        if (i > 0u && desc->tap_layers[i] <= desc->tap_layers[i - 1u]) {
            return IKC5_ERR_INVALID_ARG;
        }
    }
    if (desc->hidden_dim < 64u || (desc->hidden_dim % 16u) != 0u) {
        return IKC5_ERR_BAD_ALIGN;
    }
    if (desc->draft_block_size == 0u || desc->draft_block_size > IKC5_DRAFT_MAX_BLOCK_SIZE) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (desc->max_batch_gate == 0u || desc->max_batch_gate > IKC5_DRAFT_MAX_BATCH_GATE) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (desc->lm4_ple_active > 1u || desc->conf_gate_x1000 > 1000u) {
        return IKC5_ERR_INVALID_ARG;
    }

    switch (desc->tap_dtype) {
    case IKC5_DTYPE_FP16: elem_bytes = 2u; break;
    case IKC5_DTYPE_BF16: elem_bytes = 2u; break;
    case IKC5_DTYPE_FP32: elem_bytes = 4u; break;
    default:
        return IKC5_ERR_BAD_FORMAT;
    }
    if ((desc->tap_stride_bytes % elem_bytes) != 0u) {
        return IKC5_ERR_BAD_ALIGN;
    }
    if (!ikc5_mul_u64_safe((uint64_t)desc->hidden_dim, (uint64_t)elem_bytes, &min_stride) ||
        (uint64_t)desc->tap_stride_bytes < min_stride) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }

    if (desc->lm4_ple_active != 0u && desc->drafter_kind == (uint32_t)IKC5_DRAFTER_DFLASH2) {
        warns |= IKC5_DRAFT_WARN_LM4_PLE_DFLASH2;
    }
    if ((desc->flags & IKC5_DRAFT_FLAG_MOE_TARGET) != 0u && desc->draft_block_size > 1u) {
        warns |= IKC5_DRAFT_WARN_MOE_TREE_FANOUT;
    }
    if (desc->max_batch_gate > 4u) {
        warns |= IKC5_DRAFT_WARN_HIGH_BATCH_GATE;
    }
    if (out_warnings != NULL) {
        *out_warnings = warns;
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_draft_4tap_serialize_le(const ikc5_draft_4tap_desc_t *desc,
                                           uint8_t out_wire[IKC5_DRAFT_4TAP_WIRE_BYTES],
                                           uint32_t *out_crc32c)
{
    uint32_t crc;
    ikc5_status_t st;

    if (desc == NULL || out_wire == NULL) {
        return IKC5_ERR_NULL;
    }
    st = ikc5_draft_4tap_validate(desc, NULL);
    if (st != IKC5_OK) {
        return st;
    }

    ikc5_magic_copy8(out_wire + 0u, IKC5_DRAFT_4TAP_MAGIC);
    ikc5_write_le32(out_wire + 8u,  desc->version);
    ikc5_write_le32(out_wire + 12u, desc->drafter_kind);
    ikc5_write_le32(out_wire + 16u, desc->flags);
    ikc5_write_le32(out_wire + 20u, desc->target_num_layers);
    ikc5_write_le32(out_wire + 24u, desc->tap_layers[0]);
    ikc5_write_le32(out_wire + 28u, desc->tap_layers[1]);
    ikc5_write_le32(out_wire + 32u, desc->tap_layers[2]);
    ikc5_write_le32(out_wire + 36u, desc->tap_layers[3]);
    ikc5_write_le32(out_wire + 40u, desc->hidden_dim);
    ikc5_write_le32(out_wire + 44u, desc->draft_block_size);
    ikc5_write_le32(out_wire + 48u, desc->max_batch_gate);
    ikc5_write_le32(out_wire + 52u, desc->tap_dtype);
    ikc5_write_le32(out_wire + 56u, desc->tap_stride_bytes);
    ikc5_write_le32(out_wire + 60u, desc->lm_head_vocab);
    ikc5_write_le32(out_wire + 64u, desc->lm4_ple_active);
    ikc5_write_le32(out_wire + 68u, desc->conf_gate_x1000);
    ikc5_write_le32(out_wire + 72u, desc->reserved);

    crc = ikc5_crc32c(0u, out_wire, 76u);
    ikc5_write_le32(out_wire + 76u, crc);
    if (out_crc32c != NULL) {
        *out_crc32c = crc;
    }
    return IKC5_OK;
}

ikc5_status_t ikc5_draft_4tap_deserialize_le(const uint8_t *wire,
                                             size_t wire_len,
                                             ikc5_draft_4tap_desc_t *out_desc,
                                             uint32_t *out_warnings)
{
    ikc5_draft_4tap_desc_t tmp;
    uint32_t expected_crc;
    uint32_t actual_crc;
    uint32_t warns = 0u;
    ikc5_status_t st;

    if (wire == NULL || out_desc == NULL) {
        return IKC5_ERR_NULL;
    }
    if (wire_len < IKC5_DRAFT_4TAP_WIRE_BYTES) {
        return IKC5_ERR_BUFFER_TOO_SMALL;
    }
    if (!ikc5_magic_eq8(wire, IKC5_DRAFT_4TAP_MAGIC)) {
        return IKC5_ERR_BAD_MAGIC;
    }
    expected_crc = ikc5_read_le32(wire + 76u);
    actual_crc   = ikc5_crc32c(0u, wire, 76u);
    if (expected_crc != actual_crc) {
        return IKC5_ERR_CRC_MISMATCH;
    }

    tmp.version           = ikc5_read_le32(wire + 8u);
    tmp.drafter_kind      = ikc5_read_le32(wire + 12u);
    tmp.flags             = ikc5_read_le32(wire + 16u);
    tmp.target_num_layers = ikc5_read_le32(wire + 20u);
    tmp.tap_layers[0]     = ikc5_read_le32(wire + 24u);
    tmp.tap_layers[1]     = ikc5_read_le32(wire + 28u);
    tmp.tap_layers[2]     = ikc5_read_le32(wire + 32u);
    tmp.tap_layers[3]     = ikc5_read_le32(wire + 36u);
    tmp.hidden_dim        = ikc5_read_le32(wire + 40u);
    tmp.draft_block_size  = ikc5_read_le32(wire + 44u);
    tmp.max_batch_gate    = ikc5_read_le32(wire + 48u);
    tmp.tap_dtype         = ikc5_read_le32(wire + 52u);
    tmp.tap_stride_bytes  = ikc5_read_le32(wire + 56u);
    tmp.lm_head_vocab     = ikc5_read_le32(wire + 60u);
    tmp.lm4_ple_active    = ikc5_read_le32(wire + 64u);
    tmp.conf_gate_x1000   = ikc5_read_le32(wire + 68u);
    tmp.reserved          = ikc5_read_le32(wire + 72u);
    tmp.crc32c            = expected_crc;

    st = ikc5_draft_4tap_validate(&tmp, &warns);
    if (st != IKC5_OK) {
        return st;
    }

    out_desc->version           = tmp.version;
    out_desc->drafter_kind      = tmp.drafter_kind;
    out_desc->flags             = tmp.flags;
    out_desc->target_num_layers = tmp.target_num_layers;
    out_desc->tap_layers[0]     = tmp.tap_layers[0];
    out_desc->tap_layers[1]     = tmp.tap_layers[1];
    out_desc->tap_layers[2]     = tmp.tap_layers[2];
    out_desc->tap_layers[3]     = tmp.tap_layers[3];
    out_desc->hidden_dim        = tmp.hidden_dim;
    out_desc->draft_block_size  = tmp.draft_block_size;
    out_desc->max_batch_gate    = tmp.max_batch_gate;
    out_desc->tap_dtype         = tmp.tap_dtype;
    out_desc->tap_stride_bytes  = tmp.tap_stride_bytes;
    out_desc->lm_head_vocab     = tmp.lm_head_vocab;
    out_desc->lm4_ple_active    = tmp.lm4_ple_active;
    out_desc->conf_gate_x1000   = tmp.conf_gate_x1000;
    out_desc->reserved          = tmp.reserved;
    out_desc->crc32c            = tmp.crc32c;
    if (out_warnings != NULL) {
        *out_warnings = warns;
    }
    return IKC5_OK;
}

/* =========================================================================
 * 5. row=1 vs row=M Speculative-Verify Argmax-Flip Contract Checker
 * ========================================================================= */

static int ikc5_validate_parity_cfg(const ikc5_verify_parity_cfg_t *cfg)
{
    if (cfg->verify_dtype != IKC5_DTYPE_FP16 &&
        cfg->verify_dtype != IKC5_DTYPE_BF16 &&
        cfg->verify_dtype != IKC5_DTYPE_FP32) {
        return 0;
    }
    if (!ikc5_f64_is_finite(cfg->abs_margin_tol) || cfg->abs_margin_tol < 0.0) {
        return 0;
    }
    if (!ikc5_f64_is_finite(cfg->rel_ulp_mult) || cfg->rel_ulp_mult < 0.0) {
        return 0;
    }
    if (cfg->fail_on_near_tie_stable > 1u || cfg->fail_on_any_flip > 1u) {
        return 0;
    }
    return 1;
}

static uint8_t ikc5_flip_severity(ikc5_flip_class_t fc)
{
    switch (fc) {
    case IKC5_FLIP_NONE_STABLE:        return 0u;
    case IKC5_FLIP_NEAR_TIE_STABLE:    return 1u;
    case IKC5_FLIP_QUANT_COLLAPSE:     return 2u;
    case IKC5_FLIP_NEAR_TIE_EXACT:     return 3u;
    case IKC5_FLIP_NEAR_TIE_PRECISION: return 4u;
    case IKC5_FLIP_HARD_DIVERGENCE:    return 5u;
    case IKC5_FLIP_NON_FINITE:         return 6u;
    default:                           return 7u;
    }
}

ikc5_status_t ikc5_check_verify_parity_f32(const ikc5_verify_parity_cfg_t *cfg,
                                           uint32_t vocab_size,
                                           const float *logits_row1,
                                           const float *logits_rowm,
                                           ikc5_verify_parity_report_t *out_report)
{
    uint32_t v;
    uint32_t t1_i = 0u, t2_i = 1u;
    uint32_t m1_i = 0u, m2_i = 1u;
    double t1_v = 0.0, t2_v = 0.0;
    double m1_v = 0.0, m2_v = 0.0;
    double max_diff = 0.0;
    double margin1, marginm, ref_mag, ulp_term, bound;
    double fp16_t1, bf16_t1;
    uint8_t fp16_hazard = 0u;
    uint8_t bf16_hazard = 0u;
    uint8_t argmax_match;
    uint8_t passed;
    ikc5_flip_class_t fc;

    if (cfg == NULL || logits_row1 == NULL || logits_rowm == NULL || out_report == NULL) {
        return IKC5_ERR_NULL;
    }
    if (vocab_size < 2u) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (!ikc5_validate_parity_cfg(cfg)) {
        return IKC5_ERR_INVALID_ARG;
    }

    /* Pass 1: finiteness check + exact top-2 scan (lowest index wins ties) + max diff. */
    for (v = 0u; v < vocab_size; ++v) {
        float r1f = logits_row1[v];
        float rmf = logits_rowm[v];
        double r1;
        double rm;
        double d;
        if (!ikc5_f32_is_finite(r1f) || !ikc5_f32_is_finite(rmf)) {
            out_report->flip_class = IKC5_FLIP_NON_FINITE;
            out_report->passed = 0u;
            out_report->argmax_match = 0u;
            out_report->fp16_cast_would_flip_or_tie = 0u;
            out_report->bf16_cast_would_flip_or_tie = 0u;
            out_report->vocab_size = vocab_size;
            out_report->top1_idx_row1 = 0u;
            out_report->top2_idx_row1 = 0u;
            out_report->top1_idx_rowm = 0u;
            out_report->top2_idx_rowm = 0u;
            out_report->top1_val_row1 = 0.0;
            out_report->top2_val_row1 = 0.0;
            out_report->top1_val_rowm = 0.0;
            out_report->top2_val_rowm = 0.0;
            out_report->margin_row1 = 0.0;
            out_report->margin_rowm = 0.0;
            out_report->rowm_gap_on_row1_top1 = 0.0;
            out_report->precision_bound = 0.0;
            out_report->max_abs_logit_diff = 0.0;
            out_report->top1_row1_delta = 0.0;
            out_report->top1_rowm_delta = 0.0;
            return IKC5_ERR_NON_FINITE;
        }
        r1 = (double)r1f;
        rm = (double)rmf;
        d = ikc5_f64_abs(rm - r1);
        if (d > max_diff) {
            max_diff = d;
        }

        if (v == 0u) {
            t1_i = 0u; t1_v = r1;
            m1_i = 0u; m1_v = rm;
        } else if (v == 1u) {
            if (r1 > t1_v) {
                t2_i = t1_i; t2_v = t1_v;
                t1_i = 1u;   t1_v = r1;
            } else {
                t2_i = 1u;   t2_v = r1;
            }
            if (rm > m1_v) {
                m2_i = m1_i; m2_v = m1_v;
                m1_i = 1u;   m1_v = rm;
            } else {
                m2_i = 1u;   m2_v = rm;
            }
        } else {
            if (r1 > t1_v) {
                t2_i = t1_i; t2_v = t1_v;
                t1_i = v;    t1_v = r1;
            } else if (r1 > t2_v) {
                t2_i = v;    t2_v = r1;
            }
            if (rm > m1_v) {
                m2_i = m1_i; m2_v = m1_v;
                m1_i = v;    m1_v = rm;
            } else if (rm > m2_v) {
                m2_i = v;    m2_v = rm;
            }
        }
    }

    /* Pass 2: test whether casting row=1 logits directly to FP16/BF16 flips or ties top1. */
    fp16_t1 = ikc5_fp16_bits_to_f64(ikc5_f32_to_fp16_rne_bits(logits_row1[t1_i]));
    bf16_t1 = ikc5_bf16_bits_to_f64(ikc5_f32_to_bf16_rne_bits(logits_row1[t1_i], NULL));
    if (!ikc5_f64_is_finite(fp16_t1)) {
        fp16_hazard = 1u;
    }
    if (!ikc5_f64_is_finite(bf16_t1)) {
        bf16_hazard = 1u;
    }
    for (v = 0u; v < vocab_size; ++v) {
        if (v == t1_i) {
            continue;
        }
        if (fp16_hazard == 0u) {
            double c16 = ikc5_fp16_bits_to_f64(ikc5_f32_to_fp16_rne_bits(logits_row1[v]));
            if (!ikc5_f64_is_finite(c16) || c16 >= fp16_t1) {
                fp16_hazard = 1u;
            }
        }
        if (bf16_hazard == 0u) {
            double cb16 = ikc5_bf16_bits_to_f64(ikc5_f32_to_bf16_rne_bits(logits_row1[v], NULL));
            if (!ikc5_f64_is_finite(cb16) || cb16 >= bf16_t1) {
                bf16_hazard = 1u;
            }
        }
        if (fp16_hazard != 0u && bf16_hazard != 0u) {
            break;
        }
    }

    margin1 = t1_v - t2_v;
    marginm = m1_v - m2_v;
    ref_mag = (ikc5_f64_abs(t1_v) >= ikc5_f64_abs(m1_v)) ? ikc5_f64_abs(t1_v) : ikc5_f64_abs(m1_v);
    ulp_term = cfg->rel_ulp_mult * ikc5_local_ulp_f64(ref_mag, cfg->verify_dtype);
    bound = (ulp_term > cfg->abs_margin_tol) ? ulp_term : cfg->abs_margin_tol;
    argmax_match = (t1_i == m1_i) ? 1u : 0u;

    if (argmax_match == 0u) {
        if (margin1 == 0.0 || marginm == 0.0) {
            fc = IKC5_FLIP_NEAR_TIE_EXACT;
        } else if (margin1 <= bound) {
            fc = IKC5_FLIP_NEAR_TIE_PRECISION;
        } else {
            fc = IKC5_FLIP_HARD_DIVERGENCE;
        }
    } else if ((cfg->verify_dtype == IKC5_DTYPE_FP16 && fp16_hazard != 0u) ||
               (cfg->verify_dtype == IKC5_DTYPE_BF16 && bf16_hazard != 0u)) {
        fc = IKC5_FLIP_QUANT_COLLAPSE;
    } else if (margin1 <= bound) {
        fc = IKC5_FLIP_NEAR_TIE_STABLE;
    } else {
        fc = IKC5_FLIP_NONE_STABLE;
    }

    passed = 1u;
    if (fc == IKC5_FLIP_HARD_DIVERGENCE) {
        passed = 0u;
    } else if (argmax_match == 0u && cfg->fail_on_any_flip != 0u) {
        passed = 0u;
    } else if ((fc == IKC5_FLIP_NEAR_TIE_STABLE || fc == IKC5_FLIP_QUANT_COLLAPSE) &&
               cfg->fail_on_near_tie_stable != 0u) {
        passed = 0u;
    }

    out_report->flip_class = fc;
    out_report->passed = passed;
    out_report->argmax_match = argmax_match;
    out_report->fp16_cast_would_flip_or_tie = fp16_hazard;
    out_report->bf16_cast_would_flip_or_tie = bf16_hazard;
    out_report->vocab_size = vocab_size;
    out_report->top1_idx_row1 = t1_i;
    out_report->top2_idx_row1 = t2_i;
    out_report->top1_idx_rowm = m1_i;
    out_report->top2_idx_rowm = m2_i;
    out_report->top1_val_row1 = t1_v;
    out_report->top2_val_row1 = t2_v;
    out_report->top1_val_rowm = m1_v;
    out_report->top2_val_rowm = m2_v;
    out_report->margin_row1 = margin1;
    out_report->margin_rowm = marginm;
    out_report->rowm_gap_on_row1_top1 = m1_v - (double)logits_rowm[t1_i];
    out_report->precision_bound = bound;
    out_report->max_abs_logit_diff = max_diff;
    out_report->top1_row1_delta = ikc5_f64_abs((double)logits_rowm[t1_i] - t1_v);
    out_report->top1_rowm_delta = ikc5_f64_abs(m1_v - (double)logits_row1[m1_i]);
    return IKC5_OK;
}

ikc5_status_t ikc5_check_verify_parity_batch_f32(const ikc5_verify_parity_cfg_t *cfg,
                                                 uint32_t num_rows,
                                                 uint32_t vocab_size,
                                                 size_t row1_stride_elems,
                                                 const float *logits_row1_base,
                                                 size_t rowm_stride_elems,
                                                 const float *logits_rowm_base,
                                                 ikc5_verify_batch_summary_t *out_summary)
{
    uint32_t r;
    uint32_t flips = 0u;
    uint32_t near_ties = 0u;
    uint32_t first_flip = UINT32_MAX;
    ikc5_flip_class_t worst = IKC5_FLIP_NONE_STABLE;
    double min_margin = 0.0;
    double max_diff = 0.0;
    uint8_t all_passed = 1u;

    if (cfg == NULL || logits_row1_base == NULL || logits_rowm_base == NULL || out_summary == NULL) {
        return IKC5_ERR_NULL;
    }
    if (num_rows == 0u || vocab_size < 2u || !ikc5_validate_parity_cfg(cfg)) {
        return IKC5_ERR_INVALID_ARG;
    }
    if (row1_stride_elems < (size_t)vocab_size || rowm_stride_elems < (size_t)vocab_size) {
        return IKC5_ERR_BAD_ALIGN;
    }
    {
        uint64_t span1 = 0u;
        uint64_t spanm = 0u;
        if (!ikc5_mul_u64_safe((uint64_t)(num_rows - 1u), (uint64_t)row1_stride_elems, &span1) ||
            !ikc5_add_u64_safe(span1, (uint64_t)vocab_size, &span1) ||
            span1 > (uint64_t)(SIZE_MAX / sizeof(float)) ||
            !ikc5_mul_u64_safe((uint64_t)(num_rows - 1u), (uint64_t)rowm_stride_elems, &spanm) ||
            !ikc5_add_u64_safe(spanm, (uint64_t)vocab_size, &spanm) ||
            spanm > (uint64_t)(SIZE_MAX / sizeof(float))) {
            return IKC5_ERR_OVERFLOW;
        }
    }

    for (r = 0u; r < num_rows; ++r) {
        ikc5_verify_parity_report_t rep;
        const float *p1 = logits_row1_base + (size_t)r * row1_stride_elems;
        const float *pm = logits_rowm_base + (size_t)r * rowm_stride_elems;
        ikc5_status_t st = ikc5_check_verify_parity_f32(cfg, vocab_size, p1, pm, &rep);
        if (st == IKC5_ERR_NON_FINITE) {
            out_summary->num_rows = num_rows;
            out_summary->flip_count = flips;
            out_summary->near_tie_count = near_ties;
            out_summary->first_flip_row = (first_flip == UINT32_MAX) ? r : first_flip;
            out_summary->worst_class = IKC5_FLIP_NON_FINITE;
            out_summary->min_margin_row1 = (r == 0u) ? 0.0 : min_margin;
            out_summary->max_abs_logit_diff = max_diff;
            out_summary->passed = 0u;
            return IKC5_ERR_NON_FINITE;
        }
        if (st != IKC5_OK) {
            return st;
        }
        if (r == 0u || rep.margin_row1 < min_margin) {
            min_margin = rep.margin_row1;
        }
        if (rep.max_abs_logit_diff > max_diff) {
            max_diff = rep.max_abs_logit_diff;
        }
        if (rep.argmax_match == 0u) {
            ++flips;
            if (first_flip == UINT32_MAX) {
                first_flip = r;
            }
        }
        if (rep.flip_class == IKC5_FLIP_NEAR_TIE_STABLE ||
            rep.flip_class == IKC5_FLIP_QUANT_COLLAPSE ||
            rep.flip_class == IKC5_FLIP_NEAR_TIE_EXACT ||
            rep.flip_class == IKC5_FLIP_NEAR_TIE_PRECISION) {
            ++near_ties;
        }
        if (ikc5_flip_severity(rep.flip_class) > ikc5_flip_severity(worst)) {
            worst = rep.flip_class;
        }
        if (rep.passed == 0u) {
            all_passed = 0u;
        }
    }

    out_summary->num_rows = num_rows;
    out_summary->flip_count = flips;
    out_summary->near_tie_count = near_ties;
    out_summary->first_flip_row = first_flip;
    out_summary->worst_class = worst;
    out_summary->min_margin_row1 = min_margin;
    out_summary->max_abs_logit_diff = max_diff;
    out_summary->passed = all_passed;
    return IKC5_OK;
}
