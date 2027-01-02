/* SPDX-License-Identifier: MIT-0 */
/*
 * IKC v2 Core single-header pure C99 SDK (also valid C++).
 * Zero heap allocation, freestanding-friendly (no libm dependency).
 *
 * Configuration macros:
 *   -DIKC_HOST_ONLY  Compile host-portable path without device-side extensions.
 *   -DIKC_NO_FMA     Enforce unfused two-step binary32 multiply and add in ikc_mul_add_f32.
 */
#ifndef IKC_CORE_H
#define IKC_CORE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IKC_VERSION_MAJOR 2
#define IKC_VERSION_MINOR 0
#define IKC_VERSION_PATCH 0
#define IKC_VERSION_STRING "2.0.0"
#define IKC_ABI_VERSION UINT32_C(2)

#ifdef IKC_HOST_ONLY
#define IKC_CONFIG_HOST_ONLY 1
#else
#define IKC_CONFIG_HOST_ONLY 0
#endif

#ifdef IKC_NO_FMA
#define IKC_CONFIG_NO_FMA 1
#else
#define IKC_CONFIG_NO_FMA 0
#endif

/* Status and error codes. */
enum ikc_status {
    IKC_OK = 0,
    IKC_ERR_NULL = 1,
    IKC_ERR_INVALID_ARG = 2,
    IKC_ERR_SHAPE = 3,
    IKC_ERR_OVERFLOW = 4,
    IKC_ERR_ALIGNMENT = 5,
    IKC_ERR_BOUNDS = 6,
    IKC_ERR_OVERLAP = 7,
    IKC_ERR_UNSUPPORTED = 8,
    IKC_ERR_NONFINITE = 9,
    IKC_ERR_MISMATCH = 10,
    IKC_ERR_TOLERANCE = 11,
    IKC_ERR_INVARIANCE = 12
};

typedef int32_t ikc_status_t;

static inline const char *ikc_status_str(int32_t status) {
    switch (status) {
        case IKC_OK:              return "ok";
        case IKC_ERR_NULL:        return "null pointer";
        case IKC_ERR_INVALID_ARG: return "invalid argument";
        case IKC_ERR_SHAPE:       return "invalid shape";
        case IKC_ERR_OVERFLOW:    return "integer overflow";
        case IKC_ERR_ALIGNMENT:   return "invalid alignment";
        case IKC_ERR_BOUNDS:      return "out of bounds";
        case IKC_ERR_OVERLAP:     return "overlapping or wrapping buffer range";
        case IKC_ERR_UNSUPPORTED: return "unsupported";
        case IKC_ERR_NONFINITE:   return "non-finite value";
        case IKC_ERR_MISMATCH:    return "exact mismatch";
        case IKC_ERR_TOLERANCE:   return "tolerance exceeded";
        case IKC_ERR_INVARIANCE:  return "batch invariance exceeded";
        default:                  return "unknown status";
    }
}

/* Checked arithmetic and address-range guards. */
static inline int ikc_checked_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out) return 0;
    if (b > UINT64_MAX - a) {
        *out = 0;
        return 0;
    }
    *out = a + b;
    return 1;
}

static inline int ikc_checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out) return 0;
    if (a != 0 && b > UINT64_MAX / a) {
        *out = 0;
        return 0;
    }
    *out = a * b;
    return 1;
}

static inline int ikc_checked_add_size(size_t a, size_t b, size_t *out) {
    if (!out) return 0;
    if (b > SIZE_MAX - a) {
        *out = 0;
        return 0;
    }
    *out = a + b;
    return 1;
}

static inline int ikc_checked_mul_size(size_t a, size_t b, size_t *out) {
    if (!out) return 0;
    if (a != 0 && b > SIZE_MAX / a) {
        *out = 0;
        return 0;
    }
    *out = a * b;
    return 1;
}

static inline int ikc_is_pow2_size(size_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
}

/* Returns 1 if [a, a + na) and [b, b + nb) overlap or either range wraps the address space. */
static inline int ikc_range_overlap_or_wrap(const void *a, size_t na, const void *b, size_t nb) {
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    if (na == 0 || nb == 0) return 0;
    if (na > UINTPTR_MAX - pa || nb > UINTPTR_MAX - pb) return 1;
    return pa < pb + nb && pb < pa + na;
}

/* IEEE-754 bit-exact inspection and ULP helpers (no strict-aliasing violations, no libm). */
static inline uint32_t ikc_f32_to_bits(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline float ikc_bits_to_f32(uint32_t bits) {
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline uint64_t ikc_f64_to_bits(double v) {
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline double ikc_bits_to_f64(uint64_t bits) {
    double v = 0.0;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline int ikc_f32_is_finite(float v) {
    return (ikc_f32_to_bits(v) & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000);
}

static inline int ikc_f32_is_nan(float v) {
    const uint32_t u = ikc_f32_to_bits(v);
    return (u & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000) && (u & UINT32_C(0x007FFFFF)) != 0u;
}

static inline int ikc_f32_is_inf(float v) {
    const uint32_t u = ikc_f32_to_bits(v);
    return (u & UINT32_C(0x7FFFFFFF)) == UINT32_C(0x7F800000);
}

static inline int ikc_f32_signbit(float v) {
    return (ikc_f32_to_bits(v) & UINT32_C(0x80000000)) != 0u;
}

static inline float ikc_f32_abs(float v) {
    return ikc_bits_to_f32(ikc_f32_to_bits(v) & UINT32_C(0x7FFFFFFF));
}

static inline int ikc_f64_is_finite(double v) {
    return (ikc_f64_to_bits(v) & UINT64_C(0x7FF0000000000000)) != UINT64_C(0x7FF0000000000000);
}

static inline int ikc_f64_is_nan(double v) {
    const uint64_t u = ikc_f64_to_bits(v);
    return (u & UINT64_C(0x7FF0000000000000)) == UINT64_C(0x7FF0000000000000) &&
           (u & UINT64_C(0x000FFFFFFFFFFFFF)) != 0u;
}

static inline int ikc_f64_is_inf(double v) {
    const uint64_t u = ikc_f64_to_bits(v);
    return (u & UINT64_C(0x7FFFFFFFFFFFFFFF)) == UINT64_C(0x7FF0000000000000);
}

static inline double ikc_f64_abs(double v) {
    return ikc_bits_to_f64(ikc_f64_to_bits(v) & UINT64_C(0x7FFFFFFFFFFFFFFF));
}

/* Lexicographic uint32 ordering for IEEE-754 binary32; maps both +0.0 and -0.0 to 0x80000000. */
static inline uint32_t ikc_f32_ordered_u32(float v) {
    const uint32_t bits = ikc_f32_to_bits(v);
    if ((bits & UINT32_C(0x7FFFFFFF)) == 0u) return UINT32_C(0x80000000);
    if (bits & UINT32_C(0x80000000)) return UINT32_C(0x80000000) - (bits & UINT32_C(0x7FFFFFFF));
    return bits | UINT32_C(0x80000000);
}

/* Computes ULP distance between two finite binary32 values (+0.0 and -0.0 have distance 0). */
static inline ikc_status_t ikc_f32_ulp_diff(float a, float b, uint32_t *out_ulp) {
    uint32_t oa, ob;
    if (!out_ulp) return IKC_ERR_NULL;
    if (!ikc_f32_is_finite(a) || !ikc_f32_is_finite(b)) {
        *out_ulp = UINT32_MAX;
        return IKC_ERR_NONFINITE;
    }
    oa = ikc_f32_ordered_u32(a);
    ob = ikc_f32_ordered_u32(b);
    *out_ulp = (oa >= ob) ? (oa - ob) : (ob - oa);
    return IKC_OK;
}

/*
 * Multiply-add helper controlled by IKC_NO_FMA:
 *   - When IKC_NO_FMA is defined: strictly unfused binary32 multiply followed by binary32 add.
 *   - Otherwise: computes the product in binary64 before adding c and rounding to binary32.
 */
static inline float ikc_mul_add_f32(float a, float b, float c) {
#ifdef IKC_NO_FMA
    volatile float prod = a * b;
    return prod + c;
#else
    return (float)((double)a * (double)b + (double)c);
#endif
}

/* IEEE-754 binary16 (FP16) bit-exact encode/decode (round-to-nearest-even, pure integer). */
static inline float ikc_fp16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        int32_t e = -14;
        if (mant == 0u) return ikc_bits_to_f32(sign);
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --e;
        }
        mant &= 0x03FFu;
        return ikc_bits_to_f32(sign | ((uint32_t)(e + 127) << 23) | (mant << 13));
    }
    if (exp == 0x1Fu) {
        if (mant == 0u) return ikc_bits_to_f32(sign | UINT32_C(0x7F800000));
        return ikc_bits_to_f32(sign | UINT32_C(0x7FC00000) | (mant << 13));
    }
    return ikc_bits_to_f32(sign | ((exp + (127u - 15u)) << 23) | (mant << 13));
}

static inline uint16_t ikc_f32_to_fp16_rne(float f) {
    const uint32_t u = ikc_f32_to_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & UINT32_C(0x007FFFFF);
    int32_t e;
    if (exp == 0xFFu) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    e = (int32_t)exp - 127;
    if (e > 15) return (uint16_t)(sign | 0x7C00u);
    if (e >= -14) {
        const uint32_t h_exp = (uint32_t)(e + 15) << 10;
        uint32_t h_mant = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return (uint16_t)(sign | (h_exp + h_mant));
    }
    if (e >= -25) {
        const uint32_t full = UINT32_C(0x00800000) | mant;
        const uint32_t shift = (uint32_t)(-1 - e); /* 14..24 */
        const uint32_t half = UINT32_C(1) << (shift - 1u);
        const uint32_t rem = full & ((UINT32_C(1) << shift) - 1u);
        uint32_t h_mant = full >> shift;
        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return (uint16_t)(sign | h_mant);
    }
    return (uint16_t)sign;
}

/* Brain Float 16 (BF16, 1-8-7) bit-exact encode/decode (round-to-nearest-even, pure integer). */
static inline float ikc_bf16_to_f32(uint16_t b) {
    return ikc_bits_to_f32(((uint32_t)b) << 16);
}

static inline uint16_t ikc_f32_to_bf16_rne(float f) {
    const uint32_t u = ikc_f32_to_bits(f);
    if ((u & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000) &&
        (u & UINT32_C(0x007FFFFF)) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    return (uint16_t)((u + UINT32_C(0x7FFF) + ((u >> 16) & 1u)) >> 16);
}

/* Data types and layout descriptor constants. */
enum ikc_dtype {
    IKC_DTYPE_UNKNOWN = 0,
    IKC_DTYPE_F32 = 1,
    IKC_DTYPE_F16 = 2,
    IKC_DTYPE_BF16 = 3,
    IKC_DTYPE_F64 = 4,
    IKC_DTYPE_I8 = 5,
    IKC_DTYPE_U8 = 6,
    IKC_DTYPE_I32 = 7,
    IKC_DTYPE_U32 = 8,
    IKC_DTYPE_I64 = 9,
    IKC_DTYPE_U64 = 10,
    IKC_DTYPE_Q8_0_PLANAR = 100,
    IKC_DTYPE_XETILE16 = 101
};

enum ikc_layout_kind {
    IKC_LAYOUT_ROW_MAJOR = 0,
    IKC_LAYOUT_STRIDED = 1,
    IKC_LAYOUT_Q8_0_PLANAR = 2,
    IKC_LAYOUT_XETILE16 = 3
};

static inline size_t ikc_dtype_elem_bytes(int32_t dtype) {
    switch (dtype) {
        case IKC_DTYPE_F32:  return 4u;
        case IKC_DTYPE_F16:  return 2u;
        case IKC_DTYPE_BF16: return 2u;
        case IKC_DTYPE_F64:  return 8u;
        case IKC_DTYPE_I8:   return 1u;
        case IKC_DTYPE_U8:   return 1u;
        case IKC_DTYPE_I32:  return 4u;
        case IKC_DTYPE_U32:  return 4u;
        case IKC_DTYPE_I64:  return 8u;
        case IKC_DTYPE_U64:  return 8u;
        default:             return 0u;
    }
}

/* Q8_0-planar layout descriptor constants (spec/ikc/layouts/q8_0_planar_v1.md). */
#define IKC_LAYOUT_ID_Q8_0_PLANAR_STR       "ikc:layout/q8_0-planar@1"
#define IKC_LAYOUT_Q8_0_PLANAR_BLOCK_ELEMS  UINT32_C(32)
#define IKC_LAYOUT_Q8_0_PLANAR_SCALE_BYTES  UINT32_C(2)
#define IKC_LAYOUT_Q8_0_PLANAR_BLOCK_BYTES  UINT32_C(34)
#define IKC_LAYOUT_Q8_0_PLANAR_K_MULTIPLE   UINT32_C(64)

/* XeTile16 layout descriptor constants (spec/ikc/layouts/xetile16_v0.md). */
#define IKC_LAYOUT_ID_XETILE16_STR          "xetile16_v0"
#define IKC_LAYOUT_XETILE16_ROWS            UINT32_C(16)
#define IKC_LAYOUT_XETILE16_COLS            UINT32_C(256)
#define IKC_LAYOUT_XETILE16_MAX_K           INT32_C(1048576)
#define IKC_LAYOUT_XETILE16_MAX_TILE_HW     UINT32_C(2112)

#define IKC_LAYOUT_XETILE16_TYPE_Q4_0       UINT32_C(2)
#define IKC_LAYOUT_XETILE16_TYPE_Q2_K       UINT32_C(10)
#define IKC_LAYOUT_XETILE16_TYPE_Q3_K       UINT32_C(11)
#define IKC_LAYOUT_XETILE16_TYPE_Q4_K       UINT32_C(12)
#define IKC_LAYOUT_XETILE16_TYPE_Q6_K       UINT32_C(14)
#define IKC_LAYOUT_XETILE16_TYPE_IQ2_XXS    UINT32_C(16)
#define IKC_LAYOUT_XETILE16_TYPE_IQ2_XS     UINT32_C(17)
#define IKC_LAYOUT_XETILE16_TYPE_IQ3_XXS    UINT32_C(18)
#define IKC_LAYOUT_XETILE16_TYPE_IQ1_S      UINT32_C(19)
#define IKC_LAYOUT_XETILE16_TYPE_IQ3_S      UINT32_C(21)
#define IKC_LAYOUT_XETILE16_TYPE_IQ2_S      UINT32_C(22)
#define IKC_LAYOUT_XETILE16_TYPE_IQ4_XS     UINT32_C(23)
#define IKC_LAYOUT_XETILE16_TYPE_IQ1_M      UINT32_C(29)
#define IKC_LAYOUT_XETILE16_TYPE_MXFP4      UINT32_C(39)
#define IKC_LAYOUT_XETILE16_TYPE_Q2_0       UINT32_C(42)
#define IKC_LAYOUT_XETILE16_TYPE_MXFP8      UINT32_C(44)

static inline size_t ikc_layout_xetile16_bytes_per_256(uint32_t type) {
    switch (type) {
        case IKC_LAYOUT_XETILE16_TYPE_Q4_0:    return 144u;
        case IKC_LAYOUT_XETILE16_TYPE_Q2_K:    return 84u;
        case IKC_LAYOUT_XETILE16_TYPE_Q3_K:    return 110u;
        case IKC_LAYOUT_XETILE16_TYPE_Q4_K:    return 144u;
        case IKC_LAYOUT_XETILE16_TYPE_Q6_K:    return 210u;
        case IKC_LAYOUT_XETILE16_TYPE_IQ2_XXS: return 66u;
        case IKC_LAYOUT_XETILE16_TYPE_IQ2_XS:  return 74u;
        case IKC_LAYOUT_XETILE16_TYPE_IQ3_XXS: return 98u;
        case IKC_LAYOUT_XETILE16_TYPE_IQ1_S:   return 50u;
        case IKC_LAYOUT_XETILE16_TYPE_IQ3_S:   return 110u;
        case IKC_LAYOUT_XETILE16_TYPE_IQ2_S:   return 82u;
        case IKC_LAYOUT_XETILE16_TYPE_IQ4_XS:  return 136u;
        case IKC_LAYOUT_XETILE16_TYPE_IQ1_M:   return 56u;
        case IKC_LAYOUT_XETILE16_TYPE_MXFP4:   return 136u;
        case IKC_LAYOUT_XETILE16_TYPE_Q2_0:    return 72u;
        case IKC_LAYOUT_XETILE16_TYPE_MXFP8:   return 264u;
        default:                               return 0u;
    }
}

static inline ikc_status_t ikc_q8_0_planar_desc_bytes(
    int32_t n_rows, int32_t k_cols, size_t *out_total, size_t *out_qs, size_t *out_scales) {
    size_t blocks = 0;
    size_t total = 0;
    size_t qs = 0;
    size_t scales = 0;
    if (out_total) *out_total = 0;
    if (out_qs) *out_qs = 0;
    if (out_scales) *out_scales = 0;
    if (n_rows <= 0 || k_cols <= 0 || ((uint32_t)k_cols % IKC_LAYOUT_Q8_0_PLANAR_K_MULTIPLE) != 0u) {
        return IKC_ERR_SHAPE;
    }
    if (!ikc_checked_mul_size((size_t)n_rows, (size_t)k_cols / IKC_LAYOUT_Q8_0_PLANAR_BLOCK_ELEMS, &blocks) ||
        !ikc_checked_mul_size(blocks, IKC_LAYOUT_Q8_0_PLANAR_BLOCK_BYTES, &total) ||
        !ikc_checked_mul_size(blocks, IKC_LAYOUT_Q8_0_PLANAR_BLOCK_ELEMS, &qs) ||
        !ikc_checked_mul_size(blocks, IKC_LAYOUT_Q8_0_PLANAR_SCALE_BYTES, &scales)) {
        return IKC_ERR_OVERFLOW;
    }
    if (out_total) *out_total = total;
    if (out_qs) *out_qs = qs;
    if (out_scales) *out_scales = scales;
    return IKC_OK;
}

static inline ikc_status_t ikc_xetile16_desc_bytes(
    uint32_t type, int32_t n_rows, int32_t k_cols, size_t *out_total, size_t *out_band_hw) {
    const size_t bytes_per_256 = ikc_layout_xetile16_bytes_per_256(type);
    size_t tiles_k = 0;
    size_t band_bytes = 0;
    size_t total = 0;
    if (out_total) *out_total = 0;
    if (out_band_hw) *out_band_hw = 0;
    if (bytes_per_256 == 0u) return IKC_ERR_UNSUPPORTED;
    if (n_rows <= 0 || ((uint32_t)n_rows % IKC_LAYOUT_XETILE16_ROWS) != 0u ||
        k_cols <= 0 || ((uint32_t)k_cols % IKC_LAYOUT_XETILE16_COLS) != 0u ||
        k_cols > IKC_LAYOUT_XETILE16_MAX_K) {
        return IKC_ERR_SHAPE;
    }
    tiles_k = (size_t)k_cols / IKC_LAYOUT_XETILE16_COLS;
    if (!ikc_checked_mul_size(tiles_k, (size_t)IKC_LAYOUT_XETILE16_ROWS * bytes_per_256, &band_bytes) ||
        !ikc_checked_mul_size(band_bytes, (size_t)n_rows / IKC_LAYOUT_XETILE16_ROWS, &total)) {
        return IKC_ERR_OVERFLOW;
    }
    if (out_total) *out_total = total;
    if (out_band_hw) *out_band_hw = band_bytes / 2u;
    return IKC_OK;
}

/* Tensor descriptor and alignment/stride/bounds validation. */
#define IKC_MAX_RANK 8u

typedef struct ikc_tensor_desc_t {
    uint32_t abi_version;
    int32_t dtype;
    uint32_t layout_id;
    uint32_t rank;
    uint64_t dims[IKC_MAX_RANK];
    uint64_t strides[IKC_MAX_RANK]; /* element strides for row-major / strided layouts */
    size_t byte_offset;
    size_t byte_size;               /* total backing buffer capacity in bytes */
    size_t alignment;               /* 0 (unconstrained) or power of two */
} ikc_tensor_desc_t;

static inline ikc_status_t ikc_tensor_span_bytes(const ikc_tensor_desc_t *desc, size_t *out_span) {
    size_t elem_bytes = 0;
    uint64_t max_elem_idx = 0;
    uint64_t total_elems_span = 0;
    uint64_t total_bytes = 0;
    uint32_t i = 0;
    if (!desc || !out_span) return IKC_ERR_NULL;
    *out_span = 0;
    if (desc->rank == 0u || desc->rank > IKC_MAX_RANK) return IKC_ERR_SHAPE;
    elem_bytes = ikc_dtype_elem_bytes(desc->dtype);
    if (elem_bytes == 0u) return IKC_ERR_UNSUPPORTED;
    for (i = 0; i < desc->rank; ++i) {
        uint64_t extent = 0;
        if (desc->dims[i] == 0u || desc->strides[i] == 0u) return IKC_ERR_SHAPE;
        if (!ikc_checked_mul_u64(desc->dims[i] - 1u, desc->strides[i], &extent) ||
            !ikc_checked_add_u64(max_elem_idx, extent, &max_elem_idx)) {
            return IKC_ERR_OVERFLOW;
        }
    }
    if (!ikc_checked_add_u64(max_elem_idx, 1u, &total_elems_span) ||
        !ikc_checked_mul_u64(total_elems_span, (uint64_t)elem_bytes, &total_bytes)) {
        return IKC_ERR_OVERFLOW;
    }
    if (total_bytes > (uint64_t)SIZE_MAX) return IKC_ERR_OVERFLOW;
    *out_span = (size_t)total_bytes;
    return IKC_OK;
}

static inline ikc_status_t ikc_tensor_validate(const ikc_tensor_desc_t *desc, const void *base_ptr) {
    size_t span = 0;
    size_t end_off = 0;
    ikc_status_t st;
    if (!desc) return IKC_ERR_NULL;
    if (desc->abi_version != IKC_ABI_VERSION) return IKC_ERR_INVALID_ARG;
    if (desc->alignment != 0u && !ikc_is_pow2_size(desc->alignment)) return IKC_ERR_ALIGNMENT;
    if (desc->layout_id == IKC_LAYOUT_Q8_0_PLANAR) {
        size_t total = 0;
        if (desc->dtype != IKC_DTYPE_Q8_0_PLANAR) return IKC_ERR_INVALID_ARG;
        if (desc->rank != 2u) return IKC_ERR_SHAPE;
        if (desc->dims[0] == 0u || desc->dims[1] == 0u ||
            desc->dims[0] > (uint64_t)INT32_MAX || desc->dims[1] > (uint64_t)INT32_MAX) {
            return IKC_ERR_SHAPE;
        }
        st = ikc_q8_0_planar_desc_bytes((int32_t)desc->dims[0], (int32_t)desc->dims[1], &total, NULL, NULL);
        if (st != IKC_OK) return st;
        span = total;
    } else if (desc->layout_id == IKC_LAYOUT_ROW_MAJOR || desc->layout_id == IKC_LAYOUT_STRIDED) {
        st = ikc_tensor_span_bytes(desc, &span);
        if (st != IKC_OK) return st;
    } else {
        return IKC_ERR_UNSUPPORTED;
    }
    if (!ikc_checked_add_size(desc->byte_offset, span, &end_off)) return IKC_ERR_OVERFLOW;
    if (end_off > desc->byte_size) return IKC_ERR_BOUNDS;
    if (base_ptr != NULL) {
        const uintptr_t addr = (uintptr_t)base_ptr;
        if (desc->byte_size > UINTPTR_MAX - addr) return IKC_ERR_OVERLAP;
        if (desc->alignment != 0u && (((addr + (uintptr_t)desc->byte_offset) & (desc->alignment - 1u)) != 0u)) {
            return IKC_ERR_ALIGNMENT;
        }
    }
    return IKC_OK;
}

static inline ikc_status_t ikc_tensor_validate_contiguous_row_major(
    const ikc_tensor_desc_t *desc, const void *base_ptr) {
    uint64_t expected = 1u;
    uint32_t i;
    ikc_status_t st = ikc_tensor_validate(desc, base_ptr);
    if (st != IKC_OK) return st;
    if (desc->layout_id != IKC_LAYOUT_ROW_MAJOR) return IKC_ERR_INVALID_ARG;
    for (i = desc->rank; i-- > 0;) {
        if (desc->strides[i] != expected) return IKC_ERR_SHAPE;
        if (!ikc_checked_mul_u64(expected, desc->dims[i], &expected)) return IKC_ERR_OVERFLOW;
    }
    return IKC_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* IKC_CORE_H */
