/* SPDX-License-Identifier: MIT-0 */
/*
 * gguf_m2_compat.c — Pure ISO C99 zero-heap reference oracle implementation
 * for M2 (BACKLOG_2027.md:70).
 *
 * Dependencies: <stddef.h>, <stdint.h>, <string.h> ONLY.
 * Zero heap allocation (no malloc/calloc/realloc/free).
 * Zero libm dependency.
 */

#include "gguf_m2_compat.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* =========================================================================
 * Compile-time sanity checks (pure C99 array-size trick)
 * ========================================================================= */

typedef char gm2_chk_f32_size[(sizeof(float) == 4u) ? 1 : -1];
typedef char gm2_chk_f64_size[(sizeof(double) == 8u) ? 1 : -1];

/* =========================================================================
 * Small internal byte / string helpers
 * ========================================================================= */

static uint16_t gm2_read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8));
}

static int gm2_decode_i8(uint8_t b) {
    /* Portable ISO C99 two's-complement decode without implementation-defined
     * unsigned->signed narrowing. */
    return (b < 128u) ? (int)b : ((int)b - 256);
}

static float gm2_u32_to_f32(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static double gm2_u64_to_f64(uint64_t bits) {
    double d;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

static uint32_t gm2_f32_to_u32(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
}

static int gm2_is_ident_char(unsigned char c) {
    if (c >= (unsigned char)'A' && c <= (unsigned char)'Z') return 1;
    if (c >= (unsigned char)'a' && c <= (unsigned char)'z') return 1;
    if (c >= (unsigned char)'0' && c <= (unsigned char)'9') return 1;
    if (c == (unsigned char)'.' || c == (unsigned char)'_' ||
        c == (unsigned char)'-') {
        return 1;
    }
    return 0;
}

static char gm2_ascii_lower(char c) {
    if (c >= 'A' && c <= 'Z') {
        return (char)(c + ('a' - 'A'));
    }
    return c;
}

static int gm2_slice_eq_lit(const char *s, size_t len, const char *lit) {
    size_t l = strlen(lit);
    if (len != l) return 0;
    return memcmp(s, lit, l) == 0;
}

static int gm2_slice_ends_with_lit(const char *s, size_t len, const char *suf) {
    size_t sl = strlen(suf);
    if (len < sl) return 0;
    return memcmp(s + (len - sl), suf, sl) == 0;
}

static int gm2_slice_contains_ci(const char *s, size_t len, const char *needle) {
    size_t nl = strlen(needle);
    size_t i;
    size_t j;
    if (nl == 0u) return 1;
    if (len < nl) return 0;
    for (i = 0u; i + nl <= len; ++i) {
        int match = 1;
        for (j = 0u; j < nl; ++j) {
            if (gm2_ascii_lower(s[i + j]) != gm2_ascii_lower(needle[j])) {
                match = 0;
                break;
            }
        }
        if (match) return 1;
    }
    return 0;
}

static uint64_t gm2_fnv1a_64(const char *s, size_t len) {
    uint64_t h = UINT64_C(14695981039346656037);
    size_t i;
    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t gm2_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

/* =========================================================================
 * Status strings
 * ========================================================================= */

const char *gm2_status_str(gm2_status_t status) {
    switch (status) {
        case GM2_OK:                           return "OK";
        case GM2_ERR_NULL_ARG:                 return "ERR_NULL_ARG";
        case GM2_ERR_INVALID_DIMS:             return "ERR_INVALID_DIMS";
        case GM2_ERR_ZERO_OR_NEG_DIM:          return "ERR_ZERO_OR_NEG_DIM";
        case GM2_ERR_UNUSED_DIM_NOT_ONE:       return "ERR_UNUSED_DIM_NOT_ONE";
        case GM2_ERR_DIM_ALIGN:                return "ERR_DIM_ALIGN";
        case GM2_ERR_OVERFLOW:                 return "ERR_OVERFLOW";
        case GM2_ERR_UNKNOWN_TYPE:             return "ERR_UNKNOWN_TYPE";
        case GM2_ERR_BLOCK_SIZE_MISMATCH:      return "ERR_BLOCK_SIZE_MISMATCH";
        case GM2_ERR_TYPE40_FORK_COLLISION:    return "ERR_TYPE40_FORK_COLLISION";
        case GM2_ERR_HADAMARD_UNSUPPORTED:     return "ERR_HADAMARD_UNSUPPORTED";
        case GM2_ERR_INVALID_NAME:             return "ERR_INVALID_NAME";
        case GM2_ERR_DUPLICATE_TENSOR:         return "ERR_DUPLICATE_TENSOR";
        case GM2_ERR_TOO_MANY_TENSORS:         return "ERR_TOO_MANY_TENSORS";
        case GM2_ERR_GU_SHAPE_MISMATCH:        return "ERR_GU_SHAPE_MISMATCH";
        case GM2_ERR_BUFFER_TOO_SMALL:         return "ERR_BUFFER_TOO_SMALL";
        case GM2_ERR_SCALE_ZERO:               return "ERR_SCALE_ZERO";
        case GM2_ERR_SCALE_SUBNORMAL:          return "ERR_SCALE_SUBNORMAL";
        case GM2_ERR_SCALE_INF:                return "ERR_SCALE_INF";
        case GM2_ERR_SCALE_NAN:                return "ERR_SCALE_NAN";
        case GM2_ERR_INVALID_CODEPOINT:        return "ERR_INVALID_CODEPOINT";
        case GM2_ERR_BF16_RANGE_OR_NONFINITE:  return "ERR_BF16_RANGE_OR_NONFINITE";
        case GM2_ERR_INVALID_STRING:           return "ERR_INVALID_STRING";
        case GM2_ERR_UNKNOWN_ARCH_OR_PROJ:     return "ERR_UNKNOWN_ARCH_OR_PROJ";
        case GM2_ERR_ALIAS_FINGERPRINT_FAILED: return "ERR_ALIAS_FINGERPRINT_FAILED";
        case GM2_ERR_PREFIX_COLLISION:         return "ERR_PREFIX_COLLISION";
        case GM2_ERR_NAMESPACE_CONFLICT:       return "ERR_NAMESPACE_CONFLICT";
        case GM2_ERR_TARGET_DIM_MISMATCH:      return "ERR_TARGET_DIM_MISMATCH";
        case GM2_ERR_ROPE_ORDER_CONFLICT:      return "ERR_ROPE_ORDER_CONFLICT";
        case GM2_ERR_ROPE_SECTIONS_INVALID:    return "ERR_ROPE_SECTIONS_INVALID";
        case GM2_ERR_ASSUMED_LAYOUT_BLOCKED:   return "ERR_ASSUMED_LAYOUT_BLOCKED";
    }
    return "ERR_UNKNOWN";
}

/* =========================================================================
 * Module 1: Verified Type Traits Table, Shape Collapse & GU Batch Audit
 * ========================================================================= */

static const gm2_type_traits_t GM2_TYPE_TABLE[] = {
    { GM2_GGML_F32,    "F32",    1u,   4u,   0, 0 },
    { GM2_GGML_F16,    "F16",    1u,   2u,   0, 0 },
    { GM2_GGML_Q4_0,   "Q4_0",   32u,  18u,  1, 0 },
    { GM2_GGML_Q4_1,   "Q4_1",   32u,  20u,  1, 0 },
    { GM2_GGML_Q5_0,   "Q5_0",   32u,  22u,  1, 0 },
    { GM2_GGML_Q5_1,   "Q5_1",   32u,  24u,  1, 0 },
    { GM2_GGML_Q8_0,   "Q8_0",   32u,  34u,  1, 0 },
    { GM2_GGML_Q8_1,   "Q8_1",   32u,  36u,  1, 0 },
    { GM2_GGML_Q2_K,   "Q2_K",   256u, 84u,  1, 0 },
    { GM2_GGML_Q3_K,   "Q3_K",   256u, 110u, 1, 0 },
    { GM2_GGML_Q4_K,   "Q4_K",   256u, 144u, 1, 0 },
    { GM2_GGML_Q5_K,   "Q5_K",   256u, 176u, 1, 0 },
    { GM2_GGML_Q6_K,   "Q6_K",   256u, 210u, 1, 0 },
    { GM2_GGML_Q8_K,    "Q8_K",    256u, 292u, 1, 0 },
    { GM2_GGML_IQ2_XXS, "IQ2_XXS", 256u, 66u,  1, 0 },
    { GM2_GGML_IQ2_XS,  "IQ2_XS",  256u, 74u,  1, 0 },
    { GM2_GGML_IQ3_XXS, "IQ3_XXS", 256u, 98u,  1, 0 },
    { GM2_GGML_IQ1_S,   "IQ1_S",   256u, 50u,  1, 0 },
    { GM2_GGML_IQ4_NL,  "IQ4_NL",  32u,  18u,  1, 0 },
    { GM2_GGML_IQ3_S,   "IQ3_S",   256u, 110u, 1, 0 },
    { GM2_GGML_IQ2_S,   "IQ2_S",   256u, 82u,  1, 0 },
    { GM2_GGML_IQ4_XS,  "IQ4_XS",  256u, 136u, 1, 0 },
    { GM2_GGML_I8,      "I8",      1u,   1u,   0, 0 },
    { GM2_GGML_I16,     "I16",     1u,   2u,   0, 0 },
    { GM2_GGML_I32,     "I32",     1u,   4u,   0, 0 },
    { GM2_GGML_I64,     "I64",     1u,   8u,   0, 0 },
    { GM2_GGML_F64,     "F64",     1u,   8u,   0, 0 },
    { GM2_GGML_IQ1_M,   "IQ1_M",   256u, 56u,  1, 0 },
    { GM2_GGML_BF16,    "BF16",    1u,   2u,   0, 0 },
    { GM2_GGML_TQ1_0,  "TQ1_0",  256u, 54u,  1, 1 },
    { GM2_GGML_TQ2_0,  "TQ2_0",  256u, 66u,  1, 0 },
    { GM2_GGML_MXFP4,  "MXFP4",  32u,  17u,  1, 0 },
    { GM2_GGML_NVFP4,  "NVFP4",  64u,  36u,  1, 0 },
    { GM2_GGML_Q2_0,   "Q2_0",   64u,  18u,  1, 1 },
    { GM2_GGML_PTQ1_0, "PTQ1_0", 256u, 54u,  1, 1 }
};

const gm2_type_traits_t *gm2_lookup_type_traits(uint32_t ggml_type) {
    size_t i;
    size_t n = sizeof(GM2_TYPE_TABLE) / sizeof(GM2_TYPE_TABLE[0]);
    for (i = 0u; i < n; ++i) {
        if (GM2_TYPE_TABLE[i].type_id == ggml_type) {
            return &GM2_TYPE_TABLE[i];
        }
    }
    return NULL;
}

gm2_status_t gm2_ggml_to_ikc_dtype(uint32_t ggml_type, uint32_t *out_ikc_dtype) {
    if (out_ikc_dtype == NULL) return GM2_ERR_NULL_ARG;
    switch (ggml_type) {
        case GM2_GGML_I8:
            *out_ikc_dtype = GM2_IKC_DTYPE_I8;
            return GM2_OK;
        case GM2_GGML_Q5_1:
            *out_ikc_dtype = GM2_IKC_DTYPE_Q5_1;
            return GM2_OK;
        default:
            return GM2_ERR_UNKNOWN_TYPE;
    }
}

gm2_status_t gm2_validate_ident_str(const char *s, size_t len, size_t max_len) {
    size_t i;
    if (s == NULL) return GM2_ERR_INVALID_STRING;
    if (len == 0u || len > max_len) return GM2_ERR_INVALID_STRING;
    for (i = 0u; i < len; ++i) {
        if (!gm2_is_ident_char((unsigned char)s[i])) {
            return GM2_ERR_INVALID_STRING;
        }
    }
    return GM2_OK;
}

static gm2_status_t gm2_checked_nbytes_impl(
    const int64_t ne[GM2_MAX_DIMS],
    uint32_t      ggml_type,
    uint64_t     *out_elems,
    uint64_t     *out_bytes
) {
    const gm2_type_traits_t *tr;
    uint64_t elems;
    uint64_t blocks;
    uint64_t bytes;
    size_t d;

    if (ne == NULL || out_bytes == NULL) return GM2_ERR_NULL_ARG;

    tr = gm2_lookup_type_traits(ggml_type);
    if (tr == NULL || tr->blck_size == 0u || tr->type_size == 0u) {
        return GM2_ERR_UNKNOWN_TYPE;
    }

    for (d = 0u; d < GM2_MAX_DIMS; ++d) {
        if (ne[d] <= 0) return GM2_ERR_ZERO_OR_NEG_DIM;
    }

    if (((uint64_t)ne[0] % (uint64_t)tr->blck_size) != 0u) {
        return GM2_ERR_DIM_ALIGN;
    }

    elems = (uint64_t)ne[0];
    if (elems > GM2_MAX_ELEMS_CAP) return GM2_ERR_OVERFLOW;

    for (d = 1u; d < GM2_MAX_DIMS; ++d) {
        uint64_t dim = (uint64_t)ne[d];
        if (dim > GM2_MAX_ELEMS_CAP / elems) {
            return GM2_ERR_OVERFLOW;
        }
        elems *= dim;
    }

    blocks = elems / (uint64_t)tr->blck_size;
    if (blocks == 0u || blocks > UINT64_MAX / (uint64_t)tr->type_size) {
        return GM2_ERR_OVERFLOW;
    }
    bytes = blocks * (uint64_t)tr->type_size;

    if (out_elems != NULL) *out_elems = elems;
    *out_bytes = bytes;
    return GM2_OK;
}

gm2_status_t gm2_checked_tensor_nbytes(
    const int64_t ne[GM2_MAX_DIMS],
    uint32_t      ggml_type,
    uint64_t     *out_bytes
) {
    return gm2_checked_nbytes_impl(ne, ggml_type, NULL, out_bytes);
}

gm2_status_t gm2_canonicalize_shape(
    uint32_t           n_dims,
    const int64_t      ne[GM2_MAX_DIMS],
    uint32_t           ggml_type,
    gm2_canon_shape_t *out
) {
    int64_t padded[GM2_MAX_DIMS];
    uint32_t eff;
    uint32_t d;
    uint64_t elems = 0u;
    uint64_t bytes = 0u;
    uint32_t warnings = GM2_WARN_NONE;
    int interior_one = 0;
    gm2_status_t st;

    if (ne == NULL || out == NULL) return GM2_ERR_NULL_ARG;
    if (n_dims == 0u || n_dims > GM2_MAX_DIMS) return GM2_ERR_INVALID_DIMS;

    for (d = 0u; d < n_dims; ++d) {
        if (ne[d] <= 0) return GM2_ERR_ZERO_OR_NEG_DIM;
        padded[d] = ne[d];
    }
    for (d = n_dims; d < GM2_MAX_DIMS; ++d) {
        if (ne[d] != 1) return GM2_ERR_UNUSED_DIM_NOT_ONE;
        padded[d] = 1;
    }

    st = gm2_checked_nbytes_impl(padded, ggml_type, &elems, &bytes);
    if (st != GM2_OK) return st;

    eff = n_dims;
    while (eff > 1u && padded[eff - 1u] == 1) {
        --eff;
    }
    if (eff < n_dims) {
        warnings |= GM2_WARN_TRAILING_SINGLETON_COLLAPSED;
    }

    for (d = 0u; d + 1u < eff; ++d) {
        if (padded[d] == 1) {
            interior_one = 1;
            break;
        }
    }

    out->orig_dims = n_dims;
    out->eff_dims = eff;
    for (d = 0u; d < GM2_MAX_DIMS; ++d) {
        out->ne_padded[d] = padded[d];
    }
    out->n_elems = elems;
    out->expected_nbytes = bytes;
    out->warnings = warnings;
    out->has_interior_singleton = interior_one;
    return GM2_OK;
}

gm2_status_t gm2_validate_tensor_desc(
    const gm2_tensor_desc_t *desc,
    gm2_canon_shape_t       *out
) {
    gm2_canon_shape_t local;
    gm2_status_t st;

    if (desc == NULL) return GM2_ERR_NULL_ARG;
    if (gm2_validate_ident_str(desc->name, desc->name_len,
                               GM2_MAX_TENSOR_NAME) != GM2_OK) {
        return GM2_ERR_INVALID_NAME;
    }

    st = gm2_canonicalize_shape(desc->n_dims, desc->ne, desc->ggml_type, &local);
    if (st != GM2_OK) return st;

    if (desc->has_actual_nbytes && desc->actual_nbytes != local.expected_nbytes) {
        return GM2_ERR_BLOCK_SIZE_MISMATCH;
    }

    if (out != NULL) *out = local;
    return GM2_OK;
}

gm2_status_t gm2_check_type40_collision(
    const gm2_tensor_desc_t *desc,
    const char              *quant_tag,
    size_t                   quant_tag_len
) {
    gm2_canon_shape_t sh;
    gm2_status_t st;

    if (desc == NULL) return GM2_ERR_NULL_ARG;
    if (desc->ggml_type != GM2_GGML_NVFP4) return GM2_OK;

    if (quant_tag != NULL && quant_tag_len > 0u) {
        if (gm2_slice_contains_ci(quant_tag, quant_tag_len, "fractal") ||
            gm2_slice_contains_ci(quant_tag, quant_tag_len, "modchip")) {
            return GM2_ERR_TYPE40_FORK_COLLISION;
        }
    }

    st = gm2_canonicalize_shape(desc->n_dims, desc->ne, desc->ggml_type, &sh);
    if (st != GM2_OK) return GM2_ERR_TYPE40_FORK_COLLISION;

    if (!desc->has_actual_nbytes || desc->actual_nbytes != sh.expected_nbytes) {
        return GM2_ERR_TYPE40_FORK_COLLISION;
    }
    return GM2_OK;
}

gm2_status_t gm2_check_q2_0_hadamard_flag(
    int has_hadamard_flag,
    int hadamard_enabled
) {
    if (has_hadamard_flag && !hadamard_enabled) {
        return GM2_ERR_HADAMARD_UNSUPPORTED;
    }
    return GM2_OK;
}

/* Parses blk.<L>.ffn_{gate,up}{,_exps,_shexp}.weight strictly. */
typedef struct gm2_ffn_key {
    int      valid;
    int      is_gate;     /* 1 = gate, 0 = up */
    int      is_moe_exps;
    int      is_shared_exp;
    uint32_t layer_index;
} gm2_ffn_key_t;

static int gm2_parse_ffn_gu_name(const char *s, size_t len, gm2_ffn_key_t *out) {
    size_t pos = 4u;
    uint64_t layer = 0u;
    size_t digits = 0u;
    const char *rest;
    size_t rlen;

    out->valid = 0;
    if (len < 16u || memcmp(s, "blk.", 4u) != 0) return 0;

    while (pos < len && s[pos] >= '0' && s[pos] <= '9') {
        layer = layer * 10u + (uint64_t)(s[pos] - '0');
        if (layer > UINT32_MAX) return 0;
        ++pos;
        ++digits;
    }
    if (digits == 0u || pos >= len || s[pos] != '.') return 0;
    ++pos;

    rest = s + pos;
    rlen = len - pos;

    out->layer_index = (uint32_t)layer;
    out->is_moe_exps = 0;
    out->is_shared_exp = 0;

    if (gm2_slice_eq_lit(rest, rlen, "ffn_gate.weight")) {
        out->is_gate = 1;
    } else if (gm2_slice_eq_lit(rest, rlen, "ffn_up.weight")) {
        out->is_gate = 0;
    } else if (gm2_slice_eq_lit(rest, rlen, "ffn_gate_exps.weight")) {
        out->is_gate = 1;
        out->is_moe_exps = 1;
    } else if (gm2_slice_eq_lit(rest, rlen, "ffn_up_exps.weight")) {
        out->is_gate = 0;
        out->is_moe_exps = 1;
    } else if (gm2_slice_eq_lit(rest, rlen, "ffn_gate_shexp.weight")) {
        out->is_gate = 1;
        out->is_shared_exp = 1;
    } else if (gm2_slice_eq_lit(rest, rlen, "ffn_up_shexp.weight")) {
        out->is_gate = 0;
        out->is_shared_exp = 1;
    } else {
        return 0;
    }

    out->valid = 1;
    return 1;
}

static int gm2_same_canon_shape(
    const gm2_canon_shape_t *a,
    const gm2_canon_shape_t *b
) {
    size_t d;
    if (a->eff_dims != b->eff_dims) return 0;
    for (d = 0u; d < GM2_MAX_DIMS; ++d) {
        if (a->ne_padded[d] != b->ne_padded[d]) return 0;
    }
    return 1;
}

/* 16384-bit (2048 B) stack Bloom filter for fast exact duplicate detection. */
#define GM2_BLOOM_WORDS 256u
#define GM2_BLOOM_BITS  (GM2_BLOOM_WORDS * 64u)

static int gm2_bloom_test_and_set(uint64_t bloom[GM2_BLOOM_WORDS], uint64_t h) {
    uint64_t b1 = h & (GM2_BLOOM_BITS - 1u);
    uint64_t b2 = gm2_mix64(h) & (GM2_BLOOM_BITS - 1u);
    uint64_t m1 = UINT64_C(1) << (b1 & 63u);
    uint64_t m2 = UINT64_C(1) << (b2 & 63u);
    size_t w1 = (size_t)(b1 >> 6);
    size_t w2 = (size_t)(b2 >> 6);
    int hit = ((bloom[w1] & m1) != 0u) && ((bloom[w2] & m2) != 0u);
    bloom[w1] |= m1;
    bloom[w2] |= m2;
    return hit;
}

gm2_status_t gm2_audit_tensor_batch(
    const gm2_tensor_desc_t *tensors,
    size_t                   count,
    gm2_batch_report_t      *report,
    gm2_gu_pair_result_t    *gu_out,
    size_t                   gu_cap
) {
    uint64_t bloom[GM2_BLOOM_WORDS];
    size_t i;
    size_t j;
    gm2_batch_report_t rep;

    if (report == NULL) return GM2_ERR_NULL_ARG;
    if (count > 0u && tensors == NULL) return GM2_ERR_NULL_ARG;
    if (gu_cap > 0u && gu_out == NULL) return GM2_ERR_NULL_ARG;
    if (count > GM2_MAX_BATCH_TENSORS) return GM2_ERR_TOO_MANY_TENSORS;

    memset(&rep, 0, sizeof(rep));
    memset(bloom, 0, sizeof(bloom));
    rep.total_tensors = count;

    /* Pass 1: validate every tensor descriptor & check exact duplicates. */
    for (i = 0u; i < count; ++i) {
        gm2_canon_shape_t sh;
        gm2_status_t st = gm2_validate_tensor_desc(&tensors[i], &sh);
        uint64_t h;
        if (st != GM2_OK) {
            rep.first_error_index = i;
            *report = rep;
            return st;
        }

        h = gm2_fnv1a_64(tensors[i].name, tensors[i].name_len);
        if (gm2_bloom_test_and_set(bloom, h)) {
            for (j = 0u; j < i; ++j) {
                if (tensors[j].name_len == tensors[i].name_len &&
                    memcmp(tensors[j].name, tensors[i].name,
                           tensors[i].name_len) == 0) {
                    rep.first_error_index = i;
                    *report = rep;
                    return GM2_ERR_DUPLICATE_TENSOR;
                }
            }
        }

        rep.warnings |= sh.warnings;
        if (sh.orig_dims == 4u) {
            rep.ndims4_raw_count++;
            if (sh.eff_dims < 4u) {
                rep.ndims4_collapsed_count++;
            } else {
                rep.ndims4_true4d_count++;
            }
        }
        if (sh.has_interior_singleton) {
            rep.interior_singleton_preserved_count++;
        }
    }

    /* Pass 2: pair FFN gate / up tensors (dense, MoE exps, shared exp). */
    for (i = 0u; i < count; ++i) {
        gm2_ffn_key_t ki;
        gm2_canon_shape_t shi;
        if (!gm2_parse_ffn_gu_name(tensors[i].name, tensors[i].name_len, &ki)) {
            continue;
        }
        if (!ki.is_gate) continue;

        (void)gm2_canonicalize_shape(tensors[i].n_dims, tensors[i].ne,
                                     tensors[i].ggml_type, &shi);

        for (j = 0u; j < count; ++j) {
            gm2_ffn_key_t kj;
            gm2_canon_shape_t shj;
            gm2_gu_pair_result_t pr;

            if (j == i) continue;
            if (!gm2_parse_ffn_gu_name(tensors[j].name, tensors[j].name_len, &kj)) {
                continue;
            }
            if (kj.is_gate ||
                kj.layer_index != ki.layer_index ||
                kj.is_moe_exps != ki.is_moe_exps ||
                kj.is_shared_exp != ki.is_shared_exp) {
                continue;
            }

            (void)gm2_canonicalize_shape(tensors[j].n_dims, tensors[j].ne,
                                         tensors[j].ggml_type, &shj);

            pr.layer_index = ki.layer_index;
            pr.is_moe_exps = ki.is_moe_exps;
            pr.is_shared_exp = ki.is_shared_exp;
            pr.gate_type = tensors[i].ggml_type;
            pr.up_type = tensors[j].ggml_type;

            if (!gm2_same_canon_shape(&shi, &shj)) {
                pr.fused_allowed = 0;
                pr.status = GM2_GU_SHAPE_MISMATCH;
                if (rep.gu_pairs_checked < gu_cap) {
                    gu_out[rep.gu_pairs_checked] = pr;
                }
                rep.gu_pairs_checked++;
                rep.first_error_index = j;
                *report = rep;
                return GM2_ERR_GU_SHAPE_MISMATCH;
            }

            if (tensors[i].ggml_type != tensors[j].ggml_type) {
                pr.fused_allowed = 0;
                pr.status = GM2_GU_DTYPE_MISMATCH_SEPARATE;
                rep.gu_dtype_mismatches++;
                rep.warnings |= GM2_WARN_GU_DTYPE_MISMATCH_SEPARATE;
            } else {
                pr.fused_allowed = 1;
                pr.status = GM2_GU_MATCH_FUSABLE;
                rep.gu_pairs_fusable++;
            }

            if (rep.gu_pairs_checked < gu_cap) {
                gu_out[rep.gu_pairs_checked] = pr;
            } else if (gu_out != NULL) {
                rep.gu_pairs_truncated++;
            }
            rep.gu_pairs_checked++;
            break;
        }
    }

    *report = rep;
    return GM2_OK;
}

/* =========================================================================
 * Module 2: IEEE-754 Conversions & Zero-Overwrite Block Dequantizers
 * ========================================================================= */

gm2_status_t gm2_fp16_classify(uint16_t h) {
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        return (mant == 0u) ? GM2_ERR_SCALE_ZERO : GM2_ERR_SCALE_SUBNORMAL;
    }
    if (exp == 31u) {
        return (mant == 0u) ? GM2_ERR_SCALE_INF : GM2_ERR_SCALE_NAN;
    }
    return GM2_OK;
}

gm2_status_t gm2_fp16_to_f64_checked(uint16_t h, double *out) {
    gm2_status_t st;
    uint64_t sign;
    uint64_t exp;
    uint64_t mant;
    uint64_t f64_bits;

    if (out == NULL) return GM2_ERR_NULL_ARG;
    st = gm2_fp16_classify(h);
    if (st != GM2_OK) return st;

    sign = (uint64_t)((h >> 15) & 1u);
    exp  = (uint64_t)((h >> 10) & 0x1Fu);
    mant = (uint64_t)(h & 0x03FFu);

    f64_bits = (sign << 63) |
               ((exp + (UINT64_C(1023) - UINT64_C(15))) << 52) |
               (mant << 42);
    *out = gm2_u64_to_f64(f64_bits);
    return GM2_OK;
}

gm2_status_t gm2_fp16_to_f32_checked(uint16_t h, float *out) {
    gm2_status_t st;
    uint32_t sign;
    uint32_t exp;
    uint32_t mant;
    uint32_t f32_bits;

    if (out == NULL) return GM2_ERR_NULL_ARG;
    st = gm2_fp16_classify(h);
    if (st != GM2_OK) return st;

    sign = (uint32_t)((h >> 15) & 1u);
    exp  = (uint32_t)((h >> 10) & 0x1Fu);
    mant = (uint32_t)(h & 0x03FFu);

    f32_bits = (sign << 31) |
               ((exp + (127u - 15u)) << 23) |
               (mant << 13);
    *out = gm2_u32_to_f32(f32_bits);
    return GM2_OK;
}

float gm2_bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    return gm2_u32_to_f32(bits);
}

gm2_status_t gm2_bf16_to_f32_array(
    const uint16_t *src,
    size_t          count,
    float          *dst,
    size_t          dst_cap
) {
    size_t i;
    if (count > 0u && (src == NULL || dst == NULL)) return GM2_ERR_NULL_ARG;
    if (dst_cap < count) return GM2_ERR_BUFFER_TOO_SMALL;
    for (i = 0u; i < count; ++i) {
        dst[i] = gm2_bf16_to_f32(src[i]);
    }
    return GM2_OK;
}

/* Converts one finite normal/zero BF16 value to FP16 using RNE. Rejects
 * NaN, Inf, overflow > 65504.0 (including rounding overflow), and subnormals. */
static gm2_status_t gm2_bf16_one_to_f16_rne(uint16_t b, uint16_t *out) {
    uint32_t fbits = ((uint32_t)b) << 16;
    uint32_t sign = (fbits >> 31) & 1u;
    uint32_t exp  = (fbits >> 23) & 0xFFu;
    uint32_t mant = fbits & 0x007FFFFFu;
    uint32_t h_exp;
    uint32_t h_mant;
    uint32_t rem;

    if (exp == 0xFFu) return GM2_ERR_BF16_RANGE_OR_NONFINITE; /* NaN / Inf */
    if (exp == 0u) {
        if (mant != 0u) return GM2_ERR_BF16_RANGE_OR_NONFINITE; /* f32 subn */
        *out = (uint16_t)(sign << 15); /* preserve signed zero */
        return GM2_OK;
    }

    /* Normal FP16 unbiased exponent range is [-14, +15] -> biased f32 [113, 142]. */
    if (exp < 113u || exp > 142u) {
        return GM2_ERR_BF16_RANGE_OR_NONFINITE;
    }

    h_exp = exp - 112u;
    h_mant = mant >> 13;
    rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        h_mant++;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            h_exp++;
        }
    }
    if (h_exp >= 31u) {
        return GM2_ERR_BF16_RANGE_OR_NONFINITE;
    }

    *out = (uint16_t)((sign << 15) | (h_exp << 10) | h_mant);
    return GM2_OK;
}

gm2_status_t gm2_bf16_to_f16_array_checked(
    const uint16_t *src,
    size_t          count,
    uint16_t       *dst,
    size_t          dst_cap
) {
    size_t i;
    uint16_t tmp;

    if (count > 0u && (src == NULL || dst == NULL)) return GM2_ERR_NULL_ARG;
    if (dst_cap < count) return GM2_ERR_BUFFER_TOO_SMALL;

    /* Validate all elements BEFORE writing a single word to dst. */
    for (i = 0u; i < count; ++i) {
        gm2_status_t st = gm2_bf16_one_to_f16_rne(src[i], &tmp);
        if (st != GM2_OK) return st;
    }
    for (i = 0u; i < count; ++i) {
        (void)gm2_bf16_one_to_f16_rne(src[i], &dst[i]);
    }
    return GM2_OK;
}

gm2_status_t gm2_q8_0_is_zero_scale_payload(
    const uint8_t *block,
    size_t         block_len,
    int           *out_is_suspicious
) {
    uint16_t d_bits;
    size_t i;

    if (block == NULL || out_is_suspicious == NULL) return GM2_ERR_NULL_ARG;
    if (block_len < GM2_BYTES_I8_SYM) return GM2_ERR_BUFFER_TOO_SMALL;

    d_bits = gm2_read_u16_le(block);
    if ((d_bits & 0x7FFFu) == 0u) {
        for (i = 0u; i < GM2_QK_I8_SYM; ++i) {
            if (block[2u + i] != 0u) {
                *out_is_suspicious = 1;
                return GM2_OK;
            }
        }
    }
    *out_is_suspicious = 0;
    return GM2_OK;
}

gm2_status_t gm2_dequant_i8_raw(
    const uint8_t *src,
    size_t         src_len,
    size_t         n_elems,
    float         *dst,
    size_t         dst_elems
) {
    size_t i;
    if (n_elems > 0u && (src == NULL || dst == NULL)) return GM2_ERR_NULL_ARG;
    if (src_len < n_elems || dst_elems < n_elems) return GM2_ERR_BUFFER_TOO_SMALL;

    for (i = 0u; i < n_elems; ++i) {
        dst[i] = (float)gm2_decode_i8(src[i]);
    }
    return GM2_OK;
}

gm2_status_t gm2_dequant_i8_sym_block(
    const uint8_t *src,
    size_t         src_len,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
) {
    uint16_t d_bits;
    double d;
    gm2_status_t st;
    size_t i;

    if (src == NULL || dst == NULL) return GM2_ERR_NULL_ARG;
    if (src_len < GM2_BYTES_I8_SYM || dst_elems < GM2_QK_I8_SYM) {
        return GM2_ERR_BUFFER_TOO_SMALL;
    }

    d_bits = gm2_read_u16_le(src);
    st = gm2_fp16_to_f64_checked(d_bits, &d);
    if (st != GM2_OK) return st;

    for (i = 0u; i < GM2_QK_I8_SYM; ++i) {
        int q = gm2_decode_i8(src[2u + i]);
        dst[i] = (float)((double)q * d);
    }
    if (out_warnings != NULL) *out_warnings |= GM2_WARN_ASSUMED_LAYOUT_USED;
    return GM2_OK;
}

gm2_status_t gm2_dequant_i8_sym_rows(
    const uint8_t *src,
    size_t         src_len,
    size_t         n_blocks,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
) {
    size_t b;
    if (n_blocks > 0u && (src == NULL || dst == NULL)) return GM2_ERR_NULL_ARG;
    if (n_blocks > SIZE_MAX / GM2_BYTES_I8_SYM ||
        n_blocks > SIZE_MAX / GM2_QK_I8_SYM) {
        return GM2_ERR_OVERFLOW;
    }
    if (src_len < n_blocks * GM2_BYTES_I8_SYM ||
        dst_elems < n_blocks * GM2_QK_I8_SYM) {
        return GM2_ERR_BUFFER_TOO_SMALL;
    }

    /* Validate every block scale BEFORE writing any output element. */
    for (b = 0u; b < n_blocks; ++b) {
        uint16_t d_bits = gm2_read_u16_le(src + b * GM2_BYTES_I8_SYM);
        gm2_status_t st = gm2_fp16_classify(d_bits);
        if (st != GM2_OK) return st;
    }
    for (b = 0u; b < n_blocks; ++b) {
        gm2_status_t st = gm2_dequant_i8_sym_block(
            src + b * GM2_BYTES_I8_SYM,
            GM2_BYTES_I8_SYM,
            dst + b * GM2_QK_I8_SYM,
            GM2_QK_I8_SYM,
            out_warnings
        );
        if (st != GM2_OK) return st;
    }
    return GM2_OK;
}

/* [MODEL_ASSUMPTION] Q2_0 (type 42, QK=64, 18 B = 2.25 bpw):
 * sequential LSB-first 2-bit codes in qs[16], offset (code - 2). */
gm2_status_t gm2_dequant_q2_0_block(
    const uint8_t *src,
    size_t         src_len,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
) {
    uint16_t d_bits;
    double d;
    gm2_status_t st;
    size_t i;

    if (src == NULL || dst == NULL) return GM2_ERR_NULL_ARG;
    if (src_len < GM2_BYTES_Q2_0 || dst_elems < GM2_QK_Q2_0) {
        return GM2_ERR_BUFFER_TOO_SMALL;
    }

    d_bits = gm2_read_u16_le(src);
    st = gm2_fp16_to_f64_checked(d_bits, &d);
    if (st != GM2_OK) return st;

    for (i = 0u; i < GM2_QK_Q2_0; ++i) {
        uint8_t byte = src[2u + (i >> 2)];
        unsigned code = (unsigned)((byte >> ((i & 3u) * 2u)) & 0x3u);
        int q = (int)code - 2; /* {-2, -1, 0, +1} */
        dst[i] = (float)((double)q * d);
    }
    if (out_warnings != NULL) *out_warnings |= GM2_WARN_ASSUMED_LAYOUT_USED;
    return GM2_OK;
}

gm2_status_t gm2_dequant_q2_0_rows(
    const uint8_t *src,
    size_t         src_len,
    size_t         n_blocks,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
) {
    size_t b;
    if (n_blocks > 0u && (src == NULL || dst == NULL)) return GM2_ERR_NULL_ARG;
    if (n_blocks > SIZE_MAX / GM2_BYTES_Q2_0 ||
        n_blocks > SIZE_MAX / GM2_QK_Q2_0) {
        return GM2_ERR_OVERFLOW;
    }
    if (src_len < n_blocks * GM2_BYTES_Q2_0 ||
        dst_elems < n_blocks * GM2_QK_Q2_0) {
        return GM2_ERR_BUFFER_TOO_SMALL;
    }

    for (b = 0u; b < n_blocks; ++b) {
        uint16_t d_bits = gm2_read_u16_le(src + b * GM2_BYTES_Q2_0);
        gm2_status_t st = gm2_fp16_classify(d_bits);
        if (st != GM2_OK) return st;
    }
    for (b = 0u; b < n_blocks; ++b) {
        gm2_status_t st = gm2_dequant_q2_0_block(
            src + b * GM2_BYTES_Q2_0,
            GM2_BYTES_Q2_0,
            dst + b * GM2_QK_Q2_0,
            GM2_QK_Q2_0,
            out_warnings
        );
        if (st != GM2_OK) return st;
    }
    return GM2_OK;
}

static gm2_status_t gm2_dequant_ternary_base3_impl(
    const uint8_t *qs,
    const uint8_t *qh,
    uint16_t       d_bits,
    float         *dst,
    uint32_t      *out_warnings
) {
    double d;
    gm2_status_t st;
    size_t i;
    size_t k;
    size_t out_idx = 0u;

    /* Validate scale and EVERY base-3 byte BEFORE writing dst. */
    st = gm2_fp16_to_f64_checked(d_bits, &d);
    if (st != GM2_OK) return st;

    for (i = 0u; i < GM2_TQ_QS_BYTES; ++i) {
        if (qs[i] >= GM2_TQ_QS_LIMIT) return GM2_ERR_INVALID_CODEPOINT;
    }
    for (i = 0u; i < GM2_TQ_QH_BYTES; ++i) {
        if (qh[i] >= GM2_TQ_QH_LIMIT) return GM2_ERR_INVALID_CODEPOINT;
    }

    for (i = 0u; i < GM2_TQ_QS_BYTES; ++i) {
        unsigned v = (unsigned)qs[i];
        for (k = 0u; k < GM2_TQ_QS_TRITS_PER_BYTE; ++k) {
            int trit = (int)(v % 3u) - 1;
            v /= 3u;
            dst[out_idx++] = (float)((double)trit * d);
        }
    }
    for (i = 0u; i < GM2_TQ_QH_BYTES; ++i) {
        unsigned v = (unsigned)qh[i];
        for (k = 0u; k < GM2_TQ_QH_TRITS_PER_BYTE; ++k) {
            int trit = (int)(v % 3u) - 1;
            v /= 3u;
            dst[out_idx++] = (float)((double)trit * d);
        }
    }

    if (out_warnings != NULL) *out_warnings |= GM2_WARN_ASSUMED_LAYOUT_USED;
    return GM2_OK;
}

/* [MODEL_ASSUMPTION] TQ1_0 (34): scale-last qs[48] + qh[4] + FP16 LE d. */
gm2_status_t gm2_dequant_tq1_0_block(
    const uint8_t *src,
    size_t         src_len,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
) {
    if (src == NULL || dst == NULL) return GM2_ERR_NULL_ARG;
    if (src_len < GM2_BYTES_TQ1_0 || dst_elems < GM2_QK_TQ1_0) {
        return GM2_ERR_BUFFER_TOO_SMALL;
    }
    return gm2_dequant_ternary_base3_impl(
        src,
        src + GM2_TQ_QS_BYTES,
        gm2_read_u16_le(src + GM2_TQ_QS_BYTES + GM2_TQ_QH_BYTES),
        dst,
        out_warnings
    );
}

/* [MODEL_ASSUMPTION] PTQ1_0 (143): scale-first FP16 LE d + qs[48] + qh[4]. */
gm2_status_t gm2_dequant_ptq1_0_block(
    const uint8_t *src,
    size_t         src_len,
    float         *dst,
    size_t         dst_elems,
    int            allow_assumed_layout,
    uint32_t      *out_warnings
) {
    if (src == NULL || dst == NULL) return GM2_ERR_NULL_ARG;
    if (!allow_assumed_layout) return GM2_ERR_ASSUMED_LAYOUT_BLOCKED;
    if (src_len < GM2_BYTES_PTQ1_0 || dst_elems < GM2_QK_PTQ1_0) {
        return GM2_ERR_BUFFER_TOO_SMALL;
    }
    return gm2_dequant_ternary_base3_impl(
        src + 2u,
        src + 2u + GM2_TQ_QS_BYTES,
        gm2_read_u16_le(src),
        dst,
        out_warnings
    );
}

/* =========================================================================
 * Module 3: ple_conv1d BF16 MUL_MAT Cliff Detector (#33940 / #34322)
 * ========================================================================= */

gm2_status_t gm2_detect_bf16_mulmat_cliff(
    const gm2_tensor_desc_t *desc,
    gm2_bf16_cliff_report_t *out
) {
    gm2_canon_shape_t sh;
    gm2_status_t st;

    if (desc == NULL || out == NULL) return GM2_ERR_NULL_ARG;
    memset(out, 0, sizeof(*out));
    out->reason = "none";

    st = gm2_validate_tensor_desc(desc, &sh);
    if (st != GM2_OK) return st;

    if (desc->ggml_type != GM2_GGML_BF16) {
        return GM2_OK;
    }

    if (gm2_slice_ends_with_lit(desc->name, desc->name_len, "ple_conv1d.weight")) {
        out->kind = GM2_CLIFF_PLE_CONV1D;
        out->promote = GM2_PROMOTE_F32;
        out->is_cliff = 1;
        out->warnings = GM2_WARN_BF16_PROMOTE_F32;
        out->reason = "BF16 ple_conv1d.weight hits #33940 (10-13x B70) / #34322 "
                      "(1,319x op B50) SYCL cliff; promote value-converting to F32";
        return GM2_OK;
    }

    if (gm2_slice_ends_with_lit(desc->name, desc->name_len, ".conv1d.weight")) {
        out->kind = GM2_CLIFF_CONV1D;
        out->promote = GM2_PROMOTE_F32;
        out->is_cliff = 1;
        out->warnings = GM2_WARN_BF16_PROMOTE_F32;
        out->reason = "BF16 conv1d.weight hits non-F16 SYCL fast-path fallback; "
                      "promote value-converting to F32";
        return GM2_OK;
    }

    if (gm2_slice_ends_with_lit(desc->name, desc->name_len, "ssm_beta_alpha.weight")) {
        out->kind = GM2_CLIFF_SSM_BETA_ALPHA;
        out->promote = GM2_PROMOTE_F32;
        out->is_cliff = 1;
        out->warnings = GM2_WARN_BF16_PROMOTE_F32;
        out->reason = "BF16 ssm_beta_alpha.weight hits #34322 tail cliff; "
                      "promote value-converting to F32";
        return GM2_OK;
    }

    if (gm2_slice_ends_with_lit(desc->name, desc->name_len, "ssm_a") ||
        gm2_slice_ends_with_lit(desc->name, desc->name_len, "ssm_dt.bias") ||
        gm2_slice_ends_with_lit(desc->name, desc->name_len, "_norm.weight") ||
        gm2_slice_ends_with_lit(desc->name, desc->name_len, ".norm.weight")) {
        out->kind = GM2_CLIFF_RECURRENCE_OR_NORM;
        out->promote = GM2_PROMOTE_F32;
        out->is_cliff = 1;
        out->warnings = GM2_WARN_BF16_PROMOTE_F32;
        out->reason = "BF16 recurrence/norm tensor; promote value-converting to F32";
        return GM2_OK;
    }

    if (((uint64_t)sh.ne_padded[0] <= GM2_BF16_ODD_NE0_SMALL &&
         sh.n_elems <= GM2_BF16_ODD_MAX_ELEMS) ||
        ((uint64_t)sh.ne_padded[2] > 1u &&
         (uint64_t)sh.ne_padded[0] <= GM2_BF16_ODD_NE0_BATCH)) {
        out->kind = GM2_CLIFF_ODD_BATCHED_BF16;
        out->promote = GM2_PROMOTE_F16_IF_IN_RANGE;
        out->is_cliff = 1;
        out->warnings = GM2_WARN_BF16_PROMOTE_F32;
        out->reason = "Odd/small batched BF16 MUL_MAT tensor hits F16-only SYCL "
                      "gate; convert to F16 only if finite in-range, else F32";
        return GM2_OK;
    }

    return GM2_OK;
}

gm2_status_t gm2_detect_bf16_cliff_with_data(
    const gm2_tensor_desc_t *desc,
    const uint16_t          *bf16_vals,
    size_t                   val_count,
    gm2_bf16_cliff_report_t *out
) {
    gm2_status_t st;
    gm2_canon_shape_t sh;
    size_t i;
    int can_f16 = 1;

    st = gm2_detect_bf16_mulmat_cliff(desc, out);
    if (st != GM2_OK) return st;
    if (!out->is_cliff) return GM2_OK;

    if (bf16_vals == NULL) return GM2_ERR_NULL_ARG;
    (void)gm2_canonicalize_shape(desc->n_dims, desc->ne, desc->ggml_type, &sh);
    if (sh.n_elems > (uint64_t)SIZE_MAX) return GM2_ERR_OVERFLOW;
    if ((uint64_t)val_count < sh.n_elems) return GM2_ERR_BUFFER_TOO_SMALL;

    if (out->promote == GM2_PROMOTE_F16_IF_IN_RANGE) {
        for (i = 0u; i < (size_t)sh.n_elems; ++i) {
            uint16_t dummy = 0u;
            float fv = gm2_bf16_to_f32(bf16_vals[i]);
            uint32_t fbits = gm2_f32_to_u32(fv);
            if (((fbits >> 23) & 0xFFu) == 0xFFu ||
                gm2_bf16_one_to_f16_rne(bf16_vals[i], &dummy) != GM2_OK) {
                can_f16 = 0;
                break;
            }
        }
        if (can_f16) {
            out->promote = GM2_PROMOTE_F16;
            out->warnings = GM2_WARN_BF16_PROMOTE_F16;
            out->reason = "Odd/small batched BF16 values verified finite normal "
                          "in FP16 range; promote value-converting to F16";
        } else {
            out->promote = GM2_PROMOTE_F32;
            out->warnings = GM2_WARN_BF16_PROMOTE_F32;
            out->reason = "Odd/small batched BF16 has overflow, subnormal, or "
                          "non-finite value; fall back value-converting to F32";
        }
    }
    return GM2_OK;
}

/* =========================================================================
 * Module 4: Architecture Alias Normalizer & Structural Fingerprint Table
 * ========================================================================= */

static const gm2_alias_pair_t GM2_ALIAS_TABLE[] = {
    { GM2_ALIAS_MINICPMO5,        "clip.projector_type",  "minicpmo5",        "minicpmo5_5" },
    { GM2_ALIAS_GLM5NEXT,         "general.architecture", "glm5next",         "glm5-next" },
    { GM2_ALIAS_GEMMA4_ASSISTANT, "general.architecture", "gemma4_assistant", "gemma4-assistant" }
};

gm2_status_t gm2_alias_lookup(
    const char       *name,
    size_t            name_len,
    gm2_alias_pair_t *out
) {
    size_t i;
    size_t n = sizeof(GM2_ALIAS_TABLE) / sizeof(GM2_ALIAS_TABLE[0]);

    if (out == NULL) return GM2_ERR_NULL_ARG;
    if (gm2_validate_ident_str(name, name_len, GM2_MAX_KEY_LEN) != GM2_OK) {
        return GM2_ERR_INVALID_STRING;
    }

    for (i = 0u; i < n; ++i) {
        if (gm2_slice_eq_lit(name, name_len, GM2_ALIAS_TABLE[i].legacy_name) ||
            gm2_slice_eq_lit(name, name_len, GM2_ALIAS_TABLE[i].canonical_name)) {
            *out = GM2_ALIAS_TABLE[i];
            return GM2_OK;
        }
    }
    return GM2_ERR_UNKNOWN_ARCH_OR_PROJ;
}

gm2_status_t gm2_normalize_minicpmo5_alias(
    const gm2_minicpmo5_ctx_t *ctx,
    gm2_alias_result_t        *out
) {
    int is_legacy;
    int is_canon;

    if (ctx == NULL || out == NULL) return GM2_ERR_NULL_ARG;
    memset(out, 0, sizeof(*out));
    out->reason = "none";

    if (gm2_validate_ident_str(ctx->proj_type, ctx->proj_type_len,
                               GM2_MAX_KEY_LEN) != GM2_OK) {
        return GM2_ERR_INVALID_STRING;
    }

    is_legacy = gm2_slice_eq_lit(ctx->proj_type, ctx->proj_type_len, "minicpmo5");
    is_canon  = gm2_slice_eq_lit(ctx->proj_type, ctx->proj_type_len, "minicpmo5_5");
    if (!is_legacy && !is_canon) {
        return GM2_ERR_UNKNOWN_ARCH_OR_PROJ;
    }

    if (ctx->clip_arch != NULL || ctx->clip_arch_len > 0u) {
        if (gm2_validate_ident_str(ctx->clip_arch, ctx->clip_arch_len,
                                   GM2_MAX_KEY_LEN) != GM2_OK) {
            return GM2_ERR_INVALID_STRING;
        }
        if (!gm2_slice_eq_lit(ctx->clip_arch, ctx->clip_arch_len, "clip")) {
            return GM2_ERR_ALIAS_FINGERPRINT_FAILED;
        }
    }

    /* Structural fingerprint required for legacy alias (and checked on canon). */
    if (!ctx->has_v_blk_26 ||
        ctx->vision_layer_count != GM2_MINICPMO5_VISION_LAYERS ||
        (ctx->scale_factor != 4u && ctx->scale_factor != 16u)) {
        return GM2_ERR_ALIAS_FINGERPRINT_FAILED;
    }

    out->id = GM2_ALIAS_MINICPMO5;
    out->canonical = "minicpmo5_5";
    if (is_legacy) {
        out->warnings |= GM2_WARN_ALIAS_NORMALIZED;
        out->reason = "normalized legacy clip.projector_type minicpmo5 -> minicpmo5_5";
    } else {
        out->reason = "canonical clip.projector_type minicpmo5_5 verified";
    }

    if (ctx->has_text_pair) {
        if (gm2_validate_ident_str(ctx->text_arch, ctx->text_arch_len,
                                   GM2_MAX_KEY_LEN) != GM2_OK) {
            return GM2_ERR_INVALID_STRING;
        }
        if (gm2_slice_eq_lit(ctx->text_arch, ctx->text_arch_len, "qwen35moe")) {
            if (ctx->rope_dim_sections_len != 4u) {
                return GM2_ERR_ROPE_SECTIONS_INVALID;
            }
            if (!ctx->has_rope_section_order) {
                out->warnings |= GM2_WARN_ROPE_ORDER_MISSING_ZYXT;
                out->rope_defaulted_zyxt = 1;
                out->effective_rope_order = "zyxt";
                out->reason = "minicpmo5_5 paired with qwen35moe missing "
                              "rope.section_order; defaulting to zyxt (warn)";
            } else {
                if (gm2_validate_ident_str(ctx->rope_section_order,
                                           ctx->rope_section_order_len,
                                           GM2_MAX_KEY_LEN) != GM2_OK) {
                    return GM2_ERR_INVALID_STRING;
                }
                if (!gm2_slice_eq_lit(ctx->rope_section_order,
                                      ctx->rope_section_order_len, "zyxt")) {
                    return GM2_ERR_ROPE_ORDER_CONFLICT;
                }
                out->effective_rope_order = "zyxt";
            }
        }
    }

    return GM2_OK;
}

gm2_status_t gm2_normalize_glm5next_alias(
    const gm2_glm5next_ctx_t *ctx,
    gm2_alias_result_t       *out
) {
    int is_legacy;
    int is_canon;

    if (ctx == NULL || out == NULL) return GM2_ERR_NULL_ARG;
    memset(out, 0, sizeof(*out));
    out->reason = "none";

    if (gm2_validate_ident_str(ctx->arch, ctx->arch_len,
                               GM2_MAX_KEY_LEN) != GM2_OK) {
        return GM2_ERR_INVALID_STRING;
    }

    is_legacy = gm2_slice_eq_lit(ctx->arch, ctx->arch_len, "glm5next");
    is_canon  = gm2_slice_eq_lit(ctx->arch, ctx->arch_len, "glm5-next");
    if (!is_legacy && !is_canon) {
        return GM2_ERR_UNKNOWN_ARCH_OR_PROJ;
    }

    if (ctx->has_mixed_prefixes) {
        return GM2_ERR_PREFIX_COLLISION;
    }

    if (!ctx->has_block_count ||
        ctx->block_count == 0u ||
        ctx->block_count > GM2_GLM5_MAX_BLOCKS ||
        ctx->expert_count == 0u ||
        ctx->expert_used_count == 0u ||
        ctx->expert_used_count > ctx->expert_count ||
        !ctx->has_kda_or_mla_meta ||
        !ctx->has_blk_0) {
        return GM2_ERR_ALIAS_FINGERPRINT_FAILED;
    }

    out->id = GM2_ALIAS_GLM5NEXT;
    out->canonical = "glm5-next";
    if (is_legacy) {
        out->warnings |= (GM2_WARN_ALIAS_NORMALIZED | GM2_WARN_PREFIX_REMAP_GLM5);
        out->remap_glm5_prefix = 1;
        out->reason = "normalized legacy general.architecture glm5next -> glm5-next "
                      "and remapped glm5next.* -> glm5-next.*";
    } else {
        out->reason = "canonical general.architecture glm5-next verified";
    }
    return GM2_OK;
}

gm2_status_t gm2_normalize_gemma4_assistant_alias(
    const gm2_gemma4_asst_ctx_t *ctx,
    gm2_alias_result_t          *out
) {
    int is_legacy;
    int is_canon;
    uint64_t eff_target_embd;

    if (ctx == NULL || out == NULL) return GM2_ERR_NULL_ARG;
    memset(out, 0, sizeof(*out));
    out->reason = "none";

    if (gm2_validate_ident_str(ctx->arch, ctx->arch_len,
                               GM2_MAX_KEY_LEN) != GM2_OK) {
        return GM2_ERR_INVALID_STRING;
    }

    is_legacy = gm2_slice_eq_lit(ctx->arch, ctx->arch_len, "gemma4_assistant");
    is_canon  = gm2_slice_eq_lit(ctx->arch, ctx->arch_len, "gemma4-assistant");
    if (!is_legacy && !is_canon) {
        return GM2_ERR_UNKNOWN_ARCH_OR_PROJ;
    }

    if (ctx->has_nextn_ns && ctx->has_mtp_ns) {
        return GM2_ERR_NAMESPACE_CONFLICT;
    }
    if ((!ctx->has_nextn_ns && !ctx->has_mtp_ns) ||
        ctx->block_count == 0u ||
        ctx->block_count > GM2_GEMMA4_ASST_MAX_BLOCKS ||
        ctx->is_adapter_or_lora ||
        ctx->embedding_length == 0u ||
        ctx->vocab_size == 0u) {
        return GM2_ERR_ALIAS_FINGERPRINT_FAILED;
    }

    /* gemma4_mtp.hpp: embedding_length_out is the target hidden width (n_embd_tgt),
     * NOT vocab_size (which comes from token_embd.weight.ne[1]). */
    eff_target_embd = (ctx->embedding_length_out != 0u)
                          ? ctx->embedding_length_out
                          : ctx->embedding_length;
    if (ctx->has_target_dims) {
        if (ctx->target_embedding_length != eff_target_embd ||
            ctx->target_vocab_size != ctx->vocab_size) {
            return GM2_ERR_TARGET_DIM_MISMATCH;
        }
    }

    out->id = GM2_ALIAS_GEMMA4_ASSISTANT;
    out->canonical = "gemma4-assistant";
    if (is_legacy) {
        out->warnings |= GM2_WARN_ALIAS_NORMALIZED;
        out->reason = "normalized legacy gemma4_assistant -> gemma4-assistant";
    } else {
        out->reason = "canonical gemma4-assistant verified";
    }
    if (ctx->has_mtp_ns) {
        out->warnings |= GM2_WARN_MTP_NAMESPACE_REMAP;
        out->remap_mtp_to_nextn = 1;
        out->reason = "gemma4-assistant using mtp.* namespace; remap mtp.* -> nextn.*";
    }
    return GM2_OK;
}
