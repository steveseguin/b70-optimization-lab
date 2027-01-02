/* SPDX-License-Identifier: MIT-0 */
/*
 * gguf_m2_compat.h — Pure ISO C99 zero-heap reference oracle and synthetic
 * GGUF compatibility verifier for M2 (BACKLOG_2027.md:70).
 *
 * Distinct namespace: gm2_ / GM2_
 * Zero dynamic allocation (no malloc/calloc/realloc/free).
 * Zero libm dependency (pure IEEE-754 integer bit manipulation).
 *
 * Verified facts cited from local workspace docs (Jan 2, 2027):
 *   - BACKLOG_2027.md:70 (M2 scope: bartowski MiniCPM-o 5.5 673 n_dims=4
 *     tensors + 6 GU mismatches; I8=24, Q2_0=42, PTQ1_0=143; #33940 BF16
 *     ple_conv1d cliff; aliases minicpmo5<->minicpmo5_5 + zyxt,
 *     glm5next<->glm5-next, gemma4_assistant<->gemma4-assistant).
 *   - scratch/b580_tp2_presets/tp2_fit_calc.py:783 ("6 MoE blk.{1,2,3,4,5,7}
 *     Q4_K/Q5_K mismatches").
 *   - research/spec_quick_model_wins.md &
 *     research/spec_gguf_security_and_quant_safety.md:
 *       * GGML_TYPE_I8    = 24 (blck_size=1,   type_size=1,  unquantized int8)
 *       * GGML_TYPE_Q8_0  = 8  (blck_size=32,  type_size=34, f16 d + int8[32])
 *       * GGML_TYPE_Q5_1  = 7  (blck_size=32,  type_size=24 -> IKC_DTYPE_Q5_1=22)
 *       * GGML_TYPE_BF16  = 30 (blck_size=1,   type_size=2,  1-8-7 brain float)
 *       * GGML_TYPE_TQ1_0 = 34 (blck_size=256, type_size=54, ternary)
 *       * GGML_TYPE_TQ2_0 = 35 (blck_size=256, type_size=66, ternary)
 *       * GGML_TYPE_MXFP4 = 39 (blck_size=32,  type_size=17)
 *       * GGML_TYPE_NVFP4 = 40 (blck_size=64,  type_size=36; modchip fork trap!)
 *       * GGML_TYPE_Q2_0  = 42 (blck_size=64,  type_size=18, 2.25 bpw, f16 d + qs[16])
 *       * PTQ1_0          = 143 (PrismML ternary ID; distinct from TQ1_0=34)
 *       * llama.cpp#33940 (B70 13x cliff on BF16 ple_conv1d) &
 *         llama.cpp#34322 (B50 1,319x op cliff on BF16 ple_conv1d / ssm_beta_alpha)
 *       * PolyStrata#841 (trailing n_dims=4 singleton collapse, keep interior 1s)
 *       * llama.cpp#35686 (minicpmo5 -> minicpmo5_5, rope.section_order=zyxt)
 *       * llama.cpp#27773 (glm5next -> glm5-next)
 *       * Unsloth c926ad098+ (gemma4_assistant -> gemma4-assistant, mtp.*->nextn.*)
 *       * IKC_DTYPE_I8 = 4 (research/spec_ikc_v2_and_api_conformance.md:116)
 *
 * [MODEL_ASSUMPTION] — Exact upstream wire bytes NOT mounted in local docs:
 *   1. I8 scaled symmetric block (gm2_dequant_i8_sym_block):
 *      [MODEL_ASSUMPTION] Uses GGML_TYPE_Q8_0 (8) verified 34 B layout
 *      (uint16 LE FP16 scale d at [0..1], 32 signed int8 bytes at [2..33]).
 *      Note that GGUF GGML_TYPE_I8 (24) itself has NO scale (1 B/elem raw);
 *      use gm2_dequant_i8_raw() for type 24 and never route type 24 into Q8_0.
 *   2. Q2_0 (GGML_TYPE_Q2_0 = 42, QK=64, 18 B = 2.25 bpw):
 *      ID, QK=64, 18 B, FP16 scale-first (d at [0..1], qs[16] at [2..17]) are
 *      verified in local docs. Exact bit-lane unpack order and zero-point offset
 *      are NOT mounted from ggml-quants.c:
 *      [MODEL_ASSUMPTION] Sequential LSB-first packing:
 *        code = (qs[j / 4] >> (2 * (j % 4))) & 0x3,  j in [0..63]
 *        val  = (double)((int)code - 2) * d   (levels {-2, -1, 0, +1} * d).
 *      steve-b70s MUST verify lane order & offset against mounted ggml-quants.c.
 *   3. TQ1_0 (GGML_TYPE_TQ1_0 = 34, QK=256, 54 B = 1.6875 bpw):
 *      ID, QK=256, 54 B are verified in local docs. Exact field order and
 *      base-3 digit layout are NOT mounted from ggml-quants.c:
 *      [MODEL_ASSUMPTION] Scale-last base-3 packing:
 *        qs[48] at [0..47] (5 trits/byte, base-3 in 0..242 -> 240 elems)
 *        qh[4]  at [48..51] (4 trits/byte, base-3 in 0..80  -> 16 elems)
 *        d      at [52..53] (uint16 LE IEEE FP16 scale)
 *        trit_k = (int)(byte_val % 3) - 1 in {-1, 0, +1}; val = trit_k * d.
 *      Invalid bytes (qs >= 243 or qh >= 81) are rejected fail-closed.
 *   4. PTQ1_0 (PrismML ID 143, ternary pack):
 *      ID 143 (distinct from TQ1_0=34) is verified in local docs, but PrismML's
 *      exact block size, byte count (52 B = 1.625 bpw vs 54 B = 1.6875 bpw vs
 *      128-elem group), field order, and scale encoding are NOT mounted locally:
 *      [MODEL_ASSUMPTION] Scale-first 54 B / 256-elem base-3 packing:
 *        d      at [0..1]   (uint16 LE IEEE FP16 scale)
 *        qs[48] at [2..49]  (5 trits/byte, base-3 in 0..242 -> 240 elems)
 *        qh[4]  at [50..53] (4 trits/byte, base-3 in 0..80  -> 16 elems)
 *        trit_k = (int)(byte_val % 3) - 1 in {-1, 0, +1}; val = trit_k * d.
 *      gm2_dequant_ptq1_0_block() takes allow_assumed_layout and returns
 *      GM2_ERR_ASSUMED_LAYOUT_BLOCKED when 0 so callers fail closed unless
 *      explicitly testing this synthetic oracle layout.
 *
 * Copyright (c) 2027 Arcane / M2 Reference Contributors
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 */

#ifndef GM2_GGUF_M2_COMPAT_H
#define GM2_GGUF_M2_COMPAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Limits
 * ========================================================================= */

#define GM2_MAX_DIMS               4u
#define GM2_MAX_ELEMS_CAP          (UINT64_C(1) << 42) /* 4T elem sanity cap */
#define GM2_MAX_BATCH_TENSORS      65536u
#define GM2_MAX_TENSOR_NAME        128u
#define GM2_MAX_KEY_LEN            64u

#define GM2_QK_I8_RAW              1u
#define GM2_BYTES_I8_RAW           1u

#define GM2_QK_I8_SYM              32u
#define GM2_BYTES_I8_SYM           34u  /* f16 d (2) + int8 qs[32] */

#define GM2_QK_Q2_0                64u
#define GM2_BYTES_Q2_0             18u  /* 2.25 bpw: f16 d (2) + qs[16] */

#define GM2_QK_TQ1_0               256u
#define GM2_BYTES_TQ1_0            54u  /* 1.6875 bpw: qs[48] + qh[4] + f16 d */

#define GM2_QK_PTQ1_0              256u
#define GM2_BYTES_PTQ1_0           54u  /* [MODEL_ASSUMPTION] 1.6875 bpw */

#define GM2_TQ_QS_BYTES            48u
#define GM2_TQ_QH_BYTES            4u
#define GM2_TQ_QS_TRITS_PER_BYTE   5u
#define GM2_TQ_QH_TRITS_PER_BYTE   4u
#define GM2_TQ_QS_LIMIT            243u /* 3^5 */
#define GM2_TQ_QH_LIMIT            81u  /* 3^4 */

#define GM2_IKC_DTYPE_I8           4u
#define GM2_IKC_DTYPE_Q5_1         22u  /* Distinct from GGML_TYPE_Q5_1 (7)! */

#define GM2_BF16_ODD_NE0_SMALL     16u
#define GM2_BF16_ODD_NE0_BATCH     64u
#define GM2_BF16_ODD_MAX_ELEMS     (UINT64_C(1) << 20)

#define GM2_FP16_MAX_NORMAL        65504.0f
#define GM2_FP16_MIN_NORMAL        6.103515625e-5f /* 2^-14 */

#define GM2_MINICPMO5_VISION_LAYERS 27u
#define GM2_GLM5_MAX_BLOCKS         128u
#define GM2_GEMMA4_ASST_MAX_BLOCKS  16u

/* =========================================================================
 * GGML Type IDs (mainline ggml.h verified in local docs + PrismML 142/143)
 * Note: Removed legacy IDs 4 (Q4_2) and 5 (Q4_3) are intentionally absent.
 * ========================================================================= */

typedef enum gm2_ggml_type {
    GM2_GGML_F32     = 0,
    GM2_GGML_F16     = 1,
    GM2_GGML_Q4_0    = 2,
    GM2_GGML_Q4_1    = 3,
    GM2_GGML_Q5_0    = 6,
    GM2_GGML_Q5_1    = 7,
    GM2_GGML_Q8_0    = 8,
    GM2_GGML_Q8_1    = 9,
    GM2_GGML_Q2_K    = 10,
    GM2_GGML_Q3_K    = 11,
    GM2_GGML_Q4_K    = 12,
    GM2_GGML_Q5_K    = 13,
    GM2_GGML_Q6_K    = 14,
    GM2_GGML_Q8_K    = 15,
    GM2_GGML_IQ2_XXS = 16,
    GM2_GGML_IQ2_XS  = 17,
    GM2_GGML_IQ3_XXS = 18,
    GM2_GGML_IQ1_S   = 19,
    GM2_GGML_IQ4_NL  = 20,
    GM2_GGML_IQ3_S   = 21,
    GM2_GGML_IQ2_S   = 22,
    GM2_GGML_IQ4_XS  = 23,
    GM2_GGML_I8      = 24,
    GM2_GGML_I16     = 25,
    GM2_GGML_I32     = 26,
    GM2_GGML_I64     = 27,
    GM2_GGML_F64     = 28,
    GM2_GGML_IQ1_M   = 29,
    GM2_GGML_BF16    = 30,
    GM2_GGML_TQ1_0   = 34,
    GM2_GGML_TQ2_0   = 35,
    GM2_GGML_MXFP4   = 39,
    GM2_GGML_NVFP4   = 40,
    GM2_GGML_Q2_0    = 42,
    GM2_GGML_PTQ1_0  = 143
} gm2_ggml_type_t;

/* =========================================================================
 * Status Codes & Warning Flags
 * ========================================================================= */

typedef enum gm2_status {
    GM2_OK = 0,
    GM2_ERR_NULL_ARG,
    GM2_ERR_INVALID_DIMS,
    GM2_ERR_ZERO_OR_NEG_DIM,
    GM2_ERR_UNUSED_DIM_NOT_ONE,
    GM2_ERR_DIM_ALIGN,
    GM2_ERR_OVERFLOW,
    GM2_ERR_UNKNOWN_TYPE,
    GM2_ERR_BLOCK_SIZE_MISMATCH,
    GM2_ERR_TYPE40_FORK_COLLISION,
    GM2_ERR_HADAMARD_UNSUPPORTED,
    GM2_ERR_INVALID_NAME,
    GM2_ERR_DUPLICATE_TENSOR,
    GM2_ERR_TOO_MANY_TENSORS,
    GM2_ERR_GU_SHAPE_MISMATCH,
    GM2_ERR_BUFFER_TOO_SMALL,
    GM2_ERR_SCALE_ZERO,
    GM2_ERR_SCALE_SUBNORMAL,
    GM2_ERR_SCALE_INF,
    GM2_ERR_SCALE_NAN,
    GM2_ERR_INVALID_CODEPOINT,
    GM2_ERR_BF16_RANGE_OR_NONFINITE,
    GM2_ERR_INVALID_STRING,
    GM2_ERR_UNKNOWN_ARCH_OR_PROJ,
    GM2_ERR_ALIAS_FINGERPRINT_FAILED,
    GM2_ERR_PREFIX_COLLISION,
    GM2_ERR_NAMESPACE_CONFLICT,
    GM2_ERR_TARGET_DIM_MISMATCH,
    GM2_ERR_ROPE_ORDER_CONFLICT,
    GM2_ERR_ROPE_SECTIONS_INVALID,
    GM2_ERR_ASSUMED_LAYOUT_BLOCKED
} gm2_status_t;

enum {
    GM2_WARN_NONE                         = 0u,
    GM2_WARN_TRAILING_SINGLETON_COLLAPSED = (1u << 0),
    GM2_WARN_GU_DTYPE_MISMATCH_SEPARATE   = (1u << 1),
    GM2_WARN_ASSUMED_LAYOUT_USED          = (1u << 2),
    GM2_WARN_BF16_PROMOTE_F32             = (1u << 3),
    GM2_WARN_BF16_PROMOTE_F16             = (1u << 4),
    GM2_WARN_ALIAS_NORMALIZED             = (1u << 5),
    GM2_WARN_ROPE_ORDER_MISSING_ZYXT      = (1u << 6),
    GM2_WARN_PREFIX_REMAP_GLM5            = (1u << 7),
    GM2_WARN_MTP_NAMESPACE_REMAP          = (1u << 8)
};

const char *gm2_status_str(gm2_status_t status);

/* =========================================================================
 * Module 1: Type Traits, n_dims=4 Collapse, Checked nbytes & GU Audit
 * ========================================================================= */

typedef struct gm2_type_traits {
    uint32_t    type_id;
    const char *name;
    uint32_t    blck_size;
    uint32_t    type_size;
    int         is_quantized;
    int         is_assumed_layout; /* Non-zero for [MODEL_ASSUMPTION] layouts */
} gm2_type_traits_t;

const gm2_type_traits_t *gm2_lookup_type_traits(uint32_t ggml_type);

/* Explicit namespace bridge: GGML_TYPE_Q5_1 (7) -> IKC_DTYPE_Q5_1 (22),
 * GGML_TYPE_I8 (24) -> IKC_DTYPE_I8 (4). Fails closed for unmapped IDs. */
gm2_status_t gm2_ggml_to_ikc_dtype(uint32_t ggml_type, uint32_t *out_ikc_dtype);

typedef struct gm2_tensor_desc {
    const char *name;
    size_t      name_len;
    uint32_t    n_dims;
    int64_t     ne[GM2_MAX_DIMS];
    uint32_t    ggml_type;
    uint64_t    actual_nbytes;
    int         has_actual_nbytes;
} gm2_tensor_desc_t;

typedef struct gm2_canon_shape {
    uint32_t orig_dims;
    uint32_t eff_dims;
    int64_t  ne_padded[GM2_MAX_DIMS];
    uint64_t n_elems;
    uint64_t expected_nbytes;
    uint32_t warnings;
    int      has_interior_singleton;
} gm2_canon_shape_t;

gm2_status_t gm2_validate_ident_str(const char *s, size_t len, size_t max_len);

/* Overflow-checked byte calculation using pure ISO C99 uint64_t arithmetic
 * (no __int128). Rejects removed/unknown types, zero/negative dims, ne[0]
 * misaligned to blck_size, and n_elems > GM2_MAX_ELEMS_CAP. */
gm2_status_t gm2_checked_tensor_nbytes(
    const int64_t ne[GM2_MAX_DIMS],
    uint32_t      ggml_type,
    uint64_t     *out_bytes
);

/* Collapses trailing singleton dimensions (e.g. [R, C, 1, 1] -> eff_dims=2)
 * while preserving interior 1s (e.g. [4, 1, 8192] -> eff_dims=3) and failing
 * closed on n_dims==0, n_dims>4, zero/negative dims, unused dims != 1, or
 * overflow / alignment errors. */
gm2_status_t gm2_canonicalize_shape(
    uint32_t           n_dims,
    const int64_t      ne[GM2_MAX_DIMS],
    uint32_t           ggml_type,
    gm2_canon_shape_t *out
);

/* Validates name, shape, type, overflow, and (if has_actual_nbytes) exact
 * byte length match (rejects legacy group-128 Q2_0 spoof under type ID 42). */
gm2_status_t gm2_validate_tensor_desc(
    const gm2_tensor_desc_t *desc,
    gm2_canon_shape_t       *out
);

/* Rejects llama-modchip Fractal-64 hijacking GGML_TYPE_NVFP4 (40) via
 * case-insensitive metadata tag check ("fractal"/"modchip") or wrong nbytes. */
gm2_status_t gm2_check_type40_collision(
    const gm2_tensor_desc_t *desc,
    const char              *quant_tag,
    size_t                   quant_tag_len
);

/* Rejects Hadamard-flagged Q2_0 checkpoints (e.g. Bonsai-2) on plain Q2_0
 * loaders; Agnes-3.1-Pro 46G carries no Hadamard flag. */
gm2_status_t gm2_check_q2_0_hadamard_flag(
    int has_hadamard_flag,
    int hadamard_enabled
);

typedef enum gm2_gu_status {
    GM2_GU_MATCH_FUSABLE          = 0,
    GM2_GU_DTYPE_MISMATCH_SEPARATE = 1, /* Same shape, mixed gate/up dtype */
    GM2_GU_SHAPE_MISMATCH          = 2  /* Hard fail-closed error */
} gm2_gu_status_t;

typedef struct gm2_gu_pair_result {
    uint32_t        layer_index;
    int             is_moe_exps;
    int             is_shared_exp;
    uint32_t        gate_type;
    uint32_t        up_type;
    int             fused_allowed;
    gm2_gu_status_t status;
} gm2_gu_pair_result_t;

typedef struct gm2_batch_report {
    size_t   total_tensors;
    size_t   ndims4_raw_count;
    size_t   ndims4_collapsed_count;
    size_t   ndims4_true4d_count;
    size_t   interior_singleton_preserved_count;
    size_t   gu_pairs_checked;
    size_t   gu_pairs_fusable;
    size_t   gu_dtype_mismatches;
    size_t   gu_pairs_truncated;
    size_t   first_error_index;
    uint32_t warnings;
} gm2_batch_report_t;

/* Audits a full tensor batch (e.g. bartowski MiniCPM-o 5.5 673 n_dims=4
 * tensors + 6 MoE blk.{1,2,3,4,5,7} Q4_K/Q5_K gate/up mismatches):
 *   - Rejects duplicates (exact check accelerated by a 2 KiB stack Bloom).
 *   - Validates every tensor name, shape, type, overflow, and actual_nbytes.
 *   - Pairs blk.<L>.ffn_gate{,_exps,_shexp}.weight with ffn_up counterpart:
 *     * Same canonical shape & dtype  -> fused_allowed=1.
 *     * Same canonical shape, diff dtype -> fused_allowed=0 + WARN (handled!).
 *     * Different canonical shape     -> GM2_ERR_GU_SHAPE_MISMATCH (fail!).
 *   - gu_out / gu_cap may be NULL/0 if caller only wants aggregate counts. */
gm2_status_t gm2_audit_tensor_batch(
    const gm2_tensor_desc_t *tensors,
    size_t                   count,
    gm2_batch_report_t      *report,
    gm2_gu_pair_result_t    *gu_out,
    size_t                   gu_cap
);

/* =========================================================================
 * Module 2: IEEE-754 Bit Helpers & Exact Reference Block Dequantizers
 * All dequantizers validate EVERY precondition (bounds, scale normality,
 * codepoints) BEFORE writing to dst, leaving dst byte-for-byte untouched
 * on any error.
 * ========================================================================= */

gm2_status_t gm2_fp16_classify(uint16_t h);
gm2_status_t gm2_fp16_to_f32_checked(uint16_t h, float *out);
gm2_status_t gm2_fp16_to_f64_checked(uint16_t h, double *out);

float gm2_bf16_to_f32(uint16_t b);
gm2_status_t gm2_bf16_to_f32_array(
    const uint16_t *src,
    size_t          count,
    float          *dst,
    size_t          dst_cap
);

/* Exact round-to-nearest-even BF16 -> FP16 converter. Fails closed with
 * GM2_ERR_BF16_RANGE_OR_NONFINITE if any value is NaN, Inf, overflows FP16
 * (> 65504.0), or underflows to zero/subnormal (0 < |x| < 2^-14), leaving
 * dst untouched. */
gm2_status_t gm2_bf16_to_f16_array_checked(
    const uint16_t *src,
    size_t          count,
    uint16_t       *dst,
    size_t          dst_cap
);

/* F06 container-security helper: flags Q8_0 (34 B) block whose FP16 scale is
 * +0.0 (0x0000) or -0.0 (0x8000) while any qs[0..31] byte is non-zero. */
gm2_status_t gm2_q8_0_is_zero_scale_payload(
    const uint8_t *block,
    size_t         block_len,
    int           *out_is_suspicious
);

/* Verified GGML_TYPE_I8 (24): raw unquantized signed int8 (1 B/elem, NO scale). */
gm2_status_t gm2_dequant_i8_raw(
    const uint8_t *src,
    size_t         src_len,
    size_t         n_elems,
    float         *dst,
    size_t         dst_elems
);

/* [MODEL_ASSUMPTION] Symmetric int8-scaled 32-elem block (34 B: FP16 LE d +
 * 32 signed int8 bytes — identical byte layout to verified GGML_TYPE_Q8_0=8).
 * Handles all 256 codepoints including -128. Rejects zero/subnormal/Inf/NaN d. */
gm2_status_t gm2_dequant_i8_sym_block(
    const uint8_t *src,
    size_t         src_len,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
);

gm2_status_t gm2_dequant_i8_sym_rows(
    const uint8_t *src,
    size_t         src_len,
    size_t         n_blocks,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
);

/* [MODEL_ASSUMPTION] Q2_0 (GGML_TYPE_Q2_0=42, 64 elems, 18 B = 2.25 bpw).
 * FP16 LE d at [0..1] + qs[16] at [2..17] (verified); lane order (LSB-first
 * sequential) and offset (code - 2 -> {-2,-1,0,+1}) are [MODEL_ASSUMPTION]. */
gm2_status_t gm2_dequant_q2_0_block(
    const uint8_t *src,
    size_t         src_len,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
);

gm2_status_t gm2_dequant_q2_0_rows(
    const uint8_t *src,
    size_t         src_len,
    size_t         n_blocks,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
);

/* [MODEL_ASSUMPTION] TQ1_0 (GGML_TYPE_TQ1_0=34, 256 elems, 54 B = 1.6875 bpw).
 * Scale-last base-3 pack: qs[48] (0..242) + qh[4] (0..80) + FP16 LE d. */
gm2_status_t gm2_dequant_tq1_0_block(
    const uint8_t *src,
    size_t         src_len,
    float         *dst,
    size_t         dst_elems,
    uint32_t      *out_warnings
);

/* [MODEL_ASSUMPTION] PTQ1_0 (PrismML ID 143, 256 elems, 54 B = 1.6875 bpw).
 * Scale-first base-3 pack: FP16 LE d + qs[48] (0..242) + qh[4] (0..80).
 * Distinct from TQ1_0 (34). Fails closed with GM2_ERR_ASSUMED_LAYOUT_BLOCKED
 * when allow_assumed_layout == 0 until PrismML bytes are verified live. */
gm2_status_t gm2_dequant_ptq1_0_block(
    const uint8_t *src,
    size_t         src_len,
    float         *dst,
    size_t         dst_elems,
    int            allow_assumed_layout,
    uint32_t      *out_warnings
);

/* =========================================================================
 * Module 3: ple_conv1d BF16 MUL_MAT Cliff Detector (llama.cpp#33940/#34322)
 * ========================================================================= */

typedef enum gm2_cliff_kind {
    GM2_CLIFF_NONE               = 0,
    GM2_CLIFF_PLE_CONV1D         = 1, /* #33940 13x B70 / #34322 1,319x op B50 */
    GM2_CLIFF_CONV1D             = 2,
    GM2_CLIFF_SSM_BETA_ALPHA     = 3, /* #34322 35.1ms mean vs 3.2ms median */
    GM2_CLIFF_RECURRENCE_OR_NORM = 4, /* ssm_a, ssm_dt.bias, *_norm.weight */
    GM2_CLIFF_ODD_BATCHED_BF16   = 5  /* ne[0]<=16 && n<=1M, or ne[2]>1 && ne[0]<=64 */
} gm2_cliff_kind_t;

typedef enum gm2_promote_dtype {
    GM2_PROMOTE_NONE            = 0,
    GM2_PROMOTE_F32             = 1,
    GM2_PROMOTE_F16_IF_IN_RANGE = 2,
    GM2_PROMOTE_F16             = 3
} gm2_promote_dtype_t;

typedef struct gm2_bf16_cliff_report {
    gm2_cliff_kind_t    kind;
    gm2_promote_dtype_t promote;
    int                 is_cliff;
    uint32_t            warnings;
    const char         *reason;
} gm2_bf16_cliff_report_t;

gm2_status_t gm2_detect_bf16_mulmat_cliff(
    const gm2_tensor_desc_t *desc,
    gm2_bf16_cliff_report_t *out
);

/* Same check plus inspects BF16 element values so GM2_PROMOTE_F16_IF_IN_RANGE
 * resolves cleanly to F16 (finite normal in-range) or F32 (overflow/subnormal/
 * NaN/Inf). Never relabels BF16 enum tag to F16 in-place. */
gm2_status_t gm2_detect_bf16_cliff_with_data(
    const gm2_tensor_desc_t *desc,
    const uint16_t          *bf16_vals,
    size_t                   val_count,
    gm2_bf16_cliff_report_t *out
);

/* =========================================================================
 * Module 4: Architecture Alias Normalizer & Structural Fingerprint Table
 *   - minicpmo5        <-> minicpmo5_5       (clip.projector_type + zyxt)
 *   - glm5next         <-> glm5-next         (general.architecture)
 *   - gemma4_assistant <-> gemma4-assistant  (general.architecture)
 * ========================================================================= */

typedef enum gm2_alias_id {
    GM2_ALIAS_NONE             = 0,
    GM2_ALIAS_MINICPMO5        = 1,
    GM2_ALIAS_GLM5NEXT         = 2,
    GM2_ALIAS_GEMMA4_ASSISTANT = 3
} gm2_alias_id_t;

typedef struct gm2_alias_pair {
    gm2_alias_id_t id;
    const char    *metadata_key;
    const char    *legacy_name;
    const char    *canonical_name;
} gm2_alias_pair_t;

/* Bidirectional lookup: accepts either legacy_name or canonical_name.
 * Strictly length/null/control/injection-char safe. */
gm2_status_t gm2_alias_lookup(
    const char       *name,
    size_t            name_len,
    gm2_alias_pair_t *out
);

typedef struct gm2_minicpmo5_ctx {
    const char *proj_type;
    size_t      proj_type_len;
    const char *clip_arch;            /* NULL/len 0 = unset, else must be "clip" */
    size_t      clip_arch_len;
    int         has_v_blk_26;         /* 27-layer SigLIP fingerprint */
    uint32_t    vision_layer_count;   /* must equal 27 */
    uint32_t    scale_factor;         /* must be 4 or 16 */
    int         has_text_pair;        /* non-zero when paired w/ text model */
    const char *text_arch;            /* e.g. "qwen35moe" */
    size_t      text_arch_len;
    int         has_rope_section_order;
    const char *rope_section_order;   /* expected "zyxt" when paired */
    size_t      rope_section_order_len;
    uint32_t    rope_dim_sections_len; /* must be 4 when paired w/ qwen35moe */
} gm2_minicpmo5_ctx_t;

typedef struct gm2_glm5next_ctx {
    const char *arch;
    size_t      arch_len;
    int         has_block_count;
    uint64_t    block_count;          /* read as u64; must be in [1, 128] */
    int         has_mixed_prefixes;   /* reject glm5next.* + glm5-next.* mix */
    uint32_t    expert_count;         /* must be > 0 */
    uint32_t    expert_used_count;    /* must be in [1, expert_count] */
    int         has_kda_or_mla_meta;
    int         has_blk_0;
} gm2_glm5next_ctx_t;

typedef struct gm2_gemma4_asst_ctx {
    const char *arch;
    size_t      arch_len;
    int         has_nextn_ns;
    int         has_mtp_ns;
    uint64_t    block_count;          /* must be in [1, 16] */
    int         is_adapter_or_lora;   /* must be 0 */
    uint64_t    embedding_length;
    uint64_t    vocab_size;           /* from metadata or token_embd.weight.ne[1] */
    int         has_target_dims;
    uint64_t    target_embedding_length;
    uint64_t    target_vocab_size;
    uint64_t    embedding_length_out; /* optional target hidden width (NOT vocab_size; see gemma4_mtp.hpp) */
} gm2_gemma4_asst_ctx_t;

typedef struct gm2_alias_result {
    gm2_alias_id_t id;
    const char    *canonical;
    uint32_t       warnings;
    int            remap_glm5_prefix;
    int            remap_mtp_to_nextn;
    int            rope_defaulted_zyxt;
    const char    *effective_rope_order;
    const char    *reason;
} gm2_alias_result_t;

gm2_status_t gm2_normalize_minicpmo5_alias(
    const gm2_minicpmo5_ctx_t *ctx,
    gm2_alias_result_t        *out
);

gm2_status_t gm2_normalize_glm5next_alias(
    const gm2_glm5next_ctx_t *ctx,
    gm2_alias_result_t       *out
);

gm2_status_t gm2_normalize_gemma4_assistant_alias(
    const gm2_gemma4_asst_ctx_t *ctx,
    gm2_alias_result_t          *out
);

#ifdef __cplusplus
}
#endif

#endif /* GM2_GGUF_M2_COMPAT_H */
