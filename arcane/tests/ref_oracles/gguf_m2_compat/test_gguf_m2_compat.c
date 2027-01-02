/* SPDX-License-Identifier: MIT-0 */
/*
 * test_gguf_m2_compat.c — Comprehensive test suite for M2 GGUF compatibility
 * reference oracle (gguf_m2_compat.{h,c}).
 *
 * Independent FP64 oracle uses ldexp() from <math.h> (linked ONLY into test
 * binary, never into gguf_m2_compat.o) to independently verify exact IEEE-754
 * binary16 decoding and every dequantized codepoint bit-for-bit.
 */

#include "gguf_m2_compat.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long g_tests = 0ul;
static unsigned long g_assertions = 0ul;
static unsigned long g_failures = 0ul;

#define CHECK(cond)                                                          \
    do {                                                                     \
        g_assertions++;                                                      \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
            return;                                                          \
        }                                                                    \
    } while (0)

#define RUN_TEST(fn)                                                         \
    do {                                                                     \
        unsigned long before = g_failures;                                   \
        g_tests++;                                                           \
        fn();                                                                \
        if (g_failures == before) {                                          \
            printf("  [PASS] %s\n", #fn);                                    \
        } else {                                                             \
            printf("  [FAIL] %s\n", #fn);                                    \
        }                                                                    \
    } while (0)

/* =========================================================================
 * Independent FP64 Oracle Helpers (uses libm ldexp, NOT gm2_ bit tricks)
 * ========================================================================= */

static double oracle_fp16_to_f64_normal(uint16_t h) {
    int sign = (int)((h >> 15) & 1u);
    int exp  = (int)((h >> 10) & 0x1Fu);
    int mant = (int)(h & 0x03FFu);
    double val = ldexp((double)(1024 + mant), (exp - 15) - 10);
    return sign ? -val : val;
}

static int bits_eq_f32(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static int all_sentinel_a5(const void *buf, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t i;
    for (i = 0u; i < nbytes; ++i) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static uint32_t oracle_lcg(uint32_t *state) {
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

/* =========================================================================
 * Section 1: Type Traits, IKC Bridge, n_dims=4 Collapse & 673-Tensor Batch
 * ========================================================================= */

static void test_type_traits_and_ikc_bridge(void) {
    const gm2_type_traits_t *tr;
    uint32_t ikc = 0u;

    tr = gm2_lookup_type_traits(GM2_GGML_I8);
    CHECK(tr != NULL && tr->blck_size == 1u && tr->type_size == 1u);
    CHECK(tr->is_quantized == 0 && tr->is_assumed_layout == 0);

    tr = gm2_lookup_type_traits(GM2_GGML_Q8_0);
    CHECK(tr != NULL && tr->blck_size == 32u && tr->type_size == 34u);
    CHECK(tr->is_quantized == 1);

    tr = gm2_lookup_type_traits(GM2_GGML_Q5_1);
    CHECK(tr != NULL && tr->blck_size == 32u && tr->type_size == 24u);

    tr = gm2_lookup_type_traits(GM2_GGML_Q2_0);
    CHECK(tr != NULL && tr->blck_size == 64u && tr->type_size == 18u);
    CHECK(tr->is_assumed_layout == 1);

    tr = gm2_lookup_type_traits(GM2_GGML_TQ1_0);
    CHECK(tr != NULL && tr->blck_size == 256u && tr->type_size == 54u);
    CHECK(tr->is_assumed_layout == 1);

    tr = gm2_lookup_type_traits(GM2_GGML_PTQ1_0);
    CHECK(tr != NULL && tr->blck_size == 256u && tr->type_size == 54u);
    CHECK(tr->is_assumed_layout == 1);

    tr = gm2_lookup_type_traits(GM2_GGML_MXFP4);
    CHECK(tr != NULL && tr->blck_size == 32u && tr->type_size == 17u);

    tr = gm2_lookup_type_traits(GM2_GGML_NVFP4);
    CHECK(tr != NULL && tr->blck_size == 64u && tr->type_size == 36u);

    /* Mainline IQ types: exact enum IDs, block 256, byte sizes, verified layout */
    {
        static const struct {
            uint32_t enum_val;
            uint32_t expected_id;
            uint32_t type_size;
            const char *name;
        } iq_types[] = {
            { GM2_GGML_IQ2_XXS, 16u,  66u, "IQ2_XXS" },
            { GM2_GGML_IQ2_XS,  17u,  74u, "IQ2_XS"  },
            { GM2_GGML_IQ3_XXS, 18u,  98u, "IQ3_XXS" },
            { GM2_GGML_IQ1_S,   19u,  50u, "IQ1_S"   },
            { GM2_GGML_IQ3_S,   21u, 110u, "IQ3_S"   },
            { GM2_GGML_IQ2_S,   22u,  82u, "IQ2_S"   },
            { GM2_GGML_IQ4_XS,  23u, 136u, "IQ4_XS"  },
            { GM2_GGML_IQ1_M,   29u,  56u, "IQ1_M"   }
        };
        size_t iq_i;
        for (iq_i = 0u; iq_i < sizeof(iq_types) / sizeof(iq_types[0]); ++iq_i) {
            int64_t ne_ok[4] = { 512, 3, 1, 1 };
            int64_t ne_bad[4] = { 128, 3, 1, 1 };
            uint64_t nbytes = 0u;
            CHECK(iq_types[iq_i].enum_val == iq_types[iq_i].expected_id);
            tr = gm2_lookup_type_traits(iq_types[iq_i].enum_val);
            CHECK(tr != NULL);
            CHECK(tr->type_id == iq_types[iq_i].expected_id);
            CHECK(tr->blck_size == 256u && tr->type_size == iq_types[iq_i].type_size);
            CHECK(tr->is_quantized == 1 && tr->is_assumed_layout == 0);
            CHECK(strcmp(tr->name, iq_types[iq_i].name) == 0);
            CHECK(gm2_checked_tensor_nbytes(ne_ok, iq_types[iq_i].enum_val, &nbytes) == GM2_OK);
            CHECK(nbytes == 6u * iq_types[iq_i].type_size);
            CHECK(gm2_checked_tensor_nbytes(ne_bad, iq_types[iq_i].enum_val, &nbytes) == GM2_ERR_DIM_ALIGN);
        }
        /* IQ3_S (110 B) must not be conflated with Q3_K (110 B): both resolve by own ID */
        CHECK(gm2_lookup_type_traits(GM2_GGML_IQ3_S) != gm2_lookup_type_traits(GM2_GGML_Q3_K));
    }

    /* Removed legacy IDs 4 (Q4_2), 5 (Q4_3) and unknown IDs must be rejected */
    CHECK(gm2_lookup_type_traits(4u) == NULL);
    CHECK(gm2_lookup_type_traits(5u) == NULL);
    CHECK(gm2_lookup_type_traits(999u) == NULL);

    /* Explicit GGML -> IKC namespace separation (Q5_1: 7 -> 22, I8: 24 -> 4) */
    CHECK(gm2_ggml_to_ikc_dtype(GM2_GGML_Q5_1, &ikc) == GM2_OK);
    CHECK(ikc == GM2_IKC_DTYPE_Q5_1 && ikc == 22u);
    CHECK(gm2_ggml_to_ikc_dtype(GM2_GGML_I8, &ikc) == GM2_OK);
    CHECK(ikc == GM2_IKC_DTYPE_I8 && ikc == 4u);
    CHECK(gm2_ggml_to_ikc_dtype(99u, &ikc) == GM2_ERR_UNKNOWN_TYPE);
    CHECK(gm2_ggml_to_ikc_dtype(GM2_GGML_I8, NULL) == GM2_ERR_NULL_ARG);
}

static void test_ndims4_collapse_and_fail_closed(void) {
    gm2_canon_shape_t sh;
    uint64_t bytes = 0u;
    int64_t ne_trail[4]    = { 32, 16, 1, 1 };
    int64_t ne_1d[4]       = { 256, 1, 1, 1 };
    int64_t ne_interior[4] = { 4, 1, 8192, 1 };
    int64_t ne_true4d[4]   = { 64, 8, 4, 2 };
    int64_t ne_zero[4]     = { 32, 0, 1, 1 };
    int64_t ne_neg[4]      = { 32, -4, 1, 1 };
    int64_t ne_unused[4]   = { 32, 16, 2, 1 };
    int64_t ne_ovf[4]      = { INT64_C(1) << 32, INT64_C(1) << 32, 1, 1 };
    int64_t ne_misalign[4] = { 30, 4, 1, 1 };
    int64_t ne_q2_row[4]   = { 640, 4, 1, 1 };
    int64_t ne_cap_edge[4] = { INT64_C(1) << 21, INT64_C(1) << 21, 2, 1 };
    int64_t ne_removed[4]  = { 32, 4, 1, 1 };

    /* F24 A: trailing singleton collapse [32,16,1,1] -> eff_dims=2 */
    CHECK(gm2_canonicalize_shape(4u, ne_trail, GM2_GGML_F32, &sh) == GM2_OK);
    CHECK(sh.orig_dims == 4u && sh.eff_dims == 2u);
    CHECK(sh.ne_padded[0] == 32 && sh.ne_padded[1] == 16 &&
          sh.ne_padded[2] == 1 && sh.ne_padded[3] == 1);
    CHECK(sh.n_elems == 512u && sh.expected_nbytes == 2048u);
    CHECK((sh.warnings & GM2_WARN_TRAILING_SINGLETON_COLLAPSED) != 0u);
    CHECK(sh.has_interior_singleton == 0);

    /* 1D tensor emitted with n_dims=4 */
    CHECK(gm2_canonicalize_shape(4u, ne_1d, GM2_GGML_F32, &sh) == GM2_OK);
    CHECK(sh.eff_dims == 1u && sh.has_interior_singleton == 0);

    /* F24 B: interior singleton [4,1,8192,1] -> eff_dims=3 (MUST preserve 1!) */
    CHECK(gm2_canonicalize_shape(4u, ne_interior, GM2_GGML_BF16, &sh) == GM2_OK);
    CHECK(sh.eff_dims == 3u && sh.has_interior_singleton == 1);
    CHECK(sh.ne_padded[0] == 4 && sh.ne_padded[1] == 1 && sh.ne_padded[2] == 8192);
    CHECK(sh.expected_nbytes == 4u * 8192u * 2u);

    /* True 4D non-singleton stays eff_dims=4 with NO collapse warning */
    CHECK(gm2_canonicalize_shape(4u, ne_true4d, GM2_GGML_Q4_0, &sh) == GM2_OK);
    CHECK(sh.eff_dims == 4u && sh.warnings == GM2_WARN_NONE);
    CHECK(sh.has_interior_singleton == 0);
    CHECK(sh.n_elems == 4096u && sh.expected_nbytes == (4096u / 32u) * 18u);

    /* F24 C + fail-closed cases */
    CHECK(gm2_canonicalize_shape(0u, ne_trail, GM2_GGML_F32, &sh) == GM2_ERR_INVALID_DIMS);
    CHECK(gm2_canonicalize_shape(5u, ne_trail, GM2_GGML_F32, &sh) == GM2_ERR_INVALID_DIMS);
    CHECK(gm2_canonicalize_shape(4u, ne_zero, GM2_GGML_F32, &sh) == GM2_ERR_ZERO_OR_NEG_DIM);
    CHECK(gm2_canonicalize_shape(4u, ne_neg, GM2_GGML_F32, &sh) == GM2_ERR_ZERO_OR_NEG_DIM);
    CHECK(gm2_canonicalize_shape(2u, ne_unused, GM2_GGML_F32, &sh) == GM2_ERR_UNUSED_DIM_NOT_ONE);
    CHECK(gm2_canonicalize_shape(4u, ne_ovf, GM2_GGML_F32, &sh) == GM2_ERR_OVERFLOW);
    CHECK(gm2_canonicalize_shape(4u, ne_cap_edge, GM2_GGML_F32, &sh) == GM2_ERR_OVERFLOW);
    CHECK(gm2_canonicalize_shape(4u, ne_misalign, GM2_GGML_Q8_0, &sh) == GM2_ERR_DIM_ALIGN);
    CHECK(gm2_canonicalize_shape(4u, ne_removed, 4u, &sh) == GM2_ERR_UNKNOWN_TYPE);
    CHECK(gm2_canonicalize_shape(4u, ne_removed, 5u, &sh) == GM2_ERR_UNKNOWN_TYPE);
    CHECK(gm2_canonicalize_shape(4u, NULL, GM2_GGML_F32, &sh) == GM2_ERR_NULL_ARG);
    CHECK(gm2_checked_tensor_nbytes(ne_ovf, GM2_GGML_F32, &bytes) == GM2_ERR_OVERFLOW);

    /* F22a/b/c: Q2_0 valid 640x4=720 B, legacy g128 spoof=360 B, type=40 fork */
    {
        gm2_tensor_desc_t d_ok = {
            "blk.0.ffn_down.weight", 21u, 2u, { 640, 4, 1, 1 },
            GM2_GGML_Q2_0, 720u, 1
        };
        gm2_tensor_desc_t d_g128 = {
            "blk.0.ffn_down.weight", 21u, 2u, { 640, 4, 1, 1 },
            GM2_GGML_Q2_0, 360u, 1
        };
        gm2_tensor_desc_t d_nv40_ok = {
            "blk.0.ffn_down.weight", 21u, 2u, { 64, 4, 1, 1 },
            GM2_GGML_NVFP4, 144u, 1
        };
        gm2_tensor_desc_t d_nv40_bad = {
            "blk.0.ffn_down.weight", 21u, 2u, { 64, 4, 1, 1 },
            GM2_GGML_NVFP4, 128u, 1
        };
        CHECK(gm2_checked_tensor_nbytes(ne_q2_row, GM2_GGML_Q2_0, &bytes) == GM2_OK);
        CHECK(bytes == 720u);
        CHECK(gm2_validate_tensor_desc(&d_ok, &sh) == GM2_OK);
        CHECK(gm2_validate_tensor_desc(&d_g128, &sh) == GM2_ERR_BLOCK_SIZE_MISMATCH);
        CHECK(gm2_check_type40_collision(&d_nv40_ok, "mainline", 8u) == GM2_OK);
        CHECK(gm2_check_type40_collision(&d_nv40_ok, "Fractal-64", 10u) == GM2_ERR_TYPE40_FORK_COLLISION);
        CHECK(gm2_check_type40_collision(&d_nv40_ok, "llama-modchip", 13u) == GM2_ERR_TYPE40_FORK_COLLISION);
        CHECK(gm2_check_type40_collision(&d_nv40_bad, "mainline", 8u) == GM2_ERR_TYPE40_FORK_COLLISION);
        CHECK(gm2_check_q2_0_hadamard_flag(1, 0) == GM2_ERR_HADAMARD_UNSUPPORTED);
        CHECK(gm2_check_q2_0_hadamard_flag(0, 0) == GM2_OK);
        CHECK(gm2_check_q2_0_hadamard_flag(1, 1) == GM2_OK);
    }

    /* F23: I8(24) [32] = 32 B, NOT 34 B Q8_0 */
    {
        gm2_tensor_desc_t d_i8 = { "aux.mask", 8u, 1u, { 32, 1, 1, 1 }, GM2_GGML_I8, 32u, 1 };
        gm2_tensor_desc_t d_i8_bad = { "aux.mask", 8u, 1u, { 32, 1, 1, 1 }, GM2_GGML_I8, 34u, 1 };
        CHECK(gm2_validate_tensor_desc(&d_i8, &sh) == GM2_OK && sh.expected_nbytes == 32u);
        CHECK(gm2_validate_tensor_desc(&d_i8_bad, &sh) == GM2_ERR_BLOCK_SIZE_MISMATCH);
    }
}

static void test_bartowski_673_batch_and_6_gu_mismatches(void) {
    /* Synthetic bartowski MiniCPM-o 5.5 batch: 673 tensors, all n_dims=4,
     * with exact 6 MoE blk.{1,2,3,4,5,7} Q4_K / Q5_K gate/up mismatches. */
    static char names[673][64];
    static gm2_tensor_desc_t descs[673];
    static gm2_gu_pair_result_t gu[64];
    gm2_batch_report_t rep;
    const int mm_blocks[6] = { 1, 2, 3, 4, 5, 7 };
    size_t idx = 0u;
    size_t i;
    int blk;
    size_t found_mm = 0u;
    size_t found_match = 0u;

    memset(descs, 0, sizeof(descs));
    memset(gu, 0, sizeof(gu));

    /* 40 layers * 2 MoE gate/up tensors = 80 tensors (6 mismatched, 34 fusable) */
    for (blk = 0; blk < 40; ++blk) {
        int is_mm = 0;
        size_t k;
        uint32_t up_type = GM2_GGML_Q4_K;
        for (k = 0u; k < 6u; ++k) {
            if (blk == mm_blocks[k]) {
                is_mm = 1;
                break;
            }
        }
        if (is_mm) up_type = GM2_GGML_Q5_K;

        snprintf(names[idx], sizeof(names[idx]), "blk.%d.ffn_gate_exps.weight", blk);
        descs[idx].name = names[idx];
        descs[idx].name_len = strlen(names[idx]);
        descs[idx].n_dims = 4u;
        descs[idx].ne[0] = 256;
        descs[idx].ne[1] = 128;
        descs[idx].ne[2] = 1;
        descs[idx].ne[3] = 1;
        descs[idx].ggml_type = GM2_GGML_Q4_K;
        descs[idx].actual_nbytes = 128u * 144u;
        descs[idx].has_actual_nbytes = 1;
        idx++;

        snprintf(names[idx], sizeof(names[idx]), "blk.%d.ffn_up_exps.weight", blk);
        descs[idx].name = names[idx];
        descs[idx].name_len = strlen(names[idx]);
        descs[idx].n_dims = 4u;
        descs[idx].ne[0] = 256;
        descs[idx].ne[1] = 128;
        descs[idx].ne[2] = 1;
        descs[idx].ne[3] = 1;
        descs[idx].ggml_type = up_type;
        descs[idx].actual_nbytes = 128u * (is_mm ? 176u : 144u);
        descs[idx].has_actual_nbytes = 1;
        idx++;
    }

    /* 1 interior singleton tensor emitted with n_dims=4 */
    snprintf(names[idx], sizeof(names[idx]), "blk.1.ple_conv1d.weight");
    descs[idx].name = names[idx];
    descs[idx].name_len = strlen(names[idx]);
    descs[idx].n_dims = 4u;
    descs[idx].ne[0] = 4;
    descs[idx].ne[1] = 1;
    descs[idx].ne[2] = 8192;
    descs[idx].ne[3] = 1;
    descs[idx].ggml_type = GM2_GGML_BF16;
    descs[idx].actual_nbytes = 4u * 8192u * 2u;
    descs[idx].has_actual_nbytes = 1;
    idx++;

    /* 1 true non-singleton 4D tensor */
    snprintf(names[idx], sizeof(names[idx]), "blk.0.true4d.weight");
    descs[idx].name = names[idx];
    descs[idx].name_len = strlen(names[idx]);
    descs[idx].n_dims = 4u;
    descs[idx].ne[0] = 32;
    descs[idx].ne[1] = 4;
    descs[idx].ne[2] = 2;
    descs[idx].ne[3] = 2;
    descs[idx].ggml_type = GM2_GGML_F32;
    descs[idx].actual_nbytes = 512u * 4u;
    descs[idx].has_actual_nbytes = 1;
    idx++;

    /* Remaining 591 tensors: trailing-singleton n_dims=4 weights */
    while (idx < 673u) {
        snprintf(names[idx], sizeof(names[idx]), "blk.%lu.misc_proj.weight", (unsigned long)idx);
        descs[idx].name = names[idx];
        descs[idx].name_len = strlen(names[idx]);
        descs[idx].n_dims = 4u;
        descs[idx].ne[0] = 64;
        descs[idx].ne[1] = 16;
        descs[idx].ne[2] = 1;
        descs[idx].ne[3] = 1;
        descs[idx].ggml_type = GM2_GGML_F16;
        descs[idx].actual_nbytes = 1024u * 2u;
        descs[idx].has_actual_nbytes = 1;
        idx++;
    }

    CHECK(gm2_audit_tensor_batch(descs, 673u, &rep, gu, 64u) == GM2_OK);
    CHECK(rep.total_tensors == 673u);
    CHECK(rep.ndims4_raw_count == 673u);
    CHECK(rep.ndims4_collapsed_count == 672u);
    CHECK(rep.ndims4_true4d_count == 1u);
    CHECK(rep.interior_singleton_preserved_count == 1u);
    CHECK(rep.gu_pairs_checked == 40u);
    CHECK(rep.gu_pairs_fusable == 34u);
    CHECK(rep.gu_dtype_mismatches == 6u);
    CHECK(rep.gu_pairs_truncated == 0u);
    CHECK((rep.warnings & GM2_WARN_TRAILING_SINGLETON_COLLAPSED) != 0u);
    CHECK((rep.warnings & GM2_WARN_GU_DTYPE_MISMATCH_SEPARATE) != 0u);

    for (i = 0u; i < rep.gu_pairs_checked; ++i) {
        int expect_mm = (gu[i].layer_index == 1u || gu[i].layer_index == 2u ||
                         gu[i].layer_index == 3u || gu[i].layer_index == 4u ||
                         gu[i].layer_index == 5u || gu[i].layer_index == 7u);
        CHECK(gu[i].is_moe_exps == 1);
        if (expect_mm) {
            CHECK(gu[i].status == GM2_GU_DTYPE_MISMATCH_SEPARATE);
            CHECK(gu[i].fused_allowed == 0);
            CHECK(gu[i].gate_type == GM2_GGML_Q4_K && gu[i].up_type == GM2_GGML_Q5_K);
            found_mm++;
        } else {
            CHECK(gu[i].status == GM2_GU_MATCH_FUSABLE);
            CHECK(gu[i].fused_allowed == 1);
            found_match++;
        }
    }
    CHECK(found_mm == 6u && found_match == 34u);

    /* Aggregate-only mode (gu_out == NULL, gu_cap == 0) & truncation counter */
    CHECK(gm2_audit_tensor_batch(descs, 673u, &rep, NULL, 0u) == GM2_OK);
    CHECK(rep.gu_pairs_checked == 40u && rep.gu_dtype_mismatches == 6u && rep.gu_pairs_truncated == 0u);
    CHECK(gm2_audit_tensor_batch(descs, 673u, &rep, gu, 4u) == GM2_OK);
    CHECK(rep.gu_pairs_checked == 40u && rep.gu_pairs_truncated == 36u);

    /* Mixed raw n_dims (4 vs 2) with identical canonical shape pairs cleanly */
    {
        gm2_tensor_desc_t mix_dims[2] = {
            { "blk.0.ffn_gate.weight", 21u, 4u, { 256, 128, 1, 1 }, GM2_GGML_Q4_K, 128u * 144u, 1 },
            { "blk.0.ffn_up.weight",   19u, 2u, { 256, 128, 1, 1 }, GM2_GGML_Q4_K, 128u * 144u, 1 }
        };
        CHECK(gm2_audit_tensor_batch(mix_dims, 2u, &rep, gu, 4u) == GM2_OK);
        CHECK(rep.gu_pairs_checked == 1u && rep.gu_pairs_fusable == 1u && gu[0].fused_allowed == 1);
    }

    /* Duplicate tensor name must fail closed */
    descs[672].name = descs[10].name;
    descs[672].name_len = descs[10].name_len;
    CHECK(gm2_audit_tensor_batch(descs, 673u, &rep, gu, 64u) == GM2_ERR_DUPLICATE_TENSOR);
    CHECK(rep.first_error_index == 672u);

    /* Shape mismatch between gate and up must fail closed */
    {
        gm2_tensor_desc_t bad_gu[2] = {
            { "blk.0.ffn_gate.weight", 21u, 4u, { 256, 128, 1, 1 }, GM2_GGML_Q4_K, 128u * 144u, 1 },
            { "blk.0.ffn_up.weight",   19u, 4u, { 256, 160, 1, 1 }, GM2_GGML_Q4_K, 160u * 144u, 1 }
        };
        CHECK(gm2_audit_tensor_batch(bad_gu, 2u, &rep, gu, 4u) == GM2_ERR_GU_SHAPE_MISMATCH);
    }

    /* Invalid tensor name (control char / slash) rejected */
    {
        gm2_tensor_desc_t bad_nm = {
            "blk.0.bad\nname", 14u, 2u, { 32, 4, 1, 1 }, GM2_GGML_F32, 512u, 1
        };
        CHECK(gm2_audit_tensor_batch(&bad_nm, 1u, &rep, NULL, 0u) == GM2_ERR_INVALID_NAME);
    }
}

/* =========================================================================
 * Section 2: Dequantizers vs Independent FP64 Oracle & Fail-Closed Sentinels
 * ========================================================================= */

static const uint16_t BAD_FP16_SCALES[] = {
    0x0000u, /* +0.0 */
    0x8000u, /* -0.0 */
    0x0001u, /* min +subnormal */
    0x03FFu, /* max +subnormal */
    0x8001u, /* min -subnormal */
    0x83FFu, /* max -subnormal */
    0x7C00u, /* +Inf */
    0xFC00u, /* -Inf */
    0x7E00u, /* +qNaN */
    0x7C01u, /* +sNaN */
    0xFFFFu  /* -qNaN */
};

static void test_fp16_scales_and_i8_dequant(void) {
    uint16_t h;
    size_t s;
    uint8_t raw[256];
    float out[256];
    uint8_t sym_blk[GM2_BYTES_I8_SYM];
    uint8_t sym_two[2u * GM2_BYTES_I8_SYM];
    float out_sym[64];
    uint32_t warns = 0u;
    int suspicious = 0;

    /* Exhaustive check over ALL 65536 IEEE-754 binary16 encodings vs ldexp! */
    for (h = 0u; ; ++h) {
        double d_got = 0.0;
        float f_got = 0.0f;
        gm2_status_t st = gm2_fp16_to_f64_checked(h, &d_got);
        uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
        uint32_t mant = (uint32_t)(h & 0x03FFu);
        if (exp == 0u) {
            CHECK(st == (mant == 0u ? GM2_ERR_SCALE_ZERO : GM2_ERR_SCALE_SUBNORMAL));
        } else if (exp == 31u) {
            CHECK(st == (mant == 0u ? GM2_ERR_SCALE_INF : GM2_ERR_SCALE_NAN));
        } else {
            double d_ref = oracle_fp16_to_f64_normal(h);
            CHECK(st == GM2_OK);
            CHECK(memcmp(&d_got, &d_ref, sizeof(double)) == 0);
            CHECK(gm2_fp16_to_f32_checked(h, &f_got) == GM2_OK);
            CHECK(bits_eq_f32(f_got, (float)d_ref));
        }
        if (h == 0xFFFFu) break;
    }

    /* Raw GGML_TYPE_I8 (24): ALL 256 signed codepoints including -128 (0x80) */
    for (s = 0u; s < 256u; ++s) {
        raw[s] = (uint8_t)s;
    }
    memset(out, 0xA5, sizeof(out));
    CHECK(gm2_dequant_i8_raw(raw, 255u, 256u, out, 256u) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
    CHECK(gm2_dequant_i8_raw(raw, 256u, 256u, out, 255u) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
    CHECK(gm2_dequant_i8_raw(raw, 256u, 256u, out, 256u) == GM2_OK);
    for (s = 0u; s < 256u; ++s) {
        int q = (s < 128u) ? (int)s : (int)s - 256;
        CHECK(bits_eq_f32(out[s], (float)q));
    }
    CHECK(bits_eq_f32(out[128], -128.0f));
    CHECK(bits_eq_f32(out[127], 127.0f));
    CHECK(bits_eq_f32(out[255], -1.0f));

    /* Scaled symmetric I8 (34 B): all 256 codepoints across 8 blocks incl -128 */
    {
        const uint16_t scales[] = { 0x3C00u, 0xBC00u, 0x0400u, 0x7BFFu, 0x3555u };
        size_t sc_i;
        for (sc_i = 0u; sc_i < sizeof(scales) / sizeof(scales[0]); ++sc_i) {
            double d_ref = oracle_fp16_to_f64_normal(scales[sc_i]);
            size_t blk;
            for (blk = 0u; blk < 8u; ++blk) {
                write_u16_le(sym_blk, scales[sc_i]);
                for (s = 0u; s < 32u; ++s) {
                    sym_blk[2u + s] = (uint8_t)(blk * 32u + s);
                }
                warns = 0u;
                CHECK(gm2_dequant_i8_sym_block(sym_blk, sizeof(sym_blk), out_sym, 32u, &warns) == GM2_OK);
                CHECK((warns & GM2_WARN_ASSUMED_LAYOUT_USED) != 0u);
                for (s = 0u; s < 32u; ++s) {
                    size_t cp = blk * 32u + s;
                    int q = (cp < 128u) ? (int)cp : (int)cp - 256;
                    float ref = (float)((double)q * d_ref);
                    CHECK(bits_eq_f32(out_sym[s], ref));
                }
            }
        }
    }

    /* Bad FP16 scales & truncation must leave 0xA5 sentinel untouched */
    for (s = 0u; s < sizeof(BAD_FP16_SCALES) / sizeof(BAD_FP16_SCALES[0]); ++s) {
        write_u16_le(sym_blk, BAD_FP16_SCALES[s]);
        memset(sym_blk + 2u, 0x80, 32u);
        memset(out_sym, 0xA5, sizeof(out_sym));
        CHECK(gm2_dequant_i8_sym_block(sym_blk, sizeof(sym_blk), out_sym, 32u, NULL) != GM2_OK);
        CHECK(all_sentinel_a5(out_sym, sizeof(out_sym)));
    }
    write_u16_le(sym_blk, 0x3C00u);
    memset(out_sym, 0xA5, sizeof(out_sym));
    CHECK(gm2_dequant_i8_sym_block(sym_blk, 33u, out_sym, 32u, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out_sym, sizeof(out_sym)));
    CHECK(gm2_dequant_i8_sym_block(sym_blk, 34u, out_sym, 31u, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out_sym, sizeof(out_sym)));

    /* Multi-block atomicity: block 0 valid, block 1 NaN -> dst untouched */
    write_u16_le(sym_two, 0x3C00u);
    memset(sym_two + 2u, 0x01, 32u);
    write_u16_le(sym_two + GM2_BYTES_I8_SYM, 0x7E00u);
    memset(sym_two + GM2_BYTES_I8_SYM + 2u, 0x02, 32u);
    memset(out_sym, 0xA5, sizeof(out_sym));
    CHECK(gm2_dequant_i8_sym_rows(sym_two, sizeof(sym_two), 2u, out_sym, 64u, NULL) == GM2_ERR_SCALE_NAN);
    CHECK(all_sentinel_a5(out_sym, sizeof(out_sym)));

    /* F06: Q8_0 zero-scale payload detector catches both +0.0 and -0.0 */
    write_u16_le(sym_blk, 0x0000u);
    memset(sym_blk + 2u, 0x00, 32u);
    CHECK(gm2_q8_0_is_zero_scale_payload(sym_blk, 34u, &suspicious) == GM2_OK && suspicious == 0);
    sym_blk[5] = 0x41u;
    CHECK(gm2_q8_0_is_zero_scale_payload(sym_blk, 34u, &suspicious) == GM2_OK && suspicious == 1);
    write_u16_le(sym_blk, 0x8000u); /* -0.0 */
    CHECK(gm2_q8_0_is_zero_scale_payload(sym_blk, 34u, &suspicious) == GM2_OK && suspicious == 1);
    CHECK(gm2_q8_0_is_zero_scale_payload(sym_blk, 33u, &suspicious) == GM2_ERR_BUFFER_TOO_SMALL);
}

static void test_q2_0_dequant_vs_oracle(void) {
    uint8_t blk[GM2_BYTES_Q2_0];
    uint8_t row640[10u * GM2_BYTES_Q2_0];
    float out[640];
    uint32_t warns = 0u;
    uint32_t seed = 0x12345678u;
    size_t i;
    size_t b;
    const uint16_t scales[] = { 0x3C00u, 0xBC00u, 0x4200u, 0x0400u, 0x7BFFu };

    /* Verify ALL 256 possible packed byte values (covering all 4^4 code tuples) */
    for (i = 0u; i < sizeof(scales) / sizeof(scales[0]); ++i) {
        double d_ref = oracle_fp16_to_f64_normal(scales[i]);
        unsigned group;
        for (group = 0u; group < 16u; ++group) {
            size_t j;
            write_u16_le(blk, scales[i]);
            for (j = 0u; j < 16u; ++j) {
                blk[2u + j] = (uint8_t)(group * 16u + j);
            }
            warns = 0u;
            CHECK(gm2_dequant_q2_0_block(blk, sizeof(blk), out, 64u, &warns) == GM2_OK);
            CHECK((warns & GM2_WARN_ASSUMED_LAYOUT_USED) != 0u);
            for (j = 0u; j < 64u; ++j) {
                uint8_t byte = (uint8_t)(group * 16u + (j / 4u));
                unsigned code = (unsigned)((byte >> (2u * (j % 4u))) & 0x3u);
                double ref = (double)((int)code - 2) * d_ref;
                CHECK(bits_eq_f32(out[j], (float)ref));
            }
        }
    }

    /* Full 640-wide Agnes-3.1-Pro 46G row = 10 * 18 B = 180 B */
    for (b = 0u; b < 10u; ++b) {
        uint16_t sc = scales[b % 5u];
        write_u16_le(row640 + b * GM2_BYTES_Q2_0, sc);
        for (i = 0u; i < 16u; ++i) {
            row640[b * GM2_BYTES_Q2_0 + 2u + i] = (uint8_t)(oracle_lcg(&seed) & 0xFFu);
        }
    }
    memset(out, 0xA5, sizeof(out));
    CHECK(gm2_dequant_q2_0_rows(row640, sizeof(row640) - 1u, 10u, out, 640u, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
    CHECK(gm2_dequant_q2_0_rows(row640, sizeof(row640), 10u, out, 639u, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
    CHECK(gm2_dequant_q2_0_rows(row640, sizeof(row640), 10u, out, 640u, NULL) == GM2_OK);
    for (b = 0u; b < 10u; ++b) {
        double d_ref = oracle_fp16_to_f64_normal(scales[b % 5u]);
        for (i = 0u; i < 64u; ++i) {
            uint8_t byte = row640[b * GM2_BYTES_Q2_0 + 2u + (i / 4u)];
            unsigned code = (unsigned)((byte >> (2u * (i % 4u))) & 0x3u);
            CHECK(bits_eq_f32(out[b * 64u + i], (float)((double)((int)code - 2) * d_ref)));
        }
    }

    /* Bad FP16 scales + truncation leave 0xA5 sentinel untouched */
    for (i = 0u; i < sizeof(BAD_FP16_SCALES) / sizeof(BAD_FP16_SCALES[0]); ++i) {
        write_u16_le(blk, BAD_FP16_SCALES[i]);
        memset(blk + 2u, 0x55, 16u);
        memset(out, 0xA5, 64u * sizeof(float));
        CHECK(gm2_dequant_q2_0_block(blk, sizeof(blk), out, 64u, NULL) != GM2_OK);
        CHECK(all_sentinel_a5(out, 64u * sizeof(float)));
    }
    write_u16_le(blk, 0x3C00u);
    memset(out, 0xA5, 64u * sizeof(float));
    CHECK(gm2_dequant_q2_0_block(blk, 17u, out, 64u, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, 64u * sizeof(float)));
    CHECK(gm2_dequant_q2_0_block(blk, 18u, out, 63u, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, 64u * sizeof(float)));

    /* Atomicity across multi-block row */
    write_u16_le(row640 + 9u * GM2_BYTES_Q2_0, 0x0001u); /* subnormal in last block */
    memset(out, 0xA5, sizeof(out));
    CHECK(gm2_dequant_q2_0_rows(row640, sizeof(row640), 10u, out, 640u, NULL) == GM2_ERR_SCALE_SUBNORMAL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
}

static void oracle_verify_ternary(
    const uint8_t *qs,
    const uint8_t *qh,
    uint16_t       d_bits,
    const float   *got
) {
    double d_ref = oracle_fp16_to_f64_normal(d_bits);
    size_t i;
    size_t k;
    size_t idx = 0u;
    for (i = 0u; i < 48u; ++i) {
        unsigned v = qs[i];
        for (k = 0u; k < 5u; ++k) {
            int t = (int)(v % 3u) - 1;
            v /= 3u;
            if (!bits_eq_f32(got[idx++], (float)((double)t * d_ref))) {
                fprintf(stderr, "Mismatch ternary qs[%lu][%lu]\n",
                        (unsigned long)i, (unsigned long)k);
                g_failures++;
                return;
            }
            g_assertions++;
        }
    }
    for (i = 0u; i < 4u; ++i) {
        unsigned v = qh[i];
        for (k = 0u; k < 4u; ++k) {
            int t = (int)(v % 3u) - 1;
            v /= 3u;
            if (!bits_eq_f32(got[idx++], (float)((double)t * d_ref))) {
                fprintf(stderr, "Mismatch ternary qh[%lu][%lu]\n",
                        (unsigned long)i, (unsigned long)k);
                g_failures++;
                return;
            }
            g_assertions++;
        }
    }
}

static void test_tq1_0_and_ptq1_0_dequant_vs_oracle(void) {
    uint8_t tq[GM2_BYTES_TQ1_0];
    uint8_t ptq[GM2_BYTES_PTQ1_0];
    float out[256];
    uint32_t warns = 0u;
    uint16_t sc = 0x3E00u; /* 1.5 */
    unsigned batch;
    size_t i;
    unsigned bad;

    /* Exhaustively test ALL 243 valid qs codepoints (0..242) and ALL 81 valid
     * qh codepoints (0..80) on BOTH TQ1_0 (scale-last) and PTQ1_0 (scale-first). */
    for (batch = 0u; batch < 6u; ++batch) {
        for (i = 0u; i < 48u; ++i) {
            uint8_t v = (uint8_t)((batch * 48u + i) % 243u);
            tq[i] = v;
            ptq[2u + i] = v;
        }
        for (i = 0u; i < 4u; ++i) {
            uint8_t v = (uint8_t)((batch * 16u + i) % 81u);
            tq[48u + i] = v;
            ptq[50u + i] = v;
        }
        write_u16_le(tq + 52u, sc);
        write_u16_le(ptq, sc);

        warns = 0u;
        CHECK(gm2_dequant_tq1_0_block(tq, sizeof(tq), out, 256u, &warns) == GM2_OK);
        CHECK((warns & GM2_WARN_ASSUMED_LAYOUT_USED) != 0u);
        oracle_verify_ternary(tq, tq + 48u, sc, out);

        /* PTQ1_0 MUST fail closed when allow_assumed_layout == 0 */
        memset(out, 0xA5, sizeof(out));
        CHECK(gm2_dequant_ptq1_0_block(ptq, sizeof(ptq), out, 256u, 0, NULL) == GM2_ERR_ASSUMED_LAYOUT_BLOCKED);
        CHECK(all_sentinel_a5(out, sizeof(out)));

        /* Opt-in synthetic oracle verification */
        warns = 0u;
        CHECK(gm2_dequant_ptq1_0_block(ptq, sizeof(ptq), out, 256u, 1, &warns) == GM2_OK);
        CHECK((warns & GM2_WARN_ASSUMED_LAYOUT_USED) != 0u);
        oracle_verify_ternary(ptq + 2u, ptq + 50u, sc, out);
    }

    /* Ensure final qh codepoint 80 is also verified */
    tq[48u] = 80u;
    ptq[50u] = 80u;
    CHECK(gm2_dequant_tq1_0_block(tq, sizeof(tq), out, 256u, NULL) == GM2_OK);
    oracle_verify_ternary(tq, tq + 48u, sc, out);
    CHECK(gm2_dequant_ptq1_0_block(ptq, sizeof(ptq), out, 256u, 1, NULL) == GM2_OK);
    oracle_verify_ternary(ptq + 2u, ptq + 50u, sc, out);

    /* Reject ALL invalid qs codepoints 243..255 leaving sentinel untouched */
    for (bad = 243u; bad <= 255u; ++bad) {
        tq[47u] = (uint8_t)bad;
        ptq[49u] = (uint8_t)bad;
        memset(out, 0xA5, sizeof(out));
        CHECK(gm2_dequant_tq1_0_block(tq, sizeof(tq), out, 256u, NULL) == GM2_ERR_INVALID_CODEPOINT);
        CHECK(all_sentinel_a5(out, sizeof(out)));
        CHECK(gm2_dequant_ptq1_0_block(ptq, sizeof(ptq), out, 256u, 1, NULL) == GM2_ERR_INVALID_CODEPOINT);
        CHECK(all_sentinel_a5(out, sizeof(out)));
    }
    tq[47u] = 0u;
    ptq[49u] = 0u;

    /* Reject ALL invalid qh codepoints 81..255 leaving sentinel untouched */
    for (bad = 81u; bad <= 255u; ++bad) {
        tq[51u] = (uint8_t)bad;
        ptq[53u] = (uint8_t)bad;
        memset(out, 0xA5, sizeof(out));
        CHECK(gm2_dequant_tq1_0_block(tq, sizeof(tq), out, 256u, NULL) == GM2_ERR_INVALID_CODEPOINT);
        CHECK(all_sentinel_a5(out, sizeof(out)));
        CHECK(gm2_dequant_ptq1_0_block(ptq, sizeof(ptq), out, 256u, 1, NULL) == GM2_ERR_INVALID_CODEPOINT);
        CHECK(all_sentinel_a5(out, sizeof(out)));
    }
    tq[51u] = 0u;
    ptq[53u] = 0u;

    /* Bad FP16 scales + truncation leave sentinel untouched */
    for (i = 0u; i < sizeof(BAD_FP16_SCALES) / sizeof(BAD_FP16_SCALES[0]); ++i) {
        write_u16_le(tq + 52u, BAD_FP16_SCALES[i]);
        write_u16_le(ptq, BAD_FP16_SCALES[i]);
        memset(out, 0xA5, sizeof(out));
        CHECK(gm2_dequant_tq1_0_block(tq, sizeof(tq), out, 256u, NULL) != GM2_OK);
        CHECK(all_sentinel_a5(out, sizeof(out)));
        CHECK(gm2_dequant_ptq1_0_block(ptq, sizeof(ptq), out, 256u, 1, NULL) != GM2_OK);
        CHECK(all_sentinel_a5(out, sizeof(out)));
    }
    write_u16_le(tq + 52u, 0x3C00u);
    write_u16_le(ptq, 0x3C00u);
    memset(out, 0xA5, sizeof(out));
    CHECK(gm2_dequant_tq1_0_block(tq, 53u, out, 256u, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
    CHECK(gm2_dequant_tq1_0_block(tq, 54u, out, 255u, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
    CHECK(gm2_dequant_ptq1_0_block(ptq, 53u, out, 256u, 1, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
    CHECK(gm2_dequant_ptq1_0_block(ptq, 54u, out, 255u, 1, NULL) == GM2_ERR_BUFFER_TOO_SMALL);
    CHECK(all_sentinel_a5(out, sizeof(out)));
}

/* =========================================================================
 * Section 3: BF16 ple_conv1d MUL_MAT Cliff Detector (#33940 / #34322 / F21)
 * ========================================================================= */

static void test_bf16_cliff_detector(void) {
    gm2_bf16_cliff_report_t rep;

    /* Positive: blk.1.ple_conv1d.weight BF16 [4, 1, 8192] */
    gm2_tensor_desc_t ple_bf16 = {
        "blk.1.ple_conv1d.weight", 23u, 3u, { 4, 1, 8192, 1 },
        GM2_GGML_BF16, 4u * 8192u * 2u, 1
    };
    /* Positive: blk.0.conv1d.weight BF16 */
    gm2_tensor_desc_t conv_bf16 = {
        "blk.0.conv1d.weight", 19u, 2u, { 4, 2048, 1, 1 },
        GM2_GGML_BF16, 4u * 2048u * 2u, 1
    };
    /* Positive: ssm_beta_alpha.weight BF16 */
    gm2_tensor_desc_t beta_bf16 = {
        "blk.2.ssm_beta_alpha.weight", 27u, 2u, { 2048, 64, 1, 1 },
        GM2_GGML_BF16, 2048u * 64u * 2u, 1
    };
    /* Positive: ssm_a / norm BF16 */
    gm2_tensor_desc_t ssma_bf16 = {
        "blk.2.ssm_a", 11u, 1u, { 32, 1, 1, 1 }, GM2_GGML_BF16, 64u, 1
    };
    /* Positive: odd/small batched BF16 [16, 4] */
    gm2_tensor_desc_t odd_ok = {
        "blk.2.small_proj.weight", 23u, 2u, { 16, 4, 1, 1 },
        GM2_GGML_BF16, 128u, 1
    };
    /* Negative: ple_conv1d already F16 or F32 */
    gm2_tensor_desc_t ple_f16 = {
        "blk.1.ple_conv1d.weight", 23u, 3u, { 4, 1, 8192, 1 },
        GM2_GGML_F16, 4u * 8192u * 2u, 1
    };
    gm2_tensor_desc_t ple_f32 = {
        "blk.1.ple_conv1d.weight", 23u, 3u, { 4, 1, 8192, 1 },
        GM2_GGML_F32, 4u * 8192u * 4u, 1
    };
    /* Negative: ple_value BF16 [2048, 2048] unaffected at 117us */
    gm2_tensor_desc_t ple_val = {
        "blk.1.ple_value.weight", 22u, 2u, { 2048, 2048, 1, 1 },
        GM2_GGML_BF16, 2048u * 2048u * 2u, 1
    };
    /* Negative: normal large dense BF16 [4096, 11008] */
    gm2_tensor_desc_t dense_bf16 = {
        "blk.0.ffn_down.weight", 21u, 2u, { 4096, 11008, 1, 1 },
        GM2_GGML_BF16, 4096u * 11008u * 2u, 1
    };

    uint16_t vals_inrange[64];
    uint16_t vals_overflow[64];
    uint16_t vals_subn[64];
    uint16_t f16_out[64];
    float f32_out[64];
    size_t i;

    CHECK(gm2_detect_bf16_mulmat_cliff(&ple_bf16, &rep) == GM2_OK);
    CHECK(rep.is_cliff == 1 && rep.kind == GM2_CLIFF_PLE_CONV1D && rep.promote == GM2_PROMOTE_F32);

    CHECK(gm2_detect_bf16_mulmat_cliff(&conv_bf16, &rep) == GM2_OK);
    CHECK(rep.is_cliff == 1 && rep.kind == GM2_CLIFF_CONV1D && rep.promote == GM2_PROMOTE_F32);

    CHECK(gm2_detect_bf16_mulmat_cliff(&beta_bf16, &rep) == GM2_OK);
    CHECK(rep.is_cliff == 1 && rep.kind == GM2_CLIFF_SSM_BETA_ALPHA && rep.promote == GM2_PROMOTE_F32);

    CHECK(gm2_detect_bf16_mulmat_cliff(&ssma_bf16, &rep) == GM2_OK);
    CHECK(rep.is_cliff == 1 && rep.kind == GM2_CLIFF_RECURRENCE_OR_NORM && rep.promote == GM2_PROMOTE_F32);

    CHECK(gm2_detect_bf16_mulmat_cliff(&odd_ok, &rep) == GM2_OK);
    CHECK(rep.is_cliff == 1 && rep.kind == GM2_CLIFF_ODD_BATCHED_BF16 &&
          rep.promote == GM2_PROMOTE_F16_IF_IN_RANGE);

    /* Data-resolved F16 vs F32 fallback (F21: 1e10 MUST fall back to F32!) */
    for (i = 0u; i < 64u; ++i) {
        vals_inrange[i] = 0x3F80u;  /* BF16 1.0 */
        vals_overflow[i] = 0x3F80u;
        vals_subn[i] = 0x3F80u;
    }
    vals_inrange[0] = 0x0000u;  /* +0.0 */
    vals_inrange[1] = 0x8000u;  /* -0.0 */
    vals_inrange[2] = 0x3880u;  /* 2^-14 min normal FP16 */
    vals_inrange[3] = 0x477Fu;  /* 65280.0 max BF16 <= 65504 */
    vals_overflow[63] = 0x5015u; /* BF16 ~1e10 > 65504 */
    vals_subn[63] = 0x387Fu;    /* < 2^-14 (FP16 subnormal) */

    CHECK(gm2_detect_bf16_cliff_with_data(&odd_ok, vals_inrange, 64u, &rep) == GM2_OK);
    CHECK(rep.promote == GM2_PROMOTE_F16 && (rep.warnings & GM2_WARN_BF16_PROMOTE_F16) != 0u);
    CHECK(gm2_bf16_to_f16_array_checked(vals_inrange, 64u, f16_out, 64u) == GM2_OK);
    CHECK(f16_out[0] == 0x0000u && f16_out[1] == 0x8000u &&
          f16_out[2] == 0x0400u && f16_out[3] == 0x7BF8u);

    CHECK(gm2_detect_bf16_cliff_with_data(&odd_ok, vals_overflow, 64u, &rep) == GM2_OK);
    CHECK(rep.promote == GM2_PROMOTE_F32 && (rep.warnings & GM2_WARN_BF16_PROMOTE_F32) != 0u);
    memset(f16_out, 0xA5, sizeof(f16_out));
    CHECK(gm2_bf16_to_f16_array_checked(vals_overflow, 64u, f16_out, 64u) == GM2_ERR_BF16_RANGE_OR_NONFINITE);
    CHECK(all_sentinel_a5(f16_out, sizeof(f16_out)));

    CHECK(gm2_detect_bf16_cliff_with_data(&odd_ok, vals_subn, 64u, &rep) == GM2_OK);
    CHECK(rep.promote == GM2_PROMOTE_F32);
    {
        uint16_t vals_nan[64];
        uint16_t vals_inf[64];
        memcpy(vals_nan, vals_inrange, sizeof(vals_nan));
        memcpy(vals_inf, vals_inrange, sizeof(vals_inf));
        vals_nan[10] = 0x7FC0u; /* BF16 qNaN */
        vals_inf[10] = 0xFF80u; /* BF16 -Inf */
        CHECK(gm2_detect_bf16_cliff_with_data(&odd_ok, vals_nan, 64u, &rep) == GM2_OK);
        CHECK(rep.promote == GM2_PROMOTE_F32);
        CHECK(gm2_detect_bf16_cliff_with_data(&odd_ok, vals_inf, 64u, &rep) == GM2_OK);
        CHECK(rep.promote == GM2_PROMOTE_F32);
        memset(f16_out, 0xA5, sizeof(f16_out));
        CHECK(gm2_bf16_to_f16_array_checked(vals_nan, 64u, f16_out, 64u) == GM2_ERR_BF16_RANGE_OR_NONFINITE);
        CHECK(all_sentinel_a5(f16_out, sizeof(f16_out)));
        CHECK(gm2_bf16_to_f16_array_checked(vals_inf, 64u, f16_out, 64u) == GM2_ERR_BF16_RANGE_OR_NONFINITE);
        CHECK(all_sentinel_a5(f16_out, sizeof(f16_out)));
    }
    CHECK(gm2_bf16_to_f32_array(vals_overflow, 64u, f32_out, 64u) == GM2_OK);
    CHECK(bits_eq_f32(f32_out[63], gm2_bf16_to_f32(0x5015u)));

    /* Negatives */
    CHECK(gm2_detect_bf16_mulmat_cliff(&ple_f16, &rep) == GM2_OK && rep.is_cliff == 0);
    CHECK(gm2_detect_bf16_mulmat_cliff(&ple_f32, &rep) == GM2_OK && rep.is_cliff == 0);
    CHECK(gm2_detect_bf16_mulmat_cliff(&ple_val, &rep) == GM2_OK && rep.is_cliff == 0);
    CHECK(gm2_detect_bf16_mulmat_cliff(&dense_bf16, &rep) == GM2_OK && rep.is_cliff == 0);
}

/* =========================================================================
 * Section 4: Bidirectional Alias Table, zyxt Warning & Injection Rejection
 * ========================================================================= */

static void test_alias_table_and_fingerprints(void) {
    gm2_alias_pair_t pair;
    gm2_alias_result_t res;

    /* Bidirectional lookup */
    CHECK(gm2_alias_lookup("minicpmo5", 9u, &pair) == GM2_OK &&
          pair.id == GM2_ALIAS_MINICPMO5 && strcmp(pair.canonical_name, "minicpmo5_5") == 0);
    CHECK(gm2_alias_lookup("minicpmo5_5", 11u, &pair) == GM2_OK &&
          pair.id == GM2_ALIAS_MINICPMO5 && strcmp(pair.legacy_name, "minicpmo5") == 0);
    CHECK(gm2_alias_lookup("glm5next", 8u, &pair) == GM2_OK &&
          pair.id == GM2_ALIAS_GLM5NEXT && strcmp(pair.canonical_name, "glm5-next") == 0);
    CHECK(gm2_alias_lookup("glm5-next", 9u, &pair) == GM2_OK &&
          pair.id == GM2_ALIAS_GLM5NEXT && strcmp(pair.legacy_name, "glm5next") == 0);
    CHECK(gm2_alias_lookup("gemma4_assistant", 16u, &pair) == GM2_OK &&
          pair.id == GM2_ALIAS_GEMMA4_ASSISTANT && strcmp(pair.canonical_name, "gemma4-assistant") == 0);
    CHECK(gm2_alias_lookup("gemma4-assistant", 16u, &pair) == GM2_OK &&
          pair.id == GM2_ALIAS_GEMMA4_ASSISTANT && strcmp(pair.legacy_name, "gemma4_assistant") == 0);

    /* Invalid / truncated / null / overlength / injection-char rejection */
    CHECK(gm2_alias_lookup(NULL, 5u, &pair) == GM2_ERR_INVALID_STRING);
    CHECK(gm2_alias_lookup("", 0u, &pair) == GM2_ERR_INVALID_STRING);
    CHECK(gm2_alias_lookup("minic", 5u, &pair) == GM2_ERR_UNKNOWN_ARCH_OR_PROJ);
    CHECK(gm2_alias_lookup("minicpmo5\n", 10u, &pair) == GM2_ERR_INVALID_STRING);
    CHECK(gm2_alias_lookup("minicpmo5;rm", 12u, &pair) == GM2_ERR_INVALID_STRING);
    CHECK(gm2_alias_lookup("minicpmo5\0x", 11u, &pair) == GM2_ERR_INVALID_STRING);
    CHECK(gm2_alias_lookup("minicpmo5\x1b[31m", 14u, &pair) == GM2_ERR_INVALID_STRING);
    CHECK(gm2_alias_lookup("minicpmo5 ", 10u, &pair) == GM2_ERR_INVALID_STRING);
    CHECK(gm2_alias_lookup("../minicpmo5", 12u, &pair) == GM2_ERR_INVALID_STRING);
    CHECK(gm2_alias_lookup("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                           65u, &pair) == GM2_ERR_INVALID_STRING);

    /* F26 a/b/c/d: minicpmo5 + missing zyxt warning + conflict reject */
    {
        gm2_minicpmo5_ctx_t ctx = {
            "minicpmo5", 9u, "clip", 4u, 1, 27u, 16u,
            1, "qwen35moe", 9u, 0, NULL, 0u, 4u
        };
        /* (a)+(c): legacy minicpmo5 + missing rope.section_order -> WARN + zyxt */
        CHECK(gm2_normalize_minicpmo5_alias(&ctx, &res) == GM2_OK);
        CHECK(strcmp(res.canonical, "minicpmo5_5") == 0);
        CHECK((res.warnings & GM2_WARN_ALIAS_NORMALIZED) != 0u);
        CHECK((res.warnings & GM2_WARN_ROPE_ORDER_MISSING_ZYXT) != 0u);
        CHECK(res.rope_defaulted_zyxt == 1 && strcmp(res.effective_rope_order, "zyxt") == 0);

        /* Canonical minicpmo5_5 with explicit zyxt -> clean, 0 warnings */
        ctx.proj_type = "minicpmo5_5";
        ctx.proj_type_len = 11u;
        ctx.scale_factor = 4u;
        ctx.has_rope_section_order = 1;
        ctx.rope_section_order = "zyxt";
        ctx.rope_section_order_len = 4u;
        CHECK(gm2_normalize_minicpmo5_alias(&ctx, &res) == GM2_OK);
        CHECK(res.warnings == GM2_WARN_NONE && res.rope_defaulted_zyxt == 0);

        /* (d): explicit xyzt conflicts with minicpmo5_5 -> hard ERROR */
        ctx.rope_section_order = "xyzt";
        ctx.rope_section_order_len = 4u;
        CHECK(gm2_normalize_minicpmo5_alias(&ctx, &res) == GM2_ERR_ROPE_ORDER_CONFLICT);

        /* Injection char in rope.section_order -> GM2_ERR_INVALID_STRING */
        ctx.rope_section_order = "zyxt\n";
        ctx.rope_section_order_len = 5u;
        CHECK(gm2_normalize_minicpmo5_alias(&ctx, &res) == GM2_ERR_INVALID_STRING);

        /* Invalid rope.dimension_sections len != 4 */
        ctx.rope_section_order = "zyxt";
        ctx.rope_dim_sections_len = 3u;
        CHECK(gm2_normalize_minicpmo5_alias(&ctx, &res) == GM2_ERR_ROPE_SECTIONS_INVALID);

        /* (b): missing v.blk.26. fingerprint -> hard ERROR */
        ctx.rope_dim_sections_len = 4u;
        ctx.proj_type = "minicpmo5";
        ctx.proj_type_len = 9u;
        ctx.has_v_blk_26 = 0;
        CHECK(gm2_normalize_minicpmo5_alias(&ctx, &res) == GM2_ERR_ALIAS_FINGERPRINT_FAILED);

        /* Wrong scale_factor -> hard ERROR */
        ctx.has_v_blk_26 = 1;
        ctx.scale_factor = 8u;
        CHECK(gm2_normalize_minicpmo5_alias(&ctx, &res) == GM2_ERR_ALIAS_FINGERPRINT_FAILED);
    }

    /* F26 e: glm5next <-> glm5-next */
    {
        gm2_glm5next_ctx_t ctx = {
            "glm5next", 8u, 1, 78u, 0, 256u, 8u, 1, 1
        };
        CHECK(gm2_normalize_glm5next_alias(&ctx, &res) == GM2_OK);
        CHECK(strcmp(res.canonical, "glm5-next") == 0);
        CHECK(res.remap_glm5_prefix == 1);
        CHECK((res.warnings & (GM2_WARN_ALIAS_NORMALIZED | GM2_WARN_PREFIX_REMAP_GLM5)) != 0u);

        /* Canonical clean */
        ctx.arch = "glm5-next";
        ctx.arch_len = 9u;
        CHECK(gm2_normalize_glm5next_alias(&ctx, &res) == GM2_OK);
        CHECK(res.warnings == GM2_WARN_NONE && res.remap_glm5_prefix == 0);

        /* Mixed prefix collision rejected */
        ctx.has_mixed_prefixes = 1;
        CHECK(gm2_normalize_glm5next_alias(&ctx, &res) == GM2_ERR_PREFIX_COLLISION);

        /* Missing KDA/expert metadata rejected */
        ctx.has_mixed_prefixes = 0;
        ctx.has_kda_or_mla_meta = 0;
        CHECK(gm2_normalize_glm5next_alias(&ctx, &res) == GM2_ERR_ALIAS_FINGERPRINT_FAILED);

        /* u64 block_count > 128 rejected without u32 truncation wrap */
        ctx.has_kda_or_mla_meta = 1;
        ctx.block_count = (UINT64_C(1) << 32) + 4u;
        CHECK(gm2_normalize_glm5next_alias(&ctx, &res) == GM2_ERR_ALIAS_FINGERPRINT_FAILED);
    }

    /* F26 f: gemma4_assistant <-> gemma4-assistant */
    {
        gm2_gemma4_asst_ctx_t ctx = {
            "gemma4_assistant", 16u, 0, 1, 4u, 0, 2560u, 262144u, 1, 2560u, 262144u, 0u
        };
        /* mtp.* legacy -> canonical + remap warning */
        CHECK(gm2_normalize_gemma4_assistant_alias(&ctx, &res) == GM2_OK);
        CHECK(strcmp(res.canonical, "gemma4-assistant") == 0);
        CHECK(res.remap_mtp_to_nextn == 1);
        CHECK((res.warnings & (GM2_WARN_ALIAS_NORMALIZED | GM2_WARN_MTP_NAMESPACE_REMAP)) != 0u);

        /* Canonical nextn.* clean */
        ctx.arch = "gemma4-assistant";
        ctx.arch_len = 16u;
        ctx.has_mtp_ns = 0;
        ctx.has_nextn_ns = 1;
        CHECK(gm2_normalize_gemma4_assistant_alias(&ctx, &res) == GM2_OK);
        CHECK(res.warnings == GM2_WARN_NONE && res.remap_mtp_to_nextn == 0);

        /* Mixed mtp.* + nextn.* -> hard ERROR */
        ctx.has_mtp_ns = 1;
        CHECK(gm2_normalize_gemma4_assistant_alias(&ctx, &res) == GM2_ERR_NAMESPACE_CONFLICT);

        /* Empty namespace -> hard ERROR */
        ctx.has_mtp_ns = 0;
        ctx.has_nextn_ns = 0;
        CHECK(gm2_normalize_gemma4_assistant_alias(&ctx, &res) == GM2_ERR_ALIAS_FINGERPRINT_FAILED);

        /* Target dim mismatch -> hard ERROR */
        ctx.has_nextn_ns = 1;
        ctx.target_vocab_size = 128000u;
        CHECK(gm2_normalize_gemma4_assistant_alias(&ctx, &res) == GM2_ERR_TARGET_DIM_MISMATCH);

        /* Conflicting adapter/LoRA tag -> hard ERROR */
        ctx.target_vocab_size = 262144u;
        ctx.is_adapter_or_lora = 1;
        CHECK(gm2_normalize_gemma4_assistant_alias(&ctx, &res) == GM2_ERR_ALIAS_FINGERPRINT_FAILED);
    }

    /* mtp-gemma-4 draft (arch gemma4-assistant, mtp.* ns, per gemma4_mtp.hpp):
     * embedding_length_out is the target hidden width (n_embd_tgt), NOT vocab_size.
     * vocab_size must be populated independently (e.g., from token_embd.weight.ne[1]). */
    {
        gm2_gemma4_asst_ctx_t mtp_ctx = {
            .arch = "gemma4-assistant",
            .arch_len = 16u,
            .has_nextn_ns = 0,
            .has_mtp_ns = 1,
            .block_count = 4u,
            .is_adapter_or_lora = 0,
            .embedding_length = 1280u,
            .vocab_size = 0u,
            .has_target_dims = 0,
            .target_embedding_length = 0u,
            .target_vocab_size = 0u,
            .embedding_length_out = 2560u
        };
        /* Missing vocab_size fails closed even when embedding_length_out is set. */
        CHECK(gm2_normalize_gemma4_assistant_alias(&mtp_ctx, &res) == GM2_ERR_ALIAS_FINGERPRINT_FAILED);

        /* Vocab derived independently from token_embd.weight.ne[1] passes with mtp.* remap. */
        mtp_ctx.vocab_size = 262144u;
        CHECK(gm2_normalize_gemma4_assistant_alias(&mtp_ctx, &res) == GM2_OK);
        CHECK(res.remap_mtp_to_nextn == 1);

        /* Target dims validate target_embedding_length vs embedding_length_out and
         * target_vocab_size vs vocab_size independently. */
        mtp_ctx.has_target_dims = 1;
        mtp_ctx.target_embedding_length = 2560u;
        mtp_ctx.target_vocab_size = 262144u;
        CHECK(gm2_normalize_gemma4_assistant_alias(&mtp_ctx, &res) == GM2_OK);

        mtp_ctx.target_embedding_length = 1280u; /* matches draft embd, != embedding_length_out */
        CHECK(gm2_normalize_gemma4_assistant_alias(&mtp_ctx, &res) == GM2_ERR_TARGET_DIM_MISMATCH);

        mtp_ctx.target_embedding_length = 2560u;
        mtp_ctx.target_vocab_size = 131072u; /* != vocab_size */
        CHECK(gm2_normalize_gemma4_assistant_alias(&mtp_ctx, &res) == GM2_ERR_TARGET_DIM_MISMATCH);

        mtp_ctx.target_vocab_size = 0u; /* missing target vocab fails closed */
        CHECK(gm2_normalize_gemma4_assistant_alias(&mtp_ctx, &res) == GM2_ERR_TARGET_DIM_MISMATCH);
    }

    CHECK(strcmp(gm2_status_str(GM2_OK), "OK") == 0);
    CHECK(strcmp(gm2_status_str(GM2_ERR_ASSUMED_LAYOUT_BLOCKED), "ERR_ASSUMED_LAYOUT_BLOCKED") == 0);
}

int main(void) {
    printf("=== M2 GGUF Compatibility Reference Oracle Test Suite ===\n");
    RUN_TEST(test_type_traits_and_ikc_bridge);
    RUN_TEST(test_ndims4_collapse_and_fail_closed);
    RUN_TEST(test_bartowski_673_batch_and_6_gu_mismatches);
    RUN_TEST(test_fp16_scales_and_i8_dequant);
    RUN_TEST(test_q2_0_dequant_vs_oracle);
    RUN_TEST(test_tq1_0_and_ptq1_0_dequant_vs_oracle);
    RUN_TEST(test_bf16_cliff_detector);
    RUN_TEST(test_alias_table_and_fingerprints);
    printf("Summary: %lu tests, %lu assertions, %lu failures\n",
           g_tests, g_assertions, g_failures);
    return (g_failures == 0ul) ? 0 : 1;
}
