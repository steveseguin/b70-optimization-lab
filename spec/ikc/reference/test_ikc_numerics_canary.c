/*
 * SPDX-License-Identifier: MIT-0
 *
 * Exhaustive C99 unit tests for ikc_numerics_canary.{h,c}.
 * Compile:
 *   gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
 *       -fsanitize=address,undefined ikc_numerics_canary.c \
 *       test_ikc_numerics_canary.c -o /tmp/test_ikc_numerics_canary
 */

#include "ikc_numerics_canary.h"

#include <stdio.h>
#include <string.h>

static int g_checks = 0;
static int g_failures = 0;

static void check_true(bool cond, const char *label) {
    g_checks++;
    if (!cond) {
        g_failures++;
        fprintf(stderr, "[FAIL] %s\n", label);
    }
}

static bool is_nan_f64(double d) {
    uint64_t b = ikc_num_f64_to_bits(d);
    return ((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
           ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL);
}

static bool is_neg_zero_f64(double d) {
    return ikc_num_f64_to_bits(d) == 0x8000000000000000ULL;
}

static bool is_pos_zero_f64(double d) {
    return ikc_num_f64_to_bits(d) == 0x0000000000000000ULL;
}

static double pow2_ref(int e) {
    double v = 1.0;
    int i = 0;
    if (e >= 0) {
        for (i = 0; i < e; i++) {
            v *= 2.0;
        }
    } else {
        for (i = 0; i < -e; i++) {
            v *= 0.5;
        }
    }
    return v;
}

static void test_fp8_exhaustive(void) {
    uint32_t c = 0u;
    int fn_subnorms = 0;
    int fnuz_subnorms = 0;
    double v = 0.0;
    double v_fn = 0.0;
    double v_fnuz = 0.0;

    /* Exhaustive all 256 E4M3FN codes + SWAR * 2^-8 equivalence. */
    for (c = 0u; c < 256u; c++) {
        uint8_t b = (uint8_t)c;
        uint16_t h_raw = ikc_num_swar_e4m3fn_to_fp16_scaled(b, false);
        uint16_t h_strict = ikc_num_swar_e4m3fn_to_fp16_scaled(b, true);
        ikc_num_status_t st = ikc_num_fp8_to_f64(b, IKC_NUM_DTYPE_FP8_E4M3FN, &v);
        check_true(st == IKC_NUM_OK, "fp8_e4m3fn decode OK");

        if (b == 0x7Fu || b == 0xFFu) {
            check_true(ikc_num_fp8_is_nan(b, IKC_NUM_DTYPE_FP8_E4M3FN), "e4m3fn 0x7F/0xFF NaN flag");
            check_true(is_nan_f64(v), "e4m3fn 0x7F/0xFF decodes to NaN");
            check_true(h_strict == 0x7E00u, "e4m3fn strict_nan SWAR -> 0x7E00");
            /* Raw branchless SWAR maps 0x7F/0xFF to +/-480.0 * 2^-8 = +/-1.875. */
            check_true(ikc_num_fp16_bits_to_f64(h_raw) == ((b == 0x7Fu) ? 1.875 : -1.875),
                       "e4m3fn raw SWAR 0x7F/0xFF -> +/-480 * 2^-8");
        } else {
            double swar_scaled = ikc_num_fp16_bits_to_f64(h_raw) * 256.0;
            check_true(!ikc_num_fp8_is_nan(b, IKC_NUM_DTYPE_FP8_E4M3FN), "e4m3fn finite not NaN");
            check_true(h_raw == h_strict, "e4m3fn finite SWAR strict == raw");
            check_true(ikc_num_f64_to_bits(swar_scaled) == ikc_num_f64_to_bits(v),
                       "e4m3fn SWAR * 256 bit-exact vs f64");
        }
        if (ikc_num_fp8_is_subnormal(b, IKC_NUM_DTYPE_FP8_E4M3FN)) {
            fn_subnorms++;
        }
    }
    check_true(fn_subnorms == 14, "e4m3fn has exactly 14 subnormals");

    /* Exhaustive all 256 E4M3FNUZ codes. */
    for (c = 0u; c < 256u; c++) {
        uint8_t b = (uint8_t)c;
        ikc_num_status_t st = ikc_num_fp8_to_f64(b, IKC_NUM_DTYPE_FP8_E4M3FNUZ, &v);
        check_true(st == IKC_NUM_OK, "fp8_e4m3fnuz decode OK");
        check_true(!ikc_num_fp8_is_neg_zero(b, IKC_NUM_DTYPE_FP8_E4M3FNUZ), "fnuz has no -0.0");
        if (b == 0x80u) {
            check_true(ikc_num_fp8_is_nan(b, IKC_NUM_DTYPE_FP8_E4M3FNUZ), "fnuz 0x80 is NaN");
            check_true(is_nan_f64(v), "fnuz 0x80 decodes to NaN");
        } else {
            check_true(!is_nan_f64(v), "fnuz non-0x80 is finite");
            check_true(!is_neg_zero_f64(v), "fnuz never outputs -0.0");
        }
        if (ikc_num_fp8_is_subnormal(b, IKC_NUM_DTYPE_FP8_E4M3FNUZ)) {
            fnuz_subnorms++;
        }
    }
    check_true(fnuz_subnorms == 14, "e4m3fnuz has exactly 14 subnormals");

    /* Key divergence vectors: E4M3FN vs E4M3FNUZ. */
    (void)ikc_num_fp8_to_f64(0x7Eu, IKC_NUM_DTYPE_FP8_E4M3FN, &v_fn);
    check_true(v_fn == 448.0, "e4m3fn max = 448.0");
    (void)ikc_num_fp8_to_f64(0x7Fu, IKC_NUM_DTYPE_FP8_E4M3FNUZ, &v_fnuz);
    check_true(v_fnuz == 240.0, "e4m3fnuz max = 240.0");
    (void)ikc_num_fp8_to_f64(0xFFu, IKC_NUM_DTYPE_FP8_E4M3FNUZ, &v_fnuz);
    check_true(v_fnuz == -240.0, "e4m3fnuz min = -240.0");
    (void)ikc_num_fp8_to_f64(0x80u, IKC_NUM_DTYPE_FP8_E4M3FN, &v_fn);
    check_true(is_neg_zero_f64(v_fn), "e4m3fn 0x80 is -0.0");
    (void)ikc_num_fp8_to_f64(0x00u, IKC_NUM_DTYPE_FP8_E4M3FNUZ, &v_fnuz);
    check_true(is_pos_zero_f64(v_fnuz), "e4m3fnuz 0x00 is +0.0");
    (void)ikc_num_fp8_to_f64(0x38u, IKC_NUM_DTYPE_FP8_E4M3FN, &v_fn);
    (void)ikc_num_fp8_to_f64(0x38u, IKC_NUM_DTYPE_FP8_E4M3FNUZ, &v_fnuz);
    check_true(v_fn == 1.0 && v_fnuz == 0.5, "0x38 bias 7 vs 8 gives 1.0 vs 0.5");
    (void)ikc_num_fp8_to_f64(0x01u, IKC_NUM_DTYPE_FP8_E4M3FN, &v_fn);
    (void)ikc_num_fp8_to_f64(0x01u, IKC_NUM_DTYPE_FP8_E4M3FNUZ, &v_fnuz);
    check_true(v_fn == pow2_ref(-9) && v_fnuz == pow2_ref(-10), "smallest subnorms 2^-9 vs 2^-10");

    /* E5M2 spot checks: Inf, NaN, max finite, -0.0, smallest subnormal. */
    (void)ikc_num_fp8_to_f64(0x7Cu, IKC_NUM_DTYPE_FP8_E5M2, &v);
    check_true(ikc_num_f64_to_bits(v) == 0x7FF0000000000000ULL, "e5m2 0x7C is +Inf");
    (void)ikc_num_fp8_to_f64(0xFCu, IKC_NUM_DTYPE_FP8_E5M2, &v);
    check_true(ikc_num_f64_to_bits(v) == 0xFFF0000000000000ULL, "e5m2 0xFC is -Inf");
    (void)ikc_num_fp8_to_f64(0x7Du, IKC_NUM_DTYPE_FP8_E5M2, &v);
    check_true(is_nan_f64(v) && ikc_num_fp8_is_nan(0x7Du, IKC_NUM_DTYPE_FP8_E5M2), "e5m2 0x7D is NaN");
    (void)ikc_num_fp8_to_f64(0x7Bu, IKC_NUM_DTYPE_FP8_E5M2, &v);
    check_true(v == 57344.0, "e5m2 max finite = 57344.0");
    (void)ikc_num_fp8_to_f64(0x01u, IKC_NUM_DTYPE_FP8_E5M2, &v);
    check_true(v == pow2_ref(-16), "e5m2 min subnorm = 2^-16");
    check_true(ikc_num_fp8_to_f64(0x00u, IKC_NUM_DTYPE_FP8_AMBIGUOUS, &v) == IKC_NUM_ERR_AMBIGUOUS_DTYPE,
               "fp8 ambiguous fails closed");
}

static void test_mxfp4_and_nvfp4(void) {
    uint8_t n = 0u;
    uint8_t mx_blk[IKC_NUM_MXFP4_BLOCK_BYTES];
    uint8_t nv_blk[IKC_NUM_NVFP4_BLOCK_BYTES];
    double mx_out[IKC_NUM_MXFP4_BLOCK_ELEMS];
    double nv_out[IKC_NUM_NVFP4_BLOCK_ELEMS];
    double scale_f64 = 0.0;
    size_t i = 0u;

    /* Exhaustive all 16 E2M1 nibbles + SWAR * 2^14 bit-exact check. */
    for (n = 0u; n < 16u; n++) {
        double v = 0.0;
        uint16_t h = ikc_num_swar_e2m1_to_fp16_scaled(n);
        double swar_scaled = ikc_num_fp16_bits_to_f64(h) * 16384.0;
        check_true(ikc_num_e2m1_to_f64(n, &v) == IKC_NUM_OK, "e2m1 decode OK");
        check_true(ikc_num_f64_to_bits(swar_scaled) == ikc_num_f64_to_bits(v),
                   "e2m1 SWAR * 16384 bit-exact vs f64");
        if (n == 0x1u) {
            check_true(h == 0x0200u, "e2m1 +0.5 SWAR is FP16 subnormal 0x0200");
        } else if (n == 0x9u) {
            check_true(h == 0x8200u, "e2m1 -0.5 SWAR is FP16 subnormal 0x8200");
        } else if (n == 0x8u) {
            check_true(h == 0x8000u && is_neg_zero_f64(v), "e2m1 -0.0 preserved");
        }
    }
    check_true(ikc_num_e2m1_to_f64(0x10u, &scale_f64) == IKC_NUM_ERR_INVALID_ARG,
               "e2m1 rejects >15");

    /* UE8M0 edge cases: 0x00 = 2^-127, 0x7F = 1.0, 0xFE = 2^127, 0xFF = NaN. */
    check_true(ikc_num_ue8m0_to_f64(0x00u, &scale_f64) == IKC_NUM_OK && scale_f64 == pow2_ref(-127),
               "ue8m0 0x00 == 2^-127");
    check_true(ikc_num_ue8m0_to_f64(0x7Fu, &scale_f64) == IKC_NUM_OK && scale_f64 == 1.0,
               "ue8m0 0x7F == 1.0");
    check_true(ikc_num_ue8m0_to_f64(0xFEu, &scale_f64) == IKC_NUM_OK && scale_f64 == pow2_ref(127),
               "ue8m0 0xFE == 2^127");
    check_true(ikc_num_ue8m0_to_f64(0xFFu, &scale_f64) == IKC_NUM_OK && is_nan_f64(scale_f64),
               "ue8m0 0xFF == NaN");

    /* MXFP4 block (scale=2.0 -> 0x80, elements = {0,0.5,1,1.5,2,3,4,6,-0,-0.5,...} x2). */
    memset(mx_blk, 0, sizeof(mx_blk));
    mx_blk[0] = 0x80u; /* 2^(128-127) = 2.0 */
    for (i = 0u; i < 16u; i++) {
        uint8_t lo = (uint8_t)((2u * i) & 0x0Fu);
        uint8_t hi = (uint8_t)((2u * i + 1u) & 0x0Fu);
        mx_blk[1u + i] = (uint8_t)(lo | (hi << 4));
    }
    check_true(ikc_num_decode_mxfp4_block_f64(mx_blk, mx_out) == IKC_NUM_OK, "mxfp4 block OK");
    check_true(mx_out[1] == 1.0 && mx_out[7] == 12.0 && mx_out[15] == -12.0 && is_neg_zero_f64(mx_out[8]),
               "mxfp4 values exact with scale=2.0");
    mx_blk[0] = 0xFFu;
    check_true(ikc_num_decode_mxfp4_block_f64(mx_blk, mx_out) == IKC_NUM_ERR_NAN_SCALE_OR_CODE,
               "mxfp4 NaN scale 0xFF fails closed");

    /* NVFP4 block (E4M3FN scale=0x40 -> 2.0, global_scale=0.5 -> combined 1.0). */
    memset(nv_blk, 0, sizeof(nv_blk));
    nv_blk[0] = 0x40u; /* E4M3FN: e=8, m=0 -> 2^(8-7) = 2.0 */
    for (i = 0u; i < 8u; i++) {
        uint8_t lo = (uint8_t)(2u * i);
        uint8_t hi = (uint8_t)(2u * i + 1u);
        nv_blk[1u + i] = (uint8_t)(lo | (hi << 4));
    }
    check_true(ikc_num_decode_nvfp4_block_f64(nv_blk, 0.5f, nv_out) == IKC_NUM_OK, "nvfp4 block OK");
    check_true(nv_out[1] == 0.5 && nv_out[7] == 6.0 && nv_out[15] == -6.0, "nvfp4 values exact");
    nv_blk[0] = 0x7Fu;
    check_true(ikc_num_decode_nvfp4_block_f64(nv_blk, 1.0f, nv_out) == IKC_NUM_ERR_NAN_SCALE_OR_CODE,
               "nvfp4 NaN E4M3FN scale fails closed");
    nv_blk[0] = 0x40u;
    check_true(ikc_num_decode_nvfp4_block_f64(nv_blk, ikc_num_bits_to_f32(0x7F800000u), nv_out) ==
               IKC_NUM_ERR_NAN_SCALE_OR_CODE,
               "nvfp4 Inf global scale fails closed");
}

static void test_tags_descriptors_and_xe2_launch(void) {
    ikc_num_dtype_t dt = IKC_NUM_DTYPE_UNKNOWN;
    ikc_num_quant_desc_t desc;

    check_true(ikc_num_parse_dtype_tag("fp8_e4m3fn", &dt) == IKC_NUM_OK && dt == IKC_NUM_DTYPE_FP8_E4M3FN,
               "parse fp8_e4m3fn");
    check_true(ikc_num_parse_dtype_tag("FP8_E4M3FNUZ", &dt) == IKC_NUM_OK && dt == IKC_NUM_DTYPE_FP8_E4M3FNUZ,
               "parse fp8_e4m3fnuz case-insensitive");
    check_true(ikc_num_parse_dtype_tag("mxfp4", &dt) == IKC_NUM_OK && dt == IKC_NUM_DTYPE_MXFP4,
               "parse mxfp4");
    check_true(ikc_num_parse_dtype_tag("nvfp4", &dt) == IKC_NUM_OK && dt == IKC_NUM_DTYPE_NVFP4,
               "parse nvfp4");
    check_true(ikc_num_parse_dtype_tag("fp8", &dt) == IKC_NUM_ERR_AMBIGUOUS_DTYPE,
               "reject generic fp8");
    check_true(ikc_num_parse_dtype_tag("e4m3", &dt) == IKC_NUM_ERR_AMBIGUOUS_DTYPE,
               "reject generic e4m3");
    check_true(ikc_num_parse_dtype_tag("fp4", &dt) == IKC_NUM_ERR_AMBIGUOUS_DTYPE,
               "reject generic fp4");
    check_true(ikc_num_parse_dtype_tag("e2m1", &dt) == IKC_NUM_ERR_AMBIGUOUS_DTYPE,
               "reject generic e2m1");
    check_true(ikc_num_parse_dtype_tag("bogus", &dt) == IKC_NUM_ERR_UNKNOWN_DTYPE,
               "reject unknown tag");

    /* Fail-closed pair mismatches. */
    check_true(ikc_num_validate_pair(IKC_NUM_DTYPE_FP8_E4M3FN, IKC_NUM_DTYPE_FP8_E4M3FN) == IKC_NUM_OK,
               "pair e4m3fn == e4m3fn");
    check_true(ikc_num_validate_pair(IKC_NUM_DTYPE_FP8_E4M3FN, IKC_NUM_DTYPE_FP8_E4M3FNUZ) ==
               IKC_NUM_ERR_DIALECT_MISMATCH,
               "reject e4m3fn vs e4m3fnuz");
    check_true(ikc_num_validate_pair(IKC_NUM_DTYPE_MXFP4, IKC_NUM_DTYPE_NVFP4) ==
               IKC_NUM_ERR_DIALECT_MISMATCH,
               "reject mxfp4 vs nvfp4");
    check_true(ikc_num_validate_pair(IKC_NUM_DTYPE_FP8_AMBIGUOUS, IKC_NUM_DTYPE_FP8_E4M3FN) ==
               IKC_NUM_ERR_AMBIGUOUS_DTYPE,
               "reject ambiguous pair");

    /* Quant descriptors. */
    memset(&desc, 0, sizeof(desc));
    desc.dtype = IKC_NUM_DTYPE_MXFP4;
    desc.scale_dtype = IKC_NUM_DTYPE_UE8M0;
    desc.block_size = 32u;
    desc.has_global_scale = 0u;
    check_true(ikc_num_validate_quant_desc(&desc) == IKC_NUM_OK, "valid mxfp4 desc");
    desc.scale_dtype = IKC_NUM_DTYPE_FP8_E4M3FN;
    check_true(ikc_num_validate_quant_desc(&desc) == IKC_NUM_ERR_SCALE_DTYPE_MISMATCH,
               "mxfp4 rejects e4m3fn scale");
    desc.scale_dtype = IKC_NUM_DTYPE_UE8M0;
    desc.block_size = 16u;
    check_true(ikc_num_validate_quant_desc(&desc) == IKC_NUM_ERR_BLOCK_SIZE_MISMATCH,
               "mxfp4 rejects block 16");
    desc.block_size = 32u;
    desc.has_global_scale = 1u;
    check_true(ikc_num_validate_quant_desc(&desc) == IKC_NUM_ERR_GLOBAL_SCALE_RULE,
               "mxfp4 rejects global scale");

    desc.dtype = IKC_NUM_DTYPE_NVFP4;
    desc.scale_dtype = IKC_NUM_DTYPE_FP8_E4M3FN;
    desc.block_size = 16u;
    desc.has_global_scale = 1u;
    check_true(ikc_num_validate_quant_desc(&desc) == IKC_NUM_OK, "valid nvfp4 desc");
    desc.scale_dtype = IKC_NUM_DTYPE_UE8M0;
    check_true(ikc_num_validate_quant_desc(&desc) == IKC_NUM_ERR_SCALE_DTYPE_MISMATCH,
               "nvfp4 rejects ue8m0 scale");
    desc.scale_dtype = IKC_NUM_DTYPE_FP8_E4M3FN;
    desc.block_size = 32u;
    check_true(ikc_num_validate_quant_desc(&desc) == IKC_NUM_ERR_BLOCK_SIZE_MISMATCH,
               "nvfp4 rejects block 32");
    desc.block_size = 16u;
    desc.has_global_scale = 0u;
    check_true(ikc_num_validate_quant_desc(&desc) == IKC_NUM_ERR_GLOBAL_SCALE_RULE,
               "nvfp4 requires global scale");

    /* Backend checks. */
    check_true(ikc_num_validate_backend_dtype(IKC_NUM_BACKEND_RDNA4, IKC_NUM_DTYPE_FP8_E4M3FN) == IKC_NUM_OK,
               "RDNA4 accepts e4m3fn");
    check_true(ikc_num_validate_backend_dtype(IKC_NUM_BACKEND_RDNA4, IKC_NUM_DTYPE_FP8_E4M3FNUZ) ==
               IKC_NUM_ERR_DIALECT_MISMATCH,
               "RDNA4 rejects e4m3fnuz");
    check_true(ikc_num_validate_backend_dtype(IKC_NUM_BACKEND_XE2, IKC_NUM_DTYPE_FP8_E4M3FNUZ) ==
               IKC_NUM_ERR_DIALECT_MISMATCH,
               "Xe2 rejects e4m3fnuz");
    check_true(ikc_num_validate_backend_dtype(IKC_NUM_BACKEND_CDNA3, IKC_NUM_DTYPE_FP8_E4M3FNUZ) == IKC_NUM_OK,
               "CDNA3 accepts e4m3fnuz");
    check_true(ikc_num_validate_backend_dtype(IKC_NUM_BACKEND_CDNA3, IKC_NUM_DTYPE_FP8_E4M3FN) ==
               IKC_NUM_ERR_DIALECT_MISMATCH,
               "CDNA3 rejects e4m3fn");

    /* Xe2 GRF / WG launch guards. */
    check_true(ikc_num_check_xe2_launch(256u, 16u, 512u) == IKC_NUM_OK, "grf256 simd16 wg512 OK");
    check_true(ikc_num_check_xe2_launch(256u, 16u, 1024u) == IKC_NUM_ERR_XE2_GRF256_WG512,
               "grf256 simd16 wg1024 rejected (0x78000013)");
    check_true(ikc_num_check_xe2_launch(256u, 0u, 513u) == IKC_NUM_ERR_XE2_GRF256_WG512,
               "grf256 unknown simd wg513 rejected");
    check_true(ikc_num_check_xe2_launch(128u, 16u, 1024u) == IKC_NUM_OK, "grf128 simd16 wg1024 OK");
    check_true(ikc_num_check_xe2_launch(128u, 16u, 1025u) == IKC_NUM_ERR_XE2_GRF128_WG1024,
               "grf128 simd16 wg1025 rejected");
    check_true(ikc_num_check_xe2_launch(256u, 16u, 0u) == IKC_NUM_ERR_INVALID_ARG, "wg0 rejected");
}

static void test_tf32_ftz_bf16_and_dual_chain(void) {
    uint32_t out_bits = 0u;
    bool clamped = false;
    float cancel_vec[4];
    ikc_num_dual_chain_report_t dc_rep;

    /* TF32-RZ low-13-bit truncation & NaN->Inf mutation. */
    check_true(ikc_num_tf32_rz_classify(0x7F800001u, &out_bits) == IKC_TF32_NAN_MUTATED_INF &&
               out_bits == 0x7F800000u,
               "TF32 RZ mutates low-13-bit NaN 0x7F800001 -> +Inf");
    check_true(ikc_num_tf32_rz_classify(0xFF801FFFu, &out_bits) == IKC_TF32_NAN_MUTATED_INF &&
               out_bits == 0xFF800000u,
               "TF32 RZ mutates negative low-13-bit NaN 0xFF801FFF -> -Inf");
    check_true(ikc_num_tf32_rz_classify(0x7FC01234u, &out_bits) == IKC_TF32_NAN_PRESERVED &&
               out_bits == 0x7FC00000u,
               "TF32 RZ preserves IKC poison NaN 0x7FC01234 -> 0x7FC00000");
    check_true(ikc_num_tf32_rz_classify(0x00000001u, &out_bits) == IKC_TF32_SUBNORMAL_FTZ &&
               out_bits == 0x00000000u,
               "TF32 classifies subnormal as FTZ");
    check_true(ikc_num_tf32_rz_classify(0x7F800000u, &out_bits) == IKC_TF32_INF,
               "TF32 classifies +Inf");
    check_true(ikc_num_tf32_rz_classify(0x3F800000u, &out_bits) == IKC_TF32_NORMAL &&
               out_bits == 0x3F800000u,
               "TF32 preserves 1.0f");
    check_true(ikc_num_tf32_rz_classify(0x80000000u, &out_bits) == IKC_TF32_ZERO,
               "TF32 classifies -0.0f");

    /* BF16 range-clamp flag for sm_75 (|x| > 32768.0f). */
    (void)ikc_num_f32_to_bf16_rne(32768.0f, &clamped);
    check_true(!clamped, "BF16 32768.0 does not exceed safe threshold");
    (void)ikc_num_f32_to_bf16_rne(32769.0f, &clamped);
    check_true(clamped, "BF16 32769.0 triggers sm_75 FP32 promote flag");
    (void)ikc_num_f32_to_bf16_rne(-65504.0f, &clamped);
    check_true(clamped, "BF16 -65504.0 triggers sm_75 FP32 promote flag");

    /* FTZ canaries. */
    check_true(ikc_num_probe_host_ftz_f32() == IKC_NUM_OK, "host CPU preserves binary32 subnormal");
    check_true(ikc_num_check_ftz_canary_f32(0x00000000u) == IKC_NUM_ERR_FTZ_DETECTED,
               "FTZ canary catches +0.0 flush");
    check_true(ikc_num_check_ftz_canary_f32(0x80000000u) == IKC_NUM_ERR_FTZ_DETECTED,
               "FTZ canary catches -0.0 flush");
    check_true(ikc_num_check_ftz_canary_fp16_subnorm(0x0200u) == IKC_NUM_OK,
               "FP16 subnorm +0.5*2^-14 preserved");
    check_true(ikc_num_check_ftz_canary_fp16_subnorm(0x0000u) == IKC_NUM_ERR_FTZ_DETECTED,
               "FP16 subnorm canary catches flush to 0");

    /* Dual-chain vs sequential ordering divergence probe. */
    cancel_vec[0] =  1.0e8f;
    cancel_vec[1] =  1.0f;
    cancel_vec[2] = -1.0e8f;
    cancel_vec[3] =  2.0f;
    check_true(ikc_num_dual_chain_probe(cancel_vec, &dc_rep) == IKC_NUM_OK, "dual-chain probe OK");
    check_true(dc_rep.orders_differ == 1u, "dual-chain differs from sequential FP32");
    check_true(ikc_num_bits_to_f32(dc_rep.sequential_bits) == 2.0f, "sequential loses 1.0f -> 2.0f");
    check_true(ikc_num_bits_to_f32(dc_rep.dual_chain_bits) == 3.0f, "even/odd chain preserves 3.0f");
    check_true(dc_rep.golden_f64 == 3.0, "FP64 golden is 3.0");
}

int main(void) {
    test_fp8_exhaustive();
    test_mxfp4_and_nvfp4();
    test_tags_descriptors_and_xe2_launch();
    test_tf32_ftz_bf16_and_dual_chain();

    printf("[ikc_numerics_canary] checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
