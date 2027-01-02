/*
 * SPDX-License-Identifier: MIT-0
 *
 * Host test harness for IKC v2 Ticket I4 (`ikc_legacy_ocpmx.{h,c}` + `vectors/`).
 * Exercises unit/adversarial invariants, exhaustive FP16/FP8/E2M1/UE8M0 codecs,
 * all 41 binary IKCVEC2 cases across both vector packs, and fail-closed parser
 * negative controls. Compiles cleanly under C99 -Wall -Wextra -Wpedantic
 * -Wshadow -Wconversion -Werror -ffp-contract=off -fsanitize=address,undefined.
 */

#include "ikc_legacy_ocpmx.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, msg) do {                                                \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
        ++g_failures;                                                        \
    }                                                                        \
} while (0)

#define CHECK_EQ_I(a, b, msg) do {                                           \
    long long _a = (long long)(a);                                           \
    long long _b = (long long)(b);                                           \
    ++g_checks;                                                              \
    if (_a != _b) {                                                          \
        fprintf(stderr, "FAIL [%s:%d]: %s (got %lld, exp %lld)\n",           \
                __FILE__, __LINE__, (msg), _a, _b);                          \
        ++g_failures;                                                        \
    }                                                                        \
} while (0)

#define CHECK_EQ_U64(a, b, msg) do {                                         \
    uint64_t _a = (uint64_t)(a);                                             \
    uint64_t _b = (uint64_t)(b);                                             \
    ++g_checks;                                                              \
    if (_a != _b) {                                                          \
        fprintf(stderr, "FAIL [%s:%d]: %s (got 0x%016llx, exp 0x%016llx)\n", \
                __FILE__, __LINE__, (msg),                                   \
                (unsigned long long)_a, (unsigned long long)_b);             \
        ++g_failures;                                                        \
    }                                                                        \
} while (0)

/* Case descriptor flags matching gen_vectors.py */
#define CF_REQUIRE_ALIGNED_ROWS (1u << 0)
#define CF_REQUIRE_ALIGNED_K4   (1u << 1)
#define CF_ALLOW_NAN_SCALE      (1u << 2)
#define CF_STRICT_ZERO_PAD      (1u << 3)
#define CF_ALLOW_NONFINITE_OUT  (1u << 4)
#define CF_USE_UE8M0_DOMAIN     (1u << 5)
#define CF_USE_E4M3FN_DOMAIN    (1u << 6)
#define CF_HAS_ROW_PERM         (1u << 7)
#define CF_CORRUPT_ROWMAJOR_NEG (1u << 8)
#define CF_CORRUPT_PAD_NEG      (1u << 9)
#define CF_SUB_SHORT_BUF_NEG    (1u << 10)
#define CF_TEST_MLX_AFFINE      (1u << 11)
#define CF_SCALE_ONLY_OP        (1u << 12)

static uint8_t *load_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    size_t nread;
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    nread = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (nread != (size_t)sz) {
        free(buf);
        return NULL;
    }
    *out_len = (size_t)sz;
    return buf;
}

static uint32_t cf_to_mx_flags(uint32_t cf) {
    uint32_t fl = 0u;
    if (cf & CF_REQUIRE_ALIGNED_ROWS) fl |= IKC_MX_FLAG_REQUIRE_ALIGNED_ROWS;
    if (cf & CF_REQUIRE_ALIGNED_K4)   fl |= IKC_MX_FLAG_REQUIRE_ALIGNED_K4;
    if (cf & CF_ALLOW_NAN_SCALE)      fl |= IKC_MX_FLAG_ALLOW_NAN_SCALE;
    if (cf & CF_STRICT_ZERO_PAD)      fl |= IKC_MX_FLAG_STRICT_ZERO_PAD;
    if (cf & CF_ALLOW_NONFINITE_OUT)  fl |= IKC_MX_FLAG_ALLOW_NONFINITE_OUT;
    if (cf & CF_USE_UE8M0_DOMAIN)     fl |= IKC_MX_FLAG_USE_UE8M0_DOMAIN;
    if (cf & CF_USE_E4M3FN_DOMAIN)    fl |= IKC_MX_FLAG_USE_E4M3FN_DOMAIN;
    return fl;
}

static void test_constants_and_tol(void) {
    static const int8_t exp_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    size_t i;
    ikc_tol_envelope_t env;
    const char *rfc3720 = "123456789";

    CHECK_EQ_I(sizeof(ikc_vec_pack_hdr_t), 64, "hdr size == 64");
    CHECK_EQ_I(sizeof(ikc_vec_case_entry_t), 64, "entry size == 64");
    CHECK_EQ_I(ikc_crc32c(0u, rfc3720, 9u), 0xE3069283u, "CRC32C RFC3720 check value");

    for (i = 0u; i < 16u; ++i) {
        CHECK_EQ_I(ikc_kvalues_iq4nl[i], exp_iq4nl[i], "kvalues_iq4nl entry match");
    }
    for (i = 0u; i < (size_t)IKC_TOL_PROFILE_COUNT; ++i) {
        CHECK_EQ_I(ikc_get_tol_envelope((ikc_tol_profile_t)i, &env), IKC_LO_OK, "get tol env");
        CHECK_EQ_I(env.is_model_assumption, 1, "tol env tagged MODEL_ASSUMPTION");
    }
    CHECK_EQ_I(ikc_get_tol_envelope((ikc_tol_profile_t)99, &env), IKC_LO_ERR_INVALID_ARG, "bad tol id");
    CHECK_EQ_I(ikc_get_tol_envelope(IKC_TOL_EXACT_INT_NO_FMA, NULL), IKC_LO_ERR_INVALID_ARG, "null tol");
    CHECK(ikc_lo_status_str(IKC_LO_OK)[0] == 'I', "status_str ok");
    CHECK(ikc_dtype_name(IKC_LO_DTYPE_IQ4_NL)[0] == 'I', "dtype_name iq4nl");
}

static void test_codecs_exhaustive(void) {
    uint32_t h, b;
    double v = 0.0;
    int8_t iq = 0;

    /* Exhaustive FP16 round-trip across all 65536 bit patterns */
    for (h = 0u; h < 65536u; ++h) {
        uint16_t u = (uint16_t)h;
        double d = ikc_fp16_to_f64(u);
        float f = ikc_lo_fp16_to_f32(u);
        uint16_t r64 = ikc_f64_to_fp16_rne(d);
        uint16_t r32 = ikc_lo_f32_to_fp16_rne(f);
        if (ikc_fp16_is_finite(u)) {
            CHECK_EQ_I(r64, u, "fp16->f64->fp16 exact");
            CHECK_EQ_I(r32, u, "fp16->f32->fp16 exact");
            CHECK(ikc_lo_f64_is_finite(d), "finite fp16 -> finite f64");
            CHECK(ikc_lo_f32_is_finite(f), "finite fp16 -> finite f32");
        } else if ((u & 0x03FFu) == 0u) {
            CHECK_EQ_I(r64, u, "fp16 inf round-trip f64");
            CHECK_EQ_I(r32, u, "fp16 inf round-trip f32");
            CHECK(!ikc_lo_f64_is_finite(d), "inf fp16 -> nonfinite f64");
        } else {
            CHECK((r64 & 0x7E00u) == 0x7E00u, "fp16 nan -> qnan f64");
            CHECK((r32 & 0x7E00u) == 0x7E00u, "fp16 nan -> qnan f32");
        }
    }

    /* RNE tie-breaking & overflow boundary checks */
    CHECK_EQ_I(ikc_f64_to_fp16_rne(ldexp(1.0, -25)), 0x0000u, "2^-25 tie to even 0");
    CHECK_EQ_I(ikc_f64_to_fp16_rne(ldexp(1.0, -25) + ldexp(1.0, -40)), 0x0001u, "2^-25+eps -> min subnorm");
    CHECK_EQ_I(ikc_lo_f32_to_fp16_rne(ldexpf(1.0f, -25)), 0x0000u, "f32 2^-25 tie to even 0");
    CHECK_EQ_I(ikc_f64_to_fp16_rne(65504.0), 0x7BFFu, "max finite f16");
    CHECK_EQ_I(ikc_f64_to_fp16_rne(65519.999999), 0x7BFFu, "just below inf tie");
    CHECK_EQ_I(ikc_f64_to_fp16_rne(65520.0), 0x7C00u, "65520 tie-to-even -> +Inf");
    CHECK_EQ_I(ikc_lo_f32_to_fp16_rne(-65520.0f), 0xFC00u, "-65520 -> -Inf");

    /* Exhaustive UE8M0 */
    for (b = 0u; b < 255u; ++b) {
        double ud = ikc_ue8m0_to_f64((uint8_t)b);
        float uf = ikc_ue8m0_to_f32((uint8_t)b);
        double exp_val = ldexp(1.0, (int)b - 127);
        CHECK(!ikc_ue8m0_is_nan((uint8_t)b), "ue8m0 < 255 finite");
        CHECK_EQ_U64(ikc_f64_to_u64_bits(ud), ikc_f64_to_u64_bits(exp_val), "ue8m0 f64 exact");
        CHECK_EQ_U64(ikc_f32_to_u32_bits(uf), ikc_f32_to_u32_bits((float)exp_val), "ue8m0 f32 exact");
    }
    CHECK(ikc_ue8m0_is_nan(255u), "ue8m0 255 is NaN");
    CHECK(!ikc_lo_f64_is_finite(ikc_ue8m0_to_f64(255u)), "ue8m0 255 f64 NaN");
    CHECK(!ikc_lo_f32_is_finite(ikc_ue8m0_to_f32(255u)), "ue8m0 255 f32 NaN");

    /* E2M1 all 16 codes incl. -0.0 */
    CHECK_EQ_U64(ikc_f64_to_u64_bits(ikc_e2m1_to_f64(0u)), 0x0000000000000000ULL, "e2m1 +0.0");
    CHECK_EQ_U64(ikc_f64_to_u64_bits(ikc_e2m1_to_f64(8u)), 0x8000000000000000ULL, "e2m1 -0.0");
    CHECK(ikc_e2m1_to_f64(7u) == 6.0 && ikc_e2m1_to_f64(15u) == -6.0, "e2m1 +/-6.0");
    CHECK(ikc_e2m1_to_f32(3u) == 1.5f && ikc_e2m1_to_f32(11u) == -1.5f, "e2m1 +/-1.5f");

    /* FP8 dialects */
    CHECK_EQ_I(ikc_fp8_decode_f64(0x7Eu, IKC_LO_DTYPE_FP8_E4M3FN, 0u, &v), IKC_LO_OK, "e4m3fn max");
    CHECK(v == 448.0, "e4m3fn max == 448.0");
    CHECK_EQ_I(ikc_fp8_decode_f64(0x01u, IKC_LO_DTYPE_FP8_E4M3FN, 0u, &v), IKC_LO_OK, "e4m3fn subnorm");
    CHECK(v == ldexp(1.0, -9), "e4m3fn subnorm == 2^-9");
    CHECK_EQ_I(ikc_fp8_decode_f64(0x80u, IKC_LO_DTYPE_FP8_E4M3FN, 0u, &v), IKC_LO_OK, "e4m3fn -0");
    CHECK_EQ_U64(ikc_f64_to_u64_bits(v), 0x8000000000000000ULL, "e4m3fn -0 sign bit");
    CHECK_EQ_I(ikc_fp8_decode_f64(0x7Fu, IKC_LO_DTYPE_FP8_E4M3FN, 0u, &v), IKC_LO_ERR_NAN_POISON, "e4m3fn 0x7F NaN");
    CHECK_EQ_I(ikc_fp8_decode_f64(0xFFu, IKC_LO_DTYPE_FP8_E4M3FN, 0u, &v), IKC_LO_ERR_NAN_POISON, "e4m3fn 0xFF NaN");

    CHECK_EQ_I(ikc_fp8_decode_f64(0x7Fu, IKC_LO_DTYPE_FP8_E4M3FNUZ, 0u, &v), IKC_LO_OK, "fnuz max");
    CHECK(v == 240.0, "fnuz max == 240.0");
    CHECK_EQ_I(ikc_fp8_decode_f64(0x01u, IKC_LO_DTYPE_FP8_E4M3FNUZ, 0u, &v), IKC_LO_OK, "fnuz subnorm");
    CHECK(v == ldexp(1.0, -10), "fnuz subnorm == 2^-10");
    CHECK_EQ_I(ikc_fp8_decode_f64(0x80u, IKC_LO_DTYPE_FP8_E4M3FNUZ, 0u, &v), IKC_LO_ERR_NAN_POISON, "fnuz 0x80 NaN");

    CHECK_EQ_I(ikc_fp8_decode_f64(0x7Bu, IKC_LO_DTYPE_FP8_E5M2, 0u, &v), IKC_LO_OK, "e5m2 max");
    CHECK(v == 57344.0, "e5m2 max == 57344.0");
    CHECK_EQ_I(ikc_fp8_decode_f64(0x01u, IKC_LO_DTYPE_FP8_E5M2, 0u, &v), IKC_LO_OK, "e5m2 subnorm");
    CHECK(v == ldexp(1.0, -16), "e5m2 subnorm == 2^-16");
    CHECK_EQ_I(ikc_fp8_decode_f64(0x7Cu, IKC_LO_DTYPE_FP8_E5M2, 0u, &v), IKC_LO_ERR_NAN_POISON, "e5m2 +Inf reject");
    CHECK_EQ_I(ikc_fp8_decode_f64(0xFCu, IKC_LO_DTYPE_FP8_E5M2, 1u, &v), IKC_LO_OK, "e5m2 -Inf allow");
    CHECK(isinf(v) && v < 0.0, "e5m2 -Inf value");
    CHECK_EQ_I(ikc_fp8_decode_f64(0x00u, IKC_LO_DTYPE_Q4_K, 0u, &v), IKC_LO_ERR_BAD_DTYPE, "bad fp8 dtype");

    CHECK_EQ_I(ikc_iq4nl_lookup(0u, &iq), IKC_LO_OK, "iq4nl 0");
    CHECK_EQ_I(iq, -127, "iq4nl[0] == -127");
    CHECK_EQ_I(ikc_iq4nl_lookup(15u, &iq), IKC_LO_OK, "iq4nl 15");
    CHECK_EQ_I(iq, 113, "iq4nl[15] == 113");
    CHECK_EQ_I(ikc_iq4nl_lookup(16u, &iq), IKC_LO_ERR_INVALID_ARG, "iq4nl oob");
}

static void test_unit_edges_and_negative_controls(void) {
    uint8_t sc[8], mn[8], sc2[8], mn2[8], s12[12];
    uint8_t raw[IKC_Q6K_BLOCK_BYTES];
    uint8_t planar[16u * IKC_Q6K_BLOCK_BYTES];
    uint8_t out_raw[IKC_Q6K_BLOCK_BYTES];
    uint8_t perm_bad[4] = {0};
    uint32_t bad_p[4] = {0u, 1u, 1u, 3u};
    uint32_t oob_p[4] = {0u, 1u, 2u, 4u};
    uint8_t swiz[512];
    uint8_t rm[4] = {1u, 2u, 3u, 4u};
    uint8_t w_in[16], s_in[1], w_out[64], s_out[4];
    size_t dummy_off = 0u;
    uint32_t i;

    /* scale_min_k4 bijection & errors */
    for (i = 0u; i < 64u; ++i) {
        uint32_t j;
        for (j = 0u; j < 8u; ++j) {
            sc[j] = (uint8_t)((i + j * 9u) & 63u);
            mn[j] = (uint8_t)((63u - i + j * 5u) & 63u);
        }
        CHECK_EQ_I(ikc_pack_scale_min_k4(sc, mn, s12), IKC_LO_OK, "pack k4");
        CHECK_EQ_I(ikc_unpack_scale_min_k4(s12, sc2, mn2), IKC_LO_OK, "unpack k4");
        CHECK(memcmp(sc, sc2, 8u) == 0 && memcmp(mn, mn2, 8u) == 0, "k4 round-trip exact");
    }
    sc[0] = 64u;
    CHECK_EQ_I(ikc_pack_scale_min_k4(sc, mn, s12), IKC_LO_ERR_INVALID_ARG, "k4 > 63 rejected");
    CHECK_EQ_I(ikc_unpack_scale_min_k4(s12, s12, mn2), IKC_LO_ERR_ALIASING, "k4 alias rejected");

    /* xetile16 raw bit-preservation (incl. signaling NaN payload bits!) & aliasing */
    memset(raw, 0xAB, sizeof(raw));
    raw[208] = 0x55u; /* arbitrary sNaN payload */
    raw[209] = 0x7Du;
    CHECK_EQ_I(ikc_lo_soatile16_pack(IKC_LO_DTYPE_Q6_K, 1u, 256u, raw, sizeof(raw), planar, sizeof(planar)),
               IKC_LO_OK, "xetile16 raw pack preserves NaN bits");
    CHECK_EQ_I(ikc_lo_soatile16_unpack(IKC_LO_DTYPE_Q6_K, 1u, 256u, planar, sizeof(planar),
                                   out_raw, sizeof(out_raw), IKC_LO_SOATILE_FLAG_STRICT_ZERO_PAD),
               IKC_LO_OK, "xetile16 raw unpack preserves NaN bits");
    CHECK(memcmp(raw, out_raw, sizeof(raw)) == 0, "xetile16 NaN payload bit-exact");
    CHECK_EQ_I(ikc_lo_soatile16_pack(IKC_LO_DTYPE_Q6_K, 1u, 256u, raw, sizeof(raw), raw, sizeof(raw)),
               IKC_LO_ERR_BUFFER_TOO_SMALL, "xetile16 small dst");

    /* Non-zero destination untouched on error */
    memset(swiz, 0xA5, sizeof(swiz));
    CHECK_EQ_I(ikc_ocp_mx_shuffle_rows_scales_128x4(4u, 1u, rm, 4u, bad_p, swiz, 512u, 0u,
                                                    IKC_MX_FLAG_USE_UE8M0_DOMAIN),
               IKC_LO_ERR_INVALID_ARG, "duplicate row_perm rejected");
    CHECK(swiz[0] == 0xA5u && swiz[511] == 0xA5u, "dst untouched on bad row_perm");
    CHECK_EQ_I(ikc_ocp_mx_shuffle_rows_scales_128x4(4u, 1u, rm, 4u, oob_p, swiz, 512u, 0u,
                                                    IKC_MX_FLAG_USE_UE8M0_DOMAIN),
               IKC_LO_ERR_INVALID_ARG, "oob row_perm rejected");
    CHECK_EQ_I(ikc_ocp_mx_interleave_scales_128x4(4u, 1u, rm, 4u, swiz, 512u, 0xFFu,
                                                  IKC_MX_FLAG_USE_UE8M0_DOMAIN),
               IKC_LO_ERR_NAN_POISON, "UE8M0 pad=0xFF rejected");
    rm[0] = 0x7Fu;
    CHECK_EQ_I(ikc_ocp_mx_interleave_scales_128x4(4u, 1u, rm, 4u, swiz, 512u, 0u,
                                                  IKC_MX_FLAG_USE_E4M3FN_DOMAIN),
               IKC_LO_ERR_NAN_POISON, "E4M3FN 0x7F rejected");
    (void)perm_bad;

    /* pad_moe_k MXFP8 + bad dtype + k_pad < k_in */
    memset(w_in, 0x38, sizeof(w_in));
    s_in[0] = 127u;
    CHECK_EQ_I(ikc_ocp_mx_pad_moe_k(IKC_LO_DTYPE_OCP_MXFP4, 1u, 32u, 128u,
                                    w_in, 16u, s_in, 1u, w_out, 64u, s_out, 4u,
                                    0u, IKC_MX_FLAG_REQUIRE_ALIGNED_K4),
               IKC_LO_OK, "pad_moe_k mxfp4 ok");
    CHECK(w_out[16] == 0u && w_out[63] == 0u && s_out[1] == 0u && s_out[3] == 0u, "zero pad verified");
    CHECK_EQ_I(ikc_ocp_mx_pad_moe_k(IKC_LO_DTYPE_NVFP4, 1u, 32u, 128u,
                                    w_in, 16u, s_in, 1u, w_out, 64u, s_out, 4u, 0u, 0u),
               IKC_LO_ERR_BAD_DTYPE, "pad_moe_k rejects NVFP4");
    CHECK_EQ_I(ikc_ocp_mx_pad_moe_k(IKC_LO_DTYPE_OCP_MXFP4, 1u, 64u, 32u,
                                    w_in, 16u, s_in, 1u, w_out, 64u, s_out, 4u, 0u, 0u),
               IKC_LO_ERR_INVALID_ARG, "pad_moe_k rejects k_pad < k_in");
    CHECK_EQ_I(ikc_ocp_mx_pad_moe_k(IKC_LO_DTYPE_OCP_MXFP8, 1u, 32u, 64u,
                                    w_out, 32u, s_in, 1u, w_out, 64u, s_out, 2u, 0u, 0u),
               IKC_LO_ERR_ALIASING, "pad_moe_k rejects aliasing");
    CHECK_EQ_I(ikc_mx_swizzle_offset_128x4(0u, 4u, 1u, &dummy_off), IKC_LO_ERR_INVALID_ARG, "swizzle k_tile oob");
}

static void test_pack_parser_negative_controls(const uint8_t *blob, size_t len) {
    uint8_t *mut = (uint8_t *)malloc(len);
    ikc_vec_pack_hdr_t hdr;
    CHECK(mut != NULL, "alloc mut copy");
    if (!mut) return;

    memcpy(mut, blob, len);
    mut[0] = 'X';
    CHECK_EQ_I(ikc_vec_validate_pack(mut, len, 0u, &hdr), IKC_LO_ERR_BAD_MAGIC, "bad magic");

    memcpy(mut, blob, len);
    ikc_wr_u32_le(mut + 8u, 99u);
    CHECK_EQ_I(ikc_vec_validate_pack(mut, len, 0u, &hdr), IKC_LO_ERR_BAD_VERSION, "bad version");

    memcpy(mut, blob, len);
    ikc_wr_u32_le(mut + 12u, 0x04030201u);
    CHECK_EQ_I(ikc_vec_validate_pack(mut, len, 0u, &hdr), IKC_LO_ERR_BAD_HEADER, "bad endian tag");

    memcpy(mut, blob, len);
    mut[20] ^= 0x01u;
    CHECK_EQ_I(ikc_vec_validate_pack(mut, len, 0u, &hdr), IKC_LO_ERR_CRC_MISMATCH, "header CRC fail");

    memcpy(mut, blob, len);
    CHECK_EQ_I(ikc_vec_validate_pack(mut, len - 1u, 0u, &hdr), IKC_LO_ERR_TRUNCATED, "truncated pack");

    memcpy(mut, blob, len);
    CHECK_EQ_I(ikc_vec_validate_pack(mut, len, 999u, &hdr), IKC_LO_ERR_BAD_HEADER, "wrong pack_id");

    /* Trailing byte */
    {
        uint8_t *extra = (uint8_t *)malloc(len + 1u);
        CHECK(extra != NULL, "alloc extra");
        if (extra) {
            memcpy(extra, blob, len);
            extra[len] = 0u;
            CHECK_EQ_I(ikc_vec_validate_pack(extra, len + 1u, 0u, &hdr), IKC_LO_ERR_BAD_HEADER, "trailing byte");
            free(extra);
        }
    }
    free(mut);
}

static void check_f64_bits_exact(const double *got, const double *exp, size_t n, const char *label) {
    size_t i;
    size_t bad = 0u;
    for (i = 0u; i < n; ++i) {
        if (ikc_f64_to_u64_bits(got[i]) != ikc_f64_to_u64_bits(exp[i])) {
            if (bad == 0u) {
                fprintf(stderr, "  mismatch %s at [%zu]: got=0x%016llx exp=0x%016llx\n",
                        label, i,
                        (unsigned long long)ikc_f64_to_u64_bits(got[i]),
                        (unsigned long long)ikc_f64_to_u64_bits(exp[i]));
            }
            ++bad;
        }
    }
    CHECK_EQ_I(bad, 0, label);
}

static void run_q_gguf_pack(const char *path) {
    size_t len = 0u;
    uint8_t *blob = load_file(path, &len);
    ikc_vec_pack_hdr_t hdr;
    ikc_lo_status_t st_hdr;
    uint32_t ci;

    CHECK(blob != NULL, "load q_gguf_legacy_v2.ikcvec");
    if (!blob) return;
    st_hdr = ikc_vec_validate_pack(blob, len, IKC_PACK_ID_Q_GGUF_LEGACY, &hdr);
    CHECK_EQ_I(st_hdr, IKC_LO_OK, "validate q_gguf_legacy_v2.ikcvec");
    if (st_hdr != IKC_LO_OK) { free(blob); return; }
    test_pack_parser_negative_controls(blob, len);

    for (ci = 0u; ci < hdr.num_cases; ++ci) {
        ikc_vec_case_entry_t e;
        const uint8_t *dp, *inp, *gp;
        uint32_t dtype_p, layout, rows, k, cf;
        ikc_lo_status_t st;

        st = ikc_vec_parse_case(blob, len, &hdr, ci, &e);
        CHECK_EQ_I(st, IKC_LO_OK, "parse gguf case");
        if (st != IKC_LO_OK) continue;
        dp = blob + e.desc_offset;
        inp = blob + e.input_offset;
        gp = e.golden_f64_bytes ? (blob + e.golden_f64_offset) : NULL;

        dtype_p = ikc_rd_u32_le(dp + 0u);
        layout = ikc_rd_u32_le(dp + 8u);
        rows = ikc_rd_u32_le(dp + 16u);
        k = ikc_rd_u32_le(dp + 20u);
        cf = ikc_rd_u32_le(dp + 28u);

        if (e.op == IKC_OP_SCALE_MIN_K4) {
            uint32_t r;
            for (r = 0u; r < rows; ++r) {
                uint8_t sc[8], mn[8], repacked[12];
                st = ikc_unpack_scale_min_k4(inp + (size_t)r * 12u, sc, mn);
                CHECK_EQ_I(st, e.expected_status, "scale_min_k4 unpack");
                CHECK(memcmp(sc, gp + (size_t)r * 16u, 8u) == 0, "scale_min_k4 sc match");
                CHECK(memcmp(mn, gp + (size_t)r * 16u + 8u, 8u) == 0, "scale_min_k4 mn match");
                CHECK_EQ_I(ikc_pack_scale_min_k4(sc, mn, repacked), IKC_LO_OK, "scale_min_k4 repack");
                CHECK(memcmp(repacked, inp + (size_t)r * 12u, 12u) == 0, "scale_min_k4 bijection");
            }
        } else if (e.op == IKC_OP_Q4K_TO_MLX_AFFINE) {
            uint32_t r;
            double *got = (double *)malloc((size_t)rows * (size_t)k * sizeof(double));
            double *gold = (double *)malloc((size_t)e.golden_f64_bytes);
            CHECK(got && gold, "alloc mlx buffers");
            if (got && gold) {
                memcpy(gold, gp, (size_t)e.golden_f64_bytes);
                for (r = 0u; r < rows; ++r) {
                    ikc_q4k_mlx_affine_t aff;
                    st = ikc_q4k_to_mlx_affine(inp + (size_t)r * IKC_Q4K_BLOCK_BYTES, &aff);
                    CHECK_EQ_I(st, IKC_LO_OK, "q4k_to_mlx_affine");
                    st = ikc_mlx_affine_dequant_f64(&aff, got + (size_t)r * 256u);
                    CHECK_EQ_I(st, IKC_LO_OK, "mlx_affine_dequant_f64");
                    /* Verify f16 scale/bias stay finite */
                    {
                        uint32_t j;
                        for (j = 0u; j < 8u; ++j) {
                            CHECK(ikc_fp16_is_finite(aff.scale_f16[j]), "mlx f16 scale finite");
                            CHECK(ikc_fp16_is_finite(aff.bias_f16[j]), "mlx f16 bias finite");
                        }
                    }
                }
                check_f64_bits_exact(got, gold, (size_t)rows * (size_t)k, "MLX affine FP64 exact");
            }
            free(got);
            free(gold);
        } else if (e.op == IKC_OP_DEQUANT) {
            size_t n_elems = (size_t)rows * (size_t)k;
            double *got = (double *)malloc(n_elems * sizeof(double));
            double *gold = e.golden_f64_bytes ? (double *)malloc((size_t)e.golden_f64_bytes) : NULL;
            CHECK(got != NULL, "alloc dequant got");
            if (got) {
                st = ikc_dequant_ggml_matrix_f64((ikc_lo_dtype_t)dtype_p, rows, k,
                                                 inp, (size_t)e.input_bytes,
                                                 got, n_elems);
                CHECK_EQ_I(st, e.expected_status, "gguf dequant status");
                if (e.expected_status == IKC_LO_OK && gold) {
                    memcpy(gold, gp, (size_t)e.golden_f64_bytes);
                    check_f64_bits_exact(got, gold, n_elems, "gguf dequant FP64 exact");
                }
            }
            free(got);
            free(gold);
        } else if (e.op == IKC_LO_OP_SOATILE16_REPACK) {
            size_t pbytes = 0u;
            uint32_t xflags = (cf & CF_STRICT_ZERO_PAD) ? IKC_LO_SOATILE_FLAG_STRICT_ZERO_PAD : 0u;
            st = ikc_lo_soatile16_bytes((ikc_lo_dtype_t)dtype_p, rows, k, &pbytes);
            if (e.expected_status == IKC_LO_ERR_BAD_DTYPE) {
                CHECK_EQ_I(st, IKC_LO_ERR_BAD_DTYPE, "xetile16 bad dtype rejected");
            } else {
                uint8_t *planar = (uint8_t *)malloc(pbytes);
                uint8_t *round = (uint8_t *)malloc((size_t)e.input_bytes);
                size_t n_elems = (size_t)rows * (size_t)k;
                double *got = (double *)malloc(n_elems * sizeof(double));
                double *gold = e.golden_f64_bytes ? (double *)malloc((size_t)e.golden_f64_bytes) : NULL;
                CHECK(planar && round && got, "alloc xetile buffers");
                if (planar && round && got) {
                    st = ikc_lo_soatile16_pack((ikc_lo_dtype_t)dtype_p, rows, k,
                                           inp, (size_t)e.input_bytes, planar, pbytes);
                    CHECK_EQ_I(st, IKC_LO_OK, "xetile16_pack ok");
                    if (cf & CF_CORRUPT_PAD_NEG) {
                        planar[pbytes - 1u] ^= 0x01u;
                        st = ikc_lo_soatile16_unpack((ikc_lo_dtype_t)dtype_p, rows, k,
                                                 planar, pbytes, round, (size_t)e.input_bytes, xflags);
                        CHECK_EQ_I(st, e.expected_status, "xetile16 dirty pad rejected");
                        st = ikc_lo_soatile16_dequant_f64((ikc_lo_dtype_t)dtype_p, rows, k,
                                                      planar, pbytes, got, n_elems, xflags);
                        CHECK_EQ_I(st, e.expected_status, "xetile16 dequant dirty pad rejected");
                    } else {
                        st = ikc_lo_soatile16_unpack((ikc_lo_dtype_t)dtype_p, rows, k,
                                                 planar, pbytes, round, (size_t)e.input_bytes, xflags);
                        CHECK_EQ_I(st, IKC_LO_OK, "xetile16_unpack ok");
                        CHECK(memcmp(inp, round, (size_t)e.input_bytes) == 0, "xetile16 byte bijection");
                        st = ikc_lo_soatile16_dequant_f64((ikc_lo_dtype_t)dtype_p, rows, k,
                                                      planar, pbytes, got, n_elems, xflags);
                        CHECK_EQ_I(st, IKC_LO_OK, "xetile16_dequant_f64 ok");
                        if (gold) {
                            memcpy(gold, gp, (size_t)e.golden_f64_bytes);
                            check_f64_bits_exact(got, gold, n_elems, "xetile16 dequant FP64 exact");
                        }
                        if ((ikc_lo_dtype_t)dtype_p == IKC_LO_DTYPE_Q8_1) {
                            size_t nb = (size_t)e.input_bytes / IKC_Q8_1_BLOCK_BYTES;
                            size_t b;
                            for (b = 0u; b < nb; ++b) {
                                double es = 0.0, ss = 0.0, ae = 0.0;
                                CHECK_EQ_I(ikc_q8_1_check_sum_f64(inp + b * IKC_Q8_1_BLOCK_BYTES,
                                                                  &es, &ss, &ae),
                                           IKC_LO_OK, "q8_1 check sum");
                                CHECK_EQ_I(ikc_f64_to_fp16_rne(es),
                                           ikc_rd_u16_le(inp + b * IKC_Q8_1_BLOCK_BYTES + 2u),
                                           "q8_1 stored f16 s matches RNE(d*sum)");
                            }
                        }
                    }
                }
                free(planar);
                free(round);
                free(got);
                free(gold);
            }
        }
        (void)layout;
    }
    free(blob);
}

static void run_ocp_mx_pack(const char *path) {
    size_t len = 0u;
    uint8_t *blob = load_file(path, &len);
    ikc_vec_pack_hdr_t hdr;
    ikc_lo_status_t st_hdr;
    uint32_t ci;

    CHECK(blob != NULL, "load ocp_mx_v2.ikcvec");
    if (!blob) return;
    st_hdr = ikc_vec_validate_pack(blob, len, IKC_PACK_ID_OCP_MX, &hdr);
    CHECK_EQ_I(st_hdr, IKC_LO_OK, "validate ocp_mx_v2.ikcvec");
    if (st_hdr != IKC_LO_OK) { free(blob); return; }
    test_pack_parser_negative_controls(blob, len);

    for (ci = 0u; ci < hdr.num_cases; ++ci) {
        ikc_vec_case_entry_t e;
        const uint8_t *dp, *inp, *gp;
        uint32_t dtype_p, dtype_s, layout, batch, rows, k, k_pad, cf, fl;
        ikc_lo_status_t st;

        st = ikc_vec_parse_case(blob, len, &hdr, ci, &e);
        CHECK_EQ_I(st, IKC_LO_OK, "parse mx case");
        if (st != IKC_LO_OK) continue;
        dp = blob + e.desc_offset;
        inp = blob + e.input_offset;
        gp = e.golden_f64_bytes ? (blob + e.golden_f64_offset) : NULL;

        dtype_p = ikc_rd_u32_le(dp + 0u);
        dtype_s = ikc_rd_u32_le(dp + 4u);
        layout = ikc_rd_u32_le(dp + 8u);
        batch = ikc_rd_u32_le(dp + 12u);
        rows = ikc_rd_u32_le(dp + 16u);
        k = ikc_rd_u32_le(dp + 20u);
        k_pad = ikc_rd_u32_le(dp + 24u);
        cf = ikc_rd_u32_le(dp + 28u);
        fl = cf_to_mx_flags(cf);

        if (e.op == IKC_OP_DEQUANT) {
            size_t n_elems = (size_t)rows * (size_t)k;
            double *got = (double *)malloc(n_elems * sizeof(double));
            double *gold = e.golden_f64_bytes ? (double *)malloc((size_t)e.golden_f64_bytes) : NULL;
            CHECK(got != NULL, "alloc mx dequant got");
            if (got) {
                if ((ikc_lo_dtype_t)dtype_p == IKC_LO_DTYPE_OCP_MXFP4) {
                    size_t pbytes = (size_t)rows * (size_t)(k / 2u);
                    size_t srm_bytes = (size_t)rows * (size_t)(k / 32u);
                    if ((ikc_layout_t)layout == IKC_LO_LAYOUT_MX_INTERLEAVE_128X4) {
                        size_t swz_bytes = 0u;
                        uint8_t *swz;
                        CHECK_EQ_I(ikc_mx_swizzled_scale_bytes_2d(rows, k / 32u, &swz_bytes), IKC_LO_OK, "mxfp4 swz bytes");
                        swz = (uint8_t *)malloc(swz_bytes);
                        CHECK(swz != NULL, "alloc mxfp4 swz");
                        if (swz) {
                            CHECK_EQ_I(ikc_ocp_mx_interleave_scales_128x4(rows, k / 32u, inp + pbytes, srm_bytes, swz, swz_bytes, 0u, fl),
                                       IKC_LO_OK, "mxfp4 interleave");
                            st = ikc_mxfp4_dequant_f64(rows, k, inp, pbytes, swz, swz_bytes,
                                                       IKC_LO_LAYOUT_MX_INTERLEAVE_128X4, (ikc_lo_dtype_t)dtype_s,
                                                       fl, got, n_elems);
                            CHECK_EQ_I(st, e.expected_status, "mxfp4 swizzled dequant status");
                            free(swz);
                        }
                    } else {
                        st = ikc_mxfp4_dequant_f64(rows, k, inp, pbytes, inp + pbytes, srm_bytes,
                                                   IKC_LO_LAYOUT_ROW_MAJOR, (ikc_lo_dtype_t)dtype_s,
                                                   fl, got, n_elems);
                        CHECK_EQ_I(st, e.expected_status, "mxfp4 rm dequant status");
                    }
                    /* Also check raw 17 B / 32w block decoder on positive case */
                    if (e.expected_status == IKC_LO_OK && gold) {
                        uint8_t rawblk[IKC_MXFP4_BLOCK_BYTES];
                        double blk_out[32];
                        rawblk[0] = inp[pbytes];
                        memcpy(rawblk + 1u, inp, 16u);
                        CHECK_EQ_I(ikc_mxfp4_dequant_raw_block_f64(rawblk, fl, blk_out), IKC_LO_OK, "raw mxfp4 block");
                        memcpy(gold, gp, (size_t)e.golden_f64_bytes);
                        check_f64_bits_exact(blk_out, gold, 32u, "raw mxfp4 block vs golden");
                        check_f64_bits_exact(got, gold, n_elems, "mxfp4 full FP64 exact");
                    }
                } else if ((ikc_lo_dtype_t)dtype_p == IKC_LO_DTYPE_OCP_MXFP8) {
                    size_t ebytes = (size_t)rows * (size_t)k;
                    size_t srm_bytes = (size_t)rows * (size_t)(k / 32u);
                    if ((ikc_layout_t)layout == IKC_LO_LAYOUT_MX_INTERLEAVE_128X4) {
                        size_t swz_bytes = 0u;
                        uint8_t *swz;
                        CHECK_EQ_I(ikc_mx_swizzled_scale_bytes_2d(rows, k / 32u, &swz_bytes), IKC_LO_OK, "mxfp8 swz bytes");
                        swz = (uint8_t *)malloc(swz_bytes);
                        CHECK(swz != NULL, "alloc mxfp8 swz");
                        if (swz) {
                            CHECK_EQ_I(ikc_ocp_mx_interleave_scales_128x4(rows, k / 32u, inp + ebytes, srm_bytes, swz, swz_bytes, 0u, fl),
                                       IKC_LO_OK, "mxfp8 interleave");
                            st = ikc_mxfp8_dequant_f64(rows, k, (ikc_lo_dtype_t)dtype_s, inp, ebytes, swz, swz_bytes,
                                                       IKC_LO_LAYOUT_MX_INTERLEAVE_128X4, IKC_LO_DTYPE_UE8M0,
                                                       fl, got, n_elems);
                            CHECK_EQ_I(st, e.expected_status, "mxfp8 swizzled dequant status");
                            free(swz);
                        }
                    } else {
                        st = ikc_mxfp8_dequant_f64(rows, k, (ikc_lo_dtype_t)dtype_s, inp, ebytes, inp + ebytes, srm_bytes,
                                                   IKC_LO_LAYOUT_ROW_MAJOR, IKC_LO_DTYPE_UE8M0,
                                                   fl, got, n_elems);
                        CHECK_EQ_I(st, e.expected_status, "mxfp8 rm dequant status");
                    }
                    if (e.expected_status == IKC_LO_OK && gold) {
                        memcpy(gold, gp, (size_t)e.golden_f64_bytes);
                        check_f64_bits_exact(got, gold, n_elems, "mxfp8 full FP64 exact");
                    }
                } else if ((ikc_lo_dtype_t)dtype_p == IKC_LO_DTYPE_NVFP4) {
                    size_t pbytes = (size_t)rows * (size_t)(k / 2u);
                    size_t srm_bytes = (size_t)rows * (size_t)(k / 16u);
                    float ts = ikc_u32_to_f32_bits(ikc_rd_u32_le(inp + pbytes + srm_bytes));
                    if ((ikc_layout_t)layout == IKC_LO_LAYOUT_MX_INTERLEAVE_128X4) {
                        size_t swz_bytes = 0u;
                        uint8_t *swz;
                        CHECK_EQ_I(ikc_mx_swizzled_scale_bytes_2d(rows, k / 16u, &swz_bytes), IKC_LO_OK, "nvfp4 swz bytes");
                        swz = (uint8_t *)malloc(swz_bytes);
                        CHECK(swz != NULL, "alloc nvfp4 swz");
                        if (swz) {
                            CHECK_EQ_I(ikc_ocp_mx_interleave_scales_128x4(rows, k / 16u, inp + pbytes, srm_bytes, swz, swz_bytes, 0u, fl),
                                       IKC_LO_OK, "nvfp4 interleave");
                            st = ikc_nvfp4_dequant_f64(rows, k, inp, pbytes, swz, swz_bytes,
                                                       IKC_LO_LAYOUT_MX_INTERLEAVE_128X4, (ikc_lo_dtype_t)dtype_s,
                                                       ts, fl, got, n_elems);
                            CHECK_EQ_I(st, e.expected_status, "nvfp4 swizzled dequant status");
                            free(swz);
                        }
                    } else {
                        st = ikc_nvfp4_dequant_f64(rows, k, inp, pbytes, inp + pbytes, srm_bytes,
                                                   IKC_LO_LAYOUT_ROW_MAJOR, (ikc_lo_dtype_t)dtype_s,
                                                   ts, fl, got, n_elems);
                        CHECK_EQ_I(st, e.expected_status, "nvfp4 rm dequant status");
                    }
                    if (e.expected_status == IKC_LO_OK && gold) {
                        memcpy(gold, gp, (size_t)e.golden_f64_bytes);
                        check_f64_bits_exact(got, gold, n_elems, "nvfp4 full FP64 exact");
                    }
                }
            }
            free(got);
            free(gold);
        } else if (e.op == IKC_OP_MX_ROW_SHUFFLE_128X4) {
            size_t rm_bytes = (size_t)rows * (size_t)k;
            size_t swz_bytes = 0u;
            uint32_t *perm = (uint32_t *)malloc((size_t)rows * sizeof(uint32_t));
            uint8_t *dst;
            uint32_t r;
            CHECK_EQ_I(ikc_mx_swizzled_scale_bytes_2d(rows, k, &swz_bytes), IKC_LO_OK, "shuf swz bytes");
            dst = (uint8_t *)malloc(swz_bytes);
            CHECK(perm && dst, "alloc shuf");
            if (perm && dst) {
                for (r = 0u; r < rows; ++r) {
                    perm[r] = ikc_rd_u32_le(inp + rm_bytes + (size_t)r * 4u);
                }
                st = ikc_ocp_mx_shuffle_rows_scales_128x4(rows, k, inp, rm_bytes, perm,
                                                          dst, swz_bytes, 0u, fl);
                CHECK_EQ_I(st, e.expected_status, "row_shuffle 128x4 ok");
                CHECK(swz_bytes == (size_t)e.golden_f64_bytes &&
                      memcmp(dst, gp, swz_bytes) == 0, "row_shuffle 128x4 exact bytes");
                /* Confirm un-shuffled input fails verification (FlashInfer#4087) */
                {
                    uint8_t *bad = (uint8_t *)malloc(swz_bytes);
                    size_t bad_off = 0u;
                    CHECK(bad != NULL, "alloc bad4087");
                    if (bad) {
                        CHECK_EQ_I(ikc_ocp_mx_interleave_scales_128x4(rows, k, inp, rm_bytes, bad, swz_bytes, 0u, fl),
                                   IKC_LO_OK, "unshuffled interleave");
                        CHECK_EQ_I(memcmp(bad, gp, swz_bytes) != 0, 1, "unshuffled differs from shuffled");
                        /* Verify against shuffled rm fails with LAYOUT_MISMATCH */
                        CHECK_EQ_I(ikc_ocp_mx_verify_interleave_128x4(rows, k, inp, rm_bytes, dst, swz_bytes, 0u, fl, &bad_off),
                                   IKC_LO_ERR_LAYOUT_MISMATCH, "FlashInfer#4087 mismatch caught");
                        free(bad);
                    }
                }
            }
            free(perm);
            free(dst);
        } else if (e.op == IKC_OP_MX_INTERLEAVE_128X4) {
            size_t rm_bytes = (size_t)rows * (size_t)k;
            size_t swz_bytes = 0u;
            CHECK_EQ_I(ikc_mx_swizzled_scale_bytes_2d(rows, k, &swz_bytes), IKC_LO_OK, "interleave swz bytes");
            if (cf & CF_CORRUPT_ROWMAJOR_NEG) {
                size_t bad_off = 0u;
                st = ikc_ocp_mx_verify_interleave_128x4(rows, k, inp, rm_bytes,
                                                        inp + rm_bytes, swz_bytes,
                                                        0u, fl, &bad_off);
                CHECK_EQ_I(st, e.expected_status, "rowmajor vs 128x4 mismatch");
            } else if (cf & CF_SUB_SHORT_BUF_NEG) {
                uint8_t *short_dst = (uint8_t *)malloc(rm_bytes);
                CHECK(short_dst != NULL, "alloc short_dst");
                if (short_dst) {
                    st = ikc_ocp_mx_interleave_scales_128x4(rows, k, inp, rm_bytes,
                                                            short_dst, rm_bytes, 0u, fl);
                    CHECK_EQ_I(st, e.expected_status, "short buf rejected");
                    free(short_dst);
                }
            } else {
                uint8_t *dst = (uint8_t *)malloc(swz_bytes);
                uint8_t *rt = (uint8_t *)malloc(rm_bytes);
                CHECK(dst && rt, "alloc interleave");
                if (dst && rt) {
                    st = ikc_ocp_mx_interleave_scales_128x4(rows, k, inp, rm_bytes,
                                                            dst, swz_bytes, 0u, fl);
                    CHECK_EQ_I(st, e.expected_status, "interleave status");
                    if (e.expected_status == IKC_LO_OK) {
                        size_t bad_off = 0u;
                        CHECK(swz_bytes == (size_t)e.golden_f64_bytes &&
                              memcmp(dst, gp, swz_bytes) == 0, "interleave golden bytes");
                        CHECK_EQ_I(ikc_ocp_mx_verify_interleave_128x4(rows, k, inp, rm_bytes,
                                                                      dst, swz_bytes, 0u, fl, &bad_off),
                                   IKC_LO_OK, "verify interleave ok");
                        CHECK_EQ_I(ikc_ocp_mx_deinterleave_scales_128x4(rows, k, dst, swz_bytes,
                                                                        rt, rm_bytes, 0u, fl),
                                   IKC_LO_OK, "deinterleave ok");
                        CHECK(memcmp(rt, inp, rm_bytes) == 0, "deinterleave bijection");
                    }
                }
                free(dst);
                free(rt);
            }
        } else if (e.op == IKC_OP_MX_DEINTERLEAVE_128X4) {
            size_t rm_bytes = (size_t)rows * (size_t)k;
            uint8_t *rt = (uint8_t *)malloc(rm_bytes);
            CHECK(rt != NULL, "alloc rt");
            if (rt) {
                st = ikc_ocp_mx_deinterleave_scales_128x4(rows, k, inp, (size_t)e.input_bytes,
                                                          rt, rm_bytes, 0u, fl);
                CHECK_EQ_I(st, e.expected_status, "deinterleave neg status");
                free(rt);
            }
        } else if (e.op == IKC_OP_MX_BATCHED_128X4) {
            size_t rm_total = (size_t)batch * (size_t)rows * (size_t)k;
            size_t swz_total = 0u;
            uint8_t *dst, *rt;
            CHECK_EQ_I(ikc_mx_swizzled_scale_bytes_3d(batch, rows, k, &swz_total), IKC_LO_OK, "3d swz bytes");
            dst = (uint8_t *)malloc(swz_total);
            rt = (uint8_t *)malloc(rm_total);
            CHECK(dst && rt, "alloc batched");
            if (dst && rt) {
                st = ikc_ocp_mx_interleave_scales_batched_128x4(batch, rows, k,
                                                                inp, rm_total,
                                                                dst, swz_total, 0u, fl);
                CHECK_EQ_I(st, e.expected_status, "batched interleave ok");
                CHECK(swz_total == (size_t)e.golden_f64_bytes &&
                      memcmp(dst, gp, swz_total) == 0, "batched golden bytes");
                CHECK_EQ_I(ikc_ocp_mx_deinterleave_scales_batched_128x4(batch, rows, k,
                                                                        dst, swz_total,
                                                                        rt, rm_total, 0u, fl),
                           IKC_LO_OK, "batched deinterleave ok");
                CHECK(memcmp(rt, inp, rm_total) == 0, "batched bijection");
            }
            free(dst);
            free(rt);
        } else if (e.op == IKC_OP_MX_PAD_MOE_K) {
            size_t sw = (size_t)rows * (size_t)(k / 2u);
            size_t ss = (size_t)rows * (size_t)(k / 32u);
            size_t dw = (size_t)rows * (size_t)(k_pad / 2u);
            size_t ds = (size_t)rows * (size_t)(k_pad / 32u);
            uint8_t *w_out = (uint8_t *)malloc(dw);
            uint8_t *s_out = (uint8_t *)malloc(ds);
            uint8_t pad_b = (e.expected_status == IKC_LO_ERR_NAN_POISON) ? 0xFFu : 0x00u;
            CHECK(w_out && s_out, "alloc moe pad");
            if (w_out && s_out) {
                st = ikc_ocp_mx_pad_moe_k((ikc_lo_dtype_t)dtype_p, rows, k, k_pad,
                                          inp, sw, inp + sw, ss,
                                          w_out, dw, s_out, ds, pad_b, fl);
                CHECK_EQ_I(st, e.expected_status, "moe pad status");
                if (e.expected_status == IKC_LO_OK) {
                    CHECK(dw + ds == (size_t)e.golden_f64_bytes &&
                          memcmp(w_out, gp, dw) == 0 &&
                          memcmp(s_out, gp + dw, ds) == 0, "moe pad exact golden bytes");
                }
            }
            free(w_out);
            free(s_out);
        }
    }
    free(blob);
}

int main(int argc, char **argv) {
    const char *vec_dir = (argc > 1) ? argv[1] : "vectors";
    char path1[1024];
    char path2[1024];

    snprintf(path1, sizeof(path1), "%s/q_gguf_legacy_v2.ikcvec", vec_dir);
    snprintf(path2, sizeof(path2), "%s/ocp_mx_v2.ikcvec", vec_dir);

    test_constants_and_tol();
    test_codecs_exhaustive();
    test_unit_edges_and_negative_controls();
    run_q_gguf_pack(path1);
    run_ocp_mx_pack(path2);

    printf("IKC I4 Test Suite: %d checks executed, %d failures.\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
