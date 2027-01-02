/* SPDX-License-Identifier: MIT-0 */
/*
 * test_ikc_exl3_verify.c — Comprehensive hosted test harness for Ticket I5.
 * Verifies WHT128, EXL3 (mul1) 1.5..8 bpw pack/unpack/decode, fused slices,
 * MoE MUL_MAT_ID src[2] & dst-map guards, K8V4/KRQ1 KV page descriptors,
 * DFlash-2/DBlaze 4-tap draft ABI descriptors, and row=1 vs row=M parity.
 */

#include "ikc_exl3_verify.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static unsigned long g_tests = 0ul;
static unsigned long g_checks = 0ul;
static unsigned long g_failures = 0ul;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                \
    do {                                                                     \
        double _a = (double)(a);                                             \
        double _b = (double)(b);                                             \
        double _t = (double)(tol);                                           \
        ++g_checks;                                                          \
        if (!(ikc5_f64_is_finite(_a) && ikc5_f64_is_finite(_b) &&            \
              ikc5_f64_abs(_a - _b) <= _t)) {                                \
            ++g_failures;                                                    \
            fprintf(stderr, "FAIL %s:%d: |%.17g - %.17g| > %.3g\n",          \
                    __FILE__, __LINE__, _a, _b, _t);                         \
        }                                                                    \
    } while (0)

static int all_a5(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (b[i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

static uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    *state = x;
    return x;
}

static void put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

/* =========================================================================
 * Test 1: CRC32C, IEEE-754 FP16/BF16 RNE, Local ULP, Strings
 * ========================================================================= */

static void test_crc32c_and_ieee754(void)
{
    static const uint8_t msg[9] = {'1','2','3','4','5','6','7','8','9'};
    uint32_t c_full;
    uint32_t c_split;
    uint8_t gt = 99u;
    uint16_t h;
    uint16_t b;
    double d_nan = ikc5_bits_to_f64(UINT64_C(0x7FF8000000000001));
    double d_inf = ikc5_bits_to_f64(UINT64_C(0x7FF0000000000000));
    float  f_nan = ikc5_bits_to_f32(0x7FC00001u);
    float  f_inf = ikc5_bits_to_f32(0x7F800000u);
    float  f_ninf = ikc5_bits_to_f32(0xFF800000u);

    ++g_tests;

    /* Standard Castagnoli check value */
    CHECK(ikc5_crc32c(0u, NULL, 0u) == 0u);
    c_full = ikc5_crc32c(0u, msg, 9u);
    CHECK(c_full == 0xE3069283u);
    c_split = ikc5_crc32c(0u, msg, 4u);
    c_split = ikc5_crc32c(c_split, msg + 4u, 5u);
    CHECK(c_split == c_full);

    /* FP16 RNE boundary tests */
    CHECK(ikc5_f32_to_fp16_rne_bits(0.0f) == 0x0000u);
    CHECK(ikc5_f32_to_fp16_rne_bits(-0.0f) == 0x8000u);
    CHECK(ikc5_f32_to_fp16_rne_bits(1.0f) == 0x3C00u);
    CHECK(ikc5_f32_to_fp16_rne_bits(-2.0f) == 0xC000u);
    CHECK(ikc5_f32_to_fp16_rne_bits(65504.0f) == 0x7BFFu);
    CHECK(ikc5_f32_to_fp16_rne_bits(65520.0f) == 0x7C00u); /* tie-to-even -> +Inf */
    CHECK(ikc5_f32_to_fp16_rne_bits(ikc5_bits_to_f32(0x477FEFFFu)) == 0x7BFFu);
    CHECK(ikc5_f32_to_fp16_rne_bits(-65520.0f) == 0xFC00u);
    CHECK(ikc5_f32_to_fp16_rne_bits(f_inf) == 0x7C00u);
    CHECK(ikc5_f32_to_fp16_rne_bits(f_ninf) == 0xFC00u);
    CHECK(ikc5_f32_to_fp16_rne_bits(f_nan) == 0x7E00u);

    /* FP16 subnormals: 2^-24 = 0x0001, 2^-25 tie-to-even = 0x0000, >2^-25 = 0x0001 */
    CHECK(ikc5_f32_to_fp16_rne_bits(ikc5_bits_to_f32(0x33800000u)) == 0x0001u); /* 2^-24 */
    CHECK(ikc5_f32_to_fp16_rne_bits(ikc5_bits_to_f32(0x33000000u)) == 0x0000u); /* 2^-25 */
    CHECK(ikc5_f32_to_fp16_rne_bits(ikc5_bits_to_f32(0x33000001u)) == 0x0001u); /* 2^-25 + eps */
    CHECK(ikc5_f32_to_fp16_rne_bits(ikc5_bits_to_f32(0x32800000u)) == 0x0000u); /* 2^-26 */
    CHECK(ikc5_f32_to_fp16_rne_bits(ikc5_bits_to_f32(0x387FF000u)) == 0x0400u); /* subnormal -> normal carry */
    CHECK(ikc5_f32_to_fp16_rne_bits(ikc5_bits_to_f32(0xB87FF000u)) == 0x8400u);

    /* FP16 -> FP64 round-trip on representative values */
    h = 0x0001u;
    CHECK_NEAR(ikc5_fp16_bits_to_f64(h), (double)ikc5_bits_to_f32(0x33800000u), 0.0);
    h = 0x7BFFu;
    CHECK_NEAR(ikc5_fp16_bits_to_f64(h), 65504.0, 0.0);
    CHECK(!ikc5_f64_is_finite(ikc5_fp16_bits_to_f64(0x7C00u)));
    CHECK(!ikc5_f64_is_finite(ikc5_fp16_bits_to_f64(0x7E00u)));
    CHECK(ikc5_f64_to_bits(ikc5_fp16_bits_to_f64(0x8000u)) == UINT64_C(0x8000000000000000));

    /* BF16 RNE + sm_75 >32768 flag */
    b = ikc5_f32_to_bf16_rne_bits(32768.0f, &gt);
    CHECK(b == 0x4700u && gt == 0u);
    b = ikc5_f32_to_bf16_rne_bits(ikc5_bits_to_f32(0x47000001u), &gt);
    CHECK(gt == 1u);
    CHECK_NEAR(ikc5_bf16_bits_to_f64(0x3F80u), 1.0, 0.0);
    b = ikc5_f32_to_bf16_rne_bits(-40000.0f, &gt);
    CHECK(gt == 1u);
    CHECK(ikc5_bf16_bits_to_f64(b) < -32768.0);
    b = ikc5_f32_to_bf16_rne_bits(f_nan, &gt);
    CHECK(gt == 0u && (b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0u);
    b = ikc5_f32_to_bf16_rne_bits(f_inf, &gt);
    CHECK(b == 0x7F80u && gt == 0u);
    /* Tie-to-even at midpoint 0x3F808000 -> even 0x3F80, 0x3F818000 -> even 0x3F82 */
    CHECK(ikc5_f32_to_bf16_rne_bits(ikc5_bits_to_f32(0x3F808000u), NULL) == 0x3F80u);
    CHECK(ikc5_f32_to_bf16_rne_bits(ikc5_bits_to_f32(0x3F818000u), NULL) == 0x3F82u);

    /* Local ULP checks */
    CHECK_NEAR(ikc5_local_ulp_f64(1.0, IKC5_DTYPE_FP16), 1.0 / 1024.0, 0.0);
    CHECK_NEAR(ikc5_local_ulp_f64(10.0, IKC5_DTYPE_FP16), 8.0 / 1024.0, 0.0);
    CHECK_NEAR(ikc5_local_ulp_f64(1.0, IKC5_DTYPE_BF16), 1.0 / 128.0, 0.0);
    CHECK_NEAR(ikc5_local_ulp_f64(1.0, IKC5_DTYPE_FP32), 1.0 / 8388608.0, 0.0);
    CHECK_NEAR(ikc5_local_ulp_f64(0.0, IKC5_DTYPE_FP16), (double)ikc5_bits_to_f32(0x33800000u), 0.0);
    CHECK(ikc5_local_ulp_f64(d_nan, IKC5_DTYPE_FP16) == 0.0);
    CHECK(ikc5_local_ulp_f64(d_inf, IKC5_DTYPE_FP16) == 0.0);
    CHECK(ikc5_local_ulp_f64(1.0, 99u) == 0.0);

    CHECK(ikc5_status_str(IKC5_OK)[0] == 'O');
    CHECK(ikc5_status_str((ikc5_status_t)-999)[0] == 'E');
    CHECK(ikc5_flip_class_str(IKC5_FLIP_HARD_DIVERGENCE)[0] == 'H');
    CHECK(ikc5_flip_class_str((ikc5_flip_class_t)99)[0] == 'U');
}

/* =========================================================================
 * Test 2: WHT128 Butterfly vs Naive Reference, Involution, Signs, Fail-Closed
 * ========================================================================= */

static void test_wht128(void)
{
    double in[IKC5_WHT_N];
    double out_fast[IKC5_WHT_N];
    double out_ref[IKC5_WHT_N];
    double alias[IKC5_WHT_N];
    int8_t signs[IKC5_WHT_N];
    uint32_t packed[4] = {0xA5A55A5Au, 0x0000FFFFu, 0x80000001u, 0x12345678u};
    double max_err = 0.0;
    double e_in = 0.0, e_out = 0.0;
    uint32_t rng = 0xC0FFEE42u;
    uint32_t i;

    ++g_tests;

    /* 1. Impulse vector e_7 */
    memset(in, 0, sizeof(in));
    in[7] = 1.0;
    CHECK(ikc5_wht128_butterfly_f64(in, out_fast, 0) == IKC5_OK);
    CHECK(ikc5_wht128_naive_ref_f64(in, out_ref, 0) == IKC5_OK);
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        CHECK(out_fast[i] == out_ref[i]);
    }
    CHECK(ikc5_wht128_check_involution_f64(in, &max_err) == IKC5_OK);
    CHECK(max_err == 0.0);

    /* 2. Exact integer PRNG vector */
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        in[i] = (double)((int32_t)(xorshift32(&rng) % 2001u) - 1000);
    }
    CHECK(ikc5_wht128_butterfly_f64(in, out_fast, 0) == IKC5_OK);
    CHECK(ikc5_wht128_naive_ref_f64(in, out_ref, 0) == IKC5_OK);
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        CHECK(out_fast[i] == out_ref[i]);
    }
    CHECK(ikc5_wht128_check_involution_f64(in, &max_err) == IKC5_OK);
    CHECK(max_err == 0.0);

    /* 3. Normalized orthonormal check + Parseval energy + in==out alias safety */
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        in[i] = ((double)((int32_t)(xorshift32(&rng) % 10001u) - 5000)) * 0.001;
        alias[i] = in[i];
        e_in += in[i] * in[i];
    }
    CHECK(ikc5_wht128_butterfly_f64(alias, alias, 1) == IKC5_OK);
    CHECK(ikc5_wht128_naive_ref_f64(in, out_ref, 1) == IKC5_OK);
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        CHECK_NEAR(alias[i], out_ref[i], 1e-12);
        e_out += alias[i] * alias[i];
    }
    CHECK_NEAR(e_in, e_out, 1e-10);
    CHECK(ikc5_wht128_butterfly_f64(alias, alias, 1) == IKC5_OK);
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        CHECK_NEAR(alias[i], in[i], 1e-12);
    }

    /* 4. Unpack sign bits + pre/post sign glue */
    CHECK(ikc5_wht128_unpack_sign_bits(packed, signs) == IKC5_OK);
    CHECK(signs[0] == 1 && signs[1] == -1 && signs[32] == -1 && signs[63] == 1);
    CHECK(signs[64] == -1 && signs[95] == -1 && signs[96] == 1);
    CHECK(ikc5_wht128_apply_signed_f64(in, signs, 1, out_fast, 1) == IKC5_OK);
    CHECK(ikc5_wht128_apply_signed_f64(out_fast, signs, 0, out_ref, 1) == IKC5_OK);
    for (i = 0u; i < IKC5_WHT_N; ++i) {
        CHECK_NEAR(out_ref[i], in[i], 1e-12); /* (s .* WHT_n) o (WHT_n o s) = I */
    }

    /* 5. Fail-closed controls with 0xA5 sentinel preservation */
    memset(out_fast, 0xA5, sizeof(out_fast));
    CHECK(ikc5_wht128_butterfly_f64(NULL, out_fast, 0) == IKC5_ERR_NULL);
    CHECK(all_a5(out_fast, sizeof(out_fast)));
    in[42] = ikc5_bits_to_f64(UINT64_C(0x7FF8000000000001));
    CHECK(ikc5_wht128_butterfly_f64(in, out_fast, 0) == IKC5_ERR_NON_FINITE);
    CHECK(all_a5(out_fast, sizeof(out_fast)));
    CHECK(ikc5_wht128_naive_ref_f64(in, out_fast, 0) == IKC5_ERR_NON_FINITE);
    CHECK(all_a5(out_fast, sizeof(out_fast)));
    CHECK(ikc5_wht128_check_involution_f64(in, &max_err) == IKC5_ERR_NON_FINITE);
    in[42] = ikc5_bits_to_f64(UINT64_C(0x7FF0000000000000));
    CHECK(ikc5_wht128_butterfly_f64(in, out_fast, 1) == IKC5_ERR_NON_FINITE);
    CHECK(all_a5(out_fast, sizeof(out_fast)));
    in[42] = 1.0;
    signs[17] = 0;
    CHECK(ikc5_wht128_apply_signed_f64(in, signs, 1, out_fast, 1) == IKC5_ERR_INVALID_ARG);
    CHECK(all_a5(out_fast, sizeof(out_fast)));
    signs[17] = 2;
    CHECK(ikc5_wht128_apply_signed_f64(in, signs, 0, out_fast, 0) == IKC5_ERR_INVALID_ARG);
    CHECK(all_a5(out_fast, sizeof(out_fast)));
}

/* =========================================================================
 * Test 3: EXL3 (mul1) 1.5..8 bpw Pack/Unpack/Decode, Fused Slices, GEMM
 * ========================================================================= */

static double ref_mul1_decode(const ikc5_exl3_mul1_cfg_t *cfg, uint32_t state)
{
    uint32_t smask = (1u << cfg->state_bits) - 1u;
    uint32_t h = (state & smask) * cfg->mul_const;
    uint32_t top = h >> (32u - cfg->out_mant_bits);
    int32_t sval = (top >= (1u << (cfg->out_mant_bits - 1u)))
                 ? ((int32_t)top - (int32_t)(1u << cfg->out_mant_bits))
                 : (int32_t)top;
    return (double)sval * cfg->scale;
}

static void test_exl3_mul1_and_fused(void)
{
    static const uint32_t frac_bpws[] = {
        150u, 200u, 250u, 300u, 312u, 365u, 400u, 417u, 500u, 600u, 700u, 800u
    };
    ikc5_exl3_mul1_cfg_t cfg;
    ikc5_exl3_mul1_cfg_t bad;
    uint8_t tile_u8[256];
    uint8_t tile_fr[256];
    uint8_t syms_u8[IKC5_EXL3_TILE_ELEMS];
    uint8_t out_u8[IKC5_EXL3_TILE_ELEMS];
    uint16_t syms_fr[IKC5_EXL3_TILE_ELEMS];
    uint16_t out_fr[IKC5_EXL3_TILE_ELEMS];
    double dec[IKC5_EXL3_TILE_ELEMS];
    uint32_t rng = 0x13572468u;
    uint32_t bpw;
    size_t idx;
    uint32_t i;

    ++g_tests;

    ikc5_exl3_init_synth_mul1_cfg(&cfg);
    CHECK(cfg.is_synthetic_demo == 1u);
    CHECK(cfg.codebook_id == IKC5_EXL3_CB_MUL1);
    CHECK(ikc5_exl3_validate_cfg(&cfg) == IKC5_OK);

    /* Unsupported codebooks MUST fail closed */
    bad = cfg; bad.codebook_id = IKC5_EXL3_CB_MCG;
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_UNSUPPORTED_CODEBOOK);
    memset(dec, 0xA5, sizeof(dec));
    memset(tile_u8, 0, sizeof(tile_u8));
    CHECK(ikc5_exl3_mul1_decode_tile16x16_f64(&bad, 400u, tile_u8, 128u, 0u, dec) == IKC5_ERR_UNSUPPORTED_CODEBOOK);
    CHECK(all_a5(dec, sizeof(dec)));

    bad = cfg; bad.codebook_id = IKC5_EXL3_CB_3INST;
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_UNSUPPORTED_CODEBOOK);
    bad = cfg; bad.codebook_id = 99u;
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_UNSUPPORTED_CODEBOOK);
    bad = cfg; bad.mul_const = 0x9E3779B0u; /* even */
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_INVALID_ARG);
    bad = cfg; bad.state_bits = 7u;
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_INVALID_ARG);
    bad = cfg; bad.out_mant_bits = 17u;
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_INVALID_ARG);
    bad = cfg; bad.scale = -1.0;
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_INVALID_ARG);
    bad = cfg; bad.scale = ikc5_bits_to_f64(UINT64_C(0x7FF8000000000001));
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_INVALID_ARG);
    bad = cfg; bad.is_synthetic_demo = 2u;
    CHECK(ikc5_exl3_validate_cfg(&bad) == IKC5_ERR_INVALID_ARG);

    /* Integer 2..8 bpw pack/unpack round-trip & match with fractional */
    for (bpw = 2u; bpw <= 8u; ++bpw) {
        uint32_t max_sym = (1u << bpw) - 1u;
        size_t req = (size_t)bpw * 32u;
        uint32_t tb = 0u;
        size_t nb = 0u;
        CHECK(ikc5_exl3_tile_bits_and_bytes(bpw * 100u, &tb, &nb) == IKC5_OK);
        CHECK(tb == 256u * bpw && nb == req);

        for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
            uint8_t s = (uint8_t)(xorshift32(&rng) & max_sym);
            if (i == 0u) s = 0u;
            if (i == 1u) s = (uint8_t)max_sym;
            syms_u8[i] = s;
            syms_fr[i] = s;
        }
        memset(tile_u8, 0xA5, sizeof(tile_u8));
        memset(tile_fr, 0xA5, sizeof(tile_fr));
        CHECK(ikc5_exl3_pack_tile16x16_u8(bpw, syms_u8, tile_u8, req) == IKC5_OK);
        CHECK(ikc5_exl3_pack_tile16x16_frac(bpw * 100u, syms_fr, tile_fr, req) == IKC5_OK);
        CHECK(memcmp(tile_u8, tile_fr, req) == 0);
        memset(out_u8, 0xA5, sizeof(out_u8));
        CHECK(ikc5_exl3_unpack_tile16x16_u8(bpw, tile_u8, req, out_u8) == IKC5_OK);
        CHECK(memcmp(syms_u8, out_u8, sizeof(syms_u8)) == 0);

        /* Reject short buffer & symbol overflow with 0xA5 intact */
        memset(tile_u8, 0xA5, sizeof(tile_u8));
        CHECK(ikc5_exl3_pack_tile16x16_u8(bpw, syms_u8, tile_u8, req - 1u) == IKC5_ERR_BUFFER_TOO_SMALL);
        CHECK(all_a5(tile_u8, sizeof(tile_u8)));
        if (bpw < 8u) {
            syms_u8[19] = (uint8_t)(max_sym + 1u);
            CHECK(ikc5_exl3_pack_tile16x16_u8(bpw, syms_u8, tile_u8, req) == IKC5_ERR_INVALID_ARG);
            CHECK(all_a5(tile_u8, sizeof(tile_u8)));
        }
    }

    /* Fractional bpw round-trips & mul1 decode cross-check */
    for (idx = 0u; idx < sizeof(frac_bpws) / sizeof(frac_bpws[0]); ++idx) {
        uint32_t bx = frac_bpws[idx];
        uint32_t tb = 0u;
        size_t nb = 0u;
        uint32_t state = 0xBEEFu;
        uint32_t smask = (1u << cfg.state_bits) - 1u;

        CHECK(ikc5_exl3_tile_bits_and_bytes(bx, &tb, &nb) == IKC5_OK);
        if (bx == 150u) CHECK(tb == 384u && nb == 48u);
        if (bx == 250u) CHECK(tb == 640u && nb == 80u);
        for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
            uint32_t b0 = (i * tb) / 256u;
            uint32_t b1 = ((i + 1u) * tb) / 256u;
            uint32_t w = b1 - b0;
            syms_fr[i] = (uint16_t)(xorshift32(&rng) & ((1u << w) - 1u));
        }
        CHECK(ikc5_exl3_pack_tile16x16_frac(bx, syms_fr, tile_fr, nb) == IKC5_OK);
        CHECK(ikc5_exl3_unpack_tile16x16_frac(bx, tile_fr, nb, out_fr) == IKC5_OK);
        CHECK(memcmp(syms_fr, out_fr, sizeof(syms_fr)) == 0);

        CHECK(ikc5_exl3_mul1_decode_tile16x16_f64(&cfg, bx, tile_fr, nb, state, dec) == IKC5_OK);
        for (i = 0u; i < IKC5_EXL3_TILE_ELEMS; ++i) {
            uint32_t b0 = (i * tb) / 256u;
            uint32_t b1 = ((i + 1u) * tb) / 256u;
            uint32_t w = b1 - b0;
            state = ((state << w) | syms_fr[i]) & smask;
            CHECK(dec[i] == ref_mul1_decode(&cfg, state));
        }
    }

    {
        uint32_t tb = 0u; size_t nb = 0u;
        CHECK(ikc5_exl3_tile_bits_and_bytes(149u, &tb, &nb) == IKC5_ERR_BAD_BPW);
        CHECK(ikc5_exl3_tile_bits_and_bytes(801u, &tb, &nb) == IKC5_ERR_BAD_BPW);
    }

    /* Fused QKV / gate+up slices */
    {
        ikc5_exl3_fused_desc_t fd;
        ikc5_exl3_fused_layout_t fl;
        memset(&fd, 0, sizeof(fd));
        fd.num_slices = 3u;
        fd.total_n = 6144u;
        fd.align_n = 128u;
        fd.slice_n[0] = 4096u;
        fd.slice_n[1] = 1024u;
        fd.slice_n[2] = 1024u;
        CHECK(ikc5_exl3_validate_fused_slices(&fd, &fl) == IKC5_OK);
        CHECK(fl.svh_offset[0] == 0u && fl.svh_offset[1] == 4096u && fl.svh_offset[2] == 5120u);
        CHECK(fl.tile_col_offset[0] == 0u && fl.tile_col_offset[1] == 256u && fl.tile_col_offset[2] == 320u);

        memset(&fd, 0, sizeof(fd));
        fd.num_slices = 2u; fd.total_n = 28672u; fd.align_n = 128u;
        fd.slice_n[0] = 14336u; fd.slice_n[1] = 14336u;
        CHECK(ikc5_exl3_validate_fused_slices(&fd, &fl) == IKC5_OK);
        CHECK(fl.svh_offset[1] == 14336u && fl.tile_col_offset[1] == 896u);

        /* Bad slices leave out_layout 0xA5 intact */
        memset(&fl, 0xA5, sizeof(fl));
        fd.slice_n[2] = 16u; /* non-zero unused slice */
        CHECK(ikc5_exl3_validate_fused_slices(&fd, &fl) == IKC5_ERR_BAD_FUSED_SLICES);
        CHECK(all_a5(&fl, sizeof(fl)));
        fd.slice_n[2] = 0u; fd.slice_n[1] = 14337u;
        CHECK(ikc5_exl3_validate_fused_slices(&fd, &fl) == IKC5_ERR_BAD_ALIGN);
        CHECK(all_a5(&fl, sizeof(fl)));
        fd.slice_n[1] = 14336u; fd.total_n = 100u;
        CHECK(ikc5_exl3_validate_fused_slices(&fd, &fl) == IKC5_ERR_BAD_FUSED_SLICES);
        CHECK(all_a5(&fl, sizeof(fl)));
        fd.num_slices = 0u;
        CHECK(ikc5_exl3_validate_fused_slices(&fd, &fl) == IKC5_ERR_BAD_FUSED_SLICES);
        CHECK(all_a5(&fl, sizeof(fl)));
        fd.num_slices = 2u; fd.slice_n[0] = 0xFFFF0000u; fd.slice_n[1] = 0x00020000u; fd.align_n = 128u;
        CHECK(ikc5_exl3_validate_fused_slices(&fd, &fl) == IKC5_ERR_BAD_FUSED_SLICES ||
              ikc5_exl3_validate_fused_slices(&fd, &fl) == IKC5_ERR_OVERFLOW);
        CHECK(all_a5(&fl, sizeof(fl)));
    }

    /* Tile GEMM row=1 vs row=M exact parity */
    {
        double a[4u * 16u];
        double c_m[4u * 16u];
        double c_1[16u];
        uint32_t r;
        for (i = 0u; i < 4u * 16u; ++i) {
            a[i] = (double)((int32_t)(xorshift32(&rng) % 21u) - 10) * 0.25;
        }
        CHECK(ikc5_exl3_tile16x16_gemm_f64(4u, a, dec, c_m) == IKC5_OK);
        for (r = 0u; r < 4u; ++r) {
            CHECK(ikc5_exl3_tile16x16_gemm_f64(1u, a + r * 16u, dec, c_1) == IKC5_OK);
            CHECK(memcmp(c_m + r * 16u, c_1, sizeof(c_1)) == 0);
        }
        memset(c_1, 0xA5, sizeof(c_1));
        CHECK(ikc5_exl3_tile16x16_gemm_f64(0u, a, dec, c_1) == IKC5_ERR_INVALID_ARG);
        CHECK(all_a5(c_1, sizeof(c_1)));
    }
}

/* =========================================================================
 * Test 4: MoE MUL_MAT_ID src[2] & Destination Collision Guards
 * ========================================================================= */

static void test_moe_mul_mat_id_src2(void)
{
    ikc5_mul_mat_id_desc_t d;
    ikc5_mul_mat_id_report_t rep;
    uint8_t src2[128];
    uint8_t scratch[16];
    int32_t dst_map[8];
    uint32_t bad_pair = 999u;

    ++g_tests;

    memset(&d, 0, sizeof(d));
    d.num_tokens = 4u;
    d.top_k = 2u;
    d.num_experts = 8u;
    d.hidden_k = 256u;
    d.out_n = 128u;
    d.align_k = 128u;
    d.align_n = 16u;
    d.src2_elem_stride = 1u;
    d.src2_row_stride_bytes = 8u;
    d.weight_row_stride_bytes = 128u;
    d.weight_expert_stride_bytes = 128u * 128u;
    d.weight_align_bytes = 64u;
    d.min_row_bytes = 128u;
    d.min_expert_bytes = 128u * 128u;
    d.src2_total_bytes = 32u;
    d.weights_total_bytes = 8u * 128u * 128u;
    d.reject_duplicates = 1u;
    d.allow_neg1_sentinel = 0u;

    /* Valid contiguous src[2]: tok0=[0,3], tok1=[3,7], tok2=[1,2], tok3=[7,5] */
    memset(src2, 0xCC, sizeof(src2));
    put_le32(src2 + 0u, 0u);  put_le32(src2 + 4u, 3u);
    put_le32(src2 + 8u, 3u);  put_le32(src2 + 12u, 7u);
    put_le32(src2 + 16u, 1u); put_le32(src2 + 20u, 2u);
    put_le32(src2 + 24u, 7u); put_le32(src2 + 28u, 5u);

    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, scratch, sizeof(scratch), &rep) == IKC5_OK);
    CHECK(rep.active_pairs == 8u && rep.duplicate_count == 0u && rep.masked_count == 0u);
    CHECK(rep.unique_experts_used == 6u); /* {0,1,2,3,5,7} */

    /* Zero-heap NULL scratch fallback */
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, NULL, 0u, &rep) == IKC5_OK);
    CHECK(rep.active_pairs == 8u && rep.unique_experts_used == 0u);

    /* Non-contiguous src[2] (elem_stride=2, row_stride_bytes=24, total=96) */
    {
        ikc5_mul_mat_id_desc_t nc = d;
        nc.src2_elem_stride = 2u;
        nc.src2_row_stride_bytes = 24u;
        nc.src2_total_bytes = 3u * 24u + 12u; /* exact minimal span */
        memset(src2, 0xEE, sizeof(src2));
        put_le32(src2 + 0u, 4u);  put_le32(src2 + 8u, 6u);
        put_le32(src2 + 24u, 0u); put_le32(src2 + 32u, 1u);
        put_le32(src2 + 48u, 2u); put_le32(src2 + 56u, 3u);
        put_le32(src2 + 72u, 5u); put_le32(src2 + 80u, 7u);
        CHECK(ikc5_validate_mul_mat_id_src2(&nc, src2, scratch, 1u, &rep) == IKC5_OK);
        CHECK(rep.unique_experts_used == 8u);
    }

    /* Restore contiguous */
    put_le32(src2 + 0u, 0u);  put_le32(src2 + 4u, 3u);
    put_le32(src2 + 8u, 3u);  put_le32(src2 + 12u, 7u);
    put_le32(src2 + 16u, 1u); put_le32(src2 + 20u, 2u);
    put_le32(src2 + 24u, 7u); put_le32(src2 + 28u, 5u);

    /* OOB expert ID */
    put_le32(src2 + 20u, 8u); /* tok2, slot1 == E */
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, scratch, sizeof(scratch), &rep) == IKC5_ERR_OOB_EXPERT);
    CHECK(rep.bad_token == 2u && rep.bad_slot == 1u && rep.bad_expert_id == 8);

    /* Negative expert ID */
    put_le32(src2 + 20u, (uint32_t)-1);
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, scratch, sizeof(scratch), &rep) == IKC5_ERR_NEG_EXPERT);
    CHECK(rep.bad_token == 2u && rep.bad_slot == 1u && rep.bad_expert_id == -1);
    d.allow_neg1_sentinel = 1u;
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, scratch, sizeof(scratch), &rep) == IKC5_OK);
    CHECK(rep.masked_count == 1u && rep.active_pairs == 7u);
    put_le32(src2 + 20u, (uint32_t)-2);
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, scratch, sizeof(scratch), &rep) == IKC5_ERR_NEG_EXPERT);
    put_le32(src2 + 20u, 0x80000000u); /* INT32_MIN */
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, scratch, sizeof(scratch), &rep) == IKC5_ERR_NEG_EXPERT);
    d.allow_neg1_sentinel = 0u;

    /* Duplicate (token, expert) hazard: both bitset and NULL fallback */
    put_le32(src2 + 20u, 1u); /* tok2 = [1, 1] */
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, scratch, sizeof(scratch), &rep) == IKC5_ERR_DUP_TOKEN_EXPERT);
    CHECK(rep.bad_token == 2u && rep.bad_slot == 1u && rep.bad_expert_id == 1 && rep.duplicate_count == 1u);
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, NULL, 0u, &rep) == IKC5_ERR_DUP_TOKEN_EXPERT);
    d.reject_duplicates = 0u;
    CHECK(ikc5_validate_mul_mat_id_src2(&d, src2, scratch, sizeof(scratch), &rep) == IKC5_OK);
    CHECK(rep.duplicate_count == 1u && rep.active_pairs == 8u);
    d.reject_duplicates = 1u;
    put_le32(src2 + 20u, 2u);

    /* Structural misalignment & overflow leave report 0xA5 intact */
    {
        ikc5_mul_mat_id_desc_t bad = d;
        memset(&rep, 0xA5, sizeof(rep));
        bad.src2_row_stride_bytes = 10u; /* not 4-byte aligned */
        CHECK(ikc5_validate_mul_mat_id_src2(&bad, src2, NULL, 0u, &rep) == IKC5_ERR_BAD_ALIGN);
        CHECK(all_a5(&rep, sizeof(rep)));

        bad = d; bad.src2_row_stride_bytes = 4u; /* overlapping rows (< 8) */
        CHECK(ikc5_validate_mul_mat_id_src2(&bad, src2, NULL, 0u, &rep) == IKC5_ERR_BAD_ALIGN);
        CHECK(all_a5(&rep, sizeof(rep)));

        bad = d; bad.weight_row_stride_bytes = 130u; /* not 64-byte aligned */
        CHECK(ikc5_validate_mul_mat_id_src2(&bad, src2, NULL, 0u, &rep) == IKC5_ERR_BAD_ALIGN);
        CHECK(all_a5(&rep, sizeof(rep)));

        bad = d; bad.weight_align_bytes = 48u; /* not pow2 */
        CHECK(ikc5_validate_mul_mat_id_src2(&bad, src2, NULL, 0u, &rep) == IKC5_ERR_BAD_ALIGN);
        CHECK(all_a5(&rep, sizeof(rep)));

        bad = d; bad.weight_expert_stride_bytes = UINT64_MAX - 63u;
        bad.weight_align_bytes = 1u;
        CHECK(ikc5_validate_mul_mat_id_src2(&bad, src2, NULL, 0u, &rep) == IKC5_ERR_OVERFLOW);
        CHECK(all_a5(&rep, sizeof(rep)));

        bad = d; bad.hidden_k = 200u;
        CHECK(ikc5_validate_mul_mat_id_src2(&bad, src2, NULL, 0u, &rep) == IKC5_ERR_BAD_ALIGN);
        CHECK(all_a5(&rep, sizeof(rep)));

        /* Buffer too small populates required_* diagnostics */
        bad = d; bad.src2_total_bytes = 31u;
        CHECK(ikc5_validate_mul_mat_id_src2(&bad, src2, NULL, 0u, &rep) == IKC5_ERR_BUFFER_TOO_SMALL);
        CHECK(rep.required_src2_bytes == 32u);
        bad = d; bad.weights_total_bytes = 100u;
        CHECK(ikc5_validate_mul_mat_id_src2(&bad, src2, NULL, 0u, &rep) == IKC5_ERR_BUFFER_TOO_SMALL);
        CHECK(rep.required_weights_bytes == d.weights_total_bytes);
    }

    /* Destination row overwrite collision guard */
    dst_map[0] = 0; dst_map[1] = 2; dst_map[2] = 4; dst_map[3] = 1;
    dst_map[4] = 3; dst_map[5] = 5; dst_map[6] = 7; dst_map[7] = 6;
    CHECK(ikc5_validate_mul_mat_id_dst_map(4u, 2u, 8u, dst_map, 0u, scratch, 1u, &bad_pair) == IKC5_OK);
    dst_map[6] = 2; /* collision with pair 1 */
    CHECK(ikc5_validate_mul_mat_id_dst_map(4u, 2u, 8u, dst_map, 0u, scratch, 1u, &bad_pair) == IKC5_ERR_DST_COLLISION);
    CHECK(bad_pair == 6u);
    dst_map[6] = -1;
    CHECK(ikc5_validate_mul_mat_id_dst_map(4u, 2u, 8u, dst_map, 1u, scratch, 1u, &bad_pair) == IKC5_OK);
    CHECK(ikc5_validate_mul_mat_id_dst_map(4u, 2u, 8u, dst_map, 0u, scratch, 1u, &bad_pair) == IKC5_ERR_NEG_EXPERT);
    dst_map[6] = 8;
    CHECK(ikc5_validate_mul_mat_id_dst_map(4u, 2u, 8u, dst_map, 0u, scratch, 1u, &bad_pair) == IKC5_ERR_OOB_EXPERT);
}

/* =========================================================================
 * Test 5: K8V4 / KRQ1 KV Page & DFlash-2 / DBlaze 4-Tap Draft ABI
 * ========================================================================= */

static void test_kv_page_and_draft_4tap(void)
{
    ikc5_kv_page_desc_t kv;
    ikc5_kv_page_desc_t kv_out;
    uint8_t kwire[IKC5_KV_PAGE_WIRE_BYTES];
    uint32_t crc = 0u;
    uint64_t active = 0u;
    double bpt = 0.0, ratio = 0.0;

    ikc5_draft_4tap_desc_t dr;
    ikc5_draft_4tap_desc_t dr_out;
    uint8_t dwire[IKC5_DRAFT_4TAP_WIRE_BYTES];
    uint32_t warns = 0u;

    ++g_tests;

    /* 1. K8V4 matching spec_b70_doctor_and_never_oom.md:1339 (K=1.0625 B, V=0.50 B -> 0.78125 B/elem) */
    /* heads=4, page_tokens=32, head_dim=128 => elems=16384; groups(32)=512 */
    memset(&kv, 0, sizeof(kv));
    kv.version = IKC5_KV_PAGE_VERSION;
    kv.format = IKC5_KV_FMT_K8V4;
    kv.flags = IKC5_KV_FLAG_K_SCALES | IKC5_KV_FLAG_PRE_ROPE_MEAN | IKC5_KV_FLAG_KEEP_L0_FP16;
    kv.layer_id = 3u;
    kv.page_id = 42u;
    kv.num_kv_heads = 4u;
    kv.head_dim = 128u;
    kv.page_tokens = 32u;
    kv.group_size = 32u;
    kv.valid_tokens = 17u;
    kv.k_bits = 8u;
    kv.v_bits = 4u;
    kv.scale_elem_bytes = 2u;
    kv.k_data_offset = 0u;       /* 16384 B */
    kv.v_data_offset = 16384u;   /*  8192 B */
    kv.k_scale_offset = 24576u;  /*  1024 B */
    kv.page_total_bytes = 25600u;

    CHECK(ikc5_kv_page_serialize_le(&kv, kwire, &crc) == IKC5_OK);
    CHECK(memcmp(kwire, "IKCKVP1\0", 8u) == 0);
    memset(&kv_out, 0xA5, sizeof(kv_out));
    CHECK(ikc5_kv_page_deserialize_le(kwire, sizeof(kwire), &kv_out) == IKC5_OK);
    CHECK(kv_out.format == IKC5_KV_FMT_K8V4 && kv_out.page_id == 42u && kv_out.crc32c == crc);
    CHECK(kv_out.k_scale_offset == 24576u && kv_out.valid_tokens == 17u);
    CHECK(ikc5_kv_page_metrics(&kv_out, &active, &bpt, &ratio) == IKC5_OK);
    CHECK(active == 25600u);
    CHECK_NEAR(bpt, 25600.0 / 32.0, 0.0);
    CHECK_NEAR(ratio, 0.78125 / 2.0, 1e-12); /* 0.390625 */

    /* 2. K8V4 payload-only (0.75 B/elem = 0.375x FP16) */
    kv.flags = 0u; kv.group_size = 0u; kv.scale_elem_bytes = 0u;
    kv.k_scale_offset = 0u; kv.page_total_bytes = 24576u;
    CHECK(ikc5_kv_page_metrics(&kv, &active, &bpt, &ratio) == IKC5_OK);
    CHECK_NEAR(ratio, 0.375, 1e-12);

    /* 3. K8V4 with all 4 aux arrays (K/V scales + zeros) */
    kv.flags = IKC5_KV_FLAG_K_SCALES | IKC5_KV_FLAG_K_ZEROS |
               IKC5_KV_FLAG_V_SCALES | IKC5_KV_FLAG_V_ZEROS | IKC5_KV_FLAG_COW_PREFIX;
    kv.group_size = 32u; kv.scale_elem_bytes = 2u;
    kv.k_scale_offset = 24576u;
    kv.k_zero_offset  = 25600u;
    kv.v_scale_offset = 26624u;
    kv.v_zero_offset  = 27648u;
    kv.page_total_bytes = 28672u;
    CHECK(ikc5_kv_page_serialize_le(&kv, kwire, &crc) == IKC5_OK);
    CHECK(ikc5_kv_page_deserialize_le(kwire, sizeof(kwire), &kv_out) == IKC5_OK);

    /* 4. KRQ1 generic descriptor [MODEL_ASSUMPTION] + FP16 + INT4_ROT */
    memset(&kv, 0, sizeof(kv));
    kv.version = 1u; kv.format = IKC5_KV_FMT_KRQ1;
    kv.flags = IKC5_KV_FLAG_K_SCALES | IKC5_KV_FLAG_V_SCALES | IKC5_KV_FLAG_HADAMARD_ROT;
    kv.num_kv_heads = 2u; kv.head_dim = 128u; kv.page_tokens = 16u; kv.valid_tokens = 16u;
    kv.group_size = 64u; kv.k_bits = 6u; kv.v_bits = 4u; kv.scale_elem_bytes = 2u;
    kv.k_data_offset = 0u;      /* 4096 * 6 / 8 = 3072 B */
    kv.v_data_offset = 3072u;   /* 4096 * 4 / 8 = 2048 B */
    kv.k_scale_offset = 5120u;  /* 64 * 2 = 128 B */
    kv.v_scale_offset = 5248u;  /* 128 B */
    kv.page_total_bytes = 5376u;
    CHECK(ikc5_kv_page_serialize_le(&kv, kwire, &crc) == IKC5_OK);
    CHECK(ikc5_kv_page_deserialize_le(kwire, sizeof(kwire), &kv_out) == IKC5_OK);

    memset(&kv, 0, sizeof(kv));
    kv.version = 1u; kv.format = IKC5_KV_FMT_FP16;
    kv.num_kv_heads = 2u; kv.head_dim = 256u; kv.page_tokens = 16u; kv.valid_tokens = 16u;
    kv.k_bits = 16u; kv.v_bits = 16u;
    kv.k_data_offset = 0u; kv.v_data_offset = 16384u; kv.page_total_bytes = 32768u;
    CHECK(ikc5_kv_page_metrics(&kv, &active, &bpt, &ratio) == IKC5_OK);
    CHECK_NEAR(ratio, 1.0, 1e-12);

    /* Negative KV page controls (0xA5 preserved) */
    memset(&kv_out, 0xA5, sizeof(kv_out));
    CHECK(ikc5_kv_page_deserialize_le(kwire, IKC5_KV_PAGE_WIRE_BYTES - 1u, &kv_out) == IKC5_ERR_BUFFER_TOO_SMALL);
    CHECK(all_a5(&kv_out, sizeof(kv_out)));
    kwire[20] ^= 0x01u; /* flip 1 bit -> CRC mismatch */
    CHECK(ikc5_kv_page_deserialize_le(kwire, sizeof(kwire), &kv_out) == IKC5_ERR_CRC_MISMATCH);
    CHECK(all_a5(&kv_out, sizeof(kv_out)));
    kwire[20] ^= 0x01u;
    kwire[0] = 'X';
    CHECK(ikc5_kv_page_deserialize_le(kwire, sizeof(kwire), &kv_out) == IKC5_ERR_BAD_MAGIC);
    CHECK(all_a5(&kv_out, sizeof(kv_out)));

    kv.v_data_offset = 16000u; /* overlaps k_data [0..16384) */
    CHECK(ikc5_kv_page_validate(&kv) == IKC5_ERR_LAYOUT_OVERLAP);
    kv.v_data_offset = 16384u; kv.k_scale_offset = 32u; /* inactive offset non-zero */
    CHECK(ikc5_kv_page_validate(&kv) == IKC5_ERR_INVALID_ARG);
    kv.k_scale_offset = 0u; kv.valid_tokens = 17u;
    CHECK(ikc5_kv_page_validate(&kv) == IKC5_ERR_INVALID_ARG);
    kv.valid_tokens = 16u; kv.flags = 1u << 12; /* unknown flag */
    CHECK(ikc5_kv_page_validate(&kv) == IKC5_ERR_INVALID_ARG);
    kv.flags = 0u; kv.reserved = 1u;
    CHECK(ikc5_kv_page_validate(&kv) == IKC5_ERR_INVALID_ARG);
    kv.reserved = 0u; kv.version = 2u;
    CHECK(ikc5_kv_page_validate(&kv) == IKC5_ERR_BAD_VERSION);

    /* 5. DFlash-2 / DBlaze 4-tap draft ABI */
    memset(&dr, 0, sizeof(dr));
    dr.version = IKC5_DRAFT_4TAP_VERSION;
    dr.drafter_kind = IKC5_DRAFTER_DFLASH2;
    dr.flags = IKC5_DRAFT_FLAG_OWN_LM_HEAD | IKC5_DRAFT_FLAG_SHARED_KV_BORROW |
               IKC5_DRAFT_FLAG_MOE_TARGET | IKC5_DRAFT_FLAG_CONF_HEAD;
    dr.target_num_layers = 40u;
    dr.tap_layers[0] = 4u;
    dr.tap_layers[1] = 14u;
    dr.tap_layers[2] = 24u;
    dr.tap_layers[3] = 34u;
    dr.hidden_dim = 2048u;
    dr.draft_block_size = 8u;
    dr.max_batch_gate = 4u;
    dr.tap_dtype = IKC5_DTYPE_FP16;
    dr.tap_stride_bytes = 4096u;
    dr.lm_head_vocab = 151936u;
    dr.lm4_ple_active = 1u;
    dr.conf_gate_x1000 = 850u;

    CHECK(ikc5_draft_4tap_serialize_le(&dr, dwire, &crc) == IKC5_OK);
    CHECK(memcmp(dwire, "IKCD4T1\0", 8u) == 0);
    memset(&dr_out, 0xA5, sizeof(dr_out));
    CHECK(ikc5_draft_4tap_deserialize_le(dwire, sizeof(dwire), &dr_out, &warns) == IKC5_OK);
    CHECK(dr_out.drafter_kind == IKC5_DRAFTER_DFLASH2 && dr_out.tap_layers[3] == 34u);
    CHECK((warns & IKC5_DRAFT_WARN_LM4_PLE_DFLASH2) != 0u);
    CHECK((warns & IKC5_DRAFT_WARN_MOE_TREE_FANOUT) != 0u);
    CHECK((warns & IKC5_DRAFT_WARN_HIGH_BATCH_GATE) == 0u);

    /* High batch gate warning & clean DBlaze-P8 */
    dr.drafter_kind = IKC5_DRAFTER_DBLAZE_P8;
    dr.max_batch_gate = 8u;
    dr.lm4_ple_active = 0u;
    dr.flags = 0u;
    CHECK(ikc5_draft_4tap_validate(&dr, &warns) == IKC5_OK);
    CHECK((warns & IKC5_DRAFT_WARN_HIGH_BATCH_GATE) != 0u);
    CHECK((warns & IKC5_DRAFT_WARN_LM4_PLE_DFLASH2) == 0u);

    /* Negative 4-tap controls */
    memset(&dr_out, 0xA5, sizeof(dr_out));
    dwire[30] ^= 0x80u;
    CHECK(ikc5_draft_4tap_deserialize_le(dwire, sizeof(dwire), &dr_out, &warns) == IKC5_ERR_CRC_MISMATCH);
    CHECK(all_a5(&dr_out, sizeof(dr_out)));
    dr.tap_layers[2] = dr.tap_layers[1]; /* not strictly ascending */
    CHECK(ikc5_draft_4tap_validate(&dr, &warns) == IKC5_ERR_INVALID_ARG);
    dr.tap_layers[2] = 24u; dr.tap_layers[3] = 40u; /* OOB layer */
    CHECK(ikc5_draft_4tap_validate(&dr, &warns) == IKC5_ERR_INVALID_ARG);
    dr.tap_layers[3] = 34u; dr.tap_stride_bytes = 4094u; /* too small */
    CHECK(ikc5_draft_4tap_validate(&dr, &warns) == IKC5_ERR_BUFFER_TOO_SMALL);
    dr.tap_stride_bytes = 4097u; /* misaligned */
    CHECK(ikc5_draft_4tap_validate(&dr, &warns) == IKC5_ERR_BAD_ALIGN);
    dr.tap_stride_bytes = 4096u; dr.conf_gate_x1000 = 1001u;
    CHECK(ikc5_draft_4tap_validate(&dr, &warns) == IKC5_ERR_INVALID_ARG);
}

/* =========================================================================
 * Test 6: row=1 vs row=M Speculative-Verify Argmax-Flip Contract Checker
 * ========================================================================= */

static void test_verify_parity_row1_vs_rowm(void)
{
    ikc5_verify_parity_cfg_t cfg;
    ikc5_verify_parity_report_t rep;
    ikc5_verify_batch_summary_t sum;
    float r1[8];
    float rm[8];
    float batch1[3u * 6u];
    float batchm[3u * 7u];
    uint32_t i;

    ++g_tests;

    cfg.abs_margin_tol = 1e-3;
    cfg.rel_ulp_mult = 2.0; /* [MODEL_ASSUMPTION] */
    cfg.verify_dtype = IKC5_DTYPE_FP16;
    cfg.fail_on_near_tie_stable = 0u;
    cfg.fail_on_any_flip = 1u;

    /* 1. Wide margin, stable */
    for (i = 0u; i < 8u; ++i) { r1[i] = 0.0f; rm[i] = 0.0005f; }
    r1[3] = 12.0f; rm[3] = 11.99f;
    r1[5] = 8.0f;  rm[5] = 8.01f;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.flip_class == IKC5_FLIP_NONE_STABLE && rep.passed == 1u && rep.argmax_match == 1u);
    CHECK(rep.top1_idx_row1 == 3u && rep.top2_idx_row1 == 5u);
    CHECK_NEAR(rep.margin_row1, 4.0, 1e-6);
    CHECK(rep.fp16_cast_would_flip_or_tie == 0u && rep.bf16_cast_would_flip_or_tie == 0u);

    /* 2. Quant collapse: FP32 top1=10.002 vs top2=10.000 -> BOTH round to 10.0 in FP16 */
    for (i = 0u; i < 8u; ++i) { r1[i] = 0.0f; rm[i] = 0.0f; }
    r1[2] = 10.002f; rm[2] = 10.002f;
    r1[4] = 10.000f; rm[4] = 10.000f;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.flip_class == IKC5_FLIP_QUANT_COLLAPSE && rep.fp16_cast_would_flip_or_tie == 1u);
    CHECK(rep.passed == 1u);
    cfg.fail_on_near_tie_stable = 1u;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.passed == 0u);
    cfg.fail_on_near_tie_stable = 0u;

    /* 3. BF16-specific quant collapse where FP16 is still distinct (10.03 vs 10.00) */
    r1[2] = 10.03f; rm[2] = 10.03f;
    r1[4] = 10.00f; rm[4] = 10.00f;
    cfg.verify_dtype = IKC5_DTYPE_BF16;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.fp16_cast_would_flip_or_tie == 0u && rep.bf16_cast_would_flip_or_tie == 1u);
    CHECK(rep.flip_class == IKC5_FLIP_QUANT_COLLAPSE);
    cfg.verify_dtype = IKC5_DTYPE_FP16;

    /* 4. Near-tie stable (FP32 margin within precision_bound, FP32 verify dtype) */
    cfg.verify_dtype = IKC5_DTYPE_FP32;
    r1[2] = 1.0005f; rm[2] = 1.0004f;
    r1[4] = 1.0000f; rm[4] = 1.0001f;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.flip_class == IKC5_FLIP_NEAR_TIE_STABLE && rep.passed == 1u);
    cfg.fail_on_near_tie_stable = 1u;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.passed == 0u);
    cfg.fail_on_near_tie_stable = 0u;
    cfg.verify_dtype = IKC5_DTYPE_FP16;

    /* 5. Exact tie flip (margin1 == 0.0) */
    r1[1] = 5.0f; rm[1] = 5.0f;
    r1[6] = 5.0f; rm[6] = 5.0001f;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.top1_idx_row1 == 1u && rep.top1_idx_rowm == 6u);
    CHECK(rep.flip_class == IKC5_FLIP_NEAR_TIE_EXACT && rep.passed == 0u);

    /* 6. Near-tie precision flip (margin1 = 0.01 <= 2 * ulp(10.0) = 0.015625) */
    for (i = 0u; i < 8u; ++i) { r1[i] = 0.0f; rm[i] = 0.0f; }
    r1[2] = 10.01f; rm[2] = 10.00f;
    r1[5] = 10.00f; rm[5] = 10.01f;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.flip_class == IKC5_FLIP_NEAR_TIE_PRECISION && rep.passed == 0u);
    CHECK_NEAR(rep.rowm_gap_on_row1_top1, 0.01f, 1e-6);
    cfg.fail_on_any_flip = 0u;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.passed == 1u); /* advisory mode allows precision near-tie */

    /* 7. Hard divergence ALWAYS fails closed even with fail_on_any_flip == 0 */
    r1[2] = 12.0f; rm[2] = 9.0f;
    r1[5] = 10.0f; rm[5] = 11.5f;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_OK);
    CHECK(rep.flip_class == IKC5_FLIP_HARD_DIVERGENCE && rep.passed == 0u);
    cfg.fail_on_any_flip = 1u;

    /* 8. Non-finite detection */
    rm[7] = ikc5_bits_to_f32(0x7FC00000u);
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_ERR_NON_FINITE);
    CHECK(rep.flip_class == IKC5_FLIP_NON_FINITE && rep.passed == 0u);
    rm[7] = 0.0f;

    /* 9. Structural failures leave out_report 0xA5 untouched */
    memset(&rep, 0xA5, sizeof(rep));
    CHECK(ikc5_check_verify_parity_f32(&cfg, 1u, r1, rm, &rep) == IKC5_ERR_INVALID_ARG);
    CHECK(all_a5(&rep, sizeof(rep)));
    cfg.abs_margin_tol = -0.1;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_ERR_INVALID_ARG);
    CHECK(all_a5(&rep, sizeof(rep)));
    cfg.abs_margin_tol = 1e-3;
    cfg.verify_dtype = 99u;
    CHECK(ikc5_check_verify_parity_f32(&cfg, 8u, r1, rm, &rep) == IKC5_ERR_INVALID_ARG);
    CHECK(all_a5(&rep, sizeof(rep)));
    cfg.verify_dtype = IKC5_DTYPE_FP16;

    /* 10. Non-contiguous batch checker (row1 stride=6, rowM stride=7, vocab=4) */
    memset(batch1, 0, sizeof(batch1));
    memset(batchm, 0, sizeof(batchm));
    /* Poison pad slots with NaN to ensure stride strictly skips padding! */
    batch1[4] = ikc5_bits_to_f32(0x7FC00000u);
    batchm[5] = ikc5_bits_to_f32(0x7FC00000u);
    /* Row 0: stable */
    batch1[0] = 5.0f; batch1[1] = 1.0f;
    batchm[0] = 5.0f; batchm[1] = 1.0f;
    /* Row 1: precision flip */
    batch1[6 + 0] = 10.01f; batch1[6 + 2] = 10.00f;
    batchm[7 + 0] = 10.00f; batchm[7 + 2] = 10.01f;
    /* Row 2: stable */
    batch1[12 + 3] = 8.0f; batch1[12 + 1] = 2.0f;
    batchm[14 + 3] = 8.0f; batchm[14 + 1] = 2.0f;

    CHECK(ikc5_check_verify_parity_batch_f32(&cfg, 3u, 4u, 6u, batch1, 7u, batchm, &sum) == IKC5_OK);
    CHECK(sum.num_rows == 3u && sum.flip_count == 1u && sum.near_tie_count == 1u);
    CHECK(sum.first_flip_row == 1u && sum.worst_class == IKC5_FLIP_NEAR_TIE_PRECISION && sum.passed == 0u);
    CHECK_NEAR(sum.min_margin_row1, 0.01f, 1e-6);

    memset(&sum, 0xA5, sizeof(sum));
    CHECK(ikc5_check_verify_parity_batch_f32(&cfg, 3u, 4u, 3u, batch1, 7u, batchm, &sum) == IKC5_ERR_BAD_ALIGN);
    CHECK(all_a5(&sum, sizeof(sum)));
}

int main(void)
{
    test_crc32c_and_ieee754();
    test_wht128();
    test_exl3_mul1_and_fused();
    test_moe_mul_mat_id_src2();
    test_kv_page_and_draft_4tap();
    test_verify_parity_row1_vs_rowm();

    printf("SUMMARY: tests=%lu checks=%lu failures=%lu\n", g_tests, g_checks, g_failures);
    return (g_failures == 0ul) ? 0 : 1;
}
