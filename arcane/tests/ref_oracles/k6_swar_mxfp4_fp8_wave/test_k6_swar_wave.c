/*
 * SPDX-License-Identifier: MIT-0
 *
 * test_k6_swar_wave.c — Exhaustive unit & fail-closed verification harness
 * for k6_swar_wave.{h,c} (no libm required).
 */

#include "k6_swar_wave.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

static uint64_t g_checks = 0u;
static uint64_t g_failures = 0u;
static uint64_t g_tests = 0u;

#define CHECK_COND(cond, msg)                                                   \
    do {                                                                        \
        g_checks++;                                                             \
        if (!(cond)) {                                                          \
            g_failures++;                                                       \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));   \
        }                                                                       \
    } while (0)

#define CHECK_U32_EQ(got, exp, msg)                                             \
    do {                                                                        \
        uint32_t _g = (uint32_t)(got);                                          \
        uint32_t _e = (uint32_t)(exp);                                          \
        g_checks++;                                                             \
        if (_g != _e) {                                                         \
            g_failures++;                                                       \
            fprintf(stderr, "FAIL [%s:%d]: %s (got=0x%08X exp=0x%08X)\n",      \
                    __FILE__, __LINE__, (msg), _g, _e);                         \
        }                                                                       \
    } while (0)

#define CHECK_U16_EQ(got, exp, msg)                                             \
    do {                                                                        \
        uint16_t _g = (uint16_t)(got);                                          \
        uint16_t _e = (uint16_t)(exp);                                          \
        g_checks++;                                                             \
        if (_g != _e) {                                                         \
            g_failures++;                                                       \
            fprintf(stderr, "FAIL [%s:%d]: %s (got=0x%04X exp=0x%04X)\n",      \
                    __FILE__, __LINE__, (msg), (unsigned)_g, (unsigned)_e);     \
        }                                                                       \
    } while (0)

#define CHECK_MEM_EQ(a, b, n, msg)                                              \
    do {                                                                        \
        g_checks++;                                                             \
        if (memcmp((a), (b), (n)) != 0) {                                       \
            g_failures++;                                                       \
            fprintf(stderr, "FAIL [%s:%d]: %s (memcmp mismatch, %lu bytes)\n",  \
                    __FILE__, __LINE__, (msg), (unsigned long)(n));             \
        }                                                                       \
    } while (0)

static void check_sentinel_a5(const void *buf, size_t len, const char *msg) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t i = 0u;
    int ok = 1;
    for (i = 0u; i < len; i++) {
        if (p[i] != 0xA5u) {
            ok = 0;
            break;
        }
    }
    g_checks++;
    if (!ok) {
        g_failures++;
        fprintf(stderr, "FAIL [%s:%d]: %s (byte %lu mutated to 0x%02X)\n",
                __FILE__, __LINE__, msg, (unsigned long)i, (unsigned)p[i]);
    }
}

/* =========================================================================
 * Independent FP64 Scalar Oracles (Zero libm, Completely Separate Logic)
 * ========================================================================= */

static double oracle_bits_to_f64(uint64_t b) {
    double d = 0.0;
    memcpy(&d, &b, sizeof(d));
    return d;
}

static uint32_t oracle_f32_to_bits(float f) {
    uint32_t b = 0u;
    memcpy(&b, &f, sizeof(b));
    return b;
}

static float oracle_bits_to_f32(uint32_t b) {
    float f = 0.0f;
    memcpy(&f, &b, sizeof(f));
    return f;
}

static double oracle_pow2_f64(int32_t exp2_val) {
    uint64_t biased = (uint64_t)(exp2_val + 1023);
    return oracle_bits_to_f64(biased << 52);
}

static uint32_t oracle_f64_to_f32_canon_nan(double d) {
    uint64_t b64 = 0u;
    memcpy(&b64, &d, sizeof(b64));
    if (((b64 >> 52) & 0x7FFu) == 0x7FFu && (b64 & 0x000FFFFFFFFFFFFFULL) != 0u) {
        return 0x7FC00000u;
    }
    return oracle_f32_to_bits((float)d);
}

/* Independent IEEE-754 double -> binary16 RNE conversion for exact oracle comparison. */
static uint16_t oracle_f64_to_fp16_bits(double d) {
    uint64_t b = 0u;
    uint32_t sign = 0u;
    int32_t exp = 0;
    uint64_t mant = 0u;
    int32_t h_exp = 0;

    memcpy(&b, &d, sizeof(b));
    sign = (uint32_t)((b >> 63) & 1u) << 15;
    exp  = (int32_t)((b >> 52) & 0x7FFu);
    mant = b & 0x000FFFFFFFFFFFFFULL;

    if (exp == 0x7FF) {
        if (mant != 0u) {
            return 0x7E00u; /* canonical qNaN */
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp == 0 && mant == 0u) {
        return (uint16_t)sign; /* +/-0.0 */
    }
    h_exp = (exp - 1023) + 15;
    if (h_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (h_exp <= 0) {
        /* Subnormal FP16 (all E2M1*2^-14 and E4M3FN/FNUZ exact values) */
        int32_t rshift = 1 - h_exp + 42;
        uint64_t sig = (1ULL << 52) | mant;
        if (rshift > 54) {
            return (uint16_t)sign;
        }
        {
            uint64_t q = sig >> (unsigned)rshift;
            uint64_t rem = sig & ((1ULL << (unsigned)rshift) - 1ULL);
            uint64_t half = 1ULL << (unsigned)(rshift - 1);
            if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) {
                q++;
            }
            return (uint16_t)(sign | (uint32_t)q);
        }
    }
    /* Normal FP16 (all oracle inputs here are exact with zero trailing bits) */
    {
        uint64_t q = mant >> 42;
        uint64_t rem = mant & ((1ULL << 42) - 1ULL);
        uint64_t half = 1ULL << 41;
        if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) {
            q++;
            if (q == 1024ULL) {
                q = 0ULL;
                h_exp++;
                if (h_exp >= 31) {
                    return (uint16_t)(sign | 0x7C00u);
                }
            }
        }
        return (uint16_t)(sign | ((uint32_t)h_exp << 10) | (uint32_t)q);
    }
}

static double oracle_e2m1_to_f64(uint8_t nibble) {
    static const double mag[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    uint32_t s = ((uint32_t)nibble >> 3) & 1u;
    double v = mag[nibble & 0x7u];
    if (v == 0.0) {
        return s ? -0.0 : 0.0;
    }
    return s ? -v : v;
}

static double oracle_ue8m0_to_f64(uint8_t e8m0) {
    if (e8m0 == 0xFFu) {
        return oracle_bits_to_f64(0x7FF8000000000000ULL);
    }
    return oracle_pow2_f64((int32_t)e8m0 - 127);
}

static double oracle_e4m3fn_to_f64(uint8_t code) {
    uint32_t s = ((uint32_t)code >> 7) & 1u;
    uint32_t e = ((uint32_t)code >> 3) & 0x0Fu;
    uint32_t m = (uint32_t)code & 0x07u;
    double v = 0.0;
    if (e == 15u && m == 7u) {
        return oracle_bits_to_f64(0x7FF8000000000000ULL); /* 0x7F, 0xFF = NaN */
    }
    if (e == 0u) {
        if (m == 0u) {
            return s ? -0.0 : 0.0; /* 0x80 = -0.0 */
        }
        v = (double)m * oracle_pow2_f64(-9);
    } else {
        v = (1.0 + (double)m * 0.125) * oracle_pow2_f64((int32_t)e - 7);
    }
    return s ? -v : v;
}

static double oracle_e4m3fnuz_to_f64(uint8_t code) {
    uint32_t s = ((uint32_t)code >> 7) & 1u;
    uint32_t e = ((uint32_t)code >> 3) & 0x0Fu;
    uint32_t m = (uint32_t)code & 0x07u;
    double v = 0.0;
    if (code == 0x80u) {
        return oracle_bits_to_f64(0x7FF8000000000000ULL); /* 0x80 = NaN */
    }
    if (e == 0u) {
        if (m == 0u) {
            return 0.0; /* +0.0 only, no -0.0 */
        }
        v = (double)m * oracle_pow2_f64(-10);
    } else {
        v = (1.0 + (double)m * 0.125) * oracle_pow2_f64((int32_t)e - 8);
    }
    return s ? -v : v;
}

/* =========================================================================
 * Test 1: MXFP4 Exhaustive 16 x 256 = 4,096 + Bias Fold + Lane Independence
 * ========================================================================= */

static void test_mxfp4_exhaustive_and_bias_fold(void) {
    uint32_t scale_i = 0u;
    uint32_t code = 0u;
    uint32_t lane = 0u;
    uint32_t pair = 0u;
    uint32_t count_pairs = 0u;
    uint32_t count_direct_fp16 = 0u;
    uint32_t count_direct_fp32 = 0u;
    uint16_t raw_h[8];
    uint32_t raw_f[8];
    uint32_t out_from_fp16[8];
    uint32_t out_from_swar32[8];
    uint32_t exp_bits[8];
    k6sw_folded_scale_t fs16;
    k6sw_folded_scale_t fs32;
    g_tests++;

    /* Verify scaled FP16 special patterns (subnormals +/-0.5, -0.0, +/-6.0). */
    CHECK_COND(k6sw_swar_mxfp4_x8_to_fp16_scaled_bits(0xF9807120u, raw_h) == K6SW_OK,
               "mxfp4 x8 fp16 scaled ok");
    CHECK_U16_EQ(raw_h[0], 0x0000u, "E2M1 +0.0 -> FP16 +0.0");
    CHECK_U16_EQ(raw_h[1], 0x0400u, "E2M1 +1.0 -> FP16 2^-14");
    CHECK_U16_EQ(raw_h[2], 0x0200u, "E2M1 +0.5 -> FP16 subnorm 0x0200");
    CHECK_U16_EQ(raw_h[3], 0x0E00u, "E2M1 +6.0 -> FP16 0x0E00");
    CHECK_U16_EQ(raw_h[4], 0x0000u, "E2M1 +0.0 lane4");
    CHECK_U16_EQ(raw_h[5], 0x8000u, "E2M1 -0.0 -> FP16 -0.0");
    CHECK_U16_EQ(raw_h[6], 0x8200u, "E2M1 -0.5 -> FP16 subnorm 0x8200");
    CHECK_U16_EQ(raw_h[7], 0x8E00u, "E2M1 -6.0 -> FP16 0x8E00");

    /* Exhaustive 16 x 256 = 4,096 codepoint x UE8M0 scale check (all 4 paths). */
    for (scale_i = 0u; scale_i < 256u; scale_i++) {
        uint8_t e8m0 = (uint8_t)scale_i;
        double d_scale = oracle_ue8m0_to_f64(e8m0);

        CHECK_COND(k6sw_ue8m0_fold_fp16_scale(e8m0, &fs16) == K6SW_OK,
                   "fold fp16 scale ok");
        CHECK_COND(k6sw_ue8m0_fold_fp32_scale(e8m0, &fs32) == K6SW_OK,
                   "fold fp32 scale ok");

        if (e8m0 == 0xFFu) {
            CHECK_COND(fs16.is_nan == 1u && fs16.direct_valid == 0u,
                       "UE8M0 0xFF fp16 fold flags NaN");
            CHECK_COND(fs32.is_nan == 1u && fs32.direct_valid == 0u,
                       "UE8M0 0xFF fp32 fold flags NaN");
            CHECK_U32_EQ(fs16.scale_s1_bits, K6SW_FP32_QNAN, "fp16 s1 qNaN");
            CHECK_U32_EQ(fs32.scale_s2_bits, K6SW_FP32_QNAN, "fp32 s2 qNaN");
        } else {
            uint32_t exp_direct16 = (e8m0 <= 240u) ? 1u : 0u;
            uint32_t exp_direct32 = (e8m0 <= 128u) ? 1u : 0u;
            CHECK_U32_EQ(fs16.is_nan, 0u, "finite fp16 fold not NaN");
            CHECK_U32_EQ(fs16.direct_valid, exp_direct16,
                         "fp16 direct_valid exact boundary (e8m0<=240)");
            CHECK_U32_EQ(fs32.direct_valid, exp_direct32,
                         "fp32 direct_valid exact boundary (e8m0<=128)");
            /* Split factors must ALWAYS be strictly normal IEEE-754 FP32 powers of 2. */
            {
                uint32_t e1 = (fs16.scale_s1_bits >> 23) & 0xFFu;
                uint32_t e2 = (fs16.scale_s2_bits >> 23) & 0xFFu;
                uint32_t g1 = (fs32.scale_s1_bits >> 23) & 0xFFu;
                uint32_t g2 = (fs32.scale_s2_bits >> 23) & 0xFFu;
                CHECK_COND(e1 >= 1u && e1 <= 254u && e2 >= 1u && e2 <= 254u,
                           "fp16 split scales strictly normal FP32");
                CHECK_COND(g1 >= 1u && g1 <= 254u && g2 >= 1u && g2 <= 254u,
                           "fp32 split scales strictly normal FP32");
            }
        }

        for (code = 0u; code < 16u; code++) {
            uint32_t packed = code * 0x11111111u;
            double d_val = oracle_e2m1_to_f64((uint8_t)code);
            uint32_t want_f32 = oracle_f64_to_f32_canon_nan(d_val * d_scale);
            uint16_t want_h16_sc = oracle_f64_to_fp16_bits(d_val * oracle_pow2_f64(-14));
            uint32_t want_f32_sc = oracle_f64_to_f32_canon_nan(d_val * oracle_pow2_f64(-126));
            uint32_t k = 0u;

            for (k = 0u; k < 8u; k++) {
                exp_bits[k] = want_f32;
            }

            /* Path 1: SWAR FP16 scaled + pure-integer UE8M0 apply. */
            CHECK_COND(k6sw_swar_mxfp4_x8_to_fp16_scaled_bits(packed, raw_h) == K6SW_OK,
                       "mxfp4 fp16 scaled unpack ok");
            for (k = 0u; k < 8u; k++) {
                CHECK_U16_EQ(raw_h[k], want_h16_sc, "mxfp4 fp16 scaled exact vs FP64");
            }
            CHECK_COND(k6sw_mxfp4_apply_ue8m0_from_fp16_scaled(raw_h, e8m0, out_from_fp16) == K6SW_OK,
                       "apply ue8m0 from fp16 scaled ok");
            CHECK_MEM_EQ(out_from_fp16, exp_bits, sizeof(exp_bits),
                         "mxfp4 fp16-scaled+ue8m0 memcmp == 0 vs FP64");

            /* Path 2: SWAR FP32 scaled + end-to-end UE8M0 apply. */
            CHECK_COND(k6sw_swar_mxfp4_x8_to_fp32_scaled_bits(packed, raw_f) == K6SW_OK,
                       "mxfp4 fp32 scaled unpack ok");
            for (k = 0u; k < 8u; k++) {
                CHECK_U32_EQ(raw_f[k], want_f32_sc, "mxfp4 fp32 scaled exact vs FP64");
            }
            CHECK_COND(k6sw_swar_mxfp4_x8_to_fp32_bits_ue8m0(packed, e8m0, out_from_swar32) == K6SW_OK,
                       "mxfp4 x8 to fp32 ue8m0 ok");
            CHECK_MEM_EQ(out_from_swar32, exp_bits, sizeof(exp_bits),
                         "mxfp4 fp32-scaled+ue8m0 memcmp == 0 vs FP64");

            /* Path 3: Live IEEE-754 FP32 split-scale (s1 * s2) multiply equivalence. */
            if (e8m0 != 0xFFu) {
                volatile float s1_16 = oracle_bits_to_f32(fs16.scale_s1_bits);
                volatile float s2_16 = oracle_bits_to_f32(fs16.scale_s2_bits);
                volatile float v16   = oracle_bits_to_f32(k6sw_fp16_bits_to_fp32_bits(raw_h[0]));
                volatile float prod16 = (v16 * s1_16) * s2_16;
                CHECK_U32_EQ(oracle_f32_to_bits(prod16), want_f32,
                             "live float split-scale FP16 path bit-exact");

                if (fs16.direct_valid) {
                    volatile float sd16 = oracle_bits_to_f32(fs16.scale_direct_bits);
                    volatile float pd16 = v16 * sd16;
                    CHECK_U32_EQ(oracle_f32_to_bits(pd16), want_f32,
                                 "live float direct-scale FP16 path bit-exact");
                    count_direct_fp16++;
                }

                {
                    volatile float s1_32 = oracle_bits_to_f32(fs32.scale_s1_bits);
                    volatile float s2_32 = oracle_bits_to_f32(fs32.scale_s2_bits);
                    volatile float v32   = oracle_bits_to_f32(raw_f[0]);
                    volatile float prod32 = (v32 * s1_32) * s2_32;
                    CHECK_U32_EQ(oracle_f32_to_bits(prod32), want_f32,
                                 "live float split-scale FP32 path bit-exact");
                }
                if (fs32.direct_valid) {
                    volatile float sd32 = oracle_bits_to_f32(fs32.scale_direct_bits);
                    volatile float v32  = oracle_bits_to_f32(raw_f[0]);
                    volatile float pd32 = v32 * sd32;
                    CHECK_U32_EQ(oracle_f32_to_bits(pd32), want_f32,
                                 "live float direct-scale FP32 path bit-exact");
                    count_direct_fp32++;
                }
            }
            count_pairs++;
        }
    }
    CHECK_U32_EQ(count_pairs, 4096u, "exhausted all 16 x 256 MXFP4 pairs");
    CHECK_U32_EQ(count_direct_fp16, 16u * 241u, "checked all FP16 direct-valid scales");
    CHECK_U32_EQ(count_direct_fp32, 16u * 129u, "checked all FP32 direct-valid scales");

    /* Confirm 2-code/dword SWAR MXFP4 unpacker matches FP64 oracle across all 256 bytes. */
    for (pair = 0u; pair < 256u; pair++) {
        uint32_t packed2 = k6sw_swar_mxfp4_pair_to_fp16x2_scaled(pair);
        uint16_t lo_got = (uint16_t)(packed2 & 0xFFFFu);
        uint16_t hi_got = (uint16_t)((packed2 >> 16) & 0xFFFFu);
        uint16_t lo_exp = oracle_f64_to_fp16_bits(oracle_e2m1_to_f64((uint8_t)(pair & 0x0Fu)) * oracle_pow2_f64(-14));
        uint16_t hi_exp = oracle_f64_to_fp16_bits(oracle_e2m1_to_f64((uint8_t)((pair >> 4) & 0x0Fu)) * oracle_pow2_f64(-14));
        CHECK_U16_EQ(lo_got, lo_exp, "pair fp16x2 lo nibble exact");
        CHECK_U16_EQ(hi_got, hi_exp, "pair fp16x2 hi nibble exact");
    }

    /* All 8 nibble lanes independence sweep against varied poison neighbors. */
    for (lane = 0u; lane < 8u; lane++) {
        uint32_t base = 0xF871E962u;
        for (code = 0u; code < 16u; code++) {
            uint32_t mask = 0x0Fu << (lane * 4u);
            uint32_t packed = (base & ~mask) | (code << (lane * 4u));
            uint32_t j = 0u;
            CHECK_COND(k6sw_swar_mxfp4_x8_to_fp16_scaled_bits(packed, raw_h) == K6SW_OK,
                       "mxfp4 lane indep fp16 ok");
            CHECK_COND(k6sw_swar_mxfp4_x8_to_fp32_scaled_bits(packed, raw_f) == K6SW_OK,
                       "mxfp4 lane indep fp32 ok");
            for (j = 0u; j < 8u; j++) {
                uint8_t nib = (uint8_t)((packed >> (j * 4u)) & 0x0Fu);
                double dv = oracle_e2m1_to_f64(nib);
                CHECK_U16_EQ(raw_h[j], oracle_f64_to_fp16_bits(dv * oracle_pow2_f64(-14)),
                             "mxfp4 fp16 nibble lane independent");
                CHECK_U32_EQ(raw_f[j], oracle_f64_to_f32_canon_nan(dv * oracle_pow2_f64(-126)),
                             "mxfp4 fp32 nibble lane independent");
            }
        }
    }

    /* Full 32-element block decode + reject_nan_scale sentinel protection. */
    {
        uint8_t block[K6SW_MXFP4_BLOCK_BYTES];
        uint32_t out32[K6SW_MXFP4_BLOCK_ELEMS];
        uint32_t exp32[K6SW_MXFP4_BLOCK_ELEMS];
        static const uint8_t test_scales[] = { 0u, 1u, 113u, 127u, 128u, 129u, 240u, 241u, 252u, 253u, 254u, 255u };
        size_t si = 0u;
        size_t bi = 0u;
        for (bi = 0u; bi < 16u; bi++) {
            block[1u + bi] = (uint8_t)(((2u * bi + 1u) << 4) | (2u * bi & 0x0Fu));
        }
        for (si = 0u; si < sizeof(test_scales); si++) {
            uint8_t sc = test_scales[si];
            double ds = oracle_ue8m0_to_f64(sc);
            block[0] = sc;
            for (bi = 0u; bi < 16u; bi++) {
                uint8_t b = block[1u + bi];
                exp32[2u * bi]      = oracle_f64_to_f32_canon_nan(oracle_e2m1_to_f64((uint8_t)(b & 0x0Fu)) * ds);
                exp32[2u * bi + 1u] = oracle_f64_to_f32_canon_nan(oracle_e2m1_to_f64((uint8_t)((b >> 4) & 0x0Fu)) * ds);
            }
            memset(out32, 0xA5, sizeof(out32));
            CHECK_COND(k6sw_mxfp4_decode_block32_fp32_bits(block, 0u, out32) == K6SW_OK,
                       "block32 decode ok");
            CHECK_MEM_EQ(out32, exp32, sizeof(exp32), "block32 memcmp == 0 vs FP64");
        }
        /* Strict NaN rejection leaves 0xA5 sentinel untouched. */
        block[0] = 0xFFu;
        memset(out32, 0xA5, sizeof(out32));
        CHECK_COND(k6sw_mxfp4_decode_block32_fp32_bits(block, 1u, out32) == K6SW_ERR_NAN_SCALE,
                   "block32 strict NaN scale rejected");
        check_sentinel_a5(out32, sizeof(out32), "block32 NaN reject preserves 0xA5");
    }

    /* Null checks for MXFP4 entrypoints. */
    CHECK_COND(k6sw_swar_mxfp4_x8_to_fp16_scaled_bits(0u, NULL) == K6SW_ERR_NULL_PTR, "null fp16");
    CHECK_COND(k6sw_swar_mxfp4_x8_to_fp32_scaled_bits(0u, NULL) == K6SW_ERR_NULL_PTR, "null fp32");
    CHECK_COND(k6sw_ue8m0_fold_fp16_scale(127u, NULL) == K6SW_ERR_NULL_PTR, "null fold16");
    CHECK_COND(k6sw_ue8m0_fold_fp32_scale(127u, NULL) == K6SW_ERR_NULL_PTR, "null fold32");
    CHECK_COND(k6sw_mxfp4_apply_ue8m0_from_fp16_scaled(NULL, 127u, raw_f) == K6SW_ERR_NULL_PTR, "null apply src");
    CHECK_COND(k6sw_mxfp4_apply_ue8m0_from_fp16_scaled(raw_h, 127u, NULL) == K6SW_ERR_NULL_PTR, "null apply dst");
    CHECK_COND(k6sw_swar_mxfp4_x8_to_fp32_bits_ue8m0(0u, 127u, NULL) == K6SW_ERR_NULL_PTR, "null x8 ue8m0");
    {
        uint8_t dummy_blk[K6SW_MXFP4_BLOCK_BYTES];
        uint32_t dummy_out32[K6SW_MXFP4_BLOCK_ELEMS];
        memset(dummy_blk, 0, sizeof(dummy_blk));
        memset(dummy_out32, 0, sizeof(dummy_out32));
        CHECK_COND(k6sw_mxfp4_decode_block32_fp32_bits(NULL, 0u, dummy_out32) == K6SW_ERR_NULL_PTR, "null block src");
        CHECK_COND(k6sw_mxfp4_decode_block32_fp32_bits(dummy_blk, 0u, NULL) == K6SW_ERR_NULL_PTR, "null block dst");
    }
}

/* =========================================================================
 * Test 2: FP8 Exhaustive E4M3FN (256) + E4M3FNUZ (256) + Lane Independence
 * ========================================================================= */

static void test_fp8_exhaustive_dialect(k6sw_fp8_dialect_t dialect) {
    uint32_t is_fnuz = (dialect == K6SW_FP8_DIALECT_E4M3FNUZ) ? 1u : 0u;
    uint32_t c = 0u;
    uint32_t lane = 0u;
    uint32_t f16_scale_bits = 0u;
    uint32_t f32_scale_bits = 0u;
    double d_inv16 = oracle_pow2_f64(is_fnuz ? -7 : -8);
    double d_inv32 = oracle_pow2_f64(is_fnuz ? -119 : -120);
    float f16_scale = 0.0f;
    float f32_scale = 0.0f;

    CHECK_COND(k6sw_fp8_dialect_scale_bits(dialect, &f16_scale_bits, &f32_scale_bits) == K6SW_OK,
               "fp8 dialect scale bits ok");
    CHECK_U32_EQ(f16_scale_bits, is_fnuz ? 0x43000000u : 0x43800000u,
                 "fp8 fp16 fold scale factor bits exact");
    CHECK_U32_EQ(f32_scale_bits, is_fnuz ? 0x7B000000u : 0x7B800000u,
                 "fp8 fp32 fold scale factor bits exact");
    f16_scale = oracle_bits_to_f32(f16_scale_bits);
    f32_scale = oracle_bits_to_f32(f32_scale_bits);

    /* Exhaust all 256 encodings across all 4 byte lanes (x4) and both lanes (x2). */
    for (c = 0u; c < 256u; c++) {
        uint8_t byte = (uint8_t)c;
        double dv = is_fnuz ? oracle_e4m3fnuz_to_f64(byte) : oracle_e4m3fn_to_f64(byte);
        uint16_t want_h16    = oracle_f64_to_fp16_bits(dv);
        uint16_t want_h16_sc = oracle_f64_to_fp16_bits(dv * d_inv16);
        uint32_t want_f32    = oracle_f64_to_f32_canon_nan(dv);
        uint32_t want_f32_sc = oracle_f64_to_f32_canon_nan(dv * d_inv32);

        /* x4 lane independence (sweep byte into each of the 4 byte lanes). */
        for (lane = 0u; lane < 4u; lane++) {
            uint32_t base = 0xFF807F01u; /* mixes NaN/-0/+240/subnormal neighbors */
            uint32_t mask = 0xFFu << (lane * 8u);
            uint32_t packed4 = (base & ~mask) | (c << (lane * 8u));
            uint16_t got_h16[4];
            uint16_t got_h16_sc[4];
            uint32_t got_f32[4];
            uint32_t got_f32_sc[4];
            uint32_t j = 0u;

            CHECK_COND(k6sw_swar_fp8_x4_to_fp16_bits(packed4, dialect, dialect, got_h16) == K6SW_OK,
                       "fp8 x4 fp16 ok");
            CHECK_COND(k6sw_swar_fp8_x4_to_fp16_scaled_bits(packed4, dialect, dialect, got_h16_sc) == K6SW_OK,
                       "fp8 x4 fp16 scaled ok");
            CHECK_COND(k6sw_swar_fp8_x4_to_fp32_bits(packed4, dialect, dialect, got_f32) == K6SW_OK,
                       "fp8 x4 fp32 ok");
            CHECK_COND(k6sw_swar_fp8_x4_to_fp32_scaled_bits(packed4, dialect, dialect, got_f32_sc) == K6SW_OK,
                       "fp8 x4 fp32 scaled ok");

            CHECK_U16_EQ(got_h16[lane], want_h16, "fp8 x4 fp16 unscaled lane exact");
            CHECK_U16_EQ(got_h16_sc[lane], want_h16_sc, "fp8 x4 fp16 scaled lane exact");
            CHECK_U32_EQ(got_f32[lane], want_f32, "fp8 x4 fp32 unscaled lane exact");
            CHECK_U32_EQ(got_f32_sc[lane], want_f32_sc, "fp8 x4 fp32 scaled lane exact");

            /* Live float scale-fold check on unscaled value. */
            {
                volatile float vh = oracle_bits_to_f32(k6sw_fp16_bits_to_fp32_bits(got_h16_sc[lane]));
                volatile float vf = oracle_bits_to_f32(got_f32_sc[lane]);
                volatile float ph = vh * f16_scale;
                volatile float pf = vf * f32_scale;
                CHECK_U32_EQ(oracle_f32_to_bits(ph), want_f32, "fp8 scaled fp16 * fold == FP64");
                CHECK_U32_EQ(oracle_f32_to_bits(pf), want_f32, "fp8 scaled fp32 * fold == FP64");
            }

            /* Confirm all 3 neighbor lanes unaffected by current lane. */
            for (j = 0u; j < 4u; j++) {
                uint8_t nb = (uint8_t)((packed4 >> (j * 8u)) & 0xFFu);
                double ndv = is_fnuz ? oracle_e4m3fnuz_to_f64(nb) : oracle_e4m3fn_to_f64(nb);
                CHECK_U16_EQ(got_h16[j], oracle_f64_to_fp16_bits(ndv), "fp8 x4 neighbor fp16 intact");
                CHECK_U32_EQ(got_f32[j], oracle_f64_to_f32_canon_nan(ndv), "fp8 x4 neighbor fp32 intact");
            }
        }

        /* x2 lane independence (both lanes 0 and 1, poison in neighbor and high 16b). */
        for (lane = 0u; lane < 2u; lane++) {
            uint32_t base2 = 0xDEAD807Fu;
            uint32_t mask2 = 0xFFu << (lane * 8u);
            uint32_t packed2 = (base2 & ~mask2) | (c << (lane * 8u));
            uint32_t got_h16x2 = 0u;
            uint32_t got_f32x2[2];
            uint16_t h_lane = 0u;
            uint8_t nb0 = (uint8_t)(packed2 & 0xFFu);
            uint8_t nb1 = (uint8_t)((packed2 >> 8) & 0xFFu);
            double d0 = is_fnuz ? oracle_e4m3fnuz_to_f64(nb0) : oracle_e4m3fn_to_f64(nb0);
            double d1 = is_fnuz ? oracle_e4m3fnuz_to_f64(nb1) : oracle_e4m3fn_to_f64(nb1);

            CHECK_COND(k6sw_swar_fp8_x2_to_fp16x2_scaled_bits(packed2, dialect, dialect, &got_h16x2) == K6SW_OK,
                       "fp8 x2 fp16x2 scaled ok");
            h_lane = (uint16_t)((got_h16x2 >> (lane * 16u)) & 0xFFFFu);
            CHECK_U16_EQ(h_lane, want_h16_sc, "fp8 x2 fp16x2 scaled lane exact");
            CHECK_U16_EQ((uint16_t)(got_h16x2 & 0xFFFFu), oracle_f64_to_fp16_bits(d0 * d_inv16), "fp8 x2 lo intact");
            CHECK_U16_EQ((uint16_t)((got_h16x2 >> 16) & 0xFFFFu), oracle_f64_to_fp16_bits(d1 * d_inv16), "fp8 x2 hi intact");

            CHECK_COND(k6sw_swar_fp8_x2_to_fp32_bits(packed2, dialect, dialect, got_f32x2) == K6SW_OK,
                       "fp8 x2 fp32 ok");
            CHECK_U32_EQ(got_f32x2[lane], want_f32, "fp8 x2 fp32 lane exact");
            CHECK_U32_EQ(got_f32x2[0], oracle_f64_to_f32_canon_nan(d0), "fp8 x2 fp32 lo intact");
            CHECK_U32_EQ(got_f32x2[1], oracle_f64_to_f32_canon_nan(d1), "fp8 x2 fp32 hi intact");
        }
    }
}

static void test_fp8_both_dialects_and_fail_closed(void) {
    uint32_t fn_out[4];
    uint32_t fnuz_out[4];
    uint16_t h16_sentinel[4];
    uint32_t f32_sentinel[4];
    uint32_t f32x2_sentinel[2];
    uint32_t h16x2_sentinel = 0xA5A5A5A5u;
    uint32_t sc16_sent = 0xA5A5A5A5u;
    uint32_t sc32_sent = 0xA5A5A5A5u;
    size_t i = 0u;
    g_tests++;

    test_fp8_exhaustive_dialect(K6SW_FP8_DIALECT_E4M3FN);
    test_fp8_exhaustive_dialect(K6SW_FP8_DIALECT_E4M3FNUZ);

    /* Explicit semantic divergence spot-checks (0x38, 0x7E, 0x7F, 0x80, 0xFF). */
    CHECK_COND(k6sw_swar_fp8_x4_to_fp32_bits(0xFF807F38u,
               K6SW_FP8_DIALECT_E4M3FN, K6SW_FP8_DIALECT_E4M3FN, fn_out) == K6SW_OK,
               "fn spot ok");
    CHECK_COND(k6sw_swar_fp8_x4_to_fp32_bits(0xFF807F38u,
               K6SW_FP8_DIALECT_E4M3FNUZ, K6SW_FP8_DIALECT_E4M3FNUZ, fnuz_out) == K6SW_OK,
               "fnuz spot ok");
    CHECK_U32_EQ(fn_out[0],   0x3F800000u, "FN 0x38 == +1.0");
    CHECK_U32_EQ(fnuz_out[0], 0x3F000000u, "FNUZ 0x38 == +0.5 (2x diff)");
    CHECK_U32_EQ(fn_out[1],   K6SW_FP32_QNAN, "FN 0x7F == NaN");
    CHECK_U32_EQ(fnuz_out[1], 0x43700000u, "FNUZ 0x7F == +240.0");
    CHECK_U32_EQ(fn_out[2],   0x80000000u, "FN 0x80 == -0.0");
    CHECK_U32_EQ(fnuz_out[2], K6SW_FP32_QNAN, "FNUZ 0x80 == NaN");
    CHECK_U32_EQ(fn_out[3],   K6SW_FP32_QNAN, "FN 0xFF == NaN");
    CHECK_U32_EQ(fnuz_out[3], 0xC3700000u, "FNUZ 0xFF == -240.0");

    /* Fail-closed dialect tag negative matrix leaving 0xA5 sentinels untouched. */
    {
        struct bad_case {
            k6sw_fp8_dialect_t src;
            k6sw_fp8_dialect_t expected;
            k6sw_status_t      want;
        };
        static const struct bad_case cases[] = {
            { K6SW_FP8_DIALECT_E4M3FN,    K6SW_FP8_DIALECT_E4M3FNUZ,  K6SW_ERR_DIALECT_MISMATCH },
            { K6SW_FP8_DIALECT_E4M3FNUZ,  K6SW_FP8_DIALECT_E4M3FN,    K6SW_ERR_DIALECT_MISMATCH },
            { K6SW_FP8_DIALECT_NONE,      K6SW_FP8_DIALECT_E4M3FN,    K6SW_ERR_MISSING_DIALECT },
            { K6SW_FP8_DIALECT_E4M3FN,    K6SW_FP8_DIALECT_NONE,      K6SW_ERR_MISSING_DIALECT },
            { K6SW_FP8_DIALECT_NONE,      K6SW_FP8_DIALECT_NONE,      K6SW_ERR_MISSING_DIALECT },
            { K6SW_FP8_DIALECT_AMBIGUOUS, K6SW_FP8_DIALECT_E4M3FN,    K6SW_ERR_AMBIGUOUS_DIALECT },
            { K6SW_FP8_DIALECT_E4M3FNUZ,  K6SW_FP8_DIALECT_AMBIGUOUS, K6SW_ERR_AMBIGUOUS_DIALECT },
            { K6SW_FP8_DIALECT_AMBIGUOUS, K6SW_FP8_DIALECT_AMBIGUOUS, K6SW_ERR_AMBIGUOUS_DIALECT },
            { (k6sw_fp8_dialect_t)99u,    K6SW_FP8_DIALECT_E4M3FN,    K6SW_ERR_UNKNOWN_DIALECT },
            { K6SW_FP8_DIALECT_E4M3FN,    (k6sw_fp8_dialect_t)42u,    K6SW_ERR_UNKNOWN_DIALECT }
        };
        for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
            k6sw_fp8_dialect_t s = cases[i].src;
            k6sw_fp8_dialect_t e = cases[i].expected;
            k6sw_status_t w = cases[i].want;

            CHECK_COND(k6sw_validate_fp8_dialect(s, e) == w, "validate_fp8_dialect status");

            h16x2_sentinel = 0xA5A5A5A5u;
            CHECK_COND(k6sw_swar_fp8_x2_to_fp16x2_scaled_bits(0xFF807F38u, s, e, &h16x2_sentinel) == w,
                       "x2 fp16x2 rejects bad tag");
            check_sentinel_a5(&h16x2_sentinel, sizeof(h16x2_sentinel), "x2 fp16x2 sentinel intact");

            memset(h16_sentinel, 0xA5, sizeof(h16_sentinel));
            CHECK_COND(k6sw_swar_fp8_x4_to_fp16_scaled_bits(0xFF807F38u, s, e, h16_sentinel) == w,
                       "x4 fp16 scaled rejects bad tag");
            check_sentinel_a5(h16_sentinel, sizeof(h16_sentinel), "x4 fp16 scaled sentinel intact");

            memset(h16_sentinel, 0xA5, sizeof(h16_sentinel));
            CHECK_COND(k6sw_swar_fp8_x4_to_fp16_bits(0xFF807F38u, s, e, h16_sentinel) == w,
                       "x4 fp16 unscaled rejects bad tag");
            check_sentinel_a5(h16_sentinel, sizeof(h16_sentinel), "x4 fp16 unscaled sentinel intact");

            memset(f32_sentinel, 0xA5, sizeof(f32_sentinel));
            CHECK_COND(k6sw_swar_fp8_x4_to_fp32_scaled_bits(0xFF807F38u, s, e, f32_sentinel) == w,
                       "x4 fp32 scaled rejects bad tag");
            check_sentinel_a5(f32_sentinel, sizeof(f32_sentinel), "x4 fp32 scaled sentinel intact");

            memset(f32x2_sentinel, 0xA5, sizeof(f32x2_sentinel));
            CHECK_COND(k6sw_swar_fp8_x2_to_fp32_bits(0xFF807F38u, s, e, f32x2_sentinel) == w,
                       "x2 fp32 rejects bad tag");
            check_sentinel_a5(f32x2_sentinel, sizeof(f32x2_sentinel), "x2 fp32 sentinel intact");

            memset(f32_sentinel, 0xA5, sizeof(f32_sentinel));
            CHECK_COND(k6sw_swar_fp8_x4_to_fp32_bits(0xFF807F38u, s, e, f32_sentinel) == w,
                       "x4 fp32 rejects bad tag");
            check_sentinel_a5(f32_sentinel, sizeof(f32_sentinel), "x4 fp32 sentinel intact");
        }
    }

    /* Scale bits helper rejects NONE / AMBIGUOUS / unknown leaving sentinel untouched. */
    sc16_sent = 0xA5A5A5A5u;
    sc32_sent = 0xA5A5A5A5u;
    CHECK_COND(k6sw_fp8_dialect_scale_bits(K6SW_FP8_DIALECT_NONE, &sc16_sent, &sc32_sent) == K6SW_ERR_MISSING_DIALECT,
               "scale_bits rejects NONE");
    CHECK_COND(k6sw_fp8_dialect_scale_bits(K6SW_FP8_DIALECT_AMBIGUOUS, &sc16_sent, &sc32_sent) == K6SW_ERR_AMBIGUOUS_DIALECT,
               "scale_bits rejects AMBIGUOUS");
    CHECK_COND(k6sw_fp8_dialect_scale_bits((k6sw_fp8_dialect_t)77u, &sc16_sent, &sc32_sent) == K6SW_ERR_UNKNOWN_DIALECT,
               "scale_bits rejects unknown");
    check_sentinel_a5(&sc16_sent, sizeof(sc16_sent), "sc16 sentinel intact");
    check_sentinel_a5(&sc32_sent, sizeof(sc32_sent), "sc32 sentinel intact");

    /* Null checks for FP8 APIs. */
    CHECK_COND(k6sw_fp8_dialect_scale_bits(K6SW_FP8_DIALECT_E4M3FN, NULL, &sc32_sent) == K6SW_ERR_NULL_PTR, "null sc16");
    CHECK_COND(k6sw_fp8_dialect_scale_bits(K6SW_FP8_DIALECT_E4M3FN, &sc16_sent, NULL) == K6SW_ERR_NULL_PTR, "null sc32");
    CHECK_COND(k6sw_swar_fp8_x2_to_fp16x2_scaled_bits(0u, K6SW_FP8_DIALECT_E4M3FN, K6SW_FP8_DIALECT_E4M3FN, NULL) == K6SW_ERR_NULL_PTR, "null x2h");
    CHECK_COND(k6sw_swar_fp8_x4_to_fp16_scaled_bits(0u, K6SW_FP8_DIALECT_E4M3FN, K6SW_FP8_DIALECT_E4M3FN, NULL) == K6SW_ERR_NULL_PTR, "null x4hs");
    CHECK_COND(k6sw_swar_fp8_x4_to_fp16_bits(0u, K6SW_FP8_DIALECT_E4M3FN, K6SW_FP8_DIALECT_E4M3FN, NULL) == K6SW_ERR_NULL_PTR, "null x4h");
    CHECK_COND(k6sw_swar_fp8_x4_to_fp32_scaled_bits(0u, K6SW_FP8_DIALECT_E4M3FN, K6SW_FP8_DIALECT_E4M3FN, NULL) == K6SW_ERR_NULL_PTR, "null x4fs");
    CHECK_COND(k6sw_swar_fp8_x2_to_fp32_bits(0u, K6SW_FP8_DIALECT_E4M3FN, K6SW_FP8_DIALECT_E4M3FN, NULL) == K6SW_ERR_NULL_PTR, "null x2f");
    CHECK_COND(k6sw_swar_fp8_x4_to_fp32_bits(0u, K6SW_FP8_DIALECT_E4M3FN, K6SW_FP8_DIALECT_E4M3FN, NULL) == K6SW_ERR_NULL_PTR, "null x4f");
}

/* =========================================================================
 * Test 3: Runtime xe_core_count 2-K-Slice/SG Wave-Folding Planner
 * ========================================================================= */

static void verify_full_k_coverage(const k6sw_wave_plan_t *plan) {
    uint64_t n = plan->total_k_tiles;
    uint8_t *seen_k = NULL;
    uint32_t *seen_xc = NULL;
    uint64_t t = 0u;
    uint64_t covered = 0u;
    uint32_t prev_end = 0u;

    /* For moderate plans, exhaustively check every single K element & bijection. */
    if (plan->k_dim <= 131072u && n <= 8192u) {
        seen_k = (uint8_t *)calloc((size_t)plan->k_dim, 1u);
        seen_xc = (uint32_t *)calloc((size_t)plan->xe_core_count, sizeof(uint32_t));
        CHECK_COND(seen_k != NULL && seen_xc != NULL, "calloc coverage arrays");
        if (seen_k == NULL || seen_xc == NULL) {
            free(seen_k);
            free(seen_xc);
            return;
        }

        for (t = 0u; t < n; t++) {
            k6sw_k_slice_t s;
            k6sw_k_slice_t inv;
            uint32_t valid = 0u;
            uint32_t k = 0u;

            CHECK_COND(k6sw_wave_map_tile(plan, t, &s) == K6SW_OK, "map_tile ok");
            CHECK_COND(s.tile_id == t, "tile_id echo");
            CHECK_COND(s.wave < plan->num_waves, "wave in range");
            CHECK_COND(s.xe_core < plan->xe_core_count, "xe_core strictly < runtime count");
            CHECK_COND(s.wg_in_xc < plan->wg_per_xc, "wg_in_xc in range");
            CHECK_COND(s.sg_in_wg < plan->sg_per_wg, "sg_in_wg in range");
            CHECK_COND(s.global_sg < plan->active_sgs_per_wave, "global_sg in range");
            CHECK_COND(s.slice_slot < plan->max_k_slices_per_sg && s.slice_slot < 2u,
                       "slice_slot respects <= 2 cap");
            CHECK_COND(s.k_start < s.k_end && s.k_end <= plan->k_dim, "slice bounds valid");
            CHECK_COND((s.k_end - s.k_start) <= plan->k_tile, "slice len <= k_tile");
            CHECK_U32_EQ(s.k_start, prev_end, "contiguous zero-gap/zero-overlap K start");
            prev_end = s.k_end;

            for (k = s.k_start; k < s.k_end; k++) {
                CHECK_COND(seen_k[k] == 0u, "no K element overlap");
                seen_k[k] = 1u;
                covered++;
            }
            seen_xc[s.xe_core]++;

            /* Exact inverse bijection check via lookup_slot. */
            memset(&inv, 0xA5, sizeof(inv));
            CHECK_COND(k6sw_wave_lookup_slot(plan, s.wave, s.global_sg, s.slice_slot,
                                             &valid, &inv) == K6SW_OK,
                       "lookup_slot active ok");
            CHECK_U32_EQ(valid, 1u, "lookup_slot valid == 1");
            CHECK_MEM_EQ(&s, &inv, sizeof(s), "map_tile <-> lookup_slot bijection");
        }
        CHECK_COND(covered == (uint64_t)plan->k_dim && prev_end == plan->k_dim,
                   "100% K coverage exact");

        /* When enough tiles exist for wave 0 WGs, every runtime Xe-core must get work. */
        if (n >= (uint64_t)plan->xe_core_count * (uint64_t)plan->sg_per_wg) {
            uint32_t xc = 0u;
            for (xc = 0u; xc < plan->xe_core_count; xc++) {
                CHECK_COND(seen_xc[xc] > 0u, "all runtime Xe-cores utilized");
            }
        }

        /* Check idle tail slot behavior on last wave if not full. */
        if (plan->last_wave_tiles < plan->slices_per_wave_cap) {
            uint32_t last_w = plan->num_waves - 1u;
            uint32_t tail_slot = plan->last_wave_tiles / plan->active_sgs_per_wave;
            uint32_t tail_sg   = plan->last_wave_tiles % plan->active_sgs_per_wave;
            uint32_t valid = 99u;
            k6sw_k_slice_t inv;
            memset(&inv, 0xA5, sizeof(inv));
            CHECK_COND(k6sw_wave_lookup_slot(plan, last_w, tail_sg, tail_slot,
                                             &valid, &inv) == K6SW_OK,
                       "lookup_slot tail idle ok");
            CHECK_U32_EQ(valid, 0u, "tail idle slot valid == 0");
            check_sentinel_a5(&inv, sizeof(inv), "tail idle slot leaves out_slice 0xA5");
        }

        free(seen_k);
        free(seen_xc);
    }
}

static void test_wave_folding_planner(void) {
    static const uint32_t xe_counts[] = {
        K6SW_XE_CORES_B70,        /* 32: B70 */
        K6SW_XE_CORES_B580_B65S,  /* 20: B580 / B65 Super */
        K6SW_XE_CORES_B50,        /* 16: B50 */
        1u,
        7u,
        64u,
        1024u
    };
    static const uint32_t k_dims[] = { 1u, 31u, 32u, 33u, 127u, 2048u, 4096u, 4097u, 8192u };
    size_t xi = 0u;
    size_t ki = 0u;
    k6sw_wave_config_t cfg;
    k6sw_wave_plan_t plan;
    k6sw_k_slice_t sl;
    uint32_t valid = 0u;
    g_tests++;

    /* Matrix sweep across 32, 20, 16, 1, 7, 64, 1024 Xe-cores. */
    for (xi = 0u; xi < sizeof(xe_counts) / sizeof(xe_counts[0]); xi++) {
        uint32_t xcs = xe_counts[xi];
        for (ki = 0u; ki < sizeof(k_dims) / sizeof(k_dims[0]); ki++) {
            memset(&cfg, 0, sizeof(cfg));
            cfg.xe_core_count       = xcs;
            cfg.sg_per_wg           = 4u;
            cfg.simd_size           = 16u;
            cfg.grf_count           = 128u;
            cfg.wg_per_xc_hint      = (xcs == 20u) ? 2u : 1u;
            cfg.max_k_slices_per_sg = 0u; /* default 2 */
            cfg.k_dim               = k_dims[ki];
            cfg.k_tile              = 0u; /* default 32 */

            memset(&plan, 0xA5, sizeof(plan));
            CHECK_COND(k6sw_wave_plan_dispatch(&cfg, &plan) == K6SW_OK,
                       "wave plan matrix ok");
            CHECK_U32_EQ(plan.xe_core_count, xcs, "plan echoes runtime xe_core_count");
            CHECK_U32_EQ(plan.max_k_slices_per_sg, 2u, "default max_k_slices_per_sg == 2");
            CHECK_COND(plan.effective_k_slices_per_sg >= 1u && plan.effective_k_slices_per_sg <= 2u,
                       "effective_k_slices_per_sg in [1..2]");
            CHECK_COND(plan.wave_occupancy_bp <= 10000u, "occupancy <= 10000 bp");
            verify_full_k_coverage(&plan);
        }
    }

    /* Spot-check 2-K-slice/SG wave folding vs 1-K-slice/SG on B70 (32) and B580 (20). */
    memset(&cfg, 0, sizeof(cfg));
    cfg.xe_core_count = 32u;
    cfg.sg_per_wg = 4u;
    cfg.simd_size = 16u;
    cfg.grf_count = 256u; /* wg_size = 64 <= 512: valid */
    cfg.wg_per_xc_hint = 1u;
    cfg.max_k_slices_per_sg = 2u;
    cfg.k_dim = 8192u; /* 256 tiles == 128 SGs * 2 slices/SG => 1 full wave! */
    cfg.k_tile = 32u;
    CHECK_COND(k6sw_wave_plan_dispatch(&cfg, &plan) == K6SW_OK, "B70 2-slice wave fold ok");
    CHECK_U32_EQ(plan.num_waves, 1u, "B70 8192/32 fits in 1 wave @ 2 slices/SG");
    CHECK_U32_EQ(plan.effective_k_slices_per_sg, 2u, "B70 folds 2 slices/SG");
    CHECK_U32_EQ(plan.last_wave_dual_slice_sgs, 128u, "all 128 SGs hold 2 slices");
    CHECK_U32_EQ(plan.wave_occupancy_bp, 10000u, "B70 100.00% wave occupancy");

    /* Same workload on 20-core B580/B65 Super -> 80 SGs, 160 cap => 2 waves (96 tail tiles). */
    cfg.xe_core_count = 20u;
    CHECK_COND(k6sw_wave_plan_dispatch(&cfg, &plan) == K6SW_OK, "B580 2-slice wave fold ok");
    CHECK_U32_EQ(plan.active_sgs_per_wave, 80u, "B580 80 SGs/wave");
    CHECK_U32_EQ(plan.slices_per_wave_cap, 160u, "B580 160 slices/wave cap");
    CHECK_U32_EQ(plan.num_waves, 2u, "B580 256 tiles takes 2 waves");
    CHECK_U32_EQ(plan.last_wave_tiles, 96u, "B580 wave 1 has 96 tiles");
    CHECK_U32_EQ(plan.last_wave_active_sgs, 80u, "B580 wave 1 keeps all 80 SGs busy");
    CHECK_U32_EQ(plan.last_wave_dual_slice_sgs, 16u, "B580 wave 1 gives 16 SGs a 2nd slice");
    CHECK_U32_EQ(plan.wave_occupancy_bp, 8000u, "B580 256/320 == 8000 bp");

    /* Same workload on 16-core B50 with 1 slice/SG vs 2 slices/SG. */
    cfg.xe_core_count = 16u;
    cfg.max_k_slices_per_sg = 1u;
    CHECK_COND(k6sw_wave_plan_dispatch(&cfg, &plan) == K6SW_OK, "B50 1-slice ok");
    CHECK_U32_EQ(plan.num_waves, 4u, "B50 1-slice takes 4 waves");
    cfg.max_k_slices_per_sg = 2u;
    CHECK_COND(k6sw_wave_plan_dispatch(&cfg, &plan) == K6SW_OK, "B50 2-slice ok");
    CHECK_U32_EQ(plan.num_waves, 2u, "B50 2-slice halves wave count to 2");

    /* Overflow-safe UINT32_MAX k_dim test. */
    cfg.xe_core_count = 1024u;
    cfg.sg_per_wg = 64u;
    cfg.simd_size = 16u;
    cfg.grf_count = 128u; /* wg_size = 1024: legal for GRF=128 */
    cfg.wg_per_xc_hint = 16u;
    cfg.k_dim = UINT32_MAX;
    cfg.k_tile = 32u;
    CHECK_COND(k6sw_wave_plan_dispatch(&cfg, &plan) == K6SW_OK, "UINT32_MAX k_dim safe");
    CHECK_COND(plan.total_k_tiles == 134217728ULL, "ceil((2^32-1)/32) == 2^27");
    CHECK_U32_EQ(plan.tail_k_elems, 31u, "tail of UINT32_MAX mod 32 == 31");
    CHECK_COND(k6sw_wave_map_tile(&plan, plan.total_k_tiles - 1u, &sl) == K6SW_OK, "last huge tile ok");
    CHECK_U32_EQ(sl.k_end, UINT32_MAX, "last huge tile ends exactly at UINT32_MAX");
    CHECK_U32_EQ(sl.k_start, UINT32_MAX - 31u, "last huge tile start exact");

    /* grf==256 && wg_size > 512 (0x78000013) guard checks + boundary allows. */
    CHECK_COND(k6sw_check_xe2_launch(256u, 16u, 512u) == K6SW_OK, "GRF256 SIMD16 WG512 allowed");
    CHECK_COND(k6sw_check_xe2_launch(256u, 16u, 513u) == K6SW_ERR_XE2_GRF256_WG512, "GRF256 SIMD16 WG513 blocked");
    CHECK_COND(k6sw_check_xe2_launch(256u, 16u, 1024u) == K6SW_ERR_XE2_GRF256_WG512, "GRF256 SIMD16 WG1024 blocked");
    CHECK_COND(k6sw_check_xe2_launch(256u, 32u, 512u) == K6SW_OK, "GRF256 SIMD32 WG512 allowed");
    CHECK_COND(k6sw_check_xe2_launch(256u, 32u, 544u) == K6SW_ERR_XE2_GRF256_WG512, "GRF256 SIMD32 WG544 blocked");
    CHECK_COND(k6sw_check_xe2_launch(128u, 16u, 1024u) == K6SW_OK, "GRF128 SIMD16 WG1024 allowed");
    CHECK_COND(k6sw_check_xe2_launch(128u, 16u, 1025u) == K6SW_ERR_XE2_GRF128_WG1024, "GRF128 SIMD16 WG1025 blocked");
    CHECK_COND(k6sw_check_xe2_launch(128u, 32u, 1024u) == K6SW_OK, "GRF128 SIMD32 WG1024 allowed");
    CHECK_COND(k6sw_check_xe2_launch(128u, 32u, 1056u) == K6SW_ERR_XE2_GRF128_WG1024, "GRF128 SIMD32 WG1056 blocked");
    CHECK_COND(k6sw_check_xe2_launch(64u, 16u, 256u) == K6SW_ERR_BAD_GRF, "bad GRF 64 rejected");
    CHECK_COND(k6sw_check_xe2_launch(128u, 8u, 256u) == K6SW_ERR_BAD_SIMD, "bad SIMD 8 rejected");
    CHECK_COND(k6sw_check_xe2_launch(128u, 0u, 256u) == K6SW_ERR_BAD_SIMD, "bad SIMD 0 rejected");
    CHECK_COND(k6sw_check_xe2_launch(128u, 16u, 0u) == K6SW_ERR_BAD_WG_SIZE, "WG 0 rejected");

    /* Fail-closed planner negative matrix leaving 0xA5 sentinel untouched. */
    {
        k6sw_wave_config_t bad;
        /* Valid baseline for copying. */
        memset(&cfg, 0, sizeof(cfg));
        cfg.xe_core_count = 20u;
        cfg.sg_per_wg = 4u;
        cfg.simd_size = 16u;
        cfg.grf_count = 128u;
        cfg.k_dim = 1024u;
        cfg.k_tile = 32u;

        /* 0-core */
        bad = cfg; bad.xe_core_count = 0u;
        memset(&plan, 0xA5, sizeof(plan));
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_BAD_XE_CORES, "0 xe-cores refused");
        check_sentinel_a5(&plan, sizeof(plan), "0-core preserves 0xA5");

        /* >1024 cores */
        bad = cfg; bad.xe_core_count = 1025u;
        memset(&plan, 0xA5, sizeof(plan));
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_BAD_XE_CORES, "1025 xe-cores refused");
        check_sentinel_a5(&plan, sizeof(plan), "1025-core preserves 0xA5");

        /* k_dim == 0 */
        bad = cfg; bad.k_dim = 0u;
        memset(&plan, 0xA5, sizeof(plan));
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_BAD_K_DIM, "k_dim=0 refused");
        check_sentinel_a5(&plan, sizeof(plan), "k_dim=0 preserves 0xA5");

        /* k_tile > max */
        bad = cfg; bad.k_tile = K6SW_MAX_K_TILE + 1u;
        memset(&plan, 0xA5, sizeof(plan));
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_BAD_K_TILE, "oversized k_tile refused");
        check_sentinel_a5(&plan, sizeof(plan), "oversized k_tile preserves 0xA5");

        /* grf==256 && wg_size > 512 (SIMD16 & SIMD32) */
        bad = cfg; bad.grf_count = 256u; bad.simd_size = 16u; bad.sg_per_wg = 33u; /* 528 */
        memset(&plan, 0xA5, sizeof(plan));
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_XE2_GRF256_WG512, "GRF256 WG528 refused");
        check_sentinel_a5(&plan, sizeof(plan), "GRF256 WG528 preserves 0xA5");

        bad = cfg; bad.grf_count = 256u; bad.simd_size = 32u; bad.sg_per_wg = 17u; /* 544 */
        memset(&plan, 0xA5, sizeof(plan));
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_XE2_GRF256_WG512, "GRF256 SIMD32 WG544 refused");
        check_sentinel_a5(&plan, sizeof(plan), "GRF256 SIMD32 WG544 preserves 0xA5");

        /* grf==128 && wg_size > 1024 */
        bad = cfg; bad.grf_count = 128u; bad.simd_size = 32u; bad.sg_per_wg = 33u; /* 1056 */
        memset(&plan, 0xA5, sizeof(plan));
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_XE2_GRF128_WG1024, "GRF128 WG1056 refused");
        check_sentinel_a5(&plan, sizeof(plan), "GRF128 WG1056 preserves 0xA5");

        /* Bad grf / simd / sg_per_wg / wg_per_xc / max_k_slices_per_sg */
        bad = cfg; bad.grf_count = 192u;
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_BAD_GRF, "bad grf 192 refused");
        bad = cfg; bad.simd_size = 8u;
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_BAD_SIMD, "bad simd 8 refused");
        bad = cfg; bad.sg_per_wg = 0u;
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_BAD_WG_SIZE, "sg=0 refused");
        bad = cfg; bad.sg_per_wg = 65u;
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_BAD_WG_SIZE, "sg=65 refused");
        bad = cfg; bad.wg_per_xc_hint = 17u;
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_INVALID_ARG, "wg_per_xc=17 refused");
        bad = cfg; bad.max_k_slices_per_sg = 3u;
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_INVALID_ARG, "max_k_slices=3 refused");

        /* Arithmetic overflow guard: sg_per_wg * simd_size > UINT32_MAX */
        bad = cfg; bad.sg_per_wg = 0x80000000u; bad.simd_size = 16u;
        memset(&plan, 0xA5, sizeof(plan));
        CHECK_COND(k6sw_wave_plan_dispatch(&bad, &plan) == K6SW_ERR_OVERFLOW, "sg*simd overflow refused");
        check_sentinel_a5(&plan, sizeof(plan), "overflow preserves 0xA5");

        /* Null pointers */
        CHECK_COND(k6sw_wave_plan_dispatch(NULL, &plan) == K6SW_ERR_NULL_PTR, "plan null cfg");
        CHECK_COND(k6sw_wave_plan_dispatch(&cfg, NULL) == K6SW_ERR_NULL_PTR, "plan null out");
        CHECK_COND(k6sw_wave_map_tile(NULL, 0u, &sl) == K6SW_ERR_NULL_PTR, "map null plan");
        CHECK_COND(k6sw_wave_map_tile(&plan, 0u, NULL) == K6SW_ERR_NULL_PTR, "map null out");
        CHECK_COND(k6sw_wave_lookup_slot(NULL, 0u, 0u, 0u, &valid, &sl) == K6SW_ERR_NULL_PTR, "lookup null plan");
        CHECK_COND(k6sw_wave_lookup_slot(&plan, 0u, 0u, 0u, NULL, &sl) == K6SW_ERR_NULL_PTR, "lookup null valid");
        CHECK_COND(k6sw_wave_lookup_slot(&plan, 0u, 0u, 0u, &valid, NULL) == K6SW_ERR_NULL_PTR, "lookup null out");

        /* OOB map/lookup and corrupted plan guard */
        CHECK_COND(k6sw_wave_plan_dispatch(&cfg, &plan) == K6SW_OK, "rebuild valid plan");
        memset(&sl, 0xA5, sizeof(sl));
        CHECK_COND(k6sw_wave_map_tile(&plan, plan.total_k_tiles, &sl) == K6SW_ERR_OUT_OF_RANGE, "OOB tile refused");
        check_sentinel_a5(&sl, sizeof(sl), "OOB tile preserves 0xA5");
        CHECK_COND(k6sw_wave_lookup_slot(&plan, plan.num_waves, 0u, 0u, &valid, &sl) == K6SW_ERR_OUT_OF_RANGE, "OOB wave");
        CHECK_COND(k6sw_wave_lookup_slot(&plan, 0u, plan.active_sgs_per_wave, 0u, &valid, &sl) == K6SW_ERR_OUT_OF_RANGE, "OOB sg");
        CHECK_COND(k6sw_wave_lookup_slot(&plan, 0u, 0u, 2u, &valid, &sl) == K6SW_ERR_OUT_OF_RANGE, "OOB slot");

        plan.slices_per_wave_cap = 0u; /* corrupt */
        CHECK_COND(k6sw_wave_map_tile(&plan, 0u, &sl) == K6SW_ERR_INVALID_PLAN, "corrupt plan refused");
        plan.xe_core_count = 0u;
        CHECK_COND(k6sw_wave_lookup_slot(&plan, 0u, 0u, 0u, &valid, &sl) == K6SW_ERR_INVALID_PLAN, "corrupt lookup refused");
    }
}

/* =========================================================================
 * Test 4: Low-level IEEE-754 Helper Edges & String Tables
 * ========================================================================= */

static void test_helpers_and_strings(void) {
    int st = 0;
    g_tests++;

    /* FP32 <-> bits roundtrip */
    CHECK_U32_EQ(k6sw_f32_to_bits(k6sw_bits_to_f32(0x80000000u)), 0x80000000u, "f32 -0.0 roundtrip");
    CHECK_U32_EQ(k6sw_f32_to_bits(k6sw_bits_to_f32(0x00000001u)), 0x00000001u, "f32 min subnorm roundtrip");

    /* FP16 -> FP32 edges */
    CHECK_U32_EQ(k6sw_fp16_bits_to_fp32_bits(0x0000u), 0x00000000u, "fp16 +0 -> fp32 +0");
    CHECK_U32_EQ(k6sw_fp16_bits_to_fp32_bits(0x8000u), 0x80000000u, "fp16 -0 -> fp32 -0");
    CHECK_U32_EQ(k6sw_fp16_bits_to_fp32_bits(0x0001u), 0x33800000u, "fp16 min subnorm 2^-24");
    CHECK_U32_EQ(k6sw_fp16_bits_to_fp32_bits(0x7C00u), K6SW_FP32_POS_INF, "fp16 +Inf");
    CHECK_U32_EQ(k6sw_fp16_bits_to_fp32_bits(0xFC00u), K6SW_FP32_NEG_INF, "fp16 -Inf");
    CHECK_U32_EQ(k6sw_fp16_bits_to_fp32_bits(0x7E01u), K6SW_FP32_QNAN, "fp16 NaN -> canon qNaN");

    /* mul_pow2 edges: NaN, +/-Inf, +/-0, subnorm normalize, RNE tie-to-even, overflow/underflow */
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(0x7FC00001u, 3), K6SW_FP32_QNAN, "mul_pow2 NaN");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(K6SW_FP32_POS_INF, -100), K6SW_FP32_POS_INF, "mul_pow2 +Inf");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(K6SW_FP32_NEG_INF, 100), K6SW_FP32_NEG_INF, "mul_pow2 -Inf");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(0x80000000u, 100), 0x80000000u, "mul_pow2 -0.0");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(0x00000001u, 149), 0x3F800000u, "min subnorm * 2^149 == 1.0");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(0x3F800000u, -150), 0x00000000u, "1.0 * 2^-150 tie-to-even -> 0");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(0x3F800001u, -150), 0x00000001u, "(1+ulp) * 2^-150 -> min subnorm");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(0x3F800000u, 128), K6SW_FP32_POS_INF, "1.0 * 2^128 -> +Inf");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(0x3F800000u, INT32_MAX), K6SW_FP32_POS_INF, "INT32_MAX no signed UB");
    CHECK_U32_EQ(k6sw_fp32_bits_mul_pow2(0xBF800000u, INT32_MIN), 0x80000000u, "INT32_MIN preserves -0.0");

    /* String tables non-NULL and distinct */
    for (st = 0; st <= 19; st++) {
        const char *s = k6sw_status_str((k6sw_status_t)st);
        CHECK_COND(s != NULL && s[0] != '\0', "status_str non-empty");
    }
    CHECK_COND(strcmp(k6sw_fp8_dialect_str(K6SW_FP8_DIALECT_E4M3FN), "fp8_e4m3fn") == 0, "fn str");
    CHECK_COND(strcmp(k6sw_fp8_dialect_str(K6SW_FP8_DIALECT_E4M3FNUZ), "fp8_e4m3fnuz") == 0, "fnuz str");
    CHECK_COND(strcmp(k6sw_fp8_dialect_str(K6SW_FP8_DIALECT_NONE), "none") == 0, "none str");
    CHECK_COND(strcmp(k6sw_fp8_dialect_str(K6SW_FP8_DIALECT_AMBIGUOUS), "fp8_ambiguous") == 0, "amb str");
    CHECK_COND(strcmp(k6sw_fp8_dialect_str((k6sw_fp8_dialect_t)99u), "unknown") == 0, "unk str");
}

int main(void) {
    test_mxfp4_exhaustive_and_bias_fold();
    test_fp8_both_dialects_and_fail_closed();
    test_wave_folding_planner();
    test_helpers_and_strings();

    printf("SUMMARY: tests=%lu checks=%lu failures=%lu\n",
           (unsigned long)g_tests,
           (unsigned long)g_checks,
           (unsigned long)g_failures);
    return (g_failures == 0u) ? 0 : 1;
}
