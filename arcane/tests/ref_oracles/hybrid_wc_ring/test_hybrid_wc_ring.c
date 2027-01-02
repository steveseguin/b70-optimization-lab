/* SPDX-License-Identifier: MIT-0 */
/*
 * test_hybrid_wc_ring.c — Comprehensive pure ISO C99 single-threaded oracle,
 * negative-case fail-closed suite, FP64 Q8_0 SQNR check, and [MODEL_ASSUMPTION]
 * synthetic hop-time printout for hybrid_wc_ring.
 *
 * Build:
 *   gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
 *       -fsanitize=address,undefined hybrid_wc_ring.c test_hybrid_wc_ring.c \
 *       -lm -o test_hybrid_wc_ring
 */

#include "hybrid_wc_ring.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SENTINEL_BYTE 0xA5U
#define MAX_SLOT_CAP  65536U
#define MAX_ELEMS     16384U
#define MAX_CH_BYTES  (2U * (HWCR_CTRL_BYTES + HWCR_HEADER_BYTES + MAX_SLOT_CAP))

static uint64_t g_asserts = 0ULL;
static uint64_t g_failures = 0ULL;

#define CHECK(cond, msg) do {                                                \
    g_asserts += 1ULL;                                                       \
    if (!(cond)) {                                                           \
        g_failures += 1ULL;                                                  \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
    }                                                                        \
} while (0)

#define CHECK_EQ_INT(got, exp, msg) do {                                     \
    int _g = (int)(got);                                                     \
    int _e = (int)(exp);                                                     \
    g_asserts += 1ULL;                                                       \
    if (_g != _e) {                                                          \
        g_failures += 1ULL;                                                  \
        fprintf(stderr, "FAIL [%s:%d]: %s (got=%d, exp=%d)\n",               \
                __FILE__, __LINE__, (msg), _g, _e);                          \
    }                                                                        \
} while (0)

#define CHECK_EQ_U32(got, exp, msg) do {                                     \
    uint32_t _g = (uint32_t)(got);                                           \
    uint32_t _e = (uint32_t)(exp);                                           \
    g_asserts += 1ULL;                                                       \
    if (_g != _e) {                                                          \
        g_failures += 1ULL;                                                  \
        fprintf(stderr, "FAIL [%s:%d]: %s (got=0x%08X, exp=0x%08X)\n",       \
                __FILE__, __LINE__, (msg), _g, _e);                          \
    }                                                                        \
} while (0)

#define CHECK_EQ_U64(got, exp, msg) do {                                     \
    uint64_t _g = (uint64_t)(got);                                           \
    uint64_t _e = (uint64_t)(exp);                                           \
    g_asserts += 1ULL;                                                       \
    if (_g != _e) {                                                          \
        g_failures += 1ULL;                                                  \
        fprintf(stderr, "FAIL [%s:%d]: %s (got=%llu, exp=%llu)\n",           \
                __FILE__, __LINE__, (msg),                                   \
                (unsigned long long)_g, (unsigned long long)_e);             \
    }                                                                        \
} while (0)

/* Static 128 B-alignable backing buffers (zero heap!) */
static uint8_t g_fwd_raw[MAX_CH_BYTES + HWCR_ALIGN_BYTES];
static uint8_t g_echo_raw[MAX_CH_BYTES + HWCR_ALIGN_BYTES];
static uint8_t g_scratch_raw[MAX_SLOT_CAP + HWCR_ALIGN_BYTES];
static uint8_t g_codec_raw[MAX_SLOT_CAP + HWCR_ALIGN_BYTES];
static float   g_in_buf[MAX_ELEMS];
static float   g_work_buf[MAX_ELEMS];
static float   g_out_buf[MAX_ELEMS];

static uint8_t *align128_ptr(uint8_t *raw) {
    uintptr_t p = (uintptr_t)raw;
    uintptr_t mask = (uintptr_t)(HWCR_ALIGN_BYTES - 1U);
    return (uint8_t *)((p + mask) & ~mask);
}

static uint32_t f32_bits(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, 4U);
    return u;
}

static float bits_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, 4U);
    return f;
}

static void fill_sentinel(float *buf, size_t n) {
    memset(buf, (int)SENTINEL_BYTE, n * sizeof(float));
}

static int check_sentinel_intact(const float *buf, size_t n) {
    const uint8_t *b = (const uint8_t *)buf;
    size_t i;
    for (i = 0U; i < n * sizeof(float); ++i) {
        if (b[i] != SENTINEL_BYTE) {
            return 0;
        }
    }
    return 1;
}

static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static uint32_t get_le32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

/* Recompute valid header CRC-32C after tampering with header fields */
static void recompute_hdr_crc(uint8_t *hdr) {
    uint32_t hcrc = hwcr_crc32c(hdr, 124U);
    put_le32(hdr + 124, hcrc);
}

/* Deterministic xorshift64* PRNG */
static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rng_u01(uint64_t *state) {
    uint64_t r = rng_next(state) >> 11;
    return ((double)r + 0.5) / 9007199254740992.0;
}

static double rng_normal(uint64_t *state) {
    static const double TWO_PI = 6.28318530717958647692;
    double u1 = rng_u01(state);
    double u2 = rng_u01(state);
    if (u1 < 1e-12) {
        u1 = 1e-12;
    }
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

/* Independent bitwise Castagnoli CRC-32C oracle */
static uint32_t ref_crc32c_bitwise(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    size_t i;
    int bit;
    for (i = 0U; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (bit = 0; bit < 8; ++bit) {
            if (crc & 1U) {
                crc = (crc >> 1) ^ 0x82F63B78U;
            } else {
                crc >>= 1;
            }
        }
    }
    return crc ^ 0xFFFFFFFFU;
}

/* Synthetic monotonic clock */
typedef struct fake_clock {
    uint64_t now_ns;
    uint64_t step_ns;
    int      jump_backwards_at;
    int      calls;
} fake_clock_t;

static uint64_t fake_clock_read(void *ctx) {
    fake_clock_t *fc = (fake_clock_t *)ctx;
    fc->calls += 1;
    if (fc->jump_backwards_at > 0 && fc->calls == fc->jump_backwards_at) {
        if (fc->now_ns >= 1000ULL) {
            fc->now_ns -= 1000ULL;
        }
        return fc->now_ns;
    }
    fc->now_ns += fc->step_ns;
    return fc->now_ns;
}

/* Independent FP64 SQNR oracle (dB) */
static double compute_sqnr_db_fp64(const float *ref, const float *got, uint32_t n) {
    double sig_pow = 0.0;
    double err_pow = 0.0;
    uint32_t i;
    for (i = 0U; i < n; ++i) {
        double r = (double)ref[i];
        double e = r - (double)got[i];
        sig_pow += r * r;
        err_pow += e * e;
    }
    if (err_pow == 0.0) {
        return 999.0;
    }
    if (sig_pow == 0.0) {
        return -999.0;
    }
    return 10.0 * log10(sig_pow / err_pow);
}

/* =========================================================================
 * Test 1: Constants & RFC 3720 CRC-32C verification
 * ========================================================================= */
static void test_constants_and_crc32c(void) {
    static const uint8_t check_str[9] = { '1','2','3','4','5','6','7','8','9' };
    uint8_t zeros[32];
    uint8_t ones[32];
    uint8_t inc[32];
    uint8_t dec[32];
    uint8_t rnd[513];
    uint64_t rng = 0x123456789ABCDEF0ULL;
    size_t i;

    CHECK(HWCR_HEADER_BYTES == 128U, "header must be 128 B");
    CHECK(HWCR_CTRL_BYTES == 128U, "ctrl block must be 128 B");
    CHECK(HWCR_DEFAULT_TIMEOUT_NS < 50000000ULL, "default timeout < 50 ms WDDM cap");
    CHECK(HWCR_WDDM_CAP_TIMEOUT_NS < 50000000ULL, "WDDM cap < 50 ms");
    CHECK(hwcr_atomic_mode() != NULL, "atomic mode string non-NULL");
    CHECK(strcmp(hwcr_status_str(HWCR_OK), "HWCR_OK") == 0, "status string OK");

    CHECK_EQ_U32(hwcr_crc32c(NULL, 0U), 0x00000000U, "CRC-32C empty");
    CHECK_EQ_U32(hwcr_crc32c(check_str, 9U), 0xE3069283U, "CRC-32C '123456789'");

    memset(zeros, 0x00, sizeof(zeros));
    memset(ones, 0xFF, sizeof(ones));
    for (i = 0U; i < 32U; ++i) {
        inc[i] = (uint8_t)i;
        dec[i] = (uint8_t)(31U - i);
    }
    CHECK_EQ_U32(hwcr_crc32c(zeros, 32U), 0x8A9136AAU, "CRC-32C 32x0x00");
    CHECK_EQ_U32(hwcr_crc32c(ones, 32U),  0x62A8AB43U, "CRC-32C 32x0xFF");
    CHECK_EQ_U32(hwcr_crc32c(inc, 32U),   0x46DD794EU, "CRC-32C 0x00..0x1F");
    CHECK_EQ_U32(hwcr_crc32c(dec, 32U),   0x113FDB5CU, "CRC-32C 0x1F..0x00");

    /* Cross-verify table vs independent bitwise oracle + incremental update */
    for (i = 0U; i < sizeof(rnd); ++i) {
        rnd[i] = (uint8_t)(rng_next(&rng) & 0xFFU);
    }
    for (i = 0U; i < 200U; ++i) {
        size_t len = (size_t)(rng_next(&rng) % (sizeof(rnd) + 1U));
        size_t split = (len == 0U) ? 0U : (size_t)(rng_next(&rng) % (len + 1U));
        uint32_t fast_c = hwcr_crc32c(rnd, len);
        uint32_t ref_c = ref_crc32c_bitwise(rnd, len);
        uint32_t inc_c = hwcr_crc32c_update(hwcr_crc32c(rnd, split), rnd + split, len - split);
        CHECK_EQ_U32(fast_c, ref_c, "CRC-32C table matches bitwise oracle");
        CHECK_EQ_U32(inc_c, ref_c, "CRC-32C incremental update matches");
    }
}

/* =========================================================================
 * Test 2: Exhaustive IEEE-754 binary16 round-trip across all 65,536 codes
 * ========================================================================= */
static void test_fp16_exhaustive(void) {
    uint32_t h;
    for (h = 0U; h <= 0xFFFFU; ++h) {
        uint16_t h16 = (uint16_t)h;
        float f = hwcr_f16_to_f32(h16);
        uint16_t rt = hwcr_f32_to_f16(f);
        uint32_t exp = (h >> 10) & 0x1FU;
        uint32_t mant = h & 0x3FFU;
        if (exp == 0x1FU && mant != 0U) {
            CHECK(!hwcr_f16_is_finite(h16), "FP16 NaN detected non-finite");
            CHECK(!hwcr_f32_is_finite(f), "F32 from FP16 NaN non-finite");
            CHECK(!hwcr_f16_is_finite(rt) && ((rt & 0x3FFU) != 0U), "FP16 NaN round-trip NaN");
        } else if (exp == 0x1FU && mant == 0U) {
            CHECK(!hwcr_f16_is_finite(h16), "FP16 Inf detected non-finite");
            CHECK(!hwcr_f32_is_finite(f), "F32 from FP16 Inf non-finite");
            CHECK_EQ_U32(rt, h16, "FP16 Inf exact sign round-trip");
        } else {
            CHECK(hwcr_f16_is_finite(h16), "FP16 finite");
            CHECK(hwcr_f32_is_finite(f), "F32 from FP16 finite");
            CHECK_EQ_U32(rt, h16, "FP16 finite exact bit round-trip");
        }
    }
    /* Overflow & underflow checks */
    CHECK_EQ_U32(hwcr_f32_to_f16(70000.0f), 0x7C00U, "F32 overflow -> +Inf FP16");
    CHECK_EQ_U32(hwcr_f32_to_f16(-70000.0f), 0xFC00U, "F32 neg overflow -> -Inf FP16");
    CHECK_EQ_U32(hwcr_f32_to_f16(1e-10f), 0x0000U, "F32 tiny -> +0 FP16");
    CHECK_EQ_U32(hwcr_f32_to_f16(-1e-10f), 0x8000U, "F32 neg tiny -> -0 FP16");
    CHECK_EQ_U32(hwcr_f32_to_f16(65504.0f), 0x7BFFU, "FP16 max normal");
}

/* =========================================================================
 * Test 3: Q8_0 codec, M>=4 vs M<4, FP64 SQNR, edge cases (-128/0/extreme/NaN)
 * ========================================================================= */
static void test_q8_0_codec_and_sqnr(double *sqnr_gauss_out,
                                     double *sqnr_laplace_out,
                                     double *sqnr_outlier_out,
                                     double *sqnr_small_out) {
    uint8_t *buf = align128_ptr(g_codec_raw);
    hwcr_codec_meta_t meta;
    hwcr_status_t st;
    uint64_t rng = 0xC0FFEE123456789BULL;
    uint32_t m, i;
    double sqnr_g, sqnr_l, sqnr_o, sqnr_s;

    /* M = 1, 2, 3 must use raw FP32 even when enable_q8_0 = 1 */
    for (m = 1U; m <= 3U; ++m) {
        uint32_t h = 64U;
        uint32_t n = m * h;
        for (i = 0U; i < n; ++i) {
            g_in_buf[i] = (float)rng_normal(&rng);
        }
        st = hwcr_codec_pack(g_in_buf, m, h, 1, 0, buf, MAX_SLOT_CAP, &meta);
        CHECK_EQ_INT(st, HWCR_OK, "M<4 pack OK");
        CHECK_EQ_U32(meta.codec, HWCR_CODEC_FP32_RAW, "M<4 selects FP32_RAW");
        CHECK_EQ_U32(meta.payload_bytes, n * 4U, "M<4 exact FP32 byte length");
        CHECK((meta.burst_bytes & 127U) == 0U, "M<4 burst 128 B aligned");
        fill_sentinel(g_out_buf, n);
        st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, n);
        CHECK_EQ_INT(st, HWCR_OK, "M<4 unpack OK");
        for (i = 0U; i < n; ++i) {
            CHECK_EQ_U32(f32_bits(g_out_buf[i]), f32_bits(g_in_buf[i]), "M<4 bit-exact FP32");
        }
    }

    /* M = 4, H = 256 -> Q8_0: 1024 elems -> 32 blocks * 34 B = 1088 B (vs 4096 B raw) */
    for (i = 0U; i < 4U * 256U; ++i) {
        g_in_buf[i] = (float)rng_normal(&rng);
    }
    st = hwcr_codec_pack(g_in_buf, 4U, 256U, 1, 0, buf, MAX_SLOT_CAP, &meta);
    CHECK_EQ_INT(st, HWCR_OK, "M=4 pack OK");
    CHECK_EQ_U32(meta.codec, HWCR_CODEC_Q8_0, "M=4 selects Q8_0");
    CHECK_EQ_U32(meta.q8_block_count, 32U, "M=4 H=256 has 32 Q8_0 blocks");
    CHECK_EQ_U32(meta.payload_bytes, 1088U, "M=4 H=256 Q8_0 payload 1088 B");
    CHECK_EQ_U32(meta.burst_bytes, 1152U, "1088 B rounds up to 1152 B burst");

    /* Disable Q8_0 explicitly for M=4 -> stays FP32_RAW */
    st = hwcr_codec_pack(g_in_buf, 4U, 256U, 0, 0, buf, MAX_SLOT_CAP, &meta);
    CHECK_EQ_INT(st, HWCR_OK, "M=4 Q8_0 disabled pack OK");
    CHECK_EQ_U32(meta.codec, HWCR_CODEC_FP32_RAW, "M=4 Q8_0 disabled uses FP32_RAW");

    /* Partial non-multiple-of-32 tail: M=5, H=17 -> 85 elems (3 blocks, 11 zero tail qs) */
    for (i = 0U; i < 85U; ++i) {
        g_in_buf[i] = (float)(rng_normal(&rng) * 0.75);
    }
    st = hwcr_codec_pack(g_in_buf, 5U, 17U, 1, 0, buf, MAX_SLOT_CAP, &meta);
    CHECK_EQ_INT(st, HWCR_OK, "partial Q8_0 tail pack OK");
    CHECK_EQ_U32(meta.q8_block_count, 3U, "85 elems = 3 blocks");
    CHECK_EQ_U32(meta.payload_bytes, 102U, "3 * 34 = 102 B");
    CHECK_EQ_U32(meta.burst_bytes, 128U, "102 B -> 128 B burst");
    fill_sentinel(g_out_buf, 85U);
    st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, 85U);
    CHECK_EQ_INT(st, HWCR_OK, "partial Q8_0 tail unpack OK");
    CHECK(compute_sqnr_db_fp64(g_in_buf, g_out_buf, 85U) >= 34.0, "partial tail SQNR >= 34 dB");

    /* Tamper non-zero partial Q8_0 tail byte -> fail-closed HWCR_ERR_BAD_PADDING */
    buf[101] = 0x01U;
    fill_sentinel(g_out_buf, 85U);
    st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, 85U);
    CHECK_EQ_INT(st, HWCR_ERR_BAD_PADDING, "corrupt Q8_0 partial tail rejected");
    CHECK(check_sentinel_intact(g_out_buf, 85U), "sentinel intact on Q8_0 partial tail error");

    /* SQNR suite: M=8, H=1024 (8192 elems = 256 blocks) across 4 distributions */
    {
        const uint32_t M = 8U, H = 1024U, N = M * H;

        /* 1. Gaussian N(0, 1) */
        for (i = 0U; i < N; ++i) {
            g_in_buf[i] = (float)rng_normal(&rng);
        }
        st = hwcr_codec_pack(g_in_buf, M, H, 1, 0, buf, MAX_SLOT_CAP, &meta);
        CHECK_EQ_INT(st, HWCR_OK, "Gaussian pack OK");
        CHECK_EQ_U32(meta.codec, HWCR_CODEC_Q8_0, "Gaussian uses Q8_0");
        st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, N);
        CHECK_EQ_INT(st, HWCR_OK, "Gaussian unpack OK");
        sqnr_g = compute_sqnr_db_fp64(g_in_buf, g_out_buf, N);
        CHECK(sqnr_g >= 34.0, "Gaussian Q8_0 SQNR >= 34 dB");

        /* 2. Heavy-tailed Laplace(0, 1) via inverse CDF */
        for (i = 0U; i < N; ++i) {
            double u = rng_u01(&rng) - 0.5;
            double sgn = (u < 0.0) ? -1.0 : 1.0;
            double au = fabs(u);
            if (au > 0.499999) {
                au = 0.499999;
            }
            g_in_buf[i] = (float)(-sgn * log(1.0 - 2.0 * au));
        }
        st = hwcr_codec_pack(g_in_buf, M, H, 1, 0, buf, MAX_SLOT_CAP, &meta);
        CHECK_EQ_INT(st, HWCR_OK, "Laplace pack OK");
        st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, N);
        CHECK_EQ_INT(st, HWCR_OK, "Laplace unpack OK");
        sqnr_l = compute_sqnr_db_fp64(g_in_buf, g_out_buf, N);
        CHECK(sqnr_l >= 34.0, "Laplace Q8_0 SQNR >= 34 dB");

        /* 3. Outlier-spiked LLM-like activations (1% channels spiked 8x) */
        for (i = 0U; i < N; ++i) {
            double val = rng_normal(&rng);
            if ((rng_next(&rng) % 100U) == 0U) {
                val *= 8.0;
            }
            g_in_buf[i] = (float)val;
        }
        st = hwcr_codec_pack(g_in_buf, M, H, 1, 0, buf, MAX_SLOT_CAP, &meta);
        CHECK_EQ_INT(st, HWCR_OK, "Outlier pack OK");
        st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, N);
        CHECK_EQ_INT(st, HWCR_OK, "Outlier unpack OK");
        sqnr_o = compute_sqnr_db_fp64(g_in_buf, g_out_buf, N);
        CHECK(sqnr_o >= 34.0, "Outlier-spiked Q8_0 SQNR >= 34 dB");

        /* 4. Small-scale activations (1e-3 * N(0,1)) */
        for (i = 0U; i < N; ++i) {
            g_in_buf[i] = (float)(1e-3 * rng_normal(&rng));
        }
        st = hwcr_codec_pack(g_in_buf, M, H, 1, 0, buf, MAX_SLOT_CAP, &meta);
        CHECK_EQ_INT(st, HWCR_OK, "Small-scale pack OK");
        st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, N);
        CHECK_EQ_INT(st, HWCR_OK, "Small-scale unpack OK");
        sqnr_s = compute_sqnr_db_fp64(g_in_buf, g_out_buf, N);
        CHECK(sqnr_s >= 34.0, "Small-scale Q8_0 SQNR >= 34 dB");

        if (sqnr_gauss_out)   *sqnr_gauss_out = sqnr_g;
        if (sqnr_laplace_out) *sqnr_laplace_out = sqnr_l;
        if (sqnr_outlier_out) *sqnr_outlier_out = sqnr_o;
        if (sqnr_small_out)   *sqnr_small_out = sqnr_s;
    }

    /* All-zero block test */
    memset(g_in_buf, 0, 128U * sizeof(float));
    st = hwcr_codec_pack(g_in_buf, 4U, 32U, 1, 0, buf, MAX_SLOT_CAP, &meta);
    CHECK_EQ_INT(st, HWCR_OK, "all-zero Q8_0 pack OK");
    CHECK_EQ_U32(meta.codec, HWCR_CODEC_Q8_0, "all-zero uses Q8_0");
    st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, 128U);
    CHECK_EQ_INT(st, HWCR_OK, "all-zero Q8_0 unpack OK");
    for (i = 0U; i < 128U; ++i) {
        CHECK(g_out_buf[i] == 0.0f, "all-zero decoded element exact 0.0f");
    }

    /* Extreme finite values (overflow and subnormal FP16 scale) -> raw FP32 fallback */
    for (i = 0U; i < 128U; ++i) {
        g_in_buf[i] = (i == 17U) ? 1.0e20f : (float)i * 0.25f;
    }
    st = hwcr_codec_pack(g_in_buf, 4U, 32U, 1, 0, buf, MAX_SLOT_CAP, &meta);
    CHECK_EQ_INT(st, HWCR_OK, "extreme high finite fallback OK");
    CHECK_EQ_U32(meta.codec, HWCR_CODEC_FP32_RAW, "extreme high falls back to FP32_RAW");
    CHECK((meta.flags & HWCR_FLAG_FALLBACK_RAW) != 0U, "HWCR_FLAG_FALLBACK_RAW set");
    st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, 128U);
    CHECK_EQ_INT(st, HWCR_OK, "extreme high fallback unpack OK");
    CHECK_EQ_U32(f32_bits(g_out_buf[17]), f32_bits(1.0e20f), "extreme high exact bit preserved");

    for (i = 0U; i < 128U; ++i) {
        g_in_buf[i] = (i == 5U) ? 1.0e-10f : 0.0f;
    }
    st = hwcr_codec_pack(g_in_buf, 4U, 32U, 1, 0, buf, MAX_SLOT_CAP, &meta);
    CHECK_EQ_INT(st, HWCR_OK, "tiny subnormal finite fallback OK");
    CHECK_EQ_U32(meta.codec, HWCR_CODEC_FP32_RAW, "tiny subnormal falls back to FP32_RAW");
    CHECK((meta.flags & HWCR_FLAG_FALLBACK_RAW) != 0U, "HWCR_FLAG_FALLBACK_RAW set (tiny)");
    st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, 128U);
    CHECK_EQ_INT(st, HWCR_OK, "tiny fallback unpack OK");
    CHECK_EQ_U32(f32_bits(g_out_buf[5]), f32_bits(1.0e-10f), "tiny exact bit preserved");

    /* -128 edge tests: (a) encode asymmetric vector with -128.0f, (b) decode wire INT8_MIN (-128) */
    for (i = 0U; i < 128U; ++i) {
        g_in_buf[i] = (i == 0U) ? -128.0f : (float)((int)(i % 32U) - 16);
    }
    st = hwcr_codec_pack(g_in_buf, 4U, 32U, 1, 0, buf, MAX_SLOT_CAP, &meta);
    CHECK_EQ_INT(st, HWCR_OK, "-128.0f encode OK");
    st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, 128U);
    CHECK_EQ_INT(st, HWCR_OK, "-128.0f decode OK");
    CHECK(fabs((double)g_out_buf[0] - (-128.0)) < 1.0, "-128.0f close round-trip");

    {
        uint8_t raw_blk[34];
        uint16_t d_one = hwcr_f32_to_f16(1.0f);
        put_le16(raw_blk, d_one);
        memset(raw_blk + 2, 0x00, 32);
        raw_blk[2] = 0x80U; /* INT8_MIN = -128 */
        raw_blk[3] = 0x7FU; /* INT8_MAX = +127 */
        fill_sentinel(g_out_buf, 32U);
        st = hwcr_q8_0_decode(raw_blk, sizeof(raw_blk), 32U, g_out_buf, 32U);
        CHECK_EQ_INT(st, HWCR_OK, "decode raw Q8_0 INT8_MIN (-128) OK");
        CHECK(g_out_buf[0] == -128.0f, "INT8_MIN decoded to -128.0f");
        CHECK(g_out_buf[1] == 127.0f, "INT8_MAX decoded to +127.0f");

        /* Non-finite FP16 scale (+Inf and NaN) rejected fail-closed */
        put_le16(raw_blk, 0x7C00U);
        fill_sentinel(g_out_buf, 32U);
        st = hwcr_q8_0_decode(raw_blk, sizeof(raw_blk), 32U, g_out_buf, 32U);
        CHECK_EQ_INT(st, HWCR_ERR_NONFINITE, "Q8_0 +Inf scale rejected");
        CHECK(check_sentinel_intact(g_out_buf, 32U), "sentinel intact on Q8_0 +Inf scale");

        put_le16(raw_blk, 0x7E00U);
        fill_sentinel(g_out_buf, 32U);
        st = hwcr_q8_0_decode(raw_blk, sizeof(raw_blk), 32U, g_out_buf, 32U);
        CHECK_EQ_INT(st, HWCR_ERR_NONFINITE, "Q8_0 NaN scale rejected");
        CHECK(check_sentinel_intact(g_out_buf, 32U), "sentinel intact on Q8_0 NaN scale");
    }

    /* NaN / Inf fallback in codec helper vs strict rejection */
    {
        uint32_t bad_bits[3] = { 0x7FC01234U, 0x7F800000U, 0xFF800000U };
        int k;
        for (k = 0; k < 3; ++k) {
            for (i = 0U; i < 128U; ++i) {
                g_in_buf[i] = 1.0f;
            }
            g_in_buf[73] = bits_f32(bad_bits[k]);

            st = hwcr_q8_0_encode(g_in_buf, 128U, buf, MAX_SLOT_CAP, NULL, NULL);
            CHECK_EQ_INT(st, HWCR_ERR_NONFINITE, "hwcr_q8_0_encode rejects NaN/Inf");

            st = hwcr_codec_pack(g_in_buf, 4U, 32U, 1, 0, buf, MAX_SLOT_CAP, &meta);
            CHECK_EQ_INT(st, HWCR_ERR_NONFINITE, "strict codec_pack rejects NaN/Inf");

            st = hwcr_codec_pack(g_in_buf, 4U, 32U, 1, 1, buf, MAX_SLOT_CAP, &meta);
            CHECK_EQ_INT(st, HWCR_OK, "fallback codec_pack accepts NaN/Inf as raw FP32");
            CHECK_EQ_U32(meta.codec, HWCR_CODEC_FP32_RAW, "NaN/Inf falls back to FP32_RAW");
            CHECK((meta.flags & (HWCR_FLAG_FALLBACK_RAW | HWCR_FLAG_NONFINITE_RAW)) ==
                  (HWCR_FLAG_FALLBACK_RAW | HWCR_FLAG_NONFINITE_RAW), "fallback+nonfinite flags set");

            fill_sentinel(g_out_buf, 128U);
            st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 0, g_out_buf, 128U);
            CHECK_EQ_INT(st, HWCR_ERR_NONFINITE, "strict codec_unpack rejects nonfinite fallback");
            CHECK(check_sentinel_intact(g_out_buf, 128U), "sentinel intact on nonfinite unpack");

            st = hwcr_codec_unpack(buf, MAX_SLOT_CAP, &meta, 1, g_out_buf, 128U);
            CHECK_EQ_INT(st, HWCR_OK, "raw-bits codec_unpack allows inspection");
            CHECK_EQ_U32(f32_bits(g_out_buf[73]), bad_bits[k], "exact NaN/Inf bits preserved");
        }
    }
}

/* =========================================================================
 * Test 4: Ping-pong protocol round-trips (slot 0/1 alternation, bit-exact echo)
 * ========================================================================= */
static void test_pingpong_roundtrips(void) {
    uint8_t *fwd_mem = align128_ptr(g_fwd_raw);
    uint8_t *echo_mem = align128_ptr(g_echo_raw);
    uint8_t *scratch = align128_ptr(g_scratch_raw);
    size_t req_bytes = 0U;
    hwcr_config_t cfg;
    fake_clock_t clk = { 1000000ULL, 1000ULL, 0, 0 };
    hwcr_pingpong_t pp;
    hwcr_status_t st;
    uint64_t rng = 0x55AA55AA00FF00FFULL;
    uint32_t round;

    st = hwcr_channel_required_bytes(MAX_SLOT_CAP, &req_bytes);
    CHECK_EQ_INT(st, HWCR_OK, "channel_required_bytes OK");
    CHECK(req_bytes <= MAX_CH_BYTES, "required bytes fits static buffer");

    hwcr_config_default(&cfg);
    cfg.session_epoch = 0x20270102ULL;
    cfg.now_ns = fake_clock_read;
    cfg.clock_ctx = &clk;

    st = hwcr_pingpong_init(&pp, fwd_mem, req_bytes, echo_mem, req_bytes, MAX_SLOT_CAP, &cfg);
    CHECK_EQ_INT(st, HWCR_OK, "pingpong_init OK");

    for (round = 1U; round <= 64U; ++round) {
        uint32_t m = (round % 2U == 0U) ? (4U + (round % 5U)) : (1U + (round % 3U));
        uint32_t h = (round % 3U == 0U) ? 131U : 128U; /* mix tail and aligned */
        uint32_t n = m * h;
        uint32_t i;
        hwcr_frame_header_t fwd_hdr, rx_fwd_hdr, tx_echo_hdr, rx_echo_hdr;
        uint8_t *use_scratch = (round % 2U == 0U) ? scratch : NULL;

        for (i = 0U; i < n; ++i) {
            g_in_buf[i] = (float)(rng_normal(&rng) * 0.8);
        }
        st = hwcr_pingpong_send_fwd(&pp, g_in_buf, m, h, &fwd_hdr);
        CHECK_EQ_INT(st, HWCR_OK, "send_fwd OK");
        CHECK_EQ_U64(fwd_hdr.seq, (uint64_t)round, "fwd seq monotonic");
        CHECK_EQ_U32(fwd_hdr.slot_id, (round - 1U) & 1U, "slot 0/1 strictly alternates");
        CHECK(fwd_hdr.aba_nonce != 0ULL, "aba_nonce non-zero");
        if (m >= 4U) {
            CHECK_EQ_U32(fwd_hdr.codec, HWCR_CODEC_Q8_0, "M>=4 selects Q8_0 on ring");
        } else {
            CHECK_EQ_U32(fwd_hdr.codec, HWCR_CODEC_FP32_RAW, "M<4 selects FP32_RAW on ring");
        }

        fill_sentinel(g_work_buf, n);
        st = hwcr_pingpong_recv_and_echo(&pp, g_work_buf, n, use_scratch, MAX_SLOT_CAP,
                                         &rx_fwd_hdr, &tx_echo_hdr);
        CHECK_EQ_INT(st, HWCR_OK, "recv_and_echo OK");
        CHECK_EQ_U32(rx_fwd_hdr.crc32c_payload, fwd_hdr.crc32c_payload, "fwd payload CRC exact");
        CHECK_EQ_U32(tx_echo_hdr.crc32c_payload, fwd_hdr.crc32c_payload, "wire echo CRC bit-exact");
        CHECK_EQ_U64(tx_echo_hdr.echo_seq, fwd_hdr.seq, "echo_seq matches fwd");
        CHECK_EQ_U64(tx_echo_hdr.echo_aba_nonce, fwd_hdr.aba_nonce, "echo_aba matches fwd");

        fill_sentinel(g_out_buf, n);
        st = hwcr_pingpong_recv_echo(&pp, &fwd_hdr, 1, g_out_buf, n, use_scratch, MAX_SLOT_CAP,
                                     &rx_echo_hdr);
        CHECK_EQ_INT(st, HWCR_OK, "recv_echo OK");
        CHECK_EQ_U32(rx_echo_hdr.crc32c_payload, fwd_hdr.crc32c_payload, "echo CRC matches sent");
        CHECK((rx_echo_hdr.flags & HWCR_FLAG_ECHO_ACK) != 0U, "ECHO_ACK set");

        if (m < 4U) {
            for (i = 0U; i < n; ++i) {
                CHECK_EQ_U32(f32_bits(g_out_buf[i]), f32_bits(g_in_buf[i]),
                             "FP32 round-trip bit-exact");
            }
        } else {
            CHECK(compute_sqnr_db_fp64(g_in_buf, g_out_buf, n) >= 34.0,
                  "Q8_0 ring echo SQNR >= 34 dB");
            /* Echo decoded values must be bit-exact with B's decoded values */
            for (i = 0U; i < n; ++i) {
                CHECK_EQ_U32(f32_bits(g_out_buf[i]), f32_bits(g_work_buf[i]),
                             "Q8_0 echoed wire bytes decode identically");
            }
        }
    }
}

/* =========================================================================
 * Test 5: Exhaustive negative-case fail-closed checks (0xA5 sentinel intact)
 * ========================================================================= */
static void test_negative_fail_closed(void) {
    uint8_t *fwd_mem = align128_ptr(g_fwd_raw);
    uint8_t *echo_mem = align128_ptr(g_echo_raw);
    uint8_t *scratch = align128_ptr(g_scratch_raw);
    size_t req_bytes = 0U;
    hwcr_config_t cfg;
    fake_clock_t clk = { 100ULL, 1000ULL, 0, 0 };
    hwcr_channel_t ch;
    hwcr_frame_header_t hdr;
    hwcr_status_t st;
    uint32_t i;

    (void)hwcr_channel_required_bytes(4096U, &req_bytes);
    hwcr_config_default(&cfg);
    cfg.session_epoch = 0xAA11BB22ULL;
    cfg.now_ns = fake_clock_read;
    cfg.clock_ctx = &clk;

    /* Alignment & config rejection */
    CHECK_EQ_INT(hwcr_channel_init(&ch, fwd_mem + 1, req_bytes, 4096U, HWCR_DIR_FWD, &cfg),
                 HWCR_ERR_MISALIGNED, "base +1 misaligned rejected");
    CHECK_EQ_INT(hwcr_channel_init(&ch, fwd_mem + 16, req_bytes, 4096U, HWCR_DIR_FWD, &cfg),
                 HWCR_ERR_MISALIGNED, "base +16 misaligned rejected");
    CHECK_EQ_INT(hwcr_channel_init(&ch, fwd_mem + 64, req_bytes, 4096U, HWCR_DIR_FWD, &cfg),
                 HWCR_ERR_MISALIGNED, "base +64 misaligned rejected");
    CHECK_EQ_INT(hwcr_channel_init(&ch, fwd_mem, req_bytes, 4000U, HWCR_DIR_FWD, &cfg),
                 HWCR_ERR_MISALIGNED, "slot_payload_cap non-128B rejected");

    {
        hwcr_config_t bad_cfg = cfg;
        bad_cfg.timeout_ns = 50000000ULL; /* >= 50 ms cap */
        CHECK_EQ_INT(hwcr_channel_init(&ch, fwd_mem, req_bytes, 4096U, HWCR_DIR_FWD, &bad_cfg),
                     HWCR_ERR_INVALID_ARG, "timeout >= 50ms rejected without flag");
        bad_cfg.timeout_ns = 1000000ULL;
        bad_cfg.now_ns = NULL;
        bad_cfg.max_spins = 0ULL;
        CHECK_EQ_INT(hwcr_channel_init(&ch, fwd_mem, req_bytes, 4096U, HWCR_DIR_FWD, &bad_cfg),
                     HWCR_ERR_INVALID_ARG, "NULL clock with max_spins=0 rejected");
    }

    /* Overflow check on m_tokens * hidden_dim */
    st = hwcr_channel_init(&ch, fwd_mem, req_bytes, 4096U, HWCR_DIR_FWD, &cfg);
    CHECK_EQ_INT(st, HWCR_OK, "neg-test channel init OK");
    for (i = 0U; i < 64U; ++i) {
        g_in_buf[i] = (float)(i + 1U) * 0.5f;
    }
    CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 0x10000U, 0x10001U, 0U, 0ULL, 0ULL, &hdr),
                 HWCR_ERR_OVERFLOW, "m*h uint32 overflow rejected");

    /* Send one valid M=2, H=30 (60 elems = 240 B payload, 256 B burst, 16 B pad) */
    st = hwcr_channel_send(&ch, g_in_buf, 2U, 30U, HWCR_FLAG_ECHO_REQ, 0ULL, 0ULL, &hdr);
    CHECK_EQ_INT(st, HWCR_OK, "valid FP32 frame sent for tampering");

    /* Helper macro to run hwcr_slot_validate_and_decode against tampered copy */
    {
        uint8_t *thdr = align128_ptr(echo_mem);
        uint8_t *tpay = thdr + HWCR_ALIGN_BYTES;
        uint64_t exp_seq = hdr.seq;
        uint64_t exp_aba = hdr.aba_nonce;

#define RESET_COPY() do {                                                    \
    memcpy(thdr, ch.hdr[0], HWCR_HEADER_BYTES);                              \
    memcpy(tpay, ch.payload[0], 4096U);                                      \
    fill_sentinel(g_out_buf, 64U);                                           \
} while (0)

        /* Baseline valid copy works */
        RESET_COPY();
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_OK, "untampered copy validates");

        /* 1. Bad magic */
        RESET_COPY();
        thdr[0] ^= 0xFFU;
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_BAD_MAGIC, "bad magic rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: bad magic");

        /* 2. Bad version (recompute hcrc so version check runs) */
        RESET_COPY();
        thdr[4] = 99U;
        recompute_hdr_crc(thdr);
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_BAD_HEADER, "bad version rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: bad version");

        /* 3. Non-zero header reserved byte */
        RESET_COPY();
        thdr[100] = 0x01U;
        recompute_hdr_crc(thdr);
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_BAD_HEADER, "non-zero reserved rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: reserved");

        /* 4. Header CRC mismatch */
        RESET_COPY();
        thdr[124] ^= 0x01U;
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_CRC_HEADER, "header CRC flip rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: hcrc");

        /* 5. Payload CRC mismatch */
        RESET_COPY();
        tpay[12] ^= 0x04U;
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_CRC_PAYLOAD, "payload CRC flip rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: pcrc");

        /* 6. Non-zero burst tail padding */
        RESET_COPY();
        tpay[245] = 0x7FU;
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_BAD_PADDING, "non-zero burst padding rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: padding");

        /* 7. Sequence mismatch / replay */
        RESET_COPY();
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     3ULL, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_SEQ_MISMATCH, "seq mismatch (replay) rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: seq");

        /* 8. ABA mismatch (different session epoch) */
        RESET_COPY();
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, hwcr_derive_aba_nonce(0xDEADULL, exp_seq, HWCR_DIR_FWD),
                     0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_ABA_MISMATCH, "ABA mismatch rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: aba");

        /* 9. Slot ID mismatch */
        RESET_COPY();
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 1U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_SLOT_MISMATCH, "slot ID mismatch rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: slot");

        /* 10. Direction mismatch */
        RESET_COPY();
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_ECHO,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_BAD_HEADER, "direction mismatch rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: dir");

        /* 11. Echo mismatch (missing ECHO_ACK) */
        RESET_COPY();
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 1, exp_seq, exp_aba, g_out_buf, 64U, NULL),
                     HWCR_ERR_ECHO_MISMATCH, "missing ECHO_ACK rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: echo");

        /* 12. Truncated burst (burst_bytes < payload_bytes) */
        RESET_COPY();
        put_le32(thdr + 56, 128U); /* payload is 240 B */
        recompute_hdr_crc(thdr);
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_TRUNCATED, "truncated burst (<payload) rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: trunc1");

        /* 13. Non-128-aligned burst_bytes */
        RESET_COPY();
        put_le32(thdr + 56, 240U);
        recompute_hdr_crc(thdr);
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_TRUNCATED, "unaligned burst_bytes rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: trunc2");

        /* 14. burst_bytes exceeds slot_payload_cap */
        RESET_COPY();
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 128U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_TRUNCATED, "burst > slot_cap rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: trunc3");

        /* 15. Truncated payload_bytes (236 instead of 240) w/ matching CRC */
        RESET_COPY();
        put_le32(thdr + 52, 236U);
        memset(tpay + 236, 0, 20U);
        put_le32(thdr + 80, hwcr_crc32c(tpay, 236U));
        recompute_hdr_crc(thdr);
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_TRUNCATED, "short payload_bytes rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: trunc4");

        /* 16. Caller dst_cap_elems too small */
        RESET_COPY();
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 59U, NULL),
                     HWCR_ERR_BUF_TOO_SMALL, "small dst_cap rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: dst_cap");

        /* 17. Misaligned scratch in hwcr_channel_recv */
        fill_sentinel(g_out_buf, 64U);
        CHECK_EQ_INT(hwcr_channel_recv(&ch, 0ULL, 0ULL, 0, 0ULL, 0ULL,
                     g_out_buf, 64U, scratch + 8, 4096U, NULL),
                     HWCR_ERR_MISALIGNED, "misaligned opt_scratch rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: bad scratch");

        /* 18. Injected NaN in final element WITH valid recomputed CRCs! */
        RESET_COPY();
        put_le32(tpay + 59U * 4U, 0x7FC00001U);
        put_le32(thdr + 80, hwcr_crc32c(tpay, 240U));
        recompute_hdr_crc(thdr);
        CHECK_EQ_INT(hwcr_slot_validate_and_decode(thdr, tpay, 4096U, 0U, HWCR_DIR_FWD,
                     exp_seq, exp_aba, 0, 0ULL, 0ULL, g_out_buf, 64U, NULL),
                     HWCR_ERR_NONFINITE, "wire NaN in last element rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: wire NaN");

        /* 19. Control-plane desync (slot_aba mismatch) via hwcr_channel_recv */
        st = hwcr_channel_init(&ch, fwd_mem, req_bytes, 4096U, HWCR_DIR_FWD, &cfg);
        CHECK_EQ_INT(st, HWCR_OK, "re-init for desync test");
        CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 2U, 30U, 0U, 0ULL, 0ULL, &hdr),
                     HWCR_OK, "send frame for desync");
        ch.ctrl[0]->slot_aba ^= 1ULL;
        fill_sentinel(g_out_buf, 64U);
        CHECK_EQ_INT(hwcr_channel_recv(&ch, 0ULL, 0ULL, 0, 0ULL, 0ULL,
                     g_out_buf, 64U, NULL, 0U, NULL),
                     HWCR_ERR_ABA_MISMATCH, "ctrl slot_aba desync rejected");
        CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: ctrl desync");
        CHECK_EQ_U32(ch.ctrl[0]->phase, HWCR_PHASE_IDLE, "slot released cleanly after error");
        CHECK_EQ_INT((int32_t)ch.ctrl[0]->ack_status, HWCR_ERR_ABA_MISMATCH, "ack_status recorded");

        /* 20. Send NaN rejected cleanly leaving slot IDLE */
        st = hwcr_channel_init(&ch, fwd_mem, req_bytes, 4096U, HWCR_DIR_FWD, &cfg);
        CHECK_EQ_INT(st, HWCR_OK, "re-init for send NaN");
        g_in_buf[5] = bits_f32(0xFF800000U); /* -Inf */
        CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 4U, 16U, 0U, 0ULL, 0ULL, &hdr),
                     HWCR_ERR_NONFINITE, "channel_send rejects -Inf (Q8_0 path)");
        CHECK_EQ_U32(ch.ctrl[0]->phase, HWCR_PHASE_IDLE, "slot IDLE after send -Inf");
        CHECK_EQ_U64(ch.next_prod_seq, 1ULL, "next_prod_seq unchanged after send -Inf");

        /* 21. Q8_0 fallback to FP32 exceeds slot cap (128 B fits Q8_0=34 B, not FP32=128 B?
         * Use M=4, H=16 -> 64 elems: Q8_0=68 B->128 B burst, FP32=256 B burst!) */
        {
            size_t small_req = 0U;
            (void)hwcr_channel_required_bytes(128U, &small_req);
            st = hwcr_channel_init(&ch, fwd_mem, small_req, 128U, HWCR_DIR_FWD, &cfg);
            CHECK_EQ_INT(st, HWCR_OK, "small-slot init OK");
            for (i = 0U; i < 64U; ++i) {
                g_in_buf[i] = (i == 0U) ? 1.0e20f : 1.0f;
            }
            CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 4U, 16U, 0U, 0ULL, 0ULL, &hdr),
                         HWCR_ERR_BUF_TOO_SMALL, "Q8_0->FP32 fallback overflow returns BUF_TOO_SMALL");
            CHECK_EQ_U32(ch.ctrl[0]->phase, HWCR_PHASE_IDLE, "slot IDLE after fallback BUF_TOO_SMALL");
        }

        /* 22. Spin timeout failsafe (Producer timeout, Consumer timeout, backwards clock, Dekker) */
        {
            fake_clock_t tclk = { 0ULL, 10000000ULL, 0, 0 }; /* +10 ms per read -> hits 45 ms in 5 */
            hwcr_config_t tcfg = cfg;
            tcfg.timeout_ns = HWCR_DEFAULT_TIMEOUT_NS;
            tcfg.now_ns = fake_clock_read;
            tcfg.clock_ctx = &tclk;

            st = hwcr_channel_init(&ch, fwd_mem, req_bytes, 4096U, HWCR_DIR_FWD, &tcfg);
            CHECK_EQ_INT(st, HWCR_OK, "timeout test init OK");

            /* Consumer times out cleanly on IDLE slot 0 */
            fill_sentinel(g_out_buf, 64U);
            CHECK_EQ_INT(hwcr_channel_recv(&ch, 0ULL, 0ULL, 0, 0ULL, 0ULL,
                         g_out_buf, 64U, NULL, 0U, NULL),
                         HWCR_ERR_TIMEOUT, "consumer timeout on IDLE slot");
            CHECK_EQ_U32(ch.ctrl[0]->cons_want, 0U, "cons_want rolled back to 0");
            CHECK_EQ_U32(ch.ctrl[0]->phase, HWCR_PHASE_IDLE, "phase still IDLE");
            CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: cons timeout");

            /* Producer sends seq=1 (slot 0) and seq=2 (slot 1); seq=3 targets slot 0 -> timeout */
            for (i = 0U; i < 64U; ++i) g_in_buf[i] = 2.0f;
            CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 2U, 16U, 0U, 0ULL, 0ULL, &hdr),
                         HWCR_OK, "fill slot 0");
            CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 2U, 16U, 0U, 0ULL, 0ULL, &hdr),
                         HWCR_OK, "fill slot 1");
            tclk.calls = 0;
            CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 2U, 16U, 0U, 0ULL, 0ULL, &hdr),
                         HWCR_ERR_TIMEOUT, "producer timeout when both slots READY");
            CHECK_EQ_U32(ch.ctrl[0]->prod_want, 0U, "prod_want rolled back to 0");
            CHECK_EQ_U32(ch.ctrl[0]->phase, HWCR_PHASE_READY, "slot 0 stays READY");

            /* Consumer drains slot 0 -> producer recovers immediately! */
            CHECK_EQ_INT(hwcr_channel_recv(&ch, 0ULL, 0ULL, 0, 0ULL, 0ULL,
                         g_out_buf, 64U, NULL, 0U, NULL),
                         HWCR_OK, "consumer drains slot 0 after timeout");
            CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 2U, 16U, 0U, 0ULL, 0ULL, &hdr),
                         HWCR_OK, "producer recovers cleanly on slot 0");

            /* Dekker contention timeout: hold cons_want=1, turn=1 */
            ch.ctrl[1]->phase = HWCR_PHASE_READY;
            ch.ctrl[1]->cons_want = 1U;
            ch.ctrl[1]->turn = 1U;
            CHECK_EQ_INT(hwcr_channel_send(&ch, g_in_buf, 2U, 16U, 0U, 0ULL, 0ULL, &hdr),
                         HWCR_ERR_TIMEOUT, "Dekker contention timeout returns TIMEOUT");
            CHECK_EQ_U32(ch.ctrl[1]->prod_want, 0U, "prod_want rolled back on Dekker timeout");

            /* Backwards-jumping clock fails closed */
            tclk.now_ns = 50000000ULL;
            tclk.step_ns = 1000ULL;
            tclk.calls = 0;
            tclk.jump_backwards_at = 2;
            ch.ctrl[1]->cons_want = 0U;
            ch.ctrl[1]->phase = HWCR_PHASE_IDLE;
            CHECK_EQ_INT(hwcr_channel_recv(&ch, 0ULL, 0ULL, 0, 0ULL, 0ULL,
                         g_out_buf, 64U, NULL, 0U, NULL),
                         HWCR_ERR_TIMEOUT, "backwards monotonic clock fails closed");
        }

        /* 23. Verify pingpong echo payload CRC mismatch rejected w/ sentinel intact */
        {
            hwcr_pingpong_t pp;
            hwcr_frame_header_t fwd_h, rx_fh, tx_eh;
            st = hwcr_pingpong_init(&pp, fwd_mem, req_bytes, echo_mem, req_bytes, 4096U, &cfg);
            CHECK_EQ_INT(st, HWCR_OK, "echo tamper pp init OK");
            for (i = 0U; i < 64U; ++i) g_in_buf[i] = 3.0f;
            CHECK_EQ_INT(hwcr_pingpong_send_fwd(&pp, g_in_buf, 2U, 16U, &fwd_h),
                         HWCR_OK, "send_fwd for echo tamper");
            CHECK_EQ_INT(hwcr_pingpong_recv_and_echo(&pp, g_work_buf, 64U, NULL, 0U, &rx_fh, &tx_eh),
                         HWCR_OK, "recv_and_echo for echo tamper");
            /* Pretend expected sent CRC was different */
            fwd_h.crc32c_payload ^= 0xDEADBEEFU;
            fill_sentinel(g_out_buf, 64U);
            CHECK_EQ_INT(hwcr_pingpong_recv_echo(&pp, &fwd_h, 1, g_out_buf, 64U, NULL, 0U, NULL),
                         HWCR_ERR_ECHO_MISMATCH, "echo CRC mismatch rejected");
            CHECK(check_sentinel_intact(g_out_buf, 64U), "sentinel intact: echo CRC mismatch");
        }

        (void)get_le32; /* silence if unused */
#undef RESET_COPY
    }
}

/* =========================================================================
 * Synthetic hop-time model — STRICTLY [MODEL_ASSUMPTION], NOT silicon data!
 * ========================================================================= */
static void print_hop_time_model(void) {
    /* Reference baseline cited ONLY from BACKLOG_2027.md line 112:
     *   Win11 blocking cross-vendor hop baseline = 46-67 us.
     * Everything below is a pure analytical [MODEL_ASSUMPTION] for sensitivity
     * planning on dual WC ping-pong rings, NOT a hardware measurement. */
    const double wc_fixed_us = 3.5;     /* [MODEL_ASSUMPTION] PCIe doorbell + sfence + spin wake */
    const double crc_gbps    = 12.0;    /* [MODEL_ASSUMPTION] host CRC-32C / verify throughput */
    const double bw_gbps     = 20.0;    /* [MODEL_ASSUMPTION] effective cross-vendor WC burst BW */
    const struct {
        const char *label;
        uint32_t m_tokens;
        uint32_t hidden_dim;
        int q8_0;
    } cases[] = {
        { "Decode M=1, H=1024 (FP32)",         1U, 1024U, 0 },
        { "Prefill M=4, H=256 (FP32 raw)",     4U,  256U, 0 },
        { "Prefill M=4, H=256 (Q8_0)",         4U,  256U, 1 },
        { "Prefill M=4, H=4096 (FP32 raw)",    4U, 4096U, 0 },
        { "Prefill M=4, H=4096 (Q8_0)",        4U, 4096U, 1 }
    };
    size_t i;

    printf("\n--- Synthetic One-Way Hop-Time Model [MODEL_ASSUMPTION] ---\n");
    printf("(Separate from BACKLOG_2027.md Win11 baseline: 46-67 us/hop; NOT a silicon receipt!)\n");
    printf("Assumed constants: fixed=%.1f us, WC_BW=%.1f GB/s, CRC=%.1f GB/s\n",
           wc_fixed_us, bw_gbps, crc_gbps);
    for (i = 0U; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        uint32_t elems = cases[i].m_tokens * cases[i].hidden_dim;
        uint32_t pbytes = 0U, qb = 0U;
        size_t burst = 0U;
        double wire_us, crc_us, total_us;
        if (cases[i].q8_0) {
            (void)hwcr_payload_size_q8_0(elems, &qb, &pbytes);
        } else {
            (void)hwcr_payload_size_fp32(elems, &pbytes);
        }
        (void)hwcr_round_up_128((size_t)pbytes, &burst);
        /* 128 B header + burst payload */
        wire_us = ((double)(HWCR_HEADER_BYTES + burst)) / (bw_gbps * 1000.0);
        crc_us  = ((double)(HWCR_HEADER_BYTES + pbytes)) / (crc_gbps * 1000.0);
        total_us = wc_fixed_us + wire_us + crc_us;
        printf("  %-34s  payload=%5u B  burst=%5lu B  modeled=%.2f us [MODEL_ASSUMPTION]\n",
               cases[i].label, pbytes, (unsigned long)burst, total_us);
    }
}

int main(void) {
    double sqnr_g = 0.0, sqnr_l = 0.0, sqnr_o = 0.0, sqnr_s = 0.0;

    printf("hybrid_wc_ring single-threaded oracle suite (atomic_mode=%s)\n",
           hwcr_atomic_mode());

    test_constants_and_crc32c();
    test_fp16_exhaustive();
    test_q8_0_codec_and_sqnr(&sqnr_g, &sqnr_l, &sqnr_o, &sqnr_s);
    test_pingpong_roundtrips();
    test_negative_fail_closed();

    printf("\nQ8_0 SQNR vs FP64 oracle (M=8, H=1024, 8192 elems, target >= 34.0 dB):\n");
    printf("  Gaussian N(0,1):          %.2f dB\n", sqnr_g);
    printf("  Laplace(0,1):             %.2f dB\n", sqnr_l);
    printf("  Outlier-spiked (1%% x8):   %.2f dB\n", sqnr_o);
    printf("  Small-scale (1e-3*N01):   %.2f dB\n", sqnr_s);

    print_hop_time_model();

    printf("\nSUMMARY: assertions=%llu failures=%llu\n",
           (unsigned long long)g_asserts, (unsigned long long)g_failures);
    return (g_failures == 0ULL) ? 0 : 1;
}
