/* SPDX-License-Identifier: MIT-0 */
/*
 * test_loomkv_tilestream.c — Verification suite for LoomKV TileStream (K11).
 *
 * Tests:
 *   1. Integrity primitives (FNV-1a64, CRC-32C), SG16 shuffle, codebook checks
 *   2. Exact 0-ULP bit-identical BF16 roundtrip (all 65,536 bit patterns,
 *      LLM-like synthetic KV, random, zero, 0xFFFF, odd shapes, raw fallback)
 *   3. Honest compression ratios vs 0.72x target ([MODEL_ASSUMPTION] labeled)
 *   4. Fail-closed header/digest/pad/escape-count/ABA checks & atomic rollback
 *   5. Deferred batched store length table & Store->Load stall prevention
 *   6. 4-buffer ord=1 COPY / ord=0 CCS load-ring stress (10,000 tiles, zero leak)
 *   7. FragPack 128x128 dpas.8x8 bijection, VNNI adjacency, & codec interplay
 */
#include "loomkv_tilestream.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Minimal Test Harness & Deterministic PRNG (SplitMix64 + Box-Muller)
 * ========================================================================= */
static uint64_t g_assertions = 0u;
static uint64_t g_failures   = 0u;
static uint64_t g_suites_run = 0u;
static uint64_t g_suites_ok  = 0u;

#define CHECK(cond) do {                                                     \
    g_assertions += 1u;                                                      \
    if (!(cond)) {                                                           \
        g_failures += 1u;                                                    \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
    }                                                                        \
} while (0)

#define CHECK_EQ_I(a, b) do {                                                \
    int _va = (int)(a);                                                      \
    int _vb = (int)(b);                                                      \
    g_assertions += 1u;                                                      \
    if (_va != _vb) {                                                        \
        g_failures += 1u;                                                    \
        fprintf(stderr, "FAIL %s:%d: %s (%d %s) != %s (%d %s)\n",            \
                __FILE__, __LINE__, #a, _va, lkv_status_str(_va),            \
                #b, _vb, lkv_status_str(_vb));                               \
    }                                                                        \
} while (0)

static uint64_t rng_next_u64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_next_uniform(uint64_t *state) {
    uint64_t r = rng_next_u64(state) >> 11;
    return (double)r * (1.0 / 9007199254740992.0);
}

static double rng_next_gauss(uint64_t *state) {
    double u1 = rng_next_uniform(state);
    double u2 = rng_next_uniform(state);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static void wr_u32_le_test(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void wr_u64_le_test(uint8_t *p, uint64_t v) {
    wr_u32_le_test(p, (uint32_t)(v & 0xFFFFFFFFu));
    wr_u32_le_test(p + 4, (uint32_t)(v >> 32));
}

static void reseal_frame(uint8_t *buf, size_t total_len) {
    uint64_t digest = lkv_fnv1a64(buf + LKV_HEADER_BYTES,
                                  total_len - LKV_HEADER_BYTES);
    uint32_t crc;
    wr_u64_le_test(buf + 64, digest);
    crc = lkv_crc32c(buf, 76u);
    wr_u32_le_test(buf + 76, crc);
}

static void fill_sentinel(uint16_t *buf, size_t elems) {
    size_t i;
    for (i = 0u; i < elems; ++i) {
        buf[i] = 0xA55Au;
    }
}

/* Synthetic LLM-like BF16 KV generators ([MODEL_ASSUMPTION]). */
static void gen_llm_kv_tight(uint16_t *dst, size_t n, uint64_t seed) {
    uint64_t st = seed;
    size_t i;
    for (i = 0u; i < n; ++i) {
        double val = rng_next_gauss(&st) * 0.55;
        if ((rng_next_u64(&st) & 255u) == 0u) {
            /* ~0.39% sparse outlier channels (attention sinks / massive acts) */
            val *= 10.0;
        }
        dst[i] = lkv_fp32_to_bf16_rne((float)val);
    }
}

static void gen_llm_kv_skewed_exp(uint16_t *dst, size_t n, uint64_t seed) {
    /* Exponents concentrated around +/- [0.5, 4.0) (6 dominant hi bytes) with
     * ~4% near-tail values and ~0.5% rare outlier exponents. */
    static const uint8_t dom[6]  = { 0x3Eu, 0x3Fu, 0x40u, 0xBEu, 0xBFu, 0xC0u };
    static const uint8_t tail[6] = { 0x3Du, 0x41u, 0xBDu, 0xC1u, 0x3Cu, 0xBCu };
    uint64_t st = seed;
    size_t i;
    for (i = 0u; i < n; ++i) {
        uint64_t r = rng_next_u64(&st);
        uint32_t pct = (uint32_t)(r % 1000u);
        uint8_t  hi;
        uint8_t  lo = (uint8_t)((r >> 16) & 0xFFu);
        if (pct < 935u) {
            hi = dom[(r >> 24) % 6u];
        } else if (pct < 992u) {
            hi = tail[(r >> 24) % 6u];
        } else {
            hi = (uint8_t)(0x30u + ((r >> 24) % 32u));
        }
        dst[i] = (uint16_t)(((uint16_t)hi << 8) | (uint16_t)lo);
    }
}

static void gen_llm_kv_wide(uint16_t *dst, size_t n, uint64_t seed) {
    /* Wider-spread synthetic KV (stronger log-scale + 5% heavy outliers). */
    uint64_t st = seed;
    size_t i;
    for (i = 0u; i < n; ++i) {
        double val = rng_next_gauss(&st) * 1.8;
        if ((rng_next_u64(&st) % 20u) == 0u) {
            val *= (1.0 + 32.0 * rng_next_uniform(&st));
        }
        dst[i] = lkv_fp32_to_bf16_rne((float)val);
    }
}

static void gen_high_exp_spread_bf16(uint16_t *dst, size_t n, uint64_t seed) {
    /* 20 equally frequent exponent/sign hi bytes: exceeds 14-symbol codebook. */
    uint64_t st = seed;
    size_t i;
    for (i = 0u; i < n; ++i) {
        uint64_t r = rng_next_u64(&st);
        uint32_t band = (uint32_t)(r % 20u);
        uint8_t  sign = (band >= 10u) ? 0x80u : 0x00u;
        uint8_t  hi   = (uint8_t)(sign | (0x38u + (band % 10u)));
        uint8_t  lo   = (uint8_t)((r >> 16) & 0xFFu);
        dst[i] = (uint16_t)(((uint16_t)hi << 8) | (uint16_t)lo);
    }
}

static void gen_uniform_random_bf16(uint16_t *dst, size_t n, uint64_t seed) {
    uint64_t st = seed;
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = (uint16_t)(rng_next_u64(&st) & 0xFFFFu);
    }
}

/* =========================================================================
 * Suite 1: Primitives, SG16 Register Shuffle & Codebook Validation
 * ========================================================================= */
static void suite1_primitives(void) {
    uint64_t f0, fa, fb;
    uint32_t c_std;
    uint8_t  reg[LKV_SG16_LANES];
    uint32_t k;
    lkv_codebook_t cb, bad;
    uint16_t sample[4] = { 0x0000u, 0x0000u, 0x3F80u, 0xBF80u };
    uint32_t u_nan = 0x7F800001u; /* signaling NaN */
    float    f_nan = 0.0f;
    uint16_t b_nan;
    uint64_t before = g_failures;

    g_suites_run += 1u;

    f0 = lkv_fnv1a64("", 0u);
    fa = lkv_fnv1a64("a", 1u);
    fb = lkv_fnv1a64("foobar", 6u);
    CHECK(f0 == 0xCBF29CE484222325ULL);
    CHECK(fa == 0xAF63DC4C8601EC8CULL);
    CHECK(fb == 0x85944171F73967E8ULL);

    c_std = lkv_crc32c("123456789", 9u);
    CHECK(c_std == 0xE3069283u);
    CHECK(lkv_crc32c("", 0u) == 0u);

    for (k = 0u; k < LKV_SG16_LANES; ++k) {
        reg[k] = (uint8_t)(0xA0u + k);
    }
    for (k = 0u; k < 32u; ++k) {
        CHECK(lkv_sg16_shuffle_u8(reg, k) == reg[k & 0xFu]);
    }

    CHECK_EQ_I(lkv_codebook_build(sample, 4u, &cb), LKV_OK);
    CHECK_EQ_I(lkv_codebook_validate(&cb), LKV_OK);
    CHECK(cb.sg16_lut[7] == 0u && cb.sg16_lut[15] == 0u);
    CHECK(cb.sg16_lut[0] == 0x00u); /* highest frequency */

    /* Bad version */
    bad = cb;
    bad.version = 99u;
    CHECK_EQ_I(lkv_codebook_validate(&bad), LKV_ERR_CODEBOOK_INVALID);

    /* Bad sentinel */
    bad = cb;
    bad.sg16_lut[7] = 0x55u;
    bad.digest64 = lkv_fnv1a64(bad.sg16_lut, LKV_SG16_LANES);
    CHECK_EQ_I(lkv_codebook_validate(&bad), LKV_ERR_CODEBOOK_INVALID);

    /* Duplicate symbol */
    bad = cb;
    bad.sg16_lut[1] = bad.sg16_lut[0];
    bad.digest64 = lkv_fnv1a64(bad.sg16_lut, LKV_SG16_LANES);
    CHECK_EQ_I(lkv_codebook_validate(&bad), LKV_ERR_CODEBOOK_INVALID);

    /* Digest tamper */
    bad = cb;
    bad.digest64 ^= 1ULL;
    CHECK_EQ_I(lkv_codebook_validate(&bad), LKV_ERR_CODEBOOK_INVALID);

    /* Empty sample build still yields valid distinct codebook */
    CHECK_EQ_I(lkv_codebook_build(NULL, 0u, &cb), LKV_OK);
    CHECK_EQ_I(lkv_codebook_validate(&cb), LKV_OK);

    /* FP32 <-> BF16 edge checks */
    CHECK(lkv_fp32_to_bf16_rne(0.0f) == 0x0000u);
    CHECK(lkv_fp32_to_bf16_rne(-0.0f) == 0x8000u);
    CHECK(lkv_fp32_to_bf16_rne(1.0f) == 0x3F80u);
    CHECK(lkv_fp32_to_bf16_rne(-2.0f) == 0xC000u);
    CHECK(lkv_bf16_to_fp32(0x3F80u) == 1.0f);
    CHECK(lkv_fp32_to_bf16_rne((float)INFINITY) == 0x7F80u);
    CHECK(lkv_fp32_to_bf16_rne((float)-INFINITY) == 0xFF80u);
    memcpy(&f_nan, &u_nan, sizeof(f_nan));
    b_nan = lkv_fp32_to_bf16_rne(f_nan);
    CHECK((b_nan & 0x7F80u) == 0x7F80u && (b_nan & 0x007Fu) != 0u);

    /* Round-to-nearest-even halfway tie check */
    {
        uint32_t u_even = 0x3F808000u; /* LSB=0, halfway -> stays 0x3F80 */
        uint32_t u_odd  = 0x3F818000u; /* LSB=1, halfway -> rounds to 0x3F82 */
        float fe = 0.0f, fo = 0.0f;
        memcpy(&fe, &u_even, sizeof(fe));
        memcpy(&fo, &u_odd, sizeof(fo));
        CHECK(lkv_fp32_to_bf16_rne(fe) == 0x3F80u);
        CHECK(lkv_fp32_to_bf16_rne(fo) == 0x3F82u);
    }

    if (g_failures == before) g_suites_ok += 1u;
    printf("[Suite 1] primitives/SG16/codebook: %s\n",
           (g_failures == before) ? "PASS" : "FAIL");
}

/* =========================================================================
 * Helper for exact roundtrip + ratio print
 * ========================================================================= */
static void check_roundtrip_case(const char *label,
                                 const uint16_t *src,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint32_t tile_id,
                                 uint64_t gen,
                                 int force_raw,
                                 int expect_raw_fallback,
                                 int expect_under_072,
                                 lkv_ts_encode_stats_t *stats_out) {
    uint32_t elems = rows * cols;
    size_t   max_wire = lkv_ts_max_encoded_bytes(rows, cols);
    uint8_t *wire = (uint8_t *)malloc(max_wire);
    uint16_t *dst = (uint16_t *)malloc((size_t)elems * sizeof(uint16_t));
    size_t   wire_len = 0u;
    lkv_ts_tile_desc_t desc;
    lkv_ts_expected_t  exp;
    lkv_ts_header_t    hdr;
    lkv_ts_encode_stats_t st;
    double wire_ratio, payload_ratio, pri_pct, sec_pct, raw_esc_pct;

    CHECK(wire != NULL && dst != NULL);
    if (!wire || !dst) {
        free(wire);
        free(dst);
        return;
    }

    memset(&desc, 0, sizeof(desc));
    desc.rows       = rows;
    desc.cols       = cols;
    desc.tile_id    = tile_id;
    desc.generation = gen;

    fill_sentinel(dst, (size_t)elems);
    CHECK_EQ_I(lkv_ts_encode(src, &desc, NULL, force_raw, wire, max_wire, &wire_len, &st),
               LKV_OK);
    CHECK(wire_len <= (size_t)elems * 2u + LKV_HEADER_BYTES);
    CHECK(wire_len == (size_t)st.packed_bytes);
    if (expect_raw_fallback >= 0) {
        CHECK((int)st.used_raw_fallback == expect_raw_fallback);
    }

    memset(&exp, 0, sizeof(exp));
    exp.check_shape      = 1u;
    exp.check_tile_id    = 1u;
    exp.check_generation = 1u;
    exp.rows             = rows;
    exp.cols             = cols;
    exp.tile_id          = tile_id;
    exp.generation       = gen;

    CHECK_EQ_I(lkv_ts_decode(wire, wire_len, &exp, dst, (size_t)elems, &hdr), LKV_OK);
    CHECK(memcmp(src, dst, (size_t)elems * sizeof(uint16_t)) == 0);
    CHECK(hdr.tile_id == tile_id);
    CHECK(hdr.generation == gen);
    CHECK(hdr.rows == rows && hdr.cols == cols);
    CHECK(hdr.raw_bytes == elems * 2u);
    CHECK(hdr.packed_bytes == (uint32_t)wire_len);

    wire_ratio    = (double)st.packed_bytes / (double)st.raw_bytes;
    payload_ratio = (double)st.payload_bytes / (double)st.raw_bytes;
    pri_pct       = 100.0 * (double)st.pri_hits / (double)elems;
    sec_pct       = 100.0 * (double)st.sec_hits / (double)elems;
    raw_esc_pct   = 100.0 * (double)st.raw_hi_escapes / (double)elems;

    if (expect_under_072) {
        CHECK(wire_ratio <= 0.72);
    }

    printf("  %-28s %4ux%-4u raw=%6uB packed=%6uB wire=%.4fx payload=%.4fx "
           "pri=%.2f%% sec=%.2f%% esc=%.2f%% raw_fb=%u\n",
           label, rows, cols, st.raw_bytes, st.packed_bytes,
           wire_ratio, payload_ratio, pri_pct, sec_pct, raw_esc_pct,
           (unsigned)st.used_raw_fallback);

    if (stats_out != NULL) {
        *stats_out = st;
    }

    free(wire);
    free(dst);
}

/* =========================================================================
 * Suite 2 & 3: 0-ULP Bit-Identical Roundtrips & Honest Compression Ratios
 * ========================================================================= */
static void suite2_3_roundtrip_and_ratios(void) {
    uint16_t *buf_128x128 = (uint16_t *)malloc(16384u * sizeof(uint16_t));
    uint16_t *buf_512x128 = (uint16_t *)malloc(65536u * sizeof(uint16_t));
    uint16_t *buf_all65k  = (uint16_t *)malloc(65536u * sizeof(uint16_t));
    uint16_t *buf_odd     = (uint16_t *)malloc(129u * 127u * sizeof(uint16_t));
    uint32_t  i;
    uint64_t  before = g_failures;

    static const uint32_t odd_shapes[][2] = {
        { 1u, 1u }, { 1u, 2u }, { 1u, 3u }, { 1u, 4u },
        { 1u, 5u }, { 1u, 6u }, { 1u, 7u }, { 1u, 8u },
        { 3u, 5u }, { 17u, 19u }, { 127u, 129u }
    };

    g_suites_run += 1u;
    CHECK(buf_128x128 && buf_512x128 && buf_all65k && buf_odd);
    if (!buf_128x128 || !buf_512x128 || !buf_all65k || !buf_odd) {
        free(buf_128x128);
        free(buf_512x128);
        free(buf_all65k);
        free(buf_odd);
        return;
    }

    printf("[Suite 2+3] 0-ULP roundtrip & honest compression ratios:\n");

    /* LLM-like synthetic distributions ([MODEL_ASSUMPTION]) */
    gen_llm_kv_tight(buf_512x128, 65536u, 0x1111222233334444ULL);
    check_roundtrip_case("LLM-tight (128x4x128) [MA]", buf_512x128, 512u, 128u,
                         10u, 1001ULL, 0, 0, 1, NULL);

    gen_llm_kv_tight(buf_128x128, 16384u, 0x5555666677778888ULL);
    check_roundtrip_case("LLM-tight (128x128) [MA]", buf_128x128, 128u, 128u,
                         11u, 1002ULL, 0, 0, 1, NULL);

    gen_llm_kv_skewed_exp(buf_512x128, 65536u, 0xAAAABBBBCCCCDDDDULL);
    check_roundtrip_case("LLM-skew-exp (128x4x128)[MA]", buf_512x128, 512u, 128u,
                         12u, 1003ULL, 0, 0, 1, NULL);

    gen_llm_kv_skewed_exp(buf_128x128, 16384u, 0x0123456789ABCDEFULL);
    check_roundtrip_case("LLM-skew-exp (128x128) [MA]", buf_128x128, 128u, 128u,
                         13u, 1004ULL, 0, 0, 1, NULL);

    gen_llm_kv_wide(buf_512x128, 65536u, 0xFEEDFACECAFEBABEULL);
    check_roundtrip_case("LLM-wide-out (128x4x128)[MA]", buf_512x128, 512u, 128u,
                         14u, 1005ULL, 0, 0, 0, NULL);

    gen_high_exp_spread_bf16(buf_512x128, 65536u, 0xC0DEC0DEC0DEC0DEULL);
    check_roundtrip_case("Spread-20exp (128x4x128)[MA]", buf_512x128, 512u, 128u,
                         15u, 1006ULL, 0, 0, 0, NULL);

    /* Uniform random BF16 -> incompressible, MUST cleanly fall back to raw */
    gen_uniform_random_bf16(buf_128x128, 16384u, 0xDEADBEEF12345678ULL);
    check_roundtrip_case("Uniform-random (128x128)", buf_128x128, 128u, 128u,
                         20u, 2001ULL, 0, 1, 0, NULL);

    /* All-zero */
    memset(buf_128x128, 0, 16384u * sizeof(uint16_t));
    check_roundtrip_case("All-zero (0x0000)", buf_128x128, 128u, 128u,
                         21u, 2002ULL, 0, 0, 1, NULL);

    /* All-0xFFFF (negative quiet NaN payload) */
    for (i = 0u; i < 16384u; ++i) buf_128x128[i] = 0xFFFFu;
    check_roundtrip_case("All-0xFFFF (qNaN)", buf_128x128, 128u, 128u,
                         22u, 2003ULL, 0, 0, 1, NULL);

    /* Exhaustive ALL 65,536 BF16 bit patterns (subnormals, +-0, +-Inf, all sNaN/qNaN) */
    for (i = 0u; i < 65536u; ++i) buf_all65k[i] = (uint16_t)i;
    check_roundtrip_case("ALL-65536-BF16-patterns", buf_all65k, 256u, 256u,
                         23u, 2004ULL, 0, 1, 0, NULL);

    /* Special-values-heavy compressible tile (preserves exact sNaN/qNaN/subnormal bits) */
    {
        static const uint16_t specials[16] = {
            0x0000u, 0x8000u, /* +0, -0 */
            0x7F80u, 0xFF80u, /* +Inf, -Inf */
            0x0001u, 0x8001u, /* min +subnormal, -subnormal */
            0x007Fu, 0x807Fu, /* max +subnormal, -subnormal */
            0x7F81u, 0x7F95u, /* +sNaN payloads */
            0xFF83u, 0xFFAAu, /* -sNaN payloads */
            0x7FC0u, 0x7FC7u, /* +qNaN payloads */
            0xFFC0u, 0xFFFFu  /* -qNaN payloads */
        };
        for (i = 0u; i < 16384u; ++i) {
            buf_128x128[i] = specials[i & 15u];
        }
        check_roundtrip_case("Specials+sNaN/qNaN/subnorm", buf_128x128, 128u, 128u,
                             24u, 2005ULL, 0, 0, 1, NULL);
    }

    /* Forced raw mode */
    memset(buf_128x128, 0, 16384u * sizeof(uint16_t));
    check_roundtrip_case("Force-raw (all-zero)", buf_128x128, 128u, 128u,
                         25u, 2006ULL, 1, 1, 0, NULL);

    /* Odd non-power-of-two shapes verifying 3-bit packing & 4B pad across all mod 8 */
    for (i = 0u; i < (uint32_t)(sizeof(odd_shapes) / sizeof(odd_shapes[0])); ++i) {
        uint32_t r = odd_shapes[i][0];
        uint32_t c = odd_shapes[i][1];
        uint32_t n = r * c;
        size_t   max_w = lkv_ts_max_encoded_bytes(r, c);
        uint8_t *wire = (uint8_t *)malloc(max_w);
        uint16_t *out = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
        size_t   wlen = 0u;
        lkv_ts_tile_desc_t desc;
        CHECK(wire && out);
        gen_llm_kv_skewed_exp(buf_odd, n, 0x99990000ULL + i);
        desc.rows = r;
        desc.cols = c;
        desc.tile_id = 100u + i;
        desc.generation = 5000ULL + i;
        fill_sentinel(out, n);
        CHECK_EQ_I(lkv_ts_encode(buf_odd, &desc, NULL, 0, wire, max_w, &wlen, NULL), LKV_OK);
        CHECK(wlen <= (size_t)n * 2u + LKV_HEADER_BYTES);
        CHECK_EQ_I(lkv_ts_decode(wire, wlen, NULL, out, n, NULL), LKV_OK);
        CHECK(memcmp(buf_odd, out, (size_t)n * sizeof(uint16_t)) == 0);
        free(wire);
        free(out);
    }

    /* External codebook build + validate match */
    {
        lkv_codebook_t cb, other_cb;
        uint8_t *wire = (uint8_t *)malloc(lkv_ts_max_encoded_bytes(128u, 128u));
        uint16_t *out = (uint16_t *)malloc(16384u * sizeof(uint16_t));
        size_t wlen = 0u;
        lkv_ts_tile_desc_t desc = { 128u, 128u, 33u, 777ULL };
        lkv_ts_expected_t exp;

        gen_llm_kv_tight(buf_128x128, 16384u, 0x1234567890ULL);
        CHECK_EQ_I(lkv_codebook_build(buf_128x128, 16384u, &cb), LKV_OK);
        gen_uniform_random_bf16(buf_odd, 1024u, 0xABCDEF01ULL);
        CHECK_EQ_I(lkv_codebook_build(buf_odd, 1024u, &other_cb), LKV_OK);

        CHECK_EQ_I(lkv_ts_encode(buf_128x128, &desc, &cb, 0, wire,
                                 lkv_ts_max_encoded_bytes(128u, 128u), &wlen, NULL),
                   LKV_OK);

        memset(&exp, 0, sizeof(exp));
        exp.check_codebook = 1u;
        exp.codebook       = &cb;
        fill_sentinel(out, 16384u);
        CHECK_EQ_I(lkv_ts_decode(wire, wlen, &exp, out, 16384u, NULL), LKV_OK);
        CHECK(memcmp(buf_128x128, out, 16384u * sizeof(uint16_t)) == 0);

        exp.codebook = &other_cb;
        fill_sentinel(out, 16384u);
        CHECK_EQ_I(lkv_ts_decode(wire, wlen, &exp, out, 16384u, NULL),
                   LKV_ERR_CODEBOOK_MISMATCH);
        for (i = 0u; i < 16384u; ++i) CHECK(out[i] == 0xA55Au);

        free(wire);
        free(out);
    }

    free(buf_128x128);
    free(buf_512x128);
    free(buf_all65k);
    free(buf_odd);

    if (g_failures == before) g_suites_ok += 1u;
    printf("[Suite 2+3] roundtrip & ratios: %s\n",
           (g_failures == before) ? "PASS" : "FAIL");
}

/* =========================================================================
 * Suite 4: Fail-Closed Validation & Guaranteed Atomic Rollback
 * ========================================================================= */
static void assert_sentinel_untouched(const uint16_t *buf, size_t elems) {
    size_t i;
    int clean = 1;
    for (i = 0u; i < elems; ++i) {
        if (buf[i] != 0xA55Au) {
            clean = 0;
            break;
        }
    }
    CHECK(clean);
}

static void suite4_fail_closed_rollback(void) {
    enum { R = 64u, C = 64u, N = R * C };
    uint16_t src[N];
    uint16_t out[N];
    uint16_t sent_check[N];
    uint8_t  wire[LKV_HEADER_BYTES + N * 2u + 64u];
    uint8_t  tamper[LKV_HEADER_BYTES + N * 2u + 64u];
    size_t   wlen = 0u;
    lkv_ts_tile_desc_t desc = { R, C, 42u, 0x0000000500000009ULL };
    lkv_ts_expected_t  exp;
    lkv_ts_header_t    hdr;
    size_t i;
    uint64_t before = g_failures;

    g_suites_run += 1u;
    fill_sentinel(sent_check, N);
    gen_llm_kv_skewed_exp(src, N, 0x42424242ULL);

    CHECK_EQ_I(lkv_ts_encode(src, &desc, NULL, 0, wire, sizeof(wire), &wlen, NULL), LKV_OK);
    CHECK(wlen < LKV_HEADER_BYTES + N * 2u);

    /* Overflow & undersized encode buffer checks */
    CHECK(lkv_ts_max_encoded_bytes(0u, 128u) == 0u);
    CHECK(lkv_ts_max_encoded_bytes(65536u, 65536u) == 0u);
    {
        size_t dummy = 999u;
        CHECK_EQ_I(lkv_ts_encode(src, &desc, NULL, 0, tamper, wlen - 1u, &dummy, NULL),
                   LKV_ERR_BUF_TOO_SMALL);
        CHECK(dummy == 999u);
    }

    /* Bad magic */
    memcpy(tamper, wire, wlen);
    tamper[0] ^= 0x01u;
    fill_sentinel(out, N);
    CHECK_EQ_I(lkv_ts_decode(tamper, wlen, NULL, out, N, &hdr), LKV_ERR_BAD_MAGIC);
    assert_sentinel_untouched(out, N);

    /* Bad version */
    memcpy(tamper, wire, wlen);
    tamper[4] ^= 0x01u;
    fill_sentinel(out, N);
    CHECK_EQ_I(lkv_ts_decode(tamper, wlen, NULL, out, N, &hdr), LKV_ERR_BAD_VERSION);
    assert_sentinel_untouched(out, N);

    /* Sweep every remaining header byte [6..79] with a 1-bit flip */
    for (i = 6u; i < LKV_HEADER_BYTES; ++i) {
        memcpy(tamper, wire, wlen);
        tamper[i] ^= 0x40u;
        fill_sentinel(out, N);
        CHECK_EQ_I(lkv_ts_decode(tamper, wlen, NULL, out, N, NULL), LKV_ERR_BAD_HEADER_CRC);
        assert_sentinel_untouched(out, N);
    }

    /* Bit flips across compressed payload (start, middle, near-end, final byte) */
    {
        size_t offsets[4];
        offsets[0] = LKV_HEADER_BYTES;
        offsets[1] = LKV_HEADER_BYTES + (wlen - LKV_HEADER_BYTES) / 2u;
        offsets[2] = wlen - 2u;
        offsets[3] = wlen - 1u;
        for (i = 0u; i < 4u; ++i) {
            memcpy(tamper, wire, wlen);
            tamper[offsets[i]] ^= 0x01u;
            fill_sentinel(out, N);
            CHECK_EQ_I(lkv_ts_decode(tamper, wlen, NULL, out, N, NULL), LKV_ERR_BAD_DIGEST);
            assert_sentinel_untouched(out, N);
        }
    }

    /* Truncation tests (0, 1, 79, 80, half, wlen - 1) */
    {
        size_t truncs[6] = { 0u, 1u, LKV_HEADER_BYTES - 1u, LKV_HEADER_BYTES, wlen / 2u, wlen - 1u };
        for (i = 0u; i < 6u; ++i) {
            fill_sentinel(out, N);
            CHECK_EQ_I(lkv_ts_decode(wire, truncs[i], NULL, out, N, NULL), LKV_ERR_TRUNCATED);
            assert_sentinel_untouched(out, N);
        }
    }

    /* Trailing bytes */
    memcpy(tamper, wire, wlen);
    tamper[wlen] = 0u;
    fill_sentinel(out, N);
    CHECK_EQ_I(lkv_ts_decode(tamper, wlen + 1u, NULL, out, N, NULL), LKV_ERR_TRAILING_BYTES);
    assert_sentinel_untouched(out, N);

    /* Output buffer too small */
    fill_sentinel(out, N);
    CHECK_EQ_I(lkv_ts_decode(wire, wlen, NULL, out, N - 1u, NULL), LKV_ERR_BUF_TOO_SMALL);
    assert_sentinel_untouched(out, N);

    /* ABA generation, tile_id, and shape mismatches */
    memset(&exp, 0, sizeof(exp));
    exp.check_generation = 1u;
    exp.generation       = desc.generation + 1ULL;
    fill_sentinel(out, N);
    CHECK_EQ_I(lkv_ts_decode(wire, wlen, &exp, out, N, NULL), LKV_ERR_ABA_MISMATCH);
    assert_sentinel_untouched(out, N);

    memset(&exp, 0, sizeof(exp));
    exp.check_tile_id = 1u;
    exp.tile_id       = desc.tile_id + 1u;
    fill_sentinel(out, N);
    CHECK_EQ_I(lkv_ts_decode(wire, wlen, &exp, out, N, NULL), LKV_ERR_TILE_ID_MISMATCH);
    assert_sentinel_untouched(out, N);

    memset(&exp, 0, sizeof(exp));
    exp.check_shape = 1u;
    exp.rows        = R;
    exp.cols        = C + 1u;
    fill_sentinel(out, N);
    CHECK_EQ_I(lkv_ts_decode(wire, wlen, &exp, out, N, NULL), LKV_ERR_SHAPE_MISMATCH);
    assert_sentinel_untouched(out, N);

    /* Raw fallback payload bit flip */
    {
        uint16_t rnd[64];
        uint8_t  rwire[LKV_HEADER_BYTES + 128u];
        uint16_t rout[64];
        size_t   rwlen = 0u;
        lkv_ts_tile_desc_t rdesc = { 8u, 8u, 99u, 1ULL };
        gen_uniform_random_bf16(rnd, 64u, 0x7777ULL);
        CHECK_EQ_I(lkv_ts_encode(rnd, &rdesc, NULL, 0, rwire, sizeof(rwire), &rwlen, NULL), LKV_OK);
        CHECK(rwlen == LKV_HEADER_BYTES + 128u);
        rwire[LKV_HEADER_BYTES + 17u] ^= 0x80u;
        fill_sentinel(rout, 64u);
        CHECK_EQ_I(lkv_ts_decode(rwire, rwlen, NULL, rout, 64u, NULL), LKV_ERR_BAD_DIGEST);
        assert_sentinel_untouched(rout, 64u);
    }

    /* Crafted valid-CRC + valid-FNV-1a64 frames testing pad & escape pre-pass rollback */
    {
        /* Use 1x37 tile so pri_bits = ceil(111/8)=14 bytes (2 trailing pad bits, 2 align pad bytes) */
        enum { M = 37u };
        uint16_t msrc[M];
        uint16_t mout[M];
        uint8_t  mwire[LKV_HEADER_BYTES + M * 2u + 32u];
        size_t   mwlen = 0u;
        lkv_ts_tile_desc_t mdesc = { 1u, M, 7u, 123ULL };
        uint64_t pri_off;
        uint32_t orig_sec;

        /* Build simple explicit codebook for full control of sec_sym_count & raw_hi_count. */
        {
            lkv_codebook_t cb;
            uint16_t sample[16];
            for (i = 0u; i < 16u; ++i) sample[i] = (uint16_t)(i << 8);
            CHECK_EQ_I(lkv_codebook_build(sample, 16u, &cb), LKV_OK);
            /* Make 33 primary hits (0x00), 3 secondary hits (0x07), 1 raw escape (0xFF). */
            for (i = 0u; i < 33u; ++i) msrc[i] = (uint16_t)((cb.sg16_lut[0] << 8) | i);
            for (i = 33u; i < 36u; ++i) msrc[i] = (uint16_t)((cb.sg16_lut[8] << 8) | i);
            msrc[36] = 0xFF12u;
            CHECK_EQ_I(lkv_ts_encode(msrc, &mdesc, &cb, 0, mwire, sizeof(mwire), &mwlen, NULL), LKV_OK);
            /* Verify lo=40B, pri=16B (14B used + 2B align pad), sec=4B (4 syms = 12b = 2B + 2B pad), raw=4B (1B + 3B pad) */
            CHECK(mwlen == LKV_HEADER_BYTES + 40u + 16u + 4u + 4u);
            pri_off = LKV_HEADER_BYTES + 40u;

            /* 1) Tamper 4-byte alignment pad byte in lo_bytes[37..39] with resealed CRC+digest */
            memcpy(tamper, mwire, mwlen);
            tamper[LKV_HEADER_BYTES + 39u] = 0x01u;
            reseal_frame(tamper, mwlen);
            fill_sentinel(mout, M);
            CHECK_EQ_I(lkv_ts_decode(tamper, mwlen, NULL, mout, M, NULL), LKV_ERR_CORRUPT_PAD);
            assert_sentinel_untouched(mout, M);

            /* 2) Tamper unused trailing bits in pri_bits last used byte (pri_bits[13]) */
            memcpy(tamper, mwire, mwlen);
            tamper[pri_off + 13u] |= 0x80u;
            reseal_frame(tamper, mwlen);
            fill_sentinel(mout, M);
            CHECK_EQ_I(lkv_ts_decode(tamper, mwlen, NULL, mout, M, NULL), LKV_ERR_CORRUPT_PAD);
            assert_sentinel_untouched(mout, M);

            /* 3) Tamper primary stream to inject extra escape (pri_esc != sec_sym_count) */
            memcpy(tamper, mwire, mwlen);
            tamper[pri_off + 0u] = (uint8_t)((tamper[pri_off + 0u] & ~0x7u) | 0x7u);
            reseal_frame(tamper, mwlen);
            fill_sentinel(mout, M);
            CHECK_EQ_I(lkv_ts_decode(tamper, mwlen, NULL, mout, M, NULL), LKV_ERR_CORRUPT_STREAM);
            assert_sentinel_untouched(mout, M);

            /* 4) Tamper secondary stream to inject extra raw escape (sec_esc != raw_hi_count) */
            memcpy(tamper, mwire, mwlen);
            orig_sec = LKV_HEADER_BYTES + 40u + 16u;
            tamper[orig_sec + 0u] = (uint8_t)((tamper[orig_sec + 0u] & ~0x7u) | 0x7u);
            reseal_frame(tamper, mwlen);
            fill_sentinel(mout, M);
            CHECK_EQ_I(lkv_ts_decode(tamper, mwlen, NULL, mout, M, NULL), LKV_ERR_CORRUPT_STREAM);
            assert_sentinel_untouched(mout, M);

            /* Confirm untampered still passes 0-ULP */
            fill_sentinel(mout, M);
            CHECK_EQ_I(lkv_ts_decode(mwire, mwlen, NULL, mout, M, NULL), LKV_OK);
            CHECK(memcmp(msrc, mout, M * sizeof(uint16_t)) == 0);
        }
    }

    (void)sent_check;
    if (g_failures == before) g_suites_ok += 1u;
    printf("[Suite 4] fail-closed & atomic rollback: %s\n",
           (g_failures == before) ? "PASS" : "FAIL");
}

/* =========================================================================
 * Suite 5: Deferred Batched Store Length Table
 * ========================================================================= */
static void suite5_deferred_store_table(void) {
    lkv_store_len_table_t tbl;
    lkv_len_entry_t entry;
    uint32_t i, slot = 0u, flushed = 0u;
    uint64_t before = g_failures;

    g_suites_run += 1u;
    lkv_store_table_init(&tbl);

    /* Record 32 pending entries -> zero readback fences issued! */
    for (i = 0u; i < 32u; ++i) {
        CHECK_EQ_I(lkv_store_table_record_pending(&tbl, 1000u + i, 10ULL + i,
                                                  32768u, 23200u + i, 600u, 80u, 0u,
                                                  &slot),
                   LKV_OK);
    }
    CHECK(tbl.pending_count == 32u);
    CHECK(tbl.readback_fences == 0u);

    /* Duplicate live tile_id rejected */
    CHECK_EQ_I(lkv_store_table_record_pending(&tbl, 1000u, 99ULL,
                                              32768u, 23000u, 10u, 1u, 0u, NULL),
               LKV_ERR_INVALID_ARG);

    /* Querying PENDING entry MUST block Store->Load stall */
    CHECK_EQ_I(lkv_store_table_query_committed(&tbl, 1005u, 15ULL, &entry),
               LKV_ERR_STALL_HAZARD);
    CHECK(tbl.stall_hazards_blocked == 1u);

    /* Single batched flush commits all 32 with exactly 1 readback fence */
    CHECK_EQ_I(lkv_store_table_flush_batch(&tbl, &flushed), LKV_OK);
    CHECK(flushed == 32u);
    CHECK(tbl.pending_count == 0u);
    CHECK(tbl.committed_count == 32u);
    CHECK(tbl.readback_fences == 1u);

    /* Stale ABA generation rejected */
    CHECK_EQ_I(lkv_store_table_query_committed(&tbl, 1005u, 14ULL, &entry),
               LKV_ERR_ABA_MISMATCH);

    /* Valid query succeeds */
    CHECK_EQ_I(lkv_store_table_query_committed(&tbl, 1005u, 15ULL, &entry), LKV_OK);
    CHECK(entry.packed_bytes == 23205u);
    CHECK(entry.store_batch_id == 1ULL);

    /* Fill remaining 32 slots -> cap 64 -> 65th rejects TABLE_FULL */
    for (i = 32u; i < 64u; ++i) {
        CHECK_EQ_I(lkv_store_table_record_pending(&tbl, 1000u + i, 10ULL + i,
                                                  32768u, 23200u, 600u, 80u, 0u, NULL),
                   LKV_OK);
    }
    CHECK_EQ_I(lkv_store_table_record_pending(&tbl, 2000u, 1ULL,
                                              32768u, 23200u, 600u, 80u, 0u, NULL),
               LKV_ERR_TABLE_FULL);
    CHECK_EQ_I(lkv_store_table_flush_batch(&tbl, &flushed), LKV_OK);
    CHECK(flushed == 32u && tbl.readback_fences == 2u);

    /* Consume & reclaim all 64 */
    for (i = 0u; i < 64u; ++i) {
        CHECK_EQ_I(lkv_store_table_mark_consumed(&tbl, 1000u + i, 10ULL + i), LKV_OK);
    }
    CHECK(lkv_store_table_reclaim_consumed(&tbl) == 64u);
    CHECK(tbl.count == 0u && tbl.committed_count == 0u && tbl.pending_count == 0u);

    if (g_failures == before) g_suites_ok += 1u;
    printf("[Suite 5] deferred store length table: %s\n",
           (g_failures == before) ? "PASS" : "FAIL");
}

/* =========================================================================
 * Suite 6: 4-Buffer Load-Ring State Machine Stress (ord=1 COPY / ord=0 CCS)
 * ========================================================================= */
static void suite6_load_ring_stress(void) {
    lkv_store_len_table_t tbl;
    lkv_load_ring_t       ring;
    uint32_t slot = 0u, flushed = 0u, retired_id = 0u;
    uint64_t cf = 0u, sf = 0u, retired_gen = 0u;
    uint64_t total_tiles = 10000u;
    uint64_t issued = 0u;
    uint64_t next_retire = 0u;
    uint64_t before = g_failures;

    g_suites_run += 1u;
    lkv_store_table_init(&tbl);
    lkv_load_ring_init(&ring);
    CHECK_EQ_I(lkv_load_ring_audit(&ring), LKV_OK);
    CHECK(lkv_load_ring_is_drained(&ring) == 1);

    /* Illegal transitions fail closed */
    CHECK_EQ_I(lkv_load_ring_enqueue_ccs(&ring, &slot, &sf), LKV_ERR_RING_STATE);
    CHECK_EQ_I(lkv_load_ring_complete_copy(&ring, 1u), LKV_ERR_RING_STATE);
    CHECK_EQ_I(lkv_load_ring_complete_ccs(&ring, 1u), LKV_ERR_RING_STATE);
    CHECK_EQ_I(lkv_load_ring_retire(&ring, &retired_id, &retired_gen), LKV_ERR_RING_EMPTY);

    /* Unflushed PENDING entry blocked at enqueue_copy (no Store->Load stall) */
    CHECK_EQ_I(lkv_store_table_record_pending(&tbl, 77u, 555ULL,
                                              32768u, 23000u, 100u, 10u, 0u, NULL),
               LKV_OK);
    CHECK_EQ_I(lkv_load_ring_enqueue_copy(&ring, &tbl, 77u, 555ULL, &slot, &cf),
               LKV_ERR_STALL_HAZARD);
    CHECK(ring.active_count == 0u && ring.stall_hazards_blocked == 1u);
    CHECK_EQ_I(lkv_store_table_flush_batch(&tbl, &flushed), LKV_OK);

    /* Fill all 4 ring slots & test out-of-order fence + RING_FULL */
    CHECK_EQ_I(lkv_load_ring_enqueue_copy(&ring, &tbl, 77u, 555ULL, &slot, &cf), LKV_OK);
    CHECK(slot == 0u && cf == 1ULL);
    CHECK_EQ_I(lkv_load_ring_enqueue_ccs(&ring, &slot, &sf), LKV_ERR_RING_STATE); /* still COPY_IN_FLIGHT */
    CHECK_EQ_I(lkv_load_ring_complete_copy(&ring, 2ULL), LKV_ERR_FENCE_ORDER);    /* wrong fence */
    {
        uint32_t k;
        for (k = 0u; k < 3u; ++k) {
            CHECK_EQ_I(lkv_store_table_record_pending(&tbl, 80u + k, 600ULL + k,
                                                      32768u, 23000u, 100u, 10u, 0u, NULL), LKV_OK);
        }
        CHECK_EQ_I(lkv_store_table_flush_batch(&tbl, &flushed), LKV_OK);
        for (k = 0u; k < 3u; ++k) {
            CHECK_EQ_I(lkv_load_ring_enqueue_copy(&ring, &tbl, 80u + k, 600ULL + k, &slot, &cf), LKV_OK);
        }
        CHECK_EQ_I(lkv_store_table_record_pending(&tbl, 99u, 900ULL,
                                                  32768u, 23000u, 100u, 10u, 0u, NULL), LKV_OK);
        CHECK_EQ_I(lkv_store_table_flush_batch(&tbl, &flushed), LKV_OK);
        CHECK_EQ_I(lkv_load_ring_enqueue_copy(&ring, &tbl, 99u, 900ULL, &slot, &cf),
                   LKV_ERR_RING_FULL);
        CHECK_EQ_I(lkv_load_ring_audit(&ring), LKV_OK);
    }

    /* Drain probe ring cleanly */
    {
        uint32_t k;
        for (k = 0u; k < 4u; ++k) {
            uint64_t expected_cf = (uint64_t)(k + 1u);
            uint64_t expected_sf = (uint64_t)(k + 1u);
            CHECK_EQ_I(lkv_load_ring_complete_copy(&ring, expected_cf), LKV_OK);
            CHECK_EQ_I(lkv_load_ring_enqueue_ccs(&ring, &slot, &sf), LKV_OK);
            CHECK(sf == expected_sf);
            CHECK_EQ_I(lkv_load_ring_complete_ccs(&ring, expected_sf), LKV_OK);
            CHECK_EQ_I(lkv_load_ring_retire(&ring, &retired_id, &retired_gen), LKV_OK);
        }
        CHECK(lkv_load_ring_is_drained(&ring) == 1);
    }

    /* Fresh 10,000-tile pipelined wraparound stress test (2,500 wraps of 4-slot ring) */
    lkv_store_table_init(&tbl);
    lkv_load_ring_init(&ring);

    while (issued < total_tiles) {
        uint64_t batch_n = total_tiles - issued;
        uint64_t b;
        uint64_t copy_done = ring.done_copy_fence;
        uint64_t ccs_done  = ring.done_ccs_fence;

        if (batch_n > 32u) batch_n = 32u;

        /* 1. Issue entire batch stores without stalling on per-tile readback */
        for (b = 0u; b < batch_n; ++b) {
            uint32_t tid = (uint32_t)(issued + b);
            uint64_t gen = 10000ULL + (uint64_t)tid;
            CHECK_EQ_I(lkv_store_table_record_pending(&tbl, tid, gen,
                                                      32768u, 23100u, 400u, 40u, 0u, NULL),
                       LKV_OK);
        }
        /* 2. Single deferred batched length readback */
        CHECK_EQ_I(lkv_store_table_flush_batch(&tbl, &flushed), LKV_OK);
        CHECK(flushed == (uint32_t)batch_n);

        /* 3. Overlap ord=1 COPY (slot i+1) with ord=0 CCS (slot i) */
        b = 0u;
        while (b < batch_n || ring.active_count > 0u) {
            /* Advance retired slots */
            if (ring.slots[ring.tail_retire].state == (uint8_t)LKV_SLOT_CCS_READY) {
                CHECK_EQ_I(lkv_load_ring_retire(&ring, &retired_id, &retired_gen), LKV_OK);
                CHECK(retired_id == (uint32_t)next_retire);
                CHECK(retired_gen == 10000ULL + next_retire);
                next_retire += 1u;
            }
            /* Enqueue COPY if room & tiles remain */
            if (b < batch_n && ring.active_count < LKV_RING_SLOTS) {
                uint32_t tid = (uint32_t)(issued + b);
                uint64_t gen = 10000ULL + (uint64_t)tid;
                CHECK_EQ_I(lkv_load_ring_enqueue_copy(&ring, &tbl, tid, gen, &slot, &cf),
                           LKV_OK);
                b += 1u;
            }
            /* Enqueue CCS if a COPY_READY slot exists */
            if (ring.slots[ring.head_ccs].state == (uint8_t)LKV_SLOT_COPY_READY) {
                CHECK_EQ_I(lkv_load_ring_enqueue_ccs(&ring, &slot, &sf), LKV_OK);
            }
            /* Sample overlap while both COPY and CCS are concurrently active! */
            lkv_load_ring_sample_overlap(&ring);
            CHECK_EQ_I(lkv_load_ring_audit(&ring), LKV_OK);

            /* Complete oldest CCS if in flight */
            if (ring.slots[ring.tail_ccs_fin].state == (uint8_t)LKV_SLOT_CCS_IN_FLIGHT) {
                ccs_done += 1u;
                CHECK_EQ_I(lkv_load_ring_complete_ccs(&ring, ccs_done), LKV_OK);
            }
            /* Complete oldest COPY if in flight */
            if (ring.slots[ring.tail_copy_fin].state == (uint8_t)LKV_SLOT_COPY_IN_FLIGHT) {
                copy_done += 1u;
                CHECK_EQ_I(lkv_load_ring_complete_copy(&ring, copy_done), LKV_OK);
            }
        }
        CHECK(lkv_store_table_reclaim_consumed(&tbl) == (uint32_t)batch_n);
        issued += batch_n;
    }

    CHECK(ring.tiles_retired == total_tiles);
    CHECK(ring.copy_enqueues == total_tiles);
    CHECK(ring.ccs_enqueues == total_tiles);
    CHECK(ring.blocking_stalls == 0u);
    CHECK(ring.overlap_ticks > 0u);
    CHECK(tbl.readback_fences == 313u); /* ceil(10000 / 32) = 313 fences vs 10000! */
    CHECK(lkv_load_ring_is_drained(&ring) == 1);
    CHECK_EQ_I(lkv_load_ring_audit(&ring), LKV_OK);

    {
        uint64_t stress_overlap = ring.overlap_ticks;
        uint64_t stress_fences  = tbl.readback_fences;
        /* End-to-end 16-tile encode -> table -> ring -> decode bit-exact verification */
        uint16_t *tiles[16];
        uint8_t  *wires[16];
        size_t    wlens[16];
        uint16_t  dec[16384];
        size_t    max_w = lkv_ts_max_encoded_bytes(128u, 128u);
        uint32_t  t;

        lkv_store_table_init(&tbl);
        lkv_load_ring_init(&ring);

        for (t = 0u; t < 16u; ++t) {
            lkv_ts_tile_desc_t d = { 128u, 128u, 500u + t, 8000ULL + t };
            lkv_ts_encode_stats_t st;
            tiles[t] = (uint16_t *)malloc(16384u * sizeof(uint16_t));
            wires[t] = (uint8_t *)malloc(max_w);
            CHECK(tiles[t] && wires[t]);
            gen_llm_kv_skewed_exp(tiles[t], 16384u, 0xCAFE0000ULL + t);
            CHECK_EQ_I(lkv_ts_encode(tiles[t], &d, NULL, 0, wires[t], max_w, &wlens[t], &st), LKV_OK);
            CHECK_EQ_I(lkv_store_table_record_pending(&tbl, d.tile_id, d.generation,
                                                      st.raw_bytes, st.packed_bytes,
                                                      st.sec_hits + st.raw_hi_escapes,
                                                      st.raw_hi_escapes,
                                                      st.used_raw_fallback, NULL),
                       LKV_OK);
        }
        CHECK_EQ_I(lkv_store_table_flush_batch(&tbl, &flushed), LKV_OK);
        CHECK(flushed == 16u && tbl.readback_fences == 1u);

        for (t = 0u; t < 16u; ++t) {
            lkv_ts_expected_t exp;
            CHECK_EQ_I(lkv_load_ring_enqueue_copy(&ring, &tbl, 500u + t, 8000ULL + t, &slot, &cf), LKV_OK);
            CHECK_EQ_I(lkv_load_ring_complete_copy(&ring, cf), LKV_OK);
            CHECK_EQ_I(lkv_load_ring_enqueue_ccs(&ring, &slot, &sf), LKV_OK);
            memset(&exp, 0, sizeof(exp));
            exp.check_shape      = 1u;
            exp.check_tile_id    = 1u;
            exp.check_generation = 1u;
            exp.rows             = 128u;
            exp.cols             = 128u;
            exp.tile_id          = 500u + t;
            exp.generation       = 8000ULL + t;
            fill_sentinel(dec, 16384u);
            CHECK_EQ_I(lkv_ts_decode(wires[t], wlens[t], &exp, dec, 16384u, NULL), LKV_OK);
            CHECK(memcmp(tiles[t], dec, 16384u * sizeof(uint16_t)) == 0);
            CHECK_EQ_I(lkv_load_ring_complete_ccs(&ring, sf), LKV_OK);
            CHECK_EQ_I(lkv_load_ring_retire(&ring, &retired_id, &retired_gen), LKV_OK);
            CHECK(retired_id == 500u + t && retired_gen == 8000ULL + t);
            free(tiles[t]);
            free(wires[t]);
        }
        CHECK(lkv_load_ring_is_drained(&ring) == 1);

        if (g_failures == before) g_suites_ok += 1u;
        printf("[Suite 6] 4-buf COPY/CCS ring (10k wraps, overlap=%llu, fences=%llu): %s\n",
               (unsigned long long)stress_overlap,
               (unsigned long long)stress_fences,
               (g_failures == before) ? "PASS" : "FAIL");
    }
}

/* =========================================================================
 * Suite 7: FragPack 128x128 dpas.8x8 Bijection & LoomKV Interplay
 * ========================================================================= */
static void suite7_fragpack(void) {
    static const lkv_fragpack_mode_t modes[3] = {
        LKV_FRAGPACK_ROW_8X8,
        LKV_FRAGPACK_VNNI_8X8,
        LKV_FRAGPACK_ROW_8X8_SWZ
    };
    uint8_t  seen[LKV_FRAGPACK_ELEMS];
    uint16_t src[LKV_FRAGPACK_ELEMS];
    uint16_t packed[LKV_FRAGPACK_ELEMS];
    uint16_t unpacked[LKV_FRAGPACK_ELEMS];
    uint8_t  wire_rm[LKV_HEADER_BYTES + LKV_FRAGPACK_RAW_BYTES];
    uint8_t  wire_fp[LKV_HEADER_BYTES + LKV_FRAGPACK_RAW_BYTES];
    size_t   len_rm = 0u, len_fp = 0u;
    uint32_t m, r, c, idx;
    uint64_t before = g_failures;

    g_suites_run += 1u;
    gen_llm_kv_skewed_exp(src, LKV_FRAGPACK_ELEMS, 0xF00DCAFE12345678ULL);

    {
        lkv_ts_tile_desc_t d = { 128u, 128u, 300u, 9001ULL };
        CHECK_EQ_I(lkv_ts_encode(src, &d, NULL, 0, wire_rm, sizeof(wire_rm), &len_rm, NULL), LKV_OK);
    }

    for (m = 0u; m < 3u; ++m) {
        lkv_fragpack_meta_t meta;
        lkv_fragpack_coord_t coord;
        lkv_ts_tile_desc_t d = { 128u, 128u, 300u, 9001ULL };

        CHECK_EQ_I(lkv_fragpack_init_meta(modes[m], &meta), LKV_OK);
        CHECK(meta.rows == 128u && meta.cols == 128u);
        CHECK(meta.block_rows == 8u && meta.block_cols == 8u);
        CHECK(meta.total_elems == 16384u && meta.tile_bytes == 32768u);
        CHECK(meta.row_blk_stride_elems == 1024u && meta.block_stride_elems == 64u);

        memset(seen, 0, sizeof(seen));
        for (r = 0u; r < 128u; ++r) {
            for (c = 0u; c < 128u; ++c) {
                uint32_t ir = 999u, ic = 999u;
                CHECK_EQ_I(lkv_fragpack_map_fwd(modes[m], r, c, &coord), LKV_OK);
                CHECK(coord.linear_idx < LKV_FRAGPACK_ELEMS);
                CHECK(coord.byte_offset == coord.linear_idx * 2u);
                CHECK(seen[coord.linear_idx] == 0u);
                seen[coord.linear_idx] = 1u;
                CHECK_EQ_I(lkv_fragpack_map_inv(modes[m], coord.linear_idx, &ir, &ic), LKV_OK);
                CHECK(ir == r && ic == c);
            }
        }
        for (idx = 0u; idx < LKV_FRAGPACK_ELEMS; ++idx) {
            uint32_t ir = 0u, ic = 0u;
            CHECK(seen[idx] == 1u);
            CHECK_EQ_I(lkv_fragpack_map_inv(modes[m], idx, &ir, &ic), LKV_OK);
            CHECK_EQ_I(lkv_fragpack_map_fwd(modes[m], ir, ic, &coord), LKV_OK);
            CHECK(coord.linear_idx == idx);
        }

        /* VNNI pair adjacency check: even/odd rows share contiguous 32-bit dword */
        if (modes[m] == LKV_FRAGPACK_VNNI_8X8) {
            for (r = 0u; r < 128u; r += 2u) {
                for (c = 0u; c < 128u; ++c) {
                    lkv_fragpack_coord_t c0, c1;
                    CHECK_EQ_I(lkv_fragpack_map_fwd(modes[m], r, c, &c0), LKV_OK);
                    CHECK_EQ_I(lkv_fragpack_map_fwd(modes[m], r + 1u, c, &c1), LKV_OK);
                    CHECK((c0.linear_idx & 1u) == 0u);
                    CHECK(c1.linear_idx == c0.linear_idx + 1u);
                }
            }
        }
        /* SWZ diagonal check: bc=0 maps to phys_block_col == block_row */
        if (modes[m] == LKV_FRAGPACK_ROW_8X8_SWZ) {
            for (r = 0u; r < 128u; r += 8u) {
                CHECK_EQ_I(lkv_fragpack_map_fwd(modes[m], r, 0u, &coord), LKV_OK);
                CHECK(coord.phys_block_col == coord.block_row);
            }
        }

        /* Pack -> LoomKV encode -> decode -> unpack == 0-ULP + identical compressed size! */
        CHECK_EQ_I(lkv_fragpack_pack_tile(modes[m], src, LKV_FRAGPACK_ELEMS,
                                          packed, LKV_FRAGPACK_ELEMS), LKV_OK);
        CHECK_EQ_I(lkv_ts_encode(packed, &d, NULL, 0, wire_fp, sizeof(wire_fp), &len_fp, NULL), LKV_OK);
        CHECK(len_fp == len_rm); /* permutation preserves exact byte-split histogram & size */

        fill_sentinel(packed, LKV_FRAGPACK_ELEMS);
        CHECK_EQ_I(lkv_ts_decode(wire_fp, len_fp, NULL, packed, LKV_FRAGPACK_ELEMS, NULL), LKV_OK);
        fill_sentinel(unpacked, LKV_FRAGPACK_ELEMS);
        CHECK_EQ_I(lkv_fragpack_unpack_tile(modes[m], packed, LKV_FRAGPACK_ELEMS,
                                            unpacked, LKV_FRAGPACK_ELEMS), LKV_OK);
        CHECK(memcmp(src, unpacked, sizeof(src)) == 0);
    }

    /* Bounds & invalid argument checks */
    {
        lkv_fragpack_coord_t coord;
        lkv_fragpack_meta_t  meta;
        uint32_t r_o = 0u, c_o = 0u;
        CHECK_EQ_I(lkv_fragpack_map_fwd(LKV_FRAGPACK_ROW_8X8, 128u, 0u, &coord), LKV_ERR_BOUNDS);
        CHECK_EQ_I(lkv_fragpack_map_fwd(LKV_FRAGPACK_ROW_8X8, 0u, 128u, &coord), LKV_ERR_BOUNDS);
        CHECK_EQ_I(lkv_fragpack_map_fwd(LKV_FRAGPACK_ROW_8X8, UINT32_MAX, 0u, &coord), LKV_ERR_BOUNDS);
        CHECK_EQ_I(lkv_fragpack_map_inv(LKV_FRAGPACK_ROW_8X8, LKV_FRAGPACK_ELEMS, &r_o, &c_o), LKV_ERR_BOUNDS);
        CHECK_EQ_I(lkv_fragpack_init_meta((lkv_fragpack_mode_t)99, &meta), LKV_ERR_INVALID_ARG);
        CHECK_EQ_I(lkv_fragpack_pack_tile(LKV_FRAGPACK_ROW_8X8, src, 16383u, packed, 16384u),
                   LKV_ERR_BUF_TOO_SMALL);
    }

    if (g_failures == before) g_suites_ok += 1u;
    printf("[Suite 7] FragPack 128x128 dpas.8x8 mapper: %s\n",
           (g_failures == before) ? "PASS" : "FAIL");
}

int main(void) {
    printf("=== LoomKV TileStream Reference Test Suite (K11) ===\n");
    suite1_primitives();
    suite2_3_roundtrip_and_ratios();
    suite4_fail_closed_rollback();
    suite5_deferred_store_table();
    suite6_load_ring_stress();
    suite7_fragpack();

    printf("=== SUMMARY: %llu/%llu suites | %llu assertions | %llu failures ===\n",
           (unsigned long long)g_suites_ok,
           (unsigned long long)g_suites_run,
           (unsigned long long)g_assertions,
           (unsigned long long)g_failures);
    return (g_failures == 0u) ? 0 : 1;
}
