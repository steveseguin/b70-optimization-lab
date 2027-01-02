/*
 * SPDX-License-Identifier: MIT-0
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is furnished to do
 * so.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * -----------------------------------------------------------------------------
 * test_ikc_flagship_ops.c — Conformance & Negative-Control Suite (BACKLOG I6)
 * -----------------------------------------------------------------------------
 * Links against pure freestanding ikc_flagship_ops.c plus libc/libm ONLY inside
 * this test harness to cross-check freestanding math, load .ikcvec v2 packs,
 * verify guard poisoning (0x7FC01234), dirty-scratch determinism (0xA5A55A5A),
 * and run all fail-closed negative controls.
 */

#include "ikc_flagship_ops.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_checks = 0u;
static uint32_t g_fails = 0u;

#define CHECK(cond, msg) do {                                            \
    g_checks += 1u;                                                      \
    if (!(cond)) {                                                       \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
        g_fails += 1u;                                                   \
    }                                                                    \
} while (0)

#define CHECK_ST(got, exp, msg) do {                                     \
    ikc_fop_status_t _g = (got);                                         \
    ikc_fop_status_t _e = (exp);                                         \
    g_checks += 1u;                                                      \
    if (_g != _e) {                                                      \
        fprintf(stderr, "FAIL [%s:%d]: %s (got=%s [%d], exp=%s [%d])\n", \
                __FILE__, __LINE__, msg,                                 \
                ikc_fop_status_str(_g), (int)_g,                         \
                ikc_fop_status_str(_e), (int)_e);                        \
        g_fails += 1u;                                                   \
    }                                                                    \
} while (0)

static uint64_t t_rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static double t_rng_u(uint64_t *s, double lo, double hi) {
    uint64_t r = t_rng_next(s) >> 11;
    double u = (double)r / 9007199254740992.0;
    return lo + (hi - lo) * u;
}

static uint8_t *load_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (!fp) {
        fprintf(stderr, "FAIL: cannot open %s\n", path);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    sz = ftell(fp);
    if (sz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static void rd_f64_arr(const uint8_t *p, double *dst, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) dst[i] = ikc_fop_rd_f64_le(p + i * 8u);
}

static void rd_f32_arr(const uint8_t *p, float *dst, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) dst[i] = ikc_fop_rd_f32_le(p + i * 4u);
}

static void rd_u32_arr(const uint8_t *p, uint32_t *dst, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) dst[i] = ikc_fop_rd_u32_le(p + i * 4u);
}

static void rd_i32_arr(const uint8_t *p, int32_t *dst, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) dst[i] = ikc_fop_rd_i32_le(p + i * 4u);
}

/* =========================================================================
 * 1. Freestanding Math Cross-Check vs libm + Poison/Container Tests
 * ========================================================================= */

static void test_freestanding_math_and_utils(void) {
    uint64_t rng = 0xABCDEF0123456789ULL;
    uint32_t i;
    /* sqrt exact 0-ULP checks */
    static const double sqrt_edges[] = {
        0.0, 1.0, 2.0, 3.0, 4.0, 0.25, 0.5, 9.0, 16.0, 256.0, 512.0,
        1.0e-6, 1.0e-12, 1.0e-300, 1.0e-308, 4.9406564584124654e-324, /* subnormal min */
        1.7976931348623157e+308, 123456.78901234567, 1.0 - 1.1102230246251565e-16,
        4.0 - 8.881784197001252e-16
    };
    for (i = 0u; i < (uint32_t)(sizeof(sqrt_edges) / sizeof(sqrt_edges[0])); ++i) {
        double x = sqrt_edges[i];
        double got = ikc_fop_sqrt_f64(x);
        double ref = sqrt(x);
        CHECK(ikc_fop_f64_to_u64(got) == ikc_fop_f64_to_u64(ref), "sqrt edge 0-ULP match");
    }
    CHECK(ikc_fop_f64_to_u64(ikc_fop_sqrt_f64(-0.0)) == ikc_fop_f64_to_u64(-0.0), "sqrt(-0.0)==-0.0");
    CHECK(!ikc_fop_is_finite_f64(ikc_fop_sqrt_f64(-1.0)), "sqrt(-1.0) is NaN");
    CHECK(ikc_fop_sqrt_f64(ikc_fop_u64_to_f64(0x7FF0000000000000ULL)) > 1.0e308, "sqrt(+Inf)==+Inf");
    for (i = 0u; i < 4096u; ++i) {
        double e = t_rng_u(&rng, -300.0, 300.0);
        double x = pow(10.0, e) * t_rng_u(&rng, 0.5, 2.0);
        if (x > 0.0 && isfinite(x)) {
            double got = ikc_fop_sqrt_f64(x);
            double ref = sqrt(x);
            CHECK(ikc_fop_f64_to_u64(got) == ikc_fop_f64_to_u64(ref), "sqrt random 0-ULP match");
        }
    }

    /* exp, ln, sin, cos checks */
    for (i = 0u; i < 2048u; ++i) {
        double x = t_rng_u(&rng, -700.0, 700.0);
        double ge = ikc_fop_exp_f64(x);
        double re = exp(x);
        double rel = (re > 0.0) ? fabs(ge - re) / re : fabs(ge - re);
        CHECK(rel < 1.0e-13, "exp relative error < 1e-13");
    }
    CHECK(ikc_fop_exp_f64(-800.0) == 0.0, "exp(-800)==0");
    CHECK(!ikc_fop_is_finite_f64(ikc_fop_exp_f64(800.0)), "exp(800)==+Inf");

    for (i = 0u; i < 2048u; ++i) {
        double e = t_rng_u(&rng, -300.0, 300.0);
        double x = pow(10.0, e);
        if (x > 0.0 && isfinite(x)) {
            double gl = ikc_fop_ln_f64(x);
            double rl = log(x);
            double err = fabs(gl - rl) / (fabs(rl) > 1.0 ? fabs(rl) : 1.0);
            CHECK(err < 1.0e-13, "ln relative error < 1e-13");
        }
    }
    CHECK(!ikc_fop_is_finite_f64(ikc_fop_ln_f64(0.0)), "ln(0)==-Inf");
    CHECK(!ikc_fop_is_finite_f64(ikc_fop_ln_f64(-2.0)), "ln(-2)==NaN");

    for (i = 0u; i < 2048u; ++i) {
        double x = t_rng_u(&rng, -1000.0, 1000.0);
        CHECK(fabs(ikc_fop_sin_f64(x) - sin(x)) < 1.0e-13, "sin abs err < 1e-13");
        CHECK(fabs(ikc_fop_cos_f64(x) - cos(x)) < 1.0e-13, "cos abs err < 1e-13");
    }

    CHECK(ikc_fop_silu_f64(100.0) == 100.0, "silu(100)==100");
    CHECK(ikc_fop_silu_f64(-900.0) == 0.0, "silu(-900)==0");
    CHECK(ikc_fop_sigmoid_f64(100.0) == 1.0, "sigmoid(100)==1");
    CHECK(ikc_fop_sigmoid_f64(-900.0) == 0.0, "sigmoid(-900)==0");
    CHECK(!ikc_fop_is_finite_f64(ikc_fop_silu_f64(ikc_fop_u64_to_f64(0x7FF8000000000000ULL))), "silu(NaN)==NaN");

    /* FP32 verification helper + poison fill/check */
    {
        double ref[4] = { 1.0, -2.5, 0.125, 3.0 };
        float ok[4]   = { 1.0f, -2.5f, 0.125f, 3.0f };
        float bad[4]  = { 1.0f, -2.5f, 0.125f, 3.001f };
        ikc_fop_cmp_metrics_t cm;
        uint32_t guard[8];
        size_t bad_idx = 99u;
        CHECK_ST(ikc_fop_compare_f32_vs_f64(ref, ok, 4u, 0u, 1.0e-6, 1.0e-6, 80.0, &cm),
                 IKC_FOP_OK, "compare_f32_vs_f64 exact pass");
        CHECK(cm.bit_exact == 1u, "compare_f32_vs_f64 bit_exact");
        CHECK_ST(ikc_fop_compare_f32_vs_f64(ref, bad, 4u, 0u, 1.0e-6, 1.0e-6, 80.0, &cm),
                 IKC_FOP_ERR_TOLERANCE, "compare_f32_vs_f64 catches error");
        CHECK(cm.first_bad_idx == 3u, "compare_f32_vs_f64 first_bad_idx==3");

        ikc_fop_poison_fill_u32(guard, sizeof(guard), IKC_FOP_POISON_U32);
        CHECK_ST(ikc_fop_poison_check_words(guard, 8u, IKC_FOP_POISON_U32, &bad_idx),
                 IKC_FOP_OK, "poison intact");
        guard[5] = 0x3F800000u;
        CHECK_ST(ikc_fop_poison_check_words(guard, 8u, IKC_FOP_POISON_U32, &bad_idx),
                 IKC_FOP_ERR_POISON_LEAK, "poison leak detected");
        CHECK(bad_idx == 5u, "poison leak idx==5");
    }

    /* Container tamper negative controls */
    {
        ikc_fop_vec_hdr_t hdr;
        uint8_t blob[128];
        ikc_fop_vec_hdr_t out_h;
        memset(&hdr, 0, sizeof(hdr));
        memset(blob, 0, sizeof(blob));
        hdr.pack_id = IKC_FOP_PACK_GDN;
        hdr.num_cases = 0u;
        hdr.payload_bytes = 64u;
        hdr.toc_offset = 64u;
        CHECK_ST(ikc_fop_vec_encode_hdr(&hdr, blob), IKC_FOP_OK, "encode vec hdr");
        CHECK_ST(ikc_fop_vec_parse_hdr(blob, sizeof(blob), IKC_FOP_PACK_GDN, &out_h), IKC_FOP_OK, "parse vec hdr");
        CHECK_ST(ikc_fop_vec_parse_hdr(blob, sizeof(blob), IKC_FOP_PACK_MLA, &out_h), IKC_FOP_ERR_BAD_DTYPE, "wrong pack_id rejected");
        blob[0] = 'X';
        CHECK_ST(ikc_fop_vec_parse_hdr(blob, sizeof(blob), IKC_FOP_PACK_GDN, &out_h), IKC_FOP_ERR_BAD_MAGIC, "bad magic rejected");
        blob[0] = 'I'; blob[8] = 99u;
        CHECK_ST(ikc_fop_vec_parse_hdr(blob, sizeof(blob), IKC_FOP_PACK_GDN, &out_h), IKC_FOP_ERR_BAD_VERSION, "bad version rejected");
        blob[8] = 2u; blob[60] = 1u;
        CHECK_ST(ikc_fop_vec_parse_hdr(blob, sizeof(blob), IKC_FOP_PACK_GDN, &out_h), IKC_FOP_ERR_INVALID_ARG, "nonzero reserved rejected");
        blob[60] = 0u; blob[24] ^= 1u;
        CHECK_ST(ikc_fop_vec_parse_hdr(blob, sizeof(blob), IKC_FOP_PACK_GDN, &out_h), IKC_FOP_ERR_CRC_MISMATCH, "hdr CRC tamper rejected");
    }

    /* Fail-closed alignment/FP16 helper check */
    CHECK(ikc_fop_fp16_is_finite(ikc_fop_f32_to_fp16_rne(1.5f)) == 1, "fp16 finite");
    CHECK(ikc_fop_fp16_is_finite(0x7E00u) == 0, "fp16 NaN non-finite");
    CHECK(ikc_fop_fp16_to_f64(ikc_fop_f32_to_fp16_rne(-2.25f)) == -2.25, "fp16 roundtrip exact");
}

/* =========================================================================
 * 2. Pack 4: IKC-GDN Tests (incl. negative control for wrong V-head permute)
 * ========================================================================= */

static void test_gdn_pack(const char *vec_dir) {
    char path[1024];
    size_t len = 0u;
    uint8_t *blob;
    ikc_fop_vec_hdr_t hdr;
    ikc_fop_vec_case_t c;
    size_t scratch_sz = 512u * 1024u;
    uint8_t *scratch = (uint8_t *)malloc(scratch_sz);

    snprintf(path, sizeof(path), "%s/gdn_v2.ikcvec", vec_dir);
    blob = load_file(path, &len);
    CHECK(blob != NULL, "load gdn_v2.ikcvec");
    if (!blob) { free(scratch); return; }
    CHECK_ST(ikc_fop_vec_parse_hdr(blob, len, IKC_FOP_PACK_GDN, &hdr), IKC_FOP_OK, "gdn hdr parse");
    CHECK(hdr.num_cases == 5u, "gdn num_cases==5");

    /* Case 0: WY == sequential + dirty scratch probe + guard words */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 0u, &c), IKC_FOP_OK, "gdn case 0");
    {
        const uint8_t *d = blob + (size_t)c.desc_offset;
        ikc_fop_gdn_params_t p;
        size_t qn, vn, gn, sn, g_idx = 0u;
        double *q, *k, *v, *g, *b, *s0, *s_seq, *s_wy, *o_seq, *o_wy, *o_gld, *s_gld;
        uint32_t *o_guarded;
        uint32_t crc1, crc2;
        uint32_t chunks[4] = { 1u, 3u, 8u, 19u };
        uint32_t ci;
        ikc_fop_cmp_metrics_t cm;
        memset(&p, 0, sizeof(p));
        p.seq_len = ikc_fop_rd_u32_le(d + 0u);
        p.num_k_heads = ikc_fop_rd_u32_le(d + 4u);
        p.num_v_heads = ikc_fop_rd_u32_le(d + 8u);
        p.head_dim_k = ikc_fop_rd_u32_le(d + 12u);
        p.head_dim_v = ikc_fop_rd_u32_le(d + 16u);
        p.chunk_size = ikc_fop_rd_u32_le(d + 20u);
        p.v_head_tiled = (uint8_t)ikc_fop_rd_u32_le(d + 24u);
        p.use_raw_gates = (uint8_t)ikc_fop_rd_u32_le(d + 28u);
        p.apply_q_scale = (uint8_t)ikc_fop_rd_u32_le(d + 32u);
        p.eps = ikc_fop_rd_f64_le(d + 40u);

        qn = (size_t)p.seq_len * p.num_k_heads * p.head_dim_k;
        vn = (size_t)p.seq_len * p.num_v_heads * p.head_dim_v;
        gn = (size_t)p.seq_len * p.num_v_heads;
        sn = (size_t)p.num_v_heads * p.head_dim_k * p.head_dim_v;
        q = (double *)calloc(qn, 8u); k = (double *)calloc(qn, 8u);
        v = (double *)calloc(vn, 8u); g = (double *)calloc(gn, 8u);
        b = (double *)calloc(gn, 8u); s0 = (double *)calloc(sn, 8u);
        s_seq = (double *)calloc(sn, 8u); s_wy = (double *)calloc(sn, 8u);
        o_guarded = (uint32_t *)malloc((vn + 16u) * 8u);
        ikc_fop_poison_fill_u32(o_guarded, (vn + 16u) * 8u, IKC_FOP_POISON_U32);
        o_seq = (double *)(o_guarded + 16u);
        o_wy = (double *)calloc(vn, 8u);
        o_gld = (double *)calloc(vn, 8u); s_gld = (double *)calloc(sn, 8u);

        {
            const uint8_t *inp = blob + (size_t)c.input_offset;
            const uint8_t *gld = blob + (size_t)c.golden_f64_offset;
            rd_f64_arr(inp, q, qn); inp += qn * 8u;
            rd_f64_arr(inp, k, qn); inp += qn * 8u;
            rd_f64_arr(inp, v, vn); inp += vn * 8u;
            rd_f64_arr(inp, g, gn); inp += gn * 8u;
            rd_f64_arr(inp, b, gn); inp += gn * 8u;
            rd_f64_arr(inp, s0, sn);
            rd_f64_arr(gld, o_gld, vn); rd_f64_arr(gld + vn * 8u, s_gld, sn);
        }

        memcpy(s_seq, s0, sn * 8u);
        CHECK_ST(ikc_fop_gdn_sequential_f64(&p, q, k, v, g, b, s_seq, o_seq), IKC_FOP_OK, "gdn seq ok");
        CHECK_ST(ikc_fop_poison_check_words(o_guarded, 16u, IKC_FOP_POISON_U32, &g_idx), IKC_FOP_OK, "gdn head guard intact");
        CHECK_ST(ikc_fop_poison_check_words(o_guarded + 16u + vn * 2u, 16u, IKC_FOP_POISON_U32, &g_idx), IKC_FOP_OK, "gdn tail guard intact");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(o_gld, o_seq, vn, &cm), IKC_FOP_OK, "gdn seq bit-exact vs golden");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(s_gld, s_seq, sn, &cm), IKC_FOP_OK, "gdn seq state bit-exact vs golden");

        /* Check WY across chunk sizes + dirty scratch (0xA5A55A5A) probe */
        for (ci = 0u; ci < 4u; ++ci) {
            p.chunk_size = chunks[ci];
            ikc_fop_poison_fill_u32(scratch, scratch_sz, IKC_FOP_DIRTY_U32);
            memcpy(s_wy, s0, sn * 8u);
            CHECK_ST(ikc_fop_gdn_chunk_wy_f64(&p, q, k, v, g, b, s_wy, o_wy, scratch, scratch_sz),
                     IKC_FOP_OK, "gdn WY ok");
            CHECK_ST(ikc_fop_compare_f64_vs_f64(o_seq, o_wy, vn, 1.0e-12, 1.0e-12, &cm),
                     IKC_FOP_OK, "gdn WY == seq out");
            CHECK_ST(ikc_fop_compare_f64_vs_f64(s_seq, s_wy, sn, 1.0e-12, 1.0e-12, &cm),
                     IKC_FOP_OK, "gdn WY == seq state");
            crc1 = ikc_fop_crc32c(0u, o_wy, vn * 8u);
            memset(scratch, 0x5A, scratch_sz);
            memcpy(s_wy, s0, sn * 8u);
            CHECK_ST(ikc_fop_gdn_chunk_wy_f64(&p, q, k, v, g, b, s_wy, o_wy, scratch, scratch_sz),
                     IKC_FOP_OK, "gdn WY dirty-rerun ok");
            crc2 = ikc_fop_crc32c(0u, o_wy, vn * 8u);
            CHECK(crc1 == crc2, "gdn WY dirty-scratch determinism CRC equal");
        }

        /* Negative control: positive log_alpha rejected fail-closed */
        {
            double g_bad = g[0];
            g[0] = 0.5;
            memcpy(s_wy, s0, sn * 8u);
            CHECK_ST(ikc_fop_gdn_sequential_f64(&p, q, k, v, g, b, s_wy, o_wy),
                     IKC_FOP_ERR_INVALID_ARG, "gdn g_in>0 rejected");
            CHECK_ST(ikc_fop_compare_exact_bit_f64(s0, s_wy, sn, &cm), IKC_FOP_OK, "gdn state untouched on err");
            g[0] = g_bad;
        }
        CHECK_ST(ikc_fop_gdn_chunk_wy_f64(&p, q, k, v, g, b, s_wy, o_wy, scratch, 16u),
                 IKC_FOP_ERR_BUFFER_TOO_SMALL, "gdn WY tiny scratch rejected");

        free(q); free(k); free(v); free(g); free(b); free(s0);
        free(s_seq); free(s_wy); free(o_guarded); free(o_wy); free(o_gld); free(s_gld);
    }

    /* Case 1 + Case 3 (NEG_CONTROL): tiled Dv=128 sparse + wrong V-head permute mismatch */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 1u, &c), IKC_FOP_OK, "gdn case 1");
    {
        const uint8_t *d = blob + (size_t)c.desc_offset;
        ikc_fop_gdn_params_t p;
        size_t qn, vn, gn, sn;
        double *q, *k, *v, *g, *b, *s0, *s_ok, *s_bad, *o_ok, *o_bad, *o_gld;
        ikc_fop_cmp_metrics_t cm;
        ikc_fop_vec_case_t c3;
        memset(&p, 0, sizeof(p));
        p.seq_len = ikc_fop_rd_u32_le(d + 0u);
        p.num_k_heads = ikc_fop_rd_u32_le(d + 4u);
        p.num_v_heads = ikc_fop_rd_u32_le(d + 8u);
        p.head_dim_k = ikc_fop_rd_u32_le(d + 12u);
        p.head_dim_v = ikc_fop_rd_u32_le(d + 16u);
        p.chunk_size = ikc_fop_rd_u32_le(d + 20u);
        p.v_head_tiled = (uint8_t)ikc_fop_rd_u32_le(d + 24u);
        p.use_raw_gates = (uint8_t)ikc_fop_rd_u32_le(d + 28u);
        p.apply_q_scale = (uint8_t)ikc_fop_rd_u32_le(d + 32u);
        p.eps = ikc_fop_rd_f64_le(d + 40u);
        qn = (size_t)p.seq_len * p.num_k_heads * p.head_dim_k;
        vn = (size_t)p.seq_len * p.num_v_heads * p.head_dim_v;
        gn = (size_t)p.seq_len * p.num_v_heads;
        sn = (size_t)p.num_v_heads * p.head_dim_k * p.head_dim_v;
        q = (double *)calloc(qn, 8u); k = (double *)calloc(qn, 8u);
        v = (double *)calloc(vn, 8u); g = (double *)calloc(gn, 8u);
        b = (double *)calloc(gn, 8u); s0 = (double *)calloc(sn, 8u);
        s_ok = (double *)calloc(sn, 8u); s_bad = (double *)calloc(sn, 8u);
        o_ok = (double *)calloc(vn, 8u); o_bad = (double *)calloc(vn, 8u);
        o_gld = (double *)calloc(vn, 8u);
        {
            const uint8_t *inp = blob + (size_t)c.input_offset;
            rd_f64_arr(inp, q, qn); inp += qn * 8u;
            rd_f64_arr(inp, k, qn); inp += qn * 8u;
            rd_f64_arr(inp, v, vn); inp += vn * 8u;
            rd_f64_arr(inp, g, gn); inp += gn * 8u;
            rd_f64_arr(inp, b, gn); inp += gn * 8u;
            rd_f64_arr(inp, s0, sn);
            rd_f64_arr(blob + (size_t)c.golden_f64_offset, o_gld, vn);
        }
        memcpy(s_ok, s0, sn * 8u);
        CHECK_ST(ikc_fop_gdn_chunk_wy_f64(&p, q, k, v, g, b, s_ok, o_ok, scratch, scratch_sz),
                 IKC_FOP_OK, "gdn tiled Dv=128 WY ok");
        CHECK_ST(ikc_fop_compare_f64_vs_f64(o_gld, o_ok, vn, 1.0e-12, 1.0e-12, &cm),
                 IKC_FOP_OK, "gdn tiled Dv=128 WY matches golden");

        /* NEGATIVE CONTROL (Case 3): wrong v_head_tiled=0 reproduces permute mismatch */
        CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 3u, &c3), IKC_FOP_OK, "gdn case 3");
        p.v_head_tiled = 0u;
        memcpy(s_bad, s0, sn * 8u);
        CHECK_ST(ikc_fop_gdn_sequential_f64(&p, q, k, v, g, b, s_bad, o_bad), IKC_FOP_OK, "gdn wrong perm ran");
        CHECK_ST(ikc_fop_compare_f64_vs_f64(o_gld, o_bad, vn, 1.0e-4, 1.0e-4, &cm),
                 (ikc_fop_status_t)c3.expected_status, "NEG_CONTROL wrong V-head permute caught");
        CHECK(cm.max_abs > 0.1, "NEG_CONTROL wrong V-head permute max_abs > 0.1");

        free(q); free(k); free(v); free(g); free(b); free(s0);
        free(s_ok); free(s_bad); free(o_ok); free(o_bad); free(o_gld);
    }

    /* Case 2: 128-block permute roundtrip + non-128 rejection */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 2u, &c), IKC_FOP_OK, "gdn case 2");
    {
        double in_b[512], tiled[512], back[512], gld[512];
        ikc_fop_cmp_metrics_t cm;
        rd_f64_arr(blob + (size_t)c.input_offset, in_b, 512u);
        rd_f64_arr(blob + (size_t)c.golden_f64_offset, gld, 512u);
        CHECK_ST(ikc_fop_gdn_permute_v_heads_f64(2u, 4u, 128u, 1u, 1u, in_b, tiled), IKC_FOP_OK, "vhead perm fwd");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(gld, tiled, 512u, &cm), IKC_FOP_OK, "vhead perm exact");
        CHECK_ST(ikc_fop_gdn_permute_v_heads_f64(2u, 4u, 128u, 1u, 0u, tiled, back), IKC_FOP_OK, "vhead perm inv");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(in_b, back, 512u, &cm), IKC_FOP_OK, "vhead roundtrip exact");
        CHECK_ST(ikc_fop_gdn_permute_v_heads_f64(2u, 4u, 64u, 1u, 1u, in_b, tiled),
                 IKC_FOP_ERR_BAD_ALIGN, "non-128 vhead block rejected");
        CHECK_ST(ikc_fop_gdn_permute_v_heads_f64(2u, 4u, 128u, 1u, 1u, in_b, in_b),
                 IKC_FOP_ERR_ALIASING, "aliasing vhead perm rejected");
    }

    /* Case 4: 7-node speculative tree verify + conv1d-4 + exact rollback == serial [0,1,2] */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 4u, &c), IKC_FOP_OK, "gdn case 4");
    {
        const uint8_t *d = blob + (size_t)c.desc_offset;
        uint32_t tn = ikc_fop_rd_u32_le(d + 0u), alen = ikc_fop_rd_u32_le(d + 4u);
        ikc_fop_gdn_params_t p;
        int32_t parents[7];
        uint32_t accept[3];
        size_t qn, vn, gn, sn, vch, cw_n, cs_n, j;
        double *q, *k, *v, *g, *b, *cw, *cb, *cs0, *cs_tree, *cs_ser, *cs_gld;
        double *s0, *s_tree, *s_ser, *s_gld, *o_all, *o_gld, *snap, *v_tmp, *o_tmp;
        uint32_t snap_crc = 0u;
        ikc_fop_cmp_metrics_t cm;

        memset(&p, 0, sizeof(p));
        p.seq_len = 1u;
        p.num_k_heads = ikc_fop_rd_u32_le(d + 8u);
        p.num_v_heads = ikc_fop_rd_u32_le(d + 12u);
        p.head_dim_k = ikc_fop_rd_u32_le(d + 16u);
        p.head_dim_v = ikc_fop_rd_u32_le(d + 20u);
        p.conv_kernel = ikc_fop_rd_u32_le(d + 24u);
        p.chunk_size = 1u;
        p.v_head_tiled = (uint8_t)ikc_fop_rd_u32_le(d + 28u);
        p.use_raw_gates = 1u; p.apply_q_scale = 1u;
        p.eps = ikc_fop_rd_f64_le(d + 32u);
        rd_i32_arr(d + 40u, parents, 7u);
        rd_u32_arr(d + 68u, accept, 3u);

        vch = (size_t)p.num_v_heads * p.head_dim_v;
        qn = (size_t)tn * p.num_k_heads * p.head_dim_k;
        vn = (size_t)tn * vch;
        gn = (size_t)tn * p.num_v_heads;
        sn = (size_t)p.num_v_heads * p.head_dim_k * p.head_dim_v;
        cw_n = vch * p.conv_kernel;
        cs_n = vch * (p.conv_kernel - 1u);

        q = (double *)calloc(qn, 8u); k = (double *)calloc(qn, 8u);
        v = (double *)calloc(vn, 8u); g = (double *)calloc(gn, 8u);
        b = (double *)calloc(gn, 8u); cw = (double *)calloc(cw_n, 8u);
        cb = (double *)calloc(vch, 8u); cs0 = (double *)calloc(cs_n, 8u);
        cs_tree = (double *)calloc(cs_n, 8u); cs_ser = (double *)calloc(cs_n, 8u);
        cs_gld = (double *)calloc(cs_n, 8u);
        s0 = (double *)calloc(sn, 8u); s_tree = (double *)calloc(sn, 8u);
        s_ser = (double *)calloc(sn, 8u); s_gld = (double *)calloc(sn, 8u);
        o_all = (double *)calloc(vn, 8u); o_gld = (double *)calloc(vn, 8u);
        snap = (double *)calloc(sn, 8u); v_tmp = (double *)calloc(vch, 8u);
        o_tmp = (double *)calloc(vch, 8u);

        {
            const uint8_t *inp = blob + (size_t)c.input_offset;
            const uint8_t *gld = blob + (size_t)c.golden_f64_offset;
            rd_f64_arr(inp, q, qn); inp += qn * 8u;
            rd_f64_arr(inp, k, qn); inp += qn * 8u;
            rd_f64_arr(inp, v, vn); inp += vn * 8u;
            rd_f64_arr(inp, g, gn); inp += gn * 8u;
            rd_f64_arr(inp, b, gn); inp += gn * 8u;
            rd_f64_arr(inp, cw, cw_n); inp += cw_n * 8u;
            rd_f64_arr(inp, cb, vch); inp += vch * 8u;
            rd_f64_arr(inp, cs0, cs_n); inp += cs_n * 8u;
            rd_f64_arr(inp, s0, sn);
            rd_f64_arr(gld, o_gld, vn); gld += vn * 8u;
            rd_f64_arr(gld, cs_gld, cs_n); gld += cs_n * 8u;
            rd_f64_arr(gld, s_gld, sn);
        }

        CHECK_ST(ikc_fop_gdn_state_snapshot(s0, sn, snap, &snap_crc), IKC_FOP_OK, "gdn snapshot");
        memcpy(cs_tree, cs0, cs_n * 8u);
        memcpy(s_tree, s0, sn * 8u);
        CHECK_ST(ikc_fop_gdn_tree_verify_rollback_f64(&p, tn, parents, accept, alen,
                 q, k, v, g, b, cw, cb, cs_tree, s_tree, o_all, scratch, scratch_sz),
                 IKC_FOP_OK, "gdn tree verify ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(o_gld, o_all, vn, &cm), IKC_FOP_OK, "gdn tree out exact");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(cs_gld, cs_tree, cs_n, &cm), IKC_FOP_OK, "gdn tree conv exact");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(s_gld, s_tree, sn, &cm), IKC_FOP_OK, "gdn tree state exact");

        /* Independently execute ONLY accepted path [0,1,2] serially and verify BIT-EXACT match */
        memcpy(cs_ser, cs0, cs_n * 8u);
        memcpy(s_ser, s0, sn * 8u);
        for (j = 0u; j < (size_t)alen; ++j) {
            uint32_t u = accept[j];
            CHECK_ST(ikc_fop_gdn_conv1d_silu_f64(1u, (uint32_t)vch, p.conv_kernel,
                     v + (size_t)u * vch, cw, cb, cs_ser, v_tmp), IKC_FOP_OK, "serial conv ok");
            CHECK_ST(ikc_fop_gdn_sequential_f64(&p,
                     q + (size_t)u * p.num_k_heads * p.head_dim_k,
                     k + (size_t)u * p.num_k_heads * p.head_dim_k,
                     v_tmp, g + (size_t)u * p.num_v_heads, b + (size_t)u * p.num_v_heads,
                     s_ser, o_tmp), IKC_FOP_OK, "serial step ok");
            CHECK_ST(ikc_fop_compare_exact_bit_f64(o_all + (size_t)u * vch, o_tmp, vch, &cm),
                     IKC_FOP_OK, "tree node out == serial step bit-exact");
        }
        CHECK_ST(ikc_fop_compare_exact_bit_f64(s_ser, s_tree, sn, &cm), IKC_FOP_OK, "tree rollback S bit-exact == serial");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(cs_ser, cs_tree, cs_n, &cm), IKC_FOP_OK, "tree rollback conv bit-exact == serial");

        /* Snapshot restore + CRC tamper */
        CHECK_ST(ikc_fop_gdn_state_restore(snap, sn, snap_crc, s_tree), IKC_FOP_OK, "gdn restore ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(s0, s_tree, sn, &cm), IKC_FOP_OK, "gdn restore bit-exact");
        snap[0] += 1.0e-6;
        CHECK_ST(ikc_fop_gdn_state_restore(snap, sn, snap_crc, s_tree),
                 IKC_FOP_ERR_CRC_MISMATCH, "gdn restore CRC tamper caught");

        /* Cyclic/invalid parent negative control */
        parents[3] = 5;
        CHECK_ST(ikc_fop_gdn_tree_verify_rollback_f64(&p, tn, parents, accept, alen,
                 q, k, v, g, b, cw, cb, cs_tree, s_tree, o_all, scratch, scratch_sz),
                 IKC_FOP_ERR_OOB_INDEX, "gdn cyclic tree parent rejected");

        free(q); free(k); free(v); free(g); free(b); free(cw); free(cb);
        free(cs0); free(cs_tree); free(cs_ser); free(cs_gld);
        free(s0); free(s_tree); free(s_ser); free(s_gld);
        free(o_all); free(o_gld); free(snap); free(v_tmp); free(o_tmp);
    }

    free(blob);
    free(scratch);
}

/* =========================================================================
 * 3. Pack 7: IKC-MLA Tests (Absorbed==Materialized, Top-512, Poison Guard)
 * ========================================================================= */

static void test_mla_pack(const char *vec_dir) {
    char path[1024];
    size_t len = 0u;
    uint8_t *blob;
    ikc_fop_vec_hdr_t hdr;
    ikc_fop_vec_case_t c;
    size_t scratch_sz = 128u * 1024u;
    void *scratch = malloc(scratch_sz);

    snprintf(path, sizeof(path), "%s/mla_v2.ikcvec", vec_dir);
    blob = load_file(path, &len);
    CHECK(blob != NULL, "load mla_v2.ikcvec");
    if (!blob) { free(scratch); return; }
    CHECK_ST(ikc_fop_vec_parse_hdr(blob, len, IKC_FOP_PACK_MLA, &hdr), IKC_FOP_OK, "mla hdr parse");
    CHECK(hdr.num_cases == 5u, "mla num_cases==5");

    /* Case 0: Absorbed == Materialized */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 0u, &c), IKC_FOP_OK, "mla case 0");
    {
        const uint8_t *d = blob + (size_t)c.desc_offset;
        ikc_fop_mla_params_t p;
        size_t qn_n, qr_n, ck_n, kp_n, uk_n, uv_n, on, i;
        double *qn, *qr, *ck, *kp, *uk, *uv, *om, *oa, *og;
        float *oa_f32;
        ikc_fop_cmp_metrics_t cm;
        p.num_heads = ikc_fop_rd_u32_le(d + 0u);
        p.kv_lora_rank = ikc_fop_rd_u32_le(d + 4u);
        p.qk_nope_dim = ikc_fop_rd_u32_le(d + 8u);
        p.qk_rope_dim = ikc_fop_rd_u32_le(d + 12u);
        p.v_head_dim = ikc_fop_rd_u32_le(d + 16u);
        p.seq_len = ikc_fop_rd_u32_le(d + 20u);
        p.scale = ikc_fop_rd_f64_le(d + 24u);
        qn_n = (size_t)p.num_heads * p.qk_nope_dim;
        qr_n = (size_t)p.num_heads * p.qk_rope_dim;
        ck_n = (size_t)p.seq_len * p.kv_lora_rank;
        kp_n = (size_t)p.seq_len * p.qk_rope_dim;
        uk_n = (size_t)p.num_heads * p.qk_nope_dim * p.kv_lora_rank;
        uv_n = (size_t)p.num_heads * p.v_head_dim * p.kv_lora_rank;
        on   = (size_t)p.num_heads * p.v_head_dim;
        qn = (double *)calloc(qn_n, 8u); qr = (double *)calloc(qr_n, 8u);
        ck = (double *)calloc(ck_n, 8u); kp = (double *)calloc(kp_n, 8u);
        uk = (double *)calloc(uk_n, 8u); uv = (double *)calloc(uv_n, 8u);
        om = (double *)calloc(on, 8u); oa = (double *)calloc(on, 8u);
        og = (double *)calloc(on, 8u); oa_f32 = (float *)calloc(on, 4u);
        {
            const uint8_t *inp = blob + (size_t)c.input_offset;
            rd_f64_arr(inp, qn, qn_n); inp += qn_n * 8u;
            rd_f64_arr(inp, qr, qr_n); inp += qr_n * 8u;
            rd_f64_arr(inp, ck, ck_n); inp += ck_n * 8u;
            rd_f64_arr(inp, kp, kp_n); inp += kp_n * 8u;
            rd_f64_arr(inp, uk, uk_n); inp += uk_n * 8u;
            rd_f64_arr(inp, uv, uv_n);
            rd_f64_arr(blob + (size_t)c.golden_f64_offset, og, on);
        }
        CHECK_ST(ikc_fop_mla_materialized_f64(&p, qn, qr, ck, kp, uk, uv, om, scratch, scratch_sz), IKC_FOP_OK, "mla mat ok");
        CHECK_ST(ikc_fop_mla_absorbed_f64(&p, qn, qr, ck, kp, uk, uv, oa, scratch, scratch_sz), IKC_FOP_OK, "mla abs ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(og, om, on, &cm), IKC_FOP_OK, "mla mat bit-exact vs golden");
        CHECK_ST(ikc_fop_compare_f64_vs_f64(om, oa, on, 1.0e-12, 1.0e-12, &cm), IKC_FOP_OK, "mla abs == mat");
        for (i = 0u; i < on; ++i) oa_f32[i] = (float)oa[i];
        CHECK_ST(ikc_fop_compare_f32_vs_f64(om, oa_f32, on, 2u, 1.0e-6, 1.0e-6, 120.0, &cm),
                 IKC_FOP_OK, "mla f32 verify helper ok");
        free(qn); free(qr); free(ck); free(kp); free(uk); free(uv); free(om); free(oa); free(og); free(oa_f32);
    }

    /* Case 1: Block-4 top-512 sparse selector */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 1u, &c), IKC_FOP_OK, "mla case 1");
    {
        const uint8_t *d = blob + (size_t)c.desc_offset;
        uint32_t nt = ikc_fop_rd_u32_le(d + 0u), nblk_exp = ikc_fop_rd_u32_le(d + 4u);
        uint32_t topk = ikc_fop_rd_u32_le(d + 8u), sel_exp = ikc_fop_rd_u32_le(d + 12u);
        double scores[561], blk_scores[141];
        uint32_t nblk = 0u, sel_cnt = 0u, sel[128], gld[128], i;
        rd_f64_arr(blob + (size_t)c.input_offset, scores, nt);
        rd_u32_arr(blob + (size_t)c.golden_f64_offset, gld, sel_exp);
        CHECK_ST(ikc_fop_mla_score_blocks4_f64(scores, nt, blk_scores, 141u, &nblk), IKC_FOP_OK, "mla score blocks4");
        CHECK(nblk == nblk_exp, "mla nblk==141");
        CHECK_ST(ikc_fop_mla_select_block4_topk(blk_scores, nblk, topk, sel, &sel_cnt), IKC_FOP_OK, "mla top-512 select");
        CHECK(sel_cnt == sel_exp && sel_cnt == 128u, "mla sel_cnt==128");
        CHECK(sel[0] == 140u, "mla partial tail block #1");
        CHECK(sel[1] == 10u && sel[2] == 42u && sel[3] == 139u, "mla tie-break ascending block_idx");
        for (i = 0u; i < sel_cnt; ++i) {
            CHECK(sel[i] == gld[i], "mla top-512 index matches golden");
        }
        CHECK_ST(ikc_fop_mla_select_block4_topk(blk_scores, nblk, 513u, sel, &sel_cnt),
                 IKC_FOP_ERR_BAD_ALIGN, "mla non-block4 top_k rejected");
    }

    /* Cases 2, 3 (NEG unmasked poison), 4 (NEG OOB page_table) */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 2u, &c), IKC_FOP_OK, "mla case 2");
    {
        ikc_fop_vec_case_t c3, c4;
        const uint8_t *d = blob + (size_t)c.desc_offset;
        ikc_fop_mla_paged_params_t pp;
        int32_t pt[3];
        size_t qn_n, qr_n, pc_n, pk_n, uk_n, uv_n, on;
        double *qn, *qr, *uk, *uv, *out, *gld;
        float *pc, *pk;
        ikc_fop_cmp_metrics_t cm;

        CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 3u, &c3), IKC_FOP_OK, "mla case 3");
        CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 4u, &c4), IKC_FOP_OK, "mla case 4");
        memset(&pp, 0, sizeof(pp));
        pp.base.num_heads = ikc_fop_rd_u32_le(d + 0u);
        pp.base.kv_lora_rank = ikc_fop_rd_u32_le(d + 4u);
        pp.base.qk_nope_dim = ikc_fop_rd_u32_le(d + 8u);
        pp.base.qk_rope_dim = ikc_fop_rd_u32_le(d + 12u);
        pp.base.v_head_dim = ikc_fop_rd_u32_le(d + 16u);
        pp.base.seq_len = ikc_fop_rd_u32_le(d + 20u);
        pp.page_size = ikc_fop_rd_u32_le(d + 24u);
        pp.num_logical_pages = ikc_fop_rd_u32_le(d + 28u);
        pp.num_phys_pages = ikc_fop_rd_u32_le(d + 32u);
        pp.enforce_tail_mask = (uint8_t)ikc_fop_rd_u32_le(d + 36u);
        rd_i32_arr(d + 40u, pt, 3u);

        qn_n = (size_t)pp.base.num_heads * pp.base.qk_nope_dim;
        qr_n = (size_t)pp.base.num_heads * pp.base.qk_rope_dim;
        pc_n = (size_t)pp.num_phys_pages * pp.page_size * pp.base.kv_lora_rank;
        pk_n = (size_t)pp.num_phys_pages * pp.page_size * pp.base.qk_rope_dim;
        uk_n = (size_t)pp.base.num_heads * pp.base.qk_nope_dim * pp.base.kv_lora_rank;
        uv_n = (size_t)pp.base.num_heads * pp.base.v_head_dim * pp.base.kv_lora_rank;
        on   = (size_t)pp.base.num_heads * pp.base.v_head_dim;

        qn = (double *)calloc(qn_n, 8u); qr = (double *)calloc(qr_n, 8u);
        pc = (float *)calloc(pc_n, 4u);  pk = (float *)calloc(pk_n, 4u);
        uk = (double *)calloc(uk_n, 8u); uv = (double *)calloc(uv_n, 8u);
        out = (double *)calloc(on, 8u);  gld = (double *)calloc(on, 8u);
        {
            const uint8_t *inp = blob + (size_t)c.input_offset;
            rd_f64_arr(inp, qn, qn_n); inp += qn_n * 8u;
            rd_f64_arr(inp, qr, qr_n); inp += qr_n * 8u;
            rd_f32_arr(inp, pc, pc_n); inp += pc_n * 4u;
            rd_f32_arr(inp, pk, pk_n); inp += pk_n * 4u;
            rd_f64_arr(inp, uk, uk_n); inp += uk_n * 8u;
            rd_f64_arr(inp, uv, uv_n);
            rd_f64_arr(blob + (size_t)c.golden_f64_offset, gld, on);
        }

        CHECK_ST(ikc_fop_mla_paged_absorbed_f64(&pp, qn, qr, pc, pk, pt, uk, uv, out, scratch, scratch_sz),
                 IKC_FOP_OK, "mla masked poisoned tail ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(gld, out, on, &cm), IKC_FOP_OK, "mla paged masked bit-exact");

        /* NEGATIVE CONTROL 1 (Case 3): unmasked poisoned tail triggers IKC_FOP_ERR_POISON_LEAK */
        pp.enforce_tail_mask = (uint8_t)ikc_fop_rd_u32_le(blob + (size_t)c3.desc_offset + 36u);
        CHECK_ST(ikc_fop_mla_paged_absorbed_f64(&pp, qn, qr, pc, pk, pt, uk, uv, out, scratch, scratch_sz),
                 (ikc_fop_status_t)c3.expected_status, "NEG_CONTROL FlashInfer#6860 unmasked tail poison caught");

        /* NEGATIVE CONTROL 2 (Case 4): OOB page table triggers IKC_FOP_ERR_OOB_INDEX */
        {
            int32_t pt_oob[3];
            pp.enforce_tail_mask = 1u;
            rd_i32_arr(blob + (size_t)c4.desc_offset + 40u, pt_oob, 3u);
            CHECK_ST(ikc_fop_mla_paged_absorbed_f64(&pp, qn, qr, pc, pk, pt_oob, uk, uv, out, scratch, scratch_sz),
                     (ikc_fop_status_t)c4.expected_status, "NEG_CONTROL FlashInfer#6741 OOB page index caught");
        }

        free(qn); free(qr); free(pc); free(pk); free(uk); free(uv); free(out); free(gld);
    }

    free(blob);
    free(scratch);
}

/* =========================================================================
 * 4. Pack 5: IKC-GEMMA4-SWA-PLE Tests
 * ========================================================================= */

static void verify_gemma4_ckpt_case(const uint8_t *blob, const ikc_fop_vec_case_t *c,
                                    ikc_fop_gemma4_ckpt_t *out_ckpt,
                                    double **out_ks, double **out_vs, int32_t **out_ps) {
    const uint8_t *d = blob + (size_t)c->desc_offset;
    ikc_fop_gemma4_attn_params_t p;
    uint32_t t1, t2, total_t, t;
    size_t kv_n, k_all_n, q_t2_n;
    double *kb1, *vb1, *kb2, *vb2, *kb_cont, *vb_cont, *ks, *vs;
    int32_t *pb1, *pb2, *pb_cont, *ps;
    double *k_all, *v_all, *q_t2, *o_rest, *o_cont, *o_gld;
    ikc_fop_gemma4_kv_cache_t c1, c2, cc;
    ikc_fop_gemma4_ckpt_t ckpt;
    ikc_fop_cmp_metrics_t cm;

    memset(&p, 0, sizeof(p));
    p.layer_idx = ikc_fop_rd_u32_le(d + 0u);
    p.shared_kv_src_layer = IKC_FOP_GEMMA4_UNSHARED;
    p.num_q_heads = ikc_fop_rd_u32_le(d + 4u);
    p.num_kv_heads = ikc_fop_rd_u32_le(d + 8u);
    p.head_dim = ikc_fop_rd_u32_le(d + 12u);
    p.swa_window = ikc_fop_rd_u32_le(d + 16u);
    p.kv_capacity = ikc_fop_rd_u32_le(d + 20u);
    p.is_swa = (uint8_t)ikc_fop_rd_u32_le(d + 24u);
    t1 = ikc_fop_rd_u32_le(d + 28u);
    t2 = ikc_fop_rd_u32_le(d + 32u);
    p.rope_theta = ikc_fop_rd_f64_le(d + 40u);
    p.rope_partial_factor = ikc_fop_rd_f64_le(d + 48u);
    p.apply_rope = 1u;
    total_t = t1 + t2;

    kv_n = (size_t)p.kv_capacity * p.num_kv_heads * p.head_dim;
    k_all_n = (size_t)total_t * p.num_kv_heads * p.head_dim;
    q_t2_n = (size_t)t2 * p.num_q_heads * p.head_dim;

    kb1 = (double *)calloc(kv_n, 8u); vb1 = (double *)calloc(kv_n, 8u); pb1 = (int32_t *)calloc(p.kv_capacity, 4u);
    kb2 = (double *)calloc(kv_n, 8u); vb2 = (double *)calloc(kv_n, 8u); pb2 = (int32_t *)calloc(p.kv_capacity, 4u);
    kb_cont = (double *)calloc(kv_n, 8u); vb_cont = (double *)calloc(kv_n, 8u); pb_cont = (int32_t *)calloc(p.kv_capacity, 4u);
    ks = (double *)calloc(kv_n, 8u); vs = (double *)calloc(kv_n, 8u); ps = (int32_t *)calloc(p.kv_capacity, 4u);
    k_all = (double *)calloc(k_all_n, 8u); v_all = (double *)calloc(k_all_n, 8u);
    q_t2 = (double *)calloc(q_t2_n, 8u); o_rest = (double *)calloc(q_t2_n, 8u);
    o_cont = (double *)calloc(q_t2_n, 8u); o_gld = (double *)calloc(q_t2_n, 8u);

    {
        const uint8_t *inp = blob + (size_t)c->input_offset;
        rd_f64_arr(inp, k_all, k_all_n); inp += k_all_n * 8u;
        rd_f64_arr(inp, v_all, k_all_n); inp += k_all_n * 8u;
        rd_f64_arr(inp, q_t2, q_t2_n);
        rd_f64_arr(blob + (size_t)c->golden_f64_offset, o_gld, q_t2_n);
    }

    CHECK_ST(ikc_fop_gemma4_cache_init(&p, kb1, vb1, pb1, kv_n, p.kv_capacity, &c1), IKC_FOP_OK, "g4 c1 init");
    CHECK_ST(ikc_fop_gemma4_cache_init(&p, kb_cont, vb_cont, pb_cont, kv_n, p.kv_capacity, &cc), IKC_FOP_OK, "g4 cc init");
    for (t = 0u; t < t1; ++t) {
        CHECK_ST(ikc_fop_gemma4_cache_append_f64(&p, &c1, k_all + (size_t)t * p.head_dim,
                 v_all + (size_t)t * p.head_dim, (int32_t)t), IKC_FOP_OK, "g4 t1 append");
        CHECK_ST(ikc_fop_gemma4_cache_append_f64(&p, &cc, k_all + (size_t)t * p.head_dim,
                 v_all + (size_t)t * p.head_dim, (int32_t)t), IKC_FOP_OK, "g4 cont t1 append");
    }
    CHECK_ST(ikc_fop_gemma4_ckpt_save(&c1, ks, vs, ps, kv_n, p.kv_capacity, &ckpt), IKC_FOP_OK, "g4 ckpt save");
    CHECK_ST(ikc_fop_gemma4_cache_init(&p, kb2, vb2, pb2, kv_n, p.kv_capacity, &c2), IKC_FOP_OK, "g4 c2 init");
    CHECK_ST(ikc_fop_gemma4_ckpt_restore(&p, &ckpt, &c2), IKC_FOP_OK, "g4 ckpt restore");

    for (t = 0u; t < t2; ++t) {
        uint32_t pos = t1 + t;
        CHECK_ST(ikc_fop_gemma4_cache_append_f64(&p, &c2, k_all + (size_t)pos * p.head_dim,
                 v_all + (size_t)pos * p.head_dim, (int32_t)pos), IKC_FOP_OK, "g4 t2 append");
        CHECK_ST(ikc_fop_gemma4_attend_token_f64(&p, &c2, q_t2 + (size_t)t * p.num_q_heads * p.head_dim,
                 (int32_t)pos, o_rest + (size_t)t * p.num_q_heads * p.head_dim), IKC_FOP_OK, "g4 t2 attend");
        CHECK_ST(ikc_fop_gemma4_cache_append_f64(&p, &cc, k_all + (size_t)pos * p.head_dim,
                 v_all + (size_t)pos * p.head_dim, (int32_t)pos), IKC_FOP_OK, "g4 cont t2 append");
        CHECK_ST(ikc_fop_gemma4_attend_token_f64(&p, &cc, q_t2 + (size_t)t * p.num_q_heads * p.head_dim,
                 (int32_t)pos, o_cont + (size_t)t * p.num_q_heads * p.head_dim), IKC_FOP_OK, "g4 cont t2 attend");
    }
    CHECK_ST(ikc_fop_compare_exact_bit_f64(o_cont, o_rest, q_t2_n, &cm), IKC_FOP_OK, "g4 ckpt==continuous bit-exact");
    CHECK_ST(ikc_fop_compare_exact_bit_f64(o_gld, o_rest, q_t2_n, &cm), IKC_FOP_OK, "g4 ckpt==golden bit-exact");

    if (out_ckpt != NULL) {
        *out_ckpt = ckpt; *out_ks = ks; *out_vs = vs; *out_ps = ps;
    } else {
        free(ks); free(vs); free(ps);
    }
    free(kb1); free(vb1); free(pb1); free(kb2); free(vb2); free(pb2);
    free(kb_cont); free(vb_cont); free(pb_cont);
    free(k_all); free(v_all); free(q_t2); free(o_rest); free(o_cont); free(o_gld);
}

static void test_gemma4_pack(const char *vec_dir) {
    char path[1024];
    size_t len = 0u;
    uint8_t *blob;
    ikc_fop_vec_hdr_t hdr;
    ikc_fop_vec_case_t c0, c1, c2, c34;
    ikc_fop_gemma4_ckpt_t ckpt512;
    double *ks512 = NULL, *vs512 = NULL;
    int32_t *ps512 = NULL;
    uint32_t ci;

    snprintf(path, sizeof(path), "%s/gemma4_swa_ple_v2.ikcvec", vec_dir);
    blob = load_file(path, &len);
    CHECK(blob != NULL, "load gemma4_swa_ple_v2.ikcvec");
    if (!blob) return;
    CHECK_ST(ikc_fop_vec_parse_hdr(blob, len, IKC_FOP_PACK_GEMMA4, &hdr), IKC_FOP_OK, "g4 hdr parse");
    CHECK(hdr.num_cases == 5u, "g4 num_cases==5");

    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 0u, &c0), IKC_FOP_OK, "g4 case 0");
    verify_gemma4_ckpt_case(blob, &c0, NULL, NULL, NULL, NULL);

    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 1u, &c1), IKC_FOP_OK, "g4 case 1");
    verify_gemma4_ckpt_case(blob, &c1, &ckpt512, &ks512, &vs512, &ps512);

    /* Case 2 NEG_CONTROL: restore head_dim=512 ckpt into head_dim=256 SWA cache */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 2u, &c2), IKC_FOP_OK, "g4 case 2");
    {
        ikc_fop_gemma4_attn_params_t p256;
        double *kb = (double *)calloc(12u * 256u, 8u), *vb = (double *)calloc(12u * 256u, 8u);
        int32_t pb[12];
        ikc_fop_gemma4_kv_cache_t dst256;
        memset(&p256, 0, sizeof(p256));
        p256.layer_idx = 0u; p256.shared_kv_src_layer = IKC_FOP_GEMMA4_UNSHARED;
        p256.num_q_heads = 2u; p256.num_kv_heads = 1u; p256.head_dim = 256u;
        p256.swa_window = 12u; p256.kv_capacity = 12u;
        p256.rope_theta = 10000.0; p256.rope_partial_factor = 1.0; p256.is_swa = 1u;
        CHECK_ST(ikc_fop_gemma4_cache_init(&p256, kb, vb, pb, 12u * 256u, 12u, &dst256), IKC_FOP_OK, "dst256 init");
        CHECK_ST(ikc_fop_gemma4_ckpt_restore(&p256, &ckpt512, &dst256),
                 (ikc_fop_status_t)c2.expected_status, "NEG_CONTROL llama.cpp#22527 512->256 mismatch caught");
        /* Invalid shared_kv_src_layer >= layer_idx */
        p256.shared_kv_src_layer = 0u;
        CHECK_ST(ikc_fop_gemma4_attn_validate(&p256), IKC_FOP_ERR_CONTRACT_VIOLATION, "shared_kv self-ref rejected");
        p256.layer_idx = 2u; p256.shared_kv_src_layer = 0u;
        CHECK_ST(ikc_fop_gemma4_attn_validate(&p256), IKC_FOP_OK, "shared_kv prior layer accepted");
        p256.head_dim = 128u;
        CHECK_ST(ikc_fop_gemma4_attn_validate(&p256), IKC_FOP_ERR_BAD_SHAPE, "unsupported head_dim=128 rejected");
        free(kb); free(vb);
    }
    /* Corrupt ckpt512 CRC check */
    {
        ikc_fop_gemma4_attn_params_t p512;
        double *kb = (double *)calloc(32u * 512u, 8u), *vb = (double *)calloc(32u * 512u, 8u);
        int32_t pb[32];
        ikc_fop_gemma4_kv_cache_t dst512;
        memset(&p512, 0, sizeof(p512));
        p512.layer_idx = 1u; p512.shared_kv_src_layer = IKC_FOP_GEMMA4_UNSHARED;
        p512.num_q_heads = 2u; p512.num_kv_heads = 1u; p512.head_dim = 512u;
        p512.swa_window = 0u; p512.kv_capacity = 32u;
        p512.rope_theta = 1000000.0; p512.rope_partial_factor = 0.25; p512.is_swa = 0u;
        CHECK_ST(ikc_fop_gemma4_cache_init(&p512, kb, vb, pb, 32u * 512u, 32u, &dst512), IKC_FOP_OK, "dst512 init");
        ks512[0] += 0.1;
        CHECK_ST(ikc_fop_gemma4_ckpt_restore(&p512, &ckpt512, &dst512), IKC_FOP_ERR_CRC_MISMATCH, "g4 ckpt CRC tamper caught");
        free(kb); free(vb);
    }
    free(ks512); free(vs512); free(ps512);

    /* Cases 3 & 4: PLE 1/sqrt(d) gating + is_ple_host_mapped invariance + dropped-scale NEG */
    for (ci = 0u; ci < 2u; ++ci) {
        CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 3u + ci, &c34), IKC_FOP_OK, "g4 ple case");
        {
            const uint8_t *d = blob + (size_t)c34.desc_offset;
            ikc_fop_gemma4_ple_params_t pp;
            double *hin, *pemb, *pw, *rw, *out, *out_alt, *gld, *scr;
            ikc_fop_cmp_metrics_t cm;
            memset(&pp, 0, sizeof(pp));
            pp.hidden_dim = ikc_fop_rd_u32_le(d + 0u);
            pp.ple_dim = ikc_fop_rd_u32_le(d + 4u);
            pp.include_hidden_residual = (uint8_t)ikc_fop_rd_u32_le(d + 8u);
            pp.is_ple_host_mapped = (uint8_t)ikc_fop_rd_u32_le(d + 12u);
            pp.rms_eps = ikc_fop_rd_f64_le(d + 16u);
            hin = (double *)calloc(pp.hidden_dim, 8u);
            pemb = (double *)calloc(pp.ple_dim, 8u);
            pw = (double *)calloc((size_t)pp.ple_dim * pp.hidden_dim, 8u);
            rw = (double *)calloc(pp.ple_dim, 8u);
            out = (double *)calloc(pp.ple_dim, 8u);
            out_alt = (double *)calloc(pp.ple_dim, 8u);
            gld = (double *)calloc(pp.ple_dim, 8u);
            scr = (double *)calloc(pp.ple_dim, 8u);
            {
                const uint8_t *inp = blob + (size_t)c34.input_offset;
                rd_f64_arr(inp, hin, pp.hidden_dim); inp += (size_t)pp.hidden_dim * 8u;
                rd_f64_arr(inp, pemb, pp.ple_dim); inp += (size_t)pp.ple_dim * 8u;
                rd_f64_arr(inp, pw, (size_t)pp.ple_dim * pp.hidden_dim); inp += (size_t)pp.ple_dim * pp.hidden_dim * 8u;
                rd_f64_arr(inp, rw, pp.ple_dim);
                rd_f64_arr(blob + (size_t)c34.golden_f64_offset, gld, pp.ple_dim);
            }
            CHECK_ST(ikc_fop_gemma4_ple_f64(&pp, hin, pemb, pw, rw, out, scr, pp.ple_dim), IKC_FOP_OK, "g4 ple ok");
            CHECK_ST(ikc_fop_compare_exact_bit_f64(gld, out, pp.ple_dim, &cm), IKC_FOP_OK, "g4 ple bit-exact golden");
            /* Verify is_ple_host_mapped toggle leaves math bit-identical */
            pp.is_ple_host_mapped = (uint8_t)(pp.is_ple_host_mapped ^ 1u);
            CHECK_ST(ikc_fop_gemma4_ple_f64(&pp, hin, pemb, pw, rw, out_alt, scr, pp.ple_dim), IKC_FOP_OK, "g4 ple host_mapped flip ok");
            CHECK_ST(ikc_fop_compare_exact_bit_f64(out, out_alt, pp.ple_dim, &cm), IKC_FOP_OK, "is_ple_host_mapped invariant");
            /* Invalid metadata flag rejected */
            pp.is_ple_host_mapped = 2u;
            CHECK_ST(ikc_fop_gemma4_ple_f64(&pp, hin, pemb, pw, rw, out_alt, scr, pp.ple_dim),
                     IKC_FOP_ERR_INVALID_ARG, "invalid is_ple_host_mapped=2 rejected");
            /* Negative control: simulate mlx-lm#1123 missing 1/sqrt(d) scaling */
            if (ci == 0u) {
                uint32_t j;
                double mean_sq = 0.0;
                double inv_rms;
                double inv_s2 = 1.0 / ikc_fop_sqrt_f64(2.0);
                for (j = 0u; j < pp.ple_dim; ++j) mean_sq = ikc_fop_mac_f64(mean_sq, scr[j], scr[j]);
                inv_rms = 1.0 / ikc_fop_sqrt_f64(mean_sq / (double)pp.ple_dim + pp.rms_eps);
                for (j = 0u; j < pp.ple_dim; ++j) {
                    out_alt[j] = (hin[j] + scr[j] * inv_rms * rw[j] + pemb[j]) * inv_s2;
                }
                CHECK_ST(ikc_fop_compare_f64_vs_f64(gld, out_alt, pp.ple_dim, 1.0e-3, 1.0e-3, &cm),
                         IKC_FOP_ERR_TOLERANCE, "NEG_CONTROL dropped PLE 1/sqrt(d) caught");
            }
            free(hin); free(pemb); free(pw); free(rw); free(out); free(out_alt); free(gld); free(scr);
        }
    }
    free(blob);
}

/* =========================================================================
 * 5. Pack 6: IKC-LORA-GGUF Tests
 * ========================================================================= */

static void test_lora_pack(const char *vec_dir) {
    char path[1024];
    size_t len = 0u;
    uint8_t *blob;
    ikc_fop_vec_hdr_t hdr;
    ikc_fop_vec_case_t c0, c1, c2, c3;

    snprintf(path, sizeof(path), "%s/lora_gguf_v2.ikcvec", vec_dir);
    blob = load_file(path, &len);
    CHECK(blob != NULL, "load lora_gguf_v2.ikcvec");
    if (!blob) return;
    CHECK_ST(ikc_fop_vec_parse_hdr(blob, len, IKC_FOP_PACK_LORA, &hdr), IKC_FOP_OK, "lora hdr parse");
    CHECK(hdr.num_cases == 4u, "lora num_cases==4");

    /* Case 0: F64 base, odd M=5, 2-slice gate_up shared merge == separate */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 0u, &c0), IKC_FOP_OK, "lora case 0");
    {
        const uint8_t *d = blob + (size_t)c0.desc_offset;
        ikc_fop_lora_params_t p;
        uint32_t aids[5], total_n, ad;
        size_t xn, wn, an, bn, on;
        double *x, *w, *a, *b, *o_m, *o_s, *gld, *b0, *b1, z[4];
        const void *ws[2]; const double *as[2]; const double *bs[2];
        ikc_fop_cmp_metrics_t cm;

        memset(&p, 0, sizeof(p));
        p.batch_m = ikc_fop_rd_u32_le(d + 0u);
        p.in_k = ikc_fop_rd_u32_le(d + 4u);
        p.rank = ikc_fop_rd_u32_le(d + 8u);
        p.num_adapters = ikc_fop_rd_u32_le(d + 12u);
        p.num_slices = ikc_fop_rd_u32_le(d + 16u);
        rd_u32_arr(d + 20u, p.slice_n, 3u);
        p.base_is_q4k = (uint8_t)ikc_fop_rd_u32_le(d + 32u);
        p.preserve_flash_attn = (uint8_t)ikc_fop_rd_u32_le(d + 36u);
        p.alpha = ikc_fop_rd_f64_le(d + 40u);
        rd_u32_arr(d + 48u, aids, 5u);
        total_n = p.slice_n[0] + p.slice_n[1];
        xn = (size_t)p.batch_m * p.in_k;
        wn = (size_t)total_n * p.in_k;
        an = (size_t)p.num_adapters * p.rank * p.in_k;
        bn = (size_t)p.num_adapters * total_n * p.rank;
        on = (size_t)p.batch_m * total_n;
        x = (double *)calloc(xn, 8u); w = (double *)calloc(wn, 8u);
        a = (double *)calloc(an, 8u); b = (double *)calloc(bn, 8u);
        o_m = (double *)calloc(on, 8u); o_s = (double *)calloc(on, 8u); gld = (double *)calloc(on, 8u);
        b0 = (double *)calloc(2u * 16u * 4u, 8u); b1 = (double *)calloc(2u * 16u * 4u, 8u);
        {
            const uint8_t *inp = blob + (size_t)c0.input_offset;
            rd_f64_arr(inp, x, xn); inp += xn * 8u;
            rd_f64_arr(inp, w, wn); inp += wn * 8u;
            rd_f64_arr(inp, a, an); inp += an * 8u;
            rd_f64_arr(inp, b, bn);
            rd_f64_arr(blob + (size_t)c0.golden_f64_offset, gld, on);
        }
        for (ad = 0u; ad < 2u; ++ad) {
            memcpy(b0 + ad * 16u * 4u, b + ad * 32u * 4u, 16u * 4u * 8u);
            memcpy(b1 + ad * 16u * 4u, b + (ad * 32u + 16u) * 4u, 16u * 4u * 8u);
        }
        ws[0] = w; ws[1] = w + 16u * 32u; as[0] = a; as[1] = a; bs[0] = b0; bs[1] = b1;
        CHECK_ST(ikc_fop_lora_shared_merge_f64(&p, x, w, a, b, aids, o_m, z, 4u), IKC_FOP_OK, "lora merged ok");
        CHECK_ST(ikc_fop_lora_separate_f64(&p, x, ws, as, bs, aids, o_s, z, 4u), IKC_FOP_OK, "lora sep ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(o_s, o_m, on, &cm), IKC_FOP_OK, "lora merged==separate bit-exact");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(gld, o_m, on, &cm), IKC_FOP_OK, "lora golden bit-exact");
        /* NEG_CONTROL: forgetting /rank scaling fails loudly */
        p.alpha *= (double)p.rank;
        CHECK_ST(ikc_fop_lora_shared_merge_f64(&p, x, w, a, b, aids, o_s, z, 4u), IKC_FOP_OK, "lora wrong alpha ran");
        CHECK_ST(ikc_fop_compare_f64_vs_f64(gld, o_s, on, 1.0e-3, 1.0e-3, &cm),
                 IKC_FOP_ERR_TOLERANCE, "NEG_CONTROL missing /rank caught");
        free(x); free(w); free(a); free(b); free(o_m); free(o_s); free(gld); free(b0); free(b1);
    }

    /* Case 1: Real Q4_K base, odd M=5, K=256, 3-slice QKV */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 1u, &c1), IKC_FOP_OK, "lora case 1");
    {
        const uint8_t *d = blob + (size_t)c1.desc_offset;
        ikc_fop_lora_params_t p;
        uint32_t aids[5], total_n, ad;
        size_t xn, wb, an, bn, on;
        double *x, *a, *b, *o_m, *o_s, *gld, z[4];
        double *b_sl[3];
        const void *ws[3]; const double *as[3]; const double *bs[3];
        const uint8_t *wq;
        uint8_t *wq_nan;
        ikc_fop_cmp_metrics_t cm;

        memset(&p, 0, sizeof(p));
        p.batch_m = ikc_fop_rd_u32_le(d + 0u);
        p.in_k = ikc_fop_rd_u32_le(d + 4u);
        p.rank = ikc_fop_rd_u32_le(d + 8u);
        p.num_adapters = ikc_fop_rd_u32_le(d + 12u);
        p.num_slices = ikc_fop_rd_u32_le(d + 16u);
        rd_u32_arr(d + 20u, p.slice_n, 3u);
        p.base_is_q4k = (uint8_t)ikc_fop_rd_u32_le(d + 32u);
        p.preserve_flash_attn = (uint8_t)ikc_fop_rd_u32_le(d + 36u);
        p.alpha = ikc_fop_rd_f64_le(d + 40u);
        rd_u32_arr(d + 48u, aids, 5u);
        total_n = p.slice_n[0] + p.slice_n[1] + p.slice_n[2];
        xn = (size_t)p.batch_m * p.in_k;
        wb = (size_t)total_n * IKC_FOP_Q4K_SUPERBLOCK_BYTES;
        an = (size_t)p.num_adapters * p.rank * p.in_k;
        bn = (size_t)p.num_adapters * total_n * p.rank;
        on = (size_t)p.batch_m * total_n;
        x = (double *)calloc(xn, 8u); a = (double *)calloc(an, 8u); b = (double *)calloc(bn, 8u);
        o_m = (double *)calloc(on, 8u); o_s = (double *)calloc(on, 8u); gld = (double *)calloc(on, 8u);
        {
            const uint8_t *inp = blob + (size_t)c1.input_offset;
            rd_f64_arr(inp, x, xn); inp += xn * 8u;
            wq = inp; inp += wb;
            rd_f64_arr(inp, a, an); inp += an * 8u;
            rd_f64_arr(inp, b, bn);
            rd_f64_arr(blob + (size_t)c1.golden_f64_offset, gld, on);
        }
        CHECK_ST(ikc_fop_lora_shared_merge_f64(&p, x, wq, a, b, aids, o_m, z, 4u), IKC_FOP_OK, "lora Q4_K merged ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(gld, o_m, on, &cm), IKC_FOP_OK, "lora Q4_K golden bit-exact");

        b_sl[0] = (double *)calloc(2u * 12u * 4u, 8u);
        b_sl[1] = (double *)calloc(2u * 8u * 4u, 8u);
        b_sl[2] = (double *)calloc(2u * 8u * 4u, 8u);
        for (ad = 0u; ad < 2u; ++ad) {
            memcpy(b_sl[0] + ad * 12u * 4u, b + (ad * 28u + 0u) * 4u, 12u * 4u * 8u);
            memcpy(b_sl[1] + ad * 8u * 4u,  b + (ad * 28u + 12u) * 4u, 8u * 4u * 8u);
            memcpy(b_sl[2] + ad * 8u * 4u,  b + (ad * 28u + 20u) * 4u, 8u * 4u * 8u);
        }
        ws[0] = wq; ws[1] = wq + 12u * 144u; ws[2] = wq + 20u * 144u;
        as[0] = a; as[1] = a; as[2] = a;
        bs[0] = b_sl[0]; bs[1] = b_sl[1]; bs[2] = b_sl[2];
        CHECK_ST(ikc_fop_lora_separate_f64(&p, x, ws, as, bs, aids, o_s, z, 4u), IKC_FOP_OK, "lora Q4_K sep ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(o_s, o_m, on, &cm), IKC_FOP_OK, "lora Q4_K merged==sep bit-exact");

        /* NEG_CONTROL: NaN FP16 d inside Q4_K block fails closed */
        wq_nan = (uint8_t *)malloc(wb);
        memcpy(wq_nan, wq, wb);
        wq_nan[0] = 0x00u; wq_nan[1] = 0x7Eu;
        CHECK_ST(ikc_fop_lora_shared_merge_f64(&p, x, wq_nan, a, b, aids, o_s, z, 4u),
                 IKC_FOP_ERR_NONFINITE, "Q4_K NaN scale rejected");
        free(wq_nan);
        free(b_sl[0]); free(b_sl[1]); free(b_sl[2]);
        free(x); free(a); free(b); free(o_m); free(o_s); free(gld);
    }

    /* Case 2 NEG_CONTROL: preserve_flash_attn == 0 */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 2u, &c2), IKC_FOP_OK, "lora case 2");
    {
        ikc_fop_lora_params_t p;
        memset(&p, 0, sizeof(p));
        p.batch_m = 5u; p.in_k = 32u; p.rank = 4u; p.num_adapters = 2u; p.num_slices = 2u;
        p.slice_n[0] = 16u; p.slice_n[1] = 16u; p.preserve_flash_attn = 0u; p.alpha = 8.0;
        CHECK_ST(ikc_fop_lora_validate(&p), (ikc_fop_status_t)c2.expected_status,
                 "NEG_CONTROL ik_llama.cpp#2867 preserve_flash_attn=0 caught");
    }

    /* Case 3 NEG_CONTROL: Q4_K unaligned K=192 */
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 3u, &c3), IKC_FOP_OK, "lora case 3");
    {
        ikc_fop_lora_params_t p;
        memset(&p, 0, sizeof(p));
        p.batch_m = 1u; p.in_k = 192u; p.rank = 4u; p.num_adapters = 1u; p.num_slices = 1u;
        p.slice_n[0] = 16u; p.base_is_q4k = 1u; p.preserve_flash_attn = 1u; p.alpha = 8.0;
        CHECK_ST(ikc_fop_lora_validate(&p), (ikc_fop_status_t)c3.expected_status,
                 "NEG_CONTROL Q4_K K=192 unaligned caught");
    }

    free(blob);
}

/* =========================================================================
 * 6. Pack 8: IKC-LOOPED-CDB Tests (max|h_seq - h_cdb| == 0.0 bit-exact)
 * ========================================================================= */

static void test_looped_cdb_pack(const char *vec_dir) {
    char path[1024];
    size_t len = 0u;
    uint8_t *blob;
    ikc_fop_vec_hdr_t hdr;
    ikc_fop_vec_case_t c0, c1, c2;
    size_t scratch_sz = 64u * 1024u;
    void *scratch = malloc(scratch_sz);

    snprintf(path, sizeof(path), "%s/looped_cdb_v2.ikcvec", vec_dir);
    blob = load_file(path, &len);
    CHECK(blob != NULL, "load looped_cdb_v2.ikcvec");
    if (!blob) { free(scratch); return; }
    CHECK_ST(ikc_fop_vec_parse_hdr(blob, len, IKC_FOP_PACK_LOOPED_CDB, &hdr), IKC_FOP_OK, "loop hdr parse");
    CHECK(hdr.num_cases == 3u, "loop num_cases==3");

    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 0u, &c0), IKC_FOP_OK, "loop case 0");
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 1u, &c1), IKC_FOP_OK, "loop case 1");
    CHECK_ST(ikc_fop_vec_get_case(blob, len, &hdr, 2u, &c2), IKC_FOP_OK, "loop case 2");

    {
        const uint8_t *d = blob + (size_t)c0.desc_offset;
        ikc_fop_loop_params_t p;
        uint32_t starts[5], ends[5], i;
        size_t hn, win, bn, won, wgn, bgn, dn;
        double *h0, *wi, *bi, *wo, *wg, *bg, *h_seq, *h_cdb, *h_rep, *deltas, *gld;
        ikc_fop_cmp_metrics_t cm;

        memset(&p, 0, sizeof(p));
        p.num_tokens = ikc_fop_rd_u32_le(d + 0u);
        p.hidden_dim = ikc_fop_rd_u32_le(d + 4u);
        p.ffn_dim = ikc_fop_rd_u32_le(d + 8u);
        p.num_loops = ikc_fop_rd_u32_le(d + 12u);
        rd_u32_arr(d + 16u, starts, 5u);
        rd_u32_arr(d + 36u, ends, 5u);
        for (i = 0u; i < IKC_FOP_LOOP_MAX_DEPTH; ++i) {
            p.reuse_kv_from_loop[i] = IKC_FOP_LOOP_NO_REUSE;
            p.reuse_sparse_from_loop[i] = IKC_FOP_LOOP_NO_REUSE;
        }
        rd_u32_arr(d + 56u, p.reuse_kv_from_loop, 4u);
        rd_u32_arr(d + 72u, p.reuse_sparse_from_loop, 4u);

        hn = (size_t)p.num_tokens * p.hidden_dim;
        win = (size_t)p.ffn_dim * p.hidden_dim;
        bn = (size_t)p.ffn_dim;
        won = (size_t)p.hidden_dim * p.ffn_dim;
        wgn = (size_t)p.num_loops * p.hidden_dim;
        bgn = (size_t)p.num_loops;
        dn = (size_t)p.num_tokens * p.num_loops * p.hidden_dim;

        h0 = (double *)calloc(hn, 8u); wi = (double *)calloc(win, 8u); bi = (double *)calloc(bn, 8u);
        wo = (double *)calloc(won, 8u); wg = (double *)calloc(wgn, 8u); bg = (double *)calloc(bgn, 8u);
        h_seq = (double *)calloc(hn, 8u); h_cdb = (double *)calloc(hn, 8u);
        h_rep = (double *)calloc(hn, 8u); deltas = (double *)calloc(dn, 8u); gld = (double *)calloc(hn, 8u);
        {
            const uint8_t *inp = blob + (size_t)c0.input_offset;
            rd_f64_arr(inp, h0, hn); inp += hn * 8u;
            rd_f64_arr(inp, wi, win); inp += win * 8u;
            rd_f64_arr(inp, bi, bn); inp += bn * 8u;
            rd_f64_arr(inp, wo, won); inp += won * 8u;
            rd_f64_arr(inp, wg, wgn); inp += wgn * 8u;
            rd_f64_arr(inp, bg, bgn);
            rd_f64_arr(blob + (size_t)c0.golden_f64_offset, gld, hn);
        }

        CHECK_ST(ikc_fop_loop_sequential_f64(&p, starts, ends, h0, wi, bi, wo, wg, bg, h_seq, scratch, scratch_sz),
                 IKC_FOP_OK, "loop seq ok");
        CHECK_ST(ikc_fop_loop_cdb_f64(&p, starts, ends, h0, wi, bi, wo, wg, bg, h_cdb, deltas, scratch, scratch_sz),
                 IKC_FOP_OK, "loop cdb ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(gld, h_seq, hn, &cm), IKC_FOP_OK, "loop seq == golden bit-exact");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(h_seq, h_cdb, hn, &cm), IKC_FOP_OK, "loop max|h_seq-h_cdb| == 0.0 bit-exact");
        CHECK(cm.max_abs == 0.0 && cm.max_ulp == 0u && cm.bit_exact == 1u, "loop exact zero diff");

        CHECK_ST(ikc_fop_loop_replay_deltas_f64(&p, starts, ends, h0, deltas, h_rep), IKC_FOP_OK, "loop delta replay ok");
        CHECK_ST(ikc_fop_compare_exact_bit_f64(h_seq, h_rep, hn, &cm), IKC_FOP_OK, "loop replay bit-exact");

        /* NEG_CONTROL Case 1: illegal self KV reuse */
        p.reuse_kv_from_loop[1] = ikc_fop_rd_u32_le(blob + (size_t)c1.desc_offset + 56u + 4u);
        CHECK_ST(ikc_fop_loop_validate(&p, starts, ends), (ikc_fop_status_t)c1.expected_status,
                 "NEG_CONTROL self KV reuse caught");
        p.reuse_kv_from_loop[1] = 0u;

        /* NEG_CONTROL Case 2: 1-ULP perturbation breaks exact bit-for-bit check */
        h_cdb[17] = ikc_fop_u64_to_f64(ikc_fop_f64_to_u64(h_cdb[17]) + 1u);
        CHECK_ST(ikc_fop_compare_exact_bit_f64(h_seq, h_cdb, hn, &cm),
                 (ikc_fop_status_t)c2.expected_status, "NEG_CONTROL 1-ULP perturbation caught");
        CHECK(cm.max_ulp == 1u && cm.first_bad_idx == 17u, "NEG_CONTROL 1-ULP diagnostic exact");

        free(h0); free(wi); free(bi); free(wo); free(wg); free(bg);
        free(h_seq); free(h_cdb); free(h_rep); free(deltas); free(gld);
    }

    free(blob);
    free(scratch);
}

int main(int argc, char **argv) {
    const char *vec_dir = (argc > 1) ? argv[1] : "vectors";
    test_freestanding_math_and_utils();
    test_gdn_pack(vec_dir);
    test_mla_pack(vec_dir);
    test_gemma4_pack(vec_dir);
    test_lora_pack(vec_dir);
    test_looped_cdb_pack(vec_dir);

    if (g_fails != 0u) {
        fprintf(stderr, "FAILED: %u / %u checks failed\n", g_fails, g_checks);
        return 1;
    }
    printf("PASS: %u / %u checks passed (0 failures)\n", g_checks, g_checks);
    return 0;
}
