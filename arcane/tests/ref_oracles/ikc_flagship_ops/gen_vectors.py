#!/usr/bin/env python3
"""
SPDX-License-Identifier: MIT-0

Deterministic generator for the IKC v2 Flagship Operator Blueprints (BACKLOG I6)
binary vector packs (`vectors/*.ikcvec` + `vectors/manifest.json`).

Uses ONLY Python 3 stdlib plus `gcc` in a temporary directory to invoke the
pure freestanding C99 reference (`ikc_flagship_ops.{h,c}`). Leaves ZERO
compiled binaries behind.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
VECTORS_DIR = HERE / "vectors"
MAX_TOTAL_BYTES = 1536 * 1024  # Strict < 1.5 MiB budget

EMITTER_C = r"""
#include "ikc_flagship_ops.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Deterministic xorshift64* PRNG (fixed seeds per pack, reproducible). */
static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static double rng_u(uint64_t *s, double lo, double hi) {
    uint64_t r = rng_next(s) >> 11; /* 53 bits */
    double u = (double)r / 9007199254740992.0;
    return lo + (hi - lo) * u;
}

typedef struct vec_builder {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} vec_builder_t;

static void vb_init(vec_builder_t *b, size_t init_cap) {
    b->buf = (uint8_t *)calloc(1u, init_cap);
    if (!b->buf) { fprintf(stderr, "OOM in emitter\n"); exit(1); }
    b->len = 0u;
    b->cap = init_cap;
}

static void vb_free(vec_builder_t *b) {
    free(b->buf);
    b->buf = NULL; b->len = 0u; b->cap = 0u;
}

static void vb_reserve(vec_builder_t *b, size_t extra) {
    if (b->len + extra > b->cap) {
        size_t ncap = b->cap * 2u;
        while (ncap < b->len + extra) ncap *= 2u;
        b->buf = (uint8_t *)realloc(b->buf, ncap);
        if (!b->buf) { fprintf(stderr, "OOM in emitter\n"); exit(1); }
        b->cap = ncap;
    }
}

static void vb_pad8(vec_builder_t *b) {
    while ((b->len & 7u) != 0u) {
        vb_reserve(b, 1u);
        b->buf[b->len++] = 0u;
    }
}

static void vb_bytes(vec_builder_t *b, const void *data, size_t n) {
    vb_reserve(b, n);
    if (n > 0u) {
        memcpy(b->buf + b->len, data, n);
        b->len += n;
    }
}

static void vb_u32(vec_builder_t *b, uint32_t v) {
    uint8_t tmp[4];
    ikc_fop_wr_u32_le(tmp, v);
    vb_bytes(b, tmp, 4u);
}

static void vb_i32(vec_builder_t *b, int32_t v) {
    uint8_t tmp[4];
    ikc_fop_wr_i32_le(tmp, v);
    vb_bytes(b, tmp, 4u);
}

static void vb_f32(vec_builder_t *b, float v) {
    uint8_t tmp[4];
    ikc_fop_wr_f32_le(tmp, v);
    vb_bytes(b, tmp, 4u);
}

static void vb_f64(vec_builder_t *b, double v) {
    uint8_t tmp[8];
    ikc_fop_wr_f64_le(tmp, v);
    vb_bytes(b, tmp, 8u);
}

static void vb_f64_arr(vec_builder_t *b, const double *arr, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) vb_f64(b, arr[i]);
}

static void vb_f32_arr(vec_builder_t *b, const float *arr, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) vb_f32(b, arr[i]);
}

static void vb_u32_arr(vec_builder_t *b, const uint32_t *arr, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) vb_u32(b, arr[i]);
}

static void vb_i32_arr(vec_builder_t *b, const int32_t *arr, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) vb_i32(b, arr[i]);
}

static void write_pack_file(const char *out_dir, const char *filename,
                            uint32_t pack_id, uint32_t flags,
                            const ikc_fop_vec_case_t *cases, uint32_t num_cases,
                            const vec_builder_t *body) {
    vec_builder_t file;
    ikc_fop_vec_hdr_t hdr;
    uint8_t hdr_bytes[IKC_FOP_VEC_HDR_BYTES];
    uint8_t case_bytes[IKC_FOP_VEC_CASE_BYTES];
    uint64_t toc_offset;
    uint32_t i;
    char path[1024];
    FILE *fp;
    ikc_fop_vec_hdr_t chk_hdr;

    vb_init(&file, IKC_FOP_VEC_HDR_BYTES + body->len + (size_t)num_cases * 64u + 64u);
    /* Reserve 64-byte header */
    file.len = IKC_FOP_VEC_HDR_BYTES;
    vb_bytes(&file, body->buf, body->len);
    vb_pad8(&file);
    toc_offset = (uint64_t)file.len;
    for (i = 0u; i < num_cases; ++i) {
        ikc_fop_vec_case_t adj = cases[i];
        adj.desc_offset += IKC_FOP_VEC_HDR_BYTES;
        adj.input_offset += IKC_FOP_VEC_HDR_BYTES;
        adj.golden_f64_offset += IKC_FOP_VEC_HDR_BYTES;
        if (adj.golden_f64_bytes > 0u) {
            adj.golden_crc32c = ikc_fop_crc32c(0u, file.buf + (size_t)adj.golden_f64_offset,
                                               (size_t)adj.golden_f64_bytes);
        } else {
            adj.golden_crc32c = 0u;
        }
        if (ikc_fop_vec_encode_case(&adj, case_bytes) != IKC_FOP_OK) exit(2);
        vb_bytes(&file, case_bytes, IKC_FOP_VEC_CASE_BYTES);
    }

    memset(&hdr, 0, sizeof(hdr));
    hdr.pack_id = pack_id;
    hdr.num_cases = num_cases;
    hdr.flags = flags;
    hdr.payload_bytes = (uint64_t)(file.len - IKC_FOP_VEC_HDR_BYTES);
    hdr.toc_offset = toc_offset;
    if (ikc_fop_vec_encode_hdr(&hdr, hdr_bytes) != IKC_FOP_OK) exit(3);
    memcpy(file.buf, hdr_bytes, IKC_FOP_VEC_HDR_BYTES);

    /* Self-check with freestanding parser */
    if (ikc_fop_vec_parse_hdr(file.buf, file.len, pack_id, &chk_hdr) != IKC_FOP_OK) {
        fprintf(stderr, "Self-check failed for %s\n", filename);
        exit(4);
    }
    for (i = 0u; i < num_cases; ++i) {
        ikc_fop_vec_case_t c_chk;
        if (ikc_fop_vec_get_case(file.buf, file.len, &chk_hdr, i, &c_chk) != IKC_FOP_OK) {
            fprintf(stderr, "Case %u self-check failed for %s\n", i, filename);
            exit(5);
        }
    }

    snprintf(path, sizeof(path), "%s/%s", out_dir, filename);
    fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "fopen failed: %s\n", path); exit(6); }
    if (fwrite(file.buf, 1u, file.len, fp) != file.len) exit(7);
    fclose(fp);
    vb_free(&file);
}

static void pack_k4(const uint8_t sc[8], const uint8_t mn[8], uint8_t out12[12]) {
    int j;
    memset(out12, 0, 12u);
    for (j = 0; j < 4; ++j) {
        out12[j] = (uint8_t)(sc[j] & 63u);
        out12[j + 4] = (uint8_t)(mn[j] & 63u);
    }
    for (j = 4; j < 8; ++j) {
        out12[j + 4] = (uint8_t)((sc[j] & 0x0Fu) | ((mn[j] & 0x0Fu) << 4));
        out12[j - 4] = (uint8_t)(out12[j - 4] | ((sc[j] >> 4) << 6));
        out12[j] = (uint8_t)(out12[j] | ((mn[j] >> 4) << 6));
    }
}

static void fill_q4k_blocks(uint64_t *rng, uint8_t *buf, size_t n_blocks) {
    size_t b, i;
    for (b = 0u; b < n_blocks; ++b) {
        uint8_t *blk = buf + b * IKC_FOP_Q4K_SUPERBLOCK_BYTES;
        uint8_t sc[8], mn[8];
        float d = (float)rng_u(rng, 0.002, 0.08);
        float dmin = (float)rng_u(rng, 0.0, 0.03);
        uint16_t hd = ikc_fop_f32_to_fp16_rne(d);
        uint16_t hm = ikc_fop_f32_to_fp16_rne(dmin);
        blk[0] = (uint8_t)(hd & 0xFFu); blk[1] = (uint8_t)(hd >> 8);
        blk[2] = (uint8_t)(hm & 0xFFu); blk[3] = (uint8_t)(hm >> 8);
        for (i = 0u; i < 8u; ++i) {
            sc[i] = (uint8_t)(rng_next(rng) % 64u);
            mn[i] = (uint8_t)(rng_next(rng) % 64u);
        }
        pack_k4(sc, mn, blk + 4u);
        for (i = 0u; i < 128u; ++i) blk[16u + i] = (uint8_t)(rng_next(rng) & 0xFFu);
    }
}

/* =========================================================================
 * Pack 4: gdn_v2.ikcvec
 * ========================================================================= */
static void emit_gdn(const char *out_dir) {
    uint64_t rng = 0x16D01001CAFE0004ULL;
    vec_builder_t body;
    ikc_fop_vec_case_t cases[5];
    size_t scratch_sz = 512u * 1024u;
    void *scratch = calloc(1u, scratch_sz);
    vb_init(&body, 512u * 1024u);
    memset(cases, 0, sizeof(cases));

    /* Case 0: Chunkwise WY vs sequential (grouped, odd seq_len=19, chunk=8) */
    {
        ikc_fop_gdn_params_t p;
        size_t qn, vn, gn, sn, i;
        double *q, *k, *v, *g, *b, *s0, *s_seq, *s_wy, *o_seq, *o_wy;
        ikc_fop_cmp_metrics_t cm;
        memset(&p, 0, sizeof(p));
        p.seq_len = 19u; p.num_k_heads = 2u; p.num_v_heads = 4u;
        p.head_dim_k = 16u; p.head_dim_v = 16u; p.conv_kernel = 0u;
        p.chunk_size = 8u; p.eps = 1.0e-6; p.v_head_tiled = 0u;
        p.use_raw_gates = 1u; p.apply_q_scale = 1u;
        qn = (size_t)p.seq_len * p.num_k_heads * p.head_dim_k;
        vn = (size_t)p.seq_len * p.num_v_heads * p.head_dim_v;
        gn = (size_t)p.seq_len * p.num_v_heads;
        sn = (size_t)p.num_v_heads * p.head_dim_k * p.head_dim_v;
        q = (double *)calloc(qn, 8u); k = (double *)calloc(qn, 8u);
        v = (double *)calloc(vn, 8u); g = (double *)calloc(gn, 8u);
        b = (double *)calloc(gn, 8u); s0 = (double *)calloc(sn, 8u);
        s_seq = (double *)calloc(sn, 8u); s_wy = (double *)calloc(sn, 8u);
        o_seq = (double *)calloc(vn, 8u); o_wy = (double *)calloc(vn, 8u);
        for (i = 0u; i < qn; ++i) { q[i] = rng_u(&rng, -1.0, 1.0); k[i] = rng_u(&rng, -1.0, 1.0); }
        for (i = 0u; i < vn; ++i) v[i] = rng_u(&rng, -1.0, 1.0);
        for (i = 0u; i < gn; ++i) { g[i] = rng_u(&rng, -0.45, -0.02); b[i] = rng_u(&rng, -1.5, 1.5); }
        for (i = 0u; i < sn; ++i) s0[i] = rng_u(&rng, -0.25, 0.25);
        memcpy(s_seq, s0, sn * 8u); memcpy(s_wy, s0, sn * 8u);
        if (ikc_fop_gdn_sequential_f64(&p, q, k, v, g, b, s_seq, o_seq) != IKC_FOP_OK) exit(10);
        if (ikc_fop_gdn_chunk_wy_f64(&p, q, k, v, g, b, s_wy, o_wy, scratch, scratch_sz) != IKC_FOP_OK) exit(11);
        if (ikc_fop_compare_f64_vs_f64(o_seq, o_wy, vn, 1.0e-12, 1.0e-12, &cm) != IKC_FOP_OK) exit(12);
        if (ikc_fop_compare_f64_vs_f64(s_seq, s_wy, sn, 1.0e-12, 1.0e-12, &cm) != IKC_FOP_OK) exit(13);

        vb_pad8(&body);
        cases[0].case_id = 0u; cases[0].op = IKC_FOP_OP_GDN_CHUNK_WY;
        cases[0].expected_status = IKC_FOP_OK;
        cases[0].shape_flags = IKC_FOP_CASE_FLAG_ODD_SHAPE | IKC_FOP_CASE_FLAG_NO_FMA;
        cases[0].desc_offset = (uint64_t)body.len;
        vb_u32(&body, p.seq_len); vb_u32(&body, p.num_k_heads); vb_u32(&body, p.num_v_heads);
        vb_u32(&body, p.head_dim_k); vb_u32(&body, p.head_dim_v); vb_u32(&body, p.chunk_size);
        vb_u32(&body, (uint32_t)p.v_head_tiled); vb_u32(&body, (uint32_t)p.use_raw_gates);
        vb_u32(&body, (uint32_t)p.apply_q_scale); vb_u32(&body, 0u); vb_f64(&body, p.eps);
        vb_pad8(&body);
        cases[0].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, q, qn); vb_f64_arr(&body, k, qn); vb_f64_arr(&body, v, vn);
        vb_f64_arr(&body, g, gn); vb_f64_arr(&body, b, gn); vb_f64_arr(&body, s0, sn);
        cases[0].input_bytes = (uint64_t)body.len - cases[0].input_offset;
        vb_pad8(&body);
        cases[0].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, o_seq, vn); vb_f64_arr(&body, s_seq, sn);
        cases[0].golden_f64_bytes = (uint64_t)body.len - cases[0].golden_f64_offset;
        free(q); free(k); free(v); free(g); free(b); free(s0);
        free(s_seq); free(s_wy); free(o_seq); free(o_wy);
    }

    /* Case 1: Tiled 128-block V-head sparse impulse (seq=7, Hk=2, Hv=4, Dk=8, Dv=128) */
    {
        ikc_fop_gdn_params_t p;
        size_t qn, vn, gn, sn, i;
        double *q, *k, *v, *g, *b, *s0, *s_tiled, *o_tiled;
        memset(&p, 0, sizeof(p));
        p.seq_len = 7u; p.num_k_heads = 2u; p.num_v_heads = 4u;
        p.head_dim_k = 8u; p.head_dim_v = 128u; p.conv_kernel = 0u;
        p.chunk_size = 4u; p.eps = 1.0e-6; p.v_head_tiled = 1u;
        p.use_raw_gates = 1u; p.apply_q_scale = 1u;
        qn = (size_t)p.seq_len * p.num_k_heads * p.head_dim_k;
        vn = (size_t)p.seq_len * p.num_v_heads * p.head_dim_v;
        gn = (size_t)p.seq_len * p.num_v_heads;
        sn = (size_t)p.num_v_heads * p.head_dim_k * p.head_dim_v;
        q = (double *)calloc(qn, 8u); k = (double *)calloc(qn, 8u);
        v = (double *)calloc(vn, 8u); g = (double *)calloc(gn, 8u);
        b = (double *)calloc(gn, 8u); s0 = (double *)calloc(sn, 8u);
        s_tiled = (double *)calloc(sn, 8u); o_tiled = (double *)calloc(vn, 8u);
        /* Distinct K/Q alignment per head hk=0 vs hk=1 so wrong V-head permute explodes:
         *   hk=0: aligned q=e0, k=e0 (output accumulates non-zero)
         *   hk=1: orthogonal q=e1, k=e2 (output stays exactly 0.0) */
        for (i = 0u; i < p.seq_len; ++i) {
            q[(i * 2u + 0u) * 8u + 0u] = 1.0;
            k[(i * 2u + 0u) * 8u + 0u] = 1.0;
            q[(i * 2u + 1u) * 8u + 1u] = 1.0;
            k[(i * 2u + 1u) * 8u + 2u] = 1.0;
            v[(i * 4u + 1u) * 128u + 17u] = 2.0;  /* tiled hv=1 -> hk=1 (0); grouped -> hk=0 (!=0)! */
            v[(i * 4u + 2u) * 128u + 63u] = -3.0; /* tiled hv=2 -> hk=0 (!=0); grouped -> hk=1 (0)! */
            v[(i * 4u + 0u) * 128u + 5u]  = 1.0;
            v[(i * 4u + 3u) * 128u + 127u] = 1.5;
        }
        for (i = 0u; i < gn; ++i) { g[i] = -0.1; b[i] = 1.0; }
        memcpy(s_tiled, s0, sn * 8u);
        if (ikc_fop_gdn_sequential_f64(&p, q, k, v, g, b, s_tiled, o_tiled) != IKC_FOP_OK) exit(14);

        vb_pad8(&body);
        cases[1].case_id = 1u; cases[1].op = IKC_FOP_OP_GDN_CHUNK_WY;
        cases[1].expected_status = IKC_FOP_OK;
        cases[1].shape_flags = IKC_FOP_CASE_FLAG_SPARSE_EXACT | IKC_FOP_CASE_FLAG_ODD_SHAPE | IKC_FOP_CASE_FLAG_NO_FMA;
        cases[1].desc_offset = (uint64_t)body.len;
        vb_u32(&body, p.seq_len); vb_u32(&body, p.num_k_heads); vb_u32(&body, p.num_v_heads);
        vb_u32(&body, p.head_dim_k); vb_u32(&body, p.head_dim_v); vb_u32(&body, p.chunk_size);
        vb_u32(&body, (uint32_t)p.v_head_tiled); vb_u32(&body, (uint32_t)p.use_raw_gates);
        vb_u32(&body, (uint32_t)p.apply_q_scale); vb_u32(&body, 0u); vb_f64(&body, p.eps);
        vb_pad8(&body);
        cases[1].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, q, qn); vb_f64_arr(&body, k, qn); vb_f64_arr(&body, v, vn);
        vb_f64_arr(&body, g, gn); vb_f64_arr(&body, b, gn); vb_f64_arr(&body, s0, sn);
        cases[1].input_bytes = (uint64_t)body.len - cases[1].input_offset;
        vb_pad8(&body);
        cases[1].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, o_tiled, vn); vb_f64_arr(&body, s_tiled, sn);
        cases[1].golden_f64_bytes = (uint64_t)body.len - cases[1].golden_f64_offset;

        /* Case 3 (NEG_CONTROL): same Case 1 bytes, wrong v_head_tiled=0 must fail tolerance */
        cases[3].case_id = 3u; cases[3].op = IKC_FOP_OP_GDN_VHEAD_PERMUTE;
        cases[3].expected_status = IKC_FOP_ERR_TOLERANCE;
        cases[3].shape_flags = IKC_FOP_CASE_FLAG_NEG_CONTROL | IKC_FOP_CASE_FLAG_SPARSE_EXACT;
        cases[3].desc_offset = cases[1].desc_offset;
        cases[3].input_offset = cases[1].input_offset;
        cases[3].input_bytes = cases[1].input_bytes;
        cases[3].golden_f64_offset = cases[1].golden_f64_offset;
        cases[3].golden_f64_bytes = cases[1].golden_f64_bytes;

        free(q); free(k); free(v); free(g); free(b); free(s0); free(s_tiled); free(o_tiled);
    }

    /* Case 2: Standalone GGUF 128-block V-head permute grouped -> tiled */
    {
        const uint32_t hk = 2u, hv = 4u, blk = 128u;
        size_t n = (size_t)hv * blk, i;
        double *in_buf = (double *)calloc(n, 8u);
        double *out_buf = (double *)calloc(n, 8u);
        for (i = 0u; i < n; ++i) in_buf[i] = (double)(i + 1u);
        if (ikc_fop_gdn_permute_v_heads_f64(hk, hv, blk, 1u, 1u, in_buf, out_buf) != IKC_FOP_OK) exit(15);
        vb_pad8(&body);
        cases[2].case_id = 2u; cases[2].op = IKC_FOP_OP_GDN_VHEAD_PERMUTE;
        cases[2].expected_status = IKC_FOP_OK;
        cases[2].shape_flags = IKC_FOP_CASE_FLAG_SPARSE_EXACT;
        cases[2].desc_offset = (uint64_t)body.len;
        vb_u32(&body, hk); vb_u32(&body, hv); vb_u32(&body, blk); vb_u32(&body, 1u);
        vb_pad8(&body);
        cases[2].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, in_buf, n);
        cases[2].input_bytes = (uint64_t)body.len - cases[2].input_offset;
        vb_pad8(&body);
        cases[2].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, out_buf, n);
        cases[2].golden_f64_bytes = (uint64_t)body.len - cases[2].golden_f64_offset;
        free(in_buf); free(out_buf);
    }

    /* Case 4: 7-node speculative tree verify + conv1d-4 + exact rollback */
    {
        ikc_fop_gdn_params_t p;
        const uint32_t tn = 7u, alen = 3u;
        const int32_t parents[7] = { -1, 0, 1, 2, 0, 4, 5 };
        const uint32_t accept[3] = { 0u, 1u, 2u };
        size_t qn, vn, gn, sn, vch, cw_n, cs_n, i;
        double *q, *k, *v, *g, *b, *cw, *cb, *cs0, *cs_fin, *s0, *s_fin, *o_all;
        memset(&p, 0, sizeof(p));
        p.seq_len = 1u; p.num_k_heads = 2u; p.num_v_heads = 4u;
        p.head_dim_k = 8u; p.head_dim_v = 8u; p.conv_kernel = 4u;
        p.chunk_size = 1u; p.eps = 1.0e-6; p.v_head_tiled = 1u;
        p.use_raw_gates = 1u; p.apply_q_scale = 1u;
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
        cs_fin = (double *)calloc(cs_n, 8u); s0 = (double *)calloc(sn, 8u);
        s_fin = (double *)calloc(sn, 8u); o_all = (double *)calloc(vn, 8u);
        for (i = 0u; i < qn; ++i) { q[i] = rng_u(&rng, -1.0, 1.0); k[i] = rng_u(&rng, -1.0, 1.0); }
        for (i = 0u; i < vn; ++i) v[i] = rng_u(&rng, -1.0, 1.0);
        for (i = 0u; i < gn; ++i) { g[i] = rng_u(&rng, -0.4, -0.01); b[i] = rng_u(&rng, -1.0, 1.0); }
        for (i = 0u; i < cw_n; ++i) cw[i] = rng_u(&rng, -0.5, 0.5);
        for (i = 0u; i < vch; ++i) cb[i] = rng_u(&rng, -0.2, 0.2);
        for (i = 0u; i < cs_n; ++i) cs0[i] = rng_u(&rng, -0.5, 0.5);
        for (i = 0u; i < sn; ++i) s0[i] = rng_u(&rng, -0.2, 0.2);
        memcpy(cs_fin, cs0, cs_n * 8u);
        memcpy(s_fin, s0, sn * 8u);
        if (ikc_fop_gdn_tree_verify_rollback_f64(&p, tn, parents, accept, alen,
                q, k, v, g, b, cw, cb, cs_fin, s_fin, o_all, scratch, scratch_sz) != IKC_FOP_OK) {
            exit(16);
        }
        vb_pad8(&body);
        cases[4].case_id = 4u; cases[4].op = IKC_FOP_OP_GDN_TREE_VERIFY;
        cases[4].expected_status = IKC_FOP_OK;
        cases[4].shape_flags = IKC_FOP_CASE_FLAG_ODD_SHAPE | IKC_FOP_CASE_FLAG_NO_FMA;
        cases[4].desc_offset = (uint64_t)body.len;
        vb_u32(&body, tn); vb_u32(&body, alen); vb_u32(&body, p.num_k_heads);
        vb_u32(&body, p.num_v_heads); vb_u32(&body, p.head_dim_k); vb_u32(&body, p.head_dim_v);
        vb_u32(&body, p.conv_kernel); vb_u32(&body, (uint32_t)p.v_head_tiled);
        vb_f64(&body, p.eps); vb_i32_arr(&body, parents, tn); vb_u32_arr(&body, accept, alen);
        vb_pad8(&body);
        cases[4].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, q, qn); vb_f64_arr(&body, k, qn); vb_f64_arr(&body, v, vn);
        vb_f64_arr(&body, g, gn); vb_f64_arr(&body, b, gn);
        vb_f64_arr(&body, cw, cw_n); vb_f64_arr(&body, cb, vch);
        vb_f64_arr(&body, cs0, cs_n); vb_f64_arr(&body, s0, sn);
        cases[4].input_bytes = (uint64_t)body.len - cases[4].input_offset;
        vb_pad8(&body);
        cases[4].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, o_all, vn); vb_f64_arr(&body, cs_fin, cs_n); vb_f64_arr(&body, s_fin, sn);
        cases[4].golden_f64_bytes = (uint64_t)body.len - cases[4].golden_f64_offset;
        free(q); free(k); free(v); free(g); free(b); free(cw); free(cb);
        free(cs0); free(cs_fin); free(s0); free(s_fin); free(o_all);
    }

    write_pack_file(out_dir, "gdn_v2.ikcvec", IKC_FOP_PACK_GDN,
                    IKC_FOP_VEC_FLAG_HAS_SPARSE_INT | IKC_FOP_VEC_FLAG_HAS_NEG_CONTROL,
                    cases, 5u, &body);
    vb_free(&body);
    free(scratch);
}

/* =========================================================================
 * Pack 7: mla_v2.ikcvec
 * ========================================================================= */
static void emit_mla(const char *out_dir) {
    uint64_t rng = 0x16D01002CAFE0007ULL;
    vec_builder_t body;
    ikc_fop_vec_case_t cases[5];
    size_t scratch_sz = 128u * 1024u;
    void *scratch = calloc(1u, scratch_sz);
    vb_init(&body, 256u * 1024u);
    memset(cases, 0, sizeof(cases));

    /* Case 0: Absorbed vs materialized MLA equivalence */
    {
        ikc_fop_mla_params_t p = { 4u, 32u, 16u, 8u, 16u, 17u, 0.0 };
        size_t qn_n = (size_t)p.num_heads * p.qk_nope_dim;
        size_t qr_n = (size_t)p.num_heads * p.qk_rope_dim;
        size_t ck_n = (size_t)p.seq_len * p.kv_lora_rank;
        size_t kp_n = (size_t)p.seq_len * p.qk_rope_dim;
        size_t uk_n = (size_t)p.num_heads * p.qk_nope_dim * p.kv_lora_rank;
        size_t uv_n = (size_t)p.num_heads * p.v_head_dim * p.kv_lora_rank;
        size_t on = (size_t)p.num_heads * p.v_head_dim;
        double *qn = (double *)calloc(qn_n, 8u), *qr = (double *)calloc(qr_n, 8u);
        double *ck = (double *)calloc(ck_n, 8u), *kp = (double *)calloc(kp_n, 8u);
        double *uk = (double *)calloc(uk_n, 8u), *uv = (double *)calloc(uv_n, 8u);
        double *om = (double *)calloc(on, 8u), *oa = (double *)calloc(on, 8u);
        size_t i;
        ikc_fop_cmp_metrics_t cm;
        for (i = 0u; i < qn_n; ++i) qn[i] = rng_u(&rng, -0.8, 0.8);
        for (i = 0u; i < qr_n; ++i) qr[i] = rng_u(&rng, -0.8, 0.8);
        for (i = 0u; i < ck_n; ++i) ck[i] = rng_u(&rng, -0.8, 0.8);
        for (i = 0u; i < kp_n; ++i) kp[i] = rng_u(&rng, -0.8, 0.8);
        for (i = 0u; i < uk_n; ++i) uk[i] = rng_u(&rng, -0.35, 0.35);
        for (i = 0u; i < uv_n; ++i) uv[i] = rng_u(&rng, -0.35, 0.35);
        if (ikc_fop_mla_materialized_f64(&p, qn, qr, ck, kp, uk, uv, om, scratch, scratch_sz) != IKC_FOP_OK) exit(20);
        if (ikc_fop_mla_absorbed_f64(&p, qn, qr, ck, kp, uk, uv, oa, scratch, scratch_sz) != IKC_FOP_OK) exit(21);
        if (ikc_fop_compare_f64_vs_f64(om, oa, on, 1.0e-12, 1.0e-12, &cm) != IKC_FOP_OK) exit(22);

        vb_pad8(&body);
        cases[0].case_id = 0u; cases[0].op = IKC_FOP_OP_MLA_ABSORB_MAT;
        cases[0].expected_status = IKC_FOP_OK;
        cases[0].shape_flags = IKC_FOP_CASE_FLAG_ODD_SHAPE | IKC_FOP_CASE_FLAG_NO_FMA;
        cases[0].desc_offset = (uint64_t)body.len;
        vb_u32(&body, p.num_heads); vb_u32(&body, p.kv_lora_rank);
        vb_u32(&body, p.qk_nope_dim); vb_u32(&body, p.qk_rope_dim);
        vb_u32(&body, p.v_head_dim); vb_u32(&body, p.seq_len); vb_f64(&body, p.scale);
        vb_pad8(&body);
        cases[0].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, qn, qn_n); vb_f64_arr(&body, qr, qr_n);
        vb_f64_arr(&body, ck, ck_n); vb_f64_arr(&body, kp, kp_n);
        vb_f64_arr(&body, uk, uk_n); vb_f64_arr(&body, uv, uv_n);
        cases[0].input_bytes = (uint64_t)body.len - cases[0].input_offset;
        vb_pad8(&body);
        cases[0].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, om, on);
        cases[0].golden_f64_bytes = (uint64_t)body.len - cases[0].golden_f64_offset;
        free(qn); free(qr); free(ck); free(kp); free(uk); free(uv); free(om); free(oa);
    }

    /* Case 1: Block-4 top-512 sparse selector on 561 tokens (141 blocks, tail partial + ties) */
    {
        const uint32_t nt = 561u;
        const uint32_t topk = IKC_FOP_MLA_TOP_TOKENS_512;
        double scores[561];
        double blk_scores[141];
        uint32_t nblk = 0u, sel_cnt = 0u;
        uint32_t sel_idx[128];
        uint32_t i;
        for (i = 0u; i < nt; ++i) scores[i] = rng_u(&rng, -5.0, 5.0);
        /* Inject exact tie at high score across blocks 10, 42, 139 */
        scores[40u + 1u] = 9.5;
        scores[168u + 3u] = 9.5;
        scores[556u + 0u] = 9.5;
        /* Inject partial tail block 140 (token 560) winning #1 */
        scores[560u] = 10.25;
        if (ikc_fop_mla_score_blocks4_f64(scores, nt, blk_scores, 141u, &nblk) != IKC_FOP_OK || nblk != 141u) exit(23);
        if (ikc_fop_mla_select_block4_topk(blk_scores, nblk, topk, sel_idx, &sel_cnt) != IKC_FOP_OK || sel_cnt != 128u) exit(24);
        vb_pad8(&body);
        cases[1].case_id = 1u; cases[1].op = IKC_FOP_OP_MLA_BLOCK4_TOPK;
        cases[1].expected_status = IKC_FOP_OK;
        cases[1].shape_flags = IKC_FOP_CASE_FLAG_ODD_SHAPE | IKC_FOP_CASE_FLAG_SPARSE_EXACT;
        cases[1].desc_offset = (uint64_t)body.len;
        vb_u32(&body, nt); vb_u32(&body, nblk); vb_u32(&body, topk); vb_u32(&body, sel_cnt);
        vb_pad8(&body);
        cases[1].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, scores, nt);
        cases[1].input_bytes = (uint64_t)body.len - cases[1].input_offset;
        vb_pad8(&body);
        cases[1].golden_f64_offset = (uint64_t)body.len;
        vb_u32_arr(&body, sel_idx, sel_cnt);
        cases[1].golden_f64_bytes = (uint64_t)body.len - cases[1].golden_f64_offset;
    }

    /* Cases 2, 3 (unmasked poison NEG), 4 (OOB page table NEG) */
    {
        ikc_fop_mla_paged_params_t pp;
        const int32_t pt_ok[3]  = { 2, 0, 3 };
        const int32_t pt_oob[3] = { 2, 99, 3 };
        size_t qn_n, qr_n, uk_n, uv_n, pc_n, pk_n, on, i;
        double *qn, *qr, *uk, *uv, *out_ok;
        float *pc, *pk;
        memset(&pp, 0, sizeof(pp));
        pp.base.num_heads = 2u; pp.base.kv_lora_rank = 16u; pp.base.qk_nope_dim = 8u;
        pp.base.qk_rope_dim = 8u; pp.base.v_head_dim = 8u; pp.base.seq_len = 19u;
        pp.base.scale = 0.0;
        pp.page_size = 8u; pp.num_logical_pages = 3u; pp.num_phys_pages = 4u;
        pp.enforce_tail_mask = 1u;

        qn_n = (size_t)pp.base.num_heads * pp.base.qk_nope_dim;
        qr_n = (size_t)pp.base.num_heads * pp.base.qk_rope_dim;
        uk_n = (size_t)pp.base.num_heads * pp.base.qk_nope_dim * pp.base.kv_lora_rank;
        uv_n = (size_t)pp.base.num_heads * pp.base.v_head_dim * pp.base.kv_lora_rank;
        pc_n = (size_t)pp.num_phys_pages * pp.page_size * pp.base.kv_lora_rank;
        pk_n = (size_t)pp.num_phys_pages * pp.page_size * pp.base.qk_rope_dim;
        on   = (size_t)pp.base.num_heads * pp.base.v_head_dim;

        qn = (double *)calloc(qn_n, 8u); qr = (double *)calloc(qr_n, 8u);
        uk = (double *)calloc(uk_n, 8u); uv = (double *)calloc(uv_n, 8u);
        pc = (float *)calloc(pc_n, 4u);  pk = (float *)calloc(pk_n, 4u);
        out_ok = (double *)calloc(on, 8u);
        for (i = 0u; i < qn_n; ++i) qn[i] = rng_u(&rng, -0.7, 0.7);
        for (i = 0u; i < qr_n; ++i) qr[i] = rng_u(&rng, -0.7, 0.7);
        for (i = 0u; i < uk_n; ++i) uk[i] = rng_u(&rng, -0.4, 0.4);
        for (i = 0u; i < uv_n; ++i) uv[i] = rng_u(&rng, -0.4, 0.4);
        for (i = 0u; i < pc_n; ++i) pc[i] = (float)rng_u(&rng, -0.7, 0.7);
        for (i = 0u; i < pk_n; ++i) pk[i] = (float)rng_u(&rng, -0.7, 0.7);
        if (ikc_fop_mla_poison_tail_pages_f32(pc, pk, &pp, pt_ok, IKC_FOP_POISON_U32) != IKC_FOP_OK) exit(25);
        if (ikc_fop_mla_paged_absorbed_f64(&pp, qn, qr, pc, pk, pt_ok, uk, uv, out_ok, scratch, scratch_sz) != IKC_FOP_OK) exit(26);

        vb_pad8(&body);
        cases[2].case_id = 2u; cases[2].op = IKC_FOP_OP_MLA_PAGED_GUARD;
        cases[2].expected_status = IKC_FOP_OK;
        cases[2].shape_flags = IKC_FOP_CASE_FLAG_NAN_PADDING | IKC_FOP_CASE_FLAG_ODD_SHAPE;
        cases[2].desc_offset = (uint64_t)body.len;
        vb_u32(&body, pp.base.num_heads); vb_u32(&body, pp.base.kv_lora_rank);
        vb_u32(&body, pp.base.qk_nope_dim); vb_u32(&body, pp.base.qk_rope_dim);
        vb_u32(&body, pp.base.v_head_dim); vb_u32(&body, pp.base.seq_len);
        vb_u32(&body, pp.page_size); vb_u32(&body, pp.num_logical_pages);
        vb_u32(&body, pp.num_phys_pages); vb_u32(&body, 1u);
        vb_i32_arr(&body, pt_ok, 3u);
        vb_pad8(&body);
        cases[2].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, qn, qn_n); vb_f64_arr(&body, qr, qr_n);
        vb_f32_arr(&body, pc, pc_n); vb_f32_arr(&body, pk, pk_n);
        vb_f64_arr(&body, uk, uk_n); vb_f64_arr(&body, uv, uv_n);
        cases[2].input_bytes = (uint64_t)body.len - cases[2].input_offset;
        vb_pad8(&body);
        cases[2].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, out_ok, on);
        cases[2].golden_f64_bytes = (uint64_t)body.len - cases[2].golden_f64_offset;

        /* Case 3: enforce_tail_mask=0 NEG_CONTROL */
        vb_pad8(&body);
        cases[3].case_id = 3u; cases[3].op = IKC_FOP_OP_MLA_PAGED_GUARD;
        cases[3].expected_status = IKC_FOP_ERR_POISON_LEAK;
        cases[3].shape_flags = IKC_FOP_CASE_FLAG_NEG_CONTROL | IKC_FOP_CASE_FLAG_NAN_PADDING;
        cases[3].desc_offset = (uint64_t)body.len;
        vb_u32(&body, pp.base.num_heads); vb_u32(&body, pp.base.kv_lora_rank);
        vb_u32(&body, pp.base.qk_nope_dim); vb_u32(&body, pp.base.qk_rope_dim);
        vb_u32(&body, pp.base.v_head_dim); vb_u32(&body, pp.base.seq_len);
        vb_u32(&body, pp.page_size); vb_u32(&body, pp.num_logical_pages);
        vb_u32(&body, pp.num_phys_pages); vb_u32(&body, 0u);
        vb_i32_arr(&body, pt_ok, 3u);
        cases[3].input_offset = cases[2].input_offset;
        cases[3].input_bytes = cases[2].input_bytes;
        cases[3].golden_f64_offset = cases[2].golden_f64_offset;
        cases[3].golden_f64_bytes = 0u;

        /* Case 4: OOB page_table NEG_CONTROL */
        vb_pad8(&body);
        cases[4].case_id = 4u; cases[4].op = IKC_FOP_OP_MLA_PAGED_GUARD;
        cases[4].expected_status = IKC_FOP_ERR_OOB_INDEX;
        cases[4].shape_flags = IKC_FOP_CASE_FLAG_NEG_CONTROL;
        cases[4].desc_offset = (uint64_t)body.len;
        vb_u32(&body, pp.base.num_heads); vb_u32(&body, pp.base.kv_lora_rank);
        vb_u32(&body, pp.base.qk_nope_dim); vb_u32(&body, pp.base.qk_rope_dim);
        vb_u32(&body, pp.base.v_head_dim); vb_u32(&body, pp.base.seq_len);
        vb_u32(&body, pp.page_size); vb_u32(&body, pp.num_logical_pages);
        vb_u32(&body, pp.num_phys_pages); vb_u32(&body, 1u);
        vb_i32_arr(&body, pt_oob, 3u);
        cases[4].input_offset = cases[2].input_offset;
        cases[4].input_bytes = cases[2].input_bytes;
        cases[4].golden_f64_offset = cases[2].golden_f64_offset;
        cases[4].golden_f64_bytes = 0u;

        free(qn); free(qr); free(uk); free(uv); free(pc); free(pk); free(out_ok);
    }

    write_pack_file(out_dir, "mla_v2.ikcvec", IKC_FOP_PACK_MLA,
                    IKC_FOP_VEC_FLAG_HAS_SPARSE_INT | IKC_FOP_VEC_FLAG_HAS_NEG_CONTROL,
                    cases, 5u, &body);
    vb_free(&body);
    free(scratch);
}

/* =========================================================================
 * Pack 5: gemma4_swa_ple_v2.ikcvec
 * ========================================================================= */
static void emit_gemma4_ckpt_case(uint64_t *rng, vec_builder_t *body,
                                  ikc_fop_vec_case_t *c_out, uint32_t cid,
                                  uint32_t head_dim, uint8_t is_swa,
                                  uint32_t swa_window, uint32_t kv_cap,
                                  double rope_partial, uint32_t t1, uint32_t t2) {
    ikc_fop_gemma4_attn_params_t p;
    const uint32_t nqh = 2u, nkvh = 1u;
    uint32_t total_t = t1 + t2;
    size_t kv_buf_n = (size_t)kv_cap * nkvh * head_dim;
    size_t k_tok_n = (size_t)total_t * nkvh * head_dim;
    size_t q_tok_n = (size_t)t2 * nqh * head_dim;
    double *kb1 = (double *)calloc(kv_buf_n, 8u), *vb1 = (double *)calloc(kv_buf_n, 8u);
    int32_t *pb1 = (int32_t *)calloc(kv_cap, 4u);
    double *ks = (double *)calloc(kv_buf_n, 8u), *vs = (double *)calloc(kv_buf_n, 8u);
    int32_t *ps = (int32_t *)calloc(kv_cap, 4u);
    double *kb2 = (double *)calloc(kv_buf_n, 8u), *vb2 = (double *)calloc(kv_buf_n, 8u);
    int32_t *pb2 = (int32_t *)calloc(kv_cap, 4u);
    double *k_all = (double *)calloc(k_tok_n, 8u), *v_all = (double *)calloc(k_tok_n, 8u);
    double *q_t2 = (double *)calloc(q_tok_n, 8u), *out_t2 = (double *)calloc(q_tok_n, 8u);
    ikc_fop_gemma4_kv_cache_t c1, c2;
    ikc_fop_gemma4_ckpt_t ckpt;
    uint32_t t;
    size_t i;

    memset(&p, 0, sizeof(p));
    p.layer_idx = is_swa ? 0u : 1u;
    p.shared_kv_src_layer = IKC_FOP_GEMMA4_UNSHARED;
    p.num_q_heads = nqh; p.num_kv_heads = nkvh; p.head_dim = head_dim;
    p.swa_window = swa_window; p.kv_capacity = kv_cap; p.attn_scale = 0.0;
    p.rope_theta = is_swa ? 10000.0 : 1000000.0;
    p.rope_partial_factor = rope_partial; p.is_swa = is_swa; p.apply_rope = 1u;

    for (i = 0u; i < k_tok_n; ++i) { k_all[i] = rng_u(rng, -0.5, 0.5); v_all[i] = rng_u(rng, -0.5, 0.5); }
    for (i = 0u; i < q_tok_n; ++i) q_t2[i] = rng_u(rng, -0.5, 0.5);

    if (ikc_fop_gemma4_cache_init(&p, kb1, vb1, pb1, kv_buf_n, kv_cap, &c1) != IKC_FOP_OK) exit(30);
    for (t = 0u; t < t1; ++t) {
        if (ikc_fop_gemma4_cache_append_f64(&p, &c1, k_all + (size_t)t * head_dim,
                                            v_all + (size_t)t * head_dim, (int32_t)t) != IKC_FOP_OK) exit(31);
    }
    if (ikc_fop_gemma4_ckpt_save(&c1, ks, vs, ps, kv_buf_n, kv_cap, &ckpt) != IKC_FOP_OK) exit(32);
    if (ikc_fop_gemma4_cache_init(&p, kb2, vb2, pb2, kv_buf_n, kv_cap, &c2) != IKC_FOP_OK) exit(33);
    if (ikc_fop_gemma4_ckpt_restore(&p, &ckpt, &c2) != IKC_FOP_OK) exit(34);
    for (t = 0u; t < t2; ++t) {
        uint32_t pos = t1 + t;
        if (ikc_fop_gemma4_cache_append_f64(&p, &c2, k_all + (size_t)pos * head_dim,
                                            v_all + (size_t)pos * head_dim, (int32_t)pos) != IKC_FOP_OK) exit(35);
        if (ikc_fop_gemma4_attend_token_f64(&p, &c2, q_t2 + (size_t)t * nqh * head_dim,
                                            (int32_t)pos, out_t2 + (size_t)t * nqh * head_dim) != IKC_FOP_OK) exit(36);
    }

    vb_pad8(body);
    memset(c_out, 0, sizeof(*c_out));
    c_out->case_id = cid; c_out->op = IKC_FOP_OP_GEMMA4_CKPT;
    c_out->expected_status = IKC_FOP_OK;
    c_out->shape_flags = IKC_FOP_CASE_FLAG_NO_FMA;
    c_out->desc_offset = (uint64_t)body->len;
    vb_u32(body, p.layer_idx); vb_u32(body, nqh); vb_u32(body, nkvh);
    vb_u32(body, head_dim); vb_u32(body, swa_window); vb_u32(body, kv_cap);
    vb_u32(body, (uint32_t)is_swa); vb_u32(body, t1); vb_u32(body, t2); vb_u32(body, 0u);
    vb_f64(body, p.rope_theta); vb_f64(body, p.rope_partial_factor);
    vb_pad8(body);
    c_out->input_offset = (uint64_t)body->len;
    vb_f64_arr(body, k_all, k_tok_n); vb_f64_arr(body, v_all, k_tok_n); vb_f64_arr(body, q_t2, q_tok_n);
    c_out->input_bytes = (uint64_t)body->len - c_out->input_offset;
    vb_pad8(body);
    c_out->golden_f64_offset = (uint64_t)body->len;
    vb_f64_arr(body, out_t2, q_tok_n);
    c_out->golden_f64_bytes = (uint64_t)body->len - c_out->golden_f64_offset;

    free(kb1); free(vb1); free(pb1); free(ks); free(vs); free(ps);
    free(kb2); free(vb2); free(pb2); free(k_all); free(v_all); free(q_t2); free(out_t2);
}

static void emit_gemma4(const char *out_dir) {
    uint64_t rng = 0x16D01003CAFE0005ULL;
    vec_builder_t body;
    ikc_fop_vec_case_t cases[5];
    vb_init(&body, 512u * 1024u);
    memset(cases, 0, sizeof(cases));

    /* Case 0: SWA head_dim=256 wrap-around checkpoint/restore */
    emit_gemma4_ckpt_case(&rng, &body, &cases[0], 0u, 256u, 1u, 12u, 12u, 1.0, 19u, 5u);
    /* Case 1: Global head_dim=512 proportional RoPE checkpoint/restore */
    emit_gemma4_ckpt_case(&rng, &body, &cases[1], 1u, 512u, 0u, 0u, 32u, 0.25, 10u, 4u);

    /* Case 2: NEG_CONTROL head_dim=512 ckpt -> head_dim=256 SWA restore */
    vb_pad8(&body);
    cases[2].case_id = 2u; cases[2].op = IKC_FOP_OP_GEMMA4_CKPT;
    cases[2].expected_status = IKC_FOP_ERR_CKPT_MISMATCH;
    cases[2].shape_flags = IKC_FOP_CASE_FLAG_NEG_CONTROL;
    cases[2].desc_offset = cases[1].desc_offset;
    cases[2].input_offset = cases[1].input_offset;
    cases[2].input_bytes = 0u;
    cases[2].golden_f64_offset = cases[1].golden_f64_offset;
    cases[2].golden_f64_bytes = 0u;

    /* Cases 3 & 4: PLE 1/sqrt(d) gating (residual=1 host_mapped=0, residual=0 host_mapped=1) */
    {
        uint32_t ci;
        for (ci = 0u; ci < 2u; ++ci) {
            ikc_fop_gemma4_ple_params_t pp;
            uint32_t hdim = (ci == 0u) ? 32u : 48u;
            uint32_t pdim = (ci == 0u) ? 32u : 24u;
            double *hin = (double *)calloc(hdim, 8u);
            double *pemb = (double *)calloc(pdim, 8u);
            double *pw = (double *)calloc((size_t)pdim * hdim, 8u);
            double *rw = (double *)calloc(pdim, 8u);
            double *out = (double *)calloc(pdim, 8u);
            double *scr = (double *)calloc(pdim, 8u);
            size_t i;
            memset(&pp, 0, sizeof(pp));
            pp.hidden_dim = hdim; pp.ple_dim = pdim; pp.rms_eps = 1.0e-6;
            pp.include_hidden_residual = (uint8_t)((ci == 0u) ? 1u : 0u);
            pp.is_ple_host_mapped = (uint8_t)((ci == 0u) ? 0u : 1u);
            for (i = 0u; i < hdim; ++i) hin[i] = rng_u(&rng, -1.0, 1.0);
            for (i = 0u; i < pdim; ++i) { pemb[i] = rng_u(&rng, -1.0, 1.0); rw[i] = rng_u(&rng, 0.5, 1.5); }
            for (i = 0u; i < (size_t)pdim * hdim; ++i) pw[i] = rng_u(&rng, -0.3, 0.3);
            if (ikc_fop_gemma4_ple_f64(&pp, hin, pemb, pw, rw, out, scr, pdim) != IKC_FOP_OK) exit(37);
            vb_pad8(&body);
            cases[3u + ci].case_id = 3u + ci;
            cases[3u + ci].op = IKC_FOP_OP_GEMMA4_PLE_INJECT;
            cases[3u + ci].expected_status = IKC_FOP_OK;
            cases[3u + ci].shape_flags = (ci == 1u ? IKC_FOP_CASE_FLAG_ODD_SHAPE : 0u) | IKC_FOP_CASE_FLAG_NO_FMA;
            cases[3u + ci].desc_offset = (uint64_t)body.len;
            vb_u32(&body, hdim); vb_u32(&body, pdim);
            vb_u32(&body, (uint32_t)pp.include_hidden_residual);
            vb_u32(&body, (uint32_t)pp.is_ple_host_mapped);
            vb_f64(&body, pp.rms_eps);
            vb_pad8(&body);
            cases[3u + ci].input_offset = (uint64_t)body.len;
            vb_f64_arr(&body, hin, hdim); vb_f64_arr(&body, pemb, pdim);
            vb_f64_arr(&body, pw, (size_t)pdim * hdim); vb_f64_arr(&body, rw, pdim);
            cases[3u + ci].input_bytes = (uint64_t)body.len - cases[3u + ci].input_offset;
            vb_pad8(&body);
            cases[3u + ci].golden_f64_offset = (uint64_t)body.len;
            vb_f64_arr(&body, out, pdim);
            cases[3u + ci].golden_f64_bytes = (uint64_t)body.len - cases[3u + ci].golden_f64_offset;
            free(hin); free(pemb); free(pw); free(rw); free(out); free(scr);
        }
    }

    write_pack_file(out_dir, "gemma4_swa_ple_v2.ikcvec", IKC_FOP_PACK_GEMMA4,
                    IKC_FOP_VEC_FLAG_HAS_NEG_CONTROL, cases, 5u, &body);
    vb_free(&body);
}

/* =========================================================================
 * Pack 6: lora_gguf_v2.ikcvec
 * ========================================================================= */
static void emit_lora(const char *out_dir) {
    uint64_t rng = 0x16D01004CAFE0006ULL;
    vec_builder_t body;
    ikc_fop_vec_case_t cases[4];
    vb_init(&body, 128u * 1024u);
    memset(cases, 0, sizeof(cases));

    /* Case 0: F64 base, M=5 odd heterogeneous multi-LoRA, gate_up 2-slice shared merge */
    {
        ikc_fop_lora_params_t p;
        const uint32_t aids[5] = { 0u, 0u, IKC_FOP_LORA_NO_ADAPTER, 1u, 1u };
        const uint32_t total_n = 32u;
        size_t xn = 5u * 32u, wn = (size_t)total_n * 32u, an = 2u * 4u * 32u, bn = 2u * total_n * 4u, on = 5u * total_n;
        double *x = (double *)calloc(xn, 8u), *w = (double *)calloc(wn, 8u);
        double *a = (double *)calloc(an, 8u), *b = (double *)calloc(bn, 8u);
        double *o_m = (double *)calloc(on, 8u), *o_s = (double *)calloc(on, 8u), z[4];
        const void *ws[2]; const double *as[2]; const double *bs[2];
        double *b_sl[2];
        size_t i, ad;
        ikc_fop_cmp_metrics_t cm;

        memset(&p, 0, sizeof(p));
        p.batch_m = 5u; p.in_k = 32u; p.rank = 4u; p.alpha = 8.0;
        p.num_adapters = 2u; p.num_slices = 2u; p.slice_n[0] = 16u; p.slice_n[1] = 16u;
        p.base_is_q4k = 0u; p.preserve_flash_attn = 1u;
        for (i = 0u; i < xn; ++i) x[i] = rng_u(&rng, -1.0, 1.0);
        for (i = 0u; i < wn; ++i) w[i] = rng_u(&rng, -0.5, 0.5);
        for (i = 0u; i < an; ++i) a[i] = rng_u(&rng, -0.4, 0.4);
        for (i = 0u; i < bn; ++i) b[i] = rng_u(&rng, -0.4, 0.4);
        b_sl[0] = (double *)calloc(2u * 16u * 4u, 8u);
        b_sl[1] = (double *)calloc(2u * 16u * 4u, 8u);
        for (ad = 0u; ad < 2u; ++ad) {
            memcpy(b_sl[0] + ad * 16u * 4u, b + ad * 32u * 4u, 16u * 4u * 8u);
            memcpy(b_sl[1] + ad * 16u * 4u, b + (ad * 32u + 16u) * 4u, 16u * 4u * 8u);
        }
        ws[0] = w; ws[1] = w + 16u * 32u;
        as[0] = a; as[1] = a;
        bs[0] = b_sl[0]; bs[1] = b_sl[1];
        if (ikc_fop_lora_shared_merge_f64(&p, x, w, a, b, aids, o_m, z, 4u) != IKC_FOP_OK) exit(40);
        if (ikc_fop_lora_separate_f64(&p, x, ws, as, bs, aids, o_s, z, 4u) != IKC_FOP_OK) exit(41);
        if (ikc_fop_compare_exact_bit_f64(o_s, o_m, on, &cm) != IKC_FOP_OK) exit(42);

        vb_pad8(&body);
        cases[0].case_id = 0u; cases[0].op = IKC_FOP_OP_LORA_SHARED_MERGE;
        cases[0].expected_status = IKC_FOP_OK;
        cases[0].shape_flags = IKC_FOP_CASE_FLAG_ODD_SHAPE | IKC_FOP_CASE_FLAG_NO_FMA;
        cases[0].desc_offset = (uint64_t)body.len;
        vb_u32(&body, p.batch_m); vb_u32(&body, p.in_k); vb_u32(&body, p.rank);
        vb_u32(&body, p.num_adapters); vb_u32(&body, p.num_slices);
        vb_u32_arr(&body, p.slice_n, 3u);
        vb_u32(&body, (uint32_t)p.base_is_q4k); vb_u32(&body, (uint32_t)p.preserve_flash_attn);
        vb_f64(&body, p.alpha); vb_u32_arr(&body, aids, 5u);
        vb_pad8(&body);
        cases[0].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, x, xn); vb_f64_arr(&body, w, wn);
        vb_f64_arr(&body, a, an); vb_f64_arr(&body, b, bn);
        cases[0].input_bytes = (uint64_t)body.len - cases[0].input_offset;
        vb_pad8(&body);
        cases[0].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, o_s, on);
        cases[0].golden_f64_bytes = (uint64_t)body.len - cases[0].golden_f64_offset;
        free(x); free(w); free(a); free(b); free(b_sl[0]); free(b_sl[1]); free(o_m); free(o_s);
    }

    /* Case 1: Real GGML Q4_K base, M=5 odd, K=256, 3-slice QKV [12,8,8] */
    {
        ikc_fop_lora_params_t p;
        const uint32_t aids[5] = { 0u, 1u, IKC_FOP_LORA_NO_ADAPTER, 0u, 1u };
        const uint32_t total_n = 28u;
        size_t xn = 5u * 256u, wb = (size_t)total_n * IKC_FOP_Q4K_SUPERBLOCK_BYTES;
        size_t an = 2u * 4u * 256u, bn = 2u * total_n * 4u, on = 5u * total_n;
        double *x = (double *)calloc(xn, 8u);
        uint8_t *wq = (uint8_t *)calloc(wb, 1u);
        double *a = (double *)calloc(an, 8u), *b = (double *)calloc(bn, 8u);
        double *o_m = (double *)calloc(on, 8u), z[4];
        size_t i;

        memset(&p, 0, sizeof(p));
        p.batch_m = 5u; p.in_k = 256u; p.rank = 4u; p.alpha = 16.0;
        p.num_adapters = 2u; p.num_slices = 3u;
        p.slice_n[0] = 12u; p.slice_n[1] = 8u; p.slice_n[2] = 8u;
        p.base_is_q4k = 1u; p.preserve_flash_attn = 1u;
        for (i = 0u; i < xn; ++i) x[i] = rng_u(&rng, -0.5, 0.5);
        fill_q4k_blocks(&rng, wq, total_n);
        for (i = 0u; i < an; ++i) a[i] = rng_u(&rng, -0.25, 0.25);
        for (i = 0u; i < bn; ++i) b[i] = rng_u(&rng, -0.25, 0.25);
        if (ikc_fop_lora_shared_merge_f64(&p, x, wq, a, b, aids, o_m, z, 4u) != IKC_FOP_OK) exit(43);

        vb_pad8(&body);
        cases[1].case_id = 1u; cases[1].op = IKC_FOP_OP_LORA_QUANT_FUSED;
        cases[1].expected_status = IKC_FOP_OK;
        cases[1].shape_flags = IKC_FOP_CASE_FLAG_ODD_SHAPE | IKC_FOP_CASE_FLAG_NO_FMA;
        cases[1].desc_offset = (uint64_t)body.len;
        vb_u32(&body, p.batch_m); vb_u32(&body, p.in_k); vb_u32(&body, p.rank);
        vb_u32(&body, p.num_adapters); vb_u32(&body, p.num_slices);
        vb_u32_arr(&body, p.slice_n, 3u);
        vb_u32(&body, (uint32_t)p.base_is_q4k); vb_u32(&body, (uint32_t)p.preserve_flash_attn);
        vb_f64(&body, p.alpha); vb_u32_arr(&body, aids, 5u);
        vb_pad8(&body);
        cases[1].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, x, xn); vb_bytes(&body, wq, wb);
        vb_f64_arr(&body, a, an); vb_f64_arr(&body, b, bn);
        cases[1].input_bytes = (uint64_t)body.len - cases[1].input_offset;
        vb_pad8(&body);
        cases[1].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, o_m, on);
        cases[1].golden_f64_bytes = (uint64_t)body.len - cases[1].golden_f64_offset;
        free(x); free(wq); free(a); free(b); free(o_m);
    }

    /* Case 2: NEG_CONTROL preserve_flash_attn == 0 */
    vb_pad8(&body);
    cases[2].case_id = 2u; cases[2].op = IKC_FOP_OP_LORA_SHARED_MERGE;
    cases[2].expected_status = IKC_FOP_ERR_CONTRACT_VIOLATION;
    cases[2].shape_flags = IKC_FOP_CASE_FLAG_NEG_CONTROL;
    cases[2].desc_offset = (uint64_t)body.len;
    vb_u32(&body, 5u); vb_u32(&body, 32u); vb_u32(&body, 4u); vb_u32(&body, 2u); vb_u32(&body, 2u);
    vb_u32(&body, 16u); vb_u32(&body, 16u); vb_u32(&body, 0u);
    vb_u32(&body, 0u); vb_u32(&body, 0u); /* preserve_flash_attn = 0! */
    vb_f64(&body, 8.0);
    cases[2].input_offset = cases[0].input_offset;
    cases[2].input_bytes = 0u;
    cases[2].golden_f64_offset = cases[0].golden_f64_offset;
    cases[2].golden_f64_bytes = 0u;

    /* Case 3: NEG_CONTROL Q4_K unaligned K=192 */
    vb_pad8(&body);
    cases[3].case_id = 3u; cases[3].op = IKC_FOP_OP_LORA_QUANT_FUSED;
    cases[3].expected_status = IKC_FOP_ERR_BAD_ALIGN;
    cases[3].shape_flags = IKC_FOP_CASE_FLAG_NEG_CONTROL;
    cases[3].desc_offset = (uint64_t)body.len;
    vb_u32(&body, 1u); vb_u32(&body, 192u); vb_u32(&body, 4u); vb_u32(&body, 1u); vb_u32(&body, 1u);
    vb_u32(&body, 16u); vb_u32(&body, 0u); vb_u32(&body, 0u);
    vb_u32(&body, 1u); vb_u32(&body, 1u); /* base_is_q4k=1, K=192! */
    vb_f64(&body, 8.0);
    cases[3].input_offset = cases[1].input_offset;
    cases[3].input_bytes = 0u;
    cases[3].golden_f64_offset = cases[1].golden_f64_offset;
    cases[3].golden_f64_bytes = 0u;

    write_pack_file(out_dir, "lora_gguf_v2.ikcvec", IKC_FOP_PACK_LORA,
                    IKC_FOP_VEC_FLAG_HAS_NEG_CONTROL, cases, 4u, &body);
    vb_free(&body);
}

/* =========================================================================
 * Pack 8: looped_cdb_v2.ikcvec
 * ========================================================================= */
static void emit_looped_cdb(const char *out_dir) {
    uint64_t rng = 0x16D01005CAFE0008ULL;
    vec_builder_t body;
    ikc_fop_vec_case_t cases[3];
    size_t scratch_sz = 64u * 1024u;
    void *scratch = calloc(1u, scratch_sz);
    vb_init(&body, 64u * 1024u);
    memset(cases, 0, sizeof(cases));

    {
        ikc_fop_loop_params_t p;
        const uint32_t starts[5] = { 0u, 1u, 0u, 2u, 0u };
        const uint32_t ends[5]   = { 3u, 4u, 1u, 4u, 4u };
        size_t hn = 5u * 16u, win = 24u * 16u, bn = 24u, won = 16u * 24u, wgn = 4u * 16u, bgn = 4u;
        size_t dn = 5u * 4u * 16u, i;
        double *h0 = (double *)calloc(hn, 8u), *wi = (double *)calloc(win, 8u), *bi = (double *)calloc(bn, 8u);
        double *wo = (double *)calloc(won, 8u), *wg = (double *)calloc(wgn, 8u), *bg = (double *)calloc(bgn, 8u);
        double *h_seq = (double *)calloc(hn, 8u), *h_cdb = (double *)calloc(hn, 8u);
        double *h_rep = (double *)calloc(hn, 8u), *deltas = (double *)calloc(dn, 8u);
        ikc_fop_cmp_metrics_t cm;

        memset(&p, 0, sizeof(p));
        p.num_tokens = 5u; p.hidden_dim = 16u; p.ffn_dim = 24u; p.num_loops = 4u;
        for (i = 0u; i < IKC_FOP_LOOP_MAX_DEPTH; ++i) {
            p.reuse_kv_from_loop[i] = IKC_FOP_LOOP_NO_REUSE;
            p.reuse_sparse_from_loop[i] = IKC_FOP_LOOP_NO_REUSE;
        }
        p.reuse_kv_from_loop[1] = 0u; p.reuse_kv_from_loop[2] = 0u; p.reuse_kv_from_loop[3] = 1u;
        p.reuse_sparse_from_loop[2] = 1u; p.reuse_sparse_from_loop[3] = 1u;

        for (i = 0u; i < hn; ++i) h0[i] = rng_u(&rng, -0.8, 0.8);
        for (i = 0u; i < win; ++i) wi[i] = rng_u(&rng, -0.35, 0.35);
        for (i = 0u; i < bn; ++i) bi[i] = rng_u(&rng, -0.2, 0.2);
        for (i = 0u; i < won; ++i) wo[i] = rng_u(&rng, -0.35, 0.35);
        for (i = 0u; i < wgn; ++i) wg[i] = rng_u(&rng, -0.4, 0.4);
        for (i = 0u; i < bgn; ++i) bg[i] = rng_u(&rng, -0.3, 0.3);

        if (ikc_fop_loop_sequential_f64(&p, starts, ends, h0, wi, bi, wo, wg, bg, h_seq, scratch, scratch_sz) != IKC_FOP_OK) exit(50);
        if (ikc_fop_loop_cdb_f64(&p, starts, ends, h0, wi, bi, wo, wg, bg, h_cdb, deltas, scratch, scratch_sz) != IKC_FOP_OK) exit(51);
        if (ikc_fop_compare_exact_bit_f64(h_seq, h_cdb, hn, &cm) != IKC_FOP_OK) exit(52);
        if (ikc_fop_loop_replay_deltas_f64(&p, starts, ends, h0, deltas, h_rep) != IKC_FOP_OK) exit(53);
        if (ikc_fop_compare_exact_bit_f64(h_seq, h_rep, hn, &cm) != IKC_FOP_OK) exit(54);

        vb_pad8(&body);
        cases[0].case_id = 0u; cases[0].op = IKC_FOP_OP_LOOPED_CDB;
        cases[0].expected_status = IKC_FOP_OK;
        cases[0].shape_flags = IKC_FOP_CASE_FLAG_ODD_SHAPE | IKC_FOP_CASE_FLAG_NO_FMA;
        cases[0].desc_offset = (uint64_t)body.len;
        vb_u32(&body, p.num_tokens); vb_u32(&body, p.hidden_dim);
        vb_u32(&body, p.ffn_dim); vb_u32(&body, p.num_loops);
        vb_u32_arr(&body, starts, 5u); vb_u32_arr(&body, ends, 5u);
        vb_u32_arr(&body, p.reuse_kv_from_loop, 4u);
        vb_u32_arr(&body, p.reuse_sparse_from_loop, 4u);
        vb_pad8(&body);
        cases[0].input_offset = (uint64_t)body.len;
        vb_f64_arr(&body, h0, hn); vb_f64_arr(&body, wi, win); vb_f64_arr(&body, bi, bn);
        vb_f64_arr(&body, wo, won); vb_f64_arr(&body, wg, wgn); vb_f64_arr(&body, bg, bgn);
        cases[0].input_bytes = (uint64_t)body.len - cases[0].input_offset;
        vb_pad8(&body);
        cases[0].golden_f64_offset = (uint64_t)body.len;
        vb_f64_arr(&body, h_seq, hn);
        cases[0].golden_f64_bytes = (uint64_t)body.len - cases[0].golden_f64_offset;

        /* Case 1: NEG_CONTROL invalid self-KV reuse */
        vb_pad8(&body);
        cases[1].case_id = 1u; cases[1].op = IKC_FOP_OP_LOOPED_CDB;
        cases[1].expected_status = IKC_FOP_ERR_CONTRACT_VIOLATION;
        cases[1].shape_flags = IKC_FOP_CASE_FLAG_NEG_CONTROL;
        cases[1].desc_offset = (uint64_t)body.len;
        vb_u32(&body, p.num_tokens); vb_u32(&body, p.hidden_dim);
        vb_u32(&body, p.ffn_dim); vb_u32(&body, p.num_loops);
        vb_u32_arr(&body, starts, 5u); vb_u32_arr(&body, ends, 5u);
        p.reuse_kv_from_loop[1] = 1u; /* illegal self-reuse! */
        vb_u32_arr(&body, p.reuse_kv_from_loop, 4u);
        vb_u32_arr(&body, p.reuse_sparse_from_loop, 4u);
        cases[1].input_offset = cases[0].input_offset;
        cases[1].input_bytes = 0u;
        cases[1].golden_f64_offset = cases[0].golden_f64_offset;
        cases[1].golden_f64_bytes = 0u;

        /* Case 2: NEG_CONTROL 1-ULP perturbation breaks == 0.0 exact equality */
        cases[2].case_id = 2u; cases[2].op = IKC_FOP_OP_LOOPED_CDB;
        cases[2].expected_status = IKC_FOP_ERR_TOLERANCE;
        cases[2].shape_flags = IKC_FOP_CASE_FLAG_NEG_CONTROL | IKC_FOP_CASE_FLAG_NO_FMA;
        cases[2].desc_offset = cases[0].desc_offset;
        cases[2].input_offset = cases[0].input_offset;
        cases[2].input_bytes = cases[0].input_bytes;
        cases[2].golden_f64_offset = cases[0].golden_f64_offset;
        cases[2].golden_f64_bytes = cases[0].golden_f64_bytes;

        free(h0); free(wi); free(bi); free(wo); free(wg); free(bg);
        free(h_seq); free(h_cdb); free(h_rep); free(deltas);
    }

    write_pack_file(out_dir, "looped_cdb_v2.ikcvec", IKC_FOP_PACK_LOOPED_CDB,
                    IKC_FOP_VEC_FLAG_HAS_NEG_CONTROL, cases, 3u, &body);
    vb_free(&body);
    free(scratch);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <out_dir>\n", argv[0]);
        return 1;
    }
    emit_gdn(argv[1]);
    emit_mla(argv[1]);
    emit_gemma4(argv[1]);
    emit_lora(argv[1]);
    emit_looped_cdb(argv[1]);
    return 0;
}
"""

PACK_META: list[dict[str, Any]] = [
    {
        "filename": "gdn_v2.ikcvec",
        "pack_id": 4,
        "operator": "IKC-GDN",
        "targets": ["vllm#53480", "llama.cpp#24168"],
        "cases": [
            {"case_id": 0, "op": "GDN_CHUNK_WY", "expected_status": 0, "note": "seq=19 odd grouped WY==sequential + dirty-scratch isolation"},
            {"case_id": 1, "op": "GDN_CHUNK_WY", "expected_status": 0, "note": "seq=7 tiled Dv=128 sparse impulse"},
            {"case_id": 2, "op": "GDN_VHEAD_PERMUTE", "expected_status": 0, "note": "GGUF 128-block grouped->tiled roundtrip"},
            {"case_id": 3, "op": "GDN_VHEAD_PERMUTE", "expected_status": -11, "note": "NEG_CONTROL wrong v_head_tiled=0 vs tiled golden"},
            {"case_id": 4, "op": "GDN_TREE_VERIFY", "expected_status": 0, "note": "7-node MTP tree conv1d-4 + exact rollback == serial [0,1,2]"},
        ],
    },
    {
        "filename": "mla_v2.ikcvec",
        "pack_id": 7,
        "operator": "IKC-MLA",
        "targets": ["FlashInfer#6741", "FlashInfer#6860", "FlashInfer#6861"],
        "cases": [
            {"case_id": 0, "op": "MLA_ABSORB_MAT", "expected_status": 0, "note": "absorbed vs materialized FP64 equivalence (T=17)"},
            {"case_id": 1, "op": "MLA_BLOCK4_TOPK", "expected_status": 0, "note": "block-4 top-512 (128 blocks) on 561 tokens w/ ties & partial tail"},
            {"case_id": 2, "op": "MLA_PAGED_GUARD", "expected_status": 0, "note": "paged MLA valid_len=19, tail 19..23 poisoned 0x7FC01234, masked"},
            {"case_id": 3, "op": "MLA_PAGED_GUARD", "expected_status": -8, "note": "NEG_CONTROL enforce_tail_mask=0 triggers IKC_FOP_ERR_POISON_LEAK"},
            {"case_id": 4, "op": "MLA_PAGED_GUARD", "expected_status": -9, "note": "NEG_CONTROL OOB page_table[1]=99 triggers IKC_FOP_ERR_OOB_INDEX"},
        ],
    },
    {
        "filename": "gemma4_swa_ple_v2.ikcvec",
        "pack_id": 5,
        "operator": "IKC-GEMMA4-SWA-PLE",
        "targets": ["llama.cpp#21769", "llama.cpp#22527", "llama.cpp#21468", "mlx-lm#1123"],
        "cases": [
            {"case_id": 0, "op": "GEMMA4_CKPT", "expected_status": 0, "note": "SWA head_dim=256 wrap-around checkpoint/restore (19+5, win=12 [MODEL_ASSUMPTION])"},
            {"case_id": 1, "op": "GEMMA4_CKPT", "expected_status": 0, "note": "Global head_dim=512 proportional RoPE=0.25 ckpt/restore (10+4)"},
            {"case_id": 2, "op": "GEMMA4_CKPT", "expected_status": -16, "note": "NEG_CONTROL restore head_dim=512 ckpt into head_dim=256 SWA cache"},
            {"case_id": 3, "op": "GEMMA4_PLE_INJECT", "expected_status": 0, "note": "PLE 1/sqrt(d) gating H=P=32, residual=1, is_ple_host_mapped=0/1 invariant"},
            {"case_id": 4, "op": "GEMMA4_PLE_INJECT", "expected_status": 0, "note": "PLE 1/sqrt(d) gating H=48, P=24, residual=0, is_ple_host_mapped=1"},
        ],
    },
    {
        "filename": "lora_gguf_v2.ikcvec",
        "pack_id": 6,
        "operator": "IKC-LORA-GGUF",
        "targets": ["ik_llama.cpp#2867"],
        "cases": [
            {"case_id": 0, "op": "LORA_SHARED_MERGE", "expected_status": 0, "note": "F64 base, odd M=5 multi-LoRA [0,0,NONE,1,1], 2-slice shared merge"},
            {"case_id": 1, "op": "LORA_QUANT_FUSED", "expected_status": 0, "note": "GGML Q4_K base K=256, odd M=5, 3-slice QKV [12,8,8]"},
            {"case_id": 2, "op": "LORA_SHARED_MERGE", "expected_status": -12, "note": "NEG_CONTROL preserve_flash_attn=0 fails closed"},
            {"case_id": 3, "op": "LORA_QUANT_FUSED", "expected_status": -4, "note": "NEG_CONTROL Q4_K unaligned K=192 fails closed"},
        ],
    },
    {
        "filename": "looped_cdb_v2.ikcvec",
        "pack_id": 8,
        "operator": "IKC-LOOPED-CDB",
        "targets": ["arXiv:2410.20672", "FlashLoop arXiv:2609.29812"],
        "cases": [
            {"case_id": 0, "op": "LOOPED_CDB", "expected_status": 0, "note": "B=5 heterogeneous [start,end), max|h_seq - h_cdb| == 0.0 bit-exact + delta replay"},
            {"case_id": 1, "op": "LOOPED_CDB", "expected_status": -12, "note": "NEG_CONTROL illegal self KV reuse loop 1->1"},
            {"case_id": 2, "op": "LOOPED_CDB", "expected_status": -11, "note": "NEG_CONTROL 1-ULP perturbation fails exact bit-for-bit gate"},
        ],
    },
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ikc_fop_emit_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        emitter_c = tmp / "emit_vectors.c"
        emitter_bin = tmp / "emit_vectors"
        emitter_c.write_text(EMITTER_C, encoding="utf-8")
        cmd = [
            "gcc", "-std=c99", "-O2",
            "-Wall", "-Wextra", "-Wpedantic", "-Wshadow", "-Wconversion", "-Werror",
            "-ffp-contract=off",
            f"-I{HERE}",
            str(HERE / "ikc_flagship_ops.c"),
            str(emitter_c),
            "-o", str(emitter_bin),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(emitter_bin), str(VECTORS_DIR)], check=True)

    packs_out = []
    total_bytes = 0
    for meta in PACK_META:
        p = VECTORS_DIR / meta["filename"]
        raw = p.read_bytes()
        if raw[:8] != b"IKCVEC2\x00":
            raise RuntimeError(f"Bad magic in {p}")
        sz = len(raw)
        total_bytes += sz
        entry = dict(meta)
        entry["bytes"] = sz
        entry["sha256"] = sha256_file(p)
        packs_out.append(entry)

    manifest = {
        "schema": "ikc.flagship_ops.manifest.v2",
        "license": "MIT-0",
        "backlog_ticket": "I6",
        "container_magic": "IKCVEC2\\0",
        "container_version": 2,
        "endianness": "little-endian",
        "poison_sentinel_u32": "0x7FC01234",
        "dirty_probe_u32": "0xA5A55A5A",
        "header_crc32c_scope": "all 64 header bytes with bytes [28..32) zeroed",
        "model_assumption_note": (
            "[MODEL_ASSUMPTION] Synthetic test dimensions and small SWA window sizes "
            "are blueprint conformance fixtures, NOT vendor silicon measurements."
        ),
        "max_total_bytes_budget": MAX_TOTAL_BYTES,
        "total_ikcvec_bytes": total_bytes,
        "packs": packs_out,
    }
    manifest_path = VECTORS_DIR / "manifest.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")

    total_with_manifest = total_bytes + len(manifest_text.encode("utf-8"))
    if total_with_manifest >= MAX_TOTAL_BYTES:
        raise RuntimeError(
            f"vectors/ exceeded 1.5 MiB budget: {total_with_manifest} >= {MAX_TOTAL_BYTES}"
        )

    print(f"Generated {len(packs_out)} .ikcvec packs + manifest.json")
    for entry in packs_out:
        print(f"  {entry['filename']:28s} {entry['bytes']:8d} B  sha256={entry['sha256']}")
    print(f"Total vectors/ size: {total_with_manifest} B ({total_with_manifest / 1024.0:.1f} KiB, limit 1536.0 KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
