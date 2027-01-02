/*
 * SPDX-License-Identifier: MIT-0
 *
 * test_k10_gpu_sampler.c — Comprehensive verification harness for the pure
 * ISO C99 MIT-0 zero-heap, zero-libm K10 reference oracle (k10_gpu_sampler).
 */

#include "k10_gpu_sampler.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long g_tests = 0ul;
static unsigned long g_checks = 0ul;
static unsigned long g_failures = 0ul;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        g_failures++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

#define RUN_TEST(fn) do { \
    unsigned long before_f = g_failures; \
    g_tests++; \
    fn(); \
    if (g_failures == before_f) { \
        printf("  PASS %s\n", #fn); \
    } else { \
        printf("  FAIL %s (%lu failed checks)\n", #fn, g_failures - before_f); \
    } \
} while (0)

/* ---- Test Utilities ---- */

static uint32_t t_f32_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, 4u);
    return u;
}

static float t_bits_f32(uint32_t u) {
    float v = 0.0f;
    memcpy(&v, &u, 4u);
    return v;
}

static uint32_t t_load_le32(const uint8_t *p) {
    return ((uint32_t)p[0])
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static void t_store_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t t_xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void t_set_bit(uint8_t *bm, uint32_t tok, int allow) {
    if (allow) {
        bm[tok >> 3] = (uint8_t)(bm[tok >> 3] | (uint8_t)(1u << (tok & 7u)));
    } else {
        bm[tok >> 3] = (uint8_t)(bm[tok >> 3] & (uint8_t)(~(1u << (tok & 7u))));
    }
}

static int t_all_byte(const uint8_t *buf, size_t n, uint8_t val) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (buf[i] != val) {
            return 0;
        }
    }
    return 1;
}

/* ---- Independent Full-Vocab Naive CPU Reference Oracle (O(V log V) qsort) ---- */

typedef struct {
    float    score;
    uint32_t token_id;
} t_ref_item_t;

static int t_ref_cmp_desc(const void *pa, const void *pb) {
    const t_ref_item_t *a = (const t_ref_item_t *)pa;
    const t_ref_item_t *b = (const t_ref_item_t *)pb;
    /* IEEE-754 comparison treats -0.0f == +0.0f. */
    if (a->score > b->score) {
        return -1;
    }
    if (a->score < b->score) {
        return 1;
    }
    if (a->token_id < b->token_id) {
        return -1;
    }
    if (a->token_id > b->token_id) {
        return 1;
    }
    return 0;
}

static void t_cpu_ref_sample_516(const float *logits,
                                 uint32_t vocab_size,
                                 const uint8_t *bitmask,
                                 const k10s_sparse_entry_t *sparse,
                                 size_t n_sparse,
                                 const k10s_params_t *params,
                                 uint8_t out_pkt[K10S_PACKET_BYTES]) {
    t_ref_item_t *items = (t_ref_item_t *)malloc((size_t)vocab_size * sizeof(t_ref_item_t));
    uint32_t allowed_count = 0u;
    uint32_t flags = 0u;
    uint32_t tok;
    uint32_t i;

    if (items == NULL) {
        fprintf(stderr, "OOM in reference oracle\n");
        abort();
    }

    if (bitmask != NULL) {
        flags |= K10S_META_FLAG_MASK_ENABLED;
    }
    if (n_sparse > 0u) {
        flags |= K10S_META_FLAG_SPARSE_APPLIED;
    }

    for (tok = 0u; tok < vocab_size; ++tok) {
        int allow = (bitmask == NULL) ? 1 : (int)((bitmask[tok >> 3] >> (tok & 7u)) & 1u);
        if (!allow) {
            continue;
        }
        {
            float x = logits[tok];
            size_t j;
            for (j = 0u; j < n_sparse; ++j) {
                if (sparse[j].token_id == tok) {
                    if ((sparse[j].flags & K10S_SPARSE_F_REPEAT) != 0u &&
                        sparse[j].count > 0u &&
                        params->rep_penalty != 1.0f) {
                        x = (x > 0.0f) ? (x / params->rep_penalty) : (x * params->rep_penalty);
                    }
                    if ((sparse[j].flags & K10S_SPARSE_F_FREQ) != 0u &&
                        sparse[j].count > 0u &&
                        params->freq_penalty != 0.0f) {
                        x = x - ((float)sparse[j].count * params->freq_penalty);
                    }
                    if ((sparse[j].flags & K10S_SPARSE_F_PRES) != 0u &&
                        sparse[j].count > 0u &&
                        params->presence_penalty != 0.0f) {
                        x = x - params->presence_penalty;
                    }
                    if ((sparse[j].flags & K10S_SPARSE_F_BIAS) != 0u) {
                        x = x + sparse[j].bias;
                    }
                    break;
                }
            }
            if (x == 0.0f) {
                x = 0.0f; /* canonicalize -0.0f -> +0.0f */
            }
            if (isinf(x) && x > 0.0f) {
                flags |= K10S_META_FLAG_POS_INF_SEEN;
            } else if (isinf(x) && x < 0.0f) {
                flags |= K10S_META_FLAG_NEG_INF_ALLOW;
            }
            items[allowed_count].score = x;
            items[allowed_count].token_id = tok;
            allowed_count++;
        }
    }

    qsort(items, (size_t)allowed_count, sizeof(t_ref_item_t), t_ref_cmp_desc);

    {
        uint32_t valid = (allowed_count < K10S_TOP_K) ? allowed_count : K10S_TOP_K;
        uint32_t meta;

        if (allowed_count > K10S_TOP_K) {
            flags |= K10S_META_FLAG_TRUNCATED;
        }
        if (valid < K10S_TOP_K) {
            flags |= K10S_META_FLAG_PADDED;
        }

        for (i = 0u; i < K10S_TOP_K; ++i) {
            if (i < valid) {
                t_store_le32(out_pkt + K10S_PKT_OFF_TOKENS + ((size_t)i * 4u), items[i].token_id);
                t_store_le32(out_pkt + K10S_PKT_OFF_LOGITS + ((size_t)i * 4u), t_f32_bits(items[i].score));
            } else {
                t_store_le32(out_pkt + K10S_PKT_OFF_TOKENS + ((size_t)i * 4u), K10S_TOKEN_PAD);
                t_store_le32(out_pkt + K10S_PKT_OFF_LOGITS + ((size_t)i * 4u), K10S_BITS_NEG_INF);
            }
        }
        meta = (valid & 0xFFu) | ((flags & 0xFFu) << 8) | ((K10S_PACKET_VERSION & 0xFFu) << 16);
        t_store_le32(out_pkt + K10S_PKT_OFF_META, meta);
    }

    free(items);
}

/* ---- Test 1: Exact 516 B Layout, LE Encoding, D2H Ratio ---- */

static void test_packet_layout_and_le_roundtrip(void) {
    float logits[4] = { -1.0f, 1.0f, 0.0f, 2.5f };
    uint8_t bm[1] = { 0x0Fu };
    uint8_t pkt[K10S_PACKET_BYTES + 16u];
    k10s_params_t p = k10s_default_params();
    k10s_packet_t dec;
    k10s_status_t st;
    double ratio;

    CHECK(K10S_MAX_VOCAB == 262144u);
    CHECK(K10S_MAX_BITMASK_BYTES == 32768u);
    CHECK(K10S_MAX_SPARSE == 4096u);
    CHECK(K10S_TOP_K == 64u);
    CHECK(K10S_PKT_OFF_TOKENS == 0u);
    CHECK(K10S_PKT_OFF_LOGITS == 256u);
    CHECK(K10S_PKT_OFF_META == 512u);
    CHECK(K10S_PACKET_BYTES == 516u);
    CHECK(k10s_bitmask_bytes(0u) == 0u);
    CHECK(k10s_bitmask_bytes(1u) == 1u);
    CHECK(k10s_bitmask_bytes(8u) == 1u);
    CHECK(k10s_bitmask_bytes(9u) == 2u);
    CHECK(k10s_bitmask_bytes(262144u) == 32768u);
    CHECK(k10s_bitmask_bytes(262145u) == 0u);
    CHECK(k10s_bitmask_bytes(0xFFFFFFFFu) == 0u);

    ratio = (double)K10S_BASELINE_D2H_BYTES / (double)K10S_PACKET_BYTES;
    CHECK(ratio > 1162.7 && ratio < 1162.9);

    memset(pkt, 0xA5, sizeof(pkt));
    st = k10s_sample_top64_packet(logits, 4u, 4u, bm, 1u, NULL, 0u, &p, pkt, K10S_PACKET_BYTES);
    CHECK(st == K10S_OK);
    /* Guard bytes past 516 must remain untouched. */
    CHECK(t_all_byte(pkt + K10S_PACKET_BYTES, 16u, 0xA5));

    /* Explicit LE byte verification: slot 0 = token 3 (0x00000003), logit 2.5f (0x40200000). */
    CHECK(pkt[0] == 0x03u && pkt[1] == 0x00u && pkt[2] == 0x00u && pkt[3] == 0x00u);
    CHECK(pkt[256] == 0x00u && pkt[257] == 0x00u && pkt[258] == 0x20u && pkt[259] == 0x40u);
    /* Slot 4 padded sentinel: token 0xFFFFFFFF, logit 0xFF800000 (-Inf). */
    CHECK(pkt[16] == 0xFFu && pkt[17] == 0xFFu && pkt[18] == 0xFFu && pkt[19] == 0xFFu);
    CHECK(pkt[272] == 0x00u && pkt[273] == 0x00u && pkt[274] == 0x80u && pkt[275] == 0xFFu);
    /* Meta word at offset 512: valid=4, flags=MASK_ENABLED|PADDED (0x05), ver=1, reserved=0. */
    CHECK(pkt[512] == 0x04u);
    CHECK(pkt[513] == (K10S_META_FLAG_MASK_ENABLED | K10S_META_FLAG_PADDED));
    CHECK(pkt[514] == K10S_PACKET_VERSION);
    CHECK(pkt[515] == 0x00u);

    memset(&dec, 0xA5, sizeof(dec));
    st = k10s_decode_packet_le(pkt, K10S_PACKET_BYTES, &dec);
    CHECK(st == K10S_OK);
    CHECK(dec.valid_count == 4u);
    CHECK(dec.version == K10S_PACKET_VERSION);
    CHECK(dec.flags == (K10S_META_FLAG_MASK_ENABLED | K10S_META_FLAG_PADDED));
    CHECK(dec.token_ids[0] == 3u && dec.logit_bits[0] == t_f32_bits(2.5f));
    CHECK(dec.token_ids[1] == 1u && dec.logit_bits[1] == t_f32_bits(1.0f));
    CHECK(dec.token_ids[2] == 2u && dec.logit_bits[2] == 0x00000000u);
    CHECK(dec.token_ids[3] == 0u && dec.logit_bits[3] == t_f32_bits(-1.0f));
    CHECK(dec.token_ids[4] == K10S_TOKEN_PAD && dec.logit_bits[4] == K10S_BITS_NEG_INF);
    CHECK(dec.token_ids[63] == K10S_TOKEN_PAD && dec.logit_bits[63] == K10S_BITS_NEG_INF);

    /* Stride-padded buffer (>516 B) also decodes cleanly. */
    CHECK(k10s_decode_packet_le(pkt, sizeof(pkt), &dec) == K10S_OK);
    /* High multi-byte token ID LE byte order check. */
    {
        uint32_t v = 262143u; /* 0x0003FFFF */
        float *big_l = (float *)calloc(262144u, sizeof(float));
        uint8_t *big_bm = (uint8_t *)calloc(32768u, 1u);
        CHECK(big_l != NULL && big_bm != NULL);
        if (big_l && big_bm) {
            big_l[v] = 42.0f;
            t_set_bit(big_bm, v, 1);
            CHECK(k10s_sample_top64_packet(big_l, 262144u, 262144u, big_bm, 32768u,
                                           NULL, 0u, &p, pkt, K10S_PACKET_BYTES) == K10S_OK);
            CHECK(pkt[0] == 0xFFu && pkt[1] == 0xFFu && pkt[2] == 0x03u && pkt[3] == 0x00u);
            CHECK(t_load_le32(pkt) == 262143u);
            CHECK(k10s_decode_packet_le(pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
            CHECK(dec.valid_count == 1u && dec.token_ids[0] == 262143u);
        }
        free(big_l);
        free(big_bm);
    }
    CHECK(strcmp(k10s_status_str(K10S_OK), "ok") == 0);
    CHECK(k10s_status_str((k10s_status_t)999) != NULL);
}

/* ---- Test 2: Full 262,144 Vocab + 32,768 B Bitmask + 4,096 Sparse Stress Test ---- */

static void test_full_vocab_262k_sparse_4096_parity(void) {
    const uint32_t V = K10S_MAX_VOCAB;
    const size_t BM_BYTES = K10S_MAX_BITMASK_BYTES;
    const size_t N_SP = K10S_MAX_SPARSE;
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    float *staged = (float *)malloc((size_t)V * sizeof(float));
    float *masked = (float *)malloc((size_t)V * sizeof(float));
    uint8_t *bm = (uint8_t *)calloc(BM_BYTES, 1u);
    k10s_sparse_entry_t *sp = (k10s_sparse_entry_t *)calloc(N_SP, sizeof(k10s_sparse_entry_t));
    uint8_t dut_pkt[K10S_PACKET_BYTES];
    uint8_t staged_pkt[K10S_PACKET_BYTES];
    uint8_t ref_pkt[K10S_PACKET_BYTES];
    k10s_params_t p;
    k10s_packet_t dec;
    uint32_t rng = 0xC0FFEE42u;
    uint32_t allowed_out = 0u;
    uint32_t expected_allowed = 0u;
    uint32_t tok;
    size_t i;

    CHECK(logits != NULL && staged != NULL && masked != NULL && bm != NULL && sp != NULL);
    if (!logits || !staged || !masked || !bm || !sp) {
        free(logits); free(staged); free(masked); free(bm); free(sp);
        return;
    }

    p.rep_penalty = 1.18f;
    p.freq_penalty = 0.07f;
    p.presence_penalty = 0.45f;

    /* Populate logits with mix of normal values, exact ties, -0.0, +0.0, subnormals. */
    for (tok = 0u; tok < V; ++tok) {
        uint32_t r = t_xorshift32(&rng);
        int allow;
        if ((r & 31u) == 0u) {
            logits[tok] = 12.5f; /* forced multi-way tie candidate */
        } else if ((r & 31u) == 1u) {
            logits[tok] = (tok & 1u) ? t_bits_f32(K10S_BITS_NEG_ZERO) : 0.0f;
        } else if ((r & 63u) == 2u) {
            logits[tok] = t_bits_f32(0x00000001u); /* +min subnormal */
        } else {
            int32_t q = (int32_t)(r % 40001u) - 20000;
            logits[tok] = (float)q * 0.001f;
        }
        allow = ((t_xorshift32(&rng) & 3u) == 0u);
        if (tok == 0u || tok == 7u || tok == 8u || tok == 63u || tok == 64u ||
            tok == 262142u || tok == 262143u) {
            allow = 1;
        }
        if (allow) {
            t_set_bit(bm, tok, 1);
            expected_allowed++;
        }
    }
    /* Force boundary tokens into top contention and masked-out high bait. */
    logits[262143u] = 25.0f;
    logits[0u] = 25.0f;
    logits[12345u] = 999.0f;
    if ((bm[12345u >> 3] >> (12345u & 7u)) & 1u) {
        expected_allowed--;
    }
    t_set_bit(bm, 12345u, 0); /* masked-out high bait */

    /* Build exactly 4,096 strictly ascending sparse entries spanning [0..262143]. */
    for (i = 0u; i < N_SP; ++i) {
        uint32_t id = (uint32_t)((i * 64u) + (t_xorshift32(&rng) & 63u));
        if (i == 0u) {
            id = 0u;
        } else if (i == 192u) {
            id = 12345u; /* 192*64 = 12288 .. 12351: guaranteed sparse entry on masked-out bait */
        } else if (i == N_SP - 1u) {
            id = 262143u;
        } else if (id <= sp[i - 1u].token_id) {
            id = sp[i - 1u].token_id + 1u;
        }
        sp[i].token_id = id;
        sp[i].count = (t_xorshift32(&rng) % 25u);
        sp[i].flags = (t_xorshift32(&rng) & K10S_SPARSE_F_MASK);
        if (sp[i].flags == 0u) {
            sp[i].flags = K10S_SPARSE_F_BIAS | K10S_SPARSE_F_REPEAT;
        }
        {
            int32_t bq = (int32_t)(t_xorshift32(&rng) % 10001u) - 5000;
            sp[i].bias = (float)bq * 0.004f;
        }
    }
    /* Ensure token 0 & 262143 get bias/penalty so they interact meaningfully. */
    sp[0].flags = K10S_SPARSE_F_REPEAT | K10S_SPARSE_F_FREQ | K10S_SPARSE_F_PRES | K10S_SPARSE_F_BIAS;
    sp[0].count = 2u;
    sp[0].bias = 1.5f;
    sp[N_SP - 1u].flags = K10S_SPARSE_F_REPEAT | K10S_SPARSE_F_BIAS;
    sp[N_SP - 1u].count = 1u;
    sp[N_SP - 1u].bias = 5.0f;

    /* Verify standalone k10s_logit_bitmask_f32 out-of-place. */
    memset(masked, 0xA5, (size_t)V * sizeof(float));
    CHECK(k10s_logit_bitmask_f32(logits, V, masked, V, V, bm, BM_BYTES, &allowed_out) == K10S_OK);
    CHECK(allowed_out == expected_allowed);
    for (tok = 0u; tok < V; ++tok) {
        int allow = (int)((bm[tok >> 3] >> (tok & 7u)) & 1u);
        uint32_t mb = t_f32_bits(masked[tok]);
        if (allow) {
            if (mb != t_f32_bits(logits[tok])) {
                CHECK(mb == t_f32_bits(logits[tok]));
                break;
            }
        } else {
            if (mb != K10S_BITS_NEG_INF) {
                CHECK(mb == K10S_BITS_NEG_INF);
                break;
            }
        }
    }
    /* Verify in-place k10s_logit_bitmask_f32 matches out-of-place byte-for-byte. */
    memcpy(staged, logits, (size_t)V * sizeof(float));
    CHECK(k10s_logit_bitmask_f32(staged, V, staged, V, V, bm, BM_BYTES, NULL) == K10S_OK);
    CHECK(memcmp(staged, masked, (size_t)V * sizeof(float)) == 0);

    /* Verify fused K10 oracle vs independent full-vocab CPU reference (0-ULP memcmp == 0). */
    memset(dut_pkt, 0xA5, sizeof(dut_pkt));
    memset(ref_pkt, 0x00, sizeof(ref_pkt));
    CHECK(k10s_sample_top64_packet(logits, V, V, bm, BM_BYTES, sp, N_SP, &p,
                                   dut_pkt, sizeof(dut_pkt)) == K10S_OK);
    t_cpu_ref_sample_516(logits, V, bm, sp, N_SP, &p, ref_pkt);
    CHECK(memcmp(dut_pkt, ref_pkt, K10S_PACKET_BYTES) == 0);

    /* Verify staged k10s_apply_sparse_penalties_f32 -> unmasked sample matches fused packet. */
    memset(staged, 0xA5, (size_t)V * sizeof(float));
    CHECK(k10s_apply_sparse_penalties_f32(logits, V, staged, V, V, bm, BM_BYTES,
                                          sp, N_SP, &p) == K10S_OK);
    {
        k10s_params_t neutral = k10s_default_params();
        CHECK(k10s_sample_top64_packet(staged, V, V, NULL, 0u, NULL, 0u, &neutral,
                                       staged_pkt, sizeof(staged_pkt)) == K10S_OK);
        /* Token IDs and logit bytes [0..511] must be byte-identical. */
        CHECK(memcmp(dut_pkt, staged_pkt, K10S_PKT_OFF_META) == 0);
    }

    /* Decode packet and verify invariants. */
    CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
    CHECK(dec.valid_count == 64u);
    CHECK((dec.flags & K10S_META_FLAG_MASK_ENABLED) != 0u);
    CHECK((dec.flags & K10S_META_FLAG_SPARSE_APPLIED) != 0u);
    CHECK((dec.flags & K10S_META_FLAG_TRUNCATED) != 0u);
    CHECK((dec.flags & K10S_META_FLAG_PADDED) == 0u);
    /* Verify masked-out high bait (12345) is absent from top-64. */
    for (i = 0u; i < 64u; ++i) {
        CHECK(dec.token_ids[i] != 12345u);
    }

    /* Also verify unmasked full 262,144 vocab with 4,096 sparse entries vs CPU ref. */
    CHECK(k10s_sample_top64_packet(logits, V, V, NULL, 0u, sp, N_SP, &p,
                                   dut_pkt, sizeof(dut_pkt)) == K10S_OK);
    t_cpu_ref_sample_516(logits, V, NULL, sp, N_SP, &p, ref_pkt);
    CHECK(memcmp(dut_pkt, ref_pkt, K10S_PACKET_BYTES) == 0);
    CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
    CHECK(dec.token_ids[0] == 12345u);

    /* In-place k10s_apply_sparse_penalties_f32 matches out-of-place. */
    memcpy(masked, logits, (size_t)V * sizeof(float));
    CHECK(k10s_apply_sparse_penalties_f32(masked, V, masked, V, V, bm, BM_BYTES,
                                          sp, N_SP, &p) == K10S_OK);
    CHECK(memcmp(masked, staged, (size_t)V * sizeof(float)) == 0);

    free(logits);
    free(staged);
    free(masked);
    free(bm);
    free(sp);
}

/* ---- Test 3: Penalty Sign Semantics & Application Order ---- */

static void test_penalty_sign_and_order_semantics(void) {
    float logits[8] = {
        +2.0f,   /* 0: positive repeat + freq + pres + bias */
        -2.0f,   /* 1: negative repeat + freq + pres + bias */
        +0.0f,   /* 2: +0.0 repeat */
        -0.0f,   /* 3: -0.0 repeat */
        +4.0f,   /* 4: count=0 skips rep/freq/pres, still gets bias */
        +2.0f,   /* 5: rep=0.8 sign test via second run */
        -2.0f,   /* 6: rep=0.8 sign test via second run */
        +10.0f   /* 7: unpenalized control */
    };
    k10s_sparse_entry_t sp[5];
    k10s_params_t p;
    uint8_t dut_pkt[K10S_PACKET_BYTES];
    uint8_t ref_pkt[K10S_PACKET_BYTES];
    float out[8];

    p.rep_penalty = 1.25f;
    p.freq_penalty = 0.5f;
    p.presence_penalty = 0.25f;

    memset(sp, 0, sizeof(sp));
    sp[0].token_id = 0u; sp[0].count = 3u; sp[0].flags = K10S_SPARSE_F_MASK; sp[0].bias = 1.0f;
    sp[1].token_id = 1u; sp[1].count = 3u; sp[1].flags = K10S_SPARSE_F_MASK; sp[1].bias = 1.0f;
    sp[2].token_id = 2u; sp[2].count = 2u; sp[2].flags = K10S_SPARSE_F_REPEAT; sp[2].bias = 0.0f;
    sp[3].token_id = 3u; sp[3].count = 2u; sp[3].flags = K10S_SPARSE_F_REPEAT; sp[3].bias = 0.0f;
    sp[4].token_id = 4u; sp[4].count = 0u; sp[4].flags = K10S_SPARSE_F_MASK; sp[4].bias = -1.5f;

    CHECK(k10s_apply_sparse_penalties_f32(logits, 8u, out, 8u, 8u, NULL, 0u, sp, 5u, &p) == K10S_OK);
    /* Token 0: (+2.0 / 1.25) - (3 * 0.5) - 0.25 + 1.0 = 1.6 - 1.5 - 0.25 + 1.0 = 0.85 */
    CHECK(t_f32_bits(out[0]) == t_f32_bits(((2.0f / 1.25f) - (3.0f * 0.5f)) - 0.25f + 1.0f));
    /* Token 1: (-2.0 * 1.25) - (3 * 0.5) - 0.25 + 1.0 = -2.5 - 1.5 - 0.25 + 1.0 = -3.25 */
    CHECK(t_f32_bits(out[1]) == t_f32_bits(((-2.0f * 1.25f) - (3.0f * 0.5f)) - 0.25f + 1.0f));
    /* Tokens 2 & 3 canonicalized to +0.0f */
    CHECK(t_f32_bits(out[2]) == K10S_BITS_POS_ZERO);
    CHECK(t_f32_bits(out[3]) == K10S_BITS_POS_ZERO);
    /* Token 4: count=0 skips rep/freq/pres, applies bias only: 4.0 + (-1.5) = 2.5 */
    CHECK(t_f32_bits(out[4]) == t_f32_bits(2.5f));
    CHECK(t_f32_bits(out[7]) == t_f32_bits(10.0f));

    CHECK(k10s_sample_top64_packet(logits, 8u, 8u, NULL, 0u, sp, 5u, &p,
                                   dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
    t_cpu_ref_sample_516(logits, 8u, NULL, sp, 5u, &p, ref_pkt);
    CHECK(memcmp(dut_pkt, ref_pkt, K10S_PACKET_BYTES) == 0);

    /* Non-commutativity check: (+2.0/1.25)+1.0 = 2.6 != (2.0+1.0)/1.25 = 2.4. */
    {
        float one[1] = { 2.0f };
        float o1[1];
        k10s_sparse_entry_t e1 = { 0u, 1u, K10S_SPARSE_F_REPEAT | K10S_SPARSE_F_BIAS, 1.0f };
        k10s_params_t p1 = { 1.25f, 0.0f, 0.0f };
        CHECK(k10s_apply_sparse_penalties_f32(one, 1u, o1, 1u, 1u, NULL, 0u, &e1, 1u, &p1) == K10S_OK);
        CHECK(t_f32_bits(o1[0]) == t_f32_bits((2.0f / 1.25f) + 1.0f));
        CHECK(t_f32_bits(o1[0]) != t_f32_bits((2.0f + 1.0f) / 1.25f));
    }

    /* rep_penalty < 1.0 (0.8): +2.0/0.8 = +2.5, -2.0*0.8 = -1.6. */
    {
        k10s_params_t p_lt1 = { 0.8f, 0.0f, 0.0f };
        k10s_sparse_entry_t sp2[2] = {
            { 5u, 1u, K10S_SPARSE_F_REPEAT, 0.0f },
            { 6u, 1u, K10S_SPARSE_F_REPEAT, 0.0f }
        };
        CHECK(k10s_apply_sparse_penalties_f32(logits, 8u, out, 8u, 8u, NULL, 0u, sp2, 2u, &p_lt1) == K10S_OK);
        CHECK(t_f32_bits(out[5]) == t_f32_bits(2.0f / 0.8f));
        CHECK(t_f32_bits(out[6]) == t_f32_bits(-2.0f * 0.8f));
    }

    /* Negative freq_penalty (reward) and rep_penalty == 1.0 (neutral). */
    {
        k10s_params_t p_negf = { 1.0f, -0.5f, -0.25f };
        k10s_sparse_entry_t e = { 0u, 4u, K10S_SPARSE_F_REPEAT | K10S_SPARSE_F_FREQ | K10S_SPARSE_F_PRES, 0.0f };
        CHECK(k10s_apply_sparse_penalties_f32(logits, 8u, out, 8u, 8u, NULL, 0u, &e, 1u, &p_negf) == K10S_OK);
        /* 2.0 - (4 * -0.5) - (-0.25) = 4.25 */
        CHECK(t_f32_bits(out[0]) == t_f32_bits(4.25f));
    }

    /* Underflow to -0.0f canonicalizes to +0.0f. */
    {
        float tiny[1] = { -1e-20f };
        float tout[1] = { 0.0f };
        k10s_params_t pt = { 1e-30f, 0.0f, 0.0f };
        k10s_sparse_entry_t et = { 0u, 1u, K10S_SPARSE_F_REPEAT, 0.0f };
        CHECK(k10s_apply_sparse_penalties_f32(tiny, 1u, tout, 1u, 1u, NULL, 0u, &et, 1u, &pt) == K10S_OK);
        CHECK(t_f32_bits(tout[0]) == K10S_BITS_POS_ZERO);
    }

    /* Finite-input overflow to +Inf and -Inf (not NaN) stays valid and flagged. */
    {
        float ovf[2] = { 1e38f, -1e38f };
        k10s_params_t po = { 1.0f, 0.0f, 0.0f };
        k10s_sparse_entry_t eo[2] = {
            { 0u, 0u, K10S_SPARSE_F_BIAS, +3e38f },
            { 1u, 0u, K10S_SPARSE_F_BIAS, -3e38f }
        };
        k10s_packet_t dec;
        CHECK(k10s_sample_top64_packet(ovf, 2u, 2u, NULL, 0u, eo, 2u, &po,
                                       dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
        CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
        CHECK(dec.token_ids[0] == 0u && dec.logit_bits[0] == K10S_BITS_POS_INF);
        CHECK(dec.token_ids[1] == 1u && dec.logit_bits[1] == K10S_BITS_NEG_INF);
        CHECK((dec.flags & K10S_META_FLAG_POS_INF_SEEN) != 0u);
        CHECK((dec.flags & K10S_META_FLAG_NEG_INF_ALLOW) != 0u);
    }
}

/* ---- Test 4: Tie-Breaking (-0.0 == +0.0), Padding Boundaries, Non-Mult-of-8 Vocabs ---- */

static void test_tie_breaking_padding_and_edges(void) {
    k10s_params_t p = k10s_default_params();
    uint8_t dut_pkt[K10S_PACKET_BYTES];
    uint8_t ref_pkt[K10S_PACKET_BYTES];
    k10s_packet_t dec;
    uint32_t i;

    /* -0.0 == +0.0 tie-breaking in both orders. */
    {
        float l1[4] = { -0.0f, +0.0f, -0.0f, +0.0f };
        float l2[4] = { +0.0f, -0.0f, +0.0f, -0.0f };
        l1[0] = t_bits_f32(K10S_BITS_NEG_ZERO);
        l1[2] = t_bits_f32(K10S_BITS_NEG_ZERO);
        l2[1] = t_bits_f32(K10S_BITS_NEG_ZERO);
        l2[3] = t_bits_f32(K10S_BITS_NEG_ZERO);

        CHECK(k10s_sample_top64_packet(l1, 4u, 4u, NULL, 0u, NULL, 0u, &p,
                                       dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
        t_cpu_ref_sample_516(l1, 4u, NULL, NULL, 0u, &p, ref_pkt);
        CHECK(memcmp(dut_pkt, ref_pkt, K10S_PACKET_BYTES) == 0);
        CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
        for (i = 0u; i < 4u; ++i) {
            CHECK(dec.token_ids[i] == i);
            CHECK(dec.logit_bits[i] == K10S_BITS_POS_ZERO);
        }

        CHECK(k10s_sample_top64_packet(l2, 4u, 4u, NULL, 0u, NULL, 0u, &p,
                                       dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
        CHECK(memcmp(dut_pkt, ref_pkt, K10S_PACKET_BYTES) == 0);
    }

    /* Multi-way tie across 100 tokens picks lowest 64 ascending. */
    {
        float l100[100];
        for (i = 0u; i < 100u; ++i) {
            l100[i] = 3.25f;
        }
        CHECK(k10s_sample_top64_packet(l100, 100u, 100u, NULL, 0u, NULL, 0u, &p,
                                       dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
        t_cpu_ref_sample_516(l100, 100u, NULL, NULL, 0u, &p, ref_pkt);
        CHECK(memcmp(dut_pkt, ref_pkt, K10S_PACKET_BYTES) == 0);
        CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
        CHECK(dec.valid_count == 64u);
        for (i = 0u; i < 64u; ++i) {
            CHECK(dec.token_ids[i] == i);
        }
    }

    /* Padding boundary matrix: allowed = 1, 2, 17, 63, 64, 65. */
    {
        uint32_t counts[6] = { 1u, 2u, 17u, 63u, 64u, 65u };
        float l80[80];
        uint8_t bm10[10];
        size_t ci;

        for (i = 0u; i < 80u; ++i) {
            l80[i] = (float)i * 0.25f;
        }
        for (ci = 0u; ci < 6u; ++ci) {
            uint32_t k = counts[ci];
            uint32_t expected_valid = (k < 64u) ? k : 64u;
            memset(bm10, 0, sizeof(bm10));
            for (i = 0u; i < k; ++i) {
                t_set_bit(bm10, i, 1);
            }
            CHECK(k10s_sample_top64_packet(l80, 80u, 80u, bm10, sizeof(bm10), NULL, 0u, &p,
                                           dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
            t_cpu_ref_sample_516(l80, 80u, bm10, NULL, 0u, &p, ref_pkt);
            CHECK(memcmp(dut_pkt, ref_pkt, K10S_PACKET_BYTES) == 0);
            CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
            CHECK(dec.valid_count == expected_valid);
            CHECK(((dec.flags & K10S_META_FLAG_PADDED) != 0u) == (k < 64u));
            CHECK(((dec.flags & K10S_META_FLAG_TRUNCATED) != 0u) == (k > 64u));
            for (i = expected_valid; i < 64u; ++i) {
                CHECK(dec.token_ids[i] == K10S_TOKEN_PAD);
                CHECK(dec.logit_bits[i] == K10S_BITS_NEG_INF);
            }
        }
    }

    /* All allowed tokens equal -INFINITY: valid_count matches allowed_count, padded slots stay 0xFFFFFFFF. */
    {
        float lneg[5];
        uint8_t bm1 = 0x15u; /* tokens 0, 2, 4 allowed */
        for (i = 0u; i < 5u; ++i) {
            lneg[i] = t_bits_f32(K10S_BITS_NEG_INF);
        }
        CHECK(k10s_sample_top64_packet(lneg, 5u, 5u, &bm1, 1u, NULL, 0u, &p,
                                       dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
        CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
        CHECK(dec.valid_count == 3u);
        CHECK((dec.flags & K10S_META_FLAG_NEG_INF_ALLOW) != 0u);
        CHECK(dec.token_ids[0] == 0u && dec.token_ids[1] == 2u && dec.token_ids[2] == 4u);
        CHECK(dec.token_ids[3] == K10S_TOKEN_PAD && dec.logit_bits[3] == K10S_BITS_NEG_INF);
    }

    /* Non-multiple-of-8 vocab sizes ignore trailing garbage bits in final mask byte. */
    {
        uint32_t vocabs[5] = { 1u, 3u, 7u, 9u, 13u };
        size_t vi;
        for (vi = 0u; vi < 5u; ++vi) {
            uint32_t v = vocabs[vi];
            size_t bsz = k10s_bitmask_bytes(v);
            float lv[13];
            uint8_t bmv[2] = { 0xFFu, 0xFFu }; /* trailing bits set */
            for (i = 0u; i < v; ++i) {
                lv[i] = (float)(v - i);
            }
            CHECK(k10s_sample_top64_packet(lv, v, v, bmv, bsz, NULL, 0u, &p,
                                           dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
            t_cpu_ref_sample_516(lv, v, bmv, NULL, 0u, &p, ref_pkt);
            CHECK(memcmp(dut_pkt, ref_pkt, K10S_PACKET_BYTES) == 0);
            CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
            CHECK(dec.valid_count == v);
        }
    }

    /* +Inf tie-breaking ascending. */
    {
        float li[4] = { 1.0f, t_bits_f32(K10S_BITS_POS_INF), 5.0f, t_bits_f32(K10S_BITS_POS_INF) };
        CHECK(k10s_sample_top64_packet(li, 4u, 4u, NULL, 0u, NULL, 0u, &p,
                                       dut_pkt, K10S_PACKET_BYTES) == K10S_OK);
        CHECK(k10s_decode_packet_le(dut_pkt, K10S_PACKET_BYTES, &dec) == K10S_OK);
        CHECK(dec.token_ids[0] == 1u && dec.logit_bits[0] == K10S_BITS_POS_INF);
        CHECK(dec.token_ids[1] == 3u && dec.logit_bits[1] == K10S_BITS_POS_INF);
        CHECK((dec.flags & K10S_META_FLAG_POS_INF_SEEN) != 0u);
    }
}

/* ---- Test 5: Fail-Closed Negative Matrix (0xA5 Sentinel Untouched) ---- */

static void test_fail_closed_negative_matrix(void) {
    float ok_logits[8] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
    float out_f32[8];
    uint8_t ok_bm[1] = { 0xFFu };
    uint8_t zero_bm[1] = { 0x00u };
    uint8_t tail_only_bm[1] = { 0xF8u }; /* bits 3..7 only; invalid for vocab=3 */
    uint8_t pkt[K10S_PACKET_BYTES];
    uint8_t valid_pkt[K10S_PACKET_BYTES];
    k10s_params_t p = k10s_default_params();
    k10s_packet_t dec;
    uint32_t allowed_sentinel = 0xA5A5A5A5u;

    /* Helper macro resets pkt to 0xA5 and asserts exact status + untouched sentinel. */
#define EXPECT_FAIL_PKT(expected_st, call) do { \
    k10s_status_t _st; \
    memset(pkt, 0xA5, sizeof(pkt)); \
    _st = (call); \
    CHECK(_st == (expected_st)); \
    CHECK(t_all_byte(pkt, sizeof(pkt), 0xA5)); \
} while (0)

    /* NULL checks */
    EXPECT_FAIL_PKT(K10S_ERR_NULL,
        k10s_sample_top64_packet(NULL, 8u, 8u, ok_bm, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));
    EXPECT_FAIL_PKT(K10S_ERR_NULL,
        k10s_sample_top64_packet(ok_logits, 8u, 8u, ok_bm, 1u, NULL, 0u, NULL, pkt, sizeof(pkt)));
    CHECK(k10s_sample_top64_packet(ok_logits, 8u, 8u, ok_bm, 1u, NULL, 0u, &p, NULL, sizeof(pkt)) == K10S_ERR_NULL);
    EXPECT_FAIL_PKT(K10S_ERR_NULL,
        k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));
    EXPECT_FAIL_PKT(K10S_ERR_NULL,
        k10s_sample_top64_packet(ok_logits, 8u, 8u, ok_bm, 1u, NULL, 1u, &p, pkt, sizeof(pkt)));

    /* Bad vocab_size */
    EXPECT_FAIL_PKT(K10S_ERR_BAD_VOCAB,
        k10s_sample_top64_packet(ok_logits, 8u, 0u, ok_bm, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));
    EXPECT_FAIL_PKT(K10S_ERR_BAD_VOCAB,
        k10s_sample_top64_packet(ok_logits, 262145u, 262145u, ok_bm, 32768u, NULL, 0u, &p, pkt, sizeof(pkt)));
    EXPECT_FAIL_PKT(K10S_ERR_BAD_VOCAB,
        k10s_sample_top64_packet(ok_logits, 8u, 0xFFFFFFFFu, ok_bm, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));

    /* Buffer truncation / oversized bitmask */
    EXPECT_FAIL_PKT(K10S_ERR_BUF_TOO_SMALL,
        k10s_sample_top64_packet(ok_logits, 7u, 8u, ok_bm, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));
    EXPECT_FAIL_PKT(K10S_ERR_BUF_TOO_SMALL,
        k10s_sample_top64_packet(ok_logits, 8u, 8u, ok_bm, 1u, NULL, 0u, &p, pkt, 515u));
    EXPECT_FAIL_PKT(K10S_ERR_BUF_TOO_SMALL,
        k10s_sample_top64_packet(ok_logits, 8u, 8u, ok_bm, 1u, NULL, 0u, &p, pkt, 0u));
    EXPECT_FAIL_PKT(K10S_ERR_BITMASK_LEN,
        k10s_sample_top64_packet(ok_logits, 8u, 8u, ok_bm, 0u, NULL, 0u, &p, pkt, sizeof(pkt)));
    EXPECT_FAIL_PKT(K10S_ERR_BITMASK_LEN,
        k10s_sample_top64_packet(ok_logits, 8u, 8u, ok_bm, 32769u, NULL, 0u, &p, pkt, sizeof(pkt)));
    {
        uint8_t bm9[1] = { 0xFFu };
        float l9[9] = { 0 };
        EXPECT_FAIL_PKT(K10S_ERR_BITMASK_LEN,
            k10s_sample_top64_packet(l9, 9u, 9u, bm9, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));
    }
    {
        uint8_t *bm_trunc = (uint8_t *)calloc(32767u, 1u);
        float *l_max = (float *)calloc(262144u, sizeof(float));
        CHECK(bm_trunc != NULL && l_max != NULL);
        if (bm_trunc && l_max) {
            bm_trunc[0] = 0x01u;
            EXPECT_FAIL_PKT(K10S_ERR_BITMASK_LEN,
                k10s_sample_top64_packet(l_max, 262144u, 262144u, bm_trunc, 32767u, NULL, 0u, &p, pkt, sizeof(pkt)));
        }
        free(bm_trunc);
        free(l_max);
    }

    /* All-zero & trailing-bits-only masks */
    EXPECT_FAIL_PKT(K10S_ERR_EMPTY_MASK,
        k10s_sample_top64_packet(ok_logits, 8u, 8u, zero_bm, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));
    EXPECT_FAIL_PKT(K10S_ERR_EMPTY_MASK,
        k10s_sample_top64_packet(ok_logits, 8u, 3u, tail_only_bm, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));
    {
        uint8_t *z32 = (uint8_t *)calloc(32768u, 1u);
        float *l_max = (float *)calloc(262144u, sizeof(float));
        CHECK(z32 != NULL && l_max != NULL);
        if (z32 && l_max) {
            EXPECT_FAIL_PKT(K10S_ERR_EMPTY_MASK,
                k10s_sample_top64_packet(l_max, 262144u, 262144u, z32, 32768u, NULL, 0u, &p, pkt, sizeof(pkt)));
        }
        free(z32);
        free(l_max);
    }

    /* NaN logits: qNaN, -qNaN, sNaN, and NaN on masked-out token */
    {
        uint32_t nan_patterns[3] = { 0x7FC00000u, 0xFFC00000u, 0x7F800001u };
        size_t ni;
        for (ni = 0u; ni < 3u; ++ni) {
            float nl[8];
            uint8_t bm_mask3 = 0xF7u; /* bit 3 masked out */
            memcpy(nl, ok_logits, sizeof(nl));
            nl[3] = t_bits_f32(nan_patterns[ni]);
            EXPECT_FAIL_PKT(K10S_ERR_NAN_LOGIT,
                k10s_sample_top64_packet(nl, 8u, 8u, &bm_mask3, 1u, NULL, 0u, &p, pkt, sizeof(pkt)));
        }
    }

    /* Post-transform NaN: (+Inf) - (+Inf) from finite huge freq_penalty * count */
    {
        float inf_l[2] = { 1.0f, t_bits_f32(K10S_BITS_POS_INF) };
        k10s_params_t p_huge = { 1.0f, 1e38f, 0.0f };
        k10s_sparse_entry_t e_huge = { 1u, 100u, K10S_SPARSE_F_FREQ, 0.0f };
        EXPECT_FAIL_PKT(K10S_ERR_NAN_LOGIT,
            k10s_sample_top64_packet(inf_l, 2u, 2u, NULL, 0u, &e_huge, 1u, &p_huge, pkt, sizeof(pkt)));

        /* Same post-transform NaN on in-place k10s_apply_sparse_penalties_f32 leaves input untouched. */
        {
            float saved[2];
            memcpy(saved, inf_l, sizeof(saved));
            CHECK(k10s_apply_sparse_penalties_f32(inf_l, 2u, inf_l, 2u, 2u, NULL, 0u,
                                                  &e_huge, 1u, &p_huge) == K10S_ERR_NAN_LOGIT);
            CHECK(memcmp(inf_l, saved, sizeof(saved)) == 0);
        }
    }

    /* Invalid global penalties */
    {
        float bad_reps[6] = {
            0.0f,
            t_bits_f32(K10S_BITS_NEG_ZERO),
            -1.0f,
            t_bits_f32(0x7FC00000u),
            t_bits_f32(K10S_BITS_POS_INF),
            t_bits_f32(K10S_BITS_NEG_INF)
        };
        float bad_nonfin[3] = {
            t_bits_f32(0x7FC00000u),
            t_bits_f32(K10S_BITS_POS_INF),
            t_bits_f32(K10S_BITS_NEG_INF)
        };
        size_t i;
        for (i = 0u; i < 6u; ++i) {
            k10s_params_t bp = { bad_reps[i], 0.0f, 0.0f };
            EXPECT_FAIL_PKT(K10S_ERR_BAD_PENALTY,
                k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, NULL, 0u, &bp, pkt, sizeof(pkt)));
        }
        for (i = 0u; i < 3u; ++i) {
            k10s_params_t bf = { 1.0f, bad_nonfin[i], 0.0f };
            k10s_params_t bpr = { 1.0f, 0.0f, bad_nonfin[i] };
            k10s_sparse_entry_t bb_set = { 0u, 0u, K10S_SPARSE_F_BIAS, bad_nonfin[i] };
            k10s_sparse_entry_t bb_unset = { 0u, 0u, 0u, bad_nonfin[i] };
            EXPECT_FAIL_PKT(K10S_ERR_BAD_PENALTY,
                k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, NULL, 0u, &bf, pkt, sizeof(pkt)));
            EXPECT_FAIL_PKT(K10S_ERR_BAD_PENALTY,
                k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, NULL, 0u, &bpr, pkt, sizeof(pkt)));
            EXPECT_FAIL_PKT(K10S_ERR_BAD_PENALTY,
                k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, &bb_set, 1u, &p, pkt, sizeof(pkt)));
            EXPECT_FAIL_PKT(K10S_ERR_BAD_PENALTY,
                k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, &bb_unset, 1u, &p, pkt, sizeof(pkt)));
        }
    }

    /* Sparse errors: overflow (4097), duplicate, unsorted, OOB, unknown flags */
    {
        k10s_sparse_entry_t *ov = (k10s_sparse_entry_t *)calloc(4097u, sizeof(k10s_sparse_entry_t));
        k10s_sparse_entry_t dup[2] = { { 2u, 1u, K10S_SPARSE_F_PRES, 0.0f }, { 2u, 1u, K10S_SPARSE_F_BIAS, 1.0f } };
        k10s_sparse_entry_t uns[2] = { { 5u, 1u, K10S_SPARSE_F_PRES, 0.0f }, { 4u, 1u, K10S_SPARSE_F_PRES, 0.0f } };
        k10s_sparse_entry_t oob1 = { 8u, 1u, K10S_SPARSE_F_PRES, 0.0f };
        k10s_sparse_entry_t oob2 = { 0xFFFFFFFFu, 1u, K10S_SPARSE_F_PRES, 0.0f };
        k10s_sparse_entry_t badf = { 1u, 1u, 0x10u, 0.0f };
        CHECK(ov != NULL);
        if (ov) {
            EXPECT_FAIL_PKT(K10S_ERR_SPARSE_OVERFLOW,
                k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, ov, 4097u, &p, pkt, sizeof(pkt)));
        }
        free(ov);
        EXPECT_FAIL_PKT(K10S_ERR_SPARSE_ORDER,
            k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, dup, 2u, &p, pkt, sizeof(pkt)));
        EXPECT_FAIL_PKT(K10S_ERR_SPARSE_ORDER,
            k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, uns, 2u, &p, pkt, sizeof(pkt)));
        EXPECT_FAIL_PKT(K10S_ERR_SPARSE_OOB,
            k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, &oob1, 1u, &p, pkt, sizeof(pkt)));
        EXPECT_FAIL_PKT(K10S_ERR_SPARSE_OOB,
            k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, &oob2, 1u, &p, pkt, sizeof(pkt)));
        EXPECT_FAIL_PKT(K10S_ERR_BAD_FLAGS,
            k10s_sample_top64_packet(ok_logits, 8u, 8u, NULL, 0u, &badf, 1u, &p, pkt, sizeof(pkt)));
    }

    /* k10s_logit_bitmask_f32 negative checks keep out_f32 (0xA5) & allowed_sentinel untouched. */
    memset(out_f32, 0xA5, sizeof(out_f32));
    CHECK(k10s_logit_bitmask_f32(ok_logits, 8u, out_f32, 8u, 8u, NULL, 0u, &allowed_sentinel) == K10S_ERR_NULL);
    CHECK(k10s_logit_bitmask_f32(ok_logits, 8u, out_f32, 8u, 8u, zero_bm, 1u, &allowed_sentinel) == K10S_ERR_EMPTY_MASK);
    CHECK(k10s_logit_bitmask_f32(ok_logits, 8u, out_f32, 7u, 8u, ok_bm, 1u, &allowed_sentinel) == K10S_ERR_BUF_TOO_SMALL);
    {
        float nl[8];
        memcpy(nl, ok_logits, sizeof(nl));
        nl[7] = t_bits_f32(0x7FC00000u);
        CHECK(k10s_logit_bitmask_f32(nl, 8u, out_f32, 8u, 8u, ok_bm, 1u, &allowed_sentinel) == K10S_ERR_NAN_LOGIT);
        CHECK(t_all_byte((const uint8_t *)out_f32, sizeof(out_f32), 0xA5));
        CHECK(allowed_sentinel == 0xA5A5A5A5u);
        /* In-place NaN on last element leaves element 0..6 untouched too. */
        CHECK(k10s_logit_bitmask_f32(nl, 8u, nl, 8u, 8u, ok_bm, 1u, &allowed_sentinel) == K10S_ERR_NAN_LOGIT);
        CHECK(t_f32_bits(nl[0]) == t_f32_bits(ok_logits[0]));
    }

    /* k10s_apply_sparse_penalties_f32 negative checks keep out_f32 (0xA5) untouched. */
    memset(out_f32, 0xA5, sizeof(out_f32));
    CHECK(k10s_apply_sparse_penalties_f32(ok_logits, 8u, out_f32, 7u, 8u, NULL, 0u, NULL, 0u, &p) == K10S_ERR_BUF_TOO_SMALL);
    CHECK(k10s_apply_sparse_penalties_f32(ok_logits, 8u, out_f32, 8u, 8u, zero_bm, 1u, NULL, 0u, &p) == K10S_ERR_EMPTY_MASK);
    CHECK(t_all_byte((const uint8_t *)out_f32, sizeof(out_f32), 0xA5));

    /* k10s_decode_packet_le tampered packet matrix keeps dec (0xA5) untouched. */
    CHECK(k10s_sample_top64_packet(ok_logits, 8u, 8u, ok_bm, 1u, NULL, 0u, &p,
                                   valid_pkt, sizeof(valid_pkt)) == K10S_OK);
#define EXPECT_BAD_DEC(mut_code) do { \
    uint8_t bad_p[K10S_PACKET_BYTES]; \
    memcpy(bad_p, valid_pkt, K10S_PACKET_BYTES); \
    mut_code; \
    memset(&dec, 0xA5, sizeof(dec)); \
    CHECK(k10s_decode_packet_le(bad_p, sizeof(bad_p), &dec) == K10S_ERR_BAD_PACKET); \
    CHECK(t_all_byte((const uint8_t *)&dec, sizeof(dec), 0xA5)); \
} while (0)

    memset(&dec, 0xA5, sizeof(dec));
    CHECK(k10s_decode_packet_le(NULL, 516u, &dec) == K10S_ERR_NULL);
    CHECK(k10s_decode_packet_le(valid_pkt, 516u, NULL) == K10S_ERR_NULL);
    CHECK(k10s_decode_packet_le(valid_pkt, 515u, &dec) == K10S_ERR_BUF_TOO_SMALL);
    CHECK(t_all_byte((const uint8_t *)&dec, sizeof(dec), 0xA5));

    EXPECT_BAD_DEC(bad_p[512] = 0u);                                    /* valid_count = 0 */
    EXPECT_BAD_DEC(bad_p[512] = 65u);                                   /* valid_count = 65 */
    EXPECT_BAD_DEC(bad_p[513] |= 0x80u);                                /* unknown flag bit */
    EXPECT_BAD_DEC(bad_p[513] &= (uint8_t)(~K10S_META_FLAG_PADDED));    /* missing PADDED */
    EXPECT_BAD_DEC(bad_p[513] |= K10S_META_FLAG_TRUNCATED);             /* TRUNCATED w/ <64 */
    EXPECT_BAD_DEC(bad_p[514] = 2u);                                    /* bad version */
    EXPECT_BAD_DEC(bad_p[515] = 1u);                                    /* nonzero reserved */
    EXPECT_BAD_DEC(t_store_le32(bad_p + 0u, K10S_TOKEN_PAD));           /* pad tok in valid slot */
    EXPECT_BAD_DEC(t_store_le32(bad_p + 0u, K10S_MAX_VOCAB));           /* OOB tok in valid slot */
    EXPECT_BAD_DEC(t_store_le32(bad_p + 256u, 0x7FC00000u));            /* NaN in valid slot */
    EXPECT_BAD_DEC(t_store_le32(bad_p + 256u, K10S_BITS_NEG_ZERO));     /* -0.0 non-canonical */
    EXPECT_BAD_DEC(t_store_le32(bad_p + 256u, K10S_BITS_POS_INF));      /* +Inf without flag */
    EXPECT_BAD_DEC(t_store_le32(bad_p + 256u + 28u, K10S_BITS_NEG_INF));/* -Inf without flag */
    EXPECT_BAD_DEC(t_store_le32(bad_p + 256u, t_f32_bits(1.0f)));       /* unsorted logits */
    EXPECT_BAD_DEC({                                                    /* tie wrong token order */
        t_store_le32(bad_p + 0u, 7u);
        t_store_le32(bad_p + 4u, 6u);
        t_store_le32(bad_p + 256u, t_f32_bits(8.0f));
        t_store_le32(bad_p + 260u, t_f32_bits(8.0f));
    });
    EXPECT_BAD_DEC(t_store_le32(bad_p + 32u, 123u));                    /* bad pad token */
    EXPECT_BAD_DEC(t_store_le32(bad_p + 256u + 32u, 0u));               /* bad pad logit */

    /* PADDED set when valid_count == 64 rejected. */
    {
        float l64[64];
        uint8_t p64[K10S_PACKET_BYTES];
        uint32_t i;
        for (i = 0u; i < 64u; ++i) {
            l64[i] = (float)(64u - i);
        }
        CHECK(k10s_sample_top64_packet(l64, 64u, 64u, NULL, 0u, NULL, 0u, &p, p64, sizeof(p64)) == K10S_OK);
        p64[513] |= K10S_META_FLAG_PADDED;
        memset(&dec, 0xA5, sizeof(dec));
        CHECK(k10s_decode_packet_le(p64, sizeof(p64), &dec) == K10S_ERR_BAD_PACKET);
        CHECK(t_all_byte((const uint8_t *)&dec, sizeof(dec), 0xA5));
    }

#undef EXPECT_BAD_DEC
#undef EXPECT_FAIL_PKT
}

int main(void) {
    printf("k10_gpu_sampler_ref test suite\n");
    RUN_TEST(test_packet_layout_and_le_roundtrip);
    RUN_TEST(test_full_vocab_262k_sparse_4096_parity);
    RUN_TEST(test_penalty_sign_and_order_semantics);
    RUN_TEST(test_tie_breaking_padding_and_edges);
    RUN_TEST(test_fail_closed_negative_matrix);
    printf("SUMMARY: tests=%lu checks=%lu failures=%lu\n", g_tests, g_checks, g_failures);
    return (g_failures == 0ul) ? 0 : 1;
}
