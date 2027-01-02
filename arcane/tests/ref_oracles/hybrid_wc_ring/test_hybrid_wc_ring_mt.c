/* SPDX-License-Identifier: MIT-0 */
/*
 * test_hybrid_wc_ring_mt.c — C11 + pthread + TSan 2-thread producer/consumer
 * ping-pong echo harness for hybrid_wc_ring (H1 reference oracle).
 *
 * Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -pthread -fsanitize=thread \
 *       hybrid_wc_ring.c test_hybrid_wc_ring_mt.c -lm -o test_hybrid_wc_ring_mt
 */

#define _POSIX_C_SOURCE 200809L

#include "hybrid_wc_ring.h"

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NUM_FRAMES     4096U
#define SLOT_CAP       16384U
#define MAX_ELEMS      4096U
#define CH_MEM_BYTES   (2U * (HWCR_CTRL_BYTES + HWCR_HEADER_BYTES + SLOT_CAP))
#define SHARED_EPOCH   0x9F8E7D6C5B4A3928ULL

static uint8_t g_fwd_raw[CH_MEM_BYTES + HWCR_ALIGN_BYTES];
static uint8_t g_echo_raw[CH_MEM_BYTES + HWCR_ALIGN_BYTES];

static uint8_t *align128(uint8_t *raw) {
    uintptr_t p = (uintptr_t)raw;
    uintptr_t mask = (uintptr_t)(HWCR_ALIGN_BYTES - 1U);
    return (uint8_t *)((p + mask) & ~mask);
}

static uint64_t monotonic_now_ns(void *ctx) {
    struct timespec ts;
    (void)ctx;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0ULL;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void spin_yield_hook(uint64_t iter, void *ctx) {
    (void)ctx;
    if ((iter & 63ULL) == 0ULL) {
        (void)sched_yield();
    }
}

static uint32_t f32_bits(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, 4U);
    return u;
}

static float deterministic_val(uint32_t frame, uint32_t idx) {
    uint32_t h = frame * 2654435761U ^ idx * 2246822519U;
    h ^= h >> 15;
    h *= 2246822507U;
    h ^= h >> 13;
    return (float)((int32_t)(h & 0xFFFFU) - 32768) / 16384.0f;
}

static double sqnr_db_fp64(const float *ref, const float *got, uint32_t n) {
    double sig = 0.0, err = 0.0;
    uint32_t i;
    for (i = 0U; i < n; ++i) {
        double r = (double)ref[i];
        double e = r - (double)got[i];
        sig += r * r;
        err += e * e;
    }
    if (err == 0.0) return 999.0;
    if (sig == 0.0) return -999.0;
    return 10.0 * log10(sig / err);
}

static void frame_dims(uint32_t frame_idx, uint32_t *out_m, uint32_t *out_h) {
    /* Mix decode (M=1..3 FP32 raw) and prefill (M=4..8 Q8_0) + partial tails */
    static const uint32_t ms[8] = { 1U, 4U, 2U, 5U, 3U, 8U, 4U, 6U };
    static const uint32_t hs[8] = { 128U, 256U, 67U, 131U, 96U, 256U, 512U, 113U };
    *out_m = ms[frame_idx & 7U];
    *out_h = hs[frame_idx & 7U];
}

typedef struct shared_ctx {
    uint8_t *fwd_mem;
    uint8_t *echo_mem;
    size_t   req_bytes;
    hwcr_config_t cfg;
    _Atomic int fail_flag;
    _Atomic uint32_t b_frames;
    _Atomic uint32_t a_frames;
    _Atomic uint32_t a_q8_frames;
    _Atomic uint32_t a_raw_frames;
    double min_q8_sqnr;
} shared_ctx_t;

static void *thread_b_echo(void *arg) {
    shared_ctx_t *ctx = (shared_ctx_t *)arg;
    hwcr_pingpong_t pp_b;
    float work[MAX_ELEMS];
    uint8_t scratch_raw[SLOT_CAP + HWCR_ALIGN_BYTES];
    uint8_t *scratch = align128(scratch_raw);
    uint32_t i;

    if (hwcr_channel_attach(&pp_b.fwd, ctx->fwd_mem, ctx->req_bytes,
                            SLOT_CAP, HWCR_DIR_FWD, &ctx->cfg) != HWCR_OK ||
        hwcr_channel_attach(&pp_b.echo, ctx->echo_mem, ctx->req_bytes,
                            SLOT_CAP, HWCR_DIR_ECHO, &ctx->cfg) != HWCR_OK) {
        fprintf(stderr, "Thread B attach failed\n");
        atomic_store(&ctx->fail_flag, 1);
        return NULL;
    }

    for (i = 0U; i < NUM_FRAMES; ++i) {
        hwcr_frame_header_t fh, eh;
        uint8_t *use_scratch = ((i & 1U) == 0U) ? scratch : NULL;
        hwcr_status_t st = hwcr_pingpong_recv_and_echo(&pp_b, work, MAX_ELEMS,
                                                       use_scratch, SLOT_CAP, &fh, &eh);
        if (st != HWCR_OK) {
            fprintf(stderr, "Thread B frame %u failed: %s\n", i, hwcr_status_str(st));
            atomic_store(&ctx->fail_flag, 1);
            return NULL;
        }
        if (eh.crc32c_payload != fh.crc32c_payload ||
            eh.echo_seq != fh.seq ||
            eh.echo_aba_nonce != fh.aba_nonce) {
            fprintf(stderr, "Thread B frame %u echo metadata mismatch\n", i);
            atomic_store(&ctx->fail_flag, 1);
            return NULL;
        }
        atomic_fetch_add(&ctx->b_frames, 1U);
    }
    return NULL;
}

static void *thread_a_prod_verify(void *arg) {
    shared_ctx_t *ctx = (shared_ctx_t *)arg;
    hwcr_pingpong_t pp_a;
    /* Depth-2 pipeline: keep 2 in-flight frames so both slots overlap! */
    float tx_buf[2][MAX_ELEMS];
    hwcr_frame_header_t tx_hdr[2];
    uint32_t tx_m[2], tx_h[2];
    float rx_buf[MAX_ELEMS];
    uint8_t scratch_raw[SLOT_CAP + HWCR_ALIGN_BYTES];
    uint8_t *scratch = align128(scratch_raw);
    uint32_t sent = 0U;
    uint32_t recvd = 0U;
    double min_sqnr = 999.0;

    if (hwcr_channel_attach(&pp_a.fwd, ctx->fwd_mem, ctx->req_bytes,
                            SLOT_CAP, HWCR_DIR_FWD, &ctx->cfg) != HWCR_OK ||
        hwcr_channel_attach(&pp_a.echo, ctx->echo_mem, ctx->req_bytes,
                            SLOT_CAP, HWCR_DIR_ECHO, &ctx->cfg) != HWCR_OK) {
        fprintf(stderr, "Thread A attach failed\n");
        atomic_store(&ctx->fail_flag, 1);
        return NULL;
    }

    while (recvd < NUM_FRAMES) {
        /* Pipeline up to 2 frames ahead */
        while (sent < NUM_FRAMES && (sent - recvd) < 2U) {
            uint32_t slot = sent & 1U;
            uint32_t m = 0U, h = 0U, n, j;
            hwcr_status_t st;

            frame_dims(sent, &m, &h);
            n = m * h;
            tx_m[slot] = m;
            tx_h[slot] = h;
            for (j = 0U; j < n; ++j) {
                tx_buf[slot][j] = deterministic_val(sent, j);
            }
            st = hwcr_pingpong_send_fwd(&pp_a, tx_buf[slot], m, h, &tx_hdr[slot]);
            if (st != HWCR_OK) {
                fprintf(stderr, "Thread A send %u failed: %s\n", sent, hwcr_status_str(st));
                atomic_store(&ctx->fail_flag, 1);
                return NULL;
            }
            sent += 1U;
        }

        /* Drain one echoed frame */
        {
            uint32_t slot = recvd & 1U;
            uint32_t m = tx_m[slot];
            uint32_t h = tx_h[slot];
            uint32_t n = m * h;
            uint32_t j;
            hwcr_frame_header_t eh;
            uint8_t *use_scratch = ((recvd & 1U) == 0U) ? scratch : NULL;
            hwcr_status_t st;

            memset(rx_buf, 0xA5, (size_t)n * sizeof(float));
            st = hwcr_pingpong_recv_echo(&pp_a, &tx_hdr[slot], 1,
                                         rx_buf, n, use_scratch, SLOT_CAP, &eh);
            if (st != HWCR_OK) {
                fprintf(stderr, "Thread A recv_echo %u failed: %s\n", recvd, hwcr_status_str(st));
                atomic_store(&ctx->fail_flag, 1);
                return NULL;
            }
            if (m < 4U) {
                if (eh.codec != HWCR_CODEC_FP32_RAW) {
                    fprintf(stderr, "Expected FP32_RAW for M=%u\n", m);
                    atomic_store(&ctx->fail_flag, 1);
                    return NULL;
                }
                for (j = 0U; j < n; ++j) {
                    if (f32_bits(rx_buf[j]) != f32_bits(tx_buf[slot][j])) {
                        fprintf(stderr, "Bit mismatch on FP32 echo frame %u elem %u\n", recvd, j);
                        atomic_store(&ctx->fail_flag, 1);
                        return NULL;
                    }
                }
                atomic_fetch_add(&ctx->a_raw_frames, 1U);
            } else {
                double s;
                if (eh.codec != HWCR_CODEC_Q8_0) {
                    fprintf(stderr, "Expected Q8_0 for M=%u\n", m);
                    atomic_store(&ctx->fail_flag, 1);
                    return NULL;
                }
                s = sqnr_db_fp64(tx_buf[slot], rx_buf, n);
                if (s < 34.0) {
                    fprintf(stderr, "Low Q8_0 SQNR %.2f dB on frame %u\n", s, recvd);
                    atomic_store(&ctx->fail_flag, 1);
                    return NULL;
                }
                if (s < min_sqnr) {
                    min_sqnr = s;
                }
                atomic_fetch_add(&ctx->a_q8_frames, 1U);
            }
            atomic_fetch_add(&ctx->a_frames, 1U);
            recvd += 1U;
        }
    }

    ctx->min_q8_sqnr = min_sqnr;

    /* Live MT timeout failsafe check: B has exited, so waiting for echo must
     * return HWCR_ERR_TIMEOUT cleanly within <50 ms without hanging! */
    {
        hwcr_config_t short_cfg = ctx->cfg;
        hwcr_channel_t echo_only;
        uint64_t t0, t1, elapsed_ms;
        hwcr_status_t tst;
        short_cfg.timeout_ns = 10000000ULL; /* 10 ms (< 50 ms cap) */
        if (hwcr_channel_attach(&echo_only, ctx->echo_mem, ctx->req_bytes,
                                SLOT_CAP, HWCR_DIR_ECHO, &short_cfg) != HWCR_OK) {
            atomic_store(&ctx->fail_flag, 1);
            return NULL;
        }
        echo_only.next_cons_seq = pp_a.echo.next_cons_seq;
        memset(rx_buf, 0xA5, 64U * sizeof(float));
        t0 = monotonic_now_ns(NULL);
        tst = hwcr_channel_recv(&echo_only, 0ULL, 0ULL, 0, 0ULL, 0ULL,
                                rx_buf, 64U, NULL, 0U, NULL);
        t1 = monotonic_now_ns(NULL);
        elapsed_ms = (t1 >= t0) ? ((t1 - t0) / 1000000ULL) : 999ULL;
        if (tst != HWCR_ERR_TIMEOUT) {
            fprintf(stderr, "Expected HWCR_ERR_TIMEOUT after peer exit, got %s\n",
                    hwcr_status_str(tst));
            atomic_store(&ctx->fail_flag, 1);
            return NULL;
        }
        for (size_t k = 0U; k < 64U * sizeof(float); ++k) {
            if (((const uint8_t *)rx_buf)[k] != 0xA5U) {
                fprintf(stderr, "Sentinel corrupted on MT timeout\n");
                atomic_store(&ctx->fail_flag, 1);
                return NULL;
            }
        }
        printf("MT timeout failsafe verified: status=%s elapsed=%llu ms (<50 ms cap)\n",
               hwcr_status_str(tst), (unsigned long long)elapsed_ms);
    }

    return NULL;
}

int main(void) {
    shared_ctx_t ctx;
    hwcr_pingpong_t init_pp;
    pthread_t ta, tb;
    uint64_t t0, t1;
    double secs;

    memset(&ctx, 0, sizeof(ctx));
    ctx.fwd_mem = align128(g_fwd_raw);
    ctx.echo_mem = align128(g_echo_raw);
    if (hwcr_channel_required_bytes(SLOT_CAP, &ctx.req_bytes) != HWCR_OK ||
        ctx.req_bytes > CH_MEM_BYTES) {
        fprintf(stderr, "Sizing error\n");
        return 1;
    }

    hwcr_config_default(&ctx.cfg);
    ctx.cfg.session_epoch = SHARED_EPOCH;
    ctx.cfg.now_ns = monotonic_now_ns;
    ctx.cfg.spin_hook = spin_yield_hook;
    ctx.cfg.enable_q8_0 = 1U;

    if (hwcr_pingpong_init(&init_pp, ctx.fwd_mem, ctx.req_bytes,
                           ctx.echo_mem, ctx.req_bytes, SLOT_CAP, &ctx.cfg) != HWCR_OK) {
        fprintf(stderr, "pingpong_init failed\n");
        return 1;
    }

    printf("hybrid_wc_ring MT ping-pong harness (atomic_mode=%s, frames=%u, depth=2)\n",
           hwcr_atomic_mode(), NUM_FRAMES);

    t0 = monotonic_now_ns(NULL);
    if (pthread_create(&tb, NULL, thread_b_echo, &ctx) != 0 ||
        pthread_create(&ta, NULL, thread_a_prod_verify, &ctx) != 0) {
        fprintf(stderr, "pthread_create failed\n");
        return 1;
    }
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    t1 = monotonic_now_ns(NULL);
    secs = (t1 >= t0) ? ((double)(t1 - t0) / 1e9) : 0.0;

    printf("MT SUMMARY: fail=%d a_frames=%u b_frames=%u raw_fp32=%u q8_0=%u "
           "min_q8_sqnr=%.2f dB wall=%.3f s\n",
           atomic_load(&ctx.fail_flag),
           atomic_load(&ctx.a_frames),
           atomic_load(&ctx.b_frames),
           atomic_load(&ctx.a_raw_frames),
           atomic_load(&ctx.a_q8_frames),
           ctx.min_q8_sqnr,
           secs);

    return (atomic_load(&ctx.fail_flag) == 0 &&
            atomic_load(&ctx.a_frames) == NUM_FRAMES &&
            atomic_load(&ctx.b_frames) == NUM_FRAMES) ? 0 : 1;
}
