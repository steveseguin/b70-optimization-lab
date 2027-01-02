/*
 * SPDX-License-Identifier: MIT-0
 *
 * test_k9_prewarm_lru.c — Exhaustive verification harness for BACKLOG K9
 * (k9_prewarm_lru.{h,c}):
 *   1. Pre-warm admission exact boundaries (table + 4 GiB - 1 B skips,
 *      exact allows), overflow guards (UINT64_MAX), zero/bad config guards,
 *      hysteresis & immediate decode-pressure cancellation, short-read
 *      re-alignment, chunk bounds, and LM4 DFlash warning.
 *   2. Non-polluting dual-position O(1) LRU unit tests, pin/unpin, overflow
 *      guards, zero-probation 1-slot fallback & strict bypass, repeated-hit
 *      promotion, and 20,000-op deterministic fuzz verifying all invariants
 *      after every single operation.
 *   3. Head-to-head 16K prompt-sweep replay comparing naive-LRU
 *      (chunk-by-chunk & layer-by-layer) vs K9 non-polluting layer-by-layer.
 *      All simulated savings are explicitly marked [MODEL_ASSUMPTION].
 *   4. Overflow-safe permille comparison & string-table checks.
 */

#include "k9_prewarm_lru.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_checks = 0u;
static uint64_t g_failures = 0u;
static uint64_t g_tests = 0u;

#define CHECK(expr)                                                          \
    do {                                                                     \
        g_checks++;                                                          \
        if (!(expr)) {                                                       \
            g_failures++;                                                    \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr);\
        }                                                                    \
    } while (0)

#define CHECK_EQ_U64(got, exp)                                               \
    do {                                                                     \
        uint64_t got_ = (uint64_t)(got);                                     \
        uint64_t exp_ = (uint64_t)(exp);                                     \
        g_checks++;                                                          \
        if (got_ != exp_) {                                                  \
            g_failures++;                                                    \
            fprintf(stderr, "[FAIL] %s:%d: %s got=%" PRIu64 " exp=%" PRIu64  \
                    "\n", __FILE__, __LINE__, #got, got_, exp_);             \
        }                                                                    \
    } while (0)

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static k9pl_prewarm_sample_t make_clean_sample(uint64_t free_ram) {
    k9pl_prewarm_sample_t s;
    memset(&s, 0, sizeof(s));
    s.free_ram_bytes = free_ram;
    s.active_decode_requests = 0u;
    s.decode_pressure_permille = 0u;
    s.pressure_level = (uint8_t)K9PL_PRESSURE_GREEN;
    s.telemetry_valid = 1u;
    return s;
}

/* =========================================================================
 * Test 1: Pre-Warm Boundaries, Overflow, Fail-Closed Guards
 * ========================================================================= */

static void test_prewarm_boundaries_and_guards(void) {
    const uint64_t qwen4_ple_bytes =
        UINT64_C(11) * K9PL_GIB_BYTES + UINT64_C(512) * K9PL_MIB_BYTES;
    const uint64_t exact_floor = qwen4_ple_bytes + K9PL_DEFAULT_RAM_HEADROOM_BYTES;
    k9pl_prewarm_config_t cfg;
    k9pl_prewarm_planner_t planner;
    k9pl_prewarm_sample_t sample;
    k9pl_prewarm_chunk_t chunk;
    uint64_t admit_floor = 0xA5A5A5A5A5A5A5A5ULL;
    uint64_t cancel_floor = 0xA5A5A5A5A5A5A5A5ULL;
    uint64_t count = 0xA5A5A5A5A5A5A5A5ULL;
    uint8_t can_io = 0xA5u;

    g_tests++;

    /* Uninitialized / NULL guards */
    memset(&planner, 0, sizeof(planner));
    cfg = k9pl_prewarm_default_config(qwen4_ple_bytes, K9PL_DEFAULT_CHUNK_BYTES);
    CHECK(k9pl_prewarm_compute_floors(NULL, &admit_floor, &cancel_floor) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_prewarm_compute_floors(&cfg, NULL, &cancel_floor) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_prewarm_compute_floors(&cfg, &admit_floor, NULL) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_prewarm_init(NULL, &cfg) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_prewarm_init(&planner, NULL) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_prewarm_reset(NULL) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_prewarm_reset(&planner) == K9PL_ERR_STATE);
    sample = make_clean_sample(exact_floor);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_ERR_STATE);
    CHECK(can_io == 0xA5u);
    CHECK(k9pl_prewarm_next_chunk(&planner, &chunk) == K9PL_ERR_STATE);
    CHECK(k9pl_prewarm_complete_chunk(&planner, 0u, 1u) == K9PL_ERR_STATE);
    CHECK(k9pl_prewarm_abort_inflight(&planner) == K9PL_ERR_STATE);

    /* Exact table + 4 GiB floor and 512 MiB default hysteresis */
    CHECK(k9pl_prewarm_compute_floors(&cfg, &admit_floor, &cancel_floor) == K9PL_OK);
    CHECK_EQ_U64(admit_floor, exact_floor);
    CHECK_EQ_U64(cancel_floor, exact_floor - K9PL_DEFAULT_HYSTERESIS_BYTES);

    /* -1 B skips strictly; exact floor allows */
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    sample = make_clean_sample(exact_floor - 1u);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_SKIPPED_LOW_RAM);
    CHECK((planner.last_reason_flags & K9PL_REASON_LOW_RAM) != 0u);
    CHECK_EQ_U64(planner.skip_low_ram_count, 1u);
    memset(&chunk, 0xA5, sizeof(chunk));
    CHECK(k9pl_prewarm_next_chunk(&planner, &chunk) == K9PL_ERR_NO_CHUNK);
    CHECK(chunk.offset_bytes == 0xA5A5A5A5A5A5A5A5ULL);

    sample = make_clean_sample(exact_floor);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_ACTIVE);

    /* Overflow inputs (UINT64_MAX) */
    cfg = k9pl_prewarm_default_config(UINT64_MAX, K9PL_DEFAULT_CHUNK_BYTES);
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_OVERFLOW);

    cfg = k9pl_prewarm_default_config(UINT64_MAX - K9PL_DEFAULT_RAM_HEADROOM_BYTES + 1u,
                                      K9PL_DEFAULT_CHUNK_BYTES);
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_OVERFLOW);

    cfg = k9pl_prewarm_default_config(UINT64_MAX - K9PL_DEFAULT_RAM_HEADROOM_BYTES,
                                      K9PL_DEFAULT_CHUNK_BYTES);
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    CHECK_EQ_U64(planner.admit_floor_bytes, UINT64_MAX);
    sample = make_clean_sample(UINT64_MAX - 1u);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    sample = make_clean_sample(UINT64_MAX);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);

    cfg = k9pl_prewarm_default_config(2u, K9PL_DEFAULT_CHUNK_BYTES);
    cfg.headroom_bytes = UINT64_MAX - 1u;
    cfg.hysteresis_bytes = 0u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_OVERFLOW);

    /* Zero / bad config guards */
    cfg = k9pl_prewarm_default_config(0u, 4096u);
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.max_chunk_bytes = 0u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.chunk_align_bytes = 0u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg.chunk_align_bytes = 3000u; /* non-pow2 */
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 2048u);
    cfg.chunk_align_bytes = 4096u; /* max_chunk < align when table > max_chunk */
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.headroom_bytes = 0u;
    cfg.hysteresis_bytes = 0u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);
    cfg.flags = (uint8_t)K9PL_PREWARM_FLAG_ALLOW_ZERO_HEADROOM;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.hysteresis_bytes = cfg.headroom_bytes + 1u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.max_decode_pressure_permille = 1001u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.resume_clean_polls = 0u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.cancel_pressure_level = (uint8_t)K9PL_PRESSURE_GREEN;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);
    cfg.cancel_pressure_level = 4u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.table_kind = 9u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.enabled = 2u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    cfg.flags = 0x80u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_ERR_BAD_CONFIG);

    /* Bad sample guards */
    cfg = k9pl_prewarm_default_config(8192u, 4096u);
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    sample = make_clean_sample(8192u + K9PL_DEFAULT_RAM_HEADROOM_BYTES);
    sample.decode_pressure_permille = 1001u;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_ERR_BAD_ARG);
    sample = make_clean_sample(8192u + K9PL_DEFAULT_RAM_HEADROOM_BYTES);
    sample.pressure_level = 4u;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_ERR_BAD_ARG);
    sample = make_clean_sample(8192u + K9PL_DEFAULT_RAM_HEADROOM_BYTES);
    sample.telemetry_valid = 2u;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_ERR_BAD_ARG);

    /* Chunk count overflow & zero-division guards */
    CHECK(k9pl_prewarm_plan_chunk_count(0u, 4096u, 4096u, &count) == K9PL_ERR_BAD_ARG);
    CHECK(k9pl_prewarm_plan_chunk_count(4096u, 0u, 4096u, &count) == K9PL_ERR_BAD_ARG);
    CHECK(k9pl_prewarm_plan_chunk_count(4096u, 4096u, 3u, &count) == K9PL_ERR_BAD_ARG);
    CHECK(k9pl_prewarm_plan_chunk_count(4096u, 4096u, 4096u, NULL) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_prewarm_plan_chunk_count(UINT64_MAX, UINT64_MAX, 4096u, &count) == K9PL_OK);
    CHECK_EQ_U64(count, 1u);
    CHECK(k9pl_prewarm_plan_chunk_count(UINT64_MAX, UINT64_C(1) << 60, 4096u, &count) == K9PL_OK);
    CHECK_EQ_U64(count, 16u);
    CHECK(k9pl_prewarm_plan_chunk_count(20000u, 10000u, 4096u, &count) == K9PL_OK);
    CHECK_EQ_U64(count, 3u); /* eff_chunk = 8192 => ceil(20000 / 8192) = 3 */

    /* LM4 DFlash warning flag */
    cfg = k9pl_prewarm_default_config(1024u, 512u);
    cfg.chunk_align_bytes = 1u;
    cfg.table_kind = (uint8_t)K9PL_TABLE_PLE_LM4;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    CHECK((planner.last_reason_flags & K9PL_REASON_LM4_DFLASH_WARN) != 0u);
    sample = make_clean_sample(1024u + K9PL_DEFAULT_RAM_HEADROOM_BYTES);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);
    CHECK((planner.last_reason_flags & K9PL_REASON_LM4_DFLASH_WARN) != 0u);
}

/* =========================================================================
 * Test 2: Pre-Warm Hysteresis, Immediate Cancel, & Bounded Sequential IO
 * ========================================================================= */

static void test_prewarm_hysteresis_cancel_and_chunks(void) {
    const uint64_t table = UINT64_C(24576) + 123u; /* 24 KiB + 123 B */
    const uint64_t headroom = UINT64_C(1) * K9PL_GIB_BYTES;
    const uint64_t hyst = UINT64_C(128) * K9PL_MIB_BYTES;
    const uint64_t admit = table + headroom;
    const uint64_t cancel = table + headroom - hyst;
    k9pl_prewarm_config_t cfg;
    k9pl_prewarm_planner_t planner;
    k9pl_prewarm_sample_t sample;
    k9pl_prewarm_chunk_t c;
    uint8_t can_io = 0u;
    uint64_t total_len = 0u;
    uint64_t expected_off = 0u;
    uint32_t i;

    g_tests++;

    cfg = k9pl_prewarm_default_config(table, 10000u); /* rounds down to 8192 */
    cfg.headroom_bytes = headroom;
    cfg.hysteresis_bytes = hyst;
    cfg.resume_clean_polls = 3u;
    cfg.flags = (uint8_t)K9PL_PREWARM_FLAG_RESET_ON_RAM_CANCEL;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);

    /* Admit */
    sample = make_clean_sample(admit);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);

    /* Emit chunk 0 (8192 B aligned) */
    CHECK(k9pl_prewarm_next_chunk(&planner, &c) == K9PL_OK);
    CHECK_EQ_U64(c.offset_bytes, 0u);
    CHECK_EQ_U64(c.length_bytes, 8192u);
    CHECK_EQ_U64(c.seq_index, 0u);
    CHECK(c.is_final == 0u);
    CHECK(c.direct_io_aligned == 1u);
    CHECK(c.priority_hint == (uint8_t)K9PL_IO_PRIO_IDLE);

    /* Cannot emit second chunk while inflight */
    CHECK(k9pl_prewarm_next_chunk(&planner, &c) == K9PL_ERR_NO_CHUNK);
    /* Wrong seq / overlong read rejected */
    CHECK(k9pl_prewarm_complete_chunk(&planner, 99u, 8192u) == K9PL_ERR_BAD_ARG);
    CHECK(k9pl_prewarm_complete_chunk(&planner, 0u, 8193u) == K9PL_ERR_BAD_ARG);

    /* Short read of 1000 bytes -> cursor = 1000, unaligned */
    CHECK(k9pl_prewarm_complete_chunk(&planner, 0u, 1000u) == K9PL_OK);
    CHECK_EQ_U64(planner.cursor_bytes, 1000u);

    /* Stay inside hysteresis band [cancel, admit): stays ACTIVE */
    sample = make_clean_sample(cancel);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_ACTIVE);
    CHECK((planner.last_reason_flags & K9PL_REASON_HYSTERESIS_WAIT) != 0u);

    /* Emit chunk 1: re-aligns from 1000 up to 4096 (length 3096) */
    CHECK(k9pl_prewarm_next_chunk(&planner, &c) == K9PL_OK);
    CHECK_EQ_U64(c.offset_bytes, 1000u);
    CHECK_EQ_U64(c.length_bytes, 3096u);
    CHECK(c.direct_io_aligned == 0u);

    /* Cancel immediately on RAM dipping 1 B below cancel floor while chunk inflight */
    sample = make_clean_sample(cancel - 1u);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_CANCELLED_LOW_RAM);
    CHECK_EQ_U64(planner.cancel_low_ram_count, 1u);
    CHECK(planner.cancel_pending == 1u);
    CHECK(k9pl_prewarm_abort_inflight(&planner) == K9PL_OK);
    /* RESET_ON_RAM_CANCEL reset cursor to 0 */
    CHECK_EQ_U64(planner.cursor_bytes, 0u);

    /* Re-admit requires 3 clean polls >= admit floor */
    sample = make_clean_sample(admit);
    for (i = 0u; i < 2u; ++i) {
        CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
        CHECK(can_io == 0u);
        CHECK((planner.last_reason_flags & K9PL_REASON_HYSTERESIS_WAIT) != 0u);
    }
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_ACTIVE);

    /* Immediate cancel on active decode request spike */
    sample.active_decode_requests = 1u;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_CANCELLED_DECODE_PRESSURE);
    CHECK_EQ_U64(planner.cancel_decode_pressure_count, 1u);

    /* Reset and stream whole table to DONE */
    CHECK(k9pl_prewarm_reset(&planner) == K9PL_OK);
    sample = make_clean_sample(admit);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);

    while (planner.state == (uint8_t)K9PL_PREWARM_ACTIVE) {
        CHECK(k9pl_prewarm_next_chunk(&planner, &c) == K9PL_OK);
        CHECK_EQ_U64(c.offset_bytes, expected_off);
        CHECK(c.length_bytes >= 1u && c.length_bytes <= cfg.max_chunk_bytes);
        expected_off += c.length_bytes;
        total_len += c.length_bytes;
        CHECK(k9pl_prewarm_complete_chunk(&planner, c.seq_index, c.length_bytes) == K9PL_OK);
        if (c.is_final != 0u) {
            CHECK(planner.state == (uint8_t)K9PL_PREWARM_DONE);
            break;
        }
        CHECK(c.direct_io_aligned == 1u);
    }
    CHECK_EQ_U64(total_len, table);
    CHECK_EQ_U64(planner.bytes_read_completed, table);
    CHECK_EQ_U64(planner.chunks_completed, 4u); /* 8192 + 8192 + 8192 + 123 */
    CHECK(k9pl_prewarm_next_chunk(&planner, &c) == K9PL_ERR_NO_CHUNK);

    /* Test YELLOW pressure level preserves cursor when RESET_ON_RAM_CANCEL unset */
    cfg.flags = 0u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    sample = make_clean_sample(admit);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);
    CHECK(k9pl_prewarm_next_chunk(&planner, &c) == K9PL_OK);
    CHECK(k9pl_prewarm_complete_chunk(&planner, c.seq_index, c.length_bytes) == K9PL_OK);
    sample.pressure_level = (uint8_t)K9PL_PRESSURE_YELLOW;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_CANCELLED_DECODE_PRESSURE);
    CHECK_EQ_U64(planner.cursor_bytes, 8192u);

    /* Disabled kill switch while idle */
    cfg.enabled = 0u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    sample = make_clean_sample(admit);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_SKIPPED_DISABLED);

    /* Enabled=0 kill switch while active */
    cfg.enabled = 1u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);
    planner.cfg.enabled = 0u;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_CANCELLED_DISABLED);

    /* Telemetry absent when idle and when active */
    cfg.enabled = 1u;
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    sample.telemetry_valid = 0u;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_SKIPPED_NO_TELEMETRY);
    sample.telemetry_valid = 1u;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);
    sample.telemetry_valid = 0u;
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 0u);
    CHECK(planner.state == (uint8_t)K9PL_PREWARM_CANCELLED_LOW_RAM);

    /* Tiny single-chunk table smaller than 4096 align */
    cfg = k9pl_prewarm_default_config(512u, 512u);
    CHECK(k9pl_prewarm_init(&planner, &cfg) == K9PL_OK);
    sample = make_clean_sample(512u + K9PL_DEFAULT_RAM_HEADROOM_BYTES);
    CHECK(k9pl_prewarm_evaluate(&planner, &sample, &can_io) == K9PL_OK);
    CHECK(can_io == 1u);
    CHECK(k9pl_prewarm_next_chunk(&planner, &c) == K9PL_OK);
    CHECK_EQ_U64(c.length_bytes, 512u);
    CHECK(c.is_final == 1u);
    CHECK(c.direct_io_aligned == 0u);
}

/* =========================================================================
 * Test 3: Non-Polluting LRU Unit Tests, Pinning, Zero-Probation & Overflow
 * ========================================================================= */

static void test_lru_unit_semantics(void) {
    k9pl_lru_node_t nodes[16];
    uint32_t buckets[32];
    k9pl_lru_cache_t cache;
    k9pl_lru_config_t cfg;
    k9pl_access_result_t res;
    uint32_t rec_buckets = 0u;
    uint8_t present = 0u, zone = 0u, pinned = 0u;
    uint32_t i;

    g_tests++;

    CHECK(k9pl_lru_recommended_buckets(0u, &rec_buckets) == K9PL_ERR_BAD_ARG);
    CHECK(k9pl_lru_recommended_buckets(1u, &rec_buckets) == K9PL_OK);
    CHECK_EQ_U64(rec_buckets, 2u);
    CHECK(k9pl_lru_recommended_buckets(16u, &rec_buckets) == K9PL_OK);
    CHECK_EQ_U64(rec_buckets, 32u);
    CHECK(k9pl_lru_recommended_buckets(UINT32_MAX, &rec_buckets) == K9PL_ERR_OVERFLOW);

    /* Bad config fail-closed */
    memset(&cfg, 0, sizeof(cfg));
    cfg.capacity = 16u;
    cfg.hash_bucket_count = 32u;
    CHECK(k9pl_lru_init(NULL, &cfg, nodes, buckets) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_lru_init(&cache, &cfg, NULL, buckets) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, NULL) == K9PL_ERR_NULL_PTR);
    cfg.capacity = 0u;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_ERR_BAD_CONFIG);
    cfg.capacity = 16u;
    cfg.hash_bucket_count = 24u; /* not pow2 */
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_ERR_BAD_CONFIG);
    cfg.hash_bucket_count = 8u; /* < capacity */
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_ERR_BAD_CONFIG);
    cfg.hash_bucket_count = 32u;
    cfg.min_probation_slots = 16u; /* == capacity */
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_ERR_BAD_CONFIG);
    cfg.min_probation_slots = 4u;
    cfg.prompt_promote_threshold = 1u; /* must be 0 or >= 2 */
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_ERR_BAD_CONFIG);
    cfg.prompt_promote_threshold = 2u;
    cfg.flags = 0x8000u;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_ERR_BAD_CONFIG);

    /* Capacity = 1 boundary */
    cfg.capacity = 1u;
    cfg.hash_bucket_count = 2u;
    cfg.min_probation_slots = 0u;
    cfg.prompt_promote_threshold = 0u;
    cfg.policy = (uint32_t)K9PL_POLICY_NON_POLLUTING;
    cfg.flags = 0u;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);
    CHECK(k9pl_lru_access(&cache, 0u, 1u, 100u, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_OK);
    CHECK(res.outcome == (uint8_t)K9PL_OUTCOME_MISS_ADMIT_HOT);
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);
    /* Size mismatch & zero size rejected */
    CHECK(k9pl_lru_access(&cache, 0u, 1u, 101u, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_ERR_SIZE_MISMATCH);
    CHECK(k9pl_lru_access(&cache, 0u, 1u, 0u, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_ERR_BAD_ARG);
    /* Pin single slot -> all_pinned reject */
    CHECK(k9pl_lru_set_pinned(&cache, k9pl_expert_key(0u, 1u), 1u) == K9PL_OK);
    CHECK(k9pl_lru_access(&cache, 0u, 2u, 100u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_ERR_ALL_PINNED);
    CHECK_EQ_U64(cache.stats.all_pinned_rejects, 1u);
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);

    /* Zero-probation fallback (min_probation_slots = 0):
     * 16 HOT experts fill cache; 200 PROMPT_SWEEP experts arrive:
     * default -> at most 1 hot eviction (reuses single probation slot!). */
    cfg.capacity = 16u;
    cfg.hash_bucket_count = 32u;
    cfg.min_probation_slots = 0u;
    cfg.prompt_promote_threshold = 0u;
    cfg.flags = 0u;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);
    for (i = 0u; i < 16u; ++i) {
        CHECK(k9pl_lru_access(&cache, 0u, i, 1024u, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_OK);
        CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);
    }
    for (i = 100u; i < 300u; ++i) {
        CHECK(k9pl_lru_access(&cache, 1u, i, 1024u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
        CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);
    }
    CHECK_EQ_U64(cache.stats.hot_evictions, 1u);
    CHECK_EQ_U64(cache.hot_count, 15u);
    CHECK_EQ_U64(cache.prob_count, 1u);

    /* Strict bypass flag: NEVER_EVICT_HOT_ON_PROMPT -> 0 hot evictions! */
    cfg.flags = (uint32_t)K9PL_LRU_FLAG_NEVER_EVICT_HOT_ON_PROMPT;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);
    for (i = 0u; i < 16u; ++i) {
        CHECK(k9pl_lru_access(&cache, 0u, i, 1024u, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_OK);
    }
    for (i = 100u; i < 300u; ++i) {
        CHECK(k9pl_lru_access(&cache, 1u, i, 1024u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
        CHECK(res.outcome == (uint8_t)K9PL_OUTCOME_MISS_BYPASSED);
        CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);
    }
    CHECK_EQ_U64(cache.stats.hot_evictions, 0u);
    CHECK_EQ_U64(cache.stats.prompt_bypasses, 200u);
    CHECK_EQ_U64(cache.hot_count, 16u);

    /* Repeated-hit promotion: hit #1 stays in PROB, hit #2 promotes to HOT! */
    cfg.min_probation_slots = 4u;
    cfg.prompt_promote_threshold = 2u;
    cfg.flags = (uint32_t)K9PL_LRU_FLAG_PROTECT_HOT_FROM_PROMOTE;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);
    CHECK(k9pl_lru_access(&cache, 2u, 7u, 512u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    CHECK(res.outcome == (uint8_t)K9PL_OUTCOME_MISS_ADMIT_PROB);
    CHECK(k9pl_lru_access(&cache, 2u, 7u, 512u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    CHECK(res.outcome == (uint8_t)K9PL_OUTCOME_HIT_PROB);
    CHECK(k9pl_lru_access(&cache, 2u, 7u, 512u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    CHECK(res.outcome == (uint8_t)K9PL_OUTCOME_HIT_PROMOTED);
    CHECK(k9pl_lru_contains(&cache, k9pl_expert_key(2u, 7u), &present, &zone, &pinned) == K9PL_OK);
    CHECK(present == 1u && zone == (uint8_t)K9PL_ZONE_HOT && pinned == 0u);
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);

    /* Overflow check on resident_bytes */
    CHECK(k9pl_lru_access(&cache, 3u, 1u, UINT64_MAX, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_ERR_OVERFLOW);
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);

    /* Immediate DECODE_HOT promotion from probation */
    CHECK(k9pl_lru_access(&cache, 2u, 8u, 512u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    CHECK(res.outcome == (uint8_t)K9PL_OUTCOME_MISS_ADMIT_PROB);
    CHECK(k9pl_lru_access(&cache, 2u, 8u, 512u, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_OK);
    CHECK(res.outcome == (uint8_t)K9PL_OUTCOME_HIT_PROMOTED);
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);

    /* PROTECT_HOT_FROM_PROMOTE prevents prompt repeat from evicting full hot set */
    for (i = 0u; i < 12u; ++i) {
        CHECK(k9pl_lru_access(&cache, 5u, i, 512u, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_OK);
    }
    CHECK_EQ_U64(cache.hot_count, 12u);
    CHECK(k9pl_lru_access(&cache, 6u, 99u, 512u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    CHECK(k9pl_lru_access(&cache, 6u, 99u, 512u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    CHECK(k9pl_lru_access(&cache, 6u, 99u, 512u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    CHECK(res.outcome == (uint8_t)K9PL_OUTCOME_HIT_PROB); /* blocked from demoting full hot! */
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);

    /* PROMPT_INSERT_TAIL 1-shot scan behavior */
    cfg.flags = (uint32_t)K9PL_LRU_FLAG_PROMPT_INSERT_TAIL;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);
    for (i = 0u; i < 12u; ++i) {
        CHECK(k9pl_lru_access(&cache, 0u, i, 1024u, (uint8_t)K9PL_ACCESS_DECODE_HOT, &res) == K9PL_OK);
    }
    for (i = 0u; i < 4u; ++i) {
        CHECK(k9pl_lru_access(&cache, 1u, i, 1024u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    }
    /* Next prompt miss evicts prob_tail (1,3), preserving (1,0..2)! */
    CHECK(k9pl_lru_access(&cache, 1u, 99u, 1024u, (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res) == K9PL_OK);
    CHECK(res.did_evict == 1u && res.evicted_key == k9pl_expert_key(1u, 3u));
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);
}

/* =========================================================================
 * Test 4: 20,000-Op Deterministic Fuzz With Full Invariant Check Per Op
 * ========================================================================= */

static void test_lru_fuzz_invariants(void) {
    k9pl_lru_node_t nodes[32];
    uint32_t buckets[64];
    k9pl_lru_cache_t cache;
    k9pl_lru_config_t cfg;
    uint64_t rng = UINT64_C(0xC0FFEE20270102);
    uint32_t step;

    g_tests++;

    cfg.capacity = 32u;
    cfg.hash_bucket_count = 64u;
    cfg.min_probation_slots = 8u;
    cfg.prompt_promote_threshold = 2u;
    cfg.policy = (uint32_t)K9PL_POLICY_NON_POLLUTING;
    cfg.flags = 0u;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);

    for (step = 0u; step < 20000u; ++step) {
        uint64_t r = xorshift64(&rng);
        uint32_t op = (uint32_t)(r % 100u);
        uint32_t layer = (uint32_t)((r >> 8) & 7u);
        uint32_t expert = (uint32_t)((r >> 16) % 24u);
        uint64_t sz = UINT64_C(1024) * (1u + (uint64_t)((layer + expert) & 3u));
        k9pl_status_t st;

        if (op < 40u) {
            k9pl_access_result_t res;
            st = k9pl_lru_access(&cache, layer, expert, sz,
                                 (uint8_t)K9PL_ACCESS_DECODE_HOT, &res);
            CHECK(st == K9PL_OK || st == K9PL_ERR_ALL_PINNED);
        } else if (op < 82u) {
            k9pl_access_result_t res;
            st = k9pl_lru_access(&cache, layer, expert, sz,
                                 (uint8_t)K9PL_ACCESS_PROMPT_SWEEP, &res);
            CHECK(st == K9PL_OK || st == K9PL_ERR_ALL_PINNED);
        } else if (op < 90u) {
            st = k9pl_lru_set_pinned(&cache, k9pl_expert_key(layer, expert), 1u);
            CHECK(st == K9PL_OK || st == K9PL_ERR_NOT_FOUND);
        } else if (op < 99u) {
            st = k9pl_lru_set_pinned(&cache, k9pl_expert_key(layer, expert), 0u);
            CHECK(st == K9PL_OK || st == K9PL_ERR_NOT_FOUND);
        } else if (step % 5000u == 0u) {
            CHECK(k9pl_lru_reset(&cache) == K9PL_OK);
        }

        CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);
    }
}

/* =========================================================================
 * Test 5: Head-to-Head 16K Prompt Sweep Replay (Naive vs K9)
 * [MODEL_ASSUMPTION] Synthetic trace modeling 32-layer MoE 16K prompt sweep
 * (8 x 2K chunks, 24 shared + 4 chunk-unique prompt experts/layer, 64 hot
 * decode experts across cache capacity 96 = 64 hot + 32 probation).
 * ========================================================================= */

#define SIM_LAYERS          32u
#define SIM_CHUNKS          8u
#define SIM_HOT_EXPERTS     64u
#define SIM_SHARED_PROMPT   24u
#define SIM_UNIQUE_PROMPT   4u
#define SIM_EXPERTS_PER_EV  (SIM_SHARED_PROMPT + SIM_UNIQUE_PROMPT)
#define SIM_CACHE_CAP       96u
#define SIM_HOT_CAP         64u
#define SIM_PROB_CAP        32u
#define SIM_BUCKETS         256u
#define SIM_EXPERT_BYTES    UINT64_C(2621440) /* 2.5 MiB */

#define SIM_PROMPT_EVENTS   (SIM_LAYERS * SIM_CHUNKS * SIM_EXPERTS_PER_EV)
#define SIM_TOTAL_EVENTS    (SIM_HOT_EXPERTS + SIM_PROMPT_EVENTS + SIM_HOT_EXPERTS)

static void append_hot_phase(k9pl_trace_event_t *events, size_t *pos) {
    uint32_t i;
    for (i = 0u; i < SIM_HOT_EXPERTS; ++i) {
        k9pl_trace_event_t *ev = &events[(*pos)++];
        ev->layer_id = i % SIM_LAYERS;
        ev->expert_id = i; /* IDs 0..63 reserved for hot decode set */
        ev->size_bytes = SIM_EXPERT_BYTES;
        ev->chunk_id = 0u;
        ev->access_class = (uint8_t)K9PL_ACCESS_DECODE_HOT;
        ev->pin_request = (uint8_t)K9PL_TRACE_PIN_NONE;
        ev->reserved[0] = 0u;
        ev->reserved[1] = 0u;
    }
}

static void build_trace_chunk_major(k9pl_trace_event_t *events, size_t cap) {
    size_t pos = 0u;
    uint32_t c, l, e;
    append_hot_phase(events, &pos);
    for (c = 0u; c < SIM_CHUNKS; ++c) {
        for (l = 0u; l < SIM_LAYERS; ++l) {
            for (e = 0u; e < SIM_SHARED_PROMPT; ++e) {
                k9pl_trace_event_t *ev = &events[pos++];
                ev->layer_id = l;
                ev->expert_id = 100u + e; /* disjoint from hot set */
                ev->size_bytes = SIM_EXPERT_BYTES;
                ev->chunk_id = c;
                ev->access_class = (uint8_t)K9PL_ACCESS_PROMPT_SWEEP;
                ev->pin_request = (uint8_t)K9PL_TRACE_PIN_NONE;
                ev->reserved[0] = 0u;
                ev->reserved[1] = 0u;
            }
            for (e = 0u; e < SIM_UNIQUE_PROMPT; ++e) {
                k9pl_trace_event_t *ev = &events[pos++];
                ev->layer_id = l;
                ev->expert_id = 200u + c * SIM_UNIQUE_PROMPT + e;
                ev->size_bytes = SIM_EXPERT_BYTES;
                ev->chunk_id = c;
                ev->access_class = (uint8_t)K9PL_ACCESS_PROMPT_SWEEP;
                ev->pin_request = (uint8_t)K9PL_TRACE_PIN_NONE;
                ev->reserved[0] = 0u;
                ev->reserved[1] = 0u;
            }
        }
    }
    append_hot_phase(events, &pos);
    CHECK_EQ_U64(pos, cap);
}

static void build_trace_layer_major(k9pl_trace_event_t *events, size_t cap) {
    size_t pos = 0u;
    uint32_t c, l, e;
    append_hot_phase(events, &pos);
    for (l = 0u; l < SIM_LAYERS; ++l) {
        for (c = 0u; c < SIM_CHUNKS; ++c) {
            for (e = 0u; e < SIM_SHARED_PROMPT; ++e) {
                k9pl_trace_event_t *ev = &events[pos++];
                ev->layer_id = l;
                ev->expert_id = 100u + e;
                ev->size_bytes = SIM_EXPERT_BYTES;
                ev->chunk_id = c;
                ev->access_class = (uint8_t)K9PL_ACCESS_PROMPT_SWEEP;
                ev->pin_request = (uint8_t)K9PL_TRACE_PIN_NONE;
                ev->reserved[0] = 0u;
                ev->reserved[1] = 0u;
            }
            for (e = 0u; e < SIM_UNIQUE_PROMPT; ++e) {
                k9pl_trace_event_t *ev = &events[pos++];
                ev->layer_id = l;
                ev->expert_id = 200u + c * SIM_UNIQUE_PROMPT + e;
                ev->size_bytes = SIM_EXPERT_BYTES;
                ev->chunk_id = c;
                ev->access_class = (uint8_t)K9PL_ACCESS_PROMPT_SWEEP;
                ev->pin_request = (uint8_t)K9PL_TRACE_PIN_NONE;
                ev->reserved[0] = 0u;
                ev->reserved[1] = 0u;
            }
        }
    }
    append_hot_phase(events, &pos);
    CHECK_EQ_U64(pos, cap);
}

static void test_head_to_head_16k_prompt_sweep(void) {
    static k9pl_trace_event_t trace_chunk[SIM_TOTAL_EVENTS];
    static k9pl_trace_event_t trace_layer[SIM_TOTAL_EVENTS];
    k9pl_lru_node_t nodes[SIM_CACHE_CAP];
    uint32_t buckets[SIM_BUCKETS];
    k9pl_lru_cache_t cache;
    k9pl_lru_config_t cfg;
    k9pl_replay_stats_t st_naive_chunk, st_naive_layer, st_k9_layer;
    k9pl_replay_compare_t cmp_chunk_vs_k9, cmp_layer_vs_k9;

    g_tests++;

    build_trace_chunk_major(trace_chunk, SIM_TOTAL_EVENTS);
    build_trace_layer_major(trace_layer, SIM_TOTAL_EVENTS);

    /* Case A: Naive LRU + chunk-by-chunk */
    cfg.capacity = SIM_CACHE_CAP;
    cfg.hash_bucket_count = SIM_BUCKETS;
    cfg.min_probation_slots = 0u;
    cfg.prompt_promote_threshold = 0u;
    cfg.policy = (uint32_t)K9PL_POLICY_NAIVE_LRU;
    cfg.flags = 0u;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);
    CHECK(k9pl_trace_replay(&cache, trace_chunk, SIM_TOTAL_EVENTS, 0u, &st_naive_chunk) == K9PL_OK);
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);

    /* Case B: Naive LRU + layer-by-layer */
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);
    CHECK(k9pl_trace_replay(&cache, trace_layer, SIM_TOTAL_EVENTS, 0u, &st_naive_layer) == K9PL_OK);
    CHECK(k9pl_lru_verify_invariants(&cache) == K9PL_OK);

    /* Case C: K9 Non-Polluting LRU + layer-by-layer */
    cfg.policy = (uint32_t)K9PL_POLICY_NON_POLLUTING;
    cfg.min_probation_slots = SIM_PROB_CAP;
    cfg.prompt_promote_threshold = 0u; /* protect hot decode set during sweep */
    cfg.flags = 0u;
    CHECK(k9pl_lru_init(&cache, &cfg, nodes, buckets) == K9PL_OK);
    CHECK(k9pl_trace_replay(&cache, trace_layer, SIM_TOTAL_EVENTS, 1u, &st_k9_layer) == K9PL_OK);

    CHECK(k9pl_trace_compare(&st_naive_chunk, &st_k9_layer, &cmp_chunk_vs_k9) == K9PL_OK);
    CHECK(k9pl_trace_compare(&st_naive_layer, &st_k9_layer, &cmp_layer_vs_k9) == K9PL_OK);

    /* Verify headline guarantees */
    CHECK_EQ_U64(st_naive_chunk.hot_evictions, SIM_HOT_EXPERTS);
    CHECK_EQ_U64(st_naive_chunk.decode_hits, 0u);
    CHECK_EQ_U64(st_naive_layer.hot_evictions, SIM_HOT_EXPERTS);
    CHECK_EQ_U64(st_naive_layer.decode_hits, 0u);
    CHECK_EQ_U64(st_k9_layer.hot_evictions, 0u);
    CHECK_EQ_U64(st_k9_layer.decode_hits, SIM_HOT_EXPERTS);
    CHECK_EQ_U64(st_k9_layer.prompt_ssd_reads,
                 (uint64_t)SIM_LAYERS * (SIM_SHARED_PROMPT + SIM_CHUNKS * SIM_UNIQUE_PROMPT));
    CHECK(st_naive_chunk.prompt_ssd_reads == (uint64_t)SIM_PROMPT_EVENTS);
    CHECK(cmp_chunk_vs_k9.candidate_better_or_equal == 1u);
    CHECK(cmp_chunk_vs_k9.prompt_ssd_reduction_permille == 750u); /* 4.0x reduction! */
    CHECK(cmp_chunk_vs_k9.hot_evictions_prevented == SIM_HOT_EXPERTS);
    CHECK(cmp_chunk_vs_k9.is_simulated_model_assumption == 1u);
    CHECK(cmp_layer_vs_k9.hot_evictions_prevented == SIM_HOT_EXPERTS);
    CHECK(st_k9_layer.is_simulated_model_assumption == 1u);

    printf("%s 16K Prompt Sweep Head-to-Head (32L, 8x2K chunks, cap=%u [%u hot + %u prob], 2.5 MiB/expert):\n",
           K9PL_MODEL_ASSUMPTION_TAG, SIM_CACHE_CAP, SIM_HOT_CAP, SIM_PROB_CAP);
    printf("  Case | Policy + Order                 | prompt_ssd_reads | prompt_ssd_GiB | decode_hits | hot_evictions | bytes_avoided_GiB\n");
    printf("  A    | NAIVE_LRU + chunk-by-chunk     | %16" PRIu64 " | %14.2f | %5" PRIu64 "/%-5u | %13" PRIu64 " | %17.2f\n",
           st_naive_chunk.prompt_ssd_reads,
           (double)st_naive_chunk.prompt_ssd_read_bytes / (double)K9PL_GIB_BYTES,
           st_naive_chunk.decode_hits, SIM_HOT_EXPERTS,
           st_naive_chunk.hot_evictions,
           (double)st_naive_chunk.bytes_avoided / (double)K9PL_GIB_BYTES);
    printf("  B    | NAIVE_LRU + layer-by-layer     | %16" PRIu64 " | %14.2f | %5" PRIu64 "/%-5u | %13" PRIu64 " | %17.2f\n",
           st_naive_layer.prompt_ssd_reads,
           (double)st_naive_layer.prompt_ssd_read_bytes / (double)K9PL_GIB_BYTES,
           st_naive_layer.decode_hits, SIM_HOT_EXPERTS,
           st_naive_layer.hot_evictions,
           (double)st_naive_layer.bytes_avoided / (double)K9PL_GIB_BYTES);
    printf("  C    | K9 NON_POLLUTING + layer-major | %16" PRIu64 " | %14.2f | %5" PRIu64 "/%-5u | %13" PRIu64 " | %17.2f\n",
           st_k9_layer.prompt_ssd_reads,
           (double)st_k9_layer.prompt_ssd_read_bytes / (double)K9PL_GIB_BYTES,
           st_k9_layer.decode_hits, SIM_HOT_EXPERTS,
           st_k9_layer.hot_evictions,
           (double)st_k9_layer.bytes_avoided / (double)K9PL_GIB_BYTES);
    printf("  Savings (C vs A) %s: %" PRIu64 " reads avoided (%.1f%% SSD cut, %" PRIu64 " hot evictions prevented)\n",
           K9PL_MODEL_ASSUMPTION_TAG,
           cmp_chunk_vs_k9.prompt_ssd_reads_saved,
           (double)cmp_chunk_vs_k9.prompt_ssd_reduction_permille / 10.0,
           cmp_chunk_vs_k9.hot_evictions_prevented);
}

/* =========================================================================
 * Test 6: Trace Compare Overflow/Div-Zero Guards & String Tables
 * ========================================================================= */

static void test_compare_math_and_strings(void) {
    k9pl_replay_stats_t a, b;
    k9pl_replay_compare_t cmp;
    int i;

    g_tests++;

    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    CHECK(k9pl_trace_compare(NULL, &b, &cmp) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_trace_compare(&a, NULL, &cmp) == K9PL_ERR_NULL_PTR);
    CHECK(k9pl_trace_compare(&a, &b, NULL) == K9PL_ERR_NULL_PTR);

    /* Zero baseline division guard */
    CHECK(k9pl_trace_compare(&a, &b, &cmp) == K9PL_OK);
    CHECK_EQ_U64(cmp.prompt_ssd_reduction_permille, 0u);
    CHECK_EQ_U64(cmp.baseline_decode_hit_permille, 0u);
    CHECK_EQ_U64(cmp.candidate_decode_hit_permille, 0u);

    /* UINT64_MAX-scale exact permille math (no overflow!) */
    a.prompt_ssd_read_bytes = UINT64_MAX;
    b.prompt_ssd_read_bytes = 1u; /* saved = UINT64_MAX - 1 => floor(999.999...) = 999 */
    CHECK(k9pl_trace_compare(&a, &b, &cmp) == K9PL_OK);
    CHECK_EQ_U64(cmp.prompt_ssd_bytes_saved, UINT64_MAX - 1u);
    CHECK_EQ_U64(cmp.prompt_ssd_reduction_permille, 999u);
    CHECK(cmp.candidate_better_or_equal == 1u);

    /* Candidate worse than baseline */
    a.prompt_ssd_read_bytes = 1000u;
    b.prompt_ssd_read_bytes = 2000u;
    a.hot_evictions = 0u;
    b.hot_evictions = 5u;
    CHECK(k9pl_trace_compare(&a, &b, &cmp) == K9PL_OK);
    CHECK_EQ_U64(cmp.prompt_ssd_bytes_saved, 0u);
    CHECK_EQ_U64(cmp.hot_evictions_prevented, 0u);
    CHECK(cmp.candidate_better_or_equal == 0u);

    /* String tables */
    for (i = 0; i <= 12; ++i) {
        CHECK(k9pl_status_str((k9pl_status_t)i) != NULL);
        CHECK(k9pl_status_str((k9pl_status_t)i)[0] != '\0');
    }
    for (i = 0; i <= 10; ++i) {
        CHECK(k9pl_prewarm_state_str((uint8_t)i) != NULL);
        CHECK(k9pl_prewarm_state_str((uint8_t)i)[0] != '\0');
    }
    for (i = 0; i <= 7; ++i) {
        CHECK(k9pl_outcome_str((uint8_t)i) != NULL);
        CHECK(k9pl_outcome_str((uint8_t)i)[0] != '\0');
    }
}

int main(void) {
    test_prewarm_boundaries_and_guards();
    test_prewarm_hysteresis_cancel_and_chunks();
    test_lru_unit_semantics();
    test_lru_fuzz_invariants();
    test_head_to_head_16k_prompt_sweep();
    test_compare_math_and_strings();

    printf("SUMMARY: tests=%" PRIu64 " checks=%" PRIu64 " failures=%" PRIu64 "\n",
           g_tests, g_checks, g_failures);
    return (g_failures == 0u) ? 0 : 1;
}
