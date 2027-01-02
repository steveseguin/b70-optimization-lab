/*
 * test_k3_wddm_oracle.c — Host verification suite for k3_wddm_oracle.{h,c}
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Verifies:
 *   1. Fence ring wraparound (8-slot ring, batch=64, auto-flush, 1 Hz early
 *      flush, rollback batch=1, clamping, ring-full stall, 3-phase polling,
 *      timeout / DEVICE_LOST fault latch, >= 1.5M cmd stress gate).
 *   2. Strict drain_before_imm_append() mixed-mode violation catch & recovery.
 *   3. DeviceOnly event pool tracking (rejects host-visible flag & hot host reset).
 *   4. Castagnoli CRC32C RFC 3720 known-answer vectors.
 *   5. Atomic zeModuleGetNativeBinary cache SM (EMPTY -> STAGING ->
 *      VERIFIED_FSYNC -> ATOMIC_RENAME -> READY), invalid transitions, staging
 *      overflow/partial/fsync/readback/rename/dir-fsync/crash quarantine,
 *      last-good preservation, driver/NEO/vendor/device/stepping/IGC/SHA/flags/
 *      AOT/schema mismatch rejection, manifest & payload bit-flip detection,
 *      path-traversal / control-char / non-NUL key rejection, re-stage gen rule.
 *   6. Exact Win11 commit-charge formula vs FP64 ceil(1.011 * (vram + vmm)) +
 *      hpc + 1000 across wide ranges + UINT64_MAX overflow guards.
 *   7. HostPinBudget <= 4096 MiB on <= 16 GiB RAM + 24..128 GiB table parity,
 *      2x moe_wave bounce ring, WDDM < 50 ms spin cap, and Traps #6/#7/#8/#10.
 *   8. Null/uninitialized fail-closed checks + dispatch hash bounds.
 */

#include "k3_wddm_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static unsigned g_checks = 0u;
static unsigned g_failures = 0u;

#define CHECK(expr) do {                                                        \
    g_checks++;                                                                 \
    if (!(expr)) {                                                              \
        g_failures++;                                                           \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr);       \
    }                                                                           \
} while (0)

typedef struct mock_poll_ctx {
    uint32_t not_ready_before_ready;
    uint32_t calls;
    uint32_t blocking_calls;
    k3w_poll_result_t final_result;
} mock_poll_ctx_t;

static k3w_poll_result_t mock_poll_cb(void *user_ctx,
                                      uint32_t slot_index,
                                      uint64_t submit_seq,
                                      bool blocking,
                                      uint64_t timeout_ns) {
    mock_poll_ctx_t *ctx = (mock_poll_ctx_t *)user_ctx;
    (void)slot_index;
    (void)submit_seq;
    if (blocking) {
        ctx->blocking_calls++;
        if (timeout_ns == 0ULL) {
            return K3W_POLL_DEVICE_LOST;
        }
        return ctx->final_result;
    }
    ctx->calls++;
    if (ctx->calls > ctx->not_ready_before_ready) {
        return K3W_POLL_READY;
    }
    return K3W_POLL_NOT_READY;
}

static k3w_cache_key_t make_valid_key(void) {
    k3w_cache_key_t k;
    size_t i;
    memset(&k, 0, sizeof(k));
    k.schema_version = K3W_CACHE_SCHEMA_VERSION;
    k.device_vendor_id = 0x8086u;
    k.device_id = 0xE211u;
    k.device_stepping = 0x04u;
    (void)snprintf(k.driver_version, sizeof(k.driver_version), "32.0.101.9261");
    (void)snprintf(k.neo_version, sizeof(k.neo_version), "26.44.40734.8");
    k.igc_build_hash = 0xA1B2C3D4E5F60718ULL;
    for (i = 0u; i < K3W_CACHE_SHA256_BYTES; ++i) {
        k.kernel_sha256[i] = (uint8_t)(i * 7u + 3u);
    }
    (void)snprintf(k.build_flags, sizeof(k.build_flags),
                   "-cl-std=CL2.0 -ze-opt-large-register-file");
    (void)snprintf(k.aot_target, sizeof(k.aot_target), "bmg_g31");
    return k;
}

static void test_crc32c_vectors(void) {
    static const uint8_t z32[32] = {0};
    uint8_t ff32[32];
    uint8_t inc32[32];
    size_t i;
    uint32_t st;

    memset(ff32, 0xFF, sizeof(ff32));
    for (i = 0u; i < 32u; ++i) {
        inc32[i] = (uint8_t)i;
    }

    CHECK(k3w_crc32c("", 0u) == 0x00000000u);
    CHECK(k3w_crc32c("123456789", 9u) == 0xE3069283u);
    CHECK(k3w_crc32c(z32, sizeof(z32)) == 0x8A9136AAu);
    CHECK(k3w_crc32c(ff32, sizeof(ff32)) == 0x62A8AB43u);
    CHECK(k3w_crc32c(inc32, sizeof(inc32)) == 0x46DD794Eu);

    /* Streaming equivalence. */
    st = K3W_CRC32C_INIT;
    st = k3w_crc32c_update(st, "1234", 4u);
    st = k3w_crc32c_update(st, "56789", 5u);
    CHECK(k3w_crc32c_finalize(st) == 0xE3069283u);
}

static void test_batcher_ring_and_wraparound(void) {
    k3w_batcher_config_t cfg;
    k3w_batcher_t b;
    uint32_t slot = 99u;
    uint32_t batch;
    uint32_t i;
    uint64_t t_ns = 1000000ULL;

    /* Invalid configs rejected fail-closed. */
    k3w_batcher_config_default(&cfg, true);
    cfg.clamp_batch_limit = false;
    cfg.batch_limit = 512u;
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_ERR_INVALID_CONFIG);

    k3w_batcher_config_default(&cfg, true);
    cfg.gpu_spin_cap_ns = K3W_WDDM_GPU_SPIN_CAP_NS; /* == 50 ms must fail */
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_ERR_WDDM_SPIN_CAP_EXCEEDED);

    k3w_batcher_config_default(&cfg, true);
    cfg.gpu_spin_cap_ns = 0ULL; /* infinite/unset must fail on Win11 */
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_ERR_WDDM_SPIN_CAP_EXCEEDED);

    /* Clamping check. */
    k3w_batcher_config_default(&cfg, true);
    cfg.batch_limit = 999u;
    cfg.clamp_batch_limit = true;
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_OK);
    CHECK(b.cfg.batch_limit == K3W_MAX_BATCH_LIMIT);

    /* Default Win11 ARC_BATCH=64. */
    k3w_batcher_config_default(&cfg, true);
    cfg.pp_marks_enabled = false;
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_OK);
    CHECK(b.cfg.batch_limit == 64u);
    CHECK(k3w_batcher_is_drained(&b));

    /* Fill all 8 ring slots with 64 commands each (512 total). */
    for (batch = 0u; batch < K3W_RING_SIZE; ++batch) {
        for (i = 0u; i < 64u; ++i) {
            CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, t_ns, &slot) == K3W_OK);
            CHECK(slot == batch);
            t_ns += 1000ULL;
        }
        /* After 64 appends, slot is still open/recording; imm append must fail! */
        CHECK(k3w_batcher_try_imm_append(&b) == K3W_ERR_DRAIN_REQUIRED);
    }

    /* 513th append flushes slot 7, wraps to slot 0 which is still SUBMITTED & unsignaled. */
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, t_ns, &slot) == K3W_ERR_RING_FULL);
    CHECK(b.in_flight == K3W_RING_SIZE);
    CHECK(b.stats.total_submits == 8ULL);
    CHECK(b.stats.total_cmds == 512ULL);
    CHECK(b.stats.max_in_flight == K3W_RING_SIZE);

    /* Signaling slot 1 out of order must NOT bypass unsignaled slot 0. */
    CHECK(k3w_batcher_signal_slot(&b, 1u) == K3W_OK);
    CHECK(k3w_batcher_reclaim_oldest(&b, NULL, NULL) == K3W_ERR_RING_FULL);
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, t_ns, &slot) == K3W_ERR_RING_FULL);

    /* Signal slot 0 -> next append reclaims slot 0 and reuses slot index 0! */
    CHECK(k3w_batcher_signal_slot(&b, 0u) == K3W_OK);
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, t_ns, &slot) == K3W_OK);
    CHECK(slot == 0u);
    CHECK(b.stats.slots_reclaimed == 1ULL);
    CHECK(b.in_flight == 7ULL); /* slot 0 is now RECORDING; slots 1..7 SUBMITTED */

    /* Run multiple full wraparounds (24 more batches = 3 full ring revolutions). */
    for (batch = 0u; batch < 24u; ++batch) {
        uint32_t expected_slot = batch % K3W_RING_SIZE;
        uint32_t start_i = (batch == 0u) ? 1u : 0u;
        if (batch == 0u) {
            for (i = start_i; i < 64u; ++i) {
                CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, t_ns, &slot) == K3W_OK);
                CHECK(slot == 0u);
            }
            CHECK(k3w_batcher_flush(&b, t_ns, false) == K3W_OK);
            continue;
        }
        /* Free expected slot (oldest when in_flight == 8). */
        if (b.slots[expected_slot].state == K3W_SLOT_SUBMITTED) {
            CHECK(k3w_batcher_signal_slot(&b, expected_slot) == K3W_OK);
        }
        for (i = 0u; i < 64u; ++i) {
            CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, t_ns, &slot) == K3W_OK);
            CHECK(slot == expected_slot);
        }
        CHECK(k3w_batcher_flush(&b, t_ns, false) == K3W_OK);
    }

    /* Signal all remaining submitted slots and drain. */
    for (i = 0u; i < K3W_RING_SIZE; ++i) {
        if (b.slots[i].state == K3W_SLOT_SUBMITTED) {
            CHECK(k3w_batcher_signal_slot(&b, i) == K3W_OK);
        }
    }
    CHECK(k3w_batcher_sync_all(&b, t_ns, NULL, NULL) == K3W_OK);
    CHECK(k3w_batcher_is_drained(&b));
    CHECK(b.in_flight == 0ULL);
    CHECK(b.stats.max_in_flight == K3W_RING_SIZE);
    CHECK(k3w_batcher_cmds_per_submit_permille(&b) == 64000ULL);
}

static void test_drain_before_imm_append_and_events(void) {
    k3w_batcher_config_t cfg;
    k3w_batcher_t b;
    uint32_t slot = 0u;
    mock_poll_ctx_t poll;
    uint32_t i;

    k3w_batcher_config_default(&cfg, true);
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_OK);

    /* Fresh drained batcher permits immediate append. */
    CHECK(k3w_batcher_try_imm_append(&b) == K3W_OK);
    CHECK(b.stats.imm_appends_allowed == 1ULL);

    /* Reject host-visible event inside DeviceOnly pool. */
    CHECK(k3w_batcher_register_dev_event(&b, 0u, true, true) == K3W_ERR_HOST_EVENT_IN_DEV_POOL);
    CHECK(b.stats.dev_event_host_rejects == 1ULL);

    /* Register valid DeviceOnly event slot. */
    CHECK(k3w_batcher_register_dev_event(&b, 0u, false, true) == K3W_OK);
    CHECK(k3w_batcher_register_dev_event(&b, K3W_MAX_DEVICE_EVENT_SLOTS, false, false) ==
          K3W_ERR_INVALID_SLOT);

    /* Hot-loop host reset forbidden on DeviceOnly slot. */
    CHECK(k3w_batcher_reject_host_reset_dev_event(&b, 0u) == K3W_ERR_HOT_HOST_RESET_FORBIDDEN);
    CHECK(b.stats.hot_host_reset_rejects == 1ULL);
    CHECK(b.dev_events[0].host_reset_rejections == 1ULL);

    /* GPU-side reset + signal + wait inside regular cmdlist. */
    CHECK(k3w_batcher_append_dev_event_reset(&b, 0u, 1000000ULL, &slot) == K3W_OK);
    CHECK(b.dev_events[0].gpu_resets == 1ULL);
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_EVENT_SIGNAL_DEV, 0u, 1001000ULL, &slot) == K3W_OK);
    CHECK(b.dev_events[0].state == K3W_DEV_EV_SIGNAL_PENDING);

    /* Immediate append MUST fail while regular cmdlist is RECORDING (open). */
    CHECK(k3w_batcher_try_imm_append(&b) == K3W_ERR_DRAIN_REQUIRED);
    CHECK(b.stats.drain_before_imm_violations == 1ULL);

    /* Test 1 Hz ARC_PP_MARKS early flush. */
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_COPY_BCS, 0u,
                                 1000000ULL + K3W_PP_MARK_INTERVAL_NS, &slot) == K3W_OK);
    CHECK(b.stats.early_flushes == 1ULL);
    CHECK(b.in_flight == 1ULL);
    CHECK(!b.has_recording_slot);

    /* Immediate append MUST still fail while regular cmdlist is SUBMITTED (pending). */
    CHECK(k3w_batcher_try_imm_append(&b) == K3W_ERR_DRAIN_REQUIRED);
    CHECK(b.stats.drain_before_imm_violations == 2ULL);

    /* Callback-free drain fails closed with K3W_ERR_RING_FULL if fence not signaled. */
    CHECK(k3w_batcher_drain_before_imm_append(&b, 2000000000ULL, NULL, NULL) ==
          K3W_ERR_RING_FULL);
    CHECK(b.drain_state == K3W_DRAIN_REQUIRED);

    /* Drain with 3-phase adaptive poll succeeding in yield phase (after 2003 polls). */
    memset(&poll, 0, sizeof(poll));
    poll.not_ready_before_ready = K3W_POLL_SPIN_ITERS + 3u;
    poll.final_result = K3W_POLL_READY;
    CHECK(k3w_batcher_drain_before_imm_append(&b, 2000000000ULL, mock_poll_cb, &poll) == K3W_OK);
    CHECK(b.stats.poll_spins == K3W_POLL_SPIN_ITERS);
    CHECK(b.stats.poll_yields == 4u);
    CHECK(b.stats.poll_blocking_waits == 0ULL);
    CHECK(b.stats.drain_completions == 1ULL);
    CHECK(b.dev_events[0].state == K3W_DEV_EV_SIGNALED);
    CHECK(b.dev_events[0].pending_ring_mask == 0u);
    CHECK(k3w_batcher_is_drained(&b));

    /* Now immediate append succeeds. */
    CHECK(k3w_batcher_try_imm_append(&b) == K3W_OK);
    CHECK(b.stats.imm_appends_allowed == 2ULL);

    /* Test unordered mode rejects GPU reset while event is pending in another slot. */
    k3w_batcher_config_default(&cfg, true);
    cfg.mode = K3W_CMDLIST_UNORDERED;
    cfg.pp_marks_enabled = false;
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_OK);
    CHECK(k3w_batcher_register_dev_event(&b, 1u, false, true) == K3W_OK);
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_EVENT_SIGNAL_DEV, 1u, 100ULL, &slot) == K3W_OK);
    CHECK(k3w_batcher_flush(&b, 200ULL, false) == K3W_OK);
    CHECK(k3w_batcher_append_dev_event_reset(&b, 1u, 300ULL, &slot) == K3W_ERR_EVENT_BUSY);

    /* Test timeout latches sticky fault (HTTP 503 guard). */
    memset(&poll, 0, sizeof(poll));
    poll.not_ready_before_ready = 999999u;
    poll.final_result = K3W_POLL_TIMEOUT;
    CHECK(k3w_batcher_reclaim_oldest(&b, mock_poll_cb, &poll) == K3W_ERR_TIMEOUT);
    CHECK(poll.blocking_calls == 1u);
    CHECK(b.faulted);
    CHECK(b.fault_reason == K3W_ERR_TIMEOUT);
    CHECK(b.stats.fault_count == 1ULL);
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, 400ULL, &slot) == K3W_ERR_FAULTED);
    CHECK(k3w_batcher_try_imm_append(&b) == K3W_ERR_FAULTED);

    /* Test DEVICE_LOST fault latch. */
    k3w_batcher_config_default(&cfg, true);
    cfg.pp_marks_enabled = false;
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_OK);
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, 100ULL, &slot) == K3W_OK);
    CHECK(k3w_batcher_flush(&b, 200ULL, false) == K3W_OK);
    memset(&poll, 0, sizeof(poll));
    poll.not_ready_before_ready = 999999u;
    poll.final_result = K3W_POLL_DEVICE_LOST;
    CHECK(k3w_batcher_reclaim_oldest(&b, mock_poll_cb, &poll) == K3W_ERR_DEVICE_LOST);
    CHECK(b.faulted);

    /* Stress gate simulation: >= 1.5M commands at batch=64, max_in_flight <= 8. */
    k3w_batcher_config_default(&cfg, true);
    cfg.pp_marks_enabled = false;
    CHECK(k3w_batcher_init(&b, &cfg) == K3W_OK);
    for (i = 0u; i < 23438u; ++i) { /* 23438 * 64 = 1,500,032 cmds */
        uint32_t j;
        uint32_t target = i % K3W_RING_SIZE;
        if (b.slots[target].state == K3W_SLOT_SUBMITTED) {
            CHECK(k3w_batcher_signal_slot(&b, target) == K3W_OK);
        }
        for (j = 0u; j < 64u; ++j) {
            if (k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, (uint64_t)i, &slot) != K3W_OK) {
                g_failures++;
                return;
            }
        }
        if (k3w_batcher_flush(&b, (uint64_t)i, false) != K3W_OK) {
            g_failures++;
            return;
        }
    }
    for (i = 0u; i < K3W_RING_SIZE; ++i) {
        if (b.slots[i].state == K3W_SLOT_SUBMITTED) {
            CHECK(k3w_batcher_signal_slot(&b, i) == K3W_OK);
        }
    }
    CHECK(k3w_batcher_sync_all(&b, 30000ULL, NULL, NULL) == K3W_OK);
    CHECK(k3w_batcher_meets_stress_gate(&b));
    CHECK(b.stats.total_cmds == 1500032ULL);
    CHECK(b.stats.max_in_flight == K3W_RING_SIZE);
    CHECK(k3w_dispatch_cache_set(0x123456789ABCDEF0ULL) < 64u);
}

static void test_cache_state_machine_and_invalidation(void) {
    k3w_cache_sm_t sm;
    k3w_cache_key_t key = make_valid_key();
    k3w_cache_key_t bad_key;
    k3w_cache_manifest_t good_manifest;
    k3w_cache_manifest_t m;
    uint8_t payload[64];
    uint8_t corrupt_payload[64];
    uint32_t payload_crc;
    uint32_t diff = 0u;
    size_t i;

    for (i = 0u; i < sizeof(payload); ++i) {
        payload[i] = (uint8_t)(i ^ 0xA5u);
    }
    payload_crc = k3w_crc32c(payload, sizeof(payload));

    k3w_cache_sm_init(&sm);
    CHECK(sm.state == K3W_CACHE_EMPTY);
    CHECK(strcmp(k3w_cache_state_str(sm.state), "EMPTY") == 0);

    /* Illegal transitions from EMPTY fail closed. */
    CHECK(k3w_cache_stage_chunk(&sm, payload, 16u) == K3W_ERR_INVALID_TRANSITION);
    CHECK(k3w_cache_verify_and_fsync(&sm, true, 64u, payload_crc) == K3W_ERR_INVALID_TRANSITION);
    CHECK(k3w_cache_atomic_rename(&sm, true) == K3W_ERR_INVALID_TRANSITION);
    CHECK(k3w_cache_commit_ready(&sm, true) == K3W_ERR_INVALID_TRANSITION);
    CHECK(sm.invalid_transitions == 4ULL);

    /* Invalid keys rejected. */
    bad_key = key;
    bad_key.device_id = 0u;
    CHECK(k3w_cache_validate_key(&bad_key) == K3W_ERR_INVALID_KEY);
    bad_key = key;
    (void)snprintf(bad_key.driver_version, sizeof(bad_key.driver_version), "../evil");
    CHECK(k3w_cache_validate_key(&bad_key) == K3W_ERR_INVALID_KEY);
    bad_key = key;
    (void)snprintf(bad_key.aot_target, sizeof(bad_key.aot_target), "bmg/g31");
    CHECK(k3w_cache_validate_key(&bad_key) == K3W_ERR_INVALID_KEY);
    bad_key = key;
    memset(bad_key.neo_version, 'A', sizeof(bad_key.neo_version)); /* no NUL terminator */
    CHECK(k3w_cache_validate_key(&bad_key) == K3W_ERR_INVALID_KEY);
    bad_key = key;
    bad_key.build_flags[0] = '\n'; /* control char */
    CHECK(k3w_cache_validate_key(&bad_key) == K3W_ERR_INVALID_KEY);
    bad_key = key;
    bad_key.schema_version = 99u;
    CHECK(k3w_cache_validate_key(&bad_key) == K3W_ERR_INVALID_KEY);

    /* Size and generation checks. */
    CHECK(k3w_cache_begin_staging(&sm, &key, 0ULL, 1ULL) == K3W_ERR_CACHE_SIZE_INVALID);
    CHECK(k3w_cache_begin_staging(&sm, &key, K3W_CACHE_MAX_NATIVE_BIN_BYTES + 1ULL, 1ULL) ==
          K3W_ERR_CACHE_SIZE_INVALID);
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 0ULL) ==
          K3W_ERR_CACHE_GENERATION_STALE);

    /* Happy path: EMPTY -> STAGING -> VERIFIED_FSYNC -> ATOMIC_RENAME -> READY. */
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 1ULL) == K3W_OK);
    CHECK(sm.state == K3W_CACHE_STAGING);
    CHECK(k3w_cache_stage_chunk(&sm, payload, 20u) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload + 20u, 44u) == K3W_OK);
    CHECK(k3w_cache_atomic_rename(&sm, true) == K3W_ERR_INVALID_TRANSITION);
    CHECK(k3w_cache_verify_and_fsync(&sm, true, sizeof(payload), payload_crc) == K3W_OK);
    CHECK(sm.state == K3W_CACHE_VERIFIED_FSYNC);
    CHECK(k3w_cache_commit_ready(&sm, true) == K3W_ERR_INVALID_TRANSITION);
    CHECK(k3w_cache_atomic_rename(&sm, true) == K3W_OK);
    CHECK(sm.state == K3W_CACHE_ATOMIC_RENAME);
    CHECK(k3w_cache_commit_ready(&sm, true) == K3W_OK);
    CHECK(sm.state == K3W_CACHE_READY);
    CHECK(sm.has_committed_ready);
    CHECK(sm.ready_commits == 1ULL);
    good_manifest = sm.committed_manifest;

    /* Valid load succeeds. */
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &key,
                                             payload, sizeof(payload), &diff) == K3W_OK);
    CHECK(diff == K3W_KEY_DIFF_NONE);

    /* Failure during re-stage quarantines temp file AND preserves last-good manifest! */
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 1ULL) ==
          K3W_ERR_CACHE_GENERATION_STALE);
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 2ULL) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload, 32u) == K3W_OK);
    /* Partial write caught at verify_and_fsync -> QUARANTINED. */
    CHECK(k3w_cache_verify_and_fsync(&sm, true, 32u, payload_crc) == K3W_ERR_CACHE_PARTIAL_PAYLOAD);
    CHECK(sm.state == K3W_CACHE_QUARANTINED);
    CHECK(sm.has_committed_ready);
    CHECK(sm.committed_manifest.generation == 1ULL);

    /* Chunk overflow -> QUARANTINED. */
    CHECK(k3w_cache_begin_staging(&sm, &key, 10ULL, 3ULL) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload, 11u) == K3W_ERR_CACHE_SIZE_INVALID);
    CHECK(sm.state == K3W_CACHE_QUARANTINED);

    /* fsync failure -> QUARANTINED. */
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 4ULL) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload, sizeof(payload)) == K3W_OK);
    CHECK(k3w_cache_verify_and_fsync(&sm, false, sizeof(payload), payload_crc) ==
          K3W_ERR_CACHE_FSYNC_FAILED);
    CHECK(sm.state == K3W_CACHE_QUARANTINED);

    /* Readback CRC corruption -> QUARANTINED. */
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 5ULL) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload, sizeof(payload)) == K3W_OK);
    CHECK(k3w_cache_verify_and_fsync(&sm, true, sizeof(payload), payload_crc ^ 1u) ==
          K3W_ERR_CACHE_CORRUPT_PAYLOAD);
    CHECK(sm.state == K3W_CACHE_QUARANTINED);

    /* Rename failure -> QUARANTINED. */
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 6ULL) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload, sizeof(payload)) == K3W_OK);
    CHECK(k3w_cache_verify_and_fsync(&sm, true, sizeof(payload), payload_crc) == K3W_OK);
    CHECK(k3w_cache_atomic_rename(&sm, false) == K3W_ERR_CACHE_RENAME_FAILED);
    CHECK(sm.state == K3W_CACHE_QUARANTINED);

    /* Dir fsync failure -> QUARANTINED. */
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 7ULL) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload, sizeof(payload)) == K3W_OK);
    CHECK(k3w_cache_verify_and_fsync(&sm, true, sizeof(payload), payload_crc) == K3W_OK);
    CHECK(k3w_cache_atomic_rename(&sm, true) == K3W_OK);
    CHECK(k3w_cache_commit_ready(&sm, false) == K3W_ERR_CACHE_DIR_FSYNC_FAILED);
    CHECK(sm.state == K3W_CACHE_QUARANTINED);

    /* Mid-staging crash recovery -> QUARANTINED. */
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 8ULL) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload, 12u) == K3W_OK);
    CHECK(k3w_cache_abort_or_crash(&sm) == K3W_ERR_CACHE_PARTIAL_PAYLOAD);
    CHECK(sm.state == K3W_CACHE_QUARANTINED);
    CHECK(sm.quarantined_count == 7ULL);

    /* Validation rejects driver/NEO/vendor/device/stepping/IGC/SHA/flags/AOT mismatch. */
    bad_key = key;
    (void)snprintf(bad_key.driver_version, sizeof(bad_key.driver_version), "32.0.101.9999");
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_DRIVER_VER);

    bad_key = key;
    (void)snprintf(bad_key.neo_version, sizeof(bad_key.neo_version), "26.45.00000.1");
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_NEO_VER);

    bad_key = key;
    bad_key.device_id = 0xE20Bu;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_DEVICE_ID);

    bad_key = key;
    bad_key.device_vendor_id = 0x10DEu;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_VENDOR_ID);

    bad_key = key;
    bad_key.device_stepping = 0x05u;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_STEPPING);

    bad_key = key;
    bad_key.igc_build_hash ^= 1ULL;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_IGC_HASH);

    bad_key = key;
    bad_key.kernel_sha256[31] ^= 0x80u;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_KERNEL_SHA256);

    bad_key = key;
    (void)snprintf(bad_key.build_flags, sizeof(bad_key.build_flags), "-cl-std=CL3.0");
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_BUILD_FLAGS);

    bad_key = key;
    (void)snprintf(bad_key.aot_target, sizeof(bad_key.aot_target), "bmg_g21");
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &bad_key,
                                             payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_KEY_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_AOT_TARGET);

    /* Manifest magic, schema, fsync flag, manifest CRC, partial & corrupt payload. */
    m = good_manifest;
    m.magic ^= 1u;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &m, &key, payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_BAD_MAGIC);

    m = good_manifest;
    m.schema_version = 2u;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &m, &key, payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_SCHEMA_MISMATCH);
    CHECK(diff == K3W_KEY_DIFF_SCHEMA);

    m = good_manifest;
    m.fsync_verified = false;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &m, &key, payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_UNFSYNCED);

    m = good_manifest;
    m.generation += 1ULL; /* invalidates manifest_crc32c */
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &m, &key, payload, sizeof(payload), &diff) ==
          K3W_ERR_CACHE_CORRUPT_MANIFEST);

    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &key,
                                             payload, sizeof(payload) - 1u, &diff) ==
          K3W_ERR_CACHE_PARTIAL_PAYLOAD);

    memcpy(corrupt_payload, payload, sizeof(payload));
    corrupt_payload[17] ^= 0x04u;
    CHECK(k3w_cache_validate_loaded_manifest(&sm, &good_manifest, &key,
                                             corrupt_payload, sizeof(corrupt_payload), &diff) ==
          K3W_ERR_CACHE_CORRUPT_PAYLOAD);
    CHECK(sm.rejected_loads == 15ULL);

    /* Re-staging with strictly higher generation after quarantine commits cleanly. */
    CHECK(k3w_cache_begin_staging(&sm, &key, sizeof(payload), 9ULL) == K3W_OK);
    CHECK(k3w_cache_stage_chunk(&sm, payload, sizeof(payload)) == K3W_OK);
    CHECK(k3w_cache_verify_and_fsync(&sm, true, sizeof(payload), payload_crc) == K3W_OK);
    CHECK(k3w_cache_atomic_rename(&sm, true) == K3W_OK);
    CHECK(k3w_cache_commit_ready(&sm, true) == K3W_OK);
    CHECK(sm.state == K3W_CACHE_READY);
    CHECK(sm.ready_commits == 2ULL);
    CHECK(sm.committed_manifest.generation == 9ULL);
    CHECK(sm.quarantined_count == 22ULL);
}

static void test_commit_formula_and_overflow(void) {
    uint64_t s;
    uint64_t out = 0ULL;
    uint64_t exp_fp64;
    uint32_t p;

    /* Exhaustive exact match vs FP64 ceil(1.011 * sum) + hpc + 1000 across [0, 100000]. */
    for (s = 0ULL; s <= 100000ULL; ++s) {
        CHECK(k3w_predict_wddm_commit_mib(s, 0ULL, 0ULL, K3W_WDDM_DEFAULT_INTERCEPT_MIB, &out) ==
              K3W_OK);
        exp_fp64 = (uint64_t)ceil(1.011 * (double)s) + 1000ULL;
        CHECK(out == exp_fp64);
    }

    /* Multiples of 1000 up to 5,000,000 MiB (~4.88 TiB) + hpc combinations. */
    for (s = 0ULL; s <= 5000000ULL; s += 1000ULL) {
        uint64_t vram = s / 2ULL;
        uint64_t vmm = s - vram;
        uint64_t hpc = (s / 1000ULL) % 4096ULL;
        CHECK(k3w_predict_wddm_commit_mib(vram, vmm, hpc, K3W_WDDM_DEFAULT_INTERCEPT_MIB, &out) ==
              K3W_OK);
        exp_fp64 = (uint64_t)ceil(1.011 * (double)(vram + vmm)) + hpc + 1000ULL;
        CHECK(out == exp_fp64);
    }

    /* Powers of two up to 2^44 MiB (still exact in binary64!). */
    for (p = 0u; p <= 44u; ++p) {
        uint64_t v = 1ULL << p;
        CHECK(k3w_predict_wddm_commit_mib(v, 0ULL, 512ULL, K3W_WDDM_DEFAULT_INTERCEPT_MIB, &out) ==
              K3W_OK);
        exp_fp64 = (uint64_t)ceil(1.011 * (double)v) + 512ULL + 1000ULL;
        CHECK(out == exp_fp64);
    }

    /* Hand-checked realistic Dell T2 Round-6 case: 12288 MiB VRAM + 2048 MiB VMM + 512 hpc. */
    CHECK(k3w_predict_wddm_commit_mib(12288ULL, 2048ULL, 512ULL,
                                      K3W_WDDM_DEFAULT_INTERCEPT_MIB, &out) == K3W_OK);
    /* 14336 * 1.011 = 14493.696 -> ceil = 14494 + 512 + 1000 = 16006. */
    CHECK(out == 16006ULL);

    /* UINT64_MAX overflow guards across every stage. */
    CHECK(k3w_predict_wddm_commit_mib(UINT64_MAX, 1ULL, 0ULL, 1000ULL, &out) == K3W_ERR_OVERFLOW);
    CHECK(k3w_predict_wddm_commit_mib(UINT64_MAX, 0ULL, 0ULL, 1000ULL, &out) == K3W_ERR_OVERFLOW);
    CHECK(k3w_predict_wddm_commit_mib(UINT64_MAX / 1011ULL * 1000ULL, 0ULL,
                                      UINT64_MAX, 0ULL, &out) == K3W_ERR_OVERFLOW);
    CHECK(k3w_predict_wddm_commit_mib(100ULL, 0ULL, UINT64_MAX - 100ULL, 1ULL, &out) ==
          K3W_ERR_OVERFLOW);
    CHECK(k3w_predict_wddm_commit_mib(100ULL, 0ULL, 0ULL, UINT64_MAX, &out) == K3W_ERR_OVERFLOW);
    CHECK(k3w_mul_permille_ceil_u64(UINT64_MAX, 1011u, &out) == K3W_ERR_OVERFLOW);
    CHECK(k3w_mul_permille_ceil_u64(UINT64_MAX, 220u, &out) == K3W_OK);
    CHECK(out == 4058283696216101356ULL);
}

static void test_host_pin_bounce_ring_and_guard(void) {
    uint64_t reserve = 0ULL;
    uint64_t raw = 0ULL;
    uint64_t max_b = 0ULL;
    uint64_t clamped = 0ULL;
    bool capped = false;
    k3w_moe_bounce_plan_t plan;
    k3w_wddm_guard_input_t in;
    k3w_wddm_guard_report_t rep;

    /* 16 GiB RAM (Win11 Home) cap <= 4096 MiB. */
    CHECK(k3w_compute_host_pin_budget_mib(16384ULL, 10240ULL, 0ULL,
                                          &reserve, &raw, &max_b, &clamped, &capped) == K3W_OK);
    CHECK(reserve == 12288ULL);
    CHECK(raw == 4096ULL);
    CHECK(max_b == 4096ULL);
    CHECK(clamped == 4096ULL);
    CHECK(capped);
    CHECK(k3w_check_host_pin_request_mib(16384ULL, 0ULL, 4096ULL) == K3W_OK);
    CHECK(k3w_check_host_pin_request_mib(16384ULL, 0ULL, 4097ULL) == K3W_ERR_PIN_BUDGET_EXCEEDED);

    /* 15.5 GiB RAM (Dell T2) => avail = 3584 MiB => floor GiB = 3072 MiB (<= 4096!). */
    CHECK(k3w_compute_host_pin_budget_mib(15872ULL, 8192ULL, 0ULL,
                                          &reserve, &raw, &max_b, &clamped, &capped) == K3W_OK);
    CHECK(reserve == 12288ULL);
    CHECK(max_b == 3072ULL);
    CHECK(clamped == 3072ULL);
    CHECK(capped);

    /* 12 GiB RAM => 0 MiB pin budget. */
    CHECK(k3w_compute_host_pin_budget_mib(12288ULL, 2048ULL, 0ULL,
                                          &reserve, &raw, &max_b, &clamped, &capped) == K3W_OK);
    CHECK(max_b == 0ULL);
    CHECK(clamped == 0ULL);

    /* 32 GiB / 64 GiB / 128 GiB match spec_xe2_runtime_and_kernel_wins.md §5A.1 table. */
    CHECK(k3w_compute_host_pin_budget_mib(32768ULL, 65536ULL, 16384ULL,
                                          &reserve, &raw, &max_b, &clamped, &capped) == K3W_OK);
    CHECK(reserve == 12288ULL && raw == 20480ULL && max_b == 16384ULL && !capped);

    CHECK(k3w_compute_host_pin_budget_mib(65536ULL, 65536ULL, 0ULL,
                                          &reserve, &raw, &max_b, &clamped, &capped) == K3W_OK);
    CHECK(raw == 50176ULL); /* floor(64 - 14.08) = 49 GiB = 50176 MiB */

    CHECK(k3w_compute_host_pin_budget_mib(131072ULL, 131072ULL, 0ULL,
                                          &reserve, &raw, &max_b, &clamped, &capped) == K3W_OK);
    CHECK(raw == 101376ULL); /* floor(128 - 28.16) = 99 GiB = 101376 MiB */

    /* 2x moe_wave bounce ring sizing & overflow. */
    CHECK(k3w_compute_moe_bounce_ring(8ULL, 16ULL * K3W_BYTES_PER_MIB, 4096ULL, &plan) == K3W_OK);
    CHECK(plan.wave_bytes == 128ULL * K3W_BYTES_PER_MIB);
    CHECK(plan.ring_bytes_aligned_4k == 256ULL * K3W_BYTES_PER_MIB);
    CHECK(plan.ring_mib_ceil == 256ULL);
    CHECK(plan.fits_pin_budget);
    CHECK(!plan.exceeds_slab_cap_2g);

    CHECK(k3w_compute_moe_bounce_ring(UINT64_MAX, 2ULL, 4096ULL, &plan) == K3W_ERR_OVERFLOW);
    CHECK(k3w_compute_moe_bounce_ring(1ULL, (UINT64_MAX / 2ULL) + 1ULL, 4096ULL, &plan) ==
          K3W_ERR_OVERFLOW);
    CHECK(k3w_compute_moe_bounce_ring(128ULL, 16ULL * K3W_BYTES_PER_MIB, 1024ULL, &plan) == K3W_OK);
    CHECK(!plan.fits_pin_budget);
    CHECK(plan.exceeds_slab_cap_2g);

    /* WDDM < 50 ms spin cap & Traps #6/#7 helpers. */
    CHECK(k3w_check_wddm_gpu_spin_cap_ns(true, K3W_WDDM_GPU_SPIN_CAP_NS - 1ULL) == K3W_OK);
    CHECK(k3w_check_wddm_gpu_spin_cap_ns(true, K3W_WDDM_GPU_SPIN_CAP_NS) ==
          K3W_ERR_WDDM_SPIN_CAP_EXCEEDED);
    CHECK(k3w_check_wddm_gpu_spin_cap_ns(true, 0ULL) == K3W_ERR_WDDM_SPIN_CAP_EXCEEDED);
    CHECK(k3w_check_wddm_gpu_spin_cap_ns(false, 100000000ULL) == K3W_OK);

    CHECK(k3w_check_vmm_ipc_mix(true, true) == K3W_ERR_VMM_IPC_MIX_FORBIDDEN);
    CHECK(k3w_check_vmm_ipc_mix(true, false) == K3W_OK);
    CHECK(k3w_check_cache_env_policy(true, true, true, true) == K3W_ERR_SYCL_CACHE_POLICY_UNSAFE);
    CHECK(k3w_check_cache_env_policy(false, false, true, false) == K3W_ERR_INVALID_CONFIG);
    CHECK(k3w_check_cache_env_policy(true, false, true, true) == K3W_OK);

    /* Full Win11 guard evaluation triggering warnings cleanly. */
    memset(&in, 0, sizeof(in));
    in.is_windows = true;
    in.vram_mib = 12288ULL;
    in.vmm_reserved_va_mib = 2048ULL;
    in.hpc_budget_mib = 512ULL;
    in.intercept_mib = K3W_WDDM_LEGACY_INTERCEPT_MIB;
    in.ram_total_mib = 15872ULL;
    in.missing_expert_mib = 8192ULL;
    in.requested_pin_mib = 4096ULL;
    in.staging_slab_mib = 3072ULL;
    in.max_active_experts_per_layer = 8ULL;
    in.max_expert_bytes = 16ULL * K3W_BYTES_PER_MIB;
    in.gpu_spin_cap_ns = 60000000ULL;
    in.batch_limit = 1u;
    in.is_vmm_expandable = true;
    in.used_for_ipc_allreduce = true;
    in.is_l0_v2_ur_or_readonly_fs = true;
    in.sycl_cache_persistent = true;
    in.neo_cache_persistent = true;
    in.has_neo_cache_dir = false;
    in.aspm_ac_0x2_detected = true;
    in.dxgi_available = true;
    in.dxgi_usage_mib = 11500ULL;
    in.dxgi_budget_mib = 11000ULL;
    in.pdh_available = true;
    in.pdh_gpu_committed_mib = 17000ULL;
    in.perfinfo_available = true;
    in.perfinfo_commit_total_mib = 19000ULL;
    in.perfinfo_commit_limit_mib = 20000ULL;

    CHECK(k3w_evaluate_wddm_guard(&in, &rep) == K3W_OK);
    CHECK((rep.warnings & K3W_WARN_INTERCEPT_BELOW_CALIBRATED) != 0u);
    CHECK((rep.warnings & K3W_WARN_VMM_RESERVE_HIGH) != 0u);
    CHECK((rep.warnings & K3W_WARN_HOST_PIN_CAPPED_4G) != 0u);
    CHECK((rep.warnings & K3W_WARN_PIN_EXCEEDS_BUDGET) != 0u);
    CHECK((rep.warnings & K3W_WARN_PAGEFILE_AUTOGROW) != 0u);
    CHECK((rep.warnings & K3W_WARN_STAGING_SLAB_TOO_LARGE) != 0u);
    CHECK((rep.warnings & K3W_WARN_SPIN_CAP_EXCEEDED) != 0u);
    CHECK((rep.warnings & K3W_WARN_WIN11_UNBATCHED_0XD1) != 0u);
    CHECK((rep.warnings & K3W_WARN_VMM_IPC_MIX) != 0u);
    CHECK((rep.warnings & K3W_WARN_SYCL_CACHE_PERSISTENT_RISK) != 0u);
    CHECK((rep.warnings & K3W_WARN_NEO_CACHE_DIR_MISSING) != 0u);
    CHECK((rep.warnings & K3W_WARN_ASPM_AC_0X2_WHEA17) != 0u);
    CHECK((rep.warnings & K3W_WARN_DXGI_BUDGET_EXCEEDED) != 0u);
    CHECK((rep.warnings & K3W_WARN_PDH_COMMIT_EXCEEDS_PRED) != 0u);
    CHECK((rep.warnings & K3W_WARN_COMMIT_RATIO_HIGH) != 0u);
    CHECK((rep.warnings & K3W_WARN_COMMIT_LIMIT_WITH_STEP) == 0u); /* 15831 + 2086 = 17917 <= 20000 */

    /* Clean Win11 32 GiB desktop profile produces zero warnings. */
    memset(&in, 0, sizeof(in));
    in.is_windows = true;
    in.vram_mib = 12288ULL;
    in.vmm_reserved_va_mib = 512ULL;
    in.hpc_budget_mib = 256ULL;
    in.intercept_mib = 0ULL; /* defaults to 1000 */
    in.ram_total_mib = 32768ULL;
    in.missing_expert_mib = 8192ULL;
    in.wddm_desktop_cap_mib = 14336ULL;
    in.requested_pin_mib = 4096ULL;
    in.staging_slab_mib = 256ULL;
    in.max_active_experts_per_layer = 8ULL;
    in.max_expert_bytes = 8ULL * K3W_BYTES_PER_MIB;
    in.gpu_spin_cap_ns = 40000000ULL;
    in.batch_limit = 64u;
    in.neo_cache_persistent = true;
    in.has_neo_cache_dir = true;
    CHECK(k3w_evaluate_wddm_guard(&in, &rep) == K3W_OK);
    CHECK(rep.warnings == K3W_WARN_NONE);
    CHECK(rep.predicted_commit_mib == 14197ULL); /* ceil(12800 * 1.011)=12941 + 256 + 1000 */

    /* pf_step overflow saturation check. */
    memset(&in, 0, sizeof(in));
    in.is_windows = true;
    in.vram_mib = 1000ULL;
    in.intercept_mib = UINT64_MAX - 1500ULL;
    in.perfinfo_available = true;
    in.perfinfo_commit_limit_mib = 100000ULL;
    CHECK(k3w_evaluate_wddm_guard(&in, &rep) == K3W_OK);
    CHECK(rep.pf_step_overflow);
    CHECK(rep.predicted_plus_pf_step_mib == UINT64_MAX);
    CHECK((rep.warnings & K3W_WARN_PF_STEP_OVERFLOW) != 0u);
    CHECK((rep.warnings & K3W_WARN_COMMIT_LIMIT_WITH_STEP) != 0u);
}

static void test_null_and_uninit_guards(void) {
    k3w_batcher_t b;
    k3w_cache_sm_t sm;
    k3w_cache_key_t k = make_valid_key();
    uint32_t out_u32 = 0u;
    uint64_t out_u64 = 0ULL;

    memset(&b, 0, sizeof(b));
    memset(&sm, 0, sizeof(sm));

    CHECK(k3w_batcher_init(NULL, NULL) == K3W_ERR_NULL_ARG);
    CHECK(k3w_batcher_append_cmd(&b, K3W_CMD_KERNEL, 0u, 0ULL, &out_u32) == K3W_ERR_INVALID_STATE);
    CHECK(k3w_batcher_try_imm_append(&b) == K3W_ERR_INVALID_STATE);
    CHECK(k3w_batcher_drain_before_imm_append(&b, 0ULL, NULL, NULL) == K3W_ERR_INVALID_STATE);
    CHECK(k3w_batcher_flush(&b, 0ULL, false) == K3W_ERR_INVALID_STATE);
    CHECK(!k3w_batcher_is_drained(&b));
    CHECK(k3w_batcher_cmds_per_submit_permille(NULL) == 0ULL);

    CHECK(k3w_cache_begin_staging(&sm, &k, 16ULL, 1ULL) == K3W_ERR_INVALID_STATE);
    CHECK(k3w_cache_validate_key(NULL) == K3W_ERR_NULL_ARG);
    CHECK(k3w_cache_compute_manifest_crc32c(NULL, &out_u32) == K3W_ERR_NULL_ARG);

    CHECK(k3w_predict_wddm_commit_mib(0ULL, 0ULL, 0ULL, 0ULL, NULL) == K3W_ERR_NULL_ARG);
    CHECK(k3w_mul_permille_ceil_u64(1ULL, 1000u, NULL) == K3W_ERR_NULL_ARG);
    CHECK(k3w_evaluate_wddm_guard(NULL, NULL) == K3W_ERR_NULL_ARG);
    CHECK(k3w_compute_host_pin_budget_mib(0ULL, 0ULL, 0ULL,
                                          &out_u64, &out_u64, &out_u64, &out_u64,
                                          (bool *)NULL) == K3W_ERR_NULL_ARG);
    CHECK(strcmp(k3w_status_str(K3W_OK), "K3W_OK") == 0);
    CHECK(strcmp(k3w_slot_state_str(K3W_SLOT_SUBMITTED), "SUBMITTED") == 0);
}

int main(void) {
    test_crc32c_vectors();
    test_batcher_ring_and_wraparound();
    test_drain_before_imm_append_and_events();
    test_cache_state_machine_and_invalidation();
    test_commit_formula_and_overflow();
    test_host_pin_bounce_ring_and_guard();
    test_null_and_uninit_guards();

    printf("k3_wddm_oracle tests: %u checks, %u failures\n", g_checks, g_failures);
    return (g_failures == 0u) ? 0 : 1;
}
