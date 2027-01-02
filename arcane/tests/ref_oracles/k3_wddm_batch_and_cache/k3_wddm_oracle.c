/*
 * k3_wddm_oracle.c — K3 Win11 WDDM Regular Cmdlist Batcher, Atomic Native-Binary
 *                    Cache State Machine & Calibrated Commit/Pin Guard Oracle
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Pure freestanding ISO C99 implementation:
 *   - Zero heap allocations
 *   - Zero libc / libm calls (empty `nm -u` under -ffreestanding -fno-stack-protector -O2)
 *   - Overflow-safe uint64_t integer math throughout
 */

#include "k3_wddm_oracle.h"

/* -------------------------------------------------------------------------
 * Freestanding byte helpers (avoid implicit libc memset/memcpy/memcmp calls)
 * ------------------------------------------------------------------------- */
static void k3w_zero_u8(uint8_t *dst, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = 0u;
    }
}

static void k3w_copy_u8(uint8_t *dst, const uint8_t *src, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = src[i];
    }
}

static void k3w_copy_char(char *dst, const char *src, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = src[i];
    }
}

static void k3w_zero_char(char *dst, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        dst[i] = '\0';
    }
}

static bool k3w_bounded_strlen(const char *s, size_t cap, size_t *out_len) {
    size_t i;
    for (i = 0u; i < cap; ++i) {
        if (s[i] == '\0') {
            *out_len = i;
            return true;
        }
    }
    return false;
}

static bool k3w_bounded_str_eq(const char *a, const char *b, size_t cap) {
    size_t la = 0u;
    size_t lb = 0u;
    size_t i;
    if (!k3w_bounded_strlen(a, cap, &la) || !k3w_bounded_strlen(b, cap, &lb)) {
        return false;
    }
    if (la != lb) {
        return false;
    }
    for (i = 0u; i < la; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

static bool k3w_u8_eq(const uint8_t *a, const uint8_t *b, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

static void k3w_put_le32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8u) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16u) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static void k3w_put_le64(uint8_t *dst, uint64_t v) {
    k3w_put_le32(dst, (uint32_t)(v & 0xFFFFFFFFULL));
    k3w_put_le32(dst + 4u, (uint32_t)((v >> 32u) & 0xFFFFFFFFULL));
}

static void k3w_copy_key(k3w_cache_key_t *dst, const k3w_cache_key_t *src) {
    dst->schema_version = src->schema_version;
    dst->device_vendor_id = src->device_vendor_id;
    dst->device_id = src->device_id;
    dst->device_stepping = src->device_stepping;
    k3w_copy_char(dst->driver_version, src->driver_version, K3W_CACHE_DRIVER_VER_MAX);
    k3w_copy_char(dst->neo_version, src->neo_version, K3W_CACHE_NEO_VER_MAX);
    dst->igc_build_hash = src->igc_build_hash;
    k3w_copy_u8(dst->kernel_sha256, src->kernel_sha256, K3W_CACHE_SHA256_BYTES);
    k3w_copy_char(dst->build_flags, src->build_flags, K3W_CACHE_BUILD_FLAGS_MAX);
    k3w_copy_char(dst->aot_target, src->aot_target, K3W_CACHE_AOT_TARGET_MAX);
}

static void k3w_zero_key(k3w_cache_key_t *k) {
    k->schema_version = 0u;
    k->device_vendor_id = 0u;
    k->device_id = 0u;
    k->device_stepping = 0u;
    k3w_zero_char(k->driver_version, K3W_CACHE_DRIVER_VER_MAX);
    k3w_zero_char(k->neo_version, K3W_CACHE_NEO_VER_MAX);
    k->igc_build_hash = 0ULL;
    k3w_zero_u8(k->kernel_sha256, K3W_CACHE_SHA256_BYTES);
    k3w_zero_char(k->build_flags, K3W_CACHE_BUILD_FLAGS_MAX);
    k3w_zero_char(k->aot_target, K3W_CACHE_AOT_TARGET_MAX);
}

static void k3w_copy_manifest(k3w_cache_manifest_t *dst, const k3w_cache_manifest_t *src) {
    dst->magic = src->magic;
    dst->schema_version = src->schema_version;
    k3w_copy_key(&dst->key, &src->key);
    dst->generation = src->generation;
    dst->payload_bytes = src->payload_bytes;
    dst->payload_crc32c = src->payload_crc32c;
    dst->fsync_verified = src->fsync_verified;
    dst->manifest_crc32c = src->manifest_crc32c;
}

static void k3w_zero_manifest(k3w_cache_manifest_t *m) {
    m->magic = 0u;
    m->schema_version = 0u;
    k3w_zero_key(&m->key);
    m->generation = 0ULL;
    m->payload_bytes = 0ULL;
    m->payload_crc32c = 0u;
    m->fsync_verified = false;
    m->manifest_crc32c = 0u;
}

/* -------------------------------------------------------------------------
 * Overflow-safe integer math & Castagnoli CRC32C
 * ------------------------------------------------------------------------- */
k3w_status_t k3w_mul_permille_ceil_u64(uint64_t value,
                                       uint32_t permille,
                                       uint64_t *out_ceil) {
    uint64_t whole;
    uint64_t frac;
    uint64_t whole_part;
    uint64_t q;
    uint64_t r;
    uint64_t q_part;
    uint64_t r_part;
    uint64_t acc;

    if (out_ceil == NULL) {
        return K3W_ERR_NULL_ARG;
    }

    whole = (uint64_t)(permille / 1000u);
    frac = (uint64_t)(permille % 1000u);

    if (whole != 0ULL && value > UINT64_MAX / whole) {
        return K3W_ERR_OVERFLOW;
    }
    whole_part = value * whole;

    q = value / 1000ULL;
    r = value % 1000ULL;

    if (frac != 0ULL && q > UINT64_MAX / frac) {
        return K3W_ERR_OVERFLOW;
    }
    q_part = q * frac;

    /* r <= 999 and frac <= 999 => r * frac + 999 <= 999000 (cannot overflow). */
    r_part = (r * frac + 999ULL) / 1000ULL;

    if (whole_part > UINT64_MAX - q_part) {
        return K3W_ERR_OVERFLOW;
    }
    acc = whole_part + q_part;

    if (acc > UINT64_MAX - r_part) {
        return K3W_ERR_OVERFLOW;
    }
    *out_ceil = acc + r_part;
    return K3W_OK;
}

/* Reflected Castagnoli polynomial (RFC 3720 CRC32C): 0x82F63B78. */
uint32_t k3w_crc32c_update(uint32_t crc_state, const void *data, size_t len) {
    const uint8_t *bytes = (const uint8_t *)data;
    uint32_t crc = crc_state;
    size_t i;
    uint32_t bit;

    if (bytes == NULL || len == 0u) {
        return crc;
    }

    for (i = 0u; i < len; ++i) {
        crc ^= (uint32_t)bytes[i];
        for (bit = 0u; bit < 8u; ++bit) {
            uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1u) ^ (0x82F63B78u & mask);
        }
    }
    return crc;
}

uint32_t k3w_crc32c_finalize(uint32_t crc_state) {
    return ~crc_state;
}

uint32_t k3w_crc32c(const void *data, size_t len) {
    return k3w_crc32c_finalize(k3w_crc32c_update(K3W_CRC32C_INIT, data, len));
}

uint32_t k3w_dispatch_cache_set(uint64_t key) {
    return (uint32_t)(((key * 11400714819323198485ULL) >> 58u) & 63ULL);
}

/* -------------------------------------------------------------------------
 * Subsystem A: Regular cmdlist batcher & 8-slot zeFence ring
 * ------------------------------------------------------------------------- */
void k3w_batcher_config_default(k3w_batcher_config_t *cfg, bool is_windows) {
    if (cfg == NULL) {
        return;
    }
    cfg->batch_limit = K3W_DEFAULT_BATCH_LIMIT;
    cfg->clamp_batch_limit = true;
    cfg->mode = K3W_CMDLIST_IN_ORDER;
    cfg->submit_path = K3W_SUBMIT_EXECUTE_CMDLISTS;
    cfg->dev_event_slot_count = K3W_MAX_DEVICE_EVENT_SLOTS;
    cfg->fence_timeout_ns = K3W_DEFAULT_FENCE_TIMEOUT_NS;
    cfg->pp_mark_interval_ns = K3W_PP_MARK_INTERVAL_NS;
    cfg->pp_marks_enabled = true;
    cfg->is_windows = is_windows;
    cfg->gpu_spin_cap_ns = is_windows ? (K3W_WDDM_GPU_SPIN_CAP_NS - 1ULL) : 0ULL;
}

void k3w_batcher_reset_stats(k3w_batcher_t *b) {
    if (b == NULL) {
        return;
    }
    b->stats.total_submits = 0ULL;
    b->stats.total_cmds = 0ULL;
    b->stats.early_flushes = 0ULL;
    b->stats.max_in_flight = 0ULL;
    b->stats.poll_spins = 0ULL;
    b->stats.poll_yields = 0ULL;
    b->stats.poll_blocking_waits = 0ULL;
    b->stats.slots_reclaimed = 0ULL;
    b->stats.imm_appends_allowed = 0ULL;
    b->stats.drain_before_imm_violations = 0ULL;
    b->stats.drain_completions = 0ULL;
    b->stats.dev_event_host_rejects = 0ULL;
    b->stats.hot_host_reset_rejects = 0ULL;
    b->stats.fault_count = 0ULL;
}

k3w_status_t k3w_batcher_init(k3w_batcher_t *b, const k3w_batcher_config_t *cfg) {
    k3w_batcher_config_t eff;
    k3w_status_t st;
    uint32_t i;

    if (b == NULL || cfg == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (cfg->mode != K3W_CMDLIST_IN_ORDER && cfg->mode != K3W_CMDLIST_UNORDERED) {
        return K3W_ERR_INVALID_CONFIG;
    }
    if (cfg->submit_path != K3W_SUBMIT_EXECUTE_CMDLISTS &&
        cfg->submit_path != K3W_SUBMIT_IMM_APPEND_EXP) {
        return K3W_ERR_INVALID_CONFIG;
    }
    if (cfg->dev_event_slot_count > K3W_MAX_DEVICE_EVENT_SLOTS) {
        return K3W_ERR_INVALID_CONFIG;
    }

    eff = *cfg;
    if (eff.batch_limit == 0u) {
        eff.batch_limit = K3W_DEFAULT_BATCH_LIMIT;
    } else if (eff.clamp_batch_limit) {
        if (eff.batch_limit < K3W_MIN_BATCH_LIMIT) {
            eff.batch_limit = K3W_MIN_BATCH_LIMIT;
        } else if (eff.batch_limit > K3W_MAX_BATCH_LIMIT) {
            eff.batch_limit = K3W_MAX_BATCH_LIMIT;
        }
    } else {
        if (eff.batch_limit < K3W_MIN_BATCH_LIMIT || eff.batch_limit > K3W_MAX_BATCH_LIMIT) {
            return K3W_ERR_INVALID_CONFIG;
        }
    }

    if (eff.fence_timeout_ns == 0ULL) {
        eff.fence_timeout_ns = K3W_DEFAULT_FENCE_TIMEOUT_NS;
    }
    if (eff.pp_mark_interval_ns == 0ULL) {
        eff.pp_mark_interval_ns = K3W_PP_MARK_INTERVAL_NS;
    }

    st = k3w_check_wddm_gpu_spin_cap_ns(eff.is_windows, eff.gpu_spin_cap_ns);
    if (st != K3W_OK) {
        return st;
    }

    b->cfg = eff;
    for (i = 0u; i < K3W_RING_SIZE; ++i) {
        b->slots[i].slot_index = i;
        b->slots[i].state = K3W_SLOT_IDLE;
        b->slots[i].cmd_count = 0u;
        b->slots[i].submit_seq = 0ULL;
        b->slots[i].submitted_ns = 0ULL;
        b->slots[i].fence_signaled = false;
        b->slots[i].early_flushed = false;
        b->slots[i].dev_event_mask = 0ULL;
    }
    for (i = 0u; i < K3W_MAX_DEVICE_EVENT_SLOTS; ++i) {
        b->dev_events[i].state = K3W_DEV_EV_UNALLOCATED;
        b->dev_events[i].is_host_visible = false;
        b->dev_events[i].counter_based_non_imm = false;
        b->dev_events[i].last_submit_seq = 0ULL;
        b->dev_events[i].pending_ring_mask = 0u;
        b->dev_events[i].gpu_resets = 0ULL;
        b->dev_events[i].signals = 0ULL;
        b->dev_events[i].waits = 0ULL;
        b->dev_events[i].host_reset_rejections = 0ULL;
    }
    k3w_batcher_reset_stats(b);
    b->head = 0ULL;
    b->tail = 0ULL;
    b->in_flight = 0ULL;
    b->next_submit_seq = 1ULL;
    b->last_mark_ns = 0ULL;
    b->has_recording_slot = false;
    b->drain_state = K3W_DRAIN_CLEAN;
    b->faulted = false;
    b->fault_reason = K3W_OK;
    b->initialized = true;
    return K3W_OK;
}

static k3w_status_t k3w_batcher_latch_fault(k3w_batcher_t *b, k3w_status_t reason) {
    b->faulted = true;
    b->fault_reason = reason;
    if (b->stats.fault_count < UINT64_MAX) {
        b->stats.fault_count++;
    }
    return reason;
}

static void k3w_batcher_update_drain_state(k3w_batcher_t *b) {
    if (b->in_flight == 0ULL && !b->has_recording_slot) {
        b->drain_state = K3W_DRAIN_CLEAN;
    } else if (b->drain_state == K3W_DRAIN_CLEAN) {
        b->drain_state = K3W_DRAIN_REQUIRED;
    }
}

static void k3w_batcher_release_slot_events(k3w_batcher_t *b, k3w_batch_slot_t *slot) {
    uint64_t mask = slot->dev_event_mask;
    uint8_t slot_bit = (uint8_t)(1u << slot->slot_index);
    uint32_t i;

    for (i = 0u; i < b->cfg.dev_event_slot_count; ++i) {
        if ((mask & (1ULL << i)) != 0ULL) {
            k3w_dev_event_slot_t *ev = &b->dev_events[i];
            ev->pending_ring_mask = (uint8_t)(ev->pending_ring_mask & (uint8_t)(~slot_bit));
            if (ev->pending_ring_mask == 0u) {
                if (ev->state == K3W_DEV_EV_SIGNAL_PENDING) {
                    ev->state = K3W_DEV_EV_SIGNALED;
                } else if (ev->state == K3W_DEV_EV_WAIT_PENDING) {
                    ev->state = K3W_DEV_EV_RESET;
                }
            }
        }
    }
    slot->dev_event_mask = 0ULL;
}

static void k3w_batcher_reset_slot_idle(k3w_batcher_t *b, k3w_batch_slot_t *slot) {
    k3w_batcher_release_slot_events(b, slot);
    slot->state = K3W_SLOT_IDLE;
    slot->cmd_count = 0u;
    slot->submit_seq = 0ULL;
    slot->submitted_ns = 0ULL;
    slot->fence_signaled = false;
    slot->early_flushed = false;
    if (b->in_flight > 0ULL) {
        b->in_flight--;
    }
    b->tail++;
    if (b->stats.slots_reclaimed < UINT64_MAX) {
        b->stats.slots_reclaimed++;
    }
    k3w_batcher_update_drain_state(b);
}

k3w_status_t k3w_batcher_register_dev_event(k3w_batcher_t *b,
                                            uint32_t ev_idx,
                                            bool is_host_visible,
                                            bool counter_based_non_imm) {
    k3w_dev_event_slot_t *ev;

    if (b == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!b->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (b->faulted) {
        return K3W_ERR_FAULTED;
    }
    if (ev_idx >= b->cfg.dev_event_slot_count) {
        return K3W_ERR_INVALID_SLOT;
    }
    if (is_host_visible) {
        if (b->stats.dev_event_host_rejects < UINT64_MAX) {
            b->stats.dev_event_host_rejects++;
        }
        return K3W_ERR_HOST_EVENT_IN_DEV_POOL;
    }
    ev = &b->dev_events[ev_idx];
    if (ev->pending_ring_mask != 0u) {
        return K3W_ERR_EVENT_BUSY;
    }
    ev->state = K3W_DEV_EV_RESET;
    ev->is_host_visible = false;
    ev->counter_based_non_imm = counter_based_non_imm;
    ev->last_submit_seq = 0ULL;
    ev->pending_ring_mask = 0u;
    return K3W_OK;
}

k3w_status_t k3w_batcher_reject_host_reset_dev_event(k3w_batcher_t *b,
                                                     uint32_t ev_idx) {
    if (b == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!b->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (ev_idx >= b->cfg.dev_event_slot_count) {
        return K3W_ERR_INVALID_SLOT;
    }
    if (b->dev_events[ev_idx].host_reset_rejections < UINT64_MAX) {
        b->dev_events[ev_idx].host_reset_rejections++;
    }
    if (b->stats.hot_host_reset_rejects < UINT64_MAX) {
        b->stats.hot_host_reset_rejects++;
    }
    return K3W_ERR_HOT_HOST_RESET_FORBIDDEN;
}

static bool k3w_cmd_uses_dev_event(k3w_cmd_kind_t kind) {
    return (kind == K3W_CMD_EVENT_RESET_GPU ||
            kind == K3W_CMD_EVENT_SIGNAL_DEV ||
            kind == K3W_CMD_EVENT_WAIT_DEV);
}

k3w_status_t k3w_batcher_reclaim_oldest(k3w_batcher_t *b,
                                        k3w_poll_slot_fn poll_fn,
                                        void *user_ctx) {
    k3w_batch_slot_t *slot;
    uint32_t it;
    k3w_poll_result_t pr;

    if (b == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!b->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (b->faulted) {
        return K3W_ERR_FAULTED;
    }
    if (b->in_flight == 0ULL) {
        return K3W_ERR_INVALID_STATE;
    }

    slot = &b->slots[b->tail % K3W_RING_SIZE];
    if (slot->state != K3W_SLOT_SUBMITTED) {
        return k3w_batcher_latch_fault(b, K3W_ERR_INVALID_STATE);
    }

    if (poll_fn == NULL) {
        if (!slot->fence_signaled) {
            return K3W_ERR_RING_FULL;
        }
        k3w_batcher_reset_slot_idle(b, slot);
        return K3W_OK;
    }

    /* Phase 1: short spin (caller inserts CPU pause every K3W_POLL_PAUSE_STRIDE polls). */
    for (it = 0u; it < K3W_POLL_SPIN_ITERS; ++it) {
        if (b->stats.poll_spins < UINT64_MAX) {
            b->stats.poll_spins++;
        }
        pr = poll_fn(user_ctx, slot->slot_index, slot->submit_seq, false, 0ULL);
        if (pr == K3W_POLL_READY) {
            k3w_batcher_reset_slot_idle(b, slot);
            return K3W_OK;
        }
        if (pr == K3W_POLL_TIMEOUT) {
            return k3w_batcher_latch_fault(b, K3W_ERR_TIMEOUT);
        }
        if (pr == K3W_POLL_DEVICE_LOST) {
            return k3w_batcher_latch_fault(b, K3W_ERR_DEVICE_LOST);
        }
        if (pr != K3W_POLL_NOT_READY) {
            return k3w_batcher_latch_fault(b, K3W_ERR_DEVICE_LOST);
        }
    }

    /* Phase 2: cooperative yield (strictly 1 query per yield). */
    for (it = 0u; it < K3W_POLL_YIELD_ITERS; ++it) {
        if (b->stats.poll_yields < UINT64_MAX) {
            b->stats.poll_yields++;
        }
        pr = poll_fn(user_ctx, slot->slot_index, slot->submit_seq, false, 0ULL);
        if (pr == K3W_POLL_READY) {
            k3w_batcher_reset_slot_idle(b, slot);
            return K3W_OK;
        }
        if (pr == K3W_POLL_TIMEOUT) {
            return k3w_batcher_latch_fault(b, K3W_ERR_TIMEOUT);
        }
        if (pr == K3W_POLL_DEVICE_LOST) {
            return k3w_batcher_latch_fault(b, K3W_ERR_DEVICE_LOST);
        }
        if (pr != K3W_POLL_NOT_READY) {
            return k3w_batcher_latch_fault(b, K3W_ERR_DEVICE_LOST);
        }
    }

    /* Phase 3: bounded OS wait (never infinite hang). */
    if (b->stats.poll_blocking_waits < UINT64_MAX) {
        b->stats.poll_blocking_waits++;
    }
    pr = poll_fn(user_ctx, slot->slot_index, slot->submit_seq, true, b->cfg.fence_timeout_ns);
    if (pr == K3W_POLL_READY) {
        k3w_batcher_reset_slot_idle(b, slot);
        return K3W_OK;
    }
    if (pr == K3W_POLL_TIMEOUT || pr == K3W_POLL_NOT_READY) {
        return k3w_batcher_latch_fault(b, K3W_ERR_TIMEOUT);
    }
    return k3w_batcher_latch_fault(b, K3W_ERR_DEVICE_LOST);
}

static k3w_status_t k3w_batcher_acquire_recording_slot(k3w_batcher_t *b,
                                                       k3w_batch_slot_t **out_slot) {
    k3w_batch_slot_t *slot = &b->slots[b->head % K3W_RING_SIZE];

    if (slot->state == K3W_SLOT_SUBMITTED) {
        /* When the 8-slot ring wraps around, oldest slot is at head % 8 == tail % 8. */
        if (b->in_flight != K3W_RING_SIZE || (b->head % K3W_RING_SIZE) != (b->tail % K3W_RING_SIZE)) {
            return k3w_batcher_latch_fault(b, K3W_ERR_INVALID_STATE);
        }
        if (!slot->fence_signaled) {
            return K3W_ERR_RING_FULL;
        }
        k3w_batcher_reset_slot_idle(b, slot);
    }

    if (slot->state == K3W_SLOT_IDLE) {
        slot->cmd_count = 0u;
        slot->submit_seq = 0ULL;
        slot->submitted_ns = 0ULL;
        slot->fence_signaled = false;
        slot->early_flushed = false;
        slot->dev_event_mask = 0ULL;
        slot->state = K3W_SLOT_RECORDING;
        b->has_recording_slot = true;
        b->drain_state = K3W_DRAIN_REQUIRED;
    }
    *out_slot = slot;
    return K3W_OK;
}

k3w_status_t k3w_batcher_flush(k3w_batcher_t *b, uint64_t now_ns, bool early) {
    k3w_batch_slot_t *slot;
    uint32_t i;

    if (b == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!b->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (b->faulted) {
        return K3W_ERR_FAULTED;
    }
    if (!b->has_recording_slot) {
        return K3W_OK;
    }

    slot = &b->slots[b->head % K3W_RING_SIZE];
    if (slot->state != K3W_SLOT_RECORDING) {
        return k3w_batcher_latch_fault(b, K3W_ERR_INVALID_STATE);
    }

    /* Empty open recording slot closes cleanly without issuing a dummy submit. */
    if (slot->cmd_count == 0u) {
        slot->state = K3W_SLOT_IDLE;
        slot->dev_event_mask = 0ULL;
        b->has_recording_slot = false;
        k3w_batcher_update_drain_state(b);
        return K3W_OK;
    }

    if (b->head == UINT64_MAX || b->next_submit_seq == UINT64_MAX ||
        b->stats.total_submits == UINT64_MAX ||
        slot->cmd_count > UINT64_MAX - b->stats.total_cmds) {
        return k3w_batcher_latch_fault(b, K3W_ERR_OVERFLOW);
    }

    slot->submit_seq = b->next_submit_seq;
    slot->submitted_ns = now_ns;
    slot->fence_signaled = false;
    slot->early_flushed = early;
    slot->state = K3W_SLOT_SUBMITTED;

    for (i = 0u; i < b->cfg.dev_event_slot_count; ++i) {
        if ((slot->dev_event_mask & (1ULL << i)) != 0ULL) {
            b->dev_events[i].last_submit_seq = slot->submit_seq;
        }
    }

    b->next_submit_seq++;
    b->head++;
    b->in_flight++;
    b->has_recording_slot = false;
    b->stats.total_submits++;
    b->stats.total_cmds += (uint64_t)slot->cmd_count;
    if (early && b->stats.early_flushes < UINT64_MAX) {
        b->stats.early_flushes++;
    }
    if (b->in_flight > b->stats.max_in_flight) {
        b->stats.max_in_flight = b->in_flight;
    }
    b->drain_state = K3W_DRAIN_REQUIRED;
    return K3W_OK;
}

k3w_status_t k3w_batcher_append_cmd(k3w_batcher_t *b,
                                    k3w_cmd_kind_t kind,
                                    uint32_t dev_ev_idx,
                                    uint64_t now_ns,
                                    uint32_t *out_slot_idx) {
    k3w_batch_slot_t *slot = NULL;
    k3w_status_t st;
    uint8_t slot_bit;

    if (b == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!b->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (b->faulted) {
        return K3W_ERR_FAULTED;
    }
    if (kind < K3W_CMD_KERNEL || kind > K3W_CMD_EVENT_WAIT_DEV) {
        return K3W_ERR_INVALID_CONFIG;
    }

    if (k3w_cmd_uses_dev_event(kind)) {
        if (dev_ev_idx >= b->cfg.dev_event_slot_count) {
            return K3W_ERR_INVALID_SLOT;
        }
        if (b->dev_events[dev_ev_idx].state == K3W_DEV_EV_UNALLOCATED) {
            return K3W_ERR_INVALID_STATE;
        }
        if (b->dev_events[dev_ev_idx].is_host_visible) {
            if (b->stats.dev_event_host_rejects < UINT64_MAX) {
                b->stats.dev_event_host_rejects++;
            }
            return K3W_ERR_HOST_EVENT_IN_DEV_POOL;
        }
    }

    st = k3w_batcher_acquire_recording_slot(b, &slot);
    if (st != K3W_OK) {
        return st;
    }

    if (slot->cmd_count >= b->cfg.batch_limit) {
        st = k3w_batcher_flush(b, now_ns, false);
        if (st != K3W_OK) {
            return st;
        }
        st = k3w_batcher_acquire_recording_slot(b, &slot);
        if (st != K3W_OK) {
            return st;
        }
    }

    slot_bit = (uint8_t)(1u << slot->slot_index);
    if (k3w_cmd_uses_dev_event(kind)) {
        k3w_dev_event_slot_t *ev = &b->dev_events[dev_ev_idx];
        if (kind == K3W_CMD_EVENT_RESET_GPU) {
            /* In unordered mode, resetting an event still referenced by another
             * in-flight ring slot could race with a live signal/wait. */
            if (b->cfg.mode == K3W_CMDLIST_UNORDERED &&
                (ev->pending_ring_mask & (uint8_t)(~slot_bit)) != 0u) {
                return K3W_ERR_EVENT_BUSY;
            }
            ev->state = K3W_DEV_EV_RESET;
            if (ev->gpu_resets < UINT64_MAX) {
                ev->gpu_resets++;
            }
        } else if (kind == K3W_CMD_EVENT_SIGNAL_DEV) {
            ev->state = K3W_DEV_EV_SIGNAL_PENDING;
            if (ev->signals < UINT64_MAX) {
                ev->signals++;
            }
        } else {
            ev->state = K3W_DEV_EV_WAIT_PENDING;
            if (ev->waits < UINT64_MAX) {
                ev->waits++;
            }
        }
        ev->pending_ring_mask = (uint8_t)(ev->pending_ring_mask | slot_bit);
        slot->dev_event_mask |= (1ULL << dev_ev_idx);
    }

    slot->cmd_count++;
    if (out_slot_idx != NULL) {
        *out_slot_idx = slot->slot_index;
    }

    if (b->cfg.pp_marks_enabled) {
        if (b->last_mark_ns == 0ULL && now_ns > 0ULL) {
            b->last_mark_ns = now_ns;
        } else if (now_ns > b->last_mark_ns &&
                   (now_ns - b->last_mark_ns) >= b->cfg.pp_mark_interval_ns) {
            b->last_mark_ns = now_ns;
            st = k3w_batcher_flush(b, now_ns, true);
            if (st != K3W_OK) {
                return st;
            }
        }
    }
    return K3W_OK;
}

k3w_status_t k3w_batcher_append_dev_event_reset(k3w_batcher_t *b,
                                                uint32_t dev_ev_idx,
                                                uint64_t now_ns,
                                                uint32_t *out_slot_idx) {
    return k3w_batcher_append_cmd(b, K3W_CMD_EVENT_RESET_GPU, dev_ev_idx, now_ns, out_slot_idx);
}

k3w_status_t k3w_batcher_signal_slot(k3w_batcher_t *b, uint32_t slot_idx) {
    if (b == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!b->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (slot_idx >= K3W_RING_SIZE) {
        return K3W_ERR_INVALID_SLOT;
    }
    if (b->slots[slot_idx].state != K3W_SLOT_SUBMITTED) {
        return K3W_ERR_INVALID_STATE;
    }
    b->slots[slot_idx].fence_signaled = true;
    return K3W_OK;
}

bool k3w_batcher_is_drained(const k3w_batcher_t *b) {
    if (b == NULL || !b->initialized || b->faulted) {
        return false;
    }
    return (!b->has_recording_slot && b->in_flight == 0ULL &&
            b->drain_state == K3W_DRAIN_CLEAN);
}

k3w_status_t k3w_batcher_try_imm_append(k3w_batcher_t *b) {
    if (b == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!b->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (b->faulted) {
        return K3W_ERR_FAULTED;
    }
    if (b->has_recording_slot || b->in_flight != 0ULL) {
        b->drain_state = K3W_DRAIN_REQUIRED;
        if (b->stats.drain_before_imm_violations < UINT64_MAX) {
            b->stats.drain_before_imm_violations++;
        }
        return K3W_ERR_DRAIN_REQUIRED;
    }
    b->drain_state = K3W_DRAIN_CLEAN;
    if (b->stats.imm_appends_allowed < UINT64_MAX) {
        b->stats.imm_appends_allowed++;
    }
    return K3W_OK;
}

k3w_status_t k3w_batcher_drain_before_imm_append(k3w_batcher_t *b,
                                                 uint64_t now_ns,
                                                 k3w_poll_slot_fn poll_fn,
                                                 void *user_ctx) {
    bool did_work;
    k3w_status_t st;

    if (b == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!b->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (b->faulted) {
        return K3W_ERR_FAULTED;
    }

    did_work = (b->has_recording_slot || b->in_flight != 0ULL);
    if (!did_work) {
        b->drain_state = K3W_DRAIN_CLEAN;
        return K3W_OK;
    }

    b->drain_state = K3W_DRAIN_IN_PROGRESS;
    if (b->has_recording_slot) {
        st = k3w_batcher_flush(b, now_ns, false);
        if (st != K3W_OK) {
            if (!b->faulted) {
                b->drain_state = K3W_DRAIN_REQUIRED;
            }
            return st;
        }
    }

    while (b->in_flight > 0ULL) {
        st = k3w_batcher_reclaim_oldest(b, poll_fn, user_ctx);
        if (st != K3W_OK) {
            if (!b->faulted) {
                b->drain_state = K3W_DRAIN_REQUIRED;
            }
            return st;
        }
    }

    b->drain_state = K3W_DRAIN_CLEAN;
    if (b->stats.drain_completions < UINT64_MAX) {
        b->stats.drain_completions++;
    }
    return K3W_OK;
}

k3w_status_t k3w_batcher_sync_all(k3w_batcher_t *b,
                                  uint64_t now_ns,
                                  k3w_poll_slot_fn poll_fn,
                                  void *user_ctx) {
    return k3w_batcher_drain_before_imm_append(b, now_ns, poll_fn, user_ctx);
}

uint64_t k3w_batcher_cmds_per_submit_permille(const k3w_batcher_t *b) {
    uint64_t q;
    uint64_t r;
    if (b == NULL || b->stats.total_submits == 0ULL) {
        return 0ULL;
    }
    q = b->stats.total_cmds / b->stats.total_submits;
    r = b->stats.total_cmds % b->stats.total_submits;
    if (q > UINT64_MAX / 1000ULL) {
        return UINT64_MAX;
    }
    /* Compute floor(r * 1000 / total_submits) safely. */
    if (r > UINT64_MAX / 1000ULL) {
        return q * 1000ULL + (r / (b->stats.total_submits / 1000ULL + 1ULL));
    }
    return q * 1000ULL + (r * 1000ULL) / b->stats.total_submits;
}

bool k3w_batcher_meets_stress_gate(const k3w_batcher_t *b) {
    if (b == NULL || !b->initialized || b->faulted) {
        return false;
    }
    if (b->stats.total_cmds < K3W_STRESS_MIN_TOTAL_CMDS) {
        return false;
    }
    if (b->stats.max_in_flight > (uint64_t)K3W_RING_SIZE) {
        return false;
    }
    if (b->stats.fault_count != 0ULL) {
        return false;
    }
    return k3w_batcher_cmds_per_submit_permille(b) >=
           ((uint64_t)K3W_STRESS_MIN_CMDS_PER_SUBMIT * 1000ULL);
}

/* -------------------------------------------------------------------------
 * Subsystem B: Atomic zeModuleGetNativeBinary cache & CRC32C manifest
 * ------------------------------------------------------------------------- */
static bool k3w_validate_id_str(const char *s, size_t cap, bool allow_empty) {
    size_t len = 0u;
    size_t i;

    if (!k3w_bounded_strlen(s, cap, &len)) {
        return false;
    }
    if (!allow_empty && len == 0u) {
        return false;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        /* Reject ASCII control characters, path separators, and parent traversal. */
        if (c < 0x20u || c == 0x7Fu || c == '/' || c == '\\') {
            return false;
        }
        if (i + 1u < len && s[i] == '.' && s[i + 1u] == '.') {
            return false;
        }
    }
    return true;
}

static bool k3w_validate_flags_str(const char *s, size_t cap) {
    size_t len = 0u;
    size_t i;

    if (!k3w_bounded_strlen(s, cap, &len)) {
        return false;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20u || c == 0x7Fu) {
            return false;
        }
    }
    return true;
}

void k3w_cache_sm_init(k3w_cache_sm_t *sm) {
    if (sm == NULL) {
        return;
    }
    sm->state = K3W_CACHE_EMPTY;
    sm->initialized = true;
    sm->has_committed_ready = false;
    k3w_zero_manifest(&sm->committed_manifest);
    k3w_zero_manifest(&sm->staging_manifest);
    sm->expected_payload_bytes = 0ULL;
    sm->staged_bytes = 0ULL;
    sm->running_crc32c = K3W_CRC32C_INIT;
    sm->last_generation = 0ULL;
    sm->tmp_file_present = false;
    sm->tmp_file_quarantined = false;
    sm->rename_committed = false;
    sm->ready_commits = 0ULL;
    sm->quarantined_count = 0ULL;
    sm->rejected_loads = 0ULL;
    sm->invalid_transitions = 0ULL;
    sm->last_mismatch_mask = K3W_KEY_DIFF_NONE;
    sm->last_error = K3W_OK;
}

k3w_status_t k3w_cache_validate_key(const k3w_cache_key_t *key) {
    if (key == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (key->schema_version != K3W_CACHE_SCHEMA_VERSION) {
        return K3W_ERR_INVALID_KEY;
    }
    if (key->device_id == 0u) {
        return K3W_ERR_INVALID_KEY;
    }
    if (!k3w_validate_id_str(key->driver_version, K3W_CACHE_DRIVER_VER_MAX, false)) {
        return K3W_ERR_INVALID_KEY;
    }
    if (!k3w_validate_id_str(key->neo_version, K3W_CACHE_NEO_VER_MAX, false)) {
        return K3W_ERR_INVALID_KEY;
    }
    if (!k3w_validate_flags_str(key->build_flags, K3W_CACHE_BUILD_FLAGS_MAX)) {
        return K3W_ERR_INVALID_KEY;
    }
    if (!k3w_validate_id_str(key->aot_target, K3W_CACHE_AOT_TARGET_MAX, false)) {
        return K3W_ERR_INVALID_KEY;
    }
    return K3W_OK;
}

uint32_t k3w_cache_compare_keys(const k3w_cache_key_t *a, const k3w_cache_key_t *b) {
    uint32_t diff = K3W_KEY_DIFF_NONE;

    if (a == NULL || b == NULL) {
        return 0xFFFFFFFFu;
    }
    if (a->schema_version != b->schema_version) {
        diff |= K3W_KEY_DIFF_SCHEMA;
    }
    if (a->device_vendor_id != b->device_vendor_id) {
        diff |= K3W_KEY_DIFF_VENDOR_ID;
    }
    if (a->device_id != b->device_id) {
        diff |= K3W_KEY_DIFF_DEVICE_ID;
    }
    if (a->device_stepping != b->device_stepping) {
        diff |= K3W_KEY_DIFF_STEPPING;
    }
    if (!k3w_bounded_str_eq(a->driver_version, b->driver_version, K3W_CACHE_DRIVER_VER_MAX)) {
        diff |= K3W_KEY_DIFF_DRIVER_VER;
    }
    if (!k3w_bounded_str_eq(a->neo_version, b->neo_version, K3W_CACHE_NEO_VER_MAX)) {
        diff |= K3W_KEY_DIFF_NEO_VER;
    }
    if (a->igc_build_hash != b->igc_build_hash) {
        diff |= K3W_KEY_DIFF_IGC_HASH;
    }
    if (!k3w_u8_eq(a->kernel_sha256, b->kernel_sha256, K3W_CACHE_SHA256_BYTES)) {
        diff |= K3W_KEY_DIFF_KERNEL_SHA256;
    }
    if (!k3w_bounded_str_eq(a->build_flags, b->build_flags, K3W_CACHE_BUILD_FLAGS_MAX)) {
        diff |= K3W_KEY_DIFF_BUILD_FLAGS;
    }
    if (!k3w_bounded_str_eq(a->aot_target, b->aot_target, K3W_CACHE_AOT_TARGET_MAX)) {
        diff |= K3W_KEY_DIFF_AOT_TARGET;
    }
    return diff;
}

static void k3w_append_canon_str(uint8_t *buf, size_t *pos, const char *s, size_t cap) {
    size_t len = 0u;
    size_t i;
    (void)k3w_bounded_strlen(s, cap, &len);
    for (i = 0u; i < cap; ++i) {
        buf[*pos + i] = (i < len) ? (uint8_t)s[i] : 0u;
    }
    *pos += cap;
}

k3w_status_t k3w_cache_compute_manifest_crc32c(const k3w_cache_manifest_t *m,
                                               uint32_t *out_crc) {
    uint8_t buf[K3W_CACHE_MANIFEST_CANON_BYTES];
    size_t pos = 0u;
    size_t tmp_len = 0u;

    if (m == NULL || out_crc == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!k3w_bounded_strlen(m->key.driver_version, K3W_CACHE_DRIVER_VER_MAX, &tmp_len) ||
        !k3w_bounded_strlen(m->key.neo_version, K3W_CACHE_NEO_VER_MAX, &tmp_len) ||
        !k3w_bounded_strlen(m->key.build_flags, K3W_CACHE_BUILD_FLAGS_MAX, &tmp_len) ||
        !k3w_bounded_strlen(m->key.aot_target, K3W_CACHE_AOT_TARGET_MAX, &tmp_len)) {
        return K3W_ERR_INVALID_KEY;
    }

    k3w_zero_u8(buf, K3W_CACHE_MANIFEST_CANON_BYTES);

    k3w_put_le32(buf + pos, m->magic);                  pos += 4u;
    k3w_put_le32(buf + pos, m->schema_version);         pos += 4u;
    k3w_put_le32(buf + pos, m->key.schema_version);     pos += 4u;
    k3w_put_le32(buf + pos, m->key.device_vendor_id);   pos += 4u;
    k3w_put_le32(buf + pos, m->key.device_id);          pos += 4u;
    k3w_put_le32(buf + pos, m->key.device_stepping);    pos += 4u;
    k3w_append_canon_str(buf, &pos, m->key.driver_version, K3W_CACHE_DRIVER_VER_MAX);
    k3w_append_canon_str(buf, &pos, m->key.neo_version, K3W_CACHE_NEO_VER_MAX);
    k3w_put_le64(buf + pos, m->key.igc_build_hash);     pos += 8u;
    k3w_copy_u8(buf + pos, m->key.kernel_sha256, K3W_CACHE_SHA256_BYTES);
    pos += K3W_CACHE_SHA256_BYTES;
    k3w_append_canon_str(buf, &pos, m->key.build_flags, K3W_CACHE_BUILD_FLAGS_MAX);
    k3w_append_canon_str(buf, &pos, m->key.aot_target, K3W_CACHE_AOT_TARGET_MAX);
    k3w_put_le64(buf + pos, m->generation);             pos += 8u;
    k3w_put_le64(buf + pos, m->payload_bytes);          pos += 8u;
    k3w_put_le32(buf + pos, m->payload_crc32c);         pos += 4u;
    buf[pos] = m->fsync_verified ? 1u : 0u;             pos += 1u;

    if (pos != (size_t)K3W_CACHE_MANIFEST_CANON_BYTES) {
        return K3W_ERR_INVALID_STATE;
    }

    *out_crc = k3w_crc32c(buf, pos);
    return K3W_OK;
}

static k3w_status_t k3w_cache_quarantine(k3w_cache_sm_t *sm,
                                         k3w_status_t err,
                                         uint32_t mismatch_mask,
                                         bool count_rejected_load) {
    sm->state = K3W_CACHE_QUARANTINED;
    sm->tmp_file_quarantined = true;
    sm->expected_payload_bytes = 0ULL;
    sm->staged_bytes = 0ULL;
    sm->running_crc32c = K3W_CRC32C_INIT;
    sm->rename_committed = false;
    sm->last_mismatch_mask = mismatch_mask;
    sm->last_error = err;
    if (sm->quarantined_count < UINT64_MAX) {
        sm->quarantined_count++;
    }
    if (count_rejected_load && sm->rejected_loads < UINT64_MAX) {
        sm->rejected_loads++;
    }
    return err;
}

k3w_status_t k3w_cache_begin_staging(k3w_cache_sm_t *sm,
                                     const k3w_cache_key_t *key,
                                     uint64_t expected_payload_bytes,
                                     uint64_t generation) {
    k3w_status_t st;

    if (sm == NULL || key == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!sm->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (sm->state != K3W_CACHE_EMPTY &&
        sm->state != K3W_CACHE_READY &&
        sm->state != K3W_CACHE_QUARANTINED) {
        if (sm->invalid_transitions < UINT64_MAX) {
            sm->invalid_transitions++;
        }
        return K3W_ERR_INVALID_TRANSITION;
    }
    st = k3w_cache_validate_key(key);
    if (st != K3W_OK) {
        sm->last_error = st;
        return st;
    }
    if (expected_payload_bytes == 0ULL ||
        expected_payload_bytes > K3W_CACHE_MAX_NATIVE_BIN_BYTES) {
        sm->last_error = K3W_ERR_CACHE_SIZE_INVALID;
        return K3W_ERR_CACHE_SIZE_INVALID;
    }
    if (generation <= sm->last_generation) {
        sm->last_error = K3W_ERR_CACHE_GENERATION_STALE;
        return K3W_ERR_CACHE_GENERATION_STALE;
    }

    k3w_zero_manifest(&sm->staging_manifest);
    sm->staging_manifest.magic = K3W_CACHE_MAGIC;
    sm->staging_manifest.schema_version = K3W_CACHE_SCHEMA_VERSION;
    k3w_copy_key(&sm->staging_manifest.key, key);
    sm->staging_manifest.generation = generation;
    sm->staging_manifest.payload_bytes = expected_payload_bytes;
    sm->staging_manifest.fsync_verified = false;

    sm->expected_payload_bytes = expected_payload_bytes;
    sm->staged_bytes = 0ULL;
    sm->running_crc32c = K3W_CRC32C_INIT;
    sm->last_generation = generation;
    sm->tmp_file_present = true;
    sm->rename_committed = false;
    sm->last_mismatch_mask = K3W_KEY_DIFF_NONE;
    sm->last_error = K3W_OK;
    sm->state = K3W_CACHE_STAGING;
    return K3W_OK;
}

k3w_status_t k3w_cache_stage_chunk(k3w_cache_sm_t *sm,
                                   const void *data,
                                   size_t len) {
    uint64_t len_u64;

    if (sm == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!sm->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (sm->state != K3W_CACHE_STAGING) {
        if (sm->invalid_transitions < UINT64_MAX) {
            sm->invalid_transitions++;
        }
        return K3W_ERR_INVALID_TRANSITION;
    }
    if (len > 0u && data == NULL) {
        return k3w_cache_quarantine(sm, K3W_ERR_NULL_ARG, K3W_KEY_DIFF_NONE, false);
    }
    len_u64 = (uint64_t)len;
    if (len_u64 > UINT64_MAX - sm->staged_bytes) {
        return k3w_cache_quarantine(sm, K3W_ERR_OVERFLOW, K3W_KEY_DIFF_NONE, false);
    }
    if (sm->staged_bytes + len_u64 > sm->expected_payload_bytes) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_SIZE_INVALID, K3W_KEY_DIFF_NONE, false);
    }
    if (len > 0u) {
        sm->running_crc32c = k3w_crc32c_update(sm->running_crc32c, data, len);
        sm->staged_bytes += len_u64;
    }
    return K3W_OK;
}

k3w_status_t k3w_cache_verify_and_fsync(k3w_cache_sm_t *sm,
                                        bool fsync_ok,
                                        uint64_t readback_bytes,
                                        uint32_t readback_crc32c) {
    uint32_t staged_crc;
    uint32_t man_crc = 0u;
    k3w_status_t st;

    if (sm == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!sm->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (sm->state != K3W_CACHE_STAGING) {
        if (sm->invalid_transitions < UINT64_MAX) {
            sm->invalid_transitions++;
        }
        return K3W_ERR_INVALID_TRANSITION;
    }
    if (sm->staged_bytes != sm->expected_payload_bytes) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_PARTIAL_PAYLOAD, K3W_KEY_DIFF_NONE, false);
    }
    if (!fsync_ok) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_FSYNC_FAILED, K3W_KEY_DIFF_NONE, false);
    }
    if (readback_bytes != sm->expected_payload_bytes) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_PARTIAL_PAYLOAD, K3W_KEY_DIFF_NONE, false);
    }

    staged_crc = k3w_crc32c_finalize(sm->running_crc32c);
    if (readback_crc32c != staged_crc) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_CORRUPT_PAYLOAD, K3W_KEY_DIFF_NONE, false);
    }

    sm->staging_manifest.payload_crc32c = staged_crc;
    sm->staging_manifest.fsync_verified = true;
    st = k3w_cache_compute_manifest_crc32c(&sm->staging_manifest, &man_crc);
    if (st != K3W_OK) {
        return k3w_cache_quarantine(sm, st, K3W_KEY_DIFF_NONE, false);
    }
    sm->staging_manifest.manifest_crc32c = man_crc;
    sm->state = K3W_CACHE_VERIFIED_FSYNC;
    sm->last_error = K3W_OK;
    return K3W_OK;
}

k3w_status_t k3w_cache_atomic_rename(k3w_cache_sm_t *sm, bool rename_ok) {
    if (sm == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!sm->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (sm->state != K3W_CACHE_VERIFIED_FSYNC) {
        if (sm->invalid_transitions < UINT64_MAX) {
            sm->invalid_transitions++;
        }
        return K3W_ERR_INVALID_TRANSITION;
    }
    if (!rename_ok) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_RENAME_FAILED, K3W_KEY_DIFF_NONE, false);
    }
    sm->rename_committed = true;
    sm->tmp_file_present = false;
    sm->state = K3W_CACHE_ATOMIC_RENAME;
    sm->last_error = K3W_OK;
    return K3W_OK;
}

k3w_status_t k3w_cache_commit_ready(k3w_cache_sm_t *sm, bool dir_fsync_ok) {
    if (sm == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!sm->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (sm->state != K3W_CACHE_ATOMIC_RENAME) {
        if (sm->invalid_transitions < UINT64_MAX) {
            sm->invalid_transitions++;
        }
        return K3W_ERR_INVALID_TRANSITION;
    }
    if (!dir_fsync_ok) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_DIR_FSYNC_FAILED, K3W_KEY_DIFF_NONE, false);
    }
    k3w_copy_manifest(&sm->committed_manifest, &sm->staging_manifest);
    sm->has_committed_ready = true;
    sm->tmp_file_present = false;
    sm->rename_committed = true;
    sm->state = K3W_CACHE_READY;
    sm->last_error = K3W_OK;
    if (sm->ready_commits < UINT64_MAX) {
        sm->ready_commits++;
    }
    return K3W_OK;
}

k3w_status_t k3w_cache_abort_or_crash(k3w_cache_sm_t *sm) {
    if (sm == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!sm->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    if (sm->state == K3W_CACHE_EMPTY || sm->state == K3W_CACHE_READY) {
        return K3W_OK;
    }
    return k3w_cache_quarantine(sm, K3W_ERR_CACHE_PARTIAL_PAYLOAD, K3W_KEY_DIFF_NONE, false);
}

k3w_status_t k3w_cache_validate_loaded_manifest(k3w_cache_sm_t *sm,
                                                const k3w_cache_manifest_t *manifest,
                                                const k3w_cache_key_t *expected_key,
                                                const void *payload,
                                                size_t payload_len,
                                                uint32_t *out_mismatch_mask) {
    uint32_t calc_man_crc = 0u;
    uint32_t diff;
    k3w_status_t st;

    if (sm == NULL || manifest == NULL || expected_key == NULL || out_mismatch_mask == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (!sm->initialized) {
        return K3W_ERR_INVALID_STATE;
    }
    *out_mismatch_mask = K3W_KEY_DIFF_NONE;

    st = k3w_cache_validate_key(expected_key);
    if (st != K3W_OK) {
        sm->last_error = st;
        return st;
    }
    if (manifest->magic != K3W_CACHE_MAGIC) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_BAD_MAGIC, K3W_KEY_DIFF_NONE, true);
    }
    if (manifest->schema_version != K3W_CACHE_SCHEMA_VERSION) {
        *out_mismatch_mask = K3W_KEY_DIFF_SCHEMA;
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_SCHEMA_MISMATCH,
                                    K3W_KEY_DIFF_SCHEMA, true);
    }
    if (!manifest->fsync_verified) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_UNFSYNCED, K3W_KEY_DIFF_NONE, true);
    }
    st = k3w_cache_compute_manifest_crc32c(manifest, &calc_man_crc);
    if (st != K3W_OK || calc_man_crc != manifest->manifest_crc32c) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_CORRUPT_MANIFEST, K3W_KEY_DIFF_NONE, true);
    }
    if (k3w_cache_validate_key(&manifest->key) != K3W_OK) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_CORRUPT_MANIFEST, K3W_KEY_DIFF_NONE, true);
    }
    diff = k3w_cache_compare_keys(&manifest->key, expected_key);
    if (diff != K3W_KEY_DIFF_NONE) {
        *out_mismatch_mask = diff;
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_KEY_MISMATCH, diff, true);
    }
    if (manifest->payload_bytes == 0ULL ||
        manifest->payload_bytes > K3W_CACHE_MAX_NATIVE_BIN_BYTES) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_SIZE_INVALID, K3W_KEY_DIFF_NONE, true);
    }
    if ((uint64_t)payload_len != manifest->payload_bytes || payload == NULL) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_PARTIAL_PAYLOAD, K3W_KEY_DIFF_NONE, true);
    }
    if (k3w_crc32c(payload, payload_len) != manifest->payload_crc32c) {
        return k3w_cache_quarantine(sm, K3W_ERR_CACHE_CORRUPT_PAYLOAD, K3W_KEY_DIFF_NONE, true);
    }

    sm->last_mismatch_mask = K3W_KEY_DIFF_NONE;
    sm->last_error = K3W_OK;
    return K3W_OK;
}

/* -------------------------------------------------------------------------
 * Subsystem C: Calibrated Win11 commit-charge, HostPinBudget & hygiene guards
 * ------------------------------------------------------------------------- */
k3w_status_t k3w_predict_wddm_commit_mib(uint64_t vram_mib,
                                         uint64_t vmm_reserved_va_mib,
                                         uint64_t hpc_budget_mib,
                                         uint64_t intercept_mib,
                                         uint64_t *out_commit_mib) {
    uint64_t sum;
    uint64_t scaled = 0ULL;
    uint64_t total;
    k3w_status_t st;

    if (out_commit_mib == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (vmm_reserved_va_mib > UINT64_MAX - vram_mib) {
        return K3W_ERR_OVERFLOW;
    }
    sum = vram_mib + vmm_reserved_va_mib;

    st = k3w_mul_permille_ceil_u64(sum, K3W_WDDM_SCALE_PERMILLE, &scaled);
    if (st != K3W_OK) {
        return st;
    }
    if (hpc_budget_mib > UINT64_MAX - scaled) {
        return K3W_ERR_OVERFLOW;
    }
    total = scaled + hpc_budget_mib;

    if (intercept_mib > UINT64_MAX - total) {
        return K3W_ERR_OVERFLOW;
    }
    *out_commit_mib = total + intercept_mib;
    return K3W_OK;
}

k3w_status_t k3w_compute_host_pin_budget_mib(uint64_t ram_total_mib,
                                             uint64_t missing_expert_mib,
                                             uint64_t wddm_desktop_cap_mib,
                                             uint64_t *out_reserve_mib,
                                             uint64_t *out_raw_mib,
                                             uint64_t *out_max_budget_mib,
                                             uint64_t *out_clamped_mib,
                                             bool *out_capped_4g) {
    uint64_t pct_reserve = 0ULL;
    uint64_t reserve;
    uint64_t raw_budget = 0ULL;
    uint64_t max_budget;
    uint64_t clamped;
    bool capped_4g;
    k3w_status_t st;

    if (out_reserve_mib == NULL || out_raw_mib == NULL ||
        out_max_budget_mib == NULL || out_clamped_mib == NULL ||
        out_capped_4g == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (ram_total_mib == 0ULL) {
        return K3W_ERR_INVALID_CONFIG;
    }

    st = k3w_mul_permille_ceil_u64(ram_total_mib, K3W_HOST_PIN_RESERVE_PERMILLE, &pct_reserve);
    if (st != K3W_OK) {
        return st;
    }
    reserve = (pct_reserve > K3W_HOST_PIN_RESERVE_FLOOR_MIB)
        ? pct_reserve
        : K3W_HOST_PIN_RESERVE_FLOOR_MIB;

    if (ram_total_mib > reserve) {
        uint64_t avail = ram_total_mib - reserve;
        /* Match spec §5A.1: floor(ram_gb - HostPinReserve_GiB). */
        raw_budget = (avail / K3W_MIB_PER_GIB) * K3W_MIB_PER_GIB;
    }

    max_budget = raw_budget;
    if (ram_total_mib <= K3W_SMALL_RAM_CAP_MIB && max_budget > K3W_HOST_PIN_CAP_16G_MIB) {
        max_budget = K3W_HOST_PIN_CAP_16G_MIB;
    }
    if (wddm_desktop_cap_mib > 0ULL && max_budget > wddm_desktop_cap_mib) {
        max_budget = wddm_desktop_cap_mib;
    }

    capped_4g = (ram_total_mib <= K3W_SMALL_RAM_CAP_MIB &&
                 missing_expert_mib > K3W_HOST_PIN_CAP_16G_MIB);
    clamped = (missing_expert_mib < max_budget) ? missing_expert_mib : max_budget;

    *out_reserve_mib = reserve;
    *out_raw_mib = raw_budget;
    *out_max_budget_mib = max_budget;
    *out_clamped_mib = clamped;
    *out_capped_4g = capped_4g;
    return K3W_OK;
}

k3w_status_t k3w_check_host_pin_request_mib(uint64_t ram_total_mib,
                                            uint64_t wddm_desktop_cap_mib,
                                            uint64_t requested_pin_mib) {
    uint64_t reserve = 0ULL;
    uint64_t raw_b = 0ULL;
    uint64_t max_b = 0ULL;
    uint64_t clamped = 0ULL;
    bool capped = false;
    k3w_status_t st;

    st = k3w_compute_host_pin_budget_mib(ram_total_mib,
                                         requested_pin_mib,
                                         wddm_desktop_cap_mib,
                                         &reserve,
                                         &raw_b,
                                         &max_b,
                                         &clamped,
                                         &capped);
    if (st != K3W_OK) {
        return st;
    }
    if (requested_pin_mib > max_b) {
        return K3W_ERR_PIN_BUDGET_EXCEEDED;
    }
    return K3W_OK;
}

k3w_status_t k3w_compute_moe_bounce_ring(uint64_t max_active_experts_per_layer,
                                         uint64_t max_expert_bytes,
                                         uint64_t host_pin_budget_mib,
                                         k3w_moe_bounce_plan_t *out_plan) {
    uint64_t wave_bytes;
    uint64_t ring_bytes;
    uint64_t aligned;
    uint64_t ring_mib;

    if (out_plan == NULL) {
        return K3W_ERR_NULL_ARG;
    }
    if (max_active_experts_per_layer > 0ULL &&
        max_expert_bytes > UINT64_MAX / max_active_experts_per_layer) {
        return K3W_ERR_OVERFLOW;
    }
    wave_bytes = max_active_experts_per_layer * max_expert_bytes;

    if (wave_bytes > UINT64_MAX / 2ULL) {
        return K3W_ERR_OVERFLOW;
    }
    ring_bytes = wave_bytes * 2ULL;

    if (ring_bytes > UINT64_MAX - (K3W_PAGE_4K_BYTES - 1ULL)) {
        return K3W_ERR_OVERFLOW;
    }
    aligned = ((ring_bytes + (K3W_PAGE_4K_BYTES - 1ULL)) / K3W_PAGE_4K_BYTES) *
              K3W_PAGE_4K_BYTES;

    if (aligned > UINT64_MAX - (K3W_BYTES_PER_MIB - 1ULL)) {
        return K3W_ERR_OVERFLOW;
    }
    ring_mib = (aligned + (K3W_BYTES_PER_MIB - 1ULL)) / K3W_BYTES_PER_MIB;

    out_plan->wave_bytes = wave_bytes;
    out_plan->ring_bytes_raw = ring_bytes;
    out_plan->ring_bytes_aligned_4k = aligned;
    out_plan->ring_mib_ceil = ring_mib;
    out_plan->fits_pin_budget = (ring_mib <= host_pin_budget_mib);
    out_plan->exceeds_slab_cap_2g = (ring_mib > K3W_MAX_STAGING_SLAB_MIB);
    return K3W_OK;
}

k3w_status_t k3w_check_wddm_gpu_spin_cap_ns(bool is_windows, uint64_t spin_cap_ns) {
    if (!is_windows) {
        return K3W_OK;
    }
    /* Strict < 50 ms on Win11 WDDM (0 = infinite/unbounded => rejected). */
    if (spin_cap_ns == 0ULL || spin_cap_ns >= K3W_WDDM_GPU_SPIN_CAP_NS) {
        return K3W_ERR_WDDM_SPIN_CAP_EXCEEDED;
    }
    return K3W_OK;
}

k3w_status_t k3w_check_vmm_ipc_mix(bool is_vmm_expandable,
                                   bool used_for_ipc_allreduce) {
    if (is_vmm_expandable && used_for_ipc_allreduce) {
        return K3W_ERR_VMM_IPC_MIX_FORBIDDEN;
    }
    return K3W_OK;
}

k3w_status_t k3w_check_cache_env_policy(bool is_l0_v2_ur_or_readonly_fs,
                                        bool sycl_cache_persistent,
                                        bool neo_cache_persistent,
                                        bool has_neo_cache_dir) {
    if (is_l0_v2_ur_or_readonly_fs && sycl_cache_persistent) {
        return K3W_ERR_SYCL_CACHE_POLICY_UNSAFE;
    }
    if (neo_cache_persistent && !has_neo_cache_dir) {
        return K3W_ERR_INVALID_CONFIG;
    }
    return K3W_OK;
}

static bool k3w_ratio_ge_permille(uint64_t num, uint64_t den, uint32_t permille) {
    uint64_t threshold = 0ULL;
    if (den == 0ULL) {
        return false;
    }
    if (k3w_mul_permille_ceil_u64(den, permille, &threshold) != K3W_OK) {
        return false;
    }
    return num >= threshold;
}

k3w_status_t k3w_evaluate_wddm_guard(const k3w_wddm_guard_input_t *in,
                                     k3w_wddm_guard_report_t *out) {
    k3w_wddm_guard_report_t rep;
    uint64_t eff_intercept;
    uint32_t warnings = K3W_WARN_NONE;
    k3w_status_t st;

    if (in == NULL || out == NULL) {
        return K3W_ERR_NULL_ARG;
    }

    rep.predicted_commit_mib = 0ULL;
    rep.predicted_plus_pf_step_mib = 0ULL;
    rep.pf_step_overflow = false;
    rep.host_pin_reserve_mib = 0ULL;
    rep.host_pin_raw_mib = 0ULL;
    rep.host_pin_max_budget_mib = 0ULL;
    rep.host_pin_clamped_budget_mib = 0ULL;
    rep.host_pin_capped_4g = false;
    rep.bounce_ring.wave_bytes = 0ULL;
    rep.bounce_ring.ring_bytes_raw = 0ULL;
    rep.bounce_ring.ring_bytes_aligned_4k = 0ULL;
    rep.bounce_ring.ring_mib_ceil = 0ULL;
    rep.bounce_ring.fits_pin_budget = true;
    rep.bounce_ring.exceeds_slab_cap_2g = false;
    rep.warnings = K3W_WARN_NONE;

    eff_intercept = (in->intercept_mib == 0ULL)
        ? K3W_WDDM_DEFAULT_INTERCEPT_MIB
        : in->intercept_mib;
    if (eff_intercept < K3W_WDDM_DEFAULT_INTERCEPT_MIB) {
        warnings |= K3W_WARN_INTERCEPT_BELOW_CALIBRATED;
    }

    st = k3w_predict_wddm_commit_mib(in->vram_mib,
                                     in->vmm_reserved_va_mib,
                                     in->hpc_budget_mib,
                                     eff_intercept,
                                     &rep.predicted_commit_mib);
    if (st != K3W_OK) {
        return st;
    }

    if (rep.predicted_commit_mib <= UINT64_MAX - K3W_PF_DOUBLE_STEP_MIB) {
        rep.predicted_plus_pf_step_mib = rep.predicted_commit_mib + K3W_PF_DOUBLE_STEP_MIB;
        rep.pf_step_overflow = false;
    } else {
        rep.predicted_plus_pf_step_mib = UINT64_MAX;
        rep.pf_step_overflow = true;
        warnings |= K3W_WARN_PF_STEP_OVERFLOW | K3W_WARN_PAGEFILE_AUTOGROW;
    }

    if (in->vmm_reserved_va_mib >= K3W_WIN11_VMM_RESERVE_WARN_MIB) {
        warnings |= K3W_WARN_VMM_RESERVE_HIGH;
    }

    if (in->ram_total_mib > 0ULL) {
        st = k3w_compute_host_pin_budget_mib(in->ram_total_mib,
                                             in->missing_expert_mib,
                                             in->wddm_desktop_cap_mib,
                                             &rep.host_pin_reserve_mib,
                                             &rep.host_pin_raw_mib,
                                             &rep.host_pin_max_budget_mib,
                                             &rep.host_pin_clamped_budget_mib,
                                             &rep.host_pin_capped_4g);
        if (st != K3W_OK) {
            return st;
        }
        if (rep.host_pin_capped_4g) {
            warnings |= K3W_WARN_HOST_PIN_CAPPED_4G;
        }
        if (in->missing_expert_mib > rep.host_pin_max_budget_mib) {
            warnings |= K3W_WARN_HOST_PIN_CLAMPED;
        }
        if (in->requested_pin_mib > rep.host_pin_max_budget_mib) {
            warnings |= K3W_WARN_PIN_EXCEEDS_BUDGET;
        }
        if (in->is_windows) {
            if (rep.pf_step_overflow ||
                rep.predicted_plus_pf_step_mib > in->ram_total_mib ||
                k3w_ratio_ge_permille(rep.predicted_commit_mib,
                                      in->ram_total_mib,
                                      K3W_WIN11_RAM_WARN_PERMILLE) ||
                (in->ram_total_mib <= K3W_SMALL_RAM_CAP_MIB &&
                 in->vmm_reserved_va_mib >= K3W_WIN11_VMM_RESERVE_WARN_MIB)) {
                warnings |= K3W_WARN_PAGEFILE_AUTOGROW;
            }
        }
    }

    if (in->max_active_experts_per_layer > 0ULL && in->max_expert_bytes > 0ULL) {
        uint64_t pin_cap_for_ring = (in->ram_total_mib > 0ULL)
            ? rep.host_pin_max_budget_mib
            : UINT64_MAX;
        st = k3w_compute_moe_bounce_ring(in->max_active_experts_per_layer,
                                         in->max_expert_bytes,
                                         pin_cap_for_ring,
                                         &rep.bounce_ring);
        if (st != K3W_OK) {
            return st;
        }
        if (!rep.bounce_ring.fits_pin_budget) {
            warnings |= K3W_WARN_BOUNCE_RING_EXCEEDS_PIN;
        }
        if (rep.bounce_ring.exceeds_slab_cap_2g) {
            warnings |= K3W_WARN_STAGING_SLAB_TOO_LARGE;
        }
    }

    if (in->staging_slab_mib > K3W_MAX_STAGING_SLAB_MIB) {
        warnings |= K3W_WARN_STAGING_SLAB_TOO_LARGE;
    }

    if (k3w_check_wddm_gpu_spin_cap_ns(in->is_windows, in->gpu_spin_cap_ns) != K3W_OK) {
        warnings |= K3W_WARN_SPIN_CAP_EXCEEDED;
    }
    if (in->is_windows && in->batch_limit <= 1u) {
        warnings |= K3W_WARN_WIN11_UNBATCHED_0XD1;
    }
    if (k3w_check_vmm_ipc_mix(in->is_vmm_expandable, in->used_for_ipc_allreduce) != K3W_OK) {
        warnings |= K3W_WARN_VMM_IPC_MIX;
    }
    if (in->is_l0_v2_ur_or_readonly_fs && in->sycl_cache_persistent) {
        warnings |= K3W_WARN_SYCL_CACHE_PERSISTENT_RISK;
    }
    if (in->neo_cache_persistent && !in->has_neo_cache_dir) {
        warnings |= K3W_WARN_NEO_CACHE_DIR_MISSING;
    }
    if (in->is_windows && in->aspm_ac_0x2_detected) {
        warnings |= K3W_WARN_ASPM_AC_0X2_WHEA17;
    }

    if (in->dxgi_available && in->dxgi_budget_mib > 0ULL &&
        in->dxgi_usage_mib > in->dxgi_budget_mib) {
        warnings |= K3W_WARN_DXGI_BUDGET_EXCEEDED;
    }
    if (in->pdh_available && in->pdh_gpu_committed_mib > rep.predicted_commit_mib) {
        warnings |= K3W_WARN_PDH_COMMIT_EXCEEDS_PRED;
    }
    if (in->perfinfo_available && in->perfinfo_commit_limit_mib > 0ULL) {
        if (rep.pf_step_overflow || rep.predicted_plus_pf_step_mib > in->perfinfo_commit_limit_mib) {
            warnings |= K3W_WARN_COMMIT_LIMIT_WITH_STEP;
        }
        if (k3w_ratio_ge_permille(in->perfinfo_commit_total_mib,
                                  in->perfinfo_commit_limit_mib,
                                  K3W_WIN11_RAM_WARN_PERMILLE)) {
            warnings |= K3W_WARN_COMMIT_RATIO_HIGH;
        }
    }

    rep.warnings = warnings;
    *out = rep;
    return K3W_OK;
}

const char *k3w_status_str(k3w_status_t status) {
    switch (status) {
        case K3W_OK:                           return "K3W_OK";
        case K3W_ERR_NULL_ARG:                 return "K3W_ERR_NULL_ARG";
        case K3W_ERR_INVALID_CONFIG:           return "K3W_ERR_INVALID_CONFIG";
        case K3W_ERR_INVALID_STATE:            return "K3W_ERR_INVALID_STATE";
        case K3W_ERR_INVALID_TRANSITION:       return "K3W_ERR_INVALID_TRANSITION";
        case K3W_ERR_OVERFLOW:                 return "K3W_ERR_OVERFLOW";
        case K3W_ERR_RING_FULL:                return "K3W_ERR_RING_FULL";
        case K3W_ERR_DRAIN_REQUIRED:           return "K3W_ERR_DRAIN_REQUIRED";
        case K3W_ERR_FAULTED:                  return "K3W_ERR_FAULTED";
        case K3W_ERR_TIMEOUT:                  return "K3W_ERR_TIMEOUT";
        case K3W_ERR_DEVICE_LOST:              return "K3W_ERR_DEVICE_LOST";
        case K3W_ERR_INVALID_SLOT:             return "K3W_ERR_INVALID_SLOT";
        case K3W_ERR_HOST_EVENT_IN_DEV_POOL:   return "K3W_ERR_HOST_EVENT_IN_DEV_POOL";
        case K3W_ERR_HOT_HOST_RESET_FORBIDDEN: return "K3W_ERR_HOT_HOST_RESET_FORBIDDEN";
        case K3W_ERR_EVENT_BUSY:               return "K3W_ERR_EVENT_BUSY";
        case K3W_ERR_INVALID_KEY:              return "K3W_ERR_INVALID_KEY";
        case K3W_ERR_CACHE_BAD_MAGIC:          return "K3W_ERR_CACHE_BAD_MAGIC";
        case K3W_ERR_CACHE_SCHEMA_MISMATCH:    return "K3W_ERR_CACHE_SCHEMA_MISMATCH";
        case K3W_ERR_CACHE_KEY_MISMATCH:       return "K3W_ERR_CACHE_KEY_MISMATCH";
        case K3W_ERR_CACHE_UNFSYNCED:          return "K3W_ERR_CACHE_UNFSYNCED";
        case K3W_ERR_CACHE_CORRUPT_MANIFEST:   return "K3W_ERR_CACHE_CORRUPT_MANIFEST";
        case K3W_ERR_CACHE_CORRUPT_PAYLOAD:    return "K3W_ERR_CACHE_CORRUPT_PAYLOAD";
        case K3W_ERR_CACHE_PARTIAL_PAYLOAD:    return "K3W_ERR_CACHE_PARTIAL_PAYLOAD";
        case K3W_ERR_CACHE_FSYNC_FAILED:       return "K3W_ERR_CACHE_FSYNC_FAILED";
        case K3W_ERR_CACHE_RENAME_FAILED:      return "K3W_ERR_CACHE_RENAME_FAILED";
        case K3W_ERR_CACHE_DIR_FSYNC_FAILED:   return "K3W_ERR_CACHE_DIR_FSYNC_FAILED";
        case K3W_ERR_CACHE_SIZE_INVALID:       return "K3W_ERR_CACHE_SIZE_INVALID";
        case K3W_ERR_CACHE_GENERATION_STALE:   return "K3W_ERR_CACHE_GENERATION_STALE";
        case K3W_ERR_PIN_BUDGET_EXCEEDED:      return "K3W_ERR_PIN_BUDGET_EXCEEDED";
        case K3W_ERR_WDDM_SPIN_CAP_EXCEEDED:   return "K3W_ERR_WDDM_SPIN_CAP_EXCEEDED";
        case K3W_ERR_VMM_IPC_MIX_FORBIDDEN:    return "K3W_ERR_VMM_IPC_MIX_FORBIDDEN";
        case K3W_ERR_SYCL_CACHE_POLICY_UNSAFE: return "K3W_ERR_SYCL_CACHE_POLICY_UNSAFE";
    }
    return "K3W_UNKNOWN_STATUS";
}

const char *k3w_cache_state_str(k3w_cache_state_t state) {
    switch (state) {
        case K3W_CACHE_EMPTY:          return "EMPTY";
        case K3W_CACHE_STAGING:        return "STAGING";
        case K3W_CACHE_VERIFIED_FSYNC: return "VERIFIED_FSYNC";
        case K3W_CACHE_ATOMIC_RENAME:  return "ATOMIC_RENAME";
        case K3W_CACHE_READY:          return "READY";
        case K3W_CACHE_QUARANTINED:    return "QUARANTINED";
    }
    return "UNKNOWN";
}

const char *k3w_slot_state_str(k3w_slot_state_t state) {
    switch (state) {
        case K3W_SLOT_IDLE:      return "IDLE";
        case K3W_SLOT_RECORDING: return "RECORDING";
        case K3W_SLOT_SUBMITTED: return "SUBMITTED";
    }
    return "UNKNOWN";
}
