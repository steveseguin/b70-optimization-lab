/*
 * SPDX-License-Identifier: MIT-0
 *
 * k9_prewarm_lru.c — Pure freestanding ISO C99 implementation for BACKLOG K9:
 *   1. Standby PLE / Engram background pre-warm admission & chunk planner
 *   2. Non-polluting dual-position O(1) LRU expert cache (caller-supplied pools)
 *   3. Deterministic trace-replay stats collector & comparator
 *
 * Freestanding contract: <limits.h>, <stddef.h>, <stdint.h> only.
 * Zero heap, zero libm, zero undefined libc symbols under
 * -ffreestanding -fno-stack-protector -O2/-O3.
 */

#include "k9_prewarm_lru.h"

/* =========================================================================
 * Internal Constants & Pure-Integer Helpers
 * ========================================================================= */

#define K9PL_ALL_PREWARM_FLAGS \
    (K9PL_PREWARM_FLAG_ALLOW_ZERO_HEADROOM | K9PL_PREWARM_FLAG_RESET_ON_RAM_CANCEL)

#define K9PL_ALL_LRU_FLAGS \
    (K9PL_LRU_FLAG_NEVER_EVICT_HOT_ON_PROMPT | \
     K9PL_LRU_FLAG_PROMPT_INSERT_TAIL | \
     K9PL_LRU_FLAG_PROTECT_HOT_FROM_PROMOTE | \
     K9PL_LRU_FLAG_NO_HOT_REFRESH_ON_PROMPT)

#define K9PL_INIT_MAGIC 0x4B39504Cu /* "K9PL" */

static int k9pl_is_pow2_u64(uint64_t v) {
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static int k9pl_is_pow2_u32(uint32_t v) {
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static uint64_t k9pl_sat_add_u64(uint64_t a, uint64_t b) {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
}

static uint32_t k9pl_sat_inc_u32(uint32_t a) {
    return (a == UINT32_MAX) ? UINT32_MAX : (a + 1u);
}

/* SplitMix64 finalizer (pure unsigned arithmetic, zero UB) */
static uint64_t k9pl_hash_u64(uint64_t x) {
    x += UINT64_C(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94D049BB133111EB);
    x = x ^ (x >> 31);
    return x;
}

/* Portable 64x64->128 multiply without __int128 (strict ISO C99 -Wpedantic) */
static void k9pl_mul_u64_to_u128(uint64_t a, uint64_t b,
                                 uint64_t *out_hi, uint64_t *out_lo) {
    uint64_t a_lo = a & UINT64_C(0xFFFFFFFF);
    uint64_t a_hi = a >> 32;
    uint64_t b_lo = b & UINT64_C(0xFFFFFFFF);
    uint64_t b_hi = b >> 32;

    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;

    uint64_t mid = (p0 >> 32) + (p1 & UINT64_C(0xFFFFFFFF)) +
                   (p2 & UINT64_C(0xFFFFFFFF));

    *out_lo = (p0 & UINT64_C(0xFFFFFFFF)) | (mid << 32);
    *out_hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

/* Exact floor((num * 1000) / den) for 0 <= num <= den, den > 0, overflow-free */
static k9pl_status_t k9pl_ratio_permille(uint64_t num, uint64_t den,
                                         uint32_t *out_permille) {
    uint64_t hi = 0u;
    uint64_t lo = 0u;
    uint64_t q = 0u;
    uint64_t r = 0u;
    unsigned i;

    if (out_permille == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (den == 0u) {
        return K9PL_ERR_DIV_ZERO;
    }
    if (num >= den) {
        *out_permille = K9PL_PERMILLE_MAX;
        return K9PL_OK;
    }

    k9pl_mul_u64_to_u128(num, (uint64_t)K9PL_PERMILLE_MAX, &hi, &lo);

    /* Since num < den, true quotient is strictly in [0, 999].
     * Long binary division of 128-bit (hi:lo) by 64-bit den:
     * maintain (r_hi, r_lo) < 2*den via careful shift-subtract. */
    {
        uint64_t r_hi = 0u;
        uint64_t r_lo = 0u;
        for (i = 0u; i < 128u; ++i) {
            uint64_t bit = (i < 64u)
                               ? ((hi >> (63u - i)) & UINT64_C(1))
                               : ((lo >> (127u - i)) & UINT64_C(1));
            r_hi = (r_hi << 1) | (r_lo >> 63);
            r_lo = (r_lo << 1) | bit;
            if (r_hi > 0u || r_lo >= den) {
                uint64_t borrow = (r_lo < den) ? 1u : 0u;
                r_lo -= den;
                r_hi -= borrow;
                q = (q << 1) | UINT64_C(1);
            } else {
                q <<= 1;
            }
        }
        r = r_lo;
        (void)r;
    }

    *out_permille = (uint32_t)q;
    return K9PL_OK;
}

static uint64_t k9pl_effective_chunk_size(const k9pl_prewarm_config_t *cfg) {
    if (cfg->table_bytes <= cfg->max_chunk_bytes) {
        return cfg->table_bytes;
    }
    if (cfg->chunk_align_bytes <= 1u) {
        return cfg->max_chunk_bytes;
    }
    return cfg->max_chunk_bytes & ~(cfg->chunk_align_bytes - 1u);
}

static k9pl_status_t k9pl_prewarm_validate_config(const k9pl_prewarm_config_t *cfg) {
    if (cfg == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if ((cfg->flags & ~K9PL_ALL_PREWARM_FLAGS) != 0u) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->table_bytes == 0u || cfg->max_chunk_bytes == 0u) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (!k9pl_is_pow2_u64(cfg->chunk_align_bytes)) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->table_bytes > cfg->max_chunk_bytes &&
        cfg->chunk_align_bytes > 1u &&
        cfg->max_chunk_bytes < cfg->chunk_align_bytes) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->headroom_bytes == 0u &&
        (cfg->flags & K9PL_PREWARM_FLAG_ALLOW_ZERO_HEADROOM) == 0u) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->hysteresis_bytes > cfg->headroom_bytes) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->table_bytes > UINT64_MAX - cfg->headroom_bytes) {
        return K9PL_ERR_OVERFLOW;
    }
    if (cfg->max_decode_pressure_permille > K9PL_PERMILLE_MAX) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->resume_clean_polls == 0u) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->cancel_pressure_level < (uint8_t)K9PL_PRESSURE_YELLOW ||
        cfg->cancel_pressure_level > (uint8_t)K9PL_PRESSURE_RED) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->table_kind > (uint8_t)K9PL_TABLE_OTHER) {
        return K9PL_ERR_BAD_CONFIG;
    }
    if (cfg->enabled > 1u) {
        return K9PL_ERR_BAD_CONFIG;
    }
    return K9PL_OK;
}

static int k9pl_prewarm_is_cancelled(uint8_t state) {
    return (state == (uint8_t)K9PL_PREWARM_CANCELLED_LOW_RAM) ||
           (state == (uint8_t)K9PL_PREWARM_CANCELLED_DECODE_PRESSURE) ||
           (state == (uint8_t)K9PL_PREWARM_CANCELLED_DISABLED);
}

static void k9pl_zero_stats(k9pl_replay_stats_t *s) {
    unsigned i;
    s->total_events = 0u;
    s->decode_events = 0u;
    s->prompt_events = 0u;
    s->decode_hits = 0u;
    s->decode_misses = 0u;
    s->prompt_hits = 0u;
    s->prompt_misses = 0u;
    s->prompt_ssd_reads = 0u;
    s->prompt_ssd_read_bytes = 0u;
    s->decode_ssd_reads = 0u;
    s->decode_ssd_read_bytes = 0u;
    s->prompt_bypasses = 0u;
    s->hot_evictions = 0u;
    s->prob_evictions = 0u;
    s->promotions_to_hot = 0u;
    s->bytes_avoided = 0u;
    s->decode_bytes_avoided = 0u;
    s->prompt_bytes_avoided = 0u;
    s->hot_resident_end = 0u;
    s->prob_resident_end = 0u;
    s->all_pinned_rejects = 0u;
    s->is_simulated_model_assumption = 1u;
    for (i = 0u; i < 7u; ++i) {
        s->reserved[i] = 0u;
    }
}

/* =========================================================================
 * 1. Standby PLE / Engram Pre-Warm Planner Implementation
 * ========================================================================= */

k9pl_prewarm_config_t k9pl_prewarm_default_config(uint64_t table_bytes,
                                                  uint64_t max_chunk_bytes) {
    k9pl_prewarm_config_t cfg;
    cfg.table_bytes = table_bytes;
    cfg.headroom_bytes = K9PL_DEFAULT_RAM_HEADROOM_BYTES;
    cfg.hysteresis_bytes = K9PL_DEFAULT_HYSTERESIS_BYTES;
    cfg.max_chunk_bytes = (max_chunk_bytes != 0u) ? max_chunk_bytes
                                                  : K9PL_DEFAULT_CHUNK_BYTES;
    cfg.chunk_align_bytes = K9PL_DEFAULT_ALIGN_BYTES;
    cfg.max_active_decode_requests = 0u;
    cfg.max_decode_pressure_permille = 0u;
    cfg.resume_clean_polls = K9PL_DEFAULT_RESUME_CLEAN_POLLS;
    cfg.cancel_pressure_level = (uint8_t)K9PL_PRESSURE_YELLOW;
    cfg.table_kind = (uint8_t)K9PL_TABLE_PLE_INT8;
    cfg.enabled = 1u;
    cfg.flags = (uint8_t)K9PL_PREWARM_FLAG_NONE;
    return cfg;
}

k9pl_status_t k9pl_prewarm_compute_floors(const k9pl_prewarm_config_t *cfg,
                                          uint64_t *out_admit_floor_bytes,
                                          uint64_t *out_cancel_floor_bytes) {
    k9pl_status_t st;
    uint64_t eff_cancel_headroom;

    if (cfg == NULL || out_admit_floor_bytes == NULL ||
        out_cancel_floor_bytes == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    st = k9pl_prewarm_validate_config(cfg);
    if (st != K9PL_OK) {
        return st;
    }

    eff_cancel_headroom = cfg->headroom_bytes - cfg->hysteresis_bytes;
    *out_admit_floor_bytes = cfg->table_bytes + cfg->headroom_bytes;
    *out_cancel_floor_bytes = cfg->table_bytes + eff_cancel_headroom;
    return K9PL_OK;
}

k9pl_status_t k9pl_prewarm_plan_chunk_count(uint64_t table_bytes,
                                            uint64_t max_chunk_bytes,
                                            uint64_t chunk_align_bytes,
                                            uint64_t *out_chunk_count) {
    uint64_t eff_chunk;

    if (out_chunk_count == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (table_bytes == 0u || max_chunk_bytes == 0u ||
        !k9pl_is_pow2_u64(chunk_align_bytes)) {
        return K9PL_ERR_BAD_ARG;
    }
    if (table_bytes <= max_chunk_bytes) {
        *out_chunk_count = 1u;
        return K9PL_OK;
    }
    if (chunk_align_bytes > 1u && max_chunk_bytes < chunk_align_bytes) {
        return K9PL_ERR_BAD_CONFIG;
    }
    eff_chunk = (chunk_align_bytes <= 1u)
                    ? max_chunk_bytes
                    : (max_chunk_bytes & ~(chunk_align_bytes - 1u));
    /* Overflow-safe ceil(table_bytes / eff_chunk) */
    *out_chunk_count = ((table_bytes - 1u) / eff_chunk) + 1u;
    return K9PL_OK;
}

k9pl_status_t k9pl_prewarm_init(k9pl_prewarm_planner_t *planner,
                                const k9pl_prewarm_config_t *cfg) {
    k9pl_status_t st;
    uint64_t admit_floor = 0u;
    uint64_t cancel_floor = 0u;
    unsigned i;

    if (planner == NULL || cfg == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    st = k9pl_prewarm_compute_floors(cfg, &admit_floor, &cancel_floor);
    if (st != K9PL_OK) {
        return st;
    }

    planner->cfg = *cfg;
    planner->admit_floor_bytes = admit_floor;
    planner->cancel_floor_bytes = cancel_floor;
    planner->cursor_bytes = 0u;
    planner->inflight_offset_bytes = 0u;
    planner->inflight_length_bytes = 0u;
    planner->inflight_seq_index = 0u;
    planner->next_seq_index = 0u;
    planner->chunks_emitted = 0u;
    planner->chunks_completed = 0u;
    planner->bytes_read_completed = 0u;
    planner->skip_low_ram_count = 0u;
    planner->cancel_low_ram_count = 0u;
    planner->cancel_decode_pressure_count = 0u;
    planner->clean_resume_streak = 0u;
    planner->last_reason_flags =
        (cfg->table_kind == (uint8_t)K9PL_TABLE_PLE_LM4)
            ? K9PL_REASON_LM4_DFLASH_WARN
            : K9PL_REASON_NONE;
    planner->state = (uint8_t)K9PL_PREWARM_IDLE;
    planner->chunk_inflight = 0u;
    planner->cancel_pending = 0u;
    planner->initialized = 1u;
    for (i = 0u; i < 4u; ++i) {
        planner->reserved[i] = 0u;
    }
    return K9PL_OK;
}

k9pl_status_t k9pl_prewarm_reset(k9pl_prewarm_planner_t *planner) {
    if (planner == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (planner->initialized == 0u) {
        return K9PL_ERR_STATE;
    }
    planner->cursor_bytes = 0u;
    planner->inflight_offset_bytes = 0u;
    planner->inflight_length_bytes = 0u;
    planner->inflight_seq_index = 0u;
    planner->next_seq_index = 0u;
    planner->chunks_emitted = 0u;
    planner->chunks_completed = 0u;
    planner->bytes_read_completed = 0u;
    planner->skip_low_ram_count = 0u;
    planner->cancel_low_ram_count = 0u;
    planner->cancel_decode_pressure_count = 0u;
    planner->clean_resume_streak = 0u;
    planner->last_reason_flags =
        (planner->cfg.table_kind == (uint8_t)K9PL_TABLE_PLE_LM4)
            ? K9PL_REASON_LM4_DFLASH_WARN
            : K9PL_REASON_NONE;
    planner->state = (uint8_t)K9PL_PREWARM_IDLE;
    planner->chunk_inflight = 0u;
    planner->cancel_pending = 0u;
    return K9PL_OK;
}

k9pl_status_t k9pl_prewarm_evaluate(k9pl_prewarm_planner_t *planner,
                                    const k9pl_prewarm_sample_t *sample,
                                    uint8_t *out_can_issue_io) {
    uint32_t reasons = K9PL_REASON_NONE;
    int decode_busy;
    int ram_below_admit;
    int ram_below_cancel;

    if (planner == NULL || sample == NULL || out_can_issue_io == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (planner->initialized == 0u) {
        return K9PL_ERR_STATE;
    }
    if (sample->decode_pressure_permille > K9PL_PERMILLE_MAX ||
        sample->pressure_level > (uint8_t)K9PL_PRESSURE_RED ||
        sample->telemetry_valid > 1u) {
        return K9PL_ERR_BAD_ARG;
    }

    if (planner->cfg.table_kind == (uint8_t)K9PL_TABLE_PLE_LM4) {
        reasons |= K9PL_REASON_LM4_DFLASH_WARN;
    }

    if (planner->state == (uint8_t)K9PL_PREWARM_DONE ||
        planner->cursor_bytes >= planner->cfg.table_bytes) {
        planner->state = (uint8_t)K9PL_PREWARM_DONE;
        planner->last_reason_flags = reasons | K9PL_REASON_DONE;
        *out_can_issue_io = 0u;
        return K9PL_OK;
    }

    if (planner->cfg.enabled == 0u) {
        planner->clean_resume_streak = 0u;
        reasons |= K9PL_REASON_DISABLED;
        if (planner->state == (uint8_t)K9PL_PREWARM_ACTIVE) {
            planner->state = (uint8_t)K9PL_PREWARM_CANCELLED_DISABLED;
            if (planner->chunk_inflight != 0u) {
                planner->cancel_pending = 1u;
            }
        } else if (!k9pl_prewarm_is_cancelled(planner->state)) {
            planner->state = (uint8_t)K9PL_PREWARM_SKIPPED_DISABLED;
        }
        planner->last_reason_flags = reasons;
        *out_can_issue_io = 0u;
        return K9PL_OK;
    }

    if (sample->telemetry_valid == 0u) {
        planner->clean_resume_streak = 0u;
        reasons |= K9PL_REASON_NO_TELEMETRY;
        if (planner->state == (uint8_t)K9PL_PREWARM_ACTIVE) {
            planner->state = (uint8_t)K9PL_PREWARM_CANCELLED_LOW_RAM;
            planner->cancel_low_ram_count =
                k9pl_sat_add_u64(planner->cancel_low_ram_count, 1u);
            if (planner->chunk_inflight != 0u) {
                planner->cancel_pending = 1u;
            }
        } else if (!k9pl_prewarm_is_cancelled(planner->state)) {
            planner->state = (uint8_t)K9PL_PREWARM_SKIPPED_NO_TELEMETRY;
        }
        planner->last_reason_flags = reasons;
        *out_can_issue_io = 0u;
        return K9PL_OK;
    }

    decode_busy =
        (sample->active_decode_requests > planner->cfg.max_active_decode_requests) ||
        (sample->decode_pressure_permille > planner->cfg.max_decode_pressure_permille) ||
        (sample->pressure_level >= planner->cfg.cancel_pressure_level);

    ram_below_admit = (sample->free_ram_bytes < planner->admit_floor_bytes);
    ram_below_cancel = (sample->free_ram_bytes < planner->cancel_floor_bytes);

    if (planner->state == (uint8_t)K9PL_PREWARM_ACTIVE) {
        /* Immediate cancel on active decode spike (zero dwell) */
        if (decode_busy) {
            planner->state = (uint8_t)K9PL_PREWARM_CANCELLED_DECODE_PRESSURE;
            planner->cancel_decode_pressure_count =
                k9pl_sat_add_u64(planner->cancel_decode_pressure_count, 1u);
            planner->clean_resume_streak = 0u;
            if (planner->chunk_inflight != 0u) {
                planner->cancel_pending = 1u;
            }
            planner->last_reason_flags = reasons | K9PL_REASON_DECODE_PRESSURE;
            *out_can_issue_io = 0u;
            return K9PL_OK;
        }
        /* Immediate cancel if free RAM dips below hysteresis cancel floor */
        if (ram_below_cancel) {
            planner->state = (uint8_t)K9PL_PREWARM_CANCELLED_LOW_RAM;
            planner->cancel_low_ram_count =
                k9pl_sat_add_u64(planner->cancel_low_ram_count, 1u);
            planner->clean_resume_streak = 0u;
            if (planner->chunk_inflight != 0u) {
                planner->cancel_pending = 1u;
            } else if ((planner->cfg.flags & K9PL_PREWARM_FLAG_RESET_ON_RAM_CANCEL) != 0u) {
                planner->cursor_bytes = 0u;
            }
            planner->last_reason_flags = reasons | K9PL_REASON_LOW_RAM;
            *out_can_issue_io = 0u;
            return K9PL_OK;
        }
        /* Stay active inside hysteresis band [cancel_floor, admit_floor) */
        if (ram_below_admit) {
            reasons |= K9PL_REASON_HYSTERESIS_WAIT;
        }
        if (planner->chunk_inflight != 0u) {
            reasons |= K9PL_REASON_INFLIGHT_CHUNK;
            *out_can_issue_io = 0u;
        } else {
            *out_can_issue_io = 1u;
        }
        planner->last_reason_flags = reasons;
        return K9PL_OK;
    }

    /* Non-active states: IDLE, SKIPPED_*, or CANCELLED_* */
    if (ram_below_admit) {
        planner->clean_resume_streak = 0u;
        reasons |= K9PL_REASON_LOW_RAM;
        if (!k9pl_prewarm_is_cancelled(planner->state)) {
            planner->state = (uint8_t)K9PL_PREWARM_SKIPPED_LOW_RAM;
            planner->skip_low_ram_count =
                k9pl_sat_add_u64(planner->skip_low_ram_count, 1u);
        }
        planner->last_reason_flags = reasons;
        *out_can_issue_io = 0u;
        return K9PL_OK;
    }

    if (decode_busy) {
        planner->clean_resume_streak = 0u;
        reasons |= K9PL_REASON_DECODE_PRESSURE;
        if (!k9pl_prewarm_is_cancelled(planner->state)) {
            planner->state = (uint8_t)K9PL_PREWARM_SKIPPED_DECODE_BUSY;
        }
        planner->last_reason_flags = reasons;
        *out_can_issue_io = 0u;
        return K9PL_OK;
    }

    /* Wait for inflight cancelled chunk to be aborted/completed before resume */
    if (planner->chunk_inflight != 0u) {
        planner->last_reason_flags = reasons | K9PL_REASON_INFLIGHT_CHUNK;
        *out_can_issue_io = 0u;
        return K9PL_OK;
    }

    /* Re-admission from CANCELLED_* requires resume_clean_polls clean ticks */
    if (k9pl_prewarm_is_cancelled(planner->state)) {
        planner->clean_resume_streak = k9pl_sat_inc_u32(planner->clean_resume_streak);
        if (planner->clean_resume_streak < planner->cfg.resume_clean_polls) {
            planner->last_reason_flags = reasons | K9PL_REASON_HYSTERESIS_WAIT;
            *out_can_issue_io = 0u;
            return K9PL_OK;
        }
    }

    /* Admit pre-warm */
    planner->state = (uint8_t)K9PL_PREWARM_ACTIVE;
    planner->clean_resume_streak = 0u;
    planner->cancel_pending = 0u;
    planner->last_reason_flags = reasons;
    *out_can_issue_io = 1u;
    return K9PL_OK;
}

k9pl_status_t k9pl_prewarm_next_chunk(k9pl_prewarm_planner_t *planner,
                                      k9pl_prewarm_chunk_t *out_chunk) {
    uint64_t remaining;
    uint64_t eff_chunk;
    uint64_t len;
    uint64_t offset;
    uint64_t align;
    unsigned i;

    if (planner == NULL || out_chunk == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (planner->initialized == 0u) {
        return K9PL_ERR_STATE;
    }
    if (planner->state != (uint8_t)K9PL_PREWARM_ACTIVE ||
        planner->chunk_inflight != 0u ||
        planner->cursor_bytes >= planner->cfg.table_bytes) {
        return K9PL_ERR_NO_CHUNK;
    }

    offset = planner->cursor_bytes;
    remaining = planner->cfg.table_bytes - offset;
    eff_chunk = k9pl_effective_chunk_size(&planner->cfg);
    align = planner->cfg.chunk_align_bytes;

    if (remaining <= eff_chunk) {
        len = remaining;
    } else if (align > 1u && (offset & (align - 1u)) != 0u) {
        /* Re-align after an unaligned short read */
        uint64_t to_next_align = align - (offset & (align - 1u));
        len = (to_next_align <= eff_chunk && to_next_align <= remaining)
                  ? to_next_align
                  : eff_chunk;
    } else {
        len = eff_chunk;
    }

    if (len == 0u || len > planner->cfg.max_chunk_bytes ||
        offset > UINT64_MAX - len ||
        offset + len > planner->cfg.table_bytes) {
        return K9PL_ERR_OVERFLOW;
    }

    out_chunk->offset_bytes = offset;
    out_chunk->length_bytes = len;
    out_chunk->seq_index = planner->next_seq_index;
    out_chunk->is_final = ((offset + len) == planner->cfg.table_bytes) ? 1u : 0u;
    out_chunk->priority_hint = (uint8_t)K9PL_IO_PRIO_IDLE;
    out_chunk->direct_io_aligned =
        (((offset & (K9PL_DEFAULT_ALIGN_BYTES - 1u)) == 0u) &&
         ((len & (K9PL_DEFAULT_ALIGN_BYTES - 1u)) == 0u))
            ? 1u
            : 0u;
    for (i = 0u; i < 5u; ++i) {
        out_chunk->reserved[i] = 0u;
    }

    planner->inflight_offset_bytes = offset;
    planner->inflight_length_bytes = len;
    planner->inflight_seq_index = planner->next_seq_index;
    planner->next_seq_index = k9pl_sat_add_u64(planner->next_seq_index, 1u);
    planner->chunks_emitted = k9pl_sat_add_u64(planner->chunks_emitted, 1u);
    planner->chunk_inflight = 1u;
    return K9PL_OK;
}

k9pl_status_t k9pl_prewarm_complete_chunk(k9pl_prewarm_planner_t *planner,
                                          uint64_t seq_index,
                                          uint64_t bytes_read) {
    if (planner == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (planner->initialized == 0u) {
        return K9PL_ERR_STATE;
    }
    if (planner->chunk_inflight == 0u) {
        return K9PL_ERR_STATE;
    }
    if (seq_index != planner->inflight_seq_index) {
        return K9PL_ERR_BAD_ARG;
    }
    if (bytes_read > planner->inflight_length_bytes) {
        return K9PL_ERR_BAD_ARG;
    }
    if (planner->cursor_bytes > UINT64_MAX - bytes_read ||
        planner->cursor_bytes + bytes_read > planner->cfg.table_bytes) {
        return K9PL_ERR_OVERFLOW;
    }

    planner->cursor_bytes += bytes_read;
    planner->bytes_read_completed =
        k9pl_sat_add_u64(planner->bytes_read_completed, bytes_read);
    planner->chunks_completed =
        k9pl_sat_add_u64(planner->chunks_completed, 1u);
    planner->chunk_inflight = 0u;
    planner->inflight_offset_bytes = 0u;
    planner->inflight_length_bytes = 0u;

    if (planner->cursor_bytes == planner->cfg.table_bytes) {
        planner->state = (uint8_t)K9PL_PREWARM_DONE;
        planner->cancel_pending = 0u;
        planner->last_reason_flags |= K9PL_REASON_DONE;
    } else if (planner->cancel_pending != 0u) {
        if (planner->state == (uint8_t)K9PL_PREWARM_CANCELLED_LOW_RAM &&
            (planner->cfg.flags & K9PL_PREWARM_FLAG_RESET_ON_RAM_CANCEL) != 0u) {
            planner->cursor_bytes = 0u;
        }
        planner->cancel_pending = 0u;
    }
    return K9PL_OK;
}

k9pl_status_t k9pl_prewarm_abort_inflight(k9pl_prewarm_planner_t *planner) {
    if (planner == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (planner->initialized == 0u) {
        return K9PL_ERR_STATE;
    }
    if (planner->chunk_inflight == 0u) {
        return K9PL_ERR_STATE;
    }
    planner->chunk_inflight = 0u;
    planner->inflight_offset_bytes = 0u;
    planner->inflight_length_bytes = 0u;
    if (planner->cancel_pending != 0u) {
        if (planner->state == (uint8_t)K9PL_PREWARM_CANCELLED_LOW_RAM &&
            (planner->cfg.flags & K9PL_PREWARM_FLAG_RESET_ON_RAM_CANCEL) != 0u) {
            planner->cursor_bytes = 0u;
        }
        planner->cancel_pending = 0u;
    }
    return K9PL_OK;
}

/* =========================================================================
 * 2. Non-Polluting Dual-Position O(1) LRU Expert Cache Implementation
 * ========================================================================= */

uint64_t k9pl_expert_key(uint32_t layer_id, uint32_t expert_id) {
    return (((uint64_t)layer_id) << 32) | (uint64_t)expert_id;
}

k9pl_status_t k9pl_lru_recommended_buckets(uint32_t capacity,
                                           uint32_t *out_bucket_count) {
    uint64_t target;
    uint64_t p = 1u;

    if (out_bucket_count == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (capacity == 0u) {
        return K9PL_ERR_BAD_ARG;
    }
    target = (uint64_t)capacity * 2u;
    if (target > (uint64_t)UINT32_MAX) {
        /* Fall back to largest power of two fitting in uint32_t if >= capacity */
        uint64_t max_p2 = UINT64_C(0x80000000);
        if (capacity > (uint32_t)max_p2) {
            return K9PL_ERR_OVERFLOW;
        }
        *out_bucket_count = (uint32_t)max_p2;
        return K9PL_OK;
    }
    while (p < target) {
        if (p > (UINT64_C(0x80000000) >> 1)) {
            p = UINT64_C(0x80000000);
            break;
        }
        p <<= 1;
    }
    *out_bucket_count = (uint32_t)p;
    return K9PL_OK;
}

/* --- Doubly-linked list helpers (all strict O(1)) --- */

static void k9pl_list_push_head(k9pl_lru_node_t *nodes,
                                uint32_t *head, uint32_t *tail, uint32_t *count,
                                uint32_t idx) {
    nodes[idx].prev = K9PL_IDX_NONE;
    nodes[idx].next = *head;
    if (*head != K9PL_IDX_NONE) {
        nodes[*head].prev = idx;
    } else {
        *tail = idx;
    }
    *head = idx;
    (*count)++;
}

static void k9pl_list_push_tail(k9pl_lru_node_t *nodes,
                                uint32_t *head, uint32_t *tail, uint32_t *count,
                                uint32_t idx) {
    nodes[idx].prev = *tail;
    nodes[idx].next = K9PL_IDX_NONE;
    if (*tail != K9PL_IDX_NONE) {
        nodes[*tail].next = idx;
    } else {
        *head = idx;
    }
    *tail = idx;
    (*count)++;
}

static void k9pl_list_remove(k9pl_lru_node_t *nodes,
                             uint32_t *head, uint32_t *tail, uint32_t *count,
                             uint32_t idx) {
    uint32_t p = nodes[idx].prev;
    uint32_t n = nodes[idx].next;
    if (p != K9PL_IDX_NONE) {
        nodes[p].next = n;
    } else {
        *head = n;
    }
    if (n != K9PL_IDX_NONE) {
        nodes[n].prev = p;
    } else {
        *tail = p;
    }
    nodes[idx].prev = K9PL_IDX_NONE;
    nodes[idx].next = K9PL_IDX_NONE;
    (*count)--;
}

static void k9pl_hash_insert(k9pl_lru_cache_t *cache, uint32_t idx) {
    uint32_t b = (uint32_t)(k9pl_hash_u64(cache->nodes[idx].key) &
                            (uint64_t)cache->hash_mask);
    uint32_t old_head = cache->hash_buckets[b];
    cache->nodes[idx].hash_prev = K9PL_IDX_NONE;
    cache->nodes[idx].hash_next = old_head;
    if (old_head != K9PL_IDX_NONE) {
        cache->nodes[old_head].hash_prev = idx;
    }
    cache->hash_buckets[b] = idx;
}

static void k9pl_hash_remove(k9pl_lru_cache_t *cache, uint32_t idx) {
    uint32_t b = (uint32_t)(k9pl_hash_u64(cache->nodes[idx].key) &
                            (uint64_t)cache->hash_mask);
    uint32_t hp = cache->nodes[idx].hash_prev;
    uint32_t hn = cache->nodes[idx].hash_next;
    if (hp != K9PL_IDX_NONE) {
        cache->nodes[hp].hash_next = hn;
    } else {
        cache->hash_buckets[b] = hn;
    }
    if (hn != K9PL_IDX_NONE) {
        cache->nodes[hn].hash_prev = hp;
    }
    cache->nodes[idx].hash_prev = K9PL_IDX_NONE;
    cache->nodes[idx].hash_next = K9PL_IDX_NONE;
}

static uint32_t k9pl_hash_find(const k9pl_lru_cache_t *cache, uint64_t key) {
    uint32_t b = (uint32_t)(k9pl_hash_u64(key) & (uint64_t)cache->hash_mask);
    uint32_t cur = cache->hash_buckets[b];
    uint32_t steps = 0u;
    while (cur != K9PL_IDX_NONE && steps < cache->cfg.capacity) {
        if (cache->nodes[cur].in_use != 0u && cache->nodes[cur].key == key) {
            return cur;
        }
        cur = cache->nodes[cur].hash_next;
        steps++;
    }
    return K9PL_IDX_NONE;
}

static void k9pl_demote_hot_tail_if_needed(k9pl_lru_cache_t *cache) {
    while (cache->hot_count > cache->hot_cap &&
           cache->hot_tail != K9PL_IDX_NONE) {
        uint32_t d = cache->hot_tail;
        k9pl_list_remove(cache->nodes, &cache->hot_head, &cache->hot_tail,
                         &cache->hot_count, d);
        cache->nodes[d].zone = (uint8_t)K9PL_ZONE_PROBATION;
        k9pl_list_push_head(cache->nodes, &cache->prob_head, &cache->prob_tail,
                            &cache->prob_count, d);
    }
}

static void k9pl_lru_reset_pools(k9pl_lru_cache_t *cache) {
    uint32_t i;
    for (i = 0u; i < cache->cfg.hash_bucket_count; ++i) {
        cache->hash_buckets[i] = K9PL_IDX_NONE;
    }
    for (i = 0u; i < cache->cfg.capacity; ++i) {
        cache->nodes[i].key = 0u;
        cache->nodes[i].size_bytes = 0u;
        cache->nodes[i].layer_id = 0u;
        cache->nodes[i].expert_id = 0u;
        cache->nodes[i].hit_count = 0u;
        cache->nodes[i].prev = K9PL_IDX_NONE;
        cache->nodes[i].next = (i + 1u < cache->cfg.capacity) ? (i + 1u) : K9PL_IDX_NONE;
        cache->nodes[i].hash_prev = K9PL_IDX_NONE;
        cache->nodes[i].hash_next = K9PL_IDX_NONE;
        cache->nodes[i].in_use = 0u;
        cache->nodes[i].zone = (uint8_t)K9PL_ZONE_NONE;
        cache->nodes[i].pinned = 0u;
        cache->nodes[i].ever_decode_hot = 0u;
    }
    cache->hot_head = K9PL_IDX_NONE;
    cache->hot_tail = K9PL_IDX_NONE;
    cache->hot_count = 0u;
    cache->prob_head = K9PL_IDX_NONE;
    cache->prob_tail = K9PL_IDX_NONE;
    cache->prob_count = 0u;
    cache->pin_head = K9PL_IDX_NONE;
    cache->pin_tail = K9PL_IDX_NONE;
    cache->pin_count = 0u;
    cache->free_head = 0u;
    cache->free_count = cache->cfg.capacity;
    cache->resident_count = 0u;
    cache->resident_bytes = 0u;
    k9pl_zero_stats(&cache->stats);
}

k9pl_status_t k9pl_lru_init(k9pl_lru_cache_t *cache,
                            const k9pl_lru_config_t *cfg,
                            k9pl_lru_node_t *nodes,
                            uint32_t *hash_buckets) {
    if (cache == NULL || cfg == NULL || nodes == NULL || hash_buckets == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (cfg->capacity == 0u ||
        cfg->hash_bucket_count < cfg->capacity ||
        !k9pl_is_pow2_u32(cfg->hash_bucket_count) ||
        cfg->min_probation_slots >= cfg->capacity ||
        cfg->prompt_promote_threshold == 1u ||
        cfg->policy > (uint32_t)K9PL_POLICY_NAIVE_LRU ||
        (cfg->flags & ~K9PL_ALL_LRU_FLAGS) != 0u) {
        return K9PL_ERR_BAD_CONFIG;
    }

    cache->cfg = *cfg;
    cache->nodes = nodes;
    cache->hash_buckets = hash_buckets;
    cache->hash_mask = cfg->hash_bucket_count - 1u;
    cache->hot_cap = (cfg->policy == (uint32_t)K9PL_POLICY_NAIVE_LRU)
                         ? cfg->capacity
                         : (cfg->capacity - cfg->min_probation_slots);
    cache->initialized = K9PL_INIT_MAGIC;
    k9pl_lru_reset_pools(cache);
    return K9PL_OK;
}

k9pl_status_t k9pl_lru_reset(k9pl_lru_cache_t *cache) {
    if (cache == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (cache->initialized != K9PL_INIT_MAGIC) {
        return K9PL_ERR_STATE;
    }
    k9pl_lru_reset_pools(cache);
    return K9PL_OK;
}

k9pl_status_t k9pl_lru_access(k9pl_lru_cache_t *cache,
                              uint32_t layer_id,
                              uint32_t expert_id,
                              uint64_t size_bytes,
                              uint8_t access_class,
                              k9pl_access_result_t *out_result) {
    uint64_t key;
    uint32_t idx;
    k9pl_access_result_t res;
    int is_naive;

    if (cache == NULL || out_result == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (cache->initialized != K9PL_INIT_MAGIC) {
        return K9PL_ERR_STATE;
    }
    if (size_bytes == 0u || access_class > (uint8_t)K9PL_ACCESS_PROMPT_SWEEP) {
        return K9PL_ERR_BAD_ARG;
    }

    res.evicted_key = 0u;
    res.evicted_bytes = 0u;
    res.slot_index = K9PL_IDX_NONE;
    res.outcome = (uint8_t)K9PL_OUTCOME_NONE;
    res.did_evict = 0u;
    res.evicted_was_hot = 0u;
    res.reserved = 0u;

    is_naive = (cache->cfg.policy == (uint32_t)K9PL_POLICY_NAIVE_LRU);
    key = k9pl_expert_key(layer_id, expert_id);
    idx = k9pl_hash_find(cache, key);

    /* ---------------------------- HIT PATH ---------------------------- */
    if (idx != K9PL_IDX_NONE) {
        k9pl_lru_node_t *node = &cache->nodes[idx];
        if (node->size_bytes != size_bytes) {
            return K9PL_ERR_SIZE_MISMATCH;
        }

        node->hit_count = k9pl_sat_inc_u32(node->hit_count);
        cache->stats.total_events = k9pl_sat_add_u64(cache->stats.total_events, 1u);
        cache->stats.bytes_avoided =
            k9pl_sat_add_u64(cache->stats.bytes_avoided, size_bytes);
        res.slot_index = idx;

        if (access_class == (uint8_t)K9PL_ACCESS_DECODE_HOT) {
            cache->stats.decode_events =
                k9pl_sat_add_u64(cache->stats.decode_events, 1u);
            cache->stats.decode_hits =
                k9pl_sat_add_u64(cache->stats.decode_hits, 1u);
            cache->stats.decode_bytes_avoided =
                k9pl_sat_add_u64(cache->stats.decode_bytes_avoided, size_bytes);
            node->ever_decode_hot = 1u;

            if (is_naive || node->zone == (uint8_t)K9PL_ZONE_HOT) {
                if (node->pinned == 0u) {
                    k9pl_list_remove(cache->nodes, &cache->hot_head,
                                     &cache->hot_tail, &cache->hot_count, idx);
                    k9pl_list_push_head(cache->nodes, &cache->hot_head,
                                        &cache->hot_tail, &cache->hot_count, idx);
                }
                res.outcome = (uint8_t)K9PL_OUTCOME_HIT_HOT;
            } else {
                /* Promote from probation -> hot MRU head on DECODE_HOT hit */
                if (node->pinned != 0u) {
                    node->zone = (uint8_t)K9PL_ZONE_HOT;
                } else {
                    k9pl_list_remove(cache->nodes, &cache->prob_head,
                                     &cache->prob_tail, &cache->prob_count, idx);
                    node->zone = (uint8_t)K9PL_ZONE_HOT;
                    k9pl_list_push_head(cache->nodes, &cache->hot_head,
                                        &cache->hot_tail, &cache->hot_count, idx);
                    k9pl_demote_hot_tail_if_needed(cache);
                }
                cache->stats.promotions_to_hot =
                    k9pl_sat_add_u64(cache->stats.promotions_to_hot, 1u);
                res.outcome = (uint8_t)K9PL_OUTCOME_HIT_PROMOTED;
            }
        } else {
            /* PROMPT_SWEEP hit */
            cache->stats.prompt_events =
                k9pl_sat_add_u64(cache->stats.prompt_events, 1u);
            cache->stats.prompt_hits =
                k9pl_sat_add_u64(cache->stats.prompt_hits, 1u);
            cache->stats.prompt_bytes_avoided =
                k9pl_sat_add_u64(cache->stats.prompt_bytes_avoided, size_bytes);

            if (is_naive || node->zone == (uint8_t)K9PL_ZONE_HOT) {
                if (node->pinned == 0u &&
                    (is_naive ||
                     (cache->cfg.flags & K9PL_LRU_FLAG_NO_HOT_REFRESH_ON_PROMPT) == 0u)) {
                    k9pl_list_remove(cache->nodes, &cache->hot_head,
                                     &cache->hot_tail, &cache->hot_count, idx);
                    k9pl_list_push_head(cache->nodes, &cache->hot_head,
                                        &cache->hot_tail, &cache->hot_count, idx);
                }
                res.outcome = (uint8_t)K9PL_OUTCOME_HIT_HOT;
            } else {
                int can_promote =
                    (cache->cfg.prompt_promote_threshold >= 2u) &&
                    (node->hit_count >= cache->cfg.prompt_promote_threshold);
                if (can_promote &&
                    (cache->cfg.flags & K9PL_LRU_FLAG_PROTECT_HOT_FROM_PROMOTE) != 0u &&
                    cache->hot_count >= cache->hot_cap) {
                    can_promote = 0;
                }
                if (can_promote) {
                    if (node->pinned != 0u) {
                        node->zone = (uint8_t)K9PL_ZONE_HOT;
                    } else {
                        k9pl_list_remove(cache->nodes, &cache->prob_head,
                                         &cache->prob_tail, &cache->prob_count, idx);
                        node->zone = (uint8_t)K9PL_ZONE_HOT;
                        k9pl_list_push_head(cache->nodes, &cache->hot_head,
                                            &cache->hot_tail, &cache->hot_count, idx);
                        k9pl_demote_hot_tail_if_needed(cache);
                    }
                    cache->stats.promotions_to_hot =
                        k9pl_sat_add_u64(cache->stats.promotions_to_hot, 1u);
                    res.outcome = (uint8_t)K9PL_OUTCOME_HIT_PROMOTED;
                } else {
                    if (node->pinned == 0u) {
                        k9pl_list_remove(cache->nodes, &cache->prob_head,
                                         &cache->prob_tail, &cache->prob_count, idx);
                        k9pl_list_push_head(cache->nodes, &cache->prob_head,
                                            &cache->prob_tail, &cache->prob_count, idx);
                    }
                    res.outcome = (uint8_t)K9PL_OUTCOME_HIT_PROB;
                }
            }
        }

        cache->stats.hot_resident_end = cache->hot_count;
        cache->stats.prob_resident_end = cache->prob_count;
        *out_result = res;
        return K9PL_OK;
    }

    /* ---------------------------- MISS PATH --------------------------- */
    {
        uint32_t victim_idx = K9PL_IDX_NONE;
        uint8_t victim_from_prob = 0u;
        uint8_t victim_was_hot = 0u;
        uint64_t victim_bytes = 0u;
        uint64_t post_evict_bytes = cache->resident_bytes;
        uint32_t slot_idx;
        k9pl_lru_node_t *slot;

        if (cache->free_count == 0u) {
            if (is_naive) {
                if (cache->hot_tail == K9PL_IDX_NONE) {
                    cache->stats.all_pinned_rejects =
                        k9pl_sat_add_u64(cache->stats.all_pinned_rejects, 1u);
                    return K9PL_ERR_ALL_PINNED;
                }
                victim_idx = cache->hot_tail;
                victim_from_prob = 0u;
            } else if (cache->prob_tail != K9PL_IDX_NONE) {
                /* Preferred victim: tail of probation zone (hot untouched!) */
                victim_idx = cache->prob_tail;
                victim_from_prob = 1u;
            } else if (cache->hot_tail != K9PL_IDX_NONE) {
                if (access_class == (uint8_t)K9PL_ACCESS_PROMPT_SWEEP &&
                    (cache->cfg.flags & K9PL_LRU_FLAG_NEVER_EVICT_HOT_ON_PROMPT) != 0u) {
                    /* Strict bypass: leave all hot decode experts untouched */
                    cache->stats.total_events =
                        k9pl_sat_add_u64(cache->stats.total_events, 1u);
                    cache->stats.prompt_events =
                        k9pl_sat_add_u64(cache->stats.prompt_events, 1u);
                    cache->stats.prompt_misses =
                        k9pl_sat_add_u64(cache->stats.prompt_misses, 1u);
                    cache->stats.prompt_ssd_reads =
                        k9pl_sat_add_u64(cache->stats.prompt_ssd_reads, 1u);
                    cache->stats.prompt_ssd_read_bytes =
                        k9pl_sat_add_u64(cache->stats.prompt_ssd_read_bytes, size_bytes);
                    cache->stats.prompt_bypasses =
                        k9pl_sat_add_u64(cache->stats.prompt_bypasses, 1u);
                    cache->stats.hot_resident_end = cache->hot_count;
                    cache->stats.prob_resident_end = cache->prob_count;
                    res.outcome = (uint8_t)K9PL_OUTCOME_MISS_BYPASSED;
                    *out_result = res;
                    return K9PL_OK;
                }
                victim_idx = cache->hot_tail;
                victim_from_prob = 0u;
            } else {
                cache->stats.all_pinned_rejects =
                    k9pl_sat_add_u64(cache->stats.all_pinned_rejects, 1u);
                return K9PL_ERR_ALL_PINNED;
            }

            victim_bytes = cache->nodes[victim_idx].size_bytes;
            victim_was_hot = cache->nodes[victim_idx].ever_decode_hot;
            post_evict_bytes = cache->resident_bytes - victim_bytes;
        }

        /* Overflow check BEFORE mutating cache state */
        if (post_evict_bytes > UINT64_MAX - size_bytes) {
            return K9PL_ERR_OVERFLOW;
        }

        /* Acquire slot (either from free list or by evicting victim) */
        if (victim_idx != K9PL_IDX_NONE) {
            res.did_evict = 1u;
            res.evicted_key = cache->nodes[victim_idx].key;
            res.evicted_bytes = victim_bytes;
            res.evicted_was_hot = victim_was_hot;

            k9pl_hash_remove(cache, victim_idx);
            if (victim_from_prob != 0u) {
                k9pl_list_remove(cache->nodes, &cache->prob_head,
                                 &cache->prob_tail, &cache->prob_count, victim_idx);
            } else {
                k9pl_list_remove(cache->nodes, &cache->hot_head,
                                 &cache->hot_tail, &cache->hot_count, victim_idx);
            }
            if (victim_was_hot != 0u) {
                cache->stats.hot_evictions =
                    k9pl_sat_add_u64(cache->stats.hot_evictions, 1u);
            } else {
                cache->stats.prob_evictions =
                    k9pl_sat_add_u64(cache->stats.prob_evictions, 1u);
            }
            cache->resident_bytes = post_evict_bytes;
            cache->resident_count--;
            slot_idx = victim_idx;
        } else {
            slot_idx = cache->free_head;
            cache->free_head = cache->nodes[slot_idx].next;
            if (cache->free_head != K9PL_IDX_NONE) {
                cache->nodes[cache->free_head].prev = K9PL_IDX_NONE;
            }
            cache->free_count--;
        }

        slot = &cache->nodes[slot_idx];
        slot->key = key;
        slot->size_bytes = size_bytes;
        slot->layer_id = layer_id;
        slot->expert_id = expert_id;
        slot->hit_count = 0u;
        slot->prev = K9PL_IDX_NONE;
        slot->next = K9PL_IDX_NONE;
        slot->hash_prev = K9PL_IDX_NONE;
        slot->hash_next = K9PL_IDX_NONE;
        slot->in_use = 1u;
        slot->pinned = 0u;
        slot->ever_decode_hot =
            (access_class == (uint8_t)K9PL_ACCESS_DECODE_HOT) ? 1u : 0u;

        k9pl_hash_insert(cache, slot_idx);
        cache->resident_bytes += size_bytes;
        cache->resident_count++;
        cache->stats.total_events = k9pl_sat_add_u64(cache->stats.total_events, 1u);
        res.slot_index = slot_idx;

        if (access_class == (uint8_t)K9PL_ACCESS_DECODE_HOT) {
            cache->stats.decode_events =
                k9pl_sat_add_u64(cache->stats.decode_events, 1u);
            cache->stats.decode_misses =
                k9pl_sat_add_u64(cache->stats.decode_misses, 1u);
            cache->stats.decode_ssd_reads =
                k9pl_sat_add_u64(cache->stats.decode_ssd_reads, 1u);
            cache->stats.decode_ssd_read_bytes =
                k9pl_sat_add_u64(cache->stats.decode_ssd_read_bytes, size_bytes);
            slot->zone = (uint8_t)K9PL_ZONE_HOT;
            k9pl_list_push_head(cache->nodes, &cache->hot_head,
                                &cache->hot_tail, &cache->hot_count, slot_idx);
            if (!is_naive) {
                k9pl_demote_hot_tail_if_needed(cache);
            }
            res.outcome = (uint8_t)K9PL_OUTCOME_MISS_ADMIT_HOT;
        } else {
            cache->stats.prompt_events =
                k9pl_sat_add_u64(cache->stats.prompt_events, 1u);
            cache->stats.prompt_misses =
                k9pl_sat_add_u64(cache->stats.prompt_misses, 1u);
            cache->stats.prompt_ssd_reads =
                k9pl_sat_add_u64(cache->stats.prompt_ssd_reads, 1u);
            cache->stats.prompt_ssd_read_bytes =
                k9pl_sat_add_u64(cache->stats.prompt_ssd_read_bytes, size_bytes);
            if (is_naive) {
                slot->zone = (uint8_t)K9PL_ZONE_HOT;
                k9pl_list_push_head(cache->nodes, &cache->hot_head,
                                    &cache->hot_tail, &cache->hot_count, slot_idx);
                res.outcome = (uint8_t)K9PL_OUTCOME_MISS_ADMIT_HOT;
            } else {
                slot->zone = (uint8_t)K9PL_ZONE_PROBATION;
                if ((cache->cfg.flags & K9PL_LRU_FLAG_PROMPT_INSERT_TAIL) != 0u) {
                    k9pl_list_push_tail(cache->nodes, &cache->prob_head,
                                        &cache->prob_tail, &cache->prob_count, slot_idx);
                } else {
                    k9pl_list_push_head(cache->nodes, &cache->prob_head,
                                        &cache->prob_tail, &cache->prob_count, slot_idx);
                }
                res.outcome = (uint8_t)K9PL_OUTCOME_MISS_ADMIT_PROB;
            }
        }

        cache->stats.hot_resident_end = cache->hot_count;
        cache->stats.prob_resident_end = cache->prob_count;
        *out_result = res;
        return K9PL_OK;
    }
}

k9pl_status_t k9pl_lru_set_pinned(k9pl_lru_cache_t *cache,
                                  uint64_t key,
                                  uint8_t pinned) {
    uint32_t idx;
    k9pl_lru_node_t *node;

    if (cache == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (cache->initialized != K9PL_INIT_MAGIC) {
        return K9PL_ERR_STATE;
    }
    if (pinned > 1u) {
        return K9PL_ERR_BAD_ARG;
    }
    idx = k9pl_hash_find(cache, key);
    if (idx == K9PL_IDX_NONE) {
        return K9PL_ERR_NOT_FOUND;
    }
    node = &cache->nodes[idx];
    if (node->pinned == pinned) {
        return K9PL_OK;
    }

    if (pinned == 1u) {
        if (node->zone == (uint8_t)K9PL_ZONE_HOT) {
            k9pl_list_remove(cache->nodes, &cache->hot_head,
                             &cache->hot_tail, &cache->hot_count, idx);
        } else {
            k9pl_list_remove(cache->nodes, &cache->prob_head,
                             &cache->prob_tail, &cache->prob_count, idx);
        }
        node->pinned = 1u;
        k9pl_list_push_head(cache->nodes, &cache->pin_head,
                            &cache->pin_tail, &cache->pin_count, idx);
    } else {
        k9pl_list_remove(cache->nodes, &cache->pin_head,
                         &cache->pin_tail, &cache->pin_count, idx);
        node->pinned = 0u;
        if (cache->cfg.policy == (uint32_t)K9PL_POLICY_NAIVE_LRU ||
            node->zone == (uint8_t)K9PL_ZONE_HOT) {
            node->zone = (uint8_t)K9PL_ZONE_HOT;
            k9pl_list_push_head(cache->nodes, &cache->hot_head,
                                &cache->hot_tail, &cache->hot_count, idx);
            if (cache->cfg.policy == (uint32_t)K9PL_POLICY_NON_POLLUTING) {
                k9pl_demote_hot_tail_if_needed(cache);
            }
        } else {
            k9pl_list_push_head(cache->nodes, &cache->prob_head,
                                &cache->prob_tail, &cache->prob_count, idx);
        }
    }

    cache->stats.hot_resident_end = cache->hot_count;
    cache->stats.prob_resident_end = cache->prob_count;
    return K9PL_OK;
}

k9pl_status_t k9pl_lru_contains(const k9pl_lru_cache_t *cache,
                                uint64_t key,
                                uint8_t *out_present,
                                uint8_t *out_zone,
                                uint8_t *out_pinned) {
    uint32_t idx;

    if (cache == NULL || out_present == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (cache->initialized != K9PL_INIT_MAGIC) {
        return K9PL_ERR_STATE;
    }
    idx = k9pl_hash_find(cache, key);
    if (idx == K9PL_IDX_NONE) {
        *out_present = 0u;
        if (out_zone != NULL) {
            *out_zone = (uint8_t)K9PL_ZONE_NONE;
        }
        if (out_pinned != NULL) {
            *out_pinned = 0u;
        }
        return K9PL_OK;
    }
    *out_present = 1u;
    if (out_zone != NULL) {
        *out_zone = cache->nodes[idx].zone;
    }
    if (out_pinned != NULL) {
        *out_pinned = cache->nodes[idx].pinned;
    }
    return K9PL_OK;
}

k9pl_status_t k9pl_lru_snapshot_stats(const k9pl_lru_cache_t *cache,
                                      k9pl_replay_stats_t *out_stats) {
    if (cache == NULL || out_stats == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (cache->initialized != K9PL_INIT_MAGIC) {
        return K9PL_ERR_STATE;
    }
    *out_stats = cache->stats;
    out_stats->hot_resident_end = cache->hot_count;
    out_stats->prob_resident_end = cache->prob_count;
    out_stats->is_simulated_model_assumption = 1u;
    return K9PL_OK;
}

static k9pl_status_t k9pl_verify_dlist(const k9pl_lru_cache_t *cache,
                                       uint32_t head,
                                       uint32_t tail,
                                       uint32_t expected_count,
                                       uint8_t expected_in_use,
                                       uint8_t check_zone,
                                       uint8_t expected_zone,
                                       uint8_t expected_pinned,
                                       uint64_t *io_sum_bytes) {
    uint32_t cur = head;
    uint32_t prev = K9PL_IDX_NONE;
    uint32_t seen = 0u;

    if (expected_count == 0u) {
        return (head == K9PL_IDX_NONE && tail == K9PL_IDX_NONE)
                   ? K9PL_OK
                   : K9PL_ERR_INVARIANT;
    }
    if (head == K9PL_IDX_NONE || tail == K9PL_IDX_NONE) {
        return K9PL_ERR_INVARIANT;
    }

    while (cur != K9PL_IDX_NONE) {
        const k9pl_lru_node_t *node;
        if (cur >= cache->cfg.capacity || seen >= expected_count) {
            return K9PL_ERR_INVARIANT;
        }
        node = &cache->nodes[cur];
        if (node->prev != prev || node->in_use != expected_in_use ||
            node->pinned != expected_pinned) {
            return K9PL_ERR_INVARIANT;
        }
        if (check_zone != 0u && node->zone != expected_zone) {
            return K9PL_ERR_INVARIANT;
        }
        if (expected_in_use == 0u &&
            (node->zone != (uint8_t)K9PL_ZONE_NONE ||
             node->hash_prev != K9PL_IDX_NONE ||
             node->hash_next != K9PL_IDX_NONE)) {
            return K9PL_ERR_INVARIANT;
        }
        if (expected_in_use != 0u) {
            if (node->size_bytes == 0u ||
                *io_sum_bytes > UINT64_MAX - node->size_bytes) {
                return K9PL_ERR_INVARIANT;
            }
            *io_sum_bytes += node->size_bytes;
        }
        prev = cur;
        cur = node->next;
        seen++;
    }
    return (seen == expected_count && prev == tail) ? K9PL_OK : K9PL_ERR_INVARIANT;
}

k9pl_status_t k9pl_lru_verify_invariants(const k9pl_lru_cache_t *cache) {
    k9pl_status_t st;
    uint64_t sum_bytes = 0u;
    uint32_t free_seen = 0u;
    uint32_t hash_seen = 0u;
    uint32_t cur;
    uint32_t b;

    if (cache == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (cache->initialized != K9PL_INIT_MAGIC ||
        cache->nodes == NULL || cache->hash_buckets == NULL) {
        return K9PL_ERR_STATE;
    }
    if (cache->hot_count + cache->prob_count + cache->pin_count !=
        cache->resident_count) {
        return K9PL_ERR_INVARIANT;
    }
    if (cache->resident_count + cache->free_count != cache->cfg.capacity) {
        return K9PL_ERR_INVARIANT;
    }
    if (cache->cfg.policy == (uint32_t)K9PL_POLICY_NAIVE_LRU &&
        cache->prob_count != 0u) {
        return K9PL_ERR_INVARIANT;
    }
    if (cache->cfg.policy == (uint32_t)K9PL_POLICY_NON_POLLUTING &&
        cache->hot_count > cache->hot_cap) {
        return K9PL_ERR_INVARIANT;
    }

    st = k9pl_verify_dlist(cache, cache->hot_head, cache->hot_tail,
                           cache->hot_count, 1u, 1u,
                           (uint8_t)K9PL_ZONE_HOT, 0u, &sum_bytes);
    if (st != K9PL_OK) {
        return st;
    }
    st = k9pl_verify_dlist(cache, cache->prob_head, cache->prob_tail,
                           cache->prob_count, 1u, 1u,
                           (uint8_t)K9PL_ZONE_PROBATION, 0u, &sum_bytes);
    if (st != K9PL_OK) {
        return st;
    }
    st = k9pl_verify_dlist(cache, cache->pin_head, cache->pin_tail,
                           cache->pin_count, 1u, 0u,
                           (uint8_t)K9PL_ZONE_NONE, 1u, &sum_bytes);
    if (st != K9PL_OK) {
        return st;
    }
    if (sum_bytes != cache->resident_bytes) {
        return K9PL_ERR_INVARIANT;
    }

    /* Verify free list */
    cur = cache->free_head;
    while (cur != K9PL_IDX_NONE) {
        if (cur >= cache->cfg.capacity || free_seen >= cache->free_count) {
            return K9PL_ERR_INVARIANT;
        }
        if (cache->nodes[cur].in_use != 0u ||
            cache->nodes[cur].zone != (uint8_t)K9PL_ZONE_NONE ||
            cache->nodes[cur].pinned != 0u ||
            cache->nodes[cur].hash_prev != K9PL_IDX_NONE ||
            cache->nodes[cur].hash_next != K9PL_IDX_NONE) {
            return K9PL_ERR_INVARIANT;
        }
        cur = cache->nodes[cur].next;
        free_seen++;
    }
    if (free_seen != cache->free_count) {
        return K9PL_ERR_INVARIANT;
    }

    /* Verify hash buckets (no cycles, exact doubly-linked, no duplicates) */
    for (b = 0u; b < cache->cfg.hash_bucket_count; ++b) {
        uint32_t prev = K9PL_IDX_NONE;
        cur = cache->hash_buckets[b];
        while (cur != K9PL_IDX_NONE) {
            uint32_t other;
            uint32_t expected_b;
            if (cur >= cache->cfg.capacity || hash_seen >= cache->resident_count) {
                return K9PL_ERR_INVARIANT;
            }
            if (cache->nodes[cur].in_use != 1u ||
                cache->nodes[cur].hash_prev != prev) {
                return K9PL_ERR_INVARIANT;
            }
            expected_b = (uint32_t)(k9pl_hash_u64(cache->nodes[cur].key) &
                                    (uint64_t)cache->hash_mask);
            if (expected_b != b) {
                return K9PL_ERR_INVARIANT;
            }
            /* Check uniqueness within chain */
            other = cache->nodes[cur].hash_next;
            while (other != K9PL_IDX_NONE) {
                if (other >= cache->cfg.capacity ||
                    cache->nodes[other].key == cache->nodes[cur].key) {
                    return K9PL_ERR_INVARIANT;
                }
                other = cache->nodes[other].hash_next;
            }
            prev = cur;
            cur = cache->nodes[cur].hash_next;
            hash_seen++;
        }
    }
    if (hash_seen != cache->resident_count) {
        return K9PL_ERR_INVARIANT;
    }

    return K9PL_OK;
}

/* =========================================================================
 * 3. Deterministic Trace Replay & Diagnostics
 * ========================================================================= */

k9pl_status_t k9pl_trace_replay(k9pl_lru_cache_t *cache,
                                const k9pl_trace_event_t *events,
                                size_t event_count,
                                uint8_t verify_each_step,
                                k9pl_replay_stats_t *out_stats) {
    size_t i;
    k9pl_status_t st;

    if (cache == NULL || out_stats == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (event_count > 0u && events == NULL) {
        return K9PL_ERR_NULL_PTR;
    }
    if (cache->initialized != K9PL_INIT_MAGIC) {
        return K9PL_ERR_STATE;
    }

    for (i = 0u; i < event_count; ++i) {
        const k9pl_trace_event_t *ev = &events[i];
        k9pl_access_result_t res;
        st = k9pl_lru_access(cache, ev->layer_id, ev->expert_id,
                             ev->size_bytes, ev->access_class, &res);
        if (st != K9PL_OK && st != K9PL_ERR_ALL_PINNED) {
            return st;
        }
        if (st == K9PL_OK && res.outcome != (uint8_t)K9PL_OUTCOME_MISS_BYPASSED) {
            uint64_t key = k9pl_expert_key(ev->layer_id, ev->expert_id);
            if (ev->pin_request == (uint8_t)K9PL_TRACE_PIN_SET) {
                st = k9pl_lru_set_pinned(cache, key, 1u);
                if (st != K9PL_OK) {
                    return st;
                }
            } else if (ev->pin_request == (uint8_t)K9PL_TRACE_PIN_CLEAR) {
                st = k9pl_lru_set_pinned(cache, key, 0u);
                if (st != K9PL_OK) {
                    return st;
                }
            } else if (ev->pin_request != (uint8_t)K9PL_TRACE_PIN_NONE) {
                return K9PL_ERR_BAD_ARG;
            }
        }
        if (verify_each_step != 0u) {
            st = k9pl_lru_verify_invariants(cache);
            if (st != K9PL_OK) {
                return st;
            }
        }
    }

    return k9pl_lru_snapshot_stats(cache, out_stats);
}

k9pl_status_t k9pl_trace_compare(const k9pl_replay_stats_t *baseline,
                                 const k9pl_replay_stats_t *candidate,
                                 k9pl_replay_compare_t *out_compare) {
    unsigned i;

    if (baseline == NULL || candidate == NULL || out_compare == NULL) {
        return K9PL_ERR_NULL_PTR;
    }

    out_compare->baseline = *baseline;
    out_compare->candidate = *candidate;
    out_compare->baseline.is_simulated_model_assumption = 1u;
    out_compare->candidate.is_simulated_model_assumption = 1u;

    out_compare->prompt_ssd_bytes_saved =
        (baseline->prompt_ssd_read_bytes >= candidate->prompt_ssd_read_bytes)
            ? (baseline->prompt_ssd_read_bytes - candidate->prompt_ssd_read_bytes)
            : 0u;
    out_compare->prompt_ssd_reads_saved =
        (baseline->prompt_ssd_reads >= candidate->prompt_ssd_reads)
            ? (baseline->prompt_ssd_reads - candidate->prompt_ssd_reads)
            : 0u;
    out_compare->hot_evictions_prevented =
        (baseline->hot_evictions >= candidate->hot_evictions)
            ? (baseline->hot_evictions - candidate->hot_evictions)
            : 0u;

    if (baseline->prompt_ssd_read_bytes == 0u) {
        out_compare->prompt_ssd_reduction_permille = 0u;
    } else {
        (void)k9pl_ratio_permille(out_compare->prompt_ssd_bytes_saved,
                                  baseline->prompt_ssd_read_bytes,
                                  &out_compare->prompt_ssd_reduction_permille);
    }

    if (baseline->decode_events == 0u) {
        out_compare->baseline_decode_hit_permille = 0u;
    } else {
        (void)k9pl_ratio_permille(baseline->decode_hits,
                                  baseline->decode_events,
                                  &out_compare->baseline_decode_hit_permille);
    }

    if (candidate->decode_events == 0u) {
        out_compare->candidate_decode_hit_permille = 0u;
    } else {
        (void)k9pl_ratio_permille(candidate->decode_hits,
                                  candidate->decode_events,
                                  &out_compare->candidate_decode_hit_permille);
    }

    out_compare->candidate_better_or_equal =
        (candidate->hot_evictions <= baseline->hot_evictions &&
         candidate->prompt_ssd_read_bytes <= baseline->prompt_ssd_read_bytes)
            ? 1u
            : 0u;
    out_compare->is_simulated_model_assumption = 1u;
    for (i = 0u; i < 6u; ++i) {
        out_compare->reserved[i] = 0u;
    }
    return K9PL_OK;
}

const char *k9pl_status_str(k9pl_status_t status) {
    switch (status) {
        case K9PL_OK: return "K9PL_OK";
        case K9PL_ERR_NULL_PTR: return "K9PL_ERR_NULL_PTR";
        case K9PL_ERR_BAD_CONFIG: return "K9PL_ERR_BAD_CONFIG";
        case K9PL_ERR_BAD_ARG: return "K9PL_ERR_BAD_ARG";
        case K9PL_ERR_OVERFLOW: return "K9PL_ERR_OVERFLOW";
        case K9PL_ERR_STATE: return "K9PL_ERR_STATE";
        case K9PL_ERR_NO_CHUNK: return "K9PL_ERR_NO_CHUNK";
        case K9PL_ERR_ALL_PINNED: return "K9PL_ERR_ALL_PINNED";
        case K9PL_ERR_NOT_FOUND: return "K9PL_ERR_NOT_FOUND";
        case K9PL_ERR_SIZE_MISMATCH: return "K9PL_ERR_SIZE_MISMATCH";
        case K9PL_ERR_INVARIANT: return "K9PL_ERR_INVARIANT";
        case K9PL_ERR_DIV_ZERO: return "K9PL_ERR_DIV_ZERO";
        default: return "K9PL_ERR_UNKNOWN";
    }
}

const char *k9pl_prewarm_state_str(uint8_t state) {
    switch (state) {
        case K9PL_PREWARM_IDLE: return "IDLE";
        case K9PL_PREWARM_ACTIVE: return "ACTIVE";
        case K9PL_PREWARM_SKIPPED_LOW_RAM: return "SKIPPED_LOW_RAM";
        case K9PL_PREWARM_SKIPPED_DISABLED: return "SKIPPED_DISABLED";
        case K9PL_PREWARM_SKIPPED_DECODE_BUSY: return "SKIPPED_DECODE_BUSY";
        case K9PL_PREWARM_SKIPPED_NO_TELEMETRY: return "SKIPPED_NO_TELEMETRY";
        case K9PL_PREWARM_CANCELLED_LOW_RAM: return "CANCELLED_LOW_RAM";
        case K9PL_PREWARM_CANCELLED_DECODE_PRESSURE: return "CANCELLED_DECODE_PRESSURE";
        case K9PL_PREWARM_CANCELLED_DISABLED: return "CANCELLED_DISABLED";
        case K9PL_PREWARM_DONE: return "DONE";
        default: return "UNKNOWN";
    }
}

const char *k9pl_outcome_str(uint8_t outcome) {
    switch (outcome) {
        case K9PL_OUTCOME_NONE: return "NONE";
        case K9PL_OUTCOME_HIT_HOT: return "HIT_HOT";
        case K9PL_OUTCOME_HIT_PROB: return "HIT_PROB";
        case K9PL_OUTCOME_HIT_PROMOTED: return "HIT_PROMOTED";
        case K9PL_OUTCOME_MISS_ADMIT_HOT: return "MISS_ADMIT_HOT";
        case K9PL_OUTCOME_MISS_ADMIT_PROB: return "MISS_ADMIT_PROB";
        case K9PL_OUTCOME_MISS_BYPASSED: return "MISS_BYPASSED";
        default: return "UNKNOWN";
    }
}
