/*
 * k2_never_oom.c — K2 Never-OOM Split-Axis Pressure Governor & Win11 Commit Oracle
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Pure ISO C99 implementation: zero heap allocation, zero libm, zero OS calls.
 */

#include "k2_never_oom.h"

/* Portable 64x64->128-bit unsigned multiply (strict ISO C99, no extensions). */
typedef struct k2g_u128 {
    uint64_t hi;
    uint64_t lo;
} k2g_u128_t;

static k2g_u128_t k2g_mul_u64(uint64_t a, uint64_t b) {
    const uint64_t mask32 = 0xFFFFFFFFULL;
    const uint64_t a0 = a & mask32;
    const uint64_t a1 = a >> 32;
    const uint64_t b0 = b & mask32;
    const uint64_t b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & mask32) + (p10 & mask32);
    k2g_u128_t out;

    out.lo = (p00 & mask32) | (mid << 32);
    out.hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return out;
}

static bool k2g_u128_ge(k2g_u128_t lhs, k2g_u128_t rhs) {
    return (lhs.hi > rhs.hi) || (lhs.hi == rhs.hi && lhs.lo >= rhs.lo);
}

/* Exact check: total / limit >= permille / 1000 (requires limit > 0). */
static bool k2g_ratio_ge_permille(uint64_t total, uint64_t limit, uint32_t permille) {
    const k2g_u128_t lhs = k2g_mul_u64(total, 1000ULL);
    const k2g_u128_t rhs = k2g_mul_u64(limit, (uint64_t)permille);
    return k2g_u128_ge(lhs, rhs);
}

static k2g_pressure_t k2g_max_pressure(k2g_pressure_t a, k2g_pressure_t b) {
    return (a >= b) ? a : b;
}

static uint64_t k2g_sat_inc(uint64_t v) {
    return (v < UINT64_MAX) ? (v + 1ULL) : UINT64_MAX;
}

static k2g_status_t k2g_validate_free_thresholds(const k2g_free_thresholds_t *thr) {
    if (thr == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    if (thr->red_mib == 0ULL ||
        thr->orange_mib <= thr->red_mib ||
        thr->yellow_mib <= thr->orange_mib) {
        return K2G_ERR_INVALID_CONFIG;
    }
    return K2G_OK;
}

static k2g_status_t k2g_validate_commit_thresholds(const k2g_commit_thresholds_t *thr) {
    k2g_status_t st;
    if (thr == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    st = k2g_validate_free_thresholds(&thr->free_mib);
    if (st != K2G_OK) {
        return st;
    }
    if (thr->ratio_yellow_permille == 0u ||
        thr->ratio_orange_permille <= thr->ratio_yellow_permille ||
        thr->ratio_red_permille <= thr->ratio_orange_permille ||
        thr->ratio_red_permille > 1000u) {
        return K2G_ERR_INVALID_CONFIG;
    }
    return K2G_OK;
}

static k2g_pressure_t k2g_level_from_free(const k2g_free_thresholds_t *thr,
                                            uint64_t free_mib) {
    if (free_mib < thr->red_mib) {
        return K2G_PRESSURE_RED;
    }
    if (free_mib < thr->orange_mib) {
        return K2G_PRESSURE_ORANGE;
    }
    if (free_mib < thr->yellow_mib) {
        return K2G_PRESSURE_YELLOW;
    }
    return K2G_PRESSURE_GREEN;
}

static k2g_axis_vote_t k2g_make_absent_vote(k2g_reason_t reason) {
    k2g_axis_vote_t v;
    v.status = K2G_TELEMETRY_ABSENT;
    v.level = K2G_PRESSURE_GREEN;
    v.reason = reason;
    v.free_mib = 0ULL;
    v.deficit_mib = 0ULL;
    return v;
}

static uint32_t k2g_axis_actions(k2g_axis_id_t axis, k2g_pressure_t lvl) {
    uint32_t act = K2G_ACT_NONE;
    if (lvl == K2G_PRESSURE_GREEN) {
        return K2G_ACT_NONE;
    }
    if (axis == K2G_AXIS_VRAM) {
        act |= K2G_ACT_PAUSE_PLE_WARM | K2G_ACT_STOP_PREFIX_PREFETCH;
        if (lvl >= K2G_PRESSURE_ORANGE) {
            act |= K2G_ACT_VRAM_EVICT_COLD_PREFIX_L1 |
                   K2G_ACT_VRAM_SHRINK_MOE_LRU_25 |
                   K2G_ACT_THROTTLE_NEW_CONCURRENCY;
        }
        if (lvl == K2G_PRESSURE_RED) {
            act |= K2G_ACT_VRAM_SHED_ALL_PREFIX |
                   K2G_ACT_VRAM_UNLOAD_IDLE_MMPROJ |
                   K2G_ACT_VRAM_CAP_BATCH;
        }
    } else if (axis == K2G_AXIS_RAM) {
        act |= K2G_ACT_PAUSE_PLE_WARM | K2G_ACT_HOST_PAUSE_PIN_GROWTH;
        if (lvl >= K2G_PRESSURE_ORANGE) {
            act |= K2G_ACT_HOST_DROP_PREFIX_CACHE |
                   K2G_ACT_HOST_PREFER_UNBUFFERED_NVME |
                   K2G_ACT_THROTTLE_NEW_CONCURRENCY;
        }
        if (lvl == K2G_PRESSURE_RED) {
            act |= K2G_ACT_HOST_SHED_ALL_RECLAIMABLE;
        }
    } else if (axis == K2G_AXIS_COMMIT) {
        act |= K2G_ACT_PAUSE_PLE_WARM |
               K2G_ACT_STOP_PREFIX_PREFETCH |
               K2G_ACT_HOST_PAUSE_PIN_GROWTH |
               K2G_ACT_COMMIT_WARN_PAGEFILE_GROWTH;
        if (lvl >= K2G_PRESSURE_ORANGE) {
            act |= K2G_ACT_HOST_DROP_PREFIX_CACHE |
                   K2G_ACT_HOST_PREFER_UNBUFFERED_NVME |
                   K2G_ACT_COMMIT_TRIM_VMM_VA |
                   K2G_ACT_THROTTLE_NEW_CONCURRENCY;
        }
        if (lvl == K2G_PRESSURE_RED) {
            act |= K2G_ACT_HOST_SHED_ALL_RECLAIMABLE;
        }
    }
    return act;
}

static void k2g_zero_governor(k2g_governor_t *gov) {
    size_t i;
    gov->cfg.poll_ms = 0u;
    gov->cfg.recovery_clean_polls = 0u;
    gov->cfg.min_guaranteed_ctx = 0u;
    gov->cfg.vram_total_mib = 0ULL;
    gov->cfg.ram_total_mib = 0ULL;
    gov->cfg.vram_thr.yellow_mib = 0ULL;
    gov->cfg.vram_thr.orange_mib = 0ULL;
    gov->cfg.vram_thr.red_mib = 0ULL;
    gov->cfg.ram_thr.yellow_mib = 0ULL;
    gov->cfg.ram_thr.orange_mib = 0ULL;
    gov->cfg.ram_thr.red_mib = 0ULL;
    gov->cfg.commit_thr.free_mib.yellow_mib = 0ULL;
    gov->cfg.commit_thr.free_mib.orange_mib = 0ULL;
    gov->cfg.commit_thr.free_mib.red_mib = 0ULL;
    gov->cfg.commit_thr.ratio_yellow_permille = 0u;
    gov->cfg.commit_thr.ratio_orange_permille = 0u;
    gov->cfg.commit_thr.ratio_red_permille = 0u;
    gov->cfg.is_windows = false;
    gov->cfg.enabled = false;
    gov->cfg.shadow_only = false;
    for (i = 0u; i < (size_t)K2G_AXIS_COUNT; ++i) {
        gov->axes[i].current = K2G_PRESSURE_GREEN;
        gov->axes[i].clean_streak = 0u;
        gov->axes[i].last_vote = k2g_make_absent_vote(K2G_REASON_NONE);
    }
    gov->current_state = K2G_PRESSURE_GREEN;
    gov->clean_streak = 0u;
    gov->active_axes = 0u;
    gov->last_voting_axes = 0u;
    gov->total_polls = 0ULL;
    gov->abstained_polls = 0ULL;
    gov->escalations = 0ULL;
    gov->recoveries = 0ULL;
    gov->deadlocks_prevented_total = 0ULL;
    gov->initialized = false;
}

k2g_status_t k2g_thresholds_for_vram(uint64_t vram_total_mib, k2g_free_thresholds_t *out) {
    k2g_free_thresholds_t tmp;
    if (out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    if (vram_total_mib == 0ULL) {
        return K2G_ERR_INVALID_CONFIG;
    }
    if (vram_total_mib <= K2G_SMALL_VRAM_CAP_MIB) {
        tmp.yellow_mib = K2G_VRAM_SMALL_YELLOW_MIB;
        tmp.orange_mib = K2G_VRAM_SMALL_ORANGE_MIB;
        tmp.red_mib = K2G_VRAM_SMALL_RED_MIB;
    } else {
        tmp.yellow_mib = K2G_VRAM_LARGE_YELLOW_MIB;
        tmp.orange_mib = K2G_VRAM_LARGE_ORANGE_MIB;
        tmp.red_mib = K2G_VRAM_LARGE_RED_MIB;
    }
    *out = tmp;
    return K2G_OK;
}

k2g_status_t k2g_thresholds_for_ram(uint64_t ram_total_mib, k2g_free_thresholds_t *out) {
    k2g_free_thresholds_t tmp;
    if (out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    if (ram_total_mib == 0ULL) {
        return K2G_ERR_INVALID_CONFIG;
    }
    if (ram_total_mib >= K2G_BIG_RAM_THRESHOLD_MIB) {
        tmp.yellow_mib = K2G_RAM_BIG_YELLOW_MIB;
        tmp.orange_mib = K2G_RAM_BIG_ORANGE_MIB;
        tmp.red_mib = K2G_RAM_BIG_RED_MIB;
    } else {
        tmp.yellow_mib = K2G_RAM_STD_YELLOW_MIB;
        tmp.orange_mib = K2G_RAM_STD_ORANGE_MIB;
        tmp.red_mib = K2G_RAM_STD_RED_MIB;
    }
    *out = tmp;
    return K2G_OK;
}

k2g_status_t k2g_commit_thresholds_default(k2g_commit_thresholds_t *out) {
    k2g_commit_thresholds_t tmp;
    if (out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    tmp.free_mib.yellow_mib = K2G_COMMIT_YELLOW_FREE_MIB;
    tmp.free_mib.orange_mib = K2G_COMMIT_ORANGE_FREE_MIB;
    tmp.free_mib.red_mib = K2G_COMMIT_RED_FREE_MIB;
    tmp.ratio_yellow_permille = K2G_COMMIT_YELLOW_PERMILLE;
    tmp.ratio_orange_permille = K2G_COMMIT_ORANGE_PERMILLE;
    tmp.ratio_red_permille = K2G_COMMIT_RED_PERMILLE;
    *out = tmp;
    return K2G_OK;
}

k2g_status_t k2g_config_default_for_card(uint64_t vram_total_mib,
                                         uint64_t ram_total_mib,
                                         bool is_windows,
                                         k2g_config_t *out) {
    k2g_config_t tmp;
    k2g_status_t st;
    if (out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    st = k2g_thresholds_for_vram(vram_total_mib, &tmp.vram_thr);
    if (st != K2G_OK) {
        return st;
    }
    st = k2g_thresholds_for_ram(ram_total_mib, &tmp.ram_thr);
    if (st != K2G_OK) {
        return st;
    }
    st = k2g_commit_thresholds_default(&tmp.commit_thr);
    if (st != K2G_OK) {
        return st;
    }
    tmp.poll_ms = K2G_DEFAULT_POLL_MS;
    tmp.recovery_clean_polls = K2G_DEFAULT_RECOVERY_CLEAN_POLLS;
    tmp.min_guaranteed_ctx = K2G_DEFAULT_MIN_GUARANTEED_CTX;
    tmp.vram_total_mib = vram_total_mib;
    tmp.ram_total_mib = ram_total_mib;
    tmp.is_windows = is_windows;
    tmp.enabled = true;
    tmp.shadow_only = false;
    *out = tmp;
    return K2G_OK;
}

k2g_status_t k2g_validate_config(const k2g_config_t *cfg) {
    k2g_status_t st;
    if (cfg == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    if (cfg->poll_ms == 0u || cfg->poll_ms > K2G_MAX_POLL_MS) {
        return K2G_ERR_INVALID_CONFIG;
    }
    if (cfg->recovery_clean_polls == 0u) {
        return K2G_ERR_INVALID_CONFIG;
    }
    if (cfg->min_guaranteed_ctx == 0u) {
        return K2G_ERR_INVALID_CONFIG;
    }
    if (cfg->vram_total_mib == 0ULL || cfg->ram_total_mib == 0ULL) {
        return K2G_ERR_INVALID_CONFIG;
    }
    st = k2g_validate_free_thresholds(&cfg->vram_thr);
    if (st != K2G_OK) {
        return st;
    }
    st = k2g_validate_free_thresholds(&cfg->ram_thr);
    if (st != K2G_OK) {
        return st;
    }
    st = k2g_validate_commit_thresholds(&cfg->commit_thr);
    if (st != K2G_OK) {
        return st;
    }
    /* Thresholds must not exceed physical card/RAM totals. */
    if (cfg->vram_thr.yellow_mib >= cfg->vram_total_mib ||
        cfg->ram_thr.yellow_mib >= cfg->ram_total_mib) {
        return K2G_ERR_INVALID_CONFIG;
    }
    return K2G_OK;
}

k2g_status_t k2g_classify_vram(const k2g_free_thresholds_t *thr,
                               const k2g_sample_t *sample,
                               k2g_axis_vote_t *out) {
    k2g_status_t st;
    k2g_axis_vote_t tmp;
    bool have_source = false;
    uint64_t free_mib = UINT64_MAX;
    uint64_t max_deficit = 0ULL;

    if (thr == NULL || sample == NULL || out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    st = k2g_validate_free_thresholds(thr);
    if (st != K2G_OK) {
        return st;
    }
    if (sample->is_igpu_or_wsl2) {
        *out = k2g_make_absent_vote(K2G_REASON_IGPU_OR_WSL2);
        return K2G_OK;
    }
    if (sample->has_vram_total && sample->has_vram_free &&
        sample->vram_total_mib > 0ULL &&
        sample->vram_free_mib > sample->vram_total_mib) {
        return K2G_ERR_INVALID_SAMPLE;
    }
    if (sample->has_vram_free) {
        have_source = true;
        if (sample->vram_free_mib < free_mib) {
            free_mib = sample->vram_free_mib;
        }
    }
    if (sample->has_dxgi_budget && sample->has_dxgi_usage) {
        uint64_t dxgi_free = 0ULL;
        uint64_t dxgi_deficit = 0ULL;
        have_source = true;
        if (sample->dxgi_usage_mib <= sample->dxgi_budget_mib) {
            dxgi_free = sample->dxgi_budget_mib - sample->dxgi_usage_mib;
        } else {
            dxgi_free = 0ULL;
            dxgi_deficit = sample->dxgi_usage_mib - sample->dxgi_budget_mib;
        }
        if (dxgi_free < free_mib) {
            free_mib = dxgi_free;
        }
        if (dxgi_deficit > max_deficit) {
            max_deficit = dxgi_deficit;
        }
    }
    if (sample->has_ledger_budget && sample->has_ledger_committed) {
        uint64_t ledger_free = 0ULL;
        uint64_t ledger_deficit = 0ULL;
        have_source = true;
        if (sample->ledger_committed_mib <= sample->ledger_budget_mib) {
            ledger_free = sample->ledger_budget_mib - sample->ledger_committed_mib;
        } else {
            ledger_free = 0ULL;
            ledger_deficit = sample->ledger_committed_mib - sample->ledger_budget_mib;
        }
        if (ledger_free < free_mib) {
            free_mib = ledger_free;
        }
        if (ledger_deficit > max_deficit) {
            max_deficit = ledger_deficit;
        }
    }
    if (!have_source) {
        *out = k2g_make_absent_vote(K2G_REASON_VRAM_MISSING);
        return K2G_OK;
    }

    tmp.status = K2G_AXIS_VOTED;
    tmp.level = (max_deficit > 0ULL) ? K2G_PRESSURE_RED : k2g_level_from_free(thr, free_mib);
    tmp.reason = K2G_REASON_NONE;
    tmp.free_mib = free_mib;
    tmp.deficit_mib = max_deficit;
    *out = tmp;
    return K2G_OK;
}

k2g_status_t k2g_classify_ram(const k2g_free_thresholds_t *thr,
                              const k2g_sample_t *sample,
                              k2g_axis_vote_t *out) {
    k2g_status_t st;
    k2g_axis_vote_t tmp;

    if (thr == NULL || sample == NULL || out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    st = k2g_validate_free_thresholds(thr);
    if (st != K2G_OK) {
        return st;
    }
    if (!sample->has_ram_avail) {
        *out = k2g_make_absent_vote(K2G_REASON_RAM_MISSING);
        return K2G_OK;
    }
    if (sample->has_ram_total && sample->ram_total_mib > 0ULL &&
        sample->ram_avail_mib > sample->ram_total_mib) {
        return K2G_ERR_INVALID_SAMPLE;
    }

    tmp.status = K2G_AXIS_VOTED;
    tmp.level = k2g_level_from_free(thr, sample->ram_avail_mib);
    tmp.reason = K2G_REASON_NONE;
    tmp.free_mib = sample->ram_avail_mib;
    tmp.deficit_mib = 0ULL;
    *out = tmp;
    return K2G_OK;
}

k2g_status_t k2g_classify_commit(const k2g_commit_thresholds_t *thr,
                                 const k2g_sample_t *sample,
                                 k2g_axis_vote_t *out) {
    k2g_status_t st;
    k2g_axis_vote_t tmp;
    uint64_t free_c = 0ULL;
    uint64_t deficit = 0ULL;
    k2g_pressure_t lvl_free;
    k2g_pressure_t lvl_ratio;

    if (thr == NULL || sample == NULL || out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    st = k2g_validate_commit_thresholds(thr);
    if (st != K2G_OK) {
        return st;
    }
    if (!sample->is_windows) {
        *out = k2g_make_absent_vote(K2G_REASON_NON_WINDOWS);
        return K2G_OK;
    }
    if (!sample->has_commit_limit || !sample->has_commit_total ||
        sample->commit_limit_mib == 0ULL) {
        *out = k2g_make_absent_vote(K2G_REASON_COMMIT_MISSING);
        return K2G_OK;
    }

    if (sample->commit_total_mib <= sample->commit_limit_mib) {
        free_c = sample->commit_limit_mib - sample->commit_total_mib;
        deficit = 0ULL;
    } else {
        free_c = 0ULL;
        deficit = sample->commit_total_mib - sample->commit_limit_mib;
    }

    lvl_free = (deficit > 0ULL) ? K2G_PRESSURE_RED : k2g_level_from_free(&thr->free_mib, free_c);
    if (deficit > 0ULL ||
        k2g_ratio_ge_permille(sample->commit_total_mib,
                              sample->commit_limit_mib,
                              thr->ratio_red_permille)) {
        lvl_ratio = K2G_PRESSURE_RED;
    } else if (k2g_ratio_ge_permille(sample->commit_total_mib,
                                     sample->commit_limit_mib,
                                     thr->ratio_orange_permille)) {
        lvl_ratio = K2G_PRESSURE_ORANGE;
    } else if (k2g_ratio_ge_permille(sample->commit_total_mib,
                                     sample->commit_limit_mib,
                                     thr->ratio_yellow_permille)) {
        lvl_ratio = K2G_PRESSURE_YELLOW;
    } else {
        lvl_ratio = K2G_PRESSURE_GREEN;
    }

    tmp.status = K2G_AXIS_VOTED;
    tmp.level = k2g_max_pressure(lvl_free, lvl_ratio);
    tmp.reason = sample->has_pdh_gpu_commit
        ? K2G_REASON_NONE
        : K2G_REASON_PDH_MISSING_PERFINFO_USED;
    tmp.free_mib = free_c;
    tmp.deficit_mib = deficit;
    *out = tmp;
    return K2G_OK;
}

k2g_status_t k2g_governor_init(k2g_governor_t *gov, const k2g_config_t *cfg) {
    k2g_status_t st;
    if (gov == NULL || cfg == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    st = k2g_validate_config(cfg);
    if (st != K2G_OK) {
        return st;
    }
    k2g_zero_governor(gov);
    gov->cfg = *cfg;
    gov->initialized = true;
    return K2G_OK;
}

k2g_status_t k2g_governor_step(k2g_governor_t *gov,
                               const k2g_sample_t *sample,
                               k2g_step_result_t *out) {
    k2g_axis_vote_t votes[K2G_AXIS_COUNT];
    k2g_status_t st;
    k2g_step_result_t res;
    k2g_pressure_t raw = K2G_PRESSURE_GREEN;
    k2g_pressure_t prev_overall;
    k2g_pressure_t new_overall = K2G_PRESSURE_GREEN;
    uint32_t voting_axes = 0u;
    uint32_t active_axes = 0u;
    uint32_t actions = K2G_ACT_NONE;
    uint32_t min_streak = UINT32_MAX;
    size_t i;

    if (gov == NULL || sample == NULL || out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    if (!gov->initialized) {
        return K2G_ERR_INVALID_CONFIG;
    }

    st = k2g_classify_vram(&gov->cfg.vram_thr, sample, &votes[K2G_AXIS_VRAM]);
    if (st != K2G_OK) {
        return st;
    }
    st = k2g_classify_ram(&gov->cfg.ram_thr, sample, &votes[K2G_AXIS_RAM]);
    if (st != K2G_OK) {
        return st;
    }
    st = k2g_classify_commit(&gov->cfg.commit_thr, sample, &votes[K2G_AXIS_COMMIT]);
    if (st != K2G_OK) {
        return st;
    }

    for (i = 0u; i < (size_t)K2G_AXIS_COUNT; ++i) {
        if (votes[i].status == K2G_AXIS_VOTED) {
            raw = k2g_max_pressure(raw, votes[i].level);
            voting_axes++;
        }
    }

    prev_overall = gov->current_state;
    gov->total_polls = k2g_sat_inc(gov->total_polls);
    gov->last_voting_axes = voting_axes;

    res.raw_state = raw;
    res.voting_axes = voting_axes;
    res.poll_ms = gov->cfg.poll_ms;
    res.vram_vote = votes[K2G_AXIS_VRAM];
    res.ram_vote = votes[K2G_AXIS_RAM];
    res.commit_vote = votes[K2G_AXIS_COMMIT];

    if (!gov->cfg.enabled) {
        for (i = 0u; i < (size_t)K2G_AXIS_COUNT; ++i) {
            gov->axes[i].current = K2G_PRESSURE_GREEN;
            gov->axes[i].clean_streak = 0u;
            gov->axes[i].last_vote = votes[i];
        }
        gov->current_state = K2G_PRESSURE_GREEN;
        gov->clean_streak = 0u;
        gov->active_axes = 0u;

        res.state = K2G_PRESSURE_GREEN;
        res.telemetry_status = (voting_axes == 0u) ? K2G_TELEMETRY_ABSENT : K2G_AXIS_VOTED;
        res.active_axes = 0u;
        res.actions = K2G_ACT_NONE;
        res.clean_streak = 0u;
        res.escalations = gov->escalations;
        res.recoveries = gov->recoveries;
        *out = res;
        return K2G_OK;
    }

    if (voting_axes == 0u) {
        /*
         * All telemetry axes abstained (e.g., WSL2 / iGPU / stripped container):
         * preserve current state without escalating or issuing false eviction actions.
         */
        for (i = 0u; i < (size_t)K2G_AXIS_COUNT; ++i) {
            votes[i].reason = (votes[i].reason == K2G_REASON_NONE)
                ? K2G_REASON_ALL_AXES_ABSTAINED
                : votes[i].reason;
            gov->axes[i].last_vote = votes[i];
        }
        gov->abstained_polls = k2g_sat_inc(gov->abstained_polls);
        res.vram_vote = votes[K2G_AXIS_VRAM];
        res.ram_vote = votes[K2G_AXIS_RAM];
        res.commit_vote = votes[K2G_AXIS_COMMIT];
        res.state = gov->current_state;
        res.raw_state = K2G_PRESSURE_GREEN;
        res.telemetry_status = K2G_TELEMETRY_ABSENT;
        res.active_axes = gov->active_axes;
        res.actions = K2G_ACT_NONE;
        res.clean_streak = gov->clean_streak;
        res.escalations = gov->escalations;
        res.recoveries = gov->recoveries;
        *out = res;
        return K2G_OK;
    }

    /* Per-axis asymmetric hysteresis: instant escalation, dwell-guarded 1-step decay. */
    for (i = 0u; i < (size_t)K2G_AXIS_COUNT; ++i) {
        gov->axes[i].last_vote = votes[i];
        if (votes[i].status == K2G_TELEMETRY_ABSENT) {
            /* Abstained axis does not escalate or claim recovery; skip emitting actions from it. */
            if (gov->axes[i].current > new_overall) {
                new_overall = gov->axes[i].current;
            }
            continue;
        }
        if (votes[i].level > gov->axes[i].current) {
            gov->axes[i].current = votes[i].level;
            gov->axes[i].clean_streak = 0u;
        } else if (votes[i].level < gov->axes[i].current) {
            gov->axes[i].clean_streak = (gov->axes[i].clean_streak < UINT32_MAX)
                ? (gov->axes[i].clean_streak + 1u)
                : UINT32_MAX;
            if (gov->axes[i].clean_streak >= gov->cfg.recovery_clean_polls) {
                gov->axes[i].current = (k2g_pressure_t)((int)gov->axes[i].current - 1);
                gov->axes[i].clean_streak = 0u;
            }
        } else {
            gov->axes[i].clean_streak = 0u;
        }
        if (gov->axes[i].current > new_overall) {
            new_overall = gov->axes[i].current;
        }
        actions |= k2g_axis_actions((k2g_axis_id_t)i, gov->axes[i].current);
    }

    if (new_overall > K2G_PRESSURE_GREEN) {
        for (i = 0u; i < (size_t)K2G_AXIS_COUNT; ++i) {
            if (gov->axes[i].current == new_overall) {
                active_axes |= (1u << (unsigned int)i);
                if (gov->axes[i].clean_streak < min_streak) {
                    min_streak = gov->axes[i].clean_streak;
                }
            }
        }
    }
    if (min_streak == UINT32_MAX) {
        min_streak = 0u;
    }

    if (new_overall > prev_overall) {
        gov->escalations = k2g_sat_inc(gov->escalations);
    } else if (new_overall < prev_overall) {
        gov->recoveries = k2g_sat_inc(gov->recoveries);
    }

    gov->current_state = new_overall;
    gov->clean_streak = min_streak;
    gov->active_axes = active_axes;

    res.state = new_overall;
    res.telemetry_status = K2G_AXIS_VOTED;
    res.active_axes = active_axes;
    res.actions = actions;
    res.clean_streak = min_streak;
    res.escalations = gov->escalations;
    res.recoveries = gov->recoveries;
    *out = res;
    return K2G_OK;
}

/* Computes prefix-first shedding needed to fit within max_retained (no uint64_t additions). */
static void k2g_plan_axis_shed(uint64_t max_retained,
                               uint64_t prefix_mib,
                               uint64_t pools_mib,
                               uint64_t *out_shed_prefix,
                               uint64_t *out_shed_pools) {
    if (pools_mib <= max_retained) {
        uint64_t prefix_cap = max_retained - pools_mib;
        *out_shed_prefix = (prefix_mib > prefix_cap) ? (prefix_mib - prefix_cap) : 0ULL;
        *out_shed_pools = 0ULL;
    } else {
        /* Prefix cache alone is insufficient: shed all prefix first, then trim pools. */
        *out_shed_prefix = prefix_mib;
        *out_shed_pools = pools_mib - max_retained;
    }
}

k2g_status_t k2g_governor_plan_admission(k2g_governor_t *gov,
                                         const k2g_admit_request_t *req,
                                         k2g_admit_plan_t *out) {
    k2g_admit_plan_t plan;
    k2g_pressure_t st;
    k2g_pressure_t vram_st;
    k2g_pressure_t host_st;
    uint64_t hard_vram_res;
    uint64_t usable_vram;
    uint64_t base_plus_req_vram;
    uint64_t max_retained_vram;
    uint64_t shed_pref_vram = 0ULL;
    uint64_t shed_pool_vram = 0ULL;
    uint64_t shed_pref_host = 0ULL;
    uint64_t shed_pool_host = 0ULL;
    uint64_t proj_free_vram;
    uint64_t proj_free_host = 0ULL;
    bool pressure_needed_shed = false;

    if (gov == NULL || req == NULL || out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    if (!gov->initialized) {
        return K2G_ERR_INVALID_CONFIG;
    }
    if (req->vram_ceiling_mib == 0ULL) {
        return K2G_ERR_INVALID_CONFIG;
    }
    if (req->req_vram_mib > UINT64_MAX - req->base_vram_used_mib) {
        return K2G_ERR_OVERFLOW;
    }
    if (req->req_host_mib > UINT64_MAX - req->base_host_used_mib) {
        return K2G_ERR_OVERFLOW;
    }

    st = gov->current_state;
    vram_st = gov->axes[K2G_AXIS_VRAM].current;
    host_st = k2g_max_pressure(gov->axes[K2G_AXIS_RAM].current,
                               gov->axes[K2G_AXIS_COMMIT].current);

    plan.decision = K2G_ADMIT_NORMAL;
    plan.state_at_check = st;
    plan.admitted_ctx = req->requested_ctx;
    plan.ctx_clamped = false;
    plan.shed_prefix_first = false;
    plan.shed_prefix_vram_mib = 0ULL;
    plan.shed_pools_vram_mib = 0ULL;
    plan.shed_prefix_host_mib = 0ULL;
    plan.shed_pools_host_mib = 0ULL;
    plan.unload_idle_mmproj = false;
    plan.pause_ple_and_prefetch = false;
    plan.deadlock_prevented = false;
    plan.projected_free_vram_mib = 0ULL;
    plan.projected_free_host_mib = 0ULL;

    if (!gov->cfg.enabled || gov->cfg.shadow_only) {
        *out = plan;
        return K2G_OK;
    }

    hard_vram_res = gov->cfg.vram_thr.red_mib;
    if (req->vram_ceiling_mib < hard_vram_res) {
        return K2G_ADMIT_REJECT_TOO_LARGE;
    }
    usable_vram = req->vram_ceiling_mib - hard_vram_res;
    base_plus_req_vram = req->base_vram_used_mib + req->req_vram_mib;

    if (req->running_requests > 0u) {
        if (st == K2G_PRESSURE_GREEN || st == K2G_PRESSURE_YELLOW) {
            bool vram_queued = false;
            if (st == K2G_PRESSURE_YELLOW) {
                plan.pause_ple_and_prefetch = true;
            }
            if (base_plus_req_vram > usable_vram) {
                plan.decision = K2G_ADMIT_QUEUE_CONCURRENCY;
                vram_queued = true;
            } else {
                uint64_t mr = usable_vram - base_plus_req_vram;
                if (req->reclaimable_pools_vram_mib > mr ||
                    req->reclaimable_prefix_vram_mib > mr - req->reclaimable_pools_vram_mib) {
                    plan.decision = K2G_ADMIT_QUEUE_CONCURRENCY;
                    vram_queued = true;
                } else {
                    plan.decision = (st == K2G_PRESSURE_YELLOW)
                                        ? K2G_ADMIT_NO_PREFETCH
                                        : K2G_ADMIT_NORMAL;
                    plan.projected_free_vram_mib =
                        (req->vram_ceiling_mib - base_plus_req_vram) -
                        req->reclaimable_prefix_vram_mib -
                        req->reclaimable_pools_vram_mib;
                }
            }
            if (!vram_queued && req->host_ceiling_mib > 0ULL) {
                uint64_t hard_host_res = gov->cfg.ram_thr.red_mib;
                uint64_t base_plus_req_host = req->base_host_used_mib + req->req_host_mib;
                if (req->host_ceiling_mib < hard_host_res) {
                    plan.decision = K2G_ADMIT_QUEUE_CONCURRENCY;
                } else {
                    uint64_t usable_host = req->host_ceiling_mib - hard_host_res;
                    if (base_plus_req_host > usable_host) {
                        plan.decision = K2G_ADMIT_QUEUE_CONCURRENCY;
                    } else {
                        uint64_t mr_host = usable_host - base_plus_req_host;
                        if (req->reclaimable_pools_host_mib > mr_host ||
                            req->reclaimable_prefix_host_mib > mr_host - req->reclaimable_pools_host_mib) {
                            plan.decision = K2G_ADMIT_QUEUE_CONCURRENCY;
                        } else {
                            plan.projected_free_host_mib =
                                (req->host_ceiling_mib - base_plus_req_host) -
                                req->reclaimable_prefix_host_mib -
                                req->reclaimable_pools_host_mib;
                        }
                    }
                }
            }
            *out = plan;
            return K2G_OK;
        }
        plan.decision = K2G_ADMIT_QUEUE_CONCURRENCY;
        plan.pause_ple_and_prefetch = true;
        *out = plan;
        return K2G_OK;
    }

    /*
     * Deadlock-free running == 0 idle-admission invariant:
     * Fail closed with K2G_ADMIT_REJECT_TOO_LARGE ONLY if request #1 alone
     * exceeds physical ceiling minus hard reserve (leaving *out untouched).
     */
    if (base_plus_req_vram > usable_vram) {
        return K2G_ADMIT_REJECT_TOO_LARGE;
    }
    max_retained_vram = usable_vram - base_plus_req_vram;

    k2g_plan_axis_shed(max_retained_vram,
                       req->reclaimable_prefix_vram_mib,
                       req->reclaimable_pools_vram_mib,
                       &shed_pref_vram,
                       &shed_pool_vram);

    if (req->host_ceiling_mib > 0ULL) {
        uint64_t hard_host_res = gov->cfg.ram_thr.red_mib;
        uint64_t usable_host;
        uint64_t base_plus_req_host = req->base_host_used_mib + req->req_host_mib;
        uint64_t max_retained_host;
        if (req->host_ceiling_mib < hard_host_res) {
            return K2G_ADMIT_REJECT_TOO_LARGE;
        }
        usable_host = req->host_ceiling_mib - hard_host_res;
        if (base_plus_req_host > usable_host) {
            return K2G_ADMIT_REJECT_TOO_LARGE;
        }
        max_retained_host = usable_host - base_plus_req_host;
        k2g_plan_axis_shed(max_retained_host,
                           req->reclaimable_prefix_host_mib,
                           req->reclaimable_pools_host_mib,
                           &shed_pref_host,
                           &shed_pool_host);
    }

    if (shed_pref_vram > 0ULL || shed_pool_vram > 0ULL ||
        shed_pref_host > 0ULL || shed_pool_host > 0ULL) {
        pressure_needed_shed = true;
    }

    /* Apply pressure-tier proactive shedding while keeping prefix-first ordering. */
    if (vram_st >= K2G_PRESSURE_ORANGE) {
        uint64_t lru_trim = req->reclaimable_pools_vram_mib / 4ULL;
        if (vram_st == K2G_PRESSURE_RED) {
            shed_pref_vram = req->reclaimable_prefix_vram_mib;
            if (!req->request_needs_vision && req->reclaimable_pools_vram_mib > 0ULL) {
                plan.unload_idle_mmproj = true;
            }
        } else if (req->reclaimable_prefix_vram_mib > shed_pref_vram) {
            shed_pref_vram = req->reclaimable_prefix_vram_mib;
        }
        if (lru_trim > shed_pool_vram) {
            shed_pool_vram = lru_trim;
        }
    }
    if (host_st >= K2G_PRESSURE_ORANGE) {
        if (host_st == K2G_PRESSURE_RED) {
            shed_pref_host = req->reclaimable_prefix_host_mib;
        } else if (req->reclaimable_prefix_host_mib > shed_pref_host) {
            shed_pref_host = req->reclaimable_prefix_host_mib;
        }
    }

    plan.shed_prefix_vram_mib = shed_pref_vram;
    plan.shed_pools_vram_mib = shed_pool_vram;
    plan.shed_prefix_host_mib = shed_pref_host;
    plan.shed_pools_host_mib = shed_pool_host;
    plan.shed_prefix_first = (shed_pref_vram > 0ULL || shed_pref_host > 0ULL);

    proj_free_vram = (req->vram_ceiling_mib - base_plus_req_vram) -
                     (req->reclaimable_prefix_vram_mib - shed_pref_vram) -
                     (req->reclaimable_pools_vram_mib - shed_pool_vram);
    plan.projected_free_vram_mib = proj_free_vram;

    if (req->host_ceiling_mib > 0ULL) {
        uint64_t base_plus_req_host = req->base_host_used_mib + req->req_host_mib;
        proj_free_host = (req->host_ceiling_mib - base_plus_req_host) -
                         (req->reclaimable_prefix_host_mib - shed_pref_host) -
                         (req->reclaimable_pools_host_mib - shed_pool_host);
        plan.projected_free_host_mib = proj_free_host;
    }

    if (st == K2G_PRESSURE_RED) {
        plan.pause_ple_and_prefetch = true;
        plan.decision = K2G_ADMIT_SINGLE_CLAMPED_CTX;
        if (req->requested_ctx > gov->cfg.min_guaranteed_ctx) {
            plan.admitted_ctx = gov->cfg.min_guaranteed_ctx;
            plan.ctx_clamped = true;
        }
        plan.deadlock_prevented = true;
    } else if (st == K2G_PRESSURE_ORANGE) {
        plan.pause_ple_and_prefetch = true;
        plan.decision = K2G_ADMIT_NO_PREFETCH;
        plan.deadlock_prevented = true;
    } else if (st == K2G_PRESSURE_YELLOW) {
        plan.pause_ple_and_prefetch = true;
        plan.decision = pressure_needed_shed ? K2G_ADMIT_SINGLE_AFTER_SHED : K2G_ADMIT_NO_PREFETCH;
        plan.deadlock_prevented = pressure_needed_shed;
    } else {
        plan.decision = pressure_needed_shed ? K2G_ADMIT_SINGLE_AFTER_SHED : K2G_ADMIT_NORMAL;
        plan.deadlock_prevented = pressure_needed_shed;
    }

    if (plan.deadlock_prevented) {
        gov->deadlocks_prevented_total = k2g_sat_inc(gov->deadlocks_prevented_total);
    }

    *out = plan;
    return K2G_OK;
}

k2g_status_t k2g_predict_wddm_commit_mib(uint64_t vram_mib,
                                         uint64_t vmm_reserved_va_mib,
                                         uint64_t hpc_budget_mib,
                                         uint64_t intercept_mib,
                                         uint64_t *out_mib) {
    uint64_t sum;
    uint64_t prod;
    uint64_t scaled;
    uint64_t total;

    if (out_mib == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    if (vmm_reserved_va_mib > UINT64_MAX - vram_mib) {
        return K2G_ERR_OVERFLOW;
    }
    sum = vram_mib + vmm_reserved_va_mib;

    if (sum > UINT64_MAX / K2G_WDDM_SCALE_NUM) {
        return K2G_ERR_OVERFLOW;
    }
    prod = sum * K2G_WDDM_SCALE_NUM;

    if (prod > UINT64_MAX - (K2G_WDDM_SCALE_DEN - 1ULL)) {
        return K2G_ERR_OVERFLOW;
    }
    scaled = (prod + (K2G_WDDM_SCALE_DEN - 1ULL)) / K2G_WDDM_SCALE_DEN;

    if (hpc_budget_mib > UINT64_MAX - scaled) {
        return K2G_ERR_OVERFLOW;
    }
    total = scaled + hpc_budget_mib;

    if (intercept_mib > UINT64_MAX - total) {
        return K2G_ERR_OVERFLOW;
    }
    *out_mib = total + intercept_mib;
    return K2G_OK;
}

k2g_status_t k2g_compute_host_pin_budget_mib(uint64_t ram_total_mib,
                                             uint64_t missing_expert_mib,
                                             uint64_t *out_reserve_mib,
                                             uint64_t *out_max_budget_mib,
                                             uint64_t *out_clamped_mib,
                                             bool *out_capped_4g) {
    uint64_t pct_prod;
    uint64_t pct_reserve;
    uint64_t reserve;
    uint64_t max_budget = 0ULL;
    uint64_t clamped;
    bool capped_4g;

    if (out_reserve_mib == NULL || out_max_budget_mib == NULL ||
        out_clamped_mib == NULL || out_capped_4g == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    if (ram_total_mib == 0ULL) {
        return K2G_ERR_INVALID_CONFIG;
    }
    if (ram_total_mib > UINT64_MAX / K2G_HOST_PIN_RESERVE_PERMILLE) {
        return K2G_ERR_OVERFLOW;
    }
    pct_prod = ram_total_mib * K2G_HOST_PIN_RESERVE_PERMILLE;
    if (pct_prod > UINT64_MAX - 999ULL) {
        return K2G_ERR_OVERFLOW;
    }
    pct_reserve = (pct_prod + 999ULL) / 1000ULL;
    reserve = (pct_reserve > K2G_HOST_PIN_RESERVE_FLOOR_MIB)
        ? pct_reserve
        : K2G_HOST_PIN_RESERVE_FLOOR_MIB;

    if (ram_total_mib > reserve) {
        uint64_t avail = ram_total_mib - reserve;
        /* Match spec §2.2: floor(ram_gb - HostPinReserve_GiB). */
        max_budget = (avail / K2G_MIB_PER_GIB) * K2G_MIB_PER_GIB;
    }
    /* Explicit <= 4 GiB cap guard on <= 16 GiB RAM machines. */
    if (ram_total_mib <= K2G_SMALL_VRAM_CAP_MIB && max_budget > K2G_HOST_PIN_CAP_16G_MIB) {
        max_budget = K2G_HOST_PIN_CAP_16G_MIB;
    }

    capped_4g = (ram_total_mib <= K2G_SMALL_VRAM_CAP_MIB &&
                 missing_expert_mib > K2G_HOST_PIN_CAP_16G_MIB);
    clamped = (missing_expert_mib < max_budget) ? missing_expert_mib : max_budget;

    *out_reserve_mib = reserve;
    *out_max_budget_mib = max_budget;
    *out_clamped_mib = clamped;
    *out_capped_4g = capped_4g;
    return K2G_OK;
}

k2g_status_t k2g_evaluate_win11_commit(const k2g_wddm_commit_input_t *in,
                                       k2g_wddm_commit_report_t *out) {
    k2g_wddm_commit_report_t rep;
    k2g_status_t st;
    uint64_t predicted = 0ULL;
    uint64_t reserve = 0ULL;
    uint64_t max_budget = 0ULL;
    uint64_t clamped = 0ULL;
    bool capped_4g = false;
    uint32_t warnings = K2G_WARN_NONE;

    if (in == NULL || out == NULL) {
        return K2G_ERR_NULL_ARG;
    }
    st = k2g_predict_wddm_commit_mib(in->vram_mib,
                                     in->vmm_reserved_va_mib,
                                     in->hpc_budget_mib,
                                     in->intercept_mib,
                                     &predicted);
    if (st != K2G_OK) {
        return st;
    }

    rep.predicted_commit_mib = predicted;
    if (predicted <= UINT64_MAX - K2G_WIN11_PF_DOUBLE_STEP_MIB) {
        rep.predicted_plus_pf_step_mib = predicted + K2G_WIN11_PF_DOUBLE_STEP_MIB;
        rep.pf_step_overflow = false;
    } else {
        rep.predicted_plus_pf_step_mib = UINT64_MAX;
        rep.pf_step_overflow = true;
        warnings |= K2G_WARN_PAGEFILE_AUTOGROW;
    }

    if (in->ram_total_mib > 0ULL) {
        st = k2g_compute_host_pin_budget_mib(in->ram_total_mib,
                                             in->missing_expert_mib,
                                             &reserve,
                                             &max_budget,
                                             &clamped,
                                             &capped_4g);
        if (st != K2G_OK) {
            return st;
        }
        if (capped_4g) {
            warnings |= K2G_WARN_HOST_PIN_CAPPED_4G;
        }
        if (in->missing_expert_mib > max_budget) {
            warnings |= K2G_WARN_HOST_PIN_CLAMPED;
        }

        /* Win11 system-managed pagefile.sys auto-grow warn rule (Dell T2 Round-6). */
        if (rep.pf_step_overflow ||
            rep.predicted_plus_pf_step_mib > in->ram_total_mib ||
            k2g_ratio_ge_permille(predicted, in->ram_total_mib, K2G_WIN11_RAM_WARN_PERMILLE) ||
            (in->ram_total_mib <= K2G_SMALL_VRAM_CAP_MIB &&
             (in->vram_offloaded_mib > 0ULL ||
              in->vmm_reserved_va_mib >= K2G_WIN11_VMM_RESERVE_WARN_MIB))) {
            warnings |= K2G_WARN_PAGEFILE_AUTOGROW;
        }

        if (in->ram_total_mib <= K2G_SMALL_VRAM_CAP_MIB &&
            in->ring_mode == 0u &&
            in->effective_ctx >= 32768u) {
            warnings |= K2G_WARN_RING0_COMMIT_PENALTY;
        }
    }

    if (in->commit_limit_mib > 0ULL) {
        if (rep.pf_step_overflow || rep.predicted_plus_pf_step_mib > in->commit_limit_mib) {
            warnings |= K2G_WARN_COMMIT_LIMIT_EXCEEDED_WITH_STEP;
        }
    }

    rep.host_pin_reserve_mib = reserve;
    rep.host_pin_max_budget_mib = max_budget;
    rep.host_pin_clamped_budget_mib = clamped;
    rep.warnings = warnings;
    *out = rep;
    return K2G_OK;
}

const char *k2g_status_str(k2g_status_t status) {
    switch (status) {
        case K2G_OK:                     return "K2G_OK";
        case K2G_ERR_NULL_ARG:           return "K2G_ERR_NULL_ARG";
        case K2G_ERR_INVALID_CONFIG:     return "K2G_ERR_INVALID_CONFIG";
        case K2G_ERR_INVALID_SAMPLE:     return "K2G_ERR_INVALID_SAMPLE";
        case K2G_ERR_OVERFLOW:           return "K2G_ERR_OVERFLOW";
        case K2G_ADMIT_REJECT_TOO_LARGE: return "K2G_ADMIT_REJECT_TOO_LARGE";
        default:                         return "K2G_STATUS_UNKNOWN";
    }
}

const char *k2g_pressure_str(k2g_pressure_t level) {
    switch (level) {
        case K2G_PRESSURE_GREEN:  return "GREEN";
        case K2G_PRESSURE_YELLOW: return "YELLOW";
        case K2G_PRESSURE_ORANGE: return "ORANGE";
        case K2G_PRESSURE_RED:    return "RED";
        default:                  return "UNKNOWN";
    }
}

const char *k2g_decision_str(k2g_admission_decision_t decision) {
    switch (decision) {
        case K2G_ADMIT_NORMAL:             return "ADMIT_NORMAL";
        case K2G_ADMIT_NO_PREFETCH:        return "ADMIT_NO_PREFETCH";
        case K2G_ADMIT_QUEUE_CONCURRENCY:  return "QUEUE_CONCURRENCY";
        case K2G_ADMIT_SINGLE_CLAMPED_CTX: return "ADMIT_SINGLE_CLAMPED_CTX";
        case K2G_ADMIT_SINGLE_AFTER_SHED:  return "ADMIT_SINGLE_AFTER_SHED";
        default:                           return "UNKNOWN";
    }
}
