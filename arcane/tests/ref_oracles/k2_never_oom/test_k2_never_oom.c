/*
 * test_k2_never_oom.c — Verification suite for K2 Never-OOM Governor & Win11 Commit Oracle
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Links -lm ONLY in this test binary to cross-check exact integer math against FP64 ceil().
 */

#include "k2_never_oom.h"

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t g_tests_run = 0ULL;
static uint64_t g_assertions = 0ULL;
static uint64_t g_failures = 0ULL;

#define CHECK(expr)                                                                 \
    do {                                                                            \
        g_assertions++;                                                             \
        if (!(expr)) {                                                              \
            g_failures++;                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
        }                                                                           \
    } while (0)

#define RUN_TEST(fn)                                                                \
    do {                                                                            \
        g_tests_run++;                                                              \
        fn();                                                                       \
    } while (0)

static k2g_sample_t make_healthy_sample(uint64_t vram_total,
                                        uint64_t vram_free,
                                        uint64_t ram_total,
                                        uint64_t ram_avail,
                                        bool is_windows) {
    k2g_sample_t s;
    memset(&s, 0, sizeof(s));
    s.has_vram_total = true;
    s.vram_total_mib = vram_total;
    s.has_vram_free = true;
    s.vram_free_mib = vram_free;
    s.has_ram_total = true;
    s.ram_total_mib = ram_total;
    s.has_ram_avail = true;
    s.ram_avail_mib = ram_avail;
    s.is_windows = is_windows;
    if (is_windows) {
        s.has_commit_limit = true;
        s.commit_limit_mib = ram_total + 8192ULL;
        s.has_commit_total = true;
        s.commit_total_mib = ram_total / 2ULL;
        s.has_pdh_gpu_commit = true;
        s.pdh_gpu_commit_mib = 1024ULL;
    }
    return s;
}

static void test_config_and_fail_closed_validation(void) {
    k2g_config_t cfg;
    k2g_config_t sentinel;
    k2g_governor_t gov;
    k2g_step_result_t res;
    k2g_sample_t bad;
    k2g_free_thresholds_t thr;
    k2g_commit_thresholds_t cthr;

    /* NULL checks */
    CHECK(k2g_config_default_for_card(12288ULL, 16384ULL, false, NULL) == K2G_ERR_NULL_ARG);
    CHECK(k2g_thresholds_for_vram(12288ULL, NULL) == K2G_ERR_NULL_ARG);
    CHECK(k2g_thresholds_for_ram(16384ULL, NULL) == K2G_ERR_NULL_ARG);
    CHECK(k2g_commit_thresholds_default(NULL) == K2G_ERR_NULL_ARG);
    CHECK(k2g_validate_config(NULL) == K2G_ERR_NULL_ARG);
    CHECK(k2g_governor_init(NULL, &cfg) == K2G_ERR_NULL_ARG);

    /* Uninitialized sentinel preserved on failed config builder */
    memset(&sentinel, 0xA5, sizeof(sentinel));
    cfg = sentinel;
    CHECK(k2g_config_default_for_card(0ULL, 16384ULL, false, &cfg) == K2G_ERR_INVALID_CONFIG);
    CHECK(memcmp(&cfg, &sentinel, sizeof(cfg)) == 0);
    CHECK(k2g_config_default_for_card(12288ULL, 0ULL, false, &cfg) == K2G_ERR_INVALID_CONFIG);
    CHECK(memcmp(&cfg, &sentinel, sizeof(cfg)) == 0);

    /* Default calibrated card thresholds */
    CHECK(k2g_thresholds_for_vram(12288ULL, &thr) == K2G_OK);
    CHECK(thr.yellow_mib == 640ULL && thr.orange_mib == 384ULL && thr.red_mib == 192ULL);
    CHECK(k2g_thresholds_for_vram(16384ULL, &thr) == K2G_OK);
    CHECK(thr.yellow_mib == 640ULL && thr.orange_mib == 384ULL && thr.red_mib == 192ULL);
    CHECK(k2g_thresholds_for_vram(24576ULL, &thr) == K2G_OK);
    CHECK(thr.yellow_mib == 1536ULL && thr.orange_mib == 1024ULL && thr.red_mib == 512ULL);
    CHECK(k2g_thresholds_for_vram(32768ULL, &thr) == K2G_OK);
    CHECK(thr.yellow_mib == 1536ULL && thr.orange_mib == 1024ULL && thr.red_mib == 512ULL);

    /* Default RAM thresholds */
    CHECK(k2g_thresholds_for_ram(16384ULL, &thr) == K2G_OK);
    CHECK(thr.yellow_mib == 4096ULL && thr.orange_mib == 2560ULL && thr.red_mib == 1536ULL);
    CHECK(k2g_thresholds_for_ram(65536ULL, &thr) == K2G_OK);
    CHECK(thr.yellow_mib == 5120ULL && thr.orange_mib == 3584ULL && thr.red_mib == 2048ULL);

    /* Default commit thresholds */
    CHECK(k2g_commit_thresholds_default(&cthr) == K2G_OK);
    CHECK(cthr.free_mib.yellow_mib == 4608ULL &&
          cthr.free_mib.orange_mib == 3072ULL &&
          cthr.free_mib.red_mib == 1536ULL);
    CHECK(cthr.ratio_yellow_permille == 820u &&
          cthr.ratio_orange_permille == 900u &&
          cthr.ratio_red_permille == 950u);

    /* Invalid config rejections (non-monotonic, zero dwell, bad poll_ms, >= total) */
    CHECK(k2g_config_default_for_card(12288ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(cfg.poll_ms == 250u && cfg.recovery_clean_polls == 4u);
    CHECK(k2g_validate_config(&cfg) == K2G_OK);

    cfg.poll_ms = 0u;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);
    cfg.poll_ms = 60001u;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);
    cfg.poll_ms = 250u;

    cfg.recovery_clean_polls = 0u;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);
    cfg.recovery_clean_polls = 4u;

    cfg.min_guaranteed_ctx = 0u;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);
    cfg.min_guaranteed_ctx = 4096u;

    cfg.vram_thr.red_mib = 0ULL;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);
    cfg.vram_thr.red_mib = 384ULL;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);
    cfg.vram_thr.red_mib = 192ULL;
    cfg.vram_thr.yellow_mib = 12288ULL;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);
    cfg.vram_thr.yellow_mib = 640ULL;

    cfg.commit_thr.ratio_red_permille = 1001u;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);
    cfg.commit_thr.ratio_red_permille = 950u;
    cfg.commit_thr.ratio_orange_permille = 820u;
    CHECK(k2g_validate_config(&cfg) == K2G_ERR_INVALID_CONFIG);

    /* Invalid sample leaves output sentinel untouched */
    CHECK(k2g_config_default_for_card(12288ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    memset(&res, 0x5A, sizeof(res));
    bad = make_healthy_sample(12288ULL, 12289ULL, 32768ULL, 16384ULL, false);
    CHECK(k2g_governor_step(&gov, &bad, &res) == K2G_ERR_INVALID_SAMPLE);
    {
        k2g_step_result_t check_s;
        memset(&check_s, 0x5A, sizeof(check_s));
        CHECK(memcmp(&res, &check_s, sizeof(res)) == 0);
    }
    bad = make_healthy_sample(12288ULL, 4096ULL, 32768ULL, 32769ULL, false);
    CHECK(k2g_governor_step(&gov, &bad, &res) == K2G_ERR_INVALID_SAMPLE);
}

static void test_thresholds_across_12_16_24_32_gib_profiles(void) {
    const struct {
        uint64_t vram_mib;
        uint64_t yellow;
        uint64_t orange;
        uint64_t red;
    } profiles[] = {
        { 12288ULL,  640ULL,  384ULL, 192ULL }, /* B580 12 GiB */
        { 16384ULL,  640ULL,  384ULL, 192ULL }, /* B50 / A770 16 GiB */
        { 24576ULL, 1536ULL, 1024ULL, 512ULL }, /* B60 24 GiB */
        { 32768ULL, 1536ULL, 1024ULL, 512ULL }  /* B70 32 GiB */
    };
    size_t i;

    for (i = 0u; i < sizeof(profiles) / sizeof(profiles[0]); ++i) {
        k2g_config_t cfg;
        k2g_governor_t gov;
        k2g_sample_t s;
        k2g_step_result_t r;

        CHECK(k2g_config_default_for_card(profiles[i].vram_mib, 32768ULL, false, &cfg) == K2G_OK);
        CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);

        /* Exact boundary: free == yellow -> GREEN */
        s = make_healthy_sample(profiles[i].vram_mib, profiles[i].yellow, 32768ULL, 16384ULL, false);
        CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
        CHECK(r.state == K2G_PRESSURE_GREEN);

        /* 1 MiB below yellow -> instant YELLOW */
        s.vram_free_mib = profiles[i].yellow - 1ULL;
        CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
        CHECK(r.state == K2G_PRESSURE_YELLOW);
        CHECK(r.active_axes == K2G_AXIS_BIT_VRAM);

        /* 1 MiB below orange -> instant ORANGE */
        s.vram_free_mib = profiles[i].orange - 1ULL;
        CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
        CHECK(r.state == K2G_PRESSURE_ORANGE);

        /* 1 MiB below red -> instant RED */
        s.vram_free_mib = profiles[i].red - 1ULL;
        CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
        CHECK(r.state == K2G_PRESSURE_RED);
        CHECK(r.escalations == 3ULL);

        /* Full dwell-guarded unwind: RED -> ORANGE (4) -> YELLOW (8) -> GREEN (12). */
        s.vram_free_mib = profiles[i].yellow + 500ULL;
        {
            uint32_t tick;
            for (tick = 1u; tick <= 12u; ++tick) {
                CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
                if (tick < 4u) {
                    CHECK(r.state == K2G_PRESSURE_RED);
                    CHECK(r.clean_streak == tick);
                } else if (tick < 8u) {
                    CHECK(r.state == K2G_PRESSURE_ORANGE);
                    CHECK(r.clean_streak == tick - 4u);
                } else if (tick < 12u) {
                    CHECK(r.state == K2G_PRESSURE_YELLOW);
                    CHECK(r.clean_streak == tick - 8u);
                } else {
                    CHECK(r.state == K2G_PRESSURE_GREEN);
                    CHECK(r.clean_streak == 0u);
                }
            }
        }
        CHECK(r.recoveries == 3ULL);
    }
}

static void test_sawtooth_40_ticks_zero_flapping(void) {
    k2g_config_t cfg;
    k2g_governor_t gov;
    k2g_sample_t s;
    k2g_step_result_t r;
    uint32_t tick;
    uint64_t transitions = 0ULL;
    k2g_pressure_t prev = K2G_PRESSURE_GREEN;

    CHECK(k2g_config_default_for_card(12288ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);

    /*
     * 40-tick sawtooth oscillating across the 640 MiB YELLOW boundary with at most
     * 3 clean polls between dips (639, 640, 641, 642, 639, ...):
     * Must escalate ONCE at tick 0 and NEVER flap back to GREEN across all 40 ticks.
     */
    for (tick = 0u; tick < 40u; ++tick) {
        uint64_t phase = (uint64_t)(tick % 4u);
        uint64_t free_vram = (phase == 0u) ? 639ULL : (640ULL + phase);
        s = make_healthy_sample(12288ULL, free_vram, 32768ULL, 16384ULL, false);
        CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
        CHECK(r.state == K2G_PRESSURE_YELLOW);
        if (r.state != prev) {
            transitions++;
            prev = r.state;
        }
    }
    CHECK(transitions == 1ULL);
    CHECK(gov.escalations == 1ULL);
    CHECK(gov.recoveries == 0ULL);

    /* Second 40-tick sawtooth across ORANGE (384 MiB) boundary with alternating ticks. */
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    prev = K2G_PRESSURE_GREEN;
    transitions = 0ULL;
    for (tick = 0u; tick < 40u; ++tick) {
        uint64_t free_vram = (tick % 2u == 0u) ? 383ULL : 385ULL;
        s = make_healthy_sample(12288ULL, free_vram, 32768ULL, 16384ULL, false);
        CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
        CHECK(r.state == K2G_PRESSURE_ORANGE);
        if (r.state != prev) {
            transitions++;
            prev = r.state;
        }
    }
    CHECK(transitions == 1ULL);
    CHECK(gov.escalations == 1ULL);
    CHECK(gov.recoveries == 0ULL);

    /* Direct RED jump from GREEN + 3 clean ticks then RED spike stays RED (streak resets). */
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(12288ULL, 100ULL, 32768ULL, 16384ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.state == K2G_PRESSURE_RED);
    s.vram_free_mib = 5000ULL;
    for (tick = 0u; tick < 3u; ++tick) {
        CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
        CHECK(r.state == K2G_PRESSURE_RED);
    }
    s.vram_free_mib = 180ULL;
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.state == K2G_PRESSURE_RED);
    CHECK(r.clean_streak == 0u);
}

static void test_split_axis_independence(void) {
    k2g_config_t cfg;
    k2g_governor_t gov;
    k2g_sample_t s;
    k2g_step_result_t r;

    /* Case A: VRAM healthy + RAM RED -> overall RED, host-axis actions ONLY (no VRAM eviction). */
    CHECK(k2g_config_default_for_card(32768ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(32768ULL, 12000ULL, 32768ULL, 1024ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.telemetry_status == K2G_AXIS_VOTED);
    CHECK(r.voting_axes == 2u);
    CHECK(r.vram_vote.level == K2G_PRESSURE_GREEN);
    CHECK(r.ram_vote.level == K2G_PRESSURE_RED);
    CHECK(r.commit_vote.status == K2G_TELEMETRY_ABSENT);
    CHECK(r.state == K2G_PRESSURE_RED);
    CHECK(r.active_axes == K2G_AXIS_BIT_RAM);
    CHECK((r.actions & K2G_ACT_HOST_SHED_ALL_RECLAIMABLE) != 0u);
    CHECK((r.actions & K2G_ACT_HOST_DROP_PREFIX_CACHE) != 0u);
    CHECK((r.actions & K2G_ACT_THROTTLE_NEW_CONCURRENCY) != 0u);
    CHECK((r.actions & K2G_ACT_MASK_VRAM_AXIS) == 0u);
    CHECK((r.actions & K2G_ACT_MASK_COMMIT_AXIS) == 0u);

    /* Case B: RAM healthy + VRAM ORANGE -> overall ORANGE, VRAM-axis actions ONLY (no host drop). */
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(32768ULL, 900ULL, 32768ULL, 16000ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.vram_vote.level == K2G_PRESSURE_ORANGE);
    CHECK(r.ram_vote.level == K2G_PRESSURE_GREEN);
    CHECK(r.state == K2G_PRESSURE_ORANGE);
    CHECK(r.active_axes == K2G_AXIS_BIT_VRAM);
    CHECK((r.actions & K2G_ACT_VRAM_EVICT_COLD_PREFIX_L1) != 0u);
    CHECK((r.actions & K2G_ACT_VRAM_SHRINK_MOE_LRU_25) != 0u);
    CHECK((r.actions & K2G_ACT_VRAM_SHED_ALL_PREFIX) == 0u);
    CHECK((r.actions & K2G_ACT_MASK_HOST_AXIS) == 0u);

    /* Case C: Win11 Commit ratio >= 0.90 (ORANGE) while VRAM & RAM look healthy. */
    CHECK(k2g_config_default_for_card(16384ULL, 15872ULL, true, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(16384ULL, 6000ULL, 15872ULL, 8000ULL, true);
    s.commit_limit_mib = 40000ULL;
    s.commit_total_mib = 36000ULL; /* exact 0.90 ratio -> ORANGE even though free = 4000 >= 3072 */
    s.has_pdh_gpu_commit = false;  /* PDH absent falls back to GetPerformanceInfo */
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.voting_axes == 3u);
    CHECK(r.commit_vote.status == K2G_AXIS_VOTED);
    CHECK(r.commit_vote.reason == K2G_REASON_PDH_MISSING_PERFINFO_USED);
    CHECK(r.commit_vote.level == K2G_PRESSURE_ORANGE);
    CHECK(r.state == K2G_PRESSURE_ORANGE);
    CHECK(r.active_axes == K2G_AXIS_BIT_COMMIT);
    CHECK((r.actions & K2G_ACT_COMMIT_TRIM_VMM_VA) != 0u);
    CHECK((r.actions & K2G_ACT_COMMIT_WARN_PAGEFILE_GROWTH) != 0u);
    CHECK((r.actions & K2G_ACT_MASK_VRAM_AXIS) == 0u);

    /* Case D: DXGI budget shrink & compute-runtime#1047 cumulative ledger guard catch overcommit. */
    s = make_healthy_sample(12288ULL, 5000ULL, 32768ULL, 16000ULL, false);
    s.has_dxgi_budget = true;
    s.dxgi_budget_mib = 8000ULL;
    s.has_dxgi_usage = true;
    s.dxgi_usage_mib = 8250ULL; /* over budget by 250 MiB */
    CHECK(k2g_config_default_for_card(12288ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.vram_vote.level == K2G_PRESSURE_RED);
    CHECK(r.vram_vote.free_mib == 0ULL);
    CHECK(r.vram_vote.deficit_mib == 250ULL);

    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(12288ULL, 8000ULL, 32768ULL, 16000ULL, false);
    s.has_ledger_budget = true;
    s.ledger_budget_mib = 12000ULL;
    s.has_ledger_committed = true;
    s.ledger_committed_mib = 11700ULL; /* only 300 MiB left -> ORANGE even though driver says 8000 */
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.vram_vote.level == K2G_PRESSURE_ORANGE);
    CHECK(r.vram_vote.free_mib == 300ULL);
}

static void test_telemetry_absent_abstain(void) {
    k2g_config_t cfg;
    k2g_governor_t gov;
    k2g_sample_t s;
    k2g_step_result_t r;

    CHECK(k2g_config_default_for_card(16384ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);

    /* WSL2 / iGPU: even if driver reports bogus 10 MiB free VRAM, abstain cleanly. */
    memset(&s, 0, sizeof(s));
    s.is_igpu_or_wsl2 = true;
    s.has_vram_free = true;
    s.vram_free_mib = 10ULL;
    s.has_ram_avail = true;
    s.ram_avail_mib = 16000ULL;
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.vram_vote.status == K2G_TELEMETRY_ABSENT);
    CHECK(r.vram_vote.reason == K2G_REASON_IGPU_OR_WSL2);
    CHECK(r.ram_vote.status == K2G_AXIS_VOTED);
    CHECK(r.state == K2G_PRESSURE_GREEN);
    CHECK(r.actions == K2G_ACT_NONE);

    /* ALL counters missing (stripped container / WSL2 / no commit): safe abstain, zero RED eviction. */
    memset(&s, 0, sizeof(s));
    s.is_igpu_or_wsl2 = true;
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.telemetry_status == K2G_TELEMETRY_ABSENT);
    CHECK(r.voting_axes == 0u);
    CHECK(r.state == K2G_PRESSURE_GREEN);
    CHECK(r.actions == K2G_ACT_NONE);
    CHECK(gov.abstained_polls == 1ULL);

    /* Windows with commit_limit_mib == 0 abstains cleanly without div-by-zero. */
    memset(&s, 0, sizeof(s));
    s.is_windows = true;
    s.has_commit_limit = true;
    s.commit_limit_mib = 0ULL;
    s.has_commit_total = true;
    s.commit_total_mib = 1234ULL;
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.telemetry_status == K2G_TELEMETRY_ABSENT);
    CHECK(r.commit_vote.status == K2G_TELEMETRY_ABSENT);
    CHECK(r.commit_vote.reason == K2G_REASON_COMMIT_MISSING);
    CHECK(r.actions == K2G_ACT_NONE);
}

static void test_deadlock_free_idle_admission(void) {
    k2g_config_t cfg;
    k2g_governor_t gov;
    k2g_sample_t s;
    k2g_step_result_t sr;
    k2g_admit_request_t req;
    k2g_admit_plan_t plan;
    k2g_admit_plan_t sentinel;

    CHECK(k2g_config_default_for_card(12288ULL, 16384ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);

    /* Case 1: GREEN state, but stale prefix cache blocks req #1 -> shed prefix FIRST, leave pools intact. */
    memset(&req, 0, sizeof(req));
    req.running_requests = 0u;
    req.requested_ctx = 4096u;
    req.vram_ceiling_mib = 12288ULL;          /* hard reserve = 192 -> usable = 12096 */
    req.base_vram_used_mib = 8000ULL;
    req.reclaimable_prefix_vram_mib = 2000ULL;
    req.reclaimable_pools_vram_mib = 1000ULL;
    req.req_vram_mib = 2096ULL;               /* base+req = 10096, max_retained = 2000, excess = 1000 */
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_SINGLE_AFTER_SHED);
    CHECK(plan.shed_prefix_first == true);
    CHECK(plan.shed_prefix_vram_mib == 1000ULL);
    CHECK(plan.shed_pools_vram_mib == 0ULL);
    CHECK(plan.deadlock_prevented == true);
    CHECK(plan.projected_free_vram_mib == 192ULL);

    /* Case 2: Prefix alone insufficient -> shed ALL prefix first, then remainder from pools. */
    req.reclaimable_prefix_vram_mib = 600ULL;
    req.reclaimable_pools_vram_mib = 2400ULL; /* max_retained = 2000 -> shed 600 prefix + 400 pools */
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_SINGLE_AFTER_SHED);
    CHECK(plan.shed_prefix_vram_mib == 600ULL);
    CHECK(plan.shed_pools_vram_mib == 400ULL);
    CHECK(plan.projected_free_vram_mib == 192ULL);

    /* Case 3: Drive governor to RED. running > 0 queues; running == 0 sheds & ALWAYS admits req #1! */
    s = make_healthy_sample(12288ULL, 100ULL, 16384ULL, 8000ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &sr) == K2G_OK);
    CHECK(sr.state == K2G_PRESSURE_RED);

    req.running_requests = 2u;
    req.requested_ctx = 32768u;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_QUEUE_CONCURRENCY);

    req.running_requests = 0u;
    req.request_needs_vision = false;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_SINGLE_CLAMPED_CTX);
    CHECK(plan.ctx_clamped == true);
    CHECK(plan.admitted_ctx == 4096u);
    CHECK(plan.shed_prefix_vram_mib == 600ULL);
    CHECK(plan.shed_pools_vram_mib == 600ULL); /* 2400 / 4 = 600 >= 400 */
    CHECK(plan.unload_idle_mmproj == true);
    CHECK(plan.deadlock_prevented == true);
    CHECK(gov.deadlocks_prevented_total == 3ULL);

    /* Case 4: Oversized req #1 alone exceeds physical ceiling - hard reserve -> K2G_ADMIT_REJECT_TOO_LARGE, sentinel untouched! */
    memset(&sentinel, 0xCC, sizeof(sentinel));
    plan = sentinel;
    req.req_vram_mib = 4097ULL; /* 8000 + 4097 = 12097 > 12288 - 192 (12096) */
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_ADMIT_REJECT_TOO_LARGE);
    CHECK(memcmp(&plan, &sentinel, sizeof(plan)) == 0);
    CHECK(gov.deadlocks_prevented_total == 3ULL); /* unchanged on rejection */

    /* Case 5: Host ceiling exceeded by req #1 alone also fails closed cleanly leaving sentinel untouched. */
    req.req_vram_mib = 1000ULL;
    req.host_ceiling_mib = 16384ULL;          /* hard host reserve = 1536 -> usable = 14848 */
    req.base_host_used_mib = 10000ULL;
    req.req_host_mib = 4849ULL;               /* 14849 > 14848 */
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_ADMIT_REJECT_TOO_LARGE);
    CHECK(memcmp(&plan, &sentinel, sizeof(plan)) == 0);

    /* Case 6: Exact fit at ceiling - hard reserve (base + req == usable) succeeds! */
    req.req_host_mib = 4848ULL;
    req.reclaimable_prefix_host_mib = 512ULL;
    req.reclaimable_pools_host_mib = 256ULL;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.shed_prefix_host_mib == 512ULL);
    CHECK(plan.shed_pools_host_mib == 256ULL);
    CHECK(plan.projected_free_host_mib == 1536ULL);

    /* Case 7: Overflow in base + req leaves sentinel untouched. */
    plan = sentinel;
    req.req_vram_mib = UINT64_MAX;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_ERR_OVERFLOW);
    CHECK(memcmp(&plan, &sentinel, sizeof(plan)) == 0);
}

static void test_running_admission_yellow_and_host_ceilings(void) {
    k2g_config_t cfg;
    k2g_governor_t gov;
    k2g_sample_t s;
    k2g_step_result_t sr;
    k2g_admit_request_t req;
    k2g_admit_plan_t plan;

    /* 32 GiB VRAM: red reserve = 512 -> usable_vram(32768) = 32256.
     * 32 GiB RAM: red reserve = 1536 -> usable_host(32768) = 31232. */
    CHECK(k2g_config_default_for_card(32768ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(32768ULL, 1400ULL, 32768ULL, 16000ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &sr) == K2G_OK);
    CHECK(sr.state == K2G_PRESSURE_YELLOW);

    memset(&req, 0, sizeof(req));
    req.running_requests = 2u;
    req.requested_ctx = 8192u;
    req.vram_ceiling_mib = 32768ULL;
    req.base_vram_used_mib = 20000ULL;
    req.req_vram_mib = 2000ULL;
    req.host_ceiling_mib = 32768ULL;
    req.base_host_used_mib = 8000ULL;
    req.req_host_mib = 2000ULL;

    /* 1. YELLOW + running > 0 + VRAM ceiling overflow -> QUEUE + pause. */
    req.base_vram_used_mib = 31000ULL; /* 31000 + 2000 = 33000 > 32256 */
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_QUEUE_CONCURRENCY);
    CHECK(plan.pause_ple_and_prefetch == true);

    /* 1b. YELLOW + reclaimable pools exceeding mr -> QUEUE + pause. */
    req.base_vram_used_mib = 30000ULL; /* base+req = 32000, mr = 256 */
    req.reclaimable_pools_vram_mib = 300ULL;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_QUEUE_CONCURRENCY);
    CHECK(plan.pause_ple_and_prefetch == true);
    req.reclaimable_pools_vram_mib = 0ULL;

    /* 2. YELLOW + VRAM fits (and host fits) -> NO_PREFETCH + pause + projected free. */
    req.base_vram_used_mib = 20000ULL;
    req.reclaimable_prefix_vram_mib = 512ULL;
    req.reclaimable_pools_vram_mib = 256ULL;
    req.reclaimable_prefix_host_mib = 512ULL;
    req.reclaimable_pools_host_mib = 256ULL;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_NO_PREFETCH);
    CHECK(plan.pause_ple_and_prefetch == true);
    CHECK(plan.projected_free_vram_mib > 0ULL);
    CHECK(plan.projected_free_vram_mib == 10000ULL); /* (32768 - 22000) - 512 - 256 */
    CHECK(plan.projected_free_host_mib == 22000ULL); /* (32768 - 10000) - 512 - 256 */

    /* 3. GREEN + running > 0 + host ceiling overflow -> QUEUE. */
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    req.host_ceiling_mib = 16384ULL; /* usable_host = 16384 - 1536 = 14848 */
    req.base_host_used_mib = 14000ULL;
    req.req_host_mib = 1000ULL;      /* 14000 + 1000 = 15000 > 14848 */
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_QUEUE_CONCURRENCY);

    /* 3b. GREEN + host fits -> NORMAL and projected_free_host_mib populated. */
    req.base_host_used_mib = 12000ULL; /* 13000 <= 14848 */
    req.reclaimable_prefix_host_mib = 1000ULL;
    req.reclaimable_pools_host_mib = 500ULL;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_NORMAL);
    CHECK(plan.projected_free_host_mib == 1884ULL); /* (16384 - 13000) - 1000 - 500 */

    /* 4. YELLOW + host ceiling overflow -> QUEUE + pause. */
    s = make_healthy_sample(32768ULL, 1400ULL, 32768ULL, 16000ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &sr) == K2G_OK);
    CHECK(sr.state == K2G_PRESSURE_YELLOW);
    req.base_host_used_mib = 14000ULL;
    req.req_host_mib = 1000ULL;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_QUEUE_CONCURRENCY);
    CHECK(plan.pause_ple_and_prefetch == true);

    /* 4b. YELLOW + host_ceiling_mib below hard host reserve -> QUEUE + pause. */
    req.host_ceiling_mib = 1024ULL; /* < hard_host_res (1536) */
    req.base_host_used_mib = 100ULL;
    req.req_host_mib = 100ULL;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_QUEUE_CONCURRENCY);
    CHECK(plan.pause_ple_and_prefetch == true);
}

static void test_win11_commit_formula_and_host_pin_budget(void) {
    uint64_t out = 0ULL;
    uint64_t sum;
    uint64_t reserve = 0ULL;
    uint64_t max_budget = 0ULL;
    uint64_t clamped = 0ULL;
    bool capped_4g = false;
    k2g_wddm_commit_input_t in;
    k2g_wddm_commit_report_t rep;
    k2g_wddm_commit_report_t sentinel;

    /* Dell T2 Round-6 exact check from spec_b70_doctor_and_never_oom.md line 1594. */
    CHECK(k2g_predict_wddm_commit_mib(11736ULL, 2048ULL, 0ULL, 1000ULL, &out) == K2G_OK);
    CHECK(out == 14936ULL);

    /* Non-zero HPC term + vmm_va. */
    CHECK(k2g_predict_wddm_commit_mib(11736ULL, 2048ULL, 1024ULL, 1000ULL, &out) == K2G_OK);
    CHECK(out == 15960ULL);

    /* Exact integer parity vs IEEE-754 FP64 ceil(1.011 * sum) across 0..200000 MiB. */
    for (sum = 0ULL; sum <= 200000ULL; ++sum) {
        uint64_t got = 0ULL;
        uint64_t fp_expected = (uint64_t)ceil(1.011 * (double)sum) + 1000ULL;
        k2g_status_t st = k2g_predict_wddm_commit_mib(sum, 0ULL, 0ULL, 1000ULL, &got);
        if (st != K2G_OK || got != fp_expected) {
            CHECK(st == K2G_OK);
            CHECK(got == fp_expected);
            break;
        }
    }
    g_assertions++; /* Summary assertion for exhaustive 0..200000 parity loop. */

    /* Extra high-magnitude edge values up to 1 TiB. */
    {
        const uint64_t edges[] = {
            0ULL, 1ULL, 999ULL, 1000ULL, 1001ULL, 8192ULL, 12288ULL,
            16384ULL, 24576ULL, 32768ULL, 65536ULL, 262144ULL, 1048576ULL
        };
        size_t i;
        for (i = 0u; i < sizeof(edges) / sizeof(edges[0]); ++i) {
            uint64_t got = 0ULL;
            uint64_t fp_expected = (uint64_t)ceil(1.011 * (double)edges[i]) + 512ULL + 1000ULL;
            CHECK(k2g_predict_wddm_commit_mib(edges[i], 0ULL, 512ULL, 1000ULL, &got) == K2G_OK);
            CHECK(got == fp_expected);
        }
    }

    /* UINT64_MAX overflow rejections leave caller output sentinel untouched. */
    out = 0xDEADBEEFCAFEBABEULL;
    CHECK(k2g_predict_wddm_commit_mib(UINT64_MAX, 1ULL, 0ULL, 1000ULL, &out) == K2G_ERR_OVERFLOW);
    CHECK(out == 0xDEADBEEFCAFEBABEULL);
    CHECK(k2g_predict_wddm_commit_mib((UINT64_MAX / 1011ULL) + 1ULL, 0ULL, 0ULL, 0ULL, &out) == K2G_ERR_OVERFLOW);
    CHECK(out == 0xDEADBEEFCAFEBABEULL);
    CHECK(k2g_predict_wddm_commit_mib(0ULL, 0ULL, UINT64_MAX, 1ULL, &out) == K2G_ERR_OVERFLOW);
    CHECK(out == 0xDEADBEEFCAFEBABEULL);
    CHECK(k2g_predict_wddm_commit_mib(0ULL, 0ULL, 10ULL, UINT64_MAX - 5ULL, &out) == K2G_ERR_OVERFLOW);
    CHECK(out == 0xDEADBEEFCAFEBABEULL);

    /* HostPinBudget <= 4096 MiB on 16 GiB RAM, and 3072 MiB (3 GiB) on 15.5 GiB Win11 Home. */
    CHECK(k2g_compute_host_pin_budget_mib(16384ULL, 8192ULL, &reserve, &max_budget, &clamped, &capped_4g) == K2G_OK);
    CHECK(reserve == 12288ULL && max_budget == 4096ULL && clamped == 4096ULL && capped_4g == true);

    CHECK(k2g_compute_host_pin_budget_mib(15872ULL, 8192ULL, &reserve, &max_budget, &clamped, &capped_4g) == K2G_OK);
    CHECK(reserve == 12288ULL && max_budget == 3072ULL && clamped == 3072ULL && capped_4g == true);

    CHECK(k2g_compute_host_pin_budget_mib(12288ULL, 2048ULL, &reserve, &max_budget, &clamped, &capped_4g) == K2G_OK);
    CHECK(reserve == 12288ULL && max_budget == 0ULL && clamped == 0ULL && capped_4g == false);

    CHECK(k2g_compute_host_pin_budget_mib(32768ULL, 30000ULL, &reserve, &max_budget, &clamped, &capped_4g) == K2G_OK);
    CHECK(reserve == 12288ULL && max_budget == 20480ULL && clamped == 20480ULL && capped_4g == false);

    CHECK(k2g_compute_host_pin_budget_mib(65536ULL, 60000ULL, &reserve, &max_budget, &clamped, &capped_4g) == K2G_OK);
    CHECK(reserve == 14418ULL && max_budget == 50176ULL && clamped == 50176ULL && capped_4g == false);

    /* Full Win11 commit report: PF auto-grow warn + 4 GiB pin cap + ring=0 penalty. */
    memset(&in, 0, sizeof(in));
    in.vram_mib = 11736ULL;
    in.vmm_reserved_va_mib = 2048ULL;
    in.hpc_budget_mib = 0ULL;
    in.intercept_mib = K2G_WDDM_DEFAULT_INTERCEPT_MIB;
    in.ram_total_mib = 15872ULL;
    in.commit_limit_mib = 16500ULL;
    in.missing_expert_mib = 6144ULL;
    in.ring_mode = 0u;
    in.effective_ctx = 32768u;
    CHECK(k2g_evaluate_win11_commit(&in, &rep) == K2G_OK);
    CHECK(rep.predicted_commit_mib == 14936ULL);
    CHECK(rep.predicted_plus_pf_step_mib == 17022ULL);
    CHECK(rep.pf_step_overflow == false);
    CHECK(rep.host_pin_max_budget_mib == 3072ULL);
    CHECK(rep.host_pin_clamped_budget_mib == 3072ULL);
    CHECK((rep.warnings & K2G_WARN_PAGEFILE_AUTOGROW) != 0u);
    CHECK((rep.warnings & K2G_WARN_COMMIT_LIMIT_EXCEEDED_WITH_STEP) != 0u);
    CHECK((rep.warnings & K2G_WARN_HOST_PIN_CAPPED_4G) != 0u);
    CHECK((rep.warnings & K2G_WARN_HOST_PIN_CLAMPED) != 0u);
    CHECK((rep.warnings & K2G_WARN_RING0_COMMIT_PENALTY) != 0u);

    /* Overflow in evaluate leaves sentinel untouched. */
    memset(&sentinel, 0x33, sizeof(sentinel));
    rep = sentinel;
    in.vram_mib = UINT64_MAX;
    CHECK(k2g_evaluate_win11_commit(&in, &rep) == K2G_ERR_OVERFLOW);
    CHECK(memcmp(&rep, &sentinel, sizeof(rep)) == 0);
}

static void test_disabled_shadow_and_string_helpers(void) {
    k2g_config_t cfg;
    k2g_governor_t gov;
    k2g_sample_t s;
    k2g_step_result_t r;
    k2g_admit_request_t req;
    k2g_admit_plan_t plan;

    CHECK(k2g_config_default_for_card(12288ULL, 16384ULL, false, &cfg) == K2G_OK);
    cfg.shadow_only = true;
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(12288ULL, 100ULL, 16384ULL, 1000ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.state == K2G_PRESSURE_RED); /* shadow still reports state */
    memset(&req, 0, sizeof(req));
    req.running_requests = 4u;
    req.vram_ceiling_mib = 12288ULL;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_NORMAL); /* shadow does not block */

    cfg.shadow_only = false;
    cfg.enabled = false;
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.state == K2G_PRESSURE_GREEN);
    CHECK(r.actions == K2G_ACT_NONE);

    CHECK(strcmp(k2g_status_str(K2G_ADMIT_REJECT_TOO_LARGE), "K2G_ADMIT_REJECT_TOO_LARGE") == 0);
    CHECK(strcmp(k2g_pressure_str(K2G_PRESSURE_RED), "RED") == 0);
    CHECK(strcmp(k2g_decision_str(K2G_ADMIT_SINGLE_CLAMPED_CTX), "ADMIT_SINGLE_CLAMPED_CTX") == 0);
}

static void test_additional_edge_cases(void) {
    k2g_config_t cfg;
    k2g_governor_t gov;
    k2g_sample_t s;
    k2g_step_result_t r;
    k2g_commit_thresholds_t cthr;
    k2g_axis_vote_t v;
    k2g_admit_request_t req;
    k2g_admit_plan_t plan;
    k2g_wddm_commit_input_t in;
    k2g_wddm_commit_report_t rep;
    uint64_t reserve = 0x1111ULL, max_b = 0x2222ULL, clamped = 0x3333ULL;
    bool capped = true;
    uint32_t t;

    /* 1. Per-axis independent dwell & mid-RED telemetry abstain (holds state, zero actions). */
    CHECK(k2g_config_default_for_card(12288ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(12288ULL, 100ULL, 32768ULL, 16000ULL, false); /* VRAM RED */
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.state == K2G_PRESSURE_RED && r.active_axes == K2G_AXIS_BIT_VRAM);

    /* VRAM clean for 2 ticks (streak 2), RAM spikes RED at tick 3 (streak 0 on RAM). */
    s.vram_free_mib = 6000ULL;
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.state == K2G_PRESSURE_RED && r.clean_streak == 2u);
    s.ram_avail_mib = 1000ULL;
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.state == K2G_PRESSURE_RED && r.active_axes == (K2G_AXIS_BIT_VRAM | K2G_AXIS_BIT_RAM));
    CHECK(r.clean_streak == 0u); /* min streak across VRAM(3) and RAM(0) */

    /* All telemetry vanishes mid-RED: abstain preserves state and emits K2G_ACT_NONE. */
    memset(&s, 0, sizeof(s));
    s.is_igpu_or_wsl2 = true;
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.telemetry_status == K2G_TELEMETRY_ABSENT);
    CHECK(r.state == K2G_PRESSURE_RED);
    CHECK(r.actions == K2G_ACT_NONE);

    /* VRAM recovers to ORANGE on next clean poll, but RAM still holds overall RED for 3 more ticks. */
    s = make_healthy_sample(12288ULL, 6000ULL, 32768ULL, 16000ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK); /* VRAM streak 4->ORANGE; RAM streak 1->RED */
    CHECK(r.state == K2G_PRESSURE_RED && r.active_axes == K2G_AXIS_BIT_RAM);
    for (t = 2u; t <= 3u; ++t) {
        CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
        CHECK(r.state == K2G_PRESSURE_RED && r.clean_streak == t);
    }
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK); /* RAM streak 4->ORANGE */
    CHECK(r.state == K2G_PRESSURE_ORANGE);

    /* 2. Commit exact permille boundaries & huge uint64 overflow-free ratio compare. */
    CHECK(k2g_commit_thresholds_default(&cthr) == K2G_OK);
    memset(&s, 0, sizeof(s));
    s.is_windows = true;
    s.has_commit_limit = true;
    s.has_commit_total = true;
    s.commit_limit_mib = 100000ULL;

    s.commit_total_mib = 81999ULL;
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_GREEN);
    s.commit_total_mib = 82000ULL;
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_YELLOW);
    s.commit_total_mib = 89999ULL;
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_YELLOW);
    s.commit_total_mib = 90000ULL;
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_ORANGE);
    s.commit_total_mib = 94999ULL;
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_ORANGE);
    s.commit_total_mib = 95000ULL;
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_RED);

    /* Free < 1536 MiB triggers RED even when ratio is < 0.90 (0.8465). */
    s.commit_limit_mib = 10000ULL;
    s.commit_total_mib = 8465ULL; /* free = 1535 < 1536 */
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_RED);

    /* Near-UINT64_MAX ratio comparison (exercises portable 128-bit multiply). */
    s.commit_limit_mib = UINT64_MAX - 100ULL;
    s.commit_total_mib = (UINT64_MAX / 100ULL) * 95ULL - 100ULL; /* strictly < 0.95 -> ORANGE */
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_ORANGE);
    s.commit_total_mib = (UINT64_MAX / 100ULL) * 95ULL;          /* strictly >= 0.95 -> RED */
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_RED);
    s.commit_total_mib = UINT64_MAX - 101ULL; /* free = 1 < 1536 & ratio ~1.0 -> RED */
    CHECK(k2g_classify_commit(&cthr, &s, &v) == K2G_OK && v.level == K2G_PRESSURE_RED);

    /* 3. HostPinBudget error paths (sentinels untouched) & non-clamped path. */
    CHECK(k2g_compute_host_pin_budget_mib(0ULL, 100ULL, &reserve, &max_b, &clamped, &capped) == K2G_ERR_INVALID_CONFIG);
    CHECK(reserve == 0x1111ULL && max_b == 0x2222ULL && clamped == 0x3333ULL && capped == true);
    CHECK(k2g_compute_host_pin_budget_mib(UINT64_MAX, 100ULL, &reserve, &max_b, &clamped, &capped) == K2G_ERR_OVERFLOW);
    CHECK(reserve == 0x1111ULL && max_b == 0x2222ULL && clamped == 0x3333ULL && capped == true);
    CHECK(k2g_compute_host_pin_budget_mib(15872ULL, 2048ULL, &reserve, &max_b, &clamped, &capped) == K2G_OK);
    CHECK(reserve == 12288ULL && max_b == 3072ULL && clamped == 2048ULL && capped == false);

    /* 4. pf_step_overflow handling when predicted commit is within 2085 MiB of UINT64_MAX. */
    memset(&in, 0, sizeof(in));
    in.hpc_budget_mib = UINT64_MAX - 100ULL;
    CHECK(k2g_evaluate_win11_commit(&in, &rep) == K2G_OK);
    CHECK(rep.predicted_commit_mib == UINT64_MAX - 100ULL);
    CHECK(rep.pf_step_overflow == true);
    CHECK(rep.predicted_plus_pf_step_mib == UINT64_MAX);
    CHECK((rep.warnings & K2G_WARN_PAGEFILE_AUTOGROW) != 0u);

    /* 5. Split-axis admission: RAM RED while VRAM GREEN preserves healthy VRAM prefix cache. */
    CHECK(k2g_config_default_for_card(32768ULL, 32768ULL, false, &cfg) == K2G_OK);
    CHECK(k2g_governor_init(&gov, &cfg) == K2G_OK);
    s = make_healthy_sample(32768ULL, 16000ULL, 32768ULL, 1024ULL, false);
    CHECK(k2g_governor_step(&gov, &s, &r) == K2G_OK);
    CHECK(r.state == K2G_PRESSURE_RED && r.active_axes == K2G_AXIS_BIT_RAM);

    memset(&req, 0, sizeof(req));
    req.running_requests = 0u;
    req.requested_ctx = 8192u;
    req.vram_ceiling_mib = 32768ULL;
    req.base_vram_used_mib = 12000ULL;
    req.req_vram_mib = 2000ULL;
    req.reclaimable_prefix_vram_mib = 4096ULL;
    req.reclaimable_pools_vram_mib = 2048ULL;
    req.host_ceiling_mib = 32768ULL;
    req.base_host_used_mib = 10000ULL;
    req.req_host_mib = 1024ULL;
    req.reclaimable_prefix_host_mib = 3072ULL;
    req.reclaimable_pools_host_mib = 1024ULL;
    CHECK(k2g_governor_plan_admission(&gov, &req, &plan) == K2G_OK);
    CHECK(plan.decision == K2G_ADMIT_SINGLE_CLAMPED_CTX);
    CHECK(plan.shed_prefix_vram_mib == 0ULL);
    CHECK(plan.shed_pools_vram_mib == 0ULL);
    CHECK(plan.unload_idle_mmproj == false);
    CHECK(plan.shed_prefix_host_mib == 3072ULL);
    CHECK(plan.deadlock_prevented == true);
}

static void print_sim_trace(void) {
    k2g_config_t cfg;
    k2g_governor_t gov;
    k2g_sample_t s;
    k2g_step_result_t r;
    const uint64_t vram_seq[] = {
        800ULL, 639ULL, 642ULL, 641ULL, 638ULL, 383ULL, 190ULL,
        1200ULL, 1200ULL, 1200ULL, 1200ULL,
        1200ULL, 1200ULL, 1200ULL, 1200ULL,
        1200ULL, 1200ULL, 1200ULL, 1200ULL
    };
    size_t i;

    if (k2g_config_default_for_card(12288ULL, 15872ULL, true, &cfg) != K2G_OK ||
        k2g_governor_init(&gov, &cfg) != K2G_OK) {
        return;
    }
    printf("\n[MODEL_ASSUMPTION] Synthetic B580 12 GiB + 15.5 GiB Win11 250ms tick trace:\n");
    printf("tick | t_ms | vram_free | raw    | state  | streak | axes | actions\n");
    for (i = 0u; i < sizeof(vram_seq) / sizeof(vram_seq[0]); ++i) {
        s = make_healthy_sample(12288ULL, vram_seq[i], 15872ULL, 8000ULL, true);
        if (k2g_governor_step(&gov, &s, &r) != K2G_OK) {
            return;
        }
        printf("%4zu | %4zu | %9llu | %-6s | %-6s | %6u | 0x%02x | 0x%04x\n",
               i, i * 250u, (unsigned long long)vram_seq[i],
               k2g_pressure_str(r.raw_state),
               k2g_pressure_str(r.state),
               r.clean_streak,
               r.active_axes,
               r.actions);
    }
}

int main(int argc, char **argv) {
    bool want_trace = (argc > 1 && strcmp(argv[1], "--trace") == 0);

    RUN_TEST(test_config_and_fail_closed_validation);
    RUN_TEST(test_thresholds_across_12_16_24_32_gib_profiles);
    RUN_TEST(test_sawtooth_40_ticks_zero_flapping);
    RUN_TEST(test_split_axis_independence);
    RUN_TEST(test_telemetry_absent_abstain);
    RUN_TEST(test_deadlock_free_idle_admission);
    RUN_TEST(test_running_admission_yellow_and_host_ceilings);
    RUN_TEST(test_win11_commit_formula_and_host_pin_budget);
    RUN_TEST(test_disabled_shadow_and_string_helpers);
    RUN_TEST(test_additional_edge_cases);

    printf("K2G tests run: %llu, assertions: %llu, failures: %llu\n",
           (unsigned long long)g_tests_run,
           (unsigned long long)g_assertions,
           (unsigned long long)g_failures);
    if (want_trace) {
        print_sim_trace();
    }
    return (g_failures == 0ULL) ? 0 : 1;
}
