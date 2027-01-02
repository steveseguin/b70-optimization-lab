/*
 * SPDX-License-Identifier: MIT-0
 *
 * test_vmm_pool_coda.c — Comprehensive pure ISO C99 verification harness for:
 *   1. BigRabbit (arXiv:2612.22935v2) zero-copy VMM KV <-> Expert pool resizer
 *      and 2-parameter right-sized MoE batching policy.
 *   2. Coda (arXiv:2612.22688) lossless sparse-draft / full-verify hierarchical
 *      KV offload aligned to hybrid 3:1 GDN recurrent blocks.
 *
 * Note: test harness allocates backing slabs once per suite and frees them
 * cleanly (verified leak-free under ASan/LSan). vmm_pool_coda.c itself makes
 * ZERO heap allocations.
 */

#include "vmm_pool_coda.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_assertions = 0u;
static uint64_t g_failures = 0u;

#define CHECK(cond) do {                                                     \
    g_assertions += 1u;                                                      \
    if (!(cond)) {                                                           \
        g_failures += 1u;                                                    \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);    \
        return 0;                                                            \
    }                                                                        \
} while (0)

#define CHECK_EQ_U64(a, b) do {                                              \
    uint64_t _a = (uint64_t)(a);                                             \
    uint64_t _b = (uint64_t)(b);                                             \
    g_assertions += 1u;                                                      \
    if (_a != _b) {                                                          \
        g_failures += 1u;                                                    \
        fprintf(stderr, "FAIL [%s:%d]: %s (%" PRIu64 ") != %s (%" PRIu64 ")\n", \
                __FILE__, __LINE__, #a, _a, #b, _b);                         \
        return 0;                                                            \
    }                                                                        \
} while (0)

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static double rand_unit(uint64_t *state) {
    return (double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct pool_fixture {
    br_pool_t pool;
    br_phys_page_t *phys;
    uint32_t *free_stack;
    uint32_t *kv_map;
    uint32_t *ex_map;
    br_va_range_t *ranges;
    uint8_t *seen;
    uint32_t total_pages;
    uint32_t kv_va_cap;
    uint32_t ex_va_cap;
    uint32_t range_cap;
} pool_fixture_t;

static int fixture_alloc_and_init(pool_fixture_t *fx,
                                  uint32_t total_pages,
                                  uint32_t page_bytes,
                                  uint32_t va_mult,
                                  uint32_t range_cap,
                                  uint32_t init_kv_q,
                                  uint32_t init_ex_q) {
    br_pool_cfg_t cfg;
    br_pool_buffers_t bufs;
    memset(fx, 0, sizeof(*fx));
    fx->total_pages = total_pages;
    fx->kv_va_cap = total_pages * va_mult;
    fx->ex_va_cap = total_pages * va_mult;
    fx->range_cap = range_cap;

    fx->phys = (br_phys_page_t *)calloc(total_pages, sizeof(br_phys_page_t));
    fx->free_stack = (uint32_t *)calloc(total_pages, sizeof(uint32_t));
    fx->kv_map = (uint32_t *)calloc(fx->kv_va_cap, sizeof(uint32_t));
    fx->ex_map = (uint32_t *)calloc(fx->ex_va_cap, sizeof(uint32_t));
    fx->ranges = (br_va_range_t *)calloc(range_cap, sizeof(br_va_range_t));
    fx->seen = (uint8_t *)calloc(total_pages, sizeof(uint8_t));
    CHECK(fx->phys && fx->free_stack && fx->kv_map && fx->ex_map && fx->ranges && fx->seen);

    memset(&cfg, 0, sizeof(cfg));
    cfg.total_pages = total_pages;
    cfg.page_bytes = page_bytes;
    cfg.kv_va_cap = fx->kv_va_cap;
    cfg.expert_va_cap = fx->ex_va_cap;
    cfg.range_cap = range_cap;
    cfg.initial_kv_quota = init_kv_q;
    cfg.initial_expert_quota = init_ex_q;
    cfg.kv_va_base_bytes = BR_DEFAULT_KV_VA_BASE;
    cfg.expert_va_base_bytes = BR_DEFAULT_EXPERT_VA_BASE;

    bufs.phys_pages = fx->phys;
    bufs.free_stack = fx->free_stack;
    bufs.kv_va_to_phys = fx->kv_map;
    bufs.expert_va_to_phys = fx->ex_map;
    bufs.ranges = fx->ranges;

    CHECK(br_pool_init(&fx->pool, &cfg, &bufs) == BR_OK);
    return 1;
}

static void fixture_free(pool_fixture_t *fx) {
    free(fx->phys);
    free(fx->free_stack);
    free(fx->kv_map);
    free(fx->ex_map);
    free(fx->ranges);
    free(fx->seen);
    memset(fx, 0, sizeof(*fx));
}

/* -------------------------------------------------------------------------- */
/* Suite 1: GPU Topologies & Conservation / Leak Detection                    */
/* -------------------------------------------------------------------------- */

static int test_suite1_profiles_and_conservation(void) {
    br_gpu_profile_t p;
    pool_fixture_t fx;
    br_invariant_report_t inv;
    br_teardown_report_t td;
    uint32_t vas[8];
    uint64_t gens[8];
    br_range_handle_t rh;
    const br_gpu_sku_t skus[4] = {
        BR_SKU_B580_12GIB, BR_SKU_B50_16GIB, BR_SKU_B60_24GIB, BR_SKU_B70_32GIB
    };
    const uint32_t exp_raw[4] = { 3072u, 4096u, 6144u, 8192u };
    const uint32_t exp_usable[4] = { 2912u, 3936u, 5760u, 7808u };
    int i;

    for (i = 0; i < 4; ++i) {
        CHECK(br_get_gpu_profile(skus[i], &p) == BR_OK);
        CHECK_EQ_U64(p.raw_pages, exp_raw[i]);
        CHECK_EQ_U64(p.usable_pages, exp_usable[i]);
        CHECK_EQ_U64(p.page_bytes, 4u * 1024u * 1024u);
    }
    CHECK(br_get_gpu_profile((br_gpu_sku_t)99, &p) == BR_ERR_INVALID_ARG);
    CHECK(br_get_gpu_profile(BR_SKU_B580_12GIB, NULL) == BR_ERR_INVALID_ARG);

    /* Lifecycle & fail-closed leak detection on teardown */
    CHECK(fixture_alloc_and_init(&fx, 64u, 4u * 1024u * 1024u, 2u, 16u, 32u, 32u));
    CHECK(br_pool_verify_invariants(&fx.pool, fx.seen, fx.total_pages, &inv) == BR_OK);
    CHECK_EQ_U64(inv.free_pages, 64u);
    CHECK_EQ_U64(inv.nonzero_map_offsets, 0u);

    CHECK(br_pool_alloc_pages(&fx.pool, BR_ARENA_KV, 4u, 101u, 0, vas, gens) == BR_OK);
    CHECK(br_pool_alloc_range(&fx.pool, BR_ARENA_EXPERT, 6u, 202u, 1, &rh) == BR_OK);

    /* Teardown MUST fail closed while allocations remain! */
    CHECK(br_pool_teardown(&fx.pool, fx.seen, fx.total_pages, &td) == BR_ERR_LEAK_DETECTED);
    CHECK_EQ_U64(td.leaked_kv_pages, 4u);
    CHECK_EQ_U64(td.leaked_expert_pages, 6u);
    CHECK_EQ_U64(td.leaked_pinned_pages, 6u);
    CHECK_EQ_U64(td.leaked_active_ranges, 1u);
    CHECK(fx.pool.initialized == 1);

    /* Free cleanly and verify exact conservation */
    for (i = 0; i < 4; ++i) {
        CHECK(br_pool_free_page(&fx.pool, BR_ARENA_KV, vas[i], gens[i]) == BR_OK);
    }
    CHECK(br_pool_free_range(&fx.pool, &rh) == BR_ERR_PINNED_EVICTION);
    CHECK(br_pool_set_range_pinned(&fx.pool, &rh, 0) == BR_OK);
    CHECK(br_pool_free_range(&fx.pool, &rh) == BR_OK);

    CHECK(br_pool_teardown(&fx.pool, fx.seen, fx.total_pages, &td) == BR_OK);
    CHECK_EQ_U64(td.free_pages_conserved, 64u);
    CHECK_EQ_U64(td.leaked_kv_pages, 0u);
    CHECK_EQ_U64(td.leaked_expert_pages, 0u);
    CHECK_EQ_U64(td.total_vram_bytes_copied, 0u);
    CHECK(br_pool_teardown(&fx.pool, fx.seen, fx.total_pages, &td) == BR_ERR_UNINITIALIZED);

    fixture_free(&fx);
    printf("  [PASS] Suite 1: 12/16/24/32 GiB profiles, conservation, leak fail-closed\n");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Suite 2: Invalid Args, Overflow, Pinned Refusal, Overlap, ABA Atomicity    */
/* -------------------------------------------------------------------------- */

static int test_suite2_fail_closed_atomicity(void) {
    pool_fixture_t fx;
    br_pool_t tmp_pool;
    br_pool_cfg_t cfg;
    br_pool_buffers_t bufs;
    br_range_handle_t r1, r2, r_bad;
    uint32_t kv_vas[8], ex_vas[8];
    uint64_t kv_gens[8], ex_gens[8];
    uint64_t d0;
    br_invariant_report_t inv;
    br_teardown_report_t td;
    int i;

    CHECK(fixture_alloc_and_init(&fx, 32u, 2u * 1024u * 1024u, 2u, 8u, 16u, 16u));

    /* Init rejections */
    memset(&cfg, 0, sizeof(cfg));
    cfg.total_pages = 32u;
    cfg.page_bytes = 3u * 1024u * 1024u; /* non-power-of-2 */
    cfg.kv_va_cap = 64u;
    cfg.expert_va_cap = 64u;
    cfg.range_cap = 8u;
    cfg.initial_kv_quota = 16u;
    cfg.initial_expert_quota = 16u;
    cfg.kv_va_base_bytes = BR_DEFAULT_KV_VA_BASE;
    cfg.expert_va_base_bytes = BR_DEFAULT_EXPERT_VA_BASE;
    bufs = fx.pool.bufs;
    CHECK(br_pool_init(&tmp_pool, &cfg, &bufs) == BR_ERR_INVALID_ARG);

    cfg.page_bytes = 2u * 1024u * 1024u;
    cfg.initial_kv_quota = UINT32_MAX;
    cfg.initial_expert_quota = 1u;
    CHECK(br_pool_init(&tmp_pool, &cfg, &bufs) == BR_ERR_OVERFLOW);

    cfg.initial_kv_quota = 20u;
    cfg.initial_expert_quota = 13u;
    CHECK(br_pool_init(&tmp_pool, &cfg, &bufs) == BR_ERR_BUDGET_EXCEEDED);

    cfg.initial_kv_quota = 16u;
    cfg.initial_expert_quota = 16u;
    cfg.expert_va_base_bytes = BR_DEFAULT_KV_VA_BASE + (32u * 2u * 1024u * 1024u); /* overlap */
    CHECK(br_pool_init(&tmp_pool, &cfg, &bufs) == BR_ERR_VA_OVERLAP);
    CHECK(br_pool_init(NULL, &cfg, &bufs) == BR_ERR_INVALID_ARG);

    /* Populate pool with mix of pinned and unpinned pages & explicit ranges */
    CHECK(br_pool_alloc_pages(&fx.pool, BR_ARENA_KV, 4u, 1u, 1, kv_vas, kv_gens) == BR_OK);
    CHECK(br_pool_alloc_pages(&fx.pool, BR_ARENA_KV, 2u, 2u, 0, kv_vas + 4, kv_gens + 4) == BR_OK);
    CHECK(br_pool_alloc_pages(&fx.pool, BR_ARENA_EXPERT, 4u, 10u, 1, ex_vas, ex_gens) == BR_OK);
    CHECK(br_pool_map_explicit_range(&fx.pool, BR_ARENA_EXPERT, 10u, 4u, 20u, 1, &r1) == BR_OK);
    CHECK(br_pool_map_explicit_range(&fx.pool, BR_ARENA_EXPERT, 20u, 2u, 21u, 0, &r2) == BR_OK);

    d0 = br_pool_state_digest(&fx.pool);
    CHECK(d0 != 0u);

    /* Every invalid operation below MUST fail AND leave pool digest byte-identical */
    CHECK(br_pool_repartition(&fx.pool, UINT32_MAX, 1u, 1, NULL) == BR_ERR_OVERFLOW);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_repartition(&fx.pool, 20u, 13u, 1, NULL) == BR_ERR_BUDGET_EXCEEDED);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_repartition(&fx.pool, 3u, 16u, 1, NULL) == BR_ERR_PINNED_EVICTION);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_repartition(&fx.pool, 16u, 7u, 1, NULL) == BR_ERR_PINNED_EVICTION);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_repartition(&fx.pool, 5u, 16u, 0, NULL) == BR_ERR_EVICTION_DISALLOWED);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_map_explicit_range(&fx.pool, BR_ARENA_EXPERT, 12u, 3u, 99u, 0, &r_bad) == BR_ERR_VA_OVERLAP);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_map_explicit_range(&fx.pool, BR_ARENA_EXPERT, UINT32_MAX - 1u, 4u, 99u, 0, &r_bad) == BR_ERR_OVERFLOW);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_free_page(&fx.pool, BR_ARENA_KV, kv_vas[0], kv_gens[0]) == BR_ERR_PINNED_EVICTION);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_free_page(&fx.pool, BR_ARENA_KV, kv_vas[4], kv_gens[4] + 1u) == BR_ERR_ABA_MISMATCH);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_free_page(&fx.pool, BR_ARENA_KV, 60u, 1u) == BR_ERR_DOUBLE_FREE);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_free_page(&fx.pool, BR_ARENA_EXPERT, ex_vas[0], kv_gens[0]) == BR_ERR_ABA_MISMATCH);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_alloc_pages(&fx.pool, BR_ARENA_KV, 11u, 3u, 0, kv_vas, kv_gens) == BR_ERR_QUOTA_EXCEEDED);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_alloc_pages(&fx.pool, (br_arena_t)9, 1u, 3u, 0, kv_vas, kv_gens) == BR_ERR_INVALID_ARG);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_transfer_zero_copy(&fx.pool, BR_ARENA_KV, BR_ARENA_EXPERT, 3u, 55u, NULL, NULL, NULL, NULL) == BR_ERR_PINNED_EVICTION);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_transfer_zero_copy(&fx.pool, BR_ARENA_KV, BR_ARENA_KV, 1u, 55u, NULL, NULL, NULL, NULL) == BR_ERR_INVALID_ARG);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_free_range(&fx.pool, &r1) == BR_ERR_PINNED_EVICTION);
    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d0);

    CHECK(br_pool_verify_invariants(&fx.pool, fx.seen, fx.total_pages, &inv) == BR_OK);

    /* Free & verify ABA mismatch on stale range handle */
    CHECK(br_pool_free_range(&fx.pool, &r2) == BR_OK);
    CHECK(br_pool_free_range(&fx.pool, &r2) == BR_ERR_RANGE_NOT_FOUND);
    CHECK(br_pool_set_range_pinned(&fx.pool, &r1, 0) == BR_OK);
    CHECK(br_pool_free_range(&fx.pool, &r1) == BR_OK);
    for (i = 0; i < 4; ++i) {
        CHECK(br_pool_set_page_pinned(&fx.pool, BR_ARENA_KV, kv_vas[i], kv_gens[i], 0) == BR_OK);
        CHECK(br_pool_free_page(&fx.pool, BR_ARENA_KV, kv_vas[i], kv_gens[i]) == BR_OK);
        CHECK(br_pool_set_page_pinned(&fx.pool, BR_ARENA_EXPERT, ex_vas[i], ex_gens[i], 0) == BR_OK);
        CHECK(br_pool_free_page(&fx.pool, BR_ARENA_EXPERT, ex_vas[i], ex_gens[i]) == BR_OK);
    }
    for (i = 4; i < 6; ++i) {
        CHECK(br_pool_free_page(&fx.pool, BR_ARENA_KV, kv_vas[i], kv_gens[i]) == BR_OK);
    }
    CHECK(br_pool_teardown(&fx.pool, fx.seen, fx.total_pages, &td) == BR_OK);
    CHECK_EQ_U64(td.free_pages_conserved, 32u);

    fixture_free(&fx);
    printf("  [PASS] Suite 2: Fail-closed atomicity, overlap, pinned, overflow, ABA\n");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Suite 3: Zero-Copy Transfer, LRU Eviction Order & Zero Fragmentation       */
/* -------------------------------------------------------------------------- */

static int test_suite3_zero_copy_and_no_fragmentation(void) {
    pool_fixture_t fx;
    uint32_t vas[64], vas2[64], moved_phys[16], dst_vas[16];
    uint64_t gens[64], gens2[64], dst_gens[16];
    br_transfer_stats_t ts;
    br_repartition_stats_t rs;
    br_range_handle_t rh;
    br_invariant_report_t inv;
    br_teardown_report_t td;
    uint32_t old_phys_set[4];
    uint32_t i, j;

    CHECK(fixture_alloc_and_init(&fx, 64u, 4u * 1024u * 1024u, 2u, 16u, 32u, 32u));

    /* Fill 100% of both arenas, checkerboard-free half, then refill to 100% */
    CHECK(br_pool_alloc_pages(&fx.pool, BR_ARENA_KV, 32u, 1u, 0, vas, gens) == BR_OK);
    CHECK(br_pool_alloc_pages(&fx.pool, BR_ARENA_EXPERT, 32u, 2u, 0, vas + 32, gens + 32) == BR_OK);
    CHECK(fx.pool.free_count == 0u);
    for (i = 0u; i < 32u; i += 2u) {
        CHECK(br_pool_free_page(&fx.pool, BR_ARENA_KV, vas[i], gens[i]) == BR_OK);
        CHECK(br_pool_free_page(&fx.pool, BR_ARENA_EXPERT, vas[32u + i], gens[32u + i]) == BR_OK);
    }
    /* Refill all 16 scattered slots in KV and 16 in EXPERT -> zero fragmentation! */
    CHECK(br_pool_alloc_pages(&fx.pool, BR_ARENA_KV, 16u, 3u, 0, vas2, gens2) == BR_OK);
    /* Contiguous VA range of 16 pages in EXPERT backed by scattered physical slabs! */
    CHECK(br_pool_alloc_range(&fx.pool, BR_ARENA_EXPERT, 16u, 4u, 0, &rh) == BR_OK);
    CHECK_EQ_U64(fx.pool.free_count, 0u);
    CHECK(br_pool_verify_invariants(&fx.pool, fx.seen, fx.total_pages, &inv) == BR_OK);
    CHECK_EQ_U64(inv.kv_pages + inv.expert_pages, 64u);
    CHECK_EQ_U64(inv.vram_bytes_copied, 0u);

    /* Free contiguous range and verify zero-copy direct transfer KV -> EXPERT */
    CHECK(br_pool_free_range(&fx.pool, &rh) == BR_OK);

    /* Make vas[1], vas[3], vas[5], vas[7] oldest by touching all others */
    for (i = 0u; i < 32u; ++i) {
        if ((i % 2u) == 1u && i <= 7u) {
            continue;
        }
        if ((i % 2u) == 1u) {
            CHECK(br_pool_touch_page(&fx.pool, BR_ARENA_KV, vas[i], gens[i]) == BR_OK);
        }
    }
    for (i = 0u; i < 16u; ++i) {
        CHECK(br_pool_touch_page(&fx.pool, BR_ARENA_KV, vas2[i], gens2[i]) == BR_OK);
    }
    for (i = 0u; i < 4u; ++i) {
        old_phys_set[i] = fx.kv_map[vas[1u + 2u * i]];
    }

    CHECK(br_pool_transfer_zero_copy(&fx.pool, BR_ARENA_KV, BR_ARENA_EXPERT,
                                     4u, 777u, moved_phys, dst_vas, dst_gens, &ts) == BR_OK);
    CHECK_EQ_U64(ts.transferred_pages, 4u);
    CHECK_EQ_U64(ts.vram_bytes_copied, 0u);
    CHECK_EQ_U64(ts.new_kv_quota, 28u);
    CHECK_EQ_U64(ts.new_expert_quota, 36u);
    CHECK_EQ_U64(fx.pool.total_paused_kv_pages, 4u);
    /* Every moved physical slab MUST be one of the 4 oldest LRU KV slabs! */
    for (i = 0u; i < 4u; ++i) {
        int matched = 0;
        for (j = 0u; j < 4u; ++j) {
            if (moved_phys[i] == old_phys_set[j]) {
                matched = 1;
                break;
            }
        }
        CHECK(matched);
        CHECK_EQ_U64(fx.phys[moved_phys[i]].map_offset_bytes, 0u);
        CHECK_EQ_U64(fx.phys[moved_phys[i]].state, (uint64_t)BR_PAGE_EXPERT);
    }
    /* Stale KV handle for evicted page must fail ABA/double-free cleanly */
    CHECK(br_pool_free_page(&fx.pool, BR_ARENA_KV, vas[1], gens[1]) == BR_ERR_DOUBLE_FREE);

    /* Shrink KV quota further via repartition (evict remaining 28 KV pages to free) */
    CHECK(br_pool_repartition(&fx.pool, 0u, 64u, 1, &rs) == BR_OK);
    CHECK_EQ_U64(rs.evicted_kv_pages, 28u);
    CHECK_EQ_U64(rs.paused_kv_pages, 28u);
    CHECK_EQ_U64(rs.vram_bytes_copied, 0u);
    CHECK_EQ_U64(fx.pool.kv_pages, 0u);

    /* Release remaining expert pages (16 odd + 4 transferred) */
    for (i = 1u; i < 32u; i += 2u) {
        CHECK(br_pool_free_page(&fx.pool, BR_ARENA_EXPERT, vas[32u + i], gens[32u + i]) == BR_OK);
    }
    for (i = 0u; i < 4u; ++i) {
        CHECK(br_pool_free_page(&fx.pool, BR_ARENA_EXPERT, dst_vas[i], dst_gens[i]) == BR_OK);
    }
    CHECK(br_pool_teardown(&fx.pool, fx.seen, fx.total_pages, &td) == BR_OK);
    CHECK_EQ_U64(td.free_pages_conserved, 64u);
    CHECK_EQ_U64(td.total_vram_bytes_copied, 0u);

    fixture_free(&fx);
    printf("  [PASS] Suite 3: Zero-copy slab transfer, LRU order, zero fragmentation\n");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Suite 4: Randomized Stress Resize (1,200 ops x 4 GPU Profiles = 4,800 ops) */
/* -------------------------------------------------------------------------- */

static int test_suite4_randomized_stress_all_profiles(void) {
    const br_gpu_sku_t skus[4] = {
        BR_SKU_B580_12GIB, BR_SKU_B50_16GIB, BR_SKU_B60_24GIB, BR_SKU_B70_32GIB
    };
    uint64_t rng = UINT64_C(0x9E3779B97F4A7C15);
    int s;
    const uint32_t ops_per_profile = 1200u;

    for (s = 0; s < 4; ++s) {
        br_gpu_profile_t prof;
        pool_fixture_t fx;
        br_invariant_report_t inv;
        br_teardown_report_t td;
        uint32_t op;
        uint32_t kv_half, ex_half;
        br_range_handle_t tracked[32];
        int tracked_used[32];
        uint32_t i;

        CHECK(br_get_gpu_profile(skus[s], &prof) == BR_OK);
        kv_half = prof.usable_pages / 2u;
        ex_half = prof.usable_pages - kv_half;
        CHECK(fixture_alloc_and_init(&fx, prof.usable_pages, prof.page_bytes,
                                     2u, 64u, kv_half, ex_half));
        memset(tracked, 0, sizeof(tracked));
        memset(tracked_used, 0, sizeof(tracked_used));

        for (op = 0u; op < ops_per_profile; ++op) {
            uint64_t r = xorshift64(&rng);
            uint32_t action = (uint32_t)(r % 100u);
            br_arena_t arena = ((r >> 8) & 1u) ? BR_ARENA_KV : BR_ARENA_EXPERT;
            br_status_t st;

            if (action < 25u) {
                uint32_t cnt = 1u + (uint32_t)((r >> 16) % 8u);
                uint32_t vas[8];
                uint64_t gens[8];
                int pin = ((r >> 24) & 3u) == 0u;
                uint64_t d_before = br_pool_state_digest(&fx.pool);
                st = br_pool_alloc_pages(&fx.pool, arena, cnt, op + 1u, pin, vas, gens);
                if (st != BR_OK) {
                    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d_before);
                }
            } else if (action < 45u) {
                int slot = (int)((r >> 16) % 32u);
                uint32_t cnt = 1u + (uint32_t)((r >> 24) % 16u);
                int pin = ((r >> 32) & 3u) == 0u;
                if (!tracked_used[slot]) {
                    uint64_t d_before = br_pool_state_digest(&fx.pool);
                    st = br_pool_alloc_range(&fx.pool, arena, cnt, op + 10000u, pin, &tracked[slot]);
                    if (st == BR_OK) {
                        tracked_used[slot] = 1;
                    } else {
                        CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d_before);
                    }
                } else {
                    (void)br_pool_set_range_pinned(&fx.pool, &tracked[slot], 0);
                    st = br_pool_free_range(&fx.pool, &tracked[slot]);
                    if (st == BR_OK || st == BR_ERR_RANGE_NOT_FOUND) {
                        tracked_used[slot] = 0;
                    }
                }
            } else if (action < 70u) {
                uint32_t new_kv = (uint32_t)((r >> 16) % (prof.usable_pages + 64u));
                uint32_t new_ex = (new_kv <= prof.usable_pages)
                    ? (prof.usable_pages - new_kv)
                    : 64u; /* deliberate over-budget test! */
                int allow_ev = (int)((r >> 32) & 1u);
                uint64_t d_before = br_pool_state_digest(&fx.pool);
                st = br_pool_repartition(&fx.pool, new_kv, new_ex, allow_ev, NULL);
                if (st != BR_OK) {
                    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d_before);
                }
            } else if (action < 85u) {
                br_arena_t dst = (arena == BR_ARENA_KV) ? BR_ARENA_EXPERT : BR_ARENA_KV;
                uint32_t cnt = 1u + (uint32_t)((r >> 16) % 12u);
                uint64_t d_before = br_pool_state_digest(&fx.pool);
                st = br_pool_transfer_zero_copy(&fx.pool, arena, dst, cnt, op + 50000u,
                                                NULL, NULL, NULL, NULL);
                if (st != BR_OK) {
                    CHECK_EQ_U64(br_pool_state_digest(&fx.pool), d_before);
                }
            } else {
                /* Free a random standalone unpinned page if found */
                uint32_t va_cap = (arena == BR_ARENA_KV) ? fx.kv_va_cap : fx.ex_va_cap;
                uint32_t *va_map = (arena == BR_ARENA_KV) ? fx.kv_map : fx.ex_map;
                uint32_t start = (uint32_t)((r >> 16) % va_cap);
                uint32_t k;
                for (k = 0u; k < 16u; ++k) {
                    uint32_t va = (start + k) % va_cap;
                    uint32_t pid = va_map[va];
                    if (pid != BR_INVALID_IDX && fx.phys[pid].range_id == 0u) {
                        uint64_t g = fx.phys[pid].generation;
                        (void)br_pool_set_page_pinned(&fx.pool, arena, va, g, 0);
                        CHECK(br_pool_free_page(&fx.pool, arena, va, g) == BR_OK);
                        break;
                    }
                }
            }

            if ((op % 25u) == 0u || op == ops_per_profile - 1u) {
                CHECK(br_pool_verify_invariants(&fx.pool, fx.seen, fx.total_pages, &inv) == BR_OK);
                CHECK(inv.kv_pages + inv.expert_pages <= inv.total_pages);
                CHECK_EQ_U64(inv.nonzero_map_offsets, 0u);
                CHECK_EQ_U64(inv.duplicate_mappings, 0u);
                CHECK_EQ_U64(inv.overlapping_ranges, 0u);
                CHECK_EQ_U64(inv.vram_bytes_copied, 0u);
            }
        }

        /* Unpin everything, repartition to (0, 0) to drain unpinned, verify 0 leaks! */
        for (i = 0u; i < fx.total_pages; ++i) {
            br_phys_page_t *p = &fx.phys[i];
            if (p->state == (uint8_t)BR_PAGE_FREE) {
                continue;
            }
            if (p->range_id == 0u && (p->flags & BR_PAGE_FLAG_PINNED) != 0u) {
                CHECK(br_pool_set_page_pinned(&fx.pool, (br_arena_t)p->state,
                                              p->va_page_idx, p->generation, 0) == BR_OK);
            }
        }
        for (i = 0u; i < fx.range_cap; ++i) {
            if (fx.ranges[i].active && fx.ranges[i].pinned) {
                br_range_handle_t h;
                memset(&h, 0, sizeof(h));
                h.range_id = fx.ranges[i].range_id;
                h.arena = fx.ranges[i].arena;
                h.generation = fx.ranges[i].generation;
                CHECK(br_pool_set_range_pinned(&fx.pool, &h, 0) == BR_OK);
            }
        }
        CHECK(br_pool_repartition(&fx.pool, 0u, 0u, 1, NULL) == BR_OK);
        CHECK(br_pool_teardown(&fx.pool, fx.seen, fx.total_pages, &td) == BR_OK);
        CHECK_EQ_U64(td.free_pages_conserved, prof.usable_pages);
        CHECK_EQ_U64(td.leaked_kv_pages, 0u);
        CHECK_EQ_U64(td.leaked_expert_pages, 0u);
        CHECK_EQ_U64(td.total_vram_bytes_copied, 0u);
        fixture_free(&fx);
    }

    printf("  [PASS] Suite 4: 4,800 randomized VMM stress ops across 12/16/24/32 GiB\n");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Suite 5: BigRabbit 2-Param MoE Batching Policy & Online Learner            */
/* -------------------------------------------------------------------------- */

static int test_suite5_moe_batching_policy(void) {
    /* [MODEL_ASSUMPTION]: synthetic offloaded MoE params modeling 16 GiB B50 */
    br_moe_model_cfg_t mcfg;
    br_moe_policy_t pol, pol_online;
    br_batch_rec_t rec, prev_rec, static50, static25;
    const uint32_t ctxs[6] = { 1024u, 2048u, 4096u, 8192u, 16384u, 32768u };
    const double alphas[4] = { 0.4, 0.9, 1.8, 3.5 };
    const double betas[4]  = { 1.5, 4.0, 8.0, 16.0 };
    const uint32_t vram_pages[4] = { 2912u, 3936u, 5760u, 7808u };
    double u1, u2, u8;
    uint32_t i;
    uint64_t rng = UINT64_C(0xD1B54A32D192ED03);
    double true_alpha = 1.6; /* [MODEL_ASSUMPTION] */
    double true_beta  = 5.2; /* [MODEL_ASSUMPTION] */
    double clairvoyant_tps = 0.0, learner_tps = 0.0;

    u1 = br_moe_expected_unique_experts(128u, 8u, 1u);
    u2 = br_moe_expected_unique_experts(128u, 8u, 2u);
    u8 = br_moe_expected_unique_experts(128u, 8u, 8u);
    CHECK(fabs(u1 - 8.0) < 1e-12);
    CHECK(u2 > u1 && u2 < 16.0);
    CHECK(u8 > u2 && u8 < 64.0);

    memset(&mcfg, 0, sizeof(mcfg));
    mcfg.total_pages = 3936u;       /* 16 GiB usable [MODEL_ASSUMPTION] */
    mcfg.min_expert_pages = 256u;   /* [MODEL_ASSUMPTION] */
    mcfg.total_expert_pages = 4096u;/* 16 GiB routed experts [MODEL_ASSUMPTION] */
    mcfg.num_experts = 128u;        /* [MODEL_ASSUMPTION] */
    mcfg.active_experts = 8u;       /* [MODEL_ASSUMPTION] */
    mcfg.max_batch = 64u;
    mcfg.kv_pages_per_token = 0.015625; /* 64 KiB/tok / 4 MiB page [MODEL_ASSUMPTION] */

    CHECK(br_moe_policy_init(&pol, &mcfg, 1.2, 6.0, 0.96, 100.0) == BR_OK);

    /* Context monotonicity: B*(ctx) non-increasing as ctx grows */
    memset(&prev_rec, 0, sizeof(prev_rec));
    for (i = 0u; i < 6u; ++i) {
        CHECK(br_moe_choose_optimal_batch(&pol, ctxs[i], 64u, &rec) == BR_OK);
        if (i > 0u) {
            CHECK(rec.best_batch <= prev_rec.best_batch);
            CHECK(rec.best_tps <= prev_rec.best_tps + 1e-9);
        }
        prev_rec = rec;
    }

    /* Check unique interior optimum & advantage vs serial + static fixed split @ 8192 ctx */
    CHECK(br_moe_choose_optimal_batch(&pol, 8192u, 64u, &rec) == BR_OK);
    CHECK(rec.best_batch > 1u && rec.best_batch < rec.max_feasible_batch);
    CHECK(rec.best_tps > rec.serial_tps);
    CHECK(rec.best_tps > rec.max_batch_tps);

    CHECK(br_moe_predict_static_split(&pol, mcfg.total_pages / 2u, mcfg.total_pages / 2u,
                                      8192u, 64u, &static50) == BR_OK);
    CHECK(br_moe_predict_static_split(&pol, mcfg.total_pages / 4u, (mcfg.total_pages * 3u) / 4u,
                                      8192u, 64u, &static25) == BR_OK);
    CHECK(rec.best_tps > static50.best_tps);
    CHECK(rec.best_tps > static25.best_tps);

    printf("  [SIM][MODEL_ASSUMPTION] 16 GiB ctx=8192: dyn B*=%u (%.1f tok/s) vs "
           "serial=%.1f, naiveMax(B=%u)=%.1f, static50=%.1f, static25=%.1f\n",
           rec.best_batch, rec.best_tps, rec.serial_tps,
           rec.max_feasible_batch, rec.max_batch_tps,
           static50.best_tps, static25.best_tps);

    /* alpha_miss monotonicity: higher miss cost => B* non-increasing */
    for (i = 0u; i < 4u; ++i) {
        CHECK(br_moe_policy_init(&pol, &mcfg, alphas[i], 6.0, 0.96, 100.0) == BR_OK);
        CHECK(br_moe_choose_optimal_batch(&pol, 8192u, 64u, &rec) == BR_OK);
        if (i > 0u) {
            CHECK(rec.best_batch <= prev_rec.best_batch);
        }
        prev_rec = rec;
    }

    /* beta_step monotonicity: higher fixed step cost => B* non-decreasing */
    for (i = 0u; i < 4u; ++i) {
        CHECK(br_moe_policy_init(&pol, &mcfg, 1.2, betas[i], 0.96, 100.0) == BR_OK);
        CHECK(br_moe_choose_optimal_batch(&pol, 8192u, 64u, &rec) == BR_OK);
        if (i > 0u) {
            CHECK(rec.best_batch >= prev_rec.best_batch);
        }
        prev_rec = rec;
    }

    /* VRAM size monotonicity: TPS(B*) is universally non-decreasing across
     * 12 -> 16 -> 24 -> 32 GiB. Note: near the fit cliff (total_ex=4096),
     * B* can be non-monotonic (12 GiB amortizes already-cold misses at B*=7,
     * while 16 GiB protects nearly-hot experts at B*=5)! */
    printf("  [SIM][MODEL_ASSUMPTION] Near-cliff sweep (total_ex=4096, ctx=8192): ");
    for (i = 0u; i < 4u; ++i) {
        br_moe_model_cfg_t c = mcfg;
        c.total_pages = vram_pages[i];
        CHECK(br_moe_policy_init(&pol, &c, 1.2, 6.0, 0.96, 100.0) == BR_OK);
        CHECK(br_moe_choose_optimal_batch(&pol, 8192u, 64u, &rec) == BR_OK);
        printf("%u->B*=%u(%.1f) ", vram_pages[i], rec.best_batch, rec.best_tps);
        if (i > 0u) {
            CHECK(rec.best_tps >= prev_rec.best_tps - 1e-9);
        }
        prev_rec = rec;
    }
    printf("\n");

    /* Deeply offloaded 64 GiB-expert regime (total_ex=16384): both B* & TPS rise strictly */
    printf("  [SIM][MODEL_ASSUMPTION] Offloaded sweep (total_ex=16384, ctx=8192): ");
    for (i = 0u; i < 4u; ++i) {
        br_moe_model_cfg_t c = mcfg;
        c.total_pages = vram_pages[i];
        c.total_expert_pages = 16384u;
        CHECK(br_moe_policy_init(&pol, &c, 1.2, 6.0, 0.96, 100.0) == BR_OK);
        CHECK(br_moe_choose_optimal_batch(&pol, 8192u, 64u, &rec) == BR_OK);
        printf("%u->B*=%u(%.1f) ", vram_pages[i], rec.best_batch, rec.best_tps);
        if (i > 0u) {
            CHECK(rec.best_batch >= prev_rec.best_batch);
            CHECK(rec.best_tps >= prev_rec.best_tps - 1e-9);
        }
        prev_rec = rec;
    }
    printf("\n");

    /* Online 2-parameter RLS learner convergence + fail-closed invalid observation */
    CHECK(br_moe_policy_init(&pol, &mcfg, true_alpha, true_beta, 1.0, 100.0) == BR_OK);
    CHECK(br_moe_policy_init(&pol_online, &mcfg, 0.25, 1.0, 0.98, 500.0) == BR_OK);
    for (i = 0u; i < 60u; ++i) {
        uint32_t ctx = ctxs[i % 5u];
        uint32_t b = 1u + (uint32_t)(xorshift64(&rng) % 16u);
        double obs = 0.0;
        if (br_moe_predict_step_ms(&pol, b, ctx, NULL, NULL, NULL, NULL, &obs) == BR_OK) {
            double jitter = 1.0 + 0.01 * (rand_unit(&rng) - 0.5);
            CHECK(br_moe_policy_update(&pol_online, b, ctx, obs * jitter) == BR_OK);
        }
    }
    CHECK(fabs(pol_online.alpha_miss - true_alpha) / true_alpha < 0.05);
    CHECK(fabs(pol_online.beta_step - true_beta) / true_beta < 0.05);

    /* Eval regret vs clairvoyant oracle on synthetic trace [MODEL_ASSUMPTION] */
    CHECK(br_moe_choose_optimal_batch(&pol, 8192u, 64u, &prev_rec) == BR_OK);
    CHECK(br_moe_choose_optimal_batch(&pol_online, 8192u, 64u, &rec) == BR_OK);
    clairvoyant_tps = prev_rec.best_tps;
    {
        double true_ms = 0.0;
        CHECK(br_moe_predict_step_ms(&pol, rec.best_batch, 8192u, NULL, NULL, NULL, NULL, &true_ms) == BR_OK);
        learner_tps = (1000.0 * (double)rec.best_batch) / true_ms;
    }
    CHECK(learner_tps >= 0.98 * clairvoyant_tps);

    /* Fail-closed invalid updates leave learner state intact */
    {
        double saved_a = pol_online.alpha_miss, saved_b = pol_online.beta_step;
        uint64_t saved_u = pol_online.updates;
        CHECK(br_moe_policy_update(&pol_online, 4u, 4096u, -1.0) == BR_ERR_INVALID_ARG);
        CHECK(br_moe_policy_update(&pol_online, 4u, 4096u, 0.0) == BR_ERR_INVALID_ARG);
        CHECK(br_moe_policy_update(&pol_online, 4u, 4096u, sqrt(-1.0)) == BR_ERR_INVALID_ARG);
        CHECK(br_moe_policy_update(&pol_online, 4u, 4096u, HUGE_VAL) == BR_ERR_INVALID_ARG);
        CHECK(pol_online.alpha_miss == saved_a);
        CHECK(pol_online.beta_step == saved_b);
        CHECK_EQ_U64(pol_online.updates, saved_u);
    }

    printf("  [PASS] Suite 5: 2-param MoE policy monotonicity, RLS convergence, static split cmp\n");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Suite 6: Coda Hybrid 3:1 GDN Segment-Alignment Enforcement                 */
/* -------------------------------------------------------------------------- */

static int test_suite6_coda_gdn_alignment(void) {
    coda_model_cfg_t cfg;
    coda_store_t st_obj;
    coda_store_buffers_t bufs;
    uint8_t host_slab[8192];
    coda_host_slot_t slots[32];
    coda_page_entry_t pages[32];
    coda_gdn_state_entry_t gdn_entries[16];
    float gdn_state[64];
    float k_buf[8][4 * 2 * 4]; /* 8 pages, 4 toks, 2 heads, dim 4 */
    float v_buf[8][4 * 2 * 4];
    coda_offload_stats_t ostats;
    uint32_t l, p;
    uint64_t gdn_dig = 0u;

    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 10u; /* Not divisible by 4! */
    cfg.gdn_per_block = 3u;
    cfg.fa_per_block = 1u;
    cfg.tokens_per_page = 4u;
    cfg.pages_per_dma_seg = 4u;
    cfg.num_kv_heads = 2u;
    cfg.head_dim = 4u;
    cfg.dtype = (uint8_t)CODA_DTYPE_FP32;

    memset(&bufs, 0, sizeof(bufs));
    bufs.host_slab = host_slab;
    bufs.host_slab_bytes = sizeof(host_slab);
    bufs.slots = slots;
    bufs.slot_cap = 32u;
    bufs.pages = pages;
    bufs.page_cap = 32u;
    bufs.gdn_states = gdn_entries;
    bufs.gdn_state_cap = 16u;

    CHECK(coda_store_init(&st_obj, &cfg, &bufs) == CODA_ERR_INVALID_HYBRID_LAYOUT);

    cfg.num_layers = 8u; /* 2 macro-blocks: [GDN,GDN,GDN,FA], [GDN,GDN,GDN,FA] */
    CHECK(coda_store_init(&st_obj, &cfg, &bufs) == CODA_OK);

    for (l = 0u; l < 40u; ++l) {
        coda_layer_kind_t k = coda_layer_kind_3to1(l);
        CHECK(k == (((l % 4u) < 3u) ? CODA_LAYER_GDN : CODA_LAYER_FULL_ATTN));
    }

    memset(gdn_state, 0, sizeof(gdn_state));
    for (l = 0u; l < 64u; ++l) { gdn_state[l] = 0.25f * (float)(l + 1u); }
    CHECK(coda_register_gdn_state(&st_obj, 1u, 3u, gdn_state, sizeof(gdn_state), &gdn_dig) == CODA_ERR_INVALID_HYBRID_LAYOUT);
    CHECK(coda_register_gdn_state(&st_obj, 1u, 0u, gdn_state, sizeof(gdn_state), &gdn_dig) == CODA_OK);
    CHECK(coda_register_gdn_state(&st_obj, 1u, 1u, gdn_state, sizeof(gdn_state), NULL) == CODA_OK);
    CHECK(coda_register_gdn_state(&st_obj, 1u, 2u, gdn_state, sizeof(gdn_state), NULL) == CODA_OK);

    memset(k_buf, 0, sizeof(k_buf));
    memset(v_buf, 0, sizeof(v_buf));
    CHECK(coda_register_vram_page(&st_obj, 1u, 0u, 0u, 4u, k_buf[0], v_buf[0], 0) == CODA_ERR_GDN_EVICT_FORBIDDEN);
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 0u, 0u, 4u, 1, &ostats) == CODA_ERR_GDN_EVICT_FORBIDDEN);
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 2u, 0u, 4u, 1, &ostats) == CODA_ERR_GDN_EVICT_FORBIDDEN);

    for (p = 0u; p < 8u; ++p) {
        CHECK(coda_register_vram_page(&st_obj, 1u, 3u, p, 4u, k_buf[p], v_buf[p], (p == 7u)) == CODA_OK);
    }

    /* Partial / unaligned GDN-segment offload attempts MUST fail closed! */
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 0u, 0u, 1, &ostats) == CODA_ERR_UNALIGNED_GDN_SEGMENT);
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 0u, 1u, 1, &ostats) == CODA_ERR_UNALIGNED_GDN_SEGMENT);
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 0u, 3u, 1, &ostats) == CODA_ERR_UNALIGNED_GDN_SEGMENT);
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 1u, 4u, 1, &ostats) == CODA_ERR_UNALIGNED_GDN_SEGMENT);
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 2u, 4u, 1, &ostats) == CODA_ERR_UNALIGNED_GDN_SEGMENT);
    CHECK_EQ_U64(st_obj.host_slab_used, 0u);
    CHECK_EQ_U64(st_obj.slot_count, 0u);

    /* Pinned page inside DMA segment [4,8) blocks eviction atomically */
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 4u, 4u, 1, &ostats) == CODA_ERR_SWA_RING_PINNED);
    CHECK_EQ_U64(st_obj.host_slab_used, 0u);

    /* Aligned non-pinned segment [0,4) succeeds atomically */
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 0u, 4u, 1, &ostats) == CODA_OK);
    CHECK_EQ_U64(ostats.pages_offloaded, 4u);
    CHECK_EQ_U64(ostats.pages_evicted_from_vram, 4u);
    CHECK_EQ_U64(ostats.segment_idx, 0u);

    /* SWA active tail ring check */
    cfg.use_swa_for_fa = 1u;
    cfg.swa_window_pages = 4u;
    CHECK(coda_store_init(&st_obj, &cfg, &bufs) == CODA_OK);
    for (p = 0u; p < 8u; ++p) {
        CHECK(coda_register_vram_page(&st_obj, 1u, 3u, p, 4u, k_buf[p], v_buf[p], 0) == CODA_OK);
    }
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 4u, 4u, 1, &ostats) == CODA_ERR_SWA_RING_PINNED);
    CHECK_EQ_U64(st_obj.host_slab_used, 0u);
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 0u, 4u, 1, &ostats) == CODA_OK);

    /* Slab capacity exhaustion must be atomic (no partial pages written!) */
    bufs.host_slab_bytes = st_obj.host_slab_used + 100u; /* smaller than 4 pages */
    cfg.use_swa_for_fa = 0u;
    cfg.swa_window_pages = 0u;
    bufs.host_slab_bytes = 512u; /* 1 page = 256 B; 4 pages = 1024 B */
    CHECK(coda_store_init(&st_obj, &cfg, &bufs) == CODA_OK);
    for (p = 0u; p < 4u; ++p) {
        CHECK(coda_register_vram_page(&st_obj, 1u, 3u, p, 4u, k_buf[p], v_buf[p], 0) == CODA_OK);
    }
    CHECK(coda_offload_dma_segment(&st_obj, 1u, 3u, 0u, 4u, 1, &ostats) == CODA_ERR_SLAB_FULL);
    CHECK_EQ_U64(st_obj.host_slab_used, 0u);
    CHECK_EQ_U64(st_obj.slot_count, 0u);

    printf("  [PASS] Suite 6: Hybrid 3:1 GDN segment alignment, SWA ring, atomic slab check\n");
    return 1;
}

/* -------------------------------------------------------------------------- */
/* Suite 7: Coda Bit-Exact (0-ULP, memcmp == 0) Sparse-Draft / Full-Verify    */
/* -------------------------------------------------------------------------- */

static int run_bitexact_dtype(coda_dtype_t dtype, const char *label) {
    enum { NUM_PAGES = 16, TOK_PER_PAGE = 4, SEG_PAGES = 4, HEADS = 4, DIM = 16 };
    const size_t es = (dtype == CODA_DTYPE_FP32) ? sizeof(float) : sizeof(double);
    const size_t max_elems = (size_t)TOK_PER_PAGE * HEADS * DIM;
    const size_t max_half = max_elems * es;
    const size_t out_elems = (size_t)HEADS * DIM;
    const size_t out_bytes = out_elems * es;
    const size_t slab_bytes = (size_t)NUM_PAGES * max_half * 2u + 1024u;

    coda_model_cfg_t cfg;
    coda_store_t store;
    coda_store_buffers_t bufs;
    coda_verify_scratch_t vscr;
    coda_draft_stats_t dstats;
    coda_verify_stats_t vstats;
    uint8_t *host_slab = NULL;
    coda_host_slot_t slots[NUM_PAGES];
    coda_page_entry_t pages[NUM_PAGES];
    coda_gdn_state_entry_t gdn_entries[6];
    uint8_t *gdn_states = NULL;
    uint8_t *k_raw[NUM_PAGES];
    uint8_t *v_raw[NUM_PAGES];
    const void *k_ptrs[NUM_PAGES];
    const void *v_ptrs[NUM_PAGES];
    uint32_t tok_counts[NUM_PAGES];
    uint8_t *q_buf = NULL, *ref_out = NULL, *draft_out = NULL, *verify_out = NULL;
    uint8_t *mk = NULL, *mv = NULL, *stage = NULL, *scores = NULL;
    uint8_t *sk = NULL, *sv = NULL;
    uint32_t sel[NUM_PAGES];
    uint64_t rng = UINT64_C(0xA0761D6478BD642F) ^ (uint64_t)dtype;
    uint32_t p, i;
    int mode;

    memset(k_raw, 0, sizeof(k_raw));
    memset(v_raw, 0, sizeof(v_raw));

    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 8u;
    cfg.gdn_per_block = 3u;
    cfg.fa_per_block = 1u;
    cfg.tokens_per_page = TOK_PER_PAGE;
    cfg.pages_per_dma_seg = SEG_PAGES;
    cfg.num_kv_heads = HEADS;
    cfg.head_dim = DIM;
    cfg.dtype = (uint8_t)dtype;

    host_slab = (uint8_t *)calloc(slab_bytes, 1u);
    gdn_states = (uint8_t *)calloc(6u * 128u, 1u);
    q_buf = (uint8_t *)calloc(out_bytes, 1u);
    ref_out = (uint8_t *)calloc(out_bytes, 1u);
    draft_out = (uint8_t *)calloc(out_bytes, 1u);
    verify_out = (uint8_t *)calloc(out_bytes, 1u);
    mk = (uint8_t *)calloc(NUM_PAGES * max_half, 1u);
    mv = (uint8_t *)calloc(NUM_PAGES * max_half, 1u);
    stage = (uint8_t *)calloc(out_bytes, 1u);
    scores = (uint8_t *)calloc(NUM_PAGES * TOK_PER_PAGE * es, 1u);
    sk = (uint8_t *)calloc(max_half, 1u);
    sv = (uint8_t *)calloc(max_half, 1u);
    CHECK(host_slab && gdn_states && q_buf && ref_out && draft_out && verify_out &&
          mk && mv && stage && scores && sk && sv);

    for (i = 0u; i < 6u * 128u; ++i) {
        gdn_states[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
    }
    for (i = 0u; i < out_elems; ++i) {
        double val = (rand_unit(&rng) - 0.5) * 3.0;
        if (dtype == CODA_DTYPE_FP32) { ((float *)q_buf)[i] = (float)val; }
        else { ((double *)q_buf)[i] = val; }
    }
    for (p = 0u; p < NUM_PAGES; ++p) {
        size_t elems;
        tok_counts[p] = (p == NUM_PAGES - 1u) ? 3u : TOK_PER_PAGE; /* uneven tail page! */
        elems = (size_t)tok_counts[p] * HEADS * DIM;
        k_raw[p] = (uint8_t *)calloc(max_half, 1u);
        v_raw[p] = (uint8_t *)calloc(max_half, 1u);
        CHECK(k_raw[p] && v_raw[p]);
        for (i = 0u; i < elems; ++i) {
            double kv = (rand_unit(&rng) - 0.5) * 4.0 + (double)(p % 5u) * 0.25;
            double vv = (rand_unit(&rng) - 0.5) * 5.0 - (double)(p % 7u) * 0.30;
            /* Exercise large-magnitude softmax max-subtraction on page 5 */
            if (p == 5u && i < DIM) { kv = 25.0 + (double)i * 0.1; }
            if (dtype == CODA_DTYPE_FP32) {
                ((float *)k_raw[p])[i] = (float)kv;
                ((float *)v_raw[p])[i] = (float)vv;
            } else {
                ((double *)k_raw[p])[i] = kv;
                ((double *)v_raw[p])[i] = vv;
            }
        }
        k_ptrs[p] = k_raw[p];
        v_ptrs[p] = v_raw[p];
    }

    CHECK(coda_attention_reference(&cfg, NUM_PAGES, tok_counts, k_ptrs, v_ptrs,
                                   q_buf, ref_out, scores, NUM_PAGES * TOK_PER_PAGE) == CODA_OK);

    /* mode 0: full offload (all 16 pages evicted to host RAM)
     * mode 1: mixed (seg 0 mirrored in VRAM CODA_LOC_BOTH, segs 1..3 evicted to host) */
    for (mode = 0; mode < 2; ++mode) {
        uint32_t dk_cases[3] = { 1u, 4u, 8u };
        int di;

        memset(&bufs, 0, sizeof(bufs));
        bufs.host_slab = host_slab;
        bufs.host_slab_bytes = slab_bytes;
        bufs.slots = slots;
        bufs.slot_cap = NUM_PAGES;
        bufs.pages = pages;
        bufs.page_cap = NUM_PAGES;
        bufs.gdn_states = gdn_entries;
        bufs.gdn_state_cap = 6u;
        CHECK(coda_store_init(&store, &cfg, &bufs) == CODA_OK);

        for (i = 0u; i < 3u; ++i) {
            CHECK(coda_register_gdn_state(&store, 7u, i, gdn_states + i * 128u, 128u, NULL) == CODA_OK);
            CHECK(coda_register_gdn_state(&store, 7u, 4u + i, gdn_states + (3u + i) * 128u, 128u, NULL) == CODA_OK);
        }
        for (p = 0u; p < NUM_PAGES; ++p) {
            CHECK(coda_register_vram_page(&store, 7u, 3u, p, tok_counts[p], k_raw[p], v_raw[p], 0) == CODA_OK);
        }
        for (p = 0u; p < NUM_PAGES; p += SEG_PAGES) {
            int evict = (mode == 1 && p == 0u) ? 0 : 1;
            CHECK(coda_offload_dma_segment(&store, 7u, 3u, p, SEG_PAGES, evict, NULL) == CODA_OK);
        }

        vscr.merged_k_buf = mk;
        vscr.merged_v_buf = mv;
        vscr.max_page_half_bytes = max_half;
        vscr.score_buf = scores;
        vscr.score_cap_elems = NUM_PAGES * TOK_PER_PAGE;
        vscr.attn_stage_buf = stage;
        vscr.attn_stage_bytes = out_bytes;

        for (di = 0; di < 3; ++di) {
            uint32_t dk = dk_cases[di];
            memset(draft_out, 0xCC, out_bytes);
            CHECK(coda_sparse_draft_select_and_attn(
                &store, 7u, 3u, NUM_PAGES, dk, (di > 0), (di > 0),
                q_buf, sel, draft_out, scores, NUM_PAGES * TOK_PER_PAGE,
                sk, sv, max_half, &dstats) == CODA_OK);
            CHECK_EQ_U64(dstats.draft_k_pages, dk);
            CHECK(dstats.h2d_bytes_saved > 0u);
            /* Confirm sparse draft really differs from full attention */
            CHECK(memcmp(draft_out, ref_out, out_bytes) != 0);

            memset(verify_out, 0x5A, out_bytes);
            CHECK(coda_full_verify_attention(&store, 7u, 3u, NUM_PAGES, q_buf,
                                             &vscr, verify_out, &vstats) == CODA_OK);
            CHECK_EQ_U64(vstats.rolled_back, 0u);
            CHECK_EQ_U64(vstats.gdn_states_intact, 1u);
            CHECK_EQ_U64(vstats.vram_reused_pages, (mode == 1) ? 4u : 0u);
            CHECK_EQ_U64(vstats.host_fetched_pages, (mode == 1) ? 12u : 16u);
            CHECK_EQ_U64(vstats.host_verified_pages, (mode == 1) ? 12u : 16u);
            /* BIT-EXACT 0-ULP EQUIVALENCE! */
            CHECK(memcmp(verify_out, ref_out, out_bytes) == 0);
            CHECK(coda_verify_gdn_states_intact(&store) == CODA_OK);
        }
    }

    for (p = 0u; p < NUM_PAGES; ++p) { free(k_raw[p]); free(v_raw[p]); }
    free(host_slab); free(gdn_states); free(q_buf); free(ref_out);
    free(draft_out); free(verify_out); free(mk); free(mv);
    free(stage); free(scores); free(sk); free(sv);
    printf("  [PASS] Suite 7 (%s): Sparse draft != full, full verify memcmp == 0 (0 ULP!)\n", label);
    return 1;
}

static int test_suite7_coda_bitexact_both_dtypes(void) {
    return run_bitexact_dtype(CODA_DTYPE_FP32, "FP32") &&
           run_bitexact_dtype(CODA_DTYPE_FP64, "FP64");
}

/* -------------------------------------------------------------------------- */
/* Suite 8: Coda Corruption, Truncation, ABA, GDN Tamper, NaN & Simulator     */
/* -------------------------------------------------------------------------- */

static int all_byte_eq(const uint8_t *buf, size_t len, uint8_t val) {
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (buf[i] != val) {
            return 0;
        }
    }
    return 1;
}

static int test_suite8_rollback_and_simulator(void) {
    enum { NUM_PAGES = 8, TOK = 4, SEG = 4, HEADS = 2, DIM = 8 };
    const size_t half = (size_t)TOK * HEADS * DIM * sizeof(float);
    const size_t full = half * 2u;
    const size_t out_bytes = (size_t)HEADS * DIM * sizeof(float);

    coda_model_cfg_t cfg;
    coda_store_t store;
    coda_store_buffers_t bufs;
    coda_verify_scratch_t vscr;
    coda_verify_stats_t vstats;
    uint8_t host_slab[NUM_PAGES * TOK * HEADS * DIM * 2 * sizeof(float) + 256];
    coda_host_slot_t slots[NUM_PAGES];
    coda_page_entry_t pages[NUM_PAGES];
    coda_gdn_state_entry_t gdn_entries[4];
    uint8_t gdn_state[64];
    float k_data[NUM_PAGES][TOK * HEADS * DIM];
    float v_data[NUM_PAGES][TOK * HEADS * DIM];
    float q_data[HEADS * DIM];
    uint8_t mk[NUM_PAGES * TOK * HEADS * DIM * sizeof(float)];
    uint8_t mv[NUM_PAGES * TOK * HEADS * DIM * sizeof(float)];
    uint8_t stage[HEADS * DIM * sizeof(float)];
    float scores[NUM_PAGES * TOK];
    uint8_t out_attn[HEADS * DIM * sizeof(float)];
    uint8_t dst_k[TOK * HEADS * DIM * sizeof(float)];
    uint8_t dst_v[TOK * HEADS * DIM * sizeof(float)];
    uint32_t p, i;
    uint8_t saved_byte;
    coda_host_slot_t saved_slot;
    coda_sim_cfg_t scfg;
    coda_sim_result_t sres1, sres2;

    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 4u;
    cfg.gdn_per_block = 3u;
    cfg.fa_per_block = 1u;
    cfg.tokens_per_page = TOK;
    cfg.pages_per_dma_seg = SEG;
    cfg.num_kv_heads = HEADS;
    cfg.head_dim = DIM;
    cfg.dtype = (uint8_t)CODA_DTYPE_FP32;

    memset(&bufs, 0, sizeof(bufs));
    bufs.host_slab = host_slab;
    bufs.host_slab_bytes = sizeof(host_slab);
    bufs.slots = slots;
    bufs.slot_cap = NUM_PAGES;
    bufs.pages = pages;
    bufs.page_cap = NUM_PAGES;
    bufs.gdn_states = gdn_entries;
    bufs.gdn_state_cap = 4u;
    CHECK(coda_store_init(&store, &cfg, &bufs) == CODA_OK);

    for (i = 0u; i < sizeof(gdn_state); ++i) { gdn_state[i] = (uint8_t)(i + 11u); }
    CHECK(coda_register_gdn_state(&store, 42u, 0u, gdn_state, sizeof(gdn_state), NULL) == CODA_OK);

    for (i = 0u; i < HEADS * DIM; ++i) { q_data[i] = 0.1f * (float)(i + 1u); }
    for (p = 0u; p < NUM_PAGES; ++p) {
        for (i = 0u; i < TOK * HEADS * DIM; ++i) {
            k_data[p][i] = 0.05f * (float)((i + p * 7u) % 23u) - 0.5f;
            v_data[p][i] = 0.04f * (float)((i + p * 5u) % 19u) - 0.4f;
        }
        CHECK(coda_register_vram_page(&store, 42u, 3u, p, TOK, k_data[p], v_data[p], 0) == CODA_OK);
    }
    CHECK(coda_offload_dma_segment(&store, 42u, 3u, 0u, 4u, 1, NULL) == CODA_OK);
    CHECK(coda_offload_dma_segment(&store, 42u, 3u, 4u, 4u, 1, NULL) == CODA_OK);

    vscr.merged_k_buf = mk;
    vscr.merged_v_buf = mv;
    vscr.max_page_half_bytes = half;
    vscr.score_buf = scores;
    vscr.score_cap_elems = NUM_PAGES * TOK;
    vscr.attn_stage_buf = stage;
    vscr.attn_stage_bytes = out_bytes;

    /* 1. Single-bit payload corruption on LAST page (tests full rollback!) */
    memset(out_attn, 0xA5, out_bytes);
    saved_byte = host_slab[slots[NUM_PAGES - 1u].payload_offset + 17u];
    host_slab[slots[NUM_PAGES - 1u].payload_offset + 17u] ^= 0x01u;
    CHECK(coda_full_verify_attention(&store, 42u, 3u, NUM_PAGES, q_data,
                                     &vscr, out_attn, &vstats) == CODA_ERR_INTEGRITY_MISMATCH);
    CHECK_EQ_U64(vstats.rolled_back, 1u);
    CHECK(all_byte_eq(out_attn, out_bytes, 0xA5u));
    host_slab[slots[NUM_PAGES - 1u].payload_offset + 17u] = saved_byte;

    /* 2. Slot magic corruption */
    memset(out_attn, 0xA5, out_bytes);
    saved_slot = slots[2];
    slots[2].magic ^= 0xFFu;
    CHECK(coda_full_verify_attention(&store, 42u, 3u, NUM_PAGES, q_data,
                                     &vscr, out_attn, &vstats) == CODA_ERR_INTEGRITY_MISMATCH);
    CHECK_EQ_U64(vstats.rolled_back, 1u);
    CHECK(all_byte_eq(out_attn, out_bytes, 0xA5u));
    slots[2] = saved_slot;

    /* 3. Truncated stored payload_bytes + short wire DMA read */
    memset(out_attn, 0xA5, out_bytes);
    saved_slot = slots[3];
    slots[3].payload_bytes -= 4u;
    CHECK(coda_full_verify_attention(&store, 42u, 3u, NUM_PAGES, q_data,
                                     &vscr, out_attn, &vstats) == CODA_ERR_TRUNCATED_PAGE);
    CHECK_EQ_U64(vstats.rolled_back, 1u);
    CHECK(all_byte_eq(out_attn, out_bytes, 0xA5u));
    slots[3] = saved_slot;

    memset(dst_k, 0x5B, half);
    memset(dst_v, 0x5B, half);
    CHECK(coda_fetch_page_verified(&store, 42u, 3u, 3u, full - 1u, dst_k, dst_v, half) == CODA_ERR_TRUNCATED_PAGE);
    CHECK(all_byte_eq(dst_k, half, 0x5Bu) && all_byte_eq(dst_v, half, 0x5Bu));

    /* 4. ABA metadata mismatch (EVEN WITH RECOMPUTED VALID FNV-1a64 DIGEST!) */
    for (i = 0u; i < 4u; ++i) {
        memset(out_attn, 0xA5, out_bytes);
        saved_slot = slots[1];
        if (i == 0u) { slots[1].generation += 1u; }
        else if (i == 1u) { slots[1].seq_id += 1u; }
        else if (i == 2u) { slots[1].layer_idx += 1u; }
        else { slots[1].page_idx += 1u; }
        slots[1].fnv1a_digest = coda_compute_slot_digest(
            &slots[1], host_slab + slots[1].payload_offset, full);
        CHECK(coda_full_verify_attention(&store, 42u, 3u, NUM_PAGES, q_data,
                                         &vscr, out_attn, &vstats) == CODA_ERR_ABA_MISMATCH);
        CHECK_EQ_U64(vstats.rolled_back, 1u);
        CHECK(all_byte_eq(out_attn, out_bytes, 0xA5u));
        slots[1] = saved_slot;
    }

    /* 5. NaN injected into host slab WITH recomputed valid FNV-1a64 digest */
    {
        float nan_val = (float)sqrt(-1.0);
        uint8_t saved_f[4];
        memset(out_attn, 0xA5, out_bytes);
        saved_slot = slots[0];
        memcpy(saved_f, host_slab + slots[0].payload_offset, 4u);
        memcpy(host_slab + slots[0].payload_offset, &nan_val, 4u);
        slots[0].fnv1a_digest = coda_compute_slot_digest(
            &slots[0], host_slab + slots[0].payload_offset, full);
        CHECK(coda_full_verify_attention(&store, 42u, 3u, NUM_PAGES, q_data,
                                         &vscr, out_attn, &vstats) == CODA_ERR_NON_FINITE);
        CHECK_EQ_U64(vstats.rolled_back, 1u);
        CHECK(all_byte_eq(out_attn, out_bytes, 0xA5u));
        memcpy(host_slab + slots[0].payload_offset, saved_f, 4u);
        slots[0] = saved_slot;
    }

    /* 6. Pinned on-device GDN state tampering caught before output commit */
    memset(out_attn, 0xA5, out_bytes);
    gdn_state[7] ^= 0x80u;
    CHECK(coda_full_verify_attention(&store, 42u, 3u, NUM_PAGES, q_data,
                                     &vscr, out_attn, &vstats) == CODA_ERR_GDN_STATE_CORRUPTED);
    CHECK_EQ_U64(vstats.gdn_states_intact, 0u);
    CHECK_EQ_U64(vstats.rolled_back, 1u);
    CHECK(all_byte_eq(out_attn, out_bytes, 0xA5u));
    gdn_state[7] ^= 0x80u;

    /* 7. Recovery succeeds cleanly once state is intact again! */
    CHECK(coda_full_verify_attention(&store, 42u, 3u, NUM_PAGES, q_data,
                                     &vscr, out_attn, &vstats) == CODA_OK);
    CHECK_EQ_U64(vstats.rolled_back, 0u);
    CHECK_EQ_U64(vstats.gdn_states_intact, 1u);

    /* 8. Coda Pillars 2 & 3 analytical bandwidth/batch simulator [MODEL_ASSUMPTION] */
    memset(&scfg, 0, sizeof(scfg));
    scfg.kv_total_bytes = 256.0 * 1024.0 * 1024.0; /* 256 MiB host KV [MODEL_ASSUMPTION] */
    scfg.sparse_vram_frac = 0.125;                 /* 12.5% resident [MODEL_ASSUMPTION] */
    scfg.draft_accept_tokens = 4.0;                /* [MODEL_ASSUMPTION] */
    scfg.pcie_h2d_gbps = 24.0;                     /* [MODEL_ASSUMPTION] */
    scfg.draft_compute_ms = 2.0;                   /* [MODEL_ASSUMPTION] */
    scfg.verify_compute_ms = 4.0;                  /* [MODEL_ASSUMPTION] */
    scfg.pipeline_overlap_frac = 0.0;
    scfg.h2d_queue_util = 0.40;
    scfg.pending_draft_reqs = 2u;
    scfg.pending_verify_reqs = 2u;
    CHECK(coda_simulate_step(&scfg, &sres1) == CODA_OK);
    CHECK(sres1.h2d_traffic_reduction_x > 4.0);
    CHECK(sres1.action == CODA_SCHED_VERIFY_BATCH);

    scfg.pipeline_overlap_frac = 0.50;
    CHECK(coda_simulate_step(&scfg, &sres2) == CODA_OK);
    CHECK(sres2.sim_speedup_x > sres1.sim_speedup_x);
    CHECK(sres2.action == CODA_SCHED_MIXED_PREFETCH);

    scfg.h2d_queue_util = 0.90;
    CHECK(coda_simulate_step(&scfg, &sres2) == CODA_OK);
    CHECK(sres2.action == CODA_SCHED_DRAFT_BATCH);

    scfg.sparse_vram_frac = 1.0; /* invalid */
    CHECK(coda_simulate_step(&scfg, &sres2) == CODA_ERR_INVALID_ARG);

    printf("  [SIM][MODEL_ASSUMPTION] Coda 256 MiB KV, 4 tok/verify @ 24 GB/s: "
           "%.2fx H2D reduction, %.2fx speedup (no-overlap)\n",
           sres1.h2d_traffic_reduction_x, sres1.sim_speedup_x);
    printf("  [PASS] Suite 8: Corruption, truncation, ABA, NaN, GDN tamper rollback + sim\n");
    return 1;
}

int main(void) {
    int ok = 1;
    printf("BigRabbit (arXiv:2612.22935v2) + Coda (arXiv:2612.22688) C99 Oracle Tests\n");
    printf("-------------------------------------------------------------------------\n");
    ok = test_suite1_profiles_and_conservation() && ok;
    ok = test_suite2_fail_closed_atomicity() && ok;
    ok = test_suite3_zero_copy_and_no_fragmentation() && ok;
    ok = test_suite4_randomized_stress_all_profiles() && ok;
    ok = test_suite5_moe_batching_policy() && ok;
    ok = test_suite6_coda_gdn_alignment() && ok;
    ok = test_suite7_coda_bitexact_both_dtypes() && ok;
    ok = test_suite8_rollback_and_simulator() && ok;
    printf("-------------------------------------------------------------------------\n");
    printf("Result: %s | assertions=%" PRIu64 " | failures=%" PRIu64 "\n",
           (ok && g_failures == 0u) ? "PASS" : "FAIL", g_assertions, g_failures);
    return (ok && g_failures == 0u) ? 0 : 1;
}
