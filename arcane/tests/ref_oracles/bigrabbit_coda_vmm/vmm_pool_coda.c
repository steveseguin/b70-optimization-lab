/*
 * SPDX-License-Identifier: MIT-0
 *
 * vmm_pool_coda.c — Pure ISO C99 Reference Oracle & Simulator for:
 *   1. BigRabbit (arXiv:2612.22935v2) zero-copy VMM KV <-> Expert pool resizer
 *      and 2-parameter right-sized MoE batching policy.
 *   2. Coda (arXiv:2612.22688) lossless sparse-draft / full-verify hierarchical
 *      KV offload aligned to hybrid 3:1 GDN recurrent blocks.
 *
 * Zero external dependencies. Zero heap allocations (malloc/calloc/realloc/free
 * are intentionally never called). Fail-closed atomicity on every mutating API.
 */

#include "vmm_pool_coda.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/* -------------------------------------------------------------------------- */
/* Overflow-safe integer & hashing helpers                                    */
/* -------------------------------------------------------------------------- */

static int add_u32_checked(uint32_t a, uint32_t b, uint32_t *out) {
    if (a > UINT32_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int add_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int mul_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int add_size_checked(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int mul_size_checked(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int is_pow2_u32(uint32_t x) {
    return (x != 0u) && ((x & (x - 1u)) == 0u);
}

static void put_le32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_le64(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
    dst[4] = (uint8_t)((v >> 32) & 0xFFu);
    dst[5] = (uint8_t)((v >> 40) & 0xFFu);
    dst[6] = (uint8_t)((v >> 48) & 0xFFu);
    dst[7] = (uint8_t)((v >> 56) & 0xFFu);
}

uint64_t br_coda_fnv1a64_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t i;
    if (p == NULL && len > 0u) {
        return h;
    }
    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(0x100000001b3);
    }
    return h;
}

uint64_t br_coda_fnv1a64(const void *data, size_t len) {
    return br_coda_fnv1a64_update(UINT64_C(0xcbf29ce484222325), data, len);
}

static uint64_t hash_u32_le(uint64_t h, uint32_t v) {
    uint8_t b[4];
    put_le32(b, v);
    return br_coda_fnv1a64_update(h, b, sizeof(b));
}

static uint64_t hash_u64_le(uint64_t h, uint64_t v) {
    uint8_t b[8];
    put_le64(b, v);
    return br_coda_fnv1a64_update(h, b, sizeof(b));
}

static uint64_t hash_u8(uint64_t h, uint8_t v) {
    return br_coda_fnv1a64_update(h, &v, 1u);
}

/* -------------------------------------------------------------------------- */
/* Part 1: BigRabbit Zero-Copy VMM KV <-> Expert Pool Resizer                 */
/* -------------------------------------------------------------------------- */

const char *br_status_str(br_status_t st) {
    switch (st) {
        case BR_OK:                      return "BR_OK";
        case BR_ERR_INVALID_ARG:         return "BR_ERR_INVALID_ARG";
        case BR_ERR_UNINITIALIZED:       return "BR_ERR_UNINITIALIZED";
        case BR_ERR_OVERFLOW:            return "BR_ERR_OVERFLOW";
        case BR_ERR_BUDGET_EXCEEDED:     return "BR_ERR_BUDGET_EXCEEDED";
        case BR_ERR_QUOTA_EXCEEDED:      return "BR_ERR_QUOTA_EXCEEDED";
        case BR_ERR_OOM:                 return "BR_ERR_OOM";
        case BR_ERR_PINNED_EVICTION:     return "BR_ERR_PINNED_EVICTION";
        case BR_ERR_EVICTION_DISALLOWED: return "BR_ERR_EVICTION_DISALLOWED";
        case BR_ERR_VA_OVERLAP:          return "BR_ERR_VA_OVERLAP";
        case BR_ERR_RANGE_TABLE_FULL:    return "BR_ERR_RANGE_TABLE_FULL";
        case BR_ERR_RANGE_NOT_FOUND:     return "BR_ERR_RANGE_NOT_FOUND";
        case BR_ERR_ABA_MISMATCH:        return "BR_ERR_ABA_MISMATCH";
        case BR_ERR_DOUBLE_FREE:         return "BR_ERR_DOUBLE_FREE";
        case BR_ERR_LEAK_DETECTED:       return "BR_ERR_LEAK_DETECTED";
        case BR_ERR_INVARIANT_BROKEN:    return "BR_ERR_INVARIANT_BROKEN";
        case BR_ERR_BAD_STATE:           return "BR_ERR_BAD_STATE";
    }
    return "BR_ERR_UNKNOWN";
}

br_status_t br_get_gpu_profile(br_gpu_sku_t sku, br_gpu_profile_t *out) {
    const uint32_t slab_bytes = 4u * 1024u * 1024u; /* [MODEL_ASSUMPTION]: 4 MiB slab */
    if (out == NULL) {
        return BR_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->sku = sku;
    out->page_bytes = slab_bytes;
    switch (sku) {
        case BR_SKU_B580_12GIB:
            out->name = "Arc B580 12 GiB [MODEL_ASSUMPTION geometry]";
            out->total_vram_mib = 12u * 1024u;
            out->k2_red_headroom_mib = 640u;
            out->pcie_h2d_gbps = 24.0; /* [MODEL_ASSUMPTION] */
            break;
        case BR_SKU_B50_16GIB:
            out->name = "Arc Pro B50 16 GiB [MODEL_ASSUMPTION geometry]";
            out->total_vram_mib = 16u * 1024u;
            out->k2_red_headroom_mib = 640u;
            out->pcie_h2d_gbps = 24.0; /* [MODEL_ASSUMPTION] */
            break;
        case BR_SKU_B60_24GIB:
            out->name = "Arc Pro B60 24 GiB [MODEL_ASSUMPTION geometry]";
            out->total_vram_mib = 24u * 1024u;
            out->k2_red_headroom_mib = 1536u;
            out->pcie_h2d_gbps = 24.0; /* [MODEL_ASSUMPTION] */
            break;
        case BR_SKU_B70_32GIB:
            out->name = "Arc B70 32 GiB (1x) [MODEL_ASSUMPTION geometry]";
            out->total_vram_mib = 32u * 1024u;
            out->k2_red_headroom_mib = 1536u;
            out->pcie_h2d_gbps = 28.0; /* [MODEL_ASSUMPTION] */
            break;
        default:
            return BR_ERR_INVALID_ARG;
    }
    out->raw_pages = (out->total_vram_mib / 4u);
    out->usable_pages = ((out->total_vram_mib - out->k2_red_headroom_mib) / 4u);
    return BR_OK;
}

static int br_pool_ready(const br_pool_t *pool) {
    return (pool != NULL) && (pool->initialized == 1) && (pool->magic == BR_POOL_MAGIC);
}

static int br_valid_arena(br_arena_t arena) {
    return (arena == BR_ARENA_KV) || (arena == BR_ARENA_EXPERT);
}

static uint32_t *br_arena_va_map(const br_pool_t *pool, br_arena_t arena) {
    return (arena == BR_ARENA_KV) ? pool->bufs.kv_va_to_phys : pool->bufs.expert_va_to_phys;
}

static uint32_t br_arena_va_cap(const br_pool_t *pool, br_arena_t arena) {
    return (arena == BR_ARENA_KV) ? pool->cfg.kv_va_cap : pool->cfg.expert_va_cap;
}

static uint32_t *br_arena_pages_ptr(br_pool_t *pool, br_arena_t arena) {
    return (arena == BR_ARENA_KV) ? &pool->kv_pages : &pool->expert_pages;
}

static uint32_t *br_arena_quota_ptr(br_pool_t *pool, br_arena_t arena) {
    return (arena == BR_ARENA_KV) ? &pool->kv_quota : &pool->expert_quota;
}

static uint32_t *br_arena_pinned_ptr(br_pool_t *pool, br_arena_t arena) {
    return (arena == BR_ARENA_KV) ? &pool->kv_pinned_pages : &pool->expert_pinned_pages;
}

static uint8_t br_arena_state(br_arena_t arena) {
    return (arena == BR_ARENA_KV) ? (uint8_t)BR_PAGE_KV : (uint8_t)BR_PAGE_EXPERT;
}

static br_status_t br_fail(br_pool_t *pool, br_status_t st) {
    if (br_pool_ready(pool)) {
        pool->total_rejected_ops += 1u;
    }
    return st;
}

static int br_check_va_disjoint(const br_pool_cfg_t *cfg) {
    uint64_t kv_span, ex_span, kv_end, ex_end;
    if (!mul_u64_checked((uint64_t)cfg->kv_va_cap, (uint64_t)cfg->page_bytes, &kv_span)) {
        return 0;
    }
    if (!mul_u64_checked((uint64_t)cfg->expert_va_cap, (uint64_t)cfg->page_bytes, &ex_span)) {
        return 0;
    }
    if (!add_u64_checked(cfg->kv_va_base_bytes, kv_span, &kv_end)) {
        return 0;
    }
    if (!add_u64_checked(cfg->expert_va_base_bytes, ex_span, &ex_end)) {
        return 0;
    }
    if ((cfg->kv_va_base_bytes % cfg->page_bytes) != 0u) {
        return 0;
    }
    if ((cfg->expert_va_base_bytes % cfg->page_bytes) != 0u) {
        return 0;
    }
    if (kv_end <= cfg->expert_va_base_bytes || ex_end <= cfg->kv_va_base_bytes) {
        return 1;
    }
    return 0;
}

static int br_find_range_index(const br_pool_t *pool, uint32_t range_id) {
    uint32_t i;
    if (range_id == 0u) {
        return -1;
    }
    for (i = 0u; i < pool->cfg.range_cap; ++i) {
        if (pool->bufs.ranges[i].active && pool->bufs.ranges[i].range_id == range_id) {
            return (int)i;
        }
    }
    return -1;
}

static int br_find_free_range_slot(const br_pool_t *pool) {
    uint32_t i;
    for (i = 0u; i < pool->cfg.range_cap; ++i) {
        if (!pool->bufs.ranges[i].active) {
            return (int)i;
        }
    }
    return -1;
}

static int br_find_contiguous_va_run(const uint32_t *va_map,
                                     uint32_t va_cap,
                                     uint32_t count,
                                     uint32_t *out_start) {
    uint32_t i = 0u;
    uint32_t run = 0u;
    uint32_t start = 0u;
    if (count == 0u || count > va_cap) {
        return 0;
    }
    for (i = 0u; i < va_cap; ++i) {
        if (va_map[i] == BR_INVALID_IDX) {
            if (run == 0u) {
                start = i;
            }
            run += 1u;
            if (run == count) {
                *out_start = start;
                return 1;
            }
        } else {
            run = 0u;
        }
    }
    return 0;
}

static uint32_t br_count_evictable_in_arena(const br_pool_t *pool, br_arena_t arena) {
    uint32_t i;
    uint32_t count = 0u;
    uint8_t st = br_arena_state(arena);
    for (i = 0u; i < pool->cfg.total_pages; ++i) {
        const br_phys_page_t *p = &pool->bufs.phys_pages[i];
        if (p->state == st && (p->flags & BR_PAGE_FLAG_PINNED) == 0u) {
            if (p->range_id == 0u) {
                count += 1u;
            } else {
                int ridx = br_find_range_index(pool, p->range_id);
                if (ridx >= 0 && !pool->bufs.ranges[ridx].pinned) {
                    count += 1u;
                }
            }
        }
    }
    return count;
}

/* Deterministically pick one unpinned victim page in `arena`:
 * either a standalone unpinned page or the tail page of an unpinned range,
 * minimizing (last_touch_tick, phys_id). */
static int br_pick_victim_page(const br_pool_t *pool, br_arena_t arena, uint32_t *out_phys) {
    uint32_t i;
    int found = 0;
    uint64_t best_tick = 0u;
    uint32_t best_phys = 0u;
    uint8_t st = br_arena_state(arena);
    const uint32_t *va_map = br_arena_va_map(pool, arena);

    /* Standalone unpinned pages */
    for (i = 0u; i < pool->cfg.total_pages; ++i) {
        const br_phys_page_t *p = &pool->bufs.phys_pages[i];
        if (p->state == st && p->range_id == 0u &&
            (p->flags & BR_PAGE_FLAG_PINNED) == 0u) {
            if (!found || p->last_touch_tick < best_tick ||
                (p->last_touch_tick == best_tick && p->phys_id < best_phys)) {
                found = 1;
                best_tick = p->last_touch_tick;
                best_phys = p->phys_id;
            }
        }
    }

    /* Tail pages of unpinned active ranges (preserves contiguous invariants) */
    for (i = 0u; i < pool->cfg.range_cap; ++i) {
        const br_va_range_t *r = &pool->bufs.ranges[i];
        if (r->active && r->arena == (uint8_t)arena && !r->pinned && r->page_count > 0u) {
            uint32_t tail_va = r->va_start + (r->page_count - 1u);
            uint32_t pid = va_map[tail_va];
            const br_phys_page_t *p = &pool->bufs.phys_pages[pid];
            if ((p->flags & BR_PAGE_FLAG_PINNED) == 0u) {
                if (!found || p->last_touch_tick < best_tick ||
                    (p->last_touch_tick == best_tick && p->phys_id < best_phys)) {
                    found = 1;
                    best_tick = p->last_touch_tick;
                    best_phys = p->phys_id;
                }
            }
        }
    }

    if (found) {
        *out_phys = best_phys;
    }
    return found;
}

static void br_detach_victim_to_free(br_pool_t *pool,
                                     br_arena_t arena,
                                     uint32_t phys_id,
                                     int record_kv_backup) {
    br_phys_page_t *p = &pool->bufs.phys_pages[phys_id];
    uint32_t *va_map = br_arena_va_map(pool, arena);
    uint32_t *arena_pages = br_arena_pages_ptr(pool, arena);
    uint32_t va = p->va_page_idx;

    if (p->range_id != 0u) {
        int ridx = br_find_range_index(pool, p->range_id);
        if (ridx >= 0) {
            br_va_range_t *r = &pool->bufs.ranges[ridx];
            r->page_count -= 1u;
            if (r->page_count == 0u) {
                r->active = 0u;
                r->generation = pool->next_generation++;
                pool->active_ranges -= 1u;
            }
        }
    }

    va_map[va] = BR_INVALID_IDX;
    p->state = (uint8_t)BR_PAGE_FREE;
    p->va_page_idx = BR_INVALID_IDX;
    p->owner_id = 0u;
    p->range_id = 0u;
    p->flags = 0u;
    p->map_offset_bytes = 0u; /* Trap #2: always 0 */
    p->generation = pool->next_generation++;
    if (record_kv_backup && arena == BR_ARENA_KV) {
        p->host_backup_tag = pool->next_backup_tag++;
        pool->total_paused_kv_pages += 1u;
    } else if (arena == BR_ARENA_EXPERT) {
        pool->total_evicted_expert_pages += 1u;
    }
    *arena_pages -= 1u;
    pool->bufs.free_stack[pool->free_count++] = phys_id;
}

br_status_t br_pool_init(br_pool_t *pool,
                         const br_pool_cfg_t *cfg,
                         const br_pool_buffers_t *bufs) {
    uint32_t quota_sum;
    uint32_t i;

    if (pool == NULL || cfg == NULL || bufs == NULL) {
        return BR_ERR_INVALID_ARG;
    }
    if (cfg->total_pages == 0u || cfg->range_cap == 0u) {
        return BR_ERR_INVALID_ARG;
    }
    if (!is_pow2_u32(cfg->page_bytes) || cfg->page_bytes < 4096u) {
        return BR_ERR_INVALID_ARG;
    }
    if (cfg->kv_va_cap < cfg->total_pages || cfg->expert_va_cap < cfg->total_pages) {
        return BR_ERR_INVALID_ARG;
    }
    if (!add_u32_checked(cfg->initial_kv_quota, cfg->initial_expert_quota, &quota_sum)) {
        return BR_ERR_OVERFLOW;
    }
    if (quota_sum > cfg->total_pages) {
        return BR_ERR_BUDGET_EXCEEDED;
    }
    if (!br_check_va_disjoint(cfg)) {
        return BR_ERR_VA_OVERLAP;
    }
    if (bufs->phys_pages == NULL || bufs->free_stack == NULL ||
        bufs->kv_va_to_phys == NULL || bufs->expert_va_to_phys == NULL ||
        bufs->ranges == NULL) {
        return BR_ERR_INVALID_ARG;
    }

    memset(pool, 0, sizeof(*pool));
    pool->magic = BR_POOL_MAGIC;
    pool->initialized = 1;
    pool->cfg = *cfg;
    pool->bufs = *bufs;
    pool->kv_quota = cfg->initial_kv_quota;
    pool->expert_quota = cfg->initial_expert_quota;
    pool->free_count = cfg->total_pages;
    pool->next_range_id = 1u;
    pool->tick = 1u;
    pool->next_generation = 1u;
    pool->next_backup_tag = 1u;

    for (i = 0u; i < cfg->total_pages; ++i) {
        br_phys_page_t *p = &bufs->phys_pages[i];
        memset(p, 0, sizeof(*p));
        p->phys_id = i;
        p->map_offset_bytes = 0u; /* Trap #2: always 0 */
        p->va_page_idx = BR_INVALID_IDX;
        p->state = (uint8_t)BR_PAGE_FREE;
        bufs->free_stack[i] = (cfg->total_pages - 1u) - i;
    }
    for (i = 0u; i < cfg->kv_va_cap; ++i) {
        bufs->kv_va_to_phys[i] = BR_INVALID_IDX;
    }
    for (i = 0u; i < cfg->expert_va_cap; ++i) {
        bufs->expert_va_to_phys[i] = BR_INVALID_IDX;
    }
    memset(bufs->ranges, 0, (size_t)cfg->range_cap * sizeof(br_va_range_t));

    return BR_OK;
}

br_status_t br_pool_alloc_pages(br_pool_t *pool,
                                br_arena_t arena,
                                uint32_t page_count,
                                uint32_t owner_id,
                                int pinned,
                                uint32_t *out_va_indices,
                                uint64_t *out_generations) {
    uint32_t *arena_pages;
    uint32_t *arena_quota;
    uint32_t *arena_pinned;
    uint32_t *va_map;
    uint32_t va_cap;
    uint32_t new_used;
    uint32_t free_va_found = 0u;
    uint32_t i;
    uint32_t alloc_idx;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (!br_valid_arena(arena) || page_count == 0u || out_va_indices == NULL) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }

    arena_pages = br_arena_pages_ptr(pool, arena);
    arena_quota = br_arena_quota_ptr(pool, arena);
    arena_pinned = br_arena_pinned_ptr(pool, arena);
    va_map = br_arena_va_map(pool, arena);
    va_cap = br_arena_va_cap(pool, arena);

    if (!add_u32_checked(*arena_pages, page_count, &new_used)) {
        return br_fail(pool, BR_ERR_OVERFLOW);
    }
    if (new_used > *arena_quota) {
        return br_fail(pool, BR_ERR_QUOTA_EXCEEDED);
    }
    if (page_count > pool->free_count) {
        return br_fail(pool, BR_ERR_OOM);
    }
    /* Precheck VA slot availability before mutating anything. */
    for (i = 0u; i < va_cap && free_va_found < page_count; ++i) {
        if (va_map[i] == BR_INVALID_IDX) {
            free_va_found += 1u;
        }
    }
    if (free_va_found < page_count) {
        return br_fail(pool, BR_ERR_OOM);
    }

    alloc_idx = 0u;
    for (i = 0u; i < va_cap && alloc_idx < page_count; ++i) {
        if (va_map[i] == BR_INVALID_IDX) {
            uint32_t pid = pool->bufs.free_stack[--pool->free_count];
            br_phys_page_t *p = &pool->bufs.phys_pages[pid];
            va_map[i] = pid;
            p->state = br_arena_state(arena);
            p->map_offset_bytes = 0u;
            p->va_page_idx = i;
            p->owner_id = owner_id;
            p->range_id = 0u;
            p->flags = pinned ? BR_PAGE_FLAG_PINNED : 0u;
            p->generation = pool->next_generation++;
            p->last_touch_tick = pool->tick++;
            p->host_backup_tag = 0u;
            out_va_indices[alloc_idx] = i;
            if (out_generations != NULL) {
                out_generations[alloc_idx] = p->generation;
            }
            alloc_idx += 1u;
        }
    }
    *arena_pages += page_count;
    if (pinned) {
        *arena_pinned += page_count;
    }
    return BR_OK;
}

br_status_t br_pool_free_page(br_pool_t *pool,
                              br_arena_t arena,
                              uint32_t va_page_idx,
                              uint64_t expected_gen) {
    uint32_t *va_map;
    uint32_t va_cap;
    uint32_t pid;
    br_phys_page_t *p;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (!br_valid_arena(arena)) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }
    va_map = br_arena_va_map(pool, arena);
    va_cap = br_arena_va_cap(pool, arena);
    if (va_page_idx >= va_cap) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }
    pid = va_map[va_page_idx];
    if (pid == BR_INVALID_IDX) {
        return br_fail(pool, BR_ERR_DOUBLE_FREE);
    }
    if (pid >= pool->cfg.total_pages) {
        return br_fail(pool, BR_ERR_INVARIANT_BROKEN);
    }
    p = &pool->bufs.phys_pages[pid];
    if (p->state != br_arena_state(arena) || p->va_page_idx != va_page_idx) {
        return br_fail(pool, BR_ERR_INVARIANT_BROKEN);
    }
    if (p->generation != expected_gen) {
        return br_fail(pool, BR_ERR_ABA_MISMATCH);
    }
    if (p->range_id != 0u) {
        return br_fail(pool, BR_ERR_BAD_STATE);
    }
    if ((p->flags & BR_PAGE_FLAG_PINNED) != 0u) {
        return br_fail(pool, BR_ERR_PINNED_EVICTION);
    }

    va_map[va_page_idx] = BR_INVALID_IDX;
    p->state = (uint8_t)BR_PAGE_FREE;
    p->va_page_idx = BR_INVALID_IDX;
    p->owner_id = 0u;
    p->flags = 0u;
    p->map_offset_bytes = 0u;
    p->generation = pool->next_generation++;
    p->host_backup_tag = 0u;
    *br_arena_pages_ptr(pool, arena) -= 1u;
    pool->bufs.free_stack[pool->free_count++] = pid;
    return BR_OK;
}

br_status_t br_pool_set_page_pinned(br_pool_t *pool,
                                    br_arena_t arena,
                                    uint32_t va_page_idx,
                                    uint64_t expected_gen,
                                    int pinned) {
    uint32_t *va_map;
    uint32_t pid;
    br_phys_page_t *p;
    uint32_t *arena_pinned;
    int cur_pinned;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (!br_valid_arena(arena) || va_page_idx >= br_arena_va_cap(pool, arena)) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }
    va_map = br_arena_va_map(pool, arena);
    pid = va_map[va_page_idx];
    if (pid == BR_INVALID_IDX || pid >= pool->cfg.total_pages) {
        return br_fail(pool, BR_ERR_RANGE_NOT_FOUND);
    }
    p = &pool->bufs.phys_pages[pid];
    if (p->generation != expected_gen) {
        return br_fail(pool, BR_ERR_ABA_MISMATCH);
    }
    if (p->range_id != 0u) {
        return br_fail(pool, BR_ERR_BAD_STATE);
    }
    cur_pinned = ((p->flags & BR_PAGE_FLAG_PINNED) != 0u) ? 1 : 0;
    arena_pinned = br_arena_pinned_ptr(pool, arena);
    if (pinned && !cur_pinned) {
        p->flags |= BR_PAGE_FLAG_PINNED;
        *arena_pinned += 1u;
    } else if (!pinned && cur_pinned) {
        p->flags &= (uint8_t)(~BR_PAGE_FLAG_PINNED);
        *arena_pinned -= 1u;
    }
    return BR_OK;
}

br_status_t br_pool_touch_page(br_pool_t *pool,
                               br_arena_t arena,
                               uint32_t va_page_idx,
                               uint64_t expected_gen) {
    uint32_t *va_map;
    uint32_t pid;
    br_phys_page_t *p;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (!br_valid_arena(arena) || va_page_idx >= br_arena_va_cap(pool, arena)) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }
    va_map = br_arena_va_map(pool, arena);
    pid = va_map[va_page_idx];
    if (pid == BR_INVALID_IDX || pid >= pool->cfg.total_pages) {
        return br_fail(pool, BR_ERR_RANGE_NOT_FOUND);
    }
    p = &pool->bufs.phys_pages[pid];
    if (p->generation != expected_gen) {
        return br_fail(pool, BR_ERR_ABA_MISMATCH);
    }
    p->last_touch_tick = pool->tick++;
    return BR_OK;
}

static br_status_t br_map_range_internal(br_pool_t *pool,
                                         br_arena_t arena,
                                         int explicit_va,
                                         uint32_t requested_va_start,
                                         uint32_t page_count,
                                         uint32_t owner_id,
                                         int pinned,
                                         br_range_handle_t *out_handle) {
    uint32_t *arena_pages;
    uint32_t *arena_quota;
    uint32_t *arena_pinned;
    uint32_t *va_map;
    uint32_t va_cap;
    uint32_t new_used;
    uint32_t va_start = 0u;
    uint32_t va_end = 0u;
    uint32_t i;
    int ridx;
    uint32_t rid;
    uint64_t rgen;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (!br_valid_arena(arena) || page_count == 0u || out_handle == NULL) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }

    arena_pages = br_arena_pages_ptr(pool, arena);
    arena_quota = br_arena_quota_ptr(pool, arena);
    arena_pinned = br_arena_pinned_ptr(pool, arena);
    va_map = br_arena_va_map(pool, arena);
    va_cap = br_arena_va_cap(pool, arena);

    if (!add_u32_checked(*arena_pages, page_count, &new_used)) {
        return br_fail(pool, BR_ERR_OVERFLOW);
    }
    if (new_used > *arena_quota) {
        return br_fail(pool, BR_ERR_QUOTA_EXCEEDED);
    }
    if (page_count > pool->free_count) {
        return br_fail(pool, BR_ERR_OOM);
    }
    ridx = br_find_free_range_slot(pool);
    if (ridx < 0) {
        return br_fail(pool, BR_ERR_RANGE_TABLE_FULL);
    }

    if (explicit_va) {
        if (!add_u32_checked(requested_va_start, page_count, &va_end)) {
            return br_fail(pool, BR_ERR_OVERFLOW);
        }
        if (va_end > va_cap) {
            return br_fail(pool, BR_ERR_INVALID_ARG);
        }
        for (i = requested_va_start; i < va_end; ++i) {
            if (va_map[i] != BR_INVALID_IDX) {
                return br_fail(pool, BR_ERR_VA_OVERLAP);
            }
        }
        va_start = requested_va_start;
    } else {
        if (!br_find_contiguous_va_run(va_map, va_cap, page_count, &va_start)) {
            return br_fail(pool, BR_ERR_OOM);
        }
        va_end = va_start + page_count;
    }

    rid = pool->next_range_id++;
    if (rid == 0u) {
        rid = pool->next_range_id++;
    }
    rgen = pool->next_generation++;

    for (i = va_start; i < va_end; ++i) {
        uint32_t pid = pool->bufs.free_stack[--pool->free_count];
        br_phys_page_t *p = &pool->bufs.phys_pages[pid];
        va_map[i] = pid;
        p->state = br_arena_state(arena);
        p->map_offset_bytes = 0u; /* Trap #2 */
        p->va_page_idx = i;
        p->owner_id = owner_id;
        p->range_id = rid;
        p->flags = pinned ? BR_PAGE_FLAG_PINNED : 0u;
        p->generation = pool->next_generation++;
        p->last_touch_tick = pool->tick++;
        p->host_backup_tag = 0u;
    }

    pool->bufs.ranges[ridx].range_id = rid;
    pool->bufs.ranges[ridx].owner_id = owner_id;
    pool->bufs.ranges[ridx].va_start = va_start;
    pool->bufs.ranges[ridx].page_count = page_count;
    pool->bufs.ranges[ridx].generation = rgen;
    pool->bufs.ranges[ridx].arena = (uint8_t)arena;
    pool->bufs.ranges[ridx].pinned = pinned ? 1u : 0u;
    pool->bufs.ranges[ridx].active = 1u;
    pool->bufs.ranges[ridx].pad = 0u;
    pool->active_ranges += 1u;
    *arena_pages += page_count;
    if (pinned) {
        *arena_pinned += page_count;
    }

    memset(out_handle, 0, sizeof(*out_handle));
    out_handle->range_id = rid;
    out_handle->va_start = va_start;
    out_handle->page_count = page_count;
    out_handle->arena = (uint8_t)arena;
    out_handle->generation = rgen;
    return BR_OK;
}

br_status_t br_pool_alloc_range(br_pool_t *pool,
                                br_arena_t arena,
                                uint32_t page_count,
                                uint32_t owner_id,
                                int pinned,
                                br_range_handle_t *out_handle) {
    return br_map_range_internal(pool, arena, 0, 0u, page_count, owner_id, pinned, out_handle);
}

br_status_t br_pool_map_explicit_range(br_pool_t *pool,
                                       br_arena_t arena,
                                       uint32_t va_start,
                                       uint32_t page_count,
                                       uint32_t owner_id,
                                       int pinned,
                                       br_range_handle_t *out_handle) {
    return br_map_range_internal(pool, arena, 1, va_start, page_count, owner_id, pinned, out_handle);
}

br_status_t br_pool_set_range_pinned(br_pool_t *pool,
                                     const br_range_handle_t *handle,
                                     int pinned) {
    int ridx;
    br_va_range_t *r;
    uint32_t *va_map;
    uint32_t *arena_pinned;
    uint32_t i;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (handle == NULL || handle->range_id == 0u) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }
    ridx = br_find_range_index(pool, handle->range_id);
    if (ridx < 0) {
        return br_fail(pool, BR_ERR_RANGE_NOT_FOUND);
    }
    r = &pool->bufs.ranges[ridx];
    if (r->generation != handle->generation || r->arena != handle->arena) {
        return br_fail(pool, BR_ERR_ABA_MISMATCH);
    }
    va_map = br_arena_va_map(pool, (br_arena_t)r->arena);
    arena_pinned = br_arena_pinned_ptr(pool, (br_arena_t)r->arena);

    if (pinned && !r->pinned) {
        r->pinned = 1u;
        for (i = 0u; i < r->page_count; ++i) {
            br_phys_page_t *p = &pool->bufs.phys_pages[va_map[r->va_start + i]];
            if ((p->flags & BR_PAGE_FLAG_PINNED) == 0u) {
                p->flags |= BR_PAGE_FLAG_PINNED;
                *arena_pinned += 1u;
            }
        }
    } else if (!pinned && r->pinned) {
        r->pinned = 0u;
        for (i = 0u; i < r->page_count; ++i) {
            br_phys_page_t *p = &pool->bufs.phys_pages[va_map[r->va_start + i]];
            if ((p->flags & BR_PAGE_FLAG_PINNED) != 0u) {
                p->flags &= (uint8_t)(~BR_PAGE_FLAG_PINNED);
                *arena_pinned -= 1u;
            }
        }
    }
    return BR_OK;
}

br_status_t br_pool_free_range(br_pool_t *pool,
                               const br_range_handle_t *handle) {
    int ridx;
    br_va_range_t *r;
    uint32_t *va_map;
    uint32_t i;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (handle == NULL || handle->range_id == 0u) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }
    ridx = br_find_range_index(pool, handle->range_id);
    if (ridx < 0) {
        return br_fail(pool, BR_ERR_RANGE_NOT_FOUND);
    }
    r = &pool->bufs.ranges[ridx];
    if (r->generation != handle->generation || r->arena != handle->arena) {
        return br_fail(pool, BR_ERR_ABA_MISMATCH);
    }
    if (r->pinned) {
        return br_fail(pool, BR_ERR_PINNED_EVICTION);
    }
    va_map = br_arena_va_map(pool, (br_arena_t)r->arena);
    for (i = 0u; i < r->page_count; ++i) {
        uint32_t pid = va_map[r->va_start + i];
        if ((pool->bufs.phys_pages[pid].flags & BR_PAGE_FLAG_PINNED) != 0u) {
            return br_fail(pool, BR_ERR_PINNED_EVICTION);
        }
    }

    for (i = 0u; i < r->page_count; ++i) {
        uint32_t va = r->va_start + i;
        uint32_t pid = va_map[va];
        br_phys_page_t *p = &pool->bufs.phys_pages[pid];
        va_map[va] = BR_INVALID_IDX;
        p->state = (uint8_t)BR_PAGE_FREE;
        p->va_page_idx = BR_INVALID_IDX;
        p->owner_id = 0u;
        p->range_id = 0u;
        p->flags = 0u;
        p->map_offset_bytes = 0u;
        p->generation = pool->next_generation++;
        p->host_backup_tag = 0u;
        pool->bufs.free_stack[pool->free_count++] = pid;
    }
    *br_arena_pages_ptr(pool, (br_arena_t)r->arena) -= r->page_count;
    r->active = 0u;
    r->page_count = 0u;
    r->generation = pool->next_generation++;
    pool->active_ranges -= 1u;
    return BR_OK;
}

br_status_t br_pool_repartition(br_pool_t *pool,
                                uint32_t new_kv_quota,
                                uint32_t new_expert_quota,
                                int allow_evict,
                                br_repartition_stats_t *out_stats) {
    uint32_t quota_sum;
    uint32_t need_kv_evict = 0u;
    uint32_t need_ex_evict = 0u;
    uint32_t i;
    uint32_t old_kv_q, old_ex_q;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (!add_u32_checked(new_kv_quota, new_expert_quota, &quota_sum)) {
        return br_fail(pool, BR_ERR_OVERFLOW);
    }
    if (quota_sum > pool->cfg.total_pages) {
        return br_fail(pool, BR_ERR_BUDGET_EXCEEDED);
    }
    if (new_kv_quota < pool->kv_pinned_pages ||
        new_expert_quota < pool->expert_pinned_pages) {
        return br_fail(pool, BR_ERR_PINNED_EVICTION);
    }

    if (pool->kv_pages > new_kv_quota) {
        need_kv_evict = pool->kv_pages - new_kv_quota;
        if (!allow_evict) {
            return br_fail(pool, BR_ERR_EVICTION_DISALLOWED);
        }
        if (br_count_evictable_in_arena(pool, BR_ARENA_KV) < need_kv_evict) {
            return br_fail(pool, BR_ERR_PINNED_EVICTION);
        }
    }
    if (pool->expert_pages > new_expert_quota) {
        need_ex_evict = pool->expert_pages - new_expert_quota;
        if (!allow_evict) {
            return br_fail(pool, BR_ERR_EVICTION_DISALLOWED);
        }
        if (br_count_evictable_in_arena(pool, BR_ARENA_EXPERT) < need_ex_evict) {
            return br_fail(pool, BR_ERR_PINNED_EVICTION);
        }
    }

    /* Phase 2: All preconditions verified; commit atomically with 0 bytes copied. */
    old_kv_q = pool->kv_quota;
    old_ex_q = pool->expert_quota;

    for (i = 0u; i < need_kv_evict; ++i) {
        uint32_t pid = 0u;
        if (!br_pick_victim_page(pool, BR_ARENA_KV, &pid)) {
            return br_fail(pool, BR_ERR_INVARIANT_BROKEN);
        }
        br_detach_victim_to_free(pool, BR_ARENA_KV, pid, 1);
        pool->total_zero_copy_remaps += 1u;
    }
    for (i = 0u; i < need_ex_evict; ++i) {
        uint32_t pid = 0u;
        if (!br_pick_victim_page(pool, BR_ARENA_EXPERT, &pid)) {
            return br_fail(pool, BR_ERR_INVARIANT_BROKEN);
        }
        br_detach_victim_to_free(pool, BR_ARENA_EXPERT, pid, 0);
        pool->total_zero_copy_remaps += 1u;
    }

    pool->kv_quota = new_kv_quota;
    pool->expert_quota = new_expert_quota;
    pool->total_resize_ops += 1u;

    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->old_kv_quota = old_kv_q;
        out_stats->old_expert_quota = old_ex_q;
        out_stats->new_kv_quota = new_kv_quota;
        out_stats->new_expert_quota = new_expert_quota;
        out_stats->evicted_kv_pages = need_kv_evict;
        out_stats->evicted_expert_pages = need_ex_evict;
        out_stats->paused_kv_pages = need_kv_evict;
        out_stats->vram_bytes_copied = 0u;
    }
    return BR_OK;
}

br_status_t br_pool_transfer_zero_copy(br_pool_t *pool,
                                       br_arena_t src_arena,
                                       br_arena_t dst_arena,
                                       uint32_t count,
                                       uint32_t dst_owner_id,
                                       uint32_t *out_phys_ids,
                                       uint32_t *out_dst_va_indices,
                                       uint64_t *out_dst_generations,
                                       br_transfer_stats_t *out_stats) {
    uint32_t *src_pages;
    uint32_t *dst_pages;
    uint32_t *src_quota;
    uint32_t *dst_quota;
    uint32_t *dst_va_map;
    uint32_t dst_va_cap;
    uint32_t dst_free_va = 0u;
    uint32_t old_kv_q, old_ex_q;
    uint32_t i;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (!br_valid_arena(src_arena) || !br_valid_arena(dst_arena) ||
        src_arena == dst_arena || count == 0u) {
        return br_fail(pool, BR_ERR_INVALID_ARG);
    }

    src_pages = br_arena_pages_ptr(pool, src_arena);
    dst_pages = br_arena_pages_ptr(pool, dst_arena);
    src_quota = br_arena_quota_ptr(pool, src_arena);
    dst_quota = br_arena_quota_ptr(pool, dst_arena);
    dst_va_map = br_arena_va_map(pool, dst_arena);
    dst_va_cap = br_arena_va_cap(pool, dst_arena);

    if (count > *src_pages || count > *src_quota) {
        return br_fail(pool, BR_ERR_QUOTA_EXCEEDED);
    }
    if (br_count_evictable_in_arena(pool, src_arena) < count) {
        return br_fail(pool, BR_ERR_PINNED_EVICTION);
    }
    for (i = 0u; i < dst_va_cap && dst_free_va < count; ++i) {
        if (dst_va_map[i] == BR_INVALID_IDX) {
            dst_free_va += 1u;
        }
    }
    if (dst_free_va < count) {
        return br_fail(pool, BR_ERR_OOM);
    }

    old_kv_q = pool->kv_quota;
    old_ex_q = pool->expert_quota;

    /* Atomically shift quotas so kv_quota + expert_quota remains <= total_pages. */
    *src_quota -= count;
    *dst_quota += count;

    for (i = 0u; i < count; ++i) {
        uint32_t pid = 0u;
        uint32_t dst_va = BR_INVALID_IDX;
        uint32_t s;
        br_phys_page_t *p;

        if (!br_pick_victim_page(pool, src_arena, &pid)) {
            return br_fail(pool, BR_ERR_INVARIANT_BROKEN);
        }
        /* Detach from src onto free_stack, then immediately pop exact same pid
         * into dst arena with zero copy and offset == 0. */
        br_detach_victim_to_free(pool, src_arena, pid, 1);
        pool->free_count -= 1u; /* pop exact pid pushed above */

        for (s = 0u; s < dst_va_cap; ++s) {
            if (dst_va_map[s] == BR_INVALID_IDX) {
                dst_va = s;
                break;
            }
        }
        p = &pool->bufs.phys_pages[pid];
        dst_va_map[dst_va] = pid;
        p->state = br_arena_state(dst_arena);
        p->map_offset_bytes = 0u; /* Trap #2 */
        p->va_page_idx = dst_va;
        p->owner_id = dst_owner_id;
        p->range_id = 0u;
        p->flags = 0u;
        p->generation = pool->next_generation++;
        p->last_touch_tick = pool->tick++;
        *dst_pages += 1u;
        pool->total_zero_copy_remaps += 1u;

        if (out_phys_ids != NULL) {
            out_phys_ids[i] = pid;
        }
        if (out_dst_va_indices != NULL) {
            out_dst_va_indices[i] = dst_va;
        }
        if (out_dst_generations != NULL) {
            out_dst_generations[i] = p->generation;
        }
    }
    pool->total_resize_ops += 1u;

    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->transferred_pages = count;
        out_stats->old_kv_quota = old_kv_q;
        out_stats->old_expert_quota = old_ex_q;
        out_stats->new_kv_quota = pool->kv_quota;
        out_stats->new_expert_quota = pool->expert_quota;
        out_stats->vram_bytes_copied = 0u;
    }
    return BR_OK;
}

br_status_t br_pool_verify_invariants(const br_pool_t *pool,
                                      uint8_t *seen_scratch,
                                      size_t seen_cap,
                                      br_invariant_report_t *out_report) {
    uint32_t i, j;
    uint32_t quota_sum;
    uint32_t kv_cnt = 0u, ex_cnt = 0u, fr_cnt = 0u;
    uint32_t kv_pin = 0u, ex_pin = 0u;
    uint32_t active_r = 0u;
    uint32_t nonzero_off = 0u, dup_map = 0u, overlap_r = 0u;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    if (seen_scratch == NULL || seen_cap < (size_t)pool->cfg.total_pages) {
        return BR_ERR_INVALID_ARG;
    }

    if (!br_check_va_disjoint(&pool->cfg)) {
        return BR_ERR_VA_OVERLAP;
    }
    if (!add_u32_checked(pool->kv_quota, pool->expert_quota, &quota_sum) ||
        quota_sum > pool->cfg.total_pages) {
        return BR_ERR_BUDGET_EXCEEDED;
    }

    memset(seen_scratch, 0, (size_t)pool->cfg.total_pages);

    /* 1. Validate physical pages & count states */
    for (i = 0u; i < pool->cfg.total_pages; ++i) {
        const br_phys_page_t *p = &pool->bufs.phys_pages[i];
        if (p->phys_id != i) {
            return BR_ERR_INVARIANT_BROKEN;
        }
        if (p->map_offset_bytes != 0u) {
            nonzero_off += 1u;
        }
        if (p->state == (uint8_t)BR_PAGE_FREE) {
            fr_cnt += 1u;
            if (p->va_page_idx != BR_INVALID_IDX || p->range_id != 0u ||
                (p->flags & BR_PAGE_FLAG_PINNED) != 0u) {
                return BR_ERR_INVARIANT_BROKEN;
            }
        } else if (p->state == (uint8_t)BR_PAGE_KV) {
            kv_cnt += 1u;
            if ((p->flags & BR_PAGE_FLAG_PINNED) != 0u) {
                kv_pin += 1u;
            }
            if (p->va_page_idx >= pool->cfg.kv_va_cap ||
                pool->bufs.kv_va_to_phys[p->va_page_idx] != i) {
                return BR_ERR_INVARIANT_BROKEN;
            }
        } else if (p->state == (uint8_t)BR_PAGE_EXPERT) {
            ex_cnt += 1u;
            if ((p->flags & BR_PAGE_FLAG_PINNED) != 0u) {
                ex_pin += 1u;
            }
            if (p->va_page_idx >= pool->cfg.expert_va_cap ||
                pool->bufs.expert_va_to_phys[p->va_page_idx] != i) {
                return BR_ERR_INVARIANT_BROKEN;
            }
        } else {
            return BR_ERR_INVARIANT_BROKEN;
        }
    }

    /* 2. Exact bijection over free_stack, kv_va_to_phys, expert_va_to_phys */
    if (pool->free_count != fr_cnt) {
        return BR_ERR_INVARIANT_BROKEN;
    }
    for (i = 0u; i < pool->free_count; ++i) {
        uint32_t pid = pool->bufs.free_stack[i];
        if (pid >= pool->cfg.total_pages ||
            pool->bufs.phys_pages[pid].state != (uint8_t)BR_PAGE_FREE) {
            return BR_ERR_INVARIANT_BROKEN;
        }
        if (seen_scratch[pid] != 0u) {
            dup_map += 1u;
        }
        seen_scratch[pid] = 1u;
    }
    for (i = 0u; i < pool->cfg.kv_va_cap; ++i) {
        uint32_t pid = pool->bufs.kv_va_to_phys[i];
        if (pid != BR_INVALID_IDX) {
            if (pid >= pool->cfg.total_pages ||
                pool->bufs.phys_pages[pid].state != (uint8_t)BR_PAGE_KV ||
                pool->bufs.phys_pages[pid].va_page_idx != i) {
                return BR_ERR_INVARIANT_BROKEN;
            }
            if (seen_scratch[pid] != 0u) {
                dup_map += 1u;
            }
            seen_scratch[pid] = 2u;
        }
    }
    for (i = 0u; i < pool->cfg.expert_va_cap; ++i) {
        uint32_t pid = pool->bufs.expert_va_to_phys[i];
        if (pid != BR_INVALID_IDX) {
            if (pid >= pool->cfg.total_pages ||
                pool->bufs.phys_pages[pid].state != (uint8_t)BR_PAGE_EXPERT ||
                pool->bufs.phys_pages[pid].va_page_idx != i) {
                return BR_ERR_INVARIANT_BROKEN;
            }
            if (seen_scratch[pid] != 0u) {
                dup_map += 1u;
            }
            seen_scratch[pid] = 3u;
        }
    }
    for (i = 0u; i < pool->cfg.total_pages; ++i) {
        if (seen_scratch[i] == 0u) {
            return BR_ERR_LEAK_DETECTED;
        }
    }

    /* 3. Active range checks + pairwise non-overlap */
    for (i = 0u; i < pool->cfg.range_cap; ++i) {
        const br_va_range_t *r = &pool->bufs.ranges[i];
        uint32_t r_end;
        uint32_t va_cap;
        const uint32_t *va_map;
        if (!r->active) {
            continue;
        }
        active_r += 1u;
        if (!br_valid_arena((br_arena_t)r->arena) || r->page_count == 0u || r->range_id == 0u) {
            return BR_ERR_INVARIANT_BROKEN;
        }
        va_cap = br_arena_va_cap(pool, (br_arena_t)r->arena);
        va_map = br_arena_va_map(pool, (br_arena_t)r->arena);
        if (!add_u32_checked(r->va_start, r->page_count, &r_end) || r_end > va_cap) {
            return BR_ERR_INVARIANT_BROKEN;
        }
        for (j = r->va_start; j < r_end; ++j) {
            uint32_t pid = va_map[j];
            if (pid == BR_INVALID_IDX || pid >= pool->cfg.total_pages) {
                return BR_ERR_INVARIANT_BROKEN;
            }
            if (pool->bufs.phys_pages[pid].range_id != r->range_id ||
                pool->bufs.phys_pages[pid].owner_id != r->owner_id) {
                return BR_ERR_INVARIANT_BROKEN;
            }
        }
        for (j = i + 1u; j < pool->cfg.range_cap; ++j) {
            const br_va_range_t *o = &pool->bufs.ranges[j];
            uint32_t o_end;
            if (!o->active || o->arena != r->arena) {
                continue;
            }
            if (!add_u32_checked(o->va_start, o->page_count, &o_end)) {
                return BR_ERR_OVERFLOW;
            }
            if (r->va_start < o_end && o->va_start < r_end) {
                overlap_r += 1u;
            }
        }
    }

    /* 4. Every phys page claiming a range_id must fall inside that active range */
    for (i = 0u; i < pool->cfg.total_pages; ++i) {
        const br_phys_page_t *p = &pool->bufs.phys_pages[i];
        if (p->range_id != 0u) {
            int ridx = br_find_range_index(pool, p->range_id);
            if (ridx < 0) {
                return BR_ERR_INVARIANT_BROKEN;
            }
            {
                const br_va_range_t *r = &pool->bufs.ranges[ridx];
                if (p->state != br_arena_state((br_arena_t)r->arena) ||
                    p->va_page_idx < r->va_start ||
                    p->va_page_idx >= r->va_start + r->page_count) {
                    return BR_ERR_INVARIANT_BROKEN;
                }
            }
        }
    }

    if (out_report != NULL) {
        memset(out_report, 0, sizeof(*out_report));
        out_report->total_pages = pool->cfg.total_pages;
        out_report->kv_quota = pool->kv_quota;
        out_report->expert_quota = pool->expert_quota;
        out_report->kv_pages = kv_cnt;
        out_report->expert_pages = ex_cnt;
        out_report->free_pages = fr_cnt;
        out_report->kv_pinned_pages = kv_pin;
        out_report->expert_pinned_pages = ex_pin;
        out_report->active_ranges = active_r;
        out_report->nonzero_map_offsets = nonzero_off;
        out_report->duplicate_mappings = dup_map;
        out_report->overlapping_ranges = overlap_r;
        out_report->vram_bytes_copied = pool->total_vram_bytes_copied;
    }

    if (nonzero_off != 0u || dup_map != 0u || overlap_r != 0u ||
        pool->total_vram_bytes_copied != 0u ||
        kv_cnt != pool->kv_pages || ex_cnt != pool->expert_pages ||
        kv_pin != pool->kv_pinned_pages || ex_pin != pool->expert_pinned_pages ||
        active_r != pool->active_ranges ||
        kv_cnt > pool->kv_quota || ex_cnt > pool->expert_quota ||
        kv_cnt + ex_cnt + fr_cnt != pool->cfg.total_pages) {
        return BR_ERR_INVARIANT_BROKEN;
    }

    return BR_OK;
}

uint64_t br_pool_state_digest(const br_pool_t *pool) {
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    uint32_t i;
    if (!br_pool_ready(pool)) {
        return 0u;
    }
    h = hash_u64_le(h, pool->magic);
    h = hash_u32_le(h, pool->kv_quota);
    h = hash_u32_le(h, pool->expert_quota);
    h = hash_u32_le(h, pool->kv_pages);
    h = hash_u32_le(h, pool->expert_pages);
    h = hash_u32_le(h, pool->kv_pinned_pages);
    h = hash_u32_le(h, pool->expert_pinned_pages);
    h = hash_u32_le(h, pool->free_count);
    h = hash_u32_le(h, pool->active_ranges);
    h = hash_u32_le(h, pool->next_range_id);
    h = hash_u64_le(h, pool->tick);
    h = hash_u64_le(h, pool->next_generation);
    h = hash_u64_le(h, pool->next_backup_tag);
    h = hash_u64_le(h, pool->total_zero_copy_remaps);
    h = hash_u64_le(h, pool->total_vram_bytes_copied);
    h = hash_u64_le(h, pool->total_paused_kv_pages);
    h = hash_u64_le(h, pool->total_evicted_expert_pages);
    h = hash_u64_le(h, pool->total_resize_ops);

    for (i = 0u; i < pool->cfg.total_pages; ++i) {
        const br_phys_page_t *p = &pool->bufs.phys_pages[i];
        h = hash_u32_le(h, p->phys_id);
        h = hash_u32_le(h, p->map_offset_bytes);
        h = hash_u32_le(h, p->va_page_idx);
        h = hash_u32_le(h, p->owner_id);
        h = hash_u32_le(h, p->range_id);
        h = hash_u64_le(h, p->generation);
        h = hash_u64_le(h, p->last_touch_tick);
        h = hash_u64_le(h, p->host_backup_tag);
        h = hash_u8(h, p->state);
        h = hash_u8(h, p->flags);
        h = hash_u32_le(h, pool->bufs.free_stack[i]);
    }
    for (i = 0u; i < pool->cfg.kv_va_cap; ++i) {
        h = hash_u32_le(h, pool->bufs.kv_va_to_phys[i]);
    }
    for (i = 0u; i < pool->cfg.expert_va_cap; ++i) {
        h = hash_u32_le(h, pool->bufs.expert_va_to_phys[i]);
    }
    for (i = 0u; i < pool->cfg.range_cap; ++i) {
        const br_va_range_t *r = &pool->bufs.ranges[i];
        h = hash_u32_le(h, r->range_id);
        h = hash_u32_le(h, r->owner_id);
        h = hash_u32_le(h, r->va_start);
        h = hash_u32_le(h, r->page_count);
        h = hash_u64_le(h, r->generation);
        h = hash_u8(h, r->arena);
        h = hash_u8(h, r->pinned);
        h = hash_u8(h, r->active);
    }
    return h;
}

br_status_t br_pool_teardown(br_pool_t *pool,
                             uint8_t *seen_scratch,
                             size_t seen_cap,
                             br_teardown_report_t *out_report) {
    br_invariant_report_t inv;
    br_status_t st;

    if (!br_pool_ready(pool)) {
        return BR_ERR_UNINITIALIZED;
    }
    st = br_pool_verify_invariants(pool, seen_scratch, seen_cap, &inv);
    if (st != BR_OK) {
        return st;
    }

    if (out_report != NULL) {
        memset(out_report, 0, sizeof(*out_report));
        out_report->total_pages = inv.total_pages;
        out_report->free_pages_conserved = inv.free_pages;
        out_report->leaked_kv_pages = inv.kv_pages;
        out_report->leaked_expert_pages = inv.expert_pages;
        out_report->leaked_pinned_pages = inv.kv_pinned_pages + inv.expert_pinned_pages;
        out_report->leaked_active_ranges = inv.active_ranges;
        out_report->total_zero_copy_remaps = pool->total_zero_copy_remaps;
        out_report->total_vram_bytes_copied = pool->total_vram_bytes_copied;
    }

    if (inv.kv_pages != 0u || inv.expert_pages != 0u ||
        inv.active_ranges != 0u || inv.free_pages != inv.total_pages) {
        return br_fail(pool, BR_ERR_LEAK_DETECTED);
    }

    pool->initialized = 0;
    pool->magic = 0u;
    return BR_OK;
}

/* -------------------------------------------------------------------------- */
/* Part 1b: BigRabbit 2-Parameter Right-Sized MoE Batching Policy             */
/* -------------------------------------------------------------------------- */

br_status_t br_moe_policy_init(br_moe_policy_t *pol,
                               const br_moe_model_cfg_t *cfg,
                               double init_alpha_miss,
                               double init_beta_step,
                               double lambda_forget,
                               double init_cov_diag) {
    if (pol == NULL || cfg == NULL) {
        return BR_ERR_INVALID_ARG;
    }
    if (cfg->total_pages == 0u || cfg->total_expert_pages == 0u ||
        cfg->min_expert_pages >= cfg->total_pages ||
        cfg->num_experts == 0u || cfg->active_experts == 0u ||
        cfg->active_experts > cfg->num_experts ||
        cfg->max_batch == 0u) {
        return BR_ERR_INVALID_ARG;
    }
    if (!isfinite(cfg->kv_pages_per_token) || cfg->kv_pages_per_token <= 0.0) {
        return BR_ERR_INVALID_ARG;
    }
    if (!isfinite(init_alpha_miss) || init_alpha_miss <= 0.0 ||
        !isfinite(init_beta_step) || init_beta_step <= 0.0 ||
        !isfinite(lambda_forget) || lambda_forget <= 0.0 || lambda_forget > 1.0 ||
        !isfinite(init_cov_diag) || init_cov_diag <= 0.0) {
        return BR_ERR_INVALID_ARG;
    }

    memset(pol, 0, sizeof(*pol));
    pol->initialized = 1;
    pol->cfg = *cfg;
    pol->alpha_miss = init_alpha_miss;
    pol->beta_step = init_beta_step;
    pol->lambda_forget = lambda_forget;
    pol->p00 = init_cov_diag;
    pol->p01 = 0.0;
    pol->p11 = init_cov_diag;
    pol->updates = 0u;
    return BR_OK;
}

double br_moe_expected_unique_experts(uint32_t num_experts,
                                      uint32_t active_experts,
                                      uint32_t batch_size) {
    double e = (double)num_experts;
    double k = (double)active_experts;
    double p_not_picked;
    if (num_experts == 0u || active_experts == 0u || batch_size == 0u) {
        return 0.0;
    }
    if (active_experts >= num_experts) {
        return e;
    }
    p_not_picked = 1.0 - (k / e);
    return e * (1.0 - pow(p_not_picked, (double)batch_size));
}

static int br_moe_kv_need_pages(const br_moe_model_cfg_t *cfg,
                                uint32_t batch_size,
                                uint32_t ctx_tokens,
                                uint32_t *out_pages) {
    double raw = (double)batch_size * (double)ctx_tokens * cfg->kv_pages_per_token;
    double ceiled;
    if (!isfinite(raw) || raw < 0.0) {
        return 0;
    }
    ceiled = ceil(raw);
    if (ceiled > (double)cfg->total_pages) {
        return 0;
    }
    *out_pages = (uint32_t)ceiled;
    return 1;
}

br_status_t br_moe_predict_step_ms(const br_moe_policy_t *pol,
                                   uint32_t batch_size,
                                   uint32_t ctx_tokens,
                                   uint32_t *out_kv_pages,
                                   uint32_t *out_expert_pages,
                                   double *out_cold_frac,
                                   double *out_expected_misses,
                                   double *out_step_ms) {
    uint32_t kv_need;
    uint32_t expert_res;
    double hit_frac;
    double cold_frac;
    double u_b;
    double misses;
    double step_ms;

    if (pol == NULL || !pol->initialized) {
        return BR_ERR_UNINITIALIZED;
    }
    if (batch_size == 0u || ctx_tokens == 0u) {
        return BR_ERR_INVALID_ARG;
    }
    if (!br_moe_kv_need_pages(&pol->cfg, batch_size, ctx_tokens, &kv_need)) {
        return BR_ERR_OOM;
    }
    if (kv_need > pol->cfg.total_pages - pol->cfg.min_expert_pages) {
        return BR_ERR_OOM;
    }
    expert_res = pol->cfg.total_pages - kv_need;
    hit_frac = (double)expert_res / (double)pol->cfg.total_expert_pages;
    if (hit_frac > 1.0) {
        hit_frac = 1.0;
    }
    if (hit_frac < 0.0) {
        hit_frac = 0.0;
    }
    cold_frac = 1.0 - hit_frac;
    u_b = br_moe_expected_unique_experts(pol->cfg.num_experts,
                                         pol->cfg.active_experts,
                                         batch_size);
    misses = cold_frac * u_b;
    step_ms = pol->beta_step + pol->alpha_miss * misses;
    if (!isfinite(step_ms) || step_ms <= 0.0) {
        return BR_ERR_BAD_STATE;
    }

    if (out_kv_pages != NULL) { *out_kv_pages = kv_need; }
    if (out_expert_pages != NULL) { *out_expert_pages = expert_res; }
    if (out_cold_frac != NULL) { *out_cold_frac = cold_frac; }
    if (out_expected_misses != NULL) { *out_expected_misses = misses; }
    if (out_step_ms != NULL) { *out_step_ms = step_ms; }
    return BR_OK;
}

br_status_t br_moe_predict_static_split(const br_moe_policy_t *pol,
                                        uint32_t static_kv_quota,
                                        uint32_t static_expert_quota,
                                        uint32_t ctx_tokens,
                                        uint32_t max_demand_batch,
                                        br_batch_rec_t *out_rec) {
    uint32_t qsum;
    uint32_t b;
    uint32_t cap;
    int found = 0;

    if (pol == NULL || !pol->initialized || out_rec == NULL) {
        return BR_ERR_INVALID_ARG;
    }
    if (ctx_tokens == 0u || max_demand_batch == 0u) {
        return BR_ERR_INVALID_ARG;
    }
    if (!add_u32_checked(static_kv_quota, static_expert_quota, &qsum) ||
        qsum > pol->cfg.total_pages) {
        return BR_ERR_BUDGET_EXCEEDED;
    }
    if (static_expert_quota < pol->cfg.min_expert_pages) {
        return BR_ERR_INVALID_ARG;
    }

    memset(out_rec, 0, sizeof(*out_rec));
    cap = (max_demand_batch < pol->cfg.max_batch) ? max_demand_batch : pol->cfg.max_batch;

    for (b = 1u; b <= cap; ++b) {
        uint32_t kv_need = 0u;
        double hit_frac, cold_frac, u_b, misses, step_ms, tps;
        if (!br_moe_kv_need_pages(&pol->cfg, b, ctx_tokens, &kv_need) ||
            kv_need > static_kv_quota) {
            break;
        }
        hit_frac = (double)static_expert_quota / (double)pol->cfg.total_expert_pages;
        if (hit_frac > 1.0) { hit_frac = 1.0; }
        cold_frac = 1.0 - hit_frac;
        u_b = br_moe_expected_unique_experts(pol->cfg.num_experts,
                                             pol->cfg.active_experts,
                                             b);
        misses = cold_frac * u_b;
        step_ms = pol->beta_step + pol->alpha_miss * misses;
        tps = (1000.0 * (double)b) / step_ms;

        if (b == 1u) {
            out_rec->serial_tps = tps;
        }
        out_rec->max_feasible_batch = b;
        out_rec->max_batch_tps = tps;
        if (!found || tps > out_rec->best_tps) {
            found = 1;
            out_rec->best_batch = b;
            out_rec->best_kv_quota = static_kv_quota;
            out_rec->best_expert_quota = static_expert_quota;
            out_rec->best_step_ms = step_ms;
            out_rec->best_tps = tps;
            out_rec->best_cold_frac = cold_frac;
            out_rec->best_expected_misses = misses;
        }
    }
    return found ? BR_OK : BR_ERR_OOM;
}

br_status_t br_moe_choose_optimal_batch(const br_moe_policy_t *pol,
                                        uint32_t ctx_tokens,
                                        uint32_t max_demand_batch,
                                        br_batch_rec_t *out_rec) {
    uint32_t b;
    uint32_t cap;
    int found = 0;

    if (pol == NULL || !pol->initialized || out_rec == NULL) {
        return BR_ERR_INVALID_ARG;
    }
    if (ctx_tokens == 0u || max_demand_batch == 0u) {
        return BR_ERR_INVALID_ARG;
    }

    memset(out_rec, 0, sizeof(*out_rec));
    cap = (max_demand_batch < pol->cfg.max_batch) ? max_demand_batch : pol->cfg.max_batch;

    for (b = 1u; b <= cap; ++b) {
        uint32_t kv_p = 0u, ex_p = 0u;
        double cold = 0.0, misses = 0.0, step_ms = 0.0, tps;
        br_status_t st = br_moe_predict_step_ms(pol, b, ctx_tokens,
                                                &kv_p, &ex_p, &cold, &misses, &step_ms);
        if (st != BR_OK) {
            break;
        }
        tps = (1000.0 * (double)b) / step_ms;
        if (b == 1u) {
            out_rec->serial_tps = tps;
        }
        out_rec->max_feasible_batch = b;
        out_rec->max_batch_tps = tps;
        if (!found || tps > out_rec->best_tps) {
            found = 1;
            out_rec->best_batch = b;
            out_rec->best_kv_quota = kv_p;
            out_rec->best_expert_quota = ex_p;
            out_rec->best_step_ms = step_ms;
            out_rec->best_tps = tps;
            out_rec->best_cold_frac = cold;
            out_rec->best_expected_misses = misses;
        }
    }
    return found ? BR_OK : BR_ERR_OOM;
}

br_status_t br_moe_policy_update(br_moe_policy_t *pol,
                                 uint32_t batch_size,
                                 uint32_t ctx_tokens,
                                 double observed_step_ms) {
    double misses = 0.0, pred_ms = 0.0;
    double x0, x1;
    double px0, px1, denom, k0, k1, err;
    double inv_lam;
    double new_alpha, new_beta;
    double np00, np01, np11;
    br_status_t st;

    if (pol == NULL || !pol->initialized) {
        return BR_ERR_UNINITIALIZED;
    }
    if (!isfinite(observed_step_ms) || observed_step_ms <= 0.0) {
        return BR_ERR_INVALID_ARG;
    }
    st = br_moe_predict_step_ms(pol, batch_size, ctx_tokens,
                                NULL, NULL, NULL, &misses, &pred_ms);
    if (st != BR_OK) {
        return st;
    }

    /* Feature vector x = [expected_cold_misses, 1.0], theta = [alpha_miss, beta_step] */
    x0 = misses;
    x1 = 1.0;
    inv_lam = 1.0 / pol->lambda_forget;

    px0 = pol->p00 * x0 + pol->p01 * x1;
    px1 = pol->p01 * x0 + pol->p11 * x1;
    denom = pol->lambda_forget + (x0 * px0 + x1 * px1);
    if (!isfinite(denom) || denom <= 1e-12) {
        return BR_ERR_BAD_STATE;
    }
    k0 = px0 / denom;
    k1 = px1 / denom;
    err = observed_step_ms - pred_ms;

    new_alpha = pol->alpha_miss + k0 * err;
    new_beta  = pol->beta_step  + k1 * err;
    if (!isfinite(new_alpha) || !isfinite(new_beta)) {
        return BR_ERR_BAD_STATE;
    }
    if (new_alpha < 1e-6) { new_alpha = 1e-6; }
    if (new_beta  < 1e-6) { new_beta  = 1e-6; }

    np00 = inv_lam * (pol->p00 - k0 * px0);
    np01 = inv_lam * (pol->p01 - k0 * px1);
    np11 = inv_lam * (pol->p11 - k1 * px1);
    /* Symmetrize & cap covariance to remain numerically well-conditioned. */
    if (!isfinite(np00) || !isfinite(np01) || !isfinite(np11) ||
        np00 <= 0.0 || np11 <= 0.0) {
        return BR_ERR_BAD_STATE;
    }
    if (np00 > 1e6) { np00 = 1e6; }
    if (np11 > 1e6) { np11 = 1e6; }

    pol->alpha_miss = new_alpha;
    pol->beta_step = new_beta;
    pol->p00 = np00;
    pol->p01 = np01;
    pol->p11 = np11;
    pol->updates += 1u;
    return BR_OK;
}

/* -------------------------------------------------------------------------- */
/* Part 2: Coda Lossless Sparse-Draft / Full-Verify Hierarchical KV Offload   */
/* -------------------------------------------------------------------------- */

const char *coda_status_str(coda_status_t st) {
    switch (st) {
        case CODA_OK:                        return "CODA_OK";
        case CODA_ERR_INVALID_ARG:           return "CODA_ERR_INVALID_ARG";
        case CODA_ERR_UNINITIALIZED:         return "CODA_ERR_UNINITIALIZED";
        case CODA_ERR_OVERFLOW:              return "CODA_ERR_OVERFLOW";
        case CODA_ERR_INVALID_HYBRID_LAYOUT: return "CODA_ERR_INVALID_HYBRID_LAYOUT";
        case CODA_ERR_GDN_EVICT_FORBIDDEN:   return "CODA_ERR_GDN_EVICT_FORBIDDEN";
        case CODA_ERR_UNALIGNED_GDN_SEGMENT: return "CODA_ERR_UNALIGNED_GDN_SEGMENT";
        case CODA_ERR_SWA_RING_PINNED:       return "CODA_ERR_SWA_RING_PINNED";
        case CODA_ERR_SLAB_FULL:             return "CODA_ERR_SLAB_FULL";
        case CODA_ERR_SLOT_TABLE_FULL:       return "CODA_ERR_SLOT_TABLE_FULL";
        case CODA_ERR_PAGE_NOT_FOUND:        return "CODA_ERR_PAGE_NOT_FOUND";
        case CODA_ERR_PAGE_NOT_OFFLOADED:    return "CODA_ERR_PAGE_NOT_OFFLOADED";
        case CODA_ERR_TRUNCATED_PAGE:        return "CODA_ERR_TRUNCATED_PAGE";
        case CODA_ERR_INTEGRITY_MISMATCH:    return "CODA_ERR_INTEGRITY_MISMATCH";
        case CODA_ERR_ABA_MISMATCH:          return "CODA_ERR_ABA_MISMATCH";
        case CODA_ERR_SCRATCH_TOO_SMALL:     return "CODA_ERR_SCRATCH_TOO_SMALL";
        case CODA_ERR_NON_FINITE:            return "CODA_ERR_NON_FINITE";
        case CODA_ERR_GDN_STATE_CORRUPTED:   return "CODA_ERR_GDN_STATE_CORRUPTED";
    }
    return "CODA_ERR_UNKNOWN";
}

static size_t coda_elem_size(uint8_t dtype) {
    if (dtype == (uint8_t)CODA_DTYPE_FP32) {
        return sizeof(float);
    }
    if (dtype == (uint8_t)CODA_DTYPE_FP64) {
        return sizeof(double);
    }
    return 0u;
}

coda_layer_kind_t coda_layer_kind_3to1(uint32_t layer_idx) {
    return ((layer_idx % 4u) < 3u) ? CODA_LAYER_GDN : CODA_LAYER_FULL_ATTN;
}

static coda_layer_kind_t coda_layer_kind_cfg(const coda_model_cfg_t *cfg,
                                             uint32_t layer_idx) {
    uint32_t block = cfg->gdn_per_block + cfg->fa_per_block;
    uint32_t off = layer_idx % block;
    if (off < cfg->gdn_per_block) {
        return CODA_LAYER_GDN;
    }
    return cfg->use_swa_for_fa ? CODA_LAYER_SWA : CODA_LAYER_FULL_ATTN;
}

static uint32_t coda_layer_segment_idx(const coda_model_cfg_t *cfg,
                                       uint32_t layer_idx) {
    uint32_t block = cfg->gdn_per_block + cfg->fa_per_block;
    return layer_idx / block;
}

static int coda_store_ready(const coda_store_t *store) {
    return (store != NULL) && (store->initialized == 1) && (store->magic == CODA_STORE_MAGIC);
}

static coda_status_t coda_half_payload_bytes(const coda_model_cfg_t *cfg,
                                             uint32_t token_count,
                                             size_t *out_half) {
    size_t es = coda_elem_size(cfg->dtype);
    size_t a, b;
    if (es == 0u || out_half == NULL || token_count == 0u) {
        return CODA_ERR_INVALID_ARG;
    }
    if (!mul_size_checked((size_t)token_count, (size_t)cfg->num_kv_heads, &a) ||
        !mul_size_checked(a, (size_t)cfg->head_dim, &b) ||
        !mul_size_checked(b, es, out_half)) {
        return CODA_ERR_OVERFLOW;
    }
    return CODA_OK;
}

coda_status_t coda_page_payload_bytes(const coda_model_cfg_t *cfg,
                                      uint32_t token_count,
                                      size_t *out_bytes) {
    size_t half = 0u;
    coda_status_t st;
    if (cfg == NULL || out_bytes == NULL) {
        return CODA_ERR_INVALID_ARG;
    }
    st = coda_half_payload_bytes(cfg, token_count, &half);
    if (st != CODA_OK) {
        return st;
    }
    if (!mul_size_checked(half, 2u, out_bytes)) {
        return CODA_ERR_OVERFLOW;
    }
    return CODA_OK;
}

uint64_t coda_compute_slot_digest(const coda_host_slot_t *slot,
                                  const uint8_t *payload,
                                  size_t payload_len) {
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    if (slot == NULL) {
        return 0u;
    }
    h = hash_u64_le(h, slot->magic);
    h = hash_u32_le(h, slot->seq_id);
    h = hash_u32_le(h, slot->layer_idx);
    h = hash_u32_le(h, slot->segment_idx);
    h = hash_u32_le(h, slot->page_idx);
    h = hash_u32_le(h, slot->token_count);
    h = hash_u32_le(h, slot->num_kv_heads);
    h = hash_u32_le(h, slot->head_dim);
    h = hash_u32_le(h, slot->payload_bytes);
    h = hash_u32_le(h, slot->expected_payload_bytes);
    h = hash_u64_le(h, slot->generation);
    h = hash_u64_le(h, slot->payload_offset);
    h = hash_u8(h, slot->dtype);
    h = hash_u8(h, slot->active);
    h = br_coda_fnv1a64_update(h, payload, payload_len);
    return h;
}

static int coda_values_finite(const void *buf, uint32_t elems, uint8_t dtype) {
    uint32_t i;
    if (dtype == (uint8_t)CODA_DTYPE_FP32) {
        const float *f = (const float *)buf;
        for (i = 0u; i < elems; ++i) {
            if (!isfinite(f[i])) {
                return 0;
            }
        }
        return 1;
    }
    if (dtype == (uint8_t)CODA_DTYPE_FP64) {
        const double *d = (const double *)buf;
        for (i = 0u; i < elems; ++i) {
            if (!isfinite(d[i])) {
                return 0;
            }
        }
        return 1;
    }
    return 0;
}

static int coda_find_page_entry(const coda_store_t *store,
                                uint32_t seq_id,
                                uint32_t layer_idx,
                                uint32_t page_idx) {
    size_t i;
    for (i = 0u; i < store->page_count; ++i) {
        const coda_page_entry_t *e = &store->bufs.pages[i];
        if (e->active && e->seq_id == seq_id &&
            e->layer_idx == layer_idx && e->page_idx == page_idx) {
            return (int)i;
        }
    }
    return -1;
}

static uint32_t coda_max_page_idx(const coda_store_t *store,
                                  uint32_t seq_id,
                                  uint32_t layer_idx,
                                  int *out_found) {
    size_t i;
    uint32_t mx = 0u;
    int found = 0;
    for (i = 0u; i < store->page_count; ++i) {
        const coda_page_entry_t *e = &store->bufs.pages[i];
        if (e->active && e->seq_id == seq_id && e->layer_idx == layer_idx) {
            if (!found || e->page_idx > mx) {
                found = 1;
                mx = e->page_idx;
            }
        }
    }
    if (out_found != NULL) {
        *out_found = found;
    }
    return mx;
}

coda_status_t coda_store_init(coda_store_t *store,
                              const coda_model_cfg_t *cfg,
                              const coda_store_buffers_t *bufs) {
    uint32_t block;
    if (store == NULL || cfg == NULL || bufs == NULL) {
        return CODA_ERR_INVALID_ARG;
    }
    if (coda_elem_size(cfg->dtype) == 0u) {
        return CODA_ERR_INVALID_ARG;
    }
    if (cfg->num_layers == 0u || cfg->gdn_per_block == 0u || cfg->fa_per_block == 0u) {
        return CODA_ERR_INVALID_HYBRID_LAYOUT;
    }
    if (!add_u32_checked(cfg->gdn_per_block, cfg->fa_per_block, &block)) {
        return CODA_ERR_OVERFLOW;
    }
    if ((cfg->num_layers % block) != 0u) {
        return CODA_ERR_INVALID_HYBRID_LAYOUT;
    }
    if (cfg->tokens_per_page == 0u || cfg->pages_per_dma_seg == 0u ||
        cfg->num_kv_heads == 0u || cfg->head_dim == 0u) {
        return CODA_ERR_INVALID_ARG;
    }
    if ((bufs->host_slab_bytes > 0u && bufs->host_slab == NULL) ||
        (bufs->slot_cap > 0u && bufs->slots == NULL) ||
        bufs->pages == NULL || bufs->page_cap == 0u ||
        (bufs->gdn_state_cap > 0u && bufs->gdn_states == NULL)) {
        return CODA_ERR_INVALID_ARG;
    }

    memset(store, 0, sizeof(*store));
    store->magic = CODA_STORE_MAGIC;
    store->initialized = 1;
    store->cfg = *cfg;
    store->bufs = *bufs;
    store->next_generation = 1u;
    if (bufs->slots != NULL && bufs->slot_cap > 0u) {
        memset(bufs->slots, 0, bufs->slot_cap * sizeof(coda_host_slot_t));
    }
    memset(bufs->pages, 0, bufs->page_cap * sizeof(coda_page_entry_t));
    if (bufs->gdn_states != NULL && bufs->gdn_state_cap > 0u) {
        memset(bufs->gdn_states, 0, bufs->gdn_state_cap * sizeof(coda_gdn_state_entry_t));
    }
    return CODA_OK;
}

coda_status_t coda_register_gdn_state(coda_store_t *store,
                                      uint32_t seq_id,
                                      uint32_t layer_idx,
                                      const void *state_ptr,
                                      size_t state_bytes,
                                      uint64_t *out_digest) {
    coda_gdn_state_entry_t *g;
    uint64_t digest;

    if (!coda_store_ready(store)) {
        return CODA_ERR_UNINITIALIZED;
    }
    if (layer_idx >= store->cfg.num_layers || state_ptr == NULL || state_bytes == 0u) {
        return CODA_ERR_INVALID_ARG;
    }
    if (coda_layer_kind_cfg(&store->cfg, layer_idx) != CODA_LAYER_GDN) {
        return CODA_ERR_INVALID_HYBRID_LAYOUT;
    }
    if (store->gdn_state_count >= store->bufs.gdn_state_cap) {
        return CODA_ERR_SLOT_TABLE_FULL;
    }

    digest = br_coda_fnv1a64(state_ptr, state_bytes);
    g = &store->bufs.gdn_states[store->gdn_state_count++];
    g->seq_id = seq_id;
    g->layer_idx = layer_idx;
    g->segment_idx = coda_layer_segment_idx(&store->cfg, layer_idx);
    g->active = 1u;
    g->state_ptr = state_ptr;
    g->state_bytes = state_bytes;
    g->state_fnv1a = digest;

    if (out_digest != NULL) {
        *out_digest = digest;
    }
    return CODA_OK;
}

coda_status_t coda_verify_gdn_states_intact(const coda_store_t *store) {
    size_t i;
    if (!coda_store_ready(store)) {
        return CODA_ERR_UNINITIALIZED;
    }
    for (i = 0u; i < store->gdn_state_count; ++i) {
        const coda_gdn_state_entry_t *g = &store->bufs.gdn_states[i];
        if (!g->active) {
            continue;
        }
        if (g->state_ptr == NULL || g->state_bytes == 0u) {
            return CODA_ERR_GDN_STATE_CORRUPTED;
        }
        if (br_coda_fnv1a64(g->state_ptr, g->state_bytes) != g->state_fnv1a) {
            return CODA_ERR_GDN_STATE_CORRUPTED;
        }
    }
    return CODA_OK;
}

coda_status_t coda_register_vram_page(coda_store_t *store,
                                      uint32_t seq_id,
                                      uint32_t layer_idx,
                                      uint32_t page_idx,
                                      uint32_t token_count,
                                      const void *vram_k,
                                      const void *vram_v,
                                      int pinned_in_vram) {
    coda_layer_kind_t kind;
    coda_page_entry_t *e;
    size_t half = 0u;
    uint32_t elems;
    coda_status_t st;

    if (!coda_store_ready(store)) {
        return CODA_ERR_UNINITIALIZED;
    }
    if (layer_idx >= store->cfg.num_layers || token_count == 0u ||
        token_count > store->cfg.tokens_per_page || vram_k == NULL || vram_v == NULL) {
        return CODA_ERR_INVALID_ARG;
    }
    kind = coda_layer_kind_cfg(&store->cfg, layer_idx);
    if (kind == CODA_LAYER_GDN) {
        return CODA_ERR_GDN_EVICT_FORBIDDEN;
    }
    if (coda_find_page_entry(store, seq_id, layer_idx, page_idx) >= 0) {
        return CODA_ERR_INVALID_ARG;
    }
    if (store->page_count >= store->bufs.page_cap) {
        return CODA_ERR_SLOT_TABLE_FULL;
    }
    st = coda_half_payload_bytes(&store->cfg, token_count, &half);
    if (st != CODA_OK) {
        return st;
    }
    elems = token_count * store->cfg.num_kv_heads * store->cfg.head_dim;
    if (!coda_values_finite(vram_k, elems, store->cfg.dtype) ||
        !coda_values_finite(vram_v, elems, store->cfg.dtype)) {
        return CODA_ERR_NON_FINITE;
    }

    e = &store->bufs.pages[store->page_count++];
    memset(e, 0, sizeof(*e));
    e->seq_id = seq_id;
    e->layer_idx = layer_idx;
    e->segment_idx = coda_layer_segment_idx(&store->cfg, layer_idx);
    e->dma_seg_idx = page_idx / store->cfg.pages_per_dma_seg;
    e->page_idx = page_idx;
    e->token_count = token_count;
    e->generation = store->next_generation++;
    e->host_slot_idx = CODA_INVALID_SLOT;
    e->vram_k = vram_k;
    e->vram_v = vram_v;
    e->location = (uint8_t)CODA_LOC_VRAM;
    e->pinned_in_vram = pinned_in_vram ? 1u : 0u;
    e->layer_kind = (uint8_t)kind;
    e->active = 1u;
    return CODA_OK;
}

coda_status_t coda_offload_dma_segment(coda_store_t *store,
                                       uint32_t seq_id,
                                       uint32_t layer_idx,
                                       uint32_t page_start,
                                       uint32_t page_count,
                                       int evict_from_vram,
                                       coda_offload_stats_t *out_stats) {
    coda_layer_kind_t kind;
    uint32_t page_end;
    uint32_t max_pg = 0u;
    int has_pages = 0;
    size_t needed_bytes = 0u;
    uint32_t p;
    size_t write_off;
    uint64_t evicted_cnt = 0u;

    if (!coda_store_ready(store)) {
        return CODA_ERR_UNINITIALIZED;
    }
    if (layer_idx >= store->cfg.num_layers) {
        return CODA_ERR_INVALID_ARG;
    }
    kind = coda_layer_kind_cfg(&store->cfg, layer_idx);
    if (kind == CODA_LAYER_GDN) {
        /* Hybrid 3:1 GDN recurrent states stay lossless on-device. */
        return CODA_ERR_GDN_EVICT_FORBIDDEN;
    }
    if (page_count == 0u) {
        return CODA_ERR_UNALIGNED_GDN_SEGMENT;
    }
    if (!add_u32_checked(page_start, page_count, &page_end)) {
        return CODA_ERR_OVERFLOW;
    }
    /* Pillar 1: log-structured DMA segment alignment & no partial segment offload. */
    if ((page_start % store->cfg.pages_per_dma_seg) != 0u ||
        (page_count % store->cfg.pages_per_dma_seg) != 0u) {
        return CODA_ERR_UNALIGNED_GDN_SEGMENT;
    }

    max_pg = coda_max_page_idx(store, seq_id, layer_idx, &has_pages);
    if (!has_pages) {
        return CODA_ERR_PAGE_NOT_FOUND;
    }

    /* Phase 1: Validate every page in the segment BEFORE writing any byte. */
    for (p = page_start; p < page_end; ++p) {
        int pidx = coda_find_page_entry(store, seq_id, layer_idx, p);
        const coda_page_entry_t *e;
        size_t pbytes = 0u;
        coda_status_t st;

        if (pidx < 0) {
            return CODA_ERR_PAGE_NOT_FOUND;
        }
        e = &store->bufs.pages[pidx];
        if (e->location == (uint8_t)CODA_LOC_HOST || e->vram_k == NULL || e->vram_v == NULL) {
            return CODA_ERR_PAGE_NOT_FOUND;
        }
        if (kind == CODA_LAYER_SWA && store->cfg.swa_window_pages > 0u) {
            uint32_t dist_from_tail = max_pg - p;
            if (dist_from_tail < store->cfg.swa_window_pages) {
                return CODA_ERR_SWA_RING_PINNED;
            }
        }
        if (evict_from_vram && e->pinned_in_vram) {
            return CODA_ERR_SWA_RING_PINNED;
        }
        st = coda_page_payload_bytes(&store->cfg, e->token_count, &pbytes);
        if (st != CODA_OK) {
            return st;
        }
        if (pbytes > UINT32_MAX) {
            return CODA_ERR_OVERFLOW;
        }
        if (!add_size_checked(needed_bytes, pbytes, &needed_bytes)) {
            return CODA_ERR_OVERFLOW;
        }
    }

    if (store->slot_count > store->bufs.slot_cap ||
        (size_t)page_count > store->bufs.slot_cap - store->slot_count) {
        return CODA_ERR_SLOT_TABLE_FULL;
    }
    if (store->host_slab_used > store->bufs.host_slab_bytes ||
        needed_bytes > store->bufs.host_slab_bytes - store->host_slab_used) {
        return CODA_ERR_SLAB_FULL;
    }

    /* Phase 2: Commit offloaded pages atomically into host slab & slot table. */
    write_off = store->host_slab_used;
    for (p = page_start; p < page_end; ++p) {
        int pidx = coda_find_page_entry(store, seq_id, layer_idx, p);
        coda_page_entry_t *e = &store->bufs.pages[pidx];
        size_t sidx = store->slot_count++;
        coda_host_slot_t *s = &store->bufs.slots[sidx];
        size_t half = 0u, full = 0u;
        uint8_t *dst_ptr = store->bufs.host_slab + write_off;
        uint64_t gen = store->next_generation++;

        (void)coda_half_payload_bytes(&store->cfg, e->token_count, &half);
        full = half * 2u;

        memcpy(dst_ptr, e->vram_k, half);
        memcpy(dst_ptr + half, e->vram_v, half);

        memset(s, 0, sizeof(*s));
        s->magic = CODA_KV_SLOT_MAGIC;
        s->seq_id = seq_id;
        s->layer_idx = layer_idx;
        s->segment_idx = e->segment_idx;
        s->page_idx = p;
        s->token_count = e->token_count;
        s->num_kv_heads = store->cfg.num_kv_heads;
        s->head_dim = store->cfg.head_dim;
        s->payload_bytes = (uint32_t)full;
        s->expected_payload_bytes = (uint32_t)full;
        s->generation = gen;
        s->payload_offset = (uint64_t)write_off;
        s->dtype = store->cfg.dtype;
        s->active = 1u;
        s->fnv1a_digest = coda_compute_slot_digest(s, dst_ptr, full);

        e->generation = gen;
        e->host_slot_idx = (uint64_t)sidx;
        if (evict_from_vram) {
            e->location = (uint8_t)CODA_LOC_HOST;
            e->vram_k = NULL;
            e->vram_v = NULL;
            evicted_cnt += 1u;
        } else {
            e->location = (uint8_t)CODA_LOC_BOTH;
        }
        write_off += full;
        store->total_offloaded_pages += 1u;
    }

    store->host_slab_used = write_off;
    store->total_offloaded_segments += 1u;

    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->segment_idx = coda_layer_segment_idx(&store->cfg, layer_idx);
        out_stats->dma_seg_start = page_start / store->cfg.pages_per_dma_seg;
        out_stats->pages_offloaded = page_count;
        out_stats->pages_evicted_from_vram = (uint32_t)evicted_cnt;
        out_stats->bytes_written_to_host = (uint64_t)needed_bytes;
    }
    return CODA_OK;
}

static coda_status_t coda_validate_and_read_slot_ro(const coda_store_t *store,
                                                    const coda_page_entry_t *e,
                                                    size_t wire_bytes_received,
                                                    void *dst_k,
                                                    void *dst_v,
                                                    size_t dst_half_bytes,
                                                    size_t *out_bytes_read) {
    size_t half = 0u;
    size_t expected_full = 0u;
    const coda_host_slot_t *s;
    uint64_t end_off;
    const uint8_t *payload;
    uint64_t digest;
    uint32_t elems;
    coda_status_t st;

    if (e->host_slot_idx == CODA_INVALID_SLOT ||
        e->host_slot_idx >= (uint64_t)store->slot_count) {
        return CODA_ERR_PAGE_NOT_OFFLOADED;
    }
    s = &store->bufs.slots[e->host_slot_idx];
    st = coda_half_payload_bytes(&store->cfg, e->token_count, &half);
    if (st != CODA_OK) {
        return st;
    }
    if (!mul_size_checked(half, 2u, &expected_full)) {
        return CODA_ERR_OVERFLOW;
    }
    if (dst_half_bytes < half) {
        return CODA_ERR_SCRATCH_TOO_SMALL;
    }
    if (!s->active || s->magic != CODA_KV_SLOT_MAGIC) {
        return CODA_ERR_INTEGRITY_MISMATCH;
    }
    /* Metadata / ABA guard check (before trusting payload). */
    if (s->seq_id != e->seq_id ||
        s->layer_idx != e->layer_idx ||
        s->segment_idx != e->segment_idx ||
        s->page_idx != e->page_idx ||
        s->generation != e->generation ||
        s->dtype != store->cfg.dtype ||
        s->num_kv_heads != store->cfg.num_kv_heads ||
        s->head_dim != store->cfg.head_dim ||
        s->token_count != e->token_count) {
        return CODA_ERR_ABA_MISMATCH;
    }
    /* Truncation / length checks. */
    if ((size_t)s->expected_payload_bytes != expected_full ||
        (size_t)s->payload_bytes != expected_full ||
        wire_bytes_received < expected_full) {
        return CODA_ERR_TRUNCATED_PAGE;
    }
    if (!add_u64_checked(s->payload_offset, (uint64_t)s->payload_bytes, &end_off) ||
        end_off > (uint64_t)store->bufs.host_slab_bytes) {
        return CODA_ERR_TRUNCATED_PAGE;
    }

    payload = store->bufs.host_slab + (size_t)s->payload_offset;
    digest = coda_compute_slot_digest(s, payload, expected_full);
    if (digest != s->fnv1a_digest) {
        return CODA_ERR_INTEGRITY_MISMATCH;
    }
    elems = e->token_count * store->cfg.num_kv_heads * store->cfg.head_dim;
    if (!coda_values_finite(payload, elems, store->cfg.dtype) ||
        !coda_values_finite(payload + half, elems, store->cfg.dtype)) {
        return CODA_ERR_NON_FINITE;
    }

    memcpy(dst_k, payload, half);
    memcpy(dst_v, payload + half, half);
    if (out_bytes_read != NULL) {
        *out_bytes_read = expected_full;
    }
    return CODA_OK;
}

static coda_status_t coda_validate_and_read_slot(coda_store_t *store,
                                                 const coda_page_entry_t *e,
                                                 size_t wire_bytes_received,
                                                 void *dst_k,
                                                 void *dst_v,
                                                 size_t dst_half_bytes,
                                                 size_t *out_bytes_read) {
    coda_status_t st = coda_validate_and_read_slot_ro(store, e, wire_bytes_received,
                                                      dst_k, dst_v, dst_half_bytes,
                                                      out_bytes_read);
    if (st == CODA_ERR_ABA_MISMATCH) {
        store->total_aba_failures += 1u;
    } else if (st == CODA_ERR_INTEGRITY_MISMATCH ||
               st == CODA_ERR_TRUNCATED_PAGE ||
               st == CODA_ERR_NON_FINITE) {
        store->total_integrity_failures += 1u;
    }
    return st;
}

coda_status_t coda_fetch_page_verified(coda_store_t *store,
                                       uint32_t seq_id,
                                       uint32_t layer_idx,
                                       uint32_t page_idx,
                                       size_t wire_bytes_received,
                                       void *dst_k,
                                       void *dst_v,
                                       size_t dst_half_bytes) {
    int pidx;
    size_t read_bytes = 0u;
    coda_status_t st;

    if (!coda_store_ready(store)) {
        return CODA_ERR_UNINITIALIZED;
    }
    if (dst_k == NULL || dst_v == NULL) {
        return CODA_ERR_INVALID_ARG;
    }
    pidx = coda_find_page_entry(store, seq_id, layer_idx, page_idx);
    if (pidx < 0) {
        return CODA_ERR_PAGE_NOT_FOUND;
    }
    st = coda_validate_and_read_slot(store,
                                     &store->bufs.pages[pidx],
                                     wire_bytes_received,
                                     dst_k,
                                     dst_v,
                                     dst_half_bytes,
                                     &read_bytes);
    if (st == CODA_OK) {
        store->total_h2d_fetched_pages += 1u;
        store->total_h2d_fetched_bytes += (uint64_t)read_bytes;
    }
    return st;
}

/* Reader abstraction avoids VLAs and heap allocation during canonical attention. */
typedef struct coda_kv_reader {
    int is_strided;
    const void *const *k_pages;
    const void *const *v_pages;
    const uint8_t *k_base;
    const uint8_t *v_base;
    size_t page_stride_bytes;
    const uint32_t *tok_counts; /* Non-NULL if is_strided == 0 */
    const coda_store_t *store;  /* Non-NULL if reading tok_counts from store */
    uint32_t seq_id;
    uint32_t layer_idx;
} coda_kv_reader_t;

static const void *coda_reader_k(const coda_kv_reader_t *r, uint32_t p) {
    return r->is_strided ? (const void *)(r->k_base + (size_t)p * r->page_stride_bytes)
                         : r->k_pages[p];
}

static const void *coda_reader_v(const coda_kv_reader_t *r, uint32_t p) {
    return r->is_strided ? (const void *)(r->v_base + (size_t)p * r->page_stride_bytes)
                         : r->v_pages[p];
}

static uint32_t coda_reader_toks(const coda_kv_reader_t *r, uint32_t p) {
    if (r->tok_counts != NULL) {
        return r->tok_counts[p];
    }
    if (r->store != NULL) {
        int idx = coda_find_page_entry(r->store, r->seq_id, r->layer_idx, p);
        if (idx >= 0) {
            return r->store->bufs.pages[idx].token_count;
        }
    }
    return 0u;
}

static coda_status_t coda_compute_canonical_attn(const coda_model_cfg_t *cfg,
                                                 const coda_kv_reader_t *reader,
                                                 const uint32_t *selected_pages,
                                                 uint32_t selected_count,
                                                 const void *query,
                                                 void *out_attn,
                                                 void *scratch_scores,
                                                 size_t scratch_score_elems) {
    uint32_t H = cfg->num_kv_heads;
    uint32_t D = cfg->head_dim;
    size_t total_toks = 0u;
    uint32_t si;
    uint32_t h;

    for (si = 0u; si < selected_count; ++si) {
        uint32_t p = (selected_pages != NULL) ? selected_pages[si] : si;
        uint32_t tc = coda_reader_toks(reader, p);
        if (tc == 0u) {
            return CODA_ERR_PAGE_NOT_FOUND;
        }
        if (!add_size_checked(total_toks, (size_t)tc, &total_toks)) {
            return CODA_ERR_OVERFLOW;
        }
    }
    if (total_toks == 0u) {
        return CODA_ERR_INVALID_ARG;
    }
    if (scratch_scores == NULL || scratch_score_elems < total_toks) {
        return CODA_ERR_SCRATCH_TOO_SMALL;
    }

    if (cfg->dtype == (uint8_t)CODA_DTYPE_FP32) {
        const float *q = (const float *)query;
        float *out = (float *)out_attn;
        float *scores = (float *)scratch_scores;
        float inv_sqrt_d = 1.0f / sqrtf((float)D);

        if (!coda_values_finite(q, H * D, cfg->dtype)) {
            return CODA_ERR_NON_FINITE;
        }
        for (h = 0u; h < H; ++h) {
            const float *qh = q + (size_t)h * (size_t)D;
            size_t pos = 0u;
            float max_s = -FLT_MAX;
            float denom = 0.0f;
            uint32_t d;

            /* Pass 1: dot products & max score in canonical page/token order. */
            for (si = 0u; si < selected_count; ++si) {
                uint32_t p = (selected_pages != NULL) ? selected_pages[si] : si;
                uint32_t tc = coda_reader_toks(reader, p);
                const float *kp = (const float *)coda_reader_k(reader, p);
                uint32_t t;
                for (t = 0u; t < tc; ++t) {
                    const float *kt = kp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                    float dot = 0.0f;
                    for (d = 0u; d < D; ++d) {
                        dot += qh[d] * kt[d];
                    }
                    dot *= inv_sqrt_d;
                    if (!isfinite(dot)) {
                        return CODA_ERR_NON_FINITE;
                    }
                    scores[pos] = dot;
                    if (pos == 0u || dot > max_s) {
                        max_s = dot;
                    }
                    pos += 1u;
                }
            }

            /* Pass 2: max-subtracted weights & denom in canonical order. */
            for (pos = 0u; pos < total_toks; ++pos) {
                float w = expf(scores[pos] - max_s);
                if (!isfinite(w)) {
                    return CODA_ERR_NON_FINITE;
                }
                scores[pos] = w;
                denom += w;
            }
            if (!isfinite(denom) || denom <= 0.0f) {
                return CODA_ERR_NON_FINITE;
            }

            /* Pass 3: weighted sum over V in canonical page/token order. */
            for (d = 0u; d < D; ++d) {
                float acc = 0.0f;
                pos = 0u;
                for (si = 0u; si < selected_count; ++si) {
                    uint32_t p = (selected_pages != NULL) ? selected_pages[si] : si;
                    uint32_t tc = coda_reader_toks(reader, p);
                    const float *vp = (const float *)coda_reader_v(reader, p);
                    uint32_t t;
                    for (t = 0u; t < tc; ++t) {
                        const float *vt = vp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                        acc += (scores[pos] / denom) * vt[d];
                        pos += 1u;
                    }
                }
                if (!isfinite(acc)) {
                    return CODA_ERR_NON_FINITE;
                }
                out[(size_t)h * (size_t)D + (size_t)d] = acc;
            }
        }
        return CODA_OK;
    }

    if (cfg->dtype == (uint8_t)CODA_DTYPE_FP64) {
        const double *q = (const double *)query;
        double *out = (double *)out_attn;
        double *scores = (double *)scratch_scores;
        double inv_sqrt_d = 1.0 / sqrt((double)D);

        if (!coda_values_finite(q, H * D, cfg->dtype)) {
            return CODA_ERR_NON_FINITE;
        }
        for (h = 0u; h < H; ++h) {
            const double *qh = q + (size_t)h * (size_t)D;
            size_t pos = 0u;
            double max_s = -DBL_MAX;
            double denom = 0.0;
            uint32_t d;

            for (si = 0u; si < selected_count; ++si) {
                uint32_t p = (selected_pages != NULL) ? selected_pages[si] : si;
                uint32_t tc = coda_reader_toks(reader, p);
                const double *kp = (const double *)coda_reader_k(reader, p);
                uint32_t t;
                for (t = 0u; t < tc; ++t) {
                    const double *kt = kp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                    double dot = 0.0;
                    for (d = 0u; d < D; ++d) {
                        dot += qh[d] * kt[d];
                    }
                    dot *= inv_sqrt_d;
                    if (!isfinite(dot)) {
                        return CODA_ERR_NON_FINITE;
                    }
                    scores[pos] = dot;
                    if (pos == 0u || dot > max_s) {
                        max_s = dot;
                    }
                    pos += 1u;
                }
            }

            for (pos = 0u; pos < total_toks; ++pos) {
                double w = exp(scores[pos] - max_s);
                if (!isfinite(w)) {
                    return CODA_ERR_NON_FINITE;
                }
                scores[pos] = w;
                denom += w;
            }
            if (!isfinite(denom) || denom <= 0.0) {
                return CODA_ERR_NON_FINITE;
            }

            for (d = 0u; d < D; ++d) {
                double acc = 0.0;
                pos = 0u;
                for (si = 0u; si < selected_count; ++si) {
                    uint32_t p = (selected_pages != NULL) ? selected_pages[si] : si;
                    uint32_t tc = coda_reader_toks(reader, p);
                    const double *vp = (const double *)coda_reader_v(reader, p);
                    uint32_t t;
                    for (t = 0u; t < tc; ++t) {
                        const double *vt = vp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                        acc += (scores[pos] / denom) * vt[d];
                        pos += 1u;
                    }
                }
                if (!isfinite(acc)) {
                    return CODA_ERR_NON_FINITE;
                }
                out[(size_t)h * (size_t)D + (size_t)d] = acc;
            }
        }
        return CODA_OK;
    }

    return CODA_ERR_INVALID_ARG;
}

coda_status_t coda_attention_reference(const coda_model_cfg_t *cfg,
                                       uint32_t num_pages,
                                       const uint32_t *token_counts,
                                       const void *const *k_pages,
                                       const void *const *v_pages,
                                       const void *query,
                                       void *out_attn,
                                       void *scratch_scores,
                                       size_t scratch_score_elems) {
    coda_kv_reader_t reader;
    if (cfg == NULL || num_pages == 0u || token_counts == NULL ||
        k_pages == NULL || v_pages == NULL || query == NULL || out_attn == NULL) {
        return CODA_ERR_INVALID_ARG;
    }
    memset(&reader, 0, sizeof(reader));
    reader.is_strided = 0;
    reader.k_pages = k_pages;
    reader.v_pages = v_pages;
    reader.tok_counts = token_counts;
    return coda_compute_canonical_attn(cfg, &reader, NULL, num_pages,
                                       query, out_attn, scratch_scores, scratch_score_elems);
}

static coda_status_t coda_score_page_importance(const coda_model_cfg_t *cfg,
                                                const void *k_page,
                                                uint32_t token_count,
                                                const void *query,
                                                double *out_score) {
    uint32_t H = cfg->num_kv_heads;
    uint32_t D = cfg->head_dim;
    uint32_t h, t, d;
    double best = -DBL_MAX;

    if (cfg->dtype == (uint8_t)CODA_DTYPE_FP32) {
        const float *q = (const float *)query;
        const float *kp = (const float *)k_page;
        double inv = 1.0 / sqrt((double)D);
        for (h = 0u; h < H; ++h) {
            for (t = 0u; t < token_count; ++t) {
                const float *kt = kp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                double dot = 0.0;
                for (d = 0u; d < D; ++d) {
                    dot += (double)q[(size_t)h * (size_t)D + (size_t)d] * (double)kt[d];
                }
                dot *= inv;
                if (!isfinite(dot)) {
                    return CODA_ERR_NON_FINITE;
                }
                if (dot > best) {
                    best = dot;
                }
            }
        }
    } else if (cfg->dtype == (uint8_t)CODA_DTYPE_FP64) {
        const double *q = (const double *)query;
        const double *kp = (const double *)k_page;
        double inv = 1.0 / sqrt((double)D);
        for (h = 0u; h < H; ++h) {
            for (t = 0u; t < token_count; ++t) {
                const double *kt = kp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                double dot = 0.0;
                for (d = 0u; d < D; ++d) {
                    dot += q[(size_t)h * (size_t)D + (size_t)d] * kt[d];
                }
                dot *= inv;
                if (!isfinite(dot)) {
                    return CODA_ERR_NON_FINITE;
                }
                if (dot > best) {
                    best = dot;
                }
            }
        }
    } else {
        return CODA_ERR_INVALID_ARG;
    }

    *out_score = best;
    return CODA_OK;
}

coda_status_t coda_sparse_draft_select_and_attn(
    const coda_store_t *store,
    uint32_t seq_id,
    uint32_t layer_idx,
    uint32_t num_pages,
    uint32_t draft_k,
    int keep_sink_page0,
    int keep_recent_page,
    const void *query,
    uint32_t *out_selected_pages,
    void *out_draft_attn,
    void *scratch_scores,
    size_t scratch_score_elems,
    void *scratch_k_page,
    void *scratch_v_page,
    size_t scratch_page_half_bytes,
    coda_draft_stats_t *out_stats) {
    uint32_t chosen = 0u;
    uint32_t p, i, j;
    uint32_t vram_hits = 0u;
    uint32_t host_fetches = 0u;
    uint64_t bytes_saved = 0u;
    uint64_t bytes_read = 0u;
    size_t max_half = 0u;
    coda_status_t st;

    if (!coda_store_ready(store)) {
        return CODA_ERR_UNINITIALIZED;
    }
    if (num_pages == 0u || draft_k == 0u || draft_k > num_pages ||
        query == NULL || out_selected_pages == NULL || out_draft_attn == NULL ||
        scratch_k_page == NULL || scratch_v_page == NULL) {
        return CODA_ERR_INVALID_ARG;
    }
    st = coda_half_payload_bytes(&store->cfg, store->cfg.tokens_per_page, &max_half);
    if (st != CODA_OK) {
        return st;
    }
    if (scratch_page_half_bytes < max_half) {
        return CODA_ERR_SCRATCH_TOO_SMALL;
    }

    /* Seed mandatory sink / recent pages first. */
    if (keep_sink_page0 && chosen < draft_k) {
        out_selected_pages[chosen++] = 0u;
    }
    if (keep_recent_page && chosen < draft_k && (num_pages - 1u) != 0u) {
        out_selected_pages[chosen++] = num_pages - 1u;
    }

    /* Greedy top-k block-importance selection (O(draft_k * num_pages), 0 malloc). */
    while (chosen < draft_k) {
        int found = 0;
        double best_sc = -DBL_MAX;
        uint32_t best_p = 0u;

        for (p = 0u; p < num_pages; ++p) {
            int already = 0;
            int eidx;
            const coda_page_entry_t *e;
            const void *kp = NULL;
            double sc = 0.0;

            for (i = 0u; i < chosen; ++i) {
                if (out_selected_pages[i] == p) {
                    already = 1;
                    break;
                }
            }
            if (already) {
                continue;
            }
            eidx = coda_find_page_entry(store, seq_id, layer_idx, p);
            if (eidx < 0) {
                return CODA_ERR_PAGE_NOT_FOUND;
            }
            e = &store->bufs.pages[eidx];
            if (e->location == (uint8_t)CODA_LOC_VRAM || e->location == (uint8_t)CODA_LOC_BOTH) {
                kp = e->vram_k;
            } else {
                size_t rb = 0u;
                coda_status_t rst = coda_validate_and_read_slot_ro(
                    store, e, SIZE_MAX,
                    scratch_k_page, scratch_v_page, scratch_page_half_bytes, &rb);
                if (rst != CODA_OK) {
                    return rst;
                }
                kp = scratch_k_page;
            }
            st = coda_score_page_importance(&store->cfg, kp, e->token_count, query, &sc);
            if (st != CODA_OK) {
                return st;
            }
            if (!found || sc > best_sc) {
                found = 1;
                best_sc = sc;
                best_p = p;
            }
        }
        if (!found) {
            return CODA_ERR_PAGE_NOT_FOUND;
        }
        out_selected_pages[chosen++] = best_p;
    }

    /* Sort selected pages into canonical ascending page_idx order. */
    for (i = 0u; i < chosen; ++i) {
        for (j = i + 1u; j < chosen; ++j) {
            if (out_selected_pages[j] < out_selected_pages[i]) {
                uint32_t tmp = out_selected_pages[i];
                out_selected_pages[i] = out_selected_pages[j];
                out_selected_pages[j] = tmp;
            }
        }
    }

    /* Tally H2D hits vs misses & skipped offloaded bytes. */
    for (p = 0u; p < num_pages; ++p) {
        int is_sel = 0;
        int eidx = coda_find_page_entry(store, seq_id, layer_idx, p);
        const coda_page_entry_t *e;
        size_t full = 0u;
        if (eidx < 0) {
            return CODA_ERR_PAGE_NOT_FOUND;
        }
        e = &store->bufs.pages[eidx];
        st = coda_page_payload_bytes(&store->cfg, e->token_count, &full);
        if (st != CODA_OK) {
            return st;
        }
        for (i = 0u; i < chosen; ++i) {
            if (out_selected_pages[i] == p) {
                is_sel = 1;
                break;
            }
        }
        if (is_sel) {
            if (e->location == (uint8_t)CODA_LOC_VRAM || e->location == (uint8_t)CODA_LOC_BOTH) {
                vram_hits += 1u;
            } else {
                host_fetches += 1u;
                bytes_read += (uint64_t)full;
            }
        } else {
            bytes_saved += (uint64_t)full;
        }
    }

    /* Compute approximate draft attention strictly over the selected subset. */
    {
        uint32_t H = store->cfg.num_kv_heads;
        uint32_t D = store->cfg.head_dim;
        size_t total_toks = 0u;
        uint32_t h;
        for (i = 0u; i < chosen; ++i) {
            int eidx = coda_find_page_entry(store, seq_id, layer_idx, out_selected_pages[i]);
            if (eidx < 0) {
                return CODA_ERR_PAGE_NOT_FOUND;
            }
            total_toks += (size_t)store->bufs.pages[eidx].token_count;
        }
        if (scratch_scores == NULL || scratch_score_elems < total_toks) {
            return CODA_ERR_SCRATCH_TOO_SMALL;
        }

        if (store->cfg.dtype == (uint8_t)CODA_DTYPE_FP32) {
            const float *q = (const float *)query;
            float *out = (float *)out_draft_attn;
            float *scores = (float *)scratch_scores;
            float inv = 1.0f / sqrtf((float)D);
            for (h = 0u; h < H; ++h) {
                const float *qh = q + (size_t)h * (size_t)D;
                size_t pos = 0u;
                float max_s = -FLT_MAX;
                float denom = 0.0f;
                uint32_t d;
                for (i = 0u; i < chosen; ++i) {
                    int eidx = coda_find_page_entry(store, seq_id, layer_idx, out_selected_pages[i]);
                    const coda_page_entry_t *e = &store->bufs.pages[eidx];
                    const float *kp;
                    uint32_t t;
                    if (e->location == (uint8_t)CODA_LOC_VRAM || e->location == (uint8_t)CODA_LOC_BOTH) {
                        kp = (const float *)e->vram_k;
                    } else {
                        coda_status_t rst = coda_validate_and_read_slot_ro(
                            store, e, SIZE_MAX,
                            scratch_k_page, scratch_v_page, scratch_page_half_bytes, NULL);
                        if (rst != CODA_OK) {
                            return rst;
                        }
                        kp = (const float *)scratch_k_page;
                    }
                    for (t = 0u; t < e->token_count; ++t) {
                        const float *kt = kp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                        float dot = 0.0f;
                        for (d = 0u; d < D; ++d) {
                            dot += qh[d] * kt[d];
                        }
                        dot *= inv;
                        scores[pos] = dot;
                        if (pos == 0u || dot > max_s) { max_s = dot; }
                        pos += 1u;
                    }
                }
                for (pos = 0u; pos < total_toks; ++pos) {
                    float w = expf(scores[pos] - max_s);
                    scores[pos] = w;
                    denom += w;
                }
                for (d = 0u; d < D; ++d) {
                    float acc = 0.0f;
                    pos = 0u;
                    for (i = 0u; i < chosen; ++i) {
                        int eidx = coda_find_page_entry(store, seq_id, layer_idx, out_selected_pages[i]);
                        const coda_page_entry_t *e = &store->bufs.pages[eidx];
                        const float *vp;
                        uint32_t t;
                        if (e->location == (uint8_t)CODA_LOC_VRAM || e->location == (uint8_t)CODA_LOC_BOTH) {
                            vp = (const float *)e->vram_v;
                        } else {
                            coda_status_t rst = coda_validate_and_read_slot_ro(
                                store, e, SIZE_MAX,
                                scratch_k_page, scratch_v_page, scratch_page_half_bytes, NULL);
                            if (rst != CODA_OK) {
                                return rst;
                            }
                            vp = (const float *)scratch_v_page;
                        }
                        for (t = 0u; t < e->token_count; ++t) {
                            const float *vt = vp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                            acc += (scores[pos] / denom) * vt[d];
                            pos += 1u;
                        }
                    }
                    out[(size_t)h * (size_t)D + (size_t)d] = acc;
                }
            }
        } else {
            const double *q = (const double *)query;
            double *out = (double *)out_draft_attn;
            double *scores = (double *)scratch_scores;
            double inv = 1.0 / sqrt((double)D);
            for (h = 0u; h < H; ++h) {
                const double *qh = q + (size_t)h * (size_t)D;
                size_t pos = 0u;
                double max_s = -DBL_MAX;
                double denom = 0.0;
                uint32_t d;
                for (i = 0u; i < chosen; ++i) {
                    int eidx = coda_find_page_entry(store, seq_id, layer_idx, out_selected_pages[i]);
                    const coda_page_entry_t *e = &store->bufs.pages[eidx];
                    const double *kp;
                    uint32_t t;
                    if (e->location == (uint8_t)CODA_LOC_VRAM || e->location == (uint8_t)CODA_LOC_BOTH) {
                        kp = (const double *)e->vram_k;
                    } else {
                        coda_status_t rst = coda_validate_and_read_slot_ro(
                            store, e, SIZE_MAX,
                            scratch_k_page, scratch_v_page, scratch_page_half_bytes, NULL);
                        if (rst != CODA_OK) {
                            return rst;
                        }
                        kp = (const double *)scratch_k_page;
                    }
                    for (t = 0u; t < e->token_count; ++t) {
                        const double *kt = kp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                        double dot = 0.0;
                        for (d = 0u; d < D; ++d) {
                            dot += qh[d] * kt[d];
                        }
                        dot *= inv;
                        scores[pos] = dot;
                        if (pos == 0u || dot > max_s) { max_s = dot; }
                        pos += 1u;
                    }
                }
                for (pos = 0u; pos < total_toks; ++pos) {
                    double w = exp(scores[pos] - max_s);
                    scores[pos] = w;
                    denom += w;
                }
                for (d = 0u; d < D; ++d) {
                    double acc = 0.0;
                    pos = 0u;
                    for (i = 0u; i < chosen; ++i) {
                        int eidx = coda_find_page_entry(store, seq_id, layer_idx, out_selected_pages[i]);
                        const coda_page_entry_t *e = &store->bufs.pages[eidx];
                        const double *vp;
                        uint32_t t;
                        if (e->location == (uint8_t)CODA_LOC_VRAM || e->location == (uint8_t)CODA_LOC_BOTH) {
                            vp = (const double *)e->vram_v;
                        } else {
                            coda_status_t rst = coda_validate_and_read_slot_ro(
                                store, e, SIZE_MAX,
                                scratch_k_page, scratch_v_page, scratch_page_half_bytes, NULL);
                            if (rst != CODA_OK) {
                                return rst;
                            }
                            vp = (const double *)scratch_v_page;
                        }
                        for (t = 0u; t < e->token_count; ++t) {
                            const double *vt = vp + ((size_t)t * (size_t)H + (size_t)h) * (size_t)D;
                            acc += (scores[pos] / denom) * vt[d];
                            pos += 1u;
                        }
                    }
                    out[(size_t)h * (size_t)D + (size_t)d] = acc;
                }
            }
        }
    }

    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->total_pages = num_pages;
        out_stats->draft_k_pages = chosen;
        out_stats->vram_hit_pages = vram_hits;
        out_stats->host_fetch_pages = host_fetches;
        out_stats->h2d_bytes_saved = bytes_saved;
        out_stats->h2d_bytes_read = bytes_read;
    }
    return CODA_OK;
}

coda_status_t coda_full_verify_attention(coda_store_t *store,
                                         uint32_t seq_id,
                                         uint32_t layer_idx,
                                         uint32_t num_pages,
                                         const void *query,
                                         const coda_verify_scratch_t *scratch,
                                         void *out_attn,
                                         coda_verify_stats_t *out_stats) {
    size_t max_half = 0u;
    size_t out_bytes = 0u;
    size_t es;
    size_t tmp_sz;
    uint32_t p;
    uint32_t vram_reused = 0u;
    uint32_t host_fetched = 0u;
    uint64_t h2d_bytes = 0u;
    coda_status_t st;
    coda_kv_reader_t reader;

    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->total_pages = num_pages;
    }
    if (!coda_store_ready(store)) {
        return CODA_ERR_UNINITIALIZED;
    }
    if (num_pages == 0u || layer_idx >= store->cfg.num_layers ||
        query == NULL || scratch == NULL || out_attn == NULL) {
        return CODA_ERR_INVALID_ARG;
    }
    if (coda_layer_kind_cfg(&store->cfg, layer_idx) == CODA_LAYER_GDN) {
        if (out_stats != NULL) {
            out_stats->rolled_back = 1;
            out_stats->fail_reason = CODA_ERR_GDN_EVICT_FORBIDDEN;
        }
        store->total_rollbacks += 1u;
        return CODA_ERR_GDN_EVICT_FORBIDDEN;
    }

    es = coda_elem_size(store->cfg.dtype);
    st = coda_half_payload_bytes(&store->cfg, store->cfg.tokens_per_page, &max_half);
    if (st != CODA_OK) {
        return st;
    }
    if (!mul_size_checked((size_t)store->cfg.num_kv_heads, (size_t)store->cfg.head_dim, &tmp_sz) ||
        !mul_size_checked(tmp_sz, es, &out_bytes)) {
        return CODA_ERR_OVERFLOW;
    }
    if (scratch->merged_k_buf == NULL || scratch->merged_v_buf == NULL ||
        scratch->attn_stage_buf == NULL ||
        scratch->max_page_half_bytes < max_half ||
        scratch->attn_stage_bytes < out_bytes) {
        return CODA_ERR_SCRATCH_TOO_SMALL;
    }

    /* Step 1: Verify GDN recurrent states are untouched & lossless on-device. */
    st = coda_verify_gdn_states_intact(store);
    if (st != CODA_OK) {
        store->total_rollbacks += 1u;
        if (out_stats != NULL) {
            out_stats->gdn_states_intact = 0;
            out_stats->rolled_back = 1;
            out_stats->fail_reason = st;
        }
        return st;
    }
    if (out_stats != NULL) {
        out_stats->gdn_states_intact = 1;
    }

    /* Step 2: Merge VRAM-resident pages + verified host-RAM offloaded pages
     * into canonical page order 0..num_pages-1 inside scratch buffers.
     * `out_attn` is NOT touched until all pages & attention succeed. */
    for (p = 0u; p < num_pages; ++p) {
        int eidx = coda_find_page_entry(store, seq_id, layer_idx, p);
        const coda_page_entry_t *e;
        uint8_t *dst_k = (uint8_t *)scratch->merged_k_buf + (size_t)p * scratch->max_page_half_bytes;
        uint8_t *dst_v = (uint8_t *)scratch->merged_v_buf + (size_t)p * scratch->max_page_half_bytes;
        size_t half = 0u;

        if (eidx < 0) {
            st = CODA_ERR_PAGE_NOT_FOUND;
            goto rollback;
        }
        e = &store->bufs.pages[eidx];
        st = coda_half_payload_bytes(&store->cfg, e->token_count, &half);
        if (st != CODA_OK) {
            goto rollback;
        }

        if (e->location == (uint8_t)CODA_LOC_VRAM || e->location == (uint8_t)CODA_LOC_BOTH) {
            uint32_t elems = e->token_count * store->cfg.num_kv_heads * store->cfg.head_dim;
            if (e->vram_k == NULL || e->vram_v == NULL) {
                st = CODA_ERR_PAGE_NOT_FOUND;
                goto rollback;
            }
            if (!coda_values_finite(e->vram_k, elems, store->cfg.dtype) ||
                !coda_values_finite(e->vram_v, elems, store->cfg.dtype)) {
                st = CODA_ERR_NON_FINITE;
                goto rollback;
            }
            memcpy(dst_k, e->vram_k, half);
            memcpy(dst_v, e->vram_v, half);
            vram_reused += 1u;
        } else if (e->location == (uint8_t)CODA_LOC_HOST) {
            size_t rb = 0u;
            st = coda_validate_and_read_slot(store, e, SIZE_MAX,
                                             dst_k, dst_v,
                                             scratch->max_page_half_bytes,
                                             &rb);
            if (st != CODA_OK) {
                goto rollback;
            }
            host_fetched += 1u;
            h2d_bytes += (uint64_t)rb;
        } else {
            st = CODA_ERR_PAGE_NOT_FOUND;
            goto rollback;
        }
    }

    /* Step 3: Execute exact canonical page-ordered attention into staging. */
    memset(&reader, 0, sizeof(reader));
    reader.is_strided = 1;
    reader.k_base = (const uint8_t *)scratch->merged_k_buf;
    reader.v_base = (const uint8_t *)scratch->merged_v_buf;
    reader.page_stride_bytes = scratch->max_page_half_bytes;
    reader.store = store;
    reader.seq_id = seq_id;
    reader.layer_idx = layer_idx;

    st = coda_compute_canonical_attn(&store->cfg, &reader, NULL, num_pages,
                                     query, scratch->attn_stage_buf,
                                     scratch->score_buf, scratch->score_cap_elems);
    if (st != CODA_OK) {
        goto rollback;
    }

    /* Step 4: Re-verify GDN states before committing output. */
    st = coda_verify_gdn_states_intact(store);
    if (st != CODA_OK) {
        if (out_stats != NULL) {
            out_stats->gdn_states_intact = 0;
        }
        goto rollback;
    }

    /* Atomic commit to caller output buffer. */
    memcpy(out_attn, scratch->attn_stage_buf, out_bytes);
    store->total_h2d_fetched_pages += (uint64_t)host_fetched;
    store->total_h2d_fetched_bytes += h2d_bytes;

    if (out_stats != NULL) {
        out_stats->vram_reused_pages = vram_reused;
        out_stats->host_fetched_pages = host_fetched;
        out_stats->host_verified_pages = host_fetched;
        out_stats->h2d_bytes_transferred = h2d_bytes;
        out_stats->rolled_back = 0;
        out_stats->fail_reason = CODA_OK;
    }
    return CODA_OK;

rollback:
    store->total_rollbacks += 1u;
    if (out_stats != NULL) {
        out_stats->vram_reused_pages = vram_reused;
        out_stats->host_fetched_pages = host_fetched;
        out_stats->host_verified_pages = host_fetched;
        out_stats->h2d_bytes_transferred = h2d_bytes;
        out_stats->rolled_back = 1;
        out_stats->fail_reason = st;
    }
    return st;
}

coda_status_t coda_simulate_step(const coda_sim_cfg_t *cfg,
                                 coda_sim_result_t *out) {
    double bw_bytes_per_ms;
    double naive_h2d_ms;
    double missing_frac;
    double coda_h2d_per_pass;
    double coda_h2d_ms_total;
    double exposed_h2d_ms;
    double total_draft_ms;
    double coda_pass_ms;

    if (cfg == NULL || out == NULL) {
        return CODA_ERR_INVALID_ARG;
    }
    if (!isfinite(cfg->kv_total_bytes) || cfg->kv_total_bytes <= 0.0 ||
        !isfinite(cfg->sparse_vram_frac) || cfg->sparse_vram_frac < 0.0 || cfg->sparse_vram_frac >= 1.0 ||
        !isfinite(cfg->draft_accept_tokens) || cfg->draft_accept_tokens < 1.0 ||
        !isfinite(cfg->pcie_h2d_gbps) || cfg->pcie_h2d_gbps <= 0.0 ||
        !isfinite(cfg->draft_compute_ms) || cfg->draft_compute_ms < 0.0 ||
        !isfinite(cfg->verify_compute_ms) || cfg->verify_compute_ms <= 0.0 ||
        !isfinite(cfg->pipeline_overlap_frac) || cfg->pipeline_overlap_frac < 0.0 || cfg->pipeline_overlap_frac > 1.0 ||
        !isfinite(cfg->h2d_queue_util) || cfg->h2d_queue_util < 0.0 || cfg->h2d_queue_util > 1.0) {
        return CODA_ERR_INVALID_ARG;
    }

    memset(out, 0, sizeof(*out));
    bw_bytes_per_ms = cfg->pcie_h2d_gbps * 1e6; /* GB/s -> bytes/ms */
    naive_h2d_ms = cfg->kv_total_bytes / bw_bytes_per_ms;
    missing_frac = 1.0 - cfg->sparse_vram_frac;
    coda_h2d_per_pass = cfg->kv_total_bytes * missing_frac;
    coda_h2d_ms_total = coda_h2d_per_pass / bw_bytes_per_ms;
    exposed_h2d_ms = coda_h2d_ms_total * (1.0 - cfg->pipeline_overlap_frac);
    total_draft_ms = cfg->draft_compute_ms * cfg->draft_accept_tokens;
    coda_pass_ms = total_draft_ms + cfg->verify_compute_ms + exposed_h2d_ms;

    out->naive_h2d_bytes_per_tok = cfg->kv_total_bytes;
    out->coda_h2d_bytes_per_tok = coda_h2d_per_pass / cfg->draft_accept_tokens;
    out->h2d_traffic_reduction_x = out->naive_h2d_bytes_per_tok / out->coda_h2d_bytes_per_tok;
    out->naive_ms_per_tok = cfg->verify_compute_ms + naive_h2d_ms;
    out->coda_ms_per_tok = coda_pass_ms / cfg->draft_accept_tokens;
    out->sim_speedup_x = out->naive_ms_per_tok / out->coda_ms_per_tok;

    /* Pillar 2: bandwidth-aware mixed draft+verify scheduler heuristic [MODEL_ASSUMPTION]. */
    if (cfg->pending_verify_reqs > 0u && cfg->pending_draft_reqs > 0u) {
        if (cfg->h2d_queue_util >= 0.80) {
            out->action = CODA_SCHED_DRAFT_BATCH;
        } else if (cfg->pipeline_overlap_frac >= 0.25) {
            out->action = CODA_SCHED_MIXED_PREFETCH;
        } else {
            out->action = CODA_SCHED_VERIFY_BATCH;
        }
    } else if (cfg->pending_verify_reqs > 0u) {
        out->action = CODA_SCHED_VERIFY_BATCH;
    } else {
        out->action = CODA_SCHED_DRAFT_BATCH;
    }
    return CODA_OK;
}
