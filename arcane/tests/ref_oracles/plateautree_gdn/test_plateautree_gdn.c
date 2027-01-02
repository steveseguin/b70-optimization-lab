/* SPDX-License-Identifier: MIT-0 */
/*
 * test_plateautree_gdn.c — Comprehensive strict ISO C99 test suite for K8
 * reference oracle (plateautree_gdn.{h,c}).
 *
 * Verifies:
 *   1. Standard Castagnoli CRC-32C & FNV-1a 64-bit known-answer test vectors.
 *   2. MoE coupon-collector math matching spec_dmtp_d3tree_and_gpu_sampler.md.
 *   3. PlateauTree MoE expert-fanout pruner:
 *      - budget cap enforcement (unique_experts_total <= cap)
 *      - root preservation & strict ancestor closure & compacted remapping
 *      - elimination of simulated sub-1.0x MoE regressions [MODEL_ASSUMPTION]
 *      - high-reuse dense tree selection, high-conf linear selection, AR fallback
 *      - free-expert-reuse (delta == 0) preference & tile-boundary guard
 *      - fail-closed rejection: self-loop, mutual cycle, orphan, forward ref,
 *        bad depth, NaN/Inf prob/score, negative prob, >1 prob, bad expert ID,
 *        n_nodes overflow, impossible root budget, duplicate expert dedup
 *   4. B<=3..4 Wide-MTP batch gate:
 *      - stateless sweep B=1..12 for max_wide_batch=3 (default) and 4
 *      - narrow MTP fallback option, disabled gate, B=0 reject
 *      - live perf regression & NaN/Inf speedup fail-closed
 *      - stateful immediate fast-cut & dwell hysteresis recovery
 *   5. CONF_GATE=0.85 confidence hysteresis state machine:
 *      - no rapid flapping around 0.85 (0.849 / 0.851 / deadband)
 *      - clean TREE <-> LINEAR_CHAIN transitions after consec + dwell
 *      - optional EMA mode
 *      - NaN, +Inf, -Inf, <0, >1 fail-closed immediately to FAIL_SAFE_AR
 *        without poisoning EMA, then clean recovery after recover_consecutive
 *   6. 257-float GDN checkpoint/rollback/replay ring:
 *      - exact 0-ULP memcmp == 0 roundtrip incl. -0.0f, +0.0f, subnormals,
 *        min/max normal finite floats, exact bit patterns
 *      - multi-step draft-accept & draft-reject replay equivalence
 *        (memcmp == 0 vs clean uncorrupted sequential baseline)
 *      - fail-closed on EVERY corrupt/invalid case, verifying 0xA5 sentinel
 *        destination buffer is 100% untouched:
 *          * payload single-bit flip (CRC-32C mismatch)
 *          * CRC recomputed, FNV-1a64 mismatch (PTG_ERR_BAD_FNV64)
 *          * bad magic (PTG_ERR_BAD_MAGIC)
 *          * bad version (PTG_ERR_BAD_VERSION)
 *          * bad header CRC (PTG_ERR_BAD_HDR_CRC)
 *          * bad header reserved/flags/size/trailing bytes
 *          * ring wraparound ABA mismatch (PTG_ERR_ABA_MISMATCH)
 *          * cross-slot frame swap (PTG_ERR_ABA_MISMATCH)
 *          * truncated lengths (0, 1, 63, 64, 1091 bytes)
 *          * injected qNaN, sNaN-pattern, +Inf, -Inf with VALID recomputed
 *            CRC-32C + FNV-1a64 + hdr CRC (PTG_ERR_NON_FINITE)
 *          * save-time NaN/Inf rejection leaves ring slot & generation intact
 *          * generation exhaustion (UINT64_MAX) fails closed
 *          * failing replay step leaves destination 0xA5 sentinel & ring intact
 */
#include "plateautree_gdn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_tests_run = 0u;
static uint32_t g_tests_failed = 0u;
static uint32_t g_assertions = 0u;
static uint32_t g_failures = 0u;

#define PTG_EXPECT(cond) do {                                            \
    g_assertions += 1u;                                                  \
    if (!(cond)) {                                                       \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        g_failures += 1u;                                                \
        return;                                                          \
    }                                                                    \
} while (0)

#define PTG_RUN_TEST(fn) do {                                            \
    uint32_t before_fail = g_failures;                                   \
    g_tests_run += 1u;                                                   \
    fn();                                                                \
    if (g_failures == before_fail) {                                     \
        printf("  [PASS] %s\n", #fn);                                    \
    } else {                                                             \
        g_tests_failed += 1u;                                            \
        printf("  [FAIL] %s\n", #fn);                                    \
    }                                                                    \
} while (0)

static float u32_bits_to_f32(uint32_t bits)
{
    float v = 0.0f;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static uint32_t f32_to_u32_bits(float v)
{
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static void put_le32_t(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_le64_t(uint8_t *dst, uint64_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
    dst[4] = (uint8_t)((v >> 32) & 0xFFu);
    dst[5] = (uint8_t)((v >> 40) & 0xFFu);
    dst[6] = (uint8_t)((v >> 48) & 0xFFu);
    dst[7] = (uint8_t)((v >> 56) & 0xFFu);
}

static void recompute_frame_hdr_crc(uint8_t frame[PTG_GDN_FRAME_BYTES])
{
    put_le32_t(frame + 60u, ptg_crc32c(frame, 60u));
}

static void fill_sentinel(uint8_t *buf, size_t nbytes)
{
    memset(buf, 0xA5, nbytes);
}

static bool is_all_sentinel(const uint8_t *buf, size_t nbytes)
{
    size_t i;
    for (i = 0u; i < nbytes; ++i) {
        if (buf[i] != 0xA5u) {
            return false;
        }
    }
    return true;
}

static void fill_gdn_pattern(float st[PTG_GDN_RECORD_FLOATS], uint32_t seed)
{
    uint32_t i;
    for (i = 0u; i < PTG_GDN_RECORD_FLOATS; ++i) {
        if (i == 0u) {
            st[i] = u32_bits_to_f32(0x80000000u); /* -0.0f */
        } else if (i == 1u) {
            st[i] = u32_bits_to_f32(0x00000000u); /* +0.0f */
        } else if (i == 2u) {
            st[i] = u32_bits_to_f32(0x00000001u); /* smallest +subnormal */
        } else if (i == 3u) {
            st[i] = u32_bits_to_f32(0x80000001u); /* smallest -subnormal */
        } else if (i == 4u) {
            st[i] = u32_bits_to_f32(0x007FFFFFu); /* largest +subnormal */
        } else if (i == 5u) {
            st[i] = u32_bits_to_f32(0x807FFFFFu); /* largest -subnormal */
        } else if (i == 6u) {
            st[i] = u32_bits_to_f32(0x00800000u); /* FLT_MIN */
        } else if (i == 7u) {
            st[i] = u32_bits_to_f32(0x3F7FFFFEu); /* 1 - 2^-24 */
        } else if (i == 8u) {
            st[i] = u32_bits_to_f32(0x7F7FFFFFu); /* FLT_MAX */
        } else if (i == 9u) {
            st[i] = u32_bits_to_f32(0xFF7FFFFFu); /* -FLT_MAX */
        } else {
            uint32_t x = seed ^ (i * 2654435761u);
            int32_t signed_val = (int32_t)(x & 0xFFFFu) - 32768;
            st[i] = (float)signed_val * (1.0f / 4096.0f);
        }
    }
}

static void init_node(ptg_tree_node_t *nd,
                      int32_t parent_idx,
                      uint32_t token_id,
                      uint16_t depth,
                      float marginal_prob,
                      float score,
                      uint16_t n_experts,
                      uint16_t base_expert,
                      uint16_t stride)
{
    uint16_t e;
    memset(nd, 0, sizeof(*nd));
    nd->parent_idx = parent_idx;
    nd->token_id = token_id;
    nd->depth = depth;
    nd->marginal_prob = marginal_prob;
    nd->score = score;
    nd->n_experts = n_experts;
    for (e = 0u; e < n_experts; ++e) {
        nd->experts[e] = (uint16_t)((base_expert + e * stride) % 256u);
    }
}

static void assert_valid_pruned_tree(const ptg_tree_node_t *nodes,
                                     uint32_t n_nodes,
                                     const ptg_tree_cfg_t *cfg,
                                     const ptg_prune_result_t *res)
{
    uint32_t j;
    if (res->kept_count == 0u || res->kept_count > n_nodes) {
        g_failures += 1u;
        fprintf(stderr, "FAIL invalid kept_count=%u\n", res->kept_count);
        return;
    }
    if ((res->kept_mask & 1ULL) == 0ULL || res->kept_indices[0] != 0u ||
        res->remapped_parent[0] != -1) {
        g_failures += 1u;
        fprintf(stderr, "FAIL root not preserved at slot 0\n");
        return;
    }
    if (res->unique_experts_total > cfg->unique_expert_cap) {
        g_failures += 1u;
        fprintf(stderr, "FAIL unique_experts=%u > cap=%u\n",
                res->unique_experts_total, cfg->unique_expert_cap);
        return;
    }
    if (res->kept_count + res->pruned_count != n_nodes) {
        g_failures += 1u;
        fprintf(stderr, "FAIL kept+pruned mismatch\n");
        return;
    }
    for (j = 1u; j < res->kept_count; ++j) {
        uint32_t orig = res->kept_indices[j];
        int32_t orig_p = nodes[orig].parent_idx;
        int32_t new_p = res->remapped_parent[j];
        if (orig <= res->kept_indices[j - 1u] || orig >= n_nodes) {
            g_failures += 1u;
            fprintf(stderr, "FAIL kept_indices not strictly ascending\n");
            return;
        }
        if ((res->kept_mask & (1ULL << (uint32_t)orig_p)) == 0ULL) {
            g_failures += 1u;
            fprintf(stderr, "FAIL ancestor closure violated for node %u\n", orig);
            return;
        }
        if (new_p < 0 || (uint32_t)new_p >= j ||
            res->kept_indices[new_p] != (uint32_t)orig_p) {
            g_failures += 1u;
            fprintf(stderr, "FAIL remapped_parent violated at j=%u\n", j);
            return;
        }
    }
}

/* =========================================================================
 * Test 1: Checksum KATs & IEEE 754 helpers & coupon collector
 * ========================================================================= */
static void test_checksum_kats_and_helpers(void)
{
    const char *kat_crc = "123456789";
    const char *kat_fnv = "foobar";
    double u8 = 0.0;
    double u24 = 0.0;

    PTG_EXPECT(ptg_crc32c(kat_crc, 9u) == 0xE3069283u);
    PTG_EXPECT(ptg_crc32c("", 0u) == 0x00000000u);
    PTG_EXPECT(ptg_fnv1a64("", 0u) == 0xCBF29CE484222325ULL);
    PTG_EXPECT(ptg_fnv1a64(kat_fnv, 6u) == 0x85944171F73967E8ULL);

    PTG_EXPECT(ptg_f32_is_finite(u32_bits_to_f32(0x80000000u)));
    PTG_EXPECT(ptg_f32_is_finite(u32_bits_to_f32(0x00000001u)));
    PTG_EXPECT(ptg_f32_is_finite(u32_bits_to_f32(0x7F7FFFFFu)));
    PTG_EXPECT(!ptg_f32_is_finite(u32_bits_to_f32(0x7F800000u))); /* +Inf */
    PTG_EXPECT(!ptg_f32_is_finite(u32_bits_to_f32(0xFF800000u))); /* -Inf */
    PTG_EXPECT(!ptg_f32_is_finite(u32_bits_to_f32(0x7FC00001u))); /* qNaN */
    PTG_EXPECT(!ptg_f32_is_finite(u32_bits_to_f32(0x7F800001u))); /* sNaN bits */

    /* Matches spec_dmtp_d3tree_and_gpu_sampler.md:417-419 (E=256, k=8): */
    PTG_EXPECT(ptg_moe_coupon_collector(256u, 8u, 8u, &u8) == PTG_OK);
    PTG_EXPECT(ptg_moe_coupon_collector(256u, 8u, 24u, &u24) == PTG_OK);
    PTG_EXPECT(fabs(u8 - 57.41) < 0.15);
    PTG_EXPECT(fabs(u24 - 136.5) < 0.25);
    PTG_EXPECT(fabs((u24 / u8) - 2.38) < 0.05);
    PTG_EXPECT(ptg_moe_coupon_collector(0u, 8u, 8u, &u8) == PTG_ERR_RANGE);
    PTG_EXPECT(ptg_moe_coupon_collector(8u, 9u, 8u, &u8) == PTG_ERR_RANGE);
}

/* =========================================================================
 * Test 2: PlateauTree MoE expert-fanout pruner
 * ========================================================================= */
static void test_plateautree_prunes_moe_regression(void)
{
    /* Build a Comb-like 11-node Qwen4 MoE tree where side branches explode
     * unique routed experts (disjoint experts across branches), triggering a
     * simulated sub-1.0x regression before pruning [MODEL_ASSUMPTION]. */
    ptg_tree_node_t nodes[11];
    ptg_tree_cfg_t cfg;
    ptg_prune_result_t res;
    uint32_t i;

    init_node(&nodes[0], -1, 100u, 0u, 1.0f, 1.0f, 8u, 0u, 1u);    /* exp 0..7 */
    /* Main high-conf chain reusing several root experts. */
    init_node(&nodes[1], 0, 101u, 1u, 0.88f, 0.88f, 8u, 2u, 1u);   /* adds 8,9 */
    init_node(&nodes[2], 1, 102u, 2u, 0.85f, 0.75f, 8u, 3u, 1u);   /* adds 10 */
    init_node(&nodes[3], 2, 103u, 3u, 0.82f, 0.61f, 8u, 4u, 1u);   /* adds 11 */
    /* Low-prob disjoint branches inflating MoE fanout! */
    for (i = 4u; i < 11u; ++i) {
        int32_t parent = (i < 7u) ? 0 : (int32_t)(i - 6u);
        uint16_t depth = (uint16_t)(nodes[parent].depth + 1u);
        init_node(&nodes[i], parent, 200u + i, depth, 0.14f, 0.10f,
                  8u, (uint16_t)(40u + (i - 4u) * 8u), 1u);
    }

    ptg_tree_cfg_default_qwen4(&cfg, 12u);
    PTG_EXPECT(ptg_tree_prune(nodes, 11u, &cfg, &res) == PTG_OK);
    assert_valid_pruned_tree(nodes, 11u, &cfg, &res);

    /* Unpruned tree MUST demonstrate sub-1.0x regression; pruned MUST eliminate it. */
    PTG_EXPECT(res.raw_unique_experts == 68u);
    PTG_EXPECT(res.raw_estimated_speedup < 1.0);
    PTG_EXPECT(res.unique_experts_total <= 12u);
    PTG_EXPECT(res.pruned_estimated_speedup >= 1.0);
    PTG_EXPECT(res.mode_selected == PTG_TREE_MODE_LINEAR);
    PTG_EXPECT(res.kept_count == 4u);
    PTG_EXPECT(res.budget_capped_stops > 0u);
    /* Verify kept chain is 0->1->2->3. */
    PTG_EXPECT(res.kept_indices[0] == 0u && res.kept_indices[1] == 1u &&
               res.kept_indices[2] == 2u && res.kept_indices[3] == 3u);
}

static void test_plateautree_modes_and_reuse(void)
{
    ptg_tree_node_t nodes[5];
    ptg_tree_cfg_t cfg;
    ptg_prune_result_t res;

    /* High expert reuse (delta_exp == 0 for children): branching tree wins! */
    init_node(&nodes[0], -1, 10u, 0u, 1.0f, 1.0f, 8u, 0u, 1u);
    init_node(&nodes[1], 0, 11u, 1u, 0.55f, 0.55f, 8u, 0u, 1u);
    init_node(&nodes[2], 0, 12u, 1u, 0.40f, 0.40f, 8u, 0u, 1u);
    init_node(&nodes[3], 1, 13u, 2u, 0.70f, 0.385f, 8u, 0u, 1u);
    init_node(&nodes[4], 2, 14u, 2u, 0.65f, 0.26f, 8u, 0u, 1u);

    ptg_tree_cfg_default_qwen4(&cfg, 8u);
    PTG_EXPECT(ptg_tree_prune(nodes, 5u, &cfg, &res) == PTG_OK);
    assert_valid_pruned_tree(nodes, 5u, &cfg, &res);
    PTG_EXPECT(res.unique_experts_total == 8u);
    PTG_EXPECT(res.unique_experts_added == 0u);
    PTG_EXPECT(res.mode_selected == PTG_TREE_MODE_TREE);
    PTG_EXPECT(res.pruned_estimated_speedup > res.linear_best_speedup);
    PTG_EXPECT(res.pruned_estimated_speedup > 1.0);

    /* LINEAR_ONLY policy must never branch even when reuse is free. */
    cfg.policy = PTG_TREE_POLICY_LINEAR_ONLY;
    PTG_EXPECT(ptg_tree_prune(nodes, 5u, &cfg, &res) == PTG_OK);
    assert_valid_pruned_tree(nodes, 5u, &cfg, &res);
    PTG_EXPECT(res.mode_selected == PTG_TREE_MODE_LINEAR);
    PTG_EXPECT(res.kept_count == 3u); /* 0 -> 1 -> 3 */

    /* Hopeless low-prob disjoint draft reverts cleanly to AR (1.0x). */
    init_node(&nodes[1], 0, 11u, 1u, 0.05f, 0.05f, 8u, 20u, 1u);
    init_node(&nodes[2], 0, 12u, 1u, 0.04f, 0.04f, 8u, 30u, 1u);
    init_node(&nodes[3], 1, 13u, 2u, 0.05f, 0.0025f, 8u, 40u, 1u);
    init_node(&nodes[4], 2, 14u, 2u, 0.05f, 0.002f, 8u, 50u, 1u);
    cfg.policy = PTG_TREE_POLICY_AUTO;
    cfg.unique_expert_cap = 64u;
    PTG_EXPECT(ptg_tree_prune(nodes, 5u, &cfg, &res) == PTG_OK);
    assert_valid_pruned_tree(nodes, 5u, &cfg, &res);
    PTG_EXPECT(res.raw_estimated_speedup < 1.0);
    PTG_EXPECT(res.mode_selected == PTG_TREE_MODE_AR);
    PTG_EXPECT(res.kept_count == 1u);
    PTG_EXPECT(res.pruned_estimated_speedup == 1.0);
    PTG_EXPECT(res.speedup_guard_trips == 1u);

    /* Duplicate expert IDs on a single node are deduplicated accurately. */
    init_node(&nodes[0], -1, 1u, 0u, 1.0f, 1.0f, 4u, 5u, 0u); /* all 5 */
    init_node(&nodes[1], 0, 2u, 1u, 0.9f, 0.9f, 4u, 5u, 0u);  /* all 5 */
    cfg.unique_expert_cap = 1u;
    PTG_EXPECT(ptg_tree_prune(nodes, 2u, &cfg, &res) == PTG_OK);
    PTG_EXPECT(res.root_unique_experts == 1u);
    PTG_EXPECT(res.unique_experts_total == 1u);
    PTG_EXPECT(res.kept_count == 2u);
}

static void test_plateautree_fail_closed_validation(void)
{
    ptg_tree_node_t nodes[4];
    ptg_tree_cfg_t cfg;
    ptg_prune_result_t res;
    uint8_t out_raw[sizeof(res)];

    ptg_tree_cfg_default_qwen4(&cfg, 32u);
    init_node(&nodes[0], -1, 1u, 0u, 1.0f, 1.0f, 8u, 0u, 1u);
    init_node(&nodes[1], 0, 2u, 1u, 0.8f, 0.8f, 8u, 0u, 1u);
    init_node(&nodes[2], 1, 3u, 2u, 0.7f, 0.56f, 8u, 0u, 1u);
    init_node(&nodes[3], 2, 4u, 3u, 0.6f, 0.336f, 8u, 0u, 1u);

    /* Baseline valid check. */
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_OK);

    /* Self-loop cycle. */
    nodes[1].parent_idx = 1;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_CYCLE);
    fill_sentinel(out_raw, sizeof(out_raw));
    memcpy(&res, out_raw, sizeof(res));
    PTG_EXPECT(ptg_tree_prune(nodes, 4u, &cfg, &res) == PTG_ERR_TREE_CYCLE);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)&res, sizeof(res)));
    nodes[1].parent_idx = 0;

    /* Mutual 2-cycle (1 -> 2, 2 -> 1). */
    nodes[1].parent_idx = 2;
    nodes[2].parent_idx = 1;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_CYCLE);
    nodes[1].parent_idx = 0;
    nodes[2].parent_idx = 1;

    /* Forward reference without cycle (1 -> 3, 3 -> 2 -> 1? No, 1 -> 2, 2 -> 0). */
    nodes[1].parent_idx = 2;
    nodes[2].parent_idx = 0;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_TOPOLOGY);
    nodes[1].parent_idx = 0;
    nodes[2].parent_idx = 1;

    /* Orphan node (second root). */
    nodes[2].parent_idx = -1;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_TOPOLOGY);
    nodes[2].parent_idx = 1;

    /* Out-of-range parent index. */
    nodes[2].parent_idx = 99;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_TOPOLOGY);
    nodes[2].parent_idx = 1;

    /* Bad root parent. */
    nodes[0].parent_idx = 0;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_TOPOLOGY);
    nodes[0].parent_idx = -1;

    /* Bad depth. */
    nodes[2].depth = 5u;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_DEPTH);
    nodes[2].depth = 2u;

    /* NaN / Inf / out-of-range marginal_prob and score. */
    nodes[1].marginal_prob = u32_bits_to_f32(0x7FC00001u); /* qNaN */
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_NON_FINITE);
    nodes[1].marginal_prob = u32_bits_to_f32(0x7F800000u); /* +Inf */
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_NON_FINITE);
    nodes[1].marginal_prob = 1.01f;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_SCORE);
    nodes[1].marginal_prob = -0.01f;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_SCORE);
    nodes[1].marginal_prob = 0.8f;

    nodes[2].score = u32_bits_to_f32(0x7FC00000u);
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_NON_FINITE);
    nodes[2].score = 0.56f;

    /* Invalid expert ID and count. */
    nodes[1].experts[0] = 256u;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_EXPERT_ID);
    nodes[1].experts[0] = 0u;

    nodes[1].n_experts = 9u;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_EXPERT_ID);
    nodes[1].n_experts = 8u;

    /* Overflow node count. */
    PTG_EXPECT(ptg_tree_validate(nodes, PTG_MAX_NODES + 1u, &cfg) == PTG_ERR_OVERFLOW);

    /* Root exceeds expert cap -> fail-closed. */
    cfg.unique_expert_cap = 7u;
    PTG_EXPECT(ptg_tree_prune(nodes, 4u, &cfg, &res) == PTG_ERR_TREE_BUDGET);

    /* Monotone score check. */
    cfg.unique_expert_cap = 32u;
    cfg.require_monotone_scores = true;
    nodes[2].score = 0.99f;
    PTG_EXPECT(ptg_tree_validate(nodes, 4u, &cfg) == PTG_ERR_TREE_SCORE);
}

static void test_plateautree_tile_cliff_guard(void)
{
    /* Build a chain of 5 nodes with tile_align=4 and huge c_tile so node 5
     * (index 4, crossing 4 -> 5 rows) spikes step cost; pruner must stop at 4. */
    ptg_tree_node_t nodes[5];
    ptg_tree_cfg_t cfg;
    ptg_prune_result_t res;

    init_node(&nodes[0], -1, 1u, 0u, 1.0f, 1.0f, 4u, 0u, 1u);
    init_node(&nodes[1], 0, 2u, 1u, 0.95f, 0.95f, 4u, 0u, 1u);
    init_node(&nodes[2], 1, 3u, 2u, 0.95f, 0.90f, 4u, 0u, 1u);
    init_node(&nodes[3], 2, 4u, 3u, 0.95f, 0.85f, 4u, 0u, 1u);
    init_node(&nodes[4], 3, 5u, 4u, 0.30f, 0.25f, 4u, 0u, 1u);

    ptg_tree_cfg_default_qwen4(&cfg, 16u);
    cfg.cost.c_base = 0.2;
    cfg.cost.c_expert = 0.05;
    cfg.cost.c_token = 0.01;
    cfg.cost.c_tile = 2.5;
    cfg.cost.tile_align = 4u;

    PTG_EXPECT(ptg_tree_prune(nodes, 5u, &cfg, &res) == PTG_OK);
    assert_valid_pruned_tree(nodes, 5u, &cfg, &res);
    PTG_EXPECT(res.kept_count == 4u);
    PTG_EXPECT(res.speedup_guard_trips == 1u);
    PTG_EXPECT(res.pruned_estimated_speedup > 1.0);
}

/* =========================================================================
 * Test 3: B<=3..4 Wide-MTP Batch Gate
 * ========================================================================= */
static void test_wide_mtp_batch_gate(void)
{
    ptg_wide_mtp_cfg_t cfg;
    ptg_wide_mtp_gate_t gate;
    ptg_wide_mtp_decision_t dec;
    uint32_t b;

    /* Default conservative threshold: max_wide_batch == 3 (R7 B=4 is -20-24%). */
    ptg_wide_mtp_cfg_default(&cfg);
    PTG_EXPECT(cfg.max_wide_batch == 3u);

    for (b = 1u; b <= 12u; ++b) {
        PTG_EXPECT(ptg_wide_mtp_gate_check(b, 0.0, false, &cfg, &dec) == PTG_OK);
        if (b <= 3u) {
            PTG_EXPECT(dec.allow_wide_mtp);
            PTG_EXPECT(dec.recommended_mode == PTG_SPEC_WIDE_MTP);
            PTG_EXPECT(dec.draft_width == 4u);
        } else {
            PTG_EXPECT(!dec.allow_wide_mtp);
            PTG_EXPECT(dec.recommended_mode == PTG_SPEC_STANDARD_AR);
            PTG_EXPECT((dec.reason_flags & PTG_WMTP_REASON_BATCH_OVER_GATE) != 0u);
        }
    }

    /* Upper gate bound: max_wide_batch == 4 (B=1..4 allow, B=5..12 block). */
    cfg.max_wide_batch = 4u;
    cfg.reenable_batch = 3u;
    cfg.narrow_mtp_max_batch = 5u;
    for (b = 1u; b <= 12u; ++b) {
        PTG_EXPECT(ptg_wide_mtp_gate_check(b, 0.0, false, &cfg, &dec) == PTG_OK);
        if (b <= 4u) {
            PTG_EXPECT(dec.allow_wide_mtp);
            PTG_EXPECT(dec.recommended_mode == PTG_SPEC_WIDE_MTP);
        } else if (b == 5u) {
            PTG_EXPECT(!dec.allow_wide_mtp);
            PTG_EXPECT(dec.recommended_mode == PTG_SPEC_NARROW_MTP);
            PTG_EXPECT(dec.draft_width == 1u);
        } else {
            PTG_EXPECT(!dec.allow_wide_mtp);
            PTG_EXPECT(dec.recommended_mode == PTG_SPEC_STANDARD_AR);
        }
    }

    /* Reject max_wide_batch > 4 and B == 0 fail-closed. */
    cfg.max_wide_batch = 5u;
    PTG_EXPECT(ptg_wide_mtp_gate_check(1u, 0.0, false, &cfg, &dec) == PTG_ERR_RANGE);
    cfg.max_wide_batch = 4u;
    PTG_EXPECT(ptg_wide_mtp_gate_check(0u, 0.0, false, &cfg, &dec) == PTG_ERR_INVALID_ARG);

    /* NaN / Inf / sub-threshold measured speedup fails closed. */
    PTG_EXPECT(ptg_wide_mtp_gate_check(1u, (double)u32_bits_to_f32(0x7FC00001u),
                                       true, &cfg, &dec) == PTG_ERR_NON_FINITE);
    PTG_EXPECT(!dec.allow_wide_mtp);
    PTG_EXPECT(dec.recommended_mode == PTG_SPEC_STANDARD_AR);

    PTG_EXPECT(ptg_wide_mtp_gate_check(1u, 0.78, true, &cfg, &dec) == PTG_OK);
    PTG_EXPECT(!dec.allow_wide_mtp);
    PTG_EXPECT((dec.reason_flags & PTG_WMTP_REASON_PERF_REGRESS) != 0u);

    /* Stateful fast-cut and dwell hysteresis recovery. */
    cfg.max_wide_batch = 3u;
    cfg.reenable_batch = 2u;
    cfg.reenable_dwell = 3u;
    cfg.narrow_mtp_max_batch = 0u;
    PTG_EXPECT(ptg_wide_mtp_gate_init(&gate, &cfg) == PTG_OK);

    PTG_EXPECT(ptg_wide_mtp_gate_step(&gate, 2u, 1.25, true, &dec) == PTG_OK);
    PTG_EXPECT(dec.allow_wide_mtp);
    /* Crossing to B=4 cuts immediately (0-step lag!). */
    PTG_EXPECT(ptg_wide_mtp_gate_step(&gate, 4u, 0.78, true, &dec) == PTG_OK);
    PTG_EXPECT(!dec.allow_wide_mtp);
    PTG_EXPECT(gate.fast_cuts == 1u);
    /* Dropping back to B=3 holds inactive (above reenable_batch=2). */
    PTG_EXPECT(ptg_wide_mtp_gate_step(&gate, 3u, 1.10, true, &dec) == PTG_OK);
    PTG_EXPECT(!dec.allow_wide_mtp);
    PTG_EXPECT((dec.reason_flags & PTG_WMTP_REASON_HYSTERESIS_HOLD) != 0u);
    /* B=2 requires 3 consecutive eligible steps to re-enable. */
    PTG_EXPECT(ptg_wide_mtp_gate_step(&gate, 2u, 1.25, true, &dec) == PTG_OK);
    PTG_EXPECT(!dec.allow_wide_mtp);
    PTG_EXPECT(ptg_wide_mtp_gate_step(&gate, 2u, 1.25, true, &dec) == PTG_OK);
    PTG_EXPECT(!dec.allow_wide_mtp);
    PTG_EXPECT(ptg_wide_mtp_gate_step(&gate, 2u, 1.25, true, &dec) == PTG_OK);
    PTG_EXPECT(dec.allow_wide_mtp);
    PTG_EXPECT(gate.transitions == 2u);
}

/* =========================================================================
 * Test 4: CONF_GATE=0.85 Confidence Hysteresis State Machine
 * ========================================================================= */
static void test_conf_gate_hysteresis(void)
{
    ptg_conf_cfg_t cfg;
    ptg_conf_sm_t sm;
    ptg_conf_mode_t mode;
    uint32_t i;

    ptg_conf_cfg_default(&cfg);
    PTG_EXPECT(fabs((double)cfg.enter_linear_thresh - 0.85) < 1e-6);
    PTG_EXPECT(ptg_conf_init(&sm, &cfg) == PTG_OK);
    PTG_EXPECT(sm.mode == PTG_CONF_MODE_TREE);

    /* Flap around 0.85 (0.849 / 0.851) for 40 steps -> ZERO transitions! */
    for (i = 0u; i < 40u; ++i) {
        float c = ((i & 1u) == 0u) ? 0.849f : 0.851f;
        PTG_EXPECT(ptg_conf_update(&sm, c, &mode) == PTG_OK);
        PTG_EXPECT(mode == PTG_CONF_MODE_TREE);
    }
    PTG_EXPECT(sm.transitions == 0u);
    /* Last flap sample was 0.851 (streak=1); deadband 0.82 must reset streak to 0. */
    PTG_EXPECT(sm.consecutive_high == 1u);
    PTG_EXPECT(ptg_conf_update(&sm, 0.82f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_TREE);
    PTG_EXPECT(sm.consecutive_high == 0u);

    /* Two consecutive samples >= 0.85 enter LINEAR_CHAIN. */
    PTG_EXPECT(ptg_conf_update(&sm, 0.85f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_TREE);
    PTG_EXPECT(ptg_conf_update(&sm, 0.90f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_LINEAR_CHAIN);
    PTG_EXPECT(sm.enter_linear_count == 1u);

    /* Deadband oscillation (0.79 / 0.84 / 0.86) holds LINEAR_CHAIN! */
    for (i = 0u; i < 20u; ++i) {
        float c = ((i % 3u) == 0u) ? 0.79f : (((i % 3u) == 1u) ? 0.84f : 0.86f);
        PTG_EXPECT(ptg_conf_update(&sm, c, &mode) == PTG_OK);
        PTG_EXPECT(mode == PTG_CONF_MODE_LINEAR_CHAIN);
    }
    PTG_EXPECT(sm.exit_linear_count == 0u);

    /* Three consecutive low samples <= 0.78 exit back to TREE. */
    PTG_EXPECT(ptg_conf_update(&sm, 0.78f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_LINEAR_CHAIN);
    PTG_EXPECT(ptg_conf_update(&sm, 0.70f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_LINEAR_CHAIN);
    PTG_EXPECT(ptg_conf_update(&sm, 0.65f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_TREE);
    PTG_EXPECT(sm.exit_linear_count == 1u);

    /* Immediately after transition, dwell prevents instant flip-back. */
    PTG_EXPECT(ptg_conf_update(&sm, 0.99f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_TREE);
    PTG_EXPECT(ptg_conf_update(&sm, 0.99f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_TREE);
    PTG_EXPECT(ptg_conf_update(&sm, 0.99f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_TREE);
    PTG_EXPECT(ptg_conf_update(&sm, 0.99f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_LINEAR_CHAIN);

    /* NaN, +Inf, -Inf, <0, >1 all fail-closed immediately to FAIL_SAFE_AR. */
    PTG_EXPECT(ptg_conf_update(&sm, u32_bits_to_f32(0x7FC00001u), &mode)
               == PTG_ERR_NON_FINITE);
    PTG_EXPECT(mode == PTG_CONF_MODE_FAIL_SAFE_AR);
    PTG_EXPECT(sm.fault_count == 1u);

    PTG_EXPECT(ptg_conf_update(&sm, u32_bits_to_f32(0x7F800000u), &mode)
               == PTG_ERR_NON_FINITE);
    PTG_EXPECT(mode == PTG_CONF_MODE_FAIL_SAFE_AR);
    PTG_EXPECT(ptg_conf_update(&sm, u32_bits_to_f32(0xFF800000u), &mode)
               == PTG_ERR_NON_FINITE);
    PTG_EXPECT(mode == PTG_CONF_MODE_FAIL_SAFE_AR);
    PTG_EXPECT(ptg_conf_update(&sm, 1.05f, &mode) == PTG_ERR_RANGE);
    PTG_EXPECT(mode == PTG_CONF_MODE_FAIL_SAFE_AR);
    PTG_EXPECT(ptg_conf_update(&sm, -0.01f, &mode) == PTG_ERR_RANGE);
    PTG_EXPECT(mode == PTG_CONF_MODE_FAIL_SAFE_AR);
    PTG_EXPECT(sm.fault_count == 5u);

    /* Recover cleanly to TREE after dwell (4) & recover_consecutive (3). */
    for (i = 0u; i < 3u; ++i) {
        PTG_EXPECT(ptg_conf_update(&sm, 0.90f, &mode) == PTG_OK);
        PTG_EXPECT(mode == PTG_CONF_MODE_FAIL_SAFE_AR);
    }
    PTG_EXPECT(ptg_conf_update(&sm, 0.90f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_TREE);

    /* Bad config rejected fail-closed. */
    cfg.exit_linear_thresh = 0.85f;
    PTG_EXPECT(ptg_conf_init(&sm, &cfg) == PTG_ERR_RANGE);
}

/* =========================================================================
 * Test 5: 257-float GDN checkpoint/rollback/replay bit-exact 0-ULP parity
 * ========================================================================= */
static void test_gdn_bitexact_rollback_and_replay(void)
{
    ptg_gdn_slot_t slab[4];
    ptg_gdn_ring_t ring;
    float root[PTG_GDN_RECORD_FLOATS];
    float draft_work[PTG_GDN_RECORD_FLOATS];
    float restored[PTG_GDN_RECORD_FLOATS];
    float clean_ref[PTG_GDN_RECORD_FLOATS];
    float replayed[PTG_GDN_RECORD_FLOATS];
    ptg_gdn_handle_t h_root;
    ptg_gdn_handle_t h_after;
    ptg_gdn_hdr_t hdr;
    ptg_gdn_replay_step_t accepted[6];
    ptg_gdn_replay_step_t rejected[3];
    uint32_t t;

    PTG_EXPECT(ptg_gdn_ring_init(&ring, slab, 4u) == PTG_OK);
    fill_gdn_pattern(root, 0x13579BDFu);

    /* Save root state containing -0.0f, +0.0f, subnormals, FLT_MIN/MAX. */
    PTG_EXPECT(ptg_gdn_ring_save(&ring, 42u, 7u, 0u, root, &h_root) == PTG_OK);
    PTG_EXPECT(h_root.generation == 1u);
    PTG_EXPECT(h_root.slot_index == 0u);

    /* Exact 0-ULP memcmp == 0 rollback (incl. -0.0f, subnormals, FLT_MAX). */
    PTG_EXPECT(ptg_gdn_ring_rollback(&ring, &h_root, restored, &hdr) == PTG_OK);
    PTG_EXPECT(memcmp(restored, root, sizeof(root)) == 0);
    PTG_EXPECT(f32_to_u32_bits(restored[0]) == 0x80000000u); /* -0.0f */
    PTG_EXPECT(f32_to_u32_bits(restored[1]) == 0x00000000u); /* +0.0f */
    PTG_EXPECT(f32_to_u32_bits(restored[2]) == 0x00000001u); /* +min subn */
    PTG_EXPECT(f32_to_u32_bits(restored[3]) == 0x80000001u); /* -min subn */
    PTG_EXPECT(f32_to_u32_bits(restored[8]) == 0x7F7FFFFFu); /* FLT_MAX */
    PTG_EXPECT(f32_to_u32_bits(restored[9]) == 0xFF7FFFFFu); /* -FLT_MAX */
    PTG_EXPECT(hdr.seq_pos == 42u && hdr.layer_id == 7u);
    PTG_EXPECT(hdr.payload_floats == 257u && hdr.payload_bytes == 1028u);

    /* Zero-step replay must also preserve -0.0f, subnormals, FLT_MAX bit-exact. */
    fill_sentinel((uint8_t *)replayed, sizeof(replayed));
    PTG_EXPECT(ptg_gdn_ring_replay(&ring, &h_root, NULL, 0u, replayed, NULL)
               == PTG_OK);
    PTG_EXPECT(memcmp(replayed, root, sizeof(root)) == 0);

    /* Step overflow on FLT_MAX must fail-closed leaving buffer untouched. */
    {
        float ov_buf[PTG_GDN_RECORD_FLOATS];
        ptg_gdn_replay_step_t ov_step = { 9000u, 0.99f, 1.50f, 1.0f, 1.0f };
        memcpy(ov_buf, root, sizeof(root));
        PTG_EXPECT(ptg_gdn_step_apply(ov_buf, &ov_step) == PTG_ERR_NON_FINITE);
        PTG_EXPECT(memcmp(ov_buf, root, sizeof(root)) == 0);
    }

    /* Replace lanes 8/9 with bounded floats for multi-step replay test
     * (keeping -0.0f, +0.0f, all subnormals, FLT_MIN, 1-2^-24). */
    root[8] = 12345.5f;
    root[9] = -6789.25f;
    PTG_EXPECT(ptg_gdn_ring_save(&ring, 42u, 7u, 0u, root, &h_root) == PTG_OK);

    /* Mutate draft branch wildly (draft-reject path), then rollback. */
    memcpy(draft_work, root, sizeof(root));
    for (t = 0u; t < 3u; ++t) {
        rejected[t].token_id = 9000u + t;
        rejected[t].decay = 0.80f;
        rejected[t].write_beta = 0.75f;
        rejected[t].key_scale = 0.50f;
        rejected[t].value_scale = 1.25f;
        PTG_EXPECT(ptg_gdn_step_apply(draft_work, &rejected[t]) == PTG_OK);
    }
    PTG_EXPECT(memcmp(draft_work, root, sizeof(root)) != 0);

    /* Multi-step draft-accept replay vs clean uncorrupted sequential path. */
    memcpy(clean_ref, root, sizeof(root));
    for (t = 0u; t < 6u; ++t) {
        accepted[t].token_id = 1234u + t * 17u;
        accepted[t].decay = 0.92f - (float)t * 0.03f;
        accepted[t].write_beta = 0.35f + (float)t * 0.05f;
        accepted[t].key_scale = 0.25f;
        accepted[t].value_scale = 0.50f;
        PTG_EXPECT(ptg_gdn_step_apply(clean_ref, &accepted[t]) == PTG_OK);
    }

    fill_sentinel((uint8_t *)replayed, sizeof(replayed));
    PTG_EXPECT(ptg_gdn_ring_replay(&ring, &h_root, accepted, 6u, replayed,
                                   &h_after) == PTG_OK);
    PTG_EXPECT(memcmp(replayed, clean_ref, sizeof(clean_ref)) == 0);
    PTG_EXPECT(h_after.generation == 3u);
    PTG_EXPECT(h_after.slot_index == 2u);
    PTG_EXPECT(h_after.seq_pos == 48u);
    PTG_EXPECT(h_after.layer_id == 7u);

    /* Rollback the newly committed replay checkpoint -> still memcmp == 0! */
    fill_sentinel((uint8_t *)restored, sizeof(restored));
    PTG_EXPECT(ptg_gdn_ring_rollback(&ring, &h_after, restored, &hdr) == PTG_OK);
    PTG_EXPECT(memcmp(restored, clean_ref, sizeof(clean_ref)) == 0);
    PTG_EXPECT((hdr.flags & PTG_GDN_FLAG_REPLAY_DERIVED) != 0u);
}

/* =========================================================================
 * Test 6: Fail-closed corruption / ABA / truncation / NaN tests (0xA5 intact)
 * ========================================================================= */
static void test_gdn_fail_closed_sentinel_protection(void)
{
    ptg_gdn_slot_t slab[2];
    ptg_gdn_ring_t ring;
    float root[PTG_GDN_RECORD_FLOATS];
    float other[PTG_GDN_RECORD_FLOATS];
    float dst[PTG_GDN_RECORD_FLOATS];
    uint8_t frame[PTG_GDN_FRAME_BYTES];
    uint8_t frame_extra[PTG_GDN_FRAME_BYTES + 4u];
    ptg_gdn_handle_t h0;
    ptg_gdn_handle_t h1;
    ptg_gdn_handle_t h2;
    ptg_gdn_replay_step_t bad_steps[2];
    const size_t trunc_lens[5] = { 0u, 1u, 63u, 64u, PTG_GDN_FRAME_BYTES - 1u };
    uint32_t k;

    PTG_EXPECT(ptg_gdn_ring_init(&ring, slab, 2u) == PTG_OK);
    fill_gdn_pattern(root, 0x2468ACE0u);
    fill_gdn_pattern(other, 0x0F1E2D3Cu);

    PTG_EXPECT(ptg_gdn_ring_save(&ring, 10u, 3u, 0u, root, &h0) == PTG_OK);

    /* 1. Payload single-bit flip -> PTG_ERR_BAD_CRC32C, 0xA5 untouched. */
    memcpy(frame, slab[0].frame, sizeof(frame));
    frame[PTG_GDN_HEADER_BYTES + 123u] ^= 0x01u;
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame, sizeof(frame), &h0, true, 0u,
                                             dst, NULL) == PTG_ERR_BAD_CRC32C);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* 2. Payload modified + CRC-32C & hdr CRC recomputed, FNV left stale
     *    -> PTG_ERR_BAD_FNV64, 0xA5 untouched. */
    memcpy(frame, slab[0].frame, sizeof(frame));
    frame[PTG_GDN_HEADER_BYTES + 17u] ^= 0x80u;
    put_le32_t(frame + 44u, ptg_crc32c(frame + PTG_GDN_HEADER_BYTES,
                                       PTG_GDN_PAYLOAD_BYTES));
    recompute_frame_hdr_crc(frame);
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame, sizeof(frame), &h0, true, 0u,
                                             dst, NULL) == PTG_ERR_BAD_FNV64);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* 3. Bad magic -> PTG_ERR_BAD_MAGIC, 0xA5 untouched. */
    memcpy(frame, slab[0].frame, sizeof(frame));
    frame[0] ^= 0xFFu;
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame, sizeof(frame), &h0, true, 0u,
                                             dst, NULL) == PTG_ERR_BAD_MAGIC);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* 4. Bad version -> PTG_ERR_BAD_VERSION, 0xA5 untouched. */
    memcpy(frame, slab[0].frame, sizeof(frame));
    put_le32_t(frame + 4u, 99u);
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame, sizeof(frame), &h0, true, 0u,
                                             dst, NULL) == PTG_ERR_BAD_VERSION);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* 5. Header CRC mismatch (generation bit flip w/o recompute). */
    memcpy(frame, slab[0].frame, sizeof(frame));
    frame[8] ^= 0x01u;
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame, sizeof(frame), &h0, true, 0u,
                                             dst, NULL) == PTG_ERR_BAD_HDR_CRC);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* 6. Uncommitted / bad reserved header (with valid hdr CRC). */
    memcpy(frame, slab[0].frame, sizeof(frame));
    put_le32_t(frame + 40u, 1u); /* reserved != 0 */
    recompute_frame_hdr_crc(frame);
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame, sizeof(frame), &h0, true, 0u,
                                             dst, NULL) == PTG_ERR_BAD_HEADER);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    memcpy(frame, slab[0].frame, sizeof(frame));
    put_le32_t(frame + 36u, PTG_GDN_FLAG_CHECKPOINT); /* missing COMMITTED */
    recompute_frame_hdr_crc(frame);
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame, sizeof(frame), &h0, true, 0u,
                                             dst, NULL) == PTG_ERR_BAD_HEADER);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* 7. Truncated and overlong frames -> 0xA5 untouched. */
    for (k = 0u; k < 5u; ++k) {
        fill_sentinel((uint8_t *)dst, sizeof(dst));
        PTG_EXPECT(ptg_gdn_frame_verify_and_load(slab[0].frame, trunc_lens[k],
                                                 &h0, true, 0u, dst, NULL)
                   == PTG_ERR_TRUNCATED);
        PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));
    }
    memcpy(frame_extra, slab[0].frame, PTG_GDN_FRAME_BYTES);
    memset(frame_extra + PTG_GDN_FRAME_BYTES, 0, 4u);
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame_extra, sizeof(frame_extra),
                                             &h0, true, 0u, dst, NULL)
               == PTG_ERR_BAD_HEADER);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* 8. Injected NaN/Inf WITH ALL THREE CHECKSUMS VALID recomputed! */
    for (k = 0u; k < 4u; ++k) {
        uint32_t bad_bits = (k == 0u) ? 0x7FC00001u /* qNaN */
                          : (k == 1u) ? 0x7F800001u /* sNaN bits */
                          : (k == 2u) ? 0x7F800000u /* +Inf */
                                      : 0xFF800000u; /* -Inf */
        memcpy(frame, slab[0].frame, sizeof(frame));
        put_le32_t(frame + PTG_GDN_HEADER_BYTES + 256u * 4u, bad_bits);
        put_le32_t(frame + 44u, ptg_crc32c(frame + PTG_GDN_HEADER_BYTES,
                                           PTG_GDN_PAYLOAD_BYTES));
        put_le64_t(frame + 48u, ptg_fnv1a64(frame + PTG_GDN_HEADER_BYTES,
                                            PTG_GDN_PAYLOAD_BYTES));
        recompute_frame_hdr_crc(frame);
        fill_sentinel((uint8_t *)dst, sizeof(dst));
        PTG_EXPECT(ptg_gdn_frame_verify_and_load(frame, sizeof(frame), &h0, true,
                                                 0u, dst, NULL)
                   == PTG_ERR_NON_FINITE);
        PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));
    }

    /* 9. Ring wraparound ABA mismatch & cross-slot copy tampering. */
    PTG_EXPECT(ptg_gdn_ring_save(&ring, 11u, 3u, 0u, other, &h1) == PTG_OK);
    PTG_EXPECT(ptg_gdn_ring_save(&ring, 12u, 3u, 0u, other, &h2) == PTG_OK);
    PTG_EXPECT(h2.slot_index == 0u && h2.generation == 3u);
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_ring_rollback(&ring, &h0, dst, NULL)
               == PTG_ERR_ABA_MISMATCH);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* Cross-slot swap: copy slot 1 into slot 0 and query with h2 (slot 0). */
    memcpy(slab[0].frame, slab[1].frame, PTG_GDN_FRAME_BYTES);
    fill_sentinel((uint8_t *)dst, sizeof(dst));
    PTG_EXPECT(ptg_gdn_ring_rollback(&ring, &h2, dst, NULL)
               == PTG_ERR_ABA_MISMATCH);
    PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));

    /* 10. Save-time NaN rejected without advancing generation or slot. */
    other[128] = u32_bits_to_f32(0x7FC00005u);
    {
        uint64_t gen_before = ring.next_generation;
        uint32_t cur_before = ring.write_cursor;
        ptg_gdn_handle_t h_bad;
        PTG_EXPECT(ptg_gdn_ring_save(&ring, 13u, 3u, 0u, other, &h_bad)
                   == PTG_ERR_NON_FINITE);
        PTG_EXPECT(ring.next_generation == gen_before);
        PTG_EXPECT(ring.write_cursor == cur_before);
    }

    /* 11. Failing step inside multi-step replay leaves dst & ring untouched. */
    bad_steps[0].token_id = 77u;
    bad_steps[0].decay = 0.9f;
    bad_steps[0].write_beta = 0.5f;
    bad_steps[0].key_scale = 0.2f;
    bad_steps[0].value_scale = 0.3f;
    bad_steps[1].token_id = 78u;
    bad_steps[1].decay = u32_bits_to_f32(0x7FC00001u); /* NaN */
    bad_steps[1].write_beta = 0.5f;
    bad_steps[1].key_scale = 0.2f;
    bad_steps[1].value_scale = 0.3f;
    {
        uint64_t gen_before = ring.next_generation;
        ptg_gdn_handle_t h_out;
        fill_sentinel((uint8_t *)dst, sizeof(dst));
        PTG_EXPECT(ptg_gdn_ring_replay(&ring, &h1, bad_steps, 2u, dst, &h_out)
                   == PTG_ERR_NON_FINITE);
        PTG_EXPECT(is_all_sentinel((const uint8_t *)dst, sizeof(dst)));
        PTG_EXPECT(ring.next_generation == gen_before);
    }

    /* 12. Generation exhaustion fails closed. */
    ring.next_generation = UINT64_MAX;
    other[128] = 1.0f;
    {
        ptg_gdn_handle_t h_ex;
        PTG_EXPECT(ptg_gdn_ring_save(&ring, 14u, 3u, 0u, other, &h_ex)
                   == PTG_ERR_GEN_EXHAUSTED);
    }
}

static void test_conf_gate_ema_no_poison(void)
{
    ptg_conf_cfg_t cfg;
    ptg_conf_sm_t sm;
    ptg_conf_mode_t mode;

    ptg_conf_cfg_default(&cfg);
    cfg.ema_alpha = 0.5f;
    cfg.enter_consecutive = 1u;
    cfg.exit_consecutive = 1u;
    cfg.min_dwell_steps = 1u;
    cfg.recover_consecutive = 1u;
    PTG_EXPECT(ptg_conf_init(&sm, &cfg) == PTG_OK);

    PTG_EXPECT(ptg_conf_update(&sm, 0.92f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_LINEAR_CHAIN);
    /* Inject NaN: must fail-closed AND clear ema_initialized so EMA isn't poisoned. */
    PTG_EXPECT(ptg_conf_update(&sm, u32_bits_to_f32(0x7FC00001u), &mode)
               == PTG_ERR_NON_FINITE);
    PTG_EXPECT(mode == PTG_CONF_MODE_FAIL_SAFE_AR);
    PTG_EXPECT(!sm.ema_initialized);

    /* Next finite value re-seeds EMA cleanly without NaN propagation. */
    PTG_EXPECT(ptg_conf_update(&sm, 0.80f, &mode) == PTG_OK);
    PTG_EXPECT(mode == PTG_CONF_MODE_TREE);
    PTG_EXPECT(ptg_f32_is_finite(sm.ema_conf));
    PTG_EXPECT(fabs((double)sm.ema_conf - 0.80) < 1e-6);

    /* NULL / zero arg guards on tree validate & GDN ring. */
    PTG_EXPECT(ptg_tree_validate(NULL, 1u, NULL) == PTG_ERR_INVALID_ARG);
    PTG_EXPECT(ptg_gdn_ring_init(NULL, NULL, 1u) == PTG_ERR_INVALID_ARG);
}

int main(void)
{
    printf("=== Arcane K8 PlateauTree + Wide-MTP + CONF_GATE + GDN Replay Tests ===\n");
    PTG_RUN_TEST(test_checksum_kats_and_helpers);
    PTG_RUN_TEST(test_plateautree_prunes_moe_regression);
    PTG_RUN_TEST(test_plateautree_modes_and_reuse);
    PTG_RUN_TEST(test_plateautree_fail_closed_validation);
    PTG_RUN_TEST(test_plateautree_tile_cliff_guard);
    PTG_RUN_TEST(test_wide_mtp_batch_gate);
    PTG_RUN_TEST(test_conf_gate_hysteresis);
    PTG_RUN_TEST(test_conf_gate_ema_no_poison);
    PTG_RUN_TEST(test_gdn_bitexact_rollback_and_replay);
    PTG_RUN_TEST(test_gdn_fail_closed_sentinel_protection);

    printf("Summary: %u/%u tests passed, %u assertions, %u failures\n",
           g_tests_run - g_tests_failed,
           g_tests_run,
           g_assertions,
           g_failures);
    return (g_failures == 0u) ? 0 : 1;
}
