/* SPDX-License-Identifier: MIT-0 */
/*
 * test_h4_moe_planner.c — Comprehensive test suite for H4 AdaOffload 3-tier
 * asymmetric MoE residency & activation-shipping planner reference oracle.
 *
 * NOTE: All model geometries and latency/bandwidth curves below are synthetic
 * [MODEL_ASSUMPTION] inputs for oracle verification, NEVER silicon receipts.
 */
#include "h4_moe_planner.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SENTINEL_BYTE 0xA5u
#define GIB_U64       UINT64_C(1073741824)
#define MIB_U64       UINT64_C(1048576)
#define KIB_U64       UINT64_C(1024)

static uint64_t g_assertions = 0u;
static uint64_t g_tests_passed = 0u;
static uint64_t g_tests_failed = 0u;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_assertions;                                                      \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            return 0;                                                        \
        }                                                                    \
    } while (0)

#define RUN_TEST(fn)                                                         \
    do {                                                                     \
        if (fn()) {                                                          \
            ++g_tests_passed;                                                \
            printf("[PASS] %s\n", #fn);                                      \
        } else {                                                             \
            ++g_tests_failed;                                                \
            printf("[FAIL] %s\n", #fn);                                      \
        }                                                                    \
    } while (0)

static double make_f64_bits(uint64_t bits) {
    double v = 0.0;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static double f64_nan(void)  { return make_f64_bits(UINT64_C(0x7FF8000000000000)); }
static double f64_pinf(void) { return make_f64_bits(UINT64_C(0x7FF0000000000000)); }
static double f64_ninf(void) { return make_f64_bits(UINT64_C(0xFFF0000000000000)); }

static double dabs(double x) {
    uint64_t bits = 0u;
    double out = 0.0;
    memcpy(&bits, &x, sizeof(bits));
    bits &= UINT64_C(0x7FFFFFFFFFFFFFFF);
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int check_all_sentinel(const void *ptr, size_t nbytes) {
    const unsigned char *p = (const unsigned char *)ptr;
    size_t i;
    for (i = 0u; i < nbytes; ++i) {
        if (p[i] != SENTINEL_BYTE) {
            return 0;
        }
    }
    return 1;
}

/* Deterministic LCG (test fixture only). */
static uint32_t lcg_next(uint32_t *state) {
    *state = (*state) * 1664525u + 1013904223u;
    return *state;
}

/* Build a shuffled Zipf-like synthetic routing frequency table. */
static void build_synthetic_experts(
    const h4m_model_spec_t *model,
    uint64_t expert_weight_bytes,
    uint32_t seed,
    h4m_expert_entry_t *out)
{
    uint32_t n = model->num_layers * model->experts_per_layer;
    uint32_t i;
    uint32_t rng = seed;

    for (i = 0u; i < n; ++i) {
        uint32_t l = i / model->experts_per_layer;
        uint32_t e = i % model->experts_per_layer;
        uint32_t jitter = lcg_next(&rng) % 100u;
        /* Skewed popularity so Tier 0 captures disproportionately high traffic. */
        double rank_like = (double)((e + (l % 7u) * 3u) % model->experts_per_layer) + 1.0;
        out[i].layer_id = l;
        out[i].expert_id = e;
        out[i].weight_bytes = expert_weight_bytes;
        out[i].freq = 1.0 / (rank_like + 0.01 * (double)jitter);
    }

    /* Fisher-Yates shuffle so planner mergesort must restore canonical order. */
    for (i = n; i > 1u; --i) {
        uint32_t j = lcg_next(&rng) % i;
        h4m_expert_entry_t tmp = out[i - 1u];
        out[i - 1u] = out[j];
        out[j] = tmp;
    }
}

static h4m_model_spec_t make_small_model(h4m_dtype_t router_dtype) {
    h4m_model_spec_t m;
    memset(&m, 0, sizeof(m));
    m.num_layers = 2u;
    m.experts_per_layer = 4u;
    m.top_k = 2u;
    m.hidden_dim = 2048u;
    m.dense_spine_bytes = 1024u * KIB_U64;
    m.router_bytes = 64u * KIB_U64;
    m.hot_kv_bytes = 128u * KIB_U64;
    m.tier1_kv_bytes = 64u * KIB_U64;
    m.router_dtype = router_dtype;
    m.expert_dtype = H4M_DTYPE_Q4_K;
    m.activation_dtype = H4M_DTYPE_FP16;
    return m;
}

static h4m_budget_spec_t make_small_budget(void) {
    h4m_budget_spec_t b;
    memset(&b, 0, sizeof(b));
    b.tier0_total_bytes = 2u * MIB_U64;
    b.tier0_reserve_bytes = 256u * KIB_U64;
    b.tier1_total_bytes = 2u * MIB_U64;
    b.tier1_reserve_bytes = 256u * KIB_U64;
    b.tier2_total_bytes = 4u * MIB_U64;
    b.tier2_reserve_bytes = 256u * KIB_U64;
    return b;
}

/* =========================================================================
 * Test 1: Quantized Router Refusal (Route Flip Guard)
 * ========================================================================= */
static int test_router_dtype_policy(void) {
    const h4m_dtype_t rejected[] = {
        H4M_DTYPE_INVALID,
        H4M_DTYPE_BF16,
        H4M_DTYPE_Q8_0,
        H4M_DTYPE_Q4_K,
        H4M_DTYPE_Q4_0,
        H4M_DTYPE_Q6_K,
        H4M_DTYPE_MXFP4,
        H4M_DTYPE_NVFP4,
        H4M_DTYPE_MXFP8,
        H4M_DTYPE_FP8_E4M3FN,
        H4M_DTYPE_FP8_E4M3FNUZ,
        H4M_DTYPE_INT8,
        H4M_DTYPE_INT4,
        (h4m_dtype_t)99
    };
    const h4m_dtype_t allowed[] = { H4M_DTYPE_FP16, H4M_DTYPE_FP32 };
    h4m_expert_entry_t experts[8];
    h4m_assignment_t assigns[8];
    h4m_plan_summary_t summary;
    unsigned char scratch[2048];
    size_t scratch_sz = 0u;
    h4m_budget_spec_t b = make_small_budget();
    size_t i;

    CHECK(h4m_plan_scratch_bytes(8u, &scratch_sz) == H4M_OK);
    CHECK(scratch_sz <= sizeof(scratch));

    for (i = 0u; i < sizeof(rejected) / sizeof(rejected[0]); ++i) {
        h4m_model_spec_t m = make_small_model(rejected[i]);
        build_synthetic_experts(&m, 256u * KIB_U64, 17u, experts);
        memset(assigns, SENTINEL_BYTE, sizeof(assigns));
        memset(&summary, SENTINEL_BYTE, sizeof(summary));

        CHECK(h4m_is_router_dtype_allowed(rejected[i]) == 0);
        CHECK(h4m_plan_residency(&m, &b, experts, 8u, scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_ROUTER_DTYPE_REJECTED);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));
        CHECK(check_all_sentinel(&summary, sizeof(summary)));
    }

    for (i = 0u; i < sizeof(allowed) / sizeof(allowed[0]); ++i) {
        h4m_model_spec_t m = make_small_model(allowed[i]);
        build_synthetic_experts(&m, 256u * KIB_U64, 17u, experts);
        memset(assigns, SENTINEL_BYTE, sizeof(assigns));
        memset(&summary, SENTINEL_BYTE, sizeof(summary));

        CHECK(h4m_is_router_dtype_allowed(allowed[i]) == 1);
        CHECK(h4m_plan_residency(&m, &b, experts, 8u, scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_OK);
        CHECK(summary.router_tier == (uint8_t)H4M_TIER_0_FAST_GPU);
        CHECK(summary.router_dtype == (uint8_t)allowed[i]);
        CHECK(summary.conservation_verified == 1u);
        CHECK(summary.disjoint_verified == 1u);
        CHECK(summary.tier0_experts + summary.tier1_experts + summary.tier2_experts == 8u);
    }

    /* Check explicit dtype tag mismatch (sm_75 FP8 rejection & MXFP4 vs NVFP4). */
    {
        h4m_model_spec_t m = make_small_model(H4M_DTYPE_FP16);
        h4m_budget_spec_t bm = make_small_budget();
        m.expert_dtype = H4M_DTYPE_FP8_E4M3FN;
        bm.tier0_supported_dtypes_mask = H4M_DTYPE_BIT(H4M_DTYPE_FP16) |
                                         H4M_DTYPE_BIT(H4M_DTYPE_FP32) |
                                         H4M_DTYPE_BIT(H4M_DTYPE_Q4_K);
        build_synthetic_experts(&m, 256u * KIB_U64, 19u, experts);
        memset(assigns, SENTINEL_BYTE, sizeof(assigns));
        memset(&summary, SENTINEL_BYTE, sizeof(summary));
        CHECK(h4m_plan_residency(&m, &bm, experts, 8u, scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_DTYPE_MISMATCH);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));
        CHECK(check_all_sentinel(&summary, sizeof(summary)));

        m.expert_dtype = H4M_DTYPE_FP8_E4M3FNUZ;
        bm.tier0_supported_dtypes_mask = H4M_DTYPE_BIT(H4M_DTYPE_FP16) |
                                         H4M_DTYPE_BIT(H4M_DTYPE_FP8_E4M3FN);
        CHECK(h4m_plan_residency(&m, &bm, experts, 8u, scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_DTYPE_MISMATCH);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));

        m.expert_dtype = H4M_DTYPE_NVFP4;
        bm.tier0_supported_dtypes_mask = H4M_DTYPE_BIT(H4M_DTYPE_FP16) |
                                         H4M_DTYPE_BIT(H4M_DTYPE_MXFP4);
        CHECK(h4m_plan_residency(&m, &bm, experts, 8u, scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_DTYPE_MISMATCH);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));
        CHECK(check_all_sentinel(&summary, sizeof(summary)));
    }

    return 1;
}

/* =========================================================================
 * Helper: Run Full Conservation + Monotonicity + Standalone Audit on a Rig
 * ========================================================================= */
static int run_rig_scenario(
    const char *label,
    const h4m_model_spec_t *model,
    const h4m_budget_spec_t *budget,
    uint64_t expert_weight_bytes,
    uint32_t seed,
    int expect_tier0_pos,
    int expect_tier1_pos,
    int expect_tier2_pos)
{
    uint32_t n = model->num_layers * model->experts_per_layer;
    size_t scratch_sz = 0u;
    size_t verify_sz = 0u;
    h4m_expert_entry_t *experts = NULL;
    h4m_assignment_t *assigns = NULL;
    void *scratch = NULL;
    h4m_plan_summary_t summary;
    double min_freq[3] = {1e300, 1e300, 1e300};
    double max_freq[3] = {-1.0, -1.0, -1.0};
    uint32_t cnt[3] = {0u, 0u, 0u};
    uint32_t i;
    int ok = 0;

    if (h4m_plan_scratch_bytes(n, &scratch_sz) != H4M_OK ||
        h4m_verify_scratch_bytes(n, &verify_sz) != H4M_OK) {
        return 0;
    }

    /* Test-driver allocation only (h4_moe_planner.c itself is 100% zero-heap). */
    experts = (h4m_expert_entry_t *)malloc((size_t)n * sizeof(*experts));
    assigns = (h4m_assignment_t *)malloc((size_t)n * sizeof(*assigns));
    scratch = malloc(scratch_sz);
    if (experts == NULL || assigns == NULL || scratch == NULL) {
        goto cleanup;
    }

    build_synthetic_experts(model, expert_weight_bytes, seed, experts);
    memset(assigns, SENTINEL_BYTE, (size_t)n * sizeof(*assigns));
    memset(&summary, SENTINEL_BYTE, sizeof(summary));

    if (h4m_plan_residency(model, budget, experts, n, scratch, scratch_sz,
                           assigns, n, &summary) != H4M_OK) {
        goto cleanup;
    }
    if (h4m_verify_residency(model, budget, assigns, n, scratch, verify_sz) != H4M_OK) {
        goto cleanup;
    }

    if (summary.total_experts != n) goto cleanup;
    if (summary.tier0_experts + summary.tier1_experts + summary.tier2_experts != n) goto cleanup;
    if (expect_tier0_pos && summary.tier0_experts == 0u) goto cleanup;
    if (expect_tier1_pos && summary.tier1_experts == 0u) goto cleanup;
    if (expect_tier2_pos ? (summary.tier2_experts == 0u) : (summary.tier2_experts != 0u)) goto cleanup;

    if (summary.tier0_used_bytes > summary.tier0_usable_bytes) goto cleanup;
    if (summary.tier1_used_bytes > summary.tier1_usable_bytes) goto cleanup;
    if (summary.tier2_expert_bytes > summary.tier2_usable_bytes) goto cleanup;
    if (summary.tier0_used_bytes + summary.tier0_free_bytes != summary.tier0_usable_bytes) goto cleanup;
    if (summary.tier1_used_bytes + summary.tier1_free_bytes != summary.tier1_usable_bytes) goto cleanup;
    if (summary.tier2_expert_bytes + summary.tier2_free_bytes != summary.tier2_usable_bytes) goto cleanup;
    if (summary.router_tier != (uint8_t)H4M_TIER_0_FAST_GPU) goto cleanup;
    if (summary.router_dtype != (uint8_t)model->router_dtype) goto cleanup;
    if (summary.conservation_verified != 1u || summary.disjoint_verified != 1u) goto cleanup;

    /* Canonical ordering, disjointness, and frequency monotonicity check. */
    for (i = 0u; i < n; ++i) {
        uint32_t expected_l = i / model->experts_per_layer;
        uint32_t expected_e = i % model->experts_per_layer;
        uint8_t t = assigns[i].tier;
        if (assigns[i].layer_id != expected_l || assigns[i].expert_id != expected_e) goto cleanup;
        if (t > 2u) goto cleanup;
        if (assigns[i].freq < min_freq[t]) min_freq[t] = assigns[i].freq;
        if (assigns[i].freq > max_freq[t]) max_freq[t] = assigns[i].freq;
        ++cnt[t];
    }
    if (cnt[0] != summary.tier0_experts ||
        cnt[1] != summary.tier1_experts ||
        cnt[2] != summary.tier2_experts) {
        goto cleanup;
    }
    if (cnt[0] > 0u && cnt[1] > 0u && min_freq[0] < max_freq[1]) goto cleanup;
    if (cnt[1] > 0u && cnt[2] > 0u && min_freq[1] < max_freq[2]) goto cleanup;
    if (dabs((summary.tier0_freq_share + summary.tier1_freq_share + summary.tier2_freq_share) - 1.0) > 1e-12) {
        goto cleanup;
    }

    printf("  [SIM][MODEL_ASSUMPTION] %s: T0=%u (%.2f GiB, %.1f%% hit) | T1=%u (%.2f GiB, %.1f%% hit) | T2=%u (%.2f GiB, %.1f%% hit) | scratch=%zu B\n",
           label,
           summary.tier0_experts,
           (double)summary.tier0_used_bytes / (double)GIB_U64,
           100.0 * summary.tier0_freq_share,
           summary.tier1_experts,
           (double)summary.tier1_used_bytes / (double)GIB_U64,
           100.0 * summary.tier1_freq_share,
           summary.tier2_experts,
           (double)summary.tier2_expert_bytes / (double)GIB_U64,
           100.0 * summary.tier2_freq_share,
           scratch_sz);

    /* Tamper tests against standalone h4m_verify_residency. */
    assigns[0].tier = 3u;
    if (h4m_verify_residency(model, budget, assigns, n, scratch, verify_sz) != H4M_ERR_CONSERVATION_VIOLATED) goto cleanup;
    assigns[0].tier = 0u;

    assigns[1].layer_id = assigns[0].layer_id;
    assigns[1].expert_id = assigns[0].expert_id;
    if (h4m_verify_residency(model, budget, assigns, n, scratch, verify_sz) != H4M_ERR_DUPLICATE_EXPERT) goto cleanup;
    assigns[1].layer_id = 1u / model->experts_per_layer;
    assigns[1].expert_id = 1u % model->experts_per_layer;

    if (h4m_verify_residency(model, budget, assigns, n - 1u, scratch, verify_sz) != H4M_ERR_CONSERVATION_VIOLATED) goto cleanup;

    assigns[0].weight_bytes = budget->tier0_total_bytes + 1u;
    if (h4m_verify_residency(model, budget, assigns, n, scratch, verify_sz) != H4M_ERR_CONSERVATION_VIOLATED) goto cleanup;

    ok = 1;
cleanup:
    free(experts);
    free(assigns);
    free(scratch);
    return ok;
}

/* =========================================================================
 * Test 2: Synthetic Rig Conservation (Mistral 5 Nano 95B-like & Qwen3-30B-A3B-like)
 * ========================================================================= */
static int test_synthetic_rigs_conservation(void) {
    /* [MODEL_ASSUMPTION] Mistral 5 Nano 95B-like synthetic geometry (MXFP4). */
    h4m_model_spec_t mistral;
    /* [MODEL_ASSUMPTION] Qwen3-30B-A3B-like synthetic geometry (Q4_K, ~1.65 MiB/expert). */
    h4m_model_spec_t qwen_titan;
    h4m_model_spec_t qwen_5090;
    h4m_budget_spec_t titan_b70;
    h4m_budget_spec_t r5090_b70;

    memset(&mistral, 0, sizeof(mistral));
    mistral.num_layers = 40u;
    mistral.experts_per_layer = 128u;
    mistral.top_k = 4u;
    mistral.hidden_dim = 4096u;
    mistral.dense_spine_bytes = 4u * GIB_U64;
    mistral.router_bytes = 40u * 128u * 4096u * 2u; /* 40 MiB FP16 */
    mistral.hot_kv_bytes = 4u * GIB_U64;
    mistral.tier1_kv_bytes = 1u * GIB_U64;
    mistral.router_dtype = H4M_DTYPE_FP16;
    mistral.expert_dtype = H4M_DTYPE_MXFP4;
    mistral.activation_dtype = H4M_DTYPE_BF16;

    memset(&qwen_titan, 0, sizeof(qwen_titan));
    qwen_titan.num_layers = 48u;
    qwen_titan.experts_per_layer = 128u;
    qwen_titan.top_k = 8u;
    qwen_titan.hidden_dim = 2048u;
    qwen_titan.dense_spine_bytes = UINT64_C(3435973836); /* ~3.20 GiB */
    qwen_titan.router_bytes = 48u * 128u * 2048u * 4u;   /* 48 MiB FP32 */
    qwen_titan.hot_kv_bytes = 12u * GIB_U64;             /* long-ctx KV pressure */
    qwen_titan.tier1_kv_bytes = 2u * GIB_U64;
    qwen_titan.router_dtype = H4M_DTYPE_FP32;
    qwen_titan.expert_dtype = H4M_DTYPE_Q4_K;
    qwen_titan.activation_dtype = H4M_DTYPE_FP16;

    qwen_5090 = qwen_titan;
    qwen_5090.hot_kv_bytes = 20u * GIB_U64;              /* ultra-long-ctx KV on 32G 5090 */

    memset(&titan_b70, 0, sizeof(titan_b70));
    titan_b70.tier0_total_bytes = 24u * GIB_U64;
    titan_b70.tier0_reserve_bytes = 2u * GIB_U64;
    titan_b70.tier1_total_bytes = 32u * GIB_U64;
    titan_b70.tier1_reserve_bytes = 2u * GIB_U64;
    titan_b70.tier2_total_bytes = 64u * GIB_U64;
    titan_b70.tier2_reserve_bytes = 4u * GIB_U64;
    /* TITAN RTX sm_75: explicit non-FP8 mask (FP16/FP32/Q4_K/MXFP4 via SWAR). */
    titan_b70.tier0_supported_dtypes_mask = H4M_DTYPE_BIT(H4M_DTYPE_FP32) |
                                            H4M_DTYPE_BIT(H4M_DTYPE_FP16) |
                                            H4M_DTYPE_BIT(H4M_DTYPE_Q4_K) |
                                            H4M_DTYPE_BIT(H4M_DTYPE_MXFP4);

    memset(&r5090_b70, 0, sizeof(r5090_b70));
    r5090_b70.tier0_total_bytes = 32u * GIB_U64;
    r5090_b70.tier0_reserve_bytes = 2u * GIB_U64;
    r5090_b70.tier1_total_bytes = 32u * GIB_U64;
    r5090_b70.tier1_reserve_bytes = 2u * GIB_U64;
    r5090_b70.tier2_total_bytes = 64u * GIB_U64;
    r5090_b70.tier2_reserve_bytes = 4u * GIB_U64;

    CHECK(run_rig_scenario("Mistral5Nano-95B-like on TITAN-RTX-24G+B70-32G",
                           &mistral, &titan_b70, UINT64_C(9728000), 101u, 1, 1, 1));
    CHECK(run_rig_scenario("Mistral5Nano-95B-like on RTX5090-32G+B70-32G",
                           &mistral, &r5090_b70, UINT64_C(9728000), 101u, 1, 1, 0));
    /* 12016 * 144 B = 1,730,304 B (~1.65 MiB exact Q4_K block multiple). */
    CHECK(run_rig_scenario("Qwen3-30B-A3B-like(12G-KV) on TITAN-RTX-24G+B70-32G",
                           &qwen_titan, &titan_b70, UINT64_C(1730304), 202u, 1, 1, 0));
    CHECK(run_rig_scenario("Qwen3-30B-A3B-like(20G-KV) on RTX5090-32G+B70-32G",
                           &qwen_5090, &r5090_b70, UINT64_C(1730304), 202u, 1, 1, 0));
    return 1;
}

/* =========================================================================
 * Test 3: Determinism, Zero-Freq Cold-Start, & Heterogeneous Expert Sizes
 * ========================================================================= */
static int test_determinism_and_heterogeneous(void) {
    h4m_model_spec_t m = make_small_model(H4M_DTYPE_FP32);
    h4m_budget_spec_t b = make_small_budget();
    h4m_expert_entry_t fwd[8], rev[8];
    h4m_assignment_t a1[8], a2[8];
    h4m_plan_summary_t s1, s2;
    unsigned char scratch[2048];
    size_t scratch_sz = 0u;
    uint32_t i;

    CHECK(h4m_plan_scratch_bytes(8u, &scratch_sz) == H4M_OK);

    /* Cold-start: all frequencies 0.0 -> tie-break by (layer_id, expert_id) asc. */
    for (i = 0u; i < 8u; ++i) {
        fwd[i].layer_id = i / 4u;
        fwd[i].expert_id = i % 4u;
        fwd[i].weight_bytes = 256u * KIB_U64;
        fwd[i].freq = 0.0;
        rev[7u - i] = fwd[i];
    }
    CHECK(h4m_plan_residency(&m, &b, fwd, 8u, scratch, scratch_sz, a1, 8u, &s1) == H4M_OK);
    CHECK(h4m_plan_residency(&m, &b, rev, 8u, scratch, scratch_sz, a2, 8u, &s2) == H4M_OK);
    CHECK(memcmp(a1, a2, sizeof(a1)) == 0);
    CHECK(memcmp(&s1, &s2, sizeof(s1)) == 0);
    for (i = 0u; i < 8u; ++i) {
        CHECK(a1[i].rank == i);
    }
    CHECK(s1.tier0_freq_share == 0.0 && s1.tier1_freq_share == 0.0 && s1.tier2_freq_share == 0.0);

    /* Heterogeneous sizes: Tier 0 expert budget = 2 MiB - 256 KiB - (1024+64+128) KiB = 576 KiB. */
    for (i = 0u; i < 8u; ++i) {
        fwd[i].layer_id = i / 4u;
        fwd[i].expert_id = i % 4u;
        fwd[i].weight_bytes = (i == 1u) ? (512u * KIB_U64) : (256u * KIB_U64);
        fwd[i].freq = (double)(8u - i);
    }
    CHECK(h4m_plan_residency(&m, &b, fwd, 8u, scratch, scratch_sz, a1, 8u, &s1) == H4M_OK);
    /* Rank 0 (256 KiB) fits T0; Rank 1 (512 KiB) overflows T0 -> starts T1 strictly monotonically! */
    CHECK(a1[0].tier == 0u);
    CHECK(a1[1].tier == 1u);
    CHECK(a1[2].tier == 1u);
    CHECK(h4m_verify_residency(&m, &b, a1, 8u, scratch, 8u) == H4M_OK);
    return 1;
}

/* =========================================================================
 * Test 4: 4-Point OLS Linear Regression Fitter & Predictor
 * ========================================================================= */
static int test_ols_fit_4pt(void) {
    h4m_ols_sample_t exact[4] = {
        { 4096.0,    14.2 + 2.0e-5 * 4096.0 },
        { 65536.0,   14.2 + 2.0e-5 * 65536.0 },
        { 1048576.0, 14.2 + 2.0e-5 * 1048576.0 },
        { 4194304.0, 14.2 + 2.0e-5 * 4194304.0 }
    };
    h4m_ols_sample_t flat[4] = {
        { 4096.0, 15.0 }, { 8192.0, 15.0 }, { 16384.0, 15.0 }, { 32768.0, 15.0 }
    };
    h4m_ols_sample_t noisy[4] = {
        { 100000.0,  15.0 + 100000.0  / 608000.0 + 0.25 },
        { 500000.0,  15.0 + 500000.0  / 608000.0 - 0.18 },
        { 2000000.0, 15.0 + 2000000.0 / 608000.0 + 0.30 },
        { 8000000.0, 15.0 + 8000000.0 / 608000.0 - 0.22 }
    };
    h4m_ols_sample_t shifted[4] = {
        { 1000000.0, 10.0 + 1.0e-5 * 1000000.0 },
        { 1004096.0, 10.0 + 1.0e-5 * 1004096.0 },
        { 1016384.0, 10.0 + 1.0e-5 * 1016384.0 },
        { 1065536.0, 10.0 + 1.0e-5 * 1065536.0 }
    };
    h4m_ols_fit_t fit;
    double pred = 0.0;

    /* Exact noiseless line: 50.0 GB/s. */
    CHECK(h4m_ols_fit_4pt(exact, &fit) == H4M_OK);
    CHECK(fit.valid == 1u);
    CHECK(dabs(fit.intercept_us - 14.2) < 1e-10);
    CHECK(dabs(fit.slope_us_per_byte - 2.0e-5) < 1e-15);
    CHECK(dabs(fit.eff_bandwidth_gbps - 50.0) < 1e-10);
    CHECK(dabs(fit.r_squared - 1.0) < 1e-12);
    CHECK(fit.wape_pct < 1e-12);
    CHECK(h4m_ols_predict_us(&fit, 1048576.0, &pred) == H4M_OK);
    CHECK(dabs(pred - (14.2 + 2.0e-5 * 1048576.0)) < 1e-10);

    /* Flat constant line (valid zero slope). */
    CHECK(h4m_ols_fit_4pt(flat, &fit) == H4M_OK);
    CHECK(fit.slope_us_per_byte == 0.0);
    CHECK(fit.eff_bandwidth_gbps == 0.0);
    CHECK(dabs(fit.intercept_us - 15.0) < 1e-12);
    CHECK(dabs(fit.r_squared - 1.0) < 1e-12);

    /* Noisy line: compare against independent textbook OLS calculation. */
    {
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        double ref_slope, ref_int;
        uint32_t i;
        for (i = 0u; i < 4u; ++i) {
            sx += noisy[i].bytes;
            sy += noisy[i].time_us;
        }
        for (i = 0u; i < 4u; ++i) {
            double dx = noisy[i].bytes - sx * 0.25;
            double dy = noisy[i].time_us - sy * 0.25;
            sxx += dx * dx;
            sxy += dx * dy;
        }
        ref_slope = sxy / sxx;
        ref_int = (sy * 0.25) - ref_slope * (sx * 0.25);
        CHECK(h4m_ols_fit_4pt(noisy, &fit) == H4M_OK);
        CHECK(dabs(fit.slope_us_per_byte - ref_slope) < 1e-16);
        CHECK(dabs(fit.intercept_us - ref_int) < 1e-11);
        CHECK(fit.wape_pct < 2.0);
        CHECK(fit.r_squared > 0.99);
        printf("  [OLS] noisy 608 GB/s synthetic fit: intercept=%.3f us, bw=%.2f GB/s, R2=%.6f, WAPE=%.3f%%\n",
               fit.intercept_us, fit.eff_bandwidth_gbps, fit.r_squared, fit.wape_pct);
    }

    /* Shifted large-X precision check. */
    CHECK(h4m_ols_fit_4pt(shifted, &fit) == H4M_OK);
    CHECK(dabs(fit.intercept_us - 10.0) < 1e-9);
    CHECK(dabs(fit.slope_us_per_byte - 1.0e-5) < 1e-14);

    /* Negative OLS checks with 0xA5 sentinel preservation. */
    {
        h4m_ols_sample_t singular[4] = {
            { 4096.0, 10.0 }, { 4096.0, 12.0 }, { 4096.0, 11.0 }, { 4096.0, 13.0 }
        };
        h4m_ols_sample_t illcond[4] = {
            { 1e8, 10.0 }, { 1e8 + 1.0, 11.0 }, { 1e8 + 2.0, 12.0 }, { 1e8 + 3.0, 13.0 }
        };
        h4m_ols_sample_t nan_x[4] = {
            { f64_nan(), 1.0 }, { 2.0, 2.0 }, { 3.0, 3.0 }, { 4.0, 4.0 }
        };
        h4m_ols_sample_t inf_y[4] = {
            { 1.0, 1.0 }, { 2.0, f64_pinf() }, { 3.0, 3.0 }, { 4.0, 4.0 }
        };
        h4m_ols_sample_t ninf_x[4] = {
            { f64_ninf(), 1.0 }, { 2.0, 2.0 }, { 3.0, 3.0 }, { 4.0, 4.0 }
        };
        h4m_ols_sample_t neg_x[4] = {
            { -1.0, 1.0 }, { 2.0, 2.0 }, { 3.0, 3.0 }, { 4.0, 4.0 }
        };
        h4m_ols_sample_t neg_y[4] = {
            { 1.0, -0.5 }, { 2.0, 2.0 }, { 3.0, 3.0 }, { 4.0, 4.0 }
        };
        h4m_ols_sample_t zero_y[4] = {
            { 1.0, 0.0 }, { 2.0, 0.0 }, { 3.0, 0.0 }, { 4.0, 0.0 }
        };
        h4m_ols_sample_t neg_slope[4] = {
            { 4096.0, 50.0 }, { 8192.0, 40.0 }, { 16384.0, 30.0 }, { 32768.0, 20.0 }
        };
        h4m_ols_fit_t bad_fit;

        memset(&fit, SENTINEL_BYTE, sizeof(fit));
        CHECK(h4m_ols_fit_4pt(NULL, &fit) == H4M_ERR_NULL_ARG);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(exact, NULL) == H4M_ERR_NULL_ARG);

        CHECK(h4m_ols_fit_4pt(singular, &fit) == H4M_ERR_SINGULAR_X);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(illcond, &fit) == H4M_ERR_SINGULAR_X);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(nan_x, &fit) == H4M_ERR_NON_FINITE);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(inf_y, &fit) == H4M_ERR_NON_FINITE);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(ninf_x, &fit) == H4M_ERR_NON_FINITE);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(neg_x, &fit) == H4M_ERR_INVALID_SAMPLE);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(neg_y, &fit) == H4M_ERR_INVALID_SAMPLE);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(zero_y, &fit) == H4M_ERR_DEGENERATE_FIT);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));
        CHECK(h4m_ols_fit_4pt(neg_slope, &fit) == H4M_ERR_NEGATIVE_SLOPE);
        CHECK(check_all_sentinel(&fit, sizeof(fit)));

        /* Predictor guards. */
        memset(&pred, SENTINEL_BYTE, sizeof(pred));
        memset(&bad_fit, 0, sizeof(bad_fit));
        CHECK(h4m_ols_predict_us(&bad_fit, 1024.0, &pred) == H4M_ERR_INVALID_FIT);
        CHECK(check_all_sentinel(&pred, sizeof(pred)));

        bad_fit.valid = 1u;
        bad_fit.intercept_us = -5.0;
        bad_fit.slope_us_per_byte = 0.001;
        CHECK(h4m_ols_predict_us(&bad_fit, 10.0, &pred) == H4M_ERR_NEGATIVE_PREDICTION);
        CHECK(check_all_sentinel(&pred, sizeof(pred)));
        CHECK(h4m_ols_predict_us(&bad_fit, -1.0, &pred) == H4M_ERR_INVALID_SAMPLE);
        CHECK(check_all_sentinel(&pred, sizeof(pred)));
        CHECK(h4m_ols_predict_us(&bad_fit, f64_nan(), &pred) == H4M_ERR_NON_FINITE);
        CHECK(check_all_sentinel(&pred, sizeof(pred)));
        bad_fit.slope_us_per_byte = -1.0;
        CHECK(h4m_ols_predict_us(&bad_fit, 10.0, &pred) == H4M_ERR_NEGATIVE_SLOPE);
        CHECK(check_all_sentinel(&pred, sizeof(pred)));
    }
    return 1;
}

static h4m_ols_fit_t make_line_fit(double intercept_us, double bw_gbps) {
    h4m_ols_sample_t s[4];
    double slope = (bw_gbps > 0.0) ? (1.0 / (bw_gbps * 1000.0)) : 0.0;
    h4m_ols_fit_t f;
    s[0].bytes = 4096.0;    s[0].time_us = intercept_us + slope * s[0].bytes;
    s[1].bytes = 65536.0;   s[1].time_us = intercept_us + slope * s[1].bytes;
    s[2].bytes = 1048576.0; s[2].time_us = intercept_us + slope * s[2].bytes;
    s[3].bytes = 8388608.0; s[3].time_us = intercept_us + slope * s[3].bytes;
    (void)h4m_ols_fit_4pt(s, &f);
    return f;
}

/* =========================================================================
 * Test 5: Activation vs Weight Crossover & M >= 300..400 Prefill Sweep
 * ========================================================================= */
static int test_dispatch_crossover_and_sweep(void) {
    const uint32_t m_sweep[] = { 1u, 8u, 64u, 299u, 300u, 350u, 400u, 1024u };
    const uint64_t expert_bytes = UINT64_C(1730304); /* ~1.65 MiB exact Q4_K multiple */
    uint64_t row = 0u;
    uint64_t tbytes = 0u;
    h4m_dispatch_input_t in;
    h4m_dispatch_plan_t plan;
    size_t i;

    /* Activation row byte sizes (4-10 KiB decode window). */
    CHECK(h4m_activation_row_bytes(2048u, H4M_DTYPE_FP16, &row) == H4M_OK && row == 4096u);
    CHECK(h4m_activation_row_bytes(4096u, H4M_DTYPE_BF16, &row) == H4M_OK && row == 8192u);
    CHECK(h4m_activation_row_bytes(5120u, H4M_DTYPE_FP16, &row) == H4M_OK && row == 10240u);
    CHECK(h4m_activation_row_bytes(4096u, H4M_DTYPE_FP32, &row) == H4M_OK && row == 16384u);
    CHECK(h4m_activation_row_bytes(4096u, H4M_DTYPE_Q8_0, &row) == H4M_OK && row == 4352u);
    CHECK(h4m_activation_tensor_bytes(4u, 4096u, H4M_DTYPE_BF16, &tbytes) == H4M_OK && tbytes == 32768u);

    /* Activation helper negative checks. */
    memset(&row, SENTINEL_BYTE, sizeof(row));
    CHECK(h4m_activation_row_bytes(4097u, H4M_DTYPE_Q8_0, &row) == H4M_ERR_INVALID_MODEL);
    CHECK(check_all_sentinel(&row, sizeof(row)));
    CHECK(h4m_activation_row_bytes(0u, H4M_DTYPE_FP16, &row) == H4M_ERR_INVALID_MODEL);
    CHECK(check_all_sentinel(&row, sizeof(row)));
    CHECK(h4m_activation_row_bytes(4096u, H4M_DTYPE_FP8_E4M3FN, &row) == H4M_ERR_INVALID_DTYPE);
    CHECK(check_all_sentinel(&row, sizeof(row)));
    memset(&tbytes, SENTINEL_BYTE, sizeof(tbytes));
    CHECK(h4m_activation_tensor_bytes(UINT32_MAX, UINT32_MAX, H4M_DTYPE_FP32, &tbytes) == H4M_ERR_OVERFLOW);
    CHECK(check_all_sentinel(&tbytes, sizeof(tbytes)));

    /* Base [MODEL_ASSUMPTION] fits for RTX 5090 + Arc Pro B70 over PCIe 5.0/4.0. */
    memset(&in, 0, sizeof(in));
    in.hidden_dim = 4096u;
    in.num_layer_experts = 128u;
    in.top_k = 8u;
    in.prefill_switch_m = 350u;
    in.activation_dtype = H4M_DTYPE_BF16; /* 8 KiB/row */
    in.expert_weight_bytes = expert_bytes;
    in.link_act_fit = make_line_fit(15.0, 30.0);    /* WC round-trip */
    in.link_weight_fit = make_line_fit(20.0, 50.0); /* PCIe H2D DMA */
    in.tier0_exec_fit = make_line_fit(2.0, 1350.0); /* ~75% of 1,792 GB/s */
    in.tier1_exec_fit = make_line_fit(5.0, 450.0);  /* ~74% of 608 GB/s */
    /* Per-token FLOP compute slopes modeling compute-bound prefill advantage of Tier 0. */
    in.use_token_compute_fits = 1u;
    in.tier0_tok_exec_fit = make_line_fit(0.0, 25.0); /* 4.0e-5 us/B = ~0.33 us/tok */
    in.tier1_tok_exec_fit = make_line_fit(0.0, 6.25); /* 1.6e-4 us/B = ~1.31 us/tok */
    in.tier0_local_busy_us = 45.0;
    in.tier2_fetch_us = 0.0;
    in.tier2_cpu_us = 0.0;

    /* Single-expert byte crossover verification: [n_e, 4096] BF16 vs 1.65 MiB. */
    in.batch_m = 1u;
    in.active_tier1_experts = 1u;
    in.tier1_routed_tokens = 1u;
    CHECK(h4m_plan_dispatch(&in, &plan) == H4M_OK);
    CHECK(plan.act_row_bytes == 8192u);
    CHECK(plan.act_bytes_one_way == 8192u);
    CHECK(plan.act_bytes_roundtrip == 16384u);
    CHECK(plan.weight_bytes_total == expert_bytes);
    CHECK(plan.act_crossover_tokens == 105u); /* 105*16384=1720320 < 1730304 < 1736704 */
    CHECK(plan.act_bytes_smaller == 1u);
    CHECK(plan.mode == H4M_DISPATCH_ACTIVATION_SHIP);
    CHECK(plan.prefill_zone_entered == 0u);
    CHECK(plan.overlap_hidden_us > 0.0);

    /* Exact flip at n_e = 106 (round-trip 1,736,704 B > 1,730,304 B). */
    in.batch_m = 106u;
    in.active_tier1_experts = 1u;
    in.tier1_routed_tokens = 106u;
    CHECK(h4m_plan_dispatch(&in, &plan) == H4M_OK);
    CHECK(plan.act_bytes_smaller == 0u);

    /* Local-only case (zero Tier-1 hits). */
    in.batch_m = 1u;
    in.active_tier1_experts = 0u;
    in.tier1_routed_tokens = 0u;
    CHECK(h4m_plan_dispatch(&in, &plan) == H4M_OK);
    CHECK(plan.mode == H4M_DISPATCH_LOCAL_ONLY);
    CHECK(dabs(plan.selected_layer_us - 45.0) < 1e-12);

    /* Sweep M = 1, 8, 64, 299, 300, 350, 400, 1024 (prefill_switch_m = 350). */
    printf("  [SIM][MODEL_ASSUMPTION] Sweep (H=4096 BF16, 1.65 MiB/expert, switch_m=350):\n");
    for (i = 0u; i < sizeof(m_sweep) / sizeof(m_sweep[0]); ++i) {
        uint32_t m = m_sweep[i];
        uint32_t l1 = m * 4u; /* ~50% of top_k=8 hit Tier 1 */
        uint32_t u1 = (l1 < 64u) ? l1 : 64u;
        in.batch_m = m;
        in.active_tier1_experts = u1;
        in.tier1_routed_tokens = l1;
        in.tier0_local_busy_us = 45.0 + 0.15 * (double)m;

        CHECK(h4m_plan_dispatch(&in, &plan) == H4M_OK);
        printf("    M=%4u U1=%2u L1=%4u | act_rt=%7.1f KiB w=%6.2f MiB | T_act=%7.1f us T_w=%7.1f us | zone=%u mode=%u\n",
               m, u1, l1,
               (double)plan.act_bytes_roundtrip / 1024.0,
               (double)plan.weight_bytes_total / (double)MIB_U64,
               plan.act_layer_us, plan.weight_layer_us,
               (unsigned)plan.prefill_zone_entered,
               (unsigned)plan.mode);

        if (m < 350u) {
            CHECK(plan.prefill_zone_entered == 0u);
            CHECK(plan.mode == H4M_DISPATCH_ACTIVATION_SHIP);
        } else {
            CHECK(plan.prefill_zone_entered == 1u);
            CHECK(plan.mode == H4M_DISPATCH_PREFILL_WEIGHT_STREAM);
            CHECK(plan.weight_layer_us <= plan.act_layer_us);
        }
    }

    /* Threshold boundaries: 300 and 400 accepted; 299 and 401 rejected fail-closed! */
    in.batch_m = 300u;
    in.active_tier1_experts = 64u;
    in.tier1_routed_tokens = 1200u;
    in.prefill_switch_m = 300u;
    CHECK(h4m_plan_dispatch(&in, &plan) == H4M_OK);
    CHECK(plan.prefill_zone_entered == 1u);
    /* Cost-aware guard: at M=300 activation-shipping is still cheaper, so keep it! */
    CHECK(plan.mode == H4M_DISPATCH_ACTIVATION_SHIP);

    in.batch_m = 400u;
    in.active_tier1_experts = 64u;
    in.tier1_routed_tokens = 1600u;
    in.prefill_switch_m = 400u;
    CHECK(h4m_plan_dispatch(&in, &plan) == H4M_OK);
    CHECK(plan.prefill_zone_entered == 1u);
    CHECK(plan.mode == H4M_DISPATCH_PREFILL_WEIGHT_STREAM);

    memset(&plan, SENTINEL_BYTE, sizeof(plan));
    in.prefill_switch_m = 299u;
    CHECK(h4m_plan_dispatch(&in, &plan) == H4M_ERR_INVALID_THRESHOLD);
    CHECK(check_all_sentinel(&plan, sizeof(plan)));

    in.prefill_switch_m = 401u;
    CHECK(h4m_plan_dispatch(&in, &plan) == H4M_ERR_INVALID_THRESHOLD);
    CHECK(check_all_sentinel(&plan, sizeof(plan)));

    /* 3-branch AdaOffload max check: Tier-2 CPU dominates when huge. */
    in.prefill_switch_m = 350u;
    in.batch_m = 1u;
    in.active_tier1_experts = 4u;
    in.tier1_routed_tokens = 4u;
    in.tier2_cpu_us = 9999.0;
    CHECK(h4m_plan_dispatch(&in, &plan) == H4M_OK);
    CHECK(dabs(plan.act_layer_us - 9999.0) < 1e-12);
    CHECK(dabs(plan.weight_layer_us - 9999.0) < 1e-12);
    CHECK(dabs(plan.selected_layer_us - 9999.0) < 1e-12);

    return 1;
}

/* =========================================================================
 * Test 6: Overflow, Budget Underflow, Duplicate/NaN Freq, Truncation & 0xA5
 * ========================================================================= */
static int test_negative_guards_and_sentinel(void) {
    h4m_model_spec_t m = make_small_model(H4M_DTYPE_FP16);
    h4m_budget_spec_t b = make_small_budget();
    h4m_expert_entry_t experts[8];
    h4m_assignment_t assigns[8];
    h4m_plan_summary_t summary;
    unsigned char raw_scratch[2048];
    size_t scratch_sz = 0u;
    h4m_dispatch_input_t din;
    h4m_dispatch_plan_t dplan;

    CHECK(h4m_plan_scratch_bytes(8u, &scratch_sz) == H4M_OK);
    build_synthetic_experts(&m, 256u * KIB_U64, 303u, experts);

    /* NULL arguments. */
    memset(assigns, SENTINEL_BYTE, sizeof(assigns));
    memset(&summary, SENTINEL_BYTE, sizeof(summary));
    CHECK(h4m_plan_residency(NULL, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_NULL_ARG);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));
    CHECK(check_all_sentinel(&summary, sizeof(summary)));
    CHECK(h4m_plan_residency(&m, NULL, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_NULL_ARG);
    CHECK(h4m_plan_residency(&m, &b, NULL, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_NULL_ARG);
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, NULL, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_NULL_ARG);
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             NULL, 8u, &summary) == H4M_ERR_NULL_ARG);
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, NULL) == H4M_ERR_NULL_ARG);

    /* Truncation & misaligned scratch. */
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 7u, &summary) == H4M_ERR_BUFFER_TOO_SMALL);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz - 1u,
                             assigns, 8u, &summary) == H4M_ERR_BUFFER_TOO_SMALL);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch + 1, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_MISALIGNED_SCRATCH);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    /* uint64_t overflows. */
    {
        h4m_model_spec_t mo = m;
        h4m_budget_spec_t bo = b;
        size_t sz_out = 0u;
        memset(&sz_out, SENTINEL_BYTE, sizeof(sz_out));
        CHECK(h4m_plan_scratch_bytes(UINT32_MAX, &sz_out) == H4M_ERR_INVALID_MODEL);
        CHECK(check_all_sentinel(&sz_out, sizeof(sz_out)));

        mo.num_layers = 0x10000000u;
        mo.experts_per_layer = 0x10000000u;
        CHECK(h4m_plan_residency(&mo, &b, experts, 8u, raw_scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_INVALID_MODEL);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));

        mo = m;
        mo.dense_spine_bytes = UINT64_MAX - 10u;
        mo.router_bytes = 100u;
        bo.tier0_total_bytes = UINT64_MAX;
        bo.tier0_reserve_bytes = 0u;
        CHECK(h4m_plan_residency(&mo, &bo, experts, 8u, raw_scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_OVERFLOW);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));

        experts[0].weight_bytes = (UINT64_MAX / 2u) + 1u;
        experts[1].weight_bytes = (UINT64_MAX / 2u) + 1u;
        CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_OVERFLOW);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));
    }

    /* Budget underflow & exceeds all tiers. */
    build_synthetic_experts(&m, 256u * KIB_U64, 303u, experts);
    {
        h4m_budget_spec_t bu = b;
        bu.tier0_reserve_bytes = bu.tier0_total_bytes + 1u;
        CHECK(h4m_plan_residency(&m, &bu, experts, 8u, raw_scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_BUDGET_UNDERFLOW);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));

        bu = b;
        bu.tier0_total_bytes = 512u * KIB_U64; /* Cannot hold spine + router + hot KV */
        CHECK(h4m_plan_residency(&m, &bu, experts, 8u, raw_scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_BUDGET_UNDERFLOW);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));

        bu = b;
        bu.tier1_reserve_bytes = bu.tier1_total_bytes; /* tier1_kv > 0 usable */
        CHECK(h4m_plan_residency(&m, &bu, experts, 8u, raw_scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_BUDGET_UNDERFLOW);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));

        bu = b;
        bu.tier2_total_bytes = 0u;
        bu.tier2_reserve_bytes = 0u;
        bu.tier0_total_bytes = 1536u * KIB_U64;
        bu.tier1_total_bytes = 512u * KIB_U64;
        CHECK(h4m_plan_residency(&m, &bu, experts, 8u, raw_scratch, scratch_sz,
                                 assigns, 8u, &summary) == H4M_ERR_EXCEEDS_ALL_TIERS);
        CHECK(check_all_sentinel(assigns, sizeof(assigns)));
    }

    /* Duplicate, missing, extra, out-of-range, zero weight, NaN/Inf/neg/overflow freq. */
    build_synthetic_experts(&m, 256u * KIB_U64, 303u, experts);
    CHECK(h4m_plan_residency(&m, &b, experts, 7u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_MISSING_EXPERT);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));
    CHECK(h4m_plan_residency(&m, &b, experts, 9u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_INVALID_MODEL);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    experts[1].layer_id = experts[0].layer_id;
    experts[1].expert_id = experts[0].expert_id;
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_DUPLICATE_EXPERT);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    build_synthetic_experts(&m, 256u * KIB_U64, 303u, experts);
    experts[2].layer_id = m.num_layers;
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_EXPERT_OUT_OF_RANGE);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    build_synthetic_experts(&m, 256u * KIB_U64, 303u, experts);
    experts[3].weight_bytes = 0u;
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_INVALID_EXPERT_SIZE);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    build_synthetic_experts(&m, 256u * KIB_U64, 303u, experts);
    experts[4].freq = f64_nan();
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_NON_FINITE);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    experts[4].freq = f64_pinf();
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_NON_FINITE);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    experts[4].freq = -0.01;
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_INVALID_FREQ);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    experts[4].freq = 1.0e308;
    experts[5].freq = 1.0e308;
    CHECK(h4m_plan_residency(&m, &b, experts, 8u, raw_scratch, scratch_sz,
                             assigns, 8u, &summary) == H4M_ERR_NON_FINITE);
    CHECK(check_all_sentinel(assigns, sizeof(assigns)));

    /* Dispatch negative guards. */
    memset(&din, 0, sizeof(din));
    memset(&dplan, SENTINEL_BYTE, sizeof(dplan));
    din.batch_m = 4u;
    din.hidden_dim = 4096u;
    din.num_layer_experts = 128u;
    din.top_k = 8u;
    din.active_tier1_experts = 4u;
    din.tier1_routed_tokens = 3u; /* invalid: L_1 < U_1 */
    din.prefill_switch_m = 350u;
    din.activation_dtype = H4M_DTYPE_BF16;
    din.expert_weight_bytes = UINT64_C(1730304);
    din.link_act_fit = make_line_fit(15.0, 30.0);
    din.link_weight_fit = make_line_fit(20.0, 50.0);
    din.tier0_exec_fit = make_line_fit(2.0, 1350.0);
    din.tier1_exec_fit = make_line_fit(5.0, 450.0);
    CHECK(h4m_plan_dispatch(&din, &dplan) == H4M_ERR_INVALID_DISPATCH);
    CHECK(check_all_sentinel(&dplan, sizeof(dplan)));

    din.tier1_routed_tokens = 33u; /* invalid: L_1 > M * top_k = 32 */
    CHECK(h4m_plan_dispatch(&din, &dplan) == H4M_ERR_INVALID_DISPATCH);
    CHECK(check_all_sentinel(&dplan, sizeof(dplan)));

    din.tier1_routed_tokens = 4u;
    din.expert_weight_bytes = UINT64_MAX; /* overflow U_1 * weight */
    CHECK(h4m_plan_dispatch(&din, &dplan) == H4M_ERR_OVERFLOW);
    CHECK(check_all_sentinel(&dplan, sizeof(dplan)));

    din.expert_weight_bytes = UINT64_C(1730304);
    din.tier2_cpu_us = -1.0;
    CHECK(h4m_plan_dispatch(&din, &dplan) == H4M_ERR_INVALID_SAMPLE);
    CHECK(check_all_sentinel(&dplan, sizeof(dplan)));

    din.tier2_cpu_us = 0.0;
    din.tier0_local_busy_us = f64_nan();
    CHECK(h4m_plan_dispatch(&din, &dplan) == H4M_ERR_NON_FINITE);
    CHECK(check_all_sentinel(&dplan, sizeof(dplan)));

    din.tier0_local_busy_us = 0.0;
    din.use_token_compute_fits = 1u; /* tok fits left uninitialized (valid == 0) */
    CHECK(h4m_plan_dispatch(&din, &dplan) == H4M_ERR_INVALID_FIT);
    CHECK(check_all_sentinel(&dplan, sizeof(dplan)));

    din.use_token_compute_fits = 2u;
    CHECK(h4m_plan_dispatch(&din, &dplan) == H4M_ERR_INVALID_DISPATCH);
    CHECK(check_all_sentinel(&dplan, sizeof(dplan)));

    din.use_token_compute_fits = 0u;
    din.active_tier1_experts = 0u;
    din.tier1_routed_tokens = 1u;
    CHECK(h4m_plan_dispatch(&din, &dplan) == H4M_ERR_INVALID_DISPATCH);
    CHECK(check_all_sentinel(&dplan, sizeof(dplan)));

    CHECK(h4m_status_str(H4M_OK) != NULL);
    CHECK(h4m_status_str((h4m_status_t)999) != NULL);
    return 1;
}

int main(void) {
    printf("=== H4 AdaOffload 3-Tier Asymmetric MoE Planner Oracle Tests ===\n");
    RUN_TEST(test_router_dtype_policy);
    RUN_TEST(test_synthetic_rigs_conservation);
    RUN_TEST(test_determinism_and_heterogeneous);
    RUN_TEST(test_ols_fit_4pt);
    RUN_TEST(test_dispatch_crossover_and_sweep);
    RUN_TEST(test_negative_guards_and_sentinel);
    printf("Summary: %" PRIu64 " tests passed, %" PRIu64 " failed, %" PRIu64 " assertions\n",
           g_tests_passed, g_tests_failed, g_assertions);
    return (g_tests_failed == 0u) ? 0 : 1;
}
