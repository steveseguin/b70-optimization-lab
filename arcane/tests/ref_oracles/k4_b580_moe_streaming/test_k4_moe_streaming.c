/*
 * test_k4_moe_streaming.c — Host verification suite for the K4 pure
 *                           freestanding ISO C99 MIT-0 reference oracle.
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Host-only test harness (may link libc/libm for printing & INFINITY/NAN checks).
 * Tests compile cleanly under:
 *   gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
 *       -ffp-contract=off -fsanitize=address,undefined -O{0,2,3}
 */

#include "k4_moe_streaming.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t g_checks = 0ULL;
static uint64_t g_failures = 0ULL;

#define CHECK(expr)                                                          \
    do {                                                                     \
        g_checks += 1ULL;                                                    \
        if (!(expr)) {                                                       \
            g_failures += 1ULL;                                              \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
        }                                                                    \
    } while (0)

#define CHECK_STATUS(expr, expected)                                         \
    do {                                                                     \
        k4_status_t _st = (expr);                                            \
        g_checks += 1ULL;                                                    \
        if (_st != (expected)) {                                             \
            g_failures += 1ULL;                                              \
            fprintf(stderr, "FAIL %s:%d: %s got %s expected %s\n",           \
                    __FILE__, __LINE__, #expr,                               \
                    k4_status_str(_st), k4_status_str(expected));            \
        }                                                                    \
    } while (0)

static k4_ctx_auto_config_t make_base_ctx_cfg(uint64_t total_mib)
{
    k4_ctx_auto_config_t c;
    c.total_vram_mib = total_mib;
    c.free_vram_mib = total_mib;
    c.use_win11_dxgi = 0;
    c.dxgi_budget_mib = 0ULL;
    c.dxgi_current_usage_mib = 0ULL;
    c.reserve_override_mib = 0ULL;
    c.dense_weights_mib = 2048ULL;
    c.scratch_mib = 512ULL;
    c.lmhead_mib = 512ULL;
    c.mtp_opt_mib = 256ULL;
    c.kv_min_mib = 512ULL;
    c.all_experts_mib = 19456ULL; /* ~19 GiB MoE pool (illustrative Qwen4-like size) */
    c.expert_floor_permille = 0u;
    c.expert_after_dense_permille = 0u; /* -> default 650 */
    c.strict_expert_floor = 0;
    c.bytes_per_kv_tok = 65536ULL; /* 64 KiB/tok */
    c.ctx_align = 0ULL;            /* -> default 256 */
    c.min_ctx_tokens = 0ULL;
    c.max_ctx_tokens = 0ULL;
    c.mmproj_mib = K4_DEFAULT_MMPROJ_MIB;
    c.mmproj_active = 0;
    return c;
}

static void assert_conservation(const k4_ctx_auto_plan_t *p)
{
    CHECK(p->usable_vram_mib ==
          p->fixed_mib + p->reserved_moe_mib + p->kv_budget_mib + p->unallocated_mib);
}

static k4_link_policy_input_t make_base_link_in(void)
{
    k4_link_policy_input_t in;
    in.link_bw_known = 1;
    in.h2d_bw_mbps = 14000ULL; /* PCIe 4.0 x8 */
    in.d2h_bw_mbps = 14000ULL;
    in.pcie_gen = 4u;
    in.pcie_lanes = 8u;
    in.expert_bytes = 1730150ULL; /* ~1.65 MiB */
    in.total_moe_bytes = 19ULL * 1024ULL * 1024ULL * 1024ULL;
    in.usable_vram_mib = 10000ULL;
    in.gpu_decode_bw_mbps = 456000ULL; /* B580 / B60 pin BW */
    in.experts_resident_in_ram = 1;
    in.free_ram_mib = 24576ULL;
    in.host_tier_mib = 12288ULL;
    in.ple_table_bytes = 0ULL;
    in.pcie_bw_threshold_mbps = 0ULL;
    in.narrow_bw_mbps = 0ULL;
    in.min_expert_bytes_for_xcpu = 0ULL;
    in.max_gpu_bw_for_xcpu_mbps = 0ULL;
    in.massive_moe_ratio_permille = 0u;
    in.user_xcpu_override = -1;
    return in;
}

static void test_status_strings(void)
{
    CHECK(k4_status_str(K4_OK) != NULL);
    CHECK(k4_status_str(K4_ERR_OVERFLOW) != NULL);
    CHECK(k4_status_str((k4_status_t)999) != NULL);
}

static void test_pr2901_combine_oracle(void)
{
    /* 1. Analytical top-4 + 1 shared expert check. */
    const double exp_d[4 * 3] = {
        1.0,  2.0, -3.0,
        4.0, -1.0,  2.0,
       -2.0,  5.0,  1.0,
        9.0,  9.0,  9.0  /* weight 0.0 -> skipped, still finite-checked */
    };
    const double w_d[4] = {0.25, 0.50, 0.25, 0.0};
    const double sh_d[3] = {10.0, -4.0, 6.0};
    const double sh_w = 0.5;
    double out_seq[3] = {0.0, 0.0, 0.0};
    double out_neu[3] = {0.0, 0.0, 0.0};
    k4_combine_stats_t st_seq;
    k4_combine_stats_t st_neu;
    k4_combine_opts_t opts;
    double max_abs = 0.0;
    double max_rel = 0.0;

    opts.accum_mode = K4_ACCUM_FP64_SEQ;
    opts.require_nonneg_weights = 1;
    opts.check_weight_sum = 1;
    opts.weight_sum_tol = 1e-12;

    /* With shared_weight=0.5, sum is 1.5 -> fails check_weight_sum against 1.0! */
    CHECK_STATUS(k4_moe_combine_f64_oracle(
                     exp_d, w_d, 4u, 3u, sh_d, sh_w, &opts, out_seq, &st_seq),
                 K4_ERR_INVALID_ARG);

    /* Without shared expert, sum = 1.0 -> passes. */
    CHECK_STATUS(k4_moe_combine_f64_oracle(
                     exp_d, w_d, 4u, 3u, NULL, 0.0, &opts, out_seq, &st_seq),
                 K4_OK);
    CHECK(st_seq.zero_weight_skipped == 1u);
    CHECK(fabs(st_seq.router_weight_sum - 1.0) == 0.0);
    /* d=0: 0.25*1 + 0.5*4 + 0.25*(-2) = 1.75
     * d=1: 0.25*2 + 0.5*(-1) + 0.25*5 = 1.25
     * d=2: 0.25*(-3) + 0.5*2 + 0.25*1 = 0.50 */
    CHECK(out_seq[0] == 1.75);
    CHECK(out_seq[1] == 1.25);
    CHECK(out_seq[2] == 0.50);
    CHECK(st_seq.max_abs_output == 1.75);

    /* With shared expert and check_weight_sum=0: adds 0.5 * {10, -4, 6} = {5, -2, 3}. */
    opts.check_weight_sum = 0;
    CHECK_STATUS(k4_moe_combine_f64_oracle(
                     exp_d, w_d, 4u, 3u, sh_d, sh_w, &opts, out_seq, &st_seq),
                 K4_OK);
    CHECK(out_seq[0] == 6.75);
    CHECK(out_seq[1] == -0.75);
    CHECK(out_seq[2] == 3.50);
    CHECK(st_seq.router_weight_sum == 1.5);

    opts.accum_mode = K4_ACCUM_FP64_NEUMAIER;
    CHECK_STATUS(k4_moe_combine_f64_oracle(
                     exp_d, w_d, 4u, 3u, sh_d, sh_w, &opts, out_neu, &st_neu),
                 K4_OK);
    CHECK_STATUS(k4_moe_compare_f64(out_seq, out_neu, 3u, &max_abs, &max_rel), K4_OK);
    CHECK(max_abs == 0.0 && max_rel == 0.0);

    /* 2. Cancellation stress: Neumaier FP64 recovers exact 1.0 where sequential FP64 gets 0.0! */
    {
        const double cancel_exp[3] = {1.0e16, 1.0, -1.0e16};
        const double cancel_w[3] = {1.0, 1.0, 1.0};
        double c_seq = 0.0;
        double c_neu = 0.0;
        k4_combine_opts_t c_opts;
        c_opts.accum_mode = K4_ACCUM_FP64_SEQ;
        c_opts.require_nonneg_weights = 0;
        c_opts.check_weight_sum = 0;
        c_opts.weight_sum_tol = 0.0;
        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         cancel_exp, cancel_w, 3u, 1u, NULL, 0.0, &c_opts, &c_seq, NULL),
                     K4_OK);
        CHECK(c_seq == 0.0); /* Expected plain FP64 cancellation loss */

        c_opts.accum_mode = K4_ACCUM_FP64_NEUMAIER;
        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         cancel_exp, cancel_w, 3u, 1u, NULL, 0.0, &c_opts, &c_neu, NULL),
                     K4_OK);
        CHECK(c_neu == 1.0); /* Exact compensated recovery! */
    }

    /* 3. FP32 -> FP64 widening oracle recovers exact 1.0 where naive FP32 loses digits. */
    {
        const float f32_exp[3] = {1.0e8f, 1.0f, -1.0e8f};
        const float f32_w[3] = {1.0f, 1.0f, 1.0f};
        float naive_f32 = f32_w[0] * f32_exp[0] + f32_w[1] * f32_exp[1] + f32_w[2] * f32_exp[2];
        double f64_out = 0.0;
        CHECK(naive_f32 == 0.0f);
        CHECK_STATUS(k4_moe_combine_f32_to_f64_oracle(
                         f32_exp, f32_w, 3u, 1u, NULL, 0.0f, NULL, &f64_out, NULL),
                     K4_OK);
        CHECK(f64_out == 1.0);
    }

    /* 4. Anti-poisoning: NaN in zero-weighted expert MUST still fail closed! */
    {
        double poison[3] = {1.0, 2.0, (double)NAN};
        double pw[3] = {0.5, 0.5, 0.0};
        double po = 0.0;
        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         poison, pw, 3u, 1u, NULL, 0.0, NULL, &po, NULL),
                     K4_ERR_NON_FINITE);
    }

    /* 5. Inf, negative weight rejection, overflow, NULL, zero dim checks. */
    {
        double big[2] = {1.0e308, 1.0e308};
        double bw[2] = {10.0, 10.0};
        double bo = 0.0;
        double neg_w[2] = {1.5, -0.5};
        double ok_x[2] = {1.0, 2.0};
        float f_nan[1] = {(float)INFINITY};
        float f_w[1] = {1.0f};

        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         big, bw, 2u, 1u, NULL, 0.0, NULL, &bo, NULL),
                     K4_ERR_NON_FINITE);
        CHECK_STATUS(k4_moe_combine_f32_to_f64_oracle(
                         f_nan, f_w, 1u, 1u, NULL, 0.0f, NULL, &bo, NULL),
                     K4_ERR_NON_FINITE);

        opts.require_nonneg_weights = 1;
        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         ok_x, neg_w, 2u, 1u, NULL, 0.0, &opts, &bo, NULL),
                     K4_ERR_INVALID_ARG);
        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         NULL, bw, 2u, 1u, NULL, 0.0, NULL, &bo, NULL),
                     K4_ERR_NULL_ARG);
        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         ok_x, bw, 0u, 1u, NULL, 0.0, NULL, &bo, NULL),
                     K4_ERR_INVALID_ARG);
        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         ok_x, bw, 2u, 0u, NULL, 0.0, NULL, &bo, NULL),
                     K4_ERR_INVALID_ARG);
        opts.accum_mode = (k4_accum_mode_t)7;
        CHECK_STATUS(k4_moe_combine_f64_oracle(
                         ok_x, bw, 2u, 1u, NULL, 0.0, &opts, &bo, NULL),
                     K4_ERR_INVALID_ARG);
        /* Compare helper: relative error & non-finite rejection. */
        {
            double ref[2] = {2.0, 0.0};
            double cand[2] = {2.5, 0.25};
            double ma = 0.0;
            double mr = 0.0;
            CHECK_STATUS(k4_moe_compare_f64(ref, cand, 2u, &ma, &mr), K4_OK);
            CHECK(ma == 0.5 && mr == 0.25);
            cand[1] = (double)NAN;
            CHECK_STATUS(k4_moe_compare_f64(ref, cand, 2u, &ma, &mr), K4_ERR_NON_FINITE);
            CHECK_STATUS(k4_moe_compare_f64(ref, cand, 0u, &ma, &mr), K4_ERR_INVALID_ARG);
        }
    }
}

static void test_pr2901_pcie_bytes(void)
{
    k4_pcie_accounting_input_t in;
    k4_pcie_accounting_result_t r;
    uint64_t ns = 0ULL;

    /* A. top_k=8, 0 shared experts -> exact 8.000x H2D reduction. */
    in.top_k = 8u;
    in.n_shared_cpu_experts = 0u;
    in.hidden_dim = 2048u;
    in.act_elem_bytes = 2u; /* BF16 -> 4096 B/vec */
    in.expert_id_bytes = 4u;
    in.router_weight_bytes = 4u;
    in.naive_input_copies = 1u;
    in.gpu_applies_weights = 0;
    in.expert_weight_bytes = 1730150ULL; /* ~1.65 MiB */
    in.miss_experts_per_layer = 8u;
    in.n_tokens = 1u;
    in.n_layers = 40u;

    CHECK_STATUS(k4_pcie_calc_moe_bytes(&in, &r), K4_OK);
    CHECK(r.provenance_tag == K4_PROVENANCE_MODEL_ASSUMPTION);
    CHECK(r.pr2901_h2d_bytes_per_tl == 4096ULL);
    CHECK(r.pr2901_d2h_bytes_per_tl == 4096ULL + 64ULL);
    CHECK(r.gpu_comb_h2d_bytes_per_tl == 8ULL * 4096ULL);
    CHECK(r.h2d_reduction_permille == 8000ULL); /* exact 8.000x */
    CHECK(r.total_reduction_permille > 4000ULL);
    CHECK(r.gpu_stream_h2d_bytes_per_tl == 8ULL * 1730150ULL);
    CHECK(r.stream_vs_pr2901_permille > 1600000ULL); /* >1600x smaller than raw weight stream! */

    /* B. top_k=8 + 1 host-resident shared expert -> exact 9.000x H2D reduction (PR 2901 headline!). */
    in.n_shared_cpu_experts = 1u;
    in.naive_input_copies = 8u;
    CHECK_STATUS(k4_pcie_calc_moe_bytes(&in, &r), K4_OK);
    CHECK(r.gpu_comb_h2d_bytes_per_tl == 9ULL * 4096ULL);
    CHECK(r.h2d_reduction_permille == 9000ULL); /* exact 9.000x */
    CHECK(r.total_reduction_permille > 8000ULL); /* D2H 8x + H2D 9x -> ~8.47x total! */

    /* C. top_k=8 + gpu_applies_weights=1 -> H2D strictly > 8.000x. */
    in.n_shared_cpu_experts = 0u;
    in.gpu_applies_weights = 1;
    CHECK_STATUS(k4_pcie_calc_moe_bytes(&in, &r), K4_OK);
    CHECK(r.gpu_comb_h2d_bytes_per_tl == 8ULL * 4096ULL + 32ULL);
    CHECK(r.h2d_reduction_permille == 8007ULL); /* floor(32800 * 1000 / 4096) = 8007 */

    /* D. Roofline lower bound [MODEL_ASSUMPTION] exact integer ceiling + UINT64_MAX check. */
    CHECK_STATUS(k4_pcie_roofline_ns(1600ULL, 1600ULL, &ns), K4_OK);
    CHECK(ns == 1000ULL); /* 1600 B / 1600 MB/s = 1.0 us exact */
    CHECK_STATUS(k4_pcie_roofline_ns(1601ULL, 1600ULL, &ns), K4_OK);
    CHECK(ns == 1001ULL); /* ceiling */
    CHECK_STATUS(k4_pcie_roofline_ns(UINT64_MAX, 1000ULL, &ns), K4_OK);
    CHECK(ns == UINT64_MAX); /* no spurious overflow in modular mul-div! */
    CHECK_STATUS(k4_pcie_roofline_ns(UINT64_MAX, 999ULL, &ns), K4_ERR_OVERFLOW);
    CHECK_STATUS(k4_pcie_roofline_ns(100ULL, 0ULL, &ns), K4_ERR_INVALID_ARG);

    /* E. UINT64_MAX & invalid argument overflow checks. */
    in.n_tokens = UINT64_MAX;
    in.n_layers = 2ULL;
    CHECK_STATUS(k4_pcie_calc_moe_bytes(&in, &r), K4_ERR_OVERFLOW);
    in.n_tokens = 1ULL;
    in.n_layers = 1ULL;
    in.expert_weight_bytes = UINT64_MAX;
    in.miss_experts_per_layer = 2u;
    CHECK_STATUS(k4_pcie_calc_moe_bytes(&in, &r), K4_ERR_OVERFLOW);
    in.miss_experts_per_layer = 9u; /* > top_k */
    CHECK_STATUS(k4_pcie_calc_moe_bytes(&in, &r), K4_ERR_INVALID_ARG);
    CHECK_STATUS(k4_pcie_calc_moe_bytes(NULL, &r), K4_ERR_NULL_ARG);
}

static void test_ctx_auto_residency_floor(void)
{
    k4_ctx_auto_config_t c;
    k4_ctx_auto_plan_t p_det;
    k4_ctx_auto_plan_t p_att;
    const uint64_t cards[4] = {12288ULL, 16384ULL, 24576ULL, 32768ULL};
    const uint64_t exp_res[4] = {640ULL, 640ULL, 1536ULL, 1536ULL};
    size_t i;

    /* Exact card reserve boundary: 16384 vs 16385 MiB. */
    CHECK(k4_card_reserve_mib(12288ULL) == 640ULL);
    CHECK(k4_card_reserve_mib(16384ULL) == 640ULL);
    CHECK(k4_card_reserve_mib(16385ULL) == 1536ULL);
    CHECK(k4_card_reserve_mib(24576ULL) == 1536ULL);
    CHECK(k4_card_reserve_mib(32768ULL) == 1536ULL);

    /* 12 / 16 / 24 / 32 GiB residency + conservation + lazy mmproj delta. */
    for (i = 0u; i < 4u; ++i) {
        c = make_base_ctx_cfg(cards[i]);
        c.mmproj_active = 0;
        CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_OK);
        CHECK(p_det.card_reserve_mib == exp_res[i]);
        CHECK(p_det.lazy_mmproj_saved_mib == K4_DEFAULT_MMPROJ_MIB);
        CHECK(p_det.ctx_tokens % 256ULL == 0ULL);
        CHECK(p_det.kv_budget_mib >= c.kv_min_mib);
        assert_conservation(&p_det);

        c.mmproj_active = 1;
        CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_att), K4_OK);
        CHECK(p_att.lazy_mmproj_saved_mib == 0ULL);
        CHECK(p_det.usable_vram_mib - p_att.usable_vram_mib == K4_DEFAULT_MMPROJ_MIB);
        CHECK(p_det.reserved_moe_mib >= p_att.reserved_moe_mib);
        CHECK(p_det.kv_budget_mib >= p_att.kv_budget_mib);
        assert_conservation(&p_att);
    }

    /* Small MoE fits 100% on 32 GiB; extra VRAM flows to KV. */
    c = make_base_ctx_cfg(32768ULL);
    c.all_experts_mib = 4096ULL;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_OK);
    CHECK(p_det.all_experts_fit == 1);
    CHECK(p_det.reserved_moe_mib == 4096ULL);
    CHECK(p_det.expert_residency_permille == 1000u);
    assert_conservation(&p_det);

    /* Explicit floor_permille > V_after_dense: soft clamp vs strict fail-closed. */
    c = make_base_ctx_cfg(12288ULL);
    c.all_experts_mib = 19456ULL;
    c.expert_floor_permille = 750u; /* 14592 MiB > usable 11648 MiB */
    c.strict_expert_floor = 0;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_OK);
    CHECK(p_det.expert_floor_clamped == 1);
    CHECK(p_det.reserved_moe_mib == p_det.after_dense_mib);
    CHECK(p_det.kv_budget_mib == c.kv_min_mib);
    assert_conservation(&p_det);

    c.strict_expert_floor = 1;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_INSUFFICIENT_VRAM);

    /* Win11 DXGI budget clamping + usage > budget underflow refusal. */
    c = make_base_ctx_cfg(16384ULL);
    c.use_win11_dxgi = 1;
    c.dxgi_budget_mib = 14000ULL;
    c.dxgi_current_usage_mib = 4000ULL; /* remaining = 10000 < free 16384 */
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_OK);
    CHECK(p_det.usable_vram_mib == 10000ULL - 640ULL);
    assert_conservation(&p_det);

    c.dxgi_current_usage_mib = 14001ULL;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_UNDERFLOW);

    /* max_ctx_tokens cap moves surplus into unallocated_mib, conserving exact usable VRAM. */
    c = make_base_ctx_cfg(32768ULL);
    c.all_experts_mib = 4096ULL;
    c.max_ctx_tokens = 16384ULL;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_OK);
    CHECK(p_det.ctx_tokens == 16384ULL);
    CHECK(p_det.unallocated_mib > 0ULL);
    assert_conservation(&p_det);

    /* min_ctx_tokens unsatisfied -> fail closed. */
    c = make_base_ctx_cfg(12288ULL);
    c.min_ctx_tokens = 1048576ULL;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_INSUFFICIENT_VRAM);

    /* UINT64_MAX / negative-wrap / zero divisor / invalid permille fail closed. */
    c = make_base_ctx_cfg(12288ULL);
    c.total_vram_mib = UINT64_MAX;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_OVERFLOW);

    c = make_base_ctx_cfg(12288ULL);
    c.dense_weights_mib = UINT64_MAX;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_OVERFLOW);

    c = make_base_ctx_cfg(12288ULL);
    c.mmproj_mib = UINT64_MAX;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_OVERFLOW);

    c = make_base_ctx_cfg(12288ULL);
    c.bytes_per_kv_tok = 0ULL;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_INVALID_ARG);

    c = make_base_ctx_cfg(12288ULL);
    c.free_vram_mib = 12289ULL;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_INVALID_ARG);

    c = make_base_ctx_cfg(12288ULL);
    c.expert_floor_permille = 1001u;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_INVALID_ARG);

    c = make_base_ctx_cfg(12288ULL);
    c.mmproj_active = 2;
    CHECK_STATUS(k4_compute_ctx_auto_plan(&c, &p_det), K4_ERR_INVALID_ARG);

    CHECK_STATUS(k4_compute_ctx_auto_plan(NULL, &p_det), K4_ERR_NULL_ARG);
}

static void test_xcpu_link_policy_and_host_pin(void)
{
    k4_link_policy_input_t in;
    k4_link_policy_decision_t d;
    uint64_t reserve = 0ULL;
    uint64_t budget = 0ULL;

    /* 1. B70 NEO (Wave U / V3-GPU: 56.97 / 39.41 GB/s) -> FAST, XCPU=0. */
    in = make_base_link_in();
    in.h2d_bw_mbps = K4_REF_B70_NEO_H2D_MBPS;
    in.d2h_bw_mbps = K4_REF_B70_NEO_D2H_MBPS;
    in.gpu_decode_bw_mbps = 608000ULL;
    in.pcie_lanes = 16u;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.link_class == K4_LINK_FAST);
    CHECK(d.effective_bw_mbps == K4_REF_B70_NEO_D2H_MBPS);
    CHECK(d.xcpu_mode == 0);
    CHECK(d.use_pr2901_cpu_combine == 0);
    CHECK(d.keep_wc_ring_off_narrow_link == 0);

    /* 2. B580 12 GiB on PCIe 4.0 x8 (14 GB/s) w/ ~19 GiB MoE -> XCPU=0 (default!). */
    in = make_base_link_in();
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.link_class == K4_LINK_FAST);
    CHECK(d.xcpu_mode == 0);
    CHECK(d.xbuf_enabled == 1); /* 24576 >= max(16384, 12288 + 8192 = 20480) */

    /* 3. Wave U / V3-GPU RX 9060 XT (1.73 / 1.60 GB/s even on nominal Gen4 x8/x16 slot!) */
    in = make_base_link_in();
    in.h2d_bw_mbps = K4_REF_RX9060XT_CAP_H2D_MBPS;
    in.d2h_bw_mbps = K4_REF_RX9060XT_CAP_D2H_MBPS;
    in.pcie_gen = 4u;
    in.pcie_lanes = 8u;
    in.gpu_decode_bw_mbps = 512000ULL; /* > 480 GB/s still forced narrow by platform cap! */
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.link_class == K4_LINK_NARROW_CAPPED);
    CHECK(d.effective_bw_mbps == K4_REF_RX9060XT_CAP_D2H_MBPS);
    CHECK(d.xcpu_mode == 1);
    CHECK(d.use_pr2901_cpu_combine == 1);
    CHECK(d.keep_wc_ring_off_narrow_link == 1);
    CHECK((d.reason_flags & K4_REASON_MEASURED_LINK_CAP) != 0u);
    CHECK((d.reason_flags & K4_REASON_PLATFORM_CAP_OVERRIDE) != 0u);

    /* 4. PCIe 3.0 x8 (7 GB/s) on B580 w/ 1.65 MiB expert -> SLOW -> XCPU=1. */
    in = make_base_link_in();
    in.h2d_bw_mbps = 7000ULL;
    in.d2h_bw_mbps = 7000ULL;
    in.pcie_gen = 3u;
    in.pcie_lanes = 8u;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.link_class == K4_LINK_SLOW);
    CHECK(d.xcpu_mode == 1);
    CHECK(d.use_pr2901_cpu_combine == 1);
    CHECK(d.keep_wc_ring_off_narrow_link == 0);
    CHECK((d.reason_flags & K4_REASON_SLOW_LINK_SPEC_GATE) != 0u);

    /* 5. SLOW link w/ small experts (< 1.5 MiB) -> skip XCPU, stay 0. */
    in.expert_bytes = 524288ULL; /* 0.5 MiB */
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.xcpu_mode == 0);
    CHECK((d.reason_flags & K4_REASON_SMALL_EXPERT_SKIP) != 0u);

    /* 6. SLOW link w/ B70-class GPU BW (> 480 GB/s) -> skip XCPU, stay 0. */
    in.expert_bytes = 1730150ULL;
    in.gpu_decode_bw_mbps = 608000ULL;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.xcpu_mode == 0);
    CHECK((d.reason_flags & K4_REASON_FAST_GPU_SKIP) != 0u);

    /* 7. Massive host-resident MoE (200 GiB in RAM on 10 GiB VRAM) even on fast Gen4 x16! */
    in = make_base_link_in();
    in.h2d_bw_mbps = 28000ULL;
    in.d2h_bw_mbps = 28000ULL;
    in.pcie_lanes = 16u;
    in.total_moe_bytes = 200ULL * 1024ULL * 1024ULL * 1024ULL;
    in.usable_vram_mib = 10240ULL;
    in.experts_resident_in_ram = 1;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.link_class == K4_LINK_FAST);
    CHECK(d.xcpu_mode == 1);
    CHECK(d.use_pr2901_cpu_combine == 1);
    CHECK((d.reason_flags & K4_REASON_MASSIVE_HOST_MOE) != 0u);

    /* 8. Forced XCPU=1 on fast link warns Trap #11. */
    in = make_base_link_in();
    in.user_xcpu_override = 1;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.xcpu_mode == 1);
    CHECK((d.reason_flags & K4_REASON_USER_OVERRIDE) != 0u);
    CHECK((d.reason_flags & K4_REASON_WARN_TRAP11_FAST_LINK) != 0u);

    /* 9. Unknown link BW defaults strictly to XCPU=0. */
    in = make_base_link_in();
    in.link_bw_known = 0;
    in.h2d_bw_mbps = 0ULL;
    in.d2h_bw_mbps = 0ULL;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.link_class == K4_LINK_UNKNOWN);
    CHECK(d.xcpu_mode == 0);

    /* 10. PLE_WARM boundary check: 11.5 GiB table requires >= 15.5 GiB free RAM. */
    in = make_base_link_in();
    in.ple_table_bytes = (11ULL * 1024ULL + 512ULL) * 1048576ULL;
    in.free_ram_mib = 15ULL * 1024ULL + 511ULL;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.ple_warm_enabled == 0);
    CHECK(d.xbuf_enabled == 0); /* < 16 GiB */
    in.free_ram_mib = 15ULL * 1024ULL + 512ULL;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.ple_warm_enabled == 1);

    /* 11. Dense model stays XCPU=0 even on narrow link. */
    in = make_base_link_in();
    in.h2d_bw_mbps = K4_REF_RX9060XT_CAP_H2D_MBPS;
    in.d2h_bw_mbps = K4_REF_RX9060XT_CAP_D2H_MBPS;
    in.expert_bytes = 0ULL;
    in.total_moe_bytes = 0ULL;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.xcpu_mode == 0);
    CHECK((d.reason_flags & K4_REASON_DENSE_MODEL) != 0u);

    /* 12. Invalid inputs rejected. */
    in = make_base_link_in();
    in.narrow_bw_mbps = 10000ULL;
    in.pcie_bw_threshold_mbps = 10000ULL;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_ERR_INVALID_ARG);
    in = make_base_link_in();
    in.user_xcpu_override = 2;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_ERR_INVALID_ARG);
    in = make_base_link_in();
    in.d2h_bw_mbps = 0ULL;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_ERR_INVALID_ARG);

    /* 13. HostPinBudget (§5A.1 table): 16G -> <=4G, 32G -> 20G, 64G -> 49G. */
    CHECK_STATUS(k4_compute_host_pin_budget_mib(16384ULL, 20000ULL, 0ULL, &reserve, &budget), K4_OK);
    CHECK(reserve == 12288ULL && budget == 4096ULL);
    CHECK_STATUS(k4_compute_host_pin_budget_mib(32768ULL, 30000ULL, 0ULL, &reserve, &budget), K4_OK);
    CHECK(reserve == 12288ULL && budget == 20480ULL);
    CHECK_STATUS(k4_compute_host_pin_budget_mib(65536ULL, 60000ULL, 0ULL, &reserve, &budget), K4_OK);
    CHECK(reserve == 14418ULL && budget == 50176ULL); /* floor((65536-14418)/1024)*1024 = 49*1024 */
    CHECK_STATUS(k4_compute_host_pin_budget_mib(65536ULL, 60000ULL, 45056ULL, &reserve, &budget), K4_OK);
    CHECK(budget == 45056ULL);
    CHECK_STATUS(k4_compute_host_pin_budget_mib(0ULL, 100ULL, 0ULL, &reserve, &budget), K4_ERR_INVALID_ARG);
    CHECK_STATUS(k4_compute_host_pin_budget_mib(UINT64_MAX, 100ULL, 0ULL, &reserve, &budget), K4_OK);
    CHECK(reserve > 0ULL && budget == 100ULL);
    in = make_base_link_in();
    in.usable_vram_mib = UINT64_MAX;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_ERR_OVERFLOW);
    in = make_base_link_in();
    in.host_tier_mib = UINT64_MAX;
    in.ple_table_bytes = UINT64_MAX;
    CHECK_STATUS(k4_xcpu_link_policy_eval(&in, &d), K4_OK);
    CHECK(d.xbuf_enabled == 0 && d.ple_warm_enabled == 0);
}

static void test_lazy_mmproj_lifecycle(void)
{
    k4_lazy_mmproj_t m;
    k4_ctx_auto_config_t c;
    k4_ctx_auto_plan_t p_det;
    k4_ctx_auto_plan_t p_att;
    int did_attach = 0;
    int did_detach = 0;

    /* 1. Disabled (text-only) model rejects multimodal requests. */
    CHECK_STATUS(k4_lazy_mmproj_init(&m, 0ULL, 0ULL), K4_OK);
    CHECK(m.state == K4_MMPROJ_DISABLED);
    CHECK(k4_lazy_mmproj_active_vram_mib(&m) == 0ULL);
    CHECK(k4_lazy_mmproj_saved_vram_mib(&m) == 0ULL);
    CHECK_STATUS(k4_lazy_mmproj_on_request_begin(&m, K4_MODALITY_IMAGE, 8192ULL, &did_attach),
                 K4_ERR_INVALID_STATE);
    CHECK_STATUS(k4_lazy_mmproj_try_detach(&m), K4_ERR_INVALID_STATE);
    CHECK_STATUS(k4_lazy_mmproj_on_request_begin(&m, K4_MODALITY_TEXT_ONLY, 0ULL, &did_attach), K4_OK);
    CHECK(m.text_requests_served == 1ULL && did_attach == 0);

    /* 2. Default 1.4 GiB (1434 MiB) lazy lifecycle + auto-detach after 10 ticks. */
    CHECK_STATUS(k4_lazy_mmproj_init(&m, K4_DEFAULT_MMPROJ_MIB, 10ULL), K4_OK);
    CHECK(m.state == K4_MMPROJ_DETACHED);
    CHECK(k4_lazy_mmproj_active_vram_mib(&m) == 0ULL);
    CHECK(k4_lazy_mmproj_saved_vram_mib(&m) == K4_DEFAULT_MMPROJ_MIB);

    /* Text-only requests never pay VRAM tax. */
    CHECK_STATUS(k4_lazy_mmproj_on_request_begin(&m, K4_MODALITY_TEXT_ONLY, 100ULL, &did_attach), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_request_end(&m, K4_MODALITY_TEXT_ONLY), K4_OK);
    CHECK(m.state == K4_MMPROJ_DETACHED && did_attach == 0 && m.attach_count == 0ULL);

    /* Insufficient VRAM fails closed without changing state. */
    CHECK_STATUS(k4_lazy_mmproj_on_request_begin(&m, K4_MODALITY_IMAGE, K4_DEFAULT_MMPROJ_MIB - 1ULL, &did_attach),
                 K4_ERR_INSUFFICIENT_VRAM);
    CHECK(m.state == K4_MMPROJ_DETACHED && m.attach_count == 0ULL && did_attach == 0);

    /* Image request attaches once; concurrent audio request reuses attachment. */
    CHECK_STATUS(k4_lazy_mmproj_on_request_begin(&m, K4_MODALITY_IMAGE, K4_DEFAULT_MMPROJ_MIB, &did_attach), K4_OK);
    CHECK(m.state == K4_MMPROJ_ATTACHED && did_attach == 1 && m.attach_count == 1ULL);
    CHECK(k4_lazy_mmproj_active_vram_mib(&m) == K4_DEFAULT_MMPROJ_MIB);
    CHECK(k4_lazy_mmproj_saved_vram_mib(&m) == 0ULL);

    CHECK_STATUS(k4_lazy_mmproj_on_request_begin(&m, K4_MODALITY_AUDIO, 0ULL, &did_attach), K4_OK);
    CHECK(did_attach == 0 && m.attach_count == 1ULL && m.active_multimodal_inflight == 2ULL);

    /* Bridge into --ctx auto while attached vs detached. */
    c = make_base_ctx_cfg(12288ULL);
    CHECK_STATUS(k4_compute_ctx_auto_plan_with_mmproj(&c, &m, &p_att), K4_OK);
    CHECK(p_att.lazy_mmproj_saved_mib == 0ULL);
    assert_conservation(&p_att);

    /* Cannot detach while inflight (even under pressure tick!). */
    CHECK_STATUS(k4_lazy_mmproj_try_detach(&m), K4_ERR_INVALID_STATE);
    CHECK_STATUS(k4_lazy_mmproj_on_idle_tick(&m, 50ULL, 1, &did_detach), K4_OK);
    CHECK(did_detach == 0 && m.state == K4_MMPROJ_ATTACHED);

    CHECK_STATUS(k4_lazy_mmproj_on_request_end(&m, K4_MODALITY_IMAGE), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_request_end(&m, K4_MODALITY_AUDIO), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_request_end(&m, K4_MODALITY_OMNI), K4_ERR_UNDERFLOW);

    /* Idle ticks accumulate; detaches cleanly at threshold 10. */
    CHECK_STATUS(k4_lazy_mmproj_on_idle_tick(&m, 9ULL, 0, &did_detach), K4_OK);
    CHECK(did_detach == 0 && m.state == K4_MMPROJ_ATTACHED);
    CHECK_STATUS(k4_lazy_mmproj_on_idle_tick(&m, 1ULL, 0, &did_detach), K4_OK);
    CHECK(did_detach == 1 && m.state == K4_MMPROJ_DETACHED && m.detach_count == 1ULL);

    CHECK_STATUS(k4_compute_ctx_auto_plan_with_mmproj(&c, &m, &p_det), K4_OK);
    CHECK(p_det.lazy_mmproj_saved_mib == K4_DEFAULT_MMPROJ_MIB);
    CHECK(p_det.usable_vram_mib - p_att.usable_vram_mib == K4_DEFAULT_MMPROJ_MIB);
    assert_conservation(&p_det);

    /* Double-detach rejected; pressure override detaches immediately when idle. */
    CHECK_STATUS(k4_lazy_mmproj_try_detach(&m), K4_ERR_NOT_ATTACHED);
    CHECK_STATUS(k4_lazy_mmproj_on_request_begin(&m, K4_MODALITY_OMNI, 2048ULL, &did_attach), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_request_end(&m, K4_MODALITY_OMNI), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_idle_tick(&m, 1ULL, 1, &did_detach), K4_OK);
    CHECK(did_detach == 1 && m.detach_count == 2ULL);

    /* Overflow rejection on init and idle tick. */
    CHECK_STATUS(k4_lazy_mmproj_init(&m, UINT64_MAX, 0ULL), K4_ERR_OVERFLOW);
    CHECK_STATUS(k4_lazy_mmproj_init(&m, K4_DEFAULT_MMPROJ_MIB, 0ULL), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_request_begin(&m, K4_MODALITY_IMAGE, 2048ULL, NULL), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_request_end(&m, K4_MODALITY_IMAGE), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_idle_tick(&m, UINT64_MAX, 0, NULL), K4_OK);
    CHECK_STATUS(k4_lazy_mmproj_on_idle_tick(&m, 1ULL, 0, NULL), K4_ERR_OVERFLOW);
}

int main(void)
{
    test_status_strings();
    test_pr2901_combine_oracle();
    test_pr2901_pcie_bytes();
    test_ctx_auto_residency_floor();
    test_xcpu_link_policy_and_host_pin();
    test_lazy_mmproj_lifecycle();

    printf("test_k4_moe_streaming: %llu checks, %llu failures\n",
           (unsigned long long)g_checks, (unsigned long long)g_failures);
    return (g_failures == 0ULL) ? EXIT_SUCCESS : EXIT_FAILURE;
}
