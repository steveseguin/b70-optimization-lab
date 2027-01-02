#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""
test_moe_footprint_cost.py — Pure Python 3 stdlib unittest suite for
moe_footprint_cost.py (arXiv:2612.32635).
"""

from __future__ import annotations

import json
import math
import unittest

import moe_footprint_cost as mfc


class TestDraftTreeAndZipf(unittest.TestCase):
    def test_tree_validation(self) -> None:
        t = mfc.DraftTree("ok", (-1, 0, 0, 1))
        self.assertEqual(t.width, 4)
        self.assertEqual(t.depths, (0, 1, 1, 2))
        self.assertEqual(t.max_depth, 2)
        self.assertEqual(t.is_first_child, (False, True, False, True))

        with self.assertRaises(ValueError):
            mfc.DraftTree("bad_root", (0, 0))
        with self.assertRaises(ValueError):
            mfc.DraftTree("bad_parent", (-1, 2))

    def test_zipf_sum_exact_and_uniform_identity(self) -> None:
        q_unif = mfc.zipf_inclusion_probs(256, 8, 0.0)
        self.assertEqual(len(q_unif), 256)
        self.assertAlmostEqual(sum(q_unif), 8.0, places=12)
        self.assertAlmostEqual(q_unif[0], 8.0 / 256.0, places=12)
        self.assertAlmostEqual(q_unif[-1], 8.0 / 256.0, places=12)

        q_zipf = mfc.zipf_inclusion_probs(256, 8, 1.1)
        self.assertAlmostEqual(sum(q_zipf), 8.0, places=10)
        self.assertGreater(q_zipf[0], q_zipf[10])
        self.assertGreater(q_zipf[10], q_zipf[-1])
        self.assertTrue(all(0.0 < qi <= 1.0 for qi in q_zipf))

        # Extreme skew caps top experts at 1.0 while conserving sum == k.
        q_extreme = mfc.zipf_inclusion_probs(128, 8, 4.0)
        self.assertAlmostEqual(sum(q_extreme), 8.0, places=10)
        self.assertEqual(q_extreme[0], 1.0)


class TestUniqueExpertsFootprint(unittest.TestCase):
    def setUp(self) -> None:
        self.qwen4 = mfc.ARCANE_MOE_SPECS["Qwen4-35B-A3B"]
        self.d3 = mfc.DraftTree(
            "d3tree_16", (-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9)
        )
        self.chain16 = mfc.DraftTree("chain_16", tuple([-1] + list(range(15))))
        self.wide16 = mfc.DraftTree(
            "wide_16", (-1, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
        )

    def test_single_token_equals_k_exactly(self) -> None:
        ar1 = mfc.DraftTree("ar_1", (-1,))
        for alpha in (0.0, 0.5, 1.0, 1.5):
            r = mfc.RoutingAssumptions(zipf_alpha=alpha, rho_depth=0.4, rho_sibling=0.3)
            u = mfc.unique_experts_expected(self.qwen4, ar1, 1, r)
            self.assertAlmostEqual(u, float(self.qwen4.active_experts), places=10)

    def test_uniform_indep_matches_exact_coupon_collector(self) -> None:
        r0 = mfc.RoutingAssumptions(zipf_alpha=0.0, rho_depth=0.0, rho_sibling=0.0, rho_batch=0.0)
        for b in (1, 2, 4, 8):
            u_fp = mfc.unique_experts_expected(self.qwen4, self.d3, b, r0)
            u_cc = mfc.unique_experts_uniform_cc(
                self.qwen4.num_experts, self.qwen4.active_experts, b * self.d3.width
            )
            self.assertAlmostEqual(u_fp, u_cc, places=10)

    def test_bounds_and_monotonicity(self) -> None:
        r = mfc.RoutingAssumptions(zipf_alpha=0.85, rho_depth=0.30, rho_sibling=0.25)
        prev = 0.0
        for b in (1, 2, 4, 8, 16, 32):
            u = mfc.unique_experts_expected(self.qwen4, self.d3, b, r)
            self.assertGreaterEqual(u, self.qwen4.active_experts)
            self.assertLessEqual(u, min(self.qwen4.num_experts, self.qwen4.active_experts * b * self.d3.width))
            self.assertGreater(u, prev)
            prev = u

        # Schur-concavity: stronger Zipf skew strictly shrinks E[U].
        u_a0 = mfc.unique_experts_expected(
            self.qwen4, self.d3, 4, mfc.RoutingAssumptions(zipf_alpha=0.0, rho_depth=0.2, rho_sibling=0.2)
        )
        u_a1 = mfc.unique_experts_expected(
            self.qwen4, self.d3, 4, mfc.RoutingAssumptions(zipf_alpha=1.0, rho_depth=0.2, rho_sibling=0.2)
        )
        self.assertLess(u_a1, u_a0)

        # Correlation reduces footprint; wider tree shares more than chain when rho_sibling > 0.
        r_corr = mfc.RoutingAssumptions(zipf_alpha=0.85, rho_depth=0.25, rho_sibling=0.40)
        u_chain = mfc.unique_experts_expected(self.qwen4, self.chain16, 2, r_corr)
        u_wide = mfc.unique_experts_expected(self.qwen4, self.wide16, 2, r_corr)
        self.assertLess(u_wide, u_chain)

        # Shared-prefix cross-batch correlation shrinks footprint vs independent requests.
        u_indep = mfc.unique_experts_expected(
            self.qwen4, self.d3, 8, mfc.RoutingAssumptions(zipf_alpha=0.85, rho_batch=0.0)
        )
        u_shared = mfc.unique_experts_expected(
            self.qwen4, self.d3, 8, mfc.RoutingAssumptions(zipf_alpha=0.85, rho_batch=0.5)
        )
        self.assertLess(u_shared, u_indep)

    def test_monte_carlo_agrees_with_analytic_uniform_and_tracks_skew(self) -> None:
        # Exact agreement under uniform independent routing
        r0 = mfc.RoutingAssumptions(zipf_alpha=0.0, rho_depth=0.0, rho_sibling=0.0, rho_batch=0.0)
        analytic = mfc.unique_experts_expected(self.qwen4, self.d3, 2, r0)
        mc_mean, mc_se = mfc.simulate_unique_experts_mc(
            self.qwen4, self.d3, 2, r0, trials=300, seed=12345
        )
        self.assertLess(abs(mc_mean - analytic), max(3.5 * mc_se, 3.0))

        # Directional check with Zipf + correlation: MC drops strongly below uniform independent CC.
        rc = mfc.RoutingAssumptions(zipf_alpha=0.85, rho_depth=0.30, rho_sibling=0.25)
        mc_corr, _ = mfc.simulate_unique_experts_mc(
            self.qwen4, self.d3, 2, rc, trials=250, seed=54321
        )
        self.assertLess(mc_corr, mc_mean * 0.85)


class TestCostModelFitAndRecommendations(unittest.TestCase):
    def test_all_four_arcane_specs_and_honesty_tags(self) -> None:
        expected = {
            "Qwen4-35B-A3B",
            "Agent-Venus-35BA3B",
            "Agnes-3.1-Flash",
            "DeepSeek-V4.1-Flash-1214",
        }
        self.assertEqual(set(mfc.ARCANE_MOE_SPECS.keys()), expected)
        self.assertEqual(mfc.ARCANE_MOE_SPECS["Agnes-3.1-Flash"].num_layers, 48)
        self.assertEqual(mfc.ARCANE_MOE_SPECS["Agent-Venus-35BA3B"].num_experts, 256)
        self.assertEqual(mfc.ARCANE_MOE_SPECS["Agent-Venus-35BA3B"].active_experts, 8)
        ds = mfc.ARCANE_MOE_SPECS["DeepSeek-V4.1-Flash-1214"]
        self.assertIn("num_experts", ds.unverified_fields)
        self.assertIn("active_experts", ds.unverified_fields)
        self.assertIn("MODEL_ASSUMPTION", ds.source_note)

    def test_footprint_beats_linear_r2_and_collapses_width_cost(self) -> None:
        hw = mfc.HARDWARE_PROFILES["4x_b70"]
        routing = mfc.RoutingAssumptions()
        for name in mfc.ARCANE_MOE_SPECS:
            spec = mfc.ARCANE_MOE_SPECS[name]
            fit = mfc.fit_cost_models(spec, hw, routing)
            r2_lin = fit["linear_model"]["r2"]
            r2_fp = fit["footprint_model"]["r2"]
            red_pct = fit["residual_token_width_cost_reduction_pct"]
            self.assertGreater(r2_fp, r2_lin)
            self.assertGreaterEqual(r2_fp, 0.95)
            self.assertGreaterEqual(red_pct, 50.0)

    def test_recommendation_and_zero_regression_under_slo(self) -> None:
        hw = mfc.HARDWARE_PROFILES["4x_b70"]
        routing = mfc.RoutingAssumptions()
        report = mfc.build_report(
            list(mfc.ARCANE_MOE_SPECS.keys()), "4x_b70", routing, run_mc_check=True, mc_trials=80
        )
        # Validate JSON roundtrip cleanly.
        encoded = json.dumps(report)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["schema"], "arcane.moe_footprint_cost.v1")
        for name in mfc.ARCANE_MOE_SPECS:
            rec = decoded["models"][name]["recommendation"]
            self.assertGreaterEqual(rec["speedup_vs_static_plateau"], 1.0)
            self.assertGreaterEqual(rec["speedup_vs_linear_picker"], 1.0)
            self.assertIn("mc_cross_check_d3tree16_b4", decoded["models"][name])

        # Tight latency cap returns either a valid smaller batch/tree or clean error dict.
        tight_rec = mfc.recommend_optimal_config(
            mfc.ARCANE_MOE_SPECS["Qwen4-35B-A3B"],
            mfc.HARDWARE_PROFILES["1x_b580_tight"],
            routing,
            max_itl_ms=1.0,
        )
        self.assertIn("error", tight_rec)


    def test_no_regression_when_hardware_lacks_headroom(self) -> None:
        hw_tight = mfc.HARDWARE_PROFILES["1x_b580_tight"]
        routing = mfc.RoutingAssumptions()
        spec = mfc.ARCANE_MOE_SPECS["Qwen4-35B-A3B"]
        fit = mfc.fit_cost_models(spec, hw_tight, routing)
        rec = mfc.recommend_optimal_config(spec, hw_tight, routing, fit_result=fit)
        self.assertGreaterEqual(rec["speedup_vs_static_plateau"], 1.0)
        self.assertGreaterEqual(rec["speedup_vs_linear_picker"], 1.0)
        self.assertTrue(math.isfinite(rec["optimal_footprint"]["goodput_tok_per_s"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
