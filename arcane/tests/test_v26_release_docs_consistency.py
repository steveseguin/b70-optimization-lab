#!/usr/bin/env python3
"""Issue #683 consistency gate for archival Arcane v2.6 release notes and receipts.

Verifies:
1. Archival artifact hashes, byte sizes, zeinfo counts, and timestamp remain completely untouched.
2. Reproducible 1M lossy FP4 CLI recipe includes `--spec 0`.
3. Configured/allocated context windows (2M / 1M / 512K / 256K) are clearly distinguished from
   observed prompt tokens fed (16,432 / 32,816 / 65,584) and 8-token/EOS decode probes.
4. Failed W36 Balanced (`wide_cone_cold_bal_abba`) and W37 single-slot (`bal_row_cone_s1_abba`)
   stage gates are preserved truthfully alongside passing W37 4-slot WC and W38 ramp gates.
5. Compressed-KV-only 3.60x scope, 4-arm mixed-cache FastLoader scope, W2W `HEAD_FAST_LL=0`
   benchmark condition, and published release status are consistent across Markdown and JSON.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
NOTES_MD = ROOT / "docs" / "release-notes" / "arcane-v2.6-universal.md"
RECEIPTS_JSON = ROOT / "docs" / "release-notes" / "arcane-v2.6-universal-release-receipts.json"


class V26ReleaseDocsConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.md = NOTES_MD.read_text(encoding="utf-8")
        cls.data = json.loads(RECEIPTS_JSON.read_text(encoding="utf-8"))

    def test_archival_checksums_and_timestamps_untouched(self) -> None:
        d = self.data
        self.assertEqual(d["timestamp_utc"], "2026-12-26T23:32:24Z")
        self.assertEqual(d["commit"], "b9cb55b998")
        self.assertEqual(d["commit_full"], "b9cb55b998e27f9c65ec0451b4b6707345ec188e")
        self.assertEqual(d["asset"]["bytes"], 87585748)
        self.assertEqual(
            d["asset"]["sha256"],
            "832bcbda7534aeea77d2e48688bd3759a70ae9b2e4a0a63792da591b5a972723",
        )
        self.assertEqual(
            d["manifest"]["sha256"],
            "4871515a1f89441007e1e45b18c298f352086cde461d4df2210260bf42b2adc4",
        )
        self.assertEqual(
            d["binaries"]["arcane"]["sha256"],
            "08eebe1050426c7731fa83a27f4ee74d4cf859096a6067a95d1188a696f17fec",
        )
        self.assertEqual(d["binaries"]["arcane"]["zeinfo"]["kernels"], 5960)
        self.assertEqual(d["binaries"]["arcane"]["zeinfo"]["spills"], 6)
        self.assertEqual(d["total_new_gpu_faults"], 0)

    def test_published_status_reconciled(self) -> None:
        state = self.data["release_state"].lower()
        self.assertIn("published", state)
        self.assertNotIn("not yet published", state)
        self.assertNotIn("gh release create pending", state)

    def test_reproducible_1m_fp4_recipe_includes_spec_0(self) -> None:
        expected_cmd = (
            "b70 serve deepseek-v4.1-flash-1214 --cards 0,1,2,3,4,5 "
            "--quality balanced --kv fp4 --ctx 1048576 --spec 0"
        )
        self.assertIn(expected_cmd, self.md)
        longctx = self.data["dsv41_wave35_to_38_wide_and_longctx"]["opt_in_kv_fp4_longctx_lossy_fp4_kv"]
        self.assertEqual(longctx["reproducible_cli_spec_flag"], "--spec 0")

    def test_configured_capacity_vs_observed_prompt_tokens(self) -> None:
        self.assertNotIn("`2M` resident context", self.md)
        self.assertIn("allocated context capacity", self.md)
        self.assertIn("not `2M` populated prompt tokens", self.md)
        self.assertIn("`65,584` observed prompt tokens fed", self.md)
        self.assertIn("`32,816` observed prompt tokens fed", self.md)
        self.assertIn("`16,432` observed prompt tokens fed", self.md)
        self.assertIn("`8`-token/EOS", self.md)
        self.assertIn("short `17*23=391` smoke", self.md)

        wide = self.data["dsv41_wave35_to_38_wide_and_longctx"]["s128_wide_serving_lossy_fp4_kv"]
        self.assertIn("allocated", wide["w35_s128_fp4_ctx16384_capacity_note"].lower())
        longctx = self.data["dsv41_wave35_to_38_wide_and_longctx"]["opt_in_kv_fp4_longctx_lossy_fp4_kv"]
        self.assertEqual(longctx["probes"]["256K"]["prompt_tokens_fed"], 65584)
        self.assertEqual(longctx["probes"]["512K"]["prompt_tokens_fed"], 32816)
        self.assertEqual(longctx["probes"]["1M"]["prompt_tokens_fed"], 16432)
        for label in ("256K", "512K", "1M"):
            self.assertEqual(longctx["probes"][label]["out_tokens"], 8)
        self.assertIn("3,200 B/tok", longctx["kv_size_reduction_scope"])
        self.assertIn("compressed KV only", longctx["kv_size_reduction_scope"])
        self.assertIn("3,200 B/tok", self.md)
        self.assertIn("smaller compressed KV only", self.md)

    def test_w36_and_w37_gate_booleans_preserved(self) -> None:
        cone = self.data["dsv41_wave35_to_38_wide_and_longctx"]["issue_641_wide_causal_cone_and_wr_wc"]
        self.assertIs(cone["w36_wide_cone_ll_stage_gate_ok"], True)
        self.assertIs(cone["w36_wide_cone_bal_stage_gate_ok"], False)
        self.assertIn("W36 stage gate `FAIL`", self.md)

        w38 = self.data["dsv41_wave35_to_38_wide_and_longctx"]["w38_balanced_row_cone_and_defaults_lossy_balanced"]
        self.assertIs(w38["w37_bal_row_cone_s1_abba_stage_gate_ok"], False)
        self.assertIs(w38["w37_bal_row_cone_w4_wc_stage_gate_ok"], True)
        self.assertIs(w38["w38_bal_ramp256_abba_ok"], True)
        self.assertIn("W37 harness stage gate `FAIL`", self.md)

    def test_muse_fastloader_and_w2w_head_fast_ll_scope(self) -> None:
        muse = self.data["muse_glimmer_15_30b_wave2b_to_2z"]
        arms = muse["w2r_fastloader_arms_s"]
        self.assertAlmostEqual(arms["pos0_prewarmed_legacy"], 4.61)
        self.assertAlmostEqual(arms["pos1_cold_fastloader"], 8.138)
        self.assertAlmostEqual(arms["pos2_cold_fastloader"], 8.199)
        self.assertAlmostEqual(arms["pos3_cold_legacy_fadv_dontneed"], 34.309)
        self.assertAlmostEqual(arms["mixed_abba_ratio_x"], 2.382)
        self.assertIn("4.61 s", self.md)
        self.assertIn("8.138 s", self.md)
        self.assertIn("8.199 s", self.md)
        self.assertIn("34.309 s", self.md)
        self.assertIn("mixed warm/cold abba", self.md.lower())
        self.assertIn("B70_MUSE_DF2_HEAD_FAST_LL=0", self.md)
        self.assertIn("B70_MUSE_DF2_HEAD_FAST_LL=0", muse["w2w_simtxmx_ahead_0ulp"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
