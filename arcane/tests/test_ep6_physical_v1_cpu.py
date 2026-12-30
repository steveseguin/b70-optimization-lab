#!/usr/bin/env python3
"""CPU regression test for EP6 physical-v1 calibration provenance & frozen replay invariance (#699).

Verifies:
1. Frozen data/ideal-profiles/ep6.mjs, feedback.py, SHA256SUMS, and committed historical
   replay sequence/gaps JSONs stay 100% byte-identical and pass reference.py verify,
   ep6.mjs check, and feedback.py check unchanged.
2. Versioned data/ideal-profiles/ep6-physical-v1.mjs records its actual source SHA-256
   (never hardcoding frozen ep6.mjs's digest), formulaVersion='physical-v1', and
   ratesSha256 / requestSha256 / stderrSha256 trace identity into a separate namespace.
3. 2x repeat determinism (byte-identical outputs & matching hashes), stage-sum conservation,
   M1-M4 individual and combined effects matching the Wave-44 study floors, and held-out
   lengths/rates boundary checks (M3 > 16 MiB L2 spill-back to DRAM, M1 M < 160 threshold).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
IDEAL = REPO_ROOT / "data" / "ideal-profiles"
REPLAYS_ROOT = REPO_ROOT / "data" / "inference-results" / "ep6"
FROZEN_EP6_SHA = "03fbd8fcc1ca75561c534f1a7641eba3166c6ca7747e40dc8491eb29b51fab0c"
FROZEN_FEEDBACK_SHA = "36d5fba39cffb1fa0900937a2f8a25064d9f5f9445c209622fa16444b72574e0"
STUDY_REPLAYS = ("f72e2201115fce7e", "5505592143a60f83")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True)


def _stage_map(gaps: dict) -> dict[str, dict]:
    return {row["stage"]: row for row in gaps["stages"]}


class Ep6PhysicalV1CalibrationTests(unittest.TestCase):
    def test_frozen_calculators_and_historical_replays_unchanged(self) -> None:
        self.assertEqual(_sha256(IDEAL / "ep6.mjs"), FROZEN_EP6_SHA)
        self.assertEqual(_sha256(IDEAL / "feedback.py"), FROZEN_FEEDBACK_SHA)

        ref = _run([sys.executable, "-B", str(IDEAL / "reference.py"), "verify"])
        ref_out = json.loads(ref.stdout)
        self.assertEqual(ref_out["status"], "ok")
        self.assertGreaterEqual(ref_out["checked_files"], 100)

        ep6_chk = _run(["node", str(IDEAL / "ep6.mjs"), "check"])
        self.assertIn("EP6 directory, placement and budgets verified", ep6_chk.stdout)

        fb_chk = _run([sys.executable, "-B", str(IDEAL / "feedback.py"), "check", str(REPO_ROOT / "data" / "inference-results")])
        self.assertIn("EP6 comparisons", fb_chk.stdout)

        for rid in STUDY_REPLAYS:
            for mode in ("lossless", "balanced"):
                seq = json.loads((REPLAYS_ROOT / rid / mode / "sequence.json").read_text(encoding="utf-8"))
                gaps = json.loads((REPLAYS_ROOT / rid / f"{mode}.gaps.json").read_text(encoding="utf-8"))
                self.assertEqual(seq["calculatorSha256"], FROZEN_EP6_SHA)
                self.assertEqual(gaps["calculatorSha256"], FROZEN_EP6_SHA)

    def test_physical_v1_provenance_repeat_determinism_and_conservation(self) -> None:
        calc_path = IDEAL / "ep6-physical-v1.mjs"
        actual_sha = _sha256(calc_path)
        self.assertNotEqual(actual_sha, FROZEN_EP6_SHA)

        with tempfile.TemporaryDirectory(prefix="ep6_phys_v1_") as td:
            root = Path(td)
            for rid in STUDY_REPLAYS:
                replay_dir = REPLAYS_ROOT / rid
                out1 = root / f"{rid}_run1"
                out2 = root / f"{rid}_run2"
                _run(["node", str(calc_path), "replay", str(replay_dir), str(out1)])
                _run(["node", str(calc_path), "replay", str(replay_dir), str(out2)])

                m1 = json.loads((out1 / "manifest.physical-v1.json").read_text(encoding="utf-8"))
                m2 = json.loads((out2 / "manifest.physical-v1.json").read_text(encoding="utf-8"))
                self.assertEqual(m1, m2)
                self.assertEqual(m1["formulaVersion"], "physical-v1")
                self.assertEqual(m1["calculatorSha256"], actual_sha)
                self.assertEqual(m1["baselineCalculatorSha256"], FROZEN_EP6_SHA)

                for fname, meta in m1["files"].items():
                    b1 = (out1 / fname).read_bytes()
                    b2 = (out2 / fname).read_bytes()
                    self.assertEqual(b1, b2, f"non-deterministic calibrated output {rid}/{fname}")
                    self.assertEqual(hashlib.sha256(b1).hexdigest(), meta["sha256"])

                for mode in ("lossless", "balanced"):
                    seq = json.loads((out1 / f"{mode}.physical-v1.sequence.json").read_text(encoding="utf-8"))
                    gaps = json.loads((out1 / f"{mode}.physical-v1.gaps.json").read_text(encoding="utf-8"))
                    self.assertEqual(seq["schema"], "mlbottleneck.ep6-sequence.physical-v1")
                    self.assertEqual(gaps["schema"], "mlbottleneck.ep6-stage-gaps.physical-v1")
                    self.assertEqual(seq["calculatorSha256"], actual_sha)
                    self.assertEqual(gaps["calculatorSha256"], actual_sha)
                    self.assertEqual(seq["baselineCalculatorSha256"], FROZEN_EP6_SHA)
                    self.assertEqual(gaps["ratesSha256"], seq["ratesSha256"])
                    self.assertEqual(gaps["requestSha256"], seq["requestSha256"])
                    self.assertEqual(len(gaps["stderrSha256"]), 64)
                    # Stage-sum conservation on every call.
                    for call in seq["calls"]:
                        stage_sum = sum(call["stages"].values())
                        self.assertLess(abs(stage_sum - call["serialUs"]), 1e-3,
                                        f"stage-sum conservation violated in {rid}/{mode}/{call['id']}")

    def test_m1_to_m4_individual_and_combined_and_before_exact_parity(self) -> None:
        calc_path = IDEAL / "ep6-physical-v1.mjs"
        rid = STUDY_REPLAYS[0]
        replay_dir = REPLAYS_ROOT / rid

        with tempfile.TemporaryDirectory(prefix="ep6_phys_v1_variants_") as td:
            root = Path(td)
            variants: dict[str, dict[str, dict]] = {}
            for variant in ("before", "m1", "m2", "m3", "m4", "physical-v1"):
                out = root / variant
                _run(["node", str(calc_path), "--variant", variant, "replay", str(replay_dir), str(out)])
                variants[variant] = {
                    mode: json.loads((out / f"{mode}.physical-v1.gaps.json").read_text(encoding="utf-8"))
                    for mode in ("lossless", "balanced")
                }

            # 'before' variant matches committed frozen gaps to 0.0000 ms across all stages.
            for mode in ("lossless", "balanced"):
                committed = _stage_map(json.loads((replay_dir / f"{mode}.gaps.json").read_text(encoding="utf-8")))
                before = _stage_map(variants["before"][mode])
                for stage, row in committed.items():
                    for key in ("observedMs", "modeledMs", "gapMs", "modelPrefillMs", "modelVerifyMs", "modelSingleMs"):
                        self.assertAlmostEqual(before[stage][key], row[key], places=4,
                                               msg=f"before mismatch {mode}/{stage}/{key}")

            # M1: HC stream activation R/W bytes (+60.3871 ms on hc_norm in both modes).
            for mode in ("lossless", "balanced"):
                self.assertAlmostEqual(_stage_map(variants["m1"][mode])["hc_norm"]["modeledMs"], 68.6692, places=3)
                self.assertAlmostEqual(_stage_map(variants["physical-v1"][mode])["hc_norm"]["modeledMs"], 68.6692, places=3)

            # M2: Lossless exact 0-ULP FLOP/instr ceilings; Balanced & F32/BF16 stages untouched.
            m2_ll = _stage_map(variants["m2"]["lossless"])
            self.assertAlmostEqual(m2_ll["wo_ab"]["modeledMs"], 972.0287, places=3)
            self.assertAlmostEqual(m2_ll["qkv_proj"]["modeledMs"], 658.1475, places=3)
            self.assertAlmostEqual(m2_ll["shexp"]["modeledMs"], 466.5788, places=3)
            self.assertAlmostEqual(m2_ll["handoff_engram"]["modeledMs"], 114.7873, places=3)
            self.assertAlmostEqual(m2_ll["mla_attn"]["modeledMs"], 509.7149, places=3)
            self.assertAlmostEqual(m2_ll["commit_src"]["modeledMs"], 4.1208, places=4)
            self.assertAlmostEqual(m2_ll["router_top6"]["modeledMs"], 16.5307, places=4)
            # Balanced untouched by M2.
            self.assertEqual(variants["m2"]["balanced"]["stages"], variants["before"]["balanced"]["stages"])

            # M3: Balanced L2-resident KV traffic; Lossless untouched by M3.
            self.assertAlmostEqual(_stage_map(variants["m3"]["balanced"])["mla_attn"]["modeledMs"], 29.3725, places=3)
            self.assertEqual(variants["m3"]["lossless"]["stages"], variants["before"]["lossless"]["stages"])

            # M4: Balanced 6400 B/tok pull; Lossless untouched by M4.
            self.assertAlmostEqual(_stage_map(variants["m4"]["balanced"])["ep_moe"]["modeledMs"], 392.7609, places=3)
            self.assertEqual(variants["m4"]["lossless"]["stages"], variants["before"]["lossless"]["stages"])

            # Combined physical-v1 preserves all 4 simultaneously.
            all4_ll = _stage_map(variants["physical-v1"]["lossless"])
            all4_bal = _stage_map(variants["physical-v1"]["balanced"])
            self.assertAlmostEqual(all4_ll["hc_norm"]["modeledMs"], 68.6692, places=3)
            self.assertAlmostEqual(all4_ll["wo_ab"]["modeledMs"], 972.0287, places=3)
            self.assertAlmostEqual(all4_bal["hc_norm"]["modeledMs"], 68.6692, places=3)
            self.assertAlmostEqual(all4_bal["mla_attn"]["modeledMs"], 29.3725, places=3)
            self.assertAlmostEqual(all4_bal["ep_moe"]["modeledMs"], 392.7609, places=3)

    def test_held_out_lengths_and_rates_boundaries(self) -> None:
        calc_path = IDEAL / "ep6-physical-v1.mjs"
        rates_base = json.loads((REPLAYS_ROOT / STUDY_REPLAYS[0] / "rates.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory(prefix="ep6_phys_v1_heldout_") as td:
            root = Path(td)
            # Held-out 1: prefillChunk=128 (< hcStreamMinM=160) -> M1 must add 0 ms to hc_norm.
            r_small = {
                "mode": "balanced", "inputTokens": 512, "outputTokens": 8,
                "prefillChunk": 128, "rowCone": True, "steps": None,
            }
            (root / "rates.json").write_text(json.dumps(rates_base), encoding="utf-8")
            (root / "req_small.json").write_text(json.dumps(r_small), encoding="utf-8")
            _run(["node", str(calc_path), "--variant", "before", "sequence",
                  str(root / "rates.json"), str(root / "req_small.json"), str(root / "small_before.json")])
            _run(["node", str(calc_path), "--variant", "m1", "sequence",
                  str(root / "rates.json"), str(root / "req_small.json"), str(root / "small_m1.json")])
            sb = json.loads((root / "small_before.json").read_text(encoding="utf-8"))
            sm1 = json.loads((root / "small_m1.json").read_text(encoding="utf-8"))
            self.assertEqual(sb["prefill"]["serialUs"], sm1["prefill"]["serialUs"])

            # Held-out 2: inputTokens=16384 (16384 * 1280 B = 20 MiB > 16 MiB L2 budget) ->
            # tail chunks above 16 MiB revert to DRAM memoryGBs (M3 does NOT discount >16 MiB chunks).
            r_long = {
                "mode": "balanced", "inputTokens": 16384, "outputTokens": 4,
                "prefillChunk": 512, "rowCone": True, "steps": None,
            }
            (root / "req_long.json").write_text(json.dumps(r_long), encoding="utf-8")
            _run(["node", str(calc_path), "--variant", "before", "sequence",
                  str(root / "rates.json"), str(root / "req_long.json"), str(root / "long_before.json")])
            _run(["node", str(calc_path), "--variant", "m3", "sequence",
                  str(root / "rates.json"), str(root / "req_long.json"), str(root / "long_m3.json")])
            lb = json.loads((root / "long_before.json").read_text(encoding="utf-8"))
            lm3 = json.loads((root / "long_m3.json").read_text(encoding="utf-8"))
            # Final plain decode calls at context >= 16384 (>16 MiB) must match DRAM baseline identically.
            self.assertAlmostEqual(lm3["calls"][-1]["stages"]["mla_attn"],
                                   lb["calls"][-1]["stages"]["mla_attn"], places=4)
            # Early prefill chunk at context=0 (<=16 MiB) IS discounted by M3.
            self.assertLess(lm3["calls"][0]["stages"]["mla_attn"], lb["calls"][0]["stages"]["mla_attn"])

            # Held-out 3: perturbed memoryGBs updates ratesSha256 and preserves stage-sum conservation.
            rates_pert = dict(rates_base)
            rates_pert["memoryGBs"] = [x * 0.8 for x in rates_base["memoryGBs"]]
            (root / "rates_pert.json").write_text(json.dumps(rates_pert), encoding="utf-8")
            _run(["node", str(calc_path), "--variant", "physical-v1", "sequence",
                  str(root / "rates_pert.json"), str(root / "req_small.json"), str(root / "pert.json")])
            sp = json.loads((root / "pert.json").read_text(encoding="utf-8"))
            self.assertNotEqual(sp["ratesSha256"], sb["ratesSha256"])
            for call in sp["calls"]:
                self.assertLess(abs(sum(call["stages"].values()) - call["serialUs"]), 1e-3)


if __name__ == "__main__":
    unittest.main()
