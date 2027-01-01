#!/usr/bin/env python3
"""Unit tests for the 6-axis B70 production-envelope benchmark harness."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_b70_prod_envelope as bench  # noqa: E402


class TestBenchB70ProdEnvelope(unittest.TestCase):
    def test_52_quality_prompts_unique_and_nonempty(self) -> None:
        prompts = bench.build_52_quality_prompts()
        self.assertEqual(len(prompts), 52)
        ids = [p["id"] for p in prompts]
        self.assertEqual(len(set(ids)), 52)
        for p in prompts:
            self.assertTrue(p["prompt"])
            self.assertTrue(p["expect"])

    def test_mock_self_test_exercises_all_six_axes_and_writes_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "envelope.json"
            out_md = Path(td) / "envelope.md"
            rc = bench.main([
                "--mock",
                "--slots", "4",
                "--ctx", "4096",
                "--quality-limit", "52",
                "--out-json", str(out_json),
                "--out-md", str(out_md),
            ])
            self.assertEqual(rc, 0)
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(doc["mode"], "mock")
            b = doc["backends"][0]
            self.assertEqual(b["axis2_burst_throughput"]["ok_count"], 4)
            self.assertGreater(b["axis2_burst_throughput"]["aggregate_tok_per_s"], 0)
            self.assertEqual(len(b["axis3_burst_ttft"]["per_slot_ttft_s"]), 4)
            self.assertTrue(b["axis4_cold_start"]["ok"])
            self.assertEqual(b["axis5_quality"]["passed"], 52)
            self.assertEqual(b["axis5_quality"]["total"], 52)
            self.assertTrue(b["dropin_endpoints"]["slots"]["ok"])
            self.assertTrue(b["dropin_endpoints"]["tokenize"]["ok"])
            self.assertTrue(b["dropin_endpoints"]["apply_template"]["ok"])
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("mock-arcane", md)
            self.assertIn("52/52", md)


if __name__ == "__main__":
    unittest.main()
