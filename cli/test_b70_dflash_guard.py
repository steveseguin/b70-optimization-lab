"""Guard against labeling a DFlash-2 benchmark as MTP."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import bench_qwen4_localmaxxing as lmx


def result_fixture():
    rows = [
        {
            "prompt_sha256": f"{i:064x}",
            "output_sha256": f"{i + 1:064x}",
            "prompt_class": f"class-{i % 6}",
            "prompt_tokens": 80,
            "completion_tokens": 512,
            "cached_tokens": 0,
            "usage_reported": True,
            "tok_s_1_100_intervals_after_ttft": 100.0,
            "stream_done_received": True,
            "stream_error_received": False,
            "finish_reasons": ["length"],
        }
        for i in range(12)
    ]
    return {
        "model": "qwen4-35b-a3b",
        "max_tokens": 512,
        "metric_tokens": 100,
        "realistic_final_gate": lmx.evaluate_promotion_gate(
            rows=rows, suite_prompt_count=12, max_tokens=512, metric_tokens=100
        ),
        "summary": {
            "class_balanced_tok_s_1_100_intervals_after_ttft": lmx.compute_class_balanced_metric(rows),
            "tok_s_wall_full": {"median": 90.0},
            "ttft_ms": {"median": 35.0},
        },
        "rows": rows,
    }


class TestQwen4SpecProvenance(unittest.TestCase):
    def test_known_dflash2_keeps_measurements_but_produces_no_mtp_payload(self):
        for evidence in (
            {"spec": "dflash2"},
            {"spec": "mtp", "observed_spec_kind": "dflash2"},
            {"spec": "dflash2", "observed_spec_kind": "mtp"},
        ):
            with (
                self.subTest(evidence=evidence),
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(lmx, "probe_server_health", return_value={"model": "fixture", "mtp": 7, **evidence}),
                mock.patch.object(lmx, "run_benchmark_suite", side_effect=lambda **_: result_fixture()),
                mock.patch.object(lmx, "load_localmaxxing_api_key", return_value="offline-fixture"),
                mock.patch.object(lmx, "post_to_localmaxxing", return_value=(201, "{}")) as post,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                file = Path(td) / "diagnostic.json"
                self.assertEqual(lmx.main(["--submit", "--out", str(file)]), 2)
                saved = json.loads(file.read_text(encoding="utf-8"))
                self.assertNotIn("localmaxxing_item", saved)
                self.assertNotIn("localmaxxing_api_payload", saved)
                self.assertIn("DFlash-2 is diagnostic-only", saved["validation_problems"][0])
                self.assertEqual(saved["benchmark_result"]["spec_startup"], evidence)
                self.assertEqual(saved["benchmark_result"]["rows"], result_fixture()["rows"])
                self.assertEqual(lmx.main(["--from-result", str(file), "--mtp", "7", "--server-dry-run"]), 2)
                post.assert_not_called()

    def test_mtp_plain_and_legacy_health_still_build_payloads(self):
        for health, expects_spec in (
            ({"spec": "mtp", "observed_spec_kind": "mtp", "mtp": 5}, True),
            ({"spec": "none", "observed_spec_kind": "none", "mtp": 0}, False),
            ({"mtp": 2}, True),
        ):
            with (
                self.subTest(health=health),
                mock.patch.object(lmx, "probe_server_health", return_value={"model": "fixture", **health}),
                mock.patch.object(lmx, "run_benchmark_suite", side_effect=lambda **_: result_fixture()),
                contextlib.redirect_stdout(io.StringIO()) as out,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(lmx.main(["--dry-run"]), 0)
                flags = json.loads(out.getvalue())["engineFlags"]
                self.assertEqual(flags["mtpEnabled"], expects_spec)
                self.assertEqual(flags.get("specMethod"), "MTP" if expects_spec else None)

class TestQwen4ReplicaProvenance(unittest.TestCase):
    def test_multi_replica_is_diagnostic_live_and_on_replay(self):
        for health, expected in (
            ({"replicas": 2, "card": 0, "cards": "0;1,2", "tp": 1,
              "replica_status": [{"cards": "0", "requests_total": 6}, {"cards": "1,2", "requests_total": 6}]},
             {"replicas": 2, "reported_groups": 2, "card_groups": ["0", "1,2"]}),
            ({"replicas": 2}, {"replicas": 2}),
            ({"cards": "0,1;2,3"}, {"card_groups": ["0,1", "2,3"]}),
            ({"replica_status": [{"cards": "0"}, {"cards": "1"}]}, {"reported_groups": 2}),
        ):
            with (
                self.subTest(health=health),
                tempfile.TemporaryDirectory() as td,
                mock.patch.object(lmx, "probe_server_health", return_value={"model": "fixture", **health}),
                mock.patch.object(lmx, "run_benchmark_suite", side_effect=lambda **_: result_fixture()),
                mock.patch.object(lmx, "load_localmaxxing_api_key", return_value="offline-fixture"),
                mock.patch.object(lmx, "post_to_localmaxxing", return_value=(201, "{}")) as post,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                file = Path(td) / "diagnostic.json"
                self.assertEqual(lmx.main(["--submit", "--cards", "0,1,2", "--out", str(file)]), 2)
                saved = json.loads(file.read_text(encoding="utf-8"))
                self.assertNotIn("localmaxxing_item", saved)
                self.assertNotIn("localmaxxing_api_payload", saved)
                self.assertEqual(saved["benchmark_result"]["rows"], result_fixture()["rows"])
                self.assertEqual(saved["benchmark_result"]["replica_topology"], expected)
                self.assertIn("Multi-replica timing is diagnostic-only", saved["validation_problems"][0])
                self.assertEqual(lmx.main(["--from-result", str(file), "--cards", "0,1", "--server-dry-run"]), 2)
                post.assert_not_called()

    def test_single_replica_tp2_is_not_a_pool(self):
        health = {"model": "fixture", "replicas": 1, "cards": "0,1", "tp": 2,
                  "replica_status": [{"cards": "0,1", "requests_total": 0}]}
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(lmx, "probe_server_health", return_value=health),
            mock.patch.object(lmx, "run_benchmark_suite", side_effect=lambda **_: result_fixture()),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            file = Path(td) / "single.json"
            self.assertEqual(lmx.main(["--dry-run", "--cards", "0,1", "--out", str(file)]), 0)
            saved = json.loads(file.read_text(encoding="utf-8"))
            self.assertEqual(saved["benchmark_result"]["replica_topology"],
                             {"replicas": 1, "reported_groups": 1, "card_groups": ["0,1"]})
            self.assertEqual(saved["localmaxxing_api_payload"]["hardware"]["gpuCount"], 2)
            self.assertEqual(lmx.main(["--from-result", str(file), "--cards", "0,1", "--dry-run"]), 0)
