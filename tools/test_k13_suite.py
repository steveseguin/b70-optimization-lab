#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""test_k13_suite.py — Comprehensive unittest suite for Backlog K13 reference kit."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

KIT_DIR = Path(__file__).resolve().parent
LAUNCH_TOOL = KIT_DIR / "k13_launch_budget.py"
KL_TOOL = KIT_DIR / "k13_kl_gate.py"
CONTRIB_TOOL = KIT_DIR / "k13_contrib_rollout.py"

sys.path.insert(0, str(KIT_DIR))
import k13_contrib_rollout as contrib  # noqa: E402
import k13_kl_gate as kl_gate  # noqa: E402
import k13_launch_budget as launch  # noqa: E402


def _write_f32(path: Path, values: list[float]) -> Path:
    path.write_bytes(struct.pack(f"<{len(values)}f", *values))
    return path


def _assert_valid_sarif(tc: unittest.TestCase, sarif_path: Path, expected_tool: str, expected_rules: set[str] | None = None) -> dict:
    doc = json.loads(sarif_path.read_text(encoding="utf-8"))
    tc.assertEqual(doc["$schema"], "https://json.schemastore.org/sarif-2.1.0.json")
    tc.assertEqual(doc["version"], "2.1.0")
    tc.assertEqual(len(doc["runs"]), 1)
    run = doc["runs"][0]
    driver = run["tool"]["driver"]
    tc.assertEqual(driver["name"], expected_tool)
    tc.assertGreater(len(driver["rules"]), 0)
    rule_ids = {r["id"] for r in driver["rules"]}
    for res in run["results"]:
        tc.assertIn(res["ruleId"], rule_ids)
        tc.assertIn(res["level"], {"error", "warning", "note", "none"})
        tc.assertTrue(res["message"]["text"])
        loc = res["locations"][0]["physicalLocation"]
        tc.assertTrue(loc["artifactLocation"]["uri"])
        tc.assertGreaterEqual(loc["region"]["startLine"], 1)
    if expected_rules is not None:
        found = {res["ruleId"] for res in run["results"]}
        for rid in expected_rules:
            tc.assertIn(rid, found, f"Expected SARIF rule {rid} in {found}")
    return doc


def _base_bucket(**overrides: str) -> dict[str, str]:
    b = {
        "model": "qwen4-35b-a3b",
        "quant": "ud-q4_k_xl",
        "hardware": "1x_b70_linux_native",
        "ctx_bucket": "4k",
        "temp_mode": "T=0",
        "drafter_class": "dflash2",
        "precision_mode": "lossless",
        "kv_dtype": "fp16",
        "scope": "decode_e2e",
    }
    b.update(overrides)
    return b


def _base_manifest(entries: list[dict] | None = None) -> dict:
    if entries is None:
        entries = [
            {
                "bucket": _base_bucket(),
                "silicon_kind": "native",
                "status": "active",
                "decode_launches_per_tok_budget": 837,
                "prefill_launches_per_tok_budget": 412,
                "host_sync_calls_per_tok_budget": 0,
            }
        ]
    return {"schema_version": "arcane.launch_budget.v1", "entries": entries}


def _base_receipt(**overrides) -> dict:
    rec = {
        "id": "rec_base_01",
        "bucket": _base_bucket(),
        "silicon_kind": "native",
        "decode_tokens": 10,
        "prefill_tokens": 4,
        "decode_launches_per_tok": 837,
        "prefill_launches_per_tok": 412,
        "host_sync_calls_per_tok": 0,
        "gpu_fault_delta": 0,
        "device_lost_events": 0,
        "gpu_guard_timed_out": False,
    }
    rec.update(overrides)
    return rec


def _run_cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _valid_verified_b65_super() -> dict:
    return {
        "schema_version": "arcane.contrib_kit.v1",
        "sku": "B65 Super",
        "status": "verified",
        "silicon_kind": "native",
        "is_silicon_verified": True,
        "estimate_source": "measured",
        "os": "linux",
        "driver_version": "26.44.40734.8",
        "commit_sha": "b64a87099d",
        "receipt_sha256": "a" * 64,
        "gpu_fault_delta": 0,
        "gpu_guard": {"timeout_s": 120, "timed_out": False},
        "hardware": {
            "pci_id": "8086:e222",
            "die": "bmg_g31",
            "xe_core_count": 20,
            "nominal_vram_gb": 32,
            "power_limit_w": 260,
            "subsystem_id": "1043:12ab",
            "firmware_version": "20.0.1052",
            "partner_model": "Partner OC 260W",
        },
        "metrics": {"prefill_tok_s": 10000.0, "decode_tok_s": 240.0, "fps": "N/A"},
    }


class TestK13LaunchBudget(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_positive_baseline_json_and_sarif(self) -> None:
        manifest = self.tmp / "manifest.json"
        cand = self.tmp / "cand.json"
        sarif = self.tmp / "out.sarif"
        report = self.tmp / "report.json"
        manifest.write_text(json.dumps(_base_manifest()), encoding="utf-8")
        cand.write_text(json.dumps(_base_receipt()), encoding="utf-8")
        res = _run_cli(
            LAUNCH_TOOL,
            "--candidate", str(cand),
            "--baseline-manifest", str(manifest),
            "--sarif", str(sarif),
            "--report-json", str(report),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        doc = _assert_valid_sarif(self, sarif, "k13_launch_budget")
        self.assertEqual(doc["runs"][0]["results"], [])
        rep = json.loads(report.read_text(encoding="utf-8"))
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["passed_count"], 1)

    def test_positive_t_gt0_and_slug_injection_rejected(self) -> None:
        b_t1 = _base_bucket(temp_mode="T>0")
        manifest = self.tmp / "m_t1.json"
        cand = self.tmp / "c_t1.json"
        manifest.write_text(json.dumps(_base_manifest([
            {
                "bucket": b_t1,
                "silicon_kind": "native",
                "status": "active",
                "decode_launches_per_tok_budget": 837,
                "prefill_launches_per_tok_budget": 412,
                "host_sync_calls_per_tok_budget": 0,
            }
        ])), encoding="utf-8")
        cand.write_text(json.dumps(_base_receipt(bucket=b_t1, temperature=0.7)), encoding="utf-8")
        res = _run_cli(LAUNCH_TOOL, "--candidate", str(cand), "--baseline-manifest", str(manifest))
        self.assertEqual(res.returncode, 0, res.stderr)

        # Ensure '>' stays forbidden in non-temp_mode slug fields
        bad_slug = self.tmp / "bad_slug.json"
        bad_slug.write_text(json.dumps(_base_receipt(bucket=_base_bucket(model="bad>model"))), encoding="utf-8")
        res_bad = _run_cli(LAUNCH_TOOL, "--candidate", str(bad_slug), "--baseline-manifest", str(manifest))
        self.assertEqual(res_bad.returncode, 1)

    def test_plus_one_decode_launch_regression_fails_closed(self) -> None:
        manifest = self.tmp / "manifest.json"
        cand = self.tmp / "cand.json"
        sarif = self.tmp / "reg.sarif"
        manifest.write_text(json.dumps(_base_manifest()), encoding="utf-8")
        cand.write_text(json.dumps(_base_receipt(decode_launches_per_tok=838)), encoding="utf-8")
        res = _run_cli(
            LAUNCH_TOOL,
            "--candidate", str(cand),
            "--baseline-manifest", str(manifest),
            "--sarif", str(sarif),
        )
        self.assertEqual(res.returncode, 1)
        _assert_valid_sarif(self, sarif, "k13_launch_budget", {"LCH001"})

    def test_plus_one_prefill_launch_regression_fails_closed(self) -> None:
        manifest = self.tmp / "manifest.json"
        cand = self.tmp / "cand.json"
        sarif = self.tmp / "reg_pf.sarif"
        manifest.write_text(json.dumps(_base_manifest()), encoding="utf-8")
        cand.write_text(json.dumps(_base_receipt(prefill_launches_per_tok=413)), encoding="utf-8")
        res = _run_cli(
            LAUNCH_TOOL,
            "--candidate", str(cand),
            "--baseline-manifest", str(manifest),
            "--sarif", str(sarif),
        )
        self.assertEqual(res.returncode, 1)
        _assert_valid_sarif(self, sarif, "k13_launch_budget", {"LCH001"})

    def test_event_trace_json_plus_one_and_hot_sync(self) -> None:
        manifest = self.tmp / "manifest.json"
        manifest.write_text(
            json.dumps(
                _base_manifest(
                    [
                        {
                            "bucket": _base_bucket(),
                            "silicon_kind": "native",
                            "status": "active",
                            "decode_launches_per_tok_budget": 3,
                            "prefill_launches_per_tok_budget": 2,
                            "host_sync_calls_per_tok_budget": 0,
                        }
                    ]
                )
            ),
            encoding="utf-8",
        )
        ok_events = [
            {"phase": "decode", "api": "zeCommandListAppendLaunchKernel", "kernel": "k1", "duration_us": 1.2},
            {"phase": "decode", "api": "zeCommandListAppendLaunchKernel", "kernel": "k2", "duration_us": 1.1},
            {"phase": "decode", "api": "zeCommandListAppendLaunchKernel", "kernel": "k3", "duration_us": 1.0},
            {"phase": "decode", "api": "zeCommandListImmediateAppendCommandListsExp", "kernel": "submit", "duration_us": 0.4},
            {"phase": "prefill", "api": "sycl_kernel_launch", "kernel": "pf1", "duration_us": 2.0},
            {"phase": "prefill", "api": "sycl_kernel_launch", "kernel": "pf2", "duration_us": 2.0},
        ]
        cand_ok = self.tmp / "ev_ok.json"
        cand_ok.write_text(
            json.dumps(
                {
                    "id": "ev_ok",
                    "bucket": _base_bucket(),
                    "silicon_kind": "native",
                    "decode_tokens": 1,
                    "prefill_tokens": 1,
                    "events": ok_events,
                    "gpu_fault_delta": 0,
                    "gpu_guard_timed_out": False,
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual(
            _run_cli(LAUNCH_TOOL, "--candidate", str(cand_ok), "--baseline-manifest", str(manifest)).returncode,
            0,
        )
        # Inject +1 decode launch AND +1 blocking host sync
        bad_events = list(ok_events) + [
            {"phase": "decode", "api": "zeCommandListAppendLaunchKernel", "kernel": "extra", "duration_us": 0.9},
            {"phase": "decode", "api": "zeCommandQueueSynchronize", "kernel": "sync", "duration_us": 12.0},
        ]
        cand_bad = self.tmp / "ev_bad.json"
        sarif = self.tmp / "ev_bad.sarif"
        cand_bad.write_text(
            json.dumps(
                {
                    "id": "ev_bad",
                    "bucket": _base_bucket(),
                    "silicon_kind": "native",
                    "decode_tokens": 1,
                    "prefill_tokens": 1,
                    "events": bad_events,
                    "gpu_fault_delta": 0,
                    "gpu_guard_timed_out": False,
                }
            ),
            encoding="utf-8",
        )
        res = _run_cli(
            LAUNCH_TOOL, "--candidate", str(cand_bad), "--baseline-manifest", str(manifest), "--sarif", str(sarif)
        )
        self.assertEqual(res.returncode, 1)
        doc = _assert_valid_sarif(self, sarif, "k13_launch_budget", {"LCH001"})
        msgs = "\n".join(r["message"]["text"] for r in doc["runs"][0]["results"])
        self.assertIn("decode_launches_per_tok", msgs)
        self.assertIn("host_sync_calls_per_tok", msgs)

    def test_csv_event_trace_and_aggregated_csv(self) -> None:
        base_csv = self.tmp / "base.csv"
        header = (
            "model,quant,hardware,ctx_bucket,temp_mode,drafter_class,precision_mode,kv_dtype,scope,"
            "silicon_kind,decode_launches_per_tok,prefill_launches_per_tok,host_sync_calls_per_tok,"
            "gpu_fault_delta,gpu_guard_timed_out\n"
        )
        row = "qwen4-35b-a3b,ud-q4_k_xl,1x_b70_linux_native,4k,T=0,dflash2,lossless,fp16,decode_e2e,native,3,2,0,0,false\n"
        base_csv.write_text(header + row, encoding="utf-8")

        ev_csv = self.tmp / "l0_trace.csv"
        ev_csv.write_text(
            "phase,api,kernel,duration_us\n"
            "decode,zeCommandListAppendLaunchKernel,k1,1.0\n"
            "decode,zeCommandListAppendLaunchKernel,k2,1.1\n"
            "decode,zeCommandListAppendLaunchKernel,k3,0.9\n"
            "prefill,zeCommandListAppendLaunchKernel,p1,2.0\n"
            "prefill,zeCommandListAppendLaunchKernel,p2,2.1\n",
            encoding="utf-8",
        )
        meta = self.tmp / "meta.json"
        meta.write_text(
            json.dumps(
                {
                    "bucket": _base_bucket(),
                    "silicon_kind": "native",
                    "decode_tokens": 1,
                    "prefill_tokens": 1,
                    "gpu_fault_delta": 0,
                    "gpu_guard_timed_out": False,
                }
            ),
            encoding="utf-8",
        )
        res = _run_cli(
            LAUNCH_TOOL, "--candidate", str(ev_csv), "--meta-json", str(meta), "--baseline-receipt", str(base_csv)
        )
        self.assertEqual(res.returncode, 0, res.stderr)

        # Ragged CSV + NaN CSV must fail closed
        bad_csv = self.tmp / "bad.csv"
        bad_csv.write_text(
            header + "qwen4-35b-a3b,ud-q4_k_xl,1x_b70_linux_native,4k,T=0,dflash2,lossless,fp16,decode_e2e,native,NaN,2,0,0,false\n",
            encoding="utf-8",
        )
        sarif = self.tmp / "bad_csv.sarif"
        res_bad = _run_cli(LAUNCH_TOOL, "--candidate", str(bad_csv), "--baseline-receipt", str(base_csv), "--sarif", str(sarif))
        self.assertEqual(res_bad.returncode, 1)
        _assert_valid_sarif(self, sarif, "k13_launch_budget", {"LCH002"})

    def test_cross_bucket_mixing_rejections(self) -> None:
        manifest = self.tmp / "manifest.json"
        manifest.write_text(json.dumps(_base_manifest()), encoding="utf-8")
        mutations = [
            ("balanced_vs_lossless", _base_bucket(precision_mode="balanced", kv_dtype="q8_0")),
            ("t_gt0_vs_t0", _base_bucket(temp_mode="T>0")),
            ("vit_only_vs_e2e", _base_bucket(scope="vit_only")),
            ("cached_vs_fresh", _base_bucket(scope="cached_e2e")),
            ("other_quant", _base_bucket(quant="q8_0")),
            ("other_sku", _base_bucket(hardware="1x_b580_linux_native")),
            ("other_ctx", _base_bucket(ctx_bucket="32k")),
            ("other_drafter", _base_bucket(drafter_class="plain")),
        ]
        for label, bad_bucket in mutations:
            with self.subTest(case=label):
                cand = self.tmp / f"{label}.json"
                sarif = self.tmp / f"{label}.sarif"
                extra = {"vit_launches_per_frame": 10} if bad_bucket["scope"] == "vit_only" else {}
                cand.write_text(json.dumps(_base_receipt(bucket=bad_bucket, **extra)), encoding="utf-8")
                res = _run_cli(LAUNCH_TOOL, "--candidate", str(cand), "--baseline-manifest", str(manifest), "--sarif", str(sarif))
                self.assertEqual(res.returncode, 1)
                _assert_valid_sarif(self, sarif, "k13_launch_budget", {"LCH003"})

    def test_contradictory_labels_and_sim_vs_native(self) -> None:
        manifest = self.tmp / "manifest.json"
        manifest.write_text(json.dumps(_base_manifest()), encoding="utf-8")

        cases = [
            ("lossless_int4", _base_receipt(bucket=_base_bucket(precision_mode="lossless", kv_dtype="int4")), "LCH004"),
            ("t0_nonzero_temp", _base_receipt(temperature=1.0), "LCH004"),
            ("fresh_cached", _base_receipt(bucket=_base_bucket(scope="fresh_1080p_e2e"), cache_mode="cached"), "LCH004"),
            ("vit_only_e2e", _base_receipt(bucket=_base_bucket(scope="decode_e2e"), vit_only=True), "LCH004"),
            ("native_with_vram_cap", _base_receipt(vram_cap_mib=12288), "LCH005"),
            ("sim_vs_native", _base_receipt(silicon_kind="vram_cap_sim", is_simulated=True), "LCH005"),
            ("gpu_fault_nonzero", _base_receipt(gpu_fault_delta=1), "LCH006"),
            ("gpu_guard_timeout", _base_receipt(gpu_guard_timed_out=True), "LCH006"),
            ("missing_fault_field", {k: v for k, v in _base_receipt().items() if k != "gpu_fault_delta"}, "LCH002"),
            ("bool_as_number", _base_receipt(decode_launches_per_tok=True), "LCH002"),
        ]
        for label, payload, rule in cases:
            with self.subTest(case=label):
                cand = self.tmp / f"{label}.json"
                sarif = self.tmp / f"{label}.sarif"
                cand.write_text(json.dumps(payload), encoding="utf-8")
                res = _run_cli(LAUNCH_TOOL, "--candidate", str(cand), "--baseline-manifest", str(manifest), "--sarif", str(sarif))
                self.assertEqual(res.returncode, 1, f"{label}: expected exit 1")
                _assert_valid_sarif(self, sarif, "k13_launch_budget", {rule})

    def test_json_nan_literal_and_duplicate_keys_rejected(self) -> None:
        manifest = self.tmp / "manifest.json"
        manifest.write_text(json.dumps(_base_manifest()), encoding="utf-8")
        nan_file = self.tmp / "nan.json"
        nan_file.write_text('{"decode_launches_per_tok": NaN}', encoding="utf-8")
        _, f_nan = launch.load_receipts_from_json(nan_file)
        self.assertTrue(any(f.rule_id == "LCH002" for f in f_nan))

        dup_file = self.tmp / "dup.json"
        dup_file.write_text('{"decode_launches_per_tok": 837, "decode_launches_per_tok": 999}', encoding="utf-8")
        _, f_dup = launch.load_receipts_from_json(dup_file)
        self.assertTrue(any(f.rule_id == "LCH002" and "Duplicate" in f.message for f in f_dup))

    def test_na_baseline_fails_closed_by_default(self) -> None:
        na_manifest = self.tmp / "na_manifest.json"
        na_manifest.write_text(
            json.dumps(
                _base_manifest(
                    [
                        {
                            "bucket": _base_bucket(hardware="1x_b65_super_linux_native"),
                            "silicon_kind": "na_unverified",
                            "status": "N/A",
                            "decode_launches_per_tok_budget": None,
                            "prefill_launches_per_tok_budget": None,
                        }
                    ]
                )
            ),
            encoding="utf-8",
        )
        cand = self.tmp / "b65s.json"
        cand.write_text(
            json.dumps(_base_receipt(bucket=_base_bucket(hardware="1x_b65_super_linux_native"), silicon_kind="na_unverified")),
            encoding="utf-8",
        )
        res_strict = _run_cli(LAUNCH_TOOL, "--candidate", str(cand), "--baseline-manifest", str(na_manifest))
        self.assertEqual(res_strict.returncode, 1)

        report = self.tmp / "na_rep.json"
        res_allow = _run_cli(
            LAUNCH_TOOL,
            "--candidate", str(cand),
            "--baseline-manifest", str(na_manifest),
            "--allow-na-baseline",
            "--report-json", str(report),
        )
        self.assertEqual(res_allow.returncode, 0)
        rep = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(rep["passed_count"], 0)
        self.assertEqual(rep["na_skipped_count"], 1)


class TestK13KlGate(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_identical_buffers_pass_both_profiles(self) -> None:
        data = [2.0, -0.5, 0.25, -1.0, 0.1, 3.5, -2.0, 0.0]
        ref = _write_f32(self.tmp / "ref.f32", data)
        cand = _write_f32(self.tmp / "cand.f32", data)
        targets = self.tmp / "targets.json"
        targets.write_text(json.dumps([0, 1]), encoding="utf-8")
        sarif = self.tmp / "kl_ok.sarif"
        report = self.tmp / "kl_ok.json"

        res = _run_cli(
            KL_TOOL,
            "--ref", str(ref),
            "--cand", str(cand),
            "--vocab-size", "4",
            "--n-tokens", "2",
            "--target-tokens", str(targets),
            "--profile", "gate3",
            "--sarif", str(sarif),
            "--report-json", str(report),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        _assert_valid_sarif(self, sarif, "k13_kl_gate")
        rep = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(rep["kl_mean"], 0.0)
        self.assertEqual(rep["ndiff"], 0)
        self.assertEqual(rep["abs_delta_ppl"], 0.0)
        self.assertEqual(rep["ppl_mode"], "target_tokens")

    def test_profile_threshold_separation_k13_vs_gate3(self) -> None:
        # Small perturbation: KL ~= 0.005 (passes k13 <= 0.015, fails gate3 <= 2.0e-3)
        ref_row = [2.0, 0.8, 0.0, -0.5]
        cand_row = [2.0, 0.45, 0.15, -0.5]
        ref = _write_f32(self.tmp / "ref.f32", ref_row)
        cand = _write_f32(self.tmp / "cand.f32", cand_row)

        r_k13 = _run_cli(KL_TOOL, "--ref", str(ref), "--cand", str(cand), "--vocab-size", "4", "--profile", "k13")
        self.assertEqual(r_k13.returncode, 0, r_k13.stderr)

        sarif_g3 = self.tmp / "g3.sarif"
        r_g3 = _run_cli(
            KL_TOOL, "--ref", str(ref), "--cand", str(cand), "--vocab-size", "4", "--profile", "gate3", "--sarif", str(sarif_g3)
        )
        self.assertEqual(r_g3.returncode, 1)
        _assert_valid_sarif(self, sarif_g3, "k13_kl_gate", {"KLG001"})

    def test_kl_above_0015_fails(self) -> None:
        ref = _write_f32(self.tmp / "ref.f32", [3.0, 1.0, 0.0, -1.0])
        cand = _write_f32(self.tmp / "cand.f32", [3.0, 0.0, 1.0, -1.0])
        sarif = self.tmp / "kl_hi.sarif"
        res = _run_cli(KL_TOOL, "--ref", str(ref), "--cand", str(cand), "--vocab-size", "4", "--sarif", str(sarif))
        self.assertEqual(res.returncode, 1)
        _assert_valid_sarif(self, sarif, "k13_kl_gate", {"KLG001"})

    def test_tiny_argmax_flip_caught_by_ndiff_zero(self) -> None:
        # Tiny KL << 0.015, yet argmax flips from 0 -> 1!
        ref = _write_f32(self.tmp / "ref.f32", [1.0001, 1.0000, 0.0, 0.0])
        cand = _write_f32(self.tmp / "cand.f32", [1.0000, 1.0001, 0.0, 0.0])
        sarif = self.tmp / "ndiff.sarif"
        report = self.tmp / "ndiff.json"
        res = _run_cli(
            KL_TOOL, "--ref", str(ref), "--cand", str(cand), "--vocab-size", "4",
            "--sarif", str(sarif), "--report-json", str(report),
        )
        self.assertEqual(res.returncode, 1)
        _assert_valid_sarif(self, sarif, "k13_kl_gate", {"KLG004"})
        rep = json.loads(report.read_text(encoding="utf-8"))
        self.assertLess(rep["kl_mean"], 1e-6)
        self.assertEqual(rep["ndiff"], 1)

    def test_nan_inf_truncation_shape_mismatch_fail_closed(self) -> None:
        good = _write_f32(self.tmp / "good.f32", [1.0, 2.0, 3.0, 4.0])
        nan_buf = _write_f32(self.tmp / "nan.f32", [1.0, float("nan"), 3.0, 4.0])
        inf_buf = _write_f32(self.tmp / "inf.f32", [1.0, float("inf"), 3.0, 4.0])
        ninf_buf = _write_f32(self.tmp / "ninf.f32", [1.0, float("-inf"), 3.0, 4.0])
        short_shape = _write_f32(self.tmp / "short.f32", [1.0, 2.0])
        trunc = self.tmp / "trunc.f32"
        trunc.write_bytes(b"\x00\x00\x80\x3f\x01\x02")  # 6 bytes (not multiple of 4)
        empty = self.tmp / "empty.f32"
        empty.write_bytes(b"")

        cases = [
            ("nan_cand", good, nan_buf, "KLG002"),
            ("nan_identical", nan_buf, nan_buf, "KLG002"),
            ("inf_cand", good, inf_buf, "KLG002"),
            ("ninf_cand", good, ninf_buf, "KLG002"),
            ("shape_mismatch", good, short_shape, "KLG003"),
            ("truncated_bytes", good, trunc, "KLG003"),
            ("empty_file", good, empty, "KLG003"),
        ]
        for label, ref, cand, rule in cases:
            with self.subTest(case=label):
                sarif = self.tmp / f"{label}.sarif"
                res = _run_cli(KL_TOOL, "--ref", str(ref), "--cand", str(cand), "--vocab-size", "4", "--sarif", str(sarif))
                self.assertEqual(res.returncode, 1)
                _assert_valid_sarif(self, sarif, "k13_kl_gate", {rule})

    def test_ppl_delta_gate_and_fp64_extreme_shift_stability(self) -> None:
        # Extreme constant shift: softmax must remain exact and finite in FP64 (KL == 0)
        ref_ext = _write_f32(self.tmp / "ref_ext.f32", [1.0e20, 1.0e20 - 1.0, 1.0e20 - 2.0, 1.0e20 - 3.0])
        # Use a finite-range shift where float32 preserves exact differences
        ref_s = _write_f32(self.tmp / "ref_s.f32", [1000.0, 999.0, 998.0, 997.0])
        cand_s = _write_f32(self.tmp / "cand_s.f32", [-1000.0, -1001.0, -1002.0, -1003.0])
        rep_s, findings_s = kl_gate.evaluate_kl_buffers(
            ref_s, cand_s, vocab_size=4, expected_n_tokens=1, target_tokens_path=None,
            max_kl=0.015, max_token_kl=None, max_ndiff=0, min_top1=1.0,
            max_delta_ppl=None, max_rel_delta_ppl_pct=0.5, profile="k13",
        )
        self.assertEqual(findings_s, [])
        self.assertLess(rep_s["kl_mean"], 1e-12)
        self.assertTrue(math.isfinite(rep_s["ppl_ref"]))
        # 1e20 catastrophic log-sum-exp precision collapse MUST fail closed with KLG002
        rep_e, findings_e = kl_gate.evaluate_kl_buffers(
            ref_ext, ref_ext, vocab_size=4, expected_n_tokens=1, target_tokens_path=None,
            max_kl=0.015, max_token_kl=None, max_ndiff=0, min_top1=1.0,
            max_delta_ppl=None, max_rel_delta_ppl_pct=None, profile="k13",
        )
        self.assertFalse(rep_e["passed"])
        self.assertTrue(any(f.rule_id == "KLG002" for f in findings_e))

        # Extreme logit gap causing FP64 PPL overflow must fail closed with KLG002
        ref_ovf = _write_f32(self.tmp / "ref_ovf.f32", [1000.0, 0.0, 0.0, 0.0])
        cand_ovf = _write_f32(self.tmp / "cand_ovf.f32", [-1000.0, 0.0, 0.0, 0.0])
        _, findings_ovf = kl_gate.evaluate_kl_buffers(
            ref_ovf, cand_ovf, vocab_size=4, expected_n_tokens=1, target_tokens_path=None,
            max_kl=0.015, max_token_kl=None, max_ndiff=0, min_top1=1.0,
            max_delta_ppl=None, max_rel_delta_ppl_pct=None, profile="k13",
        )
        self.assertTrue(any(f.rule_id == "KLG002" for f in findings_ovf))

        # Force PPL delta breach with target token 1
        ref_p = _write_f32(self.tmp / "ref_p.f32", [2.0, 1.0, 0.0, 0.0])
        cand_p = _write_f32(self.tmp / "cand_p.f32", [2.0, 0.8, 0.2, 0.0])
        targets = self.tmp / "t.json"
        targets.write_text("[1]", encoding="utf-8")
        sarif = self.tmp / "ppl.sarif"
        res = _run_cli(
            KL_TOOL, "--ref", str(ref_p), "--cand", str(cand_p), "--vocab-size", "4",
            "--target-tokens", str(targets), "--max-rel-delta-ppl-pct", "0.5",
            "--sarif", str(sarif),
        )
        self.assertEqual(res.returncode, 1)
        _assert_valid_sarif(self, sarif, "k13_kl_gate", {"KLG005"})

    def test_gate3_relaxed_ndiff_top1_threshold(self) -> None:
        # 100 tokens, 1 flip => top1 = 99% >= 98.5% passes when --max-ndiff 1
        # 100 tokens, 2 flips => top1 = 98% < 98.5% fails KLG004 even if --max-ndiff 2
        base_row = [1.0001, 1.0000, 0.0, 0.0]
        flip_row = [1.0000, 1.0001, 0.0, 0.0]
        ref = _write_f32(self.tmp / "g3_ref.f32", base_row * 100)
        cand_1 = _write_f32(self.tmp / "g3_c1.f32", flip_row + base_row * 99)
        cand_2 = _write_f32(self.tmp / "g3_c2.f32", flip_row * 2 + base_row * 98)

        r1 = _run_cli(
            KL_TOOL, "--ref", str(ref), "--cand", str(cand_1), "--vocab-size", "4",
            "--profile", "gate3", "--max-ndiff", "1",
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)

        sarif = self.tmp / "g3_c2.sarif"
        r2 = _run_cli(
            KL_TOOL, "--ref", str(ref), "--cand", str(cand_2), "--vocab-size", "4",
            "--profile", "gate3", "--max-ndiff", "2", "--sarif", str(sarif),
        )
        self.assertEqual(r2.returncode, 1)
        _assert_valid_sarif(self, sarif, "k13_kl_gate", {"KLG004"})

    def test_max_token_kl_override(self) -> None:
        # Token 0 matches exactly (KL=0); Token 1 has KL ~= 0.009 so mean ~= 0.0045 < 0.015
        ref = _write_f32(self.tmp / "mt_ref.f32", [2.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0])
        cand = _write_f32(self.tmp / "mt_cand.f32", [2.0, 0.0, 0.0, 0.0, 2.0, 0.7, 0.2, 0.0])
        r_ok = _run_cli(KL_TOOL, "--ref", str(ref), "--cand", str(cand), "--vocab-size", "4")
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        sarif = self.tmp / "mt.sarif"
        r_fail = _run_cli(
            KL_TOOL, "--ref", str(ref), "--cand", str(cand), "--vocab-size", "4",
            "--max-token-kl", "0.005", "--sarif", str(sarif),
        )
        self.assertEqual(r_fail.returncode, 1)
        _assert_valid_sarif(self, sarif, "k13_kl_gate", {"KLG001"})


class TestK13ContribRollout(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_generate_and_validate_all_7_sku_templates(self) -> None:
        tpl_dir = self.tmp / "templates"
        sarif = self.tmp / "templates.sarif"
        res = _run_cli(CONTRIB_TOOL, "--generate-templates", str(tpl_dir), "--sarif", str(sarif))
        self.assertEqual(res.returncode, 0, res.stderr)
        generated = sorted(tpl_dir.glob("*.json"))
        self.assertEqual(len(generated), 7)
        skus = {json.loads(p.read_text(encoding="utf-8"))["sku"] for p in generated}
        self.assertEqual(skus, {"B580", "B50", "B60", "B65", "B65 Super", "A770", "B390"})
        doc = _assert_valid_sarif(self, sarif, "k13_contrib_rollout")
        errors = [r for r in doc["runs"][0]["results"] if r["level"] == "error"]
        self.assertEqual(errors, [])

    def test_b65_super_8086_e222_disambiguation_rules(self) -> None:
        # Valid verified B65 Super with all 3 signals passes even under --strict-warnings
        ok_path = self.tmp / "b65s_ok.json"
        ok_path.write_text(json.dumps(_valid_verified_b65_super()), encoding="utf-8")
        sarif_ok = self.tmp / "b65s_ok.sarif"
        res_ok = _run_cli(CONTRIB_TOOL, str(ok_path), "--strict-warnings", "--sarif", str(sarif_ok))
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
        doc_ok = _assert_valid_sarif(self, sarif_ok, "k13_contrib_rollout", {"CTR003"})
        self.assertTrue(all(r["level"] == "note" for r in doc_ok["runs"][0]["results"]))

        # Missing >200W, SSID, and firmware on real submission -> FAIL CTR003 error
        bare = _valid_verified_b65_super()
        bare["hardware"]["power_limit_w"] = None
        bare["hardware"]["subsystem_id"] = None
        bare["hardware"]["firmware_version"] = None
        bare_path = self.tmp / "b65s_bare.json"
        bare_path.write_text(json.dumps(bare), encoding="utf-8")
        sarif_bare = self.tmp / "b65s_bare.sarif"
        res_bare = _run_cli(CONTRIB_TOOL, str(bare_path), "--sarif", str(sarif_bare))
        self.assertEqual(res_bare.returncode, 1)
        _assert_valid_sarif(self, sarif_bare, "k13_contrib_rollout", {"CTR003"})

        # B65 Super with 32 Xe cores is actually a B70 -> FAIL CTR003 error
        b70_imp = _valid_verified_b65_super()
        b70_imp["hardware"]["xe_core_count"] = 32
        b70_path = self.tmp / "b70_imp.json"
        b70_path.write_text(json.dumps(b70_imp), encoding="utf-8")
        self.assertEqual(_run_cli(CONTRIB_TOOL, str(b70_path)).returncode, 1)

        # Standard B65 reporting >200 W without SSID/FW disambiguation -> FAIL CTR003 error
        b65_hi = _valid_verified_b65_super()
        b65_hi["sku"] = "B65"
        b65_hi["hardware"]["power_limit_w"] = 260
        b65_hi["hardware"]["subsystem_id"] = None
        b65_hi["hardware"]["firmware_version"] = None
        b65_path = self.tmp / "b65_hi.json"
        b65_path.write_text(json.dumps(b65_hi), encoding="utf-8")
        self.assertEqual(_run_cli(CONTRIB_TOOL, str(b65_path)).returncode, 1)

        # Single signal (>200W only) passes with CTR003 warning, fails under --strict-warnings
        one_sig = _valid_verified_b65_super()
        one_sig["hardware"]["subsystem_id"] = None
        one_sig["hardware"]["firmware_version"] = None
        one_path = self.tmp / "b65s_one.json"
        one_path.write_text(json.dumps(one_sig), encoding="utf-8")
        self.assertEqual(_run_cli(CONTRIB_TOOL, str(one_path)).returncode, 0)
        self.assertEqual(_run_cli(CONTRIB_TOOL, str(one_path), "--strict-warnings").returncode, 1)

    def test_pii_and_secret_leak_rejections_zero_false_positives_on_driver_versions(self) -> None:
        # NEO 26.44.40734.8 & Win11 32.0.101.9261 must NOT trigger IPv4 PII false positives
        win_ok = _valid_verified_b65_super()
        win_ok["os"] = "windows11"
        win_ok["driver_version"] = "32.0.101.9261"
        win_path = self.tmp / "win_ok.json"
        win_path.write_text(json.dumps(win_ok), encoding="utf-8")
        self.assertEqual(_run_cli(CONTRIB_TOOL, str(win_path), "--strict-warnings").returncode, 0)

        leaks = [
            ("username_key", {"username": "alice"}),
            ("hostname_key", {"hostname": "workstation-01"}),
            ("linux_home_path", {"notes": "loaded from /home/alice/models/qwen.gguf"}),
            ("win_home_path", {"notes": r"C:\Users\Alice\Desktop\arcane"}),
            ("email", {"notes": "contact alice@example.com"}),
            ("ipv4_private", {"notes": "server at 192.168.1.42:8080"}),
            ("ipv4_in_version", {"driver_version": "10.0.0.1"}),
            ("ipv6", {"notes": "bind fe80::1ff:fe23:4567:890a"}),
            ("mac", {"notes": "nic 00:1a:2b:3c:4d:5e"}),
            ("local_fqdn", {"notes": "box.local"}),
            ("env_dump", {"notes": "HOME=/home/bob"}),
            ("room_secret_key", {"room_secret": "supersecret12345"}),
            ("nested_room_secret_key", {"my_room_secret": "supersecret67890"}),
            ("ninja_p2p_url", {"notes": "https://example.invalid/ninja-p2p/?room=abc&pwd=mysecretvalue"}),
            ("github_token", {"notes": "ghp_" + "A" * 24}),
            ("hf_token", {"notes": "hf_" + "B" * 24}),
            ("pem_key", {"notes": "-----BEGIN PRIVATE KEY-----"}),
        ]
        for label, patch in leaks:
            with self.subTest(leak=label):
                bad = _valid_verified_b65_super()
                bad.update(patch)
                p = self.tmp / f"leak_{label}.json"
                sarif = self.tmp / f"leak_{label}.sarif"
                p.write_text(json.dumps(bad), encoding="utf-8")
                res = _run_cli(CONTRIB_TOOL, str(p), "--sarif", str(sarif))
                self.assertEqual(res.returncode, 1, f"{label}: PII leak was not caught!")
                _assert_valid_sarif(self, sarif, "k13_contrib_rollout", {"CTR002"})

    def test_silicon_verified_honesty_flags(self) -> None:
        cases = [
            ("verified_with_sim", {"silicon_kind": "vram_cap_sim"}),
            ("verified_with_heuristic", {"estimate_source": "heuristic"}),
            ("verified_with_faults", {"gpu_fault_delta": 2}),
            ("verified_with_timeout", {"gpu_guard": {"timeout_s": 120, "timed_out": True}}),
            ("verified_missing_sha", {"receipt_sha256": None}),
            ("unverified_with_measured", {"is_silicon_verified": False, "status": "pending_silicon", "estimate_source": "measured"}),
            ("unverified_with_numbers", {"is_silicon_verified": False, "status": "pending_silicon", "estimate_source": "none"}),
        ]
        for label, patch in cases:
            with self.subTest(case=label):
                bad = _valid_verified_b65_super()
                bad.update(patch)
                p = self.tmp / f"honesty_{label}.json"
                sarif = self.tmp / f"honesty_{label}.sarif"
                p.write_text(json.dumps(bad), encoding="utf-8")
                res = _run_cli(CONTRIB_TOOL, str(p), "--sarif", str(sarif))
                self.assertEqual(res.returncode, 1, f"{label}: expected exit 1")
                _assert_valid_sarif(self, sarif, "k13_contrib_rollout", {"CTR004"})


if __name__ == "__main__":
    unittest.main()
