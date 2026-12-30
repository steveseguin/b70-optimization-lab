#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive CPU-only tests for Issue #662 Stage 2A X-Forge bridge adapter.

Covers all 10 Stage 2A failure/outcome classes from results/ikc-662-xforge-bridge-screen.md
plus every auditor-specified fail-closed contract invariant:
- Stdout-only parsing (stderr cannot supply fields, DONE, or override CORRECTNESS: fail)
- Unique canonical recognized fields (exact duplicates, case variants, alias collisions)
- Finite positive timings & ratio consistency (NaN, Inf, -Inf, <= 0, forged SPEEDUP)
- Exit code & bounded subprocess timeout with clean child reaping
- DONE strictly as last non-empty stdout line
- Exact 'CORRECTNESS: pass' token & native oracle authority
- Captured 64-hex baseline_sha256 / candidate_sha256 & complete shape_coverage
- 0-spill IKC scan veto (live ikc.offline.scan + allowlist + anti-gate-relaxation)
- Rare-shape regression veto despite positive weighted average gain
- #746 plan/receipt identity & A/A-calibrated abba-ci promotion gate
"""
from argparse import Namespace
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from ikc import lint_core, offline  # noqa: E402
from ikc.bindings import xforge_bridge_adapter as adapter  # noqa: E402

BASE_SHA = "a" * 64
CAND_SHA = "b" * 64
ALT_SHA = "c" * 64
DEFAULT_SHAPES = ["m1_n4096_k4096", "m32_n4096_k4096", "m1_n11008_k4096"]


def _make_stdout(
    *,
    correctness="pass",
    baseline_ms="10.0",
    candidate_ms="8.0",
    speedup="1.25",
    baseline_sha256=BASE_SHA,
    candidate_sha256=CAND_SHA,
    shape_coverage=",".join(DEFAULT_SHAPES),
    scan_status="pass",
    spill_count="0",
    extra_lines=None,
    include_done=True,
    after_done=None,
):
    lines = []
    if correctness is not None:
        lines.append(f"CORRECTNESS: {correctness}")
    if baseline_ms is not None:
        lines.append(f"BASELINE_MS: {baseline_ms}")
    if candidate_ms is not None:
        lines.append(f"CANDIDATE_MS: {candidate_ms}")
    if speedup is not None:
        lines.append(f"SPEEDUP: {speedup}")
    if baseline_sha256 is not None:
        lines.append(f"BASELINE_SHA256: {baseline_sha256}")
    if candidate_sha256 is not None:
        lines.append(f"CANDIDATE_SHA256: {candidate_sha256}")
    if shape_coverage is not None:
        lines.append(f"SHAPE_COVERAGE: {shape_coverage}")
    if scan_status is not None:
        lines.append(f"SCAN_STATUS: {scan_status}")
    if spill_count is not None:
        lines.append(f"SPILL_COUNT: {spill_count}")
    if extra_lines:
        lines.extend(extra_lines)
    if include_done:
        lines.append("DONE")
    if after_done:
        lines.extend(after_done)
    return "\n".join(lines) + "\n"


def _eval(stdout, **overrides):
    kwargs = dict(
        exitcode=0,
        stdout=stdout,
        stderr="",
        timed_out=False,
        expected_baseline_sha256=BASE_SHA,
        expected_shapes=DEFAULT_SHAPES,
    )
    kwargs.update(overrides)
    return adapter.evaluate_trial(**kwargs)


def _make_746_plan_and_receipt(
    *,
    baseline_sha=BASE_SHA,
    host_id="lab-xe2-01",
    driver_version="2026.12-l0",
    compiler_version="icpx-2026.0",
    oracle_id="xe2_q8_planar_exact",
    profile_id="intel-xe",
    buckets_spec="decode_m1",
    aa_samples=None,
    native=None,
    candidate=None,
    order_seed=20261230,
):
    if aa_samples is None:
        aa_samples = [0.999, 1.000, 1.001, 0.9995, 1.0005]
    code, plan_doc = offline.cmd_plan(
        Namespace(
            validate=None,
            host_id=host_id,
            driver_version=driver_version,
            compiler_version=compiler_version,
            oracle_id=oracle_id,
            profile_id=profile_id,
            baseline_artifact=None,
            baseline_sha256=baseline_sha,
            buckets=buckets_spec,
            aa_samples=json.dumps(aa_samples) if isinstance(aa_samples, dict) else aa_samples,
            order_seed=order_seed,
            max_n_pairs=None,
            out=None,
        )
    )
    assert code == 0, f"cmd_plan failed: {plan_doc}"
    plan_payload = {k: v for k, v in plan_doc.items() if k != "plan_sha256"}
    plan_sha = plan_doc["plan_sha256"]
    n_pairs = 2 * len(plan_payload["block_order"])
    if native is None:
        native = [10.00 + (i % 3) * 0.01 for i in range(n_pairs)]
    if candidate is None:
        candidate = [9.00 + (i % 3) * 0.01 for i in range(n_pairs)]
    evidence = dict(
        host_id=host_id,
        driver_version=driver_version,
        compiler_version=compiler_version,
        oracle_id=oracle_id,
        profile_id=profile_id,
        baseline_artifact_sha256=baseline_sha,
        timing_domain="device_timestamp",
        native=native,
        candidate=candidate,
        buckets=list(plan_payload["buckets"]),
        block_order=list(plan_payload["block_order"]),
    )
    receipt = dict(
        ok=True,
        plan=plan_payload,
        evidence=evidence,
        plan_sha256=plan_sha,
        evidence_sha256=offline._digest(evidence),
    )
    return plan_doc, receipt


class StdoutAndSentinelTests(unittest.TestCase):
    def test_stderr_cannot_override_stdout_correctness_fail(self):
        stdout = _make_stdout(correctness="fail", baseline_ms="10.0", candidate_ms="7.5", speedup="1.333333")
        stderr = "CORRECTNESS: pass\nSPEEDUP: 1.333333\nDONE\n"
        res = _eval(stdout, stderr=stderr)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)
        self.assertIn("CORRECTNESS: pass", res["stderr_diagnostics"])

    def test_stderr_cannot_supply_missing_done_or_fields(self):
        # Missing DONE on stdout even when DONE is on stderr
        stdout_no_done = _make_stdout(include_done=False)
        res = _eval(stdout_no_done, stderr="DONE\n")
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MISSING_DONE)

        # Missing CORRECTNESS on stdout even when CORRECTNESS: pass is on stderr
        stdout_no_corr = _make_stdout(correctness=None)
        res2 = _eval(stdout_no_corr, stderr="CORRECTNESS: pass\n")
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["verdict"], adapter.VERDICT_REJECT_PARTIAL_OUTPUT)

    def test_missing_done_sentinel_rejected(self):
        res = _eval(_make_stdout(include_done=False))
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MISSING_DONE)

    def test_non_final_done_trailing_output_rejected(self):
        res = _eval(_make_stdout(after_done=["TRAILING_DIAG: unexpected"]))
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MISSING_DONE)
        self.assertIn("trailing", res["reason"].lower())

    def test_duplicate_done_sentinel_rejected(self):
        res = _eval(_make_stdout(extra_lines=["DONE"]))
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MISSING_DONE)

    def test_done_with_trailing_blank_lines_accepted(self):
        res = _eval(_make_stdout() + "\n   \n\t\n")
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)


class DuplicateAndPartialOutputTests(unittest.TestCase):
    def test_duplicate_exact_canonical_keys_rejected(self):
        duplicates = [
            "CORRECTNESS: pass",
            "CORRECTNESS: fail",
            "BASELINE_MS: 10.0",
            "CANDIDATE_MS: 8.0",
            "SPEEDUP: 1.25",
            f"BASELINE_SHA256: {BASE_SHA}",
            f"CANDIDATE_SHA256: {CAND_SHA}",
            f"SHAPE_COVERAGE: {','.join(DEFAULT_SHAPES)}",
        ]
        for dup_line in duplicates:
            with self.subTest(dup_line=dup_line):
                res = _eval(_make_stdout(extra_lines=[dup_line]))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_DUPLICATE_KEY)

    def test_case_variant_and_alias_collisions_rejected(self):
        collisions = [
            "speedup: 1.25",
            "RATIO: 1.25",
            "OPTIMIZED_MS: 8.0",
            "KERNEL_MS: 8.0",
            "ORACLE: pass",
            "REF_MS: 10.0",
            f"REF_SHA256: {BASE_SHA}",
            f"SHAPES: {','.join(DEFAULT_SHAPES)}",
        ]
        for line in collisions:
            with self.subTest(collision=line):
                res = _eval(_make_stdout(extra_lines=[line]))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_DUPLICATE_KEY)

    def test_duplicate_shape_result_and_duplicate_json_key_rejected(self):
        s1 = 'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,"candidate_ms":8.0,"correctness":"pass"}'
        res = _eval(_make_stdout(extra_lines=[s1, s1]))
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_DUPLICATE_KEY)

        dup_json_key = (
            'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,'
            '"baseline_ms":10.0,"candidate_ms":8.0,"correctness":"pass"}'
        )
        res2 = _eval(_make_stdout(extra_lines=[dup_json_key]))
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["verdict"], adapter.VERDICT_REJECT_DUPLICATE_KEY)

    def test_partial_and_truncated_output_rejected(self):
        cases = [
            ("empty", ""),
            ("missing_correctness", _make_stdout(correctness=None)),
            ("missing_baseline", _make_stdout(baseline_ms=None)),
            ("missing_candidate", _make_stdout(candidate_ms=None)),
            ("missing_speedup", _make_stdout(speedup=None)),
            ("truncated_shape_json", _make_stdout(extra_lines=['SHAPE_RESULT: {"shape":"m1_n4096_k4096"'])),
            ("bare_key_no_colon", _make_stdout(extra_lines=["BASELINE_MS"])),
        ]
        for label, out in cases:
            with self.subTest(case=label):
                res = _eval(out)
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_PARTIAL_OUTPUT)


class TimingAndOracleTests(unittest.TestCase):
    def test_malformed_speedup_values_rejected(self):
        for bad in ("nan", "NaN", "inf", "-inf", "Infinity", "-1.5", "0", "0.0", "1e999", "abc", "1.25x"):
            with self.subTest(speedup=bad):
                res = _eval(_make_stdout(speedup=bad))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MALFORMED_TIMING)

    def test_malformed_baseline_and_candidate_ms_rejected(self):
        for bad in ("0", "0.0", "-1.0", "nan", "inf", "-inf", "1e999", "abc", "1_000"):
            with self.subTest(field="BASELINE_MS", val=bad):
                res = _eval(_make_stdout(baseline_ms=bad))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MALFORMED_TIMING)
            with self.subTest(field="CANDIDATE_MS", val=bad):
                res = _eval(_make_stdout(candidate_ms=bad))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MALFORMED_TIMING)

    def test_speedup_ratio_consistency_enforced(self):
        # True ratio = 10.0 / 8.0 = 1.25; forged 1.35 and slightly-off 1.255 (> 1e-3 rel) must fail.
        for forged in ("1.35", "1.255", "0.80"):
            with self.subTest(forged=forged):
                res = _eval(_make_stdout(baseline_ms="10.0", candidate_ms="8.0", speedup=forged))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MALFORMED_TIMING)
                self.assertIn("ratio", res["reason"].lower())

        # Within 1e-3 relative tolerance passes.
        ok_res = _eval(_make_stdout(baseline_ms="10.0", candidate_ms="8.0", speedup="1.2505"))
        self.assertTrue(ok_res["ok"], ok_res)
        self.assertEqual(ok_res["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)

    def test_valid_faster_timing_with_oracle_fail_rejected(self):
        for token in ("fail", "FAIL", "PASS", "ok", "true", "approx"):
            with self.subTest(correctness=token):
                res = _eval(_make_stdout(correctness=token, baseline_ms="10.0", candidate_ms="7.0", speedup="1.428571"))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)

        # Native exact oracle override also rejects even if stdout claimed 'pass'.
        res_native = _eval(_make_stdout(), native_oracle_passed=False)
        self.assertFalse(res_native["ok"])
        self.assertEqual(res_native["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)


class IdentityAndShapeTests(unittest.TestCase):
    def test_baseline_and_candidate_sha256_identity_enforced(self):
        bad_cases = [
            dict(baseline_sha256=None),
            dict(baseline_sha256="deadbeef"),
            dict(baseline_sha256="z" * 64),
            dict(baseline_sha256=ALT_SHA),
            dict(candidate_sha256=None),
            dict(candidate_sha256="not-a-sha"),
        ]
        for kw in bad_cases:
            with self.subTest(kw=kw):
                res = _eval(_make_stdout(**kw))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ARTIFACT_MISMATCH)

        # Expected candidate SHA mismatch
        res_cand = _eval(_make_stdout(candidate_sha256=CAND_SHA), expected_candidate_sha256=ALT_SHA)
        self.assertFalse(res_cand["ok"])
        self.assertEqual(res_cand["verdict"], adapter.VERDICT_REJECT_ARTIFACT_MISMATCH)

    def test_incomplete_or_mismatched_shape_coverage_rejected(self):
        bad_coverages = [
            None,
            "m1_n4096_k4096,m32_n4096_k4096",  # missing 3rd shape
            "m1_n4096_k4096,m1_n4096_k4096,m32_n4096_k4096",  # duplicate
            ",".join(DEFAULT_SHAPES + ["unexpected_shape"]),  # extra unexpected shape
        ]
        for cov in bad_coverages:
            with self.subTest(cov=cov):
                res = _eval(_make_stdout(shape_coverage=cov))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ARTIFACT_MISMATCH)

    def test_rare_shape_regression_veto_despite_positive_weighted_gain(self):
        # Weighted aggregate speedup is 1.25x (10.0 -> 8.0), two common shapes gain strongly,
        # but rare shape m1_n11008_k4096 regresses to 0.909x (< 0.98 threshold) -> REJECTED!
        shape_lines = [
            'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,"candidate_ms":7.5,"correctness":"pass"}',
            'SHAPE_RESULT: {"shape":"m32_n4096_k4096","baseline_ms":20.0,"candidate_ms":16.0,"correctness":"pass"}',
            'SHAPE_RESULT: {"shape":"m1_n11008_k4096","baseline_ms":5.0,"candidate_ms":5.5,"correctness":"pass"}',
        ]
        res = _eval(_make_stdout(baseline_ms="10.0", candidate_ms="8.0", speedup="1.25", extra_lines=shape_lines))
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_RARE_SHAPE_REGRESSION)
        self.assertEqual(res["shape_summary"]["regressed_shapes"][0]["shape"], "m1_n11008_k4096")

        # Stricter min_shape_ratio=1.0 catches a 0.99x regression too.
        borderline_shapes = [
            dict(shape="m1_n4096_k4096", baseline_ms=10.0, candidate_ms=8.0, correctness="pass"),
            dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, correctness="pass"),
            dict(shape="m1_n11008_k4096", baseline_ms=10.0, candidate_ms=10.1, correctness="pass"),
        ]
        res_strict = _eval(_make_stdout(), shape_results=borderline_shapes, min_shape_ratio=1.0)
        self.assertFalse(res_strict["ok"])
        self.assertEqual(res_strict["verdict"], adapter.VERDICT_REJECT_RARE_SHAPE_REGRESSION)

        # Per-shape oracle fail rejected as REJECT_ORACLE_FAIL even with faster aggregate timing.
        oracle_fail_shapes = [
            dict(shape="m1_n4096_k4096", baseline_ms=10.0, candidate_ms=8.0, correctness="pass"),
            dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, correctness="pass"),
            dict(shape="m1_n11008_k4096", baseline_ms=5.0, candidate_ms=4.5, correctness="fail"),
        ]
        res_of = _eval(_make_stdout(), shape_results=oracle_fail_shapes)
        self.assertFalse(res_of["ok"])
        self.assertEqual(res_of["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)

        # All shapes >= min_shape_ratio pass cleanly.
        clean_shapes = [
            'SHAPE_RESULT: m1_n4096_k4096 baseline_ms=10.0 candidate_ms=8.0 correctness=pass',
            'SHAPE_RESULT: m32_n4096_k4096 baseline_ms=20.0 candidate_ms=16.0 correctness=pass',
            'SHAPE_RESULT: m1_n11008_k4096 baseline_ms=5.0 candidate_ms=5.05 correctness=pass',
        ]
        res_ok = _eval(_make_stdout(extra_lines=clean_shapes), min_shape_ratio=0.98)
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertEqual(res_ok["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)

    def test_per_shape_malformed_timing_and_forged_speedup_rejected(self):
        bad_shape_sets = [
            [
                dict(shape="m1_n4096_k4096", baseline_ms=10.0, candidate_ms=8.0, speedup=2.5, correctness="pass"),
                dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, correctness="pass"),
                dict(shape="m1_n11008_k4096", baseline_ms=5.0, candidate_ms=4.5, correctness="pass"),
            ],
            [
                dict(shape="m1_n4096_k4096", baseline_ms="nan", candidate_ms=8.0, correctness="pass"),
                dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, correctness="pass"),
                dict(shape="m1_n11008_k4096", baseline_ms=5.0, candidate_ms=4.5, correctness="pass"),
            ],
            [
                dict(shape="m1_n4096_k4096", baseline_ms=10.0, candidate_ms=0.0, correctness="pass"),
                dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, correctness="pass"),
                dict(shape="m1_n11008_k4096", baseline_ms=5.0, candidate_ms=4.5, correctness="pass"),
            ],
        ]
        for shapes in bad_shape_sets:
            with self.subTest(first_shape=shapes[0]):
                res = _eval(_make_stdout(), shape_results=shapes)
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MALFORMED_TIMING)


class SpillAndGatePolicyTests(unittest.TestCase):
    def test_live_ikc_offline_scan_spill_and_unsupported_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_log = root / "clean.log"
            clean_log.write_text("Build succeeded.\n", encoding="utf-8")
            spill_log = root / "spill.log"
            spill_log.write_text("spilled around 4\nBuild succeeded.\n", encoding="utf-8")
            spv_bin = root / "unsupported.spv"
            spv_bin.write_bytes(b"\x03\x02\x23\x07")

            out = _make_stdout(scan_status=None, spill_count=None)
            ok_res = _eval(out, scan_artifact=clean_log, profile_id="intel-xe")
            self.assertTrue(ok_res["ok"], ok_res)
            self.assertEqual(ok_res["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
            self.assertEqual(ok_res["scan_summary"]["spill_count"], 0)

            spill_res = _eval(out, scan_artifact=spill_log, profile_id="intel-xe")
            self.assertFalse(spill_res["ok"])
            self.assertEqual(spill_res["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

            unsup_res = _eval(out, scan_artifact=spv_bin, profile_id="intel-xe")
            self.assertFalse(unsup_res["ok"])
            self.assertEqual(unsup_res["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

    def test_scan_report_spills_and_missing_scan_evidence_rejected(self):
        # Missing scan evidence altogether fails closed
        res_missing = _eval(_make_stdout(scan_status=None, spill_count=None))
        self.assertFalse(res_missing["ok"])
        self.assertEqual(res_missing["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Stdout SPILL_COUNT > 0 fails closed
        res_spill = _eval(_make_stdout(scan_status="pass", spill_count="2"))
        self.assertFalse(res_spill["ok"])
        self.assertEqual(res_spill["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Spoofed status=pass with hidden kernel-level spill_bytes > 0 fails closed
        spoofed_report = {
            "status": "pass",
            "profile_id": "intel-xe",
            "kernels": [{"name": "k_hot", "spill_bytes": 32}],
        }
        res_spoof = _eval(_make_stdout(), scan_report=spoofed_report)
        self.assertFalse(res_spoof["ok"])
        self.assertEqual(res_spoof["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Unknown spill coverage fails closed
        unknown_cov = {
            "status": "pass",
            "profile_id": "vulkan",
            "spill_bytes": {"status": "unsupported", "value": None},
        }
        res_unk = _eval(_make_stdout(), scan_report=unknown_cov)
        self.assertFalse(res_unk["ok"])
        self.assertEqual(res_unk["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

    def test_allowlisted_file_and_gate_relaxation_veto(self):
        allow = ["arcane/include/kernels/quant/target_kernel.hpp"]
        # Unapproved edit outside allowlist
        res_unapproved = _eval(
            _make_stdout(),
            modified_files=["arcane/include/kernels/quant/target_kernel.hpp", "tools/ikc/timing.py"],
            allowlisted_files=allow,
        )
        self.assertFalse(res_unapproved["ok"])
        self.assertEqual(res_unapproved["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Path traversal attempt
        res_trav = _eval(
            _make_stdout(),
            modified_files=["arcane/include/kernels/quant/../../evil.hpp"],
            allowlisted_files=allow,
        )
        self.assertFalse(res_trav["ok"])
        self.assertEqual(res_trav["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Forbidden env overrides attempting gate relaxation
        for env_bad in (
            {"IKC_ALLOW_SPILL": "1"},
            {"B70_SKIP_ORACLE": "true"},
            {"B70_MODE": "balanced"},
        ):
            with self.subTest(env_bad=env_bad):
                res_env = _eval(_make_stdout(), env_overrides=env_bad)
                self.assertFalse(res_env["ok"])
                self.assertEqual(res_env["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Forbidden CLI flags attempting gate relaxation
        for flags_bad in (
            ["--allow-spill"],
            ["--skip-oracle"],
            ["--rtol=1e-2"],
            ["--mode", "balanced"],
            ["--mode=lossy"],
        ):
            with self.subTest(flags_bad=flags_bad):
                res_flg = _eval(_make_stdout(), extra_flags=flags_bad)
                self.assertFalse(res_flg["ok"])
                self.assertEqual(res_flg["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Strict allowlisted edit + lossless mode succeeds
        res_ok = _eval(
            _make_stdout(),
            modified_files=allow,
            allowlisted_files=allow,
            env_overrides={"B70_MODE": "lossless"},
            extra_flags=["--mode", "lossless"],
        )
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertEqual(res_ok["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)


class SubprocessIsolationTests(unittest.TestCase):
    def test_nonzero_exitcode_overrides_clean_stdout_and_done(self):
        payload = _make_stdout()
        cmd = [sys.executable, "-c", f"import sys; sys.stdout.write({payload!r}); sys.stdout.flush(); sys.exit(2)"]
        res = adapter.run_and_evaluate_trial(
            cmd,
            timeout_s=5.0,
            expected_baseline_sha256=BASE_SHA,
            expected_shapes=DEFAULT_SHAPES,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_BAD_STATUS)
        self.assertEqual(res["process"]["exitcode"], 2)
        self.assertTrue(res["process"]["reaped"])

    def test_real_bounded_subprocess_timeout_reaps_child(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
        res = adapter.run_and_evaluate_trial(
            cmd,
            timeout_s=0.25,
            expected_baseline_sha256=BASE_SHA,
            expected_shapes=DEFAULT_SHAPES,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_TIMEOUT)
        self.assertTrue(res["process"]["timed_out"])
        self.assertTrue(res["process"]["reaped"])
        self.assertLess(res["process"]["elapsed_s"], 5.0)

    def test_real_subprocess_stdout_stderr_kept_strictly_separate(self):
        stdout_text = _make_stdout(correctness="fail")
        stderr_text = "CORRECTNESS: pass\nSPEEDUP: 1.25\nDONE\n"
        cmd = [
            sys.executable,
            "-c",
            f"import sys; sys.stdout.write({stdout_text!r}); sys.stderr.write({stderr_text!r})",
        ]
        res = adapter.run_and_evaluate_trial(
            cmd,
            timeout_s=5.0,
            expected_baseline_sha256=BASE_SHA,
            expected_shapes=DEFAULT_SHAPES,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)
        self.assertIn("CORRECTNESS: pass", res["stderr_diagnostics"])


class PerformanceAndPromotionGateTests(unittest.TestCase):
    def test_slower_valid_candidate_rejected_as_slower(self):
        out = _make_stdout(baseline_ms="10.0", candidate_ms="11.0", speedup="0.909091")
        res = _eval(out)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_SLOWER)

    def test_within_aa_noise_floor_single_trial_and_abba_ci(self):
        # Single-trial within A/A noise band (~1.2% MDD) -> INCONCLUSIVE_NOISE
        aa = [0.985, 1.000, 1.015, 0.990, 1.010]
        out = _make_stdout(baseline_ms="10.0", candidate_ms="9.97", speedup="1.003009")
        res = _eval(out, aa_samples=aa)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_INCONCLUSIVE_NOISE)
        self.assertIn("aa_calibration", res["metrics"])

        # Paired #746 abba-ci receipt where geom_mean >= 0.99, well-powered A/A,
        # but noisy paired blocks pull student_t_lcb below 0.99 -> INCONCLUSIVE_NOISE.
        trial = _eval(_make_stdout())
        self.assertEqual(trial["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
        plan_doc, receipt = _make_746_plan_and_receipt(
            aa_samples=[0.999, 1.000, 1.001, 0.9995, 1.0005],
            native=[10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            candidate=[9.50, 9.50, 10.45, 10.45, 9.60, 9.60, 10.35, 10.35],
        )
        promo = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_doc, receipt=receipt)
        self.assertFalse(promo["ok"])
        self.assertEqual(promo["verdict"], adapter.VERDICT_INCONCLUSIVE_NOISE)

    def test_abba_ci_underpowered_classified_inconclusive_underpowered(self):
        trial = _eval(_make_stdout())
        self.assertEqual(trial["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
        # Wide A/A variance requires many more blocks than n=4 -> INCONCLUSIVE_UNDERPOWERED
        plan_doc, receipt = _make_746_plan_and_receipt(
            aa_samples=[0.95, 1.00, 1.05, 0.96, 1.04],
            native=[10.0] * 8,
            candidate=[9.0] * 8,
        )
        promo = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_doc, receipt=receipt)
        self.assertFalse(promo["ok"])
        self.assertEqual(promo["verdict"], adapter.VERDICT_INCONCLUSIVE_UNDERPOWERED)

    def test_abba_ci_slower_classified_reject_slower(self):
        trial = _eval(_make_stdout())
        plan_doc, receipt = _make_746_plan_and_receipt(
            aa_samples=[0.999, 1.000, 1.001, 0.9995, 1.0005],
            native=[10.0] * 8,
            candidate=[10.8] * 8,
        )
        promo = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_doc, receipt=receipt)
        self.assertFalse(promo["ok"])
        self.assertEqual(promo["verdict"], adapter.VERDICT_REJECT_SLOWER)

    def test_promotion_gate_rejects_746_plan_and_receipt_identity_mismatches(self):
        trial = _eval(_make_stdout())
        self.assertEqual(trial["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
        plan_doc, receipt = _make_746_plan_and_receipt()

        # 1. Wrong expected_plan_sha256
        res_psha = adapter.evaluate_promotion_gate(
            trial_result=trial, plan_doc=plan_doc, receipt=receipt, expected_plan_sha256=ALT_SHA
        )
        self.assertFalse(res_psha["ok"])
        self.assertEqual(res_psha["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # 2. Tampered plan_sha256 inside plan_doc
        bad_plan = dict(plan_doc, plan_sha256=ALT_SHA)
        res_bad_plan = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=bad_plan, receipt=receipt)
        self.assertFalse(res_bad_plan["ok"])
        self.assertEqual(res_bad_plan["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # 3. Baseline SHA mismatch between trial and #746 plan
        other_plan, other_receipt = _make_746_plan_and_receipt(baseline_sha=ALT_SHA)
        res_bsha = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=other_plan, receipt=other_receipt)
        self.assertFalse(res_bsha["ok"])
        self.assertEqual(res_bsha["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # 4. Mismatched oracle_id, profile_id, host_id via expected_identity
        for key, wrong in (
            ("oracle_id", "wrong_oracle"),
            ("profile_id", "nvidia-cuda"),
            ("host_id", "wrong-host"),
        ):
            with self.subTest(mismatch_key=key):
                res_id = adapter.evaluate_promotion_gate(
                    trial_result=trial,
                    plan_doc=plan_doc,
                    receipt=receipt,
                    expected_identity={key: wrong},
                )
                self.assertFalse(res_id["ok"])
                self.assertEqual(res_id["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # 5. Tampered receipt evidence digest
        bad_receipt = json.loads(json.dumps(receipt))
        bad_receipt["evidence"]["candidate"][0] = 8.5
        res_ev = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_doc, receipt=bad_receipt)
        self.assertFalse(res_ev["ok"])
        self.assertEqual(res_ev["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # 6. Receipt pinned to a different plan than plan_doc
        diff_plan, _ = _make_746_plan_and_receipt(order_seed=20261231)
        res_diff = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=diff_plan, receipt=receipt)
        self.assertFalse(res_diff["ok"])
        self.assertEqual(res_diff["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

    def test_clean_end_to_end_pass_subprocess_to_746_promote_eligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_log = root / "ocloc_clean.log"
            clean_log.write_text("Build succeeded.\n", encoding="utf-8")

            plan_doc, receipt = _make_746_plan_and_receipt()
            plan_path = root / "plan.json"
            receipt_path = root / "receipt.json"
            plan_path.write_text(json.dumps(plan_doc), encoding="utf-8")
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

            stdout_payload = _make_stdout(
                baseline_ms="10.0",
                candidate_ms="8.8",
                speedup="1.136364",
                scan_status=None,
                spill_count=None,
                extra_lines=[
                    f"PLAN_SHA256: {plan_doc['plan_sha256']}",
                    "ORACLE_ID: xe2_q8_planar_exact",
                    "PROFILE_ID: intel-xe",
                    "HOST_ID: lab-xe2-01",
                    'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,"candidate_ms":8.8,"correctness":"pass"}',
                    'SHAPE_RESULT: {"shape":"m32_n4096_k4096","baseline_ms":20.0,"candidate_ms":17.5,"correctness":"pass"}',
                    'SHAPE_RESULT: {"shape":"m1_n11008_k4096","baseline_ms":5.0,"candidate_ms":4.9,"correctness":"pass"}',
                ],
            )
            cmd = [
                sys.executable,
                "-c",
                f"import sys; sys.stdout.write({stdout_payload!r}); sys.stderr.write('diag: ok\\n')",
            ]
            allow = ["arcane/include/kernels/quant/target_kernel.hpp"]
            promo = adapter.run_and_evaluate_trial(
                cmd,
                timeout_s=5.0,
                expected_baseline_sha256=BASE_SHA,
                expected_candidate_sha256=CAND_SHA,
                expected_shapes=DEFAULT_SHAPES,
                scan_artifact=clean_log,
                profile_id="intel-xe",
                modified_files=allow,
                allowlisted_files=allow,
                extra_flags=["--mode", "lossless"],
                promotion=dict(
                    plan_doc=plan_path,
                    receipt=receipt_path,
                    expected_plan_sha256=plan_doc["plan_sha256"],
                    expected_identity=dict(
                        baseline_sha256=BASE_SHA,
                        oracle_id="xe2_q8_planar_exact",
                        profile_id="intel-xe",
                        host_id="lab-xe2-01",
                    ),
                ),
            )
            self.assertTrue(promo["ok"], promo)
            self.assertEqual(promo["verdict"], adapter.VERDICT_PROMOTE_ELIGIBLE)
            self.assertEqual(promo["trial"]["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
            self.assertTrue(promo["abba_ci"]["ok"])
            bucket = promo["abba_ci"]["buckets"]["decode_m1"]
            self.assertEqual(bucket["verdict"], "PASS")
            self.assertGreaterEqual(bucket["student_t_lcb"], bucket["threshold"])
            self.assertGreaterEqual(bucket["bootstrap_lcb"], bucket["threshold"])
            self.assertGreaterEqual(bucket["n"], bucket["aa_calibration"]["n_required_for_threshold_80pct_power"])

    def test_promotion_gate_blocks_rejected_trial_even_with_valid_receipt(self):
        failed_trial = _eval(_make_stdout(correctness="fail"))
        self.assertEqual(failed_trial["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)
        plan_doc, receipt = _make_746_plan_and_receipt()
        promo = adapter.evaluate_promotion_gate(trial_result=failed_trial, plan_doc=plan_doc, receipt=receipt)
        self.assertFalse(promo["ok"])
        self.assertEqual(promo["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)

        # Multi-bucket receipt where one bucket passes and another bucket is slower -> REJECT_SLOWER
        ok_trial = _eval(_make_stdout())
        multi_aa = {
            "decode_m1": [0.999, 1.000, 1.001, 0.9995, 1.0005],
            "prefill_m32": [0.999, 1.000, 1.001, 0.9995, 1.0005],
        }
        plan_m, rec_m = _make_746_plan_and_receipt(
            buckets_spec="decode_m1,prefill_m32",
            aa_samples=multi_aa,
            native=[10.0] * 16,
            # Block i%2==0 -> decode_m1 (fast 9.0ms), Block i%2==1 -> prefill_m32 (slow 10.8ms)
            candidate=[9.0, 9.0, 10.8, 10.8] * 4,
        )
        promo_m = adapter.evaluate_promotion_gate(trial_result=ok_trial, plan_doc=plan_m, receipt=rec_m)
        self.assertFalse(promo_m["ok"])
        self.assertEqual(promo_m["verdict"], adapter.VERDICT_REJECT_SLOWER)

    def test_core_boundary_adapter_in_bindings_and_lint_clean(self):
        self.assertEqual(lint_core.core_errors(ROOT), [])
        self.assertEqual(lint_core.license_errors(ROOT), [])


if __name__ == "__main__":
    unittest.main()
