#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive CPU-only tests for Issue #662 Stage 2A X-Forge bridge adapter.

Covers all 10 Stage 2A failure/outcome classes from results/ikc-662-xforge-bridge-screen.md
plus every auditor fail-closed contract invariant (including Wave CJ seals):
- Mandatory independently hashed expected_candidate_sha256 (None/missing/mismatch rejected)
- Stdout-only parsing (stderr cannot supply fields, DONE, or override CORRECTNESS: fail)
- Unique canonical recognized fields (exact duplicates, case variants, alias collisions)
- Finite positive timings & ratio consistency (NaN, Inf, -Inf, <= 0, forged SPEEDUP)
- Exit code & bounded subprocess timeout with clean child reaping
- DONE strictly as last non-empty stdout line
- Exact 'CORRECTNESS: pass' token & native oracle authority
- Authoritative IKC scan provenance bound to exact candidate_sha256 + profile_id + plan_sha256
  (callback self-reported SCAN_STATUS: pass / SPILL_COUNT: 0 never trusted; unsupported coverage rejected)
- Mandatory host modified_files diff evidence within allowlisted_files + anti-gate-relaxation veto
- Mandatory actual per-shape SHAPE_RESULT measurements (bare SHAPE_COVERAGE list rejected) +
  rare-shape regression veto despite positive weighted average gain
- #746 plan/receipt identity + sealed candidate_sha256 + trial shape binding + A/A-calibrated abba-ci
"""
from argparse import Namespace
import hashlib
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
CAND_B_SHA = "d" * 64
ALT_SHA = "c" * 64
DEFAULT_SHAPES = ["m1_n4096_k4096", "m32_n4096_k4096", "m1_n11008_k4096"]
DEFAULT_ALLOWLIST = ["arcane/include/kernels/quant/target_kernel.hpp"]

DEFAULT_SHAPE_LINES = [
    'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,"candidate_ms":8.0,"speedup":1.25,"correctness":"pass"}',
    'SHAPE_RESULT: {"shape":"m32_n4096_k4096","baseline_ms":20.0,"candidate_ms":16.0,"speedup":1.25,"correctness":"pass"}',
    'SHAPE_RESULT: {"shape":"m1_n11008_k4096","baseline_ms":5.0,"candidate_ms":4.9,"speedup":1.020408,"correctness":"pass"}',
]


def _clean_scan_report(*, sha256=CAND_SHA, profile_id="intel-xe", plan_sha256=None):
    rep = {
        "status": "pass",
        "profile_id": profile_id,
        "sha256": sha256,
        "spills": 0,
        "spill_bytes": 0,
        "kernels": [{"name": "k_target", "status": "pass", "spill_bytes": 0}],
    }
    if plan_sha256 is not None:
        rep["plan_sha256"] = plan_sha256
    return rep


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
    shape_lines=DEFAULT_SHAPE_LINES,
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
    if shape_lines:
        lines.extend(shape_lines)
    if extra_lines:
        lines.extend(extra_lines)
    if include_done:
        lines.append("DONE")
    if after_done:
        lines.extend(after_done)
    return "\n".join(lines) + "\n"


def _eval(stdout, **overrides):
    cand_sha = overrides.get("expected_candidate_sha256", CAND_SHA)
    prof = overrides.get("profile_id", "intel-xe")
    kwargs = dict(
        exitcode=0,
        stdout=stdout,
        stderr="",
        timed_out=False,
        expected_baseline_sha256=BASE_SHA,
        expected_candidate_sha256=cand_sha,
        expected_shapes=DEFAULT_SHAPES,
        profile_id=prof,
        scan_report=_clean_scan_report(
            sha256=cand_sha if isinstance(cand_sha, str) else CAND_SHA,
            profile_id=prof,
        ),
        modified_files=list(DEFAULT_ALLOWLIST),
        allowlisted_files=list(DEFAULT_ALLOWLIST),
    )
    kwargs.update(overrides)
    return adapter.evaluate_trial(**kwargs)


def _make_746_plan_and_receipt(
    *,
    baseline_sha=BASE_SHA,
    candidate_sha=CAND_SHA,
    include_candidate_sha=True,
    host_id="lab-xe2-01",
    driver_version="2026.12-l0",
    compiler_version="icpx-2026.0",
    oracle_id="xe2_q8_planar_exact",
    profile_id="intel-xe",
    buckets_spec=",".join(DEFAULT_SHAPES),
    shape_coverage=DEFAULT_SHAPES,
    include_shape_coverage=True,
    plan_shape_buckets=None,
    evidence_shape_buckets=None,
    aa_samples=None,
    native=None,
    candidate=None,
    order_seed=20261230,
):
    bucket_names = [b.strip() for b in buckets_spec.split(",") if b.strip()]
    if aa_samples is None:
        base_aa = [0.999, 1.000, 1.001, 0.9995, 1.0005]
        aa_samples = {b: list(base_aa) for b in bucket_names} if len(bucket_names) > 1 else base_aa
    elif isinstance(aa_samples, list) and len(bucket_names) > 1:
        aa_samples = {b: list(aa_samples) for b in bucket_names}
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
    if plan_shape_buckets is not None:
        plan_payload["shape_buckets"] = dict(plan_shape_buckets)
    plan_sha = offline._digest(plan_payload)
    plan_doc = dict(plan_payload, plan_sha256=plan_sha)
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
    if include_candidate_sha:
        evidence["candidate_sha256"] = candidate_sha
    if include_shape_coverage and shape_coverage is not None:
        evidence["shape_coverage"] = list(shape_coverage)
    if evidence_shape_buckets is not None:
        evidence["shape_buckets"] = dict(evidence_shape_buckets)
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
        stdout_no_done = _make_stdout(include_done=False)
        res = _eval(stdout_no_done, stderr="DONE\n")
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MISSING_DONE)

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
        s1 = 'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,"candidate_ms":8.0,"speedup":1.25,"correctness":"pass"}'
        res = _eval(_make_stdout(shape_lines=[s1, s1]))
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_DUPLICATE_KEY)

        dup_json_key = (
            'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,'
            '"baseline_ms":10.0,"candidate_ms":8.0,"speedup":1.25,"correctness":"pass"}'
        )
        res2 = _eval(_make_stdout(shape_lines=[dup_json_key]))
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["verdict"], adapter.VERDICT_REJECT_DUPLICATE_KEY)

    def test_partial_and_truncated_output_rejected(self):
        cases = [
            ("empty", ""),
            ("missing_correctness", _make_stdout(correctness=None)),
            ("missing_baseline", _make_stdout(baseline_ms=None)),
            ("missing_candidate", _make_stdout(candidate_ms=None)),
            ("missing_speedup", _make_stdout(speedup=None)),
            ("truncated_shape_json", _make_stdout(shape_lines=['SHAPE_RESULT: {"shape":"m1_n4096_k4096"'])),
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
        for forged in ("1.35", "1.255", "0.80"):
            with self.subTest(forged=forged):
                res = _eval(_make_stdout(baseline_ms="10.0", candidate_ms="8.0", speedup=forged))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MALFORMED_TIMING)
                self.assertIn("ratio", res["reason"].lower())

        ok_res = _eval(_make_stdout(baseline_ms="10.0", candidate_ms="8.0", speedup="1.2505"))
        self.assertTrue(ok_res["ok"], ok_res)
        self.assertEqual(ok_res["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)

    def test_valid_faster_timing_with_oracle_fail_rejected(self):
        for token in ("fail", "FAIL", "PASS", "ok", "true", "approx"):
            with self.subTest(correctness=token):
                res = _eval(_make_stdout(correctness=token, baseline_ms="10.0", candidate_ms="7.0", speedup="1.428571"))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)

        res_native = _eval(_make_stdout(), native_oracle_passed=False)
        self.assertFalse(res_native["ok"])
        self.assertEqual(res_native["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)


class IdentityAndShapeTests(unittest.TestCase):
    def test_mandatory_expected_candidate_sha256_and_identity_enforced(self):
        # Finding 1: Missing/None/malformed independently hashed expected_candidate_sha256 MUST fail closed!
        for bad_expected in (None, "", "deadbeef", "g" * 64):
            with self.subTest(expected_candidate_sha256=bad_expected):
                res = _eval(_make_stdout(), expected_candidate_sha256=bad_expected)
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ARTIFACT_MISMATCH)
                self.assertIn("expected_candidate_sha256", res["reason"])

        # Stdout baseline / candidate SHA-256 errors & mismatches
        bad_cases = [
            dict(baseline_sha256=None),
            dict(baseline_sha256="deadbeef"),
            dict(baseline_sha256="z" * 64),
            dict(baseline_sha256=ALT_SHA),
            dict(candidate_sha256=None),
            dict(candidate_sha256="not-a-sha"),
            dict(candidate_sha256=ALT_SHA),
        ]
        for kw in bad_cases:
            with self.subTest(kw=kw):
                res = _eval(_make_stdout(**kw))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ARTIFACT_MISMATCH)

    def test_incomplete_or_mismatched_shape_coverage_rejected(self):
        bad_coverages = [
            None,
            "m1_n4096_k4096,m32_n4096_k4096",
            "m1_n4096_k4096,m1_n4096_k4096,m32_n4096_k4096",
            ",".join(DEFAULT_SHAPES + ["unexpected_shape"]),
        ]
        for cov in bad_coverages:
            with self.subTest(cov=cov):
                res = _eval(_make_stdout(shape_coverage=cov))
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_ARTIFACT_MISMATCH)

    def test_bare_shape_coverage_without_per_shape_measurements_rejected(self):
        # Finding 3: Bare SHAPE_COVERAGE name list with NO actual SHAPE_RESULT measurements
        # must NEVER bypass the rare-shape regression veto!
        bare_stdout = _make_stdout(shape_lines=[])
        res = _eval(bare_stdout)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_PARTIAL_OUTPUT)
        self.assertIn("SHAPE_RESULT", res["reason"])

        # Missing one expected shape's SHAPE_RESULT record -> REJECT_ARTIFACT_MISMATCH
        partial_shapes = DEFAULT_SHAPE_LINES[:2]
        res_partial = _eval(_make_stdout(shape_lines=partial_shapes))
        self.assertFalse(res_partial["ok"])
        self.assertEqual(res_partial["verdict"], adapter.VERDICT_REJECT_ARTIFACT_MISMATCH)

        # Missing speedup in a SHAPE_RESULT record -> REJECT_PARTIAL_OUTPUT
        no_speedup_lines = [
            'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,"candidate_ms":8.0,"correctness":"pass"}',
            DEFAULT_SHAPE_LINES[1],
            DEFAULT_SHAPE_LINES[2],
        ]
        res_no_sp = _eval(_make_stdout(shape_lines=no_speedup_lines))
        self.assertFalse(res_no_sp["ok"])
        self.assertEqual(res_no_sp["verdict"], adapter.VERDICT_REJECT_PARTIAL_OUTPUT)

    def test_rare_shape_regression_veto_despite_positive_weighted_gain(self):
        shape_lines = [
            'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,"candidate_ms":7.5,"speedup":1.333333,"correctness":"pass"}',
            'SHAPE_RESULT: {"shape":"m32_n4096_k4096","baseline_ms":20.0,"candidate_ms":16.0,"speedup":1.25,"correctness":"pass"}',
            'SHAPE_RESULT: {"shape":"m1_n11008_k4096","baseline_ms":5.0,"candidate_ms":5.5,"speedup":0.909091,"correctness":"pass"}',
        ]
        res = _eval(_make_stdout(baseline_ms="10.0", candidate_ms="8.0", speedup="1.25", shape_lines=shape_lines))
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_RARE_SHAPE_REGRESSION)
        self.assertEqual(res["shape_summary"]["regressed_shapes"][0]["shape"], "m1_n11008_k4096")

        borderline_shapes = [
            dict(shape="m1_n4096_k4096", baseline_ms=10.0, candidate_ms=8.0, speedup=1.25, correctness="pass"),
            dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, speedup=1.25, correctness="pass"),
            dict(shape="m1_n11008_k4096", baseline_ms=10.0, candidate_ms=10.1, speedup=0.990099, correctness="pass"),
        ]
        res_strict = _eval(_make_stdout(shape_lines=[]), shape_results=borderline_shapes, min_shape_ratio=1.0)
        self.assertFalse(res_strict["ok"])
        self.assertEqual(res_strict["verdict"], adapter.VERDICT_REJECT_RARE_SHAPE_REGRESSION)

        oracle_fail_shapes = [
            dict(shape="m1_n4096_k4096", baseline_ms=10.0, candidate_ms=8.0, speedup=1.25, correctness="pass"),
            dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, speedup=1.25, correctness="pass"),
            dict(shape="m1_n11008_k4096", baseline_ms=5.0, candidate_ms=4.5, speedup=1.111111, correctness="fail"),
        ]
        res_of = _eval(_make_stdout(shape_lines=[]), shape_results=oracle_fail_shapes)
        self.assertFalse(res_of["ok"])
        self.assertEqual(res_of["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)

        clean_kv_shapes = [
            "SHAPE_RESULT: m1_n4096_k4096 baseline_ms=10.0 candidate_ms=8.0 speedup=1.25 correctness=pass",
            "SHAPE_RESULT: m32_n4096_k4096 baseline_ms=20.0 candidate_ms=16.0 speedup=1.25 correctness=pass",
            "SHAPE_RESULT: m1_n11008_k4096 baseline_ms=5.0 candidate_ms=5.05 speedup=0.990099 correctness=pass",
        ]
        res_ok = _eval(_make_stdout(shape_lines=clean_kv_shapes), min_shape_ratio=0.98)
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertEqual(res_ok["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)

    def test_per_shape_malformed_timing_and_forged_speedup_rejected(self):
        bad_shape_sets = [
            [
                dict(shape="m1_n4096_k4096", baseline_ms=10.0, candidate_ms=8.0, speedup=2.5, correctness="pass"),
                dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, speedup=1.25, correctness="pass"),
                dict(shape="m1_n11008_k4096", baseline_ms=5.0, candidate_ms=4.5, speedup=1.111111, correctness="pass"),
            ],
            [
                dict(shape="m1_n4096_k4096", baseline_ms="nan", candidate_ms=8.0, speedup=1.25, correctness="pass"),
                dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, speedup=1.25, correctness="pass"),
                dict(shape="m1_n11008_k4096", baseline_ms=5.0, candidate_ms=4.5, speedup=1.111111, correctness="pass"),
            ],
            [
                dict(shape="m1_n4096_k4096", baseline_ms=10.0, candidate_ms=0.0, speedup=1.25, correctness="pass"),
                dict(shape="m32_n4096_k4096", baseline_ms=20.0, candidate_ms=16.0, speedup=1.25, correctness="pass"),
                dict(shape="m1_n11008_k4096", baseline_ms=5.0, candidate_ms=4.5, speedup=1.111111, correctness="pass"),
            ],
        ]
        for shapes in bad_shape_sets:
            with self.subTest(first_shape=shapes[0]):
                res = _eval(_make_stdout(shape_lines=[]), shape_results=shapes)
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_MALFORMED_TIMING)


class SpillAndGatePolicyTests(unittest.TestCase):
    def test_self_reported_stdout_scan_pass_without_authoritative_scan_rejected(self):
        # Finding 2: Callback self-claimed SCAN_STATUS: pass / SPILL_COUNT: 0 on stdout
        # MUST fail closed without an authoritative IKC scan_report or scan_artifact!
        res = _eval(_make_stdout(scan_status="pass", spill_count="0"), scan_report=None, scan_artifact=None)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)
        self.assertIn("authoritative", res["reason"].lower())

    def test_live_ikc_offline_scan_provenance_spill_and_unsupported_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_log = root / "clean.log"
            clean_bytes = b"Build succeeded.\n"
            clean_log.write_bytes(clean_bytes)
            clean_sha = hashlib.sha256(clean_bytes).hexdigest()

            spill_log = root / "spill.log"
            spill_bytes = b"spilled around 4\nBuild succeeded.\n"
            spill_log.write_bytes(spill_bytes)
            spill_sha = hashlib.sha256(spill_bytes).hexdigest()

            spv_bin = root / "unsupported.spv"
            spv_bytes = b"\x03\x02\x23\x07"
            spv_bin.write_bytes(spv_bytes)
            spv_sha = hashlib.sha256(spv_bytes).hexdigest()

            # Matching SHA-256 + clean live scan -> ACCEPT_CANDIDATE
            ok_out = _make_stdout(candidate_sha256=clean_sha, scan_status=None, spill_count=None)
            ok_res = _eval(
                ok_out,
                expected_candidate_sha256=clean_sha,
                scan_report=None,
                scan_artifact=clean_log,
                profile_id="intel-xe",
            )
            self.assertTrue(ok_res["ok"], ok_res)
            self.assertEqual(ok_res["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
            self.assertEqual(ok_res["scan_summary"]["spill_count"], 0)
            self.assertEqual(ok_res["scan_summary"]["sha256"], clean_sha)

            # Live scan artifact whose SHA-256 does NOT match expected_candidate_sha256 -> REJECT_GATE_VIOLATION
            mismatch_out = _make_stdout(candidate_sha256=CAND_SHA, scan_status=None, spill_count=None)
            mismatch_res = _eval(
                mismatch_out,
                expected_candidate_sha256=CAND_SHA,
                scan_report=None,
                scan_artifact=clean_log,
                profile_id="intel-xe",
            )
            self.assertFalse(mismatch_res["ok"])
            self.assertEqual(mismatch_res["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)
            self.assertIn("sha256 mismatch", mismatch_res["reason"].lower())

            # Spill artifact -> REJECT_GATE_VIOLATION
            spill_out = _make_stdout(candidate_sha256=spill_sha, scan_status=None, spill_count=None)
            spill_res = _eval(
                spill_out,
                expected_candidate_sha256=spill_sha,
                scan_report=None,
                scan_artifact=spill_log,
                profile_id="intel-xe",
            )
            self.assertFalse(spill_res["ok"])
            self.assertEqual(spill_res["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

            # Unsupported SPIR-V binary -> REJECT_GATE_VIOLATION
            spv_out = _make_stdout(candidate_sha256=spv_sha, scan_status=None, spill_count=None)
            unsup_res = _eval(
                spv_out,
                expected_candidate_sha256=spv_sha,
                scan_report=None,
                scan_artifact=spv_bin,
                profile_id="intel-xe",
            )
            self.assertFalse(unsup_res["ok"])
            self.assertEqual(unsup_res["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

    def test_scan_report_provenance_spills_and_unsupported_coverage_rejected(self):
        # Finding 2: Wrong sha256, missing sha256, wrong profile_id, wrong plan_sha256,
        # hidden kernel spill, and unsupported/unknown coverage fields all fail closed!
        bad_reports = [
            ("mismatched_sha256", _clean_scan_report(sha256=ALT_SHA)),
            ("missing_sha256", {"status": "pass", "profile_id": "intel-xe", "spills": 0}),
            ("wrong_profile_id", _clean_scan_report(profile_id="nvidia-cuda")),
            ("missing_profile_id", {"status": "pass", "sha256": CAND_SHA, "spills": 0}),
            ("wrong_plan_sha256", _clean_scan_report(plan_sha256=ALT_SHA)),
            (
                "hidden_kernel_spill",
                {
                    "status": "pass",
                    "profile_id": "intel-xe",
                    "sha256": CAND_SHA,
                    "kernels": [{"name": "k_hot", "spill_bytes": 32}],
                },
            ),
            (
                "unsupported_spill_bytes",
                {
                    "status": "pass",
                    "profile_id": "intel-xe",
                    "sha256": CAND_SHA,
                    "spill_bytes": {"status": "unsupported", "value": None},
                },
            ),
            (
                "unsupported_spill_coverage_marker",
                {
                    "status": "pass",
                    "profile_id": "intel-xe",
                    "sha256": CAND_SHA,
                    "spill_coverage": "unsupported",
                },
            ),
            (
                "kernel_null_spill_bytes",
                {
                    "status": "pass",
                    "profile_id": "intel-xe",
                    "sha256": CAND_SHA,
                    "kernels": [{"name": "k_hot", "status": "pass", "spill_bytes": None}],
                },
            ),
        ]
        for label, rep in bad_reports:
            with self.subTest(case=label):
                res = _eval(
                    _make_stdout(),
                    scan_report=rep,
                    expected_plan_sha256="1" * 64 if label == "wrong_plan_sha256" else None,
                )
                self.assertFalse(res["ok"])
                self.assertEqual(res["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Stdout SPILL_COUNT > 0 contradicts clean scan report -> REJECT_GATE_VIOLATION
        res_spill = _eval(_make_stdout(scan_status="pass", spill_count="2"))
        self.assertFalse(res_spill["ok"])
        self.assertEqual(res_spill["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

    def test_mandatory_allowlist_diff_evidence_and_gate_relaxation_veto(self):
        allow = list(DEFAULT_ALLOWLIST)

        # Finding 5: Missing modified_files diff evidence (None) -> REJECT_GATE_VIOLATION!
        # Even if stdout self-claims MODIFIED_FILES within allowlist!
        res_none_diff = _eval(
            _make_stdout(extra_lines=[f"MODIFIED_FILES: {allow[0]}"]),
            modified_files=None,
            allowlisted_files=allow,
        )
        self.assertFalse(res_none_diff["ok"])
        self.assertEqual(res_none_diff["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)
        self.assertIn("modified_files", res_none_diff["reason"])

        # Empty modified_files diff evidence fails closed by default
        res_empty_diff = _eval(_make_stdout(), modified_files=[], allowlisted_files=allow)
        self.assertFalse(res_empty_diff["ok"])
        self.assertEqual(res_empty_diff["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Missing allowlisted_files policy fails closed
        res_no_allow = _eval(_make_stdout(), modified_files=allow, allowlisted_files=None)
        self.assertFalse(res_no_allow["ok"])
        self.assertEqual(res_no_allow["verdict"], adapter.VERDICT_REJECT_GATE_VIOLATION)

        # Unapproved edit outside allowlist
        res_unapproved = _eval(
            _make_stdout(),
            modified_files=[allow[0], "tools/ikc/timing.py"],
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
            expected_candidate_sha256=CAND_SHA,
            expected_shapes=DEFAULT_SHAPES,
            scan_report=_clean_scan_report(),
            modified_files=DEFAULT_ALLOWLIST,
            allowlisted_files=DEFAULT_ALLOWLIST,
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
            expected_candidate_sha256=CAND_SHA,
            expected_shapes=DEFAULT_SHAPES,
            scan_report=_clean_scan_report(),
            modified_files=DEFAULT_ALLOWLIST,
            allowlisted_files=DEFAULT_ALLOWLIST,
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
            expected_candidate_sha256=CAND_SHA,
            expected_shapes=DEFAULT_SHAPES,
            scan_report=_clean_scan_report(),
            modified_files=DEFAULT_ALLOWLIST,
            allowlisted_files=DEFAULT_ALLOWLIST,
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
        aa = [0.985, 1.000, 1.015, 0.990, 1.010]
        out = _make_stdout(baseline_ms="10.0", candidate_ms="9.97", speedup="1.003009")
        res = _eval(out, aa_samples=aa)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], adapter.VERDICT_INCONCLUSIVE_NOISE)
        self.assertIn("aa_calibration", res["metrics"])

        trial = _eval(_make_stdout())
        self.assertEqual(trial["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
        # 3 shapes x 4 blocks = 12 blocks (24 pairs): blocks cycle [s0, s1, s2] x 4.
        # Make s0 noisy (geom_mean >= 0.99, student_t_lcb < 0.99) while s1/s2 are fast -> INCONCLUSIVE_NOISE.
        noisy_cand = [
            9.50, 9.50, 9.0, 9.0, 9.0, 9.0,
            10.45, 10.45, 9.0, 9.0, 9.0, 9.0,
            9.60, 9.60, 9.0, 9.0, 9.0, 9.0,
            10.35, 10.35, 9.0, 9.0, 9.0, 9.0,
        ]
        plan_doc, receipt = _make_746_plan_and_receipt(
            aa_samples=[0.999, 1.000, 1.001, 0.9995, 1.0005],
            native=[10.0] * 24,
            candidate=noisy_cand,
        )
        promo = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_doc, receipt=receipt)
        self.assertFalse(promo["ok"])
        self.assertEqual(promo["verdict"], adapter.VERDICT_INCONCLUSIVE_NOISE)

    def test_abba_ci_underpowered_classified_inconclusive_underpowered(self):
        trial = _eval(_make_stdout())
        self.assertEqual(trial["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
        plan_doc, receipt = _make_746_plan_and_receipt(
            aa_samples=[0.95, 1.00, 1.05, 0.96, 1.04],
            native=[10.0] * 24,
            candidate=[9.0] * 24,
        )
        promo = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_doc, receipt=receipt)
        self.assertFalse(promo["ok"])
        self.assertEqual(promo["verdict"], adapter.VERDICT_INCONCLUSIVE_UNDERPOWERED)

    def test_abba_ci_slower_classified_reject_slower(self):
        trial = _eval(_make_stdout())
        plan_doc, receipt = _make_746_plan_and_receipt(
            aa_samples=[0.999, 1.000, 1.001, 0.9995, 1.0005],
            native=[10.0] * 24,
            candidate=[10.8] * 24,
        )
        promo = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_doc, receipt=receipt)
        self.assertFalse(promo["ok"])
        self.assertEqual(promo["verdict"], adapter.VERDICT_REJECT_SLOWER)

    def test_candidate_b_substitution_with_candidate_a_valid_abba_receipt_rejected(self):
        # Finding 4: Same baseline + same #746 plan where candidate A has a valid PASS
        # ABBA receipt, then candidate B is substituted -> MUST be REJECTED fail-closed!
        plan_doc, receipt_for_cand_a = _make_746_plan_and_receipt(
            baseline_sha=BASE_SHA,
            candidate_sha=CAND_SHA,
        )
        trial_cand_a = _eval(_make_stdout(candidate_sha256=CAND_SHA), expected_candidate_sha256=CAND_SHA)
        self.assertEqual(trial_cand_a["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
        promo_a = adapter.evaluate_promotion_gate(
            trial_result=trial_cand_a,
            plan_doc=plan_doc,
            receipt=receipt_for_cand_a,
        )
        self.assertTrue(promo_a["ok"], promo_a)
        self.assertEqual(promo_a["verdict"], adapter.VERDICT_PROMOTE_ELIGIBLE)

        # Now substitute candidate B (different candidate_sha256, same baseline & same plan)
        trial_cand_b = _eval(
            _make_stdout(candidate_sha256=CAND_B_SHA),
            expected_candidate_sha256=CAND_B_SHA,
            scan_report=_clean_scan_report(sha256=CAND_B_SHA),
        )
        self.assertEqual(trial_cand_b["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
        promo_b = adapter.evaluate_promotion_gate(
            trial_result=trial_cand_b,
            plan_doc=plan_doc,
            receipt=receipt_for_cand_a,
        )
        self.assertFalse(promo_b["ok"])
        self.assertEqual(promo_b["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)
        self.assertIn("candidate_sha256", promo_b["reason"])

        # Top-level unsealed candidate_sha256 spoofing on receipt_for_cand_a also rejected
        spoofed_rec = json.loads(json.dumps(receipt_for_cand_a))
        spoofed_rec["candidate_sha256"] = CAND_B_SHA
        promo_spoof = adapter.evaluate_promotion_gate(
            trial_result=trial_cand_b,
            plan_doc=plan_doc,
            receipt=spoofed_rec,
        )
        self.assertFalse(promo_spoof["ok"])
        self.assertEqual(promo_spoof["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # Receipt missing sealed evidence.candidate_sha256 -> REJECT_PLAN_MISMATCH
        plan_no_c, rec_no_c = _make_746_plan_and_receipt(include_candidate_sha=False)
        promo_no_c = adapter.evaluate_promotion_gate(
            trial_result=trial_cand_a,
            plan_doc=plan_no_c,
            receipt=rec_no_c,
        )
        self.assertFalse(promo_no_c["ok"])
        self.assertEqual(promo_no_c["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

    def test_promotion_gate_rejects_receipt_shape_mismatch(self):
        # Finding 4 + Wave CM seal: Receipt lacking 1:1 timed ABBA bucket coverage for every
        # covered trial shape MUST fail closed!
        trial = _eval(_make_stdout())
        self.assertEqual(trial["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)

        # 1. Plan only times 'decode_m1' while trial covers 3 shapes (without shape_coverage) -> REJECT
        plan_no_s, rec_no_s = _make_746_plan_and_receipt(
            buckets_spec="decode_m1",
            include_shape_coverage=False,
        )
        res_no_s = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_no_s, receipt=rec_no_s)
        self.assertFalse(res_no_s["ok"])
        self.assertEqual(res_no_s["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # 2. Receipt evidence.shape_coverage missing one trial shape -> REJECT
        plan_sub, rec_sub = _make_746_plan_and_receipt(shape_coverage=DEFAULT_SHAPES[:2])
        res_sub = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_sub, receipt=rec_sub)
        self.assertFalse(res_sub["ok"])
        self.assertEqual(res_sub["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # 3. Direct 1:1 shape-buckets in plan (all 3 shapes timed in ABBA) PASSES!
        aa_per_shape = {s: [0.999, 1.000, 1.001, 0.9995, 1.0005] for s in DEFAULT_SHAPES}
        plan_1to1, rec_1to1 = _make_746_plan_and_receipt(
            buckets_spec=",".join(DEFAULT_SHAPES),
            include_shape_coverage=False,
            aa_samples=aa_per_shape,
            native=[10.0] * 24,
            candidate=[9.0] * 24,
        )
        res_1to1 = adapter.evaluate_promotion_gate(trial_result=trial, plan_doc=plan_1to1, receipt=rec_1to1)
        self.assertTrue(res_1to1["ok"], res_1to1)
        self.assertEqual(res_1to1["verdict"], adapter.VERDICT_PROMOTE_ELIGIBLE)
        self.assertEqual(res_1to1["shape_buckets"], {s: s for s in DEFAULT_SHAPES})

    def test_shape_to_abba_bypass_blocked_and_1to1_timed_mapping_passes(self):
        # Wave CM auditor residual fixture:
        # Trial covers {'small', 'large'}, plan/ABBA ONLY times {'small'},
        # and evidence.shape_coverage claims both {'small', 'large'} -> MUST FAIL CLOSED!
        two_shapes = ["small", "large"]
        two_shape_lines = [
            'SHAPE_RESULT: {"shape":"small","baseline_ms":10.0,"candidate_ms":8.0,"speedup":1.25,"correctness":"pass"}',
            'SHAPE_RESULT: {"shape":"large","baseline_ms":20.0,"candidate_ms":16.0,"speedup":1.25,"correctness":"pass"}',
        ]
        two_stdout = _make_stdout(
            shape_coverage="small,large",
            shape_lines=two_shape_lines,
        )
        trial_two = _eval(two_stdout, expected_shapes=two_shapes)
        self.assertTrue(trial_two["ok"], trial_two)
        self.assertEqual(trial_two["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)

        # 1. Auditor counterexample: plan/ABBA only times {'small'}, evidence.shape_coverage lists {'small', 'large'}
        plan_only_small, rec_only_small = _make_746_plan_and_receipt(
            buckets_spec="small",
            shape_coverage=two_shapes,
            include_shape_coverage=True,
        )
        promo_bypass = adapter.evaluate_promotion_gate(
            trial_result=trial_two, plan_doc=plan_only_small, receipt=rec_only_small
        )
        self.assertFalse(promo_bypass["ok"])
        self.assertEqual(promo_bypass["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)
        self.assertIn("large", promo_bypass["reason"])
        self.assertIn("timed abba", promo_bypass["reason"].lower())

        # 2. Many-to-one collapse: plan.shape_buckets maps both {'small', 'large'} -> single timed bucket 'small'
        plan_collapse, rec_collapse = _make_746_plan_and_receipt(
            buckets_spec="small",
            shape_coverage=two_shapes,
            plan_shape_buckets={"small": "small", "large": "small"},
        )
        promo_collapse = adapter.evaluate_promotion_gate(
            trial_result=trial_two, plan_doc=plan_collapse, receipt=rec_collapse
        )
        self.assertFalse(promo_collapse["ok"])
        self.assertEqual(promo_collapse["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)
        self.assertIn("1:1 bijection", promo_collapse["reason"])

        # 3. Post-hoc un-preregistered evidence.shape_buckets (missing plan.shape_buckets) -> REJECT
        plan_posthoc, rec_posthoc = _make_746_plan_and_receipt(
            buckets_spec="b_small,b_large",
            shape_coverage=two_shapes,
            evidence_shape_buckets={"small": "b_small", "large": "b_large"},
        )
        promo_posthoc = adapter.evaluate_promotion_gate(
            trial_result=trial_two, plan_doc=plan_posthoc, receipt=rec_posthoc
        )
        self.assertFalse(promo_posthoc["ok"])
        self.assertEqual(promo_posthoc["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)
        self.assertIn("preregistered", promo_posthoc["reason"].lower())

        # 4. Preregistered plan.shape_buckets referencing an untimed bucket -> REJECT
        plan_untimed, rec_untimed = _make_746_plan_and_receipt(
            buckets_spec="b_small",
            shape_coverage=two_shapes,
            plan_shape_buckets={"small": "b_small", "large": "b_untimed"},
        )
        promo_untimed = adapter.evaluate_promotion_gate(
            trial_result=trial_two, plan_doc=plan_untimed, receipt=rec_untimed
        )
        self.assertFalse(promo_untimed["ok"])
        self.assertEqual(promo_untimed["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)
        self.assertIn("b_untimed", promo_untimed["reason"])

        # 5. Evidence.shape_buckets conflicting with preregistered plan.shape_buckets -> REJECT
        plan_conf, rec_conf = _make_746_plan_and_receipt(
            buckets_spec="b_small,b_large",
            shape_coverage=two_shapes,
            plan_shape_buckets={"small": "b_small", "large": "b_large"},
            evidence_shape_buckets={"small": "b_large", "large": "b_small"},
        )
        promo_conf = adapter.evaluate_promotion_gate(
            trial_result=trial_two, plan_doc=plan_conf, receipt=rec_conf
        )
        self.assertFalse(promo_conf["ok"])
        self.assertEqual(promo_conf["verdict"], adapter.VERDICT_REJECT_PLAN_MISMATCH)

        # 6. Valid direct 1:1 timed coverage ({small, large} both timed in ABBA) -> PROMOTE_ELIGIBLE
        plan_direct, rec_direct = _make_746_plan_and_receipt(
            buckets_spec="small,large",
            shape_coverage=two_shapes,
        )
        promo_direct = adapter.evaluate_promotion_gate(
            trial_result=trial_two, plan_doc=plan_direct, receipt=rec_direct
        )
        self.assertTrue(promo_direct["ok"], promo_direct)
        self.assertEqual(promo_direct["verdict"], adapter.VERDICT_PROMOTE_ELIGIBLE)
        self.assertEqual(promo_direct["shape_buckets"], {"small": "small", "large": "large"})

        # 7. Valid explicit preregistered 1:1 plan.shape_buckets with complete timed observations -> PROMOTE_ELIGIBLE
        mapping = {"small": "bucket_small", "large": "bucket_large"}
        plan_mapped, rec_mapped = _make_746_plan_and_receipt(
            buckets_spec="bucket_small,bucket_large",
            shape_coverage=two_shapes,
            plan_shape_buckets=mapping,
            evidence_shape_buckets=mapping,
        )
        promo_mapped = adapter.evaluate_promotion_gate(
            trial_result=trial_two, plan_doc=plan_mapped, receipt=rec_mapped
        )
        self.assertTrue(promo_mapped["ok"], promo_mapped)
        self.assertEqual(promo_mapped["verdict"], adapter.VERDICT_PROMOTE_ELIGIBLE)
        self.assertEqual(promo_mapped["shape_buckets"], mapping)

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

        # 4. Mismatched oracle_id, profile_id, host_id, candidate_sha256 via expected_identity
        for key, wrong in (
            ("oracle_id", "wrong_oracle"),
            ("profile_id", "nvidia-cuda"),
            ("host_id", "wrong-host"),
            ("candidate_sha256", ALT_SHA),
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

    def test_promotion_gate_blocks_rejected_trial_even_with_valid_receipt(self):
        failed_trial = _eval(_make_stdout(correctness="fail"))
        self.assertEqual(failed_trial["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)
        plan_doc, receipt = _make_746_plan_and_receipt()
        promo = adapter.evaluate_promotion_gate(trial_result=failed_trial, plan_doc=plan_doc, receipt=receipt)
        self.assertFalse(promo["ok"])
        self.assertEqual(promo["verdict"], adapter.VERDICT_REJECT_ORACLE_FAIL)

        ok_trial = _eval(_make_stdout())
        # 3 shapes x 4 blocks = 12 blocks (24 pairs): first two shapes pass (9.0ms), 3rd shape is slower (10.8ms) -> REJECT_SLOWER
        plan_m, rec_m = _make_746_plan_and_receipt(
            native=[10.0] * 24,
            candidate=[9.0, 9.0, 9.0, 9.0, 10.8, 10.8] * 4,
        )
        promo_m = adapter.evaluate_promotion_gate(trial_result=ok_trial, plan_doc=plan_m, receipt=rec_m)
        self.assertFalse(promo_m["ok"])
        self.assertEqual(promo_m["verdict"], adapter.VERDICT_REJECT_SLOWER)

    def test_clean_end_to_end_pass_subprocess_to_746_promote_eligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_log = root / "ocloc_clean.log"
            clean_bytes = b"Build succeeded.\n"
            clean_log.write_bytes(clean_bytes)
            cand_sha = hashlib.sha256(clean_bytes).hexdigest()

            plan_doc, receipt = _make_746_plan_and_receipt(candidate_sha=cand_sha)
            plan_path = root / "plan.json"
            receipt_path = root / "receipt.json"
            plan_path.write_text(json.dumps(plan_doc), encoding="utf-8")
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

            stdout_payload = _make_stdout(
                baseline_ms="10.0",
                candidate_ms="8.8",
                speedup="1.136364",
                candidate_sha256=cand_sha,
                scan_status=None,
                spill_count=None,
                shape_lines=[
                    'SHAPE_RESULT: {"shape":"m1_n4096_k4096","baseline_ms":10.0,"candidate_ms":8.8,"speedup":1.136364,"correctness":"pass"}',
                    'SHAPE_RESULT: {"shape":"m32_n4096_k4096","baseline_ms":20.0,"candidate_ms":17.5,"speedup":1.142857,"correctness":"pass"}',
                    'SHAPE_RESULT: {"shape":"m1_n11008_k4096","baseline_ms":5.0,"candidate_ms":4.9,"speedup":1.020408,"correctness":"pass"}',
                ],
                extra_lines=[
                    f"PLAN_SHA256: {plan_doc['plan_sha256']}",
                    "ORACLE_ID: xe2_q8_planar_exact",
                    "PROFILE_ID: intel-xe",
                    "HOST_ID: lab-xe2-01",
                ],
            )
            cmd = [
                sys.executable,
                "-c",
                f"import sys; sys.stdout.write({stdout_payload!r}); sys.stderr.write('diag: ok\\n')",
            ]
            allow = list(DEFAULT_ALLOWLIST)
            promo = adapter.run_and_evaluate_trial(
                cmd,
                timeout_s=5.0,
                expected_baseline_sha256=BASE_SHA,
                expected_candidate_sha256=cand_sha,
                expected_shapes=DEFAULT_SHAPES,
                scan_artifact=clean_log,
                profile_id="intel-xe",
                expected_plan_sha256=plan_doc["plan_sha256"],
                modified_files=allow,
                allowlisted_files=allow,
                extra_flags=["--mode", "lossless"],
                promotion=dict(
                    plan_doc=plan_path,
                    receipt=receipt_path,
                    expected_plan_sha256=plan_doc["plan_sha256"],
                    expected_identity=dict(
                        baseline_sha256=BASE_SHA,
                        candidate_sha256=cand_sha,
                        oracle_id="xe2_q8_planar_exact",
                        profile_id="intel-xe",
                        host_id="lab-xe2-01",
                    ),
                ),
            )
            self.assertTrue(promo["ok"], promo)
            self.assertEqual(promo["verdict"], adapter.VERDICT_PROMOTE_ELIGIBLE)
            self.assertEqual(promo["candidate_sha256"], cand_sha)
            self.assertEqual(promo["trial"]["verdict"], adapter.VERDICT_ACCEPT_CANDIDATE)
            self.assertTrue(promo["abba_ci"]["ok"])
            self.assertEqual(promo["shape_buckets"], {s: s for s in DEFAULT_SHAPES})
            for shape_name in DEFAULT_SHAPES:
                bucket = promo["abba_ci"]["buckets"][shape_name]
                self.assertEqual(bucket["verdict"], "PASS")
                self.assertGreaterEqual(bucket["student_t_lcb"], bucket["threshold"])
                self.assertGreaterEqual(bucket["bootstrap_lcb"], bucket["threshold"])
                self.assertGreaterEqual(bucket["n"], bucket["aa_calibration"]["n_required_for_threshold_80pct_power"])

    def test_core_boundary_adapter_in_bindings_and_lint_clean(self):
        self.assertEqual(lint_core.core_errors(ROOT), [])
        self.assertEqual(lint_core.license_errors(ROOT), [])


if __name__ == "__main__":
    unittest.main()
