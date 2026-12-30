#!/usr/bin/env python3
"""CPU unit tests for tools/v211_receipt_audit.py (Wave DK)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import v211_receipt_audit as audit  # noqa: E402


class TestV211ReceiptAuditCPU(unittest.TestCase):
    """Cross-platform offline unit tests for strict JSON, path leaks, arithmetic, and #790/#795 cohorts."""

    def test_strict_json_rejects_nan_and_infinity(self) -> None:
        for bad_payload in (
            '{"tok_s": NaN}',
            '{"tok_s": Infinity}',
            '{"tok_s": -Infinity}',
            '{"nested": [1.0, NaN]}',
            '{"unclosed": 1',
        ):
            with self.subTest(bad_payload=bad_payload):
                with self.assertRaises(ValueError):
                    audit.parse_json_strict(bad_payload)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_nan.json"
            p.write_text('{"summary": {"tok_s": NaN}}\n', encoding="utf-8")
            res = audit.audit_receipt_file(p, "results/bad_nan.json")
            self.assertFalse(res.strict_json_ok)
            self.assertFalse(res.passed)
            self.assertEqual(res.json_findings[0].check, "strict_json")

    def test_path_leak_detection_and_clean_relative_paths(self) -> None:
        dirty_doc = {
            "host": "test-node",
            "posix_home": "/home/alice/repo/build/b70_engine",
            "posix_users": "/Users/bob/models/m.gguf",
            "posix_mnt": "/mnt/raid-models/lfm25.gguf",
            "posix_root": "/root/.cache/model.gguf",
            "win_user": r"C:\Users\Alice\AppData\Local\Temp\ocloc.exe",
            "win_prog": r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\bin\nvcc.exe",
            "clean_rel": "arcane/build/b70_engine",
        }
        leaks = audit.scan_path_leaks(dirty_doc)
        kinds = {f.details["leak_kind"] for f in leaks}
        self.assertEqual(
            kinds,
            {"posix_home", "posix_users", "posix_mnt", "posix_root", "windows_user_path", "windows_local_root"},
        )
        self.assertEqual(len(leaks), 6)

        clean_doc = {
            "binary": "arcane/build/b70_engine",
            "model": "LFM2-VL-1.6B-Q8_0.gguf",
            "url": "https://github.com/steveseguin/b70-optimization-lab",
            "note": "relative path results/foo.json and /v1/chat/completions",
        }
        self.assertEqual(audit.scan_path_leaks(clean_doc), [])

    def test_arithmetic_recomputation_pass_and_tamper_detection(self) -> None:
        good_doc = {
            "host": "turind8",
            "burst_wall_s": 10.0,
            "total_count": 3,
            "total_completion_tokens": 300,
            "aggregate_tok_s": 30.0,
            "pass_count": 2,
            "http_200_count": 3,
            "error_count": 1,
            "requests": [
                {"completion_tokens": 100, "passed": True, "http_status": 200, "error": None},
                {"completion_tokens": 120, "passed": True, "http_status": 200, "error": ""},
                {"completion_tokens": 80, "passed": False, "http_status": 200, "error": "grade_fail"},
            ],
            "nested": {
                "burst_summary": {
                    "burst_wall_s": 4.0,
                    "total_completion_tokens": 200,
                    "aggregate_tok_s": 50.0,
                    "pass_count": 2,
                    "http_200_count": 2,
                },
                "burst_requests": [
                    {"usage": {"completion_tokens": 90}, "pass": True, "http_status": 200},
                    {"usage": {"completion_tokens": 110}, "pass": True, "http_status": 200},
                ],
            },
        }
        checks, passed, findings, verified = audit.check_arithmetic(good_doc)
        self.assertGreaterEqual(checks, 10)
        self.assertEqual(checks, passed)
        self.assertEqual(findings, [])
        self.assertGreater(len(verified), 0)

        # Tamper headline aggregate_tok_s, pass_count, and total_completion_tokens
        bad_doc = json.loads(json.dumps(good_doc))
        bad_doc["aggregate_tok_s"] = 45.0  # true = 30.0
        bad_doc["pass_count"] = 3  # true = 2
        bad_doc["nested"]["burst_summary"]["total_completion_tokens"] = 999  # true = 200
        bad_doc["error_count"] = 0  # true = 1
        checks2, passed2, findings2, _ = audit.check_arithmetic(bad_doc)
        self.assertEqual(len(findings2), 4)
        self.assertEqual(checks2 - passed2, 4)

    def test_799_muse_actual_shape_agg_rates_headline_duplicates_and_bad_walls(self) -> None:
        """Seal #799: Muse DP6 agg_completion/prompt rates, nested $.summary copies, dual aliases, bad walls, unverified."""
        base_muse = {
            "summary": {
                "part2_dp6_pass": "6/6",
                "part2_dp6_total_prompt_tokens": 216295,
                "part2_dp6_total_completion_tokens": 2272,
                "part2_dp6_wall_s": 34.527,
                "part2_dp6_agg_prompt_tok_s": 6264.5,
                "part2_dp6_agg_completion_tok_s": 65.8,
            },
            "pre_fix_null_repro": {
                "burst_wall_s": None,
                "goodput_tok_s": None,
                "requests": [],
            },
            "part2_dp6_raw": {
                "burst_wall_s": 34.527,
                "http_200_count": 6,
                "pass_count": 6,
                "total_reqs": 6,
                "total_prompt_tokens": 216295,
                "total_completion_tokens": 2272,
                "agg_prompt_tok_s": 6264.5,
                "agg_completion_tok_s": 65.8,
                "requests": [
                    {"prompt_tokens": 36049, "completion_tokens": 379, "passed": True, "http_status": 200},
                    {"prompt_tokens": 36049, "completion_tokens": 379, "passed": True, "http_status": 200},
                    {"prompt_tokens": 36049, "completion_tokens": 379, "passed": True, "http_status": 200},
                    {"prompt_tokens": 36049, "completion_tokens": 379, "passed": True, "http_status": 200},
                    {"prompt_tokens": 36049, "completion_tokens": 378, "passed": True, "http_status": 200},
                    {"prompt_tokens": 36050, "completion_tokens": 378, "passed": True, "http_status": 200},
                ],
            },
        }
        checks, passed, findings, verified = audit.check_arithmetic(base_muse)
        self.assertEqual(findings, [])
        self.assertEqual(checks, passed)
        v_locs = {v["location"] for v in verified}
        for must_have in (
            "$.part2_dp6_raw.agg_completion_tok_s",
            "$.part2_dp6_raw.agg_prompt_tok_s",
            "$.summary.part2_dp6_agg_completion_tok_s",
            "$.summary.part2_dp6_agg_prompt_tok_s",
            "$.summary.part2_dp6_wall_s",
            "$.summary.part2_dp6_pass",
        ):
            self.assertIn(must_have, v_locs)

        # Negative cases — every single #799 mutation MUST fail closed!
        mutations = {
            "wrong_raw_completion_rate": lambda d: d["part2_dp6_raw"].__setitem__("agg_completion_tok_s", 9999.0),
            "wrong_raw_prompt_rate": lambda d: d["part2_dp6_raw"].__setitem__("agg_prompt_tok_s", 9999.0),
            "wrong_summary_completion_rate": lambda d: d["summary"].__setitem__("part2_dp6_agg_completion_tok_s", 9999.0),
            "wrong_summary_prompt_rate": lambda d: d["summary"].__setitem__("part2_dp6_agg_prompt_tok_s", 9999.0),
            "wrong_summary_wall": lambda d: d["summary"].__setitem__("part2_dp6_wall_s", 10.0),
            "wrong_summary_pass_ratio": lambda d: d["summary"].__setitem__("part2_dp6_pass", "5/6"),
            "contradictory_dual_alias": lambda d: d["part2_dp6_raw"].__setitem__("goodput_tok_s", 999.0),
            "zero_wall_with_asserted_rate": lambda d: (
                d["part2_dp6_raw"].__setitem__("burst_wall_s", 0.0),
                d["summary"].__setitem__("part2_dp6_wall_s", 0.0),
            ),
            "missing_wall_with_asserted_rate": lambda d: (
                d["part2_dp6_raw"].pop("burst_wall_s"),
                d["summary"].pop("part2_dp6_wall_s"),
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                doc = json.loads(json.dumps(base_muse))
                mutate(doc)
                _, _, f_mut, _ = audit.check_arithmetic(doc)
                self.assertGreater(len(f_mut), 0, f"Mutation {label} must fail closed")

        # Unknown schema with 0 per-request checks must report UNVERIFIED_SCHEMA (never PASS on 0 checks!)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "unknown_schema.json"
            p.write_text(json.dumps({"host": "ai5090", "headline_tok_s": 123.4}), encoding="utf-8")
            rep = audit.run_audit([(p, "results/unknown_schema.json")], "unit")
            self.assertEqual(rep["files"][0]["arithmetic_status"], "UNVERIFIED_SCHEMA")
            self.assertEqual(rep["summary"]["arithmetic_verified_files"], 0)
            self.assertEqual(rep["summary"]["arithmetic_unverified_files"], 1)
            md = audit.render_summary_markdown(rep)
            self.assertIn("| UNVERIFIED |", md)

    def test_vision_790_795_cohort_separation_and_fps_ordering(self) -> None:
        good_vision = {
            "schema": "arcane-vision-bench/v1",
            "scope_summary": {
                "contaminated": False,
                "buckets": {
                    "fresh_full_detail": {"run_count": 1},
                    "exact_slice_cache": {"run_count": 1},
                    "adaptive": {"run_count": 1},
                },
            },
            "cohorts": {
                "fresh_full_detail": {
                    "runs": [
                        {
                            "frame_scope": "fresh_full_detail",
                            "requested_max_slice_nums": 9,
                            "adaptive": False,
                            "slice_cache_hit": False,
                            "vit_only_fps": 12.0,
                            "raw_frame_e2e_fed_fps": 6.5,
                            "committed_turn_done_fps": 4.2,
                        }
                    ]
                },
                "exact_slice_cache": {
                    "runs": [
                        {
                            "frame_scope": "exact_slice_cache",
                            "slice_cache_hit": True,
                            "vit_only_fps": 28.0,
                            "raw_frame_e2e_fed_fps": 14.0,
                            "committed_turn_done_fps": 7.5,
                        }
                    ]
                },
                "adaptive": {
                    "runs": [
                        {
                            "frame_scope": "adaptive",
                            "adaptive": True,
                            "requested_max_slice_nums": 4,
                            "vit_only_fps": 20.0,
                            "raw_frame_e2e_fed_fps": 10.0,
                            "committed_turn_done_fps": 5.5,
                        }
                    ]
                },
            },
        }
        checked, n_checks, findings = audit.check_vision_cohorts("results/minicpmo55-vision-test.json", good_vision)
        self.assertTrue(checked)
        self.assertGreaterEqual(n_checks, 7)
        self.assertEqual(findings, [])

        # Adversarial negative cases
        # 1) Mixed cohort + contaminated scope_summary
        mixed = {
            "scope_summary": {"contaminated": True, "buckets": {"full_plus_adaptive": {}}},
            "cohorts": {
                "fresh_full_detail": {
                    "runs": [
                        {"frame_scope": "fresh_full_detail", "requested_max_slice_nums": 9},
                        {"frame_scope": "exact_slice_cache", "slice_cache_hit": True},
                    ]
                }
            },
        }
        _, _, f_mixed = audit.check_vision_cohorts("results/minicpmo55-vision-mixed.json", mixed)
        self.assertGreaterEqual(len(f_mixed), 3)

        # 2) Mislabeled fresh_full_detail with adaptive=True / cap=4 / inverted FPS
        inverted = {
            "runs": [
                {
                    "frame_scope": "fresh_full_detail",
                    "adaptive": True,
                    "slice_cache_hit": True,
                    "requested_max_slice_nums": 4,
                    "vit_only_fps": 5.0,
                    "raw_frame_e2e_fed_fps": 8.0,
                    "committed_turn_done_fps": 12.0,
                },
                {
                    "frame_scope": "adaptive",
                    "vit_gpu_ms": 100.0,
                    "fps": 10.0,  # conflated single generic fps without stage keys
                },
            ]
        }
        _, _, f_inv = audit.check_vision_cohorts("results/minicpmo55-vision-bad.json", inverted)
        # adaptive + cache_hit + cap<9 + done>fed + fed>vit + conflated fps = 6 findings
        self.assertEqual(len(f_inv), 6)

    def test_cli_summary_md_strict_exit_and_safe_out_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_dir = root / "clean"
            clean_dir.mkdir()
            (clean_dir / "muse-48burst-test.json").write_text(
                json.dumps(
                    {
                        "burst_wall_s": 5.0,
                        "total_completion_tokens": 500,
                        "aggregate_tok_s": 100.0,
                        "pass_count": 2,
                        "total_count": 2,
                        "requests": [
                            {"completion_tokens": 250, "passed": True, "http_status": 200},
                            {"completion_tokens": 250, "passed": True, "http_status": 200},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            md_out = root / "staging.md"
            json_out = root / "audit.json"
            rc = audit.main(
                [
                    "--results-dir",
                    str(clean_dir),
                    "--summary-md",
                    "--out",
                    str(md_out),
                    "--json-out",
                    str(json_out),
                    "--strict",
                ]
            )
            self.assertEqual(rc, 0)
            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("Arcane v2.11 Receipt Cross-Validation Staging Report", md_text)
            self.assertIn("PASS (all clean)", md_text)
            parsed = audit.parse_json_strict(json_out.read_text(encoding="utf-8"))
            self.assertTrue(parsed["summary"]["all_clean"])

            # Add a leaking receipt -> --strict must return 1
            (clean_dir / "leak.json").write_text(
                json.dumps({"model": "/home/steve/models/secret.gguf"}),
                encoding="utf-8",
            )
            rc_fail = audit.main(["--results-dir", str(clean_dir), "--json-out", str(json_out), "--strict"])
            self.assertEqual(rc_fail, 1)

            # Protected output path guardrails
            with self.assertRaises(ValueError):
                audit._validate_safe_out_path(REPO_ROOT / "arcane.html")
            with self.assertRaises(ValueError):
                audit._validate_safe_out_path(REPO_ROOT / "data" / "arcane-live-benchmarks.json")

    def test_real_repo_post_v210_receipts_strict_json_arithmetic_and_vision_cohorts(self) -> None:
        """Smoke-test real post-v2.10 receipts without pinning brittle receipt counts."""
        pairs, source = audit.discover_post_v210_receipts(repo_root=REPO_ROOT)
        self.assertGreater(len(pairs), 0, f"Expected post-v2.10 receipts from {source}")
        report = audit.run_audit(pairs, source)
        s = report["summary"]
        # Strict JSON, arithmetic recomputation, and #790/#795 cohort gates must have 0 errors.
        self.assertEqual(s["strict_json_fail"], 0)
        self.assertEqual(s["arithmetic_discrepancies"], 0)
        self.assertEqual(s["vision_violations"], 0)
        self.assertGreater(s["arithmetic_checks"], 0)
        self.assertGreater(s["vision_checks"], 0)

        # Verify actual flagship release-facing headlines are explicitly recomputed (#799)
        by_path = {f["rel_path"]: f for f in report["files"]}
        if "results/muse-longctx-128k-lossless-dp-turind8.json" in by_path:
            muse_f = by_path["results/muse-longctx-128k-lossless-dp-turind8.json"]
            self.assertEqual(muse_f["arithmetic_status"], "PASS")
            mlocs = {v["location"] for v in muse_f["verified_metrics"]}
            for req_loc in (
                "$.part2_dp6_raw.agg_completion_tok_s",
                "$.part2_dp6_raw.agg_prompt_tok_s",
                "$.summary.part2_dp6_agg_completion_tok_s",
                "$.summary.part2_dp6_agg_prompt_tok_s",
                "$.summary.part2_dp6_pass",
            ):
                self.assertIn(req_loc, mlocs)
        for flagship, summary_key in (
            ("results/muse-dp-48burst-unstaggered-turind8.json", "$.summary.post_fix_barrier48_goodput_tok_s"),
            ("results/deepseek41-64burst-managed-cli-turind8.json", "$.summary.goodput_tok_s"),
            ("results/deepseek41-ep4-longctx-16burst-turind8.json", "$.summary.part2_16burst_goodput_tok_s"),
        ):
            if flagship in by_path:
                fdoc = by_path[flagship]
                self.assertEqual(fdoc["arithmetic_status"], "PASS")
                flocs = {v["location"] for v in fdoc["verified_metrics"]}
                self.assertIn(summary_key, flocs)

        md = audit.render_summary_markdown(report)
        self.assertIn("## Automated Auditor Gate Summary", md)
        self.assertIn("## Coverage by Wave 8 Release Category", md)
        self.assertIn("## Verified Release-Facing Headlines", md)
        # Ensure strict JSON serialization (allow_nan=False) always succeeds on real report
        serialized = json.dumps(report, allow_nan=False)
        self.assertIn("arcane-v211-receipt-audit/v1", serialized)

    def test_799_partial_evidence_bypass_null_or_malformed_raw_tokens_fails_closed(self) -> None:
        """#799 residual: missing/null/malformed raw token count MUST NOT bypass asserted numeric rates."""
        def _base_muse() -> dict:
            return {
                "summary": {
                    "part2_dp6_wall_s": 10.0,
                    "part2_dp6_total_completion_tokens": 600,
                    "part2_dp6_agg_completion_tok_s": 60.0,
                    "part2_dp6_total_prompt_tokens": 2000,
                    "part2_dp6_agg_prompt_tok_s": 200.0,
                    "part2_dp6_pass": "2/2",
                },
                "part2_dp6_raw": {
                    "wall_s": 10.0,
                    "total_reqs": 2,
                    "pass_count": 2,
                    "http_200_count": 2,
                    "total_completion_tokens": 600,
                    "agg_completion_tok_s": 60.0,
                    "total_prompt_tokens": 2000,
                    "agg_prompt_tok_s": 200.0,
                    "requests": [
                        {"completion_tokens": 300, "prompt_tokens": 1000, "passed": True, "http_status": 200},
                        {"completion_tokens": 300, "prompt_tokens": 1000, "passed": True, "http_status": 200},
                    ],
                },
            }

        def _run_doc(payload: dict, fname: str) -> dict:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / fname
                p.write_text(json.dumps(payload), encoding="utf-8")
                return audit.run_audit([(p, f"results/{fname}")], "unit")

        # 1. Exact auditor counterexample: request[0].completion_tokens=None + bogus agg_completion_tok_s=9999
        for bad_ct in (None, "not-an-int"):
            doc = _base_muse()
            doc["part2_dp6_raw"]["requests"][0]["completion_tokens"] = bad_ct
            doc["part2_dp6_raw"]["agg_completion_tok_s"] = 9999.0
            doc["summary"]["part2_dp6_agg_completion_tok_s"] = 9999.0
            rep = _run_doc(doc, "muse-partial-ct-bypass.json")
            self.assertFalse(rep["summary"]["all_clean"])
            self.assertEqual(rep["files"][0]["arithmetic_status"], "FAIL")
            locs = {f["location"] for f in rep["files"][0]["findings"] if f["check"] == "arithmetic"}
            self.assertIn("$.part2_dp6_raw.agg_completion_tok_s", locs)
            self.assertIn("$.summary.part2_dp6_agg_completion_tok_s", locs)

        # 2. Same partial-evidence bypass on prompt_tokens (null and malformed string)
        for bad_pt in (None, "bad-pt"):
            doc = _base_muse()
            doc["part2_dp6_raw"]["requests"][0]["prompt_tokens"] = bad_pt
            doc["part2_dp6_raw"]["agg_prompt_tok_s"] = 9999.0
            doc["summary"]["part2_dp6_agg_prompt_tok_s"] = 9999.0
            rep = _run_doc(doc, "muse-partial-pt-bypass.json")
            self.assertFalse(rep["summary"]["all_clean"])
            self.assertEqual(rep["files"][0]["arithmetic_status"], "FAIL")
            locs = {f["location"] for f in rep["files"][0]["findings"] if f["check"] == "arithmetic"}
            self.assertIn("$.part2_dp6_raw.agg_prompt_tok_s", locs)
            self.assertIn("$.summary.part2_dp6_agg_prompt_tok_s", locs)

        # 3. Honest historical null (unsupported metric = None) with missing raw prompt_tokens stays clean!
        honest = {
            "wall_s": 10.0,
            "total_reqs": 2,
            "pass_count": 2,
            "total_completion_tokens": 600,
            "agg_completion_tok_s": 60.0,
            "agg_prompt_tok_s": None,
            "requests": [
                {"completion_tokens": 300, "passed": True, "http_status": 200},
                {"completion_tokens": 300, "passed": True, "http_status": 200},
            ],
        }
        rep_h = _run_doc(honest, "muse-honest-null-prompt.json")
        self.assertTrue(rep_h["summary"]["all_clean"])
        self.assertEqual(rep_h["files"][0]["arithmetic_status"], "PASS")

    def test_static_zero_sleep_hygiene(self) -> None:
        for path in (
            REPO_ROOT / "tools" / "v211_receipt_audit.py",
            Path(__file__).resolve(),
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "sleep":
                    self.fail(f"{path.name}: forbidden .sleep() call at line {node.lineno}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
