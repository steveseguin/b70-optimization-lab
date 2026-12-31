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
            ("results/muse-wavedx-sticky-dp-and-48burst-turind8.json", "$.part2_48slot_barrier49_saturation.agg_decode_goodput_tok_s"),
            ("results/minicpmo55-w75m5j-vit-xmx-steve-b70s.json", "$.gate2_unprofiled_5res_abba.balanced.summary.minicpmo_1080p.seq_speedup_x"),
            ("results/minicpmo55-w75m5j-vit-xmx-steve-b70s.json", "$.gate2_unprofiled_5res_abba.balanced.summary.minicpmo_448x448.new_seq_avg_ms"),
            ("results/minicpmo55-w75m5i-gpu-preproc-steve-b70s.json", "$.gate2_unprofiled_5res_abba.balanced.summary.minicpmo_1080p.cold_speedup_x"),
            ("results/deepseek41-fp4-dspark-504k-1m-and-ep4-turind8.json", "$.summary.part1_ep6_504k_1m[1].s5_decode_tok_s"),
            ("results/waveee-ws-video-and-504k-agent-turind8.json", "$.part2_ep6_504k_3turn_agent.ttft_speedups_vs_t1_cold.t2_speedup_vs_t1_cold"),
            ("results/waveec-dsv41-252k-and-ep4-64k-agent-session-turind8.json", "$.part1_ep6_252k_agent.ttft_speedups_vs_t1_cold.t3_speedup_vs_t1_cold"),
            ("results/waveec-dsv41-252k-and-ep4-64k-agent-session-turind8.json", "$.part2_ep4_64k_agent.ttft_speedups_vs_t1_cold.t3_speedup_vs_t1_cold"),
            ("results/waveec-6x-muse-and-dsv41-64k-multiturn-turind8.json", "$.part2_dsv41_ep6_64k_waveec.ttft_speedups_vs_t1_cold.t3_speedup_vs_t1_cold"),
            ("results/waveec-6x-muse-and-dsv41-64k-multiturn-turind8.json", "$.part1_muse_6x1_slots1_waveec.speedups.t3_vs_976f55660e_ttft_speedup"),
            ("results/waveec-dsv41-1m-coding-agent-turind8.json", "$.ep6_1m_3turn_agent.ttft_speedups_vs_t1_cold.t2_speedup_vs_t1_cold"),
            ("results/waveec-dsv41-1m-coding-agent-turind8.json", "$.ep6_1m_3turn_agent.ttft_speedups_vs_t1_cold.t3_speedup_vs_t1_cold"),
            ("results/waveec-dsv41-1m-coding-agent-turind8.json", "$.ep6_1m_3turn_agent.turns[1].sustained_decode_tok_s_excl_first"),
            ("results/muse-tp2-128k-and-waveea-ws-cancel-turind8.json", "$.part1_muse_tp2_128k.tp2_vs_tp1_parity.balanced.n8k.tp2_vs_tp1_pf_speedup"),
        ):
            if flagship in by_path:
                fdoc = by_path[flagship]
                self.assertEqual(fdoc["arithmetic_status"], "PASS", f"{flagship} must verify arithmetic cleanly")
                flocs = {v["location"] for v in fdoc["verified_metrics"]}
                self.assertIn(summary_key, flocs, f"{flagship} missing verified metric {summary_key}")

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

    def test_wave_ek_flagship_abba_multiturn_dspark_and_tp2_mutations(self) -> None:
        """Wave EK: verify Wave 3/4 ABBA, 504K/252K/64K multi-turn TTFT, 1M DSpark, 6x Muse, & TP2 parity fail closed."""
        # 1. Wave 4 ABBA Vision legs -> summary & speedups
        abba_doc = {
            "gate2_unprofiled_5res_abba": {
                "balanced": {
                    "legs": [
                        {"leg": "base0", "cases": {"minicpmo_1080p": {"encode_cold_ms": 252.0, "seq_burst_reuse_avg_ms": 153.0}}},
                        {"leg": "new0", "cases": {"minicpmo_1080p": {"encode_cold_ms": 157.0, "seq_burst_reuse_avg_ms": 96.0}}},
                        {"leg": "new1", "cases": {"minicpmo_1080p": {"encode_cold_ms": 158.0, "seq_burst_reuse_avg_ms": 96.0}}},
                        {"leg": "base1", "cases": {"minicpmo_1080p": {"encode_cold_ms": 262.0, "seq_burst_reuse_avg_ms": 154.0}}},
                    ],
                    "summary": {
                        "minicpmo_1080p": {
                            "base_encode_cold_ms": 257.0,
                            "new_encode_cold_ms": 157.5,
                            "cold_speedup_x": 1.6317,
                            "base_seq_avg_ms": 153.5,
                            "new_seq_avg_ms": 96.0,
                            "seq_speedup_x": 1.599,
                        }
                    },
                }
            },
            "gate2_lossless_anchors": {
                "vis_896": {
                    "expected": "aaa",
                    "actual": "aaa",
                    "exact_match": True,
                    "tokens_checked": 3,
                    "raw_token_ids": [1, 2, 3],
                }
            },
        }
        c, p, f, v = audit.check_arithmetic(abba_doc)
        self.assertEqual(f, [])
        self.assertEqual(c, p)
        self.assertGreaterEqual(c, 8)
        for label, fn in (
            ("bad_seq_speedup", lambda d: d["gate2_unprofiled_5res_abba"]["balanced"]["summary"]["minicpmo_1080p"].__setitem__("seq_speedup_x", 2.5)),
            ("bad_new_seq_avg", lambda d: d["gate2_unprofiled_5res_abba"]["balanced"]["summary"]["minicpmo_1080p"].__setitem__("new_seq_avg_ms", 50.0)),
            ("zero_new_cold", lambda d: d["gate2_unprofiled_5res_abba"]["balanced"]["summary"]["minicpmo_1080p"].__setitem__("new_encode_cold_ms", 0.0)),
            ("bad_anchor_len", lambda d: d["gate2_lossless_anchors"]["vis_896"].__setitem__("tokens_checked", 64)),
            ("bad_anchor_match", lambda d: d["gate2_lossless_anchors"]["vis_896"].__setitem__("actual", "bbb")),
        ):
            with self.subTest(abba_mutation=label):
                mut = json.loads(json.dumps(abba_doc))
                fn(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"ABBA mutation {label} must fail closed")

        # 2. Multi-turn agent session (504K 376x TTFT + sustained decode + cached_pct + projected cold)
        agent_doc = {
            "part2_ep6_504k_3turn_agent": {
                "pass_count": 2,
                "ttft_speedups_vs_t1_cold": {"t2_speedup_vs_t1_cold": 375.991},
                "turns": [
                    {
                        "turn": 1,
                        "pass": True,
                        "http_status": 200,
                        "prompt_tokens": 503085,
                        "cached_tokens": 0,
                        "cached_pct": 0.0,
                        "completion_tokens": 723,
                        "ttft_ms": 181137.35,
                        "decode_span_ms": 11212.65,
                        "total_ms": 192349.99,
                        "sustained_decode_tok_s_excl_first": 64.39,
                    },
                    {
                        "turn": 2,
                        "pass": True,
                        "http_status": 200,
                        "prompt_tokens": 504000,
                        "cached_tokens": 503085,
                        "cached_pct": 99.82,
                        "completion_tokens": 101,
                        "ttft_ms": 481.76,
                        "decode_span_ms": 1000.0,
                        "total_ms": 1481.76,
                        "sustained_decode_tok_s_excl_first": 100.0,
                    },
                ],
            }
        }
        c, p, f, _ = audit.check_arithmetic(agent_doc)
        self.assertEqual(f, [])
        self.assertEqual(c, p)
        for label, fn in (
            ("bad_ttft_speedup", lambda d: d["part2_ep6_504k_3turn_agent"]["ttft_speedups_vs_t1_cold"].__setitem__("t2_speedup_vs_t1_cold", 999.0)),
            ("zero_t2_ttft", lambda d: d["part2_ep6_504k_3turn_agent"]["turns"][1].__setitem__("ttft_ms", 0.0)),
            ("bad_sustained_decode", lambda d: d["part2_ep6_504k_3turn_agent"]["turns"][0].__setitem__("sustained_decode_tok_s_excl_first", 200.0)),
            ("bad_total_ms", lambda d: d["part2_ep6_504k_3turn_agent"]["turns"][1].__setitem__("total_ms", 5000.0)),
            ("bad_cached_pct", lambda d: d["part2_ep6_504k_3turn_agent"]["turns"][1].__setitem__("cached_pct", 50.0)),
        ):
            with self.subTest(agent_mutation=label):
                mut = json.loads(json.dumps(agent_doc))
                fn(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"Agent mutation {label} must fail closed")

        # 3. 1M DSpark paired s0/s5 + single arm + 6x Muse baseline speedup + 48-slot Muse agg_decode_goodput_tok_s + TP2 parity
        combined_doc = {
            "summary": {
                "part1_ep6_504k_1m": [
                    {
                        "label": "ep6_1m",
                        "prompt_tokens": 1000000,
                        "generated_count": 91,
                        "bit_exact_s5_eq_s0": True,
                        "sha256_s0": "abc",
                        "sha256_s5": "abc",
                        "s0_prefill_ms": 447630.79,
                        "s0_prefill_tok_s": 2233.98,
                        "s0_decode_ms": 4642.35,
                        "s0_decode_tok_s": 19.6,
                        "s5_prefill_ms": 447552.32,
                        "s5_prefill_tok_s": 2234.38,
                        "s5_decode_ms": 1796.15,
                        "s5_decode_tok_s": 50.66,
                        "decode_speedup": 2.58,
                        "dspark_stats": {"verify_steps": 18, "drafted": 94, "accepted": 73, "accept_pct": 77.7, "tok_per_step": 5.06},
                    }
                ]
            },
            "muse_48": {
                "baseline_ref_prev": {"agg_tok_s": 714.43},
                "agg_tok_s_delta_pct_vs_prev": 4.38,
                "wall_s": 22.653,
                "total_completion_tokens": 16893,
                "agg_decode_goodput_tok_s": 745.73,
                "requests": [{"completion_tokens": 16893, "pass": True, "http_status": 200}],
            },
            "muse_6x": {
                "pre_ec_baseline_old": {"t3": {"wall_s": 17.264, "mean_ttft_ms": 13861.69}},
                "turn_summaries": [{"turn": 3, "wall_s": 8.538, "mean_ttft_ms": 5445.16}],
                "speedups": {"t3_vs_old_ttft_speedup": 2.546, "t3_vs_old_wall_reduction_pct": 50.54},
            },
            "tp2_n8k": {
                "tp1_pf_tok_s": 1785.24,
                "tp2_pf_tok_s": 2531.61,
                "tp2_vs_tp1_pf_speedup": 1.418,
                "tp1_dec_tok_s": 36.19,
                "tp2_dec_tok_s": 56.89,
                "tp2_vs_tp1_dec_speedup": 1.572,
            },
        }
        c, p, f, _ = audit.check_arithmetic(combined_doc)
        self.assertEqual(f, [])
        self.assertEqual(c, p)
        for label, fn in (
            ("bad_1m_s5_decode", lambda d: d["summary"]["part1_ep6_504k_1m"][0].__setitem__("s5_decode_tok_s", 99.9)),
            ("bad_1m_speedup", lambda d: d["summary"]["part1_ep6_504k_1m"][0].__setitem__("decode_speedup", 4.0)),
            ("bad_1m_dspark_acc", lambda d: d["summary"]["part1_ep6_504k_1m"][0]["dspark_stats"].__setitem__("accept_pct", 99.0)),
            ("bad_1m_bit_exact", lambda d: d["summary"]["part1_ep6_504k_1m"][0].__setitem__("sha256_s5", "zzz")),
            ("bad_muse48_rate", lambda d: d["muse_48"].__setitem__("agg_decode_goodput_tok_s", 900.0)),
            ("bad_muse48_delta", lambda d: d["muse_48"].__setitem__("agg_tok_s_delta_pct_vs_prev", 25.0)),
            ("bad_muse6x_ttft_sp", lambda d: d["muse_6x"]["speedups"].__setitem__("t3_vs_old_ttft_speedup", 5.0)),
            ("bad_muse6x_wall_red", lambda d: d["muse_6x"]["speedups"].__setitem__("t3_vs_old_wall_reduction_pct", 10.0)),
            ("bad_tp2_pf_sp", lambda d: d["tp2_n8k"].__setitem__("tp2_vs_tp1_pf_speedup", 2.0)),
        ):
            with self.subTest(combined_mutation=label):
                mut = json.loads(json.dumps(combined_doc))
                fn(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"Combined mutation {label} must fail closed")

    def test_wave_ex_projected_cold_ttft_direct_reconstruction_and_cached_pct_bounds(self) -> None:
        # #799 comment #3: reconstruct projected_cold_ttft_ms = (T1.ttft_ms / T1.prompt_tokens) * T<k>.prompt_tokens
        # directly so jointly scaling projected TTFT and speedup by 10x fails closed, and reject cached_tokens > prompt_tokens.
        good = {
            "turns": [
                {"turn": 1, "prompt_tokens": 1000, "cached_tokens": 0, "cached_pct": 0.0, "ttft_ms": 500.0},
                {"turn": 2, "prompt_tokens": 2000, "cached_tokens": 2000, "cached_pct": 100.0, "ttft_ms": 50.0},
                {"turn": 3, "prompt_tokens": 2500, "cached_tokens": 2000, "cached_pct": None, "ttft_ms": 100.0},
            ],
            "ttft_speedups_vs_projected_cold": {
                "t1_ms_per_prompt_tok": 0.5,
                "t2_projected_cold_ttft_ms": 1000.0,
                "t2_speedup_vs_projected_cold": 20.0,
            },
        }
        c, p, f, ver = audit.check_arithmetic(good)
        self.assertEqual(f, [])
        self.assertEqual(c, p)
        metrics = {v["metric"] for v in ver}
        self.assertIn("projected_cold_ttft_ms_from_t1", metrics)
        self.assertIn("ttft_speedup_vs_projected_cold_from_t1", metrics)
        self.assertIn("t1_ms_per_prompt_tok_measured", metrics)

        # Joint 10x tamper on BOTH projected TTFT and speedup MUST fail on both fields!
        tampered = json.loads(json.dumps(good))
        tampered["ttft_speedups_vs_projected_cold"]["t2_projected_cold_ttft_ms"] = 10000.0
        tampered["ttft_speedups_vs_projected_cold"]["t2_speedup_vs_projected_cold"] = 200.0
        _, _, f_tamp, _ = audit.check_arithmetic(tampered)
        tamp_locs = {x.location for x in f_tamp}
        self.assertIn("$.ttft_speedups_vs_projected_cold.t2_projected_cold_ttft_ms", tamp_locs)
        self.assertIn("$.ttft_speedups_vs_projected_cold.t2_speedup_vs_projected_cold", tamp_locs)

        # Missing/invalid T1 or T2 prompt_tokens must fail closed!
        for bad_case, mutate in (
            ("t1_zero_pt", lambda d: d["turns"][0].__setitem__("prompt_tokens", 0)),
            ("t1_missing_ttft", lambda d: d["turns"][0].__setitem__("ttft_ms", None)),
            ("t2_missing_pt", lambda d: d["turns"][1].__setitem__("prompt_tokens", None)),
        ):
            with self.subTest(bad_case=bad_case):
                mut = json.loads(json.dumps(good))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0)

        # cached_tokens > prompt_tokens (with matching >100% cached_pct) MUST fail closed!
        over_100 = json.loads(json.dumps(good))
        over_100["turns"][1]["cached_tokens"] = 2400
        over_100["turns"][1]["cached_pct"] = 120.0
        _, _, f_over, _ = audit.check_arithmetic(over_100)
        self.assertTrue(any(x.location.endswith(".cached_pct") for x in f_over))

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
