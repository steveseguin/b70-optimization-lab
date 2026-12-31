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

    def test_wave_ez_805_coding_agent_semantic_ast_and_dsml_tool_separation(self) -> None:
        """#805: separate protocol/marker pass from AST semantic correctness & DSML tool gate; zero host exec."""
        # --- Preserved Fixture 1 (Positive): EP4 252K (83c66368) exact 6*(32-4)=168 ---
        good_allocator_code = (
            "```python\n"
            "class ShardAllocator:\n"
            "    NUM_SHARDS: int = 6\n"
            "    VRAM_GIB_PER_SHARD: int = 32\n"
            "    RESERVE_GIB: int = 4\n"
            "    MAX_SLOTS_PER_SHARD: int = 16\n\n"
            "    def __init__(self, num_shards: int = NUM_SHARDS, vram_gib_per_shard: int = VRAM_GIB_PER_SHARD,\n"
            "                 reserve_gib: int = RESERVE_GIB, max_slots_per_shard: int = MAX_SLOTS_PER_SHARD):\n"
            "        self.num_shards = num_shards\n"
            "        self.vram_gib_per_shard = vram_gib_per_shard\n"
            "        self.reserve_gib = reserve_gib\n"
            "        self.max_slots_per_shard = max_slots_per_shard\n\n"
            "    def usable_gib(self) -> int:\n"
            "        return self.num_shards * (self.vram_gib_per_shard - self.reserve_gib)\n\n"
            "    def total_slots(self) -> int:\n"
            "        return self.num_shards * self.max_slots_per_shard\n"
            "```\n"
        )
        good_planner_code = (
            "```python\n"
            "class ShardPlanner:\n"
            "    def __init__(self, num_shards=6, vram_gib_per_shard=32, reserve_gib=4, max_slots_per_shard=16):\n"
            "        self.num_shards = num_shards\n"
            "        self.vram_gib_per_shard = vram_gib_per_shard\n"
            "        self.reserve_gib = reserve_gib\n"
            "        self.max_slots_per_shard = max_slots_per_shard\n\n"
            "    def usable_per_shard_gib(self) -> int:\n"
            "        return self.vram_gib_per_shard - self.reserve_gib\n\n"
            "    def usable_gib(self) -> int:\n"
            "        return self.num_shards * self.usable_per_shard_gib()\n\n"
            "    def total_slots(self) -> int:\n"
            "        return self.num_shards * self.max_slots_per_shard\n"
            "```\n"
        )
        res_good = audit.evaluate_coding_agent_python_ast(good_allocator_code)
        self.assertEqual(res_good["status"], "PASS")
        self.assertEqual(res_good["class_name"], "ShardAllocator")
        self.assertEqual(res_good["vectors_checked"], len(audit.SHARD_ALLOCATOR_REFERENCE_VECTORS) * 2)
        self.assertEqual(res_good["vectors_passed"], res_good["vectors_checked"])
        self.assertEqual(res_good["failures"], [])

        res_plan = audit.evaluate_coding_agent_python_ast(good_planner_code)
        self.assertEqual(res_plan["status"], "PASS")
        self.assertEqual(res_plan["class_name"], "ShardPlanner")
        self.assertEqual(res_plan["vectors_checked"], len(audit.SHARD_ALLOCATOR_REFERENCE_VECTORS) * 3)

        # --- Preserved Fixture 2 (Disclosed 1M Failure): 2690be83 wrong precedence 6*32-4=188 != 168 ---
        wrong_precedence_code = (
            "```python\n"
            "class ShardAllocator:\n"
            "    SEAL = 'HELIOS-1M-K9'\n"
            "    def __init__(self, num_shards=6, vram_gib_per_shard=32, reserve_gib=4, max_slots_per_shard=16):\n"
            "        self.num_shards = num_shards\n"
            "        self.vram_gib_per_shard = vram_gib_per_shard\n"
            "        self.reserve_gib = reserve_gib\n"
            "        self.max_slots_per_shard = max_slots_per_shard\n\n"
            "    def usable_gib(self):\n"
            "        return self.num_shards * self.vram_gib_per_shard - self.reserve_gib\n"
            "```\n"
        )
        res_prec = audit.evaluate_coding_agent_python_ast(wrong_precedence_code)
        self.assertEqual(res_prec["status"], "FAIL")
        self.assertIn("wrong operator precedence", res_prec["diagnosis"])
        self.assertEqual(res_prec["failures"][0]["expected"], 168)
        self.assertEqual(res_prec["failures"][0]["actual"], 188)

        # --- Negative: constant hardcoding return 168 MUST fail zero-reserve/1-shard/EP4 vectors ---
        hardcoded_code = (
            "```python\n"
            "class ShardAllocator:\n"
            "    def __init__(self, num_shards=6, vram_gib_per_shard=32, reserve_gib=4, max_slots_per_shard=16):\n"
            "        self.num_shards = num_shards\n"
            "        self.vram_gib_per_shard = vram_gib_per_shard\n"
            "        self.reserve_gib = reserve_gib\n"
            "    def usable_gib(self):\n"
            "        return 168\n"
            "```\n"
        )
        res_hc = audit.evaluate_coding_agent_python_ast(hardcoded_code)
        self.assertEqual(res_hc["status"], "FAIL")
        self.assertIn("constant hardcoding", res_hc["diagnosis"])
        # Passes only (6, 32, 4, 16) by coincidence, fails all 7 remaining vectors!
        self.assertEqual(res_hc["vectors_passed"], 1)
        self.assertEqual(len(res_hc["failures"]), len(audit.SHARD_ALLOCATOR_REFERENCE_VECTORS) - 1)

        # --- Security: arbitrary/malicious code MUST be rejected statically as UNSAFE_AST (never executed!) ---
        for label, bad_snippet in (
            ("import_os", "import os\nclass ShardAllocator:\n    def usable_gib(self):\n        return 168\n"),
            ("dunder_import", "class ShardAllocator:\n    def usable_gib(self):\n        __import__('os').system('echo pwn')\n        return 168\n"),
            ("eval_call", "class ShardAllocator:\n    def usable_gib(self):\n        return eval('168')\n"),
            ("open_call", "class ShardAllocator:\n    def usable_gib(self):\n        open('/etc/passwd')\n        return 168\n"),
            ("huge_pow_dos", "class ShardAllocator:\n    def usable_gib(self):\n        return 99999 ** 99999\n"),
        ):
            with self.subTest(unsafe_snippet=label):
                r_unsafe = audit.evaluate_coding_agent_python_ast(bad_snippet)
                self.assertEqual(r_unsafe["status"], "UNSAFE_AST")

        # --- End-to-end receipt replay: Correct vs Incorrect vs Capped vs Preview-only vs DSML tamper ---
        def _make_receipt(
            *,
            t1_code: str | None = None,
            t2_code: str | None = None,
            t1_finish: str = "stop",
            t1_sem_pass: bool | None = None,
            clean_quality: bool | None = None,
            caveat: str | None = None,
            tool_name: str = "create_ticket",
            tool_args: dict | None = None,
            tool_finish: str = "tool_calls",
            expected_tool: dict | None = None,
            t1_token_ids: list[int] | None = None,
        ) -> dict:
            t1 = {
                "turn": 1,
                "label": "t1_cold_code",
                "pass": True,
                "http_status": 200,
                "prompt_tokens": 255120,
                "cached_tokens": 0,
                "cached_pct": 0.0,
                "completion_tokens": 4,
                "ttft_ms": 134000.0,
                "decode_span_ms": 100.0,
                "total_ms": 134100.0,
                "finish_reason": t1_finish,
                "content_preview": "class ShardAllocator:\n    NUM_SHARDS = 6\n",
            }
            if t1_code is not None:
                t1["content"] = t1_code
            if t1_sem_pass is not None:
                t1["semantic_pass"] = t1_sem_pass
            if t1_token_ids is not None:
                t1["token_ids"] = t1_token_ids
            t2 = {
                "turn": 2,
                "label": "t2_warm_edit",
                "pass": True,
                "http_status": 200,
                "prompt_tokens": 255947,
                "cached_tokens": 255764,
                "cached_pct": 99.93,
                "completion_tokens": 4,
                "ttft_ms": 1000.0,
                "decode_span_ms": 100.0,
                "total_ms": 1100.0,
                "finish_reason": "stop",
                "content_preview": "class ShardPlanner:\n    NUM_SHARDS = 6\n",
            }
            if t2_code is not None:
                t2["content"] = t2_code
            t3 = {
                "turn": 3,
                "label": "t3_warm_tool",
                "pass": True,
                "http_status": 200,
                "prompt_tokens": 256782,
                "cached_tokens": 256690,
                "cached_pct": 99.96,
                "completion_tokens": 4,
                "ttft_ms": 800.0,
                "decode_span_ms": 100.0,
                "total_ms": 900.0,
                "finish_reason": tool_finish,
                "tool_name": tool_name,
                "tool_args": tool_args if tool_args is not None else {
                    "service": "arc-kv-router-06",
                    "priority": "P1",
                    "summary": "fp4 kv cache stall on shard r3 (SP-168)",
                },
            }
            if expected_tool is not None:
                t3["expected_tool"] = expected_tool
            block: dict = {
                "model": "DeepSeek-V4.1-Flash",
                "spec": "dspark",
                "tool_dialect": "deepseek_dsml",
                "pass_count": 3,
                "ttft_speedups_vs_t1_cold": {"t2_speedup_vs_t1_cold": 134.0, "t3_speedup_vs_t1_cold": 167.5},
                "turns": [t1, t2, t3],
            }
            if caveat is not None:
                block["quality_caveat"] = caveat
            if clean_quality is not None:
                block["clean_quality_pass"] = clean_quality
            return {"agent_run": block}

        # 1) Full-code POSITIVE fixture (EP4 252K pattern): clean quality pass = True, 0 errors!
        pos_doc = _make_receipt(
            t1_code=good_allocator_code,
            t2_code=good_planner_code,
            t1_sem_pass=True,
            clean_quality=True,
            t1_token_ids=[10, 20, 30, 40],
            expected_tool={
                "name": "create_ticket",
                "args": {
                    "service": "arc-kv-router-06",
                    "priority": "P1",
                    "summary": "fp4 kv cache stall on shard r3 (SP-168)",
                },
            },
        )
        chk, nchk, sem_f, sem_r = audit.check_coding_agent_semantics("results/pos-ep4.json", pos_doc)
        self.assertTrue(chk)
        self.assertGreater(nchk, 0)
        self.assertEqual(sem_f, [])
        self.assertEqual(sem_r[0]["semantic_status"], "PASS")
        self.assertEqual(sem_r[0]["dsml_tool_gate"], "CONTRACT_PASS")
        self.assertTrue(sem_r[0]["clean_quality_pass"])

        # 2) Full-code FALSE-POSITIVE fixture (1M wrong precedence with pass=True, no caveat) -> FAILS CLOSED!
        fp_doc = _make_receipt(t1_code=wrong_precedence_code, t2_code=good_planner_code)
        _, _, sem_f_fp, sem_r_fp = audit.check_coding_agent_semantics("results/fp-1m.json", fp_doc)
        self.assertEqual(sem_r_fp[0]["semantic_status"], "FAIL")
        self.assertFalse(sem_r_fp[0]["clean_quality_pass"])
        self.assertTrue(any(f.severity == "error" and f.check == "semantic_quality" for f in sem_f_fp))
        # Latency/TTFT arithmetic remains valid & preserved even when semantic quality fails!
        ac, ap, af, _ = audit.check_arithmetic(fp_doc)
        self.assertGreater(ac, 0)
        self.assertEqual(ac, ap)
        self.assertEqual(af, [])

        # 3) Full-code CAPPED fixture (finish_reason='length' truncated mid-class) -> CAPPED (distinct from PASS & wrong-formula FAIL)
        capped_snippet = "```python\nclass ShardAllocator:\n    def __init__(self, num_shards=6):\n        self.num_sha"
        cap_doc = _make_receipt(t1_code=capped_snippet, t2_code=good_planner_code, t1_finish="length")
        _, _, sem_f_cap, sem_r_cap = audit.check_coding_agent_semantics("results/capped.json", cap_doc)
        self.assertEqual(sem_r_cap[0]["turns"][0]["status"], "CAPPED")
        self.assertEqual(sem_r_cap[0]["semantic_status"], "CAPPED_OR_UNVERIFIED")
        self.assertFalse(sem_r_cap[0]["clean_quality_pass"])
        # Claiming clean_quality_pass=True on capped run MUST fail closed!
        cap_false = _make_receipt(
            t1_code=capped_snippet, t2_code=good_planner_code, t1_finish="length", clean_quality=True
        )
        _, _, sem_f_cap_bad, _ = audit.check_coding_agent_semantics("results/capped-bad.json", cap_false)
        self.assertTrue(any(f.severity == "error" for f in sem_f_cap_bad))

        # 4) Historical preview-only WITHOUT caveat (EP4 252K JSON shape): UNVERIFIED_PREVIEW, never clean_quality_pass!
        prev_ep4 = _make_receipt()
        _, _, sem_f_prev, sem_r_prev = audit.check_coding_agent_semantics("results/prev-ep4.json", prev_ep4)
        self.assertEqual(sem_f_prev, [])
        self.assertEqual(sem_r_prev[0]["semantic_status"], "UNVERIFIED_PREVIEW")
        self.assertFalse(sem_r_prev[0]["clean_quality_pass"])
        # Falsely claiming semantic_pass=True on preview-only receipt MUST fail closed!
        prev_false = _make_receipt(t1_sem_pass=True)
        _, _, sem_f_pf, _ = audit.check_coding_agent_semantics("results/prev-false.json", prev_false)
        self.assertTrue(any(f.severity == "error" for f in sem_f_pf))

        # 5) Historical preview-only WITH disclosed 1M caveat -> DISCLOSED_FAIL warning, 0 errors unless claiming clean pass!
        hist_1m = _make_receipt(
            caveat="Turn 1 ShardAllocator.usable_gib() wrote `num_shards * vram_gib_per_shard - reserve_gib` (188) instead of 168."
        )
        _, _, sem_f_h1m, sem_r_h1m = audit.check_coding_agent_semantics("results/hist-1m.json", hist_1m)
        self.assertEqual(sem_r_h1m[0]["semantic_status"], "DISCLOSED_FAIL")
        self.assertFalse(sem_r_h1m[0]["clean_quality_pass"])
        self.assertEqual(sum(1 for f in sem_f_h1m if f.severity == "error"), 0)
        self.assertEqual(sum(1 for f in sem_f_h1m if f.severity == "warning"), 1)
        # Claiming clean_quality_pass=True on disclosed 1M failure MUST fail closed!
        hist_1m_bad = _make_receipt(
            caveat="Turn 1 ShardAllocator.usable_gib() wrote wrong formula (188) instead of 168.",
            clean_quality=True,
        )
        _, _, sem_f_h1m_bad, _ = audit.check_coding_agent_semantics("results/hist-1m-bad.json", hist_1m_bad)
        self.assertTrue(any(f.severity == "error" for f in sem_f_h1m_bad))

        # 6) DSML tool gate tamper (wrong name, wrong args, wrong finish_reason) + token_ids mismatch -> FAIL CLOSED!
        for label, bad_doc in (
            ("wrong_tool_name", _make_receipt(t1_code=good_allocator_code, t2_code=good_planner_code, tool_name="delete_db", expected_tool={"name": "create_ticket"})),
            ("wrong_tool_args", _make_receipt(t1_code=good_allocator_code, t2_code=good_planner_code, tool_args={"service": "wrong", "priority": "P1", "summary": "x"}, expected_tool={"name": "create_ticket", "args": {"service": "arc-kv-router-06", "priority": "P1", "summary": "x"}})),
            ("wrong_tool_finish", _make_receipt(t1_code=good_allocator_code, t2_code=good_planner_code, tool_finish="stop")),
            ("missing_create_ticket_field", _make_receipt(t1_code=good_allocator_code, t2_code=good_planner_code, tool_args={"service": "arc-kv-router-06"})),
            ("token_ids_len_mismatch", _make_receipt(t1_code=good_allocator_code, t2_code=good_planner_code, t1_token_ids=[1, 2])),
        ):
            with self.subTest(tamper=label):
                _, _, f_bad, _ = audit.check_coding_agent_semantics("results/tamper.json", bad_doc)
                self.assertTrue(any(f.severity == "error" for f in f_bad), f"{label} must fail closed")

        # 7) Real repo coding-agent receipts: verify honest separation on actual committed files!
        real_1m = REPO_ROOT / "results" / "waveec-dsv41-1m-coding-agent-turind8.json"
        if real_1m.is_file():
            r1m = audit.audit_receipt_file(real_1m, "results/waveec-dsv41-1m-coding-agent-turind8.json")
            self.assertEqual(r1m.error_count, 0)
            self.assertEqual(r1m.semantic_reports[0]["semantic_status"], "DISCLOSED_FAIL")
            self.assertEqual(r1m.semantic_reports[0]["dsml_tool_gate"], "SHAPE_PASS_UNVERIFIED_CONTRACT")
            self.assertFalse(r1m.semantic_reports[0]["clean_quality_pass"])
        real_ep4_252k = REPO_ROOT / "results" / "ep4-252k-agent-and-muse-3xtp2-dp-turind8.json"
        if real_ep4_252k.is_file():
            r252 = audit.audit_receipt_file(real_ep4_252k, "results/ep4-252k-agent-and-muse-3xtp2-dp-turind8.json")
            self.assertEqual(r252.error_count, 0)
            self.assertEqual(r252.semantic_reports[0]["semantic_status"], "UNVERIFIED_PREVIEW")
            self.assertEqual(r252.semantic_reports[0]["dsml_tool_gate"], "SHAPE_PASS_UNVERIFIED_CONTRACT")
            self.assertFalse(r252.semantic_reports[0]["clean_quality_pass"])
        real_ep4_504k = REPO_ROOT / "results" / "ep4-504k-agent-and-waveeq-health-turind8.json"
        if real_ep4_504k.is_file():
            r504 = audit.audit_receipt_file(real_ep4_504k, "results/ep4-504k-agent-and-waveeq-health-turind8.json")
            self.assertEqual(r504.error_count, 0)
            self.assertEqual(r504.semantic_reports[0]["semantic_status"], "CAPPED_OR_UNVERIFIED")
            self.assertEqual(r504.semantic_reports[0]["turns"][0]["status"], "CAPPED")
            self.assertFalse(r504.semantic_reports[0]["clean_quality_pass"])

    def test_wave_fc_799_comment4_cached_tokens_bounds_and_non_numeric_cached_pct(self) -> None:
        """#799 comment #4: cached_tokens <= prompt_tokens holds even when cached_pct is null/missing; reject string cached_pct."""
        good_null_or_missing = {
            "turns": [
                {"turn": 1, "prompt_tokens": 2000, "cached_tokens": 0, "cached_pct": None, "ttft_ms": 100.0},
                {"turn": 2, "prompt_tokens": 2500, "cached_tokens": 2500, "ttft_ms": 20.0},
            ]
        }
        c, p, f, _ = audit.check_arithmetic(good_null_or_missing)
        self.assertEqual(f, [])
        self.assertEqual(c, p)
        self.assertGreaterEqual(c, 2)

        for label, bad_turn in (
            ("cached_gt_prompt_with_null_pct", {"turn": 1, "prompt_tokens": 1000, "cached_tokens": 1200, "cached_pct": None}),
            ("cached_gt_prompt_missing_pct", {"turn": 1, "prompt_tokens": 1000, "cached_tokens": 1500}),
            ("negative_cached_tokens", {"turn": 1, "prompt_tokens": 1000, "cached_tokens": -1, "cached_pct": None}),
            ("string_cached_pct", {"turn": 1, "prompt_tokens": 1000, "cached_tokens": 500, "cached_pct": "bad"}),
            ("bool_cached_pct", {"turn": 1, "prompt_tokens": 1000, "cached_tokens": 500, "cached_pct": True}),
            ("bool_cached_tokens", {"turn": 1, "prompt_tokens": 1000, "cached_tokens": True, "cached_pct": None}),
        ):
            with self.subTest(case=label):
                _, _, fm, _ = audit.check_arithmetic({"turns": [bad_turn]})
                self.assertGreater(len(fm), 0, f"{label} must fail closed")

    def test_wave_fc_805_comment2_strict_init_budgets_runtime_errors_and_dsml_contract(self) -> None:
        """#805 comment #2: no pre-seeded self_attrs, strict __init__ binding, budgets, safe runtime errors, DSML contract."""
        # 1. Exact auditor counterexample: def __init__(self): pass MUST FAIL (never false-pass via pre-seeding!)
        empty_init = (
            "class ShardAllocator:\n"
            "    def __init__(self):\n"
            "        pass\n"
            "    def usable_gib(self):\n"
            "        return self.num_shards * (self.vram_gib_per_shard - self.reserve_gib)\n"
        )
        r_empty = audit.evaluate_coding_agent_python_ast(empty_init)
        self.assertEqual(r_empty["status"], "FAIL")
        self.assertIn("unexpected keyword argument", r_empty["diagnosis"])

        # 2. Accepts kwargs but forgets to bind self.* -> MUST FAIL because self_attrs starts empty!
        noop_init = (
            "class ShardAllocator:\n"
            "    def __init__(self, num_shards=6, vram_gib_per_shard=32, reserve_gib=4):\n"
            "        pass\n"
            "    def usable_gib(self):\n"
            "        return self.num_shards * (self.vram_gib_per_shard - self.reserve_gib)\n"
        )
        r_noop = audit.evaluate_coding_agent_python_ast(noop_init)
        self.assertEqual(r_noop["status"], "FAIL")
        self.assertIn("unresolved self.", r_noop["diagnosis"])

        # 3. Runtime errors inside safe AST (ValueError / ZeroDivisionError) -> structured FAIL, NEVER unhandled crash!
        bad_int = (
            "class ShardAllocator:\n"
            "    def __init__(self, num_shards=6, vram_gib_per_shard=32, reserve_gib=4):\n"
            "        self.num_shards = num_shards\n"
            "    def usable_gib(self):\n"
            "        return int('not-a-number')\n"
        )
        r_int = audit.evaluate_coding_agent_python_ast(bad_int)
        self.assertEqual(r_int["status"], "FAIL")
        self.assertIn("ValueError", r_int["diagnosis"])

        div_zero = (
            "class ShardAllocator:\n"
            "    def __init__(self, num_shards=6, vram_gib_per_shard=32, reserve_gib=4):\n"
            "        self.num_shards = num_shards\n"
            "    def usable_gib(self):\n"
            "        return self.num_shards // 0\n"
        )
        r_dz = audit.evaluate_coding_agent_python_ast(div_zero)
        self.assertEqual(r_dz["status"], "FAIL")
        self.assertIn("ZeroDivisionError", r_dz["diagnosis"])

        # 4. AST node budget cap -> structured UNSAFE_AST
        bloated_expr = " + ".join(["1"] * 1200)
        bloated = (
            "class ShardAllocator:\n"
            "    def __init__(self, num_shards=6, vram_gib_per_shard=32, reserve_gib=4):\n"
            "        self.num_shards = num_shards\n"
            f"    def usable_gib(self):\n        return {bloated_expr}\n"
        )
        r_bloat = audit.evaluate_coding_agent_python_ast(bloated)
        self.assertEqual(r_bloat["status"], "UNSAFE_AST")
        self.assertIn("budget", r_bloat["diagnosis"])

        # 5. Optional expected_class & required_methods enforcement
        good_only_usable = (
            "class CustomPlanner:\n"
            "    def __init__(self, num_shards=6, vram_gib_per_shard=32, reserve_gib=4):\n"
            "        self.num_shards = num_shards\n"
            "        self.vram_gib_per_shard = vram_gib_per_shard\n"
            "        self.reserve_gib = reserve_gib\n"
            "    def usable_gib(self):\n"
            "        return self.num_shards * (self.vram_gib_per_shard - self.reserve_gib)\n"
        )
        r_custom = audit.evaluate_coding_agent_python_ast(
            good_only_usable, target_classes=("CustomPlanner",), required_methods=("usable_gib",)
        )
        self.assertEqual(r_custom["status"], "PASS")
        r_missing_m = audit.evaluate_coding_agent_python_ast(
            good_only_usable, target_classes=("CustomPlanner",), required_methods=("usable_gib", "total_slots")
        )
        self.assertEqual(r_missing_m["status"], "MISSING_TARGET")

        # 6. DSML separates SHAPE_PASS_UNVERIFIED_CONTRACT (clean_quality_pass=False) vs CONTRACT_PASS (True)!
        block_shape_only = {
            "agent_run": {
                "model": "DeepSeek-V4.1-Flash",
                "spec": "dspark",
                "tool_dialect": "deepseek_dsml",
                "turns": [
                    {
                        "turn": 1,
                        "label": "t1_code",
                        "pass": True,
                        "finish_reason": "stop",
                        "expected_class": "CustomPlanner",
                        "required_methods": ["usable_gib"],
                        "content": good_only_usable,
                    },
                    {
                        "turn": 2,
                        "label": "t2_tool",
                        "pass": True,
                        "finish_reason": "tool_calls",
                        "tool_name": "create_ticket",
                        "tool_args": {"service": "svc", "priority": "P1", "summary": "ok"},
                    },
                ],
            }
        }
        _, _, f_sh, r_sh = audit.check_coding_agent_semantics("results/shape-only.json", block_shape_only)
        self.assertEqual(f_sh, [])
        self.assertEqual(r_sh[0]["dsml_tool_gate"], "SHAPE_PASS_UNVERIFIED_CONTRACT")
        self.assertFalse(r_sh[0]["clean_quality_pass"])

        block_contract = json.loads(json.dumps(block_shape_only))
        block_contract["agent_run"]["turns"][1]["expected_tool"] = {
            "name": "create_ticket",
            "args": {"service": "svc", "priority": "P1", "summary": "ok"},
        }
        _, _, f_ct, r_ct = audit.check_coding_agent_semantics("results/contract.json", block_contract)
        self.assertEqual(f_ct, [])
        self.assertEqual(r_ct[0]["dsml_tool_gate"], "CONTRACT_PASS")
        self.assertTrue(r_ct[0]["clean_quality_pass"])

    def test_wave_fc_summary_md_wave8_flagship_cohorts_live_no_hardcoding_no_leaks(self) -> None:
        """Wave FC: --summary-md extracts all 6 Wave 8 cohorts dynamically from JSON (zero hardcoded constants or leaks)."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Write synthetic receipts with distinctive mutated numbers across all 6 Wave 8 flagship groups.
            (d / "minicpmo55-stage5f-vocoder.json").write_text(
                json.dumps({
                    "component": "stage5f-vocoder-synth",
                    "rtf": 0.01234,
                    "base_rtf": 0.02468,
                    "turn_ms": {"median": 42.75},
                    "speedup": {"pooled_median": 2.34, "vs_stage4b_122_11ms_median": 9.87},
                    "parity": {"cos": 0.999999123},
                    "gpu_faults_diff": 0,
                }),
                encoding="utf-8",
            )
            (d / "minicpmo55-w75m5m-vision-synth.json").write_text(
                json.dumps({
                    "cohorts": [
                        {
                            "cohort_id": "fresh_1080p_synth",
                            "scope": "fresh_full_detail",
                            "policy": "full",
                            "vit_only_fps": 14.5,
                            "raw_frame_e2e_fed_fps": 7.25,
                            "committed_turn_done_fps": 5.1,
                            "records": [{"scope": "fresh_full_detail", "policy": "full", "max_slice_nums": 9}],
                        }
                    ]
                }),
                encoding="utf-8",
            )
            (d / "dsv41-ep4-concurrent-prefix-synth.json").write_text(
                json.dumps({
                    "swarm_16_shared_prefix": {
                        "total_requests": 16,
                        "http_200_count": 16,
                        "pass_count": 14,
                        "total_prompt_tokens": 100000,
                        "wide_cache_restored_tokens": 71250,
                        "prefix_cache_restore_ratio_pct": 71.25,
                        "e2e_input_goodput_tok_s": 3333.33,
                        "e2e_input_speedup_vs_cold_1x": 2.75,
                    },
                    "sigterm": {"sigterm_to_exit_s": 0.912, "journal_fault_delta_after_sigterm": 0},
                }),
                encoding="utf-8",
            )
            (d / "muse-6x-144req-48slot-chaos-soak-synth.json").write_text(
                json.dumps({
                    "summary": {
                        "normal_pass_count": 137,
                        "normal_requests": 138,
                        "normal_pass_rate_pct": 99.28,
                        "resets_final": 0,
                        "fdinfo_drift_w3_minus_w1_gib": 0.0,
                    },
                    "waves": [{"wave": 1, "goodput_tok_s": 777.77}],
                    "verdict": {"zero_kernel_faults": True},
                }),
                encoding="utf-8",
            )
            (d / "waveey-hotswap-zero-jitter-6x-synth.json").write_text(
                json.dumps({
                    "before_vs_after_ref": {
                        "pre_fix_omni_ws_max_during_swap_ms": 8000.0,
                        "wave_ey_omni_ws_p50_during_swap_ms": 41.25,
                        "wave_ey_omni_ws_p95_during_swap_ms": 55.5,
                        "wave_ey_omni_ws_max_during_swap_ms": 200.0,
                        "max_latency_speedup_x": 40.0,
                        "max_latency_reduction_pct": 97.5,
                        "p50_vs_old_max_ratio_x": 193.94,
                    },
                    "post_swap_muse_4req": {"goodput_tok_s": 88.88},
                    "daemon_sigterm_teardown": {"sigterm_to_exit_s": 1.234, "returncode": 0, "journal_fault_delta_after_sigterm": 0},
                }),
                encoding="utf-8",
            )
            (d / "waveew-6x-autoclamp-live-synth.json").write_text(
                json.dumps({
                    "test1_6x_tp1_muse_unset": {
                        "host_cache_budget": {
                            "cap_source": "planner_auto",
                            "per_replica_cap_mib": 777,
                            "aggregate_cap_mib": 4662,
                            "headroom_after_cap_mib": 912,
                        },
                        "sigterm": {"sigterm_to_exit_s": 1.111},
                    },
                    "verdict": {"zero_kernel_faults": True},
                }),
                encoding="utf-8",
            )
            pairs, src = audit.discover_post_v210_receipts(results_dir=d)
            rep = audit.run_audit(pairs, src)
            self.assertEqual(rep["summary"]["arithmetic_discrepancies"], 0)
            self.assertEqual(rep["summary"]["vision_violations"], 0)
            md = audit.render_summary_markdown(rep)
            for must_have in (
                "## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights",
                "### MiniCPM-o 5.5 Speech (Stage 5A-5F)",
                "### MiniCPM-o 5.5 Vision (Waves 1..7, #790 Non-Mixed Scopes)",
                "### DeepSeek-V4.1 (6x EP6 & 4x EP4)",
                "### Muse-Glimmer-1.5 Multi-GPU & Chaos",
                "### 3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
                "### Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
                "RTF=0.01234",
                "fresh_1080p_synth",
                "3,333.33 tok/s",
                "W1=777.77",
                "p50=41.25 ms",
                "per_replica_cap=777 MiB",
            ):
                self.assertIn(must_have, md)
            # Zero local path leaks in generated Markdown!
            self.assertEqual(audit.scan_path_leaks({"md": md}), [])

        # Also smoke-test live real repo receipts produce all 6 Wave 8 groups with zero path leaks in highlights!
        real_pairs, real_src = audit.discover_post_v210_receipts(repo_root=REPO_ROOT)
        real_rep = audit.run_audit(real_pairs, real_src)
        self.assertEqual(real_rep["summary"]["strict_json_fail"], 0)
        self.assertEqual(real_rep["summary"]["arithmetic_discrepancies"], 0)
        self.assertEqual(real_rep["summary"]["vision_violations"], 0)
        self.assertEqual(real_rep["summary"]["semantic_errors"], 0)
        real_md = audit.render_summary_markdown(real_rep)
        hl_start = real_md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = real_md.index("## Verified Release-Facing Headlines")
        hl_section = real_md[hl_start:hl_end]
        for grp_hdr in (
            "### MiniCPM-o 5.5 Speech (Stage 5A-5F)",
            "### MiniCPM-o 5.5 Vision (Waves 1..7, #790 Non-Mixed Scopes)",
            "### DeepSeek-V4.1 (6x EP6 & 4x EP4)",
            "### Muse-Glimmer-1.5 Multi-GPU & Chaos",
            "### 3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
            "### Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
        ):
            self.assertIn(grp_hdr, hl_section)
        # Disclosed #805 caveat must be carried forward automatically in the Wave 8 section!
        self.assertIn("DISCLOSED_FAIL", hl_section)
        self.assertEqual(audit.scan_path_leaks({"hl": hl_section}), [])

        # Verify all Wave FF/FH newest receipts (when present in repo) render cleanly in Wave 8 highlights!
        for newest_rel in (
            "results/minicpmo55-w75m5k-thinker-prefill-steve-b70s.json",
            "results/muse-longctx-coding-ladder-turind8.json",
            "results/dsv41-ep6-805-verified-coding-turind8.json",
            "results/dsv41-ep6-256k-504k-805-verified-turind8.json",
            "results/wavefd-live-804-810-verify-turind8.json",
        ):
            if (REPO_ROOT / newest_rel).is_file():
                self.assertIn(f"`{newest_rel}`", hl_section, f"{newest_rel} must render in Wave 8 highlights")
        if (REPO_ROOT / "results/dsv41-ep6-256k-504k-805-verified-turind8.json").is_file():
            self.assertIn("6x EP6 #805-verified 256K/504K coding", hl_section)
            self.assertIn("T2=127.55x", hl_section)
        if (REPO_ROOT / "results/wavefd-live-804-810-verify-turind8.json").is_file():
            self.assertEqual(
                audit.classify_receipt("results/wavefd-live-804-810-verify-turind8.json"),
                "3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
            )

    def test_wave_fh_generic_dsv41_multirung_ep4_and_ep6_highlights_and_tamper(self) -> None:
        """Wave FH: generic multi-rung #805 DSV4.1 extractor handles EP6 256K/504K & incoming EP4 64K/252K + catches speedup tamper."""
        good_code = (
            "```python\n"
            "class ShardAllocator:\n"
            "    def __init__(self, num_shards, vram_gib_per_shard, reserve_gib, max_slots_per_shard):\n"
            "        self.num_shards = num_shards\n"
            "        self.vram_gib_per_shard = vram_gib_per_shard\n"
            "        self.reserve_gib = reserve_gib\n"
            "        self.max_slots_per_shard = max_slots_per_shard\n"
            "    def usable_per_shard_gib(self):\n"
            "        return self.vram_gib_per_shard - self.reserve_gib\n"
            "    def usable_gib(self):\n"
            "        return self.num_shards * (self.vram_gib_per_shard - self.reserve_gib)\n"
            "    def total_slots(self):\n"
            "        return self.num_shards * self.max_slots_per_shard\n"
            "```"
        )
        ep4_doc = {
            "engine_config": {"ep": 4, "ctx": 262144, "kv": "fp4", "tool_dialect": "deepseek_dsml"},
            "rung_64k": {
                "rung": "64k",
                "t2_vs_t1_ttft_speedup_x": 50.0,
                "t3_vs_t1_ttft_speedup_x": 40.0,
                "cold_audit_turn": {"req_id": "64k_T1", "prompt_tokens": 64000, "cached_tokens": 0, "cached_pct": 0.0, "ttft_ms": 20000.0},
                "turns": [
                    {
                        "req_id": "64k_T2", "http_status": 200, "pass": True, "finish_reason": "stop",
                        "prompt_tokens": 64100, "cached_tokens": 64000, "cached_pct": 99.84,
                        "completion_tokens": 101, "ttft_ms": 400.0, "decode_span_ms": 1000.0, "total_ms": 1400.0,
                        "sustained_decode_tok_s_excl_first": 100.0, "response_text": good_code, "semantic_pass": True,
                    },
                    {
                        "req_id": "64k_T3", "http_status": 200, "pass": True, "finish_reason": "tool_calls",
                        "prompt_tokens": 64200, "cached_tokens": 64000, "cached_pct": 99.69,
                        "completion_tokens": 51, "ttft_ms": 500.0, "decode_span_ms": 500.0, "total_ms": 1000.0,
                        "sustained_decode_tok_s_excl_first": 100.0, "response_text": "",
                        "tool_name": "create_ticket",
                        "tool_args": {"service": "ep4-svc", "priority": "P1", "summary": "ep4 check"},
                        "expected_tool": {"name": "create_ticket", "args": {"service": "ep4-svc", "priority": "P1", "summary": "ep4 check"}},
                    },
                ],
                "semantic_pass": True,
                "clean_quality_pass": True,
            },
            "rung_252k": {
                "rung": "252k",
                "t2_vs_t1_ttft_speedup_x": 100.0,
                "t3_vs_t1_ttft_speedup_x": 80.0,
                "cold_audit_turn": {"req_id": "252k_T1", "prompt_tokens": 250000, "cached_tokens": 0, "cached_pct": 0.0, "ttft_ms": 80000.0},
                "turns": [
                    {
                        "req_id": "252k_T2", "http_status": 200, "pass": True, "finish_reason": "stop",
                        "prompt_tokens": 250100, "cached_tokens": 250000, "cached_pct": 99.96,
                        "completion_tokens": 101, "ttft_ms": 800.0, "decode_span_ms": 1250.0, "total_ms": 2050.0,
                        "sustained_decode_tok_s_excl_first": 80.0, "response_text": good_code, "semantic_pass": True,
                    },
                    {
                        "req_id": "252k_T3", "http_status": 200, "pass": True, "finish_reason": "tool_calls",
                        "prompt_tokens": 250200, "cached_tokens": 250000, "cached_pct": 99.92,
                        "completion_tokens": 51, "ttft_ms": 1000.0, "decode_span_ms": 500.0, "total_ms": 1500.0,
                        "sustained_decode_tok_s_excl_first": 100.0, "response_text": "",
                        "tool_name": "create_ticket",
                        "tool_args": {"service": "ep4-252k", "priority": "P1", "summary": "ep4 252k check"},
                        "expected_tool": {"name": "create_ticket", "args": {"service": "ep4-252k", "priority": "P1", "summary": "ep4 252k check"}},
                    },
                ],
                "semantic_pass": True,
                "clean_quality_pass": True,
            },
            "daemon_sigterm_teardown": {"sigterm_to_exit_s": 1.456, "journal_fault_delta": 0},
            "totals": {"total_turns": 6, "passed_turns": 6, "pass_rate_pct": 100.0},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dsv41-ep4-64k-252k-805-verified-turind8.json"
            p.write_text(json.dumps(ep4_doc), encoding="utf-8")
            rep = audit.run_audit([(p, "results/dsv41-ep4-64k-252k-805-verified-turind8.json")], "synth")
            self.assertEqual(rep["summary"]["total_errors"], 0)
            md = audit.render_summary_markdown(rep)
            self.assertIn("4x EP4 #805-verified 64K/252K coding", md)
            self.assertIn("64K: T2=50.00x", md)
            self.assertIn("252K: T2=100.00x", md)
            self.assertIn("SIGTERM=1.456s", md)
            self.assertIn("64K: semantic=PASS, DSML=CONTRACT_PASS, clean=YES", md)

            # Tampered t2_vs_t1_ttft_speedup_x MUST fail arithmetic check!
            bad = json.loads(json.dumps(ep4_doc))
            bad["rung_252k"]["t2_vs_t1_ttft_speedup_x"] = 250.0
            _, _, bad_f, _ = audit.check_arithmetic(bad)
            self.assertTrue(any(f.location == "$.rung_252k.t2_vs_t1_ttft_speedup_x" for f in bad_f))

    def test_wave_fl_799_cross_copy_telemetry_equality_t0_and_non_numeric_flat_speedups(self) -> None:
        """#799 latest comment: cross-copy telemetry equality keyed by req_id, reject t0 & non-numeric flat speedups."""
        ep6_path = REPO_ROOT / "results" / "dsv41-ep6-256k-504k-805-verified-turind8.json"
        ep4_path = REPO_ROOT / "results" / "dsv41-ep4-64k-252k-805-verified-turind8.json"
        for real_p, rel_p in (
            (ep6_path, "results/dsv41-ep6-256k-504k-805-verified-turind8.json"),
            (ep4_path, "results/dsv41-ep4-64k-252k-805-verified-turind8.json"),
        ):
            if real_p.is_file():
                res = audit.audit_receipt_file(real_p, rel_p)
                self.assertEqual(res.error_count, 0, f"{rel_p} must pass cleanly: {res.all_findings}")
                self.assertTrue(
                    any(v["metric"] == "cross_copy_telemetry_eq_trace" for v in res.verified_metrics),
                    f"{rel_p} must verify cross_copy_telemetry_eq_trace",
                )

        if ep6_path.is_file():
            base_doc = json.loads(ep6_path.read_text(encoding="utf-8"))

            # 1) Exact #799 auditor counterexample: mutate ONLY rung_504k.turns[0] cache telemetry
            #    (internally consistent per-row, contradictory to all_turns_trace[1]) -> MUST FAIL CLOSED!
            mut_copy = json.loads(json.dumps(base_doc))
            mut_copy["rung_504k"]["turns"][0]["cached_tokens"] = 498636
            mut_copy["rung_504k"]["turns"][0]["cached_pct"] = 100.0
            mut_copy["rung_504k"]["turns"][0]["x_arcane_prefix_restored"] = "498636"
            _, _, f_mut, _ = audit.check_arithmetic(mut_copy)
            locs = {f.location for f in f_mut}
            for must_flag in (
                "$.rung_504k.turns[0].cached_tokens",
                "$.rung_504k.turns[0].cached_pct",
                "$.rung_504k.turns[0].x_arcane_prefix_restored",
            ):
                self.assertIn(must_flag, locs, f"Expected cross-copy error on {must_flag}")

            # 2) Mutating cold_audit_turn vs all_turns_trace[0] MUST FAIL CLOSED!
            mut_cold = json.loads(json.dumps(base_doc))
            mut_cold["rung_256k"]["cold_audit_turn"]["ttft_ms"] = 12345.0
            _, _, f_cold, _ = audit.check_arithmetic(mut_cold)
            self.assertTrue(any(f.location == "$.rung_256k.cold_audit_turn.ttft_ms" for f in f_cold))

            # 3) Duplicate req_id in all_turns_trace or missing row from turns MUST FAIL CLOSED!
            mut_dup = json.loads(json.dumps(base_doc))
            mut_dup["rung_256k"]["all_turns_trace"].append(dict(mut_dup["rung_256k"]["all_turns_trace"][1]))
            _, _, f_dup, _ = audit.check_arithmetic(mut_dup)
            self.assertTrue(any("Duplicate req_id" in f.message for f in f_dup))

            mut_missing = json.loads(json.dumps(base_doc))
            mut_missing["rung_256k"]["turns"].pop()
            _, _, f_miss, _ = audit.check_arithmetic(mut_missing)
            self.assertTrue(any("missing from" in f.message for f in f_miss))

            # 4) Reject t0_vs_t1_ttft_speedup_x (never allow negative index trace[-1]!)
            mut_t0 = json.loads(json.dumps(base_doc))
            mut_t0["rung_256k"]["t0_vs_t1_ttft_speedup_x"] = 122.19
            _, _, f_t0, _ = audit.check_arithmetic(mut_t0)
            self.assertTrue(any(f.location == "$.rung_256k.t0_vs_t1_ttft_speedup_x" for f in f_t0))

            # 5) Validate asserted flat speedups independently of numeric type (reject str / bool / <= 0)
            for label, bad_val in (("string", "127.55x"), ("bool", True), ("zero", 0.0), ("neg", -2.0)):
                with self.subTest(bad_flat_speedup=label):
                    mut_bad = json.loads(json.dumps(base_doc))
                    mut_bad["rung_256k"]["t2_vs_t1_ttft_speedup_x"] = bad_val
                    _, _, f_bad, _ = audit.check_arithmetic(mut_bad)
                    self.assertTrue(
                        any(f.location == "$.rung_256k.t2_vs_t1_ttft_speedup_x" for f in f_bad),
                        f"Non-numeric/invalid flat speedup {label}={bad_val!r} must fail closed",
                    )

    def test_wave_fl_wavefg_and_wavefa_wavefi_receipts_and_md_table_hygiene(self) -> None:
        """Wave FL: newest TurinD8 Wave FG (#804/#810) and Wave FA/FI receipts pass --strict & render cleanly."""
        fg_rel = "results/wavefg-live-804-810-verify-turind8.json"
        fafi_rel = "results/wavefa-wavefi-live-card4-verify-turind8.json"
        fg_path = REPO_ROOT / fg_rel
        fafi_path = REPO_ROOT / fafi_rel
        pairs: list[tuple[Path, str]] = []
        if fg_path.is_file():
            pairs.append((fg_path, fg_rel))
        if fafi_path.is_file():
            pairs.append((fafi_path, fafi_rel))
        if not pairs:
            self.skipTest("Wave FG / FA-FI TurinD8 receipts not present in checkout")

        rep = audit.run_audit(pairs, "wave-fl-unit")
        self.assertTrue(rep["summary"]["all_clean"], f"Expected 0 findings, got: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        self.assertEqual(rep["summary"]["vision_violations"], 0)

        md = audit.render_summary_markdown(rep)
        self.assertEqual(audit.scan_path_leaks({"md": md}), [])
        if fg_path.is_file():
            self.assertEqual(
                audit.classify_receipt(fg_rel),
                "3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
            )
            self.assertIn(f"`{fg_rel}`", md)
            self.assertIn("Wave FG Live #804 #11 & #810 #3 Seals (Cards 4..5)", md)
            self.assertIn("auto_switch single-slot replaces Card-4 Omni onto Card-0 LOSSLESS", md)
        if fafi_path.is_file():
            self.assertEqual(
                audit.classify_receipt(fafi_rel),
                "Packaging (env -i), Graceful SIGTERM & #804 Budget",
            )
            self.assertIn(f"`{fafi_rel}`", md)
            self.assertIn("Wave FA Video Policies & Wave FI Clean-Machine env -i (Card 4)", md)
            self.assertIn("vision_speed_claims=false", md)

        # Verify every Wave 8 highlight table row has exact 4 columns (5 '|' delimiters, zero unescaped pipes!)
        hl_start = md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = md.index("## Detailed Findings")
        for line in md[hl_start:hl_end].splitlines():
            if line.startswith("| `results/"):
                self.assertEqual(line.count("|"), 5, f"Broken Markdown table row (pipe leak): {line}")

    def test_wave_fm_799_comment6_interleaved_switch_and_muse_h2h_reconciliation(self) -> None:
        """Wave FM: #799 c6 interleaved_switch_metrics reconciliation + Muse 3-arm H2H reconciliation & highlight."""
        inter_rel = "results/dsv41-ep6-805-verified-coding-turind8.json"
        inter_path = REPO_ROOT / inter_rel
        if inter_path.is_file():
            res = audit.audit_receipt_file(inter_path, inter_rel)
            self.assertEqual(res.error_count, 0, f"{inter_rel} must pass cleanly: {res.all_findings}")
            md = audit.render_summary_markdown(audit.run_audit([(inter_path, inter_rel)], "wave-fm-inter"))
            self.assertIn("B2->A3=", md)
            self.assertIn("#805 session_a:", md)
            self.assertIn("#805 session_b:", md)

            base = json.loads(inter_path.read_text(encoding="utf-8"))
            for label, mutate in (
                ("tamper_a2_speedup", lambda d: d["interleaved_switch_metrics"].__setitem__("b1_to_a2_speedup_vs_a1_x", 611.3)),
                ("tamper_a2_cached_pct", lambda d: d["interleaved_switch_metrics"].__setitem__("b1_to_a2_cached_pct", 999.67)),
                ("tamper_b2_ttft", lambda d: d["interleaved_switch_metrics"].__setitem__("a2_to_b2_ttft_ms", 999.0)),
                ("tamper_a3_cached_tokens", lambda d: d["interleaved_switch_metrics"].__setitem__("b2_to_a3_cached_tokens", 12345)),
                ("tamper_session_b_copy", lambda d: d["session_b"]["turns"][0].__setitem__("cached_tokens", 0)),
                ("dup_trace_req_id", lambda d: d["interleaved_execution_trace"].append(dict(d["interleaved_execution_trace"][0]))),
                ("missing_session_row", lambda d: d["session_a"]["turns"].pop()),
                ("wrong_exec_order", lambda d: d["interleaved_switch_metrics"].__setitem__("exec_order", ["A1", "A2", "B1", "B2", "A3"])),
                ("non_numeric_speedup", lambda d: d["interleaved_switch_metrics"].__setitem__("b2_to_a3_speedup_vs_a1_x", "64.76x")),
            ):
                with self.subTest(interleaved_mutation=label):
                    mut = json.loads(json.dumps(base))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Interleaved mutation {label} must fail closed")

        h2h_rel = "results/muse-6xtp1-vs-3xtp2-sticky-coding-turind8.json"
        h2h_path = REPO_ROOT / h2h_rel
        if h2h_path.is_file():
            rep_h2h = audit.run_audit([(h2h_path, h2h_rel)], "wave-fm-h2h")
            self.assertTrue(rep_h2h["summary"]["all_clean"], f"{h2h_rel} must pass cleanly: {rep_h2h['files']}")
            self.assertEqual(rep_h2h["summary"]["path_leak_total_hits"], 0)
            md_h2h = audit.render_summary_markdown(rep_h2h)
            self.assertIn("6x TP1 (s1/s4) vs 3x TP2 (s1) Sticky Coding H2H", md_h2h)
            self.assertIn("292.03 ms (98.69% cached, 177.90 tok/s)", md_h2h)
            self.assertIn("#811 slots=1 HC=256 self-eviction", md_h2h)
            self.assertIn("TP2 --slots 4 rejected rc=1", md_h2h)
            hl_start = md_h2h.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
            hl_end = md_h2h.index("## Verified Release-Facing Headlines")
            for line in md_h2h[hl_start:hl_end].splitlines():
                if line.startswith(f"| `{h2h_rel}` |"):
                    self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

            base_h = json.loads(h2h_path.read_text(encoding="utf-8"))
            for label, mutate in (
                ("tamper_u6_t2_p50", lambda d: d["head_to_head_highlights"]["u6_t2_ttft_p50_ms"].__setitem__("6x_tp1_s4", 12.34)),
                ("tamper_u6_t2_cached", lambda d: d["head_to_head_highlights"]["u6_t2_cached_pct"].__setitem__("6x_tp1_s1", 99.0)),
                ("tamper_u6_t3_decode", lambda d: d["head_to_head_highlights"]["u6_t3_agg_decode_tok_s"].__setitem__("6x_tp1_s4", 999.0)),
                ("tamper_sticky_hits", lambda d: d["head_to_head_highlights"]["sticky_hits_vs_fallbacks"]["6x_tp1_s4"].__setitem__("hits", 99)),
                ("tamper_totals_pass", lambda d: d["totals"].__setitem__("pass_count", 125)),
            ):
                with self.subTest(h2h_mutation=label):
                    mut = json.loads(json.dumps(base_h))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Muse H2H mutation {label} must fail closed")

    def test_wave_fn_504k_warm_grand_slam_and_w75m5l_w75m5m_day1_readiness(self) -> None:
        """Wave FN: 504K warm #805 Grand Slam e2e_prefill/HC=2560 + Wave 6 (W75M5L) & Wave 7 (W75M5M) Day-1 #790 readiness."""
        gs_rel = "results/dsv41-ep6-504k-warm-805-turind8.json"
        gs_path = REPO_ROOT / gs_rel
        if gs_path.is_file():
            rep_gs = audit.run_audit([(gs_path, gs_rel)], "wave-fn-504k")
            self.assertTrue(rep_gs["summary"]["all_clean"], f"{gs_rel} must pass cleanly: {rep_gs['files']}")
            self.assertEqual(rep_gs["summary"]["path_leak_total_hits"], 0)
            md_gs = audit.render_summary_markdown(rep_gs)
            self.assertIn("T2=132.36x", md_gs)
            self.assertIn("T3=200.98x", md_gs)
            self.assertIn("HC=2560 MiB", md_gs)
            self.assertIn("semantic=PASS, DSML=CONTRACT_PASS, clean=YES", md_gs)

            # Tampering e2e_prefill_tok_s MUST fail closed!
            base_gs = json.loads(gs_path.read_text(encoding="utf-8"))
            mut_epf = json.loads(json.dumps(base_gs))
            mut_epf["rung_504k_warm"]["all_turns_trace"][1]["e2e_prefill_tok_s"] = 999999.0
            mut_epf["rung_504k_warm"]["turns"][0]["e2e_prefill_tok_s"] = 999999.0
            _, _, f_epf, _ = audit.check_arithmetic(mut_epf)
            self.assertTrue(any(x.location.endswith(".e2e_prefill_tok_s") for x in f_epf))

        # Day-1 Wave 6 (W75M5L: picture_slab_ + VRAM SNAP + packed multi-frame ABBA) readiness
        w6_rel = "results/minicpmo55-w75m5l-picture-slab-vram-snap-steve-b70s.json"
        w6_doc = {
            "wave": "b70-w75m5l-picture-slab-vram-snap",
            "gates": {"picture_slab_passed": True, "vram_snap_passed": True, "packed_multiframe_passed": True},
            "zeinfo_diff": {"spill_added": []},
            "dmesg": {"diff": 0},
            "results": {
                "abba": {
                    "modes": {
                        "balanced": {
                            "summary": {
                                "minicpmo_1080p": {
                                    "new_image_encode_fps": 12.5,
                                    "new_arrival_to_fed_ms": 200.0,
                                    "new_raw_frame_e2e_fps": 5.0,
                                    "new_committed_turn_fps": 2.5,
                                }
                            }
                        }
                    }
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p6 = Path(td) / "minicpmo55-w75m5l-picture-slab-vram-snap-steve-b70s.json"
            p6.write_text(json.dumps(w6_doc), encoding="utf-8")
            rep6 = audit.run_audit([(p6, w6_rel)], "wave-fn-w6")
            self.assertTrue(rep6["summary"]["all_clean"])
            self.assertEqual(rep6["summary"]["vision_files_checked"], 1)
            md6 = audit.render_summary_markdown(rep6)
            self.assertIn("picture_slab_passed=True", md6)
            self.assertIn("vram_snap_passed=True", md6)
            self.assertIn("raw_e2e=5.00 FPS", md6)

            # Inverted FPS on W75M5L (committed > raw_e2e) MUST fail #790 check!
            bad_w6 = json.loads(json.dumps(w6_doc))
            bad_w6["results"]["abba"]["modes"]["balanced"]["summary"]["minicpmo_1080p"]["new_committed_turn_fps"] = 8.0
            _, _, f6_bad = audit.check_vision_cohorts(w6_rel, bad_w6)
            self.assertGreater(len(f6_bad), 0)

            # Day-1 Wave 7 (W75M5M: separated fresh_full_detail / exact_slice_cache / adaptive_overview_ms1 / adaptive_ondemand_hd_ms9)
            w7_rel = "results/minicpmo55-w75m5m-e2e-screenshare-steve-b70s.json"
            w7_doc = {
                "wave": "b70-w75m5m-e2e",
                "cohorts": [
                    {
                        "cohort_id": "fresh_1080p_full",
                        "scope": "fresh_full_detail",
                        "policy": "full",
                        "image_encode_fps": 10.0,
                        "raw_frame_e2e_fed_fps": 5.0,
                        "committed_turn_done_fps": 3.0,
                        "records": [{"scope": "fresh_full_detail", "policy": "full", "max_slice_nums": 9, "is_fresh_full_detail": True, "slice_cache_hits": 0}],
                    },
                    {
                        "cohort_id": "screenshare_exact_slice_cache",
                        "scope": "exact_slice_cache",
                        "policy": "exact_slice_cache",
                        "image_encode_fps": 22.0,
                        "raw_frame_e2e_fed_fps": 11.0,
                        "committed_turn_done_fps": 6.0,
                        "slice_cache_hit_rate_pct": 75.0,
                        "records": [{"scope": "exact_slice_cache", "policy": "exact_slice_cache", "max_slice_nums": 9, "slice_cache_hits": 6}],
                    },
                    {
                        "cohort_id": "adaptive_overview_stream",
                        "scope": "adaptive_overview_ms1",
                        "policy": "adaptive",
                        "image_encode_fps": 35.0,
                        "raw_frame_e2e_fed_fps": 18.0,
                        "committed_turn_done_fps": 9.0,
                        "records": [{"scope": "adaptive_overview_ms1", "policy": "adaptive", "max_slice_nums": 1, "is_fresh_full_detail": False}],
                    },
                    {
                        "cohort_id": "adaptive_ondemand_hd_zoom",
                        "scope": "adaptive_ondemand_hd_ms9",
                        "policy": "adaptive",
                        "image_encode_fps": 10.5,
                        "raw_frame_e2e_fed_fps": 5.2,
                        "committed_turn_done_fps": 3.1,
                        "records": [{"scope": "adaptive_ondemand_hd_ms9", "policy": "adaptive", "max_slice_nums": 9, "is_fresh_full_detail": False}],
                    },
                ],
            }
            p7 = Path(td) / "minicpmo55-w75m5m-e2e-screenshare-steve-b70s.json"
            p7.write_text(json.dumps(w7_doc), encoding="utf-8")
            rep7 = audit.run_audit([(p7, w7_rel)], "wave-fn-w7")
            self.assertTrue(rep7["summary"]["all_clean"], f"Wave 7 valid cohorts must pass: {rep7['files']}")
            md7 = audit.render_summary_markdown(rep7)
            self.assertIn("screenshare_exact_slice_cache", md7)
            self.assertIn("slice_cache_hit=75.0%", md7)
            self.assertIn("adaptive_ondemand_hd_ms9", md7)

            # Conflating adaptive_ondemand_hd_ms9 (is_fresh_full_detail=False) into fresh_full_detail MUST fail closed!
            bad_w7 = json.loads(json.dumps(w7_doc))
            bad_w7["cohorts"][0]["records"].append({"scope": "fresh_full_detail", "policy": "full", "max_slice_nums": 9, "is_fresh_full_detail": False})
            _, _, f7_bad = audit.check_vision_cohorts(w7_rel, bad_w7)
            self.assertGreater(len(f7_bad), 0)

    def test_wave_fp_dspark_vs_plain_ab_reconciliation_and_highlight(self) -> None:
        """Wave FP: DSpark k=5 vs plain #805 A/B receipt reconciles comparisons/totals against raw turns & renders cleanly."""
        ab_rel = "results/dsv41-ep6-dspark-vs-plain-coding-turind8.json"
        ab_path = REPO_ROOT / ab_rel
        if not ab_path.is_file():
            self.skipTest("dsv41-ep6-dspark-vs-plain-coding-turind8.json not present in checkout")

        rep = audit.run_audit([(ab_path, ab_rel)], "wave-fp-ab")
        self.assertTrue(rep["summary"]["all_clean"], f"{ab_rel} must pass cleanly: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        md = audit.render_summary_markdown(rep)
        self.assertIn("6x EP6 Auto-DSpark k=5 vs Plain #805 A/B (4K/32K/64K)", md)
        self.assertIn("exact_parity=6/6 (SHA-256)", md)
        self.assertIn("decode=3.10x-3.76x", md)
        self.assertIn("#805 6/6 blocks PASS/CONTRACT_PASS", md)
        hl_start = md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = md.index("## Verified Release-Facing Headlines")
        for line in md[hl_start:hl_end].splitlines():
            if line.startswith(f"| `{ab_rel}` |"):
                self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

        base = json.loads(ab_path.read_text(encoding="utf-8"))
        for label, mutate in (
            ("tamper_decode_speedup", lambda d: d["comparisons"][0].__setitem__("decode_speedup_x", 9.99)),
            ("tamper_e2e_speedup", lambda d: d["comparisons"][5].__setitem__("total_e2e_speedup_x", 5.55)),
            ("tamper_dspark_tok_s", lambda d: d["comparisons"][2].__setitem__("dspark_decode_tok_s", 250.0)),
            ("tamper_parity_flag", lambda d: d["comparisons"][0].__setitem__("dspark_response_sha256", "0" * 64)),
            ("tamper_totals_max", lambda d: d["totals"].__setitem__("decode_speedup_max_x", 4.50)),
            ("non_numeric_speedup", lambda d: d["comparisons"][0].__setitem__("decode_speedup_x", "3.76x")),
        ):
            with self.subTest(ab_mutation=label):
                mut = json.loads(json.dumps(base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"DSpark A/B mutation {label} must fail closed")

    def test_wave_fq_lfm25_burst_and_dspark_ab_reconciliation_and_highlight(self) -> None:
        """Wave FQ: LFM2.5-24B-A2B 6x TP1 burst24 (887.05 t/s) & 1x plain/DSpark A/B receipt passes & fails closed on tamper."""
        lfm_rel = "results/lfm25-24b-dspark-and-6x-tp1-burst-turind8.json"
        lfm_path = REPO_ROOT / lfm_rel
        if not lfm_path.is_file():
            self.skipTest("lfm25-24b-dspark-and-6x-tp1-burst-turind8.json not present in checkout")

        self.assertEqual(audit.classify_receipt(lfm_rel), "#715 LFM2.5 Planar/DPAS")
        rep = audit.run_audit([(lfm_path, lfm_rel)], "wave-fq-lfm25")
        self.assertTrue(rep["summary"]["all_clean"], f"{lfm_rel} must pass cleanly: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        self.assertGreaterEqual(rep["summary"]["arithmetic_checks"], 40)

        md = audit.render_summary_markdown(rep)
        self.assertIn("### LFM2.5-24B-A2B (6x B70 Burst & DSpark A/B)", md)
        self.assertIn("887.05/884.30 tok/s", md)
        self.assertIn("860.94 tok/s", md)
        self.assertIn("145.31 (4K) / 128.89 (16K) tok/s", md)
        self.assertIn("direct DSpark k=5 slower than plain", md)
        self.assertIn("exact_token_parity=False", md)
        hl_start = md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = md.index("## Verified Release-Facing Headlines")
        for line in md[hl_start:hl_end].splitlines():
            if line.startswith(f"| `{lfm_rel}` |"):
                self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

        base = json.loads(lfm_path.read_text(encoding="utf-8"))
        for label, mutate in (
            ("tamper_1x_plain_decode", lambda d: d["part1a_1x_card4_http_plain"]["turns"]["4k"].__setitem__("sustained_decode_tok_s_excl_first", 299.0)),
            ("tamper_dspark_decode_speedup", lambda d: d["part1b_1x_card4_direct_engine_dspark_ab"]["comparison"][0].__setitem__("decode_speedup_x", 2.5)),
            ("tamper_dspark_parity", lambda d: d["part1b_1x_card4_direct_engine_dspark_ab"]["comparison"][1].__setitem__("exact_token_parity", True)),
            ("tamper_burst_agg_goodput", lambda d: d["part2_6x_tp1_managed_b70d_bursts"]["burst24_max384_run1"]["burst24"].__setitem__("agg_decode_goodput_tok_s", 999.0)),
            ("tamper_replica_delta_sum", lambda d: d["part2_6x_tp1_managed_b70d_bursts"]["burst24_max1536"]["burst24"].__setitem__("per_replica_requests_delta", [4, 4, 4, 4, 4, 3])),
            ("tamper_stop_count", lambda d: d["part2_6x_tp1_managed_b70d_bursts"]["burst24_max1536"]["burst24"].__setitem__("stop_count", 24)),
        ):
            with self.subTest(lfm25_mutation=label):
                mut = json.loads(json.dumps(base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"LFM2.5 mutation {label} must fail closed")

    def test_wave_fr_799_comment9_dspark_ab_raw_sha_bijection_and_malformed(self) -> None:
        """Wave FR / #799 c9: joint-forged comparison SHAs, raw-only SHA drift, swapped duplicate pair, malformed row."""
        ab_rel = "results/dsv41-ep6-dspark-vs-plain-coding-turind8.json"
        ab_path = REPO_ROOT / ab_rel
        if not ab_path.is_file():
            self.skipTest("dsv41-ep6-dspark-vs-plain-coding-turind8.json not present in checkout")
        base = json.loads(ab_path.read_text(encoding="utf-8"))

        def _joint_forge_shas(d: dict) -> None:
            d["comparisons"][0]["plain_response_sha256"] = "0" * 64
            d["comparisons"][0]["dspark_response_sha256"] = "0" * 64

        def _raw_only_sha_drift(d: dict) -> None:
            d["dspark_k5_4k"]["turns"][0]["response_sha256"] = "f" * 64

        def _swapped_duplicate_pair(d: dict) -> None:
            d["comparisons"][1] = json.loads(json.dumps(d["comparisons"][0]))

        def _malformed_row(d: dict) -> None:
            d["comparisons"][0] = {"rung": "4k", "kind": "codegen"}

        for label, mutate in (
            ("joint_forge_comparison_shas", _joint_forge_shas),
            ("raw_only_dspark_sha_drift", _raw_only_sha_drift),
            ("swapped_duplicate_same_count_pair", _swapped_duplicate_pair),
            ("malformed_comparison_row", _malformed_row),
        ):
            with self.subTest(c9_mutation=label):
                mut = json.loads(json.dumps(base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"#799 c9 mutation {label} must fail closed")

    def test_wave_fr_qwen4_6x_burst_and_chaos_plus_generic_inkling_receipts(self) -> None:
        """Wave FR: Qwen4 3,990.06 t/s burst & 4,170.06/4,257.49 t/s chaos receipts + generic Inkling-2-Mini 6x TP1."""
        q_burst_rel = "results/qwen4-35b-a3b-xebit4-6x-tp1-burst-turind8.json"
        q_chaos_rel = "results/qwen4-35b-a3b-xebit4-6x-tp1-96slot-chaos-turind8.json"
        q_burst = REPO_ROOT / q_burst_rel
        q_chaos = REPO_ROOT / q_chaos_rel
        pairs: list[tuple[Path, str]] = []
        if q_burst.is_file():
            pairs.append((q_burst, q_burst_rel))
        if q_chaos.is_file():
            pairs.append((q_chaos, q_chaos_rel))
        if not pairs:
            self.skipTest("Qwen4 6x B70 burst/chaos receipts not present in checkout")

        rep = audit.run_audit(pairs, "wave-fr-qwen4")
        self.assertTrue(rep["summary"]["all_clean"], f"Qwen4 6x receipts must pass cleanly: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        md = audit.render_summary_markdown(rep)
        self.assertIn("### Qwen4-35B-A3B-XeBit4 (6x B70 Burst & 96-Req Chaos)", md)
        if q_burst.is_file():
            self.assertEqual(audit.classify_receipt(q_burst_rel), "Qwen4-35B-A3B 6x B70 Burst & Chaos")
            self.assertIn("3,990.06 tok/s", md)
            self.assertIn("464.88 tok/s", md)
            self.assertIn("145/145 HTTP 200", md)
        if q_chaos.is_file():
            self.assertEqual(audit.classify_receipt(q_chaos_rel), "Qwen4-35B-A3B 6x B70 Burst & Chaos")
            self.assertIn("4,170.06 tok/s", md)
            self.assertIn("4,257.49 tok/s", md)
            self.assertIn("3,099.32 tok/s", md)
            self.assertIn("2,644.21 tok/s", md)
            self.assertIn("480/480 HTTP 200", md)
            self.assertIn("RSTs_isolated=12", md)
        hl_start = md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = md.index("## Verified Release-Facing Headlines")
        for line in md[hl_start:hl_end].splitlines():
            if line.startswith("| `results/qwen4-"):
                self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

        if q_burst.is_file():
            bdoc = json.loads(q_burst.read_text(encoding="utf-8"))
            for label, mutate in (
                ("tamper_anchor_decode", lambda d: d["arms"]["1x_card4_anchor"]["anchor_4k"].__setitem__("sustained_decode_tok_s_excl_first", 999.0)),
                ("tamper_burst48_goodput", lambda d: d["arms"]["6x_tp1_s8_dblaze"]["bursts"]["burst48"].__setitem__("agg_decode_goodput_tok_s", 5555.0)),
                ("tamper_totals_200", lambda d: d["totals"].__setitem__("http_200_count", 144)),
            ):
                with self.subTest(qwen4_burst_mutation=label):
                    mut = json.loads(json.dumps(bdoc))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Qwen4 burst mutation {label} must fail closed")

        if q_chaos.is_file():
            cdoc = json.loads(q_chaos.read_text(encoding="utf-8"))
            for label, mutate in (
                ("tamper_chaos_goodput", lambda d: d["arms"]["6x_tp1_s8_dblaze_96"]["phases"]["burst96_rst"].__setitem__("agg_decode_goodput_tok_s", 9999.0)),
                ("tamper_rst_isolated", lambda d: d["totals"].__setitem__("tcp_rst_aborts_isolated", 11)),
                ("tamper_replica_delta", lambda d: d["arms"]["6x_tp1_s8_dblaze_96"]["phases"]["burst96_rst"].__setitem__("per_replica_requests_delta", [16, 16, 16, 16, 16, 15])),
            ):
                with self.subTest(qwen4_chaos_mutation=label):
                    mut = json.loads(json.dumps(cdoc))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Qwen4 chaos mutation {label} must fail closed")

        # Day-1 generic Inkling-2-Mini 6x TP1 burst + chaos receipt readiness
        ink_rel = "results/inkling2-mini-6x-tp1-burst-chaos-turind8.json"
        ink_doc = {
            "wave": "b70-inkling-6x-tp1-burst-chaos-turind8",
            "model": "Inkling-2-Mini-Q8_0",
            "totals": {
                "normal_requests": 4,
                "http_200_count": 4,
                "error_count": 0,
                "tcp_rst_aborts_isolated": 1,
                "worker_resets": 0,
                "chaos_vram_drift_gib": 0.0,
                "journal_fault_delta": 0,
            },
            "hygiene": {"journal_fault_delta": 0},
            "arms": {
                "6x_tp1_inkling": {
                    "fdinfo_post_clean_total_gib": 42.0,
                    "fdinfo_post_chaos_total_gib": 42.0,
                    "chaos_vram_drift_gib": 0.0,
                    "sigterm": {"sigterm_to_exit_s": 1.111, "returncode": 0},
                    "phases": {
                        "burst_clean": {
                            "total_requests": 2,
                            "rst_sent_count": 0,
                            "http_200_count": 2,
                            "stop_count": 2,
                            "pass_count": 2,
                            "error_count": 0,
                            "wall_s": 1.0,
                            "total_prompt_tokens": 200,
                            "total_completion_tokens": 1000,
                            "agg_decode_goodput_tok_s": 1000.0,
                            "e2e_input_goodput_tok_s": 200.0,
                            "ttft_p95_ms": 120.0,
                            "per_replica_requests_delta": [1, 1, 0, 0, 0, 0],
                            "aborts": [],
                            "total_incl_aborts": 2,
                            "requests": [
                                {"http_status": 200, "prompt_tokens": 100, "completion_tokens": 500, "finish_reason": "stop", "pass": True, "errors": []},
                                {"http_status": 200, "prompt_tokens": 100, "completion_tokens": 500, "finish_reason": "stop", "pass": True, "errors": []},
                            ],
                        },
                        "burst_rst": {
                            "total_requests": 2,
                            "rst_sent_count": 1,
                            "http_200_count": 2,
                            "stop_count": 2,
                            "pass_count": 2,
                            "error_count": 0,
                            "wall_s": 1.0,
                            "total_prompt_tokens": 200,
                            "total_completion_tokens": 980,
                            "agg_decode_goodput_tok_s": 980.0,
                            "e2e_input_goodput_tok_s": 200.0,
                            "per_replica_requests_delta": [1, 1, 1, 0, 0, 0],
                            "aborts": [{"rst_sent": True}],
                            "total_incl_aborts": 3,
                            "requests": [
                                {"http_status": 200, "prompt_tokens": 100, "completion_tokens": 490, "finish_reason": "stop", "pass": True, "errors": []},
                                {"http_status": 200, "prompt_tokens": 100, "completion_tokens": 490, "finish_reason": "stop", "pass": True, "errors": []},
                            ],
                        },
                    },
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            pi = Path(td) / "inkling2-mini-6x-tp1-burst-chaos-turind8.json"
            pi.write_text(json.dumps(ink_doc), encoding="utf-8")
            self.assertEqual(audit.classify_receipt(ink_rel), "Inkling-2-Mini 6x B70 Burst & Chaos")
            repi = audit.run_audit([(pi, ink_rel)], "wave-fr-inkling")
            self.assertTrue(repi["summary"]["all_clean"], f"Generic Inkling-2-Mini receipt must pass: {repi['files']}")
            mdi = audit.render_summary_markdown(repi)
            self.assertIn("### Inkling-2-Mini (6x B70 Burst & Chaos)", mdi)
            self.assertIn("clean=1,000.00 tok/s", mdi)
            self.assertIn("chaos=980.00 tok/s", mdi)
            self.assertIn("RSTs_isolated=1", mdi)

    def test_wave_ft_799c10_805c8_dynamic_counterexamples_and_real_inkling_receipt(self) -> None:
        """Wave FT: #799 c10 dynamic LFM2.5 counterexamples (passing max384 + faster DSpark) + #805 c8 Qwen4/Inkling separation."""
        # 1. #799 c10: Real LFM2.5 shows pass-only task/s + internal_summary scope; synthetic passing max384 & faster DSpark flip verdicts dynamically!
        lfm_rel = "results/lfm25-24b-dspark-and-6x-tp1-burst-turind8.json"
        lfm_path = REPO_ROOT / lfm_rel
        if lfm_path.is_file():
            rep_real = audit.run_audit([(lfm_path, lfm_rel)], "wave-ft-lfm-real")
            self.assertTrue(rep_real["summary"]["all_clean"])
            md_real = audit.render_summary_markdown(rep_real)
            self.assertIn("106.53 tok/s", md_real)
            self.assertIn("0.0982 task/s", md_real)
            self.assertIn("summary-row internal consistency", md_real)
            self.assertIn("direct DSpark k=5 slower than plain", md_real)

            # Synthetic counterexample: all 24 max384 pass with visible bytes + DSpark faster (1.50x) with exact parity!
            good = json.loads(lfm_path.read_text(encoding="utf-8"))
            for run_k in ("burst24_max384_run1", "burst24_max384_run2"):
                b = good["part2_6x_tp1_managed_b70d_bursts"][run_k]["burst24"]
                b["stop_count"] = 24
                b["pass_count"] = 24
                for r in b["requests"]:
                    r["finish_reason"] = "stop"
                    r["pass"] = True
                    r["response_bytes"] = 612
            for c in good["part1b_1x_card4_direct_engine_dspark_ab"]["comparison"]:
                c["dspark_decode_tok_s"] = round(c["plain_decode_tok_s"] * 1.5, 2)
                c["decode_speedup_x"] = 1.5
                c["dspark_prefill_tok_s"] = round(c["plain_prefill_tok_s"] * 1.1, 2)
                c["prefill_speedup_x"] = 1.1
                c["dspark_gen_ids_sha256"] = c["plain_gen_ids_sha256"]
                c["exact_token_parity"] = True
            with tempfile.TemporaryDirectory() as td:
                pg = Path(td) / "lfm25-24b-fast-answer-counterexample.json"
                pg.write_text(json.dumps(good), encoding="utf-8")
                rep_good = audit.run_audit([(pg, "results/lfm25-24b-fast-answer-counterexample.json")], "wave-ft-good")
                self.assertTrue(rep_good["summary"]["all_clean"], f"Counterexample must pass: {rep_good['files']}")
                md_good = audit.render_summary_markdown(rep_good)
                self.assertNotIn("0/24 stop", md_good)
                self.assertNotIn("slower than plain", md_good)
                self.assertNotIn("exact_token_parity=False", md_good)
                self.assertIn("pass=24/24 & 24/24", md_good)
                self.assertIn("direct DSpark k=5 faster/parity vs plain", md_good)

        # 2. #805 c8: Real Qwen4 chaos receipt separates 472/480 heuristic stop/pass & ~4,092 pass-only rate from 4,257.49 total
        q_chaos_rel = "results/qwen4-35b-a3b-xebit4-6x-tp1-96slot-chaos-turind8.json"
        q_chaos = REPO_ROOT / q_chaos_rel
        if q_chaos.is_file():
            rep_q = audit.run_audit([(q_chaos, q_chaos_rel)], "wave-ft-qchaos")
            self.assertTrue(rep_q["summary"]["all_clean"])
            md_q = audit.render_summary_markdown(rep_q)
            self.assertIn("burst_heuristic_pass=472/480 (8 length-capped)", md_q)
            self.assertIn("pass_only=4,092.", md_q)
            self.assertIn("#805 burst/chaos pass=472/480 are heuristic stop/length checks", md_q)

        # 3. Real committed TurinD8 Inkling-2-Mini 6x TP1 burst + chaos receipt (01f0d083f0, 2,601.43 tok/s)
        ink_real_rel = "results/inkling-2-mini-6x-tp1-chaos-turind8.json"
        ink_real = REPO_ROOT / ink_real_rel
        if ink_real.is_file():
            self.assertEqual(audit.classify_receipt(ink_real_rel), "Inkling-2-Mini 6x B70 Burst & Chaos")
            rep_ink = audit.run_audit([(ink_real, ink_real_rel)], "wave-ft-inkling-real")
            self.assertTrue(rep_ink["summary"]["all_clean"], f"Real Inkling 6x receipt must pass cleanly: {rep_ink['files']}")
            self.assertEqual(rep_ink["summary"]["path_leak_total_hits"], 0)
            md_ink = audit.render_summary_markdown(rep_ink)
            self.assertIn("### Inkling-2-Mini (6x B70 Burst & Chaos)", md_ink)
            self.assertIn("2,601.43 tok/s", md_ink)
            self.assertIn("1,797.75 tok/s", md_ink)
            self.assertIn("1,648.40 tok/s", md_ink)
            self.assertIn("173.06 tok/s", md_ink)
            self.assertIn("0B visible - capped gen", md_ink)
            self.assertIn("65/96 0B-visible", md_ink)
            self.assertIn("pass=0/6", md_ink)
            self.assertIn("193/193 HTTP 200", md_ink)
            self.assertIn("finish_reason='length' inside <think>", md_ink)
            hl_start = md_ink.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
            hl_end = md_ink.index("## Verified Release-Facing Headlines")
            for line in md_ink[hl_start:hl_end].splitlines():
                if line.startswith(f"| `{ink_real_rel}` |"):
                    self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

    def test_wave_fv_lfm25_thinking_off_and_dspark_6x_receipts_plus_tampers(self) -> None:
        """Wave FV: wire both new TurinD8 LFM2.5 receipts (4d11d6c4e1 & d5b69af9b6) with full reconciliation & tampers."""
        fq_rel = "results/wavefq-fr-lfm25-thinking-off-goodput-turind8.json"
        ds_rel = "results/lfm25-24b-dspark-6x-tp1-verified-goodput-turind8.json"
        fq_path = REPO_ROOT / fq_rel
        ds_path = REPO_ROOT / ds_rel
        pairs: list[tuple[Path, str]] = []
        if fq_path.is_file():
            pairs.append((fq_path, fq_rel))
        if ds_path.is_file():
            pairs.append((ds_path, ds_rel))
        if not pairs:
            self.skipTest("New TurinD8 LFM2.5 receipts not present in checkout")

        rep = audit.run_audit(pairs, "wave-fv-lfm25")
        self.assertTrue(rep["summary"]["all_clean"], f"New LFM2.5 receipts must pass cleanly: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        md = audit.render_summary_markdown(rep)
        self.assertIn("### LFM2.5-24B-A2B (6x B70 Burst & DSpark A/B)", md)
        hl_start = md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = md.index("## Verified Release-Facing Headlines")
        for line in md[hl_start:hl_end].splitlines():
            if line.startswith("| `results/"):
                self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

        if fq_path.is_file():
            self.assertEqual(audit.classify_receipt(fq_rel), "#715 LFM2.5 Planar/DPAS")
            self.assertIn("3/3 explicit-off AST PASS + 1 thinking control", md)
            self.assertIn("256.14 tok/s (1.71x", md)
            self.assertIn("802.99 tok/s total / 740.26 tok/s pass-only (2.818 tasks/s", md)
            self.assertIn("not 4 no-thinking answers", md)
            self.assertIn("no burst code/AST", md)

            base_fq = json.loads(fq_path.read_text(encoding="utf-8"))
            for label, mutate in (
                ("tamper_dspark_speedup", lambda d: d["part2_card4_dspark_managed_daemon"].__setitem__("plain_vs_dspark_decode_speedup_x", 2.5)),
                ("tamper_exact_text_flag", lambda d: d["part2_card4_dspark_managed_daemon"].__setitem__("plain_vs_dspark_exact_text_match", False)),
                ("tamper_card4_ast_source", lambda d: d["part1_card4_thinking_off_clean_ast"]["cases"]["1a_reasoning_effort_none"].__setitem__(
                    "response_text",
                    d["part1_card4_thinking_off_clean_ast"]["cases"]["1a_reasoning_effort_none"]["response_text"].replace(
                        "(self.vram_gib_per_shard - self.reserve_gib)", "self.vram_gib_per_shard - self.reserve_gib"
                    ),
                )),
                ("tamper_reasoning_empty_cnt", lambda d: d["part3_6x_tp1_verified_goodput"]["burst24"].__setitem__("reasoning_empty_count", 23)),
                ("dup_burst_req_id", lambda d: d["part3_6x_tp1_verified_goodput"]["burst24"]["requests"][1].__setitem__("request_id", "b24_00")),
                ("malformed_burst_row", lambda d: d["part3_6x_tp1_verified_goodput"]["burst24"]["requests"].__setitem__(0, "not-a-dict")),
            ):
                with self.subTest(fq_mutation=label):
                    mut = json.loads(json.dumps(base_fq))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Wave FQ/FR LFM2.5 mutation {label} must fail closed")

        if ds_path.is_file():
            self.assertEqual(audit.classify_receipt(ds_rel), "#715 LFM2.5 Planar/DPAS")
            self.assertIn("1,208.50 tok/s total & pass-only (24/24 ast_ok, 8.021 tasks/s", md)
            self.assertIn("implied_6x=1,522.56 tok/s", md)
            self.assertIn("r1=626.13 total / 488.07 pass-only", md)
            self.assertIn("drift=0.000 GiB", md)
            self.assertIn("break-even al~4.7-4.8", md)
            self.assertIn("b24_03_SA diverged", md)
            self.assertIn("without raw response_text or per-method execution vector retention", md)

            base_ds = json.loads(ds_path.read_text(encoding="utf-8"))
            for label, mutate in (
                ("tamper_pass_only_tok_s", lambda d: d["burst24_r1"].__setitem__("pass_only_decode_tok_s", 626.13)),
                ("tamper_pass_tasks_s", lambda d: d["burst24_explicit_r1"].__setitem__("pass_only_tasks_per_s", 9.99)),
                ("tamper_ast_ok_count", lambda d: d["burst24_explicit_r1"].__setitem__("ast_ok_count", 23)),
                ("tamper_vram_drift", lambda d: d["terse_burst24_suite_meta"].__setitem__("vram_post_rst_to_post_recovery_drift_gib", 0.5)),
                ("tamper_implied_6x", lambda d: d["explicit_spec_6x_meta"].__setitem__("implied_6x_steady_state_decode_tok_s", 2000.0)),
                ("tamper_dspark_accept_rate", lambda d: d["root_cause_card4"]["dspark_stats_k7_vs_k5"]["k7_default"]["cases"][0]["dspark_stats"].__setitem__("accept_rate", 0.5)),
                ("tamper_dspark_al", lambda d: d["root_cause_card4"]["dspark_stats_k7_vs_k5"]["k5_explicit"]["cases"][0]["dspark_stats"].__setitem__("al", 4.0)),
                ("tamper_rst_launched", lambda d: d["burst24_rst"].__setitem__("total_launched_requests", 25)),
                ("dup_explicit_req_id", lambda d: d["burst24_explicit_r1"]["requests"][1].__setitem__("request_id", "exp_00")),
            ):
                with self.subTest(ds_mutation=label):
                    mut = json.loads(json.dumps(base_ds))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"LFM2.5 DSpark 6x mutation {label} must fail closed")

    def test_wave_fv_799c11_burst_quality_stats_and_internal_ab_guards(self) -> None:
        """#799 c11: unknown vs zero counters, tool_calls != length cap, partial AST caveat, empty runs[] stays internal."""
        # 1. Missing raw rows & missing counters -> unknown (None), NEVER fabricated zeros or length=total-stop or pass=stop!
        q_missing = audit._burst_quality_stats({"total_requests": 24, "stop_count": 20})
        self.assertEqual(q_missing["total"], 24)
        self.assertEqual(q_missing["stop_n"], 20)
        self.assertIsNone(q_missing["pass_n"])
        self.assertIsNone(q_missing["len_cap_n"])
        self.assertIsNone(q_missing["vis_bytes"])
        self.assertIsNone(q_missing["zero_vis_bytes_n"])
        self.assertIsNone(q_missing["pass_only_tok_s"])
        self.assertIsNone(q_missing["pass_tasks_s"])
        self.assertFalse(q_missing["has_ast_or_code"])

        # 2. Raw rows with absent response_bytes -> vis_bytes is None (not silently 0)
        q_nobytes = audit._burst_quality_stats({
            "wall_s": 2.0,
            "requests": [
                {"request_id": "r0", "finish_reason": "stop", "pass": True, "completion_tokens": 100},
                {"request_id": "r1", "finish_reason": "stop", "pass": True, "completion_tokens": 100, "response_bytes": 500},
            ],
        })
        self.assertIsNone(q_nobytes["vis_bytes"])
        self.assertIsNone(q_nobytes["zero_vis_bytes_n"])
        self.assertEqual(q_nobytes["vis_bytes_missing_n"], 1)

        # 3. Raw rows with finish_reason="tool_calls" -> counted in tool_calls_n, NEVER in len_cap_n!
        q_tools = audit._burst_quality_stats({
            "wall_s": 2.0,
            "requests": [
                {"request_id": "r0", "finish_reason": "stop", "pass": True, "completion_tokens": 50, "response_bytes": 200},
                {"request_id": "r1", "finish_reason": "tool_calls", "pass": True, "completion_tokens": 40, "response_bytes": 0},
                {"request_id": "r2", "finish_reason": "length", "pass": False, "completion_tokens": 512, "response_bytes": 1000},
            ],
        })
        self.assertEqual(q_tools["stop_n"], 1)
        self.assertEqual(q_tools["tool_calls_n"], 1)
        self.assertEqual(q_tools["len_cap_n"], 1)
        self.assertEqual(q_tools["pass_n"], 2)

        # 4. Single AST verdict among 24 rows MUST NOT suppress heuristic-only caveat for the remaining 23!
        reqs_24 = [
            {
                "request_id": f"b_{i:02d}",
                "http_status": 200,
                "prompt_tokens": 100,
                "completion_tokens": 100,
                "finish_reason": "stop",
                "response_bytes": 400,
                "pass": True,
                "errors": [],
                **({"ast_verdict": {"status": "PASS", "vectors_checked": 24, "vectors_passed": 24}} if i == 0 else {}),
            }
            for i in range(24)
        ]
        q_partial = audit._burst_quality_stats({"wall_s": 1.0, "requests": reqs_24})
        self.assertEqual(q_partial["ast_graded_n"], 1)
        self.assertFalse(q_partial["all_rows_ast_graded"])
        self.assertFalse(q_partial["has_ast_or_code"])
        partial_doc = {
            "model": "Qwen4-35B-A3B-XeBit4",
            "totals": {"normal_requests": 24, "http_200_count": 24, "error_count": 0, "worker_resets": 0},
            "arms": {
                "6x_tp1_s4": {
                    "bursts": {
                        "burst24": {
                            "total_requests": 24,
                            "http_200_count": 24,
                            "stop_count": 24,
                            "pass_count": 24,
                            "error_count": 0,
                            "wall_s": 1.0,
                            "total_prompt_tokens": 2400,
                            "total_completion_tokens": 2400,
                            "agg_decode_goodput_tok_s": 2400.0,
                            "requests": reqs_24,
                        }
                    }
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            pp = Path(td) / "qwen4-partial-ast.json"
            pp.write_text(json.dumps(partial_doc), encoding="utf-8")
            rep_p = audit.run_audit([(pp, "results/qwen4-partial-ast.json")], "wave-fv-partial")
            self.assertTrue(rep_p["summary"]["all_clean"])
            md_p = audit.render_summary_markdown(rep_p)
            self.assertIn("1/24 burst rows AST-graded; remaining 23 heuristic-only", md_p)

        # 5. Empty/unrelated runs=[] / plain_runs=[] on LFM direct A/B MUST NOT remove internal-summary label!
        lfm_path = REPO_ROOT / "results" / "lfm25-24b-dspark-and-6x-tp1-burst-turind8.json"
        if lfm_path.is_file():
            doc_runs = json.loads(lfm_path.read_text(encoding="utf-8"))
            doc_runs["part1b_1x_card4_direct_engine_dspark_ab"]["runs"] = []
            doc_runs["part1b_1x_card4_direct_engine_dspark_ab"]["plain_runs"] = []
            with tempfile.TemporaryDirectory() as td:
                pr = Path(td) / "lfm25-empty-runs.json"
                pr.write_text(json.dumps(doc_runs), encoding="utf-8")
                rep_r = audit.run_audit([(pr, "results/lfm25-empty-runs.json")], "wave-fv-empty-runs")
                self.assertTrue(rep_r["summary"]["all_clean"])
                vmetrics = rep_r["files"][0]["verified_metrics"]
                self.assertTrue(
                    any(m["metric"] == "lfm25_dspark_decode_speedup_internal_summary" for m in vmetrics),
                    "Empty runs=[] must stay labeled _internal_summary",
                )
                md_r = audit.render_summary_markdown(rep_r)
                self.assertIn("summary-row internal consistency; no reconciled raw paired per-run arrays", md_r)

    def test_wave_fw_four_6x_ast_verified_goodput_receipts_and_tampers(self) -> None:
        """Wave FW: wire all 4 new 6x B70 AST-verified goodput receipts (Qwen4, Inkling, Muse, DSV4.1 EP6) + tampers."""
        receipt_specs = (
            (
                "results/qwen4-35b-a3b-xebit4-6x-tp1-ast-verified-goodput-turind8.json",
                "Qwen4-35B-A3B 6x B70 Burst & Chaos",
                ("5,192.71 tok/s", "35.982 tasks/s", "4,324.82 tok/s", "total=144/144 ast_ok, rsn0=144/144"),
            ),
            (
                "results/inkling-2-mini-6x-tp1-verified-goodput-turind8.json",
                "Inkling-2-Mini 6x B70 Burst & Chaos",
                ("2,182.65 tok/s", "6.036 tasks/s", "1,464.03 tok/s", "total=144/144 ast_ok, rsn0=0/144", "Card-4 anchor retains clipped response_preview"),
            ),
            (
                "results/muse-6x-tp1-ast-verified-goodput-turind8.json",
                "Muse 1.5 48-slot & 128K Lossless",
                ("1,195.00 tok/s", "6.804 tasks/s", "1,092.19 tok/s", "total=144/144 ast_ok, rsn0=0/144", "vram_drift=0.000 GiB"),
            ),
            (
                "results/dsv41-ep6-ast-verified-goodput-turind8.json",
                "DeepSeek-V4.1 64-slot & Multi-slot",
                ("487.30 tok/s", "3.199 tasks/s", "368.87 tok/s", "total=96/96 ast_ok, rsn0=96/96", "vram_drift=0.000 GiB"),
            ),
        )
        pairs: list[tuple[Path, str]] = []
        present: list[tuple[str, str, tuple[str, ...]]] = []
        for rel, exp_cat, tokens in receipt_specs:
            p = REPO_ROOT / rel
            if p.is_file():
                self.assertEqual(audit.classify_receipt(rel), exp_cat)
                pairs.append((p, rel))
                present.append((rel, exp_cat, tokens))
        if not pairs:
            self.skipTest("New 6x AST-verified goodput receipts not present in checkout")

        rep = audit.run_audit(pairs, "wave-fw-ast-6x")
        self.assertTrue(rep["summary"]["all_clean"], f"New 6x AST receipts must pass cleanly: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        md = audit.render_summary_markdown(rep)
        hl_start = md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = md.index("## Verified Release-Facing Headlines")
        hl_section = md[hl_start:hl_end]
        for rel, _, tokens in present:
            self.assertIn(f"`{rel}`", hl_section)
            for tok in tokens:
                self.assertIn(tok, hl_section, f"{rel} missing expected token {tok!r}")
            # Verify #805 c10/c11 honest scope disclosure (no raw per-reply source text retention)
            self.assertIn("without raw per-reply source text", hl_section)
            for line in hl_section.splitlines():
                if line.startswith(f"| `{rel}` |"):
                    self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

        # Tamper fixtures on Qwen4, Inkling, Muse, and DSV4.1 EP6
        q_path = REPO_ROOT / "results/qwen4-35b-a3b-xebit4-6x-tp1-ast-verified-goodput-turind8.json"
        if q_path.is_file():
            base_q = json.loads(q_path.read_text(encoding="utf-8"))
            for label, mutate in (
                ("qwen4_tamper_agg", lambda d: d["burst96_ast"].__setitem__("agg_decode_goodput_tok_s", 6000.0)),
                ("qwen4_tamper_pass_tasks", lambda d: d["burst96_ast"].__setitem__("pass_only_tasks_per_s", 40.0)),
                ("qwen4_tamper_ast_ok", lambda d: d["burst48_ast"].__setitem__("ast_ok_count", 47)),
                ("qwen4_tamper_think_tag", lambda d: d["burst48_ast"].__setitem__("think_tag_count", 1)),
                ("qwen4_tamper_rsn_empty_row", lambda d: d["burst48_ast"]["requests"][0].__setitem__("reasoning_chars", 12)),
                ("qwen4_dup_req_id", lambda d: d["burst48_ast"]["requests"][1].__setitem__("request_id", d["burst48_ast"]["requests"][0]["request_id"])),
                ("qwen4_tamper_fdinfo", lambda d: d["server_meta"].__setitem__("fdinfo_ready_total_gib", 99.0)),
            ):
                with self.subTest(qwen4_ast_mutation=label):
                    mut = json.loads(json.dumps(base_q))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Mutation {label} must fail closed")

        ink_path = REPO_ROOT / "results/inkling-2-mini-6x-tp1-verified-goodput-turind8.json"
        if ink_path.is_file():
            base_i = json.loads(ink_path.read_text(encoding="utf-8"))
            for label, mutate in (
                ("inkling_tamper_strict_rsn0", lambda d: d["burst96_s16"].__setitem__("strict_rsn0_pass_count", 96)),
                ("inkling_tamper_card4_rsn", lambda d: d["part1_card4_thinking_off_anchor"]["cases"]["1a_reasoning_effort_none"].__setitem__("reasoning_empty", True)),
            ):
                with self.subTest(inkling_ast_mutation=label):
                    mut = json.loads(json.dumps(base_i))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Mutation {label} must fail closed")

        ds_path = REPO_ROOT / "results/dsv41-ep6-ast-verified-goodput-turind8.json"
        if ds_path.is_file():
            base_d = json.loads(ds_path.read_text(encoding="utf-8"))
            for label, mutate in (
                ("dsv41_tamper_burst64_agg", lambda d: d["burst64_ast"].__setitem__("agg_decode_goodput_tok_s", 550.0)),
                ("dsv41_tamper_strict_rsn0", lambda d: d["burst64_ast"].__setitem__("strict_rsn0_pass_count", 63)),
                ("dsv41_malformed_row", lambda d: d["burst32_ast"]["requests"].__setitem__(0, "bad")),
            ):
                with self.subTest(dsv41_ast_mutation=label):
                    mut = json.loads(json.dumps(base_d))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Mutation {label} must fail closed")

    def test_wave_fy_wavefv_b70d_spec_and_4x_ep4_scaling_receipt_plus_tampers(self) -> None:
        """Wave FY: wire Wave FV live b70d --spec seal + 4x EP4 vs 6x EP6 748B AST scaling receipt (77d67dea04) + tampers."""
        rel = "results/wavefv-daemon-spec-and-4x-ep4-ast-turind8.json"
        p = REPO_ROOT / rel
        if not p.is_file():
            self.skipTest("wavefv-daemon-spec-and-4x-ep4-ast-turind8.json not present in checkout")

        self.assertEqual(audit.classify_receipt(rel), "4x B70 EP4")
        rep = audit.run_audit([(p, rel)], "wave-fy-ep4")
        self.assertTrue(rep["summary"]["all_clean"], f"{rel} must pass cleanly: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        self.assertGreaterEqual(rep["summary"]["arithmetic_checks"], 100)

        md = audit.render_summary_markdown(rep)
        hl_start = md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = md.index("## Verified Release-Facing Headlines")
        hl_section = md[hl_start:hl_end]
        for tok in (
            f"`{rel}`",
            "Wave FV b70d --spec Seal & 4x EP4 vs 6x EP6 748B AST Scaling",
            "argv_has_spec5=True",
            "228.08->226.53 tok/s",
            "spec=8 HTTP 400 same_pid=True",
            "ep4_burst32_ast=112.50 tok/s",
            "ep4_burst64_ast=118.66 tok/s",
            "96/96 ast_ok, 96/96 rsn0, vram_drift=0.000 GiB",
            "3.28x (368.87 vs 112.50) & 4.11x (487.30 vs 118.66)",
            "without raw per-reply source text or per-method execution vectors",
            "dsv41-ep6-ast-verified-goodput-turind8.json",
        ):
            self.assertIn(tok, hl_section, f"Missing expected token {tok!r}")
        for line in hl_section.splitlines():
            if line.startswith(f"| `{rel}` |"):
                self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

        base = json.loads(p.read_text(encoding="utf-8"))
        for label, mutate in (
            ("tamper_h2h_speedup64", lambda d: d["ep6_vs_ep4_h2h_comparison"]["burst64_ast"].__setitem__("ep6_over_ep4_speedup", 5.0)),
            ("tamper_h2h_ep4_agg", lambda d: d["ep6_vs_ep4_h2h_comparison"]["burst32_ast"].__setitem__("ep4_agg_tok_s", 120.0)),
            ("tamper_h2h_ct", lambda d: d["ep6_vs_ep4_h2h_comparison"]["burst64_ast"].__setitem__("completion_tokens", 9000)),
            ("tamper_ep4_burst64_agg", lambda d: d["ep4_burst64_ast"].__setitem__("agg_decode_goodput_tok_s", 200.0)),
            ("tamper_ep4_ast_ok", lambda d: d["ep4_burst32_ast"].__setitem__("ast_ok_count", 31)),
            ("tamper_ep4_fdinfo_ready", lambda d: d["part2_4x_b70_ep4_meta"].__setitem__("fdinfo_ready_total_gib", 100.0)),
            ("tamper_card4_rsn", lambda d: d["part1_wavefv_b70d_spec_proof"]["spec5_pre_invalid_switch"].__setitem__("reasoning_empty", False)),
            ("dup_ep4_req_id", lambda d: d["ep4_burst32_ast"]["requests"][1].__setitem__("request_id", d["ep4_burst32_ast"]["requests"][0]["request_id"])),
        ):
            with self.subTest(wavefv_ep4_mutation=label):
                mut = json.loads(json.dumps(base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"Wave FY mutation {label} must fail closed")

    def test_wave_ga_qwen4_dp_scaling_and_longctx_coding_ladders_plus_tampers(self) -> None:
        """Wave GA: wire Qwen4 1x->2x->4x->6x DP scaling (78a3730668) & 1x long-ctx #805 ladder (b4715a2437) + tampers."""
        rel_scale = "results/qwen4-35b-a3b-xebit4-1x-2x-4x-6x-scaling-turind8.json"
        rel_lctx = "results/qwen4-35b-a3b-xebit4-1x-longctx-coding-ladder-turind8.json"
        p_scale = REPO_ROOT / rel_scale
        p_lctx = REPO_ROOT / rel_lctx
        pairs = [(p, r) for p, r in ((p_scale, rel_scale), (p_lctx, rel_lctx)) if p.is_file()]
        if not pairs:
            self.skipTest("New Qwen4 scaling / long-context receipts not present in checkout")

        rep = audit.run_audit(pairs, "wave-ga-qwen4")
        self.assertTrue(rep["summary"]["all_clean"], f"New Qwen4 receipts must pass cleanly: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        self.assertEqual(rep["summary"]["arithmetic_unverified_files"], 0)
        md = audit.render_summary_markdown(rep)
        hl_start = md.index("## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights")
        hl_end = md.index("## Verified Release-Facing Headlines")
        hl_section = md[hl_start:hl_end]

        if p_scale.is_file():
            for tok in (
                f"`{rel_scale}`",
                "Matched 1x->2x->4x->6x TP1 DP Scaling Ladder (DBlaze-V4)",
                "1x=881.41 tok/s (1.00x, 100.0%, 16/16 ast_ok)",
                "2x=1,691.06 tok/s (1.92x, 95.9%, 32/32 ast_ok)",
                "4x=3,055.92 tok/s (3.47x, 86.7%, 64/64 ast_ok)",
                "6x ref=5,192.71 tok/s (5.89x, 98.2%, 96/96 ast_ok)",
                "total=208/208 ast_ok (112 new + 96 ref 6x), rsn0=208/208",
                "usr_p50=139.35-143.07 tok/s",
                "without raw per-reply source text or per-method execution vectors",
                "mem_min=1,206.0 MiB",
            ):
                self.assertIn(tok, hl_section, f"Scaling highlight missing {tok!r}")
            for line in hl_section.splitlines():
                if line.startswith(f"| `{rel_scale}` |"):
                    self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

            base_s = json.loads(p_scale.read_text(encoding="utf-8"))
            for label, mutate in (
                ("scale_tamper_speedup6x", lambda d: d["scaling_ladder_summary"][3].__setitem__("speedup_vs_1x", 6.0)),
                ("scale_tamper_eff4x", lambda d: d["scaling_ladder_summary"][2].__setitem__("efficiency_pct", 95.0)),
                ("scale_tamper_agg2x", lambda d: d["scaling_ladder_summary"][1].__setitem__("agg_tok_s", 1750.0)),
                ("scale_tamper_ast_pass", lambda d: d["scaling_ladder_summary"][0].__setitem__("ast_pass", "15/16")),
                ("scale_tamper_rsn0", lambda d: d["scaling_ladder_summary"][2].__setitem__("rsn0", "63/64")),
                ("scale_dup_cards", lambda d: d["scaling_ladder_summary"][1].__setitem__("cards", 1)),
                ("scale_tamper_fdinfo4x", lambda d: d["rung_4x_meta"].__setitem__("fdinfo_ready_total_gib", 99.0)),
                ("scale_tamper_ref6_agg", lambda d: d["ref_6x_burst96_ast_8d462803d"].__setitem__("agg_decode_goodput_tok_s", 5500.0)),
                ("scale_dup_req_id", lambda d: d["burst64_ast"]["requests"][1].__setitem__("request_id", d["burst64_ast"]["requests"][0]["request_id"])),
            ):
                with self.subTest(scaling_mutation=label):
                    mut = json.loads(json.dumps(base_s))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Scaling mutation {label} must fail closed")

        if p_lctx.is_file():
            for tok in (
                f"`{rel_lctx}`",
                "1x Card-4 Long-Context #805 Coding Ladder (32K/64K/120K, HC=2048)",
                "9/9 #805 PASS (rsn=0)",
                "10.04x, 99.42% cached, 484.06 tok/s, AST 24/24",
                "12.01x, 99.71% cached, 472.29 tok/s, AST 24/24",
                "15.25x, 99.84% cached, 449.58 tok/s, AST 24/24",
                "16.22x, report_defect CONTRACT_PASS",
                "vram_drift=1.192 GiB, SIGTERM=1.265s, faults=0",
                "140,790 Qwen4 tokens",
                "decode rate withheld (null)",
            ):
                self.assertIn(tok, hl_section, f"Long-ctx highlight missing {tok!r}")
            for line in hl_section.splitlines():
                if line.startswith(f"| `{rel_lctx}` |"):
                    self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

            base_l = json.loads(p_lctx.read_text(encoding="utf-8"))
            bad_code = base_l["rungs"]["120k"]["t2"]["response_text"].replace(
                "self.num_shards * (self.vram_gib_per_shard - self.reserve_gib)",
                "self.num_shards * self.vram_gib_per_shard - self.reserve_gib",
            )
            for label, mutate in (
                ("lctx_tamper_t2_speedup", lambda d: d["rungs"]["120k"].__setitem__("t2_ttft_speedup_vs_t1", 19.0)),
                ("lctx_tamper_t3_speedup", lambda d: d["rungs"]["120k"].__setitem__("t3_ttft_speedup_vs_t1", 20.0)),
                ("lctx_cached_gt_prompt", lambda d: d["rungs"]["64k"]["t2"].__setitem__("cached_tokens", 99999)),
                ("lctx_tamper_decode_rate", lambda d: d["rungs"]["32k"]["t2"].__setitem__("sustained_decode_tok_s_excl_first", 600.0)),
                ("lctx_tamper_ast_code_formula", lambda d: (d["rungs"]["120k"]["t2"].__setitem__("response_text", bad_code), d["rungs"]["120k"]["t2"].__setitem__("response_bytes", len(bad_code.encode("utf-8"))))),
                ("lctx_tamper_tool_args", lambda d: d["rungs"]["64k"]["t3"]["tool_args"].__setitem__("error_code", "WRONG")),
                ("lctx_tamper_resp_bytes", lambda d: d["rungs"]["32k"]["t1"].__setitem__("response_bytes", 10)),
                ("lctx_tamper_vram_drift", lambda d: d["server_meta"].__setitem__("vram_drift_gib", 0.0)),
            ):
                with self.subTest(longctx_mutation=label):
                    mut = json.loads(json.dumps(base_l))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"Long-ctx mutation {label} must fail closed")

    def test_wave_ga_799_c12_strict_rsn0_cross_check_absent_telemetry_and_think_leaks(self) -> None:
        """#799 c12: cross-check strict_rsn0_pass against raw evidence, reject absent rows/fields, preserve unknown vs 0, render real <think> leaks."""
        muse_path = REPO_ROOT / "results/muse-6x-tp1-ast-verified-goodput-turind8.json"
        if not muse_path.is_file():
            self.skipTest("muse-6x-tp1-ast-verified-goodput-turind8.json not present in checkout")
        base_m = json.loads(muse_path.read_text(encoding="utf-8"))

        # 1. Exact #799 c12 false-pass: jointly flip requests[0].strict_rsn0_pass=True and strict_rsn0_pass_count=1
        #    while reasoning_chars=121 and reasoning_empty=False -> MUST FAIL CLOSED!
        joint_tamper = json.loads(json.dumps(base_m))
        self.assertGreater(joint_tamper["burst48_ast"]["requests"][0]["reasoning_chars"], 0)
        self.assertFalse(joint_tamper["burst48_ast"]["requests"][0]["reasoning_empty"])
        joint_tamper["burst48_ast"]["requests"][0]["strict_rsn0_pass"] = True
        joint_tamper["burst48_ast"]["strict_rsn0_pass_count"] = 1
        _, _, fm_joint, _ = audit.check_arithmetic(joint_tamper)
        self.assertTrue(
            any("strict_rsn0_pass" in f.location for f in fm_joint),
            f"Joint strict_rsn0_pass + count tamper must fail closed: {fm_joint}",
        )

        # 2. Absent requests[] and missing/bad typed fields MUST FAIL CLOSED!
        for label, mutate in (
            ("empty_requests", lambda d: d["burst48_ast"].__setitem__("requests", [])),
            ("missing_reasoning_chars", lambda d: d["burst48_ast"]["requests"][0].pop("reasoning_chars")),
            ("negative_reasoning_chars", lambda d: d["burst48_ast"]["requests"][0].__setitem__("reasoning_chars", -1)),
            ("bool_reasoning_chars", lambda d: d["burst48_ast"]["requests"][0].__setitem__("reasoning_chars", True)),
            ("missing_reasoning_empty", lambda d: d["burst48_ast"]["requests"][0].pop("reasoning_empty")),
            ("missing_has_think_tag", lambda d: d["burst48_ast"]["requests"][0].pop("has_think_tag")),
            ("missing_strict_rsn0_pass", lambda d: d["burst48_ast"]["requests"][0].pop("strict_rsn0_pass")),
            ("non_bool_ast_ok", lambda d: d["burst48_ast"]["requests"][0].__setitem__("ast_ok", 1)),
        ):
            with self.subTest(c12_bad_field=label):
                mut = json.loads(json.dumps(base_m))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"#799 c12 mutation {label} must fail closed")

        # 3. One positive has_think_tag=True row: strict_rsn0_pass=True MUST fail; consistent think_tag_count=1
        #    MUST render actual observed '1 <think> leaks' (never fixed '0 <think> leaks')!
        dsv_path = REPO_ROOT / "results/dsv41-ep6-ast-verified-goodput-turind8.json"
        if dsv_path.is_file():
            base_d = json.loads(dsv_path.read_text(encoding="utf-8"))
            bad_think_strict = json.loads(json.dumps(base_d))
            bad_think_strict["burst32_ast"]["requests"][0]["has_think_tag"] = True
            bad_think_strict["burst32_ast"]["think_tag_count"] = 1
            # strict_rsn0_pass left True on row 0 despite has_think_tag=True -> MUST fail closed!
            _, _, fm_ts, _ = audit.check_arithmetic(bad_think_strict)
            self.assertTrue(any("strict_rsn0_pass" in f.location for f in fm_ts))

        pos_think = json.loads(json.dumps(base_m))
        pos_think.pop("thinking_off_disclosure", None)
        pos_think["burst48_ast"]["requests"][0]["has_think_tag"] = True
        pos_think["burst48_ast"]["think_tag_count"] = 1
        with tempfile.TemporaryDirectory() as td:
            pt_file = Path(td) / "muse-think-leak.json"
            pt_file.write_text(json.dumps(pos_think), encoding="utf-8")
            rep_t = audit.run_audit([(pt_file, "results/muse-think-leak.json")], "c12-think-leak")
            self.assertTrue(rep_t["summary"]["all_clean"], f"Consistent 1-leak fixture should audit cleanly: {rep_t['files']}")
            md_t = audit.render_summary_markdown(rep_t)
            self.assertIn("think_tags=1", md_t)
            self.assertIn("1 <think> leaks", md_t)
            self.assertNotIn("0 <think> leaks", md_t)

        # 4. Absent reasoning_empty_count / think_tag_count / journal_fault_delta -> preserve 'unknown' (never 0)!
        absent_tel = json.loads(json.dumps(base_m))
        absent_tel.pop("thinking_off_disclosure", None)
        absent_tel["hygiene"].pop("journal_fault_delta", None)
        for bk in ("burst48_ast", "burst96_ast"):
            absent_tel[bk].pop("reasoning_empty_count", None)
            absent_tel[bk].pop("think_tag_count", None)
        with tempfile.TemporaryDirectory() as td:
            ab_file = Path(td) / "muse-absent-tel.json"
            ab_file.write_text(json.dumps(absent_tel), encoding="utf-8")
            rep_ab = audit.run_audit([(ab_file, "results/muse-absent-tel.json")], "c12-absent-tel")
            self.assertTrue(rep_ab["summary"]["all_clean"], f"Absent optional telemetry should preserve unknown cleanly: {rep_ab['files']}")
            md_ab = audit.render_summary_markdown(rep_ab)
            self.assertIn("rsn0=unknown/144", md_ab)
            self.assertIn("think_tags=unknown", md_ab)
            self.assertIn("faults=unknown", md_ab)
            self.assertIn("unknown <think> leaks", md_ab)
            self.assertNotIn("0 <think> leaks", md_ab)

        # 5. #799 c13: zero-reasoning row failing strict gate via 1 <think> leak MUST NOT be labeled "non-zero reasoning_content"!
        if dsv_path.is_file():
            zero_rsn_leak = json.loads(dsv_path.read_text(encoding="utf-8"))
            zero_rsn_leak.pop("thinking_off_disclosure", None)
            zero_rsn_leak["burst32_ast"]["requests"][0]["has_think_tag"] = True
            zero_rsn_leak["burst32_ast"]["requests"][0]["strict_rsn0_pass"] = False
            zero_rsn_leak["burst32_ast"]["think_tag_count"] = 1
            zero_rsn_leak["burst32_ast"]["strict_rsn0_pass_count"] = 31
            with tempfile.TemporaryDirectory() as td:
                zl_file = Path(td) / "dsv41-zero-rsn-leak.json"
                zl_file.write_text(json.dumps(zero_rsn_leak), encoding="utf-8")
                rep_zl = audit.run_audit([(zl_file, "results/dsv41-zero-rsn-leak.json")], "c13-zero-rsn-leak")
                self.assertTrue(rep_zl["summary"]["all_clean"], f"Zero-rsn 1-leak fixture must audit cleanly: {rep_zl['files']}")
                md_zl = audit.render_summary_markdown(rep_zl)
                self.assertIn("strict composite gate failure with zero reasoning_content", md_zl)
                self.assertIn("1 <think> leaks", md_zl)
                self.assertNotIn("non-zero reasoning_content", md_zl)

    def test_wave_gc_w75m5m_e2e_self_test_live_schema_and_tampers(self) -> None:
        """Wave GC: lock bench_minicpmo_w75m5m_e2e.py (Suites A/B/C/D, live & self-test) <-> v211_receipt_audit.py."""
        import importlib.util

        bench_path = REPO_ROOT / "arcane" / "benchmarks" / "bench_minicpmo_w75m5m_e2e.py"
        if not bench_path.is_file():
            self.skipTest("bench_minicpmo_w75m5m_e2e.py not present")
        spec = importlib.util.spec_from_file_location("bench_minicpmo_w75m5m_e2e_mod", bench_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 1. Run real offline self-test producer -> audit cleanly on first try!
        self_rep = mod.run_self_test()
        self.assertEqual(audit.classify_receipt("results/w75m5m-e2e-card0.json"), "MiniCPM-o Stage 5G-5M & Vision")
        with tempfile.TemporaryDirectory() as td:
            p_st = Path(td) / "w75m5m-selftest.json"
            p_st.write_text(mod.dumps_strict_json(self_rep), encoding="utf-8")
            rep_st = audit.run_audit([(p_st, "results/w75m5m-selftest.json")], "wave-gc-w75m5m-st")
            self.assertTrue(rep_st["summary"]["all_clean"], f"W75M5M self-test must pass cleanly: {rep_st['files']}")
            self.assertEqual(rep_st["summary"]["path_leak_total_hits"], 0)
            self.assertEqual(rep_st["summary"]["arithmetic_unverified_files"], 0)
            self.assertGreaterEqual(rep_st["summary"]["arithmetic_checks"], 300)
            self.assertGreaterEqual(rep_st["summary"]["vision_checks"], 50)
            md_st = audit.render_summary_markdown(rep_st)
            for tok in (
                "`results/w75m5m-selftest.json`",
                "Wave 7 W75M5M E2E (self_test_offline)",
                "Suite A #797=PASS",
                "Suite B #795=PASS (18 non-mixed cohorts",
                "Suite C W75M5M=PASS",
                "Suite D #796=PASS (5/5 WS checks)",
                "#790/#795 strictly non-mixed cohorts",
            ):
                self.assertIn(tok, md_st, f"W75M5M summary missing {tok!r}")
            for line in md_st.splitlines():
                if line.startswith("| `results/w75m5m-selftest.json` |"):
                    self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

        # 2. Construct live-mode W75M5M receipt (per-slice slice_hits/slice_misses/slice_total/slice_cache_ms + live Suite D)
        live_rep = json.loads(json.dumps(self_rep))
        live_rep["mode"] = "live"
        live_rep["requested_suites"] = ["A", "B", "C", "D"]
        live_rep["evidence_classes"] = {
            "suite_a_pipe_and_shm": True,
            "suite_b_http_stage_telemetry": True,
            "suite_c_native_exact_cache": True,
            "suite_d_realtime_cancel_and_reset": True,
        }
        live_rep["full_qualification_complete"] = True
        live_rep["suites"]["A"]["uses_synthetic_mock"] = False
        live_rep["suites"]["A"]["shm_qualified"] = True
        live_rep["suites"]["B"]["uses_synthetic_mock"] = False
        live_rep["suites"]["C"] = {
            "suite": "C_w75m5m_video_3policy_matrix",
            "mode": "live_engine",
            "uses_synthetic_mock": False,
            "cache_granularity": "per_slice_temporal",
            "parity_basis": "rows_chunks_token_ids",
            "per_slice_cache_verified": True,
            "native_slice_cache_supported": True,
            "native_slice_cache_verified": True,
            "exact_cache_measured_hits": 12,
            "exact_cache_measured_misses": 6,
            "exact_cache_parity_ok": True,
            "unsupported_reason": None,
            "ok": True,
            "resolution": "1920x1080",
            "n_frames": 2,
            "mixed_scope_conflation_rejected": True,
            "cohorts": [
                {
                    "cohort_id": "video_1080p_8f:full:fresh_full_detail",
                    "policy": "full",
                    "scope": "fresh_full_detail",
                    "opt_in_non_default": False,
                    "lossless_full_detail": True,
                    "summary": {
                        "n_frames": 2,
                        "total_cache_hits": 0,
                        "total_cache_misses": 2,
                        "steady_state_hit_rate": 0.0,
                        "memcmp_parity_vs_full_all_frames": True,
                        "mean_frame_ms": 110.0,
                    },
                    "records": [
                        {"frame_index": 0, "policy": "full", "scope": "fresh_full_detail", "cached": False, "wall_ms": 100.0},
                        {"frame_index": 1, "policy": "full", "scope": "fresh_full_detail", "cached": False, "wall_ms": 120.0},
                    ],
                },
                {
                    "cohort_id": "video_1080p_8f:exact_slice_cache:cached",
                    "policy": "exact_slice_cache",
                    "scope": "cached",
                    "opt_in_non_default": True,
                    "lossless_full_detail": True,
                    "cache_granularity": "per_slice_temporal",
                    "summary": {
                        "n_frames": 2,
                        "total_cache_hits": 12,
                        "total_cache_misses": 6,
                        "steady_state_hit_rate": 0.6667,
                        "memcmp_parity_vs_full_all_frames": None,
                        "rows_chunks_token_parity_vs_full": True,
                        "mean_frame_ms": 60.0,
                    },
                    "records": [
                        {
                            "frame_index": 0, "policy": "exact_slice_cache", "scope": "cached",
                            "cached": False, "slice_hits": 5, "slice_misses": 4, "slice_total": 9,
                            "slice_cache_ms": 0.18, "parity_vs_full": True, "wall_ms": 70.0,
                        },
                        {
                            "frame_index": 1, "policy": "exact_slice_cache", "scope": "cached",
                            "cached": False, "slice_hits": 7, "slice_misses": 2, "slice_total": 9,
                            "slice_cache_ms": 0.16, "parity_vs_full": True, "wall_ms": 50.0,
                        },
                    ],
                },
                {
                    "cohort_id": "video_1080p_8f:adaptive_overview:adaptive",
                    "policy": "adaptive_overview",
                    "scope": "adaptive",
                    "opt_in_non_default": True,
                    "lossless_full_detail": False,
                    "summary": {
                        "n_frames": 2,
                        "total_cache_hits": 0,
                        "total_cache_misses": 2,
                        "steady_state_hit_rate": 0.0,
                        "memcmp_parity_vs_full_all_frames": None,
                        "mean_frame_ms": 35.0,
                    },
                    "records": [
                        {"frame_index": 0, "policy": "adaptive_overview", "scope": "adaptive", "cached": False, "wall_ms": 40.0},
                        {"frame_index": 1, "policy": "adaptive_overview", "scope": "adaptive", "cached": False, "wall_ms": 30.0},
                    ],
                },
            ],
        }
        live_rep["suites"]["D"] = {
            "suite": "D_796_realtime_ws_adapter",
            "mode": "live_remote",
            "uses_synthetic_mock": False,
            "cancel_verified": True,
            "reset_isolation_verified": True,
            "prompt_id_proof_verified": True,
            "ok": True,
            "checks": {
                "ordered_frames_and_real_adapter_prefill": {"ok": True, "consumed_registered_ids_ok": True},
                "response_cancellation_and_recovery": {"ok": True},
                "session_reset_epoch_isolation": {"ok": True, "negative_leakage_ok": True},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p_lv = Path(td) / "w75m5m-live-card0.json"
            p_lv.write_text(json.dumps(live_rep), encoding="utf-8")
            rep_lv = audit.run_audit([(p_lv, "results/w75m5m-live-card0.json")], "wave-gc-w75m5m-live")
            self.assertTrue(rep_lv["summary"]["all_clean"], f"Live W75M5M fixture must pass cleanly: {rep_lv['files']}")
            md_lv = audit.render_summary_markdown(rep_lv)
            self.assertIn("Wave 7 W75M5M E2E (live)", md_lv)
            self.assertIn("full_qualification_complete=True", md_lv)
            self.assertIn("gran=per_slice_temporal", md_lv)

        # 3. 13 tamper fixtures covering Suites A, B, C, D and live qualification gates (all MUST fail closed!)
        for label, mutate in (
            ("top_ok_mismatch", lambda d: d.__setitem__("ok", False)),
            ("fake_full_qual_on_mock", lambda d: d["suites"]["C"].__setitem__("uses_synthetic_mock", True)),
            ("suite_a_wrong_1080p_rows", lambda d: d["suites"]["A"]["transports"]["pipe_I"]["distinct_caps"]["cap9"].__setitem__("observed_rows", 500)),
            ("suite_a_unrejected_collision", lambda d: d["suites"]["A"]["transports"]["pipe_I"]["forward_9_to_1"].__setitem__("rejected", False)),
            ("suite_b_fps_mismatch", lambda d: d["suites"]["B"]["cohorts"][0]["records"][0].__setitem__("raw_frame_e2e_fed_fps", 999999.0)),
            ("suite_b_stage_inversion", lambda d: d["suites"]["B"]["cohorts"][0]["records"][0].__setitem__("arrival_to_done_ms", 0.001)),
            ("suite_b_ocr_recall_mismatch", lambda d: d["suites"]["B"]["cohorts"][0]["records"][0]["content_scores"].__setitem__("ws_ci_recall", 0.99)),
            ("suite_b_scope_conflation", lambda d: d["suites"]["B"]["cohorts"][0]["records"][0].__setitem__("scope", "fresh_full_detail")),
            ("suite_c_slice_total_mismatch", lambda d: d["suites"]["C"]["cohorts"][1]["records"][0].__setitem__("slice_total", 10)),
            ("suite_c_hits_summary_mismatch", lambda d: d["suites"]["C"]["cohorts"][1]["summary"].__setitem__("total_cache_hits", 99)),
            ("suite_c_false_native_verified", lambda d: d["suites"]["C"]["cohorts"][1]["records"][0].__setitem__("parity_vs_full", False)),
            ("suite_c_adaptive_marked_lossless", lambda d: d["suites"]["C"]["cohorts"][2].__setitem__("lossless_full_detail", True)),
            ("suite_d_cancel_mismatch", lambda d: d["suites"]["D"]["checks"]["response_cancellation_and_recovery"].__setitem__("ok", False)),
            ("suite_d_prompt_id_proof_missing", lambda d: d["suites"]["D"].pop("prompt_id_proof_verified", None)),
            ("suite_d_prompt_id_proof_false", lambda d: d["suites"]["D"].__setitem__("prompt_id_proof_verified", False)),
            ("suite_d_consumed_ids_false", lambda d: d["suites"]["D"]["checks"]["ordered_frames_and_real_adapter_prefill"].__setitem__("consumed_registered_ids_ok", False)),
            ("suite_d_negative_leakage_false", lambda d: d["suites"]["D"]["checks"]["session_reset_epoch_isolation"].__setitem__("negative_leakage_ok", False)),
        ):
            with self.subTest(w75m5m_mutation=label):
                mut = json.loads(json.dumps(live_rep))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"W75M5M mutation {label} must fail closed")

    def test_wave_gd_w75m5kl_abba_duplex_slab_audit_and_tampers(self) -> None:
        """Wave GD: W75M5K/W75M5L classification, results.abba.modes, duplex SNAP/REWIND, and picture_slab/packing checks."""
        self.assertEqual(audit.classify_receipt("results/w75m5l-slab-snap-steve-b70s.json"), "MiniCPM-o Stage 5G-5M & Vision")
        self.assertEqual(audit.classify_receipt("results/minicpmo55-w75m5l-slab-snap-steve-b70s.json"), "MiniCPM-o Stage 5G-5M & Vision")

        p_5k = REPO_ROOT / "results/minicpmo55-w75m5k-thinker-prefill-steve-b70s.json"
        if p_5k.is_file():
            r_5k = audit.audit_receipt_file(p_5k, "results/minicpmo55-w75m5k-thinker-prefill-steve-b70s.json")
            self.assertEqual(r_5k.error_count, 0, f"W75M5K must pass cleanly: {r_5k.all_findings}")
            self.assertGreaterEqual(r_5k.arithmetic_checks, 60)

        w75m5l_doc = {
            "wave": "b70-w75m5l-slab-snap",
            "passed": True,
            "results": {
                "abba": {
                    "modes": {
                        "balanced": {
                            "summary": {
                                "minicpmo_1080p": {
                                    "base_encode_cold_ms": 159.0,
                                    "new_encode_cold_ms": 158.0,
                                    "cold_speedup_x": 1.0063,
                                    "base_image_encode_fps": 6.2893,
                                    "new_image_encode_fps": 6.3291,
                                    "base_arrival_to_fed_ms": 404.4,
                                    "new_arrival_to_fed_ms": 380.0,
                                    "fed_speedup_x": 1.0642,
                                    "base_raw_frame_e2e_fps": 2.4728,
                                    "new_raw_frame_e2e_fps": 2.6316,
                                    "base_cold_image_ttft_wall_ms": 404.5,
                                    "new_cold_image_ttft_wall_ms": 380.1,
                                    "base_ttft_fps": 2.4722,
                                    "new_ttft_fps": 2.6309,
                                    "bit_exact_all_4_legs": True,
                                    "base_generated_ids_sha256": "aaa111",
                                    "new_generated_ids_sha256": "aaa111",
                                }
                            }
                        }
                    }
                },
                "anchors": {
                    "duplex_snap_rewind": {
                        "passed": True,
                        "runs": {
                            "new_balanced": {
                                "mode": "balanced",
                                "snap": "@@SNAP 0 88 65863680",
                                "snap_pos": 88,
                                "snap_bytes": 65863680,
                                "snap_ms": 0.42,
                                "rw1_ms": 0.38,
                                "rw2_ms": 0.35,
                                "pre_tokens": [10, 20, 30],
                                "post1_tokens": [10, 20, 30],
                                "post2_tokens": [10, 20, 30],
                                "exact": True,
                            }
                        },
                        "summary": {
                            "base_snap_ms": 21.99,
                            "new_snap_ms": 0.42,
                            "snap_speedup_x": 52.36,
                            "base_rw1_ms": 9.055,
                            "new_rw1_ms": 0.38,
                            "rw1_speedup_x": 23.83,
                        },
                    }
                },
                "picture_slab": {
                    "passed": True,
                    "scratch_alias_count": 0,
                    "base_ms": 4.2,
                    "new_ms": 0.35,
                    "speedup_x": 12.0,
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            pl = Path(td) / "w75m5l-slab-snap-steve-b70s.json"
            pl.write_text(json.dumps(w75m5l_doc), encoding="utf-8")
            rep_l = audit.run_audit([(pl, "results/w75m5l-slab-snap-steve-b70s.json")], "wave-gd-w75m5l")
            self.assertTrue(rep_l["summary"]["all_clean"], f"Clean W75M5L fixture must pass: {rep_l['files']}")
            self.assertGreaterEqual(rep_l["summary"]["arithmetic_checks"], 15)

        for label, mutate in (
            ("abba_fps_mismatch", lambda d: d["results"]["abba"]["modes"]["balanced"]["summary"]["minicpmo_1080p"].__setitem__("new_raw_frame_e2e_fps", 9.9)),
            ("abba_cold_speedup_mismatch", lambda d: d["results"]["abba"]["modes"]["balanced"]["summary"]["minicpmo_1080p"].__setitem__("cold_speedup_x", 2.5)),
            ("abba_sha_mismatch_bit_exact", lambda d: d["results"]["abba"]["modes"]["balanced"]["summary"]["minicpmo_1080p"].__setitem__("new_generated_ids_sha256", "bbb222")),
            ("duplex_snap_bytes_mismatch", lambda d: d["results"]["anchors"]["duplex_snap_rewind"]["runs"]["new_balanced"].__setitem__("snap_bytes", 1234)),
            ("duplex_tokens_mismatch", lambda d: d["results"]["anchors"]["duplex_snap_rewind"]["runs"]["new_balanced"].__setitem__("post1_tokens", [10, 99, 30])),
            ("duplex_snap_speedup_mismatch", lambda d: d["results"]["anchors"]["duplex_snap_rewind"]["summary"].__setitem__("snap_speedup_x", 10.0)),
            ("slab_scratch_alias_nonzero", lambda d: d["results"]["picture_slab"].__setitem__("scratch_alias_count", 1)),
            ("slab_speedup_mismatch", lambda d: d["results"]["picture_slab"].__setitem__("speedup_x", 2.0)),
        ):
            with self.subTest(w75m5l_mutation=label):
                mut = json.loads(json.dumps(w75m5l_doc))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"W75M5L mutation {label} must fail closed")

    def test_wave_ge_inkling_warm_snap_047e5d5_audit_tampers_and_799_c14_w75m5m_hardening(self) -> None:
        """Wave GE: wire TurinD8 047e5d5ee9 warm-snap receipt & tampers, and seal #799 c14 W75M5M audit hardening."""
        # 1. Live TurinD8 047e5d5ee9 receipt (32K 30.12x / 64K 46.01x, INK_SNAP_MAX_MB=2560, 32k_T3 dual-call)
        p_warm = REPO_ROOT / "results/inkling-2-mini-card4-warm-snap-805-turind8.json"
        if p_warm.is_file():
            rep_w = audit.run_audit([(p_warm, "results/inkling-2-mini-card4-warm-snap-805-turind8.json")], "wave-ge-ink-warm")
            self.assertTrue(rep_w["summary"]["all_clean"], f"Live 047e5d5ee9 receipt must audit cleanly: {rep_w['files']}")
            self.assertGreaterEqual(rep_w["summary"]["arithmetic_checks"], 40)
            md_w = audit.render_summary_markdown(rep_w)
            for tok in (
                "`results/inkling-2-mini-card4-warm-snap-805-turind8.json`",
                "1x Card-4 Long-Context #805 Coding Ladder (32K/64K, HC=2560, INK_SNAP_MAX_MB=2560)",
                "5/6 #805 PASS (rsn=0)",
                "30.12x, 99.17% cached, 192.00 tok/s, AST 24/24",
                "46.01x, 99.59% cached, 167.69 tok/s, AST 24/24",
                "report_defect FAIL (dual-call: tcalls[0]={} phantom empty, tcalls[1] exact 5-arg match)",
                "report_defect CONTRACT_PASS",
                "120K skipped for host RAM safety",
                "SIGTERM=1.065s, faults=0",
            ):
                self.assertIn(tok, md_w, f"047e5d5ee9 summary missing {tok!r}\n{md_w}")
            hl_rows = [
                line for line in md_w.splitlines()
                if line.startswith("| `results/inkling-2-mini-card4-warm-snap-805-turind8.json` |")
                and "1x Card-4 Long-Context #805 Coding Ladder" in line
            ]
            self.assertEqual(len(hl_rows), 1)
            self.assertEqual(hl_rows[0].count("|"), 5, f"Broken Markdown table pipe: {hl_rows[0]}")

            warm_base = json.loads(p_warm.read_text(encoding="utf-8"))
            for label, mutate in (
                ("bad_ink_snap_max_mb", lambda d: d["server_meta"].__setitem__("ink_snap_max_mb", 0)),
                ("bad_phantom_empty_nonempty_dict", lambda d: d["rungs"]["32k"]["t3"].__setitem__("first_tool_call_args_phantom_empty", {"x": 1})),
                ("bad_phantom_raw_mismatch", lambda d: d["rungs"]["32k"]["t3"]["raw_tool_calls_snippet"][0].__setitem__("raw_arguments", "{\"x\":1}")),
                ("bad_second_call_exact_mismatch", lambda d: d["rungs"]["32k"]["t3"]["second_tool_call_args_exact_match"].__setitem__("severity", "P0")),
                ("bad_prior_cold_zero_ms", lambda d: d["prior_d5f7063d7_cold_comparison"].__setitem__("64k_t2_ttft_ms_default_1024mb", 0)),
                ("bad_64k_t2_speedup", lambda d: d["rungs"]["64k"].__setitem__("t2_ttft_speedup_vs_t1", 99.0)),
            ):
                with self.subTest(warm_mutation=label):
                    mut = json.loads(json.dumps(warm_base))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"047e5d5ee9 mutation {label} must fail closed")

        # 2. #799 c14 exact adversarial false-full-qualification W75M5M counterexample MUST fail closed!
        fake_fqc = {
            "schema": "arcane-minicpmo-w75m5m-e2e/v1",
            "mode": "live",
            "ok": True,
            "full_qualification_complete": True,
            "evidence_classes": {"irrelevant": True},
            "suites": {
                "A": {"ok": True, "transports": {"irrelevant": {}}},
                "B": {"ok": True, "cohorts": [{"cohort_id": "x", "records": [{}]}]},
                "C": {"ok": True, "cohorts": [{"policy": "unknown", "records": [{"policy": "unknown"}], "summary": {}}]},
                "D": {"ok": True, "checks": {"irrelevant": {"ok": True}}},
            },
        }
        _, _, fm_fqc, _ = audit.check_arithmetic(fake_fqc)
        self.assertGreaterEqual(
            len(fm_fqc), 6,
            f"#799 c14 false-full-qualification counterexample must fail closed on every suite (got {len(fm_fqc)}): {fm_fqc}",
        )

        # 3. #799 c14 targeted W75M5M edge tampers: missing slice_misses, missing full.total_cache_hits, unknown policy
        partial_slice = {
            "schema": "arcane-minicpmo-w75m5m-e2e/v1",
            "mode": "live",
            "ok": True,
            "suites": {
                "C": {
                    "mode": "live_engine",
                    "uses_synthetic_mock": False,
                    "native_slice_cache_supported": True,
                    "native_slice_cache_verified": True,
                    "exact_cache_measured_hits": 5,
                    "exact_cache_measured_misses": 0,
                    "exact_cache_parity_ok": True,
                    "ok": True,
                    "cohorts": [
                        {
                            "policy": "full", "scope": "fresh_full_detail",
                            "opt_in_non_default": False, "lossless_full_detail": True,
                            "summary": {"n_frames": 1, "mean_frame_ms": 100.0},  # missing total_cache_hits!
                            "records": [{"policy": "full", "scope": "fresh_full_detail", "cached": False, "wall_ms": 100.0}],
                        },
                        {
                            "policy": "exact_slice_cache", "scope": "cached",
                            "opt_in_non_default": True, "lossless_full_detail": True,
                            "summary": {"n_frames": 1, "total_cache_hits": 5, "total_cache_misses": 0, "mean_frame_ms": 50.0},
                            "records": [{"policy": "exact_slice_cache", "scope": "cached", "slice_hits": 5, "parity_vs_full": True, "wall_ms": 50.0}],  # missing slice_misses!
                        },
                        {
                            "policy": "adaptive_overview", "scope": "adaptive",
                            "opt_in_non_default": True, "lossless_full_detail": False,
                            "summary": {"n_frames": 1, "total_cache_hits": 0, "total_cache_misses": 1, "mean_frame_ms": 30.0},
                            "records": [{"policy": "adaptive_overview", "scope": "adaptive", "cached": False, "wall_ms": 30.0}],
                        },
                    ],
                },
            },
        }
        _, _, fm_ps, _ = audit.check_arithmetic(partial_slice)
        msgs_ps = " | ".join(f.message for f in fm_ps)
        self.assertIn("slice_misses", msgs_ps)
        self.assertIn("full.total_cache_hits==0", msgs_ps)

        # 4. #799 c14 renderer cap separation: fresh_full_detail cap1/cap4/cap9 with markedly different FPS MUST NOT merge into cap9!
        cap_sep_doc = {
            "schema": "arcane-minicpmo-w75m5m-e2e/v1",
            "mode": "live",
            "ok": True,
            "suites": {
                "B": {
                    "ok": True,
                    "uses_synthetic_mock": False,
                    "cohorts": [
                        {
                            "cohort_id": "pipe_I:cap9:fresh_full_detail",
                            "scope": "fresh_full_detail", "transport": "pipe_I", "cap": 9,
                            "summary": {"raw_frame_e2e_fed_fps": 10.0, "committed_turn_done_fps": 8.0},
                            "records": [{"scope": "fresh_full_detail", "transport": "pipe_I", "cap": 9, "rows": 578, "arrival_to_fed_ms": 100.0, "raw_frame_e2e_fed_fps": 10.0, "arrival_to_done_ms": 125.0, "committed_turn_done_fps": 8.0}],
                        },
                        {
                            "cohort_id": "pipe_I:cap4:fresh_full_detail",
                            "scope": "fresh_full_detail", "transport": "pipe_I", "cap": 4,
                            "summary": {"raw_frame_e2e_fed_fps": 25.0, "committed_turn_done_fps": 20.0},
                            "records": [{"scope": "fresh_full_detail", "transport": "pipe_I", "cap": 4, "rows": 246, "arrival_to_fed_ms": 40.0, "raw_frame_e2e_fed_fps": 25.0, "arrival_to_done_ms": 50.0, "committed_turn_done_fps": 20.0}],
                        },
                        {
                            "cohort_id": "pipe_I:cap1:fresh_full_detail",
                            "scope": "fresh_full_detail", "transport": "pipe_I", "cap": 1,
                            "summary": {"raw_frame_e2e_fed_fps": 80.0, "committed_turn_done_fps": 60.0},
                            "records": [{"scope": "fresh_full_detail", "transport": "pipe_I", "cap": 1, "rows": 66, "arrival_to_fed_ms": 12.5, "raw_frame_e2e_fed_fps": 80.0, "arrival_to_done_ms": 16.67, "committed_turn_done_fps": 60.0}],
                        },
                    ],
                },
            },
        }
        hl_caps = audit.extract_wave8_highlights("results/w75m5m-cap-sep.json", cap_sep_doc, [])
        self.assertEqual(len(hl_caps), 1)
        summ_caps = hl_caps[0]["summary"]
        self.assertIn("fresh_full_detail cap9 raw_e2e=10.00-10.00 FPS / committed=8.00-8.00 FPS", summ_caps)
        self.assertIn("fresh_full_detail cap4 raw_e2e=25.00-25.00 FPS / committed=20.00-20.00 FPS", summ_caps)
        self.assertIn("fresh_full_detail cap1 raw_e2e=80.00-80.00 FPS / committed=60.00-60.00 FPS", summ_caps)
        self.assertNotIn("cap9 raw_e2e=10.00-80.00", summ_caps)

    def test_wave_gg_lfm25_805_warm_and_dspark_audit_w75m5l_live_and_799_c15(self) -> None:
        """Wave GG: wire LFM2.5 #805 DSpark & plain warm-cache receipts, verify live W75M5L 3efac4f3f9, and seal #799 c15."""
        # 1. Live TurinD8 52844b055d LFM2.5-24B + DSpark Card-4 32K/64K #805 receipt
        p_lfm = REPO_ROOT / "results/lfm25-24b-card4-longctx-805-turind8.json"
        if p_lfm.is_file():
            rep_l = audit.run_audit([(p_lfm, "results/lfm25-24b-card4-longctx-805-turind8.json")], "wave-gg-lfm25")
            self.assertTrue(rep_l["summary"]["all_clean"], f"Live LFM2.5 receipt must audit cleanly: {rep_l['files']}")
            self.assertGreaterEqual(rep_l["summary"]["arithmetic_checks"], 60)
            md_l = audit.render_summary_markdown(rep_l)
            for tok in (
                "### LFM2.5-24B-A2B (Card-4 Long-Context #805 & Planar/DPAS)",
                "`results/lfm25-24b-card4-longctx-805-turind8.json`",
                "1x Card-4 Long-Context #805 Coding Ladder (32K/64K, HC=off (req=2048))",
                "4/6 #805 PASS (rsn=0)",
                "report_defect FAIL (length=1024, tool_call_index loop, tool_calls=[])",
                "report_defect FAIL (plain-text response, finish_reason=stop, tool_calls=[])",
                "host_cache=off with DSpark (arcane/src/models/lfm3_graph.hpp:875-880, arcane/src/models/lfm3_graph.hpp:997-1001; req=2048 MiB, cached=0%)",
                "SIGTERM=0.864s, faults=0",
            ):
                self.assertIn(tok, md_l, f"LFM2.5 summary missing {tok!r}\n{md_l}")
            self.assertNotIn("None FAIL", md_l)
            self.assertNotIn("kv=f16 snapshots exceeded cap", md_l)
            hl_rows = [
                ln for ln in md_l.splitlines()
                if ln.startswith("| `results/lfm25-24b-card4-longctx-805-turind8.json` |")
                and "1x Card-4 Long-Context #805 Coding Ladder" in ln
            ]
            self.assertEqual(len(hl_rows), 1)
            self.assertEqual(hl_rows[0].count("|"), 5, f"Broken Markdown pipe: {hl_rows[0]}")

            lfm_base = json.loads(p_lfm.read_text(encoding="utf-8"))
            for label, mutate in (
                ("hc_off_nonzero_cached", lambda d: d["rungs"]["32k"]["t2"].__setitem__("cached_tokens", 100)),
                ("t3_requested_contract_pass_lie", lambda d: d["rungs"]["64k"]["t3"].__setitem__("pass", True)),
                ("hc_off_req_mb_mismatch", lambda d: d["host_cache_off_disclosure"].__setitem__("requested_b70_host_cache_mb", 1024)),
                ("hc_off_warm_sum_lie", lambda d: d["host_cache_off_disclosure"].__setitem__("cached_tokens_all_warm_turns", 50)),
                ("lfm_speedup_lie", lambda d: d["rungs"]["64k"].__setitem__("t2_ttft_speedup_vs_t1", 9.99)),
            ):
                with self.subTest(lfm25_mutation=label):
                    mut = json.loads(json.dumps(lfm_base))
                    mutate(mut)
                    _, _, fm, _ = audit.check_arithmetic(mut)
                    self.assertGreater(len(fm), 0, f"LFM2.5 mutation {label} must fail closed")

            # 2. Pre-wire upcoming plain --no-drafter warm-cache pairing (lfm25-24b-card4-plain-warmcache-805-turind8.json)
            plain_doc = json.loads(json.dumps(lfm_base))
            plain_doc.pop("host_cache_off_disclosure", None)
            plain_doc["server_meta"]["effective_host_cache"] = "on"
            plain_doc["server_meta"]["host_cache_mb"] = 2048
            plain_doc["rungs"]["32k"]["t2"]["cached_tokens"] = 28200
            plain_doc["rungs"]["32k"]["t2"]["cached_pct"] = 99.21
            plain_doc["rungs"]["32k"]["t2"]["ttft_ms"] = 850.0
            plain_doc["rungs"]["32k"]["t2"]["total_ms"] = 3455.63
            plain_doc["rungs"]["32k"]["t2"]["e2e_prefill_tok_s"] = round(28424 / 0.85, 2)
            plain_doc["rungs"]["32k"]["t2_ttft_speedup_vs_t1"] = round(37094.92 / 850.0, 2)
            with tempfile.TemporaryDirectory() as td:
                pp = Path(td) / "lfm25-24b-card4-plain-warmcache-805-turind8.json"
                pp.write_text(json.dumps(plain_doc), encoding="utf-8")
                rep_p = audit.run_audit([(pp, "results/lfm25-24b-card4-plain-warmcache-805-turind8.json")], "wave-gg-lfm25-plain")
                self.assertTrue(rep_p["summary"]["all_clean"], f"Plain warmcache LFM2.5 fixture must pass: {rep_p['files']}")
                md_p = audit.render_summary_markdown(rep_p)
                self.assertIn("1x Card-4 Long-Context #805 Coding Ladder (32K/64K, HC=2048)", md_p)
                self.assertIn("43.64x, 99.21% cached", md_p)

        # 3. Live steve-b70s 3efac4f3f9 W75M5L receipt reconciles cleanly!
        p_w75l = REPO_ROOT / "results/minicpmo55-w75m5l-picture-slab-vram-snap-steve-b70s.json"
        if p_w75l.is_file():
            rep_5l = audit.run_audit([(p_w75l, "results/minicpmo55-w75m5l-picture-slab-vram-snap-steve-b70s.json")], "wave-gg-w75m5l")
            self.assertTrue(rep_5l["summary"]["all_clean"], f"Live W75M5L 3efac4f3f9 receipt must audit cleanly: {rep_5l['files']}")
            self.assertGreaterEqual(rep_5l["summary"]["arithmetic_checks"], 220)
            self.assertGreaterEqual(rep_5l["summary"]["vision_checks"], 180)
            self.assertEqual(rep_5l["summary"]["path_leak_total_hits"], 0)

        # 4. #799 c15: Suite C exact_slice_cache omitting BOTH slice_hits and slice_misses (and cached/cache_hits)
        #    MUST fail closed even when summary total_cache_hits agrees with top-level exact_cache_measured_hits!
        no_raw_counters = {
            "schema": "arcane-minicpmo-w75m5m-e2e/v1",
            "mode": "live",
            "ok": True,
            "suites": {
                "C": {
                    "mode": "live_engine",
                    "uses_synthetic_mock": False,
                    "native_slice_cache_supported": True,
                    "native_slice_cache_verified": True,
                    "exact_cache_measured_hits": 5,
                    "exact_cache_measured_misses": 0,
                    "exact_cache_parity_ok": True,
                    "ok": True,
                    "cohorts": [
                        {
                            "policy": "full", "scope": "fresh_full_detail",
                            "opt_in_non_default": False, "lossless_full_detail": True,
                            "summary": {"n_frames": 1, "total_cache_hits": 0, "total_cache_misses": 1, "mean_frame_ms": 100.0},
                            "records": [{"policy": "full", "scope": "fresh_full_detail", "cached": False, "wall_ms": 100.0}],
                        },
                        {
                            "policy": "exact_slice_cache", "scope": "cached",
                            "opt_in_non_default": True, "lossless_full_detail": True,
                            "summary": {"n_frames": 1, "total_cache_hits": 5, "total_cache_misses": 0, "mean_frame_ms": 50.0},
                            "records": [{"policy": "exact_slice_cache", "scope": "cached", "parity_vs_full": True, "wall_ms": 50.0}],  # ZERO raw cache counters!
                        },
                        {
                            "policy": "adaptive_overview", "scope": "adaptive",
                            "opt_in_non_default": True, "lossless_full_detail": False,
                            "summary": {"n_frames": 1, "total_cache_hits": 0, "total_cache_misses": 1, "mean_frame_ms": 30.0},
                            "records": [{"policy": "adaptive_overview", "scope": "adaptive", "cached": False, "wall_ms": 30.0}],
                        },
                    ],
                },
            },
        }
        _, _, fm_c15, _ = audit.check_arithmetic(no_raw_counters)
        msgs_c15 = " | ".join(f.message for f in fm_c15)
        self.assertGreaterEqual(len(fm_c15), 2, f"#799 c15 counterexample must fail closed: {fm_c15}")
        self.assertIn("missing raw per-record cache counters", msgs_c15)
        self.assertIn("explicit raw per-record slice/cache hit+miss counters", msgs_c15)

        # 5. #799 c16: Exact auditor counterexample — raw slice_hits=0, slice_misses=1, slice_total=1,
        #    optional exact.summary.total_cache_hits/misses OMITTED, inflated top exact_cache_measured_hits=5/misses=0!
        #    MUST fail closed because top totals bind directly to recomputed raw counters (never optional summary)!
        c16_omitted_summary = json.loads(json.dumps(no_raw_counters))
        c16_exact = next(c for c in c16_omitted_summary["suites"]["C"]["cohorts"] if c["policy"] == "exact_slice_cache")
        c16_exact["records"] = [{"frame_index": 0, "slice_hits": 0, "slice_misses": 1, "slice_total": 1, "parity_vs_full": True, "wall_ms": 12.0}]
        c16_exact["summary"] = {"n_frames": 1, "mean_frame_ms": 12.0}
        _, _, fm_c16, _ = audit.check_arithmetic(c16_omitted_summary)
        msgs_c16 = " | ".join(f.message for f in fm_c16)
        self.assertGreaterEqual(len(fm_c16), 3, f"#799 c16 counterexample must fail closed: {fm_c16}")
        self.assertIn("!= recomputed raw hits 0", msgs_c16)
        self.assertIn("!= recomputed raw misses 1", msgs_c16)
        self.assertIn("raw hits>0 matching measured totals", msgs_c16)

        # Also reject whole-key cached bools masquerading as per_slice_cache_verified=True!
        c16_whole_key = json.loads(json.dumps(c16_omitted_summary))
        c16_whole_key["suites"]["C"]["exact_cache_measured_hits"] = 1
        c16_whole_key["suites"]["C"]["exact_cache_measured_misses"] = 0
        c16_whole_key["suites"]["C"]["per_slice_cache_verified"] = True
        c16_wk_ex = next(c for c in c16_whole_key["suites"]["C"]["cohorts"] if c["policy"] == "exact_slice_cache")
        c16_wk_ex["records"] = [{"frame_index": 0, "cached": True, "parity_vs_full": True, "wall_ms": 12.0}]
        _, _, fm_wk, _ = audit.check_arithmetic(c16_whole_key)
        msgs_wk = " | ".join(f.message for f in fm_wk)
        self.assertIn("whole-key cached bools cannot substitute for per-slice proof", msgs_wk)

    def test_wave_gh_lfm25_plain_d1f6aaec84_audit_and_tampers(self) -> None:
        """Wave GH: audit live TurinD8 d1f6aaec84 plain LFM2.5 vs DSpark comparison + tamper fixtures."""
        p_pl = REPO_ROOT / "results/lfm25-24b-card4-plain-warmcache-805-turind8.json"
        if not p_pl.is_file():
            self.skipTest("d1f6aaec84 LFM2.5 plain receipt not present")
        rep_pl = audit.run_audit([(p_pl, "results/lfm25-24b-card4-plain-warmcache-805-turind8.json")], "wave-gh-lfm25-plain")
        self.assertTrue(rep_pl["summary"]["all_clean"], f"Live d1f6aaec84 receipt must audit cleanly: {rep_pl['files']}")
        self.assertGreaterEqual(rep_pl["summary"]["arithmetic_checks"], 70)
        md_pl = audit.render_summary_markdown(rep_pl)
        for tok in (
            "### LFM2.5-24B-A2B (Card-4 Long-Context #805 & Planar/DPAS)",
            "`results/lfm25-24b-card4-plain-warmcache-805-turind8.json`",
            "1x Card-4 Long-Context #805 Coding Ladder (32K/64K, HC=1024)",
            "plain vs DSpark k=5: 32K 3.38x TTFT / 3.43x T1 dec, 64K 4.95x TTFT / 10.84x T1 dec",
            "report_defect FAIL (emitted tag-framed tool_call_name/tool_call_argument; dropped by pre-fix _lfm_function_calls)",
            "lfm3_graph.hpp:920,930,1083-1102",
        ):
            self.assertIn(tok, md_pl, f"d1f6aaec84 summary missing {tok!r}\n{md_pl}")
        hl_rows = [
            ln for ln in md_pl.splitlines()
            if ln.startswith("| `results/lfm25-24b-card4-plain-warmcache-805-turind8.json` |")
            and "1x Card-4 Long-Context #805 Coding Ladder" in ln
        ]
        self.assertEqual(len(hl_rows), 1)
        self.assertEqual(hl_rows[0].count("|"), 5, f"Broken Markdown pipe: {hl_rows[0]}")

        pl_base = json.loads(p_pl.read_text(encoding="utf-8"))
        for label, mutate in (
            ("plain_t1_ttft_mismatch", lambda d: d["plain_vs_dspark_comparison"]["32k"].__setitem__("t1_ttft_ms_plain", 9999.0)),
            ("plain_64k_prefill_speedup_lie", lambda d: d["plain_vs_dspark_comparison"]["64k"].__setitem__("plain_vs_dspark_t1_prefill_speedup", 9.99)),
            ("plain_64k_decode_speedup_lie", lambda d: d["plain_vs_dspark_comparison"]["64k"].__setitem__("plain_vs_dspark_t1_decode_speedup", 25.0)),
            ("plain_t2_dec_mismatch", lambda d: d["plain_vs_dspark_comparison"]["32k"].__setitem__("t2_dec_tps_plain", 200.0)),
            ("plain_t3_pass_lie", lambda d: d["rungs"]["32k"]["t3"].__setitem__("pass", True)),
        ):
            with self.subTest(d1f6_mutation=label):
                mut = json.loads(json.dumps(pl_base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"d1f6aaec84 mutation {label} must fail closed")

    def test_wave8d_turind8_env_i_smoke_receipt_and_tampers(self) -> None:
        """Wave 8D + #799 c19: verify TurinD8 49d0c16ead env -i Card-4 smoke receipt, strict fail-closed gates & renderer."""
        p_smk = REPO_ROOT / "results/arcane-v2.11-universal-env-i-smoke-turind8.json"
        if not p_smk.is_file():
            self.skipTest("49d0c16ead TurinD8 env -i smoke receipt not present")
        rep = audit.run_audit([(p_smk, "results/arcane-v2.11-universal-env-i-smoke-turind8.json")], "wave8d-env-i-smoke")
        self.assertTrue(rep["summary"]["all_clean"], f"Wave 8C env -i smoke must audit cleanly: {rep['files']}")
        self.assertGreaterEqual(rep["summary"]["arithmetic_checks"], 24)
        md = audit.render_summary_markdown(rep)
        for tok in (
            "`results/arcane-v2.11-universal-env-i-smoke-turind8.json`",
            "gate=PASS",
            "SHA256 2/2 root + 29/29 internal OK",
            "env -i smoke-test.sh rc=0, 0 oneAPI leaks",
            "9/9 serve/*.py imports",
            "chat HTTP 200 60.61 t/s",
            "SIGTERM=0.414s rc=0, faults=0, orphans=0",
            "dmesg_fault_delta=null",
        ):
            self.assertIn(tok, md, f"Wave 8C summary missing {tok!r}\n{md}")

        base = json.loads(p_smk.read_text(encoding="utf-8"))
        for label, mutate in (
            ("oneapi_leak", lambda d: d["env_i_offline_smoke"].__setitem__("ldd_oneapi_leaks_with_bundled_lib", 1)),
            ("missing_import", lambda d: d["env_i_serve_module_imports"].__setitem__("modules_passed", 8)),
            ("e2e_tps_lie", lambda d: d["live_card4_env_i_smoke"]["chat_completion"].__setitem__("e2e_completion_tok_s", 199.9)),
            ("response_bytes_mismatch", lambda d: d["live_card4_env_i_smoke"]["chat_completion"].__setitem__("response_bytes", 999)),
            ("fault_delta_mismatch", lambda d: d["hygiene"].__setitem__("journal_fault_delta", 1)),
            ("matched_nonzero_faults_799c19", lambda d: (d["live_card4_env_i_smoke"].__setitem__("journal_fault_delta", 1), d["hygiene"].__setitem__("journal_fault_delta", 1))),
            ("matched_nonzero_orphans_799c19", lambda d: (d["live_card4_env_i_smoke"].__setitem__("orphans_after_exit", 1), d["hygiene"].__setitem__("orphans_after_exit", 1))),
            ("health_http_500_799c19", lambda d: d["live_card4_env_i_smoke"].__setitem__("health_http_status", 500)),
            ("health_not_ready_799c19", lambda d: d["live_card4_env_i_smoke"].__setitem__("health_status_field", "degraded")),
            ("chat_http_500_799c19", lambda d: d["live_card4_env_i_smoke"]["chat_completion"].__setitem__("http_status", 500)),
            ("chat_non_empty_false_799c19", lambda d: d["live_card4_env_i_smoke"]["chat_completion"].__setitem__("non_empty_valid", False)),
            ("chat_finish_length_799c19", lambda d: d["live_card4_env_i_smoke"]["chat_completion"].__setitem__("finish_reason", "length")),
            ("omitted_sha_flag_799c19", lambda d: d["sha256_verification"].pop("tarball_matches_expected", None)),
            ("omitted_smoke_rc_799c19", lambda d: d["env_i_offline_smoke"].pop("smoke_test_sh_rc", None)),
            ("zero_module_inventory_799c19", lambda d: (d["env_i_serve_module_imports"].__setitem__("modules", []), d["env_i_serve_module_imports"].__setitem__("modules_checked", 0), d["env_i_serve_module_imports"].__setitem__("modules_passed", 0))),
            ("duplicate_module_inventory_799c19", lambda d: d["env_i_serve_module_imports"]["modules"].__setitem__(8, d["env_i_serve_module_imports"]["modules"][0])),
            ("wrong_root_file_count_799c19", lambda d: d["sha256_verification"].__setitem__("release_root_files_checked", 0)),
            ("omitted_section_799c19", lambda d: d.pop("env_i_offline_smoke", None)),
            ("bad_tarball_sha", lambda d: d["sha256_verification"].__setitem__("tarball_sha256", "not-a-sha")),
            ("unhashable_module_dict_799c20", lambda d: d["env_i_serve_module_imports"]["modules"].__setitem__(0, {})),
            ("pinned_internal_count_1_799c20", lambda d: d["sha256_verification"].__setitem__("internal_files_checked", 1)),
        ):
            with self.subTest(wave8c_mutation=label):
                mut = json.loads(json.dumps(base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"Wave 8C mutation {label} must fail closed")

        # Verify renderer reuses exact audit predicate: pinned-count, invalid hash, arithmetic-only,
        # and unhashable module element ALL emit gate=FAIL/INCOMPLETE (never gate=PASS, never TypeError — #799 c20).
        for rlabel, rmutate, expect_sha_fail in (
            ("health_and_sha_flag", lambda d: (d["live_card4_env_i_smoke"].__setitem__("health_http_status", 500), d["sha256_verification"].__setitem__("release_root_checksums_pass", False)), True),
            ("pinned_internal_count_1_799c20", lambda d: d["sha256_verification"].__setitem__("internal_files_checked", 1), True),
            ("invalid_tarball_sha_799c20", lambda d: d["sha256_verification"].__setitem__("tarball_sha256", "invalid"), True),
            ("arithmetic_only_tps_799c20", lambda d: d["live_card4_env_i_smoke"]["chat_completion"].__setitem__("e2e_completion_tok_s", 199.9), False),
            ("unhashable_module_dict_799c20", lambda d: d["env_i_serve_module_imports"]["modules"].__setitem__(0, {}), False),
        ):
            with self.subTest(env_i_render_mutation=rlabel):
                bad_gate = json.loads(json.dumps(base))
                rmutate(bad_gate)
                with tempfile.TemporaryDirectory() as td:
                    p_bad = Path(td) / "env-i-bad.json"
                    p_bad.write_text(json.dumps(bad_gate), encoding="utf-8")
                    rep_bad = audit.run_audit([(p_bad, "results/env-i-bad.json")], "wave8c-bad-render")
                    self.assertFalse(rep_bad["summary"]["all_clean"], rlabel)
                    md_bad = audit.render_summary_markdown(rep_bad)
                    self.assertIn("gate=FAIL/INCOMPLETE", md_bad, rlabel)
                    self.assertNotIn("gate=PASS", md_bad, rlabel)
                    if expect_sha_fail:
                        self.assertIn("internal FAIL", md_bad, rlabel)

    def test_wave_gp_muse_1x_to_6x_dp_scaling_ladder_audit_and_tampers(self) -> None:
        """Wave GP: verify TurinD8 1971d811de Muse-Glimmer-1.5 1x->2x->4x->6x DP scaling ladder + tampers."""
        p_muse = REPO_ROOT / "results/muse-glimmer-15-int4-1x-2x-4x-6x-scaling-turind8.json"
        if not p_muse.is_file():
            self.skipTest("1971d811de Muse 1x->6x scaling ladder receipt not present")
        rep = audit.run_audit([(p_muse, "results/muse-glimmer-15-int4-1x-2x-4x-6x-scaling-turind8.json")], "wave-gp-muse-ladder")
        self.assertTrue(rep["summary"]["all_clean"], f"Muse 1x->6x scaling ladder must audit cleanly: {rep['files']}")
        self.assertGreaterEqual(rep["summary"]["arithmetic_checks"], 750)
        md = audit.render_summary_markdown(rep)
        for tok in (
            "### Muse-Glimmer-1.5 Multi-GPU & Chaos",
            "`results/muse-glimmer-15-int4-1x-2x-4x-6x-scaling-turind8.json`",
            "Matched 1x->2x->4x->6x TP1 DP Scaling Ladder (Muse-Glimmer-1.5 INT4)",
            "1x=202.83 tok/s (1.00x, 100.0%, 16/16 ast_ok)",
            "2x=381.70 tok/s (1.88x, 94.1%, 32/32 ast_ok)",
            "4x=763.72 tok/s (3.77x, 94.1%, 64/64 ast_ok)",
            "6x ref=1,195.00 tok/s (5.89x, 98.2%, 96/96 ast_ok)",
            "total=208/208 ast_ok (112 new + 96 ref 6x), rsn0=0/208",
            "ATEM maps reasoning-off to 'low'",
        ):
            self.assertIn(tok, md, f"Muse scaling summary missing {tok!r}\n{md}")
        muse_hl_rows = [
            ln for ln in md.splitlines()
            if ln.startswith("| `results/muse-glimmer-15-int4-1x-2x-4x-6x-scaling-turind8.json` |")
            and "Matched 1x->2x->4x->6x" in ln
        ]
        self.assertEqual(len(muse_hl_rows), 1, f"Expected exactly 1 Muse scaling highlight row: {muse_hl_rows}")
        self.assertEqual(muse_hl_rows[0].count("|"), 5, f"Broken Markdown pipe: {muse_hl_rows[0]}")
        self.assertNotIn("6x TP1 Pure-AST Verified Goodput (s8, kv=f16)", md)

        base = json.loads(p_muse.read_text(encoding="utf-8"))
        for label, mutate in (
            ("muse_speedup_lie", lambda d: d["muse_scaling_ladder_summary"][3].__setitem__("speedup_vs_1x", 7.5)),
            ("muse_efficiency_lie", lambda d: d["muse_scaling_ladder_summary"][2].__setitem__("efficiency_pct", 110.0)),
            ("muse_agg_mismatch", lambda d: d["muse_scaling_ladder_summary"][1].__setitem__("agg_tok_s", 500.0)),
            ("muse_ast_pass_lie", lambda d: d["muse_scaling_ladder_summary"][0].__setitem__("ast_pass", "15/16")),
            ("muse_rsn0_lie", lambda d: d["muse_scaling_ladder_summary"][0].__setitem__("rsn0", "16/16")),
            ("muse_ref6_delta_sum", lambda d: d["ref_6x_burst96_ast_58e717d41"]["per_replica_requests_delta"].__setitem__(0, 20)),
            ("muse_fdinfo_sum_lie", lambda d: d["rung_4x_meta"].__setitem__("fdinfo_ready_total_gib", 99.0)),
            ("muse_missing_4x_rung_799c20", lambda d: d["muse_scaling_ladder_summary"].pop(2)),
            ("muse_reordered_rungs_799c20", lambda d: d.__setitem__("muse_scaling_ladder_summary", [d["muse_scaling_ladder_summary"][0], d["muse_scaling_ladder_summary"][2], d["muse_scaling_ladder_summary"][1], d["muse_scaling_ladder_summary"][3]])),
        ):
            with self.subTest(muse_ladder_mutation=label):
                mut = json.loads(json.dumps(base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"Muse scaling mutation {label} must fail closed")

        # #799 c20: partial Muse ladder (missing 4x rung) MUST render Partial scope & dynamically derived counts (48 new + 96 ref 6x), never hardcoded 112 new!
        partial_muse = json.loads(json.dumps(base))
        partial_muse["muse_scaling_ladder_summary"].pop(2)
        with tempfile.TemporaryDirectory() as td:
            p_part = Path(td) / "muse-partial.json"
            p_part.write_text(json.dumps(partial_muse), encoding="utf-8")
            rep_part = audit.run_audit([(p_part, "results/muse-partial.json")], "wave-gr-partial-muse")
            self.assertFalse(rep_part["summary"]["all_clean"])
            md_part = audit.render_summary_markdown(rep_part)
            self.assertIn("Partial 1x->2x->6x TP1 DP Scaling Ladder (Muse-Glimmer-1.5 INT4)", md_part)
            self.assertIn("total=144/144 ast_ok (48 new + 96 ref 6x)", md_part)
            self.assertNotIn("112 new + 96 ref 6x", md_part)

    def test_wave_gs_lfm25_817_think_tail_receipt_audit_and_tampers(self) -> None:
        """Wave GS: verify 77611b3b07 LFM2.5 #817 host-cache pre-<think> cut receipt, disclosures & tampers."""
        p_817 = REPO_ROOT / "results/lfm25-24b-817-host-cache-think-tail-steve-b70s.json"
        if not p_817.is_file():
            self.skipTest("77611b3b07 LFM2.5 #817 receipt not present")
        rep = audit.run_audit([(p_817, "results/lfm25-24b-817-host-cache-think-tail-steve-b70s.json")], "wave-gs-817")
        self.assertTrue(rep["summary"]["all_clean"], f"Wave #817 receipt must audit cleanly: {rep['files']}")
        self.assertGreaterEqual(rep["summary"]["arithmetic_checks"], 120)
        md = audit.render_summary_markdown(rep)
        for tok in (
            "### LFM2.5-24B-A2B (Card-4 Long-Context #805 & Planar/DPAS)",
            "`results/lfm25-24b-817-host-cache-think-tail-steve-b70s.json`",
            "Wave #817 Host-Cache Pre-<think> Boundary Cut (1x Card-0)",
            "gate=PASS",
            "32K warm=99.82%-99.86% (27.2x-27.7x vs BASE)",
            "64K warm=99.91%-99.92% (61.5x-61.9x vs BASE)",
            "#817 c1 retries: 64k=62.4x / 32k=26.6x",
            "parity: balanced=7/8, xmx_on=1/4, exact_q8_0_noxmx=8/8 (True), lossless_f16_4k=6/6 (True)",
            "v2 dmesg DIFF=0/0, new_faults=0/0",
            "SIGINT",
        ):
            self.assertIn(tok, md, f"Wave #817 summary missing {tok!r}\n{md}")

        base = json.loads(p_817.read_text(encoding="utf-8"))
        for label, mutate in (
            ("restored_plus_eval_mismatch", lambda d: d["suites"]["balanced_q8_0"]["turns"][1].__setitem__("new_evaluated", 99)),
            ("hit_pct_lie", lambda d: d["suites"]["balanced_q8_0"]["turns"][1].__setitem__("new_hit_pct", 99.99)),
            ("speedup_vs_base_lie", lambda d: d["suites"]["balanced_q8_0"]["turns"][4].__setitem__("speedup_vs_base_raw", 90.0)),
            ("cut_overlap_mismatch", lambda d: d["suites"]["balanced_q8_0"]["turns"][4].__setitem__("expected_restored_from_prev_cut", 57000)),
            ("cut_both_mutated_vs_prev_799c21", lambda d: (
                d["suites"]["balanced_q8_0"]["turns"][1].__setitem__("expected_restored_from_prev_cut", 29000),
                d["suites"]["balanced_q8_0"]["turns"][1].__setitem__("new_restored", 29000),
                d["suites"]["balanced_q8_0"]["turns"][1].__setitem__("new_evaluated", 207),
                d["suites"]["balanced_q8_0"]["turns"][1].__setitem__("new_hit_pct", 100.0 * 29000 / 29207),
            )),
            ("tail_ids_mismatch", lambda d: d["suites"]["balanced_q8_0"]["turns"][0].__setitem__("tail_ids", [207, 1, 2, 3])),
            ("exact_parity_vs_first_diff_lie", lambda d: d["suites"]["balanced_q8_0"]["turns"][3].__setitem__("exact_parity_vs_off", True)),
            ("retry_64k_speedup_lie", lambda d: d["suites"]["balanced_q8_0"]["retries_817_c1"]["64k_retry"].__setitem__("t2_speedup_vs_base_raw", 99.0)),
            ("exact_noxmx_all_exact_lie", lambda d: d["suites"]["exact_q8_0_noxmx"]["turns"][6].__setitem__("exact_parity_vs_off", False)),
            ("lossless_retry_not_full", lambda d: d["suites"]["lossless_f16_4k"]["retry_4k"].__setitem__("new_retry_restored", 1500)),
            ("missing_xmx_on_suite_799c21", lambda d: d["suites"].pop("q8_0_xmx_prefill_on", None)),
            ("dropped_divergent_row_799c21", lambda d: (
                d["suites"]["balanced_q8_0"]["turns"].pop(3),
                d["suites"]["balanced_q8_0"].__setitem__("total_turns", 7),
                d["suites"]["balanced_q8_0"].__setitem__("exact_matches", 7),
            )),
            ("retry_4k_omitted_none_eq_none_799c21", lambda d: (
                d["suites"]["exact_q8_0_noxmx"]["retry_4k"].pop("prompt_tokens_t1", None),
                d["suites"]["exact_q8_0_noxmx"]["retry_4k"].pop("new_retry_restored", None),
            )),
            ("negative_prefill_timing_799c21", lambda d: d["suites"]["balanced_q8_0"]["turns"][0].__setitem__("new_prefill_ms", -1.0)),
            ("dmesg_v2_nonzero_fault", lambda d: (d["dmesg"].__setitem__("v2_3suite_faults_after", 12), d["dmesg"].__setitem__("v2_3suite_new_faults", 1))),
            ("missing_v1_sigint_disclosure", lambda d: d["dmesg"].__setitem__("v1_prior_disclosure", "")),
        ):
            with self.subTest(lfm25_817_mutation=label):
                mut = json.loads(json.dumps(base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"Wave #817 mutation {label} must fail closed")

        # Verify renderer uses exact audit predicate & dynamic counts on all #799 c21 negative controls.
        for rlabel, rmutate, extra_assert in (
            ("speedup_tamper", lambda d: d["suites"]["balanced_q8_0"]["turns"][4].__setitem__("speedup_vs_base_raw", 99.9), None),
            ("missing_xmx_on_suite", lambda d: d["suites"].pop("q8_0_xmx_prefill_on", None), "xmx_on=0/0"),
            ("dropped_divergent_64k_t1", lambda d: (d["suites"]["balanced_q8_0"]["turns"].pop(3), d["suites"]["balanced_q8_0"].__setitem__("total_turns", 7), d["suites"]["balanced_q8_0"].__setitem__("exact_matches", 7)), "balanced=7/7"),
            ("truncated_exact_q8", lambda d: d["suites"]["exact_q8_0_noxmx"]["turns"].pop(6), "exact_q8_0_noxmx (7/7)"),
        ):
            with self.subTest(lfm25_817_render_mutation=rlabel):
                bad_817 = json.loads(json.dumps(base))
                rmutate(bad_817)
                with tempfile.TemporaryDirectory() as td:
                    p_bad = Path(td) / "lfm817-bad.json"
                    p_bad.write_text(json.dumps(bad_817), encoding="utf-8")
                    rep_bad = audit.run_audit([(p_bad, "results/lfm817-bad.json")], f"wave-gt-817-{rlabel}")
                    self.assertFalse(rep_bad["summary"]["all_clean"], rlabel)
                    md_bad = audit.render_summary_markdown(rep_bad)
                    self.assertIn("gate=FAIL/INCOMPLETE", md_bad, rlabel)
                    self.assertNotIn("gate=PASS", md_bad, rlabel)
                    if extra_assert is not None:
                        self.assertIn(extra_assert, md_bad, rlabel)

    def test_wave_gu_host_cache_811_self_eviction_receipt_audit_and_tampers(self) -> None:
        """Wave GU: verify daa328a20a #811 host-cache self-eviction fix receipt, highlights & tampers."""
        rel = "results/host-cache-811-self-eviction-fix-steve-b70s.json"
        p_811 = REPO_ROOT / rel
        if not p_811.is_file():
            self.skipTest("daa328a20a #811 host-cache self-eviction receipt not present")

        self.assertEqual(audit.classify_receipt(rel), "Packaging (env -i), Graceful SIGTERM & #804 Budget")
        rep = audit.run_audit([(p_811, rel)], "wave-gu-811")
        self.assertTrue(rep["summary"]["all_clean"], f"Wave #811 receipt must audit cleanly: {rep['files']}")
        self.assertEqual(rep["summary"]["path_leak_total_hits"], 0)
        self.assertGreaterEqual(rep["summary"]["arithmetic_checks"], 400)

        md = audit.render_summary_markdown(rep)
        for tok in (
            "### Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
            f"`{rel}`",
            "Wave #811 Host-Cache Decode-End Self-Eviction Fix (1x Card-0)",
            "gate=PASS",
            "suites=4/4",
            "tight warm hits: 0.00%-0.00% -> 98.52%-98.57%",
            "tight warm prefill speedup=5.2x-21.4x vs BASE",
            "generous warm prefill=1.00x-1.04x",
            "exact=60/60 vs OFF, graceful=20/20",
            "dmesg DIFF=0, new_faults=0, .ze_info changed=0",
            "warm-prefill timings (not whole-turn or HTTP TTFT",
            "Muse-Glimmer-1.5 GGUF is not mounted locally",
        ):
            self.assertIn(tok, md, f"Wave #811 summary missing {tok!r}\n{md}")
        for line in md.splitlines():
            if line.startswith(f"| `{rel}` |"):
                self.assertEqual(line.count("|"), 5, f"Broken Markdown table pipe: {line}")

        base = json.loads(p_811.read_text(encoding="utf-8"))

        def _set_all_arms_gen_count_1(d: dict) -> None:
            for arm in d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"].values():
                for tr in arm["turns"]:
                    tr["generated_count"] = 1

        for label, mutate in (
            ("missing_suite", lambda d: d["suites"].pop("qwen35_9b__lossless__kvf16", None)),
            ("missing_arm", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"].pop("NEW_generous", None)),
            ("probe_tight_ge_2x", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["probe"].__setitem__("tight_mb", 900)),
            ("cache_mb_mismatch", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"].__setitem__("cache_mb", 500)),
            ("non_graceful_exit", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"].__setitem__("exit_code", 1)),
            ("dropped_turn3", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"].pop(2)),
            ("restored_plus_eval_mismatch", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].__setitem__("evaluated", 99)),
            ("hit_pct_lie", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].__setitem__("hit_pct", 99.9)),
            ("negative_decode_ms", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][0].__setitem__("decode_ms", -1.0)),
            ("sha256_diff_with_exact_true", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].__setitem__("generated_sha256", "0" * 64)),
            ("exact_flag_false", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].__setitem__("exact_token_stream_vs_off", False)),
            ("all_arms_gen_count_1_799c22", _set_all_arms_gen_count_1),
            ("warm_restored_ne_prev_prompt", lambda d: (
                d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].__setitem__("restored", 5000),
                d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].__setitem__("evaluated", 96),
                d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].__setitem__("hit_pct", 100.0 * 5000 / 5096),
            )),
            ("hc_req_done_missing", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].pop("hc_req_done", None)),
            ("hc_req_done_finish_keep_ms_none_799c22", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][0]["hc_req_done"].__setitem__("finish_keep_ms", None)),
            ("hc_req_done_finish_keep_ms_omitted_799c22", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][0]["hc_req_done"].pop("finish_keep_ms", None)),
            ("hc_req_done_skips_protected_lie", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1]["hc_req_done"].__setitem__("skips_protected", 0)),
            ("hc_req_done_generous_entries_lie", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_generous"]["turns"][1]["hc_req_done"].__setitem__("entries", 1)),
            ("hc_req_done_max_bytes_lie", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1]["hc_req_done"].__setitem__("max_bytes", 123456)),
            ("dmesg_nonzero_diff", lambda d: (d["dmesg"].__setitem__("lines_after", 4225), d["dmesg"].__setitem__("diff", 1))),
            ("ze_info_drift", lambda d: d["ze_info"].__setitem__("new_or_changed", ["kernel_foo"])),
            ("missing_live_coverage_note", lambda d: d.__setitem__("live_coverage_note", "")),
        ):
            with self.subTest(host_cache_811_mutation=label):
                mut = json.loads(json.dumps(base))
                mutate(mut)
                _, _, fm, _ = audit.check_arithmetic(mut)
                self.assertGreater(len(fm), 0, f"Wave #811 mutation {label} must fail closed")

        # Verify renderer reuses exact fail-closed predicate, dynamic counts, and never throws on malformed shapes (#799 c22)
        for rlabel, rmutate, extra_tok in (
            ("missing_suite", lambda d: d["suites"].pop("qwen35_9b__lossless__kvf16", None), "suites=3/4"),
            ("sha_mismatch", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][1].__setitem__("generated_sha256", "0" * 64), "exact=59/60 vs OFF"),
            ("non_graceful", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"].__setitem__("exit_code", 1), "graceful=19/20"),
            ("dmesg_fault", lambda d: (d["dmesg"].__setitem__("faults_after", 12), d["dmesg"].__setitem__("new_faults", 1)), "new_faults=1"),
            ("finish_keep_ms_none_799c22", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][0]["hc_req_done"].__setitem__("finish_keep_ms", None), "suites=4/4"),
            ("malformed_turns_int_799c22", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"].__setitem__("turns", 1), "exact=57/57 vs OFF"),
            ("malformed_turn_list_799c22", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"]["NEW_tight"]["turns"][0].__setitem__("turn", []), "exact=59/60 vs OFF"),
            ("malformed_arm_int_799c22", lambda d: d["suites"]["qwen3_4b__balanced__kvq8_0"]["arms"].__setitem__("NEW_tight", 1), "graceful=19/19"),
        ):
            with self.subTest(host_cache_811_render_mutation=rlabel):
                bad_811 = json.loads(json.dumps(base))
                rmutate(bad_811)
                with tempfile.TemporaryDirectory() as td:
                    p_bad = Path(td) / "hc811-bad.json"
                    p_bad.write_text(json.dumps(bad_811), encoding="utf-8")
                    rep_bad = audit.run_audit([(p_bad, "results/hc811-bad.json")], f"wave-gu-811-{rlabel}")
                    self.assertFalse(rep_bad["summary"]["all_clean"], rlabel)
                    md_bad = audit.render_summary_markdown(rep_bad)
                    self.assertIn("gate=FAIL/INCOMPLETE", md_bad, rlabel)
                    self.assertNotIn("gate=PASS", md_bad, rlabel)
                    self.assertIn(extra_tok, md_bad, rlabel)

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
