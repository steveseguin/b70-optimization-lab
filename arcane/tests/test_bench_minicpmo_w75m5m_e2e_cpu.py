#!/usr/bin/env python3
"""Wave DH offline regression tests for arcane/benchmarks/bench_minicpmo_w75m5m_e2e.py.

100% offline, pure stdlib, zero GPU, zero model files, zero time.sleep.
Verifies Suites A (#797), B (#795 + #790), C (Wave 7 3-policy video matrix),
D (#796 real in-process WebSocket /v1/realtime MiniCpmOEngineVideoAdapter),
strict allow_nan=False JSON, path sanitization, and CLI --self-test on Win11 & WSL.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = REPO_ROOT / "arcane" / "serve"
BENCH_DIR = REPO_ROOT / "arcane" / "benchmarks"
for _p in (str(REPO_ROOT), str(SERVE_DIR), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arcane.benchmarks import bench_minicpmo_w75m5m_e2e as harness  # noqa: E402
from arcane.benchmarks import bench_vision as bv  # noqa: E402
from arcane.benchmarks import vision_fixtures as vf  # noqa: E402


class TestBenchMiniCpmOW75M5ME2E(unittest.TestCase):
    def test_suite_a_797_forward_reverse_collisions_distinct_caps_and_multiturn(self) -> None:
        ring_reg: dict[str, bv._InMemoryShmRing] = {}

        def _ring_factory(*, slot_count: int, slot_payload_bytes: int) -> bv._InMemoryShmRing:
            r = bv._InMemoryShmRing(slot_count=slot_count, slot_payload_bytes=slot_payload_bytes)
            ring_reg[r.name] = r
            return r

        transport = harness._OfflineMiniCpmOPipeTransport(ring_registry=ring_reg)
        client = bv.EnginePipeClient(["stub"], transport=transport, vision_framing="minicpmo5")
        try:
            res = harness.run_suite_a_797_protocol(client, ring_factory=_ring_factory)
        finally:
            client.close()

        self.assertTrue(res["ok"], res)
        self.assertEqual(set(res["transports"].keys()), {"pipe_I", "pipe_IS"})
        for tr_name, row in res["transports"].items():
            with self.subTest(transport=tr_name):
                self.assertTrue(row["ok"], row)
                self.assertTrue(row["forward_9_to_1"]["rejected"])
                self.assertIn("image-id-collision", row["forward_9_to_1"]["error"])
                self.assertTrue(row["reverse_1_to_9"]["rejected"])
                self.assertIn("image-id-collision", row["reverse_1_to_9"]["error"])
                self.assertEqual(row["distinct_caps"]["cap1"]["observed_rows"], 66)
                self.assertEqual(row["distinct_caps"]["cap4"]["observed_rows"], 246)
                self.assertEqual(row["distinct_caps"]["cap9"]["observed_rows"], 578)
                for cap_key in ("cap1", "cap4", "cap9"):
                    c = row["distinct_caps"][cap_key]
                    self.assertTrue(c["rows_exact"])
                    self.assertTrue(c["same_cap_cached_hit"])
                    self.assertTrue(c["multiturn_continuation_ok"])
                    self.assertGreater(c["turn1_tokens"], 0)
                    self.assertGreater(c["turn2_tokens"], 0)

        # Negative test: buggy worker silently allowing reverse 1->9 collision MUST fail Suite A!
        class _BuggyNoReverseCollisionTransport(harness._OfflineMiniCpmOPipeTransport):
            def _register_pic(self, key: int, width: int, height: int, cap: int, transport_tag: str) -> bytes:
                existing = self._cache.get(key)
                if existing is not None and existing["cap"] == 1 and cap == 9:
                    chunks_str = ",".join(str(c) for c in existing["chunks"])
                    return (
                        f"@@IMG {key} {existing['rows']} {existing['first_id']} "
                        f"0.000100 cached chunks={chunks_str}\n"
                    ).encode("ascii")
                return super()._register_pic(key, width, height, cap, transport_tag)

        bad_transport = _BuggyNoReverseCollisionTransport(ring_registry=ring_reg)
        bad_client = bv.EnginePipeClient(["stub"], transport=bad_transport, vision_framing="minicpmo5")
        try:
            bad_res = harness.run_suite_a_797_protocol(bad_client, ring_factory=_ring_factory)
        finally:
            bad_client.close()
        self.assertFalse(bad_res["ok"])
        self.assertFalse(bad_res["transports"]["pipe_I"]["reverse_1_to_9"]["rejected"])

    def test_suite_b_795_dual_ocr_and_790_cohort_separation(self) -> None:
        # Dual OCR scorer distinguishes case-sensitive exact vs ws+CI recall
        dual = harness.score_ocr_dual("alpha-01   beta_02", ["ALPHA-01", "BETA_02", "GAMMA-03"])
        self.assertEqual(dual["strict_exact_recall"], 0.0)
        self.assertFalse(dual["strict_exact_match"])
        self.assertAlmostEqual(dual["ws_ci_recall"], 2.0 / 3.0, places=4)
        self.assertFalse(dual["ws_ci_exact_match"])

        dual_exact = harness.score_ocr_dual("ALPHA-01 BETA_02", ["ALPHA-01", "BETA_02"])
        self.assertEqual(dual_exact["strict_exact_recall"], 1.0)
        self.assertTrue(dual_exact["strict_exact_match"])
        self.assertEqual(dual_exact["ws_ci_recall"], 1.0)

        # Cohort separation guard rejects mixed scopes, mixed caps, mixed transports, and duplicate IDs
        good_rec_a = {"transport": "pipe_I", "cap": 9, "scope": "fresh_full_detail"}
        good_rec_b = {"transport": "pipe_IS", "cap": 9, "scope": "fresh_full_detail"}
        good_rec_c = {"transport": "pipe_I", "cap": 4, "scope": "reduced_slice"}
        for bad_cohorts in (
            [{"cohort_id": "c1", "transport": "pipe_I", "cap": 9, "scope": "fresh_full_detail", "records": [good_rec_a, good_rec_b]}],
            [{"cohort_id": "c2", "transport": "pipe_I", "cap": 9, "scope": "fresh_full_detail", "records": [good_rec_a, good_rec_c]}],
            [
                {"cohort_id": "dup", "transport": "pipe_I", "cap": 9, "scope": "fresh_full_detail", "records": [good_rec_a]},
                {"cohort_id": "dup", "transport": "pipe_I", "cap": 9, "scope": "fresh_full_detail", "records": [good_rec_a]},
            ],
        ):
            with self.assertRaises(ValueError):
                harness.verify_cohort_separation(bad_cohorts)

    def test_suite_c_w75m5m_video_3policy_matrix_and_memcmp_parity(self) -> None:
        res = harness.run_suite_c_w75m5m_video_matrix(n_frames=8, width=1920, height=1080)
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["mixed_scope_conflation_rejected"])
        self.assertEqual(len(res["cohorts"]), 3)
        by_policy = {c["policy"]: c for c in res["cohorts"]}
        self.assertEqual(set(by_policy.keys()), {"full", "exact_slice_cache", "adaptive_overview"})
        self.assertFalse(by_policy["full"]["opt_in_non_default"])
        self.assertTrue(by_policy["full"]["lossless_full_detail"])
        self.assertTrue(by_policy["exact_slice_cache"]["opt_in_non_default"])
        self.assertTrue(by_policy["exact_slice_cache"]["lossless_full_detail"])
        self.assertEqual(by_policy["exact_slice_cache"]["summary"]["total_cache_hits"], 42)
        self.assertTrue(by_policy["exact_slice_cache"]["summary"]["memcmp_parity_vs_full_all_frames"])
        self.assertTrue(by_policy["adaptive_overview"]["opt_in_non_default"])
        self.assertFalse(by_policy["adaptive_overview"]["lossless_full_detail"])
        for c in res["cohorts"]:
            self.assertEqual(len(c["records"]), 8)

    def test_suite_d_796_realtime_ws_adapter_end_to_end(self) -> None:
        res = harness.run_suite_d_796_realtime_ws(server_url=None)
        self.assertTrue(res["ok"], res)
        expected_checks = {
            "ordered_frames_and_real_adapter_prefill",
            "drop_stale_frame_backpressure",
            "audio_tts_priority_yield",
            "session_reset_epoch_isolation",
            "worker_eviction_recovery",
        }
        self.assertEqual(set(res["checks"].keys()), expected_checks)
        for name, row in res["checks"].items():
            with self.subTest(check=name):
                self.assertTrue(row["ok"], row)
        self.assertTrue(res["checks"]["ordered_frames_and_real_adapter_prefill"]["zero_placeholder_embeddings"])
        self.assertEqual(res["checks"]["worker_eviction_recovery"]["evicted_row_id_violations"], 0)
        self.assertGreater(
            res["checks"]["session_reset_epoch_isolation"]["post_reset_epoch"],
            res["checks"]["session_reset_epoch_isolation"]["pre_reset_epoch"],
        )

    def test_hygiene_strict_json_path_sanitization_and_cli_self_test(self) -> None:
        for bad_val in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                harness.dumps_strict_json({"bad": bad_val})

        dirty = {
            "win": r"C:\Users\Alice\code\model.gguf",
            "wsl": "/mnt/c/Users/Alice/code/model.gguf",
            "linux": "/home/alice/models/a.gguf",
            "tmp": "/tmp/secret_frame.rgb",
        }
        clean_json = harness.dumps_strict_json(dirty)
        leak_re = re.compile(r"(?i)(?:C:\\Users|/mnt/[a-z]/Users|/home/|/Users/|/tmp/|AppData)")
        self.assertEqual(leak_re.findall(clean_json), [])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "w75m5m_self_test.json"
            out_md = Path(tmpdir) / "w75m5m_self_test.md"
            rc = harness.main(["--self-test", "--out-json", str(out_json), "--out-md", str(out_md)])
            self.assertEqual(rc, 0)
            json_txt = out_json.read_text(encoding="utf-8")
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertEqual(leak_re.findall(json_txt), [])
            self.assertEqual(leak_re.findall(md_txt), [])
            doc = json.loads(json_txt)
            self.assertTrue(doc["ok"])
            self.assertEqual(set(doc["suites"].keys()), {"A", "B", "C", "D"})
            self.assertEqual(len(doc["suites"]["B"]["cohorts"]), 18)
            for heading in ("## Suite A", "## Suite B", "## Suite C", "## Suite D"):
                self.assertIn(heading, md_txt)

    def test_static_zero_sleep_hygiene(self) -> None:
        for path in (
            BENCH_DIR / "bench_minicpmo_w75m5m_e2e.py",
            Path(__file__).resolve(),
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "sleep":
                    self.fail(f"{path.name}: forbidden .sleep() call at line {node.lineno}")


class TestEnginePipeClientCrossPlatform(unittest.TestCase):
    """Cross-platform subprocess pipe framing, timeout, EOF, and close hygiene (Win32 & POSIX)."""

    _STUB_SCRIPT = (
        "import sys\n"
        "out = sys.stdout.buffer\n"
        "inp = sys.stdin.buffer\n"
        "out.write(b'@@CAP vision=1 shm_ring=0 g2=1\\n@@READY arch=lfm2 ctx=4096 eos=7 tok=1\\n')\n"
        "out.flush()\n"
        "for raw in inp:\n"
        "    ln = raw.decode('utf-8', 'replace').strip()\n"
        "    if ln == 'BURST':\n"
        "        out.write(b'@@TOK 11\\r\\n@@TOK 22\\n@@DONE 2 0.001\\n')\n"
        "        out.flush()\n"
        "    elif ln == 'SPLIT':\n"
        "        out.write(b'@@PART1_')\n"
        "        out.flush()\n"
        "        out.write(b'PART2\\n')\n"
        "        out.flush()\n"
        "    elif ln == 'HANG':\n"
        "        pass\n"
        "    elif ln == 'TRAIL_EOF':\n"
        "        out.write(b'@@TRAILING_NO_NL')\n"
        "        out.flush()\n"
        "        break\n"
        "    elif ln == 'Q':\n"
        "        out.write(b'@@BYE\\n')\n"
        "        out.flush()\n"
        "        break\n"
    )

    def _modes(self) -> tuple[bool, ...]:
        # On Win32, default is already threaded; on POSIX, test BOTH selectors (False) AND threaded (True).
        return (False,) if sys.platform == "win32" else (False, True)

    def test_multiline_burst_split_framing_and_clean_close(self) -> None:
        cmd = [sys.executable, "-u", "-c", self._STUB_SCRIPT]
        for force_threaded in self._modes():
            with self.subTest(force_threaded=force_threaded):
                cli = bv.EnginePipeClient(cmd, timeout_s=10.0, _force_threaded_stdout=force_threaded)
                try:
                    self.assertEqual(cli.arch, "lfm2")
                    self.assertEqual(cli.capabilities.get("vision"), "1")
                    if sys.platform == "win32" or force_threaded:
                        self.assertIsNotNone(cli._stdout_queue)
                        self.assertIsNotNone(cli._stdout_thread)
                    cli._write_all(b"BURST\n")
                    self.assertEqual(cli._readline_str(timeout_s=5.0), "@@TOK 11")
                    self.assertEqual(cli._readline_str(timeout_s=5.0), "@@TOK 22")
                    self.assertEqual(cli._readline_str(timeout_s=5.0), "@@DONE 2 0.001")
                    cli._write_all(b"SPLIT\n")
                    self.assertEqual(cli._readline_str(timeout_s=5.0), "@@PART1_PART2")
                finally:
                    cli.close()
                if cli._stdout_thread is not None:
                    self.assertFalse(cli._stdout_thread.is_alive())
                if cli._stderr_thread is not None:
                    self.assertFalse(cli._stderr_thread.is_alive())

    def test_timeout_expiration_raises_timeout_error_cleanly(self) -> None:
        cmd = [sys.executable, "-u", "-c", self._STUB_SCRIPT]
        for force_threaded in self._modes():
            with self.subTest(force_threaded=force_threaded):
                cli = bv.EnginePipeClient(cmd, timeout_s=5.0, _force_threaded_stdout=force_threaded)
                try:
                    cli._write_all(b"HANG\n")
                    with self.assertRaises(TimeoutError):
                        cli._readline_bytes(timeout_s=0.12)
                    # Client remains usable after timeout for clean Q -> @@BYE shutdown
                finally:
                    cli.close()
                if cli._stdout_thread is not None:
                    self.assertFalse(cli._stdout_thread.is_alive())

    def test_unterminated_trailing_bytes_and_eof_error(self) -> None:
        cmd = [sys.executable, "-u", "-c", self._STUB_SCRIPT]
        for force_threaded in self._modes():
            with self.subTest(force_threaded=force_threaded):
                cli = bv.EnginePipeClient(cmd, timeout_s=5.0, _force_threaded_stdout=force_threaded)
                try:
                    cli._write_all(b"TRAIL_EOF\n")
                    self.assertEqual(cli._readline_bytes(timeout_s=5.0), b"@@TRAILING_NO_NL")
                    self.assertEqual(cli._readline_bytes(timeout_s=5.0), b"")
                    with self.assertRaises(EOFError):
                        cli._readline_str(timeout_s=5.0)
                finally:
                    cli.close()
                if cli._stdout_thread is not None:
                    self.assertFalse(cli._stdout_thread.is_alive())


if __name__ == "__main__":
    unittest.main(verbosity=2)
