#!/usr/bin/env python3
"""Wave DH offline regression tests for arcane/benchmarks/bench_minicpmo_w75m5m_e2e.py.

100% offline, pure stdlib, zero GPU, zero model files, zero time.sleep.
Verifies Suites A (#797), B (#795 + #790), C (Wave 7 3-policy video matrix),
D (#796 real in-process WebSocket /v1/realtime MiniCpmOEngineVideoAdapter),
strict allow_nan=False JSON, path sanitization, and CLI --self-test on Win11 & WSL.
"""
from __future__ import annotations

import ast
import http.server
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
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
from arcane.serve import omni_vision_policy as ovp  # noqa: E402
from arcane.serve import universal_server as us  # noqa: E402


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


def _start_minimal_http_json_server(responder) -> tuple[us.ThreadingHTTPServer, threading.Thread, str]:
    """Tiny pure-stdlib HTTP server returning custom JSON responses for #795 negative fixtures."""
    class _H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(n) if n > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            status, body_obj, extra_hdrs = responder(req)
            body = json.dumps(body_obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for k, v in (extra_hdrs or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

    httpd = us.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    httpd.daemon_threads = True
    th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    th.start()
    return httpd, th, f"http://127.0.0.1:{httpd.server_address[1]}"


class TestWaveDLFailClosedSeals(unittest.TestCase):
    """Negative fail-closed regressions sealing #797, #795, #796, and CLI traps (Wave DL)."""

    def test_cli_empty_suites_and_missing_live_args_fail_closed(self) -> None:
        # Empty --suites "" or commas-only must NEVER silently pass with all([]) == True
        for bad_suites in ("", "   ", ",,,", " , "):
            with self.subTest(bad_suites=bad_suites):
                with self.assertRaises(ValueError):
                    harness.main(["--suites", bad_suites])

        # Live Suite C must refuse to run without --model/--vision (never fall back to SHA mock)
        with self.assertRaises(ValueError):
            harness.main(["--suites", "C"])

        # Live Suite D must refuse to run without --server-url (never fall back to offline stub)
        with self.assertRaises(ValueError):
            harness.main(["--suites", "D"])

    def test_797_suite_a_rejects_arbitrary_runtime_error_and_requires_exact_collision(self) -> None:
        # 1. Arbitrary RuntimeError (e.g. parse-error) must NOT pass as a #797 collision rejection!
        class _ArbitraryErrorTransport(harness._OfflineMiniCpmOPipeTransport):
            def _register_pic(self, key: int, width: int, height: int, cap: int, transport_tag: str) -> bytes:
                existing = self._cache.get(key)
                if existing is not None and existing["cap"] != cap:
                    return b"@@ERR generic-parse-failure\n"
                return super()._register_pic(key, width, height, cap, transport_tag)

        cli = bv.EnginePipeClient(["stub"], transport=_ArbitraryErrorTransport(), vision_framing="minicpmo5")
        try:
            res = harness.run_suite_a_797_protocol(cli, require_shm=False)
        finally:
            cli.close()
        self.assertFalse(res["ok"])
        self.assertFalse(res["transports"]["pipe_I"]["forward_9_to_1"]["exact_collision_error"])
        self.assertFalse(res["transports"]["pipe_I"]["forward_9_to_1"]["rejected"])
        self.assertFalse(res["transports"]["pipe_I"]["reverse_1_to_9"]["exact_collision_error"])
        self.assertFalse(res["transports"]["pipe_I"]["reverse_1_to_9"]["rejected"])

        # 2. Wrong-direction max_slice_nums collision message must also fail exact match
        self.assertFalse(
            harness._is_exact_797_collision_error(
                "image-id-collision: key 1 holds another max_slice_nums (cached 1 vs requested 9)",
                cached_cap=9,
                requested_cap=1,
            )
        )
        self.assertTrue(
            harness._is_exact_797_collision_error(
                "image-id-collision: key 1 holds another max_slice_nums (cached 9 vs requested 1)",
                cached_cap=9,
                requested_cap=1,
            )
        )

        # 3. require_shm=True fails closed when worker advertises shm_ring=0
        class _NoShmTransport(harness._OfflineMiniCpmOPipeTransport):
            def __init__(self) -> None:
                super().__init__()
                self._out_q[0] = (
                    b"@@CAP vision=1 vision_chunks=1 vision_framing=minicpmo5 max_slice_nums=1 shm_ring=0 g2=1\n"
                )

        cli_no_shm = bv.EnginePipeClient(["stub"], transport=_NoShmTransport(), vision_framing="minicpmo5")
        try:
            res_no_shm = harness.run_suite_a_797_protocol(cli_no_shm, require_shm=True)
        finally:
            cli_no_shm.close()
        self.assertFalse(res_no_shm["shm_qualified"])
        self.assertFalse(res_no_shm["ok"])

    def test_795_suite_b_negative_missing_timings_empty_content_wrong_cap_and_cache_mismatch(self) -> None:
        ocr_fx = vf.generate_ocr_ui_frame(1920, 1080, seed=7951)
        photo_fx = vf.generate_photo_synthetic_frame(1920, 1080, seed=7952)
        good_text = " ".join(ocr_fx.expected_tokens + photo_fx.expected_tokens)
        hints = {9: good_text, 4: good_text, 1: good_text}

        # Case 1: HTTP 200 with empty text, NO timings, NO usage -> zero fabricated FPS/rows, FAIL closed!
        def _empty_no_timings(_req):
            return 200, {"choices": [{"message": {"content": ""}}]}, {}

        httpd, th, url = _start_minimal_http_json_server(_empty_no_timings)
        cli = bv.EnginePipeClient(["stub"], transport=harness._OfflineMiniCpmOPipeTransport(token_hint_by_cap=hints), vision_framing="minicpmo5")
        try:
            sb = harness.run_suite_b_795_per_cap(cli, server_url=url, caps=(9,), stream_http=False)
        finally:
            cli.close()
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()

        self.assertFalse(sb["ok"])
        http_recs = [c["records"][0] for c in sb["cohorts"] if c["transport"] == "http"]
        self.assertEqual(len(http_recs), 2)
        for r in http_recs:
            self.assertIsNone(r["vit_only_fps"])
            self.assertIsNone(r["engine_encode_fps"])
            self.assertIsNone(r["raw_frame_e2e_fed_fps"])
            self.assertIsNone(r["ttft_ms"])
            self.assertIsNone(r["rows"])
            self.assertIsNone(r["chunks"])
            self.assertFalse(r["gates"]["quality_ok"])
            self.assertFalse(r["gates"]["telemetry_ok"])
            self.assertFalse(r["gates"]["record_ok"])

        # Pipe without vit_gpu_ms must emit vit_only_fps=None and finite engine_encode_fps (never mislabeled!)
        pipe_recs = [c["records"][0] for c in sb["cohorts"] if c["transport"] == "pipe_I"]
        self.assertTrue(all(r["vit_only_fps"] is None and r["engine_encode_fps"] is not None for r in pipe_recs))

        # Case 2: HTTP 200 reporting wrong effective_max_slice_nums (9 when 1 requested) -> FAIL closed!
        def _wrong_cap(_req):
            return 200, {
                "choices": [{"message": {"content": good_text}}],
                "usage": {"prompt_tokens": 600, "completion_tokens": 20},
                "vision_meta": {"effective_max_slice_nums": 9, "rows": 578, "cached": False},
            }, {}

        httpd2, th2, url2 = _start_minimal_http_json_server(_wrong_cap)
        cli2 = bv.EnginePipeClient(["stub"], transport=harness._OfflineMiniCpmOPipeTransport(token_hint_by_cap=hints), vision_framing="minicpmo5")
        try:
            sb2 = harness.run_suite_b_795_per_cap(cli2, server_url=url2, caps=(1,), stream_http=False)
        finally:
            cli2.close()
            httpd2.shutdown()
            th2.join(timeout=3.0)
            httpd2.server_close()

        self.assertFalse(sb2["ok"])
        for c in sb2["cohorts"]:
            if c["transport"] == "http":
                r = c["records"][0]
                self.assertEqual(r["observed_effective_cap"], 9)
                self.assertFalse(r["gates"]["cap_match_ok"])
                self.assertFalse(r["gates"]["record_ok"])

        # Case 3: Pipe unexpectedly returning cached=True on fresh probe -> scope becomes "cached", FAIL closed!
        class _AlwaysCachedPipeTransport(harness._OfflineMiniCpmOPipeTransport):
            def _register_pic(self, key: int, width: int, height: int, cap: int, transport_tag: str) -> bytes:
                raw = super()._register_pic(key, width, height, cap, transport_tag).decode("ascii")
                if " cached " not in raw:
                    raw = raw.replace(" chunks=", " cached chunks=")
                return raw.encode("ascii")

        def _good_http(_req):
            return 200, {
                "choices": [{"message": {"content": good_text}}],
                "usage": {"prompt_tokens": 600, "completion_tokens": 20},
                "vision_meta": {"effective_max_slice_nums": 9, "rows": 578, "cached": False},
            }, {}

        httpd3, th3, url3 = _start_minimal_http_json_server(_good_http)
        cli3 = bv.EnginePipeClient(["stub"], transport=_AlwaysCachedPipeTransport(token_hint_by_cap=hints), vision_framing="minicpmo5")
        try:
            sb3 = harness.run_suite_b_795_per_cap(cli3, server_url=url3, caps=(9,), stream_http=False)
        finally:
            cli3.close()
            httpd3.shutdown()
            th3.join(timeout=3.0)
            httpd3.server_close()

        self.assertFalse(sb3["ok"])
        pipe_cached = [c["records"][0] for c in sb3["cohorts"] if c["transport"] == "pipe_I"]
        self.assertTrue(all(r["scope"] == "cached" and not r["gates"]["cache_match_ok"] for r in pipe_cached))

    def test_796_suite_c_live_refuses_synthetic_sha_and_fails_closed_without_native_cache(self) -> None:
        # 1. Calling Suite C with allow_synthetic_mock=False and no client raises ValueError
        with self.assertRaises(ValueError):
            harness.run_suite_c_w75m5m_video_matrix(n_frames=2, width=448, height=448, client=None, allow_synthetic_mock=False)

        # 2. Live client lacking native exact_slice_cache executes real engine calls and FAILS CLOSED (never SHA mock!)
        cli = bv.EnginePipeClient(["stub"], transport=harness._OfflineMiniCpmOPipeTransport(), vision_framing="minicpmo5")
        try:
            res_live = harness.run_suite_c_w75m5m_video_matrix(
                n_frames=2, width=448, height=448, client=cli, allow_synthetic_mock=False
            )
        finally:
            cli.close()
        self.assertEqual(res_live["mode"], "live_engine")
        self.assertFalse(res_live["uses_synthetic_mock"])
        self.assertFalse(res_live["native_slice_cache_supported"])
        self.assertFalse(res_live["ok"])
        self.assertIn("exact_slice_cache", res_live["unsupported_reason"])

        # 3. Offline policy mock explicitly marks uses_synthetic_mock=True
        res_mock = harness.run_suite_c_w75m5m_video_matrix(n_frames=2, width=448, height=448, allow_synthetic_mock=True)
        self.assertTrue(res_mock["uses_synthetic_mock"])
        self.assertEqual(res_mock["mode"], "offline_policy_mock")

    def test_796_suite_d_live_remote_multiframe_ws_protocol_end_to_end(self) -> None:
        # 1. Refuses offline stub when allow_offline_stub=False
        with self.assertRaises(ValueError):
            harness.run_suite_d_796_realtime_ws(server_url=None, allow_offline_stub=False)

        # 2. Exercise the FULL live remote WS client against real in-process universal_server.py
        tok = harness._OfflineMiniCpmOTokenizer()
        eng = harness._OfflinePoolEngine(
            worker_id="mco-w75m5m-live-ws-0",
            pid=9301,
            tok=tok,
            max_cache_pictures=16,  # holds active multi-frame session window cleanly
        )

        def _adapter_factory(sid: str) -> ovp.OmniVideoCallbacks:
            return us.MiniCpmOEngineVideoAdapter(session_id=sid, engine=eng, tok=tok).as_callbacks()

        httpd, th, addr, voice, _pool = harness._start_offline_universal_server(
            eng, omni_video_pipeline_factory=_adapter_factory
        )
        try:
            res = harness.run_suite_d_796_realtime_ws(
                server_url=f"http://{addr}",
                allow_offline_stub=False,
                engine_inspector=eng,
            )
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            voice.close()

        self.assertEqual(res["mode"], "live_remote")
        self.assertFalse(res["uses_synthetic_mock"])
        self.assertTrue(res["cancel_verified"], res)
        self.assertTrue(res["reset_isolation_verified"], res)
        self.assertTrue(res["ok"], res)
        self.assertEqual(
            res["checks"]["response_cancellation_and_recovery"]["cancel_turn_status"],
            "cancelled",
        )
        self.assertTrue(res["checks"]["ordered_frames_and_real_adapter_prefill"]["consumed_registered_ids_ok"])
        self.assertTrue(res["checks"]["session_reset_epoch_isolation"]["reset_event_received"])
        self.assertTrue(res["checks"]["session_reset_epoch_isolation"]["negative_leakage_ok"])
        self.assertEqual(
            set(res["checks"].keys()),
            {
                "ordered_frames_and_real_adapter_prefill",
                "drop_stale_frame_backpressure",
                "response_cancellation_and_recovery",
                "session_reset_epoch_isolation",
                "audio_interleave_and_cache_turnover",
            },
        )
        for name, row in res["checks"].items():
            with self.subTest(check=name):
                self.assertTrue(row["ok"], row)

    def test_795_wave_dm_real_universal_server_http_and_sse_vision_telemetry(self) -> None:
        """End-to-end Suite B + headers/vision_meta/timings against real local universal_server.py."""
        ocr_fx = vf.generate_ocr_ui_frame(1920, 1080, seed=7951)
        photo_fx = vf.generate_photo_synthetic_frame(1920, 1080, seed=7952)
        all_toks = ocr_fx.expected_tokens + photo_fx.expected_tokens
        token_hints = {
            9: " ".join(all_toks),
            4: " ".join(all_toks).lower(),
            1: " ".join(all_toks).lower(),
        }
        tok = harness._OfflineMiniCpmOTokenizer()
        eng = harness._OfflinePoolEngine(
            worker_id="mco-wave-dm-http-0",
            pid=9401,
            tok=tok,
            token_hint_by_cap=token_hints,
            max_cache_pictures=32,
        )
        httpd, th, addr, voice, _pool = harness._start_offline_universal_server(eng)
        server_url = f"http://{addr}"

        try:
            # 1. Run Suite B with require_http_stage_telemetry=True in BOTH SSE and non-SSE modes!
            for stream_http in (True, False):
                with self.subTest(stream_http=stream_http):
                    # Fresh worker cache per mode so fresh-probe cache check stays clean
                    eng._host_cache.clear()
                    eng._host_cache_bytes = 0
                    cli = bv.EnginePipeClient(
                        ["stub"],
                        transport=harness._OfflineMiniCpmOPipeTransport(tok=tok, token_hint_by_cap=token_hints),
                        vision_framing="minicpmo5",
                    )
                    try:
                        sb = harness.run_suite_b_795_per_cap(
                            cli,
                            server_url=server_url,
                            caps=(1, 4, 9),
                            require_http_stage_telemetry=True,
                            stream_http=stream_http,
                        )
                    finally:
                        cli.close()

                    self.assertTrue(sb["ok"], sb)
                    self.assertTrue(sb["all_records_ok"])
                    self.assertTrue(sb["http_cap_scaling_ok"])
                    http_recs = [c["records"][0] for c in sb["cohorts"] if c["transport"] == "http"]
                    self.assertEqual(len(http_recs), 6)  # 3 caps x 2 fixtures
                    by_cap: dict[int, list[dict]] = {1: [], 4: [], 9: []}
                    for r in http_recs:
                        by_cap[r["cap"]].append(r)
                        self.assertEqual(r["observed_effective_cap"], r["cap"])
                        self.assertEqual(r["rows"], harness.EXPECTED_1080P_CAP_ROWS[r["cap"]])
                        self.assertEqual(r["chunks"], harness.EXPECTED_1080P_CAP_CHUNKS[r["cap"]])
                        self.assertIs(r["cached"], False)
                        # Worker did not emit vit_ms= -> vit_only_fps MUST remain None (zero guessing!)
                        self.assertIsNone(r["vit_gpu_ms"])
                        self.assertIsNone(r["vit_only_fps"])
                        # Real worker-measured encode, fed, ttft, and done timings MUST be populated!
                        self.assertIsNotNone(r["engine_encode_ms"])
                        self.assertIsNotNone(r["engine_encode_fps"])
                        self.assertIsNotNone(r["arrival_to_fed_ms"])
                        self.assertIsNotNone(r["raw_frame_e2e_fed_fps"])
                        self.assertIsNotNone(r["ttft_ms"])
                        self.assertIsNotNone(r["committed_turn_done_fps"])
                        self.assertTrue(r["gates"]["record_ok"], r["gates"])
                    # Verify prompt_tokens strictly grow with cap (66 < 246 < 578)
                    self.assertLess(by_cap[1][0]["prompt_tokens"], by_cap[4][0]["prompt_tokens"])
                    self.assertLess(by_cap[4][0]["prompt_tokens"], by_cap[9][0]["prompt_tokens"])

            # 2. Verify X-Arcane-Vision-* headers & cached=True propagation on repeat request
            data_url = harness._encode_minimal_ppm_data_url(ocr_fx.width, ocr_fx.height, ocr_fx.rgb_bytes)
            r_warm = harness._http_chat_vision_request(
                server_url,
                image_data_url=data_url,
                prompt="Repeat cached check",
                max_slice_nums=4,
                max_tokens=16,
                stream=True,
            )
            self.assertEqual(r_warm["headers"].get("x-arcane-max-slice-nums"), "4")
            self.assertEqual(r_warm["headers"].get("x-arcane-vision-rows"), "246")
            self.assertEqual(r_warm["headers"].get("x-arcane-vision-chunks"), "66,60,60,60")
            self.assertEqual(r_warm["headers"].get("x-arcane-vision-cached"), "1")
            self.assertIn("x-arcane-vision-encode-ms", r_warm["headers"])
            self.assertNotIn("x-arcane-vision-vit-ms", r_warm["headers"])
            self.assertIs(r_warm["vision_meta"].get("cached"), True)
            self.assertEqual(r_warm["vision_meta"].get("rows"), 246)
            self.assertIsNone(r_warm["vision_meta"].get("vit_gpu_ms"))

            # 3. Verify optional worker vit_ms= propagation when worker explicitly emits it
            orig_exchange = eng.exchange

            def _exchange_with_vit(cmd_bytes: bytes) -> bytes:
                out = orig_exchange(cmd_bytes)
                if out.startswith(b"@@IMG ") and b"vit_ms=" not in out:
                    out = out.rstrip(b"\n") + b" vit_ms=0.002\n"
                return out

            eng._host_cache.clear()
            eng._host_cache_bytes = 0
            eng.exchange = _exchange_with_vit  # type: ignore[method-assign]
            try:
                r_vit = harness._http_chat_vision_request(
                    server_url,
                    image_data_url=data_url,
                    prompt="Vit timer check",
                    max_slice_nums=1,
                    max_tokens=16,
                    stream=False,
                )
            finally:
                eng.exchange = orig_exchange  # type: ignore[method-assign]
            self.assertEqual(r_vit["vision_meta"].get("vit_gpu_ms"), 0.002)
            self.assertEqual(r_vit["timings"].get("vit_gpu_ms"), 0.002)
            self.assertEqual(r_vit["headers"].get("x-arcane-vision-vit-ms"), "0.0020")

            # 4. Text-only OpenAI /v1/chat/completions must NOT emit vision_meta or X-Arcane-Vision-*
            import http.client as _hc
            conn = _hc.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10.0)
            try:
                body = json.dumps({
                    "model": "MiniCPM-o-5.5",
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "Hello text only"}],
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                txt_doc = json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()
            self.assertEqual(resp.status, 200)
            self.assertNotIn("vision_meta", txt_doc)
            self.assertNotIn("timings", txt_doc)
            self.assertFalse(any(k.startswith("x-arcane-vision-") for k in hdrs))
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            voice.close()

    def test_wave_dq_797_default_require_shm_pipe_only_labeling_and_per_cap_continuation(self) -> None:
        """#797 residual: default require_shm=True fails closed without SHM; pipe-only labels IS/SR unqualified."""
        class _NoShmTransport(harness._OfflineMiniCpmOPipeTransport):
            def __init__(self) -> None:
                super().__init__(token_hint_by_cap={1: "cap1_body", 4: "cap4_body", 9: "cap9_body"})
                self._out_q[0] = (
                    b"@@CAP vision=1 vision_chunks=1 vision_framing=minicpmo5 max_slice_nums=1 shm_ring=0 g2=1\n"
                )

        for mode, kwargs, expect_ok in (
            ("default", {}, False),
            ("pipe_only", {"require_shm": False, "expected_continuation_by_cap": {1: "cap1_body", 4: "cap4_body", 9: "cap9_body"}}, True),
            ("wrong_cont", {"require_shm": False, "expected_continuation_by_cap": {1: "MISSING_EXPECTED_TOKEN"}}, False),
        ):
            cli = bv.EnginePipeClient(["stub"], transport=_NoShmTransport(), vision_framing="minicpmo5")
            try:
                res = harness.run_suite_a_797_protocol(cli, **kwargs)
            finally:
                cli.close()
            if mode == "default":
                self.assertFalse(res["ok"])
                self.assertFalse(res["shm_qualified"])
                self.assertEqual(res["qualification_level"], "pipe_only")
                self.assertEqual(res["shm_is_sr_status"], "unqualified_missing_shm")
            elif mode == "pipe_only":
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["qualification_level"], "pipe_only")
                self.assertEqual(res["shm_is_sr_status"], "unqualified_missing_shm")
            else:
                self.assertFalse(res["ok"])

    def test_wave_dq_795_isolated_nonempty_good_content_with_partial_telemetry_fails_closed(self) -> None:
        """#795 residual: nonempty valid-OCR response with partial timings (only prompt_ms) MUST fail closed."""
        ocr_fx = vf.generate_ocr_ui_frame(1920, 1080, seed=7951)
        photo_fx = vf.generate_photo_synthetic_frame(1920, 1080, seed=7952)
        good_text = " ".join(ocr_fx.expected_tokens + photo_fx.expected_tokens)
        hints = {9: good_text, 4: good_text, 1: good_text}

        # Valid nonempty OCR text + wall_ms + partial timings (`prompt_ms` ONLY — no arrival_to_fed_ms,
        # no vision_encode_ms, no cap/chunks/rows/cached, no usage.prompt_tokens!)
        def _partial_telemetry_good_text(_req):
            return 200, {
                "choices": [{"message": {"content": good_text}}],
                "timings": {"prompt_ms": 12.5},
            }, {}

        httpd, th, url = _start_minimal_http_json_server(_partial_telemetry_good_text)
        cli = bv.EnginePipeClient(
            ["stub"],
            transport=harness._OfflineMiniCpmOPipeTransport(token_hint_by_cap=hints),
            vision_framing="minicpmo5",
        )
        try:
            sb = harness.run_suite_b_795_per_cap(cli, server_url=url, caps=(1, 9), stream_http=False)
        finally:
            cli.close()
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()

        self.assertFalse(sb["ok"])
        self.assertFalse(sb["http_stage_telemetry_qualified"])
        self.assertFalse(sb["http_cap_scaling_ok"])
        http_recs = [c["records"][0] for c in sb["cohorts"] if c["transport"] == "http"]
        self.assertEqual(len(http_recs), 4)
        for r in http_recs:
            self.assertTrue(r["gates"]["quality_ok"])  # Isolated: content quality PASSED!
            self.assertIsNone(r["arrival_to_fed_ms"])  # prompt_ms MUST NOT substitute for arrival_to_fed_ms!
            self.assertIsNone(r["cached"])
            self.assertFalse(r["gates"]["cache_match_ok"])  # Unknown cached=None MUST FAIL!
            self.assertFalse(r["gates"]["cap_match_ok"])
            self.assertFalse(r["gates"]["telemetry_ok"])
            self.assertFalse(r["gates"]["record_ok"])

    def test_wave_dq_796_suite_c_marker_present_with_zero_cache_ops_fails_closed(self) -> None:
        """#796 residual: engine advertising exact_slice_cache=1 without real cache hits MUST fail closed."""
        class _FakeMarkerNoCacheTransport(harness._OfflineMiniCpmOPipeTransport):
            def __init__(self) -> None:
                super().__init__()
                self._out_q[0] = (
                    b"@@CAP vision=1 vision_chunks=1 vision_framing=minicpmo5 max_slice_nums=1 "
                    b"shm_ring=1 exact_slice_cache=1 g2=1\n"
                )

            def _register_pic(self, key: int, width: int, height: int, cap: int, transport_tag: str) -> bytes:
                # Never cache: always drop existing entry so cached flag is never emitted!
                self._cache.pop(key, None)
                return super()._register_pic(key, width, height, cap, transport_tag)

        class _RealMarkerAndCacheTransport(harness._OfflineMiniCpmOPipeTransport):
            def __init__(self) -> None:
                super().__init__()
                self._out_q[0] = (
                    b"@@CAP vision=1 vision_chunks=1 vision_framing=minicpmo5 max_slice_nums=1 "
                    b"shm_ring=1 exact_slice_cache=1 g2=1\n"
                )

        cli_fake = bv.EnginePipeClient(["stub"], transport=_FakeMarkerNoCacheTransport(), vision_framing="minicpmo5")
        try:
            res_fake = harness.run_suite_c_w75m5m_video_matrix(
                n_frames=2, width=448, height=448, client=cli_fake, allow_synthetic_mock=False
            )
        finally:
            cli_fake.close()

        self.assertTrue(res_fake["native_slice_cache_supported"])
        self.assertFalse(res_fake["native_slice_cache_verified"])
        self.assertEqual(res_fake["exact_cache_measured_hits"], 0)
        self.assertEqual(len(res_fake["cohorts"]), 3)
        self.assertFalse(res_fake["ok"])
        self.assertIn("0 measured cache hits", res_fake["unsupported_reason"])

        cli_real = bv.EnginePipeClient(["stub"], transport=_RealMarkerAndCacheTransport(), vision_framing="minicpmo5")
        try:
            res_real = harness.run_suite_c_w75m5m_video_matrix(
                n_frames=2, width=448, height=448, client=cli_real, allow_synthetic_mock=False
            )
        finally:
            cli_real.close()

        self.assertTrue(res_real["native_slice_cache_supported"])
        self.assertTrue(res_real["native_slice_cache_verified"])
        self.assertFalse(res_real["per_slice_cache_verified"])
        self.assertEqual(res_real["cache_granularity"], "whole_image_key_repeat")
        self.assertEqual(res_real["parity_basis"], "rows_chunks_token_ids")
        self.assertIsNone(res_real["cohorts"][1]["summary"]["memcmp_parity_vs_full_all_frames"])
        self.assertTrue(res_real["cohorts"][1]["summary"]["rows_chunks_token_parity_vs_full"])
        self.assertEqual(res_real["exact_cache_measured_hits"], 2)
        self.assertTrue(res_real["exact_cache_parity_ok"])
        self.assertEqual(len(res_real["cohorts"]), 3)
        self.assertTrue(res_real["ok"])

    def test_wave_dt_796_suite_d_absent_inspector_reports_unknown_and_not_proven(self) -> None:
        """#796 residual: live Suite D without engine_inspector reports unknown/unverified prompt-ID proof."""
        tok = harness._OfflineMiniCpmOTokenizer()
        eng = harness._OfflinePoolEngine(
            worker_id="mco-w75m5m-live-ws-no-insp",
            pid=9302,
            tok=tok,
            max_cache_pictures=16,
        )

        def _adapter_factory(sid: str) -> ovp.OmniVideoCallbacks:
            return us.MiniCpmOEngineVideoAdapter(session_id=sid, engine=eng, tok=tok).as_callbacks()

        httpd, th, addr, voice, _pool = harness._start_offline_universal_server(
            eng, omni_video_pipeline_factory=_adapter_factory
        )
        from unittest import mock
        try:
            # Simulate an older server that omits `arcane.video_prompt` telemetry with no local engine_inspector:
            # harness MUST still fail closed (unknown / not proven, never fabricated!).
            with mock.patch.object(harness, "_extract_video_prompt_telemetry", return_value=None):
                res = harness.run_suite_d_796_realtime_ws(
                    server_url=f"http://{addr}",
                    allow_offline_stub=False,
                    engine_inspector=None,
                )
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            voice.close()

        self.assertTrue(res["cancel_verified"])
        self.assertTrue(res["reset_isolation_verified"])
        self.assertFalse(res["prompt_id_proof_verified"])
        self.assertIsNone(res["checks"]["ordered_frames_and_real_adapter_prefill"]["consumed_registered_ids_ok"])
        self.assertIsNone(res["checks"]["session_reset_epoch_isolation"]["negative_leakage_ok"])


class TestWaveFAW75M5MPolicyAndTelemetry(unittest.TestCase):
    """Wave FA: 3 video policies, default=full invariant, Wave 7 slice-cache telemetry, clean pre-W7 degradation."""

    def test_default_is_full_and_adaptive_overview_alias_and_shm_wire_flag(self) -> None:
        from arcane.serve import vision_shm_ring as vshm

        # 1. Default policy MUST strictly be `full` (max_slice_nums=9, lossless fresh full-detail)
        default_cfg = ovp.OmniVideoPolicyConfig()
        self.assertEqual(default_cfg.policy, ovp.POLICY_FULL)
        self.assertEqual(default_cfg.default_max_slice_nums, 9)
        self.assertTrue(default_cfg.to_public_dict()["is_fresh_full_detail"])

        # 2. `adaptive_overview` is accepted cleanly as an opt-in alias for adaptive overview + keyframes
        adap_cfg = ovp.OmniVideoPolicyConfig.from_dict(
            {"policy": "adaptive_overview", "keyframe_interval_frames": 3}
        )
        self.assertEqual(adap_cfg.policy, ovp.POLICY_ADAPTIVE)
        self.assertEqual(adap_cfg.default_max_slice_nums, 1)
        self.assertEqual(adap_cfg.keyframe_interval_frames, 3)
        self.assertFalse(adap_cfg.to_public_dict()["is_fresh_full_detail"])

        # 3. SHM IS wire command omits slice_cache=1 by default and appends it ONLY when opt-in slice_cache=True
        lease = vshm.ShmRingSlotLease(
            ring_name="arc_vshm_test", slot_index=0, seq=1, owner=vshm.SLOT_READY,
            pixel_format=vshm.PIXEL_FMT_RGB24, width=64, height=64, byte_len=64 * 64 * 3,
            frame_key=42, timestamp_us=1000, max_slice_nums=9,
        )
        self.assertEqual(vshm.format_shm_image_command(lease), "IS 42 0 1 64 64 12288\n")
        self.assertEqual(
            vshm.format_shm_image_command(lease, slice_cache=True),
            "IS 42 0 1 64 64 12288 slice_cache=1\n",
        )
        lease_ms1 = vshm.ShmRingSlotLease(
            ring_name="arc_vshm_test", slot_index=1, seq=2, owner=vshm.SLOT_READY,
            pixel_format=vshm.PIXEL_FMT_RGB24, width=64, height=64, byte_len=64 * 64 * 3,
            frame_key=43, timestamp_us=2000, max_slice_nums=1,
        )
        self.assertEqual(
            vshm.format_shm_image_command(lease_ms1, slice_cache=True),
            "IS 43 1 2 64 64 12288 max_slices=1 slice_cache=1\n",
        )

    def test_realtime_ws_video_policies_adaptive_keyframe_hd_and_slice_cache_degradation(self) -> None:
        import base64
        from arcane.serve import ws_stdlib as ws_mod

        def _connect_ws(addr: str, path: str) -> tuple[Any, dict]:
            conn = ws_mod.ws_connect(f"ws://{addr}{path}", protocols=("realtime",), timeout=5.0)
            first = json.loads(conn.recv(5.0))
            return conn, first

        def _wait_event(conn: Any, event_type: str, max_reads: int = 30) -> dict:
            for _ in range(max_reads):
                msg = json.loads(conn.recv(5.0))
                if msg.get("type") == event_type:
                    return msg
                if msg.get("type") == "error":
                    raise AssertionError(f"Unexpected WS error while waiting for {event_type}: {msg}")
            raise TimeoutError(f"Did not receive {event_type}")

        tok = harness._OfflineMiniCpmOTokenizer()
        eng = harness._OfflinePoolEngine(worker_id="mco-wavefa-ws-0", pid=9501, tok=tok, max_cache_pictures=16)
        # Pre-Wave-7 C++ worker: NO exact_slice_cache capability yet.
        self.assertFalse(us._worker_supports_exact_slice_cache(eng))

        def _adapter_factory(sid: str) -> ovp.OmniVideoCallbacks:
            return us.MiniCpmOEngineVideoAdapter(session_id=sid, engine=eng, tok=tok).as_callbacks()

        httpd, th, addr, voice, _pool = harness._start_offline_universal_server(
            eng, omni_video_pipeline_factory=_adapter_factory
        )
        rgb_small = bytes([12, 34, 56] * (64 * 64))
        rgb_b64 = base64.b64encode(rgb_small).decode("ascii")
        try:
            # 1) Invalid ?video_policy=bogus rejected with HTTP 400 before WS upgrade!
            with self.assertRaises(Exception) as ctx_400:
                _connect_ws(addr, "/v1/realtime?video_policy=bogus")
            self.assertIn("400", str(ctx_400.exception))

            # 2) Default /v1/realtime (no video_policy query) -> strictly `full`, max_slice_nums=9
            c_def, created_def = _connect_ws(addr, "/v1/realtime")
            try:
                self.assertEqual(created_def["type"], "session.created")
                v_def = created_def["session"]["video"]
                self.assertEqual(v_def["policy"], "full")
                self.assertEqual(v_def["max_slice_nums"], 9)
                self.assertTrue(v_def["is_fresh_full_detail"])
            finally:
                c_def.close(timeout=1.0)

            # 3) ?video_policy=adaptive_overview + periodic keyframe + explicit request_hd escalation
            c_adap, created_adap = _connect_ws(addr, "/v1/realtime?video_policy=adaptive_overview")
            try:
                self.assertEqual(created_adap["session"]["video"]["policy"], "adaptive")
                self.assertEqual(created_adap["session"]["video"]["max_slice_nums"], 1)
                c_adap.send(json.dumps({
                    "type": "session.update",
                    "session": {"video": {"policy": "adaptive_overview", "keyframe_interval_frames": 3}},
                }))
                upd = _wait_event(c_adap, "session.updated")
                self.assertEqual(upd["session"]["video"]["keyframe_interval_frames"], 3)

                observed_caps: list[tuple[int, bool, str]] = []
                for idx in range(1, 5):
                    if idx == 4:
                        c_adap.send(json.dumps({"type": "input_video_buffer.request_hd", "reason": "user_zoom"}))
                        _wait_event(c_adap, "input_video_buffer.hd_requested")
                    c_adap.send(json.dumps({
                        "type": "input_video_buffer.append",
                        "width": 64,
                        "height": 64,
                        "timestamp_ms": idx * 100,
                        "rgb_base64": rgb_b64,
                    }))
                    proc = _wait_event(c_adap, "input_video_buffer.processed")
                    observed_caps.append((proc["max_slice_nums"], proc["is_hd_frame"], proc["hd_reason"]))
                # Frames 1, 2 = overview (cap=1); frame 3 = periodic keyframe (cap=9); frame 4 = on-demand HD (cap=9)!
                self.assertEqual([x[0] for x in observed_caps], [1, 1, 9, 9])
                self.assertEqual([x[1] for x in observed_caps], [False, False, True, True])
                self.assertEqual(observed_caps[3][2], "user_zoom")
            finally:
                c_adap.close(timeout=1.0)

            # 4) ?video_policy=exact_slice_cache pre-Wave-7 C++: degrades cleanly, NO slice_cache=1 on wire!
            eng.commands.clear()
            c_pre, created_pre = _connect_ws(addr, "/v1/realtime?video_policy=exact_slice_cache")
            try:
                self.assertEqual(created_pre["session"]["video"]["policy"], "exact_slice_cache")
                c_pre.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 64,
                    "height": 64,
                    "timestamp_ms": 100,
                    "rgb_base64": rgb_b64,
                }))
                proc_pre = _wait_event(c_pre, "input_video_buffer.processed")
                self.assertIs(proc_pre["engine_slice_cache_supported"], False)
                self.assertIsNone(proc_pre["engine_slice_hits"])
                self.assertIsNone(proc_pre["engine_slice_misses"])
                self.assertFalse(any("slice_cache=1" in cmd for cmd in eng.commands))
            finally:
                c_pre.close(timeout=1.0)

            # 5) Wave 7 C++ active (exact_slice_cache=1 + @@IMG slice_hits=6 slice_misses=3 slice_cache_ms=0.4500)
            eng.capabilities["exact_slice_cache"] = "1"
            orig_exchange = eng.exchange

            def _w7_exchange(cmd_bytes: bytes) -> bytes:
                out = orig_exchange(cmd_bytes)
                if b"slice_cache=1" in cmd_bytes and out.startswith(b"@@IMG "):
                    out = out.rstrip(b"\n") + b" slice_hits=6 slice_misses=3 slice_total=9 slice_cache_ms=0.4500\n"
                return out

            eng.commands.clear()
            eng.exchange = _w7_exchange  # type: ignore[method-assign]
            try:
                c_w7, _ = _connect_ws(addr, "/v1/realtime?video_policy=exact_slice_cache")
                try:
                    c_w7.send(json.dumps({
                        "type": "input_video_buffer.append",
                        "width": 64,
                        "height": 64,
                        "timestamp_ms": 100,
                        "rgb_base64": rgb_b64,
                    }))
                    proc_w7 = _wait_event(c_w7, "input_video_buffer.processed")
                    self.assertTrue(any("slice_cache=1" in cmd for cmd in eng.commands))
                    self.assertIs(proc_w7["engine_slice_cache_supported"], True)
                    self.assertEqual(proc_w7["engine_slice_hits"], 6)
                    self.assertEqual(proc_w7["engine_slice_misses"], 3)
                    self.assertEqual(proc_w7["engine_slice_cache_ms"], 0.45)
                    self.assertEqual(proc_w7["cached_slices"], 6)
                    self.assertEqual(proc_w7["total_slices"], 9)
                    self.assertEqual(proc_w7["scope_label"], ovp.SCOPE_EXACT_SLICE_CACHE_LOSSLESS)
                    self.assertFalse(proc_w7["is_fresh_full_detail"])
                finally:
                    c_w7.close(timeout=1.0)
            finally:
                eng.exchange = orig_exchange  # type: ignore[method-assign]
                eng.capabilities.pop("exact_slice_cache", None)
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            voice.close()

    def test_http_vision_policy_headers_and_slice_cache_telemetry(self) -> None:
        # Full default picture (cap=9, uncached, pre-W7)
        pic_full = us._RegisteredPicture(
            range(300000, 300578), chunks=(66, 64, 64, 64, 64, 64, 64, 64, 64),
            cached=False, encode_seconds=0.05, key=101, max_slice_nums=9,
        )
        meta_f, hdrs_f = us._build_http_vision_telemetry([pic_full])
        self.assertEqual(meta_f["vision_policy"], "full")
        self.assertEqual(meta_f["scope_label"], "fresh_full_detail")
        self.assertEqual(hdrs_f["X-Arcane-Vision-Policy"], "full")
        self.assertIsNone(meta_f["slice_cache_hits"])
        self.assertNotIn("X-Arcane-Vision-Slice-Hits", hdrs_f)

        # Adaptive overview (cap=1)
        pic_ov = us._RegisteredPicture(
            range(300000, 300066), chunks=(66,), cached=False, encode_seconds=0.01, key=102, max_slice_nums=1,
        )
        meta_o, hdrs_o = us._build_http_vision_telemetry([pic_ov])
        self.assertEqual(meta_o["vision_policy"], "adaptive_overview")
        self.assertEqual(meta_o["scope_label"], "overview_ms1")
        self.assertEqual(hdrs_o["X-Arcane-Vision-Policy"], "adaptive_overview")

        # Wave 7 exact_slice_cache counters parsed directly from @@IMG reply
        eng_stub = harness._OfflinePoolEngine(worker_id="mco-parse-w7", pid=9502)
        eng_stub.capabilities["exact_slice_cache"] = "1"
        reply = b"@@IMG 77 578 300000 0.0120 chunks=66,64,64,64,64,64,64,64,64 vit_ms=8.5 slice_hits=6 slice_misses=3 slice_total=9 slice_cache_ms=0.35".split()
        pic_sc = us._picture_ids(eng_stub, reply, 77, "picture", max_slice_nums=9)
        self.assertEqual(pic_sc.slice_hits, 6)
        self.assertEqual(pic_sc.slice_misses, 3)
        self.assertEqual(pic_sc.slice_total, 9)
        self.assertEqual(pic_sc.slice_cache_ms, 0.35)
        meta_sc, hdrs_sc = us._build_http_vision_telemetry([pic_sc])
        self.assertEqual(meta_sc["vision_policy"], "exact_slice_cache")
        self.assertEqual(meta_sc["scope_label"], "exact_slice_cache_lossless")
        self.assertEqual(meta_sc["slice_cache_hits"], 6)
        self.assertEqual(meta_sc["slice_cache_misses"], 3)
        self.assertEqual(meta_sc["slice_cache_ms"], 0.35)
        self.assertEqual(hdrs_sc["X-Arcane-Vision-Policy"], "exact_slice_cache")
        self.assertEqual(hdrs_sc["X-Arcane-Vision-Slice-Hits"], "6")
        self.assertEqual(hdrs_sc["X-Arcane-Vision-Slice-Misses"], "3")

    def test_suite_c_live_wave7_per_slice_temporal_cache_and_v211_cohort_audit(self) -> None:
        tools_dir = str(REPO_ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import v211_receipt_audit as audit

        # Run live-mode Suite C against Wave 7 per-slice exact_slice_cache=1 engine stub (8 frames, 1080p!)
        tr = harness._OfflineMiniCpmOPipeTransport(enable_exact_slice_cache=True)
        cli = bv.EnginePipeClient(["stub"], transport=tr, vision_framing="minicpmo5")
        try:
            self.assertTrue(cli.supports_exact_slice_cache)
            res = harness.run_suite_c_w75m5m_video_matrix(
                n_frames=8, width=1920, height=1080, client=cli, allow_synthetic_mock=False
            )
        finally:
            cli.close()

        self.assertTrue(res["ok"], res)
        self.assertEqual(res["mode"], "live_engine")
        self.assertFalse(res["uses_synthetic_mock"])
        self.assertTrue(res["native_slice_cache_verified"])
        self.assertTrue(res["per_slice_cache_verified"])
        self.assertEqual(res["cache_granularity"], "per_slice_temporal")
        self.assertGreater(res["exact_cache_measured_hits"], 0)
        self.assertTrue(res["exact_cache_parity_ok"])

        # Verify adaptive_overview cohort exercises overview (cap=1) + periodic keyframes (0,4) + on-demand HD (6)
        adap_cohort = next(c for c in res["cohorts"] if c["policy"] == "adaptive_overview")
        adap_caps = [r["max_slice_nums"] for r in adap_cohort["records"]]
        self.assertEqual(adap_caps, [9, 1, 1, 1, 9, 1, 9, 1])
        self.assertEqual(adap_cohort["summary"]["overview_frames"], 5)
        self.assertEqual(adap_cohort["summary"]["hd_keyframe_frames"], 3)

        # Verify v211_receipt_audit #790 list-cohort check PASSES on clean Suite C and FAILS on mixed/tampered!
        checked, n_chk, findings = audit.check_vision_cohorts("results/minicpmo55-w75m5m-live.json", res)
        self.assertTrue(checked)
        self.assertGreaterEqual(n_chk, 3)
        self.assertEqual(findings, [])

        tampered = json.loads(json.dumps(res))
        tampered["cohorts"][0]["records"][0]["cached"] = True  # fresh_full_detail contaminated with cached!
        tampered["cohorts"][1]["records"][0]["policy"] = "full"  # mixed policy inside exact_slice_cache cohort!
        _, _, f_tamp = audit.check_vision_cohorts("results/minicpmo55-w75m5m-tampered.json", tampered)
        self.assertGreaterEqual(len(f_tamp), 2)

    def test_wave_gk_blockers_1_to_4_key_bounds_sequential_phases_thinking_off_and_ws_prompt_telemetry(self) -> None:
        # Blocker #4: _derive_cap_key() strictly fits locked b70_engine.cpp int key contract [1, 2^30-2]
        max_key = (1 << 30) - 2
        seen_keys: set[int] = set()
        for salt in range(200):
            for cap in (1, 4, 9):
                k = harness._derive_cap_key("deadbeef" * 8, cap, salt=salt)
                self.assertGreaterEqual(k, 1)
                self.assertLessEqual(k, max_key)
                seen_keys.add(k)
        self.assertEqual(len(seen_keys), 600)
        # Stub enforces locked b70_engine.cpp key bounds too
        tr_bounds = harness._OfflineMiniCpmOPipeTransport()
        tr_bounds.write(f"I {(1 << 31) + 5} 64 64 /dev/null\n".encode("ascii"))
        # Drain CAP + READY first, then read error reply
        _ = tr_bounds.readline_bytes()
        _ = tr_bounds.readline_bytes()
        self.assertIn(b"@@ERR bad_request I:", tr_bounds.readline_bytes())

        # Blocker #3: Pipe prompt disable_thinking=True appends <think>\n\n</think>\n\n; HTTP payload sets enable_thinking=False
        ocr_fx = vf.generate_ocr_ui_frame(1920, 1080, seed=7951)
        photo_fx = vf.generate_photo_synthetic_frame(1920, 1080, seed=7952)
        token_hints = {
            9: " ".join(ocr_fx.expected_tokens + photo_fx.expected_tokens),
            4: " ".join(ocr_fx.expected_tokens[: max(1, len(ocr_fx.expected_tokens) // 2)] + photo_fx.expected_tokens[:2]),
            1: " ".join(ocr_fx.expected_tokens[:2] + photo_fx.expected_tokens[:1]),
        }
        tok = harness._OfflineMiniCpmOTokenizer()
        ring_reg: dict[str, Any] = {}

        def _ring_factory(*, slot_count: int, slot_payload_bytes: int) -> bv._InMemoryShmRing:
            r = bv._InMemoryShmRing(slot_count=slot_count, slot_payload_bytes=slot_payload_bytes)
            ring_reg[r.name] = r
            return r

        # Blocker #1: Sequential Phase 1 (pipe only) -> close -> Phase 2 (HTTP only) -> combine_suite_b_results()
        tr_pipe = harness._OfflineMiniCpmOPipeTransport(tok=tok, ring_registry=ring_reg, token_hint_by_cap=token_hints)
        cli = bv.EnginePipeClient(["stub"], transport=tr_pipe, vision_framing="minicpmo5")
        try:
            ids_nothink = harness._wrap_minicpmo_prompt_ids(
                cli, {"first_id": 300000, "rows": 66, "chunk_counts": [66]}, "OCR", disable_thinking=True
            )
            self.assertIn(151667, ids_nothink)  # <think>
            self.assertIn(151668, ids_nothink)  # </think>
            b_pipe = harness.run_suite_b_795_per_cap(
                cli, server_url=None, caps=(1, 4, 9), ring_factory=_ring_factory, max_tokens=64, disable_thinking=True
            )
            self.assertTrue(b_pipe["ok"], b_pipe)
            self.assertEqual(b_pipe["qualification_level"], "pipe_phase_only")
            self.assertEqual(len(b_pipe["cohorts"]), 12)  # 2 pipe transports * 3 caps * 2 fixtures
        finally:
            cli.close()

        # Verify --manage-server command builder produces valid universal_server.py flags
        ns = harness.argparse.Namespace(
            engine=Path("arcane/build/arcane"),
            model=Path("MiniCPM-o-5_5-Q4_K_M.gguf"),
            vision=Path("MiniCPM-o-5_5-vision-F16.gguf"),
            cards="0",
            ctx=8192,
            mode_quality="balanced",
            voice_server=None,
        )
        srv_cmd = harness._build_managed_server_cmd(ns, 18999)
        self.assertIn("--engine-bin", srv_cmd)
        self.assertIn("--vision", srv_cmd)
        self.assertIn("18999", srv_cmd)

        # Phase 2: HTTP Suite B + Live Remote Suite D WITHOUT engine_inspector (Blocker #2!)
        eng = harness._OfflinePoolEngine(
            worker_id="mco-wavegk-srv-0", pid=9601, tok=tok, token_hint_by_cap=token_hints, max_cache_pictures=16
        )

        def _adapter_factory(sid: str) -> ovp.OmniVideoCallbacks:
            return us.MiniCpmOEngineVideoAdapter(session_id=sid, engine=eng, tok=tok).as_callbacks()

        httpd, th, addr, voice, _pool = harness._start_offline_universal_server(
            eng, omni_video_pipeline_factory=_adapter_factory
        )
        try:
            b_http = harness.run_suite_b_795_per_cap(
                None, server_url=f"http://{addr}", caps=(1, 4, 9), max_tokens=64, disable_thinking=True
            )
            self.assertTrue(b_http["ok"], b_http)
            self.assertEqual(len(b_http["cohorts"]), 6)  # 1 http transport * 3 caps * 2 fixtures
            b_merged = harness.combine_suite_b_results(b_pipe, b_http, require_http_stage_telemetry=True)
            self.assertTrue(b_merged["ok"], b_merged)
            self.assertEqual(b_merged["qualification_level"], "full")
            self.assertTrue(b_merged["sequential_vram_phases"])
            self.assertEqual(len(b_merged["cohorts"]), 18)

            # Blocker #2: pure remote WS call (engine_inspector=None!) MUST prove prompt_id_proof_verified=True
            # via server-emitted `arcane.video_prompt` telemetry!
            d_live = harness.run_suite_d_796_realtime_ws(
                server_url=f"http://{addr}", allow_offline_stub=False, engine_inspector=None
            )
            self.assertTrue(d_live["ok"], d_live)
            self.assertTrue(d_live["cancel_verified"], d_live)
            self.assertTrue(d_live["reset_isolation_verified"], d_live)
            self.assertTrue(d_live["prompt_id_proof_verified"], d_live)
            self.assertTrue(d_live["checks"]["ordered_frames_and_real_adapter_prefill"]["consumed_registered_ids_ok"])
            self.assertTrue(d_live["checks"]["session_reset_epoch_isolation"]["negative_leakage_ok"])
            self.assertIsNotNone(d_live["checks"]["ordered_frames_and_real_adapter_prefill"]["video_prompt_telemetry_turn1"])
            self.assertIsNotNone(d_live["checks"]["session_reset_epoch_isolation"]["video_prompt_telemetry_post_reset"])
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            voice.close()

    def test_pipe_fed_and_gen_accepts_eos_line_before_done(self) -> None:
        # b70_engine emits `@@EOS <id>` before `@@DONE` when generation reaches EOS (e.g. OCR with disable_thinking).
        tok = harness._OfflineMiniCpmOTokenizer()
        tr = harness._OfflineMiniCpmOPipeTransport(tok=tok, token_hint_by_cap={9: "ARCANE_OK"})
        orig_write = tr.write

        def _write_with_eos(data: bytes) -> None:
            orig_write(data)
            if data.startswith(b"G "):
                # Insert `@@EOS 248046` immediately before `@@DONE ...`
                q = list(tr._out_q)
                if q and q[-1].startswith(b"@@DONE"):
                    q.insert(-1, b"@@EOS 248046\n")
                    tr._out_q.clear()
                    tr._out_q.extend(q)

        tr.write = _write_with_eos  # type: ignore[method-assign]
        cli = bv.EnginePipeClient(["stub"], transport=tr, vision_framing="minicpmo5")
        try:
            gen = harness._pipe_fed_and_gen(cli, [100, 101], max_tokens=16, reset_first=True)
            self.assertEqual(gen["eos_token_id"], 248046)
            self.assertIn("ARCANE_OK", gen["text"])
            self.assertGreater(gen["first_token_ms"], 0.0)
        finally:
            cli.close()

    def test_wave_gn_hex_pipe_decode_and_suite_b_fixture_aware_quality_gate(self) -> None:
        tools_dir = str(REPO_ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import v211_receipt_audit as audit

        # 1. Verify _OfflineMiniCpmOPipeTransport emits `@@HEX ` (matching tokenizer_pipe.hpp:144)
        #    and _pipe_fed_and_gen decodes BOTH `@@HEX ` and legacy `@@TXT `.
        tok = harness._OfflineMiniCpmOTokenizer()
        tr_hex = harness._OfflineMiniCpmOPipeTransport(tok=tok, token_hint_by_cap={9: "ARCANE IDE OCR-1920X1080"})
        cli_hex = bv.EnginePipeClient(["stub"], transport=tr_hex, vision_framing="minicpmo5")
        try:
            gen_hex = harness._pipe_fed_and_gen(cli_hex, [100, 101], max_tokens=16, reset_first=True)
            self.assertIn("ARCANE IDE OCR-1920X1080", gen_hex["text"])
        finally:
            cli_hex.close()

        # 2. Realistic live Suite B replies:
        #    - cap=1/4 degraded OCR ("RIDE IOC=1320438800", ws_ci_recall=0)
        #    - cap=9 full-detail OCR ("ARCANE IDE OCR-1920X1080 CRC-0x9254 SEED=7951", ws_ci_recall > 0)
        #    - photo_synthetic honest no-text reply ("There are no visible strings in the provided image.", ws_ci_recall=0)
        ocr_fx = vf.generate_ocr_ui_frame(1920, 1080, seed=7951)
        real_cap_hints = {
            1: "RIDE IOC=1320438800 CRC=82634",
            4: "ARCANE IDE - OCR=1920x1080 CRC=0x3254",
            9: f"ARCANE IDE {ocr_fx.expected_tokens[0]} {ocr_fx.expected_tokens[1]}",
        }
        tr_b = harness._OfflineMiniCpmOPipeTransport(tok=tok, token_hint_by_cap=real_cap_hints)
        cli_b = bv.EnginePipeClient(["stub"], transport=tr_b, vision_framing="minicpmo5")
        try:
            sb_real = harness.run_suite_b_795_per_cap(cli_b, server_url=None, caps=(1, 4, 9), max_tokens=128)
        finally:
            cli_b.close()
        self.assertTrue(sb_real["ok"], sb_real)
        ocr_cap9 = next(c for c in sb_real["cohorts"] if c["transport"] == "pipe_I" and c["fixture"] == "ocr_ui" and c["cap"] == 9)
        ocr_cap1 = next(c for c in sb_real["cohorts"] if c["transport"] == "pipe_I" and c["fixture"] == "ocr_ui" and c["cap"] == 1)
        photo_cap9 = next(c for c in sb_real["cohorts"] if c["transport"] == "pipe_I" and c["fixture"] == "photo_synthetic" and c["cap"] == 9)
        self.assertGreater(ocr_cap9["summary"]["ws_ci_recall"], 0.0)
        self.assertGreaterEqual(ocr_cap9["summary"]["ws_ci_recall"], ocr_cap1["summary"]["ws_ci_recall"])
        self.assertEqual(photo_cap9["summary"]["ws_ci_recall"], 0.0)
        self.assertTrue(photo_cap9["records"][0]["gates"]["quality_ok"])

        # 3. ocr_ui at full detail (cap=9) with 0.0 recall MUST STILL FAIL CLOSED!
        tr_bad9 = harness._OfflineMiniCpmOPipeTransport(
            tok=tok, token_hint_by_cap={9: "There are no visible strings in the provided image."}
        )
        cli_bad9 = bv.EnginePipeClient(["stub"], transport=tr_bad9, vision_framing="minicpmo5")
        try:
            sb_bad9 = harness.run_suite_b_795_per_cap(cli_bad9, server_url=None, caps=(9,), max_tokens=128)
        finally:
            cli_bad9.close()
        self.assertFalse(sb_bad9["ok"])
        bad_ocr9 = next(c for c in sb_bad9["cohorts"] if c["transport"] == "pipe_I" and c["fixture"] == "ocr_ui" and c["cap"] == 9)
        ok_photo9 = next(c for c in sb_bad9["cohorts"] if c["transport"] == "pipe_I" and c["fixture"] == "photo_synthetic" and c["cap"] == 9)
        self.assertFalse(bad_ocr9["records"][0]["gates"]["quality_ok"])
        self.assertTrue(ok_photo9["records"][0]["gates"]["quality_ok"])

        # 4. v211_receipt_audit reconciles the realistic Suite B output with 0 discrepancies!
        self.assertIs(sb_real["uses_synthetic_mock"], True)  # offline transport
        live_like_b = dict(sb_real, uses_synthetic_mock=False)
        merged_live_b = harness.combine_suite_b_results(
            {"ok": True, "uses_synthetic_mock": False, "cohorts": sb_real["cohorts"][:2]},
            {"ok": True, "uses_synthetic_mock": False, "http_stage_telemetry_qualified": True, "http_cap_scaling_ok": True, "cohorts": sb_real["cohorts"][2:4]},
        )
        self.assertIs(merged_live_b["uses_synthetic_mock"], False)
        merged_mock_b = harness.combine_suite_b_results(
            {"ok": True, "uses_synthetic_mock": True, "cohorts": sb_real["cohorts"][:2]},
            {"ok": True, "uses_synthetic_mock": False, "http_stage_telemetry_qualified": True, "http_cap_scaling_ok": True, "cohorts": sb_real["cohorts"][2:4]},
        )
        self.assertIs(merged_mock_b["uses_synthetic_mock"], True)
        self.assertIs(harness._client_uses_synthetic_mock(None), False)
        self.assertIs(harness._client_uses_synthetic_mock(harness.types.SimpleNamespace(_transport=None)), False)
        self.assertIs(harness._client_uses_synthetic_mock(harness.types.SimpleNamespace(_transport=tr_b)), True)
        doc = {"schema": harness.SCHEMA_VERSION, "mode": "live", "ok": True, "suites": {"B": live_like_b}}
        _, _, findings, _ = audit.check_arithmetic(doc)
        self.assertEqual(findings, [], findings)


if __name__ == "__main__":
    unittest.main(verbosity=2)
