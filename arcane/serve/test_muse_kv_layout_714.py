"""CPU protocol fixtures for #714 (Muse Wave-2AO actual hybrid FP4 KV layout reporting).

Runs identically on Windows 11 and Linux using real subprocess mock workers and
the HTTP /health endpoint in universal_server.py.
"""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

SERVE_DIR = Path(__file__).resolve().parent
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import universal_server as server


def _spawn_mock_worker(
    cap_line: str,
    ready_line: str,
    *,
    kv: str = "q8_0",
    mode: str = "balanced",
    cards: str = "0",
    env_override: dict[str, str] | None = None,
) -> server.EngineWorker:
    script = (
        f"import sys\n"
        f"print({cap_line!r}, flush=True)\n"
        f"print({ready_line!r}, flush=True)\n"
        f"for raw in sys.stdin:\n"
        f"    if raw.strip() == 'Q':\n"
        f"        break\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(script)
        script_path = fh.name

    # Build EngineWorker by pointing engine_bin at sys.executable and passing the script via --model
    # wait: EngineWorker invokes `[engine_bin, "--model", gguf, ...]`, so wrap with a tiny launcher or
    # subclass/monkeypatch Popen? Using a real subprocess via python -c wrapper avoids Windows shebang issues.
    # Instead, pass a tiny .py helper executed via `subprocess.Popen` using a clean subclass that only
    # rewrites cmd[0] -> [sys.executable, script_path] while keeping all EngineWorker handshake logic real.
    orig_popen = server.subprocess.Popen

    def _mock_popen(cmd, *args, **kwargs):
        return orig_popen([sys.executable, script_path], *args, **kwargs)

    server.subprocess.Popen = _mock_popen
    try:
        worker = server.EngineWorker(
            engine_bin="mock_b70_engine",
            on_card=None,
            card=0,
            cards=cards,
            gguf="mock-muse.gguf",
            ctx=8192,
            kv=kv,
            mode=mode,
            env_override=env_override,
        )
        worker._mock_script_path = script_path  # type: ignore[attr-defined]
        return worker
    except BaseException:
        Path(script_path).unlink(missing_ok=True)
        raise
    finally:
        server.subprocess.Popen = orig_popen


def _close_mock_worker(worker: server.EngineWorker) -> None:
    try:
        worker.close()
    finally:
        script_path = getattr(worker, "_mock_script_path", None)
        if script_path:
            Path(script_path).unlink(missing_ok=True)


def _query_health(worker: server.EngineWorker) -> dict:
    pool = server.ReplicaPool([server.ReplicaWorker(0, worker.card_spec, worker, None)])
    handler_cls = server.make_http_handler(pool, None, "native", "muse-glimmer-test", [worker.card_spec], 0)
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        conn.close()
        assert resp.status == 200, f"expected 200, got {resp.status}: {body}"
        return json.loads(body)
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2)


class MuseKvLayout714ProtocolTest(unittest.TestCase):
    def test_distinguishes_all_four_layouts_and_fp4_scales(self):
        cases = [
            (
                "all-f16",
                "f16",
                "lossless",
                None,
                "@@CAP g2=1 sampling=1 kv_layout=1",
                "@@READY arch=muse-glimmer ctx=8192 kv=f16 kv_layout=f16 vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=lossless",
                "f16",
                "f16",
                None,
                "f16",
            ),
            (
                "all-q8",
                "q8_0",
                "balanced",
                None,
                "@@CAP g2=1 sampling=1 kv_layout=1",
                "@@READY arch=muse-glimmer ctx=8192 kv=q8_0 kv_layout=q8_0 vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced",
                "q8_0",
                "q8_0",
                None,
                "q8_0",
            ),
            (
                "hybrid-39f16-13q8",
                "q8_0",
                "balanced",
                {"B70_MUSE_HYBRID_KV": "1", "B70_MUSE_GLOBAL_KV_FP4": "0"},
                "@@CAP g2=1 sampling=1 kv_layout=1",
                "@@READY arch=muse-glimmer ctx=8192 kv=q8_0 kv_layout=hybrid(39f16+13q8) vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced",
                "q8_0",
                "hybrid(39f16+13q8)",
                None,
                "hybrid(39f16+13q8)",
            ),
            (
                "hybrid-39f16-13fp4-f16",
                "q8_0",
                "balanced",
                {"B70_MUSE_GLOBAL_KV_FP4": "1", "B70_MUSE_GLOBAL_KV_FP4_FMT": "f16"},
                "@@CAP g2=1 sampling=1 kv_layout=1",
                "@@READY arch=muse-glimmer ctx=8192 kv=q8_0 kv_layout=hybrid(39f16+13fp4) kv_scale=f16 vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced",
                "q8_0",
                "hybrid(39f16+13fp4)",
                "f16",
                "hybrid(39f16+13fp4):f16",
            ),
            (
                "hybrid-39f16-13fp4-e8m0",
                "q8_0",
                "balanced",
                {"B70_MUSE_GLOBAL_KV_FP4": "1", "B70_MUSE_GLOBAL_KV_FP4_FMT": "e8m0"},
                "@@CAP g2=1 sampling=1 kv_layout=1",
                "@@READY arch=muse-glimmer ctx=8192 kv=q8_0 kv_layout=hybrid(39f16+13fp4) kv_scale=e8m0 vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced",
                "q8_0",
                "hybrid(39f16+13fp4)",
                "e8m0",
                "hybrid(39f16+13fp4):e8m0",
            ),
        ]
        for label, req_kv, mode, env_ov, cap, ready, exp_kv, exp_layout, exp_scale, exp_eff in cases:
            with self.subTest(case=label):
                w = _spawn_mock_worker(cap, ready, kv=req_kv, mode=mode, env_override=env_ov)
                try:
                    self.assertTrue(w.supports_kv_layout)
                    self.assertEqual(w.kv, exp_kv)
                    self.assertEqual(w.observed_kv_layout, exp_layout)
                    self.assertEqual(w.observed_kv_scale, exp_scale)
                    health = _query_health(w)
                    self.assertEqual(health["kv"], exp_kv)
                    self.assertEqual(health["requested_kv"], req_kv)
                    self.assertEqual(health["kv_layout"], exp_layout)
                    self.assertEqual(health["kv_scale"], exp_scale)
                    self.assertEqual(health["effective_kv"], exp_eff)
                    self.assertTrue(health["capabilities"]["kv_layout"])
                    self.assertEqual(health["replica_status"][0]["kv_layout"], exp_layout)
                    self.assertEqual(health["replica_status"][0]["kv_scale"], exp_scale)
                finally:
                    _close_mock_worker(w)

    def test_older_binary_missing_tag_is_unknown_not_fp4_proof(self):
        # Older worker omits kv_layout= and kv_scale= in @@READY and kv_layout=1 in @@CAP.
        cap = "@@CAP g2=1 sampling=1"
        ready = "@@READY arch=muse-glimmer ctx=8192 kv=q8_0 vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced"
        w = _spawn_mock_worker(cap, ready, kv="q8_0", mode="balanced", env_override={"B70_MUSE_GLOBAL_KV_FP4": "0"})
        try:
            self.assertFalse(w.supports_kv_layout)
            self.assertIsNone(w.observed_kv_layout)
            self.assertIsNone(w.observed_kv_scale)
            health = _query_health(w)
            self.assertEqual(health["kv"], "q8_0")
            self.assertEqual(health["kv_layout"], "unknown")
            self.assertIsNone(health["kv_scale"])
            self.assertNotIn("kv_layout", health["capabilities"])
            self.assertEqual(health["replica_status"][0]["kv_layout"], "unknown")
        finally:
            _close_mock_worker(w)

        # With B70_MUSE_GLOBAL_KV_FP4=1 requested, the same older binary MUST fail closed.
        with self.assertRaisesRegex(RuntimeError, "kv_layout.*unknown|older binary"):
            _spawn_mock_worker(cap, ready, kv="q8_0", mode="balanced", env_override={"B70_MUSE_GLOBAL_KV_FP4": "1"})

    def test_unsupported_fp4_combinations_fail_closed(self):
        cap = "@@CAP g2=1 sampling=1 kv_layout=1"
        fp4_ready = "@@READY arch=muse-glimmer ctx=8192 kv=q8_0 kv_layout=hybrid(39f16+13fp4) kv_scale=f16 vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced"

        # 1. Requested --kv f16 with B70_MUSE_GLOBAL_KV_FP4=1 -> refused.
        with self.assertRaisesRegex(RuntimeError, "requires --kv q8_0"):
            _spawn_mock_worker(cap, fp4_ready, kv="f16", mode="balanced", env_override={"B70_MUSE_GLOBAL_KV_FP4": "1"})

        # 2. Requested --mode lossless with B70_MUSE_GLOBAL_KV_FP4=1 -> refused.
        lossless_ready = fp4_ready.replace("mode=balanced", "mode=lossless")
        with self.assertRaisesRegex(RuntimeError, "lossless"):
            _spawn_mock_worker(cap, lossless_ready, kv="q8_0", mode="lossless", env_override={"B70_MUSE_GLOBAL_KV_FP4": "1"})

        # 3. TP != 1 with B70_MUSE_GLOBAL_KV_FP4=1 -> refused.
        tp2_ready = fp4_ready.replace("tp=1", "tp=2")
        with self.assertRaisesRegex(RuntimeError, "one card"):
            _spawn_mock_worker(cap, tp2_ready, kv="q8_0", mode="balanced", cards="0,1", env_override={"B70_MUSE_GLOBAL_KV_FP4": "1"})

        # 4. Worker reports non-FP4 layout while FP4 opt-in is enabled -> refused.
        q8_hyb_ready = "@@READY arch=muse-glimmer ctx=8192 kv=q8_0 kv_layout=hybrid(39f16+13q8) vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced"
        with self.assertRaisesRegex(RuntimeError, "did not confirm Muse global FP4 KV"):
            _spawn_mock_worker(cap, q8_hyb_ready, kv="q8_0", mode="balanced", env_override={"B70_MUSE_GLOBAL_KV_FP4": "1"})

        # 5. Requested e8m0 scale but worker reports f16 scale -> refused.
        with self.assertRaisesRegex(RuntimeError, "did not confirm Muse FP4 KV scale 'e8m0'"):
            _spawn_mock_worker(
                cap,
                fp4_ready,
                kv="q8_0",
                mode="balanced",
                env_override={"B70_MUSE_GLOBAL_KV_FP4": "1", "B70_MUSE_GLOBAL_KV_FP4_FMT": "e8m0"},
            )

        # 6. Malformed environment flags -> fail closed with ValueError.
        with self.assertRaises(ValueError):
            server._parse_muse_global_fp4_env({"B70_MUSE_GLOBAL_KV_FP4": "maybe"})
        with self.assertRaises(ValueError):
            server._parse_muse_global_fp4_env({"B70_MUSE_GLOBAL_KV_FP4": "1", "B70_MUSE_GLOBAL_KV_FP4_FMT": "fp8"})

    def test_malformed_muse_env_ignored_for_non_muse_and_rejected_for_muse(self):
        cap = "@@CAP g2=1 sampling=1 kv_layout=1"
        bad_envs = [
            {"B70_MUSE_GLOBAL_KV_FP4": "maybe"},
            {"B70_MUSE_GLOBAL_KV_FP4": "1", "B70_MUSE_GLOBAL_KV_FP4_FMT": "fp8"},
        ]
        # Non-Muse workers (Qwen4, DeepSeek-V4.1) ignore inherited malformed Muse-only env vars.
        for arch in ("qwen4exp", "deepseek41"):
            ready = (
                f"@@READY arch={arch} ctx=8192 kv=f16 kv_layout=f16 vocab=151936 eos=1 "
                "tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=lossless"
            )
            for env_ov in bad_envs:
                with self.subTest(arch=arch, env=env_ov):
                    w = _spawn_mock_worker(cap, ready, kv="f16", mode="lossless", env_override=env_ov)
                    try:
                        self.assertTrue(w.ready)
                        self.assertEqual(w.arch, arch)
                        self.assertFalse(w._requested_muse_global_fp4)
                    finally:
                        _close_mock_worker(w)

        # Confirmed Muse workers still fail closed on the exact same malformed env vars.
        muse_ready = (
            "@@READY arch=muse-glimmer ctx=8192 kv=q8_0 kv_layout=hybrid(39f16+13fp4) kv_scale=f16 "
            "vocab=262144 eos=1 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced"
        )
        for env_ov in bad_envs:
            with self.subTest(arch="muse-glimmer", env=env_ov):
                with self.assertRaises(ValueError):
                    _spawn_mock_worker(cap, muse_ready, kv="q8_0", mode="balanced", env_override=env_ov)


if __name__ == "__main__":
    unittest.main()
