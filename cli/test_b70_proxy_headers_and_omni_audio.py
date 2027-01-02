#!/usr/bin/env python3
"""Loopback tests for Wave DY: b70d HTTP proxy header parity + native omni audio UX.

Covers:
  1. b70d forwards X-Arcane-Session-Id / X-Session-Id verbatim to multi-replica
     universal_server.py so Wave DX sticky DP routing works identically through b70d.
  2. b70d preserves all Wave DM vision telemetry response headers
     (X-Arcane-Max-Slice-Nums, X-Arcane-Vision-*) and exposes them in CORS on both
     b70d and direct universal_server.py.
  3. Native omni (--audio/--tts/--token2wav) clarity on /v1/audio/speech,
     /v1/audio/voices, and /v1/audio/transcriptions (without breaking non-omni
     _TTS_HELPER_HINT / _AUDIO_HELPER_HINT contracts), plus multipart/form-data
     /v1/audio/transcriptions binary pass-through via b70d.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_ROOT = REPO_ROOT / "cli"
SERVE_ROOT = REPO_ROOT / "arcane" / "serve"
for _p in (str(CLI_ROOT), str(SERVE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b70_cli import daemon as b70_daemon  # noqa: E402
from b70_cli import planner as b70_planner  # noqa: E402
import universal_server as us  # noqa: E402


VISION_HEADERS = {
    "X-Arcane-Max-Slice-Nums": "9",
    "X-Arcane-Vision-Rows": "256",
    "X-Arcane-Vision-Cached": "1",
    "X-Arcane-Vision-Chunks": "2",
    "X-Arcane-Vision-Encode-Ms": "42.1250",
    "X-Arcane-Vision-Vit-Ms": "38.5000",
}


class _TinyTokenizer:
    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        return [1 + (b % 31) for b in text.encode("utf-8")[:64]] or [1]

    def piece_bytes(self, tid: int) -> bytes:
        return b"ok"


class _FakeEngine:
    def __init__(
        self,
        *,
        slots: int = 4,
        vision: str = "",
        audio: str = "",
        tts: str = "",
        token2wav: str = "",
    ) -> None:
        self.arch = "qwen35moe"
        self.mode = "balanced"
        self.kv = "f16"
        self.requested_kv = "f16"
        self.ctx = 16384
        self.tp = 1
        self.mtp = 0
        self.mtp_adaptive = False
        self.mtp_tau = 0.0
        self.mtp_tau_cum = 0.0
        self.spec_kind = "none"
        self.dflash_spec = 0
        self.draft = ""
        self.vision = vision
        self.audio = audio
        self.tts = tts
        self.token2wav = token2wav
        self.observed_spec_kind = None
        self.observed_spec_depth = 0
        self.slots = slots
        self.eos_id = -1
        self.supports_sampling = True
        self.supports_json_schema = False
        self.supports_prefix_ckpt = False
        self.supports_shm_ring = False
        self.supports_wide_sampling = False
        self.broken = False
        self.ready = True
        self.proc = SimpleNamespace(poll=lambda: None)

    def encode_text(self, text: str, parse_special: bool = True) -> list[int]:
        return [1 + (b % 31) for b in text.encode("utf-8")[:64]] or [1]

    def generate_with_reason(self, prompt_ids, max_tokens=16, stop_ids=None, on_token=None, **kwargs):
        if callable(on_token):
            on_token(7)
        return (1, "stop")

    def close(self) -> None:
        pass


def _start_daemon_for_upstream(
    test: unittest.TestCase,
    upstream_port: int,
    *,
    model_id: str = "minicpm-o-5.5",
) -> tuple[b70_daemon.DaemonController, b70_daemon.ManagedSlot, int]:
    ctrl = b70_daemon.DaemonController(host="127.0.0.1", port=0)
    plan = b70_planner.LaunchPlan(
        model_id=model_id,
        model_path=f"/tmp/{model_id}.gguf",
        backend="b70-universal",
        tier=1,
        command=["python", "universal_server.py"],
        env={},
        host="127.0.0.1",
        port=upstream_port,
        cards=[0],
        ctx=8192,
        concurrency=1,
        topology_label="1xB70",
        profile="single",
        requested_quality="balanced",
        effective_quality="balanced",
        fidelity_badge="BALANCED | FP16 KV",
        quality_warning=None,
        cwd=REPO_ROOT,
    )
    handle = b70_planner.WorkerHandle(
        plan=plan,
        process=mock.Mock(pid=1234, poll=mock.Mock(return_value=None)),
        log_path=Path("/tmp/worker.log"),
        started_at=0.0,
    )
    slot = b70_daemon.ManagedSlot(name=model_id, handle=handle)
    ctrl.slots[model_id] = slot
    ctrl.primary_slot = model_id
    handler_cls = b70_daemon.make_handler(ctrl)
    srv = b70_daemon.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    test.addCleanup(t.join, 3.0)
    test.addCleanup(srv.server_close)
    test.addCleanup(srv.shutdown)
    test.addCleanup(ctrl.closing.set)
    return ctrl, slot, srv.server_address[1]


def _start_universal_server(
    test: unittest.TestCase,
    engines: list[_FakeEngine],
    *,
    model_name: str = "minicpm-o-5.5",
    cors_origins: str = "http://localhost:3000",
) -> tuple[us.ReplicaPool, int]:
    replicas = [us.ReplicaWorker(i, str(i), eng, None) for i, eng in enumerate(engines)]
    pool = us.ReplicaPool(replicas)
    cards = [str(i) for i in range(len(engines))]
    handler_cls = us.make_http_handler(
        pool,
        _TinyTokenizer(),
        "test",
        model_name,
        cards,
        0,
        cors_origins=cors_origins,
        tool_dialect="off",
        chat_template="",
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    test.addCleanup(t.join, 3.0)
    test.addCleanup(srv.server_close)
    test.addCleanup(srv.shutdown)
    test.addCleanup(pool.close)
    return pool, srv.server_address[1]


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


class TestDaemonProxyHeadersAndOmniAudio(unittest.TestCase):
    def test_daemon_forwards_session_headers_for_sticky_dp_routing_and_cors(self) -> None:
        pool, up_port = _start_universal_server(
            self,
            [_FakeEngine(slots=4), _FakeEngine(slots=4)],
            model_name="muse-dp",
        )
        _ctrl, slot, d_port = _start_daemon_for_upstream(self, up_port, model_id="muse-dp")

        # Turn 1 + Turn 2 + Turn 3 with X-Arcane-Session-Id through b70d must hit the same replica.
        seen_replicas: list[str] = []
        for turn in range(3):
            payload = json.dumps(
                {
                    "model": "muse-dp",
                    "messages": [{"role": "user", "content": f"distinct-turn-{turn}"}],
                    "max_tokens": 1,
                    "stream": False,
                }
            ).encode("utf-8")
            status, hdrs, raw = _http_req(
                d_port,
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={
                    "Content-Type": "application/json",
                    "X-Arcane-Session-Id": "sess-alpha-through-b70d",
                },
            )
            self.assertEqual(status, 200, raw)
            seen_replicas.append(hdrs["x-arcane-replica"])
        self.assertEqual(len(set(seen_replicas)), 1, seen_replicas)

        # Second session using X-Session-Id must also stick across turns.
        beta_replicas: list[str] = []
        for turn in range(2):
            payload = json.dumps(
                {
                    "model": "muse-dp",
                    "messages": [{"role": "user", "content": f"beta-turn-{turn}"}],
                    "max_tokens": 1,
                    "stream": False,
                }
            ).encode("utf-8")
            status, hdrs, raw = _http_req(
                d_port,
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={
                    "Content-Type": "application/json",
                    "X-Session-Id": "sess-beta-through-b70d",
                },
            )
            self.assertEqual(status, 200, raw)
            beta_replicas.append(hdrs["x-arcane-replica"])
        self.assertEqual(len(set(beta_replicas)), 1, beta_replicas)

        # /health through b70d reflects exact sticky_hits (2 for alpha + 1 for beta = 3).
        status, _hdrs, raw = _http_req(d_port, "GET", "/health")
        self.assertEqual(status, 200, raw)
        health = json.loads(raw)
        self.assertEqual(health["sticky_hits"], 3)
        self.assertEqual(health["sticky_fallbacks"], 0)
        deadline = time.monotonic() + 2.0
        while slot.in_flight != 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(slot.in_flight, 0)

        # CORS preflight on both b70d and direct universal_server.py allows session headers.
        st_d, hdrs_d, _ = _http_req(
            d_port,
            "OPTIONS",
            "/v1/chat/completions",
            headers={"Origin": "http://localhost:3000"},
        )
        self.assertEqual(st_d, 204)
        for name in ("X-Arcane-Session-Id", "X-Session-Id", "X-OpenAI-Session-Id"):
            self.assertIn(name, hdrs_d["access-control-allow-headers"])

        st_u, hdrs_u, _ = _http_req(
            up_port,
            "OPTIONS",
            "/v1/chat/completions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Headers": "content-type, x-arcane-session-id, x-session-id",
            },
        )
        self.assertEqual(st_u, 204)
        for name in ("X-Arcane-Session-Id", "X-Session-Id"):
            self.assertIn(name, hdrs_u["access-control-allow-headers"])

    def test_daemon_preserves_vision_telemetry_headers_and_cors_expose(self) -> None:
        captured_req_headers: dict[str, str] = {}

        class _VisionUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                for k, v in self.headers.items():
                    captured_req_headers[k.lower()] = v
                body = json.dumps({"id": "chatcmpl-vis", "choices": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Arcane-Warning", "clamped max_slice_nums")
                for k, v in VISION_HEADERS.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _VisionUpstream)
        up_t = threading.Thread(target=up_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        up_t.start()
        self.addCleanup(up_t.join, 3.0)
        self.addCleanup(up_srv.server_close)
        self.addCleanup(up_srv.shutdown)

        _ctrl, slot, d_port = _start_daemon_for_upstream(self, up_srv.server_address[1])
        req_body = json.dumps({"model": "minicpm-o-5.5", "messages": [{"role": "user", "content": "hi"}]}).encode()
        status, hdrs, raw = _http_req(
            d_port,
            "POST",
            "/v1/chat/completions",
            body=req_body,
            headers={
                "Content-Type": "application/json",
                "Origin": "http://localhost:3000",
                "X-Arcane-Session-Id": "vis-sess-1",
            },
        )
        self.assertEqual(status, 200, raw)
        self.assertEqual(captured_req_headers.get("x-arcane-session-id"), "vis-sess-1")
        for k, v in VISION_HEADERS.items():
            self.assertEqual(hdrs.get(k.lower()), v, f"missing/altered response header {k}")
        self.assertEqual(hdrs.get("x-arcane-warning"), "clamped max_slice_nums")
        exposed = {h.strip() for h in hdrs.get("access-control-expose-headers", "").split(",")}
        for k in (*VISION_HEADERS.keys(), "X-Arcane-Warning"):
            self.assertIn(k, exposed)
        deadline = time.monotonic() + 2.0
        while slot.in_flight != 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(slot.in_flight, 0)

        # Direct universal_server.py also exposes all 6 vision telemetry headers in CORS.
        _pool, us_port = _start_universal_server(self, [_FakeEngine()])
        st_u, hdrs_u, _ = _http_req(
            us_port,
            "OPTIONS",
            "/v1/chat/completions",
            headers={"Origin": "http://localhost:3000"},
        )
        self.assertEqual(st_u, 204)
        exposed_u = {h.strip() for h in hdrs_u.get("access-control-expose-headers", "").split(",")}
        for k in VISION_HEADERS:
            self.assertIn(k, exposed_u)

    def test_native_omni_audio_error_clarity_and_multipart_proxy_through_daemon(self) -> None:
        # 1. Native omni worker (--vision + --audio + --tts + --token2wav) without standalone helpers.
        omni_eng = _FakeEngine(
            vision="/models/MiniCPM-o-5_5-vision-F16.gguf",
            audio="/models/MiniCPM-o-5_5-audio-F16.gguf",
            tts="/models/MiniCPM-o-5_5-tts-F16.gguf",
            token2wav="/models/token2wav",
        )
        _pool, up_port = _start_universal_server(self, [omni_eng], model_name="minicpm-o-5.5")
        _ctrl, slot, d_port = _start_daemon_for_upstream(self, up_port, model_id="minicpm-o-5.5")

        # POST /v1/audio/speech through b70d returns a clear 400 distinguishing native duplex /v1/realtime vs --tts-helper.
        st, _h, raw = _http_req(
            d_port,
            "POST",
            "/v1/audio/speech",
            body=json.dumps({"input": "hello world", "voice": "default"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st, 400, raw)
        msg = json.loads(raw)["error"]["message"]
        self.assertIn("Native omni speech towers", msg)
        self.assertIn("/v1/realtime", msg)
        self.assertIn("--tts-helper", msg)

        # GET /v1/audio/voices through b70d gives the same clear message.
        st_v, _hv, raw_v = _http_req(d_port, "GET", "/v1/audio/voices")
        self.assertEqual(st_v, 400, raw_v)
        msg_v = json.loads(raw_v)["error"]["message"]
        self.assertIn("Native omni speech towers", msg_v)
        self.assertIn("--tts-helper", msg_v)

        # POST /v1/audio/transcriptions with multipart/form-data through b70d distinguishes native --audio vs --audio-helper.
        boundary = "----ArcaneWaveDYBoundary"
        wav_stub = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
        mp_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("ascii") + wav_stub + f"\r\n--{boundary}--\r\n".encode("ascii")
        st_t, _ht, raw_t = _http_req(
            d_port,
            "POST",
            "/v1/audio/transcriptions",
            body=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self.assertEqual(st_t, 400, raw_t)
        msg_t = json.loads(raw_t)["error"]["message"]
        self.assertIn("Native omni audio tower (--audio)", msg_t)
        self.assertIn("--audio-helper", msg_t)
        deadline = time.monotonic() + 2.0
        while slot.in_flight != 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(slot.in_flight, 0)

        # 2. Non-omni worker preserves _TTS_HELPER_HINT and _AUDIO_HELPER_HINT verbatim.
        _plain_pool, plain_port = _start_universal_server(self, [_FakeEngine()], model_name="plain-llm")
        st_p, _hp, raw_p = _http_req(
            plain_port,
            "POST",
            "/v1/audio/speech",
            body=json.dumps({"input": "hi"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_p, 400)
        self.assertEqual(json.loads(raw_p)["error"]["message"], us._TTS_HELPER_HINT)

        st_pt, _hpt, raw_pt = _http_req(
            plain_port,
            "POST",
            "/v1/audio/transcriptions",
            body=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self.assertEqual(st_pt, 400)
        self.assertEqual(json.loads(raw_pt)["error"]["message"], us._AUDIO_HELPER_HINT)

        # 3. Multipart /v1/audio/transcriptions binary pass-through succeeds cleanly through b70d.
        seen_mp: dict[str, object] = {}

        class _AsrUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                seen_mp["path"] = self.path
                seen_mp["content_type"] = self.headers.get("Content-Type", "")
                seen_mp["body"] = self.rfile.read(length)
                out = json.dumps({"text": "hello from multipart"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        asr_srv = ThreadingHTTPServer(("127.0.0.1", 0), _AsrUpstream)
        asr_t = threading.Thread(target=asr_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        asr_t.start()
        self.addCleanup(asr_t.join, 3.0)
        self.addCleanup(asr_srv.server_close)
        self.addCleanup(asr_srv.shutdown)

        _asr_ctrl, asr_slot, asr_d_port = _start_daemon_for_upstream(self, asr_srv.server_address[1])
        st_ok, _h_ok, raw_ok = _http_req(
            asr_d_port,
            "POST",
            "/v1/audio/transcriptions",
            body=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self.assertEqual(st_ok, 200, raw_ok)
        self.assertEqual(json.loads(raw_ok), {"text": "hello from multipart"})
        self.assertEqual(seen_mp["path"], "/v1/audio/transcriptions")
        self.assertEqual(seen_mp["content_type"], f"multipart/form-data; boundary={boundary}")
        self.assertEqual(seen_mp["body"], mp_body)
        self.assertEqual(asr_slot.in_flight, 0)

    def test_all_four_session_headers_unified_across_slots1_prefix_cache_and_b70d(self) -> None:
        """All 4 session headers work identically on --slots 1 prefix-cache, ReplicaPool sticky DP, and b70d."""
        seen_ckpt_sessions: list[str | None] = []

        class _PrefixCkptEngine(_FakeEngine):
            def __init__(self) -> None:
                super().__init__(slots=1)
                self.supports_prefix_ckpt = True

            def generate_with_reason(self, prompt_ids, max_tokens=16, stop_ids=None, on_token=None, **kwargs):
                sid = kwargs.get("session_id")
                seen_ckpt_sessions.append(sid)
                on_prefill = kwargs.get("on_prefill")
                if callable(on_prefill) and sid:
                    on_prefill(12)
                if callable(on_token):
                    on_token(7)
                return (1, "stop")

        ckpt_eng = _PrefixCkptEngine()
        pool = us.ReplicaPool([us.ReplicaWorker(0, "0", ckpt_eng, None)])
        handler_cls = us.make_http_handler(
            pool,
            _TinyTokenizer(),
            "test",
            "muse-slots1",
            ["0"],
            0,
            prefix_cache_dir="cache",
            cors_origins="http://localhost:3000",
            tool_dialect="off",
            chat_template="",
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        self.addCleanup(t.join, 3.0)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.addCleanup(pool.close)
        up_port = srv.server_address[1]
        _ctrl, slot, d_port = _start_daemon_for_upstream(self, up_port, model_id="muse-slots1")

        # 1. Every single one of the 4 session headers activates --slots 1 prefix checkpoint through b70d!
        for idx, hdr_name in enumerate(
            ("X-Arcane-Session", "X-Arcane-Session-Id", "X-Session-Id", "X-OpenAI-Session-Id")
        ):
            sid = f"unified-sess-{idx}"
            payload = json.dumps(
                {
                    "model": "muse-slots1",
                    "messages": [{"role": "user", "content": f"hello {idx}"}],
                    "max_tokens": 1,
                    "stream": False,
                }
            ).encode("utf-8")
            st, hdrs, raw = _http_req(
                d_port,
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={"Content-Type": "application/json", hdr_name: sid},
            )
            self.assertEqual(st, 200, (hdr_name, raw))
            self.assertEqual(hdrs.get("x-arcane-session"), sid, hdr_name)
            self.assertEqual(hdrs.get("x-arcane-prefix-restored"), "12", hdr_name)
            self.assertEqual(seen_ckpt_sessions[-1], sid, hdr_name)

        # 2. Agreeing headers + body field succeed; disagreeing headers or invalid ID reject 400 before worker.
        before_calls = len(seen_ckpt_sessions)
        agree_payload = json.dumps(
            {
                "model": "muse-slots1",
                "arcane_session": "shared.1",
                "messages": [{"role": "user", "content": "agree"}],
                "max_tokens": 1,
            }
        ).encode("utf-8")
        st_a, hdrs_a, raw_a = _http_req(
            d_port,
            "POST",
            "/v1/chat/completions",
            body=agree_payload,
            headers={
                "Content-Type": "application/json",
                "X-Arcane-Session": "shared.1",
                "X-Arcane-Session-Id": "shared.1",
                "X-OpenAI-Session-Id": "shared.1",
            },
        )
        self.assertEqual(st_a, 200, raw_a)
        self.assertEqual(hdrs_a.get("x-arcane-session"), "shared.1")
        self.assertEqual(len(seen_ckpt_sessions), before_calls + 1)

        bad_before = len(seen_ckpt_sessions)
        for bad_hdrs in (
            {"X-Arcane-Session": "sess-a", "X-Session-Id": "sess-b"},
            {"X-Session-Id": "../escape"},
            {"X-OpenAI-Session-Id": "bad.lock"},
        ):
            st_b, _hb, raw_b = _http_req(
                d_port,
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"model": "muse-slots1", "messages": [{"role": "user", "content": "x"}], "max_tokens": 1}).encode(),
                headers={"Content-Type": "application/json", **bad_hdrs},
            )
            self.assertEqual(st_b, 400, (bad_hdrs, raw_b))
        self.assertEqual(len(seen_ckpt_sessions), bad_before)
        deadline = time.monotonic() + 2.0
        while slot.in_flight != 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(slot.in_flight, 0)

        # 3. All 4 headers are allowed in CORS preflight on both b70d and direct universal_server.py.
        st_u, hdrs_u, _ = _http_req(
            up_port,
            "OPTIONS",
            "/v1/chat/completions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Headers": (
                    "content-type, x-arcane-session, x-arcane-session-id, x-session-id, x-openai-session-id"
                ),
            },
        )
        self.assertEqual(st_u, 204)
        for h in ("X-Arcane-Session", "X-Arcane-Session-Id", "X-Session-Id", "X-OpenAI-Session-Id"):
            self.assertIn(h, hdrs_u["access-control-allow-headers"])

        # 4. Multi-replica sticky DP routing accepts cross-header switching (Turn 1 X-Arcane-Session -> Turn 2 X-OpenAI-Session-Id).
        _dp_pool, dp_up = _start_universal_server(
            self,
            [_FakeEngine(slots=4), _FakeEngine(slots=4)],
            model_name="muse-dp4",
        )
        _dp_ctrl, dp_slot, dp_port = _start_daemon_for_upstream(self, dp_up, model_id="muse-dp4")
        reps: list[str] = []
        for idx, hdr_name in enumerate(
            ("X-Arcane-Session", "X-Arcane-Session-Id", "X-Session-Id", "X-OpenAI-Session-Id")
        ):
            st_r, hdrs_r, raw_r = _http_req(
                dp_port,
                "POST",
                "/v1/chat/completions",
                body=json.dumps({
                    "model": "muse-dp4",
                    "messages": [{"role": "user", "content": f"distinct-turn-{idx}"}],
                    "max_tokens": 1,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", hdr_name: "cross-hdr-sess"},
            )
            self.assertEqual(st_r, 200, (hdr_name, raw_r))
            reps.append(hdrs_r["x-arcane-replica"])
        self.assertEqual(len(set(reps)), 1, reps)
        st_h, _hh, raw_h = _http_req(dp_port, "GET", "/health")
        self.assertEqual(st_h, 200)
        self.assertEqual(json.loads(raw_h)["sticky_hits"], 3)
        self.assertEqual(dp_slot.in_flight, 0)


if __name__ == "__main__":
    unittest.main()
