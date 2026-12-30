#!/usr/bin/env python3
"""Loopback tests for Wave DZ: /v1/realtime on native omni workers without --voice-server.

Covers:
  1. Non-omni workers without --voice-server keep returning HTTP 501 voice_server_required.
  2. Native omni workers (vision + audio + tts + token2wav) without --voice-server:
     - /v1/audio/transcriptions/stream still returns 501 voice_server_required.
     - /v1/realtime enforces 426/403/401 before 101 Switching Protocols.
     - Valid WS upgrade emits session.created (modalities=["text"], turn_detection=None),
       rejects audio modalities / input_audio_buffer.append with structured
       voice_server_required errors without dropping the socket, and completes full
       conversation.item.create + response.create text turns.
  3. Full managed path: WebSocket client -> b70d WS reverse proxy -> universal_server.py
     native omni /v1/realtime without --voice-server, with clean in_flight teardown.
"""

from __future__ import annotations

import base64
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SERVE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SERVE_ROOT.parent.parent
CLI_ROOT = REPO_ROOT / "cli"
for _p in (str(SERVE_ROOT), str(CLI_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import universal_server as us  # noqa: E402
import ws_stdlib as ws  # noqa: E402
from b70_cli import daemon as b70_daemon  # noqa: E402
from b70_cli import planner as b70_planner  # noqa: E402


class _TinyTokenizer:
    _VOCAB = {
        1: b"Hello",
        2: b" ",
        3: b"from",
        4: b" ",
        5: b"omni",
        6: b".",
    }

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        return [10 + (b % 20) for b in text.encode("utf-8")[:64]] or [10]

    def piece_bytes(self, tid: int) -> bytes:
        return self._VOCAB.get(tid, b"x")


class _MockEngine:
    def __init__(self, *, native_omni: bool = False) -> None:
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
        self.vision = "/models/MiniCPM-o-5_5-vision-F16.gguf" if native_omni else ""
        self.audio = "/models/MiniCPM-o-5_5-audio-F16.gguf" if native_omni else ""
        self.tts = "/models/MiniCPM-o-5_5-tts-F16.gguf" if native_omni else ""
        self.token2wav = "/models/token2wav" if native_omni else ""
        self.observed_spec_kind = None
        self.observed_spec_depth = 0
        self.slots = 1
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
        return [10 + (b % 20) for b in text.encode("utf-8")[:64]] or [10]

    def generate_with_reason(self, prompt_ids, max_tokens=16, stop_ids=None, on_token=None, **kwargs):
        out = [1, 2, 3, 4, 5, 6]
        for tid in out:
            if callable(on_token):
                on_token(tid)
        return (len(out), "stop")

    def close(self) -> None:
        pass


def _start_server(
    test: unittest.TestCase,
    *,
    native_omni: bool,
    auth_token: str = "",
    cors_origins: str = "http://localhost:3000",
) -> tuple[us.ReplicaPool, int]:
    eng = _MockEngine(native_omni=native_omni)
    pool = us.ReplicaPool([us.ReplicaWorker(0, "0", eng, None)])
    handler_cls = us.make_http_handler(
        pool,
        _TinyTokenizer(),
        "test",
        "minicpm-o-5.5" if native_omni else "plain-llm",
        ["0"],
        0,
        auth_token=auth_token,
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


def _raw_http_upgrade(port: int, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, body
    finally:
        conn.close()


def _recv_until(client: ws.WebSocket, target_type: str, limit: int = 20) -> list[dict]:
    events: list[dict] = []
    for _ in range(limit):
        ev = json.loads(client.recv(5.0))
        events.append(ev)
        if ev.get("type") == target_type:
            return events
    raise AssertionError(f"Did not receive {target_type!r}; saw {[e.get('type') for e in events]}")


class TestRealtimeNativeOmniWithoutVoiceServer(unittest.TestCase):
    def test_plain_worker_without_voice_server_still_returns_501(self) -> None:
        _pool, port = _start_server(self, native_omni=False)
        for path in ("/v1/realtime", "/realtime", "/v1/audio/transcriptions/stream"):
            status, _hdrs, raw = _raw_http_upgrade(port, path)
            self.assertEqual(status, 501, (path, raw))
            self.assertEqual(json.loads(raw)["error"]["code"], "voice_server_required")

    def test_native_omni_direct_realtime_without_voice_server(self) -> None:
        _pool, port = _start_server(
            self,
            native_omni=True,
            auth_token="secret-omni-token",
            cors_origins="http://localhost:3000",
        )

        # /v1/audio/transcriptions/stream still requires --voice-server.
        st_tr, _h, raw_tr = _raw_http_upgrade(port, "/v1/audio/transcriptions/stream")
        self.assertEqual(st_tr, 501, raw_tr)
        self.assertEqual(json.loads(raw_tr)["error"]["code"], "voice_server_required")

        # Handshake, Origin, and Bearer auth guards still apply before 101.
        st_426, hdrs_426, raw_426 = _raw_http_upgrade(port, "/v1/realtime")
        self.assertEqual(st_426, 426, raw_426)
        self.assertEqual(hdrs_426.get("upgrade"), "websocket")
        self.assertEqual(json.loads(raw_426)["error"]["code"], "websocket_upgrade_required")

        ws_hdrs = {
            "Connection": "Upgrade",
            "Upgrade": "websocket",
            "Sec-WebSocket-Version": "13",
            "Sec-WebSocket-Key": base64.b64encode(b"0123456789abcdef").decode("ascii"),
        }
        st_403, _h, raw_403 = _raw_http_upgrade(port, "/v1/realtime", {**ws_hdrs, "Origin": "https://evil.example"})
        self.assertEqual(st_403, 403, raw_403)
        self.assertEqual(json.loads(raw_403)["error"]["code"], "origin_not_allowed")

        st_401, _h, raw_401 = _raw_http_upgrade(port, "/v1/realtime", ws_hdrs)
        self.assertEqual(st_401, 401, raw_401)
        self.assertEqual(json.loads(raw_401)["error"]["code"], "unauthorized")

        # Valid authenticated WS upgrade succeeds cleanly without --voice-server.
        client = ws.ws_connect(
            f"ws://127.0.0.1:{port}/v1/realtime",
            protocols=("realtime",),
            headers={"Authorization": "Bearer secret-omni-token", "Origin": "http://localhost:3000"},
            timeout=5.0,
        )
        self.addCleanup(client.close)

        created = json.loads(client.recv(5.0))
        self.assertEqual(created["type"], "session.created")
        self.assertEqual(created["session"]["modalities"], ["text"])
        self.assertIsNone(created["session"]["turn_detection"])

        # Updating instructions + text modality succeeds.
        client.send(json.dumps({
            "type": "session.update",
            "session": {"instructions": "Be concise.", "modalities": ["text"]},
        }))
        updated = json.loads(client.recv(5.0))
        self.assertEqual(updated["type"], "session.updated")
        self.assertEqual(updated["session"]["instructions"], "Be concise.")

        # Requesting audio output or audio input without --voice-server yields structured errors, socket stays open.
        client.send(json.dumps({
            "type": "session.update",
            "session": {"modalities": ["audio", "text"]},
        }))
        err_mod = json.loads(client.recv(5.0))
        self.assertEqual(err_mod["type"], "error")
        self.assertEqual(err_mod["error"]["code"], "voice_server_required")

        client.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(b"\x00\x00\x01\x00").decode("ascii"),
        }))
        err_aud = json.loads(client.recv(5.0))
        self.assertEqual(err_aud["type"], "error")
        self.assertEqual(err_aud["error"]["code"], "voice_server_required")

        # Full text turn completes cleanly end-to-end.
        client.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Say hello"}],
            },
        }))
        item_created = json.loads(client.recv(5.0))
        self.assertEqual(item_created["type"], "conversation.item.created")

        client.send(json.dumps({"type": "response.create"}))
        events = _recv_until(client, "response.done")
        types = [e["type"] for e in events]
        self.assertIn("response.created", types)
        self.assertIn("response.text.delta", types)
        self.assertIn("response.text.done", types)
        done_ev = events[-1]
        self.assertEqual(done_ev["response"]["status"], "completed")
        self.assertEqual(done_ev["response"]["output"][0]["content"][0]["type"], "text")
        self.assertEqual(done_ev["response"]["output"][0]["content"][0]["text"], "Hello from omni.")

    def test_managed_b70d_ws_proxy_to_native_omni_realtime_without_voice_server(self) -> None:
        _pool, up_port = _start_server(self, native_omni=True)

        ctrl = b70_daemon.DaemonController(host="127.0.0.1", port=0)
        plan = b70_planner.LaunchPlan(
            model_id="minicpm-o-5.5",
            model_path="/tmp/minicpm-o-5.5.gguf",
            backend="b70-universal",
            tier=1,
            command=["python", "universal_server.py"],
            env={},
            host="127.0.0.1",
            port=up_port,
            cards=[0],
            ctx=16384,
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
            process=mock.Mock(pid=4321, poll=mock.Mock(return_value=None)),
            log_path=Path("/tmp/omni_worker.log"),
            started_at=0.0,
        )
        slot = b70_daemon.ManagedSlot(name="minicpm-o-5.5", handle=handle)
        ctrl.slots["minicpm-o-5.5"] = slot
        ctrl.primary_slot = "minicpm-o-5.5"

        d_srv = b70_daemon.ThreadingHTTPServer(("127.0.0.1", 0), b70_daemon.make_handler(ctrl, api_key="daemon-key"))
        d_thread = threading.Thread(target=d_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        d_thread.start()
        self.addCleanup(d_thread.join, 3.0)
        self.addCleanup(d_srv.server_close)
        self.addCleanup(d_srv.shutdown)
        self.addCleanup(ctrl.closing.set)
        d_port = d_srv.server_address[1]

        client = ws.ws_connect(
            f"ws://127.0.0.1:{d_port}/v1/realtime?model=minicpm-o-5.5",
            protocols=("realtime",),
            headers={"Authorization": "Bearer daemon-key"},
            timeout=5.0,
        )
        created = json.loads(client.recv(5.0))
        self.assertEqual(created["type"], "session.created")
        self.assertEqual(created["session"]["model"], "minicpm-o-5.5")
        self.assertEqual(created["session"]["modalities"], ["text"])

        client.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Ping through b70d"}],
            },
        }))
        self.assertEqual(json.loads(client.recv(5.0))["type"], "conversation.item.created")

        client.send(json.dumps({"type": "response.create"}))
        events = _recv_until(client, "response.done")
        self.assertEqual(events[-1]["response"]["status"], "completed")
        self.assertEqual(events[-1]["response"]["output"][0]["content"][0]["text"], "Hello from omni.")

        client.close()
        # Wait deterministically via shutdown/join not needed — verify socket teardown drains in_flight to 0.
        deadline_ev = threading.Event()
        for _ in range(50):
            with ctrl.lock:
                if slot.in_flight == 0:
                    break
            deadline_ev.wait(0.02)
        self.assertEqual(slot.in_flight, 0)


if __name__ == "__main__":
    unittest.main()
