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


class _DeterministicFakeWs:
    """Deterministic fake WebSocket for Issue #803 text-only cancellation commit-boundary tests."""

    def __init__(self, *, hold_delta_index: int | None = None, drop_via_queue: bool = False) -> None:
        self.closing = False
        self.last_rx = 0.0
        self._rx_q: list[str] = []
        self._rx_cond = threading.Condition()
        self._lock = threading.Lock()
        self._tx_events: list[dict] = []
        self._tx_cond = threading.Condition(self._lock)
        self._queued: list[tuple[str, str | None, object]] = []
        self.hold_delta_index = hold_delta_index
        self.drop_via_queue = drop_via_queue
        self._delta_seen = 0
        self.held_ev = threading.Event()
        self.release_ev = threading.Event()
        self.dropped_tags: list[str] = []

    def push_client_event(self, obj: dict) -> None:
        with self._rx_cond:
            self._rx_q.append(json.dumps(obj))
            self._rx_cond.notify_all()

    def recv(self, timeout: float = 5.0) -> str:
        with self._rx_cond:
            if not self._rx_q and not self.closing:
                self._rx_cond.wait(timeout)
            if self._rx_q:
                return self._rx_q.pop(0)
            raise ws.WsClosed(1000, "eof")

    def ping(self) -> None:
        pass

    def start_close(self, code: int = 1000, reason: str = "") -> None:
        self.closing = True
        self.release_ev.set()
        with self._rx_cond:
            self._rx_cond.notify_all()

    def close(self, code: int = 1000, reason: str = "") -> None:
        self.start_close(code, reason)

    def drop_queued(self, tag: str) -> int:
        with self._lock:
            before = len(self._queued)
            self._queued = [item for item in self._queued if item[1] != tag]
            dropped = before - len(self._queued)
            self.dropped_tags.append(tag)
            self.release_ev.set()
            self._tx_cond.notify_all()
            return dropped

    def drain(self, tag: str, guard=None) -> bool:
        with self._lock:
            if self.closing or (guard is not None and not guard()):
                return False
            # Flush any remaining queued items for this tag in order.
            remaining = []
            for msg, item_tag, on_deq in self._queued:
                if item_tag == tag:
                    if callable(on_deq):
                        on_deq()
                    self._tx_events.append(json.loads(msg))
                else:
                    remaining.append((msg, item_tag, on_deq))
            self._queued = remaining
            self._tx_cond.notify_all()
            return True

    def send(self, message: str | bytes, *, tag: str | None = None, reserve: int = 0,
             timeout: float | None = None, guard=None, on_dequeue=None) -> bool:
        ev = json.loads(message) if isinstance(message, str) else {}
        is_delta = ev.get("type") in ("response.text.delta", "response.output_text.delta")
        if is_delta:
            idx = self._delta_seen
            self._delta_seen += 1
            if self.hold_delta_index is not None and idx == self.hold_delta_index:
                if self.drop_via_queue:
                    with self._lock:
                        if guard is not None and not guard():
                            return False
                        self._queued.append((message, tag, on_dequeue))
                    self.held_ev.set()
                    self.release_ev.wait(3.0)
                    return True
                # Hold BEFORE guard check so cancel flips guard() to False and drops the delta.
                self.held_ev.set()
                self.release_ev.wait(3.0)
                if guard is not None and not guard():
                    return False
        with self._lock:
            if guard is not None and not guard():
                return False
            if callable(on_dequeue):
                on_dequeue()
            self._tx_events.append(ev)
            self._tx_cond.notify_all()
            return True

    def wait_for_event(self, predicate, timeout: float = 3.0) -> dict:
        with self._tx_cond:
            deadline = threading.Event()
            for _ in range(150):
                for ev in self._tx_events:
                    if predicate(ev):
                        return ev
                self._tx_cond.wait(0.02)
        raise AssertionError(f"Timed out waiting for event; saw {[e.get('type') for e in self._tx_events]}")

    def snapshot_events(self) -> list[dict]:
        with self._lock:
            return list(self._tx_events)


class TestRealtimeTextOnlyCancelCommitBoundary(unittest.TestCase):
    """Offline deterministic tests sealing Issue #803 across both GA and legacy P3A."""

    def _run_cancel_scenario(
        self,
        *,
        wire_protocol: str,
        hold_delta_index: int | None,
        drop_via_queue: bool = False,
        cancel_turn1: bool = True,
    ) -> tuple[list[dict], list[list[dict]]]:
        import realtime_bridge as rb

        seen_prompts: list[list[dict]] = []
        turn_idx = [0]

        class _TwoClauseLlm:
            def run_turn(self, messages, *, on_text, cancel_event, on_tx_id=None, **kwargs):
                seen_prompts.append(list(messages))
                cur = turn_idx[0]
                turn_idx[0] += 1
                if cur == 0:
                    on_text("First sentence. ")
                    on_text("Second dropped sentence.")
                else:
                    on_text("Followup ok.")

        fake_ws = _DeterministicFakeWs(hold_delta_index=hold_delta_index, drop_via_queue=drop_via_queue)
        sess = rb.RealtimeSession(
            fake_ws,
            stt_factory=None,
            llm=_TwoClauseLlm(),
            tts=None,
            model="minicpm-o-5.5",
            wire_protocol=wire_protocol,
        )
        t = threading.Thread(target=sess.run, daemon=True)
        t.start()
        try:
            fake_ws.wait_for_event(lambda e: e.get("type") == "session.created")
            fake_ws.push_client_event({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 1"}]},
            })
            fake_ws.wait_for_event(
                lambda e: e.get("type") in ("conversation.item.created", "conversation.item.added")
            )
            fake_ws.push_client_event({"type": "response.create"})
            if cancel_turn1:
                self.assertTrue(fake_ws.held_ev.wait(3.0))
                fake_ws.push_client_event({"type": "response.cancel"})
            done1 = fake_ws.wait_for_event(lambda e: e.get("type") == "response.done")
            done1_id = done1["response"]["id"]

            # Turn 2 verifies exact conversation history committed into the next LLM prompt.
            fake_ws.hold_delta_index = None
            fake_ws.push_client_event({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 2"}]},
            })
            fake_ws.wait_for_event(
                lambda e: e.get("type") in ("conversation.item.created", "conversation.item.added")
                and e.get("item", {}).get("content", [{}])[0].get("text") == "Turn 2"
            )
            fake_ws.push_client_event({"type": "response.create"})
            fake_ws.wait_for_event(
                lambda e: e.get("type") == "response.done" and e["response"]["id"] != done1_id
            )
        finally:
            fake_ws.close()
            t.join(timeout=3.0)
        return fake_ws.snapshot_events(), seen_prompts

    def test_mid_turn_cancel_never_commits_undelivered_second_delta_ga_and_p3a(self) -> None:
        for proto in ("p3a", "ga"):
            for drop_via_queue in (False, True):
                with self.subTest(wire_protocol=proto, drop_via_queue=drop_via_queue):
                    events, prompts = self._run_cancel_scenario(
                        wire_protocol=proto,
                        hold_delta_index=1,
                        drop_via_queue=drop_via_queue,
                        cancel_turn1=True,
                    )
                    done_type = "response.output_text.done" if proto == "ga" else "response.text.done"
                    content_type = "output_text" if proto == "ga" else "text"
                    dones = [e for e in events if e.get("type") == "response.done"]
                    self.assertGreaterEqual(len(dones), 2)
                    t1_done = dones[0]["response"]
                    self.assertEqual(t1_done["status"], "cancelled")
                    self.assertEqual(len(t1_done["output"]), 1)
                    self.assertEqual(t1_done["output"][0]["content"][0]["type"], content_type)
                    self.assertEqual(t1_done["output"][0]["content"][0]["text"].strip(), "First sentence.")
                    self.assertNotIn("Second dropped", t1_done["output"][0]["content"][0]["text"])

                    text_dones = [e for e in events if e.get("type") == done_type]
                    self.assertGreaterEqual(len(text_dones), 2)
                    self.assertEqual(text_dones[0]["text"].strip(), "First sentence.")
                    self.assertNotIn("Second dropped", text_dones[0]["text"])

                    # Turn 2 prompt must retain ONLY the committed first delta, never the dropped second delta!
                    self.assertGreaterEqual(len(prompts), 2)
                    assistant_msgs = [m["content"] for m in prompts[1] if m["role"] == "assistant"]
                    self.assertEqual(len(assistant_msgs), 1)
                    self.assertEqual(assistant_msgs[0].strip(), "First sentence.")
                    self.assertNotIn("Second dropped", assistant_msgs[0])

    def test_pre_first_delta_cancel_commits_zero_assistant_history_ga_and_p3a(self) -> None:
        for proto in ("p3a", "ga"):
            with self.subTest(wire_protocol=proto):
                events, prompts = self._run_cancel_scenario(
                    wire_protocol=proto,
                    hold_delta_index=0,
                    drop_via_queue=False,
                    cancel_turn1=True,
                )
                done_type = "response.output_text.done" if proto == "ga" else "response.text.done"
                dones = [e for e in events if e.get("type") == "response.done"]
                t1_done = dones[0]["response"]
                self.assertEqual(t1_done["status"], "cancelled")
                self.assertEqual(t1_done["output"], [])
                # No text.done emitted for Turn 1!
                t1_text_dones = [
                    e for e in events if e.get("type") == done_type and e.get("response_id") == t1_done["id"]
                ]
                self.assertEqual(t1_text_dones, [])
                # Next turn's prompt has ZERO phantom assistant history from cancelled Turn 1.
                self.assertGreaterEqual(len(prompts), 2)
                self.assertEqual([m for m in prompts[1] if m["role"] == "assistant"], [])

    def test_natural_completion_control_preserves_full_text_ga_and_p3a(self) -> None:
        for proto in ("p3a", "ga"):
            with self.subTest(wire_protocol=proto):
                events, prompts = self._run_cancel_scenario(
                    wire_protocol=proto,
                    hold_delta_index=None,
                    cancel_turn1=False,
                )
                dones = [e for e in events if e.get("type") == "response.done"]
                t1_done = dones[0]["response"]
                self.assertEqual(t1_done["status"], "completed")
                full_text = t1_done["output"][0]["content"][0]["text"]
                self.assertIn("First sentence.", full_text)
                self.assertIn("Second dropped sentence.", full_text)
                assistant_msgs = [m["content"] for m in prompts[1] if m["role"] == "assistant"]
                self.assertEqual(len(assistant_msgs), 1)
                self.assertIn("Second dropped sentence.", assistant_msgs[0])


class TestSuiteDNativeOmniWithoutVoiceServer(unittest.TestCase):
    """Wave EB: full Suite D (all 5 live multi-frame WS checks) with NO --voice-server (direct + b70d)."""

    def _start_auto_wired_omni_server(self, *, max_cache_pictures: int = 16):
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from arcane.benchmarks import bench_minicpmo_w75m5m_e2e as harness

        tok = harness._OfflineMiniCpmOTokenizer()
        eng = harness._OfflinePoolEngine(
            worker_id="mco-w75m5m-no-vs-0",
            pid=9401,
            tok=tok,
            max_cache_pictures=max_cache_pictures,
        )
        # Ensure real auto-wiring path (omni_video_pipeline_factory=None, voice_server="")!
        pool = us.ReplicaPool([us.ReplicaWorker(0, "0", eng, None)])
        handler_cls = us.make_http_handler(
            pool,
            tok,
            "test",
            "minicpm-o-5.5",
            ["0"],
            0,
            voice_server="",
            omni_video_pipeline_factory=None,
            tool_dialect="off",
            chat_template="",
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        srv.daemon_threads = True
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        self.addCleanup(th.join, 3.0)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return harness, eng, srv.server_address[1]

    def test_suite_d_direct_universal_server_without_voice_server(self) -> None:
        harness, eng, port = self._start_auto_wired_omni_server(max_cache_pictures=16)
        res = harness.run_suite_d_796_realtime_ws(
            server_url=f"http://127.0.0.1:{port}",
            allow_offline_stub=False,
            engine_inspector=eng,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["mode"], "live_remote")
        self.assertTrue(res["cancel_verified"], res)
        self.assertTrue(res["reset_isolation_verified"], res)
        self.assertTrue(res["prompt_id_proof_verified"], res)
        self.assertFalse(res["checks"]["audio_interleave_and_cache_turnover"]["audio_interleave_active"])
        self.assertEqual(eng.evicted_violations, [])

    def test_suite_d_via_b70d_ws_proxy_without_voice_server_and_eviction_recovery(self) -> None:
        harness, eng, up_port = self._start_auto_wired_omni_server(max_cache_pictures=16)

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
            process=mock.Mock(pid=9402, poll=mock.Mock(return_value=None)),
            log_path=Path("/tmp/omni_suite_d.log"),
            started_at=0.0,
        )
        slot = b70_daemon.ManagedSlot(name="minicpm-o-5.5", handle=handle)
        ctrl.slots["minicpm-o-5.5"] = slot
        ctrl.primary_slot = "minicpm-o-5.5"

        d_srv = b70_daemon.ThreadingHTTPServer(("127.0.0.1", 0), b70_daemon.make_handler(ctrl))
        d_srv.daemon_threads = True
        d_th = threading.Thread(target=d_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        d_th.start()
        self.addCleanup(d_th.join, 3.0)
        self.addCleanup(d_srv.server_close)
        self.addCleanup(d_srv.shutdown)
        self.addCleanup(ctrl.closing.set)
        d_port = d_srv.server_address[1]

        res = harness.run_suite_d_796_realtime_ws(
            server_url=f"http://127.0.0.1:{d_port}",
            allow_offline_stub=False,
            engine_inspector=eng,
        )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["cancel_verified"], res)
        self.assertTrue(res["reset_isolation_verified"], res)
        self.assertTrue(res["prompt_id_proof_verified"], res)
        self.assertEqual(eng.evicted_violations, [])

        # Confirm b70d released slot.in_flight & requests_active cleanly after Suite D WS close.
        ev = threading.Event()
        for _ in range(100):
            with ctrl.lock:
                infl = slot.in_flight
            with ctrl.metrics_lock:
                act = ctrl.requests_active
            if infl == 0 and act == 0:
                break
            ev.wait(0.02)
        with ctrl.lock:
            self.assertEqual(slot.in_flight, 0)
        with ctrl.metrics_lock:
            self.assertEqual(ctrl.requests_active, 0)

        # Same-worker LRU eviction recovery without --voice-server:
        # Append 2 frames (fills 2-slot cache), evict both externally via _register_image, then run a turn!
        from arcane.benchmarks import vision_fixtures as vf

        _h2, ev_eng, ev_port = self._start_auto_wired_omni_server(max_cache_pictures=2)
        with ws.ws_connect(f"ws://127.0.0.1:{ev_port}/v1/realtime", protocols=("realtime",), timeout=10.0) as cli:
            self.assertEqual(json.loads(cli.recv(5.0))["type"], "session.created")
            old_fid = None
            for idx in range(2):
                frame = vf.generate_ocr_ui_frame(64, 64, seed=8100 + idx)
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": frame.width,
                    "height": frame.height,
                    "timestamp_ms": 100 * (idx + 1),
                    "rgb_base64": base64.b64encode(frame.rgb_bytes).decode("ascii"),
                }))
                proc_evs = _recv_until(cli, "input_video_buffer.processed")
                old_fid = (proc_evs[-1].get("commit_receipt") or {}).get("metadata", {}).get("first_id")
            self.assertIsInstance(old_fid, int)
            # Evict both frames from the worker's 2-slot LRU cache via external picture registrations.
            for ext_seed in (8200, 8201):
                ext_frame = vf.generate_ocr_ui_frame(64, 64, seed=ext_seed)
                us._register_image(ev_eng, (ext_frame.width, ext_frame.height, ext_frame.rgb_bytes))
            self.assertIn(old_fid, ev_eng._evicted_ids)

            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "After eviction"}]},
            }))
            _recv_until(cli, "conversation.item.created")
            cli.send(json.dumps({"type": "response.create"}))
            evs = _recv_until(cli, "response.done")
            self.assertEqual(evs[-1]["response"]["status"], "completed", evs[-1])
        last_prompt = ev_eng.fed_prompts[-1] if ev_eng.fed_prompts else []
        fresh_ids = [tid for tid in last_prompt if tid >= 300000]
        self.assertTrue(fresh_ids)
        self.assertNotIn(old_fid, fresh_ids)
        self.assertTrue(all(tid in ev_eng._resident_ids for tid in fresh_ids))
        self.assertEqual(ev_eng.evicted_violations, [])


if __name__ == "__main__":
    unittest.main()
