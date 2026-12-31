"""Regression tests for #810 (daemon hot-swap lock decoupling) and #807 (detached owned-child cleanup)."""
from __future__ import annotations

import base64
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_CLI_DIR = Path(__file__).resolve().parent
if str(_CLI_DIR) not in sys.path:
    sys.path.insert(0, str(_CLI_DIR))

from b70_cli import daemon, planner  # noqa: E402


def _make_fake_handle(model_id: str, port: int, cards: list[int], pid: int = 1000) -> SimpleNamespace:
    plan = SimpleNamespace(
        model_id=model_id,
        model_path=f"/models/{model_id}.gguf",
        backend="b70-universal",
        tier="1",
        effective_quality="balanced",
        requested_quality="balanced",
        fidelity_badge="BALANCED | FP16 KV",
        quality_warning=None,
        profile="single",
        cards=list(cards),
        reserved_cards=list(cards),
        vision_helper_card=None,
        topology_label=f"1xB70 (card {cards[0]})",
        ctx=8192,
        concurrency=1,
        host="127.0.0.1",
        port=port,
        ctxkeeper_port=None,
        command=["python3", "universal_server.py", "--kv", "f16"],
        env={},
        cwd=".",
        host_cache_budget=None,
        cleanup_temp_files=lambda: None,
    )
    return SimpleNamespace(
        plan=plan,
        process=SimpleNamespace(pid=pid),
        ctxkeeper_process=None,
        log_path=Path(f"{model_id}.log"),
        started_at=time.time(),
        alive=True,
        base_url=lambda: f"http://127.0.0.1:{port}",
        ctxkeeper_url=lambda: None,
    )


def _start_minimal_ws_echo_server() -> tuple[socket.socket, int, threading.Event, threading.Thread]:
    """Minimal loopback RFC 6455 WebSocket server accepting 101 upgrade and closing cleanly."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def _serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(2.0)
                req = b""
                while b"\r\n\r\n" not in req:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    req += chunk
                key = ""
                for line in req.decode("latin-1", errors="replace").split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                        break
                accept = base64.b64encode(
                    hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                ).decode("ascii")
                resp = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n"
                    "\r\n"
                ).encode("ascii")
                conn.sendall(resp)
                # Send a tiny unmasked text frame "ok" (0x81 0x02 ok) then close frame (0x88 0x00).
                conn.sendall(b"\x81\x02ok\x88\x00")
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    return srv, port, stop, th


class TestHotSwapLockDecoupling810(unittest.TestCase):
    def _make_controller(self, omni_port: int = 18400) -> tuple[daemon.DaemonController, daemon.ManagedSlot, daemon.ManagedSlot]:
        ctrl = daemon.DaemonController("127.0.0.1", 8000, auto_switch=False)
        omni_h = _make_fake_handle("minicpm-o-5.5", omni_port, [4], pid=4001)
        muse_h = _make_fake_handle("muse", 18500, [5], pid=5001)
        omni_slot = daemon.ManagedSlot(name="omni", handle=omni_h)
        muse_slot = daemon.ManagedSlot(name="muse", handle=muse_h)
        ctrl.slots["omni"] = omni_slot
        ctrl.slots["muse"] = muse_slot
        ctrl.primary_slot = "omni"
        return ctrl, omni_slot, muse_slot

    def _mock_entry(self, model_id: str = "muse") -> SimpleNamespace:
        return SimpleNamespace(
            id=model_id,
            family="muse",
            architecture="muse-glimmer",
            engine="b70-universal",
            local_path=f"/models/{model_id}.gguf",
            drafter_path=None,
        )

    def test_unaffected_routes_models_and_ws_stay_fast_during_slow_hotswap(self) -> None:
        ws_srv, ws_port, ws_stop, ws_th = _start_minimal_ws_echo_server()
        self.addCleanup(lambda: (ws_stop.set(), ws_srv.close(), ws_th.join(timeout=2)))

        ctrl, omni_slot, muse_slot = self._make_controller(omni_port=ws_port)
        # Start a real loopback daemon HTTP/WS server backed by ctrl.
        http_srv = daemon.ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl))
        daemon_port = http_srv.server_address[1]
        http_th = threading.Thread(target=http_srv.serve_forever, daemon=True)
        http_th.start()
        self.addCleanup(lambda: (http_srv.shutdown(), http_srv.server_close(), http_th.join(timeout=2)))

        stop_entered = threading.Event()
        allow_stop = threading.Event()
        start_entered = threading.Event()
        allow_start = threading.Event()
        stopped_handles: list[object] = []

        def fake_stop(handle):
            stopped_handles.append(handle)
            stop_entered.set()
            allow_stop.wait(timeout=5.0)

        def fake_start(plan, wait_ready_s=300.0, check_cancelled=None):
            start_entered.set()
            # Hold for >= 500ms or until released to simulate slow model reload.
            allow_start.wait(timeout=5.0)
            if check_cancelled:
                check_cancelled()
            return _make_fake_handle("muse", plan.port, plan.cards, pid=5002)

        fake_doc = SimpleNamespace(
            b70_count=6,
            free_b70_cards=[0, 1, 2, 3],
            free_supported_arc_cards=[0, 1, 2, 3],
            gpus=[{"index": i, "busy": i in (4, 5)} for i in range(6)],
            sycl_runtime={"ok": True},
        )
        fake_plan = _make_fake_handle("muse", 18501, [5], pid=5002).plan
        load_result: dict[str, object] = {}

        def run_swap() -> None:
            try:
                load_result["res"] = ctrl.load_model({
                    "model": "muse",
                    "slot": "muse",
                    "keep_existing": True,
                    "cards": [5],
                })
            except BaseException as exc:
                load_result["err"] = exc

        with (
            mock.patch.object(daemon, "resolve_model", return_value=self._mock_entry("muse")),
            mock.patch.object(daemon, "serving_flags", return_value=[]),
            mock.patch.object(daemon, "run_doctor", return_value=fake_doc),
            mock.patch.object(daemon, "report_to_dict", return_value={
                "b70_count": 6, "free_b70_cards": [0, 1, 2, 3],
                "gpus": [{"index": i, "busy": False} for i in range(6)],
                "sycl_runtime": {"ok": True},
            }),
            mock.patch.object(daemon, "build_launch_plan", return_value=fake_plan),
            mock.patch.object(daemon, "stop_worker", side_effect=fake_stop),
            mock.patch.object(daemon, "start_worker", side_effect=fake_start),
        ):
            swap_thread = threading.Thread(target=run_swap, daemon=True)
            swap_thread.start()

            # Phase 1: while stop_worker is blocked, unaffected route & /v1/models must NOT block!
            self.assertTrue(stop_entered.wait(timeout=3.0))
            t0 = time.perf_counter()
            routed_stop = ctrl.route_slot("omni", allow_fallback=False)
            self.assertIs(routed_stop, omni_slot)
            self.assertIsNone(ctrl.route_slot("muse", allow_fallback=False))
            self.assertTrue(ctrl.begin_request(omni_slot))
            ctrl.finish_request("omni", 10, 5, 1.0, 50.0, 0.01, False, 200, slot=omni_slot)
            stop_phase_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(stop_phase_ms, 50.0)
            allow_stop.set()

            # Phase 2: while start_worker is blocked (>= 500ms), verify live HTTP /v1/models AND
            # live WebSocket /v1/realtime?model=omni complete in < 50ms BEFORE start_worker finishes!
            self.assertTrue(start_entered.wait(timeout=3.0))
            start_hold_t0 = time.perf_counter()

            t_models = time.perf_counter()
            conn = http.client.HTTPConnection("127.0.0.1", daemon_port, timeout=2.0)
            try:
                conn.request("GET", "/v1/models")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
            finally:
                conn.close()
            models_ms = (time.perf_counter() - t_models) * 1000.0
            ids = {item["id"] for item in body["data"]}
            self.assertIn("omni", ids)
            self.assertNotIn("muse", ids)  # Never expose half-loaded slot!
            self.assertLess(models_ms, 100.0)

            # Live WebSocket upgrade to unaffected `omni` slot while `muse` is blocked in start_worker!
            t_ws = time.perf_counter()
            with socket.create_connection(("127.0.0.1", daemon_port), timeout=2.0) as sock:
                ws_req = (
                    "GET /v1/realtime?model=omni HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{daemon_port}\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                    "Sec-WebSocket-Version: 13\r\n"
                    "\r\n"
                ).encode("ascii")
                sock.sendall(ws_req)
                raw = b""
                while b"\r\n\r\n" not in raw:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    raw += chunk
                self.assertIn(b"101 Switching Protocols", raw)
                payload = raw.split(b"\r\n\r\n", 1)[1]
                if b"ok" not in payload:
                    payload += sock.recv(64)
                self.assertIn(b"ok", payload)
            ws_ms = (time.perf_counter() - t_ws) * 1000.0
            self.assertLess(ws_ms, 100.0)
            print(
                f"  [#810 latency during >=500ms swap] stop_phase_route={stop_phase_ms:.2f}ms "
                f"http_v1_models={models_ms:.2f}ms ws_omni_101={ws_ms:.2f}ms",
                flush=True,
            )

            # Target slot `muse` is still not routable and Card 5 is still reserved in status().
            self.assertIsNone(ctrl.route_slot("muse", allow_fallback=False))
            st_mid = ctrl.status()
            self.assertNotIn(5, st_mid["hardware"]["free_b70_cards"])

            # Hold start_worker to >= 500ms total to prove all unaffected calls finished well before release!
            rem = 0.52 - (time.perf_counter() - start_hold_t0)
            if rem > 0:
                time.sleep(rem)
            allow_start.set()
            swap_thread.join(timeout=5.0)

        self.assertNotIn("err", load_result)
        self.assertEqual(len(stopped_handles), 1)
        self.assertIs(stopped_handles[0], muse_slot.handle)
        self.assertIs(ctrl.route_slot("omni", allow_fallback=False), omni_slot)
        new_muse = ctrl.route_slot("muse", allow_fallback=False)
        self.assertIsNotNone(new_muse)
        self.assertEqual(new_muse.handle.process.pid, 5002)

    def test_concurrent_mutations_serialize_and_failures_and_shutdown_clear_reservations(self) -> None:
        ctrl, omni_slot, muse_slot = self._make_controller()
        first_entered = threading.Event()
        allow_first = threading.Event()
        start_calls: list[int] = []
        concurrent_overlap = False
        in_start = threading.Event()

        def fake_start(plan, wait_ready_s=300.0, check_cancelled=None):
            nonlocal concurrent_overlap
            if in_start.is_set():
                concurrent_overlap = True
            in_start.set()
            try:
                call_idx = len(start_calls) + 1
                start_calls.append(call_idx)
                if call_idx == 1:
                    first_entered.set()
                    allow_first.wait(timeout=5.0)
                if check_cancelled:
                    check_cancelled()
                return _make_fake_handle("muse", plan.port, plan.cards, pid=6000 + call_idx)
            finally:
                in_start.clear()

        fake_doc = SimpleNamespace(
            b70_count=6,
            free_b70_cards=[0, 1, 2, 3],
            free_supported_arc_cards=[0, 1, 2, 3],
            gpus=[{"index": i, "busy": False} for i in range(6)],
            sycl_runtime={"ok": True},
        )
        fake_plan = _make_fake_handle("muse", 18502, [5], pid=6001).plan

        with (
            mock.patch.object(daemon, "resolve_model", return_value=self._mock_entry("muse")),
            mock.patch.object(daemon, "serving_flags", return_value=[]),
            mock.patch.object(daemon, "run_doctor", return_value=fake_doc),
            mock.patch.object(daemon, "report_to_dict", return_value={
                "b70_count": 6, "free_b70_cards": [0, 1, 2, 3],
                "gpus": [{"index": i, "busy": False} for i in range(6)],
                "sycl_runtime": {"ok": True},
            }),
            mock.patch.object(daemon, "build_launch_plan", return_value=fake_plan),
            mock.patch.object(daemon, "stop_worker"),
            mock.patch.object(daemon, "start_worker", side_effect=fake_start),
        ):
            # 1) Busy in-flight slot refusal stays intact!
            self.assertTrue(ctrl.begin_request(muse_slot))
            with self.assertRaises(daemon.SlotBusyError):
                ctrl.load_model({"model": "muse", "slot": "muse", "keep_existing": True, "cards": [5]})
            ctrl.finish_request("muse", 1, 1, 1.0, 10.0, 0.01, False, 200, slot=muse_slot)

            # 2) Two concurrent loads on the same slot serialize cleanly without overlapping start_worker!
            errs: list[BaseException] = []
            def do_load():
                try:
                    ctrl.load_model({"model": "muse", "slot": "muse", "keep_existing": True, "cards": [5]})
                except BaseException as exc:
                    errs.append(exc)

            t1 = threading.Thread(target=do_load, daemon=True)
            t2 = threading.Thread(target=do_load, daemon=True)
            t1.start()
            self.assertTrue(first_entered.wait(timeout=3.0))
            t2.start()
            time.sleep(0.08)
            # While t1 is in start_worker, t2 MUST be serialized behind _mutation_lock.
            self.assertEqual(start_calls, [1])
            allow_first.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertEqual(errs, [])
            self.assertFalse(concurrent_overlap)
            self.assertEqual(start_calls, [1, 2])
            self.assertEqual(ctrl.route_slot("muse", allow_fallback=False).handle.process.pid, 6002)

            # 3) Failed start_worker clears card/slot reservations and preserves unaffected omni slot.
            with mock.patch.object(daemon, "start_worker", side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    ctrl.load_model({"model": "muse", "slot": "muse", "keep_existing": True, "cards": [5]})
            self.assertEqual(ctrl._reserved_cards, {})
            self.assertEqual(ctrl._reserved_slots, set())
            self.assertIs(ctrl.route_slot("omni", allow_fallback=False), omni_slot)

            # 4) Shutdown during in-flight start_worker wakes cancellation and clears reservations cleanly.
            shut_entered = threading.Event()
            shut_err: list[BaseException] = []

            def blocking_start(plan, wait_ready_s=300.0, check_cancelled=None):
                shut_entered.set()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if check_cancelled:
                        check_cancelled()
                    time.sleep(0.02)
                return _make_fake_handle("muse", plan.port, plan.cards, pid=6999)

            with mock.patch.object(daemon, "start_worker", side_effect=blocking_start):
                t3 = threading.Thread(
                    target=lambda: self._capture_exc(
                        shut_err,
                        lambda: ctrl.load_model({"model": "muse", "slot": "muse", "keep_existing": True, "cards": [5]}),
                    ),
                    daemon=True,
                )
                t3.start()
                self.assertTrue(shut_entered.wait(timeout=3.0))
                ctrl.shutdown()
                t3.join(timeout=5.0)
            self.assertEqual(len(shut_err), 1)
            self.assertIsInstance(shut_err[0], daemon.DaemonClosingError)
            self.assertEqual(ctrl._reserved_cards, {})
            self.assertEqual(ctrl._reserved_slots, set())
            self.assertEqual(ctrl.slots, {})

    def test_810_comment2_http_and_ws_targeting_swapping_or_unloaded_model_never_fallback_to_omni(self) -> None:
        """#810 comments #1/#2: explicit HTTP/WS targeting swapping/unloading/unloaded model never routes to sole survivor."""
        from http.server import BaseHTTPRequestHandler

        omni_http_hits: list[str] = []
        omni_ws_hits: list[str] = []

        # Minimal combined loopback upstream for `omni` handling BOTH HTTP POST and RFC 6455 WS upgrade!
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(16)
        srv_sock.settimeout(0.2)
        omni_port = srv_sock.getsockname()[1]
        srv_stop = threading.Event()

        def _omni_upstream() -> None:
            while not srv_stop.is_set():
                try:
                    conn, _ = srv_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    conn.settimeout(2.0)
                    raw = b""
                    while b"\r\n\r\n" not in raw:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        raw += chunk
                    head, _, rest = raw.partition(b"\r\n\r\n")
                    head_txt = head.decode("latin-1", errors="replace")
                    lines = head_txt.split("\r\n")
                    req_line = lines[0] if lines else ""
                    hdrs = {}
                    for ln in lines[1:]:
                        if ":" in ln:
                            hk, hv = ln.split(":", 1)
                            hdrs[hk.strip().lower()] = hv.strip()
                    if hdrs.get("upgrade", "").lower() == "websocket":
                        omni_ws_hits.append(req_line)
                        key = hdrs.get("sec-websocket-key", "")
                        accept = base64.b64encode(
                            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                        ).decode("ascii")
                        conn.sendall(
                            (
                                "HTTP/1.1 101 Switching Protocols\r\n"
                                "Upgrade: websocket\r\n"
                                "Connection: Upgrade\r\n"
                                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                            ).encode("ascii")
                        )
                        conn.sendall(b"\x81\x02ok\x88\x00")
                    else:
                        cl = int(hdrs.get("content-length", "0") or "0")
                        while len(rest) < cl:
                            chunk = conn.recv(4096)
                            if not chunk:
                                break
                            rest += chunk
                        omni_http_hits.append(rest.decode("utf-8", errors="replace"))
                        body = json.dumps({
                            "id": "chatcmpl-omni",
                            "model": "minicpm-o-5.5",
                            "choices": [{"message": {"role": "assistant", "content": "omni_ok"}}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                        }).encode("utf-8")
                        conn.sendall(
                            (
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: application/json\r\n"
                                f"Content-Length: {len(body)}\r\n"
                                "Connection: close\r\n\r\n"
                            ).encode("ascii")
                            + body
                        )
                except OSError:
                    pass
                finally:
                    try:
                        conn.close()
                    except OSError:
                        pass

        up_th = threading.Thread(target=_omni_upstream, daemon=True)
        up_th.start()
        self.addCleanup(lambda: (srv_stop.set(), srv_sock.close(), up_th.join(timeout=2)))

        ctrl = daemon.DaemonController("127.0.0.1", 8000, auto_switch=False)
        omni_h = _make_fake_handle("minicpm-o-5.5", omni_port, [4], pid=4001)
        muse_h = _make_fake_handle("muse-glimmer-1.5-30b", 18500, [5], pid=5001)
        omni_slot = daemon.ManagedSlot(name="omni", handle=omni_h)
        muse_slot = daemon.ManagedSlot(name="muse", handle=muse_h)
        ctrl.slots["omni"] = omni_slot
        ctrl.slots["muse"] = muse_slot
        ctrl.primary_slot = "omni"

        http_srv = daemon.ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl))
        daemon_port = http_srv.server_address[1]
        http_th = threading.Thread(target=http_srv.serve_forever, daemon=True)
        http_th.start()
        self.addCleanup(lambda: (http_srv.shutdown(), http_srv.server_close(), http_th.join(timeout=2)))

        def _post_chat(model_name: str) -> tuple[int, dict[str, str], dict]:
            conn = http.client.HTTPConnection("127.0.0.1", daemon_port, timeout=2.0)
            try:
                payload = json.dumps({"model": model_name, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                data = json.loads(resp.read().decode("utf-8"))
                return resp.status, hdrs, data
            finally:
                conn.close()

        def _ws_probe(query_model: str) -> tuple[str, bytes]:
            with socket.create_connection(("127.0.0.1", daemon_port), timeout=2.0) as sock:
                ws_req = (
                    f"GET /v1/realtime?model={query_model} HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{daemon_port}\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                    "Sec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                sock.sendall(ws_req)
                raw = b""
                while b"\r\n\r\n" not in raw:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    raw += chunk
                head_txt = raw.split(b"\r\n\r\n", 1)[0].decode("latin-1", errors="replace")
                status_line = head_txt.split("\r\n", 1)[0]
                body_bytes = raw.split(b"\r\n\r\n", 1)[1]
                if "101" in status_line:
                    if b"ok" not in body_bytes:
                        body_bytes += sock.recv(64)
                else:
                    sock.settimeout(0.2)
                    try:
                        while True:
                            more = sock.recv(4096)
                            if not more:
                                break
                            body_bytes += more
                    except OSError:
                        pass
                return status_line, body_bytes

        # --- Part 1: Hot-swap of `muse` (stop + slow start) ---
        stop_entered = threading.Event()
        allow_stop = threading.Event()
        start_entered = threading.Event()
        allow_start = threading.Event()
        load_err: list[BaseException] = []

        def fake_stop(handle):
            stop_entered.set()
            allow_stop.wait(timeout=5.0)

        def fake_start(plan, wait_ready_s=300.0, check_cancelled=None):
            start_entered.set()
            allow_start.wait(timeout=5.0)
            if check_cancelled:
                check_cancelled()
            return _make_fake_handle("muse-glimmer-1.5-30b", plan.port, plan.cards, pid=5002)

        fake_doc = SimpleNamespace(
            b70_count=6, free_b70_cards=[0, 1, 2, 3], free_supported_arc_cards=[0, 1, 2, 3],
            gpus=[{"index": i, "busy": i in (4, 5)} for i in range(6)], sycl_runtime={"ok": True},
        )
        fake_plan = _make_fake_handle("muse-glimmer-1.5-30b", 18501, [5], pid=5002).plan

        with (
            mock.patch.object(daemon, "resolve_model", return_value=self._mock_entry("muse-glimmer-1.5-30b")),
            mock.patch.object(daemon, "serving_flags", return_value=[]),
            mock.patch.object(daemon, "run_doctor", return_value=fake_doc),
            mock.patch.object(daemon, "report_to_dict", return_value={
                "b70_count": 6, "free_b70_cards": [0, 1, 2, 3],
                "gpus": [{"index": i, "busy": False} for i in range(6)], "sycl_runtime": {"ok": True},
            }),
            mock.patch.object(daemon, "build_launch_plan", return_value=fake_plan),
            mock.patch.object(daemon, "stop_worker", side_effect=fake_stop),
            mock.patch.object(daemon, "start_worker", side_effect=fake_start),
        ):
            swap_th = threading.Thread(
                target=lambda: self._capture_exc(
                    load_err,
                    lambda: ctrl.load_model({"model": "muse-glimmer-1.5-30b", "slot": "muse", "keep_existing": True, "cards": [5]}),
                ),
                daemon=True,
            )
            swap_th.start()

            # Phase A (during stop_worker): HTTP & WS targeting `muse` / `muse-glimmer-1.5-30b` MUST return 503, NEVER hit omni!
            self.assertTrue(stop_entered.wait(timeout=3.0))
            for target_name in ("muse", "muse-chat", "muse-glimmer-1.5-30b"):
                st, hdrs, body = _post_chat(target_name)
                self.assertEqual(st, 503, f"stop-phase HTTP {target_name} must return 503, got {st} {body}")
                self.assertEqual(hdrs.get("retry-after"), "2")
                self.assertEqual(body["error"]["code"], "model_reloading")
            ws_st, ws_body = _ws_probe("muse")
            self.assertIn("503", ws_st)
            self.assertIn(b"model_reloading", ws_body)
            self.assertEqual(omni_http_hits, [])
            self.assertEqual(omni_ws_hits, [])

            # Unaffected `omni` HTTP + WS stay fast and succeed!
            t0 = time.perf_counter()
            st_omni, hdrs_omni, body_omni = _post_chat("omni")
            omni_http_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(st_omni, 200)
            self.assertEqual(hdrs_omni.get("x-b70-slot"), "omni")
            self.assertEqual(body_omni["choices"][0]["message"]["content"], "omni_ok")
            self.assertLess(omni_http_ms, 100.0)
            self.assertEqual(len(omni_http_hits), 1)
            allow_stop.set()

            # Phase B (during start_worker): HTTP & WS targeting `muse` MUST return 503 even with auto_switch=True!
            self.assertTrue(start_entered.wait(timeout=3.0))
            ctrl.auto_switch = True
            st_as, hdrs_as, body_as = _post_chat("muse")
            self.assertEqual(st_as, 503)
            self.assertEqual(body_as["error"]["code"], "model_reloading")
            self.assertEqual(hdrs_as.get("retry-after"), "2")
            ctrl.auto_switch = False

            ws_st2, ws_body2 = _ws_probe("muse-glimmer-1.5-30b")
            self.assertIn("503", ws_st2)
            self.assertIn(b"model_reloading", ws_body2)
            self.assertEqual(len(omni_http_hits), 1)
            self.assertEqual(len(omni_ws_hits), 0)

            t_ws = time.perf_counter()
            ws_ok, ws_payload = _ws_probe("omni")
            omni_ws_ms = (time.perf_counter() - t_ws) * 1000.0
            self.assertIn("101", ws_ok)
            self.assertIn(b"ok", ws_payload)
            self.assertLess(omni_ws_ms, 100.0)
            self.assertEqual(len(omni_ws_hits), 1)

            allow_start.set()
            swap_th.join(timeout=5.0)

        self.assertEqual(load_err, [])
        self.assertEqual(ctrl._mutating_models, {})

        # --- Part 2: Explicit unload_model("muse") — 503 during unload, 404 after unload (NEVER fallback to omni!) ---
        un_entered = threading.Event()
        un_allow = threading.Event()

        def fake_unload_stop(handle):
            un_entered.set()
            un_allow.wait(timeout=5.0)

        with (
            mock.patch.object(daemon, "stop_worker", side_effect=fake_unload_stop),
            mock.patch.object(daemon, "run_doctor", return_value=fake_doc),
            mock.patch.object(daemon, "report_to_dict", return_value={
                "b70_count": 6, "free_b70_cards": [0, 1, 2, 3, 5],
                "gpus": [{"index": i, "busy": i == 4} for i in range(6)], "sycl_runtime": {"ok": True},
            }),
        ):
            un_th = threading.Thread(target=lambda: ctrl.unload_model(slot="muse"), daemon=True)
            un_th.start()
            self.assertTrue(un_entered.wait(timeout=3.0))

            # During unload: 503 model_unloading on BOTH HTTP and WS!
            st_u, hdrs_u, body_u = _post_chat("muse")
            self.assertEqual(st_u, 503)
            self.assertEqual(body_u["error"]["code"], "model_unloading")
            self.assertEqual(hdrs_u.get("retry-after"), "2")
            ws_u, ws_u_body = _ws_probe("muse")
            self.assertIn("503", ws_u)
            self.assertIn(b"model_unloading", ws_u_body)

            un_allow.set()
            un_th.join(timeout=5.0)

        # After unload completes (`omni` is sole remaining slot!): `muse` MUST return 404 (never fall back to omni!),
        # while a never-unloaded generic name still preserves existing single-slot fallback compatibility!
        st_post, _, body_post = _post_chat("muse")
        self.assertEqual(st_post, 404)
        self.assertEqual(body_post["error"]["code"], "model_not_found")
        st_post_id, _, _ = _post_chat("muse-glimmer-1.5-30b")
        self.assertEqual(st_post_id, 404)
        ws_post, _ = _ws_probe("muse")
        self.assertIn("404", ws_post)
        # Zero leaked requests to omni!
        self.assertEqual(len(omni_http_hits), 1)
        self.assertEqual(len(omni_ws_hits), 1)
        # Existing one-loaded compatibility outside mutation/unload remains intact.
        self.assertIs(ctrl.route_slot("generic-default"), omni_slot)

        # --- Part 3: Dead handle popped before SlotBusyError is STILL stopped via finally cleanup (#810 comment #1)! ---
        dead_h = _make_fake_handle("dead-model", 18600, [2], pid=6666)
        dead_h.alive = False
        ctrl.slots["dead"] = daemon.ManagedSlot(name="dead", handle=dead_h)
        self.assertTrue(ctrl.begin_request(omni_slot))
        stopped_on_busy: list[object] = []
        with (
            mock.patch.object(daemon, "resolve_model", return_value=self._mock_entry("minicpm-o-5.5")),
            mock.patch.object(daemon, "serving_flags", return_value=[]),
            mock.patch.object(daemon, "stop_worker", side_effect=stopped_on_busy.append),
        ):
            with self.assertRaises(daemon.SlotBusyError):
                ctrl.load_model({"model": "minicpm-o-5.5", "slot": "omni", "keep_existing": True})
        ctrl.finish_request("omni", 1, 1, 1.0, 10.0, 0.01, False, 200, slot=omni_slot)
        self.assertEqual(stopped_on_busy, [dead_h])
        self.assertNotIn("dead", ctrl.slots)

    def test_wave_fg_810_comment3_first_load_failure_unload_all_and_auto_switch(self) -> None:
        """#810 comment #3: first-load failure + sole survivor, unload_all tombstone persistence,
        explicit auto_switch reload after unload, and legacy one-slot fallback for truly unknown requests."""
        omni_hits: list[str] = []
        muse_hits: list[str] = []

        class _OmniHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n else b"{}"
                model_req = json.loads(raw.decode("utf-8")).get("model", "")
                omni_hits.append(model_req)
                body = json.dumps({"id": "cmpl-omni", "choices": [{"message": {"content": "omni_ok"}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        class _MuseHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n else b"{}"
                model_req = json.loads(raw.decode("utf-8")).get("model", "")
                muse_hits.append(model_req)
                body = json.dumps({"id": "cmpl-muse", "choices": [{"message": {"content": "muse_ok"}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        omni_srv = ThreadingHTTPServer(("127.0.0.1", 0), _OmniHandler)
        muse_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MuseHandler)
        for srv in (omni_srv, muse_srv):
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
        omni_port = omni_srv.server_port
        muse_port = muse_srv.server_port

        ctrl = daemon.DaemonController(host="127.0.0.1", port=0, auto_switch=False)
        omni_slot = daemon.ManagedSlot(
            name="omni",
            handle=_make_fake_handle("minicpm-o-5.5", omni_port, [4], pid=6101),
        )
        ctrl.slots["omni"] = omni_slot
        ctrl.primary_slot = "omni"

        httpd = daemon.ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl, ""))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        d_port = httpd.server_port

        def _post_chat(model_name: str) -> tuple[int, dict[str, str], dict]:
            conn = http.client.HTTPConnection("127.0.0.1", d_port, timeout=3.0)
            try:
                payload = json.dumps({"model": model_name, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read()
                return resp.status, {k.lower(): v for k, v in resp.getheaders()}, json.loads(raw.decode("utf-8"))
            finally:
                conn.close()

        fake_doc = SimpleNamespace(
            b70_count=6, free_b70_cards=[0, 1, 2, 3, 5], free_supported_arc_cards=[0, 1, 2, 3, 5],
            gpus=[{"index": i, "busy": i == 4} for i in range(6)], sycl_runtime={"ok": True},
        )
        fake_report = {
            "b70_count": 6, "free_b70_cards": [0, 1, 2, 3, 5],
            "gpus": [{"index": i, "busy": False} for i in range(6)], "sycl_runtime": {"ok": True},
        }
        muse_plan = _make_fake_handle("muse-glimmer-1.5-30b", muse_port, [5], pid=6202).plan
        omni_plan = _make_fake_handle("minicpm-o-5.5", omni_port, [4], pid=6102).plan

        def _resolve(name: str):
            if name in ("muse", "muse-glimmer-1.5-30b"):
                return self._mock_entry("muse-glimmer-1.5-30b")
            if name in ("omni", "minicpm-o-5.5"):
                return self._mock_entry("minicpm-o-5.5")
            raise ValueError(f"Unknown model {name!r}")

        def _build_plan(entry, opts, free_cards=None):
            return muse_plan if entry.id == "muse-glimmer-1.5-30b" else omni_plan

        # --- Lane 1: First-load failure of brand-new `muse` with sole survivor `omni` ---
        # Must return 503 while loading, then 404 after startup failure (NEVER fall back to `omni`),
        # while a truly unknown model still keeps legacy single-slot fallback!
        fail_entered = threading.Event()
        fail_release = threading.Event()
        fail_err: list[BaseException] = []

        def _failing_start(plan, wait_ready_s=300.0, check_cancelled=None):
            fail_entered.set()
            fail_release.wait(timeout=5.0)
            raise RuntimeError("synthetic first-load startup failure")

        with (
            mock.patch.object(daemon, "resolve_model", side_effect=_resolve),
            mock.patch.object(daemon, "serving_flags", return_value=[]),
            mock.patch.object(daemon, "run_doctor", return_value=fake_doc),
            mock.patch.object(daemon, "report_to_dict", return_value=fake_report),
            mock.patch.object(daemon, "build_launch_plan", side_effect=_build_plan),
            mock.patch.object(daemon, "start_worker", side_effect=_failing_start),
        ):
            th = threading.Thread(
                target=lambda: self._capture_exc(
                    fail_err,
                    lambda: ctrl.load_model({"model": "muse-glimmer-1.5-30b", "slot": "muse", "keep_existing": True, "cards": [5]}),
                ),
                daemon=True,
            )
            th.start()
            self.assertTrue(fail_entered.wait(timeout=3.0))

            st_ld, hdr_ld, body_ld = _post_chat("muse")
            self.assertEqual(st_ld, 503)
            self.assertEqual(hdr_ld.get("retry-after"), "2")
            self.assertEqual(body_ld["error"]["code"], "model_loading")

            fail_release.set()
            th.join(timeout=5.0)

        self.assertEqual(len(fail_err), 1)
        self.assertEqual(ctrl._mutating_models, {})
        for failed_name in ("muse", "muse-chat", "muse-glimmer-1.5-30b"):
            st_fail, _, body_fail = _post_chat(failed_name)
            self.assertEqual(st_fail, 404, f"failed first-load {failed_name} must NOT route to sole survivor omni")
            self.assertEqual(body_fail["error"]["code"], "model_not_found")
        self.assertEqual(omni_hits, [])

        # Truly unknown model preserves legacy single-slot fallback when auto_switch=False.
        st_unk, _, body_unk = _post_chat("legacy-generic-model")
        self.assertEqual(st_unk, 200)
        self.assertEqual(body_unk["choices"][0]["message"]["content"], "omni_ok")
        self.assertEqual(len(omni_hits), 1)

        # --- Lane 2: unload_all -> load unrelated sole slot `omni` -> retired `muse` stays 404,
        #             then explicit reload of `muse` restores routing ---
        ctrl.slots["muse"] = daemon.ManagedSlot(
            name="muse",
            handle=_make_fake_handle("muse-glimmer-1.5-30b", muse_port, [5], pid=6201),
        )
        ctrl._unloaded_models.clear()
        with (
            mock.patch.object(daemon, "resolve_model", side_effect=_resolve),
            mock.patch.object(daemon, "serving_flags", return_value=[]),
            mock.patch.object(daemon, "run_doctor", return_value=fake_doc),
            mock.patch.object(daemon, "report_to_dict", return_value=fake_report),
            mock.patch.object(daemon, "build_launch_plan", side_effect=_build_plan),
            mock.patch.object(daemon, "stop_worker"),
            mock.patch.object(
                daemon,
                "start_worker",
                side_effect=lambda plan, **kw: _make_fake_handle(plan.model_id, plan.port, plan.cards, pid=6300),
            ),
        ):
            ctrl.unload_model(unload_all=True)
            self.assertEqual(ctrl.slots, {})
            # Load ONLY unrelated sole slot `omni` (both keep_existing=False and subsequent state).
            ctrl.load_model({"model": "minicpm-o-5.5", "slot": "omni", "keep_existing": False, "cards": [4]})
            self.assertEqual(list(ctrl.slots), ["omni"])

            # Previously retired `muse` MUST NOT reopen via sole-slot fallback to `omni`!
            for retired_name in ("muse", "muse-glimmer-1.5-30b"):
                st_ret, _, body_ret = _post_chat(retired_name)
                self.assertEqual(st_ret, 404, f"unload_all must not reopen {retired_name} on unrelated sole slot")
                self.assertEqual(body_ret["error"]["code"], "model_not_found")
            self.assertEqual(len(omni_hits), 1)

            # Truly unknown model still preserves one-slot fallback to `omni`.
            st_unk2, _, _ = _post_chat("truly-unknown-alias")
            self.assertEqual(st_unk2, 200)
            self.assertEqual(len(omni_hits), 2)

            # --- Lane 3: Explicit auto_switch=True intentionally reloads unloaded `muse` (never hits `omni`)! ---
            ctrl.auto_switch = True
            st_as, _, body_as = _post_chat("muse-glimmer-1.5-30b")
            self.assertEqual(st_as, 200)
            self.assertEqual(body_as["choices"][0]["message"]["content"], "muse_ok")
            self.assertEqual(len(muse_hits), 1)
            self.assertEqual(len(omni_hits), 2)

            # Unload `muse` again, load `omni`, keep `auto_switch=True`, and verify alias `muse` also auto-reloads cleanly
            # while unknown model returns 404 without falling back to `omni`.
            ctrl.unload_model(unload_all=True)
            ctrl.load_model({"model": "minicpm-o-5.5", "slot": "omni", "keep_existing": False, "cards": [4]})
            st_as_unk, _, _ = _post_chat("never-installed-model")
            self.assertEqual(st_as_unk, 404)
            self.assertEqual(len(omni_hits), 2)

            st_as_alias, _, body_as_alias = _post_chat("muse")
            self.assertEqual(st_as_alias, 200)
            self.assertEqual(body_as_alias["choices"][0]["message"]["content"], "muse_ok")
            self.assertEqual(len(muse_hits), 2)
            self.assertEqual(len(omni_hits), 2)

            # Explicit reload back to `muse` under alias `slot="muse"` with `auto_switch=False` clears tombstone cleanly.
            ctrl.auto_switch = False
            ctrl.load_model({"model": "muse-glimmer-1.5-30b", "slot": "muse", "keep_existing": False, "cards": [5]})
            st_reloaded, _, body_reloaded = _post_chat("muse")
            self.assertEqual(st_reloaded, 200)
            self.assertEqual(body_reloaded["choices"][0]["message"]["content"], "muse_ok")
            self.assertEqual(len(muse_hits), 3)
            self.assertEqual(len(omni_hits), 2)

    def test_wave_fm_810_concurrent_autoswitch_double_miss_loads_once_and_reuses_worker(self) -> None:
        """#810 comment #5 TOCTOU: two synchronized auto-switch misses must start the target ONCE and reuse it."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        muse_hits: list[str] = []

        class _MuseHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n else b"{}"
                muse_hits.append(json.loads(raw.decode("utf-8")).get("model", ""))
                body = json.dumps({"id": "cmpl-muse", "choices": [{"message": {"content": "muse_ok"}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        muse_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MuseHandler)
        threading.Thread(target=muse_srv.serve_forever, daemon=True).start()
        self.addCleanup(muse_srv.server_close)
        self.addCleanup(muse_srv.shutdown)
        muse_port = muse_srv.server_port

        ctrl = daemon.DaemonController("127.0.0.1", 8000, auto_switch=True)
        http_srv = daemon.ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl, ""))
        daemon_port = http_srv.server_address[1]
        http_th = threading.Thread(target=http_srv.serve_forever, daemon=True)
        http_th.start()
        self.addCleanup(lambda: (http_srv.shutdown(), http_srv.server_close(), http_th.join(timeout=2)))

        fake_doc = SimpleNamespace(
            b70_count=6, free_b70_cards=[0, 1, 2, 3, 4, 5], free_supported_arc_cards=[0, 1, 2, 3, 4, 5],
            gpus=[{"index": i, "busy": False} for i in range(6)], sycl_runtime={"ok": True},
        )
        fake_report = {
            "b70_count": 6, "free_b70_cards": [0, 1, 2, 3, 4, 5],
            "gpus": [{"index": i, "busy": False} for i in range(6)], "sycl_runtime": {"ok": True},
        }
        muse_entry = self._mock_entry("muse-glimmer-1.5-30b")

        # Barrier guarantees BOTH concurrent requests miss initial route_slot() before EITHER enters admission!
        miss_barrier = threading.Barrier(2, timeout=5.0)
        orig_ensure = ctrl.ensure_model_for_autoswitch
        start_calls: list[int] = []
        load_calls: list[str] = []
        orig_load = ctrl.load_model

        def _barrier_ensure(model_id: str, *, ollama: bool = False):
            miss_barrier.wait()
            return orig_ensure(model_id, ollama=ollama)

        def _counted_load(payload: dict):
            load_calls.append(str(payload.get("model")))
            return orig_load(payload)

        def _counted_start(plan, **kw):
            pid = 7100 + len(start_calls)
            start_calls.append(pid)
            return _make_fake_handle(plan.model_id, plan.port, plan.cards, pid=pid)

        def _post_muse(out: list[tuple[int, dict]]) -> None:
            conn = http.client.HTTPConnection("127.0.0.1", daemon_port, timeout=5.0)
            try:
                payload = json.dumps({
                    "model": "muse-glimmer-1.5-30b",
                    "messages": [{"role": "user", "content": "hi"}],
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                out.append((resp.status, data))
            finally:
                conn.close()

        results_a: list[tuple[int, dict]] = []
        results_b: list[tuple[int, dict]] = []
        with (
            mock.patch.object(ctrl, "ensure_model_for_autoswitch", side_effect=_barrier_ensure),
            mock.patch.object(ctrl, "load_model", side_effect=_counted_load),
            mock.patch.object(daemon, "resolve_model", return_value=muse_entry),
            mock.patch.object(daemon, "serving_flags", return_value=[]),
            mock.patch.object(daemon, "run_doctor", return_value=fake_doc),
            mock.patch.object(daemon, "report_to_dict", return_value=fake_report),
            mock.patch.object(
                daemon,
                "build_launch_plan",
                side_effect=lambda entry, opts, free_cards=None: _make_fake_handle(entry.id, muse_port, [5], pid=7100).plan,
            ),
            mock.patch.object(daemon, "stop_worker"),
            mock.patch.object(daemon, "start_worker", side_effect=_counted_start),
        ):
            t1 = threading.Thread(target=_post_muse, args=(results_a,))
            t2 = threading.Thread(target=_post_muse, args=(results_b,))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        self.assertEqual(len(results_a), 1)
        self.assertEqual(len(results_b), 1)
        self.assertEqual(results_a[0][0], 200)
        self.assertEqual(results_b[0][0], 200)
        self.assertEqual(results_a[0][1]["choices"][0]["message"]["content"], "muse_ok")
        self.assertEqual(results_b[0][1]["choices"][0]["message"]["content"], "muse_ok")
        # Target MUST be loaded & started EXACTLY ONCE, and both requests served by that single worker!
        self.assertEqual(len(load_calls), 1, f"Expected single load_model call, got {load_calls}")
        self.assertEqual(start_calls, [7100], f"Expected single worker start, got {start_calls}")
        self.assertEqual(len(muse_hits), 2)
        self.assertEqual(ctrl.slots["muse-glimmer-1.5-30b"].handle.process.pid, 7100)

    @staticmethod
    def _capture_exc(out: list[BaseException], fn) -> None:
        try:
            fn()
        except BaseException as exc:
            out.append(exc)


@unittest.skipUnless(os.name == "posix", "POSIX /proc owned-child process-tree cleanup (#807)")
class TestOwnedChildCleanup807(unittest.TestCase):
    def test_terminate_pg_reaps_detached_eof_ignoring_child_without_touching_unrelated_pid(self) -> None:
        # Unrelated sibling process outside gateway's tree MUST NOT be touched!
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.addCleanup(lambda: (unrelated.kill() if unrelated.poll() is None else None, unrelated.wait(timeout=3)))

        # Fake gateway ignores SIGTERM and spawns a detached child (start_new_session=True)
        # that ignores BOTH stdin EOF and SIGTERM (simulating a hung gateway + stuck detached worker).
        child_script = (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "sys.stdin.read()\n"
            "time.sleep(30)\n"
        )
        gateway_script = (
            "import os, signal, subprocess, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"c = subprocess.Popen([sys.executable, '-c', {child_script!r}], "
            "stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
            "start_new_session=True)\n"
            "print(c.pid, flush=True)\n"
            "time.sleep(30)\n"
        )
        gateway = subprocess.Popen(
            [sys.executable, "-c", gateway_script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            text=True,
        )
        self.addCleanup(lambda: (gateway.kill() if gateway.poll() is None else None, gateway.wait(timeout=3)))
        assert gateway.stdout is not None
        child_pid = int(gateway.stdout.readline().strip())
        gateway.stdout.close()

        # Verify child really is detached in its own session/PGID != gateway's PGID.
        self.assertEqual(os.getpgid(child_pid), child_pid)
        self.assertNotEqual(os.getpgid(child_pid), os.getpgid(gateway.pid))

        # PID-reuse guard: mismatched starttime must never classify an unrelated PID as owned.
        self.assertEqual(planner._alive_owned_pids({unrelated.pid: -1}), [])

        # _terminate_pg times out on hung gateway, kills gateway, AND sweeps detached owned child!
        planner._terminate_pg(gateway, timeout_s=0.35)

        self.assertIsNotNone(gateway.poll(), "hung gateway must be terminated")
        self.assertIsNone(unrelated.poll(), "unrelated sibling process must NOT be terminated")
        # Detached owned child must be dead (no orphan left alive!).
        ident = planner._read_proc_stat_identity(child_pid)
        self.assertTrue(ident is None or ident[2] == "Z", f"detached owned child {child_pid} leaked alive: {ident}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
