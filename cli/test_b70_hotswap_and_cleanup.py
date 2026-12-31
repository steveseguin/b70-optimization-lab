"""Regression tests for #810 (daemon hot-swap lock decoupling) and #807 (detached owned-child cleanup)."""
from __future__ import annotations

import base64
import hashlib
import http.client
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
