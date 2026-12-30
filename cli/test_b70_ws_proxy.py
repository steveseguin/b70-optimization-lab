#!/usr/bin/env python3
"""End-to-end local TCP/WebSocket reverse proxy tests for cli/b70_cli/daemon.py (b70d)."""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_DIR = REPO_ROOT / "cli"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

from b70_cli import daemon, planner  # noqa: E402

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _ws_accept(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key.strip() + _WS_GUID).encode("ascii")).digest()).decode("ascii")


def _encode_ws_frame(opcode: int, payload: bytes, *, masked: bool = False) -> bytes:
    head = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    mask_bit = 0x80 if masked else 0x00
    if n < 126:
        head.append(mask_bit | n)
    elif n < 65536:
        head.append(mask_bit | 126)
        head.extend(struct.pack("!H", n))
    else:
        head.append(mask_bit | 127)
        head.extend(struct.pack("!Q", n))
    if masked:
        mask = b"\x37\xfa\x21\x3d"
        head.extend(mask)
        head.extend(bytes(b ^ mask[i & 3] for i, b in enumerate(payload)))
    else:
        head.extend(payload)
    return bytes(head)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _read_ws_frame(sock: socket.socket) -> tuple[int, bytes]:
    b0, b1 = _recv_exact(sock, 2)
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    mask = _recv_exact(sock, 4) if masked else b""
    data = _recv_exact(sock, length) if length else b""
    if masked:
        data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
    return opcode, data


def _read_http_headers(sock: socket.socket) -> tuple[str, dict[str, str], bytes]:
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
    raw_hdr, _, rest = bytes(buf).partition(b"\r\n\r\n")
    lines = raw_hdr.decode("latin-1").split("\r\n")
    first = lines[0] if lines else ""
    hdrs: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return first, hdrs, rest


class _EchoWsUpstream:
    """Minimal real RFC 6455 loopback TCP server capturing upgrade request & echoing frames."""

    def __init__(self, *, reject_status: int | None = None) -> None:
        self.reject_status = reject_status
        self.last_request_line = ""
        self.last_headers: dict[str, str] = {}
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.sock.settimeout(0.5)
        self.port = self.sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(5.0)
            req_line, hdrs, _ = _read_http_headers(conn)
            self.last_request_line = req_line
            self.last_headers = hdrs
            if self.reject_status is not None:
                body = json.dumps({"error": "upstream rejected"}).encode("utf-8")
                conn.sendall(
                    f"HTTP/1.1 {self.reject_status} Rejected\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"Connection: close\r\n\r\n".encode("ascii") + body
                )
                return
            key = hdrs.get("sec-websocket-key", "")
            proto = hdrs.get("sec-websocket-protocol", "")
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {_ws_accept(key)}\r\n"
            )
            if proto:
                resp += f"Sec-WebSocket-Protocol: {proto.split(',')[0].strip()}\r\n"
            resp += "\r\n"
            conn.sendall(resp.encode("ascii"))
            while True:
                op, payload = _read_ws_frame(conn)
                if op == 0x8:  # Close frame
                    conn.sendall(_encode_ws_frame(0x8, payload))
                    break
                # Echo text (0x1) and binary (0x2) frames back verbatim.
                conn.sendall(_encode_ws_frame(op, payload))
        except (EOFError, OSError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def _attach_slot(ctrl: daemon.DaemonController, name: str, port: int) -> daemon.ManagedSlot:
    plan = planner.LaunchPlan(
        model_id=name,
        model_path=f"/tmp/{name}.gguf",
        backend="b70-universal",
        tier=1,
        command=["python", "universal_server.py"],
        env={},
        host="127.0.0.1",
        port=port,
        cards=[0],
        ctx=8192,
        concurrency=1,
        topology_label="1xB70",
        profile="single",
        requested_quality="balanced",
        effective_quality="balanced",
        fidelity_badge="BALANCED | FP16 KV",
        quality_warning=None,
        cwd=Path("/tmp"),
    )
    handle = planner.WorkerHandle(plan=plan, process=mock.Mock(pid=1234, poll=mock.Mock(return_value=None)),
                                  log_path=Path("/tmp/worker.log"), started_at=0.0)
    slot = daemon.ManagedSlot(name=name, handle=handle)
    ctrl.slots[name] = slot
    ctrl.primary_slot = name
    return slot


class TestDaemonWebSocketProxy(unittest.TestCase):
    """Real TCP loopback tests for b70d's bidirectional WebSocket reverse proxy."""

    def _start_daemon(self, api_key: str | None = None) -> tuple[daemon.DaemonController, ThreadingHTTPServer, int]:
        ctrl = daemon.DaemonController("127.0.0.1", 0)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl, api_key=api_key))
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.addCleanup(ctrl.closing.set)
        return ctrl, srv, port

    def test_ws_upgrade_101_bidirectional_text_binary_query_and_teardown(self):
        upstream = _EchoWsUpstream()
        self.addCleanup(upstream.close)
        ctrl, _, dport = self._start_daemon()
        slot = _attach_slot(ctrl, "minicpm-o-5.5", upstream.port)

        ws_key = base64.b64encode(b"0123456789abcdef").decode("ascii")
        client = socket.create_connection(("127.0.0.1", dport), timeout=5.0)
        self.addCleanup(client.close)
        req = (
            "GET /v1/realtime?model=minicpm-o-5.5&voice=alloy HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{dport}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "Sec-WebSocket-Protocol: realtime\r\n"
            "\r\n"
        ).encode("ascii")
        client.sendall(req)

        status_line, hdrs, _ = _read_http_headers(client)
        self.assertIn("101", status_line)
        self.assertEqual(hdrs.get("upgrade", "").lower(), "websocket")
        self.assertEqual(hdrs.get("sec-websocket-accept"), _ws_accept(ws_key))
        self.assertEqual(hdrs.get("sec-websocket-protocol"), "realtime")
        self.assertEqual(upstream.last_request_line, "GET /v1/realtime?model=minicpm-o-5.5&voice=alloy HTTP/1.1")

        # Bidirectional text frame
        text_msg = json.dumps({"type": "session.update", "modalities": ["audio", "text"]}).encode("utf-8")
        client.sendall(_encode_ws_frame(0x1, text_msg, masked=True))
        op1, echo1 = _read_ws_frame(client)
        self.assertEqual((op1, echo1), (0x1, text_msg))

        # Bidirectional binary frame (e.g. PCM16 audio chunk)
        pcm_chunk = bytes(range(256)) * 8
        client.sendall(_encode_ws_frame(0x2, pcm_chunk, masked=True))
        op2, echo2 = _read_ws_frame(client)
        self.assertEqual((op2, echo2), (0x2, pcm_chunk))

        # Clean close frame & teardown -> in_flight returns to 0
        client.sendall(_encode_ws_frame(0x8, struct.pack("!H", 1000), masked=True))
        op3, _ = _read_ws_frame(client)
        self.assertEqual(op3, 0x8)
        client.close()

        # Poll briefly via condition/join-free wait until handler exits finally block
        deadline = threading.Event()
        for _ in range(50):
            if slot.in_flight == 0 and ctrl.requests_active == 0:
                break
            deadline.wait(0.02)
        self.assertEqual(slot.in_flight, 0)
        self.assertEqual(ctrl.requests_active, 0)

    def test_ws_auth_strips_daemon_bearer_and_rejects_unauthenticated(self):
        upstream = _EchoWsUpstream()
        self.addCleanup(upstream.close)
        ctrl, _, dport = self._start_daemon(api_key="super-secret-daemon-key")
        _attach_slot(ctrl, "minicpm-o-5.5", upstream.port)

        ws_key = base64.b64encode(b"fedcba9876543210").decode("ascii")
        # 1. Missing bearer -> 401
        c1 = socket.create_connection(("127.0.0.1", dport), timeout=5.0)
        self.addCleanup(c1.close)
        c1.sendall(
            (
                "GET /v1/realtime HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{dport}\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
        )
        status1, _, _ = _read_http_headers(c1)
        self.assertIn("401", status1)

        # 2. Valid bearer -> 101 AND Authorization stripped before reaching upstream
        c2 = socket.create_connection(("127.0.0.1", dport), timeout=5.0)
        self.addCleanup(c2.close)
        c2.sendall(
            (
                "GET /v1/realtime HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{dport}\r\n"
                "Authorization: Bearer super-secret-daemon-key\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
        )
        status2, _, _ = _read_http_headers(c2)
        self.assertIn("101", status2)
        self.assertNotIn("authorization", upstream.last_headers)

    def test_ws_error_paths_503_404_502_and_non_101_relay(self):
        ctrl, _, dport = self._start_daemon()
        ws_key = base64.b64encode(b"1122334455667788").decode("ascii")

        def _send_ws(path: str) -> str:
            s = socket.create_connection(("127.0.0.1", dport), timeout=5.0)
            try:
                s.sendall(
                    (
                        f"GET {path} HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{dport}\r\n"
                        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                    ).encode("ascii")
                )
                status_line, _, _ = _read_http_headers(s)
                return status_line
            finally:
                s.close()

        # 1. No model loaded -> 503
        self.assertIn("503", _send_ws("/v1/realtime"))

        # 2. Upstream unreachable -> 502 (bind & close ephemeral port to guarantee connection refused)
        dead_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dead_sock.bind(("127.0.0.1", 0))
        dead_port = dead_sock.getsockname()[1]
        dead_sock.close()
        _attach_slot(ctrl, "minicpm-o-5.5", dead_port)
        self.assertIn("502", _send_ws("/v1/realtime"))

        # 3. Unknown ?model= -> 404
        self.assertIn("404", _send_ws("/v1/realtime?model=nonexistent"))

        # 4. Upstream returns non-101 (400) -> relayed cleanly without hanging
        rejecting = _EchoWsUpstream(reject_status=400)
        self.addCleanup(rejecting.close)
        _attach_slot(ctrl, "minicpm-o-5.5", rejecting.port)
        self.assertIn("400", _send_ws("/v1/realtime"))

    def test_stalled_peer_cancelled_on_daemon_closing_releases_counters_once(self):
        """Live b70d tunnel exits promptly on ctrl.closing even if client stops reading a flooding upstream (#802)."""
        flood_started = threading.Event()
        stop_flood = threading.Event()

        class _FloodUpstream:
            def __init__(self) -> None:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self.sock.bind(("127.0.0.1", 0))
                self.port = self.sock.getsockname()[1]
                self.sock.listen(4)
                self._t = threading.Thread(target=self._run, daemon=True)
                self._t.start()

            def _run(self) -> None:
                try:
                    self.sock.settimeout(5.0)
                    conn, _ = self.sock.accept()
                except OSError:
                    return
                with conn:
                    try:
                        conn.settimeout(5.0)
                        _, hdrs, _ = _read_http_headers(conn)
                        key = hdrs.get("sec-websocket-key", "")
                        conn.sendall(
                            (
                                "HTTP/1.1 101 Switching Protocols\r\n"
                                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                                f"Sec-WebSocket-Accept: {_ws_accept(key)}\r\n\r\n"
                            ).encode("ascii")
                        )
                        flood_started.set()
                        conn.settimeout(0.2)
                        blob = _encode_ws_frame(0x2, b"X" * 32768)
                        while not stop_flood.is_set():
                            try:
                                conn.sendall(blob)
                            except socket.timeout:
                                continue
                            except OSError:
                                break
                    except OSError:
                        pass

            def close(self) -> None:
                stop_flood.set()
                try:
                    self.sock.close()
                except OSError:
                    pass
                self._t.join(timeout=2.0)

        upstream = _FloodUpstream()
        self.addCleanup(upstream.close)
        ctrl, _, dport = self._start_daemon()
        slot = _attach_slot(ctrl, "minicpm-o-5.5", upstream.port)

        ws_key = base64.b64encode(b"stalledclientkey").decode("ascii")
        client = socket.create_connection(("127.0.0.1", dport), timeout=5.0)
        self.addCleanup(client.close)
        client.sendall(
            (
                f"GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1:{dport}\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
        )
        self.assertTrue(flood_started.wait(3.0))
        # Deliberately never read from client socket; trigger daemon shutdown.
        ctrl.closing.set()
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


class _MockNonblockingSocket:
    """Deterministic host mock socket for Issue #802 tunnel lifecycle verification."""

    def __init__(
        self,
        *,
        incoming: list[bytes | Exception] | None = None,
        send_cap: int = 65536,
        send_error: Exception | None = None,
        would_block_send: bool = False,
    ) -> None:
        self.incoming: list[bytes | Exception] = list(incoming or [])
        self.send_cap = send_cap
        self.send_error = send_error
        self.would_block_send = would_block_send
        self.sent = bytearray()
        self.blocking = True
        self.shutdown_calls: list[int] = []
        self.shutdown_at_sent_len: list[int] = []
        self.recv_sizes: list[int] = []

    def setblocking(self, flag: bool) -> None:
        self.blocking = flag

    def has_incoming(self) -> bool:
        return bool(self.incoming)

    def recv(self, n: int) -> bytes:
        self.recv_sizes.append(n)
        if not self.incoming:
            raise BlockingIOError()
        item = self.incoming[0]
        if isinstance(item, Exception):
            self.incoming.pop(0)
            raise item
        if item == b"":
            self.incoming.pop(0)
            return b""
        take = item[:n]
        rem = item[n:]
        if rem:
            self.incoming[0] = rem
        else:
            self.incoming.pop(0)
        return take

    def send(self, data: bytes | bytearray) -> int:
        if self.send_error is not None:
            raise self.send_error
        if self.would_block_send:
            raise BlockingIOError()
        n = min(len(data), self.send_cap)
        self.sent.extend(data[:n])
        return n

    def shutdown(self, how: int) -> None:
        self.shutdown_calls.append(how)
        self.shutdown_at_sent_len.append(len(self.sent))


class TestDaemonWebSocketTunnelBackpressureAndLifecycle(unittest.TestCase):
    """Deterministic host-mock tests for Issue #802 bounded nonblocking _tunnel_websocket."""

    def test_partial_sends_preserve_order_and_delay_half_close_until_drained(self):
        payload = bytes(range(256)) + b"tail-bytes-for-order-check"
        client = _MockNonblockingSocket(incoming=[payload[:40], payload[40:140], payload[140:], b""], send_cap=11)
        upstream = _MockNonblockingSocket(incoming=[b""], send_cap=7)
        closing = threading.Event()
        init_reply = b"HTTP/1.1 101 Switching Protocols\r\n\r\nFRAME0"

        def mock_select(rlist, wlist, xlist, timeout):
            r = [s for s in rlist if s.has_incoming()]
            w = list(wlist)
            return r, w, []

        reason = daemon._tunnel_websocket(
            client,
            upstream,
            closing,
            initial_to_client=init_reply,
            max_buffer_bytes=64,
            read_chunk_bytes=32,
            select_fn=mock_select,
        )
        self.assertEqual(reason, "closed")
        self.assertFalse(client.blocking)
        self.assertFalse(upstream.blocking)
        self.assertEqual(bytes(upstream.sent), payload)
        self.assertEqual(bytes(client.sent), init_reply)
        self.assertEqual(upstream.shutdown_calls, [socket.SHUT_WR])
        self.assertEqual(upstream.shutdown_at_sent_len, [len(payload)])
        self.assertEqual(client.shutdown_calls, [socket.SHUT_WR])
        self.assertEqual(client.shutdown_at_sent_len, [len(init_reply)])
        self.assertTrue(all(n <= 64 for n in client.recv_sizes))

    def test_would_block_bounds_memory_and_exits_promptly_on_closing(self):
        # Source offers 1 MiB while destination always raises BlockingIOError; buffer must cap at 128 B.
        client = _MockNonblockingSocket(incoming=[b"A" * 1024] * 1024)
        upstream = _MockNonblockingSocket(would_block_send=True)
        closing = threading.Event()
        ticks = [0]

        def mock_select(rlist, wlist, xlist, timeout):
            ticks[0] += 1
            if ticks[0] >= 5:
                closing.set()
            r = [s for s in rlist if s.has_incoming()]
            w = list(wlist)
            return r, w, []

        reason = daemon._tunnel_websocket(
            client,
            upstream,
            closing,
            max_buffer_bytes=128,
            read_chunk_bytes=64,
            select_fn=mock_select,
        )
        self.assertEqual(reason, "closing")
        # Once the 128-byte buffer fills, client is removed from rlist so total bytes read never exceed 128!
        total_read = sum(client.recv_sizes)
        self.assertLessEqual(total_read, 128)
        self.assertEqual(len(upstream.sent), 0)

    def test_backpressure_and_idle_timeouts_enforced_with_fake_clock(self):
        now = [100.0]

        def fake_clock() -> float:
            return now[0]

        # 1. Stalled pending buffer triggers backpressure_timeout cleanly.
        client = _MockNonblockingSocket(incoming=[b"pending-data"])
        upstream = _MockNonblockingSocket(would_block_send=True)
        closing = threading.Event()

        def bp_select(rlist, wlist, xlist, timeout):
            if client in rlist and client.has_incoming():
                return [client], [], []
            now[0] += max(0.5, timeout)
            return [], [], []

        reason_bp = daemon._tunnel_websocket(
            client,
            upstream,
            closing,
            max_buffer_bytes=128,
            backpressure_timeout_s=5.0,
            idle_timeout_s=60.0,
            select_fn=bp_select,
            clock_fn=fake_clock,
        )
        self.assertEqual(reason_bp, "backpressure_timeout")

        # 2. Completely idle sockets trigger idle_timeout cleanly.
        idle_client = _MockNonblockingSocket()
        idle_upstream = _MockNonblockingSocket()
        now[0] = 200.0

        def idle_select(rlist, wlist, xlist, timeout):
            now[0] += max(1.0, timeout)
            return [], [], []

        reason_idle = daemon._tunnel_websocket(
            idle_client,
            idle_upstream,
            closing,
            backpressure_timeout_s=5.0,
            idle_timeout_s=10.0,
            select_fn=idle_select,
            clock_fn=fake_clock,
        )
        self.assertEqual(reason_idle, "idle_timeout")

    def test_bidirectional_simultaneous_pending_data_no_deadlock(self):
        c_data = b"CLIENT->UPSTREAM:" + bytes(i % 251 for i in range(512))
        u_data = b"UPSTREAM->CLIENT:" + bytes((i * 7) % 251 for i in range(512))
        client = _MockNonblockingSocket(incoming=[c_data[:200], c_data[200:], b""], send_cap=13)
        upstream = _MockNonblockingSocket(incoming=[u_data[:170], u_data[170:], b""], send_cap=17)
        closing = threading.Event()
        step = [0]

        def interleaved_select(rlist, wlist, xlist, timeout):
            step[0] += 1
            # Alternate writable readiness between directions to verify zero head-of-line deadlock.
            r = [s for s in rlist if s.has_incoming()]
            w = [s for s in wlist if (step[0] % 2 == 0 and s is client) or (step[0] % 2 == 1 and s is upstream)]
            if not w and wlist:
                w = list(wlist)
            return r, w, []

        reason = daemon._tunnel_websocket(
            client,
            upstream,
            closing,
            max_buffer_bytes=96,
            read_chunk_bytes=48,
            select_fn=interleaved_select,
        )
        self.assertEqual(reason, "closed")
        self.assertEqual(bytes(upstream.sent), c_data)
        self.assertEqual(bytes(client.sent), u_data)
        self.assertEqual(upstream.shutdown_calls, [socket.SHUT_WR])
        self.assertEqual(client.shutdown_calls, [socket.SHUT_WR])

    def test_peer_disappearing_returns_peer_error_cleanly(self):
        # 1. Recv raises ConnectionResetError.
        client = _MockNonblockingSocket(incoming=[ConnectionResetError("peer reset")])
        upstream = _MockNonblockingSocket()
        closing = threading.Event()

        def mock_select(rlist, wlist, xlist, timeout):
            return [s for s in rlist if s.has_incoming()], list(wlist), []

        self.assertEqual(
            daemon._tunnel_websocket(client, upstream, closing, select_fn=mock_select),
            "peer_error",
        )

        # 2. Send raises BrokenPipeError.
        client2 = _MockNonblockingSocket(incoming=[b"hello"])
        upstream2 = _MockNonblockingSocket(send_error=BrokenPipeError("broken pipe"))
        self.assertEqual(
            daemon._tunnel_websocket(client2, upstream2, closing, select_fn=mock_select),
            "peer_error",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
