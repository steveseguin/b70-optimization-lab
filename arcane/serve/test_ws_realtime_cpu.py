"""CPU-only tests for ws_stdlib (RFC 6455) and realtime_bridge (voice sessions).

Pure stdlib unittest over real loopback sockets: no GPU, no engine, no sleeping or polling. Every test also checks
that it leaves no thread behind.
"""
from __future__ import annotations

import ast
import base64
import concurrent.futures
import contextlib
import http.server
import io
import json
import os
import socket
import struct
import sys
import threading
import time
import types
import unittest
import unittest.mock
import wave
from pathlib import Path

if __package__:
    from . import realtime_bridge as rt
    from . import ws_stdlib as ws
else:
    import realtime_bridge as rt
    import ws_stdlib as ws

WAIT = 10.0  # bound on every wait; reaching it is a failure


def wait_for(event):
    """For the fakes. Not an assert statement, which python -O would remove together with the wait."""
    if not event.wait(WAIT):
        raise AssertionError("timed out")


class ThreadCheckedCase(unittest.TestCase):
    def setUp(self):
        before = set(threading.enumerate())

        def check():
            self.assertEqual([t.name for t in threading.enumerate() if t not in before], [], "leaked threads")
        self.addCleanup(check)  # registered first, so it runs after every other cleanup

    def raw_pair(self, **options):
        """A server WebSocket and the raw socket of its client."""
        ours, raw = socket.socketpair()
        raw.settimeout(WAIT)
        self.addCleanup(raw.close)
        server = ws.WebSocket(ours, **options)
        self.addCleanup(server.close, timeout=0.05)
        return server, raw

    def ws_pair(self, **options):
        a, b = socket.socketpair()
        server, client = ws.WebSocket(a, **options), ws.WebSocket(b, client=True)
        self.addCleanup(server.close, timeout=0.05)
        self.addCleanup(client.close, timeout=0.05)
        return server, client

    def http_server(self, on_get=None, on_post=None):
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                on_get(self)

            def do_POST(self):
                on_post(self)

            def log_message(self, *args):
                pass

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = False  # server_close() joins the handlers

        server = Server(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()

        def stop():
            server.shutdown()
            thread.join()
            server.server_close()
        self.addCleanup(stop)
        return f"127.0.0.1:{server.server_address[1]}"


def frame(opcode, payload=b"", fin=True, mask=True):
    return ws.encode_frame(opcode, payload, fin=fin, mask=mask)


def read_event(raw, parser):
    while (event := parser.next()) is None:
        data = raw.recv(65536)
        if not data:
            return None
        parser.feed(data)
    return event


def server_parser():
    return ws.FrameParser(require_mask=False)


class FrameTests(ThreadCheckedCase):
    def fail_code(self, data, **options):
        """Send bytes to a server; returns the code of the Close it answers with."""
        server, raw = self.raw_pair(**options)
        raw.sendall(data)
        with self.assertRaises(ws.WsClosed) as caught:
            server.recv(WAIT)
        opcode, (code, _) = read_event(raw, server_parser())
        self.assertEqual((opcode, code), (ws.CLOSE, caught.exception.code))
        return code

    def test_accept_key_rfc_vector(self):
        self.assertEqual(ws.accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")

    def test_masking_rfc_vector_and_round_trip(self):
        masked = bytes.fromhex("818537fa213d7f9f4d5158")  # RFC 6455 5.7, "Hello"
        server, raw = self.raw_pair()
        raw.sendall(masked)
        self.assertEqual(server.recv(WAIT), "Hello")
        for n in range(9):
            data = bytes(range(n))
            self.assertEqual(ws.apply_mask(ws.apply_mask(data, b"\x01\x02\xfe\xff"), b"\x01\x02\xfe\xff"), data)

    def test_mask_direction_is_enforced(self):
        self.assertEqual(self.fail_code(frame(ws.TEXT, b"x", mask=False)), 1002)
        with self.assertRaises(ws.WsClosed) as caught:
            parser = ws.FrameParser(require_mask=False)
            parser.feed(frame(ws.TEXT, b"x", mask=True))
            parser.next()
        self.assertEqual(caught.exception.code, 1002)
        server, raw = self.raw_pair()
        server.send("hi")
        self.assertEqual(raw.recv(4), b"\x81\x02hi")  # server frames are not masked

    def test_length_encodings(self):
        for n, header in ((0, b"\x82\x00"), (125, b"\x82\x7d"), (126, b"\x82\x7e\x00\x7e"),
                          (65535, b"\x82\x7e\xff\xff"), (65536, b"\x82\x7f" + struct.pack("!Q", 65536))):
            data = b"\xa5" * n
            self.assertEqual(ws.encode_frame(ws.BINARY, data), header + data)
            server, client = self.ws_pair()
            client.send(data)
            self.assertEqual(server.recv(WAIT), data)
            server.send(data)
            self.assertEqual(client.recv(WAIT), data)

    def test_invalid_lengths(self):
        self.assertEqual(self.fail_code(b"\x82\xff" + struct.pack("!Q", 1 << 63) + b"mask"), 1002)
        self.assertEqual(self.fail_code(b"\x82\xfe\x00\x05maskhello"), 1002)
        self.assertEqual(self.fail_code(b"\x82\xff" + struct.pack("!Q", 1000) + b"mask"), 1002)

    def test_fragments_with_interleaved_ping_byte_by_byte(self):
        text = "héllo 世界"
        raw_text = text.encode()
        wire = (frame(ws.TEXT, raw_text[:2], fin=False) + frame(ws.PING, b"p") + frame(ws.CONT, b"", fin=False)
                + frame(ws.CONT, raw_text[2:9], fin=False) + frame(ws.CONT, raw_text[9:]))
        parser, events = ws.FrameParser(require_mask=True), []
        for i in range(len(wire)):
            parser.feed(wire[i:i + 1])
            if (event := parser.next()) is not None:
                events.append(event)
        self.assertEqual(events, [(ws.PING, b"p"), (ws.TEXT, text)])

    def test_large_messages_are_fragmented_on_send(self):
        server, client = self.ws_pair()
        data = bytes(range(256)) * 4096  # 1 MiB, in 256 KiB frames
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            received = pool.submit(client.recv, WAIT)
            server.send(data)
            self.assertEqual(received.result(), data)

    def test_ping_is_answered_with_pong(self):
        server, raw = self.raw_pair()
        raw.sendall(frame(ws.PING, b"q" * 125) + frame(ws.TEXT, b"next"))
        self.assertEqual(server.recv(WAIT), "next")
        self.assertEqual(read_event(raw, server_parser()), (ws.PONG, b"q" * 125))
        self.assertEqual(self.fail_code(frame(ws.PING, b"q" * 126)), 1002)
        self.assertEqual(self.fail_code(frame(ws.PING, b"q", fin=False)), 1002)

    def test_close_is_echoed(self):
        for payload in (struct.pack("!H", 1000) + "bye ✓".encode(), struct.pack("!H", 4321), b""):
            server, raw = self.raw_pair()
            server.send("before the close")
            parser = server_parser()
            self.assertEqual(read_event(raw, parser)[0], ws.TEXT)
            raw.sendall(frame(ws.CLOSE, payload))
            with self.assertRaises(ws.WsClosed) as caught:
                server.recv(WAIT)
            self.assertEqual(read_event(raw, parser)[1], (caught.exception.code, caught.exception.reason))
            self.assertIsNone(read_event(raw, parser))  # then EOF
            with self.assertRaises(ws.WsClosed):
                server.send("too late")

    def test_close_is_answered_before_the_backlog(self):
        big = b"a" * (4 << 20)  # more than the socket buffers, so the writer is stuck in it
        for wire, code in ((frame(ws.CLOSE, struct.pack("!H", 1000)), 1000), (frame(0x3, b"x"), 1002)):
            server, raw = self.raw_pair()
            started = threading.Event()
            server.send(big, on_dequeue=started.set)
            self.assertTrue(started.wait(WAIT))
            for _ in range(5):
                server.send("backlog")
            raw.sendall(wire)
            with self.assertRaises(ws.WsClosed):
                server.recv(WAIT)
            self.assertEqual(server.queued(), 0)
            parser = ws.FrameParser(require_mask=False, max_message_bytes=8 << 20)
            self.assertEqual(read_event(raw, parser), (ws.BINARY, big))
            self.assertEqual(read_event(raw, parser)[1][0], code)

    def test_unsendable_close_codes_are_refused(self):
        server, raw = self.raw_pair()
        for code in (0, 999, 1004, 1005, 1006, 1015, 2999, 5000, 65536):
            with self.assertRaises(ValueError):
                server.start_close(code)
        self.assertFalse(server.closing)
        server.start_close(None)
        self.assertEqual(read_event(raw, server_parser()), (ws.CLOSE, (1005, "")))
        server.start_close(1006)  # already closing: the first call has won, so cleanup code need not care

    def test_fragment_count_is_bounded(self):
        with unittest.mock.patch.object(ws, "MAX_FRAGMENTS", 10):
            for opcode in (ws.TEXT, ws.BINARY):
                wire = frame(opcode, b"", fin=False) + frame(ws.CONT, b"", fin=False) * 9
                self.assertEqual(self.fail_code(wire + frame(ws.CONT, b"", fin=False)), 1009)
                parser = ws.FrameParser(require_mask=True)
                parser.feed(frame(opcode, b"", fin=False) + frame(ws.CONT, b"", fin=False) * 8 + frame(ws.CONT, b"x"))
                self.assertEqual(len(parser.next()[1]), 1)

    def test_invalid_close_payloads(self):
        for payload, code in ((b"\x03", 1002), (struct.pack("!H", 999), 1002), (struct.pack("!H", 1005), 1002),
                              (struct.pack("!H", 1006), 1002), (struct.pack("!H", 2999), 1002),
                              (struct.pack("!H", 1000) + b"\xff", 1007)):
            self.assertEqual(self.fail_code(frame(ws.CLOSE, payload)), code, payload)

    def test_protocol_errors(self):
        for rsv in (0x40, 0x20, 0x10):
            self.assertEqual(self.fail_code(bytes([0x81 | rsv]) + frame(ws.TEXT, b"x")[1:]), 1002)
        self.assertEqual(self.fail_code(frame(0x3, b"x")), 1002)
        self.assertEqual(self.fail_code(frame(0xB, b"x")), 1002)
        self.assertEqual(self.fail_code(frame(ws.CONT, b"x")), 1002)
        self.assertEqual(self.fail_code(frame(ws.TEXT, b"x", fin=False) + frame(ws.TEXT, b"y")), 1002)

    def test_invalid_utf8(self):
        for data in (b"\xff", b"\xc3", b"\xed\xa0\x80", b"\xf4\x90\x80\x80"):
            self.assertEqual(self.fail_code(frame(ws.TEXT, data)), 1007, data)
        # Reported at the bad fragment, without waiting for the end of the message.
        self.assertEqual(self.fail_code(frame(ws.TEXT, b"ok\xc3", fin=False) + frame(ws.CONT, b"(", fin=False)), 1007)

    def test_oversize(self):
        header = b"\x82\xff" + struct.pack("!Q", ws.MAX_FRAME_BYTES + 1) + b"mask"
        self.assertEqual(self.fail_code(header), 1009)  # refused from the header, before any payload
        self.assertEqual(self.fail_code(frame(ws.BINARY, b"x" * 60, fin=False) + frame(ws.CONT, b"x" * 60),
                                        max_message_bytes=100), 1009)
        server, client = self.ws_pair(max_message_bytes=100)
        client.send(b"x" * 100)
        self.assertEqual(len(server.recv(WAIT)), 100)


class ConnectionTests(ThreadCheckedCase):
    def test_slow_reader_is_closed_with_a_bounded_queue(self):
        server, raw = self.raw_pair(send_timeout=0.05)
        sent = 0
        with self.assertRaises(ws.WsClosed) as caught:
            for _ in range(10000):
                server.send(b"x" * 65536)
                self.assertLessEqual(server.queued(), 8)
                sent += 1
        self.assertEqual(caught.exception.code, 1008)
        self.assertLess(sent, 200)
        self.assertEqual(server.queued(), 0)

    def test_drop_queued_recalls_only_what_was_not_taken(self):
        server, raw = self.raw_pair(max_queue=4)
        taken, allowed = [], [True]
        big = b"a" * (4 << 20)  # more than the socket buffers, so the writer is stuck in it
        started = threading.Event()
        server.send(big, tag="audio", on_dequeue=lambda: (taken.append(0), started.set()))
        self.assertTrue(started.wait(WAIT))
        for i in range(1, 5):
            server.send(b"a", tag="audio", on_dequeue=lambda i=i: taken.append(i))
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            blocked = pool.submit(server.send, b"stale", tag="audio", guard=lambda: allowed[0])
            allowed[0] = False
            self.assertEqual(server.drop_queued("audio"), 4)
            self.assertFalse(blocked.result(WAIT))
        server.send("control")
        parser = ws.FrameParser(require_mask=False, max_message_bytes=8 << 20)
        self.assertEqual(read_event(raw, parser), (ws.BINARY, big))
        self.assertEqual(read_event(raw, parser), (ws.TEXT, "control"))
        self.assertEqual(taken, [0])

    def test_drain_waits_until_the_message_is_written(self):
        server, raw = self.raw_pair()
        big = b"a" * (4 << 20)  # more than the socket buffers, so the writer is stuck in it
        taken, checked, checks = threading.Event(), threading.Event(), []

        def once():
            checks.append(1)
            checked.set()
            return len(checks) == 1
        server.send(big, tag="audio", on_dequeue=taken.set)
        self.assertTrue(taken.wait(WAIT))
        self.assertTrue(server.drain("other", lambda: True))
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            draining = pool.submit(server.drain, "audio", once)
            self.assertTrue(checked.wait(WAIT))
            server.drop_queued("audio")  # makes it check again: the first time it must have gone on waiting
            self.assertFalse(draining.result(WAIT))
            draining = pool.submit(server.drain, "audio", lambda: True)
            parser = ws.FrameParser(require_mask=False, max_message_bytes=8 << 20)
            self.assertEqual(read_event(raw, parser), (ws.BINARY, big))
            self.assertTrue(draining.result(WAIT))

    def test_stop_event_wakes_a_blocked_recv(self):
        stop = ws.StopEvent()
        server, raw = self.raw_pair(stop_event=stop)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            blocked = pool.submit(server.recv)
            stop.set()
            self.assertEqual(blocked.exception(WAIT).code, 1001)
        self.assertEqual(read_event(raw, server_parser()), (ws.CLOSE, (1001, "going away")))
        late, _ = self.raw_pair(stop_event=stop)  # already set
        with self.assertRaises(ws.WsClosed):
            late.recv(WAIT)
        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        with self.assertRaises(TypeError):
            ws.WebSocket(a, stop_event=threading.Event())

    @unittest.skipUnless(sys.platform == "win32", "WinSock select wake-up")
    def test_close_wakes_blocked_reader_and_writer_on_unresponsive_peer(self):
        server, raw = self.raw_pair(send_timeout=8.0)
        server._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        raw.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        reading, writing = threading.Event(), threading.Event()
        select = ws.selectors.DefaultSelector.select

        def observe(selector, timeout=None):
            # Both threads are now inside select() with the socket registered.
            if threading.current_thread() is server._writer:
                writing.set()
            else:
                reading.set()
            return select(selector, timeout)

        with unittest.mock.patch.object(ws.selectors.DefaultSelector, "select", observe):
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                blocked = pool.submit(server.recv, 8.0)
                try:
                    for _ in range(4):
                        server.send(b"A" * (1 << 20))
                    self.assertTrue(reading.wait(2))
                    self.assertTrue(writing.wait(2))
                    start = time.monotonic()
                    server.close(timeout=0.05)
                    self.assertLess(time.monotonic() - start, 1.0)
                    self.assertIsInstance(blocked.exception(timeout=1), ws.WsClosed)
                    self.assertFalse(server._writer.is_alive())
                    self.assertTrue(all(wake.fileno() == -1 for wake in server._wake))
                finally:
                    raw.close()

    def test_recv_timeout_and_lost_peer(self):
        server, raw = self.raw_pair()
        with self.assertRaises(TimeoutError):
            server.recv(0.01)
        raw.sendall(frame(ws.TEXT, b"last"))
        raw.close()
        self.assertEqual(server.recv(WAIT), "last")
        with self.assertRaises(ws.WsClosed) as caught:
            server.recv(WAIT)
        self.assertEqual(caught.exception.code, 1006)

    def test_close_from_another_thread_ends_recv(self):
        server, client = self.ws_pair()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            blocked = [pool.submit(server.recv), pool.submit(client.recv)]
            server.close(3000, "done")
            for future in blocked:
                self.assertEqual(future.exception(WAIT).code, 3000)
        server.close()  # idempotent


class HandshakeTests(ThreadCheckedCase):
    def echo_server(self, **options):
        self.seen = []

        def serve(handler):
            with contextlib.suppress(ws.WsClosed):
                conn = ws.ws_upgrade(handler, **options)
                if conn is not None:
                    with conn:
                        while True:
                            message = conn.recv(WAIT)
                            self.seen.append(message)
                            conn.send(message)
        return self.http_server(serve)

    def request(self, host, extra="", key="dGhlIHNhbXBsZSBub25jZQ==", version="13", tail=b"", http="HTTP/1.1",
                host_line=None, connection="Connection: keep-alive, Upgrade\r\n"):
        raw = socket.create_connection(tuple(host.split(":")), WAIT)
        self.addCleanup(raw.close)
        host_line = f"Host: {host}\r\n" if host_line is None else host_line
        raw.sendall((f"GET /x {http}\r\n{host_line}Upgrade: websocket\r\n{connection}"
                     f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: {version}\r\n{extra}\r\n").encode() + tail)
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = raw.recv(65536)
            self.assertTrue(chunk, f"closed in the middle of the handshake: {data!r}")
            data += chunk
        head, _, rest = data.partition(b"\r\n\r\n")
        return raw, head.decode(), rest

    def test_negotiation(self):
        supported = ("realtime",)
        for offered, expected in (
                (None, (None, None)), ("realtime", ("realtime", None)),
                ("realtime, openai-insecure-api-key.sk-1, openai-beta.realtime-v1", ("realtime", "sk-1")),
                ("arcane-token.t0k", (None, "t0k")), ("arcane-token.", (None, None)), ("other", (None, None))):
            self.assertEqual(ws.negotiate_protocol(offered, supported), expected)
        self.assertEqual(ws.negotiate_protocol("arcane-token.a", ("arcane-token.a",)), (None, "a"))
        self.assertTrue(ws.token_matches("sécret", "sécret"))
        self.assertFalse(ws.token_matches(None, "") or ws.token_matches("a", "b"))

    def test_token_is_checked_and_never_echoed(self):
        host = self.echo_server(protocols=("realtime",), authorize=lambda token: ws.token_matches(token, "s3cret"))
        _, head, _ = self.request(host, "Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.s3cret\r\n")
        self.assertIn(" 101 ", head)
        self.assertIn("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", head)
        self.assertIn("Sec-WebSocket-Protocol: realtime\r\n", head + "\r\n")
        self.assertNotIn("s3cret", head)
        for extra in ("", "Sec-WebSocket-Protocol: realtime, arcane-token.wrong\r\n"):
            _, head, _ = self.request(host, extra)
            self.assertIn(" 401 ", head)
            self.assertNotIn("wrong", head)
        with ws.ws_connect(f"ws://{host}/", headers={"Authorization": "Bearer s3cret"}) as client:
            client.send("in")
            self.assertEqual(client.recv(WAIT), "in")

    def test_refusals(self):
        host = self.echo_server(allow_origin=lambda origin: origin == "https://ok.example")
        for options, status in (({"version": "8"}, 426), ({"key": "c2hvcnQ="}, 400), ({"key": "!"}, 400),
                                ({"extra": "Origin: https://evil.example\r\n"}, 403),
                                ({"extra": "Origin: https://ok.example\r\n"}, 101),
                                ({"extra": f"Origin: http://{host}\r\n"}, 101),
                                ({"extra": f"Origin: ftp://{host}\r\n"}, 403),
                                ({"extra": "Origin:\r\n"}, 403), ({"extra": "Origin: null\r\n"}, 403),
                                ({"extra": "Origin: http://[\r\n"}, 403),
                                ({"http": "HTTP/1.0"}, 400), ({"host_line": ""}, 400),
                                ({"host_line": "Host:\r\n"}, 400),
                                ({"connection": "Connection: keep-alive\r\nConnection: Upgrade\r\n"}, 101),
                                ({"connection": "Connection: keep-alive\r\n"}, 426)):
            self.assertIn(f"HTTP/1.1 {status} ", self.request(host, **options)[1], options)
        for line in (f"Host: {host}", "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==", "Sec-WebSocket-Version: 13",
                     f"Origin: http://{host}\r\nOrigin: http://{host}"):
            self.assertIn("HTTP/1.1 400 ", self.request(host, line + "\r\n")[1], line)

    def test_frames_sent_with_the_handshake_are_not_lost(self):
        host = self.echo_server()
        raw, _, rest = self.request(host, tail=frame(ws.TEXT, b"early") + frame(ws.TEXT, b"bird"))
        parser = server_parser()
        parser.feed(rest)
        self.assertEqual([read_event(raw, parser)[1] for _ in range(2)], ["early", "bird"])

    def test_client_masks_and_validates(self):
        with contextlib.closing(socket.create_server(("127.0.0.1", 0))) as listener:
            url = f"ws://127.0.0.1:{listener.getsockname()[1]}/p?q=1"

            def answer(accept_for, extra=""):
                conn, _ = listener.accept()
                conn.settimeout(WAIT)
                head = b""
                while b"\r\n\r\n" not in head:
                    chunk = conn.recv(4096)
                    self.assertTrue(chunk, "closed in the middle of the handshake")
                    head += chunk
                key = next(line for line in head.decode().split("\r\n") if line.startswith("Sec-WebSocket-Key"))
                reply = ("HTTP/1.1 101 OK\r\nUpgrade: websocket\r\nConnection: upgrade\r\nSec-WebSocket-Accept: "
                         + accept_for(key.split(": ")[1]) + "\r\n" + extra + "\r\n")
                conn.sendall(reply.encode() + frame(ws.TEXT, b"hi", mask=False))
                return conn, head

            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                served = pool.submit(answer, ws.accept_key)
                with ws.ws_connect(url) as client:
                    conn, head = served.result(WAIT)
                    with conn:
                        self.assertTrue(head.startswith(b"GET /p?q=1 HTTP/1.1\r\n"))
                        self.assertEqual(client.recv(WAIT), "hi")
                        client.send("secret")
                        wire = conn.recv(64)
                        self.assertEqual(wire[:2], b"\x81\x86")  # MASK bit set
                        self.assertEqual(ws.apply_mask(wire[6:], wire[2:6]), b"secret")
                served = pool.submit(answer, lambda key: ws.accept_key("wrong"))
                with self.assertRaises(ws.HandshakeError):
                    ws.ws_connect(url)
                served.result(WAIT)[0].close()
                served = pool.submit(answer, ws.accept_key, "Sec-WebSocket-Accept: again\r\n")
                with self.assertRaisesRegex(ws.HandshakeError, "duplicate"):
                    ws.ws_connect(url)
                served.result(WAIT)[0].close()
                served = pool.submit(answer, ws.accept_key, "Connection: keep-alive\r\nX: 1\r\nX: 2\r\n")
                with ws.ws_connect(url) as client:
                    self.assertEqual(client.recv(WAIT), "hi")
                    served.result(WAIT)[0].close()
        for value in ("a\r\nInjected: 1", "a\x7f"):
            with self.assertRaises(ValueError):
                ws.ws_connect("ws://127.0.0.1/", headers={"X": value})
        with self.assertRaises(ValueError):
            ws.ws_connect("wss://127.0.0.1/")

    def test_reverse_proxy(self):
        upstream = self.echo_server()
        results, relayed = [], threading.Event()

        def relay(handler):
            results.append(
                ws.ws_reverse_proxy(ws.ws_upgrade(handler), f"ws://{upstream}/v1/audio/transcriptions/stream"))
            relayed.set()
        proxy = self.http_server(relay)
        client = ws.ws_connect(f"ws://{proxy}/")
        for message in ("text ✓", b"\x00\x01" * 50000):
            client.send(message)
            self.assertEqual(client.recv(WAIT), message)
        client.close(4001, "client done")
        self.assertEqual(self.seen, ["text ✓", b"\x00\x01" * 50000])
        self.assertTrue(relayed.wait(WAIT))
        with ws.ws_connect(f"ws://{proxy}/") as client:
            client.send("again")
            self.assertEqual(client.recv(WAIT), "again")
            self.assertEqual(results, [(4001, "client done")])

    def test_reverse_proxy_upstream_close_loss_and_absence(self):
        for upstream_action, expected in ((lambda peer: peer.close(4002, "upstream done"), (4002, "upstream done")),
                                          (lambda peer: peer._abort(1006, ""), (1011, "connection lost"))):
            (front, client), (peer, upstream) = self.ws_pair(), self.ws_pair()
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                done = pool.submit(ws.ws_reverse_proxy, front, upstream)
                upstream_action(peer)
                with self.assertRaises(ws.WsClosed) as caught:
                    client.recv(WAIT)
                self.assertEqual((caught.exception.code, caught.exception.reason), expected)
                done.result(WAIT)
        with contextlib.closing(socket.create_server(("127.0.0.1", 0))) as unused:
            port = unused.getsockname()[1]
        for url in (f"ws://127.0.0.1:{port}/", "wss://127.0.0.1/", "ws://127.0.0.1:99999/", "ws://["):
            front, client = self.ws_pair()
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                done = pool.submit(ws.ws_reverse_proxy, front, url)
                with self.assertRaises(ws.WsClosed) as caught:
                    client.recv(WAIT)
                self.assertEqual(caught.exception.code, 1011)
                self.assertEqual(done.result(WAIT), (1011, "upstream unavailable"))
            self.assertFalse(front._writer.is_alive())

    def test_reverse_proxy_blames_the_upstream_for_a_failed_send_to_it(self):
        front, client = self.ws_pair()
        closed = threading.Event()

        def recv(_timeout):
            wait_for(closed)
            raise ws.WsClosed(1006, "connection lost")
        upstream = unittest.mock.Mock(recv=recv, close=lambda *args: closed.set())
        upstream.send.side_effect = ws.WsClosed(1006, "connection lost")
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            done = pool.submit(ws.ws_reverse_proxy, front, upstream)
            client.send("x")
            with self.assertRaises(ws.WsClosed) as caught:
                client.recv(WAIT)
            self.assertEqual(caught.exception.code, 1011)
            done.result(WAIT)

    def test_reverse_proxy_relays_a_close_without_a_code(self):
        (front, client), (peer, upstream) = self.ws_pair(), self.ws_pair()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            done = pool.submit(ws.ws_reverse_proxy, front, upstream)
            client.start_close(None)
            with self.assertRaises(ws.WsClosed) as caught:
                peer.recv(WAIT)
            self.assertEqual(caught.exception.code, 1005)
            with self.assertRaises(ws.WsClosed):
                client.recv(WAIT)
            self.assertEqual(done.result(WAIT), (1005, ""))

    def test_reverse_proxy_drops_a_silent_client(self):
        front, raw = self.raw_pair()  # a client that answers no Ping
        peer, upstream = self.ws_pair()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            done = pool.submit(ws.ws_reverse_proxy, front, upstream, keepalive_s=0.01, idle_timeout_s=0.05)
            with self.assertRaises(ws.WsClosed) as caught:
                peer.recv(WAIT)
            self.assertEqual(caught.exception.code, 1001)
            self.assertEqual(done.result(WAIT), (1001, "client is gone"))

    def test_reverse_proxy_keeps_an_idle_upstream_alive(self):
        front, client = self.ws_pair()
        ours, raw = socket.socketpair()
        raw.settimeout(WAIT)
        self.addCleanup(raw.close)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            done = pool.submit(ws.ws_reverse_proxy, front, ws.WebSocket(ours, client=True), keepalive_s=0.01)
            self.assertEqual(read_event(raw, ws.FrameParser(require_mask=True)), (ws.PING, b""))
            raw.close()
            with self.assertRaises(ws.WsClosed):
                client.recv(WAIT)
            done.result(WAIT)


class TextTests(unittest.TestCase):
    def test_think_stripper_at_every_split(self):
        cases = (("<think>plan a < b</think>\n\nHello <b>you</b>", False, "Hello <b>you</b>"),
                 ("still thinking</think> Hi.", True, "Hi."),
                 ("A <think>x</think>B<think>unclosed", False, "A B"),
                 ("1 < 2 and <thin", False, "1 < 2 and <thin"), ("<think></think>", False, ""),
                 ("<think>a<think>b</think>secret</think> Hi.", False, "Hi."),
                 ("a<think>b</think>secret</think> Hi.", True, "Hi."),
                 ("\n<think>the prompt had opened it</think> Hi.", True, "Hi."),
                 ("stray</think> Hi. <think>x</think>Bye.", False, "strayHi. Bye."))
        for text, in_think, expected in cases:
            for size in range(1, len(text) + 1):
                strip = rt.ThinkStripper(in_think)
                out = "".join(strip.push(text[i:i + size]) for i in range(0, len(text), size)) + strip.flush()
                self.assertEqual(out, expected, (text, size))

    def split(self, text, size):
        splitter = rt.ClauseSplitter()
        out = [c for i in range(0, len(text), size) for c in splitter.push(text[i:i + size])]
        return out + splitter.flush()

    def test_clause_sizes_and_exact_join(self):
        text = ("Well, the short answer is yes, because Dr. Smith measured 3.14 and 1,000 units. After that, "
                "everything was repeated twice, and then some more, until nobody could tell the runs apart any "
                "longer! Was it worth it? " + "word " * 60 + "The end.")
        clauses = self.split(text, 1)
        self.assertEqual("".join(clauses), text)
        self.assertTrue(16 <= len(clauses[0]) <= 60, clauses[0])
        for clause in clauses[1:-1]:
            self.assertTrue(80 <= len(clause) <= 200, clause)
        for size in (2, 3, 7, 50, len(text)):
            self.assertEqual(self.split(text, size), clauses)

    def test_clause_boundaries(self):
        self.assertEqual(self.split("Hi. ", 1), ["Hi. "])
        self.assertEqual(self.split("I think that this is fine, really.", 1),
                         ["I think that this is fine, ", "really."])
        self.assertEqual(self.split("The value of pi is 3.14159 or so", 1), ["The value of pi is 3.14159 or so"])
        self.assertEqual(self.split("You should go to see Dr. Jones now.", 1), ["You should go to see Dr. Jones now."])
        self.assertEqual(self.split("a" * 70, 1), ["a" * 60, "a" * 10])
        self.assertEqual(self.split("今天天气很好我们一起去公园散步然后回家吧。好的", 1),
                         ["今天天气很好我们一起去公园散步然后回家吧。", "好的"])
        self.assertEqual(self.split("*** !!! ... --- *** !!! ... --- *** ", 1), [])

    def test_opening_phrase_is_chunk_invariant(self):
        for opening, rest in [
            ("Yes, certainly, ", "we can try that now."),
            ("In short: ", "it depends on the input."),
            ("The pedals turn the wheels ", "and the bike moves forward."),
            ("Change the active ", "project and show me progress."),
            ("A bicycle works ", "by converting energy."),
            ("It needs breaks ", "to prevent accidents."),
            ("Your result is 3.14 ", "units.")]:
            text = opening + rest
            for size in range(1, len(text) + 1):
                parts = self.split(text, size)
                self.assertEqual("".join(parts), text)
                if "3.14" in text:
                    self.assertIn("3.14", parts[0])
                else:
                    self.assertEqual(parts[0], opening)

    def test_opening_does_not_shorten_later_clauses(self):
        stream = rt.ClauseSplitter()
        self.assertEqual(stream.push("Yes. "), ["Yes. "])
        self.assertEqual(stream.push("This is the longer follow up, and here is more. "), [])
        self.assertEqual(stream.flush(), ["This is the longer follow up, and here is more. "])

    def test_cjk_opening_punctuation_and_unpunctuated(self):
        for mark in "。！？；，、":
            text = f"你好世界{mark}后面继续。"
            for size in range(1, len(text) + 1):
                parts = self.split(text, size)
                self.assertEqual(parts[0], f"你好世界{mark}", (mark, size, parts))
                self.assertEqual("".join(parts), text, (mark, size))

        text = "第一句短一些，第二句跟着来。真的吗？当然！好；那就这么办、我们出发吧。最后一句收尾。"
        baseline = self.split(text, 1)
        self.assertEqual(baseline[0], "第一句短一些，")
        self.assertEqual("".join(baseline), text)
        for size in (2, 3, 5, 17, len(text)):
            self.assertEqual(self.split(text, size), baseline)

        unpunctuated = "今" * 140
        for size in (1, 7, 140):
            parts = self.split(unpunctuated, size)
            self.assertEqual(parts[0], "今" * 60)
            self.assertTrue(all(p for p in parts))
            self.assertEqual("".join(parts), unpunctuated)
        self.assertEqual(self.split("今日は良い天気ですね", 3), ["今日は良い天気ですね"])

    def test_truncate_clauses(self):
        clauses = [rt.Clause("Hello there. ", 0, 1000, 24000), rt.Clause("How are you today? ", 1000, 3000, 48000)]
        texts = lambda ms: [c.text for c in rt.truncate_clauses(clauses, ms)]
        self.assertEqual(texts(0), [])
        self.assertEqual(texts(1000), ["Hello there. "])
        self.assertEqual(texts(2000), ["Hello there. ", "How are"])  # 9 of 19 characters, back to a word boundary
        self.assertEqual(texts(1050), ["Hello there. "])
        self.assertEqual(texts(3000), [c.text for c in clauses])
        self.assertEqual(rt.truncate_clauses(clauses, 2000)[-1].end_ms, 2000)
        for text, kept in (("今天天气", ["今天"]), ("今天天气 ", ["今天"]), ("Certainly ", []), ("Certainly.", [])):
            self.assertEqual([c.text for c in rt.truncate_clauses([rt.Clause(text, 0, 400, 9600)], 200)], kept)


# Session -----------------------------------------------------------------------------------------------------

HOLD = object()  # LLM script step: generate until cancelled


class FakeStt:
    def __init__(self, on_event):
        self.on_event, self.calls, self.audio, self.closed = on_event, [], b"", False
        self.on_commit, self.auto_ack = None, True

    def configure(self, **config):
        self.calls.append(("config", config))

    def append(self, pcm):
        self.audio += pcm

    def commit(self):
        self.calls.append("commit")
        if self.on_commit is not None:
            self.on_event({"type": "final", "text": self.on_commit, "t0_ms": 0, "t1_ms": 900, "reason": "commit"})

    def reset(self, seq):
        self.calls.append(("reset", seq))
        if self.auto_ack:
            self.ack(seq)

    def ack(self, seq):
        self.on_event({"type": "reset_ack", "seq": seq})

    def cancel(self):
        self.calls.append("cancel")

    def close(self):
        self.closed = True

    def vad(self, state, t_ms=0):
        self.on_event({"type": "vad", "state": state, "t_ms": t_ms, "prob": 0.9})

    def say(self, text, start=100, end=900):
        self.vad("speech_start", start)
        self.on_event({"type": "partial", "text": text[:3], "rev": 1, "t0_ms": start, "t1_ms": end - 10})
        self.vad("speech_end", end)
        if text:
            self.on_event({"type": "final", "text": text, "rev": 2, "t0_ms": start, "t1_ms": end, "reason": "vad"})


class FakeLlm:
    """Runs one script per turn: text pieces, HOLD, or an exception to raise."""

    def __init__(self, *scripts):
        self.scripts, self.calls, self.x, self.active, self.overlaps = list(scripts), [], [], 0, 0
        self.x_sent, self.holding, self.drain = threading.Event(), threading.Event(), threading.Event()
        self.before_tx = None
        self.drain.set()
        self.tx = 40

    def run_turn(self, messages, *, on_text, on_tx_id, cancel_event, sampling, max_tokens):
        self.overlaps += self.active
        self.active += 1
        self.tx += 1
        try:
            self.calls.append({"messages": messages, "sampling": sampling, "max_tokens": max_tokens})
            if self.before_tx is not None:
                self.before_tx(cancel_event)
            on_tx_id(self.tx, self.cancel)
            for step in self.scripts.pop(0):
                if isinstance(step, Exception):
                    raise step
                if step is HOLD:
                    self.holding.set()
                    wait_for(cancel_event)
                    wait_for(self.drain)
                    on_text(" Text after the cancel is never spoken.")
                    raise concurrent.futures.CancelledError()
                on_text(step)
            return "stop"
        finally:
            cancel_event.set()  # as universal_server does when a request ends, for whatever reason
            self.active -= 1

    def cancel(self, tx_id):
        self.x.append(tx_id)
        self.x_sent.set()


class FakeTts:
    """10 ms of audio per character. Holds in read() for a text that contains `hold`, until aborted."""

    def __init__(self, hold=None):
        self.hold, self.texts, self.voices, self.speeds = hold, [], [], []
        self.reading, self.aborted = threading.Event(), threading.Event()
        self.fail = self.on_open = None

    def open(self, text, voice, speed=None):
        if self.on_open is not None:
            self.on_open()
        self.texts.append(text)
        self.voices.append(voice)
        self.speeds.append(speed)
        return self.Call(self, text)

    class Call:
        def __init__(self, tts, text):
            self.tts, self.text = tts, text

        def read(self):
            if self.tts.fail is not None:
                raise self.tts.fail
            if self.tts.hold is not None and self.tts.hold in self.text:
                self.tts.reading.set()
                wait_for(self.tts.aborted)
                raise ConnectionAbortedError("aborted")
            return b"\x01\x02" * (240 * len(self.text))

        def abort(self):
            self.tts.aborted.set()


FIRST = "This is the first clause. "   # 25 spoken characters: 250 ms
SECOND = "And this is the second clause, which has to be rather longer than the first one was. "


class SessionCase(ThreadCheckedCase):
    def session(self, llm=None, tts=None, ws_options=None, client=True, **options):
        self.llm, self.tts = llm or FakeLlm(), tts or FakeTts()
        a, b = socket.socketpair()
        if not client:
            a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        server = ws.WebSocket(a, **(ws_options or {}))

        def stt_factory(on_event):
            self.stt = FakeStt(on_event)
            return self.stt
        self.s = rt.RealtimeSession(server, stt_factory=stt_factory, llm=self.llm, tts=self.tts, **options)
        self.runner = threading.Thread(target=self.s.run)
        self.runner.start()
        self.log = []
        if client:
            self.client = ws.WebSocket(b, client=True)
            self.addCleanup(self.finish)
            self.created = self.until("session.created")
        else:
            b.settimeout(WAIT)
            self.raw = b
            self.addCleanup(lambda: (b.close(), self.runner.join(WAIT), self.check_closed()))

    def finish(self):
        self.client.close()
        self.runner.join(WAIT)
        self.check_closed()

    def check_closed(self):
        self.assertFalse(self.runner.is_alive())
        self.assertEqual(self.s.state, "CLOSED")
        self.assertTrue(self.stt.closed)

    def send(self, kind, **fields):
        self.client.send(json.dumps({"type": kind, **fields}))

    def until(self, kind):
        """Receive up to the first event of this type. self.log keeps everything received."""
        while True:
            event = json.loads(self.client.recv(WAIT))
            self.log.append(event)
            if event["type"] == kind:
                return event

    def types(self):
        """Event types received, with runs of the same type collapsed."""
        kinds = [e["type"] for e in self.log]
        return [k for i, k in enumerate(kinds) if i == 0 or kinds[i - 1] != k]

    @contextlib.contextmanager
    def hold_next_audio(self, after_samples=0):
        # Windows socketpair() uses TCP. The peer buffer can absorb several
        # chunks even at SO_SNDBUF=4096. Hold a real send after dequeue so
        # that these tests interrupt at the same boundary on every run.
        if sys.platform != "win32":
            yield
            return
        resume = threading.Event()
        send = socket.socket.send

        def slow_peer(sock, data, *args, **kwargs):
            turn = self.s._turn
            if (sock is self.s.ws._sock and self.s.ws._sending == "audio:1"
                    and turn and turn.delivered > after_samples):
                wait_for(resume)
            return send(sock, data, *args, **kwargs)

        with unittest.mock.patch.object(socket.socket, "send", slow_peer):
            try:
                yield
            finally:
                resume.set()

    def read_exactly(self, parser):
        """One message from self.raw, without taking any byte after it out of the socket."""
        def take(n):
            data = b""
            while len(data) < n:
                chunk = self.raw.recv(n - len(data))
                self.assertTrue(chunk, "closed in the middle of a message")
                data += chunk
            parser.feed(data)
            return data
        while (event := parser.next()) is None:
            n = take(2)[1]
            take(int.from_bytes(take({126: 2, 127: 8}[n]), "big") if n >= 126 else n)
        return event

    def manual(self):
        self.send("session.update", session={"turn_detection": None})
        self.until("session.updated")

    def append(self, n=2400):
        self.send("input_audio_buffer.append", audio=base64.b64encode(b"\x05\x00" * n).decode())

    def sync(self):
        """Return once the session has handled every client event sent before."""
        self.send("bogus", event_id="sync")
        while self.until("error")["error"]["event_id"] != "sync":
            pass

    def commit(self):
        """Append and commit audio in manual mode; returns the item id."""
        self.append()
        self.send("input_audio_buffer.commit")
        return self.until("input_audio_buffer.committed")["item_id"]

    def final(self, text, t1_ms):
        self.stt.on_event({"type": "final", "text": text, "t1_ms": t1_ms})

    def transcripts(self):
        self.sync()
        return [(e["item_id"], e["transcript"]) for e in self.log if e["type"].endswith("transcription.completed")]

    def llm_done(self):
        """An event that is set once the LLM worker has let go of the first turn's transaction."""
        done, q = threading.Event(), self.s._tts_q

        def put(entry):
            q.put(entry)
            if entry is not None and entry[1] is None:
                done.set()
        self.s._tts_q = types.SimpleNamespace(put=put, get=q.get)
        return done

    def history(self):
        return [(item.role, item.text) for item in self.s.items]


class SessionTests(SessionCase):
    def test_manual_turn(self):
        self.session(FakeLlm([FIRST + SECOND]), instructions="Be brief.")
        self.assertEqual(self.created["session"]["turn_detection"]["type"], "server_vad")
        self.manual()
        self.assertEqual(self.stt.calls[-2:], [
            ("config", {"vad": "off", "encoding": "pcm_s16le", "sample_rate": 24000}), ("reset", 1)])
        self.stt.on_commit = "What is up?"
        self.append()
        self.send("input_audio_buffer.commit")
        self.send("response.create")
        done = self.until("response.done")
        self.assertEqual(self.types()[2:], [
            "input_audio_buffer.committed", "conversation.item.input_audio_transcription.completed",
            "response.created", "response.audio_transcript.delta", "response.audio.delta",
            "response.audio_transcript.delta", "response.audio.delta", "response.audio_transcript.done",
            "response.audio.done", "response.done"])
        self.assertEqual(done["response"]["status"], "completed")
        self.assertEqual(self.stt.audio, b"\x05\x00" * 2400)
        self.assertEqual(self.history(), [("user", "What is up?"), ("assistant", FIRST + SECOND)])
        self.assertEqual(self.llm.calls, [{"messages": [{"role": "system", "content": "Be brief."},
                                                        {"role": "user", "content": "What is up?"}],
                                           "sampling": None, "max_tokens": 512}])
        audio = [base64.b64decode(e["delta"]) for e in self.log if e["type"] == "response.audio.delta"]
        self.assertTrue(all(len(a) % 2 == 0 and len(a) <= 16384 for a in audio))
        self.assertTrue(all(len(e["delta"]) <= 16384 for e in self.log if e["type"] == "response.audio.delta"))
        self.assertEqual(b"".join(audio), b"\x01\x02" * 240 * (len(FIRST.strip()) + len(SECOND.strip())))
        clauses = self.s.items[-1].played_clauses
        self.assertEqual([(c.text, c.start_ms, c.end_ms, c.n_samples) for c in clauses],
                         [(FIRST, 0, 250, 6000), (SECOND, 250, 250 + 10 * len(SECOND.strip()),
                                                  240 * len(SECOND.strip()))])

    def test_server_vad_turn_and_growing_history(self):
        self.session(FakeLlm(["<think>Let me see.</", "think>\n\nHello", " there."], ["Fine."]))
        self.stt.say("Hi.", 320, 1280)
        self.until("response.done")
        self.assertEqual(self.types()[1:], [
            "input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed", "response.created",
            "response.audio_transcript.delta", "response.audio.delta", "response.audio_transcript.done",
            "response.audio.done", "response.done"])
        self.assertEqual((self.log[1]["audio_start_ms"], self.log[2]["audio_end_ms"]), (320, 1280))
        self.assertEqual(len({e["item_id"] for e in self.log[1:5]}), 1)
        self.assertEqual(self.tts.texts, ["Hello there."])
        self.stt.say("How are you?", 2000, 3000)
        self.until("response.done")
        self.assertEqual(self.llm.calls[1]["messages"], [
            {"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hello there."},
            {"role": "user", "content": "How are you?"}])
        self.assertEqual([call["sampling"] for call in self.llm.calls], [None, None])

    def test_session_update(self):
        self.session(FakeLlm(["Yes."]))
        self.send("session.update", session={
            "temperature": 0.7, "voice": "bf_emma", "instructions": "x", "max_response_output_tokens": 64,
            "input_audio_sample_rate": 16000,
            "turn_detection": {"type": "server_vad", "threshold": 0.6, "prefix_padding_ms": 200,
                               "silence_duration_ms": 500}})
        config = self.until("session.updated")["session"]
        self.assertTrue(config["turn_detection"]["interrupt_response"])
        self.assertEqual(self.stt.calls[-1], ("reset", 1))
        kind, stt = self.stt.calls[-2]
        self.assertAlmostEqual(stt.pop("offset_prob"), 0.45)
        self.assertEqual(stt, {"vad": "silero", "encoding": "pcm_s16le", "sample_rate": 16000, "onset_prob": 0.6,
                               "pre_roll_ms": 200, "overhang_ms": 500,
                               "partial_interval_ms": 0, "emit_empty_final": True, "speculative_silence_ms": 128})
        for bad in ({"temperature": float("nan")}, {"temperature": True}, {"voice": ""}, {"turn_detection": "off"},
                    {"voice": "ok", "max_response_output_tokens": 0}, {"output_audio_format": "g711_ulaw"},
                    {"turn_detection": {"interrupt_response": 1}}, None,
                    {"input_audio_sample_rate": 16000.0}, {"input_audio_sample_rate": True},
                    *({"turn_detection": {"threshold": t}} for t in (0, 0.1, 0.15))):
            self.send("session.update", session=bad, event_id="bad")
            self.assertEqual(self.until("error")["error"]["event_id"], "bad")
        self.assertEqual(self.s.config, config)  # a rejected update changes nothing
        calls = len(self.stt.calls)
        self.send("session.update", session={"turn_detection": {"interrupt_response": False}, "voice": "bf_emma"})
        self.until("session.updated")
        self.assertEqual(len(self.stt.calls), calls)  # nothing for STT, so it keeps the audio it has
        self.send("session.update", session={"turn_detection": {"threshold": 0.16}})
        self.until("session.updated")
        self.assertEqual((self.stt.calls[-2][1]["onset_prob"], self.stt.calls[-2][1]["offset_prob"]), (0.16, 0.05))
        self.stt.say("Go")
        self.until("response.done")
        self.assertEqual((self.llm.calls[0]["sampling"], self.llm.calls[0]["max_tokens"]), ({"temperature": 0.7}, 64))
        self.assertEqual(self.tts.voices, ["bf_emma"])

    def test_errors_leave_the_session_healthy(self):
        self.session(FakeLlm(["Still here."]))
        for message in ("{nope", "[1]", "42", b"\x00\x01", '{"type": 3}', '{"type": "bogus"}', "{}", "[" * 100000,
                        '{"type": "input_audio_buffer.append", "audio": "!!"}',
                        '{"type": "input_audio_buffer.append", "audio": "AAAA"}',  # 3 bytes
                        '{"type": "input_audio_buffer.append"}', '{"type": "input_audio_buffer.commit"}',
                        '{"type": "response.cancel"}', '{"type": "response.create"}',
                        '{"type": "conversation.item.truncate", "content_index": false, "audio_end_ms": 5}',
                        '{"type": "conversation.item.truncate", "item_id": "x", "audio_end_ms": 5}',
                        '{"type": "conversation.item.truncate", "item_id": "x", "audio_end_ms": -5}'):
            self.client.send(message)
            self.assertEqual(json.loads(self.client.recv(WAIT))["type"], "error", message[:60])
        for response in (None, [], False, "", 0):
            self.send("response.create", response=response)
            self.assertEqual(self.until("error")["error"]["param"], "response", response)
        self.stt.on_event({"type": "error", "message": "bad audio"})
        self.assertIn("bad audio", self.until("error")["error"]["message"])
        self.stt.on_event({"type": "vad", "state": "speech_end", "t_ms": float("inf")})
        self.stt.say("Hello?")
        self.assertEqual(self.until("response.done")["response"]["status"], "completed")

    def test_wordless_utterance_gets_no_final_from_stt(self):
        self.session(FakeLlm(["Ok."]), final_timeout_s=0.02)
        self.stt.say("")
        self.assertEqual(self.until("conversation.item.input_audio_transcription.completed")["transcript"], "")
        self.assertEqual((self.s.state, self.llm.calls), ("IDLE", []))
        self.stt.say("Real words", 2000, 3000)
        self.until("response.done")
        self.assertEqual(self.history()[0], ("user", "Real words"))

    def test_final_is_matched_to_its_utterance_by_time(self):
        self.session(FakeLlm(["Ok."]))
        self.stt.say("", 100, 900)      # no final for this one
        self.stt.say("Words", 1500, 2500)
        self.until("response.done")
        done = [e for e in self.log if e["type"].endswith("transcription.completed")]
        committed = [e["item_id"] for e in self.log if e["type"] == "input_audio_buffer.committed"]
        self.assertEqual([(e["item_id"], e["transcript"]) for e in done], [(committed[0], ""), (committed[1], "Words")])

    def test_utterance_longer_than_one_stt_window(self):
        self.session(FakeLlm(["Ok."]))
        self.stt.vad("speech_start", 0)
        self.stt.on_event({"type": "final", "text": "A long", "t1_ms": 28000})
        self.stt.vad("speech_end", 30000)
        self.stt.on_event({"type": "final", "text": "story", "t1_ms": 30000})
        self.until("response.done")
        self.assertEqual(self.history()[0], ("user", "A long story"))

    def test_rollover_finals_that_arrive_after_the_end_of_speech(self):
        self.session(FakeLlm(["Ok."], ["Ok."]))
        self.stt.vad("speech_start", 0)
        self.stt.vad("speech_end", 29000)
        self.stt.on_event({"type": "final", "text": "A long", "t1_ms": 28000})
        self.assertEqual((self.s.state, self.history()), ("TRANSCRIBING", []))
        self.stt.on_event({"type": "final", "text": "story", "t1_ms": 29000})
        self.until("response.done")
        # The client commits while a full window is still being decoded: the end of speech is not known yet.
        self.stt.vad("speech_start", 30000)
        self.append()
        self.send("input_audio_buffer.commit")
        self.until("input_audio_buffer.committed")
        self.stt.on_event({"type": "final", "text": "Another", "t1_ms": 58000})
        self.assertEqual(self.s.state, "TRANSCRIBING")
        self.stt.vad("speech_end", 59000)
        self.stt.on_event({"type": "final", "text": "one", "t1_ms": 59000})
        self.until("response.done")
        self.assertEqual([text for role, text in self.history() if role == "user"], ["A long story", "Another one"])
        self.assertEqual(len(self.llm.calls), 2)

    def test_overshooting_final_closes_its_utterance_and_late_ones_make_no_item(self):
        self.session(FakeLlm(["Ok."], ["Ok."]))
        self.stt.vad("speech_start", 0)
        self.stt.vad("speech_end", 29000)
        self.final("A long", 28000)
        self.final("story", 29001)
        self.final("late", 29002)
        self.until("response.done")
        item = next(e["item_id"] for e in self.log if e["type"] == "input_audio_buffer.committed")
        self.assertEqual(self.transcripts(), [(item, "A long story")])
        self.stt.vad("speech_start", 30000)
        self.final("late", 29003)  # not a part of the new utterance either
        self.stt.vad("speech_end", 31000)
        self.final("Next", 31000)
        self.until("response.done")
        self.assertEqual([text for _, text in self.transcripts()], ["A long story", "Next"])

    def test_final_that_arrives_after_the_next_speech_start(self):
        self.session(FakeLlm(["Ok."]))
        self.stt.vad("speech_start", 100)
        self.stt.vad("speech_end", 900)
        self.stt.vad("speech_start", 1000)
        self.final("One", 900)
        self.assertEqual(self.history(), [("user", "One")])
        self.final("Two", 29000)  # a full window of the second utterance
        self.stt.vad("speech_end", 30000)
        self.final("three", 30000)
        self.until("response.done")
        self.assertEqual([text for _, text in self.transcripts()], ["One", "Two three"])

    def test_no_wait_for_a_final_after_a_full_window_and_silence(self):
        for end in (28000, 28000 + rt._VAD_DEFAULTS["silence_duration_ms"]):
            for final_first in (True, False):
                with self.subTest(end=end, final_first=final_first):
                    self.session(FakeLlm(["Ok."]))
                    self.stt.vad("speech_start", 0)
                    if final_first:
                        self.final("Exactly", 28000)
                    self.stt.vad("speech_end", end)
                    if not final_first:
                        self.final("Exactly", 28000)
                    self.assertEqual(self.history()[0], ("user", "Exactly"))  # at once, not after a timeout
                    self.until("response.done")
                    self.finish()
        self.session(FakeLlm(["Ok."]))
        self.stt.vad("speech_start", 0)
        self.send("input_audio_buffer.commit")
        self.until("input_audio_buffer.committed")
        self.final("Exactly", 28000)
        self.assertEqual(self.history(), [])
        self.stt.vad("speech_end", 28000)
        self.assertEqual(self.history()[0], ("user", "Exactly"))
        self.until("response.done")

    def test_commit_of_speech_that_began_in_the_append_that_ended_the_last(self):
        self.session()
        self.append()
        self.sync()
        self.stt.vad("speech_start", 10)
        self.stt.vad("speech_end", 50)
        first = self.until("input_audio_buffer.committed")["item_id"]
        self.stt.vad("speech_start", 90)  # no append since
        second = self.until("input_audio_buffer.speech_started")["item_id"]
        self.send("input_audio_buffer.commit")
        event = self.until("input_audio_buffer.committed")
        self.assertEqual((event["item_id"], event["previous_item_id"]), (second, first))
        self.sync()
        self.assertEqual(self.stt.calls[-1], "commit")

    def test_commit_during_a_reset_waits_for_the_acknowledgement(self):
        self.session(FakeLlm(["Ok."]), final_timeout_s=0.02)
        self.manual()
        self.stt.auto_ack = False
        self.send("input_audio_buffer.clear")
        self.until("input_audio_buffer.cleared")
        first, second = self.commit(), self.commit()
        self.send("response.create")
        self.sync()
        self.assertEqual(self.s._timers, [])  # STT may be busy for longer than a final may take
        for seq in (None, True, 1):
            self.stt.ack(seq)
        self.assertEqual((self.s._reset_pending, self.s._timers), (2, []))
        with self.s._lock:  # the timers cannot run in between
            self.stt.ack(2)
            self.assertEqual(len(self.s._timers), 2)
            self.final("Real", 100)
        failed = self.until("conversation.item.input_audio_transcription.failed")  # no final for the second
        self.assertEqual((failed["item_id"], self.until("error")["error"]["code"]), (second, "transcription_failed"))
        self.final("late", 200)
        self.assertEqual(self.transcripts(), [(first, "Real")])
        self.send("response.create")
        self.until("response.done")
        self.assertEqual(self.history(), [("user", "Real"), ("assistant", "Ok.")])

    def test_transcription_error_fails_its_own_commit_only(self):
        self.session(FakeLlm(["Ok."]))
        self.manual()
        failed = self.commit()
        self.send("response.create")
        self.sync()
        self.stt.on_event({"type": "error", "code": "audio_limit_exceeded", "message": "30 s"})
        self.assertEqual(self.s.state, "TRANSCRIBING")  # that was about an append
        self.stt.on_event({"type": "error", "message": "transcribe failed: x"})
        self.assertEqual(self.s.state, "IDLE")
        event = self.until("conversation.item.input_audio_transcription.failed")
        self.assertEqual((event["item_id"], event["error"]["code"]), (failed, "transcription_failed"))
        self.assertEqual(self.until("error")["error"]["code"], "transcription_failed")  # for the response.create
        item = self.commit()
        self.send("response.create")
        self.sync()
        self.final("Works", 200)
        self.until("response.done")
        self.assertEqual(self.transcripts(), [(item, "Works")])

    def test_late_manual_answer_is_not_taken_for_the_next_commit(self):
        for late_error in (False, True):
            with self.subTest(late_error=late_error):
                self.session(FakeLlm(["Ok."]))
                self.manual()
                first = self.commit()
                self.send("response.create", response={"instructions": "Only for the first."})
                self.sync()
                self.s._on_final_timeout(self.s._awaiting[0])
                failed = self.until("conversation.item.input_audio_transcription.failed")
                self.assertEqual((failed["item_id"], failed["error"]["code"]), (first, "transcription_failed"))
                self.assertEqual(self.until("error")["error"]["code"], "transcription_failed")
                self.assertEqual(self.s.state, "IDLE")
                self.send("response.create")  # does not wait for the expired commit
                self.assertEqual(self.until("error")["error"]["code"], "conversation_empty")
                second = self.commit()
                self.send("response.create")
                self.sync()
                if late_error:
                    self.stt.on_event({"type": "error", "message": "transcribe failed: x"})
                else:
                    self.final("First", 100)
                self.assertEqual((self.s.state, self.history()), ("TRANSCRIBING", []))
                self.final("Second", 200)
                self.until("response.done")
                self.assertEqual(self.transcripts(), [(second, "Second")])
                self.assertEqual(self.types().count("conversation.item.input_audio_transcription.failed"), 1)
                self.assertEqual(self.llm.calls[0]["messages"], [{"role": "user", "content": "Second"}])
                self.finish()

    def test_timeouts_out_of_order_and_a_clear_after_them(self):
        self.session()
        self.manual()
        first, second = self.commit(), self.commit()
        self.sync()
        utterances = list(self.s._awaiting)
        for utterance in reversed(utterances):  # the timer threads may be scheduled in any order
            self.s._on_final_timeout(utterance)
        self.send("input_audio_buffer.clear")
        self.until("input_audio_buffer.cleared")
        self.assertEqual([e["item_id"] for e in self.log if e["type"].endswith("transcription.failed")],
                         [first, second])
        third = self.commit()
        self.sync()
        self.final("Third", 100)  # after a reset STT owes nothing for the commits before
        self.assertEqual(self.transcripts(), [(third, "Third")])

    def test_late_vad_final_is_not_a_part_of_the_next_commit(self):
        self.session(FakeLlm(["Ok."]))
        self.stt.vad("speech_start", 100)
        self.stt.vad("speech_end", 900)
        self.final("First", 900)
        self.until("response.done")
        self.stt.vad("speech_start", 1000)
        self.stt.vad("speech_end", 2000)
        self.final("late", 950)
        self.assertEqual((self.s.state, self.s._parts), ("TRANSCRIBING", []))
        self.llm.scripts.append(["Ok."])
        self.final("Second", 2000)
        self.until("response.done")
        self.assertEqual([text for _, text in self.transcripts()], ["First", "Second"])

    def test_vad_final_at_exact_start_ms_is_accepted(self):
        self.session(FakeLlm(["Ok."]))
        self.stt.vad("speech_start", 1000)
        self.send("input_audio_buffer.commit")
        self.until("input_audio_buffer.committed")
        self.stt.vad("speech_end", 1000)
        self.sync()
        self.final("Quick", 1000)
        self.assertEqual(self.transcripts()[-1][1], "Quick")

    def test_wordless_first_vad_commit_does_not_leak_instructions_to_second(self):
        self.session(FakeLlm(["Ok."]))
        self.send("session.update", session={"turn_detection": {"type": "server_vad", "create_response": False}})
        self.until("session.updated")
        self.stt.vad("speech_start", 100)
        self.stt.vad("speech_end", 900)
        first = self.until("input_audio_buffer.committed")["item_id"]
        self.send("response.create", response={"instructions": "Only for A."})
        self.sync()
        self.stt.vad("speech_start", 1000)
        self.stt.vad("speech_end", 1000)
        second = self.until("input_audio_buffer.committed")["item_id"]
        self.sync()
        self.final("Second", 1000)  # skips wordless A (last_ms=420) and belongs to B (start_ms=1000)
        done = self.until("response.done")
        self.assertEqual(done["response"]["status"], "completed")
        self.assertEqual(self.transcripts(), [(first, ""), (second, "Second")])
        self.assertEqual(len(self.llm.calls), 1)
        self.assertEqual(self.llm.calls[0]["messages"], [{"role": "system", "content": "Only for A."}])

    def test_listening_vad_final_at_exact_start_ms_is_kept(self):
        self.session(FakeLlm(["Ok."]))
        self.stt.vad("speech_start", 100)
        self.stt.vad("speech_end", 900)
        first = self.until("input_audio_buffer.committed")["item_id"]
        self.stt.vad("speech_start", 1000)  # B still listening (not yet committed)
        self.sync()
        self.final("Part", 1000)
        self.assertEqual(self.transcripts(), [(first, "")])
        self.assertEqual(self.s._parts, ["Part"])
        self.assertEqual(self.s._parts_ms, 1000)

    def test_overlapping_response_create_rejected_and_empty_first_does_not_leak(self):
        self.session(FakeLlm(["Ok."]))
        self.manual()
        first = self.commit()
        self.send("response.create")
        second = self.commit()
        self.send("response.create", response={"instructions": "For B."})
        self.assertEqual(self.until("error")["error"]["code"], "conversation_already_has_active_response")
        self.sync()
        self.final("", 100)  # A is empty: must fail immediately with conversation_empty, not bleed onto B
        self.assertEqual(self.until("error")["error"]["code"], "conversation_empty")
        self.assertEqual(self.transcripts(), [(first, "")])
        self.final("Second", 200)
        self.assertEqual(self.transcripts(), [(first, ""), (second, "Second")])
        self.assertEqual((self.s.state, self.llm.calls), ("IDLE", []))

    def test_uncoded_append_error_does_not_shift_manual_fifo(self):
        self.session()
        self.manual()
        first, second = self.commit(), self.commit()
        self.sync()
        self.stt.on_event({"type": "error", "message": "streaming audio error: transient"})
        self.assertEqual(self.until("error")["error"]["code"], "stt_error")
        self.final("First", 100)
        self.final("Second", 200)
        self.assertEqual(self.transcripts(), [(first, "First"), (second, "Second")])

    def test_late_error_on_expired_tombstone_is_suppressed(self):
        self.session()
        self.manual()
        first = self.commit()
        self.sync()
        self.s._on_final_timeout(self.s._awaiting[0])
        self.assertEqual(self.until("conversation.item.input_audio_transcription.failed")["item_id"], first)
        second = self.commit()
        self.sync()
        self.stt.on_event({"type": "error", "message": "transcribe failed: late"})
        self.final("Second", 200)
        self.assertEqual(self.transcripts(), [(second, "Second")])
        self.assertEqual([e for e in self.log if e["type"] == "error" and e["error"]["code"] != "unknown_event"], [])

    def test_failed_commit_takes_its_response_create_with_it(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout):
                self.session(FakeLlm(["Ok."]))
                self.manual()
                first = self.commit()
                self.send("response.create", response={"instructions": "Only for the first."})
                second = self.commit()
                self.sync()
                if timeout:
                    self.s._on_final_timeout(self.s._awaiting[0])
                    self.final("First", 100)
                else:
                    self.stt.on_event({"type": "error", "code": "stt_error", "message": "transcribe failed: x"})
                failed = self.until("conversation.item.input_audio_transcription.failed")
                self.assertEqual(failed["item_id"], first)
                self.assertEqual(self.until("error")["error"]["code"], "transcription_failed")  # before the second
                self.final("Second", 200)
                self.assertEqual(self.transcripts(), [(second, "Second")])
                self.assertEqual((self.s.state, self.llm.calls), ("IDLE", []))  # nobody asked to answer the second
                self.send("response.create")
                self.until("response.done")
                self.assertEqual(self.llm.calls[0]["messages"], [{"role": "user", "content": "Second"}])
                self.finish()

    def test_response_create_outlives_the_failure_of_a_later_commit(self):
        self.session(FakeLlm(["Ok."]))
        self.manual()
        self.commit()
        self.send("response.create", response={"instructions": "Be brief."})
        self.commit()
        self.sync()
        self.final("First", 100)
        self.stt.on_event({"type": "error", "message": "transcribe failed: x"})
        self.until("response.done")
        self.assertEqual(self.llm.calls[0]["messages"], [{"role": "system", "content": "Be brief."},
                                                         {"role": "user", "content": "First"}])

    def test_instructions_are_enough_for_a_response_to_a_wordless_transcript(self):
        self.session(FakeLlm(["Hello."]))
        self.manual()
        self.commit()
        self.send("response.create", response={"instructions": "Greet."})
        self.sync()
        self.final("", 100)
        self.assertEqual(self.until("response.done")["response"]["status"], "completed")
        self.assertEqual(self.llm.calls[0]["messages"], [{"role": "system", "content": "Greet."}])

    def test_vad_tuning_is_always_explicit(self):
        self.session()
        defaults = self.created["session"]["turn_detection"]
        self.assertEqual(self.stt.calls, [("config", {
            "vad": "silero", "encoding": "pcm_s16le", "sample_rate": 24000, "pre_roll_ms": 224, "overhang_ms": 352,
            "partial_interval_ms": 0, "emit_empty_final": True, "speculative_silence_ms": 96,
            "onset_prob": 0.5, "offset_prob": 0.35})])
        for vad in ({"threshold": 0.8, "silence_duration_ms": 900}, None, {"type": "server_vad"}):
            self.send("session.update", session={"turn_detection": vad})
            reported = self.until("session.updated")["session"]["turn_detection"]
        self.assertEqual(reported, defaults)
        self.assertEqual(self.stt.calls[-2], self.stt.calls[0])  # so STT does not go on with the 0.8 and 900

    def test_clear_that_does_not_reach_stt_is_not_acknowledged(self):
        self.session()
        self.stt.reset = unittest.mock.Mock(side_effect=ws.WsClosed(1006, "gone"))
        self.send("input_audio_buffer.clear")
        self.assertEqual(self.until("error")["error"]["code"], "stt_unavailable")
        with self.assertRaises(ws.WsClosed):
            self.until("never")
        self.assertNotIn("input_audio_buffer.cleared", self.types())

    def test_stale_results_do_not_cross_a_reset(self):
        self.session(FakeLlm(["Ok."]))
        self.stt.auto_ack, seq = False, 0
        for kind, fields, done in (
                ("input_audio_buffer.clear", {}, "input_audio_buffer.cleared"),
                ("session.update", {"session": {"turn_detection": {"threshold": 0.7}}}, "session.updated"),
                ("session.update", {"session": {"input_audio_sample_rate": 16000}}, "session.updated")):
            self.append(24000)
            self.stt.vad("speech_start", 0)
            self.stt.on_event({"type": "final", "text": "stale part", "t1_ms": 28000})
            self.assertEqual(self.s._parts, ["stale part"])
            self.send(kind, **fields)
            self.until(done)
            seq += 1
            self.send("input_audio_buffer.commit")  # also makes sure that the reset has been sent
            self.assertEqual(self.until("error")["error"]["code"], "input_audio_buffer_commit_empty")
            self.assertEqual((self.s.state, self.s._parts, self.stt.calls[-1]), ("IDLE", [], ("reset", seq)))
            self.stt.say("stale", 100, 29000)
            self.stt.ack(seq - 1)
            self.stt.say("stale too", 100, 29000)
            self.assertEqual((self.s.state, self.history()), ("IDLE", []))
            self.stt.ack(seq)
        self.stt.say("Fresh", 100, 900)
        self.until("response.done")
        self.assertEqual(self.history()[0], ("user", "Fresh"))
        started = [e for e in self.log if e["type"].endswith("speech_started")][-1]
        self.assertEqual(started["audio_start_ms"], 3100)  # STT time restarts at a reset, session time does not

    def test_reset_reports_what_it_discards(self):
        self.session()
        self.manual()
        self.append()
        self.send("input_audio_buffer.commit")
        item = self.until("input_audio_buffer.committed")["item_id"]
        self.send("response.create")
        self.send("session.update", session={"input_audio_sample_rate": 16000})
        self.assertEqual(self.until("conversation.item.input_audio_transcription.failed")["item_id"], item)
        self.assertEqual(self.until("error")["error"]["code"], "input_audio_discarded")
        self.until("session.updated")
        self.assertEqual(self.s.state, "IDLE")

    def test_stt_that_never_acknowledges_a_reset_is_lost(self):
        self.session(reset_timeout_s=0.02)
        self.stt.auto_ack = False
        self.send("input_audio_buffer.clear")
        self.assertEqual(self.until("error")["error"]["code"], "stt_unavailable")
        with self.assertRaises(ws.WsClosed) as caught:
            self.client.recv(WAIT)
        self.assertEqual(caught.exception.code, 1011)

    def test_failed_reconfiguration_is_not_acknowledged(self):
        self.session()
        self.stt.configure = unittest.mock.Mock(side_effect=ws.WsClosed(1006, "gone"))
        self.send("session.update", session={"input_audio_sample_rate": 16000})
        self.assertEqual(self.until("error")["error"]["code"], "stt_unavailable")
        with self.assertRaises(ws.WsClosed):
            self.until("never")
        self.assertNotIn("session.updated", self.types())

    def test_manual_audio_beyond_the_stt_window_is_refused(self):
        self.session()
        self.manual()
        self.stt.on_commit = "Long"
        self.append(24000 * 20)
        self.append(24000 * 10)
        self.append(1)
        error = self.until("error")["error"]
        self.assertEqual((error["code"], error["param"]), ("audio_limit_exceeded", "audio"))
        self.assertEqual(len(self.stt.audio), 24000 * 30 * 2)
        self.send("input_audio_buffer.commit")
        self.until("conversation.item.input_audio_transcription.completed")
        self.append(24000 * 30)  # room again
        self.send("input_audio_buffer.clear")
        self.append(24000 * 30)
        self.send("input_audio_buffer.commit")
        self.until("conversation.item.input_audio_transcription.completed")
        self.assertEqual([e["type"] for e in self.log].count("error"), 1)
        self.stt.on_event({"type": "error", "code": "audio_limit_exceeded", "message": "30 s"})
        self.assertEqual(self.until("error")["error"]["code"], "audio_limit_exceeded")

    def test_response_create_instructions_wait_for_the_transcript(self):
        self.session(FakeLlm(["Ok."], ["Ok."]), instructions="Default.")
        self.manual()
        for instructions, expected in (("Only this once.", "Only this once."), (None, "Default.")):
            self.append()
            self.send("input_audio_buffer.commit")
            self.until("input_audio_buffer.committed")
            self.send("response.create", response={"instructions": instructions} if instructions else {})
            self.send("bogus")
            self.until("error")  # so response.create has been handled
            self.stt.on_event({"type": "final", "text": "Hi", "t1_ms": 100})
            self.until("response.done")
            self.assertEqual(self.llm.calls[-1]["messages"][0], {"role": "system", "content": expected})

    def test_response_is_not_done_while_audio_is_queued(self):
        reply = FIRST + "word " * 19 + "end. "  # the second clause has 1 s of audio in 4 chunks
        for barge_in in (False, True):
            with self.subTest(barge_in=barge_in):
                self.session(FakeLlm([reply]), client=False)
                draining, drain = threading.Event(), self.s.ws.drain
                self.s.ws.drain = lambda *args: (draining.set(), drain(*args))[1]
                parser, events = server_parser(), []

                def until(kind):
                    while True:
                        events.append(json.loads(self.read_exactly(parser)[1]))
                        if events[-1]["type"] == kind:
                            return events[-1]
                until("session.created")
                with self.hold_next_audio():
                    self.stt.say("Go")
                    until("response.audio_transcript.delta")
                    self.assertTrue(draining.wait(WAIT))
                    self.assertEqual(self.s.state, "SPEAKING")
                    with self.s.ws._cond:
                        self.assertTrue(self.s.ws._cond.wait_for(lambda: self.s._turn.delivered, WAIT))
                        self.assertEqual({item.tag for item in self.s.ws._out}, {None, "audio:1"})
                    if barge_in:
                        self.stt.vad("speech_start", 9000)
                        with self.s.ws._cond:
                            self.assertEqual({item.tag for item in self.s.ws._out}, {None})
                done = until("response.done")["response"]
                text = FIRST if barge_in else reply
                self.assertEqual((done["status"], self.history()), (
                    "cancelled" if barge_in else "completed", [("user", "Go"), ("assistant", text)]))
                self.assertEqual(done["output"][0]["content"][0]["transcript"], text)
                sent = sum(len(base64.b64decode(e["delta"])) for e in events if e["type"] == "response.audio.delta")
                self.assertEqual(self.s.items[-1].played_clauses[-1].end_ms, sent // 2 * 1000 // 24000)
                self.raw.close()
                self.runner.join(WAIT)

    def test_inf_output_tokens_is_a_finite_cap(self):
        self.session(FakeLlm(["Ok."]))
        self.send("session.update", session={"max_response_output_tokens": "inf"})
        self.assertEqual(self.until("session.updated")["session"]["max_response_output_tokens"], "inf")
        self.stt.say("Go")
        self.until("response.done")
        self.assertEqual(self.llm.calls[0]["max_tokens"], 4096)

    def test_clear_discards_a_pending_transcript(self):
        self.session()
        self.manual()
        self.append()
        self.send("input_audio_buffer.commit")
        self.until("input_audio_buffer.committed")
        self.send("input_audio_buffer.clear")
        self.until("input_audio_buffer.cleared")
        self.stt.on_event({"type": "final", "text": "stale", "t1_ms": 5})
        self.assertEqual((self.s.state, self.history()), ("IDLE", []))
        self.send("input_audio_buffer.commit")
        self.assertEqual(self.until("error")["error"]["code"], "input_audio_buffer_commit_empty")
        self.assertEqual(self.stt.calls[-1], ("reset", 2))

    def test_failures_end_the_response_only(self):
        self.session(FakeLlm([RuntimeError("engine lost")], ["Speak this."], ["Recovered."]))
        self.stt.say("One")
        done = self.until("response.done")["response"]
        self.assertEqual((done["status"], done["status_details"]["error"]["message"]), ("failed", "engine lost"))
        self.tts.fail = RuntimeError("no voice")
        self.stt.say("Two")
        self.assertEqual(self.until("response.done")["response"]["status"], "failed")
        self.tts.fail = None
        self.stt.say("Three")
        self.assertEqual(self.until("response.done")["response"]["status"], "completed")
        self.assertEqual(self.llm.calls[-1]["messages"], [{"role": "user", "content": "One Two Three"}])


class BargeInTests(SessionCase):
    def test_cancel_in_mid_decode(self):
        self.session(FakeLlm([FIRST, "Not a full clause yet", HOLD], ["Next."]))
        self.llm.drain.clear()
        self.stt.say("Go")
        self.until("response.audio.delta")
        self.assertTrue(self.llm.holding.wait(WAIT))
        self.assertEqual(self.s.state, "SPEAKING")
        self.send("response.cancel")
        done = self.until("response.done")["response"]  # although the engine has not drained
        self.assertEqual((done["status"], done["status_details"]["reason"]), ("cancelled", "client_cancelled"))
        self.assertEqual((self.llm.active, self.s.state), (1, "CANCELLING"))
        self.assertTrue(self.llm.x_sent.wait(WAIT))
        self.assertEqual(self.llm.x, [41])
        self.assertEqual(self.history(), [("user", "Go"), ("assistant", FIRST)])
        self.stt.say("Again", 2000, 2500)
        self.until("response.created")
        self.assertEqual(len(self.llm.calls), 1)  # single flight: the next KP waits for the drain
        self.llm.drain.set()
        self.assertEqual(self.until("response.done")["response"]["status"], "completed")
        self.assertEqual((self.llm.overlaps, self.llm.x), (0, [41]))
        self.assertEqual(self.tts.texts, [FIRST.strip(), "Next."])
        self.assertEqual(self.llm.calls[1]["messages"][1], {"role": "assistant", "content": FIRST})

    def test_vad_barge_in_during_tts(self):
        self.session(FakeLlm([FIRST + SECOND], ["Sure."]), FakeTts(hold="second"))
        llm_done = self.llm_done()
        self.stt.say("Go")
        self.until("response.audio.delta")
        self.assertTrue(self.tts.reading.wait(WAIT) and llm_done.wait(WAIT))
        with unittest.mock.patch.object(self.s.ws, "drop_queued", wraps=self.s.ws.drop_queued) as drop:
            self.stt.vad("speech_start", 5000)
        drop.assert_called_once_with("audio:1")  # one cancellation, not one per step
        done = self.until("response.done")["response"]
        self.assertEqual((done["status"], done["status_details"]["reason"]), ("cancelled", "turn_detected"))
        self.assertEqual(done["output"][0]["content"][0]["transcript"], FIRST)
        self.assertTrue(self.tts.aborted.wait(WAIT))
        self.assertEqual(self.types()[-4:], ["input_audio_buffer.speech_started", "response.audio_transcript.done",
                                             "response.audio.done", "response.done"])
        self.assertEqual((self.llm.x, self.history()[-1]), ([], ("assistant", FIRST)))  # the LLM was already done
        self.stt.vad("speech_end", 6000)
        self.stt.on_event({"type": "final", "text": "Stop", "t1_ms": 6000})
        self.assertEqual(self.until("response.done")["response"]["status"], "completed")

    def test_cancel_after_the_engine_has_set_the_shared_cancel_event(self):
        self.session(FakeLlm([FIRST + SECOND], ["Next."]), FakeTts(hold="second"))
        self.llm.before_tx = lambda cancel: cancel.set()  # so even text that comes after it is spoken
        llm_done = self.llm_done()
        self.stt.say("Go")
        item = self.until("response.audio.delta")["item_id"]
        self.assertTrue(self.tts.reading.wait(WAIT) and llm_done.wait(WAIT))
        with unittest.mock.patch.object(self.s.ws, "drop_queued", wraps=self.s.ws.drop_queued) as drop:
            self.send("response.cancel")
            self.assertEqual(self.until("response.done")["response"]["status"], "cancelled")
        drop.assert_called_once_with("audio:1")
        self.assertTrue(self.tts.aborted.wait(WAIT))
        ended = len(self.log)
        self.stt.say("Again", 2000, 3000)
        self.until("response.done")
        self.assertNotIn(item, [e.get("item_id") for e in self.log[ended:]])

    def test_silent_answer_is_never_referred_to(self):
        self.session(FakeLlm([HOLD], ["Ok."]))
        self.send("session.update", session={"turn_detection": {"interrupt_response": False}})
        self.until("session.updated")
        self.stt.say("One", 0, 500)
        self.assertTrue(self.llm.holding.wait(WAIT))
        one = self.until("input_audio_buffer.committed")["item_id"]
        self.stt.vad("speech_start", 900)
        self.send("input_audio_buffer.commit")
        two = self.until("input_audio_buffer.committed")
        self.assertEqual(two["previous_item_id"], one)  # not the answer that is being generated
        self.send("response.cancel")
        self.until("response.done")
        self.assertEqual(self.history(), [("user", "One")])
        self.stt.vad("speech_end", 1500)
        self.final("Two", 1500)
        answer = self.until("response.done")["response"]["output"][0]["id"]
        self.assertEqual(self.history(), [("user", "One"), ("user", "Two"), ("assistant", "Ok.")])
        self.stt.vad("speech_start", 2000)
        self.stt.vad("speech_end", 2500)
        self.assertEqual(self.until("input_audio_buffer.committed")["previous_item_id"], answer)

    def test_barge_in_while_thinking_answers_both_parts(self):
        self.session(FakeLlm([HOLD], ["Both."]))
        self.stt.say("First part", 0, 500)
        self.assertTrue(self.llm.holding.wait(WAIT))
        self.assertEqual(self.s.state, "THINKING")
        self.stt.say("and the second", 900, 1500)
        self.assertEqual(self.until("response.done")["response"]["output"], [])
        self.until("response.done")
        self.assertEqual(self.llm.calls[1]["messages"], [{"role": "user", "content": "First part and the second"}])

    def test_noise_while_thinking_does_not_lose_the_answer(self):
        self.session(FakeLlm([HOLD], ["Here."]), final_timeout_s=0.02)
        self.stt.say("Question", 0, 500)
        self.assertTrue(self.llm.holding.wait(WAIT))
        self.stt.say("", 900, 1500)
        self.assertEqual(self.until("response.done")["response"]["status"], "cancelled")
        self.assertEqual(self.until("response.done")["response"]["status"], "completed")

    def test_interrupt_response_false_finishes_then_answers(self):
        self.session(FakeLlm([FIRST], ["Second answer."]))
        self.send("session.update", session={"turn_detection": {"interrupt_response": False}})
        self.until("session.updated")
        gate = threading.Event()
        self.llm.before_tx = lambda _cancel: gate.wait(WAIT)
        self.stt.say("One", 0, 500)
        self.stt.say("Two", 900, 1500)
        gate.set()
        self.assertEqual([self.until("response.done")["response"]["status"] for _ in range(2)], ["completed"] * 2)
        self.assertEqual(self.llm.x, [])
        self.assertEqual(self.history(), [("user", "One"), ("assistant", FIRST), ("user", "Two"),
                                          ("assistant", "Second answer.")])
        self.assertEqual([call["messages"] for call in self.llm.calls], [
            [{"role": "user", "content": "One"}],
            [{"role": "user", "content": "One"}, {"role": "assistant", "content": FIRST},
             {"role": "user", "content": "Two"}]])

    def test_question_before_the_llm_starts_is_not_in_the_turn(self):
        self.session(FakeLlm([HOLD], [FIRST], ["Last."]))
        self.send("session.update", session={"turn_detection": {"interrupt_response": False}})
        self.until("session.updated")
        self.llm.drain.clear()
        self.stt.say("Zero", 0, 100)
        self.assertTrue(self.llm.holding.wait(WAIT))
        self.send("response.cancel")
        self.until("response.done")
        self.stt.say("One", 200, 500)  # its turn waits for the engine to drain
        self.stt.say("Two", 900, 1500)
        self.llm.drain.set()
        self.until("response.done")
        self.until("response.done")
        self.assertEqual(self.llm.calls[1]["messages"], [{"role": "user", "content": "Zero One"}])
        self.assertEqual(self.llm.calls[2]["messages"][-1], {"role": "user", "content": "Two"})

    def test_new_utterance_that_ends_a_turn_is_reported_as_turn_detected(self):
        self.session(FakeLlm([HOLD], ["Ok."]))
        self.send("session.update", session={"turn_detection": {"interrupt_response": False}})
        self.until("session.updated")
        self.stt.say("One", 0, 500)
        self.assertTrue(self.llm.holding.wait(WAIT))
        self.stt.vad("speech_start", 900)
        self.send("session.update", session={"turn_detection": {"interrupt_response": True}})
        self.until("session.updated")
        self.stt.vad("speech_end", 1500)
        self.stt.on_event({"type": "final", "text": "Two", "t1_ms": 1500})
        self.assertEqual(self.until("response.done")["response"]["status_details"]["reason"], "turn_detected")
        self.assertEqual(self.until("response.done")["response"]["status"], "completed")

    def test_cancel_while_the_tts_call_is_opened_aborts_it(self):
        self.session(FakeLlm([FIRST]))
        self.tts.on_open = lambda: self.stt.vad("speech_start", 5000)
        self.stt.say("Go")
        self.assertEqual(self.until("response.done")["response"]["status"], "cancelled")
        self.assertTrue(self.tts.aborted.wait(WAIT))

    def test_cancel_before_the_transaction_starts(self):
        self.session(FakeLlm([HOLD]))
        waiting = threading.Event()
        self.llm.before_tx = lambda cancel: (waiting.set(), cancel.wait(WAIT))
        self.stt.say("Go")
        self.assertTrue(waiting.wait(WAIT))
        self.send("response.cancel")
        self.assertEqual(self.until("response.done")["response"]["status"], "cancelled")
        self.assertTrue(self.llm.x_sent.wait(WAIT))
        self.assertEqual(self.llm.x, [41])

    def test_flushed_audio_is_not_in_the_history(self):
        words = "word " * 39 + "end. "  # 200 characters: about 2 s of audio per clause, 8 chunks
        self.session(FakeLlm([FIRST + words * 6]), client=False)
        parser, events = server_parser(), []

        def until(kind):
            while True:
                events.append(json.loads(read_event(self.raw, parser)[1]))
                if events[-1]["type"] == kind:
                    return events[-1]
        until("session.created")
        with self.hold_next_audio(240 * len(FIRST.strip()) + rt.AUDIO_CHUNK_BYTES // 2):
            self.stt.say("Go")
            until("response.audio.delta")  # all of the first clause
            until("response.audio.delta")  # 256 ms of the second, then the client stops reading
            with self.s.ws._cond:
                self.assertTrue(self.s.ws._cond.wait_for(lambda: len(self.s.ws._out) >= 8, WAIT))
            self.stt.vad("speech_start", 9000)
            self.assertEqual(self.s.ws.drop_queued("audio:1"), 0)  # flushed already
        spoken = self.s.items[-1]
        done = until("response.done")
        self.assertEqual(done["response"]["status"], "cancelled")
        received = sum(len(base64.b64decode(e["delta"])) for e in events if e["type"] == "response.audio.delta") // 2
        self.assertEqual(spoken.played_clauses[-1].end_ms, received * 1000 // 24000)  # exactly what was sent
        reply = FIRST + words * 6
        self.assertTrue(reply.startswith(spoken.text) and len(FIRST) < len(spoken.text) < len(reply))
        self.assertIn(reply[len(spoken.text)], " ")
        self.assertEqual(done["response"]["output"][0]["content"][0]["transcript"], spoken.text)

    def test_barge_in_latency(self):
        self.session(FakeLlm(*[[FIRST, HOLD]] * 10))
        latencies = []
        for i in range(10):
            self.llm.holding.clear()
            self.stt.say("Go", i * 1000, i * 1000 + 500)
            self.until("response.audio.delta")
            self.assertTrue(self.llm.holding.wait(WAIT))
            started = time.monotonic()
            self.stt.vad("speech_start", i * 1000 + 600)
            self.until("response.done")
            latencies.append(time.monotonic() - started)
            self.stt.vad("speech_end", i * 1000 + 700)
            if i == 9:
                break
            self.stt.on_event({"type": "final", "text": "", "t1_ms": i * 1000 + 700})
        self.assertEqual(len(self.llm.calls), 10)
        self.assertLess(sorted(latencies)[5], 0.06)  # the median: a busy host may delay a single one

    def test_truncate(self):
        self.session(FakeLlm([FIRST + SECOND], ["Ok."]))
        self.stt.say("Go")
        item = self.until("response.done")["response"]["output"][0]["id"]
        for end_ms, text in ((99999, FIRST + SECOND), (500, FIRST + "And this is the second"), (250, FIRST),
                             (249, FIRST.rstrip()), (240, "This is the first"), (240, "This is the first"),
                             (130, "This is the"), (240, "This is the"), (0, "")):
            self.send("conversation.item.truncate", item_id=item, content_index=0, audio_end_ms=end_ms)
            event = self.until("conversation.item.truncated")
            self.assertEqual((event["item_id"], event["content_index"], event["audio_end_ms"]), (item, 0, end_ms))
            self.assertEqual(self.history()[-1], ("assistant", text))
        self.stt.say("More", 5000, 6000)
        self.until("response.done")
        self.assertEqual(self.llm.calls[1]["messages"], [{"role": "user", "content": "Go More"}])

    def test_truncate_of_the_active_response_cancels_it(self):
        self.session(FakeLlm([FIRST, HOLD]))
        self.stt.say("Go")
        item = self.until("response.audio.delta")["item_id"]
        self.send("conversation.item.truncate", item_id=item, content_index=0, audio_end_ms=130)
        self.assertEqual(self.until("response.done")["response"]["status"], "cancelled")
        self.until("conversation.item.truncated")
        self.assertEqual(self.history()[-1], ("assistant", "This is the"))

    def test_truncate_is_applied_before_the_next_turn_starts(self):
        self.session(FakeLlm([FIRST, HOLD], ["Ok."]))
        self.send("session.update", session={"turn_detection": {"interrupt_response": False}})
        self.until("session.updated")
        self.stt.say("One", 0, 500)
        item = self.until("response.audio.delta")["item_id"]
        self.assertTrue(self.llm.holding.wait(WAIT))
        self.stt.say("Two", 900, 1500)
        self.send("conversation.item.truncate", item_id=item, content_index=0, audio_end_ms=130)
        done = self.until("response.done")["response"]
        self.assertEqual(done["output"][0]["content"][0]["transcript"], "This is the")
        self.until("response.created")
        self.assertEqual(self.types()[-3:], ["response.done", "conversation.item.truncated", "response.created"])
        self.until("response.done")
        self.assertEqual(self.llm.calls[1]["messages"], [
            {"role": "user", "content": "One"}, {"role": "assistant", "content": "This is the"},
            {"role": "user", "content": "Two"}])


class GaWireContractTests(SessionCase):
    """OpenAI GA Realtime wire contract while preserving default P3A behavior."""

    @staticmethod
    def pcm16_to_wav(pcm: bytes) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rt.TTS_RATE)
            wf.writeframes(pcm)
        return buf.getvalue()

    def test_ga_session_nested_audio_inline_input_and_wav_output(self):
        self.session(FakeLlm([FIRST + SECOND], ["Follow up."]))
        # Default session starts in P3A until GA is explicitly negotiated.
        self.assertNotIn("type", self.created["session"])
        self.send("session.update", session={
            "type": "realtime",
            "output_modalities": ["audio"],
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": 16000}, "turn_detection": None},
                "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "af_sky", "speed": 1.25},
            },
        })
        updated = self.until("session.updated")["session"]
        self.assertEqual(updated["type"], "realtime")
        self.assertEqual(updated["output_modalities"], ["audio"])
        self.assertEqual(updated["audio"]["input"], {"format": {"type": "audio/pcm", "rate": 16000},
                                                     "turn_detection": None})
        self.assertEqual(updated["audio"]["output"], {"format": {"type": "audio/pcm", "rate": 24000},
                                                      "voice": "af_sky", "speed": 1.25})
        self.assertEqual(self.stt.calls[-2], ("config", {"vad": "off", "encoding": "pcm_s16le", "sample_rate": 16000}))

        # Inline GA response.input with per-response audio.output.{voice,speed} override and conversation="none".
        self.send("response.create", response={
            "conversation": "none",
            "output_modalities": ["audio"],
            "instructions": "Speak clearly.",
            "audio": {"output": {"voice": "bf_emma", "speed": 1.5}},
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Hello from TTS.Rocks GA client."}],
            }],
        })
        done = self.until("response.done")
        turn_events = self.log[2:]
        kinds = [e["type"] for e in turn_events]
        collapsed = [k for i, k in enumerate(kinds) if i == 0 or kinds[i - 1] != k]
        self.assertEqual(collapsed, [
            "response.created", "response.output_audio_transcript.delta", "response.output_audio.delta",
            "response.output_audio_transcript.delta", "response.output_audio.delta",
            "response.output_audio_transcript.done", "response.output_audio.done", "response.done"])
        # Zero beta/P3A audio event names emitted in GA mode.
        self.assertFalse(any(k.startswith(("response.audio.", "response.audio_transcript.")) for k in kinds))

        resp_id = turn_events[0]["response"]["id"]
        item_id = done["response"]["output"][0]["id"]
        self.assertEqual(done["response"]["id"], resp_id)
        self.assertEqual(done["response"]["status"], "completed")
        self.assertEqual(done["response"]["output"][0]["content"],
                         [{"type": "output_audio", "transcript": FIRST + SECOND}])
        for ev in turn_events[1:-1]:
            self.assertEqual((ev["response_id"], ev["item_id"], ev["output_index"], ev["content_index"]),
                             (resp_id, item_id, 0, 0))

        # Verify exact inline text reached LLM, voice/speed overrides reached TTS, and conversation="none" kept history empty.
        self.assertEqual(self.llm.calls[0]["messages"], [
            {"role": "system", "content": "Speak clearly."},
            {"role": "user", "content": "Hello from TTS.Rocks GA client."},
        ])
        self.assertEqual(self.tts.voices, ["bf_emma", "bf_emma"])
        self.assertEqual(self.tts.speeds, [1.5, 1.5])
        self.assertEqual(self.history(), [])

        # Collect GA PCM16 deltas into a real WAV and validate headers and byte count.
        pcm = b"".join(base64.b64decode(e["delta"]) for e in turn_events if e["type"] == "response.output_audio.delta")
        expected_pcm = b"\x01\x02" * 240 * (len(FIRST.strip()) + len(SECOND.strip()))
        self.assertEqual(pcm, expected_pcm)
        wav_bytes = self.pcm16_to_wav(pcm)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, rt.TTS_RATE))
            self.assertGreater(wf.getnframes(), 0)
            self.assertEqual(wf.readframes(wf.getnframes()), expected_pcm)

        # Next GA turn without per-response override inherits session voice/speed ("af_sky", 1.25).
        self.send("response.create", response={
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Second."}]}],
        })
        self.until("response.done")
        self.assertEqual(self.tts.voices[-1], "af_sky")
        self.assertEqual(self.tts.speeds[-1], 1.25)

    def test_ga_rejects_unsupported_session_and_response_options_explicitly(self):
        self.session(FakeLlm(["Healthy."]))
        before_config, before_ga = dict(self.s.config), self.s._ga

        bad_sessions = [
            ({"type": "transcription"}, "session.type"),
            ({"tools": [{"type": "function", "name": "f"}]}, "session.tools"),
            ({"tool_choice": "auto"}, "session.tool_choice"),
            ({"model": "other-model"}, "session.model"),
            ({"output_modalities": ["text"]}, "session.output_modalities"),
            ({"output_modalities": ["audio", "video"]}, "session.output_modalities"),
            ({"audio": {"unknown": {}}}, "session.audio.unknown"),
            ({"audio": {"output": {"speed": 0}}}, "session.audio.output.speed"),
            ({"audio": {"output": {"speed": 4.5}}}, "session.audio.output.speed"),
            ({"audio": {"output": {"speed": True}}}, "session.audio.output.speed"),
            ({"audio": {"output": {"speed": "fast"}}}, "session.audio.output.speed"),
            ({"audio": {"output": {"voice": ""}}}, "session.audio.output.voice"),
            ({"audio": {"output": {"format": {"type": "audio/pcmu"}}}}, "session.audio.output.format.type"),
            ({"audio": {"output": {"format": {"type": "audio/pcm", "rate": 16000}}}},
             "session.audio.output.format.rate"),
            ({"audio": {"input": {"noise_reduction": {"type": "near_field"}}}},
             "session.audio.input.noise_reduction"),
            ({"audio": {"input": {"turn_detection": {"type": "semantic_vad"}}}},
             "session.audio.input.turn_detection"),
            ({"audio": {"input": {"format": {"type": "audio/pcm", "rate": 8000}}}},
             "session.audio.input.format.rate"),
            ({"voice": "a", "audio": {"output": {"voice": "b"}}}, "session.audio.output.voice"),
        ]
        for idx, (payload, expected_param) in enumerate(bad_sessions):
            eid = f"bad_sess_{idx}"
            self.send("session.update", session=payload, event_id=eid)
            err = self.until("error")["error"]
            self.assertEqual(err["event_id"], eid, payload)
            self.assertEqual(err["param"], expected_param, payload)
        # None of the rejected updates mutated session config or flipped wire protocol.
        self.assertEqual(self.s.config, before_config)
        self.assertEqual(self.s._ga, before_ga)

        bad_responses = [
            ({"tools": []}, "response.tools"),
            ({"conversation": "bogus"}, "response.conversation"),
            ({"output_modalities": ["text"]}, "response.output_modalities"),
            ({"audio": {"input": {}}}, "response.audio.input"),
            ({"audio": {"output": {"speed": -0.5}}}, "response.audio.output.speed"),
            ({"audio": {"output": {"format": {"type": "audio/pcma"}}}}, "response.audio.output.format.type"),
            ({"input": "not-a-list"}, "response.input"),
            ({"input": [{"type": "item_reference", "id": "item_1"}]}, "response.input[0].type"),
            ({"input": [{"type": "message", "role": "user",
                         "content": [{"type": "input_audio", "audio": "AA=="}]}]},
             "response.input[0].content[0].type"),
            ({"input": []}, None),  # conversation_empty
        ]
        for idx, (payload, expected_param) in enumerate(bad_responses):
            eid = f"bad_resp_{idx}"
            self.send("response.create", response=payload, event_id=eid)
            err = self.until("error")["error"]
            self.assertEqual(err["event_id"], eid, payload)
            if expected_param is not None:
                self.assertEqual(err["param"], expected_param, payload)
            else:
                self.assertEqual(err["code"], "conversation_empty", payload)
        self.assertEqual(self.s._ga, before_ga)

        # Session stays healthy and default P3A voice-to-voice turn still emits P3A event names.
        self.stt.say("Still works")
        done = self.until("response.done")
        self.assertEqual(done["response"]["status"], "completed")
        self.assertEqual(done["response"]["output"][0]["content"][0]["type"], "audio")
        self.assertIn("response.audio.delta", [e["type"] for e in self.log])
        self.assertNotIn("response.output_audio.delta", [e["type"] for e in self.log])
        self.assertEqual(self.tts.speeds, [None])

    def test_ga_complete_cancel_and_barge_in_ordering(self):
        self.session(FakeLlm([FIRST + SECOND, HOLD], ["Recovered."]), FakeTts(hold="second"), wire_protocol="ga")
        self.assertEqual(self.created["session"]["type"], "realtime")

        # 1. Explicit client response.cancel mid-TTS under GA event names.
        self.send("response.create", response={
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Go."}]}],
        })
        delta = self.until("response.output_audio.delta")
        self.assertTrue(self.tts.reading.wait(WAIT))
        self.send("response.cancel", response_id=delta["response_id"])
        done = self.until("response.done")
        self.assertEqual(done["response"]["status"], "cancelled")
        self.assertEqual(done["response"]["status_details"]["reason"], "client_cancelled")
        self.assertEqual(done["response"]["output"][0]["content"],
                         [{"type": "output_audio", "transcript": FIRST}])
        self.assertEqual(self.types()[-3:], [
            "response.output_audio_transcript.done", "response.output_audio.done", "response.done"])
        # Matching IDs across done events and no stale deltas after output_audio.done.
        done_idx = next(i for i, e in enumerate(self.log) if e["type"] == "response.output_audio.done")
        self.assertEqual(self.log[done_idx]["response_id"], delta["response_id"])
        self.assertEqual(self.log[done_idx]["item_id"], delta["item_id"])
        self.assertFalse(any(e["type"] == "response.output_audio.delta" for e in self.log[done_idx + 1:]))

        # 2. Complete turn via conversation.item.create in GA mode emits conversation.item.added + GA audio events.
        self.tts.hold = None
        mark = len(self.log)
        self.send("conversation.item.create", item={
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Next."}],
        })
        added = self.until("conversation.item.added")
        self.assertEqual(added["item"]["role"], "user")
        self.send("response.create")
        done2 = self.until("response.done")
        self.assertEqual(done2["response"]["status"], "completed")
        turn2_types = [e["type"] for e in self.log[mark:]]
        self.assertIn("response.output_audio.delta", turn2_types)
        self.assertIn("response.output_audio.done", turn2_types)
        self.assertNotIn("response.audio.delta", turn2_types)


class RealtimeLanguageLatencyTests(SessionCase):
    STAGE_KEYS = ("commit_to_stt_ms", "stt_to_llm_first_tok_ms", "llm_first_tok_to_clause_ms",
                  "clause_to_tts_ms", "tts_to_wire_ms", "total_first_audio_ms")

    def assert_latency(self, lat, *, vad=False, status="completed"):
        self.assertIsInstance(lat, dict)
        for key in self.STAGE_KEYS:
            self.assertIn(key, lat)
            self.assertIsInstance(lat[key], (int, float), (key, lat))
            self.assertGreaterEqual(lat[key], 0.0, key)
        self.assertAlmostEqual(sum(lat[k] for k in self.STAGE_KEYS[:-1]), lat["total_first_audio_ms"], delta=0.05)
        self.assertEqual(lat["status"], status)
        self.assertIsInstance(lat["language"], str)
        if vad:
            self.assertIn("vad_hold_ms", lat)
            self.assertGreaterEqual(lat["vad_hold_ms"], 0.0)
        else:
            self.assertNotIn("vad_hold_ms", lat)

    def test_language_p3a_forwarding_and_omission(self):
        self.session(FakeLlm([FIRST]))
        self.assertNotIn("language", self.stt.calls[0][1])

        self.send("session.update", session={"input_audio_transcription": {"language": "fr"}})
        updated = self.until("session.updated")["session"]
        self.assertEqual(updated.get("input_audio_transcription"), {"language": "fr"})
        self.assertEqual(self.stt.calls[-2], ("config", {**self.s._stt_config(self.s.config)}))
        self.assertEqual(self.stt.calls[-2][1]["language"], "fr")
        self.assertEqual(self.stt.calls[-1], ("reset", 1))

        self.send("session.update", session={"input_audio_transcription": {"language": "auto"}})
        self.until("session.updated")
        self.assertEqual(self.stt.calls[-2][1]["language"], "auto")

        expected_cleared_cfg = {
            "vad": "silero", "encoding": "pcm_s16le", "sample_rate": 24000,
            "partial_interval_ms": 0, "emit_empty_final": True, "speculative_silence_ms": 96,
            "pre_roll_ms": 224, "overhang_ms": 352, "onset_prob": 0.5, "offset_prob": 0.35,
            "language": "",
        }
        # A session that once named a language explicitly resets STT to default with "language": "".
        for clear in ("", None):
            if clear is None:
                self.send("session.update", session={"input_audio_transcription": {"language": "fr"}})
                self.until("session.updated")
            before_configs = sum(1 for c in self.stt.calls if isinstance(c, tuple) and c[0] == "config")
            self.send("session.update", session={"input_audio_transcription": {"language": clear}})
            updated = self.until("session.updated")["session"]
            after_configs = sum(1 for c in self.stt.calls if isinstance(c, tuple) and c[0] == "config")
            self.assertEqual(after_configs, before_configs + 1)
            self.assertEqual(self.stt.calls[-2], ("config", expected_cleared_cfg))
            self.assertEqual(self.stt.calls[-2][1]["language"], "")
            self.assertNotIn("input_audio_transcription", updated)
        # Subsequent non-language STT reconfigurations still send the explicit reset (no stale retention).
        self.send("session.update", session={"input_audio_sample_rate": 16000})
        self.until("session.updated")
        self.assertEqual(self.stt.calls[-2][1]["language"], "")

    def test_language_ga_nested_forwarding_and_conflict(self):
        self.session(FakeLlm([FIRST]), wire_protocol="ga")
        self.assertNotIn("transcription", self.s._session_payload()["audio"]["input"])
        self.assertNotIn("language", self.s._stt_config(self.s.config))

        self.send("session.update", session={
            "audio": {"input": {"transcription": {"language": "de"}}},
        })
        updated = self.until("session.updated")["session"]
        self.assertEqual(updated["audio"]["input"]["transcription"], {"language": "de"})
        self.assertEqual(self.stt.calls[-2][1]["language"], "de")

        before = dict(self.s.config)
        self.send("session.update", session={
            "input_audio_transcription": {"language": "fr"},
            "audio": {"input": {"transcription": {"language": "es"}}},
        }, event_id="conflict")
        err = self.until("error")["error"]
        self.assertEqual(err["type"], "invalid_request_error")
        self.assertEqual(err["param"], "session.audio.input.transcription")
        self.assertEqual(err["event_id"], "conflict")
        self.assertEqual(self.s.config, before)

    def test_language_invalid_rejected_cleanly(self):
        self.session(FakeLlm([FIRST]))
        before_config, before_calls = dict(self.s.config), list(self.stt.calls)
        bad_values = [123, True, ["fr"], {"code": "fr"}, "fr\x00", "en\n", " fr", "french", "x" * 64, "auto1"]
        idx = 0
        for value in bad_values:
            shapes = [
                ({"input_audio_transcription": {"language": value}}, "session.input_audio_transcription.language"),
                ({"audio": {"input": {"transcription": {"language": value}}}},
                 "session.audio.input.transcription.language"),
            ]
            for payload, param in shapes:
                eid = f"bad_lang_{idx}"
                idx += 1
                self.send("session.update", session=payload, event_id=eid)
                err = self.until("error")["error"]
                self.assertEqual(err["type"], "invalid_request_error", value)
                self.assertEqual(err["code"], "invalid_value", value)
                self.assertEqual(err["param"], param)
                self.assertEqual(err["event_id"], eid)

        for payload in ({"input_audio_transcription": "fr"},
                        {"audio": {"input": {"transcription": ["fr"]}}}):
            self.send("session.update", session=payload, event_id=f"bad_shape_{idx}")
            err = self.until("error")["error"]
            self.assertEqual(err["type"], "invalid_request_error")
            self.assertEqual(err["event_id"], f"bad_shape_{idx}")
            idx += 1
        self.assertEqual(self.s.config, before_config)
        self.assertEqual(self.stt.calls, before_calls)

    def test_turn_latency_default_off_and_opt_in(self):
        self.session(FakeLlm([FIRST], [FIRST]))
        with unittest.mock.patch.dict(os.environ):
            os.environ.pop("B70_REALTIME_LATENCY_EVENTS", None)
            self.manual()
            self.stt.on_commit = "What is up?"
            self.commit()
            self.send("response.create")
            self.until("response.done")
        self.assertNotIn("arcane.latency", [e["type"] for e in self.log])
        self.assert_latency(self.s.last_turn_latency, vad=False)
        self.assertEqual(self.s.stats()["last_turn_latency"], self.s.last_turn_latency)

        with unittest.mock.patch.dict(os.environ, {"B70_REALTIME_LATENCY_EVENTS": "1"}):
            self.send("session.update", session={"input_audio_transcription": {"language": "fr"}})
            self.until("session.updated")
            self.stt.on_commit = "Bonjour le monde"
            self.commit()
            self.send("response.create")
            self.until("response.done")

        lat_events = [i for i, e in enumerate(self.log) if e["type"] == "arcane.latency"]
        self.assertEqual(len(lat_events), 1)
        done_indices = [i for i, e in enumerate(self.log) if e["type"] == "response.done"]
        self.assertEqual(len(done_indices), 2)
        self.assertGreater(lat_events[0], done_indices[0])
        self.assertLess(lat_events[0], done_indices[1])
        self.assertEqual(self.log[lat_events[0]]["latency"], self.s.last_turn_latency)
        self.assert_latency(self.s.last_turn_latency, vad=False)
        self.assertEqual(self.s.last_turn_latency["language"], "fr")

    def test_turn_latency_vad_includes_vad_hold_ms(self):
        self.session(FakeLlm(["こんにちは、元気です。"]))
        self.send("session.update", session={"input_audio_transcription": {"language": "ja"}})
        self.until("session.updated")
        with unittest.mock.patch.dict(os.environ, {"B70_REALTIME_LATENCY_EVENTS": "1"}):
            self.stt.say("こんにちは", 320, 1280)
            self.until("response.done")
        self.assert_latency(self.s.last_turn_latency, vad=True)
        self.assertEqual(self.s.last_turn_latency["language"], "ja")
        self.assertIn("arcane.latency", [e["type"] for e in self.log])

    def test_language_haw_and_yue_accepted(self):
        for value, expected in (("haw", "haw"), ("yue", "yue"), ("HAW", "haw"), ("YUE", "yue"), ("", ""), (None, "")):
            self.assertEqual(rt.RealtimeSession._validate_language(value, "p"), expected)
        self.session(FakeLlm([FIRST]))
        self.assertNotIn("language", self.s._stt_config(self.s.config))  # untouched session omits it
        self.send("session.update", session={"input_audio_transcription": {"language": "haw"}})
        self.until("session.updated")
        self.assertEqual(self.stt.calls[-2][1]["language"], "haw")
        self.send("session.update", session={"audio": {"input": {"transcription": {"language": "yue"}}}})
        updated = self.until("session.updated")["session"]
        self.assertEqual(updated["audio"]["input"]["transcription"], {"language": "yue"})
        self.assertEqual(self.stt.calls[-2][1]["language"], "yue")

    def test_monolingual_ready_rejects_non_english_synchronously(self):
        self.session(FakeLlm([FIRST]))
        self.stt.on_event({"type": "ready", "multilingual": False})
        self.assertIs(self.s._stt_multilingual, False)
        cases = [
            ({"input_audio_transcription": {"language": "fr"}}, "session.input_audio_transcription.language"),
            ({"audio": {"input": {"transcription": {"language": "yue"}}}},
             "session.audio.input.transcription.language"),
            ({"input_audio_transcription": {"language": "auto"}}, "session.input_audio_transcription.language"),
        ]
        for i, (payload, param) in enumerate(cases):
            before_config = dict(self.s.config)
            before_calls = list(self.stt.calls)
            mark = len(self.log)
            self.send("session.update", session=payload, event_id=f"mono_{i}")
            err = self.until("error")["error"]
            self.assertEqual((err["type"], err["code"], err["param"], err["event_id"]),
                             ("invalid_request_error", "invalid_value", param, f"mono_{i}"))
            self.assertEqual(self.s.config, before_config)
            self.assertEqual(self.stt.calls, before_calls)
            self.assertNotIn("session.updated", [e["type"] for e in self.log[mark:]])

        for ok_lang in ("en", "english"):
            self.send("session.update", session={"input_audio_transcription": {"language": ok_lang}})
            self.until("session.updated")
            self.assertEqual(self.stt.calls[-2][1]["language"], ok_lang)

        # Unknown multilingual capability (ready without the field) keeps the permissive path.
        self.stt.on_event({"type": "ready", "sample_rate": 16000})
        self.assertIsNone(self.s._stt_multilingual)
        self.send("session.update", session={"input_audio_transcription": {"language": "fr"}})
        self.until("session.updated")

    def test_async_stt_config_error_rolls_back_config(self):
        self.session(FakeLlm([FIRST]))
        before = dict(self.s.config)
        self.stt.auto_ack = False
        self.send("session.update", session={"input_audio_transcription": {"language": "haw"}})
        updated = self.until("session.updated")["session"]
        self.assertEqual(updated.get("input_audio_transcription"), {"language": "haw"})
        self.assertTrue(self.s._stt_language_sent)

        self.stt.on_event({"type": "error",
                           "message": "unknown language: use 'auto', a supported ISO 639 code or an English language name"})
        err = self.until("error")["error"]
        self.assertIn("unknown language", err["message"])
        self.assertEqual(self.s.config, before)
        self.assertFalse(self.s._stt_language_sent)
        with self.s._lock:
            seq = self.s._reset_pending
        self.assertIsNotNone(seq)
        self.stt.ack(seq)
        self.sync()
        self.assertIsNone(self.s._reset_pending)

        # A transcribe error is not a config error and leaves config alone.
        self.stt.on_event({"type": "error", "message": "transcribe failed: unrelated"})
        self.until("error")
        self.assertEqual(self.s.config, before)

    def test_overlapping_stt_config_reject_first_keeps_fr(self):
        self.session(FakeLlm([FIRST]))
        self.stt.auto_ack = False
        self.send("session.update", session={"input_audio_transcription": {"language": "yue"}})
        self.until("session.updated")
        self.send("session.update", session={"input_audio_transcription": {"language": "fr"}})
        self.until("session.updated")
        resets = [c[1] for c in self.stt.calls if isinstance(c, tuple) and c[0] == "reset"]
        self.assertEqual(len(resets), 2)
        seq1, seq2 = resets
        with self.s._lock:
            self.assertEqual(len(self.s._pending_stt_configs), 2)

        self.stt.on_event({"type": "error", "code": "invalid_language", "message": "unknown language: yue"})
        self.until("error")
        self.assertEqual(self.s.config.get("input_audio_transcription"), {"language": "fr"})
        self.assertTrue(self.s._stt_language_sent)

        self.stt.ack(seq1)
        self.sync()
        self.stt.ack(seq2)
        self.sync()
        with self.s._lock:
            self.assertEqual(self.s.config.get("input_audio_transcription"), {"language": "fr"})
            self.assertTrue(self.s._stt_language_sent)
            self.assertEqual(len(self.s._pending_stt_configs), 0)
            self.assertIsNone(self.s._reset_pending)

    def test_stt_configure_sync_raise_rolls_back_stt_keys_only(self):
        self.session(FakeLlm([FIRST]), instructions="orig")
        self.send("session.update", session={"input_audio_transcription": {"language": "en"}})
        self.until("session.updated")
        self.assertTrue(self.s._stt_language_sent)
        before = dict(self.s.config)
        self.stt.auto_ack = False

        def fail_configure(**config):
            raise RuntimeError("sync config reject")

        self.stt.configure = fail_configure
        mark = len(self.log)
        self.send("session.update", session={
            "instructions": "new instructions",
            "input_audio_transcription": {"language": "yue"},
        })
        err = self.until("error")["error"]
        self.assertEqual(err["code"], "stt_unavailable")
        with self.assertRaises(ws.WsClosed):
            self.until("never")

        self.assertEqual(self.s.config.get("input_audio_transcription"), {"language": "en"})
        self.assertEqual(self.s.config["turn_detection"], before["turn_detection"])
        self.assertTrue(self.s._stt_language_sent)
        self.assertEqual(self.s.config["instructions"], "new instructions")  # only STT keys revert
        self.assertEqual(len(self.s._pending_stt_configs), 0)
        self.assertNotIn("session.updated", [e["type"] for e in self.log[mark:]])

    def test_stt_configure_inline_reject_no_session_updated(self):
        self.session(FakeLlm([FIRST]))
        before = dict(self.s.config)
        self.assertFalse(self.s._stt_language_sent)
        orig_configure = self.stt.configure

        def reject_inline(**config):
            orig_configure(**config)
            self.stt.on_event({"type": "error", "code": "invalid_language",
                               "message": "unknown language: yue"})

        self.stt.configure = reject_inline
        mark = len(self.log)
        self.send("session.update", session={"input_audio_transcription": {"language": "yue"}})
        err = self.until("error")["error"]
        self.assertIn("unknown language", err["message"])
        self.sync()

        new_types = [e["type"] for e in self.log[mark:]]
        self.assertIn("error", new_types)
        self.assertNotIn("session.updated", new_types)
        self.assertEqual(self.s.config, before)
        self.assertFalse(self.s._stt_language_sent)
        self.assertEqual(len(self.s._pending_stt_configs), 0)
        self.assertIsNone(self.s._reset_pending)  # reset still ran and was auto-acked
        self.assertNotEqual(self.s.state, "CLOSED")

    def test_stt_config_reject_preserves_newer_instructions(self):
        self.session(FakeLlm([FIRST]), instructions="orig")
        self.stt.auto_ack = False
        self.send("session.update", session={"input_audio_transcription": {"language": "yue"}})
        self.until("session.updated")
        resets = [c[1] for c in self.stt.calls if isinstance(c, tuple) and c[0] == "reset"]
        self.assertEqual(len(resets), 1)
        seq = resets[0]

        self.send("session.update", session={"instructions": "keep me", "voice": "af_bella"})
        updated = self.until("session.updated")["session"]
        self.assertEqual(updated["instructions"], "keep me")

        self.stt.on_event({"type": "error", "code": "config_rejected", "message": "config rejected: language"})
        self.until("error")
        with self.s._lock:
            self.assertEqual(self.s.config["instructions"], "keep me")
            self.assertEqual(self.s.config["voice"], "af_bella")
            self.assertNotIn("input_audio_transcription", self.s.config)
            self.assertFalse(self.s._stt_language_sent)
            self.assertEqual(len(self.s._pending_stt_configs), 0)

        self.stt.ack(seq)
        self.sync()
        self.assertIsNone(self.s._reset_pending)
        self.assertEqual(self.s.config["instructions"], "keep me")

    def test_cancelled_queued_audio_never_sets_first_audio_latency(self):
        self.session(FakeLlm(["word " * 40]), client=False)
        parser = server_parser()
        while json.loads(self.read_exactly(parser)[1])["type"] != "session.created":
            pass
        blocker_taken = threading.Event()
        release_writer = threading.Event()
        orig_sock = self.s.ws._sock

        class _HoldSendSock:
            # Block the writer thread inside socket.send() OUTSIDE ws._cond (never inside
            # on_dequeue, which runs under ws._cond and must not block) so audio deltas can
            # be queued and cancelled without deadlocking on _cond.
            def send(self, data):
                if not blocker_taken.is_set():
                    blocker_taken.set()
                    release_writer.wait(WAIT)
                return orig_sock.send(data)

            def __getattr__(self, name):
                return getattr(orig_sock, name)

        self.s.ws._sock = _HoldSendSock()
        try:
            self.s.ws.send("hold")
            wait_for(blocker_taken)

            self.stt.say("Go")
            with self.s.ws._cond:
                ready = self.s.ws._cond.wait_for(
                    lambda: sum(1 for item in self.s.ws._out if item.tag and item.tag.startswith("audio:")) >= 1,
                    timeout=WAIT)
                self.assertTrue(ready, "audio deltas never reached the socket queue")

            with self.s._section():
                turn = self.s._turn
                self.assertIsNotNone(turn)
                self.assertIsNone(turn.t_first_audio_delta)
                self.s._end_turn(turn, "cancelled")

            self.assertIsNone(turn.t_first_audio_delta)
            self.assertEqual(turn.delivered, 0)
            self.assertEqual(self.s.last_turn_latency["status"], "cancelled")
            self.assertIsNone(self.s.last_turn_latency["total_first_audio_ms"])
            self.assertIsNone(self.s.last_turn_latency["tts_to_wire_ms"])
            self.assertFalse([i for i in self.s.ws._out if i.tag == turn.tag])
        finally:
            release_writer.set()
            self.s.ws._sock = orig_sock

        self.raw.close()
        self.s.close()
        self.runner.join(WAIT)
        self.s.ws._writer.join(WAIT)
        self.assertIsNone(turn.t_first_audio_delta)
        self.assertEqual(turn.delivered, 0)

    def test_pending_audio_metadata_bounded_over_600_manual_transcripts(self):
        self.session(FakeLlm([FIRST]))
        self.manual()
        for i in range(600):
            self.commit()
            self.stt.on_event({"type": "final", "text": f"utterance {i}", "t1_ms": i * 1000})
            self.until("conversation.item.input_audio_transcription.completed")

        with self.s._lock:
            self.assertLessEqual(len(self.s.items), rt._MAX_ITEMS)
            self.assertLessEqual(len(self.s._pending_audio_items), rt._MAX_ITEMS)
            live_ids = {item.id for item in self.s.items}
            self.assertTrue(all(item.id in live_ids for item in self.s._pending_audio_items))
            self.assertEqual(self.s._pending_audio_items[-1].text, "utterance 599")
            self.assertIsNone(self.s._reset_pending)

    def test_timing_invalidated_by_discard_empty_change_and_text_only(self):
        self.session(FakeLlm([FIRST], [FIRST], [FIRST], [FIRST], [FIRST]))
        self.manual()
        self.commit()
        self.send("response.create")
        self.sync()
        self.stt.on_event({"type": "final", "text": "Bonjour", "t1_ms": 200, "language": "fr"})
        self.until("response.done")
        self.assert_latency(self.s.last_turn_latency)
        self.assertEqual(self.s.last_turn_latency["language"], "fr")

        # 1. Text-only turn never inherits audio timing or the sticky "fr".
        self.send("conversation.item.create", item={
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Text only"}]})
        self.send("response.create")
        self.until("response.done")
        self.assertEqual(self.s.last_turn_latency["language"], "")
        self.assertIsNone(self.s.last_turn_latency["commit_to_stt_ms"])
        self.assertNotIn("vad_hold_ms", self.s.last_turn_latency)

        # 2. Discarded audio invalidates pending timing.
        self.commit()
        self.send("input_audio_buffer.clear")
        self.until("input_audio_buffer.cleared")
        self.send("response.create")
        self.until("response.done")
        self.assertEqual(self.s.last_turn_latency["language"], "")
        self.assertIsNone(self.s.last_turn_latency["commit_to_stt_ms"])

        # 3. Empty/suppressed transcript invalidates pending timing.
        self.commit()
        self.sync()
        self.stt.on_event({"type": "final", "text": "", "t1_ms": 400, "language": "fr"})
        self.until("conversation.item.input_audio_transcription.completed")
        self.send("response.create")
        self.until("response.done")
        self.assertEqual(self.s.last_turn_latency["language"], "")
        self.assertIsNone(self.s.last_turn_latency["commit_to_stt_ms"])

        # 4. Language change clears an already-transcribed but not-yet-answered audio item's timing/language.
        self.commit()
        self.sync()
        self.stt.on_event({"type": "final", "text": "Salut", "t1_ms": 500, "language": "fr"})
        self.until("conversation.item.input_audio_transcription.completed")
        self.sync()
        with self.s._lock:
            self.assertEqual(len(self.s._pending_audio_items), 1)
        self.send("session.update", session={"input_audio_transcription": {"language": "de"}})
        self.until("session.updated")
        with self.s._lock:
            self.assertEqual(self.s._pending_audio_items, [])
        self.send("response.create")
        self.until("response.done")
        self.assertEqual(self.s.last_turn_latency["language"], "")
        self.assertIsNone(self.s.last_turn_latency["commit_to_stt_ms"])
        self.assertEqual(len(self.llm.calls), 5)

    def test_back_to_back_utterances_interrupt_false_keep_independent_timing(self):
        self.session(FakeLlm(["First reply here. "], ["Second reply here. "]))
        self.send("session.update", session={"turn_detection": {"interrupt_response": False}})
        self.until("session.updated")
        entered, gate = threading.Event(), threading.Event()

        def before_tx(_cancel):
            before_tx.count += 1
            if before_tx.count == 1:
                entered.set()
                gate.wait(WAIT)
        before_tx.count = 0
        self.llm.before_tx = before_tx

        turns = []
        orig_start = self.s._start_turn

        def record_start(spec=None):
            orig_start(spec)
            if self.s._turn is not None:
                turns.append(self.s._turn)

        try:
            with unittest.mock.patch.dict(os.environ, {"B70_REALTIME_LATENCY_EVENTS": "1"}), \
                    unittest.mock.patch.object(self.s, "_start_turn", side_effect=record_start):
                self.stt.vad("speech_start", 0)
                self.stt.vad("speech_end", 500)
                self.stt.on_event({"type": "final", "text": "Un", "t1_ms": 500, "language": "fr"})
                self.assertTrue(entered.wait(WAIT))
                self.until("response.created")
                self.stt.vad("speech_start", 900)
                self.stt.vad("speech_end", 1500)
                self.stt.on_event({"type": "final", "text": "Zwei", "t1_ms": 1500, "language": "de"})
                self.sync()
                self.assertEqual(len(turns), 1)  # turn 2 waits for turn 1
                gate.set()
                self.assertEqual(self.until("response.done")["response"]["status"], "completed")
                self.assertEqual(self.until("response.done")["response"]["status"], "completed")
        finally:
            gate.set()

        self.assertEqual(len(turns), 2)
        self.assertLess(turns[0].t_commit, turns[1].t_commit)
        self.assertLessEqual(turns[0].t_stt_done, turns[1].t_stt_done)
        self.assertEqual((turns[0].language, turns[1].language), ("fr", "de"))
        self.assertEqual(turns[0].vad_hold_ms, 352.0)
        self.assertEqual(turns[1].vad_hold_ms, 352.0)
        lats = [e["latency"] for e in self.log if e["type"] == "arcane.latency"]
        self.assertEqual([l["language"] for l in lats], ["fr", "de"])
        for lat in lats:
            self.assert_latency(lat, vad=True)

    def test_cancelled_or_failed_turn_without_audio_reports_none_and_status(self):
        with unittest.mock.patch.dict(os.environ, {"B70_REALTIME_LATENCY_EVENTS": "1"}):
            self.session(FakeLlm([HOLD], [RuntimeError("tts llm boom")]))
            self.stt.say("Go")
            self.assertTrue(self.llm.holding.wait(WAIT))
            self.send("response.cancel")
            self.assertEqual(self.until("response.done")["response"]["status"], "cancelled")
            lat = self.s.last_turn_latency
            self.assertEqual(lat["status"], "cancelled")
            self.assertIsNone(lat["total_first_audio_ms"])
            self.assertIsNone(lat["tts_to_wire_ms"])
            self.assertIsNone(lat["clause_to_tts_ms"])
            lat_events = [e["latency"] for e in self.log if e["type"] == "arcane.latency"]
            self.assertEqual(lat_events[-1], lat)

            self.stt.say("Again", 2000, 3000)
            self.assertEqual(self.until("response.done")["response"]["status"], "failed")
            lat2 = self.s.last_turn_latency
            self.assertEqual(lat2["status"], "failed")
            self.assertIsNone(lat2["total_first_audio_ms"])
            lat_events = [e["latency"] for e in self.log if e["type"] == "arcane.latency"]
            self.assertEqual(len(lat_events), 2)
            self.assertEqual(lat_events[-1], lat2)


class ShutdownTests(SessionCase):
    def test_stop_event_in_mid_response(self):
        stop = ws.StopEvent()
        self.session(FakeLlm([FIRST + SECOND, HOLD]), FakeTts(hold="second"), {"stop_event": stop})
        self.stt.say("Go")
        self.assertTrue(self.tts.reading.wait(WAIT) and self.llm.holding.wait(WAIT))
        stop.set()
        self.runner.join(WAIT)
        self.check_closed()
        self.assertEqual((self.llm.x, self.stt.calls[-1]), ([41], "cancel"))
        with self.assertRaises(ws.WsClosed) as caught:
            self.until("never")
        self.assertEqual(caught.exception.code, 1001)

    def test_client_vanishes_in_mid_response(self):
        self.session(FakeLlm([FIRST, HOLD]), client=False)
        read_event(self.raw, server_parser())  # session.created, so the STT stream is up
        self.stt.say("Go")
        self.assertTrue(self.llm.holding.wait(WAIT))
        self.raw.close()
        self.runner.join(WAIT)
        self.check_closed()
        self.assertEqual(self.llm.active, 0)

    def test_lost_and_unavailable_stt_close_the_session(self):
        self.session()
        self.stt.on_event({"type": "closed", "message": "gone"})
        self.assertEqual(self.until("error")["error"]["code"], "stt_unavailable")
        with self.assertRaises(ws.WsClosed) as caught:
            self.client.recv(WAIT)
        self.assertEqual(caught.exception.code, 1011)
        server, client = self.ws_pair()

        def refuse(_on_event):
            raise ConnectionRefusedError("no voice server")
        rt.RealtimeSession(server, stt_factory=refuse, llm=None, tts=None).run()
        self.assertEqual(json.loads(client.recv(WAIT))["error"]["code"], "stt_unavailable")

    def test_close_while_stt_connects_closes_the_late_recognizer(self):
        server, client = self.ws_pair()
        connecting, connected, made = threading.Event(), threading.Event(), []

        def slow_factory(on_event):
            connecting.set()
            wait_for(connected)
            made.append(FakeStt(on_event))
            return made[0]
        session = rt.RealtimeSession(server, stt_factory=slow_factory, llm=None, tts=None)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            running = pool.submit(session.run)
            self.assertTrue(connecting.wait(WAIT))
            reading = pool.submit(client.recv, WAIT)
            session.close()
            self.assertIsInstance(reading.exception(WAIT), ws.WsClosed)
            connected.set()
            running.result(WAIT)
        self.assertTrue(made[0].closed)
        self.assertEqual((made[0].calls, session._stt), ([], None))

    def test_no_recognizer_is_opened_when_already_stopped(self):
        stop, factory = ws.StopEvent(), unittest.mock.Mock()
        stop.set()
        server, _ = self.raw_pair(stop_event=stop)
        session = rt.RealtimeSession(server, stt_factory=factory, llm=None, tts=None)
        session.run()
        factory.assert_not_called()
        self.assertEqual(session.state, "CLOSED")

    def test_silent_client_is_pinged_then_dropped(self):
        self.session(client=False, idle_s=0.02)
        parser = server_parser()
        kinds = []
        while (event := read_event(self.raw, parser)) is not None:
            kinds.append(event[0])
        self.assertEqual((kinds[0], kinds[-1], set(kinds[1:-1])), (ws.TEXT, ws.CLOSE, {ws.PING}))


class AdapterTests(ThreadCheckedCase):
    """serve_realtime and the default adapters, against servers that enforce the arcane-voice contract."""

    def voice_server(self, token=None):
        self.configs, self.speech, self.audio = [], [], bytearray()
        self.speech_held, self.speech_dropped = threading.Event(), threading.Event()

        def authorized(handler):
            return token is None or handler.headers.get("Authorization") == f"Bearer {token}"

        def stream(handler):
            self.assertEqual(handler.path, "/v1/audio/transcriptions/stream")
            conn = ws.ws_upgrade(handler, authorize=lambda given: token is None or given == token)
            if conn is None:
                return
            with contextlib.suppress(ws.WsClosed), conn:
                reply = lambda **event: conn.send(json.dumps(event))
                reply(type="ready", sample_rate=16000, encoding="pcm_s16le", vad="silero")
                while True:
                    message = conn.recv(WAIT)
                    if isinstance(message, bytes):
                        self.assertLessEqual(len(message), 128 * 1024)
                        self.assertEqual(len(message) % 2, 0)
                        self.audio += message
                        continue
                    event = json.loads(message)
                    if event["type"] == "config":
                        self.assertIn(event["vad"], ("silero", "off"))
                        self.assertIn(event["sample_rate"], (16000, 24000))
                        self.configs.append(event)
                    elif event["type"] == "reset":
                        self.assertIs(type(event["seq"]), int)
                        reply(type="reset_ack", seq=event["seq"])
                    elif event["type"] == "commit":
                        reply(type="final", text="Tell me", rev=1, t0_ms=0, t1_ms=100, reason="commit")

        def speak(handler):
            body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
            self.assertTrue(authorized(handler))
            self.assertEqual(handler.path, "/v1/audio/speech")
            self.speech.append(body)
            if "second" in body["input"]:
                self.speech_held.set()
                handler.connection.settimeout(WAIT)
                if handler.connection.recv(1) == b"":
                    self.speech_dropped.set()
                handler.close_connection = True
                return
            pcm = b"\x01\x00" * 2400
            handler.send_response(200)
            handler.send_header("Content-Type", "application/octet-stream")
            handler.send_header("X-Arcane-Audio-Sample-Rate", "24000")
            handler.send_header("X-Arcane-Audio-Channels", "1")
            handler.send_header("X-Arcane-Audio-Sample-Format", "s16le")
            handler.send_header("Content-Length", str(len(pcm)))
            handler.end_headers()
            handler.wfile.write(pcm)
        return self.http_server(stream, speak)

    def realtime_client(self, llm, voice, query="", **options):
        host = self.http_server(
            lambda handler: rt.serve_realtime(handler, llm=llm, voice_url=f"http://{voice}", **options))
        client = ws.ws_connect(f"ws://{host}/v1/realtime{query}", protocols=("realtime", "openai-insecure-api-key.k"))
        self.addCleanup(client.close)
        self.assertEqual(client.protocol, "realtime")
        return client

    def drive(self, client, stop_at):
        """One manual turn, up to the first event of type stop_at."""
        for event in ({"type": "session.update", "session": {"turn_detection": None}},
                      {"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x07\x00" * 100000).decode()},
                      {"type": "input_audio_buffer.commit"}, {"type": "response.create"}):
            client.send(json.dumps(event))
        return self.until(client, stop_at)

    def until(self, client, kind):
        while True:
            event = json.loads(client.recv(WAIT))
            self.assertNotEqual(event["type"], "error", event)
            if event["type"] == kind:
                return event

    def llm_server(self, hold=False):
        self.requests, self.llm_dropped = [], threading.Event()

        def generate(handler):
            self.requests.append(json.loads(handler.rfile.read(int(handler.headers["Content-Length"]))))
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Connection", "close")
            handler.end_headers()
            for delta in ({"role": "assistant"}, {"reasoning_content": "hmm"}, {"content": FIRST}):
                handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode() + b"\n\n")
            if hold:
                handler.connection.settimeout(WAIT)
                if handler.connection.recv(1) == b"":
                    self.llm_dropped.set()
                return
            handler.wfile.write(b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')
        return self.http_server(on_post=generate)

    def test_full_stack_turn(self):
        voice, llm = self.voice_server(token="v0ice"), self.llm_server()
        client = self.realtime_client(rt.HttpLlm(f"http://{llm}", "main"), voice, voice_token="v0ice",
                                      authorize=lambda token: token == "k")
        done = self.drive(client, "response.done")
        self.assertEqual(done["response"]["output"][0]["content"][0]["transcript"], FIRST)
        self.assertEqual(bytes(self.audio), b"\x07\x00" * 100000)  # split into frames that the server accepts
        self.assertEqual([c["vad"] for c in self.configs], ["silero", "off"])
        self.assertEqual(self.speech, [{"input": FIRST.strip(), "voice": "af_heart", "response_format": "pcm",
                                        "stream": False}])
        request = self.requests[0]
        self.assertEqual((request["temperature"], request["model"], request["stream"]), (0, "main", True))
        self.assertEqual(request["messages"], [{"role": "user", "content": "Tell me"}])

    def test_ga_query_param_full_stack_turn_and_bad_protocol_rejected(self):
        voice, llm = self.voice_server(token="v0ice"), self.llm_server()
        for q in ("?protocol=ga", "?wire=ga"):
            with self.subTest(query=q):
                self.speech.clear()
                self.requests.clear()
                client = self.realtime_client(rt.HttpLlm(f"http://{llm}", "main"), voice, query=q,
                                              voice_token="v0ice", authorize=lambda token: token == "k")
                created = self.until(client, "session.created")
                self.assertEqual(created["session"]["type"], "realtime")
                client.send(json.dumps({
                    "type": "response.create",
                    "response": {
                        "conversation": "none",
                        "audio": {"output": {"voice": "bf_emma", "speed": 1.2}},
                        "input": [{"type": "message", "role": "user",
                                   "content": [{"type": "input_text", "text": "Say hello"}]}],
                    },
                }))
                events = []
                while True:
                    ev = json.loads(client.recv(WAIT))
                    self.assertNotEqual(ev["type"], "error", ev)
                    events.append(ev)
                    if ev["type"] == "response.done":
                        break
                kinds = [e["type"] for e in events]
                self.assertIn("response.output_audio.delta", kinds)
                self.assertIn("response.output_audio.done", kinds)
                self.assertNotIn("response.audio.delta", kinds)
                pcm = b"".join(base64.b64decode(e["delta"]) for e in events
                               if e["type"] == "response.output_audio.delta")
                self.assertEqual(pcm, b"\x01\x00" * 2400)
                self.assertEqual(self.speech, [{"input": FIRST.strip(), "voice": "bf_emma", "response_format": "pcm",
                                                "stream": False, "speed": 1.2}])
                self.assertEqual(self.requests[0]["messages"], [{"role": "user", "content": "Say hello"}])
                client.close()

        host = self.http_server(lambda handler: rt.serve_realtime(handler, llm=rt.HttpLlm(f"http://{llm}", "main"),
                                                                  voice_url=f"http://{voice}", voice_token="v0ice"))
        with self.assertRaises(ws.HandshakeError) as caught:
            ws.ws_connect(f"ws://{host}/v1/realtime?protocol=bogus", protocols=("realtime",))
        self.assertEqual(caught.exception.status, 400)

    def test_streaming_tts_delivers_first_chunk_before_rest_and_cancels_cleanly(self):
        first_chunk, second_chunk = b"\x01\x00" * 1200, b"\x02\x00" * 1200
        two_sentences = "First.Second."
        release_second, aborted, calls = threading.Event(), threading.Event(), []

        def stream(handler):
            conn = ws.ws_upgrade(handler)
            if conn is None:
                return
            with contextlib.suppress(ws.WsClosed), conn:
                conn.send(json.dumps({"type": "ready", "sample_rate": 16000, "encoding": "pcm_s16le", "vad": "silero"}))
                while True:
                    msg = conn.recv(WAIT)
                    if isinstance(msg, str):
                        ev = json.loads(msg)
                        if ev["type"] == "reset":
                            conn.send(json.dumps({"type": "reset_ack", "seq": ev["seq"]}))
                        elif ev["type"] == "commit":
                            conn.send(json.dumps({"type": "final", "text": "Tell me", "rev": 1,
                                                  "t0_ms": 0, "t1_ms": 100, "reason": "commit"}))

        def speak(handler):
            body = json.loads(handler.rfile.read(int(handler.headers["Content-Length"])))
            self.assertTrue(body["stream"])
            calls.append(1)
            handler.send_response(200)
            handler.send_header("Content-Type", "application/octet-stream")
            handler.send_header("X-Arcane-Audio-Sample-Rate", "24000")
            handler.send_header("X-Arcane-Audio-Channels", "1")
            handler.send_header("X-Arcane-Audio-Sample-Format", "s16le")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            handler.wfile.write(f"{len(first_chunk):x}\r\n".encode() + first_chunk + b"\r\n")
            handler.wfile.flush()
            if len(calls) >= 2:
                handler.connection.settimeout(WAIT)
                if handler.connection.recv(1) == b"":
                    aborted.set()
                handler.close_connection = True
                return
            if not release_second.wait(WAIT):
                handler.close_connection = True
                return
            handler.wfile.write(f"{len(second_chunk):x}\r\n".encode() + second_chunk + b"\r\n0\r\n\r\n")
            handler.wfile.flush()

        def generate(handler):
            handler.rfile.read(int(handler.headers["Content-Length"]))
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": two_sentences}}]}).encode()
                                + b"\n\n")
            handler.wfile.write(b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')

        voice, llm = self.http_server(stream, speak), self.http_server(on_post=generate)
        client = self.realtime_client(rt.HttpLlm(f"http://{llm}", "main"), voice)
        delta = self.drive(client, "response.audio.delta")
        self.assertEqual(base64.b64decode(delta["delta"]), first_chunk)
        release_second.set()
        done = self.until(client, "response.done")
        self.assertEqual(done["response"]["status"], "completed")
        self.assertEqual(done["response"]["output"][0]["content"][0]["transcript"], two_sentences)

        # Mid-stream cancel aborts the chunked HTTP response and emits zero stale deltas.
        client.send(json.dumps({"type": "input_audio_buffer.append",
                                "audio": base64.b64encode(b"\x07\x00" * 1000).decode()}))
        client.send(json.dumps({"type": "input_audio_buffer.commit"}))
        client.send(json.dumps({"type": "response.create"}))
        d2 = self.until(client, "response.audio.delta")
        rid = d2["response_id"]
        client.send(json.dumps({"type": "response.cancel", "response_id": rid}))
        done2 = self.until(client, "response.done")
        self.assertEqual(done2["response"]["status"], "cancelled")
        self.assertTrue(aborted.wait(WAIT))
        client.send(json.dumps({"type": "input_audio_buffer.clear"}))
        cleared = self.until(client, "input_audio_buffer.cleared")
        self.assertEqual(cleared["type"], "input_audio_buffer.cleared")

    def test_cancel_shuts_the_llm_socket(self):
        voice, llm = self.voice_server(), self.llm_server(hold=True)
        client = self.realtime_client(rt.HttpLlm(f"http://{llm}"), voice)
        self.drive(client, "response.audio.delta")
        client.send(json.dumps({"type": "response.cancel"}))
        self.assertEqual(self.until(client, "response.done")["response"]["status"], "cancelled")
        self.assertTrue(self.llm_dropped.wait(WAIT))

    def test_cancel_shuts_the_tts_socket_and_the_lease_is_per_turn(self):
        voice, leases = self.voice_server(), []

        class Engine:
            def send_cancel(self, timeout, tx_id):
                leases.append(("X", tx_id))

        @contextlib.contextmanager
        def lease(cancel_event):
            leases.append("acquire")
            try:
                yield Engine()
            finally:
                leases.append("release")

        def generate(engine, messages, *, on_text, on_tx_id, cancel_event, sampling, max_tokens):
            on_tx_id(7)
            on_text(FIRST + SECOND)
            if len(messages) == 1:
                cancel_event.wait(WAIT)
        client = self.realtime_client(rt.LeasedLlm(lease, generate), voice)
        self.until(client, "session.created")
        self.assertEqual(leases, [])  # an idle session holds no slot
        self.drive(client, "response.audio.delta")
        self.assertTrue(self.speech_held.wait(WAIT))
        client.send(json.dumps({"type": "response.cancel"}))
        self.assertEqual(self.until(client, "response.done")["response"]["status"], "cancelled")
        self.assertTrue(self.speech_dropped.wait(WAIT))
        client.close()
        self.doCleanups()  # joins the session
        self.assertEqual(sorted(map(str, leases)), ["('X', 7)", "acquire", "release"])

    def test_tts_errors_and_truncated_audio(self):
        def speak(handler):
            handler.rfile.read(int(handler.headers["Content-Length"]))
            handler.close_connection = True
            handler.wfile.write(replies.pop(0))
        replies = [b"HTTP/1.1 503 Busy\r\nContent-Length: 4\r\n\r\nfull",
                   b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort",
                   *(b"HTTP/1.1 200 OK\r\n" + header + b"\r\nContent-Length: 2\r\n\r\nxx" for header in (
                       b"Content-Type: audio/pcm; rate=16000", b"X-Arcane-Audio-Sample-Rate: 16000",
                       b"X-Arcane-Audio-Channels: 2", b"X-Arcane-Audio-Sample-Format: f32le",
                       b"Content-Type: audio/pcm; rate=24000"))]
        tts = rt.HttpTts(f"http://{self.http_server(on_post=speak)}")
        for expected in ("503", "truncated", "got 16000", "got 16000", "got 2,", "got f32le"):
            with self.assertRaisesRegex(RuntimeError, expected):
                tts.open("hi", voice="v").read()
        self.assertEqual(tts.open("hi", voice="v").read(), b"xx")
        aborted = tts.open("hi", voice="v")
        aborted.abort()
        with self.assertRaises(ConnectionAbortedError):
            aborted.read()

    def test_connect_timeout_is_short_and_the_read_timeout_is_not(self):
        def speak(handler):
            handler.rfile.read(int(handler.headers["Content-Length"]))
            handler.send_response(200)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
        call = rt.HttpTts(f"http://{self.http_server(on_post=speak)}", timeout=60.0).open("hi", voice="v")
        self.assertLessEqual(call._conn.timeout, 2.0)
        with call.response():
            self.assertEqual(call._sock.gettimeout(), 60.0)

    def test_connect_deadline_covers_all_addresses_and_abort_ends_it(self):
        now, attempts, on_connect = [0.0], [], [lambda: None]

        class Socket:
            def __init__(self, *_args):
                attempts.append(None)

            def settimeout(self, timeout):
                attempts[-1] = timeout

            def connect(self, _address):
                now[0] += 1.5
                on_connect[0]()
                raise TimeoutError("unreachable")

            def close(self):
                pass
        fake = types.SimpleNamespace(socket=Socket, SOCK_STREAM=socket.SOCK_STREAM,
                                     getaddrinfo=lambda *_args, **_options: [(0, 0, 0, "", ("x", 1))] * 5)
        with unittest.mock.patch.object(rt, "socket", fake), \
                unittest.mock.patch.object(rt, "time", types.SimpleNamespace(monotonic=lambda: now[0])):
            with self.assertRaises(TimeoutError):
                rt.HttpTts("http://x").open("hi", voice="v").read()
            self.assertEqual(attempts, [2.0, 0.5])
            attempts.clear()
            call = rt.HttpTts("http://x").open("hi", voice="v")
            on_connect[0] = call.abort
            with self.assertRaises(ConnectionAbortedError):
                call.read()
            self.assertEqual(attempts, [2.0])

    def test_stt_keepalive(self):
        ours, raw = socket.socketpair()
        raw.settimeout(WAIT)
        self.addCleanup(raw.close)
        with unittest.mock.patch.object(rt, "ws_connect", lambda url, **o: ws.WebSocket(ours, client=True)), \
                unittest.mock.patch.object(rt.WsStt, "_KEEPALIVE_S", 0.01):
            events = []
            stt = rt.WsStt("ws://x", events.append)
            self.assertEqual(read_event(raw, ws.FrameParser(require_mask=True)), (ws.PING, b""))
            raw.sendall(frame(ws.TEXT, b"not json", mask=False) + frame(ws.TEXT, b'{"type": "ready"}', mask=False))
            raw.shutdown(socket.SHUT_WR)
            stt._thread.join(WAIT)
            self.assertEqual([e["type"] for e in events], ["ready", "closed"])
            stt.close()


class SourceTests(unittest.TestCase):
    def test_only_stdlib_imports_and_no_sleep(self):
        local = {"ws_stdlib", "realtime_bridge", ""}
        for name in ("ws_stdlib.py", "realtime_bridge.py", "test_ws_realtime_cpu.py"):
            for node in ast.walk(ast.parse((Path(__file__).parent / name).read_text(encoding="utf-8"))):
                modules = ([a.name for a in node.names] if isinstance(node, ast.Import)
                           else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                for module in modules:
                    self.assertTrue(module in local or module.split(".")[0] in sys.stdlib_module_names, module)
                self.assertFalse(isinstance(node, ast.Attribute) and node.attr == "sleep", f"{name}: sleep")


if __name__ == "__main__":
    unittest.main()
