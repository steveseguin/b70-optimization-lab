"""Offline tests. Only ephemeral loopback listeners and a temporary fake CLI."""
import base64
import hashlib
import http.client
import http.server
import io
import json
import logging
import os
from pathlib import Path
import queue
import socket
import socketserver
import stat
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import warnings

from tools import arcane_p2p_bridge as b


CHAT = "/v1/chat/completions"
POSTS = (CHAT, "/v1/messages", "/v1/responses")
GETS = ("/health", "/v1/models")
PROMPT = "private-prompt-83"
ANSWER = "private-answer-89"
TOKEN = "private-token-41"
PASSWORD = "private-password-97"
ROOM = "private-room-67"
MODEL = "test-model"
SSE = f'data: {{"text":"{ANSWER} 🌊"}}\n\ndata: [DONE]\n\n'.encode()
LIMIT = 4096
BAD_PATHS = ("/health?", "/health#x", "/health?x=y", "/health#", "/health/",
             "/v1/../health", "/v1%2fmodels", "/v1%5Cmodels", "//health",
             "http://localhost/health", "/Health", "/v1\\models", "/%68ealth")


def request(rid="one", path=CHAT, **changes):
    env = dict(v=1, kind=b.KIND_REQ, req_id=rid, path=path,
               method="POST" if path in POSTS else "GET",
               body=json.dumps({"messages": [PROMPT]}) if path in POSTS else "")
    return {**env, **changes}


def response(rid, body="ok", **changes):
    return dict(v=1, kind=b.KIND_RESP, req_id=rid, body=body,
                **{"status": 200, **changes})


def peer(name, **changes):
    return {"streamId": name, "online": True, "models": [MODEL], "status": "idle", **changes}


def native(sender, frame, reply=False):
    text = b.strict_json_dumps(frame)
    return {"from": {"streamId": sender}, "type": "command_response" if reply else "chat",
            "payload": {"result" if reply else "text": text}}


class Hub:
    def __init__(self):
        self.nodes = {}
        self.directory = {}
        self.sent = []
        self.lock = threading.Lock()
        self.hook = None

    def node(self, name):
        node = Node(self, name)
        self.nodes[name] = node
        return node


class Node(b.NinjaP2PTransport):
    def __init__(self, hub, name):
        self.peer_id = name
        self.hub = hub
        self.inbox = queue.Queue()
        self.started = threading.Event()
        self.advertised = threading.Event()
        self.stops = 0

    def start(self):
        self.started.set()

    def stop(self):
        self.stops += 1

    def peers(self):
        with self.hub.lock:
            return list(self.hub.directory.values())

    def set_status(self, status, detail="", lane=None, gpu=None):
        with self.hub.lock:
            self.hub.directory[self.peer_id] = peer(self.peer_id, status=status,
                                                    statusDetail=detail, models=[])
        self.advertised.set()

    def read(self, take=10):
        batch = []
        for _ in range(take):
            try:
                batch.append(self.inbox.get_nowait())
            except queue.Empty:
                break
        return batch

    def _deliver(self, target, frame, reply):
        with self.hub.lock:
            self.hub.sent.append((self.peer_id, target, frame))
        if not reply and self.hub.hook and self.hub.hook(target, frame):
            return
        if target in self.hub.nodes:
            self.hub.nodes[target].inbox.put(native(self.peer_id, frame, reply))

    def dm(self, target, text):
        self._deliver(target, text, False)

    def respond(self, target, request_id, result):
        assert request_id == result["req_id"]
        self._deliver(target, result, True)


class Arcane(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.calls.append((self.path, self.headers, b""))
        data = {"data": [{"id": MODEL}]} if self.path == "/v1/models" else {"status": "ok"}
        self.reply(json.dumps(data).encode())

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.calls.append((self.path, self.headers, raw))
        obj = json.loads(raw)
        if obj.get("wait"):
            self.server.entered.set()
            self.server.release.wait(3)
        if obj.get("stream"):
            self.reply(SSE, "text/event-stream", chunked=True)
        elif obj.get("binary"):
            self.reply(b"\xff\x00\x80", "application/octet-stream")
        else:
            body = json.dumps({"answer": ANSWER, "echo": obj.get("echo", "")},
                              ensure_ascii=False).encode()
            self.reply(body, status=obj.get("status", 200), short=obj.get("short", False),
                       chunked=obj.get("chunked", False))

    def reply(self, body, mime="application/json", status=200, short=False, chunked=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Set-Cookie", "hidden")
        self.send_header("Authorization", "hidden")
        self.send_header("X-Arcane-Ok", "ok")
        self.send_header("Connection", "close, X-Arcane-Hop")
        self.send_header("X-Arcane-Hop", "hidden")
        if 300 <= status < 400:
            self.send_header("Location", "/health")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(len(body) + int(short)))
        self.end_headers()
        if chunked:
            for i in range(0, len(body), 1013):
                data = body[i:i + 1013]
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.wfile.write(body)


class PipeEndpoint:
    """File-like half of a local duplex stream for network-disabled CI."""
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer

    @classmethod
    def pair(cls):
        a, b = os.pipe()
        c, d = os.pipe()
        return cls(a, d), cls(c, b)

    def fileno(self):
        return self.reader

    def makefile(self, mode, buffering=-1):
        return os.fdopen(os.dup(self.reader), mode, buffering)

    def sendall(self, data):
        remaining = memoryview(data)
        while remaining:
            remaining = remaining[os.write(self.writer, remaining):]

    def recv(self, n):
        return os.read(self.reader, n)

    def settimeout(self, timeout):
        pass

    def gettimeout(self):
        return None

    def shutdown(self, how):
        if self.writer >= 0:
            os.close(self.writer)
            self.writer = -1

    def close(self):
        self.shutdown(socket.SHUT_WR)
        if self.reader >= 0:
            os.close(self.reader)
            self.reader = -1


def local_pipes(case):
    """Use connected local streams only when the OS denies AF_INET sockets.

    Preserve the real server accept loop, request threads, HTTP framing, and
    client request/response parsing. No network namespace or TCP is used.
    """
    servers = {}

    def init(server, addr, handler, bind_and_activate=True):
        case.assertEqual(addr, ("127.0.0.1", 0))
        port = 10000 + len(servers)
        socketserver.BaseServer.__init__(server, (addr[0], port), handler)
        server.server_name, server.server_port = server.server_address
        server.socket, server.notify = PipeEndpoint.pair()
        server.connections = queue.Queue()
        servers[server.server_address] = server

    def close(server):
        server.socket.close()
        server.notify.close()

    def accept(server):
        server.socket.recv(1)
        return server.connections.get_nowait(), ("127.0.0.1", 0)

    def connect(conn):
        server = servers[conn.host, conn.port]
        conn.sock, incoming = PipeEndpoint.pair()
        conn.sock.settimeout(conn.timeout)
        server.connections.put(incoming)
        server.notify.sendall(b"x")

    for owner, name, replacement in (
        (socketserver.TCPServer, "__init__", init),
        (socketserver.TCPServer, "get_request", accept),
        (socketserver.TCPServer, "server_close", close),
        (http.client.HTTPConnection, "connect", connect),
    ):
        patch = mock.patch.object(owner, name, replacement)
        patch.start()
        case.addCleanup(patch.stop)


def setUpModule():
    global tcp_available
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
        tcp_available = True
    except PermissionError:
        tcp_available = False
        print("AF_INET denied. HTTP tests use local pipes. TCP bind unverified.", file=sys.stderr)


class Case(unittest.TestCase):
    def setUp(self):
        if not tcp_available:
            local_pipes(self)
        self.hub = Hub()
        self.client = self.hub.node("client")
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = b.LOGGER
        old = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)

        def check_logs():
            logger.removeHandler(handler)
            logger.setLevel(old)
            for value in (TOKEN, PROMPT, ANSWER, PASSWORD, ROOM):
                self.assertNotIn(value, stream.getvalue())
        self.addCleanup(check_logs)
        self.log = stream

    def launch(self, fn, stop):
        thread = threading.Thread(target=fn)
        thread.start()

        def finish():
            stop()
            thread.join(4)
            self.assertFalse(thread.is_alive())
        self.addCleanup(finish)
        return thread

    def arcane(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Arcane)
        server.daemon_threads = False
        server.calls = []
        server.entered = threading.Event()
        server.release = threading.Event()
        self.addCleanup(server.server_close)
        self.launch(lambda: server.serve_forever(0.01), server.shutdown)
        self.addCleanup(server.release.set)
        self.server = server
        self.url = "http://127.0.0.1:%s" % server.server_port

    def provider(self, name="a", live=False, **kw):
        opts = dict(allow_peers=["client"], max_frame_bytes=LIMIT, poll_interval_s=0.05,
                    local_timeout_s=2, idle_refresh_s=60)
        node = self.hub.node(name)
        bridge = b.ProviderBridge(self.url, node, peer_id=name, **{**opts, **kw})
        if live:
            self.launch(bridge.run, bridge.stop)
            self.assertTrue(node.advertised.wait(3))
        else:
            self.addCleanup(bridge.stop)
        return bridge

    def proxy(self, **kw):
        opts = dict(peer_id="client", listen="127.0.0.1:0", max_frame_bytes=LIMIT,
                    timeout_s=3, poll_interval_s=0.05)
        self.proxy_bridge = b.ProxyBridge(transport=self.client, **{**opts, **kw})
        self.thread = self.launch(self.proxy_bridge.run, self.proxy_bridge.stop)
        self.assertTrue(self.client.started.wait(2))
        self.port = self.proxy_bridge.bind_port

    def http(self, path=CHAT, obj=None, method=None, headers=None):
        method = method or ("GET" if path in GETS else "POST")
        raw = obj if isinstance(obj, bytes) or obj is None else json.dumps(obj, ensure_ascii=False).encode()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=raw, headers=headers or {})
            with conn.getresponse() as r:
                return r.status, r.headers, r.read()
        finally:
            conn.close()

    def error(self, result, status):
        code, headers, raw = result
        self.assertEqual(code, status)
        self.assertEqual(headers.get_content_type(), "application/json")
        self.assertTrue(json.loads(raw)["error"]["code"])


class Guards(Case):
    def test_literal_origins(self):
        for url, addr, port in (("http://127.0.0.1/", "127.0.0.1", 80),
                                ("https://[::1]", "::1", 443),
                                ("http://[::1]:8080", "::1", 8080)):
            target = b.validate_loopback_arcane_url(url)
            self.assertEqual((target.host, target.port), (addr, port))
            self.assertEqual(target.connection(1).host, addr)

    def test_reject_invalid_origins(self):
        for host in ("0.0.0.0", "127.0.0.2", "127.1", "10.0.1.2", "192.168.1.1", "8.8.8.8",
                     "example.invalid", "user@localhost", "user:pw@127.0.0.1", "localhost?",
                     "localhost#frag", "[::ffff:127.0.0.1]", "[::]", "[::1]extra", "[::1%2]",
                     "127.0.0.1:0", "127.0.0.1:65536", "localhost:80/path", "localhost\\path"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                b.validate_loopback_arcane_url("http://" + host)
        for url in ("file://127.0.0.1", "ftp://localhost", " http://localhost", "http://local\nhost"):
            with self.assertRaises(ValueError):
                b.validate_loopback_arcane_url(url)

    def test_localhost_pinned_through_dial(self):
        self.arcane()
        real = socket.getaddrinfo
        names = []

        def resolve(host, port, *args, **kw):
            names.append(host)
            if host == "localhost":
                self.assertEqual(names.count(host), 1)
                host = "127.0.0.1"
            return real(host, port, *args, **kw)

        with mock.patch.object(socket, "getaddrinfo", resolve):
            target = b.validate_loopback_arcane_url(self.url.replace("127.0.0.1", "localhost"))
            self.assertEqual(b._http_call_loopback(target, "GET", "/health", None, {}, 2, 1024)[0], 200)
        self.assertEqual(target.host, "127.0.0.1")
        self.assertEqual(names, ["localhost", "127.0.0.1"] if tcp_available else ["localhost"])

    def test_localhost_mixed_or_failed_resolution(self):
        def addr(ip):
            return (0, 0, 0, "", (ip, 80))
        for result in ([], [addr("127.0.0.1"), addr("10.0.0.2")], [addr("::ffff:127.0.0.1")]):
            with mock.patch.object(socket, "getaddrinfo", return_value=result), self.assertRaises(ValueError):
                b.validate_loopback_arcane_url("http://localhost")
        with mock.patch.object(socket, "getaddrinfo", return_value=[addr("::1")]):
            self.assertEqual(b.validate_loopback_bind("localhost:0"), ("::1", 0))

    def test_bind_guard(self):
        for host in ("0.0.0.0", "127.0.0.2", "10.0.0.1", "::", "::ffff:127.0.0.1"):
            with self.assertRaises(ValueError):
                b.ProxyHTTPServer((host, 0), None)
        with self.assertRaises(ValueError):
            b.ProxyBridge(listen="0.0.0.0:8080", transport=self.client)

    def test_exact_paths_and_methods(self):
        for path in BAD_PATHS:
            with self.assertRaises(ValueError):
                b.validate_forward_path(path)
        for path in GETS + POSTS:
            method = "GET" if path in GETS else "POST"
            self.assertEqual(b.validate_method_for_path(method, path), method)
            for other in ("GET", "POST", "HEAD", "PUT", method.lower()):
                if other != method:
                    with self.assertRaises(ValueError):
                        b.validate_method_for_path(other, path)

    def test_header_filter(self):
        bad = {"X-Arcane-A\r\nBad": "yes", "X-Arcane-B": "\r\nhidden", "X-Arcane-C": "🐞",
               "Authorization": TOKEN, "Host": "bad", "X-Arcane-D": "bad", "Connection": "X-Arcane-D",
               "Transfer-Encoding": "chunked", "Cookie": "hidden", "set-cookie": "hidden",
               "X-Arcane-E": 12, "X-Arcane-F": "hi\x00", "X-Arcane-G": "x" * 1025}
        self.assertEqual(b.filter_safe_headers({**bad, "X-Request-ID": "yes"}), {"x-request-id": "yes"})

    def test_json(self):
        for bad in ("NaN", "Infinity", "-Infinity", "1e900", b"\xff", b"[\x00]\x00"):
            with self.assertRaises(ValueError):
                b.strict_json_loads(bad)
        for x in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                b.strict_json_dumps({"test": x})

    def test_cache_bounds_expiry_and_replay(self):
        cache = b.TTLCache(max_items=2, ttl_s=1)
        with mock.patch.object(time, "monotonic", return_value=5) as now:
            self.assertTrue(cache.claim(1))
            self.assertFalse(cache.claim(1))
            cache.set(2, 2)
            cache.set(3, 3)
            self.assertEqual(len(cache), 2)
            now.return_value = 7
            self.assertIsNone(cache.get(2))
            self.assertIsNone(cache.pop(3))
            self.assertTrue(cache.claim(1))

    def test_selection(self):
        entries = [peer("z", status="busy"), peer("y"), peer("x"), peer("a", models=["other"]),
                   peer("b", online=False), peer("c", capability={"healthy": False}),
                   peer("d", capability={"expires_unix_ms": 1})]
        for peers in (entries, list(reversed(entries))):
            for x, y, result in ((8, 2, "y"), (2, 2, "x"), (3, 7, "x")):
                pick = b.select_peer(peers, MODEL, ewma_ms={"x": x, "y": y, "z": 1})
                self.assertEqual(pick["streamId"], result)
            self.assertIsNone(b.select_peer(peers, "missing"))
            self.assertEqual(b.select_peer(peers, MODEL, allow_peers=["z"])["streamId"], "z")

    def test_chunk_order_duplicates_singleton_and_bounds(self):
        env = request(body=json.dumps({"text": '☃🌊"\\' * 3000}, ensure_ascii=False))
        frames = b.encode_envelope_frames(env, 1024)
        self.assertGreater(len(frames), 1)
        self.assertLessEqual(max(len(b.strict_json_dumps(f).encode()) for f in frames), 1024)
        chunks = b.ChunkReassembler(max_groups=2)
        for frame in reversed(frames[1:]):
            self.assertIsNone(chunks.add("a", frame))
            self.assertIsNone(chunks.add("a", frame))
        self.assertIsNone(chunks.add("b", frames[0]))
        self.assertEqual(chunks.add("a", frames[0]), env)
        one = dict(frames[0], chunk_total=1, data=json.dumps(request()))
        self.assertEqual(chunks.add("c", one), request())
        for i in range(10):
            self.assertIsNone(chunks.add(str(i), frames[0]))
            self.assertLessEqual(len(chunks._groups), 2)
        for change in ({"chunk_index": True}, {"data": "NaN"}, {"chunk_total": 0},
                       {"req_id": "wrong"}, {"chunk_total": 4097}):
            self.assertIsNone(chunks.add("c", {**one, **change}))


class Provider(Case):
    def setUp(self):
        super().setUp()
        self.arcane()

    def dispatch(self, bridge, env, sender="client"):
        bridge.handle_envelope(sender, env)
        batch = list(b.iter_envelope_items(self.client.read(4096)))
        self.assertTrue(batch)
        reassembler = b.ChunkReassembler()
        for source, frame, _ in batch:
            self.assertEqual(source, bridge.peer_id)
            self.assertLessEqual(len(b.strict_json_dumps(frame).encode()), bridge.max_frame_bytes)
            reply = reassembler.add(source, frame) if frame["kind"] == b.KIND_CHUNK else frame
        self.assertEqual(reply["req_id"], env["req_id"])
        return reply

    def test_allowlist_and_opt_in(self):
        for i, opts in enumerate((dict(allow_peers=[]), dict(allow_peers=["other"]),
                                  dict(allow_peers=[], allow_any_room_peer=True))):
            bridge = self.provider(str(i), **opts)
            self.assertEqual(self.dispatch(bridge, request())["status"], 200 if i == 2 else 403)
            bridge.handle_envelope(None, request("absent"))
        self.assertEqual(len(self.server.calls), 1)

    @mock.patch.dict(os.environ, {"ARCANE_TEST_TOKEN": TOKEN})
    def test_endpoints_token_header_filter_and_dedup(self):
        bridge = self.provider(api_token_env="ARCANE_TEST_TOKEN")
        bridge.poll_local_arcane()
        self.assertEqual(bridge.build_capability()["models"][0]["id"], MODEL)
        for i, path in enumerate(GETS + POSTS):
            env = request(str(i), path, headers={"Content-Type": "application/json", "Cookie": PROMPT,
                                                 "Authorization": PROMPT, "X-Request-ID": "test"})
            reply = self.dispatch(bridge, env)
            self.assertEqual(reply["status"], 200)
            self.assertEqual(set(reply["headers"]), {"content-type", "x-arcane-ok"})
            self.assertEqual(self.server.calls[-1][0], path)
            incoming = self.server.calls[-1][1]
            self.assertEqual(incoming.get_all("Content-Type"), ["application/json"])
            self.assertNotIn("Cookie", incoming)
            self.assertEqual(incoming["X-Request-ID"], "test")
            bridge.handle_envelope("client", env)
            self.assertFalse(self.client.read())
        self.assertEqual(len(self.server.calls), 7)
        for _, headers, _ in self.server.calls:
            self.assertEqual(headers.get_all("Authorization"), ["Bearer " + TOKEN])
        self.assertNotIn(TOKEN, repr(self.hub.sent))
        self.assertTrue(self.log.getvalue())

    def test_provider_sse_and_frames(self):
        bridge = self.provider(max_frame_bytes=1024)
        reply = self.dispatch(bridge, request(stream=True, body='{"stream":true}'))
        self.assertEqual(reply["body"].encode(), SSE)
        self.assertEqual(self.server.calls[-1][1]["Accept"], "text/event-stream")
        text = "🤖" * 6000
        reply = self.dispatch(bridge, request("many", body=json.dumps({"echo": text})))
        self.assertEqual(json.loads(reply["body"])["echo"], text)
        self.assertGreater(len(self.hub.sent), 20)

    def test_redirect_and_incomplete_response(self):
        bridge = self.provider()
        for i, obj in enumerate([{"status": n} for n in (301, 302, 307, 308)] + [{"short": True}]):
            reply = self.dispatch(bridge, request(str(i), body=json.dumps(obj)))
            self.assertEqual(reply["status"], 502)
            self.assertNotIn("location", reply["headers"])
            self.assertEqual(json.loads(reply["body"])["error"]["code"], b.ERR_WORKER_FAILED)
        self.assertEqual([p for p, _, _ in self.server.calls], [CHAT] * 5)

    def test_bad_envelopes_and_limits(self):
        bridge = self.provider(max_body_bytes=40, max_response_bytes=12)
        for change in ({"v": True}, {"kind": "other"}, {"req_id": "bad\n"}, {"v": 2},
                       {"body": "\ud800"}, {"value": float("nan")}):
            bridge.handle_envelope("client", {**request(), **change})
        self.assertFalse(self.client.read())
        for i, change in enumerate(({"body": "NaN"}, {"body": '{"x":Infinity}'}, {"body": []},
                                    {"body": "{"}, {"body": "[]"}, {"stream": "yes"},
                                    {"path": "/health?"}, {"method": "get"}, {"headers": 2})):
            reply = self.dispatch(bridge, request(str(i), **change))
            self.assertEqual(reply["status"], 400)
        self.assertEqual(self.dispatch(bridge, request("big", body="🌊" * 11))["status"], 413)
        self.assertFalse(self.server.calls)
        self.assertEqual(self.dispatch(bridge, request("out", body="{}"))["status"], 502)

    def test_loop_drops_invalid_frames_and_disallowed_chunks(self):
        bridge = self.provider(max_frame_bytes=1024)
        bridge._last_advertise = time.monotonic()
        node = bridge.transport
        node.inbox.put(("client", '{"v":1,"kind":"arcane_infer_req","n":NaN}'))
        node.inbox.put(("client", request(body="x" * 1200)))
        node.inbox.put(("other", b.encode_envelope_frames(request(body="x" * 2000), 1024)[0]))
        node.inbox.put({"from": {"id": "client"}, "payload": {"text": json.dumps(request())}})
        bridge._loop_once()
        bridge.stop()
        self.assertFalse(self.server.calls)
        self.assertFalse(bridge._chunks._groups)
        self.assertFalse(self.hub.sent)

    def test_concurrent_admission_and_release(self):
        bridge = self.provider(live=True, max_inflight=1)
        self.addCleanup(self.server.release.set)
        self.client.dm("a", request("slow", body='{"wait":true}'))
        self.assertTrue(self.server.entered.wait(2))
        self.assertEqual(bridge._inflight_count(), 1)
        self.client.dm("a", request("busy"))
        msg = self.client.inbox.get(timeout=2)
        refused = next(iter(b.iter_envelope_items([msg])))[1]
        self.assertEqual((refused["req_id"], refused["status"]), ("busy", 503))
        self.server.release.set()
        msg = self.client.inbox.get(timeout=2)
        self.assertEqual(next(iter(b.iter_envelope_items([msg])))[1]["status"], 200)
        bridge.stop()
        self.assertEqual(bridge._inflight_count(), 0)


class Proxy(Case):
    def test_loopback_routes_and_logs(self):
        self.arcane()
        with mock.patch.dict(os.environ, {"ARCANE_TOKEN": TOKEN}):
            self.provider("a", live=True, api_token_env="ARCANE_TOKEN")
            self.provider("b", live=True, api_token_env="ARCANE_TOKEN")
            self.proxy(allow_peers=["a", "b"])
            self.assertEqual(json.loads(self.http("/health")[2])["online_peers"], 2)
            models = json.loads(self.http("/v1/models")[2])["data"]
            self.assertEqual([m["id"] for m in models], [MODEL])
            for path in POSTS:
                obj = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}]}
                result = self.http(path, obj, headers={"Authorization": "Bearer " + PASSWORD,
                                                       "Cookie": PASSWORD, "X-Arcane-Info": "ok"})
                code, headers, raw = result
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(raw)["answer"], ANSWER)
                self.assertNotIn("Authorization", headers)
                self.assertNotIn("Set-Cookie", headers)
                self.assertNotIn("X-Arcane-Hop", headers)
                self.assertEqual(headers["X-Arcane-Ok"], "ok")
                sent_path, sent_headers, sent_body = self.server.calls[-1]
                self.assertEqual(sent_path, path)
                self.assertEqual(json.loads(sent_body), obj)
                self.assertEqual(sent_headers["Authorization"], "Bearer " + TOKEN)
                self.assertEqual(sent_headers["X-Arcane-Info"], "ok")
            status, headers, body = self.http(obj={"stream": True, "messages": [PROMPT]})
            self.assertEqual((status, headers.get_content_type(), body), (200, "text/event-stream", SSE))
            self.assertEqual(set(self.proxy_bridge._ewma), {"a", "b"})
            self.assertNotIn(TOKEN, repr(self.hub.sent))
            self.assertNotIn(PASSWORD, repr(self.hub.sent))
            self.assertIn("proxy resp", self.log.getvalue())

    def test_fixed_models_and_large_chunked_roundtrip(self):
        self.arcane()
        self.provider(live=True)
        self.proxy(peer="a")
        self.assertEqual(json.loads(self.http("/v1/models")[2])["data"][0]["id"], MODEL)
        text = '🦋"\\a\n' * 16000
        code, _, raw = self.http(obj={"echo": text, "chunked": True})
        self.assertEqual(code, 200)
        self.assertGreater(len(raw), 100 * 1024)
        self.assertEqual(json.loads(raw)["echo"], text)
        self.assertEqual({src for src, _, f in self.hub.sent if f["kind"] == b.KIND_CHUNK}, {"client", "a"})
        for _, _, f in self.hub.sent:
            self.assertLessEqual(len(b.strict_json_dumps(f).encode()), LIMIT)

    def test_binary_roundtrip(self):
        self.arcane()
        self.provider(live=True)
        self.proxy()
        status, headers, body = self.http(obj={"binary": True})
        self.assertEqual((status, headers.get_content_type(), body),
                         (200, "application/octet-stream", b"\xff\x00\x80"))

    def test_path_method_body_and_framing(self):
        self.proxy(max_body_bytes=32)
        for path in BAD_PATHS:
            with self.subTest(path=path):
                self.assertIn(self.http(path, method="GET")[0], (400, 404))
        for path, method in ((CHAT, "GET"), ("/health", "POST"), (CHAT, "PUT")):
            self.error(self.http(path, method=method), 405)
        for bad in (b'{"x": NaN}', b'{"x":1e999}', b"\xff", b"null", b"[]", b'{"stream":1}'):
            self.error(self.http(obj=bad), 400)
        self.error(self.http(obj=b"x" * 33), 413)
        for headers in ({"Transfer-Encoding": "chunked"}, {"Content-Length": "+2"}, {"Content-Encoding": "gzip"}):
            self.error(self.http(obj=b"{}", headers=headers), 400)
        self.assertFalse(self.hub.sent)

    def test_real_provider_failover_on_capacity(self):
        self.arcane()
        self.provider("a", live=True, max_inflight=1)
        self.provider("b", live=True)
        self.addCleanup(self.server.release.set)
        self.client.dm("a", request("slow", body='{"wait":true}'))
        self.assertTrue(self.server.entered.wait(2))
        self.proxy()
        code, _, raw = self.http(obj={"model": MODEL})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["answer"], ANSWER)
        self.assertEqual([dest for src, dest, _ in self.hub.sent if src == "client"], ["a", "a", "b"])
        self.server.release.set()

    def test_transport_failover(self):
        self.arcane()
        self.hub.directory["a"] = peer("a")
        self.provider("b", live=True)

        def hook(target, frame):
            if target == "a":
                raise OSError(PROMPT)
            return False

        self.hub.hook = hook
        self.proxy()
        self.assertEqual(self.http(obj={})[0], 200)
        self.assertEqual([dest for src, dest, _ in self.hub.sent if src == "client"], ["a", "b"])

    def test_json_errors_and_no_replay_on_timeout(self):
        self.hub.directory = {name: peer(name) for name in "ab"}
        self.proxy(timeout_s=0.5)
        self.error(self.http(obj={"model": "missing"}), 503)
        self.error(self.http(obj={"model": MODEL}), 504)
        self.assertEqual(len(self.hub.sent), 1)
        self.hub.hook = mock.Mock(side_effect=OSError(PROMPT))
        self.error(self.http(obj={}), 502)
        self.assertFalse(self.proxy_bridge._pending)

    def test_no_replay_on_upstream_failure(self):
        self.arcane()
        self.provider("a", live=True)
        self.provider("b", live=True)
        self.proxy()
        self.error(self.http(obj={"status": 302}), 502)
        self.assertEqual(sum(1 for path, _, _ in self.server.calls if path == CHAT), 1)

    def test_sender_and_request_correlation(self):
        def hook(target, frame):
            rid = frame["req_id"]
            reply = response(rid, "bad")
            fake = native("other", reply, True)
            fake["from"]["id"] = target
            fake["streamId"] = target
            self.client.inbox.put(fake)
            self.client.inbox.put(native(target, response("wrong", "bad"), True))
            frames = b.encode_envelope_frames(response(rid, "bad" * 3000), LIMIT)
            for chunk in frames:
                self.client.inbox.put(native("other", chunk, True))
            mixed = dict(frames[0], chunk_total=1, data=json.dumps(response("wrong", "bad")))
            self.client.inbox.put(native(target, mixed, True))
            self.client.inbox.put(native(target, response(rid, "data: ", done=False,
                                                         headers={"Content-Type": "text/event-stream"}), True))
            self.client.inbox.put(native(target, response(rid, "good\n\n"), True))
            return True

        self.hub.directory["a"] = peer("a")
        self.hub.hook = hook
        self.proxy(peer="a")
        status, headers, raw = self.http(obj={"stream": True})
        self.assertEqual((status, headers.get_content_type(), raw), (200, "text/event-stream", b"data: good\n\n"))

    def test_peer_errors_and_stream_size(self):
        parts = iter([[dict(body="🌊", done=False), dict(body="x")],
                      [dict(body_b64=base64.b64encode(b"12345").decode())],
                      [dict(body_b64="???")], [dict(status=307)]])

        def hook(target, frame):
            for part in next(parts):
                env = response(frame["req_id"], **{"body": "", **part})
                self.client.inbox.put(native(target, env, True))
            return True

        self.hub.directory["a"] = peer("a")
        self.hub.hook = hook
        self.proxy(peer="a", max_response_bytes=4)
        for _ in range(4):
            self.error(self.http(obj={}), 502)

    def test_pending_cap_and_prompt_shutdown(self):
        entered = threading.Event()
        self.hub.directory["a"] = peer("a")
        self.hub.hook = lambda *_: entered.set() or True
        self.proxy(peer="a", max_inflight=1, timeout_s=30)
        results = []
        waiting = self.launch(lambda: results.append(self.http(obj={})), self.proxy_bridge.stop)
        self.assertTrue(entered.wait(2))
        self.error(self.http(obj={}), 503)
        self.proxy_bridge.stop()
        waiting.join(2)
        self.thread.join(2)
        self.assertFalse(waiting.is_alive())
        self.assertFalse(self.thread.is_alive())
        self.error(results[0], 503)
        self.assertEqual(self.client.stops, 1)
        self.assertFalse(any(t.is_alive() for t in self.proxy_bridge._threads))
        self.assertEqual(self.proxy_bridge._httpd.fileno(), -1)


class CommandLine(Case):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.env_file = self.folder / "env"
        self.env_file.write_text(f'# ignored\nexport NINJA_ROOM="{ROOM}"\n'
                                 f"NINJA_PASSWORD='{PASSWORD}'\nKEY=value # ignored\n"
                                 "INVALID-KEY=bad\nother=$(echo literal)\n", encoding="utf-8")
        self.env_file.chmod(0o600)

    def test_permissions_and_env(self):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            env = b.parse_env_file(self.env_file)
        self.assertFalse(seen)
        self.assertEqual(env, {"NINJA_ROOM": ROOM, "NINJA_PASSWORD": PASSWORD,
                               "KEY": "value", "other": "$(echo literal)"})
        for mode in (0o640, 0o604):
            self.env_file.chmod(mode)
            with self.assertWarnsRegex(RuntimeWarning, "chmod 600") as warn:
                b.parse_env_file(self.env_file)
            self.assertNotIn(PASSWORD, str(warn.warning))

    @mock.patch.dict(os.environ, {"ARCANE_TOKEN": TOKEN}, clear=True)
    def test_fake_cli(self):
        exe = self.folder / "fake-cli"
        exe.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert os.environ["NINJA_ROOM"] == "private-room-67"
assert os.environ["NINJA_PASSWORD"] == "private-password-97"
assert not any(os.environ[key] in arg for key in ("NINJA_ROOM", "NINJA_PASSWORD") for arg in args)
assert "ARCANE_TOKEN" not in os.environ
state = Path(os.environ["NINJA_STATE_DIR"])
assert args[-4:] == ["--id", "sidecar", "--state-dir", str(state)]
args = args[:-4]
with (state / "calls").open("a") as out:
    print(json.dumps(args), file=out)
cmd = args[0]
if cmd == "peers":
    assert args == ["peers", "--json"]
    print(json.dumps({"peers": [{"streamId": "worker"}]}))
elif cmd == "read":
    assert args == ["read", "--take", "2"]
    print(json.dumps({"messages": [{"type":"chat","from":{"streamId":"worker"},
                                    "payload":{"text":'{"kind":"health.ping","v":1}'}}]}))
elif cmd == "dm":
    assert args[1] == "worker" and json.loads(args[2]) == {"hello": "world"}
elif cmd == "respond":
    assert args[1:3] == ["worker", "r1"] and json.loads(args[3]) == {"ok": True}
elif cmd == "set-status":
    assert args[1:] == ["idle", "ready", "--lane", "idle", "--gpu", "test"]
else:
    assert args in (["start"], ["stop"])
''', encoding="utf-8")
        exe.chmod(0o700)
        state = self.folder / "isolated"
        bridge = b.ProviderBridge("http://127.0.0.1", peer_id="sidecar", state_dir=str(state),
                                  ninja_p2p_bin=str(exe), transport_env=b._load_bridge_env(self.env_file),
                                  api_token_env="ARCANE_TOKEN")
        self.addCleanup(bridge.stop)
        cli = bridge.transport
        with mock.patch.object(b.subprocess, "run", wraps=b.subprocess.run) as run:
            cli.start()
            self.assertEqual(cli.peers(), [{"streamId": "worker"}])
            cli.set_status("idle", "ready", lane="idle", gpu="test")
            sender, msg, _ = next(iter(b.iter_envelope_items(cli.read(2))))
            self.assertEqual((sender, msg["kind"]), ("worker", "health.ping"))
            cli.dm("worker", {"hello": "world"})
            cli.respond("worker", "r1", {"ok": True})
            bridge.stop()
            for call in run.call_args_list:
                self.assertIs(call.kwargs["shell"], False)
                self.assertNotIn(PASSWORD, repr(call.args))
                self.assertNotIn(ROOM, repr(call.args))
        commands = [json.loads(x)[0] for x in (state / "calls").read_text().splitlines()]
        self.assertEqual(commands, ["start", "peers", "set-status", "read", "dm", "respond", "stop"])
        self.assertNotIn("NINJA_PASSWORD", os.environ)

    def test_cli_failure_redacts_stderr(self):
        cli = b.SubprocessNinjaP2PTransport("test", state_dir=str(self.folder), password=PASSWORD)
        with mock.patch.object(b.subprocess, "run", return_value=mock.Mock(returncode=1, stderr=PASSWORD)):
            with self.assertRaises(b.NinjaP2PError) as error:
                cli.start()
            self.assertNotIn(PASSWORD, str(error.exception))
            cli.stop()


class Phase1BHardening(Case):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_purge_archive_files_safety(self):
        state = self.folder / "s1"
        archive = state / "archive"
        archive.mkdir(parents=True)
        (archive / "a.json").write_text("{}")
        (archive / "b.json").write_text("{}")
        (archive / "keep.txt").write_text("keep")
        (archive / "sub.json").mkdir()
        outside_file = self.folder / "outside.json"
        outside_file.write_text("{}")
        outside_dir = self.folder / "outside-dir"
        outside_dir.mkdir()
        (outside_dir / "inner.json").write_text("{}")
        os.symlink(outside_file, archive / "link.json")
        os.symlink(outside_dir, archive / "linkdir.json")

        self.assertEqual(b._purge_archive_files(str(state)), 2)
        self.assertFalse((archive / "a.json").exists())
        self.assertFalse((archive / "b.json").exists())
        for kept in ("keep.txt", "sub.json", "link.json", "linkdir.json"):
            self.assertTrue(os.path.lexists(archive / kept))
        self.assertTrue(outside_file.exists())
        self.assertTrue((outside_dir / "inner.json").exists())

        # Symlinked, broken-symlink, non-dir and missing archive/ must all be untouched.
        other = self.folder / "other-archive"
        other.mkdir()
        (other / "safe.json").write_text("{}")
        s2 = self.folder / "s2"
        s2.mkdir()
        os.symlink(other, s2 / "archive")
        self.assertEqual(b._purge_archive_files(str(s2)), 0)
        self.assertTrue((other / "safe.json").exists())
        os.unlink(s2 / "archive")
        os.symlink(self.folder / "missing-target", s2 / "archive")
        self.assertEqual(b._purge_archive_files(str(s2)), 0)
        os.unlink(s2 / "archive")
        (s2 / "archive").write_text("file")
        self.assertEqual(b._purge_archive_files(str(s2)), 0)
        self.assertEqual(b._purge_archive_files(str(self.folder / "absent")), 0)

    def test_empty_state_dir_never_targets_working_directory(self):
        # An empty shell variable must not turn the project's archive into sidecar state.
        with mock.patch.object(os, "getcwd", return_value=str(self.folder)), \
             mock.patch.object(os, "makedirs") as mkdir, mock.patch.object(os, "chmod") as chmod:
            with self.assertRaisesRegex(ValueError, "--state-dir"):
                b.SubprocessNinjaP2PTransport("p", state_dir="")
            mkdir.assert_not_called()
            chmod.assert_not_called()

    def test_transport_zero_archive_read_stop_and_ownership(self):
        explicit = self.folder / "explicit-state"
        explicit.mkdir(mode=0o755)
        explicit.chmod(0o755)
        t = b.SubprocessNinjaP2PTransport("p", state_dir=str(explicit))
        self.assertTrue(t.zero_archive)
        self.assertFalse(t._owns_state_dir)
        self.assertEqual(stat.S_IMODE(os.stat(explicit).st_mode), 0o700)
        arch = explicit / "archive"
        arch.mkdir()
        (arch / "one.json").write_text("{}")
        with mock.patch.object(t, "_run", return_value='{"messages": []}'):
            self.assertEqual(t.read(), [])
            self.assertEqual(list(arch.glob("*.json")), [])
            (arch / "two.json").write_text("{}")
            t.stop()
            self.assertFalse((arch / "two.json").exists())
        self.assertTrue(explicit.is_dir())

        keep_state = self.folder / "keep-state"
        t_keep = b.SubprocessNinjaP2PTransport("p2", state_dir=str(keep_state), zero_archive=False)
        self.assertFalse(t_keep.zero_archive)
        karch = keep_state / "archive"
        karch.mkdir()
        (karch / "keep.json").write_text("{}")
        with mock.patch.object(t_keep, "_run", return_value="[]"):
            t_keep.read()
            t_keep.stop()
        self.assertTrue((karch / "keep.json").exists())
        self.assertTrue(keep_state.is_dir())

        # Default ephemeral state dir lives in /dev/shm (0700) on Linux and is removed on stop.
        owned = b.SubprocessNinjaP2PTransport("owned")
        self.assertTrue(owned._owns_state_dir)
        self.assertTrue(os.path.isdir(owned.state_dir))
        self.assertEqual(stat.S_IMODE(os.stat(owned.state_dir).st_mode), 0o700)
        shm_ok = (sys.platform.startswith("linux") and os.path.isdir("/dev/shm")
                  and os.access("/dev/shm", os.W_OK | os.X_OK))
        if shm_ok:
            self.assertEqual(Path(owned.state_dir).parent, Path("/dev/shm"))
            uid = getattr(os, "getuid", lambda: 0)()
            self.assertTrue(os.path.basename(owned.state_dir).startswith(f"arcane-p2p-{uid}-"))
        owned_path = owned.state_dir
        (Path(owned_path) / "archive").mkdir()
        (Path(owned_path) / "archive" / "x.json").write_text("{}")
        with mock.patch.object(owned, "_run", return_value="[]") as run:
            owned.read()
            self.assertEqual(list((Path(owned_path) / "archive").glob("*.json")), [])
            owned.stop()
        self.assertFalse(os.path.exists(owned_path))
        # Idempotent stop and explicit zero_archive=False on owned dir still cleans up owned dir.
        with mock.patch.object(owned, "_run", return_value="[]"):
            owned.stop()
        owned2 = b.SubprocessNinjaP2PTransport("owned2", zero_archive=False)
        owned2_path = owned2.state_dir
        with mock.patch.object(owned2, "_run", return_value="[]"):
            owned2.stop()
        self.assertFalse(os.path.exists(owned2_path))

    def test_has_pending_inbox_states(self):
        state = self.folder / "inbox-state"
        state.mkdir()
        t = b.SubprocessNinjaP2PTransport("ib", state_dir=str(state), zero_archive=False)
        self.addCleanup(t.stop)
        inbox = state / "inbox"
        self.assertIsNone(t.has_pending_inbox())
        real_target = self.folder / "real-inbox"
        real_target.mkdir()
        (real_target / "m.json").write_text("{}")
        os.symlink(real_target, inbox)
        self.assertIsNone(t.has_pending_inbox())
        os.unlink(inbox)
        inbox.mkdir()
        self.assertFalse(t.has_pending_inbox())
        (inbox / "note.txt").write_text("x")
        os.symlink(real_target / "m.json", inbox / "link.json")
        self.assertFalse(t.has_pending_inbox())
        (inbox / "msg.json").write_text("{}")
        self.assertTrue(t.has_pending_inbox())

    def test_provider_adaptive_loop(self):
        self.arcane()
        bridge = self.provider("adprov", poll_interval_s=0.01, idle_poll_interval_s=0.05)
        node = bridge.transport
        bridge._last_advertise = time.monotonic()
        self.assertEqual(bridge.idle_poll_interval_s, 0.05)
        self.assertEqual(b.ProviderBridge("http://127.0.0.1", node, poll_interval_s=0.001).poll_interval_s, 0.01)

        # pending False skips subprocess read completely and sleeps 0.05 idle / 0.01 active.
        node.has_pending_inbox = mock.Mock(return_value=False)
        node.read = mock.Mock(wraps=node.read)
        with mock.patch.object(bridge._stop, "wait", wraps=bridge._stop.wait) as wait:
            bridge._loop_once()
            node.read.assert_not_called()
            self.assertAlmostEqual(wait.call_args[0][0], 0.05, places=3)
            bridge._last_rx = time.monotonic()  # recent traffic -> active interval
            bridge._loop_once()
            node.read.assert_not_called()
            self.assertAlmostEqual(wait.call_args[0][0], 0.01, places=3)

        # pending True reads immediately and loops with zero wait when non-empty.
        node.has_pending_inbox.return_value = True
        node.read = mock.Mock(return_value=[native("client", {"v": 1, "kind": "other", "req_id": "x"})])
        with mock.patch.object(bridge._stop, "wait", wraps=bridge._stop.wait) as wait:
            bridge._loop_once()
            node.read.assert_called_once()
            wait.assert_not_called()

        # pending None falls back to calling read() on the configured poll interval.
        node.has_pending_inbox.return_value = None
        node.read = mock.Mock(return_value=[])
        with mock.patch.object(bridge._stop, "wait", return_value=True) as wait:
            bridge._loop_once()
            node.read.assert_called_once()
            self.assertAlmostEqual(wait.call_args[0][0], 0.01, places=5)

    def test_proxy_adaptive_poll_loop(self):
        node = self.client
        proxy = b.ProxyBridge(transport=node, peer_id="client", poll_interval_s=0.01, idle_poll_interval_s=0.05)
        self.addCleanup(proxy.stop)
        self.assertEqual(proxy.poll_interval_s, 0.01)
        self.assertEqual(b.ProxyBridge(transport=node, poll_interval_s=0.001).poll_interval_s, 0.01)

        # pending False: two iterations without any read(), sleeping idle interval.
        node.has_pending_inbox = mock.Mock(return_value=False)
        node.read = mock.Mock(return_value=[])
        proxy._stop.clear()
        with mock.patch.object(proxy._stop, "wait", side_effect=lambda s: proxy._stop.set()) as wait:
            # First call does not stop, second stops the loop.
            calls = []
            def stop_second(s):
                calls.append(s)
                if len(calls) >= 2:
                    proxy._stop.set()
            wait.side_effect = stop_second
            proxy._poll_loop()
        node.read.assert_not_called()
        self.assertEqual(calls, [0.05, 0.05])

        # pending True drains non-empty batches with zero wait before sleeping on False
        # (still active within 2.0s of the just-received batch -> 0.01s active sleep).
        proxy._stop.clear()
        node.has_pending_inbox = mock.Mock(side_effect=[True, False])
        node.read = mock.Mock(return_value=[{"payload": {"text": "not-json"}}])
        with mock.patch.object(proxy._stop, "wait", side_effect=lambda s: proxy._stop.set()) as wait:
            proxy._poll_loop()
        node.read.assert_called_once()
        wait.assert_called_once()
        self.assertAlmostEqual(wait.call_args[0][0], 0.01, places=3)

        # pending None falls back to read + poll_interval_s.
        proxy._stop.clear()
        node.has_pending_inbox = mock.Mock(return_value=None)
        node.read = mock.Mock(return_value=[])
        with mock.patch.object(proxy._stop, "wait", side_effect=lambda s: proxy._stop.set()) as wait:
            proxy._poll_loop()
        node.read.assert_called_once()
        self.assertGreater(wait.call_args[0][0], 0.0)
        self.assertLessEqual(wait.call_args[0][0], 0.01)

    def test_peers_introspection_endpoint(self):
        self.hub.directory["a"] = peer("a", status="busy", gpu="B70", lane="arcane")
        self.hub.directory["b"] = peer("b", online=False, status="offline", models=["other-model"])
        self.hub.directory["c"] = peer(
            "c", status="idle",
            statusDetail=b.strict_json_dumps({"models": [MODEL, "m2"], "gpu": "B70-cap", "lane": "busy"}),
        )
        self.proxy(allow_peers=["a", "c"])
        self.proxy_bridge._ewma.update({"a": 12.5, "b": float("nan"), "c": float("inf")})
        self.proxy_bridge._ewma_last_seen["a"] = time.monotonic() - 1.0

        with self.assertRaises(ValueError):
            b.validate_forward_path("/v1/p2p/peers")
        code, headers, raw = self.http("/v1/p2p/peers", method="GET")
        self.assertEqual(code, 200)
        self.assertEqual(headers.get_content_type(), "application/json")
        doc = b.strict_json_loads(raw)  # also proves allow_nan=False validity
        self.assertEqual(set(doc), {"object", "mode", "peer_count", "data", "privacy_warning", "relay_warning"})
        self.assertEqual((doc["object"], doc["mode"], doc["peer_count"]), ("list", "auto", 3))
        rows = {r["id"]: r for r in doc["data"]}
        expected_keys = {"id", "online", "status", "models", "ewma_rtt_ms", "gpu", "lane",
                         "allowlisted", "last_seen_age_s"}
        for r in rows.values():
            self.assertEqual(set(r), expected_keys)
            self.assertIs(type(r["online"]), bool)
            self.assertIs(type(r["allowlisted"]), bool)
            self.assertIs(type(r["models"]), list)
            self.assertTrue(r["ewma_rtt_ms"] is None or isinstance(r["ewma_rtt_ms"], float))
            self.assertTrue(r["last_seen_age_s"] is None or isinstance(r["last_seen_age_s"], float))
        self.assertEqual(rows["a"]["status"], "busy")
        self.assertEqual(rows["a"]["models"], [MODEL])
        self.assertEqual(rows["a"]["ewma_rtt_ms"], 12.5)
        self.assertEqual(rows["a"]["gpu"], "B70")
        self.assertEqual(rows["a"]["lane"], "arcane")
        self.assertTrue(rows["a"]["allowlisted"])
        self.assertIsNotNone(rows["a"]["last_seen_age_s"])
        self.assertFalse(rows["b"]["online"])
        self.assertFalse(rows["b"]["allowlisted"])
        self.assertIsNone(rows["b"]["ewma_rtt_ms"])
        self.assertIsNone(rows["c"]["ewma_rtt_ms"])
        self.assertEqual(rows["c"]["models"], [MODEL, "m2"])
        self.assertEqual(rows["c"]["gpu"], "B70-cap")
        self.assertEqual(rows["c"]["lane"], "busy")
        self.assertIsNone(rows["c"]["last_seen_age_s"])
        for secret in (TOKEN, PASSWORD, ROOM, PROMPT, ANSWER, "/tmp/", "/dev/shm/"):
            self.assertNotIn(secret, raw.decode("utf-8"))

        # model_filter and fixed-peer mode are reflected cleanly.
        self.proxy_bridge.model_filter = MODEL
        self.proxy_bridge.peer = "a"
        doc2 = b.strict_json_loads(self.http("/v1/p2p/peers", method="GET")[2])
        self.assertEqual(doc2["mode"], "a")
        by_id = {r["id"]: r for r in doc2["data"]}
        self.assertEqual(by_id["a"]["models"], [MODEL])
        self.assertEqual(by_id["b"]["models"], [])
        self.assertEqual(by_id["c"]["models"], [MODEL])

        # Local-only route: no query strings, trailing slashes, POST or P2P forwarding.
        self.assertEqual(self.http("/v1/p2p/peers?x=1", method="GET")[0], 400)
        self.assertEqual(self.http("/v1/p2p/peers/", method="GET")[0], 404)
        sent_before = len(self.hub.sent)
        self.error(self.http("/v1/p2p/peers", obj={}, method="POST"), 405)
        self.assertEqual(len(self.hub.sent), sent_before)

    def test_zero_archive_cli_flag_and_bridge_wiring(self):
        parser = b.build_arg_parser()
        base = ["--proxy", "--env-file", str(self.folder / "env"), "--id", "me"]
        self.assertIs(parser.parse_args(base).zero_archive, True)
        self.assertIs(parser.parse_args(base + ["--zero-archive"]).zero_archive, True)
        self.assertIs(parser.parse_args(base + ["--no-zero-archive"]).zero_archive, False)

        for extra, expected in (([], True), (["--no-zero-archive"], False)):
            with mock.patch.object(b, "_load_bridge_env", return_value={"NINJA_ROOM": ROOM}), \
                 mock.patch.object(b, "ProxyBridge") as pb:
                pb.return_value.serve_forever.return_value = None
                self.assertEqual(b.main(base + extra), 0)
                self.assertIs(pb.call_args.kwargs["zero_archive"], expected)
        for extra, expected in (([], True), (["--no-zero-archive"], False)):
            argv = ["--serve", "--env-file", str(self.folder / "env"), "--id", "me",
                    "--allow-peer", "worker", "--arcane-url", "http://127.0.0.1:8080"] + extra
            with mock.patch.object(b, "_load_bridge_env", return_value={"NINJA_ROOM": ROOM}), \
                 mock.patch.object(b, "ProviderBridge") as pb:
                pb.return_value.serve_forever.return_value = None
                self.assertEqual(b.main(argv), 0)
                self.assertIs(pb.call_args.kwargs["zero_archive"], expected)

        # zero_archive propagates to internally constructed Subprocess transports.
        st_dir = self.folder / "prov-zero"
        prov = b.ProviderBridge("http://127.0.0.1", peer_id="pz", state_dir=str(st_dir), zero_archive=False)
        self.addCleanup(prov.stop)
        self.assertIs(prov.transport.zero_archive, False)
        px_dir = self.folder / "prox-zero"
        px = b.ProxyBridge(peer_id="xz", listen="127.0.0.1:0", state_dir=str(px_dir), zero_archive=False)
        self.addCleanup(px.stop)
        self.assertIs(px.transport.zero_archive, False)


def valid_cap(**changes):
    cap = b.build_capability_v1(
        "peer-alpha",
        [
            {
                "model_id": MODEL,
                "quant": "q4_k_m",
                "weight_digest": "sha256:" + "ab" * 32,
                "max_context": 32768,
                "kv_dtype": "bf16",
            }
        ],
        free_vram_bytes=8 * 1024 ** 3,
        lane="idle",
        trust_tier=1,
        transport_mode="direct",
        epoch=3,
        ttl_ms=60000,
    )
    cap.update(changes)
    return cap


class CapabilityV1Tests(Case):
    def test_valid_and_builder(self):
        now = int(time.time() * 1000)
        cap = valid_cap()
        out = b.validate_capability_v1(cap, now_ms=now)
        self.assertEqual(out["protocol"], b.CAP_PROTOCOL_V1)
        self.assertEqual(out["peer_id"], "peer-alpha")
        self.assertEqual(out["models"][0]["kv_dtype"], "bf16")
        self.assertEqual(b.validate_capability_v1(out, now_ms=now), out)
        self.assertEqual(json.loads(b.strict_json_dumps(out)), out)
        self.assertTrue(b.PRIVACY_WARNING and b.RELAY_WARNING)
        self.assertIn("in transit only", b.PRIVACY_WARNING)
        self.assertIn("plaintext", b.PRIVACY_WARNING)
        self.assertIn("retain", b.PRIVACY_WARNING)
        self.assertIn("NOT encrypted inference", b.RELAY_WARNING)

        for dtype in ("bf16", "fp16", "fp32", "q8_0", "fp8", "fp4"):
            c = valid_cap(models=[{**cap["models"][0], "kv_dtype": dtype}])
            self.assertEqual(b.validate_capability_v1(c, now_ms=now)["models"][0]["kv_dtype"], dtype)
        for mode in ("direct", "relay"):
            self.assertEqual(b.validate_capability_v1(valid_cap(transport_mode=mode), now_ms=now)["transport_mode"], mode)
        for lane in ("idle", "busy", "draining"):
            self.assertEqual(b.validate_capability_v1(valid_cap(lane=lane), now_ms=now)["lane"], lane)

    def test_required_fields_and_expiry(self):
        now = 1_000_000
        base = valid_cap(now_ms=now, expires_unix_ms=now + 1000)
        b.validate_capability_v1(base, now_ms=now)
        for field in ("protocol", "peer_id", "epoch", "models", "free_vram_bytes",
                      "lane", "trust_tier", "transport_mode", "expires_unix_ms"):
            missing = {k: v for k, v in base.items() if k != field}
            with self.subTest(missing=field), self.assertRaises(ValueError):
                b.validate_capability_v1(missing, now_ms=now)
        for bad_exp in (now, now - 1, True, float(now + 50), None):
            with self.assertRaises(ValueError):
                b.validate_capability_v1({**base, "expires_unix_ms": bad_exp}, now_ms=now)

        model_fields = ("model_id", "quant", "weight_digest", "max_context", "kv_dtype")
        for mf in model_fields:
            bad_models = [{k: v for k, v in base["models"][0].items() if k != mf}]
            with self.subTest(model_missing=mf), self.assertRaises(ValueError):
                b.validate_capability_v1({**base, "models": bad_models}, now_ms=now)

    def test_invalid_values_duplicates_bool_and_nonfinite(self):
        now = 1_000_000
        base = valid_cap(now_ms=now, expires_unix_ms=now + 1000)
        dup = base["models"][0]
        cases = [
            {"protocol": "arcane-cap-v2"}, {"protocol": None}, {"peer_id": ""},
            {"peer_id": "bad\nid"}, {"peer_id": "-flag"}, {"peer_id": 123},
            {"models": []}, {"models": [dup, dict(dup)]}, {"models": "not-a-list"},
            {"models": [{**dup, "model_id": "m2"}, {**dup, "model_id": "m2"}]},
            {"models": [{**dup, "kv_dtype": "int4"}]}, {"models": [{**dup, "kv_dtype": True}]},
            {"models": [{**dup, "max_context": True}]}, {"models": [{**dup, "max_context": 0}]},
            {"models": [{**dup, "max_context": -5}]}, {"models": [{**dup, "max_context": 4.5}]},
            {"models": [{**dup, "quant": ""}]}, {"models": [{**dup, "weight_digest": ""}]},
            {"epoch": True}, {"epoch": -1}, {"epoch": 1.0},
            {"free_vram_bytes": False}, {"free_vram_bytes": -1}, {"free_vram_bytes": 1.5},
            {"lane": "drain"}, {"lane": "IDLE"}, {"transport_mode": "http"},
            {"trust_tier": -1}, {"trust_tier": 3}, {"trust_tier": True},
            {"trust_tier": False}, {"trust_tier": 1.0}, {"trust_tier": "1"},
            {"extra_float": float("nan")}, {"extra_float": float("inf")}, {"extra_float": float("-inf")},
            {"models": [{**dup, "extra": float("nan")}]},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                b.validate_capability_v1({**base, **change}, now_ms=now)

    def test_required_trust_tier_gate(self):
        now = 1_000_000
        c = valid_cap(now_ms=now, expires_unix_ms=now + 1000, trust_tier=1)
        self.assertEqual(b.validate_capability_v1(c, now_ms=now, required_trust_tier=1)["trust_tier"], 1)
        with self.assertRaises(ValueError):
            b.validate_capability_v1(c, now_ms=now, required_trust_tier=0)
        with self.assertRaises(ValueError):
            b.validate_capability_v1({**c, "trust_tier": 2}, now_ms=now, required_trust_tier=1)
        self.assertEqual(b.validate_capability_v1({**c, "trust_tier": 2}, now_ms=now)["trust_tier"], 2)


class BinaryFrameTests(Case):
    def test_crc32c_vector_and_struct(self):
        self.assertEqual(b.crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(b.crc32c(b""), 0)
        self.assertIsInstance(b.crc32c(b"abc"), int)
        self.assertEqual(b.BIN_HEADER_STRUCT.size, 32)

    def test_pack_unpack_roundtrip(self):
        payload = bytes(range(256)) + "🌊".encode()
        packed = b.pack_bin_frame(123456789, 42, payload, lane_kind=b.LANE_BIN, flags=3, max_payload_bytes=4096)
        self.assertEqual(len(packed), 32 + len(payload))
        frame = b.unpack_bin_frame(packed[:32], packed[32:], max_payload_bytes=4096)
        self.assertIsInstance(frame, b.BinFrame)
        self.assertEqual((frame.stream_id, frame.seq, frame.payload, frame.lane_kind, frame.flags),
                         (123456789, 42, payload, b.LANE_BIN, 3))
        self.assertEqual(frame.crc32c, b.crc32c(packed[:28] + payload))
        self.assertIsInstance(frame, b.BinFrame)
        self.assertIsInstance(b.BinFrameError("x"), (b.NinjaP2PError, ValueError))

    def test_single_bit_flip_rejection_header_and_payload(self):
        payload = b"payload-bytes-for-bitflip"
        packed = bytearray(b.pack_bin_frame(7, 5, payload, max_payload_bytes=4096))
        for byte_idx in range(32):
            mutated = bytearray(packed)
            mutated[byte_idx] ^= 0x01
            with self.subTest(header_byte=byte_idx), self.assertRaises(b.BinFrameError):
                b.unpack_bin_frame(bytes(mutated[:32]), bytes(mutated[32:]), max_payload_bytes=4096)
        for byte_idx in range(len(payload)):
            mutated = bytearray(packed)
            mutated[32 + byte_idx] ^= 0x40
            with self.assertRaises(b.BinFrameError):
                b.unpack_bin_frame(bytes(mutated[:32]), bytes(mutated[32:]), max_payload_bytes=4096)

    def test_bad_magic_version_length_and_oversize(self):
        payload = b"hello"
        good = b.pack_bin_frame(1, 0, payload)
        # Recompute CRC after mutating header fields to isolate field checks from CRC checks.
        for magic, version in ((b"XXXX", b.BIN_VERSION), (b"ABIN", 2)):
            hdr = b.BIN_HEADER_STRUCT.pack(magic, version, 0, 1, 0, b.LANE_BIN, len(payload), 0)
            crc = b.crc32c(hdr[:28] + payload)
            hdr = b.BIN_HEADER_STRUCT.pack(magic, version, 0, 1, 0, b.LANE_BIN, len(payload), crc)
            with self.assertRaises(b.BinFrameError):
                b.unpack_bin_frame(hdr, payload)

        for bad_hdr in (good[:31], good[:33] + b"\x00"):
            with self.assertRaises(b.BinFrameError):
                b.unpack_bin_frame(bad_hdr, payload)
        with self.assertRaises(b.BinFrameError):
            b.unpack_bin_frame(good[:32], payload + b"extra")  # payload_len mismatch
        with self.assertRaises(b.BinFrameError):
            b.unpack_bin_frame(good[:32], payload[:3])  # truncated
        with self.assertRaises((b.BinFrameError, ValueError)):
            b.unpack_bin_frame(good[:32], payload, max_payload_bytes=4)
        with self.assertRaises(ValueError):
            b.pack_bin_frame(1, 0, b"12345", max_payload_bytes=4)
        for bad_args in ((True, 0), (-1, 0), (0, True), (0, 2 ** 32)):
            with self.assertRaises(ValueError):
                b.pack_bin_frame(*bad_args, b"x")


class TwoLaneTCPTests(Case):
    def require_tcp(self):
        if not tcp_available:
            self.skipTest("AF_INET sockets unavailable in this environment")

    def test_ctrl_and_bin_roundtrip_and_teardown(self):
        self.require_tcp()
        names_before = {t.name for t in threading.enumerate() if t.name.startswith("arcane-2lane-")}
        srv = b.TwoLaneTCPServer("127.0.0.1", 0, max_payload_bytes=65536)
        try:
            with srv, b.TwoLaneTCPClient(srv) as cli:
                ctrl_msgs = [{"hello": "world", "n": 1, "u": "🌊"}, {"reply": True, "arr": [1, 2, 3]}]
                for msg in ctrl_msgs:
                    cli.send_ctrl(msg)
                    self.assertEqual(srv.recv_ctrl(timeout=2), msg)
                    srv.send_ctrl({"ack": msg})
                    self.assertEqual(cli.recv_ctrl(timeout=2)["ack"], msg)

                for seq in range(4):
                    cli.send_bin(99, seq, f"chunk-{seq}".encode(), flags=seq)
                for seq in range(4):
                    frame = srv.recv_bin(timeout=2)
                    self.assertEqual((frame.stream_id, frame.seq), (99, seq))
                    self.assertEqual(frame.payload, f"chunk-{seq}".encode())
                    self.assertEqual(frame.flags, seq)

                # Auto-assigned outgoing sequence numbers start at 0 and increment.
                cli.send_bin(100, b"auto0")
                cli.send_bin(100, b"auto1")
                f0, f1 = srv.recv_bin(timeout=2), srv.recv_bin(timeout=2)
                self.assertEqual((f0.seq, f1.seq, f1.payload), (0, 1, b"auto1"))

                srv.send_bin(99, 0, b"from-server")
                sf = cli.recv_bin(timeout=2)
                self.assertEqual((sf.stream_id, sf.seq, sf.payload), (99, 0, b"from-server"))
        finally:
            srv.close()
        self.assertEqual(srv._ctrl_listener.fileno(), -1)
        self.assertEqual(srv._bin_listener.fileno(), -1)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            leaked = [
                t for t in threading.enumerate()
                if t.name.startswith("arcane-2lane-") and t.name not in names_before
            ]
            if not leaked:
                break
            time.sleep(0.02)
        self.assertFalse(leaked)

    def test_handler_echo_mode_and_strict_json(self):
        self.require_tcp()
        def handler(item, lane):
            if lane == "ctrl":
                return {"echo": item}
            return b"R:" + item.payload

        with b.TwoLaneTCPServer("localhost", 0, handler=handler) as srv:
            with b.TwoLaneTCPClient(host="127.0.0.1", ctrl_port=srv.port, bin_port=srv.bin_port) as cli:
                cli.send_ctrl({"msg": "ping"})
                self.assertEqual(cli.recv_ctrl(timeout=2), {"echo": {"msg": "ping"}})
                cli.send_bin(5, 0, b"pingbin")
                ef = cli.recv_bin(timeout=2)
                self.assertEqual((ef.stream_id, ef.payload), (5, b"R:pingbin"))
                # Non-finite JSON is rejected locally with allow_nan=False.
                with self.assertRaises(ValueError):
                    cli.send_ctrl({"bad": float("nan")})
                with self.assertRaises(ValueError):
                    cli.send_ctrl({"bad": float("inf")})

    def assert_bin_fails_closed(self, raw_chunks, shutdown_write=False, pre_seq=None, expected_regex=None):
        with b.TwoLaneTCPServer("127.0.0.1", 0, max_payload_bytes=1024) as srv:
            with b.TwoLaneTCPClient(srv) as cli:
                if pre_seq is not None:
                    cli.send_bin(77, pre_seq, b"first-good")
                    self.assertEqual(srv.recv_bin(timeout=2).seq, pre_seq)
                for chunk in raw_chunks:
                    cli.send_bin_raw(chunk)
                if shutdown_write:
                    cli._bin_conn.sock.shutdown(socket.SHUT_WR)
                if expected_regex is not None:
                    with self.assertRaisesRegex(b.BinFrameError, expected_regex):
                        srv.recv_bin(timeout=3)
                else:
                    with self.assertRaises((b.NinjaP2PError, ValueError)):
                        srv.recv_bin(timeout=3)
                # Fail closed: connection was torn down, later frames are not delivered.
                with self.assertRaises(queue.Empty):
                    srv.recv_bin(timeout=0.2)

    def test_bin_negative_fail_closed_cases(self):
        self.require_tcp()
        good = b.pack_bin_frame(77, 0, b"abcdef")

        # Bad magic with valid CRC so only magic check catches it (seq=0 on fresh stream).
        hdr_bad_magic = b.BIN_HEADER_STRUCT.pack(b"ZBIN", 1, 0, 77, 0, b.LANE_BIN, 6, 0)
        hdr_bad_magic = b.BIN_HEADER_STRUCT.pack(
            b"ZBIN", 1, 0, 77, 0, b.LANE_BIN, 6, b.crc32c(hdr_bad_magic[:28] + b"abcdef")
        )
        self.assert_bin_fails_closed([hdr_bad_magic + b"abcdef"], expected_regex="magic")

        # Bad version with valid CRC (seq=0 on fresh stream).
        hdr_bad_ver = b.BIN_HEADER_STRUCT.pack(b"ABIN", 2, 0, 77, 0, b.LANE_BIN, 6, 0)
        hdr_bad_ver = b.BIN_HEADER_STRUCT.pack(
            b"ABIN", 2, 0, 77, 0, b.LANE_BIN, 6, b.crc32c(hdr_bad_ver[:28] + b"abcdef")
        )
        self.assert_bin_fails_closed([hdr_bad_ver + b"abcdef"], expected_regex="version")

        # Bad CRC32C (flip one bit in payload and in header separately, seq=0).
        bad_crc_payload = good[:32] + bytes([good[32] ^ 0x01]) + good[33:]
        self.assert_bin_fails_closed([bad_crc_payload], expected_regex="CRC32C")
        bad_crc_hdr = good[:15] + bytes([good[15] ^ 0x01]) + good[16:]
        with b.TwoLaneTCPServer("127.0.0.1", 0, max_payload_bytes=1024) as srv:
            with b.TwoLaneTCPClient(srv) as cli:
                cli.send_bin_raw(bad_crc_hdr)
                with self.assertRaisesRegex(b.BinFrameError, "CRC32C"):
                    srv.recv_bin(timeout=3)
                with self.assertRaises(queue.Empty):
                    srv.recv_bin(timeout=0.2)

        # Sequence gap (0 then 2, skipping 1) and duplicate seq (0 then 0).
        seq0 = b.pack_bin_frame(77, 0, b"zero")
        seq2 = b.pack_bin_frame(77, 2, b"two")
        self.assert_bin_fails_closed([seq2], pre_seq=0, expected_regex="non-contiguous")
        self.assert_bin_fails_closed([seq0], pre_seq=0, expected_regex="non-contiguous")

        # Oversized payload header (payload_len 2048 > server max 1024); only header is sent,
        # proving server rejects from header alone rather than hanging on payload read.
        oversized = b.pack_bin_frame(77, 0, b"x" * 2048, max_payload_bytes=4096)[:32]
        self.assert_bin_fails_closed([oversized], expected_regex="max_payload_bytes")

        # Truncated payload and truncated header (EOF mid-frame).
        self.assert_bin_fails_closed([good[:32 + 3]], shutdown_write=True, expected_regex="truncated")
        self.assert_bin_fails_closed([good[:19]], shutdown_write=True, expected_regex="truncated")

    def test_client_rejects_corrupt_server_frames_and_ctrl_strict_json(self):
        self.require_tcp()
        with b.TwoLaneTCPServer("127.0.0.1", 0) as srv:
            with b.TwoLaneTCPClient(srv) as cli:
                # Synchronize binary-lane readiness before server initiates send.
                cli.send_bin(1, 0, b"ready")
                self.assertEqual(srv.recv_bin(timeout=2).payload, b"ready")
                good = b.pack_bin_frame(1, 0, b"server-bytes")
                corrupt = good[:10] + bytes([good[10] ^ 0x02]) + good[11:]
                srv.send_bin_raw(corrupt)
                with self.assertRaises(b.NinjaP2PError):
                    cli.recv_bin(timeout=2)

        with b.TwoLaneTCPServer("127.0.0.1", 0) as srv:
            with b.TwoLaneTCPClient(srv) as cli:
                bad_json = b'{"v": NaN}'
                cli.send_ctrl_raw(struct.pack("<I", len(bad_json)) + bad_json)
                with self.assertRaises((ValueError, b.NinjaP2PError)):
                    srv.recv_ctrl(timeout=2)

        # Oversized control length prefix rejected before reading body.
        with b.TwoLaneTCPServer("127.0.0.1", 0, max_ctrl_bytes=128) as srv:
            with b.TwoLaneTCPClient(srv) as cli:
                cli.send_ctrl_raw(struct.pack("<I", 9999))
                with self.assertRaises(b.NinjaP2PError):
                    srv.recv_ctrl(timeout=2)

    def test_non_loopback_bind_and_dial_rejected(self):
        for host in ("0.0.0.0", "192.0.2.10", "10.1.2.3", "example.invalid"):
            with self.subTest(bind_host=host), self.assertRaises(ValueError):
                b.TwoLaneTCPServer(host, 0)
        for host in ("0.0.0.0", "198.51.100.4", "172.16.0.9", "example.invalid"):
            with self.subTest(dial_host=host), self.assertRaises(ValueError):
                b.TwoLaneTCPClient(host, 12345, bin_port=12346)
        with self.assertRaises(ValueError):
            b.TwoLaneTCPServer(listen="0.0.0.0:0")


class HrwRouterTests(Case):
    def test_extract_prefix_key_non_reversible_and_stable(self):
        sys_text = "secret-system-prefix-9182"
        body1 = {"messages": [{"role": "system", "content": sys_text},
                              {"role": "user", "content": "question one"}]}
        body2 = {"messages": [{"role": "system", "content": sys_text},
                              {"role": "user", "content": "question two"}]}
        body3 = {"messages": [{"role": "system", "content": "different prefix"},
                              {"role": "user", "content": "question one"}]}
        k1 = b.extract_prefix_key(body1)
        self.assertEqual(k1, b.extract_prefix_key(json.dumps(body1).encode("utf-8")))
        self.assertEqual(k1, b.extract_prefix_key(body2))
        self.assertEqual(len(k1), 64)
        self.assertTrue(all(ch in "0123456789abcdef" for ch in k1))
        self.assertNotIn(sys_text, k1)
        self.assertNotEqual(k1, sys_text)
        self.assertEqual(k1, hashlib.sha256(sys_text.encode("utf-8")).hexdigest())
        self.assertNotEqual(k1, b.extract_prefix_key(body3))

        self.assertEqual(b.extract_prefix_key({"messages": [{"role": "user", "content": "hi"}]}), "")
        self.assertEqual(b.extract_prefix_key(None), "")
        self.assertEqual(b.extract_prefix_key(b"not json {"), "")
        self.assertEqual(b.extract_prefix_key(b'{"x":NaN}'), "")
        blocks_key = b.extract_prefix_key(
            {"system": [{"type": "text", "text": sys_text}], "messages": []}
        )
        self.assertEqual(blocks_key, k1)

    def peer_list(self):
        return [
            peer(f"p{i}", capability={"trust_tier": (i % 3), "lane": "idle" if i % 2 == 0 else "busy"})
            for i in range(8)
        ]

    def test_select_peer_hrw_determinism_and_stickiness(self):
        peers = self.peer_list()
        pk = b.extract_prefix_key({"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}]})
        first = b.select_peer_hrw(peers, model_id=MODEL, prefix_key=pk, required_trust_tier=2)
        self.assertTrue(first)
        for perm in (list(reversed(peers)), peers[3:] + peers[:3]):
            ranked = b.select_peer_hrw(perm, model_id=MODEL, prefix_key=pk, required_trust_tier=2)
            self.assertEqual([p["streamId"] for p in ranked], [p["streamId"] for p in first])
        # Same prefix -> same top peer across repeated calls (prefix stickiness).
        winner = first[0]["streamId"]
        for _ in range(20):
            self.assertEqual(
                b.select_peer_hrw(peers, model_id=MODEL, prefix_key=pk, required_trust_tier=2)[0]["streamId"],
                winner,
            )

        # Exact ranking formula check.
        expected = sorted(
            first,
            key=lambda p: (
                0 if (p.get("capability", {}).get("lane") == "idle") else 1,
                -b.hrw_score(pk, p["streamId"]),
                p["streamId"],
            ),
        )
        self.assertEqual([p["streamId"] for p in expected], [p["streamId"] for p in first])
        scores = [b.hrw_score(pk, f"node-{i}") for i in range(10)]
        self.assertTrue(all(type(s) is int and 0 <= s < 2 ** 64 for s in scores))

    def test_idle_preference_trust_filters_and_exclusion(self):
        # Find an idle peer with lower HRW than a busy peer: idle must still rank first.
        pk = "a" * 64
        idle_pid = busy_pid = None
        for i in range(60):
            a = f"idle-{i}"
            for j in range(5):
                c = f"busy-{j}-{i}"
                if b.hrw_score(pk, c) > b.hrw_score(pk, a):
                    idle_pid, busy_pid = a, c
                    break
            if idle_pid and busy_pid:
                break
        peers = [
            peer(idle_pid, status="idle", capability={"lane": "idle", "trust_tier": 0}),
            peer(busy_pid, status="busy", capability={"lane": "busy", "trust_tier": 0}),
            peer("tier2", status="idle", capability={"lane": "idle", "trust_tier": 2}),
            peer("tier0", status="busy", capability={"lane": "busy", "trust_tier": 0}),
            peer("draining", status="idle", capability={"lane": "draining", "trust_tier": 0}),
            peer("offline", online=False, status="offline", capability={"trust_tier": 0}),
            peer("expired", status="idle", expires_unix_ms=500, capability={"trust_tier": 0}),
            peer("other-model", models=["other"], capability={"trust_tier": 0}),
        ]
        ranked = b.select_peer_hrw(peers, model_id=MODEL, prefix_key=pk, now_ms=1000)
        ids = [p["streamId"] for p in ranked]
        self.assertEqual(ids[0], idle_pid)
        self.assertIn(busy_pid, ids)
        self.assertLess(ids.index(idle_pid), ids.index(busy_pid))
        self.assertIn("tier0", ids)
        for excluded in ("tier2", "draining", "offline", "expired", "other-model"):
            self.assertNotIn(excluded, ids)

        # Trust tier gates.
        tier1_only = [p["streamId"] for p in b.select_peer_hrw(peers, model_id=MODEL, required_trust_tier=1, now_ms=1000)]
        self.assertIn("tier0", tier1_only)
        self.assertNotIn("tier2", tier1_only)
        tier2_allowed = [p["streamId"] for p in b.select_peer_hrw(peers, model_id=MODEL, required_trust_tier=2, now_ms=1000)]
        self.assertIn("tier2", tier2_allowed)
        only_tier0 = [p["streamId"] for p in b.select_peer_hrw(peers, model_id=MODEL, required_trust_tier=0, now_ms=1000)]
        self.assertTrue(only_tier0)
        self.assertTrue(all(p in (idle_pid, busy_pid, "tier0") for p in only_tier0))

        # Boolean trust_tier is rejected fail-closed.
        bad_tier = [peer("booltier", trust_tier=True)]
        self.assertEqual(b.select_peer_hrw(bad_tier, model_id=MODEL, required_trust_tier=2), [])

        # allow_peers and exclude_peers failover.
        first_id = ids[0]
        after_excl = [p["streamId"] for p in b.select_peer_hrw(
            peers, model_id=MODEL, prefix_key=pk, exclude_peers=frozenset({first_id}), now_ms=1000
        )]
        self.assertNotIn(first_id, after_excl)
        self.assertEqual(after_excl[0], ids[1])
        only_allow = b.select_peer_hrw(
            peers, model_id=MODEL, allow_peers=frozenset({busy_pid}), now_ms=1000
        )
        self.assertEqual([p["streamId"] for p in only_allow], [busy_pid])


class FirstTokenLatchTests(Case):
    def test_latch_primitive_thread_safe(self):
        latch = b.FirstTokenLatch()
        self.assertFalse(latch.latched)
        self.assertTrue(latch.can_retry())
        threads = [threading.Thread(target=latch.latch) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(2)
        self.assertTrue(latch.latched)
        self.assertFalse(latch.can_retry())

    def test_execute_with_latch_pretoken_failover_categories(self):
        for cat in (b.ERR_NOT_STARTED, b.ERR_CAPACITY, b.ERR_TRANSPORT):
            latch = b.FirstTokenLatch()
            attempts = []

            def call_fn(cand, lk):
                attempts.append(cand)
                if cand == "c1":
                    raise b.NinjaP2PError("pre-start refusal", category=cat)
                self.assertFalse(lk.latched)
                lk.latch()
                return f"result-from-{cand}"

            result = latch.execute_with_latch(["c1", "c2", "c3"], call_fn)
            self.assertEqual(result, "result-from-c2")
            self.assertEqual(attempts, ["c1", "c2"])
            self.assertTrue(latch.latched)
            self.assertFalse(latch.can_retry())

        # One-argument call_fn also works.
        out = b.FirstTokenLatch().execute_with_latch(["only"], lambda cand: cand.upper())
        self.assertEqual(out, "ONLY")

    def test_execute_with_latch_post_first_token_never_retries(self):
        latch = b.FirstTokenLatch()
        attempts = []

        def call_fn(cand, lk):
            attempts.append(cand)
            if cand == "c1":
                raise b.NinjaP2PError("transport before byte", category=b.ERR_TRANSPORT)
            lk.latch()  # first byte emitted on c2
            raise b.BinFrameError("CRC32C mismatch after first byte")

        with self.assertRaises(b.NinjaP2PError):
            latch.execute_with_latch(["c1", "c2", "c3"], call_fn)
        self.assertEqual(attempts, ["c1", "c2"])

        # Single candidate latching then failing -> exact attempt count 1.
        latch2 = b.FirstTokenLatch()
        attempts2 = []

        def call_fn2(cand, lk):
            attempts2.append(cand)
            lk.latch()
            raise RuntimeError("connection dropped mid-stream")

        with self.assertRaises(b.NinjaP2PError):
            latch2.execute_with_latch(["p1", "p2"], call_fn2)
        self.assertEqual(attempts2, ["p1"])

        # Non-retryable pre-token errors also do not fail over.
        latch3 = b.FirstTokenLatch()
        attempts3 = []

        def call_fn3(cand, lk):
            attempts3.append(cand)
            raise b.NinjaP2PError("model mismatch", category=b.ERR_MODEL_MISMATCH)

        with self.assertRaises(b.NinjaP2PError):
            latch3.execute_with_latch(["p1", "p2"], call_fn3)
        self.assertEqual(attempts3, ["p1"])

    def test_proxy_pretoken_failover_and_post_token_no_retry(self):
        # Live pre-token transport failure fails over to candidate 2.
        self.arcane()
        self.hub.directory["a"] = peer("a")
        self.provider("b", live=True)
        self.hub.hook = lambda target, frame: (_ for _ in ()).throw(OSError(PROMPT)) if target == "a" else False
        self.proxy()
        self.assertEqual(self.http(obj={"model": MODEL})[0], 200)
        self.assertEqual([d for s, d, _ in self.hub.sent if s == "client"], ["a", "b"])

    def test_proxy_latch_enforced_in_failover_loop(self):
        self.hub.directory = {"a": peer("a"), "b": peer("b")}
        self.proxy()

        # 1) Real transport.dm() pre-token capacity refusal on candidate a fails over to b (503).
        calls = []

        def hook_cap(target, frame):
            calls.append(target)
            if target == "a":
                raise b.NinjaP2PError("capacity refusal", category=b.ERR_CAPACITY)
            env = response(frame["req_id"], '{"from":"b"}', status=200,
                           headers={"Content-Type": "application/json"})
            self.client.inbox.put(native(target, env, True))
            return True

        self.hub.hook = hook_cap
        code, _, raw = self.http(obj={"model": MODEL})
        self.assertEqual((code, json.loads(raw)["from"]), (200, "b"))
        self.assertEqual(calls, ["a", "b"])
        self.assertFalse(self.proxy_bridge._pending)

        # 2) Post-first-token failure on candidate a (latched) stops with 502 and never tries b.
        calls.clear()

        def fake_post(pid, *args, **kwargs):
            calls.append(pid)
            kwargs["latch"].latch()
            raise b.BinFrameError("post-first-byte CRC failure")

        self.proxy_bridge._execute_via_peer = fake_post
        self.error(self.http(obj={"model": MODEL}), 502)
        self.assertEqual(calls, ["a"])

    def test_proxy_live_partial_stream_failure_no_candidate2_attempt(self):
        self.hub.directory = {"a": peer("a"), "b": peer("b")}

        def hook(target, frame):
            if target == "a":
                partial = response(
                    frame["req_id"], "data: first\n\n", done=False,
                    headers={"Content-Type": "text/event-stream"},
                )
                self.client.inbox.put(native("a", partial, True))
            return True  # swallow all requests; candidate a never sends final chunk

        self.hub.hook = hook
        self.proxy(timeout_s=0.6)
        code, _, _ = self.http(obj={"model": MODEL, "stream": True})
        self.assertEqual(code, 502)
        self.assertEqual([d for s, d, _ in self.hub.sent if s == "client"], ["a"])


class HonestWarningsAndTier2Tests(Case):
    def test_health_and_peers_surface_non_suppressible_warnings(self):
        self.hub.directory["a"] = peer("a")
        self.proxy(allow_peers=["a"])
        code, _, raw = self.http("/health", method="GET")
        self.assertEqual(code, 200)
        doc = b.strict_json_loads(raw)
        self.assertEqual(doc["status"], "ok")
        self.assertEqual(doc["privacy_warning"], b.PRIVACY_WARNING)
        self.assertEqual(doc["relay_warning"], b.RELAY_WARNING)

        code, _, raw2 = self.http("/v1/p2p/peers", method="GET")
        self.assertEqual(code, 200)
        doc2 = b.strict_json_loads(raw2)
        self.assertEqual(doc2["privacy_warning"], b.PRIVACY_WARNING)
        self.assertEqual(doc2["relay_warning"], b.RELAY_WARNING)
        self.assertEqual(doc2["peer_count"], 1)
        self.assertEqual(doc2["data"][0]["id"], "a")

    def test_tier2_gate_fails_closed_without_opt_in_and_opens_with_it(self):
        self.hub.directory["pub"] = peer("pub", trust_tier=2)
        self.hub.directory["pub2"] = peer("pub2", capability={"trust_tier": 2})

        def hook(target, frame):
            reply = native(target, response(frame["req_id"], "tier2-served"), True)
            for name, n in self.hub.nodes.items():
                if name.startswith("client"):
                    n.inbox.put(reply)
            return True

        self.hub.hook = hook

        def start_px(tag, **kw):
            node = self.hub.node(f"client-{tag}")
            opts = dict(peer_id=node.peer_id, listen="127.0.0.1:0", max_frame_bytes=LIMIT,
                        timeout_s=2, poll_interval_s=0.05)
            px = b.ProxyBridge(transport=node, **{**opts, **kw})
            th = self.launch(px.run, px.stop)
            self.assertTrue(node.started.wait(2))

            def call(path=CHAT, method="POST"):
                body = json.dumps({"model": MODEL}).encode() if method == "POST" else None
                conn = http.client.HTTPConnection("127.0.0.1", px.bind_port, timeout=5)
                try:
                    conn.request(method, path, body=body)
                    with conn.getresponse() as r:
                        return r.status, r.read()
                finally:
                    conn.close()

            return node, px, call, th

        # 1) Auto mode without opt-in: tier-2 peers excluded from selection.
        node1, _, call1, _ = start_px("auto-off")
        self.assertEqual(call1()[0], 503)
        self.assertFalse([s for s, _, _ in self.hub.sent if s == node1.peer_id])

        # 2) Fixed tier-2 peer without opt-in: blocked fail-closed (403), zero dms sent.
        node2, _, call2, _ = start_px("fixed-off", peer="pub", allow_peers=["pub", "pub2"])
        self.assertEqual(call2()[0], 403)
        self.assertEqual(call2("/v1/models", "GET")[0], 403)
        self.assertFalse([s for s, _, _ in self.hub.sent if s == node2.peer_id])

        # 3) With explicit opt-in flag on ProxyBridge: tier-2 peer is selectable and serves.
        node3, _, call3, _ = start_px("opt-in", peer="pub", allow_peers=["pub"],
                                      accept_tier2_privacy_warning=True)
        self.assertEqual(call3(), (200, b"tier2-served"))
        self.assertTrue([s for s, d, _ in self.hub.sent if s == node3.peer_id and d == "pub"])

    def test_cli_flag_and_startup_warning_logging(self):
        parser = b.build_arg_parser()
        base = ["--proxy", "--env-file", "env.cfg", "--id", "me"]
        self.assertIs(parser.parse_args(base).accept_tier2_privacy_warning, False)
        self.assertIs(parser.parse_args(base + ["--accept-tier2-privacy-warning"]).accept_tier2_privacy_warning, True)

        with mock.patch.object(b, "_load_bridge_env", return_value={"NINJA_ROOM": ROOM}), \
             mock.patch.object(b, "ProxyBridge") as pb:
            pb.return_value.serve_forever.return_value = None
            self.assertEqual(b.main(base + ["--accept-tier2-privacy-warning"]), 0)
            self.assertIs(pb.call_args.kwargs["accept_tier2_privacy_warning"], True)
        logs = self.log.getvalue()
        self.assertIn(b.PRIVACY_WARNING, logs)
        self.assertIn(b.RELAY_WARNING, logs)


class Phase2V2AuditRegressions(Case):
    def require_tcp(self):
        probe = None
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            probe.bind(("127.0.0.1", 0))
        except OSError as exc:
            self.skipTest(f"loopback TCP unavailable: {exc}")
        finally:
            if probe is not None:
                probe.close()

    def test_concurrent_send_bin_and_rejected_send_preserve_seq(self):
        self.require_tcp()
        with b.TwoLaneTCPServer("127.0.0.1", 0, max_payload_bytes=64) as srv:
            with b.TwoLaneTCPClient(srv, max_payload_bytes=64) as cli:
                # Rejected sends (oversized and falsy non-bytes) must not advance out_seq.
                with self.assertRaises(ValueError):
                    cli.send_bin(9, None, b"x" * 128)
                for bad_payload in ("", 0, []):
                    with self.assertRaises(ValueError):
                        cli.send_bin(9, None, bad_payload)
                with self.assertRaises(ValueError):
                    cli.send_bin("not-an-int", None, b"ok")

                # Concurrent auto-seq sends on stream 9 must arrive strictly contiguous 0..N-1.
                total = 24
                errs = []

                def worker():
                    try:
                        cli.send_bin(9, None, b"p")
                    except Exception as exc:
                        errs.append(exc)

                threads = [threading.Thread(target=worker) for _ in range(total)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(5)
                self.assertEqual(errs, [])
                seen = [srv.recv_bin(timeout=2).seq for _ in range(total)]
                self.assertEqual(seen, list(range(total)))

    def test_handler_binframe_and_bytes_share_out_seq(self):
        self.require_tcp()
        toggle = [0]

        def on_bin(frame):
            idx = toggle[0]
            toggle[0] += 1
            if idx == 0:
                return b.BinFrame(stream_id=frame.stream_id, seq=0, payload=b"f0")
            return b"f1"

        with b.TwoLaneTCPServer("127.0.0.1", 0, on_bin=on_bin) as srv:
            with b.TwoLaneTCPClient(srv) as cli:
                cli.send_bin(3, 0, b"a")
                cli.send_bin(3, 1, b"b")
                r0 = cli.recv_bin(timeout=2)
                r1 = cli.recv_bin(timeout=2)
                self.assertEqual([(r0.seq, r0.payload), (r1.seq, r1.payload)], [(0, b"f0"), (1, b"f1")])

    def test_callback_mode_over_512_messages_no_deadlock_and_clean_close(self):
        self.require_tcp()
        count = 600
        seen = [0]
        done = threading.Event()

        def on_ctrl(msg):
            seen[0] += 1
            if seen[0] == count:
                done.set()
            return {"ack": msg["i"]}

        srv = b.TwoLaneTCPServer("127.0.0.1", 0, on_ctrl=on_ctrl).start()
        try:
            with b.TwoLaneTCPClient(srv) as cli:
                for i in range(count):
                    cli.send_ctrl({"i": i})
                    ack = cli.recv_ctrl(timeout=3)
                    self.assertEqual(ack, {"ack": i})
                self.assertTrue(done.wait(3))
        finally:
            t0 = time.monotonic()
            srv.close()
            self.assertLess(time.monotonic() - t0, 2.5)

    def test_post_execution_overflow_and_bad_error_code_never_replay(self):
        attempts = []

        class MockTransport:
            def __init__(self, status, body):
                self.status = status
                self.body = body
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                attempts.append(pid)
                resp = response(frame["req_id"], self.body, status=self.status)
                self.px._handle_incoming(pid, resp, None)

        # 1) 200 response exceeding max_response_bytes must latch and NOT replay on b.
        t1 = MockTransport(200, "x" * 200)
        t1.px = b.ProxyBridge(transport=t1, max_response_bytes=64)
        st1, _, raw1 = t1.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual(st1, 502)
        self.assertEqual(json.loads(raw1)["error"]["code"], b.ERR_WORKER_FAILED)
        self.assertEqual(len(attempts), 1)

        # Verify FirstTokenLatch is latched directly on oversized 200 response.
        lk = b.FirstTokenLatch()
        t1_direct = MockTransport(200, "x" * 200)
        t1_direct.px = b.ProxyBridge(transport=t1_direct, max_response_bytes=64)
        st1d, _, raw1d = t1_direct.px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', False, {}, latch=lk)
        self.assertEqual(st1d, 502)
        self.assertEqual(json.loads(raw1d)["error"]["code"], b.ERR_WORKER_FAILED)
        self.assertTrue(lk.latched)

        # 2) 502 with ERR_CAPACITY (legacy/misclassified overflow) or ERR_WORKER_FAILED must NOT replay.
        for code in (b.ERR_CAPACITY, b.ERR_WORKER_FAILED):
            attempts.clear()
            err_json = b.openai_error_body("failed", "server_error", code).decode()
            t = MockTransport(502, err_json)
            t.px = b.ProxyBridge(transport=t, max_response_bytes=1024)
            st, _, _ = t.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
            self.assertEqual(st, 502)
            self.assertEqual(len(attempts), 1)

        # 3) Structured non-string error code in 502 JSON must not raise TypeError.
        attempts.clear()
        t3 = MockTransport(502, json.dumps({"error": {"code": ["bad"]}}))
        t3.px = b.ProxyBridge(transport=t3, max_response_bytes=1024)
        st3, _, _ = t3.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual(st3, 502)
        self.assertEqual(len(attempts), 1)

        # 4) Empty 503 must NOT replay.
        attempts.clear()
        t4 = MockTransport(503, "")
        t4.px = b.ProxyBridge(transport=t4, max_response_bytes=1024)
        st4, _, _ = t4.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual(st4, 503)
        self.assertEqual(len(attempts), 1)

    def test_tier2_gate_fail_closed_missing_error_stale_and_models_filter(self):
        # Missing fixed peer -> 403 fail closed.
        class EmptyTransport:
            def __init__(self, fail=False, rows=None):
                self.fail = fail
                self.rows = rows if rows is not None else []
                self.dms = []

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                if self.fail:
                    raise RuntimeError("directory down")
                return list(self.rows)

            def dm(self, pid, frame):
                self.dms.append(pid)

        t_miss = EmptyTransport(rows=[])
        px_miss = b.ProxyBridge(peer="ghost", transport=t_miss)
        st, _, _ = px_miss.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st, t_miss.dms), (403, []))

        t_err = EmptyTransport(fail=True)
        px_err = b.ProxyBridge(peer="a", transport=t_err)
        st, _, _ = px_err.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st, t_err.dms), (403, []))

        # Stale cache bypass: peer flips tier 1 -> tier 2 immediately after caching.
        t_flip = EmptyTransport(rows=[peer("a", trust_tier=1)])
        px_flip = b.ProxyBridge(peer="a", transport=t_flip)
        px_flip.refresh_peers(force=True)
        t_flip.rows = [peer("a", trust_tier=2)]
        st, _, _ = px_flip.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st, t_flip.dms), (403, []))

        # Auto-mode /v1/models omits tier-2 peer models when opt-in is False.
        t_auto = EmptyTransport(rows=[peer("pub", models=["secret-m"], trust_tier=2)])
        px_auto = b.ProxyBridge(transport=t_auto)
        st_m, _, raw_m = px_auto.handle_local_request("GET", "/v1/models", b"", {})
        self.assertEqual(st_m, 200)
        self.assertEqual(json.loads(raw_m)["data"], [])

    def test_lone_surrogate_and_prefix_sticky_proxy_routing(self):
        # Unpaired surrogates rejected/handled safely without UnicodeEncodeError.
        self.assertEqual(b.extract_prefix_key(b'{"system":"\\ud800"}'), "")
        self.assertEqual(b.extract_prefix_key({"system": "ok", "bad": float("nan")}), "")
        cap = b.build_capability_v1("p1", [MODEL], now_ms=1000)
        cap["note"] = "\ud800"
        with self.assertRaises(ValueError):
            b.validate_capability_v1(cap, now_ms=1000)
        with self.assertRaises(ValueError):
            b.build_capability_v1("p1", MODEL, now_ms=1000)

        # Prefix-sticky HRW stays pinned to the same worker even after EWMA updates.
        self.hub.directory = {"a": peer("a"), "b": peer("b"), "c": peer("c")}
        px = b.ProxyBridge(transport=self.hub.node("client-hrw"))
        body = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": "shared-sys"}]}).encode()
        pk = b.extract_prefix_key(body)
        first = px._ranked_candidates(MODEL, set(), prefix_key=pk)
        px._update_ewma(first[0], 9999.0)
        second = px._ranked_candidates(MODEL, set(), prefix_key=pk)
        self.assertEqual(first[0], second[0])

    def test_v3_duplicate_peer_conflicts_and_trust_layers_pure(self):
        class ListTransport:
            def __init__(self, rows):
                self.rows = rows
                self.dms = []

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return list(self.rows)

            def dm(self, pid, frame):
                self.dms.append(pid)

        now = int(time.time() * 1000)

        # 1) Positive freshest-winner case (both orders): newer epoch=2 tier=1 beats older epoch=1 tier=2.
        p_t2_old = peer("alpha", capability={"epoch": 1, "trust_tier": 2, "lane": "idle"})
        p_t1_new = peer("alpha", capability={"epoch": 2, "trust_tier": 1, "lane": "idle"})
        for rows in ([p_t2_old, p_t1_new], [p_t1_new, p_t2_old]):
            got = b.select_peer_hrw(rows, model_id=MODEL, prefix_key="k", required_trust_tier=1, now_ms=now)
            self.assertEqual([g["streamId"] for g in got], ["alpha"])

        # 2) Duplicate peer_id in BOTH orders: newer epoch=2 tier=2 beats older epoch=1 tier=1.
        p_t1_old = peer("alpha", capability={"epoch": 1, "trust_tier": 1, "lane": "idle"})
        p_t2_new = peer("alpha", capability={"epoch": 2, "trust_tier": 2, "lane": "idle"})
        for rows in ([p_t1_old, p_t2_new], [p_t2_new, p_t1_old]):
            t = ListTransport(rows)
            px = b.ProxyBridge(peer="alpha", transport=t)
            st, _, _ = px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
            self.assertEqual((st, t.dms), (403, []))
            self.assertEqual(b.select_peer_hrw(rows, model_id=MODEL, prefix_key="k", required_trust_tier=1, now_ms=now), [])
            px_auto = b.ProxyBridge(transport=t)
            self.assertEqual(json.loads(px_auto.handle_local_request("GET", "/v1/models", b"", {})[2])["data"], [])

        # Equal-freshness conflict -> fail closed (403 + excluded from HRW & /v1/models).
        p_eq1 = peer("alpha", capability={"epoch": 5, "trust_tier": 1, "lane": "idle"})
        p_eq2 = peer("alpha", capability={"epoch": 5, "trust_tier": 2, "lane": "idle"})
        for rows in ([p_eq1, p_eq2], [p_eq2, p_eq1]):
            t = ListTransport(rows)
            px = b.ProxyBridge(peer="alpha", transport=t)
            st, _, _ = px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
            self.assertEqual((st, t.dms), (403, []))
            self.assertEqual(b.select_peer_hrw(rows, model_id=MODEL, prefix_key="k", required_trust_tier=1, now_ms=now), [])
            px_auto = b.ProxyBridge(transport=t)
            self.assertEqual(json.loads(px_auto.handle_local_request("GET", "/v1/models", b"", {})[2])["data"], [])

        # Older idle record must NOT survive newer draining record.
        p_idle_old = peer("alpha", capability={"epoch": 1, "trust_tier": 1, "lane": "idle"})
        p_drain_new = peer("alpha", capability={"epoch": 2, "trust_tier": 1, "lane": "draining"})
        for rows in ([p_idle_old, p_drain_new], [p_drain_new, p_idle_old]):
            self.assertEqual(b.select_peer_hrw(rows, model_id=MODEL, prefix_key="k", required_trust_tier=1, now_ms=now), [])

        # 3) Coherent cross-layer freshness: (9, T+10)+(8, T+100) must NOT synthesize (9, T+100) to beat (9, T+50).
        r_split_t1 = {
            "streamId": "gamma",
            "online": True,
            "epoch": 9,
            "expires_unix_ms": now + 10000,
            "trust_tier": 1,
            "models": [MODEL],
            "capability": {"epoch": 8, "expires_unix_ms": now + 100000, "trust_tier": 1, "lane": "idle"},
        }
        r_coh_t2 = {
            "streamId": "gamma",
            "online": True,
            "epoch": 9,
            "expires_unix_ms": now + 50000,
            "trust_tier": 2,
            "models": [MODEL],
            "capability": {"epoch": 9, "expires_unix_ms": now + 50000, "trust_tier": 2, "lane": "idle"},
        }
        for rows in ([r_split_t1, r_coh_t2], [r_coh_t2, r_split_t1]):
            self.assertEqual(b.select_peer_hrw(rows, model_id=MODEL, required_trust_tier=1, now_ms=now), [])

        # 4) Equal-freshness nested v1 peer_id mismatch rejected in BOTH orders + fixed peer + opt-in.
        v1_ok = b.build_capability_v1("alpha", [MODEL], epoch=7, expires_unix_ms=now + 60000, now_ms=now)
        v1_evil = b.build_capability_v1("beta", [MODEL], epoch=7, expires_unix_ms=now + 60000, now_ms=now)
        r_v1_ok = {"streamId": "alpha", "online": True, "capability": v1_ok}
        r_v1_evil = {"streamId": "alpha", "online": True, "capability": v1_evil}
        for rows in ([r_v1_ok, r_v1_evil], [r_v1_evil, r_v1_ok]):
            self.assertEqual(b.select_peer_hrw(rows, model_id=MODEL, required_trust_tier=1, now_ms=now), [])
            t_opt = ListTransport(rows)
            px_opt = b.ProxyBridge(peer="alpha", transport=t_opt, accept_tier2_privacy_warning=True)
            self.assertEqual(px_opt.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], 403)
            self.assertEqual(t_opt.dms, [])
        t_single_evil = ListTransport([r_v1_evil])
        px_single = b.ProxyBridge(peer="alpha", transport=t_single_evil, accept_tier2_privacy_warning=True)
        self.assertEqual(px_single.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], 403)
        self.assertEqual(t_single_evil.dms, [])

        # 5) Unvalidated sibling layer cannot override validated v1 lane/models in HRW OR non-prefix routing.
        v1_drain = b.build_capability_v1("alpha", [MODEL], lane="draining", epoch=1, expires_unix_ms=now + 60000, now_ms=now)
        r_sib = {"streamId": "alpha", "online": True, "capability": v1_drain, "capabilities": {"lane": "idle", "models": ["fake-m"]}}
        self.assertEqual(b.select_peer_hrw([r_sib], model_id="fake-m", now_ms=now), [])
        self.assertEqual(b.select_peer_hrw([r_sib], model_id=MODEL, now_ms=now), [])

        v1_busy = b.build_capability_v1("alpha", [MODEL], lane="busy", epoch=1, expires_unix_ms=now + 60000, now_ms=now)
        r_sib_busy = {"streamId": "alpha", "online": True, "capability": v1_busy, "capabilities": {"lane": "idle", "models": ["fake-m"]}}
        r_beta_idle = {"streamId": "beta", "online": True, "capability": b.build_capability_v1("beta", [MODEL], lane="idle", epoch=1, expires_unix_ms=now + 60000, now_ms=now)}
        px_sib = b.ProxyBridge(transport=ListTransport([r_sib_busy, r_beta_idle]), model_filter=MODEL)
        self.assertEqual(px_sib._ranked_candidates("fake-m", set(), prefix_key=""), [])
        self.assertEqual(px_sib._ranked_candidates(MODEL, set(), prefix_key=""), ["beta", "alpha"])
        self.assertEqual(px_sib._ranked_candidates(MODEL, set(), prefix_key="k"), ["beta", "alpha"])

        # 5b) Per-layer lane/work.lane equal-freshness conflicts fail closed in BOTH orders.
        for rec_idle, rec_drain in (
            (
                {"streamId": "alpha", "online": True, "lane": "idle", "models": [MODEL], "capability": {"epoch": 3, "lane": "idle", "trust_tier": 1}},
                {"streamId": "alpha", "online": True, "lane": "draining", "models": [MODEL], "capability": {"epoch": 3, "lane": "idle", "trust_tier": 1}},
            ),
            (
                {"streamId": "alpha", "online": True, "work": {"lane": "idle"}, "models": [MODEL], "capability": {"epoch": 3, "lane": "idle", "trust_tier": 1}},
                {"streamId": "alpha", "online": True, "work": {"lane": "draining"}, "models": [MODEL], "capability": {"epoch": 3, "lane": "idle", "trust_tier": 1}},
            ),
            (
                {"streamId": "alpha", "online": True, "models": [MODEL], "capability": {"epoch": 3, "lane": "idle", "trust_tier": 1}, "capabilities": {"epoch": 3, "lane": "idle", "trust_tier": 1}},
                {"streamId": "alpha", "online": True, "models": [MODEL], "capability": {"epoch": 3, "lane": "draining", "trust_tier": 1}, "capabilities": {"epoch": 3, "lane": "idle", "trust_tier": 1}},
            ),
        ):
            for rows in ([rec_idle, rec_drain], [rec_drain, rec_idle]):
                self.assertEqual(b.select_peer_hrw(rows, model_id=MODEL, prefix_key="pk", now_ms=now), [])

        # 5c) Fixed-peer _tier2_gate_error rejects conflicting v1 lists, expired outer expiry, and sibling draining even with opt-in.
        v1_m1 = b.build_capability_v1("alpha", ["m1"], epoch=2, expires_unix_ms=now + 60000, now_ms=now)
        v1_m2 = b.build_capability_v1("alpha", ["m2"], epoch=2, expires_unix_ms=now + 60000, now_ms=now)
        r_conflict_v1 = {"streamId": "alpha", "online": True, "capability": v1_m1, "capabilities": v1_m2}
        r_expired_outer = {"streamId": "alpha", "online": True, "expires_unix_ms": 1, "capability": v1_m1}
        for bad_fixed in (r_conflict_v1, r_expired_outer, r_sib):
            t_bf = ListTransport([bad_fixed])
            px_bf = b.ProxyBridge(peer="alpha", transport=t_bf, accept_tier2_privacy_warning=True)
            self.assertEqual(px_bf.handle_local_request("POST", CHAT, b'{"model":"m1"}', {})[0], 403)
            self.assertEqual(t_bf.dms, [])

        # 5d) NinjaP2PError falsy/non-string supplied categories default to ERR_WORKER_FAILED (not ERR_TRANSPORT).
        self.assertEqual(b.NinjaP2PError("none").category, b.ERR_TRANSPORT)
        for bad_cat in ([], {}, False, 0, ""):
            self.assertEqual(b.NinjaP2PError("bad", category=bad_cat).category, b.ERR_WORKER_FAILED)

        # 6) Conflicting trust_tier across outer/statusDetail/capability, malformed statusDetail, non-Mapping capability.
        conflict_outer = peer("beta", trust_tier=2, capability={"trust_tier": 1, "lane": "idle"})
        conflict_sd = peer(
            "beta",
            statusDetail=json.dumps({"trust_tier": 2, "lane": "idle"}),
            capability={"trust_tier": 1, "lane": "idle"},
        )
        malformed_sd = peer("beta", statusDetail="{bad")
        bad_cap_type = peer("beta", capability='{"trust_tier": 2}')
        for rec in (conflict_outer, conflict_sd, malformed_sd, bad_cap_type):
            t = ListTransport([rec])
            px = b.ProxyBridge(peer="beta", transport=t)
            self.assertEqual(px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], 403)
            self.assertEqual(t.dms, [])
            self.assertEqual(b.select_peer_hrw([rec], model_id=MODEL, required_trust_tier=1, now_ms=now), [])

        # 7) Empty cap["models"] = [] shadows stale p["models"].
        r_empty_m = peer("alpha", models=["stale"], capability={"models": [], "lane": "idle"})
        t_em = ListTransport([r_empty_m])
        self.assertEqual(json.loads(b.ProxyBridge(transport=t_em).handle_local_request("GET", "/v1/models", b"", {})[2])["data"], [])
        self.assertEqual(b.select_peer_hrw([r_empty_m], model_id="stale", now_ms=now), [])

        # 8) build_capability_v1 rejects Mapping; ProxyBridge rejects non-bool opt-in; timeout ceiling enforced.
        with self.assertRaises(ValueError):
            b.build_capability_v1("p1", {"model_a": 1, "model_b": 2}, now_ms=1000)
        with self.assertRaises(ValueError):
            b.ProxyBridge(accept_tier2_privacy_warning="false")
        with self.assertRaises(ValueError):
            b.TwoLaneTCPClient("127.0.0.1", 12345, bin_port=12346, timeout=1e100)
        with self.assertRaises(ValueError):
            b.TwoLaneTCPClient("127.0.0.1", 12345, bin_port=12346, timeout=10 ** 400)

        # 9) Lone-surrogate peer_id rejected centrally.
        bad_pid = peer("\ud800", capability={"trust_tier": 1, "lane": "idle"})
        self.assertIsNone(b._peer_id_of(bad_pid))
        self.assertEqual(b.select_peer_hrw([bad_pid], model_id=MODEL, prefix_key="pk", now_ms=now), [])

        # 10) Malformed NinjaP2PError.category from dm() is terminal ERR_WORKER_FAILED (no replay).
        dm_calls = []

        class BadCatTransport:
            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("p1"), peer("p2")]

            def dm(self, pid, frame):
                dm_calls.append(pid)
                err = b.NinjaP2PError("weird")
                err.category = ["unhashable"]
                raise err

        px_bc = b.ProxyBridge(transport=BadCatTransport())
        st_bc, _, raw_bc = px_bc.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st_bc, json.loads(raw_bc)["error"]["code"], dm_calls), (502, b.ERR_WORKER_FAILED, ["p1"]))

        # 11) End-to-end prefix stickiness through handle_local_request after EWMA penalty.
        sent_order = []

        class StickyTransport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("p1"), peer("p2"), peer("p3")]

            def dm(self, pid, frame):
                sent_order.append(pid)
                self.px._handle_incoming(pid, response(frame["req_id"], '{"ok":true}', status=200), None)

        st_t = StickyTransport()
        st_t.px = b.ProxyBridge(transport=st_t)
        req_body = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": "sys-pin-v3"}]}).encode()
        self.assertEqual(st_t.px.handle_local_request("POST", CHAT, req_body, {})[0], 200)
        first_worker = sent_order[-1]
        st_t.px._update_ewma(first_worker, 50000.0)
        self.assertEqual(st_t.px.handle_local_request("POST", CHAT, req_body, {})[0], 200)
        self.assertEqual(sent_order[-1], first_worker)

    def test_v4_two_client_queue_routing_turnover_and_pool_membership(self):
        self.require_tcp()
        # Queue-mode two-client reply routing: recv_*_from routes each reply to its own client,
        # ambiguous conn=None fails closed, cross-server conn rejected, and legacy implicit send
        # fails closed after client A disconnects leaving client B connected.
        with b.TwoLaneTCPServer("127.0.0.1", 0) as srv, b.TwoLaneTCPServer("127.0.0.1", 0) as srv2:
            with b.TwoLaneTCPClient(srv) as cli_a, b.TwoLaneTCPClient(srv) as cli_b, b.TwoLaneTCPClient(srv2) as cli_other:
                cli_a.send_ctrl({"who": "A"})
                cli_b.send_ctrl({"who": "B"})
                msg1, conn1 = srv.recv_ctrl_from(timeout=2)
                msg2, conn2 = srv.recv_ctrl_from(timeout=2)
                self.assertIsNot(conn1, conn2)
                with self.assertRaises(b.NinjaP2PError):
                    srv.send_ctrl({"oops": True})
                srv.send_ctrl({"reply_for": msg1["who"]}, conn=conn1)
                srv.send_ctrl({"reply_for": msg2["who"]}, conn=conn2)
                self.assertEqual(cli_a.recv_ctrl(timeout=2), {"reply_for": "A"})
                self.assertEqual(cli_b.recv_ctrl(timeout=2), {"reply_for": "B"})

                cli_a.send_bin(10, 0, b"binA")
                cli_b.send_bin(10, 0, b"binB")
                f1, bc1 = srv.recv_bin_from(timeout=2)
                f2, bc2 = srv.recv_bin_from(timeout=2)
                self.assertIsNot(bc1, bc2)
                with self.assertRaises(b.NinjaP2PError):
                    srv.send_bin(10, 0, b"ambig")
                srv.send_bin(10, 0, b"ack:" + f1.payload, conn=bc1)
                srv.send_bin(10, 0, b"ack:" + f2.payload, conn=bc2)
                self.assertEqual(cli_a.recv_bin(timeout=2).payload, b"ack:binA")
                self.assertEqual(cli_b.recv_bin(timeout=2).payload, b"ack:binB")

                # Cross-server conn must be rejected by _send_conn pool membership check.
                cli_other.send_ctrl({"other": 1})
                _, other_conn = srv2.recv_ctrl_from(timeout=2)
                with self.assertRaises(b.NinjaP2PError):
                    srv.send_ctrl({"spoof": True}, conn=other_conn)

        # Disconnect turnover: capture conn_a and conn_b deterministically, close A, verify B is
        # sole live conn, then assert implicit send_ctrl() remains rejected due to _lane_turnover.
        with b.TwoLaneTCPServer("127.0.0.1", 0) as srv:
            cli_a = b.TwoLaneTCPClient(srv).connect()
            cli_b = b.TwoLaneTCPClient(srv).connect()
            try:
                cli_a.send_ctrl({"from": "A"})
                cli_b.send_ctrl({"from": "B"})
                got = {}
                for _ in range(2):
                    m, c = srv.recv_ctrl_from(timeout=2)
                    got[m["from"]] = c
                conn_a, conn_b = got["A"], got["B"]
                self.assertIsNot(conn_a, conn_b)
                cli_a.close()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    with srv._lock:
                        alive = [c for c in srv._ctrl_conns if not c.closed]
                    if conn_a.closed and len(alive) == 1 and alive[0] is conn_b:
                        break
                    time.sleep(0.01)
                with srv._lock:
                    alive = [c for c in srv._ctrl_conns if not c.closed]
                self.assertTrue(conn_a.closed)
                self.assertEqual(len(alive), 1)
                self.assertIs(alive[0], conn_b)
                with self.assertRaises(b.NinjaP2PError):
                    srv.send_ctrl({"reply_to_A": True})
                # Control lane rejects non-Mapping payloads locally before transmitting.
                with self.assertRaises(ValueError):
                    cli_b.send_ctrl([1, 2])
                with self.assertRaises(ValueError):
                    srv.send_ctrl("not-an-object", conn=conn_b)
            finally:
                cli_a.close()
                cli_b.close()

    def test_v6_partial_chunk_envelope_category_and_surrogate_hygiene(self):
        # 1) Partial KIND_CHUNK received before dm() transport error -> latch latched, 502 ERR_WORKER_FAILED, no replay.
        attempts = []

        class ChunkInterruptTransport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                attempts.append(pid)
                full = response(frame["req_id"], "first-token " + ("x" * 12000), status=200)
                chunks = b.encode_envelope_frames(full, LIMIT)
                self.assert_chunks = len(chunks)
                # Deliver only the first fragment (incomplete reassembly) then raise transport error.
                self.px._handle_incoming(pid, chunks[0], None)
                raise b.NinjaP2PError("link dropped mid-chunks", category=b.ERR_TRANSPORT)

        ct = ChunkInterruptTransport()
        ct.px = b.ProxyBridge(transport=ct, max_frame_bytes=LIMIT)
        lk = b.FirstTokenLatch()
        st, _, raw = ct.px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', True, {}, latch=lk)
        self.assertGreater(ct.assert_chunks, 1)
        self.assertEqual((st, json.loads(raw)["error"]["code"]), (502, b.ERR_WORKER_FAILED))
        self.assertTrue(lk.latched)
        self.assertEqual(attempts, ["a"])

        # Same invariant end-to-end through handle_local_request (must NOT try candidate b).
        attempts.clear()
        st_e2e, _, raw_e2e = ct.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st_e2e, json.loads(raw_e2e)["error"]["code"], attempts), (502, b.ERR_WORKER_FAILED, ["a"]))

        # 2) Real ProviderBridge._response_error_obj disagreeing shapes (body code retryable, envelope category terminal)
        # AND reverse shape (code terminal, category retryable) must ALL prohibit retry.
        for status, env_err, lying_code in (
            (502, b._response_error_obj(502, b.openai_error_body("boom", "server_error", b.ERR_TRANSPORT).decode(), b.ERR_WORKER_FAILED), b.ERR_TRANSPORT),
            (504, b._response_error_obj(504, b.openai_error_body("late", "timeout_error", b.ERR_TRANSPORT).decode(), b.ERR_DEADLINE), b.ERR_TRANSPORT),
            (503, b._response_error_obj(503, b.openai_error_body("bad", "server_error", b.ERR_CAPACITY).decode(), b.ERR_WORKER_FAILED), b.ERR_CAPACITY),
            (502, {"code": b.ERR_WORKER_FAILED, "category": b.ERR_TRANSPORT}, b.ERR_TRANSPORT),
        ):
            attempts.clear()

            class EnvCatTransport:
                def __init__(self, st_code, err_obj, b_code):
                    self.px = None
                    self.st_code = st_code
                    self.err_obj = err_obj
                    self.b_code = b_code

                def start(self):
                    pass

                def stop(self):
                    pass

                def peers(self):
                    return [peer("a"), peer("b")]

                def dm(self, pid, frame):
                    attempts.append(pid)
                    lying_body = b.openai_error_body("boom", "server_error", self.b_code).decode()
                    resp = {
                        "v": 1,
                        "kind": b.KIND_RESP,
                        "req_id": frame["req_id"],
                        "status": self.st_code,
                        "headers": {"content-type": "application/json"},
                        "body": lying_body,
                        "error": self.err_obj,
                    }
                    self.px._handle_incoming(pid, resp, None)

            et = EnvCatTransport(status, env_err, lying_code)
            et.px = b.ProxyBridge(transport=et)
            st_e, _, _ = et.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
            self.assertEqual((st_e, attempts), (status, ["a"]))

        # 2b) Multi-frame done=False terminal error persists into done=True omitting "error".
        attempts.clear()

        class MultiFrameErrTransport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                attempts.append(pid)
                self.px._handle_incoming(pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": frame["req_id"],
                    "status": 502, "done": False, "body": "",
                    "error": {"code": b.ERR_WORKER_FAILED, "category": b.ERR_WORKER_FAILED},
                }, None)
                self.px._handle_incoming(pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": frame["req_id"],
                    "status": 502, "done": True,
                    "body": b.openai_error_body("boom", "server_error", b.ERR_TRANSPORT).decode(),
                }, None)

        mft = MultiFrameErrTransport()
        mft.px = b.ProxyBridge(transport=mft)
        self.assertEqual((mft.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], attempts), (502, ["a"]))

        # 2b2) Direct _normalize_envelope_error_category + incomplete error objects + explicit error:null on 502.
        self.assertEqual(
            b.ProxyBridge._normalize_envelope_error_category({"code": b.ERR_TRANSPORT, "category": b.ERR_DEADLINE}),
            b.ERR_DEADLINE,
        )
        for bad_err in (
            {"code": b.ERR_TRANSPORT},
            {"category": b.ERR_TRANSPORT},
            {"code": b.ERR_TRANSPORT, "category": None},
            {},
            "transport_error",
            None,
        ):
            self.assertEqual(b.ProxyBridge._normalize_envelope_error_category(bad_err), b.ERR_WORKER_FAILED)
        for err_obj in ({"code": b.ERR_TRANSPORT}, {"category": b.ERR_TRANSPORT}, None):
            attempts.clear()
            et_inc = EnvCatTransport(502, err_obj, b.ERR_TRANSPORT)
            et_inc.px = b.ProxyBridge(transport=et_inc)
            self.assertEqual((et_inc.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], attempts), (502, ["a"]))

        # 2b3) done=False worker_failed followed by dm() transport error -> 502 ERR_WORKER_FAILED, zero replay.
        attempts.clear()

        class DoneFalseThenDmErrTransport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                attempts.append(pid)
                self.px._handle_incoming(pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": frame["req_id"],
                    "status": 502, "done": False, "body": "",
                    "error": {"code": b.ERR_WORKER_FAILED, "category": b.ERR_WORKER_FAILED},
                }, None)
                raise b.NinjaP2PError("link lost", category=b.ERR_TRANSPORT)

        dft = DoneFalseThenDmErrTransport()
        dft.px = b.ProxyBridge(transport=dft)
        st_df, _, raw_df = dft.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st_df, json.loads(raw_df)["error"]["code"], attempts), (502, b.ERR_WORKER_FAILED, ["a"]))

        # 2b4) done=False 502 capacity followed by done=True 503 capacity -> zero replay (status flip veto).
        attempts.clear()

        class StatusFlip502To503Transport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                attempts.append(pid)
                self.px._handle_incoming(pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": frame["req_id"],
                    "status": 502, "done": False, "body": "",
                    "error": {"code": b.ERR_CAPACITY, "category": b.ERR_CAPACITY},
                }, None)
                self.px._handle_incoming(pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": frame["req_id"],
                    "status": 503, "done": True,
                    "body": b.openai_error_body("busy", "server_error", b.ERR_CAPACITY).decode(),
                    "error": {"code": b.ERR_CAPACITY, "category": b.ERR_CAPACITY},
                }, None)

        sft = StatusFlip502To503Transport()
        sft.px = b.ProxyBridge(transport=sft)
        self.assertEqual((sft.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], attempts), (503, ["a"]))

        # 2c) Incomplete KIND_CHUNK followed by standalone retryable 502 ERR_TRANSPORT -> zero replay + latched.
        attempts.clear()

        class ChunkThen502Transport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                attempts.append(pid)
                full = response(frame["req_id"], "first-token " + ("x" * 12000), status=200)
                chunks = b.encode_envelope_frames(full, LIMIT)
                self.px._handle_incoming(pid, chunks[0], None)
                self.px._handle_incoming(pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": frame["req_id"],
                    "status": 502, "done": True,
                    "body": b.openai_error_body("boom", "server_error", b.ERR_TRANSPORT).decode(),
                }, None)

        c5 = ChunkThen502Transport()
        c5.px = b.ProxyBridge(transport=c5, max_frame_bytes=LIMIT)
        lk_c5 = b.FirstTokenLatch()
        st_c5, _, _ = c5.px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', False, {}, latch=lk_c5)
        self.assertEqual((st_c5, lk_c5.latched), (502, True))
        attempts.clear()
        c5_e2e = ChunkThen502Transport()
        c5_e2e.px = b.ProxyBridge(transport=c5_e2e, max_frame_bytes=LIMIT)
        self.assertEqual((c5_e2e.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], attempts), (502, ["a"]))

        # 2c2) Failed chunk reassembly (invalid JSON on final fragment) & invalid single chunk -> standalone 502 never replays.
        for mode in ("bad_json_final", "invalid_v2_single"):
            attempts.clear()

            class BadChunkThen502Transport:
                def __init__(self, m):
                    self.px = None
                    self.m = m

                def start(self):
                    pass

                def stop(self):
                    pass

                def peers(self):
                    return [peer("a"), peer("b")]

                def dm(self, pid, frame):
                    attempts.append(pid)
                    rid = frame["req_id"]
                    if self.m == "bad_json_final":
                        self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": "c1", "chunk_index": 0, "chunk_total": 2, "data": "{bad"}, None)
                        self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": "c1", "chunk_index": 1, "chunk_total": 2, "data": "json}"}, None)
                    else:
                        self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": "c1", "chunk_index": 0, "chunk_total": 1, "data": json.dumps({"v": 2, "req_id": rid})}, None)
                    self.px._handle_incoming(pid, {
                        "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                        "status": 502, "done": True,
                        "body": b.openai_error_body("boom", "server_error", b.ERR_TRANSPORT).decode(),
                    }, None)

            bct = BadChunkThen502Transport(mode)
            bct.px = b.ProxyBridge(transport=bct, max_frame_bytes=LIMIT)
            self.assertEqual((bct.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], attempts), (502, ["a"]))

        # 2d) Partial KIND_CHUNK followed by timeout -> 502 ERR_WORKER_FAILED, latch latched.
        class ChunkTimeoutTransport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                full = response(frame["req_id"], "first-token " + ("x" * 12000), status=200)
                chunks = b.encode_envelope_frames(full, LIMIT)
                self.px._handle_incoming(pid, chunks[0], None)

        ctt = ChunkTimeoutTransport()
        ctt.px = b.ProxyBridge(transport=ctt, max_frame_bytes=LIMIT, timeout_s=0.5)
        lk_t = b.FirstTokenLatch()
        st_t, _, raw_t = ctt.px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', True, {}, latch=lk_t)
        self.assertEqual((st_t, json.loads(raw_t)["error"]["code"], lk_t.latched), (502, b.ERR_WORKER_FAILED, True))

        # 3) Lone-surrogate singular model / models excluded safely from /v1/models, and lone-surrogate
        # NinjaP2PError.category raised through handle_local_request normalizes to ERR_WORKER_FAILED with zero replay.
        sm_calls = []

        class SurrogateModelTransport:
            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [
                    {"streamId": "s1", "online": True, "model": "\ud800", "capability": {"lane": "idle", "trust_tier": 1}},
                    {"streamId": "s2", "online": True, "models": ["\ud800", "good-m"], "capability": {"lane": "idle", "trust_tier": 1}},
                    {"streamId": "s3", "online": True, "models": ["good-m"], "capability": {"lane": "idle", "trust_tier": 1}},
                ]

            def dm(self, pid, frame):
                sm_calls.append(pid)
                err = b.NinjaP2PError("bad")
                err.category = "\ud800"
                raise err

        sm_px = b.ProxyBridge(transport=SurrogateModelTransport())
        st_m, _, raw_m = sm_px.handle_local_request("GET", "/v1/models", b"", {})
        self.assertEqual((st_m, [x["id"] for x in json.loads(raw_m)["data"]]), (200, ["good-m"]))
        st_sm, _, raw_sm = sm_px.handle_local_request("POST", CHAT, b'{"model":"good-m"}', {})
        self.assertEqual((st_sm, json.loads(raw_sm)["error"]["code"], sm_calls), (502, b.ERR_WORKER_FAILED, ["s2"]))
        self.assertEqual(b.NinjaP2PError("x", category="\ud800").category, b.ERR_WORKER_FAILED)

    def test_v9_rejected_frames_empty_200_transitions_and_clean_multichunk(self):
        # 1) Rejected matching frame (oversized chunk / lone-surrogate resp) -> zero replay.
        for bad_kind in ("oversized_chunk", "surrogate_resp"):
            attempts = []

            class BadFrameTransport:
                def __init__(self, k):
                    self.px = None
                    self.k = k

                def start(self):
                    pass

                def stop(self):
                    pass

                def peers(self):
                    return [peer("a"), peer("b")]

                def dm(self, pid, frame):
                    attempts.append(pid)
                    rid = frame["req_id"]
                    if self.k == "oversized_chunk":
                        self.px._handle_incoming(pid, {
                            "v": 1, "kind": b.KIND_CHUNK, "req_id": rid,
                            "chunk_id": "big", "chunk_index": 0, "chunk_total": 1,
                            "data": "x" * (LIMIT + 200),
                        }, None)
                    else:
                        self.px._handle_incoming(pid, {
                            "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                            "status": 200, "body": "\ud800",
                        }, None)
                    raise b.NinjaP2PError("drop", category=b.ERR_TRANSPORT)

            bf = BadFrameTransport(bad_kind)
            bf.px = b.ProxyBridge(transport=bf, max_frame_bytes=LIMIT)
            st, _, raw = bf.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
            self.assertEqual((st, json.loads(raw)["error"]["code"], attempts), (502, b.ERR_WORKER_FAILED, ["a"]))

        # 2) Empty non-final 200 (done=False, body="") followed by dm() error OR retryable 502 -> zero replay.
        for follow in ("dm_err", "retryable_502"):
            attempts = []

            class Empty200Transport:
                def __init__(self, f):
                    self.px = None
                    self.f = f

                def start(self):
                    pass

                def stop(self):
                    pass

                def peers(self):
                    return [peer("a"), peer("b")]

                def dm(self, pid, frame):
                    attempts.append(pid)
                    rid = frame["req_id"]
                    self.px._handle_incoming(pid, {
                        "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                        "status": 200, "done": False, "body": "",
                    }, None)
                    if self.f == "dm_err":
                        raise b.NinjaP2PError("drop", category=b.ERR_TRANSPORT)
                    self.px._handle_incoming(pid, {
                        "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                        "status": 502, "done": True,
                        "body": b.openai_error_body("boom", "server_error", b.ERR_TRANSPORT).decode(),
                        "error": {"code": b.ERR_TRANSPORT, "category": b.ERR_TRANSPORT},
                    }, None)

            e2 = Empty200Transport(follow)
            e2.px = b.ProxyBridge(transport=e2)
            st, _, _ = e2.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
            self.assertEqual((st, attempts), (502, ["a"]))
            lk_e2 = b.FirstTokenLatch()
            st_e2d, _, _ = e2.px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', False, {}, latch=lk_e2)
            self.assertEqual((st_e2d, lk_e2.latched), (502, True))

        # 3) 502 -> 504 transport_error status flip -> zero replay (first_error_status veto).
        attempts = []

        class Flip502To504Transport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                attempts.append(pid)
                rid = frame["req_id"]
                self.px._handle_incoming(pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                    "status": 502, "done": False, "body": "",
                    "error": {"code": b.ERR_TRANSPORT, "category": b.ERR_TRANSPORT},
                }, None)
                self.px._handle_incoming(pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                    "status": 504, "done": True,
                    "body": b.openai_error_body("late", "timeout_error", b.ERR_TRANSPORT).decode(),
                    "error": {"code": b.ERR_TRANSPORT, "category": b.ERR_TRANSPORT},
                }, None)

        f54 = Flip502To504Transport()
        f54.px = b.ProxyBridge(transport=f54)
        self.assertEqual((f54.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], attempts), (504, ["a"]))

        # 4) Failed chunk reassembly followed by a genuine multi-fragment KIND_CHUNK retryable 502 -> zero replay.
        attempts = []

        class FailReasmThenChunk502:
            def __init__(self):
                self.px = None
                self.chunk_count = 0

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                attempts.append(pid)
                rid = frame["req_id"]
                self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": "bad", "chunk_index": 0, "chunk_total": 1, "data": "{notjson"}, None)
                good_502 = {
                    "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                    "status": 502, "done": True,
                    "body": json.dumps({
                        "error": {"message": "boom", "type": "server_error", "param": None, "code": b.ERR_TRANSPORT},
                        "pad": "p" * 6000,
                    }),
                    "error": {"code": b.ERR_TRANSPORT, "category": b.ERR_TRANSPORT},
                }
                chunks = b.encode_envelope_frames(good_502, LIMIT)
                self.chunk_count = len(chunks)
                assert len(chunks) > 1 and all(ch["kind"] == b.KIND_CHUNK for ch in chunks)
                for ch in chunks:
                    self.px._handle_incoming(pid, ch, None)

        frc = FailReasmThenChunk502()
        frc.px = b.ProxyBridge(transport=frc, max_frame_bytes=LIMIT)
        self.assertEqual((frc.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})[0], attempts), (502, ["a"]))
        self.assertGreater(frc.chunk_count, 1)

        # 5) Valid multi-chunk 200 completes cleanly with envelope_error_present=False, retry_vetoed=True, and 502->200 is rejected.
        class ValidMultiChunk200:
            def __init__(self):
                self.px = None
                self.chunk_count = 0

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a")]

            def dm(self, pid, frame):
                full = response(frame["req_id"], "ok-" + ("z" * 12000), status=200)
                chunks = b.encode_envelope_frames(full, LIMIT)
                self.chunk_count = len(chunks)
                assert len(chunks) > 1 and all(ch["kind"] == b.KIND_CHUNK for ch in chunks)
                for ch in chunks:
                    self.px._handle_incoming(pid, ch, None)

        vmc = ValidMultiChunk200()
        vmc.px = b.ProxyBridge(transport=vmc, max_frame_bytes=LIMIT)
        meta = {}
        st_v, _, _ = vmc.px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', False, {}, out_meta=meta)
        self.assertGreater(vmc.chunk_count, 1)
        self.assertEqual((st_v, meta.get("envelope_error_present"), meta.get("retry_vetoed")), (200, False, True))

        e52_attempts = []

        class Err502Then200:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                e52_attempts.append(pid)
                rid = frame["req_id"]
                self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_RESP, "req_id": rid, "status": 502, "done": False, "body": "err"}, None)
                self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_RESP, "req_id": rid, "status": 200, "done": True, "body": "ok"}, None)

        e52 = Err502Then200()
        e52.px = b.ProxyBridge(transport=e52)
        st_52, _, raw_52 = e52.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st_52, json.loads(raw_52)["error"]["code"], e52_attempts), (502, b.ERR_WORKER_FAILED, ["a"]))

    def test_v10_interleaved_chunk_rejections_malformed_kind_and_bool_v(self):
        def make_retryable_502_chunks(rid, pad=6000):
            good_502 = {
                "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                "status": 502, "done": True,
                "body": json.dumps({
                    "error": {"message": "boom", "type": "server_error", "param": None, "code": b.ERR_TRANSPORT},
                    "pad": "r" * pad,
                }),
                "error": {"code": b.ERR_TRANSPORT, "category": b.ERR_TRANSPORT},
            }
            chunks = b.encode_envelope_frames(good_502, LIMIT)
            self.assertGreater(len(chunks), 1)
            self.assertTrue(all(ch["kind"] == b.KIND_CHUNK for ch in chunks))
            return chunks

        # 1) Interleaved open chunk group c1 + rejected c2 / corrupted c1 before c1 completes -> zero replay.
        for case in ("bad_json_c2", "bad_inner_req_id_c2", "bad_meta_c2", "conflict_dup_c1", "total_mismatch_c1", "max_bytes_c2"):
            attempts = []
            dm_errors = []

            class InterleavedChunkTransport:
                def __init__(self, c):
                    self.px = None
                    self.c = c

                def start(self):
                    pass

                def stop(self):
                    pass

                def peers(self):
                    return [peer("a"), peer("b")]

                def dm(self, pid, frame):
                    attempts.append(pid)
                    rid = frame["req_id"]
                    try:
                        if pid == "b":
                            self.px._handle_incoming(pid, response(rid, "unexpected-replay", status=200), None)
                            return
                        chunks = make_retryable_502_chunks(rid, pad=5000 if self.c == "max_bytes_c2" else 6000)
                        # Open c1 with frag 0.
                        self.px._handle_incoming(pid, chunks[0], None)
                        cid = chunks[0]["chunk_id"]
                        total = chunks[0]["chunk_total"]
                        if self.c == "bad_json_c2":
                            self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": "c2", "chunk_index": 0, "chunk_total": 1, "data": "{notjson"}, None)
                        elif self.c == "bad_inner_req_id_c2":
                            self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": "c2", "chunk_index": 0, "chunk_total": 1, "data": json.dumps({"v": 1, "kind": b.KIND_RESP, "req_id": "other-req", "status": 502, "body": ""})}, None)
                        elif self.c == "bad_meta_c2":
                            self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": "c2", "chunk_index": 2, "chunk_total": 2, "data": "x"}, None)
                        elif self.c == "conflict_dup_c1":
                            self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": cid, "chunk_index": 0, "chunk_total": total, "data": "TAMPERED"}, None)
                        elif self.c == "total_mismatch_c1":
                            self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": cid, "chunk_index": 1, "chunk_total": total + 1, "data": "x"}, None)
                        elif self.c == "max_bytes_c2":
                            self.px._handle_incoming(pid, {"v": 1, "kind": b.KIND_CHUNK, "req_id": rid, "chunk_id": "c2", "chunk_index": 0, "chunk_total": 2, "data": "y" * 3900}, None)
                        # Complete remaining c1 fragments as a retryable 502 ERR_TRANSPORT.
                        for ch in chunks[1:]:
                            self.px._handle_incoming(pid, ch, None)
                    except BaseException as exc:
                        dm_errors.append(exc)
                        raise

            orig_reasm = b.ChunkReassembler
            created_reasm = []

            def make_small_reasm(*a, **kw):
                inst = orig_reasm(*a, **{**kw, "max_bytes": 5400})
                created_reasm.append(inst)
                return inst

            ctx = (
                mock.patch.object(b, "ChunkReassembler", make_small_reasm)
                if case == "max_bytes_c2"
                else mock.patch.dict(os.environ, {}, clear=False)
            )
            with ctx:
                it = InterleavedChunkTransport(case)
                it.px = b.ProxyBridge(transport=it, max_frame_bytes=LIMIT, timeout_s=0.6)
                st, _, _ = it.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
            self.assertEqual(dm_errors, [])
            self.assertEqual((case, st, attempts), (case, 502, ["a"]))
            if case == "max_bytes_c2":
                self.assertEqual(len(created_reasm), 1)
                self.assertGreater(created_reasm[0].purge_count, 0)
                self.assertGreater(created_reasm[0].reject_count, 0)
                self.assertFalse(created_reasm[0].has_groups())

        # 2) Positive control: open c1 + byte-identical duplicate retransmit of frag 0 + remaining frags -> clean failover a -> b.
        dup_attempts = []

        class IdenticalDupChunk502Transport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                dup_attempts.append(pid)
                rid = frame["req_id"]
                if pid == "a":
                    chunks = make_retryable_502_chunks(rid)
                    self.px._handle_incoming(pid, chunks[0], None)
                    self.px._handle_incoming(pid, dict(chunks[0]), None)  # identical retransmit
                    for ch in chunks[1:]:
                        self.px._handle_incoming(pid, ch, None)
                else:
                    self.px._handle_incoming(pid, response(rid, "served-by-b", status=200), None)

        idt = IdenticalDupChunk502Transport()
        idt.px = b.ProxyBridge(transport=idt, max_frame_bytes=LIMIT)
        st_id, _, raw_id = idt.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st_id, raw_id, dup_attempts), (200, b"served-by-b", ["a", "b"]))

        # 3) Native iter_envelope_items preserves matching req_id responses with kind=None / kind=42
        # (both payload dict and payload.result dict) -> vetoed, zero replay on subsequent retryable 502.
        for bad_kind in (None, 42):
            for wrap in ("payload", "result", "args"):
                attempts = []
                nb_errors = []

                class NativeBadKindTransport:
                    def __init__(self, bk, w):
                        self.px = None
                        self.bk = bk
                        self.w = w

                    def start(self):
                        pass

                    def stop(self):
                        pass

                    def peers(self):
                        return [peer("a"), peer("b")]

                    def dm(self, pid, frame):
                        attempts.append(pid)
                        rid = frame["req_id"]
                        try:
                            bad_msg = {"v": 1, "kind": self.bk, "req_id": rid, "status": 200, "body": "x"}
                            if self.w == "payload":
                                env = {"from": {"streamId": pid}, "type": "command_response", "payload": bad_msg}
                            elif self.w == "result":
                                env = {"from": {"streamId": pid}, "type": "command_response", "payload": {"result": bad_msg}}
                            else:
                                env = {"from": {"streamId": pid}, "type": "command", "payload": {"args": bad_msg}}
                            good_502 = {
                                "from": {"streamId": pid},
                                "type": "command_response",
                                "payload": {
                                    "result": {
                                        "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                                        "status": 502, "done": True,
                                        "body": b.openai_error_body("boom", "server_error", b.ERR_TRANSPORT).decode(),
                                        "error": {"code": b.ERR_TRANSPORT, "category": b.ERR_TRANSPORT},
                                    }
                                },
                            }
                            items = list(b.iter_envelope_items([env, good_502]))
                            assert len(items) == 2
                            for sender, msg, mt in items:
                                self.px._handle_incoming(sender, msg, mt)
                        except BaseException as exc:
                            nb_errors.append(exc)
                            raise

                nbt = NativeBadKindTransport(bad_kind, wrap)
                nbt.px = b.ProxyBridge(transport=nbt)
                st_nb, _, _ = nbt.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
                self.assertEqual(nb_errors, [])
                self.assertEqual((bad_kind, wrap, st_nb, attempts), (bad_kind, wrap, 502, ["a"]))

        # 4) Direct _accept_response_envelope with bool v=True alone vetoes a subsequent clean retryable 502.
        bv_attempts = []

        class BoolVRetryable502Transport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a"), peer("b")]

            def dm(self, pid, frame):
                bv_attempts.append(pid)
                rid = frame["req_id"]
                self.px._accept_response_envelope(rid, pid, {"v": True, "kind": b.KIND_RESP, "req_id": rid, "status": 200, "body": "ok"})
                self.px._accept_response_envelope(rid, pid, {
                    "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                    "status": 502, "done": True,
                    "body": b.openai_error_body("boom", "server_error", b.ERR_TRANSPORT).decode(),
                    "error": {"code": b.ERR_TRANSPORT, "category": b.ERR_TRANSPORT},
                })

        bvt = BoolVRetryable502Transport()
        bvt.px = b.ProxyBridge(transport=bvt)
        st_bv, _, _ = bvt.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
        self.assertEqual((st_bv, bv_attempts), (502, ["a"]))
        meta_bv = {}
        st_bvd, _, _ = bvt.px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', False, {}, out_meta=meta_bv)
        self.assertEqual((st_bvd, meta_bv.get("retry_vetoed")), (502, True))

        # 4b) out_meta["retry_vetoed"] stays True even when pr.response comes from _make_error_envelope (oversized 200).
        class Oversized200MetaTransport:
            def __init__(self):
                self.px = None

            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a")]

            def dm(self, pid, frame):
                rid = frame["req_id"]
                self.px._accept_response_envelope(rid, pid, {"v": 1, "kind": b.KIND_RESP, "req_id": rid, "status": 200, "done": True, "body": "x" * 200})

        ovt = Oversized200MetaTransport()
        ovt.px = b.ProxyBridge(transport=ovt, max_response_bytes=64)
        meta_ov = {}
        st_ov, _, _ = ovt.px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', False, {}, out_meta=meta_ov)
        self.assertEqual((st_ov, meta_ov.get("retry_vetoed")), (502, True))

    def test_v11_direct_envelope_wrapper_aliases_and_locked_validation(self):
        # 1) Direct protocol envelopes carrying wrapper-like keys (`message` dict or chunk `payload` alias)
        # must still be yielded by iter_envelope_items and veto replay on a subsequent retryable 502.
        for case in ("resp_with_message_dict", "missing_kind_with_message_dict", "chunk_payload_alias"):
            attempts = []
            errs = []

            class DirectEnvelopeAliasTransport:
                def __init__(self, c):
                    self.px = None
                    self.c = c

                def start(self):
                    pass

                def stop(self):
                    pass

                def peers(self):
                    return [peer("a"), peer("b")]

                def dm(self, pid, frame):
                    attempts.append(pid)
                    rid = frame["req_id"]
                    try:
                        if pid == "b":
                            self.px._handle_incoming(pid, response(rid, "unexpected-replay", status=200), None)
                            return
                        if self.c == "resp_with_message_dict":
                            direct = {
                                "from": {"streamId": pid}, "v": 1, "kind": b.KIND_RESP,
                                "req_id": rid, "status": 200, "done": False, "body": "data: first\n\n",
                                "message": {"role": "assistant"},
                            }
                        elif self.c == "missing_kind_with_message_dict":
                            direct = {
                                "from": {"streamId": pid}, "v": 1,
                                "req_id": rid, "status": 200, "done": False, "body": "data: first\n\n",
                                "message": {},
                            }
                        else:
                            pieces = b.encode_envelope_frames(response(rid, "first-" + ("a" * 4000), status=200), 1024)
                            direct = dict(pieces[0])
                            direct["from"] = pid
                            direct["payload"] = direct.pop("data")
                        retry_502 = {
                            "from": pid,
                            "type": "command_response",
                            "payload": {
                                "result": {
                                    "v": 1, "kind": b.KIND_RESP, "req_id": rid,
                                    "status": 502, "done": True,
                                    "body": b.openai_error_body("boom", "server_error", b.ERR_TRANSPORT).decode(),
                                    "error": {"code": b.ERR_TRANSPORT, "category": b.ERR_TRANSPORT},
                                }
                            },
                        }
                        items = list(b.iter_envelope_items([direct, retry_502]))
                        assert len(items) == 2
                        for sender, msg, mt in items:
                            self.px._handle_incoming(sender, msg, mt)
                    except BaseException as exc:
                        errs.append(exc)
                        raise

            dt = DirectEnvelopeAliasTransport(case)
            dt.px = b.ProxyBridge(transport=dt, max_frame_bytes=LIMIT, timeout_s=0.5)
            st, _, _ = dt.px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'","stream":true}', {})
            self.assertEqual(errs, [])
            self.assertEqual((case, st, attempts), (case, 502, ["a"]))

        # 2) _handle_incoming must hold _pending_lock while running _valid_frame so a concurrent
        # dm() exception cannot pop req_id between validation and correlation.
        class LockCheckTransport:
            def start(self):
                pass

            def stop(self):
                pass

            def peers(self):
                return [peer("a")]

            def dm(self, pid, frame):
                pass

        px = b.ProxyBridge(transport=LockCheckTransport(), max_frame_bytes=LIMIT)
        rid = "lock-check-1"
        pr = b.PendingRequest(req_id=rid, peer_id="a", created=time.monotonic())
        with px._pending_lock:
            px._pending[rid] = pr

        seen_locked = []
        orig_valid = b._valid_frame

        def spy_valid(msg, limit):
            seen_locked.append(px._pending_lock.locked())
            return orig_valid(msg, limit)

        with mock.patch.object(b, "_valid_frame", spy_valid):
            px._handle_incoming("a", {"v": 1, "kind": b.KIND_RESP, "req_id": rid, "status": 200, "body": "ok"}, None)
        self.assertEqual(seen_locked, [True])
        self.assertTrue(pr.done.is_set())

        # Also verify lock contention: while another thread holds _pending_lock (e.g., dm() exception cleanup),
        # _handle_incoming does not invoke _valid_frame before acquiring _pending_lock and popping req_id.
        rid2 = "lock-race-2"
        pr2 = b.PendingRequest(req_id=rid2, peer_id="a", created=time.monotonic())
        with px._pending_lock:
            px._pending[rid2] = pr2
        seen_race = []
        entered_thread = threading.Event()

        def call_incoming():
            entered_thread.set()
            px._handle_incoming("a", {"v": 1, "kind": b.KIND_RESP, "req_id": rid2, "status": 200, "body": "late"}, None)

        with mock.patch.object(b, "_valid_frame", lambda msg, limit: (seen_race.append(px._pending_lock.locked()), orig_valid(msg, limit))[1]):
            with px._pending_lock:
                th = threading.Thread(target=call_incoming)
                th.start()
                self.assertTrue(entered_thread.wait(1))
                time.sleep(0.05)
                self.assertEqual(seen_race, [])
                px._pending.pop(rid2, None)
            th.join(1)
        self.assertFalse(th.is_alive())
        self.assertEqual(seen_race, [])
        self.assertFalse(pr2.done.is_set())

    def test_v12_dm_timeout_never_replays_while_spawn_error_fails_over(self):
        import subprocess

        # Subtest A: production SubprocessNinjaP2PTransport + ProxyBridge + ProviderBridge.
        def run_cli_case(mode):
            hub = Hub()
            node_client = hub.node("client")
            providers = {}
            exec_peers = []
            dm_targets = []
            poll_started = threading.Event()
            lock = threading.Lock()

            def make_upstream(name):
                def upstream(target, method, path, body, headers, timeout_s, max_bytes):
                    with lock:
                        exec_peers.append(name)
                    return 200, {"content-type": "application/json"}, json.dumps({"served_by": name}).encode()
                return upstream

            for name in ("a", "b"):
                hub.directory[name] = peer(name)
                pn = hub.node(name)
                prov = b.ProviderBridge(arcane_url="http://127.0.0.1:8080", peer_id=name, allow_peers=["client"], transport=pn, max_frame_bytes=LIMIT)
                providers[name] = (pn, prov)

            with tempfile.TemporaryDirectory() as sdir:
                cli = b.SubprocessNinjaP2PTransport(
                    peer_id="client",
                    state_dir=sdir,
                    ninja_p2p_bin="fake-ninja-p2p",
                    timeout_s=1.0,
                    zero_archive=False,
                )

                def fake_run(cmd, **kw):
                    sub = cmd[1]
                    if sub == "peers":
                        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"peers": [peer("a"), peer("b")]}))
                    if sub == "read":
                        poll_started.set()
                        items = []
                        while True:
                            try:
                                items.append(node_client.inbox.get_nowait())
                            except queue.Empty:
                                break
                        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"messages": items}))
                    if sub == "dm":
                        target = cmd[2]
                        frame = json.loads(cmd[3])
                        with lock:
                            dm_targets.append(target)
                        if mode == "spawn" and target == "a":
                            raise FileNotFoundError("ninja-p2p missing")
                        _, prov = providers[target]
                        with mock.patch.object(b, "_http_call_loopback", make_upstream(target)):
                            prov.handle_envelope("client", frame)
                        if mode == "timeout" and target == "a":
                            raise subprocess.TimeoutExpired(cmd, 1.0)
                        return subprocess.CompletedProcess(cmd, 0, stdout="{}")
                    return subprocess.CompletedProcess(cmd, 0, stdout="{}")

                px = b.ProxyBridge(transport=cli, peer_id="client", poll_interval_s=0.05, timeout_s=0.6)
                with mock.patch.object(b.subprocess, "run", side_effect=fake_run):
                    try:
                        px.start_background()
                        self.assertTrue(poll_started.wait(2))
                        st, _, raw = px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
                    finally:
                        px.stop()
                        for _, prov in providers.values():
                            prov.stop()
                return st, json.loads(raw), dm_targets, exec_peers

        st_to, body_to, dm_to, exec_to = run_cli_case("timeout")
        self.assertEqual((st_to, body_to["error"]["code"], dm_to, exec_to), (504, b.ERR_DEADLINE, ["a"], ["a"]))

        st_sp, body_sp, dm_sp, exec_sp = run_cli_case("spawn")
        self.assertEqual((st_sp, body_sp["served_by"], dm_sp, exec_sp), (200, "b", ["a", "b"], ["b"]))

        # Subtest B: custom transport raising raw TimeoutError / subprocess.TimeoutExpired -> 504 ERR_DEADLINE, no replay, latched.
        for exc_obj in (TimeoutError("send timed out"), subprocess.TimeoutExpired("dm", 1.0)):
            attempts = []

            class RawTimeoutTransport:
                def __init__(self, e):
                    self.e = e

                def start(self):
                    pass

                def stop(self):
                    pass

                def peers(self):
                    return [peer("a"), peer("b")]

                def dm(self, pid, frame):
                    attempts.append(pid)
                    raise self.e

            rt = RawTimeoutTransport(exc_obj)
            px = b.ProxyBridge(transport=rt)
            st, _, raw = px.handle_local_request("POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', {})
            self.assertEqual((st, json.loads(raw)["error"]["code"], attempts), (504, b.ERR_DEADLINE, ["a"]))
            lk = b.FirstTokenLatch()
            attempts.clear()
            st_d, _, raw_d = px._execute_via_peer("a", "POST", CHAT, b'{"model":"' + MODEL.encode() + b'"}', False, {}, latch=lk)
            self.assertEqual((st_d, json.loads(raw_d)["error"]["code"], lk.latched, attempts), (504, b.ERR_DEADLINE, True, ["a"]))


if __name__ == "__main__":
    unittest.main()
