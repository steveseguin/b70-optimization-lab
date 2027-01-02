"""Offline tests. Only ephemeral loopback listeners and a temporary fake CLI."""
import base64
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

        self.hub.hook = hook
        self.proxy(peer="a", max_response_bytes=4)
        for _ in range(4):
            self.error(self.http(obj={}), 502)

    def test_pending_cap_and_prompt_shutdown(self):
        entered = threading.Event()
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
        self.assertEqual(set(doc), {"object", "mode", "peer_count", "data"})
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


if __name__ == "__main__":
    unittest.main()
