"""Live audio through b70d and an isolated primary worker over loopback HTTP."""
from contextlib import closing
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from .b70_cli import daemon
else:
    from b70_cli import daemon


SESSIONS = "/v1/audio/live/sessions"
ORIGIN = "https://example.org"


class LiveAudioProxyTests(unittest.TestCase):
    def listen(self, handler):
        listener = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=listener.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(listener.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(listener.shutdown)
        return listener.server_port

    def setUp(self):
        self.received = []
        self.reply = 200, b'{"session_id":"s","turn_id":"t","seq":0}'
        case = self

        class Worker(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                case.received.append((self.command, self.path, self.headers, body))
                status, raw = case.reply
                self.send_response(status)
                if status == 503:
                    self.send_header("Retry-After", "1")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_DELETE = respond

        self.worker_port = self.listen(Worker)
        plan = SimpleNamespace(port=self.worker_port, model_id="actual", ctxkeeper_port=None)
        handle = SimpleNamespace(plan=plan, alive=True)
        self.ctrl = daemon.DaemonController("127.0.0.1", 0, max_in_flight=1)
        self.ctrl.slots["voice"] = daemon.ManagedSlot("voice", handle, cors_origins=ORIGIN)
        self.ctrl.primary_slot = "voice"
        self.ctrl.status = Mock(return_value={"active": True})
        self.port = self.listen(daemon.make_handler(self.ctrl))

    def request(self, method, path, body=None, headers=None):
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)) as conn:
            conn.request(method, path, body, {"Origin": ORIGIN, **(headers or {})})
            with conn.getresponse() as resp:
                return resp.status, resp.headers, resp.read()

    def test_primary_worker_receives_verbatim_requests(self):
        for method, suffix, body in (
            ("POST", "", b'{"language": "en"}'),
            ("POST", "/s/frames?turn_id=t&language=en", b"\x00\x80\x01\xff"),
            ("POST", "/s/commit", b'{"turn_id":"t","audio_b64":"AAA="}'),
            ("POST", "/s/cancel?turn_id=t", b""),
            ("DELETE", "/s?client=mobile", b""),
        ):
            with self.subTest(suffix=suffix):
                path = SESSIONS + suffix
                headers = {"Content-Type": "application/json"}
                if "/frames" in suffix:
                    headers.update({"Content-Type": "application/octet-stream",
                                    "X-Turn-Id": "t", "X-Audio-Language": "en"})
                status, h, raw = self.request(method, path, body, {**headers, "X-B70-CtxKeeper": "1"})
                self.assertEqual((status, raw), self.reply)
                self.assertEqual(h["X-B70-Slot"], "voice")
                verb, route, forwarded, payload = self.received.pop()
                self.assertEqual((verb, route, payload), (method, path, body))
                self.assertEqual({key: forwarded[key] for key in headers}, headers)
                self.assertNotIn("X-B70-CtxKeeper", forwarded)

    def test_worker_errors_and_retry_after_survive(self):
        for method, suffix, code in (
            ("POST", "", 501), ("POST", "/s/frames", 400), ("POST", "/s/commit", 409),
            ("POST", "/s/frames", 413), ("POST", "", 503), ("POST", "/s/frames", 503),
            ("DELETE", "/s", 404),
        ):
            with self.subTest(code=code, suffix=suffix):
                self.reply = code, b'{"error":{"message":"worker error"},"turn_id":"t","seq":2}'
                status, h, raw = self.request(method, SESSIONS + suffix)
                self.assertEqual((status, raw), self.reply)
                self.assertNotIn("X-Arcane-Admission", h)
                self.assertEqual(h.get_all("Retry-After"), ["1"] if code == 503 else None)
                if code == 503:
                    self.assertIn("Retry-After", h["Access-Control-Expose-Headers"])

    def test_early_rejection_is_read_without_replaying_frame(self):
        self.reply = 413, b'{"error":{"message":"frame too large"}}'
        request = http.client.HTTPConnection.request

        def interrupted(conn, *args, **kwargs):
            request(conn, *args, **kwargs)
            if conn.port == self.worker_port:
                raise BrokenPipeError()

        with patch.object(http.client.HTTPConnection, "request", interrupted):
            status, _, raw = self.request("POST", SESSIONS + "/s/frames", b"\x00" * 65536)
        self.assertEqual((status, raw), self.reply)
        self.assertEqual(len(self.received), 1)

    def test_oversized_live_request_is_rejected_before_buffering(self):
        status, _, _ = self.request("POST", SESSIONS + "/s/frames",
                                    headers={"Content-Length": "1000000", "Expect": "100-continue"})
        self.assertEqual(status, 413)
        self.assertFalse(self.received)

    def test_disconnect_reaches_worker_before_first_response_byte(self):
        entered, disconnected = threading.Event(), threading.Event()

        class BlockedWorker(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.connection.settimeout(3)
                entered.set()
                try:
                    if self.connection.recv(1) == b"":
                        disconnected.set()
                except ConnectionError:
                    disconnected.set()
                except TimeoutError:
                    pass

        self.ctrl.slots["voice"].handle.plan.port = self.listen(BlockedWorker)
        for action in ("frames", "commit"):
            with self.subTest(action=action):
                entered.clear()
                disconnected.clear()
                with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)) as conn:
                    conn.request("POST", SESSIONS + f"/s/{action}?turn_id=t", b"{}")
                    self.assertTrue(entered.wait(2))
                self.assertTrue(disconnected.wait(2))

    def test_browser_preflight_is_scoped_to_live_routes(self):
        for path in (SESSIONS, SESSIONS + "/s?client=web", SESSIONS + "/s/frames"):
            status, h, _ = self.request("OPTIONS", path)
            self.assertEqual((status, h["Access-Control-Allow-Origin"]), (204, ORIGIN))
            self.assertIn("DELETE", h["Access-Control-Allow-Methods"])
            for key in ("X-Turn-Id", "X-Audio-Language"):
                self.assertIn(key, h["Access-Control-Allow-Headers"])
        _, h, _ = self.request("OPTIONS", "/v1/audio/transcriptions")
        self.assertNotIn("DELETE", h["Access-Control-Allow-Methods"])
        self.assertNotIn("X-Turn-Id", h["Access-Control-Allow-Headers"])
        self.assertFalse(self.received)

    def test_health_proxies_worker_capabilities_and_disables_when_idle(self):
        self.reply = 200, b'{"audio_live_input":true,"audio_live_limits":{"max_sessions":2}}'
        status, _, raw = self.request("GET", "/health")
        self.assertEqual((status, raw), self.reply)
        self.ctrl.status.return_value = {"active": None, "daemon": {}}
        status, _, raw = self.request("GET", "/health")
        self.assertEqual(status, 200)
        idle = json.loads(raw)
        for obj in (idle, idle["features"], idle["client_capabilities"]):
            self.assertIs(obj["audio_live_input"], False)
