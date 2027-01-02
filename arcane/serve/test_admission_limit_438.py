"""CPU-only HTTP admission tests with real request threads and synthetic workers."""
import concurrent.futures as futures
import contextlib
import http.client
import io
import json
import queue
import socket
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from . import universal_server as server
else:
    import universal_server as server


CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
MESSAGES = [{"role": "user", "content": "Hello"}]
REQUESTS = {
    CHAT: {"messages": MESSAGES},
    TEXT: {"prompt": "A"},
    "/v1/messages": {"messages": MESSAGES, "max_tokens": 1},
    "/api/chat": {"messages": MESSAGES},
    "/api/generate": {"prompt": "A"},
}
BUSY = b'{"error":{"code":"server_busy","message":"Generation capacity is full."}}'
OVERLOADED = b'{"type":"error","error":{"type":"overloaded_error","message":"Generation capacity is full."}}'
OLLAMA_BUSY = b'{"error":"Generation capacity is full."}'


def generate(ids, budget, stops, on_token, *, on_flush=None, **kwargs):
    on_token(65)
    if on_flush:
        on_flush()
    return 1, "stop"


def engine(slots=1):
    return SimpleNamespace(
        arch="phi3", ctx=1024, slots=slots, eos_id=-1, mode="lossless", kv="f16", tp=1,
        mtp=0, mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None, card_spec="0",
        spec_kind="none", dflash_spec=None, observed_spec_kind="none", observed_spec_depth=0,
        generate_with_reason=Mock(side_effect=generate),
    )


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.worker = engine()
        self.tok = SimpleNamespace(encode=Mock(side_effect=lambda text, **kw: list(text.encode())),
                                   piece_bytes=lambda tid: bytes([tid]))
        self.finished = queue.Queue()
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def start(self, limit=1, *, peer=None, wide=False, **options):
        scheduler = None
        if wide:
            self.worker.slots = 2
            scheduler = server.ContinuousBatchScheduler(self.worker)
            self.addCleanup(scheduler.close)
        replicas = [server.ReplicaWorker(0, "0", self.worker, scheduler)]
        if peer:
            replicas.append(server.ReplicaWorker(1, "1", peer, None))
        self.pool = server.ReplicaPool(replicas)
        if limit is not None:
            options["max_in_flight"] = limit
        handler = server.make_http_handler(self.pool, self.tok, "mock", "test",
                                           [r.card_spec for r in replicas], 0, cors_origins="*", **options)
        finished = self.finished

        class Tracked(handler):
            def do_POST(self):
                try:
                    super().do_POST()
                finally:
                    # The client may have received Content-Length bytes just before cleanup.
                    finished.put(None)

        self.handler = handler
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), Tracked)
        self.address = httpd.server_address
        thread = threading.Thread(target=httpd.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(httpd.shutdown)

    def request(self, path, body=None):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        with contextlib.closing(http.client.HTTPConnection(*self.address, timeout=5)) as conn:
            conn.request("GET" if body is None else "POST", path, body, {"Content-Type": "application/json"})
            with conn.getresponse() as resp:
                result = resp.status, resp.headers, resp.read()
        if body is not None:
            self.finished.get(timeout=3)
        return result

    def health(self, current, limit=1):
        status, headers, raw = self.request("/health")
        self.assertEqual(status, 200, raw)
        self.assertNotIn("X-Arcane-Admission", headers)
        data = json.loads(raw)
        self.assertEqual((data["max_in_flight"], data["in_flight_admitted"]), (limit, current))
        self.assertEqual(data["admission"], {"enabled": True, "max_in_flight": limit, "in_flight": current})
        return data

    def assert_busy(self, path, result):
        status, headers, raw = result
        self.assertEqual(status, 503, raw)
        self.assertEqual(headers.get_all("X-Arcane-Admission"), ["rejected"])
        self.assertEqual(headers.get_all("Retry-After"), ["1"])
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(headers["Access-Control-Allow-Origin"], "*")
        self.assertIn("X-Arcane-Admission", headers["Access-Control-Expose-Headers"])
        self.assertNotIn("X-Arcane-Replica", headers)
        expected = OLLAMA_BUSY if path.startswith("/api/") else OVERLOADED if path.startswith("/v1/messages") else BUSY
        self.assertEqual(raw, expected)

    def assert_reusable(self):
        self.assertEqual(self.health(0)["in_flight"], 0)
        status, headers, raw = self.request(TEXT, {"prompt": "A", "max_tokens": 1})
        self.assertEqual(status, 200, raw)
        self.assertNotIn("X-Arcane-Admission", headers)
        self.assertEqual(self.health(0)["in_flight"], 0)

    def test_cli_validation_and_startup_forwarding(self):
        args = ["--model", "fake.gguf", "--engine-bin", "fake"]
        parser = server.build_arg_parser()
        self.assertEqual(parser.parse_args(args).max_in_flight, 0)
        self.assertIn("--max-in-flight N", parser.format_help())
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_:
            parser.parse_args([*args, "--max-in-flight", "-1"])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("--max-in-flight: must be a nonnegative integer", err.getvalue())
        self.worker.has_native_tok, self.worker.wire = True, "f32"
        pool = Mock(primary=SimpleNamespace(engine=self.worker), replicas=[])
        with (patch.object(server, "_spawn_replicas", return_value=pool),
              patch.object(server, "NativeEngineTokenizer"), patch.object(server.signal, "signal"),
              patch.object(server, "ThreadingHTTPServer"), patch.object(server, "make_http_handler") as make):
            self.assertEqual(server.main([*args, "--max-in-flight", "7"]), 0)
            self.assertEqual(make.call_args.kwargs["max_in_flight"], 7)

    def test_unlimited_when_omitted_or_zero(self):
        for limit in (None, 0):
            with self.subTest(limit=limit), futures.ThreadPoolExecutor(2) as executor:
                self.start(limit)
                entered, resume = threading.Event(), threading.Event()

                def hold(*args, **kwargs):
                    if not entered.is_set():
                        entered.set()
                        resume.wait(8)
                    return generate(*args, **kwargs)

                self.worker.generate_with_reason.side_effect = hold
                first = executor.submit(self.request, TEXT, REQUESTS[TEXT])
                try:
                    self.assertTrue(entered.wait(3))
                    health = json.loads(self.request("/health")[2])
                    self.assertTrue({"admission", "max_in_flight", "in_flight_admitted"}.isdisjoint(health))
                    self.assertEqual(self.request(CHAT, REQUESTS[CHAT])[0], 200)
                    self.assertEqual(self.request("/v1/responses", {"input": "A"})[0], 200)
                    self.assertEqual(self.request("/missing", {"input": "A"})[0], 404)
                finally:
                    resume.set()
                self.assertEqual(first.result()[0], 200)

    def test_held_stream_rejects_every_protocol_before_helpers_and_keeps_discovery_live(self):
        entered, resume = threading.Event(), threading.Event()

        def hold(*args, **kwargs):
            result = generate(*args, **kwargs)
            entered.set()  # Headers and the first SSE frame have been sent.
            resume.wait(10)
            return result

        self.worker.generate_with_reason.side_effect = hold
        self.start(vision_helper=Mock())
        with futures.ThreadPoolExecutor(5) as executor:
            first = executor.submit(self.request, CHAT, {**REQUESTS[CHAT], "stream": True})
            try:
                self.assertTrue(entered.wait(3))
                encoded = self.tok.encode.call_count
                with (patch.object(server, "_transcribe_chat_audio") as audio,
                      patch.object(server, "_mark_chat_images") as images,
                      patch.object(server, "_decode_images") as decode):
                    requests = {**REQUESTS, "/v1/responses": {"input": "A"}, "/v1/messages?beta=true": {}}
                    attempts = [(path, executor.submit(self.request, path, {**body, "stream": stream}))
                                for path, body in requests.items() for stream in (False, True)]
                    for path, attempt in attempts:
                        self.assert_busy(path, attempt.result(timeout=4))
                    audio.assert_not_called()
                    images.assert_not_called()
                    decode.assert_not_called()
                self.assertEqual(self.tok.encode.call_count, encoded)
                self.assertEqual(self.worker.generate_with_reason.call_count, 1)
                self.assertEqual(self.health(1)["replica_status"][0]["requests_total"], 1)
                for path, body, expected in (("/v1/models", None, 200), ("/api/tags", None, 200),
                                             ("/api/show", {}, 200), ("/v1/sessions/checkpoints", {}, 400),
                                             ("/v1/audio/speech", {}, 400), ("/missing", {}, 404)):
                    status, headers, _ = self.request(path, body)
                    self.assertEqual(status, expected, path)
                    self.assertNotIn("X-Arcane-Admission", headers)
                self.assertFalse(first.done())
            finally:
                resume.set()
            status, headers, raw = first.result()
        self.assertEqual((status, headers["Content-Type"]), (200, "text/event-stream"))
        self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))
        self.assert_reusable()

    def test_media_preparation_holds_permit_before_replica_acquisition(self):
        entered, resume = threading.Event(), threading.Event()

        def hold(urls):
            entered.set()
            resume.wait(8)
            return {}

        self.start()
        with patch.object(server, "_decode_images", side_effect=hold), futures.ThreadPoolExecutor(1) as executor:
            first = executor.submit(self.request, CHAT, REQUESTS[CHAT])
            try:
                self.assertTrue(entered.wait(3))
                self.assertEqual(self.health(1)["in_flight"], 0)
                self.assert_busy(TEXT, self.request(TEXT, b"invalid JSON"))
                self.assert_busy(TEXT, self.request(TEXT, {"prompt": "x" * (4 << 20)}))
                # A rejected client should see the response even before it
                # finishes uploading. Do not wait on the handler until close.
                with contextlib.closing(http.client.HTTPConnection(*self.address, timeout=3)) as conn:
                    conn.putrequest("POST", TEXT)
                    conn.putheader("Content-Length", "1024")
                    conn.endheaders()
                    with conn.getresponse() as resp:
                        self.assert_busy(TEXT, (resp.status, resp.headers, resp.read()))
                self.finished.get(timeout=3)
                self.tok.encode.assert_not_called()
            finally:
                resume.set()
            self.assertEqual(first.result()[0], 200)
        self.assert_reusable()

    def test_simultaneous_requests_bound_queue_above_single_slot(self):
        self.start(limit=2)
        barrier = threading.Barrier(len(REQUESTS))
        queued, resume = threading.Event(), threading.Event()
        slot = threading.Lock()

        def serialize(*args, **kwargs):
            if not slot.acquire(blocking=False):
                queued.set()
                slot.acquire()
            try:
                resume.wait(10)
                return generate(*args, **kwargs)
            finally:
                slot.release()

        def race(path):
            barrier.wait(timeout=3)
            return self.request(path, {**REQUESTS[path], "stream": False})

        self.worker.generate_with_reason.side_effect = serialize
        with futures.ThreadPoolExecutor(len(REQUESTS)) as executor:
            attempts = {executor.submit(race, path): path for path in REQUESTS}
            try:
                self.assertTrue(queued.wait(3))
                completed = futures.as_completed(attempts, timeout=4)
                for _ in range(len(attempts) - 2):
                    attempt = next(completed)
                    self.assert_busy(attempts[attempt], attempt.result())
                data = self.health(2, limit=2)
                self.assertEqual((data["total_slots"], data["in_flight"]), (1, 2))
            finally:
                resume.set()
            self.assertEqual(sorted(attempt.result()[0] for attempt in attempts), [200, 200, 503, 503, 503])
        self.health(0, limit=2)

    def test_affinity_transfer_uses_one_permit_for_the_whole_pool(self):
        peer = engine()
        self.start(peer=peer)
        self.pool.remember_prompt(self.pool.replicas[1], [65])

        def check_transfer(*args, **kwargs):
            health = self.health(1)
            self.assertEqual([r["in_flight"] for r in health["replica_status"]], [0, 1])
            self.assert_busy(CHAT, self.request(CHAT, REQUESTS[CHAT]))
            return generate(*args, **kwargs)

        peer.generate_with_reason.side_effect = check_transfer
        status, headers, raw = self.request(TEXT, REQUESTS[TEXT])
        self.assertEqual(status, 200, raw)
        self.assertEqual(headers["X-Arcane-Replica"], "1")
        self.worker.generate_with_reason.assert_not_called()
        self.health(0)

    def test_validation_and_context_failures_release(self):
        self.start()
        self.assertEqual(self.request("/missing", {"input": "A"})[0], 404)
        self.assertEqual(self.request("/v1/responses", {})[0], 400)
        for body in (b"{", {"n": 2}, {"stop": [0]}, {"prompt": "x" * self.worker.ctx, "stream": True}):
            with self.subTest(body=str(body)[:30]):
                status, headers, raw = self.request(TEXT, body)
                self.assertEqual(status, 400, raw)
                self.assertNotIn("X-Arcane-Admission", headers)
                if isinstance(body, dict) and "prompt" in body:
                    self.assertEqual(json.loads(raw)["error"]["code"], "context_length_exceeded")
                self.assert_reusable()

    def test_disconnect_during_upload_never_generates_from_a_valid_prefix(self):
        self.start()
        with contextlib.closing(http.client.HTTPConnection(*self.address, timeout=3)) as conn:
            conn.request("POST", TEXT, b'{"prompt":"A"}', {"Content-Length": "1024"})
            conn.sock.shutdown(socket.SHUT_WR)
            with conn.getresponse() as resp:
                self.assertEqual(resp.status, 400, resp.read())
                self.assertIsNone(resp.getheader("X-Arcane-Admission"))
        self.finished.get(timeout=3)
        self.worker.generate_with_reason.assert_not_called()
        self.assert_reusable()

    def test_worker_failures_and_cancellation_never_signal_rejection(self):
        self.start()
        for exc, expected in ((server.WorkerUnavailable("offline"), 503), (futures.CancelledError(), 503),
                              (TimeoutError("timeout"), 500), (RuntimeError("failure"), 500)):
            for stream in (False, True):
                with self.subTest(exc=exc, stream=stream):
                    self.worker.generate_with_reason.side_effect = exc
                    status, headers, raw = self.request(TEXT, {"prompt": "A", "stream": stream})
                    self.assertEqual(status, expected, raw)
                    self.assertNotIn("X-Arcane-Admission", headers)
                    self.assertNotIn("Retry-After", headers)
                    self.worker.generate_with_reason.side_effect = generate
                    self.assert_reusable()

    def test_failure_after_stream_start_and_broken_pipe_release(self):
        self.start()

        def fail(*args, **kwargs):
            generate(*args, **kwargs)
            raise server.WorkerUnavailable("mid-stream failure")

        self.worker.generate_with_reason.side_effect = fail
        status, headers, raw = self.request(TEXT, {"prompt": "A", "stream": True})
        self.assertEqual(status, 200)
        self.assertIn(b"mid-stream failure", raw)
        self.assertNotIn("X-Arcane-Admission", headers)
        self.worker.generate_with_reason.side_effect = generate
        self.assert_reusable()

        handler = self.handler.__new__(self.handler)
        body = b'{"prompt":"A","stream":true}'
        handler.path, handler.headers, handler.rfile = TEXT, {"Content-Length": str(len(body))}, io.BytesIO(body)
        handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
        handler.wfile = Mock()
        handler.wfile.write.side_effect = BrokenPipeError()
        handler.do_POST()
        handler.send_response.assert_called_once_with(200)
        handler.wfile.write.assert_called_once()
        self.assertTrue(handler.close_connection)
        self.assert_reusable()

    def test_wide_stream_disconnect_releases_permit(self):
        blocked, resume = threading.Event(), threading.Event()

        def step(rows):
            if rows[0][1] == 1:
                blocked.set()
                resume.wait(8)
            return [65] * len(rows)

        self.worker.wide_step = step
        self.start(wide=True)
        try:
            with contextlib.closing(http.client.HTTPConnection(*self.address, timeout=4)) as conn:
                conn.request("POST", TEXT, b'{"prompt":"A","stream":true,"max_tokens":2}')
                with conn.getresponse() as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(resp.readline().startswith(b"data: "))
                    self.assertTrue(blocked.wait(3))
                    self.assertTrue(self.health(1)["continuous_batching"])
                    self.assert_busy(CHAT, self.request(CHAT, REQUESTS[CHAT]))
            self.finished.get(timeout=3)  # _StreamCancel notices real socket EOF.
            self.health(0)
        finally:
            resume.set()
        self.assert_reusable()

    def test_query_string_routes_consistently_free_and_busy(self):
        self.start()
        for ep, payload in ((CHAT, REQUESTS[CHAT]), ("/api/chat", REQUESTS["/api/chat"])):
            status, headers, _ = self.request(f"{ep}?foo=1", payload)
            self.assertEqual(status, 200)
            self.assertNotIn("X-Arcane-Admission", headers)

        entered, release = threading.Event(), threading.Event()
        self.worker.generate_with_reason.side_effect = (
            lambda *a, **k: (entered.set(), release.wait(5), generate(*a, **k))[2]
        )
        with futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(self.request, f"{CHAT}?foo=1", REQUESTS[CHAT])
            self.assertTrue(entered.wait(3))
            try:
                self.assert_busy(CHAT, self.request(f"{CHAT}?foo=1", REQUESTS[CHAT]))
                self.assert_busy("/api/chat", self.request("/api/chat?foo=1", REQUESTS["/api/chat"]))
            finally:
                release.set()
            status, headers, _ = fut.result(timeout=3)
            self.assertEqual(status, 200)
            self.assertNotIn("X-Arcane-Admission", headers)
        self.worker.generate_with_reason.side_effect = generate
        self.assert_reusable()


if __name__ == "__main__":
    unittest.main()
