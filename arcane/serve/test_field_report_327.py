"""#327: real HTTP threads and worker framing with synthetic token IDs and pipe replies."""
import concurrent.futures
import contextlib
import http.client
import io
import json
import threading
import unittest
from unittest.mock import patch

import universal_server as server
from test_worker_capabilities import worker_with_handshake


ROUTES = ("/v1/chat/completions", "/v1/completions", "/api/chat", "/api/generate", "/v1/messages")


class Tokenizer:
    prompt_size = 6

    def encode(self, text, parse_special=True):
        # Only count the payload, independent of the template's control segments.
        return [7] * self.prompt_size if "private-input" in text else []

    def piece_bytes(self, tid):
        return bytes([tid])


class FieldReport327(unittest.TestCase):
    def setUp(self):
        self.log = io.StringIO()
        self.enterContext(contextlib.redirect_stderr(self.log))
        self.engine = worker_with_handshake(
            b"@@CAP g2=1 pci_bdfs=0000:34:00.0 sampling=0\n",
            b"@@READY arch=qwen4exp ctx=8 slots=1 mtp=2 tok=1 spec=mtp\n",
        )
        self.engine._write_all = self.write
        self.read_batch = self.engine._read_lines_batch
        self.engine._read_lines_batch = self.read
        self.replica = server.ReplicaWorker(0, "0", self.engine, None)
        self.pool = server.ReplicaPool([self.replica])
        self.tok = Tokenizer()
        self.commands = []
        self.failure = None
        self.recovering = threading.Event()
        self.release_reset = threading.Event()
        self.release_reset.set()
        self.handler = server.make_http_handler(self.pool, self.tok, "mock", "test", ["0"], 0)
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        self.address = httpd.server_address
        thread = threading.Thread(target=httpd.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(httpd.shutdown)

    def read(self):
        if self.failure == "cancel":
            self.failure = None
            raise concurrent.futures.CancelledError()
        return self.read_batch()

    def write(self, wire):
        self.assertTrue(self.engine.lock.locked())
        self.assertFalse(self.engine._rx_buf, "peer inherited a stale reply")
        if wire == b"R\n":
            self.recovering.set()
            self.assertTrue(self.release_reset.wait(5))
        for line in wire.splitlines():
            cmd = line.split(None, 1)[0]
            self.commands.append(cmd)
            if cmd == b"R":
                reply = b"@@OK\n"
            elif cmd == b"F":
                self.prompt = line.count(b" ")
                reply = b"@@FED %d 65 1.0 restored=0\n" % self.prompt
                if self.failure == "F":
                    reply = b"@@ERR failed F: private-prefill\n"
            else:
                self.assertEqual(cmd, b"G2")
                self.budget = int(line.split()[1])
                self.assertLessEqual(self.prompt + self.budget, self.engine.ctx)
                reply = b"@@TOK 65\n" * self.budget + b"@@DONE %d 1.0\n" % self.budget
                if self.failure == "F":
                    reply = b"@@ERR needs_reset\n"
                elif self.failure == "G":
                    reply = b"@@ERR failed G2: private-generation\n"
                elif self.failure == "context":
                    reply = b"@@ERR failed G2: Context limit exceeded (8)\n"
                elif self.failure == "eos":
                    reply = b"@@TOK 65\n@@EOS 10\n@@DONE 1 0\n"
                if self.failure != "cancel":
                    self.failure = None
            self.engine._rx_buf.extend(reply)

    def request(self, path, stream=False, **options):
        conn = http.client.HTTPConnection(*self.address, timeout=6)
        try:
            if path == "/health":
                conn.request("GET", path)
            else:
                body = {"stream": stream, "max_tokens": 100, "options": {"num_predict": 100},
                        "prompt": "private-input", "messages": [{"role": "user", "content": "private-input"}]}
                conn.request("POST", path, json.dumps({**body, **options}))
            response = conn.getresponse()
            raw = response.read()
            if response.getheader("Content-Type") == "text/event-stream":
                events = [json.loads(s[6:]) for s in raw.splitlines()
                          if s.startswith(b"data: ") and s != b"data: [DONE]"]
                return response.status, events[-2]["delta"] if path == "/v1/messages" else events[-1]
            return response.status, json.loads(raw.splitlines()[-1])
        finally:
            conn.close()

    def counts(self):
        return self.request("/health")[1]["error_counts"]

    def test_startup_pci_and_initial_health(self):
        code, body = self.request("/health")
        self.assertEqual(code, 200)
        self.assertEqual((body["slots"], body["mtp"]), (1, 2))
        for info in (body, body["replica_status"][0]):
            self.assertEqual(info["capabilities"]["pci_bdfs"], "0000:34:00.0")
            self.assertIs(info["capabilities"]["g2"], True)
        self.assertIn("pci_bdfs=0000:34:00.0", self.log.getvalue())
        self.assertEqual(body["error_counts"], {"http_400": 0, "http_500": 0, "http_502_503": 0,
                         "context_length_exceeded": 0, "worker_resets": 0, "last_error": None})

    def test_full_and_oversize_prompts_never_start_stream_or_worker(self):
        finished = threading.Event()
        do_post = self.handler.do_POST

        def post_and_signal(handler):
            try:
                do_post(handler)
            finally:
                finished.set()

        self.enterContext(patch.object(self.handler, "do_POST", post_and_signal))
        for self.tok.prompt_size in (8, 9):
            for path in ROUTES:
                for stream in (False, True):
                    with self.subTest(path=path, stream=stream, length=self.tok.prompt_size):
                        finished.clear()
                        code, body = self.request(path, stream)
                        # A complete error body does not mean the handler's finally ran.
                        self.assertTrue(finished.wait(3), "HTTP handler did not finish")
                        self.assertEqual(code, 400, body)
                        if path.startswith("/api"):
                            self.assertIsInstance(body["error"], str)
                            error = body
                        else:
                            error = body["error"]
                            self.assertEqual(error["type"], "invalid_request_error")
                        self.assertEqual(error["code"], "context_length_exceeded")
        self.assertEqual(self.commands, [])
        counts = self.counts()
        self.assertEqual((counts["http_400"], counts["context_length_exceeded"]), (20, 20))
        self.assertIn("context_length_exceeded", counts["last_error"])
        self.assertEqual(self.replica.in_flight, 0)

    def test_all_apis_cap_output_and_report_length_even_below_mtp_depth(self):
        for self.tok.prompt_size in (6, 7):
            for path in ROUTES:
                for stream in (False, True):
                    with self.subTest(path=path, stream=stream):
                        status, body = self.request(path, stream)
                        self.assertEqual(status, 200, body)
                        self.assertEqual(self.budget, 8 - self.tok.prompt_size)
                        if path.startswith("/api"):
                            self.assertEqual(body["done_reason"], "length")
                            self.assertEqual(body["eval_count"], self.budget)
                        elif path == "/v1/messages":
                            self.assertEqual(body["stop_reason"], "max_tokens")
                        else:
                            self.assertEqual(body["choices"][0]["finish_reason"], "length")
        self.assertIsNone(self.counts()["last_error"])

    def test_262k_and_early_eos(self):
        self.engine.ctx = 268288
        self.tok.prompt_size = self.engine.ctx - 3
        status, body = self.request(ROUTES[0], max_completion_tokens=4096)
        self.assertEqual((status, self.budget), (200, 3))
        self.assertEqual(body["usage"]["total_tokens"], self.engine.ctx)
        self.assertEqual(body["choices"][0]["finish_reason"], "length")
        self.failure = "eos"
        status, body = self.request(ROUTES[1])
        self.assertEqual((status, body["choices"][0]["finish_reason"]), (200, "stop"))

    def test_queued_http_peer_waits_for_reset_after_prefill_and_generation_errors(self):
        original = self.replica.generate_with_reason
        peer = threading.Event()

        def generate(*args, **kwargs):
            if self.recovering.is_set():
                peer.set()
            return original(*args, **kwargs)

        with patch.object(self.replica, "generate_with_reason", generate), \
                concurrent.futures.ThreadPoolExecutor(2) as threads:
            for stage, expected in (("F", 502), ("G", 502), ("context", 400), ("cancel", 503)):
                self.commands.clear()
                self.failure = stage
                peer.clear()
                self.recovering.clear()
                self.release_reset.clear()
                try:
                    first = threads.submit(self.request, ROUTES[0], stage != "F")
                    self.assertTrue(self.recovering.wait(3))
                    second = threads.submit(self.request, ROUTES[1])
                    self.assertTrue(peer.wait(3))
                    self.assertEqual(self.request("/health")[1]["in_flight"], 2)
                    self.assertFalse(second.done())
                finally:
                    self.release_reset.set()
                code, body = first.result(timeout=5)
                self.assertEqual(code, expected, body)
                if stage == "context":
                    self.assertEqual(body["error"]["code"], "context_length_exceeded")
                code, body = second.result(timeout=5)
                self.assertEqual((code, body["choices"][0]["text"]), (200, "AA"))
                self.assertEqual(self.commands, [b"R", b"F", b"G2", b"R", b"R", b"F", b"G2"])
        counts = self.counts()
        self.assertEqual((counts["worker_resets"], counts["http_502_503"], counts["http_500"]), (4, 3, 0))
        self.assertEqual(counts["context_length_exceeded"], 1)
        self.assertIn("[universal_server] ERROR", self.log.getvalue())
        self.assertNotIn("private-", self.log.getvalue() + str(counts))

    def test_cancel_after_prefill_drains_before_peer_and_queued_cancel_does_no_work(self):
        cancelled = threading.Event()
        with self.assertRaises(concurrent.futures.CancelledError):
            self.replica.generate_with_reason([7] * 7, 99, [], self.fail,
                                              cancel_event=cancelled, on_prefill=lambda _: cancelled.set())
        self.assertEqual(self.budget, 1)
        self.assertEqual(self.commands, [b"R", b"F", b"G2", b"R"])
        with self.assertRaises(concurrent.futures.CancelledError):
            self.replica.generate_with_reason([7], 1, [], self.fail, cancel_event=cancelled)
        self.assertEqual(len(self.commands), 4)
        self.assertEqual(self.request(ROUTES[1])[0], 200)
        self.assertEqual(self.counts()["worker_resets"], 1)

    def test_health_distinguishes_validation_internal_and_unavailable(self):
        self.assertEqual(self.request(ROUTES[1], max_tokens=-3)[0], 400)
        with patch.object(self.tok, "encode", side_effect=RuntimeError("private-detail")):
            self.assertEqual(self.request(ROUTES[1])[0], 500)
        counts = self.counts()
        self.assertEqual((counts["http_400"], counts["http_500"], counts["context_length_exceeded"]), (1, 1, 0))
        self.assertIn("RuntimeError", counts["last_error"])
        self.assertNotIn("private-", self.log.getvalue() + str(counts))
        self.engine.broken = True
        self.assertEqual(self.request(ROUTES[1])[0], 503)
        status, body = self.request("/health")
        self.assertEqual(status, 503)
        self.assertEqual(body["error_counts"]["http_502_503"], 1)
        self.assertEqual(self.counts(), body["error_counts"])  # Health polling is passive.

    def test_audit_followups_recover_worker_surrogates_and_q35_ctx_phrase(self):
        with patch.object(self.engine, "reset", side_effect=server.WorkerError("bad reset")):
            sched = server.ContinuousBatchScheduler(self.engine)
            sched._recover_worker()
            sched.close()
        self.assertFalse(self.engine.ready)
        self.assertTrue(self.engine.broken)
        self.engine.ready = True
        self.engine.broken = False
        with self.assertRaises(server.ChatRequestError):
            self.engine.encode_text("\ud800")
        with self.assertRaises(server.ContextLengthExceeded):
            server._check_request_error(b"@@ERR failed F: Qwen35 KV context exceeded")


if __name__ == "__main__":
    unittest.main()
