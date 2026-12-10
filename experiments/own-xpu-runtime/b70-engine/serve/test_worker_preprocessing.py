"""Request preparation and engine pipe ownership on a single-slot worker."""
import io
import json
import threading
import unittest
from unittest.mock import Mock

import universal_server as server


class WorkerPreprocessingTest(unittest.TestCase):
    def setUp(self):
        self.worker = server.EngineWorker.__new__(server.EngineWorker)
        self.worker.lock = threading.Lock()
        self.worker.arch = "lfm3"
        self.worker.native_text_chat = "lfm3"
        self.worker.eos_id = -1

    def test_invalid_requests_rejected_before_native_tokenization(self):
        worker = self.worker
        worker._write_all = Mock(side_effect=AssertionError("unexpected engine command"))
        tok = server.NativeEngineTokenizer.__new__(server.NativeEngineTokenizer)
        tok.worker = worker
        tok._short_cache = {}
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
        handler = server.make_http_handler(pool, tok, "native", "mock", ["0"], 0)
        for path, payload, field in (
            ("/v1/completions", {"prompt": "hello", "stop": [""]}, "stop"),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                      "stop_token_ids": [-3]}, "stop_token_ids"),
            ("/v1/chat/completions", {"messages": ["invalid"]}, "messages"),
        ):
            with self.subTest(field=field):
                request = handler.__new__(handler)
                raw = json.dumps(payload).encode()
                request.path, request.rfile, request.wfile = path, io.BytesIO(raw), io.BytesIO()
                request.headers = {"Content-Length": str(len(raw))}
                request.send_response = Mock()
                request.send_header = request.end_headers = Mock()
                request.do_POST()
                request.send_response.assert_called_once_with(400)
                self.assertIn(field, json.loads(request.wfile.getvalue())["error"]["message"])
                worker._write_all.assert_not_called()

    def test_native_chat_hex_encoding_and_reply_parsing_outside_lock(self):
        worker = self.worker
        events = []

        class Content(str):
            def encode(self, *args):
                events.append(("encode", worker.lock.locked()))
                return super().encode(*args)

        class Reply(bytes):
            def split(self):
                events.append(("parse", worker.lock.locked()))
                return super().split()

        def write(command):
            self.assertEqual(command, b"TC 1 user:c3a9\n")
            events.append(("write", worker.lock.locked()))

        def read():
            events.append(("read", worker.lock.locked()))
            return Reply(b"@@CHAT 7,8 23 42\n")

        worker._write_all, worker._readline_bytes = write, read
        result = worker.encode_native_text_chat([{"role": "user", "content": Content("é")}], True)
        self.assertEqual(result, ([23, 42], [7, 8]))
        self.assertEqual(events, [("encode", False), ("write", True), ("read", True), ("parse", False)])

    def test_f_submission_prepared_before_transaction(self):
        worker = self.worker
        worker.has_g2 = False
        events = []

        class Token(int):
            def __str__(self):
                events.append(("prepare", worker.lock.locked()))
                return super().__str__()

        def write(command):
            self.assertEqual(command, b"R\nF 11\nG 1 12\n")
            events.append(("write", worker.lock.locked()))

        replies = iter([b"@@OK\n", b"@@FED 1\n"])

        def read():
            events.append(("read", worker.lock.locked()))
            return next(replies)

        def read_batch():
            events.append(("read", worker.lock.locked()))
            return [b"@@TOK 13", b"@@DONE 1 0"]

        worker._write_all, worker._readline_bytes, worker._read_lines_batch = write, read, read_batch
        tokens = []
        self.assertEqual(worker.generate_with_reason([Token(11)], 1, [Token(12)], tokens.append), (1, "length"))
        self.assertEqual(tokens, [13])
        self.assertEqual(events, [("prepare", False), ("prepare", False), ("write", True),
                                  ("read", True), ("read", True), ("read", True)])
