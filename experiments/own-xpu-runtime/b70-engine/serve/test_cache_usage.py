"""Local HTTP receipts using real EngineWorker parsing and a synthetic native pipe."""
import http.client
import json
import threading
import unittest
from collections import deque

import universal_server as server


class ScriptedPipe(server.EngineWorker):
    arch = "inkling2"
    eos_id = -1

    def __init__(self, replies):
        self.replies = iter(replies)
        self.lines = deque()
        self.lock = threading.Lock()

    def _write_all(self, req):
        assert req == b"R\nF 2 3 4 5\nG 1\n", req
        assert not self.lines
        self.lines = deque((b"@@OK\n", next(self.replies) + b"\n"))

    def _readline_bytes(self):
        return self.lines.popleft()

    def _read_lines_batch(self):
        assert not self.lines
        return [b"@@TOK 6", b"@@DONE"]


class FakeTokenizer:
    def encode(self, text, parse_special=True):
        return {"test": [2, 3, 4, 5], "user": [2], "\n\ntest": [3, 4], "assistant": [5]}.get(text, [])

    def piece_bytes(self, tid):
        assert tid == 6
        return b"ok"


class CacheUsageTest(unittest.TestCase):
    def request_sequence(self, cases):
        worker = ScriptedPipe(reply for _, reply, _ in cases)
        replica = server.ReplicaWorker(0, "0", worker, None)
        handler = server.make_http_handler(server.ReplicaPool([replica]), FakeTokenizer(), "test", "inkling", ["0"], 0)
        with server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
            poll = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
            poll.start()
            try:
                for (chat, streamed), fed, cached in cases:
                    with self.subTest(chat=chat, streamed=streamed, fed=fed[:120]):
                        payload = {"max_tokens": 1, "stream": streamed,
                                   "stream_options": {"include_usage": True}}
                        path = "/v1/chat/completions" if chat else "/v1/completions"
                        if chat:
                            payload["messages"] = [{"role": "user", "content": "test"}]
                        else:
                            payload["prompt"] = "test"
                        conn = http.client.HTTPConnection(*httpd.server_address, timeout=2)
                        try:
                            conn.request("POST", path, json.dumps(payload))
                            resp = conn.getresponse()
                            raw = resp.read().decode("utf-8")
                            self.assertEqual(resp.status, 200, raw)
                        finally:
                            conn.close()
                        if streamed:
                            frames = [x[6:] for x in raw.splitlines() if x.startswith("data: ")]
                            self.assertEqual(frames[-1], "[DONE]")
                            rows = [json.loads(x) for x in frames[:-1]]
                            self.assertEqual(rows[-1]["choices"][0]["finish_reason"], "length")
                            text = (rows[0]["choices"][0]["delta"]["content"] if chat
                                    else rows[0]["choices"][0]["text"])
                            receipt = rows[-1]
                        else:
                            receipt = json.loads(raw)
                            choice = receipt["choices"][0]
                            text = choice["message"]["content"] if chat else choice["text"]
                        self.assertEqual(text, "ok")
                        expected = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
                        if cached is not None:
                            expected["prompt_tokens_details"] = {"cached_tokens": cached}
                        self.assertEqual(receipt["usage"], expected)
            finally:
                httpd.shutdown()
                poll.join()

    def test_reports_partial_full_and_cold_reuse_per_request(self):
        base = b"@@FED 4 6 1.00"
        self.request_sequence([
            ((False, True), base + b" restored=3 eval=1 restore_ms=0.08", 3),
            ((True, False), base + b" restored=4 eval=0 restore_ms=0.08", 4),
            ((True, True), base + b" restored=0 eval=4 restore_ms=0.00", 0),
            ((False, False), base, 0),
        ])

    def test_invalid_new_metadata_is_not_reported_as_explicitly_cold(self):
        base = b"@@FED 4 6 1.00"
        self.request_sequence([
            ((True, True), base + b" restored=1", None),
            ((False, False), base + b" restored=2 eval=3", None),
            ((False, True), base + b" restored=0 restored=2 eval=2", None),
            ((True, False), base + b" restored=-1 eval=5", None),
            ((True, True), base + b" restored=" + b"9" * 5000 + b" eval=3", None),
            ((False, False), b"@@FED 5 6 1.0 restored=1 eval=3", None),
            ((True, True), base + b" restore_ms=0.00", None),
            ((False, True), base + b" restored=1 eval=3", 1),
        ])


class ScriptedFinishPipe(ScriptedPipe):
    def __init__(self, g2, replies, limit):
        self.slots = 1
        self.lines = deque(([b"@@CAP g2=1\n"] if g2 else []) + [b"@@READY slots=1\n"])
        self._wait_until_ready()
        self.lock = threading.Lock()
        self.scripted_finish = replies
        self.expected_command = b"G2" if g2 else b"G"
        self.limit = limit

    def _write_all(self, req):
        assert req == b"R\nF 2 3 4 5\n" + self.expected_command + f" {self.limit}\n".encode(), req
        self.lines = deque([b"@@OK\n", b"@@FED 4 6 0.01\n"])

    def _read_lines_batch(self):
        return list(self.scripted_finish)


class FinishReasonTest(unittest.TestCase):
    def test_generation_capability_and_terminal_reason(self):
        token, eos = b"@@TOK 6", b"@@EOS 7"
        for g2, marker, tokens, limit, expected in [
            (False, b"@@DONE 1 0.01", [token], 2, "stop"),
            (False, b"@@DONE 1 0.01 reason=context", [token], 2, "stop"),
            (True, b"@@DONE 1 0.01 reason=context", [token], 2, "length"),
            (True, b"@@DONE 1 0.01", [token], 2, "stop"),
            (True, b"@@DONE 1 0.01", [token], 1, "length"),
            (True, b"@@DONE 1 0.01 reason=context", [token, eos], 2, "stop"),
            (True, b"@@DONE 1 0.01 reason=other", [token], 2, "stop"),
        ]:
            with self.subTest(g2=g2, marker=marker, tokens=tokens):
                worker = ScriptedFinishPipe(g2, [*tokens, marker], limit)
                got = []
                self.assertEqual(worker.generate_with_reason([2, 3, 4, 5], limit, [], got.append), (1, expected))
                self.assertEqual(got, [6])


if __name__ == "__main__":
    unittest.main()
