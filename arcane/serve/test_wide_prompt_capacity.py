"""HTTP tests for the effective wide context limit; no model or GPU."""
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from universal_server import ContinuousBatchScheduler, ReplicaPool, ReplicaWorker, make_http_handler


class FakeEngine:
    arch, eos_id, ctx, slots, ready = "llama", 20, 4, 2, True
    card_spec = "mock"

    def __init__(self):
        self.positions = []
        self.single_calls = []

    def wide_step(self, entries):
        self.positions.extend(entries)
        return [tok + 1 for _, _, tok in entries]

    def generate_with_reason(self, prompt, limit, stop, on_token, on_flush=None, on_prefill=None):
        self.single_calls.append((len(prompt), limit))
        on_token(2)
        return (1, "length")

    def close(self):
        pass


class FakeTokenizer:
    def encode(self, text, parse_special=True):
        if text in ("<|eot_id|>", "<|end_of_text|>"):
            return [20]
        return [1] * text.count("x")

    def piece_bytes(self, tid):
        return b"a"


class WidePromptCapacityTests(unittest.TestCase):
    def set_up_server(self, *, wide=True, native_ctx=False):
        worker = FakeEngine()
        worker.has_native_ctx = native_ctx
        scheduler = ContinuousBatchScheduler(worker) if wide else None
        pool = ReplicaPool([ReplicaWorker(0, "0", worker, scheduler)])
        self.addCleanup(pool.close)
        handler = make_http_handler(pool, FakeTokenizer(), "mock", "fake-model", ["0"], 0)
        http = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=lambda: http.serve_forever(poll_interval=0.01))
        thread.start()
        self.addCleanup(http.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(http.shutdown)
        return worker, f"http://127.0.0.1:{http.server_port}"

    def post(self, base, prompt, *, stream=False, chat=False):
        route = "/v1/chat/completions" if chat else "/v1/completions"
        req = {"max_tokens": 2, "stream": stream}
        req.update({"messages": [{"role": "user", "content": prompt}]} if chat else {"prompt": prompt})
        request = Request(base + route, data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
        try:
            result = urlopen(request, timeout=2)
        except HTTPError as err:
            result = err
        with result:
            return result.getcode(), result.headers.get("Content-Type"), result.read()

    def test_oversize_wide_prompt_rejected_before_any_native_step_or_sse(self):
        worker, base = self.set_up_server()
        for chat in (False, True):
            for stream in (False, True):
                with self.subTest(chat=chat, stream=stream):
                    status, content_type, raw = self.post(base, "xxxxx", stream=stream, chat=chat)
                    self.assertEqual(status, 400)
                    self.assertEqual(content_type, "application/json")
                    error = json.loads(raw)["error"]
                    self.assertEqual(error["type"], "invalid_request_error")
                    self.assertIn(f"{7 if chat else 5} tokens", error["message"])
                    self.assertIn("effective context of 4 tokens", error["message"])
                    self.assertEqual(worker.positions, [])

    def test_full_prompt_rejected_and_decode_stays_within_slot_capacity(self):
        worker, base = self.set_up_server()
        status, _, raw = self.post(base, "xxxx")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"]["code"], "context_length_exceeded")
        self.assertFalse(worker.positions)
        for prompt, expected, count in (("xxx", 1, 3), ("xx", 2, 3)):
            before = len(worker.positions)
            status, _, raw = self.post(base, prompt)
            self.assertEqual(status, 200)
            obj = json.loads(raw)
            self.assertEqual(obj["usage"]["completion_tokens"], expected)
            self.assertEqual(obj["choices"][0]["text"], "a" * expected)
            self.assertEqual(obj["choices"][0]["finish_reason"], "length")
            self.assertEqual(len(worker.positions) - before, count)

    def test_legacy_single_slot_without_observed_context_is_unchanged(self):
        worker, base = self.set_up_server(wide=False)
        status, _, raw = self.post(base, "xxxxx")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["usage"]["completion_tokens"], 1)
        self.assertEqual(worker.positions, [])
        self.assertEqual(worker.single_calls, [(5, 2)])

    def test_native_single_slot_oversize_prompt_never_starts_generation(self):
        worker, base = self.set_up_server(wide=False, native_ctx=True)
        for chat in (False, True):
            for stream in (False, True):
                with self.subTest(chat=chat, stream=stream):
                    status, content_type, raw = self.post(base, "xxxxx", stream=stream, chat=chat)
                    self.assertEqual((status, content_type), (400, "application/json"))
                    error = json.loads(raw)["error"]
                    self.assertEqual(error["type"], "invalid_request_error")
                    self.assertIn(f"{7 if chat else 5} tokens", error["message"])
                    self.assertIn("effective context of 4 tokens", error["message"])
        self.assertEqual(worker.single_calls, [])
        status, _, raw = self.post(base, "xxxx")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"]["code"], "context_length_exceeded")
        self.assertEqual(worker.single_calls, [])
        status, _, raw = self.post(base, "xxx")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["usage"]["completion_tokens"], 1)
        self.assertEqual(worker.single_calls, [(3, 1)])


if __name__ == "__main__":
    unittest.main()
