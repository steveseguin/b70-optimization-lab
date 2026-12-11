"""Loopback tool-capability checks for the Arcane HTTP wrapper.

Ported from contributor PR #202 ("reject unsupported tool turns cleanly").
The PR predates native tool calling (Wave-15N, Issue #278), so its blanket
reject in ``do_POST`` is not applied; ``ToolPrompt.prepare`` already validates
tool turns before a replica is acquired. These tests keep the PR's contract on
the current server: with no tool dialect, every structured tool turn gets a
clean HTTP 400 ``invalid_request_error`` that says "not supported", keeps the
request ID, and never takes a replica. One deliberate difference from the PR:
a ``role: "tool"`` message is tool history here, so without a dialect it is
rejected rather than passed through as plain text. A final test checks that
an enabled dialect still lets tool requests reach the engine.
"""
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from universal_server import ReplicaPool, ReplicaWorker, make_http_handler


class FakeEngine:
    arch, eos_id, ctx, slots, ready = "qwen4exp", 20, 512, 1, True
    card_spec = "mock"

    def generate_with_reason(self, prompt, limit, stop, on_token, on_flush=None, on_prefill=None):
        on_token(2)
        return 1, "length"

    def close(self):
        pass


class FakeTokenizer:
    def encode(self, text, parse_special=True):
        return [20] if text == "<|im_end|>" else [1]

    def piece_bytes(self, tid):
        return b"a"


class CountingPool(ReplicaPool):
    acquisitions = 0

    def acquire(self):
        self.acquisitions += 1
        return super().acquire()


STATUS_TOOL = {"type": "function", "function": {"name": "status", "parameters": {"type": "object"}}}


class ToolCapabilityTests(unittest.TestCase):
    tool_dialect = "auto"  # an empty template detects no dialect

    def setUp(self):
        self.pool = CountingPool([ReplicaWorker(0, "0", FakeEngine(), None)])
        handler = make_http_handler(self.pool, FakeTokenizer(), "mock", "fake-model", ["0"], 0,
                                    tool_dialect=self.tool_dialect)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=lambda: self.http.serve_forever(poll_interval=0.01))
        thread.start()
        self.addCleanup(self.pool.close)
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.http.shutdown)

    def post(self, *, stream, **fields):
        data = {"messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 1, "stream": stream, **fields}
        req = Request(f"http://127.0.0.1:{self.http.server_port}/v1/chat/completions",
                      data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json", "X-Request-Id": "tool-test"})
        try:
            response = urlopen(req, timeout=2)
        except HTTPError as err:
            response = err
        with response:
            return response.status, response.headers, response.read()

    def assert_rejected(self, status, headers, raw):
        self.assertEqual(status, 400)
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(headers["X-Request-Id"], "tool-test")
        error = json.loads(raw)["error"]
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertIn("not supported", error["message"])


class NoDialectTests(ToolCapabilityTests):
    def test_required_tool_choice_without_tools_across_native_arches(self):
        for arch in ("qwen4exp", "inkling2", "inkling2_loop", "lfm3"):
            self.pool.primary.engine.arch = arch
            for stream in (False, True):
                with self.subTest(arch=arch, stream=stream):
                    self.assert_rejected(*self.post(stream=stream, tool_choice="required"))
        self.assertEqual(self.pool.acquisitions, 0)

    def test_structured_turns_reject_before_acquiring_replica(self):
        cases = (
            {"tools": [STATUS_TOOL], "tool_choice": "none"},
            {"tool_choice": "required"},
            {"tool_choice": "auto"},
            {"tool_choice": {"type": "function", "function": {"name": "status"}}},
            {"functions": [{"name": "status"}]},
            {"function_call": {"name": "status"}},
            {"messages": [{"role": "assistant", "tool_calls": [{"id": "call_a"}]}]},
            {"messages": [{"role": "assistant", "function_call": {"name": "status"}}]},
            {"messages": [{"role": "tool", "content": "ready", "tool_call_id": "call_a"}]},
            {"messages": [{"role": "function", "name": "status", "content": "ready"}]},
            # PR #202 passed this through as text; it is tool history on the current server.
            {"messages": [{"role": "tool", "content": "plain text"}]},
        )
        for stream in (False, True):
            for fields in cases:
                with self.subTest(stream=stream, fields=fields):
                    self.assert_rejected(*self.post(stream=stream, **fields))
        self.assertEqual(self.pool.acquisitions, 0)

    def test_text_only_compatibility(self):
        for stream in (False, True):
            for fields in ({}, {"tools": [], "functions": [], "tool_choice": "none",
                                "function_call": "none", "temperature": 0}):
                with self.subTest(stream=stream, fields=fields):
                    status, headers, raw = self.post(stream=stream, **fields)
                    self.assertEqual(status, 200)
                    self.assertEqual(headers["X-Request-Id"], "tool-test")
                    if stream:
                        self.assertIn(b"data: [DONE]", raw)
                    else:
                        self.assertEqual(json.loads(raw)["usage"]["completion_tokens"], 1)
        self.assertEqual(self.pool.acquisitions, 4)


class EnabledDialectTests(ToolCapabilityTests):
    """The capability guard must not block native tool calling (Issue #278)."""
    tool_dialect = "chatml_qwen"

    def test_tool_turns_reach_engine(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, headers, _ = self.post(stream=stream, tools=[STATUS_TOOL], tool_choice="auto")
                self.assertEqual(status, 200)
                self.assertEqual(headers["X-Request-Id"], "tool-test")
        self.assertEqual(self.pool.acquisitions, 2)

    def test_invalid_tool_choice_still_rejects_before_acquiring_replica(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, headers, raw = self.post(stream=stream, tool_choice="required")
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(raw)["error"]["type"], "invalid_request_error")
                status, _, raw = self.post(stream=stream, functions=[{"name": "status"}])
                self.assertEqual(status, 400)
                self.assertIn("not supported", json.loads(raw)["error"]["message"])
        self.assertEqual(self.pool.acquisitions, 0)


if __name__ == "__main__":
    unittest.main()
