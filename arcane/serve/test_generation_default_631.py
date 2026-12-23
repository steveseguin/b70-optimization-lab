"""#631: omitted generation limits mean EOS or remaining context room, never a silent 512-token cap."""
import contextlib
import io
import json
import unittest

import universal_server as server
from test_wave15l_serving import make_request, run
from test_worker_capabilities import worker_with_handshake


class Tokenizer:
    def encode(self, text, parse_special=True):
        return [7] * max(1, len(text) // 16)

    def piece_bytes(self, tid):
        return b"A"


class OmittedGenerationLimitTests(unittest.TestCase):
    def setUp(self):
        self.engine = worker_with_handshake(
            b"@@CAP g2=1 sampling=0\n",
            b"@@READY arch=llama ctx=4096 slots=1\n",
        )
        self.engine.arch = "llama"
        self.engine.eos_id = 2
        self.replica = server.ReplicaWorker(0, "0", self.engine, None)
        self.pool = server.ReplicaPool([self.replica])
        self.tok = Tokenizer()
        self.handler = server.make_http_handler(
            self.pool, self.tok, "test", "fixture", ["0"], 0, tool_dialect="off")
        self.calls = []
        self.replica.generate_with_reason = self._fake_generate

    def _fake_generate(self, prompt_ids, max_tokens, stop_ids, on_token, on_flush=None,
                       on_prefill=None, **_kwargs):
        self.calls.append((len(prompt_ids), max_tokens))
        if on_prefill is not None:
            on_prefill(0)
        emitted = min(3, max_tokens)
        for _ in range(emitted):
            on_token(65)
        if on_flush is not None:
            on_flush()
        return emitted, "stop" if max_tokens > 3 else "length"

    def post(self, path, payload):
        status, headers, raw = run(make_request(self.handler, path, payload))
        ctype = headers.get("Content-Type", "")
        if ctype.startswith("text/event-stream"):
            body = [json.loads(line[6:]) for line in raw.splitlines()
                    if line.startswith(b"data: ") and line != b"data: [DONE]"]
        elif ctype.startswith("application/x-ndjson"):
            body = [json.loads(line) for line in raw.splitlines() if line]
        else:
            body = json.loads(raw)
        return status, headers, body

    def room_for_last_call(self):
        prompt_count, budget = self.calls[-1]
        expected = server._generation_room(self.engine, prompt_count)
        if expected is not None:
            expected = min(server._MAX_GENERATION_TOKENS, expected)
        return prompt_count, budget, expected

    def assert_context_room_budget(self):
        _, budget, expected = self.room_for_last_call()
        self.assertIsNotNone(expected)
        self.assertGreater(expected, 512, "fixture prompt must leave more than 512 tokens of room")
        self.assertEqual(budget, expected)
        self.assertNotEqual(budget, 512)

    def test_chat_completions_omitted_and_null_limits_stream_and_non_stream(self):
        variants = (
            {},
            {"max_tokens": None},
            {"max_completion_tokens": None},
            {"max_tokens": None, "max_completion_tokens": None},
        )
        for stream in (False, True):
            for extra in variants:
                with self.subTest(stream=stream, extra=extra):
                    payload = {"model": "fixture", "messages": [{"role": "user", "content": "hello"}],
                               "stream": stream, **extra}
                    status, _, body = self.post("/v1/chat/completions", payload)
                    self.assertEqual(status, 200, body)
                    self.assert_context_room_budget()
                    if not stream:
                        self.assertEqual(body["usage"]["completion_tokens"], 3)
                        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
                    else:
                        self.assertEqual(body[-1]["choices"][0]["finish_reason"], "stop")

    def test_chat_completions_explicit_limits_and_precedence(self):
        cases = (
            ({"max_tokens": 200}, 200),
            ({"max_completion_tokens": 150}, 150),
            ({"max_tokens": 200, "max_completion_tokens": 150}, 150),
            ({"max_tokens": None, "max_completion_tokens": 150}, 150),
            ({"max_tokens": 200, "max_completion_tokens": None}, 200),
            ({"max_tokens": 0}, 0),
        )
        for stream in (False, True):
            for extra, expected in cases:
                with self.subTest(stream=stream, extra=extra):
                    status, _, body = self.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "hello"}], "stream": stream, **extra})
                    self.assertEqual(status, 200, body)
                    self.assertEqual(self.calls[-1][1], expected)

    def test_ollama_chat_num_predict_omitted_minus_one_and_explicit(self):
        payloads = (
            ({"model": "fixture", "messages": [{"role": "user", "content": "hi"}]}, "room"),
            ({"model": "fixture", "messages": [{"role": "user", "content": "hi"}], "options": {}}, "room"),
            ({"model": "fixture", "messages": [{"role": "user", "content": "hi"}],
              "options": {"num_predict": -1}}, "room"),
            ({"model": "fixture", "messages": [{"role": "user", "content": "hi"}],
              "options": {"num_predict": 200}}, 200),
        )
        for stream in (False, True):
            for base, expected in payloads:
                with self.subTest(path="/api/chat", stream=stream, base=base):
                    payload = {**base, "stream": stream}
                    status, _, body = self.post("/api/chat", payload)
                    self.assertEqual(status, 200, body)
                    if expected == "room":
                        self.assert_context_room_budget()
                    else:
                        self.assertEqual(self.calls[-1][1], expected)

    def test_ollama_generate_omitted_num_predict_uses_room(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, body = self.post("/api/generate", {"model": "fixture", "prompt": "hi", "stream": stream})
                self.assertEqual(status, 200, body)
                self.assert_context_room_budget()

    def test_completions_endpoint_omitted_and_explicit_limits(self):
        cases = (
            ({}, "room"),
            ({"max_tokens": None}, "room"),
            ({"max_completion_tokens": 150}, 150),
            ({"max_tokens": 200}, 200),
            ({"max_tokens": 200, "max_completion_tokens": 150}, 150),
        )
        for stream in (False, True):
            for extra, expected in cases:
                with self.subTest(stream=stream, extra=extra):
                    status, _, body = self.post("/v1/completions", {"prompt": "hello", "stream": stream, **extra})
                    self.assertEqual(status, 200, body)
                    if expected == "room":
                        self.assert_context_room_budget()
                    else:
                        self.assertEqual(self.calls[-1][1], expected)
                    if not stream:
                        self.assertEqual(body["object"], "text_completion")

    def test_room_below_512_clamps_cleanly(self):
        for room_left in (100, 5, 1):
            for path, payload in (
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                ("/api/chat", {"model": "fixture", "messages": [{"role": "user", "content": "hi"}],
                               "options": {"num_predict": -1}}),
            ):
                with self.subTest(path=path, room_left=room_left):
                    # Measure prompt length once with an explicit tiny budget, then size ctx to it.
                    self.calls.clear()
                    self.engine.ctx = 4096
                    self.assertEqual(self.post(path, {**payload, "max_tokens": 1})[0], 200)
                    prompt_len = self.calls[-1][0]
                    self.engine.ctx = prompt_len + room_left
                    self.calls.clear()
                    status, _, body = self.post(path, payload)
                    self.assertEqual(status, 200, body)
                    self.assertEqual(self.calls[-1][1], room_left)
                    self.assertLess(self.calls[-1][1], 512)

    def test_prompt_leaving_no_room_returns_context_length_exceeded_without_generating(self):
        self.calls.clear()
        self.assertEqual(self.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})[0], 200)
        prompt_len = self.calls[-1][0]
        self.engine.ctx = prompt_len  # room == 0
        self.calls.clear()
        with contextlib.redirect_stderr(io.StringIO()):
            for path, payload in (
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True}),
                ("/api/chat", {"model": "fixture", "messages": [{"role": "user", "content": "hi"}]}),
                ("/api/chat", {"model": "fixture", "messages": [{"role": "user", "content": "hi"}],
                               "options": {"num_predict": -1}}),
            ):
                with self.subTest(path=path, payload=payload):
                    status, _, body = self.post(path, payload)
                    self.assertEqual(status, 400, body)
                    self.assertEqual(body["error"]["code"] if isinstance(body["error"], dict)
                                     else body["code"], "context_length_exceeded")
        self.assertEqual(self.calls, [])

    def test_legacy_engine_without_native_room_falls_back_to_max_generation_tokens(self):
        self.engine.has_native_ctx = False  # _generation_room returns None
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, body = self.post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "hi"}], "stream": stream})
                self.assertEqual(status, 200, body)
                self.assertEqual(self.calls[-1][1], server._MAX_GENERATION_TOKENS)

    def test_invalid_openai_limits_keep_validation_errors(self):
        bad_values = (-1, -3, True, False, "200", 1.5, server._MAX_GENERATION_TOKENS + 1)
        for field in ("max_tokens", "max_completion_tokens"):
            for value in bad_values:
                with self.subTest(field=field, value=value):
                    before = len(self.calls)
                    status, _, body = self.post("/v1/chat/completions", {
                        "messages": [{"role": "user", "content": "hi"}], field: value})
                    self.assertEqual(status, 400, body)
                    self.assertEqual(body["error"]["message"],
                                     f"{field} must be an integer between 0 and {server._MAX_GENERATION_TOKENS}")
                    self.assertEqual(len(self.calls), before)
        # Invalid max_completion_tokens still wins over a valid max_tokens and is rejected.
        status, _, body = self.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200, "max_completion_tokens": -1})
        self.assertEqual(status, 400)
        self.assertIn("max_completion_tokens must be an integer", body["error"]["message"])

    def test_invalid_ollama_num_predict_keeps_validation_errors(self):
        for value in (-2, True, False, "200", None, 1.5, server._MAX_GENERATION_TOKENS + 1):
            with self.subTest(value=value):
                before = len(self.calls)
                status, _, body = self.post("/api/chat", {
                    "model": "fixture", "messages": [{"role": "user", "content": "hi"}],
                    "options": {"num_predict": value}})
                self.assertEqual(status, 400, body)
                self.assertIsInstance(body["error"], str)
                self.assertIn("num_predict must be an integer between -1 and", body["error"])
                self.assertEqual(len(self.calls), before)

    def test_anthropic_max_tokens_remains_required(self):
        status, _, body = self.post("/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400)
        self.assertEqual(self.calls, [])
        status, _, body = self.post("/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200})
        self.assertEqual(status, 200, body)
        self.assertEqual(self.calls[-1][1], 200)

    def test_v1_responses_is_not_a_generation_route(self):
        # /v1/responses appears in _GENERATION_PATHS for admission, but _post serves no Responses handler.
        status, _, _ = self.post("/v1/responses", {"input": "hi"})
        self.assertEqual(status, 404)
        self.assertEqual(self.calls, [])


class EngineWorkerUnboundedBudgetTests(unittest.TestCase):
    """Wire-level check that G/G2 receives a safe budget for _MAX_GENERATION_TOKENS and room clamps."""

    def test_wire_budget_and_context_exhaustion(self):
        engine = worker_with_handshake(
            b"@@CAP g2=1 sampling=0\n",
            b"@@READY arch=llama ctx=32 slots=1\n",
        )
        sent = []

        def write(wire):
            sent.append(wire)
            reply = b""
            for line in wire.splitlines():
                if line == b"R":
                    reply += b"@@OK\n"
                elif line.startswith(b"F "):
                    reply += b"@@FED %d 65 1.0 restored=0\n" % (line.count(b" ") + 1)
                elif line.startswith((b"G ", b"G2 ")):
                    budget = int(line.split()[1])
                    n = min(budget, 4)
                    reply += b"@@TOK 65\n" * n + b"@@DONE %d 1.0\n" % n
            engine._rx_buf.extend(reply)

        engine._write_all = write
        # has_native_ctx=True from ctx=32: _MAX_GENERATION_TOKENS must clamp to ctx - prompt_len.
        count, reason = engine.generate_with_reason([5, 6, 7], server._MAX_GENERATION_TOKENS, [2], lambda _t: None)
        self.assertEqual((count, reason), (4, "stop"))
        self.assertIn(b"\nG2 29 ", sent[-1])
        # room == 0 raises ContextLengthExceeded cleanly without writing to the pipe.
        with self.assertRaises(server.ContextLengthExceeded):
            engine.generate_with_reason(list(range(32)), server._MAX_GENERATION_TOKENS, [2], lambda _t: None)
        self.assertEqual(len(sent), 1)
        # room is None on legacy engines: _MAX_GENERATION_TOKENS itself is accepted and fits int32 on the wire.
        engine.has_native_ctx = False
        count, _ = engine.generate_with_reason([5, 6, 7], server._MAX_GENERATION_TOKENS, [2], lambda _t: None)
        self.assertEqual(count, 4)
        self.assertIn(b"\nG2 %d " % server._MAX_GENERATION_TOKENS, sent[-1])


if __name__ == "__main__":
    unittest.main()
