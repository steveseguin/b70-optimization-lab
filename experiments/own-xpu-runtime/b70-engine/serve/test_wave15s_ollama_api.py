"""Wave-15S Ollama/OpenAI API hygiene: think switch (#290), Ollama timings (#291), structured outputs (#292).

CPU-only: the real HTTP handler runs against the deterministic worker fixtures from test_ollama_compat.
"""
import json
import time
import unittest

import universal_server as server
from test_ollama_compat import OllamaCompatTests
from test_tool_calling import QUESTION

DURATIONS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")


def open_webui_rates(doc):
    """Open WebUI's convert_ollama_usage_to_openai rate math (response.py, pinned f8e9e6c)."""
    def rate(count, duration):
        return round((count / (duration / 10_000_000)) * 100, 2) if duration > 0 else "N/A"
    return (rate(doc.get("eval_count", 0), doc.get("eval_duration", 0)),
            rate(doc.get("prompt_eval_count", 0), doc.get("prompt_eval_duration", 0)))


class _Fixture(unittest.TestCase):
    start = OllamaCompatTests.start
    request = OllamaCompatTests.request

    def chat(self, stream, **extra):
        status, headers, raw = self.request("POST", "/api/chat", {
            "model": "fixture", "messages": QUESTION, "stream": stream, **extra})
        self.assertEqual(status, 200, raw)
        rows = [json.loads(line) for line in raw.splitlines()]
        return rows


class ThinkSwitchTests(_Fixture):
    """#290: Ollama's boolean think maps to enable_thinking; strings/null keep the model default."""

    def test_boolean_thinking_reaches_qwen35_prompt_and_wire(self):
        engine = self.start()
        engine.arch = "qwen35"
        captured = []

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            closed = self.tokenizer.special.get("</think>") in ids
            captured.append(closed)
            output = b"Reason</think>Answer" if not closed else b"Answer"
            for value in output:
                on_token(value)
                if on_flush:
                    on_flush()
            return len(output), "stop"

        engine.generate_with_reason = generate
        for stream in (False, True):
            for think in (None, False, True, "medium"):
                with self.subTest(stream=stream, think=think):
                    rows = self.chat(stream, think=think)
                    self.assertEqual("".join(r["message"]["content"] for r in rows), "Answer")
                    self.assertEqual("".join(r["message"].get("thinking", "") for r in rows),
                                     "Reason" if think is True else "")
                    self.assertEqual(captured[-1], think is not True)
                    self.assertTrue(rows[-1]["done"])

    def test_boolean_thinking_preserves_defaults_and_existing_resolvers(self):
        omitted = server._ollama_chat_request({"messages": QUESTION})
        self.assertEqual(omitted, server._ollama_chat_request({"messages": QUESTION, "think": None}))
        self.assertEqual(omitted, server._ollama_chat_request({"messages": QUESTION, "think": "high"}))
        self.assertNotIn("enable_thinking", omitted)
        for val, qwen4, inkling in ((False, "off", 0.0), (True, "high", 0.9)):
            with self.subTest(think=val):
                req = server._ollama_chat_request({"messages": QUESTION, "think": val})
                self.assertIs(req["enable_thinking"], val)
                self.assertEqual(server._resolve_reasoning_effort(req), qwen4)
                self.assertEqual(server._resolve_inkling_effort(req), inkling)
                self.assertEqual(server._resolve_thinking("lfm3", req, "fixture"), val)
                self.assertFalse(server._resolve_thinking("llama", req, "fixture"))

    def test_openai_chat_template_kwargs_are_unchanged(self):
        for val in (True, False):
            req = {"messages": QUESTION, "chat_template_kwargs": {"enable_thinking": val}}
            self.assertEqual(server._resolve_thinking("lfm3", req, "fixture"), val)
            self.assertEqual(server._resolve_reasoning_effort(req), "high" if val else "off")

    def test_non_boolean_non_string_think_is_rejected_before_generation(self):
        self.start()
        for think in (1, 0, 1.5, [], {"level": "high"}):
            with self.subTest(think=think):
                status, headers, raw = self.request("POST", "/api/chat", {
                    "model": "fixture", "messages": QUESTION, "stream": False, "think": think})
                self.assertEqual(status, 400, raw)
                self.assertEqual(headers.get_content_type(), "application/json")
                self.assertIn("think", json.loads(raw)["error"])
        self.assertEqual(self.pool.primary.requests_total, 0)


class OllamaTimingTests(_Fixture):
    """#291: nanosecond timings on the final /api/chat event, from real wall time, never invented."""

    PREFILL_S = 0.03
    TOKEN_S = 0.01

    def install(self, output=b"Hello", restored=0, prefill=True, reason="stop"):
        engine = self.start()

        def generate(ids, limit, stops, on_token, on_flush=None, on_prefill=None, **kwargs):
            time.sleep(self.PREFILL_S)
            if prefill and on_prefill is not None:
                on_prefill(restored)
            for value in output:
                time.sleep(self.TOKEN_S)
                on_token(value)
                if on_flush:
                    on_flush()
            return len(output), reason

        engine.generate_with_reason = generate
        return engine

    def check_final(self, doc, prompt_duration=True, eval_duration=True, eval_count=5):
        self.assertTrue(doc["done"])
        self.assertEqual(doc["eval_count"], eval_count)
        self.assertGreater(doc["prompt_eval_count"], 0)
        self.assertEqual(doc["load_duration"], 0)
        for key in DURATIONS:
            if key in doc:
                self.assertIs(type(doc[key]), int, key)
                self.assertGreaterEqual(doc[key], 0, key)
        self.assertEqual("prompt_eval_duration" in doc, prompt_duration)
        self.assertEqual("eval_duration" in doc, eval_duration)
        if prompt_duration:
            self.assertGreaterEqual(doc["prompt_eval_duration"], int(self.PREFILL_S * 1e9 * 0.9))
        if eval_duration:
            self.assertGreaterEqual(doc["eval_duration"], int(eval_count * self.TOKEN_S * 1e9 * 0.9))
        self.assertGreaterEqual(doc["total_duration"],
                                doc.get("prompt_eval_duration", 0) + doc.get("eval_duration", 0))
        eval_rate, prompt_rate = open_webui_rates(doc)
        if eval_duration:
            self.assertIsInstance(eval_rate, float)
            self.assertLess(eval_rate, 1 / self.TOKEN_S * 1.2)  # ~100 tok/s fixture, not inflated
        else:
            self.assertEqual(eval_rate, "N/A")
        if not prompt_duration:
            self.assertEqual(prompt_rate, "N/A")

    def test_nonstream_and_stream_final_event_carry_timings(self):
        self.install()
        for stream in (False, True):
            with self.subTest(stream=stream):
                rows = self.chat(stream)
                for row in rows[:-1]:
                    self.assertFalse(row["done"])
                    for key in (*DURATIONS, "eval_count", "prompt_eval_count"):
                        self.assertNotIn(key, row)
                self.assertEqual("".join(r["message"]["content"] for r in rows), "Hello")
                self.check_final(rows[-1])

    def test_prefix_restore_keeps_full_prompt_count_but_omits_prompt_rate(self):
        self.install(restored=0)
        cold = self.chat(False)[-1]["prompt_eval_count"]
        self.install(restored=3)
        for stream in (False, True):
            with self.subTest(stream=stream):
                doc = self.chat(stream)[-1]
                self.check_final(doc, prompt_duration=False)
                self.assertEqual(doc["prompt_eval_count"], cold)

    def test_unknown_restore_receipt_omits_prompt_rate(self):
        self.install(restored=None)
        self.check_final(self.chat(False)[-1], prompt_duration=False)

    def test_missing_prefill_callback_falls_back_to_first_token(self):
        self.install(prefill=False)
        for stream in (False, True):
            with self.subTest(stream=stream):
                doc = self.chat(stream)[-1]
                # The first token closes the prompt phase; eval then spans the four later tokens.
                self.assertGreaterEqual(doc["prompt_eval_duration"], int((self.PREFILL_S + self.TOKEN_S) * 1e9 * 0.9))
                self.assertGreaterEqual(doc["eval_duration"], int(4 * self.TOKEN_S * 1e9 * 0.9))
                self.assertEqual(doc["eval_count"], 5)

    def test_zero_output_tokens_has_no_eval_duration(self):
        for prefill in (True, False):
            with self.subTest(prefill=prefill):
                self.install(output=b"", prefill=prefill)
                doc = self.chat(False)[-1]
                self.assertEqual(doc["eval_count"], 0)
                self.assertNotIn("eval_duration", doc)
                self.assertEqual("prompt_eval_duration" in doc, prefill)
                self.assertEqual(open_webui_rates(doc)[0], "N/A")

    def test_text_stop_times_only_counted_tokens(self):
        self.install(output=b"abcXYZdef", reason="length")
        for stream in (False, True):
            with self.subTest(stream=stream):
                rows = self.chat(stream, options={"stop": ["XYZ"]})
                doc = rows[-1]
                self.assertEqual("".join(r["message"]["content"] for r in rows), "abc")
                self.assertEqual(doc["done_reason"], "stop")
                self.assertEqual(doc["eval_count"], 6)
                self.assertIn("eval_duration", doc)
                self.check_final(doc, eval_count=6)

    def test_openai_routes_do_not_grow_ollama_fields(self):
        self.install()
        status, _, raw = self.request("POST", "/v1/chat/completions", {
            "model": "fixture", "messages": QUESTION, "stream": False})
        self.assertEqual(status, 200, raw)
        doc = json.loads(raw)
        for key in DURATIONS:
            self.assertNotIn(key, doc)
        self.assertEqual(doc["usage"]["completion_tokens"], 5)


class GenerationClockTests(unittest.TestCase):
    def test_no_generation_reports_only_total_and_load(self):
        clock = server._GenerationClock(time.perf_counter_ns())
        out = clock.fields(10, 0, 0, native_prefill=True)
        self.assertEqual(set(out), {"total_duration", "load_duration"})
        self.assertGreaterEqual(out["total_duration"], 0)

    def test_count_mismatch_omits_eval_duration(self):
        clock = server._GenerationClock(time.perf_counter_ns())
        clock.start()
        clock.prefill()
        clock.token(True)
        clock.token(True)
        clock.finish()
        self.assertNotIn("eval_duration", clock.fields(4, 3, 0, native_prefill=True))

    def test_boundary_before_generation_is_ignored(self):
        clock = server._GenerationClock(0)
        clock.start()
        clock.prefill_end = clock.gen_start - 1  # e.g. a stale callback from an earlier phase
        clock.first_token = None
        clock.finish()
        out = clock.fields(4, 0, 0, native_prefill=True)
        self.assertNotIn("prompt_eval_duration", out)
        self.assertNotIn("eval_duration", out)

    def test_batched_replica_ignores_pre_submit_prefill_callback(self):
        clock = server._GenerationClock(time.perf_counter_ns())
        clock.start()
        clock.prefill()  # continuous batching announces W/WM before the shared step runs
        time.sleep(0.02)
        clock.token(True)
        time.sleep(0.01)
        clock.token(True)
        clock.finish()
        out = clock.fields(4, 2, 0, native_prefill=False)
        self.assertGreaterEqual(out["prompt_eval_duration"], 18_000_000)
        self.assertGreater(out["eval_duration"], 0)


class StructuredOutputTests(_Fixture):
    """#292: explicit 400 for unsupported structured outputs; text/omitted keeps the plain-text path."""

    SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}

    def install(self):
        engine = self.start()

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            on_token(ord("A"))
            if on_flush:
                on_flush()
            return 1, "stop"

        engine.generate_with_reason = generate

    def test_structured_requests_are_rejected_before_generation(self):
        self.install()
        schema = self.SCHEMA
        cases = [
            ("/api/chat", "messages", QUESTION, {"format": "json"}, "format"),
            ("/api/chat", "messages", QUESTION, {"format": schema}, "format"),
            ("/v1/chat/completions", "messages", QUESTION, {"response_format": {"type": "json_object"}},
             "response_format"),
            ("/v1/chat/completions", "messages", QUESTION, {"response_format": {
                "type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}, "response_format"),
            ("/v1/chat/completions", "messages", QUESTION, {"response_format": "json"}, "response_format"),
            ("/v1/chat/completions", "messages", QUESTION, {"response_format": {"type": "regex"}}, "response_format"),
            ("/v1/completions", "prompt", "Answer", {"response_format": {"type": "json_object"}}, "response_format"),
        ]
        for path, key, value, setting, field in cases:
            for stream in (False, True):
                with self.subTest(path=path, setting=setting, stream=stream):
                    status, headers, raw = self.request("POST", path, {
                        "model": "fixture", key: value, "stream": stream, **setting}, request_id="format-test")
                    self.assertEqual(status, 400, raw)
                    self.assertEqual(headers.get_content_type(), "application/json")
                    self.assertEqual(headers["X-Request-Id"], "format-test")
                    err = json.loads(raw)["error"]
                    message = err if isinstance(err, str) else err["message"]
                    self.assertIsInstance(err, str if path == "/api/chat" else dict)
                    if path != "/api/chat":
                        self.assertEqual(err["type"], "invalid_request_error")
                    self.assertIn(field, message)
                    self.assertIn("not supported", message)
                    self.assertIn("constrained decoding", message)
        self.assertEqual(self.pool.primary.requests_total, 0)

    def test_text_output_controls_keep_existing_behavior(self):
        self.install()
        for path, key, setting in (("/api/chat", "format", None), ("/api/chat", "format", ""),
                                   ("/v1/chat/completions", "response_format", None),
                                   ("/v1/chat/completions", "response_format", {"type": "text"})):
            with self.subTest(path=path, setting=setting):
                status, _, raw = self.request("POST", path, {
                    "model": "fixture", "messages": QUESTION, "stream": False, key: setting})
                self.assertEqual(status, 200, raw)
                doc = json.loads(raw)
                msg = doc["message"] if path == "/api/chat" else doc["choices"][0]["message"]
                self.assertEqual(msg["content"], "A")

    def test_helper_contract(self):
        err = server._structured_output_error
        self.assertIsNone(err({}, ollama=False))
        self.assertIsNone(err({"response_format": {"type": "text"}}, ollama=False))
        self.assertIsNone(err({"format": ""}, ollama=True))
        # An Ollama request's format is not an OpenAI response_format, and vice versa.
        self.assertIsNone(err({"response_format": {"type": "json_object"}}, ollama=True))
        self.assertIsNone(err({"format": "json"}, ollama=False))
        for fmt in ({"type": "json_object"}, {"type": "json_schema", "json_schema": {}}, [], "text"):
            with self.subTest(fmt=fmt):
                self.assertIsNotNone(err({"response_format": fmt}, ollama=False))


if __name__ == "__main__":
    unittest.main()
