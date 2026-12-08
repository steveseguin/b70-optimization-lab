import contextlib
import importlib.util
import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).parents[1] / "bench-openai-long-context-suite.py"
SPEC = importlib.util.spec_from_file_location("bench_openai_long_context_suite", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeResponse:
    def __init__(self, events):
        self.lines = [f"data: {json.dumps(event)}\n".encode() for event in events]
        self.lines.append(b"data: [DONE]\n")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self.lines)


class StreamTokenIdentityTests(unittest.TestCase):
    def test_preserves_complete_stream_token_ids_and_digest(self) -> None:
        events = [
            {"choices": [{"token_ids": [7, 8], "delta": {"content": "ok"}}]},
            {"choices": [{"token_ids": [9], "delta": {"content": "!"}}]},
            {"usage": {"prompt_tokens": 12, "completion_tokens": 3,
                       "prompt_tokens_details": {"cached_tokens": 0}}, "choices": []},
        ]
        with patch.object(MODULE.urllib.request, "urlopen", return_value=FakeResponse(events)):
            row = MODULE.stream_chat(
                "http://127.0.0.1:1", "model", "prompt", 3, 1, 42, {}, True
            )
        self.assertEqual(row["token_ids"], [7, 8, 9])
        self.assertTrue(row["token_ids_complete"])
        self.assertEqual(
            row["token_ids_sha256"],
            "a41ad919bdd6044484ca97585e715e69b10493c6d5c044d08d761bffcfc835dd",
        )

    def test_marks_partial_stream_token_ids_incomplete(self) -> None:
        events = [
            {"choices": [{"token_ids": [7], "delta": {"content": "ok"}}]},
            {"usage": {"prompt_tokens": 12, "completion_tokens": 2}, "choices": []},
        ]
        with patch.object(MODULE.urllib.request, "urlopen", return_value=FakeResponse(events)):
            row = MODULE.stream_chat(
                "http://127.0.0.1:1", "model", "prompt", 2, 1, 42, {}, True
            )
        self.assertFalse(row["token_ids_complete"])


class ColdReceiptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.wire = b""
        self.requests = []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                test.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(test.wire)

            def log_message(self, *_args) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base_url = f"http://127.0.0.1:{server.server_port}"

    def receipt(self, *, finish="stop", done=b"data: [DONE]\n\n", cached=0, error=False, extra=None):
        case = {
            "id": "fixture",
            "project_code": "P42",
            "answer_phrase": "correct",
            "sort_order": "ascending",
            "arithmetic_result": 9,
        }
        answer = json.dumps(MODULE.expected_json(case))
        events = [{"choices": [{"delta": {"content": answer}}]}]
        if finish is not None:
            events.append({"choices": [{"delta": {}, "finish_reason": finish}]})
        events.append({
            "choices": [],
            "usage": {"prompt_tokens": 32768, "completion_tokens": 5,
                      "prompt_tokens_details": {"cached_tokens": cached}},
        })
        if error:
            events.append({"error": {"message": "fixture interrupted"}})
        self.wire = b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events) + done
        row = MODULE.stream_chat(self.base_url, "model", "prompt", 5, 1, 42, extra or {}, False)
        row.update(prompt_sha256="unique", validation=MODULE.validate(case, row["text"]))
        return row, MODULE.summarize([row])

    def test_complete_cold_stream_reaches_gate_with_unchanged_metrics(self) -> None:
        for finish in ("stop", "length"):
            with self.subTest(finish=finish):
                row, summary = self.receipt(finish=finish)
                self.assertTrue(summary["long_context_gate"]["passed"])
                self.assertTrue(row["stream_done"])
                self.assertEqual(row["finish_reasons"], [finish])
                self.assertEqual(row["chunk_count"], 1)
                self.assertEqual(row["completion_tokens"], 5)
                self.assertGreater(summary["prefill_tok_s_approx"]["median"], 0)

    def test_partial_or_invalid_streams_stay_diagnostic_only(self) -> None:
        for options in (
            {"done": b""},
            {"done": b"data: [DONE]"},
            {"finish": None},
            {"finish": "tool_calls"},
            {"error": True},
            {"cached": False},
            {"cached": None},
            {"cached": 12},
        ):
            with self.subTest(options=options):
                row, summary = self.receipt(**options)
                self.assertTrue(row["validation"]["pass"])
                self.assertEqual(row["completion_tokens"], 5)
                self.assertFalse(summary["long_context_gate"]["passed"])

    def test_rejects_suite_overrides_before_posting(self) -> None:
        for key in (
            "model", "messages", "prompt", "max_tokens", "max_completion_tokens",
            "seed", "temperature", "top_p", "stream", "stream_options",
            "return_token_ids", "n", "best_of",
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, rf"fixed suite fields: {key}$"):
                    MODULE.stream_chat(
                        self.base_url, "model", "prompt", 5, 1, 42, {key: None}, False
                    )
        self.assertEqual(self.requests, [])

    def test_cli_explains_conflicting_fields_before_loading_suite(self) -> None:
        argv = [
            str(SCRIPT), "--suite", "not-read.json", "--request-extra-json",
            '{"model":"other","messages":[],"max_tokens":7}',
        ]
        err = io.StringIO()
        with patch("sys.argv", argv), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as exc:
                MODULE.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("fixed suite fields: max_tokens, messages, model", err.getvalue())

    def test_backend_extras_preserve_the_wire_request(self) -> None:
        _, summary = self.receipt(extra={"chat_template_kwargs": {"enable_thinking": False}})
        self.assertTrue(summary["long_context_gate"]["passed"])
        self.assertEqual(self.requests, [{
            "model": "model",
            "messages": [{"role": "user", "content": "prompt"}],
            "max_tokens": 5,
            "temperature": 0,
            "top_p": 1,
            "seed": 42,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }])


if __name__ == "__main__":
    unittest.main()
