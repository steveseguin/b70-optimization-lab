import contextlib
import hashlib
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

import bench_qwen4_localmaxxing as bench


REPORTED_USAGE = {
    "prompt_tokens": 14,
    "completion_tokens": 120,
    "prompt_tokens_details": {"cached_tokens": 0},
}


def fake_sse(usage, events=None):
    if events is None:
        events = [{"choices": [{"delta": {"content": "x"}}]}] * 105
        events.append({"choices": [{"finish_reason": "length"}]})
    if usage is not None:
        events.append({"choices": [], "usage": usage})
    return contextlib.nullcontext(
        [f"data: {json.dumps(event)}\n\n".encode() for event in events]
        + [b"data: [DONE]\n\n"]
    )


def suite_rows(row):
    return [
        dict(row, prompt_sha256=str(i), prompt_class=f"class-{i % 6}",
             tok_s_1_100_intervals_after_ttft=100.0)
        for i in range(12)
    ]


class ChatDeliveryTest(unittest.TestCase):
    def read(self, deltas, ticks, *, done=True, api_mode="chat"):
        choices = [x if api_mode != "chat" else {"delta": x} for x in deltas]
        lines = [f"data: {json.dumps({'choices': [c]})}\n".encode() for c in choices]
        if done:
            lines.append(b"data: [DONE]\n")
        with (patch.object(bench.urllib.request, "urlopen", return_value=contextlib.nullcontext(lines)),
              patch.object(bench.time, "perf_counter", side_effect=ticks)):
            return bench.post_stream_prompt(
                base_url="http://127.0.0.1:1", model="synthetic", prompt="hello",
                max_tokens=512, timeout=1, api_mode=api_mode,
            )

    def test_distinguishes_reasoning_whitespace_visible_and_terminal(self):
        row = self.read([
            {"role": "assistant"}, {"reasoning": "thinking"}, {"content": " "},
            {"reasoning_content": "done", "content": "answer"}, {"content": "!"},
        ], [10, 11, 12, 13, 15, 17, 18])
        self.assertEqual(row["ttft_s"], 1)
        self.assertEqual(row["chunk_offsets_s"], [1, 2, 3, 5])
        self.assertEqual(row["text_preview"], "thinking doneanswer!")
        self.assertEqual(row["sse_done_s"], 7)
        self.assertEqual(row["elapsed_s"], 8)
        self.assertEqual(row["chat_delivery"], {
            "first_reasoning_s": 1, "first_visible_content_s": 3, "last_visible_content_s": 5,
            "visible_content_events": 2, "visible_gap_p95_ms": 2000, "visible_gap_p99_ms": 2000,
        })

    def test_reasoning_only_and_premature_eof_remain_missing(self):
        row = self.read([{"reasoning_content": "thinking"}, {"content": " "}],
                        [10, 11, 12, 13], done=False)
        self.assertIsNone(row["sse_done_s"])
        self.assertIsNone(row["chat_delivery"]["first_visible_content_s"])
        self.assertIsNone(row["chat_delivery"]["last_visible_content_s"])
        self.assertIsNone(row["chat_delivery"]["visible_gap_p95_ms"])

    def test_raw_completion_text_is_not_classified_as_chat_content(self):
        row = self.read([{"text": "<think>"}], [10, 11, 12, 13], api_mode="completions")
        self.assertIsNone(row["chat_delivery"])
        self.assertEqual(row["text_preview"], "<think>")
        self.assertEqual(row["sse_done_s"], 2)

    def test_suite_counts_missing_visible_answers_without_changing_gate(self):
        ready = self.read([{"content": "x"}], [10, 11, 12, 13])
        missing = self.read([{"reasoning": "thinking"}], [10, 11, 12, 13])
        prompts = [{"id": str(i), "prompt": str(i), "prompt_class": "code"} for i in range(2)]
        with (patch.object(bench, "load_realistic_suite", return_value=({}, prompts)),
              patch.object(bench, "post_stream_prompt", side_effect=[ready, missing]),
              patch.object(bench, "detect_host_hardware", return_value={}),
              contextlib.redirect_stderr(io.StringIO())):
            result = bench.run_benchmark_suite(
                base_url="http://127.0.0.1:1", model="synthetic", suite_path=Path("suite"),
                max_tokens=512, metric_tokens=100, api_mode="chat", enable_thinking=True,
                timeout=1, cards=[0],
            )
        self.assertEqual(result["summary"]["chat_first_visible_content_ms"], {
            "count": 1, "missing": 1, "median": 1000,
        })
        self.assertFalse(result["realistic_final_gate"]["passed"])


class PromotionUsageTest(unittest.TestCase):
    def read_row(self, usage):
        with patch.object(bench.urllib.request, "urlopen", return_value=fake_sse(usage)):
            return bench.post_stream_prompt(
                base_url="http://127.0.0.1:1", model="synthetic",
                prompt="synthetic prompt", max_tokens=512, timeout=1,
            )

    def gate(self, row):
        return bench.evaluate_promotion_gate(
            rows=suite_rows(row), suite_prompt_count=12, max_tokens=512, metric_tokens=100,
        )

    def test_preserves_both_fragments_in_one_timed_event(self):
        events = [
            {"choices": [{"delta": {"reasoning_content": "think ", "content": "answer",
                                    "reasoning": "alternate alias"}}]},
            {"choices": [{"delta": {"content": "!"}}]},
        ]
        with patch.object(
            bench.urllib.request, "urlopen", return_value=fake_sse(REPORTED_USAGE, events)
        ):
            row = bench.post_stream_prompt(
                base_url="http://127.0.0.1:1", model="synthetic",
                prompt="synthetic prompt", max_tokens=512, timeout=1, enable_thinking=True,
            )
        self.assertEqual(row["chunk_count"], 2)
        self.assertEqual(row["text_preview"], "think answer!")
        self.assertEqual(row["output_sha256"], hashlib.sha256(b"think answer!").hexdigest())

    def test_complete_usage_with_explicit_zero_passes(self):
        row = self.read_row(REPORTED_USAGE)
        self.assertTrue(self.gate(row)["passed"])
        self.assertEqual((row["prompt_tokens"], row["completion_tokens"]), (14, 120))
        self.assertNotEqual(row["completion_tokens"], row["chunk_count"])

    def test_missing_usage_is_diagnostic_only(self):
        row = self.read_row(None)
        self.assertIn("missing_server_reported_usage", self.gate(row)["promotion_failures"])
        self.assertEqual(row["prompt_tokens"], 2)
        self.assertEqual(row["completion_tokens"], 105)
        self.assertIsNone(row["cached_tokens"])

    def test_missing_and_invalid_cache_are_not_zero(self):
        for details in ({}, {"cached_tokens": False}, {"cached_tokens": "0"}, {"cached_tokens": -1}):
            with self.subTest(details=details):
                row = self.read_row(dict(REPORTED_USAGE, prompt_tokens_details=details))
                self.assertIn("nonzero_or_missing_cached_tokens", self.gate(row)["promotion_failures"])
                self.assertIsNone(row["cached_tokens"])

    def test_positive_cache_is_valid_usage_but_not_cold(self):
        row = self.read_row(dict(REPORTED_USAGE, prompt_tokens_details={"cached_tokens": 4}))
        self.assertEqual(self.gate(row)["promotion_failures"], ["nonzero_or_missing_cached_tokens"])
        self.assertEqual(row["cached_tokens"], 4)

    def test_missing_or_invalid_token_totals_cannot_promote(self):
        for key in ("prompt_tokens", "completion_tokens"):
            for bad in (None, False, "120", -1):
                with self.subTest(key=key, bad=bad):
                    row = self.read_row(dict(REPORTED_USAGE, **{key: bad}))
                    self.assertIn("missing_server_reported_usage", self.gate(row)["promotion_failures"])

    def test_transport_completion_gate_over_loopback(self):
        def frame(event):
            return f"data: {json.dumps(event)}\n\n".encode()

        text = frame({"choices": [{"delta": {"content": "x"}}]}) * 105
        usage = frame({"usage": REPORTED_USAGE})
        stop = frame({"choices": [{"finish_reason": "stop"}]})
        length = frame({"choices": [{"finish_reason": "length"}]})
        done = b"data: [DONE]\n\n"
        cases = {
            "/stop": (stop + usage + done, []),
            "/length": (length + usage + done, []),
            "/eof-before-usage": (length, ["missing_stream_done_marker", "missing_server_reported_usage"]),
            "/eof-after-usage": (length + usage, ["missing_stream_done_marker"]),
            "/partial-marker": (length + usage + b"data: [DONE]", ["missing_stream_done_marker"]),
            "/no-finish": (usage + done, ["missing_or_unexpected_finish_reason"]),
            "/unsupported-finish": (frame({"choices": [{"finish_reason": "content_filter"}]}) + usage + done,
                                    ["missing_or_unexpected_finish_reason"]),
            "/in-band-error": (length + usage + frame({"error": {"message": "fixture error"}}) + done,
                               ["stream_error_or_unrecorded_error_status"]),
        }

        class Fixture(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                response = text + cases[self.path.removesuffix("/v1/chat/completions")][0]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                for path, (_, failures) in cases.items():
                    with self.subTest(path=path):
                        row = bench.post_stream_prompt(
                            base_url=f"http://127.0.0.1:{server.server_port}{path}",
                            model="synthetic", prompt="synthetic prompt", max_tokens=512, timeout=2,
                        )
                        gate = self.gate(row)
                        self.assertEqual(gate["passed"], not failures)
                        for failure in failures:
                            self.assertIn(failure, gate["promotion_failures"])
                        self.assertEqual(row["chunk_count"], 105)
                        self.assertEqual(row["output_sha256"], hashlib.sha256(b"x" * 105).hexdigest())
            finally:
                server.shutdown()
                thread.join()

    def test_saved_gate_is_recomputed_before_submission(self):
        complete = self.read_row(REPORTED_USAGE)
        for case, row, expected in (
            ("fresh", complete, 0),
            ("legacy", {k: v for k, v in complete.items() if k != "usage_reported"}, 2),
            ("termination-unproven", {k: v for k, v in complete.items()
                                       if k not in {"stream_done_received", "stream_error_received"}}, 2),
            ("uncached-unproven", self.read_row(None), 2),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                saved = Path(tmp) / "input.json"
                out = Path(tmp) / "output.json"
                saved.write_text(json.dumps({"benchmark_result": {
                    "max_tokens": 512, "metric_tokens": 100,
                    "hardware": {"hwClass": "DISCRETE_GPU", "gpuName": "Synthetic", "gpuCount": 1},
                    "rows": suite_rows(row),
                    "realistic_final_gate": {"passed": True, "cached_tokens_all_zero": True, "suite_prompt_count": 12},
                    "summary": {
                        "class_balanced_tok_s_1_100_intervals_after_ttft": {"median": 100.0},
                        "tok_s_wall_full": {"median": 90.0},
                        "ttft_ms": {"median": 100.0},
                    },
                }}), encoding="utf-8")
                with (
                    patch.object(bench, "load_localmaxxing_api_key", side_effect=AssertionError("unexpected auth lookup")),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    flags = ["--dry-run"] if expected == 0 else ["--submit"]
                    actual = bench.main(["--from-result", str(saved), "--out", str(out), *flags])
                self.assertEqual(actual, expected)
                gate = json.loads(out.read_text(encoding="utf-8"))["benchmark_result"]["realistic_final_gate"]
                self.assertEqual(gate["passed"], expected == 0)


if __name__ == "__main__":
    unittest.main()
