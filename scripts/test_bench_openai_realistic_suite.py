"""Offline checks for visible timing and benchmark stream completion."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "realistic_bench", Path(__file__).with_name("bench-openai-realistic-suite.py")
)
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def measure(deltas, api_mode="chat"):
    start = 100.0
    clock = [start]

    def reply():
        for offset, choice in deltas:
            clock[0] = start + offset
            yield ("data:" + json.dumps({"choices": [choice]}) + "\n").encode()
        clock[0] = start + 3.0
        yield b"data: [DONE]\n"

    response = SimpleNamespace(headers={})
    lines = iter(reply())

    class Response:
        headers = response.headers

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def __iter__(self):
            return lines

    with patch.object(BENCH.urllib.request, "urlopen", return_value=Response()), \
         patch.object(BENCH.time, "perf_counter", side_effect=lambda: clock[0]):
        return BENCH.post_stream(
            base_url="http://offline.invalid", model="fixture", prompt="Prompt",
            max_tokens=512, timeout=1, api_mode=api_mode, seed=None, request_extra={},
            return_token_ids=True, system_prompt=None,
        )


class VisibleChatTimingTest(unittest.TestCase):
    def test_ignores_token_ids_reasoning_and_whitespace_until_visible_content(self):
        row = measure([
            (0.25, {"token_ids": [1], "delta": {"role": "assistant"}}),
            (0.5, {"token_ids": [2], "delta": {"reasoning_content": "private"}}),
            (0.75, {"token_ids": [3], "delta": {"reasoning": "legacy"}}),
            (1.0, {"token_ids": [4], "delta": {"content": " \n"}}),
            (1.5, {"token_ids": [5], "delta": {"content": "Answer."}}),
            (2.0, {"token_ids": [6], "delta": {"content": " More."}}),
        ])
        self.assertEqual(row["ttft_s"], 0.25)
        self.assertEqual(row["first_visible_content_s"], 1.5)
        self.assertEqual(row["token_id_offsets_s"], [0.25, 0.5, 0.75, 1.0, 1.5, 2.0])

    def test_reasoning_only_response_does_not_invent_an_answer_timestamp(self):
        row = measure([(0.25, {"token_ids": [1], "delta": {"reasoning": "thinking"}})])
        self.assertEqual(row["ttft_s"], 0.25)
        self.assertIsNone(row["first_visible_content_s"])

    def test_raw_completions_have_no_separate_visible_content_metric(self):
        row = measure([(0.5, {"text": "raw output", "token_ids": [1]})], api_mode="completions")
        self.assertEqual(row["ttft_s"], 0.5)
        self.assertIsNone(row["first_visible_content_s"])


SCRIPT = Path(__file__).with_name("bench-openai-realistic-suite.py")


def frame(value):
    return ("data: " + json.dumps(value) + "\n\n").encode()


class StreamPromotionTest(unittest.TestCase):
    def test_protocol_and_output_cap(self):
        # api, finish type, reported count, cached count, DONE, error, override, expected failures
        cases = {
            "chat-limit": ("chat", "length", 512, 0, True, False, {}, ()),
            "chat-eos": ("chat", "stop", 120, 0, True, False, {}, ()),
            "chat-eof": ("chat", "length", 512, 0, False, False, {}, ("missing_stream_terminal",)),
            "chat-error": ("chat", "length", 512, 0, True, True, {}, ("stream_reported_error",)),
            "chat-cache": ("chat", "stop", 120, False, True, False, {}, ("fresh_response_screening_failed",)),
            "chat-short-length": ("chat", "length", 120, 0, True, False, {},
                                  ("completion_count_conflicts_with_output_cap",)),
            "chat-no-finish": ("chat", None, 120, 0, True, False, {},
                               ("missing_or_unexpected_finish_reason",)),
            "chat-over-limit": ("chat", "stop", 513, 0, True, False, {},
                                ("completion_count_conflicts_with_output_cap",)),
            "chat-max-override": ("chat", "length", 120, 0, True, False, {"max_tokens": 120},
                                  ("effective_request_cap_must_equal_512",)),
            "chat-cap-conflict": ("chat", "stop", 120, 0, True, False, {"max_completion_tokens": 256},
                                  ("effective_request_cap_must_equal_512",)),
            "native-limit": ("native-raw", "limit", 512, 0, False, False, {}, ()),
            "native-eos": ("native-raw", "eos", 120, 0, False, False, {}, ()),
            "native-untagged": ("native-raw", None, 120, 0, False, False, {},
                                ("missing_stream_terminal", "missing_or_unexpected_finish_reason")),
            "native-short-length": ("native-raw", "limit", 120, 0, False, False, {},
                                     ("completion_count_conflicts_with_output_cap",)),
            "native-cache": ("native-raw", "eos", 120, False, False, False, {},
                             ("fresh_response_screening_failed",)),
        }

        class Endpoint(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                api, finish, count, cache, done, error, _, _ = cases[self.path.split("/")[1]]
                usage = dict(prompt_tokens=20, completion_tokens=count,
                             prompt_tokens_details=dict(cached_tokens=cache))
                if api == "chat":
                    result = frame(dict(choices=[dict(delta=dict(content="x"))])) * count
                    if finish is not None:
                        result += frame(dict(choices=[dict(delta={}, finish_reason=finish)]))
                    result += frame(dict(choices=[], usage=usage))
                else:
                    result = frame(dict(content="x", tokens=[40], stop=False)) * count
                    if finish is not None:
                        result += frame(dict(stop=True, stop_type=finish, tokens_predicted=count,
                                             tokens_evaluated=20, timings=dict(cache_n=cache)))
                    else:
                        result += frame(dict(stop=False, usage=usage))
                if error:
                    result += frame(dict(error=dict(message="test fixture")))
                if done:
                    result += b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(result)))
                self.end_headers()
                self.wfile.write(result)

            def log_message(self, *_args):
                pass

        with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                suite, receipt = Path(directory) / "suite.json", Path(directory) / "receipt.json"
                suite.write_text(json.dumps(dict(prompts=[
                    dict(prompt=f"test {i}", id=f"id-{i}", prompt_class=f"class-{i % 5}")
                    for i in range(12)
                ])))
                for name, (api, finish, count, cache, done, error, override, expected) in cases.items():
                    with self.subTest(name=name):
                        result = subprocess.run([
                            sys.executable, str(SCRIPT), "--suite", str(suite), "--out", str(receipt),
                            "--base-url", f"http://127.0.0.1:{server.server_port}/{name}",
                            "--api-mode", api, "--timeout", "2", "--request-extra-json", json.dumps(override),
                        ], capture_output=True, text=True, timeout=15)
                        self.assertEqual(result.returncode, 2 if expected else 0, result.stderr)
                        body = json.loads(receipt.read_text())
                        gate = body["realistic_final_gate"]
                        self.assertEqual(gate["passed"], not expected)
                        for reason in expected:
                            self.assertIn(reason, gate["promotion_failures"])
                        self.assertEqual(len(body["rows"]), 12)
                        for row in body["rows"]:
                            self.assertEqual(row["text"], "x" * count)
                            self.assertEqual(row["chunk_count"], count)
                            self.assertGreater(row["tok_s_1_100_intervals_after_ttft"], 0)
            finally:
                server.shutdown()
                thread.join()


class RequestIdentityPromotionTest(unittest.TestCase):
    def test_generation_request_identity_in_all_modes(self):
        class Endpoint(BaseHTTPRequestHandler):
            def do_POST(self):
                arm = self.path.split("/")[1]
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/apply-template"):
                    if arm == "template-collapse":
                        prompt = "same rendered prompt"
                    else:
                        prompt = "rendered:" + payload["messages"][-1]["content"]
                    result = json.dumps({"prompt": prompt}).encode()
                    media_type = "application/json"
                elif self.path.endswith("/completion"):
                    result = frame({"content": "x", "tokens": [7], "stop": False}) * 120
                    result += frame({
                        "stop": True, "stop_type": "eos", "tokens_predicted": 120,
                        "tokens_evaluated": 5, "timings": {"cache_n": 0},
                    })
                    media_type = "text/event-stream"
                else:
                    choice = {"delta": {"content": "x"}} if "chat/" in self.path else {"text": "x"}
                    result = frame({"choices": [choice]}) * 120
                    result += frame({"choices": [{"finish_reason": "stop"}], "usage": {
                        "completion_tokens": 120, "prompt_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    }})
                    result += b"data: [DONE]\n\n"
                    media_type = "text/event-stream"
                self.send_response(200)
                self.send_header("Content-Type", media_type)
                self.send_header("Content-Length", str(len(result)))
                self.end_headers()
                self.wfile.write(result)

            def log_message(self, *_args):
                pass

        with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                suite = Path(directory) / "suite.json"
                suite.write_text(json.dumps({"prompts": [
                    {"id": f"p{i}", "prompt": f"distinct {i}", "prompt_class": f"class-{i % 5}"}
                    for i in range(12)
                ]}))

                def run(mode, arm, extras, screening=False):
                    result = subprocess.run([
                        sys.executable, str(SCRIPT), "--suite", str(suite),
                        "--base-url", f"http://127.0.0.1:{server.server_port}/{arm}",
                        "--api-mode", mode, "--timeout", "2", "--model", "original",
                        "--require-natural-eos", "--request-extra-json", json.dumps(extras),
                    ] + (["--allow-screening"] if screening else []), capture_output=True, text=True, timeout=15)
                    self.assertTrue(result.stdout, result.stderr)
                    return result.returncode, json.loads(result.stdout)

                for mode in ("chat", "completions", "native", "native-raw"):
                    with self.subTest(mode=mode):
                        extras = (
                            {"messages": [{"role": "user", "content": "same"}]}
                            if mode == "chat" else {"prompt": "same"}
                        )
                        code, body = run(mode, "replaced", dict(extras, seed=99))
                        self.assertEqual(code, 2)
                        self.assertEqual(body["realistic_final_gate"]["promotion_failures"], [
                            "request_extras_changed_suite_identity", "duplicate_generation_prompt",
                        ])
                        self.assertEqual(len(set(body["prompt_sha256s"])), 12)
                        self.assertEqual(len({r["generation_prompt_sha256"] for r in body["rows"]}), 1)
                        self.assertTrue(all(r["text"] == "x" * 120 for r in body["rows"]))
                        code, body = run(mode, "normal", {"chat_template_kwargs": {"enable_thinking": False}})
                        self.assertEqual(code, 0)
                        self.assertTrue(body["realistic_final_gate"]["passed"])
                        self.assertEqual(len({r["generation_prompt_sha256"] for r in body["rows"]}), 12)

                for mode, arm, extras, failures in (
                    ("native", "template-collapse", {}, ["duplicate_generation_prompt"]),
                    ("chat", "model-override", {"model": "alternate"}, ["request_extras_changed_suite_identity"]),
                    ("chat", "bool-seed", {"seed": True}, ["request_extras_changed_suite_identity"]),
                    ("chat", "same-settings", {"model": "original", "seed": 1, "n": 1,
                                                 "max_completion_tokens": 512}, []),
                ):
                    with self.subTest(arm=arm):
                        code, body = run(mode, arm, extras)
                        self.assertEqual(code, 2 if failures else 0)
                        self.assertEqual(body["realistic_final_gate"]["promotion_failures"], failures)
                code, body = run("chat", "screening", {"model": "alternate"}, screening=True)
                self.assertEqual(code, 0)
                self.assertFalse(body["realistic_final_gate"]["passed"])
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
