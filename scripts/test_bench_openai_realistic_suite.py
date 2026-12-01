"""Offline checks for chat's first visible text timing."""
import importlib.util
import json
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
