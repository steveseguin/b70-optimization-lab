#!/usr/bin/env python3
"""Offline HTTP and cache regressions for the fresh concurrency harness (#177)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "fresh", ROOT / "arcane/scripts/bench_openai_concurrency_fresh.py"
)
fresh = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fresh)


class WordTokenizer:
    """Only the tokenizer is substituted. HTTP, prompt construction and CLI parsing are real."""

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        assert name == "offline"
        assert kwargs.get("trust_remote_code") is True
        return cls()

    def encode(self, text, *, add_special_tokens):
        return text.split()

    def decode(self, words, *, skip_special_tokens):
        return " ".join(words)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, content_type="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        if self.path != "/v1/models":
            return self.send_error(404)
        self.reply('{"data":[{"id":"local-model"}]}')

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        shared = None
        if self.path == "/v1/chat/completions":
            messages = data["messages"]
            if messages[0]["role"] == "system":
                shared = messages[0]["content"]
            tail = messages[-1]["content"]
            full = json.dumps(messages, sort_keys=True, separators=(",", ":"))
        elif self.path == "/v1/completions":
            full = tail = data["prompt"]
        else:
            return self.send_error(404)
        label = re.search(r"lane (\S+) salt", tail)[1]
        server = self.server
        with server.lock:
            exact = full in server.cache
            cached = 128 if exact else (32 if shared in server.prefixes else 0)
            server.cache.add(full)
            if shared:
                server.prefixes.add(shared)
            server.requests.append((label, data, digest(full), exact))

        cap = data["max_tokens"]
        usage = {"prompt_tokens": 128, "completion_tokens": cap, "total_tokens": 128 + cap}
        usage.update(
            server.overrides.get(label, {"prompt_tokens_details": {"cached_tokens": cached}})
        )
        chat = "messages" in data
        if data["stream"]:
            choice = {"delta": {"content": "bench"}} if chat else {"text": "bench"}
            events = [{"choices": [choice], "usage": None}]
            for reason in server.finish_reasons:
                terminal = {"finish_reason": reason}
                events.append({"choices": [terminal], "usage": None})
            if data.get("stream_options", {}).get("include_usage"):
                events.append({"choices": None, "usage": usage})
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            if server.stream_error:
                body += 'data: {"error":{"message":"offline fixture"}}\n\n'
            self.reply(body + server.done, "text/event-stream")
        else:
            choice = {"message": {"content": "bench"}} if chat else {"text": "bench"}
            choices = [dict(choice, finish_reason=reason) for reason in server.finish_reasons]
            self.reply(json.dumps({"choices": choices or [choice], "usage": usage}))


class FreshConcurrency(unittest.TestCase):
    def test_legacy_harness_stays_pinned(self):
        legacy = ROOT / "scripts/bench-openai-concurrency.py"
        self.assertEqual(
            hashlib.sha256(legacy.read_bytes()).hexdigest(),
            "d590c63c87b1e664417b4198dbbb873cbe4f252509fa8f9fc50830efca2b4cf4",
        )

    def sweep(
        self, *options, overrides=None, expected_status=0, finish_reasons=("length",),
        done="data: [DONE]\n\n", stream_error=False,
    ):
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
            tempfile.TemporaryDirectory() as tmp,
        ):
            server.lock = threading.Lock()
            server.cache = set()
            server.prefixes = set()
            server.requests = []
            server.overrides = overrides or {}
            server.finish_reasons = finish_reasons
            server.done = done
            server.stream_error = stream_error
            thread = threading.Thread(target=server.serve_forever, args=(0.01,))
            thread.start()
            path = Path(tmp) / "receipt.json"
            argv = [
                "--base-url",
                f"http://127.0.0.1:{server.server_port}",
                "--tokenizer",
                "offline",
                "--prompt-tokens",
                "64",
                "--output-tokens",
                "8",
                "--timeout",
                "5",
                "--output-json",
                str(path),
                *options,
            ]
            stderr = io.StringIO()
            try:
                with (
                    mock.patch.dict(os.environ, no_proxy="127.0.0.1"),
                    mock.patch.dict(
                        sys.modules, transformers=SimpleNamespace(AutoTokenizer=WordTokenizer)
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(stderr),
                ):
                    try:
                        status = fresh.main(argv)
                    except SystemExit as error:
                        status = error.code
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(status, expected_status, stderr.getvalue())
            self.stderr = stderr.getvalue()
            self.requests = server.requests
            if not path.exists():
                self.assertNotEqual(status, 0)
                return None
            return json.loads(path.read_text(encoding="utf-8"))

    def check_prompts(self, result, warmups, order):
        self.assertEqual(result["harness_version"], "openai-concurrency-fresh-v1")
        self.assertEqual(result["arm_order"], order)
        self.assertEqual(list(result["scenarios"]), [f"c{n}" for n in order])
        self.assertEqual(len(self.requests), warmups + sum(order))
        self.assertFalse(any(exact for _, _, _, exact in self.requests))
        warm = result["warmup_prompt_sha256s"]
        measured = result["measured_prompt_sha256s"]
        self.assertEqual(warm, [h for _, _, h, _ in self.requests[:warmups]])
        self.assertCountEqual(measured, [h for _, _, h, _ in self.requests[warmups:]])
        self.assertTrue(set(warm).isdisjoint(measured))
        self.assertEqual(len(set(warm + measured)), len(self.requests))
        actual = {label: h for label, _, h, _ in self.requests}
        self.assertEqual(len(result["warmup_records"]), warmups)
        rows = list(result["warmup_records"])
        offset = warmups
        for n in order:
            arm = result["scenarios"][f"c{n}"]
            self.assertEqual(len(arm["records"]), n)
            self.assertCountEqual(
                [label for label, *_ in self.requests[offset : offset + n]],
                [f"c{n}-{i}" for i in range(n)],
            )
            offset += n
            rows.extend(arm["records"])
        self.assertEqual({r["prompt_id"]: r["prompt_sha256"] for r in rows}, actual)
        self.assertTrue(all(r["sha256"] == digest("bench") for r in rows))
        self.assertEqual(
            {r["shared_prefix_sha256"] for r in rows}, {result["shared_prefix_sha256"]}
        )

    def test_both_orders_with_and_without_warmup(self):
        baseline = None
        for order in ([2, 4], [4, 2]):
            for warmups in (1, 0):
                with self.subTest(order=order, warmups=warmups):
                    result = self.sweep(
                        "--concurrencies",
                        ",".join(map(str, order)),
                        "--warmups",
                        str(warmups),
                        "--require-zero-cached-nonshared",
                    )
                    self.check_prompts(result, warmups, order)
                    self.assertIsNone(result["shared_prefix_sha256"])
                    self.assertEqual(result["warmup_cache_evidence"]["zero_count"], warmups)
                    for arm in result["scenarios"].values():
                        evidence = arm["cache_evidence"]
                        self.assertEqual(evidence["zero_count"], arm["concurrency"])
                        self.assertEqual(evidence["total_cached_tokens"], 0)
                        self.assertTrue(evidence["cached_tokens_all_zero"])
                    lengths = set()
                    for _, payload, _, _ in self.requests:
                        self.assertEqual(payload["model"], "local-model")
                        self.assertEqual([m["role"] for m in payload["messages"]], ["user"])
                        lengths.add(len(payload["messages"][0]["content"].split()))
                    self.assertEqual(len(lengths), 1)
                    measured = {label: data for label, data, _, _ in self.requests[warmups:]}
                    if baseline is None:
                        baseline = measured
                    self.assertEqual(measured, baseline)

    def test_shared_prefix_and_multiple_warmups(self):
        result = self.sweep(
            "--shared-prefix",
            "--concurrency",
            "4",
            "--concurrency",
            "2",
            "--warmups",
            "3",
            "--no-stream",
            "--require-zero-cached-nonshared",
        )
        self.check_prompts(result, 3, [4, 2])
        tails = set()
        for _, payload, _, _ in self.requests:
            self.assertNotIn("stream_options", payload)
            system, user = payload["messages"]
            self.assertEqual((system["role"], user["role"]), ("system", "user"))
            self.assertEqual(len(system["content"].split()), 32)
            self.assertEqual(digest(system["content"]), result["shared_prefix_sha256"])
            tails.add(user["content"])
        self.assertEqual(len(tails), 9)
        self.assertEqual(len({len(tail.split()) for tail in tails}), 1)
        self.assertEqual([r["cached_tokens"] for r in result["warmup_records"]], [0, 32, 32])
        self.assertEqual(result["warmup_cache_evidence"]["total_cached_tokens"], 64)
        for arm in result["scenarios"].values():
            self.assertEqual(arm["cache_evidence"]["total_cached_tokens"], 32 * arm["concurrency"])
            self.assertTrue(all(row["ttft_s"] is None for row in arm["records"]))

    def test_mixed_usage_and_fallback(self):
        overrides = {
            "w0-0": {"cached_tokens": 3},
            "c4-0": {"prompt_tokens_details": {"cached_tokens": 0}, "cached_tokens": 12},
            "c4-1": {"prompt_tokens_details": {}, "cached_tokens": 7},
            "c4-2": {},
            "c4-3": {"prompt_tokens_details": {"cached_tokens": None}, "cached_tokens": 0},
        }
        result = self.sweep("--concurrencies", "4", overrides=overrides)
        self.assertEqual(result["warmup_cache_evidence"]["total_cached_tokens"], 3)
        arm = result["scenarios"]["c4"]
        self.assertEqual(
            arm["cache_evidence"],
            {
                "zero_count": 1,
                "positive_count": 1,
                "unknown_count": 2,
                "total_cached_tokens": 7,
                "cached_tokens_all_zero": False,
            },
        )
        rows = sorted(arm["records"], key=lambda r: r["prompt_id"])
        self.assertEqual([r["cached_tokens"] for r in rows], [0, 7, None, None])
        self.assertEqual(
            [r["cache_status"] for r in rows],
            ["reported_zero", "reported_positive", "unknown", "unknown"],
        )
        self.assertEqual(
            rows[0]["cached_tokens_source"], "usage.prompt_tokens_details.cached_tokens"
        )
        self.assertEqual(rows[1]["cached_tokens_source"], "usage.cached_tokens")
        self.assertIsNone(rows[2]["cached_tokens_source"])
        self.assertEqual(rows[3]["cached_tokens_source"], rows[0]["cached_tokens_source"])

    def test_only_nonnegative_integers_are_evidence(self):
        for value in (False, True, -1, 0.0, 2.5, "0", "4", [], {}):
            with self.subTest(value=value):
                fields = fresh.cache_fields(
                    {"prompt_tokens_details": {"cached_tokens": value}, "cached_tokens": 0}
                )
                self.assertIsNone(fields["cached_tokens"])
                self.assertEqual(fields["cache_status"], "unknown")

    def test_strict_check_saves_receipt_on_unexpected_hit_or_unknown(self):
        for value in (9, None):
            with self.subTest(value=value):
                result = self.sweep(
                    "--concurrencies",
                    "2,4",
                    "--require-zero-cached-nonshared",
                    expected_status=1,
                    overrides={"c2-0": {"prompt_tokens_details": {"cached_tokens": value}}},
                )
                self.assertIn("cached_tokens", self.stderr)
                self.assertEqual(result["cache_check_failures"], ["c2"])
                evidence = result["scenarios"]["c2"]["cache_evidence"]
                self.assertEqual(evidence["zero_count"], 1)
                self.assertEqual(evidence["total_cached_tokens"], 9 if value is not None else 0)
                self.assertEqual(evidence["unknown_count"], int(value is None))

    def test_warmup_hit_does_not_fail_measured_check(self):
        result = self.sweep(
            "--concurrency",
            "2",
            "--api-mode",
            "completions",
            "--require-zero-cached-nonshared",
            overrides={"w0-0": {"prompt_tokens_details": {"cached_tokens": 5}}},
        )
        self.check_prompts(result, 1, [2])
        self.assertEqual(result["warmup_cache_evidence"]["total_cached_tokens"], 5)
        self.assertEqual(result["scenarios"]["c2"]["cache_evidence"]["zero_count"], 2)

    def test_invalid_usage_never_qualifies_as_a_cold_run(self):
        for label in ("w0-0", "c2-1"):
            with self.subTest(label=label):
                result = self.sweep(
                    "--concurrency",
                    "2",
                    expected_status=1,
                    overrides={label: {"total_tokens": 1, "cached_tokens": 0}},
                )
                self.assertIsNone(result)
                self.assertIn("inconsistent token usage", self.stderr)

    def test_successful_terminal_marker_with_exact_usage(self):
        for mode in ("chat", "completions"):
            for stream in ("--stream", "--no-stream"):
                for reason in ("stop", "length"):
                    with self.subTest(mode=mode, stream=stream, reason=reason):
                        result = self.sweep(
                            "--concurrency", "1", "--warmups", "0", "--api-mode", mode,
                            stream, "--require-zero-cached-nonshared",
                            finish_reasons=(reason,), done="data: [DONE]\r\n\r\n",
                        )
                        self.assertEqual(result["cache_check_failures"], [])
                        self.assertTrue(result["scenarios"]["c1"]["cache_evidence"]["cached_tokens_all_zero"])

    def test_missing_or_unexpected_finish_never_writes_receipt(self):
        for stream in ("--stream", "--no-stream"):
            for reasons in ((), (None,), ("content_filter",), ("length", "stop"), ("length", "length")):
                with self.subTest(stream=stream, reasons=reasons):
                    result = self.sweep(
                        "--concurrency", "1", "--warmups", "0", stream,
                        "--require-zero-cached-nonshared", finish_reasons=reasons, expected_status=1,
                    )
                    self.assertIsNone(result)
                    self.assertIn("missing or unexpected finish reason", self.stderr)

    def test_incomplete_or_failed_stream_never_writes_receipt(self):
        for done, stream_error, error in (
            ("data: [DONE]", False, "unterminated [DONE]"),
            ("", False, "missing [DONE]"),
            ("data: [DONE]\n\n", True, "completion error"),
        ):
            with self.subTest(done=done, stream_error=stream_error):
                result = self.sweep(
                    "--concurrency", "1", "--warmups", "0", "--api-mode", "completions",
                    "--require-zero-cached-nonshared", done=done, stream_error=stream_error,
                    expected_status=1,
                )
                self.assertIsNone(result)
                self.assertIn(error, self.stderr)

    def test_truncated_labels_rejected_before_sending(self):
        result = self.sweep("--concurrency", "2", "--shared-prefix-tokens", "63", expected_status=1)
        self.assertIsNone(result)
        self.assertIn("duplicate prompt", self.stderr)
        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
