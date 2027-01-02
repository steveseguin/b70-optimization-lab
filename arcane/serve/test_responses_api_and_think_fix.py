"""Wave HB tests: OpenAI /v1/responses (Codex CLI) + stray leading </think> fix on /v1/messages."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import threading
import unittest
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import universal_server as server


QWEN_CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "<|im_start|>assistant\n<think>\n"
)


class _ScriptedEngine:
    arch = "qwen4exp"
    eos_id = -1
    ctx = 8192
    slots = 1
    supports_sampling = False
    supports_wide_sampling = False
    supports_json_schema = False
    supports_prefix_ckpt = False
    supports_cancel = False

    def __init__(self, pieces: tuple[bytes, ...], *, finish_reason: str = "stop", cached: int = 12) -> None:
        self.pieces = pieces
        self.finish_reason = finish_reason
        self.cached = cached
        self.seen_prompts: list[list[int]] = []
        self.seen_max_tokens: list[int] = []

    def generate_with_reason(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Any,
        cancel_event: Any = None,
        on_flush: Any = None,
        on_prefill: Any = None,
        **kwargs: Any,
    ) -> tuple[int, str]:
        self.seen_prompts.append(list(prompt_ids))
        self.seen_max_tokens.append(max_tokens)
        if on_prefill is not None:
            on_prefill(min(self.cached, len(prompt_ids)))
        for tid in range(len(self.pieces)):
            on_token(tid)
            if on_flush is not None:
                on_flush()
        return len(self.pieces), self.finish_reason


class _ScriptedTokenizer:
    def __init__(self, pieces: tuple[bytes, ...]) -> None:
        self.pieces = pieces
        self.encoded_texts: list[str] = []
        self.piece_json_bytes: list[bytes | None] = []
        for p in pieces:
            try:
                self.piece_json_bytes.append(json.dumps(p.decode("utf-8"), ensure_ascii=False).encode("utf-8"))
            except UnicodeDecodeError:
                self.piece_json_bytes.append(None)

    def encode(self, text: str, parse_special: bool = True, worker: Any = None, **kwargs: Any) -> list[int]:
        self.encoded_texts.append(text)
        return [100 + (i % 50) for i in range(max(1, min(16, len(text) // 4 + 1)))]

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid]


def _parse_sse_events(raw: str) -> list[tuple[str | None, dict[str, Any]]]:
    events: list[tuple[str | None, dict[str, Any]]] = []
    cur_event: str | None = None
    for line in raw.splitlines():
        if line.startswith("event: "):
            cur_event = line[7:].strip()
        elif line.startswith("data: "):
            payload = line[6:].strip()
            if payload == "[DONE]":
                continue
            events.append((cur_event, json.loads(payload)))
            cur_event = None
    return events


class _LiveMockServer:
    def __init__(self, pieces: tuple[bytes, ...], *, finish_reason: str = "stop", cached: int = 12) -> None:
        self.eng = _ScriptedEngine(pieces, finish_reason=finish_reason, cached=cached)
        self.tok = _ScriptedTokenizer(pieces)
        self.pool = server.ReplicaPool([
            server.ReplicaWorker(index=0, engine=self.eng, scheduler=None, card_spec="0")
        ])
        self.handler = server.make_http_handler(
            self.pool,
            self.tok,
            "mock",
            "qwen4-35b-test",
            ["0"],
            0,
            chat_template=QWEN_CHAT_TEMPLATE,
            tool_dialect="chatml_qwen",
        )
        self.httpd: Any = None
        self.thread: threading.Thread | None = None

    def __enter__(self) -> "_LiveMockServer":
        self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.thread.join()
        self.httpd.server_close()

    def post(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, str], str]:
        conn = http.client.HTTPConnection(*self.httpd.server_address, timeout=5)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()


class LeadingCloseThinkUnitTests(unittest.TestCase):
    def test_strip_helper_and_splitter_parity(self):
        cases = (
            ((b"</think>", b"\n", b"<tool_call>{}</tool_call>"), "<tool_call>{}</tool_call>"),
            ((b"\n", b"</th", b"ink>\n\n", b"<tool_call>{}</tool_call>"), "<tool_call>{}</tool_call>"),
            ((b"  </think>", b"Answer"), "Answer"),
            ((b"</think>",), ""),
            ((b"\n", b"Answer\n"), "\nAnswer\n"),
            ((b"</th", b"ere"), "</there"),
            ((b"Use </think> to close.",), "Use </think> to close."),
        )
        for pieces, expected in cases:
            with self.subTest(pieces=pieces):
                full = b"".join(pieces).decode("utf-8")
                self.assertEqual(server._strip_leading_close_think(full), expected)
                sp = server.ThinkStreamSplitter(False, strip_leading_close=True)
                out_rc: list[str] = []
                out_txt: list[str] = []
                for p in pieces:
                    rc, txt = sp.push(p.decode("utf-8"))
                    out_rc.append(rc)
                    out_txt.append(txt)
                rc, txt = sp.flush()
                out_rc.append(rc)
                out_txt.append(txt)
                self.assertEqual("".join(out_rc), "")
                self.assertEqual("".join(out_txt), expected)


class ResponsesApiUnitAndHttpTests(unittest.TestCase):
    def test_responses_nonstream_text_and_usage(self):
        pieces = (b"Hello ", b"from ", b"Codex!")
        with _LiveMockServer(pieces, cached=7) as srv:
            status, _, raw = srv.post("/v1/responses", {
                "model": "qwen4-35b-test",
                "instructions": "Be brief.",
                "input": "Say hello.",
                "max_output_tokens": 64,
                "temperature": 0.0,
                "top_p": 1.0,
                "reasoning": {"effort": "none"},
                "metadata": {"client": "codex-cli"},
            })
            self.assertEqual(status, 200, raw)
            body = json.loads(raw)
            self.assertEqual(body["object"], "response")
            self.assertTrue(body["id"].startswith("resp_"))
            self.assertEqual(body["status"], "completed")
            self.assertIsNone(body["error"])
            self.assertIsNone(body["incomplete_details"])
            self.assertEqual(body["instructions"], "Be brief.")
            self.assertEqual(body["max_output_tokens"], 64)
            self.assertEqual(body["metadata"], {"client": "codex-cli"})
            self.assertEqual(len(body["output"]), 1)
            msg = body["output"][0]
            self.assertEqual(msg["type"], "message")
            self.assertEqual(msg["role"], "assistant")
            self.assertEqual(msg["status"], "completed")
            self.assertEqual(msg["content"], [{"type": "output_text", "text": "Hello from Codex!", "annotations": []}])
            self.assertEqual(body["usage"]["output_tokens"], 3)
            self.assertEqual(body["usage"]["input_tokens_details"]["cached_tokens"], 7)
            self.assertEqual(
                body["usage"]["total_tokens"],
                body["usage"]["input_tokens"] + body["usage"]["output_tokens"],
            )
            self.assertEqual(srv.eng.seen_max_tokens[-1], 64)

    def test_responses_stream_sse_text_sequence(self):
        pieces = (b"First ", b"second.")
        with _LiveMockServer(pieces, cached=5) as srv:
            status, headers, raw = srv.post("/v1/responses", {
                "model": "qwen4-35b-test",
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Ping"}]}],
                "stream": True,
            })
            self.assertEqual(status, 200, raw)
            self.assertIn("text/event-stream", headers.get("Content-Type", ""))
            events = _parse_sse_events(raw)
            names = [name for name, _ in events]
            self.assertEqual(names, [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ])
            seqs = [data["sequence_number"] for _, data in events]
            self.assertEqual(seqs, list(range(len(events))))
            deltas = "".join(data["delta"] for name, data in events if name == "response.output_text.delta")
            self.assertEqual(deltas, "First second.")
            final = events[-1][1]["response"]
            self.assertEqual(final["status"], "completed")
            self.assertEqual(final["output"][0]["content"][0]["text"], "First second.")
            self.assertEqual(final["usage"]["input_tokens_details"]["cached_tokens"], 5)
            self.assertEqual(final["usage"]["output_tokens"], 2)

    def test_responses_tool_call_nonstream_and_stream_and_roundtrip(self):
        tool_call_pieces = (
            b"<tool_call>\n",
            b'{"name": "report_defect", "arguments": {"file_path": "a.cpp", "severity": "P1"}}',
            b"\n</tool_call>",
        )
        tools_flat = [{
            "type": "function",
            "name": "report_defect",
            "description": "Report a defect",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "severity": {"type": "string"},
                },
                "required": ["file_path", "severity"],
            },
        }]
        tools_nested = [{
            "type": "function",
            "function": {
                "name": "report_defect",
                "description": "Report a defect",
                "parameters": tools_flat[0]["parameters"],
            },
        }]

        with _LiveMockServer(tool_call_pieces) as srv:
            # 1) Non-stream flat schema
            status, _, raw = srv.post("/v1/responses", {
                "model": "qwen4-35b-test",
                "instructions": "Use report_defect.",
                "input": "Check a.cpp",
                "tools": tools_flat,
                "tool_choice": {"type": "function", "name": "report_defect"},
            })
            self.assertEqual(status, 200, raw)
            body = json.loads(raw)
            self.assertEqual(body["status"], "completed")
            self.assertEqual(len(body["output"]), 1)
            fc = body["output"][0]
            self.assertEqual(fc["type"], "function_call")
            self.assertTrue(fc["id"].startswith("fc_"))
            self.assertTrue(fc["call_id"])
            self.assertEqual(fc["name"], "report_defect")
            self.assertEqual(json.loads(fc["arguments"]), {"file_path": "a.cpp", "severity": "P1"})

            # 2) Stream SSE with nested schema compat
            status, _, raw = srv.post("/v1/responses", {
                "model": "qwen4-35b-test",
                "input": "Check a.cpp",
                "tools": tools_nested,
                "tool_choice": "auto",
                "stream": True,
            })
            self.assertEqual(status, 200, raw)
            events = _parse_sse_events(raw)
            names = [name for name, _ in events]
            self.assertEqual(names, [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed",
            ])
            done_args = next(d for n, d in events if n == "response.function_call_arguments.done")
            self.assertEqual(done_args["name"], "report_defect")
            self.assertEqual(json.loads(done_args["arguments"]), {"file_path": "a.cpp", "severity": "P1"})
            stream_fc = events[-1][1]["response"]["output"][0]
            self.assertEqual(stream_fc["type"], "function_call")
            self.assertEqual(stream_fc["call_id"], next(d for n, d in events if n == "response.output_item.added")["item"]["call_id"])

        # 3) Multi-turn function_call + function_call_output round-trip
        with _LiveMockServer((b"Defect logged.",)) as srv:
            status, _, raw = srv.post("/v1/responses", {
                "model": "qwen4-35b-test",
                "input": [
                    {"type": "message", "role": "user", "content": "Check a.cpp"},
                    {
                        "type": "function_call",
                        "call_id": fc["call_id"],
                        "name": "report_defect",
                        "arguments": fc["arguments"],
                    },
                    {
                        "type": "function_call_output",
                        "call_id": fc["call_id"],
                        "output": '{"logged": true, "ticket": "T-42"}',
                    },
                ],
                "tools": tools_flat,
            })
            self.assertEqual(status, 200, raw)
            body = json.loads(raw)
            self.assertEqual(body["output"][0]["type"], "message")
            self.assertEqual(body["output"][0]["content"][0]["text"], "Defect logged.")
            joined_prompt = "".join(srv.tok.encoded_texts)
            self.assertIn("T-42", joined_prompt)

    def test_responses_reasoning_and_incomplete_length(self):
        pieces = (b"Thinking step", b"</think>\n", b"Cut short")
        with _LiveMockServer(pieces, finish_reason="length") as srv:
            status, _, raw = srv.post("/v1/responses", {
                "model": "qwen4-35b-test",
                "input": "Solve",
                "reasoning": {"effort": "high"},
                "max_output_tokens": 3,
                "stream": True,
            })
            self.assertEqual(status, 200, raw)
            events = _parse_sse_events(raw)
            names = [name for name, _ in events]
            self.assertIn("response.reasoning_summary_text.delta", names)
            self.assertIn("response.output_text.delta", names)
            self.assertEqual(names[-1], "response.incomplete")
            final = events[-1][1]["response"]
            self.assertEqual(final["status"], "incomplete")
            self.assertEqual(final["incomplete_details"], {"reason": "max_output_tokens"})
            self.assertEqual([item["type"] for item in final["output"]], ["reasoning", "message"])

    def test_responses_validation_errors(self):
        with _LiveMockServer((b"ok",)) as srv:
            for bad in (
                {},
                {"input": "hi", "max_output_tokens": 0},
                {"input": "hi", "max_output_tokens": True},
                {"input": "hi", "tools": [{"type": "web_search"}]},
                {"input": "hi", "tool_choice": "invalid"},
                {"input": [{"type": "unknown_item"}]},
            ):
                with self.subTest(bad=bad):
                    status, _, raw = srv.post("/v1/responses", bad)
                    self.assertEqual(status, 400, raw)
                    self.assertIn("error", json.loads(raw))


class AnthropicMessagesStrayThinkFixTests(unittest.TestCase):
    def test_anthropic_auto_tool_use_thinking_disabled_strips_stray_close_think(self):
        """Regression for 4ed8b48397: stray </think> ahead of <tool_call> must not leak a text block."""
        tool_spec = [{
            "name": "report_defect",
            "description": "Report an active defect",
            "input_schema": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}, "severity": {"type": "string"}},
                "required": ["file_path", "severity"],
            },
        }]
        cases = (
            (b"</think>", b"\n", b'<tool_call>\n{"name":"report_defect","arguments":{"file_path":"kv.cpp","severity":"P1"}}\n</tool_call>'),
            (b"\n", b"</th", b"ink>\n\n", b'<tool_call>{"name":"report_defect","arguments":{"file_path":"kv.cpp","severity":"P1"}}</tool_call>'),
        )
        for pieces in cases:
            with self.subTest(pieces=pieces), _LiveMockServer(pieces) as srv:
                base_req = {
                    "model": "qwen4-35b-test",
                    "max_tokens": 256,
                    "system": "Use report_defect.",
                    "thinking": {"type": "disabled"},
                    "tools": tool_spec,
                    "tool_choice": {"type": "auto"},
                    "messages": [{"role": "user", "content": "Report kv.cpp P1."}],
                }
                # Non-stream JSON
                status, _, raw = srv.post("/v1/messages", {**base_req, "stream": False})
                self.assertEqual(status, 200, raw)
                body = json.loads(raw)
                self.assertEqual(body["stop_reason"], "tool_use")
                self.assertEqual([b["type"] for b in body["content"]], ["tool_use"])
                self.assertEqual(body["content"][0]["name"], "report_defect")
                self.assertEqual(body["content"][0]["input"], {"file_path": "kv.cpp", "severity": "P1"})

                # Streaming SSE
                status, _, raw = srv.post("/v1/messages", {**base_req, "stream": True})
                self.assertEqual(status, 200, raw)
                events = _parse_sse_events(raw)
                started_types = [
                    data["content_block"]["type"]
                    for name, data in events
                    if name == "content_block_start"
                ]
                self.assertEqual(started_types, ["tool_use"])
                text_deltas = [
                    data["delta"]["text"]
                    for name, data in events
                    if name == "content_block_delta" and data["delta"].get("type") == "text_delta"
                ]
                self.assertEqual(text_deltas, [])
                partial_json = "".join(
                    data["delta"]["partial_json"]
                    for name, data in events
                    if name == "content_block_delta" and data["delta"].get("type") == "input_json_delta"
                )
                self.assertEqual(json.loads(partial_json), {"file_path": "kv.cpp", "severity": "P1"})
                msg_delta = next(d for n, d in events if n == "message_delta")
                self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")

    def test_anthropic_thinking_disabled_keeps_mid_answer_close_think_literal(self):
        pieces = (b"Explain: ", b"the tag </think> closes reasoning.")
        with _LiveMockServer(pieces) as srv:
            for stream in (False, True):
                status, _, raw = srv.post("/v1/messages", {
                    "model": "qwen4-35b-test",
                    "max_tokens": 128,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "What closes reasoning?"}],
                    "stream": stream,
                })
                self.assertEqual(status, 200, raw)
                if not stream:
                    body = json.loads(raw)
                    self.assertEqual(body["content"], [{"type": "text", "text": "Explain: the tag </think> closes reasoning."}])
                else:
                    events = _parse_sse_events(raw)
                    got = "".join(
                        d["delta"]["text"]
                        for n, d in events
                        if n == "content_block_delta" and d["delta"].get("type") == "text_delta"
                    )
                    self.assertEqual(got, "Explain: the tag </think> closes reasoning.")


if __name__ == "__main__":
    unittest.main()
