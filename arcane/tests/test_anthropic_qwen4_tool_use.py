# SPDX-License-Identifier: Apache-2.0
"""R10H/R10I regression tests for Anthropic /v1/messages & /v1/responses Qwen4 tool_use parsing and prompts."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = ROOT / "arcane" / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import universal_server as server  # noqa: E402
from test_wave15l_serving import make_request, run  # noqa: E402
from test_wave15n_tool_calls import Tokenizer  # noqa: E402
from test_worker_capabilities import worker_with_handshake  # noqa: E402

HERMES_QWEN_TEMPLATE = "{% if tools %}<tool_call>{% endif %}<|im_start|>"
XML_QWEN_TEMPLATE = "{% if tools %}<tool_call><function=x></function></tool_call>{% endif %}<|im_start|>"

GET_TEMP_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
GET_TIME_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
LOOKUP_PORT_SCHEMA = {
    "type": "object",
    "properties": {"service": {"type": "string"}},
    "required": ["service"],
}
PING_SCHEMA = {"type": "object", "properties": {}}
SUMMARIZE_INPUT_SCHEMA = {
    "type": "object",
    "properties": {"input": {"type": "string"}},
    "required": ["input"],
}

OAI_GET_TEMP = {"type": "function", "function": {"name": "get_temp", "parameters": GET_TEMP_SCHEMA}}
OAI_GET_TIME = {"type": "function", "function": {"name": "get_time", "parameters": GET_TIME_SCHEMA}}
OAI_LOOKUP_PORT = {"type": "function", "function": {"name": "lookup_port", "parameters": LOOKUP_PORT_SCHEMA}}
OAI_PING = {"type": "function", "function": {"name": "ping", "parameters": PING_SCHEMA}}
OAI_SUMMARIZE = {"type": "function", "function": {"name": "summarize", "parameters": SUMMARIZE_INPUT_SCHEMA}}


def _parse_qwen(text: str, tools: list[dict], *, width: int = 999, reason: str = "stop"):
    parser = server.ToolCallParser("chatml_qwen", HERMES_QWEN_TEMPLATE, tools)
    events = [ev for i in range(0, len(text), width) for ev in parser.feed(text[i : i + width])]
    events.extend(parser.finish(reason))
    calls = [c for ev in events for c in ev.get("tool_calls", [])]
    content = "".join(ev.get("content", "") for ev in events)
    return content, calls, parser


class TestQwen4R10ToolParsingAndPrompts(unittest.TestCase):
    def test_single_tool_bare_args_recovered_across_chunk_widths(self) -> None:
        raw = '<tool_call>\n{"city": "Denver"}\n</tool_call>'
        for width in (1, 3, 7, 999):
            with self.subTest(width=width):
                content, calls, parser = _parse_qwen(raw, [OAI_GET_TEMP], width=width)
                self.assertEqual(content, "")
                self.assertEqual(parser.rejected, 0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["function"]["name"], "get_temp")
                self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Denver"})

    def test_multi_tool_ambiguity_unknown_key_and_empty_name_stay_safe_text(self) -> None:
        for label, raw, tools in (
            ("multi_tool_bare_args", '<tool_call>\n{"city": "Denver"}\n</tool_call>', [OAI_GET_TEMP, OAI_GET_TIME]),
            ("unknown_key_single_tool", '<tool_call>{"bogus": "x"}</tool_call>', [OAI_GET_TEMP]),
            ("explicit_empty_name", '<tool_call>{"name": "", "city": "Denver"}</tool_call>', [OAI_GET_TEMP]),
            ("empty_obj_with_required", "<tool_call>{}</tool_call>", [OAI_GET_TEMP]),
        ):
            with self.subTest(case=label):
                content, calls, parser = _parse_qwen(raw, tools, width=5)
                self.assertEqual(calls, [])
                self.assertEqual(content, raw)
                self.assertGreaterEqual(parser.rejected, 1)

    def test_zero_param_empty_obj_and_input_alias_and_literal_input_param(self) -> None:
        content, calls, parser = _parse_qwen("<tool_call>{}</tool_call>", [OAI_PING], width=4)
        self.assertEqual((content, parser.rejected, len(calls)), ("", 0, 1))
        self.assertEqual(calls[0]["function"]["name"], "ping")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {})

        content, calls, parser = _parse_qwen(
            '<tool_call>{"name":"get_temp","input":{"city":"Denver"}}</tool_call>',
            [OAI_GET_TEMP, OAI_GET_TIME],
            width=6,
        )
        self.assertEqual((content, parser.rejected, len(calls)), ("", 0, 1))
        self.assertEqual(calls[0]["function"]["name"], "get_temp")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Denver"})

        # Parameter literally named "input" must remain wrapped as {"input": ...}.
        content, calls, parser = _parse_qwen(
            '<tool_call>{"name":"summarize","input":"hello"}</tool_call>',
            [OAI_SUMMARIZE],
            width=6,
        )
        self.assertEqual((content, parser.rejected, len(calls)), ("", 0, 1))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"input": "hello"})

        # Single-tool missing name with "input" wrapper recovers cleanly.
        content, calls, parser = _parse_qwen(
            '<tool_call>{"input":{"city":"Denver"}}</tool_call>',
            [OAI_GET_TEMP],
            width=5,
        )
        self.assertEqual((content, parser.rejected, len(calls)), ("", 0, 1))
        self.assertEqual(calls[0]["function"]["name"], "get_temp")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Denver"})

    def test_venus_r10i_func_eq_with_unclosed_duplicate_tool_call_tag(self) -> None:
        venus_raw = '<tool_call>\nfunction=lookup_port({"service": "http"})\n<tool_call>'
        for width in (1, 3, 7, 999):
            with self.subTest(width=width, variant="solo"):
                content, calls, parser = _parse_qwen(venus_raw, [OAI_LOOKUP_PORT], width=width)
                self.assertEqual(content, "")
                self.assertEqual(parser.rejected, 0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["function"]["name"], "lookup_port")
                self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"service": "http"})

        # Works with multiple declared tools AND trailing prose after the duplicate <tool_call>.
        with_prose = venus_raw + "\nDone."
        content, calls, parser = _parse_qwen(with_prose, [OAI_GET_TEMP, OAI_LOOKUP_PORT], width=4)
        self.assertEqual(content, "\nDone.")
        self.assertEqual(parser.rejected, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "lookup_port")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"service": "http"})

        # Two chained calls where the first used duplicate <tool_call> as separator.
        chained = (
            '<tool_call>function=lookup_port({"service":"http"})<tool_call>'
            'function=lookup_port({"service":"https"})</tool_call>'
        )
        content, calls, parser = _parse_qwen(chained, [OAI_LOOKUP_PORT], width=5)
        self.assertEqual(content, "")
        self.assertEqual(parser.rejected, 0)
        self.assertEqual(
            [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls],
            [("lookup_port", {"service": "http"}), ("lookup_port", {"service": "https"})],
        )

    def test_tool_prompt_preserves_frozen_format_example(self) -> None:
        # Keep frozen Qwen4 prompt parity intact (test_qwen4_agent_prompt_parity.py):
        # ToolPrompt.prepare emits the canonical format line while parser hardening lives response-side.
        tp_json = server.ToolPrompt("chatml_qwen", HERMES_QWEN_TEMPLATE)
        msgs_json = tp_json.prepare(
            {"tools": [OAI_GET_TEMP]},
            [{"role": "user", "content": "Weather in Denver?"}],
            native=False,
            arch="qwen4exp",
        )
        sys_json = msgs_json[0]["content"]
        self.assertIn('<tool_call>{"name":"get_temp","arguments":{}}</tool_call>', sys_json)

        tp_xml = server.ToolPrompt("chatml_qwen", XML_QWEN_TEMPLATE)
        msgs_xml = tp_xml.prepare(
            {"tools": [OAI_GET_TEMP]},
            [{"role": "user", "content": "Weather in Denver?"}],
            native=False,
            arch="qwen4exp",
        )
        sys_xml = msgs_xml[0]["content"]
        self.assertIn("<tool_call>\n<function=get_temp>\n</function>\n</tool_call>", sys_xml)


class TestAnthropicAndResponsesR10HTTP(unittest.TestCase):
    def setUp(self) -> None:
        self.output = b""
        worker = worker_with_handshake(b"@@CAP sampling=0 vision=0\n")
        worker.arch, worker.eos_id, worker.native_text_chat = "qwen4exp", -1, ""

        def generate(ids, limit, stops, on_token, on_flush=None, **kwargs):
            for tok in self.output:
                on_token(tok)
                if on_flush:
                    on_flush()
            return len(self.output), "stop"

        worker.generate_with_reason = generate
        pool = server.ReplicaPool([server.ReplicaWorker(0, "mock", worker, None)])
        self.handler = server.make_http_handler(
            pool,
            Tokenizer(),
            "mock",
            "venus-qwen4",
            ["mock"],
            0,
            tool_dialect="auto",
            chat_template=HERMES_QWEN_TEMPLATE,
        )

    def _post(self, path: str, payload: dict) -> tuple[int, list[dict]]:
        status, _, raw = run(make_request(self.handler, path, payload))
        if payload.get("stream"):
            lines = [s[6:] for s in raw.splitlines() if s.startswith(b"data: ") and s != b"data: [DONE]"]
            return status, [json.loads(line) for line in lines]
        return status, [json.loads(raw)]

    def test_anthropic_messages_tool_use_matrix(self) -> None:
        single_tool = [{"name": "get_temp", "input_schema": GET_TEMP_SCHEMA}]
        two_tools = [
            {"name": "get_temp", "input_schema": GET_TEMP_SCHEMA},
            {"name": "get_time", "input_schema": GET_TIME_SCHEMA},
        ]

        # 1) Venus bare-args single-tool -> recovered tool_use (non-stream & SSE)
        self.output = b'<tool_call>\n{"city": "Denver"}\n</tool_call>'
        for stream in (False, True):
            with self.subTest(case="venus_bare_single", stream=stream):
                status, rows = self._post("/v1/messages", {
                    "model": "venus-qwen4",
                    "max_tokens": 128,
                    "stream": stream,
                    "tools": single_tool,
                    "messages": [{"role": "user", "content": "Temp in Denver?"}],
                })
                self.assertEqual(status, 200)
                if stream:
                    self.assertEqual(rows[-2]["delta"]["stop_reason"], "tool_use")
                    block, = [r["content_block"] for r in rows if r["type"] == "content_block_start"]
                    partial = "".join(r["delta"].get("partial_json", "") for r in rows if r["type"] == "content_block_delta")
                    self.assertEqual((block["type"], block["name"], json.loads(partial)), ("tool_use", "get_temp", {"city": "Denver"}))
                else:
                    self.assertEqual(rows[0]["stop_reason"], "tool_use")
                    block, = rows[0]["content"]
                    self.assertEqual((block["type"], block["name"], block["input"]), ("tool_use", "get_temp", {"city": "Denver"}))

        # 2) Multi-tool ambiguity stays safe end_turn (never guesses between get_temp and get_time)
        status, rows = self._post("/v1/messages", {
            "model": "venus-qwen4",
            "max_tokens": 128,
            "tools": two_tools,
            "messages": [{"role": "user", "content": "Info for Denver?"}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(rows[0]["stop_reason"], "end_turn")
        self.assertEqual(rows[0]["content"][0]["type"], "text")

        # 3) Standard {"name": ..., "arguments": ...} and Anthropic {"name": ..., "input": ...}
        for payload_txt in (
            b'<tool_call>{"name":"get_temp","arguments":{"city":"Denver"}}</tool_call>',
            b'<tool_call>{"name":"get_temp","input":{"city":"Denver"}}</tool_call>',
        ):
            self.output = payload_txt
            status, rows = self._post("/v1/messages", {
                "model": "venus-qwen4",
                "max_tokens": 128,
                "tools": two_tools,
                "messages": [{"role": "user", "content": "Temp in Denver?"}],
            })
            self.assertEqual(status, 200)
            self.assertEqual(rows[0]["stop_reason"], "tool_use")
            block, = rows[0]["content"]
            self.assertEqual((block["name"], block["input"]), ("get_temp", {"city": "Denver"}))

    def test_responses_api_venus_r10i_func_eq_unclosed_tool_call(self) -> None:
        self.output = b'<tool_call>\nfunction=lookup_port({"service": "http"})\n<tool_call>'
        status, rows = self._post("/v1/responses", {
            "model": "venus-qwen4",
            "input": "Which port does http use?",
            "tools": [{"type": "function", "name": "lookup_port", "parameters": LOOKUP_PORT_SCHEMA}],
        })
        self.assertEqual(status, 200, rows)
        resp = rows[0]
        fc_items = [item for item in resp["output"] if item.get("type") == "function_call"]
        self.assertEqual(len(fc_items), 1, resp)
        self.assertEqual(fc_items[0]["name"], "lookup_port")
        self.assertEqual(json.loads(fc_items[0]["arguments"]), {"service": "http"})

    def test_agnes_r12_colon_and_space_parameter_tool_calls(self) -> None:
        # 1) Agnes R12 short prompt: function=get_temp: {"city": "Denver"}
        self.output = b'<tool_call>\nfunction=get_temp: {"city": "Denver"}\n</tool_call>'
        status, rows = self._post("/v1/messages", {
            "model": "agnes-qwen4",
            "max_tokens": 128,
            "tools": [{"name": "get_temp", "input_schema": GET_TEMP_SCHEMA}],
            "messages": [{"role": "user", "content": "Temp in Denver?"}],
        })
        self.assertEqual(status, 200, rows)
        self.assertEqual(rows[0]["stop_reason"], "tool_use")
        block, = rows[0]["content"]
        self.assertEqual((block["name"], block["input"]), ("get_temp", {"city": "Denver"}))

        # 2) Agnes R12 short prompt: function lookup_port\n<parameter=service>http</parameter>
        self.output = b"<tool_call>\nfunction lookup_port\n<parameter=service>http</parameter>\n</tool_call>"
        status, rows = self._post("/v1/responses", {
            "model": "agnes-qwen4",
            "input": "Which port does http use?",
            "tools": [{"type": "function", "name": "lookup_port", "parameters": LOOKUP_PORT_SCHEMA}],
        })
        self.assertEqual(status, 200, rows)
        fc_items = [item for item in rows[0]["output"] if item.get("type") == "function_call"]
        self.assertEqual(len(fc_items), 1, rows)
        self.assertEqual((fc_items[0]["name"], json.loads(fc_items[0]["arguments"])), ("lookup_port", {"service": "http"}))

        # 2b) Verbatim Dell T2 R12B agnes_resp capture: function lookup_port with parameter service="http"
        self.output = b'<tool_call>\nfunction lookup_port with parameter service="http"\n\n</tool_call>'
        status, rows = self._post("/v1/responses", {
            "model": "agnes-qwen4",
            "input": "Which port does http use?",
            "tools": [{"type": "function", "name": "lookup_port", "parameters": LOOKUP_PORT_SCHEMA}],
        })
        self.assertEqual(status, 200, rows)
        fc_items = [item for item in rows[0]["output"] if item.get("type") == "function_call"]
        self.assertEqual(len(fc_items), 1, rows)
        self.assertEqual((fc_items[0]["name"], json.loads(fc_items[0]["arguments"])), ("lookup_port", {"service": "http"}))

        # 2c) Multi-parameter `with parameters` variant & single-quoted value
        content, calls, parser = _parse_qwen(
            "<tool_call>\nfunction get_temp with parameters city=\"Denver\", unit='C'\n</tool_call>",
            [OAI_GET_TEMP],
            width=4,
        )
        self.assertEqual(content, "")
        self.assertEqual(parser.rejected, 0)
        self.assertEqual(calls[0]["function"]["name"], "get_temp")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Denver", "unit": "C"})

        # 3) Prose starting with "function " inside <tool_call> without JSON/parameter stays safe text.
        self.output = b"<tool_call>function call failed to resolve</tool_call>"
        status, rows = self._post("/v1/messages", {
            "model": "agnes-qwen4",
            "max_tokens": 128,
            "tools": [{"name": "get_temp", "input_schema": GET_TEMP_SCHEMA}],
            "messages": [{"role": "user", "content": "Explain?"}],
        })
        self.assertEqual(status, 200, rows)
        self.assertEqual(rows[0]["stop_reason"], "end_turn")


if __name__ == "__main__":
    unittest.main()
