"""CPU-only unit and loopback mock HTTP tests for NemoChonk native Mistral v15 serving.

Covers max_slots_for/--slots 1 cap, NemoChonk MTP drafter/--spec 1..3 validation, native v15 prompt
formatting and thinking resolution, [TOOL_CALLS]<name>[ARGS]{...} parsing, [THINK]...[/THINK]
splitting, and the OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages HTTP APIs.

Pure CPU: no GPU, no engine binary, no C++ rebuild, no network access beyond 127.0.0.1 loopback.
"""
from __future__ import annotations

import contextlib
import copy
import http.client
import io
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import unittest
from typing import Any
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import universal_server as server


# Byte-identical to tokenizer.chat_template of the official NemoChonk GGUF (mistral_common v15 text subset).
# Embedded so the tests never read model files (temporary synthetic GGUF fixture uses self-cleaning TemporaryDirectory).
NEMOCHONK_TEMPLATE = r"""{#- Mirrors mistral_common (tokenizer v15) InstructTokenizerV15 + InstructRequestNormalizerV15 -#}
{%- macro content(message, state, strip=false) -%}
    {%- set state.sep = '\n\n' if state.text else '' -%}
    {%- if message.content is string and message.content -%}
        {%- set c = message.content -%}
        {%- if message.role in ['user', 'tool'] and '<__media_' in c -%}
            {#- upstream llama.cpp server: media markers inside a string, no separator before an image -#}
            {%- if state.img_first and c.endswith('__>') -%}
                {#- the moved image was emitted after [INST]; slicing keeps llama.cpp's media mark on the marker -#}
                {%- set c = c[:(c.split('<__media_')[0] | length)] -%}
            {%- endif -%}
            {%- if c.startswith('<__media_') -%}
                {%- set state.sep = '' -%}
            {%- endif -%}
            {%- if c -%}
                {{- state.sep + c -}}
                {%- set state.text = not c.endswith('__>') -%}
            {%- endif -%}
        {%- else -%}
            {{- state.sep + (c.rstrip(' ') if strip else c) -}}
            {%- set state.text = true -%}
        {%- endif -%}
    {%- elif message.content -%}
        {%- set last = namespace(idx=-1) -%}
        {%- if strip -%}
            {%- for part in message.content if part.type == 'text' and part.text -%}
                {%- set last.idx = loop.index0 -%}
            {%- endfor -%}
        {%- endif -%}
        {%- set texts = namespace(idx=0) -%}
        {%- for part in message.content -%}
            {%- if part.type == 'text' -%}
                {%- if part.text -%}
                    {{- state.sep + (part.text.rstrip(' ') if texts.idx == last.idx else part.text) -}}
                    {%- set texts.idx = texts.idx + 1 -%}
                    {%- set state.sep = '' -%}
                    {%- set state.text = true -%}
                {%- endif -%}
            {%- elif part.type in ['image', 'image_url', 'media_marker'] and message.role in ['user', 'tool'] -%}
                {#- the user turn's single trailing image is moved to the front of the turn, like mistral_common -#}
                {%- if not state.img_first -%}
                    {{- part.text if part.type == 'media_marker' else '[IMG]' -}}
                    {%- set state.sep = '' -%}
                    {%- set state.text = false -%}
                {%- endif -%}
            {%- elif part.type == 'thinking' and message.role == 'assistant' -%}
                {{- '[THINK]' + part.thinking -}}
                {%- set state.sep = '' -%}
                {%- set state.text = false -%}
                {%- if part.closed is not defined or part.closed -%}
                    {{- '[/THINK]' -}}
                {%- endif -%}
            {%- else -%}
                {{- raise_exception('Unsupported content for ' + message.role) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{{- bos_token -}}
{%- set ns = namespace(first_user=true, calls=[], results=[], text=false, img_first=false, strip_idx=-1) -%}
{%- for message in messages -%}
    {%- set idx = loop.index0 -%}
    {%- set first = loop.first or messages[loop.index0 - 1].role != message.role -%}
    {%- set last = loop.last or messages[loop.index].role != message.role -%}
    {%- if first or message.role == 'system' -%}
        {%- set ns.text = false -%}
    {%- endif -%}
    {%- if first and message.role in ['user', 'assistant'] -%}
        {#- scan the run of consecutive messages with this role -#}
        {%- set run = namespace(open=true, n_img=0, n_text=0, last_img=false, img='', think=false, strip_idx=-1) -%}
        {%- for m in messages[idx:] -%}
            {%- set mi = idx + loop.index0 -%}
            {%- if m.role != message.role -%}
                {%- set run.open = false -%}
            {%- endif -%}
            {%- if run.open -%}
                {%- if m.reasoning_content or m.reasoning -%}
                    {%- set run.think = true -%}
                {%- endif -%}
                {%- if m.content is string -%}
                    {%- set pieces = m.content.split('<__media_') if m.role == 'user' else [m.content] -%}
                    {%- if pieces[0] or (pieces | length > 1 and not m.content.endswith('__>')) -%}
                        {%- set run.n_text = run.n_text + 1 -%}
                        {%- set run.strip_idx = mi -%}
                    {%- endif -%}
                    {%- if pieces | length > 1 -%}
                        {%- set run.n_img = run.n_img + pieces | length - 1 -%}
                        {%- set run.img = m.content[(m.content | length) - (pieces[-1] | length) - 9:] -%}
                        {%- set run.last_img = m.content.endswith('__>') -%}
                    {%- elif m.content -%}
                        {%- set run.last_img = false -%}
                    {%- endif -%}
                {%- elif m.content -%}
                    {%- for part in m.content -%}
                        {%- if part.type == 'text' and part.text -%}
                            {%- set run.n_text = run.n_text + 1 -%}
                            {%- set run.last_img = false -%}
                            {%- set run.strip_idx = mi -%}
                        {%- elif part.type in ['image', 'image_url', 'media_marker'] -%}
                            {%- set run.n_img = run.n_img + 1 -%}
                            {%- set run.last_img = true -%}
                            {%- set run.img = part.text if part.type == 'media_marker' else '[IMG]' -%}
                        {%- elif part.type == 'thinking' -%}
                            {%- set run.think = true -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endif -%}
        {%- endfor -%}
        {%- set ns.img_first = message.role == 'user' and run.n_img == 1 and run.last_img and run.n_text > 0 -%}
        {%- set ns.img = run.img -%}
        {#- a pure-text assistant turn has its trailing spaces stripped -#}
        {%- set ns.strip_idx = run.strip_idx if message.role == 'assistant' and not run.think else -1 -%}
    {%- endif -%}
    {%- if message.role == 'system' -%}
        {{- '[SYSTEM_PROMPT]' + content(message, ns) + '[/SYSTEM_PROMPT]' -}}
    {%- elif message.role == 'user' -%}
        {%- if ns.first_user -%}
            {%- set ns.first_user = false -%}
            {%- if tools -%}
                {{- '[AVAILABLE_TOOLS][' -}}
                {%- for tool in tools -%}
                    {%- set fn = tool.function -%}
                    {%- set spec = {'name': fn.name, 'description': fn.description or '', 'parameters': fn.parameters or {}} -%}
                    {{- {'type': 'function', 'function': spec} | tojson -}}
                    {%- if not loop.last %}{{ ', ' }}{% endif -%}
                {%- endfor -%}
                {{- '][/AVAILABLE_TOOLS]' -}}
            {%- endif -%}
            {%- set effort = reasoning_effort | default('high', true) -%}
            {%- if effort not in ['low', 'high', 'max'] -%}
                {{- raise_exception('reasoning_effort must be low, high or max') -}}
            {%- endif -%}
            {%- set settings = {'reasoning_effort': effort} -%}
            {%- set schema = json_schema if json_schema is defined else none -%}
            {%- if schema is none and response_format is defined and response_format is not none -%}
                {%- if response_format.type == 'json_schema' -%}
                    {%- set schema = (response_format.json_schema or {}).schema -%}
                {%- elif response_format.type == 'json_object' -%}
                    {%- set schema = {'anyOf': [{'type': 'object'}, {'type': 'array'}]} -%}
                {%- endif -%}
            {%- endif -%}
            {%- if schema is not none -%}
                {%- set settings = {'json_schema': schema, 'reasoning_effort': effort} -%}
            {%- endif -%}
            {{- '[MODEL_SETTINGS]' + (settings | tojson) + '[/MODEL_SETTINGS]' -}}
        {%- endif -%}
        {%- if first %}{{ '[INST]' + (ns.img if ns.img_first else '') }}{% endif -%}
        {{- content(message, ns) -}}
        {%- if last %}{{ '[/INST]' }}{% endif -%}
    {%- elif message.role == 'assistant' -%}
        {%- set reasoning = message.reasoning_content or message.reasoning -%}
        {%- if reasoning -%}
            {{- '[THINK]' + reasoning + '[/THINK]' -}}
            {%- set ns.text = false -%}
        {%- endif -%}
        {{- content(message, ns, idx == ns.strip_idx) -}}
        {%- if first %}{% set ns.calls = [] %}{% endif -%}
        {%- set ns.calls = ns.calls + (message.tool_calls or []) -%}
        {%- if last -%}
            {%- for call in ns.calls -%}
                {%- set args = call.function.arguments or {} -%}
                {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' -}}
                {{- args if args is string else args | tojson -}}
            {%- endfor -%}
            {%- if not message.prefix %}{{ eos_token }}{% endif -%}
        {%- endif -%}
    {%- elif message.role == 'tool' -%}
        {%- set ns.results = ns.results + [message] -%}
        {%- if last -%}
            {%- set ids = ns.calls | map(attribute='id') | list -%}
            {%- for id in ids if id -%}
                {%- for result in ns.results if result.tool_call_id == id -%}
                    {{- '[TOOL_RESULTS]' + content(result, namespace(text=false, img_first=false)) + '[/TOOL_RESULTS]' -}}
                {%- endfor -%}
            {%- endfor -%}
            {%- for result in ns.results if not result.tool_call_id or result.tool_call_id not in ids -%}
                {{- '[TOOL_RESULTS]' + content(result, namespace(text=false, img_first=false)) + '[/TOOL_RESULTS]' -}}
            {%- endfor -%}
            {%- set ns.results = [] -%}
            {%- set ns.calls = [] -%}
        {%- endif -%}
    {%- else -%}
        {{- raise_exception('Unsupported role: ' + message.role) -}}
    {%- endif -%}
{%- endfor -%}
"""

SPECIAL_MARKERS = [
    "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
    "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "<s>", "</s>",
]
ALLOWED_SPECIAL_TEXT = set(SPECIAL_MARKERS)

EXPECTED_5_ARGS = {
    "file_path": "arcane/src/runtime/kv_ring_03.cpp",
    "symbol": "evict_oldest_slot_32k",
    "error_code": "ERR-32K-7419-ORBIT",
    "severity": "P1",
    "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp",
}

REPORT_DEFECT_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {"type": "string"},
        "symbol": {"type": "string"},
        "error_code": {"type": "string"},
        "severity": {"type": "string", "enum": ["P0", "P1", "P2"]},
        "summary": {"type": "string"},
    },
    "required": ["file_path", "symbol", "error_code", "severity", "summary"],
}

REPORT_DEFECT_TOOL = {
    "type": "function",
    "function": {
        "name": "report_defect",
        "description": "Report a code defect.",
        "parameters": REPORT_DEFECT_SCHEMA,
    },
}
ANTH_TOOL = {
    "name": "report_defect",
    "description": "Report a code defect.",
    "input_schema": REPORT_DEFECT_SCHEMA,
}
RESP_TOOL = {
    "type": "function",
    "name": "report_defect",
    "description": "Report a code defect.",
    "parameters": REPORT_DEFECT_SCHEMA,
}

REPORT_DEFECT_CALL = (
    "[TOOL_CALLS]report_defect[ARGS]" + json.dumps(EXPECTED_5_ARGS, separators=(",", ":"))
)

TYPED_ARGS = {
    "service": 'api}[ARGS]"x"\\é',
    "replicas": 3,
    "weights": [0.5, 0.25, 1],
    "options": {"nested": {"ports": [8080, 9090], "tag": "[TOOL_CALLS]keep[ARGS]"}},
    "active": True,
}
TYPED_TOOL = {
    "type": "function",
    "function": {
        "name": "configure_service",
        "description": "Configure a service with 5 typed/nested arguments.",
        "parameters": {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "replicas": {"type": "integer"},
                "weights": {"type": "array", "items": {"type": "number"}},
                "options": {"type": "object"},
                "active": {"type": "boolean"},
            },
            "required": ["service", "replicas", "weights", "options", "active"],
        },
    },
}

PARSER_TOOLS = [TYPED_TOOL, REPORT_DEFECT_TOOL]


def _chunks(text: str, sizes: list[int]) -> list[str]:
    out = []
    pos = 0
    i = 0
    while pos < len(text):
        n = sizes[i % len(sizes)]
        out.append(text[pos:pos + n])
        pos += n
        i += 1
    return out


def _assert_no_marker_leak(test: unittest.TestCase, text: str | None, extra: tuple[str, ...] = ()) -> None:
    for tok in ("[TOOL_CALLS]", "[ARGS]", *extra):
        test.assertNotIn(tok, text or "")


class NemoChonkSlotAndDraftTests(unittest.TestCase):
    def test_max_slots_for_nemochonk(self) -> None:
        self.assertEqual(server.max_slots_for("nemochonk"), 1)
        self.assertEqual(server.max_slots_for("qwen35"), server.MAX_SLOTS)

    def test_slots_two_rejected_with_minimal_gguf_and_cli(self) -> None:
        key = b"general.architecture"
        val = b"nemochonk"
        gguf_bytes = (
            b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(key)) + key
            + struct.pack("<I", 8)  # GGUF_METADATA_VALUE_TYPE_STRING
            + struct.pack("<Q", len(val)) + val
        )
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "synthetic-nemochonk.gguf"
            gguf.write_bytes(gguf_bytes)
            self.assertEqual(server.gguf_architecture(gguf), "nemochonk")

            with patch.object(server.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(ValueError, r"--slots 2.*1\.\.1"):
                    server.EngineWorker(
                        engine_bin="b70_engine", on_card=None, card=0, cards="",
                        gguf=str(gguf), ctx=8192, kv="f16", slots=2,
                    )
                popen.assert_not_called()

                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit) as cm:
                        server.main(["--engine-bin", "b70_engine", "--model", str(gguf), "--slots", "2"])
                self.assertEqual(cm.exception.code, 2)
                self.assertIn("--slots must be 1..1 (got 2)", err.getvalue())
                popen.assert_not_called()

            # Without touching the filesystem: mocked gguf_architecture rejects slots=2 too.
            with patch.object(server, "gguf_architecture", return_value="nemochonk"), \
                    patch.object(server.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(ValueError, "Invalid --slots 2"):
                    server.EngineWorker(
                        engine_bin="b70_engine", on_card=None, card=0, cards="",
                        gguf="nonexistent.gguf", ctx=8192, kv="f16", slots=2,
                    )
                popen.assert_not_called()

    def test_draft_arch_spec_range_and_labels(self) -> None:
        self.assertIn("nemochonk", server.DRAFT_ARCHS)
        self.assertIsNone(server.validate_draft_arch("mtp-NemoChonk.gguf", "nemochonk"))
        with self.assertRaises(ValueError):
            server.validate_draft_arch("mtp-NemoChonk.gguf", "llama")

        self.assertEqual(server.NEMOCHONK_MTP_SPEC_MAX, 3)
        self.assertEqual(server.draft_spec_max("nemochonk"), server.NEMOCHONK_MTP_SPEC_MAX)

        for spec in (1, 2, 3):
            self.assertIsNone(
                server.validate_inkling_args("mtp-NemoChonk.gguf", "", "", spec, -1, 1, spec_max=3)
            )
        for spec in (0, 4, 5):
            with self.assertRaises(ValueError):
                server.validate_inkling_args("mtp-NemoChonk.gguf", "", "", spec, -1, 1, spec_max=3)

        self.assertEqual(server.spec_label("nemochonk-mtp", 3), "nemochonk-mtp(k=3)")
        self.assertEqual(server.spec_label("nemochonk-mtp", 0, dflash_spec=3), "nemochonk-mtp(k=3)")


class NemoChonkFormatAndThinkingTests(unittest.TestCase):
    def test_format_chat_segments_structure_and_efforts(self) -> None:
        msgs = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hello"}]
        for effort in ("low", "high", "max"):
            segs, stops, started = server.format_chat_segments(
                "nemochonk", msgs, "nemochonk",
                reasoning_effort=effort, mistral_tools=[REPORT_DEFECT_TOOL],
            )
            flat = "".join(t for t, _ in segs)
            self.assertEqual(segs[0], ("<s>", True))
            self.assertEqual(stops, ["</s>"])
            self.assertIs(started, False)
            self.assertIn("[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]", flat)
            self.assertIn("[AVAILABLE_TOOLS][", flat)
            self.assertIn("][/AVAILABLE_TOOLS]", flat)
            self.assertIn(f'[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]', flat)
            self.assertIn("[INST]Hello[/INST]", flat)
            # Message order: system prompt before tools/settings before [INST].
            self.assertLess(flat.index("[SYSTEM_PROMPT]"), flat.index("[AVAILABLE_TOOLS]"))
            self.assertLess(flat.index("[/AVAILABLE_TOOLS]"), flat.index("[MODEL_SETTINGS]"))
            self.assertLess(flat.index("[/MODEL_SETTINGS]"), flat.index("[INST]"))

        segs, _, _ = server.format_chat_segments(
            "nemochonk", [{"role": "user", "content": "q"}], "m", enable_thinking=True
        )
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]', "".join(t for t, _ in segs))

    def test_history_reasoning_tool_calls_and_tool_result_order(self) -> None:
        tools = [
            {"type": "function", "function": {"name": "fn_one", "description": "1", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "fn.two-x", "description": "2", "parameters": {"type": "object"}}},
        ]
        msgs = [
            {"role": "user", "content": "Check both"},
            {
                "role": "assistant",
                "content": "Checking",
                "reasoning_content": "plan é",
                "tool_calls": [
                    {"id": "call_b", "type": "function", "function": {"name": "fn.two-x", "arguments": '{"b":2}'}},
                    {"id": "call_a", "type": "function", "function": {"name": "fn_one", "arguments": '{"a":1}'}},
                ],
            },
            # Deliberately arrive out of call order: results must be reordered to call_b then call_a.
            {"role": "tool", "tool_call_id": "call_a", "content": "result-A"},
            {"role": "tool", "tool_call_id": "call_b", "content": "result-B"},
            {"role": "user", "content": "Summarize"},
        ]
        tp = server.ToolPrompt("mistral_deepseek", NEMOCHONK_TEMPLATE)
        prepared = tp.prepare({"tools": tools}, copy.deepcopy(msgs), native=False, arch="nemochonk")
        segs, stops, started = server.format_chat_segments(
            "nemochonk", prepared, "m", mistral_tools=tp.mistral_tools
        )
        segs = tp.segments(segs)
        flat = "".join(t for t, _ in segs)

        self.assertEqual(stops, ["</s>"])
        self.assertFalse(started)
        for text, allow_special in segs:
            self.assertNotIn("\x00", text)
            self.assertNotIn("ARCANEMARK", text)
            if allow_special:
                self.assertIn(text, ALLOWED_SPECIAL_TEXT)

        self.assertIn("[THINK]plan é[/THINK]Checking", flat)
        self.assertIn('[TOOL_CALLS]fn.two-x[ARGS]{"b":2}[TOOL_CALLS]fn_one[ARGS]{"a":1}</s>', flat)
        self.assertNotIn('[{"name":', flat)

        expected_results = "[TOOL_RESULTS]result-B[/TOOL_RESULTS][TOOL_RESULTS]result-A[/TOOL_RESULTS]"
        self.assertIn(expected_results, flat)
        inst_blocks = re.findall(r"\[INST\].*?\[/INST\]", flat, flags=re.S)
        self.assertTrue(inst_blocks)
        for block in inst_blocks:
            self.assertNotIn("[TOOL_RESULTS]", block)
            self.assertNotIn("[/TOOL_RESULTS]", block)

    def test_think_mode_tails(self) -> None:
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        for mode, tail, want_started in (
            ("open", [("[THINK]", True)], True),
            ("closed", [("[THINK]", True), ("[/THINK]", True)], False),
            ("auto", [], False),
        ):
            segs, stops, started = server.format_chat_segments(
                "nemochonk", msgs, "m", nemochonk_think_mode=mode
            )
            self.assertEqual(stops, ["</s>"])
            self.assertEqual(segs[-len(tail):] if tail else segs[-1:], tail or [("</s>", True)])
            if not tail:
                self.assertEqual(segs[-1], ("</s>", True))
            else:
                self.assertEqual(segs[-1 - len(tail)], ("</s>", True))
            self.assertIs(started, want_started)

    def test_resolve_nemochonk_thinking(self) -> None:
        resolve = server._resolve_nemochonk_thinking
        closed = ("closed", "low", True)
        self.assertEqual(resolve({}, None), ("auto", "low", False))
        self.assertEqual(resolve({"enable_thinking": True}, b'{"response_format":"json"}'), closed)
        self.assertEqual(resolve({"thinking": {"type": "disabled"}}, None), closed)
        self.assertEqual(resolve({"thinking": {"type": "enabled"}}, None), ("open", "high", False))
        self.assertEqual(
            resolve({"thinking": {"type": "enabled", "budget_tokens": 256}}, None),
            ("open", "high", False),
        )
        self.assertEqual(resolve({"enable_thinking": True}, None), ("open", "high", False))
        self.assertEqual(resolve({"enable_thinking": False}, None), closed)

        for effort, want in (
            ("none", closed),
            ("minimal", ("open", "low", False)),
            ("low", ("open", "low", False)),
            ("medium", ("open", "high", False)),
            ("high", ("open", "high", False)),
            ("xhigh", ("open", "max", False)),
            ("max", ("open", "max", False)),
        ):
            self.assertEqual(resolve({"reasoning": {"effort": effort}}, None), want, effort)

        self.assertEqual(resolve({"model": "nemo-chat"}, None), closed)
        self.assertEqual(resolve({"model": "NEMO-CHAT", "reasoning_effort": "max"}, None), ("open", "max", False))

        for bad in (
            {"reasoning": {"effort": "huge"}},
            {"reasoning_effort": "ultra"},
            {"reasoning": {"effort": 7}},
            {"thinking": {"type": "sometimes"}},
        ):
            with self.assertRaises(server.ChatRequestError, msg=bad):
                resolve(bad, None)


class NemoChonkToolCallParserTests(unittest.TestCase):
    def parse(self, text: str, sizes: list[int], tools: list[dict] | None = PARSER_TOOLS):
        parser = server.ToolCallParser("mistral_deepseek", NEMOCHONK_TEMPLATE, tools)
        events: list[dict] = []
        for chunk in _chunks(text, sizes):
            events.extend(parser.feed(chunk))
        events.extend(parser.finish("stop"))
        content = "".join(e.get("content", "") for e in events)
        calls = [c for e in events for c in e.get("tool_calls", [])]
        return content, calls, parser

    def assert_calls(self, calls: list[dict], expected: list[tuple[str, dict]]) -> None:
        self.assertEqual(len(calls), len(expected), calls)
        for call, (name, args) in zip(calls, expected):
            self.assertEqual(call["type"], "function")
            self.assertTrue(call["id"].startswith("call_"))
            self.assertEqual(call["function"]["name"], name)
            self.assertEqual(json.loads(call["function"]["arguments"]), args)

    def test_v15_single_call_5_typed_nested_args_chunk_invariance(self) -> None:
        text = f"[TOOL_CALLS]configure_service[ARGS]{json.dumps(TYPED_ARGS, ensure_ascii=False)}"
        chunkings = [[len(text)], [1], [2], [3], [5], [7], [11], [16]]
        # Every two-chunk split point tests boundaries inside [TOOL_CALLS], name, [ARGS], and JSON strings.
        for i in range(1, len(text)):
            content, calls, _ = self.parse(text, [i, len(text) - i])
            self.assertEqual(content, "", (i, content))
            self.assert_calls(calls, [("configure_service", TYPED_ARGS)])
            self.assertEqual(len(json.loads(calls[0]["function"]["arguments"])), 5)
        for sizes in chunkings:
            content, calls, parser = self.parse(text, sizes)
            self.assertEqual(content, "", (sizes, content))
            self.assert_calls(calls, [("configure_service", TYPED_ARGS)])
            self.assertEqual(parser.rejected, 0)
            _assert_no_marker_leak(self, content)

    def test_v15_multiple_consecutive_calls(self) -> None:
        text = (
            "[TOOL_CALLS]configure_service[ARGS]"
            + json.dumps({"service": "s", "replicas": 1, "weights": [], "options": {}, "active": False})
            + '[TOOL_CALLS]report_defect[ARGS]{"file_path":"a.cpp"}'
            + "[TOOL_CALLS]fn_ok[ARGS]{}"
        )
        # Declare all three names so none is filtered by the tool allowlist.
        tools = [TYPED_TOOL, REPORT_DEFECT_TOOL,
                 {"type": "function", "function": {"name": "fn_ok", "parameters": {"type": "object"}}}]
        expected = [
            ("configure_service", {"service": "s", "replicas": 1, "weights": [], "options": {}, "active": False}),
            ("report_defect", {"file_path": "a.cpp"}),
            ("fn_ok", {}),
        ]
        for sizes in ([len(text)], [1], [2, 5, 3, 11]):
            content, calls, _ = self.parse(text, sizes, tools)
            self.assertEqual(content, "")
            self.assert_calls(calls, expected)
            _assert_no_marker_leak(self, content)

    def test_v15_json_string_edge_values(self) -> None:
        tricky = {
            "service": 'brace } close ] quote " esc \\ slash \n [ARGS] [TOOL_CALLS] é 漢字 🚀',
            "replicas": 7,
            "weights": [1.25, -0.5],
            "options": {"raw": "][TOOL_CALLS]fake[ARGS]{}", "deep": [{"x": "}"}]},
            "active": False,
        }
        for ensure_ascii in (True, False):
            text = "[TOOL_CALLS]configure_service[ARGS]" + json.dumps(tricky, ensure_ascii=ensure_ascii)
            for sizes in ([10**6], [1], [4, 9, 2]):
                content, calls, _ = self.parse(text, sizes)
                self.assertEqual(content, "")
                self.assert_calls(calls, [("configure_service", tricky)])
                _assert_no_marker_leak(self, content)

    def test_v15_malformed_undeclared_missing_args_fail_visibly_as_text(self) -> None:
        bad_bodies = [
            "get_w hello",
            "get_w",
            "get_w[AR",
            "get_w[ARGS]",
            "get_w[ARGS]  ",
            'get_w[ARGS]{"a": 1',
            "get_w[ARGS][1]",
            'get_w[ARGS]"s"{}',
            "get_w[ARGS]{'a':1}",
            "not_declared[ARGS]{}",
            "configure_service[ARGS]not-json",
            "!x",
        ]
        for body in bad_bodies:
            raw = "[TOOL_CALLS]" + body
            for sizes in ([len(raw)], [1], [2, 7]):
                content, calls, _ = self.parse(raw, sizes)
                self.assertEqual(calls, [], (raw, sizes))
                # Invalid frames round-trip verbatim as text instead of disappearing or hanging.
                self.assertEqual(content, raw, (raw, sizes))

        # Malformed head releases its text without swallowing a subsequent valid call.
        for head in ("get_w hello", "get_w", "get_w[ARGS]", "not_declared[ARGS]{}", "!x"):
            raw = f"[TOOL_CALLS]{head}[TOOL_CALLS]report_defect[ARGS]" + json.dumps(
                {"file_path": "x"}, separators=(",", ":")
            )
            for sizes in ([len(raw)], [1]):
                content, calls, _ = self.parse(raw, sizes)
                self.assert_calls(calls, [("report_defect", {"file_path": "x"})])
                self.assertTrue(content.startswith("[TOOL_CALLS]" + head))

    def test_legacy_mistral_json_array_still_parses(self) -> None:
        legacy = (
            '[TOOL_CALLS][{"name":"report_defect","arguments":'
            + json.dumps(EXPECTED_5_ARGS, separators=(",", ":"))
            + '},{"name":"configure_service","arguments":{"replicas":2}}]'
        )
        for sizes in ([10**6], [1]):
            content, calls, _ = self.parse(legacy, sizes)
            self.assertEqual(content, "")
            self.assert_calls(calls, [
                ("report_defect", EXPECTED_5_ARGS),
                ("configure_service", {"replicas": 2}),
            ])
            _assert_no_marker_leak(self, content)


class NemoChonkToolPromptTests(unittest.TestCase):
    def render_with_prompt(self, req: dict, messages: list[dict]):
        tp = server.ToolPrompt("mistral_deepseek", NEMOCHONK_TEMPLATE)
        prepared = tp.prepare(req, copy.deepcopy(messages), native=False, arch="nemochonk")
        segs, stops, started = server.format_chat_segments(
            "nemochonk", prepared, "m", mistral_tools=tp.mistral_tools, nemochonk_think_mode="auto"
        )
        segs = tp.segments(segs)
        return tp, prepared, "".join(t for t, _ in segs), segs

    def test_prepare_preserves_tool_role_tools_and_v15_history(self) -> None:
        msgs = [
            {"role": "system", "content": "System rules"},
            {"role": "user", "content": "Call a tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "report_defect", "arguments": json.dumps(EXPECTED_5_ARGS)},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ]
        tp, prepared, flat, segs = self.render_with_prompt(
            {"tools": [REPORT_DEFECT_TOOL], "tool_choice": "auto"}, msgs
        )
        self.assertEqual([m["role"] for m in prepared], ["system", "user", "assistant", "tool"])
        self.assertEqual(tp.mistral_tools, [REPORT_DEFECT_TOOL])
        self.assertEqual(prepared[0]["content"], "System rules")  # no instruction for tool_choice="auto"
        # P2 #6: valid JSON argument strings preserve their original spacing verbatim.
        expected_call = "[TOOL_CALLS]report_defect[ARGS]" + json.dumps(EXPECTED_5_ARGS)
        self.assertIn(expected_call, flat)
        self.assertNotIn('[{"name":', flat)
        self.assertIn("[TOOL_RESULTS]ok[/TOOL_RESULTS]", flat)
        for text, special in segs:
            self.assertNotIn("ARCANEMARK", text)
            if special:
                self.assertIn(text, ALLOWED_SPECIAL_TEXT)

        # Default tool_choice (None) behaves as auto: also no instruction.
        _, prep_default, _, _ = self.render_with_prompt({"tools": [REPORT_DEFECT_TOOL]}, msgs)
        self.assertEqual(prep_default[0]["content"], "System rules")

    def test_short_instruction_appended_only_when_not_auto(self) -> None:
        msgs = [{"role": "user", "content": "q"}]
        _, prep_req, flat_req, _ = self.render_with_prompt(
            {"tools": [REPORT_DEFECT_TOOL], "tool_choice": "required"}, msgs
        )
        self.assertIn("Call at least one of the listed functions.", prep_req[0]["content"])
        self.assertIn("[SYSTEM_PROMPT]Call at least one of the listed functions.[/SYSTEM_PROMPT]", flat_req)

        _, _, flat_named, _ = self.render_with_prompt(
            {"tools": [REPORT_DEFECT_TOOL],
             "tool_choice": {"type": "function", "function": {"name": "report_defect"}}}, msgs
        )
        self.assertIn("[SYSTEM_PROMPT]Call the function report_defect.[/SYSTEM_PROMPT]", flat_named)


class NemoChonkThinkSplitterTests(unittest.TestCase):
    def run_sp(self, sp: server.ThinkStreamSplitter, text: str, sizes: list[int]) -> tuple[str, str]:
        r = c = ""
        for chunk in _chunks(text, sizes):
            x, y = sp.push(chunk)
            r += x
            c += y
        x, y = sp.flush()
        return r + x, c + y

    def make_sp(self, in_think: bool = False, *, suppress: bool = False, strip_close: bool = True):
        return server.ThinkStreamSplitter(
            in_think, strip_leading_close=strip_close, open_tag="[THINK]", end_tag="[/THINK]",
            suppress_thinking=suppress,
        )

    def test_in_think_true_prefilled_and_newline_trim(self) -> None:
        text = "step 1, step 2[/THINK]\n\nFinal answer 391"
        for sizes in ([len(text)], [1], [2, 3, 5], [len("step 1, step 2"), len("[/THINK]")]):
            self.assertEqual(self.run_sp(self.make_sp(True), text, sizes), ("step 1, step 2", "Final answer 391"))
        self.assertEqual(self.run_sp(self.make_sp(True), "unfinished thought", [1]), ("unfinished thought", ""))

    def test_in_think_false_leading_open_tag_across_chunks(self) -> None:
        for text in ("[THINK]reasoning[/THINK]\nanswer", " \n\t[THINK]r[/THINK]\nans"):
            for sizes in ([len(text)], [1], [2, 4, 3], [len(text) - 5, 5]):
                self.assertEqual(self.run_sp(self.make_sp(False), text, sizes), (text.split("[THINK]")[1].split("[/THINK]")[0], "answer" if "answer" in text else "ans"))

    def test_suppress_thinking_drops_block_without_leaks(self) -> None:
        for text, in_think, want in (
            ("secret plan[/THINK]\nanswer", True, ("", "answer")),
            ("[THINK]secret plan[/THINK]\nanswer", False, ("", "answer")),
            ("[THINK]secret plan[/THINK]\nanswer", True, ("", "answer")),
            ("secret plan", True, ("", "")),          # unclosed prefilled think dropped at EOF
            ("answer only", False, ("", "answer only")),  # plain answer is never suppressed
        ):
            for sizes in ([len(text)], [1], [3, 7]):
                r, c = self.run_sp(self.make_sp(in_think, suppress=True), text, sizes)
                self.assertEqual((r, c), want, (text, in_think, sizes))
                self.assertNotIn("[THINK]", r + c)
                self.assertNotIn("[/THINK]", r + c)

    def test_non_thinking_text_and_partial_tag_at_eof(self) -> None:
        for text in ("Hello world", "[T", " \n[T", "[THINKER]x", "[/THINKER]", "", "\n"):
            for sizes in ([10**6], [1]):
                self.assertEqual(self.run_sp(self.make_sp(False), text, sizes), ("", text), (text, sizes))

    def test_streaming_matches_nonstream_and_leading_close_strip(self) -> None:
        texts = [
            "why[/THINK]\n\nans",
            " \n[THINK]why[/THINK]\nans",
            "[THINK]why[/THINK]ans",
            "[T",
            "plain answer",
            "[/THINK]\nans",
            "[/THINK][THINK]w[/THINK]a",
        ]
        for text in texts:
            for in_think in (False, True):
                for suppress in (False, True):
                    one_shot = self.run_sp(self.make_sp(in_think, suppress=suppress), text, [10**6])
                    one_char = self.run_sp(self.make_sp(in_think, suppress=suppress), text, [1])
                    self.assertEqual(one_char, one_shot, (text, in_think, suppress))

        self.assertEqual(self.run_sp(self.make_sp(False, strip_close=True), "[/THINK]\nans", [1]), ("", "ans"))
        self.assertEqual(self.run_sp(self.make_sp(False, strip_close=False), "[/THINK]\nans", [1]), ("", "[/THINK]\nans"))


# ---------------------------------------------------------------------------
# Loopback mock HTTP server harness
# ---------------------------------------------------------------------------

N_BASE = 256


class MockNemoChonkTokenizer:
    """Byte-level tokenizer whose special marker token IDs all have empty piece_bytes."""

    def __init__(self) -> None:
        self.piece_json_bytes: list[bytes | None] = [
            json.dumps(chr(i)).encode("utf-8") if i < 128 else None for i in range(N_BASE)
        ] + [b'""' for _ in SPECIAL_MARKERS]
        self.encoded_prompts: list[str] = []

    def encode(self, text: str, parse_special: bool = True, worker: Any = None, **kwargs: Any) -> list[int]:
        self.encoded_prompts.append(text)
        ids: list[int] = []
        while text:
            marker = next((m for m in SPECIAL_MARKERS if parse_special and text.startswith(m)), None)
            if marker is not None:
                ids.append(N_BASE + SPECIAL_MARKERS.index(marker))
                text = text[len(marker):]
            else:
                ids.extend(text[0].encode("utf-8"))
                text = text[1:]
        return ids

    def piece_bytes(self, tid: int) -> bytes:
        if tid < N_BASE:
            return bytes([tid])
        return b""  # special-token pieces are empty on this native vocab export


class MockNemoChonkEngine:
    arch = "nemochonk"
    eos_id = N_BASE + SPECIAL_MARKERS.index("</s>")
    eot_id = -1
    ctx = 32768
    slots = 1
    mtp = 3
    mtp_adaptive = False
    mtp_tau = 0.0
    mtp_tau_cum = 0.0
    dflash_spec = 0
    draft = ""
    vision = ""
    spec_kind = "nemochonk-mtp"
    observed_spec_kind = "nemochonk-mtp"
    observed_spec_depth = 3
    mode = "lossless"
    kv = "f16"
    tp = 1
    ready = True
    broken = False
    proc = None
    supports_cancel = True
    supports_host_cache = True
    supports_json_schema = False
    supports_prefix_ckpt = False
    capabilities = {"sampling": "1", "host_cache": "1", "cancel": "1"}

    def __init__(self) -> None:
        self.out_text = ""
        self.last_prompt_ids: list[int] = []
        self.last_max_tokens = 0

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
        self.last_prompt_ids = list(prompt_ids)
        self.last_max_tokens = max_tokens
        self.last_json_cmd = kwargs.get("json_cmd")
        if on_prefill is not None:
            on_prefill(0)
        gen_ids: list[int] = []
        rest = self.out_text
        while rest:
            marker = next((m for m in SPECIAL_MARKERS if rest.startswith(m)), None)
            if marker is not None:
                gen_ids.append(N_BASE + SPECIAL_MARKERS.index(marker))
                rest = rest[len(marker):]
            else:
                gen_ids.extend(rest[0].encode("utf-8"))
                rest = rest[1:]
        produced = 0
        for tid in gen_ids:
            if produced >= max_tokens:
                return produced, "length"
            if tid in stop_ids or (cancel_event is not None and cancel_event.is_set()):
                break
            on_token(tid)
            produced += 1
            if on_flush is not None:
                on_flush()
        return produced, "stop"

    def decoded_prompt(self) -> str:
        out: list[str] = []
        buf = bytearray()
        for tid in self.last_prompt_ids:
            if tid >= N_BASE:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out.append(SPECIAL_MARKERS[tid - N_BASE])
            else:
                buf.append(tid)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


class NemoChonkHttpApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.eng = MockNemoChonkEngine()
        self.tok = MockNemoChonkTokenizer()
        self.pool = server.ReplicaPool([
            server.ReplicaWorker(index=0, engine=self.eng, scheduler=None, card_spec="0")
        ])
        self.handler = server.make_http_handler(
            self.pool, self.tok, "mock", "nemochonk", ["0"], 0,
            chat_template=NEMOCHONK_TEMPLATE, tool_dialect="mistral_deepseek",
        )
        self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.thread.join(timeout=5.0)
        self.httpd.server_close()
        self.assertFalse(self.thread.is_alive(), "mock HTTP server thread leaked")

    def get(self, path: str) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection(*self.httpd.server_address, timeout=5)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200, body)
            return resp.status, json.loads(body)
        finally:
            conn.close()

    def post(self, path: str, body: dict[str, Any]) -> tuple[int, str]:
        conn = http.client.HTTPConnection(*self.httpd.server_address, timeout=5)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200, raw)
            return resp.status, raw
        finally:
            conn.close()

    @staticmethod
    def sse(raw: str) -> list[tuple[str | None, dict[str, Any]]]:
        events: list[tuple[str | None, dict[str, Any]]] = []
        cur_event: str | None = None
        for line in raw.splitlines():
            if line.startswith("event: "):
                cur_event = line[7:].strip()
            elif line.startswith("data: "):
                payload = line[6:]
                if payload != "[DONE]":
                    events.append((cur_event, json.loads(payload)))
                cur_event = None
        return events

    def test_health_capabilities(self) -> None:
        _, health = self.get("/health")
        self.assertEqual(health["status"], "ready")
        self.assertEqual(health["arch"], "nemochonk")
        self.assertIs(health["client_capabilities"]["thinking_control"], True)
        self.assertEqual(health["observed_spec_kind"], "nemochonk-mtp")
        self.assertEqual(health["observed_spec_depth"], 3)
        self.assertIs(health["capabilities"]["host_cache"], True)
        self.assertIs(health["capabilities"]["cancel"], True)
        self.assertIs(self.eng.supports_host_cache, True)
        self.assertIs(self.eng.supports_cancel, True)

    def test_messages_thinking_disabled(self) -> None:
        # Even if a model writes a stray [THINK] block while suppressed, it is dropped cleanly.
        self.eng.out_text = "[THINK]stray thought[/THINK]The answer is 391."
        _, raw = self.post("/v1/messages", {
            "model": "nemochonk", "max_tokens": 128, "stream": False,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Compute 17 * 23"}],
        })
        body = json.loads(raw)
        types = [b["type"] for b in body["content"]]
        self.assertEqual(types, ["text"])
        self.assertNotIn("thinking", types)
        text = "".join(b.get("text", "") for b in body["content"])
        self.assertEqual(text, "The answer is 391.")
        self.assertNotIn("[THINK]", text)
        self.assertNotIn("[/THINK]", text)
        prompt = self.eng.decoded_prompt()
        self.assertTrue(prompt.endswith("[THINK][/THINK]"), prompt)
        self.assertIn('"reasoning_effort": "low"', prompt)

    def test_messages_thinking_enabled_nonstream_and_stream(self) -> None:
        # Prompt prefills [THINK] for thinking enabled; model emits thought then [/THINK] and answer.
        self.eng.out_text = "17 times 20 is 340, plus 51 gives 391.[/THINK]\n\nThe answer is 391."
        base = {
            "model": "nemochonk", "max_tokens": 256,
            "thinking": {"type": "enabled", "budget_tokens": 256},
            "messages": [{"role": "user", "content": "Compute 17 * 23"}],
        }
        _, raw_ns = self.post("/v1/messages", {**base, "stream": False})
        ns = json.loads(raw_ns)
        self.assertEqual([b["type"] for b in ns["content"]], ["thinking", "text"])
        self.assertTrue(ns["content"][0]["thinking"].strip())
        self.assertEqual(ns["content"][0]["thinking"], "17 times 20 is 340, plus 51 gives 391.")
        self.assertIn("391", ns["content"][1]["text"])
        self.assertEqual(ns["content"][1]["text"], "The answer is 391.")
        _assert_no_marker_leak(self, ns["content"][1]["text"], ("[THINK]", "[/THINK]"))

        _, raw_s = self.post("/v1/messages", {**base, "stream": True})
        events = self.sse(raw_s)
        block_types = [d["content_block"]["type"] for ev, d in events if ev == "content_block_start"]
        self.assertEqual(block_types, ["thinking", "text"])
        think = "".join(
            d["delta"].get("thinking", "") for ev, d in events
            if ev == "content_block_delta" and d["delta"].get("type") == "thinking_delta"
        )
        text = "".join(
            d["delta"].get("text", "") for ev, d in events
            if ev == "content_block_delta" and d["delta"].get("type") == "text_delta"
        )
        self.assertTrue(think.strip())
        self.assertIn("391", text)
        self.assertEqual((think, text), (ns["content"][0]["thinking"], ns["content"][1]["text"]))
        _assert_no_marker_leak(self, text + think, ("[THINK]", "[/THINK]"))
        self.assertTrue(self.eng.decoded_prompt().endswith("[THINK]"))

    def test_messages_report_defect_tool_auto_and_forced_stream_nonstream(self) -> None:
        self.eng.out_text = REPORT_DEFECT_CALL
        for choice in ({"type": "auto"}, {"type": "tool", "name": "report_defect"}):
            for stream in (False, True):
                with self.subTest(choice=choice, stream=stream):
                    _, raw = self.post("/v1/messages", {
                        "model": "nemochonk", "max_tokens": 256, "stream": stream,
                        "tools": [ANTH_TOOL], "tool_choice": choice,
                        "messages": [{"role": "user", "content": "Report the defect with exact arguments."}],
                    })
                    if not stream:
                        body = json.loads(raw)
                        self.assertEqual([b["type"] for b in body["content"]], ["tool_use"])
                        tu = body["content"][0]
                        self.assertEqual(tu["name"], "report_defect")
                        self.assertEqual(tu["input"], EXPECTED_5_ARGS)
                        self.assertEqual(body["stop_reason"], "tool_use")
                        text_blocks = [b.get("text", "") for b in body["content"] if b.get("type") == "text"]
                        self.assertEqual("".join(text_blocks), "")
                    else:
                        events = self.sse(raw)
                        starts = [d["content_block"] for ev, d in events if ev == "content_block_start"]
                        self.assertEqual([b["type"] for b in starts], ["tool_use"])
                        self.assertEqual(starts[0]["name"], "report_defect")
                        partial = "".join(
                            d["delta"].get("partial_json", "") for ev, d in events
                            if ev == "content_block_delta" and d["delta"].get("type") == "input_json_delta"
                        )
                        self.assertEqual(json.loads(partial), EXPECTED_5_ARGS)
                        stop_reasons = [
                            d["delta"]["stop_reason"] for ev, d in events if ev == "message_delta"
                        ]
                        self.assertEqual(stop_reasons, ["tool_use"])
                        text_parts = [
                            d["delta"].get("text", "") for ev, d in events if ev == "content_block_delta"
                        ]
                        joined_text = "".join(text_parts)
                        self.assertEqual(joined_text, "")
                    _assert_no_marker_leak(self, raw)

    @staticmethod
    def _extract_response(obj: dict[str, Any]) -> tuple[list[str], str, list[dict], int]:
        items = obj.get("output") or []
        types = [it["type"] for it in items]
        texts: list[str] = []
        calls: list[dict] = []
        for it in items:
            if it["type"] == "message":
                for part in it.get("content") or []:
                    if part.get("type") == "output_text":
                        texts.append(part.get("text", ""))
            elif it["type"] == "function_call":
                calls.append(it)
        reasoning_tokens = ((obj.get("usage") or {}).get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        return types, "".join(texts), calls, int(reasoning_tokens or 0)

    def test_responses_reasoning_medium_nonstream_and_stream(self) -> None:
        self.eng.out_text = "17 * 23: 17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.[/THINK]\n\nThe result is 391."
        results = []
        for stream in (False, True):
            _, raw = self.post("/v1/responses", {
                "model": "nemochonk", "max_output_tokens": 256, "stream": stream,
                "reasoning": {"effort": "medium"},
                "input": [{"role": "user", "content": "Compute 17 * 23"}],
            })
            if stream:
                completed = [d for ev, d in self.sse(raw) if ev == "response.completed"]
                self.assertEqual(len(completed), 1)
                resp = completed[0]["response"]
            else:
                resp = json.loads(raw)
            types, text, calls, reasoning_tokens = self._extract_response(resp)
            self.assertEqual(types, ["reasoning", "message"])
            self.assertGreater(reasoning_tokens, 0)
            self.assertIn("391", text)
            self.assertEqual(calls, [])
            _assert_no_marker_leak(self, text, ("[THINK]", "[/THINK]"))
            results.append((types, text, reasoning_tokens))
        self.assertEqual(results[0], results[1])

    def test_responses_flat_function_tool_call_stream_and_nonstream(self) -> None:
        self.eng.out_text = REPORT_DEFECT_CALL
        for stream in (False, True):
            with self.subTest(stream=stream):
                _, raw = self.post("/v1/responses", {
                    "model": "nemochonk", "max_output_tokens": 256, "stream": stream,
                    "tools": [RESP_TOOL], "tool_choice": "auto",
                    "input": [{"role": "user", "content": "Report the defect."}],
                })
                if stream:
                    events = self.sse(raw)
                    seqs = [d["sequence_number"] for _, d in events if "sequence_number" in d]
                    self.assertEqual(seqs, list(range(len(seqs))))
                    self.assertIn("response.function_call_arguments.delta", [ev for ev, _ in events])
                    completed = [d["response"] for ev, d in events if ev == "response.completed"]
                    self.assertEqual(len(completed), 1)
                    resp = completed[0]
                else:
                    resp = json.loads(raw)
                types, text, calls, _ = self._extract_response(resp)
                self.assertEqual(types, ["function_call"])
                self.assertEqual(len(calls), 1)
                fc = calls[0]
                self.assertEqual(fc["name"], "report_defect")
                self.assertEqual(json.loads(fc["arguments"]), EXPECTED_5_ARGS)
                self.assertEqual(len(json.loads(fc["arguments"])), 5)
                self.assertTrue(fc["id"].startswith("fc_"), fc["id"])
                self.assertTrue(fc["call_id"].startswith("call_"), fc["call_id"])
                self.assertEqual(text, "")
                _assert_no_marker_leak(self, text + fc["arguments"])

    def test_responses_multiturn_function_call_output_arc_8821(self) -> None:
        # Round trip 1: real tool call produced by the mock engine.
        self.eng.out_text = REPORT_DEFECT_CALL
        _, raw1 = self.post("/v1/responses", {
            "model": "nemochonk", "max_output_tokens": 256, "stream": False,
            "tools": [RESP_TOOL], "tool_choice": "auto",
            "input": [{"role": "user", "content": "Report the defect."}],
        })
        _, _, fcs1, _ = self._extract_response(json.loads(raw1))
        self.assertEqual(len(fcs1), 1)
        fc_item = fcs1[0]
        call_id = fc_item["call_id"]

        # Round trip 2: feed real function_call + function_call_output + follow-up user turn.
        tool_result = json.dumps({"ticket_id": "ARC-8821", "status": "open"})
        self.eng.out_text = "Ticket ARC-8821 is open."
        _, raw2 = self.post("/v1/responses", {
            "model": "nemochonk", "max_output_tokens": 128, "stream": False,
            "tools": [RESP_TOOL], "tool_choice": "auto",
            "input": [
                {"role": "user", "content": "Report the defect."},
                fc_item,
                {"type": "function_call_output", "call_id": call_id, "output": tool_result},
                {"role": "user", "content": "Confirm the ticket ID and status in one sentence."},
            ],
        })
        resp2 = json.loads(raw2)
        types, text, fcs2, _ = self._extract_response(resp2)
        self.assertEqual(types, ["message"])
        self.assertEqual(fcs2, [])
        self.assertIn("ARC-8821", text)
        self.assertIn("open", text)
        _assert_no_marker_leak(self, text, ("[THINK]", "[/THINK]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"))

        prompt = self.eng.decoded_prompt()
        self.assertIn("ARC-8821", prompt)
        self.assertRegex(prompt, r"\[TOOL_RESULTS\][^\[]*ARC-8821[^\[]*\[/TOOL_RESULTS\]")
        for block in re.findall(r"\[INST\].*?\[/INST\]", prompt, flags=re.S):
            self.assertNotIn("ARC-8821", block)
            self.assertNotIn("[TOOL_RESULTS]", block)
        self.assertIn("[INST]Confirm the ticket ID", prompt)

    def test_chat_completions_reasoning_nonstream_and_stream(self) -> None:
        base_msgs = [{"role": "user", "content": "Compute 17 * 23"}]
        # Case 1: auto think mode, model opens [THINK] itself (and whitespace before it).
        for stream in (False, True):
            self.eng.out_text = " \n[THINK]17 * 23 = 391 because 340 + 51.[/THINK]\n\nThe answer is 391."
            _, raw = self.post("/v1/chat/completions", {
                "model": "nemochonk", "max_tokens": 256, "stream": stream,
                "messages": base_msgs,
            })
            if stream:
                deltas = [ch["delta"] for _, d in self.sse(raw) for ch in d.get("choices", [])]
                rc = "".join(d.get("reasoning_content") or "" for d in deltas)
                txt = "".join(d.get("content") or "" for d in deltas)
            else:
                msg = json.loads(raw)["choices"][0]["message"]
                rc = msg.get("reasoning_content") or ""
                txt = msg.get("content") or ""
            self.assertIn("340 + 51", rc)
            self.assertEqual(txt, "The answer is 391.")
            self.assertIn("391", txt)
            _assert_no_marker_leak(self, rc + txt, ("[THINK]", "[/THINK]"))

        # Case 2: prefilled [THINK] (reasoning_effort="high"), model continues reasoning then closes [/THINK].
        for stream in (False, True):
            self.eng.out_text = "17 * 23 = 391 via decomposition.[/THINK]\n\nThe answer is 391."
            _, raw = self.post("/v1/chat/completions", {
                "model": "nemochonk", "max_tokens": 256, "stream": stream,
                "reasoning_effort": "high", "messages": base_msgs,
            })
            self.assertTrue(self.eng.decoded_prompt().endswith("[THINK]"))
            if stream:
                deltas = [ch["delta"] for _, d in self.sse(raw) for ch in d.get("choices", [])]
                rc = "".join(d.get("reasoning_content") or "" for d in deltas)
                txt = "".join(d.get("content") or "" for d in deltas)
            else:
                msg = json.loads(raw)["choices"][0]["message"]
                rc = msg.get("reasoning_content") or ""
                txt = msg.get("content") or ""
            self.assertEqual(rc, "17 * 23 = 391 via decomposition.")
            self.assertEqual(txt, "The answer is 391.")
            _assert_no_marker_leak(self, rc + txt, ("[THINK]", "[/THINK]"))

    def test_chat_completions_report_defect_nonstream_and_stream(self) -> None:
        self.eng.out_text = REPORT_DEFECT_CALL
        for stream in (False, True):
            with self.subTest(stream=stream):
                _, raw = self.post("/v1/chat/completions", {
                    "model": "nemochonk", "max_tokens": 256, "stream": stream,
                    "tools": [REPORT_DEFECT_TOOL], "tool_choice": "auto",
                    "messages": [{"role": "user", "content": "Report the defect."}],
                })
                if not stream:
                    msg = json.loads(raw)["choices"][0]["message"]
                    self.assertIsNone(msg["content"])
                    tcs = msg["tool_calls"]
                    self.assertEqual(len(tcs), 1)
                    self.assertEqual(tcs[0]["function"]["name"], "report_defect")
                    self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), EXPECTED_5_ARGS)
                    self.assertEqual(len(json.loads(tcs[0]["function"]["arguments"])), 5)
                else:
                    deltas = [ch["delta"] for _, d in self.sse(raw) for ch in d.get("choices", [])]
                    txt = "".join(d.get("content") or "" for d in deltas)
                    self.assertEqual(txt, "")
                    by_index: dict[int, dict] = {}
                    for d in deltas:
                        for tc in d.get("tool_calls") or []:
                            slot = by_index.setdefault(tc["index"], {"name": "", "arguments": "", "id": None})
                            slot["id"] = tc.get("id") or slot["id"]
                            slot["name"] += tc["function"].get("name") or ""
                            slot["arguments"] += tc["function"].get("arguments") or ""
                    self.assertEqual(len(by_index), 1)
                    slot = by_index[0]
                    self.assertEqual(slot["name"], "report_defect")
                    self.assertEqual(json.loads(slot["arguments"]), EXPECTED_5_ARGS)
                    self.assertTrue(slot["id"].startswith("call_"))

    def test_p2_3_responses_sse_whitespace_between_calls(self) -> None:
        self.eng.out_text = f"{REPORT_DEFECT_CALL}\n[TOOL_CALLS]report_defect[ARGS]{json.dumps(EXPECTED_5_ARGS)}"
        items_by_mode = {}
        for stream in (False, True):
            _, raw = self.post("/v1/responses", {
                "model": "nemochonk", "max_output_tokens": 512, "stream": stream,
                "tools": [REPORT_DEFECT_TOOL], "tool_choice": "auto",
                "input": [{"role": "user", "content": "Call report_defect twice."}],
            })
            resp = (
                next(d["response"] for ev, d in self.sse(raw) if ev == "response.completed")
                if stream else json.loads(raw)
            )
            items_by_mode[stream] = [it["type"] for it in resp["output"]]
        self.assertEqual(items_by_mode[False], ["function_call", "function_call"])
        self.assertEqual(items_by_mode[True], ["function_call", "function_call"])

    def test_p2_4_responses_reasoning_tokens_stable_with_stop_filter(self) -> None:
        self.eng.out_text = "[THINK]abc[/THINK]ok"
        counts = []
        for stop in (None, "abcZ"):
            for stream in (False, True):
                req = {
                    "model": "nemochonk", "max_output_tokens": 64, "stream": stream,
                    "input": [{"role": "user", "content": "Think briefly."}],
                }
                if stop is not None:
                    req["stop"] = [stop]
                _, raw = self.post("/v1/responses", req)
                resp = (
                    next(d["response"] for ev, d in self.sse(raw) if ev == "response.completed")
                    if stream else json.loads(raw)
                )
                counts.append(resp["usage"]["output_tokens_details"]["reasoning_tokens"])
        # 1 token [THINK] + 3 tokens "abc" + 1 token [/THINK] = 5 for every stop/stream combination.
        self.assertEqual(counts, [5, 5, 5, 5])

        # Positive stop-match control: matching "abc" inside reasoning must halt before "ok".
        for stream in (False, True):
            _, raw = self.post("/v1/responses", {
                "model": "nemochonk", "max_output_tokens": 64, "stream": stream,
                "stop": ["abc"],
                "input": [{"role": "user", "content": "Think briefly."}],
            })
            resp = (
                next(d["response"] for ev, d in self.sse(raw) if ev == "response.completed")
                if stream else json.loads(raw)
            )
            out_text = "".join(
                p["text"]
                for it in resp["output"] if it["type"] == "message"
                for p in it["content"] if p["type"] == "output_text"
            )
            self.assertEqual(out_text, "")
            self.assertNotIn("ok", json.dumps(resp["output"]))

    def test_v2_p2_1_split_think_opener_reasoning_tokens(self) -> None:
        # 7 single-byte tokens for "[THINK]" + 3 bytes "abc" + 1 special token [/THINK] = 11 reasoning tokens.
        counter = server._ReasoningTokenCounter(
            server.ThinkStreamSplitter(False, strip_leading_close=True, open_tag="[THINK]", end_tag="[/THINK]")
        )
        for b in b"[THINK]abc":
            counter.add(bytes([b]))
        counter.add(b"[/THINK]")
        counter.add(b"ok")
        self.assertEqual(counter.count, 11)

        # 1-token "[THINK]" + 3 bytes "abc" + 1 token "[/THINK]" = 5.
        counter1 = server._ReasoningTokenCounter(
            server.ThinkStreamSplitter(False, strip_leading_close=True, open_tag="[THINK]", end_tag="[/THINK]")
        )
        counter1.add(b"[THINK]")
        for b in b"abc":
            counter1.add(bytes([b]))
        counter1.add(b"[/THINK]")
        counter1.add(b"ok")
        self.assertEqual(counter1.count, 5)

    def test_v2_p2_2_mixed_prose_and_calls_preserve_whitespace_sse(self) -> None:
        self.eng.out_text = f"Here{REPORT_DEFECT_CALL}\n[TOOL_CALLS]report_defect[ARGS]{json.dumps(EXPECTED_5_ARGS)}"
        texts = {}
        for stream in (False, True):
            _, raw = self.post("/v1/responses", {
                "model": "nemochonk", "max_output_tokens": 512, "stream": stream,
                "tools": [REPORT_DEFECT_TOOL], "tool_choice": "auto",
                "input": [{"role": "user", "content": "Say Here then call twice."}],
            })
            resp = (
                next(d["response"] for ev, d in self.sse(raw) if ev == "response.completed")
                if stream else json.loads(raw)
            )
            texts[stream] = "".join(
                p["text"]
                for it in resp["output"] if it["type"] == "message"
                for p in it["content"] if p["type"] == "output_text"
            )
        self.assertEqual(texts[False], "Here\n")
        self.assertEqual(texts[True], "Here\n")

    def test_v2_p2_5_http_response_format_schema_forwarded(self) -> None:
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        self.eng.supports_json_schema = True
        self.eng.out_text = '{"ok": true}'
        self.post("/v1/chat/completions", {
            "model": "nemochonk", "max_tokens": 32,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "status", "schema": schema},
            },
            "messages": [{"role": "user", "content": "Return ok."}],
        })
        prompt = self.eng.decoded_prompt()
        self.assertIn("[MODEL_SETTINGS]", prompt)
        m = re.search(r"\[MODEL_SETTINGS\](.*?)\[/MODEL_SETTINGS\]", prompt, re.S)
        self.assertIsNotNone(m)
        settings = json.loads(m.group(1))
        self.assertEqual(settings["json_schema"], schema)
        self.assertIsNotNone(self.eng.last_json_cmd)
        cmd_text = self.eng.last_json_cmd.decode("ascii")
        self.assertTrue(cmd_text.startswith("J schema_hex "), cmd_text)
        self.assertEqual(json.loads(bytes.fromhex(cmd_text.split()[2]).decode("utf-8")), schema)


class NemoChonkAuditRegressionTests(unittest.TestCase):
    """Targeted regression tests for every P1 and P2 caught in the dual read-only audits."""

    def _run_parser(self, text: str, tools: list[dict], chunk: int | None = None) -> tuple[list[dict], str, int]:
        parser = server.ToolCallParser("mistral_deepseek", NEMOCHONK_TEMPLATE, tools)
        deltas: list[dict] = []
        if chunk is None:
            deltas.extend(parser.feed(text))
        else:
            for i in range(0, len(text), chunk):
                deltas.extend(parser.feed(text[i:i + chunk]))
        deltas.extend(parser.finish("stop"))
        calls = [c for d in deltas for c in d.get("tool_calls", [])]
        content = "".join(d.get("content", "") for d in deltas)
        return calls, content, parser.rejected

    def test_p1_1_malformed_array_and_string_do_not_spawn_inner_calls(self) -> None:
        tools = [{"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}]
        for payload in (
            '[TOOL_CALLS]bad[ARGS]["[TOOL_CALLS]run[ARGS]{}"]',
            '[TOOL_CALLS]bad[ARGS]"[TOOL_CALLS]run[ARGS]{}"',
            '[TOOL_CALLS]bad[ARGS][{"nested": "[TOOL_CALLS]run[ARGS]{}"}]',
            "[TOOL_CALLS]bad[ARGS]{'q': '} [TOOL_CALLS]run[ARGS]{}'}",
            "[TOOL_CALLS]bad[ARGS]'[TOOL_CALLS]run[ARGS]{}'",
        ):
            for chunk in (None, 1, 3):
                with self.subTest(payload=payload, chunk=chunk):
                    calls, content, rejected = self._run_parser(payload, tools, chunk=chunk)
                    self.assertEqual(calls, [])
                    self.assertEqual(rejected, 1)
                    self.assertEqual(content, payload)

    def test_p1_2_suppress_thinking_survives_whitespace_and_consecutive_blocks(self) -> None:
        # > 4096 leading spaces followed by [THINK]secret[/THINK]ok
        raw_ws = (" " * 4200) + "[THINK]secret[/THINK]ok"
        for chunk in (len(raw_ws), 1, 500):
            with self.subTest(case="leading_ws", chunk=chunk):
                sp = server.ThinkStreamSplitter(False, strip_leading_close=True, open_tag="[THINK]", end_tag="[/THINK]", suppress_thinking=True)
                rc_parts, txt_parts = [], []
                for i in range(0, len(raw_ws), chunk):
                    r, t = sp.push(raw_ws[i:i + chunk])
                    rc_parts.append(r)
                    txt_parts.append(t)
                r, t = sp.flush()
                rc_parts.append(r)
                txt_parts.append(t)
                self.assertEqual("".join(rc_parts), "")
                self.assertEqual("".join(txt_parts).lstrip(" "), "ok")

        # Leading Unicode whitespace (U+00A0) and between consecutive [THINK] blocks
        for raw_u in (
            "\u00a0[THINK]secret[/THINK]ok",
            "[THINK]a[/THINK]\u00a0[THINK]secret[/THINK]ok",
        ):
            for suppress in (True, False):
                for chunk in (len(raw_u), 1):
                    with self.subTest(case="unicode_ws", raw_u=raw_u, suppress=suppress, chunk=chunk):
                        sp = server.ThinkStreamSplitter(False, strip_leading_close=True, open_tag="[THINK]", end_tag="[/THINK]", suppress_thinking=suppress)
                        rc_parts, txt_parts = [], []
                        for i in range(0, len(raw_u), chunk):
                            r, t = sp.push(raw_u[i:i + chunk])
                            rc_parts.append(r)
                            txt_parts.append(t)
                        r, t = sp.flush()
                        rc_parts.append(r)
                        txt_parts.append(t)
                        rc, txt = "".join(rc_parts), "".join(txt_parts)
                        self.assertNotIn("[THINK]", txt)
                        self.assertNotIn("secret", txt)
                        self.assertEqual(txt.strip(), "ok")
                        if suppress:
                            self.assertEqual(rc, "")
                        else:
                            self.assertIn("secret", rc)

        # Consecutive [THINK] blocks
        raw_multi = "[THINK]first[/THINK]\n[THINK]second[/THINK]answer"
        for suppress in (True, False):
            for chunk in (len(raw_multi), 1, 4):
                with self.subTest(case="multi", suppress=suppress, chunk=chunk):
                    sp = server.ThinkStreamSplitter(False, strip_leading_close=True, open_tag="[THINK]", end_tag="[/THINK]", suppress_thinking=suppress)
                    rc_parts, txt_parts = [], []
                    for i in range(0, len(raw_multi), chunk):
                        r, t = sp.push(raw_multi[i:i + chunk])
                        rc_parts.append(r)
                        txt_parts.append(t)
                    r, t = sp.flush()
                    rc_parts.append(r)
                    txt_parts.append(t)
                    rc, txt = "".join(rc_parts), "".join(txt_parts)
                    self.assertNotIn("[THINK]", txt)
                    self.assertNotIn("[/THINK]", txt)
                    self.assertNotIn("second", txt)
                    self.assertEqual(txt.strip(), "answer")
                    if suppress:
                        self.assertEqual(rc, "")
                    else:
                        self.assertIn("first", rc)
                        self.assertIn("second", rc)

    def test_p1_3_markdown_examples_and_deepseek_frame_isolation(self) -> None:
        tools = [{"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}]
        for md in (
            "Example: `[TOOL_CALLS]run[ARGS]{}` in text.",
            "```text\n[TOOL_CALLS]run[ARGS]{}\n```",
            "> ~~~\n> [TOOL_CALLS]run[ARGS]{}\n> ~~~",
            "> - ~~~\n>   [TOOL_CALLS]run[ARGS]{}\n>   ~~~",
            "> ~~~\n>     ~~~\n> [TOOL_CALLS]run[ARGS]{}\n> ~~~",
            "```text\n[TOOL_CALLS]run[ARGS]{}\n```extra\n[TOOL_CALLS]run[ARGS]{}\n```",
            "Escaped: \\\\`[TOOL_CALLS]run[ARGS]{}` in text.",
            '```json\n[TOOL_CALLS][{"name":"run","arguments":{}}]\n```',
            "~~~~text\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>run\n```json\n{}\n```\n<｜tool▁call▁end｜>\n~~~~",
        ):
            for chunk in (None, 1):
                with self.subTest(md=md, chunk=chunk):
                    calls, content, _ = self._run_parser(md, tools, chunk=chunk)
                    self.assertEqual(calls, [])
                    self.assertEqual(content, md)

        # Escaped single backtick must NOT open inline code (so real call executes).
        escaped_open = "\\`[TOOL_CALLS]run[ARGS]{}"
        for chunk in (None, 1):
            with self.subTest(md=escaped_open, chunk=chunk):
                calls, _, _ = self._run_parser(escaped_open, tools, chunk=chunk)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["function"]["name"], "run")

        # DeepSeek standalone and grouped frames through ToolCallParser must reject v15 <name>[ARGS]{} bodies.
        for ds_frame in (
            "<｜tool▁call▁begin｜>run[ARGS]{}<｜tool▁call▁end｜>",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>run[ARGS]{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ):
            for chunk in (None, 1):
                with self.subTest(ds_frame=ds_frame, chunk=chunk):
                    calls, _, rejected = self._run_parser(ds_frame, tools, chunk=chunk)
                    self.assertEqual(calls, [])
                    self.assertGreaterEqual(rejected, 1)

        with self.assertRaises(ValueError):
            server._tool_call_functions("mistral_deepseek", "run[ARGS]{}", {"run": {}})

    def test_p2_1_consecutive_opener_and_unquoted_recovery(self) -> None:
        tools = [{"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}]
        for sample in (
            "[TOOL_CALLS][TOOL_CALLS]run[ARGS]{}",
            '[TOOL_CALLS]broken[ARGS]{"a":1[TOOL_CALLS]run[ARGS]{}',
        ):
            for chunk in (None, 1):
                with self.subTest(sample=sample, chunk=chunk):
                    calls, content, rejected = self._run_parser(sample, tools, chunk=chunk)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["function"]["name"], "run")
                    self.assertGreaterEqual(rejected, 1)

    def test_p2_2_lone_surrogate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            server._tool_call_functions(
                "mistral_deepseek",
                r'run[ARGS]{"x":"\ud800"}',
                {"run": {"x": {}}},
                allow_mistral_v15=True,
            )

    def test_p2_5_and_6_json_schema_inline_thinking_and_prefix(self) -> None:
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        segs, _, started = server.format_chat_segments(
            "nemochonk",
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "text", "text": "partial"},
                    ],
                    "prefix": True,
                },
            ],
            reasoning_effort="low",
            nemochonk_think_mode="open",
            nemochonk_json_schema=schema,
        )
        flat = "".join(t for t, _ in segs)
        m = re.search(r"\[MODEL_SETTINGS\](.*?)\[/MODEL_SETTINGS\]", flat, re.S)
        self.assertIsNotNone(m)
        self.assertEqual(json.loads(m.group(1)), {"json_schema": schema, "reasoning_effort": "low"})
        self.assertIn("[THINK]hmm[/THINK]partial", flat)
        self.assertFalse(flat.endswith("</s>"))
        self.assertFalse(flat.endswith("[THINK]"))
        self.assertFalse(started)

    def test_v2_p2_3_history_strict_validation_and_template_tojson(self) -> None:
        tools = [{"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {}}}}]
        tp = server.ToolPrompt("mistral_deepseek", NEMOCHONK_TEMPLATE)
        # Dict history arguments serialize with spaced template tojson
        prepared = tp.prepare(
            {"tools": tools, "tool_choice": "auto"},
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "run", "arguments": {"a": 1, "b": 2}}}
                ]},
            ],
            native=False, arch="nemochonk",
        )
        flat = "".join(t for t, _ in server.format_chat_segments("nemochonk", prepared, mistral_tools=tp.mistral_tools)[0])
        self.assertIn('{"a": 1, "b": 2}', flat)

        # NaN, Infinity, and lone surrogate strings are rejected with ChatRequestError (HTTP 400)
        # Duplicate JSON keys concealing invalid values (NaN / lone surrogate) must fail closed.
        with self.assertRaises(ValueError):
            server._tool_call_functions(
                "mistral_deepseek",
                'run[ARGS]{"x":NaN,"x":1}',
                {"run": {"x": {}}},
                allow_mistral_v15=True,
            )
        with self.assertRaises(ValueError):
            server._tool_call_functions(
                "mistral_deepseek",
                r'run[ARGS]{"x":"\ud800","x":1}',
                {"run": {"x": {}}},
                allow_mistral_v15=True,
            )
        for bad_args in ('{"x": NaN}', '{"x": Infinity}', r'{"x": "\ud800"}', '{"x": NaN, "x": 1}', r'{"x": "\ud800", "x": 1}'):
            with self.subTest(bad_args=bad_args):
                tp_bad = server.ToolPrompt("mistral_deepseek", NEMOCHONK_TEMPLATE)
                with self.assertRaises(server.ChatRequestError):
                    tp_bad.prepare(
                        {"tools": tools, "tool_choice": "auto"},
                        [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "", "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "run", "arguments": bad_args}}
                            ]},
                        ],
                        native=False, arch="nemochonk",
                    )

    def test_p2_7_cli_help_mtp_and_bare_spec_guards(self) -> None:
        help_text = server.build_arg_parser().format_help()
        self.assertIn("1..3 for NemoChonk MTP", help_text)
        self.assertNotIn("1..5 for NemoChonk", help_text)
        key, val = b"general.architecture", b"nemochonk"
        gguf_bytes = (
            b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(key)) + key
            + struct.pack("<I", 8)
            + struct.pack("<Q", len(val)) + val
        )
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "nc.gguf"
            gguf.write_bytes(gguf_bytes)
            err_mtp = io.StringIO()
            with contextlib.redirect_stderr(err_mtp):
                with self.assertRaises(SystemExit) as ctx_mtp:
                    server.main(["--engine-bin", "/bin/true", "--model", str(gguf), "--mtp", "1"])
            self.assertEqual(ctx_mtp.exception.code, 2)
            self.assertIn("nemochonk", err_mtp.getvalue().lower())
            self.assertIn("mtp", err_mtp.getvalue().lower())

            err_spec = io.StringIO()
            with contextlib.redirect_stderr(err_spec):
                with self.assertRaises(SystemExit) as ctx_spec:
                    server.main(["--engine-bin", "/bin/true", "--model", str(gguf), "--spec", "3"])
            self.assertEqual(ctx_spec.exception.code, 2)
            self.assertIn("nemochonk", err_spec.getvalue().lower())
            self.assertIn("spec", err_spec.getvalue().lower())


if __name__ == "__main__":
    unittest.main()
