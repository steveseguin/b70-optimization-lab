"""CPU-only replay & trace tests for #816: Inkling-2 report_defect tool-call framing, parser & SSE assembly.

Replays inert synthetic fixtures (zero model downloads, zero tool execution, zero sleeps) through the
actual `InklingStreamSplitter`, `ToolCallParser`, OpenAI SSE delta assembly, and non-streaming assembly.
"""
from __future__ import annotations

import ast
import http.client
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from typing import Any
from unittest.mock import patch

_SERVE_DIR = str(Path(__file__).resolve().parent)
if _SERVE_DIR not in sys.path:
    sys.path.insert(0, _SERVE_DIR)

import universal_server as us  # noqa: E402


REPORT_DEFECT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "report_defect",
        "description": "Report an active defect found in the codebase.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "symbol": {"type": "string"},
                "error_code": {"type": "string"},
                "severity": {"type": "string"},
                "summary": {"type": "string"},
            },
            "required": ["file_path", "symbol", "error_code", "severity", "summary"],
        },
    },
}

ZERO_ARG_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_status",
        "description": "Return current service status with no arguments.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

EXPECTED_5_ARGS: dict[str, str] = {
    "file_path": "arcane/src/runtime/kv_ring_03.cpp",
    "symbol": "evict_oldest_slot_32k",
    "error_code": "ERR-32K-7419-ORBIT",
    "severity": "P1",
    "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp",
}


def _replay_non_stream(
    raw_native_output: str,
    tools: list[dict[str, Any]],
    *,
    strict_required: bool = False,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """Replay raw Inkling output through actual non-streaming splitter + ToolCallParser."""
    reasoning, content = us.split_inkling_output(raw_native_output, tool_calls=True)
    parser = us.ToolCallParser("inkling2", "", tools, strict_required=strict_required)
    deltas = parser.feed(content)
    deltas.extend(parser.finish(finish_reason))
    calls = [
        {k: v for k, v in call.items() if k != "index"}
        for delta in deltas
        for call in delta.get("tool_calls", [])
    ]
    prose = "".join(delta.get("content", "") for delta in deltas)
    final_content = None if calls and not prose.strip() else prose
    return {
        "reasoning_content": reasoning,
        "content": final_content,
        "tool_calls": calls,
        "finish_reason": "tool_calls" if (calls and finish_reason != "length") else finish_reason,
        "warning": parser.warning(),
        "rejected": parser.rejected,
        "missing_required_calls": parser.missing_required_calls,
        "missing_required_details": list(parser.missing_required_details),
    }


def _replay_stream(
    raw_native_output: str,
    tools: list[dict[str, Any]],
    *,
    chunk_size: int = 3,
    strict_required: bool = False,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """Replay raw Inkling output in chunk_size pieces through actual streaming splitter + SSE client assembly."""
    splitter = us.InklingStreamSplitter(tool_calls=True)
    parser = us.ToolCallParser("inkling2", "", tools, strict_required=strict_required)
    sse_deltas: list[dict[str, Any]] = []

    def _emit(rc: str, txt: str) -> None:
        if rc:
            sse_deltas.append({"reasoning_content": rc})
        for delta in parser.feed(txt):
            sse_deltas.append(delta)

    for i in range(0, len(raw_native_output), chunk_size):
        piece = raw_native_output[i : i + chunk_size]
        _emit(*splitter.push(piece))
    _emit(*splitter.flush())
    for delta in parser.finish(finish_reason):
        sse_deltas.append(delta)

    # OpenAI SSE client assembly (reconstruct reasoning, content, and indexed tool_calls verbatim)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    assembled_by_idx: dict[int, dict[str, Any]] = {}
    for d in sse_deltas:
        if d.get("reasoning_content"):
            reasoning_parts.append(d["reasoning_content"])
        if d.get("content"):
            content_parts.append(d["content"])
        for tc in d.get("tool_calls", []):
            idx = tc["index"]
            entry = assembled_by_idx.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                entry["id"] = tc["id"]
            if tc.get("type"):
                entry["type"] = tc["type"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                entry["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                entry["function"]["arguments"] += fn["arguments"]

    calls = [assembled_by_idx[i] for i in sorted(assembled_by_idx)]
    prose = "".join(content_parts)
    final_content = None if calls and not prose.strip() else prose
    return {
        "reasoning_content": "".join(reasoning_parts),
        "content": final_content,
        "tool_calls": calls,
        "finish_reason": "tool_calls" if (calls and finish_reason != "length") else finish_reason,
        "warning": parser.warning(),
        "rejected": parser.rejected,
        "missing_required_calls": parser.missing_required_calls,
        "missing_required_details": list(parser.missing_required_details),
    }


def _strip_call_ids(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": c["type"], "function": dict(c["function"])} for c in calls]


class InklingToolCallReplay816Tests(unittest.TestCase):
    """Exact #816 replay matrix across streaming and non-streaming Inkling tool-call paths."""

    def test_complete_five_field_json_and_chunk_split_parity(self) -> None:
        payloads = [
            ("native_args", {"name": "report_defect", "args": EXPECTED_5_ARGS}),
            ("openai_arguments", {"name": "report_defect", "arguments": EXPECTED_5_ARGS}),
            ("parameters_key", {"name": "report_defect", "parameters": EXPECTED_5_ARGS}),
            ("alias_params", {"name": "report_defect", "params": EXPECTED_5_ARGS}),
            ("flat_schema_keys", {"name": "report_defect", **EXPECTED_5_ARGS}),
            ("nested_string_json", {"name": "report_defect", "args": json.dumps(EXPECTED_5_ARGS)}),
        ]
        for label, body in payloads:
            raw = (
                "<|message_model|>report_defect<|content_invoke_tool_json|>"
                + json.dumps(body, separators=(",", ":"))
                + "<|end_message|><|content_model_end_sampling|>"
            )
            ns = _replay_non_stream(raw, [REPORT_DEFECT_TOOL])
            self.assertEqual(ns["finish_reason"], "tool_calls", label)
            self.assertEqual(len(ns["tool_calls"]), 1, label)
            self.assertEqual(ns["tool_calls"][0]["function"]["name"], "report_defect", label)
            self.assertEqual(json.loads(ns["tool_calls"][0]["function"]["arguments"]), EXPECTED_5_ARGS, label)
            self.assertIsNone(ns["content"], label)
            self.assertIsNone(ns["warning"], label)
            self.assertEqual(ns["missing_required_calls"], 0, label)

            for chunk_size in (1, 2, 3, 5, 7, 13, 31):
                with self.subTest(payload=label, chunk_size=chunk_size):
                    st = _replay_stream(raw, [REPORT_DEFECT_TOOL], chunk_size=chunk_size)
                    self.assertEqual(_strip_call_ids(st["tool_calls"]), _strip_call_ids(ns["tool_calls"]))
                    self.assertEqual(st["content"], ns["content"])
                    self.assertEqual(st["finish_reason"], ns["finish_reason"])
                    self.assertEqual(st["warning"], ns["warning"])
                    self.assertEqual(st["missing_required_calls"], 0)

    def test_047e5d5ee9_32k_t3_dual_call_replay_default_vs_opt_in_strict(self) -> None:
        # Reproduce exact 047e5d5ee9 32k_T3 shape: phantom leading empty call + exact 5-arg second call.
        raw_dual = (
            "<|message_model|>report_defect<|content_invoke_tool_json|>"
            '{"name":"report_defect","args":{}}<|end_message|>'
            "<|message_model|>report_defect<|content_invoke_tool_json|>"
            + json.dumps({"name": "report_defect", "args": EXPECTED_5_ARGS}, separators=(",", ":"))
            + "<|end_message|><|content_model_end_sampling|>"
        )
        # Default (strict_required=False): preserves both calls verbatim (no hidden default change),
        # while recording the missing required keys diagnostic on call[0].
        ns = _replay_non_stream(raw_dual, [REPORT_DEFECT_TOOL], strict_required=False)
        st = _replay_stream(raw_dual, [REPORT_DEFECT_TOOL], chunk_size=4, strict_required=False)
        self.assertEqual(_strip_call_ids(st["tool_calls"]), _strip_call_ids(ns["tool_calls"]))
        self.assertEqual(len(ns["tool_calls"]), 2)
        self.assertEqual(json.loads(ns["tool_calls"][0]["function"]["arguments"]), {})
        self.assertEqual(json.loads(ns["tool_calls"][1]["function"]["arguments"]), EXPECTED_5_ARGS)
        self.assertEqual(ns["missing_required_calls"], 1)
        self.assertEqual(
            ns["missing_required_details"][0]["missing"],
            ("file_path", "symbol", "error_code", "severity", "summary"),
        )

        # Opt-in strict_required=True: rejects empty call[0] to preserved text + warning, keeps exact call[1]!
        ns_strict = _replay_non_stream(raw_dual, [REPORT_DEFECT_TOOL], strict_required=True)
        st_strict = _replay_stream(raw_dual, [REPORT_DEFECT_TOOL], chunk_size=4, strict_required=True)
        self.assertEqual(_strip_call_ids(st_strict["tool_calls"]), _strip_call_ids(ns_strict["tool_calls"]))
        self.assertEqual(len(ns_strict["tool_calls"]), 1)
        self.assertEqual(json.loads(ns_strict["tool_calls"][0]["function"]["arguments"]), EXPECTED_5_ARGS)
        self.assertEqual(ns_strict["rejected"], 1)
        self.assertIsNotNone(ns_strict["warning"])
        self.assertIn('{"name":"report_defect","args":{}}', ns_strict["content"] or "")

    def test_omitted_args_explicit_empty_and_unrecognized_extra_fields(self) -> None:
        # 1. Omitted args field (`{"name":"report_defect"}`): default records diagnostic; strict rejects without fabricating.
        raw_omitted = '<|message_model|>report_defect<|content_invoke_tool_json|>{"name":"report_defect"}<|end_message|>'
        ns_def = _replay_non_stream(raw_omitted, [REPORT_DEFECT_TOOL], strict_required=False)
        self.assertEqual(len(ns_def["tool_calls"]), 1)
        self.assertEqual(json.loads(ns_def["tool_calls"][0]["function"]["arguments"]), {})
        self.assertEqual(ns_def["missing_required_calls"], 1)

        ns_str = _replay_non_stream(raw_omitted, [REPORT_DEFECT_TOOL], strict_required=True)
        self.assertEqual(ns_str["tool_calls"], [])
        self.assertEqual(ns_str["finish_reason"], "stop")
        self.assertEqual(ns_str["rejected"], 1)
        self.assertIn('{"name":"report_defect"}', ns_str["content"] or "")

        # 2. Unrecognized extra argument fields MUST NOT silently drop data to `{}` — always preserve as text + reject!
        raw_unrec = (
            '<|message_model|>report_defect<|content_invoke_tool_json|>'
            '{"name":"report_defect","payload":{"file_path":"a.cpp"}}<|end_message|>'
        )
        for strict in (False, True):
            with self.subTest(unrecognized_strict=strict):
                res_ns = _replay_non_stream(raw_unrec, [REPORT_DEFECT_TOOL], strict_required=strict)
                res_st = _replay_stream(raw_unrec, [REPORT_DEFECT_TOOL], chunk_size=3, strict_required=strict)
                self.assertEqual(res_ns["tool_calls"], [])
                self.assertEqual(res_st["tool_calls"], [])
                self.assertEqual(res_ns["rejected"], 1)
                self.assertEqual(res_st["rejected"], 1)
                self.assertIsNotNone(res_ns["warning"])
                self.assertIn('"payload":{"file_path":"a.cpp"}', res_ns["content"] or "")
                self.assertEqual(res_st["content"], res_ns["content"])

    def test_malformed_json_unclosed_frame_and_embedded_end_marker_in_string(self) -> None:
        # 1. Malformed / truncated JSON & non-object args -> preserved as text + rejected, never claimed as tool_calls.
        for label, body in (
            ("truncated_json", '{"name":"report_defect","args":{"file_path":"a.cpp"'),
            ("invalid_syntax", '{"name":"report_defect","args":{bad}}'),
            ("array_args", '{"name":"report_defect","args":["a","b"]}'),
            ("scalar_args", '{"name":"report_defect","args":42}'),
        ):
            raw = f"<|message_model|>report_defect<|content_invoke_tool_json|>{body}<|end_message|>"
            with self.subTest(malformed=label):
                ns = _replay_non_stream(raw, [REPORT_DEFECT_TOOL])
                st = _replay_stream(raw, [REPORT_DEFECT_TOOL], chunk_size=2)
                self.assertEqual(ns["tool_calls"], [])
                self.assertEqual(st["tool_calls"], [])
                self.assertEqual(ns["rejected"], 1)
                self.assertEqual(st["rejected"], 1)
                self.assertIn(body, ns["content"] or "")
                self.assertEqual(st["content"], ns["content"])

        # 2. Unclosed invoke frame followed by <|content_model_end_sampling|> or <|message_model|> MUST NOT leak
        # control markers into the JSON body or swallow the following text message!
        raw_unclosed = (
            '<|message_model|>report_defect<|content_invoke_tool_json|>{"name":"report_defect","args":{'
            '<|message_model|><|content_text|>Fallback explanation.<|end_message|><|content_model_end_sampling|>'
        )
        ns_u = _replay_non_stream(raw_unclosed, [REPORT_DEFECT_TOOL])
        st_u = _replay_stream(raw_unclosed, [REPORT_DEFECT_TOOL], chunk_size=5)
        self.assertEqual(ns_u["tool_calls"], [])
        self.assertEqual(st_u["tool_calls"], [])
        self.assertIn("Fallback explanation.", ns_u["content"] or "")
        self.assertNotIn("<|content_model_end_sampling|>", ns_u["content"] or "")
        self.assertEqual(st_u["content"], ns_u["content"])

        # 3. Embedded control markers inside JSON string values (including <|end_message|>,
        # <|message_model|>, <|content_model_end_sampling|>, nested <|content_invoke_tool_json|>,
        # and escaped quotes \") MUST NOT truncate or reset the invoke frame in stream or non-stream (#816 c2)!
        args_with_markers = dict(
            EXPECTED_5_ARGS,
            summary=(
                'literal <|end_message|> and <|message_model|> and '
                '<|content_model_end_sampling|> and <|content_invoke_tool_json|> '
                'with escaped \\"quotes\\" inside value'
            ),
        )
        raw_emb = (
            "<|message_model|>report_defect<|content_invoke_tool_json|>"
            + json.dumps({"name": "report_defect", "args": args_with_markers}, separators=(",", ":"))
            + "<|end_message|><|content_model_end_sampling|>"
        )
        ns_e = _replay_non_stream(raw_emb, [REPORT_DEFECT_TOOL])
        self.assertEqual(len(ns_e["tool_calls"]), 1)
        self.assertEqual(json.loads(ns_e["tool_calls"][0]["function"]["arguments"]), args_with_markers)
        self.assertIsNone(ns_e["content"])
        self.assertIsNone(ns_e["warning"])
        for chunk_size in (1, 2, 3, 5, 7, 11, 17):
            with self.subTest(quoted_markers_chunk_size=chunk_size):
                st_e = _replay_stream(raw_emb, [REPORT_DEFECT_TOOL], chunk_size=chunk_size)
                self.assertEqual(len(st_e["tool_calls"]), 1)
                self.assertEqual(json.loads(st_e["tool_calls"][0]["function"]["arguments"]), args_with_markers)
                self.assertEqual(_strip_call_ids(st_e["tool_calls"]), _strip_call_ids(ns_e["tool_calls"]))
                self.assertEqual(st_e["content"], ns_e["content"])
                self.assertEqual(st_e["warning"], ns_e["warning"])

    def test_valid_zero_arg_tool_passes_under_both_default_and_strict(self) -> None:
        for body in ('{"name":"get_status","args":{}}', '{"name":"get_status"}'):
            raw = f"<|message_model|>get_status<|content_invoke_tool_json|>{body}<|end_message|>"
            for strict in (False, True):
                with self.subTest(body=body, strict=strict):
                    ns = _replay_non_stream(raw, [ZERO_ARG_TOOL], strict_required=strict)
                    st = _replay_stream(raw, [ZERO_ARG_TOOL], chunk_size=2, strict_required=strict)
                    self.assertEqual(ns["finish_reason"], "tool_calls")
                    self.assertEqual(len(ns["tool_calls"]), 1)
                    self.assertEqual(ns["tool_calls"][0]["function"]["name"], "get_status")
                    self.assertEqual(json.loads(ns["tool_calls"][0]["function"]["arguments"]), {})
                    self.assertEqual(ns["missing_required_calls"], 0)
                    self.assertIsNone(ns["warning"])
                    self.assertEqual(_strip_call_ids(st["tool_calls"]), _strip_call_ids(ns["tool_calls"]))

    def test_static_zero_sleep_hygiene(self) -> None:
        src = Path(__file__).resolve()
        tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "sleep":
                self.fail(f"{src.name}: forbidden .sleep() call at line {node.lineno}")


class InklingStrictRequiredHttp816Tests(unittest.TestCase):
    """#816 c4: inert HTTP opt-in test for strict_tool_call_required, X-Arcane-Strict-Tool-Calls, and env var."""

    MARKERS = {mk: 900 + i for i, mk in enumerate(us.INKLING_MARKERS)}

    class _Engine:
        arch = "inkling2"
        eos_id = -1
        tokens: list[int] = []

        def generate_with_reason(
            self,
            prompt_ids,
            max_tokens,
            stop_ids,
            on_token,
            cancel_event=None,
            on_flush=None,
            on_prefill=None,
        ):
            for tid in self.tokens:
                on_token(tid)
                if on_flush is not None:
                    on_flush()
            return len(self.tokens), "stop"

    class _Tok:
        def __init__(self, pieces: list[bytes], markers: dict[str, int]):
            self.pieces = pieces
            self.markers = markers

        def encode(self, text: str, parse_special: bool = True, worker=None) -> list[int]:
            if parse_special and text in self.markers:
                return [self.markers[text]]
            return [1] * max(1, len(text) // 4)

        def piece_bytes(self, tid: int) -> bytes:
            for mk, mid in self.markers.items():
                if tid == mid:
                    return mk.encode()
            return self.pieces[tid]

    def _tokenize_raw(self, raw: str) -> tuple[list[int], list[bytes]]:
        pieces: list[bytes] = []
        tokens: list[int] = []
        idx = 0
        ordered_markers = sorted(self.MARKERS.keys(), key=len, reverse=True)
        while idx < len(raw):
            matched = None
            for mk in ordered_markers:
                if raw.startswith(mk, idx):
                    matched = mk
                    break
            if matched is not None:
                tokens.append(self.MARKERS[matched])
                idx += len(matched)
            else:
                nxt = len(raw)
                for mk in ordered_markers:
                    pos = raw.find(mk, idx)
                    if pos != -1 and pos < nxt:
                        nxt = pos
                chunk = raw[idx:nxt]
                # Split payload into small pieces to exercise incremental streaming reassembly too.
                for off in range(0, len(chunk), 7):
                    tokens.append(len(pieces))
                    pieces.append(chunk[off : off + 7].encode("utf-8"))
                idx = nxt
        return tokens, pieces

    def _serve_http(
        self,
        raw_output: str,
        tools: list[dict[str, Any]],
        *,
        body_extra: dict[str, Any] | None = None,
        headers_extra: dict[str, str] | None = None,
        env_extra: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        tokens, pieces = self._tokenize_raw(raw_output)
        eng = self._Engine()
        eng.tokens = tokens
        pool = us.ReplicaPool([us.ReplicaWorker(index=0, engine=eng, scheduler=None, card_spec="0")])
        handler = us.make_http_handler(
            pool,
            self._Tok(pieces, self.MARKERS),
            "mock",
            "ink-816",
            ["0"],
            0,
            tool_dialect="inkling2",
        )
        env_patch = {"ARCANE_STRICT_TOOL_CALL_REQUIRED": ""}
        if env_extra:
            env_patch.update(env_extra)
        with patch.dict(os.environ, env_patch, clear=False):
            with us.ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
                th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
                th.start()
                try:
                    results: list[tuple[int, dict[str, str], str]] = []
                    for stream in (False, True):
                        payload: dict[str, Any] = {
                            "model": "ink-816",
                            "messages": [{"role": "user", "content": "check"}],
                            "tools": tools,
                            "stream": stream,
                        }
                        if body_extra:
                            payload.update(body_extra)
                        hdrs = {"Content-Type": "application/json"}
                        if headers_extra:
                            hdrs.update(headers_extra)
                        conn = http.client.HTTPConnection(*httpd.server_address, timeout=5)
                        try:
                            conn.request("POST", "/v1/chat/completions", json.dumps(payload), hdrs)
                            resp = conn.getresponse()
                            body = resp.read().decode("utf-8")
                            self.assertEqual(resp.status, 200, body)
                            results.append((resp.status, dict(resp.getheaders()), body))
                        finally:
                            conn.close()
                finally:
                    httpd.shutdown()
                    th.join()

        ns_obj = json.loads(results[0][2])
        ns_choice = ns_obj["choices"][0]
        ns_res = {
            "tool_calls": ns_choice["message"].get("tool_calls") or [],
            "content": ns_choice["message"].get("content"),
            "finish_reason": ns_choice.get("finish_reason"),
            "headers": {k.lower(): v for k, v in results[0][1].items()},
        }

        frames = [
            json.loads(line[6:])
            for line in results[1][2].splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        content_parts: list[str] = []
        assembled: dict[int, dict[str, Any]] = {}
        finish_reason = None
        for fr in frames:
            ch = fr["choices"][0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc["index"]
                ent = assembled.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    ent["id"] = tc["id"]
                if tc.get("type"):
                    ent["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    ent["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    ent["function"]["arguments"] += fn["arguments"]
        st_calls = [assembled[i] for i in sorted(assembled)]
        st_prose = "".join(content_parts)
        st_res = {
            "tool_calls": st_calls,
            "content": None if st_calls and not st_prose.strip() else st_prose,
            "finish_reason": finish_reason,
            "headers": {k.lower(): v for k, v in results[1][1].items()},
        }
        return ns_res, st_res

    def test_http_opt_in_strict_required_controls_and_zero_arg_parity(self) -> None:
        raw_dual = (
            "<|message_model|>report_defect<|content_invoke_tool_json|>"
            '{"name":"report_defect","args":{}}<|end_message|>'
            "<|message_model|>report_defect<|content_invoke_tool_json|>"
            + json.dumps({"name": "report_defect", "args": EXPECTED_5_ARGS}, separators=(",", ":"))
            + "<|end_message|><|content_model_end_sampling|>"
        )

        # 1. Default (strict off): preserves both calls verbatim across non-streaming and streaming HTTP.
        ns_def, st_def = self._serve_http(raw_dual, [REPORT_DEFECT_TOOL])
        for mode, res in (("non_stream", ns_def), ("stream", st_def)):
            self.assertEqual(len(res["tool_calls"]), 2, mode)
            self.assertEqual(json.loads(res["tool_calls"][0]["function"]["arguments"]), {}, mode)
            self.assertEqual(json.loads(res["tool_calls"][1]["function"]["arguments"]), EXPECTED_5_ARGS, mode)
            self.assertEqual(res["finish_reason"], "tool_calls", mode)

        # 2. All 3 opt-in triggers (body flag, HTTP header, env var) reject empty call[0] and keep exact 5-arg call[1].
        for label, kw in (
            ("body_flag", {"body_extra": {"strict_tool_call_required": True}}),
            ("header_1", {"headers_extra": {"X-Arcane-Strict-Tool-Calls": "1"}}),
            ("header_true", {"headers_extra": {"X-Arcane-Strict-Tool-Calls": "true"}}),
            ("env_1", {"env_extra": {"ARCANE_STRICT_TOOL_CALL_REQUIRED": "1"}}),
        ):
            with self.subTest(strict_trigger=label):
                ns_s, st_s = self._serve_http(raw_dual, [REPORT_DEFECT_TOOL], **kw)
                for mode, res in (("non_stream", ns_s), ("stream", st_s)):
                    self.assertEqual(len(res["tool_calls"]), 1, f"{label}/{mode}")
                    self.assertEqual(json.loads(res["tool_calls"][0]["function"]["arguments"]), EXPECTED_5_ARGS, f"{label}/{mode}")
                    self.assertIn('{"name":"report_defect","args":{}}', res["content"] or "", f"{label}/{mode}")
                    self.assertEqual(res["finish_reason"], "tool_calls", f"{label}/{mode}")

        # 3. Valid zero-arg tool passes cleanly under strict HTTP opt-in (both non-stream and stream).
        raw_zero = '<|message_model|>get_status<|content_invoke_tool_json|>{"name":"get_status","args":{}}<|end_message|><|content_model_end_sampling|>'
        ns_z, st_z = self._serve_http(
            raw_zero,
            [ZERO_ARG_TOOL],
            body_extra={"strict_tool_call_required": True},
        )
        for mode, res in (("non_stream", ns_z), ("stream", st_z)):
            self.assertEqual(len(res["tool_calls"]), 1, mode)
            self.assertEqual(res["tool_calls"][0]["function"]["name"], "get_status", mode)
            self.assertEqual(json.loads(res["tool_calls"][0]["function"]["arguments"]), {}, mode)
            self.assertEqual(res["finish_reason"], "tool_calls", mode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
