"""Wave HF-1 tests: Gemma 4 tool_call & channel thought split, MiniCPM-o duplicate <function=>, and python3 -I voice bridge."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import universal_server as server


REPORT_DEFECT_OAI = [{
    "type": "function",
    "function": {
        "name": "report_defect",
        "description": "Report an active defect",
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
}]

REPORT_DEFECT_ANTH = [{
    "name": "report_defect",
    "description": "Report an active defect",
    "input_schema": REPORT_DEFECT_OAI[0]["function"]["parameters"],
}]

REPORT_DEFECT_RESPONSES = [{
    "type": "function",
    "name": "report_defect",
    "description": "Report an active defect",
    "parameters": REPORT_DEFECT_OAI[0]["function"]["parameters"],
}]

EXPECTED_5_ARGS = {
    "file_path": "arcane/src/runtime/kv_ring_03.cpp",
    "symbol": "evict_oldest_slot_32k",
    "error_code": "ERR-32K-7419-ORBIT",
    "severity": "P1",
    "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp",
}

# Verbatim TurinD8 2x B70 TP2 Gemma 4 live-silicon payload (5e49dea0).
GEMMA4_LIVE_TOOL_PAYLOAD = (
    "<|channel>thought\n<channel|>"
    '<|tool_call|>call:report_defect{error_code:<|"|>ERR-32K-7419-ORBIT<|"|>,'
    'file_path:<|"|>arcane/src/runtime/kv_ring_03.cpp<|"|>,'
    'severity:<|"|>P1<|"|>,'
    'summary:<|"|>active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp<|"|>,'
    'symbol:<|"|>evict_oldest_slot_32k<|"|>}<|tool_call|>'
)

# Verbatim TurinD8 1x B70 MiniCPM-o 5.5 live-silicon duplicate <function=> payload (396c53f6).
MINICPMO_LIVE_DUP_FUNCTION_PAYLOAD = (
    "<tool_call>\n"
    "<function=report_defect>\n"
    "<function=report_defect>\n"
    "<parameter=file_path>\n"
    "arcane/src/runtime/kv_ring_03.cpp\n"
    "</parameter>\n"
    "<parameter=symbol>\n"
    "evict_oldest_slot_32k\n"
    "</parameter>\n"
    "<parameter=error_code>\n"
    "ERR-32K-7419-ORBIT\n"
    "</parameter>\n"
    "<parameter=severity>\n"
    "P1\n"
    "</parameter>\n"
    "<parameter=summary>\n"
    "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)


class _MockEngine:
    eos_id = -1
    ctx = 16384
    slots = 1
    supports_sampling = False
    supports_wide_sampling = False
    supports_json_schema = False
    supports_prefix_ckpt = False
    supports_cancel = False

    def __init__(self, arch: str, pieces: tuple[bytes, ...], *, finish_reason: str = "stop") -> None:
        self.arch = arch
        self.pieces = pieces
        self.finish_reason = finish_reason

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
        if on_prefill is not None:
            on_prefill(0)
        for tid in range(len(self.pieces)):
            on_token(tid)
            if on_flush is not None:
                on_flush()
        return len(self.pieces), self.finish_reason


class _MockTokenizer:
    def __init__(self, pieces: tuple[bytes, ...]) -> None:
        self.pieces = pieces
        self.piece_json_bytes = [None] * len(pieces)

    def encode(self, text: str, parse_special: bool = True, worker: Any = None, **kwargs: Any) -> list[int]:
        return [10, 11, 12]

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid]


def _chunk_bytes(text: str, step: int = 7) -> tuple[bytes, ...]:
    raw = text.encode("utf-8")
    return tuple(raw[i:i + step] for i in range(0, len(raw), step))


def _start_server(
    arch: str,
    pieces: tuple[bytes, ...],
    *,
    tool_dialect: str,
    chat_template: str = "",
    model_name: str = "test-model",
) -> tuple[server._ThreadingHTTPServer, threading.Thread, int]:
    eng = _MockEngine(arch, pieces)
    tok = _MockTokenizer(pieces)
    pool = server.ReplicaPool([server.ReplicaWorker(0, "mock", eng, None)])
    handler = server.make_http_handler(
        pool, tok, "mock", model_name, ["mock"], 0,
        tool_dialect=tool_dialect, chat_template=chat_template,
    )
    httpd = server._ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread, port


def _post_json(port: int, path: str, body: dict[str, Any]) -> tuple[int, dict[str, str], dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, dict(resp.getheaders()), json.loads(raw)
    finally:
        conn.close()


def _post_sse(port: int, path: str, body: dict[str, Any]) -> tuple[int, list[tuple[str | None, Any]]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        events: list[tuple[str | None, Any]] = []
        ev_name: str | None = None
        for line in raw.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                payload = line[6:].strip()
                if payload == "[DONE]":
                    events.append((ev_name, "[DONE]"))
                else:
                    events.append((ev_name, json.loads(payload)))
                ev_name = None
        return resp.status, events
    finally:
        conn.close()


class TestGemma4ToolCallAndChannelParser(unittest.TestCase):
    def test_detect_tool_dialect_accepts_piped_gemma4_tag(self):
        self.assertEqual(server.detect_tool_dialect("<|tool_call|>call:fn{}<|tool_call|>"), "gemma4")
        self.assertEqual(server.detect_tool_dialect("<|tool_call>call:fn{}<tool_call|>"), "gemma4")

    def test_gemma4_tool_parser_all_tag_variants_1char_chunks(self):
        body = (
            'call:report_defect{error_code:<|"|>ERR-32K-7419-ORBIT<|"|>,'
            'file_path:<|"|>arcane/src/runtime/kv_ring_03.cpp<|"|>,'
            'severity:<|"|>P1<|"|>,'
            'summary:<|"|>active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp<|"|>,'
            'symbol:<|"|>evict_oldest_slot_32k<|"|>}'
        )
        variants = (
            ("<|tool_call|>", "<|tool_call|>"),
            ("<|tool_call>", "<tool_call|>"),
            ("<|tool_call|>", "<tool_call|>"),
            ("<|tool_call>", "<|tool_call|>"),
            ("<|call>", "<call|>"),
        )
        for opener, closer in variants:
            full = opener + body + closer
            for chunks in ([full], list(full), [full[:11], full[11:]]):
                parser = server.ToolCallParser("gemma4", "<|tool_call|>", REPORT_DEFECT_OAI)
                events = [ev for ch in chunks for ev in parser.feed(ch)]
                events.extend(parser.finish("stop"))
                calls = [c for ev in events for c in ev.get("tool_calls", [])]
                prose = "".join(ev.get("content", "") for ev in events)
                self.assertEqual(prose, "", (opener, closer))
                self.assertEqual(len(calls), 1, (opener, closer))
                self.assertEqual(calls[0]["function"]["name"], "report_defect")
                self.assertEqual(json.loads(calls[0]["function"]["arguments"]), EXPECTED_5_ARGS)
                self.assertEqual(parser.rejected, 0)

    def test_gemma4_channel_splitter_empty_nonempty_and_suppressed(self):
        cases = (
            ("<|channel>thought\n<channel|>391", False, "", "391"),
            ("<|channel>thought\r\n  \n<channel|>KV cache reuse.", False, "", "KV cache reuse."),
            ("<|channel>thought<channel|>391", False, "", "391"),
            ("<|channel>thought\n17 * 23 = 391.\n<channel|>391", False, "17 * 23 = 391.\n", "391"),
            ("<|channel>thought\n17 * 23 = 391.\n<channel|>391", True, "", "391"),
            ("Plain answer without channels.", False, "", "Plain answer without channels."),
        )
        for text, suppress, want_rc, want_txt in cases:
            for chunks in ([text], list(text), [text[:10], text[10:]]):
                sp = server.Gemma4StreamSplitter(suppress_thinking=suppress)
                rc_all, txt_all = [], []
                for ch in chunks:
                    r, t = sp.push(ch)
                    rc_all.append(r)
                    txt_all.append(t)
                r, t = sp.flush()
                rc_all.append(r)
                txt_all.append(t)
                got_rc, got_txt = "".join(rc_all), "".join(txt_all)
                self.assertEqual((got_rc, got_txt), (want_rc, want_txt), (text, suppress, chunks[:3]))
                self.assertNotIn("<|channel>", got_txt)
                self.assertNotIn("<channel|>", got_txt)

    def test_gemma4_live_tool_call_across_all_3_apis_stream_and_nonstream(self):
        pieces = _chunk_bytes(GEMMA4_LIVE_TOOL_PAYLOAD, step=5)
        httpd, _, port = _start_server(
            "gemma4", pieces, tool_dialect="gemma4",
            chat_template="<|tool_call|>", model_name="gemma-4-26b-a4b-it",
        )
        try:
            # 1) Anthropic /v1/messages (non-stream)
            status, _, data = _post_json(port, "/v1/messages", {
                "model": "gemma-4-26b-a4b-it",
                "max_tokens": 256,
                "tools": REPORT_DEFECT_ANTH,
                "messages": [{"role": "user", "content": "Report the defect."}],
            })
            self.assertEqual(status, 200)
            self.assertEqual(data["stop_reason"], "tool_use")
            self.assertEqual([b["type"] for b in data["content"]], ["tool_use"])
            self.assertEqual(data["content"][0]["name"], "report_defect")
            self.assertEqual(data["content"][0]["input"], EXPECTED_5_ARGS)

            # 2) Anthropic /v1/messages (stream)
            status, evs = _post_sse(port, "/v1/messages", {
                "model": "gemma-4-26b-a4b-it",
                "max_tokens": 256,
                "stream": True,
                "tools": REPORT_DEFECT_ANTH,
                "messages": [{"role": "user", "content": "Report the defect."}],
            })
            self.assertEqual(status, 200)
            starts = [d["content_block"] for name, d in evs if name == "content_block_start"]
            self.assertEqual([b["type"] for b in starts], ["tool_use"])
            self.assertEqual(starts[0]["name"], "report_defect")
            arg_json = "".join(
                d["delta"]["partial_json"]
                for name, d in evs
                if name == "content_block_delta" and d["delta"].get("type") == "input_json_delta"
            )
            self.assertEqual(json.loads(arg_json), EXPECTED_5_ARGS)

            # 3) Codex /v1/responses (non-stream)
            status, _, data = _post_json(port, "/v1/responses", {
                "model": "gemma-4-26b-a4b-it",
                "tools": REPORT_DEFECT_RESPONSES,
                "input": "Report the defect.",
            })
            self.assertEqual(status, 200)
            self.assertEqual([it["type"] for it in data["output"]], ["function_call"])
            fc = data["output"][0]
            self.assertTrue(fc["id"].startswith("fc_"))
            self.assertTrue(fc["call_id"].startswith("call_"))
            self.assertEqual(fc["name"], "report_defect")
            self.assertEqual(json.loads(fc["arguments"]), EXPECTED_5_ARGS)

            # 4) Codex /v1/responses (stream SSE)
            status, evs = _post_sse(port, "/v1/responses", {
                "model": "gemma-4-26b-a4b-it",
                "stream": True,
                "tools": REPORT_DEFECT_RESPONSES,
                "input": "Report the defect.",
            })
            self.assertEqual(status, 200)
            done_args = [d for name, d in evs if name == "response.function_call_arguments.done"]
            self.assertEqual(len(done_args), 1)
            self.assertEqual(json.loads(done_args[0]["arguments"]), EXPECTED_5_ARGS)

            # 5) OpenAI /v1/chat/completions (non-stream)
            status, _, data = _post_json(port, "/v1/chat/completions", {
                "model": "gemma-4-26b-a4b-it",
                "tools": REPORT_DEFECT_OAI,
                "messages": [{"role": "user", "content": "Report the defect."}],
            })
            self.assertEqual(status, 200)
            choice = data["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertIsNone(choice["message"]["content"])
            self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "report_defect")
            self.assertEqual(
                json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]),
                EXPECTED_5_ARGS,
            )

            # 6) OpenAI /v1/chat/completions (stream)
            status, evs = _post_sse(port, "/v1/chat/completions", {
                "model": "gemma-4-26b-a4b-it",
                "stream": True,
                "tools": REPORT_DEFECT_OAI,
                "messages": [{"role": "user", "content": "Report the defect."}],
            })
            self.assertEqual(status, 200)
            tcs = [
                tc
                for _, d in evs
                if isinstance(d, dict) and d.get("choices")
                for tc in (d["choices"][0].get("delta") or {}).get("tool_calls") or []
            ]
            self.assertEqual(len(tcs), 1)
            self.assertEqual(tcs[0]["function"]["name"], "report_defect")
            self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), EXPECTED_5_ARGS)
            finish_reasons = [
                d["choices"][0].get("finish_reason")
                for _, d in evs
                if isinstance(d, dict) and d.get("choices") and d["choices"][0].get("finish_reason")
            ]
            self.assertEqual(finish_reasons, ["tool_calls"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_gemma4_channel_thought_empty_and_nonempty_http_apis(self):
        # Empty thought header -> zero leaked tags, zero thinking/reasoning blocks
        empty_pieces = _chunk_bytes("<|channel>thought\n<channel|>KV cache reuse works.", step=4)
        httpd, _, port = _start_server("gemma4", empty_pieces, tool_dialect="gemma4")
        try:
            st, _, d = _post_json(port, "/v1/messages", {
                "model": "gemma-4",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Explain KV cache."}],
            })
            self.assertEqual(st, 200)
            self.assertEqual([b["type"] for b in d["content"]], ["text"])
            self.assertEqual(d["content"][0]["text"], "KV cache reuse works.")

            st, _, d = _post_json(port, "/v1/responses", {
                "model": "gemma-4",
                "input": "Explain KV cache.",
            })
            self.assertEqual(st, 200)
            self.assertEqual([it["type"] for it in d["output"]], ["message"])
            self.assertEqual(d["output"][0]["content"][0]["text"], "KV cache reuse works.")
            self.assertEqual(d["usage"]["output_tokens_details"]["reasoning_tokens"], 0)
        finally:
            httpd.shutdown()
            httpd.server_close()

        # Non-empty thought channel -> splits cleanly when enabled, suppresses when disabled
        think_pieces = (
            b"<|channel>", b"thought\n", b"17 * 23 ", b"= 391.\n", b"<channel|>", b"391",
        )
        httpd, _, port = _start_server("gemma4", think_pieces, tool_dialect="gemma4")
        try:
            st, _, d = _post_json(port, "/v1/messages", {
                "model": "gemma-4",
                "max_tokens": 64,
                "thinking": {"type": "enabled", "budget_tokens": 128},
                "messages": [{"role": "user", "content": "17*23?"}],
            })
            self.assertEqual(st, 200)
            self.assertEqual([b["type"] for b in d["content"]], ["thinking", "text"])
            self.assertEqual(d["content"][0]["thinking"], "17 * 23 = 391.\n")
            self.assertEqual(d["content"][1]["text"], "391")

            st, _, d = _post_json(port, "/v1/messages", {
                "model": "gemma-4",
                "max_tokens": 64,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "17*23?"}],
            })
            self.assertEqual(st, 200)
            self.assertEqual([b["type"] for b in d["content"]], ["text"])
            self.assertEqual(d["content"][0]["text"], "391")

            st, _, d = _post_json(port, "/v1/responses", {
                "model": "gemma-4",
                "reasoning": {"effort": "medium"},
                "input": "17*23?",
            })
            self.assertEqual(st, 200)
            self.assertEqual([it["type"] for it in d["output"]], ["reasoning", "message"])
            self.assertGreater(d["usage"]["output_tokens_details"]["reasoning_tokens"], 0)
            self.assertEqual(d["output"][1]["content"][0]["text"], "391")

            st, _, d = _post_json(port, "/v1/responses", {
                "model": "gemma-4",
                "reasoning": {"effort": "none"},
                "input": "17*23?",
            })
            self.assertEqual(st, 200)
            self.assertEqual([it["type"] for it in d["output"]], ["message"])
            self.assertEqual(d["usage"]["output_tokens_details"]["reasoning_tokens"], 0)
            self.assertEqual(d["output"][0]["content"][0]["text"], "391")
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestMiniCpmODuplicateFunctionHeader(unittest.TestCase):
    def test_duplicate_identical_function_header_parses_1char_and_mismatched_fails_closed(self):
        compact_t3 = MINICPMO_LIVE_DUP_FUNCTION_PAYLOAD.replace("<tool_call>\n", "<tool_call>", 1)
        for text in (MINICPMO_LIVE_DUP_FUNCTION_PAYLOAD, compact_t3):
            for chunks in ([text], list(text), [text[:25], text[25:]]):
                parser = server.ToolCallParser("chatml_qwen", "<tool_call>", REPORT_DEFECT_OAI)
                events = [ev for ch in chunks for ev in parser.feed(ch)]
                events.extend(parser.finish("stop"))
                calls = [c for ev in events for c in ev.get("tool_calls", [])]
                prose = "".join(ev.get("content", "") for ev in events)
                self.assertEqual(prose, "")
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["function"]["name"], "report_defect")
                self.assertEqual(json.loads(calls[0]["function"]["arguments"]), EXPECTED_5_ARGS)
                self.assertEqual(parser.rejected, 0)

        # Negative fail-closed check: mismatched function names must NOT merge!
        mismatched = (
            "<tool_call>\n<function=report_defect>\n<function=other_tool>\n"
            "<parameter=file_path>a.cpp</parameter>\n</function>\n</tool_call>"
        )
        parser = server.ToolCallParser("chatml_qwen", "<tool_call>", REPORT_DEFECT_OAI)
        events = parser.feed(mismatched) + parser.finish("stop")
        calls = [c for ev in events for c in ev.get("tool_calls", [])]
        self.assertEqual(calls, [])
        self.assertEqual(parser.rejected, 1)

    def test_minicpmo_duplicate_function_http_all_3_apis(self):
        pieces = _chunk_bytes(MINICPMO_LIVE_DUP_FUNCTION_PAYLOAD, step=6)
        httpd, _, port = _start_server(
            "qwen35moe", pieces, tool_dialect="chatml_qwen",
            chat_template="<|im_start|><tool_call>", model_name="minicpm-o-5.5",
        )
        try:
            # Anthropic non-stream + stream
            st, _, d = _post_json(port, "/v1/messages", {
                "model": "minicpm-o-5.5",
                "max_tokens": 256,
                "thinking": {"type": "disabled"},
                "tools": REPORT_DEFECT_ANTH,
                "messages": [{"role": "user", "content": "Report defect."}],
            })
            self.assertEqual(st, 200)
            self.assertEqual(d["stop_reason"], "tool_use")
            self.assertEqual(d["content"][0]["name"], "report_defect")
            self.assertEqual(d["content"][0]["input"], EXPECTED_5_ARGS)

            st, evs = _post_sse(port, "/v1/messages", {
                "model": "minicpm-o-5.5",
                "max_tokens": 256,
                "stream": True,
                "thinking": {"type": "disabled"},
                "tools": REPORT_DEFECT_ANTH,
                "messages": [{"role": "user", "content": "Report defect."}],
            })
            self.assertEqual(st, 200)
            arg_json = "".join(
                d["delta"]["partial_json"]
                for name, d in evs
                if name == "content_block_delta" and d["delta"].get("type") == "input_json_delta"
            )
            self.assertEqual(json.loads(arg_json), EXPECTED_5_ARGS)

            # Codex /v1/responses non-stream + stream
            st, _, d = _post_json(port, "/v1/responses", {
                "model": "minicpm-o-5.5",
                "reasoning": {"effort": "none"},
                "tools": REPORT_DEFECT_RESPONSES,
                "input": "Report defect.",
            })
            self.assertEqual(st, 200)
            self.assertEqual([it["type"] for it in d["output"]], ["function_call"])
            self.assertEqual(json.loads(d["output"][0]["arguments"]), EXPECTED_5_ARGS)

            st, evs = _post_sse(port, "/v1/responses", {
                "model": "minicpm-o-5.5",
                "stream": True,
                "reasoning": {"effort": "none"},
                "tools": REPORT_DEFECT_RESPONSES,
                "input": "Report defect.",
            })
            self.assertEqual(st, 200)
            done_args = [d for name, d in evs if name == "response.function_call_arguments.done"]
            self.assertEqual(len(done_args), 1)
            self.assertEqual(json.loads(done_args[0]["arguments"]), EXPECTED_5_ARGS)

            # OpenAI /v1/chat/completions non-stream
            st, _, d = _post_json(port, "/v1/chat/completions", {
                "model": "minicpm-o-5.5",
                "chat_template_kwargs": {"enable_thinking": False},
                "tools": REPORT_DEFECT_OAI,
                "messages": [{"role": "user", "content": "Report defect."}],
            })
            self.assertEqual(st, 200)
            self.assertEqual(d["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(
                json.loads(d["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]),
                EXPECTED_5_ARGS,
            )
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestIsolatedModeVoiceBridge(unittest.TestCase):
    def test_python_isolated_mode_imports_voice_bridge_and_realtime_not_501(self):
        script = f"""
import http.client, importlib.util, json, sys, threading
from pathlib import Path

serve_path = Path({str(HERE / "universal_server.py")!r})
serve_dir = str(serve_path.resolve().parent)
# Verify we truly start without arcane/serve on sys.path (isolated -I behavior).
assert serve_dir not in sys.path, f"unexpected serve_dir on sys.path under -I: {{sys.path}}"

spec = importlib.util.spec_from_file_location("__main_probe__", serve_path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

# 1) make_http_handler without --voice-server: /v1/realtime calls _ensure_voice_bridge()
#    BEFORE _voice_bridge() has ever run, and must NOT fail with HTTP 501 under python -I.
class Eng:
    arch = "qwen35moe"
    eos_id = -1
    ctx = 8192
    slots = 1
    supports_sampling = False
    supports_wide_sampling = False
    supports_json_schema = False
    supports_prefix_ckpt = False
    supports_cancel = False
    vision = "mock-vision.gguf"
    audio = "mock-audio.gguf"
    tts = "mock-tts.gguf"
    token2wav = "mock-token2wav.gguf"

class Tok:
    piece_json_bytes = []
    def encode(self, text, **kw): return [1]
    def piece_bytes(self, tid): return b""

pool = mod.ReplicaPool([mod.ReplicaWorker(0, "mock", Eng(), None)])
handler = mod.make_http_handler(pool, Tok(), "mock", "minicpm-o-5.5", ["mock"], 0)
assert serve_dir not in sys.path, "serve_dir should not be needed until _ensure_voice_bridge runs"
httpd = mod._ThreadingHTTPServer(("127.0.0.1", 0), handler)
port = httpd.server_address[1]
t = threading.Thread(target=httpd.serve_forever, daemon=True)
t.start()
try:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    # Non-WebSocket GET to /v1/realtime reaches ws_stdlib upgrade check (400/426), NOT 501!
    conn.request("GET", "/v1/realtime")
    resp = conn.getresponse()
    body = resp.read().decode("utf-8", "replace")
    assert resp.status != 501, f"got HTTP 501 under python -I: {{body}}"
    assert serve_dir in sys.path, "_ensure_voice_bridge did not add serve_dir to sys.path"
    # 2) Direct _voice_bridge() call also returns real ws_stdlib & realtime_bridge modules
    ws, bridge = mod._voice_bridge()
    assert hasattr(ws, "ws_upgrade") and hasattr(bridge, "serve_realtime")
    print(json.dumps({{"status": resp.status, "ok": True}}))
finally:
    httpd.shutdown()
    httpd.server_close()
"""
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(data["ok"])
        self.assertNotEqual(data["status"], 501)


if __name__ == "__main__":
    unittest.main()
