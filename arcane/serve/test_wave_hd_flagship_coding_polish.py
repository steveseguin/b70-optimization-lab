"""Wave HD tests: Muse dflash depth<=15, Muse/Inkling thinking=disabled, Inkling tool leak, Responses reasoning_tokens."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from typing import Any
from unittest.mock import patch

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

EXPECTED_5_ARGS = {
    "file_path": "arcane/src/runtime/kv_ring_03.cpp",
    "symbol": "evict_oldest_slot_32k",
    "error_code": "ERR-32K-7419-ORBIT",
    "severity": "P1",
    "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp",
}


class _MockArchEngine:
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


class _MockArchTokenizer:
    def __init__(self, pieces: tuple[bytes, ...]) -> None:
        self.pieces = pieces
        self.piece_json_bytes = [None] * len(pieces)

    def encode(self, text: str, parse_special: bool = True, worker: Any = None, **kwargs: Any) -> list[int]:
        return [10, 11, 12]

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid]


def _parse_sse(raw: str) -> list[tuple[str | None, dict[str, Any]]]:
    out: list[tuple[str | None, dict[str, Any]]] = []
    ev: str | None = None
    for line in raw.splitlines():
        if line.startswith("event: "):
            ev = line[7:].strip()
        elif line.startswith("data: "):
            body = line[6:].strip()
            if body == "[DONE]":
                continue
            out.append((ev, json.loads(body)))
            ev = None
    return out


class _MockHttpServer:
    def __init__(self, arch: str, dialect: str, pieces: tuple[bytes, ...], *, finish_reason: str = "stop") -> None:
        self.eng = _MockArchEngine(arch, pieces, finish_reason=finish_reason)
        self.tok = _MockArchTokenizer(pieces)
        self.pool = server.ReplicaPool([
            server.ReplicaWorker(index=0, engine=self.eng, scheduler=None, card_spec="0")
        ])
        self.handler = server.make_http_handler(
            self.pool, self.tok, "mock", f"{arch}-test", ["0"], 0,
            chat_template="", tool_dialect=dialect,
        )
        self.httpd: Any = None
        self.thread: threading.Thread | None = None

    def __enter__(self) -> "_MockHttpServer":
        self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.thread.join()
        self.httpd.server_close()

    def post(self, path: str, body: dict[str, Any]) -> tuple[int, str]:
        conn = http.client.HTTPConnection(*self.httpd.server_address, timeout=5)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")
        finally:
            conn.close()


class Fix1MuseDflashDepthTests(unittest.TestCase):
    def test_muse_dflash_spec_default_15_and_bounds_up_to_15(self):
        # Omitting --dflash-spec with Muse --draft: bin/arcane defaults bal_m16_q4k to mtp=15.
        for depth in (1, 7, 15):
            with self.subTest(omitted_depth=depth):
                w = SimpleNamespace(
                    arch="muse-glimmer",
                    observed_tp=1,
                    requested_tp=1,
                    vision="",
                    capabilities={},
                    draft="/m/dflash-muse.gguf",
                    observed_spec_kind="dflash2",
                    observed_spec_depth=depth,
                    dflash_spec=depth,  # populated from @@READY mtp= when --dflash-spec omitted
                )
                server.EngineWorker._require_muse_support(w)

        # Reject out-of-range (0, 16, 17: 16 verifier rows include the anchor), wrong spec_kind, and explicit mismatch.
        for bad_kind, bad_obs, bad_req in (
            ("dflash2", 0, 0),
            ("dflash2", 16, 16),
            ("dflash2", 17, 17),
            ("none", 15, 15),
            ("dflash2", 15, 7),
        ):
            with self.subTest(bad=(bad_kind, bad_obs, bad_req)):
                w = SimpleNamespace(
                    arch="muse-glimmer",
                    observed_tp=1,
                    requested_tp=1,
                    vision="",
                    capabilities={},
                    draft="/m/dflash-muse.gguf",
                    observed_spec_kind=bad_kind,
                    observed_spec_depth=bad_obs,
                    dflash_spec=bad_req,
                )
                with self.assertRaisesRegex(RuntimeError, "Muse DFlash-2"):
                    server.EngineWorker._require_muse_support(w)

    def test_validate_muse_args_accepts_up_to_15_and_engine_ready_omitted_spec(self):
        server.validate_muse_args(["0"], 1, "", 0, False, "/m/dflash.gguf", 15)
        for bad in (0, 16, 17):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                server.validate_muse_args(["0"], 1, "", 0, False, "/m/dflash.gguf", bad)

        ready = (b"@@READY arch=muse-glimmer ctx=32768 kv=q8_0 vocab=200000 eos=1 tp=1 slots=1 "
                 b"mtp=15 mtp_adaptive=0 tok=1 spec=dflash2 wide_mtp=0 mode=balanced\n")
        with (patch.object(server, "gguf_architecture", return_value="muse-glimmer"),
              patch.object(server.subprocess, "Popen"),
              patch.object(server.EngineWorker, "_readline_bytes", side_effect=[b"@@CAP g2=1\n", ready])):
            worker = server.EngineWorker(
                "/bin/arcane", None, 0, "0", "/m/muse.gguf", 32768, "q8_0",
                draft="/m/dflash-muse.gguf", dflash_spec=None,
            )
        self.assertEqual((worker.observed_spec_kind, worker.observed_spec_depth, worker.dflash_spec),
                         ("dflash2", 15, 15))


class Fix2ThinkingDisabledMuseAndInklingTests(unittest.TestCase):
    def test_muse_thinking_disabled_suppressed_across_all_three_apis(self):
        muse_plain = (
            b" to=self<|message|>Internal Muse reasoning plan<|eom|>",
            b"<|start|>assistant to=user<|message|>KV cache reuse avoids recomputation.<|eot|>",
        )
        with _MockHttpServer("muse-glimmer", "muse_atem", muse_plain) as srv:
            # 1) Anthropic /v1/messages thinking=disabled -> 0 thinking blocks
            for stream in (False, True):
                st, raw = srv.post("/v1/messages", {
                    "model": "muse-glimmer-test",
                    "max_tokens": 128,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "Explain KV cache."}],
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                if not stream:
                    body = json.loads(raw)
                    self.assertEqual([b["type"] for b in body["content"]], ["text"])
                    self.assertIn("KV cache reuse", body["content"][0]["text"])
                else:
                    evs = _parse_sse(raw)
                    types = [d["content_block"]["type"] for n, d in evs if n == "content_block_start"]
                    self.assertEqual(types, ["text"])

            # 2) Anthropic /v1/messages thinking=enabled -> keeps thinking block!
            st, raw = srv.post("/v1/messages", {
                "model": "muse-glimmer-test",
                "max_tokens": 128,
                "thinking": {"type": "enabled", "budget_tokens": 256},
                "messages": [{"role": "user", "content": "Explain KV cache."}],
                "stream": False,
            })
            self.assertEqual(st, 200, raw)
            self.assertEqual([b["type"] for b in json.loads(raw)["content"]], ["thinking", "text"])

            # 3) Codex /v1/responses reasoning.effort=none -> ['message'], reasoning_tokens=0
            for stream in (False, True):
                st, raw = srv.post("/v1/responses", {
                    "model": "muse-glimmer-test",
                    "input": "Explain KV cache.",
                    "reasoning": {"effort": "none"},
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                final = _parse_sse(raw)[-1][1]["response"] if stream else json.loads(raw)
                self.assertEqual([it["type"] for it in final["output"]], ["message"])
                self.assertEqual(final["usage"]["output_tokens_details"]["reasoning_tokens"], 0)

            # 4) Codex /v1/responses reasoning.effort=high -> ['reasoning', 'message'], reasoning_tokens>0
            for stream in (False, True):
                st, raw = srv.post("/v1/responses", {
                    "model": "muse-glimmer-test",
                    "input": "Explain KV cache.",
                    "reasoning": {"effort": "high"},
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                final = _parse_sse(raw)[-1][1]["response"] if stream else json.loads(raw)
                self.assertEqual([it["type"] for it in final["output"]], ["reasoning", "message"])
                self.assertGreater(final["usage"]["output_tokens_details"]["reasoning_tokens"], 0)

            # 5) OpenAI /v1/chat/completions enable_thinking=False -> no reasoning_content
            st, raw = srv.post("/v1/chat/completions", {
                "model": "muse-glimmer-test",
                "enable_thinking": False,
                "messages": [{"role": "user", "content": "Explain KV cache."}],
            })
            self.assertEqual(st, 200, raw)
            msg = json.loads(raw)["choices"][0]["message"]
            self.assertNotIn("reasoning_content", msg)
            self.assertIn("KV cache reuse", msg["content"])

        # Muse tool_use with thinking=disabled -> spotless ['tool_use'] (zero thinking block!)
        muse_tool = (
            b" to=self<|message|>Plan tool call<|eom|>",
            b'<|start|>assistant to=report_defect<|message|><atem:function_calls>\n'
            b'<atem:invoke name="report_defect">\n'
            b'<atem:parameter name="file_path">arcane/src/runtime/kv_ring_03.cpp</atem:parameter>\n'
            b'<atem:parameter name="symbol">evict_oldest_slot_32k</atem:parameter>\n'
            b'<atem:parameter name="error_code">ERR-32K-7419-ORBIT</atem:parameter>\n'
            b'<atem:parameter name="severity">P1</atem:parameter>\n'
            b'<atem:parameter name="summary">active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp</atem:parameter>\n'
            b'</atem:invoke>\n</atem:function_calls><|eot|>',
        )
        with _MockHttpServer("muse-glimmer", "muse_atem", muse_tool) as srv:
            for stream in (False, True):
                st, raw = srv.post("/v1/messages", {
                    "model": "muse-glimmer-test",
                    "max_tokens": 256,
                    "thinking": {"type": "disabled"},
                    "tools": REPORT_DEFECT_ANTH,
                    "tool_choice": {"type": "auto"},
                    "messages": [{"role": "user", "content": "Report defect."}],
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                if not stream:
                    body = json.loads(raw)
                    self.assertEqual([b["type"] for b in body["content"]], ["tool_use"])
                    self.assertEqual(body["content"][0]["input"], EXPECTED_5_ARGS)
                else:
                    evs = _parse_sse(raw)
                    types = [d["content_block"]["type"] for n, d in evs if n == "content_block_start"]
                    self.assertEqual(types, ["tool_use"])

    def test_inkling_thinking_disabled_suppressed_across_all_three_apis(self):
        ink_plain = (
            b"<|message_model|><|content_thinking|>Hidden Inkling chain<|end_message|>",
            b"<|message_model|><|content_text|>KV cache reuse stores tensors.<|end_message|><|content_model_end_sampling|>",
        )
        with _MockHttpServer("inkling2", "inkling2", ink_plain) as srv:
            for stream in (False, True):
                st, raw = srv.post("/v1/messages", {
                    "model": "inkling2-test",
                    "max_tokens": 128,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": "Explain KV cache."}],
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                if not stream:
                    body = json.loads(raw)
                    self.assertEqual([b["type"] for b in body["content"]], ["text"])
                    self.assertEqual(body["content"][0]["text"], "KV cache reuse stores tensors.")
                else:
                    evs = _parse_sse(raw)
                    types = [d["content_block"]["type"] for n, d in evs if n == "content_block_start"]
                    self.assertEqual(types, ["text"])

            # thinking=enabled still emits thinking block
            st, raw = srv.post("/v1/messages", {
                "model": "inkling2-test",
                "max_tokens": 128,
                "thinking": {"type": "enabled"},
                "messages": [{"role": "user", "content": "Explain KV cache."}],
            })
            self.assertEqual(st, 200, raw)
            self.assertEqual([b["type"] for b in json.loads(raw)["content"]], ["thinking", "text"])

            # /v1/responses effort=none -> ['message'], reasoning_tokens=0
            for stream in (False, True):
                st, raw = srv.post("/v1/responses", {
                    "model": "inkling2-test",
                    "input": "Explain KV cache.",
                    "reasoning": {"effort": "none"},
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                final = _parse_sse(raw)[-1][1]["response"] if stream else json.loads(raw)
                self.assertEqual([it["type"] for it in final["output"]], ["message"])
                self.assertEqual(final["usage"]["output_tokens_details"]["reasoning_tokens"], 0)

        # Inkling tool_use with thinking=disabled -> spotless ['tool_use']
        ink_tool = (
            b"<|message_model|><|content_thinking|>Think about tool<|end_message|>",
            b"<|message_model|>report_defect<|content_invoke_tool_json|>"
            + json.dumps({"name": "report_defect", "args": EXPECTED_5_ARGS}, separators=(",", ":")).encode()
            + b"<|end_message|><|content_model_end_sampling|>",
        )
        with _MockHttpServer("inkling2", "inkling2", ink_tool) as srv:
            for stream in (False, True):
                st, raw = srv.post("/v1/messages", {
                    "model": "inkling2-test",
                    "max_tokens": 256,
                    "thinking": {"type": "disabled"},
                    "tools": REPORT_DEFECT_ANTH,
                    "tool_choice": {"type": "auto"},
                    "messages": [{"role": "user", "content": "Report defect."}],
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                if not stream:
                    body = json.loads(raw)
                    self.assertEqual([b["type"] for b in body["content"]], ["tool_use"])
                    self.assertEqual(body["content"][0]["input"], EXPECTED_5_ARGS)
                else:
                    evs = _parse_sse(raw)
                    types = [d["content_block"]["type"] for n, d in evs if n == "content_block_start"]
                    self.assertEqual(types, ["tool_use"])


class Fix3InklingToolContentLeakTests(unittest.TestCase):
    def test_inkling_trailing_placeholder_and_unclosed_invoke_never_leak_markers(self):
        # Reproduce 97e6c80b T3: valid 5-arg call + trailing malformed placeholder with literal {...}.
        valid_json = json.dumps({"name": "report_defect", "args": EXPECTED_5_ARGS}, separators=(",", ":")).encode()
        pieces_with_trailing = (
            b"<|message_model|>report_defect<|content_invoke_tool_json|>",
            valid_json,
            b"<|end_message|>",
            b'<|message_model|>report_defect<|content_invoke_tool_json|>{"name":"report_defect","args":{...}}<|end_message|>',
            b"<|content_model_end_sampling|>",
        )
        with _MockHttpServer("inkling2", "inkling2", pieces_with_trailing) as srv:
            for stream in (False, True):
                st, raw = srv.post("/v1/chat/completions", {
                    "model": "inkling2-test",
                    "tools": REPORT_DEFECT_OAI,
                    "tool_choice": "auto",
                    "messages": [{"role": "user", "content": "Report defect."}],
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                if not stream:
                    msg = json.loads(raw)["choices"][0]["message"]
                    self.assertIsNone(msg["content"])
                    self.assertEqual(len(msg["tool_calls"]), 1)
                    self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), EXPECTED_5_ARGS)
                else:
                    evs = _parse_sse(raw)
                    content_out = "".join(d["choices"][0]["delta"].get("content", "") for _, d in evs)
                    self.assertEqual(content_out, "")
                    self.assertNotIn("<|content_invoke_tool_json|>", content_out)
                    self.assertNotIn("<|end_message|>", content_out)
                    tool_args = "".join(
                        tc["function"]["arguments"]
                        for _, d in evs
                        for tc in d["choices"][0]["delta"].get("tool_calls", [])
                    )
                    self.assertEqual(json.loads(tool_args), EXPECTED_5_ARGS)

        # Unclosed valid invoke ending directly at natural stop (no <|end_message|>) decodes cleanly!
        pieces_unclosed_valid = (
            b"<|message_model|>report_defect<|content_invoke_tool_json|>",
            valid_json,
        )
        with _MockHttpServer("inkling2", "inkling2", pieces_unclosed_valid) as srv:
            for stream in (False, True):
                st, raw = srv.post("/v1/chat/completions", {
                    "model": "inkling2-test",
                    "tools": REPORT_DEFECT_OAI,
                    "tool_choice": "auto",
                    "messages": [{"role": "user", "content": "Report defect."}],
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                if not stream:
                    msg = json.loads(raw)["choices"][0]["message"]
                    self.assertIsNone(msg["content"])
                    self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), EXPECTED_5_ARGS)
                else:
                    evs = _parse_sse(raw)
                    content_out = "".join(d["choices"][0]["delta"].get("content", "") for _, d in evs)
                    self.assertEqual(content_out, "")

        # Standalone malformed invoke preserves raw JSON text diagnostic WITHOUT control markers!
        pieces_bad_only = (
            b'<|message_model|>report_defect<|content_invoke_tool_json|>{"name":"report_defect","args":{...}}<|end_message|>',
        )
        with _MockHttpServer("inkling2", "inkling2", pieces_bad_only) as srv:
            st, raw = srv.post("/v1/chat/completions", {
                "model": "inkling2-test",
                "tools": REPORT_DEFECT_OAI,
                "tool_choice": "auto",
                "messages": [{"role": "user", "content": "Report defect."}],
                "stream": False,
            })
            self.assertEqual(st, 200, raw)
            msg = json.loads(raw)["choices"][0]["message"]
            self.assertIn('{"name":"report_defect","args":{...}}', msg["content"])
            self.assertNotIn("<|content_invoke_tool_json|>", msg["content"])
            self.assertNotIn("<|end_message|>", msg["content"])


class Fix4ResponsesReasoningTokensTests(unittest.TestCase):
    def test_qwen4_responses_reasoning_tokens_exact_stream_and_nonstream(self):
        pieces = (b"Step 1: 17*23", b" = 391", b"</think>\n", b"391")
        with _MockHttpServer("qwen4exp", "chatml_qwen", pieces) as srv:
            results = {}
            for stream in (False, True):
                st, raw = srv.post("/v1/responses", {
                    "model": "qwen4exp-test",
                    "input": "What is 17 * 23?",
                    "reasoning": {"effort": "medium"},
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                final = _parse_sse(raw)[-1][1]["response"] if stream else json.loads(raw)
                self.assertEqual([it["type"] for it in final["output"]], ["reasoning", "message"])
                self.assertEqual(final["usage"]["output_tokens"], 4)
                rtoks = final["usage"]["output_tokens_details"]["reasoning_tokens"]
                self.assertEqual(rtoks, 3)  # 2 reasoning pieces + </think>\n boundary token; '391' is answer
                results[stream] = rtoks
            self.assertEqual(results[False], results[True])

        # effort=none -> reasoning_tokens == 0
        with _MockHttpServer("qwen4exp", "chatml_qwen", (b"391",)) as srv:
            for stream in (False, True):
                st, raw = srv.post("/v1/responses", {
                    "model": "qwen4exp-test",
                    "input": "What is 17 * 23?",
                    "reasoning": {"effort": "none"},
                    "stream": stream,
                })
                self.assertEqual(st, 200, raw)
                final = _parse_sse(raw)[-1][1]["response"] if stream else json.loads(raw)
                self.assertEqual([it["type"] for it in final["output"]], ["message"])
                self.assertEqual(final["usage"]["output_tokens_details"]["reasoning_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
