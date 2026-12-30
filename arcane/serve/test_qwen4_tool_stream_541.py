"""Issue #541: Qwen4 tool-stream SSE decode-path & abort-drain isolation regressions.

Exercises direct unbuffered loopback HTTP SSE across:
  1. no-tools control vs tool_choice="auto" vs tool_choice="required" with long
     reasoning (2048 and 4096 tokens inside <think>...</think>) followed by a
     short <tool_call>...</tool_call> (or short final answer for no-tools).
     Records ONLY a redacted timeline (frame types, byte counts, relative ms,
     first nonempty reasoning/content/tool delta, final tool call summary,
     finish reason, completion count — zero headers/prompts/reasoning text).
     Verifies live incremental SSE delivery DURING reasoning (before </think>
     or @@DONE) so any silent buffering boundary fails immediately.
  2. Separate abort-drain gate across single-slot (cancellable X + non-cancellable
     _recover_request) and wide-slot (ContinuousBatchScheduler) lanes:
     - deliberate client disconnect solo
     - deliberate client disconnect with a queued short follow-up request
     Records terminal worker response, drain result, worker health (no restart /
     no retirement), and next-request HTTP 200 success.

No GPU, weights, or watchdog-config overrides required. Works on Windows 11 and Linux/WSL.
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import queue
import socket
import socketserver
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import universal_server as server


class _Qwen4FakeTokenizer:
    """Deterministic minimal Qwen4/ChatML tokenizer for tool-stream & abort tests."""

    def __init__(self) -> None:
        self._pieces: dict[int, bytes] = {
            1: b"step ",
            2: b"ok",
            3: b"done",
            10: b"<think>",
            11: b"</think>",
            12: b"\n",
            13: b"<tool_call>",
            14: b"</tool_call>",
            15: b'{"name":"get_weather","arguments":{"city":"Toronto"}}',
            16: b"<|im_end|>",
            17: b"<|endoftext|>",
            18: b"SHORT_OK",
            19: b"FINAL_ANSWER",
            20: b"SHORT_",
            21: b"OK",
        }
        self._rev: dict[str, int] = {v.decode("utf-8"): k for k, v in self._pieces.items()}
        self.eos_id = 16
        self.piece_json_bytes: list[bytes | None] = [None] * 32
        for tid, raw in self._pieces.items():
            self.piece_json_bytes[tid] = json.dumps(raw.decode("utf-8")).encode("utf-8")

    def encode(self, text: str, parse_special: bool = True, **kwargs: Any) -> list[int]:
        if text in self._rev:
            return [self._rev[text]]
        # Distinct deterministic prompt IDs so short vs long prompts are recognizable.
        if "SHORT_FOLLOWUP" in text:
            return [101, 102, 103]
        if "ABORT_STREAM" in text:
            return [201, 202, 203]
        return [301, 302, 303, max(1, len(text) % 97)]

    def piece_bytes(self, tid: int) -> bytes:
        return self._pieces.get(tid, f"t{tid}".encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.piece_bytes(i) for i in ids).decode("utf-8", errors="replace")


class _ScriptedSingleSlotEngine(server.EngineWorker):
    """In-process scripted single-slot EngineWorker supporting both X-cancel and non-cancel drain."""

    def __init__(self, *, supports_cancel: bool, script_fn) -> None:
        self.lock = threading.Lock()
        self._tx_lock = threading.RLock()
        self._tx_seq = 0
        self._active_tx: int | None = None
        self._cancel_sent = False
        self._cancel_write_failed = False
        self.arch = "qwen4exp"
        self.ctx = 16384
        self.slots = 1
        self.eos_id = 16
        self.eot_id = 16
        self.has_g2 = True
        self.supports_cancel = supports_cancel
        self.supports_sampling = False
        self.supports_json_schema = False
        self.supports_prefix_ckpt = False
        self._sampling_active = False
        self._json_active = False
        self.ready = True
        self.broken = False
        self.recovery_resets = 0
        self.capabilities: dict[str, str] = {"cancel": "1"} if supports_cancel else {}
        self.chat_template = (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "<|im_start|>assistant\n<think>\n"
        )
        self.model_path = "mock-qwen4exp.gguf"
        self._drain_timeout = 5.0
        self._drain_deadline: float | None = None
        self._stall_timeout: float | None = 30.0
        self._prefill_stall_timeout: float | None = 30.0
        self._reply_timeout_override: float | None = None
        self._reply_phase = ""
        self._reply_command = ""
        self._rx_buf = bytearray()
        self._script_fn = script_fn
        self._out_q: queue.Queue[bytes] = queue.Queue()
        self._cur_prompt: list[int] = []
        self._x_received = threading.Event()
        self.commands: list[str] = []
        self.terminal_replies: list[str] = []
        self._gen_thread: threading.Thread | None = None

    def _retire_locked(self) -> None:
        self.ready = False
        self.broken = True

    def _send_cancel_tx(self) -> bool:
        with self._tx_lock:
            self._cancel_sent = True
        self.commands.append("X")
        self._x_received.set()
        return True

    def _write_all(self, data: bytes) -> None:
        self._write_all_guarded(data)

    def _write_all_guarded(self, data: bytes) -> None:
        for raw_line in data.splitlines():
            line = raw_line.decode("ascii", errors="replace").strip()
            if not line:
                continue
            self.commands.append(line.split()[0])
            if line == "R":
                self._out_q.put(b"@@OK\n")
            elif line.startswith(("KP ", "F ")):
                parts = line.split()[1:]
                self._cur_prompt = [int(x) for x in parts]
                self._out_q.put(f"@@FED {len(self._cur_prompt)} 0 0.5\n".encode("ascii"))
            elif line.startswith(("G2 ", "G ")):
                max_toks = int(line.split()[1])
                self._x_received.clear()
                prompt_copy = list(self._cur_prompt)

                def _run(p=prompt_copy, mt=max_toks) -> None:
                    self._script_fn(p, mt, self._out_q, self._x_received, self.terminal_replies)

                self._gen_thread = threading.Thread(target=_run, daemon=True)
                self._gen_thread.start()

    def _read_pipe(self, size: int) -> bytes:
        deadline = self._drain_deadline
        while True:
            timeout = 0.05 if deadline is None else max(0.0, min(0.05, deadline - time.monotonic()))
            try:
                chunk = self._out_q.get(timeout=timeout)
                # Batch any immediately queued lines up to ~64 lines to mirror real pipe reads.
                buf = bytearray(chunk)
                for _ in range(63):
                    try:
                        buf.extend(self._out_q.get_nowait())
                    except queue.Empty:
                        break
                return bytes(buf)
            except queue.Empty:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("scripted pipe read timed out")

    def _reset_locked(self, deadline: float | None = None) -> None:
        self._write_all(b"R\n")
        reply = self._readline_bytes().strip()
        if reply != b"@@OK":
            raise RuntimeError(f"reset failed: {reply!r}")

    def close(self) -> None:
        self._x_received.set()
        if self._gen_thread is not None:
            self._gen_thread.join(timeout=2.0)


class _ScriptedWideEngine:
    """Minimal multi-slot wide engine stub for ContinuousBatchScheduler abort-drain tests."""

    def __init__(self, *, slots: int = 2) -> None:
        self.lock = threading.Lock()
        self.card_spec = "0"
        self.arch = "qwen4exp"
        self.ctx = 16384
        self.slots = slots
        self.eos_id = 16
        self.eot_id = 16
        self.has_g2 = True
        self.wide_mtp = False
        self.supports_cancel = False
        self.supports_sampling = False
        self.supports_json_schema = False
        self.supports_prefix_ckpt = False
        self._sampling_active = False
        self._json_active = False
        self.ready = True
        self.broken = False
        self.recovery_resets = 0
        self.capabilities: dict[str, str] = {}
        self.chat_template = (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "<|im_start|>assistant\n<think>\n"
        )
        self.model_path = "mock-qwen4exp-wide.gguf"
        self._drain_timeout = 5.0
        self._last_rx_line_at = time.monotonic()
        self.slot_steps: dict[int, int] = {}
        self.slot_kind: dict[int, str] = {}
        self.slot_decode_idx: dict[int, int] = {}
        self.abort_stream_gate = threading.Event()
        self.short_admitted = threading.Event()
        self.allow_short_finish = threading.Event()
        self.allow_short_finish.set()
        self.wide_step_calls = 0
        self.max_concurrent_slots = 0
        self.short_decode_transitions: list[tuple[int, int]] = []

    def reset(self) -> None:
        self.slot_steps.clear()
        self.slot_kind.clear()
        self.slot_decode_idx.clear()

    def _retire_unresponsive(self) -> None:
        self.ready = False
        self.broken = True

    def wide_step(self, slot_pos_toks: list[tuple[int, int, int]]) -> list[int]:
        self._last_rx_line_at = time.monotonic()
        self.wide_step_calls += 1
        if len(slot_pos_toks) > self.max_concurrent_slots:
            self.max_concurrent_slots = len(slot_pos_toks)
        out: list[int] = []
        for slot, pos, tok in slot_pos_toks:
            if pos == 0:
                self.slot_steps[slot] = 0
                self.slot_kind[slot] = "abort"
                self.slot_decode_idx[slot] = 0
            if tok == 101:
                self.slot_kind[slot] = "short"
            kind = self.slot_kind.get(slot, "abort")
            step = self.slot_steps.get(slot, 0)
            self.slot_steps[slot] = step + 1
            if kind == "short":
                # Emit 2-token sequence 20 ("SHORT_") -> 21 ("OK") -> 16 (EOS).
                # Signal short_admitted once slot is actively mid-decode (tok==20) so the concurrent
                # abort RST fires right across the survivor's active decode step!
                if tok == 20:
                    self.short_admitted.set()
                    self.allow_short_finish.wait(timeout=5.0)
                    nxt = 21
                    self.short_decode_transitions.append((20, 21))
                elif tok == 21:
                    nxt = 16
                    self.short_decode_transitions.append((21, 16))
                else:
                    nxt = 20
                out.append(nxt)
            else:
                if step >= 8:
                    self.abort_stream_gate.wait(timeout=0.01)
                out.append(1)
        return out

    def close(self) -> None:
        self.abort_stream_gate.set()
        self.allow_short_finish.set()


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_loopback_server(replica: server.ReplicaWorker, tok: _Qwen4FakeTokenizer):
    pool = server.ReplicaPool([replica])
    handler_cls = server.make_http_handler(
        pool, tok, "native", "mock-qwen4", ["0"], 0,
        tool_dialect="chatml_qwen",
        chat_template=replica.engine.chat_template,
    )
    httpd = _ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    return httpd, t, pool


def _read_sse_redacted_timeline(host: str, port: int, payload: dict[str, Any], *,
                                on_first_reasoning=None,
                                decoded_out: dict[str, Any] | None = None) -> dict[str, Any]:
    """Send raw HTTP POST /v1/chat/completions and parse unbuffered SSE into a redacted timeline.

    Stores ZERO prompt text, ZERO HTTP headers, and ZERO reasoning text in the returned timeline —
    strictly frame types, byte counts, relative timestamps (ms), first nonempty delta timings,
    final tool call summary, finish reason, and completion count. Optional `decoded_out` collects
    in-memory decoded synthetic payloads for unit assertions without ever leaking into receipts.
    """
    body = json.dumps(payload).encode("utf-8")
    t0 = time.monotonic()
    conn = http.client.HTTPConnection(host, port, timeout=15)
    try:
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        status = resp.status
        first_reasoning_ms: float | None = None
        first_content_ms: float | None = None
        first_tool_ms: float | None = None
        first_reasoning_idx: int | None = None
        first_content_idx: int | None = None
        first_tool_idx: int | None = None
        frame_counts: dict[str, int] = {
            "reasoning_delta": 0, "content_delta": 0, "tool_calls_delta": 0, "finish": 0, "done": 0,
        }
        frame_bytes_total = 0
        reasoning_chars_total = 0
        content_chars_total = 0
        content_chunks: list[str] = []
        decoded_tool_calls: list[dict[str, Any]] = []
        final_tool_calls: list[dict[str, Any]] = []
        finish_reason: str | None = None
        completion_tokens: int | None = None
        timeline_sample: list[dict[str, Any]] = []
        frame_idx = 0
        signaled_reasoning = False

        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            if not raw_line.startswith(b"data: "):
                continue
            rel_ms = round((time.monotonic() - t0) * 1000.0, 3)
            data_bytes = raw_line[6:].strip()
            frame_bytes_total += len(raw_line)
            if data_bytes == b"[DONE]":
                frame_counts["done"] += 1
                timeline_sample.append({"idx": frame_idx, "type": "done", "bytes": len(raw_line), "t_ms": rel_ms})
                frame_idx += 1
                break
            ev = json.loads(data_bytes.decode("utf-8"))
            if "usage" in ev and isinstance(ev["usage"], dict):
                completion_tokens = ev["usage"].get("completion_tokens")
            ch = (ev.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            fr = ch.get("finish_reason")
            ftype = "other"
            if delta.get("reasoning_content"):
                ftype = "reasoning_delta"
                frame_counts[ftype] += 1
                reasoning_chars_total += len(delta["reasoning_content"])
                if first_reasoning_ms is None:
                    first_reasoning_ms = rel_ms
                    first_reasoning_idx = frame_idx
                if not signaled_reasoning and on_first_reasoning is not None:
                    signaled_reasoning = True
                    on_first_reasoning()
            elif delta.get("tool_calls"):
                ftype = "tool_calls_delta"
                frame_counts[ftype] += 1
                if first_tool_ms is None:
                    first_tool_ms = rel_ms
                    first_tool_idx = frame_idx
                for tc in delta["tool_calls"]:
                    fn = tc.get("function") or {}
                    decoded_tool_calls.append({
                        "index": tc.get("index"),
                        "id": tc.get("id"),
                        "type": tc.get("type"),
                        "name": fn.get("name"),
                        "arguments": fn.get("arguments"),
                    })
                    final_tool_calls.append({
                        "index": tc.get("index"),
                        "has_id": bool(tc.get("id")) and str(tc.get("id")).startswith("call_"),
                        "type": tc.get("type"),
                        "name": fn.get("name"),
                        "arguments_valid_json": _is_valid_json(fn.get("arguments")),
                        "arguments_bytes": len(str(fn.get("arguments") or "").encode("utf-8")),
                    })
            elif delta.get("content"):
                ftype = "content_delta"
                frame_counts[ftype] += 1
                content_chars_total += len(delta["content"])
                content_chunks.append(delta["content"])
                if first_content_ms is None:
                    first_content_ms = rel_ms
                    first_content_idx = frame_idx
            elif fr is not None:
                ftype = "finish"
                frame_counts[ftype] += 1
                finish_reason = fr

            if frame_idx < 4 or ftype in ("content_delta", "tool_calls_delta", "finish"):
                timeline_sample.append({"idx": frame_idx, "type": ftype, "bytes": len(raw_line), "t_ms": rel_ms})
            frame_idx += 1

        if decoded_out is not None:
            decoded_out["content"] = "".join(content_chunks)
            decoded_out["tool_calls"] = decoded_tool_calls

        return {
            "status": status,
            "total_frames": frame_idx,
            "frame_counts": frame_counts,
            "frame_bytes_total": frame_bytes_total,
            "reasoning_chars_total": reasoning_chars_total,
            "content_chars_total": content_chars_total,
            "first_reasoning_idx": first_reasoning_idx,
            "first_reasoning_ms": first_reasoning_ms,
            "first_content_idx": first_content_idx,
            "first_content_ms": first_content_ms,
            "first_tool_idx": first_tool_idx,
            "first_tool_ms": first_tool_ms,
            "final_tool_calls": final_tool_calls,
            "finish_reason": finish_reason,
            "completion_tokens": completion_tokens,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
            "timeline_sample": timeline_sample,
        }
    finally:
        conn.close()


def _is_valid_json(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def _abort_stream_client(host: str, port: int, payload: dict[str, Any], min_data_frames: int = 2, *,
                         on_frames_seen: threading.Event | None = None,
                         release_rst: threading.Event | None = None) -> dict[str, Any]:
    """Open a raw TCP HTTP SSE stream, read `min_data_frames` SSE frames, then send TCP RST."""
    body = json.dumps(payload).encode("utf-8")
    req_bytes = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body
    sock = socket.create_connection((host, port), timeout=10)
    frames_seen = 0
    bytes_seen = 0
    try:
        sock.sendall(req_bytes)
        buf = bytearray()
        headers_done = False
        while frames_seen < min_data_frames:
            chunk = sock.recv(4096)
            if not chunk:
                break
            bytes_seen += len(chunk)
            buf.extend(chunk)
            if not headers_done:
                idx = buf.find(b"\r\n\r\n")
                if idx != -1:
                    headers_done = True
                    del buf[:idx + 4]
            if headers_done:
                while True:
                    nl = buf.find(b"\n")
                    if nl == -1:
                        break
                    line = bytes(buf[:nl + 1])
                    del buf[:nl + 1]
                    if line.startswith(b"data: "):
                        frames_seen += 1
                        if frames_seen >= min_data_frames:
                            break
        if on_frames_seen is not None:
            on_frames_seen.set()
        if release_rst is not None:
            release_rst.wait(timeout=5.0)
        # Deliberate abortive TCP close (RST) on both Windows and Linux/WSL.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                        struct.pack("HH" if os.name == "nt" else "ii", 1, 0))
    finally:
        sock.close()
    return {"frames_before_abort": frames_seen, "bytes_before_abort": bytes_seen}


TOOLS_SPEC = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Fetch current weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]


class Qwen4ToolStreamAndAbort541Tests(unittest.TestCase):
    def _run_long_reasoning_case(self, mode: str, reasoning_tokens: int, *,
                                 decoded_out: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one direct loopback SSE case and verify live incremental reasoning delivery."""
        client_saw_reasoning = threading.Event()
        tail_released_after_client_saw = {"ok": False}
        is_tools = mode in ("auto", "required")

        def script(prompt_ids, max_toks, out_q, x_ev, terminals):
            # Stream first 64 reasoning tokens in small chunks, then wait for client proof
            # that reasoning SSE frames already arrived BEFORE emitting the remaining tokens,
            # </think>, and the short tool call!
            emitted = 0
            first_wave = min(64, reasoning_tokens)
            for i in range(first_wave):
                out_q.put(b"@@TOK 1\n")
                emitted += 1
                if i % 8 == 7:
                    time.sleep(0.002)
            # If the server silently buffered reasoning until </think> or @@DONE, this wait times out!
            tail_released_after_client_saw["ok"] = client_saw_reasoning.wait(timeout=3.0)
            for _ in range(reasoning_tokens - first_wave):
                out_q.put(b"@@TOK 1\n")
                emitted += 1
            out_q.put(b"@@TOK 11\n")  # </think>
            emitted += 1
            if is_tools:
                for tid in (12, 13, 15, 14):  # \n <tool_call> {...} </tool_call>
                    out_q.put(f"@@TOK {tid}\n".encode("ascii"))
                    emitted += 1
            else:
                out_q.put(b"@@TOK 12\n")
                out_q.put(b"@@TOK 19\n")  # FINAL_ANSWER
                emitted += 2
            out_q.put(b"@@EOS\n")
            done = f"@@DONE {emitted} 100\n"
            terminals.append(done.strip())
            out_q.put(done.encode("ascii"))

        tok = _Qwen4FakeTokenizer()
        eng = _ScriptedSingleSlotEngine(supports_cancel=True, script_fn=script)
        rep = server.ReplicaWorker(0, "0", eng, None)
        httpd, thread, _ = _start_loopback_server(rep, tok)
        try:
            host, port = httpd.server_address
            req: dict[str, Any] = {
                "model": "mock-qwen4",
                "messages": [{"role": "user", "content": "Check weather"}],
                "reasoning_effort": "high",
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": reasoning_tokens + 32,
            }
            if is_tools:
                req["tools"] = TOOLS_SPEC
                req["tool_choice"] = mode
            tl = _read_sse_redacted_timeline(
                host, port, req,
                on_first_reasoning=client_saw_reasoning.set,
                decoded_out=decoded_out,
            )
            tl["mode"] = mode
            tl["reasoning_tokens_requested"] = reasoning_tokens
            tl["streamed_before_think_close"] = tail_released_after_client_saw["ok"]
            return tl
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2.0)
            eng.close()

    def test_sse_streaming_2048_and_4096_reasoning_across_tool_modes(self):
        for r_toks in (2048, 4096):
            for mode in ("no_tools", "auto", "required"):
                with self.subTest(mode=mode, reasoning_tokens=r_toks):
                    decoded: dict[str, Any] = {}
                    tl = self._run_long_reasoning_case(mode, r_toks, decoded_out=decoded)
                    self.assertEqual(tl["status"], 200)
                    # Live incremental delivery BEFORE </think> or @@DONE (no silent buffering!).
                    self.assertTrue(tl["streamed_before_think_close"], f"silent buffering detected in {mode}/{r_toks}")
                    self.assertGreater(tl["frame_counts"]["reasoning_delta"], 10)
                    self.assertEqual(tl["reasoning_chars_total"], r_toks * len("step "))
                    self.assertEqual(tl["frame_counts"]["done"], 1)
                    self.assertEqual(tl["frame_counts"]["finish"], 1)
                    if mode == "no_tools":
                        self.assertEqual(tl["finish_reason"], "stop")
                        self.assertEqual(tl["frame_counts"]["tool_calls_delta"], 0)
                        self.assertGreater(tl["frame_counts"]["content_delta"], 0)
                        self.assertEqual(decoded["content"].strip(), "FINAL_ANSWER")
                        self.assertEqual(tl["completion_tokens"], r_toks + 3)
                    else:
                        self.assertEqual(tl["finish_reason"], "tool_calls")
                        self.assertEqual(tl["frame_counts"]["tool_calls_delta"], 1)
                        self.assertEqual(len(tl["final_tool_calls"]), 1)
                        tc = tl["final_tool_calls"][0]
                        self.assertEqual(tc["index"], 0)
                        self.assertEqual(tc["type"], "function")
                        self.assertTrue(tc["has_id"])
                        self.assertEqual(tc["name"], "get_weather")
                        self.assertTrue(tc["arguments_valid_json"])
                        self.assertEqual(len(decoded["tool_calls"]), 1)
                        dtc = decoded["tool_calls"][0]
                        self.assertEqual(dtc["index"], 0)
                        self.assertEqual(dtc["type"], "function")
                        self.assertEqual(dtc["name"], "get_weather")
                        self.assertEqual(json.loads(dtc["arguments"]), {"city": "Toronto"})
                        self.assertEqual(tl["completion_tokens"], r_toks + 5)

    def _run_single_slot_abort_scenario(self, *, supports_cancel: bool, with_queued_followup: bool,
                                        followup_decoded: dict[str, Any] | None = None) -> dict[str, Any]:
        abort_started = threading.Event()

        def script(prompt_ids, max_toks, out_q, x_ev, terminals):
            if 101 in prompt_ids:  # SHORT_FOLLOWUP
                out_q.put(b"@@TOK 18\n")
                out_q.put(b"@@EOS\n")
                done = "@@DONE 1 5\n"
                terminals.append(done.strip())
                out_q.put(done.encode("ascii"))
                return
            abort_started.set()
            emitted = 0
            # Emit enough tokens to trigger live SSE frames, then continue until X or capped length.
            limit = 200 if supports_cancel else 40
            for _ in range(limit):
                if supports_cancel and x_ev.is_set():
                    done = f"@@DONE {emitted} 10 reason=cancelled\n"
                    terminals.append(done.strip())
                    out_q.put(done.encode("ascii"))
                    return
                out_q.put(b"@@TOK 1\n")
                emitted += 1
                time.sleep(0.005)
            out_q.put(b"@@EOS\n")
            done = f"@@DONE {emitted} 20\n"
            terminals.append(done.strip())
            out_q.put(done.encode("ascii"))

        tok = _Qwen4FakeTokenizer()
        eng = _ScriptedSingleSlotEngine(supports_cancel=supports_cancel, script_fn=script)
        rep = server.ReplicaWorker(0, "0", eng, None)
        httpd, thread, pool = _start_loopback_server(rep, tok)
        try:
            host, port = httpd.server_address
            abort_payload = {
                "model": "mock-qwen4",
                "messages": [{"role": "user", "content": "ABORT_STREAM"}],
                "reasoning_effort": "high",
                "tools": TOOLS_SPEC,
                "tool_choice": "auto",
                "stream": True,
                "max_tokens": 512,
            }
            short_payload = {
                "model": "mock-qwen4",
                "messages": [{"role": "user", "content": "SHORT_FOLLOWUP"}],
                "reasoning_effort": "off",
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 16,
            }

            followup_holder: dict[str, Any] = {}
            followup_thread: threading.Thread | None = None

            def _run_followup() -> None:
                followup_holder["tl"] = _read_sse_redacted_timeline(
                    host, port, short_payload, decoded_out=followup_decoded,
                )

            if with_queued_followup:
                def _abort_and_wait() -> dict[str, Any]:
                    return _abort_stream_client(host, port, abort_payload, min_data_frames=2)
                abort_box: dict[str, Any] = {}
                t_ab = threading.Thread(target=lambda: abort_box.update(_abort_and_wait()), daemon=True)
                t_ab.start()
                self.assertTrue(abort_started.wait(timeout=3.0))
                # Queue the short follow-up while the first request is actively streaming!
                followup_thread = threading.Thread(target=_run_followup, daemon=True)
                followup_thread.start()
                t_ab.join(timeout=5.0)
                abort_info = abort_box
                followup_thread.join(timeout=10.0)
                followup_tl = followup_holder["tl"]
            else:
                abort_info = _abort_stream_client(host, port, abort_payload, min_data_frames=2)
                # Wait briefly for drain, then verify next request succeeds cleanly without restart.
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not eng.terminal_replies:
                    time.sleep(0.01)
                followup_tl = _read_sse_redacted_timeline(
                    host, port, short_payload, decoded_out=followup_decoded,
                )

            return {
                "lane": "single_slot_cancel_x" if supports_cancel else "single_slot_recover_drain",
                "queued_followup": with_queued_followup,
                "abort_info": abort_info,
                "worker_ready": eng.ready,
                "worker_broken": eng.broken,
                "pool_retired": pool.all_retired(),
                "recovery_resets": eng.recovery_resets,
                "saw_cancel_x": "X" in eng.commands,
                "terminal_replies": list(eng.terminal_replies),
                "followup_status": followup_tl["status"],
                "followup_finish_reason": followup_tl["finish_reason"],
                "followup_content_chars": followup_tl["content_chars_total"],
                "followup_done": followup_tl["frame_counts"]["done"],
            }
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2.0)
            eng.close()

    def test_single_slot_abort_drain_solo_and_queued_followup(self):
        for supports_cancel in (True, False):
            for queued in (False, True):
                with self.subTest(supports_cancel=supports_cancel, queued=queued):
                    decoded: dict[str, Any] = {}
                    res = self._run_single_slot_abort_scenario(
                        supports_cancel=supports_cancel,
                        with_queued_followup=queued,
                        followup_decoded=decoded,
                    )
                    self.assertGreaterEqual(res["abort_info"]["frames_before_abort"], 2)
                    self.assertTrue(res["worker_ready"])
                    self.assertFalse(res["worker_broken"])
                    self.assertFalse(res["pool_retired"])
                    if supports_cancel:
                        self.assertTrue(res["saw_cancel_x"])
                        self.assertTrue(any("reason=cancelled" in r for r in res["terminal_replies"]))
                    else:
                        self.assertGreaterEqual(res["recovery_resets"], 1)
                    self.assertEqual(res["followup_status"], 200)
                    self.assertEqual(res["followup_finish_reason"], "stop")
                    self.assertEqual(res["followup_content_chars"], len("SHORT_OK"))
                    self.assertEqual(decoded["content"], "SHORT_OK")
                    self.assertEqual(res["followup_done"], 1)

    def _run_wide_abort_scenario(self, *, with_queued_followup: bool,
                                 followup_decoded: dict[str, Any] | None = None) -> dict[str, Any]:
        tok = _Qwen4FakeTokenizer()
        eng = _ScriptedWideEngine(slots=2)
        sched = server.ContinuousBatchScheduler(eng)
        rep = server.ReplicaWorker(0, "0", eng, sched)
        httpd, thread, pool = _start_loopback_server(rep, tok)
        try:
            host, port = httpd.server_address
            abort_payload = {
                "model": "mock-qwen4",
                "messages": [{"role": "user", "content": "ABORT_STREAM"}],
                "reasoning_effort": "high",
                "tools": TOOLS_SPEC,
                "tool_choice": "auto",
                "stream": True,
                "max_tokens": 512,
            }
            short_payload = {
                "model": "mock-qwen4",
                "messages": [{"role": "user", "content": "SHORT_FOLLOWUP"}],
                "reasoning_effort": "off",
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 16,
            }
            if with_queued_followup:
                # Gate: (1) abort stream actively generating >=2 SSE frames, AND (2) short survivor
                # admitted onto slot 2 concurrently BEFORE issuing TCP RST on slot 1!
                abort_frames_seen = threading.Event()
                release_rst = threading.Event()
                eng.allow_short_finish.clear()
                abort_box: dict[str, Any] = {}
                followup_box: dict[str, Any] = {}

                t_ab = threading.Thread(
                    target=lambda: abort_box.update(_abort_stream_client(
                        host, port, abort_payload, min_data_frames=2,
                        on_frames_seen=abort_frames_seen, release_rst=release_rst,
                    )),
                    daemon=True,
                )
                t_short = threading.Thread(
                    target=lambda: followup_box.update(_read_sse_redacted_timeline(
                        host, port, short_payload, decoded_out=followup_decoded,
                    )),
                    daemon=True,
                )
                t_ab.start()
                self.assertTrue(abort_frames_seen.wait(timeout=5.0), "first wide stream never produced frames")
                t_short.start()
                self.assertTrue(eng.short_admitted.wait(timeout=5.0), "second wide slot never admitted concurrently")
                # Now fire TCP RST on slot 1 while slot 2 is concurrently admitted and mid-flight!
                release_rst.set()
                t_ab.join(timeout=5.0)
                eng.allow_short_finish.set()
                t_short.join(timeout=10.0)
                abort_info = abort_box
                followup_tl = followup_box
            else:
                abort_info = _abort_stream_client(host, port, abort_payload, min_data_frames=2)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and sched.active_count > 0:
                    time.sleep(0.01)
                followup_tl = _read_sse_redacted_timeline(
                    host, port, short_payload, decoded_out=followup_decoded,
                )

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and sched.active_count > 0:
                time.sleep(0.01)

            return {
                "lane": "wide_scheduler",
                "queued_followup": with_queued_followup,
                "abort_info": abort_info,
                "worker_ready": eng.ready,
                "worker_broken": eng.broken,
                "pool_retired": pool.all_retired(),
                "scheduler_recovery_resets": sched.recovery_resets,
                "active_slots_after": sched.active_count,
                "max_concurrent_slots": eng.max_concurrent_slots,
                "short_decode_transitions": [list(pair) for pair in eng.short_decode_transitions],
                "wide_step_calls": eng.wide_step_calls,
                "followup_status": followup_tl["status"],
                "followup_finish_reason": followup_tl["finish_reason"],
                "followup_content_chars": followup_tl["content_chars_total"],
                "followup_completion_tokens": followup_tl["completion_tokens"],
                "followup_frame_sequence": [item["type"] for item in followup_tl["timeline_sample"]],
                "followup_done": followup_tl["frame_counts"]["done"],
            }
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2.0)
            sched.close()
            eng.close()

    def test_wide_abort_drain_solo_and_queued_followup(self):
        for queued in (False, True):
            with self.subTest(queued=queued):
                decoded: dict[str, Any] = {}
                res = self._run_wide_abort_scenario(with_queued_followup=queued, followup_decoded=decoded)
                self.assertGreaterEqual(res["abort_info"]["frames_before_abort"], 2)
                self.assertTrue(res["worker_ready"])
                self.assertFalse(res["worker_broken"])
                self.assertFalse(res["pool_retired"])
                self.assertEqual(res["scheduler_recovery_resets"], 0)
                self.assertEqual(res["active_slots_after"], 0)
                if queued:
                    self.assertEqual(res["max_concurrent_slots"], 2)
                self.assertEqual(res["short_decode_transitions"], [[20, 21], [21, 16]])
                self.assertEqual(res["followup_frame_sequence"], ["content_delta", "content_delta", "finish", "done"])
                self.assertEqual(res["followup_completion_tokens"], 2)
                self.assertEqual(res["followup_status"], 200)
                self.assertEqual(res["followup_finish_reason"], "stop")
                self.assertEqual(res["followup_content_chars"], len("SHORT_OK"))
                self.assertEqual(decoded["content"], "SHORT_OK")
                self.assertEqual(res["followup_done"], 1)


def _emit_redacted_report() -> dict[str, Any]:
    suite = Qwen4ToolStreamAndAbort541Tests()
    sse_cases = []
    for r_toks in (2048, 4096):
        for mode in ("no_tools", "auto", "required"):
            sse_cases.append(suite._run_long_reasoning_case(mode, r_toks))
    abort_cases = [
        suite._run_single_slot_abort_scenario(supports_cancel=True, with_queued_followup=False),
        suite._run_single_slot_abort_scenario(supports_cancel=True, with_queued_followup=True),
        suite._run_single_slot_abort_scenario(supports_cancel=False, with_queued_followup=False),
        suite._run_single_slot_abort_scenario(supports_cancel=False, with_queued_followup=True),
        suite._run_wide_abort_scenario(with_queued_followup=False),
        suite._run_wide_abort_scenario(with_queued_followup=True),
    ]
    return {"platform": sys.platform, "sse_cases": sse_cases, "abort_cases": abort_cases}


if __name__ == "__main__":
    if "--emit-redacted-json" in sys.argv:
        print(json.dumps(_emit_redacted_report(), indent=2))
    else:
        unittest.main()
