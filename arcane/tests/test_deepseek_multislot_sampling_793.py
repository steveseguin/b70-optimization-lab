"""Regression tests for #793: DeepSeek41 multi-slot exclusive-F sampling/JSON/image rejection.

No GPU, weights, or subprocesses required. Exercises real EngineWorker @@CAP/@@READY parsing,
ContinuousBatchScheduler, HTTP handler (OpenAI chat/completions, Ollama chat/generate,
Anthropic messages, /health client_capabilities), and _RealtimeTurn.generate().
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import pathlib
import sys
import threading
import unittest
from unittest.mock import Mock, patch

_SERVE_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "serve")
if _SERVE_DIR not in sys.path:
    sys.path.insert(0, _SERVE_DIR)

import universal_server as server


class _ByteTokenizer:
    """Minimal byte-level tokenizer with call tracking."""

    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        self.encode_calls += 1
        return [999] if text.startswith("<|") else list(text.encode("utf-8")) or [65]

    def piece_bytes(self, tid: int) -> bytes:
        return bytes([tid]) if 0 <= tid < 256 else b""


class _MockEngineWorker(server.EngineWorker):
    """In-memory EngineWorker mirroring b70_engine @@CAP / @@READY and DeepSeek41 multi-slot F rejection."""

    def __init__(
        self,
        *,
        arch: str = "deepseek41",
        slots: int = 8,
        sampling: int = 1,
        wide_sampling: int = 0,
        json_schema: int = 1,
        vision: int = 0,
        extra_caps: str = "",
        ctx: int = 2048,
        gate_w_started: threading.Event | None = None,
        gate_w_release: threading.Event | None = None,
    ) -> None:
        cap_parts = [
            "g2=1",
            f"sampling={sampling}",
            f"wide_sampling={wide_sampling}",
            f"json_schema={json_schema}",
            f"vision={vision}",
            f"wide_mask={1 if slots > 1 else 0}",
            f"slot_chunk={1 if slots > 1 else 0}",
        ]
        if extra_caps:
            cap_parts.append(extra_caps)
        self._cap_line: bytes | None = ("@@CAP " + " ".join(cap_parts) + "\n").encode("ascii")
        self._ready_line: bytes | None = (
            f"@@READY arch={arch} ctx={ctx} eos=999 tp=1 slots={slots} mtp=0 spec=none\n"
        ).encode("ascii")
        self._reply_queue: list[bytes] = []
        self._tok_queue: list[bytes] = []
        self.commands: list[tuple[str, list[str]]] = []
        self._cur_pos = 0
        self._next_token = 65
        self._gate_w_started = gate_w_started
        self._gate_w_release = gate_w_release
        with patch.object(server.subprocess, "Popen"):
            super().__init__(
                "fake-engine",
                None,
                0,
                "0",
                "fake.gguf",
                ctx,
                "f16",
                slots=slots,
            )

    def _readline_bytes(self) -> bytes:
        if self._cap_line is not None:
            line, self._cap_line = self._cap_line, None
            return line
        if self._ready_line is not None:
            line, self._ready_line = self._ready_line, None
            return line
        if self._reply_queue:
            return self._reply_queue.pop(0)
        return b""

    def _read_lines_batch(self) -> list[bytes]:
        if self._tok_queue:
            batch, self._tok_queue = self._tok_queue, []
            return batch
        return [b"@@TOK 65", b"@@DONE 1 1000"]

    def _write_all(self, data: bytes) -> None:
        text = data.decode("ascii")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        for ln in lines:
            fields = ln.split()
            cmd = fields[0]
            if cmd == "S":
                self.commands.append(("S", fields[1:]))
                self._reply_queue.append(b"@@OK\n")
            elif cmd == "WS":
                self.commands.append(("WS", fields[1:]))
                self._reply_queue.append(b"@@OK\n")
            elif cmd == "J":
                self.commands.append(("J", fields[1:]))
                self._reply_queue.append(b"@@OK\n")
            elif cmd == "R":
                self._cur_pos = 0
                self.commands.append(("R", []))
                self._reply_queue.append(b"@@OK\n")
            elif cmd == "O":
                self.commands.append(("O", fields[1:]))
                self._reply_queue.append(b"@@OK\n")
            elif cmd == "F":
                # Reproduce the exact native DeepSeek41 multi-slot check_chunk() failure.
                self.commands.append(("F", fields[1:]))
                if self.arch == "deepseek41" and self.slots > 1:
                    self._reply_queue.append(
                        b"@@ERR failed F: DeepSeek41: use WC or W for multiple slots\n"
                    )
                    continue
                prompt = fields[1:]
                self._cur_pos += len(prompt)
                self._next_token = (int(prompt[-1]) + 1) if prompt else 66
                self._reply_queue.append(f"@@FED {len(prompt)}\n".encode("ascii"))
            elif cmd in ("G", "G2"):
                self.commands.append((cmd, fields[1:]))
                n_tok = min(int(fields[1]), 4)
                self._tok_queue = [f"@@TOK {65 + (i % 26)}".encode("ascii") for i in range(n_tok)]
                self._tok_queue.append(f"@@DONE {n_tok} 1000".encode("ascii"))
            elif cmd == "WC":
                slot, pos0, need = int(fields[1]), int(fields[2]), int(fields[3])
                toks = [int(t) for t in fields[4].split(",")]
                self.commands.append(("WC", fields[1:]))
                if self._gate_w_started is not None:
                    self._gate_w_started.set()
                if self._gate_w_release is not None:
                    self._gate_w_release.wait(timeout=5.0)
                nxt = (toks[-1] + 1) if need else -1
                if nxt >= 256:
                    nxt = 65
                self._reply_queue.append(f"@@WCOK {nxt} 0.50\n".encode("ascii"))
            elif cmd == "W":
                rows = [tuple(map(int, field.split(":"))) for field in fields[2:]]
                self.commands.append(("W", fields[1:]))
                toks = [str(65 + ((tok + 1) % 26)) for _, _, tok in rows]
                self._reply_queue.append(f"@@WTOK {len(toks)} {' '.join(toks)}\n".encode("ascii"))
            elif cmd == "WN":
                rows = [tuple(map(int, field.split(":"))) for field in fields[2:]]
                self.commands.append(("WN", fields[1:]))
                toks = [str(65 + ((tok + 1) % 26)) if need else "-1" for _, _, tok, need in rows]
                self._reply_queue.append(f"@@WOK {','.join(toks)} 0.25\n".encode("ascii"))
            else:
                raise AssertionError(f"Unexpected command sent to mock engine: {ln!r}")


def _make_handler_and_pool(
    worker: _MockEngineWorker,
    *,
    strict_params: bool = False,
    tokenizer: _ByteTokenizer | None = None,
):
    sched = server.ContinuousBatchScheduler(worker) if worker.slots > 1 else None
    replica = server.ReplicaWorker(0, "0", worker, sched)
    pool = server.ReplicaPool([replica])
    tok = tokenizer if tokenizer is not None else _ByteTokenizer()
    handler = server.make_http_handler(
        pool,
        tok,
        "mock",
        "DeepSeek-V4.1-Flash",
        ["0"],
        0,
        strict_params=strict_params,
    )
    return handler, pool, replica, sched, tok


def _invoke_http(
    handler_cls,
    path: str,
    body: dict | None = None,
) -> tuple[int, dict[str, str], bytes, list[int]]:
    h = handler_cls.__new__(handler_cls)
    h.path = path
    h.wfile = io.BytesIO()
    statuses: list[int] = []
    hdrs: dict[str, str] = {}

    def record_status(code: int, message: str | None = None) -> None:
        statuses.append(code)

    def record_header(k: str, v: str) -> None:
        hdrs[k] = v

    h.send_response = record_status
    h.send_header = record_header
    h.end_headers = lambda: None
    if body is None:
        h.headers = {}
        h.do_GET()
    else:
        raw = json.dumps(body).encode("utf-8")
        h.rfile = io.BytesIO(raw)
        h.headers = {"Content-Length": str(len(raw))}
        h.do_POST()
    assert len(statuses) == 1, f"Expected exactly 1 HTTP status, got {statuses}"
    return statuses[0], hdrs, h.wfile.getvalue(), statuses


class DeepSeekMultiSlotSampling793Test(unittest.TestCase):
    """#793: Guard multi-slot DeepSeek41 against impossible exclusive-F routes."""

    def _sent_cmds(self, worker: _MockEngineWorker) -> list[str]:
        return [cmd for cmd, _ in worker.commands]

    def test_all_three_cap_combos_slots_1_2_8_strict_nonstrict_stream_nonstream(self):
        cap_combos = (
            (1, 0),  # Live DeepSeek41 CAP: sampling=1, wide_sampling=0
            (0, 1),  # Wide-sampling-only CAP: sampling=0, wide_sampling=1
            (0, 0),  # No sampling CAP: sampling=0, wide_sampling=0
            (1, 1),  # Full sampling + wide sampling CAP
        )
        sampled_params = {"temperature": 0.6, "top_p": 0.95, "seed": 42}
        greedy_params = {"temperature": 0.0}

        for sampling_cap, wide_sampling_cap in cap_combos:
            for slots in (1, 2, 8):
                for strict_params in (False, True):
                    for stream in (False, True):
                        worker = _MockEngineWorker(
                            arch="deepseek41",
                            slots=slots,
                            sampling=sampling_cap,
                            wide_sampling=wide_sampling_cap,
                        )
                        tok = _ByteTokenizer()
                        handler, _, _, sched, _ = _make_handler_and_pool(
                            worker, strict_params=strict_params, tokenizer=tok
                        )
                        try:
                            # 1) Greedy request ALWAYS succeeds across all CAPs and slot counts.
                            status, hdrs, raw, _ = _invoke_http(
                                handler,
                                "/v1/chat/completions",
                                {
                                    "model": "DeepSeek-V4.1-Flash",
                                    "messages": [{"role": "user", "content": "hi"}],
                                    "max_tokens": 2,
                                    "stream": stream,
                                    **greedy_params,
                                },
                            )
                            with self.subTest(
                                kind="greedy",
                                cap=(sampling_cap, wide_sampling_cap),
                                slots=slots,
                                strict=strict_params,
                                stream=stream,
                            ):
                                self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
                                self.assertEqual(worker.recovery_resets, 0)
                                if sched is not None:
                                    self.assertEqual(sched.recovery_resets, 0)

                            # Reset command trace before testing non-greedy sampling.
                            worker.commands.clear()
                            tok.encode_calls = 0

                            # 2) Non-greedy sampled request (T=0.6, top_p=0.95, seed=42).
                            status, hdrs, raw, statuses = _invoke_http(
                                handler,
                                "/v1/chat/completions",
                                {
                                    "model": "DeepSeek-V4.1-Flash",
                                    "messages": [{"role": "user", "content": "hi"}],
                                    "max_tokens": 2,
                                    "stream": stream,
                                    **sampled_params,
                                },
                            )
                            cmds = self._sent_cmds(worker)
                            with self.subTest(
                                kind="sampled",
                                cap=(sampling_cap, wide_sampling_cap),
                                slots=slots,
                                strict=strict_params,
                                stream=stream,
                            ):
                                if slots > 1 and sampling_cap == 1 and wide_sampling_cap == 0:
                                    # THE #793 PRODUCTION BUG CASE:
                                    # Must reject with explicit 400 BEFORE S/F, scheduling, tokenization, or SSE headers!
                                    self.assertEqual(status, 400)
                                    self.assertEqual(statuses, [400])
                                    self.assertEqual(hdrs.get("Content-Type"), "application/json")
                                    body = json.loads(raw)
                                    self.assertEqual(body["error"]["code"], "unsupported_input")
                                    self.assertIn("deepseek41", body["error"]["message"])
                                    self.assertIn("wide_sampling=0", body["error"]["message"])
                                    self.assertNotIn("S", cmds)
                                    self.assertNotIn("F", cmds)
                                    self.assertEqual(tok.encode_calls, 0)
                                    self.assertEqual(worker.recovery_resets, 0)
                                    self.assertEqual(sched.recovery_resets, 0)
                                elif slots == 1 and sampling_cap == 1:
                                    # Single-slot DeepSeek41 sampling MUST remain 100% untouched!
                                    self.assertEqual(status, 200)
                                    self.assertIn("S", cmds)
                                    self.assertIn("F", cmds)
                                    self.assertEqual(worker.recovery_resets, 0)
                                elif slots > 1 and wide_sampling_cap == 1:
                                    # Wide sampling (WS) runs natively on wide slots without F!
                                    self.assertEqual(status, 200)
                                    self.assertNotIn("F", cmds)
                                    self.assertNotIn("S", cmds)
                                    self.assertIn("WS", cmds)
                                    self.assertEqual(worker.recovery_resets, 0)
                                else:
                                    # sampling=0 (or slots==1 with sampling=0, wide_sampling=1):
                                    # strict -> 400; non-strict -> 200 with explicit X-Arcane-Warning, NEVER S or F on wide!
                                    if strict_params:
                                        self.assertEqual(status, 400)
                                        self.assertEqual(cmds, [])
                                    else:
                                        self.assertEqual(status, 200)
                                        self.assertIn("X-Arcane-Warning", hdrs)
                                        self.assertNotIn("S", cmds)
                                        if slots > 1:
                                            self.assertNotIn("F", cmds)
                                    self.assertEqual(worker.recovery_resets, 0)
                        finally:
                            if sched is not None:
                                sched.close()

    def test_constrained_json_and_images_rejected_on_multislot_deepseek41_but_allowed_on_slots1(self):
        # Multi-slot DeepSeek41: constrained JSON & native images require exclusive F -> 400, 0 F/J sent.
        for slots in (2, 8):
            for stream in (False, True):
                worker = _MockEngineWorker(
                    arch="deepseek41", slots=slots, sampling=1, wide_sampling=0, json_schema=1
                )
                handler, _, _, sched, _ = _make_handler_and_pool(worker, strict_params=False)
                try:
                    status, hdrs, raw, _ = _invoke_http(
                        handler,
                        "/v1/chat/completions",
                        {
                            "model": "DeepSeek-V4.1-Flash",
                            "messages": [{"role": "user", "content": "return json"}],
                            "response_format": {"type": "json_object"},
                            "max_tokens": 2,
                            "stream": stream,
                        },
                    )
                    with self.subTest(slots=slots, stream=stream):
                        self.assertEqual(status, 400)
                        self.assertEqual(hdrs.get("Content-Type"), "application/json")
                        err = json.loads(raw)["error"]
                        self.assertEqual(err["code"], "unsupported_input")
                        self.assertIn("constrained JSON/grammar output", err["message"])
                        self.assertEqual(self._sent_cmds(worker), [])
                        self.assertEqual(worker.recovery_resets, 0)
                        self.assertEqual(sched.recovery_resets, 0)
                finally:
                    sched.close()

        # Direct scheduler defense-in-depth for requires_f (e.g. native images or direct submit)
        worker = _MockEngineWorker(arch="deepseek41", slots=8, sampling=1, wide_sampling=0)
        sched = server.ContinuousBatchScheduler(worker)
        try:
            req = sched.submit([65, 66], 2, [], requires_f=True)
            kind, payload = req.out_queue.get(timeout=2)
            self.assertEqual(kind, "err")
            self.assertIsInstance(payload, server.UnsupportedInput)
            self.assertEqual(self._sent_cmds(worker), [])
            self.assertEqual(sched.recovery_resets, 0)
        finally:
            sched.close()

        # Single-slot DeepSeek41: constrained JSON still succeeds cleanly!
        worker1 = _MockEngineWorker(
            arch="deepseek41", slots=1, sampling=1, wide_sampling=0, json_schema=1
        )
        handler1, _, _, _, _ = _make_handler_and_pool(worker1)
        status, _, raw, _ = _invoke_http(
            handler1,
            "/v1/chat/completions",
            {
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "return json"}],
                "response_format": {"type": "json_object"},
                "max_tokens": 2,
            },
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
        self.assertIn("J", self._sent_cmds(worker1))
        self.assertIn("F", self._sent_cmds(worker1))

    def test_concurrent_greedy_survivor_unaffected_by_rejected_sampled_requests(self):
        """While a greedy request runs on wide slots, rejected sampled/JSON requests return 400
        with 0 S/F/J sent, 0 worker resets, and the concurrent + follow-up greedy requests succeed."""
        w_started = threading.Event()
        w_release = threading.Event()
        worker = _MockEngineWorker(
            arch="deepseek41",
            slots=8,
            sampling=1,
            wide_sampling=0,
            json_schema=1,
            gate_w_started=w_started,
            gate_w_release=w_release,
        )
        handler, _, _, sched, _ = _make_handler_and_pool(worker, strict_params=False)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                greedy_fut = ex.submit(
                    _invoke_http,
                    handler,
                    "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": "greedy survivor"}],
                        "max_tokens": 2,
                    },
                )
                self.assertTrue(w_started.wait(timeout=3.0), "Greedy wide request did not start WC")

                # Fire sampled non-streaming, sampled streaming, and constrained-JSON while greedy is active!
                for payload in (
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": "bad sampled"}],
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "seed": 42,
                        "max_tokens": 2,
                        "stream": False,
                    },
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": "bad sampled stream"}],
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "seed": 42,
                        "max_tokens": 2,
                        "stream": True,
                    },
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": "bad json"}],
                        "response_format": {"type": "json_object"},
                        "max_tokens": 2,
                        "stream": True,
                    },
                ):
                    st, hdrs, raw, _ = _invoke_http(handler, "/v1/chat/completions", payload)
                    self.assertEqual(st, 400)
                    self.assertEqual(hdrs.get("Content-Type"), "application/json")
                    self.assertEqual(json.loads(raw)["error"]["code"], "unsupported_input")

                # Release the concurrent greedy survivor and verify it completes with HTTP 200.
                w_release.set()
                g_status, _, g_raw, _ = greedy_fut.result(timeout=5.0)
                self.assertEqual(g_status, 200, g_raw.decode("utf-8", errors="replace"))

            # Subsequent greedy request still succeeds on the same worker with zero resets.
            f_status, _, f_raw, _ = _invoke_http(
                handler,
                "/v1/completions",
                {"model": "DeepSeek-V4.1-Flash", "prompt": "aftermath", "max_tokens": 2},
            )
            self.assertEqual(f_status, 200, f_raw.decode("utf-8", errors="replace"))

            cmds = self._sent_cmds(worker)
            self.assertNotIn("S", cmds)
            self.assertNotIn("F", cmds)
            self.assertNotIn("J", cmds)
            self.assertNotIn("R", cmds)
            self.assertEqual(worker.recovery_resets, 0)
            self.assertEqual(sched.recovery_resets, 0)
        finally:
            w_release.set()
            sched.close()

    def test_ollama_anthropic_realtime_and_health_capabilities(self):
        worker = _MockEngineWorker(
            arch="deepseek41", slots=8, sampling=1, wide_sampling=0, json_schema=1
        )
        handler, pool, replica, sched, tok = _make_handler_and_pool(worker, strict_params=False)
        try:
            # /health client_capabilities honestly reports sampling=False and json_schema=False on multi-slot DeepSeek41.
            h_status, _, h_raw, _ = _invoke_http(handler, "/health")
            self.assertEqual(h_status, 200)
            caps = json.loads(h_raw)["client_capabilities"]
            self.assertFalse(caps["sampling"])
            self.assertFalse(caps["json_schema"])

            # Ollama /api/chat & /api/generate with non-greedy options -> 400, 0 S/F sent.
            for path, payload in (
                (
                    "/api/chat",
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                        "options": {"temperature": 0.6, "top_p": 0.95, "seed": 42},
                    },
                ),
                (
                    "/api/generate",
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "prompt": "hi",
                        "stream": False,
                        "options": {"temperature": 0.6},
                    },
                ),
            ):
                st, hdrs, raw, _ = _invoke_http(handler, path, payload)
                with self.subTest(path=path):
                    self.assertEqual(st, 400)
                    self.assertEqual(hdrs.get("Content-Type"), "application/json")
                    self.assertIn("deepseek41", json.loads(raw)["error"])

            # Anthropic /v1/messages with non-greedy sampling -> 400, 0 S/F sent.
            st, hdrs, raw, _ = _invoke_http(
                handler,
                "/v1/messages",
                {
                    "model": "DeepSeek-V4.1-Flash",
                    "max_tokens": 2,
                    "temperature": 0.6,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            self.assertEqual(st, 400)
            self.assertEqual(hdrs.get("Content-Type"), "application/json")
            self.assertEqual(json.loads(raw)["type"], "error")

            # Realtime _RealtimeTurn.generate() rejects non-greedy sampling on multi-slot DeepSeek41!
            binding = (pool, worker, tok, "DeepSeek-V4.1-Flash", ["0"], "", None, "none", -1)
            turn = server._RealtimeTurn(replica, binding, strict_params=False)
            with self.assertRaises(server.UnsupportedInput):
                turn.generate(
                    [{"role": "user", "content": "hello"}],
                    on_text=lambda _: None,
                    on_tx_id=lambda _: None,
                    cancel_event=threading.Event(),
                    sampling={"temperature": 0.6, "top_p": 0.95, "seed": 42},
                    max_tokens=4,
                )

            self.assertEqual(self._sent_cmds(worker), [])
            self.assertEqual(worker.recovery_resets, 0)
            self.assertEqual(sched.recovery_resets, 0)
        finally:
            sched.close()

    def test_other_architectures_exclusive_f_and_muse_ws_remain_untouched(self):
        # 1) Qwen4 slots=8 with sampling=1, wide_sampling=0 STILL executes exclusive S+F cleanly.
        qwen = _MockEngineWorker(
            arch="qwen4exp", slots=8, sampling=1, wide_sampling=0, json_schema=1
        )
        q_handler, _, _, q_sched, _ = _make_handler_and_pool(qwen, strict_params=True)
        try:
            st, _, raw, _ = _invoke_http(
                q_handler,
                "/v1/chat/completions",
                {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.6,
                    "seed": 42,
                    "max_tokens": 2,
                },
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            self.assertIn("S", self._sent_cmds(qwen))
            self.assertIn("F", self._sent_cmds(qwen))
        finally:
            q_sched.close()

        # 2) Muse slots=8 with sampling=0, wide_sampling=1 STILL executes WS natively on wide slots.
        muse = _MockEngineWorker(
            arch="muse-glimmer", slots=8, sampling=0, wide_sampling=1, json_schema=0
        )
        m_handler, _, _, m_sched, _ = _make_handler_and_pool(muse, strict_params=True)
        try:
            st, _, raw, _ = _invoke_http(
                m_handler,
                "/v1/chat/completions",
                {
                    "model": "muse",
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.6,
                    "seed": 42,
                    "max_tokens": 2,
                },
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            self.assertIn("WS", self._sent_cmds(muse))
            self.assertNotIn("F", self._sent_cmds(muse))
        finally:
            m_sched.close()


if __name__ == "__main__":
    unittest.main()
