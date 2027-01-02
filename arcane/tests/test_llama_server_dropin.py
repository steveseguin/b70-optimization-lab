#!/usr/bin/env python3
"""Drop-in llama-server HTTP contract tests + startup OOM/VRAM preflight tests for universal_server.py."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parents[1] / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import universal_server as srv  # noqa: E402


def _write_minimal_gguf(
    path: Path,
    *,
    arch: str = "gemma4",
    block_count: int = 30,
    head_count: int = 16,
    head_count_kv: int | list[int] = 8,
    key_length: int = 512,
    key_length_swa: int = 256,
    sliding_window: int = 1024,
    sliding_window_pattern: list[bool] | list[int] | int | None = None,
    pad_bytes: int = 4096,
) -> None:
    """Build a valid minimal GGUF v3 file with scalar and optional array KV metadata."""
    kvs: list[tuple[str, int, bytes]] = []

    def add_str(k: str, v: str) -> None:
        b = v.encode("utf-8")
        kvs.append((k, 8, struct.pack("<Q", len(b)) + b))

    def add_u32(k: str, v: int) -> None:
        kvs.append((k, 4, struct.pack("<I", v)))

    def add_u32_arr(k: str, vals: list[int]) -> None:
        payload = struct.pack("<IQ", 4, len(vals)) + b"".join(struct.pack("<I", x) for x in vals)
        kvs.append((k, 9, payload))

    def add_bool_arr(k: str, vals: list[bool] | list[int]) -> None:
        payload = struct.pack("<IQ", 7, len(vals)) + bytes(1 if x else 0 for x in vals)
        kvs.append((k, 9, payload))

    add_str("general.architecture", arch)
    add_u32(f"{arch}.block_count", block_count)
    add_u32(f"{arch}.attention.head_count", head_count)
    if isinstance(head_count_kv, list):
        add_u32_arr(f"{arch}.attention.head_count_kv", head_count_kv)
    else:
        add_u32(f"{arch}.attention.head_count_kv", head_count_kv)
    add_u32(f"{arch}.attention.key_length", key_length)
    add_u32(f"{arch}.attention.value_length", key_length)
    if sliding_window > 0:
        add_u32(f"{arch}.attention.sliding_window", sliding_window)
        add_u32(f"{arch}.attention.key_length_swa", key_length_swa)
        add_u32(f"{arch}.attention.value_length_swa", key_length_swa)
    if sliding_window_pattern is not None:
        if isinstance(sliding_window_pattern, list):
            add_bool_arr(f"{arch}.attention.sliding_window_pattern", sliding_window_pattern)
        else:
            add_u32(f"{arch}.attention.sliding_window_pattern", int(sliding_window_pattern))

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kvs)))
    for k, kind, payload in kvs:
        kb = k.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<I", kind))
        buf.extend(payload)
    if len(buf) < pad_bytes:
        buf.extend(b"\x00" * (pad_bytes - len(buf)))
    path.write_bytes(bytes(buf))


class _MockTokenizer:
    def __init__(self) -> None:
        self._vocab = ["<pad>", "Hello", " world", "!", "42"]
        self._id = {w: i for i, w in enumerate(self._vocab)}

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        out: list[int] = []
        for word in text.split(" "):
            if not word:
                continue
            out.append(self._id.get(word, (sum(ord(c) for c in word) % 100) + 10))
        return out or [1]

    def piece_bytes(self, tid: int) -> bytes:
        if 0 <= tid < len(self._vocab):
            return self._vocab[tid].encode("utf-8")
        return f"tok{tid}".encode("utf-8")


class _MockEngine:
    def __init__(self, *, arch: str = "gemma4", slots: int = 4, ctx: int = 4096,
                 supports_logprobs: bool = False) -> None:
        self.arch = arch
        self.slots = slots
        self.ctx = ctx
        self.kv = "q8_0"
        self.mode = "balanced"
        self.tp = 1
        self.mtp = 0
        self.wide_mtp = False
        self.mtp_adaptive = False
        self.mtp_tau = None
        self.mtp_tau_cum = None
        self.spec_kind = "none"
        self.dflash_spec = 0
        self.observed_spec_kind = None
        self.observed_spec_depth = None
        self.draft = ""
        self.vision = ""
        self.ready = True
        self.broken = False
        self.supports_sampling = True
        self.supports_wide_sampling = False
        self.supports_json_schema = False
        self.supports_prefix_ckpt = False
        self.supports_cancel = False
        self.supports_fork_kv = False
        self.supports_kv_layout = False
        self.supports_shm_ring = False
        self.supports_logprobs = supports_logprobs
        self.capabilities = {"logprobs": "1"} if supports_logprobs else {}
        self.lock = threading.Lock()
        self.eos_id = 0
        self.eot_id = 0
        self.last_token_logprobs: list[dict] | None = None
        self.cached_tokens_override: int | None = None

    def generate_with_reason(self, prompt_ids, max_tokens, stop_ids, on_token,
                             cancel_event=None, sampling=None, on_prefill=None, **kwargs):
        if on_prefill is not None:
            on_prefill(len(prompt_ids) if self.cached_tokens_override == -1 else (self.cached_tokens_override or 0))
        emitted = [1, 2, 3][: max(1, min(3, max_tokens))]
        if self.supports_logprobs:
            self.last_token_logprobs = [
                {
                    "token": ["<pad>", "Hello", " world", "!"][t],
                    "logprob": -0.1 * (idx + 1),
                    "top_logprobs": [{"token": ["<pad>", "Hello", " world", "!"][t], "logprob": -0.1 * (idx + 1)}],
                }
                for idx, t in enumerate(emitted)
            ]
        for t in emitted:
            on_token(t)
        return len(emitted), "stop"


class _MockScheduler:
    def __init__(self, worker: _MockEngine) -> None:
        self.worker = worker
        self.wide_sampling_enabled = False

    def stats(self) -> dict[str, int]:
        return {"active_slots": 1, "waiting_requests": 0}

    def generate_with_reason(self, prompt_ids, max_tokens, stop_ids, on_token,
                             cancel_event=None, sampling=None, on_prefill=None, **kwargs):
        return self.worker.generate_with_reason(
            prompt_ids, max_tokens, stop_ids, on_token,
            cancel_event=cancel_event, sampling=sampling, on_prefill=on_prefill, **kwargs,
        )

    def slot_states(self, *, model_name: str = "", replica_index: int = 0, id_offset: int = 0):
        return [
            {
                "id": id_offset + s,
                "id_task": s if s == 0 else -1,
                "n_ctx": self.worker.ctx,
                "speculative": False,
                "is_processing": s == 0,
                "state": 1 if s == 0 else 0,
                "pos": 128 if s == 0 else 0,
                "phase": "decode" if s == 0 else "idle",
                "generated_tokens": 12 if s == 0 else 0,
                "replica": replica_index,
                "model": model_name,
                "params": {"n_predict": 256 if s == 0 else -1},
            }
            for s in range(self.worker.slots)
        ]


class _MockPool:
    def __init__(self, engine: _MockEngine, *, with_scheduler: bool = True) -> None:
        self.engine = engine
        self.lock = threading.Lock()
        sched = _MockScheduler(engine) if with_scheduler else None
        self.primary = srv.ReplicaWorker(index=0, card_spec="0", engine=engine, scheduler=sched)
        self.replicas = [self.primary]

    def acquire(self, *args, **kwargs):
        self.primary.in_flight += 1
        return self.primary

    def release(self, replica, gen_tokens=0):
        replica.in_flight = max(0, replica.in_flight - 1)
        replica.tokens_generated += gen_tokens

    def remember_prompt(self, *args, **kwargs):
        pass

    def health_summary(self):
        return {
            "capabilities": {"vision": False, "audio_input": False},
            "replicas": 1,
            "ready_replicas": 1,
            "total_slots": self.engine.slots,
            "in_flight": self.primary.in_flight,
            "continuous_batching": self.primary.scheduler is not None,
            "replica_status": [{"index": 0, "ready": True, "slots": self.engine.slots}],
        }

    def slots_snapshot(self, model_name: str = ""):
        return srv.ReplicaPool.slots_snapshot(self, model_name=model_name)


def _start_test_server(engine: _MockEngine, *, strict_params: bool = False, with_scheduler: bool = True):
    tok = _MockTokenizer()
    pool = _MockPool(engine, with_scheduler=with_scheduler)
    handler_cls = srv.make_http_handler(
        pool=pool,
        tok=tok,
        tok_mode="mock",
        model_name="gemma-4-26b-test",
        card_groups=["0"],
        default_card=0,
        strict_params=strict_params,
    )
    server = srv.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port, t


def _http_json(port: int, method: str, path: str, body: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        headers = {"Content-Type": "application/json", "Content-Length": str(len(raw))} if body is not None else {}
        conn.request(method, path, body=raw if body is not None else None, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


class TestLlamaServerDropInHttp(unittest.TestCase):
    def test_slots_endpoint_returns_live_slot_telemetry(self) -> None:
        eng = _MockEngine(slots=4, ctx=4096)
        server, port, th = _start_test_server(eng)
        try:
            status, _, data = _http_json(port, "GET", "/slots")
            self.assertEqual(status, 200)
            slots = json.loads(data)
            self.assertIsInstance(slots, list)
            self.assertEqual(len(slots), 4)
            self.assertEqual(slots[0]["id"], 0)
            self.assertTrue(slots[0]["is_processing"])
            self.assertEqual(slots[0]["state"], 1)
            self.assertEqual(slots[0]["n_ctx"], 4096)
            self.assertEqual(slots[0]["pos"], 128)
            self.assertEqual(slots[0]["model"], "gemma-4-26b-test")
            self.assertFalse(slots[1]["is_processing"])
            self.assertEqual(slots[1]["state"], 0)
            self.assertEqual(slots[1]["id_task"], -1)
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_tokenize_endpoint_plain_and_with_pieces(self) -> None:
        eng = _MockEngine()
        server, port, th = _start_test_server(eng)
        try:
            status, _, data = _http_json(port, "POST", "/tokenize", {"content": "Hello 42"})
            self.assertEqual(status, 200)
            doc = json.loads(data)
            self.assertEqual(doc["tokens"], [1, 4])

            status, _, data = _http_json(port, "POST", "/tokenize", {"text": "Hello 42", "with_pieces": True})
            self.assertEqual(status, 200)
            doc = json.loads(data)
            self.assertEqual(doc["tokens"], [{"id": 1, "piece": "Hello"}, {"id": 4, "piece": "42"}])

            status, _, _ = _http_json(port, "POST", "/tokenize", {"content": 12345})
            self.assertEqual(status, 400)
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_apply_template_endpoint(self) -> None:
        eng = _MockEngine(arch="gemma4")
        server, port, th = _start_test_server(eng)
        try:
            status, _, data = _http_json(port, "POST", "/apply-template", {
                "messages": [{"role": "user", "content": "Say hi"}],
                "add_generation_prompt": True,
            })
            self.assertEqual(status, 200)
            doc = json.loads(data)
            self.assertIn("Say hi", doc["prompt"])
            self.assertTrue(doc["prompt"].endswith("<|turn>model\n") or "model" in doc["prompt"])

            status, _, data2 = _http_json(port, "POST", "/apply-template", {
                "messages": [{"role": "user", "content": "Say hi"}],
                "add_generation_prompt": False,
            })
            self.assertEqual(status, 200)
            doc2 = json.loads(data2)
            self.assertFalse(doc2["prompt"].endswith("<|turn>model\n"))

            status, _, _ = _http_json(port, "POST", "/apply-template", {"messages": "not-a-list"})
            self.assertEqual(status, 400)
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_props_cors_headers_and_qwen4_apply_template_no_gen_prompt(self) -> None:
        eng = _MockEngine(arch="qwen4exp", slots=12, ctx=4096)
        server, port, th = _start_test_server(eng)
        try:
            # 1) GET /props drop-in llama-server endpoint
            status, hdrs, data = _http_json(port, "GET", "/props")
            self.assertEqual(status, 200)
            props = json.loads(data)
            self.assertEqual(props["total_slots"], 12)
            self.assertEqual(props["default_generation_settings"]["n_ctx"], 4096)
            self.assertEqual(props["model_alias"], "gemma-4-26b-test")
            self.assertIn("modalities", props)
            hdrs_low = {k.lower(): v for k, v in hdrs.items()}
            self.assertIn("X-Client-Request-Id", hdrs_low.get("access-control-allow-headers", ""))
            self.assertIn("X-Request-Id", hdrs_low.get("access-control-allow-headers", ""))
            self.assertIn("X-Request-Id", hdrs_low.get("access-control-expose-headers", ""))

            # 2) Qwen4 /apply-template add_generation_prompt=false strips assistant + <think></think> tail
            status, _, data_q = _http_json(port, "POST", "/apply-template", {
                "messages": [{"role": "user", "content": "Hello Qwen4"}],
                "add_generation_prompt": False,
            })
            self.assertEqual(status, 200)
            prompt_q = json.loads(data_q)["prompt"]
            self.assertIn("Hello Qwen4", prompt_q)
            self.assertNotIn("<|im_start|>assistant", prompt_q)
            self.assertNotIn("<think>", prompt_q)

            # 3) 100% cache hit (prompt_n == 0) still emits prompt_per_second & prompt_per_token_ms in SSE timings
            # AND SSE with logprobs=true surfaces x_arcane_warning when logprobs=0!
            eng.cached_tokens_override = -1
            status, _, raw_sse = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "gemma-4-26b-test",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
                "logprobs": True,
                "stream_options": {"include_usage": True},
            })
            self.assertEqual(status, 200)
            events = [json.loads(line[6:]) for line in raw_sse.decode("utf-8").splitlines()
                      if line.startswith("data: ") and line != "data: [DONE]"]
            final_ev = events[-1]
            self.assertEqual(final_ev["timings"]["prompt_n"], 0)
            self.assertIn("prompt_per_second", final_ev["timings"])
            self.assertIn("prompt_per_token_ms", final_ev["timings"])
            self.assertIn("logprobs", final_ev.get("x_arcane_warning", ""))
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_chat_and_completions_timings_and_logprobs_honest_null_and_supported(self) -> None:
        # 1) Engine without logprobs=1: emits timings + honest logprobs=null + warning (or 400 if strict)
        eng = _MockEngine(supports_logprobs=False)
        server, port, th = _start_test_server(eng, strict_params=False)
        try:
            status, hdrs, data = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "gemma-4-26b-test",
                "messages": [{"role": "user", "content": "Hello"}],
                "logprobs": True,
                "top_logprobs": 2,
            })
            self.assertEqual(status, 200)
            doc = json.loads(data)
            self.assertIn("timings", doc)
            self.assertIn("prompt_n", doc["timings"])
            self.assertEqual(doc["timings"]["predicted_n"], 3)
            self.assertIn("logprobs", doc["choices"][0])
            self.assertIsNone(doc["choices"][0]["logprobs"])
            warn = {k.lower(): v for k, v in hdrs.items()}.get("x-arcane-warning", "")
            self.assertIn("logprobs", warn)

            # Invalid top_logprobs without logprobs=true -> 400
            status, _, _ = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "gemma-4-26b-test",
                "messages": [{"role": "user", "content": "Hello"}],
                "top_logprobs": 3,
            })
            self.assertEqual(status, 400)

            # Streaming SSE final event includes timings
            status, _, raw_sse = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "gemma-4-26b-test",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            })
            self.assertEqual(status, 200)
            events = [json.loads(line[6:]) for line in raw_sse.decode("utf-8").splitlines()
                      if line.startswith("data: ") and line != "data: [DONE]"]
            self.assertTrue(any("timings" in ev for ev in events))
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

        # 2) Strict mode refuses unsupported logprobs cleanly (400 unsupported_input)
        eng_s = _MockEngine(supports_logprobs=False)
        server_s, port_s, th_s = _start_test_server(eng_s, strict_params=True)
        try:
            status, _, data = _http_json(port_s, "POST", "/v1/chat/completions", {
                "model": "gemma-4-26b-test",
                "messages": [{"role": "user", "content": "Hello"}],
                "logprobs": True,
            })
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(data)["error"].get("code"), "unsupported_input")
        finally:
            server_s.shutdown()
            server_s.server_close()
            th_s.join(timeout=2)

        # 3) Engine with supports_logprobs=True returns exact OpenAI logprobs schema on chat & completions
        eng_lp = _MockEngine(supports_logprobs=True)
        server_lp, port_lp, th_lp = _start_test_server(eng_lp)
        try:
            status, _, data = _http_json(port_lp, "POST", "/v1/chat/completions", {
                "model": "gemma-4-26b-test",
                "messages": [{"role": "user", "content": "Hello"}],
                "logprobs": True,
                "top_logprobs": 1,
            })
            self.assertEqual(status, 200)
            lp = json.loads(data)["choices"][0]["logprobs"]
            self.assertIsInstance(lp, dict)
            self.assertEqual(len(lp["content"]), 3)
            self.assertEqual(lp["content"][0]["token"], "Hello")
            self.assertAlmostEqual(lp["content"][0]["logprob"], -0.1, places=5)

            status, _, data_c = _http_json(port_lp, "POST", "/v1/completions", {
                "model": "gemma-4-26b-test",
                "prompt": "Hello",
                "logprobs": 1,
            })
            self.assertEqual(status, 200)
            doc_c = json.loads(data_c)
            self.assertIn("timings", doc_c)
            self.assertEqual(doc_c["choices"][0]["logprobs"]["tokens"], ["Hello", " world", "!"])
        finally:
            server_lp.shutdown()
            server_lp.server_close()
            th_lp.join(timeout=2)


class TestStartupOomDiagnosticsAndVramPreflight(unittest.TestCase):
    def test_startup_oom_reaps_rc_and_includes_stderr_tail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_engine = Path(td) / "oom_engine.py"
            fake_engine.write_text(
                "import sys, time\n"
                "sys.stderr.write('[Gemma4] allocating 5.48 GiB KV cache\\n')\n"
                "sys.stderr.write('ERROR: ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY failed to allocate VRAM\\n')\n"
                "sys.stderr.flush()\n"
                "sys.stdout.close()\n"
                "time.sleep(0.05)\n"
                "sys.exit(137)\n",
                encoding="utf-8",
            )
            fake_model = Path(td) / "stub.gguf"
            fake_model.write_bytes(b"stub")

            err_capture = io.StringIO()
            with contextlib.redirect_stderr(err_capture):
                with self.assertRaises(RuntimeError) as ctx:
                    srv.EngineWorker(
                        engine_bin=sys.executable,
                        gguf=str(fake_model),
                        card=0,
                        cards="",
                        ctx=4096,
                        kv="q8_0",
                        slots=12,
                        on_card="",
                    )
            # Direct EngineWorker invoked python with --model etc.; test with real subprocess exiting 137:
            self.assertNotIn("rc=None", str(ctx.exception))

            # Now test exact OOM stderr classification with real subprocess running fake_engine
            real_popen = srv.subprocess.Popen

            def _spawn_fake(cmd, **kwargs):
                return real_popen([sys.executable, str(fake_engine)], **kwargs)

            err_capture2 = io.StringIO()
            with mock.patch.object(srv.subprocess, "Popen", side_effect=_spawn_fake), \
                 contextlib.redirect_stderr(err_capture2):
                with self.assertRaises(RuntimeError) as ctx2:
                    srv.EngineWorker(
                        engine_bin="fake_b70_engine",
                        gguf=str(fake_model),
                        card=0,
                        cards="",
                        ctx=4096,
                        kv="q8_0",
                        slots=12,
                        on_card="",
                    )
            msg = str(ctx2.exception)
            self.assertIn("rc=137", msg)
            self.assertNotIn("rc=None", msg)
            self.assertIn("reason=out_of_vram", msg)
            self.assertIn("ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY", msg)

    def test_vram_preflight_models_gemma4_26b_swa_waste_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "gemma4-26b-geom.gguf"
            # Gemma-4 26B geometry: 30 layers (25 SWA W=1024 hd=256 kv_heads=8, 5 global hd=512 kv_heads=2)
            kv_heads = [2 if (i + 1) % 6 == 0 else 8 for i in range(30)]
            _write_minimal_gguf(
                gguf,
                arch="gemma4",
                block_count=30,
                head_count=16,
                head_count_kv=kv_heads,
                key_length=512,
                key_length_swa=256,
                sliding_window=1024,
                sliding_window_pattern=[(i + 1) % 6 != 0 for i in range(30)],
            )
            est = srv.estimate_model_vram_budget(gguf, ctx=4096, slots=12, kv="q8_0", tp=1, swa_ring=False)
            self.assertIsNotNone(est)
            assert est is not None
            self.assertEqual(est["swa_owner_layers"], 25)
            self.assertEqual(est["global_owner_layers"], 5)
            # 25 SWA * 8 kv_heads * 512 elems * 1.0625 B * 49152 pos = ~4.98 GiB; global = ~0.50 GiB -> ~5.48 GiB
            self.assertGreater(est["kv_gib"], 5.2)
            self.assertLess(est["kv_gib"], 5.8)
            self.assertGreater(est["swa_linear_waste_gib"], 3.4)
            self.assertLess(est["swa_linear_waste_gib"], 3.9)

            # Fail closed when budget is below required_per_card_gib
            with self.assertRaises(srv.VramBudgetExceededError) as cm:
                srv.check_vram_budget(gguf, ctx=4096, slots=12, kv="q8_0", tp=1, vram_budget_gib=4.0)
            self.assertIn("Pre-load VRAM budget exceeded", str(cm.exception))
            self.assertIn("SWA linear allocation", str(cm.exception))
            # Default 512 MiB (0.5 GiB) B70_MEM_RESERVE_MB headroom leaves 5 fitting slots here, not 6.
            self.assertEqual(cm.exception.estimate["max_fitting_slots"], 5)

            # EngineWorker refuses BEFORE calling subprocess.Popen when B70_VRAM_BUDGET_MIB is too small
            with mock.patch.object(srv.subprocess, "Popen") as popen_mock:
                with self.assertRaises(srv.VramBudgetExceededError):
                    srv.EngineWorker(
                        engine_bin="fake_b70_engine",
                        gguf=str(gguf),
                        card=0,
                        cards="",
                        ctx=4096,
                        kv="q8_0",
                        slots=12,
                        on_card="",
                        env_override={"B70_VRAM_BUDGET_MIB": "3072"},
                    )
                popen_mock.assert_not_called()

    def test_vram_preflight_supports_safetensors_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "qwen4-st"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(json.dumps({
                "model_type": "qwen4exp",
                "num_hidden_layers": 40,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "hidden_size": 4096,
                "head_dim": 128,
            }), encoding="utf-8")
            (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"\x00" * (2 * 1024 * 1024))
            (model_dir / "model-00002-of-00002.safetensors").write_bytes(b"\x00" * (2 * 1024 * 1024))
            est = srv.estimate_model_vram_budget(model_dir, ctx=4096, slots=12, kv="q8_0", tp=1)
            self.assertIsNotNone(est)
            assert est is not None
            self.assertEqual(est["arch"], "qwen4exp")
            self.assertEqual(est["layers"], 40)
            self.assertGreater(est["kv_gib"], 1.5)
            with self.assertRaises(srv.VramBudgetExceededError):
                srv.check_vram_budget(model_dir, ctx=4096, slots=12, kv="q8_0", tp=1, vram_budget_gib=1.0)

    def test_wide_slot_llama_timings_reports_nonzero_predicted_per_second(self) -> None:
        # Direct unit check: wide-slot (native_prefill=False) uses (eval_count - 1) over (last_token - first_token).
        clk = srv._GenerationClock(1_000_000_000)
        clk.gen_start = 1_000_000_000
        clk.first_token = 1_100_000_000  # 100 ms TTFT
        clk.last_token = 1_200_000_000   # 100 ms across 4 post-first intervals (eval_count=5 -> 40 tok/s)
        clk.timed_tokens = 5
        clk.end = 1_210_000_000
        t_wide = srv._llama_timings_obj(clk, prompt_tokens=10, eval_count=5, cached_tokens=0, native_prefill=False)
        self.assertAlmostEqual(t_wide["prompt_ms"], 100.0, places=3)
        self.assertAlmostEqual(t_wide["predicted_ms"], 100.0, places=3)
        self.assertAlmostEqual(t_wide["predicted_per_token_ms"], 25.0, places=3)
        self.assertAlmostEqual(t_wide["predicted_per_second"], 40.0, places=3)

        # Single-token wide-slot response stays honestly 0.0 (no inter-token interval to divide).
        clk1 = srv._GenerationClock(1_000_000_000)
        clk1.gen_start = 1_000_000_000
        clk1.first_token = 1_100_000_000
        clk1.last_token = 1_100_000_000
        clk1.timed_tokens = 1
        clk1.end = 1_105_000_000
        t_one = srv._llama_timings_obj(clk1, prompt_tokens=10, eval_count=1, cached_tokens=0, native_prefill=False)
        self.assertEqual(t_one["predicted_ms"], 0.0)
        self.assertEqual(t_one["predicted_per_second"], 0.0)

        # End-to-end HTTP check with wide replica (replica.scheduler is not None): non-zero predicted_per_second.
        eng = _MockEngine(supports_logprobs=False)
        orig_gen = eng.generate_with_reason

        def _spaced_gen(prompt_ids, max_tokens, stop_ids, on_token, **kwargs):
            def _slow_on_token(tid: int) -> None:
                time.sleep(0.004)
                on_token(tid)
            return orig_gen(prompt_ids, max_tokens, stop_ids, _slow_on_token, **kwargs)

        eng.generate_with_reason = _spaced_gen  # type: ignore[method-assign]
        server, port, th = _start_test_server(eng, strict_params=False)
        try:
            # _start_test_server uses _MockPool(with_scheduler=True) so native_prefill=False (wide-slot path).
            status, _, data = _http_json(port, "POST", "/v1/chat/completions", {
                "model": "gemma-4-26b-test",
                "messages": [{"role": "user", "content": "Hello wide slot"}],
            })
            self.assertEqual(status, 200)
            doc = json.loads(data)
            timings = doc["timings"]
            self.assertEqual(timings["predicted_n"], 3)
            self.assertGreater(timings["predicted_ms"], 0.0)
            self.assertGreater(timings["predicted_per_second"], 0.0)
            self.assertGreater(timings["predicted_per_token_ms"], 0.0)
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=2)

    def test_single_slot_and_wide_slot_one_token_timings_zero_rate_and_post_first_accuracy(self) -> None:
        # 1) Single-slot (native_prefill=True) with eval_count=1 and tiny 0.03 ms pipe read gap:
        #    MUST report 0.0 (never 1 * 1000 / 0.03 = 33,333 tok/s!).
        clk_s1 = srv._GenerationClock(1_000_000_000)
        clk_s1.gen_start = 1_000_000_000
        clk_s1.prefill_end = 1_100_000_000
        clk_s1.first_token = 1_100_030_000  # 0.03 ms pipe read latency
        clk_s1.last_token = 1_100_030_000
        clk_s1.timed_tokens = 1
        clk_s1.end = 1_100_200_000
        t_s1 = srv._llama_timings_obj(clk_s1, prompt_tokens=91, eval_count=1, cached_tokens=0, native_prefill=True)
        self.assertEqual(t_s1["predicted_n"], 1)
        self.assertEqual(t_s1["predicted_ms"], 0.0)
        self.assertEqual(t_s1["predicted_per_token_ms"], 0.0)
        self.assertEqual(t_s1["predicted_per_second"], 0.0)
        self.assertAlmostEqual(t_s1["prompt_ms"], 100.0, places=3)

        # 2) Wide-slot (native_prefill=False) with eval_count=1: also strictly 0.0.
        t_w1 = srv._llama_timings_obj(clk_s1, prompt_tokens=91, eval_count=1, cached_tokens=0, native_prefill=False)
        self.assertEqual(t_w1["predicted_ms"], 0.0)
        self.assertEqual(t_w1["predicted_per_token_ms"], 0.0)
        self.assertEqual(t_w1["predicted_per_second"], 0.0)

        # 3) Single-slot eval_count=2 without receipt uses (eval_count - 1 = 1) over (last_token - first_token).
        clk_s2 = srv._GenerationClock(1_000_000_000)
        clk_s2.gen_start = 1_000_000_000
        clk_s2.prefill_end = 1_100_000_000
        clk_s2.first_token = 1_100_050_000
        clk_s2.last_token = 1_120_050_000  # 20 ms for 1 post-first decode step -> 50 tok/s
        clk_s2.timed_tokens = 2
        clk_s2.end = 1_121_000_000
        t_s2 = srv._llama_timings_obj(clk_s2, prompt_tokens=10, eval_count=2, cached_tokens=0, native_prefill=True)
        self.assertAlmostEqual(t_s2["predicted_ms"], 20.0, places=3)
        self.assertAlmostEqual(t_s2["predicted_per_token_ms"], 20.0, places=3)
        self.assertAlmostEqual(t_s2["predicted_per_second"], 50.0, places=3)

        # 4) Single-slot eval_count=5 WITH observer receipt uses @@FED wall ms & @@DONE wall ms / (eval_count - 1).
        obs = type("_FakeObs", (), {"receipt": (b"@@FED 10 99 12.5", 99, [b"@@DONE", b"5", b"100.0"])})()
        clk_s5 = srv._GenerationClock(1_000_000_000)
        clk_s5.gen_start = 1_000_000_000
        clk_s5.prefill_end = 1_100_000_000
        clk_s5.first_token = 1_100_050_000
        clk_s5.last_token = 1_210_050_000
        clk_s5.timed_tokens = 5
        clk_s5.end = 1_211_000_000
        t_s5 = srv._llama_timings_obj(
            clk_s5, prompt_tokens=10, eval_count=5, cached_tokens=0, native_prefill=True, observer=obs,
        )
        self.assertAlmostEqual(t_s5["prompt_ms"], 12.5, places=3)
        self.assertAlmostEqual(t_s5["predicted_ms"], 100.0, places=3)
        self.assertAlmostEqual(t_s5["predicted_per_token_ms"], 25.0, places=3)
        self.assertAlmostEqual(t_s5["predicted_per_second"], 40.0, places=3)

        # 5) End-to-end HTTP checks on BOTH single-slot (with_scheduler=False) and wide-slot (with_scheduler=True):
        #    1-token response -> predicted_per_second == 0.0; 3-token single-slot -> positive accurate rate.
        for with_sched in (False, True):
            with self.subTest(with_scheduler=with_sched):
                eng_1 = _MockEngine(supports_logprobs=False)

                def _one_tok_gen(prompt_ids, max_tokens, stop_ids, on_token, on_prefill=None, **kwargs):
                    if on_prefill is not None:
                        on_prefill(0)
                    on_token(1)
                    return 1, "stop"

                eng_1.generate_with_reason = _one_tok_gen  # type: ignore[method-assign]
                server_1, port_1, th_1 = _start_test_server(eng_1, with_scheduler=with_sched)
                try:
                    status, _, data = _http_json(port_1, "POST", "/v1/chat/completions", {
                        "model": "gemma-4-26b-test",
                        "messages": [{"role": "user", "content": "Say red"}],
                        "max_tokens": 1,
                    })
                    self.assertEqual(status, 200)
                    timings = json.loads(data)["timings"]
                    self.assertEqual(timings["predicted_n"], 1)
                    self.assertEqual(timings["predicted_ms"], 0.0)
                    self.assertEqual(timings["predicted_per_token_ms"], 0.0)
                    self.assertEqual(timings["predicted_per_second"], 0.0)
                finally:
                    server_1.shutdown()
                    server_1.server_close()
                    th_1.join(timeout=2)

        eng_3 = _MockEngine(supports_logprobs=False)

        def _three_tok_gen(prompt_ids, max_tokens, stop_ids, on_token, on_prefill=None, **kwargs):
            if on_prefill is not None:
                on_prefill(0)
            for tid in (1, 2, 3):
                time.sleep(0.005)
                on_token(tid)
            return 3, "stop"

        eng_3.generate_with_reason = _three_tok_gen  # type: ignore[method-assign]
        server_3, port_3, th_3 = _start_test_server(eng_3, with_scheduler=False)
        try:
            status, _, data = _http_json(port_3, "POST", "/v1/chat/completions", {
                "model": "gemma-4-26b-test",
                "messages": [{"role": "user", "content": "Say three words"}],
            })
            self.assertEqual(status, 200)
            timings = json.loads(data)["timings"]
            self.assertEqual(timings["predicted_n"], 3)
            self.assertGreater(timings["predicted_ms"], 0.0)
            self.assertGreater(timings["predicted_per_second"], 0.0)
            self.assertGreater(timings["predicted_per_token_ms"], 0.0)
        finally:
            server_3.shutdown()
            server_3.server_close()
            th_3.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
