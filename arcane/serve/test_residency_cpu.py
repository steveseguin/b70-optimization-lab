"""CPU-only tests for Wave-P1C studio residency, lanes, budgets, PNA/CORS and pairing auth.

Runs with stdlib only (zero GPU, zero third-party packages) in a few seconds.
"""
from __future__ import annotations

import contextlib
import http.client
import inspect
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

# Ensure sibling imports work whether invoked as a script, by file path or as a package module.
_SERVE_DIR = str(Path(__file__).resolve().parent)
if _SERVE_DIR not in sys.path:
    sys.path.insert(0, _SERVE_DIR)

if __package__:
    from . import residency as res
else:
    import residency as res


class FakeTok:
    """Minimal tokenizer for CPU HTTP generation through universal_server."""

    TOKEN_ID = 4242

    def encode(self, text, parse_special=True, **kwargs):
        n = max(1, min(len(str(text)), 32))
        return list(range(1, n + 1))

    def piece_bytes(self, tid):
        return b"ok" if tid == self.TOKEN_ID else b"x"

    def piece_json_bytes(self, tid):
        return b'"ok"' if tid == self.TOKEN_ID else b'"x"'


class FakeReplica:
    def __init__(self, engine):
        self.index = 0
        self.engine = engine
        self.scheduler = None
        self.in_flight = 0
        self.image_lock = threading.Lock()

    def generate_with_reason(self, prompt_ids, max_tokens, stop_ids, on_token, **kwargs):
        on_prefill = kwargs.get("on_prefill")
        if callable(on_prefill):
            on_prefill(None)
        on_token(FakeTok.TOKEN_ID)
        return 1, "stop"


class FakePool:
    """Minimal stand-in for universal_server.ReplicaPool."""

    def __init__(self, model_id: str, ctx: int = 4096):
        self.model_id = model_id
        self.closed = False
        self.retired = False
        self.close_calls = 0
        self.released: list[tuple[object, int | None]] = []
        self._in_flight = 0
        eng = SimpleNamespace(
            arch="qwen4",
            native_text_chat="",
            slots=1,
            supports_sampling=False,
            supports_wide_sampling=False,
            supports_json_schema=False,
            ctx=ctx,
            eos_id=-1,
            eot_id=-1,
            has_native_ctx=True,
            vision="",
            capabilities={},
            model_path=f"/nonexistent/{model_id}.gguf",
        )
        self.primary = FakeReplica(eng)
        self.primary.card_spec = "0"
        self.replicas = [self.primary]

    def close(self):
        self.closed = True
        self.close_calls += 1

    def acquire(self, *args, **kwargs):
        self._in_flight += 1
        return self.primary

    def release(self, replica, gen_tokens=None):
        self._in_flight = max(0, self._in_flight - 1)
        self.released.append((replica, gen_tokens))

    def remember_prompt(self, *args, **kwargs):
        return None

    def all_retired(self):
        return self.retired

    def health_summary(self):
        return {"ready": not self.closed, "replicas": 1}


def make_lane_policy(**overrides) -> res.LanePolicy:
    kwargs = dict(
        ranks={"interactive": 0, "translation": 1, "background": 2},
        aging_s={"interactive": 0.0, "translation": 10.0, "background": 30.0},
        reserve_slots={"background": 2},
    )
    kwargs.update(overrides)
    return res.LanePolicy(**kwargs)


def make_spec(model_id: str, roles=(), **overrides) -> res.ModelSpec:
    kwargs = dict(
        id=model_id,
        roles=tuple(roles),
        kind="llm",
        model_path=f"/nonexistent/{model_id}.gguf",
        card="0",
        ctx=4096,
        slots=1,
        vram_est_mib=4000,
        host_ram_est_mib=512,
    )
    kwargs.update(overrides)
    return res.ModelSpec(**kwargs)


def make_config(models, *, budget=None, cors=None, lanes=None, auth=None) -> res.StudioConfig:
    return res.StudioConfig(
        version=1,
        host="127.0.0.1",
        port=18001,
        auth=auth if auth is not None else res.AuthConfig(token_env="ARCANE_TEST_UNUSED_ENV"),
        cors=cors if cors is not None else res.CorsConfig(
            origins=("https://socialstream.ninja",), allow_private_network=True
        ),
        budget=budget if budget is not None else res.BudgetConfig(),
        lanes=lanes if lanes is not None else make_lane_policy(),
        models=tuple(models),
    )


class SpawnRecorder:
    """Injectable spawn_fn returning metadata dicts; records every FakePool created."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pools: list[FakePool] = []
        self.specs: list[str] = []
        self.active = 0
        self.max_active = 0

    def __call__(self, spec):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.specs.append(spec.id)
        try:
            pool = FakePool(spec.id, ctx=spec.ctx)
            with self.lock:
                self.pools.append(pool)
            return {
                "pool": pool,
                "tok": FakeTok(),
                "chat_template": "",
                "active_dialect": "none",
                "active_framing": "",
                "measured_vram_mib": spec.vram_est_mib,
                "tag_details": {
                    "id": spec.id, "family": "cached-family", "format": "gguf",
                    "marker": f"cached-{spec.id}",
                },
                "native_ctx_len": spec.ctx,
            }
        finally:
            with self.lock:
                self.active -= 1

    def pool_for(self, model_id: str) -> FakePool:
        for pool in reversed(self.pools):
            if pool.model_id == model_id:
                return pool
        raise AssertionError(f"no pool spawned for {model_id}")


def make_registry(models, spawn=None, *, budget=None, clock_fn=time.monotonic,
                  mem_available_mib_fn=None, vram_free_mib_fn=None) -> res.ModelRegistry:
    cfg = make_config(models, budget=budget)
    reg = res.ModelRegistry(
        cfg,
        spawn or SpawnRecorder(),
        mem_available_mib_fn=mem_available_mib_fn or (lambda: 200_000),
        vram_free_mib_fn=vram_free_mib_fn,
        clock_fn=clock_fn,
    )
    return reg


def make_gate(policy: res.LanePolicy | None = None, clock_fn=None) -> res.PriorityLaneGate:
    """Construct PriorityLaneGate tolerating keyword naming differences."""
    policy = policy or make_lane_policy()
    sig = inspect.signature(res.PriorityLaneGate.__init__)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    kwargs = {}
    args = []
    named_mapping = {
        "policy": policy,
        "lane_policy": policy,
        "lanes": policy,
        "config": policy,
        "ranks": policy.ranks,
        "aging_s": policy.aging_s,
        "reserve_slots": policy.reserve_slots,
    }
    if clock_fn is not None:
        named_mapping["clock_fn"] = clock_fn
    for p in params:
        if p.name in named_mapping:
            kwargs[p.name] = named_mapping[p.name]
        elif p.default is inspect.Parameter.empty and p.kind in (
            inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
        ):
            args.append(policy)
    return res.PriorityLaneGate(*args, **kwargs)


def _header(headers: dict, name: str):
    """Case-insensitive lookup in a header mapping."""
    lowered = name.lower()
    for k, v in headers.items():
        if k.lower() == lowered:
            return v
    return None


def _release_gate(gate: res.PriorityLaneGate, handle=None) -> None:
    if handle is not None:
        gate.release(handle)
    else:
        gate.release()


def _wait_until(predicate, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        threading.Event().wait(0.002)
    return bool(predicate())


def _wait_for_waiters(gate: res.PriorityLaneGate, count: int, timeout_s: float = 3.0) -> None:
    if not _wait_until(lambda: gate.waiting >= count, timeout_s):
        raise AssertionError(f"expected >= {count} queued lane waiters, got {gate.waiting}")


def _server_module():
    if __package__:
        from . import universal_server as server
    else:
        import universal_server as server
    return server


class StudioHttpServer:
    """Ephemeral localhost HTTP server around a ModelRegistry with FakePool workers."""

    def __init__(self, testcase: unittest.TestCase, models, *, spawn=None, token="studio-test-token-0123456789",
                 cors=None, budget=None, model_name="muse-main", extra_kwargs=None):
        self.server_mod = _server_module()
        self.token = token
        self.auth = res.AuthConfig(
            token=token, token_env="ARCANE_P1C_TEST_UNUSED_ENV",
            exempt_paths=("/health", "/api/version"),
        )
        self.cors = cors if cors is not None else res.CorsConfig(
            origins=("https://socialstream.ninja",), allow_private_network=True
        )
        self.cfg = make_config(models, budget=budget, cors=cors, auth=self.auth)
        self.spawn = spawn or SpawnRecorder()
        self.reg = res.ModelRegistry(
            self.cfg, self.spawn, mem_available_mib_fn=lambda: 200_000
        )
        testcase.addCleanup(self.reg.close)

        kwargs = dict(
            pool=self.reg,
            tok=None,
            tok_mode="native",
            model_name=model_name,
            card_groups=["0"],
            default_card=0,
            registry=self.reg,
            cors_config=self.cors,
            allow_private_network=self.cors.allow_private_network,
            auth_token=token,
            auth_exempt_paths=self.auth.exempt_paths,
        )
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        handler = self.server_mod.make_http_handler(**kwargs)
        self.httpd = self.server_mod.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()

        def cleanup_http():
            self.httpd.shutdown()
            self.thread.join(timeout=3.0)
            self.httpd.server_close()

        testcase.addCleanup(cleanup_http)

    @property
    def address(self):
        return self.httpd.server_address

    def request(self, method: str, path: str, body=None, headers=None, *, auth: bool = True):
        hdrs = dict(headers or {})
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8") if isinstance(body, (dict, list)) else body
            hdrs.setdefault("Content-Type", "application/json")
        if auth and self.token:
            hdrs.setdefault("Authorization", f"Bearer {self.token}")
        with contextlib.closing(
            http.client.HTTPConnection(*self.address, timeout=5.0)
        ) as conn:
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw

    def json_request(self, method: str, path: str, body=None, headers=None, *, auth: bool = True):
        status, hdrs, raw = self.request(method, path, body, headers, auth=auth)
        data = json.loads(raw) if raw else {}
        return status, hdrs, data

    def raw_without_body(self, method: str, path: str, content_length: int = 65536) -> str:
        sock = socket.create_connection(self.address, timeout=4.0)
        try:
            raw = (
                f"{method} {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {content_length}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(raw)
            first = b""
            while b"\r\n" not in first:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                first += chunk
            return first.split(b"\r\n", 1)[0].decode("latin-1")
        finally:
            sock.close()


class ResidencyAliasAndMemTests(unittest.TestCase):
    def test_1_alias_routing_and_latest_stripping(self):
        models = [
            make_spec("muse-main", roles=("main",), pin=True),
            make_spec("qwen-fast", roles=("fast", "translator"), default_lane="translation"),
        ]
        reg = make_registry(models)
        self.addCleanup(reg.close)

        self.assertEqual(reg.resolve("muse-main").spec.id, "muse-main")
        self.assertEqual(reg.resolve("qwen-fast").spec.id, "qwen-fast")
        self.assertEqual(reg.resolve("main").spec.id, "muse-main")
        self.assertEqual(reg.resolve("fast").spec.id, "qwen-fast")
        self.assertEqual(reg.resolve("translator").spec.id, "qwen-fast")
        self.assertEqual(reg.resolve("MAIN:latest").spec.id, "muse-main")
        self.assertEqual(reg.resolve("main:latest").spec.id, "muse-main")
        self.assertEqual(reg.resolve("Translator:Latest").spec.id, "qwen-fast")
        self.assertEqual(reg.resolve("MUSE-MAIN:latest").spec.id, "muse-main")
        # None / empty resolve to the default (first) model.
        self.assertEqual(reg.resolve(None).spec.id, "muse-main")
        self.assertEqual(reg.resolve("").spec.id, "muse-main")

        for bad in ("nonexistent-model", "main-typo", "unknown-role:latest"):
            with self.subTest(bad=bad), self.assertRaises(res.ModelNotFoundError):
                reg.resolve(bad)

    def test_2_mem_available_vs_mem_free_kcompactd_regression(self):
        with tempfile.TemporaryDirectory() as td:
            meminfo = Path(td) / "meminfo"
            # MemFree is ~1 GiB while MemAvailable is 100 GiB (page cache reclaimable).
            meminfo.write_text(
                "MemTotal:       134217728 kB\n"
                "MemFree:          1048576 kB\n"
                "MemAvailable:   104857600 kB\n"
                "Buffers:           123456 kB\n",
                encoding="utf-8",
            )
            avail = res.read_mem_available_mib(meminfo_path=str(meminfo))
            self.assertEqual(avail, 102400)

            # End-to-end governor check: ensure_loaded must read MemAvailable, not MemFree.
            budget = res.BudgetConfig(mem_available_floor_mib=8192)
            spec = make_spec("m-big", roles=("main",), host_ram_est_mib=16384, vram_est_mib=4000)
            reg = make_registry(
                [spec], budget=budget,
                mem_available_mib_fn=lambda: res.read_mem_available_mib(meminfo_path=str(meminfo)),
            )
            self.addCleanup(reg.close)
            entry = reg.ensure_loaded(reg.resolve("main"))
            self.assertEqual(entry.state, "ready")
            self.assertIsNotNone(entry.pool)

            # Missing MemAvailable must raise RuntimeError (never silently fall back to MemFree).
            meminfo.write_text("MemFree: 50000000 kB\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                res.read_mem_available_mib(meminfo_path=str(meminfo))

    def test_2b_low_mem_available_raises_budget_exceeded(self):
        with tempfile.TemporaryDirectory() as td:
            meminfo = Path(td) / "meminfo"
            # MemFree high, MemAvailable below floor + model estimate (8192 + 4096 = 12288 MiB).
            meminfo.write_text(
                "MemFree:         67108864 kB\n"
                "MemAvailable:     9437184 kB\n",  # 9216 MiB
                encoding="utf-8",
            )
            budget = res.BudgetConfig(mem_available_floor_mib=8192)
            spec = make_spec("m-big", roles=("main",), host_ram_est_mib=4096, vram_est_mib=4000)
            reg = make_registry(
                [spec], budget=budget,
                mem_available_mib_fn=lambda: res.read_mem_available_mib(meminfo_path=str(meminfo)),
            )
            self.addCleanup(reg.close)
            entry = reg.resolve("main")
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg.ensure_loaded(entry)
            self.assertEqual(ctx.exception.reason, "insufficient_host_ram")
            self.assertIsInstance(ctx.exception.retry_after_s, (int, float))
            self.assertGreater(ctx.exception.retry_after_s, 0)
            self.assertNotEqual(entry.state, "ready")


class ResidencyBudgetEvictionTests(unittest.TestCase):
    def _budget(self, **kw) -> res.BudgetConfig:
        base = dict(
            card_total_mib=20000,
            vram_reserve_mib=1000,  # usable = 19000 MiB
            mem_available_floor_mib=1024,
            max_concurrent_loads=1,
            second_process_margin_mib=0,
        )
        base.update(kw)
        return res.BudgetConfig(**base)

    def test_3_lru_unpinned_idle_evicted_and_stops_when_budget_fits(self):
        now = [1000.0]
        models = [
            make_spec("m-a", roles=("main",), vram_est_mib=7000),
            make_spec("m-b", roles=("fast",), vram_est_mib=7000),
            make_spec("m-c", roles=("translator",), vram_est_mib=11000),
        ]
        spawn = SpawnRecorder()
        reg = make_registry(models, spawn, budget=self._budget(), clock_fn=lambda: now[0])
        self.addCleanup(reg.close)

        a = reg.ensure_loaded(reg.resolve("m-a"))
        now[0] = 1100.0
        b = reg.ensure_loaded(reg.resolve("m-b"))
        self.assertEqual((a.state, b.state), ("ready", "ready"))

        now[0] = 1200.0
        # Loading C (11000 MiB) exceeds 19000 MiB with A+B (14000); evicting LRU A leaves 18000.
        c = reg.ensure_loaded(reg.resolve("m-c"))
        self.assertEqual(c.state, "ready")
        self.assertEqual(a.state, "cold")
        self.assertIsNone(a.pool)
        self.assertTrue(spawn.pool_for("m-a").closed)
        # MRU B must NOT have been evicted once budget was satisfied.
        self.assertEqual(b.state, "ready")
        self.assertFalse(spawn.pool_for("m-b").closed)

    def test_3b_in_flight_model_never_evicted(self):
        models = [
            make_spec("m-busy", roles=("main",), vram_est_mib=12000),
            make_spec("m-new", roles=("fast",), vram_est_mib=12000),
        ]
        spawn = SpawnRecorder()
        reg = make_registry(models, spawn, budget=self._budget())
        self.addCleanup(reg.close)

        busy = reg.ensure_loaded(reg.resolve("m-busy"))
        busy.in_flight = 1
        with self.assertRaises(res.BudgetExceededError) as ctx:
            reg.ensure_loaded(reg.resolve("m-new"))
        self.assertEqual(ctx.exception.reason, "insufficient_vram")
        self.assertFalse(spawn.pool_for("m-busy").closed)
        self.assertEqual(busy.state, "ready")
        busy.in_flight = 0

    def test_3c_pinned_model_never_evicted(self):
        models = [
            make_spec("m-pin", roles=("main",), vram_est_mib=12000, pin=True),
            make_spec("m-new", roles=("fast",), vram_est_mib=12000),
        ]
        spawn = SpawnRecorder()
        reg = make_registry(models, spawn, budget=self._budget())
        self.addCleanup(reg.close)

        pinned = reg.ensure_loaded(reg.resolve("m-pin"))
        with self.assertRaises(res.BudgetExceededError):
            reg.ensure_loaded(reg.resolve("m-new"))
        self.assertFalse(spawn.pool_for("m-pin").closed)
        self.assertEqual(pinned.state, "ready")

    def test_3d_second_process_margin_accounted(self):
        # Usable budget = 32656 - 1656 = 31000 MiB.
        budget_no_margin = res.BudgetConfig(
            card_total_mib=32656, vram_reserve_mib=1656,
            mem_available_floor_mib=1024, second_process_margin_mib=0,
        )
        budget_with_margin = res.BudgetConfig(
            card_total_mib=32656, vram_reserve_mib=1656,
            mem_available_floor_mib=1024, second_process_margin_mib=512,
        )
        # 15000 (pinned, first process) + 15700 (second) = 30700: fits without 512 margin, exceeds with it.
        models = [
            make_spec("m-first", roles=("main",), vram_est_mib=15000, pin=True),
            make_spec("m-second", roles=("fast",), vram_est_mib=15700, pin=True),
        ]
        reg0 = make_registry(models, budget=budget_no_margin)
        self.addCleanup(reg0.close)
        reg0.ensure_loaded(reg0.resolve("m-first"))
        reg0.ensure_loaded(reg0.resolve("m-second"))

        reg1 = make_registry(models, budget=budget_with_margin)
        self.addCleanup(reg1.close)
        reg1.ensure_loaded(reg1.resolve("m-first"))
        with self.assertRaises(res.BudgetExceededError) as ctx:
            reg1.ensure_loaded(reg1.resolve("m-second"))
        self.assertEqual(ctx.exception.reason, "insufficient_vram")

    def test_3e_live_vram_free_probe_overrides_estimate(self):
        free_vram = [24000]
        budget = self._budget(card_total_mib=32656, vram_reserve_mib=1024)
        spec3 = make_spec("m-three", roles=("translator",), vram_est_mib=8000, pin=True)
        models = [
            make_spec("m-one", roles=("main",), vram_est_mib=8000, pin=True),
            make_spec("m-two", roles=("fast",), vram_est_mib=8000, pin=True),
            spec3,
        ]
        reg = make_registry(
            models, budget=budget,
            vram_free_mib_fn=lambda card: free_vram[0],
        )
        self.addCleanup(reg.close)

        reg.ensure_loaded(reg.resolve("m-one"))
        # Live probe reports plenty free -> second model loads.
        free_vram[0] = 20000
        reg.ensure_loaded(reg.resolve("m-two"))
        self.assertEqual(reg.resolve("m-two").state, "ready")

        # Tighten live probe below needed VRAM; third model must fail even though card_total is large.
        free_vram[0] = 3000
        with self.assertRaises(res.BudgetExceededError) as ctx:
            reg.ensure_loaded(reg.resolve("m-three"))
        self.assertEqual(ctx.exception.reason, "insufficient_vram")

        # Probe recovers -> model now loads without restarting registry.
        free_vram[0] = 16000
        self.assertEqual(reg.ensure_loaded(reg.resolve("m-three")).state, "ready")

    def test_3f_reap_idle_respects_pin_in_flight_and_ttl(self):
        now = [5000.0]
        models = [
            make_spec("m-idle", roles=("main",), idle_ttl_s=30.0, pin=False),
            make_spec("m-pinned", roles=("fast",), idle_ttl_s=30.0, pin=True),
            make_spec("m-busy", roles=("translator",), idle_ttl_s=30.0, pin=False),
            make_spec("m-notimeout", roles=(), idle_ttl_s=0.0, pin=False),
        ]
        spawn = SpawnRecorder()
        reg = make_registry(models, spawn, clock_fn=lambda: now[0])
        self.addCleanup(reg.close)

        entries = {m.id: reg.ensure_loaded(reg.resolve(m.id)) for m in models}
        entries["m-busy"].in_flight = 1

        # Before TTL expiry nothing is reaped.
        now[0] = 5029.0
        self.assertEqual(reg.reap_idle(), [])

        # After TTL expiry only unpinned idle m-idle is reaped.
        now[0] = 5031.0
        reaped = reg.reap_idle()
        self.assertIsInstance(reaped, list)
        self.assertEqual(set(reaped), {"m-idle"})
        self.assertEqual(entries["m-idle"].state, "cold")
        self.assertTrue(spawn.pool_for("m-idle").closed)
        for other in ("m-pinned", "m-busy", "m-notimeout"):
            self.assertEqual(entries[other].state, "ready")
            self.assertFalse(spawn.pool_for(other).closed)


class _ResidualVramPool(FakePool):
    """Park-capable fake pool whose parked worker keeps residual VRAM until process exit."""

    def __init__(self, spec: res.ModelSpec, vram_used: dict[str, int], residual_mib: int,
                 *, close_error: Exception | None = None):
        super().__init__(spec.id, ctx=spec.ctx)
        self.spec = spec
        self.vram_used = vram_used
        self.residual_mib = residual_mib
        self.close_error = close_error
        self.held_vram = spec.vram_est_mib
        self.parked = False
        self.park_calls = 0
        self.unpark_calls = 0
        vram_used[spec.card] = vram_used.get(spec.card, 0) + self.held_vram

    def supports_park(self) -> bool:
        return True

    def park(self, timeout_s: float = 30.0):
        self.park_calls += 1
        freed = self.held_vram - self.residual_mib
        self.held_vram = self.residual_mib
        self.vram_used[self.spec.card] -= freed
        self.parked = True
        return self.spec.effective_host_ram_mib() * 1024 * 1024, 1.0

    def unpark(self, timeout_s: float = 30.0) -> float:
        self.unpark_calls += 1
        self.vram_used[self.spec.card] += self.spec.vram_est_mib - self.held_vram
        self.held_vram = self.spec.vram_est_mib
        self.parked = False
        return 1.0

    def close(self) -> None:
        if self.close_error is not None and not self.closed:
            self.close_calls += 1
            raise self.close_error
        if not self.closed:
            self.vram_used[self.spec.card] -= self.held_vram
            self.held_vram = 0
        super().close()


class ResidencyParkedVramReclaimTests(unittest.TestCase):
    """Issue #770: reclaim idle parked processes holding residual VRAM on the constrained card."""

    CARD_TOTAL = 32768

    def _budget(self, **kw) -> res.BudgetConfig:
        base = dict(
            card_total_mib=self.CARD_TOTAL,
            vram_reserve_mib=0,
            second_process_margin_mib=0,
            mem_available_floor_mib=1024,
            warm_ram_budget_mib=16384,
            max_concurrent_loads=1,
        )
        base.update(kw)
        return res.BudgetConfig(**base)

    def _harness(self, specs, budget=None, residuals=None, close_errors=None):
        budget = budget or self._budget()
        residuals = residuals or {}
        close_errors = close_errors or {}
        vram_used: dict[str, int] = {}
        pools: dict[str, list[_ResidualVramPool]] = {s.id: [] for s in specs}
        spawned: list[str] = []
        free_at_spawn: dict[str, int] = {}

        card_total = budget.card_total_mib

        def spawn(spec):
            spawned.append(spec.id)
            free_at_spawn[spec.id] = card_total - vram_used.get(spec.card, 0)
            pool = _ResidualVramPool(spec, vram_used, residuals.get(spec.id, 0),
                                     close_error=close_errors.get(spec.id))
            pools[spec.id].append(pool)
            return {"pool": pool, "measured_vram_mib": spec.vram_est_mib}

        reg = make_registry(
            list(specs), spawn, budget=budget,
            vram_free_mib_fn=lambda card: card_total - vram_used.get(card, 0),
        )
        self.addCleanup(reg.close)
        return reg, vram_used, pools, spawned, free_at_spawn

    def _park_without_unload(self, reg, entry) -> None:
        with reg._lock:
            entry.state = "draining"
        reg._maybe_park(entry)
        self.assertEqual(entry.state, "parked")

    def test_h1b_ready_parked_exit_frees_residual_vram_for_incoming_model(self):
        # P (16 GiB) parks when Q (20 GiB) arrives, but P's live worker keeps 12 GiB of BO-cache VRAM.
        # Q (pinned) fills the rest. Loading R (12 GiB) only fits after P's parked process exits.
        specs = [
            make_spec("p", card="0", vram_est_mib=16000, host_ram_est_mib=2048),
            make_spec("q", card="0", vram_est_mib=20000, host_ram_est_mib=2048, pin=True),
            make_spec("r", card="0", vram_est_mib=12000, host_ram_est_mib=2048),
        ]
        reg, vram_used, pools, spawned, free_at_spawn = self._harness(specs, residuals={"p": 12000})

        ep = reg.ensure_loaded(reg.resolve("p"))
        pool_p = pools["p"][0]
        self.assertEqual(ep.state, "ready")

        eq = reg.ensure_loaded(reg.resolve("q"))
        pool_q = pools["q"][0]
        self.assertEqual(eq.state, "ready")
        self.assertEqual(ep.state, "parked")
        self.assertEqual(pool_p.park_calls, 1)
        self.assertFalse(pool_p.closed)

        er = reg.ensure_loaded(reg.resolve("r"))
        self.assertEqual(er.state, "ready")
        self.assertEqual(ep.state, "cold")
        self.assertIsNone(ep.pool)
        self.assertTrue(pool_p.closed)
        self.assertEqual(pool_p.close_calls, 1)
        self.assertEqual(pool_p.park_calls, 1)  # Never re-parked after reclaiming it.
        self.assertEqual(pool_p.unpark_calls, 0)
        self.assertEqual(eq.state, "ready")
        self.assertFalse(pool_q.closed)  # Healthy pinned ready model untouched.
        self.assertEqual(spawned, ["p", "q", "r"])
        self.assertGreaterEqual(free_at_spawn["r"], 12000)  # VRAM rechecked free before spawn.
        self.assertEqual(vram_used["0"], 20000 + 12000)

    def test_idle_parked_reclaimed_before_evicting_healthy_ready_model(self):
        # P is already parked (holding 4 GiB residual). S is a healthy unpinned ready LRU/MRU candidate.
        # R fits once P's 4 GiB residual is reclaimed, so S must not be evicted or parked.
        budget = self._budget(card_total_mib=40000)
        specs = [
            make_spec("p", card="0", vram_est_mib=16000, host_ram_est_mib=2048),
            make_spec("s", card="0", vram_est_mib=16000, host_ram_est_mib=2048),
            make_spec("r", card="0", vram_est_mib=24000, host_ram_est_mib=2048),
        ]
        reg, vram_used, pools, spawned, _ = self._harness(specs, budget=budget, residuals={"p": 4000})
        ep = reg.ensure_loaded(reg.resolve("p"))
        es = reg.ensure_loaded(reg.resolve("s"))
        self.assertEqual((ep.state, es.state), ("ready", "ready"))
        pool_p, pool_s = pools["p"][0], pools["s"][0]
        self._park_without_unload(reg, ep)
        self.assertEqual(pool_p.park_calls, 1)
        # Sanity: _claim_victim alone would pick healthy ready S if P were not reclaimed first.
        victim = reg._claim_victim(reg.resolve("r"), "0")
        self.assertIs(victim, es)
        with reg._lock:
            es.state = "ready"

        er = reg.ensure_loaded(reg.resolve("r"))
        self.assertEqual(er.state, "ready")
        self.assertEqual(ep.state, "cold")
        self.assertTrue(pool_p.closed)
        self.assertEqual(pool_p.park_calls, 1)
        self.assertEqual(es.state, "ready")
        self.assertFalse(pool_s.closed)
        self.assertEqual(pool_s.park_calls, 0)
        self.assertEqual(spawned, ["p", "s", "r"])

    def test_parked_retained_when_vram_already_sufficient(self):
        budget = self._budget(card_total_mib=40000)
        specs = [
            make_spec("p", card="0", vram_est_mib=16000, host_ram_est_mib=2048),
            make_spec("m", card="0", vram_est_mib=8000, host_ram_est_mib=2048),
        ]
        reg, vram_used, pools, spawned, _ = self._harness(specs, budget=budget, residuals={"p": 4000})
        ep = reg.ensure_loaded(reg.resolve("p"))
        pool_p = pools["p"][0]
        self._park_without_unload(reg, ep)
        self.assertIsNone(reg._shortfall(reg.resolve("m")))

        em = reg.ensure_loaded(reg.resolve("m"))
        self.assertEqual(em.state, "ready")
        self.assertEqual(ep.state, "parked")
        self.assertFalse(pool_p.closed)
        self.assertEqual(pool_p.close_calls, 0)
        self.assertEqual(spawned, ["p", "m"])

    def test_parked_vram_reclaim_negative_guards(self):
        def assert_refused(reg, spawned, target_id):
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg.ensure_loaded(reg.resolve(target_id))
            self.assertEqual(ctx.exception.reason, "insufficient_vram")
            self.assertNotIn(target_id, spawned)
            self.assertEqual(reg.resolve(target_id).state, "cold")

        # 1) Parked model is pinned -> never reclaimed.
        specs = [
            make_spec("p", card="0", vram_est_mib=24000, host_ram_est_mib=2048, pin=True),
            make_spec("r", card="0", vram_est_mib=12000, host_ram_est_mib=2048),
        ]
        reg, vram_used, pools, spawned, _ = self._harness(specs, residuals={"p": 24000})
        ep = reg.ensure_loaded(reg.resolve("p"))
        self._park_without_unload(reg, ep)
        pool_p = pools["p"][0]
        assert_refused(reg, spawned, "r")
        self.assertFalse(pool_p.closed)
        self.assertEqual(pool_p.close_calls, 0)
        self.assertEqual(ep.state, "parked")
        self.assertIs(ep.pool, pool_p)

        # 2) Parked model is busy -> never reclaimed.
        specs = [
            make_spec("p", card="0", vram_est_mib=24000, host_ram_est_mib=2048),
            make_spec("r", card="0", vram_est_mib=12000, host_ram_est_mib=2048),
        ]
        reg, vram_used, pools, spawned, _ = self._harness(specs, residuals={"p": 24000})
        ep = reg.ensure_loaded(reg.resolve("p"))
        self._park_without_unload(reg, ep)
        pool_p = pools["p"][0]
        ep.in_flight = 1
        try:
            assert_refused(reg, spawned, "r")
            self.assertFalse(pool_p.closed)
            self.assertEqual(pool_p.close_calls, 0)
            self.assertEqual(ep.state, "parked")
            self.assertIs(ep.pool, pool_p)
        finally:
            ep.in_flight = 0

        # 3) Requested entry itself is parked and still pins its VRAM -> never closes itself to make room.
        specs = [make_spec("p", card="0", vram_est_mib=24000, host_ram_est_mib=2048)]
        reg, vram_used, pools, spawned, _ = self._harness(specs, residuals={"p": 24000})
        ep = reg.ensure_loaded(reg.resolve("p"))
        self._park_without_unload(reg, ep)
        pool_p = pools["p"][0]
        with self.assertRaises(res.BudgetExceededError) as ctx:
            reg.ensure_loaded(ep)
        self.assertEqual(ctx.exception.reason, "insufficient_vram")
        self.assertEqual(pool_p.close_calls, 0)
        self.assertEqual(pool_p.unpark_calls, 0)
        self.assertFalse(pool_p.closed)
        self.assertEqual(ep.state, "parked")
        self.assertIs(ep.pool, pool_p)

        # 4) Eligible parked model sits on a different card -> never reclaimed for card 0's shortfall.
        specs = [
            make_spec("q0", card="0", vram_est_mib=30000, host_ram_est_mib=2048, pin=True),
            make_spec("p1", card="1", vram_est_mib=24000, host_ram_est_mib=2048),
            make_spec("r", card="0", vram_est_mib=12000, host_ram_est_mib=2048),
        ]
        reg, vram_used, pools, spawned, _ = self._harness(specs, residuals={"p1": 24000})
        reg.ensure_loaded(reg.resolve("q0"))
        ep1 = reg.ensure_loaded(reg.resolve("p1"))
        self._park_without_unload(reg, ep1)
        pool_p1 = pools["p1"][0]
        assert_refused(reg, spawned, "r")
        self.assertFalse(pool_p1.closed)
        self.assertEqual(ep1.state, "parked")
        self.assertEqual(reg.resolve("q0").state, "ready")
        self.assertFalse(pools["q0"][0].closed)

        # 5) Graceful close fails -> refusal with ownership retained, no launch while over budget.
        specs = [
            make_spec("p", card="0", vram_est_mib=24000, host_ram_est_mib=2048),
            make_spec("r", card="0", vram_est_mib=12000, host_ram_est_mib=2048),
        ]
        boom = RuntimeError("close boom")
        reg, vram_used, pools, spawned, _ = self._harness(
            specs, residuals={"p": 24000}, close_errors={"p": boom})
        ep = reg.ensure_loaded(reg.resolve("p"))
        self._park_without_unload(reg, ep)
        pool_p = pools["p"][0]
        with self.assertRaises(res.BudgetExceededError) as ctx:
            reg.ensure_loaded(reg.resolve("r"))
        self.assertEqual(ctx.exception.reason, "insufficient_vram")
        self.assertNotIn("r", spawned)
        self.assertEqual(reg.resolve("r").state, "cold")
        self.assertEqual(ep.state, "error")
        self.assertIs(ep.pool, pool_p)
        self.assertIn("close boom", ep.error)
        self.assertEqual(vram_used["0"], 24000)  # VRAM still held by failed-close engine.
        pool_p.close_error = None  # Let cleanup release it once.


class ResidencyAuditP1Tests(unittest.TestCase):
    """Regression tests for Wave-P1C audit P1 findings (Carbon Pro & Astra)."""

    def test_p1_card_canonicalization_no_vram_double_allocation(self):
        budget = res.BudgetConfig(
            card_total_mib=10000, vram_reserve_mib=0,
            mem_available_floor_mib=1024, second_process_margin_mib=0,
        )
        models = [
            make_spec("m-zero", roles=("main",), card="0", vram_est_mib=6000, pin=True),
            make_spec("m-double-zero", roles=("fast",), card="00", vram_est_mib=6000, pin=True),
        ]
        spawn = SpawnRecorder()
        reg = make_registry(models, spawn, budget=budget)
        self.addCleanup(reg.close)

        first = reg.ensure_loaded(reg.resolve("m-zero"))
        self.assertEqual(first.state, "ready")
        with self.assertRaises(res.BudgetExceededError) as ctx:
            reg.ensure_loaded(reg.resolve("m-double-zero"))
        self.assertEqual(ctx.exception.reason, "insufficient_vram")
        self.assertNotIn("m-double-zero", spawn.specs, "second pinned model double-allocated card 0 VRAM")
        self.assertEqual(first.state, "ready")
        self.assertFalse(spawn.pool_for("m-zero").closed)

    def test_p1_missing_or_zero_llm_estimates_refused(self):
        for field in ("vram_est_mib", "host_ram_est_mib"):
            for bad_val in (0, -100):
                with self.subTest(field=field, value=bad_val):
                    spec = make_spec("m-est", **{field: bad_val})
                    spawn = SpawnRecorder()
                    reg = make_registry([spec], spawn)
                    self.addCleanup(reg.close)
                    entry = reg.resolve("m-est")
                    with self.assertRaises(res.BudgetExceededError) as ctx:
                        reg.ensure_loaded(entry)
                    self.assertEqual(ctx.exception.reason, "missing_budget_estimate")
                    self.assertEqual(spawn.specs, [], "model spawned without positive budget estimate")
                    self.assertNotEqual(entry.state, "ready")

        # Default ModelSpec estimate values (0) must also be refused for LLMs.
        spec_default = res.ModelSpec(id="m-def", kind="llm", model_path="/tmp/m.gguf")
        spawn = SpawnRecorder()
        reg = make_registry([spec_default], spawn)
        self.addCleanup(reg.close)
        with self.assertRaises(res.BudgetExceededError):
            reg.ensure_loaded(reg.resolve("m-def"))
        self.assertEqual(spawn.specs, [])

    def test_p1_failed_pool_close_retains_budget_and_blocks_replacement(self):
        models = [
            make_spec("m-old", roles=("main",), vram_est_mib=12000),
            make_spec("m-new", roles=("fast",), vram_est_mib=12000),
        ]
        budget = res.BudgetConfig(
            card_total_mib=20000, vram_reserve_mib=1000,
            mem_available_floor_mib=1024, max_concurrent_loads=1,
            second_process_margin_mib=0,
        )
        spawn = SpawnRecorder()
        reg = make_registry(models, spawn, budget=budget)
        self.addCleanup(reg.close)

        old_entry = reg.ensure_loaded(reg.resolve("m-old"))
        old_pool = old_entry.pool
        orig_close = old_pool.close
        fail_close = [True]

        def flaky_close():
            old_pool.close_calls += 1
            if fail_close[0]:
                raise RuntimeError("simulated pool.close failure")
            orig_close()

        old_pool.close = flaky_close
        try:
            with self.assertRaises(Exception):
                reg.ensure_loaded(reg.resolve("m-new"))
            # The old worker may still be alive: its pool reference must be retained and VRAM counted.
            self.assertIs(old_entry.pool, old_pool, "failed pool.close() cleared entry.pool")
            self.assertEqual(old_entry.state, "error")
            self.assertNotIn("m-new", spawn.specs, "replacement spawned while old worker cleanup failed")
        finally:
            fail_close[0] = False

    def test_p1_retired_idle_worker_ttl_or_lru_never_restarts(self):
        # Case 1: TTL eviction of an idle retired worker transitions to "error", never "cold".
        now = [1000.0]
        spawn = SpawnRecorder()
        models = [make_spec("m-ret-ttl", roles=("main",), idle_ttl_s=20.0, pin=False)]
        reg = make_registry(models, spawn, clock_fn=lambda: now[0])
        self.addCleanup(reg.close)
        entry = reg.ensure_loaded(reg.resolve("m-ret-ttl"))
        pool = entry.pool
        pool.retired = True
        now[0] = 1050.0
        reg.reap_idle()
        self.assertEqual(entry.state, "error", "retired idle TTL eviction marked model cold (restartable)")
        with self.assertRaises((res.ModelUnavailableError, res.BudgetExceededError)):
            reg.acquire("m-ret-ttl", timeout_s=1.0)
        self.assertEqual(spawn.specs.count("m-ret-ttl"), 1, "retired worker was restarted after TTL eviction")

        # Case 2: LRU eviction while loading another model must not turn a retired worker cold either.
        spawn2 = SpawnRecorder()
        budget = res.BudgetConfig(
            card_total_mib=20000, vram_reserve_mib=1000,
            mem_available_floor_mib=1024, second_process_margin_mib=0,
        )
        models2 = [
            make_spec("m-ret-lru", roles=("main",), vram_est_mib=12000, pin=False),
            make_spec("m-lru-new", roles=("fast",), vram_est_mib=12000, pin=False),
        ]
        reg2 = make_registry(models2, spawn2, budget=budget)
        self.addCleanup(reg2.close)
        e_ret = reg2.ensure_loaded(reg2.resolve("m-ret-lru"))
        e_ret.pool.retired = True
        reg2.ensure_loaded(reg2.resolve("m-lru-new"))
        self.assertEqual(e_ret.state, "error", "retired idle LRU victim marked cold (restartable)")
        with self.assertRaises((res.ModelUnavailableError, res.BudgetExceededError)):
            reg2.acquire("m-ret-lru", timeout_s=1.0)
        self.assertEqual(spawn2.specs.count("m-ret-lru"), 1, "retired worker was restarted after LRU eviction")

    def test_r3_failed_startup_cleanup_retains_vram_budget(self):
        # Astra R2 P1 #1: tokenizer/setup fails after pool spawn and pool.close() also raises.
        # The registry must retain the unclosed pool, keep its VRAM charged and block replacements.
        models = [
            make_spec("m-broken-spawn", roles=("main",), vram_est_mib=12000, pin=False),
            make_spec("m-replacement", roles=("fast",), vram_est_mib=12000, pin=False),
        ]
        budget = res.BudgetConfig(
            card_total_mib=20000, vram_reserve_mib=1000,
            mem_available_floor_mib=1024, max_concurrent_loads=1,
            second_process_margin_mib=0,
        )
        inner_spawn = SpawnRecorder()
        failed_pool = FakePool("m-broken-spawn")

        def failing_close():
            raise RuntimeError("simulated pool.close() failure during startup cleanup")

        failed_pool.close = failing_close

        def spawn_with_failed_cleanup(spec):
            if spec.id == "m-broken-spawn":
                err_cls = getattr(res, "SpawnCleanupError", None)
                if err_cls is not None:
                    try:
                        exc = err_cls(
                            "tokenizer init failed and pool.close() failed",
                            pool=failed_pool, measured_vram_mib=12000,
                        )
                    except TypeError:
                        exc = err_cls("tokenizer init failed and pool.close() failed")
                        exc.pool = failed_pool
                        exc.measured_vram_mib = 12000
                else:
                    exc = RuntimeError("tokenizer init failed and pool.close() failed")
                    exc.pool = failed_pool
                    exc.measured_vram_mib = 12000
                raise exc
            return inner_spawn(spec)

        reg = make_registry(models, spawn_with_failed_cleanup, budget=budget)
        self.addCleanup(reg.close)
        broken_entry = reg.resolve("m-broken-spawn")
        with self.assertRaises(RuntimeError):
            reg.ensure_loaded(broken_entry)

        self.assertEqual(broken_entry.state, "error")
        self.assertIs(broken_entry.pool, failed_pool, "failed startup cleanup dropped entry.pool reference")
        self.assertEqual(reg.health_summary()["models"]["m-broken-spawn"]["vram_mib"], 12000)

        # Another model must not spawn while the failed worker may still hold its VRAM.
        with self.assertRaises(RuntimeError):
            reg.ensure_loaded(reg.resolve("m-replacement"))
        self.assertEqual(inner_spawn.specs, [], "replacement spawned while failed pool retained VRAM")
        self.assertIs(broken_entry.pool, failed_pool)
        self.assertEqual(broken_entry.state, "error")

    def test_r3_cancelled_waiter_on_load_lock_never_evicts_or_spawns(self):
        # Astra R2 P1 #3: cancellation while queued on _load_lock is rechecked after lock acquisition.
        models = [
            make_spec("m-healthy", roles=("main",), vram_est_mib=12000, pin=False),
            make_spec("m-cancelled", roles=("fast",), vram_est_mib=12000, pin=False),
        ]
        budget = res.BudgetConfig(
            card_total_mib=20000, vram_reserve_mib=1000,
            mem_available_floor_mib=1024, max_concurrent_loads=1,
            second_process_margin_mib=0,
        )
        spawn = SpawnRecorder()
        reg = make_registry(models, spawn, budget=budget)
        self.addCleanup(reg.close)
        healthy = reg.ensure_loaded(reg.resolve("m-healthy"))
        healthy_pool = healthy.pool
        target = reg.resolve("m-cancelled")

        real_load_lock = reg._load_lock
        cancel_ev = threading.Event()
        trying_lock = threading.Event()
        outcomes: list[BaseException] = []

        class _ObservedLock:
            def __init__(self, inner):
                self._inner = inner

            def acquire(self, *args, **kwargs):
                trying_lock.set()
                return self._inner.acquire(*args, **kwargs)

            def release(self):
                return self._inner.release()

            def __enter__(self):
                self.acquire()
                return self

            def __exit__(self, *exc):
                self.release()

        held = False
        try:
            real_load_lock.acquire()
            held = True
            reg._load_lock = _ObservedLock(real_load_lock)

            def worker():
                try:
                    reg.ensure_loaded(target, cancel_event=cancel_ev)
                except BaseException as exc:
                    outcomes.append(exc)

            t = threading.Thread(target=worker, daemon=True)
            t.start()
            self.assertTrue(trying_lock.wait(timeout=2.0), "worker never attempted _load_lock acquisition")
            cancel_ev.set()
            reg._load_lock = real_load_lock
            real_load_lock.release()
            held = False
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive(), "cancelled worker stayed blocked after _load_lock release")
        finally:
            reg._load_lock = real_load_lock
            if held:
                real_load_lock.release()
            cancel_ev.set()

        self.assertEqual(len(outcomes), 1, f"expected one cancellation error, got {outcomes}")
        self.assertIsInstance(outcomes[0], res.PriorityQueueTimeoutError)
        self.assertEqual(healthy.state, "ready")
        self.assertIs(healthy.pool, healthy_pool, "cancelled waiter evicted healthy resident model")
        self.assertFalse(healthy_pool.closed, "cancelled waiter closed healthy model pool")
        self.assertIsNone(target.pool, "cancelled waiter attached a spawned pool")
        self.assertNotEqual(target.state, "ready")
        self.assertNotIn("m-cancelled", spawn.specs, "cancelled waiter spawned replacement model")

    def test_r3_duplicate_explicit_release_is_idempotent(self):
        # Astra R2 P2 #2: releasing the same explicit handle again must be a no-op, not a second decrement.
        models = [
            make_spec("m-dup", roles=("main",), slots=2, vram_est_mib=12000, pin=False),
            make_spec("m-other", roles=("fast",), vram_est_mib=12000, pin=False),
        ]
        budget = res.BudgetConfig(
            card_total_mib=20000, vram_reserve_mib=1000,
            mem_available_floor_mib=1024, max_concurrent_loads=1,
            second_process_margin_mib=0,
        )
        spawn = SpawnRecorder()
        reg = make_registry(models, spawn, budget=budget)
        self.addCleanup(reg.close)

        lease1 = reg.acquire("m-dup", timeout_s=2.0)
        lease2 = reg.acquire("m-dup", timeout_s=2.0)
        entry = lease1[0]
        pool = entry.pool
        gate = reg._gates["m-dup"]
        self.assertEqual(entry.in_flight, 2)
        self.assertEqual(pool._in_flight, 2)
        self.assertEqual(gate.in_flight, 2)

        reg.release(entry, lease1[1], handle=lease1.handle)
        self.assertEqual(entry.in_flight, 1)
        self.assertEqual(pool._in_flight, 1)
        self.assertEqual(gate.in_flight, 1)

        for _ in range(2):
            reg.release(entry, lease1[1], handle=lease1.handle)
        self.assertEqual(entry.in_flight, 1, "duplicate release double-decremented entry.in_flight")
        self.assertEqual(pool._in_flight, 1, "duplicate release double-decremented pool._in_flight")
        self.assertEqual(gate.in_flight, 1, "duplicate release freed a second lane slot")

        # Peer's remaining lease still protects the model from eviction.
        with self.assertRaises(res.BudgetExceededError):
            reg.ensure_loaded(reg.resolve("m-other"))
        self.assertEqual(entry.state, "ready")
        self.assertFalse(pool.closed)
        self.assertNotIn("m-other", spawn.specs)

        # Releasing the peer's lease once finishes cleanly; a repeat stays a no-op.
        reg.release(entry, lease2[1], handle=lease2.handle)
        reg.release(entry, lease2[1], handle=lease2.handle)
        self.assertEqual(entry.in_flight, 0)
        self.assertEqual(pool._in_flight, 0)
        self.assertEqual(gate.in_flight, 0)

    def test_r3_retired_pinned_worker_refused_by_ensure_loaded(self):
        # Astra R2 P2 #5: a retired pinned engine never satisfies default ensure_loaded() or restarts.
        spec = make_spec("m-pin-ret", roles=("main",), pin=True)
        spawn = SpawnRecorder()
        reg = make_registry([spec], spawn)
        self.addCleanup(reg.close)
        entry = reg.ensure_loaded(reg.resolve("m-pin-ret"))
        pool = entry.pool

        # Pool retired in place while entry.state still reads "ready" (fast-path guard).
        pool.retired = True
        with self.assertRaises(RuntimeError):
            reg.ensure_loaded(entry)
        self.assertEqual(entry.state, "error")
        self.assertEqual(spawn.specs.count("m-pin-ret"), 1)

        # Default retry_failed=True must still not restart a retired/error worker.
        with self.assertRaises(RuntimeError):
            reg.ensure_loaded(entry)
        self.assertEqual(entry.state, "error")
        self.assertEqual(spawn.specs.count("m-pin-ret"), 1)

        # Also after retirement is reaped and its pool unloaded.
        spawn2 = SpawnRecorder()
        reg2 = make_registry([spec], spawn2)
        self.addCleanup(reg2.close)
        entry2 = reg2.ensure_loaded(reg2.resolve("m-pin-ret"))
        entry2.pool.retired = True
        reg2._drop_retired()
        self.assertEqual(entry2.state, "error")
        with self.assertRaises(RuntimeError):
            reg2.ensure_loaded(entry2)
        self.assertEqual(spawn2.specs.count("m-pin-ret"), 1)

    def test_p2_registry_close_then_release_is_safe(self):
        # Astra P2 #3: direct registry.close() with active reservations must not break subsequent release().
        spec = make_spec("m-close", roles=("main",), pin=True)
        reg = make_registry([spec])
        entry, replica = reg.acquire("m-close", timeout_s=2.0)
        self.assertIsNotNone(replica)
        reg.close()
        reg.release(entry, replica, gen_tokens=1)
        gate = reg._gates[spec.id]
        self.assertEqual(gate.in_flight, 0)
        self.assertEqual(entry.in_flight, 0)


class ResidencyConcurrencyAndLaneTests(unittest.TestCase):
    def test_4_serialized_cold_loads_never_overlap_in_spawn(self):
        specs = [make_spec(f"m-conc-{i}", vram_est_mib=1000) for i in range(4)]
        entered_first = threading.Event()
        entered_second = threading.Event()
        release_first = threading.Event()
        state_lock = threading.Lock()
        active = [0]
        max_active = [0]

        def controlled_spawn(spec):
            with state_lock:
                active[0] += 1
                max_active[0] = max(max_active[0], active[0])
                count = active[0]
            if count == 1:
                entered_first.set()
                release_first.wait(timeout=5.0)
            else:
                entered_second.set()
            try:
                return {
                    "pool": FakePool(spec.id, ctx=spec.ctx),
                    "tok": FakeTok(),
                    "measured_vram_mib": spec.vram_est_mib,
                    "tag_details": {"id": spec.id},
                    "native_ctx_len": spec.ctx,
                }
            finally:
                with state_lock:
                    active[0] -= 1

        reg = make_registry(specs, controlled_spawn, budget=res.BudgetConfig(
            card_total_mib=32656, vram_reserve_mib=1024, mem_available_floor_mib=1024
        ))
        self.addCleanup(reg.close)
        entries = [reg.resolve(s.id) for s in specs]

        barrier = threading.Barrier(len(specs) + 1)
        errors: list[BaseException] = []

        def worker(entry):
            try:
                barrier.wait(timeout=5.0)
                reg.ensure_loaded(entry)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(e,), daemon=True) for e in entries]
        for t in threads:
            t.start()
        barrier.wait(timeout=5.0)
        self.assertTrue(entered_first.wait(timeout=3.0), "first spawn never started")
        # With serialized cold loads, no second spawn can overlap the blocked first spawn.
        entered_second.wait(timeout=0.15)
        self.assertEqual(max_active[0], 1, "cold loads overlapped inside spawn_fn")
        release_first.set()

        for t in threads:
            t.join(timeout=5.0)
        self.assertTrue(all(not t.is_alive() for t in threads), "worker thread stuck")
        self.assertEqual(errors, [])
        self.assertEqual(max_active[0], 1)
        self.assertTrue(all(e.state == "ready" for e in entries))

    def test_4b_same_entry_concurrent_ensure_loads_spawns_once(self):
        spec = make_spec("m-single", roles=("main",))
        inner_spawn = SpawnRecorder()
        spawn_entered = threading.Event()
        spawn_release = threading.Event()

        def gated_spawn(s):
            spawn_entered.set()
            spawn_release.wait(timeout=5.0)
            return inner_spawn(s)

        reg = make_registry([spec], gated_spawn)
        self.addCleanup(reg.close)
        entry = reg.resolve("main")

        barrier = threading.Barrier(3)
        errors: list[BaseException] = []

        def worker():
            try:
                barrier.wait(timeout=5.0)
                reg.ensure_loaded(entry)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(2)]
        try:
            for t in threads:
                t.start()
            barrier.wait(timeout=5.0)
            self.assertTrue(spawn_entered.wait(timeout=3.0), "first spawn never entered")
        finally:
            spawn_release.set()
        for t in threads:
            t.join(timeout=5.0)
        self.assertEqual(errors, [])
        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(inner_spawn.specs.count("m-single"), 1)
        self.assertEqual(entry.state, "ready")

    def test_5_interactive_dequeues_before_translation_and_background(self):
        gate = make_gate(make_lane_policy())
        h_main = gate.acquire("interactive", 1, timeout_s=2.0)  # hold the single slot

        order: list[str] = []
        order_lock = threading.Lock()
        errors: list[BaseException] = []

        def worker(lane):
            handle = None
            try:
                handle = gate.acquire(lane, 1, timeout_s=5.0)
                with order_lock:
                    order.append(lane)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if handle is not None:
                    try:
                        _release_gate(gate, handle)
                    except BaseException as exc:
                        errors.append(exc)

        # Enqueue in reverse priority order; interactive arrives LAST yet must go FIRST.
        # Synchronize on queue-state depth instead of fixed sleeps.
        threads = []
        for i, lane in enumerate(("background", "translation", "interactive"), start=1):
            t = threading.Thread(target=worker, args=(lane,), daemon=True)
            t.start()
            threads.append(t)
            _wait_for_waiters(gate, i)

        self.assertEqual(gate.waiting, 3)
        _release_gate(gate, h_main)  # free the slot held by main
        for t in threads:
            t.join(timeout=5.0)
        self.assertEqual(errors, [])
        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(order, ["interactive", "translation", "background"])

    def test_5b_background_respects_reserved_higher_slots(self):
        policy = make_lane_policy(reserve_slots={"background": 2})
        gate = make_gate(policy)
        max_concurrent = 4
        reserve = 2  # background cap = max(1, 4 - 2) = 2

        errors: list[BaseException] = []

        def holder(lane, acquired_evt, release_evt):
            got = False
            handle = None
            try:
                handle = gate.acquire(lane, max_concurrent, reserve_for_higher=reserve, timeout_s=5.0)
                got = True
                acquired_evt.set()
                release_evt.wait(timeout=5.0)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if got:
                    try:
                        _release_gate(gate, handle)
                    except BaseException as exc:
                        errors.append(exc)

        bg1_acq, bg1_rel = threading.Event(), threading.Event()
        bg2_acq, bg2_rel = threading.Event(), threading.Event()
        bg3_acq, bg3_rel = threading.Event(), threading.Event()
        inter_acq, inter_rel = threading.Event(), threading.Event()

        t_bg1 = threading.Thread(target=holder, args=("background", bg1_acq, bg1_rel), daemon=True)
        t_bg2 = threading.Thread(target=holder, args=("background", bg2_acq, bg2_rel), daemon=True)
        t_bg3 = threading.Thread(target=holder, args=("background", bg3_acq, bg3_rel), daemon=True)
        t_inter = threading.Thread(target=holder, args=("interactive", inter_acq, inter_rel), daemon=True)
        all_threads = (t_bg1, t_bg2, t_bg3, t_inter)
        try:
            t_bg1.start()
            t_bg2.start()
            self.assertTrue(bg1_acq.wait(timeout=2.0))
            self.assertTrue(bg2_acq.wait(timeout=2.0))

            # Third background must block at cap=2 even though 2 of 4 slots remain free.
            t_bg3.start()
            _wait_for_waiters(gate, 1)
            # Deterministic non-occurrence check: Event.wait returns immediately if bg3 wrongly wakes.
            self.assertFalse(bg3_acq.wait(timeout=0.1), "background exceeded reserved slot cap")

            # Interactive still gets through immediately using reserved headroom.
            t_inter.start()
            self.assertTrue(inter_acq.wait(timeout=1.5), "interactive starved behind background")
            self.assertFalse(bg3_acq.is_set(), "background acquired while higher lane held headroom")
        finally:
            # Cleanup: unblock all holders even if an assertion above failed.
            for ev in (bg1_rel, bg2_rel, bg3_rel, inter_rel):
                ev.set()
            for t in all_threads:
                t.join(timeout=5.0)
        self.assertFalse(any(t.is_alive() for t in all_threads))
        self.assertEqual(errors, [])

    def test_5c_aging_promotes_background_ahead_of_newer_translation(self):
        policy = make_lane_policy(
            aging_s={"interactive": 0.0, "translation": 10.0, "background": 0.05},
            reserve_slots={"background": 0},
        )
        now = [1000.0]
        gate = make_gate(policy, clock_fn=lambda: now[0])
        h_main = gate.acquire("interactive", 1, timeout_s=60.0)  # hold single slot

        order: list[str] = []
        order_lock = threading.Lock()
        errors: list[BaseException] = []

        def worker(lane):
            handle = None
            try:
                handle = gate.acquire(lane, 1, timeout_s=10.0)
                with order_lock:
                    order.append(lane)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if handle is not None:
                    try:
                        _release_gate(gate, handle)
                    except BaseException as exc:
                        errors.append(exc)

        bg_thread = threading.Thread(target=worker, args=("background",), daemon=True)
        bg_thread.start()
        _wait_for_waiters(gate, 1)
        # Advance the injected clock past the 0.05s aging window (no real-time sleep).
        now[0] += 1.0

        tr_thread = threading.Thread(target=worker, args=("translation",), daemon=True)
        tr_thread.start()
        _wait_for_waiters(gate, 2)

        _release_gate(gate, h_main)
        bg_thread.join(timeout=5.0)
        tr_thread.join(timeout=5.0)
        self.assertEqual(errors, [])
        self.assertFalse(bg_thread.is_alive() or tr_thread.is_alive())
        self.assertEqual(order, ["background", "translation"])

    def test_5d_expired_waiter_after_wait_never_acquires_freed_slot(self):
        # Astra P2 #1: deadline must be checked before granting a slot after waking from wait.
        now = [5000.0]
        gate = make_gate(make_lane_policy(), clock_fn=lambda: now[0])
        h_main = gate.acquire("interactive", 1, timeout_s=60.0)
        outcomes: list[object] = []
        errors: list[BaseException] = []

        def waiter():
            handle = None
            try:
                handle = gate.acquire("background", 1, timeout_s=5.0)
                outcomes.append(handle)
            except BaseException as exc:
                outcomes.append(exc)
                if not isinstance(exc, res.PriorityQueueTimeoutError):
                    errors.append(exc)
            finally:
                if handle is not None:
                    try:
                        _release_gate(gate, handle)
                    except BaseException as exc:
                        errors.append(exc)

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        _wait_for_waiters(gate, 1)

        # Move past the waiter's 5s deadline, then free the slot so it wakes up.
        now[0] += 10.0
        _release_gate(gate, h_main)
        t.join(timeout=3.0)

        self.assertFalse(t.is_alive(), "expired waiter thread did not exit")
        self.assertEqual(errors, [])
        self.assertEqual(len(outcomes), 1)
        self.assertIsInstance(
            outcomes[0], res.PriorityQueueTimeoutError,
            f"expired waiter acquired a freed slot instead of timing out: {outcomes[0]!r}",
        )
        self.assertEqual(gate.waiting, 0)
        self.assertEqual(gate.in_flight, 0, "expired waiter leaked a held slot")

    def test_5e_out_of_order_handle_release_preserves_lane_counts(self):
        # Astra P2 #2: releasing handles out of order on ONE thread must release the exact slot,
        # not just the first holder on that thread.
        gate = make_gate(make_lane_policy())
        max_concurrent = 4
        reserve = 2  # background lane cap = 2

        # All three handles acquired on the MAIN thread: bg (1), inter (2), bg (3).
        h_bg1 = gate.acquire("background", max_concurrent, reserve_for_higher=reserve, timeout_s=2.0)
        h_inter = gate.acquire("interactive", max_concurrent, reserve_for_higher=reserve, timeout_s=2.0)
        h_bg2 = gate.acquire("background", max_concurrent, reserve_for_higher=reserve, timeout_s=2.0)
        self.assertEqual(gate.in_flight, 3)
        self.assertNotEqual(h_bg1, h_inter)
        self.assertNotEqual(h_bg1, h_bg2)
        self.assertNotEqual(h_inter, h_bg2)

        bg_acquired = threading.Event()
        bg_release = threading.Event()
        bg_handles: list[object] = []
        errors: list[BaseException] = []

        def bg_waiter():
            handle = None
            try:
                handle = gate.acquire("background", max_concurrent, reserve_for_higher=reserve, timeout_s=5.0)
                bg_handles.append(handle)
                bg_acquired.set()
                bg_release.wait(timeout=5.0)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if handle is not None:
                    try:
                        _release_gate(gate, handle)
                    except BaseException as exc:
                        errors.append(exc)

        t = threading.Thread(target=bg_waiter, daemon=True)
        t.start()
        try:
            _wait_for_waiters(gate, 1)
            # Release INTERACTIVE handle out of order: background holders (2 of cap 2) are untouched.
            _release_gate(gate, h_inter)
            self.assertFalse(
                bg_acquired.wait(timeout=0.15),
                "releasing an interactive handle on the same thread freed a background slot",
            )
            self.assertEqual(gate.in_flight, 2)

            # Now release a BACKGROUND handle: bg occupancy drops below cap so bg_waiter must enter.
            _release_gate(gate, h_bg2)
            self.assertTrue(bg_acquired.wait(timeout=2.0), "background waiter not woken after bg slot freed")
        finally:
            bg_release.set()
            t.join(timeout=3.0)
            _release_gate(gate, h_bg1)
        self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(gate.in_flight, 0)
        self.assertEqual(gate.waiting, 0)

    def test_5f_cancel_event_unqueues_waiter_promptly(self):
        # Astra P2 #4: disconnected clients cancel out of the priority queue cleanly.
        gate = make_gate(make_lane_policy())
        h_main = gate.acquire("interactive", 1, timeout_s=5.0)
        cancel_ev = threading.Event()
        outcomes: list[BaseException] = []

        def waiter():
            try:
                gate.acquire("background", 1, timeout_s=30.0, cancel_event=cancel_ev)
            except BaseException as exc:
                outcomes.append(exc)

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        try:
            _wait_for_waiters(gate, 1)
            cancel_ev.set()
            t.join(timeout=2.0)
        finally:
            cancel_ev.set()
            _release_gate(gate, h_main)

        self.assertFalse(t.is_alive(), "cancelled waiter stayed blocked in lane queue")
        self.assertEqual(len(outcomes), 1, f"cancelled waiter returned normally: {outcomes}")
        self.assertIsInstance(outcomes[0], (TimeoutError, RuntimeError))
        self.assertEqual(gate.waiting, 0, "cancelled waiter not removed from queue")
        self.assertEqual(gate.in_flight, 0, "cancelled waiter leaked a held slot")


class CorsAndAuthTests(unittest.TestCase):
    def test_6_pna_cors_security(self):
        with self.assertRaises(res.StudioConfigError):
            res.CorsConfig(origins=("*",), allow_private_network=True).validate()

        cors = res.CorsConfig(
            origins=("https://socialstream.ninja", "https://tts.rocks"),
            allow_private_network=True,
        )
        cors.validate()
        origin = "https://socialstream.ninja"
        h = cors.headers_for(origin, request_pna=True)
        self.assertEqual(h.get("Access-Control-Allow-Origin"), origin)
        self.assertEqual(h.get("Access-Control-Allow-Private-Network"), "true")
        self.assertIn("Origin", h.get("Vary", ""))

        allow_headers = h.get("Access-Control-Allow-Headers", "")
        self.assertIn("X-Arcane-Priority", allow_headers)
        self.assertIn("X-Arcane-Pair-Token", allow_headers)
        expose_headers = h.get("Access-Control-Expose-Headers", "")
        self.assertIn("X-Arcane-Model", expose_headers)
        self.assertIn("X-Arcane-Lane", expose_headers)

        # Also on preflight with PNA request.
        pre = cors.headers_for(origin, request_pna=True, is_preflight=True)
        self.assertEqual(pre.get("Access-Control-Allow-Origin"), origin)

        # Prefix/suffix-spoofed and foreign origins get nothing at all.
        for bad in (
            "https://evil-socialstream.ninja",
            "https://socialstream.ninja.evil.com",
            "https://socialstream.ninja:evil",
            "null",
            "",
            None,
        ):
            with self.subTest(origin=bad):
                self.assertEqual(cors.headers_for(bad, request_pna=True), {})

        # Wildcard origins never emit PNA even if allow_private_network somehow bypassed validation.
        wild = res.CorsConfig(origins=("*",), allow_private_network=False)
        self.assertNotIn("Access-Control-Allow-Private-Network", wild.headers_for(origin, request_pna=True))

    def test_6b_mixed_wildcard_cors_rejected_and_wildcard_headers_consistent(self):
        # Carbon P1 #1 + Astra P2 #5: mixing "*" with explicit origins is invalid.
        for pna in (False, True):
            with self.subTest(allow_private_network=pna):
                with self.assertRaises(res.StudioConfigError):
                    res.CorsConfig(origins=("*", "https://a.com"), allow_private_network=pna).validate()

        # Wildcard-only config must produce a consistent header mapping (never a partial dict
        # that later raises KeyError when indexing allow/expose header keys).
        wild = res.CorsConfig(origins=("*",), allow_private_network=False)
        wild.validate()
        for is_preflight in (False, True):
            h = wild.headers_for("https://a.com", request_pna=True, is_preflight=is_preflight)
            self.assertIsInstance(h, dict)
            if h:
                self.assertEqual(h.get("Access-Control-Allow-Origin"), "*")
                self.assertNotIn("Access-Control-Allow-Private-Network", h)

    def test_7_pairing_token_permissions_and_verify(self):
        with tempfile.TemporaryDirectory() as td:
            token_path = Path(td) / "nested" / "studio.token"
            auth = res.AuthConfig(
                token_env="ARCANE_P1C_TEST_DEFINITELY_UNSET_ENV",
                token_file=str(token_path),
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ARCANE_P1C_TEST_DEFINITELY_UNSET_ENV", None)
                tok = res.load_or_create_token(auth)
                self.assertIsInstance(tok, str)
                self.assertGreaterEqual(len(tok), 16)
                self.assertTrue(token_path.is_file())
                mode = stat.S_IMODE(token_path.stat().st_mode)
                self.assertEqual(mode, 0o600, f"expected 0o600 token file, got {oct(mode)}")
                self.assertEqual(stat.S_IMODE(token_path.parent.stat().st_mode) & 0o077, 0)

                # Reuses existing file token; explicit token and env take precedence.
                self.assertEqual(res.load_or_create_token(auth), tok)
                self.assertEqual(res.load_or_create_token(res.AuthConfig(
                    token="explicit-tok", token_env=auth.token_env, token_file=str(token_path)
                )), "explicit-tok")
                with mock.patch.dict(os.environ, {auth.token_env: "env-tok"}):
                    self.assertEqual(res.load_or_create_token(auth), "env-tok")

            good_headers_bearer = {"Authorization": f"Bearer {tok}"}
            good_headers_pair = {"X-Arcane-Pair-Token": tok}

            # Authenticated endpoint checks.
            self.assertFalse(res.verify_request("/v1/chat/completions", "POST", {}, tok))
            self.assertFalse(res.verify_request(
                "/v1/chat/completions", "POST", {"Authorization": "Bearer wrong-token"}, tok))
            self.assertFalse(res.verify_request(
                "/v1/chat/completions", "POST", {"X-Arcane-Pair-Token": tok + "x"}, tok))
            self.assertTrue(res.verify_request("/v1/chat/completions", "POST", good_headers_bearer, tok))
            self.assertTrue(res.verify_request("/v1/chat/completions", "POST", good_headers_pair, tok))
            self.assertTrue(res.verify_request("/v1/models", "GET", good_headers_bearer, tok))

            # OPTIONS preflight bypasses auth even without token.
            self.assertTrue(res.verify_request("/v1/chat/completions", "OPTIONS", {}, tok))
            self.assertTrue(res.verify_request("/v1/chat/completions", "options", {}, tok))

            # Exempt paths, including query strings (for safe GET requests).
            for path in ("/health", "/api/version", "/health?verbose=1", "/api/version?x=1"):
                with self.subTest(path=path):
                    self.assertTrue(res.verify_request(path, "GET", {}, tok))

            # Traversal-looking paths are NOT exempt.
            for bad_path in ("/health/../v1/models", "/health/../v1/chat/completions", "/health/extra"):
                self.assertFalse(res.verify_request(bad_path, "GET", {}, tok))

            # Custom exempt_paths honored.
            self.assertTrue(res.verify_request(
                "/custom", "GET", {}, tok, exempt_paths=("/health", "/custom")))

            # Empty configured token disables auth.
            self.assertTrue(res.verify_request("/v1/chat/completions", "POST", {}, ""))

    def test_7b_existing_loose_token_file_tightened_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            env_name = "ARCANE_P1C_TEST_TOKEN_FILE_ENV_UNSET"
            env = {env_name: ""}

            # Existing 0o644 regular token file must be tightened to 0o600 (or rejected).
            loose = td_path / "loose.token"
            loose.write_text("existing-secret-token-0123456789\n", encoding="utf-8")
            os.chmod(loose, 0o644)
            auth = res.AuthConfig(token_env=env_name, token_file=str(loose))
            with mock.patch.dict(os.environ, env, clear=False):
                try:
                    tok = res.load_or_create_token(auth)
                except res.StudioConfigError:
                    tok = None
                if tok is not None:
                    self.assertEqual(tok, "existing-secret-token-0123456789")
                    mode = stat.S_IMODE(loose.stat().st_mode)
                    self.assertEqual(mode, 0o600, f"loose token file mode not tightened: {oct(mode)}")

            # Symlink token files must be rejected (never followed).
            target = td_path / "real.token"
            target.write_text("real-token\n", encoding="utf-8")
            os.chmod(target, 0o600)
            link = td_path / "link.token"
            os.symlink(target, link)
            auth_link = res.AuthConfig(token_env=env_name, token_file=str(link))
            with mock.patch.dict(os.environ, env, clear=False):
                with self.assertRaises(res.StudioConfigError):
                    res.load_or_create_token(auth_link)

            # Dangling symlink must also be rejected rather than overwritten through the link.
            dangling = td_path / "dangling.token"
            os.symlink(td_path / "does-not-exist.token", dangling)
            with mock.patch.dict(os.environ, env, clear=False):
                with self.assertRaises(res.StudioConfigError):
                    res.load_or_create_token(
                        res.AuthConfig(token_env=env_name, token_file=str(dangling)))

    def test_7c_verify_request_exempt_paths_method_scoped(self):
        # Carbon P2 #10: exempt paths apply to GET/HEAD and OPTIONS, never POST/DELETE.
        tok = "secret-token"
        self.assertTrue(res.verify_request("/health", "GET", {}, tok))
        self.assertTrue(res.verify_request("/health", "HEAD", {}, tok))
        self.assertTrue(res.verify_request("/health", "OPTIONS", {}, tok))
        self.assertTrue(res.verify_request("/health", "get", {}, tok))
        for method in ("POST", "DELETE", "PUT", "PATCH"):
            with self.subTest(method=method):
                self.assertFalse(res.verify_request("/health", method, {}, tok))
                self.assertFalse(res.verify_request("/api/version", method, {}, tok))
                self.assertFalse(res.verify_request("/health?x=1", method, {}, tok))


class StudioConfigLoaderTests(unittest.TestCase):
    def _valid_payload(self, token_path: Path) -> dict:
        return {
            "version": 1,
            "host": "127.0.0.1",
            "port": 18001,
            "auth": {
                "token_env": "ARCANE_P1C_TEST_TOKEN",
                "token_file": str(token_path),
                "exempt_paths": ["/health", "/api/version"],
            },
            "cors": {
                "origins": ["https://socialstream.ninja", "https://tts.rocks"],
                "allow_private_network": True,
            },
            "budget": {
                "card_total_mib": 32656,
                "vram_reserve_mib": 1024,
                "mem_available_floor_mib": 8192,
                "max_concurrent_loads": 1,
                "second_process_margin_mib": 512,
            },
            "lanes": {
                "interactive": {"rank": 0, "aging_s": 0},
                "translation": {"rank": 1, "aging_s": 10},
                "background": {"rank": 2, "aging_s": 30, "reserve_slots": 2},
            },
            "models": [
                {
                    "id": "muse-main",
                    "roles": ["main"],
                    "kind": "llm",
                    "model_path": "/tmp/muse.gguf",
                    "card": "0",
                    "ctx": 16384,
                    "kv": "q8_0",
                    "mode": "balanced",
                    "slots": 4,
                    "pin": True,
                    "vram_est_mib": 11500,
                    "host_ram_est_mib": 6700,
                    "default_lane": "interactive",
                    "env": {"B70_MUSE_HYBRID_KV": "1"},
                },
                {
                    "id": "qwen-fast",
                    "roles": ["fast", "translator"],
                    "kind": "llm",
                    "model_path": "/tmp/qwen.gguf",
                    "card": "0",
                    "ctx": 4096,
                    "kv": "f16",
                    "mode": "balanced",
                    "slots": 1,
                    "pin": False,
                    "idle_ttl_s": 60,
                    "vram_est_mib": 3200,
                    "host_ram_est_mib": 1024,
                    "default_lane": "translation",
                    "env": {},
                },
            ],
        }

    def _write_and_load(self, payload: dict, path: Path) -> res.StudioConfig:
        path.write_text(json.dumps(payload), encoding="utf-8")
        return res.load_studio_config(path)

    def test_8_load_studio_config_valid_and_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "studio.json"
            token_path = Path(td) / "token"
            payload = self._valid_payload(token_path)

            cfg = self._write_and_load(payload, cfg_path)
            self.assertEqual(cfg.version, 1)
            self.assertEqual(len(cfg.models), 2)
            self.assertEqual(cfg.models[0].id, "muse-main")
            self.assertEqual(tuple(cfg.models[1].roles), ("fast", "translator"))
            self.assertTrue(cfg.cors.allow_private_network)
            self.assertEqual(cfg.budget.second_process_margin_mib, 512)
            # Loader must not create/read real token files on disk.
            self.assertFalse(token_path.exists())

            # version != 1 rejected.
            bad_version = dict(payload, version=2)
            with self.assertRaises(res.StudioConfigError):
                self._write_and_load(bad_version, cfg_path)

            # Duplicate model IDs rejected.
            dup_ids = json.loads(json.dumps(payload))
            dup_ids["models"][1]["id"] = "muse-main"
            with self.assertRaises(res.StudioConfigError):
                self._write_and_load(dup_ids, cfg_path)

            # Duplicate role aliases across models rejected.
            dup_roles = json.loads(json.dumps(payload))
            dup_roles["models"][1]["roles"] = ["main", "translator"]
            with self.assertRaises(res.StudioConfigError):
                self._write_and_load(dup_roles, cfg_path)

            # Wildcard origin combined with PNA rejected.
            bad_pna = json.loads(json.dumps(payload))
            bad_pna["cors"] = {"origins": ["*"], "allow_private_network": True}
            with self.assertRaises(res.StudioConfigError):
                self._write_and_load(bad_pna, cfg_path)

            # Mixed wildcard + explicit origins rejected even without PNA.
            mixed_cors = json.loads(json.dumps(payload))
            mixed_cors["cors"] = {"origins": ["*", "https://a.com"], "allow_private_network": False}
            with self.assertRaises(res.StudioConfigError):
                self._write_and_load(mixed_cors, cfg_path)

    def test_8b_example_studio_json_loads(self):
        example = Path(__file__).resolve().parent / "examples" / "arcane-studio.example.json"
        self.assertTrue(example.is_file(), f"example config missing: {example}")
        cfg = res.load_studio_config(example)
        self.assertEqual(cfg.version, 1)
        self.assertTrue(cfg.models)
        ids = [m.id for m in cfg.models]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("muse-gsq-iq3xxs", ids)
        self.assertIn("qwen3.5-4b-q4km", ids)
        self.assertTrue(cfg.cors.allow_private_network)
        self.assertNotIn("*", cfg.cors.origins)
        for spec in cfg.models:
            if spec.kind == "llm":
                self.assertGreater(spec.vram_est_mib, 0)
                self.assertGreater(spec.host_ram_est_mib, 0)

    def test_8c_config_rejects_zero_llm_estimates_and_canonicalizes_cards(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "studio.json"
            base = self._valid_payload(Path(td) / "token")

            for idx in (0, 1):
                for key in ("vram_est_mib", "host_ram_est_mib"):
                    for val in (0, -1):
                        with self.subTest(idx=idx, key=key, val=val):
                            p = json.loads(json.dumps(base))
                            p["models"][idx][key] = val
                            with self.assertRaises(res.StudioConfigError):
                                self._write_and_load(p, cfg_path)
                    missing = json.loads(json.dumps(base))
                    del missing["models"][idx][key]
                    with self.assertRaises(res.StudioConfigError):
                        self._write_and_load(missing, cfg_path)

            # Non-LLM reserved entries are allowed to have zero estimates.
            non_llm = json.loads(json.dumps(base))
            non_llm["models"].append({
                "id": "ears-stt", "kind": "stt", "model_path": "/tmp/stt.gguf",
                "vram_est_mib": 0, "host_ram_est_mib": 0,
            })
            cfg_non = self._write_and_load(non_llm, cfg_path)
            self.assertEqual(cfg_non.models[-1].kind, "stt")

            # Card IDs canonicalize so "00" == "0" and "0,01" == "0,1".
            c = json.loads(json.dumps(base))
            c["models"][0]["card"] = "00"
            c["models"][1]["card"] = "0,01"
            loaded = self._write_and_load(c, cfg_path)
            self.assertEqual(loaded.models[0].card, "0")
            self.assertEqual(loaded.models[1].card, "0,1")

            # Duplicate canonical cards in a comma-separated list rejected.
            dup_card = json.loads(json.dumps(base))
            dup_card["models"][0]["card"] = "0,00"
            with self.assertRaises(res.StudioConfigError):
                self._write_and_load(dup_card, cfg_path)

            for bad_card in ("-1", "abc", "0,-1"):
                with self.subTest(card=bad_card):
                    bc = json.loads(json.dumps(base))
                    bc["models"][0]["card"] = bad_card
                    with self.assertRaises(res.StudioConfigError):
                        self._write_and_load(bc, cfg_path)


class FacadeAndListingTests(unittest.TestCase):
    def test_9_facade_and_listing_and_close(self):
        specs = [
            make_spec("muse-main", roles=("main",), pin=True),
            make_spec("qwen-fast", roles=("fast", "translator"), default_lane="translation"),
        ]
        spawn = SpawnRecorder()
        reg = make_registry(specs, spawn)
        reg.ensure_loaded(reg.resolve("main"))
        reg.ensure_loaded(reg.resolve("fast"))

        entry, replica = reg.acquire("main", lane="interactive", timeout_s=2.0)
        self.assertEqual(entry.spec.id, "muse-main")
        self.assertIsNotNone(replica)
        reg.release(entry, replica, gen_tokens=16)

        # Default lane for translator role can also be acquired/released.
        e2, r2 = reg.acquire("translator", timeout_s=2.0)
        self.assertEqual(e2.spec.id, "qwen-fast")
        reg.release(e2, r2)

        models_list = reg.models_list()
        self.assertIsInstance(models_list, list)
        listed_ids = {m.get("id") for m in models_list}
        for expected in ("muse-main", "main", "qwen-fast", "fast", "translator"):
            self.assertIn(expected, listed_ids)
        for item in models_list:
            self.assertEqual(item.get("owned_by"), "arcane")

        tags = reg.tags_list()
        self.assertIsInstance(tags, list)
        tag_names = {t.get("name") or t.get("model") for t in tags}
        self.assertIn("muse-main", tag_names)
        self.assertIn("qwen-fast", tag_names)

        summary = reg.health_summary()
        self.assertIsInstance(summary, dict)
        json.dumps(summary, default=str)  # must be JSON-serializable for /health

        self.assertIsNotNone(reg.primary)
        self.assertIsNotNone(reg.replicas)
        retired = reg.all_retired()
        self.assertIsInstance(retired, (list, tuple))

        pool1 = spawn.pool_for("muse-main")
        pool2 = spawn.pool_for("qwen-fast")
        reg.close()
        self.assertTrue(pool1.closed, "close() must close primary pool")
        self.assertTrue(pool2.closed, "close() must close secondary pool")


class HttpIntegrationTests(unittest.TestCase):
    def test_10_http_models_tags_health_auth_and_pna_preflight(self):
        token = "test-pair-token-0123456789abcdef"
        cors = res.CorsConfig(
            origins=("https://socialstream.ninja",), allow_private_network=True
        )
        models = [
            make_spec("muse-main", roles=("main",), pin=True),
            make_spec("qwen-fast", roles=("fast", "translator")),
        ]
        srv = StudioHttpServer(self, models, token=token, cors=cors, model_name="muse-main")
        self.assertIn("--studio-config", srv.server_mod.build_arg_parser().format_help())

        reg, spawn = srv.reg, srv.spawn
        reg.ensure_loaded(reg.resolve("main"))
        reg.ensure_loaded(reg.resolve("fast"))

        # /health exempt from auth.
        status, _, _ = srv.request("GET", "/health", auth=False)
        self.assertEqual(status, 200)

        # Auth gate on protected endpoints.
        status, _, _ = srv.request("GET", "/v1/models", auth=False)
        self.assertEqual(status, 401)
        status, _, data = srv.json_request(
            "GET", "/v1/models", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(status, 200)
        ids = {m.get("id") for m in data.get("data", [])}
        self.assertIn("muse-main", ids)
        self.assertIn("main", ids)
        self.assertIn("qwen-fast", ids)

        # Also X-Arcane-Pair-Token accepted.
        status, _, _ = srv.request("GET", "/api/tags", {"X-Arcane-Pair-Token": token})
        self.assertEqual(status, 200)
        status, _, _ = srv.request("GET", "/api/tags", auth=False)
        self.assertEqual(status, 401)

        # PNA preflight: OPTIONS without token succeeds with exact origin + PNA headers.
        status, hdrs, _ = srv.request(
            "OPTIONS",
            "/v1/chat/completions",
            headers={
                "Origin": "https://socialstream.ninja",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,x-arcane-priority",
                "Access-Control-Request-Private-Network": "true",
            },
            auth=False,
        )
        self.assertIn(status, (200, 204))
        self.assertEqual(hdrs.get("access-control-allow-origin"), "https://socialstream.ninja")
        self.assertEqual(hdrs.get("access-control-allow-private-network"), "true")

        # Foreign origin gets no Allow-Origin / PNA even on preflight.
        status, hdrs, _ = srv.request(
            "OPTIONS",
            "/v1/chat/completions",
            headers={
                "Origin": "https://evil-socialstream.ninja",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Private-Network": "true",
            },
            auth=False,
        )
        self.assertNotIn("access-control-allow-private-network", hdrs)
        self.assertNotEqual(hdrs.get("access-control-allow-origin"), "https://evil-socialstream.ninja")


class HttpAuditRegressionTests(unittest.TestCase):
    """HTTP regression tests for Wave-P1C server audit findings (Astra P1 #5, P2 #5-9; Carbon P1 #1, P2 #5)."""

    def test_h1_query_strings_traversal_and_auth_before_body_read(self):
        models = [make_spec("muse-main", roles=("main",), pin=True)]
        srv = StudioHttpServer(self, models)

        # Query strings on exempt GET endpoints return 200 without a token.
        for path in ("/health?verbose=1", "/api/version?x=1", "/health", "/api/version"):
            with self.subTest(path=path):
                status, _, _ = srv.request("GET", path, auth=False)
                self.assertEqual(status, 200, f"{path} returned {status}")

        # Traversal path is NOT treated as /health and never leaks /v1/models unauthenticated.
        for path in ("/health/../v1/models", "/health/../v1/models?from=/health"):
            status, _, _ = srv.request("GET", path, auth=False)
            self.assertEqual(status, 401, f"traversal path {path} bypassed auth")

        # POST/DELETE on protected AND exempt paths require auth BEFORE reading any request body.
        # Send large Content-Length headers with zero body bytes and expect a 401 status line.
        for method, path in (
            ("POST", "/v1/chat/completions"),
            ("POST", "/api/chat"),
            ("DELETE", "/v1/audio/live/sessions/abc"),
            ("POST", "/health"),
            ("DELETE", "/api/version"),
        ):
            with self.subTest(method=method, path=path):
                line = srv.raw_without_body(method, path, content_length=65536)
                self.assertIn(" 401 ", line, f"expected 401 before body read, got {line!r}")

        # Server is still healthy and usable after rejected unauthenticated uploads.
        status, _, _ = srv.request("GET", "/health")
        self.assertEqual(status, 200)

    def test_h2_validation_before_loading_and_eviction(self):
        # Astra P1 #5: invalid n=2 must return 400 BEFORE evicting a healthy resident model.
        models = [
            make_spec("m-healthy", roles=("main",), vram_est_mib=12000, pin=False),
            make_spec("m-target", roles=("fast",), vram_est_mib=12000, pin=False),
        ]
        budget = res.BudgetConfig(
            card_total_mib=20000, vram_reserve_mib=1000,
            mem_available_floor_mib=1024, max_concurrent_loads=1,
            second_process_margin_mib=0,
        )
        srv = StudioHttpServer(self, models, budget=budget)
        healthy_entry = srv.reg.ensure_loaded(srv.reg.resolve("m-healthy"))
        healthy_pool = healthy_entry.pool

        status, hdrs, body = srv.json_request(
            "POST", "/v1/chat/completions",
            {"model": "m-target", "messages": [{"role": "user", "content": "hi"}], "n": 2, "max_tokens": 8},
        )
        self.assertEqual(status, 400, f"expected 400 for n=2, got {status}: {body}")
        self.assertEqual(healthy_entry.state, "ready", "healthy model evicted by invalid n=2 request")
        self.assertIs(healthy_entry.pool, healthy_pool, "healthy model pool replaced by invalid request")
        self.assertFalse(healthy_pool.closed, "healthy model pool closed by invalid n=2 request")
        self.assertNotIn("m-target", srv.spawn.specs, "invalid n=2 request loaded/evicted models before validating")

    def test_h3_actual_generation_and_per_entry_routing_headers(self):
        models = [
            make_spec("muse-main", roles=("main",), pin=True),
            make_spec("qwen-fast", roles=("fast", "translator"), default_lane="translation", pin=True),
        ]
        srv = StudioHttpServer(self, models)
        srv.reg.ensure_loaded(srv.reg.resolve("main"))
        srv.reg.ensure_loaded(srv.reg.resolve("qwen-fast"))

        # 1. Real non-streaming OpenAI generation via role alias + explicit priority header.
        status, hdrs, data = srv.json_request(
            "POST", "/v1/chat/completions",
            {"model": "translator", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 8},
            headers={"X-Arcane-Priority": "translation"},
        )
        self.assertEqual(status, 200, f"generation failed: {status} {data}")
        self.assertEqual(hdrs.get("x-arcane-model"), "qwen-fast")
        self.assertEqual(hdrs.get("x-arcane-lane"), "translation")
        self.assertEqual(data["model"], "qwen-fast")
        self.assertEqual(data["choices"][0]["message"]["content"], "ok")
        entry = srv.reg.resolve("qwen-fast")
        self.assertTrue(
            _wait_until(
                lambda: entry.in_flight == 0 and entry.pool is not None and entry.pool._in_flight == 0,
                timeout_s=3.0,
            ),
            f"handler release did not finish: in_flight={entry.in_flight} pool_in_flight={entry.pool._in_flight}",
        )
        self.assertEqual(entry.in_flight, 0)
        self.assertEqual(entry.pool._in_flight, 0)

        # Default lane comes from spec.default_lane when header omitted.
        status, hdrs, data = srv.json_request(
            "POST", "/v1/chat/completions",
            {"model": "fast", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 8},
        )
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("x-arcane-model"), "qwen-fast")
        self.assertEqual(hdrs.get("x-arcane-lane"), "translation")

        # 2. Invalid X-Arcane-Priority rejected with 400 without touching engines.
        status, hdrs, data = srv.json_request(
            "POST", "/v1/chat/completions",
            {"model": "main", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 8},
            headers={"X-Arcane-Priority": "bogus-lane"},
        )
        self.assertEqual(status, 400, f"bad priority returned {status}: {data}")
        main_entry = srv.reg.resolve("main")
        self.assertTrue(
            _wait_until(
                lambda: main_entry.in_flight == 0 and main_entry.pool._in_flight == 0,
                timeout_s=3.0,
            ),
        )
        self.assertEqual(main_entry.in_flight, 0)
        self.assertEqual(main_entry.pool._in_flight, 0)

    def test_h4_503_responses_include_retry_after_2(self):
        models = [
            make_spec("m-huge", roles=("main",), vram_est_mib=999999, host_ram_est_mib=512),
            make_spec("m-broken", roles=("fast",), vram_est_mib=4000, host_ram_est_mib=512),
        ]
        base_spawn = SpawnRecorder()

        def spawn(spec):
            if spec.id == "m-broken":
                raise RuntimeError("simulated engine launch failure")
            return base_spawn(spec)

        srv = StudioHttpServer(self, models, spawn=spawn)

        # Budget-exceeded 503.
        status, hdrs, data = srv.json_request(
            "POST", "/v1/chat/completions",
            {"model": "m-huge", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
        )
        self.assertEqual(status, 503, f"budget exceeded returned {status}: {data}")
        self.assertEqual(hdrs.get("retry-after"), "2")
        self.assertEqual(hdrs.get("x-arcane-model"), "m-huge")
        self.assertIn("x-arcane-lane", hdrs)

        # Model-unavailable 503 (after failed load, sticky error state on next request).
        for attempt in range(2):
            status, hdrs, data = srv.json_request(
                "POST", "/v1/chat/completions",
                {"model": "m-broken", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
                headers={"X-Arcane-Priority": "interactive"},
            )
            self.assertEqual(status, 503, f"broken model attempt {attempt} returned {status}: {data}")
            self.assertEqual(hdrs.get("retry-after"), "2", f"missing Retry-After on attempt {attempt}")
            self.assertEqual(hdrs.get("x-arcane-model"), "m-broken")
            self.assertEqual(hdrs.get("x-arcane-lane"), "interactive")

    def test_h5_image_only_ollama_keep_alive_zero_no_fake_unload(self):
        models = [make_spec("m-llm", roles=("main",), pin=True)]
        srv = StudioHttpServer(self, models)
        entry = srv.reg.ensure_loaded(srv.reg.resolve("m-llm"))

        # Pure keep_alive=0 unload probe (no prompt/messages/images) still gets an unload ack.
        status, _, data = srv.json_request(
            "POST", "/api/generate",
            {"model": "m-llm", "keep_alive": 0, "stream": False},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data.get("done_reason"), "unload")

        # Image-only generation with keep_alive=0 must NOT be misclassified as an unload probe.
        # A 1x1 PNG base64 payload; our fake model has vision=0, so real request handling rejects
        # or processes it as an image request, never as a fake unload acknowledgement.
        pixel_b64 = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        status, hdrs, raw = srv.request(
            "POST", "/api/generate",
            {"model": "m-llm", "images": [pixel_b64], "keep_alive": 0, "stream": False},
        )
        body = json.loads(raw) if raw else {}
        self.assertFalse(
            status == 200 and body.get("done_reason") == "unload",
            f"image-only keep_alive=0 returned fake unload acknowledgement: {status} {body}",
        )
        self.assertNotEqual(body.get("done_reason"), "unload")
        # Model must still be alive (never unloaded by an image request).
        self.assertEqual(entry.state, "ready")

    def test_h6_anthropic_messages_audio_kind_501_envelope(self):
        models = [
            make_spec("m-llm", roles=("main",), pin=True),
            make_spec("m-stt", kind="stt", roles=("ears",), vram_est_mib=512, host_ram_est_mib=512),
            make_spec("m-tts", kind="tts", roles=("mouth",), vram_est_mib=512, host_ram_est_mib=512),
        ]
        srv = StudioHttpServer(self, models)

        for model_id in ("m-stt", "m-tts"):
            with self.subTest(model=model_id):
                status, _, body = srv.json_request(
                    "POST", "/v1/messages",
                    {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
                )
                self.assertEqual(status, 501, f"{model_id} on /v1/messages returned {status}: {body}")
                self.assertEqual(body.get("type"), "error", f"not an Anthropic error envelope: {body}")
                self.assertIsInstance(body.get("error"), dict)
                self.assertIn("message", body["error"])

        # OpenAI endpoint for non-LLM kinds also returns clean 501 and does not spawn them.
        status, _, body = srv.json_request(
            "POST", "/v1/chat/completions",
            {"model": "ears", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        self.assertEqual(status, 501)
        self.assertNotIn("m-stt", srv.spawn.specs)
        self.assertNotIn("m-tts", srv.spawn.specs)

    def test_h7_api_tags_uses_cached_tag_details_without_reread(self):
        models = [
            make_spec("muse-main", roles=("main", "chat"), pin=True),
            make_spec("qwen-fast", roles=("fast",), pin=True),
        ]
        srv = StudioHttpServer(self, models)
        e_main = srv.reg.ensure_loaded(srv.reg.resolve("muse-main"))
        e_fast = srv.reg.ensure_loaded(srv.reg.resolve("qwen-fast"))
        cached_main = dict(e_main.tag_details)
        cached_fast = dict(e_fast.tag_details)
        self.assertTrue(cached_main.get("marker"))
        self.assertTrue(cached_fast.get("marker"))

        # Patch GGUF readers AFTER handler construction: /api/tags must serve cached entry.tag_details,
        # not re-read GGUF headers per alias and overwrite entry metadata (Astra P2 #8).
        fake_disk_details = ({"family": "from-disk-not-cache"}, 999, "deadbeef")
        with mock.patch.object(srv.server_mod, "ollama_model_details", return_value=fake_disk_details) as m_details, \
                mock.patch.object(srv.server_mod, "gguf_architecture", return_value="disk-arch") as m_arch:
            status, _, data = srv.json_request("GET", "/api/tags")
            self.assertEqual(status, 200)
            tags = data.get("models", [])
            self.assertTrue(tags)
            for tag in tags:
                if tag["name"] in ("muse-main", "main", "chat"):
                    self.assertEqual(tag.get("details"), cached_main, f"tag {tag['name']} lost cached tag_details")
                elif tag["name"] in ("qwen-fast", "fast"):
                    self.assertEqual(tag.get("details"), cached_fast, f"tag {tag['name']} lost cached tag_details")
            # At most one metadata read per model (ideally zero); never once per alias (4+ reads).
            self.assertLessEqual(m_details.call_count, len(models))
            self.assertLessEqual(m_arch.call_count, len(models))

    def test_h8_wildcard_cors_preflight_never_raises_keyerror(self):
        # Wildcard-only Studio CORS must work end-to-end and advertise priority/pair headers.
        models = [make_spec("m-llm", roles=("main",), pin=True)]
        cors = res.CorsConfig(origins=("*",), allow_private_network=False)
        srv = StudioHttpServer(self, models, cors=cors)

        status, hdrs, _ = srv.request(
            "OPTIONS", "/v1/chat/completions",
            headers={
                "Origin": "https://a.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,x-arcane-priority",
            },
            auth=False,
        )
        self.assertIn(status, (200, 204))
        self.assertEqual(hdrs.get("access-control-allow-origin"), "*")
        allow = hdrs.get("access-control-allow-headers", "").lower()
        expose = hdrs.get("access-control-expose-headers", "").lower()
        self.assertIn("x-arcane-priority", allow)
        self.assertIn("x-arcane-pair-token", allow)
        self.assertIn("x-arcane-model", expose)
        self.assertIn("x-arcane-lane", expose)
        self.assertNotIn("access-control-allow-private-network", hdrs)

    def test_h9_invalid_tool_calls_and_functions_rejected_before_eviction(self):
        # Astra R2 P1 #2: malformed tool_calls / legacy functions return 400 BEFORE evicting a healthy model.
        models = [
            make_spec("m-healthy", roles=("main",), vram_est_mib=12000, pin=False),
            make_spec("m-target", roles=("fast",), vram_est_mib=12000, pin=False),
        ]
        budget = res.BudgetConfig(
            card_total_mib=20000, vram_reserve_mib=1000,
            mem_available_floor_mib=1024, max_concurrent_loads=1,
            second_process_margin_mib=0,
        )
        srv = StudioHttpServer(self, models, budget=budget)
        healthy_entry = srv.reg.ensure_loaded(srv.reg.resolve("m-healthy"))
        healthy_pool = healthy_entry.pool

        bad_payloads = [
            {"model": "m-target", "messages": [
                {"role": "assistant", "content": "hi", "tool_calls": "not-a-list"}], "max_tokens": 8},
            {"model": "m-target", "messages": [
                {"role": "user", "content": "hi",
                 "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{}"}}]}],
             "max_tokens": 8},
            {"model": "m-target", "messages": [{"role": "user", "content": "hi"}],
             "functions": [{"name": "f", "parameters": {"type": "object"}}], "max_tokens": 8},
            {"model": "m-target", "messages": [{"role": "user", "content": "hi"}],
             "function_call": {"name": "f"}, "max_tokens": 8},
            # Astra R3 P1 #2: non-string description on tool_calls or tool definitions rejected before eviction.
            {"model": "m-target", "messages": [
                {"role": "assistant", "content": "",
                 "tool_calls": [{"name": "f", "description": 5}]}],
             "tools": [{"type": "function", "function": {"name": "f"}}], "max_tokens": 8},
            {"model": "m-target", "messages": [{"role": "user", "content": "hi"}],
             "tools": [{"type": "function", "function": {"name": "f", "description": 5}}], "max_tokens": 8},
            {"model": "m-target", "messages": [{"role": "function", "name": "f", "content": "{}"}],
             "max_tokens": 8},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                status, _, body = srv.json_request("POST", "/v1/chat/completions", payload)
                self.assertEqual(status, 400, f"expected 400, got {status}: {body}")
                self.assertEqual(healthy_entry.state, "ready", "healthy model evicted by invalid tool request")
                self.assertIs(healthy_entry.pool, healthy_pool)
                self.assertFalse(healthy_pool.closed)
                self.assertNotIn("m-target", srv.spawn.specs, "target spawned before tool validation")

    def test_h10_ollama_load_ack_refuses_retired_pinned_worker(self):
        # Astra R2 P2 #5: Ollama keep_alive load ack returns 503 (not 200) for a retired pinned worker.
        models = [make_spec("m-ollama-pin", roles=("main",), pin=True)]
        srv = StudioHttpServer(self, models)
        entry = srv.reg.ensure_loaded(srv.reg.resolve("m-ollama-pin"))

        # Retired in place while entry still reads "ready".
        entry.pool.retired = True
        status, hdrs, body = srv.json_request(
            "POST", "/api/generate",
            {"model": "m-ollama-pin", "keep_alive": "5m", "stream": False},
        )
        self.assertEqual(status, 503, f"retired pinned worker acknowledged Ollama load: {status} {body}")
        self.assertNotEqual(body.get("done_reason"), "load")
        self.assertEqual(hdrs.get("retry-after"), "2")

        # Also after retirement is reaped to terminal error state and pool unloaded.
        srv.reg._drop_retired()
        self.assertEqual(entry.state, "error")
        status, hdrs, body = srv.json_request(
            "POST", "/api/generate",
            {"model": "m-ollama-pin", "keep_alive": "5m", "stream": False},
        )
        self.assertEqual(status, 503, f"reaped retired worker acknowledged Ollama load: {status} {body}")
        self.assertNotEqual(body.get("done_reason"), "load")
        self.assertEqual(hdrs.get("retry-after"), "2")
        self.assertEqual(srv.spawn.specs.count("m-ollama-pin"), 1, "retired pinned model respawned via Ollama")

    def test_h11_invalid_session_id_includes_routing_headers(self):
        # Astra R2 P2 #6: invalid session-ID 400 responses carry X-Arcane-Model and X-Arcane-Lane.
        models = [make_spec("qwen-fast", roles=("fast", "translator"), default_lane="translation", pin=True)]
        srv = StudioHttpServer(self, models)

        status, hdrs, body = srv.json_request(
            "POST", "/v1/chat/completions",
            {"model": "translator", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
            headers={"X-Arcane-Session": "bad session id", "X-Arcane-Priority": "background"},
        )
        self.assertEqual(status, 400, f"expected 400 for bad X-Arcane-Session, got {status}: {body}")
        self.assertEqual(hdrs.get("x-arcane-model"), "qwen-fast")
        self.assertEqual(hdrs.get("x-arcane-lane"), "background")

        status, hdrs, body = srv.json_request(
            "POST", "/v1/chat/completions",
            {"model": "qwen-fast", "arcane_session": "bad$id",
             "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        self.assertEqual(status, 400, f"expected 400 for bad arcane_session, got {status}: {body}")
        self.assertEqual(hdrs.get("x-arcane-model"), "qwen-fast")
        self.assertEqual(hdrs.get("x-arcane-lane"), "translation")

        self.assertEqual(srv.spawn.specs, [], "invalid session ID request loaded a model")


class XpuSmiVramProbeTests(unittest.TestCase):
    """read_xpu_smi_vram_free_mib and default_vram_free_mib_fn (#770 P1)."""

    def _probe(self, card="0", *, exe="/usr/bin/xpu-smi", stdout='{"memory_free_size_byte": 0}',
               returncode=0, side_effect=None):
        with mock.patch.object(res.shutil, "which", return_value=exe) as which_mock, \
                mock.patch.object(res.subprocess, "run") as run_mock:
            if side_effect is not None:
                run_mock.side_effect = side_effect
            else:
                run_mock.return_value = SimpleNamespace(returncode=returncode, stdout=stdout)
            result = res.read_xpu_smi_vram_free_mib(card)
        return result, which_mock, run_mock

    def test_int_and_string_bytes_floor_to_mib(self):
        mib = 1024 * 1024
        for raw in (12500 * mib + mib - 1, str(12500 * mib + mib - 1), 0, "0"):
            with self.subTest(raw=raw):
                result, _, run_mock = self._probe(
                    " 0000:43:00.0 ", stdout=json.dumps({"memory_free_size_byte": raw})
                )
                self.assertEqual(result, 12500 if raw != 0 and raw != "0" else 0)
                run_mock.assert_called_once_with(
                    ["/usr/bin/xpu-smi", "discovery", "-d", "0000:43:00.0", "-j"],
                    stdin=subprocess.DEVNULL, capture_output=True,
                    encoding="utf-8", errors="replace", timeout=3.0, check=False,
                )
        result, _, _ = self._probe("0", stdout=json.dumps({"memory_free_size_byte": str(8704 * mib)}))
        self.assertEqual(result, 8704)

    def test_card_regex_accepts_and_rejects(self):
        for good in ("0", "0000:43:00.0"):
            result, _, run_mock = self._probe(good)
            self.assertIsNotNone(result)
            self.assertTrue(run_mock.called)
        for bad in ("-d", "0;id", "abc", "", "0000:43:00", "0.0", "0 0", "0:1"):
            with self.subTest(bad=bad):
                result, _, run_mock = self._probe(bad)
                self.assertIsNone(result)
                run_mock.assert_not_called()

    def test_missing_binary_and_process_failures_return_none(self):
        result, _, run_mock = self._probe("0", exe=None)
        self.assertIsNone(result)
        run_mock.assert_not_called()

        self.assertIsNone(self._probe("0", returncode=1, stdout='{"memory_free_size_byte": 999}')[0])
        timeout = subprocess.TimeoutExpired(cmd=["xpu-smi"], timeout=3.0)
        self.assertIsNone(self._probe("0", side_effect=timeout)[0])
        self.assertIsNone(self._probe("0", side_effect=OSError("xpu-smi vanished"))[0])

    def test_malformed_payloads_return_none(self):
        for payload in (
            "not json", "[1, 2]", '"str"', "null", "{}",
            '{"memory_free_size_byte": -1}',
            '{"memory_free_size_byte": "-5"}',
            '{"memory_free_size_byte": true}',
            '{"memory_free_size_byte": false}',
            '{"memory_free_size_byte": 123.45}',
            '{"memory_free_size_byte": "123.45"}',
            '{"memory_free_size_byte": "١٢٣"}',
            '{"memory_free_size_byte": "１２３"}',
            '{"memory_free_size_byte": null}',
        ):
            with self.subTest(payload=payload):
                self.assertIsNone(self._probe("0", stdout=payload)[0])

    def test_default_vram_free_mib_fn_selection(self):
        with mock.patch.object(res, "os", SimpleNamespace(name="posix")), \
                mock.patch.object(res.shutil, "which", return_value="/usr/bin/xpu-smi") as which_mock:
            self.assertIs(res.default_vram_free_mib_fn(), res.read_xpu_smi_vram_free_mib)
            which_mock.assert_called_once_with("xpu-smi")
        with mock.patch.object(res, "os", SimpleNamespace(name="posix")), \
                mock.patch.object(res.shutil, "which", return_value=None):
            self.assertIsNone(res.default_vram_free_mib_fn())
        with mock.patch.object(res, "os", SimpleNamespace(name="nt")), \
                mock.patch.object(res.shutil, "which", return_value="C:/xpu-smi.exe") as which_mock:
            self.assertIsNone(res.default_vram_free_mib_fn())
            which_mock.assert_not_called()


class ResidencyVramProbeRound2Tests(unittest.TestCase):
    """#770 Round-2: fail-closed live probe semantics and studio wiring."""

    def _budget(self, **kw) -> res.BudgetConfig:
        base = dict(
            card_total_mib=32768,
            vram_reserve_mib=1024,
            second_process_margin_mib=512,
            mem_available_floor_mib=1024,
            warm_ram_budget_mib=32768,
            max_concurrent_loads=1,
        )
        base.update(kw)
        return res.BudgetConfig(**base)

    def _pool_harness(self, specs, budget, residuals, vram_free_mib_fn):
        vram_used: dict[str, int] = {}
        pools: dict[str, list[_ResidualVramPool]] = {s.id: [] for s in specs}
        spawned: list[str] = []
        card_total = budget.card_total_mib

        def spawn(spec):
            spawned.append(spec.id)
            pool = _ResidualVramPool(spec, vram_used, residuals.get(spec.id, 0))
            pools[spec.id].append(pool)
            return {"pool": pool, "measured_vram_mib": spec.vram_est_mib}

        reg = make_registry(list(specs), spawn, budget=budget, vram_free_mib_fn=vram_free_mib_fn)
        self.addCleanup(reg.close)
        return reg, vram_used, pools, spawned

    @staticmethod
    def _park(reg, entry) -> None:
        with reg._lock:
            entry.state = "draining"
        reg._maybe_park(entry)
        assert entry.state == "parked"

    def test_invalid_or_none_probe_falls_back_without_touching_parked(self):
        budget = self._budget()
        specs = [
            make_spec("p", card="0", vram_est_mib=26000, host_ram_est_mib=512),
            make_spec("m", card="0", vram_est_mib=24000, host_ram_est_mib=512),
        ]
        for bad in (None, -1, True, False, 1.5, "12345"):
            with self.subTest(bad=bad):
                reg, vram_used, pools, _ = self._pool_harness(
                    specs, budget, {"p": 24000}, lambda card, b=bad: b
                )
                ep = reg.ensure_loaded(reg.resolve("p"))
                pool_p = pools["p"][0]
                self._park(reg, ep)
                self.assertIsNone(reg._read_vram_free("0"))

                # Real free VRAM is only 8768 MiB (24000 residual pinned by parked P), but estimated
                # arithmetic ignores parked VRAM and finds 31744 MiB free: load by estimate, keep P parked.
                em = reg.ensure_loaded(reg.resolve("m"))
                self.assertEqual(em.state, "ready")
                self.assertEqual(ep.state, "parked")
                self.assertFalse(pool_p.closed)
                self.assertIsNone(reg._shortfall(reg.resolve("m")))

    def test_unmeasured_shortfall_refuses_futile_ready_evictions(self):
        budget = self._budget()
        specs = [
            make_spec("s", card="0", vram_est_mib=8000, host_ram_est_mib=512),
            make_spec("h", card="0", vram_est_mib=40000, host_ram_est_mib=512),
        ]
        for bad in (None, -1, True):
            with self.subTest(bad=bad):
                reg, _, pools, spawned = self._pool_harness(
                    specs, budget, {}, lambda card, b=bad: b
                )
                es = reg.ensure_loaded(reg.resolve("s"))
                eh = reg.resolve("h")
                detail = reg._shortfall_detail(eh)
                self.assertIsNotNone(detail)
                self.assertEqual(detail[0], "insufficient_vram")
                self.assertFalse(detail[3])
                self.assertEqual(len(reg._shortfall(eh)), 3)
                self.assertIsNone(reg._claim_victim(eh, "0", measured=False))
                self.assertEqual(es.state, "ready")

                with self.assertRaises(res.BudgetExceededError) as ctx:
                    reg.ensure_loaded(eh)
                self.assertEqual(ctx.exception.reason, "insufficient_vram")
                self.assertNotIn("h", spawned)
                self.assertEqual(es.state, "ready")
                self.assertFalse(pools["s"][0].closed)

    def test_post_reclaim_probe_goes_dark_fails_closed_without_spin(self):
        budget = self._budget(vram_reserve_mib=768, second_process_margin_mib=0)
        specs = [
            make_spec("p", card="0", vram_est_mib=16000, host_ram_est_mib=512),
            make_spec("q", card="0", vram_est_mib=14000, host_ram_est_mib=512, pin=True),
            make_spec("r", card="0", vram_est_mib=12500, host_ram_est_mib=512),
        ]
        vram_used: dict[str, int] = {}
        pools: dict[str, list[_ResidualVramPool]] = {s.id: [] for s in specs}
        spawned: list[str] = []
        probe_calls_after_close = [0]

        def probe(card):
            pool_p = pools["p"][0] if pools["p"] else None
            if pool_p is not None and pool_p.closed:
                probe_calls_after_close[0] += 1
                return None
            return budget.card_total_mib - vram_used.get(card, 0)

        def spawn(spec):
            spawned.append(spec.id)
            pool = _ResidualVramPool(spec, vram_used, 6000 if spec.id == "p" else 0)
            pools[spec.id].append(pool)
            return {"pool": pool, "measured_vram_mib": spec.vram_est_mib}

        reg = make_registry(list(specs), spawn, budget=budget, vram_free_mib_fn=probe)
        self.addCleanup(reg.close)
        ep = reg.ensure_loaded(reg.resolve("p"))
        self._park(reg, ep)
        reg.ensure_loaded(reg.resolve("q"))
        # Live free is 32768 - 20000 = 12768, minus 768 reserve = 12000 MiB for a 12500 MiB model.
        self.assertEqual(budget.card_total_mib - vram_used["0"], 12768)

        with mock.patch.object(res.time, "sleep", return_value=None) as sleep_mock:
            start = time.monotonic()
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg.ensure_loaded(reg.resolve("r"))
            elapsed = time.monotonic() - start

        self.assertEqual(ctx.exception.reason, "insufficient_vram")
        self.assertIn("cannot verify free VRAM", str(ctx.exception))
        self.assertNotIn("r", spawned)
        self.assertEqual(reg.resolve("r").state, "cold")
        self.assertTrue(pools["p"][0].closed)
        self.assertLess(elapsed, 0.25)
        self.assertEqual(sleep_mock.call_count, 0)
        self.assertLessEqual(probe_calls_after_close[0], 4)

    def test_studio_registry_memory_kwargs_wiring_and_parked_reclaim(self):
        server = _server_module()
        sentinel_probe = lambda card: 12345

        with mock.patch.object(res, "default_vram_free_mib_fn", return_value=sentinel_probe), \
                mock.patch.object(server, "os", SimpleNamespace(name="posix")):
            kwargs = server._studio_registry_memory_kwargs()
        self.assertEqual(kwargs, {"vram_free_mib_fn": sentinel_probe})

        with mock.patch.object(res, "default_vram_free_mib_fn", return_value=None), \
                mock.patch.object(server, "os", SimpleNamespace(name="posix")):
            self.assertEqual(server._studio_registry_memory_kwargs(), {})

        with mock.patch.object(res, "default_vram_free_mib_fn", return_value=sentinel_probe) as default_mock, \
                mock.patch.object(server, "os", SimpleNamespace(name="nt")):
            win_kwargs = server._studio_registry_memory_kwargs()
        self.assertEqual(win_kwargs, {"mem_available_mib_fn": server._windows_mem_available_mib})
        default_mock.assert_not_called()

        # End-to-end: pass the helper's real kwargs into ModelRegistry and confirm a measured shortfall
        # reclaims a parked model's residual VRAM through the wired xpu-smi probe.
        budget = self._budget(vram_reserve_mib=0, second_process_margin_mib=0,
                              card_total_mib=32768, warm_ram_budget_mib=16384)
        specs = [
            make_spec("p", card="0", vram_est_mib=16000, host_ram_est_mib=2048),
            make_spec("q", card="0", vram_est_mib=20000, host_ram_est_mib=2048, pin=True),
            make_spec("r", card="0", vram_est_mib=12000, host_ram_est_mib=2048),
        ]
        vram_used: dict[str, int] = {}
        pools: dict[str, list[_ResidualVramPool]] = {s.id: [] for s in specs}
        probe_calls: list[str] = []

        def wired_probe(card):
            probe_calls.append(card)
            return 32768 - vram_used.get(card, 0)

        def spawn(spec):
            pool = _ResidualVramPool(spec, vram_used, 6000 if spec.id == "p" else 0)
            pools[spec.id].append(pool)
            return {"pool": pool, "measured_vram_mib": spec.vram_est_mib}

        with mock.patch.object(res, "default_vram_free_mib_fn", return_value=wired_probe), \
                mock.patch.object(server, "os", SimpleNamespace(name="posix")):
            mem_kwargs = server._studio_registry_memory_kwargs()
        self.assertEqual(mem_kwargs["vram_free_mib_fn"], wired_probe)
        reg = res.ModelRegistry(
            make_config(specs, budget=budget),
            spawn,
            mem_available_mib_fn=lambda: 200_000,
            swap_used_mib_fn=lambda: 0,
            **mem_kwargs,
        )
        self.addCleanup(reg.close)

        ep = reg.ensure_loaded(reg.resolve("p"))
        reg.ensure_loaded(reg.resolve("q"))
        pool_p = pools["p"][0]
        self.assertEqual(ep.state, "parked")
        self.assertEqual(vram_used["0"], 20000 + 6000)

        er = reg.ensure_loaded(reg.resolve("r"))
        self.assertEqual(er.state, "ready")
        self.assertTrue(pool_p.closed)
        self.assertEqual(ep.state, "cold")
        self.assertEqual(reg.resolve("q").state, "ready")
        self.assertFalse(pools["q"][0].closed)
        self.assertGreater(len(probe_calls), 0)

    def test_acquire_abandons_cancelled_caller_after_cold_load_and_ready_admission(self):
        # #748: A caller cancelled during cold spawn or right after ready-model lane admission
        # must raise RequestCancelledError without acquiring a replica or leaking in_flight/lanes,
        # while leaving the newly loaded model ready for subsequent callers.
        spec = make_spec("m", card="0", vram_est_mib=4096, host_ram_est_mib=512, slots=1)
        spawn_calls = 0
        acquire_calls = 0

        class _CountingPool(FakePool):
            def acquire(self):
                nonlocal acquire_calls
                acquire_calls += 1
                return super().acquire()

        cancel_cold = threading.Event()

        def spawn(s):
            nonlocal spawn_calls
            spawn_calls += 1
            cancel_cold.set()  # Caller disconnects while cold spawn is underway.
            return {"pool": _CountingPool(s), "measured_vram_mib": s.vram_est_mib}

        reg = make_registry([spec], spawn)
        self.addCleanup(reg.close)
        entry = reg.resolve("m")

        with self.assertRaises(res.RequestCancelledError):
            reg.acquire("m", cancel_event=cancel_cold)

        self.assertEqual(spawn_calls, 1)
        self.assertEqual(entry.state, "ready")
        self.assertEqual(entry.in_flight, 0)
        self.assertEqual(acquire_calls, 0)
        self.assertEqual(reg._gates["m"].in_flight, 0)
        self.assertEqual(reg._gates["m"].waiting, 0)

        # Ready-model admission boundary: cancel becomes set right after lane admission, before reservation.
        class _TriggerAfterFirstCheck:
            def __init__(self):
                self.calls = 0

            def is_set(self):
                self.calls += 1
                return self.calls >= 2

        cancel_ready = _TriggerAfterFirstCheck()
        with self.assertRaises(res.RequestCancelledError):
            reg.acquire("m", cancel_event=cancel_ready)

        self.assertEqual(spawn_calls, 1)
        self.assertEqual(entry.state, "ready")
        self.assertEqual(entry.in_flight, 0)
        self.assertEqual(acquire_calls, 0)
        self.assertEqual(reg._gates["m"].in_flight, 0)
        self.assertEqual(reg._gates["m"].waiting, 0)

        # Subsequent healthy caller reuses the ready pool without spawning again.
        lease = reg.acquire("m")
        try:
            self.assertEqual(spawn_calls, 1)
            self.assertEqual(acquire_calls, 1)
            self.assertEqual(entry.in_flight, 1)
            self.assertEqual(reg._gates["m"].in_flight, 1)
        finally:
            reg.release(*lease, handle=lease.handle)
        self.assertEqual(entry.in_flight, 0)
        self.assertEqual(reg._gates["m"].in_flight, 0)

    def test_post_ready_park_probe_goes_dark_fails_closed(self):
        # Astra R2 P1: parking a ready victim that keeps 24000 MiB residual VRAM on a 32768 MiB card
        # must pin the card in measured_reclaimed_cards so a probe dropping to None never admits
        # another 24000 MiB model by estimate (48000 MiB simulated occupancy).
        budget = self._budget(vram_reserve_mib=0, second_process_margin_mib=0,
                              card_total_mib=32768, warm_ram_budget_mib=32768)
        specs = [
            make_spec("a", card="0", vram_est_mib=24000, host_ram_est_mib=512),
            make_spec("b", card="0", vram_est_mib=24000, host_ram_est_mib=512),
        ]
        vram_used: dict[str, int] = {}
        pools: dict[str, list[_ResidualVramPool]] = {s.id: [] for s in specs}
        spawned: list[str] = []
        probe_after_park = [0]

        def probe(card):
            if pools["a"] and pools["a"][0].park_calls > 0:
                probe_after_park[0] += 1
                return None
            return budget.card_total_mib - vram_used.get(card, 0)

        def spawn(spec):
            spawned.append(spec.id)
            pool = _ResidualVramPool(spec, vram_used, 24000 if spec.id == "a" else 0)
            pools[spec.id].append(pool)
            return {"pool": pool, "measured_vram_mib": spec.vram_est_mib}

        reg = make_registry(list(specs), spawn, budget=budget, vram_free_mib_fn=probe)
        self.addCleanup(reg.close)
        ea = reg.ensure_loaded(reg.resolve("a"))
        self.assertEqual(ea.state, "ready")

        with mock.patch.object(res.time, "sleep", return_value=None) as sleep_mock:
            with self.assertRaises(res.BudgetExceededError) as ctx:
                reg.ensure_loaded(reg.resolve("b"))

        self.assertEqual(ctx.exception.reason, "insufficient_vram")
        self.assertIn("cannot verify free VRAM", str(ctx.exception))
        self.assertNotIn("b", spawned)
        self.assertEqual(reg.resolve("b").state, "cold")
        self.assertEqual(ea.state, "parked")
        self.assertEqual(vram_used["0"], 24000)
        self.assertEqual(sleep_mock.call_count, 0)
        self.assertEqual(probe_after_park[0], 1)

    def test_xpu_smi_probe_rejects_oversized_digits_and_unicode_error(self):
        huge_digits = json.dumps({"memory_free_size_byte": "9" * 5000})
        with mock.patch.object(res.shutil, "which", return_value="/usr/bin/xpu-smi"):
            with mock.patch.object(
                res.subprocess, "run",
                return_value=subprocess.CompletedProcess(["xpu-smi"], 0, huge_digits, ""),
            ):
                self.assertIsNone(res.read_xpu_smi_vram_free_mib("0"))
            with mock.patch.object(
                res.subprocess, "run",
                side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
            ):
                self.assertIsNone(res.read_xpu_smi_vram_free_mib("0"))

    def test_studio_vision_path_config_listings_health_and_spawn_forwarding(self):
        import universal_server as srv

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_file = root / "vl.gguf"
            mmproj_file = root / "mmproj.gguf"
            model_file.write_bytes(b"GGUF")
            mmproj_file.write_bytes(b"GGUF")
            cfg_path = root / "studio.json"
            cfg_path.write_text(json.dumps({
                "version": 1,
                "host": "127.0.0.1",
                "port": 18099,
                "auth": {"token_env": "ARCANE_TEST_UNUSED_ENV"},
                "cors": {"origins": ["https://socialstream.ninja"], "allow_private_network": True},
                "models": [
                    {
                        "id": "vl-local",
                        "roles": ["vision"],
                        "kind": "llm",
                        "model_path": str(model_file),
                        "vision_path": str(mmproj_file),
                        "card": "0",
                        "ctx": 4096,
                        "kv": "f16",
                        "mode": "lossless",
                        "slots": 1,
                        "vram_est_mib": 2048,
                        "host_ram_est_mib": 512,
                    },
                    {
                        "id": "text-only",
                        "kind": "llm",
                        "model_path": str(model_file),
                        "card": "0",
                        "ctx": 4096,
                        "kv": "f16",
                        "mode": "lossless",
                        "slots": 1,
                        "vram_est_mib": 1024,
                        "host_ram_est_mib": 512,
                    },
                ],
            }), encoding="utf-8")

            cfg = res.load_studio_config(cfg_path)
            self.assertEqual(cfg.models[0].vision_path, str(mmproj_file))
            self.assertEqual(cfg.models[1].vision_path, "")

            reg = res.ModelRegistry(cfg, SpawnRecorder(), mem_available_mib_fn=lambda: 200_000)
            self.addCleanup(reg.close)
            by_id = {m["id"]: m for m in reg.models_list()}
            self.assertIs(by_id["vl-local"]["vision"], True)
            self.assertEqual(by_id["vl-local"]["input_modalities"], ["text", "image"])
            self.assertIs(by_id["vision"]["vision"], True)
            self.assertIs(by_id["text-only"]["vision"], False)
            self.assertEqual(by_id["text-only"]["input_modalities"], ["text"])

            health = reg.health_summary()
            self.assertIs(health["capabilities"]["vision"], True)
            self.assertIs(health["models"]["vl-local"]["vision"], True)
            self.assertIs(health["models"]["text-only"]["vision"], False)

            # Missing vision_path fails fast in _studio_engine_options.
            bad_spec = make_spec("bad-vl", model_path=str(model_file), vision_path=str(root / "missing.gguf"))
            with self.assertRaisesRegex(ValueError, "vision_path does not exist"):
                srv._studio_engine_options(bad_spec)

            # _studio_spawn_fn forwards vision=spec.vision_path into _spawn_replicas.
            captured: dict[str, object] = {}

            def fake_spawn_replicas(**kwargs):
                captured.update(kwargs)
                pool = FakePool("vl-local", ctx=4096)
                pool.primary.engine.proc = SimpleNamespace(pid=12345)
                return pool

            args = SimpleNamespace(
                engine_bin="fake-engine", on_card="", drain_timeout=5.0, stall_timeout=None,
                tool_dialect="auto", qwen35_chat_framing="auto", tokenizer_mode="native",
                native_tokenizer_bin="",
            )
            spawn_fn = srv._studio_spawn_fn(args, threading.Event())
            with mock.patch.object(srv, "_studio_engine_options", return_value=("lfm2", "lossless", "f16")), \
                 mock.patch.object(srv, "_spawn_replicas", side_effect=fake_spawn_replicas), \
                 mock.patch.object(srv, "_make_tokenizer", return_value=(SimpleNamespace(close=lambda: None), "native")), \
                 mock.patch.object(srv, "_attach_cpu_tokenizer", return_value=None), \
                 mock.patch.object(srv, "_load_chat_template", return_value=""), \
                 mock.patch.object(srv, "ollama_model_details", return_value=({}, 0, "")), \
                 mock.patch.object(srv, "_model_native_context_length", return_value=4096), \
                 mock.patch.object(srv, "_process_vram_mib", return_value=2048):
                loaded = spawn_fn(cfg.models[0])
                loaded["pool"].close()
            self.assertEqual(captured["vision"], str(mmproj_file))


if __name__ == "__main__":
    unittest.main()
