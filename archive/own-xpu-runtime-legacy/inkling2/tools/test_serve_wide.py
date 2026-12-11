#!/usr/bin/env python3
"""Host-only tests for serve/server.py wide multi-sequence serving (Codex Audit #43 hardened).

The real server module is loaded from a temporary copy with tiny aiohttp/jinja2 stubs. No model, GPU, tokenizer, or
third-party Python package is needed. Wire tests drive real Engine._read over a fake subprocess pipe.
"""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SERVER_SOURCE = ROOT / "serve" / "server.py"
EOS = 200006
GIB = 1 << 30


class TemplateError(Exception):
    pass


def dependency_stubs():
    aiohttp = types.ModuleType("aiohttp")
    web = types.ModuleType("aiohttp.web")

    class HTTPException(Exception):
        def __init__(self, text="", content_type="", headers=None):
            super().__init__(text)
            self.text = text
            self.content_type = content_type
            self.headers = headers or {}

    for name in ("HTTPBadRequest", "HTTPUnauthorized", "HTTPNotFound", "HTTPServiceUnavailable", "HTTPConflict"):
        setattr(web, name, type(name, (HTTPException,), {}))
    web.Request = object
    web.Response = lambda **kw: kw
    web.StreamResponse = lambda **kw: kw
    web.FileResponse = lambda *a, **kw: (a, kw)
    web.Application = lambda **kw: types.SimpleNamespace(
        router=types.SimpleNamespace(add_get=lambda *a, **k: None, add_post=lambda *a, **k: None),
        on_startup=[], on_shutdown=[])
    web.json_response = lambda data, **kw: (data, kw)
    web.run_app = lambda *a, **k: None
    aiohttp.web = web

    jinja2 = types.ModuleType("jinja2")
    exceptions = types.ModuleType("jinja2.exceptions")
    exceptions.TemplateError = TemplateError
    jinja2.exceptions = exceptions

    class FakeEnv:
        def __init__(self, **kw):
            self.filters = {}
            self.globals = {}

        def from_string(self, _src):
            return types.SimpleNamespace(render=lambda **kw: str(kw.get("messages", "")))

    jinja2.Environment = FakeEnv
    jinja2.StrictUndefined = object
    return {"aiohttp": aiohttp, "aiohttp.web": web, "jinja2": jinja2, "jinja2.exceptions": exceptions}


class FakeTokenizer:
    def __init__(self):
        self.eos = EOS
        self.pieces = {i: f"t{i}".encode() for i in range(1, 500)}
        self.pieces[EOS] = b""

    def encode(self, text):
        raw = text if isinstance(text, bytes) else text.encode("utf-8")
        return [1 + (b % 200) for b in raw] or [1]


class FakeWireProcess:
    """Fake ink_run_multi subprocess speaking the real @@READY / @@P / @@T / @@D protocol over stdout."""

    def __init__(self, card, fail_eof_after=None, split_pipe_ack=None, honor_stop=False):
        self.card = card
        self.fail_eof_after = fail_eof_after
        self.honor_stop = honor_stop
        self._out = asyncio.Queue()
        self._out.put_nowait(b"@@READY\n")
        if split_pipe_ack is not None:
            ack = "@@SPLIT_PIPE 1" if split_pipe_ack is True else str(split_pipe_ack)
            self._out.put_nowait((ack + "\n").encode())
        self._done = asyncio.Event()
        self._rc = 0
        self.commands = []
        self.active_rids = set()
        self.stop_rids = set()
        self.max_concurrent = 0
        self.requests_seen = 0
        self._emitted_done = 0

        class _Stdout:
            def __init__(self, q):
                self.q = q

            async def readline(self):
                item = await self.q.get()
                return b"" if item is None else item

        class _Stdin:
            def __init__(self, parent):
                self.parent = parent

            def write(self, data):
                for raw in data.decode().splitlines():
                    self.parent._on_line(raw)

            async def drain(self):
                await asyncio.sleep(0)

            def close(self):
                pass

        self.stdout = _Stdout(self._out)
        self.stdin = _Stdin(self)

    def _on_line(self, line):
        self.commands.append(line)
        parts = line.split()
        if not parts:
            return
        cmd = parts[0]
        if cmd == "Q":
            self._finish(0)
        elif cmd == "S":
            self.stop_rids.add(parts[1])
        elif cmd == "G":
            rid = parts[1]
            max_new = int(parts[2])
            self.requests_seen += 1
            self.active_rids.add(rid)
            if len(self.active_rids) > self.max_concurrent:
                self.max_concurrent = len(self.active_rids)
            asyncio.get_running_loop().create_task(self._reply(rid, max_new, self.requests_seen))

    async def _reply(self, rid, max_new, seq_num):
        # Distinct interleaved replies routed through real Engine._read.
        self._out.put_nowait(f"@@P {rid} 1 0.001 0.001\n".encode())
        # Odd request finishes early on token 2, even runs to token 3 (all <= max_new).
        n_tok = min(max_new, 2 if (seq_num % 2 == 1) else 3)
        base_tok = 10 + (self.card * 50) + (seq_num % 40)
        emitted = 0

        def finish(reason):
            self._out.put_nowait(f"@@D {rid} {reason} 1 {emitted} 0.001 0.010 {emitted} 0 0 {1 + emitted}\n".encode())
            self.active_rids.discard(rid)
            self._emitted_done += 1
            if self.fail_eof_after is not None and self._emitted_done >= self.fail_eof_after:
                self._finish(137)

        for k in range(n_tok - 1):
            await asyncio.sleep(0.002 * (1 + (seq_num % 3)))
            if self._done.is_set():
                return
            if self.honor_stop and rid in self.stop_rids:
                finish("stop")
                return
            self._out.put_nowait(f"@@T {rid} {base_tok + k}\n".encode())
            emitted += 1
        await asyncio.sleep(0.002)
        if self._done.is_set():
            return
        if self.honor_stop and rid in self.stop_rids:
            finish("stop")
            return
        self._out.put_nowait(f"@@T {rid} {EOS}\n".encode())
        emitted += 1
        finish("eos")

    def _finish(self, rc):
        if not self._done.is_set():
            self._rc = rc
            self._out.put_nowait(None)
            self._done.set()

    async def wait(self):
        await self._done.wait()
        return self._rc

    def terminate(self):
        self._finish(0)

    def kill(self):
        self._finish(-9)


class ServeWideTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ink-serve-wide-test-")
        self.base = Path(self.temp.name)
        self.legacy = self.base / "bin" / "ink_run"
        self.multi = self.base / "bin" / "ink_run_multi"
        self.override = self.base / "bin" / "custom_multi"
        for path in (self.legacy, self.multi, self.override):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#!/bin/sh\nexit 0\n")
            path.chmod(0o755)
        self.loads = 0

    def tearDown(self):
        self.temp.cleanup()

    def test_context_growth_saves_only_on_cache_capable_engine(self):
        for tp2 in (False, True):
            with self.subTest(tp2=tp2):
                mod, _ = self.load_server(extra={
                    "tp2": tp2, "cards": [[0, 1]] if tp2 else [0],
                    "ctx_tiers": [32, 64],
                })

                async def run():
                    slot = mod.SLOTS[0]
                    engine = slot.engine
                    engine.state = "ready"
                    slot.session.mode = ("raw",)
                    slot.session.raw = b"hello"
                    slot.session.ids = mod.encode_marked(b"hello")
                    slot.session.gen = engine.gen
                    prompt = b"hello" + b" world" * 4
                    expected = mod.encode_marked(prompt)

                    async def start():
                        self.assertEqual(engine.ctx, 64)
                        engine.gen += 1
                        engine.state = "ready"

                    async def send(line):
                        fields = line.split()
                        self.assertEqual(fields[0], "G")
                        self.assertEqual(list(map(int, fields[6:])), expected)
                        engine.queues[fields[1]].put_nowait(("D", ["eos", "29", "0", "0", "0", "0", "0", "0", "29"]))

                    async def save(*_):
                        if tp2:
                            raise AssertionError("TP=2 cannot save the old context")
                        return "W", []

                    with mock.patch.object(engine, "stop", new=mock.AsyncMock()), \
                         mock.patch.object(engine, "start", side_effect=start) as restart, \
                         mock.patch.object(engine, "send", side_effect=send), \
                         mock.patch.object(mod, "_engine_save", side_effect=save) as cache:
                        await mod._engine_job(
                            slot, prompt, ("raw",), 4, mock.AsyncMock(), {"alive": lambda: True}
                        )
                        restart.assert_awaited_once()
                        if tp2:
                            cache.assert_not_awaited()
                        else:
                            cache.assert_awaited_once()

                asyncio.run(run())

    def test_first_request_uses_admitted_context_tier(self):
        for warming in (False, True):
            with self.subTest(warming=warming):
                mod, _ = self.load_server(extra={"ctx_tiers": [32, 64]})

                async def run():
                    slot = mod.SLOTS[0]
                    engine = slot.engine
                    prompt = b"hello" + b" world" * 4
                    started = []
                    finished_background_load = asyncio.Event()

                    async def start():
                        started.append(engine.ctx)
                        engine.gen += 1
                        engine.state = "ready"

                    async def stop():
                        engine.state = "stopped"

                    async def send(line):
                        fields = line.split()
                        self.assertEqual(fields[0], "G")
                        needed = int(fields[5]) + int(fields[2]) + 16
                        self.assertGreaterEqual(engine.ctx, needed)
                        engine.queues[fields[1]].put_nowait(("D", ["eos", "29", "0", "0", "0", "0", "0", "0", "29"]))

                    async def background_load():
                        async with engine.start_lock:
                            engine.state = "loading"
                            await finished_background_load.wait()
                            await engine.start()

                    with mock.patch.object(engine, "start", side_effect=start), \
                         mock.patch.object(engine, "stop", side_effect=stop), \
                         mock.patch.object(engine, "send", side_effect=send):
                        task = None
                        if warming:
                            task = asyncio.create_task(background_load())
                            await asyncio.sleep(0)
                            self.assertEqual(engine.state, "loading")
                            # Finish warmup while the request is waiting for the worker. Tokenization
                            # still needs to see the loading state when the old resize check ran.
                            original_acquire = engine.start_lock.acquire

                            async def release_then_acquire():
                                finished_background_load.set()
                                return await original_acquire()

                            engine.start_lock.acquire = release_then_acquire
                        try:
                            await asyncio.wait_for(mod._engine_job(
                                slot, prompt, ("raw",), 4, mock.AsyncMock(), {"alive": lambda: True}
                            ), timeout=2)
                            self.assertEqual(started, [32, 64] if warming else [64])
                        finally:
                            if task is not None:
                                finished_background_load.set()
                                await task

                asyncio.run(run())

    def load_server(self, seqs=1, extra=None, omit_seqs=False, env_override=None):
        self.loads += 1
        directory = self.base / f"server-{self.loads}"
        directory.mkdir()
        server = directory / "server.py"
        shutil.copyfile(SERVER_SOURCE, server)
        (directory / "chat_template.jinja").write_text("")
        config = {
            "model_name": "test-model",
            "cards": [0],
            "card": 0,
            "ctx_tiers": [65536, 131072],
            "engine_bin": str(self.legacy),
            "on_card": str(self.base / "on-card.sh"),
            "gguf": str(self.base / "model.gguf"),
            "library": str(self.base / "library"),
            "image_dir": str(self.base / "images"),
            "load_at_start": False,
            "engine_env": {
                "INK_SERVE": "1",
                "INK_DRAFT": "draft.gguf",
                "INK_SPEC": "7",
                "INK_SERVE_CACHES": "cache",
                "INK_VISION": "mmproj.gguf",
            },
        }
        if not omit_seqs:
            config["seqs_per_card"] = seqs
        if extra:
            config.update(extra)
        path = directory / "config.json"
        path.write_text(json.dumps(config))
        name = f"ink_serve_wide_test_{self.loads}"
        spec = importlib.util.spec_from_file_location(name, server)
        module = importlib.util.module_from_spec(spec)
        env = {"INK_SERVE_CONFIG": str(path)}
        if env_override:
            env.update(env_override)
        with mock.patch.dict(sys.modules, dependency_stubs()), mock.patch.dict(os.environ, env, clear=True):
            spec.loader.exec_module(module)
        module.TOK = FakeTokenizer()
        return module, directory

    def test_selection_parsing_and_relative_paths(self):
        # Absent seqs_per_card -> 1 (narrow)
        mod, _ = self.load_server(omit_seqs=True)
        self.assertEqual(mod.ENGINES[0].seqs, 1)
        self.assertEqual(mod.ENGINES[0].engine_bin, str(self.legacy))
        self.assertEqual(mod.ENGINES[0].tiers, [65536, 131072])

        # Legacy clamp for <= 0 and string integer compatibility
        for raw, exp in ((0, 1), (-3, 1), ("1", 1), ("8", 8)):
            with self.subTest(raw=raw):
                mod.CFG["seqs_per_card"] = raw
                mod.CFG["engine_multi_bin"] = str(self.base / "ignored-for-narrow")
                en = mod.Engine(0)
                self.assertEqual(en.seqs, exp)
                self.assertEqual(en.engine_bin, str(self.legacy))
                self.assertIsNone(en.wide_ubatch)

        # Wide widths 9, 16, 32 select sibling ink_run_multi, default ctx 8192 and ubatch 896
        mod.CFG.pop("engine_multi_bin", None)
        for seqs in (9, 16, 32):
            with self.subTest(seqs=seqs):
                mod.CFG["seqs_per_card"] = seqs
                with mock.patch.dict(os.environ, {}, clear=True):
                    en = mod.Engine(0)
                self.assertEqual(en.engine_bin, str(self.multi))
                self.assertEqual(en.tiers, [8192])
                self.assertEqual(en.wide_ubatch, 896)

        # Explicit override precedence + relative path resolved against HERE (even when cwd differs)
        mod2, sdir = self.load_server(seqs=1)
        rel_bin = sdir / "local_bin" / "ink_run_multi"
        rel_bin.parent.mkdir()
        rel_bin.write_text("#!/bin/sh\nexit 0\n")
        rel_bin.chmod(0o755)
        mod2.CFG["seqs_per_card"] = 16
        mod2.CFG["engine_multi_bin"] = "local_bin/ink_run_multi"
        mod2.CFG["seq_ctx"] = 4096
        orig_cwd = os.getcwd()
        try:
            os.chdir("/tmp")
            with mock.patch.dict(os.environ, {}, clear=True):
                en = mod2.Engine(0)
        finally:
            os.chdir(orig_cwd)
        self.assertEqual(en.engine_bin, str(rel_bin))
        self.assertEqual(en.tiers, [4096])

    def test_fail_closed_validation(self):
        mod, _ = self.load_server(seqs=1)
        # Invalid seqs_per_card spellings (bool, float, null, malformed, > 32)
        for bad in (True, False, None, 8.9, 32.9, "16.5", "abc", "", 33):
            with self.subTest(bad_seqs=bad):
                mod.CFG["seqs_per_card"] = bad
                with self.assertRaises(SystemExit):
                    mod.Engine(0)

        # Only head 0, tail 1, cut 24 supports wide split; every other split topology fails closed.
        mod.CFG["seqs_per_card"] = 16
        for cards, split in (([1, 0], "24"), ([0, 2], "24"), ([0, 1], "23"), ([0, 1, 2], "24,48")):
            with self.subTest(cards=cards, split=split):
                mod.CFG["split"] = split
                with self.assertRaisesRegex(SystemExit, r"wide split requires"):
                    mod.Engine(cards)
        mod.CFG["split"] = "24"
        mod.CFG.pop("split", None)

        # Directory path, missing binary, non-executable binary all fail closed
        mod.CFG["seqs_per_card"] = 16
        mod.CFG["engine_multi_bin"] = str(self.base / "bin")
        with self.assertRaisesRegex(SystemExit, r"needs executable"):
            mod.Engine(0)
        mod.CFG["engine_multi_bin"] = str(self.base / "missing-multi")
        with self.assertRaisesRegex(SystemExit, r"needs executable"):
            mod.Engine(0)
        self.override.chmod(0o644)
        mod.CFG["engine_multi_bin"] = str(self.override)
        with self.assertRaisesRegex(SystemExit, r"needs executable"):
            mod.Engine(0)
        mod.CFG.pop("engine_multi_bin", None)

        # Invalid wide seq_ctx
        for bad_ctx in (True, None, 8192.5, "8k", 17, 0, -1):
            with self.subTest(bad_ctx=bad_ctx):
                mod.CFG["seq_ctx"] = bad_ctx
                with self.assertRaises(SystemExit):
                    mod.Engine(0)
        mod.CFG.pop("seq_ctx", None)

        # Effective INK_UBATCH validation: seq_ubatch < seqs, inherited INK_UBATCH < seqs, engine_env < seqs, ring9 > 896
        mod.CFG["seqs_per_card"] = 16
        mod.CFG["seq_ubatch"] = 8
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SystemExit, r"must be at least seqs_per_card"):
                mod.Engine(0)
        mod.CFG.pop("seq_ubatch", None)

        mod.CFG["seqs_per_card"] = 32
        with mock.patch.dict(os.environ, {"INK_UBATCH": "16"}, clear=True):
            with self.assertRaisesRegex(SystemExit, r"must be at least seqs_per_card"):
                mod.Engine(0)
        with mock.patch.dict(os.environ, {"INK_UBATCH": "1024"}, clear=True):
            with self.assertRaisesRegex(SystemExit, r"no_fit.*R=4096.*geometry=invalid"):
                mod.Engine(0)
        with mock.patch.dict(os.environ, {"INK_UBATCH": "1024", "INK_RING9": "1"}, clear=True):
            with self.assertRaisesRegex(SystemExit, r"at most 896.*ring9"):
                mod.Engine(0)
        # Explicit engine_env.INK_UBATCH overrides inherited env and still gets validated
        mod.CFG["engine_env"]["INK_UBATCH"] = "31"
        with mock.patch.dict(os.environ, {"INK_UBATCH": "512"}, clear=True):
            with self.assertRaisesRegex(SystemExit, r"engine_env\.INK_UBATCH.*at least seqs_per_card"):
                mod.Engine(0)
        mod.CFG["engine_env"].pop("INK_UBATCH", None)

    def test_split_pipe_config_validation_and_topology_scrub(self):
        split = {"cards": [[0, 1]], "split": "24", "engine_env": {"INK_RING9": "0"}}
        for bad in ("00", "true", "2", "", " Auto", "1 "):
            with self.subTest(bad_split_pipe=bad):
                with self.assertRaisesRegex(SystemExit, r"INK_SPLIT_PIPE: expected exactly 0 or 1"):
                    self.load_server(seqs=16, extra={**split, "engine_env": {"INK_RING9": "0", "INK_SPLIT_PIPE": bad}})
        with self.assertRaisesRegex(SystemExit, r"INK_SPLIT_PIPE=1 requires wide cards"):
            self.load_server(seqs=16, extra={"engine_env": {"INK_SPLIT_PIPE": "1"}})
        with self.assertRaisesRegex(SystemExit, r"INK_SPLIT_PIPE: expected exactly 0 or 1"):
            self.load_server(seqs=1, env_override={"INK_SPLIT_PIPE": "inherited-bad"})

        # Explicit zero/null override the inherited opt-in, but unsupported workers never receive the variable.
        for configured in ("0", None):
            with self.subTest(configured_override=configured):
                mod, _ = self.load_server(seqs=1, extra={"engine_env": {"INK_SPLIT_PIPE": configured}},
                                          env_override={"INK_SPLIT_PIPE": "1"})
                en = mod.ENGINES[0]
                self.assertFalse(en.split_pipe)
                self.assertNotIn("INK_SPLIT_PIPE", en._spawn_environment())

        mod, _ = self.load_server(seqs=16, extra={
            **split, "engine_env": {"INK_RING9": "0", "INK_SPLIT_PIPE": "0", "INK_SPLIT_FUTURE": "bad"},
        }, env_override={"INK_SPLIT_PIPE": "1", "INK_SPLIT_OTHER": "bad"})
        en = mod.ENGINES[0]
        env = en._spawn_environment()
        self.assertEqual(env["INK_SPLIT_PIPE"], "0")
        self.assertEqual({k for k in env if k.startswith("INK_SPLIT")},
                         {"INK_SPLIT", "INK_SPLIT_CARDS", "INK_SPLIT_PIPE"})
        self.assertFalse(en.split_pipe)

    def test_spawn_env_precedence_and_narrow_preservation(self):
        mod, _ = self.load_server(seqs=1)

        async def check(seqs, extra_env=None, exp_ubatch=None, cfg_ubatch=None):
            mod.CFG["seqs_per_card"] = seqs
            if cfg_ubatch is None:
                mod.CFG.pop("seq_ubatch", None)
            else:
                mod.CFG["seq_ubatch"] = cfg_ubatch
            with mock.patch.dict(os.environ, extra_env or {}, clear=True):
                en = mod.Engine(0)
                proc = FakeWireProcess(0)
                spawn = mock.AsyncMock(return_value=proc)
                with mock.patch.object(asyncio, "create_subprocess_exec", new=spawn):
                    await en.start()
                    await en.stop()
                    await asyncio.gather(en.reader, return_exceptions=True)
            args = spawn.await_args.args
            kwargs = spawn.await_args.kwargs
            self.assertEqual(args[2], str(self.multi if seqs > 8 else self.legacy))
            env = kwargs["env"]
            if seqs == 1:
                self.assertNotIn("INK_SEQS", env)
                self.assertNotIn("INK_UBATCH", env)
                self.assertEqual(env["INK_DRAFT"], "draft.gguf")
                self.assertEqual(env["INK_VISION"], "mmproj.gguf")
            else:
                self.assertEqual(env["INK_SEQS"], str(seqs))
                if exp_ubatch is None:
                    self.assertNotIn("INK_UBATCH", env)
                    self.assertFalse(en.wide_ubatch_explicit)
                else:
                    self.assertEqual(env["INK_UBATCH"], str(exp_ubatch))
                    if seqs > 8:
                        self.assertTrue(en.wide_ubatch_explicit)
                for k in ("INK_DRAFT", "INK_SPEC", "INK_SERVE_CACHES", "INK_LOAD_CACHE"):
                    self.assertNotIn(k, env)
                self.assertEqual(env["INK_VISION"], "mmproj.gguf")
            self.assertEqual(kwargs["limit"], 1 << 24)
            en.errlog.close()

        async def run():
            await check(1)
            await check(8, exp_ubatch=896)
            await check(16, exp_ubatch=None)  # automatic wide omits INK_UBATCH so worker keeps live-VRAM fallback
            await check(16, cfg_ubatch=512, exp_ubatch=512)
            await check(32, extra_env={"INK_UBATCH": "640"}, exp_ubatch=640)

        asyncio.run(run())

    def test_null_engine_env_is_unset_in_final_worker(self):
        mod, _ = self.load_server(seqs=16, extra={
            "engine_env": {"INK_SERVE": "1", "INK_RING9": None, "INK_NULL_OPTION": None},
        })

        async def run():
            with mock.patch.dict(os.environ, {"INK_RING9": "1", "INK_NULL_OPTION": "inherited"}, clear=True):
                en = mod.Engine(0)  # null selects auto and must also clear the inherited explicit override
                proc = FakeWireProcess(0)
                spawn = mock.AsyncMock(return_value=proc)
                with mock.patch.object(asyncio, "create_subprocess_exec", new=spawn):
                    await en.start()
                    await en.stop()
                    await asyncio.gather(en.reader, return_exceptions=True)
            env = spawn.await_args.kwargs["env"]
            self.assertNotIn("INK_RING9", env)
            self.assertNotIn("INK_NULL_OPTION", env)
            self.assertNotIn("None", env.values())
            en.errlog.close()

        asyncio.run(run())

    def test_valid_wide_split_routing_slots_and_spawn(self):
        for seqs in (9, 16, 32):
            with self.subTest(seqs=seqs):
                mod, _ = self.load_server(seqs=seqs, extra={"cards": [[0, 1]], "split": "24"})
                self.assertEqual(len(mod.ENGINES), 1)
                self.assertEqual(len(mod.SLOTS), seqs)  # logical slots are not doubled across the two physical cards
                en = mod.ENGINES[0]
                self.assertEqual(en.engine_bin, str(self.multi))
                self.assertEqual(en.card, 1)

                async def run():
                    mod.CFG["engine_env"].update(INK_SHARD="16384", INK_SHARD_COPY="16384",
                                                 INK_SHARD_SERVE="1", INK_SAVE_CACHE="cache")
                    proc = FakeWireProcess(1)
                    spawn = mock.AsyncMock(return_value=proc)
                    with mock.patch.dict(os.environ, {}, clear=True), \
                            mock.patch.object(asyncio, "create_subprocess_exec", new=spawn):
                        await en.start()
                        await en.stop()
                        await asyncio.gather(en.reader, return_exceptions=True)
                    args = spawn.await_args.args
                    env = spawn.await_args.kwargs["env"]
                    self.assertEqual(args[1], "1")
                    self.assertEqual(args[2], str(self.multi))
                    self.assertEqual(args[4], "1")
                    self.assertEqual(env["INK_SEQS"], str(seqs))
                    self.assertEqual(env["INK_SPLIT"], "24")
                    self.assertEqual(env["INK_SPLIT_CARDS"], "0")
                    for key in ("INK_DRAFT", "INK_SPEC", "INK_SERVE_CACHES", "INK_LOAD_CACHE", "INK_SAVE_CACHE",
                                "INK_SHARD", "INK_SHARD_COPY", "INK_SHARD_SERVE", "INK_VISION"):
                        self.assertNotIn(key, env)
                    en.errlog.close()

                asyncio.run(run())

    def test_split_pipe_startup_ack_and_old_worker_rejection(self):
        mod, _ = self.load_server(seqs=16, extra={
            "cards": [[0, 1]], "split": "24", "load_timeout_s": 0.02, "max_starts_15min": 20,
            "engine_env": {"INK_RING9": "0", "INK_SPLIT_PIPE": "1", "INK_SPLIT_FUTURE": "bad"},
        }, env_override={"INK_SPLIT_OTHER": "inherited"})
        en = mod.ENGINES[0]

        async def start_with(proc):
            spawn = mock.AsyncMock(return_value=proc)
            with mock.patch.dict(os.environ, {"INK_SPLIT_OTHER": "inherited"}, clear=True), \
                    mock.patch.object(asyncio, "create_subprocess_exec", new=spawn):
                await en.start()
            return spawn

        async def run():
            proc = FakeWireProcess(1, split_pipe_ack=True)
            spawn = await start_with(proc)
            self.assertEqual(en.state, "ready")
            env = spawn.await_args.kwargs["env"]
            self.assertEqual(env["INK_SPLIT_PIPE"], "1")
            self.assertEqual({k for k in env if k.startswith("INK_SPLIT")},
                             {"INK_SPLIT", "INK_SPLIT_CARDS", "INK_SPLIT_PIPE"})
            await en.stop()
            await asyncio.gather(en.reader, return_exceptions=True)

            for bad_ack in ("@@SPLIT_PIPE 0", "@@SPLIT_PIPE 1 extra", "@@P stale"):
                with self.subTest(bad_ack=bad_ack):
                    with self.assertRaisesRegex(mod.EngineError, "did not acknowledge"):
                        await start_with(FakeWireProcess(1, split_pipe_ack=bad_ack))
                    self.assertEqual(en.state, "stopped")
            # Missing ack at EOF is also rejected rather than silently starting a serial worker.
            old_eof = FakeWireProcess(1)
            old_eof._finish(0)
            with self.assertRaisesRegex(mod.EngineError, "exited while loading"):
                await start_with(old_eof)
            # An old worker that remains silent after READY is bounded by the ordinary load timeout.
            with self.assertRaisesRegex(mod.EngineError, "did not load in time"):
                await start_with(FakeWireProcess(1))
            self.assertEqual(en.state, "stopped")
            en.errlog.close()

        asyncio.run(run())

    def test_ring9_host_allocation_policy(self):
        # Independently reproduce the ledger, including requested-T workspace and the transient repack allowance.
        def expected(seqs, ctx, split, ubatch=512):
            resident = 11_706_444_800 if split else 15_329_512_448

            def headroom(ring):
                radius = 1152 if ring else 2048
                swa = (20 if split else 40) * 4096 * radius
                full = (8192 if split else 16384) * (ctx + ((ctx + 15) // 16 * 16))
                work = (611_967_416 + 2304 * seqs + 98304 * max(15, seqs) + 804096 * max(8, seqs) + 4 * ctx
                        + 12480 * max(16, seqs) * (ctx // 128 + 2) + 512 * max(0, seqs - 8)
                        + max(0, ubatch - 512) * (1 << 20))
                total = resident + work + (512 << 20) + seqs * (swa + full + 7_667_712) + (8_388_608 if ring else 0)
                return int(31.89 * (1 << 30)) - total

            standard, tight = headroom(False), headroom(True)
            if standard < 2 * (1 << 30) and tight < 2 * (1 << 30):
                return None
            return tight >= 2 * (1 << 30) and standard < 4 * (1 << 30)

        mod, _ = self.load_server(seqs=1)
        for split in (False, True):
            for seqs in (8, 16, 32):
                for ctx in (2048, 8192, 16384, 20480, 24576, 32768, 49152):
                    with self.subTest(split=split, seqs=seqs, ctx=ctx):
                        exp = expected(seqs, ctx, split)
                        estimate = mod.estimate_ring9(seqs, ctx, split)
                        self.assertEqual(estimate["fit"], "no_fit" if exp is None else "fits")
                        if exp is None:
                            with self.assertRaisesRegex(SystemExit, r"no_fit.*headroom=.*required reserve"):
                                mod.choose_ring9(seqs, ctx, split, "auto")
                        else:
                            self.assertEqual(mod.choose_ring9(seqs, ctx, split, "auto"), exp)
                        self.assertFalse(mod.choose_ring9(seqs, ctx, split, "0"))
                        self.assertTrue(mod.choose_ring9(seqs, ctx, split, "1"))

        # Audit #54: disabling the SWA ring prices full-context K/V, 15 GiB more for split 32 x 8192.
        ringed = mod.estimate_ring9(32, 8192, True)
        full_swa = mod.estimate_ring9(32, 8192, True, ring_enabled=False)
        self.assertEqual(full_swa["standard_total"] - ringed["standard_total"], 15 * GIB)
        self.assertEqual(full_swa["standard_ring"], 0)
        self.assertEqual(full_swa["fit"], "no_fit")
        self.assertFalse(full_swa["ring9_valid"])
        self.assertFalse(full_swa["ring9_required"])
        with self.assertRaisesRegex(SystemExit, r"no_fit.*tight R=1152 geometry=invalid"):
            mod.choose_ring9(32, 8192, True, "auto", ring_enabled=False)
        self.assertFalse(mod.choose_ring9(32, 8192, True, "0", ring_enabled=False))
        self.assertTrue(mod.choose_ring9(32, 8192, True, "1", ring_enabled=False))
        limited = mod.estimate_ring9(32, 8192, True, available_bytes=mod.B70_BYTES - 3 * GIB)
        self.assertEqual(limited["available_bytes"], mod.B70_BYTES - 3 * GIB)
        self.assertEqual(limited["standard_headroom"], ringed["standard_headroom"] - 3 * GIB)
        unaligned = mod.estimate_ring9(8, 8191, False, vt=False)
        self.assertEqual(unaligned["standard_ring"], 0)  # INK_VT=0 disables the incumbent ring

        # Engine construction uses the same policy for DP and split. Auto no_fit is rejected; explicit 0 remains an override.
        for split in (False, True):
            for seqs in (9, 16, 32):
                for ctx in (2048, 8192, 16384, 20480, 24576, 32768, 49152):
                    with self.subTest(engine_split=split, engine_seqs=seqs, engine_ctx=ctx):
                        mod.CFG.update(seqs_per_card=seqs, seq_ctx=ctx)
                        if split:
                            mod.CFG["split"] = "24"
                        else:
                            mod.CFG.pop("split", None)
                        with mock.patch.dict(os.environ, {"INK_RING9": "auto"}, clear=True):
                            if expected(seqs, ctx, split) is None:
                                with self.assertRaisesRegex(SystemExit, r"no_fit"):
                                    mod.Engine([0, 1] if split else 0)
                            else:
                                mod.Engine([0, 1] if split else 0)
                        with mock.patch.dict(os.environ, {"INK_RING9": "0"}, clear=True):
                            mod.Engine([0, 1] if split else 0)
                        with mock.patch.dict(os.environ, {"INK_RING9": "1", "INK_UBATCH": "1024"}, clear=True):
                            with self.assertRaisesRegex(SystemExit, r"896"):
                                mod.Engine([0, 1] if split else 0)
        for bad in ("AUTO", "true", "2", "", " Auto"):
            with self.subTest(bad_ring9=bad):
                with mock.patch.dict(os.environ, {"INK_RING9": bad}, clear=True):
                    with self.assertRaisesRegex(SystemExit, r"INK_RING9: expected exactly 0, 1 or auto"):
                        mod.Engine(0)

    def test_split_http_cpp_admission_parity(self):
        split = {"cards": [[0, 1]], "split": "24", "seq_ctx": 8192}
        with self.assertRaisesRegex(SystemExit, r"split-wide.*896.*INK_RING9=0"):
            self.load_server(seqs=16, extra={**split, "engine_env": {"INK_RING9": "0", "INK_UBATCH": "1024"}})
        with self.assertRaisesRegex(SystemExit, r"active incumbent 2,048.*ctx=2048"):
            self.load_server(seqs=16, extra={**split, "seq_ctx": 2048, "engine_env": {"INK_RING9": "1"}})
        with self.assertRaisesRegex(SystemExit, r"no_fit.*standard R=2048.*tight R=1152"):
            self.load_server(seqs=32, extra={**split, "seq_ctx": 32768, "engine_env": {"INK_RING9": "auto"}})
        with self.assertRaisesRegex(SystemExit, r"no_fit.*standard R=0.*tight R=1152 geometry=invalid"):
            self.load_server(seqs=32, extra={**split, "engine_env": {"INK_RING9": "auto", "INK_RING": "0"}})

        required_off = ("INK_PLANAR", "INK_DEC", "INK_Q6K_SKIP", "INK_EMBD_HOST", "INK_VT", "INK_FLASH",
                        "INK_FLASH_DEC", "INK_DEC_ATTN", "INK_ATT_WINF", "INK_MIX_TAB")
        for name in (*required_off, "INK_MIX_V1"):
            with self.subTest(required_switch=name):
                value = "1" if name == "INK_MIX_V1" else "0"
                with self.assertRaisesRegex(SystemExit, name):
                    self.load_server(seqs=16, extra={**split, "engine_env": {"INK_RING9": "0", name: value}})
        with self.assertRaisesRegex(SystemExit, r"INK_FLASH: expected exactly 0 or 1"):
            self.load_server(seqs=16, extra={**split, "engine_env": {"INK_RING9": "0", "INK_FLASH": "00"}})
        with self.assertRaisesRegex(SystemExit, r"at least seqs_per_card"):
            self.load_server(seqs=16, extra={**split, "engine_env": {"INK_RING9": "0", "INK_UBATCH": "15"}})
        for value in ("0", "1"):
            with self.subTest(explicit_override=value):
                mod, _ = self.load_server(seqs=16, extra={**split, "engine_env": {"INK_RING9": value}})
                self.assertEqual(mod.ENGINES[0].wide_ubatch, 896)
                self.assertEqual(mod.ENGINES[0]._spawn_environment().get("ZES_ENABLE_SYSMAN"), "1")
        # Audit #55: JSON INK_UBATCH: null must suppress inherited INK_UBATCH before resolving seq_ubatch
        with mock.patch.dict(os.environ, {"INK_UBATCH": "1024"}, clear=True):
            mod, _ = self.load_server(seqs=16, extra={**split, "engine_env": {"INK_RING9": "0", "INK_UBATCH": None}})
            self.assertEqual(mod.ENGINES[0].wide_ubatch, 896)
            self.assertFalse(mod.ENGINES[0].wide_ubatch_explicit)
            self.assertNotIn("INK_UBATCH", mod.ENGINES[0]._spawn_environment())
        # Audit #55: 4,096-byte alignment per full-context SWA K/V slice on odd ctx (19 x 10197, T=512, INK_RING=0)
        odd_est = mod.estimate_ring9(19, 10197, False, ubatch=512, ring_enabled=False)
        self.assertEqual(odd_est["fit"], "no_fit")

        # Win #37: resolve_wide_admission tries 896 (>512) / 512 (<=512) when unset, falls back to 512 on tight VRAM/ctx, strict when explicit.
        self.assertEqual(mod.resolve_wide_admission(32, 8192, False, "auto", {}), (896, True))
        self.assertEqual(mod.resolve_wide_admission(32, 24576, True, "auto", {}), (896, True))
        self.assertEqual(mod.resolve_wide_admission(9, 128, False, "0", {}), (512, False))
        self.assertEqual(mod.resolve_wide_admission(9, 512, False, "0", {}), (512, False))
        self.assertEqual(mod.resolve_wide_admission(9, 128, False, "0", {}, ub=896), (896, False))
        with self.assertRaisesRegex(SystemExit, r"no_fit"):
            mod.resolve_wide_admission(32, 32768, True, "auto", {})
        # Tight split-wide ctx where 896 fails auto fit but 512 fits -> auto falls back to 512, explicit 896 fails closed.
        self.assertEqual(mod.resolve_wide_admission(32, 29696, True, "auto", {}), (512, True))
        with self.assertRaisesRegex(SystemExit, r"no_fit"):
            mod.resolve_wide_admission(32, 29696, True, "auto", {}, ub=896)
        # Tight single-card free memory where 896 fails reserve but 512 fits -> auto falls back to 512.
        tight_avail = mod.B70_BYTES - (350 << 20)
        self.assertEqual(mod.resolve_wide_admission(32, 8192, False, "auto", {}, available_bytes=tight_avail), (512, True))
        with self.assertRaisesRegex(SystemExit, r"no_fit"):
            mod.resolve_wide_admission(32, 8192, False, "auto", {}, ub=896, available_bytes=tight_avail)

    def test_topology_env_and_bench_width_admission(self):
        # A card-1-only worker must not inherit any split topology, including unknown future INK_SPLIT* keys.
        mod, _ = self.load_server(seqs=1)
        mod.CFG["engine_env"].update(INK_SPLIT="24", INK_SPLIT_CARDS="0", INK_SPLIT_PRIVATE="bad")

        async def single_card():
            en = mod.Engine(1)
            proc = FakeWireProcess(1)
            spawn = mock.AsyncMock(return_value=proc)
            with mock.patch.dict(os.environ, {"INK_SPLIT": "24", "INK_SPLIT_FUTURE": "bad"}, clear=True), \
                    mock.patch.object(asyncio, "create_subprocess_exec", new=spawn):
                await en.start()
                await en.stop()
                await asyncio.gather(en.reader, return_exceptions=True)
            env = spawn.await_args.kwargs["env"]
            self.assertFalse(any(k.startswith("INK_SPLIT") for k in env))
            en.errlog.close()

        asyncio.run(single_card())

        # Split workers get only the selected cut/head group, even if engine_env tried to supply another topology.
        mod, _ = self.load_server(seqs=16, extra={
            "cards": [[0, 1]], "split": "24",
            "engine_env": {"INK_RING9": "0", "INK_SPLIT": "47", "INK_SPLIT_CARDS": "1", "INK_SPLIT_CARD": "1"},
        })

        async def configured_split():
            en = mod.ENGINES[0]
            proc = FakeWireProcess(1)
            spawn = mock.AsyncMock(return_value=proc)
            with mock.patch.dict(os.environ, {"INK_SPLIT_FUTURE": "bad"}, clear=True), \
                    mock.patch.object(asyncio, "create_subprocess_exec", new=spawn):
                await en.start()
                await en.stop()
                await asyncio.gather(en.reader, return_exceptions=True)
            env = spawn.await_args.kwargs["env"]
            self.assertEqual({k for k in env if k.startswith("INK_SPLIT")}, {"INK_SPLIT", "INK_SPLIT_CARDS"})
            self.assertEqual((env["INK_SPLIT"], env["INK_SPLIT_CARDS"]), ("24", "0"))
            en.errlog.close()

        asyncio.run(configured_split())

        spec = importlib.util.spec_from_file_location(f"ink_bench_test_{self.loads}", ROOT / "tools" / "bench_c32.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        with mock.patch.dict(os.environ, {"INK_SPLIT": "24", "INK_SPLIT_CARDS": "0", "INK_SPLIT_FUTURE": "bad",
                                          "UNRELATED": "kept"}, clear=True):
            env = bench.clean_env(types.SimpleNamespace(ubatch=512))
        self.assertFalse(any(k.startswith("INK_SPLIT") for k in env))  # frozen single-card oracle
        self.assertEqual(env["UNRELATED"], "kept")

        tokens = self.base / "tokens.txt"
        tokens.write_text("1 2 3 4\n")

        def parse(mode, widths=None, ubatch=None, split_pipe=False):
            cmd = [mode, "--model", str(self.base / "model.gguf"), "--card", "1", "--split", "24", "--split-cards", "0",
                   "--ink-run", str(self.legacy), "--ink-run-multi", str(self.multi), "--tokens", str(tokens),
                   "--work-dir", str(self.base / f"bench-{mode}-{self.loads}")]
            if split_pipe:
                cmd.append("--split-pipe")
            if widths is not None:
                cmd += ["--widths", *map(str, widths)]
            if ubatch is not None:
                cmd += ["--ubatch", str(ubatch)]
            return bench.parser().parse_args(cmd)

        (self.base / "model.gguf").write_text("host-test")
        verify_args = parse("verify")
        bench.validate_args(verify_args)
        self.assertEqual(verify_args.widths, list(bench.SPLIT_DEFAULT_WIDTHS))
        self.assertGreaterEqual(verify_args.widths[0], 2)
        bench_args = parse("bench")
        bench.validate_args(bench_args)
        self.assertEqual(bench_args.widths, list(bench.SPLIT_BENCH_WIDTHS))
        self.assertGreaterEqual(bench_args.widths[0], 2)
        pipe_args = parse("bench", [16, 17], split_pipe=True)
        bench.validate_args(pipe_args)
        self.assertTrue(pipe_args.split_pipe)
        short_verify = parse("verify", [17], split_pipe=True)
        short_verify.n_gen = 2
        with self.assertRaisesRegex(bench.Failure, "multi-feature coverage requires --n-gen >= 3"):
            bench.validate_args(short_verify)
        no_split = parse("bench", [16], split_pipe=True)
        no_split.split = None
        no_split.split_cards = None
        with self.assertRaisesRegex(bench.Failure, r"--split-pipe requires candidate split 24"):
            bench.validate_args(no_split)
        with self.assertRaisesRegex(bench.Failure, r"split widths.*before oracle generation"):
            bench.validate_args(parse("verify", [1, 16]))
        for bad_ubatch in (16, 897):
            with self.subTest(bad_split_ubatch=bad_ubatch):
                with self.assertRaisesRegex(bench.Failure, r"max\(widths\) <= ubatch <= 896 before oracle generation"):
                    bench.validate_args(parse("verify", [32], bad_ubatch))
        bench.validate_args(parse("verify", [32], 32))
        cmd = ["verify", "--model", str(self.base / "model.gguf"), "--card", "1", "--split", "24", "--split-cards", "0",
               "--ink-run", str(self.legacy), "--ink-run-multi", str(self.multi), "--tokens", str(tokens),
               "--work-dir", str(self.base / "bench-invalid-main"), "--widths", "1"]
        with mock.patch.object(bench, "verify") as verify, mock.patch.object(bench, "generate_golden") as golden, \
                mock.patch.object(sys, "argv", ["bench_c32.py", *cmd]):
            self.assertEqual(bench.main(), 1)
            verify.assert_not_called()
            golden.assert_not_called()

    def test_bench_split_pipe_candidate_env_and_capability_ack(self):
        spec = importlib.util.spec_from_file_location(f"ink_bench_pipe_env_{self.loads}", ROOT / "tools" / "bench_c32.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        tokens = self.base / "pipe-env.tokens"
        tokens.write_text("1 2 3 4\n")
        model = self.base / "model.gguf"
        model.write_text("host-test")
        real_popen = subprocess.Popen

        def args_for(opt_in):
            cmd = ["bench", "--model", str(model), "--card", "1", "--split", "24", "--split-cards", "0",
                   "--ink-run", str(self.legacy), "--ink-run-multi", str(self.multi), "--tokens", str(tokens),
                   "--work-dir", str(self.base / f"pipe-env-{opt_in}"), "--widths", "16", "--timeout", "1"]
            if opt_in:
                cmd.append("--split-pipe")
            args = bench.parser().parse_args(cmd)
            bench.validate_args(args)
            return args

        def construct(opt_in, old_worker=False):
            args = args_for(opt_in)
            ready = f"@@READY {args.ctx} 16 {args.vocab} 200064 {EOS} 544 1\n"
            if opt_in and not old_worker:
                ready += "@@SPLIT_PIPE 1\n"
            # Normal fakes wait for Q; the old worker exits after READY so the required ack observes EOF.
            script = "import sys;sys.stdout.write(%r);sys.stdout.flush()" % ready
            if not old_worker:
                script += ";sys.stdin.readline()"
            captured = {}

            def fake_popen(cmd, **kwargs):
                captured.update(kwargs)
                return real_popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, bufsize=0)

            with mock.patch.dict(os.environ, {"INK_SPLIT_PIPE": "inherited", "INK_SPLIT_FUTURE": "bad"}, clear=True), \
                    mock.patch.object(bench.subprocess, "Popen", new=fake_popen):
                try:
                    mp = bench.MultiProcess(args, 16, self.base, False, None)
                except bench.Failure:
                    self.assertTrue(old_worker)
                    return captured, None
            return captured, mp

        default_env, mp = construct(False)
        self.assertNotIn("INK_SPLIT_PIPE", default_env["env"])
        self.assertNotIn("INK_SPLIT_FUTURE", default_env["env"])
        mp.abort()
        opted_env, mp = construct(True)
        self.assertEqual(opted_env["env"]["INK_SPLIT_PIPE"], "1")
        self.assertNotIn("INK_SPLIT_FUTURE", opted_env["env"])
        mp.abort()
        construct(True, old_worker=True)

    def test_bench_split_pipe_fragmented_binary_and_reconciliation(self):
        spec = importlib.util.spec_from_file_location(f"ink_bench_wire_{self.loads}", ROOT / "tools" / "bench_c32.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        payload = struct.pack("<II", 0x0A0A0A0A, 0x0A000A00)  # exact 2 * FP32, including newline bytes

        def make_parser(output, specs, stats_reply=None):
            script = "import os,sys\nsys.stdin.readline()\n"
            script += f"for b in {output!r}: os.write(1, bytes((b,)))\n"  # deliberately fragmented writes
            if stats_reply is not None:
                script += "sys.stdin.readline()\n"
                script += f"for b in {stats_reply!r}: os.write(1, bytes((b,)))\n"
            proc = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, bufsize=0)
            mp = bench.MultiProcess.__new__(bench.MultiProcess)
            mp.args = types.SimpleNamespace(vocab=2, timeout=2, split_pipe=True)
            mp.width = len(specs)
            mp.fixed = False
            mp.oracle = None
            mp.logits = True
            mp.split_pipe = True
            mp.requests = {}
            mp.slot_request = {}
            mp.used_slots = set()
            mp.batches = []
            mp.logical_waves = []
            mp.pipeline_decode_s = 0.0
            mp.pipeline_batches = 0
            mp.pipeline_tokens = 0
            mp.stats = None
            mp._stdout_buf = bytearray()
            mp.padded_vocab = 2
            mp.eos = EOS
            mp.dec_cap = 2
            mp.mr_batch = True
            mp.log_path = self.base / "host-bench-parser.stderr"
            mp.log = tempfile.TemporaryFile(mode="w")
            mp.p = proc
            os.set_blocking(proc.stdin.fileno(), False)
            os.set_blocking(proc.stdout.fileno(), False)
            for rid, slot, prompt_len, max_new in specs:
                req = bench.Request(rid, [1] * prompt_len, self.base / "unused.tokens", max_new, bench.Sampling())
                req.slot = slot
                req.observed = 1  # G already emitted generation zero
                mp.requests[rid] = req
                mp.slot_request[slot] = rid
            sent = []
            original_send = mp._send

            def send(line, deadline=None):
                sent.append(line)
                return original_send(line, deadline)

            mp._send = send
            return mp, sent

        def close(mp):
            for stream in (mp.p.stdin, mp.p.stdout, mp.p.stderr):
                try:
                    stream.close()
                except Exception:
                    pass
            try:
                mp.p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                mp.p.kill()
                mp.p.wait()
            try:
                mp.log.close()
            except Exception:
                pass

        def token(rid, slot, gen, position, terminal=False, generated=None, body=payload, token_id=7, reason="max"):
            out = f"@@T {rid} {slot} {gen} {token_id} {position}\n".encode() + body
            if terminal:
                generated = gen + 1 if generated is None else generated
                out += f"@@D {rid} {slot} {reason} {generated} 0.010\n".encode()
            return out

        specs = [(10, 3, 4, 3), (11, 1, 256, 2)]
        wire = b"@@M 2 3 1\n" + token(10, 3, 1, 5) + token(11, 1, 1, 257, True)
        wire += b"@@M 1 3\n" + token(10, 3, 2, 6, True) + b"@@PD 2 3\n"
        stats_reply = b"@@STATS 3 0.100 2 30.0 by_rows=2:1,1:1 attn=1+1:1,1:1\n"
        mp, sent = make_parser(wire, specs, stats_reply)
        try:
            mp.pipe([3, 1])
            self.assertEqual(sent, ["P 2 2 3 1"])
            stats = mp.finish()
            self.assertEqual(stats["steps"], 2)
            self.assertEqual(stats["decode_tokens"], 3)
            self.assertEqual(stats["by_rows"], {2: 1, 1: 1})
            self.assertEqual(stats["attention_groups"], {"1+1": 1, "1": 1})
            self.assertEqual(stats["logical_occupancy"], [2])
            self.assertEqual(stats["logical_by_rows"], {2: 1})
            self.assertEqual(stats["max_logical_rows"], 2)
            self.assertEqual(stats["max_decode_position"], 256)
            self.assertEqual(mp.pipeline_batches, 2)
            self.assertEqual(mp.pipeline_tokens, 3)
            self.assertGreaterEqual(mp.pipeline_decode_s, 0.0)
            self.assertTrue(all(req.done for req in mp.requests.values()))
        finally:
            close(mp)

        early_eos = b"@@M 1 0\n" + token(21, 0, 1, 4, True, generated=2, token_id=EOS, reason="eos") + b"@@PD 1 1\n"
        mp, _ = make_parser(early_eos, [(21, 0, 3, 4)])
        try:
            mp.pipe([0])
            self.assertEqual(mp.requests[21].end_reason, "eos")
            self.assertEqual(mp.requests[21].observed, 2)
        finally:
            close(mp)

        fixed_eos = b"@@M 1 0\n" + token(22, 0, 1, 4, token_id=EOS)
        fixed_eos += b"@@M 1 0\n" + token(22, 0, 2, 5, True, generated=3) + b"@@PD 2 2\n"
        mp, _ = make_parser(fixed_eos, [(22, 0, 3, 3)])
        mp.fixed = True
        try:
            mp.pipe([0])
            self.assertEqual(mp.requests[22].end_reason, "max")
            self.assertEqual(mp.requests[22].observed, 3)
        finally:
            close(mp)

        one = [(20, 0, 3, 2)]
        valid_one = b"@@M 1 0\n" + token(20, 0, 1, 4, True)
        cases = [
            ("short-payload", b"@@M 1 0\n@@T 20 0 1 7 4\n" + b"\n\n\n", one, [0], "short binary logits row"),
            ("missing-pd", valid_one, one, [0], "multi stdout EOF"),
            ("incorrect-pd-count", valid_one + b"@@PD 2 1\n", one, [0], "@@PD counts"),
            ("duplicate-m-slot", b"@@M 2 0 0\n", one, [0], "duplicate, stale or extra"),
            ("extra-m-slot", b"@@M 1 1\n", one, [0], "duplicate, stale or extra"),
            ("incorrect-m-count", b"@@M 2 0\n", one, [0], "illegal physical batch shape"),
            ("zero-m", b"@@M 0\n", one, [0], "illegal physical batch shape"),
            ("stale-request", b"@@M 1 0\n" + token(99, 0, 1, 4), one, [0], "row map mismatch"),
            ("missing-rows", b"@@PD 0 0\n", one, [0], "missing rows or completions"),
            ("extra-token", valid_one + token(20, 0, 2, 5) + b"@@PD 1 1\n", one, [0], "expected @@M or @@PD"),
        ]
        for name, output, request_specs, rows, error in cases:
            with self.subTest(malformed=name):
                mp, _ = make_parser(output, request_specs)
                try:
                    with self.assertRaisesRegex(bench.Failure, error):
                        mp.pipe(rows)
                finally:
                    close(mp)

        with self.subTest(malformed="caller-order"):
            mp, _ = make_parser(b"@@M 2 1 0\n", [(30, 0, 3, 2), (31, 1, 3, 2)])
            try:
                with self.assertRaisesRegex(bench.Failure, "caller order"):
                    mp.pipe([0, 1])
            finally:
                close(mp)

        with self.subTest(malformed="mixed-pipeline-cohorts"):
            many = [(100 + i, i, 3, 2) for i in range(17)]
            mp, _ = make_parser(b"@@M 2 0 16\n", many)
            try:
                with self.assertRaisesRegex(bench.Failure, "does not match scheduled"):
                    mp.pipe(list(range(17)))
            finally:
                close(mp)

        with self.subTest(malformed="B-before-initial-A"):
            many = [(100 + i, i, 3, 2) for i in range(17)]
            mp, _ = make_parser(b"@@M 1 16\n", many)
            try:
                with self.assertRaisesRegex(bench.Failure, "pipelined A cohort.*initial retirement order is A before B"):
                    mp.pipe(list(range(17)))
            finally:
                close(mp)

        # A0 leaves slots 0/1; accepted B0 then finishes. Serial fallback must emit [0,1] together, never [1], [0].
        with self.subTest(malformed="fragmented-serial-survivors"):
            specs = [(300 + i, i, 3, 4) for i in range(17)]
            wire = ("@@M 16 " + " ".join(map(str, range(16))) + "\n").encode()
            for i in range(16):
                wire += token(300 + i, i, 1, 4, terminal=i >= 2, token_id=EOS if i >= 2 else 7, reason="eos")
            wire += b"@@M 1 16\n" + token(316, 16, 1, 4, True, token_id=EOS, reason="eos")
            wire += b"@@M 1 1\n"
            mp, _ = make_parser(wire, specs)
            try:
                with self.assertRaisesRegex(bench.Failure, "serial fallback must retire the full surviving batch"):
                    mp.pipe(list(range(17)))
            finally:
                close(mp)

        # Positive control: exact A0, B0, A1, B1 is accepted and records second feedback plus EOS in both cohorts.
        with self.subTest(schedule="A0-B0-A1-B1"):
            specs = [(400 + i, i, 3, 4) for i in range(17)]
            wire = ("@@M 16 " + " ".join(map(str, range(16))) + "\n").encode()
            for i in range(16):
                wire += token(400 + i, i, 1, 4)
            wire += b"@@M 1 16\n" + token(416, 16, 1, 4)
            wire += ("@@M 16 " + " ".join(map(str, range(16))) + "\n").encode()
            for i in range(16):
                wire += token(400 + i, i, 2, 5, True, token_id=EOS, reason="eos")
            wire += b"@@M 1 16\n" + token(416, 16, 2, 5, True, token_id=EOS, reason="eos")
            wire += b"@@PD 4 34\n"
            mp, sent = make_parser(wire, specs)
            try:
                mp.pipe(list(range(17)))
                self.assertEqual(sent, ["P 3 17 " + " ".join(map(str, range(17)))])
                self.assertEqual(mp.pipeline_batches, 4)
                self.assertEqual(mp.pipeline_tokens, 34)
                self.assertEqual(mp.logical_waves[0]["second_feedback"], {"A", "B"})
                self.assertEqual(mp.logical_waves[0]["eos_batches"], 2)
            finally:
                close(mp)

    def test_bench_split_pipe_verify_multi_feature_and_timing_gates(self):
        spec = importlib.util.spec_from_file_location(f"ink_bench_coverage_{self.loads}", ROOT / "tools" / "bench_c32.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)

        for binary, profile, route, expected in ((False, False, False, True), (True, False, False, False),
                                                 (False, True, False, False), (False, False, True, False),
                                                 (True, True, False, False)):
            with self.subTest(binary_logits=binary, profile=profile, route_stats=route):
                args = types.SimpleNamespace(profile=profile, route_stats=route)
                self.assertEqual(bench.clean_timing(args, binary), expected)

        evidence = {
            "by_rows": {16: 1}, "logical_by_rows": {18: 1}, "reordered_batches": 1,
            "mixed_reuse_batches": 1, "p_eos_batches": 1, "pipeline_eos_batches": 1, "reuse_survivor_batches": 1,
            "pipeline_second_feedback_waves": 1, "pipeline_sampled_cohorts": ["A", "B"],
            "pipeline_mixed_waves": 1,
        }
        evidence_args = types.SimpleNamespace(n_gen=8, allow_n_gen_1=False, split_pipe=True, group_limit=32,
                                              allow_no_eos=False)
        bench.require_verify_evidence(evidence, 18, evidence_args)
        for key, value, error in (
            ("p_eos_batches", 0, "no EOS retirement during P"),
            ("pipeline_eos_batches", 0, "no EOS retirement in an accepted A or B pipeline cohort"),
            ("reuse_survivor_batches", 0, "no reused slot decoded alongside"),
            ("pipeline_second_feedback_waves", 0, "second feedback in both A and B"),
            ("pipeline_sampled_cohorts", ["A"], "seeded sampling.*both pipeline cohorts"),
            ("pipeline_mixed_waves", 0, "simultaneous greedy\\+seeded rows in both A and B"),
        ):
            with self.subTest(missing_coverage=key):
                incomplete = dict(evidence)
                incomplete[key] = value
                with self.assertRaisesRegex(bench.Failure, error):
                    bench.require_verify_evidence(incomplete, 18, evidence_args)

        # Drive the generator's request transitions without a GPU. The first P must free the short A slot after two
        # rounds, then admit sampled reuse while at least one initial survivor is still active.
        request_args = types.SimpleNamespace(split_pipe=True, n_gen=8, ctx=4096)
        requests = bench.make_requests([[1 + i % 3] for i in range(19)], self.base, request_args, 17, True, False)
        self.assertEqual(requests[15].max_new, 2)
        self.assertTrue(all(r.max_new == 8 for i, r in enumerate(requests[:17]) if i != 15))
        self.assertGreater(requests[0].sampling.temperature, 0)   # initial B
        self.assertGreater(requests[16].sampling.temperature, 0)  # initial A, slot 0
        self.assertGreater(requests[17].sampling.temperature, 0)  # sampled reuse
        active = {}
        limits = []
        reuse_with_survivor = False
        for action, value, extra in bench.replay(requests, 17, 32, True):
            if action == "start":
                req = value
                req.observed = 1  # G emitted generation zero
                if req.rid >= 17 and any(r.rid < 17 and not r.done for r in active.values()):
                    reuse_with_survivor = True
                active[extra] = req
                continue
            self.assertEqual(action, "pipe")
            limits.append(extra)
            for slot in value:
                req = active[slot]
                rounds = min(req.max_new - req.observed, extra if extra is not None else req.max_new)
                req.observed += rounds
                req.done = req.observed == req.max_new
            for slot in value:
                if active[slot].done:
                    active.pop(slot)
        self.assertEqual(limits[0], 2)
        self.assertIn(None, limits[1:])
        self.assertTrue(reuse_with_survivor)
        self.assertTrue(all(r.done for r in requests))
        self.assertFalse(active)

    def test_two_card_wire_routing_partial_excess_reuse_and_eof(self):
        # 2 cards x 16 seqs/card = 32 slots total, routed through real Engine._read + FakeWireProcess!
        mod, _ = self.load_server(seqs=16, extra={"cards": [0, 1]})
        self.assertEqual(len(mod.ENGINES), 2)
        self.assertEqual(len(mod.SLOTS), 32)

        async def run():
            procs = {0: FakeWireProcess(0), 1: FakeWireProcess(1)}

            async def fake_spawn(*args, **kwargs):
                return procs[int(args[1])]

            with mock.patch.object(asyncio, "create_subprocess_exec", side_effect=fake_spawn):
                for en in mod.ENGINES:
                    await en.start()

                # 1. Partial occupancy (10 requests across 2 cards -> 5 per card, distinct interleaved replies)
                async def submit(tag, max_new=6):
                    prompt = f"prompt-{tag}".encode()
                    slot, _, _ = mod.pick_slot(None, ("raw",), lambda _: prompt.decode())
                    seen = []

                    async def on_ev(kind, data):
                        seen.append((kind, list(data)))
                        return False

                    res = await mod._engine_job(slot, prompt, ("raw",), max_new, on_ev, {"alive": lambda: True})
                    return slot, res, seen

                part = await asyncio.wait_for(asyncio.gather(*(submit(f"p{i}") for i in range(10))), timeout=5)
                self.assertEqual(len({s.engine.card for s, _, _ in part}), 2)
                self.assertEqual(len({(s.engine.card, s.seq) for s, _, _ in part}), 10)
                for _, (reason, gen, _), seen in part:
                    self.assertEqual(reason, "eos")
                    self.assertEqual(gen[-1], EOS)
                    self.assertTrue(any(k == "T" for k, _ in seen))

                # 2. Full 32 slots + 1 excess (33rd request queues cleanly and reuses earliest freed slot!)
                full_plus = await asyncio.wait_for(asyncio.gather(*(submit(f"w{i}") for i in range(33))), timeout=5)
                used = {(s.engine.card, s.seq) for s, _, _ in full_plus}
                self.assertEqual(len(used), 32)
                self.assertGreaterEqual(procs[0].max_concurrent, 8)
                self.assertGreaterEqual(procs[1].max_concurrent, 8)
                for s in mod.SLOTS:
                    self.assertEqual(s.pending, 0)
                    self.assertFalse(s.lock.locked())

                # 3. Worker EOF mid-flight cleanly delivers EngineError & drains queues
                en0 = mod.ENGINES[0]
                await en0.stop()
                await asyncio.gather(en0.reader, return_exceptions=True)
                procs[0] = FakeWireProcess(0, fail_eof_after=1)
                await en0.start()
                slot0 = mod.SLOTS[0]
                slot0.pending += 1
                await mod._engine_job(slot0, b"eof-trigger", ("raw",), 6, lambda k, d: asyncio.sleep(0, result=False), {"alive": lambda: True})
                await asyncio.gather(en0.reader, return_exceptions=True)
                self.assertEqual(en0.state, "stopped")
                self.assertEqual(en0.queues, {})

                for en in mod.ENGINES:
                    await en.stop()
                    if en.reader:
                        await asyncio.gather(en.reader, return_exceptions=True)
                    if en.errlog:
                        en.errlog.close()

        asyncio.run(run())

    def test_explicit_shutdown_notifies_active_http_request(self):
        mod, _ = self.load_server(seqs=16)

        async def run():
            en = mod.ENGINES[0]
            proc = FakeWireProcess(0)
            with mock.patch.object(asyncio, "create_subprocess_exec", new=mock.AsyncMock(return_value=proc)):
                await en.start()
                slot = mod.SLOTS[0]
                slot.pending += 1
                request = asyncio.create_task(mod._engine_job(
                    slot, b"active-during-shutdown", ("raw",), 6,
                    lambda k, d: asyncio.sleep(0, result=False), {"alive": lambda: True}))
                while not any(line.startswith("G ") for line in proc.commands):
                    await asyncio.sleep(0)
                await en.stop()  # Q -> process EOF -> _read sends X while the HTTP request is still awaiting its queue
                with self.assertRaisesRegex(mod.EngineError, "stopped during the request"):
                    await asyncio.wait_for(request, timeout=1)
                self.assertTrue(en.reader.done())
                self.assertIsNone(en.proc)
                self.assertEqual(proc.commands[-1], "Q")
                self.assertEqual(en.queues, {})
                self.assertEqual(slot.pending, 0)
                en.errlog.close()

        asyncio.run(run())

    def test_split_pipe_single_worker_32_slots_drain_and_terminal_stop(self):
        mod, _ = self.load_server(seqs=32, extra={
            "cards": [[0, 1]], "split": "24",
            "engine_env": {"INK_RING9": "0", "INK_SPLIT_PIPE": "1"},
        })
        self.assertEqual(len(mod.ENGINES), 1)
        self.assertEqual(len(mod.SLOTS), 32)

        async def run():
            en = mod.ENGINES[0]
            proc = FakeWireProcess(1, split_pipe_ack=True, honor_stop=True)
            with mock.patch.object(asyncio, "create_subprocess_exec", new=mock.AsyncMock(return_value=proc)):
                await en.start()

                async def submit(tag, stop=False, sampled=False):
                    prompt = f"split-{tag}".encode()
                    slot, _, _ = mod.pick_slot(None, ("raw",), lambda _: prompt.decode())
                    seen = []

                    async def on_ev(kind, data):
                        seen.append((kind, list(data)))
                        return stop and kind == "T"

                    sampling = ({"temperature": 0.7, "top_p": 0.9, "top_k": 32, "min_p": 0.0, "seed": 123}
                                if sampled else None)
                    result = await mod._engine_job(slot, prompt, ("raw",), 6, on_ev, {"alive": lambda: True}, samp=sampling)
                    return slot, result, seen

                completed = await asyncio.wait_for(asyncio.gather(*(submit(f"w{i}") for i in range(33))), timeout=8)
                self.assertEqual(len({(s.engine.card, s.seq) for s, _, _ in completed}), 32)
                self.assertGreaterEqual(proc.max_concurrent, 16)
                self.assertEqual(proc._emitted_done, 33)
                for _, (reason, gen, _), _ in completed:
                    self.assertEqual(reason, "eos")
                    self.assertEqual(gen[-1], EOS)

                slot, (reason, gen, _), _ = await submit("cancel", stop=True, sampled=True)
                self.assertEqual(reason, "stop")
                self.assertNotIn(EOS, gen)
                rid = next(line.split()[1] for line in proc.commands if line.startswith("S "))
                sampling_cmd = next(line for line in proc.commands if line.startswith(f"P {rid} "))
                self.assertEqual(sampling_cmd.split()[2:], ["0.7", "0.9", "32", "0.0", "123"])
                self.assertIn(rid, proc.stop_rids)
                self.assertEqual(proc._emitted_done, 34)  # exactly one terminal record for the stopped request
                self.assertTrue(all(not s.lock.locked() and s.pending == 0 for s in mod.SLOTS))
                await en.stop()
                await asyncio.gather(en.reader, return_exceptions=True)
                en.errlog.close()

        asyncio.run(run())

    def test_bad_request_does_not_leak_slot_pending(self):
        mod, _ = self.load_server(seqs=16)

        class BadReq:
            async def json(self):
                return {"messages": [{"role": "user", "content": "hi"}], "max_tokens": "not-an-int"}

        async def run():
            with self.assertRaises(mod.web.HTTPBadRequest):
                await mod.chat_completions(BadReq())
            self.assertEqual(sum(s.pending for s in mod.SLOTS), 0)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
