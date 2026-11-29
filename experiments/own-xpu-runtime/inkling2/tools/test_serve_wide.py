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
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SERVER_SOURCE = ROOT / "serve" / "server.py"
EOS = 200006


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

    def __init__(self, card, fail_eof_after=None):
        self.card = card
        self.fail_eof_after = fail_eof_after
        self._out = asyncio.Queue()
        self._out.put_nowait(b"@@READY\n")
        self._done = asyncio.Event()
        self._rc = 0
        self.commands = []
        self.active_rids = set()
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
        for k in range(n_tok - 1):
            await asyncio.sleep(0.002 * (1 + (seq_num % 3)))
            if self._done.is_set():
                return
            self._out.put_nowait(f"@@T {rid} {base_tok + k}\n".encode())
        await asyncio.sleep(0.002)
        if self._done.is_set():
            return
        self._out.put_nowait(f"@@T {rid} {EOS}\n".encode())
        self._out.put_nowait(f"@@D {rid} eos 1 {n_tok} 0.001 0.010 {n_tok} 0 0 {1 + n_tok}\n".encode())
        self.active_rids.discard(rid)
        self._emitted_done += 1
        if self.fail_eof_after is not None and self._emitted_done >= self.fail_eof_after:
            self._finish(137)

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

        # Wide widths 9, 16, 32 select sibling ink_run_multi, default ctx 8192 and ubatch 512
        mod.CFG.pop("engine_multi_bin", None)
        for seqs in (9, 16, 32):
            with self.subTest(seqs=seqs):
                mod.CFG["seqs_per_card"] = seqs
                with mock.patch.dict(os.environ, {}, clear=True):
                    en = mod.Engine(0)
                self.assertEqual(en.engine_bin, str(self.multi))
                self.assertEqual(en.tiers, [8192])
                self.assertEqual(en.wide_ubatch, 512)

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

        # Wide + split fails closed
        mod.CFG["seqs_per_card"] = 16
        mod.CFG["split"] = "24"
        with self.assertRaisesRegex(SystemExit, r"split engine holds one conversation"):
            mod.Engine([0, 1])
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
            with self.assertRaisesRegex(SystemExit, r"at most 896.*ring9"):
                mod.Engine(0)
        # Explicit engine_env.INK_UBATCH overrides inherited env and still gets validated
        mod.CFG["engine_env"]["INK_UBATCH"] = "31"
        with mock.patch.dict(os.environ, {"INK_UBATCH": "512"}, clear=True):
            with self.assertRaisesRegex(SystemExit, r"engine_env\.INK_UBATCH.*at least seqs_per_card"):
                mod.Engine(0)
        mod.CFG["engine_env"].pop("INK_UBATCH", None)

    def test_spawn_env_precedence_and_narrow_preservation(self):
        mod, _ = self.load_server(seqs=1)

        async def check(seqs, extra_env=None, exp_ubatch=None):
            mod.CFG["seqs_per_card"] = seqs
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
                self.assertEqual(env["INK_UBATCH"], str(exp_ubatch))
                for k in ("INK_DRAFT", "INK_SPEC", "INK_SERVE_CACHES", "INK_LOAD_CACHE"):
                    self.assertNotIn(k, env)
                self.assertEqual(env["INK_VISION"], "mmproj.gguf")
            self.assertEqual(kwargs["limit"], 1 << 24)
            en.errlog.close()

        async def run():
            await check(1)
            await check(8, exp_ubatch=896)
            await check(16, exp_ubatch=512)
            await check(32, extra_env={"INK_UBATCH": "640"}, exp_ubatch=640)

        asyncio.run(run())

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
