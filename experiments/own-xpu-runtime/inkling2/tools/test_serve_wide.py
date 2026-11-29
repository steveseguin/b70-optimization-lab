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
                self.assertEqual(mod.ENGINES[0].wide_ubatch, 512)
                self.assertEqual(mod.ENGINES[0]._spawn_environment().get("ZES_ENABLE_SYSMAN"), "1")
        # Audit #55: JSON INK_UBATCH: null must suppress inherited INK_UBATCH before resolving seq_ubatch
        with mock.patch.dict(os.environ, {"INK_UBATCH": "1024"}, clear=True):
            mod, _ = self.load_server(seqs=16, extra={**split, "engine_env": {"INK_RING9": "0", "INK_UBATCH": None}})
            self.assertEqual(mod.ENGINES[0].wide_ubatch, 512)
            self.assertEqual(mod.ENGINES[0]._spawn_environment().get("INK_UBATCH"), "512")
        # Audit #55: 4,096-byte alignment per full-context SWA K/V slice on odd ctx (19 x 10197, T=512, INK_RING=0)
        odd_est = mod.estimate_ring9(19, 10197, False, ubatch=512, ring_enabled=False)
        self.assertEqual(odd_est["fit"], "no_fit")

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

        def parse(mode, widths=None, ubatch=None):
            cmd = [mode, "--model", str(self.base / "model.gguf"), "--card", "1", "--split", "24", "--split-cards", "0",
                   "--ink-run", str(self.legacy), "--ink-run-multi", str(self.multi), "--tokens", str(tokens),
                   "--work-dir", str(self.base / f"bench-{mode}-{self.loads}")]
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
