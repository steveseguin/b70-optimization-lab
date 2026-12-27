#!/usr/bin/env python3
"""Host-only Muse Glimmer vision dispatch, native HTTP chat and CLI planning."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ARCANE = Path(__file__).resolve().parents[1]
with mock.patch.object(sys, "path", [str(ARCANE / "tests"), str(ARCANE / "serve"),
                                    str(ARCANE.parent / "cli"), *sys.path]):
    import universal_server as server
    from b70_cli import catalog, downloader, main, planner
    from test_muse_glimmer_stage1_cpu import fixture
    from test_vision_routing import ByteTokenizer, ImagePipe, ppm_url
    from test_wave15l_serving import make_request, run


ARCH = "muse-glimmer"


class EngineContract(unittest.TestCase):
    def test_vision_handoff(self):
        src = (ARCANE / "tools/b70_engine.cpp").read_text()
        self.assertIn('unset_env_var("B70_MUSE_VISION_PATH");', src[:src.index("std::string vision_path;")])
        keys = src.split("kVisionKeys[] =", 1)[1].split("};", 1)[0]
        self.assertIn('"B70_MUSE_VISION_PATH"', keys)
        handoff = src.split("} handoff{", 1)[1].split("};", 1)[0]
        self.assertRegex(handoff, r'detected_arch == "muse-glimmer"\s*\?\s*"B70_MUSE_VISION_PATH"')

    def test_vision_admission_before_dispatch(self):
        src = (ARCANE / "tools/b70_engine.cpp").read_text()
        block = src.split("if (!vision_path.empty()) {", 1)[1].split("ERROR: --vision requires", 1)[0]
        lpg, common = block.split("#ifdef B70_XE_LPG", 1)[1].split("#endif", 2)[1:]
        win = block.split("#ifdef B70_XE_LPG", 1)[1].split("#endif", 1)[0]
        self.assertIn('#ifdef _WIN32', win)
        self.assertIn('if (detected_arch == "muse-glimmer")', win)
        self.assertIn('if (!draft_path.empty())', win)
        self.assertIn("return 2;", win)
        self.assertIn('if (detected_arch != "gemma4" && detected_arch != "lfm2") {', lpg)
        self.assertIn("return 2;", lpg)
        self.assertNotIn(ARCH, lpg)
        self.assertIn('detected_arch != "muse-glimmer"', common)
        dispatch = src.split("DISPATCH backend=b70-universal", 1)[1].split(";", 1)[0]
        for field in ("vision=%s", "vision_path.c_str()", "dflash=%s", "dflash_dir.c_str()"):
            self.assertIn(field, dispatch)


class MuseTokenizer(ByteTokenizer):
    specials = {"<|image_start|>": 200080, "<|patch|>": 200092, "<|image_end|>": 200081}

    def encode(self, text, parse_special=True):
        if parse_special and text in self.specials:
            return [self.specials[text]]
        return super().encode(text, parse_special)


class MusePipe(ImagePipe):
    arch = native_text_chat = ARCH
    slots = 1

    def _write_all(self, wire):
        if wire.startswith(b"TC "):
            # Preserve the template's control IDs on both sides of the user content.
            self.chat_prefix, content = wire.split(b"user:")
            pieces = b" ".join(str(i).encode() for i in bytes.fromhex(content.decode()))
            self.pending.append(b"@@CHAT 200001,200008 200000 " + pieces + b" 200008\n")
        else:
            super()._write_all(wire)


class VisionServer(unittest.TestCase):
    def test_delimiters(self):
        engine = MusePipe({"vision": "1"})
        rows = [300000, 300001]
        self.assertEqual(server._wrap_vision_ids(MuseTokenizer(), engine, rows), [200080, *rows, 200081])
        with self.assertRaisesRegex(server.ChatRequestError, "single-token"):
            server._wrap_vision_ids(ByteTokenizer(), engine, rows)
        engine.ctx = 3
        with self.assertRaises(server.ContextLengthExceeded):
            server._wrap_vision_ids(MuseTokenizer(), engine, rows)

    def handler(self, engine):
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", engine, None)])
        return server.make_http_handler(pool, MuseTokenizer(), "native", "muse15", ["0"], 0)

    def test_splice_native_markers_in_chat(self):
        for count, draft in ((1, ""), (2, ""), (2, "dflash.gguf")):
            with self.subTest(images=count, draft=draft):
                engine = MusePipe({"vision": "1"}, vision="mmproj.gguf")
                engine.draft = draft
                engine.spec_kind = "dflash2" if draft else "none"
                parts = [{"type": "text", "text": "A"}]
                expected = [200000, 65]
                for i in range(count):
                    url = ppm_url(1, 1, (i, 2, 3))
                    parts.extend([{"type": "image_url", "image_url": {"url": url}},
                                  {"type": "text", "text": chr(66 + i)}])
                    expected.extend([200080, 9002 + 2 * i, 9003 + 2 * i, 200081, 66 + i])
                payload = {"messages": [{"role": "user", "content": parts}],
                           "max_tokens": 1, "reasoning_effort": "low"}
                status, _, raw = run(make_request(self.handler(engine), "/v1/chat/completions", payload))
                self.assertEqual(status, 200, raw)
                self.assertEqual(engine.chat_prefix, b"TC low ")
                self.assertEqual(engine.prompts, [expected + [200008]])
                self.assertEqual([rgb for _, _, _, rgb in engine.images], [bytes((i, 2, 3)) for i in range(count)])

    def test_models_follows_worker_capability(self):
        for cap, inputs in (("0", ["text"]), ("1", ["text", "image"])):
            engine = MusePipe({"vision": cap}, vision="mmproj.gguf")
            request = make_request(self.handler(engine), "/v1/models", {})
            request.do_GET()
            item = json.loads(request.wfile.getvalue())["data"][0]
            self.assertEqual(item["input_modalities"], inputs)
            self.assertEqual(item["output_modalities"], ["text"])

    def test_server_forwards_both_paths(self):
        for cards in ("0", "0,1", "0,1,2,3"):
            for draft in ("", "draft.gguf"):
                with self.subTest(cards=cards, draft=draft):
                    server.validate_muse_args([cards], 1, "", -1, False, draft, None)
                    spec = "dflash2 mtp=3" if draft else "none mtp=0"
                    ready = f"@@READY arch={ARCH} tp={len(cards.split(','))} slots=1 spec={spec}\n"
                    with (mock.patch.object(server.subprocess, "Popen") as popen,
                          mock.patch.object(server.EngineWorker, "_readline_bytes",
                                            side_effect=[b"@@CAP vision=1\n", ready.encode()])):
                        worker = server.EngineWorker("engine", None, 0, cards, "target.gguf", 8192, "f16",
                                                     draft=draft, vision="mmproj.gguf")
                    self.assertTrue(worker.ready and worker.supports_vision)
                    cmd = popen.call_args.args[0]
                    self.assertEqual(cmd[cmd.index("--vision") + 1], "mmproj.gguf")
                    self.assertEqual("--draft" in cmd, bool(draft))
                    if draft:
                        self.assertEqual(cmd[cmd.index("--draft") + 1], draft)
                    worker.capabilities["vision"] = "0"
                    with self.assertRaisesRegex(RuntimeError, "Muse vision"):
                        worker._require_muse_support()


class MuseCli(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(mock.patch.dict(os.environ, B70_HOME=tmp.name))
        os.environ.pop("B70_UNIVERSAL_ENGINE_BIN", None)
        self.enterContext(mock.patch.object(planner, "detect_intel_gpus", return_value=[]))
        self.enterContext(mock.patch.object(planner, "find_installed_universal_engine", return_value=root))
        engine = downloader.universal_engine_binary(root)
        self.engine = engine
        engine.parent.mkdir()
        engine.write_bytes(b"\x7fELF Architectures: muse-glimmer\nUsage: --lookup --draft "
                           b"muse-glimmer-tp muse-glimmer-dflash2 B70_MUSE_VISION_PATH")
        script = root / "serve/universal_server.py"
        script.parent.mkdir()
        script.write_text('ARCH = "muse-glimmer"\n# Muse Glimmer needs 1, 2 or 4 cards per replica\n'
                          'def validate_muse_args(): pass\n' +
                          "".join(f'ap.add_argument("--{flag}")\n' for flag in ("mode", "draft", "spec", "vision")))
        self.entry = next(e for e in catalog.built_in_catalog() if e.architecture == ARCH)
        self.target, self.draft, self.projector = (root / f.filename for f in self.entry.files)
        fixture(self.target)
        self.draft.write_bytes(b"draft")
        self.projector.write_bytes(b"projector")
        self.entry.local_path = str(self.target)
        self.entry.drafter_path, self.entry.vision_path = catalog._gguf_sidecars(self.target, ARCH, self.entry.files)

    def test_projector_download_and_discovery(self):
        self.assertIn(ARCH, planner.NATIVE_VISION_UNIVERSAL_ARCHS)
        target, _, projector = self.entry.files
        self.assertEqual((projector.role, projector.bytes_size), ("vision", 1664293760))
        self.assertEqual((projector.hf_repo, projector.revision), (target.hf_repo, target.revision))
        self.assertIn(projector, downloader.selected_model_files(self.entry, include_vision=True))
        self.assertNotIn(projector, downloader.selected_model_files(self.entry))
        self.assertEqual(catalog._gguf_sidecars(self.target, ARCH), (None, str(self.projector)))
        self.assertEqual((self.entry.drafter_path, self.entry.vision_path), (None, str(self.projector)))
        resolved = catalog.resolve_model(str(self.target))
        self.assertEqual((resolved.drafter_path, resolved.vision_path), (None, str(self.projector)))

    def test_plans(self):
        def plan(**kwargs):
            return planner.B70UniversalAdapter().plan(self.entry, planner.LaunchOptions(**kwargs), [0, 1, 2, 3]).command

        for verb in ("run", "serve"):
            args = main.build_parser().parse_args([verb, "muse15", "--no-vision"])
            self.assertIs(args.vision, False)
            self.assertNotIn("--vision", plan(use_vision=args.vision, slots=1))
            self.assertEqual(main.build_parser().parse_args([verb, "muse15"]).vision, "auto")
        for n in (1, 2, 4):
            for draft in (None, str(self.draft)):
                with self.subTest(gpus=n, draft=draft):
                    cmd = plan(use_vision="auto", slots=1, gpus=n, draft=draft)
                    self.assertEqual(cmd[cmd.index("--vision") + 1], str(self.projector))
                    self.assertEqual("--draft" in cmd, bool(draft))
                    if draft:
                        self.assertEqual(cmd[cmd.index("--draft") + 1], draft)
        self.assertIn("--vision", plan(use_vision=True, slots=1))
        with self.assertRaisesRegex(ValueError, "--slots 1"):
            plan(use_vision=True, slots=2)

    def test_stale_engine_needs_upgrade_only_for_vision(self):
        self.engine.write_bytes(self.engine.read_bytes().replace(b"B70_MUSE_VISION_PATH", b""))
        adapter = planner.B70UniversalAdapter()
        with self.assertRaisesRegex(ValueError, "lacks Muse vision"):
            adapter.plan(self.entry, planner.LaunchOptions(use_vision=True), [0])
        text = adapter.plan(self.entry, planner.LaunchOptions(use_vision=False), [0])
        self.assertNotIn("--vision", text.command)

    def test_info_counts_projector_once(self):
        for draft in (None, str(self.draft)):
            args = ["info", str(self.target), "--json", "--cards", "0,1,2,3"]
            if draft:
                args += ["--draft", draft]
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main.main(args), 0)
            enabled = json.loads(output.getvalue())
            opts = planner.LaunchOptions(gpus=4, use_vision=False, draft=draft)
            disabled = planner.estimate_model_info(self.entry, opts)
            self.assertEqual(enabled["vision_path"], str(self.projector))
            self.assertIsNone(disabled["vision_path"])
            self.assertEqual((enabled["companions_gib"] - disabled["companions_gib"]) * (1 << 30),
                             self.projector.stat().st_size)


if __name__ == "__main__":
    unittest.main()
