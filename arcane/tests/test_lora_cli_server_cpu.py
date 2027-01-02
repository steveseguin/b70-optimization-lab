#!/usr/bin/env python3
"""CPU-only tests for universal_server --lora spec parsing, CLI, and argv forwarding."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parents[1] / "serve"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import universal_server as server  # noqa: E402


class _CapturedCommand(Exception):
    def __init__(self, cmd):
        super().__init__("captured b70_engine command")
        self.cmd = list(cmd)


def _extract_lora_flags(cmd):
    """Return the ordered list of values following each --lora in cmd."""
    values = []
    i = 0
    while i < len(cmd):
        if cmd[i] == "--lora":
            if i + 1 >= len(cmd):
                raise AssertionError(f"--lora without value at end of cmd: {cmd}")
            values.append(cmd[i + 1])
            i += 2
        else:
            i += 1
    return values


class LoraSpecParseTests(unittest.TestCase):
    def test_valid_specs(self):
        cases = [
            ("adapter.gguf", ("adapter.gguf", 1.0)),
            ("/tmp/adapters/my-adapter.gguf", ("/tmp/adapters/my-adapter.gguf", 1.0)),
            ("adapter.gguf:0.5", ("adapter.gguf", 0.5)),
            ("adapter.gguf:0.0", ("adapter.gguf", 0.0)),
            ("adapter.gguf:-1.5", ("adapter.gguf", -1.5)),
            ("adapter.gguf:2.0", ("adapter.gguf", 2.0)),
            # ':' before the last '/' or '\\' belongs to the directory name, not the scale.
            ("/tmp/dir:sub/adapter.gguf", ("/tmp/dir:sub/adapter.gguf", 1.0)),
            ("/tmp/dir:sub/adapter.gguf:0.25", ("/tmp/dir:sub/adapter.gguf", 0.25)),
            (r"C:\dir:sub\adapter.gguf", (r"C:\dir:sub\adapter.gguf", 1.0)),
            (r"C:\dir:sub\adapter.gguf:1.25", (r"C:\dir:sub\adapter.gguf", 1.25)),
            (r"C:\dir\sub:name:0.5", (r"C:\dir\sub:name", 0.5)),
            # Existence is checked by b70_engine, matching --draft / --vision convention.
            ("nonexistent-lora-file.gguf:0.75", ("nonexistent-lora-file.gguf", 0.75)),
            ("adapter.gguf:1:2", ("adapter.gguf:1", 2.0)),  # split on last ':' only
            ("a.gguf:3.4028234663852886e38", ("a.gguf", 3.4028234663852886e38)),  # exact FLT_MAX
        ]
        for spec, expected in cases:
            with self.subTest(spec=spec):
                path, scale = server._parse_lora_spec(spec)
                self.assertEqual((path, scale), expected)
                self.assertEqual(type(scale), float)

    def test_invalid_specs(self):
        bad = [
            "",
            ":1.0",
            "adapter.gguf:",
            "adapter.gguf:nan",
            "adapter.gguf:NaN",
            "adapter.gguf:inf",
            "adapter.gguf:-inf",
            "adapter.gguf:+inf",
            "adapter.gguf:Infinity",
            "adapter.gguf:abc",
            "adapter.gguf:0.5abc",
            "adapter.gguf: ",
            # P2-6: match C++ b70::lora::parse_lora_spec + float32 and path guards.
            "a.gguf:1e39",
            "a.gguf:-1e39",
            "a.gguf:1e-100",
            "a.gguf:1e-400",
            "a.gguf:١",
            "a.gguf:1_0",
            "a.gguf:0x1p2",
            "a.gguf:1\n",
            "a\nb.gguf:1",
            "a\rb.gguf:1",
            "a\tb.gguf:1",
            "a\x7fb.gguf:1",
            "-file.gguf",
            "-file.gguf:1",
        ]
        for spec in bad:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    server._parse_lora_spec(spec)

    def test_validate_lora_args(self):
        server.validate_lora_args(None)
        server.validate_lora_args([])
        server.validate_lora_args(["a.gguf", "b.gguf:0.5"])
        with self.assertRaises(ValueError):
            server.validate_lora_args(["a.gguf", "b.gguf:abc"])


class LoraCliAndForwardingTests(unittest.TestCase):
    def test_studio_config_rejects_lora_before_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            studio_path = Path(tmp) / "studio.json"
            studio_path.write_text(json.dumps({
                "version": 1,
                "models": [{"id": "m1", "model_path": str(Path(tmp) / "model.gguf"),
                            "vram_est_mib": 1024, "host_ram_est_mib": 512}],
            }), encoding="utf-8")
            token_path = str(Path(tmp) / "token")
            with mock.patch.object(server.subprocess, "Popen") as popen, \
                    mock.patch.object(server, "_spawn_replicas") as spawn:
                with self.assertRaises(SystemExit) as cm, \
                        mock.patch("sys.stderr") as stderr:
                    server.main([
                        "--engine-bin", "/fake/b70_engine",
                        "--studio-config", str(studio_path),
                        "--auth-token-file", token_path,
                        "--lora", "adapter.gguf:1",
                    ])
                self.assertEqual(cm.exception.code, 2)
                err_text = "".join(call.args[0] for call in stderr.write.call_args_list if call.args)
                self.assertIn("--studio-config cannot be combined with", err_text)
                self.assertIn("--lora", err_text)
                popen.assert_not_called()
                spawn.assert_not_called()

    def test_lora_cli_edge_specs_rejected(self):
        ap = server.build_arg_parser()
        args = ap.parse_args(["--engine-bin", "/fake/b70_engine", "--lora=-file.gguf"])
        self.assertEqual(args.lora, ["-file.gguf"])
        with self.assertRaises(ValueError):
            server.validate_lora_args(args.lora)
        # Separated argv form with a leading '-' is rejected by argparse as an option-like token.
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            ap.parse_args(["--engine-bin", "/fake/b70_engine", "--lora", "-file.gguf"])

    def test_argparse_repeatable(self):
        ap = server.build_arg_parser()
        args = ap.parse_args(["--engine-bin", "/fake/b70_engine", "--model", "model.gguf"])
        self.assertEqual(args.lora, [])

        specs = ["first.gguf", "second.gguf:0.5", r"/tmp/dir:x/third.gguf:-1.25"]
        argv = ["--engine-bin", "/fake/b70_engine", "--model", "model.gguf"]
        for s in specs:
            argv += ["--lora", s]
        argv += ["--lora=first.gguf"]  # --opt=val form also appends in order
        args = ap.parse_args(argv)
        self.assertEqual(args.lora, specs + ["first.gguf"])

    def _build_worker_cmd(self, lora=None):
        with mock.patch.object(server, "gguf_architecture", return_value="qwen35"), \
                mock.patch.dict("os.environ", {"B70_VRAM_PREFLIGHT": "0"}), \
                mock.patch.object(server.subprocess, "Popen",
                                  side_effect=lambda cmd, *a, **k: (_ for _ in ()).throw(_CapturedCommand(cmd))):
            try:
                server.EngineWorker(
                    "/fake/b70_engine",
                    None,
                    0,
                    "0",
                    "model.gguf",
                    4096,
                    "f16",
                    lora=lora,
                )
            except _CapturedCommand as exc:
                return exc.cmd
        self.fail("EngineWorker.__init__ did not attempt to spawn b70_engine")

    def test_forwarding_preserves_order_and_exact_specs(self):
        specs = [
            "first.gguf",
            "second.gguf:0.5",
            r"/tmp/dir:x/third.gguf:-1.50",
            "second.gguf:0.5",  # duplicates are preserved, never deduplicated
            "nonexistent.gguf:0.0",
        ]
        cmd = self._build_worker_cmd(lora=specs)
        self.assertEqual(_extract_lora_flags(cmd), specs)
        # Exact adjacency of --lora <spec> pairs as well.
        pairs = [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok == "--lora"]
        self.assertEqual(pairs, specs)
        for spec in specs:
            self.assertEqual(cmd.count(spec), 1 if spec != "second.gguf:0.5" else 2)
        self.assertIn("--serve", cmd)

    def test_forwarding_default_and_none(self):
        self.assertEqual(_extract_lora_flags(self._build_worker_cmd()), [])
        self.assertEqual(_extract_lora_flags(self._build_worker_cmd(lora=None)), [])
        self.assertEqual(_extract_lora_flags(self._build_worker_cmd(lora=[])), [])

    def test_invalid_spec_rejected_before_spawn(self):
        with mock.patch.object(server, "gguf_architecture", return_value="qwen35"), \
                mock.patch.dict("os.environ", {"B70_VRAM_PREFLIGHT": "0"}), \
                mock.patch.object(server.subprocess, "Popen") as popen:
            for bad in (["ok.gguf", "bad.gguf:nan"], [":1.0"], ["bad.gguf:"]):
                with self.subTest(lora=bad):
                    with self.assertRaises(ValueError):
                        server.EngineWorker(
                            "/fake/b70_engine", None, 0, "0", "model.gguf", 4096, "f16", lora=bad,
                        )
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
