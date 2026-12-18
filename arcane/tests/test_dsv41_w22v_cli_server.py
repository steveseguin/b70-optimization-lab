#!/usr/bin/env python3
"""Wave-22V offline tests for DeepSeek-V4.1 expert profiles and prefill borrowing."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "serve"))
import universal_server as server
from test_b70_engine_cli_flags import host_source, include_flags


ENV = {"B70_DSV41_XEH_PATH": "inherited.xeh", "B70_DSV41_PREFILL_BORROW": "1"}
BASE = ["--model", "fake.gguf"]
OPTIONS = (["--xeh", "auto"], ["--prefill-borrow"], ["--no-prefill-borrow"])
INVALID = (["--xeh"], ["--xeh="], ["--xeh", ""], ["--xeh", " \t"], ["--xeh", "--prefill-borrow"])


class WorkerCaptured(Exception):
    """Stop immediately before spawning the worker."""


class LaunchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Add the real architecture guards and environment handoff to the shared CPU-only parser.
        src = (HERE.parent / "tools/b70_engine.cpp").read_text()
        guard = src[src.index("if ((embed_host_explicit ||"):src.index("if (tokenize_only) {")]
        start = src.index("auto set_handoff_env =")
        handoff = src[start:src.index('unset_env_var("B70_QWEN35_MTP_DRAFT")', start)]
        arch = "const std::string detected_arch(ta);"
        probe = host_source().replace(arch, arch + "\n" + guard)
        probe = probe.replace("if (cli_tokens.empty()) return 0;", handoff + r'''
            for (auto key : {"B70_DSV41_XEH_PATH", "B70_DSV41_PREFILL_BORROW"}) {
                const char* value = std::getenv(key);
                std::puts(value ? value : "<unset>");
            }
            return 0;
        ''')
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "cli-probe"
        subprocess.run([os.environ.get("CXX_HOST", "c++"), "-std=c++20", "-DB70_SHARED_HOST_ONLY",
                        *include_flags(), f"-I{HERE.parent / 'tools'}", "-x", "c++", "-", "-o", str(cls.exe)],
                       input=probe, text=True, check=True, timeout=60)

    def engine(self, *args, arch="deepseek41", env=ENV, code=0):
        proc = subprocess.run([self.exe, *args], env={**env, "TEST_DETECTED_ARCH": arch},
                              text=True, capture_output=True, timeout=5)
        self.assertEqual(proc.returncode, code, proc.stderr)
        if code:
            self.assertNotIn("DISPATCH", proc.stdout)
            return proc.stderr
        return proc.stdout

    def worker(self, *args):
        with (mock.patch.object(server, "gguf_architecture", return_value="deepseek41"),
              mock.patch.dict(os.environ, ENV),
              mock.patch.object(server.subprocess, "Popen", side_effect=WorkerCaptured) as popen,
              self.assertRaises(WorkerCaptured)):
            server.main([*BASE, "--engine-bin", str(self.exe), *args])
        popen.assert_called_once()
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[0], str(self.exe))
        self.assertEqual({k: popen.call_args.kwargs["env"][k] for k in ENV}, ENV)
        return cmd[1:]

    def test_omission_preserves_environment(self):
        args = self.worker()
        self.assertTrue({"--xeh", "--prefill-borrow", "--no-prefill-borrow"}.isdisjoint(args))
        dispatch = self.engine(*args, "--print-dispatch")
        self.assertNotIn(" xeh=", dispatch)
        self.assertNotIn(" prefill_borrow=", dispatch)
        self.assertEqual(self.engine(*args).splitlines(), list(ENV.values()))
        self.assertEqual(self.engine(*args, env={}).splitlines(), ["<unset>", "<unset>"])
        self.assertEqual(self.engine(*self.worker("--xeh", "off")).splitlines(), ["off", "1"])
        self.assertEqual(self.engine(*self.worker("--no-prefill-borrow")).splitlines(), ["inherited.xeh", "0"])

    def test_worker_dispatch_and_handoff(self):
        for value in ("auto", "off", "/tmp/expert hits=1.xeh"):
            for flag, expected in (("--prefill-borrow", "1"), ("--no-prefill-borrow", "0")):
                with self.subTest(value=value, flag=flag):
                    args = self.worker("--cards", "2,4", "--embed-host", "--moe-host-gb", "auto",
                                       f"--xeh={value}", flag)
                    self.assertEqual(args[args.index("--xeh") + 1], value)
                    self.assertEqual([a for a in args if a.endswith("prefill-borrow")], [flag])
                    dispatch = self.engine(*args, "--print-dispatch")
                    self.assertIn(" ep=2 embed_host=1 moe_host_gb=auto", dispatch)
                    self.assertIn(f" xeh={value} prefill_borrow={expected}", dispatch)
                    self.assertEqual(self.engine(*args, env={}).splitlines(), [value, expected])

    def test_equals_and_last_override(self):
        args = [*BASE, "--xeh", "off", "--xeh=auto", "--no-prefill-borrow", "--prefill-borrow"]
        self.assertEqual(self.engine(*args, env={}).splitlines(), ["auto", "1"])
        self.assertEqual(self.engine(*self.worker("--xeh=-profile.xeh")).splitlines(),
                         [os.path.abspath("-profile.xeh"), "1"])

    def test_help(self):
        for help_text in (self.engine("--help"), server.build_arg_parser().format_help()):
            for text in ("--xeh", "auto|off|PATH", "--prefill-borrow", "--no-prefill-borrow"):
                self.assertIn(text, help_text)

    def test_engine_rejection(self):
        for args in INVALID:
            with self.subTest(args=args):
                self.assertIn("ERROR: --xeh requires a non-empty value ('auto', 'off', or file path)",
                              self.engine(*BASE, *args, code=2))
        for args in OPTIONS:
            with self.subTest(args=args):
                self.assertIn("ERROR: --xeh / --prefill-borrow are currently supported for deepseek41 only",
                              self.engine(*BASE, *args, "--print-dispatch", arch="llama", code=2))

    def test_server_rejection_before_launch(self):
        for arch, cases, message in (("llama", OPTIONS, "supported for deepseek41 only"),
                                     ("deepseek41", INVALID, "--xeh")):
            for args in cases:
                with self.subTest(arch=arch, args=args):
                    err = io.StringIO()
                    with (mock.patch.object(server, "gguf_architecture", return_value=arch),
                          mock.patch.object(server, "_spawn_replicas") as spawn,
                          contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exc):
                        server.main([*BASE, "--engine-bin", str(self.exe), *args])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(message, err.getvalue())
                    spawn.assert_not_called()

    def test_direct_validation(self):
        for kwargs in ({"xeh": " "}, {"xeh": "a\0b"}, {"prefill_borrow": "false"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                server.validate_deepseek41_args(["0"], 1, "", -1, None, "", None, **kwargs)


if __name__ == "__main__":
    unittest.main()
