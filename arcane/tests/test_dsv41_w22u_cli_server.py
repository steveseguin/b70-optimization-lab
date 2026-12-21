#!/usr/bin/env python3
"""Offline Wave-22U DeepSeek-V4.1 engine and server launch tests. No device or model is opened."""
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


VALID = ("auto", "0", ".25", "1.5", "2e-1", "+2", "4096")
INVALID = ("", "AUTO", "Auto", "-1", "-0.01", "nan", "NaN", "inf", "+inf", "1e999", "4096.01",
           "1GB", " 1", "2 ", "0xff", "1_0", "3.1.4", "1e")
ENV = {"B70_DSV41_EMBED_HOST": "1", "B70_DSV41_MOE_HOST_GB": "13.25"}


class WorkerCommandCaptured(Exception):
    """Stop at the process boundary, before server startup."""


class ServerTest(unittest.TestCase):
    base = ["--model", "fake.gguf", "--engine-bin", "b70_engine"]

    def test_replica_groups(self):
        for n in range(1, 9):
            with self.subTest(n=n):
                server.validate_deepseek41_args([",".join(map(str, range(n))), "8"], 1, "", -1, None, "", None)
        for groups in ([], [""], [" "], ["0,1,2,3,4,5,6,7,8"], ["0", "2,2"], ["01,1"],
                       ["0,-1"], ["2.0"], ["1,,2"], ["3,"], ["x"]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                server.validate_deepseek41_args(groups, 1, "", -1, None, "", None)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            server.parse_replica_card_groups(replica_cards="1,2;01")

    def worker(self, *args):
        with (mock.patch.object(server, "gguf_architecture", return_value="deepseek41"),
              mock.patch.dict(os.environ, ENV),
              mock.patch.object(server.subprocess, "Popen", side_effect=WorkerCommandCaptured) as popen,
              self.assertRaises(WorkerCommandCaptured)):
            server.main([*self.base, *args])
        popen.assert_called_once()
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--kv") + 1], "f16")
        for key, value in ENV.items():
            self.assertEqual(popen.call_args.kwargs["env"][key], value)
        return cmd

    def test_forwarding(self):
        cmd = self.worker("--card", "7")
        self.assertEqual(cmd[cmd.index("--card") + 1], "7")
        self.assertTrue({"--embed-host", "--no-embed-host", "--moe-host-gb"}.isdisjoint(cmd))
        for value in VALID:
            with self.subTest(value=value):
                cmd = self.worker("--cards", "4,3,1", "--embed-host", "--moe-host-gb", value)
                self.assertEqual(cmd[cmd.index("--cards") + 1], "4,3,1")
                self.assertIn("--embed-host", cmd)
                self.assertNotIn("--no-embed-host", cmd)
                self.assertEqual(cmd[cmd.index("--moe-host-gb") + 1], value)
        cmd = self.worker("--no-embed-host")
        self.assertIn("--no-embed-host", cmd)
        self.assertNotIn("--embed-host", cmd)
        for slots in ("2", "32"):
            with self.subTest(slots=slots):
                cmd = self.worker("--slots", slots)
                self.assertEqual(cmd[cmd.index("--slots") + 1], slots)

    def refused(self, arch, *args):
        err = io.StringIO()
        with (mock.patch.object(server, "gguf_architecture", return_value=arch),
              mock.patch.object(server, "_spawn_replicas", side_effect=AssertionError("unexpected worker launch")) as spawn,
              contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exc):
            server.main([*self.base, *args])
        self.assertEqual(exc.exception.code, 2)
        spawn.assert_not_called()
        return err.getvalue()

    def test_refused_before_launch(self):
        for arg in (["--embed-host"], ["--no-embed-host"], ["--moe-host-gb", "0"]):
            self.assertIn("deepseek41 only", self.refused("llama", *arg))
        for value in INVALID:
            with self.subTest(value=value):
                self.assertIn("--moe-host-gb", self.refused("deepseek41", "--moe-host-gb", value))
        self.assertIn("--moe-host-gb", self.refused("deepseek41", "--moe-host-gb"))
        self.assertIn("1..8", self.refused("deepseek41", "--cards", "0,1,2,3,4,5,6,7,8"))
        self.assertIn("--slots 1..32", self.refused("deepseek41", "--slots", "33"))


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Extend the existing host-only CLI harness with the architecture check and the env handoff.
        # The harness normally stops at --print-dispatch, before the handoff or any SYCL setup.
        src = (HERE.parent / "tools/b70_engine.cpp").read_text()
        guard = src[src.index("if ((embed_host_explicit ||"):src.index("if (tokenize_only) {")]
        start = src.index("auto set_handoff_env =")
        handoff = src[start:src.index('unset_env_var("B70_QWEN35_MTP_DRAFT")', start)]
        probe = host_source().replace("const std::string detected_arch(ta);",
                                      "const std::string detected_arch(ta);\n" + guard)
        probe = probe.replace("if (cli_tokens.empty()) return 0;", handoff + r'''
            std::printf("embed=%s moe=%s\n", std::getenv("B70_DSV41_EMBED_HOST"),
                        std::getenv("B70_DSV41_MOE_HOST_GB"));
            return 0;
        ''')
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "cli-probe"
        subprocess.run([os.environ.get("CXX_HOST", "c++"), "-std=c++20", "-DB70_SHARED_HOST_ONLY",
                        *include_flags(), f"-I{HERE.parent / 'tools'}", "-x", "c++", "-", "-o", str(cls.exe)],
                       input=probe, text=True, check=True, timeout=60)

    def cli(self, *args, arch="deepseek41", code=0):
        proc = subprocess.run([self.exe, "--model", "fake.gguf", *args],
                              env={**ENV, "TEST_DETECTED_ARCH": arch}, text=True, capture_output=True, timeout=5)
        self.assertEqual(proc.returncode, code, proc.stderr)
        if code:
            self.assertNotIn("DISPATCH", proc.stdout)
            return proc.stderr
        return proc.stdout

    def test_dispatch(self):
        for n in range(1, 9):
            with self.subTest(n=n):
                out = self.cli("--cards", ",".join(map(str, range(n))), "--print-dispatch")
                self.assertIn(f"ep={n}", out.split())
                self.assertNotIn("embed_host=", out)
                self.assertNotIn("moe_host_gb=", out)
        for value in VALID:
            with self.subTest(value=value):
                out = self.cli("--card", "3", "--embed-host", "--moe-host-gb", value, "--print-dispatch")
                self.assertIn("ep=1", out.split())
                self.assertIn("embed_host=1", out.split())
                self.assertIn("moe_host_gb=" + value, out.split())
        self.assertIn("embed_host=0", self.cli("--no-embed-host", "--print-dispatch"))
        self.assertIn("1..8 GPUs", self.cli("--cards", "0,1,2,3,4,5,6,7,8", "--print-dispatch", code=2))

    def test_env_handoff(self):
        self.assertEqual(self.cli().strip(), "embed=1 moe=13.25")
        self.assertEqual(self.cli("--no-embed-host").strip(), "embed=0 moe=13.25")
        self.assertEqual(self.cli("--moe-host-gb", "auto").strip(), "embed=1 moe=auto")
        self.assertEqual(self.cli("--no-embed-host", "--embed-host", "--moe-host-gb", "0").strip(), "embed=1 moe=0")

    def test_refused(self):
        for value in INVALID:
            with self.subTest(value=value):
                self.assertIn("--moe-host-gb expects", self.cli("--moe-host-gb", value, code=2))
        self.assertIn("--moe-host-gb expects", self.cli("--moe-host-gb", code=2))
        for arg in (["--embed-host"], ["--no-embed-host"], ["--moe-host-gb", "auto"]):
            self.assertIn("deepseek41 only", self.cli(*arg, "--print-dispatch", arch="inkling2", code=2))


if __name__ == "__main__":
    unittest.main()
