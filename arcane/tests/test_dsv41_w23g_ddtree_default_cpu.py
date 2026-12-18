#!/usr/bin/env python3
"""Wave-23G DDTree offload defaults and Balanced BF16 XMX CPU gates."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from arcane_include import include_flags


class DDTreeDefaultCpu(unittest.TestCase):
    def run_cpu(self, *flags):
        source = Path(__file__).resolve().with_suffix(".cpp")
        with tempfile.TemporaryDirectory(prefix="w23g-ddtree-") as tmp:
            env = dict(os.environ, TMPDIR=tmp)
            exe = Path(tmp) / "ddtree_default"
            subprocess.run([
                "g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY", *flags, *include_flags(),
                source, "-o", exe,
            ], env=env, check=True)
            # The BF16 flag is cached on first use, so each case needs a fresh process.
            key = "B70_DSV41_BF16_DENSE_XMX"
            env.pop(key, None)
            for value, expected in ((None, 1), ("0", 0), ("1", 1)):
                with self.subTest(bf16_dense_xmx=value):
                    child_env = env if value is None else {**env, key: value}
                    result = subprocess.run([exe], env=child_env, check=True, timeout=30,
                                            stdout=subprocess.PIPE, text=True)
                    self.assertEqual(result.stdout.strip(), f"bf16_dense_xmx={expected}")

    def test_optimized(self):
        self.run_cpu("-O2")

    def test_sanitized(self):
        self.run_cpu("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                     "-fno-omit-frame-pointer", "-no-pie")


if __name__ == "__main__":
    unittest.main(verbosity=2)
