#!/usr/bin/env python3
"""Wave-23F DSpark DDTree probability gates, optimized and with ASan/UBSan."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from arcane_include import include_flags


class DDTreeMarginCpu(unittest.TestCase):
    def run_cpu(self, *flags):
        source = Path(__file__).resolve().with_suffix(".cpp")
        with tempfile.TemporaryDirectory(prefix="w23f-ddtree-") as tmp:
            env = dict(os.environ, TMPDIR=tmp)
            exe = Path(tmp) / "ddtree_margin"
            subprocess.run([
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY", *flags, *include_flags(),
                source, "-o", exe,
            ], env=env, check=True)
            subprocess.run([exe], env=env, check=True, timeout=300)

    def test_optimized(self):
        self.run_cpu()

    def test_sanitized(self):
        self.run_cpu("-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                     "-fno-omit-frame-pointer", "-no-pie")


if __name__ == "__main__":
    unittest.main(verbosity=2)
