#!/usr/bin/env python3
"""Run the Muse DFlash-2 policy and scratch checks with CPU sanitizers."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from arcane_include import ARCANE, include_flags


class MuseDFlashOpt(unittest.TestCase):
    def test_sanitizers(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "muse_w24g"
            subprocess.run([
                "g++", "-std=c++20", "-O1", "-g", "-DB70_SHARED_HOST_ONLY",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-pie", "-no-pie",
                "-Wall", "-Wextra", f"-I{ARCANE / 'src/models'}", *include_flags(),
                Path(__file__).with_suffix(".cpp"), "-o", exe,
            ], check=True, timeout=180)
            subprocess.run([exe], check=True, timeout=30, env=dict(os.environ, UBSAN_OPTIONS="halt_on_error=1"))


if __name__ == "__main__":
    unittest.main()
