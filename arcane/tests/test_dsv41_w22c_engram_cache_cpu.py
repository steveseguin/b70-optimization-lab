#!/usr/bin/env python3
"""Wave-22C raw Engram row cache. Host-only, with sparse fixtures under TMPDIR."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class EngramCache(unittest.TestCase):
    def test_cache(self):
        source = Path(__file__).resolve().with_suffix(".cpp")
        with tempfile.TemporaryDirectory(prefix="w22c-engram-") as tmp:
            env = dict(os.environ, TMPDIR=tmp)
            exe = Path(tmp) / "engram_cache"
            subprocess.run([
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY", "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-no-pie",
                source, "-Wl,--wrap=pread,--wrap=__pread_chk", "-o", exe,
            ], env=env, check=True)
            subprocess.run([exe], env=env, check=True, timeout=180)


if __name__ == "__main__":
    unittest.main(verbosity=2)
