#!/usr/bin/env python3
"""Wave-22D Track A DSpark DDTree host gates (Engram push_tree, tree build/walk, commit index selection)."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class DDTreeCpu(unittest.TestCase):
    def test_ddtree(self):
        source = Path(__file__).resolve().with_suffix(".cpp")
        root = source.parents[1]
        with tempfile.TemporaryDirectory(prefix="w22d-ddtree-") as tmp:
            env = dict(os.environ, TMPDIR=tmp)
            exe = Path(tmp) / "ddtree"
            subprocess.run([
                "g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY", "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
                "-I", str(root / "include"), "-I", str(root / "include" / "runtime"),
                "-I", str(root / "include" / "loaders"), source, "-o", exe,
            ], env=env, check=True)
            subprocess.run([exe], env=env, check=True, timeout=300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
