#!/usr/bin/env python3
"""Issue #312. Run the host layout oracle and syntax-check both DenseGraph targets without a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from arcane_include import ARCANE, include_flags

MODELS = ARCANE / "src/models"
SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
FLAGS = ["-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{MODELS}"]


class DenseTpKv(unittest.TestCase):
    def test_layout(self):
        with tempfile.TemporaryDirectory(prefix="dense-tp-") as tmp:
            exe = Path(tmp) / "layout"
            for mode, flags in (
                ("optimized", ["-O2"]),
                ("ASan+UBSan", ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                                "-fno-omit-frame-pointer", "-no-pie"]),
            ):
                with self.subTest(mode=mode):
                    subprocess.run(["g++", *FLAGS, "-DB70_SHARED_HOST_ONLY", *flags, SOURCE, "-o", exe],
                                   cwd=tmp, check=True)
                    subprocess.run([exe], cwd=tmp, check=True)

    def test_syntax(self):
        if not Path(ICPX).is_file():
            self.skipTest("SKIPPED bmg-g31 and Xe-LPG syntax checks (icpx unavailable)")
        with tempfile.TemporaryDirectory(prefix="dense-tp-syntax-") as tmp:
            # Xe-LPG compiles out the DPAS and split-scratch paths. Limit the existing
            # unused-parameter exception to their headers, leaving DenseGraph strict.
            warnings = Path(tmp) / "xe-lpg.txt"
            warnings.write_text("[unused-parameter]\nsrc:*/dpas/xe2_gemv.hpp\nsrc:*/norm_hc/xe2_ops.hpp\n")
            for target, flags in (
                ("bmg-g31", ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument",
                             "-Xs", "-device bmg-g31"]),
                ("Xe-LPG", ["-fsycl-targets=spir64", "-DB70_XE_LPG=1",
                            f"--warning-suppression-mappings={warnings}"]),
            ):
                with self.subTest(target=target):
                    subprocess.run([ICPX, *FLAGS, *include_flags(), "-fsyntax-only", "-fsycl", *flags,
                                    MODELS / "other_models_tu.cpp"], cwd=tmp, check=True,
                                   env=dict(os.environ, TMPDIR=tmp))
                    print(f"{target} other_models_tu.cpp syntax PASS", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
