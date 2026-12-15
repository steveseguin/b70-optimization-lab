#!/usr/bin/env python3
"""Wave-20N Track B. Pass --gpu for the standalone Card 5 parity and ABBA gate."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
DEVICE = "level_zero:5"
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["icpx", *COMMON, "-fsycl", "-O2", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]


class Wave20NF32Gemm(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w20n-f32-")
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=tmp.name, ONEAPI_DEVICE_SELECTOR=DEVICE)
        self.exe = self.directory / "w20n"

    def compile_test(self, flags):
        subprocess.run([*flags, str(SOURCE), "-o", self.exe], cwd=self.directory, env=self.env, check=True, timeout=600)

    def check_cpu(self, flags):
        self.compile_test(["g++", *COMMON, "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off", *flags])
        out = subprocess.check_output([self.exe], cwd=self.directory, env=self.env, text=True, timeout=120)
        print(out, end="", flush=True)
        self.assertIn("CPU checks=88 failures=0", out)

    def test_cpu(self):
        self.check_cpu(["-O2"])

    def test_sanitizers(self):
        self.check_cpu(["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-fno-omit-frame-pointer"])

    def syntax(self, flags):
        # A real file lets both SYCL compiler passes read the entire TU.
        tu = self.directory / "include.cpp"
        tu.write_text('#include "xe2_dsv41_attn.hpp"\n')
        subprocess.run([*flags, "-fsyntax-only", tu], cwd=self.directory, env=self.env, check=True, timeout=120)

    def test_host_header(self):
        self.syntax(["g++", *COMMON, "-DB70_SHARED_HOST_ONLY"])

    @unittest.skipUnless(GPU, "SKIPPED oneAPI syntax (use --gpu)")
    def test_device_headers(self):
        self.syntax([*SYCL, "-fsycl-targets=intel_gpu_bmg_g31"])
        self.syntax([*SYCL, "-fsycl-targets=intel_gpu_lnl_m", "-DB70_XE_LPG=1"])

    def audit(self):
        if not AUDIT.is_file():
            print(f"SKIPPED .ze_info audit missing {AUDIT}", flush=True)
            return
        name = "MatmulF32EsimdExactKernel"
        out = subprocess.check_output([sys.executable, str(AUDIT), self.exe, name],
                                      cwd=self.directory, env=self.env, text=True, timeout=120)
        print(out, end="", flush=True)
        self.assertIn("bad_spills=0", out)
        rows = [line for line in out.splitlines() if name in line]
        self.assertEqual(len(rows), 5)
        for line in rows:
            self.assertTrue(line.endswith("grf=128 simd=1 spill=0 priv=0 scratch=0"), line)
        self.assertEqual(set(re.findall(name + r"ILi(\d+)ELi(\d+)ELi(\d+)E", out)),
                         {("1", "1", "0"), ("2", "1", "0"), ("2", "1", "2"),
                          ("2", "2", "4"), ("4", "4", "4")})

    @unittest.skipUnless(GPU, "SKIPPED Card 5 (use --gpu)")
    def test_gpu(self):
        self.compile_test([*SYCL, "-fsycl-targets=intel_gpu_bmg_g31"])
        self.audit()
        run = subprocess.run([self.exe], cwd=self.directory, env=self.env, text=True, stdout=subprocess.PIPE, timeout=600)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        self.assertIn("GPU parity=330 failures=0", run.stdout)
        self.assertEqual(len(re.findall(r"^ABBA .* PASS$", run.stdout, re.MULTILINE)), 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
