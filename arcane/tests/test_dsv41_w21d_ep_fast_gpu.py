#!/usr/bin/env python3
"""Wave-21D Track C. CPU and ASan/UBSan by default, --syntax for all SYCL
targets, --gpu for the additional BMG audit, single-card parity and ABBA.
"""
import itertools
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GPU = "--gpu" in sys.argv
SYNTAX = GPU or "--syntax" in sys.argv
for flag in ("--gpu", "--syntax"):
    if flag in sys.argv:
        sys.argv.remove(flag)

COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["icpx", *COMMON, "-fsycl", "-O2", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
FAULTS = re.compile(r"Fault response|CAT error|engine reset|coredump", re.I)


def kernel_journal(*args):
    result = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                            text=True, capture_output=True, timeout=60)
    if result.returncode or result.stderr.strip():
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise AssertionError(f"could not verify kernel journal: {detail}")
    return result.stdout


class Wave21DEpFast(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21d-ep-")
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=tmp.name)
        self.exe = self.directory / "w21d"

    def run_out(self, *args):
        run = subprocess.run(args, cwd=self.directory, env=self.env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def check_cpu(self, *flags):
        self.run_out("g++", *COMMON, "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off", *flags, SOURCE, "-o", self.exe)
        self.assertIn("CPU routes=60 dispatch=PASS export_fence=PASS pointer_checks=PASS failures=0",
                      self.run_out(self.exe))

    def test_cpu(self):
        self.check_cpu("-O2")

    def test_sanitizers(self):
        # LeakSanitizer's separate thread scan requires ptrace in restricted runners.
        self.env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
        self.check_cpu("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                       "-fno-omit-frame-pointer")

    @unittest.skipUnless(SYNTAX, "SKIPPED oneAPI syntax (use --syntax or --gpu)")
    def test_device_syntax(self):
        for target in ("intel_gpu_bmg_g31", "spir64", "intel_gpu_lnl_m"):
            flags = ["-DB70_XE_LPG=1"] if target == "intel_gpu_lnl_m" else []
            self.run_out(*SYCL, f"-fsycl-targets={target}", *flags, "-DW21D_CHECK_EXCHANGE",
                         "-fsyntax-only", SOURCE)
            print(f"SYNTAX_OK {target}", flush=True)

    def audit(self):
        self.assertTrue(AUDIT.is_file(), f"Missing audit_zeinfo.py at {AUDIT}")
        name = "EpDirectCombinePtrKernel"
        out = self.run_out(sys.executable, "-I", AUDIT, self.exe, name)
        self.assertIn("bad_spills=0", out)
        rows = [line for line in out.splitlines() if "[zebin " in line and name in line]
        full_rows = [row for row in rows if "grf=None" not in row]
        self.assertEqual(len(full_rows), 8)  # wire x shexp x vector width
        for row in full_rows:
            self.assertTrue(row.endswith("grf=128 simd=16 spill=0 priv=0 scratch=0"), row)
        for row in rows:
            self.assertIn("spill=0 priv=0 scratch=0", row)

    @unittest.skipUnless(GPU, "SKIPPED BMG audit and device execution (use --gpu)")
    def test_gpu(self):
        self.env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:5")
        self.env.setdefault("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "1")
        self.run_out(*SYCL, "-fsycl-targets=intel_gpu_bmg_g31", SOURCE, "-o", self.exe)
        self.audit()
        cursors = re.findall(r"^-- cursor: (\S+)$", kernel_journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected one kernel journal cursor before the GPU test")
        try:
            out = self.run_out(self.exe)
        finally:
            lines = kernel_journal("--after-cursor", cursors[0]).splitlines()
            faults = [line for line in lines if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        rows = re.findall(r"^PARITY M=(\d+) half=(\d) skew=(\d) offset=(\d) shexp=(\d) memcmp=0$", out, re.M)
        expected = itertools.product((1, 6, 64, 128, 256, 257, 512), *(range(2) for _ in range(4)))
        self.assertCountEqual([tuple(map(int, row)) for row in rows], expected)
        timings = re.findall(r"^ABBA M=(\d+) half=(\d) scalar_us=([\d.]+) vec4_us=([\d.]+) speedup=([\d.]+)x$",
                             out, re.M)
        self.assertCountEqual([(int(m), int(h)) for m, h, *_ in timings], itertools.product((256, 512), range(2)))
        for _, _, a, b, speedup in timings:
            self.assertGreater(min(float(a), float(b), float(speedup)), 0)
        print(f"GPU parity={len(rows)} failures=0 ABBA={len(timings)}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
