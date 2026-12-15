#!/usr/bin/env python3
"""Wave-21B/C Track C. CPU by default. With oneAPI loaded, --syntax checks all
three targets and --gpu adds the BMG audit, device parity and ABBA benchmark.
"""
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
PRODUCTION = {(512, 384, 5120), (512, 4096, 1280), (512, 512, 5120), (512, 216, 5120)}
TAILS = {(257, 380, 1280), (33, 70, 5120)}
SLM = PRODUCTION | TAILS | {(256, 216, 5120), (257, 216, 5120), (512, 4096, 1536),
                            (256, 128, 512), (32, 64, 32)}
V1_ONLY = {(512, 32, 5120), (16, 216, 64), (31, 17, 128), (64, 32, 256),
           (16, 16, 32), (17, 31, 96), (32, 63, 32), (31, 64, 32)}
FALLBACKS = {(15, 216, 64), (31, 15, 128), (16, 17, 65), (33, 70, 63)}


def kernel_journal(*args):
    result = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                            text=True, capture_output=True, timeout=60)
    if result.returncode or result.stderr.strip():
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise AssertionError(f"could not verify kernel journal: {detail}")
    return result.stdout


def kernel_journal_cursor():
    cursors = re.findall(r"^-- cursor: ([^\s]+)$", kernel_journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("expected one kernel journal cursor before the GPU test")
    return cursors[0]


class Wave21BF32Dpas(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21b-f32-")
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=tmp.name)
        self.exe = self.directory / "w21b"

    def run_out(self, *args):
        run = subprocess.run(args, cwd=self.directory, env=self.env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def check_cpu(self, *flags):
        self.run_out("g++", *COMMON, "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off", *flags, SOURCE, "-o", self.exe)
        out = self.run_out(self.exe)
        checks = 17 + 4 * 7 * len(SLM | V1_ONLY | FALLBACKS)
        self.assertIn(f"CPU checks={checks} failures=0", out)
        self.assertIn("CPU BF16 products=16384", out)

    def test_cpu(self):
        self.check_cpu("-O2")

    def test_cpu_lpg(self):
        self.check_cpu("-O2", "-DB70_XE_LPG=1")

    def test_sanitizers(self):
        self.check_cpu("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                       "-fno-omit-frame-pointer")

    @unittest.skipUnless(SYNTAX, "SKIPPED oneAPI syntax (use --syntax or --gpu)")
    def test_device_syntax(self):
        for target in ("intel_gpu_bmg_g31", "spir64", "intel_gpu_lnl_m"):
            flags = ["-DB70_XE_LPG=1"] if target == "intel_gpu_lnl_m" else []
            self.run_out(*SYCL, f"-fsycl-targets={target}", *flags, "-fsyntax-only", SOURCE)
            print(f"SYNTAX_OK {target}", flush=True)

    def audit(self):
        self.assertTrue(AUDIT.is_file(), f"Missing audit_zeinfo.py at {AUDIT}")
        expected = ("MatmulF32DpasBalancedKernel", "MatmulF32DpasSlmBalancedKernel")
        for name in expected:
            out = self.run_out(sys.executable, "-I", AUDIT, self.exe, name)
            self.assertIn("bad_spills=0", out)
            rows = [line for line in out.splitlines() if "[zebin " in line and name in line]
            self.assertEqual(len(rows), 1, name)
            self.assertTrue(rows[0].endswith("grf=128 simd=1 spill=0 priv=0 scratch=0"), rows[0])

    @unittest.skipUnless(GPU, "SKIPPED BMG audit and device execution (use --gpu)")
    def test_gpu(self):
        self.env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:4")
        self.run_out(*SYCL, "-fsycl-targets=intel_gpu_bmg_g31", SOURCE, "-o", self.exe)
        self.audit()
        cursor = kernel_journal_cursor()
        try:
            out = self.run_out(self.exe)
        finally:
            lines = kernel_journal("--after-cursor", cursor).splitlines()
            faults = [line for line in lines if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        expected = [(m, n, k, bias, offset, path, int(path == "fallback"))
                    for path, shapes in (("v1", SLM | V1_ONLY), ("v2", SLM), ("fallback", FALLBACKS))
                    for m, n, k in shapes for bias in (0, 1)
                    for offset in ((0, 1) if (m, n, k) in TAILS else (0,))]
        cases = len(expected)
        self.assertIn(f"GPU parity={cases} failures=0 det_repeats={2 * cases}\n", out)
        rows = re.findall(r"^PARITY M=(\d+) N=(\d+) K=(\d+) bias=(\d) offset=(\d) path=(\w+) fallback=(\d) "
                          r"disabled_ulp=0 l2_rel_err=(\S+) max_rms_rel_err=(\S+) cos=(\S+)$", out, re.M)
        self.assertCountEqual([(*map(int, row[:5]), row[5], int(row[6])) for row in rows], expected)
        for *_, l2_rel, rms_rel, cosine in rows:
            self.assertLessEqual(float(l2_rel), 2e-5)
            self.assertLessEqual(float(rms_rel), 2e-4)
            self.assertGreaterEqual(float(cosine), 0.9999999)
        routers = re.findall(r"^ROUTER M=(\d+) N=(\d+) bias=(\d) path=(\w+) top6_matches=(\d+)/(\d+) rate=(\S+)$",
                             out, re.M)
        self.assertCountEqual([(*map(int, row[:3]), row[3]) for row in routers],
                              [(m, n, bias, path) for m, n, k, bias, _, path, _ in expected
                               if n in (216, 384) and k == 5120])
        for m, _, _, _, hits, total, rate in routers:
            self.assertEqual(m, total)
            self.assertEqual(hits, total)
            self.assertAlmostEqual(float(rate), 1.0)
        timings = re.findall(r"^ABBA M=(\d+) N=(\d+) K=(\d+) (\w+)_us=([\d.]+) (\w+)_us=([\d.]+) "
                             r"speedup=([\d.]+)x$", out, re.M)
        legacy = {(512, 216, 5120): 1.8, (512, 4096, 1536): 2.5, (512, 512, 5120): 2.5}
        pairs = [(s, "esimd_exact", "v1") for s in legacy]
        pairs += [(s, base, "v2_slm") for s in PRODUCTION for base in ("v1", "esimd_exact")]
        self.assertCountEqual([(tuple(map(int, r[:3])), r[3], r[5]) for r in timings], pairs)
        for m, n, k, _, a, candidate, b, speedup in timings:
            self.assertGreater(min(float(a), float(b), float(speedup)), 0)
            if candidate == "v1":
                self.assertGreaterEqual(float(speedup), legacy[int(m), int(n), int(k)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
