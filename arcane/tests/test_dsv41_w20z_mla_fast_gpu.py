#!/usr/bin/env python3
"""Wave-20Z Track A fast balanced MLA DPAS variants 11..14.

Host checks always run (w20z dispatch + the legacy Wave-20O CPU test). --gpu runs
on Card 4 only (level_zero:4): Xe2 and Xe-LPG syntax checks, BMG AOT and spir64
JIT gates (accuracy vs FP32, legacy 0-ULP, determinism, fused-pack memcmp),
.ze_info audit (grf=128 simd=1 spill=0) and a kernel-journal fault count.
--bench adds the Card 4 ABBA to the AOT run.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
LEGACY = SOURCE.with_name("test_dsv41_w20o_mla_dpas_gpu.cpp")
ARCANE = SOURCE.parents[1]
INCLUDE = ARCANE / "include"
PREFILL = ARCANE / "src" / "models" / "deepseek41_prefill_fast.hpp"
COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
          f"-I{INCLUDE / 'kernels/attention'}", f"-I{INCLUDE}"]
SYCL = ["icpx", *COMMON, "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
ONEAPI = ["bash", "-c", 'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 && exec "$@"', "w20z"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
FILTER = "GroupedMlaDpasKernel|StageWindow|UpdateRing"
# Every GroupedMlaDpasKernel<H, SHARE, Q2, P2, PACK> the dispatcher instantiates.
EXPECTED = {"StageWindowEsimdKernel", "UpdateRingEsimdKernel"} | {
    f"GroupedMlaDpasKernelILi{h}ELb{s}ELb{q}ELb{p}ELb{k}EE"
    for h, s, q, p, k in [(2, 1, 1, 1, 0), (2, 1, 1, 0, 0), (4, 1, 1, 1, 0), (4, 0, 1, 1, 0), (4, 0, 1, 1, 1),
                          (8, 1, 1, 1, 0), (4, 1, 1, 0, 0), (8, 1, 1, 0, 0),
                          (4, 0, 1, 0, 0), (4, 0, 1, 0, 1), (4, 0, 0, 0, 0), (4, 0, 0, 0, 1),
                          (8, 1, 0, 0, 0), (8, 1, 0, 0, 1)]}
FAULTS = re.compile(r"Fault response|CAT error|engine reset|coredump", re.I)
DEVICE = "level_zero:4"
VARIANTS = ("H32_SPLIT_SLM", "H32_SPLIT_Q2P1", "H32_SPLIT_Q1P1", "H64_SHARED_Q1P1", "AUTO_FAST_V2")
# Variants AUTO_FAST_V2 may resolve to must clear the accuracy gate.
MUST_PASS = ("H32_SPLIT_SLM", "H32_SPLIT_Q2P1", "AUTO_FAST_V2")
GPU = "--gpu" in sys.argv
BENCH = "--bench" in sys.argv
for flag in ("--gpu", "--bench"):
    if flag in sys.argv:
        sys.argv.remove(flag)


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


def new_kernel_faults(cursor):
    out = kernel_journal("--after-cursor", cursor)
    return [line for line in out.splitlines() if FAULTS.search(line)]


def pack_kernel_text(text):
    start = text.index("template<bool SWIGLU>\nstruct PackF16SumKernel {")
    return text[start:text.index("\n};\n", start) + 4]


class Wave20ZMla(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w20z-mla-", dir=os.environ.get("TMPDIR"))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=tmp.name, ONEAPI_DEVICE_SELECTOR=DEVICE)

    def run_out(self, *args):
        r = subprocess.run([str(a) for a in args], cwd=self.root, env=self.env, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=2400)
        print(r.stdout, end="", flush=True)
        r.check_returncode()
        return r.stdout

    def test_cpu(self):
        for src, marker in ((SOURCE, "CPU PASS w20z dispatch"), (LEGACY, "CPU PASS dispatch")):
            exe = self.root / src.stem
            self.run_out("g++", *COMMON, "-O1", "-fsanitize=address,undefined", "-DB70_SHARED_HOST_ONLY", src,
                         "-o", exe)
            self.assertIn(marker, self.run_out(exe))

    def test_pack_mirror_is_verbatim(self):
        self.assertEqual(pack_kernel_text(SOURCE.read_text()), pack_kernel_text(PREFILL.read_text()))

    def test_syntax(self):
        if not GPU:
            self.skipTest("SKIPPED Xe2/Xe-LPG syntax checks (use --gpu)")
        self.run_out(*ONEAPI, *SYCL, "-fsycl-targets=spir64", "-fsyntax-only", SOURCE)
        print("XE2_SYNTAX_OK", flush=True)
        self.run_out(*ONEAPI, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE)
        print("XELPG_SYNTAX_OK", flush=True)

    def audit(self, binary):
        out = self.run_out(sys.executable, "-I", AUDIT, binary, FILTER)
        self.assertIn("bad_spills=0", out)
        rows = [line for line in out.splitlines() if "[zebin " in line]
        for row in rows:
            self.assertTrue(row.endswith("grf=128 simd=1 spill=0 priv=0 scratch=0"), row)
        for item in EXPECTED:
            self.assertTrue(any(item in row for row in rows), item)
        print(f"{binary.name} .ze_info kernels={len(rows)} grf=128 simd=1 spill=0", flush=True)

    def check_run(self, exe, bench):
        out = self.run_out(*ONEAPI, exe, *(["bench"] if bench else []))
        self.assertIn(DEVICE, out)
        self.assertRegex(out, r"GPU PASS w20z cases=45 ")
        gates = {m[0]: m for m in re.findall(
            r"^GATE (\w+) cases=(\d+) min_cos=([\d.]+) max_rel_rmse=([\d.e+-]+) min_row_cos=([\d.]+) "
            r"nonfinite=(\d+) det_repeats=(\d+) pack_exact=(\d+) pass=(\d)", out, re.M)}
        self.assertEqual(set(gates), set(VARIANTS))
        for v, g in gates.items():
            cases = int(g[1])
            self.assertEqual(int(g[5]), 0, v)              # no NaN/Inf
            self.assertEqual(int(g[6]), 2 * cases, v)      # deterministic repeats
            self.assertEqual(int(g[7]), cases, v)          # fused pack memcmp == 0
        for v in MUST_PASS:
            g = gates[v]
            self.assertGreaterEqual(float(g[2]), 0.99995, v)
            self.assertLessEqual(float(g[3]), 0.002, v)
            self.assertEqual(g[8], "1", v)
        if bench:
            rows = re.findall(r"^ABBA pos=(\d+) M=(\d+) B=(\w+) impl=(\w+) .* speedup=([\d.]+)x$", out, re.M)
            self.assertEqual(len(rows), 2 * 5 * 4)

    @unittest.skipUnless(GPU, "SKIPPED Card 4 AOT/JIT gates (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"Missing audit_zeinfo.py at {AUDIT}")
        cursor = kernel_journal_cursor()
        aot = self.root / "AOT"
        self.run_out(*ONEAPI, *SYCL, "-fsycl-targets=intel_gpu_bmg_g31", SOURCE, "-o", aot)
        self.audit(aot)
        self.check_run(aot, BENCH)

        cache = self.root / "cache"
        self.env.update(SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        jit = self.root / "JIT"
        self.run_out(*ONEAPI, *SYCL, "-fsycl-targets=spir64", SOURCE, "-o", jit)
        print("JIT", flush=True)
        self.check_run(jit, False)
        # audit_zeinfo.py skips an ELF at offset zero as the host executable.
        padded = self.root / "JIT.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                data = path.read_bytes()
                if b".ze_info" in data:
                    dst.write(bytes(64))
                    dst.write(data)
        self.audit(padded)
        faults = new_kernel_faults(cursor)
        for line in faults:
            print("FAULT:", line, flush=True)
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(len(faults), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
