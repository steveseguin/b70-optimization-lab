#!/usr/bin/env python3
"""Wave-21L Track A (Z160): multi-query (QM = 8 / 16) MLA DPAS prefill vs H32_SPLIT_SLM.

Host checks always run (validation helpers under ASan/UBSan). --gpu runs on Card 4 only
(level_zero:4): Xe2 (intel_gpu_bmg_g31) and Xe-LPG (intel_gpu_mtl_u, -DB70_XE_LPG=1)
-fsyntax-only -Werror, the spir64 JIT accuracy gate against H32_SPLIT_SLM with the fused
PACK_HF_SX output (min_cos >= 0.99999, max_abs <= 5e-3, 2/2 repeat memcmp, ring memcmp),
.ze_info audit (grf=128 simd=1 spill=0 priv=0 scratch=0) and a kernel-journal fault check
from a pre-run cursor. --gpu also runs the cold 40-slot ABBA (M=512, pos 7680, k_sel 512
and 0) unless --no-bench; every GPU process runs under timeout 180.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
INCLUDE = ARCANE / "include"
COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
          f"-I{INCLUDE / 'kernels/attention'}", f"-I{INCLUDE}"]
SYCL = ["icpx", *COMMON, "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
ONEAPI = ["bash", "-c", 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; exec "$@"', "w21l"]
NEO = "/mnt/fast-ai/neo-26.44/root/usr"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
FILTER = "QTile|GroupedMlaDpasKernel|StageWindow|UpdateRing"
EXPECTED = {"StageWindowEsimdKernel", "UpdateRingEsimdKernel",
            "GroupedMlaDpasKernelILi4ELb0ELb1ELb1ELb1EE",
            "Dsv41MlaQTilePrefillKernelILi8ELb1EE", "Dsv41MlaQTilePrefillKernelILi8ELb0EE",
            "Dsv41MlaQTilePrefillKernelILi16ELb1EE"}
ARMS = ("QM8_GATHER", "QM8_BLOCK", "QM16_GATHER")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|coredump", re.I)
DEVICE = "level_zero:4"
GPU = "--gpu" in sys.argv
BENCH = GPU and "--no-bench" not in sys.argv
for flag in ("--gpu", "--no-bench"):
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


class Wave21LMlaQTile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21l-mla-qtile-", dir=os.environ.get("TMPDIR"))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        lib = f"{NEO}/lib/x86_64-linux-gnu:{NEO}/local/lib"
        self.env = dict(os.environ, TMPDIR=tmp.name, ONEAPI_DEVICE_SELECTOR=DEVICE, ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                        ZE_ENABLE_ALT_DRIVERS=f"{NEO}/lib/x86_64-linux-gnu/libze_intel_gpu.so.1",
                        LD_LIBRARY_PATH=lib + (":" + os.environ["LD_LIBRARY_PATH"]
                                               if os.environ.get("LD_LIBRARY_PATH") else ""))

    def run_out(self, *args, timeout=600):
        r = subprocess.run([str(a) for a in args], cwd=self.root, env=self.env, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        print(r.stdout, end="", flush=True)
        r.check_returncode()
        return r.stdout

    def test_cpu(self):
        exe = self.root / "cpu"
        self.run_out("g++", *COMMON, "-O1", "-fsanitize=address,undefined", "-DB70_SHARED_HOST_ONLY", SOURCE,
                     "-o", exe)
        self.assertIn("CPU PASS w21l qtile", self.run_out(exe))

    def test_syntax(self):
        if not GPU:
            self.skipTest("SKIPPED Xe2/Xe-LPG syntax checks (use --gpu)")
        self.run_out(*ONEAPI, *SYCL, "-fsycl-targets=intel_gpu_bmg_g31", "-fsyntax-only", SOURCE)
        print("XE2_SYNTAX_OK", flush=True)
        self.run_out(*ONEAPI, *SYCL, "-fsycl-targets=intel_gpu_mtl_u", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE)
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

    @unittest.skipUnless(GPU, "SKIPPED Card 4 JIT gate (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"Missing audit_zeinfo.py at {AUDIT}")
        cursor = kernel_journal_cursor()
        cache = self.root / "cache"
        self.env.update(SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        jit = self.root / "JIT"
        self.run_out(*ONEAPI, *SYCL, "-fsycl-targets=spir64", SOURCE, "-o", jit)
        out = self.run_out("timeout", "180", jit, timeout=200)
        self.assertIn(DEVICE, out)
        self.assertIn("GPU PASS w21l", out)
        gates = {m[0]: m for m in re.findall(
            r"^GATE (\w+) cases=(\d+) min_cos=([\d.]+) max_abs=([\d.e+-]+) min_cos_sx=([\d.]+) "
            r"max_abs_sx=([\d.e+-]+) nonfinite=(\d+) det_repeats=(\d+) ring_exact=(\d+) exact_cases=(\d+) "
            r"hf_mismatch=(\d+)/(\d+) pass=(\d)", out, re.M)}
        self.assertEqual(set(gates), set(ARMS))
        for arm, g in gates.items():
            cases = int(g[1])
            self.assertEqual(cases, 24, arm)
            self.assertGreaterEqual(float(g[2]), 0.99999, arm)
            self.assertLessEqual(float(g[3]), 5e-3, arm)
            self.assertGreaterEqual(float(g[4]), 0.99999, arm)
            self.assertEqual(int(g[6]), 0, arm)
            self.assertEqual(int(g[7]), 2 * cases, arm)
            self.assertEqual(int(g[8]), cases, arm)
            self.assertEqual(g[12], "1", arm)
            print(f"ARM {arm} exact_cases={g[9]}/{cases} hf_mismatch={g[10]}/{g[11]}", flush=True)
        if BENCH:
            bench = self.run_out("timeout", "180", jit, "nogate", "bench", timeout=200)
            rows = re.findall(r"^CANDIDATE (\w+) k512=([\d.]+)x k0=([\d.]+)x weighted=([\d.]+)x GO=(\d)$", bench, re.M)
            self.assertEqual({r[0] for r in rows}, set(ARMS))
            for arm, k512, k0, w, go in rows:
                print(f"BAR {arm} weighted>=1.12 and k512,k0>=1.00: k512={k512}x k0={k0}x weighted={w}x GO={go}",
                      flush=True)
        # audit_zeinfo.py skips an ELF at offset zero as the host executable.
        padded = self.root / "JIT.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                data = path.read_bytes()
                if b".ze_info" in data:
                    dst.write(bytes(64))
                    dst.write(data)
        self.audit(padded)
        faults = [line for line in kernel_journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
        for line in faults:
            print("FAULT:", line, flush=True)
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(len(faults), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
