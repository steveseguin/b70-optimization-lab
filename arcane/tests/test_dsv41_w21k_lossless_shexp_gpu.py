#!/usr/bin/env python3
"""Wave-21K Track C (Z159). Default to CPU, sanitizers and both SYCL syntax checks.

--gpu adds Card 5 bitwise parity, 40-layer cold-DRAM ABBA, JIT .ze_info and
the kernel journal check. Equal layer counts per M make the weighted speedup
the ratio of total elapsed times over M=1..6.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
if __package__:
    from .arcane_include import include_flags
else:
    from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")

ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = [ICPX, *COMMON, "-O2", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
KERNEL = "Dsv41LosslessDualShexpKernel"
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


class Wave21KLosslessShexp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21k-shexp-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "shexp"
        self.env = dict(os.environ, TMPDIR=tmp.name)

    def run_out(self, *cmd, timeout=600):
        run = subprocess.run(cmd, cwd=self.root, env=self.env, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=timeout)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def cpu(self, *flags):
        self.run_out("g++", *COMMON, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                     *flags, SOURCE, "-o", self.exe)
        self.assertIn("CPU validation=PASS lane_floats=6912 memcmp=0 failures=0", self.run_out(self.exe))

    def test_cpu(self):
        self.cpu("-O2")

    def test_cpu_sanitizers(self):
        self.cpu("-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                 "-fno-omit-frame-pointer", "-no-pie")

    def test_syntax_bmg(self):
        self.run_out(*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_bmg_g31", SOURCE)

    def test_syntax_xe_lpg(self):
        self.run_out(*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_mtl_u", "-DB70_XE_LPG=1",
                     "-Wno-unused-parameter", SOURCE)

    def audit(self, cache):
        # The auditor treats an ELF at offset zero as the host executable.
        padded = self.root / "shexp-zebins.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                blob = path.read_bytes()
                if b".ze_info" in blob and KERNEL.encode() in blob:
                    dst.write(bytes(64))
                    dst.write(blob)
        self.assertGreater(padded.stat().st_size, 0, "missing candidate JIT zebins")
        out = self.run_out(sys.executable, "-I", AUDIT.resolve(), padded, KERNEL)
        self.assertRegex(out, r"\bbad_spills=0\b")
        found = set()
        for row in out.splitlines():
            if "[zebin " not in row or KERNEL not in row:
                continue
            self.assertTrue(row.endswith("spill=0 priv=0 scratch=0"), row)
            if "grf=None simd=None" in row:  # symbol metadata without execution_env
                continue
            self.assertIn("grf=128 simd=16 ", row)
            match = re.search(KERNEL + r"ILi([1-8])E", row)
            self.assertIsNotNone(match, row)
            found.add(int(match[1]))
        self.assertEqual(found, set(range(1, 9)))
        print("JIT .ze_info M=1..8 grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0", flush=True)

    def check_abba(self, out):
        rows = re.findall(r"^ABBA M=(\d+) slots=40 passes=(\d+) A1_ns=(\d+) B1_ns=(\d+) "
                          r"B2_ns=(\d+) A2_ns=(\d+) memcmp=0$", out, re.M)
        self.assertCountEqual([int(row[0]) for row in rows], range(1, 7))
        base_ns = fast_ns = calls = 0
        regressions = []
        for row in rows:
            m, passes, a1, b1, b2, a2 = map(int, row)
            self.assertGreater(min(passes, a1, b1, b2, a2), 0)
            a, b, n = a1 + a2, b1 + b2, 2 * 40 * passes
            print(f"M={m} baseline -> fast {a / n / 1000:.3f} -> {b / n / 1000:.3f} us ({a / b:.4f}x)")
            base_ns += a
            fast_ns += b
            calls += n
            if a < b:
                regressions.append(m)
        print(f"WEIGHTED M=1..6 baseline -> fast {base_ns / calls / 1000:.3f} -> "
              f"{fast_ns / calls / 1000:.3f} us ({base_ns / fast_ns:.4f}x)", flush=True)
        # Apply both gates to unrounded elapsed times.
        self.assertEqual(regressions, [], "per-M speedup below 1.00x")
        self.assertGreaterEqual(100 * base_ns, 112 * fast_ns, "weighted speedup below 1.12x")

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, cold ABBA, JIT audit and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        cache = self.root / "cache"
        compiler = Path(ICPX).resolve().parents[1]
        libs = [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
        if self.env.get("LD_LIBRARY_PATH"):
            libs.append(self.env["LD_LIBRARY_PATH"])
        self.env.pop("ZE_AFFINITY_MASK", None)
        self.env.update(ONEAPI_DEVICE_SELECTOR="level_zero:5", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                        B70_XMX_PREFILL="1", B70_VERIFY_CHUNK="8", B70_PROF="0",
                        SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                        SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
        self.run_out(*SYCL, "-fsycl-targets=spir64", SOURCE, "-ldl", "-o", self.exe)
        cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected kernel journal cursor")
        try:
            out = self.run_out(self.exe, "--gpu", timeout=240)
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        self.assertIn("Card 5 PCI 0000:e3:00.0", out)
        self.assertIn("GPU 0-ULP failures=0", out)
        rows = re.findall(r"^PARITY M=(\d+) pattern=(\d+) floats=(\d+) memcmp=0 failures=0$", out, re.M)
        self.assertCountEqual([tuple(map(int, row)) for row in rows],
                              [(m, p, m * 2304) for m in range(1, 9) for p in range(6)])
        self.audit(cache)
        self.check_abba(out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
