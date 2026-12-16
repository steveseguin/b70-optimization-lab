#!/usr/bin/env python3
"""Wave-21L Track B (Z160). CPU/sanitizer/syntax gates by default.

--gpu adds Card 5 bitwise parity, independent 40-layer cold-DRAM ABBA for all
candidate row counts, JIT .ze_info auditing, and a cursor-based journal check.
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
KERNELS = ("Dsv41LosslessDualQkvKernel", "Dsv41LosslessQ5KMultiRowKernel")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


class Wave21LLosslessQ5K(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21l-q5k-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "q5k"
        self.env = dict(os.environ, TMPDIR=tmp.name)

    def run_out(self, *cmd, timeout=240):
        run = subprocess.run(cmd, cwd=self.root, env=self.env, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=timeout)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def cpu(self, *flags):
        self.run_out("g++", *COMMON, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                     *flags, SOURCE, "-o", self.exe)
        self.assertIn("CPU validation=PASS lane_floats=59904 memcmp=0 failures=0", self.run_out(self.exe))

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
        padded = self.root / "q5k-zebins.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                blob = path.read_bytes()
                if b".ze_info" in blob and any(k.encode() in blob for k in KERNELS):
                    dst.write(bytes(64))
                    dst.write(blob)
        self.assertGreater(padded.stat().st_size, 0, "missing candidate JIT zebins")
        for kernel in KERNELS:
            out = self.run_out(sys.executable, "-I", AUDIT.resolve(), padded, kernel)
            self.assertRegex(out, r"\bbad_spills=0\b")
            found = set()
            for row in out.splitlines():
                if "[zebin " not in row or kernel not in row:
                    continue
                self.assertTrue(row.endswith("spill=0 priv=0 scratch=0"), row)
                if "grf=None simd=None" in row:
                    continue
                self.assertIn("grf=128 simd=16 ", row)
                match = re.search(kernel + r"ILi([1-8])ELi([124])E", row)
                self.assertIsNotNone(match, row)
                found.add((int(match[1]), int(match[2])))
            expected = {(m, r) for m in range(1, 9) for r in ((1, 2) if "Dual" in kernel else (2,))}
            if "Multi" in kernel:
                expected |= {(m, 4) for m in range(1, 7)}
            self.assertEqual(found, expected)
        print("JIT .ze_info grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0", flush=True)

    def check_abba(self, out):
        rows = re.findall(r"^ABBA family=(dual_qkv|wq_b|wo_b|sh_down) R=(\d+) M=(\d+) slots=40 passes=(\d+) "
                          r"A1_ns=(\d+) B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+) memcmp=0$", out, re.M)
        by_family = {}
        for family, r, m, passes, a1, b1, b2, a2 in rows:
            r, m, passes, a1, b1, b2, a2 = map(int, (r, m, passes, a1, b1, b2, a2))
            self.assertGreater(min(passes, a1, b1, b2, a2), 0)
            by_family.setdefault(family, {})[(m, r)] = (a1 + a2, b1 + b2, 2 * 40 * passes)
        self.assertCountEqual(by_family, ("dual_qkv", "wq_b", "wo_b", "sh_down"))
        for family, values in by_family.items():
            expected_rs = (1, 2) if family == "dual_qkv" else (2, 4)
            self.assertCountEqual(values, [(m, r) for m in range(1, 7) for r in expected_rs])
            chosen = {}
            for m in range(1, 7):
                # Gate exactly the launcher's default dispatch, never best-of-R.
                r = 1 if family == "dual_qkv" else (4 if family == "sh_down" and m == 1 else 2)
                a, b, n = values[(m, r)]
                chosen[m] = (a, b, n)
                print(f"{family} M={m} default_R={r} baseline -> fast {a / n / 1000:.3f} -> "
                      f"{b / n / 1000:.3f} us ({a / b:.4f}x)")
            def weighted(scope):
                a = sum(chosen[m][0] for m in scope)
                b = sum(chosen[m][1] for m in scope)
                n = sum(chosen[m][2] for m in scope)
                return a / b, a / n / 1000, b / n / 1000
            full = weighted(range(1, 7))
            high = weighted(range(4, 7))
            full_ok = all(chosen[m][0] >= chosen[m][1] for m in range(1, 7)) and full[0] >= 1.12
            print(f"{family} WEIGHTED M=1..6 {full[1]:.3f} -> {full[2]:.3f} us ({full[0]:.4f}x); "
                  f"M=4..6 ({high[0]:.4f}x)")
            self.assertTrue(full_ok, f"{family} default dispatch requires every M>=1.00x and weighted >=1.12x")
            print(f"{family} GO scope=M=1..6", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, cold ABBA, JIT audit and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        cache = self.root / "cache"
        compiler = Path(ICPX).resolve().parents[1]
        alt = "/mnt/fast-ai/neo-26.44/root/usr/lib/x86_64-linux-gnu"
        libs = [alt, "/mnt/fast-ai/neo-26.44/root/usr/local/lib", str(compiler / "lib"),
                str(compiler.parents[1] / "umf/latest/lib")]
        if self.env.get("LD_LIBRARY_PATH"):
            libs.append(self.env["LD_LIBRARY_PATH"])
        self.env.pop("ZE_AFFINITY_MASK", None)
        self.env.update(ONEAPI_DEVICE_SELECTOR="level_zero:5", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                        ZE_ENABLE_ALT_DRIVERS=f"{alt}/libze_intel_gpu.so.1",
                        B70_XMX_PREFILL="1", B70_VERIFY_CHUNK="8", B70_PROF="0",
                        SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                        SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
        self.run_out(*SYCL, "-fsycl-targets=spir64", SOURCE, "-ldl", "-o", self.exe)
        cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected kernel journal cursor")
        try:
            out = self.run_out(self.exe, "--gpu")
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        self.assertIn("Card 5 PCI 0000:e3:00.0", out)
        self.assertIn("GPU 0-ULP failures=0", out)
        rows = re.findall(r"^PARITY family=(dual_qkv|wq_b|wo_b|sh_down) M=(\d+) pattern=(\d+) R=(\d+) "
                          r"floats=(\d+) memcmp=0 failures=0$", out, re.M)
        expected = []
        for family in ("dual_qkv", "wq_b", "wo_b", "sh_down"):
            for m in range(1, 9):
                for p in range(6):
                    for r in ((1, 2) if family == "dual_qkv" else ((2,) if m > 6 else (2, 4))):
                        n = m * (1792 if family == "dual_qkv" else
                                 32768 if family == "wq_b" else 5120)
                        expected.append((family, m, p, r, n))
        self.assertCountEqual([tuple([row[0], *map(int, row[1:])]) for row in rows], expected)
        self.audit(cache)
        self.check_abba(out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
