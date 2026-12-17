#!/usr/bin/env python3
"""Wave-21R Track B Q6_K host gates and physical Card-5 fail-closed GPU gate."""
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
KERNELS = ("Dsv41LosslessQ6kDualQkvKernel", "Dsv41LosslessQ6kMultiRowKernel",
           "Dsv41LosslessQ6kWoA1LaunchKernel")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


class Wave21RLosslessQ6K(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21r-q6k-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "q6k"
        self.env = dict(os.environ, TMPDIR=tmp.name, B70_DSV41_LOSSLESS_Q6K_DEC_W22J="0")

    def run_out(self, *cmd, timeout=300):
        run = subprocess.run(cmd, cwd=self.root, env=self.env, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=timeout)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def cpu(self, *flags):
        self.run_out("g++", *COMMON, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                     *flags, SOURCE, "-o", self.exe)
        out = self.run_out(self.exe)
        self.assertRegex(out, r"CPU validation=PASS lane_floats=82944 memcmp=0 failures=0")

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
        padded = self.root / "q6k-zebins.bin"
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
                if "WoA" in kernel:
                    match = re.search(kernel + r"ILi([1-8])EE", row)
                    self.assertIsNotNone(match, row)
                    found.add(int(match[1]))
                else:
                    match = re.search(kernel + r"ILi([1-8])ELi([124])E", row)
                    self.assertIsNotNone(match, row)
                    found.add((int(match[1]), int(match[2])))
            if "WoA" in kernel:
                expected = set(range(1, 9))
            elif "Dual" in kernel:
                expected = {(m, r) for m in range(1, 9) for r in (1, 2)}
            else:
                expected = {(m, r) for m in range(1, 9) for r in (2, 4)}
            self.assertEqual(found, expected)
        print("JIT .ze_info Dsv41LosslessQ6k* grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0",
              flush=True)

    @staticmethod
    def parse_run(out):
        configs = {}
        for family, m, r in re.findall(r"^CONFIG family=(dual_qkv|wq_b|wo_b) M=(\d+) R=(\d+)$", out, re.M):
            configs[(family, int(m))] = int(r)
        rows = re.findall(r"^ABBA family=(dual_qkv|wq_b|wo_b|wo_a) R=(\d+) M=(\d+) slots=40 passes=(\d+) "
                          r"A1_ns=(\d+) B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+) memcmp=0$", out, re.M)
        values = {}
        for family, r, m, passes, a1, b1, b2, a2 in rows:
            r, m, passes, a1, b1, b2, a2 = map(int, (r, m, passes, a1, b1, b2, a2))
            if min(passes, a1, b1, b2, a2) <= 0:
                raise AssertionError("nonpositive ABBA timing")
            values[(family, m, r)] = (a1 + a2, b1 + b2, 2 * 40 * passes)
        expected = {(family, m, r) for family in ("wq_b", "wo_b")
                    for m in range(1, 9) for r in (2, 4)}
        expected |= {("dual_qkv", m, r) for m in range(1, 9) for r in (1, 2)}
        expected |= {("wo_a", m, 1) for m in range(1, 9)}
        if set(values) != expected or len(configs) != 24:
            raise AssertionError(f"incomplete ABBA/config output: rows={len(values)} configs={len(configs)}")
        return configs, values

    def check_runs(self, outputs):
        parsed = [self.parse_run(out) for out in outputs]
        for family in ("dual_qkv", "wq_b", "wo_b", "wo_a"):
            for m in range(1, 9):
                if family == "wo_a":
                    r = 1
                else:
                    r = parsed[0][0][(family, m)]
                    self.assertTrue(all(cfg[(family, m)] == r for cfg, _ in parsed))
                if r == 0:
                    print(f"R_TABLE family={family} M={m} R=0 speedup=1.0000x (retain raw R=1)")
                    continue
                speeds = []
                times = []
                for _, values in parsed:
                    a, b, n = values[(family, m, r)]
                    speeds.append(a / b)
                    times.append((a / n / 1000, b / n / 1000))
                print(f"R_TABLE family={family} M={m} R={r} runs={len(outputs)} "
                      f"speedups={','.join(f'{s:.4f}x' for s in speeds)} "
                      f"us={','.join(f'{a:.3f}->{b:.3f}' for a, b in times)}")
                threshold = 1.20 if family == "wo_a" else 1.05 if family in ("wq_b", "wo_b") else 1.0
                self.assertTrue(all(s >= threshold for s in speeds),
                                f"{family} M={m} R={r} failed two-process {threshold:.2f}x gate: {speeds}")

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, two-process ABBA, JIT audit and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        runs = int(os.environ.get("W21R_B_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21R_B_RUNS must be >=2")
        cache = self.root / "cache"
        compiler = Path(ICPX).resolve().parents[1]
        alt = "/mnt/fast-ai/neo-26.44/root/usr/lib/x86_64-linux-gnu"
        libs = [alt, "/mnt/fast-ai/neo-26.44/root/usr/local/lib", str(compiler / "lib"),
                str(compiler.parents[1] / "umf/latest/lib")]
        if self.env.get("LD_LIBRARY_PATH"):
            libs.append(self.env["LD_LIBRARY_PATH"])
        self.env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0",
                        ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                        ZE_ENABLE_ALT_DRIVERS=f"{alt}/libze_intel_gpu.so.1",
                        B70_PROF="0", SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                        SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
        self.run_out(*SYCL, "-fsycl-targets=spir64", SOURCE, "-o", self.exe, timeout=300)
        cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected kernel journal cursor")
        outputs = []
        try:
            for index in range(runs):
                print(f"W21R_PROCESS_RUN={index + 1}/{runs}", flush=True)
                outputs.append(self.run_out(self.exe, "--gpu" if index == 0 else "--gpu-abba", timeout=900))
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        self.assertIn("Card 5 PCI 0000:e3:00.0", outputs[0])
        self.assertIn("GPU 0-ULP failures=0 parity_cases=336", outputs[0])
        parity = re.findall(r"^PARITY family=(dual_qkv|wq_b|wo_b|wo_a) M=(\d+) pattern=(\d+) R=(\d+) "
                            r"floats=(\d+) memcmp=0 failures=0$", outputs[0], re.M)
        expected = []
        for family in ("dual_qkv", "wq_b", "wo_b"):
            for m in range(1, 9):
                for p in range(6):
                    for r in ((1, 2) if family == "dual_qkv" else (2, 4)):
                        n = m * (1792 if family == "dual_qkv" else 32768 if family == "wq_b" else 5120)
                        expected.append((family, m, p, r, n))
        for m in range(1, 9):
            for p in range(6):
                expected.append(("wo_a", m, p, 1, m * 8192))
        self.assertCountEqual([tuple([row[0], *map(int, row[1:])]) for row in parity], expected)
        print(f"GPU 0-ULP counts parity_cases={len(parity)} M=1..8 patterns=6 failures=0", flush=True)
        self.audit(cache)
        self.check_runs(outputs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
