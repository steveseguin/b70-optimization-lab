#!/usr/bin/env python3
"""Wave-21S Track B fail-closed CPU and physical Card-5 Q6_K decode gate."""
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
    from .arcane_include import ARCANE, include_flags
else:
    from arcane_include import ARCANE, include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{ARCANE / 'src/models'}"]
SYCL = [ICPX, *COMMON, "-O2", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
KERNELS = ("Dsv41LosslessQ6kMultiRowKernel", "Dsv41Q6KDecodeKernel", "Dsv41Q6KPairKernel",
           "Dsv41PackF32ToF16Kernel")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
BALANCED = ("output", "wo_a", "wo_b", "wq_b", "wq_a", "wkv", "dual_qkv", "shexp_gate_up")


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


class Wave21SQ6KDecode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21s-q6k-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "q6k"
        self.env = dict(os.environ, TMPDIR=tmp.name)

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
                if "Pack" in kernel:
                    found.add(1)
                    continue
                match = re.search(kernel + r"ILi([1-8])ELi([24])E", row)
                self.assertIsNotNone(match, row)
                found.add((int(match[1]), int(match[2])))
            expected = {1} if "Pack" in kernel else {(m, r) for m in range(1, 9) for r in (2, 4)}
            self.assertEqual(found, expected)
        print("JIT .ze_info W21S grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0", flush=True)

    @staticmethod
    def parse_run(out):
        configs = {}
        for family, m, r in re.findall(r"^CONFIG family=([a-z_]+) M=(\d+) R=(\d+)$", out, re.M):
            configs[(family, int(m))] = int(r)
        rows = re.findall(r"^ABBA family=([a-z_]+) R=(\d+) M=(\d+) slots=40 passes=(\d+) "
                          r"A1_ns=(\d+) B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+) failures=0$", out, re.M)
        values = {}
        for family, r, m, passes, a1, b1, b2, a2 in rows:
            r, m, passes, a1, b1, b2, a2 = map(int, (r, m, passes, a1, b1, b2, a2))
            if min(passes, a1, b1, b2, a2) <= 0:
                raise AssertionError("nonpositive ABBA timing")
            values[(family, m, r)] = (a1 + a2, b1 + b2, 2 * 40 * passes)
        expected = {(family, m, r) for family in (*BALANCED, "output_lossless")
                    for m in range(1, 9) for r in (2, 4)}
        if set(values) != expected or len(configs) != 72:
            raise AssertionError(f"incomplete ABBA/config output: rows={len(values)} configs={len(configs)}")
        return configs, values

    def check_runs(self, outputs):
        parsed = [self.parse_run(out) for out in outputs]
        for family in (*BALANCED, "output_lossless"):
            for m in range(1, 9):
                r = parsed[0][0][(family, m)]
                self.assertTrue(all(cfg[(family, m)] == r for cfg, _ in parsed))
                if r == 0:
                    print(f"R_TABLE family={family} M={m} R=0 speedup=1.0000x (retain shipped path)")
                    continue
                speeds, times = [], []
                for _, values in parsed:
                    a, b, n = values[(family, m, r)]
                    speeds.append(a / b)
                    times.append((a / n / 1000, b / n / 1000))
                print(f"R_TABLE family={family} M={m} R={r} runs={len(outputs)} "
                      f"speedups={','.join(f'{s:.4f}x' for s in speeds)} "
                      f"us={','.join(f'{a:.3f}->{b:.3f}' for a, b in times)}")
                threshold = 1.05 if family == "output_lossless" else 1.10
                self.assertTrue(all(s >= threshold for s in speeds),
                                f"{family} M={m} R={r} failed two-process {threshold:.2f}x gate: {speeds}")

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, two-process ABBA, JIT audit and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        runs = int(os.environ.get("W21S_B_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21S_B_RUNS must be >=2")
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
                print(f"W21S_PROCESS_RUN={index + 1}/{runs}", flush=True)
                outputs.append(self.run_out(self.exe, "--gpu" if index == 0 else "--gpu-abba", timeout=1200))
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        self.assertIn("Card 5 PCI 0000:e3:00.0", outputs[0])
        summary = re.search(r"GPU parity_cases=(\d+) exact_cases=(\d+) deterministic_cases=(\d+) "
                            r"invariant_rows=(\d+) failures=0 min_cos=([0-9.]+)", outputs[0])
        self.assertIsNotNone(summary)
        self.assertEqual(tuple(map(int, summary.groups()[:4])), (352, 96, 352, 432))
        self.assertGreaterEqual(float(summary.group(5)), 0.99995)
        parity = re.findall(r"^PARITY family=([a-z_]+) mode=(lossless|balanced) M=(\d+) pattern=(\d+) R=(\d+) "
                            r"floats=(\d+) failures=0$", outputs[0], re.M)
        self.assertEqual(len(parity), 352)
        self.assertEqual(sum(mode == "lossless" for _, mode, *_ in parity), 96)
        self.assertEqual(sum(mode == "balanced" for _, mode, *_ in parity), 256)
        print("GPU 0-ULP output.weight=96/96; balanced=256/256 deterministic; M=1 invariance=432/432", flush=True)
        self.audit(cache)
        self.check_runs(outputs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
