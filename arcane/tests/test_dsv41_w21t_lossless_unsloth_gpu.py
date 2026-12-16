#!/usr/bin/env python3
"""Wave-21T Q8_0 and Unsloth lossless-hit host gates; Card-5 --gpu gate."""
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
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags(),
          f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = [ICPX, *COMMON, "-O2", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
KERNEL = r"(?:Dsv41LosslessQ8|dsv41_lossless_hits_mr.*(?:GateUpKernel|DownKernel))"
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
Q8_FAMILIES = ("wq_b", "wo_b", "sh_down", "dual_qkv", "shexp", "wo_a")
HIT_TYPES = ("IQ2_XXS", "IQ2_S", "IQ3_XXS")


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


class Wave21TLosslessUnsloth(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21t-unsloth-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "unsloth"
        self.env = dict(os.environ, TMPDIR=tmp.name)

    def run_out(self, *cmd, timeout=300):
        run = subprocess.run(list(map(str, cmd)), cwd=self.root, env=self.env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def cpu(self, *flags):
        self.run_out("g++", *COMMON, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                     *flags, SOURCE, "-o", self.exe)
        out = self.run_out(self.exe)
        self.assertIn("CPU validation=PASS lane_floats=69120 max_ulp_diff=0 failures=0", out)

    def test_cpu(self):
        self.cpu("-O2")

    def test_cpu_sanitizers(self):
        self.cpu("-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                 "-fno-omit-frame-pointer", "-no-pie")

    def test_syntax_bmg(self):
        self.run_out(*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_bmg_g31", SOURCE)
        print("BMG_SYNTAX_OK", flush=True)

    def test_syntax_xe_lpg(self):
        self.run_out(*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_mtl_u", "-DB70_XE_LPG=1",
                     "-Wno-unused-parameter", SOURCE)
        print("XE_LPG_SYNTAX_OK", flush=True)

    def audit(self, cache):
        padded = self.root / "unsloth-zebins.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                blob = path.read_bytes()
                if b".ze_info" in blob and (b"Dsv41LosslessQ8" in blob or b"dsv41_lossless_hits_mr" in blob):
                    dst.write(bytes(64))
                    dst.write(blob)
        self.assertGreater(padded.stat().st_size, 0, "missing candidate JIT zebins")
        out = self.run_out(sys.executable, "-I", AUDIT.resolve(), padded, KERNEL)
        self.assertRegex(out, r"\bbad_spills=0\b")
        rows = [line for line in out.splitlines()
                if "[zebin " in line and ("Dsv41LosslessQ8" in line or "dsv41_lossless_hits_mr" in line)
                and "grf=None" not in line]
        self.assertGreater(len(rows), 0, "no candidate execution kernels audited")
        for row in rows:
            self.assertIn("grf=128 simd=16 spill=0 priv=0 scratch=0", row, row)
        print(f"ZEINFO_PASS kernels={len(rows)} grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0",
              flush=True)

    def parse_q8(self, out):
        rows = re.findall(
            r"^ABBA family=(wq_b|wo_b|sh_down|dual_qkv|shexp|wo_a) M=(\d+) R=(\d+) slots=27 passes=1 "
            r"A1_ns=(\d+) B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+) max_ulp_diff=0$", out, re.M)
        values = {}
        for family, m, r, a1, b1, b2, a2 in rows:
            m, r, a1, b1, b2, a2 = map(int, (m, r, a1, b1, b2, a2))
            self.assertGreater(min(a1, b1, b2, a2), 0)
            values[(family, m)] = (r, a1 + a2, b1 + b2)
        expected = {(family, m) for family in Q8_FAMILIES for m in (1, 2, 4, 6, 8)}
        if set(values) != expected:
            raise AssertionError(f"incomplete Q8 ABBA: got={len(values)} expected={len(expected)}")
        return values

    def check_q8(self, outputs):
        parsed = [self.parse_q8(out) for out in outputs]
        total_a = total_b = 0
        for family in Q8_FAMILIES:
            for m in (1, 2, 4, 6, 8):
                key = (family, m)
                r = parsed[0][key][0]
                self.assertTrue(all(values[key][0] == r for values in parsed))
                speeds = [values[key][1] / values[key][2] for values in parsed]
                times = [(values[key][1] / 54e3, values[key][2] / 54e3) for values in parsed]
                total_a += sum(values[key][1] for values in parsed)
                total_b += sum(values[key][2] for values in parsed)
                print(f"Q8_SPEED family={family} M={m} R={r} runs={len(outputs)} "
                      f"speedups={','.join(f'{s:.4f}x' for s in speeds)} "
                      f"us={','.join(f'{a:.3f}->{b:.3f}' for a, b in times)}")
        print(f"Q8_AGGREGATE speedup={total_a / total_b:.4f}x runs={len(outputs)}", flush=True)

    def check_hits(self, out):
        rows = re.findall(
            r"^HIT_ABBA type=(IQ2_XXS|IQ2_S|IQ3_XXS) pass=(gate_up|down) hits=(\d) M=(\d) "
            r"A1_us=([\d.]+) B1_us=([\d.]+) B2_us=([\d.]+) A2_us=([\d.]+) "
            r"base_us=([\d.]+) fast_us=([\d.]+) speedup=([\d.]+)x max_ulp_diff=0$", out, re.M)
        self.assertEqual(len(rows), 36)
        values = {}
        for typ, pas, hits, m, a1, b1, b2, a2, base, fast, ratio in rows:
            key = (typ, pas, int(hits))
            a1, b1, b2, a2, base, fast, ratio = map(float, (a1, b1, b2, a2, base, fast, ratio))
            self.assertAlmostEqual(base, (a1 + a2) / 2, delta=0.0011)
            self.assertAlmostEqual(fast, (b1 + b2) / 2, delta=0.0011)
            self.assertAlmostEqual(ratio, base / fast, delta=0.00011)
            values[key] = (base, fast)
        reported = re.findall(
            r"^HIT_ELIGIBILITY type=(IQ2_XXS|IQ2_S|IQ3_XXS) pass=(gate_up|down) "
            r"base_sum_us=([\d.]+) fast_sum_us=([\d.]+) speedup=([\d.]+)x enabled=([01])$", out, re.M)
        self.assertEqual(len(reported), 6)
        for typ, pas, a, b, ratio, enabled in reported:
            aa = sum(values[(typ, pas, h)][0] for h in range(1, 7))
            bb = sum(values[(typ, pas, h)][1] for h in range(1, 7))
            self.assertAlmostEqual(float(a), aa, delta=0.0021)
            self.assertAlmostEqual(float(b), bb, delta=0.0021)
            self.assertAlmostEqual(float(ratio), aa / bb, delta=0.00011)
            self.assertEqual(int(enabled), int(aa / bb >= 1.05))
            print(f"HIT_SPEED type={typ} pass={pas} speedup={aa / bb:.4f}x enabled={enabled}")

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, two-process ABBA, JIT audit and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        runs = int(os.environ.get("W21T_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21T_RUNS must be >=2")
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
                print(f"W21T_PROCESS_RUN={index + 1}/{runs}", flush=True)
                outputs.append(self.run_out(self.exe, "--gpu" if index == 0 else "--gpu-abba", timeout=600))
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        self.assertIn("Card 5 PCI 0000:e3:00.0 W21T=1", outputs[0])
        self.assertIn("GPU 0-ULP max_ulp_diff=0 parity_cases=600 q8_cases=120 hits_cases=480 failures=0",
                      outputs[0])
        parity = re.findall(r"^PARITY family=(wq_b|wo_b|sh_down|dual_qkv|shexp|wo_a) "
                            r"M=(\d+) pattern=(\d+) R=(\d+) floats=(\d+) max_ulp_diff=0$", outputs[0], re.M)
        self.assertEqual(len(parity), 120)
        self.assertCountEqual([(row[0], int(row[1]), int(row[2])) for row in parity],
                              [(family, m, p) for family in Q8_FAMILIES for m in (1, 2, 4, 6, 8)
                               for p in range(4)])
        for typ in HIT_TYPES:
            self.assertEqual(outputs[0].count(f'HIT_ABBA type={typ} '), 12)
        self.audit(cache)
        self.check_q8(outputs)
        for out in outputs:
            self.check_hits(out)
        print("W21T_GPU_PASS max_ulp_diff=0", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
