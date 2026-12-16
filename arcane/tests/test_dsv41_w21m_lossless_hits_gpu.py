#!/usr/bin/env python3
"""Wave-21M Track B: CPU/sanitizer/syntax gates; optional Card-5 0-ULP/ABBA gate."""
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
SCRATCH = Path("/tmp/w21m_b")
SCRATCH.mkdir(parents=True, exist_ok=True)
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags(),
          f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = [ICPX, *COMMON, "-O2", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
KERNEL = r"dsv41_lossless_hits_mr.*(?:GateUpKernel|DownKernel)"
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


class Wave21MLosslessHits(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="case-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "hits"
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
        self.assertIn("CPU 0-ULP memcmp==0: 192/192", out)
        self.assertIn("failures=0", out)
        for name in ("IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ1_S"):
            self.assertIn(f"CPU_PARITY type={name} hits=1..6 passes=2 patterns=4 memcmp=0", out)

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
        padded = self.root / "hits-zebins.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                blob = path.read_bytes()
                if b".ze_info" in blob and b"dsv41_lossless_hits_mr" in blob:
                    dst.write(bytes(64))
                    dst.write(blob)
        self.assertGreater(padded.stat().st_size, 0, "missing candidate JIT zebins")
        out = self.run_out(sys.executable, "-I", AUDIT.resolve(), padded, KERNEL)
        self.assertRegex(out, r"\bbad_spills=0\b")
        rows = [line for line in out.splitlines()
                if "[zebin " in line and "dsv41_lossless_hits_mr" in line and "grf=None" not in line]
        self.assertGreater(len(rows), 0, "no candidate execution kernels audited")
        for row in rows:
            self.assertIn("grf=128 simd=16 spill=0 priv=0 scratch=0", row, row)
        print(f"ZEINFO_PASS kernels={len(rows)} grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0",
              flush=True)

    def check_abba(self, out):
        rows = re.findall(
            r"^ABBA type=(IQ1_M|IQ2_XXS|IQ2_XS|IQ1_S) pass=(gate_up|down) hits=(\d) M=(\d) "
            r"A1_us=([\d.]+) B1_us=([\d.]+) B2_us=([\d.]+) A2_us=([\d.]+) "
            r"base_us=([\d.]+) fast_us=([\d.]+) speedup=([\d.]+)x memcmp=0$", out, re.M)
        self.assertEqual(len(rows), 48, "incomplete four-format/two-pass/hits=1..6 ABBA")
        values = {}
        for typ, pas, hits, m, a1, b1, b2, a2, base, fast, ratio in rows:
            key = (typ, pas, int(hits))
            self.assertNotIn(key, values)
            a1, b1, b2, a2, base, fast, ratio = map(float, (a1, b1, b2, a2, base, fast, ratio))
            self.assertAlmostEqual(base, (a1 + a2) / 2, delta=0.0011)
            self.assertAlmostEqual(fast, (b1 + b2) / 2, delta=0.0011)
            self.assertAlmostEqual(ratio, base / fast, delta=0.00011)
            values[key] = (base, fast)
        self.assertCountEqual(values, [(t, p, h) for t in ("IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ1_S")
                                       for p in ("gate_up", "down") for h in range(1, 7)])
        eligibility_rows = re.findall(
            r"^ELIGIBILITY type=(IQ1_M|IQ2_XXS|IQ2_XS|IQ1_S) pass=(gate_up|down) "
            r"base_sum_us=([\d.]+) fast_sum_us=([\d.]+) speedup=([\d.]+)x enabled=([01])$", out, re.M)
        self.assertEqual(len(eligibility_rows), 8)
        reported = {(t, p): tuple(map(float, (a, b, r, e))) for t, p, a, b, r, e in eligibility_rows}
        enabled = {}
        for typ in ("IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ1_S"):
            for pas in ("gate_up", "down"):
                a = sum(values[(typ, pas, h)][0] for h in range(1, 7))
                b = sum(values[(typ, pas, h)][1] for h in range(1, 7))
                enabled[(typ, pas)] = a / b >= 1.05
                ra, rb, rr, re_ = reported[(typ, pas)]
                self.assertAlmostEqual(ra, a, delta=0.0021)
                self.assertAlmostEqual(rb, b, delta=0.0021)
                self.assertAlmostEqual(rr, a / b, delta=0.00011)
                self.assertEqual(int(re_), int(enabled[(typ, pas)]))
                print(f"CHECK {typ:7s} {pas:7s} {a / 6:.3f} -> {b / 6:.3f} us "
                      f"({a / b:.4f}x) enabled={int(enabled[(typ, pas)])}")
        weights = {("IQ1_M", "down"): .70, ("IQ1_M", "gate_up"): .40,
                   ("IQ2_XXS", "down"): .20, ("IQ2_XXS", "gate_up"): .425,
                   ("IQ2_XS", "down"): .10, ("IQ2_XS", "gate_up"): .175}
        base = effective = raw = 0.0
        for (typ, pas), weight in weights.items():
            for h in range(1, 7):
                a, b = values[(typ, pas, h)]
                base += weight * a / 6
                raw += weight * b / 6
                effective += weight * (b if enabled[(typ, pas)] else a) / 6
        self.assertGreaterEqual(base / effective, 1.20)
        print(f"PYTHON_WEIGHTED base_us={base:.3f} raw_fast_us={raw:.3f} "
              f"effective_fast_us={effective:.3f} raw_speedup={base / raw:.4f}x "
              f"effective_speedup={base / effective:.4f}x threshold=1.20x", flush=True)
        self.assertIn("CANDIDATE_1_MEASURED", out)
        print("CANDIDATE_1_GO", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, cold ABBA, JIT audit and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        cache = SCRATCH / "cache"
        shutil.rmtree(cache, ignore_errors=True)
        cache.mkdir(parents=True)
        compiler = Path(ICPX).resolve().parents[1]
        alt = "/mnt/fast-ai/neo-26.44/root/usr/lib/x86_64-linux-gnu"
        libs = [alt, "/mnt/fast-ai/neo-26.44/root/usr/local/lib", str(compiler / "lib"),
                str(compiler.parents[1] / "umf/latest/lib")]
        if self.env.get("LD_LIBRARY_PATH"):
            libs.append(self.env["LD_LIBRARY_PATH"])
        self.env.pop("ZE_AFFINITY_MASK", None)
        self.env.update(ONEAPI_DEVICE_SELECTOR="level_zero:5", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                        ZE_ENABLE_ALT_DRIVERS=f"{alt}/libze_intel_gpu.so.1",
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
        self.assertIn("Card 5 PCI 0000:e3:00.0 CANDIDATE=1", out)
        self.assertIn("GPU 0-ULP memcmp==0: 768/768 failures=0", out)
        for name in ("IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ1_S"):
            for pattern in range(4):
                self.assertIn(f"PARITY type={name} pattern={pattern} hits=1..6 memcmp=0", out)
        self.audit(cache)
        self.check_abba(out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
