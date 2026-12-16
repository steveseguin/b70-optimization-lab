#!/usr/bin/env python3
"""Wave-21P Track B: syntax, host sanitizer, and two-process Card-5 exact/ABBA gate."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
SCRATCH = Path("/tmp/w21p_b")
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
GXX = shutil.which("g++") or "g++"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
NEO = Path("/mnt/fast-ai/neo-26.44/root")
COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
KERNEL = "Dsv41QkvNormRopeFuseKernel"
MIN_RUNS = 2
RAW_RUNS = os.environ.get("W21P_B_RUNS", str(MIN_RUNS))
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run_count(raw):
    try:
        runs = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"invalid W21P_B_RUNS={raw!r}") from exc
    if runs < MIN_RUNS:
        raise AssertionError(f"release gate requires W21P_B_RUNS>=2 (got {runs})")
    return runs


def journal(*args):
    out = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True, text=True, timeout=60)
    if out.returncode or out.stderr.strip():
        raise AssertionError(f"cannot read kernel journal: {out.stderr.strip()} rc={out.returncode}")
    return out.stdout


def cursor():
    value = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not value:
        raise AssertionError("missing kernel journal cursor")
    return value


def faults_since(mark):
    return [line for line in journal("--after-cursor", mark).splitlines() if FAULTS.search(line)]


def evaluate(results):
    if len(results) < MIN_RUNS:
        raise AssertionError("two independent Card-5 processes required")
    for index, result in enumerate(results, 1):
        small = result["small"]
        if not small >= 1.35:
            raise AssertionError(f"run {index} weighted M=1..6 speedup {small:.6f} < 1.35x")
        for m in (256, 512):
            if not result[m] >= 1.00:
                raise AssertionError(f"run {index} M={m} speedup {result[m]:.6f} < 1.00x")


class Wave21PQkvNormRopeTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="case-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=str(self.root))
        self.env.pop("ONEAPI_DEVICE_SELECTOR", None)

    def run_out(self, cmd, *, env=None, timeout=300):
        out = subprocess.run(list(map(str, cmd)), cwd=self.root, env=env or self.env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        print(out.stdout, end="", flush=True)
        out.check_returncode()
        return out.stdout

    def compile_cpu(self, *flags):
        exe = self.root / ("host_san" if flags else "host")
        self.run_out([GXX, *COMMON, "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off", *flags, SOURCE, "-o", exe])
        out = self.run_out([exe], timeout=60)
        self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")

    def test_cpu_o2(self):
        self.compile_cpu()
        print("HOST_ONLY_GXX_OK", flush=True)

    def test_cpu_asan_ubsan(self):
        self.compile_cpu("-g", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                         "-fno-omit-frame-pointer", "-no-pie")
        print("HOST_ASAN_UBSAN_OK", flush=True)

    def test_run_count_fails_closed(self):
        for bad in ("0", "1", "-1", "abc"):
            with self.assertRaises(AssertionError):
                run_count(bad)
        self.assertEqual(run_count("2"), 2)
        with self.assertRaises(AssertionError):
            evaluate([{"small": 2.0, 256: 1.1, 512: 1.1}])

    def test_syntax_bmg(self):
        self.run_out([ICPX, *COMMON, *SYCL, *AOT, "-DTEST_GPU_MODE", "-fsyntax-only", SOURCE])
        print("XE2_BMG_SYNTAX_OK", flush=True)

    def test_syntax_xe_lpg(self):
        self.run_out([ICPX, *COMMON, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1",
                      "-DTEST_GPU_MODE", "-fsyntax-only", SOURCE])
        print("XELPG_SYNTAX_OK", flush=True)

    def card5_env(self):
        env = dict(self.env)
        compiler = Path(ICPX).resolve().parents[1]
        libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
                str(compiler.parents[1] / "umf/latest/lib")]
        if env.get("LD_LIBRARY_PATH"):
            libs.append(env["LD_LIBRARY_PATH"])
        env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0",
                   ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                   ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
                   LD_LIBRARY_PATH=os.pathsep.join(libs))
        return env

    def audit(self, exe, env):
        out = self.run_out([sys.executable, "-I", AUDIT.resolve(), exe, KERNEL], env=env, timeout=120)
        self.assertRegex(out, r"\bbad_spills=0\b")
        rows = [line for line in out.splitlines()
                if "[zebin " in line and KERNEL in line and "grf=None" not in line]
        self.assertGreater(len(rows), 0, "no fused execution kernel in .ze_info")
        for row in rows:
            self.assertIn("grf=128 simd=16 spill=0 priv=0 scratch=0", row, row)
        print(f"ZEINFO_PASS kernels={len(rows)} grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0", flush=True)

    def check_gpu_run(self, out, index):
        self.assertIn("Card 5 PCI 0000:e3:00.0 W21P_B=1", out)
        self.assertIn("GPU_CASES_MEMCMP0=240/240 GPU_BUFFER_MEMCMP0=720/720", out)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        abba = re.findall(r"^ABBA M=(\d+) pack=(\d+).* speedup=([0-9.]+)x$", out, re.M)
        self.assertEqual(len(abba), 14, "expected 6 Ms x two pack modes plus two large pack cases")
        speeds = {(int(m), int(p)): float(s) for m, p, s in abba}
        self.assertEqual(sorted(speeds), [(m, p) for m in (1, 2, 3, 4, 5, 6) for p in (0, 1)] +
                         [(256, 1), (512, 1)])
        match = re.search(r"WEIGHTED_M1_6 .* speedup=([0-9.]+)x", out)
        self.assertIsNotNone(match)
        result = {"small": float(match.group(1)), 256: speeds[(256, 1)], 512: speeds[(512, 1)]}
        print(f"RUN{index}_SUMMARY weighted_M1_6={result['small']:.6f}x "
              f"M256={result[256]:.6f}x M512={result[512]:.6f}x memcmp=720/720", flush=True)
        return result

    @unittest.skipUnless(GPU, "SKIPPED GPU stage (use --gpu; physical Card 5 only)")
    def test_gpu(self):
        runs = run_count(RAW_RUNS)
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        env = self.card5_env()
        exe = self.root / "qkv_norm_rope"
        started = time.monotonic()
        self.run_out([ICPX, *COMMON, *SYCL, *AOT, "-DTEST_GPU_MODE", SOURCE, "-o", exe], env=env, timeout=180)
        print(f"AOT_COMPILE_SECONDS={time.monotonic() - started:.3f}", flush=True)
        self.audit(exe, env)
        results = []
        for index in range(1, runs + 1):
            mark = cursor()
            print(f"RUN{index} KERNEL_JOURNAL_CURSOR={mark}", flush=True)
            try:
                out = self.run_out([exe, "--gpu"], env=env, timeout=300)
            finally:
                faults = faults_since(mark)
                for line in faults:
                    print("FAULT:", line, flush=True)
                print(f"RUN{index} NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
            results.append(self.check_gpu_run(out, index))
        evaluate(results)
        print(f"TOTAL_NEW_GPU_FAULTS=0 INDEPENDENT_CARD5_PROCESSES={runs} GATE_PASS", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage (use --gpu; physical Card 5 only)", flush=True)
    unittest.main(verbosity=2)
