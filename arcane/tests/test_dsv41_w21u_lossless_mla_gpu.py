#!/usr/bin/env python3
"""Wave-21U Track B: 0-ULP lossless head-grouped SLM-tiled DSV41 MLA.

Always: BMG AOT-target and Xe-LPG icpx -fsyntax-only -Werror. --gpu additionally builds a standalone bmg-g31 AOT
executable, audits every .ze_info kernel for 0 B spills, and runs two fresh Card-5 processes under NEO 26.44. The
first checks all 450 (M, ratio, k_sel, pos0) parity tuples with memcmp == 0 on attn_out and raw_cache.ring_f16;
both run three 0/1/1/0 cold-slot ABBA repetitions for H4/H8 at M = 1,2,5,6,64,256,512. A cursor-based kernel
journal check must find zero new GPU faults. Scratch: /mnt/fast-ai/tmp/w21u_b.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
HEADER = SOURCE.parents[1] / "include/kernels/attention/xe2_dsv41_lossless_mla_fast.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
SCRATCH = Path("/mnt/fast-ai/tmp/w21u_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
PARITY_M = (1, 2, 3, 4, 5, 6, 8, 64, 256, 512)
ABBA_M = (1, 2, 5, 6, 64, 256, 512)
PARITY_CASES = len(PARITY_M) * 3 * 3 * 5
EXPECTED_KERNELS = ("Dsv41LosslessMlaStageWindowKernel", "Dsv41LosslessMlaUpdateRingKernel",
                    "Dsv41LosslessMlaHGroupKernelILi4EE", "Dsv41LosslessMlaHGroupKernelILi8EE")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=1800):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def card5_env(directory):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
    return env


def journal(*args):
    out = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise AssertionError(f"cannot read kernel journal: {out.stderr.strip()} rc={out.returncode}")
    return out.stdout


def journal_cursor():
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not cursor:
        raise AssertionError("missing kernel journal cursor")
    return cursor


def audit_aot(exe, directory):
    out = run([sys.executable, "-I", AUDIT.resolve(), exe, "."], env=scratch_env(directory), cwd=directory)
    if not re.search(r"\bbad_spills=0\b", out):
        raise AssertionError("audit_zeinfo.py reported spills")
    rows = [line for line in out.splitlines() if "[zebin " in line and "grf=None" not in line]
    for name in EXPECTED_KERNELS:
        matches = [row for row in rows if name in row]
        if not matches:
            raise AssertionError(f"missing AOT kernel {name}")
        for row in matches:
            if "grf=128 " not in row or "simd=16 " not in row or not row.endswith("spill=0 priv=0 scratch=0"):
                raise AssertionError(f"bad lossless kernel properties: {row}")
    print(f"AOT_ZEINFO_PASS matched_kernels={len(EXPECTED_KERNELS)} all_rows={len(rows)} "
          "grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0", flush=True)


def check_parity(out):
    summary = re.search(r"GPU parity_cases=(\d+) exact_cases=(\d+) output_values=(\d+) ring_values=(\d+) "
                        r"guards=(\d+) failures=0", out)
    if not summary:
        raise AssertionError("missing GPU parity summary")
    cases, exact, output_values, ring_values, guards = map(int, summary.groups())
    want_output = sum(PARITY_M) * 64 * 512 * 45
    if (cases, exact, output_values, ring_values) != (PARITY_CASES, PARITY_CASES, want_output,
                                                       PARITY_CASES * 128 * 512):
        raise AssertionError(f"incomplete 0-ULP coverage: {summary.groups()}")
    if guards < 7:
        raise AssertionError(f"missing argument guards: {guards}")
    progress = re.findall(r"^PARITY_PROGRESS M=(\d+) cases=(\d+) exact=1$", out, re.M)
    if [int(m) for m, _ in progress] != list(PARITY_M):
        raise AssertionError("missing per-M parity progress")
    print(f"PARITY_PASS cases={cases} exact_cases={exact} attn_output_values={output_values} "
          f"ring_values={ring_values} memcmp=0 guards={guards}", flush=True)


def parse_abba(out):
    rows = re.findall(r"^ABBA M=(\d+) variant=H([48]) slots=(\d+) rep=(\d+) A1_ns=(\d+) B1_ns=(\d+) "
                      r"B2_ns=(\d+) A2_ns=(\d+)$", out, re.M)
    agg = {}
    for m, h, slots, rep, a1, b1, b2, a2 in rows:
        m, h, slots, rep, a1, b1, b2, a2 = map(int, (m, h, slots, rep, a1, b1, b2, a2))
        if slots != (16 if m < 32 else 4) or min(a1, b1, b2, a2) <= 0:
            raise AssertionError("invalid ABBA row")
        a, b, n = agg.get((m, h), (0, 0, 0))
        agg[(m, h)] = (a + a1 + a2, b + b1 + b2, n + 2 * slots)
    want = {(m, h) for m in ABBA_M for h in (4, 8)}
    if set(agg) != want or len(rows) != 3 * len(want) or "ABBA_DONE variants=2 exact_slots=152 failures=0" not in out:
        raise AssertionError(f"incomplete ABBA: rows={len(rows)} keys={sorted(agg)}")
    return agg


def speed_table(runs):
    default_speeds = {}
    for m in ABBA_M:
        for h in (4, 8):
            speeds = []
            for agg in runs:
                a, b, n = agg[(m, h)]
                speeds.append(a / b)
            default = m >= 32 and h == 8
            print(f"SPEEDUP M={m} variant=H{h} default={int(default)} gated={int(m < 32)} " +
                  " ".join(f"run{i + 1}={speed:.4f}x" for i, speed in enumerate(speeds)) +
                  f" min={min(speeds):.4f}x", flush=True)
            if default:
                default_speeds[m] = min(speeds)
    slow = {m: speed for m, speed in default_speeds.items() if speed <= 1.0}
    if slow:
        raise AssertionError(f"default fast path not faster at every required M: {slow}")
    print(f"ABBA_PASS prefill_min_speedup={min(default_speeds.values()):.4f}x decode_gated=1 runs={len(runs)}", flush=True)


class Wave21ULosslessMla(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w21u-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax(self):
        env = scratch_env(self.root)
        run([ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE], env=env, cwd=self.root, timeout=600)
        run([ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only",
             SOURCE], env=env, cwd=self.root, timeout=600)
        run([ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only",
             "-Wno-pragma-once-outside-header", "-x", "c++", HEADER], env=env, cwd=self.root, timeout=600)
        print("SYNTAX_PASS bmg-g31 AOT target + Xe-LPG + host-only fallback", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-5 AOT build, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        runs = int(os.environ.get("W21U_B_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21U_B_RUNS must be >= 2")
        exe = self.root / "w21u_b"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=1800)
        audit_aot(exe, self.root)
        cursor = journal_cursor()
        outputs = []
        try:
            for index in range(runs):
                print(f"W21U_B_PROCESS_RUN={index + 1}/{runs}", flush=True)
                outputs.append(run([exe, "--gpu" if index == 0 else "--gpu-abba"], env=card5_env(self.root),
                                   cwd=self.root, timeout=1800))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn("Card 5 PCI 0000:e3:00.0", out)
        check_parity(outputs[0])
        speed_table([parse_abba(out) for out in outputs])
        print(f"W21U_B_GPU_PASS runs={runs} new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
