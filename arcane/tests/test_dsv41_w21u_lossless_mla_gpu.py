#!/usr/bin/env python3
"""Wave-21X Track A: register-logit H16_T24 lossless DSV41 MLA.

Always: BMG AOT-target and Xe-LPG icpx -fsyntax-only -Werror. --gpu additionally builds a standalone bmg-g31 AOT
executable, audits every .ze_info kernel for 0 B spills, and runs fresh Card-5 processes under NEO 26.44. Two parity
stages check H16_T24 on edge lengths, odd k_sel, signed zero/subnormal inputs and all ratios with memcmp == 0 on
attn_out and raw_cache.ring_f16 (legacy variants retain their original M<=256 sweep). Two more processes run cold-slot
0/1/1/0 ABBA over H8_T8/H16_T24, ratios 1/2 and k_sel=0/37/512. Every GPU process has a 120-second timeout. A
cursor-based kernel journal check must find zero new GPU faults. Scratch: /mnt/fast-ai/tmp/w21x_a.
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
AUDIT = Path(os.environ["B70_ZEINFO_AUDIT"]) if os.environ.get("B70_ZEINFO_AUDIT") else None
SCRATCH = Path("/mnt/fast-ai/tmp/w21x_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
PARITY_M = (1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 256, 512)
PARITY_K = (0, 1, 37, 511, 512)
PARITY_POS = (0, 1, 19, 127, 128, 1024, 4096)
ABBA_M = (1, 2, 5, 6, 8, 16, 32, 64, 256, 512)
ABBA_K = (0, 37, 512)
ABBA_RATIO = (1, 2)
VARIANTS = ("H8_T8", "H16_T24")
PARITY_CASES = len(PARITY_M) * 3 * len(PARITY_K) * len(PARITY_POS)
EXPECTED_SLOTS = sum((16 if m < 32 else 4) * len(ABBA_K) * len(ABBA_RATIO) * len(VARIANTS)
                     for m in ABBA_M)
EXPECTED_KERNELS = ("Dsv41LosslessMlaStageWindowKernel", "Dsv41LosslessMlaUpdateRingKernel",
                    "Dsv41LosslessMlaHGroupKernelILi4ELi8EE", "Dsv41LosslessMlaHGroupKernelILi8ELi8EE",
                    "Dsv41LosslessMlaHGroupKernelILi16ELi16EE", "Dsv41LosslessMlaHGroupKernelILi16ELi24EE",
                    "Dsv41LosslessMlaHGroupKernelILi16ELi32EE")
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
    data = Path(exe).read_bytes()
    found = set()
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace")
        key = next((item for item in EXPECTED_KERNELS if item in name), None)
        if not key:
            continue
        info = block.split(b"\0", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        if not re.search(rb"\bgrf_count:\s*128\b", info) or not re.search(rb"\bsimd_size:\s*16\b", info):
            raise AssertionError(f"bad grf/simd in .ze_info for {name}")
        if re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info) or b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"non-zero spill/private/scratch in .ze_info for {name}")
        found.add(key)
    if found != set(EXPECTED_KERNELS):
        raise AssertionError(f"missing .ze_info entries: {sorted(set(EXPECTED_KERNELS) - found)}")
    if AUDIT and AUDIT.is_file():
        out = run([sys.executable, "-I", AUDIT.resolve(), exe, "."], env=scratch_env(directory), cwd=directory)
        if not re.search(r"\bbad_spills=0\b", out):
            raise AssertionError("audit_zeinfo.py reported spills")
    print(f"AOT_ZEINFO_PASS matched_kernels={len(found)} grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0",
          flush=True)


def check_parity(out, tail=False):
    summary = re.search(r"GPU parity_cases=(\d+) exact_cases=(\d+) output_values=(\d+) ring_values=(\d+) "
                        r"guards=(\d+) failures=0", out)
    if not summary:
        raise AssertionError("missing GPU parity summary")
    cases, exact, output_values, ring_values, guards = map(int, summary.groups())
    ms = (512,) if tail else PARITY_M[:-1]
    case_want = len(ms) * 3 * len(PARITY_K) * len(PARITY_POS)
    legacy_cases = 0 if tail else (len(PARITY_M) - 1) * 3 * 3 * 5
    exact_want = case_want + 4 * legacy_cases
    want_output = sum(ms) * 64 * 512 * 3 * len(PARITY_K) * len(PARITY_POS)
    if not tail:
        want_output += sum(ms) * 64 * 512 * 4 * 3 * 3 * 5
    if (cases, exact, output_values, ring_values) != (case_want, exact_want, want_output,
                                                       exact_want * 128 * 512):
        raise AssertionError(f"incomplete 0-ULP coverage: {summary.groups()}")
    if guards < 7:
        raise AssertionError(f"missing argument guards: {guards}")
    progress = re.findall(r"^PARITY_PROGRESS M=(\d+) cases=(\d+) exact=1$", out, re.M)
    if [int(m) for m, _ in progress] != list(ms):
        raise AssertionError("missing per-M parity progress")
    print(f"PARITY_PASS tail={int(tail)} cases={cases} exact_cases={exact} attn_output_values={output_values} "
          f"ring_values={ring_values} memcmp=0 guards={guards}", flush=True)


def parse_abba(out):
    names = "|".join(VARIANTS)
    rows = re.findall(r"^ABBA M=(\d+) ratio=(\d+) k=(\d+) variant=(" + names + r") slots=(\d+) rep=(\d+) "
                      r"A1_ns=(\d+) B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+)$", out, re.M)
    agg = {}
    for m, ratio, k, variant, slots, rep, a1, b1, b2, a2 in rows:
        m, ratio, k, slots, rep, a1, b1, b2, a2 = map(int, (m, ratio, k, slots, rep, a1, b1, b2, a2))
        if ratio not in ABBA_RATIO or k not in ABBA_K or slots != (16 if m < 32 else 4) or min(a1, b1, b2, a2) <= 0:
            raise AssertionError("invalid ABBA row")
        a, b, n = agg.get((m, ratio, k, variant), (0, 0, 0))
        agg[(m, ratio, k, variant)] = (a + a1 + a2, b + b1 + b2, n + 2 * slots)
    want = {(m, ratio, k, variant) for m in ABBA_M for ratio in ABBA_RATIO for k in ABBA_K for variant in VARIANTS}
    done = f"ABBA_DONE variants={len(VARIANTS)} exact_slots={EXPECTED_SLOTS} failures=0"
    if set(agg) != want or len(rows) != 3 * len(want) or done not in out:
        raise AssertionError(f"incomplete ABBA: rows={len(rows)} keys={len(agg)}")
    default_rows = re.findall(r"^DEFAULT M=(\d+) ratio=(\d+) k=(\d+) variant=(NONE|" + names + r")$", out, re.M)
    defaults = {(int(m), int(ratio), int(k)): variant for m, ratio, k, variant in default_rows}
    want_defaults = {(m, ratio, k) for m in ABBA_M for ratio in ABBA_RATIO for k in ABBA_K}
    if len(default_rows) != len(want_defaults) or set(defaults) != want_defaults:
        raise AssertionError(f"incomplete default dispatch table: {default_rows}")
    return agg, defaults


def speed_table(runs):
    failures = []
    selected_speeds = []
    for m in ABBA_M:
        for ratio in ABBA_RATIO:
            for k in ABBA_K:
                default_values = {defaults[(m, ratio, k)] for _, defaults in runs}
                if len(default_values) != 1:
                    raise AssertionError(f"default dispatch changed across processes at M={m} ratio={ratio} k={k}")
                default = default_values.pop()
                scores = {}
                for variant in VARIANTS:
                    speeds = []
                    for index, (agg, _) in enumerate(runs):
                        a, b, n = agg[(m, ratio, k, variant)]
                        speed = a / b
                        speeds.append(speed)
                        print(f"ABBA_COMPARE M={m} ratio={ratio} k={k} variant={variant} "
                              f"default={int(default == variant)} run={index + 1} ref_us={a / n / 1000:.3f} "
                              f"variant_us={b / n / 1000:.3f} speedup={speed:.4f}x", flush=True)
                    scores[variant] = min(speeds)
                    print(f"SPEEDUP M={m} ratio={ratio} k={k} variant={variant} default={int(default == variant)} " +
                          " ".join(f"run{i + 1}={speed:.4f}x" for i, speed in enumerate(speeds)) +
                          f" min={min(speeds):.4f}x", flush=True)
                best = max(VARIANTS, key=lambda variant: scores[variant])
                incumbent = best == "H8_T8" and ratio == 1 and k == 512 and m >= 16
                threshold = 1.05 if incumbent else 1.10
                expected = best if (k == 512 and scores[best] >= threshold) else "NONE"
                print(f"SELECT M={m} ratio={ratio} k={k} winner={expected} min_speedup={scores[best]:.4f}x "
                      f"threshold={threshold:.2f} actual={default}", flush=True)
                if default != expected:
                    failures.append(f"M={m} ratio={ratio} k={k}: default={default}, measured={expected}")
                if expected != "NONE":
                    selected_speeds.append(scores[best])
    if failures:
        raise AssertionError("dispatch does not match two-process ABBA winners: " + "; ".join(failures))
    print(f"ABBA_PASS selected_min_speedup={min(selected_speeds, default=0.0):.4f}x runs={len(runs)}", flush=True)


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
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        runs = int(os.environ.get("W21U_B_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21U_B_RUNS must be >= 2")
        exe = self.root / "w21u_b"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=1800)
        audit_aot(exe, self.root)
        cursor = journal_cursor()
        outputs = []
        try:
            commands = ["--gpu", "--gpu-tail"] + ["--gpu-abba"] * runs
            for index, command in enumerate(commands):
                print(f"W21X_A_PROCESS_RUN={index + 1}/{len(commands)} command={command}", flush=True)
                outputs.append(run([exe, command], env=card5_env(self.root), cwd=self.root, timeout=120))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn("Card 5 PCI 0000:e3:00.0", out)
        check_parity(outputs[0])
        check_parity(outputs[1], tail=True)
        speed_table([parse_abba(out) for out in outputs[2:]])
        print(f"W21X_A_GPU_PASS runs={runs} new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
