#!/usr/bin/env python3
"""Wave-21T Track A: Balanced Unsloth DSV41 fused Q8_0_P / XMX-Q6_K decode gate (deepseek41_unsloth_bal_decode.hpp).

Without --gpu: icpx -fsyntax-only -Werror of the test for the BMG AOT target and for Xe-LPG, then an explicit SKIPPED
line for the GPU stage. With --gpu: a real AOT build (ocloc bmg-g31), `audit_zeinfo.py <exe> .` (bad_spills=0 over
every kernel in the image; every fused instantiation grf=128 spill=0 priv=0 scratch=0), then W21T_A_RUNS (>= 2) fresh
processes on physical Card 4 (ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0, NEO 26.44 user-space driver): the first runs the
predicate guards, parity for M = 1..8 (0-ULP vs the shipped separate launches for wo_a Q8_0_P / XMX-Q6_K and dual QKV,
<= 1e-5 relative for dual shexp + SwiGLU, FP64 oracle max_abs_err <= 1e-3 on unit inputs, determinism, row-0
invariance across M) and ABBA; the others ABBA only. A cursor-based kernel-journal check around the runs must find no
new GPU fault line. Speed is recorded (two processes), never a gate on this identity experiment.
Scratch under /mnt/fast-ai/tmp/w21t_a.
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
MODELS = SOURCE.parents[1] / "src/models"
HEADER = MODELS / "deepseek41_unsloth_bal_decode.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
SCRATCH = Path("/mnt/fast-ai/tmp/w21t_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
# Fused ESIMD kernels -> expected (RC, WG_K) instantiations.
FUSED = {
    "EsimdQ8PStridedWoAKernel": {(rc, wk) for rc in (4, 8) for wk in (16, 20)},
    "EsimdQ6KXmxStridedWoAKernel": {(rc, wk) for rc in (4, 8) for wk in (2, 4, 16)},
    "EsimdQ8PDualQkvKernel": {(4, 20), (8, 20)},
    "EsimdQ8PDualShexpSwigluKernel": {(4, 20), (8, 20)},
}
FAMILIES = ("wo_a_q8p", "wo_a_q6k_xmx", "dual_qkv_q8p", "dual_shexp_swiglu_q8p")
ABBA_M = (1, 4, 6, 8)
PARITY_CASES = 96  # wo_a: (2 patterns + K=2560 + K=1280) x 8 M x 2 layouts; QKV, shexp: 2 patterns x 8 M
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=900):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def card4_env(directory):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK="4", ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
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
    found = {k: set() for k in FUSED}
    for row in out.splitlines():
        if "[zebin " not in row or "grf=None" in row:
            continue
        if not row.endswith("spill=0 priv=0 scratch=0"):
            raise AssertionError(f"spill/private/scratch in {row}")
        for name in FUSED:
            m = re.search(name + r"ILi(\d+)ELi(\d+)EE", row)
            if m:
                if "grf=128 " not in row:
                    raise AssertionError(f"fused kernel without 128 GRF: {row}")
                found[name].add((int(m[1]), int(m[2])))
    for name, want in FUSED.items():
        if found[name] != want:
            raise AssertionError(f"expected AOT {name} {sorted(want)}, found {sorted(found[name])}")
    kernels = sum(len(v) for v in found.values())
    print(f"AOT_ZEINFO_PASS fused_kernels={kernels} grf=128 spill=0 priv=0 scratch=0 bad_spills=0", flush=True)
    return kernels


def parse_abba(out):
    rows = re.findall(r"^ABBA family=([a-z0-9_]+) M=(\d+) slots=(\d+) passes=(\d+) rep=(\d+) A1_ns=(\d+) "
                      r"B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+)$", out, re.M)
    agg = {}
    for fam, m, slots, passes, _rep, a1, b1, b2, a2 in rows:
        m, slots, passes, a1, b1, b2, a2 = map(int, (m, slots, passes, a1, b1, b2, a2))
        if min(a1, b1, b2, a2) <= 0:
            raise AssertionError("nonpositive ABBA timing")
        a, b, n = agg.get((fam, m), (0, 0, 0))
        agg[(fam, m)] = (a + a1 + a2, b + b1 + b2, n + 2 * passes * slots)
    want = {(f, m) for f in FAMILIES for m in ABBA_M}
    if set(agg) != want or "ABBA_DONE failures=0" not in out:
        raise AssertionError(f"incomplete ABBA output: {sorted(set(agg))}")
    return agg


def check_parity(out):
    summary = re.search(r"GPU parity_cases=(\d+) exact_cases=(\d+) deterministic_cases=(\d+) "
                        r"row0_invariant_cases=(\d+) guards=(\d+) failures=0 max_abs_vs_fp64_random=(\S+) "
                        r"max_norm_vs_fp64=(\S+) swiglu_max_abs_vs_fp64_random=(\S+) swiglu_max_rel_vs_base=(\S+)", out)
    if not summary:
        raise AssertionError("missing GPU parity summary")
    cases, exact, det, inv, guards = map(int, summary.groups()[:5])
    if (cases, det, inv) != (PARITY_CASES,) * 3 or guards < 40:
        raise AssertionError(f"parity coverage: cases={cases} deterministic={det} invariant={inv} guards={guards}")
    parity = re.findall(r"^PARITY family=([a-z0-9_]+) K=(\d+) pattern=(\w+) M=(\d+) exact_vs_base=([01]) ", out, re.M)
    if len(parity) != PARITY_CASES:
        raise AssertionError(f"expected {PARITY_CASES} PARITY rows, got {len(parity)}")
    for fam, _k, _p, _m, ex in parity:
        if fam != "dual_shexp_swiglu_q8p" and ex != "1":
            raise AssertionError(f"{fam} not 0-ULP vs separate launches")
    must_exact = sum(fam != "dual_shexp_swiglu_q8p" for fam, *_ in parity)
    if float(summary[6]) > 1e-3 or float(summary[8]) > 1e-3 or float(summary[9]) > 1e-5:
        raise AssertionError("accuracy summary above tolerance")
    print(f"PARITY_PASS cases={cases} exact_vs_base={exact} (required {must_exact} projections 0-ULP) "
          f"deterministic={det} row0_invariant={inv} guards={guards} max_abs_vs_fp64_random={summary[6]} "
          f"max_norm_vs_fp64={summary[7]} swiglu_max_abs_vs_fp64_random={summary[8]} "
          f"swiglu_max_rel_vs_base={summary[9]}", flush=True)


def speed_table(runs):
    table = {}
    for fam in FAMILIES:
        for m in ABBA_M:
            speeds, times = [], []
            for agg in runs:
                a, b, n = agg[(fam, m)]
                speeds.append(a / b)
                times.append((a / n / 1000.0, b / n / 1000.0))
            table[(fam, m)] = speeds
            print(f"SPEEDUP family={fam} M={m} " + " ".join(
                f"run{i + 1}={s:.3f}x({t[0]:.1f}->{t[1]:.1f}us)" for i, (s, t) in enumerate(zip(speeds, times))) +
                f" min={min(speeds):.3f}x", flush=True)
    return table


class Wave21TUnslothBalDecode(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w21t-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax(self):
        env = scratch_env(self.root)
        run([ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE], env=env, cwd=self.root, timeout=600)
        run([ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only",
             "-Wno-pragma-once-outside-header", "-x", "c++", HEADER],
            env=env, cwd=self.root, timeout=600)
        print("SYNTAX_PASS bmg-g31 AOT target + Xe-LPG header", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        runs = int(os.environ.get("W21T_A_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21T_A_RUNS must be >= 2")
        exe = self.root / "w21t_a"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=1800)
        audit_aot(exe, self.root)
        cursor = journal_cursor()
        outputs = []
        try:
            for index in range(runs):
                print(f"W21T_A_PROCESS_RUN={index + 1}/{runs}", flush=True)
                outputs.append(run([exe, "--gpu" if index == 0 else "--gpu-abba"], env=card4_env(self.root),
                                   cwd=self.root, timeout=1800 if index == 0 else 1200))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn("Card 4 PCI 0000:a3:00.0", out)
        check_parity(outputs[0])
        speed_table([parse_abba(out) for out in outputs])
        print(f"W21T_A_GPU_PASS runs={runs} new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT build, .ze_info audit, parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
