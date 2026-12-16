#!/usr/bin/env python3
"""Wave-21V Track A: Balanced Unsloth DSV41 decode FP16 hand-off + N_TILES = 2 gate.

Header: src/models/deepseek41_unsloth_bal_wo_sh_v3.hpp (wo_a_hf Q8_0_P / XMX-Q6_K, Q8_0_P / XMX-Q6_K GEMM nt2, dual
shexp + SwiGLU -> FP16).

Without --gpu: icpx -fsyntax-only -Werror of the test for the BMG AOT target, of the header for Xe-LPG, and g++ -O2
-Werror of the header with B70_SHARED_HOST_ONLY, then an explicit SKIPPED line for the GPU stage. With --gpu: a real
AOT build (ocloc bmg-g31), `audit_zeinfo.py <exe> .` (bad_spills=0 over every kernel in the image; every new
instantiation grf=128 spill=0 priv=0 scratch=0), then W21V_A_RUNS (>= 2) fresh processes on physical Card 4
(ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0, NEO 26.44): the first runs guards, parity (0-ULP vs the shipped launches,
row-0 M-invariance, determinism, FP16 hand-off chains 0-ULP + cos / max_abs) and the cold-DRAM 0/1/1/0 ABBA; the
others ABBA only. A cursor-based kernel-journal check around the runs must find no new GPU fault line. Speed is
recorded, never a gate. Scratch under /mnt/fast-ai/tmp/w21v_a.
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
ARCANE = SOURCE.parents[1]
MODELS = ARCANE / "src/models"
HEADER = MODELS / "deepseek41_unsloth_bal_wo_sh_v3.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
GXX = shutil.which("g++") or "g++"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
SCRATCH = Path("/mnt/fast-ai/tmp/w21v_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
# New ESIMD kernels -> expected template-argument tuples.
NEW = {
    "EsimdQ8PStridedWoAHfKernel": {(4, 16), (8, 16), (4, 20), (8, 20)},
    "EsimdQ6KXmxStridedWoAHfKernel": {(4, 16), (8, 16)},
    "EsimdQ8PGemmNt2Kernel": {(rc, wk, x) for rc in (4, 8) for wk in (4, 16, 20) for x in (0, 1)},
    "EsimdQ6KXmxGemmNt2Kernel": {(rc, wk, x) for rc in (4, 8) for wk in (4, 5) for x in (0, 1)},
    "EsimdQ8PDualShexpSwigluHfKernel": {(4, 20), (8, 20)},
}
FAMILIES = ("woab_q8p", "wo_b_nt2_f32_q8p", "woab_q6k_xmx", "shexp_down_q8p", "sh_down_nt2_f32_q8p",
            "output_q6k_xmx", "engram_kv_q6k_xmx")
ROWS = (1, 2, 4, 5, 6, 8)
# 2 x 8 wo_a/wo_b x 2 kernels + 8 x 2 shexp/sh_down + 6 GEMM shapes x 8
PARITY_CASES = 2 * 8 * 2 + 8 * 2 + 6 * 8
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=900, stdin=None):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout, input=stdin)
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
    found = {k: set() for k in NEW}
    rows = 0
    for row in out.splitlines():
        if "[zebin " not in row or "grf=None" in row:
            continue
        rows += 1
        if not row.endswith("spill=0 priv=0 scratch=0"):
            raise AssertionError(f"spill/private/scratch in {row}")
        for name in NEW:
            m = re.search(name + r"I((?:L[ib]\d+E)+)E", row)
            if m:
                if "grf=128 " not in row:
                    raise AssertionError(f"new kernel without 128 GRF: {row}")
                found[name].add(tuple(int(v) for v in re.findall(r"L[ib](\d+)E", m[1])))
    for name, want in NEW.items():
        if found[name] != want:
            raise AssertionError(f"expected AOT {name} {sorted(want)}, found {sorted(found[name])}")
    kernels = sum(len(v) for v in found.values())
    print(f"AOT_ZEINFO_PASS image_kernels={rows} new_esimd_instantiations={kernels} grf=128 spill=0 priv=0 scratch=0 "
          f"bad_spills=0", flush=True)
    for name in NEW:
        print(f"ZEINFO kernel={name} instantiations={sorted(found[name])} grf=128 spill=0 priv=0 scratch=0",
              flush=True)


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
    want = {(f, m) for f in FAMILIES for m in ROWS}
    if set(agg) != want or "ABBA_DONE failures=0" not in out:
        raise AssertionError(f"incomplete ABBA output: {sorted(set(agg))}")
    return agg


def check_parity(out):
    summary = re.search(r"GPU parity_cases=(\d+) exact_cases=(\d+) guards=(\d+) failures=0 chain_min_cos=(\S+) "
                        r"chain_max_abs=(\S+)", out)
    if not summary:
        raise AssertionError("missing GPU parity summary")
    cases, exact, guards = map(int, summary.groups()[:3])
    if cases != PARITY_CASES or exact != PARITY_CASES or guards < 40:
        raise AssertionError(f"parity coverage: cases={cases} exact={exact} guards={guards}")
    parity = re.findall(r"^PARITY family=(\S+) M=(\d+) .*exact_vs_base=1 row0_invariant=1 deterministic=1 failures=0$",
                        out, re.M)
    if len(parity) != PARITY_CASES:
        raise AssertionError(f"expected {PARITY_CASES} PARITY rows, got {len(parity)}")
    if float(summary[4]) < 0.999999 or float(summary[5]) > 1e-2:
        raise AssertionError("chain cos / max_abs out of tolerance")
    print(f"PARITY_PASS cases={cases} exact_0ulp={exact} guards={guards} chain_min_cos={summary[4]} "
          f"chain_max_abs={summary[5]}", flush=True)


def speed_table(runs):
    print("SPEEDUP_TABLE (A = shipped launches, B = v3; ratio = A_time / B_time, per process run)", flush=True)
    for fam in FAMILIES:
        for m in ROWS:
            speeds, times = [], []
            for agg in runs:
                a, b, n = agg[(fam, m)]
                speeds.append(a / b)
                times.append((a / n / 1000.0, b / n / 1000.0))
            print(f"SPEEDUP family={fam} M={m} " + " ".join(
                f"run{i + 1}={s:.3f}x({t[0]:.1f}->{t[1]:.1f}us)" for i, (s, t) in enumerate(zip(speeds, times))) +
                f" min={min(speeds):.3f}x", flush=True)


class Wave21VUnslothBalV3(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w21v-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax(self):
        env = scratch_env(self.root)
        run([ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE], env=env, cwd=self.root, timeout=600)
        run([ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only",
             "-Wno-pragma-once-outside-header", "-x", "c++", HEADER], env=env, cwd=self.root, timeout=600)
        run([GXX, *FLAGS, "-DB70_SHARED_HOST_ONLY", "-fsyntax-only", "-x", "c++", "-"], env=env, cwd=self.root,
            timeout=600, stdin=f'#include "{HEADER.name}"\nint main() {{ return 0; }}\n')
        print("SYNTAX_PASS bmg-g31 AOT test + Xe-LPG header + B70_SHARED_HOST_ONLY header (g++ -O2 -Werror)",
              flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        runs = int(os.environ.get("W21V_A_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21V_A_RUNS must be >= 2")
        exe = self.root / "w21v_a"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=1800)
        audit_aot(exe, self.root)
        cursor = journal_cursor()
        outputs = []
        try:
            for index in range(runs):
                print(f"W21V_A_PROCESS_RUN={index + 1}/{runs}", flush=True)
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
        print(f"W21V_A_GPU_PASS runs={runs} new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT build, .ze_info audit, parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
