#!/usr/bin/env python3
"""Wave-21N Track A: Balanced Q5_K dual shared-expert (gate + up + SwiGLU) prefill V6 gate.

Stages: icpx -fsyntax-only -Werror for Xe2 BMG and Xe-LPG; g++ -DB70_SHARED_HOST_ONLY build and CPU run;
with --gpu, a real AOT (ocloc bmg-g31) build, the .ze_info audit (every V6 dual kernel grf=128 simd=1
spill=0 priv=0 scratch=0), then two independent Card-4 processes (accuracy, act_sx exactness,
identity, negative I/O, WN screen, cold rotational A B B A vs V4) with a kernel-journal fault check
around each. Physical Card 4 only (ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0, NEO 26.44 user-space
driver). Scratch under /tmp/w21n_a. Without --gpu the GPU stage prints an explicit SKIPPED line.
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
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
HEADER = SOURCE.parents[1] / "src/models/deepseek41_q5k_dual_shexp_v6.hpp"
MODELS = SOURCE.parents[1] / "src/models"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
GXX = shutil.which("g++") or "g++"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
SCRATCH = Path("/tmp/w21n_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
KERNEL = "EsimdDsv41Q5KDualShexpV6Kernel"
WNS = (2, 4, 8)
GATE = 1.12
MIN_RUNS = 2
RAW_RUNS = os.environ.get("W21N_A_RUNS", str(MIN_RUNS))
SMOKE = os.environ.get("W21N_A_SMOKE") == "1"
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def parse_run_count(raw):
    """Parse W21N_A_RUNS strictly as an integer."""
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"invalid W21N_A_RUNS={raw!r}") from exc


def validate_run_count(runs, *, smoke=False):
    """Reject fewer than two runs for the release gate before any AOT or GPU work."""
    runs = parse_run_count(runs)
    if smoke:
        if runs != 1:
            raise AssertionError(f"W21N_A_SMOKE=1 requires W21N_A_RUNS=1 (got {runs}); release gate requires >={MIN_RUNS}")
        return runs
    if runs < MIN_RUNS:
        raise AssertionError(
            f"Wave-21N release gate requires W21N_A_RUNS>={MIN_RUNS} independent processes (got {runs}; "
            "set W21N_A_SMOKE=1 with W21N_A_RUNS=1 for a non-gate smoke run)"
        )
    return runs


def evaluate_gate_results(results, required_runs=MIN_RUNS, gate=GATE):
    """Verify multi-process config agreement before checking kernel-only gate thresholds."""
    if len(results) < max(MIN_RUNS, required_runs):
        raise AssertionError(
            f"expected at least {max(MIN_RUNS, required_runs)} independent runs, got {len(results)}"
        )
    expected_cfg = results[0][0]
    if sorted(expected_cfg) != [256, 512]:
        raise AssertionError(f"run 1 missing M=256/512 configs: {expected_cfg!r}")
    for index, (cfg, speed, _) in enumerate(results, 1):
        if sorted(cfg) != [256, 512] or sorted(speed) != [256, 512]:
            raise AssertionError(f"run {index} missing M=256/512 metrics: cfg={cfg!r} speed={speed!r}")
        if cfg != expected_cfg:
            raise AssertionError(
                f"selected config mismatch in run {index}: {cfg!r} != run 1 {expected_cfg!r}"
            )
    summary = {}
    for m in (256, 512):
        speeds = [r[1][m] for r in results]
        stages = [r[2].get(m) for r in results]
        both = all(s >= gate for s in speeds)
        if expected_cfg[m] and not both:
            raise AssertionError(f"cfg enables M={m} but kernel-only speedups {speeds} miss {gate}x")
        summary[m] = {"cfg": expected_cfg[m], "speeds": speeds, "stages": stages, "both": both}
    return summary


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True, text=True, timeout=60)
    if run.returncode:
        raise AssertionError(f"cannot read kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


def kernel_journal_cursor():
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not cursor:
        raise AssertionError("missing kernel journal cursor")
    return cursor


def new_kernel_faults(cursor):
    return [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]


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
               LD_LIBRARY_PATH=os.pathsep.join(libs))
    return env


def audit_aot(exe, directory):
    out = run([sys.executable, "-I", AUDIT.resolve(), exe, KERNEL], env=scratch_env(directory), cwd=directory)
    if not re.search(r"\bbad_spills=0\b", out):
        raise AssertionError("audit_zeinfo.py reported spills")
    rows = [line for line in out.splitlines() if "[zebin " in line and KERNEL in line and "grf=None" not in line]
    found = set()
    for row in rows:
        if "grf=128 simd=1 spill=0 priv=0 scratch=0" not in row:
            raise AssertionError(f"bad .ze_info execution env: {row}")
        m = re.search(KERNEL + r"ILi(\d+)EE", row)
        if m:
            found.add(int(m.group(1)))
    if found != set(WNS):
        raise AssertionError(f"expected AOT V6 dual kernels WN={WNS}, found {sorted(found)} in {len(rows)} rows")
    print(f"AOT_ZEINFO_PASS kernels={len(rows)} WN={sorted(found)} grf=128 simd=1 spill=0 priv=0 scratch=0 "
          "bad_spills=0", flush=True)


def check_run(tc, out, index):
    tc.assertRegex(out, r"Card 4 PCI 0000:a3:00\.0 W21N_A=1")
    tc.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
    cos = re.search(r"MIN_COS_V6=([0-9.]+)", out)
    tc.assertIsNotNone(cos)
    assert cos is not None
    tc.assertGreaterEqual(float(cos.group(1)), 0.99995)
    counts = re.search(r"SX_EXACT (\d+)/(\d+) FINITE (\d+)/(\d+) TAIL (\d+)/(\d+) IDENTITY (\d+)/(\d+) "
                       r"DETERMINISM (\d+)/(\d+) NEGATIVE (\d+)/(\d+)", out)
    tc.assertIsNotNone(counts)
    assert counts is not None
    for ok, total in zip(counts.groups()[::2], counts.groups()[1::2]):
        tc.assertEqual(ok, total)
        tc.assertGreater(int(total), 0)
    cfg = {int(m): int(c) for m, c in re.findall(r"^CFG M=(\d+) cfg=(\d+)", out, re.M)}
    tc.assertEqual(sorted(cfg), [256, 512])
    speed = {int(m): float(s) for m, s in re.findall(r"^SPEEDUP_M(\d+)=([0-9.]+)", out, re.M)}
    stage = {int(m): float(s) for m, s in re.findall(r"^SPEEDUP_M\d+=[0-9.]+ STAGE_SPEEDUP_M(\d+)=([0-9.]+)", out,
                                                     re.M)}
    tc.assertEqual(sorted(speed), [256, 512])
    print(f"RUN{index} SPEEDUP_M256={speed[256]:.4f} SPEEDUP_M512={speed[512]:.4f} "
          f"STAGE_M256={stage.get(256, float('nan')):.4f} STAGE_M512={stage.get(512, float('nan')):.4f} "
          f"MIN_COS_V6={float(cos.group(1)):.9f}", flush=True)
    return cfg, speed, stage


class DeepSeek41Wave21NTrackATests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="case-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax_bmg(self):
        run([ICPX, *FLAGS, *SYCL, *AOT, "-DTEST_GPU_MODE", "-fsyntax-only", SOURCE], env=scratch_env(self.root),
            cwd=self.root)
        print("XE2_BMG_SYNTAX_OK", flush=True)

    def test_syntax_xe_lpg(self):
        run([ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-DTEST_GPU_MODE", "-fsyntax-only",
             SOURCE], env=scratch_env(self.root), cwd=self.root)
        print("XELPG_SYNTAX_OK", flush=True)

    def test_host_only(self):
        exe = self.root / "host"
        run([GXX, *FLAGS, "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off", SOURCE, "-o", exe],
            env=scratch_env(self.root), cwd=self.root)
        out = run([exe], env=scratch_env(self.root), cwd=self.root, timeout=60)
        self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")
        print("HOST_ONLY_GXX_OK", flush=True)

    @staticmethod
    def result(cfg=(21, 22), speeds=(1.12, 1.25)):
        return dict(zip((256, 512), cfg)), dict(zip((256, 512), speeds)), {}

    def test_gate_rejects_fewer_than_two_runs_before_aot_or_gpu(self):
        for bad in ("0", "1", "-1", "abc"):
            with self.assertRaises(AssertionError):
                validate_run_count(bad, smoke=False)
        with self.assertRaises(AssertionError):
            validate_run_count(2, smoke=True)
        for results in ([], [self.result()]):
            with self.subTest(count=len(results)):
                with self.assertRaisesRegex(AssertionError, "at least 2 independent runs"):
                    evaluate_gate_results(results)

        # Verify test_gpu fails closed on 0 or 1 runs before invoking AOT compile or Card-4 subprocesses.
        from unittest import mock
        for bad in ("0", "1"):
            with mock.patch.object(sys.modules[__name__], "RAW_RUNS", bad), \
                 mock.patch.object(sys.modules[__name__], "SMOKE", False), \
                 mock.patch.object(sys.modules[__name__], "AUDIT", self.root / "missing_audit.py"), \
                 mock.patch("subprocess.run") as sp_run:
                with self.assertRaisesRegex(AssertionError, "W21N_A_RUNS>=2"):
                    self._run_gpu_gate()
                sp_run.assert_not_called()

    def test_gate_rejects_second_process_config_mismatch_even_above_threshold(self):
        for cfg in ((0, 22), (21, 0), (21, 23)):
            with self.subTest(config=cfg):
                with self.assertRaisesRegex(AssertionError, "selected config mismatch in run 2"):
                    evaluate_gate_results([self.result(), self.result(cfg=cfg)])

    def test_gate_exact_threshold_and_valid_repeated_configs(self):
        exact = [
            ({256: 21, 512: 22}, {256: GATE, 512: GATE}, {256: 1.10, 512: 1.10}),
            ({256: 21, 512: 22}, {256: 1.7251, 512: 1.3178}, {256: 1.6774, 512: 1.2836}),
        ]
        summary = evaluate_gate_results(exact)
        self.assertTrue(summary[256]["both"] and summary[512]["both"])

    def test_rejects_enabled_shape_just_below_gate_in_either_process(self):
        valid = self.result()
        for speeds in ((1.1199, 1.25), (1.25, 1.1199)):
            slower = self.result(speeds=speeds)
            for results in ([valid, slower], [slower, valid]):
                with self.subTest(results=results):
                    with self.assertRaisesRegex(AssertionError, r"miss 1\.12x"):
                        evaluate_gate_results(results)

    def test_accepts_exact_gate_and_leaves_disabled_shape_unaffected(self):
        exact = self.result(cfg=(21, 0), speeds=(1.12, 1.0))
        summary = evaluate_gate_results([exact, exact])
        self.assertTrue(summary[256]["both"])
        self.assertFalse(summary[512]["both"])

    @unittest.skipUnless(GPU, "SKIPPED GPU stage (use --gpu; physical Card 4 only)")
    def test_gpu(self):
        self._run_gpu_gate()

    def _run_gpu_gate(self):
        runs = validate_run_count(RAW_RUNS, smoke=SMOKE)
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        exe = self.root / "dual_v6"
        env = card4_env(self.root)
        run([ICPX, *FLAGS, *SYCL, *AOT, "-DTEST_GPU_MODE", SOURCE, "-o", exe], env=env, cwd=self.root, timeout=1800)
        audit_aot(exe, self.root)
        results = []
        for index in range(1, runs + 1):
            cursor = kernel_journal_cursor()
            print(f"RUN{index} KERNEL_JOURNAL_CURSOR={cursor}", flush=True)
            try:
                out = subprocess.run([str(exe), "--gpu"], env=env, cwd=self.root, text=True,
                                     stdout=subprocess.PIPE, timeout=1800)
                print(out.stdout, end="", flush=True)
            finally:
                faults = new_kernel_faults(cursor)
                for line in faults:
                    print("FAULT:", line, flush=True)
                print(f"RUN{index} NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [], "new GPU fault lines in the kernel journal")
            out.check_returncode()
            results.append(check_run(self, out.stdout, index))
        if SMOKE:
            cfg, speed, stage = results[0]
            for m in (256, 512):
                print(f"SMOKE_ONLY M={m} cfg={cfg[m]} kernel_only={speed[m]:.4f} "
                      f"stage={'n/a' if stage.get(m) is None else f'{stage[m]:.4f}'} "
                      "(release gate NOT evaluated)", flush=True)
            print("NEW_GPU_FAULTS=0", flush=True)
            self.skipTest(f"SMOKE_ONLY: 1-run smoke completed; release gate requires W21N_A_RUNS>={MIN_RUNS}")
        summary = evaluate_gate_results(results, required_runs=runs, gate=GATE)
        for m in (256, 512):
            row = summary[m]
            speeds = row["speeds"]
            stages = row["stages"]
            print(f"GATE M={m} cfg={row['cfg']} kernel_only={','.join(f'{s:.4f}' for s in speeds)} "
                  f"stage={','.join('n/a' if s is None else f'{s:.4f}' for s in stages)} "
                  f"both>={GATE}={'yes' if row['both'] else 'no'} enabled={'yes' if row['cfg'] else 'no'}", flush=True)
        print("NEW_GPU_FAULTS=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage (use --gpu; physical Card 4 only)", flush=True)
    unittest.main(verbosity=2)
