#!/usr/bin/env python3
"""Wave-21Y Track A: single-launch 0-ULP Q8_0 prefill (M > 8) for DeepSeek-V4.1-Flash-1214.

Offline (default, well under 20 s): concurrent icpx -fsyntax-only -Werror for the bmg-g31 AOT target, Xe-LPG
(B70_XE_LPG=1) and host-only (B70_SHARED_HOST_ONLY=1), plus the host-only validator/policy checks built with g++.

--gpu (Card 4 only): refuses while b70_engine runs; AOT bmg-g31 build with -fp-model=precise -ffp-contract=off
-foffload-fp32-prec-div -foffload-fp32-prec-sqrt; .ze_info audit of every Dsv41LosslessQ8PrefillKernel (grf 128,
simd 16, no spill / private / scratch, execution_env private_size absent or 0); one --gpu process (independent M = 1
oracle == shipped M = 1 launchers, memcmp == 0 parity over 6 families x 10 M x 4 patterns, guards); two fresh
--gpu-abba processes (cold >= 256 MiB weight ring, A = M = 8 slices, B = single launch); the policy may only select
cells whose min speedup over both processes is >= 1.05x; zero new GPU faults in the kernel journal.

  ZE_AFFINITY_MASK=4 timeout 300 bash arcane/scripts/run_neo2644.sh \\
      python3 -B arcane/tests/test_dsv41_w21y_lossless_q8_prefill_gpu.py --gpu
Scratch: /mnt/fast-ai/tmp/w21y_a.
"""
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
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = SOURCE.parents[1] / "src/models"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = Path("/mnt/fast-ai/tmp/w21y_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "4"
CARD_PCI = "0000:a3:00.0"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
FAMILIES = ("wq_b", "wo_b", "sh_down", "wo_a", "shexp", "dual_qkv")
PARITY_M = (9, 16, 17, 32, 37, 64, 255, 256, 511, 512)
ABBA_M = (9, 16, 32, 64, 128, 256, 512)
PREFILL_KERNEL = "Dsv41LosslessQ8PrefillKernel"
EXPECTED_PREFILL = 4  # one instantiation per family
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=600):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def card_env(directory):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK=CARD, ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
    env.pop("B70_DSV41_LOSSLESS_Q8_PF", None)
    env.pop("B70_VERIFY_CHUNK", None)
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


def audit_aot(exe):
    """Every prefill kernel: grf 128, simd 16, and no spill / private / scratch anywhere in its .ze_info."""
    data = Path(exe).read_bytes()
    found = {}
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if PREFILL_KERNEL not in name:
            continue
        info = block.split(b"\0", 1)[0].split(b"\n  - name:", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        grf = re.search(rb"\bgrf_count:\s*(\d+)", info)
        simd = re.search(rb"\bsimd_size:\s*(\d+)", info)
        priv = re.search(rb"\bprivate_size:\s*(\d+)", info)
        sizes = [(k.decode(), int(v)) for k, v in
                 re.findall(rb"\b((?:spill|private|scratch)\w*?_size|slm_size):\s*(\d+)", info)]
        bad = [f"{k}={v}" for k, v in sizes if k != "slm_size" and v]
        if not grf or int(grf.group(1)) != 128 or not simd or int(simd.group(1)) != 16:
            raise AssertionError(f"bad grf/simd in .ze_info for {name}")
        if bad or b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"spill/private/scratch in .ze_info for {name}: {bad}")
        slm = dict(sizes).get("slm_size", 0)
        found[name] = slm
        print(f"ZEINFO kernel={name[:110]} grf=128 simd=16 spill=0 private_mem=0 "
              f"execution_env.private_size={int(priv.group(1)) if priv else 0} scratch=0 slm={slm}", flush=True)
    if len(found) != EXPECTED_PREFILL:
        raise AssertionError(f"expected {EXPECTED_PREFILL} prefill .ze_info entries, found {len(found)}")
    print(f"AOT_ZEINFO_PASS prefill_kernels={len(found)} grf=128 simd=16 spill=0 priv=0 scratch=0", flush=True)


def check_parity(out):
    rows = re.findall(r"^PARITY family=(\w+) path=(single|legacy|direct) M=(\d+) pattern=(\d) memcmp=0 "
                      r"max_ulp_diff=0$", out, re.M)
    got = {(f, p, int(m), int(pat)) for f, p, m, pat in rows}
    want = {(f, "single", m, pat) for f in FAMILIES for m in PARITY_M for pat in range(4)}
    want |= {(f, "legacy", 37, pat) for f in FAMILIES for pat in range(4)}
    want |= {(f, "direct", 255, pat) for f in FAMILIES for pat in range(4)}
    if got != want or len(rows) != len(want):
        raise AssertionError(f"incomplete parity: missing={sorted(want - got)[:8]} extra={sorted(got - want)[:8]}")
    oracle = re.findall(r"^ORACLE family=(\w+) pattern=(\d) tokens=512 shipped_m1_memcmp=0$", out, re.M)
    if len(oracle) != len(FAMILIES) * 4:
        raise AssertionError("missing oracle == shipped M=1 checks")
    guards = re.search(r"^GUARDS rejected=(\d+) canary_intact=1$", out, re.M)
    if not guards or int(guards.group(1)) < 30:
        raise AssertionError("missing guard summary")
    if "W21Y_GPU_PASS" not in out:
        raise AssertionError("GPU process did not pass")
    print(f"PARITY_PASS cases={len(rows)} oracle_checks={len(oracle)} guards={guards.group(1)} memcmp=0", flush=True)


def parse_abba(out):
    if not re.search(r"^ABBA_DONE families=6 failures=0$", out, re.M) or "W21Y_ABBA_PASS" not in out:
        raise AssertionError("ABBA process did not finish")
    speed = {}
    for fam, m, a, b, s in re.findall(r"^SPEEDUP family=(\w+) M=(\d+) slots=\d+ A_us=([\d.]+) B_us=([\d.]+) "
                                      r"SPEEDUP=([\d.]+)x mismatches=0$", out, re.M):
        speed[(fam, int(m))] = (float(a), float(b), float(s))
    policy = {(fam, int(m)): int(sel) for fam, m, sel in
              re.findall(r"^POLICY family=(\w+) M=(\d+) single=([01]) min_m=\d+$", out, re.M)}
    want = {(f, m) for f in FAMILIES for m in ABBA_M}
    if set(speed) != want or set(policy) != want:
        raise AssertionError(f"incomplete ABBA: speed={len(speed)} policy={len(policy)}")
    return speed, policy


def speed_table(runs):
    failures, missed, selected = [], [], []
    for fam in FAMILIES:
        for m in ABBA_M:
            speeds = [run[0][(fam, m)][2] for run in runs]
            sel = {run[1][(fam, m)] for run in runs}
            if len(sel) != 1:
                raise AssertionError(f"policy changed between processes for {fam} M={m}")
            sel = sel.pop()
            lo = min(speeds)
            a_us = sum(run[0][(fam, m)][0] for run in runs) / len(runs)
            b_us = sum(run[0][(fam, m)][1] for run in runs) / len(runs)
            print(f"SPEEDUP_TABLE family={fam} M={m} sliced_us={a_us:.1f} single_us={b_us:.1f} " +
                  " ".join(f"run{i + 1}={s:.4f}x" for i, s in enumerate(speeds)) +
                  f" min={lo:.4f}x selected={sel}", flush=True)
            if sel and lo < 1.05:
                failures.append(f"{fam} M={m} selected at min {lo:.4f}x")
            if not sel and lo >= 1.05:
                missed.append(f"{fam} M={m} {lo:.4f}x")
            if sel:
                selected.append(lo)
    for item in missed:
        print(f"NOT_SELECTED_WIN {item}", flush=True)
    if failures:
        raise AssertionError("policy selects cells below 1.05x: " + "; ".join(failures))
    print(f"ABBA_PASS runs={len(runs)} selected_cells={len(selected)} "
          f"selected_min_speedup={min(selected, default=0.0):.4f}x", flush=True)


class Wave21YLosslessQ8Prefill(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w21y-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w21y_host"
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            "xe-lpg": [ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE],
            "host-only": [ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", SOURCE],
            "host-run": ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host],
        }
        start = time.monotonic()
        procs = {k: subprocess.Popen([str(c) for c in v], env=env, cwd=self.root, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for k, v in jobs.items()}
        failed = []
        for key, proc in procs.items():
            out, _ = proc.communicate(timeout=300)
            if proc.returncode:
                print(out, end="", flush=True)
                failed.append(key)
        self.assertEqual(failed, [])
        out = run([host], env=env, cwd=self.root, timeout=60)
        self.assertRegex(out, r"CPU W21Y host checks=\d+ failures=0")
        print(f"SYNTAX_PASS bmg-g31 + Xe-LPG + host-only, host checks run, wall={time.monotonic() - start:.1f}s",
              flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        engine = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True)
        self.assertNotEqual(engine.returncode, 0, f"b70_engine is running (pids {engine.stdout.split()})")
        runs = int(os.environ.get("W21Y_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21Y_RUNS must be >= 2")
        exe = self.root / "w21y_a"
        start = time.monotonic()
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=900)
        print(f"AOT_BUILD_S={time.monotonic() - start:.1f}", flush=True)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for index, command in enumerate(["--gpu"] + ["--gpu-abba"] * runs):
                print(f"W21Y_PROCESS_RUN={index + 1}/{runs + 1} command={command}", flush=True)
                outputs.append(run([exe, command], env=card_env(self.root), cwd=self.root, timeout=150))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn(f"pci={CARD_PCI}", out)
        check_parity(outputs[0])
        speed_table([parse_abba(out) for out in outputs[1:]])
        print(f"W21Y_A_GPU_PASS runs={runs} new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
