#!/usr/bin/env python3
"""Wave-22B Track B: single-launch 0-ULP Q6_K engram_kv (25600 x 6144) prefill gate.

Offline (default): concurrent icpx -fsyntax-only -Werror for bmg-g31, Xe-LPG (B70_XE_LPG=1),
and host-only (B70_SHARED_HOST_ONLY=1), plus g++ host policy/validator runs (default,
B70_DSV41_LOSSLESS_ENGRAM_Q6K_PF=0, B70_DSV41_LOSSLESS_KQUANT_PF=0).

--gpu (Card 5 only): refuses while b70_engine runs; AOT bmg-g31 build, .ze_info audit
(grf=128, simd=16, 0 spill/private/scratch/per_thread_memory_buffers, slm<=16384),
0-ULP parity vs independent M=1 oracle, and two fresh --gpu-abba processes enforcing
selected <=> min_two_runs >= 1.05x with zero new GPU faults.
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
SCRATCH = Path("/mnt/fast-ai/tmp/w22b_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "5"
CARD_PCI = "0000:e3:00.0"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
PARITY_M = (9, 16, 32, 37, 64, 255, 256, 511, 512)
ABBA_M = (16, 32, 64, 256, 512)
PREFILL_KERNEL = "Dsv41LosslessQ6kPrefillKernel"
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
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
    env.pop("B70_DSV41_LOSSLESS_ENGRAM_Q6K_PF", None)
    env.pop("B70_DSV41_LOSSLESS_KQUANT_PF", None)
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
    data = Path(exe).read_bytes()
    found = 0
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if PREFILL_KERNEL not in name:
            continue
        info = block.split(b"\0", 1)[0].split(b"\n  - name:", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        grf = re.search(rb"\bgrf_count:\s*(\d+)", info)
        simd = re.search(rb"\bsimd_size:\s*(\d+)", info)
        sizes = [(k.decode(), int(v)) for k, v in
                 re.findall(rb"\b((?:spill|private|scratch)\w*?_size|slm_size):\s*(\d+)", info)]
        bad = [f"{k}={v}" for k, v in sizes if k != "slm_size" and v]
        if dict(sizes).get("slm_size", 0) > 16384:
            bad.append("slm_size>16384")
        if not grf or int(grf.group(1)) != 128 or not simd or int(simd.group(1)) != 16:
            raise AssertionError(f"bad grf/simd in .ze_info for {name}")
        if bad or b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"spill/private/scratch/PTMB in .ze_info for {name}: {bad}")
        found += 1
        print(f"ZEINFO kernel={name[:110]} grf=128 simd=16 spill=0 priv=0 scratch=0 "
              f"slm={dict(sizes).get('slm_size', 0)}", flush=True)
    if found < 1:
        raise AssertionError("missing Dsv41LosslessQ6kPrefillKernel .ze_info entry")


def check_parity(out):
    rows = re.findall(r"^PARITY family=q6k_engram path=(auto|single|legacy|direct) M=(\d+) pattern=(\d) "
                      r"memcmp=0 max_ulp_diff=0$", out, re.M)
    got = {(p, int(m), int(pat)) for p, m, pat in rows}
    want = {(("auto" if m >= 256 else "single"), m, pat) for m in PARITY_M for pat in range(4)}
    want |= {("legacy", 37, pat) for pat in range(4)}
    want |= {("direct", 255, pat) for pat in range(4)}
    if got != want or len(rows) != len(want):
        raise AssertionError(f"incomplete parity: missing={sorted(want - got)[:6]} extra={sorted(got - want)[:6]}")
    if "W22B_ENGRAM_GPU_PASS" not in out:
        raise AssertionError("GPU parity run did not pass")


def parse_abba(out):
    if "ABBA_DONE family=q6k_engram failures=0" not in out or "W22B_ENGRAM_ABBA_PASS" not in out:
        raise AssertionError("ABBA process did not finish")
    speed = {int(m): (float(a), float(b), float(s)) for m, a, b, s in
             re.findall(r"^SPEEDUP family=q6k_engram M=(\d+) slots=\d+ A_us=([\d.]+) B_us=([\d.]+) "
                        r"SPEEDUP=([\d.]+)x mismatches=0$", out, re.M)}
    policy = {int(m): int(sel) for m, sel in
              re.findall(r"^POLICY family=q6k_engram M=(\d+) single=([01]) min_m=256$", out, re.M)}
    if set(speed) != set(ABBA_M) or set(policy) != set(ABBA_M):
        raise AssertionError(f"incomplete ABBA: speed={len(speed)} policy={len(policy)}")
    return speed, policy


class Wave22BEngramQ6kPrefill(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22b-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22b_engram_host"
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
        for override in ({}, {"B70_DSV41_LOSSLESS_ENGRAM_Q6K_PF": "0"}, {"B70_DSV41_LOSSLESS_KQUANT_PF": "0"}):
            e = dict(env)
            e.pop("B70_DSV41_LOSSLESS_ENGRAM_Q6K_PF", None)
            e.pop("B70_DSV41_LOSSLESS_KQUANT_PF", None)
            e.update(override)
            out = run([host], env=e, cwd=self.root, timeout=60)
            self.assertRegex(out, r"CPU W22B engram host checks=\d+ failures=0")
        print(f"SYNTAX_PASS bmg-g31 + Xe-LPG + host-only, 3 env runs, wall={time.monotonic() - start:.1f}s", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-5 AOT build, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        engine = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True)
        self.assertNotEqual(engine.returncode, 0, f"b70_engine is running (pids {engine.stdout.split()})")
        exe = self.root / "w22b_engram"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=600)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for cmd in ["--gpu", "--gpu-abba", "--gpu-abba"]:
                outputs.append(run([exe, cmd], env=card_env(self.root), cwd=self.root, timeout=400))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn(f"pci={CARD_PCI}", out)
        check_parity(outputs[0])
        runs = [parse_abba(out) for out in outputs[1:]]
        for m in ABBA_M:
            lo = min(r[0][m][2] for r in runs)
            sel = runs[0][1][m]
            self.assertEqual(sel, runs[1][1][m])
            print(f"ENGRAM_ABBA M={m} run1={runs[0][0][m][2]:.4f}x run2={runs[1][0][m][2]:.4f}x min={lo:.4f}x sel={sel}",
                  flush=True)
            self.assertEqual(bool(sel), lo >= 1.05, f"policy mismatch at M={m}: sel={sel} min={lo:.4f}x")
        print("W22B_ENGRAM_ALL_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
