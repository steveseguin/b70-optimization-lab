#!/usr/bin/env python3
"""Wave-22L Track B: Q5_K/shexp SLM decode 0-ULP and cold-DRAM ABBA gate."""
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
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = Path("/mnt/fast-ai/tmp/w22l_b" if Path("/mnt/fast-ai/tmp").is_dir() else "/tmp/w22l_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "5"
ENV_FLAG = "B70_DSV41_LOSSLESS_Q5K_W22L"
PROMOTED_DECODE = {("wo_b", 8), ("sh_down", 8)}
PROMOTED_KERNELS = 1  # Both shapes use Dsv41LosslessQ5kSlmDecodeKernel<0, 8, 2, 32>.
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
         "-DB70_DSV41_KQUANT_PF_STANDALONE", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, timeout=1200):
    out = subprocess.run([str(c) for c in cmd], env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    env.pop(ENV_FLAG, None)
    return env


def card_env(directory):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK=CARD, ONEAPI_DEVICE_SELECTOR="level_zero:0",
               ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", B70_XMX_PREFILL="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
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
    seen, slm, bad = set(), set(), []
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if "Dsv41Lossless" not in name:
            continue
        info = block.split(b"\0", 1)[0].split(b"\n  - name:", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        grf = re.search(rb"\bgrf_count:\s*(\d+)", info)
        simd = re.search(rb"\bsimd_size:\s*(\d+)", info)
        sizes = {k.decode(): int(v) for k, v in
                 re.findall(rb"\b((?:spill|private|scratch)\w*?_size|slm_size):\s*(\d+)", info)}
        problems = [f"{k}={v}" for k, v in sizes.items() if k != "slm_size" and v]
        if not grf or int(grf.group(1)) != 128:
            problems.append(f"grf={grf.group(1).decode() if grf else None}")
        if not simd or int(simd.group(1)) != 16:
            problems.append(f"simd={simd.group(1).decode() if simd else None}")
        if b"per_thread_memory_buffers:" in info:
            problems.append("per_thread_memory_buffers")
        if sizes.get("slm_size", 0) > 8192:
            problems.append(f"slm_size={sizes['slm_size']}>8192")
        if name not in seen:
            seen.add(name)
            if "SlmDecodeKernel" in name:
                slm.add(name)
            if problems:
                bad.append(f"{name}: {problems}")
    if bad:
        raise AssertionError("W22L .ze_info failures:\n" + "\n".join(bad))
    if len(slm) != PROMOTED_KERNELS:
        raise AssertionError(f"dead/missing SLM kernels: emitted={len(slm)} promoted={PROMOTED_KERNELS}")
    print(f"ZEINFO_PASS lossless_kernels={len(seen)} w22l_slm={len(slm)} "
          "grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0 slm<=8192", flush=True)


def parse_abba(out, run):
    if f"ABBA_DONE run={run} failures=0" not in out:
        raise AssertionError("incomplete ABBA process")
    rows = re.findall(rf"^ABBA run={run} cell=(\S+) M=(\d+) slots=(\d+) ring_MiB=([\d.]+) "
                      rf"A1_ns=(\d+) B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+) SPEEDUP=([\d.]+)x memcmp=0$", out, re.M)
    parsed = {(cell, int(m)): float(speed) for cell, m, _slots, _ring, _a1, _b1, _b2, _a2, speed in rows}
    if set(parsed) != PROMOTED_DECODE:
        raise AssertionError(f"ABBA cells missing={sorted(PROMOTED_DECODE - set(parsed))} extra={sorted(set(parsed) - PROMOTED_DECODE)}")
    for _cell, _m, slots, ring, *_rest in rows:
        if int(slots) < 2 or float(ring) < 256.0:
            raise AssertionError("cold ring below 256 MiB")
    return parsed


class Wave22LQ5kShexpDecodeTests(unittest.TestCase):
    @unittest.skipIf(GPU, "offline syntax gates skipped during --gpu run")
    def test_syntax(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="syntax-", dir=SCRATCH) as tmp:
            env = scratch_env(tmp)
            procs = [
                subprocess.Popen([ICPX, *FLAGS, *SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_bmg_g31", str(SOURCE)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True),
                subprocess.Popen([ICPX, *FLAGS, *SYCL, "-DB70_XE_LPG=1", "-Wno-unused-parameter",
                                  "-fsyntax-only", "-fsycl-targets=intel_gpu_mtl_u", str(SOURCE)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True),
                subprocess.Popen(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1",
                                  "-fsyntax-only", str(SOURCE)], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True),
            ]
            for p in procs:
                out, _ = p.communicate(timeout=300)
                print(out, end="", flush=True)
                self.assertEqual(p.returncode, 0)
        print("SYNTAX_PASS bmg-g31 xe-lpg host-only standalone", flush=True)

    @unittest.skipIf(GPU, "offline host policy checks skipped during --gpu run")
    def test_host_policy(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="host-", dir=SCRATCH) as tmp:
            exe_o2 = Path(tmp) / "host_o2"
            exe_asan = Path(tmp) / "host_asan"
            run(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", exe_o2],
                env=scratch_env(tmp))
            run(["g++", "-std=c++20", "-g", "-O1", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-DB70_SHARED_HOST_ONLY=1",
                 "-DB70_DSV41_KQUANT_PF_STANDALONE", *include_flags(), SOURCE, "-o", exe_asan],
                env=scratch_env(tmp))
            for exe in (exe_o2, exe_asan):
                for val in (None, "0"):
                    env = scratch_env(tmp)
                    if val is not None:
                        env[ENV_FLAG] = val
                    out = run([exe], env=env, timeout=60)
                    self.assertIn("FAIL=0", out)

    @unittest.skipUnless(GPU, "use --gpu for Card 5 AOT, parity, ABBA and journal gate")
    def test_gpu(self):
        if subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True).returncode == 0:
            raise AssertionError("refusing Card 5 GPU run while b70_engine is active")
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        exe = SCRATCH / "w22l_q5k_shexp_gpu"
        env = card_env(SCRATCH)
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=env, timeout=900)
        audit_aot(exe)
        cursor = journal_cursor()
        runs = []
        try:
            out = run([exe, "--parity"], env=env, timeout=1200)
            self.assertIn("W22L_Q5K_PARITY_PASS", out)
            self.assertEqual(len(re.findall(r"^PARITY ", out, re.M)), 140)
            self.assertEqual(len(re.findall(r"^PARITY .* direct=1 ", out, re.M)), 6 * len(PROMOTED_DECODE))
            env_off = dict(env)
            env_off[ENV_FLAG] = "0"
            out_off = run([exe, "--parity"], env=env_off, timeout=1200)
            self.assertIn("W22L_Q5K_PARITY_PASS", out_off)
            self.assertEqual(len(re.findall(r"^PARITY ", out_off, re.M)), 40)
            # Direct candidate checks remain enabled; public_decode must use the fallback.
            self.assertEqual(len(re.findall(r"^PARITY .* direct=1 ", out_off, re.M)), len(PROMOTED_DECODE))
            for run_id in (1, 2):
                out = run([exe, "--abba", "--run", str(run_id)], env=env, timeout=1200)
                runs.append(parse_abba(out, run_id))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
            self.assertEqual(faults, [])
        print("PROMOTION_TABLE threshold=min(run1,run2)>=1.05x", flush=True)
        for key in sorted(PROMOTED_DECODE):
            a, b = runs[0][key], runs[1][key]
            lo = min(a, b)
            print(f"PROMOTE cell={key[0]} M={key[1]} run1={a:.4f}x run2={b:.4f}x min={lo:.4f}x", flush=True)
            self.assertGreaterEqual(lo, 1.05, f"promoted cell {key} fell below 1.05x: {lo:.4f}x")
        print("W22L_Q5K_SHEXP_GPU_ALL_PASS", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, parity and ABBA require --gpu", flush=True)
    unittest.main(verbosity=2)
