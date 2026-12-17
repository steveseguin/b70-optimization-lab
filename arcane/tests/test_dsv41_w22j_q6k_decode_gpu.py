#!/usr/bin/env python3
"""Wave-22J Track B: 0-ULP Q6_K SLM decode & MultiRow<8,4> spill elimination gate."""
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
SCRATCH = Path("/mnt/fast-ai/tmp/w22j_b_test" if Path("/mnt/fast-ai").is_dir() else "/tmp/w22j_b_test")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "5"
ENV_FLAG = "B70_DSV41_LOSSLESS_Q6K_DEC_W22J"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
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
    env.pop(ENV_FLAG, None)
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
               LD_LIBRARY_PATH=os.pathsep.join(libs))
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
    seen, slm_k, bad = set(), 0, []
    found_mr84 = False
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if "Dsv41LosslessQ6k" not in name:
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
        if sizes.get("slm_size", 0) > 16384:
            problems.append(f"slm_size={sizes['slm_size']}>16384")
        if name not in seen:
            seen.add(name)
            if "Dsv41LosslessQ6kSlmDecodeKernel" in name:
                slm_k += 1
            if "Dsv41LosslessQ6kMultiRowKernelILi8ELi4EE" in name:
                found_mr84 = True
            if problems:
                bad.append(f"{name}: {problems}")
    if bad:
        raise AssertionError("W22J Q6K .ze_info failures:\n" + "\n".join(bad))
    if slm_k != 5 or not found_mr84:
        raise AssertionError(f"unexpected kernel counts: slm_k={slm_k} found_mr84={found_mr84}")
    print(f"ZEINFO_PASS q6k_kernels={len(seen)} slm_decode={slm_k} mr84_spill=0 grf=128 simd=16 spill=0 priv=0 scratch=0 ptmb=0",
          flush=True)


class Wave22JQ6kDecodeTests(unittest.TestCase):
    @unittest.skipIf(GPU, "offline syntax gates skipped during --gpu run")
    def test_syntax(self):
        with tempfile.TemporaryDirectory(prefix="w22j-q6k-syn-") as tmp:
            env = scratch_env(tmp)
            procs = [
                subprocess.Popen([ICPX, *FLAGS, *SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_bmg_g31", str(SOURCE)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True),
                subprocess.Popen([ICPX, *FLAGS, *SYCL, "-DB70_XE_LPG=1", "-Wno-unused-parameter",
                                  "-fsyntax-only", "-fsycl-targets=intel_gpu_mtl_u", str(SOURCE)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True),
                subprocess.Popen(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1",
                                  "-fsyntax-only", str(SOURCE)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True),
            ]
            for p in procs:
                out, _ = p.communicate(timeout=300)
                print(out, end="", flush=True)
                self.assertEqual(p.returncode, 0)
        print("SYNTAX_PASS bmg-g31 xe-lpg host-only", flush=True)

    @unittest.skipIf(GPU, "offline host policy checks skipped during --gpu run")
    def test_host_policy(self):
        with tempfile.TemporaryDirectory(prefix="w22j-q6k-host-") as tmp:
            exe_o2 = Path(tmp) / "host_o2"
            exe_asan = Path(tmp) / "host_asan"
            run(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", exe_o2], env=scratch_env(tmp))
            run(["g++", "-std=c++20", "-g", "-O1", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-DB70_SHARED_HOST_ONLY=1",
                 *include_flags(), SOURCE, "-o", exe_asan], env=scratch_env(tmp))
            for exe in (exe_o2, exe_asan):
                for val in (None, "0"):
                    env = scratch_env(tmp)
                    if val is not None:
                        env[ENV_FLAG] = val
                    out = run([exe], env=env)
                    self.assertIn("FAIL=0", out)

    @unittest.skipUnless(GPU, "use --gpu for Card 5 parity, .ze_info and ABBA gate")
    def test_gpu(self):
        if subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True).returncode == 0:
            raise AssertionError("refusing Card 5 GPU run while b70_engine is active")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        exe = SCRATCH / "w22j_q6k_gpu"
        env = card_env(SCRATCH)
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=env, timeout=600)
        audit_aot(exe)
        cursor = journal_cursor()
        try:
            out_p = run([exe, "--parity"], env=env, timeout=600)
            self.assertIn("W22J_Q6K_PARITY_PASS", out_p)
            runs = []
            for r in (1, 2):
                out_a = run([exe, "--abba", "--run", str(r)], env=env, timeout=600)
                self.assertIn(f"ABBA_DONE run={r} cells=5 failures=0", out_a)
                parsed = {}
                for cell, sp in re.findall(rf"^ABBA run={r} cell=(\S+) .*? SPEEDUP=([\d.]+)x memcmp=0$", out_a, re.M):
                    parsed[cell] = float(sp)
                self.assertEqual(set(parsed), {"dual_qkv", "woa_m2", "woa_m4", "woa_m6", "woa_m8"})
                runs.append(parsed)
        finally:
            faults = [l for l in journal("--after-cursor", cursor).splitlines() if FAULTS.search(l)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        for cell in ("dual_qkv", "woa_m2", "woa_m4", "woa_m6", "woa_m8"):
            self.assertGreaterEqual(min(runs[0][cell], runs[1][cell]), 1.05,
                                    f"{cell} below 1.05x: {runs[0][cell]:.4f}x / {runs[1][cell]:.4f}x")
        print("W22J_Q6K_GPU_ALL_PASS", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
