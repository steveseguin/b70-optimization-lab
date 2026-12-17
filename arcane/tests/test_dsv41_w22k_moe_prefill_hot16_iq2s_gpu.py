#!/usr/bin/env python3
"""Wave-22K Track A: 0-ULP IQ2_S hot12 + all-format hot16 routed-MoE prefill gate."""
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
SCRATCH = Path("/mnt/fast-ai/tmp/w22k_a" if Path("/mnt/fast-ai").is_dir() else "/tmp/w22k_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "4"
ENV_FLAGS = ("B70_DSV41_LOSSLESS_HITS_W22K", "B70_DSV41_LOSSLESS_HITS_W22J", "B70_DSV41_LOSSLESS_HITS_PF_HOT8")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(),
         f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
PREEXISTING = {"_ZTSN3b7026Dsv41GateUpClampHitsKernelILj11ELi3EEE"}
W22K_SLM_CAP = 24576
THRESHOLD = 1.05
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
    for flag in ENV_FLAGS:
        env.pop(flag, None)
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
    seen, w22k_k, bad = set(), 0, []
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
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
        is_w22k = "RoutedHotW22KKernel" in name
        cap = W22K_SLM_CAP if is_w22k else 16384
        if (is_w22k or "Prefill" in name) and sizes.get("slm_size", 0) > cap:
            problems.append(f"slm_size={sizes['slm_size']}>{cap}")
        if name not in seen:
            seen.add(name)
            if is_w22k:
                w22k_k += 1
                print(f"ZEINFO {name[:120]} grf=128 simd=16 spill=0 priv=0 scratch=0 ptmb=0 "
                      f"slm={sizes.get('slm_size', 0)}", flush=True)
            if problems and name not in PREEXISTING:
                bad.append(f"{name}: {problems}")
    if bad:
        raise AssertionError("W22K MoE prefill .ze_info failures:\n" + "\n".join(bad))
    # Forced gate: hot16 for 6 formats x 2 passes + IQ2_S hot12 x 2 passes.
    if w22k_k < 14:
        raise AssertionError(f"expected >= 14 RoutedHotW22KKernel in .ze_info, found {w22k_k}")
    print(f"ZEINFO_PASS kernels={len(seen)} w22k_kernels={w22k_k} grf=128 simd=16 spill=0 priv=0 scratch=0 ptmb=0 "
          f"w22k_slm<={W22K_SLM_CAP}", flush=True)


def parse_table(host_out):
    table = {}
    for wt, p, on16, on12 in re.findall(r"^TABLE wtype=(\S+) pass=(\S+) hot16=(\d) \([\d.]+\) hot12_w22k=(\d)",
                                        host_out, re.M):
        table[(wt, p, "16")] = on16 == "1"
        if wt == "IQ2_S":
            table[(wt, p, "12")] = on12 == "1"
    return table


class Wave22KMoePrefillTests(unittest.TestCase):
    @unittest.skipIf(GPU, "offline syntax gates skipped during --gpu run")
    def test_syntax(self):
        with tempfile.TemporaryDirectory(prefix="w22k-moe-syn-") as tmp:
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
        with tempfile.TemporaryDirectory(prefix="w22k-moe-host-") as tmp:
            exe_o2 = Path(tmp) / "host_o2"
            exe_asan = Path(tmp) / "host_asan"
            run(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", exe_o2], env=scratch_env(tmp))
            run(["g++", "-std=c++20", "-g", "-O1", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-DB70_SHARED_HOST_ONLY=1",
                 *include_flags(), f"-I{SOURCE.parents[1] / 'src/models'}", SOURCE, "-o", exe_asan], env=scratch_env(tmp))
            combos = ({}, {"B70_DSV41_LOSSLESS_HITS_W22K": "0"}, {"B70_DSV41_LOSSLESS_HITS_W22J": "0"},
                      {"B70_DSV41_LOSSLESS_HITS_PF_HOT8": "0"})
            for exe in (exe_o2, exe_asan):
                for extra in combos:
                    env = scratch_env(tmp)
                    env.update(extra)
                    out = run([exe], env=env)
                    self.assertIn("FAIL=0", out)

    @unittest.skipUnless(GPU, "use --gpu for Card 4 parity, .ze_info and ABBA gate")
    def test_gpu(self):
        if subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True).returncode == 0:
            raise AssertionError("refusing Card 4 GPU run while b70_engine is active")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        exe = SCRATCH / "w22k_moe_gpu"
        env = card_env(SCRATCH)
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=env, timeout=1800)
        audit_aot(exe)
        table = parse_table(run([exe], env=env))
        cursor = journal_cursor()
        try:
            out_p = run([exe, "--parity"], env=env, timeout=1200)
            self.assertIn("W22K_MOE_PARITY_PASS", out_p)
            runs = []
            for r in (1, 2):
                out_a = run([exe, "--abba", "--run", str(r)], env=env, timeout=1800)
                self.assertIn(f"ABBA_DONE run={r} cells=42 failures=0", out_a)
                parsed = {}
                for wt, p, tier, wk, sp in re.findall(
                        rf"^SPEEDUP run={r} wtype=(\S+) pass=(\S+) tier=(\d+) work=(\S+) .*? SPEEDUP=([\d.]+)x memcmp=0$",
                        out_a, re.M):
                    parsed[(wt, p, tier, wk)] = float(sp)
                self.assertEqual(len(parsed), 42)
                runs.append(parsed)
        finally:
            faults = [l for l in journal("--after-cursor", cursor).splitlines() if FAULTS.search(l)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        tiers = {}
        for key in sorted(runs[0]):
            lo = min(runs[0][key], runs[1][key])
            print(f"ABBA_MIN key={':'.join(key)} min={lo:.4f}x ({runs[0][key]:.4f}x/{runs[1][key]:.4f}x)", flush=True)
            tiers[key[:3]] = min(tiers.get(key[:3], 9.0), lo)
        failures = []
        for key, lo in sorted(tiers.items()):
            enabled = table.get(key, False)
            verdict = "PROMOTE" if lo >= THRESHOLD else "PRUNE"
            print(f"TIER wtype={key[0]} pass={key[1]} tier=hot{key[2]} min_all_cells={lo:.4f}x verdict={verdict} "
                  f"enabled={int(enabled)}", flush=True)
            if enabled and lo < THRESHOLD:
                failures.append(f"{key} enabled but min {lo:.4f}x < {THRESHOLD}")
        self.assertEqual(failures, [])
        print("W22K_MOE_GPU_ALL_PASS", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
