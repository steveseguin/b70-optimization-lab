#!/usr/bin/env python3
"""Wave-22B Track A: lossless DSV41 MLA H32_T24_WG512 + unlocked (ratio 0, k_sel < 512, M 8..31) cells.

Always: bmg-g31 AOT-target and Xe-LPG (B70_XE_LPG=1) icpx -fsyntax-only -Werror, plus the
B70_SHARED_HOST_ONLY=1 header fallback. --gpu additionally builds a standalone bmg-g31 AOT executable,
audits every .ze_info kernel (grf=128, simd=16, zero spill/private/scratch, no per_thread_memory_buffers,
slm_size <= 32768), and runs two fresh Card-4 processes under NEO 26.44 (`--run=1` with argument guards and
0-ULP parity vs attend_and_update_window for H8_T8/H16_T24/H32_T24_WG512 and try_launch under
B70_DSV41_LOSSLESS_MLA_W22B=1 and =0; `--abba-only --run=2`). Each timed sample follows a 256 MiB cold-DRAM
flush. Policy gate:
  (a) M >= 32: H32_T24_WG512 replaces H16_T24 only where min(two runs) >= 1.03x over H16_T24.
  (b) cells not in the Wave-21X table are enabled only where the best arm's min(two runs) >= 1.05x vs the
      reference; Wave-21X cells keep their incumbent unless (a) promotes H32.
The header's Wave-22B table must equal the measured policy. A cursor-based kernel journal check must find
zero new GPU faults. Scratch: /mnt/fast-ai/tmp/w22b_a.
"""
import json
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
SCRATCH = Path("/mnt/fast-ai/tmp/w22b_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
ABBA_M = (8, 16, 24, 32, 256, 512)
ABBA_K = (0, 128, 256, 512)
RATIOS = (0, 1, 2)
ARMS = ("H8_T8", "H16_T24", "H32_T24_WG512")
EXPECTED_KERNELS = ("Dsv41LosslessMlaStageWindowKernel", "Dsv41LosslessMlaUpdateRingKernel",
                    "Dsv41LosslessMlaHGroupKernelILi8ELi8EE", "Dsv41LosslessMlaHGroupKernelILi16ELi24EE",
                    "Dsv41LosslessMlaH32Wg512Kernel")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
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
    env.pop("B70_DSV41_LOSSLESS_MLA_W22B", None)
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
    found = {}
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
        if re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info) or \
                b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"non-zero spill/private/scratch in .ze_info for {name}")
        slm = re.search(rb"\bslm_size:\s*(\d+)", info)
        if slm and int(slm.group(1)) > 32768:
            raise AssertionError(f"static slm_size > 32768 for {name}")
        found[key] = found.get(key, 0) + 1
    if set(found) != set(EXPECTED_KERNELS):
        raise AssertionError(f"missing .ze_info entries: {sorted(set(EXPECTED_KERNELS) - set(found))}")
    print(f"AOT_ZEINFO_PASS matched_kernels={len(found)} entries={sum(found.values())} grf=128 simd=16 spill=0 "
          f"priv=0 scratch=0 per_thread_memory_buffers=0 static_slm<=32768 (H32 dynamic SLM 32000 B static_assert)",
          flush=True)


def check_parity(out):
    s = re.search(r"GPU parity_cases=(\d+) exact_cases=(\d+) output_values=(\d+) ring_values=(\d+) "
                  r"try_launches=(\d+) declines=(\d+) guards=(\d+) failures=0", out)
    if not s:
        raise AssertionError("missing GPU parity summary")
    cases, exact, _, _, launches, declines, guards = map(int, s.groups())
    if cases != 9 * 3 * 6 * 4 or exact != 3 * cases + launches or launches + declines != 2 * cases or guards < 9:
        raise AssertionError(f"incomplete 0-ULP coverage: {s.groups()}")
    print(f"PARITY_PASS cases={cases} exact_cases={exact} try_launches={launches} declines={declines} memcmp=0 "
          f"guards={guards}", flush=True)


def parse(out, run_index):
    rows = re.findall(r"^ABBA run=(\d+) M=(\d+) ratio=(\d+) k=(\d+) base=(\w+) arm=(\w+) slots=(\d+) rep=(\d+) "
                      r"A1_ns=(\d+) B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+)$", out, re.M)
    agg = {}
    for r, m, ratio, k, base, arm, _slots, _rep, a1, b1, b2, a2 in rows:
        if int(r) != run_index or min(int(a1), int(b1), int(b2), int(a2)) <= 0:
            raise AssertionError("invalid ABBA row")
        key = (int(m), int(ratio), int(k), base, arm)
        a, b = agg.get(key, (0, 0))
        agg[key] = (a + int(a1) + int(a2), b + int(b1) + int(b2))
    defaults = {(int(m), int(r), int(k)): (w22b, w21x) for m, r, k, w22b, w21x in
                re.findall(r"^DEFAULT M=(\d+) ratio=(\d+) k=(\d+) w22b=(\w+) w21x=(\w+)$", out, re.M)}
    if f"ABBA_DONE run={run_index}" not in out or len(defaults) != len(ABBA_M) * len(ABBA_K) * len(RATIOS):
        raise AssertionError("incomplete ABBA")
    return agg, defaults


def policy(runs):
    """Return {(M, ratio, k): measured winner} and print every ABBA comparison."""
    table, report = {}, []
    defaults = runs[0][1]
    for m in ABBA_M:
        for ratio in RATIOS:
            for k in ABBA_K:
                mk = 0 if ratio == 0 else k
                speed = {}
                for arm in ARMS:
                    vals = [agg[(m, ratio, mk, "REF", arm)] for agg, _ in runs]
                    s = [a / b for a, b in vals]
                    speed[arm] = min(s)
                    print(f"SPEEDUP M={m} ratio={ratio} k={k} arm={arm} vs=REF " +
                          " ".join(f"run{i + 1}={x:.4f}x" for i, x in enumerate(s)) +
                          f" min={min(s):.4f}x ref_us={vals[0][0] / 6 / 1000:.1f}", flush=True)
                h32_vs_h16 = None
                if m >= 32:
                    s = [agg[(m, ratio, mk, "H16_T24", "H32_T24_WG512")][0] /
                         agg[(m, ratio, mk, "H16_T24", "H32_T24_WG512")][1] for agg, _ in runs]
                    h32_vs_h16 = min(s)
                    print(f"SPEEDUP M={m} ratio={ratio} k={k} arm=H32_T24_WG512 vs=H16_T24 " +
                          " ".join(f"run{i + 1}={x:.4f}x" for i, x in enumerate(s)) + f" min={min(s):.4f}x",
                          flush=True)
                w21x = defaults[(m, ratio, k)][1]
                if w21x != "NONE":
                    winner = w21x  # incumbent (gate b does not re-open Wave-21X cells)
                    if w21x == "H16_T24" and h32_vs_h16 is not None and h32_vs_h16 >= 1.03:
                        winner = "H32_T24_WG512"
                else:
                    best = max(ARMS, key=lambda a: speed[a])
                    winner = best if speed[best] >= 1.05 else "NONE"
                    if winner == "H16_T24" and h32_vs_h16 is not None and h32_vs_h16 >= 1.03 and \
                            speed["H32_T24_WG512"] >= 1.05:
                        winner = "H32_T24_WG512"
                    if winner == "H32_T24_WG512" and h32_vs_h16 is not None and h32_vs_h16 < 1.03:
                        winner = "H16_T24" if speed["H16_T24"] >= 1.05 else "NONE"
                table[(m, ratio, k)] = winner
                actual = defaults[(m, ratio, k)][0]
                report.append((m, ratio, k, winner, actual, speed, h32_vs_h16))
                print(f"SELECT M={m} ratio={ratio} k={k} w21x={w21x} measured={winner} header_w22b={actual} "
                      f"best_vs_ref={max(speed.values()):.4f}x" +
                      (f" h32_vs_h16={h32_vs_h16:.4f}x" if h32_vs_h16 is not None else ""), flush=True)
    return table, report


class Wave22BLosslessMlaH32(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22b-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax(self):
        env = scratch_env(self.root)
        host = self.root / "w22b_mla_host"
        run([ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE], env=env, cwd=self.root, timeout=600)
        run([ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE],
            env=env, cwd=self.root, timeout=600)
        run([ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", "-Wno-pragma-once-outside-header",
             "-x", "c++", HEADER], env=env, cwd=self.root, timeout=600)
        run(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host],
            env=env, cwd=self.root, timeout=60)
        out = run([host], env=env, cwd=self.root, timeout=60)
        self.assertRegex(out, r"CPU W22B MLA host checks=\d+ failures=0")
        print("SYNTAX_PASS bmg-g31 AOT target + Xe-LPG + host-only + g++ host run", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        exe = Path(os.environ["W22B_A_EXE"]) if os.environ.get("W22B_A_EXE") else self.root / "w22b_a"
        if not os.environ.get("W22B_A_EXE"):
            run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root,
                timeout=1800)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for index, args in enumerate((["--gpu", "--run=1"], ["--gpu", "--abba-only", "--run=2"])):
                print(f"W22B_A_PROCESS_RUN={index + 1}/2 args={' '.join(args)}", flush=True)
                outputs.append(run([exe, *args], env=card4_env(self.root), cwd=self.root, timeout=600))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn("Card 4 PCI 0000:a3:00.0", out)
        check_parity(outputs[0])
        runs = [parse(out, i + 1) for i, out in enumerate(outputs)]
        table, report = policy(runs)
        if os.environ.get("W22B_A_JSON"):
            Path(os.environ["W22B_A_JSON"]).write_text(json.dumps(
                [{"M": m, "ratio": r, "k": k, "measured": w, "header": a, "min_vs_ref": s, "h32_vs_h16": h}
                 for m, r, k, w, a, s, h in report], indent=1))
        mismatch = [f"M={m} ratio={r} k={k}: header={a} measured={w}" for m, r, k, w, a, _, _ in report if w != a]
        self.assertEqual(mismatch, [], "Wave-22B dispatch table does not match the two-process ABBA policy")
        print(f"W22B_A_GPU_PASS runs=2 cells={len(table)} new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
