#!/usr/bin/env python3
"""Wave-22C Track B: 0-ULP tree-masked DSV41 MLA verify (DSpark DDTree, M <= 8) + accepted-path ring commit.

Always: bmg-g31 AOT-target and Xe-LPG (B70_XE_LPG=1) icpx -fsyntax-only -Werror, the B70_SHARED_HOST_ONLY=1
header, and the g++ host validator (tree descriptor, ancestor masks, window plan == linear reference rollout,
commit slots). --gpu additionally builds a bmg-g31 AOT executable, audits every tree .ze_info kernel
(grf=128, simd=16, zero spill/private/scratch, no per_thread_memory_buffers), and runs two fresh Card-4
processes under NEO 26.44: `--run=1` (guards; 14 trees x pos0 {0,5,125,128,4096,4133} x ratio {0,1,2} x
k_sel {0,128,512}; every node's attn_out and every accepted path's raw_cache.ring_f16 memcmp == 0 against
attend_and_update_window run independently per branch from the clean ring; ring immutable during verify;
fused/unfused de-RoPE identical) and `--abba-only --run=2`. Each timed sample follows a 256 MiB flush.
A cursor-based kernel journal check must find zero new GPU faults. Scratch: /mnt/fast-ai/tmp/w22c_b.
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
HEADER = SOURCE.parents[1] / "include/kernels/attention/xe2_dsv41_tree_attn.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = Path("/mnt/fast-ai/tmp/w22c_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
EXPECTED_KERNELS = ("Dsv41TreeStageKernel", "Dsv41TreeAttnKernelILb1EE", "Dsv41TreeAttnKernelILb0EE",
                    "Dsv41TreeDeropeKernel", "Dsv41TreeCommitKernel")
TREES, POS, RATIOS, KS = 14, 6, 3, 3
NODES = 1 + sum(range(2, 9)) + 5 + 6 + 8 * 4  # root1 + chain2..8 + fork_1_2_2 + dspark6 + 4 eight-node trees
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
        found[key] = found.get(key, 0) + 1
    if set(found) != set(EXPECTED_KERNELS):
        raise AssertionError(f"missing .ze_info entries: {sorted(set(EXPECTED_KERNELS) - set(found))}")
    print(f"AOT_ZEINFO_PASS matched_kernels={len(found)} entries={sum(found.values())} grf=128 simd=16 spill=0 "
          f"priv=0 scratch=0 per_thread_memory_buffers=0", flush=True)


def check_parity(out):
    s = re.search(r"GPU tree_cases=(\d+) node_checks=(\d+) path_row_checks=(\d+) ring_checks=(\d+) "
                  r"immutable_checks=(\d+) stage_checks=(\d+) ref_calls=(\d+) output_values=(\d+) ring_values=(\d+) "
                  r"guards=(\d+) failures=0", out)
    if not s:
        raise AssertionError("missing GPU parity summary")
    cases, nodes, rows, rings, immutable, stages, refs, _, _, guards = map(int, s.groups())
    combos = POS * RATIOS * KS
    if cases != TREES * combos or nodes != NODES * combos or rings != nodes or refs != nodes or \
            stages != nodes or immutable != 3 * cases or guards < 16:
        raise AssertionError(f"incomplete 0-ULP coverage: {s.groups()}")
    print(f"PARITY_PASS tree_cases={cases} node_checks={nodes} path_row_checks={rows} ring_checks={rings} "
          f"immutable_checks={immutable} memcmp=0 guards={guards}", flush=True)


def parse(out, run_index):
    agg = {}
    for r, ratio, k, a, b, slots, _rep, a1, b1, b2, a2 in re.findall(
            r"^ABBA run=(\d+) ratio=(\d+) k=(\d+) A=(\w+) B=(\w+) slots=(\d+) rep=(\d+) A1_ns=(\d+) B1_ns=(\d+) "
            r"B2_ns=(\d+) A2_ns=(\d+)$", out, re.M):
        if int(r) != run_index or min(int(a1), int(b1), int(b2), int(a2)) <= 0:
            raise AssertionError("invalid ABBA row")
        key = (int(ratio), int(k), a, b)
        sa, sb, n = agg.get(key, (0, 0, 0))
        agg[key] = (sa + int(a1) + int(a2), sb + int(b1) + int(b2), n + 2 * int(slots))
    if f"ABBA_DONE run={run_index}" not in out or len(agg) != 4 * 5:
        raise AssertionError("incomplete ABBA")
    return agg


def report(runs):
    for key in sorted(runs[0]):
        ratio, k, a, b = key
        us_a = [agg[key][0] / agg[key][2] / 1000 for agg in runs]
        us_b = [agg[key][1] / agg[key][2] / 1000 for agg in runs]
        speed = [agg[key][0] / agg[key][1] for agg in runs]
        print(f"LATENCY ratio={ratio} k={k} A={a} B={b} " +
              " ".join(f"run{i + 1}: A={x:.2f}us B={y:.2f}us A/B={s:.4f}x" for i, (x, y, s) in
                       enumerate(zip(us_a, us_b, speed))) + f" min_A/B={min(speed):.4f}x", flush=True)


class Wave22CTreeMla(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22c-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax(self):
        env = scratch_env(self.root)
        host = self.root / "w22c_tree_host"
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            "xe-lpg": [ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE],
            "host-only": [ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", "-Wno-pragma-once-outside-header",
                          "-x", "c++", HEADER],
            "host-run": ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host],
        }
        procs = {k: subprocess.Popen([str(c) for c in v], env=env, cwd=self.root, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for k, v in jobs.items()}
        failed = []
        for key, proc in procs.items():
            out, _ = proc.communicate(timeout=600)
            if proc.returncode:
                print(out, end="", flush=True)
                failed.append(key)
        self.assertEqual(failed, [])
        out = run([host], env=env, cwd=self.root, timeout=60)
        self.assertRegex(out, r"CPU W22C tree host checks=\d+ trees=14 failures=0")
        print("SYNTAX_PASS bmg-g31 AOT target + Xe-LPG + host-only + g++ host run", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        exe = Path(os.environ["W22C_B_EXE"]) if os.environ.get("W22C_B_EXE") else self.root / "w22c_b"
        if not os.environ.get("W22C_B_EXE"):
            run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root,
                timeout=1800)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for index, args in enumerate((["--gpu", "--run=1"], ["--gpu", "--abba-only", "--run=2"])):
                print(f"W22C_B_PROCESS_RUN={index + 1}/2 args={' '.join(args)}", flush=True)
                outputs.append(run([exe, *args], env=card4_env(self.root), cwd=self.root, timeout=900))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn("Card 4 PCI 0000:a3:00.0", out)
        check_parity(outputs[0])
        report([parse(out, i + 1) for i, out in enumerate(outputs)])
        print("W22C_B_GPU_PASS runs=2 new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
