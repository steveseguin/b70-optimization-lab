#!/usr/bin/env python3
"""Wave-22D Stage-3 DSpark DDTree device gates.

Always: bmg-g31 AOT-target and Xe-LPG (B70_XE_LPG=1) icpx -fsyntax-only -Werror of the test TU, and the
B70_SHARED_HOST_ONLY=1 syntax check of xe2_dsv41_tree_attn.hpp. --gpu additionally builds a bmg-g31 AOT executable,
audits every Wave-22D kernel's .ze_info (grf=128 simd=16, no spill/private/scratch/per-thread buffers), runs it on
Card 4 under NEO 26.44 (ArgmaxExcluding* vs CPU; tree compressed stage + Lightning top-k + attention + commit vs the
linear per-branch rollout of every node, byte memcmp) and requires NEW_GPU_FAULTS=0 in the kernel journal.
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
GPU = "--gpu" in sys.argv   # read before importing w22c, which consumes --gpu at import
from arcane_include import include_flags  # noqa: E402
import test_dsv41_w22c_tree_mla_gpu as w22c  # noqa: E402  (shared Card-4 env and journal helpers)

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
HEADER = SOURCE.parents[1] / "include/kernels/attention/xe2_dsv41_tree_attn.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = Path("/mnt/fast-ai/tmp/w22d_s3")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = w22c.SYCL
AOT = w22c.AOT
EXPECTED_KERNELS = ("ArgmaxExcludingPartial", "ArgmaxExcludingFinal", "Dsv41TreeCompAttnKernelILb1EE",
                    "Dsv41TreeCompAttnKernelILb0EE", "Dsv41TreeCompPoolKernel", "Dsv41TreeCompPackKernel",
                    "Dsv41TreeCompCommitKernel", "Dsv41TreeSetPosKernel", "select_lightning_topk_tree")
TREES, POS, RATIOS = 7, 6, 2
NODES = 1 + 6 + 6 + 6 + 6 + 6 + 8
if "--gpu" in sys.argv:
    sys.argv.remove("--gpu")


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
          f"priv=0 scratch=0 per_thread_memory_buffers=0 detail={found}", flush=True)


def check_parity(out):
    a = re.search(r"GPU markov_alt checks=(\d+) failures=0", out)
    s = re.search(r"GPU tree_comp cases=(\d+) nodes=(\d+) comp_rows=(\d+) topk=(\d+) blocks=(\d+) attn=(\d+) "
                  r"commits=(\d+) immutable=(\d+) failures=0", out)
    if not a or not s:
        raise AssertionError("missing GPU parity summary (or failures)")
    cases, nodes, rows, topk, blocks, attn, commits, immutable = map(int, s.groups())
    combos = POS * RATIOS
    if int(a.group(1)) < 80 or cases != TREES * combos or nodes != NODES * combos or attn != nodes or \
            commits != nodes or immutable != cases or rows == 0 or topk == 0 or blocks == 0:
        raise AssertionError(f"incomplete 0-ULP coverage: alt={a.group(1)} {s.groups()}")
    print(f"PARITY_PASS markov_alt={a.group(1)} tree_cases={cases} node_checks={nodes} comp_rows={rows} "
          f"topk_lists={topk} block_lists={blocks} attn_nodes={attn} commits={commits} immutable={immutable} "
          f"memcmp=0", flush=True)


class Wave22DTreeGpu(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22d-s3-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax(self):
        env = w22c.scratch_env(self.root)
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            "xe-lpg": [ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE],
            "host-only": [ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", "-Wno-pragma-once-outside-header",
                          "-x", "c++", HEADER],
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
        print("SYNTAX_PASS bmg-g31 AOT target + Xe-LPG + host-only", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, 0-ULP parity and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(w22c.NEO.is_dir(), f"missing NEO 26.44 at {w22c.NEO}")
        exe = Path(os.environ["W22D_S3_EXE"]) if os.environ.get("W22D_S3_EXE") else self.root / "w22d_gpu"
        if not os.environ.get("W22D_S3_EXE"):
            w22c.run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=w22c.scratch_env(self.root), cwd=self.root,
                     timeout=1800)
        audit_aot(exe)
        cursor = w22c.journal_cursor()
        try:
            out = w22c.run([exe, "--gpu"], env=w22c.card4_env(self.root), cwd=self.root, timeout=900)
        finally:
            faults = [line for line in w22c.journal("--after-cursor", cursor).splitlines() if w22c.FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        self.assertIn("0000:a3:00.0", out)
        check_parity(out)
        print("W22D_S3_GPU_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, 0-ULP parity and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
