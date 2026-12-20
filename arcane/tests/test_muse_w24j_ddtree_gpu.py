#!/usr/bin/env python3
"""Muse DDTree host and BMG syntax checks. --gpu adds a standalone Card 5 gate."""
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
from arcane_include import ARCANE, include_flags
from arcane_zeinfo import kernels, sections
from test_muse_w24i_vision_gpu import FAULTS, gpu_env, no_engine_processes

SOURCE = Path(__file__).with_suffix(".cpp").resolve()
MODELS = ARCANE / "src/models"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
FLAGS = ["-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-fp-model=precise", "-ffp-contract=off", "-foffload-fp32-prec-div",
        "-foffload-fp32-prec-sqrt", "-Wno-overriding-option", "-Wno-unused-command-line-argument"]


def run(*args, seconds=180, env=None, capture=False):
    return subprocess.run(["timeout", str(seconds), *args], env=env, check=True,
                          text=True, capture_output=capture).stdout


def compile_sycl(*args):
    setup = Path("/opt/intel/oneapi/setvars.sh")
    prefix = ["bash", "-c", f'source {setup} --force >/dev/null && exec "$@"', "compile"] if setup.exists() else []
    run(*prefix, ICPX, *FLAGS, *SYCL, *args, seconds=600)


class HostContracts(unittest.TestCase):
    def test_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "host"
            env = dict(os.environ, UBSAN_OPTIONS="halt_on_error=1")
            # LeakSanitizer needs ptrace, unavailable under sandbox tracing.
            env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
            for extra in ([], ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-pie", "-no-pie"]):
                run("g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY", *extra, SOURCE, "-o", exe)
                run(exe, env=env, seconds=30)

    def test_sources(self):
        tree = (MODELS / "muse_glimmer_tree.hpp").read_text()
        df = (MODELS / "muse_glimmer_dflash.hpp").read_text()
        graph = (MODELS / "muse_glimmer_graph.hpp").read_text()
        self.assertNotRegex(tree, r"(?m)^\s*#\s*include.*(?:qwen4_|inkling2_|xe2_gemv)")
        for src in (tree, graph, df):
            self.assertRegex(src, r"#ifndef B70_XE_LPG|!defined\(B70_XE_LPG\)")
        extra = re.sub(r"\s", "", df.split("size_t extra_bytes(", 1)[1].split("\n}", 1)[0])
        self.assertIn("proposals*topk*sizeof(int32_t)", extra)
        self.assertIn("proposals*topk*topk*sizeof(float)", extra)
        preflight = graph.split("size_t preflight(", 1)[1].split("\n    }", 1)[0]
        self.assertIn("MuseLayerKvDesc", preflight)
        self.assertIn("d_kv_descs_", graph)
        for knob in ("B70_MUSE_DDTREE", "B70_MUSE_DDTREE_CUT", "B70_MUSE_DDTREE_TEMP", "B70_MUSE_DDTREE_NODES"):
            self.assertIn(f'"{knob}"', graph)

    def test_bmg_syntax(self):
        if not Path(ICPX).exists():
            self.skipTest("SKIPPED oneAPI unavailable")
        compile_sycl("-fsycl-targets=intel_gpu_bmg_g31", "-DB70_HAS_FP8_E5M2=1", f"-I{ARCANE / 'src'}",
                     "-fsyntax-only", MODELS / "muse_tu.cpp")
        print("MUSE_W24J_BMG_SYNTAX_OK", flush=True)


def audit(binary):
    expected = {"LatticeScoreKernel": 1, "CompactTappedPathKernel": 1, "QkPrepTreeKernel": 1,
                "RopeTreeKernel": 1, "MuseGqaTreeSplitKPartKernel": 2, "MuseGqaTreeShortKernel": 2,
                "CompactMuseKvPathKernel": 2}
    found = {name: set() for name in expected}
    bad = []
    for section in sections(binary.read_bytes()):
        blocks = re.split(rb"(?m)^  - name:[ \t]*", section.split(b"kernels_misc_info:")[0])[1:]
        for block, row in zip(blocks, kernels(section), strict=True):
            name = row["name"]
            key = next((k for k in expected if k in name), None)
            if not key:
                continue
            found[key].add(name)
            if (not re.search(rb"\bgrf_count:\s*128\b", block)
                    or not re.search(rb"\bsimd_size:\s*16\b", block)
                    or any(v for k, v in row.items() if k != "name")):
                bad.append(row)
    counts = {k: len(v) for k, v in found.items()}
    if bad or counts != expected:
        raise AssertionError(f".ze_info counts={counts}, bad={bad}")
    print(f"W24J_ZEINFO_PASS entries={sum(counts.values())} {counts} GRF128 SG16 "
          "spill=0 private=0 scratch=0 ptmb=0", flush=True)


def journal(*args):
    return run("journalctl", "-k", "--no-pager", *args, capture=True, seconds=30)


def gpu_main():
    no_engine_processes()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "ddtree"
        compile_sycl("-fsycl-targets=spir64_gen", "-Xs", "-device bmg", SOURCE, "-ldl", "-o", exe)
        audit(exe)
        env = gpu_env()
        env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:gpu")
        cursor, = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
        try:
            for splitk in ("1", "0"):
                no_engine_processes()
                run(exe, env=dict(env, B70_GQA_SPLITK=splitk), seconds=300)
                faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
                if faults:
                    break
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError(f"GPU faults: {faults}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--gpu"]:
        gpu_main()
    else:
        unittest.main(verbosity=2)
