#!/usr/bin/env python3
"""Wave-22V Track A gate: DeepSeek-V4.1-Flash-1214 Stage-2 offload velocity, CPU only.

Writes the W22U-TIER and W22V-OFFLOAD regions of deepseek41_graph.hpp verbatim to include files, then builds
test_dsv41_w22v_offload_velocity_cpu.cpp host-only with g++ -O2 and with ASan/UBSan and runs both: layer-striped cold
Tier 0 and .xeh ranking over blocks 0..39 for 1..8-card splits, the .xeh model hash / path resolution / atomic
save-load / blend, the decayed-LFU probation cache through a CPU replica of run_offloaded_experts (promotion at the
Wave-23J default 1 and at an explicit 4, LRU, used-slot guard, decay, mode-switch invalidation), staging / probation /
borrow budgets (the graph's kOffloadStageSlots, read from the header and pinned to 8; .xeh-aware warm / cold
probation sizing), the offload-aware DSpark cutoffs (heavy-mid / moderate edge 0.65), and Dsv41EpComm's rank worker pool plus a fanout + parallel exchange replica (bit-identical to sequential
and single-rank). Then icpx -fsyntax-only -Werror on mla_moe_tu.cpp for BMG-G31 and Xe-LPG (-DB70_XE_LPG=1), or an
explicit SKIPPED line without oneAPI. No AOT, no ocloc, no GPU. Prints W22V_TRACKA_PASS when everything passes.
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
from arcane_include import ARCANE, include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = ARCANE / "src" / "models"
GRAPH = MODELS / "deepseek41_graph.hpp"
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
STAGE_SLOTS = re.compile(r"^\s*static constexpr int kOffloadStageSlots = (\d+);$", re.M)
CPU_LINE = re.compile(r"^W22V_OFFLOAD_VELOCITY_CPU striping_cases=(\d+) xeh_cases=(\d+) probation_cases=(\d+) "
                      r"budget_cases=(\d+) pmin_cases=(\d+) pool_cases=(\d+) exchange_cases=(\d+) checks=(\d+) "
                      r"failures=0$", re.M)
# Knobs the host policy reads; the gate pins their defaults.
SCRUB = ("B70_MOE_DEC_PROMOTE", "B70_DSV41_DSPARK_PMIN", "B70_DSV41_DSPARK_LOSSLESS_PMIN",
         "B70_DSV41_DSPARK_SPEED_PMIN", "B70_DSV41_OFFLOAD_LOSSLESS_PMIN", "B70_DSV41_OFFLOAD_BALANCED_PMIN",
         "B70_DSV41_OFFLOAD_AUTO_PMIN", "B70_MOE_HOST_GB")


def tmp_root():
    for base in (os.environ.get("TMPDIR"), "/mnt/fast-ai/inkling-cache/tmp", "/mnt/fast-ai/tmp"):
        if base and Path(base).is_dir():
            return base
    return None


def region(text, name):
    begin, end = f"// {name}-BEGIN", f"// {name}-END"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise AssertionError(f"deepseek41_graph.hpp must contain exactly one {begin} / {end}")
    return text[text.index(begin):text.index(end) + len(end)] + "\n"


def stage_slots(text):
    found = STAGE_SLOTS.findall(text)
    if len(found) != 1:
        raise AssertionError(f"deepseek41_graph.hpp must define kOffloadStageSlots exactly once, found {len(found)}")
    return int(found[0])


def run(cmd, env=None):
    out = subprocess.run([str(c) for c in cmd], env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=900)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in SCRUB}
    env.update(extra)
    return env


class W22vOffloadVelocity(unittest.TestCase):
    def build_and_run(self, label, *flags, env=None):
        graph = GRAPH.read_text()
        with tempfile.TemporaryDirectory(prefix="dsv41-w22v-", dir=tmp_root()) as tmp:
            (Path(tmp) / "w22u_tier.inc").write_text(region(graph, "W22U-TIER"))
            (Path(tmp) / "w22v_offload.inc").write_text(region(graph, "W22V-OFFLOAD"))
            exe = Path(tmp) / f"w22v_{label}"
            run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                 f"-DW22V_OFFLOAD_STAGE_SLOTS={stage_slots(graph)}", *flags, *include_flags(), f"-I{MODELS}",
                 f"-I{tmp}", SOURCE, "-o", exe])
            out = run([exe], env=clean_env(TMPDIR=tmp, **(env or {})))
        self.assertRegex(out, CPU_LINE)
        print(f"W22V_CPU_{label.upper()}_OK", flush=True)

    def test_cpu_optimized(self):
        self.build_and_run("o2", "-O2")

    def test_cpu_address_undefined(self):
        env = dict(ASAN_OPTIONS="detect_leaks=0:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        self.build_and_run("asan", "-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                           "-fno-sanitize-recover=all", env=env)

    def syntax(self, name, *flags):
        if not SETVARS.exists() and not shutil.which("icpx"):
            print(f"SKIPPED MLA_MOE_{name}_SYNTAX: oneAPI icpx not installed", flush=True)
            return
        with tempfile.TemporaryDirectory(prefix="dsv41-w22v-syntax-", dir=tmp_root()) as tmp:
            run(["bash", "-c", 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; exec icpx "$@"',
                 "syntax", "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *flags,
                 "-DB70_HAS_FP8_E5M2=1", *include_flags(), f"-I{ARCANE / 'src'}", "-fsyntax-only",
                 MODELS / "mla_moe_tu.cpp"], env=dict(os.environ, TMPDIR=tmp))
        print(f"MLA_MOE_{name}_SYNTAX_OK", flush=True)

    def test_syntax_bmg(self):
        self.syntax("BMG", "-fsycl-targets=intel_gpu_bmg_g31")

    def test_syntax_xelpg(self):
        self.syntax("XELPG", "-fsycl-targets=intel_gpu_lnl_m", "-DB70_XE_LPG=1", "-Wno-unused-parameter")


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and not result.skipped and result.testsRun == 4:
        print("W22V_TRACKA_PASS", flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)
