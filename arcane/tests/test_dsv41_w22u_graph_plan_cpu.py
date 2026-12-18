#!/usr/bin/env python3
"""Wave-22U Track A gate: N-rank (1..8) DeepSeek-V4.1-Flash graph planning, CPU only.

Writes the W22U-SINGLES and W22U-TIER regions of deepseek41_graph.hpp verbatim to include files, then builds
test_dsv41_w22u_graph_plan_cpu.cpp host-only with g++ -O2 and with ASan/UBSan and runs both: placement plans for
N = 1..8 (uniform and VRAM-weighted) as the graph consumes them, the process-wide Tier-1 host budget on a simulated
15.5 GiB host (<= 2 GiB, MemAvailable kept >= 4 GiB) and a 128 GiB host, build_dspark_plan(h, ep_plan) for every
plan, build_global_grouped_moe_plan with 96 / 192 / 384 local experts, and the singles batching (192 -> 3 x 64).
Then icpx -fsyntax-only -Werror on mla_moe_tu.cpp for BMG-G31 and Xe-LPG (-DB70_XE_LPG=1), or an explicit
SKIPPED line without oneAPI. No AOT, no ocloc, no GPU. Prints W22U_TRACKA_PASS when everything passes.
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
CPU_LINE = re.compile(r"^W22U_GRAPH_PLAN_CPU plans=(\d+) tier_cases=(\d+) dspark_plans=(\d+) grouped_cases=(\d+) "
                      r"singles_cases=(\d+) checks=(\d+) failures=0$", re.M)


def tmp_root():
    for base in (os.environ.get("TMPDIR"), "/mnt/fast-ai/inkling-cache/tmp", "/mnt/fast-ai/tmp"):
        if base and Path(base).is_dir():
            return base
    return None


def region(text, name):
    begin, end = f"// W22U-{name}-BEGIN", f"// W22U-{name}-END"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise AssertionError(f"deepseek41_graph.hpp must contain exactly one {begin} / {end}")
    return text[text.index(begin):text.index(end) + len(end)] + "\n"


def run(cmd, env=None):
    out = subprocess.run([str(c) for c in cmd], env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=900)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


class W22uGraphPlan(unittest.TestCase):
    def build_and_run(self, label, *flags, env=None):
        graph = GRAPH.read_text()
        with tempfile.TemporaryDirectory(prefix="dsv41-w22u-", dir=tmp_root()) as tmp:
            (Path(tmp) / "w22u_singles.inc").write_text(region(graph, "SINGLES"))
            (Path(tmp) / "w22u_tier.inc").write_text(region(graph, "TIER"))
            exe = Path(tmp) / f"w22u_{label}"
            run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                 *flags, *include_flags(), f"-I{MODELS}", f"-I{tmp}", SOURCE, "-o", exe])
            out = run([exe], env=env)
        self.assertRegex(out, CPU_LINE)
        print(f"W22U_CPU_{label.upper()}_OK", flush=True)

    def test_cpu_optimized(self):
        self.build_and_run("o2", "-O2")

    def test_cpu_address_undefined(self):
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
                   UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        self.build_and_run("asan", "-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                           "-fno-sanitize-recover=all", env=env)

    def syntax(self, name, *flags):
        if not SETVARS.exists() and not shutil.which("icpx"):
            print(f"SKIPPED MLA_MOE_{name}_SYNTAX: oneAPI icpx not installed", flush=True)
            return
        with tempfile.TemporaryDirectory(prefix="dsv41-w22u-syntax-", dir=tmp_root()) as tmp:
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
        print("W22U_TRACKA_PASS", flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)
