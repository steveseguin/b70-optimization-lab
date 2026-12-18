#!/usr/bin/env python3
"""Wave-23J Track A gate: DeepSeek-V4.1-Flash-1214 offload (#530 bounce reserve, .xeh-aware probation), CPU only.

Writes the W22U-TIER and W22V-OFFLOAD regions of deepseek41_graph.hpp verbatim to include files, reads the graph's
kOffloadStageSlots (must be 8) and pins the worst-framed bounce formula and the has_xeh caller wiring in the graph
source, then builds test_dsv41_w23j_offload_probation_530_cpu.cpp host-only with g++ -O2 and with ASan/UBSan and runs
both:

* issue #530: with exact_needed, only ranks left with demand reserve Tier-2 bounce buffers (4 ranks, 1 with 2 GiB
  of post-probation demand, 32 GiB / 17 GiB host: 64.046875 MiB reserve, 959.953125 MiB Tier 1, 59 experts in RAM
  and 69 on SSD; the all-ranks 256.1875 MiB / 47 / 81 without exact_needed), the zero-reserve all-fit path, explicit
  --moe-host-gb caps, all ranks spilling unchanged, and the overflow guards;
* dsv41_probation_per_layer warm (.xeh loaded: 1 or 0), cold (0..16 within half the budget) and explicit (0..16)
  swept against a 128-bit reference, overflow edges included;
* DecayedLfuTracker's default promote threshold 1 (instant promotion), LRU eviction through the graph's split /
  promotion helpers, and the B70_MOE_DEC_PROMOTE override.

Then icpx -fsycl -fsyntax-only -Werror on mla_moe_tu.cpp for BMG-G31 (the graph class, its kOffloadStageSlots
static_assert and the xeh_loaded_ caller), or an explicit SKIPPED line without oneAPI. No AOT, no ocloc, no GPU.
Prints W23J_TRACKA_PASS when everything passes.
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
from arcane_include import ARCANE, include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = ARCANE / "src" / "models"
GRAPH = MODELS / "deepseek41_graph.hpp"
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
CPU_LINE = re.compile(r"^W23J_OFFLOAD_PROBATION_530_CPU planner_cases=(\d+) probation_cases=(\d+) lfu_cases=(\d+) "
                      r"checks=(\d+) failures=0$", re.M)
STAGE_SLOTS = re.compile(r"^\s*static constexpr int kOffloadStageSlots = (\d+);$", re.M)
# The graph-side lines the CPU test cannot compile (they live in the SYCL graph class); the test repeats or relies
# on them, so each must appear exactly once.
PINNED = (
    re.compile(r"return \(\(uint64_t\(b\) \+ 2 \* a - 2\) / a\) \* a;"),
    re.compile(r"const uint64_t worker_bounce = std::max\(sum_framed, 2 \* max_slice_framed\);"),
    re.compile(r"prob_pl\[i\] = dsv41_probation_per_layer\(prob_req, kLayers, max_single, vram\.vram_expert\[i\],\s*"
               r"xeh_loaded_\.has_value\(\)\);"),
    re.compile(r"plan_dsv41_offload\(n_ranks_, fv\.data\(\), ne\.data\(\), fe\.data\(\), st\.data\(\), max_single,\s*"
               r"tier0_cap, mem, host_gb, prob_bytes\.data\(\), exact_needed\.data\(\),\s*worker_bounce\);"),
)
SCRUB = ("B70_MOE_HOST_GB", "B70_MOE_DEC_PROMOTE", "B70_DSV41_PROBATION_PER_LAYER", "B70_DSV41_MOE_HOST_GB")
SKIPPED = []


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


def run(cmd, env=None, timeout=900):
    t0 = time.monotonic()
    out = subprocess.run([str(c) for c in cmd], env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout, time.monotonic() - t0


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in SCRUB}
    env.update(extra)
    return env


class W23jOffloadProbation530(unittest.TestCase):
    def test_graph_source_pins(self):
        graph = GRAPH.read_text()
        self.assertEqual(stage_slots(graph), 8)
        for pat in PINNED:
            self.assertEqual(len(pat.findall(graph)), 1, pat.pattern)
        print("W23J_GRAPH_SOURCE_PINS_OK", flush=True)

    def build_and_run(self, label, *flags, env=None):
        graph = GRAPH.read_text()
        with tempfile.TemporaryDirectory(prefix="dsv41-w23j-", dir=tmp_root()) as tmp:
            (Path(tmp) / "w22u_tier.inc").write_text(region(graph, "W22U-TIER"))
            (Path(tmp) / "w22v_offload.inc").write_text(region(graph, "W22V-OFFLOAD"))
            exe = Path(tmp) / f"w23j_{label}"
            _, build_s = run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-pthread",
                              "-DB70_SHARED_HOST_ONLY", f"-DW23J_OFFLOAD_STAGE_SLOTS={stage_slots(graph)}", *flags,
                              *include_flags(), f"-I{MODELS}", f"-I{tmp}", SOURCE, "-o", exe],
                             env=dict(os.environ, TMPDIR=tmp))
            out, run_s = run([exe], env=clean_env(TMPDIR=tmp, **(env or {})), timeout=300)
        self.assertRegex(out, CPU_LINE)
        print(f"W23J_CPU_{label.upper()}_OK build {build_s:.1f} s run {run_s:.2f} s", flush=True)

    def test_cpu_optimized(self):
        self.build_and_run("o2", "-O2")

    def test_cpu_address_undefined(self):
        env = dict(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        self.build_and_run("asan", "-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                           "-fno-sanitize-recover=all", env=env)

    def test_syntax_bmg(self):
        # The graph class (kOffloadStageSlots, the has_xeh caller) is only compiled through mla_moe_tu.cpp.
        if not SETVARS.exists() and not shutil.which("icpx"):
            SKIPPED.append("MLA_MOE_BMG_SYNTAX")
            print("SKIPPED MLA_MOE_BMG_SYNTAX: oneAPI icpx not installed", flush=True)
            return
        with tempfile.TemporaryDirectory(prefix="dsv41-w23j-syntax-", dir=tmp_root()) as tmp:
            _, secs = run(["bash", "-c", 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; exec icpx "$@"',
                           "syntax", "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                           "-fsycl-targets=intel_gpu_bmg_g31", "-DB70_HAS_FP8_E5M2=1", *include_flags(),
                           f"-I{ARCANE / 'src'}", "-fsyntax-only", MODELS / "mla_moe_tu.cpp"],
                          env=dict(os.environ, TMPDIR=tmp))
        print(f"MLA_MOE_BMG_SYNTAX_OK {secs:.1f} s", flush=True)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and result.testsRun == 4:
        print("W23J_TRACKA_PASS" + (f" (SKIPPED: {', '.join(SKIPPED)})" if SKIPPED else ""), flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)
