#!/usr/bin/env python3
"""Wave-23H Track B gate: exact post-probation Tier-1 planner (#525 Part 1) and per-slice parallel O_DIRECT Tier 2.

Writes the W22U-TIER and W22V-OFFLOAD regions of deepseek41_graph.hpp verbatim to include files, then builds
test_dsv41_w23h_tier_planner_slice_par_cpu.cpp host-only with g++ -O2 and with ASan/UBSan and runs both:

* the #525 synthetic planner (4 ranks x 40 blocks x 64 experts x 16 MiB: legacy 40 GiB vs exact 50 GiB demand,
  --moe-host-gb 64 moves the 640 probation-displaced experts to Tier 1 (tier2_experts=0), a 40 GiB cap still spills,
  probation 0 is unchanged, heterogeneous packing slack, a rank that fits VRAM never offloads, a 16 GiB host keeps
  Tier 1 + bounce reserve <= 2 GiB);
* Dsv41TieredExpertPool::fetch_tier2_batch_slices on real O_DIRECT files under /tmp and /mnt/fast-ai/tmp
  (nb = 1, 2, 5, 16, 32-byte aligned offsets, bit-exact payload, buffered_reads=0, fallback_events=0, a slot is
  never reused or left before wait_slot, injected EIO in the reader, consume_slice and wait_slot).

No AOT, no ocloc, no GPU. Prints W23H_TRACKB_PASS when everything passes.
"""
import os
from pathlib import Path
import re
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
CPU_LINE = re.compile(r"^W23H_TIER_PLANNER_SLICE_PAR_CPU planner_cases=(\d+) env_cases=(\d+) slice_cases=(\d+) "
                      r"dirs=(\d+) checks=(\d+) failures=0$", re.M)
REAL_LINE = re.compile(r"^REAL O_DIRECT \S+: slice rounds=\d+ direct_reads=[1-9]\d* direct_bytes=\d+ "
                       r"buffered_reads=0 fallback_events=0 ", re.M)
SCRUB = ("B70_MOE_HOST_GB", "B70_DSV41_TIER2_DIRECT", "B70_DSV41_TIER2_SLICE_PAR", "B70_DSV41_PROBATION_PER_LAYER")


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


def run(cmd, env=None, timeout=900):
    out = subprocess.run([str(c) for c in cmd], env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def real_dirs(stack):
    dirs = [stack.enter_context(tempfile.TemporaryDirectory(prefix="dsv41-w23h-direct-", dir="/tmp"))]
    fast = Path("/mnt/fast-ai/tmp")
    if fast.is_dir() and os.access(fast, os.W_OK | os.X_OK):
        dirs.append(stack.enter_context(tempfile.TemporaryDirectory(prefix="dsv41-w23h-direct-", dir=fast)))
    else:
        print("SKIPPED real O_DIRECT on /mnt/fast-ai/tmp: directory not writable", flush=True)
    return dirs


class W23hTierPlannerSlicePar(unittest.TestCase):
    def build_and_run(self, label, *flags, env=None):
        from contextlib import ExitStack
        graph = GRAPH.read_text()
        with ExitStack() as stack:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="dsv41-w23h-", dir=tmp_root()))
            (Path(tmp) / "w22u_tier.inc").write_text(region(graph, "W22U-TIER"))
            (Path(tmp) / "w22v_offload.inc").write_text(region(graph, "W22V-OFFLOAD"))
            exe = Path(tmp) / f"w23h_{label}"
            run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-pthread",
                 "-DB70_SHARED_HOST_ONLY", *flags, *include_flags(), f"-I{MODELS}", f"-I{tmp}", SOURCE, "-o", exe])
            dirs = real_dirs(stack)
            run_env = {k: v for k, v in os.environ.items() if k not in SCRUB}
            run_env.update(TMPDIR=tmp, **(env or {}))
            out = run([exe, *dirs], env=run_env, timeout=300)
        self.assertRegex(out, CPU_LINE)
        self.assertEqual(len(REAL_LINE.findall(out)), len(dirs))
        print(f"W23H_CPU_{label.upper()}_OK", flush=True)

    def test_cpu_optimized(self):
        self.build_and_run("o2", "-O2")

    def test_cpu_address_undefined(self):
        env = dict(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        self.build_and_run("asan", "-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                           "-fno-sanitize-recover=all", env=env)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and not result.skipped and result.testsRun == 2:
        print("W23H_TRACKB_PASS", flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)
