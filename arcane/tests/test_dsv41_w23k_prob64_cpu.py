#!/usr/bin/env python3
"""Wave-23K gate: DeepSeek-V4.1-Flash-1214 cold probation up to 64 with the #525 host-RAM guard, CPU only.

Writes the W22U-TIER and W22V-OFFLOAD regions of deepseek41_graph.hpp verbatim to include files, pins the graph-side
Wave-23K wiring (Balanced-only auto DDTree re-resolved in set_quality_mode, the 0..64 probation env range, the #525
cap call in plan_offload, the probation-aware offload_vram_fraction), then builds test_dsv41_w23k_prob64_cpu.cpp
host-only with g++ -O2 and with ASan/UBSan and runs both. The BMG -fsyntax-only pass of mla_moe_tu.cpp is in
test_dsv41_w23j_offload_probation_530_cpu.py. No AOT, no GPU. Prints W23K_PROB64_PASS when everything passes.
"""
import os
from pathlib import Path
import re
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
CPU_LINE = re.compile(r"^W23K_PROB64_CPU host_cap_cases=(\d+) cap_cases=(\d+) mirror_cases=(\d+) fraction_cases=(\d+) "
                      r"checks=(\d+) failures=0$", re.M)
PINNED = (
    # construct() and set_quality_mode() both resolve DDTree with the committed Balanced flag.
    (re.compile(r"ddtree_ = dsv41_graph_detail::resolve_dsv41_ddtree_enabled\(\s*ddtree_env_override_ < 0 \? nullptr : "
                r"\(ddtree_env_override_ \? \"1\" : \"0\"\), offload_active_, balanced_mode_\);"), 2),
    (re.compile(r"return override_value < 0 \? \(!offload_active && balanced_mode\) : override_value == 1;"), 1),
    (re.compile(r"prob_req > kDsv41MaxProbationPerLayer\)"), 1),
    (re.compile(r"if \(prob_req < 0\) \{"), 1),
    (re.compile(r'const bool cold_nvme = !xeh_loaded_ && base_total > host_cap && '
                r'env_flag\("B70_DSV41_COLD_LRU", true\);'), 1),
    (re.compile(r'if \(prob_req < 0 && !xeh_loaded_ && pl\.tier2_experts && '
                r'env_flag\("B70_DSV41_PROBATION_SLACK", true\)\)'), 1),
    (re.compile(r"cap_dsv41_cold_probation_for_host_ram\(n_ranks_, offl\.data\(\), kLayers, max_single, base\.data\(\), "
                r"want\.data\(\),\s*host_cap, capped\.data\(\)\);"), 1),
    (re.compile(r"const float frac = dsv41_graph_detail::dsv41_offload_vram_fraction\(n_ranks_, t0\.data\(\), "
                r"pbytes\.data\(\), tot\.data\(\)\);"), 1),
    (re.compile(r"const float band = dsv41_graph_detail::dsv41_band_share\(frac, !xeh_loaded_\.has_value\(\), pb_all, "
                r"t0_all\);"), 1),
    (re.compile(r"std::array<size_t, 64> promoted\{\};"), 1),
)
SCRUB = ("B70_MOE_HOST_GB", "B70_MOE_DEC_PROMOTE", "B70_DSV41_PROBATION_PER_LAYER", "B70_DSV41_MOE_HOST_GB")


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


def run(cmd, env=None, timeout=600):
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


class W23kProb64(unittest.TestCase):
    def test_graph_source_pins(self):
        graph = GRAPH.read_text()
        for pat, count in PINNED:
            self.assertEqual(len(pat.findall(graph)), count, pat.pattern)
        print("W23K_GRAPH_SOURCE_PINS_OK", flush=True)

    def build_and_run(self, label, *flags, env=None):
        graph = GRAPH.read_text()
        with tempfile.TemporaryDirectory(prefix="dsv41-w23k-", dir=tmp_root()) as tmp:
            (Path(tmp) / "w22u_tier.inc").write_text(region(graph, "W22U-TIER"))
            (Path(tmp) / "w22v_offload.inc").write_text(region(graph, "W22V-OFFLOAD"))
            exe = Path(tmp) / f"w23k_{label}"
            _, build_s = run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-pthread",
                              "-DB70_SHARED_HOST_ONLY", *flags, *include_flags(), f"-I{MODELS}", f"-I{tmp}", SOURCE,
                              "-o", exe], env=dict(os.environ, TMPDIR=tmp))
            out, run_s = run([exe], env=clean_env(TMPDIR=tmp, **(env or {})), timeout=300)
        self.assertRegex(out, CPU_LINE)
        print(f"W23K_CPU_{label.upper()}_OK build {build_s:.1f} s run {run_s:.2f} s", flush=True)

    def test_cpu_optimized(self):
        self.build_and_run("o2", "-O2")

    def test_cpu_address_undefined(self):
        env = dict(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        self.build_and_run("asan", "-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                           "-fno-sanitize-recover=all", env=env)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and result.testsRun == 3:
        print("W23K_PROB64_PASS", flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)
