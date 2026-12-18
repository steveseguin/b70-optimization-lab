#!/usr/bin/env python3
"""Wave-23I Track A gate: DeepSeek-V4.1-Flash-1214 offload-aware DSpark draft width, CPU only.

Builds test_dsv41_w23i_offload_pmin_cpu.cpp host-only with g++ -O2 and with ASan/UBSan and runs both: the four
Tier-0-share bands of resolve_offload_pmin (off >= 0.99 or NaN / negative; moderate [0.65, 0.99) 0.55/0.55 cum 0
min_nd 1; heavy-mid [0.50, 0.65) 0.55/0.55 cum 0.55 min_nd 0 (edge 0.62 before Wave-23J); tight < 0.50 0.75/0.75
cum 0 min_nd 0) at every edge,
B70_DSV41_OFFLOAD_AUTO_PMIN=0, the per-knob user-override matrix, the B70_DSV41_OFFLOAD_* variables and their
rejection of junk, and select_verify_proposals under each band (min_nd 0 empty drafts included) against an
independent reference. Then one icpx -fsyntax-only -Werror pass of mla_moe_tu.cpp for BMG-G31, or an explicit
SKIPPED line without oneAPI. No AOT, no ocloc, no GPU. Prints W23I_TRACKA_PASS when everything passes.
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
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
CPU_LINE = re.compile(r"^W23I_OFFLOAD_PMIN_CPU band_cases=(\d+) override_cases=(\d+) invalid_cases=(\d+) "
                      r"helper_cases=(\d+) select_cases=(\d+) empty_cases=(\d+) apply_cases=(\d+) checks=(\d+) "
                      r"failures=0$", re.M)
# The test passes every value explicitly; scrub the knobs anyway so a developer's shell cannot leak in.
SCRUB = ("B70_DSV41_DSPARK_PMIN", "B70_DSV41_DSPARK_LOSSLESS_PMIN", "B70_DSV41_DSPARK_SPEED_PMIN",
         "B70_DSV41_DSPARK_CUM_PMIN", "B70_DSV41_DSPARK_MIN_ND", "B70_MTP_MIN_ND",
         "B70_DSV41_OFFLOAD_LOSSLESS_PMIN", "B70_DSV41_OFFLOAD_BALANCED_PMIN", "B70_DSV41_OFFLOAD_CUM_PMIN",
         "B70_DSV41_OFFLOAD_MIN_ND", "B70_DSV41_OFFLOAD_AUTO_PMIN")
SKIPPED = []


def tmp_root():
    for base in (os.environ.get("TMPDIR"), "/mnt/fast-ai/inkling-cache/tmp", "/mnt/fast-ai/tmp"):
        if base and Path(base).is_dir():
            return base
    return None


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


class W23iOffloadPMin(unittest.TestCase):
    def build_and_run(self, label, *flags, env=None):
        with tempfile.TemporaryDirectory(prefix="dsv41-w23i-", dir=tmp_root()) as tmp:
            exe = Path(tmp) / f"w23i_{label}"
            run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread", "-ffp-contract=off",
                 "-DB70_SHARED_HOST_ONLY", *flags, *include_flags(), f"-I{MODELS}", SOURCE, "-o", exe],
                env=dict(os.environ, TMPDIR=tmp))
            out = run([exe], env=clean_env(TMPDIR=tmp, **(env or {})))
        self.assertRegex(out, CPU_LINE)
        print(f"W23I_CPU_{label.upper()}_OK", flush=True)

    def test_cpu_optimized(self):
        self.build_and_run("o2", "-O2")

    def test_cpu_address_undefined(self):
        env = dict(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1",
                   UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        self.build_and_run("asan", "-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                           "-fno-sanitize-recover=all", env=env)

    def test_syntax_bmg(self):
        # One pass: the drafter (set_offload_vram_fraction, its static_assert) is only in mla_moe_tu.cpp.
        if not SETVARS.exists() and not shutil.which("icpx"):
            SKIPPED.append("MLA_MOE_BMG_SYNTAX")
            print("SKIPPED MLA_MOE_BMG_SYNTAX: oneAPI icpx not installed", flush=True)
            return
        with tempfile.TemporaryDirectory(prefix="dsv41-w23i-syntax-", dir=tmp_root()) as tmp:
            run(["bash", "-c", 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; exec icpx "$@"',
                 "syntax", "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-fsycl-targets=intel_gpu_bmg_g31", "-DB70_HAS_FP8_E5M2=1", *include_flags(),
                 f"-I{ARCANE / 'src'}", "-fsyntax-only", MODELS / "mla_moe_tu.cpp"],
                env=dict(os.environ, TMPDIR=tmp))
        print("MLA_MOE_BMG_SYNTAX_OK", flush=True)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and result.testsRun == 3:
        print("W23I_TRACKA_PASS" + (f" (SKIPPED: {', '.join(SKIPPED)})" if SKIPPED else ""), flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)
