#!/usr/bin/env python3
"""Host-only test runner for Wave-24P Muse Glimmer 1.5 mode-aware spec policy."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
ARCANE = Path(__file__).resolve().parents[1]
SRC = ARCANE / "tests/test_muse_w24p_mode_policy_cpu.cpp"
INC = [f"-I{ARCANE / 'include/runtime'}"]


def run_bin(cc, flags, out):
    cmd = [cc, "-std=c++20", *flags, *INC, str(SRC), "-o", str(out)]
    subprocess.run(cmd, check=True, timeout=60)
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
    res = subprocess.run([str(out)], check=True, capture_output=True, text=True, env=env, timeout=60)
    print(res.stdout.strip())
    assert "MUSE_W24P_MODE_POLICY_CPU_PASS" in res.stdout


def main():
    cc = "g++"
    with tempfile.TemporaryDirectory() as td:
        run_bin(cc, ["-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"], Path(td) / "opt")
        run_bin(cc, ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                     "-Wall", "-Wextra", "-Werror"], Path(td) / "asan")


if __name__ == "__main__":
    main()
