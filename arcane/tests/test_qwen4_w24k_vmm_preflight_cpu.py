#!/usr/bin/env python3
"""Host CPU test for Wave-24K Track B Qwen4 VMM boot preflight (Issue #528)."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "arcane/tests/test_qwen4_w24k_vmm_preflight_cpu.cpp"
INC = ROOT / "arcane/src/models"


def run_build(flags, out_path):
    cmd = ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", *flags, f"-I{INC}", str(SRC), "-o", str(out_path)]
    subprocess.run(cmd, check=True)
    res = subprocess.run([str(out_path)], capture_output=True, text=True, check=True)
    assert "QWEN4_W24K_VMM_PREFLIGHT_CPU_OK" in res.stdout, res.stdout
    return res.stdout.strip()


def main():
    with tempfile.TemporaryDirectory(prefix="w24k_vmm_preflight_") as td:
        td = Path(td)
        print("O2:", run_build(["-O2"], td / "t_o2"))
        print("ASAN:", run_build(["-O1", "-g", "-fsanitize=address,undefined"], td / "t_asan"))

    # Also verify qwen4_graph.hpp wiring matches expected invariants.
    graph = (ROOT / "arcane/src/models/qwen4_graph.hpp").read_text()
    assert '#include "qwen4_vmm_preflight.hpp"' in graph
    assert "b70::qwen4_vmm::preflight_vmm_pool(" in graph
    assert "b70::qwen4_vmm::should_fail_fast_on_vmm_error(" in graph
    assert "b70::qwen4_vmm::format_boot_error(" in graph
    print("W24K_VMM_PREFLIGHT_PY_PASS")


if __name__ == "__main__":
    main()
