#!/usr/bin/env python3
"""Wave-20Q Track A. Host sanitizers, Xe-LPG syntax, and optional Card 4 JIT gates."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
FLAGS = ["-std=c++20", "-O2", *include_flags(), f"-I{ARCANE}/src/models", f"-I{ARCANE}/src"]
JIT = ["icpx", *FLAGS, "-fsycl", "-fsycl-device-code-split=per_kernel", "-fp-model=precise",
       "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", "-ffp-contract=off"]
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def audit(cache, tmp):
    script = ARCANE / "tools/audit_zeinfo.py"
    if not script.is_file():
        # Wave-20P's local auditor on checkouts that don't ship the tool.
        script = Path(os.environ.get("B70_ZEINFO_AUDIT",
            "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
    print("Auditor", script, flush=True)
    names = []
    padded = tmp / "zebins.bin"
    with padded.open("wb") as out:
        out.write(bytes(64))  # Auditor skips the host ELF at offset 0.
        for path in sorted(cache.rglob("*.bin")):
            data = path.read_bytes()
            if b".ze_info" not in data:
                continue
            out.write(data)
            for block in re.split(rb"\n  - name:\s*", data)[1:]:
                info = block.split(b"\x00", 1)[0]
                if b"execution_env:" not in info:
                    continue
                name = info.splitlines()[0].decode()
                names.append(name)
                if (not re.search(rb"\bgrf_count:\s*128\b", info)
                        or re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info)
                        or b"per_thread_memory_buffers:" in info):
                    raise AssertionError(f"Unexpected GRF or scratch memory: {name} {info[:550]}")
    result = subprocess.run([sys.executable, "-I", str(script), str(padded)], text=True, stdout=subprocess.PIPE)
    print(result.stdout.splitlines()[-1], flush=True)
    result.check_returncode()
    if not names or "bad_spills=0" not in result.stdout:
        raise AssertionError("incomplete spill audit")
    for tag in ("EsimdDsv41Q5KDecodeKernel", "EsimdDsv41Q5KDualShexpPrefillKernel",
                "QuantizeBf16ToQ80PlanarKernel", "EsimdDsv41Q8PGroupedWoADecodeKernel",
                "MarkovColArgmaxPartial", "EsimdDsv41Q5KPrefillKernelILi4ELi2ELi4ELb1ELb1ELb1EE"):
        if not any(tag in name for name in names):
            raise AssertionError(f"missing JIT kernel {tag}")
    print(f"JIT entries={len(names)} grf=128 bad_spills=0", flush=True)


def run_gpu():
    with tempfile.TemporaryDirectory(prefix="dsv41-w20q-") as directory:
        tmp = Path(directory)
        cache = tmp / "cache"
        env = dict(os.environ, TMPDIR=directory, ONEAPI_DEVICE_SELECTOR="level_zero:4",
                   SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", SYCL_CACHE_DIR=str(cache))
        env.pop("ZE_AFFINITY_MASK", None)
        exe = tmp / "gpu"
        subprocess.run([*JIT, "-DTEST_GPU_MODE", str(SOURCE), "-o", str(exe)], env=env, check=True)
        since = subprocess.check_output(["date", "+%Y-%m-%d %H:%M:%S"], text=True).strip()
        try:
            result = subprocess.run([str(exe)], env=env)
        finally:
            log = subprocess.check_output(["journalctl", "-k", "--no-pager", "--since", since], text=True)
            faults = [line for line in log.splitlines() if re.search(
                r"Fault response|CAT error|engine reset|GPU HANG|coredump|timed out job", line, re.I)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError(faults)
        audit(cache, tmp)
        result.check_returncode()


class Wave20Q(unittest.TestCase):
    def test_cpu(self):
        with tempfile.TemporaryDirectory(prefix="dsv41-w20q-cpu-") as tmp:
            exe = Path(tmp) / "host"
            subprocess.run(["g++", *FLAGS, "-DB70_SHARED_HOST_ONLY", "-fsanitize=address,undefined",
                            "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-ffp-contract=off",
                            "-Wall", "-Wextra", "-Werror", str(SOURCE), "-o", str(exe)], check=True)
            out = subprocess.check_output([str(exe)], text=True)
            print(out, end="", flush=True)
            self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")

    @unittest.skipUnless(GPU, "SKIPPED Xe-LPG syntax (use --gpu)")
    def test_lpg_syntax(self):
        # dspark.hpp is a guarded include. Supply the graph's declarations through
        # that include without compiling the independent MLA or target graph.
        graph = (ARCANE / "src/models/deepseek41_graph.hpp").read_text()
        prefix, marker, _ = graph.partition("#undef B70_DSV41_DSPARK_FROM_GRAPH")
        self.assertTrue(marker and '#include "deepseek41_dspark.hpp"' in prefix)
        prefix = prefix.replace('#include "xe2_dsv41_mla_dpas.hpp"', '').replace('#pragma once', '')
        subprocess.run(["icpx", *FLAGS, "-fsycl", "-DB70_XE_LPG=1", "-fsyntax-only",
                        "-x", "c++", "-"], input=prefix, text=True, check=True)
        print("XELPG_SYNTAX_OK", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu on Card 4)")
    def test_gpu(self):
        run_gpu()


if __name__ == "__main__":
    unittest.main(verbosity=2)
