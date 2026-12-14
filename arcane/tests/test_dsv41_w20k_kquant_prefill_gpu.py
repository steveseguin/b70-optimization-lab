#!/usr/bin/env python3
"""Wave-20K CPU and sanitizer gates. Use --gpu for the Card 5 JIT benchmark and spill audit."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = SOURCE.parents[1] / "src/models"
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def audit_jit(cache):
    # Read the native zebins in the fresh SYCL cache. Both grouped kernels
    # and the dense MT kernels must be present for a spill verdict.
    # Match the actual template arguments, so duplicate images or unrelated
    # Q4_K / single-panel specializations cannot satisfy the coverage check.
    expected = {b"EsimdDsv41KQuantGroupedWoAKernelILj13E", b"EsimdDsv41KQuantGroupedWoAKernelILj14E"}
    for family in (b"EsimdDenseK45DpasKernelILj13E", b"EsimdDenseQ6KDpasKernelI"):
        for panel in (b"Li2ELb0E", b"Li3ELb0E", b"Li3ELb1E", b"Li4ELb0E"):
            expected.add(family + b"Li8ELi2ELi1ELi4E" + panel)
    found = set()
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name = block.split(b"\n", 1)[0].strip()
            kernel = next((tag for tag in expected if tag in name), None)
            if kernel is None:
                continue
            info = block.split(b"\x00", 1)[0]
            if b"execution_env:" not in info:
                continue
            if (not re.search(rb"\bgrf_count:\s*128\b", info)
                    or re.search(rb"\b(?:spill|private|scratch)_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"Unexpected GRF, spill, private or scratch in {name!r}")
            found.add(kernel)
    if expected - found:
        raise AssertionError(f"Missing JIT .ze_info for {sorted(expected - found)}")
    print(f"JIT .ze_info entries={len(found)} grf=128 spill=0 private=0 scratch=0")


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20k-") as directory:
        exe = Path(directory) / "w20k_test"
        env = dict(os.environ, TMPDIR=directory)
        command = ["icpx" if gpu else "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                   *include_flags(), f"-I{MODELS}"]
        if gpu:
            device = env.get("B70_TEST_SYCL_DEVICE", "level_zero:5")
            if device != "level_zero:5":
                raise ValueError("Wave-20K standalone gate requires level_zero:5")
            command += ["-DTEST_GPU_MODE", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
                        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
            cache = Path(directory) / "cache"
            env.update(ONEAPI_DEVICE_SELECTOR=device, SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                       SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", B70_DENSE_DPAS_PREFILL_MT="1",
                       B70_DENSE_DPAS_BOUNDED_TAIL="1")
        else:
            command.append("-DB70_SHARED_HOST_ONLY")
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*command, "-ffp-contract=off", str(SOURCE), "-o", str(exe)], cwd=directory,
                       env=env, check=True, timeout=300)
        result = subprocess.run([str(exe), *(["--gpu"] if gpu else [])], cwd=directory, env=env,
                                text=True, stdout=subprocess.PIPE, timeout=None if gpu else 60)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        if gpu:
            audit_jit(cache)
        return result.stdout


class DeepSeek41Wave20KTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu for level_zero:5)")
    def test_gpu(self):
        self.assertRegex(build_and_run(gpu=True), r"GPU checks=[1-9]\d* failures=0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
