#!/usr/bin/env python3
"""Wave-20J CPU, ASan/UBSan and optional standalone Card 5 JIT gate."""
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
DEVICE = os.environ.get("B70_TEST_SYCL_DEVICE")
if "--gpu" in sys.argv:
    sys.argv.remove("--gpu")
    DEVICE = DEVICE or "level_zero:5"


def audit_jit(cache):
    # A JIT executable embeds SPIR-V. NEO's native ELF, when exposed by
    # the SYCL persistent cache, contains the compiler's .ze_info YAML.
    found = set()
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name = block.split(b"\n", 1)[0]
            if not any(tag in name for tag in (b"PackF32ToFp16Kernel", b"SwiGluClampF16Kernel",
                                               b"EsimdDsv41Q8PFp16", b"EsimdXmxQ8PFp16Kernel")):
                continue
            info = block.split(b"\x00", 1)[0]
            if b"execution_env:" not in info:
                continue
            if (not re.search(rb"grf_count:\s*128\b", info)
                    or re.search(rb"\b(?:spill|private|scratch)_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"Unexpected GRF, spill, private or scratch in {name!r}")
            if any(tag in name for tag in (b"PackF32ToFp16Kernel", b"SwiGluClampF16Kernel", b"EsimdDsv41Q8PFp16")):
                found.add(name)
    if len(found) < 3:
        print(f"SKIPPED complete spill audit, JIT cache exposed {len(found)}/3 Wave-20J entries")
    else:
        print(f"JIT .ze_info entries={len(found)} grf=128 spill=0 private=0 scratch=0")


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20j-") as directory:
        exe = Path(directory) / "w20j_test"
        env = dict(os.environ, TMPDIR=directory)
        command = [
            "icpx" if gpu else "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            *include_flags(), f"-I{MODELS}",
        ]
        if gpu:
            if DEVICE != "level_zero:5":
                raise ValueError("Wave-20J standalone gate requires level_zero:5")
            command += ["-DTEST_GPU_MODE", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
                        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
            cache = Path(directory) / "cache"
            env.update(ONEAPI_DEVICE_SELECTOR=DEVICE, SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache))
        else:
            command.append("-DB70_SHARED_HOST_ONLY")
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*command, "-ffp-contract=off", str(SOURCE), "-o", str(exe)], cwd=directory,
                       env=env, check=True, timeout=300)
        result = subprocess.run([str(exe), *(["--gpu"] if gpu else [])], cwd=directory, env=env,
                                text=True, stdout=subprocess.PIPE, timeout=300)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        if gpu:
            audit_jit(cache)
        return result.stdout


class DeepSeek41Wave20JTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    @unittest.skipUnless(DEVICE, "SKIPPED GPU (use --gpu or set B70_TEST_SYCL_DEVICE)")
    def test_gpu(self):
        self.assertRegex(build_and_run(gpu=True), r"GPU checks=[1-9]\d* failures=0")


if __name__ == "__main__":
    unittest.main()
