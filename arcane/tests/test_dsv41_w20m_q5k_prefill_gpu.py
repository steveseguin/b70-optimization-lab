#!/usr/bin/env python3
"""Wave-20M CPU and sanitizer gates. Use --gpu for the Card 5 JIT parity/ABBA benchmark and spill audit."""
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
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")

# Exact template arguments: <MT_M, WG_N, RP, GROUPED, CAT_HF> and <SWIGLU>.
EXPECTED = {b"EsimdDsv41Q5KPrefillKernelILi4ELi4ELi1ELb0ELb0E", b"EsimdDsv41Q5KPrefillKernelILi4ELi4ELi2ELb0ELb0E",
            b"EsimdDsv41Q5KPrefillKernelILi4ELi4ELi1ELb1ELb0E", b"EsimdDsv41Q5KPrefillKernelILi4ELi4ELi1ELb1ELb1E",
            b"PackF16SumKernelILb0E", b"PackF16SumKernelILb1E"}


def audit_jit(cache, directory):
    found = set()
    bins = []
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name = block.split(b"\n", 1)[0].strip()
            kernel = next((tag for tag in EXPECTED if tag in name), None)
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
            bins.append(path)
    if EXPECTED - found:
        raise AssertionError(f"Missing JIT .ze_info for {sorted(EXPECTED - found)}")
    print(f"JIT .ze_info entries={len(found)} grf=128 spill=0 private=0 scratch=0")
    # The shared audit script skips an ELF at offset 0 (host binary), so pad each cached zebin.
    if AUDIT.is_file():
        for i, path in enumerate(sorted(set(bins))):
            padded = Path(directory) / f"zebin{i}.bin"
            padded.write_bytes(b"\0" * 64 + path.read_bytes())
            out = subprocess.run([sys.executable, "-I", str(AUDIT), str(padded), "Dsv41Q5KPrefill|PackF16Sum"],
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            print(out.stdout, end="")
            if out.returncode != 0 or "bad_spills=0" not in out.stdout:
                raise AssertionError("audit_zeinfo.py failed")


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20m-") as directory:
        exe = Path(directory) / "w20m_test"
        env = dict(os.environ, TMPDIR=directory)
        command = ["icpx" if gpu else "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                   *include_flags(), f"-I{MODELS}"]
        if gpu:
            device = env.get("B70_TEST_SYCL_DEVICE", "level_zero:5")
            if device != "level_zero:5":
                raise ValueError("Wave-20M standalone gate requires level_zero:5")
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
                       env=env, check=True, timeout=600)
        result = subprocess.run([str(exe), *(["--gpu"] if gpu else [])], cwd=directory, env=env,
                                text=True, stdout=subprocess.PIPE, timeout=1500 if gpu else 60)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        if gpu:
            audit_jit(cache, directory)
        return result.stdout


class DeepSeek41Wave20MTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu for level_zero:5)")
    def test_gpu(self):
        self.assertRegex(build_and_run(gpu=True), r"GPU checks=[1-9]\d* failures=0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
