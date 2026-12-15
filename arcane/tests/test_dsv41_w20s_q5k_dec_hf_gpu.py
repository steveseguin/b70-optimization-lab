#!/usr/bin/env python3
"""Wave-20S Track C CPU validation, Xe-LPG syntax and optional Card 5 decode gates."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = SOURCE.parents[1] / "src/models"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULT = re.compile(r"Fault response|CAT error|engine reset|GPU HANG|coredump|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def audit_jit(cache):
    """Require both RCs for all five decode splits in this run's SYCL cache."""
    splits = [(1, 16, 1), (2, 8, 1), (4, 2, 0), (2, 4, 0), (1, 5, 0)]
    expected = {f"EsimdDsv41Q5KDecodeHfKernelILi{rc}ELi{wn}ELi{wk}ELb{grouped}EE".encode()
                for rc in (4, 8) for wn, wk, grouped in splits}
    found = set()
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name, _, info = block.partition(b"\n")
            if b"EsimdDsv41Q5KDecodeHfKernel" not in name:
                continue
            info = info.split(b"\0", 1)[0]
            if (b"execution_env:" not in info or not re.search(rb"\bgrf_count:\s*128\b", info)
                    or re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"unexpected GRF or spill/private/scratch usage in {name!r}")
            found.update(tag for tag in expected if tag in name)
    if found != expected:
        raise AssertionError(f"missing JIT kernels {expected - found}")
    print(f"JIT .ze_info entries={len(found)} grf=128 bad_spills=0", flush=True)


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *args], text=True, timeout=60)


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20s-q5k-") as directory:
        exe = Path(directory) / "test"
        cache = Path(directory) / "cache"
        env = dict(os.environ, TMPDIR=directory)
        if gpu:
            if env.get("ZE_AFFINITY_MASK", "5") != "5":
                raise ValueError("Wave-20S Track C requires ZE_AFFINITY_MASK=5")
            env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0",
                       SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
            compiler = Path(ICPX).resolve().parents[1]
            libs = [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
            if env.get("LD_LIBRARY_PATH"):
                libs.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
            command = [ICPX, *FLAGS, *SYCL, "-DTEST_GPU_MODE"]
        else:
            command = ["g++", *FLAGS, "-DB70_SHARED_HOST_ONLY"]
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*command, "-ffp-contract=off", str(SOURCE), "-o", str(exe)],
                       env=env, cwd=directory, check=True, timeout=900)
        if gpu:
            cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
            if not cursor:
                raise AssertionError("missing kernel journal cursor")
        try:
            out = subprocess.run([str(exe)], env=env, cwd=directory, text=True, stdout=subprocess.PIPE,
                                 timeout=1200 if gpu else 60)
            print(out.stdout, end="", flush=True)
        finally:
            if gpu:
                faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULT.search(line)]
                print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
                if faults:
                    raise AssertionError("\n".join(faults))
        out.check_returncode()
        if gpu:
            audit_jit(cache)
        return out.stdout


class DeepSeek41Wave20STests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    def test_syntax(self):
        # The Xe-LPG fallback in xe2_gemv.hpp leaves three parameters unused.
        for flags in (["-DTEST_GPU_MODE"], ["-DB70_XE_LPG=1", "-Wno-error=unused-parameter"]):
            subprocess.run([ICPX, *FLAGS, *SYCL, "-fsyntax-only", *flags, str(SOURCE)], check=True, timeout=900)
        mla_tu = SOURCE.resolve().parents[1] / "src/models/mla_moe_tu.cpp"
        subprocess.run([ICPX, *FLAGS, *SYCL, "-fsyntax-only", "-DB70_XE_LPG=1",
                        "-Wno-error=unused-parameter", str(mla_tu)], check=True, timeout=900)

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu on Card 5)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertIn("0-ULP parity memcmp==0: 42/42", out)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        rows = re.findall(r"ABBA (\w+)\s+M=(\d+) mode=(\S+).*speedup=([\d.]+)x", out)
        expected = {(name, str(m), "kernel" if name == "wo_a" else "pack+kernel")
                    for name in ("wo_a", "wo_b", "sh_down") for m in (4 if name == "wo_b" else 1, 6)}
        self.assertCountEqual([row[:3] for row in rows], expected)
        for name, m, _, speedup in rows:
            with self.subTest(shape=name, M=m):
                self.assertGreaterEqual(float(speedup), 1.08)


if __name__ == "__main__":
    unittest.main(verbosity=2)
