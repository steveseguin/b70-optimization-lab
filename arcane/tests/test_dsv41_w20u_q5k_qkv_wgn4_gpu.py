#!/usr/bin/env python3
"""Wave-20U CPU/sanitizer/syntax gates and physical-Card-5 dual-QKV/WG_N=4 calibration."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = SOURCE.parents[1] / "src/models"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
EXPECTED = {
    *(b"EsimdDsv41Q5KDualQkvDecodeKernelILi" + str(rc).encode() + b"ELi1ELi" + str(wk).encode() + b"ELb" + str(uniform).encode() + b"EE"
      for rc in (4, 8) for wk in (4, 10) for uniform in (0, 1)),
    b"EsimdDsv41Q5KPrefillV3KernelILi4ELi4ELi4ELb0ELb0EE",
}
FAULT = re.compile(r"Fault response|CAT error|engine reset|GPU HANG|devcoredump|coredump|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def audit_jit(cache):
    found = set()
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name, _, info = block.partition(b"\n")
            if b"EsimdDsv41Q5KDualQkvDecodeKernel" not in name and b"EsimdDsv41Q5KPrefillV3KernelILi4ELi4E" not in name:
                continue
            info = info.split(b"\0", 1)[0]
            if (b"execution_env:" not in info or not re.search(rb"\bgrf_count:\s*128\b", info)
                    or re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"unexpected GRF or spill/private/scratch usage in {name!r}")
            found.update(tag for tag in EXPECTED if tag in name)
    if found != EXPECTED:
        raise AssertionError(f"missing JIT kernels {EXPECTED - found}")
    print(f"JIT .ze_info entries={len(found)} grf=128 bad_spills=0", flush=True)


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *args], text=True, timeout=60)


def build_and_run(*, sanitize=False, gpu=False):
    tmp = os.environ.get("TMPDIR", "/mnt/fast-ai/tmp-w20u")
    with tempfile.TemporaryDirectory(prefix="dsv41-w20u-", dir=tmp if Path(tmp).is_dir() else None) as directory:
        exe = Path(directory) / "test"
        cache = Path(directory) / "cache"
        env = dict(os.environ, TMPDIR=directory)
        if gpu:
            if env.get("ZE_AFFINITY_MASK") != "5" or env.get("ONEAPI_DEVICE_SELECTOR") != "level_zero:0":
                raise ValueError("Wave-20U requires ZE_AFFINITY_MASK=5 ONEAPI_DEVICE_SELECTOR=level_zero:0")
            env.update(SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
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
            out = subprocess.run([str(exe), *(["--gpu"] if gpu else [])], env=env, cwd=directory,
                                 text=True, stdout=subprocess.PIPE, timeout=1200 if gpu else 60)
            print(out.stdout, end="", flush=True)
        finally:
            if gpu:
                faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULT.search(line)]
                for line in faults:
                    print("FAULT:", line, flush=True)
                print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
                if faults:
                    raise AssertionError("new GPU fault lines in kernel journal")
        out.check_returncode()
        if gpu:
            audit_jit(cache)
        return out.stdout


def syntax(source, *defines):
    subprocess.run([ICPX, *FLAGS, *SYCL, "-fsyntax-only", "-Wno-error=unused-parameter", *defines, str(source)],
                   check=True, timeout=900)


class DeepSeek41Wave20UTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    def test_syntax(self):
        syntax(SOURCE, "-DTEST_GPU_MODE")
        syntax(SOURCE, "-DB70_XE_LPG=1")
        tu = MODELS / "mla_moe_tu.cpp"
        syntax(tu, "-DTEST_GPU_MODE")
        syntax(tu, "-DB70_XE_LPG=1")

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu; physical Card 5 only)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        self.assertIn("0-ULP parity memcmp==0: 84/84", out)
        self.assertIn("M-invariance rows memcmp==0: 288/288", out)
        self.assertEqual(len(re.findall(r"^ABBA ", out, re.M)), 30)
        self.assertEqual(len(re.findall(r"^ABBA dual_qkv_.* exact=no", out, re.M)), 10)
        self.assertEqual(len(re.findall(r"^ABBA dual_qkv_.* exact=yes", out, re.M)), 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
