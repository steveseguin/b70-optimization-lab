#!/usr/bin/env python3
"""Wave-21D V5 syntax, 0-ULP, spill, fault, and three-candidate Card-5 ABBA gate."""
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
AUDIT = Path("/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
EXPECTED = {
    b"EsimdDsv41Q5KPrefillV4KernelILi8ELi2ELi4ELb0ELb0ELb1EE",
    b"EsimdDsv41Q5KPrefillV4KernelILi8ELi2ELi4ELb1ELb1ELb1EE",
    b"EsimdDsv41Q5KPrefillV5KernelILi8ELi4ELb1ELb1ELi1ELb1EE",
    b"EsimdDsv41Q5KPrefillV5KernelILi8ELi2ELb0ELb0ELi2ELb0EE",
    b"EsimdDsv41Q5KPrefillV5KernelILi8ELi2ELb1ELb1ELi2ELb0EE",
}
FAULT = re.compile(r"Fault response|CAT error|engine reset|GPU HANG|devcoredump|coredump|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *args], text=True, timeout=60)


def kernel_journal_cursor():
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not cursor:
        raise AssertionError("missing kernel journal cursor")
    return cursor


def new_kernel_faults(cursor):
    return [line for line in journal("--after-cursor", cursor).splitlines() if FAULT.search(line)]


def audit_jit(cache):
    found, names = set(), set()
    audited = 0
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        if b"EsimdDsv41Q5KPrefillV5Kernel" in data:
            result = subprocess.run(
                [sys.executable, str(AUDIT), str(path), r"EsimdDsv41Q5KPrefillV[45]Kernel"],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
            print(result.stdout, end="", flush=True)
            result.check_returncode()
            audited += 1
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name, _, info = block.partition(b"\n")
            if b"EsimdDsv41Q5KPrefillV4Kernel" not in name and b"EsimdDsv41Q5KPrefillV5Kernel" not in name:
                continue
            info = info.split(b"\0", 1)[0]
            if (b"execution_env:" not in info
                    or not re.search(rb"\bgrf_count:\s*128\b", info)
                    or not re.search(rb"\bsimd_size:\s*1\b", info)
                    or re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"bad GRF/SIMD/spill/private/scratch usage in {name!r}")
            names.add(name)
            found.update(tag for tag in EXPECTED if tag in name)
    if found != EXPECTED:
        raise AssertionError(f"missing JIT kernels {EXPECTED - found}")
    if audited == 0:
        raise AssertionError("no JIT V5 binary audited by audit_zeinfo.py")
    print(f"JIT .ze_info entries={len(names)} grf=128 simd=1 spill=0 priv=0 scratch=0", flush=True)


def syntax():
    common = [ICPX, *FLAGS, *SYCL, "-fsyntax-only", "-Wno-error=unused-parameter"]
    subprocess.run([*common, "-DTEST_GPU_MODE", str(SOURCE)], check=True, timeout=180)
    print("XE2_SYNTAX_OK", flush=True)
    subprocess.run([*common, "-DB70_XE_LPG=1", str(SOURCE)], check=True, timeout=180)
    print("XELPG_SYNTAX_OK", flush=True)


def build_and_run_gpu():
    tmp = os.environ.get("TMPDIR", "/mnt/fast-ai/tmp")
    with tempfile.TemporaryDirectory(prefix="dsv41-w21d-", dir=tmp if Path(tmp).is_dir() else None) as directory:
        exe = Path(directory) / "test"
        cache = Path(directory) / "cache"
        env = dict(os.environ, TMPDIR=directory)
        env.pop("ZE_AFFINITY_MASK", None)
        env.update(ONEAPI_DEVICE_SELECTOR="level_zero:5", SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                   SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        compiler = Path(ICPX).resolve().parents[1]
        libs = [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
        if env.get("LD_LIBRARY_PATH"):
            libs.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
        subprocess.run([ICPX, *FLAGS, *SYCL, "-DTEST_GPU_MODE", "-ffp-contract=off", str(SOURCE), "-o", str(exe)],
                       env=env, cwd=directory, check=True, timeout=240)
        cursor = kernel_journal_cursor()
        try:
            out = subprocess.run([str(exe), "--gpu"], env=env, cwd=directory, text=True,
                                 stdout=subprocess.PIPE, timeout=900)
            print(out.stdout, end="", flush=True)
        finally:
            faults = new_kernel_faults(cursor)
            for line in faults:
                print("FAULT:", line, flush=True)
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError("new GPU fault lines in kernel journal")
        out.check_returncode()
        audit_jit(cache)
        return out.stdout


class DeepSeek41Wave21DTests(unittest.TestCase):
    def test_syntax(self):
        syntax()

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu; physical Card 5 only)")
    def test_gpu(self):
        out = build_and_run_gpu()
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        rows = re.search(r"0-ULP memcmp==0: (\d+)/(\d+)", out)
        if rows is None:
            self.fail("missing parity summary")
        self.assertEqual(rows.group(1), rows.group(2))
        self.assertEqual(len(re.findall(r"^ABBA ", out, re.M)), 12)
        self.assertNotIn("exact=no", out)
        self.assertIn("CANDIDATES=3", out)
        self.assertIn("AGGREGATE_WEIGHTED", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
