#!/usr/bin/env python3
"""Wave-21M Track A (Z161): Balanced Q5_K V6 prefill gate (syntax, cosine, determinism, spill, fault, ABBA).

Physical Card 4 only (level_zero:4, NEO 26.44 user-space driver). Scratch and the persistent JIT
cache live under /tmp/w21m_a. Run with --gpu for the Card-4 stage; without it the GPU stage prints
an explicit SKIPPED line.
"""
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
SCRATCH = Path("/tmp/w21m_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
V6 = b"EsimdDsv41Q5KPrefillV6Kernel"
# C1 instantiations the gate launches: dense WN = 8/4/2/1, grouped CAT_HF wo_a WN = 8.
EXPECTED = {
    b"EsimdDsv41Q5KPrefillV6KernelILi4ELi8ELb0ELb0EE",
    b"EsimdDsv41Q5KPrefillV6KernelILi4ELi4ELb0ELb0EE",
    b"EsimdDsv41Q5KPrefillV6KernelILi4ELi2ELb0ELb0EE",
    b"EsimdDsv41Q5KPrefillV6KernelILi4ELi1ELb0ELb0EE",
    b"EsimdDsv41Q5KPrefillV6KernelILi4ELi8ELb1ELb1EE",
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
    found, audited = set(), 0
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data or V6 not in data:
            continue
        result = subprocess.run([sys.executable, str(AUDIT), str(path), r"EsimdDsv41Q5KPrefillV6Kernel"],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        audited += 1
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name, _, info = block.partition(b"\n")
            if V6 not in name:
                continue
            info = info.split(b"\0", 1)[0]
            if (b"execution_env:" not in info
                    or not re.search(rb"\bgrf_count:\s*128\b", info)
                    or not re.search(rb"\bsimd_size:\s*1\b", info)
                    or re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"bad GRF/SIMD/spill/private/scratch usage in {name!r}")
            found.update(tag for tag in EXPECTED if tag in name)
    if found != EXPECTED:
        raise AssertionError(f"missing JIT V6 kernels {EXPECTED - found}")
    print(f"JIT V6 .ze_info zebins={audited} kernels={len(found)} grf=128 simd=1 spill=0 priv=0 scratch=0 "
          "bad_spills=0", flush=True)


def syntax():
    common = [ICPX, *FLAGS, *SYCL, "-fsyntax-only"]
    subprocess.run([*common, "-DTEST_GPU_MODE", str(SOURCE)], check=True, timeout=300)
    print("XE2_BMG_SYNTAX_OK", flush=True)
    subprocess.run([*common, "-DB70_XE_LPG=1", str(SOURCE)], check=True, timeout=300)
    print("XELPG_SYNTAX_OK", flush=True)


def card4_env(directory, cache):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ZE_AFFINITY_MASK", None)
    env.update(ONEAPI_DEVICE_SELECTOR="level_zero:4", SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
               SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"))
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    return env


def build_and_run_gpu():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    cache = SCRATCH / "cache"
    if os.environ.get("V6_FRESH_CACHE", "1") == "1" and cache.exists():
        shutil.rmtree(cache)
    with tempfile.TemporaryDirectory(prefix="build-", dir=SCRATCH) as directory:
        exe = Path(directory) / "test"
        env = card4_env(directory, cache)
        subprocess.run([ICPX, *FLAGS, *SYCL, "-DTEST_GPU_MODE", "-ffp-contract=off",
                        "-fsycl-device-code-split=per_kernel", str(SOURCE), "-o", str(exe)],
                       env=env, cwd=directory, check=True, timeout=600)
        cursor = kernel_journal_cursor()
        try:
            out = subprocess.run([str(exe), "--gpu"], env=env, cwd=directory, text=True,
                                 stdout=subprocess.PIPE, timeout=3000)
            print(out.stdout, end="", flush=True)
        finally:
            faults = new_kernel_faults(cursor)
            for line in faults:
                print("FAULT:", line, flush=True)
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError("new GPU fault lines in kernel journal")
        out.check_returncode()
        if not os.environ.get("V6_ONLY_SHAPE"):
            audit_jit(cache)
        return out.stdout


class DeepSeek41Wave21MTrackATests(unittest.TestCase):
    def test_syntax(self):
        syntax()

    @unittest.skipUnless(GPU, "SKIPPED GPU stage (use --gpu; physical Card 4 only)")
    def test_gpu(self):
        out = build_and_run_gpu()
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        cos = re.search(r"MIN_COS_V6=([0-9.]+)", out)
        self.assertIsNotNone(cos)
        self.assertGreaterEqual(float(cos.group(1)), 0.99999)
        det = re.search(r"DETERMINISM (\d+)/(\d+) TAIL (\d+)/(\d+) CAT_CONSISTENT (\d+)/(\d+) "
                        r"C2_IDENTITY (\d+)/(\d+)", out)
        self.assertIsNotNone(det)
        for ok, total in zip(det.groups()[::2], det.groups()[1::2]):
            self.assertEqual(ok, total)
        self.assertNotIn("memcmp==0 NO", out)
        self.assertNotIn("==0 NO", out)
        self.assertIn("AGGREGATE M=512", out)
        table = re.search(r"TABLE_CHECK (\d+)/(\d+) buckets", out)
        self.assertIsNotNone(table)
        self.assertEqual(table.group(1), table.group(2))
        self.assertNotIn(" FAIL\n", out)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage (use --gpu; physical Card 4 only)", flush=True)
    unittest.main(verbosity=2)
