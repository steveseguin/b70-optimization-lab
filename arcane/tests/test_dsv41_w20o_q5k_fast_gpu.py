#!/usr/bin/env python3
"""Wave-20O CPU and sanitizer gates. Use --gpu for the Card 4 AOT parity/M-invariance/ABBA run and spill audit."""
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
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
EXPECTED_KERNELS = (
    b"EsimdDsv41Q5KDecodeKernelILi4ELi1ELi10ELb0E",
    b"EsimdDsv41Q5KDecodeKernelILi8ELi1ELi10ELb0E",
    b"EsimdDsv41Q5KDecodeKernelILi4ELi1ELi5ELb0E",
    b"EsimdDsv41Q5KDecodeKernelILi8ELi1ELi5ELb0E",
    b"EsimdDsv41Q5KDecodeKernelILi4ELi1ELi16ELb1E",
    b"EsimdDsv41Q5KDecodeKernelILi8ELi1ELi16ELb1E",
    b"EsimdDsv41Q5KDecodeKernelILi4ELi2ELi8ELb1E",
    b"EsimdDsv41Q5KDecodeKernelILi8ELi2ELi8ELb1E",
)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def audit_binary(exe):
    """AOT (intel_gpu_bmg_g31) binaries carry the zebin, so audit_zeinfo.py reads the executable directly."""
    if not AUDIT.is_file():
        raise AssertionError(f"Missing audit_zeinfo.py at {AUDIT}")
    out = subprocess.run([sys.executable, "-I", str(AUDIT), str(exe), "Dsv41Q5K|PackF16Sum"],
                         text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    print(out.stdout, end="")
    if out.returncode != 0 or "bad_spills=0" not in out.stdout:
        raise AssertionError("audit_zeinfo.py failed")
    if re.search(r"\b(?:spill|private|scratch)\w*[=:]\s*[1-9]", out.stdout):
        raise AssertionError("non-zero spill/private/scratch in audit")
    out_b = out.stdout.encode("utf-8", errors="replace")
    missing = [k.decode("ascii") for k in EXPECTED_KERNELS if k not in out_b]
    if missing:
        raise AssertionError(f"Missing expected .ze_info kernels: {missing}")


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20o-") as directory:
        exe = Path(directory) / "w20o_test"
        env = dict(os.environ, TMPDIR=directory)
        command = ["icpx" if gpu else "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                   *include_flags(), f"-I{MODELS}"]
        if gpu:
            device = env.get("B70_TEST_SYCL_DEVICE", "level_zero:4")
            if device != "level_zero:4":
                raise ValueError("Wave-20O Track A standalone gate requires level_zero:4")
            command += ["-DTEST_GPU_MODE", "-fsycl", "-fsycl-targets=intel_gpu_bmg_g31", "-Wno-overriding-option",
                        "-fp-model=precise", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
            env.update(ONEAPI_DEVICE_SELECTOR=device)
        else:
            command.append("-DB70_SHARED_HOST_ONLY")
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*command, "-ffp-contract=off", str(SOURCE), "-o", str(exe)], cwd=directory,
                       env=env, check=True, timeout=900)
        if gpu:
            audit_binary(exe)
        result = subprocess.run([str(exe), *(["--gpu"] if gpu else [])], cwd=directory, env=env,
                                text=True, stdout=subprocess.PIPE, timeout=1500 if gpu else 60)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        return result.stdout


class DeepSeek41Wave20OTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu for level_zero:4)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        rows = re.search(r"M-invariance rows memcmp==0: (\d+)/(\d+)", out)
        if rows is None:
            self.fail("missing M-invariance summary")
        self.assertEqual(rows.group(1), rows.group(2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
