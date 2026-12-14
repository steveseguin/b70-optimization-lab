#!/usr/bin/env python3
"""Issue #250: CPU, ASan/UBSan, and optional Card-5 GPU 0-ULP parity gate for Gemma-4 Q4_K/Q4_K_P M=256 Q/K/V split reuse."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS_DIR = Path(__file__).resolve().parents[1] / "src/models"
DEVICE = os.environ.get("B70_TEST_SYCL_DEVICE")


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="gemma4-q4k250-") as directory:
        exe = Path(directory) / "qkv250"
        env = dict(os.environ, TMPDIR=directory)
        command = [
            "icpx" if gpu else "g++",
            "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            *include_flags(),
            f"-I{MODELS_DIR}",
        ]
        if gpu:
            command += [
                "-DTEST_GPU_MODE",
                "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
                "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
            ]
            env["B70_XMX_PREFILL"] = "1"
            selected = env.get("ONEAPI_DEVICE_SELECTOR", "")
            if DEVICE != "level_zero:gpu" or not re.fullmatch(r"level_zero:\d+", selected):
                env["ONEAPI_DEVICE_SELECTOR"] = DEVICE
        else:
            command += ["-DB70_SHARED_HOST_ONLY", "-ffp-contract=off"]
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*command, str(SOURCE), "-o", str(exe)], cwd=directory, env=env,
                       check=True, timeout=300)
        args = ["--gpu"] if gpu else []
        result = subprocess.run([str(exe), *args], cwd=directory, env=env,
                                text=True, stdout=subprocess.PIPE, timeout=300)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        return result.stdout


class Gemma4Q4kQkvSplit250Tests(unittest.TestCase):
    def test_cpu(self):
        out = build_and_run()
        self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        out = build_and_run(sanitize=True)
        self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")

    @unittest.skipUnless(DEVICE, "SKIPPED GPU (set B70_TEST_SYCL_DEVICE to opt in)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")


if __name__ == "__main__":
    unittest.main()
