"""CPU-only Wave-20X fast Engram reader tests: -O2 (with the real-NVMe ABBA when the 1214 shard is present),
ASan+UBSan, and TSan (full concurrency stress; the NVMe timing is skipped there). TMPDIR must support sparse files.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().with_suffix(".cpp")
INCLUDE = SOURCE.parents[1] / "include"


class TestEngramFast(unittest.TestCase):
    def compile_and_run(self, flags, env=None, wrapper=()):
        with tempfile.TemporaryDirectory(prefix="dsv41-w20x-build-") as tmp:
            binary = Path(tmp) / SOURCE.stem
            subprocess.run([
                "g++", "-std=c++20", "-pthread", "-ffp-contract=off",
                "-DB70_SHARED_HOST_ONLY", "-Wall", "-Wextra", "-Werror",
                "-I", INCLUDE / "runtime", "-I", INCLUDE / "loaders",
                *flags, SOURCE, "-o", binary,
            ], check=True)
            out = subprocess.run([*wrapper, binary], check=True, env={**os.environ, **(env or {})},
                                 capture_output=True, text=True)
            print(out.stdout, end="")
            self.assertIn("ALL PASS", out.stdout)

    def test_optimized(self):
        self.compile_and_run(["-O2"])

    def test_address_undefined(self):
        self.compile_and_run(
            ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
             "-fno-sanitize-recover=undefined"],
            env={"W20X_SKIP_NVME": "1"},
        )

    def test_thread(self):
        # TSan's shadow layout rejects this kernel's high-entropy ASLR; disable randomization for this process only.
        self.compile_and_run(
            ["-O1", "-g", "-fsanitize=thread"],
            env={"W20X_SKIP_NVME": "1", "TSAN_OPTIONS": "halt_on_error=1"},
            wrapper=("setarch", "-R"),
        )


if __name__ == "__main__":
    unittest.main()
