"""CPU-only Wave-20S Engram sidecar tests. TMPDIR must support sparse files."""

from pathlib import Path
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().with_suffix(".cpp")
INCLUDE = SOURCE.parents[1] / "include"


class TestEngramSidecars(unittest.TestCase):
    def compile_and_run(self, *flags):
        with tempfile.TemporaryDirectory(prefix="dsv41-w20s-build-") as tmp:
            binary = Path(tmp) / SOURCE.stem
            subprocess.run([
                "g++", "-std=c++20", "-pthread", "-ffp-contract=off",
                "-DB70_SHARED_HOST_ONLY", "-Wall", "-Wextra", "-Werror",
                "-I", INCLUDE / "runtime", "-I", INCLUDE / "loaders",
                *flags, SOURCE, "-o", binary,
            ], check=True)
            subprocess.run([binary], check=True)

    def test_optimized(self):
        self.compile_and_run("-O2")

    def test_sanitized(self):
        self.compile_and_run(
            "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-fno-sanitize-recover=undefined", "-no-pie",
        )


if __name__ == "__main__":
    unittest.main()
