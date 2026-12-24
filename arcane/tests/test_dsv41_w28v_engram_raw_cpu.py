"""CPU-only Wave-28V raw MXFP8 Engram reader tests: -O2, ASan+UBSan and TSan. TMPDIR must support sparse files."""

from pathlib import Path
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().with_suffix(".cpp")
INCLUDE = SOURCE.parents[1] / "include"


class TestEngramRaw(unittest.TestCase):
    def compile_and_run(self, *flags, wrapper=()):
        with tempfile.TemporaryDirectory(prefix="dsv41-w28v-build-") as tmp:
            binary = Path(tmp) / SOURCE.stem
            subprocess.run([
                "g++", "-std=c++20", "-pthread", "-ffp-contract=off",
                "-DB70_SHARED_HOST_ONLY", "-Wall", "-Wextra", "-Werror",
                "-I", INCLUDE / "runtime", "-I", INCLUDE / "loaders",
                *flags, SOURCE, "-o", binary,
            ], check=True)
            subprocess.run([*wrapper, binary], check=True, timeout=120)

    def test_optimized(self):
        self.compile_and_run("-O2")

    def test_address_undefined(self):
        self.compile_and_run("-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                             "-fno-sanitize-recover=undefined", "-no-pie")

    def test_thread(self):
        # TSan's shadow layout rejects this kernel's high-entropy ASLR.
        self.compile_and_run("-O1", "-g", "-fsanitize=thread", wrapper=("setarch", "-R"))


if __name__ == "__main__":
    unittest.main()
