#!/usr/bin/env python3
"""Host-only Muse Glimmer 1.5 projector checks. No SYCL toolchain required."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from arcane_include import ARCANE, include_flags


class MuseVisionHost(unittest.TestCase):
    def build_run(self, sanitize=False):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "vision_host"
            flags = ["g++", "-std=c++20", "-DB70_SHARED_HOST_ONLY", "-Wall", "-Wextra", "-ffp-contract=off"]
            if sanitize:
                flags += ["-O1", "-g", "-fsanitize=address,undefined",
                          "-fno-omit-frame-pointer", "-fno-pie", "-no-pie"]
                empty = Path(tmp) / "probe"
                probe = subprocess.run([*flags, "-x", "c++", "-", "-o", empty],
                                       input=b"int main() {}", timeout=30)
                if probe.returncode:
                    self.skipTest("SKIPPED g++ ASan/UBSan unavailable")
            else:
                flags.append("-O2")
            subprocess.run([*flags, f"-I{ARCANE / 'src/models'}", *include_flags(),
                            Path(__file__).with_suffix(".cpp"), "-o", exe], check=True, timeout=180)
            env = dict(os.environ, UBSAN_OPTIONS="halt_on_error=1")
            if sanitize:
                # Some sandboxes disallow LeakSanitizer's process inspection.
                # Probe the empty executable before testing the actual code.
                result = subprocess.run([empty], capture_output=True, timeout=10, env=env)
                if b"LeakSanitizer has encountered a fatal error" in result.stderr:
                    print("SKIPPED LeakSanitizer process inspection (sandbox)", flush=True)
                    env["ASAN_OPTIONS"] = env.get("ASAN_OPTIONS", "") + ":detect_leaks=0"
                else:
                    result.check_returncode()
            subprocess.run([exe], check=True, timeout=60, env=env)

    def test_optimized(self):
        self.build_run()

    def test_sanitizers(self):
        self.build_run(sanitize=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
