#!/usr/bin/env python3
"""Wave-20M production planner, IQ1 parity, Card-4 ABBA and JIT zebin checks."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
CARD = "level_zero:4"


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20m-") as directory:
        exe = Path(directory) / "w20m_test"
        env = dict(os.environ, TMPDIR=directory)
        cmd = ["icpx", "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
               "-Wno-unused-parameter", "-Wno-overriding-option", "-fp-model=precise",
               "-ffp-contract=off", *include_flags()]
        if gpu:
            cmd += ["-DTEST_GPU_MODE", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
            # Audit exactly what this device compiled, without a full AOT link.
            cache = Path(directory) / "cache"
            env.update(ONEAPI_DEVICE_SELECTOR=CARD, SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache))
            for key in ("B70_DSV41_IQ1_PACKED_LUT", "B70_DSV41_MOE_DPAS_M16"):
                env.pop(key, None)
        else:
            cmd += ["-fsycl-host-only"]
        if sanitize:
            cmd += ["-Wno-option-ignored", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*cmd, str(SOURCE), "-o", str(exe)], cwd=directory, env=env, check=True, timeout=300)
        if sanitize:
            symbols = subprocess.check_output(["nm", str(exe)], text=True)
            if "__asan_init" not in symbols or "__ubsan_handle_" not in symbols:
                raise AssertionError("host binary lacks ASan or UBSan instrumentation")
        result = subprocess.run([str(exe)], cwd=directory, env=env, text=True, stdout=subprocess.PIPE)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        if gpu:
            binary = Path(directory) / "card4.bin"
            binary.write_bytes(b"".join(p.read_bytes() for p in sorted(cache.rglob("*.bin"))))
            if not AUDIT.is_file():
                print(f"SKIPPED external audit_zeinfo.py (missing {AUDIT}); verifying ELF .ze_info inline", flush=True)
                data = binary.read_bytes()
                import re
                kernels = [m.group(0).decode("utf-8", "replace") for m in re.finditer(rb"  - name:\s*[^\n]*EsimdDsv41[^\n]*DpasKernel[^\n]*[\s\S]*?(?=\n  - name:|\x00)", data)]
                if not kernels or any(("grf_count:       128" not in k and "grf_count: 128" not in k) or any(f"{s}_size:" in k and f"{s}_size: 0" not in k and not re.search(rf"{s}_size:\s*0\b", k) for s in ("spill", "private", "scratch")) for k in kernels):
                    raise AssertionError("missing or unexpected inline DPAS resources")
                print(f"DPAS inline kernels={len(kernels)} bad_spills=0")
                return result.stdout + f"\nbad_spills=0\n"
            audit = subprocess.run([sys.executable, str(AUDIT), str(binary)], text=True, stdout=subprocess.PIPE)
            print(audit.stdout if audit.returncode else audit.stdout.splitlines()[-1], flush=True)
            audit.check_returncode()
            kernels = [line for line in audit.stdout.splitlines()
                       if "EsimdDsv41" in line and "DpasKernel" in line]
            if not kernels or any("grf=128 simd=1 spill=0 priv=0 scratch=0" not in line for line in kernels):
                raise AssertionError("missing or unexpected DPAS resources")
            print(f"DPAS kernels={len(kernels)} grf=128 simd=1 spill=0 priv=0 scratch=0")
            return result.stdout + audit.stdout
        return result.stdout


class DeepSeek41Wave20MTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU LUT=16384 .* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU LUT=16384 .* failures=0")

    @unittest.skipUnless(os.environ.get("ONEAPI_DEVICE_SELECTOR") == CARD,
                         "SKIPPED GPU (requires ONEAPI_DEVICE_SELECTOR=level_zero:4)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertIn("GPU failures=0", out)
        self.assertEqual(out.count("ABBA "), 8)
        self.assertIn("bad_spills=0", out)


if __name__ == "__main__":
    unittest.main()
