#!/usr/bin/env python3
"""Wave-21G #440. CPU + sanitizers by default, --syntax adds both SYCL
targets, --gpu adds Card 5 parity, ABBA, kernel journal and JIT .ze_info.
"""
import itertools
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
if __package__:
    from .arcane_include import include_flags
else:
    from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GPU = "--gpu" in sys.argv
SYNTAX = GPU or "--syntax" in sys.argv
for flag in ("--syntax", "--gpu"):
    if flag in sys.argv:
        sys.argv.remove(flag)

COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", *include_flags(), f"-I{SOURCE.parents[1] / 'src/models'}"]
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SYCL = [ICPX, *COMMON, "-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
KERNEL = "Dsv41LosslessWoA1LaunchKernel"
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


class Wave21GLosslessWoA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21g-woa-", dir=SOURCE.parents[2])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "woa"
        self.env = dict(os.environ, TMPDIR=tmp.name)

    def run_out(self, *cmd, timeout=600):
        run = subprocess.run(cmd, cwd=self.root, env=self.env, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=timeout)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def cpu(self, *flags):
        self.run_out("g++", *COMMON, "-Werror", "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY",
                     *flags, SOURCE, "-o", self.exe)
        self.assertIn("CPU offsets=294912 validation=PASS failures=0", self.run_out(self.exe))

    def test_cpu(self):
        self.cpu()

    def test_cpu_sanitizers(self):
        self.env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
        self.cpu("-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                 "-fno-omit-frame-pointer", "-no-pie")

    @unittest.skipUnless(SYNTAX, "SKIPPED SYCL syntax (use --syntax or --gpu)")
    def test_device_syntax(self):
        for target, flag in (("intel_gpu_bmg_g21", "-Werror"), ("intel_gpu_mtl_u", "-DB70_XE_LPG=1")):
            self.run_out(*SYCL, "-fsyntax-only", f"-fsycl-targets={target}", flag, SOURCE)
            print(f"SYNTAX_OK {target}", flush=True)

    def audit(self, cache):
        # audit_zeinfo skips an ELF at offset zero as the host executable.
        padded = self.root / "woa-zebins.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                blob = path.read_bytes()
                if b".ze_info" in blob and KERNEL.encode() in blob:
                    dst.write(bytes(64))
                    dst.write(blob)
        self.assertGreater(padded.stat().st_size, 0, "missing candidate JIT zebins")
        out = self.run_out(sys.executable, "-I", AUDIT.resolve(), padded, KERNEL)
        self.assertRegex(out, r"\bbad_spills=0\b")
        found = set()
        for row in out.splitlines():
            if "[zebin " not in row or KERNEL not in row:
                continue
            self.assertIn("spill=0 priv=0 scratch=0", row)
            if "grf=None" in row:  # duplicate symbol metadata, no execution_env
                continue
            self.assertIn("grf=128 simd=16 ", row)
            match = re.search(KERNEL + r"ILi([1-8])E", row)
            self.assertIsNotNone(match, row)
            found.add(int(match[1]))
        self.assertEqual(found, set(range(1, 9)))
        print("JIT .ze_info M=1..8 grf=128 simd=16 bad_spills=0", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, ABBA and JIT audit (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        cache = self.root / "cache"
        self.env.pop("ZE_AFFINITY_MASK", None)
        self.env.update(ONEAPI_DEVICE_SELECTOR="level_zero:5", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                        B70_XMX_PREFILL="1", B70_VERIFY_CHUNK="8", B70_PROF="0",
                        SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        self.run_out(*SYCL, "-Werror", "-fsycl-targets=spir64", SOURCE, "-ldl", "-o", self.exe)
        cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected kernel journal cursor")
        try:
            out = self.run_out(self.exe, "--gpu", timeout=240)
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        self.assertIn("Card 5 PCI 0000:e3:00.0", out)
        self.assertIn("GPU 0-ULP failures=0", out)
        rows = re.findall(r"^PARITY M=(\d+) pattern=(\d+) project_rows=0 wave20r=(\w+) memcmp=0$", out, re.M)
        self.assertCountEqual(rows, [(str(m), str(p), "declined" if m == 1 else "0")
                                     for m, p in itertools.product(range(1, 9), range(5))])
        times = re.findall(r"^ABBA M=(\d+) baseline=(\w+) .* base_us=([\d.]+) one_us=([\d.]+) speedup=([\d.]+)x$",
                           out, re.M)
        self.assertCountEqual([(int(m), name) for m, name, *_ in times],
                              [(m, "project_rows") for m in range(1, 9)] + [(m, "wave20r") for m in range(2, 9)])
        for _, _, a, b, ratio in times:
            self.assertGreater(min(float(a), float(b), float(ratio)), 0)
        self.audit(cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)
