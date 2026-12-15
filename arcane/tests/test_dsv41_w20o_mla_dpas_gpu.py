#!/usr/bin/env python3
"""Wave-20O MLA dispatch. Use --gpu with oneAPI for Card 5 AOT and JIT gates."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
INCLUDE = SOURCE.parents[1] / "include"
COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
          f"-I{INCLUDE / 'kernels/attention'}", f"-I{INCLUDE}"]
SYCL = ["icpx", *COMMON, "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
FILTER = "GroupedMlaDpasKernel|StageWindow|UpdateRing"
EXPECTED = {"StageWindowEsimdKernel", "UpdateRingEsimdKernel"} | {
    f"GroupedMlaDpasKernelILi{groups}ELb{shared}ELb1ELb{p2}E"
    for groups, shared, p2 in [(2, 1, 1), (2, 1, 0), (4, 1, 1), (4, 0, 1),
                               (8, 1, 1), (4, 1, 0), (8, 1, 0)]}
BATCHES = (1, 6, 16, 64, 256, 512)
VARIANTS = ("H32_SHARED_SLM", "H32_SPLIT_SLM", "H64_SHARED_SLM", "AUTO_FAST", "H32_Q2P1", "H64_Q2P1")
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


class Wave20OMla(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w20o-mla-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=tmp.name, ONEAPI_DEVICE_SELECTOR="level_zero:5")

    def compile_test(self, mode, command):
        exe = self.root / mode
        subprocess.run([*command, SOURCE, "-o", exe], cwd=self.root, env=self.env, check=True, timeout=600)
        return exe

    def output(self, *args):
        result = subprocess.run(args, cwd=self.root, env=self.env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        return result.stdout

    def test_cpu(self):
        exe = self.compile_test("cpu", ["g++", *COMMON, "-DB70_SHARED_HOST_ONLY"])
        self.assertIn("CPU PASS dispatch", self.output(exe))

    def audit(self, binary):
        # Check actual .ze_info memory buffers too. Some IGC versions omit
        # spill_mem_size and encode allocations as per-thread buffers instead.
        data = binary.read_bytes()
        found = set()
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name = block.split(b"\n", 1)[0].decode("ascii", errors="replace")
            key = next((item for item in EXPECTED if item in name), None)
            if not key:
                continue
            info = block.split(b"\0", 1)[0]
            self.assertRegex(info, rb"\bgrf_count:\s*128\b", name)
            self.assertNotRegex(info, rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", name)
            self.assertNotIn(b"per_thread_memory_buffers:", info, name)
            found.add(key)
        self.assertEqual(found, EXPECTED)
        out = self.output(sys.executable, "-I", AUDIT, binary, FILTER)
        self.assertIn("bad_spills=0", out)
        rows = [line for line in out.splitlines() if "[zebin " in line]
        for row in rows:
            self.assertTrue(row.endswith("grf=128 simd=1 spill=0 priv=0 scratch=0"), row)
        for item in EXPECTED:
            self.assertTrue(any(item in row for row in rows), item)
        print(f"{binary.name} .ze_info entries={len(found)} grf=128 spill=0 private=0 scratch=0", flush=True)

    def check_run(self, exe):
        out = self.output(exe)
        self.assertIn("level_zero:5", out)
        self.assertIn("GPU PASS cases=37 exact=148 floats=507772928 ring_scratch=222", out)
        self.assertEqual(set(re.findall(r"^LOSSY (\w+) max_abs=", out, re.M)), {"H32_Q2P1", "H64_Q2P1"})
        rows = re.findall(r"^ABBA M=(\d+) (\w+) impl=(\w+) .* speedup=([\d.]+)x$", out, re.M)
        self.assertCountEqual([(int(m), v) for m, v, _, _ in rows],
                              [(m, v) for m in BATCHES for v in VARIANTS])
        for _, v, impl, speedup in rows:
            self.assertEqual(impl, "H32_SPLIT_SLM" if v == "AUTO_FAST" else v)
            self.assertGreater(float(speedup), 0)

    @unittest.skipUnless(GPU, "SKIPPED Card 5 AOT/JIT gates (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"Missing audit_zeinfo.py at {AUDIT}")
        aot = self.compile_test("AOT", [*SYCL, "-fsycl-targets=intel_gpu_bmg_g31"])
        self.audit(aot)
        self.check_run(aot)

        cache = self.root / "cache"
        self.env.update(SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                        SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        jit = self.compile_test("JIT", [*SYCL, "-fsycl-targets=spir64"])
        print("JIT", flush=True)
        self.check_run(jit)
        # audit_zeinfo.py ignores ELF at offset zero as a host executable.
        padded = self.root / "JIT.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                data = path.read_bytes()
                if b".ze_info" in data:
                    dst.write(bytes(64))
                    dst.write(data)
        self.audit(padded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
