#!/usr/bin/env python3
"""Wave-20Y Track A Lightning top-k DPAS scorer. --gpu runs the Card 4 JIT gate
(A1 stage profile, parity, ABBA, .ze_info audit, kernel fault snapshot)."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"]
SYCL = ["icpx", *COMMON, "-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-fsycl-targets=spir64"]
ONEAPI = ["bash", "-c", 'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 && exec "$@"', "w20y"]
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
FAULTS = re.compile(r"Fault response|CAT error|engine reset|coredump", re.I)
DEVICE = os.environ.get("W20Y_DEVICE", "level_zero:4")
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def kernel_faults():
    out = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat"], text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    return sum(bool(FAULTS.search(line)) for line in out.splitlines())


class Wave20YTopk(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w20y-topk-", dir=os.environ.get("TMPDIR"))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=tmp.name, ONEAPI_DEVICE_SELECTOR=DEVICE)

    def run_out(self, *args):
        r = subprocess.run(args, cwd=self.root, env=self.env, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
        print(r.stdout, end="", flush=True)
        r.check_returncode()
        return r.stdout

    def test_cpu_asan(self):
        exe = self.root / "cpu"
        self.run_out("g++", *COMMON, "-O1", "-fsanitize=address,undefined", "-DB70_SHARED_HOST_ONLY",
                     str(SOURCE), "-o", str(exe))
        self.assertIn("CPU PASS w20y topk args", self.run_out(str(exe)))

    def test_lpg_syntax(self):
        if not GPU:
            self.skipTest("SKIPPED Xe-LPG syntax check (use --gpu)")
        self.run_out(*ONEAPI, *SYCL, "-DB70_XE_LPG=1", "-fsyntax-only", str(SOURCE))

    @unittest.skipUnless(GPU, "SKIPPED Card 4 JIT gate (use --gpu)")
    def test_gpu(self):
        before = kernel_faults()
        cache = self.root / "cache"
        self.env.update(SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        exe = self.root / "jit"
        self.run_out(*ONEAPI, *SYCL, str(SOURCE), "-o", str(exe))
        out = self.run_out(*ONEAPI, str(exe), "all")
        self.assertIn("GPU PASS w20y topk", out)
        par = re.search(r"PARITY cases=(\d+) min_cos=([\d.]+) min_row_overlap=([\d.]+) "
                        r"min_block_overlap=([\d.]+) dpas_false_exact=(\d+) repeats_exact=(\d+)", out)
        assert par is not None, "missing PARITY line"
        self.assertGreaterEqual(float(par[2]), 0.99999)
        self.assertGreaterEqual(float(par[3]), 0.995)
        self.assertGreaterEqual(float(par[4]), 0.995)
        self.assertEqual(int(par[5]), 2 * int(par[1]))
        rows = re.findall(r"^ABBA (\w+) M=(\d+) n_comp=(\d+) .* e2e_speedup=([\d.]+)x .* scorer_speedup=([\d.]+)x$",
                          out, re.M)
        self.assertEqual(len(rows), 30)
        gate = [float(r[3]) for r in rows if r[:3] == ("pick", "512", "4096")]
        self.assertEqual(len(gate), 1, "expected one pick M=512 n_comp=4096 ABBA row")
        minimum = 1.5
        print(f"WIRING GATE M=512 n_comp=4096 e2e_speedup={gate[0]:.3f}x (need >= {minimum:.1f}x)",
              flush=True)
        self.assertGreaterEqual(gate[0], minimum, "pick M=512 n_comp=4096 end-to-end ABBA speedup")
        # .ze_info: every new kernel must be 128 GRF with no spill/private/scratch.
        padded = self.root / "JIT.bin"
        with padded.open("wb") as dst:
            for path in sorted(cache.rglob("*.bin")):
                data = path.read_bytes()
                if b".ze_info" in data:
                    dst.write(bytes(64))
                    dst.write(data)
        audit = self.run_out(sys.executable, "-I", str(AUDIT), str(padded), "TopkDpasScorer")
        self.assertIn("bad_spills=0", audit)
        zrows = [line for line in audit.splitlines() if "TopkDpasScorer" in line and "[zebin " in line]
        self.assertTrue(zrows)
        for row in zrows:
            self.assertTrue(row.endswith("grf=128 simd=1 spill=0 priv=0 scratch=0"), row)
        new_faults = kernel_faults() - before
        print(f"TOTAL_NEW_GPU_FAULTS={new_faults}", flush=True)
        self.assertEqual(new_faults, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
