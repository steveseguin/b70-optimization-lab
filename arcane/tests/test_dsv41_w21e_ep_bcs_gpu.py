#!/usr/bin/env python3
"""Wave-21E #453. CPU + sanitizers by default. --syntax adds Xe2/Xe-LPG.
--gpu additionally validates 2 then 6 BMG cards before ABBA and overlap.
"""
import itertools
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GPU = "--gpu" in sys.argv
SYNTAX = GPU or "--syntax" in sys.argv
for flag in ("--gpu", "--syntax"):
    if flag in sys.argv:
        sys.argv.remove(flag)

COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["icpx", *COMMON, "-fsycl", "-O2", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off"]
SIZES = (4096, 65536, 524288, 4194304, 16777216)
FAULTS = re.compile(r"Fault response|CAT error|engine reset|coredump|job timed out", re.I)


def kernel_journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"could not verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


class Wave21EEpBcs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w21e-ep-", dir=SOURCE.parents[2])
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=tmp.name)
        self.exe = self.directory / "w21e"

    def run_out(self, *args):
        run = subprocess.run(args, cwd=self.directory, env=self.env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def check_cpu(self, *flags):
        self.run_out("g++", *COMMON, "-DB70_SHARED_HOST_ONLY", *flags, SOURCE, "-o", self.exe)
        self.assertIn("CPU groups=PASS edges=2,30 layouts=3 nonce=PASS bounded_drain=PASS failures=0",
                      self.run_out(self.exe))

    def test_cpu(self):
        self.check_cpu("-O2")

    def test_sanitizers(self):
        self.env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
        self.check_cpu("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                       "-fno-omit-frame-pointer", "-no-pie")

    @unittest.skipUnless(SYNTAX, "SKIPPED oneAPI syntax (use --syntax or --gpu)")
    def test_device_syntax(self):
        for target in ("intel_gpu_bmg_g21", "intel_gpu_mtl_u"):
            flags = ["-DB70_XE_LPG=1"] if target == "intel_gpu_mtl_u" else []
            self.run_out(*SYCL, "-fsyntax-only", f"-fsycl-targets={target}", *flags, SOURCE)
            print(f"SYNTAX_OK {target}", flush=True)

    def run_device(self, mode, cards, cursor):
        # A subprocess.run timeout would immediately kill busy queues.
        # SIGTERM asks the probe to stop between samples and drain first.
        deadline = time.monotonic() + 600
        with subprocess.Popen([self.exe, mode, str(cards)], cwd=self.directory, env=self.env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            try:
                while True:
                    try:
                        out, _ = proc.communicate(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        self.assertLess(time.monotonic(), deadline, "GPU stage deadline")
                        self.assertNotRegex(kernel_journal("--after-cursor", cursor), FAULTS)
            except BaseException:
                proc.terminate()
                try:
                    out, _ = proc.communicate(timeout=30)
                except subprocess.TimeoutExpired:
                    print("FAIL GPU process unresponsive after drain deadline, forcing exit", flush=True)
                    proc.kill()
                    out, _ = proc.communicate()
                print(out, end="", flush=True)
                raise
            print(out, end="", flush=True)
            self.assertEqual(proc.returncode, 0)
            return out

    def check_stage(self, cards, bench, cursor):
        mode = "--bench" if bench else "--validate"
        print(f"STAGE cards={cards} mode={mode}", flush=True)
        out = self.run_device(mode, cards, cursor)
        edges = list(itertools.permutations(range(cards), 2))
        self.assertIn(f"MATRIX cards={cards} edges={len(edges)} layouts=3 staged=0", out)
        self.assertIn("INJECT after_submit=PASS drain=PASS", out)
        self.assertIn("GPU failures=0", out)
        rows = re.findall(r"^EXACT src=(\d+) dst=(\d+) nonce=(\d+) width=(\d+) rows=(\d+) memcmp=0$", out, re.M)
        self.assertCountEqual([(int(s), int(d), int(w), int(r)) for s, d, _, w, r in rows],
                              [(s, d, w, r) for s, d in edges for w, r in ((4096, 1), (4099, 1), (259, 17))])
        self.assertEqual(len({row[2] for row in rows}), len(rows))
        if not bench:
            self.assertNotRegex(out, r"ABBA|OVERLAP")
            return
        abba = re.findall(rf"^ABBA cards={cards} src=(\d+) dst=(\d+) bytes=(\d+) compute_us=([\d.]+) "
                          r"bcs_us=([\d.]+) compute_GBps=([\d.]+) bcs_GBps=([\d.]+)$", out, re.M)
        self.assertCountEqual([(int(s), int(d), int(n)) for s, d, n, *_ in abba],
                              [(s, d, n) for s, d in edges for n in SIZES])
        overlap = re.findall(rf"^OVERLAP cards={cards} ring_bytes_per_rank=(\d+) serial_us=([\d.]+) "
                             r"concurrent_us=([\d.]+) speedup=([\d.]+)$", out, re.M)
        self.assertCountEqual([int(row[0]) for row in overlap], SIZES)
        for _, _, _, a, b, a_bw, b_bw in abba:
            self.assertGreater(min(map(float, (a, b, a_bw, b_bw))), 0)
        for _, a, b, speedup in overlap:
            self.assertGreater(min(map(float, (a, b, speedup))), 0)

    @unittest.skipUnless(GPU, "SKIPPED BMG hardware (use --gpu)")
    def test_gpu(self):
        self.env.update(ONEAPI_DEVICE_SELECTOR="level_zero:gpu", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                        ZES_ENABLE_SYSMAN="1")
        self.run_out(*SYCL, "-fsycl-targets=intel_gpu_bmg_g31", SOURCE, "-ldl", "-o", self.exe)
        cursors = re.findall(r"^-- cursor: (\S+)$", kernel_journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "missing initial kernel journal cursor")
        try:
            # No FD reuse across topologies. Each timing process must also
            # revalidate the actual imports it will use before its first ABBA.
            for bench in (False, True):
                for cards in (2, 6):
                    self.check_stage(cards, bench, cursors[0])
                    self.assertNotRegex(kernel_journal("--after-cursor", cursors[0]), FAULTS)
        finally:
            lines = kernel_journal("--after-cursor", cursors[0]).splitlines()
            faults = [line for line in lines if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
