#!/usr/bin/env python3
"""#184. Run the CPU queue and syntax gates, plus Card 4 only with --gpu."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

from arcane_include import ARCANE, include_flags
from test_inkling2_snap_reserve_195_cpu import harness as snapshot_fixture

# Consume our own flag before importing the Wave-23D journal and zebin helpers.
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")

import test_inkling2_w23d_swa_tail_191 as swa

CPP = Path(__file__).with_suffix(".cpp")
INCLUDES = [f"-I{ARCANE / 'src/models'}", *include_flags()]


def host_source():
    # Reuse #195's split-rank graph, including the actual capture and restore
    # methods. Replace its synchronous queue with the deferred one in this test.
    fixture = snapshot_fixture()
    start = fixture.index("namespace b70::ink_state {")
    end = fixture.index("template<class Error, class F>", start)
    graph = swa.GRAPH.read_text()
    kv = graph[graph.index("    static constexpr int state_piece ="):graph.index("    void reset_blocks()")]
    header = swa.brace_block(graph, "ink_state::Header state_header() const {")
    return (CPP.read_text().replace("// @snapshot_fixture", fixture[start:end])
            .replace("// @kv", kv).replace("// @state_header", header))


class Inkling184Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="inkling-184-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cpu(self):
        source = self.root / "host.cpp"
        source.write_text(host_source())
        exe = self.root / "host"
        for mode, compiler in (("O2", ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]),
                               ("ASan+UBSan", swa.HOST_ASAN)):
            print(mode, flush=True)
            swa.run([*compiler, "-DB70_SHARED_HOST_ONLY", *INCLUDES, source, "-Wl,--wrap=_ZdlPvSt11align_val_t",
                     "-o", exe], self.root)
            out = swa.run([exe], self.root)
            self.assertIn("CPU_PARITY_PASS seed=184 cases=3000", out)
            self.assertIn("UNWIND_PASS", out)

    def test_syntax(self):
        if not swa.SETVARS.is_file() and not GPU:
            print("SKIPPED icpx syntax checks (oneAPI unavailable)", flush=True)
            return
        for target, flags in (("BMG-G31", ["-fsycl-targets=intel_gpu_bmg_g31"]),
                              ("Xe-LPG", ["-fsycl-targets=spir64", "-DB70_XE_LPG=1"])):
            swa.run([*swa.ONEAPI, "icpx", *swa.SYCL_FLAGS, "-Werror", "-Wno-deprecated-declarations", *flags, *INCLUDES,
                     "-fsyntax-only", swa.TU], self.root, timeout=900)
            print(f"PASS {target} inkling2_tu.cpp syntax (-Werror)", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 4 SYCL gate (use --gpu)")
    def test_gpu_card4(self):
        lib = swa.NEO / "lib/x86_64-linux-gnu"
        driver = lib / "libze_intel_gpu.so.1"
        self.assertTrue(driver.is_file(), driver)
        cache = self.root / "sycl_cache"
        env = dict(os.environ, TMPDIR=str(self.root), ONEAPI_DEVICE_SELECTOR="level_zero:4",
                   ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1",
                   W23D_NEO_LIB=f"{lib}:{swa.NEO}/local/lib", ZE_ENABLE_ALT_DRIVERS=str(driver),
                   SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        # An affinity mask would renumber the devices before the selector runs.
        env.pop("ZE_AFFINITY_MASK", None)
        exe = self.root / "gpu"
        swa.run([*swa.ONEAPI, "icpx", *swa.SYCL_FLAGS, "-Werror", "-Wno-deprecated-declarations", "-fsycl-targets=spir64",
                 "-fsycl-device-code-split=per_kernel", *INCLUDES, CPP, "-o", exe], self.root, env=env)
        cursor = swa.kernel_journal_cursor()
        try:
            out = swa.run([*swa.RUNTIME, exe], self.root, env=env)
            self.assertIn(f"bdf={swa.CARD4_BDF}", out)
            for discard in (1, 0):
                self.assertIn(f"GPU_PARITY_PASS in_order=1 discard_events={discard} cases=32 memcmp=0", out)
            for kernel in ("ValueRows", "ValueScatter"):
                audit = swa.zeinfo_audit(cache, (kernel,))
                self.assertTrue(audit, f"missing .ze_info for {kernel}")
                for name, ok, detail in audit:
                    self.assertTrue(ok, f"{name} {detail}")
                print(f"ZEINFO {kernel} kernels={len(audit)} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0",
                      flush=True)
        finally:
            faults = [line for line in swa.kernel_journal("--after-cursor", cursor).splitlines()
                      if swa.FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
