#!/usr/bin/env python3
"""Wave-22T Track A gate: N-rank (1..8) DeepSeek-V4.1-Flash EP placement plan and communicator.

Default (or --check): host-only g++ -O2 and ASan/UBSan builds of test_dsv41_ep_topology_cpu.cpp
(Dsv41PlacementPlan for N = 1..8 uniform and [32,12] / [32,24,16] / [32,32,16,16] GiB budgets, six-rank
continuity, invalid inputs, CPU exchange replica memcmp == 0 against N = 1), then icpx -fsyntax-only -Werror
for intel_gpu_bmg_g31 and Xe-LPG (-DB70_XE_LPG=1) when oneAPI is installed (prints SKIPPED otherwise).
--gpu: AOT bmg-g31 build (-fsycl-device-code-split=per_source), .ze_info audit, then Dsv41EpComm on Card 4
only (ZE_AFFINITY_MASK=4, NEO 26.44) for N = 1, 2, 3, 4, 6, 8 and the asymmetric plans, EpP2pMode Auto
(shared-context pulls) and Off (pageable host staging), memcmp == 0 against N = 1 and TOTAL_NEW_GPU_FAULTS=0.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
GPU = "--gpu" in sys.argv
for flag in ("--gpu", "--check"):
    while flag in sys.argv:
        sys.argv.remove(flag)

ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
HAVE_ICPX = Path(ICPX).exists()
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = os.environ.get("B70_TEST_CARD", "4")
INCLUDES = [f"-I{ARCANE / 'include/runtime'}", f"-I{ARCANE / 'include/loaders'}"]
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", *INCLUDES]
HOST = ["-DB70_SHARED_HOST_ONLY"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31",
       "-fsycl-device-code-split=per_source"]
EXPECTED_KERNELS = ("TopoTestExpertKernel", "Dsv41EpCombineKernel", "Dsv41DsparkEpCombineKernel")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
                    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout", re.I)
CPU_LINE = re.compile(r"^CPU_TOPOLOGY plans=(\d+) route_cases=(\d+) combine_cases=(\d+) checks=(\d+) failures=0$", re.M)


def tmp_root():
    for base in ("/mnt/fast-ai/tmp", os.environ.get("TMPDIR"), None):
        if base is None or Path(base).is_dir():
            return base
    return None


def run(cmd, env=None, cwd=None, timeout=900):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def kernel_journal(*args):
    out = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise AssertionError(f"could not read the kernel journal: rc={out.returncode} {out.stderr.strip()}")
    return out.stdout


def gpu_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK=CARD, ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               LD_LIBRARY_PATH=os.pathsep.join(libs))
    env.pop("B70_DSV41_EP_P2P", None)
    return env


def audit_ze_info(exe):
    """Every kernel in the AOT image: grf_count 128 and zero spill / private / scratch / PTMB."""
    data = Path(exe).read_bytes()
    found, entries = set(), 0
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace")
        info = block.split(b"\0", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        entries += 1
        if not re.search(rb"\bgrf_count:\s*128\b", info):
            raise AssertionError(f"grf_count != 128 in .ze_info for {name}")
        if re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info) or \
                b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"non-zero spill/private/scratch/PTMB in .ze_info for {name}")
        found.update(k for k in EXPECTED_KERNELS if k in name)
    missing = sorted(set(EXPECTED_KERNELS) - found)
    if missing:
        raise AssertionError(f"missing .ze_info entries: {missing}")
    print(f"AOT_ZEINFO_PASS kernels={entries} expected={len(EXPECTED_KERNELS)} grf=128 spill=0 private=0 "
          f"scratch=0 ptmb=0", flush=True)


class Wave22TEpTopology(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w22t-ep-topo-", dir=tmp_root())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=str(self.root))

    def check_cpu(self, name, *flags, env=None):
        exe = self.root / name
        run(["g++", *COMMON, *HOST, *flags, SOURCE, "-o", exe], env=self.env, cwd=self.root)
        out = run([exe], env=env or self.env, cwd=self.root)
        self.assertRegex(out, CPU_LINE)
        self.assertIn("EP6_CONTINUITY n=6 blocks=0-7|8-13|14-19|20-27|28-31|32-39 experts=64/64/64/64/64/64 "
                      "dspark=22/22/21/21/21/21 embd=4 head=5 kv20=3 mirrors=4,5 identity=1 route=identical", out)
        self.assertEqual(len(re.findall(r"^PLAN uniform n=\d", out, re.M)), 8)
        self.assertEqual(len(re.findall(r"^PLAN asym n=\d", out, re.M)), 3)

    def test_cpu_o2(self):
        self.check_cpu("topo_o2", "-O2")

    def test_cpu_sanitizers(self):
        env = dict(self.env, ASAN_OPTIONS="detect_leaks=1:abort_on_error=1", UBSAN_OPTIONS="print_stacktrace=1")
        self.check_cpu("topo_asan", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                       "-fno-omit-frame-pointer", env=env)

    def test_icpx_syntax(self):
        if not HAVE_ICPX:
            self.skipTest(f"SKIPPED icpx syntax: {ICPX} not installed")
        env = dict(self.env)
        env.pop("ONEAPI_DEVICE_SELECTOR", None)
        for target, extra in (("intel_gpu_bmg_g31", []), ("intel_gpu_mtl_u", ["-DB70_XE_LPG=1"])):
            run([ICPX, *COMMON, *SYCL, "-fsyntax-only", f"-fsycl-targets={target}", *extra, SOURCE],
                env=env, cwd=self.root)
            print(f"SYNTAX_OK {target}{' (Xe-LPG)' if extra else ''}", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 GPU stage (use --gpu)")
    def test_gpu_card4(self):
        self.assertTrue(HAVE_ICPX, "icpx is required for --gpu")
        exe = self.root / "w22t_ep_topology_gpu"
        env = dict(self.env)
        env.pop("ONEAPI_DEVICE_SELECTOR", None)
        t0 = time.monotonic()
        run([ICPX, *COMMON, "-O2", *SYCL, *AOT, SOURCE, "-ldl", "-o", exe], env=env, cwd=self.root, timeout=900)
        print(f"AOT_BUILD_S={time.monotonic() - t0:.1f}", flush=True)
        audit_ze_info(exe)
        cursors = re.findall(r"^-- cursor: (\S+)$", kernel_journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "missing initial kernel journal cursor")
        out = ""
        try:
            deadline = time.monotonic() + 600
            with subprocess.Popen([str(exe), "--gpu"], cwd=self.root, env=gpu_env(self.root), text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                try:
                    while True:
                        try:
                            out, _ = proc.communicate(timeout=2)
                            break
                        except subprocess.TimeoutExpired:
                            self.assertLess(time.monotonic(), deadline, "GPU stage deadline")
                            self.assertNotRegex(kernel_journal("--after-cursor", cursors[0]), FAULTS)
                except BaseException:
                    proc.terminate()  # SIGTERM first: let the in-order queues drain
                    try:
                        out, _ = proc.communicate(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        out, _ = proc.communicate()
                    print(out, end="", flush=True)
                    raise
            print(out, end="", flush=True)
            self.assertEqual(proc.returncode, 0)
            self.assertRegex(out, CPU_LINE)
            self.assertRegex(out, r"(?m)^GPU_DSV41_EP_TOPOLOGY PASS configs=17 comms=17 exchanges=\d+ "
                                  r"embd_handoffs=\d+ owner_handoffs=\d+ mirrors=\d+ cpu_oracle=12/12 "
                                  r"mismatches=0 checks=\d+ failures=0$")
            exact = re.findall(r"^EXACT n=(\d+) mode=(\S+) p2p_edges=(\d+)/(\d+) .* memcmp=0 \|", out, re.M)
            self.assertEqual(sorted({int(n) for n, *_ in exact}), [1, 2, 3, 4, 6, 8])
            self.assertEqual(len(exact), 17)
            for n, mode, p2p, edges in exact:
                self.assertEqual(int(edges), int(n) * (int(n) - 1))
                self.assertEqual(int(p2p), 0 if mode == "0" else int(edges))
            self.assertIn("NEGATIVE ctor=9 primitive=12 require_shared_context=PASS", out)
        finally:
            faults = [ln for ln in kernel_journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(ln)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [], f"GPU faults: {faults}")


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
