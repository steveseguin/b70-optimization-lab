#!/usr/bin/env python3
"""Wave-23G Track B (Z207) gate: Dsv41EpComm (EP-N) B70_DSV41_EPN_FAST.

Default (offline, no GPU work): host-only g++ -O2 and ASan+UBSan builds of test_dsv41_w23g_epn_p2p_fast_gpu.cpp
(B70_DSV41_EPN_FAST parsing, direct slot-map encoding, the 96 / 97 slot boundary, missing slots, the 13-bit
(8192) hit guard, staged-edge / rank guards, EP6 helper continuity and the direct-combine host replica memcmp == 0),
then icpx -fsyntax-only -Werror of the test for BMG-G31 and Xe-LPG and of src/models/mla_moe_tu.cpp (which compiles
deepseek41_graph.hpp + deepseek41_dspark.hpp) for BMG-G31 and Xe-LPG (-DB70_XE_LPG=1). Missing icpx prints SKIPPED.

--gpu: AOT bmg-g31 build, .ze_info audit (grf=128 and zero spill / private / scratch / PTMB on every kernel,
including all Dsv41EpDirectCombine* specializations), then Dsv41EpComm on Card 4 only (ZE_AFFINITY_MASK=4 with
ONEAPI_DEVICE_SELECTOR=level_zero:0 inside that mask, NEO 26.44): n = 2, 4, 6 x Auto / Off, a mixed-context
topology and sequential ranks, M = 1, 6, 8, 16, 17, 64, TopK 6 and 3, shexp on / null, with and without
on_owner_after_fanout, B70_DSV41_EPN_FAST=1 vs 0 vs the CPU combine memcmp == 0, the 8190 / 8196 hit bound, and
TOTAL_NEW_GPU_FAULTS=0 from the kernel journal. Any other card selection is refused.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
MLA_TU = ARCANE / "src/models/mla_moe_tu.cpp"
GPU = "--gpu" in sys.argv
while "--gpu" in sys.argv:
    sys.argv.remove("--gpu")

ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
HAVE_ICPX = Path(ICPX).exists()
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "4"
CARD_BDF = "0000:a3:00.0"
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off", "-foffload-fp32-prec-div",
        "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31",
       "-fsycl-device-code-split=per_source"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
                    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout", re.I)
FINAL = re.compile(r"^W23G_EPN checks=(\d+) failures=0$", re.M)


def tmp_root():
    for base in ("/mnt/fast-ai/tmp", os.environ.get("TMPDIR")):
        if base and Path(base).is_dir() and os.access(base, os.W_OK):
            return base
    return None


def run(cmd, env=None, cwd=None, timeout=1800):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def compiler_env(env):
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def requested_card():
    """The caller may say ONEAPI_DEVICE_SELECTOR=level_zero:4; anything naming another card is refused."""
    sel = os.environ.get("ONEAPI_DEVICE_SELECTOR")
    if sel and sel.strip() != f"level_zero:{CARD}":
        raise AssertionError(f"this gate runs on Card {CARD} only; refusing ONEAPI_DEVICE_SELECTOR={sel}")
    mask = os.environ.get("ZE_AFFINITY_MASK")
    if mask and mask.strip() != CARD:
        raise AssertionError(f"this gate runs on Card {CARD} only; refusing ZE_AFFINITY_MASK={mask}")
    return CARD


def gpu_env(directory):
    env = compiler_env(dict(os.environ, TMPDIR=str(directory)))
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), env["LD_LIBRARY_PATH"]]
    # The driver sees only Card 4 (PCI order); inside that mask it is level_zero:0.
    env.update(ZE_AFFINITY_MASK=requested_card(), ONEAPI_DEVICE_SELECTOR="level_zero:0",
               ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
    for k in ("B70_DSV41_EP_P2P", "B70_DSV41_EPN_FAST", "B70_DSV41_EPN_PARALLEL_RANKS",
              "B70_DSV41_EP_VEC4_COMBINE"):
        env.pop(k, None)
    return env


def kernel_journal(*args):
    out = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args], capture_output=True,
                         text=True, timeout=60)
    if out.returncode:
        raise AssertionError(f"could not read the kernel journal: rc={out.returncode} {out.stderr.strip()}")
    return out.stdout


def audit_ze_info(exe):
    """Every kernel: grf_count 128, zero spill / private / scratch / PTMB; all 16 direct-combine specializations."""
    data = Path(exe).read_bytes()
    names, entries = set(), 0
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        info = block.split(b"\0", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        entries += 1
        if not re.search(rb"\bgrf_count:\s*128\b", info):
            raise AssertionError(f"grf_count != 128 in .ze_info for {name}")
        if re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info) or \
                b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"non-zero spill/private/scratch/PTMB in .ze_info for {name}")
        names.add(name)
    direct = sorted(n for n in names if "Dsv41EpDirectCombineKernel" in n)
    direct_ptr = sorted(n for n in names if "Dsv41EpDirectCombinePtrKernel" in n)
    gather = [n for n in names if "Dsv41EpCombineKernel" in n or "Dsv41DsparkEpCombineKernel" in n]
    expert = [n for n in names if "W23GExpertKernel" in n]
    # TopK {6, 3} x HasShexp x Vec4, FP32 wire.
    if len(direct) != 8 or len(direct_ptr) != 8 or len(gather) != 4 or len(expert) != 1:
        raise AssertionError(f"unexpected kernel set: direct={len(direct)} ptr={len(direct_ptr)} "
                             f"gather={len(gather)} expert={len(expert)}")
    print(f"AOT_ZEINFO_PASS kernels={entries} direct={len(direct)} direct_ptr={len(direct_ptr)} "
          f"gather_combine={len(gather)} grf=128 spill=0 private=0 scratch=0 ptmb=0", flush=True)


class Wave23GEpnFast(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w23g-epn-", dir=tmp_root())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, TMPDIR=str(self.root))
        self.env.pop("B70_DSV41_EPN_FAST", None)

    def check_cpu(self, name, *flags, env=None):
        exe = self.root / name
        run(["g++", *COMMON, "-DB70_SHARED_HOST_ONLY", *flags, SOURCE, "-o", exe], env=self.env, cwd=self.root)
        out = run([exe], env=env or self.env, cwd=self.root)
        self.assertRegex(out, FINAL)
        self.assertIn("ENV B70_DSV41_EPN_FAST unset=1 0=0 1=1 yes=1 empty=1 00=1", out)
        self.assertRegex(out, re.compile(r"^SLOTMAP cases=\d+ replica_cases=\d+ boundary=96/97 missing_slots=PASS$",
                                         re.M))
        self.assertIn("GUARDS cases=22 hit8192=PASS staged_peer=PASS ranks_le6=PASS ep6_continuity=PASS", out)

    def test_cpu_o2(self):
        self.check_cpu("w23g_o2", "-O2")

    def test_cpu_sanitizers(self):
        env = dict(self.env, ASAN_OPTIONS="detect_leaks=0:abort_on_error=1", UBSAN_OPTIONS="print_stacktrace=1")
        self.check_cpu("w23g_asan", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                       "-fno-omit-frame-pointer", env=env)

    def test_icpx_syntax(self):
        if not HAVE_ICPX:
            print(f"SKIPPED icpx syntax: {ICPX} not installed", flush=True)
            self.skipTest("icpx not installed")
        env = compiler_env(dict(self.env))
        for target, extra in (("intel_gpu_bmg_g31", []), ("intel_gpu_lnl_m", ["-DB70_XE_LPG=1"])):
            run([ICPX, *COMMON, *SYCL, "-fsyntax-only", f"-fsycl-targets={target}", *extra, SOURCE],
                env=env, cwd=self.root)
            print(f"SYNTAX_OK test {target}{' (Xe-LPG)' if extra else ''}", flush=True)

    def test_mla_moe_tu_syntax(self):
        if not HAVE_ICPX:
            print(f"SKIPPED mla_moe_tu.cpp syntax: {ICPX} not installed", flush=True)
            self.skipTest("icpx not installed")
        env = compiler_env(dict(self.env))
        for target, extra in (("intel_gpu_bmg_g31", []), ("intel_gpu_lnl_m", ["-DB70_XE_LPG=1"])):
            run([ICPX, "-fsycl", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                 "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off", *include_flags(), "-O2",
                 "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", f"-I{MLA_TU.parent}",
                 f"-fsycl-targets={target}", "-fsyntax-only", *extra, MLA_TU], env=env, cwd=self.root)
            print(f"SYNTAX_OK mla_moe_tu.cpp {target}{' (Xe-LPG)' if extra else ''}", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT audit and device execution (use --gpu)")
    def test_gpu(self):
        if not HAVE_ICPX:
            self.fail(f"--gpu needs icpx ({ICPX})")
        env = gpu_env(self.root)
        exe = self.root / "w23g_gpu"
        run([ICPX, *COMMON, *SYCL, "-O2", *AOT, SOURCE, "-o", exe], env=compiler_env(dict(self.env)),
            cwd=self.root)
        audit_ze_info(exe)
        cursors = re.findall(r"^-- cursor: (\S+)$", kernel_journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected one kernel journal cursor before the GPU run")
        try:
            out = run(["timeout", "--signal=TERM", "900", exe], env=env, cwd=self.root, timeout=960)
        finally:
            lines = kernel_journal("--after-cursor", cursors[0]).splitlines()
            faults = [line for line in lines if FAULTS.search(line)]
            for line in faults:
                print(f"GPU_FAULT {line}", flush=True)
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        self.assertRegex(out, FINAL)
        dev = re.search(r"^DEVICE name=(.*) bdf=(\S*)$", out, re.M)
        assert dev is not None, "missing DEVICE line"
        if dev.group(2):
            self.assertEqual(dev.group(2).lower(), CARD_BDF, "the run did not land on Card 4")
        self.assertRegex(out, r"\[dsv41_epn\] epn_fast=1 epn_direct=1 \(B70_DSV41_EPN_FAST\)")
        self.assertRegex(out, r"\[dsv41_epn\] epn_fast=0 epn_direct=0 \(B70_DSV41_EPN_FAST\)")
        topo = re.findall(r"^TOPO n=(\d) mode=(\w+) ctx_split=(\d) parallel=(\d) .* exchanges=(\d+) mismatches=0 ",
                          out, re.M)
        self.assertEqual(len(topo), 8, topo)
        self.assertRegex(out, re.compile(r"^HIT_BOUND M=513,1023,1024,1365,1366 hits=3078,6138,6144,8190,8196 mismatches=0 "
                                         r"fast\[direct_map=4 gather=1 fast_x=5\]$", re.M))
        total = re.search(r"^GPU exchanges=(\d+) memcmp_cpu=(\d+) memcmp_fast_slow=(\d+) cb_calls=(\d+) "
                          r"cb_order=(\d+) mismatches=0$", out, re.M)
        assert total is not None, "missing GPU totals line"
        ex, cpu, fs, cb, order = map(int, total.groups())
        self.assertIn("WIDE_STAGED n=4 M=513,1023,1024 patterns=2 mismatches=0", out)
        self.assertEqual(ex, 2 * (8 * 192 + 5 + 6))
        self.assertEqual(cpu, ex)
        self.assertEqual(fs, ex // 2)
        self.assertEqual(cb, order)
        print(f"W23G_GPU_PASS topologies={len(topo)} exchanges={ex} memcmp_cpu={cpu} memcmp_fast_slow={fs} "
              f"cb_order={order}/{cb}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
