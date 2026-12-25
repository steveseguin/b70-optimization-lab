#!/usr/bin/env python3
"""Wave-22E Track A gate: 8-node DDTree XMX DPAS + pos_dev fused RoPE."""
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
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(),
         f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
EXPECTED_SPMD = ("Dsv41QkvNormRopeFuseKernelILb1ELb0EE", "RopeCsTableKernelILb1EE")
EXPECTED_ESIMD = ("StageTreeWindowEsimdKernel", "GroupedMlaTreeDpasKernel", "MlaSplitKTreePartialKernel",
                  "MlaSplitKTreeMergeKernel")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=600):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def gpu_env(directory, card="4"):
    env = dict(os.environ, TMPDIR=str(directory))
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK=card, ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               LD_LIBRARY_PATH=os.pathsep.join(libs))
    return env


def audit_aot(exe):
    data = Path(exe).read_bytes()
    found = {}
    all_expected = EXPECTED_SPMD + EXPECTED_ESIMD
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace")
        key = next((item for item in all_expected if item in name), None)
        if not key:
            continue
        info = block.split(b"\0", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        if not re.search(rb"\bgrf_count:\s*128\b", info):
            raise AssertionError(f"bad grf in .ze_info for {name}")
        if key in EXPECTED_SPMD and not re.search(rb"\bsimd_size:\s*16\b", info):
            raise AssertionError(f"bad simd_size for SPMD kernel {name}")
        if re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info) or \
                b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"non-zero spill/private/scratch/ptmb in .ze_info for {name}")
        found[key] = found.get(key, 0) + 1
    if set(found) != set(all_expected):
        raise AssertionError(f"missing .ze_info entries: {sorted(set(all_expected) - set(found))}")
    print(f"AOT_ZEINFO_PASS matched_kernels={len(found)} entries={sum(found.values())} grf=128 spill=0 "
          f"priv=0 scratch=0 ptmb=0", flush=True)


class Wave22EDDTreeDpas(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="w22e-tree-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax(self):
        env = dict(os.environ, TMPDIR=str(self.root))
        env.pop("ONEAPI_DEVICE_SELECTOR", None)
        for flags in ([*AOT, "-fsyntax-only"], ["-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only"]):
            run([ICPX, *FLAGS, *SYCL, *flags, SOURCE], env=env, cwd=self.root)
        host_bin = self.root / "host_check"
        run([ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host_bin], env=env, cwd=self.root)
        run([host_bin], env=env, cwd=self.root)
        print("SYNTAX_PASS w22e ddtree_dpas", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED GPU stage (use --gpu)")
    def test_gpu(self):
        exe = self.root / "w22e_ddtree_dpas_gpu"
        env = dict(os.environ, TMPDIR=str(self.root))
        env.pop("ONEAPI_DEVICE_SELECTOR", None)
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=env, cwd=self.root, timeout=600)
        audit_aot(exe)
        card = os.environ.get("B70_TEST_CARD", "4")
        cursor = subprocess.check_output(["journalctl", "-k", "--no-pager", "-n", "1", "--show-cursor"],
                                         text=True).partition("-- cursor: ")[2].strip()
        try:
            out = run([exe, "--gpu"], env=gpu_env(self.root, card), cwd=self.root, timeout=600)
            self.assertIn("GPU_W22E_DDTREE_DPAS_PASS", out)
        finally:
            j = subprocess.check_output(["journalctl", "-k", "--no-pager", "--after-cursor", cursor], text=True)
            faults = [ln for ln in j.splitlines() if FAULTS.search(ln)]
            self.assertEqual(faults, [], f"GPU faults: {faults}")
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
