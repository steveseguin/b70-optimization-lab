#!/usr/bin/env python3
"""Wave-21Y syntax gates; --gpu adds Card-5 0-ULP, resource, cold-ABBA and fault checks."""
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
if GPU:
    sys.argv.remove("--gpu")
SCRATCH = Path("/tmp/w21y_b")
SCRATCH.mkdir(parents=True, exist_ok=True)
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags(),
          f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = [ICPX, *COMMON, "-O2", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
FORMATS = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS")


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


def audit_jit(cache):
    checked = []
    signatures = set()
    bad = []
    for path in sorted(cache.rglob("*.bin")):
        data = path.read_bytes()
        if b".ze_info" not in data or b"Prefill" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name = block.split(b"\n", 1)[0].strip()
            if (b"dsv41_lossless_hits_mr" not in name or
                    not (b"PrefillGateUpKernel" in name or b"PrefillDownKernel" in name)):
                continue
            info = block.split(b"\x00", 1)[0]
            if b"execution_env:" not in info:
                continue
            values = {}
            # IGC omits zero-valued allocation keys. Absence is the specified
            # zero-allocation encoding; any present nonzero value is a failure.
            for field in ("grf_count", "simd_size", "spill_mem_size", "private_mem_size",
                          "scratch_mem_size", "private_size"):
                match = re.search(rb"\b" + field.encode() + rb":\s*(\d+)\b", info)
                if field in ("grf_count", "simd_size") and not match:
                    raise AssertionError(f"missing {field} in {name!r}")
                values[field] = int(match.group(1)) if match else 0
            expected = {"grf_count": 128, "simd_size": 16, "spill_mem_size": 0,
                        "private_mem_size": 0, "scratch_mem_size": 0, "private_size": 0}
            if values != expected:
                bad.append(f"resources {values} in {name!r}")
            if b"per_thread_memory_buffers:" in info:
                bad.append(f"per-thread memory buffer in {name!r}")
            text = name.decode("utf-8", "replace")
            checked.append(text)
            match = re.search(r"Prefill(?:GateUp|Down)KernelILj(\d+)ELi(\d+)ELi(\d+)E", text)
            if match:
                signatures.add(match.groups())
    # 12 GateUp (MaxCnt=4, R=1/2) and 18 Down (those plus MaxCnt=8, R=1).
    if len(checked) < 30:
        raise AssertionError(f"only {len(checked)} prefill kernel images found; need 30")
    if bad:
        raise AssertionError("nonzero prefill kernel resources:\n" + "\n".join(bad))
    print(f"ZEINFO_PASS kernels={len(checked)} signatures={len(signatures)} "
          "grf=128 simd=16 spill_mem_size=0 private_mem_size=0 "
          "execution_env.private_size=0 scratch=0", flush=True)


class Wave21YPrefill(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="case-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "prefill"
        self.env = dict(os.environ, TMPDIR=tmp.name)

    def run_out(self, *cmd, timeout=300):
        run = subprocess.run(list(map(str, cmd)), cwd=self.root, env=self.env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        print(run.stdout, end="", flush=True)
        run.check_returncode()
        return run.stdout

    def test_syntax_bmg(self):
        self.run_out(*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_bmg_g31", SOURCE, timeout=20)
        print("BMG_SYNTAX_OK", flush=True)

    def test_syntax_xe_lpg(self):
        self.run_out(*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_mtl_u", "-DB70_XE_LPG=1",
                     "-Wno-unused-parameter", SOURCE, timeout=20)
        print("XE_LPG_SYNTAX_OK", flush=True)

    def test_syntax_shared_host_only(self):
        self.run_out("g++", *COMMON, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", SOURCE, timeout=20)
        print("SHARED_HOST_ONLY_SYNTAX_OK", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, resources, cold ABBA and journal (use --gpu)")
    def test_gpu(self):
        cache = self.root / "cache"
        cache.mkdir()
        compiler = Path(ICPX).resolve().parents[1]
        alt = "/mnt/fast-ai/neo-26.44/root/usr/lib/x86_64-linux-gnu"
        libs = [alt, "/mnt/fast-ai/neo-26.44/root/usr/local/lib", str(compiler / "lib"),
                str(compiler.parents[1] / "umf/latest/lib")]
        if self.env.get("LD_LIBRARY_PATH"):
            libs.append(self.env["LD_LIBRARY_PATH"])
        self.env.pop("ZE_AFFINITY_MASK", None)
        self.env.update(ONEAPI_DEVICE_SELECTOR="level_zero:5", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                        ZE_ENABLE_ALT_DRIVERS=f"{alt}/libze_intel_gpu.so.1",
                        SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                        SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
        self.run_out(*SYCL, "-fsycl-targets=spir64", SOURCE, "-ldl", "-o", self.exe)
        cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected kernel journal cursor")
        try:
            out = self.run_out(self.exe, "--gpu")
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        self.assertIn("Card 5 PCI 0000:e3:00.0 WAVE_21Y=1", out)
        self.assertIn("GPU 0-ULP memcmp==0: 150/150 failures=0", out)
        self.assertIn("INVALID_INPUTS rejected=8 declined=3 failures=0", out)
        for name in FORMATS:
            for hits in (37, 256, 512, 1024, 4096):
                self.assertIn(f"PARITY type={name} hits={hits} M=512 gate_variants=2 down_variants=3 duplicates=1 memcmp=0", out)
        self.assertEqual(len(re.findall(r"^SKIPPED_PARITY .* reason=private_spill$", out, re.M)), 18)
        self.assertEqual(len(re.findall(r"^SKIPPED_ABBA .* reason=private_spill$", out, re.M)), 18)
        rows = re.findall(
            r"^ABBA type=(IQ1_S|IQ1_M|IQ2_XXS|IQ2_XS|IQ2_S|IQ3_XXS) pass=(gate_up|down) "
            r"max_cnt=(\d+) r=(\d+) A1_us=([\d.]+) B1_us=([\d.]+) B2_us=([\d.]+) A2_us=([\d.]+) "
            r"base_us=([\d.]+) fast_us=([\d.]+) speedup=([\d.]+)x cold_flush_MiB=256$", out, re.M)
        self.assertEqual(len(rows), 42, "incomplete zero-spill six-format/two-pass cold ABBA")
        seen = set()
        for typ, pas, cnt, r, a1, b1, b2, a2, base, fast_us, ratio in rows:
            key = (typ, pas, int(cnt), int(r))
            self.assertNotIn(key, seen)
            seen.add(key)
            a1, b1, b2, a2, base, fast_us, ratio = map(float, (a1, b1, b2, a2, base, fast_us, ratio))
            self.assertAlmostEqual(base, (a1 + a2) / 2, delta=0.0011)
            self.assertAlmostEqual(fast_us, (b1 + b2) / 2, delta=0.0011)
            self.assertAlmostEqual(ratio, base / fast_us, delta=0.00011)
        expected = [(t, "gate_up", c, r) for t in FORMATS for c, r in ((4, 2), (4, 1), (0, 0))]
        expected += [(t, "down", c, r) for t in FORMATS for c, r in ((8, 1), (4, 2), (4, 1), (0, 0))]
        self.assertCountEqual(seen, expected)
        policies = re.findall(r"^POLICY type=(\S+) pass=(gate_up|down) recorded_speedup=([\d.]+)x "
                              r"eligible=([01]) threshold=1.05$", out, re.M)
        self.assertEqual(len(policies), 12)
        for typ, pas, ratio, enabled in policies:
            self.assertEqual(int(enabled), int(float(ratio) >= 1.05), (typ, pas))
        self.assertIn("WAVE_21Y_MEASURED", out)
        audit_jit(cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)
