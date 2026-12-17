#!/usr/bin/env python3
"""Wave-21Z syntax gates; --gpu adds two-process Card-5 parity, resource, async and cold-ABBA checks."""
import math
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
SCRATCH = Path("/tmp/w21z_b")
SCRATCH.mkdir(parents=True, exist_ok=True)
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags(),
          f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = [ICPX, *COMMON, "-O2", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
FORMATS = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS")
PASSES = ("gate_up", "down")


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
            # IGC omits zero-valued allocation keys. Absence is zero; any
            # present nonzero spill/private/scratch value fails closed.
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
            slm_match = re.search(rb"\bslm_size:\s*(\d+)\b", info)
            if slm_match and int(slm_match.group(1)) > 16384:
                bad.append(f"slm_size={slm_match.group(1).decode()} in {name!r}")
            text = name.decode("utf-8", "replace")
            checked.append(text)
            match = re.search(r"Prefill(GateUp|Down)KernelILj(\d+)ELi(\d+)ELi(\d+)E", text)
            if match:
                signatures.add(match.groups())
    # Per format: production GateUp 6/1,4/2,1/(4|8) and Down 4/2,1/(4|8).
    # Screens add GateUp/Down 2/2 and 1/4, plus Down 8/1. Total 60.
    if len(checked) != 60 or len(signatures) != 60:
        raise AssertionError(f"prefill images checked={len(checked)} signatures={len(signatures)}; need 60/60")
    if bad:
        raise AssertionError("nonzero prefill kernel resources:\n" + "\n".join(bad))
    print(f"ZEINFO_PASS kernels={len(checked)} signatures={len(signatures)} "
          "grf=128 simd=16 spill_mem_size=0 private_mem_size=0 "
          "execution_env.private_size=0 scratch=0", flush=True)


class Wave21ZPrefill(unittest.TestCase):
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

    def test_offline_syntax(self):
        jobs = {
            "bmg-g31": [*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_bmg_g31", SOURCE],
            "spir64": [*SYCL, "-fsyntax-only", "-fsycl-targets=spir64", SOURCE],
            "xe-lpg": [*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_mtl_u", "-DB70_XE_LPG=1",
                       "-Wno-unused-parameter", SOURCE],
            "shared-host-only": ["g++", *COMMON, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", SOURCE],
        }
        procs = {k: subprocess.Popen([str(c) for c in v], cwd=self.root, env=self.env, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for k, v in jobs.items()}
        failed = []
        for k, p in procs.items():
            out, _ = p.communicate(timeout=180)
            if p.returncode:
                print(out, end="", flush=True)
                failed.append(k)
        self.assertEqual(failed, [])
        print("SYNTAX_OK bmg-g31 + spir64 + xe-lpg + shared-host-only", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 5 parity, resources, async, two-process cold ABBA and journal (use --gpu)")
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
        self.run_out(*SYCL, "-fsycl-targets=spir64", SOURCE, "-ldl", "-o", self.exe, timeout=900)
        cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected kernel journal cursor")
        try:
            first = self.run_out(self.exe, "--gpu", "--run=1", timeout=1200)
            second = self.run_out(self.exe, "--gpu", "--abba-only", "--run=2", timeout=1200)
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        out = first + second
        self.assertIn("Card 5 PCI 0000:e3:00.0 WAVE_21Z=1 run=1 abba_only=0", first)
        self.assertIn("Card 5 PCI 0000:e3:00.0 WAVE_21Z=1 run=2 abba_only=1", second)
        self.assertIn("GPU 0-ULP memcmp==0: 182/182 failures=0", first)
        self.assertIn("ABBA_PROCESS_PARITY 12/12 failures=0", second)
        self.assertIn("INVALID_INPUTS rejected=8 declined=3 failures=0", first)
        for name in FORMATS:
            for hits, pattern in ((37, "mixed"), (64, "mixed"), (512, "zipf"), (512, "uniform"),
                                  (512, "single"), (512, "mixed"), (1024, "zipf")):
                duplicates = int(pattern == "mixed")
                self.assertIn(f"PARITY type={name} hits={hits} M=512 pattern={pattern} "
                              f"buckets=H/M/S duplicates={duplicates} memcmp=0", first)
        async_rows = re.findall(r"^ASYNC pairs=6 api_launches=12 cpu_enqueue_us=([\d.]+) "
                                r"limit_us=3000 uploads=6 reuses=6$", first, re.M)
        self.assertEqual(len(async_rows), 1)
        self.assertLess(float(async_rows[0]), 3000.0)

        screens = re.findall(
            r"^SCREEN type=(\S+) pass=(gate_up|down) bucket_count=(\d+) A=(\d+),(\d+) B=(\d+),(\d+) "
            r"A1_us=([\d.]+) B1_us=([\d.]+) B2_us=([\d.]+) A2_us=([\d.]+) A_us=([\d.]+) "
            r"B_us=([\d.]+) B_speedup=([\d.]+)x$", first, re.M)
        self.assertEqual(len(screens), 36, "M2, hot and singleton shape screens incomplete")
        for row in screens:
            *_, a1, b1, b2, a2, a_us, b_us, ratio = row
            a1, b1, b2, a2, a_us, b_us, ratio = map(float, (a1, b1, b2, a2, a_us, b_us, ratio))
            self.assertAlmostEqual(a_us, (a1 + a2) / 2, delta=0.0011)
            self.assertAlmostEqual(ratio, a_us / b_us, delta=0.00011)

        rows = re.findall(
            r"^ABBA run=(\d+) dist=(uniform|sparse|zipf) hits=(\d+) type=(\S+) pass=(gate_up|down) "
            r"A1_us=([\d.]+) B1_us=([\d.]+) B2_us=([\d.]+) A2_us=([\d.]+) base_us=([\d.]+) "
            r"fast_us=([\d.]+) speedup=([\d.]+)x cold_flush_MiB=256 plan_included=1 standalone_down=1$",
            out, re.M)
        self.assertEqual(len(rows), 72, "incomplete two-process six-format sorted-live ABBA")
        realistic = {}
        seen = set()
        for run, dist, hits, typ, pas, a1, b1, b2, a2, base, fast_us, ratio in rows:
            key = (int(run), dist, int(hits), typ, pas)
            self.assertNotIn(key, seen)
            seen.add(key)
            a1, b1, b2, a2, base, fast_us, ratio = map(float, (a1, b1, b2, a2, base, fast_us, ratio))
            self.assertAlmostEqual(base, (a1 + a2) / 2, delta=0.0011)
            self.assertAlmostEqual(fast_us, (b1 + b2) / 2, delta=0.0011)
            self.assertAlmostEqual(ratio, base / fast_us, delta=0.00011)
            if dist == "zipf" and int(hits) == 512:
                realistic.setdefault((typ, pas), {})[int(run)] = ratio
        self.assertEqual(len(realistic), 12)
        for ratios in realistic.values():
            self.assertCountEqual(ratios, (1, 2))

        pairs = re.findall(
            r"^PAIR_ABBA run=(\d+) dist=zipf hits=512 type=(\S+) A1_us=([\d.]+) B1_us=([\d.]+) "
            r"B2_us=([\d.]+) A2_us=([\d.]+) base_us=([\d.]+) fast_us=([\d.]+) speedup=([\d.]+)x "
            r"cold_flush_MiB=256 plan_once=1 down_reuse=1$", out, re.M)
        self.assertEqual(len(pairs), 12, "paired down-reuse ABBA incomplete")

        policies = re.findall(r"^POLICY run=(\d+) type=(\S+) pass=(gate_up|down) recorded_speedup=([\d.]+)x "
                              r"eligible=([01]) threshold=1.05$", out, re.M)
        self.assertEqual(len(policies), 24)
        if self.env.get("W21Z_POLICY_CHECK", "1") == "1":
            for run, typ, pas, recorded, enabled in policies:
                minimum = min(realistic[(typ, pas)].values())
                expected = math.floor(minimum * 1_000_000) / 1_000_000
                rec = float(recorded)
                self.assertAlmostEqual(rec, expected, delta=0.015,
                                       msg=f"policy {typ}/{pas} recorded {rec:.6f}x drifted from live {expected:.6f}x")
                self.assertEqual(int(enabled), int(rec >= 1.05), (typ, pas))
                if int(enabled):
                    self.assertGreaterEqual(expected, 1.05, (typ, pas))
                print(f"SELECTED type={typ} pass={pas} min_two_runs={minimum:.6f}x "
                      f"recorded={rec:.6f}x eligible={int(enabled)}", flush=True)
        else:
            print("SKIPPED policy table comparison (W21Z_POLICY_CHECK=0); measured ratios remain mandatory", flush=True)
        self.assertEqual(out.count("WAVE_21Z_MEASURED"), 2)
        audit_jit(cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)
