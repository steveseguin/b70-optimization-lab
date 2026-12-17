#!/usr/bin/env python3
"""Wave-22A hybrid per-pass lossless MoE prefill.

Offline: BMG-G31, B70_XE_LPG=1 and B70_SHARED_HOST_ONLY=1 syntax gates.
--gpu: two fresh Card-4 processes (ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0) with 0-ULP memcmp parity
for every arm, cold-DRAM ABBA per block mix, the recorded policy table check, a JIT .ze_info
resource audit and a kernel-journal fault check.
"""
import math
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
if __package__:
    from .arcane_include import include_flags
else:
    from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")
# The root disk on these hosts fills up; keep compiler temporaries and JIT caches on the data disk.
SCRATCH = Path(os.environ.get("W22A_SCRATCH") or
               ("/mnt/fast-ai/tmp/w22a_test" if Path("/mnt/fast-ai").is_dir() else "/tmp/w22a_test"))
SCRATCH.mkdir(parents=True, exist_ok=True)
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags(),
          f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = [ICPX, *COMMON, "-O2", "-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
CARD = "4"
PCI = "0000:a3:00.0"
THRESHOLD = 1.03
SIZE_FLOOR = 0.98  # no-regression screen away from the 512-hit gate point (host drift is about 3%)
MIXES = (("A", "IQ2_S", "IQ3_XXS"), ("A", "IQ1_S", "IQ2_XXS"), ("B", "IQ2_XXS", "IQ2_S"), ("N", "IQ2_XXS", "IQ3_XXS"))
ARMS = ("BASE", "PAIR", "HYB_A", "HYB_B")
CASES = ((37, "mixed"), (64, "mixed"), (512, "zipf"), (512, "uniform"), (512, "single"), (512, "mixed"),
         (1024, "zipf"), (1536, "zipf"))
GGML_ID = {"IQ2_XXS": 16, "IQ3_XXS": 18, "IQ1_S": 19, "IQ2_S": 22}
TIMES = r"A1_us=([\d.]+) B1_us=([\d.]+) B2_us=([\d.]+) A2_us=([\d.]+) base_us=([\d.]+) fast_us=([\d.]+) speedup=([\d.]+)x"


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                         capture_output=True, text=True, timeout=60)
    if run.returncode or run.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


def mem_available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1 << 20)
    return 0.0


def expected_kernels():
    """Every routed-hit image the two processes JIT: production pair, BASE fallback and oracle."""
    want = set()
    for gate in ("IQ2_XXS", "IQ1_S", "IQ2_S"):
        single = (1, 4) if gate == "IQ1_S" else (1, 8)
        want |= {("PrefillGateUpKernel", GGML_ID[gate], c, r) for c, r in (single, (4, 2))}
    for down in ("IQ2_XXS", "IQ3_XXS", "IQ2_S"):
        want |= {("PrefillDownKernel", GGML_ID[down], c, r) for c, r in ((1, 8), (4, 2))}
    want |= {("GateUpKernel", GGML_ID["IQ1_S"], c, r) for c, r in ((1, 8), (2, 2), (3, 2), (4, 2))}
    for t in ("IQ2_XXS", "IQ1_S", "IQ2_S"):
        want |= {("Dsv41GateUpClampHitsKernel", GGML_ID[t], c, 0) for c in range(1, 5)}
    for t in ("IQ2_XXS", "IQ3_XXS", "IQ2_S"):
        want |= {("Dsv41DownScaleHitsKernel", GGML_ID[t], c, 0) for c in range(1, 5)}
    return want


def audit_jit(cache):
    found = {}
    bad = []
    for path in sorted(cache.rglob("*.bin")):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name = block.split(b"\n", 1)[0].strip().decode("utf-8", "replace")
            m = (re.search(r"(Prefill(?:GateUp|Down)Kernel|GateUpKernel|DownKernel)ILj(\d+)ELi(\d+)ELi(\d+)E", name) or
                 re.search(r"(Dsv41GateUpClampHitsKernel|Dsv41DownScaleHitsKernel)ILj(\d+)ELi(\d+)E", name))
            if not m:
                continue
            info = block.split(b"\x00", 1)[0]
            if b"execution_env:" not in info:
                continue
            values = {}
            # IGC omits zero-valued allocation keys: absence is zero, any nonzero value fails closed.
            for field in ("grf_count", "simd_size", "spill_mem_size", "private_mem_size",
                          "scratch_mem_size", "private_size"):
                match = re.search(rb"\b" + field.encode() + rb":\s*(\d+)\b", info)
                if field in ("grf_count", "simd_size") and not match:
                    raise AssertionError(f"missing {field} in {name!r}")
                values[field] = int(match.group(1)) if match else 0
            expected = {"grf_count": 128, "simd_size": 16, "spill_mem_size": 0,
                        "private_mem_size": 0, "scratch_mem_size": 0, "private_size": 0}
            if values != expected:
                bad.append(f"resources {values} in {name}")
            if b"per_thread_memory_buffers:" in info:
                bad.append(f"per-thread memory buffer in {name}")
            slm = re.search(rb"\bslm_size:\s*(\d+)\b", info)
            if m.group(1).startswith("Prefill") and slm and int(slm.group(1)) > 16384:
                bad.append(f"slm_size={slm.group(1).decode()} in {name}")
            key = (m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)) if (m.lastindex or 0) >= 4 else 0)
            found[key] = name
    want = expected_kernels()
    missing, extra = sorted(want - set(found)), sorted(set(found) - want)
    if missing or extra:
        raise AssertionError(f"routed-hit JIT images missing={missing} unexpected={extra}")
    if bad:
        raise AssertionError("nonzero routed-hit kernel resources:\n" + "\n".join(bad))
    prefill = sum(1 for k in found if k[0].startswith("Prefill"))
    print(f"ZEINFO_PASS kernels={len(found)} prefill_pair={prefill} grf=128 simd=16 spill_mem_size=0 "
          "private_mem_size=0 execution_env.private_size=0 scratch=0 per_thread_memory_buffers=0", flush=True)


def parse_rows(kind, text):
    if kind == "BLOCK":
        pat = (rf"^BLOCK_ABBA run=(\d) kind=([ABN]) gate=(\S+) down=(\S+) arm=(PAIR|HYB_A|HYB_B) dist=zipf "
               rf"hits=512 {TIMES} cold_flush_MiB=256 segment=4$")
    elif kind == "SIZE":
        pat = (rf"^SIZE_ABBA run=(\d) kind=([ABN]) gate=(\S+) down=(\S+) arm=(PAIR) dist=zipf "
               rf"hits=(\d+) {TIMES} cold_flush_MiB=256 segment=4$")
    else:
        pat = rf"^PASS_ABBA run=(\d) type=(\S+) pass=(gate_up|down) dist=zipf hits=512 {TIMES} cold_flush_MiB=256 segment=4$"
    rows = []
    for row in re.findall(pat, text, re.M):
        a1, b1, b2, a2, base, fast, ratio = map(float, row[-7:])
        assert abs(base - (a1 + a2) / 2) <= 0.0011 and abs(fast - (b1 + b2) / 2) <= 0.0011, row
        assert abs(ratio - base / fast) <= 0.00011, row
        rows.append((*row[:-7], ratio))
    return rows


class Wave22AHybridPrefill(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="case-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root / "hybrid"
        self.env = dict(os.environ, TMPDIR=tmp.name)

    def run_out(self, *cmd, timeout=300):
        run = subprocess.run(list(map(str, cmd)), cwd=self.root, env=self.env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        print("\n".join(l for l in run.stdout.splitlines() if not l.startswith("PARITY ")), flush=True)
        run.check_returncode()
        return run.stdout

    def test_offline_syntax(self):
        jobs = {
            "bmg-g31": [*SYCL, "-fsyntax-only", "-fsycl-targets=intel_gpu_bmg_g31", SOURCE],
            "xe-lpg": [*SYCL, "-fsyntax-only", "-fsycl-targets=spir64", "-DB70_XE_LPG=1",
                       "-Wno-unused-parameter", SOURCE],
            "shared-host-only": ["g++", *COMMON, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", SOURCE],
        }
        # 15 GiB host: each icpx front end peaks near 2.6 GiB, so only overlap what fits.
        width = max(1, min(len(jobs), int((mem_available_gib() - 2.0) // 2.6)))
        pending, running, failed = list(jobs.items()), {}, []
        t0 = time.monotonic()
        while pending or running:
            while pending and len(running) < width:
                k, cmd = pending.pop(0)
                running[k] = subprocess.Popen([str(c) for c in cmd], cwd=self.root, env=self.env, text=True,
                                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for k, p in list(running.items()):
                if p.poll() is None:
                    continue
                out, _ = p.communicate()
                if p.returncode:
                    print(out, end="", flush=True)
                    failed.append(k)
                del running[k]
            if time.monotonic() - t0 > 110:
                for p in running.values():
                    p.terminate()
                self.fail(f"syntax gates exceeded 110 s (width={width})")
            time.sleep(0.2)
        self.assertEqual(failed, [])
        print(f"SYNTAX_OK bmg-g31 + xe-lpg(B70_XE_LPG=1) + shared-host-only(B70_SHARED_HOST_ONLY=1) "
              f"width={width} wall_s={time.monotonic() - t0:.1f}", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 4 parity, ABBA policy, resources and journal (use --gpu)")
    def test_gpu(self):
        mask = os.environ.get("ZE_AFFINITY_MASK", CARD)
        self.assertEqual(mask, CARD, "Wave-22A Track A runs on Card 4 only (ZE_AFFINITY_MASK=4)")
        cache = self.root / "cache"
        cache.mkdir()
        compiler = Path(ICPX).resolve().parents[1]
        alt = "/mnt/fast-ai/neo-26.44/root/usr/lib/x86_64-linux-gnu"
        libs = [alt, "/mnt/fast-ai/neo-26.44/root/usr/local/lib", str(compiler / "lib"),
                str(compiler.parents[1] / "umf/latest/lib")]
        if self.env.get("LD_LIBRARY_PATH"):
            libs.append(self.env["LD_LIBRARY_PATH"])
        self.env.update(ZE_AFFINITY_MASK=CARD, ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ONEAPI_DEVICE_SELECTOR="level_zero:0",
                        ZE_ENABLE_ALT_DRIVERS=f"{alt}/libze_intel_gpu.so.1",
                        SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                        SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
        # per_kernel split: the JIT compiles only the images the run launches.
        self.run_out(*SYCL, "-fsycl-targets=spir64", "-fsycl-device-code-split=per_kernel", SOURCE, "-ldl",
                     "-o", self.exe, timeout=240)
        cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
        self.assertEqual(len(cursors), 1, "expected kernel journal cursor")
        try:
            first = self.run_out(self.exe, "--gpu", "--run=1", timeout=240)
            second = self.run_out(self.exe, "--gpu", "--abba-only", "--run=2", timeout=240)
        finally:
            faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [])
        out = first + second
        self.assertIn(f"Card 4 PCI {PCI} WAVE_22A=1 run=1 abba_only=0", first)
        self.assertIn(f"Card 4 PCI {PCI} WAVE_22A=1 run=2 abba_only=1", second)
        self.assertIn("GPU 0-ULP memcmp==0: 144/144 failures=0", first)
        self.assertIn("GPU 0-ULP memcmp==0: 16/16 failures=0", second)
        for _, gate, down in MIXES:
            for arm in ARMS:
                for n, pattern in CASES:
                    self.assertIn(f"PARITY gate={gate} down={down} arm={arm} hits={n} M=512 pattern={pattern} memcmp=0",
                                  first)
                self.assertEqual(out.count(f"PARITY gate={gate} down={down} arm={arm} hits=512 M=512 "
                                           f"pattern=zipf memcmp=0"), 3)

        block = parse_rows("BLOCK", out)
        size = parse_rows("SIZE", out)
        passes = parse_rows("PASS", out)
        self.assertEqual(len(block), 24, "block ABBA incomplete")
        self.assertEqual(len(size), 24, "hit-count no-regression ABBA incomplete")
        self.assertEqual(len(passes), 12, "per-pass ABBA incomplete")
        live = {}
        for run, kind, gate, down, arm, ratio in block:
            live.setdefault((gate, down, arm), {})[int(run)] = ratio
        for run, typ, pas, ratio in passes:
            live.setdefault((typ, pas), {})[int(run)] = ratio
        for ratios in live.values():
            self.assertCountEqual(ratios, (1, 2))
        for typ, pas in sorted(k for k in live if len(k) == 2):
            print(f"PASS_SUMMARY type={typ} pass={pas} prefill_vs_sliced min_two_runs="
                  f"{min(live[(typ, pas)].values()):.6f}x", flush=True)

        policies = re.findall(r"^POLICY run=(\d) kind=([ABN]) gate=(\S+) down=(\S+) recorded_speedup=([\d.]+)x "
                              r"eligible=([01]) wave21z=([01]) threshold=1.03$", out, re.M)
        self.assertEqual(len(policies), 8)
        check_drift = self.env.get("W22A_POLICY_CHECK", "1") == "1"
        for run, kind, gate, down, recorded, enabled, wave21z in policies:
            self.assertEqual(wave21z, "0", "hybrid=0 must restore the Wave-21Z both-pass rule")
            rec = float(recorded)
            self.assertEqual(int(enabled), int(rec >= THRESHOLD), (gate, down))
            mins = {arm: min(live[(gate, down, arm)].values()) for arm in ("PAIR", "HYB_A", "HYB_B")}
            best = max(mins, key=lambda arm: mins[arm])
            # The pair is the production arm: it must be the best (HYB_A within noise) or the policy is wrong.
            self.assertGreaterEqual(mins["PAIR"], mins["HYB_A"] - 0.01, (gate, down, mins))
            self.assertGreater(mins["PAIR"], mins["HYB_B"], (gate, down, mins))
            if int(enabled):
                self.assertGreaterEqual(mins["PAIR"], THRESHOLD, f"{gate}/{down} enabled but live min {mins['PAIR']:.6f}x")
                for srun, _, sgate, sdown, _, hits, ratio in size:
                    if (sgate, sdown) == (gate, down):
                        self.assertGreaterEqual(ratio, SIZE_FLOOR, f"{gate}/{down} hits={hits} run={srun} regressed")
            if check_drift:
                expected = math.floor(mins["PAIR"] * 1_000_000) / 1_000_000
                self.assertAlmostEqual(rec, expected, delta=0.03,
                                       msg=f"policy {gate}/{down} recorded {rec:.6f}x drifted from live {expected:.6f}x")
            if run == "1":
                print(f"DECISION kind={kind} gate={gate} down={down} best={best} "
                      f"PAIR={mins['PAIR']:.6f}x HYB_A={mins['HYB_A']:.6f}x HYB_B={mins['HYB_B']:.6f}x "
                      f"recorded={rec:.6f}x enabled={enabled}", flush=True)
        if not check_drift:
            print("SKIPPED policy drift comparison (W22A_POLICY_CHECK=0); threshold and parity checks remain", flush=True)
        self.assertEqual(out.count("WAVE_22A_MEASURED"), 2)
        audit_jit(cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)
