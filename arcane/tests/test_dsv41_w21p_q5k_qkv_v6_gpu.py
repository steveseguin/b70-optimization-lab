#!/usr/bin/env python3
"""Wave-21P Track A: Balanced Q5_K V6 attention-QKV prefill gate (deepseek41_q5k_qkv_v6.hpp).

Stages: the test's PackF32ToFp16Kernel copy matches deepseek41_prefill_fast.hpp verbatim; icpx -fsyntax-only
-Werror for Xe2 BMG and Xe-LPG; g++ -DB70_SHARED_HOST_ONLY -O2 -Wall -Wextra -Werror build and CPU run, plain and
under ASan + UBSan; with --gpu, a real AOT (ocloc bmg-g31) build, the .ze_info audit (every dual QKV and wq_b RoPE
kernel grf=128 simd=1 spill=0 priv=0 scratch=0, the SPMD cos/sin table kernel grf=128 simd=16 spill=0), then two
independent Card-4 processes (dual QKV accuracy / identity, wq_b RoPE memcmp == 0, negative I/O, WN screen, cold
rotational A B B A) with a cursor-based kernel-journal fault check around each. A cfg bucket must be enabled iff
both processes hit its gate (dual QKV >= 1.10x, wq_b RoPE >= 1.08x). Physical Card 4 only (ZE_AFFINITY_MASK=4,
PCI 0000:a3:00.0, NEO 26.44 user-space driver). Scratch under /tmp/w21p_a. Without --gpu the GPU stage prints an
explicit SKIPPED line.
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
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = SOURCE.parents[1] / "src/models"
HEADER = MODELS / "deepseek41_q5k_qkv_v6.hpp"
PREFILL = MODELS / "deepseek41_prefill_fast.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
GXX = shutil.which("g++") or "g++"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
SCRATCH = Path("/tmp/w21p_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
ESIMD_KERNELS = {"EsimdDsv41Q5KDualQkvV6Kernel": {1, 2, 4}, "EsimdDsv41Q5KWqbRopeV6Kernel": {8}}
TABLE_KERNEL = "Dsv41RopeCsTableKernel"
GATES = {"dual": 1.10, "wqb": 1.08}
KEYS = [("dual", 256), ("dual", 512), ("wqb", 256), ("wqb", 512)]
MIN_COS = 0.99995
MIN_RUNS = 2
RAW_RUNS = os.environ.get("W21P_A_RUNS", str(MIN_RUNS))
SMOKE = os.environ.get("W21P_A_SMOKE") == "1"
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def parse_run_count(raw):
    """Parse W21P_A_RUNS strictly as an integer."""
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"invalid W21P_A_RUNS={raw!r}") from exc


def validate_run_count(runs, *, smoke=False):
    """Reject fewer than two runs for the release gate before any AOT or GPU work."""
    runs = parse_run_count(runs)
    if smoke:
        if runs != 1:
            raise AssertionError(f"W21P_A_SMOKE=1 requires W21P_A_RUNS=1 (got {runs}); release gate requires >={MIN_RUNS}")
        return runs
    if runs < MIN_RUNS:
        raise AssertionError(f"Wave-21P release gate requires W21P_A_RUNS>={MIN_RUNS} independent processes (got {runs}; "
                             "set W21P_A_SMOKE=1 with W21P_A_RUNS=1 for a non-gate smoke run)")
    return runs


def evaluate_gate_results(results, required_runs=MIN_RUNS):
    """Config agreement across runs, then: a bucket is enabled iff every run hits its gate."""
    if len(results) < max(MIN_RUNS, required_runs):
        raise AssertionError(f"expected at least {max(MIN_RUNS, required_runs)} independent runs, got {len(results)}")
    expected = results[0]["cfg"]
    for index, r in enumerate(results, 1):
        if sorted(r["cfg"]) != sorted(KEYS) or sorted(r["speed"]) != sorted(KEYS):
            raise AssertionError(f"run {index} missing configs/metrics: cfg={r['cfg']!r} speed={r['speed']!r}")
        if r["cfg"] != expected:
            raise AssertionError(f"selected config mismatch in run {index}: {r['cfg']!r} != run 1 {expected!r}")
    summary = {}
    for key in KEYS:
        gate = GATES[key[0]]
        speeds = [r["speed"][key] for r in results]
        both = all(s >= gate for s in speeds)
        enabled = bool(expected[key])
        if enabled and not both:
            raise AssertionError(f"cfg enables {key[0]} M={key[1]} but speedups {speeds} miss {gate}x")
        if both and not enabled:
            raise AssertionError(f"{key[0]} M={key[1]} hit {gate}x in every run {speeds} but cfg leaves it disabled")
        summary[key] = {"cfg": expected[key], "speeds": speeds, "both": both,
                        "extra": [r["extra"].get(key) for r in results],
                        "picks": [r["picks"].get(key) for r in results]}
    return summary


def pack_copy_matches():
    """The test's verbatim PackF32ToFp16Kernel copy equals the one launch_dsv41_pack_f32_to_fp16 uses."""
    src = PREFILL.read_text()
    start = src.index("struct PackF32ToFp16Kernel {")
    original = src[start:src.index("\n};\n", start) + 4]
    test = SOURCE.read_text()
    copy = test[test.index("// BEGIN PackF32ToFp16Kernel\n") + len("// BEGIN PackF32ToFp16Kernel\n"):
                test.index("// END PackF32ToFp16Kernel")]
    grid = "sycl::nd_range<1>(((n + 4095) / 4096) * 128, 128)"
    return copy == original and grid in src[start:] and grid in test


def journal(*args):
    run = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True, text=True, timeout=60)
    if run.returncode:
        raise AssertionError(f"cannot read kernel journal: {run.stderr.strip()} rc={run.returncode}")
    return run.stdout


def kernel_journal_cursor():
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not cursor:
        raise AssertionError("missing kernel journal cursor")
    return cursor


def new_kernel_faults(cursor):
    return [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]


def run(cmd, env=None, cwd=None, timeout=900):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def card4_env(directory):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK="4", ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               LD_LIBRARY_PATH=os.pathsep.join(libs))
    return env


def audit_aot(exe, directory):
    pattern = "|".join([*ESIMD_KERNELS, TABLE_KERNEL])
    out = run([sys.executable, "-I", AUDIT.resolve(), exe, pattern], env=scratch_env(directory), cwd=directory)
    if not re.search(r"\bbad_spills=0\b", out):
        raise AssertionError("audit_zeinfo.py reported spills")
    rows = [line for line in out.splitlines() if "[zebin " in line and "grf=None" not in line and
            any(k in line for k in (*ESIMD_KERNELS, TABLE_KERNEL))]
    found = {k: set() for k in ESIMD_KERNELS}
    tables = 0
    for row in rows:
        if TABLE_KERNEL in row:
            if not re.search(r"grf=128 simd=16 spill=0 priv=0 scratch=0", row):
                raise AssertionError(f"bad .ze_info execution env for the cos/sin table kernel: {row}")
            tables += 1
            continue
        if "grf=128 simd=1 spill=0 priv=0 scratch=0" not in row:
            raise AssertionError(f"bad .ze_info execution env: {row}")
        for name in ESIMD_KERNELS:
            m = re.search(name + r"ILi(\d+)EE", row)
            if m:
                found[name].add(int(m.group(1)))
    for name, wns in ESIMD_KERNELS.items():
        if found[name] != wns:
            raise AssertionError(f"expected AOT {name} WN={sorted(wns)}, found {sorted(found[name])}")
    if tables < 1:
        raise AssertionError("cos/sin table kernel missing from the AOT image")
    print(f"AOT_ZEINFO_PASS kernels={len(rows)} dual_WN={sorted(found['EsimdDsv41Q5KDualQkvV6Kernel'])} "
          f"wqb_rope_WN={sorted(found['EsimdDsv41Q5KWqbRopeV6Kernel'])} grf=128 simd=1 spill=0 priv=0 scratch=0 "
          f"table(simd=16 spill=0)={tables} bad_spills=0", flush=True)


def check_run(tc, out, index):
    tc.assertRegex(out, r"Card 4 PCI 0000:a3:00\.0 W21P_A=1")
    tc.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
    cos = re.search(r"MIN_COS_DUAL=([0-9.]+)", out)
    tc.assertIsNotNone(cos)
    assert cos is not None
    tc.assertGreaterEqual(float(cos.group(1)), MIN_COS)
    zero = re.search(r"WQB_ROPE_0ULP (\d+)/(\d+) memcmp==0 mismatched_floats=(\d+)", out)
    tc.assertIsNotNone(zero)
    assert zero is not None
    tc.assertEqual(zero.group(1), zero.group(2))
    tc.assertGreaterEqual(int(zero.group(2)), 60)
    tc.assertEqual(zero.group(3), "0")
    counts = re.search(r"DUAL_IDENTITY (\d+)/(\d+) WQB_0ULP (\d+)/(\d+) TAIL (\d+)/(\d+) DETERMINISM (\d+)/(\d+) "
                       r"NEGATIVE (\d+)/(\d+) FINITE (\d+)/(\d+) NONTRIVIAL (\d+)/(\d+)", out)
    tc.assertIsNotNone(counts)
    assert counts is not None
    for ok, total in zip(counts.groups()[::2], counts.groups()[1::2]):
        tc.assertEqual(ok, total)
        tc.assertGreater(int(total), 0)
    cfg = {("dual", int(m)): int(c) for m, c in re.findall(r"^CFG_DUAL M=(\d+) cfg=(\d+)", out, re.M)}
    cfg.update({("wqb", int(m)): int(c) for m, c in re.findall(r"^CFG_WQB M=(\d+) cfg=(\d+)", out, re.M)})
    speed, extra = {}, {}
    for m, s, k in re.findall(r"^DUAL_QKV_SPEEDUP_M(\d+)=([0-9.]+) KERNEL_ONLY=([0-9.]+)", out, re.M):
        speed[("dual", int(m))], extra[("dual", int(m))] = float(s), float(k)
    for m, s, k in re.findall(r"^WQB_ROPE_SPEEDUP_M(\d+)=([0-9.]+) CS_REUSE=([0-9.]+)", out, re.M):
        speed[("wqb", int(m))], extra[("wqb", int(m))] = float(s), float(k)
    picks = {("dual", int(m)): int(w) for m, w in re.findall(r"^SCREEN_PICK_DUAL M=\s*(\d+) WN=(\d+)", out, re.M)}
    tc.assertEqual(sorted(cfg), sorted(KEYS))
    tc.assertEqual(sorted(speed), sorted(KEYS))
    print(f"RUN{index} DUAL_QKV_SPEEDUP_M256={speed[('dual', 256)]:.4f} DUAL_QKV_SPEEDUP_M512={speed[('dual', 512)]:.4f} "
          f"WQB_ROPE_SPEEDUP_M256={speed[('wqb', 256)]:.4f} WQB_ROPE_SPEEDUP_M512={speed[('wqb', 512)]:.4f} "
          f"MIN_COS_DUAL={float(cos.group(1)):.9f} WQB_0ULP={zero.group(1)}/{zero.group(2)}", flush=True)
    return {"cfg": cfg, "speed": speed, "extra": extra, "picks": picks}


def fake(cfg, speed):
    keys = dict(zip(KEYS, range(4)))
    return {"cfg": {k: cfg[i] for k, i in keys.items()}, "speed": {k: speed[i] for k, i in keys.items()},
            "extra": {}, "picks": {}}


class DeepSeek41Wave21PTrackATests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="case-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pack_copy_is_verbatim(self):
        self.assertTrue(pack_copy_matches(), "test PackF32ToFp16Kernel copy differs from deepseek41_prefill_fast.hpp")
        print("PACK_COPY_VERBATIM_OK", flush=True)

    def test_syntax_bmg(self):
        run([ICPX, *FLAGS, *SYCL, *AOT, "-DTEST_GPU_MODE", "-fsyntax-only", SOURCE], env=scratch_env(self.root),
            cwd=self.root)
        print("XE2_BMG_SYNTAX_OK", flush=True)

    def test_syntax_xe_lpg(self):
        run([ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-DTEST_GPU_MODE", "-fsyntax-only",
             SOURCE], env=scratch_env(self.root), cwd=self.root)
        print("XELPG_SYNTAX_OK", flush=True)

    def test_host_only(self):
        exe = self.root / "host"
        run([GXX, *FLAGS, "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off", SOURCE, "-o", exe],
            env=scratch_env(self.root), cwd=self.root)
        out = run([exe], env=scratch_env(self.root), cwd=self.root, timeout=60)
        self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")
        print("HOST_ONLY_GXX_OK", flush=True)

    def test_host_only_sanitizers(self):
        exe = self.root / "host_san"
        run([GXX, *FLAGS, "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off", "-fsanitize=address,undefined",
             "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", SOURCE, "-o", exe],
            env=scratch_env(self.root), cwd=self.root)
        env = dict(scratch_env(self.root), ASAN_OPTIONS="detect_leaks=1:abort_on_error=1",
                   UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1")
        out = run([exe], env=env, cwd=self.root, timeout=120)
        self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")
        print("HOST_ONLY_ASAN_UBSAN_OK", flush=True)

    def test_gate_rejects_fewer_than_two_runs_before_aot_or_gpu(self):
        for bad in ("0", "1", "-1", "abc"):
            with self.assertRaises(AssertionError):
                validate_run_count(bad, smoke=False)
        with self.assertRaises(AssertionError):
            validate_run_count(2, smoke=True)
        with self.assertRaises(AssertionError):
            evaluate_gate_results([fake([0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0])])
        from unittest import mock
        for bad in ("0", "1"):
            with mock.patch.object(sys.modules[__name__], "RAW_RUNS", bad), \
                 mock.patch.object(sys.modules[__name__], "SMOKE", False), \
                 mock.patch.object(sys.modules[__name__], "AUDIT", self.root / "missing_audit.py"), \
                 mock.patch("subprocess.run") as sp_run:
                with self.assertRaises(AssertionError):
                    self.gpu_gate()
                sp_run.assert_not_called()

    def test_gate_rejects_config_mismatch_and_enforces_iff(self):
        with self.assertRaises(AssertionError) as ctx:
            evaluate_gate_results([fake([21, 21, 0, 0], [1.2, 1.2, 1.0, 1.0]),
                                   fake([21, 0, 0, 0], [1.2, 1.2, 1.0, 1.0])])
        self.assertIn("mismatch", str(ctx.exception))
        with self.assertRaises(AssertionError):  # enabled, one run misses
            evaluate_gate_results([fake([21, 0, 0, 0], [1.2, 1.0, 1.0, 1.0]),
                                   fake([21, 0, 0, 0], [1.0999, 1.0, 1.0, 1.0])])
        with self.assertRaises(AssertionError):  # disabled although both runs hit
            evaluate_gate_results([fake([0, 0, 0, 0], [1.0, 1.0, 1.09, 1.0]),
                                   fake([0, 0, 0, 0], [1.0, 1.0, 1.08, 1.0])])
        ok = evaluate_gate_results([fake([21, 0, 81, 0], [1.10, 1.05, 1.08, 1.2]),
                                    fake([21, 0, 81, 0], [1.30, 1.15, 1.20, 1.07])])
        self.assertTrue(ok[("dual", 256)]["both"] and not ok[("dual", 512)]["both"])
        self.assertTrue(ok[("wqb", 256)]["both"] and not ok[("wqb", 512)]["both"])

    @unittest.skipUnless(GPU, "SKIPPED GPU stage (use --gpu; physical Card 4 only)")
    def test_gpu(self):
        self.gpu_gate()

    def gpu_gate(self):
        runs = validate_run_count(RAW_RUNS, smoke=SMOKE)
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        exe = self.root / "qkv_v6"
        env = card4_env(self.root)
        run([ICPX, *FLAGS, *SYCL, *AOT, "-DTEST_GPU_MODE", SOURCE, "-o", exe], env=env, cwd=self.root, timeout=1800)
        audit_aot(exe, self.root)
        results = []
        for index in range(1, runs + 1):
            cursor = kernel_journal_cursor()
            print(f"RUN{index} KERNEL_JOURNAL_CURSOR={cursor}", flush=True)
            try:
                out = subprocess.run([str(exe), "--gpu"], env=env, cwd=self.root, text=True,
                                     stdout=subprocess.PIPE, timeout=1800)
                print(out.stdout, end="", flush=True)
            finally:
                faults = new_kernel_faults(cursor)
                for line in faults:
                    print("FAULT:", line, flush=True)
                print(f"RUN{index} NEW_GPU_FAULTS={len(faults)}", flush=True)
            self.assertEqual(faults, [], "new GPU fault lines in the kernel journal")
            out.check_returncode()
            results.append(check_run(self, out.stdout, index))
        if SMOKE:
            r = results[0]
            for key in KEYS:
                print(f"SMOKE_ONLY {key[0]} M={key[1]} cfg={r['cfg'][key]} speedup={r['speed'][key]:.4f} "
                      f"gate={GATES[key[0]]} (release gate NOT evaluated)", flush=True)
            print("NEW_GPU_FAULTS=0", flush=True)
            self.skipTest(f"SMOKE_ONLY: 1-run smoke completed; release gate requires W21P_A_RUNS>={MIN_RUNS}")
        summary = evaluate_gate_results(results, required_runs=runs)
        for key in KEYS:
            row = summary[key]
            extra = "kernel_only" if key[0] == "dual" else "cs_reuse"
            print(f"GATE {key[0]} M={key[1]} cfg={row['cfg']} speedups={','.join(f'{s:.4f}' for s in row['speeds'])} "
                  f"{extra}={','.join('n/a' if s is None else f'{s:.4f}' for s in row['extra'])} "
                  f"screen_pick={row['picks']} both>={GATES[key[0]]}={'yes' if row['both'] else 'no'} "
                  f"enabled={'yes' if row['cfg'] else 'no'}", flush=True)
        print("NEW_GPU_FAULTS=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage (use --gpu; physical Card 4 only)", flush=True)
    unittest.main(verbosity=2)
