#!/usr/bin/env python3
"""Wave-21R Track A: Balanced Q6_K V6 prefill gate (xe2_dsv41_q6k_prefill_v6.hpp, deepseek41_q6k_qkv_v6.hpp).

Stages: the test's verbatim copies (PackF32ToFp16Kernel, the kquant constants, EsimdDsv41KQuantGroupedWoAKernel) match
deepseek41_prefill_fast.hpp; icpx -fsyntax-only -Werror for Xe2 BMG and Xe-LPG; g++ -DB70_SHARED_HOST_ONLY -O2 -Wall
-Wextra -Werror build and CPU run, plain and under ASan + UBSan; with --gpu, a real AOT (ocloc bmg-g31) build, the
.ze_info audit (every V6 ESIMD kernel grf=128 simd=1 spill=0 priv=0 scratch=0, the shared SPMD cos/sin table kernel
grf=128 simd=16 spill=0), then W21R_A_RUNS (>= 2) independent Card-4 processes (accuracy min_cos >= 0.99999 vs FP32,
WN / C1 / C2 identity, wq_b RoPE memcmp == 0, negative I/O, WN screen, cold rotational A B B A vs the shipped Q6_K
route) with a cursor-based kernel-journal fault check around each. Every cfg bucket must be enabled iff all runs hit
its gate (V6 GEMM and wq_b RoPE >= 1.08x, dual QKV >= 1.10x), with the same cfg in every run. Physical Card 4 only
(ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0, NEO 26.44 user-space driver). Scratch under /mnt/fast-ai/tmp/w21r_a. Without
--gpu the GPU stage prints an explicit SKIPPED line.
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
PREFILL = MODELS / "deepseek41_prefill_fast.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
GXX = shutil.which("g++") or "g++"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
SCRATCH = Path("/mnt/fast-ai/tmp/w21r_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
# Mangled template suffix -> expected instantiations.
ESIMD_KERNELS = {
    "EsimdDsv41Q6KPrefillV6Kernel": (r"ILi(\d+)ELb([01])EE", {(w, g) for w in (1, 2, 4, 8) for g in (0, 1)}),
    "EsimdDsv41Q6KDualQkvV6Kernel": (r"ILi(\d+)EE", {(1,), (2,), (4,)}),
    "EsimdDsv41Q6KWqbRopeV6Kernel": (r"ILi(\d+)EE", {(8,)}),
}
TABLE_KERNEL = "Dsv41RopeCsTableKernel"
SHAPES = ["wo_a", "wo_b", "wq_b", "engram_kv", "output", "wq_a", "wkv", "dual", "wqb_rope"]
KEYS = [(s, m) for s in SHAPES for m in (256, 512)]
GATES = {s: (1.10 if s == "dual" else 1.08) for s in SHAPES}
MIN_COS = 0.99999
MIN_RUNS = 2
RAW_RUNS = os.environ.get("W21R_A_RUNS", str(MIN_RUNS))
SMOKE = os.environ.get("W21R_A_SMOKE") == "1"
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def parse_run_count(raw):
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"invalid W21R_A_RUNS={raw!r}") from exc


def validate_run_count(runs, *, smoke=False):
    """Reject fewer than two runs for the release gate before any AOT or GPU work."""
    runs = parse_run_count(runs)
    if smoke:
        if runs != 1:
            raise AssertionError(f"W21R_A_SMOKE=1 requires W21R_A_RUNS=1 (got {runs}); release gate requires >={MIN_RUNS}")
        return runs
    if runs < MIN_RUNS:
        raise AssertionError(f"Wave-21R release gate requires W21R_A_RUNS>={MIN_RUNS} independent processes (got {runs}; "
                             "set W21R_A_SMOKE=1 with W21R_A_RUNS=1 for a non-gate smoke run)")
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
                        "picks": [r["picks"].get(key) for r in results]}
    return summary


def verbatim_copies_match():
    """The test's copies equal the deepseek41_prefill_fast.hpp texts the shipped graph route runs."""
    src = PREFILL.read_text()
    test = SOURCE.read_text()

    def between(text, begin, end):
        a = text.index(begin) + len(begin)
        return text[a:text.index(end, a)]

    start = src.index("struct PackF32ToFp16Kernel {")
    pack = src[start:src.index("\n};\n", start) + 4]
    a = src.index("inline constexpr int groups = dsv41_attn::kOGroups;")
    kq = src[a:src.index("\n};\n", src.index("struct Subgroup {", a)) + 4]
    g0 = src.index("template<uint32_t WType>\nstruct EsimdDsv41KQuantGroupedWoAKernel {")
    grouped = src[g0:src.index("\n};\n", g0) + 4]
    grid = "sycl::nd_range<1>(((n + 4095) / 4096) * 128, 128)"
    woa_grid = "grid({kquant::groups * Kernel::tiles * 4, ((size_t(M) + 31) / 32) * 4}, {4, 4})"
    mt = "N >= 4096 && K < 2048 && M >= 64"
    return (between(test, "// BEGIN PackF32ToFp16Kernel\n", "// END PackF32ToFp16Kernel") == pack and
            between(test, "// BEGIN kquant\n", "// END kquant") == kq and
            between(test, "// BEGIN EsimdDsv41KQuantGroupedWoAKernel\n", "// END EsimdDsv41KQuantGroupedWoAKernel") == grouped
            and grid in src[start:] and grid in test and woa_grid in src and woa_grid in test and
            "(type == GGML_Q6_K && " + mt + ")" in src and mt in test)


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
        for name, (suffix, _) in ESIMD_KERNELS.items():
            m = re.search(name + suffix, row)
            if m:
                found[name].add(tuple(int(v) for v in m.groups()))
    for name, (_, want) in ESIMD_KERNELS.items():
        if found[name] != want:
            raise AssertionError(f"expected AOT {name} {sorted(want)}, found {sorted(found[name])}")
    if tables < 1:
        raise AssertionError("cos/sin table kernel missing from the AOT image")
    print(f"AOT_ZEINFO_PASS kernels={len(rows)} v6(WN,grouped)={sorted(found['EsimdDsv41Q6KPrefillV6Kernel'])} "
          f"dual_WN={sorted(w for (w,) in found['EsimdDsv41Q6KDualQkvV6Kernel'])} "
          f"wqb_rope_WN={sorted(w for (w,) in found['EsimdDsv41Q6KWqbRopeV6Kernel'])} "
          f"grf=128 simd=1 spill=0 priv=0 scratch=0 table(grf=128 simd=16 spill=0)={tables} bad_spills=0", flush=True)


def check_run(tc, out, index):
    tc.assertRegex(out, r"Card 4 PCI 0000:a3:00\.0 W21R_A=1")
    tc.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
    tc.assertRegex(out, r"CPU_FOLD_MIRROR (\d+)/\1 exact")
    cos = re.search(r"^MIN_COS=([0-9.]+)", out, re.M)
    tc.assertIsNotNone(cos)
    assert cos is not None
    tc.assertGreaterEqual(float(cos.group(1)), MIN_COS)
    zero = re.search(r"WQB_ROPE_0ULP (\d+)/(\d+) memcmp==0 mismatched_floats=(\d+)", out)
    tc.assertIsNotNone(zero)
    assert zero is not None
    tc.assertEqual(zero.group(1), zero.group(2))
    tc.assertGreaterEqual(int(zero.group(2)), 60)
    tc.assertEqual(zero.group(3), "0")
    counts = re.search(r"COUNTS IDENTITY (\d+)/(\d+) WQB_0ULP (\d+)/(\d+) TAIL (\d+)/(\d+) DETERMINISM (\d+)/(\d+) "
                       r"NEGATIVE (\d+)/(\d+) FINITE (\d+)/(\d+) NONTRIVIAL (\d+)/(\d+)", out)
    tc.assertIsNotNone(counts)
    assert counts is not None
    for ok, total in zip(counts.groups()[::2], counts.groups()[1::2]):
        tc.assertEqual(ok, total)
        tc.assertGreater(int(total), 0)
    cfg = {(s, int(m)): int(c) for s, m, c in re.findall(r"^CFG name=(\w+) M=(\d+) cfg=(\d+)", out, re.M)}
    speed, picks = {}, {}
    for s, m, sp, p in re.findall(r"^SPEEDUP name=(\w+) M=(\d+) speedup=([0-9.]+) cfg=\d+ pick=(\d+)", out, re.M):
        speed[(s, int(m))], picks[(s, int(m))] = float(sp), int(p)
    tc.assertEqual(sorted(cfg), sorted(KEYS))
    tc.assertEqual(sorted(speed), sorted(KEYS))
    print(f"RUN{index} MIN_COS={float(cos.group(1)):.9f} WQB_0ULP={zero.group(1)}/{zero.group(2)} " +
          " ".join(f"{s}@{m}={speed[(s, m)]:.4f}" for s, m in KEYS), flush=True)
    return {"cfg": cfg, "speed": speed, "picks": picks}


def fake(cfg, speed):
    return {"cfg": dict(zip(KEYS, cfg)), "speed": dict(zip(KEYS, speed)), "picks": {}}


class DeepSeek41Wave21RTrackATests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="case-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_verbatim_copies(self):
        self.assertTrue(verbatim_copies_match(), "test copies differ from deepseek41_prefill_fast.hpp")
        print("VERBATIM_COPIES_OK", flush=True)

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
        self.assertRegex(out, r"CPU_FOLD_MIRROR (\d+)/\1 exact")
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
            evaluate_gate_results([fake([0] * len(KEYS), [1.0] * len(KEYS))])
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
        n = len(KEYS)
        on = [0] * n
        on[0] = 81
        with self.assertRaises(AssertionError) as ctx:
            evaluate_gate_results([fake(on, [1.2] * n), fake([0] * n, [1.2] * n)])
        self.assertIn("mismatch", str(ctx.exception))
        with self.assertRaises(AssertionError):  # enabled, one run misses
            evaluate_gate_results([fake(on, [1.2] + [1.0] * (n - 1)), fake(on, [1.0799] + [1.0] * (n - 1))])
        with self.assertRaises(AssertionError):  # disabled although both runs hit
            evaluate_gate_results([fake([0] * n, [1.09] + [1.0] * (n - 1)), fake([0] * n, [1.08] + [1.0] * (n - 1))])
        dual = KEYS.index(("dual", 256))
        sp = [1.0] * n
        sp[dual] = 1.09  # >= 1.08 but below the 1.10 dual gate: must stay disabled
        ok = evaluate_gate_results([fake(on, [1.08] + sp[1:]), fake(on, [1.30] + sp[1:])])
        self.assertTrue(ok[KEYS[0]]["both"] and not ok[("dual", 256)]["both"])

    @unittest.skipUnless(GPU, "SKIPPED GPU stage (use --gpu; physical Card 4 only)")
    def test_gpu(self):
        self.gpu_gate()

    def gpu_gate(self):
        runs = validate_run_count(RAW_RUNS, smoke=SMOKE)
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        exe = self.root / "q6k_v6"
        env = card4_env(self.root)
        run([ICPX, *FLAGS, *SYCL, *AOT, "-DTEST_GPU_MODE", SOURCE, "-o", exe], env=env, cwd=self.root, timeout=1800)
        audit_aot(exe, self.root)
        results = []
        for index in range(1, runs + 1):
            cursor = kernel_journal_cursor()
            print(f"RUN{index} KERNEL_JOURNAL_CURSOR={cursor}", flush=True)
            try:
                out = subprocess.run([str(exe), "--gpu"], env=env, cwd=self.root, text=True,
                                     stdout=subprocess.PIPE, timeout=3600)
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
                print(f"SMOKE_ONLY {key[0]} M={key[1]} cfg={r['cfg'][key]} pick={r['picks'].get(key)} "
                      f"speedup={r['speed'][key]:.4f} gate={GATES[key[0]]} (release gate NOT evaluated)", flush=True)
            print("NEW_GPU_FAULTS=0", flush=True)
            self.skipTest(f"SMOKE_ONLY: 1-run smoke completed; release gate requires W21R_A_RUNS>={MIN_RUNS}")
        summary = evaluate_gate_results(results, required_runs=runs)
        for key in KEYS:
            row = summary[key]
            print(f"GATE {key[0]} M={key[1]} cfg={row['cfg']} speedups={','.join(f'{s:.4f}' for s in row['speeds'])} "
                  f"pick={row['picks']} all>={GATES[key[0]]}={'yes' if row['both'] else 'no'} "
                  f"enabled={'yes' if row['cfg'] else 'no'}", flush=True)
        print("NEW_GPU_FAULTS=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage (use --gpu; physical Card 4 only)", flush=True)
    unittest.main(verbosity=2)
