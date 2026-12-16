#!/usr/bin/env python3
"""Wave-21U Track A: Balanced Unsloth DSV41 decode additions + Q8_0_P FP16 prefill gate.

Headers: src/models/deepseek41_unsloth_bal_decode.hpp (5. XMX-Q6_K dual QKV, 6. / 7. wq_b + RoPE) and
src/models/deepseek41_q8p_prefill_fast.hpp (prefill dual QKV, dual shexp + SwiGLU -> FP16, wq_b + RoPE).

Without --gpu: icpx -fsyntax-only -Werror of the test for the BMG AOT target, of both headers for Xe-LPG, and g++
-Werror of both headers with B70_SHARED_HOST_ONLY, then an explicit SKIPPED line for the GPU stage. With --gpu: a real
AOT build (ocloc bmg-g31), `audit_zeinfo.py <exe> .` (bad_spills=0 over every kernel in the image; every new
instantiation grf=128 spill=0 priv=0 scratch=0), then W21U_A_RUNS (>= 2) fresh processes on physical Card 4
(ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0, NEO 26.44): the first runs guards, parity (0-ULP vs the shipped launches for
the dual QKVs and both RoPE fusions over ratio 0/1/2 x pos0 0/127/4096/65500, RoPE <= 5e-4 of the pair norm vs FP64,
SwiGLU FP16 <= 1 FP16 ULP from the shipped launches, determinism) and the cold-DRAM 0/1/1/0 ABBA; the others ABBA
only. A cursor-based kernel-journal check around the runs must find no new GPU fault line. Speed is recorded, never a
gate. The prefill baselines are compiled from their shipped source (extracted verbatim into w21u_shipped.hpp).
Scratch under /mnt/fast-ai/tmp/w21u_a.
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
MODELS = ARCANE / "src/models"
HEADERS = (MODELS / "deepseek41_unsloth_bal_decode.hpp", MODELS / "deepseek41_q8p_prefill_fast.hpp")
GEMV = ARCANE / "include/kernels/dpas/xe2_gemv.hpp"
PREFILL = MODELS / "deepseek41_prefill_fast.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
GXX = shutil.which("g++") or "g++"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py"))
SCRATCH = Path("/mnt/fast-ai/tmp/w21u_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
# New ESIMD kernels -> expected template-argument tuples (RC, WK0, WK1) / (RC, WG_K) / (MT,).
FUSED = {
    "EsimdQ6KXmxDualQkvKernel": {(4, 4, 4), (8, 4, 4)},
    "EsimdQ8PWqbRopeKernel": {(4, 20), (8, 20)},
    "EsimdQ6KXmxWqbRopeKernel": {(4, 2), (8, 2)},
    "EsimdQ8PFp16DualQkvKernel": {(4,)},
    "EsimdQ8PFp16DualShexpSwigluF16Kernel": {(2,)},
    "EsimdQ8PFp16WqbRopeKernel": {(4,)},
}
SPMD = ("RopeCsTableKernel",)
FAMILIES = {"dual_qkv_q6k_xmx": (1, 4, 6, 8), "wqb_rope_q8p": (1, 4, 6, 8), "wqb_rope_q6k_xmx": (1, 4, 6, 8),
            "pf_dual_qkv_q8p": (256, 512), "pf_dual_shexp_swiglu_f16_q8p": (256, 512), "pf_wqb_rope_q8p": (256, 512)}
# 8 q6k QKV + 2 x 8 M x 12 RoPE decode + 4 prefill QKV + 4 shexp + (3 M x 12 - 9) prefill RoPE
PARITY_CASES = 8 + 2 * 8 * 12 + 4 + 4 + (3 * 12 + 3)
EXACT_FAMILIES = {"dual_qkv_q6k_xmx", "wqb_rope_q8p", "wqb_rope_q6k_xmx", "pf_dual_qkv_q8p", "pf_wqb_rope_q8p"}
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=900, stdin=None):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout, input=stdin)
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
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
    return env


def extract(text, head):
    """Verbatim definition starting at `head` (a template line) up to its closing brace at column 0."""
    start = text.index(head)
    depth, i, opened = 0, start, False
    while i < len(text):
        if text.startswith("//", i):
            i = text.index("\n", i)
            continue
        c = text[i]
        if c == "{":
            depth, opened = depth + 1, True
        elif c == "}":
            depth -= 1
            if opened and depth == 0:
                end = i + 1
                if text[end:end + 1] == ";":
                    end += 1
                return text[start:end]
        i += 1
    raise AssertionError(f"unterminated definition: {head!r}")


def write_shipped(directory):
    """w21u_shipped.hpp: EsimdXmxQ8PFp16Kernel and SwiGluClampF16Kernel copied verbatim from the shipped headers,
    after checking that launch_dsv41_q8p_fp16_prepacked still selects the geometry the test replicates."""
    gemv, prefill = GEMV.read_text(), PREFILL.read_text()
    kernel = extract(gemv, "template <int MT, int WG_N, bool USE_KSPLIT>\nstruct EsimdXmxQ8PFp16Kernel {")
    swiglu = extract(prefill, "struct SwiGluClampF16Kernel {")
    launch = extract(prefill, "inline bool launch_dsv41_q8p_fp16_prepacked(")
    for needle in ("if (N < 1024) {", "const int Mpad = ((M + 15) / 16) * 16;",
                   "try_launch_esimd_xmx_q8p_fp16<GGML_Q8_0_P, 2, 4, false, true>(",
                   "const int Mpad = ((M + 31) / 32) * 32;",
                   "try_launch_esimd_xmx_q8p_fp16<GGML_Q8_0_P, 4, 8, false, true>("):
        if needle not in launch:
            raise AssertionError(f"launch_dsv41_q8p_fp16_prepacked drifted: missing {needle!r}")
    try_launch = extract(gemv, "template <uint32_t WType, int MT, int NSG, bool USE_KSPLIT, bool FORCE_FP16>\n"
                               "inline bool try_launch_esimd_xmx_q8p_fp16(")
    for needle in ("const int gm = Mpad / M_TILE;", "const int gn = (N + NSG * 16 - 1) / (NSG * 16);",
                   "sycl::range<2>(static_cast<size_t>(NSG), 1u)",
                   "W, reinterpret_cast<const sycl::half*>(dP), Y, bias, N, K, M, k_splits, add_to_y"):
        if needle not in try_launch:
            raise AssertionError(f"try_launch_esimd_xmx_q8p_fp16 drifted: missing {needle!r}")
    out = directory / "w21u_shipped.hpp"
    out.write_text("#pragma once\n// Generated by test_dsv41_w21u_unsloth_bal_gpu.py: verbatim shipped kernels.\n"
                   "#include <sycl/sycl.hpp>\n#include <sycl/ext/intel/esimd.hpp>\n"
                   "#include <sycl/ext/intel/esimd/xmx/dpas.hpp>\n#include <sycl/ext/intel/experimental/esimd/memory.hpp>\n"
                   "#include <sycl/ext/intel/experimental/grf_size_properties.hpp>\n"
                   f"namespace b70 {{\n// {GEMV.name}\n{kernel}\n}} // namespace b70\n"
                   f"namespace b70::dsv41_fast {{\n// {PREFILL.name}\n{swiglu}\n}} // namespace b70::dsv41_fast\n")
    print(f"SHIPPED_EXTRACT_OK kernel_lines={kernel.count(chr(10)) + 1} swiglu_lines={swiglu.count(chr(10)) + 1}",
          flush=True)
    return directory


def journal(*args):
    out = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise AssertionError(f"cannot read kernel journal: {out.stderr.strip()} rc={out.returncode}")
    return out.stdout


def journal_cursor():
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not cursor:
        raise AssertionError("missing kernel journal cursor")
    return cursor


def audit_aot(exe, directory):
    out = run([sys.executable, "-I", AUDIT.resolve(), exe, "."], env=scratch_env(directory), cwd=directory)
    if not re.search(r"\bbad_spills=0\b", out):
        raise AssertionError("audit_zeinfo.py reported spills")
    found = {k: set() for k in FUSED}
    spmd = set()
    rows = 0
    for row in out.splitlines():
        if "[zebin " not in row or "grf=None" in row:
            continue
        rows += 1
        if not row.endswith("spill=0 priv=0 scratch=0"):
            raise AssertionError(f"spill/private/scratch in {row}")
        for name in FUSED:
            m = re.search(name + r"I((?:Li\d+E)+)E", row)
            if m:
                if "grf=128 " not in row:
                    raise AssertionError(f"new kernel without 128 GRF: {row}")
                found[name].add(tuple(int(v) for v in re.findall(r"Li(\d+)E", m[1])))
        for name in SPMD:
            if re.search(r"\d" + name + r"\b|" + name + "E", row) and "dsv41_unsloth_bal" in row:
                if "grf=128 " not in row or "simd=16 " not in row:
                    raise AssertionError(f"table kernel not grf=128 simd=16: {row}")
                spmd.add(name)
    for name, want in FUSED.items():
        if found[name] != want:
            raise AssertionError(f"expected AOT {name} {sorted(want)}, found {sorted(found[name])}")
    if spmd != set(SPMD):
        raise AssertionError(f"missing SPMD table kernel in the image: {spmd}")
    kernels = sum(len(v) for v in found.values())
    print(f"AOT_ZEINFO_PASS image_kernels={rows} new_esimd_instantiations={kernels} rope_cs_table=1 grf=128 spill=0 "
          f"priv=0 scratch=0 bad_spills=0", flush=True)
    for name in FUSED:
        print(f"ZEINFO kernel={name} instantiations={sorted(found[name])} grf=128 spill=0 priv=0 scratch=0",
              flush=True)


def parse_abba(out):
    rows = re.findall(r"^ABBA family=([a-z0-9_]+) M=(\d+) slots=(\d+) passes=(\d+) rep=(\d+) A1_ns=(\d+) "
                      r"B1_ns=(\d+) B2_ns=(\d+) A2_ns=(\d+)$", out, re.M)
    agg = {}
    for fam, m, slots, passes, _rep, a1, b1, b2, a2 in rows:
        m, slots, passes, a1, b1, b2, a2 = map(int, (m, slots, passes, a1, b1, b2, a2))
        if min(a1, b1, b2, a2) <= 0:
            raise AssertionError("nonpositive ABBA timing")
        a, b, n = agg.get((fam, m), (0, 0, 0))
        agg[(fam, m)] = (a + a1 + a2, b + b1 + b2, n + 2 * passes * slots)
    want = {(f, m) for f, ms in FAMILIES.items() for m in ms}
    if set(agg) != want or "ABBA_DONE failures=0" not in out:
        raise AssertionError(f"incomplete ABBA output: {sorted(set(agg))}")
    return agg


def check_parity(out):
    summary = re.search(r"GPU parity_cases=(\d+) exact_cases=(\d+) deterministic_cases=(\d+) guards=(\d+) failures=0 "
                        r"rope_max_rel_vs_fp64=(\S+) swiglu_fp16_mismatch=(\d+)/(\d+) swiglu_max_fp16_ulp=(\d+) "
                        r"swiglu_max_rel_vs_base=(\S+)", out)
    if not summary:
        raise AssertionError("missing GPU parity summary")
    cases, exact, det, guards = map(int, summary.groups()[:4])
    if cases != PARITY_CASES or det != PARITY_CASES or guards < 40:
        raise AssertionError(f"parity coverage: cases={cases} deterministic={det} guards={guards}")
    parity = re.findall(r"^PARITY family=([a-z0-9_]+) M=(\d+) ratio=(-?\d+) pos0=(-?\d+) exact_vs_base=([01]) ",
                        out, re.M)
    if len(parity) != PARITY_CASES:
        raise AssertionError(f"expected {PARITY_CASES} PARITY rows, got {len(parity)}")
    for fam, *_rest, ex in parity:
        if fam in EXACT_FAMILIES and ex != "1":
            raise AssertionError(f"{fam} not 0-ULP vs the shipped launches")
    must = sum(fam in EXACT_FAMILIES for fam, *_ in parity)
    if float(summary[5]) > 5e-4 or int(summary[8]) > 1:
        raise AssertionError("accuracy summary above tolerance")
    print(f"PARITY_PASS cases={cases} exact_vs_base={exact} (required {must} 0-ULP) deterministic={det} "
          f"guards={guards} rope_max_rel_vs_fp64={summary[5]} swiglu_fp16_mismatch={summary[6]}/{summary[7]} "
          f"swiglu_max_fp16_ulp={summary[8]} swiglu_max_rel_vs_base={summary[9]} "
          f"swiglu_rel_1e-4={'PASS' if float(summary[9]) <= 1e-4 else 'FAIL'}", flush=True)


def speed_table(runs):
    for fam, ms in FAMILIES.items():
        for m in ms:
            speeds, times = [], []
            for agg in runs:
                a, b, n = agg[(fam, m)]
                speeds.append(a / b)
                times.append((a / n / 1000.0, b / n / 1000.0))
            print(f"SPEEDUP family={fam} M={m} " + " ".join(
                f"run{i + 1}={s:.3f}x({t[0]:.1f}->{t[1]:.1f}us)" for i, (s, t) in enumerate(zip(speeds, times))) +
                f" min={min(speeds):.3f}x", flush=True)


class Wave21UUnslothBal(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w21u-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_syntax(self):
        env = scratch_env(self.root)
        gen = write_shipped(self.root)
        run([ICPX, *FLAGS, f"-I{gen}", *SYCL, *AOT, "-fsyntax-only", SOURCE], env=env, cwd=self.root, timeout=600)
        for header in HEADERS:
            run([ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only",
                 "-Wno-pragma-once-outside-header", "-x", "c++", header], env=env, cwd=self.root, timeout=600)
            run([GXX, *FLAGS, "-DB70_SHARED_HOST_ONLY", "-fsyntax-only", "-x", "c++", "-"], env=env, cwd=self.root,
                timeout=600, stdin=f'#include "{header.name}"\nint main() {{ return 0; }}\n')
        print("SYNTAX_PASS bmg-g31 AOT test + Xe-LPG headers + B70_SHARED_HOST_ONLY headers", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        runs = int(os.environ.get("W21U_A_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W21U_A_RUNS must be >= 2")
        gen = write_shipped(self.root)
        exe = self.root / "w21u_a"
        run([ICPX, *FLAGS, f"-I{gen}", *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root,
            timeout=1800)
        audit_aot(exe, self.root)
        cursor = journal_cursor()
        outputs = []
        try:
            for index in range(runs):
                print(f"W21U_A_PROCESS_RUN={index + 1}/{runs}", flush=True)
                outputs.append(run([exe, "--gpu" if index == 0 else "--gpu-abba"], env=card4_env(self.root),
                                   cwd=self.root, timeout=1800 if index == 0 else 1200))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn("Card 4 PCI 0000:a3:00.0", out)
        check_parity(outputs[0])
        speed_table([parse_abba(out) for out in outputs])
        print(f"W21U_A_GPU_PASS runs={runs} new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT build, .ze_info audit, parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
