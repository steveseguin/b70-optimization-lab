#!/usr/bin/env python3
"""Wave-22F Track A: 0-ULP Q8_0 dual QKV (wq_a = GemvMRKernel<GGML_Q8_0, M, 1>, wkv = launch_gemv_kpar_typed<GGML_Q8_0, 8, M>).

Offline (default): pins the xe2_gemv.hpp source the test transcribes (GemvMR Q8_0 branch, gemv_kpar Q8_0 accumulate /
reduction, the launch_gemm / launch_gemv_kpar / dispatch_gemv_mr routing for N = 1280 and N = 512), then concurrent
icpx -fsyntax-only -Werror for bmg-g31, Xe-LPG and host-only, plus the host-only checks built with g++ and run.

--gpu (Card 4 only): AOT bmg-g31 build, .ze_info audit of every Dsv41LosslessQ8 kernel (grf 128, simd 16, no spill /
private / scratch / per-thread memory buffer), one --gpu parity process (M = 1 shipped-kernel oracle, memcmp == 0 on
qa and kv for 19 M values x 4 patterns, R = 1 and 2 at M <= 8), two fresh --gpu-abba processes (cold >= 256 MiB
weight ring, A = separate, B = fused), zero new GPU faults in the kernel journal.

  ZE_AFFINITY_MASK=4 python3 -B arcane/tests/test_dsv41_w22f_q8_dual_qkv_0ulp_gpu.py --gpu
Scratch: /mnt/fast-ai/tmp/w22f_a.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GEMV = SOURCE.parents[1] / "include/kernels/dpas/xe2_gemv.hpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = Path("/mnt/fast-ai/tmp/w22f_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "4"
CARD_PCI = "0000:a3:00.0"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
PARITY_M = (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128, 256, 512)
ABBA_M = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512)
EXPECTED_KERNELS = 17  # dual decode M = 1..8 x R = 1, 2 + dual prefill (+ the wq_a multi prefill)
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|devcoredump|coredump|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")

# Source pins: the shipped lines the .cpp transcribes / relies on (whitespace-normalised substrings).
PINS = (
    "float w0 = static_cast<float>(qs[lane]);",
    "float w1 = static_cast<float>(qs[lane + 16]);",
    "int k0 = b * 32 + lane;",
    "acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);",
    "for (int b = sg_id; b < n_blocks; b += wg_sg) {",
    "float sg_sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());",
    "if (lane == 0) s_acc[m * WG_SG + sg_id] = sg_sum;",
    "float v = (lane < WG_SG) ? s_acc[m * WG_SG + lane] : 0.0f;",
    "float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());",
    "else          Y[idx]  = tot + bv;",
    "gemv_kpar_accum_row_q8_0<GGML_Q8_0, M_CONST>(wrow, X, K, n_blocks, sg_id, lane, WG_SG, acc);",
    "if (wtype == GGML_Q8_0 && (K % 32 == 0))   { launch_gemv_kpar<GGML_Q8_0>(q, W, X, Y, N, K, M, bias, add_to_y); return; }",
    "if (Md <= kpar_m_max && N <= 512 && K >= 512) {",
    "else                  launch_gemv_kpar_typed<WType, 8, 4>(q, W, xc, yc, N, K, bias, add_to_y);",
    "if (N <= 128) {",
    "const int k0 = b * 32 + lane * 2;",
    "const uint16_t qpair = reinterpret_cast<const uint16_t*>(blk + 2)[lane];",
    "acc[0][m] = mac(acc[0][m], d, w0 * xv.x() + w1 * xv.y());",
    "acc[r][m] = mac(acc[r][m], d, w0 * x0[m] + w1 * x1[m]);",
    "const float bv = (bias && r < n_act) ? bias[row] : 0.0f;",
    "const float tot = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());",
    "if (N >= 4096) launch_gemv_mr<WType, M_BATCH, 2>(q, W, X, Y, N, K, bias, add_to_y);",
    "else           launch_gemv_mr<WType, M_BATCH, 1>(q, W, X, Y, N, K, bias, add_to_y);",
    "launch_gemv_mr<WType, M_BATCH, 1>(q, W, X, Y, N, K, bias, add_to_y);",
)


def run(cmd, env=None, cwd=None, timeout=600):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def card_env(directory):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK=CARD, ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
    env.pop("B70_DSV41_LOSSLESS_Q8_PF", None)
    env.pop("B70_VERIFY_CHUNK", None)
    return env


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


def audit_aot(exe):
    """Every prefill kernel: grf 128, simd 16, and no spill / private / scratch anywhere in its .ze_info."""
    data = Path(exe).read_bytes()
    found = {}
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if not name.startswith("_ZTSN3b7016dsv41_lossless_q8_0") and "Dsv41LosslessQ8" not in name:
            continue
        info = block.split(b"\0", 1)[0].split(b"\n  - name:", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        grf = re.search(rb"\bgrf_count:\s*(\d+)", info)
        simd = re.search(rb"\bsimd_size:\s*(\d+)", info)
        priv = re.search(rb"\bprivate_size:\s*(\d+)", info)
        sizes = [(k.decode(), int(v)) for k, v in
                 re.findall(rb"\b((?:spill|private|scratch)\w*?_size|slm_size):\s*(\d+)", info)]
        bad = [f"{k}={v}" for k, v in sizes if k != "slm_size" and v]
        if not grf or int(grf.group(1)) != 128 or not simd or int(simd.group(1)) != 16:
            raise AssertionError(f"bad grf/simd in .ze_info for {name}")
        if bad or b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"spill/private/scratch in .ze_info for {name}: {bad}")
        slm = dict(sizes).get("slm_size", 0)
        found[name] = slm
        print(f"ZEINFO kernel={name[:110]} grf=128 simd=16 spill=0 private_mem=0 "
              f"execution_env.private_size={int(priv.group(1)) if priv else 0} scratch=0 slm={slm}", flush=True)
    if len(found) < EXPECTED_KERNELS:
        raise AssertionError(f"expected >= {EXPECTED_KERNELS} Dsv41LosslessQ8 .ze_info entries, found {len(found)}")
    print(f"AOT_ZEINFO_PASS dsv41_q8_kernels={len(found)} grf=128 simd=16 spill=0 priv=0 scratch=0 ptmb=0", flush=True)


def parse_parity(out):
    rows = set(re.findall(r"^PARITY M=(\d+) R=(\d) pattern=(\d) qa_memcmp=0 kv_memcmp=0$", out, re.M))
    want = {(str(m), str(r), str(p)) for m in PARITY_M for r in ((1, 2) if m <= 8 else (0,)) for p in range(4)}
    if rows != want:
        raise AssertionError(f"incomplete parity: missing={sorted(want - rows)[:8]}")
    if len(re.findall(r"^SEPARATE pattern=\d tokens=512 memcmp=0$", out, re.M)) != 4 or "W22F_GPU_PASS" not in out:
        raise AssertionError("GPU parity process did not pass")
    print(f"PARITY_PASS cases={len(rows)} memcmp=0 (qa and kv)", flush=True)


def parse_abba(out):
    if "ABBA_DONE failures=0" not in out or "W22F_ABBA_PASS" not in out:
        raise AssertionError("ABBA process did not finish")
    speed = {int(m): (float(a), float(b), float(s)) for m, a, b, s in
             re.findall(r"^SPEEDUP M=(\d+) slots=\d+ A_us=([\d.]+) B_us=([\d.]+) SPEEDUP=([\d.]+)x mismatches=0$",
                        out, re.M)}
    rchk = {int(m): float(s) for m, s in re.findall(r"^RCHECK M=(\d+) .* R2_over_R1=([\d.]+)x$", out, re.M)}
    if set(speed) != set(ABBA_M):
        raise AssertionError("incomplete ABBA")
    return speed, rchk


class Wave22FDualQkv(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22f-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_source_pins(self):
        text = re.sub(r"[ \t]+", " ", GEMV.read_text())
        missing = [p for p in PINS if re.sub(r"[ \t]+", " ", p) not in text]
        self.assertEqual(missing, [])
        print(f"SOURCE_PINS_PASS pins={len(PINS)} file={GEMV.name}", flush=True)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22f_host"
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            "xe-lpg": [ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE],
            "host-only": [ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", SOURCE],
            "host-run": ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host],
        }
        start = time.monotonic()
        procs = {k: subprocess.Popen([str(c) for c in v], env=env, cwd=self.root, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for k, v in jobs.items()}
        failed = []
        for key, proc in procs.items():
            out, _ = proc.communicate(timeout=300)
            if proc.returncode or out.strip():
                print(out, end="", flush=True)
                failed.append(key)
        self.assertEqual(failed, [])
        out = run([host], env=env, cwd=self.root, timeout=60)
        self.assertRegex(out, r"CPU W22F host checks=\d+ failures=0")
        print(f"SYNTAX_PASS bmg-g31 + Xe-LPG + host-only (0 warnings), host checks run, "
              f"wall={time.monotonic() - start:.1f}s", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        engine = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True)
        self.assertNotEqual(engine.returncode, 0, f"b70_engine is running (pids {engine.stdout.split()})")
        runs = int(os.environ.get("W22F_RUNS", "2"))
        self.assertGreaterEqual(runs, 2, "W22F_RUNS must be >= 2")
        exe = Path(os.environ.get("W22F_EXE", "")) if os.environ.get("W22F_EXE") else self.root / "w22f_a"
        if not os.environ.get("W22F_EXE"):
            start = time.monotonic()
            run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root,
                timeout=900)
            print(f"AOT_BUILD_S={time.monotonic() - start:.1f}", flush=True)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for index, command in enumerate(["--gpu"] + ["--gpu-abba"] * runs):
                print(f"W22F_PROCESS_RUN={index + 1}/{runs + 1} command={command}", flush=True)
                outputs.append(run([exe, command], env=card_env(self.root), cwd=self.root, timeout=300))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            for line in faults:
                print(f"FAULT {line}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn(f"pci={CARD_PCI}", out)
        parse_parity(outputs[0])
        abba = [parse_abba(out) for out in outputs[1:]]
        for m in ABBA_M:
            speeds = [a[0][m][2] for a in abba]
            a_us = sum(a[0][m][0] for a in abba) / len(abba)
            b_us = sum(a[0][m][1] for a in abba) / len(abba)
            r2 = [a[1][m] for a in abba if m in a[1]]
            print(f"SPEEDUP_TABLE M={m} separate_us={a_us:.1f} fused_us={b_us:.1f} " +
                  " ".join(f"run{i + 1}={s:.4f}x" for i, s in enumerate(speeds)) + f" min={min(speeds):.4f}x" +
                  (f" R2_over_R1_min={min(r2):.4f}x" if r2 else ""), flush=True)
        print(f"W22F_A_GPU_PASS runs={runs} new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
