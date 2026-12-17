#!/usr/bin/env python3
"""Wave-22P Track A offline source/AOT gate and opt-in Card-4 0-ULP/cold-ABBA test."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CPP = Path(__file__).resolve().with_suffix(".cpp")
HEADER = ROOT / "arcane/src/models/qwen4_lossless_iq3_hits_dec.hpp"
SCRATCH = Path("/mnt/fast-ai/tmp/w22p_a")
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
GPU = "--gpu" in sys.argv
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|job timed out|timed out job", re.I)

def includes():
    dirs = ["arcane/include", "arcane/include/kernels/moe", "arcane/include/kernels/quant",
            "arcane/include/kernels/norm_hc", "arcane/include/runtime", "arcane/include/loaders",
            "arcane/src/models"]
    return [f"-I{ROOT / d}" for d in dirs]

FLAGS = ["-std=c++20", "-O2", "-fsycl", "-fsycl-device-code-split=per_source",
         "-fsycl-max-parallel-link-jobs=1", "-fp-model=precise", "-ffp-contract=off",
         "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", *includes()]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
OFFLINE_AOT = ["-fsycl-targets=intel_gpu_bmg_g21"]

def run(cmd, env=None, timeout=900):
    p = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(p.stdout, end="", flush=True)
    if p.returncode:
        raise RuntimeError(f"command failed rc={p.returncode}: {cmd[0]}")
    return p.stdout

def audit(exe):
    data = exe.read_bytes()
    seen, bad = set(), []
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", "replace").strip()
        if not re.search(r"GateUpHitsKernel|DownHitsKernel|OrderedReduceKernel", name):
            continue
        info = block.split(b"\0", 1)[0]
        if name in seen:
            continue
        seen.add(name)
        def number(key):
            m = re.search(rb"\b" + key.encode() + rb":\s*(\d+)", info)
            return int(m.group(1)) if m else None
        values = {k: number(k) for k in ("grf_count", "simd_size", "spill_size", "private_size", "scratch_size", "slm_size")}
        problems = [f"{k}={v}" for k, v in values.items() if k not in ("slm_size",) and
                    ((k == "grf_count" and v != 128) or (k == "simd_size" and v != 16) or
                     (k not in ("grf_count", "simd_size") and (v or 0) != 0))]
        if b"per_thread_memory_buffers:" in info:
            problems.append("ptmb!=0")
        if problems:
            bad.append(f"{name}: {problems}")
        print(f"ZEINFO kernel={name[:120]} " + " ".join(f"{k}={v}" for k, v in values.items()) + " ptmb=0", flush=True)
    if not seen:
        raise AssertionError("no Wave-22P kernels in ELF")
    if bad:
        raise AssertionError("ELF audit failed:\n" + "\n".join(bad))
    print(f"ZEINFO_PASS kernels={len(seen)} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0", flush=True)

def journal(*args):
    p = subprocess.run(["journalctl", "-k", "--no-pager", *args], text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    if p.returncode:
        raise RuntimeError(p.stderr)
    return p.stdout

def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    source = CPP.read_text()
    header = HEADER.read_text()
    assert '#include "xe2_gemv.hpp"' not in source
    assert '#include "xe2_iquant_moe_small_m.hpp"' not in source
    assert "std::memcpy(&x" not in header and "load_f4_global" in header
    assert "M >= 1 && M <= 8" in header and "DOWN_ROWS = 16" in header
    print("SOURCE_PASS no xe2_gemv/private-float4-memcpy; M=1..8; KRows=16", flush=True)
    exe = SCRATCH / "test_qwen4_w22p_iq3s_hits_decode_gpu"
    if not GPU:
        run([ICPX, *FLAGS, *OFFLINE_AOT, "-fsyntax-only", CPP], timeout=600)
        print("OFFLINE_CHECK_PASS", flush=True)
        return
    if os.environ.get("ZE_AFFINITY_MASK", "4") != "4":
        raise AssertionError("Card 4 only")
    engine = subprocess.run(["pgrep", "-x", "b70_engine"], stdout=subprocess.PIPE, text=True)
    if engine.returncode == 0:
        raise AssertionError("b70_engine is running")
    run([ICPX, *FLAGS, *AOT, CPP, "-o", exe])
    audit(exe)
    compiler = Path(ICPX).resolve().parents[1]
    neo = Path("/mnt/fast-ai/neo-26.44/root")
    libs = [str(neo / "usr/lib/x86_64-linux-gnu"), str(neo / "usr/local/lib"),
            str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
    if os.environ.get("LD_LIBRARY_PATH"):
        libs.append(os.environ["LD_LIBRARY_PATH"])
    env = dict(os.environ, ZE_AFFINITY_MASK="4", ONEAPI_DEVICE_SELECTOR="level_zero:0",
               LD_LIBRARY_PATH=os.pathsep.join(libs),
               ZE_ENABLE_ALT_DRIVERS=str(neo / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", B70_IQUANT_MOE_FAST_V2="0", B70_IQUANT_MOE_SG_VERIFY="0",
               B70_IQUANT_MOE_SG_SMALLM="0", B70_IQUANT_MOE_SG_SMALLM_GU="0")
    env.pop("B70_QWEN4_LOSSLESS_IQ3_HITS_DEC", None)
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    outputs = []
    try:
        outputs.append(run([exe], env=env, timeout=600))
        outputs.append(run([exe, "--abba", "1"], env=env, timeout=600))
        outputs.append(run([exe, "--abba", "2"], env=env, timeout=600))
    finally:
        faults = [x for x in journal("--after-cursor", cursor).splitlines() if FAULTS.search(x)]
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
    if faults:
        raise AssertionError("new GPU faults")
    speeds = {}
    for out in outputs[1:]:
        for m in re.finditer(r"ABBA wtype=(\S+) pass=m1_hybrid M=1 A_us=([\d.]+) B_us=([\d.]+) SPEEDUP=([\d.]+)x", out):
            speeds.setdefault(m.group(1), []).append(tuple(map(float, m.group(2, 3, 4))))
    go = True
    for t in ("IQ3_S", "IQ3_XXS"):
        rows = speeds.get(t, [])
        if len(rows) != 2:
            go = False
            print(f"GO_M1 {t}=INCOMPLETE runs={len(rows)}")
            continue
        a = sum(x[0] for x in rows) / 2
        b = sum(x[1] for x in rows) / 2
        ratio = a / b
        go &= min(x[2] for x in rows) >= 1.03
        print(f"GO_M1 {t} cold_ABBA_A_us={a:.3f} B_us={b:.3f} speedup={ratio:.4f}x min={min(x[2] for x in rows):.4f}x")
    print(f"W22P_DECISION={'GO' if go else 'NO-GO'} B70_QWEN4_LOSSLESS_IQ3_HITS_DEC={'1' if go else '0'} threshold=1.03x parity=0-ULP", flush=True)

if __name__ == "__main__":
    main()
