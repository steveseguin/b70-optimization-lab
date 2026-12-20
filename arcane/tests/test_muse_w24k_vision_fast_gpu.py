#!/usr/bin/env python3
"""Wave-24K Muse ViT. Default CPU + syntax, --aot offline audit, --gpu Card 5."""
import argparse
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_zeinfo import kernels, sections  # noqa: E402
from test_muse_w24i_vision_gpu import (  # noqa: E402
    FAULTS, FLAGS, ICPX, MMPROJ, MODELS, SYCL, gpu_env, journal, no_engine_processes, run,
)

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
WORK = Path(os.environ.get("W24K_WORK", "/tmp/w24k_vis_a"))
EXE = WORK / SOURCE.stem
SETVARS = Path("/opt/intel/oneapi/setvars.sh")


def compile_sycl(*args):
    setup = f"source {SETVARS} --force >/dev/null 2>&1 && " if SETVARS.exists() else ""
    run(["bash", "-c", setup + 'exec "$@"', "compile", ICPX, *FLAGS, f"-I{MODELS}",
         *args], timeout=1800)


def host():
    exe = WORK / "host_gate"
    run(["g++", *FLAGS, "-DB70_SHARED_HOST_ONLY=1", f"-I{MODELS}", SOURCE, "-o", exe])
    output = run([exe])
    if "HOST_W24K_VISION_PASS" not in output or "W24K_PACK_HOST_PASS" not in output:
        raise AssertionError("missing CPU gate")
    if Path(ICPX).exists():
        for target, flag in (("intel_gpu_bmg_g31", "-DB70_HAS_FP8_E5M2=1"),
                             ("intel_gpu_mtl_u", "-DB70_XE_LPG=1")):
            compile_sycl("-fsycl", f"-fsycl-targets={target}", flag, "-fsyntax-only", SOURCE)
            print(f"W24K_SYNTAX_PASS {target} {flag}", flush=True)
    else:
        print("W24K_SYNTAX_SKIP icpx unavailable", flush=True)


def audit(exe):
    # Test identities as well as counts. Losing one Fast specialization must fail
    # even if another image happens to contain a duplicate kernel.
    required = {"LayerNormKernel", "PatchifyKernel", "GatherKernel", "PixelShuffleKernel",
                "Rope2dKernel", "SegmentAttentionSimt", "SegmentAttentionXmxILb0E",
                "SegmentAttentionXmxILb1E"}
    for dtype in (0, 3, 8, 30):  # F32, Q4_1, Q8_0, BF16
        for packed in ((0, 1) if dtype in (3, 8) else (0,)):
            required.add(f"GemmSimtILj{dtype}ELb{packed}E")
            for fast in (0, 1):
                for rb in (1, 2):
                    required.add(f"GemmXmxILj{dtype}ELb{fast}ELb{packed}ELi{rb}E")
    found, bad = [], []
    for section in sections(exe.read_bytes()):
        for entry in kernels(section):
            name = entry["name"]
            found.append(name)
            if any(entry[key] for key in ("spill_bytes", "spill_fill_bytes", "private_bytes",
                                          "scratch_bytes", "thread_buffer")):
                bad.append(entry)
            # Check raw metadata too, including unexpected PTMB formats.
            block = section.split(name.encode(), 1)[1].split(b"\n  - name:", 1)[0]
            if b"per_thread_memory_buffers:" in block or "GeluErfKernel" in name:
                bad.append(name)
            simd = b"1" if "Xmx" in name else b"16"
            if not re.search(rb"\bsimd_size:\s*" + simd + rb"\b", block) or not re.search(
                    rb"\bgrf_count:\s*128\b", block):
                bad.append(f"unexpected SIMD width or GRF count in {name}")
    missing = sorted(k for k in required if not any(k in name for name in found))
    if missing or bad:
        raise AssertionError(f"vision audit missing={missing} bad={bad}")
    print(f"W24K_ZEINFO_PASS entries={len(found)} grf=128 spill_bytes=0 private_bytes=0 "
          f"scratch_bytes=0 thread_buffer=false binary={exe}", flush=True)


def gpu():
    env = gpu_env()
    env["B70_MUSE_VISION_MAX_TOKENS"] = "4096"
    no_engine_processes()
    cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("missing kernel journal cursor")
    log = WORK / "gpu.log"
    log.write_text("")
    try:
        output = run([EXE, "--gpu", MMPROJ], env=env, timeout=1800, log=log)
        if ("W24K_PACK_GPU_PASS" not in output or "W24K_BOUNDARIES_PASS" not in output or
                "REAL_W24K_PASS" not in output or output.count("REAL_SPLIT ") != 3 or
                output.count("REAL_BENCH ") != 9 or output.count("REAL_PARITY ") != 6):
            raise AssertionError("incomplete ViT benchmark or parity results")
    finally:
        faults = [s for s in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(s)]
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        with log.open("a") as f:
            f.write(f"TOTAL_NEW_GPU_FAULTS={len(faults)}\n")
        if faults:
            raise AssertionError(f"GPU faults {faults}")
    print(f"W24K_GPU_PASS log={log}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aot", action="store_true", help="also compile and audit BMG without GPU access")
    parser.add_argument("--gpu", action="store_true", help="build, audit and run the Card-5 gate")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if not args.gpu:
        host()
    if args.aot or args.gpu:
        compile_sycl(*SYCL, SOURCE, "-ldl", "-o", EXE)
        audit(EXE)
    if args.gpu:
        gpu()
