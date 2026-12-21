#!/usr/bin/env python3
"""Wave-24R test runner: host CPU/ASan/UBSan + BMG/Xe-LPG syntax + optional Card 4,5 GPU parity & bench."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
ARCANE = Path(__file__).resolve().parents[1]
SRC = ARCANE / "tests/test_muse_w24r_tp_megatron_gpu.cpp"
INC = [
    f"-I{ARCANE / 'include'}",
    f"-I{ARCANE / 'include/runtime'}",
    f"-I{ARCANE / 'include/loaders'}",
    f"-I{ARCANE / 'include/kernels/dpas'}",
    f"-I{ARCANE / 'include/kernels/moe'}",
    f"-I{ARCANE / 'include/kernels/attention'}",
    f"-I{ARCANE / 'include/kernels/ssm'}",
    f"-I{ARCANE / 'include/kernels/norm_hc'}",
    f"-I{ARCANE / 'include/kernels/quant'}",
    f"-I{ARCANE / 'include/kernels/sampling'}",
    f"-I{ARCANE / 'src/models'}",
    f"-I{ARCANE / 'src'}",
]


def run_host():
    with tempfile.TemporaryDirectory() as td:
        for label, flags in (
            ("opt", ["-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]),
            ("asan", ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                      "-Wall", "-Wextra", "-Werror"]),
        ):
            out = Path(td) / label
            subprocess.run(["g++", "-std=c++20", "-DB70_SHARED_HOST_ONLY", *flags, *INC, str(SRC), "-o", str(out)],
                           check=True, timeout=60)
            env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
            res = subprocess.run([str(out)], check=True, capture_output=True, text=True, env=env, timeout=60)
            print(res.stdout.strip())
            assert "MUSE_W24R_HOST_PASS" in res.stdout


def run_syntax():
    icpx = shutil.which("icpx")
    if not icpx:
        print("W24R_SYNTAX_SKIPPED (no icpx)")
        return
    for name, extra in (("bmg", []), ("xelpg", ["-DB70_XE_LPG=1"])):
        cmd = [icpx, "-O2", "-pthread", "-std=c++20", "-Wall", "-Wextra",
               "-Wno-overriding-option", "-Wno-unused-command-line-argument", "-Wno-error=unused-parameter",
               *INC, "-fsycl", "-fsycl-targets=intel_gpu_bmg_g31", "-DB70_HAS_FP8_E5M2=1",
               *extra, "-fsyntax-only", str(ARCANE / "src/models/muse_tu.cpp")]
        subprocess.run(cmd, check=True, timeout=180)
    print("W24R_SYNTAX_BMG_AND_XELPG_OK")


def run_gpu(c0, c1):
    icpx = shutil.which("icpx")
    if not icpx:
        raise RuntimeError("icpx not found for --gpu")
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "w24r_gpu"
        cmd = [icpx, "-fsycl", "-O2", "-std=c++20", "-Wall", "-Wextra",
               "-fp-model=precise", "-ffp-contract=off",
               "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
               "-Wno-overriding-option", "-fsycl-targets=intel_gpu_bmg_g31",
               "-DB70_HAS_FP8_E5M2=1", "-DB70_HAS_L0_BCS_INTEROP=1",
               *INC, str(SRC), "-o", str(exe), "-lze_loader"]
        subprocess.run(cmd, check=True, timeout=300)
        ze_out = subprocess.run([sys.executable, "-B", str(ARCANE / "tests/arcane_zeinfo.py"), str(exe)],
                                check=True, capture_output=True, text=True, timeout=60)
        ze = json.loads(ze_out.stdout)
        print(f"W24R_ZEINFO images={ze['images']} kernels={ze['kernels']} spills={ze['spills']} "
              f"priv={ze['private_kernels']} tb={ze['thread_buffer_kernels']}")
        assert ze["spills"] == 0 and ze["private_kernels"] == 0 and ze["thread_buffer_kernels"] == 0, ze
        env = dict(os.environ,
                   ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                   ZES_ENABLE_SYSMAN="1",
                   SYCL_UR_USE_LEVEL_ZERO_V2="1",
                   UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1")
        neo = Path("/mnt/fast-ai/neo-26.44/root")
        if neo.exists():
            libs = [str(neo / "usr/lib/x86_64-linux-gnu"), str(neo / "usr/local/lib")]
            if env.get("LD_LIBRARY_PATH"):
                libs.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
            env["ZE_ENABLE_ALT_DRIVERS"] = str(neo / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1")
        res = subprocess.run([str(exe), str(c0), str(c1)], capture_output=True, text=True,
                             env=env, timeout=180)
        if res.stdout.strip():
            print(res.stdout.strip())
        if res.returncode != 0:
            if res.stderr.strip():
                print(res.stderr.strip(), file=sys.stderr)
            raise RuntimeError(f"w24r_gpu failed with code {res.returncode}")
        assert "MUSE_W24R_GPU_PASS" in res.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--cards", default="4,5")
    args = ap.parse_args()
    run_host()
    run_syntax()
    if args.gpu:
        c0, c1 = [int(x) for x in args.cards.split(",")]
        run_gpu(c0, c1)


if __name__ == "__main__":
    main()
