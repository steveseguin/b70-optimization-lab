#!/usr/bin/env python3
"""Wave-24N host/syntax gate; --aot audits BMG .ze_info; --gpu runs Card-5 numerics."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402
from arcane_zeinfo import kernels, sections  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
ROOT = ARCANE.parent
WORK = Path(os.environ.get("W24N_WORK", "/tmp/w24n_gate"))
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO = Path("/mnt/fast-ai/neo-26.44/root")
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
FLAGS = ["-O2", "-pthread", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-overriding-option",
         "-Wno-unused-command-line-argument", *include_flags(), f"-I{ARCANE / 'src/models'}"]
SYCL = ["-fsycl", "-fsycl-targets=spir64_gen", "-Xs", "-device bmg", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
                    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout", re.I)


def run(cmd, env=None, timeout=300):
    proc = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(proc.stdout, end="", flush=True)
    proc.check_returncode()
    return proc.stdout


def compile_sycl(*args, timeout=900):
    setup = f"source {SETVARS} --force >/dev/null 2>&1 && " if SETVARS.exists() else ""
    run(["bash", "-c", setup + 'exec "$@"', "compile", ICPX, *FLAGS, *args], timeout=timeout)


def no_engine_processes():
    for name in ("b70_engine", "arcane"):
        proc = subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode == 0:
            raise AssertionError(f"{name} running; standalone Card-5 gate refused")
        if proc.returncode != 1:
            raise AssertionError(f"pgrep failed for {name}")


def gpu_env():
    env = os.environ.copy()
    if SETVARS.exists():
        paths = subprocess.check_output(
            ["bash", "-c", 'source "$1" --force >/dev/null 2>&1 && printf %s "$LD_LIBRARY_PATH"',
             "oneapi", str(SETVARS)], text=True, timeout=60)
        env["LD_LIBRARY_PATH"] = paths
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(LD_LIBRARY_PATH=os.pathsep.join(libs), ZES_ENABLE_SYSMAN="1",
               ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", SYCL_UR_USE_LEVEL_ZERO_V2="1",
               UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               ZE_AFFINITY_MASK="5", B70_PROF="0")
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def host():
    sanitized = WORK / "host_sanitized"
    run(["g++", *FLAGS, "-O2", "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
         "-no-pie", SOURCE, "-o", sanitized])
    san_env = os.environ.copy()
    san_env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
    out = run([sanitized], env=san_env)
    if "HOST_W24N_VNNI_PASS" not in out:
        raise AssertionError("host marker missing")
    print("W24N_ASAN_UBSAN_PASS", flush=True)
    if Path(ICPX).exists():
        for target, define in (("intel_gpu_bmg_g31", None), ("intel_gpu_mtl_u", "-DB70_XE_LPG=1")):
            extra = [define] if define else []
            compile_sycl("-fsycl", f"-fsycl-targets={target}", *extra, "-Wno-error=unused-parameter",
                         "-fsyntax-only", ARCANE / "src/models/muse_tu.cpp", timeout=1200)
            print(f"W24N_SYNTAX_PASS muse_tu {target}", flush=True)
            compile_sycl("-fsycl", f"-fsycl-targets={target}", *extra,
                         "-Wno-error=unused-parameter", "-Wno-error=unused-function",
                         "-fsyntax-only", ARCANE / "tools/b70_engine.cpp", timeout=1200)
            print(f"W24N_SYNTAX_PASS b70_engine {target}", flush=True)
    else:
        print("W24N_SYNTAX_SKIP icpx unavailable", flush=True)


def audit(binary):
    bad = []
    checked = 0
    for section in sections(binary.read_bytes()):
        body = re.search(rb"(?ms)^kernels:[ \t]*\n(.*?)(?=^\S|\Z)", section)
        if not body:
            raise AssertionError("missing .ze_info kernels")
        records = re.split(rb"(?m)^  - name:[ \t]*", body[1])[1:]
        for entry, record in zip(kernels(section), records, strict=True):
            name = entry["name"]
            if "q4k_muse_vnni" not in name:
                continue
            checked += 1
            info = record.partition(b"\n")[2]
            if not re.search(rb"\bgrf_count:\s*128\b", info):
                bad.append((name, "grf128"))
            if any(entry[field] for field in ("spill_bytes", "spill_fill_bytes", "private_bytes",
                                              "scratch_bytes", "thread_buffer")):
                bad.append(entry)
            if b"per_thread_memory_buffers:" in info:
                bad.append((name, "PTMB"))
    if checked == 0 or bad:
        raise AssertionError(f"W24N ze_info checked={checked} bad={bad}")
    print(f"W24N_ZEINFO_PASS checked={checked} grf=128 spill=0 priv=0 scr=0 ptmb=0", flush=True)


def journal(*args):
    proc = subprocess.run(["journalctl", "-k", "--no-pager", *args], text=True,
                          capture_output=True, timeout=60)
    proc.check_returncode()
    return proc.stdout


def gpu(binary):
    no_engine_processes()
    cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("kernel journal cursor missing")
    try:
        out = run([binary, "--gpu"], env=gpu_env(), timeout=900)
        if "GPU_W24N_VNNI_NUMERICS_PASS" not in out:
            raise AssertionError("GPU numerics marker missing")
    finally:
        faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        if faults:
            raise AssertionError(f"GPU faults {faults}")
    print("W24N_GPU_PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aot", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if not args.gpu:
        host()
    if args.aot or args.gpu:
        binary = WORK / SOURCE.stem
        compile_sycl(*SYCL, SOURCE, "-ldl", "-o", binary, timeout=1800)
        audit(binary)
        if args.gpu:
            gpu(binary)
