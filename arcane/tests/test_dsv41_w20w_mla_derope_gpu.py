#!/usr/bin/env python3
"""Wave-20W issue #439: physical-Card-5 strict-MLA de-RoPE profiling gate."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
HEADER = SOURCE.parents[1] / "include/kernels/attention/xe2_dsv41_attn.hpp"
MLA_TU = SOURCE.parents[1] / "src/models/mla_moe_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(),
         f"-I{MLA_TU.parent}", "-Wno-overriding-option", "-fp-model=precise",
         "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULT = re.compile(r"Fault response|CAT error|engine reset|GPU HANG|devcoredump|coredump|timed out job|job timeout", re.I)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *args], text=True, timeout=30)


def audit_jit(cache):
    entries = 0
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name, _, info = block.partition(b"\n")
            info = info.split(b"\0", 1)[0]
            if b"execution_env:" not in info:
                continue
            entries += 1
            if not re.search(rb"\bgrf_count:\s*128\b", info):
                raise AssertionError(f"GRF is not 128 in {name!r}")
            if (re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"spill/private/scratch usage in {name!r}")
    if entries < 3:
        raise AssertionError(f"missing JIT .ze_info entries: {entries}")
    print(f"JIT_ZEINFO entries={entries} grf=128 bad_spills=0", flush=True)


def syntax(target, define=None):
    command = [ICPX, *FLAGS, "-fsycl", f"-fsycl-targets={target}", "-fsyntax-only",
               "-Wno-error=unused-parameter"]
    if define:
        command.append(define)
    command.append(str(MLA_TU))
    subprocess.run(command, check=True, timeout=300)


def main():
    if os.environ.get("ZE_AFFINITY_MASK", "5") != "5":
        raise ValueError("Wave-20W requires ZE_AFFINITY_MASK=5 (physical Card 5 only)")
    with tempfile.TemporaryDirectory(prefix="dsv41-w20w-") as directory:
        root = Path(directory)
        exe = root / "test"
        cache = root / "cache"
        env = dict(os.environ, TMPDIR=directory, ZE_AFFINITY_MASK="5",
                   ONEAPI_DEVICE_SELECTOR="level_zero:0", SYCL_CACHE_PERSISTENT="1",
                   SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        compiler = Path(ICPX).resolve().parents[1]
        libs = [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
        if env.get("LD_LIBRARY_PATH"):
            libs.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
        command = [ICPX, *FLAGS, "-fsycl", str(SOURCE), "-o", str(exe)]
        print("COMPILE=" + " ".join(command), flush=True)
        subprocess.run(command, env=env, cwd=root, check=True, timeout=300)
        print(f"SHA256_HEADER={sha256(HEADER)}", flush=True)
        print(f"SHA256_TEST_CPP={sha256(SOURCE)}", flush=True)
        print(f"SHA256_TEST_BINARY={sha256(exe)}", flush=True)
        cursor = journal("-n", "0", "--show-cursor").partition("-- cursor: ")[2].strip()
        if not cursor:
            raise AssertionError("missing kernel journal cursor")
        print("RUN=ZE_AFFINITY_MASK=5 ONEAPI_DEVICE_SELECTOR=level_zero:0 " + str(exe), flush=True)
        try:
            run = subprocess.run([str(exe)], env=env, cwd=root, text=True,
                                 stdout=subprocess.PIPE, timeout=600)
            print(run.stdout, end="", flush=True)
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULT.search(line)]
            for line in faults:
                print("FAULT:", line, flush=True)
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError("new GPU fault lines")
        run.check_returncode()
        rows = re.findall(r"^PROFILE M=(\d+) ratio=(\d+) .* main_us=([\d.]+) rope_us=([\d.]+) ring_us=([\d.]+) rope_pct=([\d.]+)$",
                          run.stdout, re.M)
        if len(rows) != 12:
            raise AssertionError(f"expected 12 profile rows, got {len(rows)}")
        small = [(float(main), float(rope), float(pct)) for m, ratio, main, rope, ring, pct in rows if int(m) <= 8]
        noise = all(rope < 10.0 and pct < 1.5 for main, rope, pct in small)
        expected = "DECISION_M_LE8_ROPE_NOISE=1" if noise else "DECISION_M_LE8_ROPE_NOISE=0"
        if expected not in run.stdout:
            raise AssertionError("C++ decision does not match timing table")
        if not re.search(r"GPU_BITEXACT_MEMCMP=([1-9]\d*) FAILURES=0", run.stdout):
            raise AssertionError("bit-exact stage verification failed")
        abba = re.findall(r"^ABBA M=(?:1|2|5|8) ratio=(?:1|2) .* speedup=([\d.]+)x memcmp=0$",
                          run.stdout, re.M)
        if len(abba) != 8:
            raise AssertionError(f"expected 8 exact ABBA rows, got {len(abba)}")
        audit_jit(cache)
        for target, define in (("intel_gpu_bmg_g31", None), ("intel_gpu_lnl_m", "-DB70_XE_LPG=1")):
            syntax(target, define)
            print(f"SYNTAX_OK target={target} define={define or 'none'} source=mla_moe_tu.cpp", flush=True)
        print("W20W_PROFILE_GATE=PASS", flush=True)


if __name__ == "__main__":
    main()
