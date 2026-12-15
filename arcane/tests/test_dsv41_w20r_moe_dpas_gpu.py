#!/usr/bin/env python3
"""Wave-20R Track A. Run with --gpu for physical Card 4 only."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .arcane_include import include_flags
else:
    from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")
FLAGS = ["icpx", "-std=c++20", "-O2", "-fsycl", "-fp-model=precise", "-ffp-contract=off",
         "-Wno-overriding-option", *include_flags()]
FAULT = re.compile(r"Fault response|CAT error|engine.*reset|reset.*engine|exec queue reset|GT\d*: reset|"
                   r"GPU HANG|coredump|timed.out.*(?:job|fence)|job.*timed.out", re.I)


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "-b", "--no-pager", *args], text=True)


def audit(cache):
    # Read execution records only. kernels_misc_info repeats the names without
    # any resource fields. Global private_space is distinct from spill/fill.
    names = set()
    private = 0
    for path in cache.rglob("*.bin"):
        blob = path.read_bytes()
        if b".ze_info" not in blob:
            continue
        for block in re.split(rb"\n  - name:\s*", blob)[1:]:
            info = block.split(b"\0", 1)[0]
            name = info.split(b"\n", 1)[0].strip()
            if b"execution_env:" not in info or b"EsimdDsv41" not in name or b"DpasKernel" not in name:
                continue
            if (not re.search(rb"\bgrf_count:\s*128\b", info)
                    or not re.search(rb"\bsimd_size:\s*1\b", info)
                    or re.search(rb"\b(?:spill|scratch)(?:_mem)?_size:\s*[1-9]", info)):
                raise AssertionError(f"unexpected resources {info[:700]!r}")
            if b"per_thread_memory_buffers:" in info:
                buffers = info.split(b"per_thread_memory_buffers:", 1)[1]
                if (re.findall(rb"\busage:\s*(\w+)", buffers) != [b"private_space"]
                        or re.findall(rb"- type:\s*(\w+)", buffers) != [b"global"]):
                    raise AssertionError(f"spill/scratch {name!r} {buffers[:500]!r}")
                private += 1
            names.add(name)
    # Require both dtype specializations for each small kernel and all
    # 3 GateUp + 3*2*2 DownScale WG_N=16 prefill variants.
    split = [n for n in names if b"GateUp" in n and n.endswith(b"Li4ELi4EEE")]
    small = [n for n in names if b"DownScale" in n and b"Li2ELb0E" in n]
    wide_gu = [n for n in names if b"GateUp" in n and n.endswith(b"Li16ELi1EEE")]
    wide_dn = [n for n in names if b"DownScale" in n and re.search(rb"Li16ELb[01]EEE$", n)]
    counts = tuple(map(len, (split, small, wide_gu, wide_dn)))
    if counts != (2, 4, 3, 12):
        raise AssertionError(f"incomplete JIT coverage {counts}: {sorted(names)}")
    print(f"JIT .ze_info kernels={len(names)} variants={counts} grf=128 simd=1 "
          f"global_private_entries={private} bad_spills=0", flush=True)


def run(*args, env, cwd):
    prefix = [] if shutil.which("icpx") else [
        "bash", "-c", 'source /opt/intel/oneapi/setvars.sh >/dev/null && exec "$@"', "w20r"]
    subprocess.run([*prefix, *args], cwd=cwd, env=env, check=True)


def build(mode):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20r-") as directory:
        tmp = Path(directory)
        exe = tmp / "test"
        cache = tmp / "cache"
        env = dict(os.environ, TMPDIR=directory)
        for key in ("IQ1_PACKED_LUT", "MOE_DPAS_M16", "MOE_DPAS_WGN16", "MOE_DPAS_KSPLIT"):
            env.pop("B70_DSV41_" + key, None)
        cmd = FLAGS.copy()
        if mode == "syntax":
            run(*cmd, "-DTEST_GPU_MODE", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE, env=env, cwd=tmp)
            print("XELPG_SYNTAX_OK", flush=True)
            return
        if mode == "gpu":
            if (env.get("ONEAPI_DEVICE_SELECTOR", "level_zero:4") != "level_zero:4"
                    or env.get("ZE_AFFINITY_MASK", "4") != "4"):
                raise ValueError("requires physical Card 4")
            cmd += ["-DTEST_GPU_MODE", "-fsycl-device-code-split=per_kernel",
                    "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
            # Level Zero applies its mask before SYCL indexes devices. Check
            # the PCI address in the binary before creating any queue.
            env.update(ZE_AFFINITY_MASK="4", ONEAPI_DEVICE_SELECTOR="level_zero:0",
                       ZES_ENABLE_SYSMAN="1", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                       SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0",
                       SYCL_CACHE_PERSISTENT="1")
        else:
            cmd.append("-fsycl-host-only")
        if mode == "sanitize":
            cmd += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    "-Wno-option-ignored", "-fno-omit-frame-pointer"]
        run(*cmd, SOURCE, "-o", exe, env=env, cwd=tmp)
        if mode == "sanitize":
            symbols = subprocess.check_output(["nm", exe], text=True)
            if "__asan_init" not in symbols or "__ubsan_handle_" not in symbols:
                raise AssertionError("missing ASan or UBSan")
        if mode != "gpu":
            run(exe, env=env, cwd=tmp)
            return
        print("JIT binary built. ZE_AFFINITY_MASK=4 -> logical level_zero:0, PCI 0000:a3:00.0", flush=True)
        cursor = journal("-n", "1", "--show-cursor").split("-- cursor: ")[1].strip()
        try:
            run(exe, env=env, cwd=tmp)
        finally:
            faults = [s for s in journal("--after-cursor", cursor).splitlines() if FAULT.search(s)]
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError("\n".join(faults))
        audit(cache)


class Wave20R(unittest.TestCase):
    def test_cpu(self):
        build("cpu")

    def test_sanitizers(self):
        build("sanitize")

    def test_syntax(self):
        build("syntax")

    @unittest.skipUnless(GPU, "SKIPPED Card 4 GPU gate (use --gpu)")
    def test_z_gpu(self):
        build("gpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
