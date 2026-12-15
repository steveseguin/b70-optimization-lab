#!/usr/bin/env python3
"""Wave-20S Track B (MoE M16 for all DSV41 I-quants). Run with --gpu for physical Card 4 only."""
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


GU = re.compile(rb"GateUpDpasKernelILj(\d+)ELb([01])ELi(\d+)ELb([01])ELb([01])ELi(\d+)ELi(\d+)E")
DN = re.compile(rb"DownScaleDpasKernelImplILj(\d+)ELi(\d+)ELb([01])ELb([01])ELi(\d+)ELi(\d+)ELb([01])E")
TYPES = {19: "IQ1_S", 29: "IQ1_M", 16: "IQ2_XXS", 17: "IQ2_XS", 22: "IQ2_S", 18: "IQ3_XXS", 21: "IQ3_S"}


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
    # Every format must have compiled (0 spills) its RC16 GateUp WG_N=16 and
    # RC16 DownScale NT=2 WG_N=16 FP16 kernels.
    gu16, dn16 = {}, {}
    for n in names:
        if (m := GU.search(n)) and int(m[3]) == 16:
            gu16.setdefault(TYPES.get(int(m[1]), m[1]), set()).add(f"WN{m[6].decode()}" + ("f32" if m[2] == b"1" else ""))
        if (m := DN.search(n)) and int(m[2]) == 16:
            dn16.setdefault(TYPES.get(int(m[1]), m[1]), set()).add(f"NT{m[5].decode()}WN{m[6].decode()}" + ("h" if m[7] == b"1" else "f"))
    for t in TYPES.values():
        if "WN16" not in gu16.get(t, ()) or "NT2WN16h" not in dn16.get(t, ()):
            raise AssertionError(f"missing RC16 coverage for {t}: {gu16.get(t)} {dn16.get(t)}")
        print(f"RC16 {t}: GateUp {sorted(gu16[t])} DownScale {sorted(dn16[t])}", flush=True)
    print(f"JIT .ze_info kernels={len(names)} grf=128 simd=1 "
          f"global_private_entries={private} bad_spills=0", flush=True)


def run(*args, env, cwd):
    prefix = [] if shutil.which("icpx") else [
        "bash", "-c", 'source /opt/intel/oneapi/setvars.sh >/dev/null && exec "$@"', "w20s"]
    subprocess.run([*prefix, *args], cwd=cwd, env=env, check=True)


def build(mode):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20s-") as directory:
        tmp = Path(directory)
        exe = tmp / "test"
        cache = tmp / "cache"
        env = dict(os.environ, TMPDIR=directory)
        for key in ("IQ1_PACKED_LUT", "MOE_DPAS_M16", "MOE_DPAS_WGN16", "MOE_DPAS_KSPLIT", "MOE_M16_ALL"):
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


class Wave20S(unittest.TestCase):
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
