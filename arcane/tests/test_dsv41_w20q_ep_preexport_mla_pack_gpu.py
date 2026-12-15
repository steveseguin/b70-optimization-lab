#!/usr/bin/env python3
"""Wave-20Q Track B: EP6 FP16 pre-export + fused MLA (FP16, per-32 sum) epilogue.

Host and sanitizer checks always run, plus a -DB70_XE_LPG=1 syntax check of the
touched headers. Use --gpu for the Card 5 (level_zero:5) spir64 JIT gate: 0-ULP
parity, EP6 contract checks, ABBA timing, kernel-journal fault scan and a .ze_info
audit of the JIT cache (grf=128, no spill/private/scratch).
"""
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
ARCANE = SOURCE.parents[1]
MODELS = ARCANE / "src" / "models"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT", ARCANE / "tools" / "audit_zeinfo.py"))
if not AUDIT.is_file():
    AUDIT = Path("/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")
FILTER = "GroupedMlaDpasKernel|W20qPackProbe|PackF16SumKernel|Dsv41EpPackXHalfKernel|StageWindow|UpdateRing"
# Exact kernels this gate must find in the JIT cache (the fused one and its FP32 twin).
EXPECTED = {
    "GroupedMlaDpasKernelILi4ELb0ELb1ELb1ELb1EE": 1,
    "GroupedMlaDpasKernelILi4ELb0ELb1ELb1ELb0EE": 1,
    "W20qPackProbeKernel": 1,
    "StageWindowEsimdKernel": 1,
    "UpdateRingEsimdKernel": 1,
    "PackF16SumKernelILb0EE": 16,
    "Dsv41EpPackXHalfKernel": 16,
}
FAULT = re.compile(r"Fault response|CAT error|engine.*reset|reset.*engine|GT\d*: reset|GPU HANG|"
                   r"devcoredump|device coredump|GPU.*coredump|timed.out.*(?:job|fence)|job.*timed.out", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")
COMMON = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", *include_flags(), f"-I{MODELS}"]
SYCL = ["icpx", "-fsycl", *COMMON, "-Wno-unused-parameter", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]


def oneapi(cmd):
    # Allow host-only runs from a shell without oneAPI initialized.
    if shutil.which("icpx") or cmd[0] != "icpx" and not cmd[0].startswith("/"):
        return cmd
    return ["bash", "-c", 'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 && exec "$@"', "w20q", *cmd]


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *args], text=True)


def audit_jit(cache: Path):
    padded = cache.parent / "jit.bin"
    with padded.open("wb") as dst:
        for path in sorted(cache.rglob("*.bin")):
            data = path.read_bytes()
            if b".ze_info" in data:
                dst.write(bytes(64))  # the auditor skips an ELF at offset zero as the host binary
                dst.write(data)
    out = subprocess.run([sys.executable, "-I", str(AUDIT), str(padded), FILTER], text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    if out.returncode or "bad_spills=0" not in out.stdout:
        print(out.stdout, flush=True)
        raise AssertionError("audit_zeinfo.py failed")
    rows = [line.strip() for line in out.stdout.splitlines() if "[zebin " in line]
    found = set()
    for row in rows:
        name = row.split("] ", 1)[1].split(" |", 1)[0]
        key = next((k for k in EXPECTED if k in name), None)
        if not key:
            continue
        if "grf=None simd=None" in row:
            continue  # name-only kernels_misc_info record; the execution_env row is checked
        if not row.endswith(f"grf=128 simd={EXPECTED[key]} spill=0 priv=0 scratch=0"):
            raise AssertionError(f"unexpected resources: {row}")
        found.add(key)
    if found != set(EXPECTED):
        raise AssertionError(f"missing JIT kernels: {sorted(set(EXPECTED) - found)}")
    # The auditor does not read per-thread buffers or SLM; check the raw .ze_info.
    # IGC reports SLM in 1 KiB units: 51,392 B -> 52,224 B for both H32 split twins.
    slm_sizes = {}
    for block in re.split(rb"\n  - name:\s*", padded.read_bytes())[1:]:
        name = block.split(b"\n", 1)[0]
        if not re.search(rb"GroupedMlaDpasKernelILi4ELb0ELb1ELb1ELb[01]EE|W20qPackProbe", name):
            continue
        info = block.split(b"\0", 1)[0]
        if b"execution_env:" not in info:
            continue
        if b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"per-thread buffer in {name!r}")
        slm = re.search(rb"\bslm_size:\s*(\d+)", info)
        if b"GroupedMla" in name and slm:
            slm_sizes[name] = int(slm[1])
    if len(slm_sizes) != 2 or set(slm_sizes.values()) != {(51392 + 1023) // 1024 * 1024}:
        raise AssertionError(f"H32 split SLM differs: {slm_sizes}")
    print(out.stdout.splitlines()[-1], flush=True)
    for row in rows:
        if any(k in row for k in EXPECTED) and "grf=None" not in row:
            print("  " + row, flush=True)
    print(f"JIT .ze_info kernels={len(found)} grf=128 spill=0 private=0 scratch=0 SLM(H32 split, fused == FP32)=52224", flush=True)


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20q-b-") as directory:
        exe = Path(directory) / "w20q_b"
        env = dict(os.environ, TMPDIR=directory)
        if gpu:
            cache = Path(directory) / "cache"
            cmd = [*SYCL, "-DTEST_GPU_MODE"]  # spir64 JIT only: no -fsycl-targets
            env.update(ONEAPI_DEVICE_SELECTOR="level_zero:5", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                       ZES_ENABLE_SYSMAN="1", SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                       SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
            env.pop("ZE_AFFINITY_MASK", None)
        else:
            cmd = ["g++", *COMMON, "-DB70_SHARED_HOST_ONLY"]
        if sanitize:
            cmd += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run(oneapi([*cmd, str(SOURCE), "-o", str(exe)]), cwd=directory, env=env, check=True,
                       timeout=900)
        if sanitize:
            symbols = subprocess.check_output(["nm", str(exe)], text=True)
            if "__asan_init" not in symbols or "__ubsan_handle_" not in symbols:
                raise AssertionError("missing ASan or UBSan instrumentation")
        cursor = journal("-n", "1", "--show-cursor").split("-- cursor: ")[1].strip() if gpu else None
        try:
            result = subprocess.run(oneapi([str(exe)]) if gpu else [str(exe)], cwd=directory, env=env,
                                    text=True, stdout=subprocess.PIPE, timeout=1200 if gpu else 120)
            print(result.stdout, end="", flush=True)
            result.check_returncode()
        finally:
            if gpu:
                faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULT.search(line)]
                print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
                if faults:
                    raise AssertionError("\n".join(faults))
        if gpu:
            audit_jit(cache)
        return result.stdout


class DeepSeek41Wave20QTrackB(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    def test_xe_lpg_syntax(self):
        # Both touched headers under B70_XE_LPG, host-only and with SYCL device code.
        with tempfile.TemporaryDirectory(prefix="dsv41-w20q-lpg-") as directory:
            tu = Path(directory) / "lpg.cpp"
            tu.write_text('#include "dsv41_ep.hpp"\n#include "xe2_dsv41_mla_dpas.hpp"\n'
                          '#include "deepseek41_prefill_fast.hpp"\nint main() { return 0; }\n')
            env = dict(os.environ, TMPDIR=directory)
            subprocess.run(["g++", *COMMON, "-DB70_SHARED_HOST_ONLY", "-DB70_XE_LPG=1", "-fsyntax-only", str(tu)],
                           cwd=directory, env=env, check=True, timeout=300)
            subprocess.run(oneapi([*SYCL, "-DB70_XE_LPG=1", "-fsyntax-only", str(tu)]), cwd=directory, env=env,
                           check=True, timeout=600)
        print("B70_XE_LPG=1 syntax: host-only g++ and icpx -fsycl clean", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 5 JIT gate (use --gpu)")
    def test_gpu(self):
        self.assertTrue(AUDIT.is_file(), f"missing audit_zeinfo.py at {AUDIT}")
        out = build_and_run(gpu=True)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        self.assertIn("pci=0000:e3:00.0", out)
        self.assertEqual(len(re.findall(r"^ABBA MLA M=(64|256|512) ", out, re.M)), 3)
        self.assertEqual(len(re.findall(r"^MLA .* fused hf\+sx 0-ULP$", out, re.M)), 14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
