#!/usr/bin/env python3
"""Wave-20P EP6 host and sanitizer checks. Use --gpu for Card 5 ABBA and JIT gates."""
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
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
FILTER = "Dsv41DownScale|Dsv41EpDirectCombine|Dsv41HalfToFloat"
FAULT = re.compile(r"Fault response|CAT error|engine.*reset|reset.*engine|GT\d*: reset|GPU HANG|"
                   r"devcoredump|device coredump|GPU.*coredump|timed.out.*(?:job|fence)|job.*timed.out", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def audit_jit(cache):
    binary = cache.parent / "card5.bin"
    # The external auditor treats an ELF starting at offset zero as the host executable.
    with binary.open("wb") as dst:
        for path in sorted(cache.rglob("*.bin")):
            data = path.read_bytes()
            if b".ze_info" in data:
                dst.write(bytes(64))
                dst.write(data)
    result = subprocess.run([sys.executable, "-I", AUDIT, binary, FILTER],
                            text=True, stdout=subprocess.PIPE, timeout=120)
    if result.returncode:
        print(result.stdout, flush=True)
        result.check_returncode()
    # The auditor also prints name-only records in kernels_misc_info
    # (grf=None simd=None). Require an actual execution_env for every
    # distinct name and validate every execution record independently.
    names = set(re.findall(rb"\[zebin \d+\] (\S+) \|", result.stdout.encode()))
    checked = set()
    private = {}
    for block in re.split(rb"\n  - name:\s*", binary.read_bytes())[1:]:
        name = block.split(b"\n", 1)[0].strip()
        if not re.search(FILTER.encode(), name):
            continue
        info = block.split(b"\0", 1)[0]
        if b"execution_env:" not in info:
            continue
        simd = b"1" if b"Dsv41DownScale" in name else b"16"
        if (not re.search(rb"\bgrf_count:\s*128\b", info)
                or not re.search(rb"\bsimd_size:\s*" + simd + rb"\b", info)
                or re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info)):
            raise AssertionError(f"Unexpected JIT resources for {name!r}: {info[:700]!r}")
        # IGC labels global private storage separately from spill/fill.
        # Report it explicitly and compare the two DownScale specializations.
        if b"per_thread_memory_buffers:" in info:
            buffers = info.split(b"per_thread_memory_buffers:", 1)[1]
            if (b"Dsv41DownScale" not in name or
                    re.findall(rb"\busage:\s*(\w+)", buffers) != [b"private_space"] or
                    re.findall(rb"- type:\s*(\w+)", buffers) != [b"global"]):
                raise AssertionError(f"Unexpected spill or scratch for {name!r}: {buffers[:400]!r}")
            private[name] = int(re.search(rb"\bsize:\s*(\d+)", buffers)[1])
        checked.add(name)
    if not names or names != checked:
        raise AssertionError(f"JIT and auditor kernel names differ: {sorted(names ^ checked)}")
    for family in (b"Dsv41DownScale", b"Dsv41EpDirectCombineKernel",
                   b"Dsv41EpDirectCombinePtrKernel", b"Dsv41HalfToFloat"):
        if not any(family in name for name in checked):
            raise AssertionError(f"Missing JIT kernel {family!r}")
    print(result.stdout.splitlines()[-1], flush=True)
    pairs = {}
    for name in sorted(checked):
        if b"Dsv41DownScale" not in name or not name.endswith(b"Lb0EEE"):
            continue
        other = name[:-6] + b"Lb1EEE"
        if other not in checked:
            raise AssertionError(f"Missing FP16 specialization for {name!r}")
        pair = (private.get(name, 0), private.get(other, 0))
        pairs.setdefault(pair, []).append(name)
    if not pairs:
        raise AssertionError("No DownScale FP32/FP16 pairs")
    for (fp32, fp16), kernels in pairs.items():
        print(f"DownScale global private_space FP32={fp32} B FP16={fp16} B pairs={len(kernels)}", flush=True)
        if fp32 != fp16:
            for name in kernels:
                print(f"  private_space differs for {name.decode()}", flush=True)
    print(f"JIT .ze_info kernels={len(checked)} grf=128 simd=1/16 spill=0 scratch=0", flush=True)


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *args], text=True)


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20p-") as directory:
        exe = Path(directory) / "w20p_test"
        env = dict(os.environ, TMPDIR=directory, ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0")
        # Allow host-only unittest from a shell without oneAPI initialized.
        prefix = [] if shutil.which("icpx") else [
            "bash", "-c", 'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 && exec "$@"', "w20p"]
        cmd = ["icpx", "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
               "-Wno-unused-parameter", "-Wno-overriding-option", "-fp-model=precise",
               "-ffp-contract=off", *include_flags()]
        if gpu:
            if not AUDIT.is_file():
                raise FileNotFoundError(AUDIT)
            cmd += ["-DTEST_GPU_MODE", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
            cache = Path(directory) / "cache"
            env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1", SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                       SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", B70_DSV41_EP_ASYNC_COMBINE="0",
                       B70_DSV41_EP_DIRECT_COMBINE="1", B70_DSV41_EP_LARGE_DIRECT_COMBINE="1")
            for key in ("B70_DSV41_IQ1_PACKED_LUT", "B70_DSV41_MOE_DPAS_M16"):
                env.pop(key, None)
        else:
            cmd += ["-fsycl-host-only"]
        if sanitize:
            cmd += ["-Wno-option-ignored", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*prefix, *cmd, SOURCE, "-o", exe], cwd=directory, env=env, check=True, timeout=600)
        if sanitize:
            symbols = subprocess.check_output(["nm", exe], text=True)
            if "__asan_init" not in symbols or "__ubsan_handle_" not in symbols:
                raise AssertionError("Missing ASan or UBSan instrumentation")
        if gpu:
            cursor = journal("-n", "1", "--show-cursor").split("-- cursor: ")[1].strip()
        try:
            result = subprocess.run([*prefix, exe, *(["--gpu"] if gpu else [])], cwd=directory,
                                    env=env, text=True, stdout=subprocess.PIPE, timeout=600 if gpu else 60)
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


class DeepSeek41Wave20PTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    @unittest.skipUnless(GPU, "SKIPPED Card 5 JIT gate (use --gpu)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        self.assertGreaterEqual(out.count("ABBA"), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
