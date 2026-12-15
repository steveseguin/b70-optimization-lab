#!/usr/bin/env python3
"""Wave-20R Track B (Z140) gates: CPU + ASan/UBSan, B70_XE_LPG=1 and mla_moe_tu syntax, and with --gpu the Card 5 JIT 0-ULP parity/ABBA run, .ze_info audit and fault scan."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = SOURCE.parents[1] / "src/models"
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
EXPECTED_KERNELS = (
    b"EsimdDsv41Q5KPrefillV3KernelILi4ELi2ELi4ELb0ELb0EE",
    b"EsimdDsv41Q5KPrefillV3KernelILi4ELi2ELi6ELb0ELb0EE",
    b"EsimdDsv41Q5KPrefillV3KernelILi8ELi2ELi4ELb0ELb0EE",
    b"EsimdDsv41Q5KPrefillV3KernelILi4ELi2ELi4ELb1ELb1EE",
)
FAULT_RE = re.compile(r"Fault response|CAT error|engine reset|GPU HANG|devcoredump|coredump", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def audit_jit(cache, directory):
    """Scan persistent SYCL JIT .bin zebins for expected Wave-20R kernels and run audit_zeinfo.py."""
    if not AUDIT.is_file():
        raise AssertionError(f"Missing audit_zeinfo.py at {AUDIT}")
    found = set()
    bins = []
    for path in cache.rglob("*.bin"):
        data = path.read_bytes()
        if b".ze_info" not in data:
            continue
        for block in re.split(rb"\n  - name:\s*", data)[1:]:
            name = block.split(b"\n", 1)[0].strip()
            kernel = next((tag for tag in EXPECTED_KERNELS if tag in name), None)
            if kernel is None:
                continue
            info = block.split(b"\x00", 1)[0]
            if b"execution_env:" not in info:
                continue
            if (not re.search(rb"\bgrf_count:\s*128\b", info)
                    or re.search(rb"\b(?:spill|private|scratch)_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"Unexpected GRF, spill, private or scratch in {name!r}")
            found.add(kernel)
            bins.append(path)
    missing = [k.decode("ascii") for k in EXPECTED_KERNELS if k not in found]
    if missing:
        raise AssertionError(f"Missing JIT .ze_info kernels: {missing}")
    print(f"JIT .ze_info entries={len(found)} grf=128 spill=0 private=0 scratch=0", flush=True)
    for i, path in enumerate(sorted(set(bins))):
        padded = Path(directory) / f"zebin{i}.bin"
        padded.write_bytes(b"\0" * 64 + path.read_bytes())
        out = subprocess.run([sys.executable, "-I", str(AUDIT), str(padded), "Dsv41Q5K|PackF16Sum"],
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        print(out.stdout, end="", flush=True)
        if out.returncode != 0 or "bad_spills=0" not in out.stdout:
            raise AssertionError("audit_zeinfo.py failed")
        if re.search(r"\b(?:spill|private|scratch)\w*[=:]\s*[1-9]", out.stdout):
            raise AssertionError("non-zero spill/private/scratch in audit")


def kernel_faults(since):
    out = subprocess.run(["journalctl", "-k", "--no-pager", "-o", "short-iso", "--since", since],
                         text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
    return [line for line in out.stdout.splitlines() if FAULT_RE.search(line)]


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20r-", dir=os.environ.get("TMPDIR", "/mnt/fast-ai/tmp")
                                     if Path(os.environ.get("TMPDIR", "/mnt/fast-ai/tmp")).is_dir() else None) as directory:
        exe = Path(directory) / "w20r_test"
        env = dict(os.environ, TMPDIR=directory)
        command = ["icpx" if gpu else "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                   *include_flags(), f"-I{MODELS}"]
        cache = Path(directory) / "sycl-cache"
        if gpu:
            # Card 5 only (PCI 0000:e3:00.0): the driver exposes just card 5, which SYCL sees as level_zero:0.
            if env.get("ZE_AFFINITY_MASK", "5") != "5" or env.get("ONEAPI_DEVICE_SELECTOR",
                                                                     "level_zero:0") not in ("level_zero:0", "level_zero:5"):
                raise ValueError("Wave-20R Track B gate requires ZE_AFFINITY_MASK=5")
            command += ["-DTEST_GPU_MODE", "-fsycl", "-Wno-overriding-option",
                        "-fp-model=precise", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
            env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0", SYCL_CACHE_PERSISTENT="1",
                       SYCL_CACHE_DIR=str(cache), SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        else:
            command.append("-DB70_SHARED_HOST_ONLY")
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*command, "-ffp-contract=off", str(SOURCE), "-o", str(exe)], cwd=directory,
                       env=env, check=True, timeout=900)
        since = subprocess.run(["date", "+%Y-%m-%d %H:%M:%S"], text=True, stdout=subprocess.PIPE).stdout.strip()
        result = subprocess.run([str(exe), *(["--gpu"] if gpu else [])], cwd=directory, env=env,
                                text=True, stdout=subprocess.PIPE, timeout=1200 if gpu else 60)
        print(result.stdout, end="", flush=True)
        if gpu:
            faults = kernel_faults(since)
            for line in faults:
                print("FAULT:", line)
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError("new GPU fault lines in the kernel journal")
        result.check_returncode()
        if gpu:
            audit_jit(cache, directory)
        return result.stdout


def syntax(source, *defines):
    """icpx -fsycl -fsyntax-only with build.sh include paths."""
    subprocess.run(["icpx", "-std=c++20", "-O2", "-fsycl", "-fsyntax-only", "-Wall", "-Wextra",
                    "-Wno-overriding-option", *defines, *include_flags(), f"-I{MODELS}", str(source)],
                   check=True, timeout=900)


class DeepSeek41Wave20RTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    def test_syntax_xe2_and_lpg(self):
        syntax(SOURCE, "-DTEST_GPU_MODE")
        # Xe-LPG compiles the DPAS kernels out; the header and its LPG fallbacks must still parse.
        syntax(SOURCE, "-DB70_XE_LPG=1")

    def test_syntax_mla_moe_tu(self):
        tu = MODELS / "mla_moe_tu.cpp"
        syntax(tu)
        syntax(tu, "-DB70_XE_LPG=1")

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu; Card 5 via ZE_AFFINITY_MASK=5)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        rows = re.search(r"0-ULP parity memcmp==0: (\d+)/(\d+)", out)
        if rows is None:
            self.fail("missing parity summary")
        self.assertEqual(rows.group(1), rows.group(2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
