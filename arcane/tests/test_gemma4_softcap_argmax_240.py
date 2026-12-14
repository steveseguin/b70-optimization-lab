#!/usr/bin/env python3
"""Issue #240: CPU, ASan/UBSan, and optional Card-5 GPU 0-ULP parity gate for gemma4_softcap_argmax.hpp."""
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
DEVICE = os.environ.get("B70_TEST_SYCL_DEVICE")


def read_elf_ze_info(path: Path) -> str:
    b = path.read_bytes()
    if b[:4] != b"\x7fELF":
        return ""
    shoff = struct.unpack_from("<Q", b, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    hdr = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    so = hdr[shstrndx][4]
    for h in hdr:
        name = b[so + h[0] : b.index(b"\0", so + h[0])].decode(errors="replace")
        if name == ".ze_info":
            return b[h[4] : h[4] + h[5]].decode(errors="replace")
    return ""


def audit_ze_info_kernels(directory: str) -> None:
    extract = "/opt/intel/oneapi/compiler/latest/bin/compiler/clang-offload-extract"
    if not Path(extract).exists():
        raise AssertionError("clang-offload-extract missing")
    subprocess.run([extract, f"--output={directory}/fatbin", f"{directory}/softcap240"],
                   check=True, stdout=subprocess.DEVNULL, timeout=60)
    found = set()
    for fb in sorted(Path(directory).glob("fatbin*")):
        zi = read_elf_ze_info(fb)
        if not zi:
            continue
        for blk in re.split(r"\n  - name:\s*", zi)[1:]:
            kname = blk.split("\n", 1)[0].strip()
            if "Gemma4SoftcapArgmax" not in kname or "execution_env:" not in blk:
                continue
            found.add(kname)
            if "per_thread_memory_buffers" in blk or re.search(r"\b(?:spill|private)_size:\s*[1-9]\d*", blk):
                raise AssertionError(f"Nonzero spill/private/scratch in {kname}:\n{blk}")
            grf = re.search(r"grf_count:\s*(\d+)", blk)
            simd = re.search(r"simd_size:\s*(\d+)", blk)
            if not grf or int(grf.group(1)) != 128 or not simd or int(simd.group(1)) != 16:
                raise AssertionError(f"Unexpected GRF/SIMD in {kname}: {blk}")
    if not (any("Gemma4SoftcapArgmaxPartKernel" in k for k in found)
            and any("Gemma4SoftcapArgmaxFoldKernel" in k for k in found)):
        raise AssertionError(f"Missing fused kernels in .ze_info: {found}")


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="gemma4-softcap-240-") as directory:
        exe = Path(directory) / "softcap240"
        env = dict(os.environ, TMPDIR=directory)
        command = ["icpx" if gpu else "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
        if gpu:
            command += ["-fsycl", "-Wno-overriding-option", "-fp-model=precise",
                        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
                        "-fsycl-targets=intel_gpu_bmg_g31"]
            selected = env.get("ONEAPI_DEVICE_SELECTOR", "")
            if DEVICE != "level_zero:gpu" or not re.fullmatch(r"level_zero:\d+", selected):
                env["ONEAPI_DEVICE_SELECTOR"] = DEVICE
        else:
            command += ["-DB70_SHARED_HOST_ONLY", "-ffp-contract=off"]
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-fno-omit-frame-pointer"]
        subprocess.run([*command, str(SOURCE), "-o", str(exe)], cwd=directory, env=env,
                       check=True, timeout=300)
        if gpu:
            audit_ze_info_kernels(directory)
        args = ["--gpu"] if gpu else []
        result = subprocess.run([str(exe), *args], cwd=directory, env=env,
                                text=True, stdout=subprocess.PIPE, timeout=300)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        return result.stdout


class Gemma4SoftcapArgmax240Tests(unittest.TestCase):
    def test_cpu(self):
        out = build_and_run()
        self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        out = build_and_run(sanitize=True)
        self.assertRegex(out, r"CPU checks=[1-9]\d* failures=0")

    @unittest.skipUnless(DEVICE, "SKIPPED GPU (set B70_TEST_SYCL_DEVICE to opt in)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
