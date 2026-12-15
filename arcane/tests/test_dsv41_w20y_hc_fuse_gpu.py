#!/usr/bin/env python3
"""Wave-20Y Track B: exact HC post-combine + collapse-RMSNorm fusion.

CPU/ASan cover all fused argument checks. --gpu selects physical Card 5 and
adds 0-ULP out-of-place/in-place parity, B1 profiles, ABBA, the mix_sinkhorn
probe, JIT .ze_info, and both mla_moe_tu.cpp syntax targets.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
HEADER = SOURCE.parents[1] / "include/kernels/norm_hc/xe2_dsv41_hc.hpp"
MLA_TU = SOURCE.parents[1] / "src/models/mla_moe_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
CARD = "level_zero:5"
COMMON = ["-fsycl", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
          "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off", *include_flags()]
GPU_FLAGS = ["-O2", "-DTEST_GPU_MODE", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
M_ROWS = (1, 2, 5, 6, 16, 64, 128, 256, 512)
FAULT = re.compile(r"Fault response|CAT error|engine reset|GPU HANG|devcoredump|coredump|timed out job|job timeout", re.I)
B1_RE = re.compile(r"^B1 M=(\d+)\s+sequential_us=\s*([\d.]+) mix_sinkhorn_us=\s*([\d.]+)$", re.M)
PARITY_RE = re.compile(r"^PARITY M=(\d+) .* exact=(\d+) memcmp=0$", re.M)
ABBA_RE = re.compile(r"^ABBA fused M=(\d+)\s+sequential_us=\s*([\d.]+) candidate_us=\s*([\d.]+) speedup=([\d.]+)x memcmp=0$", re.M)
MIX_RE = re.compile(r"^MIX_FUSE M=(\d+)\s+speedup=([\d.]+)x promote=(\d) memcmp=0$", re.M)


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *args], text=True, timeout=30)


def run(cmd, env, cwd):
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, timeout=1200)
    print(result.stdout, end="", flush=True)
    result.check_returncode()
    return result.stdout


def compiler_env(env):
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    return env


def audit_jit(cache):
    entries = 0
    fused = 0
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
            fused += int(b"PostCombineCollapseRmsNorm" in name)
            if not re.search(rb"\bgrf_count:\s*128\b", info):
                raise AssertionError(f"GRF is not 128 in {name!r}")
            if (re.search(rb"\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]", info)
                    or b"per_thread_memory_buffers:" in info):
                raise AssertionError(f"spill/private/scratch usage in {name!r}")
    if entries < 7 or fused != 1:
        raise AssertionError(f"unexpected JIT .ze_info entries={entries} fused={fused}")
    summary = f"JIT_ZEINFO entries={entries} fused={fused} grf=128 spill=0 priv=0 scratch=0 bad_spills=0"
    print(summary, flush=True)
    return summary


def build_and_run(*, sanitize=False, gpu=False):
    prefix = "dsv41-w20y-hc-"
    with tempfile.TemporaryDirectory(prefix=prefix, dir=os.environ.get("TMPDIR")) as directory:
        exe = Path(directory) / "w20y_hc"
        cache = Path(directory) / "cache"
        env = compiler_env(dict(os.environ, TMPDIR=directory))
        cmd = [ICPX, *COMMON]
        if gpu:
            cmd += GPU_FLAGS
            env.update(ONEAPI_DEVICE_SELECTOR=CARD, SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                       SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0")
        else:
            cmd += ["-fsycl-host-only"]
            env.pop("ONEAPI_DEVICE_SELECTOR", None)
            if sanitize:
                cmd += ["-g", "-O1", "-Wno-option-ignored", "-fsanitize=address,undefined",
                        "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
            else:
                cmd += ["-O2"]
        subprocess.run([*cmd, str(SOURCE), "-o", str(exe)], cwd=directory, env=env, check=True, timeout=600)
        if sanitize:
            symbols = subprocess.check_output(["nm", str(exe)], text=True, timeout=60)
            if "__asan_init" not in symbols or "__ubsan_handle_" not in symbols:
                raise AssertionError("host binary lacks ASan or UBSan instrumentation")
        if not gpu:
            return run([str(exe)], env, directory)
        cursor = journal("-n", "0", "--show-cursor").partition("-- cursor: ")[2].strip()
        if not cursor:
            raise AssertionError("missing kernel journal cursor")
        try:
            out = run([str(exe)], env, directory)
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULT.search(line)]
            for line in faults:
                print("FAULT:", line, flush=True)
            print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError("new GPU fault lines")
        return out + "\n" + audit_jit(cache) + "\nTOTAL_NEW_GPU_FAULTS=0\n"


def syntax(target, define=None):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20y-syntax-", dir=os.environ.get("TMPDIR")) as directory:
        cmd = [ICPX, *COMMON, "-O2", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
               f"-I{MLA_TU.parent}", f"-fsycl-targets={target}", "-fsyntax-only"]
        if define:
            cmd.append(define)
        cmd.append(str(MLA_TU))
        subprocess.run(cmd, cwd=directory, env=compiler_env(dict(os.environ, TMPDIR=directory)),
                       check=True, timeout=300)


class DeepSeek41Wave20YHcFuseTests(unittest.TestCase):
    def check_cpu(self, out):
        self.assertRegex(out, r"CPU checks=\d+ failures=0")
        self.assertIn("ALL PASS", out)

    def test_cpu(self):
        self.check_cpu(build_and_run())

    def test_sanitizers(self):
        self.check_cpu(build_and_run(sanitize=True))

    def test_syntax_xe2(self):
        syntax("intel_gpu_bmg_g31")
        print("XE2_SYNTAX_OK source=mla_moe_tu.cpp", flush=True)

    def test_syntax_xe_lpg(self):
        syntax("intel_gpu_lnl_m", "-DB70_XE_LPG=1")
        print("XELPG_SYNTAX_OK source=mla_moe_tu.cpp define=B70_XE_LPG=1", flush=True)

    @unittest.skipUnless(os.environ.get("ONEAPI_DEVICE_SELECTOR") == CARD,
                         "SKIPPED GPU (requires ONEAPI_DEVICE_SELECTOR=level_zero:5 or --gpu)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertIn("NEGATIVE GPU launcher checks failures=0", out)
        self.assertEqual([int(m) for m, _, _ in B1_RE.findall(out)], list(M_ROWS))
        parity = [(int(m), int(n)) for m, n in PARITY_RE.findall(out)]
        self.assertEqual(parity, [(m, 8) for m in M_ROWS])
        rows = [(int(m), float(seq), float(fused), float(speedup))
                for m, seq, fused, speedup in ABBA_RE.findall(out)]
        self.assertEqual([m for m, _, _, _ in rows], list(M_ROWS))
        for m, seq, fused, speedup in rows:
            if m < 256:
                self.assertLessEqual(fused, seq * 1.02, f"hybrid ABBA match M={m}")
            else:
                self.assertLess(fused, seq, f"fused ABBA M={m}")
                self.assertGreater(speedup, 1.0, f"fused ABBA M={m}")
        mix = [(int(m), float(speedup), int(promote)) for m, speedup, promote in MIX_RE.findall(out)]
        self.assertEqual([m for m, _, _ in mix], [1, 2, 5, 6])
        for m, speedup, promote in mix:
            self.assertEqual(promote, int(speedup >= 1.15), f"mix threshold M={m}")
        self.assertIn("GPU_BITEXACT_MEMCMP=84 FAILURES=0", out)
        self.assertIn("GPU failures=0", out)
        self.assertIn("bad_spills=0", out)
        self.assertIn("TOTAL_NEW_GPU_FAULTS=0", out)


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        os.environ["ONEAPI_DEVICE_SELECTOR"] = CARD
        sys.argv.remove("--gpu")
    unittest.main()
