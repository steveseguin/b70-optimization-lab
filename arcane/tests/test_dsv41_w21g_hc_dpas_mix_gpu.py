#!/usr/bin/env python3
"""Wave-21G Track A: single-pass Balanced DeepSeek-V4.1 HC mix (opt-in, not bit-exact).

CPU (always): plan checks under -O2 and ASan/UBSan (-g -O1), and -fsyntax-only
for Xe2 (intel_gpu_bmg_g31, -Werror) and Xe-LPG (intel_gpu_lnl_m -DB70_XE_LPG=1).
GPU (--gpu, Card 4 only): cos >= 0.99999 and max_abs <= 1e-3 on pre/post/comb at
M in {32, 64, 255, 256, 257, 512} on two datasets against the Wave-20M reference
and FP64, bit-exact default/fallback paths, a Card-4 ABBA (M=512 >= 1.60x), a
.ze_info audit (grf=128 simd=16 spill=0 priv=0 scratch=0) and a kernel-journal
fault count (TOTAL_NEW_GPU_FAULTS=0).
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
AUDIT = Path(os.environ.get("B70_ZEINFO_AUDIT",
    "/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")).resolve()
CARD = "level_zero:4"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
COMMON = ["-fsycl", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
          "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off", *include_flags()]
GPU_FLAGS = ["-O2", "-DTEST_GPU_MODE", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULT_RE = re.compile(r"Fault response|CAT error|engine reset|coredump|GPU HANG|job timed out", re.I)
ACC_RE = re.compile(r"^ACCURACY (\w+)\s+vs_ref max_abs=(\S+) min_cos=(\S+) min_row_cos=(\S+) \| "
                    r"vs_f64 max_abs=(\S+) min_cos=(\S+)", re.M)
ABBA_RE = re.compile(r"^ABBA mix_sinkhorn M=(\d+)\s+([\d.]+) ->\s+([\d.]+) us ([\d.]+)x (\S+)", re.M)
AUDIT_RE = re.compile(r"\] (\S*dsv41_hc\S*) \| grf=(\S+) simd=(\S+) spill=(\d+) priv=(\d+) scratch=(\d+)")
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env, cwd):
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, timeout=1200)
    print(result.stdout, end="", flush=True)
    result.check_returncode()
    return result.stdout


def kernel_journal(*args):
    result = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                            capture_output=True, text=True, timeout=120)
    if result.returncode or result.stderr.strip():
        raise AssertionError(f"cannot verify kernel journal: {result.stderr.strip()} rc={result.returncode}")
    return result.stdout


def kernel_cursor():
    cursors = re.findall(r"^-- cursor: (\S+)$", kernel_journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("expected one kernel journal cursor before GPU work")
    return cursors[0]


def check_new_gpu_faults(cursor):
    faults = [line for line in kernel_journal("--after-cursor", cursor).splitlines() if FAULT_RE.search(line)]
    print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
    if faults:
        raise AssertionError("new GPU faults:\n" + "\n".join(faults))


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w21g-hc-", dir=os.environ.get("TMPDIR")) as directory:
        exe = Path(directory) / "w21g_hc"
        env = dict(os.environ, TMPDIR=directory)
        cmd = [ICPX, *COMMON]
        cache = Path(directory) / "cache"
        if gpu:
            cmd += GPU_FLAGS
            env.update(ONEAPI_DEVICE_SELECTOR=CARD, SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache))
            for key in ("B70_W21G_SWEEP", "B70_W21G_NO_BENCH"):
                env.pop(key, None)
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
        cursor = kernel_cursor()
        try:
            out = run([str(exe)], env, directory)
            out += audit(cache, directory)
        finally:
            check_new_gpu_faults(cursor)
        return out


def audit(cache, directory):
    bins = sorted(cache.rglob("*.bin"))
    if not bins:
        raise AssertionError("no JIT cache binaries to audit")
    binary = Path(directory) / "card4.bin"
    binary.write_bytes(bytes(64) + b"".join(p.read_bytes() for p in bins))
    if not AUDIT.is_file():
        print(f"SKIPPED .ze_info audit (missing {AUDIT}; set B70_ZEINFO_AUDIT)", flush=True)
        return "\nSKIPPED .ze_info audit\n"
    result = subprocess.run([sys.executable, str(AUDIT), str(binary), "dsv41_hc"], text=True,
                            stdout=subprocess.PIPE, timeout=120)
    lines = result.stdout.splitlines()
    print(result.stdout if result.returncode else lines[-1], flush=True)
    result.check_returncode()
    resources = {}
    for match in AUDIT_RE.finditer(result.stdout):
        name, grf, simd, spill, priv, scratch = match.groups()
        if int(spill) or int(priv) or int(scratch):
            raise AssertionError(f"{name}: spill={spill} priv={priv} scratch={scratch}")
        if grf != "None":
            resources.setdefault(name, set()).add((grf, simd))
    for part in ("MixSinglePass", "ProjectTile", "Project", "Sinkhorn"):
        if not any(part in name for name in resources):
            raise AssertionError(f"no audited kernel matching {part}")
    bad = {n: r for n, r in resources.items() if r != {("128", "16")}}
    if bad:
        raise AssertionError(f"unexpected GRF/SIMD: {bad}")
    summary = f"AUDIT dsv41_hc kernels={len(resources)} grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0"
    print(summary, flush=True)
    return "\n" + result.stdout + summary + "\n"


class DeepSeek41Wave21GHcMixTests(unittest.TestCase):
    def check_cpu(self, out):
        self.assertRegex(out, r"CPU checks=\d+ failures=0")
        self.assertIn("ALL PASS", out)

    def test_cpu(self):
        self.check_cpu(build_and_run())

    def test_sanitizers(self):
        self.check_cpu(build_and_run(sanitize=True))

    def syntax(self, *flags):
        with tempfile.TemporaryDirectory(prefix="dsv41-w21g-hc-syntax-", dir=os.environ.get("TMPDIR")) as d:
            tu = Path(d) / "tu.cpp"
            tu.write_text('#include "xe2_dsv41_hc.hpp"\n'
                          "template struct b70::dsv41_hc::detail::MixSinglePass<16>;\n"
                          "template struct b70::dsv41_hc::detail::MixSinglePass<32>;\n"
                          "template struct b70::dsv41_hc::detail::MixSinglePass<64>;\n"
                          "template struct b70::dsv41_hc::detail::ProjectTile<4, 6, false, 4>;\n"
                          "int main() { return 0; }\n")
            subprocess.run([ICPX, *COMMON, "-O2", *flags, "-fsyntax-only", str(tu)], cwd=d,
                           env=dict(os.environ, TMPDIR=d), check=True, timeout=300)

    def test_syntax_xe2(self):
        self.syntax("-fsycl-targets=intel_gpu_bmg_g31")

    def test_syntax_xe_lpg(self):
        self.syntax("-fsycl-targets=intel_gpu_lnl_m", "-DB70_XE_LPG=1")

    @unittest.skipUnless(GPU and os.environ.get("ONEAPI_DEVICE_SELECTOR") == CARD,
                         "SKIPPED GPU (requires --gpu and ONEAPI_DEVICE_SELECTOR=level_zero:4)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        accuracy = {name: tuple(map(float, rest)) for name, *rest in ACC_RE.findall(out)}
        self.assertEqual(sorted(accuracy), ["comb", "post", "pre"])
        for name, (abs_ref, cos_ref, row_cos, abs64, cos64) in accuracy.items():
            self.assertLessEqual(abs_ref, 1e-3, name)
            self.assertLessEqual(abs64, 1e-3, name)
            self.assertGreaterEqual(min(cos_ref, row_cos, cos64), 0.99999, name)
        timed = {int(m): (float(a), float(b), float(x), mode) for m, a, b, x, mode in ABBA_RE.findall(out)}
        self.assertEqual(sorted(timed), [6, 32, 64, 256, 512])
        self.assertEqual(timed[6][3], "fallback(incumbent)")
        self.assertGreaterEqual(timed[512][2], 1.60)
        self.assertIn("FALLBACK unaligned x_streams memcmp=0", out)
        self.assertIn("GPU failures=0", out)
        if "SKIPPED .ze_info audit" not in out:
            self.assertIn("bad_spills=0", out)


if __name__ == "__main__":
    unittest.main()
