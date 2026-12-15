#!/usr/bin/env python3
"""Wave-20N Track A: DeepSeek-V4.1 hyper-connection fast paths.

CPU (always): validators under -O2 and ASan/UBSan (-g -O1), and -fsyntax-only
for Xe2 (intel_gpu_bmg_g31) and Xe-LPG (intel_gpu_lnl_m -DB70_XE_LPG=1).
GPU (only with ONEAPI_DEVICE_SELECTOR=level_zero:4): memcmp == 0 of every fast
path against the Wave-20M reference kernels, a Card-4 ABBA, and a .ze_info
audit of every dsv41_hc kernel (grf=128 simd=16 spill=0 priv=0 scratch=0).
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
M_PARITY = (1, 2, 4, 5, 6, 8, 15, 16, 17, 25, 27, 64, 256, 512)
M_ABBA = (1, 6, 64, 256, 512)
PARITY_RE = re.compile(r"^PARITY M=(\d+) .* memcmp=0$", re.M)
ABBA_RE = re.compile(r"^ABBA (\S+)\s+M=(\d+)\s+([\d.]+) ->\s+([\d.]+) us", re.M)
SKIP_RE = re.compile(r"^ABBA (\S+)\s+M=(\d+)\s+SKIPPED", re.M)
AUDIT_RE = re.compile(r"\] (\S*dsv41_hc\S*) \| grf=(\S+) simd=(\S+) spill=(\d+) priv=(\d+) scratch=(\d+)")


def run(cmd, env, cwd):
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, timeout=1200)
    print(result.stdout, end="", flush=True)
    result.check_returncode()
    return result.stdout


def build_and_run(*, sanitize=False, gpu=False):
    with tempfile.TemporaryDirectory(prefix="dsv41-w20n-hc-", dir=os.environ.get("TMPDIR")) as directory:
        exe = Path(directory) / "w20n_hc"
        env = dict(os.environ, TMPDIR=directory)
        cmd = [ICPX, *COMMON]
        cache = Path(directory) / "cache"
        if gpu:
            cmd += GPU_FLAGS
            env.update(ONEAPI_DEVICE_SELECTOR=CARD, SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache))
            for key in ("B70_W20N_SWEEP", "B70_W20N_NO_BENCH", "B70_W20N_COLLAPSE_PROBE"):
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
        out = run([str(exe)], env, directory)
        if gpu:
            out += audit(cache, directory)
        return out


def audit(cache, directory):
    bins = sorted(cache.rglob("*.bin"))
    if not bins:
        raise AssertionError("no JIT cache binaries to audit")
    binary = Path(directory) / "card4.bin"
    binary.write_bytes(b"".join(p.read_bytes() for p in bins))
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
        if grf != "None":  # Second YAML section repeats names without exec env.
            resources.setdefault(name, set()).add((grf, simd))
    expected = ("ProjectTile", "CollapseNormCached", "PostCombineVec", "Project", "Sinkhorn",
                "CollapseNorm", "PostCombine")
    for part in expected:
        if not any(part in name for name in resources):
            raise AssertionError(f"no audited kernel matching {part}")
    bad = {n: r for n, r in resources.items() if r != {("128", "16")}}
    if bad:
        raise AssertionError(f"unexpected GRF/SIMD: {bad}")
    summary = f"AUDIT dsv41_hc kernels={len(resources)} grf=128 simd=16 spill=0 priv=0 scratch=0 bad_spills=0"
    print(summary, flush=True)
    return "\n" + result.stdout + summary + "\n"


class DeepSeek41Wave20NHcTests(unittest.TestCase):
    def check_cpu(self, out):
        self.assertRegex(out, r"CPU checks=\d+ failures=0")
        self.assertIn("ALL PASS", out)

    def test_cpu(self):
        self.check_cpu(build_and_run())

    def test_sanitizers(self):
        self.check_cpu(build_and_run(sanitize=True))

    def syntax(self, *flags):
        with tempfile.TemporaryDirectory(prefix="dsv41-w20n-hc-syntax-", dir=os.environ.get("TMPDIR")) as d:
            tu = Path(d) / "tu.cpp"
            tu.write_text('#include "xe2_dsv41_hc.hpp"\n'
                          "template struct b70::dsv41_hc::detail::ProjectTile<4, 6, false, 4>;\n"
                          "template struct b70::dsv41_hc::detail::CollapseNormCached<true>;\n"
                          "template struct b70::dsv41_hc::detail::PostCombineVec<4>;\n"
                          "int main() { return 0; }\n")
            subprocess.run([ICPX, *COMMON, "-O2", *flags, "-fsyntax-only", str(tu)], cwd=d,
                           env=dict(os.environ, TMPDIR=d), check=True, timeout=300)

    def test_syntax_xe2(self):
        self.syntax("-fsycl-targets=intel_gpu_bmg_g31")

    def test_syntax_xe_lpg(self):
        self.syntax("-fsycl-targets=intel_gpu_lnl_m", "-DB70_XE_LPG=1")

    @unittest.skipUnless(os.environ.get("ONEAPI_DEVICE_SELECTOR") == CARD,
                         "SKIPPED GPU (requires ONEAPI_DEVICE_SELECTOR=level_zero:4)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertIn("NEGATIVE GPU launcher checks failures=0", out)
        self.assertEqual(sorted(int(m) for m in PARITY_RE.findall(out)), sorted(M_PARITY))
        self.assertIn("PARITY unaligned post_combine fallback memcmp=0", out)
        timed = {(name, int(m)): (float(a), float(b)) for name, m, a, b in ABBA_RE.findall(out)}
        skipped = {(name, int(m)) for name, m in SKIP_RE.findall(out)}
        for name in ("mix_sinkhorn", "collapse_rmsnorm", "collapse_and_rmsnorm", "post_combine"):
            for m in M_ABBA:
                if (name, m) in skipped:
                    self.assertEqual(name, "post_combine")
                    continue
                ua, ub = timed[(name, m)]
                self.assertLess(ub, ua, f"ABBA {name} M={m}")
        self.assertIn(("post_combine", 64), timed)
        self.assertIn("GPU failures=0", out)
        if "SKIPPED .ze_info audit" not in out:
            self.assertIn("bad_spills=0", out)


if __name__ == "__main__":
    unittest.main()
