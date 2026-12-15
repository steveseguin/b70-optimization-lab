#!/usr/bin/env python3
"""Wave-21B CPU/sanitizer/syntax and physical-Card-5 AOT 0-ULP/ABBA gate."""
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
MODELS = SOURCE.parents[1] / "src/models"
AUDIT = Path("/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/audit_zeinfo.py")
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
COMMON = ["-std=c++20", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
FLAGS = ["-O2", *COMMON]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
LIGHT = "-DB70_DSV41_Q5K_PREFILL_LIGHT"
FILTER = r"EsimdDsv41Q5KPrefillV4DualShexpKernel|RmsNormPackF16SumKernel"
EXPECTED = {
    f"EsimdDsv41Q5KPrefillV4DualShexpKernelILi{mt}ELi2EE" for mt in (4, 8)
} | {"RmsNormPackF16SumKernel"}
FAULT = re.compile(r"Fault response|CAT error|engine reset|GPU HANG|devcoredump|coredump|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def journal(*args):
    return subprocess.check_output(["journalctl", "-k", "--no-pager", *args], text=True, timeout=60)


def build_and_run(*, sanitize=False, gpu=False):
    tmp = os.environ.get("TMPDIR", "/mnt/fast-ai/tmp")
    with tempfile.TemporaryDirectory(prefix="dsv41-w21b-", dir=tmp if Path(tmp).is_dir() else None) as directory:
        exe = Path(directory) / "test"
        env = dict(os.environ, TMPDIR=directory)
        if gpu:
            if env.get("ZE_AFFINITY_MASK", "5") != "5":
                raise ValueError("Wave-21B requires physical Card 5: ZE_AFFINITY_MASK=5")
            env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0")
            compiler = Path(ICPX).resolve().parents[1]
            libs = [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
            if env.get("LD_LIBRARY_PATH"):
                libs.append(env["LD_LIBRARY_PATH"])
            env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
            command = [ICPX, *FLAGS, *SYCL, LIGHT, "-DTEST_GPU_MODE", "-fsycl-targets=spir64_gen",
                       "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
        else:
            command = ["g++", *(["-g", "-O1"] if sanitize else ["-O2"]), *COMMON,
                       "-DB70_SHARED_HOST_ONLY", LIGHT]
        if sanitize:
            command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        subprocess.run([*command, "-ffp-contract=off", str(SOURCE), "-o", str(exe)],
                       env=env, cwd=directory, check=True, timeout=900)
        if gpu:
            cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
            if not cursor:
                raise AssertionError("missing kernel journal cursor")
        try:
            out = subprocess.run([str(exe), *(["--gpu"] if gpu else [])], env=env, cwd=directory,
                                 text=True, stdout=subprocess.PIPE, timeout=1200 if gpu else 60)
            print(out.stdout, end="", flush=True)
        finally:
            if gpu:
                faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULT.search(line)]
                for line in faults:
                    print("FAULT:", line, flush=True)
                print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
                if faults:
                    raise AssertionError("new GPU fault lines in kernel journal")
        out.check_returncode()
        if gpu:
            audit = subprocess.run([sys.executable, "-I", str(AUDIT), str(exe), FILTER], text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            print(audit.stdout, end="", flush=True)
            audit.check_returncode()
            rows = [line for line in audit.stdout.splitlines() if "[zebin " in line]
            execution_rows = [row for row in rows if "grf=None" not in row]
            if len(execution_rows) != 3:
                raise AssertionError(f"expected 3 targeted AOT execution environments, got {len(execution_rows)}")
            for row in execution_rows:
                if "RmsNormPackF16SumKernel" in row:
                    expected = "grf=128 simd=16 spill=0 priv=0 scratch=0"
                else:
                    expected = "grf=128 simd=1 spill=0 priv=0 scratch=0"
                if not row.endswith(expected):
                    raise AssertionError(f"bad execution environment: {row}")
            for name in EXPECTED:
                if not any(name in row for row in execution_rows):
                    raise AssertionError(f"missing AOT kernel {name}")
            print("AOT .ze_info entries=3 bad_spills=0", flush=True)
        return out.stdout


def syntax(*defines):
    subprocess.run([ICPX, *FLAGS, *SYCL, LIGHT, "-fsycl-targets=spir64", "-fsyntax-only",
                    "-Wno-error=unused-parameter", *defines, str(SOURCE)], check=True, timeout=900)


class DeepSeek41Wave21BTests(unittest.TestCase):
    def test_cpu(self):
        self.assertRegex(build_and_run(), r"CPU checks=[1-9]\d* failures=0")

    def test_sanitizers(self):
        self.assertRegex(build_and_run(sanitize=True), r"CPU checks=[1-9]\d* failures=0")

    def test_syntax(self):
        syntax("-DTEST_GPU_MODE")
        print("XE2_SYNTAX_OK", flush=True)
        syntax("-DB70_XE_LPG=1")
        print("XELPG_SYNTAX_OK", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED GPU (use --gpu; physical Card 5 only)")
    def test_gpu(self):
        out = build_and_run(gpu=True)
        self.assertRegex(out, r"GPU checks=[1-9]\d* failures=0")
        match = re.search(r"0-ULP memcmp==0: (\d+)/(\d+)", out)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), match.group(2))
        self.assertGreaterEqual(int(match.group(2)), 100)
        self.assertEqual(len(re.findall(r"^DUAL_ABBA .* exact=yes$", out, re.M)), 8)
        self.assertEqual(len(re.findall(r"^FUSED_ABBA .* exact=yes$", out, re.M)), 8)
        self.assertIn("CANDIDATES=2", out)
        self.assertNotIn("exact=no", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
