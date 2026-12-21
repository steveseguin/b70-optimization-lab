#!/usr/bin/env python3
"""Wave-24O (#543): host, syntax, .ze_info, and Card-5 GPU gate for 16-row Muse Glimmer DFlash-2."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402
from arcane_zeinfo import kernels, sections  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
ROOT = ARCANE.parent
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO = Path("/mnt/fast-ai/neo-26.44/root")
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
FLAGS = ["-O2", "-pthread", "-std=c++20", "-Wall", "-Wextra", "-Wno-overriding-option",
         "-Wno-unused-command-line-argument", *include_flags(), f"-I{ARCANE / 'src/models'}", f"-I{ARCANE / 'src'}"]
SYCL = ["-fsycl", "-fsycl-targets=spir64_gen", "-Xs", "-device bmg", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
                    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout", re.I)
NEW_KERNELS = (
    "DpasProject2M",
    "DpasProject4_2M",
    "DpasGateUpSwiglu2M",
    "DpasGateUpPartials2M",
    "MuseGqaTreeSplitKPartKernel",
    "MuseGqaTreeShortKernel",
    "CompactMuseKvPathKernel",
    "CompactTappedPathKernel",
)


def run(cmd, env=None, timeout=240, capture=False):
    proc = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    if not capture:
        print(proc.stdout, end="", flush=True)
    if proc.returncode != 0:
        if capture:
            print(proc.stdout, file=sys.stderr)
        proc.check_returncode()
    return proc.stdout


def compile_sycl(*args, timeout=240):
    setup = f"source {SETVARS} --force >/dev/null 2>&1 && " if SETVARS.exists() else ""
    return run(["bash", "-c", setup + 'exec "$@"', "compile", ICPX, *FLAGS, *args], timeout=timeout)


def no_engine_processes():
    for name in ("b70_engine", "arcane"):
        proc = subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode == 0:
            raise AssertionError(f"{name} running; standalone Card-5 gate refused")
        if proc.returncode != 1:
            raise AssertionError(f"pgrep failed for {name}")


def gpu_env():
    env = os.environ.copy()
    if SETVARS.exists():
        paths = subprocess.check_output(
            ["bash", "-c", 'source "$1" --force >/dev/null 2>&1 && printf %s "$LD_LIBRARY_PATH"',
             "oneapi", str(SETVARS)], text=True, timeout=60)
        env["LD_LIBRARY_PATH"] = paths
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(LD_LIBRARY_PATH=os.pathsep.join(libs), ZES_ENABLE_SYSMAN="1",
               ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", SYCL_UR_USE_LEVEL_ZERO_V2="1",
               UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               ZE_AFFINITY_MASK="5", B70_PROF="0")
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def audit_binary(binary: Path):
    counts = {k: 0 for k in NEW_KERNELS}
    bad = []
    for section in sections(binary.read_bytes()):
        blocks = re.split(rb"(?m)^  - name:[ \t]*", section.split(b"kernels_misc_info:")[0])[1:]
        for block, row in zip(blocks, kernels(section), strict=True):
            name = row["name"]
            matched = [k for k in NEW_KERNELS if k in name]
            if not matched:
                continue
            for k in matched:
                counts[k] += 1
            if (not re.search(rb"\bgrf_count:\s*128\b", block)
                    or any(v for k, v in row.items() if k != "name")):
                bad.append(row)
    missing = [k for k, c in counts.items() if c == 0]
    if bad or missing:
        raise AssertionError(f"W24O .ze_info FAIL missing={missing} counts={counts} bad={bad}")
    print(f"W24O_ZEINFO_PASS entries={sum(counts.values())} {counts} GRF128 spill=0 priv=0 scr=0 ptmb=0", flush=True)


def journal_cursor():
    out = run(["journalctl", "-k", "--no-pager", "-n", "1", "--show-cursor"], capture=True, timeout=30)
    for line in out.splitlines():
        if line.startswith("-- cursor: "):
            return line.split("-- cursor: ", 1)[1].strip()
    return None


class HostTests(unittest.TestCase):
    def test_host_asan(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "w24o_host"
            env = dict(os.environ, UBSAN_OPTIONS="halt_on_error=1",
                       ASAN_OPTIONS="detect_leaks=0:halt_on_error=1")
            for extra in ([], ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-no-pie"]):
                run(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", *extra, SOURCE, "-o", exe], timeout=60)
                out = run([exe], env=env, timeout=30)
                self.assertIn("MUSE_W24O_HOST_PASS", out)

    def test_syntax_bmg_and_xelpg(self):
        if not Path(ICPX).exists():
            self.skipTest("oneAPI unavailable")
        for target, define in (("intel_gpu_bmg_g31", ["-DB70_HAS_FP8_E5M2=1"]),
                               ("intel_gpu_mtl_u", ["-DB70_XE_LPG=1", "-Wno-error=unused-function"])):
            compile_sycl("-fsycl", f"-fsycl-targets={target}", *define, "-Wno-error=unused-parameter",
                         "-fsyntax-only", ARCANE / "src/models/muse_tu.cpp", timeout=180)
            compile_sycl("-fsycl", f"-fsycl-targets={target}", *define, "-Wno-error=unused-parameter",
                         "-Wno-error=unused-function", "-fsyntax-only", ARCANE / "tools/b70_engine.cpp", timeout=180)
        print("W24O_SYNTAX_BMG_AND_XELPG_OK", flush=True)


def gpu_main():
    no_engine_processes()
    cursor = journal_cursor()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "w24o_gpu"
        compile_sycl(*SYCL, "-DB70_HAS_FP8_E5M2=1", SOURCE, "-ldl", "-o", exe, timeout=240)
        audit_binary(exe)
        out = run([exe, "--gpu"], env=gpu_env(), timeout=180)
        if "MUSE_W24O_GPU_PASS" not in out:
            raise AssertionError("MUSE_W24O_GPU_PASS missing")
    if cursor:
        logs = run(["journalctl", "-k", "--no-pager", "--after-cursor", cursor], capture=True, timeout=30)
        faults = [ln for ln in logs.splitlines() if FAULTS.search(ln)]
        if faults:
            raise AssertionError(f"GPU faults detected: {faults[:5]}")
    print("W24O_GPU_FAULTS=0", flush=True)


if __name__ == "__main__":
    if "--gpu" in sys.argv[1:]:
        gpu_main()
    else:
        unittest.main()
