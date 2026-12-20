#!/usr/bin/env python3
"""Wave-24G Track B Card-5 native BF16 dense parity, ABBA and AOT spill gate."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402
from arcane_zeinfo import scan  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
ROOT = ARCANE.parent
WORK = Path(os.environ.get("W24G_WORK", "/tmp/w24g_bf16_test"))
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO = Path("/mnt/fast-ai/neo-26.44/root")
GPU = "--gpu" in sys.argv
CPU = "--cpu" in sys.argv or not GPU
for flag in ("--gpu", "--cpu"):
    while flag in sys.argv:
        sys.argv.remove(flag)
if sys.argv[1:]:
    raise SystemExit("usage: test_dsv41_w24g_bf16_dense_gpu.py [--cpu|--gpu]")

WARN = ["-Wall", "-Wextra", "-Werror", "-Wno-overriding-option", "-Wno-unused-command-line-argument"]
FLAGS = ["-std=c++20", "-O2", *WARN, *include_flags(), f"-I{ARCANE / 'src/models'}"]
SYCL = ["-fsycl", "-fp-model=precise", "-ffp-contract=off", "-foffload-fp32-prec-div",
        "-foffload-fp32-prec-sqrt", "-fsycl-device-code-split=per_source"]
AOT = ["-fsycl-targets=intel_gpu_bmg_g31"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
                    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout", re.I)
NEW_KERNELS = ("LosslessWoaKernel", "SplitActivationKernel", "GemmKernel", "DualQkvKernel", "StridedWoaKernel")


def run(cmd, env=None, timeout=900, log=None):
    proc = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(proc.stdout, end="", flush=True)
    if log is not None:
        with log.open("a") as f:
            f.write(proc.stdout)
    proc.check_returncode()
    return proc.stdout


def compiler_env():
    env = {k: v for k, v in os.environ.items() if k != "ONEAPI_DEVICE_SELECTOR" and k != "ZE_AFFINITY_MASK"}
    env["TMPDIR"] = str(WORK)
    return env


def gpu_env():
    env = compiler_env()
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"),
            str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(LD_LIBRARY_PATH=os.pathsep.join(libs), ONEAPI_DEVICE_SELECTOR="level_zero:5",
               ZES_ENABLE_SYSMAN="1", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               SYCL_UR_USE_LEVEL_ZERO_V2="1", UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", B70_VERIFY_CHUNK="8", B70_ESIMD_DECODE="1", B70_XMX_PREFILL="1")
    return env


def journal(*args):
    p = subprocess.run(["journalctl", "-k", "--no-pager", *args], text=True, capture_output=True, timeout=60)
    if p.returncode:
        raise AssertionError(p.stderr)
    return p.stdout


def audit(binary):
    text = run([sys.executable, "-B", ARCANE / "tests/arcane_zeinfo.py", binary])
    report = json.loads(text[text.index("{"):text.rindex("}") + 1])
    blob = binary.read_bytes()
    found = {name: 0 for name in NEW_KERNELS}
    bad = []
    for block in re.split(rb"\n  - name:\s*", blob)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace")
        key = next((k for k in NEW_KERNELS if k in name), None)
        if not key or "dsv41_bf16_dense" not in name or b"\n    execution_env:" not in block:
            continue
        info = block.split(b"\0", 1)[0]
        found[key] += 1
        const_simd = 1 if key == "LosslessWoaKernel" else 16
        if not re.search(rb"\bgrf_count:\s*128\b", info) or \
                not re.search(rb"\bsimd_size:\s*" + str(const_simd).encode() + rb"\b", info):
            bad.append((name, f"grf128/simd{const_simd}"))
        if re.search(rb"\b(?:spill|private|scratch)(?:_mem(?:ory)?)?_size:\s*[1-9]", info) or \
                b"per_thread_memory_buffers:" in info:
            bad.append((name, "spill/private/scratch/ptmb"))
    missing = [k for k, n in found.items() if not n]
    if missing or bad:
        raise AssertionError(f"new-kernel zeinfo failure missing={missing} bad={bad}")
    new_spills = [r for r in report["spill_kernels"]
                  if "dsv41_bf16_dense" in r["name"] and any(k in r["name"] for k in NEW_KERNELS)]
    if new_spills:
        raise AssertionError(f"new-kernel spills: {new_spills}")
    print(f"W24G_ZEINFO_PASS new_entries={sum(found.values())} kinds={found} grf=128 "
          f"simd=1(ESIMD)/16(SYCL) spill=0 private=0 scratch=0 ptmb=0; whole_binary_images={report['images']} "
          f"kernels={report['kernels']} spills={report['spills']}", flush=True)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    env = compiler_env()
    if CPU:
        host = WORK / "host_guard"
        run(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host], env=env)
        out = run([host], env=env)
        if "CPU_W24G_BF16_GUARD_PASS" not in out:
            raise AssertionError("host guard marker missing")
        print("W24G_CPU_PASS", flush=True)
        return

    exe = WORK / "test_dsv41_w24g_bf16_dense_gpu"
    log = WORK / "gpu.log"
    log.write_text("")
    run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-ldl", "-o", exe], env=env, timeout=1200, log=log)
    audit(exe)
    cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("expected one kernel journal cursor")
    try:
        out = run([exe, "--gpu"], env=gpu_env(), timeout=1200, log=log)
    finally:
        faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
        print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        with log.open("a") as f:
            f.write(f"NEW_GPU_FAULTS={len(faults)}\n")
        if faults:
            raise AssertionError(f"GPU faults: {faults}")
    for marker in ("LOSSLESS_PASS widths=12", "DPAS_POLICY_PASS", "GPU_W24G_BF16_PASS"):
        if marker not in out:
            raise AssertionError(f"missing marker {marker}")
    rows = re.findall(r"^ABBA op=(\S+) M=(\d+) base_us=([\d.]+) candidate_us=([\d.]+) speedup=([\d.]+)x$", out, re.M)
    if len(rows) != 59:
        raise AssertionError(f"expected 59 ABBA rows, got {len(rows)}")
    (WORK / "abba.json").write_text(json.dumps([
        dict(op=op, M=int(m), base_us=float(a), candidate_us=float(b), speedup=float(r))
        for op, m, a, b, r in rows], indent=2) + "\n")
    print(f"W24G_GPU_PASS abba_rows={len(rows)} log={log}", flush=True)


if __name__ == "__main__":
    main()
