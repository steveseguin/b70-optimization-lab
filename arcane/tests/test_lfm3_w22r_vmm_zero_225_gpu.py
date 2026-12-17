#!/usr/bin/env python3
"""Wave-22R Track B / Issue #225: offline and Card-5 LFM3 VMM skip-clear gate."""
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
MODELS = Path(__file__).resolve().parents[1] / "src/models"
LFM3_TU = MODELS / "lfm3_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO_ROOT = Path("/mnt/fast-ai/neo-26.44")
NEO = NEO_ROOT / "root"
SCRATCH = (Path("/mnt/fast-ai/tmp/w22r_b") if os.access("/mnt/fast-ai/tmp", os.W_OK)
           else Path(tempfile.gettempdir()) / "w22r_b")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
        "-fsycl-device-code-split=per_source"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
for flag in ("--gpu", "--check"):
    if flag in sys.argv:
        sys.argv.remove(flag)
START = time.monotonic()
DEADLINE = START + 19 * 60


def remaining():
    left = DEADLINE - time.monotonic()
    if left <= 0:
        raise AssertionError("W22R 19-minute wall-time budget exhausted")
    return left


def run(cmd, env=None, cwd=None, timeout=600):
    timeout = min(timeout, max(1, remaining()))
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    env.pop("B70_LFM3_SKIP_NEW_KV_CLEAR", None)
    env.pop("B70_LFM3_VMM_POISON_NEW", None)
    libs = [str(NEO / "usr/local/lib"), str(NEO / "usr/lib/x86_64-linux-gnu")]
    compiler = Path(ICPX).resolve().parents[1]
    libs += [str(compiler / "lib"), str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    if (NEO_ROOT / "bin/ocloc").is_file():
        env["PATH"] = str(NEO_ROOT / "bin") + os.pathsep + env.get("PATH", "")
    return env


def card_env(directory):
    env = scratch_env(directory)
    env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0",
               ZE_ENABLE_PCI_ID_DEVICE_ORDER="1", ZES_ENABLE_SYSMAN="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               SYCL_CACHE_PERSISTENT="0", B70_PROF="0")
    return env


def journal(*args):
    out = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True,
                         text=True, timeout=min(60, max(1, remaining())))
    if out.returncode:
        raise AssertionError(f"cannot read kernel journal: {out.stderr.strip()} rc={out.returncode}")
    return out.stdout


def journal_cursor():
    cursor = journal("-n", "1", "--show-cursor").partition("-- cursor: ")[2].strip()
    if not cursor:
        raise AssertionError("missing kernel journal cursor")
    return cursor


def audit_aot(exe):
    data = Path(exe).read_bytes()
    wanted = ("PoisonNewKernel", "10vmm_detail5ClearE", "RowProbe")
    found = {name: 0 for name in wanted}
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        match = next((key for key in wanted if key in name), None)
        if not match:
            continue
        info = block.split(b"\0", 1)[0].split(b"\n  - name:", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        grf = re.search(rb"\bgrf_count:\s*(\d+)", info)
        simd = re.search(rb"\bsimd_size:\s*(\d+)", info)
        sizes = [(k.decode(), int(v)) for k, v in
                 re.findall(rb"\b((?:spill|private|scratch)\w*?_size):\s*(\d+)", info)]
        bad = [f"{k}={v}" for k, v in sizes if v]
        if not grf or int(grf.group(1)) != 128 or not simd or int(simd.group(1)) != 16:
            raise AssertionError(f"bad grf/simd for {name}")
        if bad or b"per_thread_memory_buffers:" in info:
            raise AssertionError(f"spill/private/scratch/PTMB for {name}: {bad}")
        found[match] += 1
        print(f"ZEINFO kernel={name[:120]} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0", flush=True)
    missing = [name for name, count in found.items() if not count]
    if missing:
        raise AssertionError(f"missing .ze_info entries: {missing}; counts={found}")
    print(f"ZEINFO_PASS entries={sum(found.values())} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0", flush=True)


def offline(root):
    env = scratch_env(root)
    jobs = [
        ("bmg-g31-lfm3-tu", [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", LFM3_TU]),
        ("xe-lpg-lfm3-tu", [ICPX, *FLAGS, "-Wno-unused-parameter", *SYCL,
                            "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only", LFM3_TU]),
        ("bmg-g31-standalone", [ICPX, *FLAGS, *SYCL, *AOT, "-DB70_VMM_TEST_FAILURES=1",
                                "-fsyntax-only", SOURCE]),
    ]
    for name, cmd in jobs:
        print(f"OFFLINE_COMPILE {name} split=per_source", flush=True)
        run(cmd, env=env, cwd=root, timeout=900)
    host = root / "w22r_host"
    san = root / "w22r_san"
    common = ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1"]
    run([*common, SOURCE, "-o", host], env=env, cwd=root, timeout=180)
    run([*common, "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
         "-fno-omit-frame-pointer", SOURCE, "-o", san], env=env, cwd=root, timeout=180)
    for exe in (host, san):
        out = run([exe], env=dict(env, ASAN_OPTIONS="detect_leaks=1:abort_on_error=1"), cwd=root, timeout=120)
        if "failures=0" not in out or "rollback=PASS retry=PASS" not in out:
            raise AssertionError("host environment/delta/rollback checks failed")
    print(f"W22R_OFFLINE_PASS bmg-g31 xe-lpg host-only ASan-UBSan wall={time.monotonic() - START:.1f}s", flush=True)


def parse_bench(out, q8, rows, zero):
    match = re.search(rf"^BENCH kv={q8} rows={rows} zero_new={zero} p50_ms=([\d.]+) p95_ms=([\d.]+) "
                      rf"mapped_bytes=(\d+) physical_bytes=(\d+) physical_creates=(\d+) samples=7 recycled=1$", out, re.M)
    if not match:
        raise AssertionError(f"incomplete BENCH output for {q8} rows={rows} zero={zero}")
    p50, p95 = float(match.group(1)), float(match.group(2))
    mapped, physical, creates = (int(match.group(i)) for i in (3, 4, 5))
    row_bytes = 1024 if q8 == "q8_0" else 2048
    expected = ((rows * row_bytes + (2 << 20) - 1) // (2 << 20)) * (2 << 20) * 22
    if mapped != expected or physical != expected:
        raise AssertionError(f"mapped/physical mismatch: {mapped}/{physical}, expected {expected}")
    if p50 <= 0 or p95 < p50:
        raise AssertionError("invalid clear+map percentiles")
    return p50, p95, mapped, physical, creates


def gpu(root):
    if os.environ.get("ZE_AFFINITY_MASK") != "5":
        raise AssertionError("--gpu requires ZE_AFFINITY_MASK=5 in the invoking environment")
    if not NEO.is_dir():
        raise AssertionError(f"missing NEO 26.44 at {NEO}")
    exe = root / "w22r_vmm_zero"
    print("GPU_COMPILE bmg-g31 split=per_source NEO=26.44", flush=True)
    run([ICPX, *FLAGS, *SYCL, *AOT, "-DB70_VMM_TEST_FAILURES=1", SOURCE,
         "-Wl,--wrap=dlsym", "-ldl", "-o", exe], env=scratch_env(root), cwd=root, timeout=900)
    audit_aot(exe)
    cursor = journal_cursor()
    try:
        out = run([exe, "--gpu-suite"], env=card_env(root), cwd=root, timeout=720)
        if "pci=0000:e3:00.0" not in out or "PARTIAL_PLANE" not in out or "W22R_GPU_PASS" not in out:
            raise AssertionError("incomplete Card-5 parity/partial-plane output")
        parity = re.findall(r"^PARITY .*$", out, re.M)
        if len(parity) != 8 or any("memcmp=0 max_ulp=0" not in row or "negative=PASS" not in row for row in parity):
            raise AssertionError(f"expected eight 0-ULP suites with negative controls, got {len(parity)}")
        for q8 in ("fp16", "q8_0"):
            for rows in (1, 8192, 32768):
                arms = []
                for skip in ("0", "1", "1", "0"):
                    env = card_env(root)
                    env["B70_LFM3_SKIP_NEW_KV_CLEAR"] = skip
                    out = run([exe, "--bench", q8, str(rows)], env=env, cwd=root, timeout=180)
                    if "pci=0000:e3:00.0" not in out:
                        raise AssertionError("ABBA process did not select Card 5")
                    arms.append(parse_bench(out, q8, rows, 1 if skip == "0" else 0))
                a1, b1, b2, a2 = arms
                speedup = ((a1[0] + a2[0]) / 2) / ((b1[0] + b2[0]) / 2)
                print(f"ABBA kv={q8} rows={rows} baseline_p50_ms={(a1[0] + a2[0]) / 2:.6f} "
                      f"skip_p50_ms={(b1[0] + b2[0]) / 2:.6f} speedup={speedup:.4f}x "
                      f"A_p95={a1[1]:.6f},{a2[1]:.6f} B_p95={b1[1]:.6f},{b2[1]:.6f} "
                      f"mapped_bytes={a1[2]} physical_bytes={a1[3]} fresh_processes=4", flush=True)
    finally:
        faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
        print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        if faults:
            print("\n".join(faults), flush=True)
        if faults:
            raise AssertionError("new GPU fault signatures")
    print(f"W22R_GPU_ALL_PASS parity_suites=8 ulp=0 negative_controls=8 partial_plane=PASS "
          f"ABBA_cells=6 fresh_processes=24 wall={time.monotonic() - START:.1f}s", flush=True)


def main():
    if len(sys.argv) != 1:
        raise SystemExit("usage: test_lfm3_w22r_vmm_zero_225_gpu.py [--check|--gpu]")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="w22r-b-", dir=SCRATCH) as tmp:
        root = Path(tmp)
        if GPU:
            gpu(root)
        else:
            offline(root)


if __name__ == "__main__":
    main()
