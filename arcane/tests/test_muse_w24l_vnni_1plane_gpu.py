#!/usr/bin/env python3
"""Wave-24L host/syntax gate; --aot audits BMG .ze_info; --gpu runs Card-5 numerics and ABBA."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402
from arcane_zeinfo import kernels, sections  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
ROOT = ARCANE.parent
WORK = Path(os.environ.get("W24L_WORK", "/tmp/w24l_vnni_v3"))
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO = Path("/mnt/fast-ai/neo-26.44/root")
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
FLAGS = ["-O2", "-pthread", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-overriding-option",
         "-Wno-unused-command-line-argument", *include_flags(), f"-I{ARCANE / 'src/models'}"]
SYCL = ["-fsycl", "-fsycl-targets=spir64_gen", "-Xs", "-device bmg", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
                    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout", re.I)


def run(cmd, env=None, timeout=300, log=None):
    proc = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(proc.stdout, end="", flush=True)
    if log:
        with log.open("a") as f:
            f.write(proc.stdout)
    proc.check_returncode()
    return proc.stdout


def compile_sycl(*args, timeout=900):
    setup = f"source {SETVARS} --force >/dev/null 2>&1 && " if SETVARS.exists() else ""
    run(["bash", "-c", setup + 'exec "$@"', "compile", ICPX, *FLAGS, *args], timeout=timeout)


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


def host():
    exe = WORK / "host_gate"
    run(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", exe])
    out = run([exe])
    if "HOST_W24L_VNNI_PASS" not in out:
        raise AssertionError("host marker missing")
    sanitized = WORK / "host_sanitized"
    run(["g++", *FLAGS, "-O1", "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
         "-no-pie", SOURCE, "-o", sanitized])
    # LeakSanitizer cannot enumerate threads under ptrace in the sandbox.
    san_env = os.environ.copy()
    san_env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
    if "HOST_W24L_VNNI_PASS" not in run([sanitized], env=san_env):
        raise AssertionError("sanitizer host marker missing")
    print("W24L_ASAN_UBSAN_PASS", flush=True)
    # The streaming override is cached, so each setting needs a fresh process.
    for flag, expected in ((None, (0, 1)), ("auto", (0, 1)), ("1", (1, 1)),
                           ("true", (1, 1)), ("on", (1, 1)), ("0", (0, 0)),
                           ("false", (0, 0)), ("off", (0, 0))):
        env = os.environ.copy()
        env.pop("B70_MUSE_VNNI_LSC_STREAM", None)
        if flag is not None:
            env["B70_MUSE_VNNI_LSC_STREAM"] = flag
        policy = run([exe, "--stream-policy"], env=env)
        if policy.strip() != "STREAM_POLICY wq=%d head=%d" % expected:
            raise AssertionError(f"unexpected streaming policy for {flag!r}")
    print("W24L_STREAM_POLICY_PASS", flush=True)
    if Path(ICPX).exists():
        for target, define in (("intel_gpu_bmg_g31", None), ("intel_gpu_mtl_u", "-DB70_XE_LPG=1")):
            extra = [define] if define else []
            compile_sycl("-fsycl", f"-fsycl-targets={target}", *extra, "-fsyntax-only", SOURCE)
            print(f"W24L_SYNTAX_PASS standalone {target}", flush=True)
            compile_sycl("-fsycl", f"-fsycl-targets={target}", *extra, "-Wno-error=unused-parameter", "-fsyntax-only",
                         ARCANE / "src/models/muse_tu.cpp", timeout=1200)
            print(f"W24L_SYNTAX_PASS muse_tu {target}", flush=True)
    else:
        print("W24L_SYNTAX_SKIP icpx unavailable", flush=True)


def audit(binary):
    # Match Project4 before Project so an absent fused kernel fails the audit.
    slm = ("PrefillTiledSlm", "PrefillTiled4Slm")
    wide = ("PrefillTiledWide", "PrefillTiled4Wide")
    esimd = ("DpasProject4", "DpasProject", "DpasGateUpSwiglu", "DpasGateUpPartials",
             *slm, *wide)
    found = dict.fromkeys((*esimd, "PackPrefillInput", "SplitActivation", "SimtProject4",
                           "SimtProject", "SimtGateUp", "Combine4", "CombineGate", "Combine"), 0)
    bad = []
    checked = 0
    slm_counts = {}
    variants = set()
    for section in sections(binary.read_bytes()):
        # Keep the GRF and SIMD checks scoped to the same entry as the byte counters.
        body = re.search(rb"(?ms)^kernels:[ \t]*\n(.*?)(?=^\S|\Z)", section)
        if not body:
            raise AssertionError("missing .ze_info kernels")
        records = re.split(rb"(?m)^  - name:[ \t]*", body[1])[1:]
        for entry, record in zip(kernels(section), records, strict=True):
            name = entry["name"]
            if "q4k_muse_vnni" not in name:
                continue
            key = next((k for k in found if k in name), None)
            if key:
                found[key] += 1
            else:
                bad.append((name, "unknown kernel family"))
            checked += 1
            variants.add(name)
            info = record.partition(b"\n")[2]
            if not re.search(rb"\bgrf_count:\s*128\b", info):
                bad.append((name, "grf128"))
            if any(entry[field] for field in ("spill_bytes", "spill_fill_bytes", "private_bytes",
                                              "scratch_bytes", "thread_buffer")):
                bad.append(entry)
            if b"per_thread_memory_buffers:" in info:
                bad.append((name, "PTMB"))
            size = re.search(rb"\bslm_size:\s*(\d+)", info)
            size = int(size[1]) if size else 0
            slm_counts[size] = slm_counts.get(size, 0) + 1
            if size != (8192 if key in slm else 0) or (
                key not in slm and re.search(rb"\baddrmode:\s*slm\b", info)
            ):
                bad.append((name, "unexpected SLM", size))
            if key in (*wide, "SimtProject", "SimtProject4", "SimtGateUp"):
                if re.search(rb"\bbarrier_count:\s*[1-9]", info):
                    bad.append((name, "unexpected barrier"))
            simd = b"1" if key in esimd else b"16"
            if not re.search(rb"\bsimd_size:\s*" + simd + rb"\b", info):
                bad.append((name, "SIMD width"))
    minimum = {"Combine4": 3, "CombineGate": 3, "Combine": 3}
    missing = [k for k, v in found.items() if v < minimum.get(k, 1)]
    # Match the template arguments too. Duplicates cannot replace a missing plane.
    def require(kind, *args):
        suffix = kind + "I" + "".join(f"L{t}{v}E" for t, v in args) + "E"
        if not any(suffix in name for name in variants):
            missing.append(suffix)

    for planes in (1, 2):
        plane = ("i", planes)
        for kind in ("PackPrefillInput", "SplitActivation"):
            require(kind, plane)
        for kind in slm:
            for mt in (1, 2):
                require(kind, plane, ("i", mt))
        for kind in wide:
            require(kind, plane)
        for stream in (0, 1):
            require("DpasGateUpSwiglu", plane, ("b", stream))
            for ks in (1, 2, 4, 8):
                for kind in ("DpasProject", "DpasProject4", "DpasGateUpPartials"):
                    if kind != "DpasGateUpPartials" or ks > 1:
                        require(kind, plane, ("i", ks), ("b", stream))
    for m in range(1, 9):
        for r in (1, 2, 4):
            for kind in ("SimtProject", "SimtProject4"):
                require(kind, ("i", m), ("i", r), ("i", 8))
            require("SimtGateUp", ("i", m), ("i", 8), ("i", r))
    for ks in (2, 4, 8):
        for kind in ("Combine4", "CombineGate", "Combine"):
            require(kind, ("i", ks))
    if missing or bad:
        raise AssertionError(f"W24L ze_info missing={missing} bad={bad}")
    print(f"W24L_ZEINFO_PASS checked={checked} kinds={found} grf=128 spill_bytes=0 private_bytes=0 "
          f"scratch_bytes=0 spill_fill_bytes=0 thread_buffer=0 ptmb=0 slm_bytes={slm_counts} binary={binary}", flush=True)


def journal(*args):
    proc = subprocess.run(["journalctl", "-k", "--no-pager", *args], text=True,
                          capture_output=True, timeout=60)
    proc.check_returncode()
    return proc.stdout


def gpu(binary):
    no_engine_processes()
    cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("kernel journal cursor missing")
    log = WORK / "gpu.log"
    log.write_text("")
    try:
        numerics = run([binary, "--gpu"], env=gpu_env(), timeout=900, log=log)
        if not all(marker in numerics for marker in
                   ("SIMT_EXACT_PASS", "PREFILL_NUMERICS_PASS", "GPU_W24L_VNNI_NUMERICS_PASS")):
            raise AssertionError("GPU numerics marker missing")
        no_engine_processes()
        bench = run([binary, "--gpu", "--bench"], env=gpu_env(), timeout=1800, log=log)
        if "BENCH_W24L_VNNI_PASS" not in bench:
            raise AssertionError("benchmark marker missing")
        shapes = ("wq_tp1", "wk_tp1", "ff_tp1", "wo_tp1", "down_tp1", "wq_tp4", "ff_tp4", "head_tp4")
        expected = {(op, m, kind) for op in ("wq_tp1", "ff_tp1", "wo_tp1", "down_tp1", "head_tp4")
                    for kind in ("project", "gate_up") for m in (1, 4, 8)}
        expected.update((op, m, "project4") for op in ("qkvg_tp1", "qkvg_tp4") for m in (1, 4, 8))
        rows = re.findall(r"^SIMT_ABBA op=(\S+) M=(\d+) (.*)$", bench, re.M)
        counts = {"SIMT_ABBA": len(rows)}
        below = []
        for op, m, timings in rows:
            fields = dict(item.split("=", 1) for item in timings.split())
            key = (op, int(m), fields["kind"])
            expected.remove(key)
            metrics = ["raw_us", "vnni_us", "raw_GBs", "vnni_GBs", "speedup", "r1_us", "r2_us"]
            if int(m) != 8:
                metrics.append("r4_us")
            if not all(0 < float(fields[field]) < float("inf") for field in metrics):
                raise AssertionError(f"invalid SIMT_ABBA {key}")
            if float(fields["speedup"]) < .97:
                below.append(key)
        if expected:
            raise AssertionError(f"missing SIMT_ABBA {sorted(expected)}")
        print(f"SIMT_TARGET threshold=0.97 below={below}", flush=True)
        prefill_sizes = (32, 128, 256)
        for kind, ops, sizes in (("ABBA", shapes, (1, 4, 8)),
                                 ("PREFILL", shapes, prefill_sizes),
                                 ("PACK", shapes, prefill_sizes),
                                 ("PREFILL4", ("qkvg_tp1", "qkvg_tp4"), prefill_sizes),
                                 ("GATE_UP", ("ff_tp1", "ff_tp4"), (8,))):
            rows = re.findall(rf"^{kind} op=(\S+) M=(\d+) (.*)$", bench, re.M)
            counts[kind] = len(rows)
            seen = set()
            for op, m, timings in rows:
                fields = dict(item.split("=", 1) for item in timings.split())
                variants = ["raw_", "two_", "one_", "stream_"] if kind == "ABBA" else [""]
                if kind == "ABBA" and m == "8":
                    variants.append("bf16x2_")
                for variant in variants:
                    for unit in ("us", "GBs"):
                        if not 0 < float(fields[variant + unit]) < float("inf"):
                            raise AssertionError(f"invalid {kind} {op} M={m} {variant}{unit}")
                seen.add((op, int(m), int(fields.get("planes", "0"))))
            planes = (0,) if kind == "ABBA" else (1, 2)
            missing = {(op, m, p) for op in ops for m in sizes for p in planes} - seen
            if missing:
                raise AssertionError(f"missing {kind} rows {sorted(missing)}")
    finally:
        faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        with log.open("a") as f:
            f.write(f"TOTAL_NEW_GPU_FAULTS={len(faults)}\n")
        if faults:
            raise AssertionError(f"GPU faults {faults}")
    print(f"W24L_GPU_PASS rows={counts} log={log}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aot", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if not args.gpu:
        host()
    if args.aot or args.gpu:
        binary = WORK / SOURCE.stem
        compile_sycl(*SYCL, SOURCE, "-ldl", "-o", binary, timeout=1800)
        audit(binary)
        if args.gpu:
            gpu(binary)
