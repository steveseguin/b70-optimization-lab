#!/usr/bin/env python3
"""Wave-24H Muse bf16x2 K-split host contracts and optional Card-5 GPU gate."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402
from arcane_zeinfo import scan  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ARCANE = SOURCE.parents[1]
ROOT = ARCANE.parent
WORK = Path(os.environ.get("W24H_WORK", "/tmp/w24h_ksplit"))
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
NEO = Path("/mnt/fast-ai/neo-26.44/root")
WARN = ["-Wall", "-Wextra", "-Werror", "-Wno-overriding-option", "-Wno-unused-command-line-argument"]
FLAGS = ["-O2", "-std=c++20", *WARN, *include_flags()]
SYCL = ["-fsycl", "-fsycl-targets=spir64_gen", "-Xs", "-device bmg", "-fp-model=precise",
        "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
                    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout", re.I)
NEW_KERNELS = ("Project4Ksplit", "ProjectKsplit", "GateUpKsplit", "CombineProject4",
               "CombineProject", "CombineGateUpSwiglu")


def run(cmd, env=None, timeout=120, log=None):
    proc = subprocess.run([str(x) for x in cmd], cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(proc.stdout, end="", flush=True)
    if log is not None:
        with log.open("a") as stream:
            stream.write(proc.stdout)
    proc.check_returncode()
    return proc.stdout


def no_engine_processes():
    for name in ("b70_engine", "arcane"):
        proc = subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode == 0:
            raise AssertionError(f"{name} is running; Card-5 standalone gate refused")
        if proc.returncode != 1:
            raise AssertionError(f"pgrep failed for {name}: {proc.returncode}")


def gpu_env():
    env = os.environ.copy()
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


def journal(*args):
    proc = subprocess.run(["journalctl", "-k", "--no-pager", *args], text=True,
                          capture_output=True, timeout=60)
    if proc.returncode:
        raise AssertionError(proc.stderr)
    return proc.stdout


def audit(binary):
    text = run([sys.executable, "-B", ARCANE / "tests/arcane_zeinfo.py", binary])
    report = json.loads(text[text.index("{"):text.rindex("}") + 1])
    found = {name: 0 for name in NEW_KERNELS}
    bad = []
    for block in re.split(rb"\n  - name:\s*", binary.read_bytes())[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace")
        key = next((k for k in NEW_KERNELS if k in name), None)
        if not key or "q4k_muse_bf16x2" not in name or b"\n    execution_env:" not in block:
            continue
        info = block.split(b"\0", 1)[0]
        found[key] += 1
        if not re.search(rb"\bgrf_count:\s*128\b", info) or not re.search(rb"\bsimd_size:\s*16\b", info):
            bad.append((name, "grf128/simd16"))
        if re.search(rb"\b(?:spill|private|scratch)(?:_mem(?:ory)?)?_size:\s*[1-9]", info) or \
                b"per_thread_memory_buffers:" in info:
            bad.append((name, "spill/private/scratch/ptmb"))
    missing = [key for key, count in found.items() if not count]
    if missing or bad:
        raise AssertionError(f"new-kernel zeinfo failure missing={missing} bad={bad}")
    new_spills = [row for row in report["spill_kernels"]
                  if "q4k_muse_bf16x2" in row["name"] and any(k in row["name"] for k in NEW_KERNELS)]
    if new_spills:
        raise AssertionError(f"new-kernel spills: {new_spills}")
    print(f"SPILLED {len(new_spills)}")
    print(f"W24H_ZEINFO_PASS new_entries={sum(found.values())} kinds={found} grf=128 simd=16 "
          f"spill=0 private=0 scratch=0 ptmb=0 whole_binary_kernels={report['kernels']}", flush=True)


def gpu_main():
    no_engine_processes()
    WORK.mkdir(parents=True, exist_ok=True)
    exe = WORK / "test_muse_w24h_bf16x2_ksplit_gpu"
    log = WORK / "gpu.log"
    log.write_text("")
    run([ICPX, *FLAGS, *SYCL, SOURCE, "-ldl", "-o", exe], timeout=1200, log=log)
    audit(exe)
    cursors = re.findall(r"^-- cursor: (\S+)$", journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("expected one kernel journal cursor")
    try:
        no_engine_processes()
        numerics = run(["timeout", "600", exe, "--gpu"], env=gpu_env(), timeout=660, log=log)
        if "GPU_W24H_KSPLIT_NUMERICS_PASS" not in numerics or "KSPLIT_TOGGLE_PASS" not in numerics or \
                "KSPLIT_GUARDS_PASS" not in numerics:
            raise AssertionError("numerics/toggle/guard marker missing")
        if not re.search(r"^FAIL count=0$", numerics, re.M):
            raise AssertionError("numerical failure count is nonzero or missing")
        no_engine_processes()
        bench = run(["timeout", "1800", exe, "--gpu", "--bench"], env=gpu_env(), timeout=1860, log=log)
    finally:
        faults = [line for line in journal("--after-cursor", cursors[0]).splitlines() if FAULTS.search(line)]
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        with log.open("a") as stream:
            stream.write(f"TOTAL_NEW_GPU_FAULTS={len(faults)}\n")
        if faults:
            raise AssertionError(f"GPU faults: {faults}")
    rows = re.findall(r"^ABBA op=(\S+) M=(\d+) N=(\d+) K=(\d+) KS=(\d+) "
                      r"uniform_us=([\d.]+) ksplit_us=([\d.]+) speedup=([\d.]+)$", bench, re.M)
    if len(rows) != 309 or f"BENCH_W24H_KSPLIT_PASS cells={len(rows)}" not in bench:
        raise AssertionError(f"expected 309 ABBA cells, got {len(rows)}")
    parsed = [dict(op=op, m=int(m), n=int(n), k=int(k), ks=int(ks), uniform_us=float(base),
                   ksplit_us=float(candidate), speedup=float(speedup))
              for op, m, n, k, ks, base, candidate, speedup in rows]
    (WORK / "abba.json").write_text(json.dumps(parsed, indent=2) + "\n")
    best = {}
    for row in parsed:
        key = (row["op"], row["m"], row["n"], row["k"])
        if key not in best or row["ksplit_us"] < best[key]["ksplit_us"]:
            best[key] = row
    summary = []
    for key, row in best.items():
        summary.append(dict(op=key[0], m=key[1], n=key[2], k=key[3], best_ks=row["ks"],
                            uniform_us=row["uniform_us"], ksplit_us=row["ksplit_us"],
                            speedup=row["speedup"], enabled=row["speedup"] >= 1.10))
    (WORK / "best.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"W24H_GPU_PASS parity_max_abs={re.search(r'^MAX_ABS (\S+)$', numerics, re.M).group(1)} "
          f"abba_cells={len(rows)} best_rows={len(best)} log={log}", flush=True)


class HostTests(unittest.TestCase):
    def test_host_selectors_and_capacity(self):
        WORK.mkdir(parents=True, exist_ok=True)
        binary = WORK / "host_guard"
        run(["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", binary])
        output = run([binary])
        self.assertIn("HOST_W24H_KSPLIT_PASS", output)

    def test_model_wiring_and_lossless_boundary(self):
        graph = (ARCANE / "src/models/muse_glimmer_graph.hpp").read_text()
        dflash = (ARCANE / "src/models/muse_glimmer_dflash.hpp").read_text()
        self.assertIn("float* partials = nullptr;", dflash)
        self.assertIn("q4k_muse_bf16x2::kMaxPartialsFloats * sizeof(float)", graph)
        self.assertIn("d.alloc_dev<float>(q4k_muse_bf16x2::kMaxPartialsFloats)", graph)
        self.assertEqual(graph.count("s.partials"), 5)  # null check + allocation + three call sites
        self.assertEqual(dflash.count("s.partials"), 3)  # vnni dpas_gate_up_swiglu + bf16x2 project & gate_up_swiglu
        self.assertIn("mode != QualityMode::Lossless && xmx && uniform", graph)
        self.assertIn("balanced_mode_ = mode != QualityMode::Lossless;", dflash)
        self.assertNotIn("mode == QualityMode::Lossless && q4k_muse_bf16x2", graph + dflash)


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        sys.argv.remove("--gpu")
        if len(sys.argv) != 1:
            raise SystemExit("usage: test_muse_w24h_bf16x2_ksplit_gpu.py [--gpu]")
        gpu_main()
    else:
        unittest.main()
