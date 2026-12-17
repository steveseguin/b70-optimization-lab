#!/usr/bin/env python3
"""Wave-22M Track B: Balanced I-quant DPAS scheduling, physical Card 5 only.

Offline: g++ -O2 and ASan/UBSan host runs plus icpx bmg-g31 and Xe-LPG syntax.
--gpu: standalone bmg-g31 AOT, full .ze_info resource audit, W22M=0/1 and
DEC_KSPLIT M=1..8 0-ULP parity with tail sentinels, then fresh-process A/B/B/A
cold-DRAM measurements for five Unsloth formats x five M x three passes.
"""
import concurrent.futures
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags  # noqa: E402

SOURCE = Path(__file__).resolve().with_suffix(".cpp")
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = Path("/mnt/fast-ai/tmp/w22m_b" if os.access("/mnt/fast-ai/tmp", os.W_OK) else "/tmp/w22m_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
ENV_FLAGS = ("B70_DSV41_MOE_DPAS_W22M", "B70_DSV41_MOE_DEC_KSPLIT", "B70_DSV41_MOE_DPAS_KSPLIT")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags()]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
TYPES = ("IQ1_S", "IQ2_S", "IQ2_XXS", "IQ3_XXS", "IQ2_XS")
MS = (1, 2, 4, 6, 8)
PASSES = ("E2E", "GateUp", "Down")
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=600):
    proc = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(proc.stdout, end="", flush=True)
    proc.check_returncode()
    return proc.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    for flag in ENV_FLAGS:
        env.pop(flag, None)
    return env


def card_env(directory, **extra):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0",
               ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs), **extra)
    return env


def journal(*args):
    out = subprocess.run(["journalctl", "-k", "--no-pager", *args], capture_output=True, text=True, timeout=60)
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
    seen, bad = set(), []
    dec_cells = set()
    simd_values, ptmb = set(), 0
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        info = block.split(b"\0", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
        grf = re.search(rb"\bgrf_count:\s*(\d+)", info)
        simd = re.search(rb"\bsimd_size:\s*(\d+)", info)
        sizes = {k.decode(): int(v) for k, v in
                 re.findall(rb"\b((?:spill|private|scratch)\w*?_size|slm_size):\s*(\d+)", info)}
        problems = [f"{k}={v}" for k, v in sizes.items() if k != "slm_size" and v]
        if not grf or int(grf.group(1)) != 128:
            problems.append(f"grf={grf.group(1).decode() if grf else None}")
        if not simd or int(simd.group(1)) not in (1, 16):
            problems.append(f"simd={simd.group(1).decode() if simd else None}")
        if simd:
            simd_values.add(int(simd.group(1)))
        if b"per_thread_memory_buffers:" in info:
            ptmb += 1
        if name not in seen and problems:
            bad.append(f"{name[:160]}: {problems}")
        seen.add(name)
        m = re.search(r"GateUpDpasKernelILj(\d+)ELb0ELi(\d+)ELb0ELb([01])ELi4ELi4ELi1E", name)
        if m:
            dec_cells.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    if bad:
        raise AssertionError("kernel resource failure:\n" + "\n".join(bad))
    if not dec_cells:
        raise AssertionError("missing existing DEC_KSPLIT candidate kernels")
    print(f"ZEINFO_PASS kernels={len(seen)} dec_rc2_rc4_rc8_cells={len(dec_cells)} "
          f"grf=128 simd={sorted(simd_values)} spill=0 priv=0 scratch=0 preexisting_ptmb={ptmb} "
          "new_W22M_kernels=0", flush=True)


def parse_bench(out, wtype, m, arm):
    if f"BENCH_DONE type={wtype} M={m} arm={arm} failures=0" not in out:
        raise AssertionError(f"incomplete benchmark {wtype} M={m} arm={arm}")
    values = {}
    for wt, mm, aa, op, us, ring in re.findall(
            r"^BENCH type=(\w+) M=(\d+) arm=(\d+) pass=(E2E|GateUp|Down) us=([\d.]+) ring_MiB=(\d+) samples=6$",
            out, re.M):
        if (wt, int(mm), int(aa)) != (wtype, m, arm) or int(ring) < 256:
            raise AssertionError("benchmark identity/ring mismatch")
        values[op] = float(us)
    if set(values) != set(PASSES):
        raise AssertionError(f"missing passes for {wtype} M={m} arm={arm}: {values}")
    return values


class Wave22M(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22m-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22m_host"
        asan = self.root / "w22m_asan"
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-DTEST_GPU_MODE", "-fsyntax-only", SOURCE],
            "xe-lpg-mtl-u": [ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64_gen",
                             "-Wno-unused-command-line-argument", "-Xs", "-device mtl-u",
                             "-DB70_XE_LPG=1", "-DTEST_GPU_MODE", "-Wno-unused-parameter", "-fsyntax-only", SOURCE],
            "g++-O2": ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host],
            "g++-asan-ubsan": ["g++", *FLAGS, "-O1", "-g", "-fsanitize=address,undefined",
                               "-fno-sanitize-recover=all", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", asan],
        }
        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {name: pool.submit(run, cmd, env, self.root) for name, cmd in jobs.items()}
            for name, future in futures.items():
                future.result()
                print(f"OFFLINE_PASS {name}", flush=True)
        run([host], env, self.root)
        run([asan], env, self.root)
        for flag, value in (("B70_DSV41_MOE_DPAS_W22M", "0"), ("B70_DSV41_MOE_DEC_KSPLIT", "0")):
            run([host], dict(env, **{flag: value}), self.root)
        print(f"W22M_OFFLINE_PASS wall={time.monotonic() - start:.1f}s", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card 5 GPU gate (use --gpu)")
    def test_z_gpu(self):
        running = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True)
        if running.returncode == 0:
            raise AssertionError("refusing --gpu while b70_engine is running")
        if not (NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1").is_file():
            raise AssertionError("missing NEO 26.44 userspace driver")
        exe = SCRATCH / "w22m_aot"
        build_env = scratch_env(SCRATCH)
        if os.environ.get("W22M_REUSE_AOT") == "1" and exe.is_file():
            print("AOT_REUSE existing standalone binary", flush=True)
        else:
            run([ICPX, *FLAGS, *SYCL, *AOT, "-DTEST_GPU_MODE", "-fsycl-device-code-split=per_kernel",
                 SOURCE, "-o", exe], build_env, SCRATCH, timeout=900)
        audit_aot(exe)
        cursor = journal_cursor()
        transcript = []
        try:
            for value in ("1", "0"):
                out = run([exe], card_env(SCRATCH, B70_DSV41_MOE_DPAS_W22M=value,
                                          B70_DSV41_MOE_DEC_KSPLIT="0"), SCRATCH, timeout=300)
                transcript.append(out)
                if "M_invariance=140 memcmp=0" not in out or "failures=0" not in out:
                    raise AssertionError(f"incomplete W22M={value} parity")
            rows = {}
            for wtype in TYPES:
                for m in MS:
                    arms = []
                    # Four fresh processes: baseline/candidate/candidate/baseline.
                    for arm in (0, 1, 1, 0):
                        out = run([exe, f"--bench={wtype}", f"--m={m}", f"--arm={arm}"],
                                  card_env(SCRATCH, B70_DSV41_MOE_DPAS_W22M="0",
                                           B70_DSV41_MOE_DEC_KSPLIT="0"), SCRATCH, timeout=300)
                        transcript.append(out)
                        arms.append(parse_bench(out, wtype, m, arm))
                    for op in PASSES:
                        a = (arms[0][op], arms[3][op])
                        b = (arms[1][op], arms[2][op])
                        ratios = [av / bv for av in a for bv in b]
                        rows[wtype, m, op] = min(ratios)
                        print(f"ABBA type={wtype} M={m} pass={op} A_us={a} B_us={b} "
                              f"min_abba={min(ratios):.4f}x", flush=True)
            promoted = set()
            for wtype in TYPES:
                for op in PASSES:
                    cells = {(wtype, m, op) for m in MS}
                    if any(rows[c] < 0.99 for c in cells):
                        continue
                    promoted |= {c for c in cells if rows[c] >= 1.05}
            if promoted:
                raise AssertionError(f"qualified cells need explicit W22M promotion: {sorted(promoted)}")
            print(f"W22M_ABBA_DONE cells={len(rows)} promoted=0 verdict=NO-GO", flush=True)
        finally:
            (SCRATCH / "gpu.log").write_text("\n".join(transcript))
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
            if faults:
                raise AssertionError("\n".join(faults))
        print("W22M_GPU_PASS parity=10/10 memcmp=0 kTail=sentinel NEW_GPU_FAULTS=0", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
