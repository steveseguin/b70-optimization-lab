#!/usr/bin/env python3
"""Wave-22N / Issue #247: offline and Card-5 exact SWA RoPE-table gate.

Offline: bmg-g31 and Xe-LPG syntax, host-only policy checks under three env states, and ASan/UBSan.
--gpu: Card-5 AOT .ze_info, 96-case 0-ULP Q/K memcmp with wrong-row negative control, then four fresh
A/B/B/A processes for 35Q+20K and writer-only 20K sequences. GO requires both sequences to exceed 1.05x
in both A/B pairs; otherwise the compiled default must remain 0 (NO-GO).
"""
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
MODELS = Path(__file__).resolve().parents[1] / "src/models"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = (Path("/mnt/fast-ai/tmp/w22n_b") if os.access("/mnt/fast-ai/tmp", os.W_OK)
           else Path(tempfile.gettempdir()) / "w22n_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=600):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def card_env(directory):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK="5", ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
    env.pop("B70_GEMMA4_SWA_ROPE_TABLE", None)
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
    found = 0
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if "Gemma4SwaRopeTableBuildKernel" not in name and "Gemma4SwaRopeTableApplyKernel" not in name:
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
        found += 1
        print(f"ZEINFO kernel={name[:110]} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0", flush=True)
    if found != 2:
        raise AssertionError(f"expected 2 SWA RoPE table .ze_info entries, found {found}")


def parse_bench(out, mode):
    rows = re.findall(r"^BENCH sequence=(full|writer) mode=(\w+) stock_rope_us=([\d.]+) "
                      r"table_build_us=([\d.]+) table_apply_us=([\d.]+) table_total_us=([\d.]+)$", out, re.M)
    if len(rows) != 2 or f"W22N_SWA_ROPE_TABLE_BENCH_DONE mode={mode} rounds=32" not in out:
        raise AssertionError(f"incomplete {mode} benchmark")
    result = {}
    for sequence, got_mode, stock, build, apply, total in rows:
        if got_mode != mode:
            raise AssertionError("benchmark mode mismatch")
        result[sequence] = tuple(map(float, (stock, build, apply, total)))
    return result


class Wave22NSwaRopeTable(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22n-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22n_swa_rope_table_host"
        san = self.root / "w22n_swa_rope_table_san"
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            "xe-lpg": [ICPX, *FLAGS, "-Wno-unused-parameter", *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE],
            "host-only": [ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", SOURCE],
            "host-run": ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host],
            "asan-ubsan": ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1",
                           "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
                           SOURCE, "-o", san],
        }
        start = time.monotonic()
        procs = {key: subprocess.Popen([str(c) for c in cmd], env=env, cwd=self.root, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                 for key, cmd in jobs.items()}
        failed = []
        try:
            for key, proc in procs.items():
                out, _ = proc.communicate(timeout=300)
                if proc.returncode:
                    print(out, end="", flush=True)
                    failed.append(key)
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        self.assertEqual(failed, [])
        for override in ({}, {"B70_GEMMA4_SWA_ROPE_TABLE": "0"}, {"B70_GEMMA4_SWA_ROPE_TABLE": ""},
                         {"B70_GEMMA4_SWA_ROPE_TABLE": "off"}, {"B70_GEMMA4_SWA_ROPE_TABLE": "false"},
                         {"B70_GEMMA4_SWA_ROPE_TABLE": "1"}):
            child = dict(env)
            child.pop("B70_GEMMA4_SWA_ROPE_TABLE", None)
            child.update(override)
            out = run([host], env=child, cwd=self.root, timeout=60)
            self.assertRegex(out, r"CPU W22N_SWA_ROPE_TABLE checks=\d+ failures=0")
            expected = 1 if override.get("B70_GEMMA4_SWA_ROPE_TABLE") == "1" else 0
            self.assertIn(f"env={expected}", out)
        out = run([san], env=env, cwd=self.root, timeout=60)
        self.assertRegex(out, r"CPU W22N_SWA_ROPE_TABLE checks=\d+ failures=0")
        print(f"OFFLINE_PASS bmg-g31 xe-lpg host-only ASan-UBSan wall={time.monotonic() - start:.1f}s", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-5 AOT, .ze_info, 0-ULP parity and fresh-process ABBA (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        engine = subprocess.run(["pgrep", "-x", "b70_engine|arcane"], capture_output=True, text=True)
        self.assertNotEqual(engine.returncode, 0, f"b70_engine/arcane is running (pids {engine.stdout.split()})")
        exe = self.root / "w22n_swa_rope_table"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=600)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            parity = run([exe, "--gpu-parity"], env=card_env(self.root), cwd=self.root, timeout=300)
            outputs.append(parity)
            for mode in ("stock", "table", "table", "stock"):
                outputs.append(run([exe, f"--gpu-{mode}"], env=card_env(self.root), cwd=self.root, timeout=300))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn("pci=0000:e3:00.0", out)
        self.assertEqual(len(re.findall(r"^PARITY case=", outputs[0], re.M)), 96)
        self.assertIn("W22N_SWA_ROPE_TABLE_PARITY cases=96", outputs[0])
        self.assertIn("memcmp=0", outputs[0])
        self.assertRegex(outputs[0], r"wrong_row_differences=[1-9]\d*")
        arms = [parse_bench(outputs[i], mode) for i, mode in enumerate(("stock", "table", "table", "stock"), 1)]
        go = True
        for sequence in ("full", "writer"):
            a1, b1, b2, a2 = [arm[sequence] for arm in arms]
            speed1 = a1[0] / b1[3]
            speed2 = a2[0] / b2[3]
            stock = (a1[0] + a2[0]) / 2.0
            build = (b1[1] + b2[1]) / 2.0
            apply = (b1[2] + b2[2]) / 2.0
            total = (b1[3] + b2[3]) / 2.0
            speed = stock / total
            pair_min = min(speed1, speed2)
            go &= pair_min >= 1.05
            print(f"ABBA sequence={sequence} stock_rope_us={stock:.6f} table_build_us={build:.6f} "
                  f"table_apply_us={apply:.6f} table_total_us={total:.6f} speedup={speed:.4f}x "
                  f"pair_speedups={speed1:.4f}x,{speed2:.4f}x", flush=True)
        default_out = run([exe], env=card_env(self.root), cwd=self.root, timeout=60)
        default = int(re.search(r"env=([01])", default_out).group(1))
        print(f"W22N_SWA_ROPE_TABLE_DECISION={'GO' if go else 'NO-GO'} default_required={1 if go else 0} "
              f"compiled_default={default}", flush=True)
        self.assertEqual(default, 1 if go else 0)
        print("W22N_SWA_ROPE_TABLE_ALL_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, .ze_info, parity and ABBA need --gpu", flush=True)
    unittest.main(verbosity=2)
