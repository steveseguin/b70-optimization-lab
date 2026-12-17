#!/usr/bin/env python3
"""Wave-22O / Issue #212: offline and Card-5 LFM3 512-row SWA KV-ring gate."""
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
LFM3_TU = MODELS / "lfm3_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = (Path("/mnt/fast-ai/tmp/w22o_b") if os.access("/mnt/fast-ai/tmp", os.W_OK)
           else Path(tempfile.gettempdir()) / "w22o_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
        "-fsycl-device-code-split=per_kernel"]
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
    env.pop("B70_LFM3_SWA_KV_RING", None)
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
    names = set()
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if "Lfm3SwaRing512" not in name:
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
        names.add(name)
        print(f"ZEINFO kernel={name[:110]} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0", flush=True)
    if found < 6 or len(names) < 6:
        raise AssertionError(f"expected at least 6 new ring/linear-twin .ze_info entries, found {found}/{len(names)}")


def parse_bench(out, ring, ctx, kv):
    row = re.search(rf"^BENCH ctx={ctx} kv={kv} ring={ring} prefill_us=([\d.]+) decode_us=([\d.]+)$", out, re.M)
    if not row:
        raise AssertionError("incomplete benchmark")
    return tuple(map(float, row.groups()))


class Wave22OSwaRing512(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22o-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22o_swa_ring_host"
        san = self.root / "w22o_swa_ring_san"
        jobs = {
            "bmg-g31-test": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            "xe-lpg-test": [ICPX, *FLAGS, "-Wno-unused-parameter", *SYCL, "-fsycl-targets=spir64",
                            "-DB70_XE_LPG=1", "-fsyntax-only", SOURCE],
            "bmg-g31-lfm3-tu": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", LFM3_TU],
            "xe-lpg-lfm3-tu": [ICPX, *FLAGS, "-Wno-unused-parameter", *SYCL, "-fsycl-targets=spir64",
                               "-DB70_XE_LPG=1", "-fsyntax-only", LFM3_TU],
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
                out, _ = proc.communicate(timeout=600)
                if proc.returncode:
                    print(out, end="", flush=True)
                    failed.append(key)
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        self.assertEqual(failed, [])
        for override in ({}, {"B70_LFM3_SWA_KV_RING": "0"}, {"B70_LFM3_SWA_KV_RING": "1"},
                         {"B70_LFM3_SWA_KV_RING": ""}, {"B70_LFM3_SWA_KV_RING": "off"}):
            child = dict(env)
            child.pop("B70_LFM3_SWA_KV_RING", None)
            child.update(override)
            out = run([host], env=child, cwd=self.root, timeout=120)
            self.assertIn("failures=0", out)
            self.assertIn("schedules=6 logical_positions=262144", out)
            self.assertIn("env_default=1", out)
        out = run([san], env=env, cwd=self.root, timeout=240)
        self.assertIn("failures=0", out)
        self.assertIn("SAVINGS ctx=8192 fp16_bytes=78643200 q8_bytes=41779200 "
                      "ctx=32768 fp16_bytes=330301440 q8_bytes=175472640", out)
        print(f"OFFLINE_PASS bmg-g31 xe-lpg lfm3_tu host-only ASan-UBSan wall={time.monotonic() - start:.1f}s",
              flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-5 AOT, .ze_info, 0-ULP parity and fresh-process ABBA (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        exe = self.root / "w22o_swa_ring"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=900)
        audit_aot(exe)
        cursor = journal_cursor()
        faults = []
        try:
            parity = run([exe, "--gpu-parity"], env=card_env(self.root), cwd=self.root, timeout=900)
            self.assertIn("pci=0000:e3:00.0", parity)
            self.assertEqual(len(re.findall(r"^PARITY case=", parity, re.M)), 24)
            self.assertEqual(len(re.findall(r"^KV_PARITY case=", parity, re.M)), 20)
            self.assertIn("W22O_SWA_RING512_PARITY cases=20 memcmp=0 max_ulp_diff=0", parity)
            for ctx in (8192, 32768):
                for kv in ("fp16", "q8_0"):
                    arms = []
                    for ring in (0, 1, 1, 0):
                        out = run([exe, "--gpu-bench", str(ring), str(ctx), "f16" if kv == "fp16" else "q8"],
                                  env=card_env(self.root), cwd=self.root, timeout=300)
                        self.assertIn("pci=0000:e3:00.0", out)
                        arms.append(parse_bench(out, ring, ctx, kv))
                    a1, b1, b2, a2 = arms
                    pre1, pre2 = a1[0] / b1[0], a2[0] / b2[0]
                    dec1, dec2 = a1[1] / b1[1], a2[1] / b2[1]
                    pre = ((a1[0] + a2[0]) / 2) / ((b1[0] + b2[0]) / 2)
                    dec = ((a1[1] + a2[1]) / 2) / ((b1[1] + b2[1]) / 2)
                    print(f"ABBA ctx={ctx} kv={kv} prefill_speedup={pre:.4f}x pairs={pre1:.4f}x,{pre2:.4f}x "
                          f"decode_speedup={dec:.4f}x pairs={dec1:.4f}x,{dec2:.4f}x", flush=True)
                    self.assertGreaterEqual(min(pre1, pre2), 0.98)
                    self.assertGreaterEqual(min(dec1, dec2), 0.98)
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        print("W22O_SWA_RING512_ALL_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, .ze_info, parity and ABBA need --gpu", flush=True)
    unittest.main(verbosity=2)
