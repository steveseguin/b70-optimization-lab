#!/usr/bin/env python3
"""Wave-22I Track B: 0-ULP WG_SG=16 (256 work-items) Q6_K / Q5_K prefill kernels.

Offline (default): concurrent icpx -fsyntax-only -Werror for bmg-g31, Xe-LPG (B70_XE_LPG=1) and
host-only (B70_SHARED_HOST_ONLY=1), plus g++ -O2 and ASan/UBSan host policy checks run with
default env and with B70_DSV41_LOSSLESS_KQUANT_WG16=0.

--gpu (Card 5 only, ZE_AFFINITY_MASK=5, 0000:e3:00.0): refuses while b70_engine runs; AOT bmg-g31
build (-DB70_DSV41_KQUANT_PF_STANDALONE=1); .ze_info audit of every Dsv41LosslessQ{5,6}kPrefill
kernel (grf=128, simd=16, 0 spill/private/scratch/PTMB, slm<=16384); 0-ULP memcmp=0 parity across
M={17,32,64,128,131,256,509,512}; two-process cold-DRAM ABBA (>=256 MiB ring) checking Q6_K M>=64
and selective Q5_K, plus journal fault delta = 0.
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
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = Path("/mnt/fast-ai/tmp/w22i_b_test" if Path("/mnt/fast-ai").is_dir() else "/tmp/w22i_b_test")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "5"
CARD_PCI = "0000:e3:00.0"
ENV_FLAG = "B70_DSV41_LOSSLESS_KQUANT_WG16"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-DB70_DSV41_KQUANT_PF_STANDALONE=1",
         *include_flags(), f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=600):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    env.pop(ENV_FLAG, None)
    return env


def card_env(directory):
    env = scratch_env(directory)
    compiler = Path(ICPX).resolve().parents[1]
    libs = [str(NEO / "usr/lib/x86_64-linux-gnu"), str(NEO / "usr/local/lib"), str(compiler / "lib"),
            str(compiler.parents[1] / "umf/latest/lib")]
    if env.get("LD_LIBRARY_PATH"):
        libs.append(env["LD_LIBRARY_PATH"])
    env.update(ZE_AFFINITY_MASK=CARD, ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               LD_LIBRARY_PATH=os.pathsep.join(libs))
    return env


def mem_available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1 << 20)
    return 0.0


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
    seen, bad, prefill = set(), [], 0
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if "Dsv41LosslessQ5kPrefill" not in name and "Dsv41LosslessQ6kPrefill" not in name:
            continue
        info = block.split(b"\0", 1)[0].split(b"\n  - name:", 1)[0]
        if b"\n    execution_env:" not in info or name in seen:
            continue
        seen.add(name)
        prefill += 1
        grf = re.search(rb"\bgrf_count:\s*(\d+)", info)
        simd = re.search(rb"\bsimd_size:\s*(\d+)", info)
        sizes = {k.decode(): int(v) for k, v in
                 re.findall(rb"\b((?:spill|private|scratch)\w*?_size|slm_size):\s*(\d+)", info)}
        problems = [f"{k}={v}" for k, v in sizes.items() if k != "slm_size" and v]
        if not grf or int(grf.group(1)) != 128:
            problems.append(f"grf={grf.group(1).decode() if grf else None}")
        if not simd or int(simd.group(1)) != 16:
            problems.append(f"simd={simd.group(1).decode() if simd else None}")
        if b"per_thread_memory_buffers:" in info:
            problems.append("per_thread_memory_buffers")
        if sizes.get("slm_size", 0) > 16384:
            problems.append(f"slm_size={sizes['slm_size']}>16384")
        if problems:
            bad.append(f"{name[:140]}: {problems}")
    if bad:
        raise AssertionError("prefill kernels failed .ze_info:\n" + "\n".join(bad))
    if prefill < 16:
        raise AssertionError(f"expected >=16 prefill kernels in ELF, saw {prefill}")
    print(f"ZEINFO_PASS prefill_kernels={prefill} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0", flush=True)


def parse_bench(out):
    res = {}
    for arm, fam, m, slots, ring, us in re.findall(
            r"^BENCH arm=(\S+) family=(\S+) M=(\d+) slots=(\d+) ring_mib=(\d+) us=([\d.]+)$", out, re.M):
        if int(slots) < 2 or int(ring) < 256:
            raise AssertionError(f"ring too small: {fam} {m} slots={slots} ring={ring}")
        res[(fam, int(m))] = float(us)
    return res


class Wave22IKQuantWg16Prefill(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22i-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22i_host"
        host_asan = self.root / "w22i_asan"
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            "xe-lpg": [ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-Wno-unused-parameter",
                       "-fsyntax-only", SOURCE],
            "host-only": [ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", SOURCE],
            "host-run": ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host],
            "host-asan": ["g++", *FLAGS, "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                          "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host_asan],
        }
        width = max(2, min(len(jobs), int((mem_available_gib() - 1.5) // 2.6) + 2))
        start = time.monotonic()
        pending, running, failed = list(jobs.items()), {}, []
        while pending or running:
            while pending and len(running) < width:
                key, cmd = pending.pop(0)
                running[key] = subprocess.Popen([str(c) for c in cmd], env=env, cwd=self.root, text=True,
                                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for key, proc in list(running.items()):
                if proc.poll() is None:
                    continue
                out, _ = proc.communicate()
                if proc.returncode:
                    print(out, end="", flush=True)
                    failed.append(key)
                del running[key]
            if time.monotonic() - start > 300:
                for proc in running.values():
                    proc.terminate()
                self.fail("offline gates exceeded 300 s")
            time.sleep(0.2)
        self.assertEqual(failed, [])
        for override in ({}, {ENV_FLAG: "0"}):
            e = dict(env, **override)
            out = run([host], env=e, cwd=self.root, timeout=60)
            self.assertIn("HOST checks=64 failures=0", out)
            out_a = run([host_asan], env=e, cwd=self.root, timeout=60)
            self.assertIn("failures=0", out_a)
        print(f"SYNTAX_PASS bmg-g31 + Xe-LPG + host-only + ASan/UBSan wall={time.monotonic() - start:.1f}s", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-5 AOT, .ze_info audit, 0-ULP parity and ABBA (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        self.assertEqual(os.environ.get("ZE_AFFINITY_MASK", CARD), CARD, "Wave-22I Track B runs on Card 5 only")
        engine = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True)
        self.assertNotEqual(engine.returncode, 0, f"b70_engine is running (pids {engine.stdout.split()})")
        exe = self.root / "w22i_kquant"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=600)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for arg in ("--gpu", "--bench-wg8", "--bench-wg16", "--bench-wg16", "--bench-wg8"):
                outputs.append(run([exe, arg], env=card_env(self.root), cwd=self.root, timeout=300))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn(f"pci={CARD_PCI}", out)
        self.assertIn("W22I_PARITY_PASS memcmp_ok=256", outputs[0])
        a1, b1, b2, a2 = [parse_bench(o) for o in outputs[1:]]
        for fam in ("q6k_wq_b", "q6k_wo_b", "q6k_engram_kv", "q6k_woa", "q6k_dual_qkv"):
            for m in (64, 128, 256, 512):
                sp = min(a1[(fam, m)] / b1[(fam, m)], a2[(fam, m)] / b2[(fam, m)])
                print(f"Q6K_ABBA fam={fam} M={m} min={sp:.4f}x", flush=True)
                self.assertGreaterEqual(sp, 1.05, f"{fam} M={m} min={sp:.4f}x < 1.05")
        sp_sh = min(a1[("q5k_shexp", 128)] / b1[("q5k_shexp", 128)],
                    a2[("q5k_shexp", 128)] / b2[("q5k_shexp", 128)])
        print(f"Q5K_ABBA fam=q5k_shexp M=128 min={sp_sh:.4f}x", flush=True)
        self.assertGreaterEqual(sp_sh, 1.05, f"q5k_shexp M=128 min={sp_sh:.4f}x < 1.05")
        print("W22I_KQUANT_ALL_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
