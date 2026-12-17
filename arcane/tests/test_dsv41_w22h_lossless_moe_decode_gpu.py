#!/usr/bin/env python3
"""Wave-22H Track A: 0-ULP lean 32-bit I-quant LUT decode/verify kernels.

Offline (default): concurrent icpx -fsyntax-only -Werror for bmg-g31, Xe-LPG (B70_XE_LPG=1) and
host-only (B70_SHARED_HOST_ONLY=1), plus g++ -O2 and ASan/UBSan host policy checks run with
default env and with B70_DSV41_LOSSLESS_HITS_DEC_OPT=0.

--gpu (Card 4 only, ZE_AFFINITY_MASK=4, 0000:a3:00.0): refuses while b70_engine runs; AOT bmg-g31
build; .ze_info audit of EVERY kernel in the ELF (grf=128, simd=16, 0 spill/private/scratch, no
per_thread_memory_buffers; slm<=16384) with exact 21 promoted Dsv41Lean* kernels; 0-ULP memcmp=0
parity across all 6 I-quant formats; then two fresh --gpu-abba Card-4 processes (>= 256 MiB weight
ring, M={4,6}, bucket=1..4) verifying every promoted cell clears >= 1.05x at M=6 with no M=4
regression, and zero new GPU faults.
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
SCRATCH = Path("/mnt/fast-ai/tmp/w22h_a_test" if Path("/mnt/fast-ai").is_dir() else "/tmp/w22h_a_test")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "4"
CARD_PCI = "0000:a3:00.0"
ENV_FLAG = "B70_DSV41_LOSSLESS_HITS_DEC_OPT"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(),
         f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
GGML_NAME = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 22: "IQ2_S"}
PROMOTED = {
    ("IQ2_S", "gate_up", 1), ("IQ2_S", "gate_up", 2), ("IQ2_S", "gate_up", 3), ("IQ2_S", "gate_up", 4),
    ("IQ2_S", "down", 1), ("IQ2_S", "down", 2), ("IQ2_S", "down", 3), ("IQ2_S", "down", 4),
    ("IQ2_XXS", "gate_up", 2), ("IQ2_XXS", "gate_up", 3), ("IQ2_XXS", "gate_up", 4),
    ("IQ2_XXS", "down", 1), ("IQ2_XXS", "down", 2), ("IQ2_XXS", "down", 3), ("IQ2_XXS", "down", 4),
    ("IQ3_XXS", "gate_up", 1), ("IQ3_XXS", "gate_up", 3), ("IQ3_XXS", "gate_up", 4),
    ("IQ3_XXS", "down", 1),
    ("IQ2_XS", "gate_up", 4), ("IQ2_XS", "down", 4),
}
THRESHOLD_M6 = 1.05
FLOOR_M4 = 1.00
PREEXISTING = {"_ZTSN3b7026Dsv41GateUpClampHitsKernelILj11ELi3EEE"}
W22M_EXTRA_R4 = {
    ("IQ2_XS", "gate_up", 1, 4), ("IQ2_XS", "gate_up", 2, 4), ("IQ2_XS", "gate_up", 3, 4),
    ("IQ2_XS", "down", 2, 4), ("IQ2_XS", "down", 3, 4), ("IQ2_XS", "down", 4, 4),
    ("IQ3_XXS", "gate_up", 2, 4), ("IQ3_XXS", "down", 3, 4), ("IQ3_XXS", "down", 4, 4),
    ("IQ2_S", "down", 2, 4), ("IQ2_S", "down", 3, 4), ("IQ2_S", "down", 4, 4),
    ("IQ2_XXS", "down", 2, 4), ("IQ2_XXS", "down", 3, 4), ("IQ2_XXS", "down", 4, 4),
}
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")


def run(cmd, env=None, cwd=None, timeout=600):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout)
    print("\n".join(l for l in out.stdout.splitlines() if not l.startswith("PARITY ")), flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    env.pop(ENV_FLAG, None)
    env["B70_DSV41_LOSSLESS_HITS_DEC_W22L"] = "0"
    env["B70_DSV41_LOSSLESS_HITS_DEC_W22M"] = "0"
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
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs))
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
    seen, bad, lean = set(), [], set()
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        info = block.split(b"\0", 1)[0].split(b"\n  - name:", 1)[0]
        if b"\n    execution_env:" not in info:
            continue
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
        m = re.search(r"Dsv41Lean(GateUp|Down)HitsKernelILj(\d+)ELi(\d+)ELi(\d+)E", name)
        if m:
            if sizes.get("slm_size", 0) > 16384:
                problems.append(f"slm_size={sizes['slm_size']}>16384")
            wtype_id = int(m.group(2))
            wname = GGML_NAME.get(wtype_id, str(wtype_id))
            pname = "gate_up" if m.group(1) == "GateUp" else "down"
            tup = (wname, pname, int(m.group(3)), int(m.group(4)))
            if wtype_id in GGML_NAME and tup not in W22M_EXTRA_R4:
                lean.add(tup)
        if name in seen:
            continue
        seen.add(name)
        if problems and name in PREEXISTING and not m:
            print(f"ZEINFO_PREEXISTING kernel={name} {problems} (outside Wave-22H files)", flush=True)
        elif problems:
            bad.append(f"{name[:140]}: {problems}")
        elif m:
            print(f"ZEINFO lean={wname}/{pname} b={m.group(3)} R={m.group(4)} grf=128 simd=16 spill=0 "
                  f"priv=0 scratch=0 ptmb=0 slm={sizes.get('slm_size', 0)}", flush=True)
    if bad:
        raise AssertionError("kernels with spill/private/scratch/PTMB or wrong grf/simd:\n" + "\n".join(bad))
    want_lean = {(w, p, b, 4 if (p == "down" and b == 1 and w in ("IQ2_S", "IQ2_XXS", "IQ3_XXS")) else 2)
                 for w, p, b in PROMOTED}
    if lean != want_lean:
        raise AssertionError(f"lean kernel set mismatch: missing={sorted(want_lean - lean)} extra={sorted(lean - want_lean)}")
    print(f"ZEINFO_PASS kernels={len(seen)} lean={len(lean)} grf=128 simd=16 spill=0 "
          "private=0 scratch=0 per_thread_memory_buffers=0", flush=True)


def parse_abba(out, run_id):
    if f"ABBA_DONE run={run_id} cells={len(PROMOTED) * 2} failures=0" not in out or "W22H_DEC_ABBA_PASS" not in out:
        raise AssertionError(f"ABBA process run={run_id} did not finish with expected {len(PROMOTED) * 2} cells")
    speed = {}
    for w, p, m, _, b, slots, ring, _, _, sp in re.findall(
            rf"^SPEEDUP run={run_id} wtype=(\w+) pass=(gate_up|down) M=(\d+) hits=(\d+) bucket=(\d+) "
            r"slots=(\d+) ring_MiB=(\d+) A_us=([\d.]+) B_us=([\d.]+) SPEEDUP=([\d.]+)x mismatches=0$", out, re.M):
        if int(slots) < 2 or int(ring) < 256:
            raise AssertionError(f"ABBA ring too small: {w} {p} slots={slots} ring={ring}")
        speed[(w, p, int(b), int(m))] = float(sp)
    want = {(w, p, b, m) for w, p, b in PROMOTED for m in (4, 6)}
    if set(speed) != want:
        raise AssertionError(f"incomplete ABBA: missing={sorted(want - set(speed))[:6]}")
    return speed


class Wave22HLeanDecode(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22h-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22h_dec_host"
        host_asan = self.root / "w22h_dec_asan"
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
                self.fail(f"offline gates exceeded 300 s (width={width})")
            time.sleep(0.2)
        self.assertEqual(failed, [])
        for override in ({}, {ENV_FLAG: "0"}):
            e = dict(env, **override)
            out = run([host], env=e, cwd=self.root, timeout=60)
            self.assertRegex(out, r"CPU W22H dec host checks=\d+ failures=0")
            self.assertIn(f"env_dec_opt={0 if override else 1} promoted=21", out)
            out_a = run([host_asan], env=e, cwd=self.root, timeout=60)
            self.assertIn("failures=0", out_a)
        print(f"SYNTAX_PASS bmg-g31 + Xe-LPG + host-only + ASan/UBSan, host checks=2 width={width} "
              f"wall={time.monotonic() - start:.1f}s", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        self.assertEqual(os.environ.get("ZE_AFFINITY_MASK", CARD), CARD, "Wave-22H Track A runs on Card 4 only")
        engine = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True)
        self.assertNotEqual(engine.returncode, 0, f"b70_engine is running (pids {engine.stdout.split()})")
        exe = self.root / "w22h_dec"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=600)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for cmd in (["--gpu"], ["--gpu-abba", "--run=1"], ["--gpu-abba", "--run=2"]):
                outputs.append(run([exe, *cmd], env=card_env(self.root), cwd=self.root, timeout=300))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn(f"pci={CARD_PCI}", out)
            self.assertIn("affinity=4", out)
        self.assertIn("W22H_DEC_GPU_PASS", outputs[0])
        self.assertIn("failures=0", outputs[0])
        r1 = parse_abba(outputs[1], 1)
        r2 = parse_abba(outputs[2], 2)
        for w, p, b in sorted(PROMOTED):
            s6 = (r1[(w, p, b, 6)], r2[(w, p, b, 6)])
            s4 = (r1[(w, p, b, 4)], r2[(w, p, b, 4)])
            print(f"PROMOTED wtype={w} pass={p} bucket={b} M6={s6[0]:.4f}/{s6[1]:.4f}/min={min(s6):.4f}x "
                  f"M4={s4[0]:.4f}/{s4[1]:.4f}/min={min(s4):.4f}x", flush=True)
            self.assertGreaterEqual(min(s6), THRESHOLD_M6, f"{w} {p} b={b} M=6 min={min(s6):.4f}x < {THRESHOLD_M6}")
            self.assertGreaterEqual(min(s4), FLOOR_M4, f"{w} {p} b={b} M=4 min={min(s4):.4f}x < {FLOOR_M4}")
        print("W22H_DEC_ALL_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
