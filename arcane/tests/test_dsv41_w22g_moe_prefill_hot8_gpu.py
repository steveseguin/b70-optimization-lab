#!/usr/bin/env python3
"""Wave-22G Track A: 0-ULP hot8 (5..8 hits per group) lossless routed-MoE prefill bucket.

Offline (default): concurrent icpx -fsyntax-only -Werror for bmg-g31, Xe-LPG (B70_XE_LPG=1) and
host-only (B70_SHARED_HOST_ONLY=1), plus g++ host policy/plan checks run with the default env and
with B70_DSV41_LOSSLESS_HITS_PF_HOT8=0 (the max=4 grouping must equal the shipped Wave-21Z split).

--gpu (Card 4 only, ZE_AFFINITY_MASK=4, 0000:a3:00.0): refuses while b70_engine runs; AOT bmg-g31
build; .ze_info audit of EVERY kernel in the ELF (grf=128, simd=16, 0 spill/private/scratch, no
per_thread_memory_buffers; prefill kernels slm<=16384) with exactly one hot8 kernel per
(format, pass); 0-ULP memcmp parity (hot8 / shipped max=4 / public policy / paired public vs the
36-hit reference oracle, plus the one-hit M=1 oracle); then two fresh --gpu-abba Card-4 processes
(>= 256 MiB weight ring, Zipf hits at EP=6 density, M=256 and M=512) enforcing
hot8 enabled <=> min(run1, run2) >= 1.03x at M=512 with no M=256 regression, and zero new GPU faults.
Scratch: /mnt/fast-ai/tmp/w22g_a.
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
SCRATCH = Path("/mnt/fast-ai/tmp/w22g_a" if Path("/mnt/fast-ai").is_dir() else "/tmp/w22g_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "4"
CARD_PCI = "0000:a3:00.0"
ENV_FLAG = "B70_DSV41_LOSSLESS_HITS_PF_HOT8"
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(),
         f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
WTYPES = ("IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS")
GGML_ID = {"IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19, "IQ2_S": 22, "IQ1_M": 29}
PASSES = ("gate_up", "down")
ABBA_M = (256, 512)
PARITY_CASES = ((37, 512, "mixed"), (256, 256, "zipf"), (512, 512, "zipf"), (512, 512, "heavy"),
                (512, 512, "single"), (512, 512, "uniform"), (1024, 512, "heavy"), (3072, 512, "zipf"),
                (4096, 512, "heavy"))
THRESHOLD = 1.03
# Pre-existing outside Wave-22G's files: the Q3_K (type 11) 3-hit decode kernel in deepseek41_moe_hits.hpp
# is compiled into every routed-hit ELF by its runtime type dispatch; this test never launches it.
PREEXISTING = {"_ZTSN3b7026Dsv41GateUpClampHitsKernelILj11ELi3EEE"}
M256_FLOOR = 1.0  # an enabled pass must not regress the smaller prefill chunk either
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
    """Every kernel in the AOT ELF's .ze_info must be grf=128 simd=16 with zero spill/private/scratch/PTMB."""
    data = Path(exe).read_bytes()
    seen, bad, hot8, prefill = set(), [], set(), 0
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
        m = re.search(r"Prefill(GateUp|Down)(Hot8)?KernelILj(\d+)ELi(\d+)E(?:Li(\d+)E)?", name)
        if m:
            prefill += 1
            if sizes.get("slm_size", 0) > 16384:
                problems.append(f"slm_size={sizes['slm_size']}>16384")
            if m.group(2):
                hot8.add(("gate_up" if m.group(1) == "GateUp" else "down", int(m.group(3)), int(m.group(4))))
        if name in seen:
            continue
        seen.add(name)
        if problems and name in PREEXISTING and not m:
            print(f"ZEINFO_PREEXISTING kernel={name} {problems} (outside Wave-22G files, not launched)", flush=True)
        elif problems:
            bad.append(f"{name[:140]}: {problems}")
        elif m and m.group(2):
            print(f"ZEINFO kernel={name[:110]} grf=128 simd=16 spill=0 priv=0 scratch=0 ptmb=0 "
                  f"slm={sizes.get('slm_size', 0)}", flush=True)
    if bad:
        raise AssertionError("kernels with spill/private/scratch/PTMB or wrong grf/simd:\n" + "\n".join(bad))
    if not seen or not prefill:
        raise AssertionError("no .ze_info kernels found in the AOT ELF")
    print(f"ZEINFO_PASS kernels={len(seen)} prefill={prefill} hot8={len(hot8)} grf=128 simd=16 spill=0 "
          "private=0 scratch=0 per_thread_memory_buffers=0", flush=True)
    return hot8


def check_parity(out):
    rows = re.findall(r"^PARITY wtype=(\w+) hits=(\d+) M=(\d+) pattern=(\w+) hot8_groups_gate=(\d+) "
                      r"hot8_groups_down=(\d+) m1=([01]) arms=shipped4,hot8,public,paired memcmp=0$", out, re.M)
    got = {(w, int(n), int(m), p) for w, n, m, p, *_ in rows}
    want = {(w, n, m, p) for w in WTYPES for n, m, p in PARITY_CASES}
    if got != want or len(rows) != len(want):
        raise AssertionError(f"incomplete parity: missing={sorted(want - got)[:6]} extra={sorted(got - want)[:6]}")
    for w, n, _, p, hg, hd, _ in rows:
        if p in ("zipf", "heavy", "single") and int(n) >= 512 and int(hg) == 0:
            raise AssertionError(f"hot8 gate_up bucket never ran for {w} {p} hits={n}")
        if p in ("zipf", "heavy", "single") and 512 <= int(n) <= 3072 and int(hd) == 0:
            raise AssertionError(f"hot8 down bucket never ran for {w} {p} hits={n}")
    if sum(int(r[6]) for r in rows) != len(WTYPES):
        raise AssertionError("M=1 oracle did not run once per format")
    want_cells = len(WTYPES) * (len(PARITY_CASES) * 8 + 2)
    if f"memcmp={want_cells}/{want_cells} failures=0" not in out or "W22G_HOT8_GPU_PASS" not in out:
        raise AssertionError("GPU parity run did not pass")


def parse_abba(out, run_id):
    if f"ABBA_DONE run={run_id} cells={len(WTYPES) * 4} failures=0" not in out or "W22G_HOT8_ABBA_PASS" not in out:
        raise AssertionError("ABBA process did not finish")
    speed = {}
    for w, p, m, n, slots, ring, hot, _, _, sp in re.findall(
            rf"^SPEEDUP run={run_id} wtype=(\w+) pass=(gate_up|down) M=(\d+) hits=(\d+) slots=(\d+) reps=\d+ "
            r"ring_MiB=(\d+) hot8_groups=(\d+) A1_us=[\d.]+ B1_us=[\d.]+ B2_us=[\d.]+ A2_us=[\d.]+ "
            r"A_us=([\d.]+) B_us=([\d.]+) SPEEDUP=([\d.]+)x mismatches=0$", out, re.M):
        if int(n) != int(m) or int(slots) < 2 or int(ring) < 256 or int(hot) == 0:
            raise AssertionError(f"ABBA fixture not cold/hot enough: {w} {p} M={m} slots={slots} ring={ring} hot={hot}")
        speed[(w, p, int(m))] = float(sp)
    policy = {(w, p): (float(rec), int(on), int(rows)) for w, p, rec, on, rows in
              re.findall(r"^POLICY wtype=(\w+) pass=(gate_up|down) recorded=([\d.]+) hot8=([01]) rows=(\d)$", out, re.M)}
    want = {(w, p, m) for w in WTYPES for p in PASSES for m in ABBA_M}
    if set(speed) != want or set(policy) != {(w, p) for w in WTYPES for p in PASSES}:
        raise AssertionError(f"incomplete ABBA: speed={len(speed)} policy={len(policy)}")
    return speed, policy


class Wave22GHot8Prefill(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22g-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22g_hot8_host"
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            # The decode launchers' Xe-LPG stubs leave their parameters unused (as in the Wave-22A gate).
            "xe-lpg": [ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64", "-DB70_XE_LPG=1", "-Wno-unused-parameter",
                       "-fsyntax-only", SOURCE],
            "host-only": [ICPX, *FLAGS, "-DB70_SHARED_HOST_ONLY=1", "-fsyntax-only", SOURCE],
            "host-run": ["g++", *FLAGS, "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY=1", SOURCE, "-o", host],
        }
        # 15 GiB host shared with other lanes: an icpx SYCL front end peaks near 2.6 GiB.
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
            self.assertRegex(out, r"CPU W22G hot8 host checks=\d+ failures=0")
            self.assertIn(f"env_hot8={0 if override else 1}", out)
        print(f"SYNTAX_PASS bmg-g31 + Xe-LPG + host-only, host policy/plan runs=2 width={width} "
              f"wall={time.monotonic() - start:.1f}s", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT build, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        self.assertEqual(os.environ.get("ZE_AFFINITY_MASK", CARD), CARD, "Wave-22G Track A runs on Card 4 only")
        engine = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True)
        self.assertNotEqual(engine.returncode, 0, f"b70_engine is running (pids {engine.stdout.split()})")
        exe = self.root / "w22g_hot8"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=1800)
        hot8_kernels = audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for cmd in (["--gpu"], ["--gpu-abba", "--run=1"], ["--gpu-abba", "--run=2"]):
                outputs.append(run([exe, *cmd], env=card_env(self.root), cwd=self.root, timeout=900))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn(f"pci={CARD_PCI}", out)
            self.assertIn("affinity=4", out)
        check_parity(outputs[0])
        runs = [parse_abba(outputs[1], 1), parse_abba(outputs[2], 2)]
        policy = runs[0][1]
        self.assertEqual(policy, runs[1][1])
        want_kernels = {(p, GGML_ID[w], policy[(w, p)][2]) for w in WTYPES for p in PASSES}
        self.assertEqual(hot8_kernels, want_kernels, "exactly one 0-spill hot8 kernel per (format, pass)")
        print("HOT8_ABBA   wtype   pass     M=512 run1/run2/min        M=256 run1/run2/min        rows hot8",
              flush=True)
        for w in WTYPES:
            for p in PASSES:
                recorded, enabled, rows = policy[(w, p)]
                r512 = [r[0][(w, p, 512)] for r in runs]
                r256 = [r[0][(w, p, 256)] for r in runs]
                gate = min(r512) >= THRESHOLD and min(r256) >= M256_FLOOR
                print(f"HOT8_ABBA wtype={w} pass={p} M512={r512[0]:.4f}/{r512[1]:.4f}/{min(r512):.4f}x "
                      f"M256={r256[0]:.4f}/{r256[1]:.4f}/{min(r256):.4f}x rows={rows} hot8={enabled} "
                      f"recorded={recorded:.6f}", flush=True)
                self.assertEqual(bool(enabled), gate,
                                 f"policy mismatch {w}/{p}: hot8={enabled} M512 min={min(r512):.4f}x "
                                 f"M256 min={min(r256):.4f}x")
                self.assertEqual(bool(enabled), recorded >= THRESHOLD)
        print("W22G_HOT8_ALL_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
