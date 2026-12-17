#!/usr/bin/env python3
"""Wave-22M Track A: R=4 rows/SG upgrades + new buckets for the Wave-22H lean I-quant decode kernels.

Offline (default): icpx -fsyntax-only -Werror for bmg-g31 and Xe-LPG (B70_XE_LPG=1, mtl-u) and host-only,
plus g++ -O2 and ASan/UBSan host policy runs (-DB70_SHARED_HOST_ONLY=1) with default env and with
B70_DSV41_LOSSLESS_HITS_DEC_W22M=0.

--gpu (Card 4 only, ZE_AFFINITY_MASK=4, 0000:a3:00.0, NEO 26.44): refuses while b70_engine runs; AOT bmg-g31
build into /mnt/fast-ai/tmp/w22m_a; .ze_info audit of EVERY kernel (grf=128, simd=16, 0 spill/private/scratch,
no per_thread_memory_buffers) with the exact lean kernel set = Wave-22H cells (W22M=0 R) + Wave-22L cells +
Wave-22M cells (zero dead kernels); 0-ULP memcmp=0 parity with kTail canaries under W22M=1 and W22M=0
(plus the opposite-W22M explicit policy in each process); two fresh --gpu-abba processes (>= 256 MiB weight
ring, A/B/B/A) asserting min >= 1.05x on every new cell (vs Wave-21M mr) and every R=2 -> R=4 upgrade
(vs the Wave-22H R=2 kernel, M=6) with no M=4 regression (min >= 1.00x); zero new GPU faults in journalctl -k.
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
SCRATCH = Path("/mnt/fast-ai/tmp/w22m_a" if os.access("/mnt/fast-ai/tmp", os.W_OK) else "/tmp/w22m_a")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
CARD = "4"
CARD_PCI = "0000:a3:00.0"
ENV_FLAGS = ("B70_DSV41_LOSSLESS_HITS_DEC_W22M", "B70_DSV41_LOSSLESS_HITS_DEC_W22L",
             "B70_DSV41_LOSSLESS_HITS_DEC_OPT")
W22M_FLAG = ENV_FLAGS[0]
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(),
         f"-I{SOURCE.parents[1] / 'src/models'}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
GGML_NAME = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 22: "IQ2_S", 29: "IQ1_M"}
# Wave-22H table (W22M=0): (wtype, pass, max_cnt) -> rows per subgroup.
W22H = {
    ("IQ2_S", "gate_up", 1): 2, ("IQ2_S", "gate_up", 2): 2, ("IQ2_S", "gate_up", 3): 2, ("IQ2_S", "gate_up", 4): 2,
    ("IQ2_S", "down", 1): 4, ("IQ2_S", "down", 2): 2, ("IQ2_S", "down", 3): 2, ("IQ2_S", "down", 4): 2,
    ("IQ2_XXS", "gate_up", 2): 2, ("IQ2_XXS", "gate_up", 3): 2, ("IQ2_XXS", "gate_up", 4): 2,
    ("IQ2_XXS", "down", 1): 4, ("IQ2_XXS", "down", 2): 2, ("IQ2_XXS", "down", 3): 2, ("IQ2_XXS", "down", 4): 2,
    ("IQ3_XXS", "gate_up", 1): 2, ("IQ3_XXS", "gate_up", 3): 2, ("IQ3_XXS", "gate_up", 4): 2,
    ("IQ3_XXS", "down", 1): 4,
    ("IQ2_XS", "gate_up", 4): 2, ("IQ2_XS", "down", 4): 2,
}
# Wave-22M table (W22M=1, default); must match w22m_cell_promoted / w22m_cell_rows_per_sg.
W22M = dict(W22H)
W22M.update({
    # new cells (vs Wave-21M mr)
    ("IQ2_XS", "gate_up", 1): 4, ("IQ2_XS", "gate_up", 2): 4, ("IQ2_XS", "gate_up", 3): 4,
    ("IQ2_XS", "down", 2): 4, ("IQ2_XS", "down", 3): 4,
    ("IQ3_XXS", "gate_up", 2): 4, ("IQ3_XXS", "down", 3): 4, ("IQ3_XXS", "down", 4): 4,
    # R=2 -> R=4 upgrades (vs Wave-22H R=2)
    ("IQ2_S", "down", 2): 4, ("IQ2_S", "down", 3): 4, ("IQ2_S", "down", 4): 4,
    ("IQ2_XXS", "down", 2): 4, ("IQ2_XXS", "down", 3): 4, ("IQ2_XXS", "down", 4): 4,
    ("IQ2_XS", "down", 4): 4,
})
NEW = {k for k in W22M if k not in W22H}
UPGRADED = {k for k in W22M if k in W22H and W22M[k] != W22H[k]}
# (wtype, pass, max_cnt) -> rows per subgroup; must match w22l_cell_promoted / w22l_cell_rows_per_sg.
W22L = {
    ("IQ1_S", "gate_up", 1): 2, ("IQ1_S", "gate_up", 2): 4, ("IQ1_S", "gate_up", 3): 4, ("IQ1_S", "gate_up", 4): 4,
    ("IQ1_S", "down", 2): 4, ("IQ1_S", "down", 3): 4, ("IQ1_S", "down", 4): 4,
    ("IQ1_M", "gate_up", 1): 4, ("IQ1_M", "gate_up", 2): 4, ("IQ1_M", "gate_up", 3): 4, ("IQ1_M", "gate_up", 4): 4,
    ("IQ1_M", "down", 2): 4, ("IQ1_M", "down", 3): 4, ("IQ1_M", "down", 4): 4,
}
THRESHOLD = 1.05
MIN_M4 = 1.00
PREEXISTING = {"_ZTSN3b7026Dsv41GateUpClampHitsKernelILj11ELi3EEE"}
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
    env.update(ZE_AFFINITY_MASK=CARD, ONEAPI_DEVICE_SELECTOR="level_zero:0", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
               ZE_ENABLE_ALT_DRIVERS=str(NEO / "usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"),
               B70_PROF="0", LD_LIBRARY_PATH=os.pathsep.join(libs), **extra)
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
            wname = GGML_NAME.get(int(m.group(2)), m.group(2))
            pname = "gate_up" if m.group(1) == "GateUp" else "down"
            lean.add((wname, pname, int(m.group(3)), int(m.group(4))))
        if name in seen:
            continue
        seen.add(name)
        if problems and name in PREEXISTING and not m:
            print(f"ZEINFO_PREEXISTING kernel={name} {problems} (outside Wave-22M files)", flush=True)
        elif problems:
            bad.append(f"{name[:140]}: {problems}")
        elif m and wname not in ("IQ1_S", "IQ1_M"):
            print(f"ZEINFO lean={wname}/{pname} b={m.group(3)} R={m.group(4)} grf=128 simd=16 spill=0 "
                  f"priv=0 scratch=0 ptmb=0 slm={sizes.get('slm_size', 0)}", flush=True)
    if bad:
        raise AssertionError("kernels with spill/private/scratch/PTMB or wrong grf/simd:\n" + "\n".join(bad))
    want = {(w, p, b, r) for (w, p, b), r in W22H.items()}
    want |= {(w, p, b, r) for (w, p, b), r in W22L.items()}
    want |= {(w, p, b, r) for (w, p, b), r in W22M.items()}
    if lean != want:
        raise AssertionError(f"lean kernel set mismatch (dead or missing): missing={sorted(want - lean)} "
                             f"extra={sorted(lean - want)}")
    print(f"ZEINFO_PASS kernels={len(seen)} lean={len(lean)} w22m_new={len(NEW)} w22m_upgraded={len(UPGRADED)} "
          "dead_unpromoted=0 grf=128 simd=16 "
          "spill=0 private=0 scratch=0 per_thread_memory_buffers=0", flush=True)


def parse_abba(out, run_id):
    want = len(NEW) + 2 * len(UPGRADED)
    if f"ABBA_DONE run={run_id} cells={want} failures=0" not in out or "W22M_DEC_ABBA_PASS" not in out:
        raise AssertionError(f"ABBA process run={run_id} did not finish with expected {want} cells")
    speed = {}
    for tag, w, p, m, b, slots, ring, sp in re.findall(
            rf"^SPEEDUP run={run_id} cell=(new|upgraded|upgraded_m4) wtype=(\w+) pass=(gate_up|down) M=(\d) "
            r"hits=\d+ bucket=(\d+) slots=(\d+) ring_MiB=(\d+) A_us=[\d.]+ B_us=[\d.]+ SPEEDUP=([\d.]+)x "
            r"mismatches=0$", out, re.M):
        if int(slots) < 2 or int(ring) < 256:
            raise AssertionError(f"ABBA ring too small: {w} {p} slots={slots} ring={ring}")
        speed[(tag, w, p, int(b))] = float(sp)
    want_keys = {("new", *k) for k in NEW} | {(t, *k) for k in UPGRADED for t in ("upgraded", "upgraded_m4")}
    if set(speed) != want_keys:
        raise AssertionError(f"incomplete ABBA: missing={sorted(want_keys - set(speed))} "
                             f"extra={sorted(set(speed) - want_keys)}")
    return speed


class Wave22MR4LeanDecode(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22m-a-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22m_dec_host"
        host_asan = self.root / "w22m_dec_asan"
        jobs = {
            "bmg-g31": [ICPX, *FLAGS, *SYCL, *AOT, "-fsyntax-only", SOURCE],
            "xe-lpg": [ICPX, *FLAGS, *SYCL, "-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument",
                       "-Xs", "-device mtl-u", "-DB70_XE_LPG=1", "-Wno-unused-parameter", "-fsyntax-only", SOURCE],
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
                    print(f"[{key}] rc={proc.returncode}\n{out}", end="", flush=True)
                    failed.append(key)
                del running[key]
            if time.monotonic() - start > 300:
                for proc in running.values():
                    proc.terminate()
                self.fail(f"offline gates exceeded 300 s (width={width})")
            time.sleep(0.2)
        self.assertEqual(failed, [])
        for override in ({}, {W22M_FLAG: "0"}):
            e = dict(env, **override)
            for exe in (host, host_asan):
                out = run([exe], env=e, cwd=self.root, timeout=60)
                self.assertRegex(out, r"CPU W22M dec host checks=\d+ failures=0")
                self.assertIn(f"env_w22m={0 if override else 1} w22m_promoted={len(W22M)} "
                              f"w22m_r4={sum(1 for r in W22M.values() if r == 4)} w22m_new={len(NEW)} "
                              f"w22m_upgraded={len(UPGRADED)} w22h_promoted={len(W22H)} "
                              f"w22l_promoted={len(W22L)}", out)
        print(f"SYNTAX_PASS bmg-g31 + Xe-LPG(mtl-u) + host-only + g++/ASan/UBSan, host runs=4 (W22M=1,0) "
              f"width={width} wall={time.monotonic() - start:.1f}s", flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-4 AOT, .ze_info audit, 0-ULP parity, ABBA and journal (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        self.assertEqual(os.environ.get("ZE_AFFINITY_MASK", CARD), CARD, "Wave-22M Track A runs on Card 4 only")
        engine = subprocess.run(["pgrep", "-x", "b70_engine"], capture_output=True, text=True)
        self.assertNotEqual(engine.returncode, 0, f"b70_engine is running (pids {engine.stdout.split()})")
        exe = self.root / "w22m_dec"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=900)
        audit_aot(exe)
        cursor = journal_cursor()
        outputs = []
        try:
            for cmd, extra in ((["--gpu"], {}), (["--gpu"], {W22M_FLAG: "0"}),
                               (["--gpu-abba", "--run=1"], {}), (["--gpu-abba", "--run=2"], {})):
                outputs.append(run([exe, *cmd], env=card_env(self.root, **extra), cwd=self.root, timeout=600))
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        for out in outputs:
            self.assertIn(f"pci={CARD_PCI}", out)
            self.assertIn("affinity=4", out)
        lean = []
        for w, out in ((1, outputs[0]), (0, outputs[1])):
            m = re.search(rf"W22M_DEC_GPU_PASS w22m={w} .*lean_gu=(\d+) lean_dn=(\d+) .*cross=(\d+) failures=0", out)
            self.assertIsNotNone(m, f"parity W22M={w} did not pass")
            lean.append(int(m.group(1)) + int(m.group(2)))
        if NEW:
            self.assertGreater(lean[0], lean[1], "W22M=1 must launch the new cells that W22M=0 declines")
        r1 = parse_abba(outputs[2], 1)
        r2 = parse_abba(outputs[3], 2)
        for key in sorted(r1):
            s = (r1[key], r2[key])
            floor = MIN_M4 if key[0] == "upgraded_m4" else THRESHOLD
            r = W22M[key[1:]]
            print(f"W22M_CELL kind={key[0]} wtype={key[1]} pass={key[2]} bucket={key[3]} R={r} "
                  f"abba={s[0]:.4f}/{s[1]:.4f} min={min(s):.4f}x floor={floor}", flush=True)
            self.assertGreaterEqual(min(s), floor, f"{key} min={min(s):.4f}x < {floor}")
        print(f"W22M_DEC_ALL_PASS new={len(NEW)} upgraded={len(UPGRADED)} promoted={len(W22M)} new_gpu_faults=0",
              flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-4 AOT, .ze_info, 0-ULP parity, ABBA and journal need --gpu", flush=True)
    unittest.main(verbosity=2)
