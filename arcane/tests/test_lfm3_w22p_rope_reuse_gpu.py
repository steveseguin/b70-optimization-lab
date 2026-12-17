#!/usr/bin/env python3
"""Wave-22P / Issue #214: offline and Card-5 LFM3 RoPE angle-reuse gate (Arm 0 split, Arm 1 fused, Arm 2 tables)."""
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
GRAPH = MODELS / "lfm3_graph.hpp"
HEADER = MODELS / "lfm3_rope_reuse.hpp"
LFM3_TU = MODELS / "lfm3_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = (Path("/mnt/fast-ai/tmp/w22p_b") if os.access("/mnt/fast-ai/tmp", os.W_OK)
           else Path(tempfile.gettempdir()) / "w22p_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
        "-fsycl-device-code-split=per_source"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
MS = (1, 7, 32, 255, 256)
GPU = "--gpu" in sys.argv
if GPU:
    sys.argv.remove("--gpu")
sys.argv = [a for a in sys.argv if a != "--check"]


def run(cmd, env=None, cwd=None, timeout=600):
    out = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(out.stdout, end="", flush=True)
    out.check_returncode()
    return out.stdout


def scratch_env(directory):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    env.pop("B70_LFM3_ROPE_REUSE", None)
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


def kernel_body(text, name):
    start = text.index(f"struct {name} {{")
    body = text[text.index("void operator()", start):]
    depth, end = 0, 0
    for k, ch in enumerate(body):
        depth += ch == "{"
        depth -= ch == "}"
        if ch == "}" and depth == 0:
            end = k + 1
            break
    return body[:end]


def audit_aot(exe):
    data = Path(exe).read_bytes()
    names = set()
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if not any(k in name for k in ("Lfm3RopeQk", "Lfm3RopeTable", "W22PArm0Rope")):  # incl. QkReg<16,4>/<32,8>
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
        names.add(name)
        print(f"ZEINFO kernel={name[:110]} grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0", flush=True)
    if len(names) < 6:
        raise AssertionError(f"expected 6 RoPE .ze_info entries (arm0, qk, qkreg x2, table, apply), found {len(names)}")


def parse_bench(out, arm):
    rows = {int(m): (float(c), float(w)) for m, c, w in
            re.findall(rf"^BENCH arm={arm} M=(\d+) cold_us=([\d.]+) warm_us=([\d.]+) launches=\d+$", out, re.M)}
    if sorted(rows) != sorted(MS):
        raise AssertionError(f"incomplete benchmark for arm {arm}")
    return rows


class Wave22PRopeReuse(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22p-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_source_contract(self):
        graph = GRAPH.read_text()
        test = SOURCE.read_text()
        header = HEADER.read_text()
        # Arm 0 in the test is a byte-identical copy of the production RopeKernel body.
        self.assertEqual(kernel_body(graph, "RopeKernel"), kernel_body(test, "W22PArm0RopeKernel"))
        self.assertIn('#include "lfm3_rope_reuse.hpp"', graph)
        self.assertIn("static const bool rope_reuse = lfm3_rope_reuse_env_enabled();", graph)
        self.assertIn("launch_lfm3_rope_qk(dev->q, d_q, d_k, M, cfg.n_heads, kv_heads, cfg.head_dim, cur_pos,",
                      graph)
        self.assertEqual(graph.count("lfm3_detail::launch_rope("), 2, "legacy split path kept for =0")
        self.assertIn("inline constexpr bool kLfm3RopeReuseDefault = true;", header)
        # Inactive lanes return before any load/store of the head data in every new kernel.
        for name in ("Lfm3RopeQkKernel", "Lfm3RopeQkRegKernel", "Lfm3RopeTableKernel", "Lfm3RopeTableApplyKernel"):
            body = kernel_body(header, name)
            first_touch = min(k for k in (body.find(t) for t in ("const float c", "q0[h] = pq", "cs[2 * g]", "p[i]")) if k >= 0)
            self.assertLess(body.index("kLfm3RopeInactive) return;"), first_touch, name)
        print("SOURCE_CONTRACT arm0_body_identical=1 gate=B70_LFM3_ROPE_REUSE default=1", flush=True)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22p_rope_host"
        san = self.root / "w22p_rope_san"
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
                out, _ = proc.communicate(timeout=900)
                if proc.returncode:
                    print(out, end="", flush=True)
                    failed.append(key)
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        self.assertEqual(failed, [])
        for override in ({}, {"B70_LFM3_ROPE_REUSE": "0"}, {"B70_LFM3_ROPE_REUSE": "1"},
                         {"B70_LFM3_ROPE_REUSE": ""}, {"B70_LFM3_ROPE_REUSE": "off"}):
            child = dict(env)
            child.update(override)
            out = run([host], env=child, cwd=self.root, timeout=300)
            self.assertIn("failures=0", out)
            self.assertIn("memcmp=0 max_ulp_diff=0 lfm3_groups=2 override_groups=3 table_bytes_m256=262144", out)
            self.assertIn("env_default=1", out)
        out = run([san], env=env, cwd=self.root, timeout=900)
        self.assertIn("failures=0", out)
        print(f"OFFLINE_PASS bmg-g31 xe-lpg lfm3_tu host-only ASan-UBSan wall={time.monotonic() - start:.1f}s",
              flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-5 AOT, .ze_info, 0-ULP three-arm parity and A/B/C/C/B/A bench "
                              "(use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        exe = self.root / "w22p_rope"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=900)
        audit_aot(exe)
        cursor = journal_cursor()
        faults = []
        try:
            parity = run([exe, "--gpu-parity"], env=card_env(self.root), cwd=self.root, timeout=900)
            self.assertIn("pci=0000:e3:00.0", parity)
            self.assertIn("PARITY override=0 groups=2", parity)
            self.assertIn("PARITY override=1 groups=3", parity)
            self.assertIn("W22P_ROPE_REUSE_PARITY cases=1080", parity)
            self.assertIn("memcmp=0 max_ulp_diff=0", parity)
            runs = {0: [], 1: [], 2: []}
            for arm in (0, 1, 2, 2, 1, 0):  # arm 3 (generic loop form) is measurement-only
                out = run([exe, "--gpu-bench", str(arm)], env=card_env(self.root), cwd=self.root, timeout=300)
                self.assertIn("pci=0000:e3:00.0", out)
                runs[arm].append(parse_bench(out, arm))
            for M in MS:
                warm = {a: [r[M][1] for r in runs[a]] for a in runs}
                cold = {a: sum(r[M][0] for r in runs[a]) / 2 for a in runs}
                w = {a: sum(v) / 2 for a, v in warm.items()}
                p10 = [warm[0][k] / warm[1][k] for k in range(2)]
                p21 = [warm[2][k] / warm[1][k] for k in range(2)]
                print(f"ABBA M={M} warm_us arm0={w[0]:.3f} arm1={w[1]:.3f} arm2={w[2]:.3f} "
                      f"arm1_vs_arm0={w[0] / w[1]:.4f}x pairs={p10[0]:.4f}x,{p10[1]:.4f}x "
                      f"arm1_vs_arm2={w[2] / w[1]:.4f}x pairs={p21[0]:.4f}x,{p21[1]:.4f}x "
                      f"cold_us arm0={cold[0]:.1f} arm1={cold[1]:.1f} arm2={cold[2]:.1f}", flush=True)
                # GO gate for the default: Arm 1 never slower than Arm 0 beyond noise in either fresh pair.
                self.assertGreaterEqual(min(p10), 0.98, f"Arm 1 slower than Arm 0 at M={M}")
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        print("W22P_ROPE_REUSE_ALL_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, .ze_info, three-arm parity and bench need --gpu", flush=True)
    unittest.main(verbosity=2)
