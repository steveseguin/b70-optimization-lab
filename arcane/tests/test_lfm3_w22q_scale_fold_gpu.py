#!/usr/bin/env python3
"""Wave-22Q / Issue #216: offline checks and Card-5 0-ULP/A-B-B-A gate for LFM3 scale folding."""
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
HEADER = MODELS / "lfm3_scale_fold.hpp"
LFM3_TU = MODELS / "lfm3_tu.cpp"
ICPX = shutil.which("icpx") or "/opt/intel/oneapi/compiler/latest/bin/icpx"
SCRATCH = (Path("/mnt/fast-ai/tmp/w22q_b") if os.access("/mnt/fast-ai/tmp", os.W_OK)
           else Path(tempfile.gettempdir()) / "w22q_b")
NEO = Path("/mnt/fast-ai/neo-26.44/root")
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *include_flags(), f"-I{MODELS}"]
SYCL = ["-fsycl", "-Wno-overriding-option", "-fp-model=precise", "-ffp-contract=off",
        "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
        "-fsycl-device-code-split=per_source"]
AOT = ["-fsycl-targets=spir64_gen", "-Wno-unused-command-line-argument", "-Xs", "-device bmg-g31"]
FAULTS = re.compile(r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|"
                    r"job timed out|timed out job|job timeout", re.I)
MS = (1, 32, 128, 256)
KINDS = ("output", "gate")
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
    env.pop("B70_LFM3_SCALE_FOLD", None)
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
    names = set()
    for block in re.split(rb"\n  - name:\s*", data)[1:]:
        name = block.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if "lfm3_scale_fold_detail" not in name and "W22QBaseline" not in name:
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
    if len(names) != 5:
        raise AssertionError(f"expected 5 scale-fold/baseline .ze_info entries, found {len(names)}")


def parse_bench(out, kind, arm):
    rows = {int(m): (float(p50), float(p95), int(launches)) for m, p50, p95, launches in
            re.findall(rf"^BENCH kind={kind} arm={arm} M=(\d+) cold_us=[\d.]+ p50_us=([\d.]+) "
                       rf"p95_us=([\d.]+) launches=(\d+)$", out, re.M)}
    if sorted(rows) != sorted(MS):
        raise AssertionError(f"incomplete benchmark for {kind} arm {arm}")
    expected = {"output": (48, 24), "gate": (22, 11)}[kind][arm]
    if any(v[2] != expected for v in rows.values()):
        raise AssertionError(f"wrong launch count for {kind} arm {arm}")
    return rows


class Wave22QScaleFold(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix="w22q-b-", dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_source_contract(self):
        graph = GRAPH.read_text()
        header = HEADER.read_text()
        test = SOURCE.read_text()
        self.assertIn('#include "lfm3_scale_fold.hpp"', graph)
        self.assertIn("static const bool scale_fold = lfm3_scale_fold_env_enabled();", graph)
        self.assertIn("lw.is_conv ? lw.sconv_out : lw.swo", graph)
        self.assertIn("cfg.head_dim, lw.s_head_gate", graph)
        self.assertIn("const float scaled = scale_preserving_unit(row[i], scale);", header)
        self.assertIn("const float z = scale_preserving_unit(z0, s_gate);", header)
        self.assertIn("return (scale == 1.0f) ? x : x * scale;", header)
        self.assertNotIn('#include "xe2_gemv.hpp"', test)
        self.assertEqual(graph.count("launch_lfm3_post_norm_residual_fold("), 1)
        self.assertEqual(graph.count("launch_lfm3_attention_gate_fold("), 1)
        print("SOURCE_CONTRACT gate=B70_LFM3_SCALE_FOLD separate_rounding=1 no_Lfm3Graph_fields=1", flush=True)

    def test_offline(self):
        env = scratch_env(self.root)
        host = self.root / "w22q_scale_fold_host"
        san = self.root / "w22q_scale_fold_san"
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
        for key, cmd in jobs.items():
            print(f"OFFLINE_COMPILE job={key}", flush=True)
            run(cmd, env=env, cwd=self.root, timeout=900)
        for override, expect_enabled in (
            ({}, 1),
            ({"B70_LFM3_SCALE_FOLD": "0"}, 0),
            ({"B70_LFM3_SCALE_FOLD": "1"}, 1),
            ({"B70_LFM3_SCALE_FOLD": ""}, 1),
            ({"B70_LFM3_SCALE_FOLD": "off"}, 0),
        ):
            child = dict(env)
            child.update(override)
            out = run([host], env=child, cwd=self.root, timeout=300)
            self.assertIn("failures=0 memcmp=0", out)
            self.assertIn(f"enabled={expect_enabled}", out)
        out = run([san], env=env, cwd=self.root, timeout=900)
        self.assertIn("failures=0 memcmp=0", out)
        print(f"OFFLINE_PASS bmg-g31 xe-lpg lfm3_tu host-only ASan-UBSan wall={time.monotonic() - start:.1f}s",
              flush=True)

    @unittest.skipUnless(GPU, "SKIPPED Card-5 AOT, .ze_info, 0-ULP parity and fresh-process A/B/B/A (use --gpu)")
    def test_gpu(self):
        self.assertTrue(NEO.is_dir(), f"missing NEO 26.44 at {NEO}")
        exe = self.root / "w22q_scale_fold"
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, "-o", exe], env=scratch_env(self.root), cwd=self.root, timeout=900)
        audit_aot(exe)
        cursor = journal_cursor()
        faults = []
        try:
            parity = run([exe, "--gpu-parity"], env=card_env(self.root), cwd=self.root, timeout=900)
            self.assertIn("pci=0000:e3:00.0", parity)
            self.assertIn("OUTPUT_PARITY cases=24 memcmp=0 max_ulp_diff=0 norm_and_no_norm=1", parity)
            self.assertIn("GATE_PARITY cases=12 memcmp=0 max_ulp_diff=0 scratch_unchanged=1", parity)
            minima = {}
            for kind in KINDS:
                runs = {0: [], 1: []}
                for arm in (0, 1, 1, 0):
                    out = run([exe, "--gpu-bench", kind, str(arm)], env=card_env(self.root),
                              cwd=self.root, timeout=300)
                    self.assertIn("pci=0000:e3:00.0", out)
                    runs[arm].append(parse_bench(out, kind, arm))
                for M in MS:
                    old = [r[M] for r in runs[0]]
                    new = [r[M] for r in runs[1]]
                    pairs = [old[k][0] / new[k][0] for k in range(2)]
                    mean_old = sum(v[0] for v in old) / 2
                    mean_new = sum(v[0] for v in new) / 2
                    print(f"ABBA kind={kind} M={M} baseline_p50={mean_old:.3f}us fused_p50={mean_new:.3f}us "
                          f"speedup={mean_old / mean_new:.4f}x pairs={pairs[0]:.4f}x,{pairs[1]:.4f}x "
                          f"p95={sum(v[1] for v in old) / 2:.3f}->{sum(v[1] for v in new) / 2:.3f}us "
                          f"launches={old[0][2]}->{new[0][2]}", flush=True)
                    self.assertGreaterEqual(min(pairs), 0.98, f"{kind} fusion regressed at M={M}")
                    minima[kind, M] = min(pairs)
            print(f"SCALE_FOLD_GO default=1 output_min={min(minima['output', m] for m in MS):.4f}x "
                  f"gate_min={min(minima['gate', m] for m in MS):.4f}x", flush=True)
        finally:
            faults = [line for line in journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
            print(f"NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])
        print("W22Q_SCALE_FOLD_ALL_PASS new_gpu_faults=0", flush=True)


if __name__ == "__main__":
    if not GPU:
        print("SKIPPED GPU stage: Card-5 AOT, .ze_info, parity and A/B/B/A need --gpu", flush=True)
    unittest.main(verbosity=2)
