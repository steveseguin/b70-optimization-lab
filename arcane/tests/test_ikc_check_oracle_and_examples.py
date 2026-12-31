# SPDX-License-Identifier: Apache-2.0
"""Tests for `ikc check-oracle` and the MIT-0 external consumer kit in examples/ikc/."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PYZ = ROOT / "ikc" / "ikc.pyz"
EXAMPLES = ROOT / "examples" / "ikc"
C99_SRC = EXAMPLES / "c99" / "ikc_consumer_example.c"
REF_INC = ROOT / "spec" / "ikc" / "reference"

ALL_ORACLES = (
    "q8_0_planar_gemv_exact_v0",
    "q8_0_planar_gemv_fp32_v0",
    "q8_0_planar_gemm_m1_8_v0",
    "xetile16_q4_k_gemv_fp32_v0",
)


def run_pyz(*args):
    return subprocess.run(
        [sys.executable, "-I", "-S", str(PYZ), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _find_compiler():
    if os.name != "nt":
        for cc in ("gcc", "clang"):
            found = shutil.which(cc)
            if found:
                return (cc, found)
        return None
    for cc in ("cl", "clang", "gcc"):
        found = shutil.which(cc)
        if found:
            return (cc, found)
    return None


def _compile_c99_consumer(tmpdir):
    comp = _find_compiler()
    if comp is None:
        return None
    kind, exe = comp
    out = Path(tmpdir) / ("ikc_consumer.exe" if os.name == "nt" else "ikc_consumer")
    if kind == "cl":
        obj = Path(tmpdir) / "ikc_consumer.obj"
        cmd = [
            exe, "/nologo", "/TC", "/W4", "/WX", "/O2",
            f"/I{REF_INC}", str(C99_SRC), f"/Fo{obj}", f"/Fe{out}",
        ]
    else:
        cmd = [
            exe, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{REF_INC}", str(C99_SRC), "-o", str(out),
        ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(f"failed to compile {C99_SRC} with {kind}:\n{res.stdout}\n{res.stderr}")
    return out


class TestIkcCheckOracle(unittest.TestCase):
    def test_list_oracles(self):
        res = run_pyz("check-oracle", "--list")
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["status"], "pass")
        ids = [o["oracle_id"] for o in data["oracles"]]
        for expected in ALL_ORACLES:
            self.assertIn(expected, ids)
        by_id = {o["oracle_id"]: o for o in data["oracles"]}
        self.assertEqual(by_id["q8_0_planar_gemv_exact_v0"]["contract_class"], "EXACT")
        self.assertEqual(by_id["q8_0_planar_gemv_exact_v0"]["tolerances"]["max_ulp"], 0)
        self.assertIsNotNone(by_id["q8_0_planar_gemm_m1_8_v0"]["tolerances"]["row_invariance"])

    def test_builtin_self_checks_json_and_human(self):
        for oracle_id in ALL_ORACLES:
            res_json = run_pyz("check-oracle", oracle_id, "--json")
            self.assertEqual(res_json.returncode, 0, f"{oracle_id}: {res_json.stdout}\n{res_json.stderr}")
            data = json.loads(res_json.stdout)
            self.assertTrue(data["ok"], oracle_id)
            self.assertEqual(data["source"], "builtin")
            self.assertTrue(all(c["ok"] for c in data["checks"]))

            res_human = run_pyz("check-oracle", "--oracle", oracle_id)
            self.assertEqual(res_human.returncode, 0, res_human.stderr)
            self.assertIn(f"PASS [{oracle_id}]", res_human.stdout)

    def test_cli_error_gates(self):
        for bad_args in (
            ("check-oracle",),
            ("check-oracle", "no_such_oracle_v99", "--json"),
            ("check-oracle", "--list", "q8_0_planar_gemv_exact_v0"),
            ("check-oracle", "q8_0_planar_gemv_exact_v0", "--oracle", "q8_0_planar_gemv_fp32_v0"),
            ("check-oracle", "q8_0_planar_gemv_exact_v0", "--timeout", "0"),
        ):
            res = run_pyz(*bad_args)
            self.assertEqual(res.returncode, 1, f"expected rc=1 for {bad_args}, got {res.returncode}")

    def test_negative_tamper_modes_fail_closed(self):
        runner_src = """
import math, struct, sys
from pathlib import Path

mode = sys.argv[1]
oracle_id, m, n, k, w_path, x_path, y_path = sys.argv[2:9]
M, N, K = int(m), int(n), int(k)

if mode == "exit7":
    sys.stderr.write("intentional runner failure\\n")
    sys.exit(7)
if mode == "nofile":
    sys.exit(0)
if mode == "short":
    Path(y_path).write_bytes(b"\\x00" * max(0, M * N * 4 - 4))
    sys.exit(0)
if mode == "oversize":
    Path(y_path).write_bytes(b"\\x00" * (M * N * 4 + 4))
    sys.exit(0)
if mode == "nan":
    Path(y_path).write_bytes(struct.pack(f"<{M*N}f", *([float("nan")] * (M * N))))
    sys.exit(0)

# Compute exact reference for q8_0-planar so we can apply targeted perturbations.
packed = Path(w_path).read_bytes()
acts = struct.unpack(f"<{M*K}f", Path(x_path).read_bytes())
qs_bytes = N * K
bpr = K // 32
out = []
for row_m in range(M):
    for row_n in range(N):
        acc = 0.0
        for b in range(bpr):
            scale = float(struct.unpack_from("<e", packed, qs_bytes + (row_n * bpr + b) * 2)[0])
            for i in range(32):
                q = struct.unpack_from("<b", packed, row_n * K + b * 32 + i)[0]
                acc += scale * float(q) * float(acts[row_m * K + b * 32 + i])
        out.append(struct.unpack("<f", struct.pack("<f", acc))[0])

if mode == "one_ulp":
    bits = struct.unpack("<I", struct.pack("<f", out[0]))[0]
    out[0] = struct.unpack("<f", struct.pack("<I", bits ^ 1))[0]
elif mode == "big_err":
    out[0] += 1.0
elif mode == "break_invariance":
    # Keep within FP64 tolerance (2e-3) while breaking M=1..8 row invariance (limit 1e-4).
    if M == 8:
        out[0] += 5e-4

Path(y_path).write_bytes(struct.pack(f"<{M*N}f", *out))
"""
        with tempfile.TemporaryDirectory(prefix="ikc-neg-") as tmp:
            script = Path(tmp) / "tamper_runner.py"
            script.write_text(runner_src, encoding="utf-8")

            cases = (
                ("exit7", "q8_0_planar_gemv_fp32_v0", "exited with 7"),
                ("nofile", "q8_0_planar_gemv_fp32_v0", "wrote no output file"),
                ("short", "q8_0_planar_gemv_fp32_v0", "expected"),
                ("oversize", "q8_0_planar_gemv_fp32_v0", "expected"),
                ("nan", "q8_0_planar_gemv_fp32_v0", "non-finite"),
                ("one_ulp", "q8_0_planar_gemv_exact_v0", "max_ulp"),
                ("big_err", "q8_0_planar_gemv_fp32_v0", "max_abs"),
                ("break_invariance", "q8_0_planar_gemm_m1_8_v0", "row invariance"),
            )
            for mode, oracle_id, needle in cases:
                cmd_str = f'"{sys.executable}" "{script}" {mode}'
                res = run_pyz("check-oracle", oracle_id, "--cmd", cmd_str, "--json")
                self.assertEqual(res.returncode, 1, f"{mode}: expected rc=1, got {res.returncode}\n{res.stdout}")
                data = json.loads(res.stdout)
                self.assertFalse(data["ok"], mode)
                self.assertEqual(data["status"], "fail", mode)
                joined = json.dumps(data)
                self.assertIn(needle, joined, f"{mode}: missing {needle!r} in {joined}")
                if mode == "break_invariance":
                    self.assertTrue(all(c["ok"] for c in data["checks"]))
                    self.assertFalse(data["invariance"]["ok"])


class TestIkcExamplesKit(unittest.TestCase):
    def test_examples_present_and_mit0_licensed(self):
        expected_files = (
            EXAMPLES / "README.md",
            EXAMPLES / "opencl" / "q8_0_planar_gemv.cl",
            EXAMPLES / "sycl" / "xetile16_gemv_ref.cpp",
            EXAMPLES / "c99" / "ikc_consumer_example.c",
            EXAMPLES / "github-actions-ikc.yml",
        )
        for path in expected_files:
            self.assertTrue(path.is_file(), f"missing example file: {path}")
            head = path.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("SPDX-License-Identifier: MIT-0", head, f"missing MIT-0 SPDX in {path}")
            body = path.read_text(encoding="utf-8")
            self.assertNotIn("arcane/include/", body, f"example must not depend on Arcane headers: {path}")

    def test_c99_consumer_live_check_layout_and_check_oracle(self):
        with tempfile.TemporaryDirectory(prefix="ikc-c99-e2e-") as tmp:
            exe = _compile_c99_consumer(tmp)
            if exe is None:
                self.skipTest("no C99 compiler (cl/gcc/clang) found on PATH")
            cmd_str = f'"{exe}"'
            for layout in ("q8_0-planar", "xetile16"):
                res = run_pyz("check-layout", layout, "--cmd", cmd_str)
                self.assertEqual(res.returncode, 0, f"check-layout {layout} failed:\n{res.stdout}\n{res.stderr}")
                data = json.loads(res.stdout)
                self.assertTrue(data["ok"], layout)
                self.assertEqual(data["source"], "command")

            for oracle_id in ALL_ORACLES:
                res = run_pyz("check-oracle", oracle_id, "--cmd", cmd_str, "--json")
                self.assertEqual(res.returncode, 0, f"check-oracle {oracle_id} failed:\n{res.stdout}\n{res.stderr}")
                data = json.loads(res.stdout)
                self.assertTrue(data["ok"], oracle_id)
                self.assertEqual(data["source"], "command")
                if oracle_id == "q8_0_planar_gemv_exact_v0":
                    self.assertEqual(data["checks"][0]["metrics"]["max_ulp"], 0)
                if oracle_id == "q8_0_planar_gemm_m1_8_v0":
                    self.assertTrue(data["invariance"]["ok"])
                    self.assertEqual(data["invariance"]["max_abs"], 0.0)


if __name__ == "__main__":
    unittest.main()
