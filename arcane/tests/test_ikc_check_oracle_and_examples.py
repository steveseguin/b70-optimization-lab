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
    "xetile16_q4_0_gemv_fp32_v0",
    "xetile16_q6_k_gemv_fp32_v0",
    "xetile16_mxfp8_gemv_fp32_v0",
    "xetile16_iq4_xs_gemv_fp32_v0",
)

BLUEPRINTS = (
    ROOT / "spec" / "ikc" / "blueprints" / "qwen4_gdn_moe_v0.md",
    ROOT / "spec" / "ikc" / "blueprints" / "minicpmo_vision_bicubic_v0.md",
    ROOT / "spec" / "ikc" / "blueprints" / "deepseek_v4_mla_v0.md",
    ROOT / "spec" / "ikc" / "blueprints" / "gemma4_ple_swa_v0.md",
)


def run_pyz(*args, input_text=None):
    return subprocess.run(
        [sys.executable, "-I", "-S", str(PYZ), *args],
        cwd=ROOT,
        input=input_text,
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
            EXAMPLES / "vulkan" / "q8_0_planar_gemv.comp",
            EXAMPLES / "sycl" / "xetile16_gemv_ref.cpp",
            EXAMPLES / "cuda" / "xetile16_q4_k_gemv.cu",
            EXAMPLES / "metal" / "q8_0_planar_gemv.metal",
            EXAMPLES / "c99" / "ikc_consumer_example.c",
            EXAMPLES / "github-actions-ikc.yml",
        )
        for path in expected_files:
            self.assertTrue(path.is_file(), f"missing example file: {path}")
            head = path.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("SPDX-License-Identifier: MIT-0", head, f"missing MIT-0 SPDX in {path}")
            body = path.read_text(encoding="utf-8")
            self.assertNotIn("arcane/include/", body, f"example must not depend on Arcane headers: {path}")
        vk_src = (EXAMPLES / "vulkan" / "q8_0_planar_gemv.comp").read_text(encoding="utf-8")
        self.assertIn("#version 450", vk_src)
        self.assertIn("unpackHalf2x16", vk_src)
        self.assertNotIn("#extension", vk_src)
        cu_src = (EXAMPLES / "cuda" / "xetile16_q4_k_gemv.cu").read_text(encoding="utf-8")
        self.assertIn("__global__ void ikc_xetile16_q4_k_gemv_f32", cu_src)
        self.assertIn("__HIP_PLATFORM_AMD__", cu_src)
        metal_src = (EXAMPLES / "metal" / "q8_0_planar_gemv.metal").read_text(encoding="utf-8")
        self.assertIn("#include <metal_stdlib>", metal_src)
        self.assertIn("kernel void ikc_q8_0_planar_gemv_f32", metal_src)
        self.assertIn("simd_sum(", metal_src)
        self.assertIn("uint(params.K) >> 5", metal_src)
        self.assertIn("qs + ulong(row) * ulong(params.K)", metal_src)
        self.assertIn("scales + ulong(row) * ulong(blocks_per_row)", metal_src)
        self.assertEqual(metal_src.count("{"), metal_src.count("}"))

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
                if layout == "xetile16":
                    checked_types = {c["type"] for c in data["checks"]}
                    for flagship_type in ("Q4_0", "Q6_K", "MXFP8", "Q4_K", "MXFP4"):
                        self.assertIn(flagship_type, checked_types)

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

            # One-command `ikc.pyz verify --cmd` runs all 2 layouts + all 8 oracles in a single pass.
            res_verify_txt = run_pyz("verify", "--cmd", cmd_str)
            self.assertEqual(res_verify_txt.returncode, 0, res_verify_txt.stdout + res_verify_txt.stderr)
            self.assertIn("PASS [ikc verify] 10/10 gates passed (2/2 layouts, 8/8 oracles)", res_verify_txt.stdout)
            self.assertIn("xetile16_iq4_xs_gemv_fp32_v0", res_verify_txt.stdout)

            res_verify_json = run_pyz("verify", "--cmd", cmd_str, "--json")
            self.assertEqual(res_verify_json.returncode, 0, res_verify_json.stdout + res_verify_json.stderr)
            vdata = json.loads(res_verify_json.stdout)
            self.assertTrue(vdata["ok"])
            self.assertEqual(vdata["mode"], "runner")
            self.assertEqual(vdata["summary"]["total"], 10)
            self.assertEqual(vdata["summary"]["passed"], 10)
            self.assertEqual(vdata["summary"]["failed"], 0)
            self.assertEqual(vdata["summary"]["layouts_passed"], 2)
            self.assertEqual(vdata["summary"]["oracles_passed"], 8)

    def test_verify_cmd_fail_closed_and_cli_validation(self):
        with tempfile.TemporaryDirectory(prefix="ikc-verify-neg-") as tmp:
            bad = Path(tmp) / "fail_runner.py"
            bad.write_text("import sys; sys.exit(3)\n", encoding="utf-8")
            cmd_str = f'"{sys.executable}" "{bad}"'
            res_txt = run_pyz("verify", "--cmd", cmd_str)
            self.assertEqual(res_txt.returncode, 1, res_txt.stdout + res_txt.stderr)
            self.assertIn("FAIL [ikc verify] 0/10 gates passed", res_txt.stdout)
            res_json = run_pyz("verify", "--cmd", cmd_str, "--json")
            self.assertEqual(res_json.returncode, 1)
            data = json.loads(res_json.stdout)
            self.assertFalse(data["ok"])
            self.assertEqual(data["summary"]["failed"], 10)

            dummy_receipt = Path(tmp) / "receipt.json"
            dummy_receipt.write_text("{}", encoding="utf-8")
            for bad_args in (
                ("verify",),
                ("verify", str(dummy_receipt), "--cmd", cmd_str),
                ("verify", "--cmd", cmd_str, "--plan-sha256", "0" * 64),
                ("verify", "--cmd", cmd_str, "--timeout", "0"),
            ):
                r = run_pyz(*bad_args)
                self.assertEqual(r.returncode, 1, f"expected rc=1 for {bad_args}, got {r.returncode}")


class TestIkcScanCompilerLog(unittest.TestCase):
    def test_scan_log_file_and_stdin_clean_warn_spill_and_sarif(self):
        clean_log = (
            "Compilation from IR - skipping loading of FCL\n"
            "Kernel gemv_q6_k_tiled: SIMD16, 128 GRFs, spill_fill_bytes=0, scratch_size=0\n"
            "Build succeeded.\n"
        )
        scratch_log = (
            "Compilation from IR - skipping loading of FCL\n"
            "Kernel gdn_recurrence: SIMD16, 128 GRFs, spill_bytes=0, scratch_size=2048\n"
            "Build succeeded.\n"
        )
        spill_log = (
            "Compilation from IR - skipping loading of FCL\n"
            "warning: kernel 'mla_decode_bad' spilled around 128 bytes (SIMD16, GRF=256)\n"
            "Build succeeded.\n"
        )
        icpx_err_log = (
            "icpx: compiling device kernel\n"
            "error: invalid register bank conflict\n"
            "llvm-foreach: ocloc failed with exit code 255\n"
        )
        missing_sentinel_log = (
            "Kernel gemv_q4_0: SIMD16, 128 GRFs, spill_bytes=0\n"
        )

        with tempfile.TemporaryDirectory(prefix="ikc-scan-log-") as tmp:
            tdir = Path(tmp)
            # 1) Clean file -> PASS + empty SARIF
            clean_p = tdir / "clean.log"
            clean_sarif = tdir / "clean.sarif"
            clean_p.write_text(clean_log, encoding="utf-8")
            res = run_pyz("scan", "--log", str(clean_p), "--profile", "intel-xe", "--sarif", str(clean_sarif), "--json")
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            row = json.loads(res.stdout)
            self.assertEqual(row["status"], "pass")
            self.assertEqual(row["spills"], 0)
            self.assertEqual(row["scratch_warnings"], 0)
            self.assertEqual(row["kernels"][0]["name"], "gemv_q6_k_tiled")
            self.assertEqual(row["kernels"][0]["grf_count"], 128)
            self.assertEqual(row["kernels"][0]["simd_size"], 16)
            sarif = json.loads(clean_sarif.read_text(encoding="utf-8"))
            self.assertEqual(sarif["runs"][0]["results"], [])

            # 2) Clean piped via stdin ('--log -') -> PASS
            res_stdin = run_pyz("scan", "--log", "-", "--profile", "intel-xe", input_text=clean_log)
            self.assertEqual(res_stdin.returncode, 0, res_stdin.stdout + res_stdin.stderr)
            self.assertTrue(res_stdin.stdout.startswith("PASS [intel-xe]"), res_stdin.stdout)
            self.assertIn("(stdin)", res_stdin.stdout)

            # 3) Scratch-only via stdin -> WARN (rc=0) + SARIF warning with line number
            warn_sarif = tdir / "warn.sarif"
            res_warn = run_pyz(
                "scan", "--log", "-", "--profile", "intel-xe", "--sarif", str(warn_sarif), "--json",
                input_text=scratch_log,
            )
            self.assertEqual(res_warn.returncode, 0, res_warn.stdout + res_warn.stderr)
            wrow = json.loads(res_warn.stdout)
            self.assertEqual(wrow["status"], "warn")
            self.assertEqual(wrow["spills"], 0)
            self.assertEqual(wrow["scratch_warnings"], 1)
            wsarif = json.loads(warn_sarif.read_text(encoding="utf-8"))
            self.assertEqual(wsarif["runs"][0]["results"][0]["level"], "warning")
            self.assertEqual(
                wsarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"], 2
            )

            # 4) Spill via stdin -> FAIL (rc=1) + SARIF error with line number
            spill_sarif = tdir / "spill.sarif"
            res_spill = run_pyz(
                "scan", "--log", "-", "--profile", "intel-xe", "--sarif", str(spill_sarif), "--json",
                input_text=spill_log,
            )
            self.assertEqual(res_spill.returncode, 1, res_spill.stdout + res_spill.stderr)
            srow = json.loads(res_spill.stdout)
            self.assertEqual(srow["status"], "fail")
            self.assertEqual(srow["spills"], 1)
            self.assertEqual(srow["kernels"][0]["name"], "mla_decode_bad")
            self.assertEqual(srow["kernels"][0]["spill_bytes"], 128)
            ssarif = json.loads(spill_sarif.read_text(encoding="utf-8"))
            self.assertEqual(ssarif["runs"][0]["results"][0]["level"], "error")
            self.assertEqual(
                ssarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
                "stdin",
            )
            self.assertEqual(
                ssarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"], 2
            )

            # 5) Compiler error log -> FAIL (rc=1)
            res_err = run_pyz("scan", "--log", "-", "--profile", "intel-xe", "--json", input_text=icpx_err_log)
            self.assertEqual(res_err.returncode, 1, res_err.stdout + res_err.stderr)
            self.assertEqual(json.loads(res_err.stdout)["status"], "fail")

            # 6) Missing sentinel without --exit-code 0 -> fail closed (rc=1); with --exit-code 0 -> PASS
            res_nosent = run_pyz("scan", "--log", "-", "--profile", "intel-xe", "--json", input_text=missing_sentinel_log)
            self.assertEqual(res_nosent.returncode, 1, res_nosent.stdout + res_nosent.stderr)
            res_ec0 = run_pyz(
                "scan", "--log", "-", "--profile", "intel-xe", "--exit-code", "0", "--json",
                input_text=missing_sentinel_log,
            )
            self.assertEqual(res_ec0.returncode, 0, res_ec0.stdout + res_ec0.stderr)
            self.assertEqual(json.loads(res_ec0.stdout)["status"], "pass")

            # 7) Non-zero --exit-code -> fail closed (rc=1)
            res_ec2 = run_pyz(
                "scan", "--log", "-", "--profile", "intel-xe", "--exit-code", "2", "--json",
                input_text=clean_log,
            )
            self.assertEqual(res_ec2.returncode, 1, res_ec2.stdout + res_ec2.stderr)

            # 8) Binary blob passed to --log -> unsupported (rc=5)
            bin_p = tdir / "kernel.elf"
            bin_p.write_bytes(b"\x7fELF" + b"\x00" * 64)
            res_bin = run_pyz("scan", "--log", str(bin_p), "--profile", "intel-xe", "--json")
            self.assertEqual(res_bin.returncode, 5, res_bin.stdout + res_bin.stderr)
            self.assertEqual(json.loads(res_bin.stdout)["status"], "unsupported")

            # 9) CLI conflict: both positional artifact and --log -> rc=1
            res_both = run_pyz("scan", str(clean_p), "--log", str(clean_p))
            self.assertEqual(res_both.returncode, 1)

            # 10) CLI missing both positional artifact and --log -> rc=1
            res_none = run_pyz("scan")
            self.assertEqual(res_none.returncode, 1)

    def test_scan_log_real_oneapi_2026_3_ocloc_and_icpx_formats(self):
        # Verbatim Intel oneAPI 2026.3.0 (ocloc 32.0.101.9261 / 26.48) clean & RetryManager spill output
        ocloc_2026_3_clean = (
            "32.0.101.9261 (26.48)\n"
            "Build succeeded.\n"
        )
        ocloc_2026_3_spill = (
            "\n"
            "[bmg_g31] warning: in kernel 'cl30_spill_20263': [RetryManager] Start recompilation of the kernel\n"
            "\n"
            "[bmg_g31] warning: in kernel 'cl30_spill_20263': compiled SIMD32 allocated 128 regs and spilled around 528\n"
            "\n"
            "Build succeeded.\n"
        )
        icpx_2026_3_clean = (
            "Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0.20261206\n"
            "ocloc exit code: 0\n"
        )
        icpx_2026_3_spill = (
            "Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0.20261206\n"
            "[bmg_g31] warning: in kernel 'xetile16_iq4_xs_gemv': compiled SIMD16 allocated 256 regs and spilled around 64\n"
            "Build succeeded.\n"
        )

        r_clean = run_pyz("scan", "--log", "-", "--profile", "intel-xe", "--json", input_text=ocloc_2026_3_clean)
        self.assertEqual(r_clean.returncode, 0, r_clean.stdout + r_clean.stderr)
        self.assertEqual(json.loads(r_clean.stdout)["status"], "pass")

        r_spill = run_pyz("scan", "--log", "-", "--profile", "intel-xe", "--json", input_text=ocloc_2026_3_spill)
        self.assertEqual(r_spill.returncode, 1, r_spill.stdout + r_spill.stderr)
        srow = json.loads(r_spill.stdout)
        self.assertEqual(srow["status"], "fail")
        self.assertEqual(srow["spills"], 1)
        self.assertEqual(srow["kernels"][0]["name"], "cl30_spill_20263")
        self.assertEqual(srow["kernels"][0]["simd_size"], 32)
        self.assertEqual(srow["kernels"][0]["grf_count"], 128)
        self.assertEqual(srow["kernels"][0]["spill_bytes"], 528)

        r_icpx_ok = run_pyz("scan", "--log", "-", "--profile", "intel-xe", "--json", input_text=icpx_2026_3_clean)
        self.assertEqual(r_icpx_ok.returncode, 0, r_icpx_ok.stdout + r_icpx_ok.stderr)
        self.assertEqual(json.loads(r_icpx_ok.stdout)["status"], "pass")

        r_icpx_spill = run_pyz("scan", "--log", "-", "--profile", "intel-xe", "--json", input_text=icpx_2026_3_spill)
        self.assertEqual(r_icpx_spill.returncode, 1, r_icpx_spill.stdout + r_icpx_spill.stderr)
        irow = json.loads(r_icpx_spill.stdout)
        self.assertEqual(irow["kernels"][0]["name"], "xetile16_iq4_xs_gemv")
        self.assertEqual(irow["kernels"][0]["simd_size"], 16)
        self.assertEqual(irow["kernels"][0]["grf_count"], 256)
        self.assertEqual(irow["kernels"][0]["spill_bytes"], 64)


class TestIkcFlagshipBlueprints(unittest.TestCase):
    def test_blueprints_present_mit0_and_vendor_neutral(self):
        policy = json.loads((ROOT / "tools" / "ikc" / "bindings" / "lint_policy.json").read_text(encoding="utf-8"))
        banned = [t.lower() for t in policy["tokens"]]
        for path in BLUEPRINTS:
            self.assertTrue(path.is_file(), f"missing blueprint: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: MIT-0", text.splitlines()[0], str(path))
            lower = text.lower()
            for token in banned:
                self.assertNotIn(token, lower, f"banned vendor token {token!r} found in {path}")


if __name__ == "__main__":
    unittest.main()
