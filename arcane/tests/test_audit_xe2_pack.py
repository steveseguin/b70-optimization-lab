#!/usr/bin/env python3
"""Unit tests for tools/audit_xe2_pack.py (Xe2 pack / .ze_info / SPIR-V auditor)."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools" / "audit_xe2_pack.py"
FIXTURES_DIR = REPO_ROOT / "arcane" / "tests" / "fixtures" / "opencl_ocloc_26_44"

if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import audit_xe2_pack as axp  # noqa: E402


def _make_spv(instructions: list[tuple[int, list[int]]], endian: str = "<", version: int = 0x00010300) -> bytes:
    words = [0x07230203, version, 0x00000000, 32, 0]
    for opcode, operands in instructions:
        words.append(((1 + len(operands)) << 16) | (opcode & 0xFFFF))
        words.extend(operands)
    return struct.pack(f"{endian}{len(words)}I", *words)


class TestGrfAndWorkgroupRules(unittest.TestCase):
    def test_grf_256_wg_512_passes(self) -> None:
        rec = {"name": "gemm_ok", "grf": 256, "wg_size": 512, "simd_wg": "simd32_wg512", "spill_mem_used": 0, "scratch_size": 0, "private_mem_size": 0}
        self.assertEqual(axp.audit_kernel_record(rec), [])

    def test_grf_256_wg_over_512_fails(self) -> None:
        for key, val in (
            ("max_work_group_size", 513),
            ("wg_size", 1024),
            ("simd_wg", "simd32_wg1024"),
            ("reqd_work_group_size", [16, 16, 4]),
            ("work_group_size", "32x32"),
        ):
            with self.subTest(key=key, val=val):
                rec = {"name": "bad_k", "grf_count": 256, key: val}
                findings = axp.audit_kernel_record(rec)
                self.assertIn("xe2/grf256-wg-limit", {f["rule_id"] for f in findings})

    def test_grf_mode_large_enforces_wg_limit(self) -> None:
        bad = {"name": "large_bad", "execution_env": {"grf_mode": "large"}, "user_attributes": {"reqd_work_group_size": [16, 16, 4]}}
        ok = {"name": "large_ok", "execution_env": {"grf_mode": "large"}, "user_attributes": {"reqd_work_group_size": [16, 16, 2]}}
        self.assertIn("xe2/grf256-wg-limit", {f["rule_id"] for f in axp.audit_kernel_record(bad)})
        self.assertEqual(axp.audit_kernel_record(ok), [])

    def test_grf_128_allows_wg_1024(self) -> None:
        rec = {"name": "small_grf", "grf": 128, "max_work_group_size": 1024}
        self.assertEqual(axp.audit_kernel_record(rec), [])

    def test_grf_over_256_or_invalid_fails(self) -> None:
        for bad_val in (257, 512, 0, -1, True):
            with self.subTest(grf=bad_val):
                findings = axp.audit_kernel_record({"name": "bad_grf", "num_grf": bad_val})
                self.assertIn("xe2/grf-limit", {f["rule_id"] for f in findings})


class TestMemoryRulesAndAllowlist(unittest.TestCase):
    def test_zero_spill_scratch_private_enforced(self) -> None:
        rec = {"name": "leaky", "spill_mem_used": 64, "scratch_size": 256, "private_mem_size": 16}
        rules = {f["rule_id"] for f in axp.audit_kernel_record(rec)}
        self.assertEqual(rules, {"xe2/spill-mem", "xe2/scratch-mem", "xe2/private-mem"})

    def test_bool_spill_true_fails(self) -> None:
        findings = axp.audit_kernel_record({"name": "bool_spill", "spill": True})
        self.assertIn("xe2/spill-mem", {f["rule_id"] for f in findings})

    def test_invalid_per_thread_buffer_size_fails_closed(self) -> None:
        rec = {
            "name": "bad_ptmb",
            "per_thread_memory_buffers": [
                {"type": "scratch", "size": "bad"},
                {"type": "private", "size": -4},
            ],
        }
        rules = {f["rule_id"] for f in axp.audit_kernel_record(rec)}
        self.assertEqual(rules, {"xe2/scratch-mem", "xe2/private-mem"})

    def test_allowlist_downgrades_to_warning(self) -> None:
        rec = {"name": "allowed_k", "spill_mem_used": 128, "scratch_size": 256, "private_mem_size": 32}
        findings = axp.audit_kernel_record(
            rec,
            allow_spill_kernels=("allowed_k",),
            allow_scratch_kernels=("allowed_k",),
            allow_private_kernels=("allowed_k",),
        )
        self.assertEqual(len(findings), 3)
        self.assertTrue(all(f["level"] == "warning" for f in findings))


class TestRealZeInfoFixtures(unittest.TestCase):
    def test_clean_and_jit_dump_pass(self) -> None:
        for fname in ("clean.ze_info", "jit_dump.ze_info"):
            with self.subTest(file=fname):
                report = axp.audit_paths([FIXTURES_DIR / fname])
                self.assertTrue(report["ok"], report)
                self.assertEqual(report["error_count"], 0)

    def test_scratch_fixture_fails(self) -> None:
        report = axp.audit_paths([FIXTURES_DIR / "scratch.ze_info"])
        self.assertFalse(report["ok"])
        rules = {f["rule_id"] for f in report["findings"]}
        self.assertIn("xe2/scratch-mem", rules)
        self.assertIn("xe2/private-mem", rules)

    def test_spill_fixture_fails(self) -> None:
        report = axp.audit_paths([FIXTURES_DIR / "spill.ze_info"])
        self.assertFalse(report["ok"])
        rules = {f["rule_id"] for f in report["findings"]}
        self.assertIn("xe2/spill-mem", rules)
        self.assertIn("xe2/scratch-mem", rules)


class TestSpirvScanner(unittest.TestCase):
    def test_valid_float16_float32_le_and_be_pass(self) -> None:
        insts = [
            (17, [1]),          # OpCapability Shader
            (17, [9]),          # OpCapability Float16
            (22, [1, 16]),      # OpTypeFloat 16
            (22, [2, 32]),      # OpTypeFloat 32
            (22, [3, 32, 0]),   # OpTypeFloat 32 with optional encoding
            (43, [4, 5, 64]),   # OpConstant with literal 64 (must not false-positive)
            (15, [10, 1, 2]),   # OpEntryPoint with word 10 (must not false-positive)
        ]
        for endian in ("<", ">"):
            with self.subTest(endian=endian):
                data = _make_spv(insts, endian=endian)
                self.assertEqual(axp.audit_spv_bytes(data, f"ok_{endian}.spv"), [])

    def test_op_capability_float64_fails_le_and_be(self) -> None:
        for endian in ("<", ">"):
            with self.subTest(endian=endian):
                data = _make_spv([(17, [10])], endian=endian)
                findings = axp.audit_spv_bytes(data, "cap64.spv")
                self.assertEqual([f["rule_id"] for f in findings], ["xe2/spv-float64"])

    def test_op_type_float_64_fails_le_and_be(self) -> None:
        for endian in ("<", ">"):
            with self.subTest(endian=endian):
                data = _make_spv([(22, [7, 64])], endian=endian)
                findings = axp.audit_spv_bytes(data, "f64.spv")
                self.assertEqual([f["rule_id"] for f in findings], ["xe2/spv-float64"])

    def test_corrupt_and_truncated_spv_fail_closed(self) -> None:
        bad_magic = struct.pack("<5I", 0xDEADBEEF, 0x00010300, 0, 1, 0)
        unaligned = b"\x03\x02\x23\x07" * 5 + b"\x00"
        too_short = b"\x03\x02\x23\x07" * 4
        zero_word_count = _make_spv([]) + struct.pack("<I", 0)
        trunc_inst = _make_spv([]) + struct.pack("<II", (4 << 16) | 22, 1)
        short_cap = _make_spv([]) + struct.pack("<I", (1 << 16) | 17)
        short_float = _make_spv([]) + struct.pack("<II", (2 << 16) | 22, 1)
        for label, payload in (
            ("bad_magic", bad_magic),
            ("unaligned", unaligned),
            ("too_short", too_short),
            ("zero_word_count", zero_word_count),
            ("trunc_inst", trunc_inst),
            ("short_cap", short_cap),
            ("short_float", short_float),
        ):
            with self.subTest(case=label):
                findings = axp.audit_spv_bytes(payload, f"{label}.spv")
                self.assertIn("xe2/spv-invalid", {f["rule_id"] for f in findings})


class TestManifestDirectoryAndCli(unittest.TestCase):
    def test_manifest_and_text_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spv = root / "kernel.spv"
            spv.write_bytes(_make_spv([(17, [1]), (22, [2, 32])]))
            rep = root / "report.txt"
            rep.write_text("kernel: my_k\ngrf_count: 256\nwg_size: 512\nspill_mem_used: 0\n", encoding="utf-8")
            manifest = root / "pack.json"
            manifest.write_text(json.dumps({"artifacts": ["kernel.spv", "report.txt"]}), encoding="utf-8")
            report = axp.audit_paths([manifest])
            self.assertTrue(report["ok"], report)

            bad_spv = root / "bad.spv"
            bad_spv.write_bytes(_make_spv([(22, [5, 64])]))
            bad_manifest = root / "bad_pack.json"
            bad_manifest.write_text(json.dumps({"spv": ["bad.spv"]}), encoding="utf-8")
            bad_report = axp.audit_paths([bad_manifest])
            self.assertFalse(bad_report["ok"])
            self.assertEqual(bad_report["findings"][0]["rule_id"], "xe2/spv-float64")

    def test_directory_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ok.spv").write_bytes(_make_spv([(22, [1, 32])]))
            (root / "bad.json").write_text(json.dumps({"name": "bad", "grf": 256, "wg_size": 1024}), encoding="utf-8")
            report = axp.audit_paths([root])
            self.assertFalse(report["ok"])
            self.assertEqual(report["files_scanned"], 2)

    def test_cli_self_test_json_and_sarif(self) -> None:
        res_self = subprocess.run([sys.executable, "-B", str(TOOL_PATH), "--self-test"], capture_output=True, text=True, check=False)
        self.assertEqual(res_self.returncode, 0, res_self.stderr)
        self.assertIn("SELF_TEST_PASS", res_self.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            bad_spv = Path(tmp) / "f64.spv"
            bad_spv.write_bytes(_make_spv([(17, [10])]))
            sarif_out = Path(tmp) / "out.sarif"

            res_fail = subprocess.run(
                [sys.executable, "-B", str(TOOL_PATH), str(bad_spv), "--json", "--sarif", str(sarif_out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_fail.returncode, 2)
            parsed = json.loads(res_fail.stdout)
            self.assertFalse(parsed["ok"])
            sarif = json.loads(sarif_out.read_text(encoding="utf-8"))
            self.assertEqual(sarif["$schema"], "https://json.schemastore.org/sarif-2.1.0.json")
            self.assertEqual(sarif["version"], "2.1.0")
            run = sarif["runs"][0]
            self.assertEqual(run["tool"]["driver"]["name"], "audit_xe2_pack")
            self.assertEqual(run["results"][0]["ruleId"], "xe2/spv-float64")
            self.assertEqual(run["results"][0]["level"], "error")
            self.assertTrue(run["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"].endswith("f64.spv"))

            res_stdout_sarif = subprocess.run(
                [sys.executable, "-B", str(TOOL_PATH), str(bad_spv), "--sarif", "-"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_stdout_sarif.returncode, 2)
            sarif_std = json.loads(res_stdout_sarif.stdout)
            self.assertEqual(sarif_std["version"], "2.1.0")

            res_ok = subprocess.run(
                [sys.executable, "-B", str(TOOL_PATH), str(FIXTURES_DIR / "clean.ze_info"), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_ok.returncode, 0)
            self.assertTrue(json.loads(res_ok.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
