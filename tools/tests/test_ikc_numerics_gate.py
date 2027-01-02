#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & standalone CLI integration tests for IKC v2 NUM001-NUM006 / audit-pack gate."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SCRIPT = REPO_ROOT / "tools" / "ikc" / "profiles" / "intel-xe" / "numerics.py"
AUDIT_XE2_PACK = REPO_ROOT / "tools" / "audit_xe2_pack.py"
PYZ_PATH = REPO_ROOT / "ikc" / "ikc.pyz"
REF_DIR = REPO_ROOT / "spec" / "ikc" / "reference"

SPIRV_MAGIC = 0x07230203
OP_CAPABILITY = 17
CAPABILITY_FLOAT64 = 10
OP_TYPE_FLOAT = 22


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_spv(instructions: list[tuple[int, list[int]]]) -> bytes:
    words = [SPIRV_MAGIC, 0x00010300, 0, 16, 0]
    for opcode, operands in instructions:
        words.append(((1 + len(operands)) << 16) | (opcode & 0xFFFF))
        words.extend(operands)
    return struct.pack(f"<{len(words)}I", *words)


def run_gate(root: Path, *extra: str, script: bool = True) -> tuple[int, str, str, dict | None]:
    sarif_path = root / "out" / "gate.sarif.json"
    if script:
        cmd = [sys.executable, "-B", str(GATE_SCRIPT), "--dir", str(root), "--sarif", str(sarif_path), *extra]
    else:
        cmd = [sys.executable, "-I", "-S", str(PYZ_PATH), "audit-pack", "--dir", str(root), "--sarif", str(sarif_path), *extra]
    env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    sarif = json.loads(sarif_path.read_text(encoding="utf-8")) if sarif_path.exists() else None
    return proc.returncode, proc.stdout, proc.stderr, sarif


def rule_ids(sarif: dict | None) -> set[str]:
    assert sarif is not None
    return {r["ruleId"] for r in sarif["runs"][0]["results"]}


class IkcNumericsGateTests(unittest.TestCase):
    def test_clean_pack_passes_with_sarif_and_inherited_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spv = root / "kernel.spvdis"
            spv.write_text("; clean SPIR-V\nOpCapability Shader\n", encoding="utf-8")
            spv_bin = root / "clean.spv"
            spv_bin.write_bytes(build_spv([(OP_CAPABILITY, [1]), (OP_TYPE_FLOAT, [2, 32])]))
            write_json(
                root / "bmg_g31_clean.ze_info.json",
                {
                    "device": "bmg_g31",
                    "module": "qwen4_norm_and_mx",
                    "compile_options": ["-ze-opt-large-register-file", "-fno-fast-math"],
                    "kernels": [
                        {
                            "name": "rmsnorm_fp32_grf256",
                            "grf_count": 256,
                            "simd_size": 16,
                            "wg_size": 512,
                            "spill_mem_size": 0,
                            "accum_dtype": "fp32",
                        },
                        {
                            "name": "mxfp4_swar_unpack",
                            "grf_count": 128,
                            "simd_size": 16,
                            "wg_size": 1024,
                            "dtype": "mxfp4",
                            "scale_dtype": "ue8m0",
                            "block_size": 32,
                            "has_global_scale": False,
                            "ue8m0_split_scale_ge129": True,
                        },
                    ],
                },
            )
            write_json(
                root / "manifest.json",
                {
                    "files": [
                        {"path": "kernel.spvdis", "sha256": sha256_file(spv)},
                        {"path": "clean.spv", "sha256": sha256_file(spv_bin)},
                    ],
                    "tensors": [
                        {
                            "name": "w_fp8",
                            "weight_dtype": "fp8_e4m3fn",
                            "kernel_dtype": "fp8_e4m3fn",
                            "backend": "gfx1200",
                        },
                        {
                            "name": "w_nvfp4",
                            "dtype": "nvfp4",
                            "scale_dtype": "fp8_e4m3fn",
                            "block_size": 16,
                            "has_global_scale": True,
                        },
                    ],
                },
            )
            (root / "clean.h").write_text(
                "// Comments mentioning -cl-denorms-are-zero or -ffast-math are ignored.\n"
                "#pragma STDC FP_CONTRACT OFF\n"
                "static const int kWg = 512;\n",
                encoding="utf-8",
            )
            (root / "CMakeLists.txt").write_text(
                "# -ffast-math is banned in comments too\n"
                "add_compile_options(-fno-fast-math --ftz=false -ffp-contract=off)\n",
                encoding="utf-8",
            )

            rc, out, err, sarif = run_gate(root, "--audit-xe2-pack", str(AUDIT_XE2_PACK))
            self.assertEqual(rc, 0, msg=err)
            self.assertIn("[OK] ikc_numerics_gate passed:", out)
            self.assertEqual(rule_ids(sarif), set())
            all_defined = {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
            self.assertTrue(
                {"XE2001", "XE2002", "XE2003", "XE2004", "XE2005", "XE2006",
                 "NUM001", "NUM002", "NUM003", "NUM004", "NUM005", "NUM006"}.issubset(all_defined)
            )

    def test_negative_ftz_flags_in_manifest_cmake_and_header(self) -> None:
        cases = [
            ("build.sh", 'ocloc compile -options "-cl-denorms-are-zero" foo.cl\n'),
            ("CMakeLists.txt", "target_compile_options(k PRIVATE -ffast-math)\n"),
            ("nvcc_build.sh", "nvcc -ftz=true -arch=sm_75 k.cu\n"),
            ("metal_cfg.metal", "opts.fastMathEnabled = YES;\n"),
            ("contract.c", "#pragma STDC FP_CONTRACT ON\n"),
        ]
        for fname, content in cases:
            with self.subTest(fname=fname), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / fname).write_text(content, encoding="utf-8")
                rc, _out, _err, sarif = run_gate(root)
                self.assertNotEqual(rc, 0)
                self.assertIn("NUM001", rule_ids(sarif))

    def test_negative_denorms_are_zero_on_sensitive_kernel_and_strict_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "gumbel.ze_info.json",
                {
                    "device": "bmg_g31",
                    "compile_options": ["-cl-denorms-are-zero"],
                    "kernels": [
                        {
                            "name": "gumbel_sampler_fp32",
                            "grf_count": 128,
                            "simd_size": 16,
                            "wg_size": 256,
                        }
                    ],
                },
            )
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            self.assertIn("NUM001", rule_ids(sarif))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "gemm.ze_info.json",
                {
                    "device": "bmg_g31",
                    "compile_options": ["-cl-denorms-are-zero"],
                    "ftz_policy": "require",
                    "kernels": [
                        {
                            "name": "dense_dpas_gemm",
                            "grf_count": 128,
                            "simd_size": 16,
                            "wg_size": 256,
                        }
                    ],
                },
            )
            rc_ok, _o, err, _s = run_gate(root)
            self.assertEqual(rc_ok, 0, msg=err)
            rc_strict, _o2, _e2, sarif_strict = run_gate(root, "--forbid-all-denorms-are-zero")
            self.assertNotEqual(rc_strict, 0)
            self.assertIn("NUM001", rule_ids(sarif_strict))

    def test_negative_grf256_wg_gt_512_inherited_and_extended(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "bad_xe2.ze_info.json",
                {
                    "device": "bmg_g31",
                    "kernels": [{"name": "big_wg", "grf_count": 256, "simd_size": 16, "wg_size": 1024}],
                },
            )
            rc, _out, _err, sarif = run_gate(root, "--audit-xe2-pack", str(AUDIT_XE2_PACK))
            self.assertNotEqual(rc, 0)
            self.assertIn("XE2001", rule_ids(sarif))
            self.assertEqual(sarif["runs"][0]["results"][0]["properties"]["sourceRuleId"], "xe2/grf256-wg-limit")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "pack_meta.json",
                {
                    "kernels": [{"name": "big_wg_no_simd", "grf_count": 256, "wg_size": 1024}],
                },
            )
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            self.assertIn("NUM002", rule_ids(sarif))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad_kernel.hpp").write_text(
                "using mode = grf_size<256>;\n"
                "[[sycl::reqd_work_group_size(1, 1, 1024)]] void k() {}\n",
                encoding="utf-8",
            )
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            self.assertIn("NUM002", rule_ids(sarif))

    def test_negative_missing_or_ambiguous_fp8_fp4_tags(self) -> None:
        for bad_tag in ("fp8", "e4m3", "fp4", "e2m1", "", None):
            with self.subTest(bad_tag=bad_tag), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_json(root / "tensor.json", {"tensors": [{"name": "w", "weightDtypeTag": bad_tag}]})
                rc, _out, _err, sarif = run_gate(root)
                self.assertNotEqual(rc, 0)
                self.assertIn("NUM003", rule_ids(sarif))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "tensor.json", {"tensors": [{"name": "proj_fp8_weights"}]})
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            self.assertIn("NUM003", rule_ids(sarif))

    def test_negative_dialect_scale_block_and_backend_mismatches(self) -> None:
        cases = [
            ("e4m3fn_vs_fnuz", {"weight_dtype": "fp8_e4m3fn", "kernel_dtype": "fp8_e4m3fnuz"}),
            ("mxfp4_vs_nvfp4", {"src_dtype": "mxfp4", "dst_dtype": "nvfp4"}),
            ("mxfp4_wrong_scale", {"dtype": "mxfp4", "scale_dtype": "fp8_e4m3fn", "block_size": 32}),
            ("mxfp4_wrong_block", {"dtype": "mxfp4", "scale_dtype": "ue8m0", "block_size": 16}),
            ("mxfp4_global_scale", {"dtype": "mxfp4", "scale_dtype": "ue8m0", "block_size": 32, "has_global_scale": True}),
            ("nvfp4_wrong_scale", {"dtype": "nvfp4", "scale_dtype": "ue8m0", "block_size": 16, "has_global_scale": True}),
            ("nvfp4_wrong_block", {"dtype": "nvfp4", "scale_dtype": "fp8_e4m3fn", "block_size": 32, "has_global_scale": True}),
            ("nvfp4_missing_global", {"dtype": "nvfp4", "scale_dtype": "fp8_e4m3fn", "block_size": 16, "has_global_scale": False}),
            ("rdna4_fnuz", {"backend": "gfx1200", "dtype": "fp8_e4m3fnuz"}),
            ("xe2_fnuz", {"backend": "bmg_g31", "dtype": "fp8_e4m3fnuz"}),
            ("cdna3_e4m3fn", {"backend": "cdna3", "dtype": "fp8_e4m3fn"}),
        ]
        for label, payload in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_json(root / "mismatch.json", {"tensors": [{"name": label, **payload}]})
                rc, _out, _err, sarif = run_gate(root)
                self.assertNotEqual(rc, 0, msg=label)
                self.assertIn("NUM004", rule_ids(sarif), msg=label)

    def test_negative_tf32_nan_and_sensitive_accum_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "tf32.json",
                {"tensors": [{"name": "t", "dtype": "tf32", "require_nan_preservation": True}]},
            )
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            self.assertIn("NUM005", rule_ids(sarif))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "gdn.json",
                {"kernels": [{"name": "gdn_recurrence_step", "accum_dtype": "fp16"}]},
            )
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            self.assertIn("NUM005", rule_ids(sarif))

    def test_negative_float64_spirv_binary_text_and_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.spvdis").write_text("OpCapability Float64\n", encoding="utf-8")
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            self.assertIn("XE2004", rule_ids(sarif))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.spv").write_bytes(build_spv([(OP_CAPABILITY, [CAPABILITY_FLOAT64])]))
            rc, _out, _err, sarif = run_gate(root, "--audit-xe2-pack", str(AUDIT_XE2_PACK))
            self.assertNotEqual(rc, 0)
            self.assertIn("XE2004", rule_ids(sarif))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            self.assertIn("NUM006", rule_ids(sarif))

    def test_reference_dir_passes_and_standalone_pyz_works(self) -> None:
        if not PYZ_PATH.is_file():
            self.skipTest("ikc/ikc.pyz missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sarif_p = root / "ref.sarif.json"
            badge_p = root / "ref.badge.json"
            copied_pyz = root / "standalone_ikc.pyz"
            shutil.copy2(PYZ_PATH, copied_pyz)
            env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")

            proc_ref = subprocess.run(
                [sys.executable, "-I", "-S", str(copied_pyz), "audit-pack",
                 "--dir", str(REF_DIR), "--sarif", str(sarif_p), "--badge", str(badge_p)],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ref.returncode, 0, proc_ref.stdout + proc_ref.stderr)
            self.assertIn("[OK] ikc_numerics_gate passed:", proc_ref.stdout)
            self.assertEqual(json.loads(badge_p.read_text(encoding="utf-8"))["color"], "brightgreen")

            # Standalone alias + --sarif - + builtin XE2003/NUM004 check without repo checkout.
            pack = root / "pack"
            pack.mkdir()
            write_json(
                pack / "bad.ze_info.json",
                {
                    "device": "bmg_g31",
                    "kernels": [
                        {
                            "name": "spiller",
                            "grf_count": 256,
                            "simd_size": 16,
                            "wg_size": 1024,
                            "per_thread_memory_buffers": [{"type": "scratch", "size": 512}],
                            "dtype": "fp8_e4m3fnuz",
                        }
                    ],
                },
            )
            proc_bad = subprocess.run(
                [sys.executable, "-I", "-S", str(copied_pyz), "audit-numerics", "--dir", str(pack), "--sarif", "-"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 1, proc_bad.stderr)
            ids = rule_ids(json.loads(proc_bad.stdout))
            self.assertTrue({"XE2001", "XE2003", "NUM004"}.issubset(ids), ids)

    def test_i2_ue8m0_ge129_split_scale_and_sm75_bf16_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "num5_i2.json",
                {
                    "tensors": [
                        {"name": "mx_no_ack", "dtype": "mxfp4", "scale_dtype": "ue8m0", "block_size": 32},
                        {"name": "mx_false_ack", "dtype": "mxfp4", "scale_dtype": "ue8m0", "block_size": 32, "ue8m0_split_scale_ge129": False},
                        {"name": "mx_gt129_no_ack", "dtype": "mxfp4", "scale_dtype": "ue8m0", "block_size": 32, "ue8m0_direct_max": 128, "ue8m0_max_scale": 240},
                        {"name": "mx_ok_bounded", "dtype": "mxfp4", "scale_dtype": "ue8m0", "block_size": 32, "ue8m0_direct_max": 128},
                        {"name": "mx_ok_ack", "dtype": "mxfp4", "scale_dtype": "ue8m0", "block_size": 32, "ue8m0_split_scale_ge129": True},
                    ]
                },
            )
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            n5 = [r["message"]["text"] for r in sarif["runs"][0]["results"] if r["ruleId"] == "NUM005"]
            self.assertEqual(len(n5), 3, n5)
            self.assertFalse(any("mx_ok_bounded" in m or "mx_ok_ack" in m for m in n5))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "sm75.json",
                {
                    "vendor": "nvidia",
                    "device": "sm_75",
                    "kernels": [
                        {"name": "k_bf16_ovf", "weight_dtype": "bf16", "max_abs_bf16": 40000.0},
                        {"name": "k_bf16_safe", "weight_dtype": "bf16", "max_abs_bf16": 40000.0, "bf16_overflow_policy": "STRICT_FP32_PROMOTE"},
                        {"name": "k_fp8_native", "weight_dtype": "fp8_e4m3fn", "allow_emulation": False},
                    ],
                },
            )
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            results = sarif["runs"][0]["results"]
            n5 = [r["message"]["text"] for r in results if r["ruleId"] == "NUM005"]
            n4 = [r["message"]["text"] for r in results if r["ruleId"] == "NUM004"]
            self.assertTrue(any("k_bf16_ovf" in m for m in n5), n5)
            self.assertFalse(any("k_bf16_safe" in m for m in n5), n5)
            self.assertTrue(any("k_fp8_native" in m for m in n4), n4)

    def test_i2_unified_ikc006_ikc007_metal_logs_and_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ptxas.log").write_text(
                "ptxas info    : Compiling entry function 'bad_k' for 'sm_80'\n"
                "ptxas info    : Used 64 registers, 16 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads\n"
                "ptxas info    : 64 bytes lmem, 81920 bytes smem\n",
                encoding="utf-8",
            )
            (root / "amd.log").write_text(
                "target: gfx1200\nvgpr_spill_count: 8\nsgpr_spill_count: 2\nScratchSize: 256\nLDS: 98304\n",
                encoding="utf-8",
            )
            (root / "metal.log").write_text(
                "metal warning: threadgroup memory spilled to device memory\n"
                "metal compiler: threadgroup_spill_bytes: 64\n"
                "metal compiler: threadgroup memory: 65536\n"
                "config: fastMathEnabled = YES\n"
                "dtype=fp8_e4m3fnuz\n",
                encoding="utf-8",
            )
            rc, _out, _err, sarif = run_gate(root)
            self.assertNotEqual(rc, 0)
            ids = rule_ids(sarif)
            self.assertTrue({"IKC006", "IKC007", "NUM001", "NUM004"}.issubset(ids), ids)
            defined = {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
            self.assertTrue({"IKC006", "IKC007"}.issubset(defined))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(
                root / "metal_warn.json",
                {
                    "vendor": "metal",
                    "device": "metal",
                    "kernels": [{"name": "k_big_tg", "threadgroup_bytes": 65536, "threadgroup_spill_bytes": 0}],
                },
            )
            rc_ok, _o1, err1, _s1 = run_gate(root)
            self.assertEqual(rc_ok, 0, err1)
            rc_strict, _o2, _e2, s_strict = run_gate(root, "--strict")
            self.assertEqual(rc_strict, 1)
            self.assertIn("IKC007", rule_ids(s_strict))

    def test_i2_pure_windows_path_and_apple_metal_profile(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import importlib
        num = importlib.import_module("ikc.profiles.intel-xe.numerics")
        metal = importlib.import_module("ikc.profiles.apple-metal")
        self.assertEqual(num._normalize_uri(Path(r"sub\dir\kernel.ze_info.json"), None), "sub/dir/kernel.ze_info.json")
        from ikc import reporting
        self.assertEqual(reporting._path_uri(r"sub\dir\kernel.ze_info.json", "fb"), "sub/dir/kernel.ze_info.json")

        c_ok, r_ok = metal.probe(b"metal compiler: threadgroup memory: 16384\nno registers spilled\n")
        self.assertEqual(c_ok, 0, r_ok)
        self.assertEqual(r_ok["status"], "pass")
        c_warn, r_warn = metal.probe(b"metal compiler: threadgroup memory: 65536\n")
        self.assertEqual(c_warn, 0, r_warn)
        self.assertEqual(r_warn["status"], "warn")
        c_fail, r_fail = metal.probe(b"metal: MTLMathModeFast\nfp8_e4m3fnuz\nthreadgroup_spill_bytes: 64\n")
        self.assertEqual(c_fail, 1, r_fail)
        self.assertTrue({"NUM001", "NUM004", "IKC006"}.issubset({d["rule_id"] for d in r_fail["diagnostics"]}))

        # Standalone pyz apple-metal scan check
        with tempfile.TemporaryDirectory() as tmp:
            mlog = Path(tmp) / "m.log"
            mlog.write_text("metal compiler: fastMathEnabled = YES\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
            proc = subprocess.run(
                [sys.executable, "-I", "-S", str(PYZ_PATH), "scan", str(mlog), "--profile", "apple-metal"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)

    def test_i2_ikc_init_scaffold_and_security(self) -> None:
        if not PYZ_PATH.is_file():
            self.skipTest("ikc/ikc.pyz missing")
        env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for vendor in ("intel", "nvidia", "amd", "metal", "multi"):
                dtype = "mxfp4" if vendor == "multi" else "fp8_e4m3fn"
                name = f"pk_{vendor}"
                pdir = base / name
                p_init = subprocess.run(
                    [sys.executable, "-I", "-S", str(PYZ_PATH), "init",
                     "--out", str(pdir), "--base-dir", str(base),
                     "--name", name, "--vendor", vendor, "--dtype", dtype],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_init.returncode, 0, p_init.stdout + p_init.stderr)
                rc, out, err, _sarif = run_gate(pdir, "--repo-root", str(pdir), "--strict", script=False)
                self.assertEqual(rc, 0, f"{name}: {out}\n{err}")

            # Reject path traversal and bad pack names
            bad_trav = subprocess.run(
                [sys.executable, "-I", "-S", str(PYZ_PATH), "init",
                 "--base-dir", str(base), "--out", str(base / ".." / "escape"), "--name", "okpack"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad_trav.returncode, 1)
            bad_name = subprocess.run(
                [sys.executable, "-I", "-S", str(PYZ_PATH), "init",
                 "--out", str(base / "bad"), "--name", "../evil"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad_name.returncode, 1)
            # Reject non-empty without --force, allow with --force
            nonempty = base / "nonempty"
            nonempty.mkdir()
            (nonempty / "keep.txt").write_text("x", encoding="utf-8")
            self.assertEqual(
                subprocess.run(
                    [sys.executable, "-I", "-S", str(PYZ_PATH), "init", "--out", str(nonempty), "--name", "okpack"],
                    env=env, capture_output=True, text=True, check=False,
                ).returncode,
                1,
            )
            self.assertEqual(
                subprocess.run(
                    [sys.executable, "-I", "-S", str(PYZ_PATH), "init", "--out", str(nonempty), "--name", "okpack", "--force"],
                    env=env, capture_output=True, text=True, check=False,
                ).returncode,
                0,
            )
            # Reject symlink target if OS permits symlink creation
            real_dir = base / "real_dir"
            real_dir.mkdir()
            sym_dir = base / "sym_dir"
            try:
                sym_dir.symlink_to(real_dir)
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1314:
                    return
                raise
            self.assertEqual(
                subprocess.run(
                    [sys.executable, "-I", "-S", str(PYZ_PATH), "init", "--out", str(sym_dir), "--name", "okpack"],
                    env=env, capture_output=True, text=True, check=False,
                ).returncode,
                1,
            )

    def test_i2_strict_json_rejects_nan_inf_and_manifest_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nan_manifest.json").write_text('{"schema":"ikc.pack.v1","scale":NaN,"files":[]}\n', encoding="utf-8")
            (root / "inf.json").write_text('{"scale":Infinity}\n', encoding="utf-8")
            (root / "manifest.json").write_text(
                json.dumps({"files": [{"path": "../escape.bin", "sha256": "1" * 64}]}),
                encoding="utf-8",
            )
            rc, _out, _err, sarif = run_gate(root, "--manifest", str(root / "nan_manifest.json"))
            self.assertNotEqual(rc, 0)
            ids = rule_ids(sarif)
            self.assertTrue({"NUM006", "XE2006"}.issubset(ids), ids)


if __name__ == "__main__":
    unittest.main()
