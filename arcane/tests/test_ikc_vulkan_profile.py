# SPDX-License-Identifier: Apache-2.0
"""Tests for the `vulkan` backend profile on Intel Arc Pro B70 0000:43:00.0 (Track 1 Step 7)."""
from argparse import Namespace
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.ikc import build_pyz, cli, lint_core, offline  # noqa: E402

VK_DIR = ROOT / "tools/ikc/profiles/vulkan"
SHADER_DIR = ROOT / "arcane/tests/ikc_vulkan"
GOLDEN_JSON = ROOT / "arcane/include/kernels/registry/q8_0_planar_v0_sha256.json"
WORK_DIR = Path("/tmp/ikc1d_kimi_vk")
SPV_DIR = WORK_DIR / "spv"

SPIRV_LE = b"\x03\x02\x23\x07"
SPIRV_BE = b"\x07\x23\x02\x03"
UNSUPPORTED_SPILL = {"value": None, "status": "unsupported"}
SHADERS = ("rms_norm_row", "q8_planar_gemm_naive", "q8_planar_gemm_vec")


def run_cmd(cmd, cwd=ROOT, timeout=120):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="")
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def count_stats(count):
    return [
        {"name": "Instruction Count", "format": 2, "value": 355},
        {"name": "Spill Count", "format": 2, "value": count},
        {"name": "Fill Count", "format": 2, "value": 0},
        {"name": "Max live registers", "format": 2, "value": 64},
    ]


def anv_receipt(spill_count=0):
    return {
        "pipelines": [{
            "name": "q8_planar_gemm_vec",
            "executables": [{
                "name": "compute",
                "stats": count_stats(spill_count),
            }],
        }],
    }


def as_bytes(obj):
    return json.dumps(obj).encode("utf-8")


class VulkanManifestTests(unittest.TestCase):
    def test_profile_json_contract(self):
        data = json.loads((VK_DIR / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "ikc.profile.v1")
        self.assertEqual(data["profile_id"], "vulkan")
        self.assertEqual(data["status"], "real-backend-b70")
        self.assertIs(data["register_gates"], False)
        self.assertNotIn("default", data)
        self.assertIs(data["backend_caps"]["spill_bytes"], False)
        self.assertIs(data["backend_caps"]["spill_count"], True)
        self.assertIs(data["backend_caps"]["scratch_bytes"], False)
        self.assertIs(data["backend_caps"]["private_bytes"], False)
        self.assertEqual(data["spill_bytes"], UNSUPPORTED_SPILL)
        self.assertNotIn("Intel Arc Pro B70", data["description"])
        self.assertNotIn("B70", data["description"])

        avail = cli.profiles()
        self.assertIn("vulkan", avail)
        self.assertEqual(avail["vulkan"], data)
        # intel-xe remains the sole default; vulkan adds no vendor gates.
        self.assertEqual(cli.default_profile(avail), "intel-xe")
        self.assertFalse(hasattr(cli.profile("vulkan"), "register"))
        parser = cli.build_parser(ROOT)
        self.assertEqual(parser.parse_args(["check", "--demo"]).profile, "intel-xe")
        self.assertEqual(parser.parse_args(["scan", "x.spv"]).profile, "intel-xe")
        self.assertEqual(parser.parse_args(["scan", "x.spv", "--profile", "vulkan"]).profile, "vulkan")


class VulkanProbeUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = cli.profile("vulkan")

    def assert_unsupported(self, code, row):
        self.assertEqual(code, 5)
        self.assertEqual(row["status"], "unsupported")
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)

    def test_clean_explicit_spill_bytes_pass(self):
        for doc in (
            {"stats": {"Instruction Count": 100, "Spill Bytes": 0, "spill_count": 0}},
            {"pipelines": [{"name": "p", "stats": [{"name": "spill_bytes", "format": 2, "value": 0}]}]},
        ):
            for exit_code in (None, 0):
                code, row = self.mod.probe(as_bytes(doc), exit_code)
                self.assertEqual((code, row["status"]), (0, "pass"))
                self.assertEqual(row["spill_bytes"], {"value": 0, "status": "pass"})

    def test_spill_bytes_nonzero_fails_even_with_exit_zero(self):
        for nbytes in (4, 64, 4096):
            doc = {"stats": {"Instruction Count": 100, "Spill Bytes": nbytes}}
            for exit_code in (None, 0):
                code, row = self.mod.probe(as_bytes(doc), exit_code)
                self.assertEqual((code, row["status"]), (1, "fail"))
                self.assertEqual(row["spill_bytes"], {"value": nbytes, "status": "fail"})
            # Second pipeline spilling while first is clean also fails.
            multi = {"pipelines": [{"stats": {"Spill Bytes": 0}}, {"stats": {"Spill Bytes": nbytes}}]}
            code, row = self.mod.probe(as_bytes(multi))
            self.assertEqual((code, row["status"]), (1, "fail"))

    def test_raw_spirv_and_spirv_val_logs_never_pass(self):
        for magic in (SPIRV_LE, SPIRV_BE):
            for tail in (b"", b"\x00" * 60, os.urandom(128)):
                for exit_code in (None, 0):
                    self.assert_unsupported(*self.mod.probe(magic + tail, exit_code))
        # spirv-val legality output is never a spill probe.
        for blob in (b"", b"spirv-val: valid SPIR-V\n", b"SPIR-V module valid\n"):
            self.assert_unsupported(*self.mod.probe(blob, 0))

    def test_unsupported_inputs_and_partial_metadata(self):
        clean = as_bytes(anv_receipt(0))
        blobs = [
            b"", b"not json", b"\x7fELF" + b"\x00" * 64, b"[]", b"123", b"null", b'"str"',
            b'{"pipelines": []}', b'{"pipelines": "nope"}', b"{broken json",
            clean[:-3],
            as_bytes({"stats": {"Instruction Count": 42}}),  # no spill metric at all
            as_bytes({"stats": []}),
            as_bytes({"pipelines": [{"stats": count_stats(0)}, {"stats": {"Instruction Count": 10}}]}),
            as_bytes({"pipelines": [{"name": "no_stats"}]}),
            as_bytes({"pipelines": [{"executables": []}]}),
            as_bytes({"pipelines": [{"executables": [{"name": "compute"}]}]}),
            # Invalid spill values: negative, bool, float, string
            as_bytes(anv_receipt(True)), as_bytes(anv_receipt(-1)), as_bytes(anv_receipt(1.5)), as_bytes(anv_receipt("0")),
        ]
        for blob in blobs:
            for exit_code in (None, 0):
                self.assert_unsupported(*self.mod.probe(blob, exit_code))

    def test_count_only_spill_stat_never_reported_as_bytes(self):
        # Clean ANV receipt: overall pass, spill_count=0, spill_bytes null/unsupported.
        for exit_code in (None, 0):
            code, row = self.mod.probe(as_bytes(anv_receipt(0)), exit_code)
            self.assertEqual((code, row["status"]), (0, "pass"))
            self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
            self.assertEqual(row["spill_count"], {"value": 0, "status": "pass"})

        # Nonzero Spill Count fails overall, but NEVER lands in spill_bytes.
        for cnt in (1, 7, 1024):
            code, row = self.mod.probe(as_bytes(anv_receipt(cnt)), 0)
            self.assertEqual((code, row["status"]), (1, "fail"))
            self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
            self.assertIsNone(row["spill_bytes"]["value"])
            self.assertEqual(row["spill_count"], {"value": cnt, "status": "fail"})
            self.assertEqual(row["violating_pipelines"], 1)

        # Top-level stat dict form and list form both work.
        code, row = self.mod.probe(as_bytes({"Spill Count": 3}))
        self.assertEqual((code, row["spill_bytes"], row["spill_count"]),
                         (1, UNSUPPORTED_SPILL, {"value": 3, "status": "fail"}))
        code, row = self.mod.probe(as_bytes({"stats": [{"name": "Spill Count", "value": 0}]}))
        self.assertEqual((code, row["spill_bytes"]), (0, UNSUPPORTED_SPILL))

        # Duplicate conflicting counts must never overwrite an earlier nonzero count with 0.
        dup = {"stats": [{"name": "Spill Count", "value": 5}, {"name": "spill_count", "value": 0}]}
        self.assert_unsupported(*self.mod.probe(as_bytes(dup)))

        # Duplicate exact JSON dict keys must be rejected (no last-key-wins false pass).
        for raw in (
            b'{"stats": {"Spill Count": 5, "Spill Count": 0}}',
            b'{"stats": {"Spill Bytes": 128, "Spill Bytes": 0}}',
            b'{"pipelines": [{"stats": {"Spill Count": 5}}], "pipelines": [{"stats": {"Spill Count": 0}}]}',
            b'{"pipelines": [{"stats": {"Spill Count": 0}}], "stats": {"Spill Count": 5}}',
            b'{"stats": {"Spill Count": 0, "Cycle Count": NaN}}',
            b'{"stats": [{"name": "Spill Count", "format": 0, "value": 0}]}',
            b'{"stats": [{"name": "Spill Count", "format": 3, "value": 0}]}',
            b'{"stats": {"Spill Count": {"u64": 0, "i64": 5}}}',
        ):
            self.assert_unsupported(*self.mod.probe(raw))

        # Explicit bytes + count together keep the two fields separate.
        both = {"stats": {"Spill Bytes": 128, "Spill Count": 5}}
        code, row = self.mod.probe(as_bytes(both))
        self.assertEqual((code, row["status"]), (1, "fail"))
        self.assertEqual(row["spill_bytes"], {"value": 128, "status": "fail"})
        self.assertEqual(row["spill_count"], {"value": 5, "status": "fail"})

    def test_windows_icd_stats_fail_closed_and_llpc_scratch_key(self):
        # Real Windows Vulkan ICD receipts (Intel 1.4.364, AMD LLPC 1.4.329, NVIDIA 1.4.341)
        # omit Spill Count / Spill Bytes and must fail closed with an explicit reason.
        for doc in (
            {"executables": [{"name": "compute", "stats": [
                {"name": "Instruction Count", "format": 2, "value": 20},
                {"name": "Scratch Memory Size", "format": 2, "value": 0},
            ]}]},
            {"executables": [{"name": "ShaderProperties.cs", "stats": [
                {"name": "numUsedVgprs", "format": 2, "value": 44},
                {"name": "scratchMemUsageInBytes", "format": 2, "value": 272},
            ]}]},
            {"executables": [{"name": "CS", "stats": [
                {"name": "Register Count", "format": 2, "value": 16},
                {"name": "Local Memory Size", "format": 2, "value": 68719476736},
            ]}]},
        ):
            code, row = self.mod.probe(as_bytes(doc))
            self.assert_unsupported(code, row)
            self.assertEqual(row["error"], "driver Vulkan statistics lack spill telemetry")

        # When paired with explicit spill telemetry, AMD LLPC scratchMemUsageInBytes warns cleanly.
        llpc_warn = {"stats": {"Spill Count": 0, "scratchMemUsageInBytes": 272}}
        code, row = self.mod.probe(as_bytes(llpc_warn))
        self.assertEqual((code, row["status"]), (0, "warn"))
        self.assertEqual(row["scratch_bytes"], {"value": 272, "status": "warn"})
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)

    def test_nonzero_exit_and_bad_exit_type(self):
        for exit_code in (1, 2, 42):
            code, row = self.mod.probe(as_bytes(anv_receipt(0)), exit_code)
            self.assertEqual((code, row["status"]), (1, "fail"))
            self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
            code_b, _ = self.mod.probe(as_bytes({"stats": {"Spill Bytes": 0}}), exit_code)
            self.assertEqual(code_b, 1)
            for raw in (SPIRV_LE + b"\x00" * 16, b"", b"{bad", b'{"stats": {"Instruction Count": 1}}'):
                c_r, r_r = self.mod.probe(raw, exit_code)
                self.assertEqual((c_r, r_r["status"]), (1, "fail"))
                self.assertEqual(r_r["spill_bytes"], UNSUPPORTED_SPILL)
        for bad_exit in (True, False, "0", 0.0):
            self.assert_unsupported(*self.mod.probe(as_bytes(anv_receipt(0)), bad_exit))

    def test_cli_scan_integration_and_sarif(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            clean_p = work / "clean.json"
            clean_p.write_bytes(as_bytes(anv_receipt(0)))
            spill_p = work / "spill.json"
            spill_p.write_bytes(as_bytes(anv_receipt(9)))
            spv_p = work / "raw.spv"
            spv_p.write_bytes(SPIRV_LE + b"\x00" * 32)
            for artifact, exit_code, want_code in (
                (clean_p, None, 0), (spill_p, 0, 1), (spill_p, 2, 1), (clean_p, 3, 1), (spv_p, 0, 5),
            ):
                sarif = work / (artifact.stem + f"-{exit_code}.sarif")
                args = Namespace(profile="vulkan", artifact=artifact, exit_code=exit_code, sarif=sarif)
                code, row = offline.scan(args)
                self.assertEqual(code, want_code)
                self.assertEqual(row["profile_id"], "vulkan")
                self.assertEqual(row["spill_bytes"]["value"], None)
                self.assertTrue(sarif.is_file())

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_code = cli.main(["scan", str(spv_p), "--profile", "vulkan"], root=ROOT)
            self.assertEqual(cli_code, 5)
            self.assertTrue(buf.getvalue().startswith("UNSUPPORTED [vulkan] "), buf.getvalue())
            sarif_row = json.loads((work / f"{spv_p.stem}-0.sarif").read_text())["runs"][0]["results"]
            self.assertEqual(sarif_row[0]["level"], "warning")

            # Bare scan still defaults to intel-xe (SPIR-V -> intel-xe unsupported, profile_id intel-xe).
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main(["scan", str(spv_p), "--json"], root=ROOT)
            self.assertEqual(json.loads(buf.getvalue())["profile_id"], "intel-xe")


class CoreIntegrityLintPyZTests(unittest.TestCase):
    def test_lint_core_and_spdx_headers(self):
        proc = run_cmd([sys.executable, str(ROOT / "tools/ikc/lint_core.py")])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("found 0 errors", proc.stdout)
        self.assertEqual(lint_core.core_errors(ROOT), [])
        self.assertEqual(lint_core.license_errors(ROOT), [])
        for p in [VK_DIR / "__init__.py", SHADER_DIR.parent / "test_ikc_vulkan_profile.py"]:
            self.assertEqual(p.read_text(encoding="utf-8").splitlines()[0],
                             "# SPDX-License-Identifier: Apache-2.0")

    def test_pyz_under_5mb_and_default_profile(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            pyz = work / "ikc.pyz"
            build_pyz.build(pyz)
            self.assertLess(pyz.stat().st_size, 5_000_000)

            demo = run_cmd([sys.executable, "-I", "-S", str(pyz), "check", "--demo"], cwd=work)
            self.assertEqual(demo.returncode, 0, demo.stderr + demo.stdout)
            self.assertTrue(all(json.loads(demo.stdout)["caught"].values()))

            intel_log = work / "intel.txt"
            intel_log.write_text("kernels:\n  - name: demo\n    execution_env:\n      simd_size: 16\n")
            bare = run_cmd([sys.executable, "-I", "-S", str(pyz), "scan", str(intel_log), "--json"], cwd=work)
            self.assertEqual(bare.returncode, 0, bare.stderr)
            self.assertEqual(json.loads(bare.stdout)["profile_id"], "intel-xe")

            # Vulkan profile bundled in pyz works via explicit --profile.
            cfile = work / "c.json"
            cfile.write_bytes(as_bytes(anv_receipt(0)))
            vscan = run_cmd([sys.executable, "-I", "-S", str(pyz), "scan", str(cfile), "--profile", "vulkan", "--json"], cwd=work)
            self.assertEqual(vscan.returncode, 0, vscan.stderr + vscan.stdout)
            vrow = json.loads(vscan.stdout)
            self.assertEqual(vrow["spill_bytes"], UNSUPPORTED_SPILL)


@unittest.skipUnless(os.environ.get("IKC_RUN_LIVE_VULKAN") == "1",
                     "live GPU Vulkan tests disabled unless IKC_RUN_LIVE_VULKAN=1")
class VulkanLiveB70Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SPV_DIR.mkdir(parents=True, exist_ok=True)
        # 1. Compile with glslc, cross-check with glslangValidator, validate every binary with spirv-val.
        for name in SHADERS:
            src = str(SHADER_DIR / f"{name}.comp")
            spv = SPV_DIR / f"{name}.spv"
            r = run_cmd(["glslc", "-O", "--target-env=vulkan1.1", src, "-o", str(spv)])
            cls_check = run_cmd(["spirv-val", "--target-env", "vulkan1.1", str(spv)])
            if r.returncode or cls_check.returncode:
                raise AssertionError(f"shader build/validation failed for {name}: {r.stderr} {cls_check.stderr}")
            g_spv = SPV_DIR / f"{name}_glslang.spv"
            rg = run_cmd(["glslangValidator", "-V", "--target-env", "vulkan1.1", "-S", "comp", src, "-o", str(g_spv)])
            sg = run_cmd(["spirv-val", "--target-env", "vulkan1.1", str(g_spv)])
            if rg.returncode or sg.returncode:
                raise AssertionError(f"glslangValidator/spirv-val failed for {name}: {rg.stderr} {sg.stderr}")

        # 2. Compile runner with gcc -O2 -Wall -Wextra -lvulkan (no icpx/ocloc/build.sh/libm).
        cls.runner = str(WORK_DIR / "vk_ikc_runner")
        src_c = str(SHADER_DIR / "vk_ikc_runner.c")
        rc = run_cmd(["gcc", "-O2", "-Wall", "-Wextra", "-o", cls.runner, src_c, "-lvulkan"])
        if rc.returncode != 0 or rc.stderr.strip():
            raise AssertionError(f"gcc build failed or emitted warnings: rc={rc.returncode}\n{rc.stderr}")
        src_text = Path(src_c).read_text(encoding="utf-8")
        for forbidden in ("icpx", "ocloc", "build.sh"):
            if forbidden in src_text:
                raise AssertionError(f"forbidden tool reference in runner: {forbidden}")

        cls.receipt_path = WORK_DIR / "receipt.json"
        res = run_cmd([cls.runner, "--spv-dir", str(SPV_DIR), "--bdf", "0000:43:00.0",
                       "--json", str(cls.receipt_path)], timeout=120)
        cls.human_log = res.stdout + res.stderr
        cls.proc_rc = res.returncode
        cls.receipt = json.loads(cls.receipt_path.read_text()) if cls.receipt_path.exists() else {}

    def test_runner_exit_zero_and_exact_bdf(self):
        self.assertEqual(self.proc_rc, 0, self.human_log)
        self.assertNotIn("FAIL", self.human_log)
        dev = self.receipt["device"]
        self.assertEqual(dev["pci_bdf"], "0000:43:00.0")
        self.assertEqual(dev["vendor_id"], 0x8086)
        self.assertNotEqual(dev["device_type"], 4)  # VK_PHYSICAL_DEVICE_TYPE_CPU
        self.assertIn("0000:43:00.0", self.human_log)
        self.assertAlmostEqual(dev["timestamp_period_ns"], 52.0833, delta=0.01)

    def test_wrong_bdf_never_falls_back_to_llvmpipe(self):
        missing = WORK_DIR / "should_not_exist.json"
        if missing.exists():
            missing.unlink()
        res = run_cmd([self.runner, "--spv-dir", str(SPV_DIR), "--bdf", "0000:99:00.0",
                       "--json", str(missing)], timeout=60)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("0000:99:00.0", res.stderr)
        self.assertFalse(missing.exists())

    def test_L_layout_bijection_exact_golden_hashes(self):
        gold = json.loads(GOLDEN_JSON.read_text(encoding="utf-8"))
        L = self.receipt["L"]
        self.assertTrue(L["ok"])
        self.assertEqual(L["canonical_id"], "ikc:layout/q8_0-planar@1")
        self.assertTrue(L["nonmultiple64_rejected"])
        c0, c1 = L["cases"]
        self.assertEqual((c0["N"], c0["K"]), (64, 256))
        self.assertEqual(c0["planar_sha256"], gold["q8_0_planar_64x256"]["sha256"])
        self.assertEqual(c0["raw_sha256"], gold["q8_0_raw_64x256"]["sha256"])
        self.assertEqual(c0["unpacked_sha256"], c0["raw_sha256"])
        for c in (c0, c1):
            self.assertTrue(c["golden_planar_match"] and c["golden_raw_match"])
            self.assertTrue(c["bijection_match"] and c["unpack_equal"] and c["src_unmodified"])

    def test_N_accuracy_and_oracles(self):
        N = self.receipt["N"]
        self.assertTrue(N["ok"])
        rms = N["rms_norm_row"]
        self.assertEqual(rms["oracle_kind"], "BOUNDED")
        self.assertEqual(rms["intermediate_rounding"], "fp32")
        self.assertTrue(rms["task_gate_pass"] and rms["task_gate_id"])
        self.assertLessEqual(rms["max_rel_err"], rms["max_rel_err_tol"])
        self.assertLessEqual(rms["rel_l2"], rms["rel_l2_tol"])
        self.assertEqual(rms["nonfinite"], 0)
        self.assertGreater(rms["max_rel_err_tol"], rms["max_rel_err"] * 10)  # margin sanity

        gemm = N["q8_planar_gemm"]
        self.assertTrue(gemm["task_gate_pass"] and gemm["task_gate_id"])
        self.assertEqual((gemm["shape"]["M"], gemm["shape"]["K"], gemm["shape"]["N"]), (8, 2048, 1024))
        for arm in ("naive", "vec"):
            self.assertLessEqual(gemm[arm]["max_rel_err_floor"], gemm["max_rel_err_floor_tol"])
            self.assertLessEqual(gemm[arm]["rel_l2"], gemm["rel_l2_tol"])
        self.assertEqual(gemm["nonfinite"], 0)

    def test_pipeline_executable_properties_dump_and_probe(self):
        pipes = {p["name"]: p for p in self.receipt["pipelines"]}
        self.assertEqual(set(pipes), set(SHADERS))
        anv_spill_stat_names = set()
        for name, p in pipes.items():
            self.assertGreaterEqual(len(p["executables"]), 1)
            for ex in p["executables"]:
                self.assertIn("description", ex)
                by_stat = {s["name"]: s for s in ex["stats"]}
                for req in ("Instruction Count", "Spill Count", "Fill Count", "Scratch Memory Size"):
                    self.assertIn(req, by_stat, f"{name} missing stat {req}")
                sp = by_stat["Spill Count"]
                self.assertEqual(sp["format"], 2)  # VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR
                self.assertEqual(sp["format_name"], "UINT64")
                self.assertIs(type(sp["value"]), int)
                self.assertEqual(sp["value"], 0, f"{name} unexpectedly spills")
                anv_spill_stat_names.update(by_stat)
        # Exact names/formats were also printed to the human log.
        self.assertIn("name='Spill Count' format=2 (UINT64) value=0", self.human_log)
        self.assertNotIn("Spill Bytes", anv_spill_stat_names)

        # Live driver stats receipt -> profile.probe(): passes, never reports count as bytes.
        code, row = cli.profile("vulkan").probe(json.dumps(self.receipt).encode())
        self.assertEqual((code, row["status"]), (0, "pass"))
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)
        self.assertEqual(row["spill_count"], {"value": 0, "status": "pass"})
        self.assertTrue(self.receipt["X"]["spill_bytes"]["value"] is None)

        # Negative control on real ANV receipt: inject Spill Count=4 -> probe fails without byte fabrication.
        dirty = json.loads(json.dumps(self.receipt))
        stats = dirty["pipelines"][1]["executables"][0]["stats"]
        for s in stats:
            if s["name"] == "Spill Count":
                s["value"] = 4
        code, row = cli.profile("vulkan").probe(json.dumps(dirty).encode(), 0)
        self.assertEqual((code, row["status"]), (1, "fail"))
        self.assertIsNone(row["spill_bytes"]["value"])
        self.assertEqual(row["spill_count"]["value"], 4)

    def test_P_method_abba_and_raw_spirv_unsupported(self):
        pm = self.receipt["P_method"]
        self.assertEqual(pm["label"], "P-method (methodology validation only, not rival P)")
        self.assertTrue(pm["ok"])
        self.assertEqual(pm["timing_domain"], "device_timestamp")
        self.assertEqual(pm["order"], "ABBA")
        self.assertEqual(pm["blocks"], 24)
        self.assertEqual(len(pm["native_ns"]), 48)
        self.assertEqual(len(pm["candidate_ns"]), 48)
        self.assertTrue(all(t > 0 for t in pm["native_ns"] + pm["candidate_ns"]))
        self.assertGreater(pm["mean_naive_ns"], 0)
        self.assertGreater(pm["mean_vec_ns"], 0)
        self.assertGreater(pm["ratio_naive_over_vec"], 1.0)  # vectorized candidate beats naive
        self.assertGreaterEqual(pm["aa_calibration"]["pairs"], 3)
        self.assertAlmostEqual(pm["aa_calibration"]["mean_ratio"], 1.0, delta=0.05)
        self.assertIn("P-method (methodology validation only, not rival P)", self.human_log)

        # Compiled raw SPIR-V fed to probe directly is unsupported (no driver stats).
        spv_bytes = (SPV_DIR / "q8_planar_gemm_vec.spv").read_bytes()
        self.assertEqual(spv_bytes[:4], SPIRV_LE)
        code, row = cli.profile("vulkan").probe(spv_bytes, 0)
        self.assertEqual(code, 5)
        self.assertEqual(row["status"], "unsupported")
        self.assertEqual(row["spill_bytes"], UNSUPPORTED_SPILL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
