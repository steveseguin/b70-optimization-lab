#!/usr/bin/env python3
"""Core boundaries, license policy and standalone packaging checks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from ikc import build_pyz, lint_core
from ikc.offline import _digest

SPDX = "# SPDX-License-Identifier: Apache-2.0\n"


class Lints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "tools/ikc"
        self.src.mkdir(parents=True)
        (self.src / "core.py").write_text(SPDX)

    def test_live_core_and_licenses(self):
        self.assertEqual(lint_core.core_errors(ROOT), [])
        self.assertEqual(lint_core.license_errors(ROOT), [])

    def test_banned_tokens_and_boundaries(self):
        words = ("arcane b70 intel xe2_ sycl dpas esimd grf slm .ze_info ocloc bmg_ nvidia cuda "
                 "ptxas rocm hip amd hsaco vulkan spirv metal msl").split()
        (self.src / "core.py").write_text(SPDX + " ".join(words).upper())
        self.assertEqual(len(lint_core.core_errors(self.root)), len(words))
        (self.src / "core.py").write_text(SPDX + "shipment metalwork arcaneish stewardship\n")
        self.assertFalse(lint_core.core_errors(self.root))

    def test_schema_and_prose(self):
        spec = self.root / "spec/ikc"
        spec.mkdir(parents=True)
        (spec / "contract.md").write_text("HIP\n")
        (spec / "schema.json").write_text('{"title":"CUDA"}')
        # Similarly prefixed non-exempt files must still be scanned (no prefix bypass).
        (spec / "roster_12_families_fake.md").write_text("intel\n")
        (spec / "baselines_phase0c_core.json").write_text('{"v":"nvidia"}')
        (spec / "header_triage_extra.md").write_text("amd\n")
        self.assertEqual(len(lint_core.core_errors(self.root)), 5)

    def test_profile_and_bindings_exempt_from_tokens_only(self):
        for folder in ("profiles/test-backend", "bindings"):
            sub = self.src / folder
            sub.mkdir(parents=True)
            (sub / "adapter.py").write_text("# intel\n")
        self.assertEqual(lint_core.core_errors(self.root), [])
        self.assertEqual(len(lint_core.license_errors(self.root, {})), 2)
        (self.src / "profiles/shared.py").write_text(SPDX + "# intel\n")
        self.assertEqual(len(lint_core.core_errors(self.root)), 1)

    def test_missing_or_wrong_spdx(self):
        for text in ("", "pass\n" + SPDX, SPDX.replace("Apache-2.0", "MIT-0")):
            with self.subTest(text=text):
                (self.src / "core.py").write_text(text)
                self.assertEqual(len(lint_core.license_errors(self.root, {})), 1)

    def test_configurable_header_targets(self):
        target = {"test.h": "MIT-0 OR Apache-2.0"}
        self.assertTrue(lint_core.license_errors(self.root, target))
        (self.root / "test.h").write_text("#pragma once\n")
        self.assertTrue(lint_core.license_errors(self.root, target))
        (self.root / "test.h").write_text("/* SPDX-License-Identifier: MIT-0 OR Apache-2.0 */\n")
        self.assertFalse(lint_core.license_errors(self.root, target))


class Standalone(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = self.root / "ikc.pyz"
        build_pyz.build(self.app)

    def cli(self, *args, code=0):
        result = subprocess.run([sys.executable, "-I", "-S", self.app, *args], cwd=self.root,
                                env=dict(os.environ, PYTHONPATH=""), capture_output=True,
                                text=True, timeout=10)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        return result.stdout

    def test_demo_and_dynamic_discovery(self):
        self.assertLess(self.app.stat().st_size, 5_000_000)
        self.assertEqual(json.loads(self.cli("check", "--demo"))["caught"],
                         dict(corrupted_packing=True, fma_drift=True, spill=True, invalid_timing=True))
        with zipfile.ZipFile(self.app, "a") as bundle:
            bundle.writestr("ikc/profiles/mock-device/profile.json",
                            json.dumps(dict(profile_id="mock-device", description="Test device")))
        help_text = self.cli("scan", "--help")
        self.assertIn("mock-device", help_text)
        self.assertIn("Test device", help_text)

    def test_scan_log_and_unsupported(self):
        (self.root / "log").write_text("Build succeeded.\n")
        summary = self.cli("scan", "log", "--sarif", "scan.sarif")
        self.assertTrue(summary.startswith("PASS ["), summary)
        self.assertEqual(json.loads((self.root / "scan.sarif").read_text())["runs"][0]["results"], [])
        (self.root / "log").write_text("spilled around 4\nBuild succeeded.\n")
        fail_summary = self.cli("scan", "log", code=1)
        self.assertTrue(fail_summary.startswith("FAIL ["), fail_summary)
        (self.root / "log").write_bytes(b"\x03\x02\x23\x07")
        unsupported_human = self.cli("scan", "log", code=5)
        self.assertTrue(unsupported_human.startswith("UNSUPPORTED ["), unsupported_human)
        self.assertIsNone(json.loads(self.cli("scan", "log", "--json", code=5))["spill_bytes"]["value"])

    def test_matching_launch_and_log_evidence(self):
        (self.root / "code").write_text("add r0 r1")
        summary = dict(kernels=1, spills=0, private_kernels=0, thread_buffer_kernels=0,
                       grf_count=128, simd_size=16, slm_size=0, required_work_group_size=[8, 1, 1],
                       launch_count=1, barriers=0, events=["wait", "signal"])
        (self.root / "meta.json").write_text(json.dumps(summary))
        self.cli("isa-diff", "code", "code", "--summary-baseline", "meta.json",
                 "--summary-candidate", "meta.json")
        (self.root / "clean").write_text("")
        self.cli("spill-check", "--ocloc-log", "clean", "--ocloc-exit", "0", "--require-zero-all")

    def test_header_purity(self):
        inc = self.root / "include"
        inc.mkdir()
        (inc / "a.hpp").write_text("#include <b.hpp>\nstatic constexpr int k = 1;")
        args = ["env-check", "--root", "include", "--include-root", "include", "--no-allowlist", "include/a.hpp"]
        (inc / "b.hpp").write_text("static const bool kCached = true;")
        self.cli(*args)
        (inc / "b.hpp").write_text("static std::atomic<bool> flag(false);")
        self.cli(*args, code=1)

    def test_static_cross_references(self):
        (self.root / "layouts_v0.json").write_text('{"layout_id":"x"}')
        (self.root / "oracles_v0.json").write_text('{"oracles":{"y":{"oracle_kind":"byte_bijection"}}}')
        data = dict(name="pack", layout_id="x", oracle_id="y", numerics_mode="EXACT",
                    input_domain="all bytes", tail_policy="reject", device_temp_bytes=0,
                    host_temp_bytes=0, workload_buckets=["x"])
        (self.root / "test_g0_manifest.json").write_text(json.dumps(data))
        self.cli("check", "--static", ".")
        data["lossless"] = True
        (self.root / "test_g0_manifest.json").write_text(json.dumps(data))
        self.cli("check", "--static", ".", code=1)

    def test_verify_recomputes_and_report_renders(self):
        identity = dict(host_id="h", oracle_id="o", profile_id="p", compiler_version="c",
                        driver_version="d", timing_domain="device_timestamp", baseline_artifact_sha256="0"*64)
        order = "ABBA ABBA BAAB ABBA BAAB BAAB".split()
        plan = dict(identity, expected_buckets=["a", "b"], order_seed=1, block_order=order,
                    aa_samples={"a": [.999, 1, 1.001], "b": [.998, 1, 1.002]})
        evidence = dict(identity, native=[1]*12, candidate=[1]*12, buckets=["a"]*3 + ["b"]*3,
                        block_order=order)
        doc = dict(ok=True, plan=plan, evidence=evidence, plan_sha256=_digest(plan),
                   evidence_sha256=_digest(evidence))
        path = self.root / "receipt.json"
        path.write_text(json.dumps(doc))
        self.assertTrue(json.loads(self.cli("verify", path, "--plan-sha256", doc["plan_sha256"]))["ok"])
        self.cli("verify", path, "--plan-sha256", "1"*64, code=1)
        self.assertIn("| b | pass |", self.cli("report", path, "--md"))
        evidence["native"] = [.9899]*12
        path.write_text(json.dumps(doc))
        self.assertIn("digest", self.cli("verify", path, code=1))
        doc["evidence_sha256"] = _digest(evidence)
        path.write_text(json.dumps(doc))
        self.assertFalse(json.loads(self.cli("verify", path, code=1))["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
