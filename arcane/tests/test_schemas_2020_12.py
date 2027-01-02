# SPDX-License-Identifier: MIT-0
"""Positive and negative tests for Draft 2020-12 schemas and tools/validate_schemas.py."""
from __future__ import annotations

import copy
import glob
import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
CLI_DIR = REPO_ROOT / "cli"
for _p in (str(TOOLS_DIR), str(CLI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate_schemas as vs  # noqa: E402
import gguf_security_preflight as preflight  # noqa: E402
from b70_cli.catalog import built_in_catalog, entry_to_dict  # noqa: E402
from b70_cli.doctor import evaluate_hardware_fit  # noqa: E402
from b70_cli.hardware import report_to_dict, run_doctor  # noqa: E402


class TestSchemaWellFormedness(unittest.TestCase):
    def test_all_expected_schemas_are_valid_draft_2020_12(self) -> None:
        schemas = vs.load_schemas()
        for name in vs.EXPECTED_SCHEMAS:
            self.assertIn(name, schemas, f"missing schemas/{name}")
        for name, doc in schemas.items():
            with self.subTest(schema=name):
                self.assertEqual(vs.validate_schema_document(doc, path=name), [])

    def test_rejects_malformed_schema_documents(self) -> None:
        base = {
            "$schema": vs.DRAFT_2020_12,
            "$id": "https://example.invalid/test.schema.json",
            "type": "object",
            "properties": {"x": {"type": "integer"}},
        }
        cases = (
            ("bad_schema_uri", {**base, "$schema": "http://json-schema.org/draft-07/schema#"}),
            ("missing_id", {k: v for k, v in base.items() if k != "$id"}),
            ("invalid_type", {**base, "type": "hashmap"}),
            ("bad_regex", {**base, "properties": {"s": {"type": "string", "pattern": "[unclosed"}}}),
            ("bad_ref", {**base, "properties": {"s": {"$ref": "#/$defs/missing"}}}),
            ("inverted_bounds", {**base, "properties": {"n": {"type": "integer", "minimum": 10, "maximum": 5}}}),
            ("negative_min_length", {**base, "properties": {"s": {"type": "string", "minLength": -1}}}),
            ("duplicate_required", {**base, "required": ["x", "x"]}),
            ("empty_enum", {**base, "properties": {"e": {"enum": []}}}),
            ("unknown_keyword", {**base, "bogusKeyword": True}),
        )
        for label, doc in cases:
            with self.subTest(case=label):
                errs = vs.validate_schema_document(doc)
                self.assertTrue(errs, f"expected meta-validation error for {label}")


class TestRealRepoPayloadsAndNegatives(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schemas = vs.load_schemas()
        cls.doctor_doc = report_to_dict(run_doctor(REPO_ROOT))
        cls.fit_doc = evaluate_hardware_fit(
            model="gemma-4-26b-a4b",
            slots=4,
            ctx=8192,
            kv="q8_0",
            mode="balanced",
            gpu_vram_mb=32768,
            commit_status={"commit_limit_mb": 98304, "commit_avail_mb": 65536, "phys_total_mb": 65536, "source": "unit"},
        )
        cls.catalog_list = [entry_to_dict(e) for e in built_in_catalog()]
        cls.preflight_clean = preflight.scan_gguf_bytes(
            vs.build_synthetic_clean_gguf(), name="unit-clean.gguf"
        ).to_dict()
        cls.preflight_bad = preflight.scan_gguf_bytes(
            b"NOPE" + b"\x00" * 20, name="unit-bad.gguf"
        ).to_dict()
        cls.receipt_files = sorted(
            glob.glob(str(REPO_ROOT / "docs" / "release-notes" / "arcane-v2.*-universal-release-receipts.json"))
        )

    def _errors(self, schema_name: str, payload: object) -> list[str]:
        doc = self.schemas[schema_name]
        return vs.validate_instance(payload, doc, doc, path="$")

    def test_doctor_v2_positive_and_negatives(self) -> None:
        self.assertEqual(self._errors("doctor-v2.schema.json", self.doctor_doc), [])

        missing = copy.deepcopy(self.doctor_doc)
        del missing["checks_v2"]
        self.assertTrue(self._errors("doctor-v2.schema.json", missing))

        wrong_const = copy.deepcopy(self.doctor_doc)
        wrong_const["schema_version"] = 1
        self.assertTrue(self._errors("doctor-v2.schema.json", wrong_const))

        bool_as_int = copy.deepcopy(self.doctor_doc)
        bool_as_int["b70_count"] = True
        self.assertTrue(self._errors("doctor-v2.schema.json", bool_as_int))

        bad_enum = copy.deepcopy(self.doctor_doc)
        bad_enum["checks_v2"][0]["status"] = "maybe"
        self.assertTrue(self._errors("doctor-v2.schema.json", bad_enum))

        bad_pattern = copy.deepcopy(self.doctor_doc)
        bad_pattern["checks_v2"][0]["id"] = "Bad-Check-Id"
        self.assertTrue(self._errors("doctor-v2.schema.json", bad_pattern))

        extra = copy.deepcopy(self.doctor_doc)
        extra["unexpected_field"] = 123
        self.assertTrue(self._errors("doctor-v2.schema.json", extra))

    def test_fit_v1_positive_and_negatives(self) -> None:
        self.assertEqual(self._errors("fit-v1.schema.json", self.fit_doc), [])

        missing = copy.deepcopy(self.fit_doc)
        del missing["required_commit_mb"]
        self.assertTrue(self._errors("fit-v1.schema.json", missing))

        bad_fit = copy.deepcopy(self.fit_doc)
        bad_fit["fit"] = "unknown"
        self.assertTrue(self._errors("fit-v1.schema.json", bad_fit))

        bad_slots = copy.deepcopy(self.fit_doc)
        bad_slots["slots"] = 0
        self.assertTrue(self._errors("fit-v1.schema.json", bad_slots))

        float_slots = copy.deepcopy(self.fit_doc)
        float_slots["slots"] = 2.5
        self.assertTrue(self._errors("fit-v1.schema.json", float_slots))

        extra = copy.deepcopy(self.fit_doc)
        extra["extra"] = "nope"
        self.assertTrue(self._errors("fit-v1.schema.json", extra))

    def test_catalog_v2_positive_and_negatives(self) -> None:
        self.assertTrue(self.catalog_list)
        self.assertEqual(self._errors("catalog-v2.schema.json", self.catalog_list), [])
        self.assertEqual(self._errors("catalog-v2.schema.json", self.catalog_list[0]), [])

        bad_entry = copy.deepcopy(self.catalog_list[0])
        bad_entry["tier"] = 3
        self.assertTrue(self._errors("catalog-v2.schema.json", bad_entry))

        missing = copy.deepcopy(self.catalog_list[0])
        del missing["architecture"]
        self.assertTrue(self._errors("catalog-v2.schema.json", missing))

        extra = copy.deepcopy(self.catalog_list[0])
        extra["extra_prop"] = True
        self.assertTrue(self._errors("catalog-v2.schema.json", extra))

        bad_container = {"items": self.catalog_list}
        self.assertTrue(self._errors("catalog-v2.schema.json", bad_container))

    def test_gguf_preflight_v1_positive_and_negatives(self) -> None:
        self.assertEqual(self._errors("gguf-preflight-v1.schema.json", self.preflight_clean), [])
        self.assertTrue(self.preflight_bad["findings"])
        self.assertEqual(self._errors("gguf-preflight-v1.schema.json", self.preflight_bad), [])

        bad_schema = copy.deepcopy(self.preflight_clean)
        bad_schema["schema"] = "b70.gguf_security_preflight.v9"
        self.assertTrue(self._errors("gguf-preflight-v1.schema.json", bad_schema))

        bad_finding = copy.deepcopy(self.preflight_bad)
        bad_finding["findings"][0]["severity"] = "INFO"
        self.assertTrue(self._errors("gguf-preflight-v1.schema.json", bad_finding))

        bad_code = copy.deepcopy(self.preflight_bad)
        bad_code["findings"][0]["code"] = "lowercase_code"
        self.assertTrue(self._errors("gguf-preflight-v1.schema.json", bad_code))

        extra = copy.deepcopy(self.preflight_clean)
        extra["disallowed"] = 1
        self.assertTrue(self._errors("gguf-preflight-v1.schema.json", extra))

    def test_release_receipts_v1_all_real_files_and_negatives(self) -> None:
        self.assertGreaterEqual(len(self.receipt_files), 8)
        sample = None
        for rp in self.receipt_files:
            doc = json.loads(Path(rp).read_text(encoding="utf-8"))
            if sample is None:
                sample = doc
            with self.subTest(receipt=Path(rp).name):
                self.assertEqual(self._errors("release-receipts-v1.schema.json", doc), [])

        assert sample is not None
        missing_tag = copy.deepcopy(sample)
        del missing_tag["tag"]
        self.assertTrue(self._errors("release-receipts-v1.schema.json", missing_tag))

        bad_sha = copy.deepcopy(sample)
        bad_sha["asset"]["sha256"] = "not-a-sha256"
        self.assertTrue(self._errors("release-receipts-v1.schema.json", bad_sha))

        bad_ts = copy.deepcopy(sample)
        bad_ts["timestamp_utc"] = "2026-12-30 07:25:00"
        self.assertTrue(self._errors("release-receipts-v1.schema.json", bad_ts))

        extra_asset = copy.deepcopy(sample)
        extra_asset["asset"]["unexpected"] = True
        self.assertTrue(self._errors("release-receipts-v1.schema.json", extra_asset))

        # Root allows wave-specific extension blocks
        wave_ext = copy.deepcopy(sample)
        wave_ext["custom_wave_benchmark"] = {"tok_s": 123.4}
        self.assertEqual(self._errors("release-receipts-v1.schema.json", wave_ext), [])

    def test_cli_validator_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", str(TOOLS_DIR / "validate_schemas.py")],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("Schema validation PASS:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
