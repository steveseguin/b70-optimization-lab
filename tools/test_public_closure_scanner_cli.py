"""Exercise package selection and its exit status without network or full checkout."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCANNER = Path(__file__).with_name("public-closure-scanner.py")


class PackageSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        for dirname in ("packages", "repro", "tools"):
            (self.repo / dirname).mkdir()
        shutil.copyfile(SCANNER, self.repo / "tools" / SCANNER.name)
        packages = [
            {"id": "clean", "guide": "repro/clean.md", "manifest": "packages/clean.json", "status": "candidate"},
            {"id": "broken", "guide": "repro/missing.md", "manifest": "packages/broken.json", "status": "candidate"},
        ]
        guides = [
            {"id": "duplicate-guide", "guide": "repro/clean.md", "classification": "published"},
            {"id": "info", "guide": "repro/missing-info.md", "classification": "lab-replay"},
        ]
        (self.repo / "packages/catalog.json").write_text(json.dumps({"packages": packages}))
        (self.repo / "repro/guide-catalog.json").write_text(json.dumps({"guides": guides}))
        (self.repo / "repro/clean.md").write_text("# Fixture\n")
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(["git", "-C", str(self.repo), "add", "."], check=True)

    def scan(self, *ids):
        report = self.repo / "report.json"
        args = [flag for name in ids for flag in ("--package", name)]
        result = subprocess.run([sys.executable, str(self.repo / "tools" / SCANNER.name),
                                 "--offline", "--out", str(report), *args],
                                text=True, capture_output=True, check=False)
        return result, json.loads(report.read_text()) if report.exists() else None

    def test_unknown_id_fails_without_an_empty_success_report(self):
        for name in ("cleen", "duplicate-guide"):
            with self.subTest(name=name):
                result, report = self.scan(name)
                self.assertEqual(result.returncode, 2)
                self.assertIn(name, result.stderr)
                self.assertIsNone(report)

    def test_unknown_id_fails_even_with_a_valid_id(self):
        result, report = self.scan("clean", "missing")
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing", result.stderr)
        self.assertIsNone(report)

    def test_known_package_and_informational_guide_keep_their_status(self):
        result, report = self.scan("clean", "info")
        self.assertEqual(result.returncode, 0)
        self.assertEqual([entry["id"] for entry in report], ["clean", "info"])
        self.assertTrue(report[1]["informational"])
        self.assertIn("missing_path", report[1]["findings"])

    def test_real_blocking_findings_still_fail(self):
        for selection in (("broken",), ()):
            with self.subTest(selection=selection):
                result, report = self.scan(*selection)
                self.assertEqual(result.returncode, 1)
                self.assertTrue(any(entry["id"] == "broken" for entry in report))
