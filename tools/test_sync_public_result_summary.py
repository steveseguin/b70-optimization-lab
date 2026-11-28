import importlib.util
import json
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("sync-public-result-summary.py")
SPEC = importlib.util.spec_from_file_location("sync_public_result_summary", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class PublicResultSummaryTests(unittest.TestCase):
    def test_readme_summary_is_current_and_complete(self) -> None:
        readme = MODULE.README.read_text(encoding="utf-8")
        block = readme.split(MODULE.START, 1)[1].split(MODULE.END, 1)[0]
        self.assertEqual(MODULE.update(check=True), 0)

        catalog = json.loads(MODULE.CATALOG.read_text(encoding="utf-8"))
        for package in catalog["packages"]:
            with self.subTest(package=package["id"]):
                directory = (MODULE.ROOT / package["manifest"]).parent
                link = directory.relative_to(MODULE.README.parent).as_posix()
                self.assertIn(f"[{package['name']}]({link}/)", block)
                self.assertIn(f"[reproduction guide](../{package['guide']})", block)
                metric = package["library"].get("featured_metric")
                if metric is None:
                    self.assertIn(
                        MODULE.missing_headline_label(package["library"]), block
                    )
                else:
                    self.assertIn(
                        MODULE.format_value(float(metric["value"])), block
                    )

    def test_qwen_fp8_selected_and_negative_values_are_not_conflated(self) -> None:
        readme = MODULE.README.read_text(encoding="utf-8")
        block = readme.split(MODULE.START, 1)[1].split(MODULE.END, 1)[0]
        homepage = (MODULE.ROOT / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("58.391033", block)
        self.assertNotIn("146.814418", block)
        self.assertNotIn("158.60211", block)
        self.assertNotIn(">58.39&dagger;</a>", homepage)
        self.assertNotIn(">146.81&dagger;</a>", homepage)
        self.assertNotIn("Our fastest Qwen3.8 experiment", homepage)


if __name__ == "__main__":
    unittest.main()
