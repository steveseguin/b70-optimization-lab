import datetime as dt
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("efficiency-audit-metrics.py")
SPEC = importlib.util.spec_from_file_location("efficiency_audit_metrics", SCRIPT)
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)
HEADER = ",".join(METRICS.SCOREBOARD_COLUMNS)


def row(date, commit="win35", cards=1, speed="103.5", notes=""):
    return ",".join([date, commit, "v8", str(cards), speed, *([""] * 8), notes])


class InklingScoreboardTests(unittest.TestCase):
    def test_utc_date_window_keeps_duplicate_commit_labels_and_unquoted_notes(self):
        rows = [
            row("2026-11-23"),
            row("2026-11-24", notes="notes, with, commas"),
            row("2026-11-28", "f8cb2ae7", 6, speed="100.0"),
            row("2026-11-28", "f8cb2ae7", 6, speed="101.0"),
            row("2026-11-30", notes='"a quoted note, with a comma"'),
            row("2026-12-01"),
        ]
        result = METRICS.summarize_inkling_scoreboard("\n".join([HEADER, *rows]), dt.date(2026, 11, 30), 7)
        self.assertEqual(result["start_utc_date"], "2026-11-24")
        self.assertEqual(result["end_utc_date"], "2026-11-30")
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["by_utc_date"], {"2026-11-24": 1, "2026-11-28": 2, "2026-11-30": 1})
        self.assertEqual(result["malformed_rows_in_source"], 0)

    def test_invalid_fixed_columns_and_unknown_header(self):
        rows = [row("2026-11-29"), row("2026-11-31"), row("2026-11-30", cards=0),
                row("2026-11-30", speed="nan"), row("2026-11-30", speed=""), "short,row", ""]
        result = METRICS.summarize_inkling_scoreboard("\n".join([HEADER, *rows]), dt.date(2026, 11, 30), 1)
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["malformed_rows_in_source"], 5)
        with self.assertRaisesRegex(ValueError, "header"):
            METRICS.summarize_inkling_scoreboard("date,notes", dt.date(2026, 11, 30), 7)

    def test_cli_distinguishes_committed_rows_from_preregistered_campaigns(self):
        today = dt.datetime.now(dt.timezone.utc).date().isoformat()
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)

            def git(*args):
                subprocess.run(["git", "-C", temp, *args], check=True, capture_output=True)

            git("init", "-q")
            scoreboard = repo / METRICS.INKLING_SCOREBOARD
            scoreboard.parent.mkdir(parents=True)
            scoreboard.write_text(HEADER + "\n" + row(today) + "\n")
            campaign = repo / "experiments/other/data"
            campaign.mkdir(parents=True)
            (campaign / "arm-prereg.json").write_text('{"campaign_id": "arm"}')
            (campaign / "arm-result.json").write_text('{"campaign_id": "arm", "status": "passed"}')
            git("add", ".")
            git("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "Fixture")
            scoreboard.write_text(HEADER + "\n" + row(today) + "\n" + row(today) + "\n")
            markdown = repo / "report.md"
            result = json.loads(subprocess.check_output(
                [sys.executable, str(SCRIPT), "--repo", temp, "--days", "7", "--markdown", str(markdown)]))
            self.assertEqual(result["inkling_published_measurement_rows"]["total"], 1)
            self.assertEqual(result["campaigns_total"], 1)
            self.assertEqual(result["campaigns_by_lane_outcome"], {"other": {"accepted": 1}})
            self.assertEqual(result["prereg_to_result_latency_hours"], {"median": 0, "max": 0, "n": 1})
            self.assertIn("not campaigns or total attempts", markdown.read_text())


if __name__ == "__main__":
    unittest.main()
