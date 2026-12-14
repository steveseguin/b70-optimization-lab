import datetime as dt
import importlib.util
import json
import os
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


class MeasurementCoverageTests(unittest.TestCase):
    def test_latest_valid_row_can_predate_the_reporting_window(self):
        today = dt.date(2026, 12, 7)
        data = "\n".join([HEADER, row("2026-12-05"), row("2026-12-06", speed="nan"), row("2026-12-08")])
        scored = METRICS.summarize_inkling_scoreboard(data, today, 1)
        self.assertEqual(scored["total"], 0)
        self.assertEqual(scored["latest_valid_utc_date"], "2026-12-05")

    def test_cli_separates_arcane_source_changes_from_measurement_rows(self):
        today = dt.datetime.now(dt.timezone.utc).date()
        row_day = today - dt.timedelta(days=2)
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)

            def git(*args, stamp=None):
                env = os.environ.copy()
                if stamp:
                    env.update(GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)
                subprocess.run(["git", "-C", temp, *args], check=True, capture_output=True, env=env)

            def commit(path, contents, stamp, subject):
                f = repo / path
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(contents)
                git("add", path)
                git("-c", "user.name=Test", "-c", "user.email=test@example.test",
                    "commit", "-qm", subject, stamp=stamp)

            def report():
                markdown = repo / "report.md"
                result = json.loads(subprocess.check_output(
                    [sys.executable, str(SCRIPT), "--repo", temp, "--days", "7", "--markdown", str(markdown)]))
                return result, markdown.read_text()

            git("init", "-q")
            commit(METRICS.INKLING_SCOREBOARD, HEADER + "\n" + row(str(row_day)) + "\n",
                   f"{row_day}T12:00:00+00:00", "Inkling win")
            source = "experiments/own-xpu-runtime/b70-engine/src/test-fixture.hpp"
            commit(source, "same UTC day", f"{row_day}T22:00:00+00:00", "Inkling source edit")
            commit("experiments/own-xpu-runtime/notes/report.md", "notes only",
                   f"{today - dt.timedelta(days=1)}T12:00:00+00:00", "Audit note")
            quiet, _ = report()
            self.assertEqual(quiet["inkling_measurement_coverage"]["status"], "no_later_arcane_source_changes")
            self.assertEqual(quiet["inkling_measurement_coverage"]["later_arcane_source_commits"], 0)

            # In Git's local offset this is still row_day; the UTC date is the following day.
            commit(source, "new UTC day", f"{row_day}T23:30:00-02:00", "Renamed series without a ledger row")
            # A working-tree ledger edit must not clear the warning.
            (repo / METRICS.INKLING_SCOREBOARD).write_text(HEADER + "\n" + row(str(today)) + "\n")
            result, markdown = report()
            signal = result["inkling_measurement_coverage"]
            self.assertEqual(signal["status"], "arcane_source_changes_after_latest_row")
            self.assertEqual(signal["latest_inkling_row_utc_date"], str(row_day))
            self.assertEqual(signal["later_arcane_source_commits"], 1)
            self.assertEqual(result["inkling_published_measurement_rows"]["total"], 1)
            self.assertIn("not a measurement count", markdown)

            commit(METRICS.INKLING_SCOREBOARD, "malformed header\n", f"{today}T00:01:00+00:00", "Corrupt ledger")
            missing, _ = report()
            self.assertIsNone(missing["inkling_published_measurement_rows"])
            self.assertEqual(missing["inkling_measurement_coverage"]["status"], "ledger_unavailable")

    def test_legacy_ledger_path_and_arcane_tree_both_count(self):
        # Wave-16A: the ledger moved under archive/ and the source under arcane/; a pre-move checkout (ledger at the
        # old path) still reads its rows, and a post-move arcane/include edit still counts as Arcane source work.
        today = dt.datetime.now(dt.timezone.utc).date()
        row_day = today - dt.timedelta(days=2)
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)

            def commit(path, contents, stamp, subject):
                env = dict(os.environ, GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)
                f = repo / path
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(contents)
                subprocess.run(["git", "-C", temp, "add", path], check=True, capture_output=True)
                subprocess.run(["git", "-C", temp, "-c", "user.name=Test", "-c", "user.email=test@example.test",
                                "commit", "-qm", subject], check=True, capture_output=True, env=env)

            subprocess.run(["git", "-C", temp, "init", "-q"], check=True, capture_output=True)
            commit(METRICS.LEGACY_INKLING_SCOREBOARD, HEADER + "\n" + row(str(row_day)) + "\n",
                   f"{row_day}T12:00:00+00:00", "Inkling win (pre-move path)")
            commit("arcane/include/kernels/dpas/fixture.hpp", "edit", f"{today}T00:30:00+00:00", "Arcane edit")
            # The index has the archive path, but the committed row is still at the legacy path.
            (repo / METRICS.INKLING_SCOREBOARD).parent.mkdir(parents=True)
            subprocess.run(["git", "-C", temp, "mv", METRICS.LEGACY_INKLING_SCOREBOARD, METRICS.INKLING_SCOREBOARD],
                           check=True, capture_output=True)
            result = json.loads(subprocess.check_output(
                [sys.executable, str(SCRIPT), "--repo", temp, "--days", "7", "--markdown", str(repo / "r.md")]))
            self.assertEqual(result["inkling_published_measurement_rows"]["source"],
                             METRICS.LEGACY_INKLING_SCOREBOARD)
            self.assertEqual(result["inkling_published_measurement_rows"]["total"], 1)
            signal = result["inkling_measurement_coverage"]
            self.assertEqual(signal["status"], "arcane_source_changes_after_latest_row")
            self.assertEqual(signal["later_arcane_source_commits"], 1)
            for path in ("arcane/src", "arcane/tools", "arcane/include", "experiments/own-xpu-runtime/shared"):
                self.assertIn(path, signal["arcane_source_paths"])

    def test_discovers_arcane_top_level_lane_and_wave_receipts(self):
        today = dt.datetime.now(dt.timezone.utc).date().isoformat()
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)

            def git(*args):
                subprocess.run(["git", "-C", temp, *args], check=True, capture_output=True)

            git("init", "-q")
            (repo / "arcane/src").mkdir(parents=True)
            (repo / "arcane/src/engine.hpp").write_text("// engine\n")
            rn = repo / "docs/release-notes"
            rn.mkdir(parents=True)
            (rn / "arcane-v2.0d-ok-receipts.json").write_text(json.dumps({
                "wave": "Wave-20D",
                "status": "ok",
                "total_new_gpu_faults": 0,
            }))
            (rn / "arcane-v2.0e-fault-receipts.json").write_text(json.dumps({
                "wave": "Wave-20E",
                "status": "ok",
                "total_new_gpu_faults": 1,
                "notes": "engine reset observed",
            }))
            (rn / "arcane-v2.0-sweep-receipts.json").write_text(json.dumps({
                "title": "Sweep summary only",
                "sections": [],
            }))
            git("add", ".")
            git("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "Arcane wave receipts")
            result = json.loads(subprocess.check_output(
                [sys.executable, str(SCRIPT), "--repo", temp, "--days", "7"]))
            self.assertIn("arcane", result["days_since_last_commit_by_lane"])
            self.assertEqual(result["campaigns_total"], 2)
            self.assertEqual(result["campaigns_by_lane_outcome"], {"arcane": {"accepted": 1, "aborted-infra": 1}})
            self.assertEqual(len(result["infra_event_files"]), 1)
            self.assertEqual(result["infra_event_files"][0]["file"], "docs/release-notes/arcane-v2.0e-fault-receipts.json")

    def test_ok_and_wave_fallback_do_not_misclassify_or_detach_campaigns(self):
        self.assertEqual(METRICS.result_outcome({"status": "not-ok"})[0], "rejected")
        self.assertEqual(METRICS.outcome("Preflight OK. Campaign rejected."), "rejected")
        self.assertEqual(METRICS.outcome("Preflight OK. engine reset"), "aborted-infra")
        self.assertEqual(METRICS.result_outcome({"status": "ok"})[0], "accepted")
        today = dt.datetime.now(dt.timezone.utc).date().isoformat()
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            subprocess.run(["git", "-C", temp, "init", "-q"], check=True, capture_output=True)
            camp = repo / "experiments/lane/data"
            camp.mkdir(parents=True)
            (camp / "arm-prereg.json").write_text('{"campaign_id": "arm-1"}')
            (camp / "arm-result.json").write_text('{"wave": "Wave-20E", "passed": false}')
            subprocess.run(["git", "-C", temp, "add", "."], check=True, capture_output=True)
            subprocess.run(
                ["git", "-C", temp, "-c", "user.name=Test", "-c", "user.email=test@example.test",
                 "commit", "-qm", "Prereg and result with wave field"],
                check=True, capture_output=True,
            )
            result = json.loads(subprocess.check_output(
                [sys.executable, str(SCRIPT), "--repo", temp, "--days", "7"]))
            self.assertEqual(result["campaigns_total"], 1)
            self.assertEqual(result["campaigns_by_lane_outcome"], {"lane": {"rejected": 1}})


if __name__ == "__main__":
    unittest.main()
