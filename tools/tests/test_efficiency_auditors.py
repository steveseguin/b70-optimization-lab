"""Local, lightweight regression tests; no network, runtime, or Git mutations."""
import contextlib
import datetime as dt
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = load("efficiency_metrics", "scripts/efficiency-audit-metrics.py")
scanner = load("closure_scanner", "tools/public-closure-scanner.py")


class MetricsTests(unittest.TestCase):
    def run_main(self, flags=(), shallow=False, fetch_error=False, empty_window=False):
        now = dt.datetime.now(dt.timezone.utc)
        stamp = (now - dt.timedelta(days=2)).isoformat()
        calls = []

        def git(repo, *args):
            nonlocal shallow
            calls.append(args)
            if args[0] == "rev-parse":
                return str(shallow).lower()
            if args[0] == "fetch":
                if fetch_error:
                    raise subprocess.CalledProcessError(1, ["git", *args])
                shallow = False
                return ""
            if args[0] == "ls-files":
                return "experiments/idle/README.md\0"
            if "-1" in args:
                return stamp
            if "--diff-filter=A" in args:
                return ""
            if empty_window:
                return ""
            return f"abcdef\x1f{stamp}\x1fCodex Agent\x1fagent@example.com\x1fTest\x1fCo-Authored-By: Claude <c@example.com>\nco-authored-by: Human <h@example.com>\nCo-Authored-By: Claude <c@example.com>\x1e"

        output, errors = io.StringIO(), io.StringIO()
        with patch.object(metrics, "git", side_effect=git), patch("sys.argv", ["metrics", *flags]), contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            try:
                code = metrics.main()
            except SystemExit as exc:
                code = exc.code
        return code, json.loads(output.getvalue()) if output.getvalue() else None, errors.getvalue(), calls

    def test_shallow_requires_opt_in_without_fetch(self):
        code, data, errors, calls = self.run_main(shallow=True)
        self.assertNotEqual(code, 0)
        self.assertIsNone(data)
        self.assertIn("shallow repository", errors)
        self.assertFalse(any(c[0] == "fetch" for c in calls))

    def test_allow_shallow_warns_and_preserves_author(self):
        code, data, errors, calls = self.run_main(["--allow-shallow"], shallow=True)
        self.assertEqual(code, 0)
        self.assertTrue(data["shallow"])
        self.assertTrue(data["warnings"])
        self.assertIn("warning", errors)
        self.assertEqual(data["commits_by_author"], {"Codex Agent": 1})
        self.assertEqual(data["co_authors"], {"Claude": 1, "Human": 1})
        self.assertAlmostEqual(data["days_since_last_commit"], 2, places=2)
        self.assertAlmostEqual(data["days_since_last_commit_by_lane"]["idle"], 2, places=2)
        self.assertFalse(any(c[0] == "fetch" for c in calls))

    def test_unshallow_only_fetches_when_requested(self):
        code, data, _, calls = self.run_main(["--unshallow"], shallow=True)
        self.assertEqual(code, 0)
        self.assertFalse(data["shallow"])
        self.assertEqual([c for c in calls if c[0] == "fetch"], [("fetch", "--unshallow")])
        code, _, errors, _ = self.run_main(["--unshallow"], shallow=True, fetch_error=True)
        self.assertNotEqual(code, 0)
        self.assertIn("fetch --unshallow failed", errors)

    def test_empty_window_still_reports_age(self):
        code, data, _, _ = self.run_main(empty_window=True)
        self.assertEqual(code, 0)
        self.assertEqual(data["commits_total"], 0)
        self.assertEqual(data["campaigns_total"], 0)
        self.assertAlmostEqual(data["days_since_last_commit"], 2, places=2)
        self.assertAlmostEqual(data["days_since_last_commit_by_lane"]["idle"], 2, places=2)

    def test_recursive_campaigns_notes_duplicates_and_summary_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                "experiments/lane/data/flat-prereg.json": {"campaign": "same"},
                "experiments/lane/data/nested/deep/preregistration.json": {"campaign_id": "same", "different": True},
                "experiments/lane/data/nested/deep/summary.json": {"passed": True, "promoted": False},
                "experiments/lane/data/alone/summary.json": {"closure": {"status": "closed-after-gpu-fault"}, "reference": {"passed": True}},
                "experiments/lane/notes/note-prereg.md": "Planned test",
                "experiments/lane/data/note/summary.json": {"promoted": True},
                "experiments/lane/notes/narrative-prereg.md": "Planned test",
                "experiments/lane/notes/narrative.md": "status: rejected",
                "experiments/lane/notes/day1-explicit-prereg.md": "Planned test",
                "experiments/lane/notes/day2-an-entirely-different-title.md": "Preregistration: `day1-explicit-prereg.md`\nstatus: rejected",
                "experiments/lane/data/old-prereg.json": {"campaign": "old"},
                "experiments/lane/data/old/summary.json": {"passed": True},
                "experiments/other/data/alone/summary.json": {"passed": False},
                "experiments/lane/data/untracked/summary.json": {"passed": True},
            }
            for rel, value in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(value) if isinstance(value, dict) else value)
            tracked = [p for p in files if "untracked" not in p]
            start = dt.datetime(2026, 10, 1, tzinfo=dt.timezone.utc)
            added = {p: start + dt.timedelta(hours=2 if p.endswith("summary.json") else 0) for p in tracked}
            del added["experiments/lane/data/old-prereg.json"]
            with patch.object(metrics, "_ADDED", added):
                rows = metrics.discover_campaigns(root, start - dt.timedelta(days=1), tracked)
            self.assertEqual(len(rows), 6)
            rows = {(r["lane"], r["campaign"]): r for r in rows}
            same = rows["lane", "same"]
            self.assertEqual(len(same["prereg_files"]), 2)
            self.assertEqual(same["outcome"], "accepted")
            self.assertEqual(same["latency_hours"], 2)
            self.assertIsNone(rows["lane", "alone"]["prereg_committed"])
            self.assertIsNone(rows["lane", "alone"]["latency_hours"])
            self.assertEqual(rows["lane", "alone"]["outcome"], "aborted-infra")
            self.assertEqual(rows["other", "alone"]["outcome"], "rejected")
            self.assertEqual(rows["lane", "note"]["outcome"], "accepted")
            self.assertEqual(rows["lane", "narrative"]["outcome"], "rejected")
            self.assertEqual(rows["lane", "day1-explicit"]["outcome"], "rejected")


class ClosureTests(unittest.TestCase):
    def test_release_failures_are_unavailable_not_empty(self):
        for exc in (FileNotFoundError(), subprocess.CalledProcessError(1, ["gh"])):
            cache = {}
            with patch.object(scanner.subprocess, "run", side_effect=exc) as run, contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertIsNone(scanner.release_assets("v1", cache))
                self.assertIsNone(scanner.release_assets("v1", cache))
            self.assertEqual(run.call_count, 1)
            self.assertIn("unavailable", errors.getvalue())
        with patch.object(scanner.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout="")):
            self.assertEqual(scanner.release_assets("v1", {}), set())

    def test_dynamic_paths_not_truncated_and_equals_is_literal(self):
        self.assertEqual(scanner.repo_paths('f"repro/qwen35-{model}/run.py"'), [])
        self.assertEqual(scanner.repo_paths('repro/foo-*.patch results/run${attempt}.json'), [])
        self.assertEqual(scanner.repo_paths('/workspace/repro/foo.py /opt/scripts/bar.py'), [])
        self.assertEqual(scanner.repo_paths('experiments/lane/E=64.json'), ['experiments/lane/E=64.json'])

    def test_container_context_preserves_host_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                "repro/lane/README.md": "repro/lane/Dockerfile repro/lane/host.sh https://github.com/steveseguin/b70-optimization-lab/releases/download/v1/asset.tgz",
                "repro/lane/Dockerfile": 'FROM base\nENV CCL_KERNEL_PATH=/opt/ccl/lib \\\n    PYTHONPATH=/workspace/src\nRUN python scripts/image-only.py\nRUN python - <<\'PY\'\nprint("/opt/internal")\nPY\nCOPY repro/lane/container.sh /opt/serve.sh\nCOPY scripts/missing-input.py /opt/input.py\nCOPY --from=builder scripts/generated.py /opt/generated.py\nENTRYPOINT ["/opt/serve.sh"]\n',
                "repro/lane/container.sh": "export CCL_KERNEL_PATH=/opt/ccl/lib\npython scripts/in-image.py\n",
                "repro/lane/host.sh": 'docker run -e CCL_KERNEL_PATH=/opt/ccl/lib --workdir /opt/work --mount type=bind,source=/mnt/real-input,target=/opt/dest -v "$SOURCE:/opt/application" image\ncat /opt/host-only/input\ncat /opt/vllm-src-host/input\n',
            }
            for rel, content in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            pkg = {"id": "test", "guide": "repro/lane/README.md", "manifest": "packages/test/package.json"}
            with patch.object(scanner, "ROOT", root):
                entries = scanner.container_entrypoints(set(files))
                self.assertEqual(entries, {"repro/lane/container.sh"})
                report = scanner.scan_package(pkg, set(files), {"v1": None}, entries)
            self.assertTrue(report["release_assets_unavailable"])
            self.assertTrue(report["warnings"])
            self.assertNotIn("missing_release_asset", report["findings"])
            missing = {x["path"] for x in report["findings"]["missing_path"]}
            self.assertEqual(missing, {"scripts/missing-input.py"})
            hosts = {x["path"] for x in report["findings"]["host_path_hardcoded"]}
            self.assertEqual(hosts, {"/mnt/real-input", "/opt/host-only/input", "/opt/vllm-src-host/input"})



class WaveCampaignAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "results").mkdir()
        self.now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
        self.since = self.now - dt.timedelta(days=2)

    def write(self, rel: str, content) -> str:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(content) if isinstance(content, (dict, list)) else content, encoding="utf-8")
        return rel

    def run_discover(self, paths, added_map=None, current_md=None):
        if current_md is not None:
            self.write("CURRENT.md", current_md)
        tracked = [p for p in paths if (self.root / p).is_file()]
        if added_map is None:
            added_map = {p: self.now - dt.timedelta(hours=3) for p in tracked}
        with patch.object(metrics, "_ADDED", dict(added_map)):
            rows = metrics.discover_campaigns(self.root, self.since, tracked)
        return [r for r in rows if r.get("lane") == "results"], list(metrics._LAST_AMBIGUOUS_WAVE_FILES)

    def test_w49_alias_md_json_and_aux_join_without_subtest_accept(self):
        cur = (
            "- Dec 28 (UTC) **Wave-49 — DeepSeek 1-TU tune (ok=True in text but no receipt status):**\n"
            "  - Receipts: `results/deepseek41-wave49.{json,md}` and [aux](results/w49-extra-abba.json).\n"
            "  - Next — Wave-50 (mention of another wave must not merge Wave-49 here).\n"
        )
        p_json = self.write("results/deepseek41-wave49.json", {
            "wave": "W49", "live_6x_b70_ep6": {"ok": True, "requested_stages_ok": True},
        })
        p_md = self.write("results/deepseek41-wave49.md", "# Wave-49 receipt\nAll subtests passed. W49_LIVE_DONE ok=True\n")
        p_aux = self.write("results/w49-extra-abba.json", {"aux": "linked only, no wave field"})
        waves, amb = self.run_discover([p_json, p_md, p_aux], current_md=cur)
        self.assertEqual(len(waves), 1)
        w = waves[0]
        self.assertEqual(w["wave"], "Wave-49")
        self.assertEqual(w["campaign"], "Wave-49")
        self.assertEqual(w["result_files"], sorted([p_json, p_md, p_aux]))
        # Never infer accepted from subtest ok=True or prose PASS.
        self.assertEqual(w["outcome"], "unknown")
        self.assertEqual(amb, [])
        self.assertEqual(metrics.normalize_wave_id("W49"), metrics.normalize_wave_id("Wave-49"))
        self.assertEqual(metrics.normalize_wave_id("wave49"), "Wave-49")

    def test_nc1_nc2_nc3_shapes_and_prose_vs_bounded_faults(self):
        cur = (
            "- Dec 28 (UTC) **Wave-NC1 — Bring-up:** Receipts: `results/nemochonk-1x-wave1.{json,md}`.\n"
            "- Dec 28 (UTC) **Wave-NC2 — Cache:** Receipts: `results/nemochonk-1x-wave2.{json,md}`.\n"
            "- Dec 28 (UTC) **Wave-NC3 — OOD:** Receipts: `results/nemochonk-1x-wave3.{json,md}`.\n"
        )
        paths = [
            self.write("results/nemochonk-1x-wave1.json", {"title": "Wave-NC1 bring-up", "status": "PASS", "pass": True}),
            self.write("results/nemochonk-1x-wave1.md", "# Wave-NC1\n**`TOTAL_NEW_GPU_FAULTS = 0`** prose only\n"),
            self.write("results/nemochonk-1x-wave2.json", {
                "pass": True, "TOTAL_NEW_GPU_FAULTS": 0, "aborted_reason": None,
                "journal_fault_count_baseline": 4468, "journal_fault_count_after": 4468,
            }),
            self.write("results/nemochonk-1x-wave2.md", (
                "# Wave-NC2 — Receipt\n"
                "Earlier `rollback_xetile16` on intermediate binary `3c2b1ab0` hit `6` `Engine memory CAT error` faults.\n"
                "Final binary completed 11/11 runs with `TOTAL_NEW_GPU_FAULTS=0`.\n"
            )),
            self.write("results/nemochonk-1x-wave3.json", {
                "pass": True, "TOTAL_NEW_GPU_FAULTS": 0, "fail_closed_errors": [],
            }),
            self.write("results/nemochonk-1x-wave3.md", "# Wave-NC3\n`pass=true`, `TOTAL_NEW_GPU_FAULTS=0`\n"),
        ]
        waves, _ = self.run_discover(paths, current_md=cur)
        self.assertEqual(len(waves), 3)
        by = {w["wave"]: w for w in waves}
        self.assertEqual(set(by), {"Wave-NC1", "Wave-NC2", "Wave-NC3"})

        nc1 = by["Wave-NC1"]
        self.assertEqual(nc1["outcome"], "accepted")
        self.assertEqual(nc1["fault_coverage"], "unknown")  # prose zero is not a structured count
        self.assertIsNone(nc1["total_new_gpu_faults"])
        self.assertEqual(len(nc1["result_files"]), 2)

        nc2 = by["Wave-NC2"]
        self.assertEqual(nc2["outcome"], "accepted")  # pass=True at campaign level
        self.assertEqual(nc2["total_new_gpu_faults"], 0)
        self.assertEqual(nc2["fault_coverage"], "explicit_zero")
        self.assertGreaterEqual(nc2["prose_infra_mentions"], 1)  # earlier CAT error prose reported separately
        self.assertIn("results/nemochonk-1x-wave2.md", nc2["prose_infra_files"])

        nc3 = by["Wave-NC3"]
        self.assertEqual(nc3["outcome"], "accepted")
        self.assertEqual(nc3["fault_coverage"], "explicit_zero")
        self.assertEqual(nc3["prose_infra_mentions"], 0)

        # Unlinked CURRENT.md on NC1 path: strong title Wave-NC1 must beat filename wave1 (Wave-1).
        nc1_only, _ = self.run_discover(
            paths[:2], current_md="",
        )
        self.assertEqual([w["wave"] for w in nc1_only], ["Wave-NC1"])

    def test_blocked_w53_and_explicit_outcome_classes(self):
        p53j = self.write("results/ltx25-m1a-wave53.json", {
            "wave": "Wave-53", "total_new_gpu_faults": 0,
            "gpu_mode1_synthetic": {"ok": True},
            "live_weights": {"status": "BLOCKED_ON_WEIGHTS"},
        })
        p53m = self.write("results/ltx25-m1a-wave53.md", "# Wave-53 M1A\n`SKIPPED / BLOCKED_ON_WEIGHTS` for live weights.\n")
        extra = {
            "results/w60-status-block.json": ({"wave": "W60", "status": "BLOCKED"}, "partial"),
            "results/w61-status-fail.json": ({"wave": "W61", "status": "FAIL"}, "rejected"),
            "results/w62-pass-false.json": ({"wave": "W62", "pass": False}, "rejected"),
            "results/w63-passed-true.json": ({"wave": "W63", "passed": True}, "accepted"),
            "results/w64-status-pass.json": ({"wave": "W64", "status": "PASS"}, "accepted"),
        }
        for rel, (obj, _) in extra.items():
            self.write(rel, obj)
        waves, _ = self.run_discover([p53j, p53m, *extra.keys()])
        by = {w["wave"]: w for w in waves}
        self.assertEqual(by["Wave-53"]["outcome"], "partial")
        self.assertEqual(by["Wave-53"]["result_files"], sorted([p53j, p53m]))
        for rel, (_, exp) in extra.items():
            wid = "Wave-" + json.loads((self.root / rel).read_text())["wave"].lstrip("Ww")
            self.assertEqual(by[wid]["outcome"], exp, rel)

    def test_linked_and_unlinked_auxiliary_and_unidentified_files(self):
        cur = "- Dec 28 (UTC) **Wave-70 — Main:** Receipts: `results/main-wave70.json`, `results/aux-linked.json`.\n"
        p_main = self.write("results/main-wave70.json", {"wave": "Wave-70", "status": "PASS"})
        p_linked = self.write("results/aux-linked.json", {"metric": 1})
        # Unlinked auxiliary with explicit wave field joins the same canonical wave.
        p_unlinked_aux = self.write("results/w70-second-bench.json", {"wave": "W70", "tps": 50})
        # File with no wave identity and no CURRENT.md link is not a canonical wave campaign.
        p_unrelated = self.write("results/random-benchmark.json", {"status": "PASS", "tps": 99})
        waves, _ = self.run_discover([p_main, p_linked, p_unlinked_aux, p_unrelated], current_md=cur)
        self.assertEqual(len(waves), 1)
        self.assertEqual(waves[0]["wave"], "Wave-70")
        self.assertEqual(waves[0]["outcome"], "accepted")
        self.assertEqual(waves[0]["result_files"], sorted([p_main, p_linked, p_unlinked_aux]))

    def test_old_untracked_and_ambiguous_files_excluded(self):
        cur = (
            "- Dec 28 (UTC) **Wave-80 — A:** `results/conflict-wave80.json` and `results/twice-linked.json`.\n"
            "- Dec 28 (UTC) **Wave-81 — B:** `results/twice-linked.json`.\n"
        )
        p_in = self.write("results/in-wave80.json", {"wave": "Wave-80", "status": "PASS"})
        p_old = self.write("results/old-wave81.json", {"wave": "Wave-81", "status": "PASS"})
        p_untr = self.write("results/untracked-wave82.json", {"wave": "Wave-82", "status": "PASS"})
        p_conflict = self.write("results/conflict-wave80.json", {"wave": "W81", "status": "PASS"})
        p_twice = self.write("results/twice-linked.json", {"x": 1})
        added = {
            p_in: self.now - dt.timedelta(hours=1),
            p_old: self.now - dt.timedelta(days=10),  # added before window
            p_untr: self.now - dt.timedelta(hours=1),
            p_conflict: self.now - dt.timedelta(hours=1),
            p_twice: self.now - dt.timedelta(hours=1),
        }
        tracked = [p_in, p_old, p_conflict, p_twice]  # p_untr deliberately untracked
        waves, amb = self.run_discover(tracked, added_map=added, current_md=cur)
        self.assertEqual([w["wave"] for w in waves], ["Wave-80"])
        self.assertEqual(waves[0]["result_files"], [p_in])
        self.assertIn(p_conflict, amb)
        self.assertIn(p_twice, amb)
        self.assertNotIn(p_untr, amb)

    def test_fault_fields_positive_zero_absent_bool_and_zero_prose_no_verdict(self):
        cases = {
            "Wave-91": ({"wave": "W91", "status": "PASS", "total_new_gpu_faults": 3}, "explicit_positive", 3),
            "Wave-92": ({"wave": "W92", "status": "PASS", "TOTAL_NEW_GPU_FAULTS": 0}, "explicit_zero", 0),
            "Wave-93": ({"wave": "W93", "status": "PASS"}, "unknown", None),
            "Wave-94": ({"wave": "W94", "status": "PASS", "total_new_gpu_faults": True}, "unknown", None),
        }
        paths = []
        for _, (obj, _, _) in cases.items():
            wid = obj["wave"]
            paths.append(self.write(f"results/fixture-{wid.lower()}.json", obj))
            # Zero prose infra mentions on all of them (explicitly written '0 faults' prose for w93).
            if obj["wave"] == "W93":
                paths.append(self.write(f"results/fixture-{wid.lower()}.md", f"# {wid}\n0 faults, clean run\n"))
        waves, _ = self.run_discover(paths)
        by = {w["wave"]: w for w in waves}
        for wid, (_, cov, val) in cases.items():
            self.assertEqual(by[wid]["fault_coverage"], cov, wid)
            self.assertEqual(by[wid]["total_new_gpu_faults"], val, wid)
        self.assertEqual(by["Wave-93"]["prose_infra_mentions"], 0)

    def test_disposable_git_repo_end_to_end(self):
        repo = self.root

        def run_git(*args, env_extra=None, check=True):
            import os
            env = dict(os.environ)
            env["GIT_CONFIG_NOSYSTEM"] = "1"
            if env_extra:
                env.update(env_extra)
            return subprocess.run(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                 "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args],
                cwd=repo, env=env, check=check, capture_output=True, text=True,
            ).stdout

        run_git("init")
        # Old commit outside the 2-day window with a canonical-looking Wave-90 file.
        old_ts = (self.now - dt.timedelta(days=20)).isoformat()
        self.write("results/old-wave90.json", {"wave": "Wave-90", "status": "PASS"})
        run_git("add", "results/old-wave90.json")
        run_git("commit", "-m", "old wave", env_extra={"GIT_AUTHOR_DATE": old_ts, "GIT_COMMITTER_DATE": old_ts})

        # In-window commit: Wave-91 (JSON has W91 alias, CURRENT.md links Wave-91) + tracked MD.
        self.write("CURRENT.md",
                   "- Dec 28 (UTC) **Wave-91 — Live:** `results/live-wave91.{json,md}`.\n")
        self.write("results/live-wave91.json", {"wave": "W91", "status": "PASS", "total_new_gpu_faults": 0})
        self.write("results/live-wave91.md", "# Wave-91\nClean live run.\n")
        run_git("add", "CURRENT.md", "results/live-wave91.json", "results/live-wave91.md")
        now_ts = self.now.isoformat()
        run_git("commit", "-m", "new wave", env_extra={"GIT_AUTHOR_DATE": now_ts, "GIT_COMMITTER_DATE": now_ts})
        # Leave an untracked Wave-92 file in the working tree: must not be discovered.
        self.write("results/untracked-wave92.json", {"wave": "Wave-92", "status": "PASS"})

        tracked = [p for p in run_git("ls-files", "-z").split("\0") if p]
        metrics.index_added_files(repo, self.since)
        rows = metrics.discover_campaigns(repo, self.since, tracked)
        waves = [r for r in rows if r.get("lane") == "results"]
        self.assertEqual([w["wave"] for w in waves], ["Wave-91"])
        self.assertEqual(waves[0]["outcome"], "accepted")
        self.assertEqual(waves[0]["fault_coverage"], "explicit_zero")
        self.assertEqual(waves[0]["result_files"], ["results/live-wave91.json", "results/live-wave91.md"])

        # Run main() unmocked against the disposable repository.
        out = io.StringIO()
        argv = ["metrics", "--repo", str(repo), "--days", "2"]
        with patch("sys.argv", argv), contextlib.redirect_stdout(out):
            code = metrics.main()
        self.assertEqual(code, 0)
        report = json.loads(out.getvalue())
        self.assertEqual(report["waves_total"], 1)
        self.assertEqual(report["waves_by_outcome"], {"accepted": 1})
        self.assertEqual(report["wave_fault_summary"]["explicit_zero_fault_waves"], ["Wave-91"])
        self.assertEqual(report["wave_fault_summary"]["unknown_fault_coverage_waves"], [])

    def test_contradictory_top_level_and_stage_signals_never_accepted(self):
        cases = {
            "Wave-101": ({"wave": "W101", "status": "PASS", "pass": False}, "partial"),
            "Wave-102": ({"wave": "W102", "status": "PASS", "passed": False}, "partial"),
            "Wave-103": ({"wave": "W103", "status": "PASS",
                          "live_weights": {"status": "BLOCKED_ON_WEIGHTS"}}, "partial"),
            "Wave-104": ({"wave": "W104", "status": "PASS", "pass": True,
                          "passed": False}, "partial"),
            "Wave-105": ({"wave": "W105", "pass": True, "passed": False}, "partial"),
            "Wave-106": ({"wave": "W106", "status": "PASS", "pass": True}, "accepted"),
            "Wave-107": ({"wave": "W107", "status": "FAIL", "pass": False}, "rejected"),
        }
        paths = []
        for rel_id, (obj, _) in cases.items():
            paths.append(self.write(f"results/receipt-{rel_id.lower()}.json", obj))
        waves, _ = self.run_discover(paths)
        by = {w["wave"]: w for w in waves}
        for wid, (_, expected) in cases.items():
            self.assertEqual(by[wid]["outcome"], expected, wid)

    def test_markdown_status_strict_token_and_bold_colon_handling(self):
        md_cases = {
            "Wave-111": ("# Wave-111\n**Status:** PASS\n", "accepted"),
            "Wave-112": ("# Wave-112\n**Status: PASS**\n", "accepted"),
            "Wave-113": ("# Wave-113\n- Status: **PASS**\n", "accepted"),
            "Wave-114": ("# Wave-114\nStatus: `PASS`\n", "accepted"),
            "Wave-115": ("# Wave-115\nStatus: PASS on subtest 1, FAIL on subtest 2\n", "partial"),
            "Wave-116": ("# Wave-116\nStatus: PASS (synthetic only; live weights BLOCKED_ON_WEIGHTS)\n", "partial"),
            "Wave-117": ("# Wave-117\nStatus: PASS on subtest 1 only\n", "unknown"),
            "Wave-118": ("# Wave-118\nStatus: FAIL on live weights\n", "rejected"),
        }
        paths = []
        for wid, (body, _) in md_cases.items():
            paths.append(self.write(f"results/md-{wid.lower()}.md", body))
        waves, _ = self.run_discover(paths)
        by = {w["wave"]: w for w in waves}
        for wid, (_, expected) in md_cases.items():
            self.assertEqual(by[wid]["outcome"], expected, wid)

    def test_blocked_on_weights_prose_vs_explicit_field_lines(self):
        prose = (
            "# Wave-121\n"
            "Historical note: Wave-12 hit BLOCKED_ON_WEIGHTS before staging completed, "
            "and an earlier run was BLOCKED_ON_WEIGHTS on another host.\n"
            "We later fixed BLOCKED_ON_WEIGHTS in the loader.\n"
        )
        field_md = "# Wave-122\n- live_weights: BLOCKED_ON_WEIGHTS\n"
        status_field_md = "# Wave-123\nlive_weights_status = BLOCKED_ON_WEIGHTS\n"
        paths = [
            self.write("results/prose-wave121.md", prose),
            self.write("results/field-wave122.md", field_md),
            self.write("results/field2-wave123.md", status_field_md),
        ]
        waves, _ = self.run_discover(paths)
        by = {w["wave"]: w for w in waves}
        self.assertEqual(by["Wave-121"]["outcome"], "unknown")
        self.assertEqual(by["Wave-122"]["outcome"], "partial")
        self.assertEqual(by["Wave-123"]["outcome"], "partial")

    def test_journal_delta_merges_with_zero_explicit_fault_key(self):
        obj = {
            "wave": "Wave-131", "status": "PASS", "total_new_gpu_faults": 0,
            "journal_fault_count_baseline": 100, "journal_fault_count_after": 105,
        }
        clean_obj = {
            "wave": "Wave-132", "status": "PASS", "total_new_gpu_faults": 0,
            "journal_fault_count_baseline": 4468, "journal_fault_count_after": 4468,
        }
        waves, _ = self.run_discover([
            self.write("results/fault-journal-wave131.json", obj),
            self.write("results/fault-journal-wave132.json", clean_obj),
        ])
        by = {w["wave"]: w for w in waves}
        self.assertEqual(by["Wave-131"]["fault_coverage"], "explicit_positive")
        self.assertEqual(by["Wave-131"]["total_new_gpu_faults"], 5)
        self.assertIn(0, by["Wave-131"]["fault_counts_seen"])
        self.assertIn(5, by["Wave-131"]["fault_counts_seen"])
        self.assertEqual(by["Wave-132"]["fault_coverage"], "explicit_zero")
        self.assertEqual(by["Wave-132"]["total_new_gpu_faults"], 0)


if __name__ == "__main__":
    unittest.main()
