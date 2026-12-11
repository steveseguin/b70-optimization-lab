"""Offline regressions for the repository-wide documentation link audit."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("check-doc-links.py")
SPEC = importlib.util.spec_from_file_location("check_doc_links", SCRIPT)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class DocLinksTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def run_check(self, *args):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *args],
                              cwd=self.root, text=True, capture_output=True)

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.root), *args], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_code_examples_are_not_links_but_surrounding_prose_is(self):
        doc = self.write("note.md", """```python
hidden += up[layer, position](silu(down[layer, position](hidden)))
```
~~~text
[example](fenced-missing.md)
~~~
`[example](inline-missing.md)` and `` `[example](nested-missing.md)` ``.
[`real label`](actual-missing.md)
""")
        self.assertEqual([item["link"] for item in CHECK.check_file(str(doc), str(self.root))],
                         ["actual-missing.md"])

    def test_root_relative_encoded_and_angle_destinations(self):
        self.write("with space.md", "target")
        doc = self.write("notes/note.md", "[one](/with%20space.md#heading)\n"
                         '[two](<../with space.md> "title")\n')
        self.assertEqual(CHECK.check_file(str(doc), str(self.root)), [])

    def test_host_paths_and_templates_are_reported_as_unverified(self):
        self.write("home/example/note.md", "Even this must not validate a host path.")
        doc = self.write("note.md", "[host](/home/example/note.md:9)\n"
                         "[file](file:///tmp/note.md)\n[example](…)\n"
                         "[template](models/${id}.html)\n[web](https://example.com/)\n")
        unverified = []
        self.assertEqual(CHECK.check_file(str(doc), str(self.root), unverified), [])
        self.assertEqual([item["reason"] for item in unverified],
                         ["absolute-host-path", "absolute-host-path", "template", "template"])
        result = self.run_check("--json", "report.json", "note.md")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual(report["unverified_total"], 4)
        self.assertIn("unverified", result.stdout)

    def test_html_handles_single_quotes_and_ignores_comments_and_script_text(self):
        doc = self.write("page.html", "<!-- <a href='comment-missing.md'> -->\n"
                         "<script>const example = \"href='script-missing.md'\";</script>\n"
                         "<a href='actual-missing.md'>link</a>\n"
                         "<img src='//example.com/image.png'>")
        self.assertEqual([item["link"] for item in CHECK.check_file(str(doc), str(self.root))],
                         ["actual-missing.md"])

    def test_all_tracked_includes_staged_notes_and_html_but_not_untracked_files(self):
        self.git("init", "-q", "-b", "main")
        self.write("README.md", "[ok](existing.txt)")
        self.write("existing.txt", "target")
        self.write("experiments/new note.md", "[broken](missing.txt)")
        self.write("models/page.html", '<a href="missing.txt">broken</a>')
        self.write("experiments/scratch.md", "[untracked](scratch-missing.txt)")
        self.git("add", "README.md", "existing.txt", "experiments/new note.md", "models/page.html")
        default = self.run_check()
        self.assertEqual(default.returncode, 0, default.stdout + default.stderr)
        result = self.run_check("--all-tracked", "--json", "report.json")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual(report["documents_checked"], 3)
        self.assertEqual(set(report["findings"]), {"experiments/new note.md", "models/page.html"})
        self.assertEqual(report["broken_total"], 2)

    def test_missing_tracked_document_fails_instead_of_disappearing(self):
        self.git("init", "-q", "-b", "main")
        doc = self.write("experiments/note.md", "saved")
        self.git("add", "experiments/note.md")
        doc.unlink()
        result = self.run_check("--all-tracked", "--json", "report.json")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        report = json.loads((self.root / "report.json").read_text())
        self.assertIn("experiments/note.md", report["read_errors"])

    def test_existing_baseline_still_reports_without_failing(self):
        self.write("README.md", "[old](missing.md)")
        self.write("data/doc-link-baseline.json", json.dumps({"known_broken": [
            {"document": "README.md", "link": "missing.md"}]}))
        result = self.run_check("--json", "report.json")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual(report["broken_total"], 0)
        self.assertEqual(report["known_broken_total"], 1)

    def pinned_baseline(self):
        document = self.write("README.md", "[old](missing.md)")
        source = self.write("evidence/source.txt", "Original evidence\n")
        entry = {"document": "README.md", "link": "missing.md",
                 "document_sha256": hashlib.sha256(document.read_bytes()).hexdigest(),
                 "resolved_source": "evidence/source.txt",
                 "resolved_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        self.write("data/doc-link-baseline.json", json.dumps({"known_broken": [entry]}))
        return entry

    def test_pinned_baseline_accepts_matching_document_and_source(self):
        self.pinned_baseline()
        result = self.run_check("--json", "report.json")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual(report["known_broken_total"], 1)
        self.assertEqual(report["baseline_errors"], [])

    def test_baseline_follows_tracked_directory_move_for_notes_and_host_symlinks(self):
        self.git("init", "-q", "-b", "main")
        document = self.write("archive/note.md", "[old](missing.md)")
        host = "/mnt/historical/source.md"
        (self.root / "archive/host.md").symlink_to(host)
        (self.root / "legacy").symlink_to("archive")
        self.write("data/doc-link-baseline.json", json.dumps({
            "known_broken": [{"document": "legacy/note.md", "link": "missing.md",
                              "document_sha256": hashlib.sha256(document.read_bytes()).hexdigest()}],
            "known_host_symlink_documents": [{"document": "legacy/host.md", "symlink_target": host,
                "symlink_sha256": hashlib.sha256(host.encode()).hexdigest()}],
        }))
        self.git("add", "archive", "legacy")
        result = self.run_check("--all-tracked")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 known-broken", result.stdout)
        self.assertIn("known-host-bound document archive/host.md", result.stdout)
        self.git("rm", "--cached", "legacy")
        self.assertEqual(self.run_check("--all-tracked").returncode, 1)

    def test_pinned_baseline_rejects_changed_or_removed_evidence(self):
        for change, message in (("document", "document_sha256 mismatch"),
                                ("source", "resolved_source_sha256 mismatch"),
                                ("missing-source", "resolved_source does not exist")):
            with self.subTest(change=change):
                self.pinned_baseline()
                if change == "document":
                    # Even repairing the old link must not silently rewrite a frozen document.
                    self.write("README.md", "[repaired](evidence/source.txt)")
                elif change == "source":
                    self.write("evidence/source.txt", "Changed evidence\n")
                else:
                    (self.root / "evidence/source.txt").unlink()
                result = self.run_check("--json", "report.json")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                report = json.loads((self.root / "report.json").read_text())
                self.assertEqual(report["broken_total"], 0)
                self.assertTrue(any(message in error for error in report["baseline_errors"]))

    def test_unhashed_resolution_still_requires_an_existing_file(self):
        self.write("README.md", "[old](missing.md)")
        self.write("data/doc-link-baseline.json", json.dumps({"known_broken": [
            {"document": "README.md", "link": "missing.md", "resolved_source": "lost.txt"}]}))
        result = self.run_check()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("resolved_source does not exist", result.stdout)

    def test_baseline_rejects_malformed_or_unbound_hashes_and_external_sources(self):
        cases = (({"document_sha256": None}, (), "document_sha256 must be"),
                 ({}, ("resolved_source",), "resolved_source must be"),
                 ({"resolved_source": str(self.root / "evidence/source.txt")}, (),
                  "resolved_source must be"),
                 ({"resolved_source": "../outside.txt"}, (), "escapes the repository"))
        for changes, removed, message in cases:
            with self.subTest(changes=changes, removed=removed):
                entry = self.pinned_baseline()
                entry.update(changes)
                for key in removed:
                    entry.pop(key)
                self.write("data/doc-link-baseline.json", json.dumps({"known_broken": [entry]}))
                result = self.run_check()
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(message, result.stdout)

    def test_all_tracked_rejects_explicit_paths(self):
        result = self.run_check("--all-tracked", "README.md")
        self.assertEqual(result.returncode, 2)
        self.assertIn("cannot be combined", result.stderr)

    def test_all_tracked_refuses_a_silent_partial_scan_from_a_subdirectory(self):
        self.git("init", "-q", "-b", "main")
        nested = self.root / "experiments"
        nested.mkdir()
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--all-tracked"],
                                cwd=nested, text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("repository root", result.stderr)


    def test_all_tracked_rejects_untracked_target_until_staged(self):
        self.git("init", "-q", "-b", "main")
        self.write("README.md", "[file](evidence/run.json) [directory](evidence/)")
        self.write("evidence/run.json", "{}")
        self.git("add", "README.md")
        result = self.run_check("--all-tracked", "--json", "report.json")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads((self.root / "report.json").read_text())["broken_total"], 2)
        self.git("add", "evidence/run.json")
        result = self.run_check("--all-tracked")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tracked_relative_symlink_requires_tracked_target(self):
        self.git("init", "-q", "-b", "main")
        self.write("README.md", "[link](alias.txt)")
        self.write("actual.txt", "target")
        (self.root / "alias.txt").symlink_to("actual.txt")
        self.git("add", "README.md", "alias.txt")
        self.assertEqual(self.run_check("--all-tracked").returncode, 1)
        self.git("add", "actual.txt")
        self.assertEqual(self.run_check("--all-tracked").returncode, 0)

    def test_directory_alias_chain_requires_every_link_and_destination(self):
        self.git("init", "-q", "-b", "main")
        self.write("README.md", "[file](legacy/evidence/run.txt) [directory](legacy/evidence/)")
        self.write("archive/evidence/run.txt", "result")
        (self.root / "legacy").symlink_to("moved")
        (self.root / "moved").symlink_to("archive")
        self.git("add", "README.md", "legacy")
        for staged, expected in (((), 1), (("archive",), 1), (("moved",), 0)):
            with self.subTest(staged=staged):
                if staged:
                    self.git("add", *staged)
                result = self.run_check("--all-tracked")
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_relative_symlink_document_cannot_read_untracked_source(self):
        self.git("init", "-q", "-b", "main")
        self.write("source.txt", "No links here")
        (self.root / "note.md").symlink_to("source.txt")
        self.git("add", "note.md")
        result = self.run_check("--all-tracked")
        self.assertEqual(result.returncode, 1)
        self.assertIn("symlink document target is not present", result.stdout)
        self.git("add", "source.txt")
        result = self.run_check("--all-tracked")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_new_host_symlink_document_fails_even_if_target_exists(self):
        self.git("init", "-q", "-b", "main")
        source = self.write("local.txt", "a locally readable document")
        (self.root / "host.md").symlink_to(source)
        self.git("add", "host.md")
        result = self.run_check("--all-tracked", "--json", "report.json")
        self.assertEqual(result.returncode, 1)
        report = json.loads((self.root / "report.json").read_text())
        self.assertIn("host-bound symlink", report["read_errors"]["host.md"])

    def test_pinned_historical_symlink_never_reads_target_and_detects_changes(self):
        self.git("init", "-q", "-b", "main")
        source = self.write("local.txt", "[must never be opened](missing.md)")
        link = self.root / "host.md"
        link.symlink_to(source)
        self.git("add", "host.md")
        self.write("data/doc-link-baseline.json", json.dumps({"known_broken": [],
            "known_host_symlink_documents": [{"document": "host.md", "symlink_target": str(source),
                "symlink_sha256": hashlib.sha256(str(source).encode()).hexdigest()}]}))
        for remove_target in (False, True):
            if remove_target:
                source.unlink()
            result = self.run_check("--all-tracked", "--json", "report.json")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((self.root / "report.json").read_text())
            self.assertEqual(report["known_host_symlink_documents"], {"host.md": str(source)})
            self.assertEqual(report["findings"], {})
        link.unlink()
        link.symlink_to(self.root / "changed.txt")
        result = self.run_check("--all-tracked")
        self.assertEqual(result.returncode, 1)
        self.assertIn("historical symlink identity changed", result.stdout)

    def test_host_symlink_target_is_not_a_portable_link_destination(self):
        self.git("init", "-q", "-b", "main")
        source = self.write("tracked.txt", "target")
        self.write("README.md", "[host-bound link](alias.txt)")
        (self.root / "alias.txt").symlink_to(source)
        self.git("add", "README.md", "tracked.txt", "alias.txt")
        result = self.run_check("--all-tracked", "--json", "report.json")
        self.assertEqual(result.returncode, 1)
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual(report["findings"]["README.md"][0]["link"], "alias.txt")


if __name__ == "__main__":
    unittest.main()
