"""Static Pages staging preserves public bytes and refuses unsafe inputs."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location("stage_pages", Path(__file__).with_name("stage-pages.py"))
stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage)


class PagesStaging(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "source"
        self.root.mkdir()
        self.tracked = {}

    def put(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        self.tracked[name] = "100644"

    def plan(self):
        planner = stage.Planner(self.root, self.tracked)
        return planner, planner.plan()

    def run_cli(self, max_bytes=100000, *, name="output", sha="a" * 40, extra=()):
        output = self.root.parent / name
        report = self.root.parent / "pages-report.json"
        argv = ["stage-pages.py", "--source", str(self.root), "--output", str(output),
                "--report", str(report), "--max-bytes", str(max_bytes), *extra]
        if sha:
            argv.extend(["--source-sha", sha])
        with mock.patch.object(stage, "tracked_paths", return_value=self.tracked), \
                mock.patch.object(stage.sys, "argv", argv), \
                mock.patch.object(stage.sys, "stdout", io.StringIO()), \
                mock.patch.object(stage.sys, "stderr", io.StringIO()):
            result = stage.main()
        return result, json.loads(report.read_text()), output

    def test_recursive_receipt_is_reproducible_across_directories_and_mtimes(self):
        self.put("index.html", '<a href="guide.md">Guide</a>')
        self.put("guide.md", "[Evidence](data/nested/proof.json)")
        self.put("data/nested/proof.json", "π")
        self.put("unlinked.txt", "private")
        rc, plan, first = self.run_cli()
        self.assertEqual((rc, plan["warnings"]), (0, []))
        raw = (first / "build-receipt.json").read_bytes()
        receipt = json.loads(raw)
        manifest = hashlib.sha256()
        for rel in sorted([*plan["files"], ".nojekyll"]):
            data = (first / rel).read_bytes()
            row = [rel, len(data), hashlib.sha256(data).hexdigest()]
            manifest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
        self.assertEqual(receipt, {
            "schema": "pages-build-receipt-v1", "source_sha": "a" * 40,
            "staged_files": 4, "staged_raw_bytes": plan["bytes"],
            "digest_algorithm": "sha256", "staged_digest": manifest.hexdigest(),
        })
        for rel in self.tracked:
            os.utime(self.root / rel, (1000, 1000))
        with mock.patch.dict(os.environ, GITHUB_SHA="a" * 40):
            rc, _, second = self.run_cli(name="second", sha=None)
        self.assertEqual(rc, 0)
        self.assertEqual(raw, (second / "build-receipt.json").read_bytes())

    def test_evidence_changes_digest_without_changing_urls_or_failed_deploy_baseline(self):
        self.put("index.html", '<a href="/experiments/demo/proof.json?v=1#test">Proof</a>')
        self.put("packages/demo/package.json", json.dumps({
            "commands": {"health": "scripts/health.py"}, "evidence": ["experiments/demo/proof.json"]
        }))
        self.put("scripts/health.py", "print('healthy')")
        self.put("experiments/demo/proof.json", '{"value":1}')
        rc, _, first = self.run_cli()
        self.assertEqual(rc, 0)
        baseline = first / "build-receipt.json"
        original = baseline.read_bytes()
        summary = self.root.parent / "summary.json"
        extra = ("--last-successful-receipt", str(baseline), "--summary-out", str(summary))
        rc, _, _ = self.run_cli(name="unchanged", sha="b" * 40, extra=extra)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(summary.read_text())["vs_last_successful_deploy"], "identical")

        self.put("experiments/demo/proof.json", '{"value":2}')
        # A failed publish leaves the last successful receipt in place for the retry.
        for name in ("timeout", "retry"):
            rc, report, output = self.run_cli(name=name, sha="c" * 40, extra=extra)
            self.assertEqual((rc, report["warnings"]), (0, []))
            result = json.loads(summary.read_text())
            self.assertEqual(result.pop("vs_last_successful_deploy"), "changed")
            self.assertEqual(result, json.loads((output / "build-receipt.json").read_bytes()))
            self.assertNotEqual(result["staged_digest"], json.loads(original)["staged_digest"])
            self.assertEqual(baseline.read_bytes(), original)
            for rel in self.tracked:
                self.assertEqual((output / rel).read_bytes(), (self.root / rel).read_bytes())

    def test_git_sha_fallback_and_unavailable_baseline(self):
        self.put("index.html", "Index")
        invalid = self.root.parent / "invalid.json"
        invalid.write_text("broken")
        with mock.patch.dict(os.environ, GITHUB_SHA=""), \
                mock.patch.object(stage.subprocess, "check_output", return_value="f" * 40 + "\n") as git:
            rc, _, output = self.run_cli(sha=None)
        self.assertEqual(rc, 0)
        git.assert_called_once_with(["git", "rev-parse", "HEAD"], cwd=self.root, text=True)
        receipt = json.loads((output / "build-receipt.json").read_text())
        self.assertEqual(receipt["source_sha"], "f" * 40)
        for path in (None, invalid, self.root.parent / "absent.json"):
            self.assertEqual(stage.compare_last_successful_deploy(receipt, path), "unavailable")

    def test_summary_cannot_overwrite_successful_receipt_or_enter_the_site(self):
        self.put("index.html", "Index")
        rc, _, site = self.run_cli()
        self.assertEqual(rc, 0)
        baseline = site / "build-receipt.json"
        original = baseline.read_bytes()
        for path in (baseline, self.root.parent / "next" / "summary.json"):
            rc, _, output = self.run_cli(name="next", extra=(
                "--last-successful-receipt", str(baseline), "--summary-out", str(path)))
            self.assertEqual(rc, 2)
            self.assertFalse(output.exists())
            self.assertEqual(baseline.read_bytes(), original)

    def test_cli_retains_full_inventory_when_payload_exceeds_limit(self):
        self.put("index.html", '<a href="proof.md">Proof</a>')
        self.put("proof.md", "[Historical link](missing.md)")
        _, expected = self.plan()
        result, report, output = self.run_cli(expected["bytes"] - 1)
        self.assertEqual(result, 1)
        self.assertEqual(report["files"], expected["files"])
        self.assertEqual(report["bytes"], expected["bytes"])
        self.assertEqual(report["file_count"], expected["file_count"])
        self.assertEqual(report["warnings"], expected["warnings"])
        self.assertEqual(report["errors"], [{"source": "<plan>", "url": "",
                         "reason": "planned payload exceeds --max-bytes"}])
        self.assertFalse(output.exists())

    def test_cli_retains_inventory_when_required_asset_is_missing(self):
        self.put("index.html", '<img src="missing.png">')
        _, expected = self.plan()
        result, report, output = self.run_cli(expected["bytes"])
        self.assertEqual(result, 1)
        self.assertEqual(report, expected)
        self.assertFalse(output.exists())

    def test_cli_at_payload_limit_still_copies_original_bytes(self):
        self.put("index.html", "Hello")
        _, expected = self.plan()
        result, report, output = self.run_cli(expected["bytes"])
        self.assertEqual(result, 0)
        self.assertEqual(report, expected)
        self.assertEqual((output / "index.html").read_bytes(), (self.root / "index.html").read_bytes())
        self.assertTrue((output / ".nojekyll").exists())

    def test_closure_preserves_assets_and_raw_markdown_but_not_experiment_tree(self):
        self.put("index.html", '<link href="site.css"><a href="models/">Models</a>'
                 '<button data-copy-markdown="repro/README.md"></button><script>fetch("packages/catalog.json")</script>')
        self.put("models/index.html", '<img src="../plot.svg?version=1"><img srcset="../small.png 1x, ../large.png 2x">')
        self.put("site.css", '@import "extra.css"; body {background:url("bg.png")}')
        self.put("extra.css", "body {color:black}")
        for name in ("plot.svg", "small.png", "large.png", "bg.png", "icon.png"):
            self.put(name, name)
        self.put("site.webmanifest", json.dumps({"icons": [{"src": "/icon.png"}]}))
        self.put("repro/README.md", "[Proof](../experiments/one/proof.json)\n[History](missing.md)\n")
        self.put("experiments/one/proof.json", '{"answer":42}')
        self.put("experiments/one/unlinked.bin", "do not copy")
        self.put("packages/catalog.json", json.dumps({"packages": [{"id": "demo", "guide": "repro/README.md"},
                 {"id": "fallback", "manifest": "packages/fallback/package.json"}]}))
        self.put("models/demo.html", "Demo")
        self.put("models/fallback.html", "Fallback")
        self.put("packages/fallback/package.json", "{}")
        self.put("packages/fallback/README.md", "Fallback guide")
        planner, report = self.plan()
        self.assertEqual(report["errors"], [])
        self.assertEqual(len(report["warnings"]), 1)
        self.assertNotIn("experiments/one/unlinked.bin", report["files"])
        self.assertIn("packages/fallback/README.md", report["files"])
        destination = self.root.parent / "output"
        stage.copy_plan(planner, destination)
        for rel in report["files"]:
            self.assertEqual((destination / rel).read_bytes(), (self.root / rel).read_bytes())
        self.assertTrue((destination / ".nojekyll").exists())

    def test_manifest_stages_canonical_legacy_archive_without_copying_the_tree(self):
        archive = "archive/own-xpu-runtime-legacy"
        proof = f"{archive}/packet/receipt.json"
        self.put("index.html", "Index")
        self.put("packages/demo/package.json", json.dumps({
            "dependencies": [archive, proof], "historical_note": "archive/unrelated.txt",
        }))
        self.put(f"{archive}/README.md", "Archived engine")
        self.put(proof, '{"tokens":32}')
        self.put(f"{archive}/unlinked.txt", "Unlinked")
        self.put("archive/unrelated.txt", "Unrelated")
        rc, report, output = self.run_cli(100000)
        self.assertEqual(rc, 0)
        self.assertEqual(report["errors"], [])
        self.assertEqual((output / proof).read_bytes(), b'{"tokens":32}')
        self.assertTrue((output / archive / "README.md").is_file())
        self.assertFalse((output / archive / "unlinked.txt").exists())
        self.assertFalse((output / "archive/unrelated.txt").exists())

    def test_speech_demo_blob_urls_are_not_css_assets(self):
        self.put("index.html", '<style>body{background:URL(bg.png)}</style>'
                 '<script>const url = URL.createObjectURL(blob); URL.revokeObjectURL(url);'
                 'URL.revokeObjectURL(currentBlobUrl); fetch("voice.json")</script>')
        self.put("bg.png", "image")
        self.put("voice.json", "{}")
        _, report = self.plan()
        self.assertEqual(report["errors"], [])
        self.assertEqual(set(report["files"]), {"index.html", "bg.png", "voice.json"})

    def test_missing_html_asset_fails_even_if_markdown_warns(self):
        self.put("index.html", '<img src="missing.png"><a href="guide.md">Guide</a>')
        self.put("guide.md", "[Missing history](old.md)")
        planner, report = self.plan()
        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(len(report["warnings"]), 1)
        with self.assertRaises(ValueError):
            stage.copy_plan(planner, self.root.parent / "output")

    def test_symlink_file_parent_and_traversal_are_refused(self):
        self.put("index.html", '<a href="link.txt">x</a><a href="linked/secret.txt">x</a><a href="../escape">x</a>')
        outside = self.root.parent / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("not public")
        (self.root / "link.txt").symlink_to(outside / "secret.txt")
        (self.root / "linked").symlink_to(outside, target_is_directory=True)
        self.tracked.update({"link.txt": "120000", "linked/secret.txt": "100644"})
        _, report = self.plan()
        self.assertEqual(len(report["errors"]), 3)
        self.assertEqual(set(report["files"]), {"index.html"})

    def test_reference_markdown_and_cycles(self):
        self.put("index.html", '<a href="a.md">Guide</a>')
        self.put("a.md", '[b][proof]\n[proof]: <b.md>\n```\n[not a link](missing.bin)\n```')
        self.put("b.md", '[a](a.md)')
        _, report = self.plan()
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["file_count"], 3)

    def test_external_links_ignored_same_origin_and_untracked_checked(self):
        self.put("index.html", '<a href="https://example.org/nope">x</a>'
                 '<img src="https://neural.download/image.png"><a href="untracked.txt">x</a>')
        self.put("image.png", "image")
        (self.root / "untracked.txt").write_text("private")
        _, report = self.plan()
        self.assertEqual(len(report["errors"]), 1)
        self.assertIn("image.png", report["files"])

    def test_output_must_be_empty_and_outside_source(self):
        self.put("index.html", "Hello")
        planner, _ = self.plan()
        with self.assertRaises(ValueError):
            stage.copy_plan(planner, self.root / "out")
        destination = self.root.parent / "output"
        destination.mkdir()
        (destination / "keep").write_text("existing work")
        with self.assertRaises(ValueError):
            stage.copy_plan(planner, destination)

    def test_symlink_destination_parent_is_refused(self):
        self.put("index.html", "Hello")
        planner, _ = self.plan()
        link = self.root.parent / "link"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            stage.copy_plan(planner, link / "out")

    def test_changed_source_cannot_be_copied_as_a_symlink(self):
        self.put("index.html", "Hello")
        planner, _ = self.plan()
        (self.root / "index.html").unlink()
        (self.root / "index.html").symlink_to("/etc/passwd")
        destination = self.root.parent / "out"
        with self.assertRaises(ValueError):
            stage.copy_plan(planner, destination)
        self.assertFalse(destination.exists())

    def test_manifest_dependencies_evidence_and_commands_expand_without_reading_evidence_json(self):
        self.put("index.html", '<a href="packages/catalog.json">Catalog</a>')
        self.put("packages/catalog.json", json.dumps({"packages": [{"id": "demo", "manifest": "packages/demo/package.json",
                 "guide": "repro/demo/README.md", "dependencies": ["data/receipt.json"]}]}))
        self.put("models/demo.html", "Model")
        self.put("repro/demo/README.md", "Guide")
        self.put("packages/demo/package.json", json.dumps({"evidence": ["experiments/demo/summary.json"],
                 "commands": {"health": "scripts/health.py"}, "dependencies": ["tools/helper.py"]}))
        self.put("families/demo.json", json.dumps({"evidence": ["data/family.json"], "guide": "docs/demo"}))
        self.put("data/receipt.json", "not parsed: evidence is preserved as bytes")
        self.put("experiments/demo/summary.json", "{}")
        self.put("data/family.json", "{}")
        self.put("scripts/health.py", "print('healthy')")
        self.put("tools/helper.py", "print('helper')")
        self.put("docs/demo/README.md", "Directory guide")
        self.put("docs/demo/unlinked.bin", "Not included")
        _, report = self.plan()
        self.assertEqual(report["errors"], [])
        for rel in ("packages/demo/package.json", "data/receipt.json", "experiments/demo/summary.json",
                    "scripts/health.py", "tools/helper.py", "data/family.json", "docs/demo/README.md"):
            self.assertIn(rel, report["files"])
        self.assertNotIn("docs/demo/unlinked.bin", report["files"])

    def test_missing_manifest_dependency_is_a_required_error(self):
        self.put("index.html", "Site")
        self.put("families/demo.json", json.dumps({"evidence": ["data/missing.json"]}))
        _, report = self.plan()
        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(report["errors"][0]["url"], "data/missing.json")


class PagesWorkflow(unittest.TestCase):
    def test_stage_deploy_and_served_are_reported_independently(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/pages.yml").read_text()
        build, deploy = workflow.split("\n  deploy:\n")
        self.assertIn('--source-sha "${{ github.sha }}"', build)
        self.assertIn("id: stage\n", build)
        self.assertIn("steps.stage.outcome", build)
        self.assertIn("steps.staging.outputs.receipt", build)
        self.assertIn("pages-summary.json", build)
        self.assertIn("needs.build.outputs.receipt", deploy)
        self.assertIn("needs.build.outputs.stage", deploy)
        self.assertIn("steps.deployment.outcome", deploy)
        for job in (build, deploy):
            summary = job.split("if: always()", 1)[1].split("      - name:", 1)[0]
            self.assertIn("stage: $STAGE", summary)
            self.assertIn("build-receipt.json", summary)
            self.assertIn("GITHUB_STEP_SUMMARY", summary)
            self.assertIn("GITHUB_OUTPUT", summary)
        self.assertIn("deploy: $DEPLOY", deploy)
        self.assertIn("served: $served", deploy)
        self.assertIn("cmp -s", deploy)

    def test_baseline_artifact_is_only_saved_on_deployment_success(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/pages.yml").read_text()
        build, deploy = workflow.split("\n  deploy:\n")
        self.assertIn("gh run download --name pages-successful-deploy", build)
        self.assertIn("--last-successful-receipt", build)
        self.assertEqual(workflow.count("name: pages-successful-deploy"), 1)
        save = deploy.split("id: deployment", 1)[1].split("      - name:")[-1]
        self.assertIn("if: ${{ steps.deployment.outcome == 'success' }}", save)
        self.assertIn("uses: actions/upload-artifact@", save)
        self.assertIn("name: pages-successful-deploy", save)
        self.assertIn("path: ${{ runner.temp }}/build-receipt.json", save)

    def test_failure_retention_does_not_bypass_publication_gates(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/pages.yml").read_text()
        inventory = workflow.split("      - name: Retain the file inventory and historical-link warnings\n", 1)[1]
        inventory, publish = inventory.split("      - uses: actions/upload-pages-artifact@v3\n", 1)
        self.assertIn("        if: ${{ !cancelled() }}\n", inventory)
        self.assertIn("          if-no-files-found: error\n", inventory)
        self.assertNotIn("if:", publish.split("\n  deploy:", 1)[0])
        self.assertIn("    needs: build\n", publish)
        self.assertIn("--max-bytes 900000000\n", workflow)
        self.assertNotIn("continue-on-error:", workflow)


if __name__ == "__main__":
    unittest.main()
