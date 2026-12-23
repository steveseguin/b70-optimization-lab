#!/usr/bin/env python3
"""Unit tests for tools/audit_windows_long_paths.py (pure stdlib, CPU only)."""

from __future__ import annotations

import contextlib
import io
import json
import posixpath
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_windows_long_paths as mod  # noqa: E402


def _long_rel(prefix: str, extra: int = 300) -> str:
    return f"{prefix}/" + ("d" * (extra - len(prefix) - 10)) + "/file.txt"


class WindowsPathMathTests(unittest.TestCase):
    def test_windows_length_uses_backslashes_and_strips_root_trailing_sep(self):
        rel = "archive/a/b.txt"
        expected = len(r"D:\root\archive\a\b.txt")
        for root in (r"D:\root", r"D:\root\\"):
            self.assertEqual(mod.windows_abs_path(rel, root), r"D:\root\archive\a\b.txt")
            self.assertEqual(mod.windows_path_length(rel, root), expected)
        # Spec formula: win_root.rstrip("\\/") + "\\" + rel.replace("/", "\\")
        fwd_root = "D:/root/"
        expected_formula = len(fwd_root.rstrip("\\/") + "\\" + rel.replace("/", "\\"))
        self.assertEqual(mod.windows_path_length(rel, fwd_root), expected_formula)

    def test_exact_260_boundary(self):
        # Default root length + 1 separator + relative length == target length.
        root = mod.DEFAULT_WIN_ROOT
        prefix_overhead = len(root.rstrip("\\/")) + 1
        rel_len_259 = 259 - prefix_overhead
        rel_259 = "archive/" + "a" * (rel_len_259 - len("archive/"))
        rel_260 = rel_259 + "x"
        self.assertEqual(mod.windows_path_length(rel_259, root), 259)
        self.assertEqual(mod.windows_path_length(rel_260, root), 260)
        report = mod.audit_paths([rel_259, rel_260], win_root=root, limit=260)
        self.assertEqual(report["absolute_260_plus"], 1)
        self.assertEqual(report["over_limit_archive_paths"], [rel_260])

    def test_colon_detection(self):
        self.assertTrue(mod.has_colon("archive/a/b:c.txt"))
        self.assertTrue(mod.has_colon("docs/x:y.md"))
        self.assertFalse(mod.has_colon("archive/a/b-c.txt"))
        report = mod.audit_paths(["archive/a/b:c.txt", "README.md"], win_root=r"D:\r", limit=260)
        self.assertEqual(report["colon_paths"], 1)
        self.assertEqual(report["colon_path_names"], ["archive/a/b:c.txt"])


class ClassificationAndGateTests(unittest.TestCase):
    def test_live_vs_archive_classification_and_breakdown(self):
        live_long = "arcane/src/" + "a" * 320 + ".hpp"
        arch_long = "archive/legacy/" + "b" * 280 + ".hpp"
        paths = [live_long, arch_long, "README.md", "docs/guide.md"]
        report = mod.audit_paths(paths, win_root=r"D:\checkout", limit=260)
        self.assertEqual(report["total_tracked"], 4)
        self.assertEqual(report["absolute_260_plus"], 2)
        self.assertEqual(report["classification"]["live_build_input"], 1)
        self.assertEqual(report["classification"]["historical_archive"], 1)
        self.assertEqual(report["live_over_limit_paths"], [live_long])
        self.assertEqual(report["by_top_level"]["arcane"]["absolute_260_plus"], 1)
        self.assertEqual(report["by_top_level"]["archive"]["absolute_260_plus"], 1)
        self.assertEqual(report["by_top_level"]["(root)"]["total_tracked"], 1)
        self.assertEqual(report["longest_path"]["path"], live_long)
        self.assertEqual(
            report["longest_path"]["length"],
            mod.windows_path_length(live_long, r"D:\checkout"),
        )

    def test_check_live_only_exit_codes_via_main(self):
        arch_long = "archive/legacy/" + "b" * 300 + ".hpp"
        live_long = "scripts/" + "s" * 300 + ".py"
        colon_arch = "archive/legacy/has:colon.txt"
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with mock.patch.object(mod, "git_tracked_paths", return_value=[arch_long, "README.md"]), mock.patch.object(
                mod, "git_head_commit", return_value="0" * 40
            ), mock.patch.object(mod, "scan_repo_archive_refs", return_value=[]):
                self.assertEqual(mod.main(["--check-live-only", "--repo-root", str(root)]), 0)

            with mock.patch.object(mod, "git_tracked_paths", return_value=[arch_long, live_long]), mock.patch.object(
                mod, "git_head_commit", return_value="0" * 40
            ), mock.patch.object(mod, "scan_repo_archive_refs", return_value=[]):
                self.assertEqual(mod.main(["--check-live-only", "--repo-root", str(root)]), 1)

            # A colon inside archive/ still fails --check-live-only.
            with mock.patch.object(mod, "git_tracked_paths", return_value=[arch_long, colon_arch]), mock.patch.object(
                mod, "git_head_commit", return_value="0" * 40
            ), mock.patch.object(mod, "scan_repo_archive_refs", return_value=[]):
                self.assertEqual(mod.main(["--check-live-only", "--repo-root", str(root)]), 1)


class ArchiveReferenceScanTests(unittest.TestCase):
    def test_exact_and_parent_dir_refs_without_broad_ancestor_false_positives(self):
        deep_parent = "archive/lane-legacy/stage2/" + "x" * 90 + "/deep"
        over_path = deep_parent + "/build/" + "y" * 120 + "/kernel.hpp"
        immediate_parent = posixpath.dirname(over_path)
        self.assertGreaterEqual(mod.windows_path_length(over_path), 260)

        short_sibling_ref = "archive/lane-legacy"
        texts = {
            "docs/a.md": f"see `{over_path}`\nunrelated `{short_sibling_ref}/README.md`\n",
            "scripts/b.sh": f"cd {immediate_parent}\n",
            "tools/c.py": "# no archive refs here\n",
            "docs/win.md": "path = " + immediate_parent.replace("/", "\\") + "\n",
            "notes-grandparent.txt": f"grandparent {deep_parent}\n",
        }
        refs = mod.find_archive_references(texts, [over_path])
        hits = {(r["source"], r["line"], r["match_type"], r["archive_ref"]) for r in refs}
        self.assertIn(("docs/a.md", 1, "path", over_path), hits)
        self.assertIn(("scripts/b.sh", 1, "parent_dir", immediate_parent), hits)
        self.assertIn(("docs/win.md", 1, "parent_dir", immediate_parent), hits)
        # Neither the broad lane root nor a grandparent is the immediate parent dir.
        self.assertFalse(any(r["archive_ref"] == short_sibling_ref for r in refs))
        self.assertFalse(any(r["source"] == "notes-grandparent.txt" for r in refs))

    def test_scan_repo_skips_self_and_plan_doc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            over_path = "archive/pack/" + "z" * 230 + "/leaf.hpp"
            self.assertGreaterEqual(mod.windows_path_length(over_path), 260)
            for rel in (
                "tools/audit_windows_long_paths.py",
                "tools/test_audit_windows_long_paths.py",
                "docs/windows-long-path-archive-plan.md",
            ):
                full = root / rel
                full.parent.mkdir(parents=True, exist_ok=True)
                full.write_text(f"{over_path}\n", encoding="utf-8")
            real_ref = root / "README.md"
            real_ref.write_text(f"{over_path}\n", encoding="utf-8")
            refs = mod.scan_repo_archive_refs(root, list(self._all_rel(root)), [over_path])
            self.assertEqual(len(refs), 1)
            self.assertEqual(refs[0]["source"], "README.md")

    @staticmethod
    def _all_rel(root: Path) -> list[str]:
        return [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]


class ShallowPlanTests(unittest.TestCase):
    def test_duplicate_basenames_and_very_long_names_preserve_ext_and_blob_sha(self):
        long_name = "n" * 250 + ".test.hpp"
        items = [
            {"path": f"archive/lane/{'d1/' * 30}{long_name}", "blob_sha": "a" * 40, "size": 123},
            {"path": f"archive/lane/{'d2/' * 30}{long_name}", "blob_sha": "b" * 40, "size": 456},
            {"path": f"archive/lane/{'d1/' * 80}request_state_inventory.hpp", "blob_sha": "c" * 40, "size": 789},
            {"path": "archive/lane/" + ("sub/" * 70) + "CON.hpp", "blob_sha": "d" * 40, "size": 12},
        ]
        for it in items:
            self.assertGreaterEqual(mod.windows_path_length(it["path"]), 260)

        commit = "1" * 40
        plan = mod.build_shallow_plan(items, win_root=mod.DEFAULT_WIN_ROOT, commit=commit)
        self.assertEqual(plan["file_count"], 4)
        self.assertEqual(plan["collisions"], 0)
        self.assertEqual(plan["case_insensitive_collisions"], 0)
        self.assertLessEqual(plan["max_proposed_windows_length_observed"], 180)

        by_old = {e["old_path"]: e for e in plan["entries"]}
        for old, e in by_old.items():
            self.assertTrue(e["new_path"].startswith("archive/r/"))
            self.assertLessEqual(mod.windows_path_length(e["new_path"]), 180)
            self.assertTrue(e["new_path"].endswith(".hpp"), e["new_path"])
            self.assertEqual(e["blob_sha"], next(it["blob_sha"] for it in items if it["path"] == old))
            self.assertIn(f"/blob/{commit}/", e["pinned_url"])
        # Identical basenames under different deep dirs get different targets.
        t0 = by_old[items[0]["path"]]["new_path"]
        t1 = by_old[items[1]["path"]]["new_path"]
        self.assertNotEqual(t0, t1)
        self.assertTrue(by_old[items[3]["path"]]["new_path"].endswith("CON_.hpp"))

        # Deterministic across repeated runs (and input order).
        plan2 = mod.build_shallow_plan(list(reversed(items)), win_root=mod.DEFAULT_WIN_ROOT, commit=commit)
        self.assertEqual(plan, plan2)

    def test_auditor_b_edge_cases(self):
        # Multi-dot reserved stem and trailing dot/space extension sanitization.
        stem, ext = mod._clean_stem_and_ext("CON.test.hpp")
        self.assertEqual(stem, "CON_.test")
        self.assertEqual(ext, ".hpp")
        stem2, ext2 = mod._clean_stem_and_ext("foo.bar ")
        self.assertEqual((stem2, ext2), ("foo", ".bar"))
        # Forward-slash root normalizes to backslashes cleanly.
        self.assertEqual(mod.windows_abs_path("archive/a/b.txt", "D:/root/"), r"D:\root\archive\a\b.txt")
        # Symlink mode is preserved and counted.
        sym_items = [
            {"path": "archive/s/" + "d/" * 80 + "link.o", "mode": "120000", "blob_sha": "f" * 40, "size": 20},
        ]
        sym_plan = mod.build_shallow_plan(sym_items)
        self.assertEqual(sym_plan["symlink_count"], 1)
        self.assertEqual(sym_plan["entries"][0]["mode"], "120000")
        # Ref scanner ignores myarchive/ prefix and handles :line suffix.
        over = "archive/lane/" + "x" * 240 + "/leaf.hpp"
        refs = mod.find_archive_references(
            {"a.md": f"my{over}\n{over}:42\n"},
            [over],
        )
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0]["line"], 2)
        self.assertEqual(refs[0]["match_type"], "path")
        self.assertEqual(refs[0]["archive_ref"], over)

    def test_custom_win_root_still_respects_180_char_ceiling(self):
        deep_win_root = "D:\\" + "w" * 90
        items = [
            {"path": "archive/a/" + "q" * 200 + ".json", "blob_sha": "e" * 40, "size": 5},
        ]
        plan = mod.build_shallow_plan(items, win_root=deep_win_root)
        new_p = plan["entries"][0]["new_path"]
        self.assertLessEqual(mod.windows_path_length(new_p, deep_win_root), 180)
        self.assertTrue(new_p.endswith(".json"))

    def test_repo_plan_reserves_retained_files_directories_and_gitlinks(self):
        import hashlib

        old_path = "archive/legacy/" + "deep/" * 15 + "leaf.hpp"
        digest = hashlib.sha256(old_path.encode("utf-8")).hexdigest()
        normal = mod.propose_shallow_target(old_path)
        bucket = posixpath.dirname(normal)
        cases = (
            ("exact file", normal, False),
            ("case variant", normal.upper(), False),
            ("existing directory", normal + "/kept.txt", False),
            ("bucket file", bucket, False),
            ("unrelated bucket member", bucket + "/kept.txt", False),
            ("gitlink", bucket, True),
        )
        for label, occupied, gitlink in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                def git(*args):
                    return subprocess.check_output(["git", "-C", str(repo), *args])
                def commit():
                    git("-c", "user.name=test", "-c", "user.email=test@example.invalid",
                        "commit", "-qm", "fixture")
                git("init", "-q")
                source = repo / old_path
                source.parent.mkdir(parents=True)
                source.write_bytes(b"original bytes")
                git("add", ".")
                commit()
                if gitlink:
                    sha = mod.git_head_commit(repo)
                    git("update-index", "--add", "--cacheinfo", f"160000,{sha},{occupied}")
                else:
                    kept = repo / occupied
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    kept.write_bytes(b"already retained")
                    git("add", ".")
                commit()
                head_before = mod.git_head_commit(repo)
                plan = mod.build_repo_shallow_plan(repo, [old_path], limit=100)
                expected = f"archive/r/{digest[:16]}/leaf.hpp"
                self.assertEqual(plan["entries"][0]["new_path"], expected)
                self.assertEqual(plan["entries"][0]["blob_sha"], hashlib_sha1_git_blob(b"original bytes"))
                self.assertEqual(plan["entries"][0]["size"], 14)
                self.assertEqual(plan["commit"], head_before)
                self.assertEqual(mod.git_head_commit(repo), head_before)
                self.assertEqual(source.read_bytes(), b"original bytes")
                self.assertEqual(mod.build_repo_shallow_plan(repo, [old_path], limit=100), plan)
                if not gitlink:
                    self.assertEqual(kept.read_bytes(), b"already retained")

    def test_repo_plan_rejects_tracked_file_at_archive_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            old_path = "archive/legacy/leaf.hpp"
            source = repo / old_path
            source.parent.mkdir(parents=True)
            source.write_bytes(b"original bytes")
            blocker = repo / "archive/r"
            blocker.write_bytes(b"retained")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=test",
                            "-c", "user.email=test@example.invalid",
                            "commit", "-qm", "fixture"], check=True)
            with self.assertRaises(ValueError):
                mod.build_repo_shallow_plan(repo, [old_path])
            self.assertEqual(blocker.read_bytes(), b"retained")

    def test_plan_fails_closed_if_archive_root_or_all_hash_buckets_blocked(self):
        import hashlib

        old_path = "archive/legacy/" + "deep/" * 15 + "leaf.hpp"
        items = [{"path": old_path, "blob_sha": "a" * 40, "size": 14}]
        digest = hashlib.sha256(old_path.encode("utf-8")).hexdigest()
        for reserved in (["archive/r"], ["ARCHIVE/R. "], ["ARCHIVE"],
                         [f"archive/r/{digest[:length]}" for length in range(12, 65, 4)]):
            with self.subTest(reserved=reserved), self.assertRaises(ValueError):
                mod.build_shallow_plan(items, occupied_paths=reserved)
        # Empty plan needs no destination at all.
        self.assertEqual(mod.build_shallow_plan([], occupied_paths=["archive/r"])["file_count"], 0)

    def _snapshot_fixture(self, repo):
        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args])
        git("init", "-q")
        old_path = "archive/legacy/deep/packet_inventory.hpp"
        source = repo / old_path
        source.parent.mkdir(parents=True)
        source.write_bytes(b"committed archive bytes")
        readme = repo / "README.md"
        readme.write_bytes(f"intro\r\n{old_path}\n".encode())
        (repo / "docs").mkdir()
        for n in range(34):
            (repo / "docs" / f"{n:02}.md").write_bytes(
                old_path.encode() if n == 33 else b"no reference"
            )
        git("add", ".")
        git("-c", "user.name=test", "-c", "user.email=test@example.invalid",
            "commit", "-qm", "fixture")
        return git, old_path

    def _snapshot_audit(self, repo, manifest=True):
        audit_out = repo / "audit.json"
        plan_out = repo / "plan.json"
        args = ["--repo-root", str(repo), "--win-root", r"D:\fixture",
                "--limit", "45", "--json-out", str(audit_out)]
        if manifest:
            args += ["--plan-manifest-out", str(plan_out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mod.main(args), 0)
        report = json.loads(audit_out.read_text(encoding="utf-8"))
        plan = json.loads(plan_out.read_text(encoding="utf-8")) if manifest else None
        return report, plan

    def test_manifest_snapshot_ignores_index_and_worktree_drift(self):
        for scenario in ("staged removal", "staged addition", "dirty reference",
                         "missing reference", "changed archive bytes"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp)
                git, old_path = self._snapshot_fixture(repo)
                before_report, before_plan = self._snapshot_audit(repo)
                self.assertEqual(before_plan["file_count"], 1)
                self.assertEqual(before_report["archive_ref_count"], 2)
                self.assertEqual(before_report["archive_refs"][0]["line"], 2)
                if scenario == "staged removal":
                    git("rm", "--cached", "--", old_path)
                elif scenario == "staged addition":
                    added = repo / "archive/legacy/deep/second_inventory.hpp"
                    added.write_bytes(b"new file")
                    git("add", str(added))
                elif scenario == "dirty reference":
                    (repo / "README.md").write_bytes(b"no reference")
                elif scenario == "missing reference":
                    git("update-index", "--skip-worktree", "docs/33.md")
                    (repo / "docs/33.md").unlink()
                else:
                    (repo / old_path).write_bytes(b"dirty archive bytes")
                    git("add", old_path)
                report, plan = self._snapshot_audit(repo)
                self.assertEqual(report, before_report)
                self.assertEqual(plan, before_plan)
                self.assertEqual(report["source"], "commit_tree")
                # Ordinary working-copy audits retain their prior staged-path and
                # local-reference semantics, not the manifest's committed view.
                live, _ = self._snapshot_audit(repo, manifest=False)
                self.assertEqual(live["source"], "index_and_worktree")
                if scenario == "staged removal":
                    self.assertEqual(live["over_limit_archive_paths"], [])
                elif scenario == "staged addition":
                    self.assertEqual(len(live["over_limit_archive_paths"]), 2)
                elif scenario in ("dirty reference", "missing reference"):
                    self.assertEqual(live["archive_ref_count"], 1)

    def test_manifest_snapshot_uses_one_head_even_if_new_commit_arrives(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git, old_path = self._snapshot_fixture(repo)
            before_report, before_plan = self._snapshot_audit(repo)
            actual_head = mod.git_head_commit
            def move_head_after_read(root):
                commit = actual_head(root)
                git("rm", "--", old_path)
                git("-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "concurrent update")
                return commit
            with mock.patch.object(mod, "git_head_commit", side_effect=move_head_after_read) as read_head:
                report, plan = self._snapshot_audit(repo)
            self.assertEqual(read_head.call_count, 1)
            self.assertNotEqual(actual_head(repo), before_plan["commit"])
            self.assertEqual(report, before_report)
            self.assertEqual(plan, before_plan)

    def test_cli_plan_manifest_uses_real_git_blob_shas_in_temp_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            content = b"// exact archived bytes\n"
            blob_sha = hashlib_sha1_git_blob(content)
            rel = "archive/legacy/" + "deep/" * 40 + "packet_inventory.hpp"
            full = repo / rel
            full.parent.mkdir(parents=True)
            full.write_bytes(content)
            # A live long file must never enter the archive migration plan.
            # Each path component stays <= 255 chars for Linux ext4 NAME_MAX.
            live_rel = "arcane/" + ("x" * 60 + "/") * 5 + "live.hpp"
            (repo / live_rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / live_rel).write_text("live\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                [
                    "git", "-C", str(repo),
                    "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture",
                ],
                check=True,
            )
            plan_out = repo / "plan.json"
            json_out = repo / "audit.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = mod.main(
                    [
                        "--repo-root", str(repo),
                        "--plan-manifest-out", str(plan_out),
                        "--json-out", str(json_out),
                        "--check-live-only",
                    ]
                )
            # live_rel is over-limit outside archive/, so --check-live-only fails (1),
            # while the plan still only relocates archive/ files.
            self.assertEqual(rc, 1)
            plan = json.loads(plan_out.read_text(encoding="utf-8"))
            self.assertEqual(plan["file_count"], 1)
            entry = plan["entries"][0]
            self.assertEqual(entry["old_path"], rel)
            self.assertEqual(entry["blob_sha"], blob_sha)
            self.assertEqual(entry["size"], len(content))
            self.assertEqual(entry["pinned_url"].split("/blob/")[1].split("/", 1)[0], plan["commit"])


def hashlib_sha1_git_blob(content: bytes) -> str:
    import hashlib

    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


class WindowsUtf16AndReservedNameTests(unittest.TestCase):
    @staticmethod
    def _u16(s: str) -> int:
        return len(s.encode("utf-16-le")) // 2

    def test_exact_259_260_utf16_boundaries_with_non_bmp(self):
        u16 = self._u16
        root = r"D:\根目录"  # BMP non-ASCII root
        base_rel = "archive/"
        overhead = u16(root.rstrip("\\/")) + 1 + u16(base_rel)
        # Non-BMP chars count as 1 Python code point but 2 UTF-16 WCHARs.
        n_nonbmp_259 = (259 - overhead) // 2
        rem_259 = (259 - overhead) - 2 * n_nonbmp_259
        rel_259 = base_rel + "\U0001f600" * n_nonbmp_259 + "a" * rem_259
        n_nonbmp_260 = (260 - overhead) // 2
        rem_260 = (260 - overhead) - 2 * n_nonbmp_260
        rel_260 = base_rel + "\U0001f600" * n_nonbmp_260 + "a" * rem_260

        self.assertEqual(mod.windows_path_length(rel_259, root), 259)
        self.assertEqual(mod.windows_path_length(rel_260, root), 260)
        self.assertLess(len(mod.windows_abs_path(rel_260, root)), 260)

        report = mod.audit_paths([rel_259, rel_260], win_root=root, limit=260)
        self.assertEqual(report["absolute_260_plus"], 1)
        self.assertEqual(report["over_limit_archive_paths"], [rel_260])
        self.assertEqual(report["longest_path"]["length"], 260)

        # Non-BMP root as well: parity shifts by 1 WCHAR per emoji.
        root_emoji = "D:\\😀😀😀"
        overhead_e = u16(root_emoji) + 1 + u16(base_rel)
        n259 = (259 - overhead_e) // 2
        rel259_e = base_rel + "\U0001f680" * n259 + "b" * ((259 - overhead_e) - 2 * n259)
        rel260_e = rel259_e + "c"
        self.assertEqual(mod.windows_path_length(rel259_e, root_emoji), 259)
        self.assertEqual(mod.windows_path_length(rel260_e, root_emoji), 260)
        report_e = mod.audit_paths([rel259_e, rel260_e], win_root=root_emoji, limit=260)
        self.assertEqual(report_e["over_limit_archive_paths"], [rel260_e])

    def test_reserved_names_multidot_and_superscripts(self):
        reserved_inputs = [
            "CON.test.hpp",
            "con.foo.bar.txt",
            "PRN.a.hpp",
            "AUX.md",
            "NUL.test",
            "COM1.test.cpp",
            "com9.x",
            "LPT3.hpp",
            "COM¹.test.hpp",
            "COM².foo.cpp",
            "COM³.hpp",
            "LPT¹.a.b",
            "LPT².test",
            "LPT³.ext",
        ]
        for name in reserved_inputs:
            with self.subTest(name=name):
                stem, ext = mod._clean_stem_and_ext(name)
                self.assertFalse(mod._is_reserved_stem(stem), (name, stem, ext))
                base_before_dot = stem.split(".", 1)[0].rstrip(" ").upper()
                self.assertNotIn(base_before_dot, mod.WINDOWS_RESERVED_STEMS)
                target = mod.propose_shallow_target(f"archive/deep/{name}", max_win_len=180)
                base_name = target.rsplit("/", 1)[-1]
                self.assertFalse(mod._is_reserved_stem(base_name), (name, target))

        # Non-reserved lookalikes stay untouched in stem cleaning.
        for ok_name in ("CONSOLE.hpp", "COM0.test", "LPT10.txt", "COM¹⁰.hpp", "conso.le"):
            stem, _ = mod._clean_stem_and_ext(ok_name)
            self.assertEqual(stem, ok_name.rsplit(".", 1)[0])

    def test_truncation_does_not_create_reserved_stem(self):
        for budget in range(40, 100):
            target = mod.propose_shallow_target(
                "archive/a/CONSOLE.long", win_root=r"D:\r", max_win_len=budget
            )
            base_name = target.rsplit("/", 1)[-1]
            self.assertLessEqual(mod.windows_path_length(target, r"D:\r"), budget)
            self.assertFalse(mod._is_reserved_stem(base_name), (budget, target))
            self.assertNotEqual(base_name, "CON.long")

        self.assertFalse(mod._is_reserved_stem(mod._fit_stem("CONSOLE", 3)))
        self.assertFalse(mod._is_reserved_stem(mod._fit_stem("CON.test", 7)))
        self.assertLessEqual(mod._utf16_len(mod._fit_stem("CON.test", 7)), 7)
        self.assertFalse(mod._is_reserved_stem(mod._fit_stem("COM¹abc", 4)))

        # Collision-suffix fallback with tight budget and non-BMP basename.
        rel = "archive/a/" + "CON" + "😀" * 40 + "SOLE.long"
        with mock.patch.object(mod, "PROPOSED_HASH_HEX_LEN", 64):
            first = mod.propose_shallow_target(rel, win_root="D:\\", max_win_len=86)
            used_lower = {first.lower()}
            second = mod.propose_shallow_target(
                rel, win_root="D:\\", max_win_len=86, used_lower=used_lower
            )
        self.assertNotEqual(first, second)
        for t in (first, second):
            self.assertLessEqual(mod.windows_path_length(t, "D:\\"), 86)
            base_name = t.rsplit("/", 1)[-1]
            self.assertFalse(mod._is_reserved_stem(base_name), t)
            self.assertFalse(mod._is_reserved_stem(t.split("/")[-1].split(".", 1)[0]), t)
            self.assertFalse(any(0xD800 <= ord(c) <= 0xDFFF for c in t), t)

    def test_unicode_roots_and_long_unicode_basenames_extensions(self):
        u16 = self._u16
        roots = [
            r"D:\用户\checkout",
            "D:/работа/проверка/",
            r"D:\😀😀\根",
        ]
        names = [
            "😀" * 150 + ".test.hpp",
            "数据" * 100 + ".配置",
            "CON." + "😀" * 120 + ".hpp",
            "COM²" + "é" * 200 + ".json",
            "x" * 250 + "." + "😀" * 100,
        ]
        items = []
        for i, name in enumerate(names):
            rel = f"archive/lane/{'подкаталог/' * 8}{i}-{name}"
            items.append({"path": rel, "blob_sha": f"{i}" * 40, "size": 10 + i})

        for root in roots:
            for max_len in (180, 120, 90):
                with self.subTest(root=root, max_len=max_len):
                    plan = mod.build_shallow_plan(items, win_root=root, max_win_len=max_len)
                    self.assertEqual(plan["collisions"], 0)
                    self.assertEqual(plan["case_insensitive_collisions"], 0)
                    for entry in plan["entries"]:
                        target = entry["new_path"]
                        wlen = mod.windows_path_length(target, root)
                        self.assertLessEqual(wlen, max_len)
                        self.assertEqual(u16(entry["new_windows_path"]), wlen)
                        base_name = target.rsplit("/", 1)[-1]
                        self.assertFalse(mod._is_reserved_stem(base_name), target)
                        self.assertEqual(target.encode("utf-16-le").decode("utf-16-le"), target)
                        self.assertFalse(any(0xD800 <= ord(ch) <= 0xDFFF for ch in target), target)
                        self.assertEqual(entry["mode"], "100644")
                        self.assertIn("blob_sha", entry)


class RealRepoTests(unittest.TestCase):
    def test_live_only_check_passes_on_real_repo(self):
        proc = subprocess.run(
            [sys.executable, "-B", str(TOOLS_DIR / "audit_windows_long_paths.py"), "--check-live-only"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
        self.assertIn("colon_paths: 0", proc.stdout)
        self.assertIn("LIVE_CHECK: PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
