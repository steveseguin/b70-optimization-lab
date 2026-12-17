"""Local engine candidates must never reuse or overwrite the pinned release slot."""
import contextlib
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from b70_cli import catalog, downloader, main, planner


class TestLocalEngineStage(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.home = self.root / "home with spaces"
        env = dict(os.environ, B70_HOME=str(self.home))
        env.pop("B70_ENGINE_DIR", None)
        env.pop("B70_UNIVERSAL_ENGINE_DIR", None)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, env, clear=True))
        stack.enter_context(mock.patch.object(downloader, "download_file", side_effect=AssertionError("unexpected download")))
        pkg = downloader.INKLING2_RELEASE["asset_name"].removesuffix(".tar.gz")
        self.old = self.home / "engines" / pkg
        self.build(self.old, b"pinned", native=True)

    def build(self, dest, binary, *, native):
        (dest / "bin").mkdir(parents=True)
        (dest / "bin" / "b70_engine").write_bytes(binary)
        if native:
            (dest / "serve").mkdir()
            (dest / "serve" / "universal_server.py").touch()
        else:
            (dest / "server.py").touch()
        (dest / "manifest.json").write_text(json.dumps({
            "inkling_native_serve": native,
            "binaries": {"engine": {"path": "bin/b70_engine", "sha256": hashlib.sha256(binary).hexdigest()}},
        }))

    def archive(self, tag, binary):
        stage = self.root / tag / "candidate"
        self.build(stage, binary, native=True)
        archive = stage.parent / "candidate.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(stage, arcname=stage.name)
        return archive

    def test_explicit_local_candidate_with_warm_pinned_release(self):
        archive = self.archive("new", b"native")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main.main(["pull", "--engine-only", "--tarball", str(archive)]), 0)
        staged = self.home / "engines" / "local" / downloader.sha256_file(archive)
        self.assertIn(f"B70_ENGINE_DIR='{staged}'", out.getvalue())
        self.assertEqual((staged / "bin" / "b70_engine").read_bytes(), b"native")
        self.assertEqual(downloader.find_installed_inkling2_engine(), self.old)
        with mock.patch.dict(os.environ, {"B70_ENGINE_DIR": str(staged)}):
            self.assertEqual(downloader.find_installed_inkling2_engine(), staged)
            self.assertTrue(downloader.inkling_native_serve_supported(staged))
        self.assertEqual(downloader.install_inkling2_release(), self.old)
        self.assertEqual((self.old / "bin" / "b70_engine").read_bytes(), b"pinned")

    def test_missing_and_invalid_archives_fail_even_with_warm_pinned_release(self):
        missing, invalid = self.root / "missing.tar.gz", self.root / "invalid.tar.gz"
        invalid.write_bytes(b"not a tarball")
        for archive in (missing, invalid):
            with self.subTest(archive=archive), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main.main(["pull", "--engine-only", "--tarball", str(archive)]), 1)
        self.assertEqual(downloader.install_inkling2_release(), self.old)

    def test_fresh_home_stages_without_downloading_a_release(self):
        archive = self.archive("fresh", b"native")
        fresh = self.root / "fresh-home"
        with mock.patch.dict(os.environ, {"B70_HOME": str(fresh)}):
            staged = downloader.install_inkling2_release(local_tarball=archive)
            self.assertEqual(staged, fresh / "engines" / "local" / downloader.sha256_file(archive))
            self.assertEqual((staged / "bin/b70_engine").read_bytes(), b"native")
            self.assertFalse((fresh / "engines" / self.old.name).exists())

    def test_same_name_distinct_bytes_and_force_do_not_replace_pinned_install(self):
        a = self.archive("a", b"native a")
        b = self.archive("b", b"native b")
        path_a = downloader.install_inkling2_release(local_tarball=a)
        path_b = downloader.install_inkling2_release(local_tarball=b, force=True)
        self.assertNotEqual(path_a, path_b)
        self.assertEqual(downloader.install_inkling2_release(local_tarball=a), path_a)
        self.assertEqual((path_a / "bin/b70_engine").read_bytes(), b"native a")
        self.assertEqual((path_b / "bin/b70_engine").read_bytes(), b"native b")
        self.assertEqual((self.old / "bin/b70_engine").read_bytes(), b"pinned")


class TestInklingExplicitEngine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "isolated home"
        self.source = self.root / "local Arcane"
        model = self.root / "model.gguf"
        model.write_bytes(b"synthetic")
        self.entry = catalog.ModelEntry(
            id="inkling-2-mini", name="Inkling", tier=1, engine="inkling2", architecture="inkling2_loop",
            local_path=str(model), files=[catalog.ModelFileSpec("model.gguf", "fixture/inkling")],
        )
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": str(self.home)}, clear=True))
        stack.enter_context(mock.patch.object(main, "resolve_model", return_value=self.entry))
        plan = planner.build_launch_plan
        stack.enter_context(mock.patch.object(main, "build_launch_plan",
                                              side_effect=lambda entry, opts: plan(entry, opts, free_cards=[0])))
        self.install = stack.enter_context(mock.patch.object(
            downloader, "install_inkling2_release", side_effect=AssertionError("unexpected managed install")))
        self.download = stack.enter_context(mock.patch.object(
            downloader, "download_file", side_effect=self.fake_download))

    @staticmethod
    def fake_download(_url, dest, **_kwargs):
        return dest.write_bytes(b"synthetic")

    def build(self, root, *, subdir="build", name="b70_engine", magic=b"\x7fELF",
              native=True, has_server=True, supported=True):
        path = root / subdir / name
        path.parent.mkdir(parents=True)
        arches = b"inkling2 / inkling2_loop" if supported else b"llama, qwen3"
        path.write_bytes(magic + b"\0  Architectures: " + arches + b"\nUsage: ...\0")
        path.chmod(0o755)
        if has_server:
            server = root / "serve" / "universal_server.py"
            server.parent.mkdir()
            server.write_text(
                'INKLING2_ARCHS = ("inkling2", "inkling2_loop")\nparser.add_argument("--draft")\n'
                if native else "# pre-native launcher\n", encoding="utf-8")
        return path

    def cli(self, args, code=0):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main.main(args), code, err.getvalue())
        self.assertNotIn("B70_UNIVERSAL_ENGINE_BIN", os.environ)
        return out.getvalue(), err.getvalue()

    def test_plan_honors_source_worker_with_cold_and_warm_cache(self):
        worker = self.build(self.source)
        for warm in (False, True):
            if warm:
                self.build(self.home / "engines" / "arcane-v2-fixture-universal-x86_64", subdir="bin")
            with self.subTest(warm=warm):
                out, _ = self.cli(["plan", self.entry.id, "--engine", str(worker)])
                self.assertIn(str(worker), out)
                self.assertIn(str(self.source / "serve" / "universal_server.py"), out)
                self.assertNotIn(str(self.home / "engines"), out)
        self.install.assert_not_called()
        self.download.assert_not_called()

    def test_pull_uses_source_and_still_fetches_only_model_files(self):
        worker = self.build(self.source)
        out, _ = self.cli(["pull", self.entry.id, "--engine", str(worker), "--no-drafter"])
        self.assertIn("Ready: inkling-2-mini", out)
        self.download.assert_called_once()
        self.install.assert_not_called()

    def test_no_override_still_uses_managed_worker_and_installs_when_needed(self):
        root = self.home / "engines" / "arcane-v2-fixture-universal-x86_64"
        with mock.patch.object(planner, "install_inkling2_release", side_effect=lambda _release: self.build(
                root, subdir="bin").parent.parent) as plan_install:
            self.assertIn(str(root / "bin" / "b70_engine"), self.cli(["plan", self.entry.id])[0])
            self.assertIn(str(root / "bin" / "b70_engine"), self.cli(["plan", self.entry.id])[0])
            plan_install.assert_called_once()
        self.install.assert_not_called()

    def test_bad_explicit_worker_does_not_install_download_or_spawn(self):
        self.build(self.home / "engines" / "arcane-v2-fixture-universal-x86_64", subdir="bin")
        for case, fixture, error in (
            ("missing launcher", {"has_server": False}, "requires a matching native Inkling-2"),
            ("old launcher", {"native": False}, "requires a matching native Inkling-2"),
            ("wrong worker", {"supported": False}, "does not advertise native Inkling-2"),
        ):
            worker = self.build(self.root / case, **fixture)
            for args in (["plan"], ["pull"], ["serve", "-d"], ["run"]):
                with self.subTest(case=case, args=args), mock.patch.object(main.subprocess, "Popen") as launch:
                    _, stderr = self.cli([*args, self.entry.id, "--engine", str(worker)], code=1)
                    self.assertIn(error, stderr)
                    launch.assert_not_called()
        self.install.assert_not_called()
        self.download.assert_not_called()

    def test_windows_pe_fixture_uses_exact_executable_with_local_launcher(self):
        worker = self.build(self.source, name="arcane custom.exe", magic=b"MZ")
        with mock.patch.object(downloader, "WINDOWS", True), mock.patch.object(planner, "WINDOWS", True), \
             mock.patch.object(main, "WINDOWS", True):
            out, _ = self.cli(["plan", self.entry.id, "--engine", str(worker)])
        self.assertIn(str(worker), out)
        self.assertIn(str(self.source / "serve" / "universal_server.py"), out)
        self.install.assert_not_called()
