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

from b70_cli import downloader, main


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
        self.build(self.old, b"legacy", native=False)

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
        self.assertEqual((self.old / "bin" / "b70_engine").read_bytes(), b"legacy")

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
        self.assertEqual((self.old / "bin/b70_engine").read_bytes(), b"legacy")
