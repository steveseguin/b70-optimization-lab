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

from b70_cli import downloader, hardware, main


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

    def test_wave_fj_v211_version_sort_and_manifest_sha256_verification(self):
        """Wave FJ: v2.11 > v2.10 > v2.9 across engine discovery AND find_sycl_runtime + SHA-256 fail-closed."""
        v29 = self.home / "engines" / "arcane-v2.9-universal-bmg_g31-ubuntu2404-x86_64"
        v210 = self.home / "engines" / "arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64"
        v211 = self.home / "engines" / "arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64"
        for d, payload in ((v29, b"v29"), (v210, b"v210"), (v211, b"v211")):
            if not d.exists():
                self.build(d, payload, native=True)
            (d / "lib").mkdir(exist_ok=True)
            (d / "lib" / "libsycl.so.9").write_bytes(payload)
            # Ensure Windows executable lookup also sees bin/b70_engine.exe on Win11 test runs.
            if hardware.WINDOWS:
                (d / "bin" / "b70_engine.exe").write_bytes(payload)

        self.assertEqual(downloader.find_installed_universal_engine(), v211)
        self.assertEqual(downloader.find_installed_inkling2_engine(), v211)
        with mock.patch.object(hardware, "WINDOWS", False):
            self.assertEqual(hardware.find_sycl_runtime(libs={}), str(v211 / "lib" / "libsycl.so.9"))

        # Verify v2.11.1 patch beats v2.11 beats v2.10 beats v2.9 numerically.
        order = [
            Path("arcane-v2.9-universal-bmg_g31-ubuntu2404-x86_64"),
            Path("arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64"),
            Path("arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64"),
            Path("arcane-v2.11.1-universal-bmg_g31-ubuntu2404-x86_64"),
        ]
        ranked = [p.name for p in sorted(order, key=hardware.engine_dir_sort_key, reverse=True)]
        self.assertEqual(
            ranked,
            [
                "arcane-v2.11.1-universal-bmg_g31-ubuntu2404-x86_64",
                "arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64",
                "arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64",
                "arcane-v2.9-universal-bmg_g31-ubuntu2404-x86_64",
            ],
        )

        # Synthetic arcane-v2.11-universal tarball: valid SHA-256 installs cleanly; corrupted binary SHA-256 fails closed!
        v211_pkg = "arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64"
        stage_ok = self.root / "v211_ok" / v211_pkg
        self.build(stage_ok, b"v211-good-bin", native=True)
        tar_ok = self.root / "v211_ok" / f"{v211_pkg}.tar.gz"
        with tarfile.open(tar_ok, "w:gz") as tf:
            tf.add(stage_ok, arcname=v211_pkg)
        rel_v211 = {
            "tag": "arcane-v2.11-universal",
            "version": "v2.11-universal",
            "asset_name": f"{v211_pkg}.tar.gz",
            "asset_url": f"https://example.invalid/{v211_pkg}.tar.gz",
            "asset_sha256": downloader.sha256_file(tar_ok),
        }
        installed = downloader.install_universal_release(rel_v211, local_tarball=tar_ok)
        self.assertTrue((installed / "manifest.json").is_file())
        self.assertEqual((installed / "bin" / "b70_engine").read_bytes(), b"v211-good-bin")

        # Tamper manifest binary sha256 -> MUST fail closed with Checksum mismatch!
        stage_bad = self.root / "v211_bad" / v211_pkg
        self.build(stage_bad, b"v211-good-bin", native=True)
        mf = json.loads((stage_bad / "manifest.json").read_text(encoding="utf-8"))
        mf["binaries"]["engine"]["sha256"] = "0" * 64
        (stage_bad / "manifest.json").write_text(json.dumps(mf), encoding="utf-8")
        tar_bad = self.root / "v211_bad" / f"{v211_pkg}.tar.gz"
        with tarfile.open(tar_bad, "w:gz") as tf:
            tf.add(stage_bad, arcname=v211_pkg)
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            downloader.install_universal_release(rel_v211, local_tarball=tar_bad)
