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

    def test_wave_fm_812_doctor_selected_bundle_sycl_provenance_all_5_fixtures(self):
        """#812: doctor reports selected bundle SYCL & host fallback separately across all 5 requested CPU fixtures."""
        def _make_complete(dest: Path, *, with_sycl: bool, payload: bytes = b"bin", win_dll: bool = False) -> Path:
            self.build(dest, payload, native=True)
            (dest / "bin" / "b70_engine.exe").write_bytes(payload)
            if with_sycl:
                (dest / "lib").mkdir(exist_ok=True)
                (dest / "lib" / "libsycl.so.9").write_bytes(payload)
                if win_dll:
                    (dest / "bin" / "sycl9.dll").write_bytes(payload)
            return dest

        def _doctor_posix(extra_env: dict[str, str], *, ldconfig_libs: dict[str, str], oneapi_cands: tuple[str, ...] = ()) -> dict:
            clean_home = self.root / f"h812_{id(extra_env)}"
            # Allow caller to pass custom B70_HOME if present
            env = {"B70_HOME": str(extra_env.get("B70_HOME", clean_home)), "PATH": ""}
            env.update(extra_env)
            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(hardware, "WINDOWS", False),
                mock.patch.object(hardware, "ONEAPI_LIB_CANDIDATES", oneapi_cands),
                mock.patch.object(hardware, "_ldconfig_libraries", return_value=ldconfig_libs),
                mock.patch.object(hardware, "detect_intel_gpus", return_value=[]),
                mock.patch.object(hardware, "_read_meminfo_gib", return_value={"MemTotal": 64.0, "MemAvailable": 32.0}),
                mock.patch.object(hardware, "_neo_version", return_value=None),
                mock.patch.object(hardware, "find_server_python", return_value=None),
                mock.patch.object(hardware, "find_llama_server", return_value=None),
                mock.patch.object(hardware, "find_ctxkeeper", return_value=None),
                mock.patch.object(hardware.shutil, "which", return_value=None),
            ):
                rep = hardware.run_doctor()
                return hardware.report_to_dict(rep)

        # Fixture (1): Explicit local candidate under engines/local/<digest>, host libs absent,
        #              tested via ALL THREE documented overrides (B70_ENGINE_DIR, B70_UNIVERSAL_ENGINE_DIR, B70_UNIVERSAL_ENGINE_BIN)!
        h1 = self.root / "fix1_home"
        local_bundle = _make_complete(h1 / "engines" / "local" / ("a" * 64), with_sycl=True, payload=b"local-zero-oneapi")
        for override_key, override_val in (
            ("B70_ENGINE_DIR", str(local_bundle)),
            ("B70_UNIVERSAL_ENGINE_DIR", str(local_bundle)),
            ("B70_UNIVERSAL_ENGINE_BIN", str(local_bundle / "bin" / "b70_engine")),
        ):
            with self.subTest(fixture="1_explicit_local", override=override_key):
                d = _doctor_posix({"B70_HOME": str(h1), override_key: override_val}, ldconfig_libs={})
                sr = d["sycl_runtime"]
                self.assertTrue(sr["ok"])
                self.assertTrue(sr["selected_bundle_ok"])
                self.assertFalse(sr["host_ok"])
                self.assertEqual(sr["provenance"], "selected_bundle")
                self.assertEqual(Path(sr["selected_engine_root"]), local_bundle)
                self.assertEqual(Path(sr["selected_bundle_path"]), local_bundle / "lib" / "libsycl.so.9")
                self.assertEqual(Path(sr["path"]), local_bundle / "lib" / "libsycl.so.9")

        # Fixture (2): Incomplete newer managed dir (lib/libsycl.so.9 ONLY) vs complete older bundle WITHOUT bundled SYCL ->
        #              doctor MUST select the older complete bundle and MUST NOT steal lib/libsycl.so.9 from the incomplete newer dir!
        h2 = self.root / "fix2_home"
        older_complete = _make_complete(h2 / "engines" / "arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64", with_sycl=False)
        newer_incomplete = h2 / "engines" / "arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64"
        (newer_incomplete / "lib").mkdir(parents=True)
        (newer_incomplete / "lib" / "libsycl.so.9").write_bytes(b"stray-lib")
        d2 = _doctor_posix({"B70_HOME": str(h2)}, ldconfig_libs={})
        sr2 = d2["sycl_runtime"]
        self.assertEqual(Path(sr2["selected_engine_root"]), older_complete)
        self.assertFalse(sr2["selected_bundle_ok"])
        self.assertFalse(sr2["host_ok"])
        self.assertFalse(sr2["ok"])
        self.assertIsNone(sr2["path"])
        self.assertEqual(sr2["provenance"], "missing")
        self.assertTrue(any("no bundled libsycl.so.9" in w for w in d2["warnings"]))

        # Fixture (3): Explicit older bundle (WITHOUT bundled SYCL) selected while newer complete managed bundle HAS SYCL ->
        #              doctor MUST report selected_bundle_ok=False (never steal newer bundle's lib!) and keep host_fallback separate!
        h3 = self.root / "fix3_home"
        explicit_old = _make_complete(h3 / "engines" / "local" / ("b" * 64), with_sycl=False)
        _make_complete(h3 / "engines" / "arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64", with_sycl=True)
        d3_no_host = _doctor_posix({"B70_HOME": str(h3), "B70_ENGINE_DIR": str(explicit_old)}, ldconfig_libs={})
        self.assertEqual(Path(d3_no_host["sycl_runtime"]["selected_engine_root"]), explicit_old)
        self.assertFalse(d3_no_host["sycl_runtime"]["selected_bundle_ok"])
        self.assertFalse(d3_no_host["sycl_runtime"]["ok"])
        self.assertIsNone(d3_no_host["sycl_runtime"]["path"])

        # Same explicit older bundle with host ldconfig libsycl present -> provenance="host_fallback", selected_bundle_ok=False!
        d3_host = _doctor_posix(
            {"B70_HOME": str(h3), "B70_ENGINE_DIR": str(explicit_old)},
            ldconfig_libs={"libsycl.so.9": "/usr/lib/x86_64-linux-gnu/libsycl.so.9"},
        )
        sr3h = d3_host["sycl_runtime"]
        self.assertEqual(Path(sr3h["selected_engine_root"]), explicit_old)
        self.assertFalse(sr3h["selected_bundle_ok"])
        self.assertTrue(sr3h["host_ok"])
        self.assertTrue(sr3h["ok"])
        self.assertEqual(sr3h["provenance"], "host_fallback")
        self.assertEqual(sr3h["host_path"], "/usr/lib/x86_64-linux-gnu/libsycl.so.9")
        self.assertTrue(any("compatibility" in w for w in d3_host["warnings"]))

        # Fixture (4): System fallback (no bundle installed) AND neither bundle nor host!
        h4 = self.root / "fix4_home"
        d4_sys = _doctor_posix(
            {"B70_HOME": str(h4)},
            ldconfig_libs={"libsycl.so.9": "/usr/lib/libsycl.so.9"},
        )
        self.assertIsNone(d4_sys["sycl_runtime"]["selected_engine_root"])
        self.assertFalse(d4_sys["sycl_runtime"]["selected_bundle_ok"])
        self.assertTrue(d4_sys["sycl_runtime"]["host_ok"])
        self.assertEqual(d4_sys["sycl_runtime"]["provenance"], "host_fallback")

        d4_none = _doctor_posix({"B70_HOME": str(h4)}, ldconfig_libs={})
        self.assertIsNone(d4_none["sycl_runtime"]["selected_engine_root"])
        self.assertFalse(d4_none["sycl_runtime"]["ok"])
        self.assertEqual(d4_none["sycl_runtime"]["provenance"], "missing")

        # Fixture (5): Existing Windows PATH/DLL behavior preserved AND selected Windows bundle DLL preferred!
        h5 = self.root / "fix5_win"
        win_path_dir = self.root / "win_path_sycl"
        win_path_dir.mkdir()
        (win_path_dir / "sycl9.dll").write_bytes(b"host-win-sycl")
        (win_path_dir / "ze_loader.dll").write_bytes(b"host-win-ze")
        win_bundle = _make_complete(h5 / "engines" / "local" / ("c" * 64), with_sycl=True, win_dll=True)
        with (
            mock.patch.dict(os.environ, {"B70_HOME": str(h5), "PATH": str(win_path_dir)}, clear=True),
            mock.patch.object(hardware, "WINDOWS", True),
            mock.patch.object(hardware, "PATH_SEPARATOR", ";"),
            mock.patch.object(hardware, "msvcrt", new=None, create=True),
            mock.patch.object(hardware, "detect_intel_gpus", return_value=[]),
            mock.patch.object(hardware, "read_mem_gib", return_value=(64.0, 32.0)),
            mock.patch.object(hardware, "find_server_python", return_value=None),
            mock.patch.object(hardware, "find_llama_server", return_value=None),
            mock.patch.object(hardware, "find_ctxkeeper", return_value=None),
            mock.patch.object(hardware.shutil, "which", return_value=None),
        ):
            rep_win_host = hardware.report_to_dict(hardware.run_doctor())
            self.assertEqual(rep_win_host["sycl_runtime"]["provenance"], "host_fallback")
            self.assertEqual(Path(rep_win_host["sycl_runtime"]["path"]), win_path_dir / "sycl9.dll")

            with mock.patch.dict(os.environ, {"B70_ENGINE_DIR": str(win_bundle)}):
                rep_win_bundle = hardware.report_to_dict(hardware.run_doctor())
                self.assertEqual(rep_win_bundle["sycl_runtime"]["provenance"], "selected_bundle")
                self.assertEqual(Path(rep_win_bundle["sycl_runtime"]["selected_bundle_path"]), win_bundle / "bin" / "sycl9.dll")
                self.assertEqual(Path(rep_win_bundle["sycl_runtime"]["host_path"]), win_path_dir / "sycl9.dll")

    def test_wave_gb_812_c1_all_binary_layouts_daemon_parity_and_invalid_bin_override(self):
        """#812 c1: shared resolver covers bin/build x b70_engine/arcane (+ .exe) in CLI & daemon, and distinguishes invalid BIN override."""
        import argparse
        import io
        from b70_cli import daemon, main as b70_main

        def _make_layout_bundle(dest: Path, folder: str, bin_name: str, *, with_sycl: bool) -> Path:
            (dest / folder).mkdir(parents=True, exist_ok=True)
            (dest / "serve").mkdir(parents=True, exist_ok=True)
            (dest / folder / bin_name).write_bytes(b"native-bin")
            (dest / "serve" / "universal_server.py").write_text("# stub\n", encoding="utf-8")
            if with_sycl:
                (dest / "lib").mkdir(parents=True, exist_ok=True)
                (dest / "lib" / "libsycl.so.9").write_bytes(b"bundle-sycl")
                (dest / "bin").mkdir(parents=True, exist_ok=True)
                (dest / "bin" / "sycl9.dll").write_bytes(b"bundle-win-sycl")
            return dest

        # 1. All 4 POSIX binary layouts (bin/b70_engine, bin/arcane, build/b70_engine, build/arcane) selected via B70_ENGINE_DIR
        #    while a stale newer managed bundle with libsycl.so.9 exists -> BOTH CLI cmd_doctor AND DaemonController.status()
        #    must resolve the exact selected root and its own bundled SYCL (never stealing the newer managed bundle).
        for folder, bin_name in (
            ("bin", "b70_engine"),
            ("bin", "arcane"),
            ("build", "b70_engine"),
            ("build", "arcane"),
        ):
            with self.subTest(posix_layout=f"{folder}/{bin_name}"):
                home = self.root / f"c1_{folder}_{bin_name}"
                sel = _make_layout_bundle(home / "engines" / "local" / f"sel_{folder}_{bin_name}", folder, bin_name, with_sycl=True)
                # Newer unrelated managed bundle with its own libsycl.so.9
                _make_layout_bundle(
                    home / "engines" / "arcane-v2.99-universal-bmg_g31-ubuntu2404-x86_64",
                    "bin",
                    "b70_engine",
                    with_sycl=True,
                )
                env = {"B70_HOME": str(home), "B70_ENGINE_DIR": str(sel), "PATH": ""}
                with (
                    mock.patch.dict(os.environ, env, clear=True),
                    mock.patch.object(hardware, "WINDOWS", False),
                    mock.patch.object(hardware, "ONEAPI_LIB_CANDIDATES", ()),
                    mock.patch.object(hardware, "_ldconfig_libraries", return_value={}),
                    mock.patch.object(hardware, "detect_intel_gpus", return_value=[]),
                    mock.patch.object(hardware, "_read_meminfo_gib", return_value={"MemTotal": 64.0, "MemAvailable": 32.0}),
                    mock.patch.object(hardware, "_neo_version", return_value=None),
                    mock.patch.object(hardware, "find_server_python", return_value=None),
                    mock.patch.object(hardware, "find_llama_server", return_value=None),
                    mock.patch.object(hardware, "find_ctxkeeper", return_value=None),
                    mock.patch.object(hardware.shutil, "which", return_value=None),
                    mock.patch.object(b70_main, "WINDOWS", False),
                    mock.patch.object(b70_main, "check_asr_helper", return_value={"detail": "none"}),
                    mock.patch.object(b70_main, "check_tts_helper", return_value={"detail": "none"}),
                ):
                    self.assertEqual(downloader.find_installed_universal_engine(), sel)
                    # Daemon status calls run_doctor() without explicit root -> MUST match selected root!
                    ctrl = daemon.DaemonController("127.0.0.1", 8080)
                    st = ctrl.status()
                    self.assertTrue(st["hardware"]["sycl_ok"])
                    sr_d = st["hardware"]["sycl_runtime"]
                    self.assertEqual(Path(sr_d["selected_engine_root"]), sel)
                    self.assertEqual(Path(sr_d["selected_bundle_path"]), sel / "lib" / "libsycl.so.9")
                    self.assertEqual(sr_d["provenance"], "selected_bundle")
                    self.assertIsNone(sr_d["selected_engine_error"])

                    # CLI cmd_doctor --json matches identically
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        rc = b70_main.cmd_doctor(argparse.Namespace(json=True, fix=False))
                    self.assertEqual(rc, 0)
                    sr_c = json.loads(buf.getvalue())["sycl_runtime"]
                    self.assertEqual(sr_c, sr_d)

                # Same layout WITHOUT bundled SYCL -> daemon & CLI MUST report sycl_ok=False (never steal newer managed bundle!).
                sel_nosycl = _make_layout_bundle(home / "engines" / "local" / f"nosycl_{folder}_{bin_name}", folder, bin_name, with_sycl=False)
                env_no = {"B70_HOME": str(home), "B70_ENGINE_DIR": str(sel_nosycl), "PATH": ""}
                with (
                    mock.patch.dict(os.environ, env_no, clear=True),
                    mock.patch.object(hardware, "WINDOWS", False),
                    mock.patch.object(hardware, "ONEAPI_LIB_CANDIDATES", ()),
                    mock.patch.object(hardware, "_ldconfig_libraries", return_value={}),
                    mock.patch.object(hardware, "detect_intel_gpus", return_value=[]),
                    mock.patch.object(hardware, "_read_meminfo_gib", return_value={"MemTotal": 64.0, "MemAvailable": 32.0}),
                    mock.patch.object(hardware, "_neo_version", return_value=None),
                    mock.patch.object(hardware, "find_server_python", return_value=None),
                    mock.patch.object(hardware, "find_llama_server", return_value=None),
                    mock.patch.object(hardware, "find_ctxkeeper", return_value=None),
                    mock.patch.object(hardware.shutil, "which", return_value=None),
                ):
                    st_no = daemon.DaemonController("127.0.0.1", 8080).status()
                    self.assertFalse(st_no["hardware"]["sycl_ok"])
                    self.assertEqual(Path(st_no["hardware"]["sycl_runtime"]["selected_engine_root"]), sel_nosycl)
                    self.assertEqual(st_no["hardware"]["sycl_runtime"]["provenance"], "missing")

        # 2. Windows executable layout variant: build/arcane.exe selected cleanly over stale managed bundle.
        whome = self.root / "c1_win_arcane"
        wsel = _make_layout_bundle(whome / "engines" / "local" / "win_build_arcane", "build", "arcane.exe", with_sycl=True)
        with (
            mock.patch.dict(os.environ, {"B70_HOME": str(whome), "B70_ENGINE_DIR": str(wsel), "PATH": ""}, clear=True),
            mock.patch.object(hardware, "WINDOWS", True),
            mock.patch.object(hardware, "PATH_SEPARATOR", ";"),
            mock.patch.object(hardware, "msvcrt", new=None, create=True),
            mock.patch.object(hardware, "detect_intel_gpus", return_value=[]),
            mock.patch.object(hardware, "read_mem_gib", return_value=(64.0, 32.0)),
            mock.patch.object(hardware, "find_server_python", return_value=None),
            mock.patch.object(hardware, "find_llama_server", return_value=None),
            mock.patch.object(hardware, "find_ctxkeeper", return_value=None),
            mock.patch.object(hardware.shutil, "which", return_value=None),
        ):
            self.assertEqual(downloader.find_installed_universal_engine(), wsel)
            sr_w = hardware.report_to_dict(hardware.run_doctor())["sycl_runtime"]
            self.assertEqual(Path(sr_w["selected_engine_root"]), wsel)
            self.assertEqual(Path(sr_w["selected_bundle_path"]), wsel / "bin" / "sycl9.dll")
            self.assertEqual(sr_w["provenance"], "selected_bundle")

        # 3. Explicit invalid B70_UNIVERSAL_ENGINE_BIN (missing file OR binary without serve/universal_server.py)
        #    while a complete managed bundle WITH libsycl.so.9 exists -> launch raises FileNotFoundError, and
        #    BOTH CLI doctor (text & --json) AND daemon status MUST report provenance="invalid_override", ok=False,
        #    and NEVER report unselected managed OK text!
        ihome = self.root / "c1_invalid_bin"
        _make_layout_bundle(
            ihome / "engines" / "arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64",
            "bin",
            "b70_engine",
            with_sycl=True,
        )
        lone_bin = self.root / "orphan_dir" / "bin" / "b70_engine"
        lone_bin.parent.mkdir(parents=True)
        lone_bin.write_bytes(b"orphan-bin")
        fake_hw_file = str(self.root / "isolated_pkg" / "cli" / "b70_cli" / "hardware.py")
        for label, bad_bin in (
            ("missing_file", str(self.root / "does_not_exist" / "b70_engine")),
            ("missing_server", str(lone_bin)),
        ):
            with self.subTest(invalid_bin=label):
                env = {"B70_HOME": str(ihome), "B70_UNIVERSAL_ENGINE_BIN": bad_bin, "PATH": ""}
                with (
                    mock.patch.dict(os.environ, env, clear=True),
                    mock.patch.object(hardware, "__file__", fake_hw_file),
                    mock.patch.object(hardware, "WINDOWS", False),
                    mock.patch.object(hardware, "ONEAPI_LIB_CANDIDATES", ()),
                    mock.patch.object(hardware, "_ldconfig_libraries", return_value={}),
                    mock.patch.object(hardware, "detect_intel_gpus", return_value=[]),
                    mock.patch.object(hardware, "_read_meminfo_gib", return_value={"MemTotal": 64.0, "MemAvailable": 32.0}),
                    mock.patch.object(hardware, "_neo_version", return_value=None),
                    mock.patch.object(hardware, "find_server_python", return_value=None),
                    mock.patch.object(hardware, "find_llama_server", return_value=None),
                    mock.patch.object(hardware, "find_ctxkeeper", return_value=None),
                    mock.patch.object(hardware.shutil, "which", return_value=None),
                    mock.patch.object(b70_main, "WINDOWS", False),
                    mock.patch.object(b70_main, "check_asr_helper", return_value={"detail": "none"}),
                    mock.patch.object(b70_main, "check_tts_helper", return_value={"detail": "none"}),
                ):
                    with self.assertRaises(FileNotFoundError):
                        downloader.find_installed_universal_engine()
                    ctrl = daemon.DaemonController("127.0.0.1", 8080)
                    st = ctrl.status()
                    self.assertFalse(st["hardware"]["sycl_ok"])
                    sr_d = st["hardware"]["sycl_runtime"]
                    self.assertEqual(sr_d["provenance"], "invalid_override")
                    self.assertFalse(sr_d["ok"])
                    self.assertIsNone(sr_d["path"])
                    self.assertTrue(sr_d["selected_engine_error"])
                    rep_direct = hardware.run_doctor()
                    self.assertTrue(any("Explicit engine selection is invalid" in w for w in rep_direct.warnings))

                    buf_txt = io.StringIO()
                    with mock.patch("sys.stdout", buf_txt):
                        rc = b70_main.cmd_doctor(argparse.Namespace(json=False, fix=False))
                    self.assertEqual(rc, 0)
                    out_txt = buf_txt.getvalue()
                    self.assertIn("INVALID SELECTION", out_txt)
                    self.assertIn("b70-universal=INVALID", out_txt)
                    self.assertNotIn("SYCL Runtime  : OK", out_txt)

        # 4. Upstream PATH policy preserved: PATH arcane-only (no b70_engine on PATH) remains unselected.
        phome = self.root / "c1_path_arcane_only"
        path_bundle = _make_layout_bundle(self.root / "path_arcane_bundle", "bin", "arcane", with_sycl=True)
        with (
            mock.patch.dict(os.environ, {"B70_HOME": str(phome), "PATH": str(path_bundle / "bin")}, clear=True),
            mock.patch.object(hardware, "WINDOWS", False),
            mock.patch.object(hardware.shutil, "which", side_effect=lambda name: None if name == "b70_engine" else str(path_bundle / "bin" / name)),
        ):
            self.assertIsNone(downloader.find_installed_universal_engine())
            self.assertIsNone(hardware.find_selected_engine_root())
