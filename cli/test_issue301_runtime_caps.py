"""Issue #301: validate the selected worker before engine or weight transfers."""
import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from b70_cli import catalog, downloader, main, planner
from test_b70 import _make_synthetic_gguf
from test_wave16b_migrated_models import _write_qwen35_gguf


V16 = {
    "tag": "arcane-v1.6-universal",
    "asset_sha256": "c5159bd10aa5ab5805612b23eb2fb07b8941570e4b9eda45924a5e2577d464d5",
}
OLD = b"\x7fELF Architectures: qwen4exp, gemma4, qwen35, qwen35moe, lfm3\nUsage: --draft --mtp 0..7\0minicpm5"
NEW = (b"\x7fELF Architectures: qwen35, qwen35moe, deepseek2, glm4moelite,\n"
       b"                 lfm2, lfm2moe, deepseek41\nUsage: --mtp --draft\n"
       b"Supported GGUF architectures: llama, minicpm5, lfm2.\0embedded-nextn\0")
MLA = ("glm-4.7-flash-ud-q4-k-xl", "deepseek-coder-v2-lite-q4-k-m")
ORNITH = "ornith-1.5-35b-a3b-q4-k-m"
DS1214 = "deepseek-v4.1-flash-1214"


class RuntimeCapabilities(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.cache = self.root / "engines" / "arcane-v1.6-universal-bmg_g31-ubuntu2404-x86_64"
        stack.enter_context(mock.patch.dict(os.environ, B70_HOME=str(self.root), PATH=""))
        for key in ("B70_UNIVERSAL_ENGINE_BIN", "B70_ENGINE_DIR", "B70_UNIVERSAL_ENGINE_DIR"):
            os.environ.pop(key, None)
        stack.enter_context(mock.patch.object(catalog, "get_model_search_dirs", return_value=[]))
        self.install = stack.enter_context(mock.patch.object(downloader, "install_universal_release"))
        self.download = stack.enter_context(mock.patch.object(downloader, "download_file", side_effect=self.transfer))
        self.start = stack.enter_context(mock.patch.object(main, "start_worker", side_effect=RuntimeError("planned")))
        self.serve = stack.enter_context(mock.patch.object(main, "run_daemon", return_value=0))
        stack.enter_context(mock.patch.object(planner, "detect_intel_gpus",
                                              return_value=[mock.Mock(index=0, busy=False, is_b70=True)]))

    @staticmethod
    def transfer(url, dest, **kwargs):
        if "Ornith" in dest.name:
            _write_qwen35_gguf(dest, "qwen35moe", nextn=1)
        else:
            _make_synthetic_gguf(dest, "deepseek2", "fixture")

    def bundle(self, image, root=None, folder="bin"):
        root = root or self.cache
        binary = root / folder / "b70_engine"
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(image)
        binary.chmod(0o755)
        server = root / "serve/universal_server.py"
        server.parent.mkdir(exist_ok=True)
        server.write_text("LFM_NATIVE_ARCHS = ('lfm2', 'lfm2moe', 'minicpm5')\n"
                          "ap.add_argument('--draft')\nap.add_argument('--mtp')\n")
        return binary

    def cli(self, *args, rc=1):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main.main(list(args)), rc, err.getvalue())
        return out.getvalue() + err.getvalue()

    def assert_blocked(self):
        self.install.assert_not_called()
        self.download.assert_not_called()
        self.start.assert_not_called()
        self.serve.assert_not_called()

    def test_clean_old_pin_rejected_before_install_or_pull(self):
        with mock.patch.dict(catalog.B70_RUNTIME_RELEASE, V16):
            for command, args in (("pull", []), ("run", ["-y"]), ("serve", ["-y"])):
                for model in (*MLA, "lfm2-vl-1.6b", DS1214):
                    with self.subTest(command=command, model=model):
                        error = self.cli(command, model, *args)
                        self.assertIn(V16["tag"], error)
                        self.assertIn(catalog.resolve_model(model).architecture, error)
                        self.assertIn("rebuild Arcane", error)
                if command != "pull":
                    self.assertIn("--mtp without --draft", self.cli(command, ORNITH, "-y", "--mtp", "3"))
            self.assert_blocked()

    def test_clean_current_pin_checked_again_after_install(self):
        fresh = self.root / "fresh"
        self.install.return_value = fresh
        self.bundle(OLD, fresh)
        self.assertIn("deepseek2", self.cli("pull", MLA[0]))
        self.install.assert_called_once_with(catalog.B70_RUNTIME_RELEASE)
        self.download.assert_not_called()
        self.bundle(NEW, fresh)
        self.cli("pull", MLA[0], rc=0)
        self.download.assert_called_once()
        self.cli("serve", ORNITH, "-y", "--mtp", "3", rc=0)
        self.serve.assert_called_once()
        self.assertEqual(self.download.call_count, 2)

    def test_unknown_archive_even_with_same_tag_is_not_a_verified_pin(self):
        with mock.patch.dict(catalog.B70_RUNTIME_RELEASE, asset_sha256="0" * 64):
            self.assertIn("no verified", self.cli("pull", MLA[1]))
        self.assert_blocked()

    def test_stale_installed_worker_wins_over_newer_catalog(self):
        binary = self.bundle(OLD)
        for model in (*MLA, DS1214, "lfm2-vl-1.6b"):
            for command, args in (("pull", []), ("run", ["-y"]), ("serve", ["-y"])):
                with self.subTest(command=command, model=model):
                    error = self.cli(command, model, *args)
                    self.assertIn(str(binary), error)
                    self.assertIn("b70 update", error)
        for command in ("run", "serve"):
            error = self.cli(command, ORNITH, "-y", "--mtp", "3")
            self.assertRegex(error, "qwen35moe.*--mtp without --draft.*--mtp 0")
        self.assert_blocked()

    def test_direct_local_gguf_checks_pin_worker_and_matching_server(self):
        for arch in ("deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5"):
            with self.subTest(arch=arch):
                path = _make_synthetic_gguf(self.root / "renamed.gguf", arch, "test")
                entry = catalog.resolve_model(str(path))
                opts = planner.LaunchOptions()
                with mock.patch.object(planner, "find_installed_universal_engine", return_value=None):
                    entry.release = V16
                    for flags in (opts, planner.LaunchOptions(strict_params=True)):
                        with self.assertRaisesRegex(ValueError, f"v1.6-universal.*{arch}"):
                            planner.build_launch_plan(entry, flags, free_cards=[0])
                self.bundle(OLD)
                with self.assertRaisesRegex(ValueError, f"engine.*{arch}"):
                    planner.build_launch_plan(entry, opts, free_cards=[0])
                for command in ("run", "serve"):
                    self.assertIn(arch, self.cli(command, str(path)))
                binary = self.bundle(NEW)
                plan = planner.build_launch_plan(entry, opts, free_cards=[0])
                self.assertIn(str(binary), plan.command)
        self.assert_blocked()

    def test_external_draft_and_base_qwen_do_not_need_embedded_support(self):
        self.bundle(OLD)
        path = _write_qwen35_gguf(self.root / "ornith.gguf", "qwen35moe", nextn=1)
        draft = self.root / "draft.gguf"
        draft.touch()
        entry = catalog.resolve_model(str(path))
        with self.assertRaisesRegex(ValueError, "qwen35moe.*embedded-nextn"):
            planner.build_launch_plan(entry, planner.LaunchOptions(mtp=3), free_cards=[0])
        with mock.patch.object(planner, "find_installed_universal_engine", return_value=None):
            entry.release = V16
            with self.assertRaisesRegex(ValueError, "v1.6-universal.*embedded-nextn"):
                planner.build_launch_plan(entry, planner.LaunchOptions(mtp=3), free_cards=[0])
        for arch in ("qwen35", "qwen35moe"):
            entry = catalog.resolve_model(str(_write_qwen35_gguf(
                path, arch, nextn=1, experts=0 if arch == "qwen35" else 256)))
            for opts in (planner.LaunchOptions(), planner.LaunchOptions(mtp=0),
                         planner.LaunchOptions(mtp=2, draft=str(draft))):
                plan = planner.build_launch_plan(entry, opts, free_cards=[0])
                if opts.mtp is None:
                    self.assertNotIn("--mtp", plan.command)
                else:
                    self.assertEqual(plan.command[plan.command.index("--mtp") + 1], str(opts.mtp))
        self.assert_blocked()

    def test_old_pin_can_still_pull_base_qwen_and_no_engine_skips_checks(self):
        self.install.return_value = self.root / "v16"
        self.bundle(OLD, self.install.return_value)
        with mock.patch.dict(catalog.B70_RUNTIME_RELEASE, V16):
            for model in ("qwen3.5-4b", ORNITH):
                self.cli("pull", model, rc=0)
            self.cli("pull", MLA[0], "--no-engine", rc=0)
        self.assertEqual(self.install.call_count, 2)
        self.assertEqual(self.download.call_count, 3)

    def test_explicit_source_worker_overrides_cache_and_is_used_for_launch(self):
        self.bundle(OLD)
        binary = self.bundle(NEW, self.root / "source tree/arcane", "build")
        self.cli("pull", MLA[0], "--engine", str(binary), rc=0)
        self.assertIn("planned", self.cli("run", MLA[1], "--engine", str(binary), "-y"))
        plan = self.start.call_args.args[0]
        self.assertEqual(plan.command[plan.command.index("--engine-bin") + 1], str(binary))
        self.assertIn(str(binary.parent.parent / "serve/universal_server.py"), plan.command)
        self.assertEqual(self.download.call_count, 2)
        self.assertEqual(downloader.find_installed_universal_engine(), self.cache)
        self.install.assert_not_called()

    def test_path_wrapper_uses_bounded_help_and_exact_architecture_names(self):
        binary = self.bundle(b"#!/bin/sh\n", self.root / "path")
        os.environ["PATH"] = str(binary.parent)
        with mock.patch.object(subprocess, "run") as probe:
            probe.return_value.stdout = b"Architectures: lfm2moe\nUsage: no lfm2"
            self.assertIn("does not advertise lfm2", self.cli("pull", "lfm2-vl-1.6b"))
            self.assertEqual(probe.call_args.args[0], [str(binary), "--help"])
            self.assertLessEqual(probe.call_args.kwargs["timeout"], 5)
            probe.side_effect = subprocess.TimeoutExpired("b70_engine", 5)
            self.assertIn("Cannot verify", self.cli("pull", MLA[0]))
            self.assert_blocked()
            probe.side_effect = None
            probe.return_value.stdout = b"Architectures: qwen35,\n deepseek2\nUsage: --mtp"
            self.cli("pull", MLA[0], rc=0)
            self.download.assert_called_once()


if __name__ == "__main__":
    unittest.main()
