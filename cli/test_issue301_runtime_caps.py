"""Issues #301 and #487: validate and use the selected worker before any transfers."""
import contextlib
import io
import os
import shlex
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
       b"                 inkling2, inkling2_loop, lfm2, lfm2moe, deepseek41\nUsage: --mtp --draft\n"
       b"Supported GGUF architectures: llama, minicpm5, lfm2.\0embedded-nextn\0")
MLA = ("glm-4.7-flash-ud-q4-k-xl", "deepseek-coder-v2-lite-q4-k-m")
ORNITH = "ornith-1.5-35b-a3b-q4-k-m"
DS1214 = "deepseek-v4.1-flash-1214"
INK = "inkling-2-mini"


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
        self.ink_install = mock.Mock(side_effect=AssertionError("unexpected managed Inkling install"))
        for module in (main, downloader, planner):
            stack.enter_context(mock.patch.object(module, "install_inkling2_release", self.ink_install))
        self.download = stack.enter_context(mock.patch.object(downloader, "download_file", side_effect=self.transfer))
        self.start = stack.enter_context(mock.patch.object(main, "start_worker", side_effect=RuntimeError("planned")))
        self.serve = stack.enter_context(mock.patch.object(main, "run_daemon", return_value=0))
        stack.enter_context(mock.patch.object(planner, "detect_intel_gpus",
                                              return_value=[mock.Mock(index=0, busy=False, is_b70=True)]))

    @staticmethod
    def transfer(url, dest, **kwargs):
        if "Ornith" in dest.name:
            _write_qwen35_gguf(dest, "qwen35moe", nextn=1)
        elif "Inkling" in dest.name:
            _make_synthetic_gguf(dest, "inkling2_loop", INK)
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
        self.ink_install.assert_not_called()
        self.download.assert_not_called()
        self.start.assert_not_called()
        self.serve.assert_not_called()

    def ink_model(self):
        return _make_synthetic_gguf(self.root / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2_loop", INK)

    def ink_bundle(self, root, folder="bin", image=NEW):
        worker = self.bundle(image, root, folder)
        if folder == "bin":
            (root / "manifest.json").write_text('{"inkling_native_serve": true}')
        else:
            (root / "serve/universal_server.py").write_text(
                "INKLING2_ARCHS = ('inkling2', 'inkling2_loop')\n"
                "ap.add_argument('--draft')\nap.add_argument('--strict-params')\n")
        return worker

    def assert_ink_command(self, command, worker):
        self.assertEqual(command[command.index("--engine-bin") + 1], str(worker))
        self.assertEqual(command[1], str(worker.parent.parent / "serve/universal_server.py"))

    def test_inkling_plan_explicit_source_beats_managed_cache_and_restores_default(self):
        self.ink_model()
        cached = self.ink_bundle(self.cache)
        source = self.ink_bundle(self.root / "source tree", "build")
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.root]):
            preview = self.cli("plan", INK, "--engine", str(source), rc=0)
            self.assert_ink_command(shlex.split(preview.splitlines()[-1]), source)
            self.assertNotIn(str(self.cache), preview)
            self.assertNotIn("B70_UNIVERSAL_ENGINE_BIN", os.environ)
            default = self.cli("plan", INK, rc=0)
            self.assert_ink_command(shlex.split(default.splitlines()[-1]), cached)
        self.assert_blocked()

    def test_inkling_cold_cache_skips_managed_lookup_for_plan_flags_pull_run_and_serve(self):
        source = self.ink_bundle(self.root / "source", "build")
        flags = ("--engine", str(source))

        def serve(initial_load, **kwargs):
            self.assertEqual(initial_load["model"], INK)
            self.assertEqual(downloader.explicit_inkling2_worker(), source)
            return 0

        self.serve.side_effect = serve
        with mock.patch.object(planner, "find_installed_inkling2_engine", return_value=None) as plan_find, \
             mock.patch.object(downloader, "find_installed_inkling2_engine", return_value=None) as pull_find:
            with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.root]):
                self.ink_model()
                for extra in ((), ("--strict-params",)):
                    preview = self.cli("plan", INK, *flags, *extra, rc=0)
                    self.assert_ink_command(shlex.split(preview.splitlines()[-1]), source)
            self.cli("pull", INK, *flags, "--no-drafter", rc=0)
            self.assertIn("planned", self.cli("run", INK, *flags, "-y", "--no-drafter"))
            self.assert_ink_command(self.start.call_args.args[0].command, source)
            self.cli("serve", INK, *flags, "-y", "--no-drafter", rc=0)
            self.serve.assert_called_once()
            self.assertEqual(self.download.call_count, 3)
            plan_find.assert_not_called()
            pull_find.assert_not_called()
        self.ink_install.assert_not_called()
        self.install.assert_not_called()

    def test_inkling_env_uses_exact_worker_even_with_sibling_and_cli_takes_precedence(self):
        model = self.ink_model()
        sibling = self.ink_bundle(self.root / "custom")
        worker = sibling.with_name("arcane")
        worker.write_bytes(NEW)
        worker.chmod(0o755)
        pe_worker = self.ink_bundle(self.root / "win", "bin", image=b"MZ" + NEW[4:])
        preview_pe = self.cli("plan", str(model), "--engine", str(pe_worker), rc=0)
        self.assert_ink_command(shlex.split(preview_pe.splitlines()[-1]), pe_worker)
        override = os.path.relpath(worker)
        os.environ["B70_UNIVERSAL_ENGINE_BIN"] = override
        self.assertIn("planned", self.cli("run", str(model)))
        self.assert_ink_command(self.start.call_args.args[0].command, worker)
        preview = self.cli("plan", str(model), "--engine", str(sibling), rc=0)
        self.assert_ink_command(shlex.split(preview.splitlines()[-1]), sibling)
        self.assertEqual(os.environ["B70_UNIVERSAL_ENGINE_BIN"], override)
        self.ink_install.assert_not_called()
        self.download.assert_not_called()

    def test_inkling_bad_overrides_never_fall_back_download_or_spawn(self):
        self.ink_bundle(self.cache)
        model = str(self.ink_model())
        missing = self.root / "absent"
        no_launcher = self.ink_bundle(self.root / "incomplete")
        (no_launcher.parent.parent / "serve/universal_server.py").unlink()
        legacy = self.bundle(OLD, self.root / "legacy")
        (legacy.parent.parent / "server.py").touch()
        refused = self.ink_bundle(self.root / "disabled", "build")
        (refused.parent.parent / "manifest.json").write_text('{"inkling_native_serve": false}')
        old_arch = self.ink_bundle(self.root / "old-arch", "build", image=OLD)
        cases = [(missing, "executable"), (no_launcher, "missing its Inkling-2 launcher"),
                 (legacy, "lacks native Inkling-2"), (refused, "lacks native Inkling-2"),
                 (old_arch, "lacks native Inkling-2 (inkling2")]
        if os.name != "nt":
            nonexec = self.ink_bundle(self.root / "nonexec")
            nonexec.chmod(0o644)
            cases.append((nonexec, "executable"))
        for worker, reason in cases:
            for cmd in (("plan", model), ("pull", INK), ("run", INK, "-y"),
                        ("serve", INK, "-y"), ("serve", model, "--daemon")):
                with self.subTest(worker=worker, cmd=cmd), mock.patch.object(subprocess, "Popen") as spawn:
                    error = self.cli(*cmd, "--engine", str(worker))
                    self.assertIn(str(worker), error)
                    self.assertIn(reason, error)
                    spawn.assert_not_called()
            with mock.patch.dict(os.environ, B70_UNIVERSAL_ENGINE_BIN=str(worker)):
                self.assertIn(reason, self.cli("pull", INK))
        self.assert_blocked()

    def test_inkling_cold_cache_without_override_still_installs(self):
        worker = self.ink_bundle(self.root / "installed")
        self.ink_install.side_effect = None
        self.ink_install.return_value = worker.parent.parent
        with mock.patch.object(planner, "find_installed_inkling2_engine", return_value=None):
            preview = self.cli("plan", str(self.ink_model()), rc=0)
        self.assert_ink_command(shlex.split(preview.splitlines()[-1]), worker)
        self.ink_install.assert_called_once()
        with mock.patch.object(downloader, "find_installed_inkling2_engine", return_value=None):
            self.cli("pull", INK, "--no-drafter", rc=0)
        self.assertEqual(self.ink_install.call_count, 2)
        self.download.assert_called_once()

    @unittest.skipIf(os.name == "nt", "POSIX worker names")
    def test_universal_arcane_fallback_in_bin_and_build(self):
        for folder in ("bin", "build"):
            with self.subTest(folder=folder):
                root = self.root / folder
                original = self.bundle(NEW, root, folder)
                worker = original.rename(original.with_name("arcane"))
                os.environ["B70_UNIVERSAL_ENGINE_DIR"] = str(root)
                self.assertEqual(downloader.universal_engine_binary(root), worker)
                self.assertEqual(downloader.find_installed_universal_engine(), root)
                downloader.require_runtime(catalog.resolve_model(MLA[0]), root)
                original.touch()
                self.assertEqual(downloader.universal_engine_binary(root), original)
        self.assert_blocked()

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
