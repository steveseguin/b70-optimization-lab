#!/usr/bin/env python3
"""Wave-15S b70 CLI usability: --draft, safetensors checkpoint dirs, Inkling-2 --vision, native Gemma-4 26B-A4B."""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CLI_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CLI_ROOT))

from b70_cli import catalog, daemon, main, planner  # noqa: E402
from test_b70 import _free_b70_report, _make_synthetic_gguf  # noqa: E402

FULL_SERVER = 'ap.add_argument("--draft")\nap.add_argument("--vision")\nap.add_argument("--mode")\n'


def arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


class _Bundle(unittest.TestCase):
    """A fake installed Arcane bundle whose universal_server.py declares --draft and --vision."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.eng = self.root / "home" / "engines" / "arcane-v1.6-universal"
        for sub in ("bin", "serve", "scripts"):
            (self.eng / sub).mkdir(parents=True)
        (self.eng / "bin" / "b70_engine").write_bytes(b"fake")
        self.server = self.eng / "serve" / "universal_server.py"
        self.server.write_text(FULL_SERVER, encoding="utf-8")
        (self.eng / "manifest.json").write_text(json.dumps({"inkling_native_serve": True}), encoding="utf-8")
        self.models = self.root / "models"
        self.models.mkdir()
        for name, patcher in (
            ("env", mock.patch.dict(os.environ, {"B70_HOME": str(self.root / "home"), "B70_ENGINE_DIR": str(self.eng)})),
            ("uni", mock.patch.object(planner, "find_installed_universal_engine", return_value=self.eng)),
            ("ink", mock.patch.object(planner, "find_installed_inkling2_engine", return_value=self.eng)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def gguf(self, name: str, arch: str, **kw) -> Path:
        return _make_synthetic_gguf(self.models / name, arch, name, **kw)

    def entry(self, arch: str, name: str = "model.gguf", engine: str = "b70-universal", **kw) -> catalog.ModelEntry:
        path = self.gguf(name, arch)
        return catalog.ModelEntry(id=Path(name).stem.lower(), name=name, tier=1, engine=engine,
                                  architecture=arch, local_path=str(path), **kw)


class DraftTests(_Bundle):
    def test_gemma4_and_qwen35_forward_external_mtp_drafter(self):
        for arch, drafter in (("gemma4", "mtp-gemma-4-26B-A4B-Q4_0.gguf"), ("qwen35", "mtp-Qwen3.8-27B-Q4_0.gguf")):
            with self.subTest(arch=arch):
                entry = self.entry(arch, name=f"{arch}.gguf")
                draft = self.gguf(drafter, arch)
                plan = planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(draft)), free_cards=[2])
                self.assertEqual(plan.backend, "b70-universal")
                self.assertEqual(arg(plan.command, "--draft"), str(draft.resolve()))
                self.assertNotIn("--slots", plan.command)
                self.assertNotIn("--mtp", plan.command)
                self.assertIn(f"draft={drafter}", plan.topology_label)
                depth = planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(draft), mtp=3), free_cards=[2])
                self.assertEqual(arg(depth.command, "--mtp"), "3")
                with self.assertRaisesRegex(ValueError, "--mtp 5 with --draft"):
                    planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(draft), mtp=5), free_cards=[2])

    def test_plain_plans_are_unchanged_without_draft(self):
        entry = self.entry("gemma4")
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])
        self.assertNotIn("--draft", plan.command)
        self.assertNotIn("draft=", plan.topology_label)

    def test_draft_rejections_fail_before_engine_lookup(self):
        draft = self.gguf("mtp-drafter.gguf", "gemma4")
        notes = self.models / "drafter.txt"
        notes.write_text("x", encoding="utf-8")
        cases = [
            (self.entry("qwen4exp", "qwen4.gguf"), planner.LaunchOptions(draft=str(draft)), ValueError, "Qwen4 uses --mtp"),
            (self.entry("llama", "llama.gguf"), planner.LaunchOptions(draft=str(draft)), ValueError, "arch='llama'"),
            (self.entry("gemma4", "g.gguf"), planner.LaunchOptions(draft=str(draft), use_drafter=False),
             ValueError, "--no-drafter"),
            (self.entry("gemma4", "g2.gguf"), planner.LaunchOptions(draft=str(self.models / "absent.gguf")),
             FileNotFoundError, "--draft"),
            (self.entry("gemma4", "g3.gguf"), planner.LaunchOptions(draft=str(notes)), ValueError, r"\.gguf"),
            (self.entry("gemma4", "g4.gguf"), planner.LaunchOptions(draft=""), ValueError, "--draft"),
        ]
        for entry, opts, error, msg in cases:
            with self.subTest(arch=entry.architecture, draft=opts.draft), \
                    mock.patch.object(planner, "find_installed_universal_engine") as find:
                with self.assertRaisesRegex(error, msg):
                    planner.build_launch_plan(entry, opts, free_cards=[0])
                find.assert_not_called()

    def test_draft_needs_one_slot_and_a_capable_bundle(self):
        entry = self.entry("gemma4")
        draft = self.gguf("mtp-g.gguf", "gemma4")
        with self.assertRaisesRegex(ValueError, "--slots 1"):
            planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(draft), profile="concurrent"),
                                      free_cards=[0])
        ok = planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(draft), profile="concurrent", slots=1),
                                       free_cards=[0])
        self.assertEqual(arg(ok.command, "--draft"), str(draft.resolve()))
        self.server.write_text('ap.add_argument("--mode")\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not support --draft"):
            planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(draft)), free_cards=[0])

    def test_llama_server_rejects_draft_instead_of_dropping_it(self):
        entry = self.entry("lfm2", "lfm2.gguf", engine="llama-server")
        draft = self.gguf("d.gguf", "lfm2")
        with mock.patch.object(planner, "find_llama_server", return_value="/usr/bin/llama-server"):
            with self.assertRaisesRegex(ValueError, "--draft requires a native Arcane backend"):
                planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(draft)), free_cards=[0])

    def test_inkling_explicit_draft_overrides_sidecar(self):
        sidecar = self.gguf("dflash2-Inkling-2-Mini-Q8_0.gguf", "inkling2_draft")
        explicit = self.root / "elsewhere"
        explicit.mkdir()
        custom = _make_synthetic_gguf(explicit / "dflash2-custom.gguf", "inkling2_draft", "custom")
        entry = self.entry("inkling2", "Inkling-2-Mini.gguf", engine="inkling2", drafter_path=str(sidecar))
        default = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])
        self.assertEqual(arg(default.command, "--draft"), str(sidecar.resolve()))
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(custom), gpus=2), free_cards=[0, 1])
        self.assertEqual(arg(plan.command, "--draft"), str(custom.resolve()))
        self.assertEqual(arg(plan.command, "--spec"), "7")
        self.assertEqual(plan.command.count("--draft"), 1)
        self.assertIn(custom.name, plan.fidelity_badge)
        one_slot = planner.build_launch_plan(
            entry, planner.LaunchOptions(draft=str(custom), profile="concurrent", slots=1), free_cards=[0])
        self.assertEqual(arg(one_slot.command, "--draft"), str(custom.resolve()))
        with self.assertRaisesRegex(ValueError, "wide decoding"):
            planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(custom), profile="concurrent"),
                                      free_cards=[0])

    def test_inkling_run_rejects_nonzero_mtp_instead_of_discarding_it(self):
        draft = self.gguf("dflash2-Inkling-2-Mini-Q8_0.gguf", "inkling2_draft")
        entry = self.entry("inkling2", "Inkling-2-Mini.gguf", engine="inkling2")
        parser = main.build_parser()
        for extra in ([], ["--draft", str(draft)]):
            with self.subTest(extra=extra), mock.patch.object(main, "_ensure_model_present", return_value=entry), \
                 mock.patch.object(main, "start_worker") as start, \
                 mock.patch.object(main, "_stream_chat", return_value=("", {"ttft_ms": 1, "total_s": 1, "chunks": 1})), \
                 mock.patch.object(main, "build_launch_plan", side_effect=lambda e, o: planner.build_launch_plan(
                     e, o, free_cards=[0])), \
                 mock.patch.object(planner, "install_inkling2_release") as install:
                args = parser.parse_args(["run", entry.id, "--port", "9999", "--mtp", "3", "--prompt", "hello", *extra])
                with self.assertRaisesRegex(ValueError, "Inkling-2 does not support --mtp"):
                    main.cmd_run(args)
                start.assert_not_called()
                install.assert_not_called()
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(draft), mtp=0), free_cards=[0])
        self.assertEqual(arg(plan.command, "--draft"), str(draft))
        self.assertEqual(arg(plan.command, "--spec"), "7")
        self.assertNotIn("--mtp", plan.command)

    def test_cli_run_serve_switch_and_daemon_forward_draft(self):
        draft = self.gguf("mtp-Qwen3.8-27B-Q4_0.gguf", "qwen35")
        entry = self.entry("qwen35", "qwen38.gguf")
        rel = os.path.relpath(draft)
        parser = main.build_parser()
        for command in ("run", "serve", "switch", "load"):
            with self.subTest(command=command):
                args = parser.parse_args([command, entry.id, "--draft", rel])
                self.assertEqual(args.draft, rel)
        self.assertEqual(main._opts_from_args(parser.parse_args(["run", entry.id, "--draft", rel])).draft,
                         str(draft.resolve()))
        self.assertIsNone(main._opts_from_args(parser.parse_args(["run", entry.id])).draft)

        with mock.patch.object(main, "_ensure_model_present", return_value=entry):
            with mock.patch.object(main, "run_daemon", return_value=0) as foreground:
                self.assertEqual(main.main(["serve", entry.id, "--port", "8001", "--draft", rel]), 0)
                self.assertEqual(foreground.call_args.kwargs["initial_load"]["draft"], str(draft.resolve()))
            status = {"active": dict(model=entry.id, backend="b70-universal", topology="1", fidelity_badge="x")}
            with (
                mock.patch.object(main, "get_b70_home", return_value=self.root),
                mock.patch.object(main, "_http_json", return_value=status),
                mock.patch.object(main.subprocess, "Popen") as spawn,
            ):
                spawn.return_value.poll.return_value = None
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main.main(["serve", entry.id, "--port", "8001", "--draft", rel, "--daemon"]), 0)
                cmd = spawn.call_args.args[0]
                self.assertEqual(arg(cmd, "--draft"), str(draft.resolve()))
        with mock.patch.object(main, "_http_json", return_value={}) as post, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["switch", entry.id, "--port", "8001", "--draft", rel]), 0)
            self.assertEqual(post.call_args.kwargs["payload"]["draft"], str(draft.resolve()))
            self.assertEqual(main.main(["switch", entry.id, "--port", "8001"]), 0)
            self.assertIsNone(post.call_args.kwargs["payload"]["draft"])
        with contextlib.redirect_stderr(io.StringIO()) as err, \
                mock.patch.object(main, "run_daemon") as foreground:
            self.assertNotEqual(main.main(["serve", "--port", "8001", "--draft", rel]), 0)
            foreground.assert_not_called()
        self.assertIn("--draft requires an initial model", err.getvalue())

        ctrl = daemon.DaemonController(host="127.0.0.1", port=8001)
        with (
            mock.patch.object(daemon, "resolve_model", return_value=entry),
            mock.patch.object(daemon, "run_doctor") as doctor,
            mock.patch.object(daemon, "start_worker") as start,
            mock.patch.object(ctrl, "status", return_value={}),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            doctor.return_value = _free_b70_report([0])
            ctrl.load_model({"model": entry.id, "draft": rel, "mtp": 2})
            cmd = start.call_args.args[0].command
            self.assertEqual(arg(cmd, "--draft"), str(draft.resolve()))
            self.assertEqual(arg(cmd, "--mtp"), "2")
            with self.assertRaisesRegex(ValueError, "MTP requires a qwen4exp"):
                ctrl.load_model({"model": entry.id, "mtp": 2})
            with self.assertRaises(FileNotFoundError):
                ctrl.load_model({"model": entry.id, "draft": str(self.models / "missing.gguf")})


class SafetensorsDirTests(_Bundle):
    def checkpoint(self, name="Qwen4-35B-A3B-XeBit4", config=None, shards=2) -> Path:
        d = self.models / name
        d.mkdir()
        cfg = config if config is not None else {"model_type": "qwen4_moe",
                                                 "text_config": {"model_type": "qwen4_moe_text"}}
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        for i in range(shards):
            (d / f"model-{i + 1:05d}.safetensors").write_bytes(b"\0" * 8)
        return d

    def test_xebit4_directory_resolves_and_plans_natively(self):
        d = self.checkpoint()
        entry = catalog.resolve_model(str(d))
        self.assertEqual((entry.engine, entry.architecture, entry.tier), ("b70-universal", "qwen4exp", 1))
        self.assertEqual(entry.local_path, str(d.resolve()))
        self.assertEqual(entry.id, "qwen4-35b-a3b-xebit4")
        self.assertEqual(entry.size_bytes, 16)
        self.assertEqual(planner._select_adapter(entry).name, "b70-universal")
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[1])
        self.assertEqual(arg(plan.command, "--model"), str(d.resolve()))
        self.assertEqual(arg(plan.command, "--tokhelper"), "native")
        self.assertEqual(plan.model_path, str(d.resolve()))

    def test_model_type_identity_mirrors_the_engine(self):
        for cfg, expected in (({"model_type": "qwen4exp"}, "qwen4exp"),
                              ({"text_config": {"model_type": "qwen4_moe_text"}}, "qwen4exp"),
                              ({"model_type": "qwen4_moe", "text_config": {"model_type": "llama"}}, "llama"),
                              ({"model_type": "gemma4"}, "gemma4"), ({}, "unknown")):
            with self.subTest(cfg=cfg):
                d = self.checkpoint(name=f"ck-{abs(hash(json.dumps(cfg)))}", config=cfg, shards=1)
                self.assertEqual(catalog.safetensors_dir_arch(d), expected)
                if expected != "qwen4exp":
                    with self.assertRaisesRegex(ValueError, "Qwen4"):
                        catalog.resolve_model(str(d))

    def test_directories_without_a_checkpoint_are_not_models(self):
        empty = self.models / "notes"
        empty.mkdir()
        (empty / "config.json").write_text("{}", encoding="utf-8")
        self.assertFalse(planner.is_safetensors_model_dir(empty))
        with self.assertRaises(KeyError):
            catalog.resolve_model(str(empty))
        entry = catalog.ModelEntry(id="x", name="x", tier=1, engine="b70-universal", architecture="qwen4exp",
                                   local_path=str(empty))
        with self.assertRaisesRegex(FileNotFoundError, "not installed locally"):
            planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])

    def test_serve_passes_directory_path_to_the_daemon(self):
        d = self.checkpoint()
        self.assertTrue(main._is_local_model_path(str(d)))
        self.assertFalse(main._is_local_model_path("qwen4-35b-a3b"))
        with mock.patch.object(main, "run_daemon", return_value=0) as foreground:
            self.assertEqual(main.main(["serve", str(d), "--port", "8001"]), 0)
        self.assertEqual(foreground.call_args.kwargs["initial_load"]["model"], str(d.resolve()))


class InklingVisionTests(_Bundle):
    def setUp(self):
        super().setUp()
        self.mmproj = self.gguf("mmproj-BF16.gguf", "clip")
        self.ink = self.entry("inkling2", "Inkling-2-Mini.gguf", engine="inkling2", vision_path=str(self.mmproj))

    def test_vision_is_forwarded_on_single_and_tp(self):
        for gpus, cards in ((1, [3]), (2, [4, 5]), (4, [0, 1, 2, 3])):
            with self.subTest(gpus=gpus):
                plan = planner.build_launch_plan(
                    self.ink, planner.LaunchOptions(use_vision=True, use_drafter=False, gpus=gpus), free_cards=cards)
                self.assertEqual(plan.backend, "inkling2")
                self.assertEqual(arg(plan.command, "--vision"), str(self.mmproj.resolve()))
                self.assertFalse(plan.quality_warning and "vision" in plan.quality_warning)
        plain = planner.build_launch_plan(self.ink, planner.LaunchOptions(), free_cards=[0])
        self.assertNotIn("--vision", plain.command)

    def test_missing_projector_is_a_clear_error(self):
        for vision_path in (None, str(self.models / "gone-mmproj.gguf")):
            with self.subTest(vision_path=vision_path):
                entry = dataclasses.replace(self.ink, vision_path=vision_path)
                with self.assertRaisesRegex(FileNotFoundError, "vision projector"):
                    planner.build_launch_plan(entry, planner.LaunchOptions(use_vision=True), free_cards=[0])

    def test_wide_worker_and_old_bundles_stay_text_only_with_a_warning(self):
        wide = planner.build_launch_plan(
            self.ink, planner.LaunchOptions(use_vision=True, profile="concurrent", concurrency=8), free_cards=[0])
        self.assertNotIn("--vision", wide.command)
        self.assertIn("wide worker has no image command", wide.quality_warning)
        one_slot = planner.build_launch_plan(
            self.ink, planner.LaunchOptions(use_vision=True, profile="concurrent", slots=1), free_cards=[0])
        self.assertEqual(arg(one_slot.command, "--vision"), str(self.mmproj.resolve()))
        self.server.write_text('ap.add_argument("--draft")\n', encoding="utf-8")
        old = planner.build_launch_plan(self.ink, planner.LaunchOptions(use_vision=True), free_cards=[0])
        self.assertNotIn("--vision", old.command)
        self.assertIn("predates --vision", old.quality_warning)


class GemmaNativeCatalogTests(_Bundle):
    def test_catalog_entry_routes_to_native_arcane(self):
        g = next(e for e in catalog.built_in_catalog() if e.id == "gemma-4-26b-a4b")
        self.assertEqual((g.tier, g.engine, g.architecture), (1, "b70-universal", "gemma4"))
        self.assertIs(g.release, catalog.B70_RUNTIME_RELEASE)
        self.assertNotIn("llama-server", g.summary)
        self.assertEqual(planner._select_adapter(g).name, "b70-universal")
        self.assertIn("B70-Native", catalog.entry_to_dict(g)["tier_label"])

    def test_installed_26b_a4b_plans_native_with_mtp_drafter(self):
        self.gguf("gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf", "gemma4", expert_count=128)
        generic_gemma_moe = self.gguf("other-gemma4-moe.gguf", "gemma4", expert_count=128)
        unsupported_moe = self.gguf("other-mixtral-moe.gguf", "mixtral", expert_count=8)
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.models]):
            entry = catalog.resolve_model("gemma4-26b-a4b-q8-b70")
            self.assertEqual(entry.id, "gemma-4-26b-a4b")
            self.assertEqual(entry.engine, "b70-universal")
            self.assertTrue(entry.local_path.endswith("gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf"))
            self.assertEqual(catalog.resolve_model(str(generic_gemma_moe)).engine, "b70-universal")
            # Unsupported local MoE GGUF architectures keep the conservative llama-server fallback.
            self.assertEqual(catalog.resolve_model(str(unsupported_moe)).engine, "llama-server")
        drafter = self.gguf("mtp-gemma-4-26B-A4B-Q4_0.gguf", "gemma4")
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(draft=str(drafter)), free_cards=[5])
        self.assertEqual(plan.backend, "b70-universal")
        self.assertEqual(arg(plan.command, "--model"), entry.local_path)
        self.assertEqual(arg(plan.command, "--kv"), "f16")
        self.assertEqual(arg(plan.command, "--card"), "5")
        self.assertEqual(arg(plan.command, "--draft"), str(drafter.resolve()))
        self.assertNotIn("-ctk", plan.command)


if __name__ == "__main__":
    unittest.main(verbosity=2)
