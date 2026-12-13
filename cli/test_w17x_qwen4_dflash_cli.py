"""Wave-17X Qwen4 DFlash-2 discovery and launch plumbing, without GPUs or downloads."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from b70_cli import catalog, daemon, main, planner
from test_b70 import _make_synthetic_gguf


def checkpoint(path: Path, *, draft: bool = True) -> Path:
    path.mkdir(parents=True)
    config = {"model_type": "qwen4exp"}
    if draft:
        config.update(architectures=["DFlash2DraftModel"], hidden_size=2048, intermediate_size=6144,
                      num_hidden_layers=5, num_attention_heads=16, num_key_value_heads=2,
                      head_dim=128, vocab_size=248320, sliding_window=2048)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")
    return path.resolve()


def arg(command, flag):
    return command[command.index(flag) + 1]


class LocalModels(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.models = self.root / "models"
        self.blaze = checkpoint(self.models / "DBlaze-FT-Qwen4-35B-A3B")
        self.radix = checkpoint(self.models / "Qwen4-35B-A3B-Dflash2")
        self.xe = checkpoint(self.models / "Qwen4-35B-A3B-XeBit4", draft=False)
        self.gguf = _make_synthetic_gguf(self.models / "target.gguf", "qwen4exp", "Qwen4")


class CatalogTests(LocalModels):
    def test_config_requires_list_and_exact_class_name(self):
        self.assertTrue(catalog.is_dflash2_dir(str(self.blaze)))
        for path in (None, self.xe, self.gguf, self.root / "missing"):
            self.assertFalse(catalog.is_dflash2_dir(path))
        cfg = self.blaze / "config.json"
        cfg.unlink()
        self.assertFalse(catalog.is_dflash2_dir(self.blaze))
        for content in (b"\xff", b"{", b"[]", b'{"architectures":"DFlash2DraftModel"}',
                        b'{"architectures":["DFlash2DraftModelExtra"]}'):
            with self.subTest(content=content):
                cfg.write_bytes(content)
                self.assertFalse(catalog.is_dflash2_dir(self.blaze))

    def test_regular_weights_must_be_immediate_children(self):
        weights = self.blaze / "model.safetensors"
        weights.unlink()
        self.assertFalse(catalog.is_dflash2_dir(self.blaze))
        weights.mkdir()
        (weights / "model.safetensors").touch()
        self.assertFalse(catalog.is_dflash2_dir(self.blaze))
        (self.blaze / "part-1.safetensors").touch()
        self.assertTrue(catalog.is_dflash2_dir(self.blaze))

    def test_drafter_is_never_a_target_even_with_qwen4_model_type(self):
        with mock.patch.object(catalog, "safetensors_dir_arch") as arch, self.assertRaises(ValueError) as err:
            catalog.resolve_model(str(self.blaze))
        arch.assert_not_called()
        self.assertEqual(str(err.exception), f"{self.blaze} is a Qwen4 DFlash-2 drafter directory "
                         f"(DFlash2DraftModel), not a target model; pass it via --dflash {self.blaze} "
                         "alongside a Qwen4 target model.")

    def test_siblings_rank_by_format_then_name_and_ignore_unrelated_paths(self):
        other = checkpoint(self.models / "a-dflash")
        checkpoint(self.models / "unrelated")
        checkpoint(self.models / "hidden" / "DBlaze-0")
        checkpoint(self.root / "DBlaze-0")
        with mock.patch.object(catalog, "get_model_search_dirs", side_effect=AssertionError("global scan")):
            self.assertEqual(catalog.find_qwen4_dflash_dirs(self.xe), list(map(str, (self.blaze, other, self.radix))))
            self.assertEqual(catalog.find_qwen4_dflash_dirs(self.gguf, prefer_dblaze=False),
                             list(map(str, (other, self.radix, self.blaze))))
            self.assertEqual(catalog.resolve_model(str(self.xe)).drafter_path, str(self.blaze))
            self.assertEqual(catalog.resolve_model(str(self.gguf)).drafter_path, str(other))
            self.assertNotIn(str(self.blaze), catalog.find_qwen4_dflash_dirs(self.blaze))
            for path in (None, self.gguf.with_suffix(".missing"), self.xe / "config.json"):
                self.assertEqual(catalog.find_qwen4_dflash_dirs(path), [])

    def test_incompatible_siblings_are_not_auto_selected(self):
        for name, metadata in (
            ("a-dflash-width", {"hidden_size": 5120}),
            ("a-dflash-layers", {"num_hidden_layers": 6}),
            ("a-dflash-heads", {"num_attention_heads": 16.0}),
            ("a-dflash-arch", {"architectures": ["Other", "DFlash2DraftModel"]}),
        ):
            path = checkpoint(self.models / name)
            cfg = path / "config.json"
            cfg.write_text(json.dumps(json.loads(cfg.read_text()) | metadata), encoding="utf-8")
            self.assertTrue(catalog.is_dflash2_dir(path))
        self.assertEqual(catalog.find_qwen4_dflash_dirs(self.gguf, prefer_dblaze=False),
                         list(map(str, (self.radix, self.blaze))))
        self.assertEqual(catalog.resolve_model(str(self.gguf)).drafter_path, str(self.radix))

    def test_quant_folders_and_qwen4_parent_allow_one_extra_level(self):
        for name in ("UD-Q4_K_XL", "ud_iq", "Q8_0", "IQ3_S", "BF16", "fp16", "FP32", "ordinary"):
            with self.subTest(name=name):
                quant = self.models / name
                quant.mkdir()
                target = _make_synthetic_gguf(quant / "part.gguf", "qwen4exp", "Qwen4")
                nearby = checkpoint(quant / "DBlaze-local")
                self.assertEqual(catalog.resolve_model(str(target)).drafter_path,
                                 str(nearby if name == "ordinary" else self.radix))
        q4 = self.root / "MyQwen4" / "shards"
        q4.mkdir(parents=True)
        companion = checkpoint(q4.parent / "DFlash")
        target = _make_synthetic_gguf(q4 / "part.gguf", "qwen4exp", "Qwen4")
        self.assertEqual(catalog.find_qwen4_dflash_dirs(target), [str(companion)])

    def test_resolved_directory_aliases_are_deduplicated(self):
        (self.models / "dflash-alias").symlink_to(self.radix, target_is_directory=True)
        # Non-Qwen4 DFlash2 dirs (e.g. Qwen3.8 hidden_size=5120) must never hijack Qwen4 auto-discovery
        q38 = self.models / "qwen38-27b-dflash2-fp8"
        q38.mkdir()
        (q38 / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"], "hidden_size": 5120}))
        (q38 / "model.safetensors").write_bytes(b"weights")
        q4_wrong_h = self.models / "other-dflash"
        q4_wrong_h.mkdir()
        (q4_wrong_h / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"], "hidden_size": 4096}))
        (q4_wrong_h / "model.safetensors").write_bytes(b"weights")
        self.assertEqual(catalog.find_qwen4_dflash_dirs(self.xe), [str(self.blaze), str(self.radix)])

    def test_quant_search_stops_at_the_enclosing_repository(self):
        quant = self.models / "Qwen4-GGUF" / "UD-Q4_K_XL"
        quant.mkdir(parents=True)
        target = _make_synthetic_gguf(quant / "part.gguf", "qwen4exp", "Qwen4")
        self.assertEqual(catalog.find_qwen4_dflash_dirs(target), [])
        self.assertIsNone(catalog.resolve_model(str(target)).drafter_path)

    def test_discovery_curated_and_local_gguf_and_sidecar_precedence(self):
        curated = next(e for e in catalog.built_in_catalog() if e.id == "qwen4-35b-a3b")
        curated.files = [catalog.ModelFileSpec(filename="curated.gguf", hf_repo="fixture")]
        (self.models / "curated.gguf").touch()
        _make_synthetic_gguf(self.models / "llama.gguf", "llama", "Llama")
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.models]), \
                mock.patch.object(catalog, "built_in_catalog", return_value=[curated]):
            entries = {e.id: e for e in catalog.discover_models()}
        self.assertEqual(entries[curated.id].drafter_path, str(self.radix))
        self.assertEqual(entries["target"].drafter_path, str(self.radix))
        self.assertIsNone(entries["llama"].drafter_path)
        sidecar = self.models / "dflash2.gguf"
        sidecar.touch()
        self.assertEqual(catalog.resolve_model(str(self.gguf)).drafter_path, str(sidecar))


class LaunchTests(LocalModels):
    def setUp(self):
        super().setUp()
        self.server = self.root / "serve" / "universal_server.py"
        self.server.parent.mkdir()
        self.server.write_text('ap.add_argument("--dflash")\nap.add_argument("--dflash-spec")\n'
                               'ap.add_argument("--mtp-weights")\nap.add_argument("--lookup")\n')
        self.stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": str(self.root)}))
        self.stack.enter_context(mock.patch.object(planner, "find_installed_universal_engine", return_value=self.root))
        self.stack.enter_context(mock.patch.object(planner, "build_sycl_env", return_value={}))
        self.stack.enter_context(mock.patch.object(planner, "detect_intel_gpus", return_value=[]))
        self.entry = catalog.resolve_model(str(self.gguf))
        self.flags = ["--dflash", os.path.relpath(self.blaze), "--dflash-spec", "4"]

    def plan(self, entry=None, **kwargs):
        return planner.build_launch_plan(entry or self.entry, planner.LaunchOptions(**kwargs), free_cards=[0])

    def test_normalize(self):
        self.assertIsNone(planner.normalize_dflash_dir(None))
        self.assertEqual(planner.normalize_dflash_dir(os.path.relpath(self.blaze)), str(self.blaze))
        for value in ("", "  ", True, 1, [], str(self.gguf), str(self.xe)):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "--dflash"):
                planner.normalize_dflash_dir(value)
        with self.assertRaisesRegex(FileNotFoundError, "--dflash"):
            planner.normalize_dflash_dir(str(self.root / "missing"))

    def test_automatic_and_explicit_selection(self):
        for target, expected in ((self.xe, self.blaze), (self.gguf, self.radix)):
            with self.subTest(target=target):
                plan = self.plan(catalog.resolve_model(str(target)), slots=8, dflash_spec=1)
                self.assertEqual(arg(plan.command, "--dflash"), str(expected))
                self.assertEqual(arg(plan.command, "--dflash-spec"), "1")
                self.assertNotIn("--mtp", plan.command)
                for label in (plan.fidelity_badge, plan.topology_label):
                    self.assertIn("dflash2", label)
                    self.assertIn(expected.name, label)
                    self.assertNotIn("mtp=", label)
        cmd = self.plan(dflash=str(self.blaze), mtp=0, lookup=0, dflash_spec=7).command
        self.assertEqual(arg(cmd, "--dflash"), str(self.blaze))
        self.assertEqual(arg(cmd, "--dflash-spec"), "7")
        self.assertNotIn("--mtp", cmd)
        self.assertNotIn("--dflash-spec", self.plan().command)

    def test_automatic_selection_yields_to_explicit_controls_and_wide_batches(self):
        for options in ({"mtp": 0}, {"mtp": 3}, {"mtp_adaptive": True}, {"mtp_weights": str(self.gguf)},
                        {"use_drafter": False}, {"slots": 9}, {"profile": "concurrent", "concurrency": 9}):
            with self.subTest(options=options):
                self.assertNotIn("--dflash", self.plan(**options).command)
        self.assertEqual(arg(self.plan(use_drafter=False).command, "--mtp"), "0")
        self.assertNotIn("--dflash", self.plan(replace(self.entry, drafter_path=str(self.gguf))).command)
        self.assertNotIn("--dflash", self.plan(replace(self.entry, architecture="llama")).command)

    def test_explicit_conflicts(self):
        for options, message in (({"draft": str(self.gguf)}, "--draft"), ({"lookup": 1}, "--lookup"),
                                 ({"use_drafter": False}, "--no-drafter"), ({"mtp": 1}, "--mtp"),
                                 ({"mtp_adaptive": True}, "--mtp-adaptive"), ({"mtp_weights": str(self.gguf)}, "--mtp-weights"),
                                 ({"slots": 9}, "--slots"), ({"profile": "concurrent"}, "--slots")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                self.plan(dflash=str(self.blaze), **options)
        with self.assertRaisesRegex(ValueError, "qwen4exp"):
            self.plan(replace(self.entry, architecture="llama"), dflash=str(self.blaze))
        with self.assertRaisesRegex(ValueError, "Qwen4 uses --mtp .*--dflash"):
            self.plan(draft=str(self.gguf))

    def test_depth_and_bundle_validation(self):
        for depth in (0, 8, -1, False, True, "3", 3.0):
            with self.subTest(depth=depth), self.assertRaisesRegex(ValueError, "--dflash-spec"):
                self.plan(dflash_spec=depth)
        with self.assertRaisesRegex(ValueError, "--dflash-spec requires --dflash"):
            self.plan(dflash_spec=4, mtp=0)
        self.server.write_text('ap.add_argument("--dflash")')
        with self.assertRaisesRegex(ValueError, "does not support --dflash-spec"):
            self.plan(dflash_spec=2)
        self.server.write_text('ap.add_argument("--dflash-spec")')
        self.assertNotIn("--dflash", self.plan().command)
        with self.assertRaisesRegex(ValueError, "does not support --dflash"):
            self.plan(dflash=str(self.blaze))

    def test_other_adapters_reject_both_options(self):
        for adapter, msg in ((planner.Inkling2Adapter(), "--draft <dflash2.gguf>"),
                             (planner.LlamaServerAdapter(), "llama-server")):
            for options in ({"dflash": str(self.blaze)}, {"dflash_spec": 1}):
                with self.subTest(adapter=adapter.name, options=options), self.assertRaisesRegex(ValueError, msg):
                    adapter.plan(self.entry, planner.LaunchOptions(**options), [0])

    def test_info_command_and_companion_size(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main.main(["info", str(self.gguf), "--json"]), 0)
        info = json.loads(output.getvalue())
        self.assertEqual(info["drafter"], {"kind": "DFlash-2", "source": "external", "path": str(self.radix)})
        self.assertIn("--dflash", info["launch_command"])
        self.assertNotIn("--draft", info["launch_command"])
        self.assertEqual(info["companions_gib"], len(b"weights") / 1024**3)
        fallback = replace(self.entry, drafter_path=str(self.xe))
        self.assertEqual(planner._info_drafter(fallback, fallback.engine, {}),
                         {"kind": "MTP", "source": "automatic", "path": None})

    def test_parser_and_plan_preview(self):
        parser = main.build_parser()
        for command in ("plan", "run", "serve", "switch", "load", "bench"):
            with self.subTest(command=command):
                args = parser.parse_args([command, str(self.gguf), *self.flags])
                opts = main._opts_from_args(args)
                self.assertEqual((opts.dflash, opts.dflash_spec), (str(self.blaze), 4))
        for depth in ("0", "8", "bad"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["run", "model", "--dflash-spec", depth])
        output = io.StringIO()
        with contextlib.redirect_stdout(output), mock.patch.object(main, "start_worker") as start:
            self.assertEqual(main.main(["plan", str(self.gguf), *self.flags]), 0)
            start.assert_not_called()
        self.assertIn("--dflash-spec 4", output.getvalue())
        self.assertIn(self.blaze.name, output.getvalue())

    def test_serve_foreground_and_detached(self):
        with mock.patch.object(main, "run_daemon", return_value=0) as run:
            for flags in (self.flags[:2], self.flags[2:]):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main.main(["serve", "--port", "8001", *flags]), 1)
                run.assert_not_called()
            argv = ["serve", str(self.xe), "--port", "8001", *self.flags]
            self.assertEqual(main.main(argv), 0)
            payload = run.call_args.kwargs["initial_load"]
            self.assertEqual((payload["dflash"], payload["dflash_spec"]), (str(self.blaze), 4))
        status = {"active": dict(model="Qwen4", backend="b70-universal", topology="1", fidelity_badge="x")}
        with mock.patch.object(main, "_http_json", return_value=status), \
                mock.patch.object(main.subprocess, "Popen") as spawn, contextlib.redirect_stdout(io.StringIO()):
            spawn.return_value.poll.return_value = None
            self.assertEqual(main.main([*argv, "--daemon"]), 0)
            cmd = spawn.call_args.args[0]
            self.assertEqual(arg(cmd, "--dflash"), str(self.blaze))
            self.assertEqual(arg(cmd, "--dflash-spec"), "4")

    def test_switch_payload_reaches_planner_and_worker_once(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        for flags, expected in ((self.flags, self.blaze), (self.flags[2:], self.radix)):
            with self.subTest(flags=flags), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(main, "_http_json", return_value={}) as post:
                self.assertEqual(main.main(["switch", str(self.gguf), "--port", "8001", *flags]), 0)
                payload = post.call_args.kwargs["payload"]
                self.assertEqual(payload["dflash"], str(self.blaze) if flags == self.flags else None)
                self.assertEqual(payload["dflash_spec"], 4)
                with mock.patch.object(daemon, "run_doctor", return_value=mock.Mock(free_b70_cards=[0])), \
                        mock.patch.object(daemon, "build_launch_plan", wraps=planner.build_launch_plan) as build, \
                        mock.patch.object(daemon, "start_worker") as start, \
                        mock.patch.object(ctrl, "status", return_value={}), contextlib.redirect_stderr(io.StringIO()):
                    ctrl.load_model(payload)
                    opts = build.call_args.args[1]
                    self.assertEqual((opts.dflash, opts.dflash_spec), (payload["dflash"], 4))
                    plan = start.call_args.args[0]
                    for flag, value in (("--dflash", str(expected)), ("--dflash-spec", "4")):
                        self.assertEqual(plan.command.count(flag), 1)
                        self.assertEqual(arg(plan.command, flag), value)
                    self.assertIn(expected.name, plan.topology_label)
                    ctrl.slots.clear()

    def test_invalid_switch_preserves_worker(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        handle = mock.Mock(alive=True, plan=self.plan())
        ctrl.slots["current"] = daemon.ManagedSlot("current", handle)
        with mock.patch.object(daemon, "run_doctor", return_value=mock.Mock(free_b70_cards=[])), \
                mock.patch.object(daemon, "stop_worker") as stop, mock.patch.object(daemon, "start_worker") as start:
            for bad in ({"dflash_spec": True}, {"dflash_spec": "4"}, {"dflash": str(self.xe)},
                        {"dflash": str(self.blaze), "use_drafter": False},
                        {"dflash": str(self.blaze), "mtp_adaptive": True},
                        {"dflash": str(self.blaze), "lookup": 2}):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "dflash"):
                    ctrl.load_model({"model": str(self.gguf), **bad})
            stop.assert_not_called()
            start.assert_not_called()
            self.assertIs(ctrl.slots["current"].handle, handle)

    def test_incompatible_explicit_config_preserves_worker(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        handle = mock.Mock(alive=True, plan=self.plan())
        ctrl.slots["current"] = daemon.ManagedSlot("current", handle)
        cfg = self.blaze / "config.json"
        valid = json.loads(cfg.read_text())
        with mock.patch.object(daemon, "run_doctor", return_value=mock.Mock(free_b70_cards=[])), \
                mock.patch.object(daemon, "stop_worker") as stop, mock.patch.object(daemon, "start_worker") as start:
            for key, invalid in (("architectures", ["Other", "DFlash2DraftModel"]),
                                 ("hidden_size", 5120), ("num_hidden_layers", 6)):
                with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                    cfg.write_text(json.dumps(valid | {key: invalid}), encoding="utf-8")
                    ctrl.load_model({"model": str(self.gguf), "dflash": str(self.blaze)})
            stop.assert_not_called()
            start.assert_not_called()
            self.assertIs(ctrl.slots["current"].handle, handle)

    def test_dashboard_can_update_depth_without_duplicate_flags(self):
        plan = self.plan(dflash_spec=2)
        daemon._configure_dashboard_launch(plan, {"dflash_spec": 5}, "qwen4exp")
        self.assertEqual(plan.command.count("--dflash-spec"), 1)
        self.assertEqual(arg(plan.command, "--dflash-spec"), "5")
        plan.backend = "inkling2"
        plan.command = [sys.executable, str(self.server), "--draft", str(self.gguf), "--spec", "7"]
        daemon._configure_dashboard_launch(plan, {"dflash_spec": 3}, "inkling2")
        self.assertEqual(arg(plan.command, "--spec"), "3")
        self.assertNotIn("--dflash-spec", plan.command)

    def test_legacy_dashboard_directory_does_not_override_cli_validation(self):
        legacy = self.models / "legacy"
        legacy.mkdir()
        args = main.build_parser().parse_args(["switch", str(self.gguf), "--dflash", str(legacy)])
        with mock.patch.object(main, "_http_json") as post, self.assertRaisesRegex(ValueError, "--dflash"):
            main.cmd_switch(args)
        post.assert_not_called()
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        with mock.patch.object(daemon, "run_doctor", return_value=mock.Mock(free_b70_cards=[0])), \
                mock.patch.object(daemon, "start_worker") as start, \
                mock.patch.object(ctrl, "status", return_value={}), contextlib.redirect_stderr(io.StringIO()):
            ctrl.load_model({"model": str(self.gguf), "dflash": str(legacy), "dflash_spec": 3, "mtp": 0})
            plan = start.call_args.args[0]
            self.assertEqual(arg(plan.command, "--dflash"), str(legacy))
            self.assertEqual(arg(plan.command, "--dflash-spec"), "3")
            self.assertNotIn("--mtp", plan.command)
            self.assertIn("dflash2=legacy", plan.topology_label)
            self.assertNotIn(self.radix.name, plan.fidelity_badge)


if __name__ == "__main__":
    unittest.main()
