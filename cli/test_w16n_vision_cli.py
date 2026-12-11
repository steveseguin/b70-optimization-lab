"""Wave-16N CLI tests: --vision-helper, --audio-helper, qwen3.5-4b catalog, and native b70-universal --vision."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b70_cli import catalog, daemon, main as cli_main, planner


FULL_W16N_SERVER = (
    'ap.add_argument("--draft")\n'
    'ap.add_argument("--vision")\n'
    'ap.add_argument("--mode")\n'
    'ap.add_argument("--vision-helper")\n'
    'ap.add_argument("--vision-helper-card")\n'
    'ap.add_argument("--vision-helper-mode")\n'
    'ap.add_argument("--audio-helper")\n'
)


def _write_gguf(path: Path, arch: str) -> Path:
    ak = b"general.architecture"
    av = arch.encode("utf-8")
    blob = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(ak)) + ak
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(av)) + av
    )
    path.write_bytes(blob)
    return path


class Wave16NVisionCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bundle = self.root / "bundle"
        (self.bundle / "bin").mkdir(parents=True)
        (self.bundle / "serve").mkdir(parents=True)
        (self.bundle / "bin" / "b70_engine").write_bytes(b"")
        self.server = self.bundle / "serve" / "universal_server.py"
        self.server.write_text(FULL_W16N_SERVER, encoding="utf-8")
        self.models = self.root / "models"
        self.models.mkdir()
        self.p_uni = mock.patch.object(planner, "find_installed_universal_engine", return_value=self.bundle)
        self.p_ink = mock.patch.object(planner, "find_installed_inkling2_engine", return_value=self.bundle)
        self.p_nat = mock.patch.object(planner, "inkling_native_serve_supported", return_value=True)
        self.p_uni.start()
        self.p_ink.start()
        self.p_nat.start()

    def tearDown(self) -> None:
        self.p_nat.stop()
        self.p_ink.stop()
        self.p_uni.stop()
        self.tmp.cleanup()

    def test_catalog_includes_qwen35_4b_and_avoids_cross_dir_mmproj_collision(self) -> None:
        by_id = {e.id: e for e in catalog.built_in_catalog()}
        self.assertIn("qwen3.5-4b", by_id)
        for mid in ("qwen3.5-4b", "qwen3.5-9b", "qwen3.8-27b-q4km", "inkling-2-mini"):
            roles = {f.role for f in by_id[mid].files}
            self.assertIn("vision", roles, mid)

        # Ensure mmproj-BF16.gguf in dir_a does not attach to a model in dir_b that lacks its own mmproj.
        dir_a = self.models / "q4b"
        dir_b = self.models / "q38"
        dir_a.mkdir()
        dir_b.mkdir()
        _write_gguf(dir_a / "Qwen3.5-4B-Q4_K_M.gguf", "qwen35")
        mm_a = _write_gguf(dir_a / "mmproj-BF16.gguf", "clip")
        _write_gguf(dir_b / "Qwen3.8-27B-Q4_K_M.gguf", "qwen35")
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.models]):
            found = {e.id: e for e in catalog.discover_models()}
        self.assertEqual(Path(found["qwen3.5-4b"].vision_path).resolve(), mm_a.resolve())
        self.assertIsNone(found["qwen3.8-27b-q4km"].vision_path)

    def test_b70_universal_forwards_native_vision_for_qwen35_and_qwen35moe(self) -> None:
        mmproj = _write_gguf(self.models / "mmproj-BF16.gguf", "clip")
        for arch in ("qwen35", "qwen35moe"):
            gguf = _write_gguf(self.models / f"{arch}.gguf", arch)
            entry = catalog.ModelEntry(
                id=f"test-{arch}", name=arch, tier=1, engine="b70-universal",
                architecture=arch, local_path=str(gguf), vision_path=str(mmproj),
            )
            plan = planner.build_launch_plan(entry, planner.LaunchOptions(use_vision=True, use_drafter=False), free_cards=[0])
            idx = plan.command.index("--vision")
            self.assertEqual(plan.command[idx + 1], str(mmproj.resolve()))
            native = planner.build_launch_plan(
                entry, planner.LaunchOptions(use_vision=True, vision_helper="qwen3.5-4b"), free_cards=[0],
            )
            self.assertEqual(native.reserved_cards, {0})
            self.assertNotIn("--vision-helper-card", native.command)
            with self.assertRaisesRegex(ValueError, "--slots 1"):
                planner.build_launch_plan(entry, planner.LaunchOptions(use_vision=True, slots=4), free_cards=[0])

        qwen4 = _write_gguf(self.models / "qwen4.gguf", "qwen4exp")
        q4_entry = catalog.ModelEntry(
            id="test-qwen4", name="qwen4", tier=1, engine="b70-universal",
            architecture="qwen4exp", local_path=str(qwen4), vision_path=str(mmproj),
        )
        with self.assertRaisesRegex(ValueError, "--vision-helper"):
            planner.build_launch_plan(q4_entry, planner.LaunchOptions(use_vision=True), free_cards=[0])

    def test_vision_and_audio_helper_flags_forwarded_and_validated(self) -> None:
        qwen4 = _write_gguf(self.models / "qwen4.gguf", "qwen4exp")
        entry = catalog.ModelEntry(
            id="test-qwen4", name="qwen4", tier=1, engine="b70-universal",
            architecture="qwen4exp", local_path=str(qwen4),
        )
        parser = cli_main.build_parser()
        args = parser.parse_args([
            "serve", "qwen4",
            "--vision-helper", "qwen3.5-4b",
            "--vision-helper-card", "4",
            "--vision-helper-mode", "ui",
            "--audio-helper", "http://127.0.0.1:9009/v1",
        ])
        opts = cli_main._opts_from_args(args)
        plan = planner.build_launch_plan(entry, opts, free_cards=[0, 1])
        self.assertIn("--vision-helper", plan.command)
        self.assertEqual(plan.command[plan.command.index("--vision-helper") + 1], "qwen3.5-4b")
        self.assertEqual(plan.command[plan.command.index("--vision-helper-card") + 1], "4")
        self.assertEqual(plan.command[plan.command.index("--vision-helper-mode") + 1], "ui")
        self.assertEqual(plan.command[plan.command.index("--audio-helper") + 1], "http://127.0.0.1:9009/v1")

        with self.assertRaisesRegex(ValueError, "requires --vision-helper"):
            planner.build_launch_plan(entry, planner.LaunchOptions(vision_helper_card=4), free_cards=[0])

        # Flag check must still reject unsupported --audio-helper even if --vision-helper value begins with '--'.
        self.server.write_text('ap.add_argument("--mode")\nap.add_argument("--vision-helper")\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not support --audio-helper"):
            planner.build_launch_plan(
                entry,
                planner.LaunchOptions(vision_helper="--weird-val", audio_helper="http://127.0.0.1:9009/v1"),
                free_cards=[0],
            )

        # b70 serve without initial model must reject --vision-helper cleanly.
        no_model_args = parser.parse_args(["serve", "--vision-helper", "qwen3.5-4b"])
        with self.assertRaisesRegex(ValueError, "supply a model for serve"):
            cli_main.cmd_serve(no_model_args)

    def test_managed_helper_uses_available_card_without_changing_primary_topology(self) -> None:
        gguf = _write_gguf(self.models / "text.gguf", "llama")
        entry = catalog.ModelEntry(
            id="text", name="text", tier=1, engine="b70-universal",
            architecture="llama", local_path=str(gguf),
        )
        plan = planner.build_launch_plan(
            entry, planner.LaunchOptions(cards=[2], vision_helper="qwen3.5-4b"), free_cards=[3, 2],
        )
        self.assertIn("--vision-helper-card", plan.command)
        self.assertEqual(plan.command[plan.command.index("--vision-helper-card") + 1], "3")
        self.assertEqual(plan.cards, [2])
        self.assertEqual(plan.reserved_cards, {2, 3})
        with self.assertRaisesRegex(ValueError, "No free B70 card"):
            planner.build_launch_plan(entry, planner.LaunchOptions(vision_helper="qwen3.5-4b"), free_cards=[2])
        remote = planner.build_launch_plan(
            entry, planner.LaunchOptions(vision_helper="http://127.0.0.1:9009/v1"), free_cards=[2],
        )
        self.assertNotIn("--vision-helper-card", remote.command)
        self.assertEqual(remote.reserved_cards, {2})

    def test_daemon_retains_and_releases_managed_helper_card(self) -> None:
        def resolve(name):
            gguf = _write_gguf(self.models / f"{name}.gguf", "llama")
            return catalog.ModelEntry(
                id=name, name=name, tier=1, engine="b70-universal",
                architecture="llama", local_path=str(gguf),
            )

        state = daemon.DaemonController("127.0.0.1", 8001)

        def start(plan, **kwargs):
            handle = mock.Mock(plan=plan, alive=True)
            handle.base_url.return_value = "http://127.0.0.1:9000"
            handle.ctxkeeper_url.return_value = None
            return handle

        with (
            mock.patch.object(daemon, "resolve_model", side_effect=resolve),
            mock.patch.object(daemon, "pick_free_port", return_value=9000),
            mock.patch.object(daemon, "run_doctor", return_value=mock.Mock(free_b70_cards=[0, 1, 2, 3])),
            mock.patch.object(daemon, "start_worker", side_effect=start) as launch,
            mock.patch.object(daemon, "stop_worker"),
            mock.patch.object(daemon.time, "sleep"),
            mock.patch.object(state, "status", return_value={}),
        ):
            state.load_model({"model": "first", "cards": [0]})
            state.load_model({"model": "with-helper", "cards": [2], "vision_helper": "qwen3.5-4b", "keep_existing": True})
            with_helper = launch.call_args.args[0]
            self.assertIn("--vision-helper-card", with_helper.command)
            self.assertEqual(with_helper.command[with_helper.command.index("--vision-helper-card") + 1], "1")
            self.assertEqual(with_helper.reserved_cards, {1, 2})
            with self.assertRaisesRegex(ValueError, "cards are in use"):
                state.load_model({"model": "second", "cards": [3], "vision_helper": "qwen3.5-4b",
                                  "vision_helper_card": 0, "keep_existing": True})
            with self.assertRaisesRegex(ValueError, "cards are in use"):
                state.load_model({"model": "second", "cards": [1], "keep_existing": True})
            self.assertEqual(launch.call_count, 2)
            state.unload_model(slot="with-helper")
            state.load_model({"model": "second", "cards": [1], "keep_existing": True})
            self.assertEqual(launch.call_args.args[0].cards, [1])


if __name__ == "__main__":
    unittest.main()
