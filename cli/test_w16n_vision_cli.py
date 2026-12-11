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

        # Wave-16O Track B: qwen4exp forwards --vision to the native Qwen4Graph (one sequence).
        qwen4 = _write_gguf(self.models / "qwen4.gguf", "qwen4exp")
        q4_entry = catalog.ModelEntry(
            id="test-qwen4", name="qwen4", tier=1, engine="b70-universal",
            architecture="qwen4exp", local_path=str(qwen4), vision_path=str(mmproj),
        )
        self.assertIn("qwen4exp", planner.NATIVE_VISION_UNIVERSAL_ARCHS)
        plan = planner.build_launch_plan(q4_entry, planner.LaunchOptions(use_vision=True, use_drafter=False),
                                         free_cards=[0])
        self.assertEqual(plan.command[plan.command.index("--vision") + 1], str(mmproj.resolve()))
        with self.assertRaisesRegex(ValueError, "--slots 1"):
            planner.build_launch_plan(q4_entry, planner.LaunchOptions(use_vision=True, slots=4), free_cards=[0])

        # Wave-16P Track B: LFM2-VL (lfm2 / lfm2moe / lfm3) forwards --vision to the native Lfm3Graph.
        for arch in ("lfm2", "lfm2moe", "lfm3"):
            self.assertIn(arch, planner.NATIVE_VISION_UNIVERSAL_ARCHS)
            lfm = _write_gguf(self.models / f"{arch}.gguf", arch)
            lfm_entry = catalog.ModelEntry(
                id=f"test-{arch}", name=arch, tier=1, engine="b70-universal",
                architecture=arch, local_path=str(lfm), vision_path=str(mmproj),
            )
            plan = planner.build_launch_plan(lfm_entry, planner.LaunchOptions(use_vision=True, use_drafter=False),
                                             free_cards=[0])
            self.assertEqual(plan.command[plan.command.index("--vision") + 1], str(mmproj.resolve()))

        # A text-only architecture still points at --vision-helper.
        llama = _write_gguf(self.models / "llama.gguf", "llama")
        llama_entry = catalog.ModelEntry(
            id="test-llama", name="llama", tier=1, engine="b70-universal",
            architecture="llama", local_path=str(llama), vision_path=str(mmproj),
        )
        with self.assertRaisesRegex(ValueError, "--vision-helper"):
            planner.build_launch_plan(llama_entry, planner.LaunchOptions(use_vision=True), free_cards=[0])

    def test_catalog_includes_lfm2_vl_with_mmproj(self) -> None:
        by_id = {e.id: e for e in catalog.built_in_catalog()}
        entry = by_id["lfm2-vl-1.6b"]
        self.assertEqual(entry.architecture, "lfm2")
        self.assertEqual(entry.hf_repo, "LiquidAI/LFM2-VL-1.6B-GGUF")
        self.assertEqual({f.role for f in entry.files}, {"main", "vision"})
        self.assertIn("mmproj-LFM2-VL-1.6B-F16.gguf", {f.filename for f in entry.files})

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

    def test_wave16q_audio_helper_specs_and_video_audio_forwarded(self) -> None:
        """Wave-16Q Track B: managed whisper:/cmd: --audio-helper specs and --video-audio reach the server."""
        self.server.write_text(FULL_W16N_SERVER + 'ap.add_argument("--video-audio")\n', encoding="utf-8")
        qwen35 = _write_gguf(self.models / "qwen35.gguf", "qwen35")
        entry = catalog.ModelEntry(
            id="test-qwen35", name="qwen35", tier=1, engine="b70-universal",
            architecture="qwen35", local_path=str(qwen35),
        )
        parser = cli_main.build_parser()
        for spec in ("http://127.0.0.1:8178", "whisper:/models/ggml-base.en.bin", "cmd:whisper-cli -nt -f {wav}"):
            with self.subTest(spec=spec):
                args = parser.parse_args(["serve", "qwen35", "--audio-helper", spec, "--video-audio"])
                opts = cli_main._opts_from_args(args)
                self.assertTrue(opts.video_audio)
                plan = planner.build_launch_plan(entry, opts, free_cards=[0])
                self.assertEqual(plan.command[plan.command.index("--audio-helper") + 1], spec)
                self.assertIn("--video-audio", plan.command)

        # Default: no --video-audio flag on the command line.
        args = parser.parse_args(["serve", "qwen35", "--audio-helper", "http://127.0.0.1:8178"])
        self.assertFalse(cli_main._opts_from_args(args).video_audio)
        plan = planner.build_launch_plan(entry, cli_main._opts_from_args(args), free_cards=[0])
        self.assertNotIn("--video-audio", plan.command)

        with self.assertRaisesRegex(ValueError, "--video-audio requires --audio-helper"):
            planner.build_launch_plan(entry, planner.LaunchOptions(video_audio=True), free_cards=[0])
        with self.assertRaisesRegex(ValueError, "video_audio"):
            planner.build_launch_plan(entry, planner.LaunchOptions(audio_helper="http://x", video_audio="yes"),
                                      free_cards=[0])

        # An older bundle without --video-audio is rejected instead of silently dropping the soundtrack
        # or crashing on managed whisper:/cmd: audio helper specs.
        self.server.write_text(FULL_W16N_SERVER, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not support --video-audio"):
            planner.build_launch_plan(
                entry, planner.LaunchOptions(audio_helper="http://127.0.0.1:8178", video_audio=True), free_cards=[0])
        with self.assertRaisesRegex(ValueError, "does not support --video-audio"):
            planner.build_launch_plan(
                entry, planner.LaunchOptions(audio_helper="whisper:/models/ggml-base.en.bin"), free_cards=[0])

        # serve without a model rejects --video-audio like the other helper flags.
        with self.assertRaisesRegex(ValueError, "supply a model for serve"):
            cli_main.cmd_serve(parser.parse_args(["serve", "--video-audio"]))

    def test_wave16r_managed_asr_audio_helper_needs_the_bundled_helper_script(self) -> None:
        """Wave-16R Track B: 'asr[:<model>]' is forwarded verbatim only when serve/audio_helper_server.py ships."""
        self.server.write_text(FULL_W16N_SERVER + 'ap.add_argument("--video-audio")\n', encoding="utf-8")
        qwen35 = _write_gguf(self.models / "qwen35.gguf", "qwen35")
        entry = catalog.ModelEntry(
            id="test-qwen35", name="qwen35", tier=1, engine="b70-universal",
            architecture="qwen35", local_path=str(qwen35),
        )
        parser = cli_main.build_parser()
        # An older bundle without the helper script fails at plan time, not at server launch.
        with self.assertRaisesRegex(ValueError, "does not include serve/audio_helper_server.py"):
            planner.build_launch_plan(entry, planner.LaunchOptions(audio_helper="asr"), free_cards=[0])
        (self.bundle / "serve" / "audio_helper_server.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        for spec in ("asr", "asr:whisper-tiny.en", "ASR:qwen3-asr-0.6b", "asr:/models/whisper-small"):
            with self.subTest(spec=spec):
                args = parser.parse_args(["serve", "qwen35", "--audio-helper", spec, "--video-audio"])
                plan = planner.build_launch_plan(entry, cli_main._opts_from_args(args), free_cards=[0])
                self.assertEqual(plan.command[plan.command.index("--audio-helper") + 1], spec)
                self.assertIn("--video-audio", plan.command)
        # A URL spec never needs the helper script.
        (self.bundle / "serve" / "audio_helper_server.py").unlink()
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(audio_helper="http://127.0.0.1:8179"),
                                         free_cards=[0])
        self.assertIn("--audio-helper", plan.command)

    def test_wave16q_daemon_video_audio_payload_is_a_strict_boolean(self) -> None:
        from b70_cli import daemon

        self.assertFalse(daemon._payload_bool(None, "video_audio"))
        self.assertTrue(daemon._payload_bool(True, "video_audio"))
        with self.assertRaisesRegex(ValueError, "video_audio must be a boolean"):
            daemon._payload_bool("false", "video_audio")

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
