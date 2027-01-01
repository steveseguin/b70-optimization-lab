"""Wave-16N CLI tests: --vision-helper, --audio-helper, qwen3.5-4b catalog, and native b70-universal --vision."""
from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import io
import json
import os
import signal
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b70_cli import catalog, daemon, downloader, main as cli_main, planner
from test_b70 import _free_b70_report


FULL_W16N_SERVER = (
    'ap.add_argument("--draft")\n'
    'ap.add_argument("--vision")\n'
    'ap.add_argument("--mode")\n'
    'ap.add_argument("--vision-helper")\n'
    'ap.add_argument("--vision-helper-card")\n'
    'ap.add_argument("--vision-helper-mode")\n'
    'ap.add_argument("--audio-helper")\n'
)


def _write_gguf(path: Path, arch: str, *, nextn: int = 0, tensor_type: int | None = None) -> Path:
    ak = b"general.architecture"
    av = arch.encode("utf-8")
    blob = (
        b"GGUF"
        + struct.pack("<IQQ", 3, int(tensor_type is not None), 1 + bool(nextn))
        + struct.pack("<Q", len(ak)) + ak
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(av)) + av
    )
    if nextn:
        key = f"{arch}.nextn_predict_layers".encode()
        blob += struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, nextn)
    if tensor_type is not None:
        name = b"blk.0.attn_q.weight"
        blob += struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 128, 128, tensor_type, 0)
    path.write_bytes(blob)
    return path


class WorkerLifecycleTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": str(self.root)}))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.cfg = self.root / "worker.json"
        self.cfg.touch()
        self.plan = planner.LaunchPlan(
            model_id="fixture", model_path="fixture.gguf", backend="b70-universal", tier=1,
            effective_quality="lossless", requested_quality="lossless", fidelity_badge="LOSSLESS",
            quality_warning=None, profile="single", cards=[0], topology_label="1x", ctx=1024,
            concurrency=1, host="127.0.0.1", port=9000, command=["worker"], env={}, cwd=str(self.root),
            temp_files=[str(self.cfg)], ctxkeeper_command=["ctxkeeper"], ctxkeeper_port=9100,
        )
        self.worker, self.sidecar = mock.Mock(), mock.Mock()
        self.worker.poll.return_value = self.sidecar.poll.return_value = None
        self.spawn = stack.enter_context(mock.patch.object(planner.subprocess, "Popen"))
        self.spawn.side_effect = [self.worker, self.sidecar]
        self.terminate = stack.enter_context(mock.patch.object(planner, "_terminate_pg"))
        self.http = stack.enter_context(mock.patch.object(urllib.request, "urlopen"))
        response = self.http.return_value.__enter__.return_value
        response.status = 200
        response.read.return_value = b'{"status":"ready"}'
        self.ctrl = daemon.DaemonController("127.0.0.1", 8001)

    def assert_rolled_back(self, *processes):
        self.assertEqual([call.args[0] for call in self.terminate.call_args_list], list(processes))
        self.assertFalse(self.cfg.exists())
        for call in self.spawn.call_args_list:
            self.assertTrue(call.kwargs["stdout"].closed)

    def test_keyboard_interrupt_during_health_poll(self):
        self.http.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            planner.start_worker(self.plan)
        self.assert_rolled_back(self.worker)

    def test_fault_is_propagated_without_retry(self):
        self.http.return_value.__enter__.return_value.read.return_value = (
            b'{"status":"fault","cards":[{"detail":"device unavailable"}]}'
        )
        with self.assertRaisesRegex(RuntimeError, "reported fault.*device unavailable"):
            planner.start_worker(self.plan)
        self.http.assert_called_once()
        self.assert_rolled_back(self.worker)

    def test_failed_initial_spawn_removes_config(self):
        self.spawn.side_effect = OSError("spawn failed")
        with self.assertRaisesRegex(OSError, "spawn failed"):
            planner.start_worker(self.plan)
        self.assert_rolled_back()

    def test_failed_ctxkeeper_spawn_stops_ready_engine(self):
        self.spawn.side_effect = [self.worker, OSError("missing ctxkeeper")]
        with self.assertRaisesRegex(OSError, "missing ctxkeeper"):
            planner.start_worker(self.plan)
        self.assert_rolled_back(self.worker)

    def test_interrupted_ctxkeeper_bind_stops_both_groups(self):
        with mock.patch.object(planner.socket, "create_connection", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                planner.start_worker(self.plan)
        self.assert_rolled_back(self.sidecar, self.worker)

    def test_run_and_bench_own_temp_files_before_start(self):
        with mock.patch.object(cli_main, "_ensure_model_present"), \
             mock.patch.object(cli_main, "build_launch_plan", return_value=self.plan):
            for cmd in ("run", "bench"):
                self.cfg.touch()
                with self.subTest(command=cmd), mock.patch("builtins.print", side_effect=KeyboardInterrupt):
                    self.assertEqual(cli_main.main([cmd, "fixture"]), 130)
                    self.assert_rolled_back()
        self.spawn.assert_not_called()

    def test_run_cleans_up_on_interrupted_url_lookup(self):
        with (
            mock.patch.object(cli_main, "_ensure_model_present"),
            mock.patch.object(cli_main, "build_launch_plan", return_value=self.plan),
            mock.patch.object(cli_main, "start_worker") as start,
            mock.patch.object(cli_main, "stop_worker") as stop,
        ):
            start.return_value.ctxkeeper_url.side_effect = KeyboardInterrupt
            self.assertEqual(cli_main.main(["run", "fixture"]), 130)
            stop.assert_called_once_with(start.return_value)

    def test_interrupted_detached_serve_terminates_its_child(self):
        self.http.side_effect = KeyboardInterrupt
        self.assertEqual(cli_main.main(["serve", "-d"]), 130)
        self.worker.terminate.assert_called_once()
        self.worker.wait.assert_called_once()

    def test_shutdown_during_resolution_rejects_late_and_future_loads(self):
        resolving, resume = threading.Event(), threading.Event()

        def resolve(name):
            resolving.set()
            self.assertTrue(resume.wait(3))
            return mock.Mock(id=name, local_path="fixture.gguf")

        with (
            mock.patch.object(daemon, "resolve_model", side_effect=resolve) as lookup,
            mock.patch.object(daemon, "start_worker") as start,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            load = pool.submit(self.ctrl.load_model, {"model": "fixture"})
            self.assertTrue(resolving.wait(3))
            self.ctrl.shutdown()
            resume.set()
            with self.assertRaisesRegex(RuntimeError, "shutting down"):
                load.result(timeout=3)
            with self.assertRaisesRegex(RuntimeError, "shutting down"):
                self.ctrl.load_model({"model": "later"})
            lookup.assert_called_once()
            start.assert_not_called()
        self.assertFalse(self.ctrl.slots)

    def test_shutdown_cancels_readiness_before_ctxkeeper(self):
        polling = threading.Event()

        def health(*args, **kwargs):
            polling.set()
            self.assertTrue(self.ctrl.closing.wait(3))
            return self.http.return_value

        self.http.side_effect = health
        entry = catalog.resolve_model(str(_write_gguf(self.root / "fixture.gguf", "llama")))
        with (
            mock.patch.object(daemon, "resolve_model", return_value=entry),
            mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0])),
            mock.patch.object(daemon, "build_launch_plan", return_value=self.plan),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            load = pool.submit(self.ctrl.load_model, {"model": "fixture"})
            self.assertTrue(polling.wait(3))
            self.ctrl.shutdown()
            with self.assertRaisesRegex(RuntimeError, "shutting down"):
                load.result(timeout=3)
        self.assertFalse(self.ctrl.slots)
        self.spawn.assert_called_once()
        self.assert_rolled_back(self.worker)

    def test_dead_primary_is_fully_cleaned_and_replaced_once(self):
        self.worker.poll.return_value = 1
        handle = planner.WorkerHandle(self.plan, self.worker, self.root / "worker.log", 0, self.sidecar)
        self.ctrl.slots["dead"] = daemon.ManagedSlot("dead", handle)
        self.ctrl.primary_slot = "dead"
        live = daemon.ManagedSlot("live", mock.Mock(alive=True))
        self.ctrl.slots["live"] = live
        self.assertIs(self.ctrl.route_slot(None), live)
        self.assertIs(self.ctrl.route_slot(None), live)
        self.assertEqual(self.ctrl.primary_slot, "live")
        self.assert_rolled_back(self.sidecar, self.worker)


class DaemonStopTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        home = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": home}))
        self.out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.err = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.kill = stack.enter_context(mock.patch.object(os, "kill"))
        self.ticks = stack.enter_context(mock.patch.object(cli_main, "process_start_ticks", return_value=12))
        stack.enter_context(mock.patch.object(cli_main.time, "sleep"))
        self.a = {"host": "127.0.0.1", "port": 8001, "pid": 10201, "start_ticks": 12}
        self.b = dict(self.a, port=8020, pid=10202)

    def test_stop_requested_port_only_even_when_other_daemon_is_default(self):
        daemon._write_daemon_state(self.a)
        daemon._write_daemon_state(self.b)
        self.ticks.side_effect = [12, 12, ProcessLookupError()]
        self.assertEqual(cli_main.main(["stop", "--port", "8001"]), 0)
        self.kill.assert_called_once_with(self.a["pid"], signal.SIGTERM)
        self.assertIn("Stopped b70d", self.out.getvalue())
        self.assertFalse(daemon.daemon_state_path(8001).exists())
        for path in (daemon.daemon_state_path(8020), daemon.daemon_state_path()):
            self.assertEqual(json.loads(path.read_text()), self.b)

    def test_wrong_port_or_reused_pid_never_signalled(self):
        daemon._write_daemon_state(self.b)
        self.assertNotEqual(cli_main.main(["stop", "--port", "8001"]), 0)
        daemon.daemon_state_path(8001).write_text(json.dumps(self.b))
        self.assertNotEqual(cli_main.main(["stop", "--port", "8001"]), 0)
        self.ticks.return_value = 99
        self.assertNotEqual(cli_main.main(["stop"]), 0)
        self.kill.assert_not_called()
        self.assertTrue(daemon.daemon_state_path(8020).exists())
        self.assertTrue(daemon.daemon_state_path().exists())

    def test_legacy_state_requires_matching_live_identity(self):
        legacy = dict(self.b)
        del legacy["start_ticks"]
        daemon.daemon_state_path().write_text(json.dumps(legacy))
        with mock.patch.object(cli_main, "_http_json", return_value={"daemon": self.a}) as request:
            self.assertNotEqual(cli_main.main(["stop", "--port", "8020"]), 0)
            self.kill.assert_not_called()
            request.return_value = {"daemon": legacy}
            self.ticks.side_effect = [12, 12, ProcessLookupError()]
            self.assertEqual(cli_main.main(["stop"]), 0)
        self.kill.assert_called_once_with(legacy["pid"], signal.SIGTERM)
        self.assertFalse(daemon.daemon_state_path().exists())

    def test_stop_timeout_keeps_state_and_reports_failure(self):
        daemon._write_daemon_state(self.a)
        self.assertNotEqual(cli_main.main(["stop", "--port", "8001"]), 0)
        self.assertNotIn("Stopped", self.out.getvalue())
        self.assertIn("still running", self.err.getvalue())
        self.assertTrue(daemon.daemon_state_path().exists())
        self.assertTrue(daemon.daemon_state_path(8001).exists())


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

    def test_daemon_explicit_embedded_mtp_needs_no_external_drafter(self):
        (self.bundle / "bin" / "b70_engine").write_bytes(b"\x7fELF embedded-nextn PTQ1_0")
        self.server.write_text(FULL_W16N_SERVER + 'ap.add_argument("--mtp")\n')
        for model, arch, quant in (("qwen", "qwen35", None), ("ornith", "qwen35moe", None),
                                   ("bonsai", "qwen35", 143)):
            path = _write_gguf(self.models / f"{model}.gguf", arch, nextn=1, tensor_type=quant)
            ctrl = daemon.DaemonController("127.0.0.1", 8001)
            with (
                self.subTest(model=model),
                mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0])),
                mock.patch.object(daemon, "start_worker") as start,
                mock.patch.object(ctrl, "status", return_value={}),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                ctrl.load_model({"model": str(path), "mtp": 3})
                cmd = start.call_args.args[0].command
                self.assertEqual(cmd[cmd.index("--mtp") + 1], "3")
                self.assertNotIn("--draft", cmd)

    def test_explicit_embedded_mtp_rejects_unsupported_model_depth_slots_and_engine(self):
        engine = self.bundle / "bin" / "b70_engine"
        engine.write_bytes(b"\x7fELF old qwen35")
        plain = catalog.resolve_model(str(_write_gguf(self.models / "plain.gguf", "qwen35")))
        entry = catalog.resolve_model(str(_write_gguf(self.models / "embedded.gguf", "qwen35", nextn=1)))
        for model, options, free_cards, message in (
            (plain, {"mtp": 2}, [0], "nextn"),
            (entry, {"mtp": 5}, [0], "--mtp 1..4"),
            # P0-3: single-card qwen35 MTP accepts --slots > 1 (engine clamps to 1); multi-card TP>1 still rejects.
            (entry, {"mtp": 1, "slots": 2, "cards": [0, 1]}, [0, 1], "1 card per replica"),
            (entry, {"mtp": 2}, [0], "embedded-nextn.*b70 update"),
            (entry, {"mtp": 1, "slots": 2}, [0], "embedded-nextn.*b70 update"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                planner.build_launch_plan(model, planner.LaunchOptions(**options), free_cards=free_cards)
        self.assertNotIn("--mtp", planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0]).command)

    def test_p03_single_card_vs_multicard_slots_gt1_gates_in_planner(self):
        """P0-3: single-card gemma4 (--draft/--vision) & qwen35 (--draft) allow --slots > 1; multi-card TP>1 rejects."""
        draft_g4 = self.models / "mtp-gemma4.gguf"
        draft_g4.write_bytes(b"GGUF" + b"\x00" * 16)
        mmproj_g4 = self.models / "mmproj-gemma4.gguf"
        mmproj_g4.write_bytes(b"GGUF" + b"\x00" * 16)
        g4_path = _write_gguf(self.models / "gemma4-26b.gguf", "gemma4")
        g4 = catalog.resolve_model(str(g4_path))
        g4.vision_path = str(mmproj_g4)

        q35_path = _write_gguf(self.models / "qwen35-9b.gguf", "qwen35")
        q35 = catalog.resolve_model(str(q35_path))
        q35.vision_path = str(mmproj_g4)
        draft_q35 = self.models / "mtp-qwen35.gguf"
        draft_q35.write_bytes(b"GGUF" + b"\x00" * 16)

        # Single-card gemma4: --draft + --slots 12 and explicit --vision + --slots 12 both pass
        p_draft = planner.build_launch_plan(
            g4, planner.LaunchOptions(slots=12, draft=str(draft_g4)), free_cards=[0]
        )
        self.assertIn("--slots", p_draft.command)
        self.assertIn("--draft", p_draft.command)
        p_vis = planner.build_launch_plan(
            g4, planner.LaunchOptions(slots=12, use_vision=True), free_cards=[0]
        )
        self.assertIn("--slots", p_vis.command)
        self.assertIn("--vision", p_vis.command)
        # Auto-vision on gemma4 --slots 12 stays off so text-only multi-slot keeps the circular SWA ring
        p_auto = planner.build_launch_plan(
            g4, planner.LaunchOptions(slots=12, use_vision="auto"), free_cards=[0]
        )
        self.assertNotIn("--vision", p_auto.command)

        # Multi-card gemma4 TP=2: --draft + --slots 12 and --vision + --slots 12 both reject
        with self.assertRaisesRegex(ValueError, "1 card per replica"):
            planner.build_launch_plan(
                g4, planner.LaunchOptions(slots=12, draft=str(draft_g4), cards=[0, 1]), free_cards=[0, 1]
            )
        with self.assertRaisesRegex(ValueError, "1 card per replica"):
            planner.build_launch_plan(
                g4, planner.LaunchOptions(slots=12, use_vision=True, cards=[0, 1]), free_cards=[0, 1]
            )

        # Single-card qwen35: --draft + --slots 4 passes; multi-card rejects; --vision + --slots 4 still rejects
        p_q35 = planner.build_launch_plan(
            q35, planner.LaunchOptions(slots=4, draft=str(draft_q35)), free_cards=[0]
        )
        self.assertIn("--draft", p_q35.command)
        with self.assertRaisesRegex(ValueError, "1 card per replica"):
            planner.build_launch_plan(
                q35, planner.LaunchOptions(slots=4, draft=str(draft_q35), cards=[0, 1]), free_cards=[0, 1]
            )
        with self.assertRaisesRegex(ValueError, "--vision runs one sequence"):
            planner.build_launch_plan(
                q35, planner.LaunchOptions(slots=4, use_vision=True), free_cards=[0]
            )

    def test_old_bundle_rejected_before_daemon_replaces_live_worker(self):
        (self.bundle / "bin" / "b70_engine").write_bytes(b"\x7fELF old engine")
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        old = daemon.ManagedSlot("old", mock.Mock(alive=True))
        old.handle.plan.reserved_cards = {0}
        ctrl.slots["old"] = old
        ctrl.primary_slot = "old"
        with (
            mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([])),
            mock.patch.object(daemon, "stop_worker") as stop,
            mock.patch.object(daemon, "start_worker") as start,
        ):
            for arch, quant, missing in (
                ("deepseek2", None, "MLA"), ("glm4moelite", None, "MLA"),
                ("lfm2", None, "lfm2"), ("lfm2moe", None, "lfm2moe"), ("minicpm5", None, "minicpm5"),
                ("qwen35", 143, "PTQ1_0"), ("qwen35", 142, "PQ2_0"),
            ):
                path = _write_gguf(self.models / "renamed.gguf", arch, tensor_type=quant)
                with self.subTest(arch=arch, quant=quant), self.assertRaisesRegex(
                    ValueError, f"{missing}.*b70 update.*rebuild Arcane"
                ):
                    ctrl.load_model({"model": str(path)})
            stop.assert_not_called()
            start.assert_not_called()
            self.assertIs(ctrl.slots["old"], old)

    def test_matching_engine_and_server_markers_allow_migrated_models(self):
        (self.bundle / "bin" / "b70_engine").write_bytes(
            b"\x7fELF Architectures: deepseek2 glm4moelite lfm2 lfm2moe minicpm5\0PQ2_0 PTQ1_0 B70_LFM_VISION_PATH"
        )
        entry = catalog.resolve_model(str(_write_gguf(self.models / "lfm2.gguf", "lfm2")))
        with self.assertRaisesRegex(ValueError, "server.*lfm2.*b70 update"):
            planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])
        self.server.write_text(FULL_W16N_SERVER + 'NATIVE_TEXT_CHAT_FAMILIES = ("lfm2", "lfm2moe", "minicpm5")\n')
        for arch in ("deepseek2", "glm4moelite", "lfm2", "lfm2moe", "minicpm5", "qwen35"):
            with self.subTest(arch=arch):
                path = _write_gguf(self.models / f"{arch}.gguf", arch, tensor_type=143 if arch == "qwen35" else None)
                plan = planner.build_launch_plan(catalog.resolve_model(str(path)), planner.LaunchOptions(), free_cards=[0])
                self.assertEqual(plan.backend, "b70-universal")

    def test_native_video_requires_both_wire_protocol_and_server_support(self):
        entry = catalog.resolve_model(str(_write_gguf(self.models / "vlm.gguf", "qwen35")))
        entry.vision_path = str(_write_gguf(self.models / "mmproj.gguf", "clip"))
        engine = self.bundle / "bin" / "b70_engine"
        engine.write_bytes(b"\x7fELF B70_QWEN35_VISION_PATH")
        server = FULL_W16N_SERVER + 'ap.add_argument("--video-audio")\n'
        self.server.write_text(server)
        opts = planner.LaunchOptions(use_vision=True, video_audio=True, audio_helper="http://localhost:8178")
        with self.assertRaisesRegex(ValueError, "engine.*native video.*b70 update"):
            planner.build_launch_plan(entry, opts, free_cards=[0])
        photo = planner.build_launch_plan(entry, planner.LaunchOptions(use_vision=True), free_cards=[0])
        self.assertIn("--vision", photo.command)
        engine.write_bytes(b"\x7fELF B70_QWEN35_VISION_PATH @@CAP video=%d")
        with self.assertRaisesRegex(ValueError, "server.*native video.*b70 update"):
            planner.build_launch_plan(entry, opts, free_cards=[0])
        self.server.write_text(server + 'def _native_video_enabled(engine): return True\n')
        self.assertIn("--video-audio", planner.build_launch_plan(entry, opts, free_cards=[0]).command)

    def test_update_hint_installs_only_the_pinned_engine(self):
        with (
            mock.patch.object(cli_main, "install_inkling2_release") as install,
            mock.patch.object(cli_main, "pull_model") as pull,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli_main.main(["update"]), 0)
            install.assert_called_once_with(force=False, local_tarball=None)
            pull.assert_not_called()

    def test_universal_context_is_per_session_in_concurrent_plans(self):
        entry = catalog.resolve_model(str(_write_gguf(self.models / "fixture.gguf", "qwen35")))
        parser = cli_main.build_parser()
        for profile, flags, expected in (
            ("concurrent", ["--ctx-per-session", "16384"], 16384),
            ("concurrent", ["--ctx-per-session", "4k", "--replicas", "2"], 4096),
            ("concurrent", ["--ctx-per-session", "16k", "--ctx", "12k"], 12288),
            ("concurrent", [], 8192),
            ("single", ["--ctx-per-session", "16k"], 8192),
            ("long-ctx", ["--ctx-per-session", "16k"], 32768),
        ):
            with self.subTest(profile=profile, flags=flags):
                args = parser.parse_args(["run", entry.id, "--profile", profile, "--concurrency", "4", *flags])
                plan = planner.build_launch_plan(entry, cli_main._opts_from_args(args), free_cards=[0, 1])
                self.assertEqual(plan.backend, "b70-universal")
                self.assertEqual(plan.ctx, expected)
                self.assertEqual(plan.command[plan.command.index("--ctx") + 1], str(expected))
                if profile == "concurrent":
                    self.assertEqual(plan.command[plan.command.index("--slots") + 1], "4")
                    self.assertEqual(plan.concurrency, 4 * args.replicas)

    def test_bench_json_keeps_all_progress_off_stdout(self):
        model = _write_gguf(self.models / "fixture.gguf", "qwen35")
        reply = b'{"usage":{"prompt_tokens":10,"completion_tokens":5}}'
        for flags in (["--json"], []):
            with (
                self.subTest(flags=flags),
                mock.patch.object(planner, "detect_intel_gpus", return_value=[]),
                mock.patch.object(cli_main, "start_worker") as start,
                mock.patch.object(cli_main, "stop_worker") as stop,
                mock.patch.object(urllib.request, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(reply)),
                contextlib.redirect_stdout(io.StringIO()) as out,
                contextlib.redirect_stderr(io.StringIO()) as err,
            ):
                start.return_value.base_url.return_value = "http://localhost:8001"
                self.assertEqual(cli_main.main(["bench", str(model), "--prompts", "2", *flags]), 0, err.getvalue())
                stop.assert_called_once_with(start.return_value)
                if flags:
                    summary = json.loads(out.getvalue())
                    self.assertEqual(summary["model"], "fixture")
                    self.assertEqual([r["completion_tokens"] for r in summary["runs"]], [5, 5])
                else:
                    self.assertEqual(err.getvalue(), "")
                for label in ("Benchmarking fixture", "Prompt 1:", "Prompt 2:", "Average:"):
                    self.assertIn(label, (err if flags else out).getvalue())

    def test_bench_json_redirects_lmx_output_and_preserves_exit_code(self):
        model = _write_gguf(self.models / "fixture.gguf", "qwen35")
        with (
            mock.patch.object(planner, "detect_intel_gpus", return_value=[]),
            mock.patch.object(cli_main, "start_worker") as start,
            mock.patch.object(cli_main, "stop_worker") as stop,
            mock.patch.object(cli_main.subprocess, "run", return_value=mock.Mock(returncode=3)) as run,
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            self.assertEqual(cli_main.main(["bench", str(model), "--lmx", "--json"]), 3)
            self.assertIs(run.call_args.kwargs["stdout"], err)
            self.assertIn("Benchmarking fixture", err.getvalue())
            self.assertEqual(json.loads(out.getvalue()), {"model": "fixture", "lmx_returncode": 3})
            stop.assert_called_once_with(start.return_value)

    def test_yes_download_honors_explicit_vision_and_drafter_flags(self):
        entry = catalog.ModelEntry(id="fixture", name="Fixture", tier=1, engine="inkling2", architecture="inkling2")
        parser = cli_main.build_parser()
        with (
            mock.patch.object(cli_main, "resolve_model", return_value=entry),
            mock.patch.object(cli_main, "pull_model", side_effect=OSError("test download")) as pull,
        ):
            for command in ("run", "serve", "bench"):
                for flags, vision, drafter in (([], False, True), (["--vision"], True, True),
                                                (["--vision", "--no-drafter"], True, False),
                                                (["--no-vision", "--no-drafter"], False, False)):
                    with self.subTest(command=command, flags=flags):
                        args = parser.parse_args([command, entry.id, "--port", "8001", "--yes", *flags])
                        with self.assertRaisesRegex(OSError, "test download"):
                            args.func(args)
                        pull.assert_called_once_with(entry, include_vision=vision, include_drafter=drafter)
                        pull.reset_mock()

    def test_legacy_inkling_config_closes_mkstemp_descriptor(self):
        (self.bundle / "server.py").touch()
        entry = catalog.resolve_model(str(_write_gguf(self.models / "inkling.gguf", "inkling2")))
        fd, path = tempfile.mkstemp(dir=self.root)
        with (
            mock.patch.object(planner, "inkling_native_serve_supported", return_value=False),
            mock.patch.object(planner, "find_server_python", return_value=sys.executable),
            mock.patch.object(planner, "get_b70_home", return_value=self.root),
            mock.patch.object(planner, "get_locks_dir", return_value=self.root),
            mock.patch.object(planner, "build_sycl_env", return_value={}),
            mock.patch.object(tempfile, "mkstemp", return_value=(fd, path)),
        ):
            plan = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])
        with self.assertRaises(OSError) as error:
            os.fstat(fd)
        self.assertEqual(error.exception.errno, errno.EBADF)
        self.assertEqual(plan.env["INK_SERVE_CONFIG"], path)
        self.assertEqual(json.loads(Path(path).read_text())["cards"], [0])

    def test_serve_auto_vision_from_local_gguf_through_daemon(self) -> None:
        vlm = _write_gguf(self.models / "vlm.gguf", "qwen35")
        text = _write_gguf(self.models / "text.gguf", "llama")
        mmproj = _write_gguf(self.models / "mmproj.gguf", "clip")

        def serve_plan(model, *flags):
            ctrl = daemon.DaemonController("127.0.0.1", 8001)
            with (
                mock.patch.object(cli_main, "run_daemon", return_value=0) as run,
                mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0, 1])),
                mock.patch.object(daemon, "start_worker") as start,
                mock.patch.object(ctrl, "status", return_value={}),
                mock.patch.object(daemon.time, "sleep"),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(cli_main.main(["serve", str(model), *flags]), 0)
                ctrl.load_model(run.call_args.kwargs["initial_load"])
                return start.call_args.args[0]

        for flags in ((), ("--vision",)):
            plan = serve_plan(vlm, *flags)
            self.assertEqual(plan.command[plan.command.index("--vision") + 1], str(mmproj.resolve()))
        for model, flags in ((vlm, ("--no-vision",)), (vlm, ("--slots", "4")),
                             (vlm, ("--profile", "concurrent")), (text, ())):
            with self.subTest(model=model, flags=flags):
                plan = serve_plan(model, *flags)
                self.assertNotIn("--vision", plan.command)
                self.assertIsNone(plan.quality_warning)
        helper = serve_plan(vlm, "--vision-helper", "qwen3.5-4b")
        self.assertNotIn("--vision", helper.command)
        self.assertEqual(helper.vision_helper_card, 1)
        discovered = catalog.resolve_model(str(vlm))
        mmproj.unlink()
        stale = planner.build_launch_plan(discovered, planner.LaunchOptions(use_vision="auto"), free_cards=[0])
        for plan in (stale, serve_plan(vlm)):
            self.assertNotIn("--vision", plan.command)
            self.assertIsNone(plan.quality_warning)
        with self.assertRaisesRegex(FileNotFoundError, "vision projector"):
            serve_plan(vlm, "--vision")

    def test_run_auto_vision_preserves_python_default_and_skips_wide_or_old_workers(self) -> None:
        mmproj = _write_gguf(self.models / "mmproj.gguf", "clip")
        self.assertIs(planner.LaunchOptions().use_vision, False)
        for arch in ("inkling2", "qwen35"):
            entry = catalog.resolve_model(str(_write_gguf(self.models / f"{arch}.gguf", arch)))
            with self.subTest(arch=arch):
                self.server.write_text(FULL_W16N_SERVER)
                plain = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])
                self.assertNotIn("--vision", plain.command)
                args = cli_main.build_parser().parse_args(["run", entry.id])
                auto = cli_main._opts_from_args(args)
                self.assertEqual(auto.use_vision, "auto")
                plan = planner.build_launch_plan(entry, auto, free_cards=[0])
                self.assertEqual(plan.command[plan.command.index("--vision") + 1], str(mmproj.resolve()))
                wide = planner.LaunchOptions(use_vision="auto", profile="concurrent", slots=4)
                plan = planner.build_launch_plan(entry, wide, free_cards=[0])
                self.assertNotIn("--vision", plan.command)
                self.assertIsNone(plan.quality_warning)
                self.server.write_text('ap.add_argument("--draft")\n')
                plan = planner.build_launch_plan(entry, auto, free_cards=[0])
                self.assertNotIn("--vision", plan.command)
                self.assertIsNone(plan.quality_warning)
                if arch == "qwen35":
                    with self.assertRaisesRegex(ValueError, "does not support --vision"):
                        planner.build_launch_plan(entry, planner.LaunchOptions(use_vision=True), free_cards=[0])

    def test_vision_switch_and_detached_serve_preserve_three_states(self) -> None:
        model = str(_write_gguf(self.models / "vlm.gguf", "qwen35"))
        active = dict(model="vlm", backend="b70-universal", topology="single", fidelity_badge="lossless")
        with (
            mock.patch.object(cli_main, "get_b70_home", return_value=self.root),
            mock.patch.object(cli_main, "_http_json", return_value={"active": active}) as http,
            mock.patch.object(cli_main.subprocess, "Popen") as spawn,
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
        ):
            spawn.return_value.poll.return_value = None
            for flags, mode in (([], "auto"), (["--vision"], True), (["--no-vision"], False)):
                self.assertEqual(cli_main.main(["switch", model, "--port", "8001", *flags]), 0)
                self.assertEqual(http.call_args.kwargs["payload"]["use_vision"], mode)
                self.assertEqual(cli_main.main(["serve", model, "-d", *flags]), 0)
                child = spawn.call_args.args[0]
                self.assertEqual([arg for arg in child if arg in ("--vision", "--no-vision")], flags)
            with self.assertRaises(SystemExit):
                cli_main.build_parser().parse_args(["serve", model, "--vision", "--no-vision"])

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

    def test_sidecars_match_the_model_in_a_shared_directory(self):
        small = _write_gguf(self.models / "Qwen3.5-4B-Q4_K_M.gguf", "qwen35")
        large = _write_gguf(self.models / "Qwen3.5-9B-Q8_0.gguf", "qwen35")
        generic = _write_gguf(self.models / "mmproj-BF16.gguf", "clip")
        small_proj = _write_gguf(self.models / "mmproj-Qwen3.5-4B-F16.gguf", "clip")
        large_proj = _write_gguf(self.models / "mmproj-qwen3.5_9b-BF16.gguf", "clip")
        ink = _write_gguf(self.models / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2")
        draft = _write_gguf(self.models / "dflash2-Inkling-2-Mini-Q8_0.gguf", "inkling2_draft")
        alternate = _write_gguf(self.models / "dspark-Inkling-2-Mini-Q8_0.gguf", "inkling2_draft")
        _write_gguf(self.models / "dflash2-Zebra-UD-IQ4_XS.gguf", "inkling2_draft")
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.models]):
            found = {e.id: e for e in catalog.discover_models()}
        for model, key, proj in ((small, "qwen3.5-4b", small_proj), (large, "qwen3.5-9b", large_proj)):
            with self.subTest(model=key):
                self.assertEqual(found[key].vision_path, str(proj))
                self.assertEqual(catalog.resolve_model(str(model)).vision_path, str(proj))
        self.assertEqual(found["inkling-2-mini"].drafter_path, str(draft))
        draft.unlink()
        self.assertEqual(catalog.resolve_model(str(ink)).drafter_path, str(alternate))
        large_proj.unlink()
        self.assertEqual(catalog.resolve_model(str(large)).vision_path, str(generic))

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

        (self.bundle / "bin/b70_engine").write_bytes(b"\x7fELF Architectures: lfm2 lfm2moe lfm3\0B70_LFM_VISION_PATH")
        self.server.write_text(FULL_W16N_SERVER + 'LFM_NATIVE_ARCHS = ("lfm2", "lfm2moe", "lfm3")\n')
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
            mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0, 1, 2, 3])),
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


class ResumableDownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "fixture.gguf"
        self.part = self.dest.with_name("fixture.gguf.part")
        self.part.write_bytes(b"abc")
        self.url = "https://example.invalid/fixture.gguf"

    def download(self):
        return downloader.download_file(self.url, self.dest, progress_cb=lambda done, total: None)

    @staticmethod
    def partial(body, **headers):
        response = io.BytesIO(body)
        response.status = 206
        response.headers = headers
        return response

    def test_416_only_promotes_a_confirmed_complete_part(self):
        for value in (None, "bytes */2", "bytes */4", "bytes 0-2/3", "bytes */unknown", "bytes */3"):
            headers = {"Content-Range": value} if value else {}
            error = urllib.error.HTTPError(self.url, 416, "Range Not Satisfiable", headers, io.BytesIO())
            with self.subTest(value=value), mock.patch.object(urllib.request, "urlopen", side_effect=error):
                if value == "bytes */3":
                    self.assertEqual(self.download().read_bytes(), b"abc")
                    self.assertFalse(self.part.exists())
                else:
                    with self.assertRaises(OSError):
                        self.download()
                    self.assertFalse(self.dest.exists())
                    self.assertEqual(self.part.read_bytes(), b"abc")

    def test_206_validates_offset_and_total_before_appending(self):
        for value in (None, "bytes 3-5/6", "bytes 2-4/5", "bytes 3-4/6", "bytes 3-4/*"):
            headers = {"Content-Length": "2"}
            if value:
                headers["Content-Range"] = value
            response = self.partial(b"de", **headers)
            with self.subTest(value=value), mock.patch.object(urllib.request, "urlopen", return_value=response):
                with self.assertRaises(OSError):
                    self.download()
                self.assertFalse(self.dest.exists())
                self.assertEqual(self.part.read_bytes(), b"abc")

    def test_206_without_content_length_still_requires_all_remaining_bytes(self):
        responses = [
            self.partial(b"d", **{"Content-Range": "bytes 3-4/5"}),
            self.partial(b"e", **{"Content-Range": "bytes 4-4/5"}),
        ]
        with mock.patch.object(urllib.request, "urlopen", side_effect=responses):
            with self.assertRaises(OSError):
                self.download()
            self.assertFalse(self.dest.exists())
            self.assertEqual(self.part.read_bytes(), b"abcd")
            self.assertEqual(self.download().read_bytes(), b"abcde")

    def test_concurrent_pulls_share_one_resume_and_recheck_destination_under_lock(self):
        # Make both callers reach flock before either takes ownership of the part.
        ready = threading.Barrier(2)
        flock = fcntl.flock

        def synchronized_lock(fd, operation):
            if operation == fcntl.LOCK_EX:
                ready.wait(timeout=3)
            return flock(fd, operation)

        response = self.partial(b"de", **{"Content-Range": "bytes 3-4/5", "Content-Length": "2"})
        with (
            mock.patch.object(fcntl, "flock", side_effect=synchronized_lock) as lock,
            mock.patch.object(urllib.request, "urlopen", return_value=response) as fetch,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            pulls = [pool.submit(self.download) for _ in range(2)]
            for pull in pulls:
                self.assertEqual(pull.result(timeout=5), self.dest)
            self.assertEqual(sum(call.args[1] == fcntl.LOCK_EX for call in lock.call_args_list), 2)
            fetch.assert_called_once()
            self.assertEqual(fetch.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(self.dest.read_bytes(), b"abcde")
        self.assertFalse(self.part.exists())


if __name__ == "__main__":
    unittest.main()
