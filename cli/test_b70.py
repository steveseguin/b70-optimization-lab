#!/usr/bin/env python3
"""Unit tests for the b70 CLI: GGUF parser, catalog, two-axis presets, downloader, and daemon routing."""
from __future__ import annotations

import contextlib
import hashlib
import io
import dataclasses
import json
import os
import shlex
import struct
import sys
import tarfile
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

CLI_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CLI_ROOT))

from b70_cli import catalog, daemon, downloader, gguf, hardware, main, planner, tokenizer  # noqa: E402


def _free_b70_report(cards: list[int]) -> hardware.DoctorReport:
    """All free cards in this fixture are B70s, so both discovery lists must agree."""
    return hardware.DoctorReport(
        os_name="Linux", glibc_version="2.35", glibc_ok=True,
        b70_count=len(cards), free_b70_cards=list(cards),
        supported_arc_count=len(cards), free_supported_arc_cards=list(cards),
    )


class TestRunEffort(unittest.TestCase):
    def test_request_effort(self):
        for level, interactive in ((None, False), ("none", False), ("low", True)):
            flags = ["run", "fixture", "--port", "8901"]
            if level is not None:
                flags += ["--reasoning-effort", level]
            if not interactive:
                flags += ["--prompt", "one"]
            args = main.build_parser().parse_args(flags)
            plan = mock.Mock(model_id="fixture", backend="b70-universal", quality_warning=None)
            worker = mock.Mock()
            worker.ctxkeeper_url.return_value = "http://127.0.0.1:8901"
            with (self.subTest(level=level), mock.patch.object(main, "_ensure_model_present"),
                  mock.patch.object(main, "build_launch_plan", return_value=plan),
                  mock.patch.object(main, "start_worker", return_value=worker),
                  mock.patch.object(main, "stop_worker") as stop,
                  mock.patch("builtins.input", side_effect=["one", "two", "/exit"]),
                  mock.patch.object(urllib.request, "urlopen") as send,
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
                send.return_value.__enter__.return_value = [
                    b'data: {"choices":[{"delta":{"content":"ok"}}]}\n', b'data: [DONE]\n',
                ]
                self.assertEqual(args.func(args), 0)
                stop.assert_called_once_with(worker)
                self.assertEqual(send.call_count, 2 if interactive else 1)
                for i, call in enumerate(send.call_args_list):
                    request = json.loads(call.args[0].data)
                    self.assertEqual(request["messages"][-1]["content"], ("one", "two")[i])
                    if level is None:
                        self.assertNotIn("reasoning_effort", request)
                    else:
                        self.assertEqual(request["reasoning_effort"], level)

    def test_no_conflicting_flags(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main.build_parser().parse_args(["run", "fixture", "--reasoning-effort", "low", "--no-thinking"])


class TestSpeechAndSessionFlags(unittest.TestCase):
    def test_managed_tts_requires_script_and_forwards_session_options(self):
        flags = ["--tts-helper", "tts:kokoro@xpu:5", "--tts-helper-idle-ttl", "2.5",
                 "--cors-origins", "http://localhost:3000", "--prefix-cache-dir", "cache",
                 "--prefix-cache-max-bytes", "10000"]
        opts = main._opts_from_args(main.build_parser().parse_args(["serve", "fixture", *flags]))
        entry = mock.Mock(engine="b70-universal", architecture="llama")
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(planner, "find_installed_universal_engine", return_value=Path(tmp))):
            serve = Path(tmp) / "serve"
            serve.mkdir()
            (serve / "universal_server.py").write_text(
                "".join(f"ap.add_argument({flag!r})\n" for flag in flags[::2]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tts_helper_server.py"):
                planner.serving_flags(entry, opts)
            remote = dataclasses.replace(opts, tts_helper="https://example.test/v1")
            self.assertEqual(planner.serving_flags(entry, remote)[1], remote.tts_helper)
            (serve / "tts_helper_server.py").touch()
            self.assertEqual(planner.serving_flags(entry, opts), flags)
            with self.assertRaisesRegex(ValueError, "prefix-cache-max-bytes"):
                planner.serving_flags(entry, dataclasses.replace(opts, prefix_cache_max_bytes=0))


class TestPullEngineOptionScope(unittest.TestCase):
    def test_model_pull_rejects_engine_only_options_before_any_lookup_or_download(self):
        for option, args in (
            ("--tarball", ["--tarball", "arcane.tar.gz"]),
            ("--force", ["--force"]),
        ):
            with self.subTest(option=option):
                stderr = io.StringIO()
                with (
                    contextlib.redirect_stderr(stderr),
                    mock.patch.object(main, "resolve_model") as resolve,
                    mock.patch.object(main, "pull_model") as pull,
                    mock.patch.object(main, "install_inkling2_release") as install,
                ):
                    self.assertEqual(main.main(["pull", "qwen4", *args]), 1)
                self.assertIn(f"Use --engine-only with {option}", stderr.getvalue())
                resolve.assert_not_called()
                pull.assert_not_called()
                install.assert_not_called()

    def test_engine_only_passes_local_tarball_and_force_to_installer(self):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(main, "pull_model") as pull,
            mock.patch.object(main, "install_inkling2_release", return_value=Path("engine")) as install,
        ):
            self.assertEqual(main.main(["pull", "--engine-only", "--tarball", "arcane.tar.gz", "--force"]), 0)
        install.assert_called_once_with(force=True, local_tarball=Path("arcane.tar.gz"))
        pull.assert_not_called()

    def test_model_only_pull_still_supports_no_engine(self):
        entry = mock.Mock(id="qwen4-35b-a3b", local_path=Path("model.gguf"))
        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(main, "resolve_model", return_value=entry) as resolve,
            mock.patch.object(main, "pull_model") as pull,
            mock.patch.object(main, "install_inkling2_release") as install,
        ):
            self.assertEqual(main.main(["pull", "qwen4", "--no-engine"]), 0)
        resolve.assert_called_once_with("qwen4")
        pull.assert_called_once_with(
            entry, models_dir=None, include_drafter=True, include_vision=False, include_engine=False
        )
        install.assert_not_called()


def _make_synthetic_gguf(
    path: Path,
    arch: str,
    name: str,
    ctx_len: int = 32768,
    file_type: int = 30,
    expert_count: int = 0,
) -> Path:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pack_str(arch)),
        ("general.name", 8, pack_str(name)),
        ("general.file_type", 4, struct.pack("<I", file_type)),
        (f"{arch}.context_length", 4, struct.pack("<I", ctx_len)),
        ("tokenizer.chat_template", 8, pack_str("{{ messages }}")),
    ]
    if expert_count > 0:
        kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", expert_count)))
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for k, t, v in kvs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", t))
            f.write(v)
    return path


class TestGGUF(unittest.TestCase):
    def test_read_synthetic_gguf(self):
        with tempfile.TemporaryDirectory() as td:
            p = _make_synthetic_gguf(Path(td) / "demo.gguf", "inkling2_loop", "Inkling-2-Mini", 515000, 30)
            meta = gguf.read_gguf_meta(p, include_chat_template=True)
            self.assertEqual(meta["architecture"], "inkling2_loop")
            self.assertEqual(meta["name"], "Inkling-2-Mini")
            self.assertEqual(meta["context_length"], 515000)
            self.assertEqual(meta["file_type_name"], "IQ4_XS")
            self.assertEqual(meta["chat_template"], "{{ messages }}")

    def test_is_auxiliary_gguf(self):
        self.assertTrue(gguf.is_auxiliary_gguf("dflash2-Inkling-2-Mini-Q8_0.gguf"))
        self.assertTrue(gguf.is_auxiliary_gguf("mmproj-BF16.gguf"))
        self.assertTrue(gguf.is_auxiliary_gguf("mtp-Qwen3.8-27B-Q8_0.gguf"))
        self.assertTrue(gguf.is_auxiliary_gguf("gemma-4-26B-A4B-it-speculator.eagle3-Q8_0.gguf"))
        self.assertTrue(gguf.is_auxiliary_gguf("gemma-4-26B-A4B-it-assistant.Q8_0.gguf"))
        self.assertFalse(gguf.is_auxiliary_gguf("Inkling-2-Mini-UD-IQ4_XS.gguf"))


class TestCatalogAndDiscovery(unittest.TestCase):
    def test_liquid_models_route_by_runtime_architecture(self):
        with tempfile.TemporaryDirectory() as td:
            models = Path(td)
            for arch in ("lfm1", "lfm2", "lfm2moe", "lfm3"):
                _make_synthetic_gguf(models / f"example-{arch}.gguf", arch, f"Example {arch}")
            discovered = {entry.id: entry for entry in catalog.discover_models(extra_dirs=[models])}
            for arch, tier, engine in (
                ("lfm1", 2, "llama-server"),
                ("lfm2", 1, "b70-universal"),
                ("lfm2moe", 1, "b70-universal"),
                ("lfm3", 1, "b70-universal"),
            ):
                model_id = f"example-{arch}"
                with self.subTest(arch=arch):
                    for entry in (discovered[model_id], catalog.resolve_model(str(models / f"{model_id}.gguf"))):
                        self.assertEqual((entry.architecture, entry.tier, entry.engine), (arch, tier, engine))
                        self.assertEqual(planner._select_adapter(entry).name, engine)

    def test_local_gguf_uses_filename_for_snapshot_name(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            snapshot = _make_synthetic_gguf(root / "local-lfm-Q8_0.gguf", "lfm2", "aB01234567" * 4)
            named = _make_synthetic_gguf(root / "other.gguf", "lfm2", "Liquid 2.6B")
            entries = {e.local_path: e for e in catalog.discover_models(extra_dirs=[root])}
            for path, expected in ((snapshot, snapshot.stem), (named, "Liquid 2.6B")):
                self.assertEqual(catalog.resolve_model(str(path)).name, expected)
                self.assertEqual(entries[str(path)].name, expected)

    def test_discover_pins_tier1_and_finds_tier2_gguf(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _make_synthetic_gguf(d / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2_loop", "Inkling-2-Mini")
            _make_synthetic_gguf(d / "dflash2-Inkling-2-Mini-Q8_0.gguf", "inkling2_draft", "DFlash2")
            _make_synthetic_gguf(d / "custom-llama-8b.gguf", "llama", "Custom Llama 8B")
            _make_synthetic_gguf(d / "custom-gemma4-12b.gguf", "gemma4", "Custom Gemma4 12B")
            _make_synthetic_gguf(d / "custom-gemma4-moe.gguf", "gemma4", "Custom Gemma4 MoE", expert_count=128)
            _make_synthetic_gguf(d / "custom-llama-moe.gguf", "llama", "Custom Llama MoE", expert_count=8)
            _make_synthetic_gguf(d / "custom-qwen35-9b.gguf", "qwen35", "Custom Qwen3.5 9B")

            entries = catalog.discover_models(extra_dirs=[d])
            self.assertEqual(entries[0].id, "inkling-2-mini")
            self.assertEqual(entries[0].tier, 1)
            self.assertTrue(entries[0].local_path and entries[0].local_path.endswith("Inkling-2-Mini-UD-IQ4_XS.gguf"))
            self.assertTrue(entries[0].drafter_path and entries[0].drafter_path.endswith("dflash2-Inkling-2-Mini-Q8_0.gguf"))

            for cid, expected_arch in (("custom-llama-8b", "llama"), ("custom-gemma4-12b", "gemma4"),
                                       ("custom-gemma4-moe", "gemma4"), ("custom-qwen35-9b", "qwen35")):
                custom = next((e for e in entries if e.id == cid), None)
                self.assertIsNotNone(custom)
                self.assertEqual(custom.tier, 1)
                self.assertEqual(custom.engine, "b70-universal")
                self.assertEqual(custom.architecture, expected_arch)

            t2 = next((e for e in entries if e.id == "custom-llama-moe"), None)
            self.assertIsNotNone(t2)
            self.assertEqual(t2.tier, 2)
            self.assertEqual(t2.engine, "llama-server")

            # Direct path resolution
            direct = catalog.resolve_model(str(d / "custom-llama-8b.gguf"))
            self.assertEqual(direct.engine, "b70-universal")
            direct_g4 = catalog.resolve_model(str(d / "custom-gemma4-12b.gguf"))
            self.assertEqual(direct_g4.engine, "b70-universal")
            direct_moe = catalog.resolve_model(str(d / "custom-llama-moe.gguf"))
            self.assertEqual(direct_moe.engine, "llama-server")


class TestServingFlags(unittest.TestCase):
    flags = ["--tool-dialect", "generic_json", "--strict-params"]

    def test_run_plan_forwards_supported_flags_and_preserves_legacy_defaults(self):
        parser = main.build_parser()
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td)
            entry = catalog.resolve_model(str(_make_synthetic_gguf(bundle / "model.gguf", "lfm3", "LFM3")))
            script = bundle / "serve" / "universal_server.py"
            script.parent.mkdir()
            script.write_text("p.add_argument('--tool-dialect')\np.add_argument('--strict-params')\n")
            opts = main._opts_from_args(parser.parse_args(["run", entry.id, *self.flags]))
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle):
                plan = planner.build_launch_plan(entry, opts, free_cards=[0])
                self.assertEqual(plan.command[-3:], self.flags)
                script.write_text("# Older bundle mentions --tool-dialect only in a comment.\n")
                with self.assertRaisesRegex(ValueError, "--tool-dialect"):
                    planner.build_launch_plan(entry, opts, free_cards=[0])
                with self.assertRaisesRegex(ValueError, "--strict-params"):
                    planner.build_launch_plan(entry, planner.LaunchOptions(strict_params=True), free_cards=[0])
                plan = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])
                self.assertNotIn("--tool-dialect", plan.command)
                self.assertNotIn("--strict-params", plan.command)

    def test_foreground_detached_and_load_forward_the_same_options(self):
        with (tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"B70_HOME": home}),
              mock.patch.object(main, "_ensure_model_present", return_value=mock.Mock(id="fixture")),
              mock.patch("sys.stdout"), mock.patch.object(main, "_http_json", return_value={}) as http,
              mock.patch.object(main, "run_daemon", return_value=0) as run):
            self.assertEqual(main.main(["serve", "fixture", *self.flags]), 0)
            initial = run.call_args.kwargs["initial_load"]
            self.assertEqual((initial["tool_dialect"], initial["strict_params"]), ("generic_json", True))
            with mock.patch.object(main.subprocess, "Popen") as popen:
                popen.return_value.poll.return_value = None
                http.return_value = {"active": {"model": "fixture", "backend": "b70-universal",
                                                "topology": "1x", "fidelity_badge": "LOSSLESS"}}
                self.assertEqual(main.main(["serve", "fixture", "-d", *self.flags]), 0)
                child = popen.call_args.args[0]
                i = child.index("--tool-dialect")
                self.assertEqual(child[i:i + 3], self.flags)
            for command in ("load", "switch"):
                self.assertEqual(main.main([command, "fixture", *self.flags]), 0)
                payload = http.call_args.kwargs["payload"]
                self.assertEqual((payload["tool_dialect"], payload["strict_params"]), ("generic_json", True))
            with mock.patch("sys.stderr"):
                self.assertEqual(main.main(["serve", *self.flags]), 1)
            run.assert_called_once()

    def test_daemon_rejects_legacy_bundle_before_unloading_active_slot(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td)
            entry = catalog.resolve_model(str(_make_synthetic_gguf(bundle / "model.gguf", "lfm3", "LFM3")))
            ctrl = daemon.DaemonController(host="127.0.0.1", port=18099)
            current = mock.Mock()
            ctrl.slots["current"] = current
            with (mock.patch.object(daemon, "resolve_model", return_value=entry),
                  mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle),
                  mock.patch.object(daemon, "stop_worker") as stop,
                  mock.patch.object(daemon, "run_doctor") as doctor):
                for flags, error in [({"tool_dialect": "off"}, "--tool-dialect"),
                                     ({"strict_params": True}, "--strict-params"),
                                     ({"strict_params": "false"}, "Invalid")]:
                    with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, error):
                        ctrl.load_model({"model": entry.id, **flags})
                self.assertIs(ctrl.slots["current"], current)
                stop.assert_not_called()
                doctor.assert_not_called()

    def test_native_muse_atem_and_deepseek_dsml_dialect_overrides_and_wrapper_capability_checks(self):
        """#684: expose muse_atem and deepseek_dsml in CLI/planner and capability-check actual wrapper choices."""
        parser = main.build_parser()
        self.assertIn("muse_atem", planner.TOOL_DIALECTS)
        self.assertIn("deepseek_dsml", planner.TOOL_DIALECTS)
        real_server = Path(__file__).resolve().parents[1] / "arcane" / "serve" / "universal_server.py"
        self.assertTrue(real_server.is_file())

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td)
            entry = catalog.resolve_model(str(_make_synthetic_gguf(bundle / "model.gguf", "lfm3", "LFM3")))
            script = bundle / "serve" / "universal_server.py"
            script.parent.mkdir()

            # 1. Current real universal_server.py wrapper supports muse_atem, deepseek_dsml, generic_json, off, auto.
            script.write_text(real_server.read_text(encoding="utf-8"), encoding="utf-8")
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle):
                for dialect in ("muse_atem", "deepseek_dsml", "generic_json", "off"):
                    opts = main._opts_from_args(parser.parse_args(["run", entry.id, "--tool-dialect", dialect]))
                    plan = planner.build_launch_plan(entry, opts, free_cards=[0])
                    i = plan.command.index("--tool-dialect")
                    self.assertEqual(plan.command[i:i + 2], ["--tool-dialect", dialect])
                # Default auto omits --tool-dialect.
                auto_opts = main._opts_from_args(parser.parse_args(["run", entry.id]))
                self.assertEqual(auto_opts.tool_dialect, "auto")
                auto_plan = planner.build_launch_plan(entry, auto_opts, free_cards=[0])
                self.assertNotIn("--tool-dialect", auto_plan.command)

            # 2. Older wrapper missing BOTH muse_atem and deepseek_dsml rejects them before model load.
            script.write_text(
                'TOOL_DIALECT_CHOICES = ("auto", "chatml_qwen", "gemma4", "inkling2", "lfm3",\n'
                '                        "mistral_deepseek", "generic_json", "off")\n'
                'ap.add_argument("--tool-dialect", choices=TOOL_DIALECT_CHOICES, default="auto")\n',
                encoding="utf-8",
            )
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle):
                for missing in ("muse_atem", "deepseek_dsml"):
                    with self.assertRaisesRegex(ValueError, missing):
                        planner.build_launch_plan(entry, planner.LaunchOptions(tool_dialect=missing), free_cards=[0])
                for ok_dialect in ("generic_json", "off"):
                    plan = planner.build_launch_plan(entry, planner.LaunchOptions(tool_dialect=ok_dialect), free_cards=[0])
                    self.assertIn(ok_dialect, plan.command)
                # Daemon rejects unsupported dialect before unloading active slot.
                ctrl = daemon.DaemonController(host="127.0.0.1", port=18099)
                active = mock.Mock()
                ctrl.slots["current"] = active
                with (mock.patch.object(daemon, "resolve_model", return_value=entry),
                      mock.patch.object(daemon, "stop_worker") as stop):
                    with self.assertRaisesRegex(ValueError, "deepseek_dsml"):
                        ctrl.load_model({"model": entry.id, "tool_dialect": "deepseek_dsml"})
                    self.assertIs(ctrl.slots["current"], active)
                    stop.assert_not_called()

            # 3. Older wrapper having muse_atem but missing deepseek_dsml accepts muse_atem and rejects deepseek_dsml.
            script.write_text(
                'TOOL_DIALECT_CHOICES = ("auto", "chatml_qwen", "gemma4", "inkling2", "lfm3",\n'
                '                        "muse_atem", "mistral_deepseek", "generic_json", "off")\n'
                'ap.add_argument("--tool-dialect", choices=TOOL_DIALECT_CHOICES, default="auto")\n',
                encoding="utf-8",
            )
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle):
                plan_muse = planner.build_launch_plan(entry, planner.LaunchOptions(tool_dialect="muse_atem"), free_cards=[0])
                self.assertIn("muse_atem", plan_muse.command)
                with self.assertRaisesRegex(ValueError, "deepseek_dsml"):
                    planner.build_launch_plan(entry, planner.LaunchOptions(tool_dialect="deepseek_dsml"), free_cards=[0])

            # 4. Legacy flag-only fixture (no choices=) rejects newer native dialects muse_atem/deepseek_dsml
            #    while preserving generic_json/off backward compatibility.
            script.write_text('ap.add_argument("--tool-dialect")\n', encoding="utf-8")
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle):
                for newer in ("muse_atem", "deepseek_dsml"):
                    with self.assertRaisesRegex(ValueError, newer):
                        planner.build_launch_plan(entry, planner.LaunchOptions(tool_dialect=newer), free_cards=[0])
                for legacy in ("generic_json", "off"):
                    plan = planner.build_launch_plan(entry, planner.LaunchOptions(tool_dialect=legacy), free_cards=[0])
                    self.assertIn(legacy, plan.command)

            # 5. Invalid values rejected cleanly by both argparse and programmatic planner.
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(["run", entry.id, "--tool-dialect", "not_a_real_dialect"])
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=bundle):
                with self.assertRaisesRegex(ValueError, "Invalid tool dialect"):
                    planner.build_launch_plan(entry, planner.LaunchOptions(tool_dialect="not_a_real_dialect"), free_cards=[0])

        # 6. CLI serve/load/switch payload pass-through for muse_atem and deepseek_dsml.
        for dialect in ("muse_atem", "deepseek_dsml"):
            with (tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"B70_HOME": home}),
                  mock.patch.object(main, "_ensure_model_present", return_value=mock.Mock(id="fixture")),
                  mock.patch("sys.stdout"), mock.patch.object(main, "_http_json", return_value={}) as http,
                  mock.patch.object(main, "run_daemon", return_value=0) as run):
                self.assertEqual(main.main(["serve", "fixture", "--tool-dialect", dialect]), 0)
                self.assertEqual(run.call_args.kwargs["initial_load"]["tool_dialect"], dialect)
                for command in ("load", "switch"):
                    self.assertEqual(main.main([command, "fixture", "--tool-dialect", dialect]), 0)
                    self.assertEqual(http.call_args.kwargs["payload"]["tool_dialect"], dialect)


class TestPlannerTwoAxisPresets(unittest.TestCase):
    def test_lfm3_concurrent_preset_uses_replicas_not_wide_slots(self):
        with tempfile.TemporaryDirectory() as td:
            engine_dir = Path(td)
            model = _make_synthetic_gguf(engine_dir / "model.gguf", "lfm3", "LFM3")
            entry = catalog.resolve_model(str(model))
            cases = (
                (planner.LaunchOptions(profile="concurrent"), 1),
                (planner.LaunchOptions(profile="concurrent", replicas=2), 2),
                (planner.LaunchOptions(profile="concurrent", replica_cards="0;1"), 2),
                (planner.LaunchOptions(profile="concurrent", slots=1), 1),
                (planner.LaunchOptions(profile="single"), 1),
            )
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=engine_dir):
                for opts, expected in cases:
                    with self.subTest(opts=opts):
                        plan = planner.build_launch_plan(entry, opts, free_cards=[0, 1])
                        self.assertNotIn("--slots", plan.command)
                        self.assertEqual(plan.concurrency, expected)
                        self.assertEqual(len(plan.cards), expected)

    def test_parse_ctx_size(self):
        self.assertEqual(planner.parse_ctx_size("8k"), 8192)
        self.assertEqual(planner.parse_ctx_size("64k"), 65536)
        self.assertEqual(planner.parse_ctx_size("515k"), 515000)
        self.assertEqual(planner.parse_ctx_size("1m"), 1048576)
        self.assertEqual(planner.parse_ctx_size("2m"), 2097152)

    def test_inkling2_quality_honest_fallback_and_profiles(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            home = td_path / "b70home"
            eng = home / "engines" / "inkling2-win48-bmg_g31-ubuntu2404-x86_64"
            (eng / "bin").mkdir(parents=True)
            (eng / "scripts").mkdir(parents=True)
            for b in ("ink_run", "ink_run_multi", "tokhelper"):
                (eng / "bin" / b).write_bytes(b"fake")
            (eng / "server.py").write_text("# fake", encoding="utf-8")
            (eng / "scripts" / "on-card.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (eng / "manifest.json").write_text(
                json.dumps({
                    "format": "b70-engine-release-v1",
                    "version": "win48",
                    "qualities": {
                        "lossless": {"supported": True, "default": True},
                        "balanced": {"supported": False, "fallback": "lossless"},
                        "speed": {"supported": False, "fallback": "lossless"},
                    },
                }),
                encoding="utf-8",
            )
            gguf_path = _make_synthetic_gguf(td_path / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2_loop", "Inkling")
            entry = catalog.ModelEntry(
                id="inkling-2-mini",
                name="Inkling",
                tier=1,
                engine="inkling2",
                architecture="inkling2_loop",
                local_path=str(gguf_path),
            )

            with mock.patch.dict(os.environ, {"B70_HOME": str(home), "B70_ENGINE_DIR": str(eng)}):
                with mock.patch.object(planner, "find_server_python", return_value=sys.executable):
                    # 1. Balanced falls back honestly to lossless with warning
                    plan_bal = planner.build_launch_plan(
                        entry,
                        planner.LaunchOptions(quality="balanced", profile="single", gpus=4),
                        free_cards=[0, 1, 2, 3],
                    )
                    self.assertEqual(plan_bal.effective_quality, "lossless")
                    self.assertIsNotNone(plan_bal.quality_warning)
                    self.assertEqual(plan_bal.cards, [0, 1, 2, 3])
                    self.assertIn("TP=4", plan_bal.topology_label)
                    cfg = json.loads(Path(plan_bal.temp_files[0]).read_text())
                    self.assertTrue(cfg["tp4"])
                    Path(plan_bal.temp_files[0]).unlink(missing_ok=True)

                    # 2. Strict quality rejects unsupported balanced
                    with self.assertRaises(ValueError):
                        planner.build_launch_plan(
                            entry,
                            planner.LaunchOptions(quality="balanced", strict_quality=True),
                            free_cards=[0],
                        )

                    # 3. Concurrent profile wires ink_run_multi + INK_RING9=auto + c=32
                    plan_conc = planner.build_launch_plan(
                        entry,
                        planner.LaunchOptions(profile="concurrent", concurrency=32, ctx_per_session=8192, gpus=2),
                        free_cards=[0, 1],
                    )
                    cfg_c = json.loads(Path(plan_conc.temp_files[0]).read_text())
                    self.assertEqual(cfg_c["seqs_per_card"], 16)
                    self.assertEqual(cfg_c["seq_ctx"], 8192)
                    self.assertEqual(cfg_c["ctx_tiers"], [8192])
                    self.assertEqual(cfg_c["engine_env"]["INK_RING9"], "auto")
                    Path(plan_conc.temp_files[0]).unlink(missing_ok=True)

                    # 4. Opt-in ctxkeeper wires proxy sidecar cleanly
                    fake_ck = td_path / "ctxkeeper.py"
                    fake_ck.write_text("# ck", encoding="utf-8")
                    with mock.patch.object(planner, "find_ctxkeeper", return_value=str(fake_ck)):
                        plan_ck = planner.build_launch_plan(
                            entry,
                            planner.LaunchOptions(port=8001, ctxkeeper=True, ctxkeeper_budget=16384),
                            free_cards=[0],
                        )
                        self.assertIsNotNone(plan_ck.ctxkeeper_command)
                        self.assertEqual(plan_ck.ctxkeeper_port, 8101)
                        self.assertIn("--budget", plan_ck.ctxkeeper_command)
                        self.assertIn("16384", plan_ck.ctxkeeper_command)
                        Path(plan_ck.temp_files[0]).unlink(missing_ok=True)

    def test_tier2_llama_server_quality_kv_flags(self):
        with tempfile.TemporaryDirectory() as td:
            p = _make_synthetic_gguf(Path(td) / "model.gguf", "gemma4", "Gemma 4")
            entry = catalog.ModelEntry(
                id="gemma-4",
                name="Gemma 4",
                tier=2,
                engine="llama-server",
                architecture="gemma4",
                local_path=str(p),
            )
            with mock.patch.object(planner, "find_llama_server", return_value="/usr/bin/llama-server"):
                for q, kv in (("lossless", "f16"), ("balanced", "q8_0"), ("speed", "q4_0")):
                    pl = planner.build_launch_plan(entry, planner.LaunchOptions(quality=q), free_cards=[0])
                    self.assertEqual(pl.effective_quality, q)
                    self.assertIn("-ctk", pl.command)
                    self.assertEqual(pl.command[pl.command.index("-ctk") + 1], kv)
                    self.assertEqual(pl.command[pl.command.index("-ctv") + 1], kv)

    def test_b70_universal_adapter_quality_and_routing(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eng = td_p / "b70-universal-v0.1"
            (eng / "bin").mkdir(parents=True)
            (eng / "serve").mkdir(parents=True)
            (eng / "scripts").mkdir(parents=True)
            (eng / "bin" / "b70_engine").write_text("", encoding="utf-8")
            (eng / "bin" / "tokhelper").write_text("", encoding="utf-8")
            (eng / "serve" / "universal_server.py").write_text("", encoding="utf-8")
            (eng / "scripts" / "on-card.sh").write_text("", encoding="utf-8")

            for arch in ("llama", "qwen2", "qwen3", "phi3", "gemma4", "qwen35"):
                p = _make_synthetic_gguf(td_p / f"{arch}.gguf", arch, f"Test {arch}")
                entry = catalog.resolve_model(str(p))
                self.assertEqual(entry.engine, "b70-universal")
                self.assertEqual(entry.tier, 1)
                with mock.patch.object(planner, "find_installed_universal_engine", return_value=eng):
                    pl_lossless = planner.build_launch_plan(entry, planner.LaunchOptions(quality="lossless"), free_cards=[4])
                    self.assertEqual(pl_lossless.backend, "b70-universal")
                    self.assertEqual(pl_lossless.effective_quality, "lossless")
                    self.assertEqual(pl_lossless.command[pl_lossless.command.index("--kv") + 1], "f16")
                    self.assertIn("LOSSLESS", pl_lossless.fidelity_badge)

                    pl_bal = planner.build_launch_plan(entry, planner.LaunchOptions(quality="balanced"), free_cards=[4])
                    self.assertEqual(pl_bal.effective_quality, "balanced")
                    self.assertEqual(pl_bal.command[pl_bal.command.index("--kv") + 1], "q8")
                    self.assertIn("BALANCED", pl_bal.fidelity_badge)

                    if arch in catalog.B70_UNIVERSAL_TP_ARCHS:
                        pl_tp2 = planner.build_launch_plan(entry, planner.LaunchOptions(gpus=2), free_cards=[4, 5])
                        self.assertEqual(pl_tp2.cards, [4, 5])
                        self.assertIn("--cards", pl_tp2.command)
                        self.assertEqual(pl_tp2.command[pl_tp2.command.index("--cards") + 1], "4,5")
                        self.assertIn("TP=2", pl_tp2.topology_label)

                    with self.assertRaises(ValueError):
                        planner.build_launch_plan(
                            entry,
                            planner.LaunchOptions(quality="speed", strict_quality=True),
                            free_cards=[4],
                        )

            # qwen4exp supports all three first-class Arcane modes: lossless, balanced, speed!
            p_q4 = _make_synthetic_gguf(td_p / "qwen4.gguf", "qwen4exp", "Test Qwen4")
            entry_q4 = catalog.resolve_model(str(p_q4))
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=eng):
                pl_q4_spd = planner.build_launch_plan(
                    entry_q4,
                    planner.LaunchOptions(quality="speed", strict_quality=True),
                    free_cards=[4],
                )
                self.assertEqual(pl_q4_spd.effective_quality, "speed")
                self.assertEqual(pl_q4_spd.command[pl_q4_spd.command.index("--mode") + 1], "speed")
                self.assertEqual(pl_q4_spd.command[pl_q4_spd.command.index("--kv") + 1], "q8")
                self.assertIn("SPEED", pl_q4_spd.fidelity_badge)
                self.assertIsNone(pl_q4_spd.quality_warning)

                # Legacy v0.9 server with --model/--model-name but without --mode must NOT receive --mode
                (eng / "serve" / "universal_server.py").write_text(
                    'ap.add_argument("--model", required=True)\nap.add_argument("--model-name")\n',
                    encoding="utf-8",
                )
                pl_legacy = planner.build_launch_plan(
                    entry_q4,
                    planner.LaunchOptions(quality="lossless"),
                    free_cards=[4],
                )
                self.assertNotIn("--mode", pl_legacy.command)


class TestDownloaderAndReleaseInstall(unittest.TestCase):
    def test_qwen4_pulls_both_pinned_shards_but_opens_only_the_first(self):
        entry = next(e for e in catalog.built_in_catalog() if e.id == "qwen4-35b-a3b")
        origin = (
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"
            "85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/"
        )
        calls = []

        def fake_download(url, dest, expected_sha256, headers):
            calls.append((url, dest, expected_sha256))
            dest.write_bytes(b"x" * (1 + len(calls)))
            return dest

        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            downloader, "download_file", side_effect=fake_download
        ):
            downloader.pull_model(entry, models_dir=Path(td), include_engine=False)
            self.assertEqual(len(calls), 2)
            for index, (url, dest, sha) in enumerate(calls, start=1):
                name = f"Qwen4-35B-A3B-UD-Q4_K_XL-{index:05d}-of-00002.gguf"
                self.assertEqual(url, origin + name + "?download=true")
                self.assertEqual(dest, Path(td) / "unsloth--Qwen4-35B-A3B-GGUF" / name)
                self.assertRegex(sha, r"^[0-9a-f]{64}$")
            self.assertEqual(entry.local_path, str(calls[0][1]))
            self.assertEqual(entry.size_bytes, 5)

    def test_qwen4_discovery_resumes_incomplete_shard_sets(self):
        with tempfile.TemporaryDirectory() as td:
            early, late = Path(td) / "a", Path(td) / "z"
            early.mkdir()
            late.mkdir()
            real_catalog = catalog.built_in_catalog
            qwen4 = next(e for e in real_catalog() if e.id == "qwen4-35b-a3b")
            primary, second = [f for f in qwen4.files if f.role in ("main", "shard")]
            first = _make_synthetic_gguf(early / primary.filename, "qwen4exp", "Synthetic Qwen4")
            later_first = late / primary.filename
            later_first.write_bytes(first.read_bytes())
            other_second = late / second.filename
            # Only filenames are shared with the real artifact; use small fixture sizes.
            payload = b"tiny shard"

            def fixture_catalog():
                entries = real_catalog()
                item = next(e for e in entries if e.id == qwen4.id)
                item.files[0].bytes_size = first.stat().st_size
                item.files[1].bytes_size = len(payload)
                return entries

            with (
                mock.patch.object(catalog, "get_model_search_dirs", return_value=[early, late]),
                mock.patch.object(catalog, "built_in_catalog", side_effect=fixture_catalog),
                mock.patch.object(main, "pull_model", side_effect=lambda entry: entry) as pull,
            ):
                for variant in ("absent", "part", "wrong-size", "other-root"):
                    with self.subTest(variant=variant):
                        if variant == "part":
                            (early / (second.filename + ".part")).write_bytes(payload)
                        elif variant == "wrong-size":
                            (early / second.filename).write_bytes(b"short")
                        elif variant == "other-root":
                            (early / second.filename).unlink()
                            later_first.unlink()
                            other_second.write_bytes(payload)
                        pull.reset_mock()
                        self.assertIsNone(main._ensure_model_present("qwen4", yes=True).local_path)
                        pull.assert_called_once()
                        entries = catalog.discover_models()
                        self.assertFalse(any(entry.local_path for entry in entries))

                # A complete set must beat a later-sorted incomplete copy.
                other_second.unlink()
                later_first.write_bytes(first.read_bytes())
                (early / second.filename).write_bytes(payload)
                pull.reset_mock()
                entry = main._ensure_model_present("qwen4", yes=True)
                pull.assert_not_called()
                self.assertEqual(entry.local_path, str(first))
                self.assertEqual(entry.size_bytes, first.stat().st_size + len(payload))

    def test_resumable_download_and_sha256(self):
        payload = b"0123456789abcdef" * 4096
        expected = hashlib.sha256(payload).hexdigest()

        class RangeHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    part = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(part)))
                    self.end_headers()
                    self.wfile.write(part)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        srv = HTTPServer(("127.0.0.1", 0), RangeHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "blob.bin"
                # Seed half-downloaded .part file to test resume
                dest.with_name("blob.bin.part").write_bytes(payload[: len(payload) // 2])
                downloader.download_file(
                    f"http://127.0.0.1:{srv.server_port}/blob.bin",
                    dest,
                    expected_sha256=expected,
                    progress_cb=lambda d, tot: None,
                )
                self.assertEqual(dest.read_bytes(), payload)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_interrupted_download_without_hash_remains_resumable(self):
        payload = b"0123456789abcdef" * 4096
        offsets = []

        class InterruptedHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                start = int(rng.removeprefix("bytes=").removesuffix("-")) if rng else 0
                offsets.append(start)
                self.send_response(206 if rng else 200)
                if rng:
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(payload) - start))
                self.end_headers()
                # Model two dropped connections, one on a fresh request and one on a resume.
                end = min(start + len(payload) // 3, len(payload)) if len(offsets) <= 2 else len(payload)
                self.wfile.write(payload[start:end])

        srv = HTTPServer(("127.0.0.1", 0), InterruptedHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                dest = Path(td) / "blob.bin"
                part = dest.with_suffix(".bin.part")
                url = f"http://127.0.0.1:{srv.server_port}/blob.bin"
                for count in (1, 2):
                    with self.assertRaisesRegex(OSError, "Incomplete download"):
                        downloader.download_file(url, dest, progress_cb=lambda d, tot: None)
                    self.assertFalse(dest.exists())
                    self.assertEqual(part.read_bytes(), payload[:count * (len(payload) // 3)])
                self.assertEqual(downloader.download_file(url, dest, progress_cb=lambda d, tot: None), dest)
                self.assertEqual(dest.read_bytes(), payload)
                self.assertFalse(part.exists())
                self.assertEqual(offsets, [0, len(payload) // 3, 2 * (len(payload) // 3)])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join()

    def test_pinned_universal_repair_requires_server_and_preserves_old_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "home"
            release = catalog.B70_RUNTIME_RELEASE
            name = release["asset_name"].removesuffix(".tar.gz")
            old = home / "engines" / name
            stage = root / name
            for tree in (old, stage):
                (tree / "bin").mkdir(parents=True)
                binary = downloader.executable(tree / "bin" / "b70_engine")
                binary.write_bytes(b"fake engine")
                (tree / "manifest.json").write_text(json.dumps({"binaries": {"engine": {
                    "path": binary.relative_to(tree).as_posix(),
                    "sha256": hashlib.sha256(b"fake engine").hexdigest(),
                }}}), encoding="utf-8")
            marker = old / "old-tree"
            marker.touch()
            archive = root / "fixture.tar.gz"

            def fake_download(url, dest, expected_sha256):
                self.assertEqual(url, release["asset_url"])
                self.assertEqual(expected_sha256, release["asset_sha256"])
                dest.write_bytes(archive.read_bytes())

            with (
                mock.patch.dict(os.environ, {"B70_HOME": str(home)}, clear=True),
                mock.patch.object(downloader, "WINDOWS", False),
                mock.patch.object(downloader, "download_file", side_effect=fake_download) as download,
            ):
                self.assertIsNone(downloader.find_installed_universal_engine())
                with tarfile.open(archive, "w:gz") as tf:
                    tf.add(stage, arcname=name)
                with self.assertRaisesRegex(ValueError, "serve/universal_server.py"):
                    downloader.install_inkling2_release()
                self.assertTrue(marker.is_file())
                download.assert_called_once()
                download.reset_mock()

                (stage / "serve").mkdir()
                (stage / "serve" / "universal_server.py").write_text("# fixture server", encoding="utf-8")
                with tarfile.open(archive, "w:gz") as tf:
                    tf.add(stage, arcname=name)
                self.assertEqual(downloader.install_inkling2_release(), old)
                self.assertFalse(marker.exists())
                self.assertEqual(downloader.find_installed_universal_engine(), old)
                download.assert_called_once()
                download.reset_mock()
                self.assertEqual(downloader.install_universal_release(), old)
                download.assert_not_called()

    def test_install_inkling2_release_from_local_tarball(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pkg = "inkling2-test-bmg_g31-ubuntu2404-x86_64"
            stage = td_p / "stage" / pkg
            (stage / "bin").mkdir(parents=True)
            bin_data = b"ELF-mock-binary"
            (stage / "bin" / "ink_run").write_bytes(bin_data)
            (stage / "server.py").write_text("# server\n", encoding="utf-8")
            (stage / "manifest.json").write_text(
                json.dumps({
                    "format": "b70-engine-release-v1",
                    "binaries": {
                        "single": {"path": "bin/ink_run", "sha256": hashlib.sha256(bin_data).hexdigest()}
                    },
                }),
                encoding="utf-8",
            )
            tb = td_p / f"{pkg}.tar.gz"
            with tarfile.open(tb, "w:gz") as tf:
                tf.add(stage, arcname=pkg)

            home = td_p / "home"
            with mock.patch.dict(os.environ, {"B70_HOME": str(home)}):
                installed = downloader.install_inkling2_release(
                    release={"tag": "test", "asset_name": tb.name, "asset_url": ""},
                    local_tarball=tb,
                )
                self.assertTrue((installed / "bin" / "ink_run").is_file())
                self.assertTrue((installed / "manifest.json").is_file())


class TestDaemonControlPlane(unittest.TestCase):
    def test_admin_status_and_catalog_endpoints(self):
        port = planner.pick_free_port("127.0.0.1")
        ctrl = daemon.DaemonController(host="127.0.0.1", port=port)
        srv = daemon.ThreadingHTTPServer(("127.0.0.1", port), daemon.make_handler(ctrl))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/admin/status", timeout=5) as r:
                st = json.loads(r.read().decode())
                self.assertEqual(st["status"], "ok")
                self.assertIsNone(st["active"])
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/admin/catalog", timeout=5) as r:
                cat = json.loads(r.read().decode())
                self.assertTrue(any(m["id"] == "inkling-2-mini" for m in cat["models"]))
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/admin/stats", timeout=5) as r:
                stats = json.loads(r.read().decode())
                self.assertEqual(stats["status"], "ok")
                self.assertIn("metrics", stats)
                self.assertEqual(stats["metrics"]["requests_total"], 0)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ui", timeout=5) as r:
                html = r.read().decode()
                self.assertIn("b70d Live Dashboard", html)
                self.assertIn("/admin/stats?stream=1", html)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                ml = json.loads(r.read().decode())
                self.assertEqual(ml["object"], "list")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                h = json.loads(r.read().decode())
                self.assertEqual(h["status"], "idle")
            payload = {"model": "fixture", "xeh": "auto", "prefill_borrow": False}
            with mock.patch.object(ctrl, "load_model", return_value={}) as load:
                main._http_json(f"http://127.0.0.1:{port}/admin/load", payload=payload, timeout=5)
                load.assert_called_once_with(payload)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_daemon_and_helper_servers_request_queue_size_at_least_256(self):
        self.assertGreaterEqual(daemon.ThreadingHTTPServer.request_queue_size, 256)
        self.assertGreaterEqual(daemon._IPv6HTTPServer.request_queue_size, 256)
        serve_dir = str(Path(__file__).resolve().parents[1] / "arcane" / "serve")
        added = serve_dir not in sys.path
        if added:
            sys.path.insert(0, serve_dir)
        try:
            import audio_helper_server  # noqa: PLC0415
            import tts_helper_server  # noqa: PLC0415
        finally:
            if added:
                sys.path.remove(serve_dir)
        self.assertGreaterEqual(audio_helper_server.ThreadingHTTPServer.request_queue_size, 256)
        self.assertGreaterEqual(tts_helper_server.ThreadingHTTPServer.request_queue_size, 256)

    def test_daemon_unstaggered_64_thread_simultaneous_burst(self):
        import http.client  # noqa: PLC0415

        ctrl = daemon.DaemonController(host="127.0.0.1", port=0)
        srv = daemon.ThreadingHTTPServer(("127.0.0.1", 0), daemon.make_handler(ctrl))
        srv.daemon_threads = True
        port = srv.server_address[1]
        ctrl.port = port
        server_thread = threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        server_thread.start()
        n_clients = 64
        barrier = threading.Barrier(n_clients)
        results: list[tuple[int, str | None]] = [(0, "not-run")] * n_clients

        def worker(idx: int) -> None:
            conn = None
            try:
                barrier.wait(timeout=10.0)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                results[idx] = (resp.status, body.get("status"))
            except Exception as exc:
                results[idx] = (-1, f"{type(exc).__name__}: {exc}")
            finally:
                if conn is not None:
                    conn.close()

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n_clients)]
        try:
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=20.0)
            self.assertEqual(len(results), n_clients)
            failures = [(i, res) for i, res in enumerate(results) if res != (200, "idle")]
            self.assertEqual(failures, [], f"64-thread simultaneous burst had failures: {failures[:8]}")
        finally:
            srv.shutdown()
            srv.server_close()
            server_thread.join(timeout=5.0)

    def test_multi_slot_least_busy_routing(self):
        ctrl = daemon.DaemonController(host="127.0.0.1", port=18099)

        class FakeProc:
            pid = 12345
            def poll(self):
                return None

        def mk_slot(slot_name, model_id, port, in_flight=0):
            plan = planner.LaunchPlan(
                model_id=model_id, model_path="/tmp/m.gguf", backend="inkling2", tier=1,
                effective_quality="lossless", requested_quality="lossless", fidelity_badge="LOSSLESS",
                quality_warning=None, profile="single", cards=[5], topology_label="1xB70",
                ctx=65536, concurrency=1, host="127.0.0.1", port=port, command=[], env={}, cwd="/tmp",
            )
            h = planner.WorkerHandle(plan=plan, process=FakeProc(), log_path=Path("/tmp/x.log"), started_at=0.0)
            return daemon.ManagedSlot(name=slot_name, handle=h, in_flight=in_flight)

        ctrl.slots["slot-a"] = mk_slot("slot-a", "inkling-2-mini", 19001, in_flight=3)
        ctrl.slots["slot-b"] = mk_slot("slot-b", "inkling-2-mini", 19002, in_flight=0)
        ctrl.slots["qwen-slot"] = mk_slot("qwen-slot", "qwen3-14b", 19003, in_flight=0)
        ctrl.primary_slot = "slot-a"

        # Exact alias routes directly
        self.assertEqual(ctrl.route_slot("slot-a").name, "slot-a")
        self.assertEqual(ctrl.route_slot("qwen-slot").name, "qwen-slot")
        # Shared model_id routes to least-busy replica (slot-b has in_flight=0 < 3)
        self.assertEqual(ctrl.route_slot("inkling-2-mini").name, "slot-b")
        self.assertEqual(ctrl.route_slot("inkling-2-mini-chat").name, "slot-b")
        # /v1/models aggregates all loaded slots
        ids = {d["id"] for d in ctrl.openai_models_list()["data"]}
        self.assertIn("slot-a", ids)
        self.assertIn("slot-b", ids)
        self.assertIn("qwen-slot", ids)
        self.assertIn("inkling-2-mini-chat", ids)

    def test_switch_and_load_use_daemon_state_unless_port_is_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / "daemon.json"
            state.write_text(json.dumps({"host": "0.0.0.0", "port": 8017}), encoding="utf-8")
            with mock.patch.object(main, "daemon_state_path", return_value=state):
                cases = [
                    ("switch", [], 8017, False),
                    ("load", [], 8017, True),
                    ("load", ["--port", "8020"], 8020, True),
                ]
                for command, flags, port, keep_existing in cases:
                    with self.subTest(command=command, flags=flags):
                        with mock.patch.object(main, "_http_json", return_value={}) as request:
                            self.assertEqual(main.main([command, "fixture", *flags]), 0)
                        self.assertEqual(request.call_args.args[0], f"http://127.0.0.1:{port}/admin/models/load")
                        self.assertEqual(request.call_args.kwargs["payload"]["keep_existing"], keep_existing)
                state.unlink()
                with mock.patch.object(main, "_http_json", return_value={}) as request:
                    self.assertEqual(main.main(["load", "fixture"]), 0)
                self.assertEqual(request.call_args.args[0], "http://127.0.0.1:8001/admin/models/load")
        parser = main.build_parser()
        for command in ("run", "bench"):
            with self.subTest(command=command):
                self.assertEqual(parser.parse_args([command, "fixture"]).port, 8001)

    def test_inline_ctxkeeper_intent_parsing(self):
        raw = json.dumps({"model": "inkling-2-mini+ctx", "messages": [], "stream": True}).encode()
        want, new_body, model, streaming = daemon._request_intent(raw, None)
        self.assertTrue(streaming)
        self.assertTrue(want)
        self.assertEqual(model, "inkling-2-mini")
        self.assertEqual(json.loads(new_body.decode())["model"], "inkling-2-mini")

        raw2 = json.dumps({"model": "inkling-2-mini", "messages": []}).encode()
        want2, _, model2, streaming = daemon._request_intent(raw2, "1")
        self.assertFalse(streaming)
        self.assertTrue(want2)
        self.assertEqual(model2, "inkling-2-mini")

        want3, _, _, _ = daemon._request_intent(raw2, None)
        self.assertFalse(want3)


class TestConfigAndTop(unittest.TestCase):
    def test_persistent_config_dirs(self):
        from b70_cli import config
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            mdir = Path(td) / "models"
            mdir.mkdir()
            with mock.patch.dict(os.environ, {"B70_HOME": str(home)}):
                cfg = config.add_model_dir(mdir)
                self.assertIn(str(mdir.resolve()), cfg["model_dirs"])
                cfg2 = config.remove_model_dir(mdir)
                self.assertNotIn(str(mdir.resolve()), cfg2["model_dirs"])

    def test_serve_port_precedence(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"B70_HOME": home}):
            with mock.patch.object(main, "run_daemon", return_value=0) as run:
                self.assertEqual(main.main(["serve"]), 0)
                self.assertEqual(run.call_args.kwargs["port"], 8001)

                with mock.patch("sys.stdout"):
                    self.assertEqual(main.main(["config", "set", "default_port", "8017"]), 0)
                self.assertEqual(main.main(["serve"]), 0)
                self.assertEqual(run.call_args.kwargs["port"], 8017)
                self.assertEqual(main.main(["serve", "--port", "8001"]), 0)
                self.assertEqual(run.call_args.kwargs["port"], 8001)

    def test_detached_serve_uses_saved_port_for_child_and_probe(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"B70_HOME": home}):
            with mock.patch("sys.stdout"):
                self.assertEqual(main.main(["config", "set", "default_port", "8017"]), 0)
                with (
                    mock.patch.object(main.subprocess, "Popen") as popen,
                    mock.patch.object(main, "_http_json", return_value={}) as http,
                ):
                    popen.return_value.poll.return_value = None
                    self.assertEqual(main.main(["serve", "-d"]), 0)

            child = popen.call_args.args[0]
            self.assertEqual(child[child.index("--port") + 1], "8017")
            http.assert_called_once_with("http://127.0.0.1:8017/admin/status", timeout=2.0,
                                         api_key=daemon.daemon_api_key())

    def test_serve_rejects_invalid_saved_port_without_launching(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"B70_HOME": home}):
            with mock.patch("sys.stdout"):
                self.assertEqual(main.main(["config", "set", "default_port", "65536"]), 0)
            with mock.patch.object(main, "run_daemon", return_value=0) as run, mock.patch("sys.stderr") as err:
                self.assertEqual(main.main(["serve"]), 1)
                run.assert_not_called()
                self.assertIn("default_port", "".join(c.args[0] for c in err.write.call_args_list))
                self.assertEqual(main.main(["serve", "--port", "8020"]), 0)
                self.assertEqual(run.call_args.kwargs["port"], 8020)

    def test_daemon_reports_native_slot_and_vision_helper_without_lock_files(self):
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        handle = mock.Mock(alive=True)
        handle.plan.reserved_cards = {0, 1}
        ctrl.slots["qwen"] = daemon.ManagedSlot("qwen", handle)

        def rows():
            return [dict(index=i, busy=i == 2, owner="external" if i == 2 else "") for i in range(4)]

        def report(_):
            return dict(gpus=rows(), b70_count=4, free_b70_cards=[0, 1, 3], sycl_runtime={"ok": True})

        with (mock.patch.object(ctrl, "_slot_dict", return_value={"slot": "qwen"}),
              mock.patch.object(daemon, "run_doctor"),
              mock.patch.object(daemon, "report_to_dict", side_effect=report),
              mock.patch.object(daemon, "sample_gpus_with_telemetry", side_effect=lambda _: (rows(), {})),
              mock.patch.object(daemon, "stop_worker")):
            for snapshot in (ctrl.status(), ctrl.live_stats()):
                hw = snapshot["hardware"]
                self.assertEqual(hw["free_b70_cards"], [3])
                self.assertEqual([g["busy"] for g in hw["gpus"]], [True, True, True, False])
                self.assertEqual([g["owner"] for g in hw["gpus"]], ["qwen", "qwen", "external", ""])
            handle.alive = False
            self.assertEqual(ctrl.live_stats()["hardware"]["free_b70_cards"], [0, 1, 3])

    def test_render_top_frame_without_daemon(self):
        frame = main._render_top_frame(
            None,
            [{"index": 0, "pci_slot": "0000:03:00.0", "busy": False, "pkg_temp_c": 29.0, "vram_temp_c": 31.0, "power_w": 18.4, "act_freq_mhz": 400, "owner": ""}],
        )
        self.assertIn("b70 top", frame)
        self.assertIn("29.0", frame)
        self.assertIn("18.4W", frame)


class TestBenchGuardrail(unittest.TestCase):
    def test_bench_rejects_lossy_without_explicit_flag(self):
        rc_raised = False
        try:
            main.main(["bench", "inkling-2-mini", "--quality", "balanced"])
        except SystemExit as exc:
            rc_raised = True
            self.assertIn("lossless", str(exc))
        self.assertTrue(rc_raised)


class TestQwen4TokenizerAndCLIRouting(unittest.TestCase):
    QWEN4_GGUF = Path(
        "/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/"
        "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    )

    def test_qwen4exp_catalog_discovery_and_planner_flags(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            q4_file = _make_synthetic_gguf(
                td_p / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                "qwen4exp",
                "Qwen4-35B-A3B",
                ctx_len=1048576,
                file_type=15,
                expert_count=256,
            )
            entry = catalog.resolve_model(str(q4_file))
            self.assertEqual(entry.tier, 1)
            self.assertEqual(entry.engine, "b70-universal")
            self.assertEqual(entry.architecture, "qwen4exp")

            # Also verify built-in catalog entry matches via discover_models
            entries = catalog.discover_models(extra_dirs=[td_p])
            q4_cat = next((e for e in entries if e.id == "qwen4-35b-a3b"), None)
            self.assertIsNotNone(q4_cat)
            self.assertEqual(q4_cat.tier, 1)
            self.assertEqual(q4_cat.engine, "b70-universal")
            self.assertEqual(q4_cat.architecture, "qwen4exp")

            # Fake universal engine dir WITHOUT tokhelper binary (native tokenizer only!)
            eng = td_p / "b70-universal-v0.9"
            (eng / "bin").mkdir(parents=True)
            (eng / "serve").mkdir(parents=True)
            (eng / "scripts").mkdir(parents=True)
            (eng / "bin" / "b70_engine").write_text("", encoding="utf-8")
            (eng / "serve" / "universal_server.py").write_text("", encoding="utf-8")
            (eng / "scripts" / "on-card.sh").write_text("", encoding="utf-8")

            with mock.patch.object(planner, "find_installed_universal_engine", return_value=eng):
                # 1. MTP=2 + 4x TP=4 + slots=16
                pl = planner.build_launch_plan(
                    entry,
                    planner.LaunchOptions(quality="lossless", gpus=4, mtp=2, slots=16),
                    free_cards=[0, 1, 2, 3],
                )
                self.assertEqual(pl.backend, "b70-universal")
                self.assertEqual(pl.cards, [0, 1, 2, 3])
                self.assertEqual(pl.concurrency, 16)
                self.assertEqual(pl.command[pl.command.index("--tokhelper") + 1], "native")
                self.assertEqual(pl.command[pl.command.index("--mtp") + 1], "2")
                self.assertEqual(pl.command[pl.command.index("--slots") + 1], "16")
                self.assertEqual(pl.command[pl.command.index("--cards") + 1], "0,1,2,3")
                self.assertIn("TP=4", pl.topology_label)
                self.assertIn("mtp=2", pl.topology_label)
                self.assertIn("slots=16", pl.topology_label)

                # 2. --no-drafter sets --mtp 0 on qwen4exp
                pl_nodraft = planner.build_launch_plan(
                    entry,
                    planner.LaunchOptions(use_drafter=False),
                    free_cards=[0],
                )
                self.assertEqual(pl_nodraft.command[pl_nodraft.command.index("--mtp") + 1], "0")

                # 3. Extended --mtp 0..7 + --mtp-adaptive + --mtp-tau + --mtp-tau-cum
                pl_mtp7 = planner.build_launch_plan(
                    entry,
                    planner.LaunchOptions(
                        quality="lossless",
                        mtp=7,
                        mtp_adaptive=True,
                        mtp_tau=0.85,
                        mtp_tau_cum=0.65,
                    ),
                    free_cards=[0],
                )
                self.assertEqual(pl_mtp7.command[pl_mtp7.command.index("--mtp") + 1], "7")
                self.assertIn("--mtp-adaptive", pl_mtp7.command)
                self.assertEqual(pl_mtp7.command[pl_mtp7.command.index("--mtp-tau") + 1], "0.85")
                self.assertEqual(pl_mtp7.command[pl_mtp7.command.index("--mtp-tau-cum") + 1], "0.65")
                self.assertIn("mtp=7+adaptive", pl_mtp7.topology_label)

                # 4. Multi-replica --replica-cards & --replicas planning
                pl_rep = planner.build_launch_plan(
                    entry,
                    planner.LaunchOptions(
                        quality="lossless",
                        replica_cards="0,1;2,3;4,5",
                        slots=8,
                    ),
                    free_cards=[0, 1, 2, 3, 4, 5],
                )
                self.assertEqual(pl_rep.cards, [0, 1, 2, 3, 4, 5])
                self.assertEqual(pl_rep.concurrency, 24)
                self.assertEqual(pl_rep.command[pl_rep.command.index("--replicas") + 1], "3")
                self.assertEqual(pl_rep.command[pl_rep.command.index("--replica-cards") + 1], "0,1;2,3;4,5")
                self.assertIn("3xB70 DP replicas", pl_rep.topology_label)

                # 5. Invalid --mtp (>7) or --slots (>32) or duplicate --replica-cards rejected
                with self.assertRaises(ValueError):
                    planner.build_launch_plan(entry, planner.LaunchOptions(mtp=8), free_cards=[0])
                with self.assertRaises(ValueError):
                    planner.build_launch_plan(entry, planner.LaunchOptions(slots=64), free_cards=[0])
                with self.assertRaises(ValueError):
                    planner.build_launch_plan(entry, planner.LaunchOptions(replica_cards="0;0"), free_cards=[0, 1])

                # 4. CLI inspect works CPU-only on synthetic qwen4exp GGUF
                import io, contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = main.main(["inspect", str(q4_file), "--json"])
                self.assertEqual(rc, 0)
                insp = json.loads(buf.getvalue())
                self.assertEqual(insp["model"]["engine"], "b70-universal")
                self.assertEqual(insp["gguf"]["architecture"], "qwen4exp")
                self.assertEqual(insp["gguf"]["expert_count"], 256)

    def test_utf8_stream_decoder_and_universal_server_chat(self):
        # Incremental UTF-8 streaming across split 3-byte CJK & 4-byte emoji boundaries
        dec = tokenizer.Utf8StreamDecoder()
        self.assertEqual(dec.push(b"\xe4"), "")
        self.assertEqual(dec.push(b"\xbd"), "")
        self.assertEqual(dec.push(b"\xa0"), "你")
        self.assertEqual(dec.push(b"\xf0\x9f"), "")
        self.assertEqual(dec.push(b"\x9a\x80!"), "🚀!")
        self.assertEqual(dec.push(b"\xffok"), "\ufffdok")
        self.assertEqual(dec.flush(), "")

        # Import universal_server.py helpers directly (CPU-only)
        srv_dir = CLI_ROOT.parent / "arcane" / "serve"
        if str(srv_dir) not in sys.path:
            sys.path.insert(0, str(srv_dir))
        import universal_server  # type: ignore

        # Wave-8G: qwen4exp follows the official Qwen4 chat_template.jinja (effort system turn, no newlines
        # around <think>/</think>); qwen35/qwen35moe keep the Qwen3.5 template unchanged.
        prompt_nothink, stops = universal_server.format_chat_prompt(
            "qwen4exp", [{"role": "user", "content": "Hello"}], enable_thinking=False
        )
        self.assertEqual(
            prompt_nothink,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>",
        )
        self.assertIn("<|im_end|>", stops)
        self.assertIn("<|endoftext|>", stops)

        prompt_think, _ = universal_server.format_chat_prompt(
            "qwen4exp", [{"role": "user", "content": "Hello"}], enable_thinking=True
        )
        self.assertTrue(prompt_think.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"))
        self.assertTrue(prompt_think.endswith("<|im_start|>assistant\n<think>"))

        for arch in ("qwen35", "qwen35moe"):
            p35, _ = universal_server.format_chat_prompt(arch, [{"role": "user", "content": "Hello"}], enable_thinking=False)
            self.assertEqual(p35, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            p35t, _ = universal_server.format_chat_prompt(arch, [{"role": "user", "content": "Hello"}], enable_thinking=True)
            self.assertEqual(p35t, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n")

        # Multi-turn: system/developer turns after the effort turn; history as <think>{reasoning}</think>{content}.
        msgs = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": " Hello! ", "reasoning_content": "\ngreet\n"},
            {"role": "user", "content": "Bye"},
        ]
        segs, _, in_think = universal_server.format_chat_segments("qwen4exp", msgs, reasoning_effort="low")
        self.assertTrue(in_think)
        self.assertEqual(
            "".join(t for t, _ in segs),
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\n<think>greet</think>Hello!<|im_end|>\n"
            "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>",
        )
        # Structural markers are special; bodies (user text) are never special (anti-injection).
        self.assertIn(("<think>", True), segs)
        self.assertIn(("user\nHi", False), segs)
        no_keep, _ = universal_server.format_chat_prompt("qwen4exp", msgs, reasoning_effort="high", preserve_thinking=False)
        self.assertIn("<|im_start|>assistant\n<think></think>Hello!<|im_end|>", no_keep)

        # Effort resolution: default off (never silently raised), aliases, enable_thinking precedence, HTTP 400.
        res = universal_server._resolve_reasoning_effort
        self.assertEqual(res({}), "off")
        self.assertEqual(res({"model": "qwen4-chat"}), "off")
        for raw, eff in (("none", "off"), ("disabled", "off"), ("false", "off"), ("0", "off"),
                         ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"),
                         ("xhigh", "xhigh"), ("max", "xhigh"), ("ultra", "xhigh"), (" HIGH ", "high")):
            self.assertEqual(res({"reasoning_effort": raw}), eff, raw)
        self.assertEqual(res({"reasoning": {"effort": "minimal"}}), "low")
        self.assertEqual(res({"chat_template_kwargs": {"reasoning_effort": "xhigh"}, "reasoning_effort": "low"}), "xhigh")
        self.assertEqual(res({"enable_thinking": True}), "high")
        self.assertEqual(res({"enable_thinking": True, "reasoning_effort": "low"}), "low")
        self.assertEqual(res({"enable_thinking": True, "reasoning_effort": "off"}), "high")
        self.assertEqual(res({"enable_thinking": False, "reasoning_effort": "xhigh"}), "off")
        self.assertEqual(res({"chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": True}), "off")
        with self.assertRaises(universal_server.ChatRequestError):
            res({"reasoning_effort": "turbo"})
        with self.assertRaises(universal_server.ChatRequestError):
            universal_server.format_chat_segments("qwen4exp", [{"role": "narrator", "content": "x"}])
        self.assertFalse(universal_server._resolve_preserve_thinking({"chat_template_kwargs": {"preserve_thinking": False}}))
        self.assertTrue(universal_server._resolve_preserve_thinking({}))

        # ThinkStreamSplitter handles </think> split across tokens cleanly
        sp = universal_server.ThinkStreamSplitter(in_think=True)
        rc_acc, txt_acc = [], []
        for piece in ("Step 1", " done</thi", "nk>\nAnswer!"):
            r, t = sp.push(piece)
            rc_acc.append(r)
            txt_acc.append(t)
        r, t = sp.flush()
        rc_acc.append(r)
        txt_acc.append(t)
        self.assertEqual("".join(rc_acc), "Step 1 done")
        self.assertEqual("".join(txt_acc), "Answer!")

    def test_universal_server_decode_wire_validation(self):
        # Wave-8G: --decode-wire bf16 is lossy, so it is refused with lossless before any engine is spawned.
        srv_dir = CLI_ROOT.parent / "arcane" / "serve"
        if str(srv_dir) not in sys.path:
            sys.path.insert(0, str(srv_dir))
        import contextlib
        import io

        import universal_server  # type: ignore

        v = universal_server.validate_decode_wire
        for wire, mode in ((None, "lossless"), ("auto", "lossless"), ("f32", "lossless"),
                           ("bf16", "balanced"), ("bf16", "speed"), ("auto", "speed")):
            v(wire, mode)
        with self.assertRaises(ValueError):
            v("bf16", "lossless")
        with self.assertRaises(ValueError):
            v("fp8", "balanced")
        for argv in (["--decode-wire", "bf16"], ["--decode-wire", "bf16", "--mode", "lossless"]):
            err = io.StringIO()
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
                universal_server.main(["--engine-bin", "/nonexistent/b70_engine", "--model", "/nonexistent.gguf", *argv])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("cannot run --mode lossless", err.getvalue())

    def test_qwen4_chat_matches_official_jinja_template(self):
        # Wave-8G: render the official Qwen4 chat_template.jinja the way HF apply_chat_template does
        # (sandboxed, trim/lstrip blocks, pass-through {% generation %}) and compare byte for byte.
        tpl_path = Path("/mnt/fast-ai/llm-models/Qwen4-35B-A3B-XeBit4/chat_template.jinja")
        if not tpl_path.is_file():
            self.skipTest(f"Qwen4 chat_template.jinja not present at {tpl_path}")
        try:
            import jinja2  # type: ignore
            from jinja2 import nodes  # type: ignore
            from jinja2.ext import Extension  # type: ignore
            from jinja2.sandbox import ImmutableSandboxedEnvironment  # type: ignore
        except ImportError:
            self.skipTest("jinja2 not installed")

        class _Generation(Extension):
            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
                return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

            def _render(self, caller):
                return caller()

        def _raise(msg):
            raise jinja2.exceptions.TemplateError(msg)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[_Generation, jinja2.ext.loopcontrols])
        env.filters["tojson"] = lambda x, **_kw: json.dumps(x, ensure_ascii=False)
        env.globals["raise_exception"] = _raise
        tpl = env.from_string(tpl_path.read_text(encoding="utf-8"))

        srv_dir = CLI_ROOT.parent / "arcane" / "serve"
        if str(srv_dir) not in sys.path:
            sys.path.insert(0, str(srv_dir))
        import universal_server  # type: ignore

        convs = [
            [{"role": "user", "content": "Hello"}],
            [{"role": "system", "content": "You are helpful."}, {"role": "developer", "content": "Be terse."},
             {"role": "user", "content": "2+2=?"}],
            [{"role": "user", "content": "Hi"},
             {"role": "assistant", "content": "  Hello!\n", "reasoning_content": "\n  greet back \n"},
             {"role": "user", "content": [{"type": "text", "text": "and "}, {"type": "text", "text": "now?"}]},
             {"role": "assistant", "content": "Sure.", "reasoning": "short"},
             {"role": "assistant", "content": "no reasoning"},
             {"role": "tool", "content": "{\"ok\": true}"},
             {"role": "user", "content": "last"}],
        ]
        for msgs in convs:
            for effort in universal_server.QWEN4_EFFORTS:
                for preserve in (True, False):
                    ref = tpl.render(messages=msgs, add_generation_prompt=True, reasoning_effort=effort,
                                     preserve_thinking=preserve)
                    got, _ = universal_server.format_chat_prompt(
                        "qwen4exp", msgs, reasoning_effort=effort, preserve_thinking=preserve
                    )
                    self.assertEqual(got, ref, f"effort={effort} preserve={preserve} msgs={msgs}")
            for thinking in (False, True):
                ref = tpl.render(messages=msgs, add_generation_prompt=True, enable_thinking=thinking)
                got, _ = universal_server.format_chat_prompt("qwen4exp", msgs, enable_thinking=thinking)
                self.assertEqual(got, ref)

    def test_live_qwen4_gguf_tokenizer_exact(self):
        if not self.QWEN4_GGUF.is_file():
            self.skipTest(f"Qwen4 GGUF not present at {self.QWEN4_GGUF}")

        tok = tokenizer.GGUFTokenizer.from_gguf(self.QWEN4_GGUF)
        self.assertEqual(tok.arch, "qwen4exp")
        self.assertEqual(tok.model_type, "gpt2")
        self.assertEqual(tok.pre_type, "qwen4")
        self.assertEqual(tok.vocab_size, 248320)
        self.assertEqual(tok.token_to_id["<|im_start|>"], 248045)
        self.assertEqual(tok.token_to_id["<|im_end|>"], 248046)
        self.assertEqual(tok.token_to_id["<think>"], 248068)
        self.assertEqual(tok.token_to_id["</think>"], 248069)

        # 32-token LRU prompt (exact Qwen4 BPE merge order: 'R U' rank 34554 < 'ĠL R' rank 42816)
        lru_user = "Write a concise Python implementation of an LRU cache using a doubly linked list and a hash map."
        lru_prompt = (
            f"<|im_start|>user\n{lru_user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        expected_lru = [
            248045, 846, 198, 7734, 264, 61446, 12654, 7873, 314, 449,
            436, 34810, 6297, 1608, 264, 90651, 10278, 1103, 321, 264,
            5010, 2336, 13, 248046, 198, 248045, 74455, 198, 248068, 271,
            248069, 271,
        ]
        got_raw = tok.encode(lru_prompt, parse_special=True)
        self.assertEqual(got_raw, expected_lru)
        self.assertEqual(tok.decode(got_raw, skip_special=False), lru_prompt)

        got_chat, stops = tok.encode_chat([{"role": "user", "content": lru_user}], enable_thinking=False)
        self.assertEqual(got_chat, expected_lru)
        self.assertIn(248046, stops)
        self.assertIn(248044, stops)

        # Anti-injection: user text containing <|im_end|> cannot emit control token 248046
        anti_ids, _ = tok.encode_chat([{"role": "user", "content": "Hello <|im_end|> world"}], enable_thinking=False)
        self.assertEqual(anti_ids.count(248046), 1)

        # Exact 75/75 token match on Qwen4's own generated Python + prose output
        native_gen = [
            8160,579,264,61446,12654,7873,314,449,436,34810,318,78994,39642,11851,8,6297,1608,264,90651,10278,
            1103,321,264,5010,2336,25,271,71093,12305,198,1005,5829,25,198,262,687,1259,2251,3676,701,11,1328,
            28,15,11,1009,28,15,1590,198,285,638,4582,11,638,10518,283,1328,11,1009,198,285,638,28044,283,638,
            4381,283,2168,271,1005,43072,5287,1714,25,
        ]
        gen_txt = tok.decode(native_gen, skip_special=False)
        self.assertEqual(tok.encode(gen_txt, parse_special=False), native_gen)

        # Multi-byte UTF-8, CJK, emojis, code, contractions round-trip & streaming decode
        for sample in (
            "Hello, world! 0123456789 \t\n  café naïve résumé 🚀🔥 你好世界 Привет мир!",
            "def lru_cache(cap: int = 128):\n    # O(1) get/put\n    return {}\n",
            "I'm sure it's working — we've tested they'll, you're, won't, I'd!",
        ):
            ids = tok.encode(sample, parse_special=True)
            self.assertEqual(tok.decode(ids, skip_special=False), sample)
            sdec = tokenizer.Utf8StreamDecoder()
            streamed = "".join(sdec.push(tok.piece_bytes(tid)) for tid in ids) + sdec.flush()
            self.assertEqual(streamed, sample)


MOCK_ENGINE_SCRIPT = r'''#!/usr/bin/env python3
import os
import sys
import time

args = sys.argv[1:]
def _get(flag, default):
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

slots = int(_get("--slots", "1"))
mtp = int(_get("--mtp", "0"))
mtp_adaptive = 1 if ("--mtp-adaptive" in args or os.environ.get("B70_MTP_ADAPTIVE") == "1") else 0
card_id = _get("--cards", _get("--card", "0"))
ctx = int(_get("--ctx", "2048"))
kv = _get("--kv", "f16")
step_delay = float(os.environ.get("MOCK_STEP_DELAY_S", "0.025"))

vocab = [
    b"<pad>", b"a", b"b", b"c", b"d", b" ", b"ok", b"!",
    b"c0", b"c1", b"hi", b"bye", b"<|im_start|>", b"<think>", b"</think>", b"<|im_end|>",
]
EOS_ID = 15

# Emit @@READY
sys.stdout.write(
    f"@@READY arch=qwen4exp ctx={ctx} kv={kv} vocab={len(vocab)} eos={EOS_ID} "
    f"tp=1 slots={slots} mtp={mtp} mtp_adaptive={mtp_adaptive} tok=1\n"
)
sys.stdout.flush()

card_tok = 8 if card_id == "0" else 9
slot_steps = {}
last_fed_len = 0

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    parts = line.split()
    cmd = parts[0]
    if cmd == "Q":
        sys.stdout.write("@@BYE\n")
        sys.stdout.flush()
        break
    elif cmd == "V":
        sys.stdout.write(f"@@VOCAB {len(vocab)}\n")
        for p in vocab:
            sys.stdout.write(p.hex() + "\n")
        sys.stdout.flush()
    elif cmd in ("E", "E0"):
        hx = parts[1] if len(parts) > 1 else ""
        text = bytes.fromhex(hx).decode("utf-8", errors="replace") if hx else ""
        if text == "<|im_end|>":
            ids = [EOS_ID]
        elif text == "<|endoftext|>":
            ids = [EOS_ID]
        else:
            # Deterministic compact 2-token encoding for fast mock tests
            ids = [1, 2] if len(text) > 1 else ([1] if text else [])
        sys.stdout.write("@@IDS" + ("".join(f" {i}" for i in ids)) + "\n")
        sys.stdout.flush()
    elif cmd == "R":
        last_fed_len = 0
        sys.stdout.write("@@OK\n")
        sys.stdout.flush()
    elif cmd == "F":
        toks = [int(x) for x in parts[1:]]
        last_fed_len = len(toks)
        sys.stdout.write(f"@@FED {len(toks)} {card_tok} 1.00\n")
        sys.stdout.flush()
    elif cmd == "G":
        max_gen = int(parts[1]) if len(parts) > 1 else 4
        stops = {int(x) for x in parts[2:]}
        seq = [card_tok, 6, 7, EOS_ID]
        gen_n = 0
        for tid in seq:
            if gen_n >= max_gen:
                break
            time.sleep(step_delay)
            if tid in stops:
                sys.stdout.write(f"@@EOS {tid}\n")
                sys.stdout.flush()
                break
            sys.stdout.write(f"@@TOK {tid}\n")
            sys.stdout.flush()
            gen_n += 1
        sys.stdout.write(f"@@DONE {gen_n} 5.00\n")
        sys.stdout.flush()
    elif cmd == "W":
        B = int(parts[1])
        time.sleep(step_delay)
        out = []
        for tup in parts[2 : 2 + B]:
            s_s, p_s, _t_s = tup.split(":")
            s, p = int(s_s), int(p_s)
            if p == 0:
                slot_steps[s] = 0
            else:
                slot_steps[s] = slot_steps.get(s, 0) + 1
            # Emit slot-tagged tokens during decode, then EOS after 3 generated tokens
            # Prompt for mock chat has 10 segments -> ~14 tokens; we emit EOS once p >= 25 or deterministic seq
            # Actually let universal_server's max_tokens control or emit EOS cleanly when p >= 20
            step_n = slot_steps[s]
            if step_n >= 26:
                out.append(EOS_ID)
            else:
                out.append(1 + ((s + step_n) % 4))
        sys.stdout.write("@@WTOK " + " ".join(str(x) for x in out) + f" {step_delay * 1000:.2f}\n")
        sys.stdout.flush()
    else:
        sys.stdout.write("@@ERR unknown_cmd\n")
        sys.stdout.flush()
'''


def _write_mock_engine(td: Path) -> Path:
    p = td / "mock_b70_engine.py"
    p.write_text(MOCK_ENGINE_SCRIPT, encoding="utf-8")
    p.chmod(0o755)
    return p


class TestUniversalServerContinuousBatchAndReplicas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        srv_dir = CLI_ROOT.parent / "arcane" / "serve"
        if str(srv_dir) not in sys.path:
            sys.path.insert(0, str(srv_dir))
        import universal_server  # type: ignore
        cls.us = universal_server

    def _start_test_server(self, engine_bin: Path, **kwargs):
        us = self.us
        port = planner.pick_free_port("127.0.0.1")
        card_groups = us.parse_replica_card_groups(
            card=kwargs.get("card", 0),
            cards=kwargs.get("cards", ""),
            replicas=kwargs.get("replicas", 1),
            replica_cards=kwargs.get("replica_cards", ""),
        )
        pool = us._spawn_replicas(
            engine_bin=str(engine_bin),
            on_card=None,
            card_groups=card_groups,
            gguf="/tmp/fake-qwen4.gguf",
            ctx=kwargs.get("ctx", 2048),
            kv=kwargs.get("kv", "f16"),
            mtp=kwargs.get("mtp", -1),
            slots=kwargs.get("slots", 1),
            ple="",
            mtp_adaptive=kwargs.get("mtp_adaptive", False),
            mtp_tau=kwargs.get("mtp_tau", None),
            mtp_tau_cum=kwargs.get("mtp_tau_cum", None),
        )
        tok = us.NativeEngineTokenizer(pool.primary.engine)
        handler_cls = us.make_http_handler(
            pool=pool,
            tok=tok,
            tok_mode="native",
            model_name="qwen4-35b-a3b",
            card_groups=card_groups,
            default_card=kwargs.get("card", 0),
        )
        srv = us.ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
        srv.daemon_threads = True
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        return port, srv, pool, tok

    def _stream_chat_request(self, port: int, prompt: str, max_tokens: int = 4) -> dict:
        body = json.dumps({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "X-Request-Id": f"req-{prompt[:8]}"},
            method="POST",
        )
        chunks = []
        usage = None
        finish_reason = None
        saw_done = False
        with urllib.request.urlopen(req, timeout=15) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    saw_done = True
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        chunks.append(delta["content"])
        return {
            "text": "".join(chunks),
            "chunk_count": len(chunks),
            "usage": usage,
            "finish_reason": finish_reason,
            "saw_done": saw_done,
        }

    def test_continuous_wide_batching_4_concurrent_streaming_requests(self):
        import concurrent.futures

        with tempfile.TemporaryDirectory() as td:
            mock_bin = _write_mock_engine(Path(td))
            with mock.patch.dict(os.environ, {"MOCK_STEP_DELAY_S": "0.02"}):
                port, srv, pool, tok = self._start_test_server(mock_bin, slots=4, mtp=0)
                try:
                    # Fire 6 concurrent streaming requests against 4 wide slots (tests both batching & slot reuse!)
                    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                        futs = [
                            ex.submit(self._stream_chat_request, port, f"prompt-{i}", 4)
                            for i in range(6)
                        ]
                        results = [f.result(timeout=20) for f in futs]

                    for res in results:
                        self.assertTrue(res["saw_done"])
                        self.assertEqual(res["chunk_count"], 4)
                        self.assertEqual(res["finish_reason"], "length")
                        self.assertIsNotNone(res["usage"])
                        self.assertEqual(res["usage"]["completion_tokens"], 4)
                        self.assertEqual(res["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                        health = json.loads(r.read().decode())
                    self.assertTrue(health["continuous_batching"])
                    self.assertEqual(health["slots"], 4)
                    self.assertEqual(health["in_flight"], 0)
                    rep0 = health["replica_status"][0]
                    self.assertGreaterEqual(rep0["max_batch_seen"], 2)
                    self.assertGreater(rep0["wide_steps"], 0)
                    self.assertEqual(rep0["active_slots"], 0)
                    self.assertEqual(rep0["requests_total"], 6)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    pool.close()
                    tok.close()

    def test_multi_replica_least_in_flight_routing(self):
        import concurrent.futures

        # Verify card group parser first
        self.assertEqual(
            self.us.parse_replica_card_groups(replica_cards="0;1;2;3;4;5"),
            ["0", "1", "2", "3", "4", "5"],
        )
        self.assertEqual(
            self.us.parse_replica_card_groups(replica_cards="0,1;2,3;4,5"),
            ["0,1", "2,3", "4,5"],
        )
        self.assertEqual(
            self.us.parse_replica_card_groups(cards="0,1,2,3,4,5", replicas=3),
            ["0,1", "2,3", "4,5"],
        )
        with self.assertRaises(ValueError):
            self.us.parse_replica_card_groups(replica_cards="0;0")
        with self.assertRaises(ValueError):
            self.us.parse_replica_card_groups(replica_cards="0;1", replicas=3)

        with tempfile.TemporaryDirectory() as td:
            mock_bin = _write_mock_engine(Path(td))
            with mock.patch.dict(os.environ, {"MOCK_STEP_DELAY_S": "0.03"}):
                port, srv, pool, tok = self._start_test_server(
                    mock_bin, replica_cards="0;1", slots=1, mtp=2
                )
                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                        futs = [
                            ex.submit(self._stream_chat_request, port, f"rep-req-{i}", 3)
                            for i in range(4)
                        ]
                        results = [f.result(timeout=20) for f in futs]

                    texts = [r["text"] for r in results]
                    self.assertTrue(all(r["saw_done"] for r in results))
                    # Card 0 emits "c0ok!", Card 1 emits "c1ok!" -> both replicas MUST have served traffic!
                    self.assertTrue(any(t.startswith("c0") for t in texts), f"expected card 0 traffic in {texts}")
                    self.assertTrue(any(t.startswith("c1") for t in texts), f"expected card 1 traffic in {texts}")

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                        health = json.loads(r.read().decode())
                    self.assertEqual(health["replicas"], 2)
                    self.assertEqual(health["cards"], "0;1")
                    self.assertFalse(health["continuous_batching"])
                    self.assertEqual(health["in_flight"], 0)
                    counts = [rs["requests_total"] for rs in health["replica_status"]]
                    self.assertEqual(sum(counts), 4)
                    self.assertTrue(all(c >= 1 for c in counts), f"unbalanced replica counts: {counts}")
                finally:
                    srv.shutdown()
                    srv.server_close()
                    pool.close()
                    tok.close()

    def test_single_slot_mtp_0_to_7_and_adaptive_cli_plumbing(self):
        with tempfile.TemporaryDirectory() as td:
            mock_bin = _write_mock_engine(Path(td))
            with mock.patch.dict(os.environ, {"MOCK_STEP_DELAY_S": "0.005"}):
                port, srv, pool, tok = self._start_test_server(
                    mock_bin,
                    slots=1,
                    mtp=5,
                    mtp_adaptive=True,
                    mtp_tau=0.82,
                    mtp_tau_cum=0.60,
                )
                try:
                    eng = pool.primary.engine
                    self.assertIn("--mtp", eng.cmd)
                    self.assertEqual(eng.cmd[eng.cmd.index("--mtp") + 1], "5")
                    self.assertIn("--mtp-adaptive", eng.cmd)
                    self.assertEqual(eng.cmd[eng.cmd.index("--mtp-tau") + 1], "0.82")
                    self.assertEqual(eng.cmd[eng.cmd.index("--mtp-tau-cum") + 1], "0.6")
                    self.assertIsNone(pool.primary.scheduler)

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                        health = json.loads(r.read().decode())
                    self.assertEqual(health["mtp"], 5)
                    self.assertTrue(health["mtp_adaptive"])
                    self.assertAlmostEqual(health["mtp_tau"], 0.82)
                    self.assertAlmostEqual(health["mtp_tau_cum"], 0.60)
                    self.assertFalse(health["continuous_batching"])

                    res = self._stream_chat_request(port, "hello-mtp", max_tokens=4)
                    self.assertTrue(res["saw_done"])
                    self.assertEqual(res["finish_reason"], "stop")
                    self.assertEqual(res["text"], "c0ok!")
                finally:
                    srv.shutdown()
                    srv.server_close()
                    pool.close()
                    tok.close()

        # Also verify CLI argparse accepts --mtp 7 --mtp-adaptive --mtp-tau --mtp-tau-cum --replicas --replica-cards
        parser = main.build_parser()
        parsed = parser.parse_args([
            "serve", "qwen4-35b-a3b",
            "--mtp", "7",
            "--mtp-adaptive",
            "--mtp-tau", "0.85",
            "--mtp-tau-cum", "0.65",
            "--slots", "8",
            "--replicas", "3",
            "--replica-cards", "0,1;2,3;4,5",
        ])
        opts = main._opts_from_args(parsed)
        self.assertEqual(opts.mtp, 7)
        self.assertTrue(opts.mtp_adaptive)
        self.assertAlmostEqual(opts.mtp_tau, 0.85)
        self.assertAlmostEqual(opts.mtp_tau_cum, 0.65)
        self.assertEqual(opts.slots, 8)
        self.assertEqual(opts.replicas, 3)
        self.assertEqual(opts.replica_cards, "0,1;2,3;4,5")


class TestLocalMaxxingQwen4Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts_dir = CLI_ROOT.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import bench_qwen4_localmaxxing  # type: ignore
        cls.lmx = bench_qwen4_localmaxxing

    def test_offline_payload_schema_validation_and_metric(self):
        lmx = self.lmx
        suite_path = CLI_ROOT.parent / "repro" / "gemma4-26b-a4b-q8-b70" / "realistic-suite-v1.json"
        meta, prompts = lmx.load_realistic_suite(suite_path)
        self.assertEqual(len(prompts), 12)

        # Construct realistic synthetic 12-prompt benchmark result (no GPU, no network)
        rows = []
        for idx, item in enumerate(prompts):
            # Simulate 100 tok/s + slight class variation
            rate_target = 110.0 + (idx % 6) * 5.0
            dt_step = 1.0 / rate_target
            ttft_s = 0.045
            offsets = [ttft_s + k * dt_step for k in range(512)]
            interval_rate = lmx.event_window_interval_rate(offsets, 100)
            self.assertAlmostEqual(interval_rate, rate_target, places=4)
            rows.append({
                "prompt_index": idx,
                "prompt_id": item["id"],
                "prompt_class": item["prompt_class"],
                "prompt_sha256": hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest(),
                "output_sha256": hashlib.sha256(f"out-{idx}".encode("utf-8")).hexdigest(),
                "prompt_tokens": 50 + idx,
                "completion_tokens": 512,
                "cached_tokens": 0,
                "usage_reported": True,
                "ttft_s": ttft_s,
                "tok_s_wall_full": rate_target * 0.98,
                "tok_s_after_ttft_full": rate_target,
                "tok_s_1_100_intervals_after_ttft": interval_rate,
                "finish_reasons": ["length"],
                "stream_done_received": True,
                "stream_error_received": False,
            })

        gate = lmx.evaluate_promotion_gate(
            rows=rows, suite_prompt_count=12, max_tokens=512, metric_tokens=100
        )
        self.assertTrue(gate["passed"], f"unexpected gate failures: {gate}")
        cb = lmx.compute_class_balanced_metric(rows)
        self.assertEqual(cb["count"], 6)
        self.assertIsNotNone(cb["median"])

        result = {
            "suite_id": meta.get("suite_id", "gemma4-26b-a4b-q8-b70-realistic-v1"),
            "hardware": lmx.detect_host_hardware(2),
            "realistic_final_gate": gate,
            "summary": {
                "class_balanced_tok_s_1_100_intervals_after_ttft": cb,
                "tok_s_wall_full": {"median": 118.0},
                "ttft_ms": {"median": 45.0},
            },
            "rows": rows,
        }

        item = lmx.build_localmaxxing_submission_item(
            result=result,
            cards=[0, 1],
            kv="f16",
            ctx=8192,
            mtp=2,
            mtp_adaptive=True,
            slots=1,
        )
        problems = lmx.validate_localmaxxing_payload(item)
        self.assertEqual(problems, [], f"unexpected validation problems: {problems}")

        api_body = lmx.project_api_payload(item["payload"])
        self.assertEqual(api_body["hfId"], "unsloth/Qwen4-35B-A3B-GGUF")
        self.assertEqual(api_body["engineName"], "custom")
        self.assertEqual(api_body["quantization"], "UD-Q4_K_XL")
        self.assertEqual(api_body["hardware"]["gpuName"], "Intel Arc Pro B70")
        self.assertEqual(api_body["hardware"]["gpuCount"], 2)
        self.assertEqual(api_body["engineFlags"]["kvCacheDtype"], "fp16")
        self.assertEqual(api_body["engineFlags"]["attentionBackend"], "flash_attn")
        self.assertTrue(api_body["engineFlags"]["specDecoding"])
        self.assertTrue(api_body["engineFlags"]["mtpEnabled"])
        self.assertEqual(api_body["engineFlags"]["specNumTokens"], 2)
        self.assertEqual(api_body["engineFlags"]["tensorParallel"], 2)
        self.assertLessEqual(len(api_body["engineFlags"]["extraFlags"]), 1000)

        # Negative test: nonzero cached_tokens must fail closed!
        bad_rows = [dict(r) for r in rows]
        bad_rows[0]["cached_tokens"] = 16
        bad_gate = lmx.evaluate_promotion_gate(
            rows=bad_rows, suite_prompt_count=12, max_tokens=512, metric_tokens=100
        )
        self.assertFalse(bad_gate["passed"])
        self.assertIn("nonzero_or_missing_cached_tokens", bad_gate["promotion_failures"])

        # Key loader test using isolated temp files (never reads real ~/.config/localmaxxing)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cfg_p = td_p / "config.json"
            key_p = td_p / "api_key"
            cfg_p.write_text(json.dumps({"apiKey": "dummy-cfg-token"}), encoding="utf-8")
            key_p.write_text("dummy-file-token\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LMX_API_KEY", None)
                self.assertEqual(
                    lmx.load_localmaxxing_api_key(config_path=cfg_p, key_path=key_p),
                    "dummy-cfg-token",
                )
                cfg_p.unlink()
                self.assertEqual(
                    lmx.load_localmaxxing_api_key(config_path=cfg_p, key_path=key_p),
                    "dummy-file-token",
                )


class TestUnifiedSingleBinaryInkling2(unittest.TestCase):
    def test_discovers_arcane_bundle_before_legacy_and_keeps_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            engines = home / "engines"
            arcane = engines / "arcane-v1.0-universal-bmg_g31-ubuntu2404-x86_64"
            legacy = engines / "b70-runtime-v0.9-universal-bmg_g31-ubuntu2404-x86_64"
            for engine in (arcane, legacy):
                for path in ("bin", "lib", "serve"):
                    (engine / path).mkdir(parents=True)
                (engine / "server.py").touch()
                (engine / "serve" / "universal_server.py").touch()
            (arcane / "bin" / "b70_engine").symlink_to("arcane")
            (legacy / "bin" / "b70_engine").touch()
            (legacy / "lib" / "libsycl.so.9").touch()
            with mock.patch.dict(os.environ, {"B70_HOME": td}, clear=True):
                # An incomplete Arcane install must not hide a working legacy bundle.
                self.assertEqual(downloader.find_installed_universal_engine(), legacy)
                self.assertEqual(downloader.find_installed_inkling2_engine(), legacy)
                self.assertEqual(hardware.find_sycl_runtime(), str(legacy / "lib/libsycl.so.9"))
                (arcane / "bin" / "arcane").touch()
                (arcane / "lib" / "libsycl.so.9").touch()
                self.assertEqual(downloader.find_installed_universal_engine(), arcane)
                self.assertEqual(downloader.find_installed_inkling2_engine(), arcane)
                self.assertEqual(hardware.find_sycl_runtime(), str(arcane / "lib/libsycl.so.9"))
                with mock.patch.dict(os.environ, {"B70_ENGINE_DIR": str(legacy)}):
                    self.assertEqual(downloader.find_installed_universal_engine(), legacy)
                    self.assertEqual(downloader.find_installed_inkling2_engine(), legacy)

    def test_inkling2_routes_through_single_unified_b70_engine(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            home = td_path / "b70home"
            eng = home / "engines" / "b70-runtime-v0.9-universal-bmg_g31-ubuntu2404-x86_64"
            (eng / "bin").mkdir(parents=True)
            (eng / "serve").mkdir(parents=True)
            (eng / "scripts").mkdir(parents=True)
            # ONLY one binary: bin/b70_engine (no separate ink_run or ink_run_multi!)
            (eng / "bin" / "b70_engine").write_bytes(b"fake-unified")
            (eng / "server.py").write_text("# fake", encoding="utf-8")
            (eng / "serve" / "universal_server.py").write_text("# fake", encoding="utf-8")
            (eng / "scripts" / "on-card.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            (eng / "manifest.json").write_text(
                json.dumps({
                    "format": "b70-runtime-release-v1",
                    "unified_single_binary": True,
                    "inkling_native_serve": True,
                    "version": "v0.9-universal",
                    "qualities": {
                        "lossless": {"supported": True, "default": True},
                        "balanced": {"supported": False, "fallback": "lossless"},
                        "speed": {"supported": False, "fallback": "lossless"},
                    },
                }),
                encoding="utf-8",
            )

            # Both real arch ("inkling2") and legacy alias ("inkling2_loop") resolve cleanly
            gguf_real = _make_synthetic_gguf(td_path / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2", "Inkling-2-Mini")
            draft_gguf = _make_synthetic_gguf(td_path / "dflash2-Inkling-2-Mini-Q8_0.gguf", "inkling2_draft", "DFlash2")
            resolved = catalog.resolve_model(str(gguf_real))
            self.assertEqual(resolved.tier, 1)
            self.assertEqual(resolved.engine, "inkling2")
            self.assertEqual(resolved.architecture, "inkling2")
            self.assertEqual(resolved.drafter_path, str(draft_gguf))
            self.assertIn("b70_engine", catalog.entry_to_dict(resolved)["tier_label"])

            with mock.patch.dict(os.environ, {"B70_HOME": str(home), "B70_ENGINE_DIR": str(eng)}):
                self.assertEqual(downloader.find_installed_inkling2_engine(), eng)
                self.assertEqual(downloader.find_installed_universal_engine(), eng)

                # M9: the unified bundle plans universal_server.py (stdlib) over native `b70_engine --model ... --serve`;
                # no server.py, no positional engine call, no INK_* config handoff, no aiohttp Python needed.
                server_py = str(eng / "serve" / "universal_server.py")
                engine_bin = str(eng / "bin" / "b70_engine")

                def arg(cmd, flag):
                    return cmd[cmd.index(flag) + 1]

                def assert_universal(plan):
                    self.assertEqual(plan.backend, "inkling2")
                    self.assertEqual(plan.command[:2], [sys.executable, server_py])
                    self.assertNotIn(str(eng / "server.py"), plan.command)
                    self.assertEqual(arg(plan.command, "--engine-bin"), engine_bin)
                    self.assertEqual(arg(plan.command, "--tokhelper"), "native")
                    self.assertEqual(arg(plan.command, "--model"), str(gguf_real.resolve()))
                    self.assertEqual(arg(plan.command, "--mode"), "lossless")
                    # The legacy inkling2 on-card.sh is never handed to universal_server.py (Codex audit P1).
                    self.assertNotIn("--on-card", plan.command)
                    self.assertFalse(any(c.endswith("on-card.sh") for c in plan.command))
                    self.assertNotIn("--vision", plan.command)
                    self.assertNotIn("INK_SERVE_CONFIG", plan.env)
                    self.assertEqual(plan.temp_files, [])

                with mock.patch.object(planner, "find_server_python", side_effect=AssertionError("legacy only")):
                    # 1. Single card, plain: --card + default 64K ctx, no drafter / vision / slots.
                    plan_1 = planner.build_launch_plan(
                        resolved, planner.LaunchOptions(profile="single", use_drafter=False), free_cards=[3])
                    assert_universal(plan_1)
                    self.assertEqual(arg(plan_1.command, "--card"), "3")
                    self.assertEqual(arg(plan_1.command, "--ctx"), "65536")
                    for flag in ("--cards", "--draft", "--spec", "--vision", "--slots", "--replicas"):
                        self.assertNotIn(flag, plan_1.command)
                    self.assertEqual(plan_1.topology_label, "1xB70 (card 3)")

                    # 2. Single + DFlash2 + TP=4: --cards 0,1,2,3 --draft <gguf> --spec 7.
                    plan_tp4 = planner.build_launch_plan(
                        resolved,
                        planner.LaunchOptions(quality="lossless", profile="single", gpus=4, use_drafter=True),
                        free_cards=[0, 1, 2, 3],
                    )
                    assert_universal(plan_tp4)
                    self.assertEqual(arg(plan_tp4.command, "--cards"), "0,1,2,3")
                    self.assertEqual(arg(plan_tp4.command, "--draft"), str(draft_gguf.resolve()))
                    self.assertEqual(arg(plan_tp4.command, "--spec"), "7")
                    self.assertIn("TP=4", plan_tp4.topology_label)
                    self.assertIn(draft_gguf.name, plan_tp4.fidelity_badge)

                    # 3. TP=2 long-ctx with vision requested: --cards 4,5, 1M ctx; this fixture's universal_server.py
                    #    stub predates --vision, so the projector is not loaded (honest warning instead).
                    mmproj = td_path / "mmproj-Inkling-2-Mini.gguf"
                    mmproj.write_bytes(b"fake")
                    vis_entry = dataclasses.replace(resolved, vision_path=str(mmproj))
                    plan_tp2 = planner.build_launch_plan(
                        vis_entry,
                        planner.LaunchOptions(profile="long-ctx", gpus=2, use_drafter=False, use_vision=True),
                        free_cards=[4, 5],
                    )
                    assert_universal(plan_tp2)
                    self.assertEqual(arg(plan_tp2.command, "--cards"), "4,5")
                    self.assertEqual(arg(plan_tp2.command, "--ctx"), "1048576")
                    self.assertIn("vision mmproj not loaded", plan_tp2.quality_warning)
                    self.assertNotIn("--draft", plan_tp2.command)
                    with self.assertRaises(ValueError):
                        planner.build_launch_plan(
                            resolved, planner.LaunchOptions(gpus=2, ctx=2097152), free_cards=[4, 5])

                    # 4. Concurrent wide: one-card --slots per replica, no drafter / vision even when requested.
                    plan_wide = planner.build_launch_plan(
                        vis_entry,
                        planner.LaunchOptions(profile="concurrent", concurrency=32, ctx_per_session=8192, gpus=2,
                                              use_drafter=True, use_vision=True),
                        free_cards=[0, 1],
                    )
                    assert_universal(plan_wide)
                    self.assertEqual(arg(plan_wide.command, "--slots"), "16")
                    self.assertEqual(arg(plan_wide.command, "--ctx"), "8192")
                    self.assertEqual(arg(plan_wide.command, "--replicas"), "2")
                    self.assertEqual(arg(plan_wide.command, "--replica-cards"), "0;1")
                    self.assertNotIn("--cards", plan_wide.command)
                    self.assertNotIn("--draft", plan_wide.command)
                    self.assertNotIn("--vision", plan_wide.command)
                    self.assertEqual(plan_wide.concurrency, 32)
                    plan_wide1 = planner.build_launch_plan(
                        resolved, planner.LaunchOptions(profile="concurrent", concurrency=8, ctx_per_session=4096),
                        free_cards=[2])
                    self.assertEqual(arg(plan_wide1.command, "--slots"), "8")
                    self.assertEqual(arg(plan_wide1.command, "--card"), "2")
                    self.assertNotIn("--replicas", plan_wide1.command)

                # 5. bin/arcane alone also counts as the unified binary.
                (eng / "bin" / "b70_engine").unlink()
                (eng / "bin" / "arcane").write_bytes(b"fake-unified")
                plan_arc = planner.build_launch_plan(resolved, planner.LaunchOptions(), free_cards=[0])
                self.assertEqual(arg(plan_arc.command, "--engine-bin"), str(eng / "bin" / "arcane"))

                # 6. Without a native-Inkling universal_server.py the bundle is pre-M9: its server.py drives its
                #    b70_engine; without server.py either, a clean error.
                (eng / "serve" / "universal_server.py").unlink()
                with mock.patch.object(planner, "find_server_python", return_value=sys.executable):
                    plan_old = planner.build_launch_plan(resolved, planner.LaunchOptions(), free_cards=[0])
                self.assertEqual(plan_old.command, [sys.executable, str(eng / "server.py")])
                self.assertEqual(json.loads(Path(plan_old.temp_files[0]).read_text())["engine_bin"],
                                 str(eng / "bin" / "arcane"))
                Path(plan_old.temp_files[0]).unlink(missing_ok=True)
                (eng / "server.py").unlink()
                with mock.patch.object(planner, "find_installed_inkling2_engine", return_value=eng), \
                     self.assertRaisesRegex(RuntimeError, "incomplete"):
                    planner.Inkling2Adapter().plan(resolved, planner.LaunchOptions(), [0])

    def test_inkling2_pre_m9_bundle_keeps_legacy_server_py(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            home = td_path / "b70home"
            eng = home / "engines" / "inkling2-win48-bmg_g31-ubuntu2404-x86_64"
            (eng / "bin").mkdir(parents=True)
            for b in ("ink_run", "ink_run_multi"):
                (eng / "bin" / b).write_bytes(b"fake")
            (eng / "server.py").write_text("# fake", encoding="utf-8")
            gguf = _make_synthetic_gguf(td_path / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2", "Inkling-2-Mini")
            entry = catalog.ModelEntry(id="inkling-2-mini", name="Inkling", tier=1, engine="inkling2",
                                       architecture="inkling2", local_path=str(gguf))
            with mock.patch.dict(os.environ, {"B70_HOME": str(home), "B70_ENGINE_DIR": str(eng)}):
                with mock.patch.object(planner, "find_server_python", return_value=sys.executable):
                    plan = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])
                self.assertEqual(plan.command, [sys.executable, str(eng / "server.py")])
                cfg = json.loads(Path(plan.temp_files[0]).read_text())
                self.assertEqual(cfg["engine_bin"], str(eng / "bin" / "ink_run"))
                Path(plan.temp_files[0]).unlink(missing_ok=True)
                # Neither layout present: a clean, helpful error.
                (eng / "bin" / "ink_run").unlink()
                with mock.patch.object(planner, "find_installed_inkling2_engine", return_value=eng), \
                     self.assertRaisesRegex(RuntimeError, "incomplete"):
                    planner.Inkling2Adapter().plan(entry, planner.LaunchOptions(), [0])

    def _bundle(self, root: Path, name: str, universal_src: str, manifest: dict | None = None,
                on_card: bool = True) -> Path:
        eng = root / "engines" / name
        for sub in ("bin", "serve", "scripts"):
            (eng / sub).mkdir(parents=True)
        (eng / "bin" / "b70_engine").write_bytes(b"fake-unified")
        (eng / "server.py").write_text("# legacy inkling2 server.py", encoding="utf-8")
        (eng / "serve" / "universal_server.py").write_text(universal_src, encoding="utf-8")
        if on_card:
            (eng / "scripts" / "on-card.sh").write_text("#!/bin/sh\n", encoding="utf-8")
        if manifest is not None:
            (eng / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return eng

    PRE_M9_UNIVERSAL = (
        'ap.add_argument("--dflash", default="")\nap.add_argument("--slots", type=int, default=1)\n'
        "# pre-M9: no Inkling arches, no --draft\n"
    )
    M9_UNIVERSAL = (
        'INKLING2_ARCHS = ("inkling2", "inkling2_loop")\nap.add_argument("--draft", default="")\n'
    )

    def test_pinned_pre_m9_arcane_v11_bundle_selects_server_py(self):
        """arcane-v1.1-universal ships bin/b70_engine + a pre-M9 serve/universal_server.py (no --draft) + server.py."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            eng = self._bundle(td_path, "arcane-v1.1-universal-bmg_g31-ubuntu2404-x86_64", self.PRE_M9_UNIVERSAL,
                               manifest={"format": "b70-runtime-release-v1", "version": "v1.1-universal"})
            gguf = _make_synthetic_gguf(td_path / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2", "Inkling-2-Mini")
            entry = catalog.ModelEntry(id="inkling-2-mini", name="Inkling", tier=1, engine="inkling2",
                                       architecture="inkling2", local_path=str(gguf))
            self.assertFalse(downloader.inkling_native_serve_supported(eng))
            with mock.patch.dict(os.environ, {"B70_HOME": str(td_path), "B70_ENGINE_DIR": str(eng)}):
                self.assertEqual(downloader.find_installed_inkling2_engine(), eng)
                with mock.patch.object(planner, "find_server_python", return_value=sys.executable):
                    for opts, free in ((planner.LaunchOptions(), [0]),
                                       (planner.LaunchOptions(profile="concurrent", concurrency=8), [0])):
                        plan = planner.build_launch_plan(entry, opts, free_cards=free)
                        self.assertEqual(plan.command, [sys.executable, str(eng / "server.py")])
                        self.assertNotIn(str(eng / "serve" / "universal_server.py"), plan.command)
                        cfg = json.loads(Path(plan.temp_files[0]).read_text())
                        self.assertEqual(cfg["engine_bin"], str(eng / "bin" / "b70_engine"))
                        Path(plan.temp_files[0]).unlink(missing_ok=True)
            # A manifest flag is authoritative both ways; without one, the M9 server script is detected by content.
            (eng / "manifest.json").write_text(json.dumps({"inkling_native_serve": True}), encoding="utf-8")
            self.assertTrue(downloader.inkling_native_serve_supported(eng))
            (eng / "manifest.json").unlink()
            (eng / "serve" / "universal_server.py").write_text(self.M9_UNIVERSAL, encoding="utf-8")
            self.assertTrue(downloader.inkling_native_serve_supported(eng))
            (eng / "manifest.json").write_text(json.dumps({"inkling_native_serve": False}), encoding="utf-8")
            self.assertFalse(downloader.inkling_native_serve_supported(eng))

    def test_native_concurrent_honors_slots_replicas_and_never_legacy_on_card(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            eng = self._bundle(td_path, "arcane-v1.2-universal-bmg_g31-ubuntu2404-x86_64", self.M9_UNIVERSAL)
            gguf = _make_synthetic_gguf(td_path / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2", "Inkling-2-Mini")
            entry = catalog.ModelEntry(id="inkling-2-mini", name="Inkling", tier=1, engine="inkling2",
                                       architecture="inkling2", local_path=str(gguf))

            def arg(cmd, flag):
                return cmd[cmd.index(flag) + 1]

            with mock.patch.dict(os.environ, {"B70_HOME": str(td_path), "B70_ENGINE_DIR": str(eng)}), \
                    mock.patch.object(planner, "find_server_python", side_effect=AssertionError("legacy only")):
                plan = planner.build_launch_plan(
                    entry, planner.LaunchOptions(profile="concurrent", slots=4, replicas=2, replica_cards="0;1"),
                    free_cards=[0, 1, 2, 3])
                self.assertEqual(plan.command[1], str(eng / "serve" / "universal_server.py"))
                self.assertEqual(arg(plan.command, "--slots"), "4")
                self.assertEqual(arg(plan.command, "--replicas"), "2")
                self.assertEqual(arg(plan.command, "--replica-cards"), "0;1")
                self.assertEqual(arg(plan.command, "--card"), "0")
                self.assertEqual((plan.cards, plan.concurrency), ([0, 1], 8))
                # The bundle's legacy scripts/on-card.sh is never passed (it would pin every replica to card 0).
                self.assertNotIn("--on-card", plan.command)
                self.assertFalse(any(c.endswith("on-card.sh") for c in plan.command))

                plan = planner.build_launch_plan(
                    entry, planner.LaunchOptions(profile="concurrent", slots=6, replicas=3), free_cards=[2, 3, 4, 5])
                self.assertEqual((arg(plan.command, "--replica-cards"), arg(plan.command, "--slots")), ("2;3;4", "6"))
                plan = planner.build_launch_plan(
                    entry, planner.LaunchOptions(profile="concurrent", replica_cards="5;3"), free_cards=[0])
                self.assertEqual((arg(plan.command, "--replicas"), arg(plan.command, "--replica-cards")), ("2", "5;3"))

                for opts, err in (
                    (planner.LaunchOptions(profile="concurrent", replicas=2, replica_cards="0;1;2"), ValueError),
                    (planner.LaunchOptions(profile="concurrent", replica_cards="0,1;2,3"), ValueError),
                    (planner.LaunchOptions(profile="concurrent", replica_cards="0;0"), ValueError),
                    (planner.LaunchOptions(profile="concurrent", replica_cards=";"), ValueError),
                    (planner.LaunchOptions(profile="concurrent", slots=0), ValueError),
                    (planner.LaunchOptions(profile="concurrent", slots=33), ValueError),
                    (planner.LaunchOptions(profile="concurrent", replicas=0), ValueError),
                    (planner.LaunchOptions(profile="concurrent", replicas=2, cards=[0, 1, 2]), ValueError),
                    (planner.LaunchOptions(profile="concurrent", replicas=5), RuntimeError),
                    (planner.LaunchOptions(profile="single", slots=4), ValueError),
                    (planner.LaunchOptions(profile="single", replicas=2), ValueError),
                ):
                    with self.subTest(opts=opts), self.assertRaises(err):
                        planner.build_launch_plan(entry, opts, free_cards=[0, 1, 2, 3])

                # A wrapper the bundle declares universal-compatible is used; the legacy one never is.
                (eng / "scripts" / "card-universal.sh").write_text("#!/bin/sh\n", encoding="utf-8")
                (eng / "manifest.json").write_text(json.dumps(
                    {"inkling_native_serve": True, "universal_card_wrapper": "scripts/card-universal.sh"}),
                    encoding="utf-8")
                plan = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[1])
                self.assertEqual(arg(plan.command, "--on-card"), str((eng / "scripts" / "card-universal.sh").resolve()))


# ---- Wave-8V Track A audit fixes: request recovery in universal_server, and b70_engine argument checks ----------------
FAULTY_ENGINE_SCRIPT = r"""#!/usr/bin/env python3
# Mock b70_engine with the real serve loop's failure semantics: MOCK_FAIL="R:1,G:2" fails the 1st R and the 2nd G.
# A failed R/G/W leaves the engine needing R (F, G and W answer "@@ERR needs_reset" until R succeeds); a bad F answers
# "@@ERR bad_request" and changes nothing; every command gets exactly one final reply.
import os
import sys

fail = {}
for item in filter(None, os.environ.get("MOCK_FAIL", "").split(",")):
    cmd, n = item.split(":")
    fail.setdefault(cmd, set()).add(int(n))
seen = {}
log = os.environ.get("MOCK_LOG")
needs_reset = False
pending = -1
sys.stdout.write("@@READY arch=inkling2 ctx=64 kv=f16 vocab=16 eos=15 tp=1 slots=%s mtp=0 mtp_adaptive=0 tok=0 spec=none mode=lossless\n"
                 % (sys.argv[sys.argv.index("--slots") + 1] if "--slots" in sys.argv else "1"))
sys.stdout.flush()
for raw in sys.stdin:
    f = raw.split()
    if not f:
        continue
    cmd = f[0]
    seen[cmd] = seen.get(cmd, 0) + 1
    failing = seen[cmd] in fail.get(cmd, ())
    if log and cmd != "Q":
        with open(log, "a") as lf:
            lf.write(cmd + ("!" if failing else "") + "\n")
    out = []
    if cmd == "R":
        pending = -1
        if failing:
            needs_reset = True
            out.append("@@ERR failed R: mock")
        else:
            needs_reset = False
            out.append("@@OK")
    elif cmd == "F":
        if failing:
            pending = -1
            out.append("@@ERR bad_request token 99 is outside the vocabulary")
        elif needs_reset:
            pending = -1
            out.append("@@ERR needs_reset")
        else:
            pending = 1 + len(f) % 4
            out.append("@@FED %d %d 0.10" % (len(f) - 1, pending))
    elif cmd == "G":
        n = int(f[1])
        if needs_reset:
            out.append("@@ERR needs_reset")
        else:
            cur, gen = pending, 0
            pending = -1
            while cur >= 0 and gen < n:
                out.append("@@TOK %d" % cur)
                gen += 1
                cur = 1 + (cur % 4)
                if failing and gen == 2:
                    break
            if failing:
                needs_reset = True
                out.append("@@ERR failed G: mock")
            else:
                out.append("@@DONE %d 0.50" % gen)
    elif cmd == "W":
        if needs_reset:
            out.append("@@ERR needs_reset")
        elif failing:
            needs_reset = True
            out.append("@@ERR failed W: mock")
        else:
            toks = [2 + (int(t.split(":")[2]) % 3) for t in f[2:]]
            out.append("@@WTOK " + " ".join(str(t) for t in toks) + " 0.10")
    elif cmd == "Q":
        out.append("@@BYE")
    else:
        out.append("@@ERR unknown_cmd")
    sys.stdout.write("".join(line + "\n" for line in out))
    sys.stdout.flush()
    if cmd == "Q":
        break
"""


class TestWave8vServeRecoveryAndDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        srv_dir = CLI_ROOT.parent / "arcane" / "serve"
        if str(srv_dir) not in sys.path:
            sys.path.insert(0, str(srv_dir))
        import universal_server  # type: ignore
        cls.us = universal_server

    def _worker(self, td: Path, fail: str, slots: int = 1):
        mock_bin = td / "faulty_b70_engine.py"
        mock_bin.write_text(FAULTY_ENGINE_SCRIPT, encoding="utf-8")
        mock_bin.chmod(0o755)
        log = td / "commands.log"
        with mock.patch.dict(os.environ, {"MOCK_FAIL": fail, "MOCK_LOG": str(log)}):
            w = self.us.EngineWorker(engine_bin=str(mock_bin), on_card=None, card=0, cards="", gguf="/tmp/x.gguf",
                                     ctx=64, kv="f16", slots=slots)
        return w, log

    def _generate(self, w, n: int = 3):
        toks: list[int] = []
        gen_n, reason = w.generate_with_reason([1, 2, 3], n, [15], toks.append)
        return gen_n, reason, toks

    def test_failed_reset_prefill_or_generation_keeps_the_stream_in_step(self):
        # Every failure is raised to the caller, and the next request reads its own replies (no leftover lines).
        for fail, err_cls, expect in (
            ("R:1", RuntimeError, "reset failed"),
            ("F:1", self.us.ChatRequestError, "bad_request"),
            ("G:1", RuntimeError, "failed G"),
        ):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as td:
                w, log = self._worker(Path(td), fail)
                try:
                    with self.assertRaises(err_cls) as cm:
                        self._generate(w)
                    self.assertIn(expect, str(cm.exception))
                    gen_n, reason, toks = self._generate(w)
                    self.assertEqual((gen_n, reason, toks), (3, "length", [1, 2, 3]))
                    self.assertEqual(log.read_text().split(), ["R" + ("!" if fail == "R:1" else ""),
                                                               "F" + ("!" if fail == "F:1" else ""),
                                                               "G" + ("!" if fail == "G:1" else ""),
                                                               "R", "R", "F", "G"])
                    self.assertEqual(w.recovery_resets, 1)
                finally:
                    w.close()

    def test_reset_command(self):
        with tempfile.TemporaryDirectory() as td:
            w, _ = self._worker(Path(td), "R:2")
            try:
                w.reset()
                with self.assertRaises(RuntimeError):
                    w.reset()
                w.reset()
            finally:
                w.close()

    def test_wide_scheduler_resets_the_engine_after_a_failed_step(self):
        with tempfile.TemporaryDirectory() as td:
            w, log = self._worker(Path(td), "W:2", slots=2)
            sched = self.us.ContinuousBatchScheduler(w)
            try:
                with self.assertRaises(RuntimeError):
                    sched.generate_with_reason([1, 2], 4, [15], lambda t: None)
                # The scheduler cleared the engine (R) and the next request runs.
                got: list[int] = []
                gen_n, reason = sched.generate_with_reason([3], 3, [15], got.append)
                self.assertEqual((gen_n, reason), (3, "length"))
                cmds = log.read_text().split()
                self.assertEqual(cmds[:3], ["W", "W!", "R"])
                self.assertTrue(all(c == "W" for c in cmds[3:]))
            finally:
                sched.close()
                w.close()

    # b70_engine --print-dispatch runs the launch checks: invalid --cards / --slots and bad Inkling topologies exit 2.
    def _engine_bin(self) -> Path:
        override = os.environ.get("B70_ENGINE_BIN")
        eng_root = CLI_ROOT.parent / "arcane"
        binary = Path(override) if override else eng_root / "build" / "b70_engine"
        if not binary.is_file() or not os.access(binary, os.X_OK):
            self.skipTest(f"SKIPPED: no b70_engine binary at {binary} (build it, or set B70_ENGINE_BIN)")
        if not override:
            sources = [
                eng_root / "tools" / "b70_engine.cpp",
                eng_root / "tools" / "b70_cli_args.hpp",
                eng_root / "include" / "runtime" / "tp_p2p_ink_host.hpp",
            ]
            newest = max(p.stat().st_mtime for p in sources)
            if binary.stat().st_mtime < newest:
                self.skipTest(f"SKIPPED: {binary} is older than tools/b70_engine.cpp, tools/b70_cli_args.hpp, or "
                              "shared/tp_p2p_ink_host.hpp; rebuild it (or set B70_ENGINE_BIN) to check the current "
                              "argument rules")
        return binary

    def _engine_env(self, extra=None):
        # Every environment knob the Inkling dispatch reads is cleared, so a caller's shell cannot change a verdict.
        # B70_MODE too: since Wave-15F a non-lossless mode selects partial TP sums on 2 / 4 cards by itself.
        ink_env = ("INK_TP_EXACT", "INK_TP_REPLICATED", "INK_TP_PLACE", "INK_TP_HEADS", "INK_SPLIT_PIPE",
                   "INK_NVFP4_DPAS_NONLOSSLESS", "B70_INKLING_NV_COMPACT",
                   "INK_CACHE_SAVE", "INK_CACHE_LOAD", "INK_SAVE_CACHE", "INK_LOAD_CACHE", "B70_MODE")
        env = {k: v for k, v in os.environ.items() if k not in ink_env}
        lib_dirs = [
            "/opt/intel/oneapi/compiler/latest/lib",
            "/opt/intel/oneapi/umf/latest/lib",
            "/opt/intel/oneapi/tcm/latest/lib",
            "/opt/intel/oneapi/tbb/latest/lib/intel64/gcc4.8",
        ]
        existing = [d for d in lib_dirs if os.path.isdir(d)]
        if existing:
            cur = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(existing + ([cur] if cur else []))
        if extra:
            env.update(extra)
        return env

    def _dispatch(self, binary: Path, gguf: Path, *args: str, extra_env=None):
        import subprocess
        return subprocess.run([str(binary), "--model", str(gguf), "--print-dispatch", *args], capture_output=True,
                              text=True, timeout=120, env=self._engine_env(extra_env))

    def test_print_dispatch_rejects_invalid_cards_and_slots(self):
        binary = self._engine_bin()
        with tempfile.TemporaryDirectory() as td:
            gguf = _make_synthetic_gguf(Path(td) / "ink.gguf", "inkling2", "Inkling-2-Mini")
            ok = self._dispatch(binary, gguf, "--cards", "0,1")
            if ok.returncode == 127 and "cannot open shared object file" in ok.stderr:
                self.skipTest(f"SKIPPED: runtime shared libs unavailable ({ok.stderr.strip()})")
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("backend=inkling2-native", ok.stdout)
            self.assertIn("mode=lossless", ok.stdout)
            for args in (["--cards", "0,0"], ["--cards", "-1"], ["--cards", "0,x"], ["--cards", ""], ["--cards", "0,,1"],
                         ["--cards", "0,1,2"], ["--slots", "0"], ["--slots", "-4"], ["--slots", "65"], ["--slots", "2x"],
                         ["--slots", "4", "--cards", "0,1"], ["--inkling2-legacy", "--slots", "16", "--cards", "0,1"],
                         ["--inkling2-legacy", "--wide", "--cards", "0,1"],
                         ["--draft", "/tmp/none.gguf", "--spec", "9"], ["--draft", "/tmp/none.gguf", "--spec", "0"],
                         ["--ctx", "0"], ["--card", "-2"]):
                with self.subTest(args=args):
                    r = self._dispatch(binary, gguf, *args)
                    self.assertEqual(r.returncode, 2, f"{args}: rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}")
                    self.assertNotIn("DISPATCH", r.stdout)

    def test_print_dispatch_deepseek41_dspark_draft(self):
        # Wave-17J: deepseek41 takes --draft <dspark.gguf> [--spec 1..5] (default 5). The draft must be a readable,
        # non-empty regular file, --spec needs --draft, and --dflash / --mtp > 0 stay refused: all exit 2 before any
        # weight loads.
        binary = self._engine_bin()
        six = ("--cards", "0,1,2,3,4,5")
        with tempfile.TemporaryDirectory() as td:
            gguf = _make_synthetic_gguf(Path(td) / "ds41.gguf", "deepseek41", "DeepSeek-V4.1-Flash")
            draft = Path(td) / "dspark.gguf"
            draft.write_bytes(b"GGUF" + b"\0" * 60)
            empty = Path(td) / "empty.gguf"
            empty.write_bytes(b"")
            probe = self._dispatch(binary, gguf, *six)
            if probe.returncode == 127 and "cannot open shared object file" in probe.stderr:
                self.skipTest(f"SKIPPED: runtime shared libs unavailable ({probe.stderr.strip()})")
            self.assertEqual(probe.returncode, 0, probe.stderr)
            self.assertIn("arch=deepseek41", probe.stdout)
            self.assertIn(" spec=0 ", probe.stdout)
            for mode in ("lossless", "balanced", "speed"):
                with self.subTest(mode=mode):
                    r = self._dispatch(binary, gguf, *six, "--mode", mode,
                                       extra_env={"B70_DSV41_SPEED_TOPK": ""})
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertIn(f" mode={mode} ", r.stdout)
                    self.assertIn(" kv=f16 ", r.stdout)
                    self.assertEqual(" topk=5 delta=0" in r.stdout, mode == "speed")
            r = self._dispatch(binary, gguf, *six, "--mode", "speed", "--draft", str(draft),
                               "--speed-topk", "4", "--speed-delta", "0.125",
                               extra_env={"B70_DSV41_SPEED_TOPK": "5"})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(" spec=5 mode=speed ", r.stdout)
            self.assertIn(" topk=4 delta=0.125 dspark_p_min_default=0.30", r.stdout)
            for args, spec in ((["--draft", str(draft)], 5), (["--draft", str(draft), "--spec", "1"], 1),
                               (["--draft", str(draft), "--spec", "5"], 5)):
                with self.subTest("accepted", args=args):
                    r = self._dispatch(binary, gguf, *six, *args)
                    self.assertEqual(r.returncode, 0, f"{args}: rc={r.returncode} stderr={r.stderr!r}")
                    self.assertIn(f" spec={spec} ", r.stdout)
            for args in (["--spec", "3"], ["--draft", str(draft), "--spec", "0"], ["--draft", str(draft), "--spec", "6"],
                         ["--draft", str(Path(td) / "missing.gguf")], ["--draft", str(empty)], ["--draft", td],
                         ["--draft", str(draft), "--mtp", "2"], ["--dflash", td],
                         ["--mode", "speed", "--kv", "q8_0"], ["--mode", "speed", "--speed-topk", "-1"]):
                with self.subTest("refused", args=args):
                    r = self._dispatch(binary, gguf, *six, *args)
                    self.assertEqual(r.returncode, 2, f"{args}: rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}")
                    self.assertNotIn("DISPATCH", r.stdout)

    def test_print_dispatch_refuses_partial_tp_sums_under_lossless(self):
        binary = self._engine_bin()
        with tempfile.TemporaryDirectory() as td:
            gguf = _make_synthetic_gguf(Path(td) / "ink.gguf", "inkling2", "Inkling-2-Mini")
            r = self._dispatch(binary, gguf, "--cards", "0,1", extra_env={"INK_TP_EXACT": "0"})
            if r.returncode == 127 and "cannot open shared object file" in r.stderr:
                self.skipTest(f"SKIPPED: runtime shared libs unavailable ({r.stderr.strip()})")
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("INK_TP_EXACT=0", r.stderr)
            r = self._dispatch(binary, gguf, "--cards", "0,1", "--mode", "balanced", extra_env={"INK_TP_EXACT": "0"})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("mode=balanced tp_sums=partial", r.stdout)

    def test_print_dispatch_auto_partial_tp_sums(self):
        # Wave-15F: with INK_TP_EXACT unset, --mode balanced / speed (or B70_MODE) on 2 or 4 cards selects partial TP sums
        # by itself. Judged on the requested mode (never the KV-derived one), an explicit INK_TP_EXACT wins verbatim, and
        # non-default placements, replicated experts, one card and the wide graph keep exact sums.
        binary = self._engine_bin()
        with tempfile.TemporaryDirectory() as td:
            gguf = _make_synthetic_gguf(Path(td) / "ink.gguf", "inkling2", "Inkling-2-Mini")
            probe = self._dispatch(binary, gguf, "--cards", "0,1,2,3")
            if probe.returncode == 127 and "cannot open shared object file" in probe.stderr:
                self.skipTest(f"SKIPPED: runtime shared libs unavailable ({probe.stderr.strip()})")
            partial = (
                (["--mode", "balanced", "--cards", "0,1,2,3"], None, "balanced"),
                (["--mode", "balanced", "--cards", "0,1"], None, "balanced"),
                (["--mode", "speed", "--cards", "0,1,2,3"], None, "speed"),
                (["--cards", "0,1,2,3"], {"B70_MODE": "balanced"}, "balanced"),
                (["--mode", "balanced", "--kv", "q8_0", "--cards", "0,1,2,3"], None, "balanced"),
                (["--mode", "balanced", "--cards", "0,1,2,3"], {"INK_TP_EXACT": ""}, "balanced"),
                (["--mode", "balanced", "--cards", "0,1"], {"INK_TP_PLACE": "0"}, "balanced"),
                (["--mode", "balanced", "--cards", "0,1"], {"INK_TP_PLACE": "1"}, "balanced"),
                (["--mode", "speed", "--cards", "0,1,2,3"], {"INK_TP_EXACT": "0"}, "speed"),
            )
            for args, env, mode in partial:
                with self.subTest("partial", args=args, env=env):
                    r = self._dispatch(binary, gguf, *args, extra_env=env)
                    self.assertEqual(r.returncode, 0, f"{args} {env}: {r.stderr}")
                    self.assertIn(f"mode={mode} tp_sums=partial", r.stdout)
            exact = (
                (["--cards", "0,1,2,3"], None, "lossless", "off"),
                (["--mode", "lossless", "--cards", "0,1,2,3"], None, "lossless", "off"),
                (["--kv", "q8_0", "--cards", "0,1,2,3"], None, "lossless", "off"),
                (["--mode", "balanced", "--cards", "0,1,2,3"], {"INK_TP_EXACT": "1"}, "balanced", "off"),
                (["--mode", "speed", "--cards", "0,1"], {"INK_TP_EXACT": "1"}, "speed", "off"),
                (["--mode", "balanced", "--cards", "0,1"], {"INK_TP_PLACE": "2"}, "balanced", "off"),
                (["--mode", "balanced", "--cards", "0,1"],
                 {"INK_TP_PLACE": str(Path(td) / "place.txt")}, "balanced", "off"),
                (["--mode", "balanced", "--cards", "0,1,2,3"], {"INK_TP_REPLICATED": "1"}, "balanced", "off"),
                (["--mode", "balanced", "--card", "0"], None, "balanced", "on"),
                (["--mode", "balanced", "--slots", "4"], None, "balanced", "on"),
            )
            for args, env, mode, dpas in exact:
                with self.subTest("exact", args=args, env=env):
                    r = self._dispatch(binary, gguf, *args, extra_env=env)
                    self.assertEqual(r.returncode, 0, f"{args} {env}: rc={r.returncode} stderr={r.stderr!r}")
                    self.assertIn(f"mode={mode} tp_sums=exact nvfp4_dpas={dpas}", r.stdout)
            r = self._dispatch(binary, gguf, "--mode", "lossless", "--kv", "q8_0", "--cards", "0,1,2,3")
            self.assertEqual(r.returncode, 2, f"rc={r.returncode} stdout={r.stdout!r}")
            self.assertNotIn("DISPATCH", r.stdout)
            self.assertIn("requires --kv f16", r.stderr)
            for args in (["--cards", "0,1,2,3"], ["--mode", "lossless", "--cards", "0,1"],
                         ["--mode", "lossless", "--kv", "q8_0", "--cards", "0,1,2,3"]):
                with self.subTest("explicit INK_TP_EXACT=0 under lossless", args=args):
                    r = self._dispatch(binary, gguf, *args, extra_env={"INK_TP_EXACT": "0"})
                    self.assertEqual(r.returncode, 2, f"{args}: rc={r.returncode} stdout={r.stdout!r}")
                    self.assertNotIn("DISPATCH", r.stdout)
                    self.assertIn("INK_TP_EXACT=0", r.stderr)

    def test_print_dispatch_nvfp4_dpas_mode_guard(self):
        binary = self._engine_bin()
        knob = "INK_NVFP4_DPAS_NONLOSSLESS"
        with tempfile.TemporaryDirectory() as td:
            gguf = _make_synthetic_gguf(Path(td) / "ink.gguf", "inkling2", "Inkling-2-Mini")
            cases = (
                (["--card", "0", "--kv", "q8_0"], {}, "lossless tp_sums=exact nvfp4_dpas=off"),
                (["--card", "0"], {"B70_MODE": "speed", knob: ""}, "speed tp_sums=exact nvfp4_dpas=on"),
                (["--card", "0", "--mode", "balanced"], {knob: "1"}, "balanced tp_sums=exact nvfp4_dpas=on"),
                (["--card", "0", "--mode", "balanced", "--ctx", "3"], {}, "balanced tp_sums=exact nvfp4_dpas=off"),
                (["--card", "0", "--mode", "balanced"], {knob: "0"}, "lossless tp_sums=exact nvfp4_dpas=off"),
                (["--cards", "0,1", "--mode", "balanced"], {knob: "0"}, "balanced tp_sums=partial nvfp4_dpas=off"),
                (["--cards", "0,1,2,3", "--mode", "speed"], {}, "speed tp_sums=partial nvfp4_dpas=on"),
                (["--card", "0", "--mode", "speed"], {"B70_INKLING_NV_COMPACT": "0"}, "speed tp_sums=exact nvfp4_dpas=off"),
                (["--wide", "--mode", "speed"], {knob: "1"}, "speed tp_sums=exact nvfp4_dpas=on"),
            )
            for args, env, want in cases:
                with self.subTest(args=args, env=env):
                    r = self._dispatch(binary, gguf, *args, extra_env=env)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertIn("mode=" + want, r.stdout)
            for args in ([], ["--mode", "lossless"], ["--kv", "q8_0"], ["--mode", "lossless", "--wide"]):
                with self.subTest(lossless=args):
                    r = self._dispatch(binary, gguf, *args, extra_env={knob: "1"})
                    self.assertEqual(r.returncode, 2, r.stderr)
                    self.assertIn(knob + "=1", r.stderr)
                    self.assertNotIn("DISPATCH", r.stdout)
            r = self._dispatch(binary, gguf, "--mode", "speed", extra_env={knob: "invalid"})
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn(knob, r.stderr)

    def test_inkling_sum_plan_resolver_host_only(self):
        # The launcher's sum-mode rule (shared/tp_p2p_ink_host.hpp resolve_sum_plan), compiled host-only with g++: runs
        # before b70_engine is rebuilt and checks the rule itself, independent of the binary.
        import shutil
        import subprocess
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("SKIPPED: g++ not found (host-only resolve_sum_plan check)")
        shared = CLI_ROOT.parent / "arcane" / "include" / "runtime"
        src = r"""
#include "tp_p2p_ink_host.hpp"
#include <cstdio>
#include <iostream>
#include <string>
static const char *arg(const std::string &s) { return s == "-" ? nullptr : s == "@" ? "" : s.c_str(); }
int main() {
    std::string e, p, r;
    int world, wide, lossless;
    while (std::cin >> e >> p >> r >> world >> wide >> lossless) {
        const auto plan = b70::ink_p2p::resolve_sum_plan(arg(e), arg(p), arg(r), world, wide != 0, lossless != 0);
        std::printf("%d %d %d\n", plan.partial ? 1 : 0, plan.automatic ? 1 : 0,
                    b70::ink_p2p::sum_mode_error(plan.partial, lossless != 0).empty() ? 0 : 2);
    }
    return 0;
}
"""
        # (INK_TP_EXACT, INK_TP_PLACE, INK_TP_REPLICATED, world, wide, lossless requested) -> (partial, automatic, exit)
        # "-" = unset, "@" = set but empty.
        cases = [
            (("-", "-", "-", 4, 0, 0), (1, 1, 0)),      # --mode balanced, TP 4: auto partial
            (("-", "-", "-", 2, 0, 0), (1, 1, 0)),      # TP 2
            (("@", "@", "@", 4, 0, 0), (1, 1, 0)),      # empty values read as unset
            (("-", "0", "-", 2, 0, 0), (1, 1, 0)),      # contiguous placement
            (("-", "1", "-", 2, 0, 0), (1, 1, 0)),      # 1 = default
            (("-", "-", "-", 4, 0, 1), (0, 0, 0)),      # lossless (default, or --kv q8_0 alone): exact
            (("1", "-", "-", 4, 0, 0), (0, 0, 0)),      # explicit INK_TP_EXACT=1 wins
            (("0", "-", "-", 4, 0, 0), (1, 0, 0)),      # explicit INK_TP_EXACT=0, non-lossless
            (("0", "-", "-", 4, 0, 1), (1, 0, 2)),      # explicit INK_TP_EXACT=0 under lossless: exit 2
            (("0", "-", "-", 3, 0, 0), (1, 0, 0)),      # explicit stays verbatim (topology is checked elsewhere)
            (("-", "2", "-", 2, 0, 0), (0, 0, 0)),      # shared-expert placement needs exact sums
            (("-", "/tmp/t", "-", 2, 0, 0), (0, 0, 0)),  # table file needs exact sums
            (("-", "contiguous", "-", 2, 0, 0), (0, 0, 0)),  # not a placement keyword (a file path): exact
            (("-", "-", "1", 4, 0, 0), (0, 0, 0)),      # replicated experts: no partial sums
            (("0", "-", "1", 4, 0, 1), (0, 0, 0)),      # replicated: INK_TP_EXACT=0 has nothing to sum, no exit 2
            (("-", "-", "-", 1, 0, 0), (0, 0, 0)),      # one card
            (("-", "-", "-", 3, 0, 0), (0, 0, 0)),      # TP 3 is not an Inkling topology
            (("-", "-", "-", 1, 1, 0), (0, 0, 0)),      # wide graph
            (("0", "-", "-", 1, 1, 1), (0, 0, 0)),      # wide graph ignores INK_TP_EXACT=0
        ]
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "sum_plan.cpp"
            exe = Path(td) / "sum_plan"
            cpp.write_text(src, encoding="utf-8")
            c = subprocess.run([gxx, "-std=c++20", "-O0", "-Wall", "-Wextra", "-Werror", f"-I{shared}", str(cpp), "-o",
                                str(exe)], capture_output=True, text=True, timeout=300)
            self.assertEqual(c.returncode, 0, c.stderr)
            stdin = "".join(" ".join(str(v) for v in inp) + "\n" for inp, _ in cases)
            r = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            got = [tuple(int(x) for x in line.split()) for line in r.stdout.splitlines()]
            self.assertEqual(len(got), len(cases))
            for (inp, want), g in zip(cases, got):
                with self.subTest(case=inp):
                    self.assertEqual(g, want)

    def test_inkling_sum_plan_wiring_in_launcher_source(self):
        # Source-order guard for b70_engine.cpp (valid before a rebuild): the sum plan is resolved from the pre-KV
        # requested mode before the dispatch is printed, and INK_TP_EXACT=0 is set only after the --print-dispatch return.
        src = (CLI_ROOT.parent / "arcane" / "tools" / "b70_engine.cpp").read_text(
            encoding="utf-8")
        start = src.index("if (is_inkling2_arch(detected_arch)) {")
        block = src[start:src.index("CliInklingEngine eng(", start)]
        self.assertIn("ink_requested = mode_explicit ? mode_requested : b70::QualityMode::Lossless", block)
        resolve = block.index("resolve_sum_plan(")
        self.assertLess(block.index("ink_requested = mode_explicit"), resolve)
        self.assertIn("ink_requested == b70::QualityMode::Lossless", block[resolve:resolve + 200])
        printed = block.index("if (print_dispatch) {")
        setenv_at = block.index('setenv("INK_TP_EXACT", "0", 1)')
        self.assertLess(resolve, printed)
        self.assertLess(printed, setenv_at)
        self.assertLess(printed, block.index('setenv("INK_NVFP4_DPAS_NONLOSSLESS", "1", 1)'))
        self.assertIn("if (ink_sums.automatic) setenv(", block)
        self.assertNotIn("partial_sums_selected(", block)

    def test_print_dispatch_routes_vision_to_the_native_graph(self):
        # Wave-8W M7: --vision runs on the native graph (one sequence, any TP); the native wide graph has no image
        # encoder or prefix cache (exit 2 before anything loads). M9: --inkling2-legacy is retired (exit 2).
        binary = self._engine_bin()
        with tempfile.TemporaryDirectory() as td:
            gguf = _make_synthetic_gguf(Path(td) / "ink.gguf", "inkling2", "Inkling-2-Mini")
            mmproj = str(Path(td) / "mmproj-BF16.gguf")
            r = self._dispatch(binary, gguf, "--vision", mmproj)
            if r.returncode == 127 and "cannot open shared object file" in r.stderr:
                self.skipTest(f"SKIPPED: runtime shared libs unavailable ({r.stderr.strip()})")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("backend=inkling2-native", r.stdout)
            self.assertIn(f"vision={mmproj}", r.stdout)
            r = self._dispatch(binary, gguf, "--vision", mmproj, "--cards", "0,1")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("backend=inkling2-native", r.stdout)
            r = self._dispatch(binary, gguf, "--vision", mmproj, "--inkling2-legacy")
            self.assertEqual(r.returncode, 2, r.stdout)
            self.assertNotIn("DISPATCH", r.stdout)
            self.assertIn("retired in M9", r.stderr)
            r = self._dispatch(binary, gguf)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("vision=none", r.stdout)
            for args in (["--vision", mmproj, "--slots", "4"], ["--cache-save", str(Path(td) / "c.state"), "--wide"]):
                with self.subTest(args=args):
                    r = self._dispatch(binary, gguf, *args)
                    self.assertEqual(r.returncode, 2, f"{args}: rc={r.returncode} stdout={r.stdout!r}")
                    self.assertNotIn("DISPATCH", r.stdout)

    def test_print_dispatch_vision_and_cache_rules(self):
        # Wave-8W Codex fixes: option values are required, the native graph takes --vision / --cache-* at TP = 1, 2, 4,
        # other models never, and INK_TP_HEADS is checked before a dispatch is printed (exit 2, nothing printed on
        # stdout). M9: every legacy combination exits 2 because the Mega-Win #62 backend is retired.
        binary = self._engine_bin()
        with tempfile.TemporaryDirectory() as td:
            gguf = _make_synthetic_gguf(Path(td) / "ink.gguf", "inkling2", "Inkling-2-Mini")
            other = _make_synthetic_gguf(Path(td) / "llama.gguf", "llama", "Custom Llama 8B")
            mmproj = str(Path(td) / "mmproj-BF16.gguf")
            state = str(Path(td) / "prefix.inkn")
            r = self._dispatch(binary, gguf, "--vision", mmproj, "--cards", "0,1,2,3")
            if r.returncode == 127 and "cannot open shared object file" in r.stderr:
                self.skipTest(f"SKIPPED: runtime shared libs unavailable ({r.stderr.strip()})")

            def ok(*args, env=None, want=()):
                r = self._dispatch(binary, gguf, *args, extra_env=env)
                self.assertEqual(r.returncode, 0, f"{args} {env}: {r.stderr}")
                for w in want:
                    self.assertIn(w, r.stdout)
                return r

            def refused(*args, env=None, model=None, msg=None):
                r = self._dispatch(binary, model or gguf, *args, extra_env=env)
                self.assertEqual(r.returncode, 2, f"{args} {env}: rc={r.returncode} stdout={r.stdout!r}")
                self.assertNotIn("DISPATCH", r.stdout)
                if msg:
                    self.assertIn(msg, r.stderr)

            with self.subTest("native TP=4 vision"):
                ok("--vision", mmproj, "--cards", "0,1,2,3",
                   want=("backend=inkling2-native", "cards=0,1,2,3", f"vision={mmproj}"))
            with self.subTest("cache load / save dispatch"):
                ok("--cache-load", state, want=(f"cache_load={state}", "cache_save=none"))
                ok("--cache-save", state, "--cards", "0,1", want=("cache_load=none", f"cache_save={state}"))
                ok(env={"INK_CACHE_LOAD": state}, want=(f"cache_load={state}",))
                ok(env={"INK_LOAD_CACHE": state}, want=(f"cache_load={state}",))
                ok(env={"INK_SAVE_CACHE": state}, want=(f"cache_save={state}",))
                ok(want=("vision=none", "cache_load=none", "cache_save=none"))
            for args in (["--vision"], ["--vision", "--cards", "0,1"], ["--cache-load"], ["--cache-save", ""],
                         ["--cache-load", "-x"], ["--cards", "0", "--cache-save"]):
                with self.subTest("missing value", args=args):
                    refused(*args, msg="needs a file path")
            with self.subTest("non-VLM model --vision", args=["--vision", mmproj]):
                refused("--vision", mmproj, model=other,
                        msg="--vision requires Inkling-2, qwen35, qwen35moe, qwen4exp, gemma4, lfm3, lfm2, "
                            "lfm2moe or muse-glimmer")
            for args in (["--cache-load", state], ["--cache-save", state]):
                with self.subTest("non-Inkling model", args=args):
                    refused(*args, model=other, msg="Inkling-2 options")
            for args, env in ((["--inkling2-legacy", "--cards", "0,1", "--vision", mmproj], None),
                              (["--inkling2-legacy", "--cards", "0,1,2,3", "--cache-load", state], None),
                              (["--inkling2-legacy", "--wide", "--cache-save", state], None),
                              (["--inkling2-legacy", "--slots", "2", "--vision", mmproj], None),
                              (["--vision", mmproj], {"INK_SPLIT_PIPE": "1"}),
                              (["--cards", "0,1", "--cache-load", state], {"INK_SPLIT_PIPE": "1"})):
                with self.subTest("retired legacy combination", args=args, env=env):
                    refused(*args, env=env, msg="retired in M9")
            with self.subTest("retired legacy backend: one card with files and plain TP are refused too"):
                refused("--inkling2-legacy", "--cache-load", state, msg="retired in M9")
                refused("--inkling2-legacy", "--cards", "0,1", msg="retired in M9")
            for value in ("bogus", "2", "FULL", " 1"):
                with self.subTest("INK_TP_HEADS", value=value):
                    refused(env={"INK_TP_HEADS": value}, msg="INK_TP_HEADS=")
                    refused("--cards", "0,1", env={"INK_TP_HEADS": value}, msg="INK_TP_HEADS=")
            for value in ("0", "1", "full"):
                with self.subTest("INK_TP_HEADS ok", value=value):
                    ok("--cards", "0,1", env={"INK_TP_HEADS": value}, want=("backend=inkling2-native",))

    def test_m9_retired_legacy_entry_points_exit_2_and_native_modes_dispatch(self):
        # M9: the Mega-Win #62 TUs are no longer built in. Every old way into them exits 2 with the retirement message
        # before anything loads; every native Inkling-2-Mini mode still reports a dispatch.
        import subprocess
        binary = self._engine_bin()
        with tempfile.TemporaryDirectory() as td:
            gguf = _make_synthetic_gguf(Path(td) / "ink.gguf", "inkling2", "Inkling-2-Mini")
            draft = _make_synthetic_gguf(Path(td) / "dflash2.gguf", "inkling2_draft", "DFlash2")
            mmproj = str(Path(td) / "mmproj-BF16.gguf")
            state = str(Path(td) / "prefix.inkn")
            probe = self._dispatch(binary, gguf)
            if probe.returncode == 127 and "cannot open shared object file" in probe.stderr:
                self.skipTest(f"SKIPPED: runtime shared libs unavailable ({probe.stderr.strip()})")

            def run(argv, env=None):
                return subprocess.run(argv, capture_output=True, text=True, timeout=120, env=self._engine_env(env))

            retired = {
                "--inkling2-legacy": [str(binary), "--model", str(gguf), "--print-dispatch", "--inkling2-legacy"],
                "INK_SPLIT_PIPE": [str(binary), "--model", str(gguf), "--print-dispatch"],
                "--inkling2-single": [str(binary), "--inkling2-single", str(gguf), "0", "/dev/null", "4", "512"],
                "--inkling2-wide": [str(binary), "--inkling2-wide", str(gguf), "0", "/dev/null", "4", "512"],
                "-multi-bench": [str(binary), "-multi-bench", "4", "8", "512", str(gguf), "0", "/dev/null"],
                "positional": [str(binary), str(gguf), "0", "/dev/null", "4", "512"],
            }
            for name, argv in retired.items():
                with self.subTest("retired", entry=name):
                    r = run(argv, {"INK_SPLIT_PIPE": "1"} if name == "INK_SPLIT_PIPE" else None)
                    self.assertEqual(r.returncode, 2, f"{name}: rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}")
                    self.assertNotIn("DISPATCH", r.stdout)
                    self.assertIn("retired in M9", r.stderr)
            for name in ("ink_run", "ink_run_multi"):
                with self.subTest("retired program name", name=name):
                    link = Path(td) / name
                    link.symlink_to(binary)
                    r = run([str(link), str(gguf), "0", "/dev/null", "4", "512"])
                    self.assertEqual(r.returncode, 2, f"{name}: rc={r.returncode} stderr={r.stderr!r}")
                    self.assertIn("retired in M9", r.stderr)
            with self.subTest("INK_SPLIT_PIPE=0 is off"):
                r = self._dispatch(binary, gguf, extra_env={"INK_SPLIT_PIPE": "0"})
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("backend=inkling2-native", r.stdout)
            native = (
                (["--card", "0"], ("backend=inkling2-native ", "cards=0 ", "slots=1 ")),
                (["--cards", "0,1"], ("backend=inkling2-native ", "cards=0,1 ")),
                (["--cards", "0,1,2,3"], ("backend=inkling2-native ", "cards=0,1,2,3 ")),
                (["--cards", "0,1", "--draft", str(draft)], ("backend=inkling2-native ", f"draft={draft} ", "spec=7 ")),
                (["--slots", "32"], ("backend=inkling2-wide-native ", "slots=32 ")),
                (["--wide", "--slots", "2"], ("backend=inkling2-wide-native ", "slots=2 ")),
                (["--cards", "0,1,2,3", "--vision", mmproj], ("backend=inkling2-native ", f"vision={mmproj} ")),
                (["--cache-save", state], ("backend=inkling2-native ", f"cache_save={state}")),
                (["--cards", "0,1", "--cache-load", state], ("backend=inkling2-native ", f"cache_load={state} ")),
            )
            for args, want in native:
                with self.subTest("native", args=args):
                    r = self._dispatch(binary, gguf, *args)
                    self.assertEqual(r.returncode, 0, f"{args}: {r.stderr}")
                    for w in want:
                        self.assertIn(w, r.stdout)
                    self.assertNotIn("legacy", r.stdout)


class TestM9LegacyInklingTUsRetired(unittest.TestCase):
    # Binary-free: the build no longer compiles or links the legacy wrapper TUs, and the engine source has no way
    # back into them.
    ENG = Path(__file__).resolve().parent.parent / "arcane"

    def test_wrapper_tus_deleted_and_core_native_tus_built(self):
        for name in ("inkling2_single_tu.cpp", "inkling2_wide_tu.cpp", "inkling2_backend.hpp"):
            self.assertFalse((self.ENG / "src" / name).exists(), name)
        build = (self.ENG / "scripts" / "build.sh").read_text(encoding="utf-8")
        for needle in ("inkling2_single_tu", "inkling2_wide_tu", "B70_NO_INKLING", "$HERE/../inkling2"):
            self.assertNotIn(needle, build)
        for needle in ("B70_REUSE_OBJ", "B70_LINK_JOBS", "B70_USE_NEO2644_OCLOC", "per_source"):
            self.assertIn(needle, build)
        for obj in ("qwen4_tu.o", "inkling2_tu.o", "other_models_tu.o", "b70_engine_main.o"):
            self.assertIn(f"|$OBJ_DIR/{obj}|", build)

    def test_engine_source_has_no_legacy_backend_calls(self):
        src = (self.ENG / "tools" / "b70_engine.cpp").read_text(encoding="utf-8")
        for needle in ("inkling2_backend.hpp", "inkling2_single_main", "inkling2_wide_main", "B70_NO_INKLING",
                       "Backend::InklingLegacy"):
            self.assertNotIn(needle, src)
        self.assertIn("retired in M9", src)


class TestP2pCliToggle(unittest.TestCase):
    def test_cli_parser_accepts_p2p_and_no_p2p_on_launch_commands(self):
        parser = main.build_parser()
        for sub in ("run", "serve", "switch", "load"):
            a_def = parser.parse_args([sub, "qwen4"])
            self.assertIsNone(a_def.p2p)
            a_off = parser.parse_args([sub, "qwen4", "--no-p2p"])
            self.assertEqual(a_off.p2p, "off")
            a_auto = parser.parse_args([sub, "qwen4", "--p2p", "auto"])
            self.assertEqual(a_auto.p2p, "auto")
            a_p_off = parser.parse_args([sub, "qwen4", "--p2p", "off"])
            self.assertEqual(a_p_off.p2p, "off")
            a_override = parser.parse_args([sub, "qwen4", "--no-p2p", "--p2p", "auto"])
            self.assertEqual(a_override.p2p, "auto")
            opts = main._opts_from_args(a_off, port=8001)
            self.assertEqual(opts.p2p, "off")

    def test_planner_forwards_p2p_for_universal_and_native_inkling(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = root / "arcane-m9"
            (eng / "bin").mkdir(parents=True)
            (eng / "serve").mkdir(parents=True)
            (eng / "bin" / "b70_engine").write_text("#!/bin/sh\n", encoding="utf-8")
            (eng / "serve" / "universal_server.py").write_text('ap.add_argument("--mode")\nap.add_argument("--draft")\nap.add_argument("--p2p")\n', encoding="utf-8")
            (eng / "manifest.json").write_text(json.dumps({"inkling_native_serve": True}), encoding="utf-8")
            q_gguf = _make_synthetic_gguf(root / "qwen4.gguf", "qwen4exp", "Qwen4-35B-A3B")
            i_gguf = _make_synthetic_gguf(root / "ink.gguf", "inkling2", "Inkling-2-Mini")

            q_entry = catalog.ModelEntry(
                id="qwen4-test",
                name="Qwen4",
                tier=1,
                engine="b70-universal",
                architecture="qwen4exp",
                local_path=str(q_gguf),
                size_bytes=q_gguf.stat().st_size,
            )
            i_entry = catalog.ModelEntry(
                id="ink-test",
                name="Inkling",
                tier=1,
                engine="inkling2",
                architecture="inkling2",
                local_path=str(i_gguf),
                size_bytes=i_gguf.stat().st_size,
            )
            with mock.patch.dict(os.environ, {"B70_ENGINE_DIR": str(eng)}):
                q_plan = planner.B70UniversalAdapter().plan(q_entry, planner.LaunchOptions(cards=[0, 1], p2p="off"), [0, 1])
                self.assertIn("--p2p", q_plan.command)
                self.assertEqual(q_plan.command[q_plan.command.index("--p2p") + 1], "off")
                self.assertEqual(q_plan.env.get("B70_TP_P2P"), "0")

                q_def = planner.B70UniversalAdapter().plan(q_entry, planner.LaunchOptions(cards=[0, 1]), [0, 1])
                self.assertNotIn("--p2p", q_def.command)

                i_plan = planner.Inkling2Adapter().plan(i_entry, planner.LaunchOptions(cards=[0, 1], p2p="off"), [0, 1])
                self.assertIn("--p2p", i_plan.command)
                self.assertEqual(i_plan.command[i_plan.command.index("--p2p") + 1], "off")
                self.assertEqual(i_plan.env.get("B70_TP_P2P"), "0")

                i_auto = planner.Inkling2Adapter().plan(i_entry, planner.LaunchOptions(cards=[0, 1], p2p="auto"), [0, 1])
                self.assertIn("--p2p", i_auto.command)
                self.assertEqual(i_auto.command[i_auto.command.index("--p2p") + 1], "auto")
                self.assertEqual(i_auto.env.get("B70_TP_P2P"), "1")

                with self.assertRaises(ValueError):
                    planner.B70UniversalAdapter().plan(q_entry, planner.LaunchOptions(cards=[0, 1], p2p="bogus"), [0, 1])

    def test_engine_binary_print_dispatch_p2p_flags_and_env(self):
        helper = TestWave8vServeRecoveryAndDispatch()
        binary = helper._engine_bin()
        with tempfile.TemporaryDirectory() as td:
            q_gguf = _make_synthetic_gguf(Path(td) / "qwen4.gguf", "qwen4exp", "Qwen4-35B-A3B")
            i_gguf = _make_synthetic_gguf(Path(td) / "ink.gguf", "inkling2", "Inkling-2-Mini")
            probe = helper._dispatch(binary, q_gguf, "--cards", "0,1")
            if probe.returncode == 127 and "cannot open shared object file" in probe.stderr:
                self.skipTest(f"SKIPPED: runtime shared libs unavailable ({probe.stderr.strip()})")

            for gguf in (q_gguf, i_gguf):
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("B70_TP_P2P", None)
                    r_def = helper._dispatch(binary, gguf, "--cards", "0,1")
                self.assertEqual(r_def.returncode, 0, r_def.stderr)
                self.assertIn("p2p=auto", r_def.stdout)

                r_env0 = helper._dispatch(binary, gguf, "--cards", "0,1", extra_env={"B70_TP_P2P": "0"})
                self.assertEqual(r_env0.returncode, 0, r_env0.stderr)
                self.assertIn("p2p=off", r_env0.stdout)

                r_cli_auto = helper._dispatch(binary, gguf, "--cards", "0,1", "--p2p", "auto", extra_env={"B70_TP_P2P": "0"})
                self.assertEqual(r_cli_auto.returncode, 0, r_cli_auto.stderr)
                self.assertIn("p2p=auto", r_cli_auto.stdout)

                r_no_p2p = helper._dispatch(binary, gguf, "--cards", "0,1", "--no-p2p", extra_env={"B70_TP_P2P": "1"})
                self.assertEqual(r_no_p2p.returncode, 0, r_no_p2p.stderr)
                self.assertIn("p2p=off", r_no_p2p.stdout)

                r_eq = helper._dispatch(binary, gguf, "--cards", "0,1", "--p2p=off")
                self.assertEqual(r_eq.returncode, 0, r_eq.stderr)
                self.assertIn("p2p=off", r_eq.stdout)

                for bad in (["--p2p", "yes"], ["--p2p=bogus"], ["--p2p"], ["--no-p2p=off"]):
                    r_bad = helper._dispatch(binary, gguf, "--cards", "0,1", *bad)
                    self.assertEqual(r_bad.returncode, 2, f"{bad}: rc={r_bad.returncode} stderr={r_bad.stderr!r}")
                    self.assertNotIn("DISPATCH", r_bad.stdout)


class TestMtpWeights(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "qwen.gguf"
        self.model.touch()
        self.entry = catalog.ModelEntry(
            id="qwen4-test", name="Qwen4", tier=1, engine="b70-universal",
            architecture="qwen4exp", local_path=str(self.model),
        )
        self.weights = self.root / "mtp weights.safetensors"
        self.weights.touch()

    def test_planner_forwards_supported_flag_and_rejects_old_bundle(self):
        server = self.root / "serve" / "universal_server.py"
        server.parent.mkdir()
        # HF cache symlinks can point at an extensionless blob.
        blob = self.root / "blob"
        blob.touch()
        gguf = self.root / "drafter.gguf"
        gguf.symlink_to(blob)
        with (
            mock.patch.object(planner, "find_installed_universal_engine", return_value=self.root),
            mock.patch.dict(os.environ, {"HOME": str(self.root), "B70_MTP_WEIGHTS": "inherited"}),
        ):
            for script, supports_flag in [('ap.add_argument("--mtp-weights")', True),
                                          ('child_args = ["--mtp-weights"]', False), ("", False)]:
                server.write_text(script, encoding="utf-8")
                for raw, expected in [(os.path.relpath(gguf), gguf), ("~/" + self.weights.name, self.weights),
                                      (str(self.root), self.root)]:
                    with self.subTest(script=script, raw=raw):
                        opts = planner.LaunchOptions(mtp_weights=raw)
                        if not supports_flag:
                            with self.assertRaisesRegex(ValueError, "bundle.*does not support --mtp-weights"):
                                planner.build_launch_plan(self.entry, opts, free_cards=[0])
                            continue
                        plan = planner.build_launch_plan(self.entry, opts, free_cards=[0])
                        self.assertEqual(plan.env["B70_MTP_WEIGHTS"], str(expected))
                        self.assertEqual(plan.command[plan.command.index("--mtp-weights") + 1], str(expected))
            plan = planner.build_launch_plan(self.entry, planner.LaunchOptions(), free_cards=[0])
            self.assertEqual(plan.env["B70_MTP_WEIGHTS"], "inherited")
            self.assertNotIn("--mtp-weights", plan.command)

    def test_unsupported_backends_reject_before_engine_lookup(self):
        opts = planner.LaunchOptions(mtp_weights=str(self.weights))
        cases = [
            ("inkling2", "inkling2", "find_installed_inkling2_engine"),
            ("llama", "b70-universal", "find_installed_universal_engine"),
            ("llama", "llama-server", "find_llama_server"),
            ("qwen4exp", "llama-server", "find_llama_server"),
        ]
        for arch, engine, lookup in cases:
            entry = dataclasses.replace(self.entry, architecture=arch, engine=engine)
            with self.subTest(arch=arch, engine=engine), mock.patch.object(planner, lookup) as find_engine:
                with self.assertRaisesRegex(ValueError, "--mtp-weights.*qwen4exp"):
                    planner.build_launch_plan(entry, opts, free_cards=[0])
                find_engine.assert_not_called()

    def test_run_and_bench_options(self):
        parser = main.build_parser()
        for command in ("run", "bench"):
            args = parser.parse_args([command, self.entry.id, "--mtp-weights", str(self.weights)])
            self.assertEqual(main._opts_from_args(args).mtp_weights, str(self.weights))

    def test_switch_and_load_send_absolute_paths_to_daemon(self):
        with mock.patch.dict(os.environ, {"HOME": str(self.root)}), mock.patch.object(main, "_http_json", return_value={}) as post:
            for command, raw in [("load", os.path.relpath(self.weights)), ("switch", "~/" + self.weights.name)]:
                with self.subTest(command=command):
                    self.assertEqual(main.main([command, self.entry.id, "--port", "8001", "--mtp-weights", raw]), 0)
                    payload = post.call_args.kwargs["payload"]
                    self.assertEqual(payload["mtp_weights"], str(self.weights))
                    self.assertEqual(payload["keep_existing"], command == "load")

    def test_serve_forwards_to_foreground_and_detached_daemons(self):
        argv = ["serve", self.entry.id, "--port", "8001", "--mtp-weights", os.path.relpath(self.weights)]
        with mock.patch.object(main, "_ensure_model_present", return_value=self.entry):
            with mock.patch.object(main, "run_daemon", return_value=0) as foreground:
                self.assertEqual(main.main(argv), 0)
                self.assertEqual(foreground.call_args.kwargs["initial_load"]["mtp_weights"], str(self.weights))
            status = {"active": dict(model="qwen4-test", backend="b70-universal", topology="1", fidelity_badge="lossless")}
            with (
                mock.patch.object(main, "get_b70_home", return_value=self.root),
                mock.patch.object(main, "_http_json", return_value=status),
                mock.patch.object(main.subprocess, "Popen") as spawn,
            ):
                spawn.return_value.poll.return_value = None
                self.assertEqual(main.main([*argv, "--daemon"]), 0)
                cmd = spawn.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--mtp-weights") + 1], str(self.weights))

    def test_invalid_cli_overrides_fail_before_daemon_or_request(self):
        with (
            mock.patch.object(main, "_ensure_model_present", return_value=self.entry),
            mock.patch.object(main, "run_daemon") as foreground,
            mock.patch.object(main.subprocess, "Popen") as spawn,
            mock.patch.object(main, "_http_json") as post,
        ):
            for prefix in (["serve", self.entry.id], ["serve", self.entry.id, "-d"], ["switch", self.entry.id],
                           ["load", self.entry.id], ["serve"]):
                raw = str(self.weights) if len(prefix) == 1 else ""
                with self.subTest(prefix=prefix), contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(main.main([*prefix, "--port", "8001", "--mtp-weights", raw]), 1)
                    self.assertIn("--mtp-weights", err.getvalue())
            foreground.assert_not_called()
            spawn.assert_not_called()
            post.assert_not_called()

    def test_daemon_validates_before_replacing_and_forwards_to_plan(self):
        ctrl = daemon.DaemonController(host="127.0.0.1", port=8001)
        old_slot = daemon.ManagedSlot(name=self.entry.id, handle=mock.Mock())
        old_slot.handle.plan.cards = [1]
        old_slot.handle.plan.reserved_cards = {1}
        ctrl.slots[self.entry.id] = old_slot
        ctrl.primary_slot = self.entry.id
        invalid_file = self.root / "weights.txt"
        invalid_file.touch()
        fifo = self.root / "weights.gguf"
        os.mkfifo(fifo)
        with (
            mock.patch.object(daemon, "resolve_model", return_value=self.entry) as resolve,
            mock.patch.object(daemon, "stop_worker") as stop,
            mock.patch.object(daemon, "run_doctor") as doctor,
        ):
            for raw, error in [("", ValueError), ("  ", ValueError), (42, ValueError),
                               (str(self.root / "absent"), FileNotFoundError),
                               (str(invalid_file), ValueError), (str(fifo), ValueError)]:
                with self.subTest(raw=raw), self.assertRaisesRegex(error, "--mtp-weights"):
                    ctrl.load_model({"model": self.entry.id, "mtp_weights": raw})
            resolve.return_value = dataclasses.replace(self.entry, engine="llama-server")
            with self.assertRaisesRegex(ValueError, "--mtp-weights.*qwen4exp"):
                ctrl.load_model({"model": self.entry.id, "keep_existing": True, "mtp_weights": str(self.weights)})
            self.assertIs(ctrl.slots[self.entry.id], old_slot)
            stop.assert_not_called()
            doctor.assert_not_called()

            resolve.return_value = self.entry
            server = self.root / "serve" / "universal_server.py"
            server.parent.mkdir()
            server.write_text('ap.add_argument("--mtp")', encoding="utf-8")
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=self.root):
                for keep_existing in (False, True):
                    with self.subTest(keep_existing=keep_existing):
                        with self.assertRaisesRegex(ValueError, "bundle.*does not support --mtp-weights"):
                            ctrl.load_model({"model": self.entry.id, "keep_existing": keep_existing,
                                             "mtp_weights": str(self.weights)})
            self.assertIs(ctrl.slots[self.entry.id], old_slot)
            self.assertEqual(ctrl.primary_slot, self.entry.id)
            stop.assert_not_called()
            doctor.assert_not_called()

            server.write_text('ap.add_argument("--mtp-weights")', encoding="utf-8")
            doctor.return_value = _free_b70_report([0])
            with (
                mock.patch.object(planner, "find_installed_universal_engine", return_value=self.root),
                mock.patch.object(daemon, "start_worker") as start,
                contextlib.redirect_stderr(io.StringIO()),
                mock.patch.object(ctrl, "status", return_value={}),
            ):
                ctrl.load_model({"model": self.entry.id, "slot": "second", "keep_existing": True,
                                 "mtp_weights": os.path.relpath(self.weights)})
                self.assertEqual(start.call_args.args[0].env["B70_MTP_WEIGHTS"], str(self.weights))



class TestPromptLookupRouting(unittest.TestCase):
    """Wave-16K Track B: --lookup / --prompt-lookup planning, MiniCPM5 routing and daemon validation."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.eng = self.root / "b70-universal"
        for sub in ("bin", "serve", "scripts"):
            (self.eng / sub).mkdir(parents=True)
        self.engine = hardware.executable(self.eng / "bin" / "b70_engine")
        self.engine.write_bytes(
            b"\x7fELF Architectures: deepseek2, glm4moelite, minicpm5, lfm3\nUsage: --lookup")
        (self.eng / "scripts" / "on-card.sh").write_text("", encoding="utf-8")
        self.server = self.eng / "serve" / "universal_server.py"
        self.server.write_text(
            'FAMILIES = ("lfm3", "minicpm5")\n'
            'ap.add_argument("--lookup", "--prompt-lookup")\nap.add_argument("--draft")\nap.add_argument("--mode")\n',
            encoding="utf-8")

    def tearDown(self):
        self._td.cleanup()

    def _entry(self, arch):
        return catalog.resolve_model(str(_make_synthetic_gguf(self.root / f"{arch}.gguf", arch, f"Test {arch}")))

    def _plan(self, entry, **kw):
        with mock.patch.object(planner, "find_installed_universal_engine", return_value=self.eng):
            return planner.build_launch_plan(entry, planner.LaunchOptions(**kw), free_cards=[0, 1, 2, 3])

    def test_minicpm5_routes_to_universal(self):
        self.assertIn("minicpm5", catalog.B70_UNIVERSAL_ARCHS)
        self.assertEqual(self._entry("minicpm5").engine, "b70-universal")

    def test_minicpm5_preserves_explicit_tp_cards(self):
        entry = self._entry("minicpm5")
        self.assertEqual(self._plan(entry).cards, [0])
        for kwargs, expected in (
            ({"cards": [1, 3]}, [1, 3]),
            ({"gpus": 2}, [0, 1]),
        ):
            with self.subTest(**kwargs):
                plan = self._plan(entry, lookup=5, **kwargs)
                self.assertEqual(plan.cards, expected)
                self.assertEqual(plan.command[plan.command.index("--cards") + 1], ",".join(map(str, expected)))
                self.assertEqual(plan.command[plan.command.index("--lookup") + 1], "5")
                self.assertIn("TP=2", plan.topology_label)

    def test_minicpm5_tp_replicas_and_lfm_stays_single_card(self):
        plan = self._plan(self._entry("minicpm5"), replicas=2, replica_cards="0,1;2,3")
        self.assertEqual(plan.cards, [0, 1, 2, 3])
        self.assertEqual(plan.command[plan.command.index("--replica-cards") + 1], "0,1;2,3")
        with self.assertRaisesRegex(ValueError, "1 card per replica"):
            self._plan(self._entry("lfm3"), replicas=2, replica_cards="0,1;2,3")

    def test_lookup_plans_on_supported_archs(self):
        for arch in ("deepseek2", "glm4moelite", "minicpm5", "lfm3", "llama"):
            with self.subTest(arch=arch):
                plan = self._plan(self._entry(arch), lookup=4)
                self.assertEqual(plan.command[plan.command.index("--lookup") + 1], "4")
                self.assertIn("lookup=4", plan.topology_label)
                self.assertNotIn("--slots", plan.command)
        # --replicas >1 with one slot each is valid.
        plan = self._plan(self._entry("llama"), lookup=2, replicas=2, slots=1)
        self.assertEqual(plan.command[plan.command.index("--lookup") + 1], "2")

    def test_lookup_zero_forwarded_and_none_omitted(self):
        entry = self._entry("llama")
        plan = self._plan(entry, lookup=0)
        self.assertEqual(plan.command[plan.command.index("--lookup") + 1], "0")
        self.assertNotIn("lookup=", plan.topology_label)
        self.assertNotIn("--lookup", self._plan(entry).command)

    def test_lookup_rejections(self):
        entry = self._entry("llama")
        draft = self.root / "drafter.gguf"
        draft.write_bytes(b"GGUF")
        for arch in ("qwen4exp", "gemma4"):
            with self.subTest(arch=arch), self.assertRaisesRegex(ValueError, "not supported for arch"):
                self._plan(self._entry(arch), lookup=3)
        for kw, msg in [({"slots": 4}, "--slots 1"), ({"profile": "concurrent"}, "--slots 1"),
                        ({"mtp": 2}, "mutually exclusive"), ({"draft": str(draft)}, "mutually exclusive|draft"),
                        ({"lookup": 8}, "0..7"), ({"lookup": True}, "0..7")]:
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, msg):
                self._plan(entry, **{"lookup": 3, **kw})
        with mock.patch.object(planner, "find_installed_inkling2_engine", return_value=None, create=True):
            with self.assertRaisesRegex(ValueError, "--lookup"):
                planner.Inkling2Adapter().plan(self._entry("inkling2"), planner.LaunchOptions(lookup=2), [0])
        with self.assertRaisesRegex(ValueError, "--lookup"):
            planner.LlamaServerAdapter().plan(entry, planner.LaunchOptions(lookup=2), [0])

    def test_older_bundles_fail_closed(self):
        entry = self._entry("llama")
        self.engine.write_bytes(b"\x7fELF old engine --mtp --draft --slots")
        with self.assertRaisesRegex(ValueError, "predates prompt lookup"):
            self._plan(entry, lookup=3)
        self.assertEqual(self._plan(entry, lookup=0).command.count("--lookup"), 1)
        self.engine.write_bytes(b"\x7fELF new engine --prompt-lookup")
        self.assertIn("--lookup", self._plan(entry, lookup=3).command)
        self.server.write_text('ap.add_argument("--draft")\n', encoding="utf-8")
        for k in (0, 3):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "does not support --lookup"):
                self._plan(entry, lookup=k)

    def test_cli_parser_and_switch_payload(self):
        ap = main.build_parser()
        args = ap.parse_args(["switch", "m", "--prompt-lookup", "5"])
        self.assertEqual(args.lookup, 5)
        self.assertEqual(main._opts_from_args(args).lookup, 5)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ap.parse_args(["switch", "m", "--lookup", "8"])
        with mock.patch.object(main, "_http_json", return_value={}) as post, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main.main(["switch", "some-model", "--port", "8001", "--lookup", "0"])
        self.assertEqual(post.call_args.kwargs["payload"]["lookup"], 0)

    def test_serve_lookup_requires_model(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, mock.patch.object(main, "run_daemon") as fg:
            self.assertEqual(main.main(["serve", "--port", "8001", "--lookup", "2"]), 1)
        self.assertIn("--lookup", err.getvalue())
        fg.assert_not_called()

    def test_daemon_load_model_validation(self):
        entry = self._entry("llama")
        ctrl = daemon.DaemonController(host="127.0.0.1", port=8001)
        with mock.patch.object(daemon, "resolve_model", return_value=entry), \
                mock.patch.object(daemon, "stop_worker") as stop:
            for bad in (8, -1, True, "2", 2.0):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "lookup must be an integer"):
                    ctrl.load_model({"model": entry.id, "lookup": bad})
            with self.assertRaisesRegex(ValueError, "dflash"):
                ctrl.load_model({"model": entry.id, "lookup": 3, "dflash_spec": 2})
            with self.assertRaisesRegex(ValueError, "prompt lookup"):
                ctrl.load_model({"model": entry.id, "lookup": 3, "spec": 5})
            for bad_spec in (16, -1, True, "5", 5.0):
                with self.subTest(bad_spec=bad_spec), self.assertRaisesRegex(ValueError, "spec must be an integer"):
                    ctrl.load_model({"model": entry.id, "spec": bad_spec})
            stop.assert_not_called()
        plan = mock.Mock(command=[sys.executable, str(self.server), "--lookup", "3"], env={}, backend="b70-universal")
        with self.assertRaisesRegex(ValueError, "prompt lookup"):
            daemon._configure_dashboard_launch(plan, {"dflash_spec": 2}, "qwen4exp")


def _make_tensor_gguf(path: Path, tensor_names: list[str]) -> Path:
    """A GGUF v3 file with a tensor table (1-D F32 entries, no weight data) for tensor-name probes."""
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    with path.open("wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensor_names), 0))
        for name in tensor_names:
            f.write(pack_str(name) + struct.pack("<IQIQ", 1, 1, 0, 0))
    return path


_DSV41_SHARDS = [f"DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-{i:05d}-of-00006.gguf" for i in range(1, 7)]
_DSV41_ENGINE = b"\x7fELF Architectures: deepseek41\nUsage: b70_engine --embed-host --moe-host-gb --lookup (0..5 on deepseek41)\0"
_DSV41_W22V_ENGINE = _DSV41_ENGINE + b"--xeh --prefill-borrow --no-prefill-borrow\0"
_DSV41_LEGACY_STUB_SERVER = (
    "DRAFT_ARCHS = ('deepseek41',)\n"
    "import argparse\n"
    "ap = argparse.ArgumentParser()\n"
    "ap.add_argument('--kv')\n"
    "ap.add_argument('--mode', '--quality')\n"
    "ap.add_argument('--draft')\n"
    "ap.add_argument('--dflash-spec', '--spec')\n"
    "ap.add_argument('--p2p')\n"
)
_DSV41_STUB_SERVER = _DSV41_LEGACY_STUB_SERVER + (
    "ap.add_argument('--embed-host')\n"
    "ap.add_argument('--moe-host-gb')\n"
    "ap.add_argument('--xeh')\n"
    "ap.add_argument('--prefill-borrow', action=argparse.BooleanOptionalAction)\n"
    "DEEPSEEK41_LOOKUP_MAX = 5\n"
    "ap.add_argument('--lookup', '--prompt-lookup')\n"
)


def _make_dsv41_tree(base: Path, *, dspark: bool = True) -> dict[str, Path]:
    """The Unsloth layout: <repo>/UD-IQ2_XXS/ six shards (6 = Engram table), DSpark + mmproj in <repo>, plus decoys."""
    repo = base / "DeepSeek-V4.1-Flash-1017-GGUF"
    quant = repo / "UD-IQ2_XXS"
    quant.mkdir(parents=True)
    main = _make_synthetic_gguf(quant / _DSV41_SHARDS[0], "deepseek41", "DeepSeek-V4.1-Flash-1017",
                                ctx_len=1048576, file_type=7, expert_count=384)
    for index, name in enumerate(_DSV41_SHARDS[1:5], start=2):
        _make_tensor_gguf(quant / name, [f"blk.{index}.ffn_down_exps.weight", f"blk.{index}.ffn_up_exps.weight"])
    engram = _make_tensor_gguf(quant / _DSV41_SHARDS[5], ["per_layer_token_embd.weight"])
    tree = {"repo": repo, "quant": quant, "main": main, "engram": engram}
    if dspark:
        tree["dspark"] = _make_synthetic_gguf(repo / "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf", "dflash",
                                              "DeepSeek V4.1 Flash 1017", expert_count=128)
    # Decoys: a projector, another model's DSpark file and a nameless DSpark file must never attach.
    _make_synthetic_gguf(repo / "mmproj-BF16.gguf", "clip", "DeepSeek V4.1 mmproj")
    _make_synthetic_gguf(repo / "dspark-Inkling-2-Mini-Q8_0.gguf", "dflash", "Inkling-2-Mini DSpark")
    _make_synthetic_gguf(quant / "dspark.gguf", "dflash", "nameless DSpark")
    return tree


class TestDeepSeek41Wave18H(unittest.TestCase):
    """Wave-18H Track B: first-class DeepSeek-V4.1-Flash (deepseek41) catalog, discovery, EP=6 planning, FP16 KV in
    all three modes, and DSpark auto-attach. Offline: synthetic GGUFs and a stub Arcane bundle, no GPU work."""

    SIX = [0, 1, 2, 3, 4, 5]

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.tree = _make_dsv41_tree(self.root / "models")
        self.eng = self.root / "arcane"
        for sub in ("bin", "serve", "scripts"):
            (self.eng / sub).mkdir(parents=True)
        self.engine = hardware.executable(self.eng / "bin" / "b70_engine")
        self.engine.write_bytes(_DSV41_ENGINE)
        (self.eng / "bin" / "tokhelper").write_bytes(b"")
        (self.eng / "scripts" / "on-card.sh").write_text("", encoding="utf-8")
        (self.eng / "serve" / "universal_server.py").write_text(_DSV41_STUB_SERVER, encoding="utf-8")
        patcher = mock.patch.object(planner, "find_installed_universal_engine", return_value=self.eng)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.entry = catalog.resolve_model(str(self.tree["main"]))

    def plan(self, entry=None, free=None, **kwargs):
        return planner.build_launch_plan(entry or self.entry, planner.LaunchOptions(**kwargs),
                                         free_cards=list(self.SIX if free is None else free))

    @staticmethod
    def flag(cmd: list[str], name: str) -> str:
        return cmd[cmd.index(name) + 1]

    def test_catalog_entry_metadata(self):
        entry = {e.id: e for e in catalog.built_in_catalog()}["deepseek-v4.1-flash"]
        self.assertEqual((entry.architecture, entry.engine, entry.tier, entry.min_b70_cards),
                         ("deepseek41", "b70-universal", 1, 1))
        self.assertIn("deepseek41", entry.aliases)
        self.assertEqual(entry.hf_repo, "unsloth/DeepSeek-V4.1-Flash-1017-GGUF")
        roles = [(f.role, f.filename) for f in entry.files]
        self.assertEqual(roles[0], ("main", _DSV41_SHARDS[0]))
        self.assertEqual([name for role, name in roles if role == "shard"], _DSV41_SHARDS[1:5])
        self.assertEqual([name for role, name in roles if role == "engram"], [_DSV41_SHARDS[5]])
        self.assertEqual([name for role, name in roles if role == "drafter"], ["dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"])
        self.assertNotIn("vision", {role for role, _ in roles})  # no native vision for deepseek41
        for f in entry.files:
            self.assertRegex(f.sha256, r"^[0-9a-f]{64}$")
            self.assertGreater(f.bytes_size, 0)
            self.assertEqual(f.hf_subdir, "" if f.role == "drafter" else "UD-IQ2_XXS")
        backbone = sum(f.bytes_size for f in entry.files if f.role in ("main", "shard"))
        self.assertAlmostEqual(backbone / 1024**3, 153.9, delta=0.1)
        engram = next(f for f in entry.files if f.role == "engram")
        self.assertAlmostEqual(engram.bytes_size / 1024**3, 125.9, delta=0.05)
        self.assertEqual(entry.size_bytes, sum(f.bytes_size for f in entry.files if f.role != "drafter"))
        self.assertIn("deepseek41", catalog.B70_UNIVERSAL_ARCHS)
        self.assertNotIn("deepseek41", catalog.B70_UNIVERSAL_TP_ARCHS)
        self.assertIn("FP16 KV", entry.summary)
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[]):
            for query in ("deepseek41", "dsv41", "deepseek-v4.1-flash"):
                self.assertEqual(catalog.resolve_model(query).id, "deepseek-v4.1-flash")

    def test_local_path_routes_native_and_finds_parent_dspark(self):
        entry = self.entry
        self.assertEqual((entry.architecture, entry.engine, entry.tier, entry.min_b70_cards),
                         ("deepseek41", "b70-universal", 1, 1))
        self.assertEqual(planner._select_adapter(entry).name, "b70-universal")
        self.assertEqual(entry.drafter_path, str(self.tree["dspark"]))
        for aux in (self.tree["dspark"], self.tree["engram"], self.tree["repo"] / "mmproj-BF16.gguf",
                    self.tree["quant"] / _DSV41_SHARDS[1], self.tree["quant"] / "dspark.gguf"):
            self.assertTrue(gguf.is_auxiliary_gguf(aux), aux.name)
        self.assertFalse(gguf.is_auxiliary_gguf(self.tree["main"]))

    def test_find_dspark_drafter_is_strict(self):
        find = catalog.find_dspark_drafter
        self.assertEqual(find(self.tree["main"]), str(self.tree["dspark"]))
        self.assertIsNone(find(None))
        self.assertIsNone(find(self.tree["quant"]))
        # A matching file beside the target wins over the repository root.
        local = _make_synthetic_gguf(self.tree["quant"] / "dspark-DeepSeek-V4.1-Flash-1017-MXFP4.gguf", "dflash", "x")
        self.assertEqual(find(self.tree["main"]), str(local))
        local.unlink()
        # Only the Inkling-2 / nameless decoys left: nothing attaches.
        self.tree["dspark"].unlink()
        self.assertIsNone(find(self.tree["main"]))
        # A target directly in a generic models folder never searches that folder's parent.
        flat = self.root / "flat" / "models"
        flat.mkdir(parents=True)
        target = _make_synthetic_gguf(flat / "DeepSeek-V4.1-Flash-1017-Q4_K_M.gguf", "deepseek41", "x")
        _make_synthetic_gguf(flat.parent / "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf", "dflash", "x")
        self.assertIsNone(find(target))
        _make_synthetic_gguf(flat / "dspark-DeepSeek-V4.1-Flash-Q8_0.gguf", "dflash", "x")
        self.assertEqual(Path(find(target)).name, "dspark-DeepSeek-V4.1-Flash-Q8_0.gguf")

    def test_find_dspark_prefers_exact_version_before_proximity(self):
        generic = _make_synthetic_gguf(
            self.tree["quant"] / "dspark-DeepSeek-V4.1-Flash-Q8_0.gguf", "dflash", "x")
        wrong = _make_synthetic_gguf(
            self.tree["quant"] / "dspark-DeepSeek-V4.1-Flash-1109-Q8_0.gguf", "dflash", "x")
        find = catalog.find_dspark_drafter
        self.assertEqual(find(self.tree["main"]), str(self.tree["dspark"]))
        self.tree["dspark"].unlink()
        self.assertEqual(find(self.tree["main"]), str(generic))
        generic.unlink()
        self.assertTrue(wrong.is_file())
        self.assertIsNone(find(self.tree["main"]))

    def test_discovery_lists_one_target_and_no_sidecars_or_shards(self):
        real_catalog = catalog.built_in_catalog
        sizes = {p.name: p.stat().st_size for p in self.tree["quant"].iterdir()}

        def fixture_catalog():
            entries = real_catalog()
            item = next(e for e in entries if e.id == "deepseek-v4.1-flash")
            for f in item.files:  # only filenames are shared with the real artifacts
                f.bytes_size = sizes.get(f.filename, f.bytes_size)
            return entries

        with (mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.root / "models"]),
              mock.patch.object(catalog, "built_in_catalog", side_effect=fixture_catalog)):
            entries = catalog.discover_models()
            ds = next(e for e in entries if e.id == "deepseek-v4.1-flash")
            self.assertEqual(ds.local_path, str(self.tree["main"]))
            self.assertEqual(ds.drafter_path, str(self.tree["dspark"]))
            self.assertEqual(ds.size_bytes, sum(sizes[name] for name in _DSV41_SHARDS))
            local = [e for e in entries if e.local_path]
            self.assertEqual([e.id for e in local], ["deepseek-v4.1-flash"], [e.local_path for e in local])
            # An incomplete copy (no Engram shard) is neither installed nor listed as a separate model.
            self.tree["engram"].unlink()
            entries = catalog.discover_models()
            self.assertFalse([e.id for e in entries if e.local_path])

    def test_lossless_plan_six_cards_fp16_kv_and_default_dspark(self):
        plan = self.plan()
        cmd = plan.command
        self.assertEqual(plan.backend, "b70-universal")
        self.assertEqual(plan.cards, self.SIX)
        self.assertEqual((self.flag(cmd, "--cards"), self.flag(cmd, "--card")), ("0,1,2,3,4,5", "0"))
        self.assertEqual((self.flag(cmd, "--kv"), self.flag(cmd, "--mode")), ("f16", "lossless"))
        self.assertEqual(self.flag(cmd, "--draft"), str(self.tree["dspark"].resolve()))
        self.assertEqual(self.flag(cmd, "--spec"), "5")
        self.assertEqual(self.flag(cmd, "--tokhelper"), "native")
        self.assertEqual(self.flag(cmd, "--model"), str(self.tree["main"].resolve()))
        for absent in ("--mtp", "--dflash", "--dflash-spec", "--lookup", "--slots", "--replicas", "--vision"):
            self.assertNotIn(absent, cmd)
        self.assertEqual((plan.effective_quality, plan.requested_quality, plan.concurrency), ("lossless", "lossless", 1))
        self.assertIsNone(plan.quality_warning)
        self.assertTrue(plan.fidelity_badge.startswith("LOSSLESS | FP16 KV"), plan.fidelity_badge)
        self.assertIn("EP=6", plan.fidelity_badge)
        self.assertIn("DSpark k=5", plan.fidelity_badge)
        self.assertIn(f"draft={self.tree['dspark'].name}, spec=5", plan.topology_label)
        self.assertIn("EP=6", plan.topology_label)
        self.assertIn("kv=f16", plan.topology_label)
        # 8 free cards: the first six; --gpus 6 is the same request.
        self.assertEqual(self.plan(free=range(8)).cards, self.SIX)
        self.assertEqual(self.plan(free=range(8), gpus=6).cards, self.SIX)
        # Explicit --cards are used as given (one EP=6 engine), even when sysfs saw no free card.
        plan = self.plan(free=[], cards=[2, 3, 4, 5, 6, 7], profile="long-ctx")
        self.assertEqual((self.flag(plan.command, "--cards"), self.flag(plan.command, "--card")), ("2,3,4,5,6,7", "2"))
        self.assertEqual(plan.ctx, 32768)

    def test_balanced_keeps_fp16_kv(self):
        plan = self.plan(quality="balanced")
        cmd = plan.command
        self.assertEqual((self.flag(cmd, "--kv"), self.flag(cmd, "--mode")), ("f16", "balanced"))
        self.assertNotIn("q8", cmd)
        self.assertNotIn("q8_0", cmd)
        self.assertEqual((plan.effective_quality, plan.requested_quality), ("balanced", "balanced"))
        self.assertIsNone(plan.quality_warning)
        self.assertTrue(plan.fidelity_badge.startswith("BALANCED | FP16 KV"), plan.fidelity_badge)
        self.assertIn("can change tokens", plan.fidelity_badge)
        self.assertNotIn("Q8_0", plan.fidelity_badge)
        self.assertEqual(self.flag(cmd, "--spec"), "5")

    def test_fp4_kv_opt_in_plan_and_rejections(self):
        parser = main.build_parser()
        args = parser.parse_args(["plan", "m", "--kv", "fp4"])
        self.assertEqual(main._opts_from_args(args).kv, "fp4")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["plan", "m", "--kv", "fp8"])

        # Old bundles without the Wave-31 marker must be refused upfront.
        engine = self.engine
        server = self.eng / "serve" / "universal_server.py"
        with self.assertRaisesRegex(ValueError, "predates deepseek41 --kv fp4"):
            self.plan(quality="balanced", kv="fp4")
        engine.write_bytes(_DSV41_ENGINE + b"\0deepseek41 --kv fp4\0")
        with self.assertRaisesRegex(ValueError, "universal_server.py predates deepseek41 --kv fp4"):
            self.plan(quality="balanced", kv="fp4")
        server.write_text(_DSV41_STUB_SERVER + '# deepseek41 --kv fp4\n', encoding="utf-8")

        plan = self.plan(quality="balanced", kv="fp4")
        cmd = plan.command
        self.assertEqual(cmd.count("--kv"), 1)
        self.assertEqual((self.flag(cmd, "--kv"), self.flag(cmd, "--mode")), ("fp4", "balanced"))
        self.assertEqual(plan.effective_quality, "balanced")
        self.assertTrue(plan.fidelity_badge.startswith("BALANCED | FP4 KV"), plan.fidelity_badge)
        self.assertIn("kv=fp4", plan.topology_label)

        engine.write_bytes(_DSV41_ENGINE + b"\0deepseek41 requires FP16 KV (no --kv q8_0)\0deepseek41 --kv fp4\0")
        server.write_text(_DSV41_STUB_SERVER + 'DEEPSEEK41_MODES = ("lossless", "balanced", "speed")\n# deepseek41 --kv fp4\n',
                          encoding="utf-8")
        sp = self.plan(quality="speed", kv="fp4", strict_quality=True)
        self.assertEqual((self.flag(sp.command, "--kv"), self.flag(sp.command, "--mode")), ("fp4", "speed"))
        self.assertTrue(sp.fidelity_badge.startswith("SPEED | FP4 KV"), sp.fidelity_badge)

        for kwargs, pattern in (
            ({"kv": "fp4", "quality": "lossless"}, "--kv fp4.*lossy.*balanced or speed"),
            ({"kv": "fp4"}, "--kv fp4"),
            ({"kv": "q8_0", "quality": "balanced"}, "--kv q8_0 is not supported"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, pattern):
                self.plan(**kwargs)

        other = dataclasses.replace(self.entry, architecture="qwen35")
        with self.assertRaisesRegex(ValueError, "--kv overrides are supported for Inkling-2 only"):
            planner.serving_flags(other, planner.LaunchOptions(quality="balanced", kv="fp4"))

    def test_speed_keeps_fp16_kv_with_or_without_dspark(self):
        engine = self.engine
        self.assertTrue(planner.deepseek41_engine_supports_speed(engine))
        engine.write_bytes(_DSV41_ENGINE + b"\0deepseek41 requires FP16 KV (no --kv q8_0)\0")
        self.assertTrue(planner.deepseek41_engine_supports_speed(engine))
        server = self.eng / "serve" / "universal_server.py"
        server.write_text(_DSV41_STUB_SERVER + 'DEEPSEEK41_MODES = ("lossless", "balanced", "speed")\n',
                          encoding="utf-8")
        for spec in (0, 5):
            with self.subTest(spec=spec):
                plan = self.plan(quality="speed", strict_quality=True, spec=spec)
                cmd = plan.command
                self.assertEqual((self.flag(cmd, "--kv"), self.flag(cmd, "--mode")), ("f16", "speed"))
                self.assertEqual((plan.effective_quality, plan.requested_quality), ("speed", "speed"))
                self.assertIsNone(plan.quality_warning)
                self.assertTrue(plan.fidelity_badge.startswith("SPEED | FP16 KV"))
                self.assertIn("can change tokens", plan.fidelity_badge)
                self.assertEqual("--draft" in cmd, bool(spec))
                self.assertIn("DSpark k=5" if spec else "plain", plan.fidelity_badge)

    def test_old_server_can_restrict_speed_independently_of_engine(self):
        server = self.eng / "serve" / "universal_server.py"
        server.write_text(_DSV41_STUB_SERVER + "DEEPSEEK41_MODES = ('lossless', 'balanced')\n", encoding="utf-8")
        plan = self.plan(quality="speed")
        self.assertEqual(self.flag(plan.command, "--mode"), "balanced")
        self.assertIn("universal_server.py predates deepseek41 --mode speed", plan.quality_warning)
        with self.assertRaisesRegex(ValueError, "universal_server.py.*--strict-quality"):
            self.plan(quality="speed", strict_quality=True)
        server.write_text(_DSV41_STUB_SERVER.replace("ap.add_argument('--mode', '--quality')\n", ""),
                          encoding="utf-8")
        plan = self.plan(quality="speed")
        self.assertNotIn("--mode", plan.command)
        self.assertEqual(plan.effective_quality, "lossless")
        self.assertIn("predates --mode", plan.quality_warning)

    def test_deepseek41_ep_selection(self):
        self.assertEqual((catalog.DEEPSEEK41_MIN_CARDS, catalog.DEEPSEEK41_EP_CARDS, catalog.DEEPSEEK41_MAX_CARDS),
                         (1, 6, 8))
        for n in range(1, 9):
            cards = list(reversed(range(n)))
            with self.subTest(n=n):
                self.assertEqual(self.plan(free=cards).cards, cards[:6])
                self.assertEqual(self.plan(gpus=n, free=range(8)).cards, list(range(n)))
                plan = self.plan(cards=cards, free=[])
                self.assertEqual(plan.cards, cards)
                self.assertEqual(self.flag(plan.command, "--cards"), ",".join(map(str, cards)))
                self.assertIn(f"EP={n}", plan.topology_label)
                self.assertEqual(self.flag(plan.command, "--kv"), "f16")
                self.assertEqual("--moe-host-gb" in (plan.quality_warning or ""), n < 6)
                self.assertNotIn("--moe-host-gb", plan.command)
                self.assertNotIn("--embed-host", plan.command)

    def test_deepseek41_invalid_ep(self):
        with self.assertRaisesRegex(RuntimeError, "only 0 free"):
            self.plan(free=[])
        with self.assertRaisesRegex(RuntimeError, "only 4 free"):
            self.plan(gpus=5, free=range(4))
        for kwargs in ({"gpus": 0}, {"gpus": 9}, {"gpus": True}, {"cards": []}, {"cards": [0, 0]},
                       {"cards": [-1]}, {"cards": [False]}, {"cards": list(range(9))}, {"cards": [2], "gpus": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "deepseek41"):
                self.plan(**kwargs)

    def test_deepseek41_legacy_engine_and_server(self):
        engine = self.engine
        server = self.eng / "serve" / "universal_server.py"
        engine.write_bytes(b"\x7fELF Architectures: deepseek41\nUsage: --draft\0ERROR: deepseek41 needs exactly six GPUs")
        self.assertEqual(self.plan().cards, self.SIX)
        for n in (1, 4, 7, 8):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "predates deepseek41.*EP != 6"):
                self.plan(gpus=n, free=range(8))
        for options in ({"embed_host": True}, {"moe_host_gb": "0"}):
            with self.assertRaisesRegex(ValueError, "engine predates.*--moe-host-gb"):
                self.plan(**options)
        engine.write_bytes(_DSV41_ENGINE)
        server.write_text(_DSV41_LEGACY_STUB_SERVER, encoding="utf-8")
        for option, value in (("embed_host", True), ("moe_host_gb", "auto")):
            with self.assertRaisesRegex(ValueError, "universal_server.py does not support --" + option.replace("_", "-")):
                self.plan(**{option: value})

    def test_deepseek41_argument_group(self):
        from b70_cli import cli

        parser = main.build_parser()
        for command in ("run", "serve", "plan", "switch", "load", "bench"):
            with self.subTest(command=command):
                self.assertEqual(cli.deepseek41_options(parser.parse_args([command, "m"])), {})
                args = parser.parse_args([command, "m", "--gpus", "2", "--embed-host", "--moe-host-gb", "0.5"])
                opts = main._opts_from_args(args)
                self.assertEqual((opts.gpus, opts.embed_host, opts.moe_host_gb), (2, True, "0.5"))
                args = parser.parse_args([command, "m", "--xeh=auto", "--prefill-borrow", "--no-prefill-borrow"])
                self.assertEqual(cli.deepseek41_options(args), {"xeh": "auto", "prefill_borrow": False})
                opts = main._opts_from_args(args)
                self.assertEqual((opts.xeh, opts.prefill_borrow), ("auto", False))
        for flags in (["--xeh"], ["--xeh="], ["--xeh", " \t"], ["--prefill-borrow=false"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                parser.parse_args(["plan", "m", *flags])
            self.assertEqual(err.exception.code, 2)
        for value in ("", "AUTO", "-1", "NaN", "inf", "1e309", "1.0GiB", "4097"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["plan", "m", "--moe-host-gb", value])

    def test_deepseek41_plan_through_real_server(self):
        srv_dir = CLI_ROOT.parent / "arcane" / "serve"
        with mock.patch.object(sys, "path", [str(srv_dir), *sys.path]):
            import universal_server as server
        (self.eng / "serve" / "universal_server.py").write_bytes((srv_dir / "universal_server.py").read_bytes())
        self.engine.write_bytes(_DSV41_W22V_ENGINE)
        project = self.root / "project"
        project.mkdir()
        (project / "my profile.xeh").write_text("caller")
        (self.eng / "my profile.xeh").write_text("bundle")
        parser = main.build_parser()
        self.addCleanup(os.chdir, os.getcwd())
        for name in ("my profile.xeh", "-profile.xeh", "cold.xeh"):
            with self.subTest(name=name):
                os.chdir(project)
                args = parser.parse_args(["run", self.entry.id, "--cards", "7,4,1", "--embed-host",
                                          "--moe-host-gb", "1.25", f"--xeh={name}", "--no-prefill-borrow"])
                plan = planner.build_launch_plan(self.entry, main._opts_from_args(args), free_cards=[7, 4, 1])
                self.assertEqual(Path(plan.cwd), self.eng)
                os.chdir(plan.cwd)
                with (mock.patch.object(server.subprocess, "Popen", side_effect=RuntimeError("captured")) as popen,
                      self.assertRaisesRegex(RuntimeError, "captured")):
                    server.main(plan.command[2:])
                worker = popen.call_args.args[0]
                self.assertEqual(self.flag(worker, "--xeh"), str(project.resolve() / name))
                self.assertIn("--embed-host", worker)
                self.assertEqual(self.flag(worker, "--moe-host-gb"), "1.25")
                self.assertIn("--no-prefill-borrow", worker)
                self.assertNotIn("--prefill-borrow", worker)
                self.assertEqual(self.flag(worker, "--kv"), "f16")
                self.assertEqual(self.flag(worker, "--cards"), "7,4,1" if planner.WINDOWS else "0,1,2")

    def test_deepseek41_offload_plan(self):
        for value in ("0", "auto", "0.25", "1e2", "4096"):
            with self.subTest(value=value):
                plan = self.plan(cards=[3], embed_host=True, moe_host_gb=value)
                self.assertEqual(plan.command.count("--embed-host"), 1)
                self.assertEqual(self.flag(plan.command, "--moe-host-gb"), value)
                for word in ("VRAM", "RAM", "NVMe"):
                    self.assertIn(word, plan.quality_warning)
        for value in ("", "-1", "AUTO", "NaN", "inf", "1e999", "1.2GB", "0x1", "4096.1", True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "--moe-host-gb"):
                self.plan(moe_host_gb=value)
        for options in ({"embed_host": True}, {"moe_host_gb": "auto"}):
            with self.assertRaisesRegex(ValueError, "deepseek41 only"):
                self.plan(entry=dataclasses.replace(self.entry, architecture="llama"), **options)

    def test_deepseek41_xeh_and_prefill_plan(self):
        flags = {"--xeh", "--prefill-borrow", "--no-prefill-borrow"}
        self.assertTrue(flags.isdisjoint(self.plan().command))
        for options in ({"xeh": "off"}, {"prefill_borrow": True}, {"prefill_borrow": False}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "engine predates.*--"):
                self.plan(**options)
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "deepseek41 only"):
                self.plan(entry=dataclasses.replace(self.entry, architecture="llama"), **options)
        self.engine.write_bytes(_DSV41_W22V_ENGINE)
        for value in ("auto", "off", os.path.abspath("heat map.xeh")):
            with self.subTest(xeh=value):
                cmd = self.plan(xeh=value).command
                self.assertEqual(flags.intersection(cmd), {"--xeh"})
                self.assertEqual(self.flag(cmd, "--xeh"), value)
        for value in ("-profile.xeh", "~/my profile.xeh"):
            self.assertEqual(self.flag(self.plan(xeh=value).command, "--xeh"),
                             os.path.abspath(os.path.expanduser(value)))
        for enabled, flag in ((False, "--no-prefill-borrow"), (True, "--prefill-borrow")):
            self.assertEqual(flags.intersection(self.plan(prefill_borrow=enabled).command), {flag})
        for options in ({"xeh": " "}, {"xeh": 2}, {"prefill_borrow": "false"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan(**options)

    def test_deepseek41_mixed_bundle_requires_exact_flag(self):
        engine = self.engine
        server = self.eng / "serve" / "universal_server.py"
        engine.write_bytes(_DSV41_W22V_ENGINE)
        server.write_text(_DSV41_LEGACY_STUB_SERVER, encoding="utf-8")
        self.assertEqual(self.plan().cards, self.SIX)
        for flag, options in (("--xeh", {"xeh": "off"}),
                              ("--prefill-borrow", {"prefill_borrow": True}),
                              ("--no-prefill-borrow", {"prefill_borrow": False})):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, f"universal_server.py does not support {flag}"):
                self.plan(**options)

        for action in ("", ", action='store_true'"):
            with self.subTest(action=action):
                server.write_text(_DSV41_STUB_SERVER.replace(", action=argparse.BooleanOptionalAction", action),
                                  encoding="utf-8")
                self.assertIn("--prefill-borrow", self.plan(prefill_borrow=True).command)
                with self.assertRaisesRegex(ValueError, "universal_server.py does not support --no-prefill-borrow"):
                    self.plan(prefill_borrow=False)
        server.write_text("from argparse import BooleanOptionalAction\n" +
                          _DSV41_STUB_SERVER.replace("argparse.BooleanOptionalAction", "BooleanOptionalAction"),
                          encoding="utf-8")
        self.assertIn("--no-prefill-borrow", self.plan(prefill_borrow=False).command)
        engine.write_bytes(_DSV41_W22V_ENGINE.replace(b"--no-prefill-borrow", b""))
        with self.assertRaisesRegex(ValueError, "engine predates.*--no-prefill-borrow"):
            self.plan(prefill_borrow=False)

    def test_deepseek41_serve_and_switch_overrides(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        expected = str(Path.cwd() / "-my profile.xeh")
        flags = ["--xeh=-my profile.xeh", "--no-prefill-borrow"]
        active = dict(model="fixture", backend="b70-universal", topology="1", fidelity_badge="lossless")
        with (mock.patch.object(main, "get_b70_home", return_value=self.root),
              mock.patch.object(main, "_ensure_model_present", return_value=self.entry),
              mock.patch.object(main, "run_daemon", return_value=0) as run,
              mock.patch.object(main, "_http_json", return_value={"active": active}) as http,
              mock.patch.object(main.subprocess, "Popen") as spawn, mock.patch("sys.stdout")):
            spawn.return_value.poll.return_value = None
            argv = ["serve", self.entry.id, "--port", "8001", *flags]
            self.assertEqual(main.main(argv), 0)
            initial = run.call_args.kwargs["initial_load"]
            self.assertEqual(initial["xeh"], expected)
            self.assertIs(initial["prefill_borrow"], False)
            self.assertEqual(main.main([*argv, "--daemon"]), 0)
            child = spawn.call_args.args[0]
            self.assertEqual(self.flag(child, "--xeh"), expected)
            self.assertIn("--no-prefill-borrow", child)
            self.assertNotIn("--prefill-borrow", child)
            for command in ("load", "switch"):
                self.assertEqual(main.main([command, self.entry.id, "--port", "8001", *flags]), 0)
                payload = http.call_args.kwargs["payload"]
                self.assertEqual(payload["xeh"], expected)
                self.assertIs(payload["prefill_borrow"], False)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main.main(["serve", "--no-prefill-borrow"]), 1)
            self.assertIn("requires an initial model", err.getvalue())

    def test_deepseek41_daemon_validates_and_preserves_overrides(self):
        ctrl = daemon.DaemonController(host="127.0.0.1", port=8001)
        with (mock.patch.object(daemon, "resolve_model", return_value=self.entry),
              mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report(self.SIX)) as doctor,
              mock.patch.object(daemon, "build_launch_plan", side_effect=RuntimeError("captured")) as plan):
            for bad in ({"xeh": ""}, {"xeh": "  "}, {"xeh": False}, {"xeh": 1}, {"xeh": "a\0b"},
                        {"prefill_borrow": "false"}, {"prefill_borrow": 0}):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "xeh|prefill_borrow"):
                    ctrl.load_model({"model": self.entry.id, **bad})
            doctor.assert_not_called()
            for fields in ({}, {"xeh": None, "prefill_borrow": None}, {"xeh": "off", "prefill_borrow": False},
                           {"xeh": "auto", "prefill_borrow": True}):
                with self.subTest(fields=fields), self.assertRaisesRegex(RuntimeError, "captured"):
                    ctrl.load_model({"model": self.entry.id, **fields})
                self.assertEqual(plan.call_args.kwargs["free_cards"], self.SIX)
                opts = plan.call_args.args[1]
                self.assertEqual(opts.xeh, fields.get("xeh"))
                self.assertIs(opts.prefill_borrow, fields.get("prefill_borrow"))

    def test_spec_controls_the_dspark_drafter(self):
        plan = self.plan(spec=0)
        self.assertNotIn("--draft", plan.command)
        self.assertNotIn("--spec", plan.command)
        self.assertIn("plain", plan.fidelity_badge)
        plan = self.plan(quality="balanced", spec=0)
        self.assertEqual((self.flag(plan.command, "--kv"), self.flag(plan.command, "--mode")), ("f16", "balanced"))
        self.assertNotIn("--draft", plan.command)
        for spec in (1, 3, 5):
            with self.subTest(spec=spec):
                plan = self.plan(spec=spec)
                self.assertEqual(self.flag(plan.command, "--spec"), str(spec))
                self.assertEqual(self.flag(plan.command, "--draft"), str(self.tree["dspark"].resolve()))
        plan = self.plan(use_drafter=False)
        self.assertNotIn("--draft", plan.command)
        self.assertNotIn("--spec", plan.command)
        for spec in (6, 7, 9):
            plan = self.plan(spec=spec)
            self.assertEqual(self.flag(plan.command, "--spec"), "5")
            self.assertIn("clamped to 5", plan.quality_warning)
        other = _make_synthetic_gguf(self.root / "dspark-DeepSeek-V4.1-Flash-1017-MXFP4.gguf", "dflash", "x")
        plan = self.plan(draft=str(other))
        self.assertEqual((self.flag(plan.command, "--draft"), self.flag(plan.command, "--spec")), (str(other), "5"))
        plan = self.plan(draft=str(other), spec=2)
        self.assertEqual(self.flag(plan.command, "--spec"), "2")
        for kwargs, error, message in (
            ({"spec": 3, "use_drafter": False}, ValueError, "--no-drafter"),
            ({"spec": 0, "draft": str(other)}, ValueError, "pass only one"),
            ({"spec": -1}, ValueError, "Invalid --spec"),
            ({"spec": True}, ValueError, "Invalid --spec"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(error, message):
                self.plan(**kwargs)
        # No DSpark file on disk: the default plan runs the plain target; an explicit depth cannot be honoured.
        bare = catalog.resolve_model(str(_make_dsv41_tree(self.root / "bare", dspark=False)["main"]))
        self.assertIsNone(bare.drafter_path)
        self.assertNotIn("--draft", self.plan(entry=bare).command)
        with self.assertRaisesRegex(FileNotFoundError, "DSpark drafter"):
            self.plan(entry=bare, spec=3)

    def test_lookup_replaces_auto_dspark(self):
        self.assertTrue(self.tree["dspark"].is_file())
        for k, kwargs in ((5, {}), (1, {"spec": 0}), (3, {"use_drafter": False})):
            with self.subTest(k=k, kwargs=kwargs):
                plan = self.plan(lookup=k, **kwargs)
                self.assertEqual(self.flag(plan.command, "--lookup"), str(k))
                self.assertNotIn("--draft", plan.command)
                self.assertNotIn("--spec", plan.command)
                self.assertIn(f"Lookup k={k}", plan.fidelity_badge)
                self.assertNotIn("DSpark", plan.fidelity_badge)

    @mock.patch.dict(os.environ, {"B70_PROMPT_LOOKUP": "5"})
    def test_lookup_zero_is_explicit_off_without_disabling_dspark(self):
        for spec in (None, 5):
            with self.subTest(spec=spec):
                plan = self.plan(lookup=0, spec=spec)
                self.assertEqual(self.flag(plan.command, "--lookup"), "0")
                self.assertEqual(plan.env["B70_PROMPT_LOOKUP"], "0")
                self.assertEqual(self.flag(plan.command, "--draft"), str(self.tree["dspark"].resolve()))
                self.assertEqual(self.flag(plan.command, "--spec"), "5")
                self.assertIn("DSpark k=5", plan.fidelity_badge)
        for kwargs in ({"spec": 0}, {"use_drafter": False}):
            with self.subTest(kwargs=kwargs):
                plan = self.plan(lookup=0, **kwargs)
                self.assertEqual(self.flag(plan.command, "--lookup"), "0")
                self.assertEqual(plan.env["B70_PROMPT_LOOKUP"], "0")
                self.assertNotIn("--draft", plan.command)
                self.assertNotIn("--spec", plan.command)
                self.assertIn("plain", plan.fidelity_badge)

        default = self.plan()
        self.assertNotIn("--lookup", default.command)
        self.assertEqual(default.env["B70_PROMPT_LOOKUP"], "5")
        self.assertEqual(os.environ["B70_PROMPT_LOOKUP"], "5")

    @mock.patch.dict(os.environ, {"B70_PROMPT_LOOKUP": "5"})
    def test_lookup_zero_legacy_server_checks_child_env_and_health(self):
        server = self.eng / "serve" / "universal_server.py"
        server.write_text(_DSV41_LEGACY_STUB_SERVER, encoding="utf-8")
        plan = self.plan(lookup=0, use_drafter=False)
        self.assertNotIn("--lookup", plan.command)
        self.assertNotIn("--draft", plan.command)
        self.assertEqual(plan.env["B70_PROMPT_LOOKUP"], "0")
        self.assertEqual(os.environ["B70_PROMPT_LOOKUP"], "5")

        handle = planner.WorkerHandle(plan, mock.Mock(), self.root / "worker.log", 0)
        lookup_health = {"observed_spec_kind": "lookup", "observed_spec_depth": 5}
        with self.assertRaisesRegex(RuntimeError, "despite explicit --lookup 0"):
            planner._confirm_worker_health(handle, lookup_health)
        for kind, depth in (("none", 0), ("dspark", 5)):
            with self.subTest(kind=kind):
                planner._confirm_worker_health(handle, {"observed_spec_kind": kind, "observed_spec_depth": depth})

        inherited = self.plan(use_drafter=False)
        self.assertNotIn("--lookup", inherited.command)
        self.assertEqual(inherited.env["B70_PROMPT_LOOKUP"], "5")
        inherited_handle = planner.WorkerHandle(inherited, mock.Mock(), self.root / "worker.log", 0)
        planner._confirm_worker_health(inherited_handle, lookup_health)

    def test_lookup_depth_and_dspark_conflicts(self):
        with self.assertRaisesRegex(ValueError, r"--lookup for DeepSeek.*must be 0\.\.5 \(got 6\)"):
            self.plan(lookup=6)
        with self.assertRaisesRegex(ValueError, "--lookup and --draft are mutually exclusive"):
            self.plan(lookup=5, draft=str(self.tree["dspark"]))
        with self.assertRaisesRegex(ValueError, "--lookup cannot be combined with --spec > 0"):
            self.plan(lookup=5, spec=3)

    def test_lookup_requires_deepseek41_engine_marker_and_server_flag(self):
        engine = self.engine
        server = self.eng / "serve" / "universal_server.py"
        # Old engine + new server
        engine.write_bytes(b"\x7fELF Architectures: deepseek41\nUsage: --lookup --prompt-lookup")
        with self.assertRaisesRegex(ValueError, "predates DeepSeek-V4.1 prompt lookup"):
            self.plan(lookup=5)
        self.assertEqual(self.flag(self.plan(lookup=0, spec=0).command, "--lookup"), "0")
        # New engine + new server
        engine.write_bytes(_DSV41_ENGINE)
        self.assertEqual(self.flag(self.plan(lookup=5).command, "--lookup"), "5")
        # New engine + old server lacking DEEPSEEK41_LOOKUP_MAX
        server.write_text(_DSV41_STUB_SERVER.replace("DEEPSEEK41_LOOKUP_MAX = 5\n", ""), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "predates DeepSeek-V4.1 prompt lookup.*B70_ENGINE_DIR"):
            self.plan(lookup=5)
        # Missing --lookup completely
        server.write_text(_DSV41_LEGACY_STUB_SERVER, encoding="utf-8")
        for k in (1, 5):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "does not support --lookup"):
                self.plan(lookup=k)

    def test_lookup_477_exact_sources_env_zero_and_health_confirmation(self):
        from b70_cli import daemon as b70_daemon

        repo_root = Path(__file__).resolve().parent.parent
        new_server_src = (repo_root / "arcane" / "serve" / "universal_server.py").read_text(encoding="utf-8")
        try:
            old_server_src = subprocess.check_output(
                ["git", "-C", str(repo_root), "show", "79754d2fbbd8d257bdb2f4c227a181a749a6b89d:arcane/serve/universal_server.py"],
                text=True, stderr=subprocess.DEVNULL,
            )
        except Exception:
            old_server_src = _DSV41_STUB_SERVER.replace("DEEPSEEK41_LOOKUP_MAX = 5\n", "")

        engine = self.engine
        server = self.eng / "serve" / "universal_server.py"
        engine.write_bytes(_DSV41_ENGINE)

        # Exact old Wave-21N server rejects --lookup 5 even with matching new engine.
        server.write_text(old_server_src, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "server .*predates DeepSeek-V4.1 prompt lookup"):
            self.plan(lookup=5)

        # Matching Wave-21X+ server accepts --lookup 5, skips auto-DSpark, and overrides inherited B70_PROMPT_LOOKUP on --lookup 0.
        server.write_text(new_server_src, encoding="utf-8")
        with mock.patch.dict(os.environ, {"B70_PROMPT_LOOKUP": "5"}):
            p5 = self.plan(lookup=5)
            self.assertEqual(self.flag(p5.command, "--lookup"), "5")
            self.assertNotIn("--draft", p5.command)
            self.assertEqual(p5.env["B70_PROMPT_LOOKUP"], "5")

            p0 = self.plan(lookup=0)
            self.assertEqual(self.flag(p0.command, "--lookup"), "0")
            self.assertEqual(self.flag(p0.command, "--draft"), str(self.tree["dspark"].resolve()))
            self.assertEqual(p0.env["B70_PROMPT_LOOKUP"], "0")

            p0_plain = self.plan(lookup=0, use_drafter=False)
            self.assertEqual(self.flag(p0_plain.command, "--lookup"), "0")
            self.assertNotIn("--draft", p0_plain.command)
            self.assertEqual(p0_plain.env["B70_PROMPT_LOOKUP"], "0")

        # start_worker /health gate fails closed on mismatched worker readiness reply and updates confirmed badge on match.
        plan5 = self.plan(lookup=5)
        for bad_payload in (
            {"status": "ready", "observed_spec_kind": "none", "observed_spec_depth": 0},
            {"status": "ready", "observed_spec_kind": "lookup", "observed_spec_depth": 3},
            {"status": "ready"},
        ):
            proc = mock.MagicMock()
            proc.poll.return_value = None
            proc.returncode = 0
            resp = mock.MagicMock()
            resp.status = 200
            resp.read.return_value = json.dumps(bad_payload).encode("utf-8")
            cm = mock.MagicMock()
            cm.__enter__.return_value = resp
            cm.__exit__.return_value = False
            with mock.patch.object(planner.subprocess, "Popen", return_value=proc), \
                 mock.patch.object(planner.urllib.request, "urlopen", return_value=cm), \
                 mock.patch.object(planner, "_terminate_pg") as term:
                with self.assertRaisesRegex(RuntimeError, "did not confirm --lookup 5"):
                    planner.start_worker(plan5, wait_ready_s=2.0)
                term.assert_called_once()

        plan0 = self.plan(lookup=0, use_drafter=False)
        proc = mock.MagicMock()
        proc.poll.return_value = None
        resp_bad0 = mock.MagicMock()
        resp_bad0.status = 200
        resp_bad0.read.return_value = json.dumps(
            {"status": "ready", "observed_spec_kind": "lookup", "observed_spec_depth": 5}
        ).encode("utf-8")
        cm0 = mock.MagicMock()
        cm0.__enter__.return_value = resp_bad0
        cm0.__exit__.return_value = False
        with mock.patch.object(planner.subprocess, "Popen", return_value=proc), \
             mock.patch.object(planner.urllib.request, "urlopen", return_value=cm0), \
             mock.patch.object(planner, "_terminate_pg") as term:
            with self.assertRaisesRegex(RuntimeError, "despite explicit --lookup 0"):
                planner.start_worker(plan0, wait_ready_s=2.0)
            term.assert_called_once()

        resp_ok = mock.MagicMock()
        resp_ok.status = 200
        resp_ok.read.return_value = json.dumps(
            {"status": "ready", "observed_spec_kind": "lookup", "observed_spec_depth": 5}
        ).encode("utf-8")
        cm_ok = mock.MagicMock()
        cm_ok.__enter__.return_value = resp_ok
        cm_ok.__exit__.return_value = False
        with mock.patch.object(planner.subprocess, "Popen", return_value=proc), \
             mock.patch.object(planner.urllib.request, "urlopen", return_value=cm_ok):
            handle = planner.start_worker(plan5, wait_ready_s=2.0)
        self.assertEqual(handle.observed_spec_kind, "lookup")
        self.assertEqual(handle.observed_spec_depth, 5)
        self.assertIn("Lookup k=5", handle.confirmed_fidelity_badge)

        # Also confirm DSpark /health reporting ("dspark") sets confirmed_fidelity_badge properly.
        plan_dspark = self.plan(lookup=0)
        resp_dspark = mock.MagicMock()
        resp_dspark.status = 200
        resp_dspark.read.return_value = json.dumps(
            {"status": "ready", "observed_spec_kind": "dspark", "observed_spec_depth": 5}
        ).encode("utf-8")
        cm_ds = mock.MagicMock()
        cm_ds.__enter__.return_value = resp_dspark
        cm_ds.__exit__.return_value = False
        with mock.patch.object(planner.subprocess, "Popen", return_value=proc), \
             mock.patch.object(planner.urllib.request, "urlopen", return_value=cm_ds):
            handle_ds = planner.start_worker(plan_dspark, wait_ready_s=2.0)
        self.assertEqual(handle_ds.observed_spec_kind, "dspark")
        self.assertEqual(handle_ds.observed_spec_depth, 5)
        self.assertIn("DSpark k=5", handle_ds.confirmed_fidelity_badge)

        # Daemon load_model path (b70 serve / switch) forwards lookup and reports confirmed badge.
        fake_doc = _free_b70_report(self.SIX)
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.tree["repo"]]), \
             mock.patch.object(planner, "find_installed_universal_engine", return_value=self.eng), \
             mock.patch.object(b70_daemon, "pick_free_port", return_value=18125), \
             mock.patch.object(b70_daemon, "run_doctor", return_value=fake_doc), \
             mock.patch.object(b70_daemon, "start_worker") as mock_start:
            def _fake_start(plan, **_kw):
                h = mock.MagicMock()
                h.plan = plan
                h.base_url.return_value = "http://127.0.0.1:18125"
                h.ctxkeeper_url.return_value = None
                h.process.pid = 4242
                h.log_path = self.root / "w.log"
                h.started_at = 0.0
                h.observed_spec_kind = "lookup"
                h.observed_spec_depth = 5
                h.confirmed_fidelity_badge = plan.fidelity_badge
                return h
            mock_start.side_effect = _fake_start
            ctrl = b70_daemon.DaemonController("127.0.0.1", 8080)
            res = ctrl.load_model({"model": str(self.tree["main"]), "lookup": 5, "ctx": 32768})
            cmd = mock_start.call_args.args[0].command
            self.assertEqual(self.flag(cmd, "--lookup"), "5")
            self.assertNotIn("--draft", cmd)
            self.assertEqual(res["active"]["observed_spec_kind"], "lookup")
            self.assertEqual(res["active"]["observed_spec_depth"], 5)

    def test_terminate_pg_signals_leader_before_group_sweep(self):
        # Clean leader exit with empty process group never sends killpg(SIGTERM) to grandchildren.
        proc = mock.MagicMock()
        proc.pid = 9001
        proc.poll.side_effect = [None, 0]
        with mock.patch.object(planner, "WINDOWS", False), \
             mock.patch.object(planner.os, "getpgid", return_value=9001), \
             mock.patch.object(planner.os, "killpg", side_effect=ProcessLookupError) as mock_killpg:
            planner._terminate_pg(proc, timeout_s=2.0)
        proc.terminate.assert_called_once_with()
        mock_killpg.assert_called_once_with(9001, 0)

        # If stragglers remain after leader exit, sweep with SIGTERM then SIGKILL.
        proc2 = mock.MagicMock()
        proc2.pid = 9002
        proc2.poll.side_effect = [None, 0]
        with mock.patch.object(planner, "WINDOWS", False), \
             mock.patch.object(planner.os, "getpgid", return_value=9002), \
             mock.patch.object(planner.os, "killpg") as mock_killpg, \
             mock.patch.object(planner.time, "sleep"):
            planner._terminate_pg(proc2, timeout_s=1.0)
        proc2.terminate.assert_called_once_with()
        self.assertIn(mock.call(9002, planner.signal.SIGTERM), mock_killpg.mock_calls)
        self.assertIn(mock.call(9002, planner.signal.SIGKILL), mock_killpg.mock_calls)

        # Timeout waiting for leader escalates to killpg SIGTERM -> SIGKILL.
        proc3 = mock.MagicMock()
        proc3.pid = 9003
        proc3.poll.return_value = None
        with mock.patch.object(planner, "WINDOWS", False), \
             mock.patch.object(planner.os, "getpgid", return_value=9003), \
             mock.patch.object(planner.os, "killpg") as mock_killpg, \
             mock.patch.object(planner.time, "sleep"):
            planner._terminate_pg(proc3, timeout_s=0.05)
        proc3.terminate.assert_called_once_with()
        self.assertIn(mock.call(9003, planner.signal.SIGTERM), mock_killpg.mock_calls)
        self.assertIn(mock.call(9003, planner.signal.SIGKILL), mock_killpg.mock_calls)

    def test_unsupported_options_are_refused_not_dropped(self):
        for kwargs, message in (
            ({"mtp": 2}, "no MTP head"), ({"mtp_adaptive": True}, "no MTP head"), ({"mtp_tau": 0.5}, "no MTP head"),
            ({"dflash_spec": 3}, "no DFlash-2"), ({"lookup": 9}, "--lookup"),
            ({"slots": 2}, "one sequence"), ({"profile": "concurrent"}, "one sequence"),
            ({"replicas": 2}, "one sequence"), ({"replica_cards": "0,1,2;3,4,5"}, "one sequence"),
            ({"use_vision": True}, "--vision"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                self.plan(**kwargs)
        plan = self.plan(mtp=0, use_vision="auto", p2p="off")
        for absent in ("--mtp", "--vision"):
            self.assertNotIn(absent, plan.command)
        self.assertEqual(self.flag(plan.command, "--p2p"), "off")
        self.assertEqual(plan.env["B70_TP_P2P"], "0")

    def test_deepseek41_wave32_multislot_planning_and_capabilities(self):
        """#672: capability-aware DeepSeek-V4.1 multi-slot CLI planning, rollback, VRAM budget, and daemon switch."""
        from b70_cli import daemon as b70_daemon

        repo_root = Path(__file__).resolve().parent.parent
        srv_dir = repo_root / "arcane" / "serve"
        real_server_bytes = (srv_dir / "universal_server.py").read_bytes()
        engine = self.engine
        server = self.eng / "serve" / "universal_server.py"
        manifest_path = self.eng / "manifest.json"
        w32_engine = _DSV41_W22V_ENGINE + b"\0deepseek41 --kv fp4\0B70_DSV41_WIDE64\0DeepSeek41: --slots must be in 1..32 (B70_DSV41_WIDE64=0), 1..64\0"
        w25h_engine = _DSV41_W22V_ENGINE + b"\0DeepSeek41: --slots must be in 1..32\0"

        # 1. Default single-slot and old-bundle single-slot remain unchanged (auto-DSpark kept, --slots omitted).
        p1_old = self.plan()
        self.assertNotIn("--slots", p1_old.command)
        self.assertEqual(p1_old.concurrency, 1)
        self.assertEqual(self.flag(p1_old.command, "--kv"), "f16")
        self.assertIn("--draft", p1_old.command)

        # 2. Capability pair checks: older engine + new wrapper (+ lying manifest claiming 64) MUST still fail closed.
        server.write_bytes(real_server_bytes)
        manifest_path.write_text(json.dumps({"backends": {"arcane-universal": {"deepseek41_max_slots": 64}}}), encoding="utf-8")
        for s in (2, 32, 64):
            with self.subTest(case="old_engine_new_server", slots=s), \
                 self.assertRaisesRegex(ValueError, "Selected Arcane engine.*supports at most 1 slot.*wrapper alone"):
                self.plan(slots=s)
        manifest_path.unlink()

        # 3. Reverse mismatch: new Wave-32 engine + older wrapper (no DEEPSEEK41_MAX_SLOTS) MUST fail naming server.
        engine.write_bytes(w32_engine)
        server.write_text(_DSV41_STUB_SERVER, encoding="utf-8")
        for s in (2, 32, 64):
            with self.subTest(case="new_engine_old_server", slots=s), \
                 self.assertRaisesRegex(ValueError, "Selected Arcane server.*supports at most 1 slot"):
                self.plan(slots=s)

        # 4. Wave-25H (32-slot) engine + real Wave-32/35 wrapper: 2/32 pass, 33/64 rejected naming engine.
        engine.write_bytes(w25h_engine)
        server.write_bytes(real_server_bytes)
        self.assertEqual(self.flag(self.plan(slots=32).command, "--slots"), "32")
        for s in (33, 64):
            with self.subTest(case="w25h_engine", slots=s), \
                 self.assertRaisesRegex(ValueError, "Selected Arcane engine.*supports at most 32 slot"):
                self.plan(slots=s)

        # 5. Matching Wave-32+ engine + real universal_server.py: 1, 2, 32, 33, 64 pass; 65 always rejected.
        engine.write_bytes(w32_engine)
        with mock.patch.object(sys, "path", [str(srv_dir), *sys.path]):
            import universal_server as real_server
        self.addCleanup(os.chdir, os.getcwd())
        for s in (1, 2, 32, 33, 64):
            with self.subTest(slots=s):
                plan = self.plan(slots=s, ctx=4096)
                self.assertEqual(plan.cards, self.SIX)
                self.assertEqual(plan.concurrency, s)
                self.assertEqual(plan.ctx, 4096)
                self.assertEqual(self.flag(plan.command, "--kv"), "f16")
                self.assertEqual(self.flag(plan.command, "--ctx"), "4096")
                if s == 1:
                    self.assertNotIn("--slots", plan.command)
                    self.assertIn("--draft", plan.command)
                else:
                    self.assertEqual(self.flag(plan.command, "--slots"), str(s))
                    self.assertNotIn("--draft", plan.command)
                    self.assertNotIn("--spec", plan.command)
                    self.assertIn(f"slots={s}", plan.topology_label)
                    self.assertIn("plain", plan.fidelity_badge)
                    self.assertIn("auto-DSpark disabled", plan.quality_warning or "")
                    # Verify real universal_server.py forwards exact --slots/--ctx/--kv to one EP engine.
                    os.chdir(plan.cwd)
                    with mock.patch.object(real_server.subprocess, "Popen", side_effect=RuntimeError("captured")) as popen, \
                         self.assertRaisesRegex(RuntimeError, "captured"):
                        real_server.main(plan.command[2:])
                    worker_argv = popen.call_args.args[0]
                    self.assertEqual(self.flag(worker_argv, "--slots"), str(s))
                    self.assertEqual(self.flag(worker_argv, "--ctx"), "4096")
                    self.assertEqual(self.flag(worker_argv, "--kv"), "f16")
        with self.assertRaisesRegex(ValueError, r"supports --slots 1\.\.64 \(got 65\)"):
            self.plan(slots=65)

        # 6. Manifest can tighten cap (e.g. manifest=32 on Wave-32 engine -> 32 passes, 33 rejected).
        manifest_path.write_text(json.dumps({"backends": {"arcane-universal": {"deepseek41_max_slots": 32}}}), encoding="utf-8")
        self.assertEqual(self.flag(self.plan(slots=32).command, "--slots"), "32")
        with self.assertRaisesRegex(ValueError, "max 32 slots"):
            self.plan(slots=33)
        manifest_path.unlink()

        # 7. B70_DSV41_WIDE64=0 rollback flag rejects 33..64 cleanly while keeping 1/2/32 working.
        with mock.patch.dict(os.environ, {"B70_DSV41_WIDE64": "0"}):
            for ok_s in (1, 2, 32):
                self.assertEqual(self.plan(slots=ok_s).concurrency, ok_s)
            for bad_s in (33, 64):
                with self.subTest(rollback_slots=bad_s), \
                     self.assertRaisesRegex(ValueError, r"1\.\.32 when B70_DSV41_WIDE64=0"):
                    self.plan(slots=bad_s)
        with mock.patch.dict(os.environ, {"B70_DSV41_WIDE64": "1"}):
            self.assertEqual(self.flag(self.plan(slots=64).command, "--slots"), "64")

        # 8. Profile concurrent + per-slot ctx_per_session + concurrency bounds.
        pc = self.plan(profile="concurrent", concurrency=48, ctx_per_session=16384)
        self.assertEqual((self.flag(pc.command, "--slots"), self.flag(pc.command, "--ctx"), pc.concurrency),
                         ("48", "16384", 48))
        with self.assertRaisesRegex(ValueError, r"1\.\.64 \(got 65\)"):
            self.plan(profile="concurrent", concurrency=65)

        # 9. Explicit incompatible DSpark/lookup/replicas rejected without silent feature loss.
        for bad_kwargs, pattern in (
            ({"slots": 2, "draft": str(self.tree["dspark"])}, "--draft.*requires --slots 1"),
            ({"slots": 2, "spec": 3}, "--spec 3.*requires --slots 1"),
            ({"slots": 2, "lookup": 5}, "--lookup requires --slots 1"),
            ({"slots": 2, "replicas": 2}, "--replicas/--replica-cards"),
            ({"slots": 2, "replica_cards": "0,1,2;3,4,5"}, "--replicas/--replica-cards"),
        ):
            with self.subTest(incompatible=bad_kwargs), self.assertRaisesRegex(ValueError, pattern):
                self.plan(**bad_kwargs)

        # 10. FP4 Lossless constraint preserved under multi-slot; FP4 + balanced passes.
        with self.assertRaisesRegex(ValueError, "--kv fp4.*lossy.*balanced or speed"):
            self.plan(slots=32, quality="lossless", kv="fp4")
        p_fp4 = self.plan(slots=64, quality="balanced", kv="fp4", ctx=16384)
        self.assertEqual((self.flag(p_fp4.command, "--slots"), self.flag(p_fp4.command, "--kv"),
                          self.flag(p_fp4.command, "--mode")), ("64", "fp4", "balanced"))
        self.assertTrue(p_fp4.fidelity_badge.startswith("BALANCED | FP4 KV"), p_fp4.fidelity_badge)

        # 11. Insufficient per-rank VRAM budget rejected upfront; lowering KV precision or slots fits.
        # At 64 slots x 16384 ctx, rank 0 FP16 KV is ~1.34 GiB (> 0.50 GiB hard budget under 1024 MiB cap),
        # while FP4 KV is ~0.42 GiB (fits within 0.50 GiB hard budget).
        with mock.patch.dict(os.environ, {"B70_DSV41_VRAM_CAP_MIB": "1024"}):
            with self.assertRaisesRegex(ValueError, r"exceeds per-rank VRAM budget on rank 0 \(card 0\)"):
                self.plan(slots=64, ctx=16384, kv="f16")
            self.assertEqual(self.flag(self.plan(slots=64, ctx=16384, quality="balanced", kv="fp4").command, "--kv"), "fp4")
            self.assertEqual(self.flag(self.plan(slots=16, ctx=16384, kv="f16").command, "--slots"), "16")

        # 12. Mocked /health ready receipt confirmation fails closed on mismatched or missing slots.
        plan64 = self.plan(slots=64, ctx=4096)
        proc = mock.MagicMock()
        proc.poll.return_value = None
        for bad_health in ({"status": "ready", "slots": 1}, {"status": "ready"}):
            resp = mock.MagicMock()
            resp.status = 200
            resp.read.return_value = json.dumps(bad_health).encode("utf-8")
            cm = mock.MagicMock()
            cm.__enter__.return_value = resp
            cm.__exit__.return_value = False
            with mock.patch.object(planner.subprocess, "Popen", return_value=proc), \
                 mock.patch.object(planner.urllib.request, "urlopen", return_value=cm), \
                 mock.patch.object(planner, "_terminate_pg") as term:
                with self.assertRaisesRegex(RuntimeError, "did not confirm --slots 64"):
                    planner.start_worker(plan64, wait_ready_s=2.0)
                term.assert_called_once()
        resp_ok = mock.MagicMock()
        resp_ok.status = 200
        resp_ok.read.return_value = json.dumps({"status": "ready", "slots": 64, "observed_spec_kind": "none"}).encode("utf-8")
        cm_ok = mock.MagicMock()
        cm_ok.__enter__.return_value = resp_ok
        cm_ok.__exit__.return_value = False
        with mock.patch.object(planner.subprocess, "Popen", return_value=proc), \
             mock.patch.object(planner.urllib.request, "urlopen", return_value=cm_ok):
            handle64 = planner.start_worker(plan64, wait_ready_s=2.0)
        self.assertEqual(handle64.plan.concurrency, 64)

        # 13. Daemon restart/switch capability changes: failing reload preserves existing active 64-slot worker.
        fake_doc = _free_b70_report(self.SIX)
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.tree["repo"]]), \
             mock.patch.object(planner, "find_installed_universal_engine", return_value=self.eng), \
             mock.patch.object(b70_daemon, "pick_free_port", return_value=18130), \
             mock.patch.object(b70_daemon, "run_doctor", return_value=fake_doc), \
             mock.patch.object(b70_daemon, "stop_worker") as mock_stop, \
             mock.patch.object(b70_daemon, "start_worker") as mock_start:
            def _fake_start(plan, **_kw):
                h = mock.MagicMock()
                h.plan = plan
                h.base_url.return_value = "http://127.0.0.1:18130"
                h.ctxkeeper_url.return_value = None
                h.process.pid = 5150
                h.log_path = self.root / "w64.log"
                h.started_at = 0.0
                h.observed_spec_kind = "none"
                h.observed_spec_depth = 0
                h.confirmed_fidelity_badge = plan.fidelity_badge
                return h
            mock_start.side_effect = _fake_start
            ctrl = b70_daemon.DaemonController("127.0.0.1", 8080)
            ctrl.load_model({"model": str(self.tree["main"]), "slots": 64, "ctx": 4096})
            self.assertEqual(self.flag(mock_start.call_args.args[0].command, "--slots"), "64")
            # Capability downgrade via rollback env -> rejected BEFORE stopping active slot.
            with mock.patch.dict(os.environ, {"B70_DSV41_WIDE64": "0"}):
                with self.assertRaisesRegex(ValueError, "B70_DSV41_WIDE64=0"):
                    ctrl.load_model({"model": str(self.tree["main"]), "slots": 64, "ctx": 4096})
                mock_stop.assert_not_called()
                self.assertEqual(len(ctrl.slots), 1)
                # Switching to 32 slots under rollback succeeds cleanly and stops the prior 64-slot worker.
                ctrl.load_model({"model": str(self.tree["main"]), "slots": 32, "ctx": 4096})
                mock_stop.assert_called_once()
                self.assertEqual(self.flag(mock_start.call_args.args[0].command, "--slots"), "32")
            # Bundle downgrade (older engine binary) -> rejected BEFORE stopping active 32-slot worker.
            engine.write_bytes(_DSV41_ENGINE)
            with self.assertRaisesRegex(ValueError, "Selected Arcane engine.*supports at most 1 slot"):
                ctrl.load_model({"model": str(self.tree["main"]), "slots": 32, "ctx": 4096})
            self.assertEqual(mock_stop.call_count, 1)
            self.assertEqual(len(ctrl.slots), 1)

    def test_spec_is_refused_for_other_models(self):
        qwen = _make_synthetic_gguf(self.root / "Qwen3.8-27B-Q4_K_M.gguf", "qwen35", "Qwen3.8")
        with self.assertRaisesRegex(ValueError, "--spec sets the DeepSeek-V4.1 DSpark depth"):
            self.plan(entry=catalog.resolve_model(str(qwen)), spec=3)
        fallback = catalog.ModelEntry(id="x", name="x", tier=2, engine="llama-server", architecture="llama",
                                      local_path=str(qwen))
        with mock.patch.object(planner, "find_llama_server", return_value="/usr/bin/llama-server"), \
                self.assertRaisesRegex(ValueError, "--spec"):
            self.plan(entry=fallback, spec=3)

    def test_older_bundle_falls_back_to_lossless_honestly(self):
        engine = self.engine
        engine.write_bytes(_DSV41_ENGINE + b"\0ERROR: deepseek41 requires lossless FP16 KV (--mode lossless, no --kv q8_0)\n\0")
        self.assertFalse(planner.deepseek41_engine_supports_balanced(engine))
        self.assertFalse(planner.deepseek41_engine_supports_speed(engine))
        for quality in ("balanced", "speed"):
            with self.subTest(quality=quality):
                plan = self.plan(quality=quality)
                self.assertEqual((self.flag(plan.command, "--mode"), self.flag(plan.command, "--kv")), ("lossless", "f16"))
                self.assertEqual(plan.effective_quality, "lossless")
                self.assertIn("predates deepseek41 --mode balanced", plan.quality_warning)
                self.assertTrue(plan.fidelity_badge.startswith("LOSSLESS"))
                with self.assertRaisesRegex(ValueError, "--strict-quality"):
                    self.plan(quality=quality, strict_quality=True)
        engine.write_bytes(_DSV41_ENGINE + b"\0ERROR: deepseek41 supports --mode lossless or --mode balanced only\n\0")
        self.assertTrue(planner.deepseek41_engine_supports_balanced(engine))
        self.assertFalse(planner.deepseek41_engine_supports_speed(engine))
        self.assertEqual(self.plan(quality="balanced").effective_quality, "balanced")
        plan = self.plan(quality="speed")
        self.assertEqual((plan.effective_quality, plan.requested_quality), ("balanced", "speed"))
        self.assertEqual((self.flag(plan.command, "--mode"), self.flag(plan.command, "--kv")), ("balanced", "f16"))
        self.assertTrue(plan.fidelity_badge.startswith("BALANCED"))
        self.assertIn("predates deepseek41 --mode speed", plan.quality_warning)
        with self.assertRaisesRegex(ValueError, "predates deepseek41 --mode speed.*--strict-quality"):
            self.plan(quality="speed", strict_quality=True)
        # A server without --draft cannot carry the DSpark drafter.
        (self.eng / "serve" / "universal_server.py").write_text(
            _DSV41_STUB_SERVER.replace("ap.add_argument('--draft')\n", ""), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not support --draft"):
            self.plan()
        self.assertNotIn("--draft", self.plan(spec=0).command)

    def test_info_without_safe_vram_preserves_required_ep_topology(self):
        # A detected but unclassified card cannot establish a safe VRAM budget.
        unknown = hardware.GpuInfo(0, "0000:01:00.0", "0x8086", "0xffff", "Unknown Intel GPU", False, 0)
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[unknown]):
            info = planner.estimate_model_info(self.entry, planner.LaunchOptions(use_vision="auto"))
        self.assertEqual(info["rank_count"], 6)
        self.assertEqual(info["cards"], [])
        self.assertIsNone(info["recommended_cards"])
        self.assertIsNone(info["fits_vram"])
        self.assertIsNone(info["headroom_per_rank_gib"])
        self.assertIn("No usable GPU memory budget is known.", info["warnings"])
        self.assertFalse(any("Try a shorter context" in w for w in info["warnings"]))

    def test_info_rejects_shared_memory_on_any_ep_rank(self):
        discrete = [hardware.GpuInfo(i, f"0000:{i + 1:02x}:00.0", "0x8086", "0xe223",
                                    "Intel Arc Pro B70", True, 32) for i in range(6)]
        integrated = hardware.GpuInfo(6, "0000:00:02.0", "0x8086", "0x7d51",
                                     "Intel Core Ultra 200H", False, 0)
        self.assertTrue(integrated.profile.shared_memory)
        for available_gib in (32, 128):
            with (mock.patch.object(planner, "detect_intel_gpus", return_value=discrete + [integrated]),
                  mock.patch.object(planner, "read_mem_gib", return_value=(128, available_gib))):
                for shared_rank in (0, 5):
                    cards = list(range(5))
                    cards.insert(shared_rank, integrated.index)
                    with self.subTest(available_gib=available_gib, shared_rank=shared_rank):
                        with self.assertRaisesRegex(ValueError, "shared-memory GPU"):
                            planner.estimate_model_info(self.entry, planner.LaunchOptions(cards=cards))
                # An integrated device outside the selected group does not prevent EP6.
                for cards in (None, self.SIX):
                    info = planner.estimate_model_info(self.entry, planner.LaunchOptions(cards=cards))
                    self.assertEqual((info["cards"], info["recommended_cards"]), (self.SIX, 6))

    def test_info_plans_six_cards_and_excludes_the_engram_shard(self):
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[]):
            for quality in ("lossless", "balanced", "speed"):
                with self.subTest(quality=quality):
                    info = planner.estimate_model_info(self.entry, planner.LaunchOptions(quality=quality,
                                                                                         use_vision="auto"))
                    self.assertEqual((info["rank_count"], info["recommended_cards"], info["kv_dtype"]), (6, 6, "FP16"))
                    self.assertFalse(any("falls back to balanced" in w for w in info["warnings"]))
                    backbone = sum((self.tree["quant"] / n).stat().st_size for n in _DSV41_SHARDS[:5])
                    self.assertAlmostEqual(info["weights_per_rank_gib"] * 1024**3, (backbone + 5) // 6, delta=1)
                    self.assertTrue(any("Excluded NVMe Engram shard" in w for w in info["warnings"]))
                    self.assertEqual(info["drafter"], {"kind": "DSpark", "source": "external",
                                                       "path": str(self.tree["dspark"])})

    def test_info_deepseek41_all_ep_sizes(self):
        target = sum((self.tree["quant"] / name).stat().st_size for name in _DSV41_SHARDS[:5])
        draft = self.tree["dspark"].stat().st_size
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[]):
            for n in range(1, 9):
                cards = list(reversed(range(n)))
                with self.subTest(n=n):
                    info = planner.estimate_model_info(self.entry, planner.LaunchOptions(cards=cards))
                    self.assertEqual((info["cards"], info["rank_count"], info["kv_dtype"]), (cards, n, "FP16"))
                    self.assertEqual(info["weights_per_rank_gib"] * 1024**3, (target + n - 1) // n)
                    self.assertEqual(info["companions_gib"] * 1024**3, (draft + n - 1) // n)
                    self.assertIsNone(info["headroom_per_rank_gib"])
                    by_count = planner.estimate_model_info(self.entry, planner.LaunchOptions(gpus=n))
                    self.assertEqual(by_count["rank_count"], n)
            for cards in ([], [-1], [0, 0], list(range(9))):
                with self.subTest(cards=cards), self.assertRaises(ValueError):
                    planner.estimate_model_info(self.entry, planner.LaunchOptions(cards=cards))
        devices = [hardware.GpuInfo(i, "", "0x8086", "0xe223", "Intel Arc Pro B70", True, 32) for i in range(5)]
        with mock.patch.object(planner, "detect_intel_gpus", return_value=devices):
            auto = planner.estimate_model_info(self.entry, planner.LaunchOptions())
        self.assertEqual((auto["cards"], auto["rank_count"]), (list(range(5)), 5))

    @staticmethod
    def _write_sparse_gguf(path: Path, kvs: list[tuple[str, int, object]],
                           tensors: list[tuple[str, tuple[int, ...], int]]) -> Path:
        """Write a header-complete GGUF v3 file whose data region is sparse-truncated (zero large disk allocation)."""
        import math

        def pstr(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for key, kind, val in kvs:
            buf += pstr(key) + struct.pack("<I", kind)
            if kind == 4:      # UINT32
                buf += struct.pack("<I", val)
            elif kind == 8:    # STRING
                buf += pstr(val)
            elif kind == 9:    # INT32 ARRAY
                elem_kind, items = 5, val
                buf += struct.pack("<IQ", elem_kind, len(items))
                buf += struct.pack(f"<{len(items)}i", *items)
            else:
                raise ValueError(kind)
        offset = 0
        for name, shape, ttype in tensors:
            elems, block = planner._GGML_BLOCKS[ttype]
            nbytes = (shape[0] // elems) * block * math.prod(shape[1:])
            buf += pstr(name) + struct.pack("<I", len(shape))
            buf += struct.pack(f"<{len(shape)}Q", *shape)
            buf += struct.pack("<IQ", ttype, offset)
            offset = -(-(offset + nbytes) // 32) * 32
        data_start = -(-len(buf) // 32) * 32
        with path.open("wb") as f:
            f.write(buf)
            f.truncate(data_start + offset)
        return path

    @classmethod
    def _build_validated_dsv41_tree(cls, base: Path, *, dspark: bool = True) -> dict[str, Path]:
        repo = base / "DeepSeek-V4.1-Flash-1017-GGUF"
        quant = repo / "UD-IQ2_XXS"
        quant.mkdir(parents=True)
        E, FF, V, X = 5120, 2304, 129280, 384
        Q8, Q5K, Q6K, IQ2XXS, F32, BF16, MXFP4 = 8, 13, 14, 16, 0, 30, 39
        ratios = [1 if i in (2, 8, 14) else (2 if i == 20 else 0) for i in range(40)]
        kvs = [
            ("general.architecture", 8, "deepseek41"),
            ("general.name", 8, "DeepSeek-V4.1-Flash-1017"),
            ("deepseek41.block_count", 4, 40),
            ("deepseek41.expert_count", 4, X),
            ("deepseek41.context_length", 4, 1048576),
            ("deepseek41.attention.compress_ratios", 9, ratios),
            ("deepseek41.attention.kv_source_layers", 9, [2, 8, 14, 20]),
            ("deepseek41.attention.indexer.source_layers", 9, [2, 8, 14, 20, 24, 28, 32, 36]),
            ("deepseek41.ple.layers", 9, [1, 14]),
        ]
        per_shard: list[list[tuple[str, tuple[int, ...], int]]] = [[] for _ in range(5)]
        per_shard[0].extend([("token_embd.weight", (E, V), Q8), ("output_norm.weight", (E,), F32),
                             ("output.weight", (E, V), Q6K)])
        for il in range(40):
            s = il // 8
            b = f"blk.{il}."
            tlist = [
                (b + "ffn_gate_exps.weight", (E, FF, X), IQ2XXS),
                (b + "ffn_up_exps.weight", (E, FF, X), IQ2XXS),
                (b + "ffn_down_exps.weight", (FF, E, X), IQ2XXS),
                (b + "attn_norm.weight", (E,), F32), (b + "attn_sinks.weight", (64,), F32),
                (b + "attn_q_a.weight", (E, 1280), Q8), (b + "attn_q_a_norm.weight", (1280,), F32),
                (b + "attn_q_b.weight", (1280, 32768), Q6K), (b + "attn_kv.weight", (E, 512), Q8),
                (b + "attn_kv_a_norm.weight", (512,), F32), (b + "attn_output_a.weight", (4096, 8192), Q8),
                (b + "attn_output_b.weight", (8192, E), Q6K), (b + "hc_attn_fn.weight", (20480, 24), BF16),
                (b + "hc_attn_base.weight", (24,), F32), (b + "hc_attn_scale.weight", (3,), F32),
                (b + "hc_ffn_fn.weight", (20480, 24), BF16), (b + "hc_ffn_base.weight", (24,), F32),
                (b + "hc_ffn_scale.weight", (3,), F32), (b + "ffn_norm.weight", (E,), F32),
                (b + "ffn_gate_inp.weight", (E, X), F32), (b + "exp_probs_b.bias", (X,), F32),
                (b + "ffn_gate_shexp.weight", (E, FF), Q5K), (b + "ffn_up_shexp.weight", (E, FF), Q5K),
                (b + "ffn_down_shexp.weight", (FF, E), Q5K),
            ]
            if il in (2, 8, 14, 20):
                tlist.extend([(b + "attn_compressor_kv.weight", (E, 512), BF16),
                              (b + "attn_compressor_norm.weight", (512,), F32),
                              (b + "indexer.attn_k.weight", (512, 128), BF16),
                              (b + "indexer.k_norm.weight", (128,), F32)])
                if ratios[il] > 1:
                    tlist.append((b + "attn_compressor_gate.weight", (E, 512), BF16))
            if il in (2, 8, 14, 20, 24, 28, 32, 36):
                tlist.extend([(b + "indexer.attn_q_b.weight", (1280, 4096), BF16),
                              (b + "indexer.proj.weight", (E, 32), BF16)])
            if il in (1, 14):
                tlist.extend([(b + "engram_kv.weight", (6144, 25600), Q6K),
                              (b + "engram_gate.weight", (E, 4), F32)])
            per_shard[s].extend(tlist)
        paths = [cls._write_sparse_gguf(quant / _DSV41_SHARDS[i], kvs if i == 0 else [], per_shard[i]) for i in range(5)]
        engram = _make_tensor_gguf(quant / _DSV41_SHARDS[5], ["per_layer_token_embd.weight"])
        tree = {"repo": repo, "quant": quant, "main": paths[0], "engram": engram}
        if dspark:
            dkvs = [("general.architecture", 8, "dflash"), ("dflash.block_count", 4, 3), ("dflash.expert_count", 4, 128)]
            dt = [
                ("fc.weight", (3 * E, E), Q8), ("enc.output_norm.weight", (E,), F32),
                ("output_norm.weight", (E,), F32), ("conf_proj.weight", (E + 256, 1), F32),
                ("markov_w1.weight", (256, V), BF16), ("markov_w2.weight", (256, V), BF16),
            ]
            for s in range(3):
                b = f"blk.{s}."
                dt.extend([
                    (b + "ffn_gate_exps.weight", (E, FF, 128), MXFP4),
                    (b + "ffn_up_exps.weight", (E, FF, 128), MXFP4),
                    (b + "ffn_down_exps.weight", (FF, E, 128), MXFP4),
                    (b + "attn_norm.weight", (E,), F32), (b + "attn_sinks.weight", (64,), F32),
                    (b + "attn_q_a.weight", (E, 1280), Q8), (b + "attn_q_a_norm.weight", (1280,), F32),
                    (b + "attn_q_b.weight", (1280, 32768), Q8), (b + "attn_kv.weight", (E, 512), Q8),
                    (b + "attn_kv_a_norm.weight", (512,), F32), (b + "attn_output_a.weight", (4096, 8192), Q8),
                    (b + "attn_output_b.weight", (8192, E), Q8), (b + "hc_attn_fn.weight", (20480, 24), F32),
                    (b + "hc_attn_base.weight", (24,), F32), (b + "hc_attn_scale.weight", (3,), F32),
                    (b + "hc_ffn_fn.weight", (20480, 24), F32), (b + "hc_ffn_base.weight", (24,), F32),
                    (b + "hc_ffn_scale.weight", (3,), F32), (b + "ffn_norm.weight", (E,), F32),
                    (b + "ffn_gate_inp.weight", (E, 128), F32), (b + "exp_probs_b.bias", (128,), F32),
                    (b + "ffn_gate_shexp.weight", (E, FF), Q8), (b + "ffn_up_shexp.weight", (E, FF), Q8),
                    (b + "ffn_down_shexp.weight", (FF, E), Q8),
                ])
            tree["dspark"] = cls._write_sparse_gguf(repo / "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf", dkvs, dt)
        return tree

    def test_info_distinguishes_busiest_rank_and_dspark_owner_overhead(self):
        vdir = self.root / "validated"
        tree = self._build_validated_dsv41_tree(vdir, dspark=True)
        entry = catalog.resolve_model(str(tree["main"]))
        plain_tree = self._build_validated_dsv41_tree(self.root / "validated_plain", dspark=False)
        plain_entry = catalog.resolve_model(str(plain_tree["main"]))

        def mock_gpus(budgets):
            return [
                hardware.GpuInfo(idx, f"0000:0{idx}:00.0", "0x8086", "0xe223", "Intel Arc Pro B70", True,
                                 round(bud / 0.875, 6))
                for idx, bud in enumerate(budgets)
            ]

        with mock.patch.object(planner, "detect_intel_gpus", return_value=[]):
            info = planner.estimate_model_info(entry, planner.LaunchOptions(use_vision="auto"))
            plain = planner.estimate_model_info(plain_entry, planner.LaunchOptions(use_vision="auto"))

            for n in (1, 2, 4, 8):
                other = planner.estimate_model_info(entry, planner.LaunchOptions(cards=list(range(n))))
                for field in ("busiest_rank", "busiest_card", "per_rank_weights_gib", "per_rank_companions_gib"):
                    self.assertIsNone(other[field])
                self.assertTrue(any("full-residency averages" in w for w in other["warnings"]))
                self.assertAlmostEqual(other["weights_per_rank_gib"], sum(info["per_rank_weights_gib"]) / n)
                self.assertAlmostEqual(other["companions_gib"], sum(info["per_rank_companions_gib"]) / n)

        # Plain vs DSpark: 22/22/21/21/21/21 experts + Rank-5 owner tensors cleanly separated from averages.
        self.assertEqual(plain["per_rank_companions_gib"], [0.0] * 6)
        self.assertEqual(plain["busiest_rank"], 5)
        self.assertGreater(info["per_rank_companions_gib"][0], info["per_rank_companions_gib"][2])  # 22 vs 21 experts
        self.assertGreater(info["per_rank_companions_gib"][5] - info["companions_gib"], 0.55)
        self.assertEqual(info["busiest_rank"], 5)
        self.assertGreater(info["busiest_rank_used_gib"], info["weights_per_rank_gib"] + info["companions_gib"] + 0.7)
        self.assertTrue(any("Excluded NVMe Engram shard" in w for w in info["warnings"]))
        self.assertIsNone(info["headroom_per_rank_gib"])  # target compressed KV unmodeled

        # Reordered physical cards: owner is ALWAYS logical rank 5 -> physical card 0 under --cards 5,4,3,2,1,0.
        with mock.patch.object(planner, "detect_intel_gpus", return_value=mock_gpus([28.0] * 6)):
            reord = planner.estimate_model_info(entry, planner.LaunchOptions(cards=[5, 4, 3, 2, 1, 0], use_vision="auto"))
        self.assertEqual((reord["cards"], reord["busiest_rank"], reord["busiest_card"]), ([5, 4, 3, 2, 1, 0], 5, 0))
        self.assertEqual((reord["recommended_cards"], reord["fits_vram"]), (6, None))

        # Tight capacity strictly between 6-rank average (~24.20 GiB) and Rank-5 floor (~25.25 GiB): must fail fit!
        with mock.patch.object(planner, "detect_intel_gpus", return_value=mock_gpus([24.75] * 6)):
            tight = planner.estimate_model_info(entry, planner.LaunchOptions(use_vision="auto"))
        self.assertIsNone(tight["recommended_cards"])
        self.assertIs(tight["fits_vram"], False)
        self.assertIsNone(tight["headroom_per_rank_gib"])

        # Heterogeneous physical card at logical rank 5 (card 0=24.75 GiB) vs logical rank 0 (card 5=24.75 GiB).
        with mock.patch.object(planner, "detect_intel_gpus", return_value=mock_gpus([24.75] + [28.0] * 5)):
            bad_r5 = planner.estimate_model_info(entry, planner.LaunchOptions(cards=[5, 4, 3, 2, 1, 0], use_vision="auto"))
            ok_r5 = planner.estimate_model_info(entry, planner.LaunchOptions(cards=[0, 4, 3, 2, 1, 5], use_vision="auto"))
        self.assertIs(bad_r5["fits_vram"], False)
        self.assertIsNone(ok_r5["fits_vram"])
        self.assertEqual(ok_r5["recommended_cards"], 6)

        # Shared-memory iGPU host must still raise instead of claiming EP=6 support.
        igpu = hardware.GpuInfo(0, "0000:00:02.0", "0x8086", "0x64a0", "Intel Arc Graphics", False, 0)
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[igpu]), \
                mock.patch.object(planner, "read_mem_gib", return_value=(64.0, 48.0)), \
                self.assertRaisesRegex(ValueError, "shared-memory GPU cannot supply them"):
            planner.estimate_model_info(entry, planner.LaunchOptions(use_vision="auto"))

        # Custom / unvalidated DSpark companion falls back cleanly and labels unknowns instead of reporting Rank-5 peak.
        _make_synthetic_gguf(tree["dspark"], "dflash", "custom-unvalidated", expert_count=128)
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[]):
            custom = planner.estimate_model_info(entry, planner.LaunchOptions(use_vision="auto"))
        self.assertIsNone(custom["per_rank_companions_gib"])
        self.assertIsNone(custom["busiest_rank"])
        self.assertIsNone(custom["busiest_rank_weight_headroom_gib"])
        self.assertIsNone(custom["headroom_per_rank_gib"])
        self.assertTrue(any("DSpark companion layout is unvalidated" in w for w in custom["warnings"]))

    def test_info_real_dsv41_checkpoint_if_present(self):
        real = Path("/mnt/fast-ai/llm-models/DeepSeek-V4.1-Flash-1017-GGUF/UD-IQ2_XXS/"
                    "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf")
        if not real.is_file():
            self.skipTest("DeepSeek-V4.1-Flash GGUF not present on local NVMe")
        entry = catalog.resolve_model(str(real))
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[]):
            info = planner.estimate_model_info(entry, planner.LaunchOptions(use_vision="auto"))
        expected_target = [25.882, 25.419, 25.539, 25.731, 25.548, 25.941]
        for got, exp in zip(info["per_rank_weights_gib"], expected_target):
            self.assertAlmostEqual(got, exp, delta=0.002)
        self.assertAlmostEqual(info["per_rank_companions_gib"][5], 1.828, delta=0.002)
        self.assertEqual(info["busiest_rank"], 5)
        self.assertTrue(any("Excluded NVMe Engram shard" in w for w in info["warnings"]))

    def test_cli_spec_flag(self):
        args = main.build_parser().parse_args(["plan", str(self.tree["main"]), "--spec", "3", "--quality", "balanced"])
        opts = main._opts_from_args(args)
        self.assertEqual((opts.spec, opts.quality), (3, "balanced"))
        self.assertIsNone(main._opts_from_args(main.build_parser().parse_args(["plan", "m"])).spec)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main.build_parser().parse_args(["plan", "m", "--spec", "16"])
        self.assertEqual(main.build_parser().parse_args(["plan", "muse15", "--spec", "15"]).spec, 15)
        # Wave FV: --spec without a model on serve is rejected; switch/load/serve forward spec to b70d.
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(main, "_http_json") as http:
            self.assertEqual(main.main(["serve", "--spec", "3"]), 1)
        self.assertIn("--spec requires an initial model for serve", err.getvalue())
        http.assert_not_called()
        for argv, exp_spec in ((["switch", "m", "--spec", "0"], 0), (["load", "m", "--spec", "5"], 5)):
            with self.subTest(argv=argv), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    mock.patch.object(main, "_http_json", return_value={"active": {"model": "m", "backend": "b70-universal", "topology": "1x", "fidelity_badge": "BALANCED"}}) as http:
                self.assertEqual(main.main(argv), 0)
            self.assertEqual(http.call_args.kwargs["payload"]["spec"], exp_spec)
        with mock.patch.object(main, "_ensure_model_present", return_value=catalog.resolve_model(str(self.tree["main"]))), \
                mock.patch.object(main, "run_daemon", return_value=0) as rd:
            self.assertEqual(main.main(["serve", str(self.tree["main"]), "--spec", "5"]), 0)
        self.assertEqual(rd.call_args.kwargs["initial_load"]["spec"], 5)


class TestLfm2VlVision(unittest.TestCase):
    """Wave-16P Track B: LFM2-VL native --vision (Lfm3Graph + clip.projector_type lfm2)."""

    def test_lfm_archs_are_native_vision(self):
        from b70_cli import planner as _planner
        for arch in ("lfm2", "lfm2moe", "lfm3"):
            self.assertIn(arch, _planner.NATIVE_VISION_UNIVERSAL_ARCHS)

    def test_catalog_entry(self):
        from b70_cli import catalog as _catalog
        by_id = {e.id: e for e in _catalog.built_in_catalog()}
        entry = by_id["lfm2-vl-1.6b"]
        self.assertEqual(entry.engine, "b70-universal")
        self.assertEqual(entry.architecture, "lfm2")
        self.assertEqual(entry.min_b70_cards, 1)
        files = {f.role: f.filename for f in entry.files}
        self.assertEqual(files["main"], "LFM2-VL-1.6B-Q8_0.gguf")
        self.assertEqual(files["vision"], "mmproj-LFM2-VL-1.6B-F16.gguf")


_QWEN4_FT = "DBlaze-FT-Qwen4-35B-A3B"
_QWEN4_V4 = "DBlaze-V4-Qwen4-35B-A3B"
_QWEN4_RA = "Qwen4-35B-A3B-Dflash2"


def _qwen4_drafter(path: Path) -> Path:
    path.mkdir(parents=True)
    cfg = json.dumps({
        "architectures": ["DFlash2DraftModel"],
        "block_size": 8,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 248320,
        "sliding_window": 2048,
        "dflash_config": {
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 248077,
            "selector_rank": 256,
            "selector_top_k": 16,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
        },
    })
    (path / "config.json").write_text(cfg, encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")
    return path


class TestQwen4DFlashSelection(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.models = root / "models"
        self.global_root = root / "other"
        self.xe = self.models / "Qwen4-35B-A3B-XeBit4"
        self.xe.mkdir(parents=True)
        (self.xe / "config.json").write_text(json.dumps({"model_type": "qwen4exp"}))
        (self.xe / "model.safetensors").write_bytes(b"weights")
        self.gguf = _make_synthetic_gguf(self.models / "target.gguf", "qwen4exp", "Qwen4")
        (root / "serve").mkdir()
        (root / "serve/universal_server.py").write_text('ap.add_argument("--dflash")')
        stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": str(root)}))
        stack.enter_context(mock.patch.object(planner, "get_model_search_dirs", return_value=[self.global_root]))
        stack.enter_context(mock.patch.object(planner, "_universal_bundle", return_value=root))
        stack.enter_context(mock.patch.object(planner, "detect_intel_gpus", return_value=[]))
        stack.enter_context(mock.patch.object(planner, "build_sycl_env", return_value={}))

    def assert_drafter(self, entry, expected, selection=None):
        if selection is None:
            path = str(expected) if expected else None
            self.assertEqual(entry.drafter_path, path)
            self.assertEqual(planner._info_drafter(entry, entry.engine, {})["path"], path)
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(dflash=selection), free_cards=[0])
        if expected is None:
            self.assertNotIn("--dflash", plan.command)
        else:
            self.assertEqual(plan.command.count("--dflash"), 1)
            self.assertEqual(plan.command[plan.command.index("--dflash") + 1], str(expected))
            for label in (plan.topology_label, plan.fidelity_badge):
                self.assertIn(f"dflash2={expected.name}", label)

    def test_auto_by_target_and_installed_drafters(self):
        _qwen4_drafter(self.models / _QWEN4_V4)
        for install, xe, gguf in ((None, None, None), (_QWEN4_RA, _QWEN4_RA, _QWEN4_RA),
                                  (_QWEN4_FT, _QWEN4_FT, _QWEN4_RA)):
            if install:
                _qwen4_drafter(self.models / install)
            for target, expected in ((self.xe, xe), (self.gguf, gguf)):
                with self.subTest(install=install, target=target):
                    self.assert_drafter(catalog.resolve_model(str(target)), self.models / expected if expected else None)

    def test_named_drafters_global_then_sibling_and_direct_paths(self):
        for root in (self.global_root / "nested", self.models):
            ft = _qwen4_drafter(root / _QWEN4_FT)
            v4 = _qwen4_drafter(root / _QWEN4_V4)
            ra = _qwen4_drafter(root / _QWEN4_RA)
            entry = catalog.resolve_model(str(self.gguf))
            for key, expected in (("dblaze-v4", v4), ("dblaze_v4", v4), ("dblaze", ft), ("radixark", ra),
                                  (str(v4), v4), (os.path.relpath(v4), v4)):
                with self.subTest(root=root, key=key):
                    self.assert_drafter(entry, expected, key)

    def test_named_drafters_never_fall_back(self):
        for missing, keys in ((_QWEN4_V4, ("dblaze-v4", "dblaze_v4")), (_QWEN4_FT, ("dblaze",)),
                              (_QWEN4_RA, ("radixark",))):
            root = self.models / ("without-" + missing)
            for name in (_QWEN4_FT, _QWEN4_RA, _QWEN4_V4):
                if name != missing:
                    _qwen4_drafter(root / name)
            target = _make_synthetic_gguf(root / "target.gguf", "qwen4exp", "Qwen4")
            with mock.patch.object(planner, "get_model_search_dirs", return_value=[root]):
                for key in keys:
                    for model in (target, self.xe):
                        with self.subTest(key=key, model=model), self.assertRaises(FileNotFoundError):
                            planner.normalize_dflash_dir(key, model)

    def test_v4_name_survives_resolution_error(self):
        with mock.patch.object(Path, "resolve", side_effect=OSError("unreadable link")):
            self.assertTrue(catalog.is_qwen4_dblaze_v4_dir(_QWEN4_V4))
            self.assertFalse(catalog.is_qwen4_dblaze_v4_dir(_QWEN4_FT))

    def test_alias_and_resolved_names_both_control_selection(self):
        for alias, destination in ((_QWEN4_FT, "Qwen4-B-Line-DBlaze-V4"), ("DBlaze_V4-link", "Qwen4-DFlash2"),
                                   ("neutral", "Qwen4-B_Line_DBlaze_V4")):
            with self.subTest(alias=alias):
                real = _qwen4_drafter(self.models.parent / destination)
                link = self.models / alias
                link.symlink_to(real, target_is_directory=True)
                self.assertTrue(catalog.is_qwen4_dblaze_v4_dir(link))
                self.assertEqual(catalog.find_qwen4_dflash_dirs(self.xe, resolve_paths=False), [])
                self.assert_drafter(catalog.resolve_model(str(self.gguf)), None)
                self.assertEqual(planner.normalize_dflash_dir("dblaze-v4", self.xe), str(real))
                for key in ("dblaze", "radixark"):
                    with self.assertRaises(FileNotFoundError):
                        planner.normalize_dflash_dir(key, self.xe)
                link.unlink()

    def test_resolved_qwen38_and_dblaze_names(self):
        wrong = _qwen4_drafter(self.models.parent / "Qwen3.8-DFlash2")
        (self.models / _QWEN4_V4).symlink_to(wrong, target_is_directory=True)
        with self.assertRaises(FileNotFoundError):
            planner.normalize_dflash_dir("dblaze-v4", self.xe)
        ft = _qwen4_drafter(self.models.parent / _QWEN4_FT)
        (self.models / _QWEN4_RA).symlink_to(ft, target_is_directory=True)
        self.assertEqual(planner.normalize_dflash_dir("dblaze", self.xe), str(ft))
        with self.assertRaises(FileNotFoundError):
            planner.normalize_dflash_dir("radixark", self.xe)

    def test_prefilled_v4_path_still_requires_opt_in(self):
        v4 = _qwen4_drafter(self.models / _QWEN4_V4)
        entry = catalog.resolve_model(str(self.xe))
        entry.drafter_path = str(v4)
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=[0])
        self.assertNotIn("--dflash", plan.command)
        self.assertIsNone(planner._info_drafter(entry, entry.engine, {})["path"])
        self.assert_drafter(entry, v4, "dblaze-v4")


class TestArcaneV21Catalog(unittest.TestCase):
    """Wave-38: v2.6 runtime release pin, muse-glimmer capability gate, and DeepSeek-V4.1-Flash-1214 entries."""

    def test_dblaze_v4_optin_does_not_steal_default(self):
        self.assertEqual(catalog.qwen4_dflash_key("dblaze-v4"), "dblaze-v4")
        self.assertEqual(catalog.qwen4_dflash_key("dblaze_v4"), "dblaze-v4")
        spec = catalog.QWEN4_DFLASH2_DRAFTERS["dblaze-v4"]
        self.assertEqual(spec["hf_repo"], "nxtlvltech/Qwen4-35B-A3B-B-Line-DBlaze-V4")
        self.assertEqual(spec["revision"], "99772ed0c7b45cf7c1a4cced3c1a8891c884301b")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            target = root / "Qwen4-35B-A3B-XeBit4"
            target.mkdir()
            for name in (_QWEN4_V4, _QWEN4_FT, _QWEN4_RA):
                _qwen4_drafter(root / name)
            ft, v4, ra = (str(root / name) for name in (_QWEN4_FT, _QWEN4_V4, _QWEN4_RA))
            self.assertEqual(catalog.find_qwen4_dflash_dirs(target, resolve_paths=False), [ft, ra])
            self.assertEqual(catalog.find_qwen4_dflash_dirs(target, resolve_paths=False, include_optin_v4=True),
                             [ft, v4, ra])
            self.assertEqual(catalog.find_qwen4_dflash_dirs(target, prefer_dblaze=False, resolve_paths=False),
                             [ra, ft])

    def test_dblaze_v4_managed_pull_pins_and_enforces_sha256_digests(self):
        import hashlib
        from b70_cli import downloader

        expected_digests = {
            "config.json": "732f6d6f74fe7f54111ba252cff614e247fb1ce1728944e28e5f0129578337ba",
            "model.safetensors": "9cc406cf084482652d47f2f8a0792ca88e41f44a1c88fd7e1af98bbd2965240c",
        }
        entry = next(e for e in catalog.built_in_catalog() if e.id == "qwen4-35b-a3b")

        v4_specs = {
            s.filename: s
            for s in downloader.selected_model_files(entry, include_drafter=True, dflash="dblaze-v4")
            if s.role == "dflash"
        }
        self.assertEqual({k: v.sha256 for k, v in v4_specs.items()}, expected_digests)

        # Legacy FT and RadixArk drafters keep empty digests (existing behavior preserved).
        for legacy_key in ("dblaze", "radixark"):
            legacy_specs = [
                s for s in downloader.selected_model_files(entry, include_drafter=True, dflash=legacy_key)
                if s.role == "dflash"
            ]
            self.assertTrue(legacy_specs)
            self.assertTrue(all(s.sha256 == "" for s in legacy_specs), legacy_key)

        # Mocked cache reuse, wrong/same-size/empty cache replacement, and final mismatch cleanup.
        good_bytes = b'{"dblaze_v4":"qualified"}'
        good_sha = hashlib.sha256(good_bytes).hexdigest()
        bad_same_size = b'X' * len(good_bytes)
        self.assertEqual(len(bad_same_size), len(good_bytes))

        class _FakeResp:
            def __init__(self, payload: bytes):
                self._buf = io.BytesIO(payload)
                self.status = 200
                self.headers = {"Content-Length": str(len(payload))}

            def read(self, n: int = -1) -> bytes:
                return self._buf.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "config.json"
            part = dest.with_name(dest.name + ".part")

            # 1) Correct cached file is reused without any HTTP request.
            dest.write_bytes(good_bytes)
            with mock.patch.object(downloader.urllib.request, "urlopen", side_effect=AssertionError("unexpected fetch")):
                out = downloader.download_file("https://example.invalid/config.json", dest, expected_sha256=good_sha)
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), good_bytes)

            # 2) Same-size wrong bytes and empty cached file are both replaced by verified download.
            for label, corrupt in (("same_size", bad_same_size), ("empty", b"")):
                with self.subTest(cache=label):
                    dest.write_bytes(corrupt)
                    with mock.patch.object(downloader.urllib.request, "urlopen", return_value=_FakeResp(good_bytes)) as uo:
                        downloader.download_file("https://example.invalid/config.json", dest, expected_sha256=good_sha)
                    self.assertEqual(uo.call_count, 1)
                    self.assertEqual(dest.read_bytes(), good_bytes)
                    self.assertFalse(part.exists())

            # 3) Final download mismatch raises ValueError, cleans up .part, and does not overwrite/accept bad bytes.
            dest.write_bytes(bad_same_size)
            with mock.patch.object(downloader.urllib.request, "urlopen", return_value=_FakeResp(b"corrupt-remote")):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    downloader.download_file("https://example.invalid/config.json", dest, expected_sha256=good_sha)
            self.assertFalse(part.exists())
            self.assertEqual(dest.read_bytes(), bad_same_size)

    def test_v21_release_and_dsv41_1214_entries(self):
        self.assertEqual(catalog.B70_RUNTIME_RELEASE["tag"], "arcane-v2.11-universal")
        self.assertEqual(
            catalog.B70_RUNTIME_RELEASE["asset_sha256"],
            "7a09d6b5e88dbb10cfc49fed444bd4627202cfabdecadf26ee904a25e4e2f3b7",
        )
        self.assertEqual(catalog.B70_RUNTIME_RELEASE["asset_bytes"], 90333151)
        v211_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.11-universal", "7a09d6b5e88dbb10cfc49fed444bd4627202cfabdecadf26ee904a25e4e2f3b7")
        ]
        self.assertIn("muse-glimmer", v211_caps)
        self.assertIn("deepseek41", v211_caps)
        v210_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.10-universal", "d1c71ad0a0db77ddd4aa9979aa44559125b522e95beafb6ef2eeef2ba42e87c8")
        ]
        self.assertIn("muse-glimmer", v210_caps)
        self.assertIn("deepseek41", v210_caps)
        v29_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.9-universal", "f35dd83ce9a90460a37bf7cb74609cf2d85235ebe665b84887813f8e5e37bf8c")
        ]
        self.assertIn("muse-glimmer", v29_caps)
        self.assertIn("deepseek41", v29_caps)
        v28_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.8-universal", "fd3a4b03725afc93faa82e54b19001721b07e77a2837d71ac174d6601c01b244")
        ]
        self.assertIn("muse-glimmer", v28_caps)
        self.assertIn("deepseek41", v28_caps)
        v271_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.7.1-universal", "ceeb821949b75300dcfeba565f060bf3a6ff2848965b6907bde7592c37c567bd")
        ]
        self.assertIn("muse-glimmer", v271_caps)
        self.assertIn("deepseek41", v271_caps)
        v27_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.7-universal", "c22044aeffe77c3d5530e26be6dd6cc9207c154cfde37a0f0f48f2b40ebe56e5")
        ]
        self.assertIn("muse-glimmer", v27_caps)
        self.assertIn("deepseek41", v27_caps)
        v26_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.6-universal", "832bcbda7534aeea77d2e48688bd3759a70ae9b2e4a0a63792da591b5a972723")
        ]
        self.assertIn("muse-glimmer", v26_caps)
        self.assertIn("deepseek41", v26_caps)
        v25_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.5-universal", "2b49a33c7145a021a89a16f7620e238e44fecc9b9a3ed6c65630cf4ddcc33c63")
        ]
        self.assertIn("muse-glimmer", v25_caps)
        self.assertIn("deepseek41", v25_caps)
        v24_caps = catalog.ARCANE_ARCHIVE_CAPS[
            ("arcane-v2.4-universal", "094e33995b318fa0f93e1020c7d6359d0f937bd92ef55a25c486a174d372d251")
        ]
        self.assertIn("muse-glimmer", v24_caps)
        self.assertIn("deepseek41", v24_caps)
        by_id = {e.id: e for e in catalog.built_in_catalog()}

        unsloth = by_id["deepseek-v4.1-flash-1214"]
        self.assertEqual((unsloth.architecture, unsloth.engine, unsloth.tier, unsloth.min_b70_cards),
                         ("deepseek41", "b70-universal", 1, 1))
        self.assertEqual(unsloth.hf_repo, "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
        self.assertEqual(unsloth.size_bytes, 368061486509)
        self.assertNotIn("vision", {f.role for f in unsloth.files})
        self.assertEqual(sum(1 for f in unsloth.files if f.role in ("main", "shard")), 5)
        self.assertEqual([f.filename for f in unsloth.files if f.role == "engram"],
                         ["DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"])
        self.assertEqual([f.filename for f in unsloth.files if f.role == "drafter"],
                         ["dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"])

        gsq = by_id["deepseek-v4.1-flash-1214-gsq"]
        self.assertEqual((gsq.architecture, gsq.engine, gsq.tier, gsq.min_b70_cards),
                         ("deepseek41", "b70-universal", 1, 1))
        self.assertEqual(gsq.hf_repo, "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF")
        self.assertNotIn("vision", {f.role for f in gsq.files})
        self.assertEqual(sum(1 for f in gsq.files if f.role in ("main", "shard", "engram")), 7)
        self.assertEqual([f.filename for f in gsq.files if f.role == "engram"],
                         ["DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf"])
        self.assertEqual([f.filename for f in gsq.files if f.role == "drafter"],
                         ["DeepSeek-V4.1-Flash-1214-DSpark.gguf"])

        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[]):
            for query in ("deepseek-v4.1-flash-1214", "deepseek41-1214", "dsv41-1214",
                          "deepseek-v4.1-flash-1214-unsloth", "dsv41-1214-ud-iq2xxs"):
                self.assertEqual(catalog.resolve_model(query).id, "deepseek-v4.1-flash-1214")
            for query in ("deepseek-v4.1-flash-1214-gsq", "deepseek41-1214-gsq", "dsv41-1214-gsq"):
                self.assertEqual(catalog.resolve_model(query).id, "deepseek-v4.1-flash-1214-gsq")

    def test_1214_q3_hashes_include_separate_engram_and_draft(self):
        entry = next(e for e in catalog.built_in_catalog() if "dsv41-1214-q3kxl" in e.aliases)
        self.assertEqual([f.role for f in entry.files], ["main"] + ["shard"] * 6 + ["engram", "drafter"])
        self.assertEqual(len({f.sha256 for f in entry.files}), 9)
        for i, spec in enumerate(entry.files, 1):
            self.assertRegex(spec.sha256, r"^[0-9a-f]{64}$")
            if i <= 8:
                self.assertTrue(spec.filename.endswith(f"-{i:05d}-of-00008.gguf"))
        self.assertTrue(entry.files[0].sha256.startswith("2592bc1df9"))
        self.assertTrue(entry.files[7].sha256.startswith("49f4e08b1e"))


class TestWave21QUnslothDsv41(unittest.TestCase):
    """Wave-21Q: Unsloth UD-IQ2_XXS (shards 1..5 + engram-MXFP8.gguf_file sidecar) discovery, info, and --ple plan."""


    def test_selected_download_size_and_list_for_uninstalled_1214(self):
        entry = next(e for e in catalog.built_in_catalog() if e.id == "deepseek-v4.1-flash-1214")
        with mock.patch.object(main, "discover_models", return_value=[entry]), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main.main(["list"]), 0)
        self.assertIn("[default model files: 350.2 GiB]", out.getvalue())
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[]), \
             mock.patch.object(main, "pull_model") as pull, \
             mock.patch.object(sys.stdin, "isatty", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, r"350\.2 GiB selected model files"):
                main._ensure_model_present(entry.id)
            with self.assertRaisesRegex(FileNotFoundError, r"342\.8 GiB selected model files"):
                main._ensure_model_present(entry.id, opts=planner.LaunchOptions(use_drafter=False))
            ple = self._make_valid_ple_gguf(self.root / "existing-ple.gguf_file")
            with self.assertRaisesRegex(FileNotFoundError, r"161\.4 GiB selected model files"):
                main._ensure_model_present(entry.id, opts=planner.LaunchOptions(ple=str(ple)))
            pull.assert_not_called()

    def test_run_spec_zero_skips_only_the_unused_1214_drafter(self):
        model = "deepseek-v4.1-flash-1214"
        entry = next(e for e in catalog.built_in_catalog() if e.id == model)
        for name, flags, should_pull_drafter in (
            ("run-zero", ["run", model, "--port", "18123", "--yes", "--spec", "0"], False),
            ("run-default", ["run", model, "--port", "18123", "--yes"], True),
            ("run-positive", ["run", model, "--port", "18123", "--yes", "--spec", "3"], True),
            ("pull", ["pull", model, "--no-engine"], True),
        ):
            with self.subTest(name=name):
                destination = self.root / name
                destination.mkdir()
                observed = []

                def record(url, dest, *, expected_sha256, headers):
                    observed.append(dest.name)
                    dest.write_bytes(b"x")

                def offline_pull(entry, **kwargs):
                    kwargs.update(models_dir=destination, include_engine=False)
                    return downloader.pull_model(entry, **kwargs)

                with mock.patch.object(catalog, "get_model_search_dirs", return_value=[]), \
                     mock.patch.object(main, "pull_model", side_effect=offline_pull), \
                     mock.patch.object(downloader, "download_file", side_effect=record), \
                     mock.patch.object(main, "build_launch_plan", side_effect=RuntimeError("test stop before worker")) as plan, \
                     contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                    is_run = flags[0] == "run"
                    self.assertEqual(main.main(flags), 1 if is_run else 0, err.getvalue())
                    if is_run:
                        plan.assert_called_once()
                        self.assertIn("test stop before worker", err.getvalue())
                    else:
                        plan.assert_not_called()
                self.assertEqual(observed, [f.filename for f in entry.files
                                            if should_pull_drafter or f.role != "drafter"])

        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[]), \
             mock.patch.object(main, "pull_model") as pull, \
             mock.patch.object(sys.stdin, "isatty", return_value=False), \
             contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main.main(["run", model, "--spec", "0"]), 1)
            self.assertIn("342.8 GiB selected model files", err.getvalue())
            self.assertIn(f"Run 'b70 pull {model} --no-drafter' or pass --yes", err.getvalue())
            pull.assert_not_called()

    def test_noninteractive_spec_zero_pull_hint_replays_standalone_engram_selection(self):
        model = "deepseek-v4.1-flash-1214"
        ple = self._make_valid_ple_gguf(self.root / "your Engram.gguf_file").resolve()
        with (mock.patch.object(catalog, "get_model_search_dirs", return_value=[]),
              mock.patch.object(main, "pull_model") as pull,
              mock.patch.object(sys, "stdin", io.StringIO()),
              contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(main.main(["run", model, "--spec", "0", "--ple", str(ple)]), 1)
            pull.assert_not_called()
            self.assertIn("154.0 GiB selected model files before cache reuse", err.getvalue())
            command = err.getvalue().split("Run ", 1)[1].split(" or pass --yes", 1)[0]
            self.assertEqual(command, f"b70 pull {model} --no-drafter --ple {shlex.quote(str(ple))}")
            self.assertEqual(main.main(shlex.split(command)[1:]), 0, err.getvalue())
        pull.assert_called_once()
        entry = pull.call_args.args[0]
        kwargs = pull.call_args.kwargs
        self.assertEqual(kwargs["ple_override"], str(ple))
        files = list(downloader.selected_model_files(
            entry, include_drafter=kwargs["include_drafter"], include_vision=kwargs["include_vision"],
            ple_override=kwargs["ple_override"],
        ))
        self.assertEqual(files, [f for f in entry.files if f.role in ("main", "shard")])
        self.assertEqual((len(files), sum(f.bytes_size for f in files)), (5, 165_303_453_917))

    def test_noninteractive_pull_hint_vision_and_embedded_mtp(self):
        with (mock.patch.object(catalog, "get_model_search_dirs", return_value=[]),
              mock.patch.object(sys, "stdin", io.StringIO())):
            with self.assertRaisesRegex(FileNotFoundError, "b70 pull lfm2-vl-1.6b --vision"):
                main._ensure_model_present("lfm2-vl-1.6b", opts=planner.LaunchOptions(use_vision=True))
            with self.assertRaisesRegex(FileNotFoundError, "original command with --yes") as err:
                main._ensure_model_present("qwen4-35b-a3b", opts=planner.LaunchOptions(mtp=2))
            self.assertNotIn("b70 pull", str(err.exception))
            for opts in (planner.LaunchOptions(mtp=0), planner.LaunchOptions(mtp=2, draft="draft.gguf")):
                with self.assertRaisesRegex(FileNotFoundError, "b70 pull qwen4-35b-a3b"):
                    main._ensure_model_present("qwen4-35b-a3b", opts=opts)

    def test_managed_1214_pull_pins_seven_exact_objects(self):
        entry = next(e for e in catalog.built_in_catalog() if e.id == "deepseek-v4.1-flash-1214")
        rev = "d84dcdef7b153330554f89c54070152486b12b8f"
        self.assertEqual(len(entry.files), 7)
        self.assertEqual(sum(f.bytes_size for f in entry.files), 376038401421)
        self.assertEqual({f.revision for f in entry.files}, {rev})
        observed = []

        def record(url, dest, *, expected_sha256, headers):
            observed.append((url, dest.name, expected_sha256))
            dest.write_bytes(b"x")

        with mock.patch.object(downloader, "download_file", side_effect=record), contextlib.redirect_stderr(io.StringIO()):
            downloader.pull_model(entry, models_dir=self.root, include_engine=False)
        self.assertEqual(observed, [(downloader.hf_download_url(f), f.filename, f.sha256) for f in entry.files])
        self.assertTrue(all(f"/resolve/{rev}/" in url and len(digest) == 64 for url, _, digest in observed))

    def test_unknown_or_optional_file_sizes_are_not_assumed_downloaded(self):
        unit = 1024**3
        spec = catalog.ModelFileSpec
        entry = catalog.ModelEntry("fixture", "fixture", 1, "b70-universal", "deepseek41", files=[
            spec("model", "fixture/model", bytes_size=unit),
            spec("draft", "fixture/model", role="drafter", bytes_size=unit),
            spec("fallback", "fixture/model", role="drafter_alt", bytes_size=10 * unit),
            spec("local-only", "", bytes_size=10 * unit),
            spec("vision", "fixture/model", role="vision"),
        ])
        self.assertEqual(main._model_download_size(entry), "2.0 GiB")
        self.assertEqual(main._model_download_size(entry, include_drafter=False), "1.0 GiB")
        self.assertEqual(main._model_download_size(entry, include_vision=True), "unknown size")

    SIX = [0, 1, 2, 3, 4, 5]

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.eng = self.root / "arcane"
        for sub in ("bin", "serve", "scripts"):
            (self.eng / sub).mkdir(parents=True)
        hardware.executable(self.eng / "bin" / "b70_engine").write_bytes(_DSV41_ENGINE)
        (self.eng / "bin" / "tokhelper").write_bytes(b"")
        (self.eng / "scripts" / "on-card.sh").write_text("", encoding="utf-8")
        (self.eng / "serve" / "universal_server.py").write_text(
            _DSV41_STUB_SERVER + "ap.add_argument('--ple')\n", encoding="utf-8"
        )
        p = mock.patch.object(planner, "find_installed_universal_engine", return_value=self.eng)
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def _make_valid_ple_gguf(
        path: Path, *, dim0: int = 256, rows: int = 4, ggml_type: int = 43,
        tensor_name: str = "per_layer_token_embd.weight", truncate_bytes: int = 0,
    ) -> Path:
        def pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        buf = bytearray()
        buf.extend(b"GGUF" + struct.pack("<IQQ", 3, 1, 0))
        buf.extend(pack_str(tensor_name))
        buf.extend(struct.pack("<IQQIQ", 2, dim0, rows, ggml_type, 0))
        while len(buf) % 32 != 0:
            buf.append(0)
        elems, block = planner._GGML_BLOCKS[ggml_type] if ggml_type in planner._GGML_BLOCKS else (32, 33)
        nbytes = (dim0 // elems * block) * rows
        raw = bytes(buf) + (b"\x00" * nbytes)
        if truncate_bytes > 0:
            raw = raw[:-truncate_bytes] if truncate_bytes < len(raw) else raw[:16]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return path

    @classmethod
    def _make_unsloth_1214(cls, base: Path, *, nested: bool = True, with_ple: bool = True, match_manifest_sizes: bool = False) -> dict[str, Path]:
        repo = base / ("unsloth-DeepSeek-V4.1-Flash-1214-GGUF" if nested else "unsloth--DeepSeek-V4.1-Flash-1214-GGUF")
        quant = (repo / "UD-IQ2_XXS") if nested else repo
        engram_dir = (repo / "engram") if nested else repo
        quant.mkdir(parents=True, exist_ok=True)
        engram_dir.mkdir(parents=True, exist_ok=True)
        shards = []
        main = _make_synthetic_gguf(quant / "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
                                    "deepseek41", "DeepSeek-V4.1-Flash-1214", ctx_len=1048576, file_type=7, expert_count=384)
        shards.append(main)
        for i in range(2, 6):
            sp = _make_tensor_gguf(quant / f"DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-{i:05d}-of-00006.gguf",
                                   [f"blk.{i}.ffn_down_exps.weight"])
            shards.append(sp)
        ple = None
        if with_ple:
            ple = cls._make_valid_ple_gguf(engram_dir / "DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file")
        dspark = _make_synthetic_gguf(repo / "DeepSeek-V4.1-Flash-1214-DSpark.gguf", "dflash",
                                      "DeepSeek V4.1 Flash 1214", expert_count=128)
        if match_manifest_sizes:
            by_id = {e.id: e for e in catalog.built_in_catalog()}["deepseek-v4.1-flash-1214"]
            size_map = {s.filename: s.bytes_size for s in by_id.files}
            for sp in shards:
                sz = size_map[sp.name]
                if sp.stat().st_size < sz:
                    os.truncate(sp, sz)
            if ple is not None:
                os.truncate(ple, size_map[ple.name])
        return {"repo": repo, "main": main, "shards": shards, "ple": ple, "dspark": dspark}

    def test_auxiliary_gguf_recognizes_engram_sidecars(self):
        self.assertTrue(gguf.is_auxiliary_gguf("DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"))
        self.assertTrue(gguf.is_auxiliary_gguf("DeepSeek-V4.1-Flash-1214-engram.gguf"))
        self.assertFalse(gguf.is_auxiliary_gguf("DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"))

    def test_nested_and_flat_discovery_with_engram_sidecar(self):
        for nested in (True, False):
            tree = self._make_unsloth_1214(self.root / f"m_{nested}", nested=nested, with_ple=True)
            entry = catalog.resolve_model(str(tree["main"]))
            self.assertEqual(entry.ple_path, str(tree["ple"]))
            self.assertEqual(entry.drafter_path, str(tree["dspark"]))
            self.assertGreater(entry.size_bytes, tree["ple"].stat().st_size)
            self.assertEqual(catalog.entry_to_dict(entry)["ple_path"], str(tree["ple"]))

    def test_discovery_skips_nearer_engram_without_gguf_header(self):
        zero_tensor_stub = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
        for payload in (b"", b"GGUF", b"not a GGUF model or tensor table", zero_tensor_stub):
            with self.subTest(payload=payload):
                tree = self._make_unsloth_1214(
                    self.root / f"model_{len(payload)}", nested=True, with_ple=True,
                )
                nearer = tree["main"].with_name(tree["ple"].name)
                nearer.write_bytes(payload)
                entry = catalog.resolve_model(str(tree["main"]))
                self.assertEqual(entry.ple_path, str(tree["ple"]))
                plan = planner.build_launch_plan(entry, planner.LaunchOptions(quality="balanced"),
                                                 free_cards=self.SIX)
                self.assertEqual(plan.command[plan.command.index("--ple") + 1], str(tree["ple"]))

                # No fallback: the bad file isn't implicitly selected.
                tree["ple"].unlink()
                self.assertIsNone(catalog.find_dsv41_engram_ple(tree["main"]))

    def test_discovery_still_prefers_nearer_usable_engram(self):
        tree = self._make_unsloth_1214(self.root / "model_valid", nested=True, with_ple=True)
        nearer = self._make_valid_ple_gguf(tree["main"].with_name(tree["ple"].name))
        self.assertEqual(catalog.resolve_model(str(tree["main"])).ple_path, str(nearer))

    def test_complete_shard_set_nested_and_flat(self):
        by_id = {e.id: e for e in catalog.built_in_catalog()}["deepseek-v4.1-flash-1214"]
        shards = [s for s in by_id.files if s.role in ("main", "shard", "engram")]
        t_nested = self._make_unsloth_1214(self.root / "cs_nested", nested=True, with_ple=True, match_manifest_sizes=True)
        self.assertTrue(catalog._complete_shard_set(t_nested["main"], shards))
        t_nested["ple"].unlink()
        self.assertFalse(catalog._complete_shard_set(t_nested["main"], shards))
        t_flat = self._make_unsloth_1214(self.root / "cs_flat", nested=False, with_ple=True, match_manifest_sizes=True)
        self.assertTrue(catalog._complete_shard_set(t_flat["main"], shards))

    def test_plan_forwards_discovered_and_explicit_ple(self):
        tree = self._make_unsloth_1214(self.root / "plan_ok", nested=True, with_ple=True)
        entry = catalog.resolve_model(str(tree["main"]))
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(quality="balanced"), free_cards=self.SIX)
        idx = plan.command.index("--ple")
        self.assertEqual(plan.command[idx + 1], str(tree["ple"]))
        self.assertIn(tree["ple"].name, plan.topology_label)

        notes: list[str] = []
        w = planner._weight_bytes(entry, notes)
        self.assertGreater(w, 0)
        self.assertTrue(any("Excluded NVMe Engram sidecar" in n for n in notes))

        alt_ple = self.root / "folder with spaces" / "custom engram.gguf_file"
        self._make_valid_ple_gguf(alt_ple)
        plan2 = planner.build_launch_plan(entry, planner.LaunchOptions(ple=str(alt_ple)), free_cards=self.SIX)
        self.assertEqual(plan2.command[plan2.command.index("--ple") + 1], str(alt_ple))

    def test_1214_lossless_streaming_skips_auto_dspark_in_plan_and_info(self):
        tree = self._make_unsloth_1214(self.root / "stream")
        entry = catalog.resolve_model(str(tree["main"]))
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[]):
            for options in ({"gpus": 1}, {"gpus": 2}, {"cards": self.SIX[:4]},
                            {"moe_host_gb": "2"}, {"embed_host": True}):
                with self.subTest(options=options):
                    opts = planner.LaunchOptions(**options)
                    plan = planner.build_launch_plan(entry, opts, free_cards=self.SIX)
                    self.assertNotIn("--draft", plan.command)
                    self.assertNotIn("--spec", plan.command)
                    self.assertIn("plain", plan.fidelity_badge)
                    self.assertIn("DSpark has changed output tokens", plan.quality_warning)
                    info = planner.estimate_model_info(entry, opts)
                    self.assertIsNone(info["drafter"]["path"])
                    self.assertEqual(info["companions_gib"], 0)
                    self.assertIn("DSpark has changed output tokens", " ".join(info["warnings"]))
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(main.main(["info", str(tree["main"]), "--cards", "0,1",
                                            "--mode", "lossless", "--json"]), 0)
            payload = json.loads(buf.getvalue())
            self.assertIn("streamed experts", payload["drafter"]["disabled_reason"])
            self.assertIn("--spec 0", payload["launch_command"])
            self.assertNotIn("--draft", payload["launch_command"])

    def test_1214_longctx_fp4_spec0_recipe_omits_draft_and_spec_even_with_local_dspark(self):
        """Issue #683: v2.6 reproducible 1M FP4 CLI recipe (--spec 0) must not attach discovered DSpark."""
        hardware.executable(self.eng / "bin" / "b70_engine").write_bytes(
            _DSV41_ENGINE + b"\0deepseek41 --kv fp4\0"
        )
        (self.eng / "serve" / "universal_server.py").write_text(
            _DSV41_STUB_SERVER + "ap.add_argument('--ple')\n# deepseek41 --kv fp4\n",
            encoding="utf-8",
        )
        tree = self._make_unsloth_1214(self.root / "longctx_spec0", nested=True, with_ple=True)
        entry = catalog.resolve_model(str(tree["main"]))
        self.assertEqual(entry.drafter_path, str(tree["dspark"]))
        opts = planner.LaunchOptions(
            cards=list(self.SIX),
            quality="balanced",
            kv="fp4",
            ctx=1048576,
            spec=0,
        )
        plan = planner.build_launch_plan(entry, opts, free_cards=self.SIX)
        self.assertNotIn("--draft", plan.command)
        self.assertNotIn("--spec", plan.command)
        self.assertEqual(plan.command[plan.command.index("--kv") + 1], "fp4")
        self.assertEqual(plan.command[plan.command.index("--ctx") + 1], "1048576")
        self.assertEqual(plan.command[plan.command.index("--mode") + 1], "balanced")

        # Also verify the CLI `b70 plan` entrypoint parses the exact documented flags identically.
        with mock.patch.object(main, "resolve_model", return_value=entry), \
             mock.patch.object(planner, "detect_intel_gpus", return_value=[]), \
             contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = main.main([
                "plan", "deepseek-v4.1-flash-1214",
                "--cards", "0,1,2,3,4,5",
                "--quality", "balanced",
                "--kv", "fp4",
                "--ctx", "1048576",
                "--spec", "0",
            ])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("--kv fp4", out)
        self.assertIn("--ctx 1048576", out)
        self.assertNotIn("--draft", out)
        self.assertNotIn("--spec", out)

    def test_1214_six_cards_distinguish_resident_iq2_and_streamed_q3_or_forced_offload(self):
        tree = self._make_unsloth_1214(self.root / "six")
        entry = catalog.resolve_model(str(tree["main"]))
        opts = planner.LaunchOptions()
        catalog_entries = catalog.built_in_catalog()
        iq2 = next(e for e in catalog_entries if "dsv41-1214" in e.aliases)
        q3 = next(e for e in catalog_entries if "dsv41-1214-q3kxl" in e.aliases)
        with mock.patch.dict(os.environ, B70_DSV41_TIER0_MAX_MIB="0"):
            with mock.patch.object(planner, "_weight_bytes", return_value=planner._weight_bytes(iq2, [])):
                plan = planner.build_launch_plan(entry, opts, free_cards=self.SIX)
                self.assertIn("DSpark k=5", plan.fidelity_badge)
                self.assertIsNone(plan.quality_warning)
            with mock.patch.object(planner, "_weight_bytes", return_value=planner._weight_bytes(q3, [])):
                plan = planner.build_launch_plan(entry, opts, free_cards=self.SIX)
                self.assertNotIn("--draft", plan.command)
            os.environ["B70_DSV41_TIER0_MAX_MIB"] = "1024"
            plan = planner.build_launch_plan(entry, opts, free_cards=self.SIX)
            self.assertNotIn("--draft", plan.command)

    def test_1214_streamed_dspark_requires_opt_in_and_warns_under_lossless(self):
        tree = self._make_unsloth_1214(self.root / "diagnostic")
        entry = catalog.resolve_model(str(tree["main"]))

        def plan(**kwargs):
            return planner.build_launch_plan(entry, planner.LaunchOptions(**kwargs), free_cards=self.SIX[:2])

        for opts in ({"spec": 3}, {"draft": str(tree["dspark"])}):
            with self.subTest(opts=opts):
                diag = plan(**opts)
                self.assertIn("--draft", diag.command)
                self.assertEqual(diag.command[diag.command.index("--spec") + 1], str(opts.get("spec", 5)))
                self.assertIn("EXPERIMENTAL", diag.fidelity_badge)
                self.assertNotIn("LOSSLESS", diag.fidelity_badge)
                self.assertIn("DSpark has changed output tokens", diag.quality_warning)
        for opts in ({"spec": 0}, {"use_drafter": False}, {"lookup": 2}):
            with self.subTest(opts=opts):
                safe = plan(**opts)
                self.assertNotIn("--draft", safe.command)
                self.assertNotIn("DSpark", safe.quality_warning)
        self.assertIn("--draft", plan(quality="balanced").command)

    def test_missing_shard6_without_ple_fails_closed(self):
        tree = self._make_unsloth_1214(self.root / "no_ple", nested=True, with_ple=False)
        entry = catalog.resolve_model(str(tree["main"]))
        self.assertIsNone(entry.ple_path)
        with self.assertRaisesRegex(FileNotFoundError, "missing DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf"):
            planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=self.SIX)

    def test_missing_backbone_shard_with_ple_fails_closed(self):
        tree = self._make_unsloth_1214(self.root / "no_shard2", nested=True, with_ple=True)
        entry = catalog.resolve_model(str(tree["main"]))
        tree["shards"][1].unlink()  # Delete shard 00002 backbone even though ple sidecar exists
        with self.assertRaisesRegex(FileNotFoundError, "missing DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf"):
            planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=self.SIX)

    def test_gsq_complete_shard_set_requires_shard3_not_shard7(self):
        by_id = {e.id: e for e in catalog.built_in_catalog()}["deepseek-v4.1-flash-1214-gsq"]
        shards = [s for s in by_id.files if s.role in ("main", "shard", "engram")]
        gsq_dir = self.root / "gsq"
        gsq_dir.mkdir()
        main = _make_synthetic_gguf(gsq_dir / shards[0].filename, "deepseek41", "GSQ")
        for s in shards[1:]:
            if s.role == "engram":
                continue  # omit shard 3
            p = _make_tensor_gguf(gsq_dir / s.filename, ["blk.1.ffn_down_exps.weight"])
            if s.bytes_size and s.bytes_size < 1024 * 1024 * 1024:
                os.truncate(p, s.bytes_size)
        # Even with matching-size dummy specs (role shard present, role engram shard 3 absent), must return False
        toy_specs = [catalog.ModelFileSpec(filename=s.filename, hf_repo=s.hf_repo, bytes_size=(gsq_dir / s.filename).stat().st_size if (gsq_dir / s.filename).is_file() else 123, role=s.role) for s in shards]
        self.assertFalse(catalog._complete_shard_set(main, toy_specs))

    def test_ple_validation_and_cli_info_serve_wiring(self):
        tree = self._make_unsloth_1214(self.root / "cli_wire", nested=True, with_ple=True)
        entry = catalog.resolve_model(str(tree["main"]))
        bad_llama = _make_synthetic_gguf(self.root / "llama.gguf", "llama", "Llama")
        bad_entry = catalog.resolve_model(str(bad_llama))
        with self.assertRaisesRegex(ValueError, "--ple requires qwen4exp or deepseek41"):
            planner.validate_ple(bad_entry, str(tree["ple"]))
        from b70_cli import main as b70_main
        with mock.patch("sys.stderr", new_callable=lambda: __import__("io").StringIO()) as err:
            self.assertEqual(b70_main.main(["serve", "--ple", str(tree["ple"])]), 1)
            self.assertIn("--ple requires an initial model for serve", err.getvalue())
        with mock.patch("b70_cli.main.resolve_model", return_value=entry), \
             mock.patch("b70_cli.main.estimate_model_info", return_value={
                 "cards": self.SIX, "rank_count": 6, "ctx": 32768,
                 "drafter": {"kind": "DSpark", "path": str(tree["dspark"])},
                 "warnings": [],
             }), \
             mock.patch("sys.stdout", new_callable=lambda: __import__("io").StringIO()) as buf:
            rc = b70_main.main(["info", "deepseek-v4.1-flash-1214", "--ple", str(tree["ple"]), "--json"])
            self.assertEqual(rc, 0)
            payload = __import__("json").loads(buf.getvalue())
            self.assertIn("--ple", payload["launch_command"])

    def test_issue_462_standalone_mxfp8_validation_paths_with_spaces_and_no_redownload(self):
        from b70_cli import downloader, main as b70_main
        tree = self._make_unsloth_1214(self.root / "space_462", nested=True, with_ple=False, match_manifest_sizes=True)
        spaced_ple = self.root / "My Engram Dir" / "standalone engram MXFP8.gguf_file"
        self._make_valid_ple_gguf(spaced_ple, dim0=256, rows=4, ggml_type=43)

        bad_trunc = self.root / "bad_trunc.gguf_file"
        self._make_valid_ple_gguf(bad_trunc, dim0=256, rows=4, ggml_type=43, truncate_bytes=64)
        bad_shape = self.root / "bad_shape.gguf_file"
        self._make_valid_ple_gguf(bad_shape, dim0=128, rows=4, ggml_type=43)
        bad_type = self.root / "bad_type.gguf_file"
        self._make_valid_ple_gguf(bad_type, dim0=256, rows=4, ggml_type=999)
        bad_name = self.root / "bad_name.gguf_file"
        self._make_valid_ple_gguf(bad_name, tensor_name="token_embd.weight")

        by_id = {e.id: e for e in catalog.built_in_catalog()}["deepseek-v4.1-flash-1214"]
        for bad in (bad_trunc, bad_shape, bad_type, bad_name):
            with self.subTest(bad=bad.name), self.assertRaisesRegex(ValueError, "Invalid --ple sidecar"):
                planner.validate_ple(by_id, str(bad))

        # Multi-type parity for validate_ple / _weight_bytes (IQ4_NL=20, Q4_K=12, BF16=30, MXFP8=43).
        for tid in (12, 20, 30, 43):
            ok_ple = self.root / f"ok_type_{tid}.gguf"
            self._make_valid_ple_gguf(ok_ple, dim0=256, rows=4, ggml_type=tid)
            self.assertEqual(planner.validate_ple(by_id, str(ok_ple)), str(ok_ple))

        q4_entry = next(e for e in catalog.built_in_catalog() if e.architecture == "qwen4exp")
        q4_ple = self.root / "q4_iq4nl.gguf"
        self._make_valid_ple_gguf(q4_ple, dim0=128, rows=4, ggml_type=20)
        self.assertEqual(planner.validate_ple(q4_entry, str(q4_ple)), str(q4_ple))

        empty_ple = self.root / "empty.gguf_file"
        empty_ple.write_bytes(b"")
        with self.assertRaisesRegex(FileNotFoundError, "not found or empty"):
            planner.validate_ple(by_id, str(empty_ple))
        bad_magic = self.root / "bad_magic.gguf_file"
        bad_magic.write_bytes(b"NOTGGUF!" * 4)
        with self.assertRaisesRegex(ValueError, "Invalid --ple sidecar"):
            planner.validate_ple(by_id, str(bad_magic))
        zero_rows = self.root / "zero_rows.gguf"
        self._make_valid_ple_gguf(zero_rows, dim0=128, rows=0, ggml_type=20)
        with self.assertRaisesRegex(ValueError, "Invalid --ple sidecar"):
            planner.validate_ple(q4_entry, str(zero_rows))

        bad_1d = self.root / "bad_1d.gguf"
        bad_1d.write_bytes(
            b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", 26)
            + b"per_layer_token_embd.weight" + struct.pack("<IQ", 1, 256)
            + struct.pack("<IQ", 30, 0) + b"\x00" * 544
        )
        with self.assertRaisesRegex(ValueError, "Invalid --ple sidecar"):
            planner.validate_ple(by_id, str(bad_1d))

        # With default search dirs containing shards 1..5 (no local engram file), passing --ple resolves local_path
        # cleanly without calling pull_model or downloading legacy shard 3 / engram, and plan/info succeed.
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.root / "space_462"]), \
             mock.patch.object(b70_main, "find_installed_universal_engine", return_value=self.eng), \
             mock.patch.object(b70_main, "pull_model") as mock_pull:
            opts = planner.LaunchOptions(ple=str(spaced_ple))
            found = b70_main._ensure_model_present("deepseek-v4.1-flash-1214", yes=False, opts=opts)
            self.assertEqual(found.local_path, str(tree["main"]))
            self.assertEqual(found.ple_path, str(spaced_ple))
            mock_pull.assert_not_called()

            with mock.patch("sys.stdout", new_callable=lambda: __import__("io").StringIO()) as out:
                rc = b70_main.main(["plan", "deepseek-v4.1-flash-1214", "--cards", "0,1,2,3,4,5", "--ple", str(spaced_ple)])
                self.assertEqual(rc, 0)
                self.assertIn(__import__("shlex").quote(str(spaced_ple)), out.getvalue())

            with mock.patch("b70_cli.main.estimate_model_info", return_value={
                     "cards": self.SIX, "rank_count": 6, "ctx": 32768,
                     "drafter": {"kind": "DSpark", "path": str(tree["dspark"])},
                     "warnings": [],
                 }), \
                 mock.patch("sys.stdout", new_callable=lambda: __import__("io").StringIO()) as out:
                rc = b70_main.main(["info", "deepseek-v4.1-flash-1214", "--ple", str(spaced_ple), "--json"])
                self.assertEqual(rc, 0)
                payload = __import__("json").loads(out.getvalue())
                self.assertEqual(payload["model"]["ple_path"], str(spaced_ple))
                self.assertIn(__import__("shlex").quote(str(spaced_ple)), payload["launch_command"])

        # Direct .gguf path resolution sets entry.ple_path when allow_standalone_ple is passed.
        direct = catalog.resolve_model(str(tree["main"]), allow_standalone_ple=str(spaced_ple))
        self.assertEqual(direct.ple_path, str(spaced_ple))

        # Missing backbone shard still fails _ensure_model_present even when --ple is valid.
        broken_dir = self.root / "broken_462"
        broken_tree = self._make_unsloth_1214(broken_dir, nested=True, with_ple=False, match_manifest_sizes=True)
        broken_tree["shards"][1].unlink()
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[broken_dir]), \
             mock.patch.object(b70_main, "pull_model", side_effect=AssertionError("unexpected pull")), \
             mock.patch("sys.stdin", __import__("io").StringIO("n\n")):
            with self.assertRaises(FileNotFoundError):
                b70_main._ensure_model_present(
                    "deepseek-v4.1-flash-1214", yes=False, opts=planner.LaunchOptions(ple=str(spaced_ple))
                )

        # Invalid --ple must fail before prompting/downloading when model is absent.
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.root / "empty_dir"]), \
             mock.patch.object(b70_main, "pull_model") as mock_pull:
            with self.assertRaisesRegex(ValueError, "Invalid --ple sidecar"):
                b70_main._ensure_model_present(
                    "deepseek-v4.1-flash-1214", yes=False, opts=planner.LaunchOptions(ple=str(bad_name))
                )
            mock_pull.assert_not_called()

        # GSQ manifest missing shard 3 also resolves cleanly when standalone --ple is supplied.
        gsq_only = self.root / "gsq_462"
        gsq_only.mkdir()
        gsq_entry = {e.id: e for e in catalog.built_in_catalog()}["deepseek-v4.1-flash-1214-gsq"]
        gsq_main = _make_synthetic_gguf(gsq_only / gsq_entry.files[0].filename, "deepseek41", "GSQ")
        for s in gsq_entry.files[1:]:
            if s.role == "engram":
                continue
            _make_tensor_gguf(gsq_only / s.filename, ["blk.1.ffn_down_exps.weight"])
        gsq_tiny = gsq_entry.__class__(**{
            **gsq_entry.__dict__,
            "files": [
                catalog.ModelFileSpec(
                    filename=s.filename, hf_repo=s.hf_repo,
                    bytes_size=(gsq_only / s.filename).stat().st_size if (gsq_only / s.filename).is_file() else 999999,
                    role=s.role,
                )
                for s in gsq_entry.files
            ],
        })
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[gsq_only]), \
             mock.patch.object(catalog, "built_in_catalog", return_value=[gsq_tiny]):
            self.assertIsNone(catalog.resolve_model("deepseek-v4.1-flash-1214-gsq").local_path)
            gsq_found = catalog.resolve_model("deepseek-v4.1-flash-1214-gsq", allow_standalone_ple=str(spaced_ple))
            self.assertEqual(gsq_found.local_path, str(gsq_main))
            self.assertEqual(gsq_found.ple_path, str(spaced_ple))

        # cmd_pull validates --ple before pull_model and passes ple_override cleanly.
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.root / "empty_dir"]), \
             mock.patch.object(b70_main, "pull_model", return_value=by_id) as mock_pull:
            self.assertEqual(b70_main.main(["pull", "deepseek-v4.1-flash-1214", "--ple", str(spaced_ple)]), 0)
            mock_pull.assert_called_once()
            self.assertEqual(mock_pull.call_args.kwargs.get("ple_override"), str(spaced_ple))

        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.root / "empty_dir"]), \
             mock.patch.object(b70_main, "pull_model") as mock_pull, \
             mock.patch("sys.stderr", new_callable=lambda: __import__("io").StringIO()):
            self.assertEqual(b70_main.main(["pull", "deepseek-v4.1-flash-1214", "--ple", str(bad_shape)]), 1)
            self.assertEqual(b70_main.main(["pull", "qwen3.8-27b", "--ple", str(spaced_ple)]), 1)
            mock_pull.assert_not_called()

        # DaemonController.load_model forwards standalone spaced "ple" and preserves workers on bad "ple".
        from b70_cli import daemon as b70_daemon
        fake_doc = _free_b70_report(self.SIX)
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.root / "space_462"]), \
             mock.patch.object(b70_daemon, "pick_free_port", return_value=18123), \
             mock.patch.object(b70_daemon, "run_doctor", return_value=fake_doc), \
             mock.patch.object(b70_daemon, "start_worker") as mock_start:
            mock_handle = mock_start.return_value
            mock_handle.base_url.return_value = "http://127.0.0.1:18123"
            mock_handle.ctxkeeper_url.return_value = None
            mock_handle.plan = None  # populated right below via side_effect
            def _fake_start(plan, **_kw):
                mock_handle.plan = plan
                return mock_handle
            mock_start.side_effect = _fake_start
            ctrl = b70_daemon.DaemonController("127.0.0.1", 8080)
            res = ctrl.load_model({"model": "deepseek-v4.1-flash-1214", "ple": str(spaced_ple), "ctx": 32768})
            self.assertEqual(res["active"]["slot"], "deepseek-v4.1-flash-1214")
            plan_cmd = mock_start.call_args.args[0].command
            self.assertIn(str(spaced_ple), plan_cmd)
            with self.assertRaises(ValueError):
                ctrl.load_model({"model": "deepseek-v4.1-flash-1214", "ple": "", "ctx": 32768})
            with self.assertRaisesRegex(ValueError, "Invalid --ple sidecar"):
                ctrl.load_model({"model": "deepseek-v4.1-flash-1214", "ple": str(bad_name), "ctx": 32768})
            self.assertIn("deepseek-v4.1-flash-1214", ctrl.slots)

        # When pulling fresh with --ple, role=="engram" files are skipped cleanly.
        dl_files: list[str] = []
        def fake_dl(url, dest, expected_sha256=None, headers=None):
            dl_files.append(dest.name)
            dest.write_bytes(b"ok")

        with mock.patch.object(downloader, "find_installed_universal_engine", return_value=self.eng), \
             mock.patch.object(downloader, "download_file", side_effect=fake_dl), \
             mock.patch.object(downloader, "split_shard_total_bytes", return_value=1234):
            pulled = downloader.pull_model(
                catalog.built_in_catalog()[0].__class__(**{
                    **by_id.__dict__,
                    "local_path": None,
                }),
                models_dir=self.root / "dl",
                ple_override=str(spaced_ple),
            )
            self.assertNotIn("DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file", dl_files)
            self.assertEqual(pulled.ple_path, str(spaced_ple))


class TestVramCapPlannerWave64(unittest.TestCase):
    """Wave-64 #719: native-parity VRAM cap parsing, precedence and capped fit budgets."""

    def setUp(self):
        from b70_cli import gpu_profiles
        self.gpu_profiles = gpu_profiles
        # Isolate from any ambient VRAM cap variables in the test runner's environment.
        names = ("B70_VRAM_CAP_MIB", "B70_DSV41_VRAM_CAP_MIB")
        saved = {k: os.environ.pop(k) for k in names if k in os.environ}

        def restore_env():
            for k in names:
                os.environ.pop(k, None)
            os.environ.update(saved)

        self.addCleanup(restore_env)

    def gpu(self, idx: int, key: str = "b70") -> hardware.GpuInfo:
        p = self.gpu_profiles.GPU_PROFILES[key]
        return hardware.GpuInfo(
            idx, f"0000:{idx + 1:02x}:00.0", "0x8086", f"0x{p.pci_ids[0]:04x}",
            p.name, key == "b70", float(p.assumed_vram_gib),
        )

    def entry(self, *, dsv41: bool = False, tp: bool = True) -> catalog.ModelEntry:
        if dsv41:
            return catalog.ModelEntry(
                id="deepseek-v4.1-flash-1214", name="DeepSeek-V4.1-Flash-1214", tier=1,
                engine="b70-universal", architecture="deepseek41", local_path=None,
                size_bytes=150 * 1024**3,
            )
        return catalog.ModelEntry(
            id="fixture-tp" if tp else "fixture-single", name="Fixture Model", tier=1,
            engine="b70-universal", architecture="qwen35" if tp else "llama",
            local_path=None, size_bytes=20 * 1024**3,
        )

    def estimate(self, entry, gpus, env: dict[str, str], **opt_kwargs):
        with mock.patch.object(planner, "detect_intel_gpus", return_value=gpus), \
                mock.patch.dict(os.environ, env, clear=False):
            for k in ("B70_VRAM_CAP_MIB", "B70_DSV41_VRAM_CAP_MIB"):
                if k not in env:
                    os.environ.pop(k, None)
            return planner.estimate_model_info(entry, planner.LaunchOptions(**opt_kwargs))

    def test_uncapped_and_scalar_caps_on_b70_b50_b60(self):
        expectations = {
            # key: (phys_total, phys_safe, phys_hard, cap16384_safe_hard, cap24576_total_safe_hard)
            "b70": (32.0, 28.0, 31.5, (16.0, 15.5, 15.5), (24.0, 23.5, 23.5)),
            "b60": (24.0, 21.0, 23.5, (16.0, 15.5, 15.5), (24.0, 21.0, 23.5)),
            "b50": (16.0, 14.0, 15.5, (16.0, 14.0, 15.5), (16.0, 14.0, 15.5)),
        }
        for key, (pt, ps, ph, c16, c24) in expectations.items():
            for dsv41 in (False, True):
                with self.subTest(sku=key, dsv41=dsv41):
                    gpus = [self.gpu(i, key) for i in range(6)]
                    entry = self.entry(dsv41=dsv41)
                    base = self.estimate(entry, gpus, {}, cards=list(range(6)))
                    self.assertIsNone(base["vram_cap_mib_per_rank"])
                    self.assertAlmostEqual(base["capacity_per_rank_gib"], pt)
                    self.assertAlmostEqual(base["safe_budget_per_rank_gib"], ps)
                    self.assertAlmostEqual(base["hard_budget_per_rank_gib"], ph)
                    self.assertEqual(base["gpu_profile"], key)

                    for cap_val, exp in (("16384", c16), ("24576", c24), ("0016384", c16)):
                        info = self.estimate(entry, gpus, {"B70_VRAM_CAP_MIB": cap_val}, cards=list(range(6)))
                        et, es, eh = exp
                        self.assertEqual(info["gpu_profile"], key)
                        self.assertAlmostEqual(info["capacity_per_rank_gib"], et)
                        self.assertAlmostEqual(info["safe_budget_per_rank_gib"], es)
                        self.assertAlmostEqual(info["hard_budget_per_rank_gib"], eh)
                        self.assertAlmostEqual(info["physical_capacity_per_rank_gib"], pt)
                        n_sel = 6 if dsv41 else 4
                        self.assertEqual(info["selected_gpu_safe_budgets_gib"], [es] * n_sel)
                        self.assertEqual(info["selected_gpu_hard_budgets_gib"], [eh] * n_sel)
                        self.assertTrue(any("VRAM cap active" in w for w in info["warnings"]))
                        if int(cap_val) / 1024.0 > pt:
                            self.assertTrue(any("exceeds physical VRAM" in w for w in info["warnings"]))

    def test_vector_cap_rank_order_with_reordered_cards(self):
        # Physical card 0 = B50 (16 GiB), card 1 = B70 (32 GiB); --cards 1,0 selects [B70, B50].
        gpus = [self.gpu(0, "b50"), self.gpu(1, "b70")]
        entry = self.entry(tp=True)
        info = self.estimate(entry, gpus, {"B70_VRAM_CAP_MIB": "32768,16384"}, cards=[1, 0])
        self.assertEqual(info["cards"], [1, 0])
        # Rank 0 (card 1, B70) gets 32768 -> safe stays 28.0; rank 1 (card 0, B50) gets 16384 -> safe 14.0.
        self.assertEqual(info["vram_cap_mib_per_rank"], [32768, 16384])
        self.assertEqual(info["selected_gpu_safe_budgets_gib"], [28.0, 14.0])
        self.assertEqual(info["selected_gpu_hard_budgets_gib"], [31.5, 15.5])
        self.assertAlmostEqual(info["safe_budget_per_rank_gib"], 14.0)
        self.assertAlmostEqual(info["hard_budget_per_rank_gib"], 15.5)

        swapped = self.estimate(entry, gpus, {"B70_VRAM_CAP_MIB": "16384,32768"}, cards=[1, 0])
        # Rank 0 (B70) capped to 16 -> 15.5 safe; rank 1 (B50) cap 32 >= phys -> safe 14.0.
        self.assertEqual(swapped["selected_gpu_safe_budgets_gib"], [15.5, 14.0])
        self.assertEqual(swapped["selected_gpu_hard_budgets_gib"], [15.5, 15.5])

    def test_above_physical_cap_clamps_and_preserves_labels(self):
        gpus = [self.gpu(i, "b60") for i in range(2)]
        info = self.estimate(self.entry(), gpus, {"B70_VRAM_CAP_MIB": "65536"}, cards=[0, 1])
        self.assertEqual(info["gpu_profile"], "b60")
        self.assertIn("B60", " ".join(info["warnings"]))
        self.assertAlmostEqual(info["capacity_per_rank_gib"], 24.0)
        self.assertAlmostEqual(info["physical_capacity_per_rank_gib"], 24.0)
        self.assertAlmostEqual(info["safe_budget_per_rank_gib"], 21.0)
        self.assertAlmostEqual(info["hard_budget_per_rank_gib"], 23.5)
        self.assertTrue(any("exceeds physical VRAM" in w and "clamped" in w for w in info["warnings"]))

        # Offline (no detected devices) also honors caps and keeps the B70 hardware label.
        off = self.estimate(self.entry(), [], {"B70_VRAM_CAP_MIB": "16384"}, cards=[0])
        self.assertEqual(off["gpu_profile"], "b70")
        self.assertAlmostEqual(off["safe_budget_per_rank_gib"], 15.5)
        self.assertAlmostEqual(off["capacity_per_rank_gib"], 16.0)

    def test_strict_invalid_cap_tokens_and_counts_raise_valueerror(self):
        bad_values = [
            "0", "00", "16777217", "4294967296", "99999999999999999999999", "+16384", "-1", "-16384",
            " ", " 16384", "16384 ", "16384\n", "\t16384", "16384MiB", "16k", "abc", "0x4000", "1e4",
            "16384.5", ",", ",,", "16384,", ",16384", "16384,,16384", "16384, 16384", "16384,0",
            "16384;16384", "16384,16384,", "١٦٣٨٤",
        ]
        entry_ds = self.entry(dsv41=True)
        entry_tp = self.entry(tp=True)
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[]):
            for bad in bad_values:
                for env_name in ("B70_VRAM_CAP_MIB", "B70_DSV41_VRAM_CAP_MIB"):
                    with self.subTest(bad=bad, env=env_name):
                        with mock.patch.dict(os.environ, {env_name: bad}, clear=True):
                            with self.assertRaises(ValueError):
                                planner.estimate_model_info(entry_ds, planner.LaunchOptions(cards=[0, 1]))
                            if env_name == "B70_VRAM_CAP_MIB":
                                with self.assertRaises(ValueError):
                                    planner.estimate_model_info(entry_tp, planner.LaunchOptions(cards=[0, 1]))
                                with self.assertRaises(ValueError):
                                    planner._dsv41_may_stream_1214(
                                        entry_ds, planner.LaunchOptions(), 6, 10 * 1024**3, cards=list(range(6)))

            for bad_count in ("16384,24576", "1,2,3"):
                with mock.patch.dict(os.environ, {"B70_VRAM_CAP_MIB": bad_count}, clear=True):
                    with self.assertRaises(ValueError):
                        planner.estimate_model_info(entry_tp, planner.LaunchOptions(cards=[0, 1, 2, 3]))

        # Direct parser checks: rank count bounds, unset/empty, list cardinality, leading zeros.
        self.assertIsNone(planner._parse_vram_cap_mib(None, 0))
        self.assertIsNone(planner._parse_vram_cap_mib("", 99))
        self.assertEqual(planner._parse_vram_cap_mib("0016384", 3), [16384] * 3)
        self.assertEqual(planner._parse_vram_cap_mib("16777216", 1), [16777216])
        for ranks in (0, 9, -1, True):
            with self.assertRaises(ValueError):
                planner._parse_vram_cap_mib("16384", ranks)
        with self.assertRaises(ValueError):
            planner._parse_vram_cap_mib("16384,16384", 1)

    def test_dual_cap_precedence_and_cross_validation(self):
        entry = self.entry(dsv41=True)
        gpus = [self.gpu(i, "b70") for i in range(6)]
        info = self.estimate(
            entry, gpus,
            {"B70_DSV41_VRAM_CAP_MIB": "12288", "B70_VRAM_CAP_MIB": "16384"},
            cards=list(range(6)),
        )
        self.assertEqual(info["vram_cap_env"], "B70_DSV41_VRAM_CAP_MIB")
        self.assertAlmostEqual(info["capacity_per_rank_gib"], 12.0)
        self.assertAlmostEqual(info["safe_budget_per_rank_gib"], 11.5)
        self.assertTrue(any("overrides B70_VRAM_CAP_MIB" in w for w in info["warnings"]))

        # Universal alone applies to DeepSeek-V4.1 when DS-specific var is unset.
        uni_only = self.estimate(entry, gpus, {"B70_VRAM_CAP_MIB": "16384"}, cards=list(range(6)))
        self.assertEqual(uni_only["vram_cap_env"], "B70_VRAM_CAP_MIB")
        self.assertAlmostEqual(uni_only["safe_budget_per_rank_gib"], 15.5)

        # Invalid loser must still raise, never fall back to uncapped or to the winner.
        with mock.patch.object(planner, "detect_intel_gpus", return_value=gpus):
            for env in (
                {"B70_DSV41_VRAM_CAP_MIB": "12288", "B70_VRAM_CAP_MIB": "16384,"},
                {"B70_DSV41_VRAM_CAP_MIB": "12288", "B70_VRAM_CAP_MIB": "1,2"},
                {"B70_DSV41_VRAM_CAP_MIB": "12288x", "B70_VRAM_CAP_MIB": "16384"},
                {"B70_DSV41_VRAM_CAP_MIB": "bad", "B70_VRAM_CAP_MIB": "worse"},
            ):
                with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True):
                    with self.assertRaises(ValueError):
                        planner.estimate_model_info(entry, planner.LaunchOptions(cards=list(range(6))))
                    with self.assertRaises(ValueError):
                        planner._dsv41_may_stream_1214(
                            entry, planner.LaunchOptions(), 6, 10 * 1024**3, cards=list(range(6)))

        # Non-DeepSeek models honor universal cap and do not read the DS-specific variable.
        non_ds = self.estimate(
            self.entry(tp=True), gpus[:2],
            {"B70_DSV41_VRAM_CAP_MIB": "not-a-cap", "B70_VRAM_CAP_MIB": "16384"},
            cards=[0, 1],
        )
        self.assertEqual(non_ds["vram_cap_env"], "B70_VRAM_CAP_MIB")
        self.assertAlmostEqual(non_ds["safe_budget_per_rank_gib"], 15.5)

    def test_streaming_decision_uses_effective_capped_budgets(self):
        entry = self.entry(dsv41=True)
        opts = planner.LaunchOptions()
        gib = 1024**3
        b70s = [self.gpu(i, "b70") for i in range(6)]
        with mock.patch.object(planner, "detect_intel_gpus", return_value=b70s), \
                mock.patch.dict(os.environ, {"B70_DSV41_TIER0_MAX_MIB": ""}, clear=True):
            self.assertFalse(planner._dsv41_may_stream_1214(entry, opts, 6, 150 * gib, cards=list(range(6))))
        with mock.patch.object(planner, "detect_intel_gpus", return_value=b70s), \
                mock.patch.dict(os.environ, {"B70_VRAM_CAP_MIB": "16384", "B70_DSV41_TIER0_MAX_MIB": ""}, clear=True):
            self.assertTrue(planner._dsv41_may_stream_1214(entry, opts, 6, 150 * gib, cards=list(range(6))))
        # DS cap 24576 overrides universal 16384: 6 x 23.5 = 141 GiB < 150 GiB -> still streams;
        # 6 x 23.5 = 141 GiB > 130 GiB -> does not stream at 130 GiB.
        with mock.patch.object(planner, "detect_intel_gpus", return_value=b70s), \
                mock.patch.dict(os.environ, {"B70_DSV41_VRAM_CAP_MIB": "24576", "B70_VRAM_CAP_MIB": "16384",
                                             "B70_DSV41_TIER0_MAX_MIB": ""}, clear=True):
            self.assertFalse(planner._dsv41_may_stream_1214(entry, opts, 6, 130 * gib, cards=list(range(6))))
            self.assertTrue(planner._dsv41_may_stream_1214(entry, opts, 6, 150 * gib, cards=list(range(6))))
        # Reordered --cards on asymmetric [B50, B70*5] with vector cap in rank order:
        # cards=[1,0,2,3,4,5] puts B70 (card 1) on rank 0 and B50 (card 0) on rank 1.
        mixed = [self.gpu(0, "b50")] + [self.gpu(i, "b70") for i in range(1, 6)]
        cards = [1, 0, 2, 3, 4, 5]
        with mock.patch.object(planner, "detect_intel_gpus", return_value=mixed), \
                mock.patch.dict(os.environ, {"B70_DSV41_VRAM_CAP_MIB": "16384,32768,32768,32768,32768,32768",
                                             "B70_DSV41_TIER0_MAX_MIB": ""}, clear=True):
            # Rank budgets: min(28, 15.5)=15.5 on B70 rank 0 + 14.0 on B50 rank 1 + 4*28 = 141.5 < 145 -> streams.
            self.assertTrue(planner._dsv41_may_stream_1214(entry, opts, 6, 145 * gib, cards=cards))
        with mock.patch.object(planner, "detect_intel_gpus", return_value=mixed), \
                mock.patch.dict(os.environ, {"B70_DSV41_VRAM_CAP_MIB": "32768,16384,32768,32768,32768,32768",
                                             "B70_DSV41_TIER0_MAX_MIB": ""}, clear=True):
            # Swapped caps: 28.0 on B70 rank 0 + min(14, 15.5)=14.0 on B50 rank 1 + 4*28 = 154.0 > 145 -> fits.
            self.assertFalse(planner._dsv41_may_stream_1214(entry, opts, 6, 145 * gib, cards=cards))

    def test_cap_guards_missing_card_and_zero_vram(self):
        entry = self.entry(tp=True)
        # Missing requested card: physical capacity is unknown (0), so no "physical 0 GiB" cap warning.
        missing = self.estimate(
            entry, [self.gpu(0, "b70")], {"B70_VRAM_CAP_MIB": "65536"}, cards=[1],
        )
        self.assertIsNone(missing["physical_capacity_per_rank_gib"])
        self.assertEqual(missing["safe_budget_per_rank_gib"], 0)
        self.assertFalse(any("exceeds physical VRAM" in w for w in missing["warnings"]))

        # Detected discrete GPU reporting 0 GiB must keep effective capacity at 0 under a cap.
        zero_gpu = self.gpu(0, "b70")
        zero_gpu.vram_gib = 0.0
        zero = self.estimate(entry, [zero_gpu], {"B70_VRAM_CAP_MIB": "16384"}, cards=[0])
        self.assertEqual(zero["capacity_per_rank_gib"] or 0, 0)
        self.assertEqual(zero["safe_budget_per_rank_gib"] or 0, 0)
        self.assertTrue(any("Using effective capacity 0.00 GiB" in w for w in zero["warnings"]))


class TestMuseMultislotPlannerWave70B(unittest.TestCase):
    """Issues #713 & #745: managed b70 exposes Muse --slots 2..8/16 only when BOTH worker and server confirm."""

    LEGACY_ERR = "Architecture 'muse-glimmer' requires --slots 1; use --replicas for concurrent requests."
    LEGACY_ELF = b"\x7fELF Architectures: muse-glimmer\nUsage: --lookup"
    CAPABLE_ELF = (b"\x7fELF Architectures: muse-glimmer\n"
                   b"Usage: b70_engine --model f --slots 2..8 and no --draft\x00")
    CAPABLE_ELF_8 = CAPABLE_ELF
    CAPABLE_ELF_16 = (b"\x7fELF Architectures: muse-glimmer\n"
                      b"Usage: b70_engine --model f --slots 2..16 and no --draft\x00")
    SERVER_STUB_UNVERIFIED = (
        'ARCH = "muse-glimmer"\n'
        'ap.add_argument("--mode")\nap.add_argument("--kv")\n'
        'ap.add_argument("--slots")\nap.add_argument("--draft")\n'
        'ap.add_argument("--lookup")\nap.add_argument("--vision")\n'
        'ap.add_argument("--spec")\n'
    )
    SERVER_STUB_GENERIC_64 = (
        'ARCH = "muse-glimmer"\n'
        'ap.add_argument("--mode")\nap.add_argument("--kv")\n'
        'ap.add_argument("--slots", type=int, default=1, help="Wide-batch slot count 1..64, 1..128; --slots 2..16")\n'
        'ap.add_argument("--draft")\nap.add_argument("--lookup")\n'
        'ap.add_argument("--vision")\nap.add_argument("--spec")\n'
    )
    SERVER_STUB_1 = (
        SERVER_STUB_UNVERIFIED
        + 'def validate_muse_args(card_groups, slots, dflash, mtp, mtp_adaptive, draft, spec):\n'
        + '    if slots != 1 or not card_groups:\n'
        + '        raise ValueError("Muse Glimmer needs 1, 2 or 4 cards per replica and --slots 1")\n'
    )
    SERVER_STUB_8 = (
        SERVER_STUB_UNVERIFIED
        + 'def validate_muse_args(card_groups, slots, dflash, mtp, mtp_adaptive, draft, spec):\n'
        + '    if type(slots) is not int or (slots != 1 and (not 2 <= slots <= 8 or draft)):\n'
        + '        raise ValueError("Muse Glimmer --slots 2..8 needs 1 card per replica and no --draft")\n'
    )
    SERVER_STUB_16 = (
        SERVER_STUB_UNVERIFIED
        + 'def validate_muse_args(card_groups, slots, dflash, mtp, mtp_adaptive, draft, spec):\n'
        + '    if type(slots) is not int or (slots != 1 and (not 2 <= slots <= 16 or draft)):\n'
        + '        raise ValueError("Muse Glimmer --slots 2..16 needs 1 card per replica and no --draft")\n'
    )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cache_dir = self.tmp / "cache"
        self.cache_dir.mkdir()
        self.draft_gguf = self.tmp / "drafter.gguf"
        self.draft_gguf.write_bytes(b"draft")
        self.model_gguf = self.tmp / "muse.gguf"
        self.model_gguf.write_bytes(b"GGUF\x00\x00\x00\x00")
        base = next(e for e in catalog.built_in_catalog() if e.architecture == "muse-glimmer")
        self.entry = dataclasses.replace(base, local_path=str(self.model_gguf))
        env_patch = mock.patch.dict(os.environ, {"B70_HOME": str(self.tmp / "home")})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        for key in ("B70_UNIVERSAL_ENGINE_BIN", "B70_UNIVERSAL_ENGINE_DIR", "B70_ENGINE_DIR"):
            os.environ.pop(key, None)

    def _bundle(self, engine_bytes: bytes = CAPABLE_ELF, manifest: dict | None = None,
                manifest_name: str = "manifest.json", *, server_text: str | None = None,
                bundle_dir: Path | None = None) -> Path:
        root = bundle_dir or (self.tmp / "bundle")
        (root / "bin").mkdir(parents=True, exist_ok=True)
        (root / "serve").mkdir(parents=True, exist_ok=True)
        engine = downloader.universal_engine_binary(root)
        engine.write_bytes(engine_bytes)
        (root / "serve" / "universal_server.py").write_text(
            self.SERVER_STUB_UNVERIFIED if server_text is None else server_text,
            encoding="utf-8",
        )
        for mname in ("manifest.json", "runtime-manifest.json"):
            (root / mname).unlink(missing_ok=True)
        if manifest is not None:
            (root / manifest_name).write_text(json.dumps(manifest), encoding="utf-8")
        return root

    def _plan(self, root: Path, free_cards=(0, 1, 2, 3), **kwargs):
        with mock.patch.object(planner, "find_installed_universal_engine", return_value=root):
            return planner.B70UniversalAdapter().plan(
                self.entry, planner.LaunchOptions(**kwargs), list(free_cards)
            )

    def _build_plan(self, root: Path, free_cards=(0, 1, 2, 3), **kwargs):
        with mock.patch.object(planner, "find_installed_universal_engine", return_value=root):
            return planner.build_launch_plan(
                self.entry, planner.LaunchOptions(**kwargs), free_cards=list(free_cards)
            )

    @staticmethod
    def _arg(cmd: list[str], flag: str) -> str:
        return cmd[cmd.index(flag) + 1]

    def test_legacy_mock_worker_still_rejected_verbatim(self):
        root = self._bundle(self.LEGACY_ELF)
        for slots in (2, 4, 8):
            with self.assertRaises(ValueError) as ctx:
                self._plan(root, slots=slots)
            self.assertEqual(str(ctx.exception), self.LEGACY_ERR)
        with self.assertRaises(ValueError) as ctx:
            self._build_plan(root, slots=2)
        self.assertEqual(str(ctx.exception), self.LEGACY_ERR)

    def test_capable_worker_allows_slots_2_to_8_on_one_card(self):
        root = self._bundle()
        for slots in (2, 4, 8):
            for kwargs in ({"slots": slots}, {"slots": slots, "gpus": 1}):
                with self.subTest(slots=slots, kwargs=kwargs):
                    plan = self._plan(root, free_cards=[3, 5, 6], **kwargs)
                    self.assertEqual(plan.cards, [3])
                    self.assertEqual(self._arg(plan.command, "--slots"), str(slots))
                    self.assertEqual(plan.concurrency, slots)
                    self.assertEqual(self._arg(plan.command, "--kv"), "f16")
                    for absent in ("--draft", "--lookup", "--vision", "--mtp", "--replicas"):
                        self.assertNotIn(absent, plan.command)
        built = self._build_plan(root, free_cards=[2], slots=8)
        self.assertEqual(self._arg(built.command, "--slots"), "8")
        self.assertEqual(built.cards, [2])

    def test_invalid_combinations_rejected_on_capable_worker(self):
        root = self._bundle()
        cases = [
            ({"slots": 9}, "1..8"),
            ({"slots": 32}, "1..8"),
            ({"slots": 2, "gpus": 2}, "1 card"),
            ({"slots": 4, "gpus": 4}, "1 card"),
            ({"slots": 2, "cards": [0, 1]}, "1 card"),
            ({"slots": 2, "replica_cards": "0,1"}, "1 card"),
            ({"slots": 2, "draft": str(self.draft_gguf)}, "--draft"),
            ({"slots": 2, "lookup": 4}, "--lookup"),
            ({"slots": 2, "use_vision": True}, "--vision"),
            ({"slots": 2, "prefix_cache_dir": str(self.cache_dir)}, "prefix"),
            ({"slots": 2, "prefix_cache_dir": str(self.cache_dir), "prefix_cache_max_bytes": 4096}, "prefix"),
            ({"slots": 2, "mtp": 2}, "MTP|Muse Glimmer"),
            ({"slots": 2, "mtp_adaptive": True}, "MTP|Muse Glimmer"),
            ({"slots": 2, "quality": "lossless", "kv": "q8_0"}, "kv q8_0"),
        ]
        for kwargs, pattern in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, pattern):
                    self._plan(root, **kwargs)

    def test_kv_and_quality_constraints_preserved(self):
        root = self._bundle()
        for slots in (None, 4):
            with self.assertRaisesRegex(ValueError, "kv q8_0"):
                self._plan(root, slots=slots, quality="lossless", kv="q8_0")
            with self.assertRaisesRegex(ValueError, "kv q8_0"):
                self._build_plan(root, slots=slots, quality="lossless", kv="q8_0")
            with self.assertRaises(ValueError):
                self._build_plan(root, slots=slots, quality="lossless", kv="fp4")
            # Non-lossless Muse keeps FP16 KV unless --kv q8_0 is explicit.
            plan = self._plan(root, slots=slots, quality="balanced")
            self.assertEqual(self._arg(plan.command, "--kv"), "f16")
            q8 = self._plan(root, slots=slots, quality="balanced", kv="q8_0")
            self.assertEqual(self._arg(q8.command, "--kv"), "q8_0")
            self.assertEqual(self._arg(q8.command, "--mode"), "balanced")
            lossless = self._plan(root, slots=slots, quality="lossless")
            self.assertEqual(self._arg(lossless.command, "--kv"), "f16")
            self.assertEqual(self._arg(lossless.command, "--mode"), "lossless")

    def test_xe_lpg_worker_or_manifest_stays_slots_1(self):
        lpg_elf = (b"\x7fELF Architectures: muse-glimmer\n"
                   b"Arcane Xe-LPG SIMD worker Usage: --slots 2..8 and no --draft\x00")
        root = self._bundle(lpg_elf)
        with self.assertRaises(ValueError) as ctx:
            self._plan(root, slots=2)
        self.assertEqual(str(ctx.exception), self.LEGACY_ERR)

        # Even a binary with the Phase A marker is refused if the bundle manifest marks Xe-LPG.
        for mname, manifest in (
            ("manifest.json", {"xe_lpg": True}),
            ("runtime-manifest.json", {"target": "xe-lpg", "capabilities": {"muse_multislot": True}}),
        ):
            root = self._bundle(self.CAPABLE_ELF, manifest=manifest, manifest_name=mname)
            with self.subTest(manifest=manifest), self.assertRaises(ValueError) as ctx:
                self._plan(root, slots=2)
            self.assertEqual(str(ctx.exception), self.LEGACY_ERR)

    def test_manifest_capability_and_default_profiles(self):
        # Manifest capability without the binary marker is honored on non-LPG workers.
        root = self._bundle(self.LEGACY_ELF, manifest={"capabilities": {"muse_multislot": True}})
        plan = self._plan(root, slots=3)
        self.assertEqual(self._arg(plan.command, "--slots"), "3")

        # Default slots=None and concurrent profile must stay at eff_slots=1 (never auto-opt into Phase A).
        capable = self._bundle(self.CAPABLE_ELF)
        for opts_kwargs in ({}, {"slots": None}, {"slots": 1},
                            {"slots": None, "profile": "concurrent"},
                            {"slots": None, "profile": "concurrent", "concurrency": 64}):
            with self.subTest(opts=opts_kwargs):
                p = self._plan(capable, free_cards=[3], **opts_kwargs)
                self.assertEqual(p.concurrency, 1)
                self.assertNotIn("--slots", p.command)
                self.assertEqual(len(p.cards), 1)

    def test_mixed_worker_server_pairs_8_and_16(self):
        pairs = (
            ("8+8", self.CAPABLE_ELF_8, self.SERVER_STUB_8, 8, "worker.*1\\.\\.8"),
            ("8+16", self.CAPABLE_ELF_8, self.SERVER_STUB_16, 8, "worker.*1\\.\\.8"),
            ("16+8", self.CAPABLE_ELF_16, self.SERVER_STUB_8, 8, "server.*1\\.\\.8.*worker supports 1\\.\\.16"),
            ("16+16", self.CAPABLE_ELF_16, self.SERVER_STUB_16, 16, "1\\.\\.16"),
        )
        for label, worker_elf, server_src, ceiling, err_pat in pairs:
            root = self._bundle(worker_elf, server_text=server_src, bundle_dir=self.tmp / f"pair-{label}")
            for slots in (8, 9, 16, 17):
                for runner_name, runner in (("adapter", self._plan), ("managed", self._build_plan)):
                    with self.subTest(pair=label, slots=slots, runner=runner_name):
                        if slots <= ceiling:
                            plan = runner(root, free_cards=[1, 2], slots=slots)
                            self.assertEqual(self._arg(plan.command, "--slots"), str(slots))
                            self.assertEqual(plan.concurrency, slots)
                            self.assertEqual(plan.cards, [1])
                        else:
                            with self.assertRaisesRegex(ValueError, err_pat) as ctx:
                                runner(root, free_cards=[1, 2], slots=slots)
                            self.assertIn("matching", str(ctx.exception).lower())

        # Pre-Wave-2AN single-slot server must reject even --slots 2 on a 16-slot worker.
        s1_root = self._bundle(self.CAPABLE_ELF_16, server_text=self.SERVER_STUB_1, bundle_dir=self.tmp / "pair-16+1")
        for runner in (self._plan, self._build_plan):
            with self.assertRaisesRegex(ValueError, "only supports Muse Glimmer --slots 1"):
                runner(s1_root, slots=2)

    def test_explicit_engine_bin_override_and_source_fallback(self):
        # 1. Explicit B70_UNIVERSAL_ENGINE_BIN inside a bundle with a mismatched 8-slot server.
        mixed = self._bundle(self.CAPABLE_ELF_16, server_text=self.SERVER_STUB_8, bundle_dir=self.tmp / "override-16+8")
        bin_path = downloader.universal_engine_binary(mixed)
        with mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(bin_path)}):
            p8 = planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=8), free_cards=[0])
            self.assertEqual(self._arg(p8.command, "--slots"), "8")
            for bad_slots in (9, 16):
                with self.assertRaisesRegex(ValueError, "server.*1\\.\\.8"):
                    planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=bad_slots), free_cards=[0])

        # 2. Explicit B70_UNIVERSAL_ENGINE_BIN pointing to a standalone binary (no sibling serve/universal_server.py):
        # find_installed_universal_engine() falls back to the repo source arcane/serve/universal_server.py (16-slot).
        for label, elf, allow_16 in (("standalone-16", self.CAPABLE_ELF_16, True),
                                     ("standalone-8", self.CAPABLE_ELF_8, False)):
            alone = self.tmp / label / "bin"
            alone.mkdir(parents=True, exist_ok=True)
            exe_name = "b70_engine.exe" if downloader.WINDOWS else "b70_engine"
            standalone_bin = alone / exe_name
            standalone_bin.write_bytes(elf)
            with self.subTest(label=label), mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(standalone_bin)}):
                p8 = planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=8), free_cards=[0])
                self.assertEqual(self._arg(p8.command, "--slots"), "8")
                self.assertEqual(Path(p8.command[1]).name, "universal_server.py")
                if allow_16:
                    p16 = planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=16), free_cards=[0])
                    self.assertEqual(self._arg(p16.command, "--slots"), "16")
                    with self.assertRaisesRegex(ValueError, "1\\.\\.16"):
                        planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=17), free_cards=[0])
                else:
                    with self.assertRaisesRegex(ValueError, "worker.*1\\.\\.8"):
                        planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=9), free_cards=[0])

        # 3. Source fallback still honors the standalone binary's own sibling manifest (Xe-LPG and conflicts).
        lpg_alone = self.tmp / "standalone-lpg"
        (lpg_alone / "bin").mkdir(parents=True, exist_ok=True)
        exe_name = "b70_engine.exe" if downloader.WINDOWS else "b70_engine"
        lpg_bin = lpg_alone / "bin" / exe_name
        lpg_bin.write_bytes(self.CAPABLE_ELF_16)
        (lpg_alone / "manifest.json").write_text(json.dumps({"xe_lpg": True}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(lpg_bin)}):
            with self.assertRaises(ValueError) as ctx:
                planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=2), free_cards=[0])
            self.assertEqual(str(ctx.exception), self.LEGACY_ERR)

        (lpg_alone / "manifest.json").write_text(json.dumps({"capabilities": {"muse_max_slots": 8}}), encoding="utf-8")
        with mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(lpg_bin)}):
            with self.assertRaisesRegex(ValueError, "Contradictory"):
                planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=8), free_cards=[0])

    def test_manifest_caps_2_8_16_and_conflicting_declarations(self):
        # Explicit manifest caps 2, 8, 16 (and policy clamp above 16) on a verified 16-slot server.
        for cap, expected_ceiling in ((2, 2), (8, 8), (16, 16), (24, 16)):
            root = self._bundle(
                self.LEGACY_ELF,
                manifest={"capabilities": {"muse_max_slots": cap}},
                server_text=self.SERVER_STUB_16,
                bundle_dir=self.tmp / f"cap-{cap}",
            )
            with self.subTest(cap=cap):
                ok = self._build_plan(root, slots=expected_ceiling)
                self.assertEqual(self._arg(ok.command, "--slots"), str(expected_ceiling))
                with self.assertRaisesRegex(ValueError, f"1\\.\\.{expected_ceiling}"):
                    self._build_plan(root, slots=expected_ceiling + 1)

        # Contradictory worker marker vs manifest declarations must fail closed (even for slots=2 or 8).
        contradictions = (
            ("marker8_manifest16", self.CAPABLE_ELF_8, {"capabilities": {"muse_max_slots": 16}}),
            ("marker16_manifest8", self.CAPABLE_ELF_16, {"capabilities": {"muse_max_slots": 8}}),
            ("marker16_manifest2", self.CAPABLE_ELF_16, {"capabilities": {"muse_max_slots": 2}}),
            ("marker16_disabled", self.CAPABLE_ELF_16, {"capabilities": {"muse_multislot": False}}),
            ("manifest_key_clash", self.LEGACY_ELF,
             {"muse_max_slots": 8, "capabilities": {"muse_glimmer_max_slots": 16}}),
            ("dual_marker_binary", self.CAPABLE_ELF_8 + b"\n" + self.CAPABLE_ELF_16, None),
        )
        for label, elf, manifest in contradictions:
            root = self._bundle(elf, manifest=manifest, server_text=self.SERVER_STUB_16,
                                bundle_dir=self.tmp / f"conflict-{label}")
            for req_slots in (2, 8, 9):
                with self.subTest(label=label, slots=req_slots):
                    with self.assertRaisesRegex(ValueError, "Contradictory"):
                        self._build_plan(root, slots=req_slots)

        # Two manifest files disagreeing (manifest.json vs runtime-manifest.json).
        two_m = self._bundle(self.LEGACY_ELF, manifest={"muse_max_slots": 8}, server_text=self.SERVER_STUB_16,
                             bundle_dir=self.tmp / "conflict-two-manifests")
        (two_m / "runtime-manifest.json").write_text(json.dumps({"muse_max_slots": 16}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            self._build_plan(two_m, slots=8)

        # Consistent marker + manifest pairs succeed up to their confirmed limit.
        for elf, cap in ((self.CAPABLE_ELF_8, 8), (self.CAPABLE_ELF_16, 16)):
            ok_root = self._bundle(elf, manifest={"capabilities": {"muse_max_slots": cap}},
                                   server_text=self.SERVER_STUB_16, bundle_dir=self.tmp / f"agree-{cap}")
            self.assertEqual(self._arg(self._build_plan(ok_root, slots=cap).command, "--slots"), str(cap))

    def test_unverified_server_script_fails_closed_above_8(self):
        # Generic --slots text (even mentioning 1..64 or 2..16 in help) must NOT prove Muse >8 slots.
        for label, srv_src, manifest in (
            ("minimal_stub", self.SERVER_STUB_UNVERIFIED, None),
            ("generic_64_help", self.SERVER_STUB_GENERIC_64, None),
            ("generic_64_with_worker_manifest", self.SERVER_STUB_GENERIC_64, {"capabilities": {"muse_max_slots": 16}}),
        ):
            root = self._bundle(self.CAPABLE_ELF_16, manifest=manifest, server_text=srv_src,
                                bundle_dir=self.tmp / f"unverified-{label}")
            with self.subTest(label=label):
                p8 = self._build_plan(root, slots=8)
                self.assertEqual(self._arg(p8.command, "--slots"), "8")
                for bad_slots in (9, 16):
                    with self.assertRaisesRegex(ValueError, "unverified.*above --slots 8") as ctx:
                        self._build_plan(root, slots=bad_slots)
                    self.assertIn("matching", str(ctx.exception).lower())

        # A server script that does not accept --slots at all rejects even --slots 2.
        no_slots_srv = 'ARCH = "muse-glimmer"\nap.add_argument("--mode")\nap.add_argument("--kv")\n'
        no_slots_root = self._bundle(self.CAPABLE_ELF_16, server_text=no_slots_srv, bundle_dir=self.tmp / "no-slots")
        with self.assertRaisesRegex(ValueError, "only supports Muse Glimmer --slots 1"):
            self._build_plan(no_slots_root, slots=2)

        # Explicit server manifest capability confirms 9..16 on a wrapped server, but fails closed if it conflicts
        # with an observed validate_muse_args contract.
        wrapped = self._bundle(
            self.CAPABLE_ELF_16,
            manifest={"capabilities": {"muse_max_slots": 16, "muse_server_max_slots": 16}},
            server_text=self.SERVER_STUB_UNVERIFIED,
            bundle_dir=self.tmp / "wrapped-16",
        )
        self.assertEqual(self._arg(self._build_plan(wrapped, slots=16).command, "--slots"), "16")

        clashing = self._bundle(
            self.CAPABLE_ELF_16,
            manifest={"capabilities": {"muse_max_slots": 16, "muse_server_max_slots": 16}},
            server_text=self.SERVER_STUB_8,
            bundle_dir=self.tmp / "wrapped-clash",
        )
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            self._build_plan(clashing, slots=9)

    def test_no_download_on_probe_and_direct_serve_and_16slot_exclusions(self):
        # Missing bundle must fail closed WITHOUT triggering release downloads.
        with (mock.patch.object(planner, "find_installed_universal_engine", return_value=None),
              mock.patch.object(downloader, "install_universal_release",
                                side_effect=AssertionError("must not download")) as dl_mock):
            for slots in (2, 9, 16):
                with self.assertRaises(ValueError) as ctx:
                    planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=slots), free_cards=[0])
                self.assertEqual(str(ctx.exception), self.LEGACY_ERR)
            dl_mock.assert_not_called()

    def test_745_universal_binary_with_unrelated_xe_lpg_strings_and_explicit_engine_over_old_bundle(self):
        """#745: unrelated Xe-LPG env/arch strings in a universal B70 binary must not trigger false Xe-LPG refusal."""
        # Realistic universal B70 binary: includes unconditional kernel_plan_config.hpp / device.hpp /
        # dsv41_ep.hpp strings alongside the real Wave-P1A Muse 2..16 marker.
        realistic_universal_elf = (
            b"\x7fELF Single-Binary Unified Xe2 SYCL/ESIMD GGUF Engine\n"
            b"Architectures: muse-glimmer (text and vision, muse-glimmer-tp 1/2/4, --slots 1 or 1-card 2..16 no --draft)\n"
            b"B70_XE_LPG_FULL_TILES\x00B70_XE_LPG_Q8_R4\x00"
            b"Xe-LPG\x00EP6 MXFP8 combine unavailable on Xe-LPG\x00"
            b"ERROR: muse-glimmer needs 1, 2 or 4 cards with --slots 1, or one card with --slots 2..16 and no --draft\n"
            b"Usage: --lookup --prompt-lookup\x00"
        )
        # 1. Real source-checkout layout (checkout/arcane/build/b70_engine + checkout/arcane/serve/universal_server.py)
        #    while an older pre-multislot bundle is present in BOTH B70_UNIVERSAL_ENGINE_DIR and B70_HOME/engines/.
        old_bundle = self._bundle(
            self.LEGACY_ELF, server_text=self.SERVER_STUB_1, bundle_dir=self.tmp / "engines" / "arcane-v2.9-universal"
        )
        checkout = self.tmp / "checkout" / "arcane"
        (checkout / "build").mkdir(parents=True, exist_ok=True)
        (checkout / "serve").mkdir(parents=True, exist_ok=True)
        exe_name = "b70_engine.exe" if downloader.WINDOWS else "b70_engine"
        src_bin = checkout / "build" / exe_name
        src_bin.write_bytes(realistic_universal_elf)
        src_bin.chmod(0o755)
        checkout_server = (
            self.SERVER_STUB_16
            + 'ap.add_argument("--tool-dialect", choices=["auto", "generic_json", "muse_atem", "deepseek_dsml"])\n'
        )
        (checkout / "serve" / "universal_server.py").write_text(checkout_server, encoding="utf-8")

        # Passing the direct binary path (arcane/build/b70_engine) to _muse_multislot_pair_capabilities also resolves
        # the matching sibling serve/universal_server.py without requiring engine_root to be pre-stripped.
        w_direct, s_direct, bin_direct, srv_direct = planner._muse_multislot_pair_capabilities(src_bin)
        self.assertFalse(w_direct.xe_lpg)
        self.assertEqual(w_direct.effective_cap, 16)
        self.assertEqual(s_direct.effective_cap, 16)
        self.assertEqual(bin_direct, src_bin.absolute())
        self.assertEqual(srv_direct, checkout / "serve" / "universal_server.py")

        env = {
            "B70_HOME": str(self.tmp),
            "B70_UNIVERSAL_ENGINE_DIR": str(old_bundle),
            "B70_UNIVERSAL_ENGINE_BIN": str(src_bin),
        }
        with mock.patch.dict(os.environ, env):
            self.assertEqual(downloader.find_installed_universal_engine(), checkout)
            plan8 = planner.build_launch_plan(
                self.entry,
                planner.LaunchOptions(slots=8, use_vision=False, tool_dialect="muse_atem"),
                free_cards=[4],
            )
            self.assertEqual(self._arg(plan8.command, "--slots"), "8")
            self.assertEqual(self._arg(plan8.command, "--card"), "4")
            self.assertEqual(self._arg(plan8.command, "--tool-dialect"), "muse_atem")
            self.assertEqual(Path(plan8.command[1]), checkout / "serve" / "universal_server.py")
            self.assertEqual(Path(self._arg(plan8.command, "--engine-bin")), src_bin)

            plan16 = planner.build_launch_plan(
                self.entry, planner.LaunchOptions(slots=16, use_vision=False), free_cards=[4]
            )
            self.assertEqual(self._arg(plan16.command, "--slots"), "16")

            # Strict fail-closed exclusions stay enforced on the capable source worker.
            with self.assertRaisesRegex(ValueError, "1\\.\\.16"):
                planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=17, use_vision=False), free_cards=[4])
            with self.assertRaisesRegex(ValueError, "1 card per replica"):
                planner.build_launch_plan(
                    self.entry, planner.LaunchOptions(gpus=2, slots=8, use_vision=False), free_cards=[0, 1]
                )
            with self.assertRaisesRegex(ValueError, "does not support --vision"):
                planner.build_launch_plan(
                    self.entry, planner.LaunchOptions(slots=8, use_vision=True), free_cards=[4]
                )

        # 2. Genuine #ifdef B70_XE_LPG binaries (even when they also embed line-3795's 2..16 error text!)
        #    MUST still classify as xe_lpg=True and fail closed on --slots > 1.
        for marker in planner._XE_LPG_WORKER_MARKERS:
            lpg_checkout = self.tmp / "lpg-sub" / "arcane"
            lpg_dir = lpg_checkout / "build" / "windows-xe-lpg"
            lpg_dir.mkdir(parents=True, exist_ok=True)
            (lpg_checkout / "serve").mkdir(parents=True, exist_ok=True)
            (lpg_checkout / "serve" / "universal_server.py").write_text(self.SERVER_STUB_16, encoding="utf-8")
            lpg_bin = lpg_dir / exe_name
            lpg_bin.write_bytes(
                b"\x7fELF " + marker + b"\n"
                b"ERROR: muse-glimmer needs 1, 2 or 4 cards with --slots 1, or one card with --slots 2..16 and no --draft\n"
            )
            lpg_bin.chmod(0o755)
            with self.subTest(xe_lpg_marker=marker), mock.patch.dict(
                os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(lpg_bin), "B70_UNIVERSAL_ENGINE_DIR": str(old_bundle)}
            ):
                self.assertEqual(downloader.find_installed_universal_engine(), lpg_checkout)
                with self.assertRaises(ValueError) as ctx:
                    planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=2, use_vision=False), free_cards=[0])
                self.assertEqual(str(ctx.exception), self.LEGACY_ERR)

        # 3. Inverse/mismatch checks:
        #    (a) 16-slot source binary paired with an 8-slot server allows 8 and refuses 9..16.
        mismatch_checkout = self.tmp / "mismatch" / "arcane"
        (mismatch_checkout / "build").mkdir(parents=True, exist_ok=True)
        (mismatch_checkout / "serve").mkdir(parents=True, exist_ok=True)
        mismatch_bin = mismatch_checkout / "build" / exe_name
        mismatch_bin.write_bytes(realistic_universal_elf)
        mismatch_bin.chmod(0o755)
        (mismatch_checkout / "serve" / "universal_server.py").write_text(self.SERVER_STUB_8, encoding="utf-8")
        with mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(mismatch_bin)}):
            self.assertEqual(
                self._arg(planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=8), free_cards=[0]).command, "--slots"),
                "8",
            )
            with self.assertRaisesRegex(ValueError, "server.*1\\.\\.8.*worker supports 1\\.\\.16"):
                planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=9), free_cards=[0])

        #    (b) Legacy pre-multislot binary with unrelated B70_XE_LPG_FULL_TILES still fails closed cleanly.
        legacy_bin = self.tmp / "legacy-only" / "build" / exe_name
        legacy_bin.parent.mkdir(parents=True, exist_ok=True)
        legacy_bin.write_bytes(self.LEGACY_ELF + b"\nB70_XE_LPG_FULL_TILES\x00")
        legacy_bin.chmod(0o755)
        with mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(legacy_bin)}):
            with self.assertRaises(ValueError) as ctx:
                planner.build_launch_plan(self.entry, planner.LaunchOptions(slots=2), free_cards=[0])
            self.assertEqual(str(ctx.exception), self.LEGACY_ERR)

        # 4. Chunk-boundary split: Xe-LPG marker straddling the 1 MiB read boundary is still detected.
        split_bin = self.tmp / "split-chunk" / "build" / exe_name
        split_bin.parent.mkdir(parents=True, exist_ok=True)
        long_marker = planner._XE_LPG_WORKER_MARKERS[-1]
        pad = b"A" * (1024 * 1024 - 12)
        split_bin.write_bytes(pad + long_marker + b"\n--slots 2..16 and no --draft\n")
        cap_split = planner._muse_worker_capability(split_bin, split_bin.parent.parent)
        self.assertTrue(cap_split.xe_lpg)
        self.assertEqual(cap_split.effective_cap, 0)

        # Direct serve path (real repo universal_server.py): validate_muse_args and planner server probe agree on 16.
        repo_server = Path(__file__).resolve().parents[1] / "arcane" / "serve" / "universal_server.py"
        srv_cap = planner._muse_server_capability(repo_server, repo_server.parent.parent)
        self.assertEqual(srv_cap.observed_script_cap, 16)
        self.assertEqual(srv_cap.effective_cap, 16)
        self.assertFalse(srv_cap.unverified_above_8)

        import importlib.util
        spec = importlib.util.spec_from_file_location("_test_universal_server_muse", repo_server)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(mod)
        for slots in (1, 2, 8, 9, 16):
            mod.validate_muse_args(["0"], slots, "", -1, False, "", None)
        with self.assertRaisesRegex(ValueError, "2\\.\\.16"):
            mod.validate_muse_args(["0"], 17, "", -1, False, "", None)
        with self.assertRaisesRegex(ValueError, "2\\.\\.16"):
            mod.validate_muse_args(["0,1"], 16, "", -1, False, "", None)
        with self.assertRaisesRegex(ValueError, "2\\.\\.16"):
            mod.validate_muse_args(["0"], 9, "", -1, False, str(self.draft_gguf), None)

        # Managed 16-slot path preserves explicit per-replica, draft/lookup/vision/sampling, and quality checks.
        root16 = self._bundle(self.CAPABLE_ELF_16, server_text=self.SERVER_STUB_16, bundle_dir=self.tmp / "full-16")
        rep_plan = self._build_plan(root16, free_cards=[0, 1], slots=16, replicas=2)
        self.assertEqual(self._arg(rep_plan.command, "--slots"), "16")
        self.assertEqual(self._arg(rep_plan.command, "--replicas"), "2")
        self.assertEqual(rep_plan.cards, [0, 1])
        for kwargs, pat in (
            ({"slots": 16, "gpus": 2}, "1 card"),
            ({"slots": 16, "draft": str(self.draft_gguf)}, "--draft"),
            ({"slots": 16, "lookup": 2}, "--lookup"),
            ({"slots": 16, "use_vision": True}, "--vision"),
            ({"slots": 16, "quality": "lossless", "kv": "q8_0"}, "kv q8_0"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, pat):
                self._build_plan(root16, **kwargs)


class TestSafetensorsDirInspectIssue640(unittest.TestCase):
    """Issue #640: b70 inspect supports local safetensors/XeBit4 directories without routing through read_gguf_meta."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)

    @staticmethod
    def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> None:
        header: dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = metadata
        payload = bytearray()
        for name, (dtype, shape, raw) in tensors.items():
            start = len(payload)
            payload.extend(raw)
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        path.write_bytes(len(hdr_bytes).to_bytes(8, "little") + hdr_bytes + bytes(payload))

    def _make_qwen4_xebit4_dir(self, name: str = "Qwen4-35B-A3B-XeBit4") -> Path:
        d = self.tmp / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "max_position_embeddings": 262144,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "vocab_size": 248320,
                "bos_token_id": 151643,
                "eos_token_id": 151645,
            },
            "quantization_config": {"quant_method": "xebit4", "bits": 4},
        }), encoding="utf-8")
        (d / "tokenizer.json").write_text("{}", encoding="utf-8")
        self._write_safetensors(
            d / "model-00001-of-00002.safetensors",
            {"model.embed_tokens.weight": ("BF16", [2, 2], b"\x00" * 8)},
            metadata={"format": "pt"},
        )
        self._write_safetensors(
            d / "model-00002-of-00002.safetensors",
            {"model.layers.0.mlp.gate.weight": ("U8", [4], b"\x01\x02\x03\x04")},
        )
        (d / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.mlp.gate.weight": "model-00002-of-00002.safetensors",
            }
        }), encoding="utf-8")
        return d

    def test_inspect_valid_safetensors_dir_human_and_json_never_calls_gguf(self):
        model_dir = self._make_qwen4_xebit4_dir()
        with mock.patch.object(main, "read_gguf_meta", side_effect=AssertionError("must not parse dir as GGUF")):
            with contextlib.redirect_stdout(io.StringIO()) as buf_json:
                rc = main.main(["inspect", str(model_dir), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf_json.getvalue())
            self.assertEqual(payload["format"], "safetensors")
            self.assertEqual(payload["model"]["architecture"], "qwen4exp")
            self.assertEqual(payload["model"]["local_path"], str(model_dir.resolve()))
            st = payload["safetensors"]
            self.assertEqual(st["shard_count"], 2)
            self.assertEqual(st["tensor_count"], 2)
            self.assertEqual(st["dtypes"], {"BF16": 1, "U8": 1})
            self.assertEqual(st["quantization"], "xebit4 (4-bit)")
            self.assertEqual(st["block_count"], 40)
            self.assertEqual(st["embedding_length"], 2048)
            self.assertEqual(st["context_length"], 262144)
            self.assertEqual(st["expert_count"], 256)
            self.assertEqual(st["expert_used_count"], 8)
            self.assertEqual(st["vocab_size"], 248320)
            self.assertIn("tokenizer.json", st["tokenizer_files"])

            with contextlib.redirect_stdout(io.StringIO()) as buf_txt:
                rc2 = main.main(["inspect", str(model_dir)])
            self.assertEqual(rc2, 0)
            txt = buf_txt.getvalue()
            self.assertIn("Format       : safetensors (2 shard(s), 2 tensor(s))", txt)
            self.assertIn("Architecture : qwen4exp  quant=xebit4 (4-bit)", txt)
            self.assertIn("Layers / Dim : L=40  E=2048", txt)
            self.assertIn("MoE Experts  : 256x8", txt)

            # Offline --tokenize fails honestly without calling read_gguf_meta.
            with contextlib.redirect_stderr(io.StringIO()) as err_buf:
                rc_tok = main.main(["inspect", str(model_dir), "--tokenize", "hello"])
            self.assertNotEqual(rc_tok, 0)
            self.assertIn("GGUF file", err_buf.getvalue())

    def test_inspect_rejects_missing_or_malformed_safetensors_dirs_cleanly(self):
        # 1. Empty directory (missing config.json and *.safetensors).
        empty = self.tmp / "empty_dir"
        empty.mkdir()
        with mock.patch.object(main, "read_gguf_meta", side_effect=AssertionError("must not parse dir as GGUF")):
            with contextlib.redirect_stderr(io.StringIO()) as err1:
                rc1 = main.main(["inspect", str(empty)])
            self.assertNotEqual(rc1, 0)
            self.assertIn("config.json", err1.getvalue())

            # 2. Missing shard referenced by model.safetensors.index.json.
            broken_idx = self._make_qwen4_xebit4_dir("broken_idx")
            (broken_idx / "model-00002-of-00002.safetensors").unlink()
            with contextlib.redirect_stderr(io.StringIO()) as err2:
                rc2 = main.main(["inspect", str(broken_idx)])
            self.assertNotEqual(rc2, 0)
            self.assertIn("missing", err2.getvalue().lower())

            # 3. Corrupted safetensors header length.
            corrupt = self._make_qwen4_xebit4_dir("corrupt_hdr")
            (corrupt / "model-00001-of-00002.safetensors").write_bytes((999999).to_bytes(8, "little") + b"{}")
            with contextlib.redirect_stderr(io.StringIO()) as err3:
                rc3 = main.main(["inspect", str(corrupt)])
            self.assertNotEqual(rc3, 0)
            self.assertIn("invalid header length", err3.getvalue().lower())

            # 4. Malformed config.json.
            bad_cfg = self._make_qwen4_xebit4_dir("bad_cfg")
            (bad_cfg / "config.json").write_text("{not valid json", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as err4:
                rc4 = main.main(["inspect", str(bad_cfg)])
            self.assertNotEqual(rc4, 0)
            self.assertIn("config.json", err4.getvalue())

            # 5. Unsupported safetensors architecture rejected cleanly without touching GGUF parser.
            other_arch = self._make_qwen4_xebit4_dir("unsupported_arch")
            (other_arch / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as err5:
                rc5 = main.main(["inspect", str(other_arch)])
            self.assertNotEqual(rc5, 0)
            self.assertIn("llama", err5.getvalue())

    def test_inspect_existing_gguf_file_path_intact(self):
        gguf_path = _make_synthetic_gguf(self.tmp / "tiny-qwen3.gguf", "qwen3", "Tiny Qwen3", ctx_len=8192)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = main.main(["inspect", str(gguf_path), "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertIn("gguf", payload)
        self.assertEqual(payload["gguf"]["architecture"], "qwen3")
        self.assertEqual(payload["gguf"]["context_length"], 8192)


class TestMiniCpmO55LaunchFidelity(unittest.TestCase):
    """Wave DT: MiniCPM-o 5.5 Balanced FP16 KV default, --omni sidecars, and --max-slice-nums=9."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.b70_home = self.root / "b70_home"
        self.engine_dir = self.b70_home / "engines" / "b70-universal"
        (self.engine_dir / "bin").mkdir(parents=True)
        (self.engine_dir / "serve").mkdir(parents=True)
        exe_name = "b70_engine.exe" if planner.WINDOWS else "b70_engine"
        self.engine_bin = self.engine_dir / "bin" / exe_name
        self.engine_bin.write_bytes(b"fake-b70-engine B70_VISION_PATH --mode --kv --vision --audio --tts --token2wav")
        if not planner.WINDOWS:
            self.engine_bin.chmod(0o755)
        self.server_py = self.engine_dir / "serve" / "universal_server.py"
        self.server_py.write_text(
            'ap.add_argument("--mode")\n'
            'ap.add_argument("--kv")\n'
            'ap.add_argument("--vision")\n'
            'ap.add_argument("--max-slice-nums")\n'
            'ap.add_argument("--audio")\n'
            'ap.add_argument("--tts")\n'
            'ap.add_argument("--token2wav")\n',
            encoding="utf-8",
        )
        self.model_dir = self.root / "minicpm-o-5.5"
        (self.model_dir / "vision").mkdir(parents=True)
        (self.model_dir / "audio").mkdir(parents=True)
        (self.model_dir / "tts").mkdir(parents=True)
        (self.model_dir / "token2wav-gguf").mkdir(parents=True)
        self.main_gguf = _make_synthetic_gguf(
            self.model_dir / "MiniCPM-o-5_5-Q4_K_M.gguf", "qwen35moe", "MiniCPM-o 5.5", ctx_len=131072
        )
        self.vis_gguf = self.model_dir / "vision" / "MiniCPM-o-5_5-vision-F16.gguf"
        self.vis_gguf.write_bytes(b"GGUF" + b"\x00" * 64)
        self.audio_gguf = self.model_dir / "audio" / "MiniCPM-o-5_5-audio-F16.gguf"
        self.audio_gguf.write_bytes(b"GGUF" + b"\x00" * 64)
        self.tts_gguf = self.model_dir / "tts" / "MiniCPM-o-5_5-tts-F16.gguf"
        self.tts_gguf.write_bytes(b"GGUF" + b"\x00" * 64)
        self.tts_projector_gguf = self.model_dir / "tts" / "MiniCPM-o-5_5-projector-F16.gguf"
        self.tts_projector_gguf.write_bytes(b"GGUF" + b"\x00" * 64)
        for fname in ("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf", "prompt_cache.gguf"):
            (self.model_dir / "token2wav-gguf" / fname).write_bytes(b"GGUF" + b"\x00" * 32)

        self.entry = next(e for e in catalog.built_in_catalog() if e.id == "minicpm-o-5.5")
        self.entry.local_path = str(self.main_gguf)
        self.entry.vision_path = str(self.vis_gguf)
        self.entry.size_bytes = 21166323776
        self.report = _free_b70_report([0])

    def tearDown(self):
        self._td.cleanup()

    def _plan(self, opts: planner.LaunchOptions) -> planner.LaunchPlan:
        with mock.patch.dict(os.environ, {"B70_HOME": str(self.b70_home), "B70_ENGINE_DIR": str(self.engine_dir)}):
            return planner.build_launch_plan(self.entry, opts, self.report)

    @staticmethod
    def _flag_val(cmd: list[str], flag: str) -> str | None:
        return cmd[cmd.index(flag) + 1] if flag in cmd else None

    def test_balanced_and_lossless_keep_fp16_kv_and_default_max_slice_nums_9(self):
        # 1. Balanced default MUST keep --kv f16 (NEVER silently fall back to Q8!) and --max-slice-nums 9
        p_bal = self._plan(planner.LaunchOptions(quality="balanced", use_vision="auto", cards=[0]))
        self.assertEqual(self._flag_val(p_bal.command, "--mode"), "balanced")
        self.assertEqual(self._flag_val(p_bal.command, "--kv"), "f16")
        self.assertEqual(self._flag_val(p_bal.command, "--vision"), str(self.vis_gguf.resolve()))
        self.assertEqual(self._flag_val(p_bal.command, "--max-slice-nums"), "9")
        self.assertIn("FP16 KV", p_bal.fidelity_badge)

        # 2. Lossless keeps --kv f16 and --max-slice-nums 9, and refuses --kv q8_0
        p_ll = self._plan(planner.LaunchOptions(quality="lossless", use_vision="auto", cards=[0]))
        self.assertEqual(self._flag_val(p_ll.command, "--mode"), "lossless")
        self.assertEqual(self._flag_val(p_ll.command, "--kv"), "f16")
        self.assertEqual(self._flag_val(p_ll.command, "--max-slice-nums"), "9")
        with self.assertRaises(ValueError):
            self._plan(planner.LaunchOptions(quality="lossless", kv="q8_0", use_vision="auto", cards=[0]))

        # 3. Explicit opt-in --kv q8_0 in balanced succeeds; --kv fp4 rejected
        p_q8 = self._plan(planner.LaunchOptions(quality="balanced", kv="q8_0", use_vision="auto", cards=[0]))
        self.assertEqual(self._flag_val(p_q8.command, "--kv"), "q8_0")
        with self.assertRaises(ValueError):
            self._plan(planner.LaunchOptions(quality="balanced", kv="fp4", use_vision="auto", cards=[0]))

        # 4. Non-strict --quality speed falls back to balanced with FP16 KV (never Q8!)
        p_spd = self._plan(planner.LaunchOptions(quality="speed", use_vision="auto", cards=[0]))
        self.assertEqual(self._flag_val(p_spd.command, "--mode"), "balanced")
        self.assertEqual(self._flag_val(p_spd.command, "--kv"), "f16")

    def test_omni_sidecars_max_slice_nums_override_and_fail_closed_guards(self):
        # 1. --omni attaches vision + audio + tts + token2wav + quality-first max_slice_nums=9
        p_omni = self._plan(planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]))
        self.assertEqual(self._flag_val(p_omni.command, "--kv"), "f16")
        self.assertEqual(self._flag_val(p_omni.command, "--vision"), str(self.vis_gguf.resolve()))
        self.assertEqual(self._flag_val(p_omni.command, "--max-slice-nums"), "9")
        self.assertEqual(self._flag_val(p_omni.command, "--audio"), str(self.audio_gguf.resolve()))
        self.assertEqual(self._flag_val(p_omni.command, "--tts"), str(self.tts_gguf.resolve()))
        self.assertEqual(self._flag_val(p_omni.command, "--token2wav"), str((self.model_dir / "token2wav-gguf").resolve()))
        self.assertIn("omni", p_omni.topology_label)

        # 2. Explicit opt-in --max-slice-nums 4 forwarded cleanly; out-of-range rejected
        p_s4 = self._plan(planner.LaunchOptions(quality="balanced", use_vision=True, max_slice_nums=4, cards=[0]))
        self.assertEqual(self._flag_val(p_s4.command, "--max-slice-nums"), "4")
        for bad_ms in (0, 10):
            with self.assertRaises(ValueError):
                self._plan(planner.LaunchOptions(quality="balanced", use_vision=True, max_slice_nums=bad_ms, cards=[0]))

        # 3. --omni with --no-vision or missing sidecars fails closed with actionable error
        with self.assertRaises(ValueError):
            self._plan(planner.LaunchOptions(quality="balanced", use_vision=False, use_omni=True, cards=[0]))
        self.audio_gguf.unlink()
        with self.assertRaises(ValueError) as ctx:
            self._plan(planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]))
        self.assertIn("b70 pull minicpm-o-5.5 --omni", str(ctx.exception))

    def test_cli_parser_and_opts_plumb_omni_and_max_slice_nums(self):
        parser = main.build_parser()
        args = parser.parse_args([
            "serve", "minicpm-o-5.5", "--quality", "balanced", "--omni", "--max-slice-nums", "9", "--kv", "f16",
        ])
        opts = main._opts_from_args(args)
        self.assertTrue(opts.use_omni)
        self.assertEqual(opts.max_slice_nums, 9)
        self.assertEqual(opts.kv, "f16")
        self.assertEqual(opts.quality, "balanced")

    def test_daemon_load_payload_preserves_minicpmo_kv_omni_and_max_slice_nums(self):
        from b70_cli import daemon as b70_daemon
        captured: list[planner.LaunchOptions] = []

        def _fake_build(entry, opts, report=None, free_cards=None):
            captured.append(opts)
            return self._plan(opts)

        ctrl = b70_daemon.DaemonController("127.0.0.1", 8001)
        fake_handle = mock.Mock()
        fake_handle.plan = self._plan(planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]))
        fake_handle.started_at = 0.0
        fake_handle.base_url.return_value = "http://127.0.0.1:18199"
        fake_handle.ctxkeeper_url.return_value = None
        fake_handle.process.pid = 4242
        fake_handle.log_path = self.b70_home / "worker.log"
        fake_handle.health_details = {}
        with (
            mock.patch.dict(os.environ, {"B70_HOME": str(self.b70_home), "B70_ENGINE_DIR": str(self.engine_dir)}),
            mock.patch.object(b70_daemon, "run_doctor", return_value=self.report),
            mock.patch.object(b70_daemon, "discover_models", return_value=[self.entry]),
            mock.patch.object(b70_daemon, "resolve_model", return_value=self.entry),
            mock.patch.object(b70_daemon, "pick_free_port", return_value=18199),
            mock.patch.object(b70_daemon, "build_launch_plan", side_effect=_fake_build),
            mock.patch.object(b70_daemon, "start_worker", return_value=fake_handle),
        ):
            ctrl.load_model({
                "model": "minicpm-o-5.5",
                "quality": "balanced",
                "kv": "f16",
                "use_vision": "auto",
                "use_omni": True,
                "max_slice_nums": 9,
                "cards": [0],
            })
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].kv, "f16")
        self.assertTrue(captured[0].use_omni)
        self.assertEqual(captured[0].max_slice_nums, 9)
        self.assertEqual(captured[0].quality, "balanced")

    def test_issue800_omni_preflight_exact_sidecars_and_implicit_pull(self):
        # 1. Server flag matrix: omitting ANY of --audio, --tts, --token2wav fails closed (never silently drops).
        full_flags = ["--mode", "--kv", "--vision", "--max-slice-nums", "--audio", "--tts", "--token2wav"]
        orig_srv = self.server_py.read_text(encoding="utf-8")
        try:
            for omit in ("--audio", "--tts", "--token2wav"):
                self.server_py.write_text(
                    "".join(f'ap.add_argument("{f}")\n' for f in full_flags if f != omit),
                    encoding="utf-8",
                )
                with self.subTest(omit_server_flag=omit), self.assertRaisesRegex(ValueError, f"does not support {omit} for --omni"):
                    self._plan(planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]))
        finally:
            self.server_py.write_text(orig_srv, encoding="utf-8")

        # 2. Engine binary capability matrix (ELF/PE): missing any omni engine marker fails closed before launch.
        orig_bin = self.engine_bin.read_bytes()
        try:
            hdr = b"MZ\x00\x00" if planner.WINDOWS else b"\x7fELF\x02\x01\x01\x00"
            for omit_name, keep_blob in (
                ("MiniCPM-o audio", b"B70_QWEN35_TTS_PATH B70_QWEN35_TOKEN2WAV_DIR"),
                ("MiniCPM-o TTS", b"B70_QWEN35_AUDIO_PATH B70_QWEN35_TOKEN2WAV_DIR"),
                ("MiniCPM-o token2wav", b"B70_QWEN35_AUDIO_PATH B70_QWEN35_TTS_PATH"),
            ):
                self.engine_bin.write_bytes(hdr + keep_blob)
                with self.subTest(omit_engine=omit_name), self.assertRaisesRegex(ValueError, f"lacks {omit_name}"):
                    self._plan(planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]))
        finally:
            self.engine_bin.write_bytes(orig_bin)

        # 3. Exact canonical TTS + companion projector: projector-only MUST fail closed (never passed as --tts!).
        tts_bytes = self.tts_gguf.read_bytes()
        proj_bytes = self.tts_projector_gguf.read_bytes()
        try:
            self.tts_gguf.unlink()
            with self.assertRaisesRegex(ValueError, r"requires local tts sidecars.*b70 pull minicpm-o-5\.5 --omni"):
                self._plan(planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]))
            self.tts_gguf.write_bytes(tts_bytes)
            self.tts_projector_gguf.unlink()
            with self.assertRaisesRegex(ValueError, r"requires local tts_projector sidecars.*b70 pull minicpm-o-5\.5 --omni"):
                self._plan(planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]))
        finally:
            if not self.tts_gguf.is_file():
                self.tts_gguf.write_bytes(tts_bytes)
            if not self.tts_projector_gguf.is_file():
                self.tts_projector_gguf.write_bytes(proj_bytes)

        # 4. Complete flat layout (all sidecars directly beside main GGUF) succeeds identically to subdir layout.
        flat_dir = self.root / "minicpm-o-5.5-flat"
        flat_dir.mkdir()
        flat_main = _make_synthetic_gguf(flat_dir / "MiniCPM-o-5_5-Q4_K_M.gguf", "qwen35moe", "MiniCPM-o 5.5", ctx_len=131072)
        flat_vis = flat_dir / "MiniCPM-o-5_5-vision-F16.gguf"
        flat_vis.write_bytes(b"GGUF" + b"\x00" * 64)
        flat_aud = flat_dir / "MiniCPM-o-5_5-audio-F16.gguf"
        flat_aud.write_bytes(b"GGUF" + b"\x00" * 64)
        flat_tts = flat_dir / "MiniCPM-o-5_5-tts-F16.gguf"
        flat_tts.write_bytes(b"GGUF" + b"\x00" * 64)
        (flat_dir / "MiniCPM-o-5_5-projector-F16.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
        for fname in ("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf", "prompt_cache.gguf"):
            (flat_dir / fname).write_bytes(b"GGUF" + b"\x00" * 32)
        flat_entry = next(e for e in catalog.built_in_catalog() if e.id == "minicpm-o-5.5")
        flat_entry.local_path = str(flat_main)
        flat_entry.vision_path = str(flat_vis)
        with mock.patch.dict(os.environ, {"B70_HOME": str(self.b70_home), "B70_ENGINE_DIR": str(self.engine_dir)}):
            p_flat = planner.build_launch_plan(
                flat_entry, planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]), self.report
            )
        self.assertEqual(self._flag_val(p_flat.command, "--audio"), str(flat_aud.resolve()))
        self.assertEqual(self._flag_val(p_flat.command, "--tts"), str(flat_tts.resolve()))
        self.assertEqual(self._flag_val(p_flat.command, "--token2wav"), str(flat_dir.resolve()))

        # 5. Text-only (--no-vision) and vision-only controls succeed without omni towers.
        p_txt = self._plan(planner.LaunchOptions(quality="balanced", use_vision=False, cards=[0]))
        self.assertNotIn("--vision", p_txt.command)
        self.assertNotIn("--audio", p_txt.command)
        self.assertEqual(self._flag_val(p_txt.command, "--kv"), "f16")

        # 6. Implicit pull (_ensure_model_present): fresh non-TTY shows full omni size & --omni hint; --yes pulls all towers;
        #    local partial stays offline (zero network download).
        fresh = next(e for e in catalog.built_in_catalog() if e.id == "minicpm-o-5.5")
        fresh.local_path = None
        omni_opts = planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0])
        with (
            mock.patch.object(main, "resolve_model", return_value=fresh),
            mock.patch.object(sys.stdin, "isatty", return_value=False),
            self.assertRaises(FileNotFoundError) as ntty_ctx,
        ):
            main._ensure_model_present("minicpm-o-5.5", yes=False, opts=omni_opts)
        self.assertIn("23.0 GiB", str(ntty_ctx.exception))
        self.assertIn("b70 pull minicpm-o-5.5 --omni", str(ntty_ctx.exception))

        with (
            mock.patch.object(main, "resolve_model", return_value=fresh),
            mock.patch.object(main, "pull_model", return_value=fresh) as mock_pull,
        ):
            main._ensure_model_present("minicpm-o-5.5", yes=True, opts=omni_opts)
        mock_pull.assert_called_once()
        _, pull_kw = mock_pull.call_args
        self.assertTrue(pull_kw.get("include_vision"))
        self.assertTrue(pull_kw.get("include_audio"))
        self.assertTrue(pull_kw.get("include_tts"))

        partial = next(e for e in catalog.built_in_catalog() if e.id == "minicpm-o-5.5")
        partial.local_path = str(self.main_gguf)
        with (
            mock.patch.object(main, "resolve_model", return_value=partial),
            mock.patch.object(main, "require_runtime"),
            mock.patch.object(main, "pull_model") as mock_pull_partial,
        ):
            res_partial = main._ensure_model_present("minicpm-o-5.5", yes=True, opts=omni_opts)
        self.assertIs(res_partial, partial)
        mock_pull_partial.assert_not_called()


class TestDaemonLfm2MoeDsparkSpec(unittest.TestCase):
    """Wave FV: b70d forwards --spec cleanly on lfm2moe --draft and rejects invalid depths before stopping active slots."""

    def test_daemon_forwards_spec_on_lfm2moe_dspark_and_validates_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            main_gguf = _make_synthetic_gguf(root / "LFM2.5-24B-A2B-Q8_0.gguf", "lfm2moe", "LFM2.5-24B-A2B", ctx_len=32768)
            draft_gguf = root / "LFM2.5-24B-A2B-DSpark-F16.gguf"
            draft_gguf.write_bytes(b"GGUF" + b"\x00" * 64)
            engine_dir = root / "engine"
            (engine_dir / "bin").mkdir(parents=True)
            (engine_dir / "serve").mkdir(parents=True)
            engine_bin = engine_dir / "bin" / ("b70_engine.exe" if planner.WINDOWS else "b70_engine")
            engine_bin.write_bytes(b"b70_engine lfm2moe --draft --spec")
            server_py = engine_dir / "serve" / "universal_server.py"
            server_py.write_text(
                'p.add_argument("--mode")\np.add_argument("--draft")\np.add_argument("--spec")\n'
                'p.add_argument("--replicas")\np.add_argument("--replica-cards")\n',
                encoding="utf-8",
            )

            fake_doc = _free_b70_report([0])
            with mock.patch.dict(os.environ, {"B70_HOME": str(root / "home"), "B70_ENGINE_DIR": str(engine_dir)}), \
                    mock.patch.object(planner, "_universal_bundle", return_value=engine_dir), \
                    mock.patch.object(daemon, "run_doctor", return_value=fake_doc), \
                    mock.patch.object(daemon, "stop_worker") as mock_stop, \
                    mock.patch.object(daemon, "start_worker") as mock_start:
                def _fake_start(plan, **_kw):
                    h = mock.MagicMock()
                    h.plan = plan
                    h.base_url.return_value = "http://127.0.0.1:18190"
                    h.ctxkeeper_url.return_value = None
                    h.process.pid = 7170
                    h.log_path = root / "lfm25.log"
                    h.started_at = 0.0
                    h.observed_spec_kind = "dspark"
                    h.observed_spec_depth = 5
                    h.confirmed_fidelity_badge = plan.fidelity_badge
                    return h
                mock_start.side_effect = _fake_start

                ctrl = daemon.DaemonController("127.0.0.1", 8080)
                ctrl.load_model({
                    "model": str(main_gguf),
                    "draft": str(draft_gguf),
                    "spec": 5,
                    "quality": "balanced",
                    "cards": [0],
                })
                spawned_cmd = mock_start.call_args.args[0].command
                self.assertIn("--draft", spawned_cmd)
                self.assertEqual(spawned_cmd[spawned_cmd.index("--draft") + 1], str(draft_gguf.resolve()))
                self.assertIn("--spec", spawned_cmd)
                self.assertEqual(spawned_cmd[spawned_cmd.index("--spec") + 1], "5")

                # Invalid lfm2moe depths (0 or 8) or --spec without --draft must fail BEFORE stopping the active slot.
                for bad_payload in (
                    {"model": str(main_gguf), "draft": str(draft_gguf), "spec": 0, "quality": "balanced"},
                    {"model": str(main_gguf), "draft": str(draft_gguf), "spec": 8, "quality": "balanced"},
                    {"model": str(main_gguf), "spec": 5, "quality": "balanced"},
                    {"model": str(main_gguf), "lookup": 3, "spec": 0, "quality": "balanced"},
                ):
                    with self.subTest(bad_payload=bad_payload), self.assertRaises(ValueError):
                        ctrl.load_model(bad_payload)
                mock_stop.assert_not_called()
                self.assertEqual(len(ctrl.slots), 1)

    def test_daemon_deepseek_lookup_with_spec_zero_parity_and_guards(self):
        """#814: b70d allows DeepSeek --lookup N --spec 0 (lookup-only parity with plan/run), rejects invalid/non-DeepSeek combos before stopping active slots."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            main_gguf = _make_synthetic_gguf(root / "DeepSeek-V4.1-Flash-1214-Q4_K_M-00001-of-00001.gguf", "deepseek41", "DeepSeek-V4.1-Flash", ctx_len=65536)
            dspark_gguf = root / "DSpark-V4.1-Flash-Q8_0.gguf"
            dspark_gguf.write_bytes(b"GGUF" + b"\x00" * 64)
            engine_dir = root / "engine"
            (engine_dir / "bin").mkdir(parents=True)
            (engine_dir / "serve").mkdir(parents=True)
            engine_bin = engine_dir / "bin" / ("b70_engine.exe" if planner.WINDOWS else "b70_engine")
            engine_bin.write_bytes(
                b"b70_engine deepseek41 --draft --spec --lookup --prompt-lookup 0..5 on deepseek41 --ep --kv fp4"
            )
            server_py = engine_dir / "serve" / "universal_server.py"
            server_py.write_text(
                'DEEPSEEK41_LOOKUP_MAX = 5\n'
                'p.add_argument("--mode")\np.add_argument("--draft")\np.add_argument("--spec")\n'
                'p.add_argument("--lookup")\np.add_argument("--replicas")\np.add_argument("--replica-cards")\n'
                'p.add_argument("--kv")\n',
                encoding="utf-8",
            )

            six_cards = _free_b70_report([0, 1, 2, 3, 4, 5])
            ds_entry = catalog.resolve_model(str(main_gguf))
            ds_entry.drafter_path = str(dspark_gguf)

            def _extract_spec_flags(cmd: list[str]) -> tuple[str | None, bool, bool]:
                lk = cmd[cmd.index("--lookup") + 1] if "--lookup" in cmd else None
                return lk, ("--draft" in cmd), ("--spec" in cmd)

            with mock.patch.dict(os.environ, {"B70_HOME": str(root / "home"), "B70_ENGINE_DIR": str(engine_dir)}), \
                    mock.patch.object(planner, "_universal_bundle", return_value=engine_dir), \
                    mock.patch.object(daemon, "resolve_model", return_value=ds_entry), \
                    mock.patch.object(daemon, "run_doctor", return_value=six_cards), \
                    mock.patch.object(daemon, "stop_worker") as mock_stop, \
                    mock.patch.object(daemon, "start_worker") as mock_start:
                def _fake_start(plan, **_kw):
                    h = mock.MagicMock()
                    h.plan = plan
                    h.base_url.return_value = "http://127.0.0.1:18195"
                    h.ctxkeeper_url.return_value = None
                    h.process.pid = 7270
                    h.log_path = root / "dsv41.log"
                    h.started_at = 0.0
                    h.observed_spec_kind = "lookup" if "--lookup" in plan.command else None
                    h.observed_spec_depth = 3 if "--lookup" in plan.command else None
                    h.confirmed_fidelity_badge = plan.fidelity_badge
                    return h
                mock_start.side_effect = _fake_start

                # 1. Direct plan vs daemon initial load vs switch/load parity for --lookup 3 --spec 0
                direct_plan = planner.build_launch_plan(
                    ds_entry,
                    planner.LaunchOptions(quality="balanced", cards=[0, 1, 2, 3, 4, 5], lookup=3, spec=0),
                    six_cards,
                )
                self.assertEqual(_extract_spec_flags(direct_plan.command), ("3", False, False))

                ctrl = daemon.DaemonController("127.0.0.1", 8080)
                ctrl.load_model({"model": str(main_gguf), "quality": "balanced", "cards": [0, 1, 2, 3, 4, 5], "lookup": 3, "spec": 0})
                init_cmd = mock_start.call_args.args[0].command
                self.assertEqual(_extract_spec_flags(init_cmd), ("3", False, False))

                # Omitted spec with --lookup 3 matches too
                ctrl.load_model({"model": str(main_gguf), "quality": "balanced", "cards": [0, 1, 2, 3, 4, 5], "lookup": 3})
                omitted_cmd = mock_start.call_args.args[0].command
                self.assertEqual(_extract_spec_flags(omitted_cmd), ("3", False, False))

                # --lookup 0 with --spec 0 runs plain target cleanly (#477, #494)
                ctrl.load_model({"model": str(main_gguf), "quality": "balanced", "cards": [0, 1, 2, 3, 4, 5], "lookup": 0, "spec": 0})
                plain_cmd = mock_start.call_args.args[0].command
                self.assertEqual(_extract_spec_flags(plain_cmd), ("0", False, False))

                # Switch back to --lookup 3 --spec 0
                ctrl.load_model({"model": str(main_gguf), "quality": "balanced", "cards": [0, 1, 2, 3, 4, 5], "lookup": 3, "spec": 0})
                mock_stop.reset_mock()

                # 2. Invalid positive/boolean/string depths, explicit draft, and dflash conflicts fail BEFORE stopping active slot
                for bad_payload in (
                    {"model": str(main_gguf), "quality": "balanced", "lookup": 3, "spec": 2},
                    {"model": str(main_gguf), "quality": "balanced", "lookup": 3, "spec": True},
                    {"model": str(main_gguf), "quality": "balanced", "lookup": 3, "spec": "0"},
                    {"model": str(main_gguf), "quality": "balanced", "lookup": 3, "spec": 0, "draft": str(dspark_gguf)},
                    {"model": str(main_gguf), "quality": "balanced", "lookup": 3, "spec": 0, "dflash": "dblaze"},
                    {"model": str(main_gguf), "quality": "balanced", "lookup": 3, "spec": 0, "dflash_spec": 4},
                ):
                    with self.subTest(bad_deepseek_payload=bad_payload), self.assertRaises(ValueError):
                        ctrl.load_model(bad_payload)
                mock_stop.assert_not_called()
                self.assertEqual(len(ctrl.slots), 1)

                # 3. Old bundle lacking --lookup still refuses --lookup 3 --spec 0 without stopping active slot
                orig_bin = engine_bin.read_bytes()
                try:
                    engine_bin.write_bytes(b"b70_engine deepseek41 --draft --spec --ep --kv fp4")
                    with self.assertRaisesRegex(ValueError, "lookup"):
                        ctrl.load_model({"model": str(main_gguf), "quality": "balanced", "cards": [0, 1, 2, 3, 4, 5], "lookup": 3, "spec": 0})
                    mock_stop.assert_not_called()
                finally:
                    engine_bin.write_bytes(orig_bin)

            # 4. Implicit-pull path (_ensure_model_present) skips downloading unused draft when --lookup 3 --spec 0 is set
            with mock.patch.object(main, "resolve_model", return_value=ds_entry), \
                    mock.patch.object(main, "require_runtime"), \
                    mock.patch.object(main, "pull_model") as mock_pull:
                found = main._ensure_model_present(
                    "deepseek-v4.1-flash-1214",
                    yes=True,
                    opts=planner.LaunchOptions(quality="balanced", lookup=3, spec=0),
                )
                self.assertIs(found, ds_entry)
                mock_pull.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
