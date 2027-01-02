"""Unit tests for Ajax-9B, Agent-Venus-35BA3B, Agnes-3.1-Flash catalog entries and auto-LoRA."""
from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from b70_cli import catalog, daemon, downloader, gguf, main, planner
from test_b70 import _free_b70_report, _make_synthetic_gguf

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class TestNewCatalogPins(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(catalog, "get_model_search_dirs", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_ajax9b_pins_aliases_and_roles(self):
        for alias in ("ajax-9b", "pewdiepie", "PewDiePie", "pewdsiepie", "ajax", " AJAX "):
            with self.subTest(alias=alias):
                self.assertEqual(catalog.resolve_model(alias).id, "ajax-9b")
        for alias in ("ajax-9b-q8", "ajax-q8", "ajax-9b-q8-0"):
            with self.subTest(alias=alias):
                self.assertEqual(catalog.resolve_model(alias).id, "ajax-9b-q8")

        rev = "9b5d7f1e836ebf8c3d1061264aedfb482ced73ed"
        expected = {
            "ajax-base-Q4_K_M.gguf": (5780098720, "0484bdb9ce47c5ffc3f2bdee86c1a7a6a91ae3b31a1563baf73d707160b63723"),
            "ajax-base-Q8_0.gguf": (9786068640, "b3fea3baa3442cb3480754d34107311e7f7649445f8628d25a8ea4db319bafe9"),
            "ajax-adapter-f32.gguf": (346260896, "9829109f27c7cd01a9ab11e3e9a1a4d8ed1b000d776d373aad05aec43428184f"),
            "mmproj-ajax-f16.gguf": (918165440, "c8cdf77cfff9640da21570a7cd9a520eba6385d38f4fd825a3b1a9c6dde16ec9"),
        }
        for mid, main_name in (("ajax-9b", "ajax-base-Q4_K_M.gguf"), ("ajax-9b-q8", "ajax-base-Q8_0.gguf")):
            e = catalog.resolve_model(mid)
            self.assertEqual((e.tier, e.engine, e.architecture, e.min_b70_cards), (1, "b70-universal", "qwen35", 1))
            self.assertEqual(e.hf_repo, "pewdsiepie/Ajax-9B-GGUF")
            self.assertEqual(e.size_bytes, expected[main_name][0])
            by_role = {f.role: f for f in e.files}
            self.assertEqual(set(by_role.keys()), {"main", "lora", "vision"})
            self.assertEqual(by_role["main"].filename, main_name)
            self.assertEqual(by_role["lora"].filename, "ajax-adapter-f32.gguf")
            self.assertEqual(by_role["lora"].default_scale, 1.0)
            self.assertEqual(by_role["vision"].filename, "mmproj-ajax-f16.gguf")
            for spec in e.files:
                self.assertEqual(spec.revision, rev)
                self.assertEqual((spec.bytes_size, spec.sha256), expected[spec.filename])

    def test_agent_venus_and_agnes_pins(self):
        venus_expected = {
            "agent-venus-35ba3b-q4-k-m": (
                "Agent-Venus-35BA3B-Q4_K_M.gguf", 35184587584,
                "874cf2eb5d62506f8e6233d2efe3e75aed4f3a9a8c1f15cffe31d85cdc26191e",
            ),
            "agent-venus-35ba3b-q4-k-xl": (
                "Agent-Venus-35BA3B-Q4_K_XL.gguf", 38799422272,
                "6e402ff33e053c70b787d3d05693a04eb8e57c6b8d11937ebcbbb4cadefad649",
            ),
            "agent-venus-35ba3b-q5-k-xl": (
                "Agent-Venus-35BA3B-Q5_K_XL.gguf", 41918952768,
                "70a1accf5b3f47493371362f30adf575d986dcdfccef5967c04b38529075e2e2",
            ),
            "agent-venus-35ba3b-q6-k-xl": (
                "Agent-Venus-35BA3B-Q6_K_XL.gguf", 44531315520,
                "e14ed2bf63f49eb6e51d553bf0dafa476442091a71518aefe64974a721596a42",
            ),
            "agent-venus-35ba3b-q8-0": (
                "Agent-Venus-35BA3B-Q8_0.gguf", 59993232192,
                "4e23def09bff94e695bd7d6b34e91086ec889d9b7b3b529aa3e2714bd739c78a",
            ),
        }
        self.assertEqual(catalog.resolve_model("venus").id, "agent-venus-35ba3b-q4-k-m")
        self.assertEqual(catalog.resolve_model("agent-venus-35ba3b").id, "agent-venus-35ba3b-q4-k-m")
        for mid, (fname, size, sha) in venus_expected.items():
            with self.subTest(model=mid):
                e = catalog.resolve_model(mid)
                self.assertEqual((e.tier, e.engine, e.architecture), (1, "b70-universal", "qwen4exp"))
                self.assertEqual(e.hf_repo, "netprojects/Agent-Venus-35BA3B-GGUF")
                self.assertEqual(e.size_bytes, size)
                self.assertEqual(e.files[0].filename, fname)
                self.assertEqual(e.files[0].revision, "7288739da16fdf3704f75194a76f53bc1e3b1c7c")
                self.assertEqual(e.files[0].sha256, sha)
                self.assertEqual(e.files[1].role, "vision")
                self.assertEqual(e.files[1].filename, "mmproj-Agent-Venus-35BA3B-BF16.gguf")
                self.assertEqual(e.files[1].bytes_size, 902822592)
                self.assertEqual(e.files[1].sha256, "7b55a9bf58096182e6c3bf2dc0a203895fed306e48657c67e492c67eba086742")

        agnes_expected = {
            "agnes-3.1-flash-iq2-s": (
                "Agnes-3.1-Flash-IQ2_S.gguf", 26673311072,
                "5f9541735b44a1befd7c1b0428eb730f9ee2f09289339ba9348e5db9e6bbcf7d",
            ),
            "agnes-3.1-flash-iq4-xs": (
                "Agnes-3.1-Flash-IQ4_XS.gguf", 35778882912,
                "e04507eab31b829b876e29d408af94ad76295edbf31cb4f303adc8ad1324e23e",
            ),
            "agnes-3.1-flash-q4-k-m": (
                "Agnes-3.1-Flash-Q4_K_M.gguf", 38742420832,
                "061654ce221a73874615d5ede66f7c393c60d05d060743d656fd8f16dec060ed",
            ),
            "agnes-3.1-flash-q8-0": (
                "Agnes-3.1-Flash-Q8_0.gguf", 67233033344,
                "ee6488670adb02d682181398a62e8f6eb3728f4c007466b6c21aead1b2c9cd4e",
            ),
        }
        self.assertEqual(catalog.resolve_model("agnes").id, "agnes-3.1-flash-iq2-s")
        self.assertEqual(catalog.resolve_model("agnes-3.1-flash").id, "agnes-3.1-flash-iq2-s")
        for mid, (fname, size, sha) in agnes_expected.items():
            with self.subTest(model=mid):
                e = catalog.resolve_model(mid)
                self.assertEqual((e.tier, e.engine, e.architecture), (1, "b70-universal", "qwen4exp"))
                self.assertEqual(e.hf_repo, "Preyazz/Agnes-3.1-Flash-GGUF")
                self.assertEqual(e.size_bytes, size)
                self.assertEqual(e.files[0].filename, fname)
                self.assertEqual(e.files[0].revision, "8346791a749fdf9c5fc7b2cf7b7f92a0b287c981")
                self.assertEqual(e.files[0].sha256, sha)
                self.assertEqual(e.files[1].role, "vision")
                self.assertEqual(e.files[1].filename, "mmproj-Agnes-3.1-Flash-BF16.gguf")
                self.assertEqual(e.files[1].bytes_size, 902822272)
                self.assertEqual(e.files[1].sha256, "166d38a51e8d3d1814a183eac8156010f770f675dd1294c9f3669b54b7775c85")

        for e in catalog.built_in_catalog():
            if e.id.startswith(("ajax-9b", "agent-venus-", "agnes-3.1-flash-")):
                for spec in e.files:
                    self.assertRegex(spec.revision, HEX40_RE)
                    self.assertRegex(spec.sha256, HEX64_RE)
                    self.assertGreater(spec.bytes_size, 0)


class TestLoraDiscoveryAndAutoAttach(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.models = self.root / "models"
        self.models.mkdir()
        self.server_py = self.root / "serve" / "universal_server.py"
        self.server_py.parent.mkdir(parents=True)
        flags = ("--mode", "--draft", "--mtp", "--slots", "--lora", "--kv", "--ctx")
        self.server_py.write_text("\n".join(f"ap.add_argument('{f}')" for f in flags), encoding="utf-8")
        (self.root / "bin").mkdir()
        (self.root / "bin" / ("b70_engine.exe" if os.name == "nt" else "b70_engine")).write_bytes(b"")
        stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": str(self.root)}))
        stack.enter_context(mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.models]))
        stack.enter_context(mock.patch.object(planner, "get_model_search_dirs", return_value=[self.models]))
        stack.enter_context(mock.patch.object(planner, "find_installed_universal_engine", return_value=self.root))
        stack.enter_context(mock.patch.object(planner, "build_sycl_env", return_value={}))
        stack.enter_context(mock.patch.object(planner, "_preflight_universal_bundle"))

    def test_discovery_sidecars_and_auxiliary_guard(self):
        self.assertIn("lora", catalog._COMPANION_ROLES)
        self.assertTrue(gguf.is_auxiliary_gguf("ajax-adapter-f32.gguf"))
        self.assertTrue(gguf.is_auxiliary_gguf("my-model-lora.gguf"))
        self.assertTrue(gguf.is_auxiliary_gguf("lora-f16.gguf"))
        self.assertFalse(gguf.is_auxiliary_gguf("my-adaptive-9b-Q4_K_M.gguf"))
        self.assertFalse(gguf.is_auxiliary_gguf("ajax-base-Q4_K_M.gguf"))

        repo_dir = self.models / "pewdsiepie--Ajax-9B-GGUF"
        repo_dir.mkdir()
        main_gguf = _make_synthetic_gguf(repo_dir / "ajax-base-Q4_K_M.gguf", "qwen35", "Ajax-9B")
        adapter = _make_synthetic_gguf(repo_dir / "ajax-adapter-f32.gguf", "qwen35", "Ajax-LoRA")
        mmproj = _make_synthetic_gguf(repo_dir / "mmproj-ajax-f16.gguf", "clip", "Ajax-Vision")
        unrelated = _make_synthetic_gguf(self.models / "my-adaptive-9b-Q4_K_M.gguf", "qwen35", "Adaptive")

        entries = catalog.discover_models(extra_dirs=[self.models])
        installed = {e.id: e for e in entries if e.local_path}
        self.assertEqual(set(installed.keys()), {"ajax-9b", "my-adaptive-9b-q4-k-m"})
        q4 = installed["ajax-9b"]
        self.assertEqual(q4.lora_path, str(adapter))
        self.assertEqual(q4.vision_path, str(mmproj))
        self.assertIsNone(q4.drafter_path)
        self.assertEqual(catalog.entry_to_dict(q4)["lora_path"], str(adapter))

        # Direct local GGUF resolution also populates lora_path.
        direct = catalog.resolve_model(str(main_gguf))
        self.assertEqual(direct.lora_path, str(adapter))

        # Partial download hides adapter and mmproj from standalone discovery.
        main_gguf.unlink()
        (repo_dir / "ajax-base-Q4_K_M.gguf.part").write_bytes(b"partial")
        entries_partial = catalog.discover_models(extra_dirs=[self.models])
        installed_partial = {e.id: e for e in entries_partial if e.local_path}
        self.assertEqual(set(installed_partial.keys()), {"my-adaptive-9b-q4-k-m"})
        self.assertEqual(installed_partial["my-adaptive-9b-q4-k-m"].local_path, str(unrelated))

    def test_pull_selects_lora_by_default_and_fails_closed(self):
        entry = catalog.resolve_model("ajax-9b")
        self.assertEqual(
            [f.filename for f in downloader.selected_model_files(entry)],
            ["ajax-base-Q4_K_M.gguf", "ajax-adapter-f32.gguf"],
        )
        self.assertEqual(
            [f.filename for f in downloader.selected_model_files(entry, include_vision=True)],
            ["ajax-base-Q4_K_M.gguf", "ajax-adapter-f32.gguf", "mmproj-ajax-f16.gguf"],
        )
        self.assertEqual(
            [f.filename for f in downloader.selected_model_files(entry, include_lora=False)],
            ["ajax-base-Q4_K_M.gguf"],
        )

        with (
            contextlib.redirect_stderr(io.StringIO()),
            mock.patch.object(downloader, "download_file", side_effect=lambda url, dest, **_kw: dest.write_bytes(b"ok")),
        ):
            pulled = downloader.pull_model(entry, models_dir=self.models, include_engine=False)
            self.assertEqual(pulled.lora_path, str(self.models / "pewdsiepie--Ajax-9B-GGUF" / "ajax-adapter-f32.gguf"))

        def _fail_adapter(url, dest, **_kw):
            if dest.name == "ajax-adapter-f32.gguf":
                raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)
            dest.write_bytes(b"ok")

        fresh = catalog.resolve_model("ajax-9b-q8")
        with (
            contextlib.redirect_stderr(io.StringIO()),
            mock.patch.object(downloader, "download_file", side_effect=_fail_adapter),
            self.assertRaises(urllib.error.HTTPError),
        ):
            downloader.pull_model(fresh, models_dir=self.models, include_engine=False)

    def test_auto_attach_lossless_kv_override_and_fail_closed(self):
        repo_dir = self.models / "pewdsiepie--Ajax-9B-GGUF"
        repo_dir.mkdir()
        main_gguf = _make_synthetic_gguf(repo_dir / "ajax-base-Q4_K_M.gguf", "qwen35", "Ajax-9B")
        adapter = _make_synthetic_gguf(repo_dir / "ajax-adapter-f32.gguf", "qwen35", "Ajax-LoRA")

        entry = catalog.resolve_model("ajax-9b")
        self.assertEqual(entry.local_path, str(main_gguf))
        self.assertEqual(entry.lora_path, str(adapter))

        # Default launch: lossless f16 KV + auto-attached mandatory LoRA.
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(cards=[0]), free_cards=[0])
        self.assertEqual(plan.effective_quality, "lossless")
        self.assertEqual(plan.command[plan.command.index("--kv") + 1], "f16")
        self.assertEqual(plan.lora, [f"{adapter.resolve()}:1.0"])
        self.assertEqual(plan.command[plan.command.index("--lora") + 1], f"{adapter.resolve()}:1.0")

        # Explicit --lora overrides without double-attaching.
        custom = _make_synthetic_gguf(self.models / "custom.gguf", "qwen35", "Custom")
        plan_override = planner.build_launch_plan(
            entry, planner.LaunchOptions(cards=[0], lora=[f"{custom}:0.5"]), free_cards=[0],
        )
        self.assertEqual(plan_override.lora, [f"{custom}:0.5"])

        # Missing or empty declared adapter fails closed unless --no-lora.
        adapter.unlink()
        entry_missing = catalog.resolve_model("ajax-9b")
        with self.assertRaisesRegex(FileNotFoundError, r"ajax-adapter-f32\.gguf.*--no-lora"):
            planner.build_launch_plan(entry_missing, planner.LaunchOptions(cards=[0]), free_cards=[0])
        plan_nolora = planner.build_launch_plan(
            entry_missing, planner.LaunchOptions(cards=[0], use_lora=False), free_cards=[0],
        )
        self.assertEqual(plan_nolora.lora, [])
        self.assertNotIn("--lora", plan_nolora.command)

        adapter.write_bytes(b"")
        entry_empty = catalog.resolve_model("ajax-9b")
        with self.assertRaisesRegex(FileNotFoundError, r"missing or empty"):
            planner.build_launch_plan(entry_empty, planner.LaunchOptions(cards=[0]), free_cards=[0])

        # --no-lora + explicit --lora rejected.
        with self.assertRaisesRegex(ValueError, "cannot be combined with --no-lora"):
            planner.build_launch_plan(
                entry_empty, planner.LaunchOptions(cards=[0], lora=[f"{custom}:1.0"], use_lora=False), free_cards=[0],
            )

        # CLI -> daemon -> respawn forwarding.
        parser = main.build_parser()
        self.assertFalse(main._opts_from_args(parser.parse_args(["run", "ajax-9b", "--no-lora"])).use_lora)
        with self.assertRaisesRegex(ValueError, "initial model"):
            main.cmd_serve(parser.parse_args(["serve", "--no-lora"]))
        with self.assertRaisesRegex(ValueError, "cannot be combined with --no-lora"):
            main.cmd_serve(parser.parse_args(["serve", "ajax-9b", "--no-lora", "--lora", "/tmp/a.gguf"]))

        adapter.write_bytes(b"gguf-data")
        entry_ok = catalog.resolve_model("ajax-9b")
        with (
            mock.patch.object(main, "_ensure_model_present", return_value=entry_ok),
            mock.patch.object(main, "run_daemon", return_value=0) as run_d,
        ):
            self.assertEqual(main.cmd_serve(parser.parse_args(["serve", "ajax-9b", "--no-lora"])), 0)
            self.assertFalse(run_d.call_args.kwargs["initial_load"]["use_lora"])
            self.assertNotIn("lora", run_d.call_args.kwargs["initial_load"])

        with (
            mock.patch.object(main, "_ensure_model_present", return_value=entry_ok),
            mock.patch.object(main.subprocess, "Popen") as popen,
            mock.patch.object(main, "_http_json", return_value={"daemon": {}, "active": {"model": "ajax-9b", "backend": "b70-universal", "topology": "1xB70", "fidelity_badge": "LOSSLESS"}}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            popen.return_value.poll.return_value = None
            self.assertEqual(main.cmd_serve(parser.parse_args(["serve", "ajax-9b", "-d", "--no-lora"])), 0)
            self.assertIn("--no-lora", popen.call_args.args[0])

        with mock.patch.object(main, "_http_json", return_value={"slots": [{"slot": "ajax-9b", "model": "ajax-9b", "backend": "b70-universal", "topology": "1xB70", "fidelity_badge": "LOSSLESS"}]}) as post:
            main.cmd_switch(parser.parse_args(["switch", "ajax-9b", "--no-lora"]))
            self.assertFalse(post.call_args.kwargs["payload"]["use_lora"])

        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        captured = {}

        def _fake_start(plan, **_kw):
            captured["plan"] = plan
            h = mock.Mock(plan=plan, alive=True, started_at=0.0)
            h.base_url.return_value = "http://127.0.0.1:18889"
            h.ctxkeeper_url.return_value = None
            h.process.pid = 5678
            h.log_path = self.root / "w.log"
            return h

        with (
            mock.patch.object(daemon, "resolve_model", return_value=entry_ok),
            mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0])),
            mock.patch.object(daemon, "start_worker", side_effect=_fake_start),
        ):
            st = ctrl.load_model({"model": "ajax-9b", "use_lora": True})
            self.assertEqual(captured["plan"].lora, [f"{adapter.resolve()}:1.0"])
            self.assertEqual(st["slots"][0]["lora"], [f"{adapter.resolve()}:1.0"])
            st2 = ctrl.load_model({"model": "ajax-9b", "use_lora": False})
            self.assertEqual(captured["plan"].lora, [])
            self.assertNotIn("lora", st2["slots"][0])

    def _mtp_capable_context(self):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(planner, "_universal_bundle", return_value=self.root))
        stack.enter_context(mock.patch.object(planner, "embedded_mtp_layers", return_value=1))
        stack.enter_context(mock.patch.object(planner, "supports_embedded_mtp", return_value=True))
        return stack

    def _run_plan_cli(self, extra_args):
        # Capture the underlying argv list directly from build_launch_plan (main.py
        # formats it with subprocess.list2cmdline on Windows and shlex.join elsewhere):
        # never round-trip argv through POSIX shlex.split or mock global list2cmdline.
        parser = main.build_parser()
        args = parser.parse_args(["plan", "ajax-9b", "--cards", "0", *extra_args])
        captured = []
        real_build = main.build_launch_plan

        def capture_build(*b_args, **b_kwargs):
            plan = real_build(*b_args, **b_kwargs)
            captured.append(list(plan.command))
            return plan

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
                mock.patch.object(main, "build_launch_plan", side_effect=capture_build):
            rc = main.cmd_plan(args)
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_auto_mtp_suppressed_when_lora_attached(self):
        repo_dir = self.models / "pewdsiepie--Ajax-9B-GGUF"
        repo_dir.mkdir()
        _make_synthetic_gguf(repo_dir / "ajax-base-Q4_K_M.gguf", "qwen35", "Ajax-9B")
        adapter = _make_synthetic_gguf(repo_dir / "ajax-adapter-f32.gguf", "qwen35", "Ajax-LoRA")
        entry = catalog.resolve_model("ajax-9b")

        with self._mtp_capable_context(), mock.patch.object(main, "resolve_model", return_value=entry):
            # (a) Auto-attached LoRA: b70 plan ajax-9b must NOT auto-enable embedded MTP.
            cmd = self._run_plan_cli([])
            self.assertIn("--lora", cmd)
            self.assertEqual(cmd[cmd.index("--lora") + 1], f"{adapter.resolve()}:1.0")
            self.assertNotIn("--mtp", cmd)

            plan_auto = planner.build_launch_plan(entry, planner.LaunchOptions(cards=[0]), free_cards=[0])
            self.assertTrue(plan_auto.lora)
            self.assertNotIn("--mtp", plan_auto.command)

            # Explicit --lora also suppresses auto-MTP.
            custom = _make_synthetic_gguf(self.models / "explicit-lora.gguf", "qwen35", "ExplicitLoRA")
            cmd_explicit_lora = self._run_plan_cli(["--lora", f"{custom}:0.5"])
            self.assertIn("--lora", cmd_explicit_lora)
            self.assertNotIn("--mtp", cmd_explicit_lora)

            # (b) --no-lora leaves the plain embedded-MTP auto-enable path intact.
            cmd_no_lora = self._run_plan_cli(["--no-lora"])
            self.assertNotIn("--lora", cmd_no_lora)
            self.assertIn("--mtp", cmd_no_lora)
            self.assertEqual(cmd_no_lora[cmd_no_lora.index("--mtp") + 1], "2")

            # (c) Explicit --mtp 2 with LoRA still passes --mtp 2 (auto guard must not clobber user choice).
            cmd_user_mtp = self._run_plan_cli(["--mtp", "2"])
            self.assertIn("--lora", cmd_user_mtp)
            self.assertIn("--mtp", cmd_user_mtp)
            self.assertEqual(cmd_user_mtp[cmd_user_mtp.index("--mtp") + 1], "2")

            plan_user_mtp = planner.build_launch_plan(
                entry, planner.LaunchOptions(cards=[0], mtp=2), free_cards=[0],
            )
            self.assertTrue(plan_user_mtp.lora)
            self.assertEqual(plan_user_mtp.command[plan_user_mtp.command.index("--mtp") + 1], "2")


class TestWin11PortableUxFixes(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(catalog, "get_model_search_dirs", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_ajax9b_and_qwen35_9b_catalog_dimensions_no_missing_warning(self):
        from b70_cli import hardware

        b70 = hardware.GpuInfo(
            0, "level_zero:0", "0x8086", "0xe223",
            "Intel Arc Pro B70 32 GiB (BMG-G31)", True, 32.0, False, "",
        )
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[b70]):
            for mid in ("ajax-9b", "ajax-9b-q8", "qwen3.5-9b"):
                with self.subTest(model=mid):
                    entry = catalog.resolve_model(mid)
                    info = planner.estimate_model_info(entry, planner.LaunchOptions())
                    self.assertEqual(info["kv_per_rank_gib"], 0.25)
                    self.assertEqual(info["recommended_cards"], 1)
                    if mid.startswith("ajax-9b"):
                        self.assertTrue(info["fits_vram"])
                        self.assertFalse(
                            any("Missing size or attention dimensions" in w for w in info["warnings"]),
                            info["warnings"],
                        )

    def test_win_inventory_fallback_avoids_false_zero_free_b70(self):
        from b70_cli import hardware

        igpu = hardware.GpuInfo(
            0, r"PCI\VEN_8086&DEV_7D67&SUBSYS_0001", "0x8086", "0x7d67",
            "Intel Core Ultra (Arrow Lake)", False, 0.0, True,
            "inventory only, verify Level Zero index with sycl-ls",
        )
        b70_inv = hardware.GpuInfo(
            1, r"PCI\VEN_8086&DEV_E223&SUBSYS_0001", "0x8086", "0xe223",
            "Intel Arc Pro B70 32 GiB (BMG-G31)", True, 32.0, True,
            "inventory only, verify Level Zero index with sycl-ls",
        )
        entry = catalog.resolve_model("ajax-9b")
        with (
            mock.patch.object(planner, "WINDOWS", True),
            mock.patch.object(planner, "detect_intel_gpus", return_value=[igpu, b70_inv]),
            mock.patch.object(planner.shutil, "which", return_value=None),
        ):
            info = planner.estimate_model_info(entry, planner.LaunchOptions())
        self.assertEqual(info["cards"], [])
        self.assertEqual(info["rank_count"], 1)
        joined = " ".join(info["warnings"])
        self.assertIn("Detected 1 b70 card(s) via Windows PCI/WMI inventory", joined)
        self.assertNotIn("Detected 0 free b70 cards", joined)

        # When sycl-ls IS present (or cards are locked normally), preserve the 0 free message.
        with (
            mock.patch.object(planner, "WINDOWS", True),
            mock.patch.object(planner, "detect_intel_gpus", return_value=[igpu, b70_inv]),
            mock.patch.object(planner.shutil, "which", return_value=r"C:\oneAPI\sycl-ls.exe"),
        ):
            info_with_sycl = planner.estimate_model_info(entry, planner.LaunchOptions())
        self.assertIn("Detected 0 free b70 cards", " ".join(info_with_sycl["warnings"]))

    def test_cmd_info_multiplication_sign_encoding_safety(self):
        from b70_cli import hardware

        b70 = hardware.GpuInfo(
            0, "level_zero:0", "0x8086", "0xe223",
            "Intel Arc Pro B70 32 GiB (BMG-G31)", True, 32.0, False, "",
        )
        parser = main.build_parser()
        args = parser.parse_args(["info", "ajax-9b"])
        for win_flag, enc, expected in (
            (True, "cp1252", "1 x 32.00 GiB"),
            (True, "cp437", "1 x 32.00 GiB"),
            (True, "utf-8", "1 \u00d7 32.00 GiB"),
            (False, "ascii", "1 x 32.00 GiB"),
        ):
            with self.subTest(windows=win_flag, encoding=enc):
                raw = io.BytesIO()
                wrapper = io.TextIOWrapper(raw, encoding=enc, errors="strict")
                with (
                    mock.patch.object(main, "WINDOWS", win_flag),
                    mock.patch.object(planner, "detect_intel_gpus", return_value=[b70]),
                    contextlib.redirect_stdout(wrapper),
                ):
                    self.assertEqual(main.cmd_info(args), 0)
                    wrapper.flush()
                text = raw.getvalue().decode(enc)
                self.assertIn(expected, text)

    def test_cli_cmd_name_env_override_and_default(self):
        from b70_cli import hardware

        b70 = hardware.GpuInfo(
            0, "level_zero:0", "0x8086", "0xe223",
            "Intel Arc Pro B70 32 GiB (BMG-G31)", True, 32.0, False, "",
        )
        parser = main.build_parser()
        with (
            mock.patch.dict(os.environ, {"B70_CLI_NAME": "b70-cli.cmd"}),
            mock.patch.object(planner, "detect_intel_gpus", return_value=[b70]),
        ):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main.cmd_info(parser.parse_args(["info", "ajax-9b"])), 0)
            self.assertIn("b70-cli.cmd run ajax-9b", out.getvalue())

            out_pull = io.StringIO()
            def _fake_pull(entry, **_kw):
                entry.local_path = "/tmp/ajax-base-Q4_K_M.gguf"
                return entry
            with mock.patch.object(main, "pull_model", side_effect=_fake_pull), contextlib.redirect_stdout(out_pull):
                self.assertEqual(main.cmd_pull(parser.parse_args(["pull", "ajax-9b", "--no-engine"])), 0)
            self.assertIn("Try: b70-cli.cmd run ajax-9b", out_pull.getvalue())

            out_list = io.StringIO()
            with contextlib.redirect_stdout(out_list):
                self.assertEqual(main.cmd_list(parser.parse_args(["list"])), 0)
            self.assertIn("b70-cli.cmd run /path/to/model.gguf", out_list.getvalue())

        env_clean = {k: v for k, v in os.environ.items() if k != "B70_CLI_NAME"}
        with (
            mock.patch.dict(os.environ, env_clean, clear=True),
            mock.patch.object(planner, "detect_intel_gpus", return_value=[b70]),
        ):
            out_default = io.StringIO()
            with contextlib.redirect_stdout(out_default):
                self.assertEqual(main.cmd_info(parser.parse_args(["info", "ajax-9b"])), 0)
            self.assertIn("b70 run ajax-9b", out_default.getvalue())
            self.assertNotIn("b70-cli.cmd", out_default.getvalue())

    def test_pull_model_cleans_up_empty_lock_files_on_success_only(self):
        import hashlib

        class _FakeResp(io.BytesIO):
            status = 200
            def __init__(self, data: bytes):
                super().__init__(data)
                self.headers = {"Content-Length": str(len(data))}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        payload = b"GGUF-ajax-test"
        digest = hashlib.sha256(payload).hexdigest()
        rev = "0" * 40
        repo = "pewdsiepie/Ajax-9B-GGUF"

        def _make_entry():
            return catalog.ModelEntry(
                id="ajax-test", name="Ajax Test", tier=1, engine="b70-universal",
                architecture="qwen35", hf_repo=repo,
                files=[
                    catalog.ModelFileSpec("base.gguf", repo, rev, len(payload), sha256=digest, role="main"),
                    catalog.ModelFileSpec("adapter.gguf", repo, rev, len(payload), sha256=digest, role="lora"),
                ],
            )

        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            dest_dir = models_dir / "pewdsiepie--Ajax-9B-GGUF"
            with (
                contextlib.redirect_stderr(io.StringIO()),
                mock.patch.object(downloader.urllib.request, "urlopen", side_effect=lambda *a, **k: _FakeResp(payload)),
            ):
                downloader.pull_model(_make_entry(), models_dir=models_dir, include_engine=False)
            self.assertTrue((dest_dir / "base.gguf").is_file())
            self.assertTrue((dest_dir / "adapter.gguf").is_file())
            self.assertEqual(list(dest_dir.glob("*.lock")), [])

            # OSError during unlink (e.g. another process holding the lock) is safely ignored.
            orig_unlink = Path.unlink
            def _busy_unlink(self_path, missing_ok=False):
                if self_path.name == "adapter.gguf.lock":
                    raise PermissionError("busy")
                return orig_unlink(self_path, missing_ok=missing_ok)

            with (
                contextlib.redirect_stderr(io.StringIO()),
                mock.patch.object(downloader.urllib.request, "urlopen", side_effect=lambda *a, **k: _FakeResp(payload)),
                mock.patch.object(Path, "unlink", _busy_unlink),
            ):
                downloader.pull_model(_make_entry(), models_dir=models_dir, include_engine=False)
            self.assertFalse((dest_dir / "base.gguf.lock").exists())
            self.assertTrue((dest_dir / "adapter.gguf.lock").exists())

            # Cleanup must NOT delete locks when a pull fails partway.
            dest_dir2 = models_dir / "org--fail-dir"
            fail_entry = catalog.ModelEntry(
                id="ajax-fail", name="Ajax Fail", tier=1, engine="b70-universal",
                architecture="qwen35", hf_repo="org/fail-dir",
                files=[
                    catalog.ModelFileSpec("base.gguf", "org/fail-dir", rev, len(payload), sha256=digest, role="main"),
                    catalog.ModelFileSpec("adapter.gguf", "org/fail-dir", rev, len(payload), sha256=digest, role="lora"),
                ],
            )
            def _fail_second(req, **_kw):
                if "adapter.gguf" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 404, "Not Found", None, None)
                return _FakeResp(payload)
            with (
                contextlib.redirect_stderr(io.StringIO()),
                mock.patch.object(downloader.urllib.request, "urlopen", side_effect=_fail_second),
                self.assertRaises(urllib.error.HTTPError),
            ):
                downloader.pull_model(fail_entry, models_dir=models_dir, include_engine=False)
            self.assertTrue((dest_dir2 / "base.gguf.lock").exists())


if __name__ == "__main__":
    unittest.main()
