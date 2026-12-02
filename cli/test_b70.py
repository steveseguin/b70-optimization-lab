#!/usr/bin/env python3
"""Unit tests for the b70 CLI: GGUF parser, catalog, two-axis presets, downloader, and daemon routing."""
from __future__ import annotations

import hashlib
import json
import os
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

from b70_cli import catalog, daemon, downloader, gguf, hardware, main, planner  # noqa: E402


def _make_synthetic_gguf(path: Path, arch: str, name: str, ctx_len: int = 32768, file_type: int = 30) -> Path:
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
    def test_discover_pins_tier1_and_finds_tier2_gguf(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _make_synthetic_gguf(d / "Inkling-2-Mini-UD-IQ4_XS.gguf", "inkling2_loop", "Inkling-2-Mini")
            _make_synthetic_gguf(d / "dflash2-Inkling-2-Mini-Q8_0.gguf", "inkling2_draft", "DFlash2")
            _make_synthetic_gguf(d / "custom-llama-8b.gguf", "llama", "Custom Llama 8B")
            _make_synthetic_gguf(d / "custom-gemma4-12b.gguf", "gemma4", "Custom Gemma4 12B")

            entries = catalog.discover_models(extra_dirs=[d])
            self.assertEqual(entries[0].id, "inkling-2-mini")
            self.assertEqual(entries[0].tier, 1)
            self.assertTrue(entries[0].local_path and entries[0].local_path.endswith("Inkling-2-Mini-UD-IQ4_XS.gguf"))
            self.assertTrue(entries[0].drafter_path and entries[0].drafter_path.endswith("dflash2-Inkling-2-Mini-Q8_0.gguf"))

            custom = next((e for e in entries if e.id == "custom-llama-8b"), None)
            self.assertIsNotNone(custom)
            self.assertEqual(custom.tier, 1)
            self.assertEqual(custom.engine, "b70-universal")
            self.assertEqual(custom.architecture, "llama")

            t2 = next((e for e in entries if e.id == "custom-gemma4-12b"), None)
            self.assertIsNotNone(t2)
            self.assertEqual(t2.tier, 2)
            self.assertEqual(t2.engine, "llama-server")

            # Direct path resolution
            direct = catalog.resolve_model(str(d / "custom-llama-8b.gguf"))
            self.assertEqual(direct.engine, "b70-universal")
            direct2 = catalog.resolve_model(str(d / "custom-gemma4-12b.gguf"))
            self.assertEqual(direct2.engine, "llama-server")


class TestPlannerTwoAxisPresets(unittest.TestCase):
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

            for arch in ("llama", "qwen2", "qwen3", "phi3"):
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

                    with self.assertRaises(ValueError):
                        planner.build_launch_plan(
                            entry,
                            planner.LaunchOptions(quality="speed", strict_quality=True),
                            free_cards=[4],
                        )


class TestDownloaderAndReleaseInstall(unittest.TestCase):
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
        finally:
            srv.shutdown()
            srv.server_close()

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

    def test_inline_ctxkeeper_intent_parsing(self):
        raw = json.dumps({"model": "inkling-2-mini+ctx", "messages": []}).encode()
        want, new_body, model = daemon._parse_ctxkeeper_intent(raw, None)
        self.assertTrue(want)
        self.assertEqual(model, "inkling-2-mini")
        self.assertEqual(json.loads(new_body.decode())["model"], "inkling-2-mini")

        raw2 = json.dumps({"model": "inkling-2-mini", "messages": []}).encode()
        want2, _, model2 = daemon._parse_ctxkeeper_intent(raw2, "1")
        self.assertTrue(want2)
        self.assertEqual(model2, "inkling-2-mini")

        want3, _, _ = daemon._parse_ctxkeeper_intent(raw2, None)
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
            http.assert_called_once_with("http://127.0.0.1:8017/admin/status", timeout=2.0)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
