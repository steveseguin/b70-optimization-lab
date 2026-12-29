#!/usr/bin/env python3
"""Offline CPU tests for MiniMax-H3 catalog entry, `b70 video --model minimax-h3` CLI, HTTP routing and static C++/build wiring."""
from __future__ import annotations

import contextlib
import http.client
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_DIR = REPO_ROOT / "cli"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))


def _load_universal_server():
    path = REPO_ROOT / "arcane" / "serve" / "universal_server.py"
    spec = importlib.util.spec_from_file_location("universal_server_minimax_h3_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


server = _load_universal_server()

from b70_cli import catalog  # noqa: E402
from b70_cli import main as cli_main  # noqa: E402


MOCK_SOURCE = """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    argv = sys.argv[1:]
    exe_name = Path(sys.argv[0]).name
    is_h3 = "minimax" in exe_name
    tag = "h3" if is_h3 else "ltx"
    here = Path(__file__).resolve().parent
    (here / f"mock-{tag}-ld-path.txt").write_text(os.environ.get("LD_LIBRARY_PATH", ""), encoding="utf-8")
    with (here / f"mock-{tag}-argv.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(argv) + "\\n")
    mode_file = here / "mock-sigterm-mode.txt"
    if mode_file.is_file():
        mode = mode_file.read_text(encoding="utf-8").strip()
        if mode == "ignore":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        elif mode == "coop":
            def on_term(signum, frame):
                (here / f"mock-{tag}-sigterm-received.txt").write_text(str(signum), encoding="utf-8")
                sys.exit(0)
            signal.signal(signal.SIGTERM, on_term)
    for stream_name, stream in (("mock-stdout.txt", sys.stdout), ("mock-stderr.txt", sys.stderr)):
        src = here / stream_name
        if src.is_file():
            stream.write(src.read_text(encoding="utf-8"))
            stream.flush()
    sleep_file = here / "mock-sleep.txt"
    if sleep_file.is_file():
        marker_file = here / "mock-child-marker.txt"
        if marker_file.is_file():
            marker = marker_file.read_text(encoding="utf-8").strip()
            code = "import time,sys; time.sleep(2.0); open(sys.argv[1], 'w').write('orphan')"
            subprocess.Popen([sys.executable, "-c", code, marker])
        time.sleep(float(sleep_file.read_text(encoding="utf-8").strip()))
    rc_file = here / "mock-rc.txt"
    rc = int(rc_file.read_text(encoding="utf-8").strip()) if rc_file.is_file() else 0
    bool_flags = {"--no-256grf", "--no-audio-overlap", "--no-mp4", "--duet", "--vae-bf16", "--skip-te", "--skip-vae"}
    opts = {}
    flags = set()
    it = iter(argv)
    for item in it:
        if item in bool_flags:
            flags.add(item)
        elif item.startswith("--"):
            opts[item] = next(it, None)
    out = opts.get("--out")
    produced = []
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    if out and "--skip-vae" not in flags:
        Path(out + ".wav").write_bytes(b"RIFFmock")
        Path(out + ".rgb24").write_bytes(b"rgb")
        produced.extend((out + ".wav", out + ".rgb24"))
    if out and "--no-mp4" not in flags and "--skip-vae" not in flags:
        Path(out + ".mp4").write_bytes(b"\\x00\\x00\\x00\\x18ftypmp42mock-h3")
        produced.append(out + ".mp4")
    if out and opts.get("--json"):
        Path(opts["--json"]).parent.mkdir(parents=True, exist_ok=True)
        Path(opts["--json"]).write_text(json.dumps({
            "ok": rc == 0,
            "tool": "arcane_minimax_h3" if is_h3 else "arcane_ltx25",
            "engine": "mock-arcane-minimax-h3" if is_h3 else "mock-arcane-ltx25",
            "version": "0.1.0",
            "cards": opts.get("--cards", ""),
            "steps": opts.get("--steps", "50"),
            "seed": opts.get("--seed"),
            "duet": "--duet" in flags,
            "load_ms": 1, "te_ms": 1, "dit_ms": 1, "vvae_ms": 1, "avae_ms": 1, "mux_ms": 1, "total_ms": 7,
            "vmhwm_mib": 100, "vram_freed_pct": 100,
            "sha256": {"video_latents": "a", "audio_latents": "b", "rgb24": "c", "wav": "d", "mp4": "e"},
            "jobs": [{"out": out, "files": produced}],
        }), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
"""


def write_mock(path: Path) -> Path:
    path.write_text(MOCK_SOURCE, encoding="utf-8")
    path.chmod(0o755)
    return path


class MinimaxH3CatalogTests(unittest.TestCase):
    def test_catalog_entry_schema(self):
        entries = {e.id: e for e in catalog.built_in_catalog()}
        self.assertIn("minimax-h3", entries)
        self.assertIn("ltx-2.5", entries)
        entry = entries["minimax-h3"]
        self.assertEqual(entry.engine, "b70-minimax-h3")
        self.assertEqual(entry.architecture, "minimax_h3")
        self.assertEqual(entry.modality, "video")
        self.assertEqual(entry.min_b70_cards, 2)
        self.assertEqual(entry.aliases, ["minimax_h3", "h3-video"])
        self.assertIn("arcane_minimax_h3", entry.summary)
        self.assertTrue(entry.files)
        self.assertEqual(entry.files[0].filename, "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors")
        self.assertEqual(entry.files[1].filename, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
        as_dict = catalog.entry_to_dict(entry)
        self.assertEqual(as_dict["engine"], "b70-minimax-h3")
        self.assertEqual(as_dict["modality"], "video")
        self.assertEqual(as_dict["min_b70_cards"], 2)
        self.assertIn("arcane_minimax_h3", as_dict["tier_label"])
        self.assertEqual(catalog.resolve_model("minimax-h3").id, "minimax-h3")
        for alias in ("minimax_h3", "h3-video"):
            self.assertEqual(catalog.resolve_model(alias).id, "minimax-h3")
        all_ids = [e.id for e in catalog.built_in_catalog()]
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_catalog_includes_all_three_video_vae_shards(self):
        entry = catalog.resolve_model("minimax-h3")
        by_name = {f.filename: f for f in entry.files}
        for idx in (1, 2, 3):
            name = f"vae/diffusion_pytorch_model-{idx:05d}-of-00003.safetensors"
            self.assertIn(name, by_name)
            self.assertEqual(by_name[name].hf_repo, "MiniMaxAI/MiniMax-H3")
            self.assertEqual(by_name[name].role, "main")
        self.assertIn("vae/diffusion_pytorch_model.safetensors.index.json", by_name)


class MinimaxH3CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_ctx.name)
        self.addCleanup(self.tmp_ctx.cleanup)
        self.bin_dir = self.tmp / "bin"
        self.bin_dir.mkdir()
        self.mock_ltx = write_mock(self.bin_dir / "arcane_ltx25")
        self.mock_h3 = write_mock(self.bin_dir / "arcane_minimax_h3")
        self.model_dir = self.tmp / "model"
        self.model_dir.mkdir()
        self.vae_dir = self.tmp / "official-vae"
        self.vae_dir.mkdir()
        self.tokens_file = self.model_dir / "tokens.txt"
        self.tokens_file.write_text("101,102,103", encoding="utf-8")
        self.jobs_file = self.model_dir / "jobs.jsonl"
        self.jobs_file.write_text('{"tokens_file":"tokens.txt","seed":7,"out":"a"}\n', encoding="utf-8")
        self.out_prefix = str(self.tmp / "out" / "clip")
        self.receipt_path = str(self.tmp / "out" / "receipt.json")

    def base_args(self):
        return [
            "video",
            "--model", "minimax-h3",
            "--model-dir", str(self.model_dir),
            "--tokens-file", str(self.tokens_file),
            "--out", self.out_prefix,
        ]

    def read_argv_log(self, tag="h3"):
        log_path = self.bin_dir / f"mock-{tag}-argv.jsonl"
        if not log_path.is_file():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]

    def test_ltx25_remains_default_and_rejects_h3_only_flags(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = cli_main.main([
                "video", "--model-dir", str(self.model_dir), "--tokens-file", str(self.tokens_file),
                "--out", self.out_prefix, "--binary", str(self.mock_ltx), "--dry-run",
            ])
        self.assertEqual(rc, 0)
        self.assertIn(str(self.mock_ltx), buf.getvalue())
        self.assertNotIn("arcane_minimax_h3", buf.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            for extra in (["--duet"], ["--vae-bf16"], ["--steps", "8"], ["--vae-dir", str(self.vae_dir)],
                          ["--cards", "0000:03:00.0"], ["--jobs-file", str(self.jobs_file)]):
                if "--jobs-file" in extra:
                    args = [
                        "video", "--model-dir", str(self.model_dir), "--out", self.out_prefix,
                        "--binary", str(self.mock_ltx), *extra,
                    ]
                else:
                    args = [
                        "video", "--model-dir", str(self.model_dir), "--tokens-file", str(self.tokens_file),
                        "--out", self.out_prefix, "--binary", str(self.mock_ltx), *extra,
                    ]
                self.assertEqual(cli_main.main(args), 1, extra)
        self.assertEqual(self.read_argv_log("ltx"), [])

    def test_dry_run_prints_command_and_does_not_execute(self):
        # Clean mutually-exclusive call: jobs-file without tokens-file.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main.main([
                "video", "--model", "minimax-h3", "--model-dir", str(self.model_dir),
                "--jobs-file", str(self.jobs_file), "--out", self.out_prefix,
                "--vae-dir", str(self.vae_dir), "--duet", "--steps", "8",
                "--cards", "0000:03:00.0,0000:23:00.0", "--width", "960", "--height", "544", "--frames", "124",
                "--seed", "7", "--no-256grf", "--no-mp4", "--json", self.receipt_path,
                "--binary", str(self.mock_h3), "--dry-run",
            ])
        self.assertEqual(rc, 0)
        printed = buf.getvalue().strip()
        for token in (str(self.mock_h3), "--jobs-file", "--vae-dir", "--duet", "--steps", "--cards",
                      "--no-256grf", "--no-mp4", self.out_prefix):
            self.assertIn(token, printed)
        self.assertNotIn("--devices", printed)
        self.assertNotIn("--fps", printed)
        self.assertEqual(self.read_argv_log(), [])

    def test_mock_binary_receives_forwarded_args_and_rc_propagates(self):
        rc = cli_main.main(self.base_args() + [
            "--vae-dir", str(self.vae_dir), "--duet", "--steps", "12", "--width", "640", "--height", "384",
            "--frames", "124", "--seed", "99", "--no-256grf", "--no-mp4", "--json", self.receipt_path,
            "--binary", str(self.mock_h3),
        ])
        self.assertEqual(rc, 0)
        log = self.read_argv_log()
        self.assertEqual(len(log), 1)
        argv = log[0]
        self.assertEqual(argv[argv.index("--model-dir") + 1], str(self.model_dir))
        self.assertEqual(argv[argv.index("--tokens-file") + 1], str(self.tokens_file))
        self.assertEqual(argv[argv.index("--vae-dir") + 1], str(self.vae_dir))
        self.assertEqual(argv[argv.index("--steps") + 1], "12")
        self.assertEqual(argv[argv.index("--out") + 1], self.out_prefix)
        self.assertEqual(argv[argv.index("--json") + 1], self.receipt_path)
        self.assertIn("--duet", argv)
        self.assertIn("--no-256grf", argv)
        self.assertIn("--no-mp4", argv)
        self.assertNotIn("--no-audio-overlap", argv)
        self.assertFalse(Path(self.out_prefix + ".mp4").exists())
        self.assertTrue(Path(self.receipt_path).is_file())

        (self.bin_dir / "mock-rc.txt").write_text("7", encoding="utf-8")
        self.assertEqual(cli_main.main(self.base_args() + ["--binary", str(self.mock_h3)]), 7)

    def test_vae_bf16_is_opt_in_and_forwarded(self):
        for extra in ([], ["--vae-bf16"]):
            self.assertEqual(cli_main.main(self.base_args() + extra + ["--binary", str(self.mock_h3)]), 0)
        default, opted = self.read_argv_log()
        self.assertNotIn("--vae-bf16", default)
        self.assertEqual(opted.count("--vae-bf16"), 1)

    def test_binary_located_beside_b70_engine_and_symlink_x_ok(self):
        fake_engine = self.bin_dir / "b70_engine"
        fake_engine.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_engine.chmod(0o755)
        with mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(fake_engine)}):
            rc = cli_main.main(self.base_args())
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.read_argv_log()), 1)

        real_dir = self.tmp / "real-install"
        link_dir = self.tmp / "link-bin"
        real_dir.mkdir()
        link_dir.mkdir()
        real_engine = real_dir / "b70_engine"
        real_engine.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        real_engine.chmod(0o755)
        real_h3 = write_mock(real_dir / "arcane_minimax_h3")
        link_engine = link_dir / "b70_engine"
        link_engine.symlink_to(real_engine)
        env = {"PATH": str(link_dir) + os.pathsep + "/usr/bin:/bin"}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(cli_main, "find_installed_universal_engine", side_effect=RuntimeError("none")):
                found = cli_main._find_arcane_minimax_h3(None)
                self.assertEqual(found, real_h3.resolve())
                real_h3.chmod(0o644)
                with self.assertRaises(ValueError):
                    cli_main._find_arcane_minimax_h3(None)

    def test_parser_and_bad_values_rejected_without_execution(self):
        parser = cli_main.build_parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["video", "--model-dir", str(self.model_dir), "--out", self.out_prefix])
            with self.assertRaises(SystemExit):
                parser.parse_args(["video", "--model-dir", str(self.model_dir), "--out", self.out_prefix,
                                   "--tokens-file", str(self.tokens_file), "--jobs-file", str(self.jobs_file)])
            with self.assertRaises(SystemExit):
                parser.parse_args(["video", "--model", "bogus", "--model-dir", str(self.model_dir),
                                   "--tokens-file", str(self.tokens_file), "--out", self.out_prefix])
            for extra in (
                ["--width", "0"], ["--width", "100"], ["--height", "33"], ["--frames", "0"],
                ["--steps", "0"], ["--steps", "201"], ["--seed", "-1"], ["--devices", "0,1"],
                ["--fps", "24"], ["--no-audio-overlap"],
            ):
                self.assertEqual(cli_main.main(self.base_args() + extra + ["--binary", str(self.mock_h3)]), 1, extra)
        self.assertEqual(self.read_argv_log(), [])

    def test_cli_prepends_bundled_lib_to_ld_library_path(self):
        if os.name == "nt":
            self.skipTest("POSIX LD_LIBRARY_PATH check")
        pkg = self.tmp / "pkg"
        (pkg / "bin").mkdir(parents=True)
        (pkg / "lib").mkdir()
        bin_path = write_mock(pkg / "bin" / "arcane_minimax_h3")
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/orig/lib"}):
            rc = cli_main.main(self.base_args() + ["--binary", str(bin_path)])
        self.assertEqual(rc, 0)
        ld_parts = (pkg / "bin" / "mock-h3-ld-path.txt").read_text(encoding="utf-8").split(os.pathsep)
        self.assertEqual(ld_parts[0], str((pkg / "lib").resolve()))
        self.assertIn("/orig/lib", ld_parts[1:])


class MinimaxH3HttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_ctx.name)
        self.addCleanup(self.tmp_ctx.cleanup)
        self.model_dir = self.tmp / "model"
        self.model_dir.mkdir()
        self.h3_model_dir = self.tmp / "h3-model"
        self.h3_model_dir.mkdir()
        self.vae_dir = self.tmp / "h3-vae"
        self.vae_dir.mkdir()
        self.out_dir = self.tmp / "outputs"
        self.out_dir.mkdir()
        self.bin_dir = self.tmp / "bins"
        self.bin_dir.mkdir()
        self.mock_ltx = write_mock(self.bin_dir / "arcane_ltx25")
        self.mock_h3 = write_mock(self.bin_dir / "arcane_minimax_h3")
        self._servers = []

    def tearDown(self):
        for httpd, thread in self._servers:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)

    def start_server(self, **video_kwargs):
        engine = types.SimpleNamespace(
            arch="phi3", model_path="", ctx=1024, slots=1, eos_id=-1, mode="lossless", kv="f16",
            native_text_chat="", supports_sampling=False, supports_json_schema=False, eot_id=-1,
        )
        pool = types.SimpleNamespace(
            primary=types.SimpleNamespace(engine=engine),
            replicas=[types.SimpleNamespace(engine=engine, scheduler=None)],
        )
        kwargs = {
            "video_model_dir": str(self.model_dir),
            "video_minimax_h3_model_dir": str(self.h3_model_dir),
            "video_output_dir": str(self.out_dir),
            "video_binary": str(self.mock_ltx),
        }
        kwargs.update(video_kwargs)
        handler_cls = server.make_http_handler(pool, None, "mock", "mock", ["0"], 0, **kwargs)
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        self._servers.append((httpd, thread))
        return httpd.server_address[1]

    def post_full(self, port, payload, raw=None, extra_headers=None):
        body = raw if raw is not None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        headers.update(extra_headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request("POST", "/v1/videos/generations", body=body, headers=headers)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, resp.headers, data
        finally:
            conn.close()

    def post(self, port, payload, raw=None):
        status, _, data = self.post_full(port, payload, raw=raw)
        return status, data

    def raw_post(self, port, raw_request: bytes):
        with socket.create_connection(("127.0.0.1", port), timeout=15) as sock:
            sock.sendall(raw_request)
            chunks = []
            while True:
                try:
                    chunk = sock.recv(65536)
                except ConnectionResetError:
                    break
                if not chunk:
                    break
                chunks.append(chunk)
        raw_resp = b"".join(chunks)
        self.assertTrue(raw_resp.startswith(b"HTTP/"), raw_resp[:200])
        header_blob, _, body = raw_resp.partition(b"\r\n\r\n")
        status = int(header_blob.decode("latin-1").split("\r\n")[0].split()[1])
        return status, json.loads(body.decode("utf-8"))

    def assert_no_leftover_temp_tokens(self):
        deadline = time.monotonic() + 3.0
        while server._VIDEO_GENERATION_LOCK.locked() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(server._VIDEO_GENERATION_LOCK.locked())
        self.assertEqual(list(self.tmp.rglob(".tokens-*")), [])

    def valid_payload(self):
        return {
            "model": "minimax-h3",
            "tokens": [101, 102, 103],
            "width": 320,
            "height": 192,
            "frames": 124,
            "seed": 42,
        }

    def read_log(self, tag):
        path = self.bin_dir / f"mock-{tag}-argv.jsonl"
        if not path.is_file():
            return []
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]

    def test_503_when_unconfigured_or_h3_binary_missing(self):
        port = self.start_server(video_model_dir=None, video_minimax_h3_model_dir=None, video_output_dir=None, video_binary=None)
        status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 503)
        self.assertEqual(body, {"error": {"message": "video generation is not configured", "type": "service_unavailable"}})

        non_exec = self.tmp / "not-exec-h3"
        non_exec.write_text("echo hi\n", encoding="utf-8")
        non_exec.chmod(0o644)
        port2 = self.start_server(video_minimax_h3_binary=str(non_exec))
        status, body = self.post(port2, self.valid_payload())
        self.assertEqual(status, 503)
        self.assertIn("arcane_minimax_h3", body["error"]["message"])
        self.assertNotIn(str(non_exec), json.dumps(body))
        self.assert_no_leftover_temp_tokens()

    def test_400_validation_sandbox_and_raw_http_guardrails(self):
        port = self.start_server()
        bad_payloads = []
        for field, values in (
            ("model", ["sdxl", "", 123, True]),
            ("width", [0, -32, 100, 999999, "320", True]),
            ("height", [33, 0, "192"]),
            ("frames", [50, 500, 1.5]),
            ("fps", [30, 0, 24.0, True, "24"]),
            ("seed", [-1, "42", True]),
            ("steps", [0, 201, True, "10"]),
            ("duet", ["yes", 1]),
            ("vae_bf16", ["true", 0, 1, [True]]),
            ("no_256grf", ["yes"]),
            ("no_audio_overlap", [True, "yes"]),
            ("tokens", ["101,102", [101, "x"], [101, -2], [], [True], [151936]]),
            ("devices", ["0,1"]),
            ("cards", ["../evil", "no_colon", 123]),
            ("prompt", ["a red cat"]),
            ("out", ["../evil", "sub/../../evil", "..\\evil", "/etc/evil"]),
            ("tokens_file", ["../../etc/passwd", "/etc/passwd", "~/tokens.txt"]),
        ):
            for val in values:
                bad = self.valid_payload()
                bad[field] = val
                bad_payloads.append(bad)
        ltx_cards = {"model": "ltx-2.5", "tokens": [1, 2], "cards": "0000:03:00.0"}
        bad_payloads.append(ltx_cards)
        ltx_steps = {"model": "ltx-2.5", "tokens": [1, 2], "steps": 8}
        bad_payloads.append(ltx_steps)
        bad_payloads.append({"model": "ltx-2.5", "tokens": [2, 1, 3], "vae_bf16": True})
        missing = self.valid_payload()
        del missing["tokens"]
        bad_payloads.append(missing)
        both = self.valid_payload()
        both["tokens_file"] = "tokens.txt"
        bad_payloads.append(both)
        unknown = self.valid_payload()
        unknown["surprise"] = 1
        bad_payloads.append(unknown)

        for bad in bad_payloads:
            with self.subTest(bad=str(bad)[:120]):
                status, _ = self.post(port, bad)
                self.assertEqual(status, 400)
        self.assertEqual(self.read_log("h3"), [])
        self.assert_no_leftover_temp_tokens()

        for raw in (b"{not json", b"[]", b"null"):
            self.assertEqual(self.post(port, None, raw=raw)[0], 400)
        good_body = json.dumps(self.valid_payload()).encode("utf-8")
        for raw_req in (
            b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            (b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nContent-Length: "
             + str(len(good_body)).encode() + b"\r\nContent-Length: "
             + str(len(good_body)).encode() + b"\r\n\r\n" + good_body),
        ):
            self.assertEqual(self.raw_post(port, raw_req)[0], 400)
        self.assert_no_leftover_temp_tokens()

    def test_200_routing_aliases_cards_vae_dir_and_ltx_isolation(self):
        port = self.start_server(video_vae_dir=str(self.vae_dir), video_minimax_h3_model_dir=str(self.h3_model_dir))
        payload = self.valid_payload()
        payload.update({
            "steps": 8, "duet": True, "no_256grf": True, "out": "h3-clip",
            "cards": "0000:03:00.0, 0000:23:00.0", "fps": 24,
        })
        status, body = self.post(port, payload)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["model"], "minimax-h3")
        self.assertEqual(body["receipt"]["engine"], "mock-arcane-minimax-h3")
        self.assertTrue(Path(body["json_receipt"]).is_file())
        media_names = sorted(Path(p).name for p in body["media_files"])
        self.assertEqual(media_names, ["h3-clip.mp4", "h3-clip.rgb24", "h3-clip.wav"])
        for p in body["media_files"]:
            self.assertTrue(Path(p).is_relative_to(self.out_dir.resolve()))

        log = self.read_log("h3")
        self.assertEqual(len(log), 1)
        argv = log[0]
        self.assertEqual(argv[argv.index("--model-dir") + 1], str(self.h3_model_dir.resolve()))
        self.assertEqual(argv[argv.index("--vae-dir") + 1], str(self.vae_dir.resolve()))
        self.assertEqual(argv[argv.index("--steps") + 1], "8")
        self.assertEqual(argv[argv.index("--cards") + 1], "0000:03:00.0,0000:23:00.0")
        self.assertIn("--duet", argv)
        self.assertIn("--no-256grf", argv)
        self.assertNotIn("--fps", argv)
        self.assertNotIn("--devices", argv)
        self.assertEqual(self.read_log("ltx"), [])
        self.assert_no_leftover_temp_tokens()

        # Aliases route to the same H3 binary; default model still routes to LTX.
        for alias in ("minimax_h3", "h3-video"):
            p = self.valid_payload()
            p["model"] = alias
            self.assertEqual(self.post(port, p)[0], 200)
        self.assertEqual(len(self.read_log("h3")), 3)
        self.assertEqual(self.read_log("ltx"), [])

        ltx = {"tokens": [2, 1, 3], "width": 256, "height": 256, "frames": 25, "fps": 24}
        self.assertEqual(self.post(port, ltx)[0], 200)
        self.assertEqual(len(self.read_log("ltx")), 1)

    def test_sibling_binary_lookup_and_prefix_collision_media_filter(self):
        # No explicit H3 binary configured: sibling of mock arcane_ltx25 is discovered.
        (self.out_dir / "clip-other.mp4").write_bytes(b"other")
        (self.out_dir / "clip.mp4").write_bytes(b"old")
        port = self.start_server()
        payload = self.valid_payload()
        payload["out"] = "clip"
        status, body = self.post(port, payload)
        self.assertEqual(status, 200, body)
        self.assertEqual(len(self.read_log("h3")), 1)
        self.assertEqual(sorted(Path(p).name for p in body["media_files"]), ["clip.mp4", "clip.rgb24", "clip.wav"])
        self.assert_no_leftover_temp_tokens()

    def test_tokens_file_sandbox_symlink_rejection_and_relative_accept(self):
        port = self.start_server()
        real_tokens = self.h3_model_dir / "prompt-tokens.txt"
        real_tokens.write_text("11,22,33", encoding="utf-8")
        outside = self.tmp / "outside-tokens.txt"
        outside.write_text("5,6", encoding="utf-8")
        (self.out_dir / "link.txt").symlink_to(real_tokens)

        for bad in ("link.txt", str(real_tokens), "~/x.txt", "sub/../prompt-tokens.txt"):
            p = self.valid_payload()
            del p["tokens"]
            p["tokens_file"] = bad
            self.assertEqual(self.post(port, p)[0], 400, bad)

        p = self.valid_payload()
        del p["tokens"]
        p["tokens_file"] = "prompt-tokens.txt"
        self.assertEqual(self.post(port, p)[0], 200)
        self.assert_no_leftover_temp_tokens()

    def test_429_lock_held_retry_after_and_early_headers(self):
        port = self.start_server()
        server._VIDEO_GENERATION_LOCK.acquire()
        try:
            status, headers, _ = self.post_full(port, self.valid_payload())
            self.assertEqual(status, 429)
            self.assertEqual(headers.get("Retry-After"), "1")
            self.assertIn("Retry-After", headers.get("Access-Control-Expose-Headers", ""))
        finally:
            server._VIDEO_GENERATION_LOCK.release()
        self.assertEqual(self.post(port, self.valid_payload())[0], 200)

        server._VIDEO_GENERATION_LOCK.acquire()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                sock.sendall(b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nContent-Length: 2000000\r\n\r\n{}")
                t0 = time.monotonic()
                received = b""
                while b"\r\n\r\n" not in received:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    received += chunk
                self.assertLess(time.monotonic() - t0, 0.6)
                self.assertIn(b" 429 ", received[:30])
        finally:
            server._VIDEO_GENERATION_LOCK.release()
        self.assert_no_leftover_temp_tokens()

    def test_timeout_504_kills_group_cleans_up_and_recovers(self):
        if os.name == "nt":
            self.skipTest("POSIX process-group signal check")
        port = self.start_server(video_timeout=0.6)
        marker = self.tmp / "orphan-marker.txt"
        (self.bin_dir / "mock-child-marker.txt").write_text(str(marker), encoding="utf-8")
        (self.bin_dir / "mock-sleep.txt").write_text("30", encoding="utf-8")
        t0 = time.monotonic()
        status, _ = self.post(port, self.valid_payload())
        self.assertEqual(status, 504)
        self.assertLess(time.monotonic() - t0, 10.0)
        self.assert_no_leftover_temp_tokens()
        time.sleep(1.8)
        self.assertFalse(marker.exists(), "orphan child survived timeout process-group kill")
        (self.bin_dir / "mock-sleep.txt").unlink()
        (self.bin_dir / "mock-child-marker.txt").unlink()
        self.assertEqual(self.post(port, self.valid_payload())[0], 200)
        self.assert_no_leftover_temp_tokens()

    def test_oserror_503_and_rc_500_redact_paths_and_release_lock(self):
        port = self.start_server()
        with mock.patch.object(server.subprocess, "Popen",
                               side_effect=OSError("No such file: /secret/arcane_minimax_h3")):
            status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 503)
        self.assertNotIn("/secret/", json.dumps(body))
        self.assert_no_leftover_temp_tokens()

        (self.bin_dir / "mock-rc.txt").write_text("9", encoding="utf-8")
        (self.bin_dir / "mock-stderr.txt").write_text("Traceback in /secret/model/h3.safetensors\n", encoding="utf-8")
        (self.bin_dir / "mock-stdout.txt").write_text("loading /secret/stdout\n", encoding="utf-8")
        status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 500)
        dumped = json.dumps(body)
        self.assertIn("9", body["error"]["message"])
        self.assertNotIn("/secret/", dumped)
        self.assertNotIn("Traceback", dumped)
        self.assert_no_leftover_temp_tokens()

    def test_no_audio_overlap_true_rejected_400_false_allowed(self):
        port = self.start_server()
        before = len(self.read_log("h3"))
        bad = self.valid_payload()
        bad["no_audio_overlap"] = True
        status, body = self.post(port, bad)
        self.assertEqual(status, 400, body)
        self.assertIn("no_audio_overlap", body["error"]["message"])
        self.assertEqual(len(self.read_log("h3")), before)
        self.assert_no_leftover_temp_tokens()

        ok = self.valid_payload()
        ok["no_audio_overlap"] = False
        self.assertEqual(self.post(port, ok)[0], 200)
        self.assert_no_leftover_temp_tokens()

    def test_vae_bf16_forwarded_only_when_true_and_rejected_for_ltx(self):
        port = self.start_server()
        for value in (True, False, None):
            payload = self.valid_payload()
            payload["vae_bf16"] = value
            self.assertEqual(self.post(port, payload)[0], 200, value)
        self.assertEqual(self.post(port, self.valid_payload())[0], 200)
        self.assertEqual([argv.count("--vae-bf16") for argv in self.read_log("h3")], [1, 0, 0, 0])

        ltx = {"model": "ltx-2.5", "tokens": [2, 1, 3], "width": 256, "height": 256, "frames": 25}
        status, body = self.post(port, {**ltx, "vae_bf16": True})
        self.assertEqual(status, 400, body)
        self.assertIn("vae_bf16", body["error"]["message"])
        self.assertEqual(self.read_log("ltx"), [])
        self.assertEqual(self.post(port, {**ltx, "vae_bf16": False})[0], 200)
        self.assertNotIn("--vae-bf16", self.read_log("ltx")[0])
        self.assert_no_leftover_temp_tokens()

    def test_timeout_sigterm_before_sigkill_escalation_h3(self):
        if os.name == "nt":
            self.skipTest("POSIX process-group signal check")
        (self.bin_dir / "mock-sigterm-mode.txt").write_text("ignore", encoding="utf-8")
        (self.bin_dir / "mock-sleep.txt").write_text("30", encoding="utf-8")
        self.addCleanup(lambda: (self.bin_dir / "mock-sleep.txt").unlink(missing_ok=True))
        port = self.start_server(video_timeout=0.3)
        with mock.patch.object(server, "_VIDEO_TERM_GRACE_SECONDS", 0.5):
            with mock.patch.object(server.os, "killpg", wraps=os.killpg) as kpg:
                status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 504, body)
        sigs = [c.args[1] for c in kpg.call_args_list]
        self.assertIn(signal.SIGTERM, sigs)
        self.assertIn(signal.SIGKILL, sigs)
        self.assertLess(sigs.index(signal.SIGTERM), sigs.index(signal.SIGKILL))
        self.assert_no_leftover_temp_tokens()

    def test_h3_no_mp4_excludes_stale_mp4_and_uses_bundled_lib(self):
        if os.name == "nt":
            self.skipTest("POSIX LD_LIBRARY_PATH check")
        pkg = self.tmp / "pkg"
        (pkg / "bin").mkdir(parents=True)
        (pkg / "lib").mkdir()
        h3_bin = write_mock(pkg / "bin" / "arcane_minimax_h3")
        stale_mp4 = self.out_dir / "clip.mp4"
        stale_mp4.write_bytes(b"stale")
        port = self.start_server(video_minimax_h3_binary=str(h3_bin))
        payload = self.valid_payload()
        payload.update({"out": "clip", "no_mp4": True})
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/prior/lib"}):
            status, body = self.post(port, payload)
        self.assertEqual(status, 200, body)
        self.assertTrue(stale_mp4.is_file())
        names = sorted(Path(p).name for p in body["media_files"])
        self.assertEqual(names, ["clip.rgb24", "clip.wav"], names)
        ld_parts = (pkg / "bin" / "mock-h3-ld-path.txt").read_text(encoding="utf-8").split(os.pathsep)
        self.assertEqual(ld_parts[0], str((pkg / "lib").resolve()))
        self.assertIn("/prior/lib", ld_parts[1:])
        self.assert_no_leftover_temp_tokens()


class MinimaxH3StaticAndBuildTests(unittest.TestCase):
    def test_cpp_source_static_gates(self):
        cpp_path = REPO_ROOT / "arcane" / "tools" / "arcane_minimax_h3.cpp"
        text = cpp_path.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\b(?:std::)?getenv\b", text))
        self.assertIsNone(re.search(r"\benv_(?:int|bool|float|double|str|flag|u32|size)\s*\(", text))
        forbidden_home = "/" + "home" + "/"
        forbidden_users = "/" + "Users" + "/"
        self.assertNotIn(forbidden_home, text)
        self.assertNotIn(forbidden_users, text)
        self.assertIsNone(re.search(r"\b[A-Za-z]:\\", text))

        for needle in (
            "O_NOFOLLOW", "posix_spawnp", "std::atomic<int>", "WIFEXITED", "WEXITSTATUS",
            "split_tile_ranges", "audio_vae_permute_1_0_2", "MiniMaxH3DitPipeline", "MiniMaxH3TeRunner",
            "MiniMaxH3VideoVaeRunner", "MiniMaxH3AudioVaeRunner", "L0Bf16Xmx256Runner", "L0Bf16Fa2Hd128Runner",
            "l0_fa2s.back().init(",
            "as_minimax_h3_fa2_hooks", "--model-dir", "--vae-dir", "--tokens-file", "--jobs-file", "--out", "--json",
            "--cards", "--splits", "--steps", "--seed", "--width", "--height", "--frames", "--256grf", "--no-256grf",
            "--duet", "--vae-bf16", "--skip-te", "--skip-vae", "--no-mp4", "--version", "--help",
            "bool use_256grf = true, duet = false, vae_bf16 = false", "vo.bf16_gemm = cli.vae_bf16;",
            "shift_video = 12.0f", "shift_audio = 3.0f",
        ):
            self.assertIn(needle, text, needle)
        for key in ("version", "cards", "steps", "seed", "duet", "vae_bf16", "load_ms", "te_ms", "dit_ms", "vvae_ms", "avae_ms",
                    "mux_ms", "total_ms", "vmhwm_mib", "vram_freed_pct", "sha256", "video_latents", "audio_latents",
                    "rgb24", "wav", "mp4"):
            self.assertIn(f'"{key}"', text, key)
        # Minimax checkpoints referenced by their canonical names.
        self.assertIn("minimax_h3_fl2va_pruned_bf16.safetensors", text)
        self.assertIn("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", text)
        self.assertIn("audio_vae/diffusion_pytorch_model.safetensors", text)

    def test_kernel_gate_env_check_zero_violations(self):
        gate = str(REPO_ROOT / "arcane/tests/arcane_kernel_gate.py")
        headers = [
            *sorted(str(p) for p in (REPO_ROOT / "arcane/src/models").glob("minimax_h3_*.hpp")),
            str(REPO_ROOT / "arcane/include/kernels/video/xe2_video_ops.hpp"),
            str(REPO_ROOT / "arcane/include/kernels/video/xe2_video_l0_gemm.hpp"),
            str(REPO_ROOT / "arcane/include/kernels/video/xe2_video_l0_fa2.hpp"),
        ]
        proc = subprocess.run(
            [sys.executable, "-B", gate, "env-check", "--no-allowlist", *headers],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["violations"], [])

        # Standalone CLI binary: allow only its documented posix_spawnp(::environ) passthrough (line 950).
        cli_proc = subprocess.run(
            [sys.executable, "-B", gate, "env-check", "--no-allowlist",
             str(REPO_ROOT / "arcane/tools/arcane_minimax_h3.cpp")],
            capture_output=True, text=True, timeout=60,
        )
        cli_data = json.loads(cli_proc.stdout)
        self.assertEqual(len(cli_data["violations"]), 1, cli_data)
        self.assertEqual(cli_data["violations"][0]["kind"], "direct", cli_data)
        self.assertEqual(cli_data["violations"][0]["tokens"], ["environ"], cli_data)
        self.assertTrue(cli_data["violations"][0]["direct_getenv"], cli_data)
        cli_src = (REPO_ROOT / "arcane/tools/arcane_minimax_h3.cpp").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"\benviron\b", cli_src)), 1, "expected only posix_spawnp(::environ) passthrough")
        self.assertIn("::posix_spawnp(", cli_src)

    def test_build_and_release_scripts_and_workflow_wiring(self):
        scripts = REPO_ROOT / "arcane/scripts"
        for name in ("build.sh", "build_dev.sh", "make-release.sh"):
            subprocess.run(["bash", "-n", str(scripts / name)], check=True)
        build_sh = (scripts / "build.sh").read_text(encoding="utf-8")
        self.assertIn('B70_BUILD_MINIMAX_H3="${B70_BUILD_MINIMAX_H3:-1}"', build_sh)
        block = build_sh[build_sh.index("MINIMAX_H3_SOURCES=("):]
        block = block[block.index("(") + 1:block.index(")")].strip()
        sources = re.findall(r'\$MINIMAX_H3_(?:SRC_DIR|MAIN_SRC)(?:/([^"\s]+))?', block)
        self.assertEqual(len(sources), 6, block)
        expected_tus = {
            "minimax_h3_dit_tu.cpp", "minimax_h3_pipeline_tu.cpp", "minimax_h3_te_tu.cpp",
            "minimax_h3_video_vae_tu.cpp", "minimax_h3_audio_vae_tu.cpp",
        }
        found_tus = {s for s in sources if s}
        self.assertEqual(found_tus, expected_tus)
        self.assertNotIn("b70_engine", block)
        self.assertIn("$MINIMAX_H3_MAIN_SRC", block)
        main_src_line = build_sh[build_sh.index('MINIMAX_H3_MAIN_SRC="'):]
        self.assertIn('tools/arcane_minimax_h3.cpp', main_src_line.splitlines()[0])

        self.assertIn("B70_BUILD_MINIMAX_H3", (scripts / "build_dev.sh").read_text(encoding="utf-8"))
        win = (scripts / "build_windows.ps1").read_text(encoding="utf-8")
        self.assertIn("BuildMinimaxH3", win)
        self.assertIn("arcane_minimax_h3.exe", win)
        self.assertIn("arcane_minimax_h3", (scripts / "make-release.sh").read_text(encoding="utf-8"))

        workflow = (REPO_ROOT / ".github/workflows/repository-hygiene.yml").read_text(encoding="utf-8")
        self.assertIn("python3 -B arcane/tests/test_minimax_h3_cli_http.py", workflow)


if __name__ == "__main__":
    unittest.main(verbosity=2)
