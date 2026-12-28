#!/usr/bin/env python3
"""Offline CPU tests for LTX 2.5 catalog entry, `b70 video` CLI and /v1/videos/generations HTTP route."""
from __future__ import annotations

import contextlib
import http.client
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import stat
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
    spec = importlib.util.spec_from_file_location("universal_server_ltx25_test", path)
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
from pathlib import Path
import subprocess
import sys
import time


def main():
    argv = sys.argv[1:]
    here = Path(__file__).resolve().parent
    with (here / "mock-argv.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(argv) + "\\n")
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
    opts = {}
    flags = set()
    it = iter(argv)
    for item in it:
        if item in ("--no-256grf", "--no-audio-overlap", "--no-mp4"):
            flags.add(item)
        elif item.startswith("--"):
            opts[item] = next(it, None)
    out = opts.get("--out")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    if out and "--no-mp4" not in flags:
        Path(out + ".mp4").write_bytes(b"\\x00\\x00\\x00\\x18ftypmp42mock")
    if out and opts.get("--json"):
        Path(opts["--json"]).parent.mkdir(parents=True, exist_ok=True)
        Path(opts["--json"]).write_text(json.dumps({
            "ok": rc == 0,
            "engine": "mock-arcane-ltx25",
            "seed": opts.get("--seed"),
            "width": opts.get("--width"),
        }), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
"""


class Ltx25CatalogTests(unittest.TestCase):
    def test_catalog_entry_schema(self):
        entries = {e.id: e for e in catalog.built_in_catalog()}
        self.assertIn("ltx-2.5", entries)
        self.assertIn("inkling-2-mini", entries)
        self.assertIn("qwen4-35b-a3b", entries)
        entry = entries["ltx-2.5"]
        self.assertEqual(entry.hf_repo, "Lightricks/LTX-2.5")
        self.assertEqual(entry.modality, "video")
        self.assertEqual(entry.min_b70_cards, 4)
        self.assertIn("4x-6x", entry.summary)
        self.assertEqual(len(entry.files), 5)
        for spec in entry.files:
            self.assertTrue(spec.filename.endswith(".safetensors"), spec.filename)
            self.assertIn("/", spec.filename)
            self.assertEqual(spec.hf_repo, "Lightricks/LTX-2.5")
        as_dict = catalog.entry_to_dict(entry)
        self.assertEqual(as_dict["modality"], "video")
        self.assertEqual(as_dict["min_b70_cards"], 4)
        self.assertEqual(catalog.resolve_model("ltx-2.5").id, "ltx-2.5")
        all_ids = [e.id for e in catalog.built_in_catalog()]
        self.assertEqual(len(all_ids), len(set(all_ids)))


class Ltx25CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_ctx.name)
        self.addCleanup(self.tmp_ctx.cleanup)
        self.bin_dir = self.tmp / "bin"
        self.bin_dir.mkdir()
        self.mock_bin = self.bin_dir / "arcane_ltx25"
        self.mock_bin.write_text(MOCK_SOURCE, encoding="utf-8")
        self.mock_bin.chmod(self.mock_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.model_dir = self.tmp / "model"
        self.model_dir.mkdir()
        self.tokens_file = self.model_dir / "tokens.txt"
        self.tokens_file.write_text("101,102,103", encoding="utf-8")
        self.out_prefix = str(self.tmp / "out" / "clip")
        self.receipt_path = str(self.tmp / "out" / "receipt.json")

    def base_args(self):
        return [
            "video",
            "--model-dir", str(self.model_dir),
            "--tokens-file", str(self.tokens_file),
            "--out", self.out_prefix,
        ]

    def read_argv_log(self):
        log_path = self.bin_dir / "mock-argv.jsonl"
        if not log_path.is_file():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]

    def test_dry_run_prints_command_and_does_not_execute(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main.main(self.base_args() + [
                "--devices", "0,1,2,3", "--width", "512", "--height", "256", "--frames", "25",
                "--fps", "24", "--seed", "7", "--no-256grf", "--no-audio-overlap", "--no-mp4",
                "--json", self.receipt_path, "--binary", str(self.mock_bin), "--dry-run",
            ])
        self.assertEqual(rc, 0)
        printed = buf.getvalue().strip()
        self.assertIn(str(self.mock_bin), printed)
        self.assertIn("--no-256grf", printed)
        self.assertIn("--no-audio-overlap", printed)
        self.assertIn("--no-mp4", printed)
        self.assertIn(self.tokens_file.as_posix(), printed)
        self.assertEqual(self.read_argv_log(), [])

    def test_mock_binary_receives_forwarded_args_and_zero_rc(self):
        rc = cli_main.main(self.base_args() + [
            "--devices", "0,1,2,3", "--width", "512", "--height", "256", "--frames", "25",
            "--fps", "24", "--seed", "99", "--no-256grf", "--no-audio-overlap", "--no-mp4",
            "--json", self.receipt_path, "--binary", str(self.mock_bin),
        ])
        self.assertEqual(rc, 0)
        log = self.read_argv_log()
        self.assertEqual(len(log), 1)
        argv = log[0]

        def value_after(flag):
            return argv[argv.index(flag) + 1]

        self.assertEqual(value_after("--model-dir"), str(self.model_dir))
        self.assertEqual(value_after("--tokens-file"), str(self.tokens_file))
        self.assertEqual(value_after("--out"), self.out_prefix)
        self.assertEqual(value_after("--json"), self.receipt_path)
        self.assertEqual(value_after("--devices"), "0,1,2,3")
        self.assertEqual(value_after("--width"), "512")
        self.assertEqual(value_after("--height"), "256")
        self.assertEqual(value_after("--frames"), "25")
        self.assertEqual(value_after("--fps"), "24")
        self.assertEqual(value_after("--seed"), "99")
        self.assertIn("--no-256grf", argv)
        self.assertIn("--no-audio-overlap", argv)
        self.assertIn("--no-mp4", argv)
        self.assertFalse(Path(self.out_prefix + ".mp4").exists())
        self.assertTrue(Path(self.receipt_path).is_file())

    def test_mock_binary_return_code_propagates(self):
        (self.bin_dir / "mock-rc.txt").write_text("7", encoding="utf-8")
        rc = cli_main.main(self.base_args() + ["--binary", str(self.mock_bin)])
        self.assertEqual(rc, 7)

    def test_binary_located_beside_b70_engine_env(self):
        fake_engine = self.bin_dir / "b70_engine"
        fake_engine.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_engine.chmod(0o755)
        with mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(fake_engine)}):
            rc = cli_main.main(self.base_args() + ["--width", "256"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.read_argv_log()), 1)

    def test_required_args_and_bad_values_rejected(self):
        parser = cli_main.build_parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["video", "--model-dir", str(self.model_dir), "--out", self.out_prefix])
            with self.assertRaises(SystemExit):
                parser.parse_args(["video", "--tokens-file", str(self.tokens_file), "--out", self.out_prefix])
            with self.assertRaises(SystemExit):
                parser.parse_args(["video", "--model-dir", str(self.model_dir), "--tokens-file", str(self.tokens_file)])
            self.assertEqual(cli_main.main(self.base_args() + ["--width", "0", "--binary", str(self.mock_bin)]), 1)
            self.assertEqual(cli_main.main(self.base_args() + ["--seed", "-1", "--binary", str(self.mock_bin)]), 1)
        self.assertEqual(self.read_argv_log(), [])

    def test_devices_unicode_digits_rejected_and_ascii_normalized(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in ("٠,١", "1,²", "０,１", "0,,1", "0,1,"):
                with self.subTest(devices=bad):
                    self.assertEqual(
                        cli_main.main(self.base_args() + ["--devices", bad, "--binary", str(self.mock_bin)]),
                        1,
                    )
        self.assertEqual(self.read_argv_log(), [])
        rc = cli_main.main(self.base_args() + [
            "--devices", " 0, 1 ,2 ", "--binary", str(self.mock_bin),
        ])
        self.assertEqual(rc, 0)
        argv = self.read_argv_log()[0]
        self.assertEqual(argv[argv.index("--devices") + 1], "0,1,2")

    def test_find_binary_symlinked_b70_engine_and_x_ok(self):
        real_dir = self.tmp / "real-install"
        link_dir = self.tmp / "link-bin"
        real_dir.mkdir()
        link_dir.mkdir()
        real_engine = real_dir / "b70_engine"
        real_engine.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        real_engine.chmod(0o755)
        real_ltx = real_dir / "arcane_ltx25"
        real_ltx.write_text(MOCK_SOURCE, encoding="utf-8")
        real_ltx.chmod(0o755)
        link_engine = link_dir / "b70_engine"
        link_engine.symlink_to(real_engine)
        env = {"PATH": str(link_dir) + os.pathsep + "/usr/bin:/bin"}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(cli_main, "find_installed_universal_engine", side_effect=RuntimeError("none")):
                found = cli_main._find_arcane_ltx25(None)
                self.assertEqual(found, real_ltx.resolve())
                # Candidate without execute permission is not accepted on POSIX.
                real_ltx.chmod(0o644)
                with self.assertRaises(ValueError):
                    cli_main._find_arcane_ltx25(None)


class Ltx25HttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_ctx.name)
        self.addCleanup(self.tmp_ctx.cleanup)
        self.model_dir = self.tmp / "model"
        self.model_dir.mkdir()
        self.out_dir = self.tmp / "outputs"
        self.out_dir.mkdir()
        self.mock_bin = self.tmp / "arcane_ltx25"
        self.mock_bin.write_text(MOCK_SOURCE, encoding="utf-8")
        self.mock_bin.chmod(0o755)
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
            "video_output_dir": str(self.out_dir),
            "video_binary": str(self.mock_bin),
        }
        kwargs.update(video_kwargs)
        handler_cls = server.make_http_handler(pool, None, "mock", "ltx-2.5", ["0"], 0, **kwargs)
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        self._servers.append((httpd, thread))
        return httpd.server_address[1], handler_cls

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
        lines = header_blob.decode("latin-1").split("\r\n")
        status = int(lines[0].split()[1])
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        return status, headers, json.loads(body.decode("utf-8"))

    def assert_no_leftover_temp_tokens(self):
        # Response bytes are written just before the handler's finally releases the lock and temp tokens.
        deadline = time.monotonic() + 3.0
        while server._VIDEO_GENERATION_LOCK.locked() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(server._VIDEO_GENERATION_LOCK.locked())
        self.assertEqual(list(self.tmp.rglob(".tokens-*")), [])

    def valid_payload(self):
        return {
            "tokens": [101, 102, 103],
            "width": 256,
            "height": 256,
            "frames": 25,
            "fps": 24,
            "seed": 42,
        }

    def test_503_when_unconfigured(self):
        port, _ = self.start_server(video_model_dir=None, video_output_dir=None, video_binary=None)
        status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 503)
        self.assertEqual(body, {
            "error": {"message": "video generation is not configured", "type": "service_unavailable"}
        })

    def test_400_on_invalid_dimensions_tokens_unknown_fields_and_bad_json(self):
        port, _ = self.start_server()
        bad_payloads = []
        for field, value in (
            ("width", -64), ("width", 0), ("width", "512"), ("width", 999999), ("width", True),
            ("height", -1), ("height", 100000), ("frames", 0), ("frames", -9), ("frames", 1.5),
            ("fps", 0), ("fps", -24), ("seed", -1), ("seed", "42"),
            ("tokens", "101,102"), ("tokens", [101, "x"]), ("tokens", [101, -2]), ("tokens", []), ("tokens", [True]),
            ("no_mp4", "yes"),
        ):
            bad = self.valid_payload()
            bad[field] = value
            bad_payloads.append(bad)
        missing_tokens = self.valid_payload()
        del missing_tokens["tokens"]
        bad_payloads.append(missing_tokens)
        both = self.valid_payload()
        both["tokens_file"] = "tokens.txt"
        bad_payloads.append(both)
        unknown = self.valid_payload()
        unknown["surprise"] = 1
        bad_payloads.append(unknown)
        for bad in bad_payloads:
            status, body = self.post(port, bad)
            self.assertEqual(status, 400, (bad, body))
        status, _ = self.post(port, None, raw=b"{not valid json")
        self.assertEqual(status, 400)

    def test_400_on_path_traversal_and_outside_output_paths(self):
        port, _ = self.start_server()
        for bad_out in ("../evil", "sub/../../evil", "..\\evil", "/etc/evil"):
            payload = self.valid_payload()
            payload["out"] = bad_out
            status, _ = self.post(port, payload)
            self.assertEqual(status, 400, bad_out)
        for bad_tokens in ("../../etc/passwd", "sub/../outside.txt", "/etc/passwd"):
            payload = self.valid_payload()
            del payload["tokens"]
            payload["tokens_file"] = bad_tokens
            status, _ = self.post(port, payload)
            self.assertEqual(status, 400, bad_tokens)
        # An absolute output path inside --video-output-dir is accepted.
        ok = self.valid_payload()
        ok["out"] = str(self.out_dir / "abs-prefix")
        status, _ = self.post(port, ok)
        self.assertEqual(status, 200)

    def test_429_when_busy_lock_held_and_recovers(self):
        port, handler_cls = self.start_server()
        self.assertIs(handler_cls.video_lock, server._VIDEO_GENERATION_LOCK)
        server._VIDEO_GENERATION_LOCK.acquire()
        try:
            status, _ = self.post(port, self.valid_payload())
            self.assertEqual(status, 429)
        finally:
            server._VIDEO_GENERATION_LOCK.release()
        status, _ = self.post(port, self.valid_payload())
        self.assertEqual(status, 200)

    def test_200_with_mock_receipt_and_tokens_file(self):
        port, _ = self.start_server()
        tokens_path = self.out_dir / "prompt-tokens.txt"
        tokens_path.write_text("11,22,33", encoding="utf-8")
        payload = {
            "tokens_file": "prompt-tokens.txt",
            "out": "clip-a",
            "width": 256,
            "height": 256,
            "frames": 25,
            "fps": 24,
            "seed": 7,
            "devices": "0,1,2,3",
            "no_256grf": True,
        }
        status, body = self.post(port, payload)
        self.assertEqual(status, 200, body)
        for key in ("id", "model", "output_prefix", "json_receipt", "media_files"):
            self.assertIn(key, body)
        self.assertTrue(Path(body["json_receipt"]).is_file())
        receipt = json.loads(Path(body["json_receipt"]).read_text(encoding="utf-8"))
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["engine"], "mock-arcane-ltx25")
        self.assertEqual(body["receipt"], receipt)
        mp4s = [p for p in body["media_files"] if p.endswith(".mp4")]
        self.assertEqual(len(mp4s), 1)
        self.assertTrue(Path(mp4s[0]).is_file())

    def test_tokens_file_rejects_cwd_tilde_absolute_and_symlinks(self):
        port, _ = self.start_server()
        cwd_tokens = self.tmp / "cwd-only-tokens.txt"
        cwd_tokens.write_text("7,8,9", encoding="utf-8")
        old_cwd = os.getcwd()
        try:
            os.chdir(self.tmp)
            # File exists in the current working directory, which is no longer an allowed root.
            payload = self.valid_payload()
            del payload["tokens"]
            payload["tokens_file"] = cwd_tokens.name
            status, _ = self.post(port, payload)
            self.assertEqual(status, 400)
        finally:
            os.chdir(old_cwd)

        # Tilde paths and absolute paths (even inside output_dir) are rejected.
        tilde_dir = self.out_dir / "~"
        tilde_dir.mkdir()
        (tilde_dir / "tokens.txt").write_text("1,2", encoding="utf-8")
        out_tokens = self.out_dir / "prompt-tokens.txt"
        out_tokens.write_text("1,2", encoding="utf-8")
        for bad_tokens in ("~/tokens.txt", "~", f"{tilde_dir}/tokens.txt", str(out_tokens), str(cwd_tokens)):
            with self.subTest(tokens_file=bad_tokens):
                payload = self.valid_payload()
                del payload["tokens"]
                payload["tokens_file"] = bad_tokens
                status, _ = self.post(port, payload)
                self.assertEqual(status, 400)

        # Symlink to a file inside another allowed root, symlink outside, and symlinked directory.
        model_tokens = self.model_dir / "real-tokens.txt"
        model_tokens.write_text("5,6,7", encoding="utf-8")
        outside_tokens = self.tmp / "outside-tokens.txt"
        outside_tokens.write_text("9,9,9", encoding="utf-8")
        (self.out_dir / "link-inside.txt").symlink_to(model_tokens)
        (self.out_dir / "link-outside.txt").symlink_to(outside_tokens)
        outside_dir = self.tmp / "outside-dir"
        outside_dir.mkdir()
        (outside_dir / "tokens.txt").write_text("1,2,3", encoding="utf-8")
        (self.out_dir / "linkdir").symlink_to(outside_dir, target_is_directory=True)
        for bad_tokens in ("link-inside.txt", "link-outside.txt", "linkdir/tokens.txt"):
            with self.subTest(symlink_tokens=bad_tokens):
                payload = self.valid_payload()
                del payload["tokens"]
                payload["tokens_file"] = bad_tokens
                status, _ = self.post(port, payload)
                self.assertEqual(status, 400)

        # A plain relative file in model_dir still works.
        ok = self.valid_payload()
        del ok["tokens"]
        ok["tokens_file"] = "real-tokens.txt"
        status, _ = self.post(port, ok)
        self.assertEqual(status, 200)
        self.assert_no_leftover_temp_tokens()

    def test_timeout_504_kills_process_group_releases_lock_and_cleans_temp(self):
        if os.name == "nt":
            self.skipTest("POSIX process-group signal check")
        port, _ = self.start_server(video_timeout=0.6)
        marker = self.tmp / "orphan-marker.txt"
        (self.tmp / "mock-child-marker.txt").write_text(str(marker), encoding="utf-8")
        (self.tmp / "mock-sleep.txt").write_text("30", encoding="utf-8")
        t0 = time.monotonic()
        status, body = self.post(port, self.valid_payload())
        elapsed = time.monotonic() - t0
        self.assertEqual(status, 504, body)
        self.assertLess(elapsed, 10.0)
        self.assert_no_leftover_temp_tokens()
        # Grandchild sleeps 2.0s before writing the marker; killpg must have killed it too.
        time.sleep(1.8)
        self.assertFalse(marker.exists(), "orphan child process survived timeout kill")
        (self.tmp / "mock-sleep.txt").unlink()
        (self.tmp / "mock-child-marker.txt").unlink()
        status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 200, body)
        self.assert_no_leftover_temp_tokens()

    def test_oserror_503_and_rc_500_release_lock_and_hide_paths(self):
        port, _ = self.start_server()
        with mock.patch.object(server.subprocess, "Popen",
                               side_effect=OSError("No such file: /private/secret/arcane_ltx25")):
            status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 503, body)
        self.assertNotIn("/private/secret", json.dumps(body))
        self.assert_no_leftover_temp_tokens()

        non_exec = self.tmp / "not-executable-ltx25"
        non_exec.write_text("echo hi\n", encoding="utf-8")
        non_exec.chmod(0o644)
        port2, _ = self.start_server(video_binary=str(non_exec))
        status, body = self.post(port2, self.valid_payload())
        self.assertEqual(status, 503, body)
        self.assert_no_leftover_temp_tokens()

        (self.tmp / "mock-rc.txt").write_text("9", encoding="utf-8")
        (self.tmp / "mock-stderr.txt").write_text(
            "Traceback in /secret/model/ltx25.safetensors\n", encoding="utf-8")
        (self.tmp / "mock-stdout.txt").write_text("loading /secret/stdout/path\n", encoding="utf-8")
        status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 500, body)
        dumped = json.dumps(body)
        self.assertIn("9", body["error"]["message"])
        self.assertNotIn("/secret/", dumped)
        self.assertNotIn("Traceback", dumped)
        self.assert_no_leftover_temp_tokens()
        (self.tmp / "mock-rc.txt").unlink()
        (self.tmp / "mock-stderr.txt").unlink()
        (self.tmp / "mock-stdout.txt").unlink()
        status, _ = self.post(port, self.valid_payload())
        self.assertEqual(status, 200)
        self.assert_no_leftover_temp_tokens()

    def test_media_files_prefix_collision_symlink_and_json_exclusion(self):
        port, _ = self.start_server()
        outside_media = self.tmp / "outside-media.mp4"
        outside_media.write_bytes(b"outside")
        (self.out_dir / "clip_audio.wav").write_bytes(b"wav")
        (self.out_dir / "clip2.mp4").write_bytes(b"other clip")
        (self.out_dir / "clip-old.mp4").write_bytes(b"other prefix")
        (self.out_dir / "clipper.mp4").write_bytes(b"other word")
        (self.out_dir / "clip_extra.mp4").symlink_to(outside_media)
        (self.out_dir / "clip_dir.mp4").mkdir()
        payload = self.valid_payload()
        payload["out"] = "clip"
        status, body = self.post(port, payload)
        self.assertEqual(status, 200, body)
        names = [Path(p).name for p in body["media_files"]]
        self.assertEqual(sorted(names), ["clip.mp4", "clip_audio.wav"], names)
        for p in body["media_files"]:
            self.assertTrue(Path(p).is_relative_to(self.out_dir.resolve()))
        self.assert_no_leftover_temp_tokens()

    def test_bad_content_length_array_and_nested_json_return_400(self):
        port, _ = self.start_server()
        good_body = json.dumps(self.valid_payload()).encode("utf-8")
        raw_requests = [
            b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            (b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nContent-Length: "
             + str(len(good_body)).encode() + b"\r\nContent-Length: "
             + str(len(good_body)).encode() + b"\r\n\r\n" + good_body),
            b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nContent-Length: +12\r\n\r\n",
            b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nContent-Length: \xb2\xb2\r\n\r\n",
            b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nContent-Length: \xd9\xa1\xd9\xa2\r\n\r\n",
            b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n",
        ]
        for raw_req in raw_requests:
            with self.subTest(raw=raw_req[:90]):
                status, _, body = self.raw_post(port, raw_req)
                self.assertEqual(status, 400, body)
        for bad_raw in (b"[]", b"null", b'"str"', b"[1,2,3]",
                        b'{"tokens":' + b"[" * 6000 + b"1" + b"]" * 6000 + b"}"):
            with self.subTest(json_prefix=bad_raw[:12]):
                status, _ = self.post(port, None, raw=bad_raw)
                self.assertEqual(status, 400)
        status, _ = self.post(port, self.valid_payload())
        self.assertEqual(status, 200)
        self.assert_no_leftover_temp_tokens()

    def test_prompt_rejected_and_fps_must_be_int(self):
        port, _ = self.start_server()
        with_prompt = self.valid_payload()
        with_prompt["prompt"] = "a red cat"
        status, _ = self.post(port, with_prompt)
        self.assertEqual(status, 400)
        for bad_fps in (24.5, 24.0, True, "24", 0, 241):
            payload = self.valid_payload()
            payload["fps"] = bad_fps
            status, _ = self.post(port, payload)
            self.assertEqual(status, 400, bad_fps)

    def test_http_unicode_devices_and_cors_retry_after_and_early_error_headers(self):
        port, _ = self.start_server()
        for bad_dev in ("٠,١", "1,²"):
            payload = self.valid_payload()
            payload["devices"] = bad_dev
            status, _ = self.post(port, payload)
            self.assertEqual(status, 400)
        payload = self.valid_payload()
        payload["devices"] = " 0,1 ,2 "
        status, _ = self.post(port, payload)
        self.assertEqual(status, 200)
        argv_log = self.tmp / "mock-argv.jsonl"
        argv = json.loads(argv_log.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(argv[argv.index("--devices") + 1], "0,1,2")

        server._VIDEO_GENERATION_LOCK.acquire()
        try:
            status, headers, _ = self.post_full(port, self.valid_payload())
            self.assertEqual(status, 429)
            self.assertEqual(headers.get("Retry-After"), "1")
            self.assertIn("Retry-After", headers.get("Access-Control-Expose-Headers", ""))
        finally:
            server._VIDEO_GENERATION_LOCK.release()

        # 503/429 headers reach the client before _discard_upload waits on an unread body.
        unconfigured_port = self.start_server(video_model_dir=None, video_output_dir=None,
                                              video_binary=None)[0]
        server._VIDEO_GENERATION_LOCK.acquire()
        try:
            for target_port in (port, unconfigured_port):
                with socket.create_connection(("127.0.0.1", target_port), timeout=5) as sock:
                    sock.sendall(
                        b"POST /v1/videos/generations HTTP/1.1\r\nHost: x\r\nContent-Length: 2000000\r\n\r\n{}"
                    )
                    t0 = time.monotonic()
                    received = b""
                    while b"\r\n\r\n" not in received:
                        chunk = sock.recv(4096)
                        if not chunk:
                            break
                        received += chunk
                    self.assertLess(time.monotonic() - t0, 0.6, "error response blocked on _discard_upload")
                    self.assertTrue(received.startswith(b"HTTP/1.1 4") or received.startswith(b"HTTP/1.1 503"),
                                    received[:60])
        finally:
            server._VIDEO_GENERATION_LOCK.release()
        self.assert_no_leftover_temp_tokens()


if __name__ == "__main__":
    unittest.main(verbosity=2)
