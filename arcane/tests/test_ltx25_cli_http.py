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
import shlex
import signal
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
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    argv = sys.argv[1:]
    here = Path(__file__).resolve().parent
    (here / "mock-ld-path.txt").write_text(os.environ.get("LD_LIBRARY_PATH", ""), encoding="utf-8")
    with (here / "mock-argv.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(argv) + "\\n")
    mode_file = here / "mock-sigterm-mode.txt"
    if mode_file.is_file():
        mode = mode_file.read_text(encoding="utf-8").strip()
        if mode == "ignore":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        elif mode == "coop":
            def on_term(signum, frame):
                (here / "mock-sigterm-received.txt").write_text(str(signum), encoding="utf-8")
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
    opts = {}
    flags = set()
    it = iter(argv)
    for item in it:
        if item in ("--no-256grf", "--no-audio-overlap", "--no-mp4"):
            flags.add(item)
        elif item.startswith("--"):
            opts[item] = next(it, None)
    out = opts.get("--out")
    produced = []
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        for ext in (".rgb24", ".wav"):
            Path(out + ext).write_bytes(b"mock-" + ext.encode("ascii"))
            produced.append(out + ext)
    if out and "--no-mp4" not in flags:
        Path(out + ".mp4").write_bytes(b"\\x00\\x00\\x00\\x18ftypmp42mock")
        produced.append(out + ".mp4")
    if out and opts.get("--json"):
        Path(opts["--json"]).parent.mkdir(parents=True, exist_ok=True)
        Path(opts["--json"]).write_text(json.dumps({
            "ok": rc == 0,
            "engine": "mock-arcane-ltx25",
            "seed": opts.get("--seed"),
            "width": opts.get("--width"),
            "files": [{"path": p, "bytes": Path(p).stat().st_size} for p in produced],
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
        self.tokens_file.write_text("2,101,102,103", encoding="utf-8")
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
            for bad in ("٠,١", "1,²", "０,１", "0,,1", "0,1,", "0,1,2", "0,0,1,2", "00,0,2,3"):
                with self.subTest(devices=bad):
                    self.assertEqual(
                        cli_main.main(self.base_args() + ["--devices", bad, "--binary", str(self.mock_bin)]),
                        1,
                    )
        self.assertEqual(self.read_argv_log(), [])
        rc = cli_main.main(self.base_args() + [
            "--devices", " 0, 1 ,2 ,3 ", "--binary", str(self.mock_bin),
        ])
        self.assertEqual(rc, 0)
        argv = self.read_argv_log()[0]
        self.assertEqual(argv[argv.index("--devices") + 1], "0,1,2,3")

    def test_cli_prepends_bundled_lib_to_ld_library_path(self):
        if os.name == "nt":
            self.skipTest("POSIX LD_LIBRARY_PATH check")
        pkg = self.tmp / "pkg"
        (pkg / "bin").mkdir(parents=True)
        (pkg / "lib").mkdir()
        bin_path = pkg / "bin" / "arcane_ltx25"
        bin_path.write_text(MOCK_SOURCE, encoding="utf-8")
        bin_path.chmod(0o755)
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/orig/lib"}):
            rc = cli_main.main(self.base_args() + ["--binary", str(bin_path)])
        self.assertEqual(rc, 0)
        ld_parts = (pkg / "bin" / "mock-ld-path.txt").read_text(encoding="utf-8").split(os.pathsep)
        self.assertEqual(ld_parts[0], str((pkg / "lib").resolve()))
        self.assertIn("/orig/lib", ld_parts[1:])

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
            "tokens": [2, 101, 102, 103],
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
        tokens_path.write_text("2,11,22,33", encoding="utf-8")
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
        cwd_tokens.write_text("2,7,8,9", encoding="utf-8")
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
        (tilde_dir / "tokens.txt").write_text("2,1,2", encoding="utf-8")
        out_tokens = self.out_dir / "prompt-tokens.txt"
        out_tokens.write_text("2,1,2", encoding="utf-8")
        for bad_tokens in ("~/tokens.txt", "~", f"{tilde_dir}/tokens.txt", str(out_tokens), str(cwd_tokens)):
            with self.subTest(tokens_file=bad_tokens):
                payload = self.valid_payload()
                del payload["tokens"]
                payload["tokens_file"] = bad_tokens
                status, _ = self.post(port, payload)
                self.assertEqual(status, 400)

        # Symlink to a file inside another allowed root, symlink outside, and symlinked directory.
        model_tokens = self.model_dir / "real-tokens.txt"
        model_tokens.write_text("2,5,6,7", encoding="utf-8")
        outside_tokens = self.tmp / "outside-tokens.txt"
        outside_tokens.write_text("2,9,9,9", encoding="utf-8")
        (self.out_dir / "link-inside.txt").symlink_to(model_tokens)
        (self.out_dir / "link-outside.txt").symlink_to(outside_tokens)
        outside_dir = self.tmp / "outside-dir"
        outside_dir.mkdir()
        (outside_dir / "tokens.txt").write_text("2,1,2,3", encoding="utf-8")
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
        # Strictly the current receipt's files: unlisted pre-existing clip_audio.wav is never scanned in.
        self.assertEqual(sorted(names), ["clip.mp4", "clip.rgb24", "clip.wav"], names)
        for p in body["media_files"]:
            self.assertTrue(Path(p).is_relative_to(self.out_dir.resolve()))
        self.assert_no_leftover_temp_tokens()

    def test_no_mp4_true_excludes_stale_mp4_from_prior_run(self):
        stale_mp4 = self.out_dir / "clip.mp4"
        stale_mp4.write_bytes(b"stale-mp4-from-earlier-run")
        port, _ = self.start_server()
        payload = self.valid_payload()
        payload["out"] = "clip"
        payload["no_mp4"] = True
        status, body = self.post(port, payload)
        self.assertEqual(status, 200, body)
        self.assertTrue(stale_mp4.is_file())
        names = sorted(Path(p).name for p in body["media_files"])
        self.assertEqual(names, ["clip.rgb24", "clip.wav"], names)
        self.assertFalse(any(p.endswith(".mp4") for p in body["media_files"]))
        self.assert_no_leftover_temp_tokens()

    def test_http_ld_library_path_prepends_sibling_lib(self):
        if os.name == "nt":
            self.skipTest("POSIX LD_LIBRARY_PATH check")
        pkg = self.tmp / "pkg"
        (pkg / "bin").mkdir(parents=True)
        (pkg / "lib").mkdir()
        bin_path = pkg / "bin" / "arcane_ltx25"
        bin_path.write_text(MOCK_SOURCE, encoding="utf-8")
        bin_path.chmod(0o755)
        port, _ = self.start_server(video_binary=str(bin_path))
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/prior/lib"}):
            status, body = self.post(port, self.valid_payload())
        self.assertEqual(status, 200, body)
        ld_parts = (pkg / "bin" / "mock-ld-path.txt").read_text(encoding="utf-8").split(os.pathsep)
        self.assertEqual(ld_parts[0], str((pkg / "lib").resolve()))
        self.assertIn("/prior/lib", ld_parts[1:])

    def test_timeout_sigterm_cooperative_then_sigkill_escalation(self):
        if os.name == "nt":
            self.skipTest("POSIX process-group signal check")
        # Cooperative child handles SIGTERM and exits within the grace window: no SIGKILL needed.
        mode_file = self.tmp / "mock-sigterm-mode.txt"
        mode_file.write_text("coop", encoding="utf-8")
        (self.tmp / "mock-sleep.txt").write_text("30", encoding="utf-8")
        self.addCleanup(lambda: (self.tmp / "mock-sleep.txt").unlink(missing_ok=True))
        port, _ = self.start_server(video_timeout=0.4)
        with mock.patch.object(server, "_VIDEO_TERM_GRACE_SECONDS", 3.0):
            with mock.patch.object(server.os, "killpg", wraps=os.killpg) as kpg:
                t0 = time.monotonic()
                status, body = self.post(port, self.valid_payload())
                elapsed = time.monotonic() - t0
        self.assertEqual(status, 504, body)
        self.assertTrue((self.tmp / "mock-sigterm-received.txt").is_file())
        sigs = [c.args[1] for c in kpg.call_args_list]
        self.assertIn(signal.SIGTERM, sigs)
        self.assertNotIn(signal.SIGKILL, sigs)
        self.assertLess(elapsed, 6.0)
        self.assert_no_leftover_temp_tokens()

        # Stubborn child ignores SIGTERM: server escalates to SIGKILL after grace and reaps it.
        mode_file.write_text("ignore", encoding="utf-8")
        (self.tmp / "mock-sigterm-received.txt").unlink(missing_ok=True)
        with mock.patch.object(server, "_VIDEO_TERM_GRACE_SECONDS", 0.5):
            with mock.patch.object(server.os, "killpg", wraps=os.killpg) as kpg:
                t0 = time.monotonic()
                status, body = self.post(port, self.valid_payload())
                elapsed = time.monotonic() - t0
        self.assertEqual(status, 504, body)
        sigs = [c.args[1] for c in kpg.call_args_list]
        self.assertIn(signal.SIGTERM, sigs)
        self.assertIn(signal.SIGKILL, sigs)
        self.assertLess(sigs.index(signal.SIGTERM), sigs.index(signal.SIGKILL))
        self.assertLess(elapsed, 5.0)
        self.assert_no_leftover_temp_tokens()

    def test_native_ltx_geometry_cards_fps_and_prompt_length_return_400(self):
        port, _ = self.start_server()
        bad_cases = []
        for field, value in (
            ("width", 100), ("height", 130), ("frames", 24), ("frames", 32),
            ("fps", 121), ("fps", 0), ("devices", "0,1"), ("devices", "0,1,2,3,4"),
            ("devices", "0,0,0,0"), ("tokens", [2] * 1025),
        ):
            bad = self.valid_payload()
            bad[field] = value
            bad_cases.append(bad)
        for bad in bad_cases:
            with self.subTest(bad=str(bad)[:100]):
                self.assertEqual(self.post(port, bad)[0], 400)
        self.assertEqual(list(self.tmp.glob("mock-argv.jsonl")), [])
        ok = self.valid_payload()
        ok["devices"] = "0,1,2,3"
        ok["tokens"] = [2] * 1024
        self.assertEqual(self.post(port, ok)[0], 200)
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
        payload["devices"] = " 0,1 ,2 ,3 "
        status, _ = self.post(port, payload)
        self.assertEqual(status, 200)
        argv_log = self.tmp / "mock-argv.jsonl"
        argv = json.loads(argv_log.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(argv[argv.index("--devices") + 1], "0,1,2,3")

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

    def read_http_argv(self):
        log = self.tmp / "mock-argv.jsonl"
        if not log.is_file():
            return []
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]

    def assert_rejected_cleanly(self, port, payload, expected_status=400):
        before_files = sorted(str(p.relative_to(self.tmp)) for p in self.tmp.rglob("*"))
        before_argv = len(self.read_http_argv())
        status, body = self.post(port, payload)
        self.assertEqual(status, expected_status, (payload, status, body))
        self.assertEqual(len(self.read_http_argv()), before_argv, f"child launched for {payload}")
        after_files = sorted(str(p.relative_to(self.tmp)) for p in self.tmp.rglob("*"))
        self.assertEqual(after_files, before_files, f"filesystem changed for rejected {payload}")
        self.assert_no_leftover_temp_tokens()

    def test_wave62_inline_tokens_11_bad_lanes_and_valid_fixtures(self):
        port, _ = self.start_server()
        bad_inline = [
            ("empty", []),
            ("over-1024", [2] * 1025),
            ("missing-bos-101", [101, 102, 103]),
            ("pad-first-not-bos", [1, 101, 102]),
            ("zero-token", [2, 0, 101]),
            ("negative-token", [2, -1, 101]),
            ("vocab-limit-262144", [2, 262144]),
            ("above-vocab", [2, 999999]),
            ("bool-token", [2, True]),
            ("float-token", [2, 101.0]),
            ("string-token", [2, "101"]),
        ]
        self.assertEqual(len(bad_inline), 11)
        for label, toks in bad_inline:
            with self.subTest(lane=label):
                payload = self.valid_payload()
                payload["tokens"] = toks
                self.assert_rejected_cleanly(port, payload)

        extra = []
        both = self.valid_payload()
        both["tokens_file"] = "whatever.txt"
        extra.append(both)
        string_toks = self.valid_payload()
        string_toks["tokens"] = "2,101"
        extra.append(string_toks)
        none_toks = self.valid_payload()
        none_toks["tokens"] = None
        extra.append(none_toks)
        for payload in extra:
            self.assert_rejected_cleanly(port, payload)

        ok = self.valid_payload()
        self.assertEqual(self.post(port, ok)[0], 200)
        ok_single = self.valid_payload()
        ok_single["tokens"] = [2]
        self.assertEqual(self.post(port, ok_single)[0], 200)
        self.assert_no_leftover_temp_tokens()

    def test_wave62_tokens_file_bad_lanes_and_valid_fixtures(self):
        port, _ = self.start_server()
        bad_files = [
            ("empty", b""),
            ("whitespace-only", b" \t\r\n "),
            ("double-comma", b"2,11,,33"),
            ("trailing-comma", b"2,11,33,"),
            ("space-separated", b"2 11 33"),
            ("plus-sign", b"+2,11"),
            ("float-notation", b"2,1e2"),
            ("hex-notation", b"2,0x10"),
            ("missing-bos", b"11,22,33"),
            ("pad-bos-1", b"1,11,22"),
            ("zero-token", b"2,0,11"),
            ("negative-token", b"2,-1,11"),
            ("vocab-bound", b"2,262144"),
            ("over-1024-tokens", (",".join(["2"] + ["11"] * 1024)).encode("ascii")),
            ("non-ascii-utf8", "2,11é".encode("utf-8")),
            ("fullwidth-digits", "2,１１".encode("utf-8")),
            ("invalid-utf8", b"2,11\xff\xfe"),
            ("oversize-65537", b"2,11" + b" " * (65536 - 4 + 1)),
        ]
        for label, data in bad_files:
            with self.subTest(lane=label):
                name = f"bad-{label}.txt"
                (self.model_dir / name).write_bytes(data)
                payload = self.valid_payload()
                del payload["tokens"]
                payload["tokens_file"] = name
                self.assert_rejected_cleanly(port, payload)

        exact = self.model_dir / "exact-64kib.txt"
        exact.write_bytes(b"2,11,22" + b" " * (65536 - len(b"2,11,22")))
        payload = self.valid_payload()
        del payload["tokens"]
        payload["tokens_file"] = exact.name
        self.assertEqual(self.post(port, payload)[0], 200)

        valid = self.model_dir / "valid-tokens.txt"
        valid.write_text("2,11,22,33", encoding="utf-8")
        payload = self.valid_payload()
        del payload["tokens"]
        payload["tokens_file"] = "valid-tokens.txt"
        self.assertEqual(self.post(port, payload)[0], 200)
        self.assert_no_leftover_temp_tokens()

    def test_wave62_model_id_10_lanes(self):
        port, _ = self.start_server()
        # Invalid model IDs first: zero child launch, zero created files.
        bad_models = [
            ("empty", ""),
            ("whitespace", "   \t "),
            ("unrelated-gpt", "gpt-4o"),
            ("unrelated-ltx3", "ltx-3.0"),
            ("non-string-int", 123),
            ("non-string-bool", True),
            ("non-string-list", ["ltx-2.5"]),
            ("non-string-dict", {"id": "ltx-2.5"}),
        ]
        for label, model in bad_models:
            with self.subTest(lane=label):
                payload = self.valid_payload()
                payload["model"] = model
                self.assert_rejected_cleanly(port, payload)

        # Unconfigured minimax-h3 must never fall through to LTX (400 or 503 accepted).
        for label, model in (("unconfigured-h3", "minimax-h3"), ("unconfigured-h3-alias", "h3-video")):
            with self.subTest(lane=label):
                payload = self.valid_payload()
                payload["model"] = model
                payload["out"] = f"must-not-run-{label}"
                before_files = sorted(str(p.relative_to(self.tmp)) for p in self.tmp.rglob("*"))
                before_argv = len(self.read_http_argv())
                status, body = self.post(port, payload)
                self.assertIn(status, (400, 503), body)
                self.assertEqual(len(self.read_http_argv()), before_argv)
                self.assertEqual(sorted(str(p.relative_to(self.tmp)) for p in self.tmp.rglob("*")), before_files)
                self.assertFalse((self.out_dir / f"must-not-run-{label}.mp4").exists())

        # 10 positive/default lanes: omit, null, canonical, aliases -> canonical ltx-2.5.
        good_models = [
            ("omit", None, True),
            ("null", None, False),
            ("canonical", "ltx-2.5", False),
            ("alias-ltx2.5", "ltx2.5", False),
            ("alias-ltx25-video", "LTX25-VIDEO", False),
        ]
        self.assertEqual(len(good_models), 5)
        for label, model, omit in good_models:
            with self.subTest(positive=label):
                payload = self.valid_payload()
                if omit:
                    payload.pop("model", None)
                else:
                    payload["model"] = model
                status, body = self.post(port, payload)
                self.assertEqual(status, 200, body)
                self.assertEqual(body["model"], "ltx-2.5")
        self.assert_no_leftover_temp_tokens()

    def test_wave62_unconfigured_h3_with_configured_h3_dir_and_ltx_only_dir(self):
        h3_dir = self.tmp / "h3-model"
        h3_dir.mkdir()
        h3_bin = self.tmp / "arcane_minimax_h3"
        h3_bin.write_text(MOCK_SOURCE, encoding="utf-8")
        h3_bin.chmod(0o755)
        port, _ = self.start_server(video_minimax_h3_model_dir=str(h3_dir),
                                    video_minimax_h3_binary=str(h3_bin))
        payload = self.valid_payload()
        payload["model"] = "minimax-h3"
        # H3 geometry differs; give valid H3 fields to confirm configured H3 reaches H3 binary, not LTX.
        payload.update({"width": 128, "height": 128, "frames": 121, "fps": 24, "tokens": [1, 5, 6]})
        status, body = self.post(port, payload)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["model"], "minimax-h3")
        argv_lines = (self.tmp / "mock-argv.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(str(h3_dir) in line for line in argv_lines))
        self.assert_no_leftover_temp_tokens()

    def test_wave62_18_geometry_fps_audio_rgb_device_lanes_http_and_dry_run(self):
        cli_tokens = self.model_dir / "cli-tokens.txt"
        cli_tokens.write_text("2,101,102,103", encoding="utf-8")

        def run_dry_run(overrides):
            args = [
                "video", "--model-dir", str(self.model_dir),
                "--tokens-file", str(cli_tokens), "--out", str(self.out_dir / "cli-clip"),
                "--dry-run", "--binary", str(self.mock_bin),
            ]
            for k, v in overrides.items():
                args.extend(["--" + k.replace("_", "-"), str(v)])
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = cli_main.main(args)
            return rc, out.getvalue(), err.getvalue()

        lanes = [
            ("width-not-mult-64", {"width": 100}),
            ("height-not-mult-64", {"height": 130}),
            ("width-zero", {"width": 0}),
            ("height-negative", {"height": -64}),
            ("frames-not-8n1", {"frames": 24}),
            ("frames-zero", {"frames": 0}),
            ("frames-negative", {"frames": -7}),
            ("fps-zero", {"fps": 0}),
            ("fps-121", {"fps": 121}),
            ("audio-latent-half-tie-even-zero", {"frames": 1, "fps": 50}),
            ("audio-latent-rounds-zero", {"frames": 1, "fps": 120}),
            ("rgb-over-2pow29-max-dims", {"width": 4096, "height": 4096, "frames": 17}),
            ("rgb-over-2pow29-mid-dims", {"width": 2048, "height": 4096, "frames": 45}),
            ("devices-three", {"devices": "0,1,2"}),
            ("devices-seven", {"devices": "0,1,2,3,4,5,6"}),
            ("devices-leading-zero-dup", {"devices": "00,0,2,3"}),
            ("devices-int32-overflow", {"devices": "0,1,2,2147483648"}),
            ("devices-negative", {"devices": "0,1,2,-1"}),
        ]
        self.assertEqual(len(lanes), 18)

        port, _ = self.start_server()
        for label, overrides in lanes:
            with self.subTest(lane=label):
                payload = self.valid_payload()
                payload.update(overrides)
                self.assert_rejected_cleanly(port, payload)
                rc, _, _ = run_dry_run(overrides)
                self.assertNotEqual(rc, 0, f"dry-run accepted invalid {label}: {overrides}")

        # Extra list-typed duplicate devices on HTTP.
        dup_list = self.valid_payload()
        dup_list["devices"] = [0, 0, 1, 2]
        self.assert_rejected_cleanly(port, dup_list)
        overflow_list = self.valid_payload()
        overflow_list["devices"] = [0, 1, 2, 2147483648]
        self.assert_rejected_cleanly(port, overflow_list)

        # HTTP-only 4096 side cap is preserved (RGB and geometry still within LTX limits).
        cap = self.valid_payload()
        cap["width"] = 4160
        self.assert_rejected_cleanly(port, cap)

        # Positive controls: omitted fields use defaults; ties-to-even 4.5 -> 4 audio latents; 6 devices.
        for label, overrides in (
            ("defaults-omitted", {}),
            ("audio-tie-4.5-rounds-to-4", {"frames": 9, "fps": 50}),
            ("max-audio-ok", {"frames": 17, "fps": 120}),
        ):
            with self.subTest(positive=label):
                payload = self.valid_payload()
                for k in ("width", "height", "frames", "fps"):
                    payload.pop(k, None)
                payload.update(overrides)
                self.assertEqual(self.post(port, payload)[0], 200)
                rc, printed, err = run_dry_run(overrides)
                self.assertEqual(rc, 0, err)
                argv = shlex.split(printed)
                for k, v in overrides.items():
                    flag = "--" + k.replace("_", "-")
                    self.assertIn(flag, argv)
                    self.assertEqual(argv[argv.index(flag) + 1], str(v))
                if not overrides:
                    for flag in ("--width", "--height", "--frames", "--fps", "--devices"):
                        self.assertNotIn(flag, argv)

        rc, printed, _ = run_dry_run({"width": 320, "height": 192, "frames": 17, "fps": 50,
                                      "devices": "0,1,2,3,4,5"})
        self.assertEqual(rc, 0)
        argv = shlex.split(printed)
        self.assertEqual(argv[argv.index("--width") + 1], "320")
        self.assertEqual(argv[argv.index("--height") + 1], "192")
        self.assertEqual(argv[argv.index("--devices") + 1], "0,1,2,3,4,5")
        self.assertFalse(any("cli-clip" in item for entry in self.read_http_argv() for item in entry))
        self.assertFalse(list(self.out_dir.glob("cli-clip*")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
