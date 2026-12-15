"""Offline HTTP/1.1 speech forwarding and exact-prefix session transactions (#406, #416)."""
import concurrent.futures
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, patch
import wave

if __package__:
    from . import universal_server as server
    # The shared handshake fixture imports the server as a standalone script.
    with patch.dict(sys.modules, universal_server=server):
        from .test_worker_capabilities import worker_with_handshake
else:
    import universal_server as server
    from test_worker_capabilities import worker_with_handshake


SPEECH = "/v1/audio/speech"
CHECKPOINTS = "/v1/sessions/checkpoints"
CHAT = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 1}
PCM = {"input": "first. second.", "response_format": "pcm", "stream": True}
METADATA = dict(sample_rate=24000, channels=1, sample_format="s16le", voices=["one"],
                formats=["wav", "pcm"], streaming=True, backend="test", model="tone", device="cpu",
                loaded=True, load_ms=42, vram_bytes=123456)


def make_wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(b"\x01\x02" * 8)
    return buf.getvalue()


class SpeechFixture(server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, raw, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Arcane-Audio-Backend", "test")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.server.unavailable:
            self.reply(503, b"{}")
        elif self.path == "/health":
            self.reply(200, json.dumps({"status": "ready", **METADATA}).encode())
        elif self.path == "/v1/audio/voices":
            self.reply(200, b'{"voices":["one"]}')
        else:
            self.reply(404, b"{}")

    def do_POST(self):
        if self.path != SPEECH or self.request_version != "HTTP/1.1":
            self.reply(404, b"{}")
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(req)
        if req.get("input") == "disconnect":
            self.close_connection = True
            return
        if "error" in req:
            self.reply(req["error"], b'{"error":"upstream"}')
            return
        raw_fmt = req.get("response_format")
        fmt = (("pcm" if req.get("stream") is True else "wav") if raw_fmt in (None, "") else
               str(raw_fmt).strip().lower())
        if fmt != "pcm":
            self.reply(200, make_wav(), "audio/wav")
            return
        if not req.get("stream"):
            self.reply(200, b"xy", "audio/pcm")
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/pcm")
        self.send_header("X-Arcane-Audio-Sample-Rate", "24000")
        self.send_header("X-Arcane-Audio-Channels", "1")
        self.send_header("X-Arcane-Audio-Voice", "one")
        self.send_header("X-Arcane-Audio-Sample-Format", "s16le")
        self.send_header("X-Arcane-Audio-Backend", "test")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.write(b"2\r\nab\r\n")
        self.wfile.flush()
        if not self.server.release.wait(5):
            self.close_connection = True
            return
        if req.get("abort"):
            # Keep the response unfinished. A proxy draining it will deadlock until timeout.
            self.connection.settimeout(3)
            try:
                self.wfile.write(b"2\r\ncd\r\n2\r\nef\r\n")
                self.wfile.flush()
                if self.connection.recv(1) == b"":
                    self.server.aborted.set()
            except ConnectionError:
                self.server.aborted.set()
            except socket.timeout:
                pass
            self.close_connection = True
            return
        self.wfile.write(b"2\r\ncd\r\n0\r\n\r\n")


class Tokenizer:
    def encode(self, text, parse_special=True):
        return [3, 4, 5] if "hello" in text else []

    def piece_bytes(self, tid):
        return b"ok"


class HttpCase(unittest.TestCase):
    def listen(self, handler):
        listener = server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=listener.serve_forever, args=(.01,))
        thread.start()
        self.addCleanup(listener.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(listener.shutdown)
        return listener

    def upstream(self):
        self.up = self.listen(SpeechFixture)
        self.up.release = threading.Event()
        self.up.aborted = threading.Event()
        self.up.requests = []
        self.up.unavailable = False
        self.addCleanup(self.up.release.set)
        return f"http://127.0.0.1:{self.up.server_port}/v1"

    def start(self, *, capable=False, **kwargs):
        self.engine = worker_with_handshake(b"@@CAP prefix_ckpt=%d\n" % capable)
        self.engine._write_all = self.write
        self.writes = []
        self.saved = set()
        self.restore = 0
        self.failure = None
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", self.engine, None)])
        handler = server.make_http_handler(pool, Tokenizer(), "mock", "fixture", ["0"], 0, **kwargs)
        self.address = self.listen(handler).server_address

    def write(self, wire):
        # Use the production EngineWorker reader and lock, including its cancellation drain.
        self.assertTrue(self.engine.lock.locked())
        self.assertFalse(self.engine._rx_buf)
        self.writes.append(wire)
        for line in wire.splitlines():
            verb, *args = line.split()
            if verb == b"R":
                reply = b"@@OK"
            elif verb == b"F":
                reply = b"@@FED %d 6 1.00 restored=%d eval=%d restore_ms=0.1" % (
                    len(args), self.restore, len(args) - self.restore)
            elif verb == b"G":
                reply = b"@@ERR failed G: fixture" if self.failure == "G" else b"@@TOK 6\n@@DONE 1 0.2"
            elif verb == b"PC":
                if args == [b"purge"]:
                    reply = b"@@PCOK purge removed=%d" % len(self.saved)
                    self.saved.clear()
                else:
                    op, key = args
                    if self.failure == op.decode():
                        reply = b"@@ERR bad_request PC: fixture"
                    elif op == b"load":
                        reply = (b"@@PCOK load %s positions=2 bytes=128 ms=0.5" % key if key in self.saved
                                 else b"@@PCMISS not_found 0.25")
                    elif op == b"save":
                        self.saved.add(key)
                        reply = b"@@PCOK save %s positions=2 bytes=128 ms=0.5 evicted=0" % key
                    else:
                        self.assertEqual(op, b"delete")
                        reply = b"@@PCOK delete %s removed=%d" % (key, key in self.saved)
                        self.saved.discard(key)
            else:
                self.fail("unexpected worker command")
            self.engine._rx_buf.extend(reply + b"\n")

    @contextlib.contextmanager
    def open_request(self, path, payload=None, headers=None, method=None):
        with contextlib.closing(http.client.HTTPConnection(*self.address, timeout=3)) as conn:
            body = payload if payload is None or isinstance(payload, bytes) else json.dumps(payload)
            conn.request(method or ("POST" if payload is not None else "GET"), path, body,
                         {"Content-Type": "application/json", **(headers or {})})
            with conn.getresponse() as resp:
                yield resp

    def request(self, *args, **kwargs):
        with self.open_request(*args, **kwargs) as resp:
            return resp.status, resp.headers, resp.read()

    def health(self):
        status, _, raw = self.request("/health")
        self.assertEqual(status, 200)
        return json.loads(raw)


class SpeechTests(HttpCase):
    def test_disabled_cost_and_unchanged_chat(self):
        with patch.object(server.TtsHelper, "from_spec") as create:
            self.start()
            health = self.health()
            self.assertIs(health["tts_helper"], False)
            self.assertEqual(health["tts"], {"enabled": False})
            for path, body in [(SPEECH, PCM), ("/audio/speech", {}), ("/v1/audio/voices", None)]:
                status, _, raw = self.request(path, body)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(raw)["error"]["message"], server._TTS_HELPER_HINT)
            status, headers, raw = self.request("/v1/chat/completions", CHAT)
            self.assertEqual(status, 200, raw)
            self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "ok")
            self.assertNotIn("X-Arcane-Session", headers)
            self.assertEqual(self.writes, [b"R\nF 3 4 5\nG 1\n"])
            create.assert_not_called()

    def test_voices_metadata_and_upstream_restarts(self):
        self.start(tts_helper=self.upstream() + "/audio/speech")
        health = self.health()
        self.assertIs(health["tts_helper"], True)
        self.assertEqual(health["tts"], {"enabled": True, **METADATA})
        for path in ("/audio/voices", "/v1/audio/voices"):
            status, _, raw = self.request(path)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw), {"voices": ["one"]})
        self.up.unavailable = True
        self.assertEqual(self.request("/audio/voices")[0], 502)
        self.assertEqual(self.health()["tts"], health["tts"])
        self.assertFalse(self.writes)

    def test_cors_explicit_and_env(self):
        allowed = "http://localhost:3000"
        with patch.dict(os.environ, ARCANE_CORS_ORIGINS=allowed + ", http://127.0.0.1:5173"):
            self.start()
        for origin in (allowed, "http://127.0.0.1:5173", "http://localhost:30000"):
            status, headers, _ = self.request(SPEECH, headers={"Origin": origin}, method="OPTIONS")
            self.assertEqual(status, 204)
            self.assertEqual(headers["Vary"], "Origin")
            if origin.endswith("30000"):
                self.assertNotIn("Access-Control-Allow-Origin", headers)
                continue
            self.assertEqual(headers["Access-Control-Allow-Origin"], origin)
            self.assertEqual(headers["Access-Control-Allow-Headers"], "Content-Type, Authorization, X-Arcane-Session")
            for suffix in ("Replica", "Session", "Prefix-Restored", "Audio-Sample-Rate", "Audio-Channels",
                           "Audio-Sample-Format", "Audio-Voice", "Audio-Backend"):
                self.assertIn("X-Arcane-" + suffix, headers["Access-Control-Expose-Headers"].split(", "))

    def test_wav_pcm_and_error_status(self):
        self.start(tts_helper=self.upstream())
        status, headers, data = self.request("/audio/speech", {"input": "hi", "stream": True, "response_format": "wav"})
        self.assertEqual((status, data), (200, make_wav()))
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertEqual(headers["Content-Length"], str(len(data)))
        self.assertEqual(headers["X-Arcane-Audio-Backend"], "test")
        self.assertEqual(headers["Access-Control-Allow-Origin"], "*")
        status, headers, data = self.request(SPEECH, {**PCM, "stream": False})
        self.assertEqual((status, headers["Content-Length"], data), (200, "2", b"xy"))
        for code in (400, 413, 503):
            status, headers, data = self.request(SPEECH, {**PCM, "error": code})
            self.assertEqual((status, data), (code, b'{"error":"upstream"}'))
            self.assertEqual(int(headers["Content-Length"]), len(data))
            self.assertNotIn("Transfer-Encoding", headers)
        self.assertEqual(self.request(SPEECH, {"input": "disconnect"})[0], 502)
        count = len(self.up.requests)
        # This branch rejects the declared size before reading the body. Sending
        # a large body races the server's early 413 and socket close.
        self.assertEqual(self.request(
            SPEECH, method="POST", headers={"Content-Length": str(512 * 1024 + 1)}
        )[0], 413)
        self.assertEqual(self.request(SPEECH, b"[")[0], 400)
        self.assertEqual(self.request(SPEECH, [1])[0], 400)
        self.assertEqual(len(self.up.requests), count)

    def test_pcm_reaches_client_and_chat_finishes_before_last_chunk(self):
        origin = "http://localhost:3000"
        self.start(tts_helper=self.upstream(), cors_origins=origin)
        with self.open_request(SPEECH, PCM, {"Origin": origin}) as resp:
            self.assertEqual((resp.status, resp.version, resp.chunked), (200, 11, True))
            self.assertEqual(resp.headers["Content-Type"], "audio/pcm")
            self.assertEqual(resp.headers["X-Arcane-Audio-Sample-Rate"], "24000")
            self.assertEqual(resp.headers["Access-Control-Allow-Origin"], origin)
            self.assertNotIn("Content-Length", resp.headers)
            self.assertEqual(resp.read1(1024), b"ab")
            self.assertEqual(self.up.requests, [PCM])
            self.assertEqual(self.request("/v1/chat/completions", CHAT)[0], 200)
            self.up.release.set()
            self.assertEqual(resp.read(), b"cd")

    def test_abort_closes_unfinished_upstream(self):
        self.start(tts_helper=self.upstream())
        with socket.create_connection(self.address, timeout=3) as client:
            body = json.dumps({**PCM, "abort": True}).encode()
            client.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\n"
                           b"Content-Length: %d\r\n\r\n" % len(body) + body)
            with client.makefile("rb") as stream:
                self.assertIn(b"200", stream.readline())
                while (line := stream.readline()) and line != b"\r\n":
                    pass
                self.assertEqual(stream.read(7), b"2\r\nab\r\n")
            client.shutdown(socket.SHUT_RDWR)
        self.up.release.set()
        self.assertTrue(self.up.aborted.wait(2), "upstream did not see EOF after downstream write failed")

    def test_command_template(self):
        script = ("import pathlib,sys; assert sys.argv[1]=='a b {' + 'wav}'; "
                  f"pathlib.Path(sys.argv[2]).write_bytes({make_wav()!r})")
        spec = "cmd:" + shlex.join([sys.executable, "-c", script, "{text}", "{wav}"])
        self.start(tts_helper=spec)
        status, headers, raw = self.request(SPEECH, {"input": "a b {wav}"})
        self.assertEqual((status, headers["Content-Type"], raw), (200, "audio/wav", make_wav()))
        self.assertEqual(self.request(SPEECH, {"input": "a b {wav}"})[0], 200)
        self.assertEqual(self.request(SPEECH, {"input": "a b {wav}", "response_format": "WAV"})[0], 200)
        self.assertEqual(self.request(SPEECH, {"input": "a b {wav}", "response_format": None})[0], 200)
        self.assertEqual(self.request(SPEECH, PCM)[0], 400)
        self.assertEqual(self.request(SPEECH, {"input": "hi", "stream": True})[0], 400)
        self.assertEqual(self.request(SPEECH, {"input": "x" * 65537})[0], 400)
        self.assertEqual(self.request(SPEECH, {})[0], 400)

    def test_command_template_blocks_leading_dash_flag_without_double_dash(self):
        script = ("import pathlib,sys; assert sys.argv[1].startswith(' -'); "
                  f"pathlib.Path(sys.argv[2]).write_bytes({make_wav()!r})")
        spec = "cmd:" + shlex.join([sys.executable, "-c", script, "{text}", "{wav}"])
        self.start(tts_helper=spec)
        status, _, raw = self.request(SPEECH, {"input": "-bad-flag"})
        self.assertEqual((status, raw), (200, make_wav()))

    def test_streaming_pcm_omitted_or_uppercase_format(self):
        self.start(tts_helper=self.upstream())
        for payload in ({"input": "first. second.", "stream": True},
                        {"input": "first. second.", "response_format": "PCM", "stream": True}):
            with self.subTest(payload=payload):
                self.up.release.clear()
                with self.open_request(SPEECH, payload) as resp:
                    self.assertEqual((resp.status, resp.chunked), (200, True))
                    self.assertEqual(resp.read1(1024), b"ab")
                    self.up.release.set()
                    self.assertEqual(resp.read(), b"cd")

    def test_lazy_child_lifetime_and_cached_health(self):
        self.upstream()
        stopped = threading.Event()
        child = Mock(poll=Mock(return_value=None))
        child.wait.side_effect = lambda **kw: stopped.set()
        launch = Mock(return_value=child)
        with (patch.object(server, "_free_local_port", return_value=self.up.server_port),
              patch.dict(os.environ, ARCANE_TTS_PYTHON=sys.executable)):
            helper = server.TtsHelper.from_spec("tts:kokoro@xpu:5", idle_ttl=.05, popen=launch, start_timeout=2)
            self.addCleanup(helper.close)
            self.start(tts_helper=helper)
            before = self.health()["tts"]
            self.assertEqual((before["loaded"], before["model"], before["device"]), (False, "kokoro", "xpu:5"))
            launch.assert_not_called()
            with self.open_request(SPEECH, PCM) as resp:
                self.assertEqual(resp.read1(2), b"ab")
                argv = launch.call_args.args[0]
                self.assertEqual(argv, [sys.executable, str(Path(server.__file__).with_name("tts_helper_server.py")),
                                        "--host", "127.0.0.1", "--port", str(self.up.server_port),
                                        "--model", "kokoro", "--device", "xpu:5"])
                self.assertFalse(stopped.wait(.12))
                self.up.release.set()
                self.assertEqual(resp.read(), b"cd")
            self.assertTrue(stopped.wait(2))
            after_reap = self.health()["tts"]
            self.assertEqual(after_reap["sample_rate"], 24000)
            self.assertIs(after_reap["loaded"], False)
            self.assertNotIn("vram_bytes", after_reap)
            launch.assert_called_once()
            self.assertEqual(self.request("/audio/voices")[0], 200)
            self.assertEqual(launch.call_count, 2)

    def test_windows_managed_child_reaps_on_close_and_idle(self):
        class WindowsChild:
            pid = 42

            def __init__(self):
                self.calls = []

            def poll(self):
                return None

            def send_signal(self, sig):
                raise ValueError(f"Unsupported signal: {sig}")

            def terminate(self):
                self.calls.append("terminate")

            def wait(self, timeout):
                self.calls.append(("wait", timeout))
                return 1

        for phase in ("close", "idle"):
            with self.subTest(phase=phase):
                child = WindowsChild()
                helper = server.TtsHelper("http", "http://127.0.0.1:1/v1", process=child)
                with (patch.object(server.os, "name", "nt"),
                      patch.object(server.subprocess, "Popen", WindowsChild)):
                    if phase == "close":
                        helper.close()
                    else:
                        helper._idle_timer = threading.current_thread()
                        helper._reap_idle()
                self.assertIsNone(helper.process)
                self.assertEqual(len(child.calls), 2)
                self.assertEqual(child.calls[0], "terminate")
                self.assertEqual(child.calls[1][0], "wait")
                self.assertGreater(child.calls[1][1], 0)
                self.assertIsNone(helper._idle_timer)

    def test_windows_managed_child_timeout_escalates_and_waits(self):
        child = Mock(spec=subprocess.Popen)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("helper", 60), 1]
        with patch.object(server.os, "name", "nt"):
            server.VisionHelper._reap(child)
        child.send_signal.assert_not_called()
        child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()
        self.assertEqual(len(child.wait.call_args_list), 2)
        for wait in child.wait.call_args_list:
            self.assertGreater(wait.kwargs["timeout"], 0)

    def test_managed_loopback_process(self):
        # Use the fixture as the child even in source bundles without a synthesis backend.
        child_code = """
import argparse
from test_tts_and_session_406 import SpeechFixture, server
p = argparse.ArgumentParser()
for flag in ('host', 'port', 'model', 'device'):
    p.add_argument('--' + flag, required=True)
a = p.parse_args()
assert (a.host, a.model, a.device) == ('127.0.0.1', 'mms', 'cpu')
with server.ThreadingHTTPServer((a.host, int(a.port)), SpeechFixture) as listener:
    listener.unavailable = False
    listener.requests = []
    try:
        listener.serve_forever()
    except KeyboardInterrupt:
        pass
"""

        def launch(argv, **kw):
            return subprocess.Popen([sys.executable, "-c", child_code, *argv[2:]],
                                    cwd=Path(__file__).parent, **kw)

        helper = server.TtsHelper.from_spec("tts:mms@cpu", popen=launch, start_timeout=8)
        self.addCleanup(helper.close)
        child = helper.process
        self.start(tts_helper=helper)
        self.assertEqual(self.health()["tts"]["sample_rate"], 24000)
        self.assertEqual(self.request(SPEECH, {"input": "hello"})[2], make_wav())
        helper.close()

        def assert_stopped(owner, original):
            self.assertIsNone(owner.process)
            self.assertIsNotNone(original.returncode)
            address = ("127.0.0.1", server.urlsplit(owner.target).port)
            with self.assertRaises(ConnectionRefusedError), socket.create_connection(address, timeout=5):
                pass

        assert_stopped(helper, child)
        lazy = server.TtsHelper.from_spec("tts:mms@cpu", popen=launch, start_timeout=8, idle_ttl=.05)
        self.addCleanup(lazy.close)
        with lazy._use_child():
            child = lazy.process
            self.assertIsNone(child.poll())
        # The timer clears its own reference under this lock before reaping.
        with lazy._child_lock:
            timer = lazy._idle_timer
        if timer is not None:
            timer.join(timeout=8)
            self.assertFalse(timer.is_alive())
        assert_stopped(lazy, child)

    def test_listener_failure_reaps_helper_and_forwards_cache_args(self):
        pool = Mock()
        pool.primary.engine = worker_with_handshake(b"@@READY tok=1\n")
        helper = Mock(kind="http")
        with (patch.object(server, "_spawn_replicas", return_value=pool) as spawn,
              patch.object(server, "NativeEngineTokenizer"),
              patch.object(server.signal, "signal"),
              patch.object(server.TtsHelper, "from_spec", return_value=helper) as create,
              patch.object(server, "ThreadingHTTPServer", side_effect=OSError("bind failed"))):
            with self.assertRaisesRegex(OSError, "bind failed"):
                server.main(["--engine-bin", "mock", "--model", "fixture", "--tts-helper", "http://localhost:9",
                             "--tts-helper-idle-ttl", "5", "--prefix-cache-dir", "cache",
                             "--prefix-cache-max-bytes", "128"])
        self.assertEqual(spawn.call_args.kwargs["prefix_cache_dir"], "cache")
        self.assertEqual(spawn.call_args.kwargs["prefix_cache_max_bytes"], 128)
        self.assertEqual(create.call_args.kwargs["idle_ttl"], 5)
        helper.close.assert_called_once_with()
        pool.close.assert_called_once_with()

    @unittest.skipUnless(Path(server.__file__).with_name("tts_helper_server.py").is_file(),
                         "SKIPPED live tone subprocess, tts_helper_server.py absent")
    def test_live_tone(self):
        helper = server.TtsHelper.from_spec("tts:tone", start_timeout=20)
        self.addCleanup(helper.close)
        child = helper.process
        self.start(tts_helper=helper)
        self.assertTrue(self.health()["tts"]["enabled"])
        self.assertEqual(self.request("/v1/audio/voices")[0], 200)
        status, headers, raw = self.request(SPEECH, {"input": "Hello.", "response_format": "wav"})
        self.assertEqual((status, raw[:4]), (200, b"RIFF"))
        self.assertEqual(int(headers["Content-Length"]), len(raw))
        status, headers, raw = self.request(SPEECH, PCM)
        self.assertEqual((status, headers["Transfer-Encoding"]), (200, "chunked"))
        self.assertGreater(len(raw), 0)
        metadata = self.health()["tts"]
        self.assertEqual(metadata["backend"], "tone")
        self.assertEqual(metadata["device"], "cpu")
        self.assertEqual(metadata["sample_rate"], int(headers["X-Arcane-Audio-Sample-Rate"]))
        self.assertEqual(metadata["sample_format"], headers["X-Arcane-Audio-Sample-Format"])
        helper.close()
        self.assertIsNotNone(child.poll())


class SessionTests(HttpCase):
    def test_cold_then_warm_chat_and_sse(self):
        self.start(capable=True, prefix_cache_dir="cache", prefix_cache_max_bytes=1024)
        self.assertEqual(self.health()["prefix_checkpoint"],
                         {"enabled": True, "dir_configured": True, "max_bytes": 1024})
        self.assertIs(self.health()["capabilities"]["prefix_ckpt"], True)
        wire = [b"R\n", b"PC load thread.1\n", b"F 3 4 5\nG 1\n", b"PC save thread.1\n", b"R\n"]
        for restored in (0, 2, 0):
            self.restore = restored
            self.writes.clear()
            if restored:
                status, headers, raw = self.request("/v1/completions", {"prompt": "hello", "max_tokens": 1,
                                                                        "stream": True, "arcane_session": "thread.1"})
                self.assertIn(b"data: [DONE]", raw)
            else:
                status, headers, raw = self.request("/v1/chat/completions", CHAT, {"X-Arcane-Session": "thread.1"})
                self.assertEqual(json.loads(raw)["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertEqual(status, 200, raw)
            self.assertEqual(headers["X-Arcane-Session"], "thread.1")
            # Even a successful load may have a different prompt. Only @@FED counts.
            self.assertEqual(headers["X-Arcane-Prefix-Restored"], str(restored))
            self.assertEqual(self.writes, wire)

    def test_invalid_ids_rejected_before_worker(self):
        self.start(capable=True, prefix_cache_dir="cache")
        for key in ("", "../x", ".hidden", "_key", "a.lock", "a\n", "x y", "🙂", "a" * 65, None, 3):
            with self.subTest(key=key):
                self.assertEqual(self.request("/v1/chat/completions", {**CHAT, "arcane_session": key})[0], 400)
                self.assertEqual(self.request(CHECKPOINTS, {"action": "delete", "id": key})[0], 400)
        self.assertEqual(self.request("/v1/chat/completions", CHAT, {"X-Arcane-Session": "a.lock"})[0], 400)
        self.assertEqual(self.request("/v1/chat/completions", {**CHAT, "arcane_session": "a"},
                                      {"X-Arcane-Session": "b"})[0], 400)
        for body in ({"action": "other"}, {"action": "save"}, {"action": "purge", "id": "x"}, {}):
            self.assertEqual(self.request(CHECKPOINTS, body)[0], 400)
        self.assertEqual(self.writes, [])

    def test_explicit_pc_commands_and_replies(self):
        self.start(capable=True, prefix_cache_dir="cache")

        def checkpoint(action, **params):
            status, _, raw = self.request(CHECKPOINTS, {"action": action, **params})
            self.assertEqual(status, 200, raw)
            return json.loads(raw)

        self.assertEqual(checkpoint("load", id="a")["miss"], "not_found")
        self.assertEqual(self.request("/v1/chat/completions", CHAT)[0], 200)
        self.assertEqual(checkpoint("save", id="a")["bytes"], 128)
        self.assertEqual(checkpoint("load", id="a")["positions"], 2)
        self.assertEqual(checkpoint("delete", id="a")["removed"], 1)
        self.assertEqual(checkpoint("delete", id="a")["removed"], 0)
        self.saved.update((b"b", b"c"))
        self.assertEqual(checkpoint("purge")["removed"], 2)
        self.assertEqual(self.writes[-3:], [b"PC delete a\n", b"PC delete a\n", b"PC purge\n"])

    def test_unsupported_worker(self):
        self.start()
        self.assertEqual(self.request(CHECKPOINTS, {"action": "purge"})[0], 501)
        self.assertEqual(self.request("/v1/chat/completions", CHAT, {"X-Arcane-Session": "a"})[0], 200)
        self.assertEqual(self.writes, [b"R\nF 3 4 5\nG 1\n"])

    def test_errors_and_cancellation_do_not_save(self):
        self.start(capable=True, prefix_cache_dir="cache")
        for self.failure, status in [("load", 400), ("G", 502)]:
            code, _, raw = self.request("/v1/chat/completions", CHAT, {"X-Arcane-Session": "a"})
            self.assertEqual(code, status, raw)
            self.assertEqual(self.writes[-1], b"R\n")
        self.failure = None
        cancel = threading.Event()
        with self.assertRaises(concurrent.futures.CancelledError):
            self.engine.generate_with_reason([3, 4, 5], 1, [], lambda tid: cancel.set(),
                                             session_id="a", cancel_event=cancel)
        self.assertEqual(self.writes[-1], b"R\n")
        with self.assertRaises(BrokenPipeError):
            self.engine.generate_with_reason([3, 4, 5], 1, [], lambda tid: None,
                                             session_id="a", on_flush=Mock(side_effect=BrokenPipeError))
        self.assertNotIn(b"PC save a\n", self.writes)
        self.assertFalse(self.saved)
        self.assertEqual(self.request("/v1/chat/completions", CHAT, {"X-Arcane-Session": "a"})[0], 200)
        self.assertEqual(self.saved, {b"a"})

    def test_opportunistic_pc_save_errors_and_text_stop_do_not_fail_reply_or_recover(self):
        self.start(capable=True, prefix_cache_dir="cache", prefix_cache_max_bytes=128)
        orig_write = self.write

        def custom_write(wire):
            if b"PC save tiny" in wire:
                self.assertTrue(self.engine.lock.locked())
                self.writes.append(wire)
                for line in wire.splitlines():
                    verb, *_ = line.split()
                    if verb == b"PC":
                        reply = b"@@ERR bad_request PC: save needs a sequence of at least 2 positions (have 1)"
                    elif verb == b"R":
                        reply = b"@@OK"
                    else:
                        continue
                    self.engine._rx_buf.extend(reply + b"\n")
                return
            if b"PC save big" in wire:
                self.assertTrue(self.engine.lock.locked())
                self.writes.append(wire)
                for line in wire.splitlines():
                    verb, *_ = line.split()
                    if verb == b"PC":
                        reply = b"@@ERR prefix_ckpt_too_large bytes=999 max_bytes=128"
                    elif verb == b"R":
                        reply = b"@@OK"
                    else:
                        continue
                    self.engine._rx_buf.extend(reply + b"\n")
                return
            orig_write(wire)

        self.engine._write_all = custom_write
        for sid in ("tiny", "big"):
            st, _, raw = self.request("/v1/chat/completions", {**CHAT, "stream": True}, {"X-Arcane-Session": sid})
            self.assertEqual(st, 200, raw)
            self.assertIn(b"data: [DONE]", raw)
            self.assertNotIn(b'"error"', raw)
            self.assertEqual(self.writes[-1], b"R\n")
        # Explicit checkpoint save > max_bytes returns HTTP 400 (ChatRequestError), not 502.
        st_explicit, _, _ = self.request(CHECKPOINTS, {"action": "save", "id": "big"})
        self.assertEqual(st_explicit, 400)
        # Multi-token text stop triggers cancel_ev after @@DONE without recovery_resets.
        st_stop, _, raw_stop = self.request(
            "/v1/chat/completions", {**CHAT, "stop": ["ok"]}, {"X-Arcane-Session": "stop1"})
        self.assertEqual(st_stop, 200, raw_stop)
        self.assertEqual(json.loads(raw_stop)["choices"][0]["finish_reason"], "stop")
        self.assertEqual(self.engine.recovery_resets, 0)

    def test_launch_options_and_validation(self):
        args = ["--engine-bin", "engine", "--model", "fixture"]
        with patch.dict(os.environ, ARCANE_CORS_ORIGINS="http://example.test"):
            parsed = server.build_arg_parser().parse_args(args)
            self.assertEqual(parsed.cors_origins, "http://example.test")
            self.assertIsNone(parsed.tts_helper)
            self.assertEqual(parsed.tts_helper_idle_ttl, 0)
        self.assertEqual(server.parse_tts_helper_spec("tts:mms@cpu")[1][-2:], ("mms", "cpu"))
        self.assertEqual(server.parse_tts_helper_spec("tts")[1][-2:], ("auto", ""))
        with patch.object(server, "_spawn_replicas") as spawn, contextlib.redirect_stderr(io.StringIO()):
            for flags in (["--prefix-cache-dir", " "], ["--prefix-cache-max-bytes", "2"],
                          ["--prefix-cache-dir", "cache", "--prefix-cache-max-bytes", "0"],
                          ["--tts-helper-idle-ttl", "nan"], ["--tts-helper", "tts:mms@"],
                          ["--tts-helper", "cmd:missing-wav {text}"]):
                with self.assertRaises(SystemExit):
                    server.main(args + flags)
            spawn.assert_not_called()
        with (patch.object(server.subprocess, "Popen"),
              patch.object(server.EngineWorker, "_readline_bytes",
                           side_effect=[b"@@CAP prefix_ckpt=1\n", b"@@READY slots=1\n"])):
            pool = server._spawn_replicas(engine_bin="engine", on_card=None, card_groups=["0"],
                                          gguf="fixture", ctx=128, kv="f16", mtp=0, slots=1, ple="",
                                          mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
                                          prefix_cache_dir="cache", prefix_cache_max_bytes=4096)
            self.assertTrue(pool.primary.engine.supports_prefix_ckpt)
            cmd = pool.primary.engine.cmd
            self.assertEqual(cmd[cmd.index("--prefix-cache-dir") + 1], "cache")
            self.assertEqual(cmd[cmd.index("--prefix-cache-max-bytes") + 1], "4096")


if __name__ == "__main__":
    unittest.main()
