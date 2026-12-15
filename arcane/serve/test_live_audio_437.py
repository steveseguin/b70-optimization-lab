"""Loopback live audio protocol tests. The fixture recognizer matches entire PCM snapshots.

Timings include HTTP and helper dispatch. They measure neither ASR model speed nor accuracy.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import shlex
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

if __package__:
    from . import audio_helper_server as asr, universal_server as server
    from .test_admission_limit_438 import engine, generate
else:
    import audio_helper_server as asr
    import universal_server as server
    from test_admission_limit_438 import engine, generate


ROOT = "/v1/audio/live/sessions"
PAUSE = bytes(16000)  # half a second


def synthesize(words, pitch):
    try:
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", f"flite=text={words}:voice=slt",
            "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
        ], stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        # Keep protocol coverage on machines without FFmpeg's optional flite filter.
        return b"".join(struct.pack("<h", int(5000 * math.sin(i * math.tau * pitch / 16000)))
                        for i in range(8000))


def encoded(pcm):
    return base64.b64encode(pcm).decode("ascii")


def digest(pcm):
    return hashlib.sha256(pcm).hexdigest()


# Same exact-match recognizer as the HTTP fixture. Wait for a real signal on cancellation.
COMMAND = """
import hashlib, os, pathlib, sys, time, wave
with wave.open(sys.argv[2], 'rb') as f:
    assert f.getparams()[:3] == (1, 2, 16000)
    pcm = f.readframes(f.getnframes())
if os.getenv('ARCANE_AUDIO_LANGUAGE') == 'hold':
    pathlib.Path(sys.argv[1]).write_text(sys.argv[2])
    time.sleep(8)
print(TRANSCRIPTS[hashlib.sha256(pcm).hexdigest()])
"""


class LiveAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.start_words = synthesize("take the", 150)
        cls.red = synthesize("red", 200)
        cls.blue = synthesize("no blue", 250)
        prefix = cls.start_words + PAUSE + cls.red
        cls.transcripts = {digest(pcm): text for pcm, text in (
            (cls.start_words, "take the"), (cls.start_words + PAUSE, "take the"),
            (cls.red, "red"), (cls.blue, "blue"), (prefix, "take the red"),
            (prefix + PAUSE, "take the red"), (prefix + PAUSE + cls.blue, "take the blue"),
            (cls.red + cls.blue, "blue"),
        )}

    def listen(self, handler, cls=ThreadingHTTPServer):
        httpd = cls(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=httpd.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(httpd.shutdown)
        return httpd.server_address

    def helper(self, kind="http"):
        self.entered = threading.Event()
        self.aborted = threading.Event()
        self.calls = []
        if kind == "cmd":
            self.marker = Path(self.enterContext(tempfile.TemporaryDirectory())) / "running"
            script = f"TRANSCRIPTS = {self.transcripts!r}\n" + COMMAND
            spec = "cmd:" + shlex.join([sys.executable, "-c", script, str(self.marker), "{wav}"])
        else:
            case = self

            class ASR(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_POST(self):
                    body = self.rfile.read(int(self.headers["Content-Length"]))
                    fields = asr.parse_multipart(body, self.headers["Content-Type"])
                    language = fields.get("language", (b"",))[0].decode()
                    with wave.open(io.BytesIO(fields["file"][0]), "rb") as wav:
                        if wav.getparams()[:3] != (1, 2, 16000):
                            self.send_error(400)
                            return
                        pcm = wav.readframes(wav.getnframes())
                    case.calls.append((self.path, language, self.headers.get("X-Arcane-Audio-Final"), pcm))
                    if language == "hold":
                        case.entered.set()
                        self.connection.settimeout(8)
                        try:
                            if not self.connection.recv(1):
                                case.aborted.set()
                        except ConnectionError:
                            case.aborted.set()
                        except TimeoutError:
                            pass
                        return
                    if kind == "whisper" and self.path != "/inference":
                        self.send_error(404)
                        return
                    if language == "busy":
                        self.send_error(429)
                        return
                    if language == "fail" or digest(pcm) not in case.transcripts:
                        self.send_error(500)
                        return
                    raw = json.dumps({"text": case.transcripts[digest(pcm)]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw) + int(language == "short")))
                    self.end_headers()
                    self.wfile.write(raw[:-1] if language == "malformed" else raw)

            host, port = self.listen(ASR)
            spec = f"http://{host}:{port}/v1/audio/transcriptions"
        helper = server.AudioHelper.from_spec("live:" + spec)
        self.addCleanup(helper.close)
        return helper

    def start(self, helper=None, limit=2, tts=None):
        self.worker = engine()
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", self.worker, None)])
        tok = SimpleNamespace(encode=lambda text, **kw: list(text.encode()), piece_bytes=lambda tid: bytes([tid]))
        handler = server.make_http_handler(pool, tok, "mock", "test", ["0"], 0, audio_helper=helper, tts_helper=tts,
                                           max_live_audio_sessions=limit, max_in_flight=1, cors_origins="*")
        self.manager = handler.live_audio
        self.address = self.listen(handler, server.ThreadingHTTPServer)

    def request(self, path, body=None, status=200, *, method="POST", headers=None):
        if isinstance(body, bytes):
            ctype = "application/octet-stream"
        else:
            ctype = "application/json"
            body = None if body is None else json.dumps(body).encode()
        with closing(http.client.HTTPConnection(*self.address, timeout=5)) as conn:
            conn.request(method, path, body, {"Content-Type": ctype, **(headers or {})})
            with conn.getresponse() as resp:
                raw = resp.read()
                self.assertEqual(resp.status, status, raw)
                if status == 503:
                    self.assertEqual(resp.headers.get_all("Retry-After"), ["1"])
                    self.assertNotIn("X-Arcane-Admission", resp.headers)
                    self.assertIn("Retry-After", resp.headers["Access-Control-Expose-Headers"])
                    self.assertEqual(json.loads(raw)["error"]["code"], "server_busy")
                return raw if resp.headers.get_content_type() == "audio/wav" else json.loads(raw)

    def create(self, **options):
        created = self.request(ROOT, options or None)
        self.assertEqual(created["seq"], 0)
        self.assertEqual((created["sample_rate"], created["channels"], created["encoding"]),
                         (16000, 1, "pcm_s16le"))
        return ROOT + "/" + created["session_id"], created["turn_id"]

    def health(self):
        return self.request("/health", method="GET")

    def test_opt_in_and_disabled_isolation(self):
        parser = server.build_arg_parser()
        args = ["--engine-bin", "fake", "--model", "fake"]
        self.assertEqual(parser.parse_args(args).max_live_audio_sessions, 2)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(args + ["--max-live-audio-sessions", "-1"])
        for helper, limit in ((None, 2), ("http://127.0.0.1:1", 2), ("live:cmd:unused", 0)):
            with self.subTest(helper=helper), patch.object(server, "LiveAudioManager") as manager:
                self.start(helper, limit)
                health = self.health()
                self.assertIs(health["audio_helper"], bool(helper))
                self.assertIs(health["client_capabilities"]["audio_transcriptions"], bool(helper))
                for obj in (health, health["features"]):
                    self.assertIs(obj["audio_transcription"], bool(helper))
                    self.assertIs(obj["audio_live_input"], False)
                self.assertNotIn("audio_live_limits", health)
                self.assertEqual(self.request(ROOT, status=501)["error"]["type"], "unsupported")
                self.request("/v1/completions", {"prompt": "A", "max_tokens": 1})
                manager.assert_not_called()

    def test_speech_pauses_correction_silence_and_uploads(self):
        for kind in ("cmd", "http", "whisper"):
            with self.subTest(kind=kind):
                helper = self.helper(kind)
                self.start(helper)
                health = self.health()
                self.assertTrue(health["audio_live_input"] and health["features"]["audio_live_input"])
                self.assertTrue(health["features"]["audio_transcription"])
                self.assertEqual(health["audio_live_limits"]["max_sessions"], 2)
                path, tid = self.create(language="en")
                for seq, (pcm, expected) in enumerate((
                    (self.start_words, "take the"), (PAUSE, "take the"), (self.red, "take the red"),
                    (PAUSE, "take the red"), (self.blue, "take the blue"),
                ), 1):
                    part = self.request(path + "/frames", {"turn_id": tid, "audio_b64": encoded(pcm)})
                    self.assertEqual((part["type"], part["turn_id"], part["seq"], part["text"], part["language"]),
                                     ("partial", tid, seq, expected, "en"))
                final = self.request(path + "/commit", {"turn_id": tid})
                self.assertEqual((final["type"], final["seq"], final["text"], final["turn_id"]),
                                 ("final", 6, "take the blue", tid))
                self.assertNotEqual(tid, final["next_turn_id"])
                if self.calls:
                    endpoint = "/inference" if kind == "whisper" else "/v1/audio/transcriptions"
                    self.assertEqual(self.calls[-1][:3], (endpoint, "en", "1"))
                    self.assertEqual(self.calls[0][2], "0")
                with patch.object(helper, "transcribe_live", side_effect=AssertionError("decoded silence")):
                    self.assertEqual(self.request(path + "/frames", PAUSE)["text"], "")
                    self.assertEqual(self.request(path + "/commit")["text"], "")
                self.assertEqual((helper.hits, helper.misses, len(helper._cache)), (0, 0, 0))
                wav = asr._wav([v[0] for v in struct.iter_unpack("<h", self.red)])
                raw, ctype = server._audio_multipart((), wav, "wav")
                for _ in range(2):
                    upload = self.request("/v1/audio/transcriptions", raw, headers={"Content-Type": ctype})
                    self.assertEqual(upload, {"text": "red"})
                self.assertEqual((helper.hits, helper.misses), (1, 1))

    def test_validation_stale_id_and_failed_decode_rollback(self):
        self.start(self.helper())
        for bad in ([], {"sample_rate": 48000}, {"channels": 2}, {"channels": True},
                    {"encoding": "float"}, {"language": 1}, {"language": "en\r\ninvalid"}):
            self.request(ROOT, bad, 400)
        self.request(ROOT + "/missing/frames", self.red, 404)
        path, tid = self.create()
        for bad in (b"x", b"", {}, {"audio_b64": "%%%"}, {"audio_b64": None}, {"turn_id": 123}):
            self.request(path + "/frames", bad, 400)
        self.request(path + "/frames?language=fail", self.red, 502)
        part = self.request(path + f"/frames?turn_id={tid}&language=fr", self.red)
        self.assertEqual((part["seq"], part["text"], part["language"]), (1, "red", "fr"))
        for action in ("frames", "cancel", "commit"):
            stale = self.request(path + "/" + action + "?turn_id=old", status=409)
            self.assertEqual((stale["turn_id"], stale["seq"]), (tid, 1))
        self.request(path + "/commit", {"audio_b64": encoded(self.blue), "language": "fail"}, 502)
        final = self.request(path + "/commit", {"audio_b64": encoded(self.blue), "turn_id": tid})
        self.assertEqual((final["text"], final["seq"]), ("blue", 2))
        self.assertEqual(self.calls[-1][1:], ("fr", "1", self.red + self.blue))
        self.request(path + "/commit", {"turn_id": tid}, 409)
        self.request(path + "/commit", status=409)
        self.assertEqual(len(self.calls), 4)

    def test_upstream_pressure_and_truncated_final_preserve_the_turn(self):
        self.start(self.helper())
        path, tid = self.create()
        self.request(path + "/frames", self.red)
        for language, status in (("busy", 503), ("short", 502), ("malformed", 502)):
            self.request(path + "/commit", {"language": language, "turn_id": tid}, status)
        final = self.request(path + "/commit", {"turn_id": tid})
        self.assertEqual((final["seq"], final["text"]), (2, "red"))

    def test_capacity_frame_and_turn_limits_and_lazy_expiry(self):
        self.start(self.helper(), limit=1)
        info = self.request(ROOT + "?client=test")
        sid = info["session_id"]
        path = ROOT + "/" + sid
        limits = info["limits"]
        self.assertEqual(limits, self.health()["audio_live_limits"])
        self.request(ROOT, status=503)
        size = limits["max_frame_bytes"]
        for large in (bytes(size + 2), {"audio_b64": encoded(bytes(size + 2))}):
            self.request(path + "/frames", large, 413)
        total = limits["max_turn_bytes"]
        for offset in range(0, total, size):
            self.request(path + "/frames", bytes(min(size, total - offset)))
        self.request(path + "/frames", b"\0\0", 413)
        self.request(path + "/commit", {"audio_b64": "AAA="}, 413)
        old = self.manager._turns[sid]
        self.assertEqual(len(old.pcm), total)
        old.touched -= limits["idle_seconds"] + 1
        replacement, _ = self.create()
        self.assertEqual(old.pcm, b"")
        self.request(path + "/cancel", status=404)
        self.request(replacement + "/frames", self.red)
        sid = replacement.split("/")[-1]
        old = self.manager._turns[sid]
        self.assertEqual(self.request(replacement + "?client=web", method="DELETE"),
                         {"session_id": sid, "closed": True})
        self.assertEqual(old.pcm, b"")
        self.request(replacement, method="DELETE", status=404)
        self.create()

    def test_cancel_during_partial_and_final_interrupts_transport(self):
        for kind in ("cmd", "http"):
            for action in ("frames", "commit"):
                with self.subTest(kind=kind, action=action), ThreadPoolExecutor(1) as tasks:
                    helper = self.helper(kind)
                    self.start(helper, limit=1)
                    path, tid = self.create()
                    old = self.manager._turns[path.split("/")[-1]]
                    if action == "commit":
                        self.request(path + "/frames", self.red)
                    pending = tasks.submit(self.request, path + "/" + action,
                                           {"audio_b64": encoded(self.blue), "turn_id": tid,
                                            "language": "hold"}, 409)
                    if kind == "cmd":
                        deadline = time.monotonic() + 3
                        while not self.marker.exists() and time.monotonic() < deadline:
                            time.sleep(0.005)
                        self.assertTrue(self.marker.exists())
                    else:
                        self.assertTrue(self.entered.wait(3))
                    self.request(path + "/frames", self.red, 503)
                    started = time.monotonic()
                    reset = self.request(path + "/cancel?turn_id=" + tid)
                    self.assertLess(time.monotonic() - started, 1)
                    self.assertEqual((reset["type"], reset["seq"], reset["cancelled_turn_id"]),
                                     ("cancelled", 0, tid))
                    self.assertEqual(reset["cleared_bytes"], len(self.blue) + (len(self.red) if action == "commit" else 0))
                    self.assertTrue(old.cancel.is_set())
                    self.assertFalse(old.pcm)
                    fresh = self.request(path + "/frames", self.red, headers={
                        "X-Turn-Id": reset["turn_id"], "X-Audio-Language": "en"})
                    self.assertEqual((fresh["seq"], fresh["text"], fresh["language"]), (1, "red", "en"))
                    stale = pending.result(timeout=2)
                    self.assertEqual(stale["turn_id"], reset["turn_id"])
                    self.assertNotIn("text", stale)
                    if kind == "cmd":
                        self.assertFalse(helper._commands)
                        self.assertFalse(Path(self.marker.read_text()).exists())
                    else:
                        self.assertTrue(self.aborted.wait(2))
                    self.assertEqual(self.request(path + "/commit")["text"], "red")

    def test_delete_and_disconnect_abort_active_decode(self):
        self.start(self.helper(), limit=1)
        for disconnect in (False, True):
            with self.subTest(disconnect=disconnect):
                self.entered.clear()
                self.aborted.clear()
                path, _ = self.create()
                old = self.manager._turns[path.split("/")[-1]]
                with closing(http.client.HTTPConnection(*self.address, timeout=3)) as client:
                    client.request("POST", path + "/frames?language=hold", self.red,
                                   {"Content-Type": "application/octet-stream"})
                    self.assertTrue(self.entered.wait(2))
                    if not disconnect:
                        self.assertTrue(self.request(path, method="DELETE")["closed"])
                        with client.getresponse() as resp:
                            self.assertEqual(resp.status, 404)
                            self.assertNotIn("text", json.loads(resp.read()))
                self.assertTrue(self.aborted.wait(2))
                self.assertEqual(old.pcm, b"")
                self.assertFalse(self.manager._turns)
                self.request(path + "/commit", status=404)
        self.create()

    def test_slow_untagged_upload_cannot_cross_cancel(self):
        self.start(self.helper())
        path, _ = self.create()
        captured = threading.Event()
        current = self.manager.turn_id

        def capture(sid):
            tid = current(sid)
            captured.set()
            return tid

        with closing(http.client.HTTPConnection(*self.address, timeout=3)) as slow:
            with patch.object(self.manager, "turn_id", capture):
                slow.putrequest("POST", path + "/frames")
                slow.putheader("Content-Type", "application/octet-stream")
                slow.putheader("Content-Length", str(len(self.red)))
                slow.endheaders()
                self.assertTrue(captured.wait(2))
            fresh = self.request(path + "/cancel")
            self.request(path + "/frames", self.blue)
            slow.send(self.red)
            with slow.getresponse() as resp:
                self.assertEqual(resp.status, 409)
                stale = json.loads(resp.read())
                self.assertEqual((stale["turn_id"], stale["seq"]), (fresh["turn_id"], 1))
        self.assertEqual(self.request(path + "/commit")["text"], "blue")

    def test_two_clients_and_single_final_while_chat_is_full(self):
        helper = self.helper()
        speech = asr._wav([0, 1, -1])
        tts = SimpleNamespace(kind="cmd", metadata=lambda: {"enabled": True}, synthesize=Mock(return_value=speech))
        self.start(helper, tts=tts)
        a, tid = self.create(language="en")
        b, _ = self.create(language="fr")
        self.request(a + "/frames", self.red)
        entered, generating, release = threading.Event(), threading.Event(), threading.Event()

        def hold_chat(*args, **kwargs):
            generating.set()
            release.wait(5)
            return generate(*args, **kwargs)

        transcribe = helper.transcribe_live

        def hold_final(pcm, **kw):
            if kw["language"] == "en":
                entered.set()
                release.wait(5)
            return transcribe(pcm, **kw)

        self.worker.generate_with_reason.side_effect = hold_chat
        with patch.object(helper, "transcribe_live", hold_final), ThreadPoolExecutor(2) as tasks:
            first = tasks.submit(self.request, a + "/commit", {"turn_id": tid})
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.health()["in_flight_admitted"], 0)
                chat = tasks.submit(self.request, "/v1/completions", {"prompt": "A", "max_tokens": 1})
                self.assertTrue(generating.wait(2))
                self.assertEqual(self.health()["in_flight_admitted"], 1)
                tts.synthesize.assert_not_called()
                self.assertEqual(self.request("/v1/audio/speech", {"input": "hello"}), speech)
                self.request(a + "/commit", {"turn_id": tid}, 503)
                self.request(a + "/commit", status=503)
                self.request(b + "/frames", self.red)
                new = self.request(b + "/cancel")
                self.request(b + "/frames", self.blue)
                second = self.request(b + "/commit")
                self.assertEqual((second["turn_id"], second["text"], second["language"]),
                                 (new["turn_id"], "blue", "fr"))
            finally:
                release.set()
            self.assertEqual(chat.result()["choices"][0]["text"], "A")
            final = first.result()
        self.assertEqual((final["type"], final["text"], final["seq"]), ("final", "red", 2))
        self.request(a + "/commit", status=409)
        self.request(a + "/commit", {"turn_id": tid}, 409)
        self.assertEqual(sum(lang == "en" and flag == "1" for _, lang, flag, _ in self.calls), 1)
        tts.synthesize.assert_called_once_with({"input": "hello"})

    def test_late_success_cannot_overwrite_turn_or_grow_a_queue(self):
        # Simulate a third-party decoder which ignores the cancellation event.
        entered, release = threading.Semaphore(0), threading.Event()

        def hung(pcm, **kw):
            entered.release()
            release.wait(5)
            return "stale"

        helper = self.helper()
        self.start(helper, limit=1)
        path, _ = self.create()
        with patch.object(helper, "transcribe_live", hung), ThreadPoolExecutor(2) as tasks:
            pending = []
            try:
                for _ in range(self.manager.limits["max_decodes"]):
                    pending.append(tasks.submit(self.request, path + "/frames", self.red, 409))
                    self.assertTrue(entered.acquire(timeout=2))
                    self.request(path + "/cancel")
                self.request(path + "/frames", self.red, 503)
            finally:
                release.set()
            for work in pending:
                self.assertNotIn("text", work.result())
        self.assertEqual(self.manager._active, 0)
        self.assertEqual(self.request(path + "/frames", self.blue)["text"], "blue")

    def test_synthetic_latency(self):
        # From first frame dispatch to partial, cancel dispatch to next partial,
        # and last speech (sent with commit) to final. No waits for playback or VAD.
        for kind in ("http", "cmd"):
            with self.subTest(kind=kind):
                self.start(self.helper(kind))
                path, tid = self.create()
                samples = []
                for _ in range(21):
                    t0 = time.perf_counter()
                    first = self.request(path + "/frames?turn_id=" + tid, self.start_words)
                    t1 = time.perf_counter()
                    reset = self.request(path + "/cancel", {"turn_id": tid})
                    next_part = self.request(path + "/frames?turn_id=" + reset["turn_id"], self.red)
                    t2 = time.perf_counter()
                    final = self.request(path + "/commit", {"audio_b64": encoded(self.blue),
                                                           "turn_id": reset["turn_id"]})
                    t3 = time.perf_counter()
                    self.assertEqual((first["text"], next_part["text"], final["text"]), ("take the", "red", "blue"))
                    tid = final["next_turn_id"]
                    samples.append(((t1 - t0) * 1000, (t3 - t2) * 1000, (t2 - t1) * 1000))
                self.request(path, method="DELETE")
                metrics = ("first_partial_ms", "last_speech_to_final_ms", "next_turn_after_cancel_ms")
                for name, (cold, *warm) in zip(metrics, zip(*samples)):
                    print(f"synthetic {kind} {name} cold={cold:.2f} warm_n={len(warm)} "
                          f"p50={statistics.median(warm):.2f} p95={sorted(warm)[math.ceil(.95 * len(warm)) - 1]:.2f}")


if __name__ == "__main__":
    unittest.main()
