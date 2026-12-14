"""CPU-only browser contract tests through real worker and daemon HTTP listeners."""
import http.client
import json
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import quote

from b70_cli import daemon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arcane" / "serve"))
import universal_server as server
from test_tts_and_session_406 import CHAT, PCM, SPEECH, HttpCase, Tokenizer, make_wav
from test_universal_server import WidePipe


ORIGIN = "https://socialstream.ninja"
CHAT_PATH = "/v1/chat/completions"


class VoiceTests(HttpCase):
    def setUp(self):
        self.ctrl = daemon.DaemonController("127.0.0.1", 0)
        self.ctrl.status = Mock(return_value={"active": True})
        self.proxy = self.listen(daemon.make_handler(self.ctrl)).server_address

    def slot(self, name, *, ctxkeeper=False, caps="wide_mask=1", **kwargs):
        worker = WidePipe(ctx=1024, caps=caps)
        scheduler = server.ContinuousBatchScheduler(worker)
        self.addCleanup(scheduler.close)
        replica = server.ReplicaWorker(0, "0", worker, scheduler)
        pool = server.ReplicaPool([replica])
        handler = server.make_http_handler(pool, Tokenizer(), "mock", name, ["0"], 0,
                                           cors_origins=ORIGIN, **kwargs)
        address = self.listen(handler).server_address
        plan = SimpleNamespace(port=address[1], model_id=name, backend="b70-universal",
                               ctxkeeper_port=1 if ctxkeeper else None)
        handle = SimpleNamespace(alive=True, plan=plan)
        self.ctrl.slots[name] = daemon.ManagedSlot(name, handle, cors_origins=ORIGIN)
        self.ctrl.primary_slot = self.ctrl.primary_slot or name
        self.address = self.proxy
        return address, replica

    def test_discover_chat_and_audio_routes(self):
        audio = Mock()
        audio.transcribe.return_value = "Mia"
        self.slot("voice", tts_helper=self.upstream(), audio_helper=audio)
        _, selected = self.slot("other slot", ctxkeeper=True, vision_helper=Mock(),
                                caps="vision=0 sampling=1 json_schema=1")
        headers = {"Origin": ORIGIN}

        def get(path, code=200):
            status, h, raw = self.request(path, headers=headers)
            self.assertEqual((status, h["Access-Control-Allow-Origin"]), (code, ORIGIN))
            return json.loads(raw)

        ids = [row["id"] for row in get("/v1/models")["data"]]
        self.assertIn("other slot+ctx", ids)
        for name in ("other slot", "other slot+ctx"):
            chat = get("/health?model=" + quote(name))
            self.assertEqual((chat["model"], chat["max_context"], chat["max_concurrent_generations"]),
                             ("other slot", 1024, 2))
            self.assertFalse(chat["capabilities"]["vision"])
            caps = chat["client_capabilities"]
            for key in ("vision", "chat", "text_parts", "thinking_control", "sampling", "json_schema"):
                self.assertIs(caps[key], True, key)
            self.assertFalse(caps["tts"] or caps["audio_input"])
        self.assertEqual(get("/health?model=unknown", 404)["code"], "model_not_found")
        self.assertEqual(get("/health?model=voice%2Bctx", 404)["code"], "model_not_found")
        default = get("/health")
        self.assertTrue(default["client_capabilities"]["tts"])
        self.assertTrue(default["client_capabilities"]["audio_transcriptions"])
        self.assertEqual(default["tts"]["formats"], ["wav", "pcm"])
        self.assertTrue(default["tts"]["streaming"])
        self.assertEqual(self.request(SPEECH, method="OPTIONS", headers=headers)[0], 204)
        self.assertEqual(self.request(SPEECH, {"input": "Mia", "response_format": "wav"})[2], make_wav())
        self.up.release.set()
        status, h, raw = self.request(SPEECH, {**PCM, "model": "other slot"}, headers)
        self.assertEqual((status, h["X-B70-Slot"], raw), (200, "voice", b"abcd"))
        for suffix, value in (("Channels", "1"), ("Sample-Format", "s16le"), ("Sample-Rate", "24000")):
            key = "X-Arcane-Audio-" + suffix
            self.assertIn(key, h["Access-Control-Expose-Headers"])
            self.assertEqual(h[key], value)
        payload, mime = server._audio_multipart((), make_wav(), "wav")
        status, h, raw = self.request("/v1/audio/transcriptions", payload, {**headers, "Content-Type": mime})
        self.assertEqual((status, h["X-B70-Slot"], json.loads(raw)), (200, "voice", {"text": "Mia"}))
        selected.engine.broken = True
        down = get("/health?model=other%20slot", 503)
        self.assertFalse(down["client_capabilities"]["chat"])
        self.assertEqual(down["max_concurrent_generations"], 0)

    def test_error_codes_keep_legacy_shapes(self):
        _, replica = self.slot("text")
        self.assertEqual(self.request("/health?model=unloaded")[0], 404)
        self.assertNotIn("Access-Control-Allow-Origin",
                         self.request("/health", headers={"Origin": "https://example.org"})[1])
        self.slot("second")
        for path, body, status, code in [
            (SPEECH, PCM, 400, "unsupported_input"),
            (CHAT_PATH, {**CHAT, "model": "missing"}, 404, "model_not_found"),
            (CHAT_PATH, {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
             400, "unsupported_input"),
        ]:
            result, h, raw = self.request(path, body, {"Origin": ORIGIN})
            self.assertEqual((result, h["Access-Control-Allow-Origin"]), (status, ORIGIN))
            self.assertEqual(json.loads(raw)["error"]["code"], code)
        replica.engine.ctx = 1
        self.assertEqual(json.loads(self.request(CHAT_PATH, CHAT)[2])["error"]["code"], "context_length_exceeded")
        self.ctrl.auto_switch = True
        with (patch.object(daemon, "resolve_model", return_value=SimpleNamespace(id="new", local_path="file")),
              patch.object(self.ctrl, "load_model", side_effect=daemon.SlotBusyError("busy"))):
            status, _, raw = self.request(CHAT_PATH, {**CHAT, "model": "new"})
            self.assertEqual((status, json.loads(raw)["code"]), (409, "worker_busy"))
        self.ctrl.begin_request = Mock(return_value=False)
        result, _, raw = self.request(CHAT_PATH, CHAT)
        self.assertEqual((result, json.loads(raw)["code"]), (409, "slot_changed"))
        self.assertIsInstance(json.loads(raw)["error"], str)

    def test_interrupt_prefill_and_visible_reply(self):
        direct, replica = self.slot("chat")
        for address in (direct, self.proxy):
            for prefill in (True, False):
                with self.subTest(address=address, prefill=prefill):
                    self.address = address
                    entered, resume = threading.Event(), threading.Event()

                    def pause(*args):
                        entered.set()
                        resume.wait(5)

                    worker = replica.engine
                    worker.on_wide, worker.on_wm = (pause, None) if prefill else (None, pause)
                    conn = http.client.HTTPConnection(*address, timeout=3)
                    followup = http.client.HTTPConnection(*address, timeout=3)
                    self.addCleanup(followup.close)
                    try:
                        conn.request("POST", CHAT_PATH, json.dumps({**CHAT, "stream": True,
                                     "enable_thinking": False, "max_tokens": 32}))
                        self.assertTrue(entered.wait(2))
                        # Hold the mock device inside one step. No more writes
                        # can expose the disconnect until we release this gate.
                        active = next(iter(replica.scheduler._active.values()))
                        if not prefill:
                            with conn.getresponse() as response:
                                self.assertIn(b'"content":"ok"', response.readline())
                        conn.close()
                        followup.request("POST", CHAT_PATH, json.dumps({**CHAT, "stream": True,
                                          "enable_thinking": False}), headers={"Origin": ORIGIN})
                        self.assertTrue(active.cancel_event.wait(2), "disconnect was lost before next write")
                    finally:
                        resume.set()
                        conn.close()
                    with followup.getresponse() as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.getheader("Access-Control-Allow-Origin"), ORIGIN)
                        raw = response.read()
                    self.assertEqual(raw.count(b'"content":"ok"'), 1)
                    self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))
                    self.assertFalse(replica.scheduler._active)

    def test_pcm_abort_propagates_while_helper_is_silent(self):
        closed = threading.Event()

        class PausedSpeech(server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"2\r\nab\r\n")
                self.connection.settimeout(3)
                try:
                    if self.connection.recv(1) == b"":
                        closed.set()
                except ConnectionError:
                    closed.set()
                except socket.timeout:
                    pass

        helper = self.listen(PausedSpeech)
        direct, _ = self.slot("chat", tts_helper=f"http://127.0.0.1:{helper.server_port}")
        for address in (direct, self.proxy):
            with self.subTest(address=address):
                self.address = address
                closed.clear()
                with self.open_request(SPEECH, PCM) as response:
                    self.assertEqual(response.read1(2), b"ab")
                self.assertTrue(closed.wait(2), "speech helper was left running")
                self.assertEqual(self.request(CHAT_PATH, CHAT)[0], 200)
