"""Phase-3B Ecosystem Bridge Suite: Social Stream Ninja, caption.ninja, tts.rocks and /v1/realtime.

Pure Python stdlib only. Mock mode (default) spins up clean loopback mock HTTP/WebSocket servers with zero GPU,
zero weights, zero external binaries, zero `time.sleep` polling and zero leaked threads.

Usage:
  python3 -m unittest arcane.serve.test_ecosystem_bridges
  python3 arcane/serve/test_ecosystem_bridges.py
  python3 arcane/serve/test_ecosystem_bridges.py --live --url http://127.0.0.1:PORT [--token TOKEN] \
      [--translate-model translator] [--soak-s 0] [--out receipt.json]
"""
from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import contextlib
import http.client
import http.server
import io
import json
import math
import os
from pathlib import Path
import select
import socket
import struct
import sys
import threading
import time
import unittest
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit
import wave

if __package__:
    from . import realtime_bridge as rt
    from . import residency as res
    from . import ws_stdlib as ws
else:
    _here = str(Path(__file__).resolve().parent)
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import realtime_bridge as rt
    import residency as res
    import ws_stdlib as ws

# Contracts ---------------------------------------------------------------------------------------------------

SSN_ORIGIN = "https://socialstream.ninja"
CAPTION_ORIGIN = "https://caption.ninja"
TTS_ORIGIN = "https://tts.rocks"
EVIL_ORIGIN = "https://evil.example"
ALLOWED_ORIGINS = (SSN_ORIGIN, CAPTION_ORIGIN, TTS_ORIGIN)

TOKEN = "phase3b-test-pairing-token-4d9c27a1"
WS_WAIT_S = 10.0
HTTP_TIMEOUT_S = 20.0
MAX_CLIENT_AUDIO_CHUNK = 64 * 1024  # client-side PCM frame budget: 64 KiB

TARGET_LANGS_8 = [
    "French", "Spanish", "German", "Japanese",
    "Korean", "Portuguese", "Italian", "Dutch",
]

RT_PROMPT_TEXT = (
    "Please explain in detail how suspension bridges carry heavy traffic across wide rivers. "
    "Describe the towers, main cables, anchorages, and road deck in separate parts. "
    "Then compare suspension bridges with cable-stayed bridges and give three historical examples."
)

AUDIO_FORMAT_HEADERS = (
    "X-Arcane-Audio-Sample-Rate",
    "X-Arcane-Audio-Channels",
    "X-Arcane-Audio-Sample-Format",
)
AUDIO_EXPOSE_HEADERS = (
    "X-Arcane-Audio-Sample-Rate",
    "X-Arcane-Audio-Channels",
    "X-Arcane-Audio-Sample-Format",
    "X-Arcane-Audio-Voice",
    "X-Arcane-Audio-Backend",
)

VOICES_DOCUMENT: dict[str, Any] = {
    "backend": "arcane-voice",
    "model": "kokoro-82m",
    "default_voice": "af_heart",
    "aliases": {
        "default": "af_heart",
        "alloy": "af_heart",
        "nova": "af_bella",
        "onyx": "am_adam",
        "echo": "am_adam",
    },
    "voices": [
        {"id": "af_heart", "name": "Heart", "gender": "female", "language": "en-US"},
        {"id": "af_bella", "name": "Bella", "gender": "female", "language": "en-US"},
        {"id": "am_adam", "name": "Adam", "gender": "male", "language": "en-US"},
        {"id": "am_michael", "name": "Michael", "gender": "male", "language": "en-US"},
    ],
}

MOCK_TRANSLATIONS = {
    "French": "Bonjour à tous, bienvenue sur le stream.",
    "Spanish": "Buenos días a todos, bienvenidos al stream.",
    "German": "Guten Morgen zusammen, willkommen im Stream.",
    "Japanese": "おはようございます、みなさん。配信へようこそ。",
    "Korean": "안녕하세요 여러분, 방송에 오신 것을 환영합니다.",
    "Portuguese": "Bom dia a todos, bem-vindos à transmissão.",
    "Italian": "Buongiorno a tutti, benvenuti nella live.",
    "Dutch": "Goedemorgen iedereen, welkom bij de stream.",
}


# Pure helpers ------------------------------------------------------------------------------------------------

def synth_pcm(text: str, voice: str = "af_heart", rate: int = 24000) -> bytes:
    """Deterministic speech-band harmonic PCM s16le mono (non-silent, voice- and text-dependent)."""
    base = {"af_heart": 220.0, "af_bella": 277.18, "am_adam": 146.83}.get(voice, 196.0)
    freq = base + (sum(ord(c) for c in text) % 31)
    dur_ms = min(600, 180 + len(text) * 4)
    n = int(rate * dur_ms / 1000)
    out = bytearray(n * 2)
    for i in range(n):
        env = min(1.0, i / 200.0, (n - i) / 200.0)
        val = int(10500 * env * (0.7 * math.sin(2.0 * math.pi * freq * i / rate)
                                 + 0.3 * math.sin(4.0 * math.pi * freq * i / rate)))
        struct.pack_into("<h", out, i * 2, val)
    return bytes(out)


def make_wav(pcm_s16le: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16le)
    return buf.getvalue()


def read_wav(data: bytes) -> tuple[bytes, int, int]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        width = wf.getsampwidth()
        if width != 2:
            raise ValueError(f"expected 16-bit WAV, got sampwidth={width}")
        frames = wf.readframes(wf.getnframes())
    return frames, rate, channels


def resample_s16le(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    if src_rate == dst_rate:
        return pcm
    count = len(pcm) // 2
    if count == 0:
        return b""
    samples = struct.unpack(f"<{count}h", pcm[:count * 2])
    out_len = max(1, int(count * dst_rate / src_rate))
    step = src_rate / dst_rate
    out = [0] * out_len
    for i in range(out_len):
        pos = i * step
        j = int(pos)
        frac = pos - j
        a = samples[min(j, count - 1)]
        b = samples[min(j + 1, count - 1)]
        out[i] = int(a + (b - a) * frac)
    return struct.pack(f"<{out_len}h", *out)


def build_multipart_wav(wav_bytes: bytes, filename: str = "speech.wav") -> tuple[bytes, str]:
    boundary = "ArcanePhase3BBoundary42"
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n".encode("ascii"),
        (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
         "Content-Type: audio/wav\r\n\r\n").encode("ascii") + wav_bytes + b"\r\n",
        f"--{boundary}--\r\n".encode("ascii"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def wer(reference: str, hypothesis: str) -> float:
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


def http_request(base_url: str, method: str, path: str, body: bytes | None = None,
                 headers: dict[str, str] | None = None, timeout: float = HTTP_TIMEOUT_S,
                 token: str = "") -> tuple[int, dict[str, str], bytes]:
    parts = urlsplit(base_url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    hdrs = dict(headers or {})
    if token:
        hdrs.setdefault("Authorization", f"Bearer {token}")
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
    finally:
        conn.close()


def parse_sse(raw: bytes | str) -> tuple[list[dict[str, Any]], bool, list[str]]:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    events: list[dict[str, Any]] = []
    raw_payloads: list[str] = []
    saw_done = False
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data_lines = [line[5:].lstrip() for line in block.split("\n") if line.startswith("data:")]
        if not data_lines:
            continue
        payload = "\n".join(data_lines)
        raw_payloads.append(payload)
        if payload.strip() == "[DONE]":
            saw_done = True
            continue
        with contextlib.suppress(ValueError):
            obj = json.loads(payload)
            if isinstance(obj, dict):
                events.append(obj)
    return events, saw_done, raw_payloads


def decode_http_chunked(data: bytes) -> tuple[bytes, bool]:
    """Decode HTTP/1.1 chunked framing into (decoded_payload_bytes, complete).

    Only chunk payload bytes are returned: size lines, extensions, CRLF delimiters, trailers and
    the terminal zero chunk never contribute. An incomplete trailing chunk contributes only its
    already-received payload bytes, with complete=False.
    """
    out = bytearray()
    pos, n = 0, len(data)
    while pos < n:
        line_end = data.find(b"\r\n", pos)
        if line_end < 0:
            break
        size_token = data[pos:line_end].split(b";", 1)[0].strip()
        if not size_token or any(ch not in b"0123456789abcdefABCDEF" for ch in size_token):
            raise ValueError(f"invalid HTTP chunk size: {size_token!r}")
        size = int(size_token, 16)
        pos = line_end + 2
        if size == 0:
            if data[pos:pos + 2] == b"\r\n":
                return bytes(out), True
            if data.find(b"\r\n\r\n", pos) >= 0:
                return bytes(out), True
            return bytes(out), False
        avail = min(size, n - pos)
        out.extend(data[pos:pos + avail])
        if avail < size:
            return bytes(out), False
        pos += size
        if n - pos < 2:
            return bytes(out), False
        if data[pos:pos + 2] != b"\r\n":
            raise ValueError("HTTP chunk payload not followed by CRLF")
        pos += 2
    return bytes(out), False


def ws_base(http_base: str) -> str:
    parts = urlsplit(http_base)
    if parts.scheme != "http":
        raise ValueError(f"expected http:// base URL for ws:// clients, got {http_base}")
    return f"ws://{parts.netloc}"


def recv_json_until(client_ws: ws.WebSocket, stop_kind: str, *, timeout: float = WS_WAIT_S,
                    kinds_seen: list[str] | None = None,
                    reject_error: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    deadline = time.monotonic() + timeout
    collected: list[dict[str, Any]] = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out waiting for {stop_kind}; saw {[e.get('type') for e in collected]}")
        raw = client_ws.recv(min(remaining, timeout))
        event = json.loads(raw) if isinstance(raw, str) else json.loads(raw.decode("utf-8"))
        kind = event.get("type")
        if kinds_seen is not None:
            kinds_seen.append(str(kind))
        if reject_error and kind == "error":
            raise AssertionError(f"unexpected error event: {event}")
        collected.append(event)
        if kind == stop_kind or (stop_kind == "transcription.completed"
                                 and kind == "conversation.item.input_audio_transcription.completed"):
            return event, collected


def raw_ws_upgrade_head(host: str, port: int, path: str, *, origin: str | None = None,
                        protocols: tuple[str, ...] = (), headers: dict[str, str] | None = None,
                        timeout: float = 5.0) -> tuple[socket.socket, bytes]:
    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        lines = [
            f"GET {path} HTTP/1.1", f"Host: {host}:{port}",
            "Upgrade: websocket", "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13",
        ]
        if origin:
            lines.append(f"Origin: {origin}")
        if protocols:
            lines.append("Sec-WebSocket-Protocol: " + ", ".join(protocols))
        for k, v in (headers or {}).items():
            lines.append(f"{k}: {v}")
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = sock.recv(4096)
            if not chunk:
                break
            head += chunk
        return sock, head
    except BaseException:
        sock.close()
        raise


# Mock arcane-voice server -------------------------------------------------------------------------------------

class _LoopbackHttpServer(http.server.ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True
    request_queue_size = 64


def _make_server(handler_cls: type, owner: Any) -> tuple[_LoopbackHttpServer, threading.Thread, str]:
    httpd = _LoopbackHttpServer(("127.0.0.1", 0), handler_cls)
    httpd.owner = owner  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    return httpd, thread, f"127.0.0.1:{port}"


def _stop_server(httpd: _LoopbackHttpServer, thread: threading.Thread) -> None:
    httpd.shutdown()
    thread.join(timeout=5.0)
    httpd.server_close()


class _BaseHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 15

    def log_message(self, *_args: Any) -> None:
        pass

    def end_headers(self) -> None:
        origin = self.headers.get("Origin")
        self.send_header("Vary", "Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, X-Arcane-Pair-Token, X-Arcane-Session",
            )
            self.send_header("Access-Control-Expose-Headers", ", ".join(AUDIO_EXPOSE_HEADERS + ("X-Arcane-Model",)))
            pna = self.headers.get("Access-Control-Request-Private-Network", "").strip().lower()
            if pna == "true":
                self.send_header("Access-Control-Allow-Private-Network", "true")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _authorized_http(self) -> bool:
        if res.verify_request(self.path, self.command, self.headers, self.server.owner.token, ("/health",)):  # type: ignore[attr-defined]
            return True
        self._send_json(401, {"error": {"code": "unauthorized", "message": "missing or invalid pairing token",
                                       "type": "invalid_request_error"}},
                        {"WWW-Authenticate": "Bearer"})
        return False

    def _send_json(self, code: int, obj: Any, extra: dict[str, str] | None = None) -> None:
        self._send_bytes(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json", extra)

    def _send_bytes(self, code: int, raw: bytes, content_type: str,
                    extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("Connection", "close")
        self.close_connection = True
        try:
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)
                self.wfile.flush()
        except OSError:
            self.close_connection = True

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length > 0 else b""


class _MockVoiceOwner:
    def __init__(self, token: str = TOKEN) -> None:
        self.token = token
        self.tts_cond = threading.Condition()
        self.tts_active = 0
        self.tts_max_active = 0
        self.barge_in_event = threading.Event()
        self.stt_configs: list[dict[str, Any]] = []
        self.speech_requests: list[dict[str, Any]] = []
        self.max_binary_frame_seen = 0

    def wait_tts_idle(self, timeout: float = 5.0) -> bool:
        with self.tts_cond:
            return self.tts_cond.wait_for(lambda: self.tts_active == 0, timeout=timeout)


class _MockVoiceHandler(_BaseHandler):
    def do_GET(self) -> None:
        owner: _MockVoiceOwner = self.server.owner  # type: ignore[attr-defined]
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(200, {"status": "ready", "backend": "arcane-voice", "model": "kokoro-82m",
                                  "sample_rate": 24000, "channels": 1, "sample_format": "s16le",
                                  "stt_stream_ws": "/v1/audio/transcriptions/stream", "realtime": True})
            return
        if not self._authorized_http():
            return
        if path in ("/v1/audio/voices", "/audio/voices"):
            self._send_json(200, VOICES_DOCUMENT)
            return
        if path in ("/v1/audio/transcriptions/stream", "/audio/transcriptions/stream"):
            self._handle_stt_ws(owner)
            return
        self._send_json(404, {"error": {"message": "Not found"}})

    def do_POST(self) -> None:
        owner: _MockVoiceOwner = self.server.owner  # type: ignore[attr-defined]
        path = urlsplit(self.path).path
        if not self._authorized_http():
            return
        if path in ("/v1/audio/speech", "/audio/speech"):
            self._handle_speech(owner)
            return
        if path in ("/v1/audio/transcriptions", "/audio/transcriptions"):
            self._send_json(200, {"task": "transcribe", "text": "hello world", "language": "en"})
            return
        self._send_json(404, {"error": {"message": "Not found"}})

    def _handle_speech(self, owner: _MockVoiceOwner) -> None:
        try:
            req = json.loads(self._read_body().decode("utf-8"))
        except ValueError:
            self._send_json(400, {"error": {"message": "invalid JSON"}})
            return
        text = req.get("input")
        if not isinstance(text, str) or not text.strip():
            self._send_json(400, {"error": {"message": "input is required"}})
            return
        aliases = VOICES_DOCUMENT["aliases"]
        voice = aliases.get(req.get("voice") or "af_heart", req.get("voice") or "af_heart")
        known = {v["id"] for v in VOICES_DOCUMENT["voices"]}
        if voice not in known:
            self._send_json(400, {"error": {"message": f"unknown voice: {voice}"}})
            return
        fmt = (req.get("response_format") or "wav").strip().lower()
        stream = req.get("stream") is True
        if fmt not in ("wav", "pcm"):
            self._send_json(400, {"error": {"message": "response_format must be wav or pcm"}})
            return
        owner.speech_requests.append(dict(req))
        audio_hdrs = {
            "X-Arcane-Audio-Sample-Rate": "24000",
            "X-Arcane-Audio-Channels": "1",
            "X-Arcane-Audio-Sample-Format": "s16le",
            "X-Arcane-Audio-Voice": voice,
            "X-Arcane-Audio-Backend": "arcane-voice",
        }
        with owner.tts_cond:
            owner.tts_active += 1
            owner.tts_max_active = max(owner.tts_max_active, owner.tts_active)
        try:
            pcm = synth_pcm(text, voice)
            if stream and fmt == "pcm":
                # Chunked raw PCM; event-driven select() watches for client barge-in (SHUT_RDWR / FIN).
                chunks = [pcm[i:i + 2400] for i in range(0, len(pcm), 2400)]
                long_text = len(text) > 200
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Transfer-Encoding", "chunked")
                for k, v in audio_hdrs.items():
                    self.send_header(k, v)
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                self.wfile.flush()
                for idx, piece in enumerate(chunks):
                    if idx > 0:
                        ready, _, _ = select.select([self.connection], [], [], 0.25 if long_text else 0.002)
                        if ready:
                            try:
                                peeked = self.connection.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0))
                            except OSError:
                                peeked = b""
                            if not peeked:
                                owner.barge_in_event.set()
                                return
                    try:
                        self.wfile.write(f"{len(piece):x}\r\n".encode("ascii") + piece + b"\r\n")
                        self.wfile.flush()
                    except OSError:
                        owner.barge_in_event.set()
                        return
                with contextlib.suppress(OSError):
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                return
            if fmt == "wav":
                self._send_bytes(200, make_wav(pcm), "audio/wav", audio_hdrs)
            else:
                self._send_bytes(200, pcm, "application/octet-stream", audio_hdrs)
        finally:
            with owner.tts_cond:
                owner.tts_active -= 1
                owner.tts_cond.notify_all()

    def _handle_stt_ws(self, owner: _MockVoiceOwner) -> None:
        conn = ws.ws_upgrade(
            self,
            protocols=(),
            authorize=lambda given: ws.token_matches(given, owner.token),
            allow_origin=lambda origin: origin in ALLOWED_ORIGINS,
        )
        if conn is None:
            return
        state = {"vad": "silero", "sample_rate": 16000, "off_samples": 0, "t_ms": 0.0,
                 "in_speech": False, "rev": 0, "partial_n": 0}
        try:
            with conn:
                def send(**event: Any) -> None:
                    conn.send(json.dumps(event, ensure_ascii=False))

                send(type="ready", sample_rate=16000, encoding="pcm_s16le", vad="silero")
                while not conn.closing:
                    try:
                        msg = conn.recv(10.0)
                    except TimeoutError:
                        continue
                    except ws.WsClosed:
                        break
                    if isinstance(msg, (bytes, bytearray)):
                        data = bytes(msg)
                        owner.max_binary_frame_seen = max(owner.max_binary_frame_seen, len(data))
                        if len(data) % 2 != 0:
                            send(type="error", code="invalid_audio", error="odd pcm_s16le bytes",
                                 message="odd pcm_s16le bytes")
                            continue
                        sr = state["sample_rate"]
                        samples = len(data) // 2
                        if state["vad"] == "off":
                            max_samples = 30 * sr
                            if state["off_samples"] + samples > max_samples:
                                send(type="error", code="audio_limit_exceeded",
                                     error="manual vad=off buffer exceeds 30s limit",
                                     message="manual vad=off buffer exceeds 30s limit")
                            else:
                                state["off_samples"] += samples
                            continue
                        state["t_ms"] += samples * 1000.0 / sr
                        peak = 0
                        for (sample,) in struct.iter_unpack("<h", data):
                            mag = abs(sample)
                            if mag > peak:
                                peak = mag
                        t_ms = int(state["t_ms"])
                        if peak > 2000 and not state["in_speech"]:
                            state["in_speech"] = True
                            state["partial_n"] = 0
                            send(type="vad", state="speech_start", t_ms=t_ms, prob=0.93)
                            state["rev"] += 1
                            send(type="partial", text="hello", rev=state["rev"], t0_ms=0, t1_ms=t_ms)
                        elif peak > 2000 and state["in_speech"]:
                            state["partial_n"] += 1
                            state["rev"] += 1
                            if state["partial_n"] % 2 == 0:
                                send(type="stable", text="hello world", rev=state["rev"], t0_ms=0, t1_ms=t_ms)
                            else:
                                send(type="partial", text="hello world", rev=state["rev"], t0_ms=0, t1_ms=t_ms)
                        elif peak <= 2000 and state["in_speech"]:
                            state["in_speech"] = False
                            send(type="vad", state="speech_end", t_ms=t_ms, prob=0.91)
                            state["rev"] += 1
                            send(type="final", text="hello world", rev=state["rev"], t0_ms=0, t1_ms=t_ms,
                                 reason="vad")
                        continue
                    try:
                        ctl = json.loads(msg)
                    except ValueError:
                        send(type="error", code="invalid_json", error="bad JSON", message="bad JSON")
                        continue
                    kind = ctl.get("type")
                    if kind == "ping":
                        send(type="pong")
                    elif kind == "config":
                        vad_mode = ctl.get("vad", state["vad"])
                        sr = ctl.get("sample_rate", state["sample_rate"])
                        enc = ctl.get("encoding", "pcm_s16le")
                        if vad_mode not in ("silero", "off") or sr not in (16000, 24000) or enc != "pcm_s16le":
                            send(type="error", code="invalid_config", error="bad config", message="bad config")
                            continue
                        state["vad"], state["sample_rate"], state["off_samples"] = vad_mode, sr, 0
                        state["in_speech"] = False
                        owner.stt_configs.append(ctl)
                    elif kind == "reset":
                        seq = ctl.get("seq", 0)
                        state["off_samples"] = 0
                        state["t_ms"] = 0.0
                        state["in_speech"] = False
                        state["rev"] = 0
                        state["partial_n"] = 0
                        send(type="reset_ack", seq=seq)
                    elif kind == "commit":
                        rev = state["rev"] + 1
                        state["rev"] = rev
                        if state["vad"] == "off":
                            t1 = max(1, int(state["off_samples"] * 1000 / state["sample_rate"]))
                            state["off_samples"] = 0
                            send(type="final", text="Tell me a story about bridges", rev=rev,
                                 t0_ms=0, t1_ms=t1, reason="commit")
                        else:
                            if state["in_speech"]:
                                state["in_speech"] = False
                                send(type="vad", state="speech_end", t_ms=int(state["t_ms"]), prob=0.9)
                            send(type="final", text="Tell me a story about bridges", rev=rev,
                                 t0_ms=0, t1_ms=max(1, int(state["t_ms"])), reason="commit")
                    elif kind == "cancel":
                        state["off_samples"] = 0
                        state["in_speech"] = False
                    else:
                        send(type="error", code="unknown_control", error=f"unknown {kind}", message=f"unknown {kind}")
        finally:
            conn.close(timeout=0.5)


# Mock universal_server gateway -------------------------------------------------------------------------------

class _GatewayOwner:
    def __init__(self, voice_base_url: str, token: str = TOKEN) -> None:
        self.voice_base_url = voice_base_url
        self.token = token
        self.tts_cond = threading.Condition()
        self.proxy_tts_active = 0

    def wait_proxy_tts_idle(self, timeout: float = 5.0) -> bool:
        with self.tts_cond:
            return self.tts_cond.wait_for(lambda: self.proxy_tts_active == 0, timeout=timeout)


class _MockLlmForRealtime:
    """Scripted `llm.run_turn` for the real `realtime_bridge.RealtimeSession` state machine."""

    def __init__(self) -> None:
        self.turns: list[list[dict[str, Any]]] = []
        self.lock = threading.Lock()

    def run_turn(self, messages: list[dict[str, Any]], *, on_text: Callable[[str], None],
                 on_tx_id: Callable[..., Any], cancel_event: threading.Event,
                 sampling: Any = None, max_tokens: int = 512) -> None:
        with self.lock:
            idx = len(self.turns)
            self.turns.append([dict(m) for m in messages])
        last_user = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), "")
        if "tts.rocks" in last_user.lower() or "tts rocks" in last_user.lower():
            on_text("Hello from Arcane Realtime WAV collector for tts rocks. ")
            return
        if idx == 0:
            on_text("First clause spoken aloud to the listener. ")
            on_text("Second clause that should never be fully spoken. ")
            on_text("Third clause tail only present in unplayed text. ")
            cancel_event.wait(5.0)  # bounded Event.wait (no sleep polling); released by response.cancel
        else:
            on_text("Short second answer that completes cleanly. ")


class _MockGatewayHandler(_BaseHandler):
    def do_GET(self) -> None:
        owner: _GatewayOwner = self.server.owner  # type: ignore[attr-defined]
        path = urlsplit(self.path).path
        if path == "/health":
            if not self._authorized_http():
                return
            self._send_json(200, {
                "status": "ready", "model": "mock-arcane-llm",
                "capabilities": {"realtime": True, "stt_stream_ws": True},
                "tts_helper": True, "audio_helper": True,
            })
            return
        if path == "/v1/realtime":
            # Token auth via Sec-WebSocket-Protocol (arcane-token.<t>) or Bearer; exact-origin WS guard; non-echoed token.
            rt.serve_realtime(
                self,
                llm=self.server.llm_for_realtime,  # type: ignore[attr-defined]
                voice_url=owner.voice_base_url,
                voice_token=owner.token,
                authorize=lambda given: ws.token_matches(given, owner.token),
                allow_origin=lambda origin: origin in ALLOWED_ORIGINS,
            )
            return
        if path in ("/v1/audio/transcriptions/stream", "/audio/transcriptions/stream"):
            # WS subprotocol token (arcane-token.<t>) / Bearer / Origin auth is handled inside ws_upgrade.
            self._proxy_stt_ws(owner)
            return
        if not self._authorized_http():
            return
        if path in ("/v1/audio/voices", "/audio/voices"):
            status, hdrs, raw = http_request(owner.voice_base_url, "GET", "/v1/audio/voices", token=owner.token)
            self._send_bytes(status, raw, hdrs.get("content-type", "application/json"))
            return
        self._send_json(404, {"error": {"message": "Not found"}})

    def _proxy_stt_ws(self, owner: _GatewayOwner) -> None:
        client_ws = ws.ws_upgrade(
            self,
            protocols=("realtime",),
            authorize=lambda given: ws.token_matches(given, owner.token),
            allow_origin=lambda origin: origin in ALLOWED_ORIGINS,
        )
        if client_ws is None:
            return
        voice_hostport = urlsplit(owner.voice_base_url).netloc
        try:
            upstream = ws.ws_connect(
                f"ws://{voice_hostport}/v1/audio/transcriptions/stream",
                headers={"Authorization": f"Bearer {owner.token}"},
                timeout=5.0,
            )
        except Exception as exc:
            client_ws.close(1011, f"upstream unavailable: {exc}")
            return
        try:
            ws.ws_reverse_proxy(client_ws, upstream, keepalive_s=5.0, idle_timeout_s=20.0)
        finally:
            client_ws.close(timeout=0.5)
            upstream.close(timeout=0.5)

    def do_POST(self) -> None:
        owner: _GatewayOwner = self.server.owner  # type: ignore[attr-defined]
        path = urlsplit(self.path).path
        if not self._authorized_http():
            return
        if path in ("/v1/chat/completions",):
            self._chat_completions()
            return
        if path == "/v1/translate/live":
            self._translate_live()
            return
        if path in ("/v1/audio/speech", "/audio/speech"):
            self._speech_proxy(owner)
            return
        if path in ("/v1/audio/transcriptions", "/audio/transcriptions"):
            self._send_json(200, {"text": "hello world", "task": "transcribe"})
            return
        self._send_json(404, {"error": {"message": "Not found"}})

    def _chat_completions(self) -> None:
        try:
            req = json.loads(self._read_body().decode("utf-8"))
        except ValueError:
            self._send_json(400, {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}})
            return
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(400, {"error": {"message": "messages must be a non-empty list",
                                           "type": "invalid_request_error"}})
            return
        last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        reply = f"Co-host reply: {last_user}".strip()
        model = req.get("model") if isinstance(req.get("model"), str) else "mock-arcane-llm"
        created = int(time.time())
        if req.get("stream") is not True:
            self._send_json(200, {
                "id": "chatcmpl-ssn-1", "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21},
            })
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        for ev in (
            {"id": "chatcmpl-ssn-1", "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"id": "chatcmpl-ssn-1", "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": {"content": reply[:12]}, "finish_reason": None}]},
            {"id": "chatcmpl-ssn-1", "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": {"content": reply[12:]}, "finish_reason": None}]},
            {"id": "chatcmpl-ssn-1", "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ):
            self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _translate_live(self) -> None:
        try:
            req = json.loads(self._read_body().decode("utf-8"))
        except ValueError:
            self._send_json(400, {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}})
            return
        src = req.get("source_text")
        langs = req.get("target_langs")
        prev = req.get("prev_lines")
        if not isinstance(src, str) or not src or not isinstance(langs, list) or not 1 <= len(langs) <= 32 \
                or any(not isinstance(x, str) or not x for x in langs) or len(set(langs)) != len(langs):
            self._send_json(400, {"error": {"message": "source_text and distinct target_langs required",
                                           "type": "invalid_request_error"}})
            return
        if prev is not None and (not isinstance(prev, list) or any(not isinstance(x, str) for x in prev)):
            self._send_json(400, {"error": {"message": "prev_lines must be a list of strings",
                                           "type": "invalid_request_error"}})
            return
        model = req.get("model")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            self._send_json(400, {"error": {"message": "model must be a non-empty string",
                                           "type": "invalid_request_error"}})
            return
        model_name = model.strip() if isinstance(model, str) else "translator"
        continuity_note = f" (after {len(prev)} context lines)" if prev else ""
        translations = {}
        for i, lang in enumerate(langs):
            base = MOCK_TRANSLATIONS.get(lang, f"[{lang}] {src}")
            text = base + (f" {i + 1}" if lang not in MOCK_TRANSLATIONS else "") + (continuity_note if i == 0 else "")
            translations[lang] = text
        stream = req.get("stream", True)
        if not stream:
            self._send_json(200, {
                "model": model_name, "mode": "fork_kv",
                "translations": {lang: {"text": txt, "finish_reason": "stop"}
                                 for lang, txt in translations.items()},
                "usage": {"prompt_tokens": 40, "completion_tokens": 64},
            })
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Arcane-Translate-Mode", "fork_kv")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        for lang in langs:
            text = translations[lang]
            mid = max(1, len(text) // 2)
            for piece in (text[:mid], text[mid:]):
                ev = {"lang": lang, "delta": piece, "done": False, "finish_reason": None}
                self.wfile.write(("data: " + json.dumps(ev, ensure_ascii=False) + "\n\n").encode("utf-8"))
            fin = {"lang": lang, "delta": "", "done": True, "finish_reason": "stop"}
            self.wfile.write(("data: " + json.dumps(fin, ensure_ascii=False) + "\n\n").encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _speech_proxy(self, owner: _GatewayOwner) -> None:
        raw_body = self._read_body()
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except ValueError:
            self._send_json(400, {"error": {"message": "Invalid JSON body"}})
            return
        vparts = urlsplit(owner.voice_base_url)
        upstream_conn = http.client.HTTPConnection(vparts.hostname, vparts.port, timeout=HTTP_TIMEOUT_S)
        with owner.tts_cond:
            owner.proxy_tts_active += 1
        try:
            upstream_conn.request("POST", "/v1/audio/speech", body=raw_body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {owner.token}",
            })
            resp = upstream_conn.getresponse()
            headers = {k.lower(): v for k, v in resp.getheaders()}
            content_type = headers.get("content-type", "application/octet-stream")
            passthrough = {k: v for k, v in resp.getheaders() if k.lower().startswith("x-arcane-audio-")}
            raw_fmt = req.get("response_format")
            fmt = ("pcm" if req.get("stream") is True else "wav") if raw_fmt in (None, "") else str(raw_fmt)
            if resp.status != 200 or req.get("stream") is not True or fmt != "pcm":
                self._send_bytes(resp.status, resp.read(), content_type, passthrough)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Transfer-Encoding", "chunked")
            for k, v in passthrough.items():
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.flush()
            try:
                while True:
                    chunk = resp.read1(16384)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                # Client aborted (barge-in): propagate SHUT_RDWR to the TTS upstream so it frees its slot now.
                with contextlib.suppress(OSError):
                    if upstream_conn.sock is not None:
                        upstream_conn.sock.shutdown(socket.SHUT_RDWR)
                self.close_connection = True
        finally:
            upstream_conn.close()
            with owner.tts_cond:
                owner.proxy_tts_active -= 1
                owner.tts_cond.notify_all()


# Mock harness base --------------------------------------------------------------------------------------------

class EcosystemMockCase(unittest.TestCase):
    """Starts one mock voice server and one mock universal_server gateway per test; checks zero leaked threads."""

    def setUp(self) -> None:
        self._threads_before = set(threading.enumerate())
        self.addCleanup(self._assert_no_leaked_threads)

        self.voice_owner = _MockVoiceOwner(token=TOKEN)
        self.voice_httpd, self.voice_thread, self.voice_hostport = _make_server(
            _MockVoiceHandler, self.voice_owner)
        self.voice_base_url = f"http://{self.voice_hostport}"

        self.gw_owner = _GatewayOwner(self.voice_base_url, token=TOKEN)
        self.gw_httpd, self.gw_thread, self.gw_hostport = _make_server(_MockGatewayHandler, self.gw_owner)
        self.gw_httpd.llm_for_realtime = _MockLlmForRealtime()  # type: ignore[attr-defined]
        self.llm_for_realtime = self.gw_httpd.llm_for_realtime  # type: ignore[attr-defined]
        self.gw_base_url = f"http://{self.gw_hostport}"

        def stop_all() -> None:
            for wsock in list(getattr(self, "_open_ws", [])):
                with contextlib.suppress(Exception):
                    wsock.close(timeout=0.5)
            _stop_server(self.gw_httpd, self.gw_thread)
            _stop_server(self.voice_httpd, self.voice_thread)

        self.addCleanup(stop_all)

    def _assert_no_leaked_threads(self) -> None:
        deadline = time.monotonic() + 3.0
        while True:
            leaked = [t for t in threading.enumerate() if t not in self._threads_before]
            if not leaked:
                return
            for t in leaked:
                t.join(timeout=0.1)
            if time.monotonic() >= deadline:
                self.fail(f"leaked threads after test: {[t.name for t in leaked]}")

    def track_ws(self, client: ws.WebSocket) -> ws.WebSocket:
        if not hasattr(self, "_open_ws"):
            self._open_ws: list[ws.WebSocket] = []
        self._open_ws.append(client)
        self.addCleanup(client.close, timeout=0.5)
        return client

    def gw_headers(self, origin: str | None = None, extra: dict[str, str] | None = None,
                   with_token: bool = True) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if origin:
            hdrs["Origin"] = origin
        if with_token:
            hdrs["Authorization"] = f"Bearer {TOKEN}"
        hdrs.update(extra or {})
        return hdrs

    def assert_pna_preflight(self, origin: str) -> None:
        status, hdrs, _ = http_request(self.gw_base_url, "OPTIONS", "/v1/audio/speech", headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
            "Access-Control-Request-Private-Network": "true",
        })
        self.assertEqual(status, 204, hdrs)
        self.assertEqual(hdrs.get("access-control-allow-origin"), origin)
        self.assertEqual(hdrs.get("access-control-allow-private-network"), "true")
        vary = hdrs.get("vary", "").lower()
        self.assertIn("origin", vary)
        allow_methods = hdrs.get("access-control-allow-methods", "")
        self.assertIn("POST", allow_methods)
        allow_hdrs = hdrs.get("access-control-allow-headers", "").lower()
        self.assertIn("authorization", allow_hdrs)
        self.assertIn("content-type", allow_hdrs)


# Tests: CORS / PNA / Auth security ----------------------------------------------------------------------------

class EcosystemSecurityTests(EcosystemMockCase):
    def test_ssn_pna_preflight(self) -> None:
        self.assert_pna_preflight(SSN_ORIGIN)
        # Direct voice server preflight matches the same exact-origin PNA contract.
        status, hdrs, _ = http_request(self.voice_base_url, "OPTIONS", "/v1/audio/speech", headers={
            "Origin": SSN_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Private-Network": "true",
        })
        self.assertEqual(status, 204)
        self.assertEqual(hdrs.get("access-control-allow-origin"), SSN_ORIGIN)
        self.assertEqual(hdrs.get("access-control-allow-private-network"), "true")
        self.assertIn("origin", hdrs.get("vary", "").lower())

    def test_caption_and_tts_pna_preflight(self) -> None:
        self.assert_pna_preflight(CAPTION_ORIGIN)
        self.assert_pna_preflight(TTS_ORIGIN)

    def test_foreign_origin_denied_http_and_ws(self) -> None:
        status, hdrs, _ = http_request(self.gw_base_url, "OPTIONS", "/v1/chat/completions", headers={
            "Origin": EVIL_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Private-Network": "true",
        })
        self.assertEqual(status, 204)
        self.assertIsNone(hdrs.get("access-control-allow-origin"))
        self.assertNotEqual(hdrs.get("access-control-allow-private-network"), "true")

        # Lookalike suffix origins are never allowed either.
        _, look_hdrs, _ = http_request(self.gw_base_url, "GET", "/v1/audio/voices", headers=self.gw_headers(
            "https://socialstream.ninja.evil.example"))
        self.assertIsNone(look_hdrs.get("access-control-allow-origin"))

        status, hdrs, _ = http_request(self.gw_base_url, "GET", "/v1/audio/voices", headers=self.gw_headers(
            EVIL_ORIGIN))
        self.assertEqual(status, 200)
        self.assertIsNone(hdrs.get("access-control-allow-origin"))

        for ws_path in ("/v1/audio/transcriptions/stream", "/v1/realtime"):
            with self.assertRaises(ws.HandshakeError) as caught:
                ws.ws_connect(ws_base(self.gw_base_url) + ws_path,
                              protocols=("realtime", f"arcane-token.{TOKEN}"),
                              headers={"Origin": EVIL_ORIGIN}, timeout=5.0)
            self.assertEqual(caught.exception.status, 403, f"{ws_path}: {caught.exception}")

    def test_mock_gateway_health_exposes_nested_capabilities(self) -> None:
        status, _, raw = http_request(self.gw_base_url, "GET", "/health",
                                      headers=self.gw_headers(SSN_ORIGIN))
        self.assertEqual(status, 200)
        doc = json.loads(raw)
        self.assertIsInstance(doc.get("capabilities"), dict)
        self.assertIs(doc["capabilities"].get("realtime"), True)
        self.assertIn(doc["capabilities"].get("stt_stream_ws"), (True, "/v1/audio/transcriptions/stream"))
        self.assertNotIn("realtime", doc)
        self.assertNotIn("stt_stream_ws", doc)


class SsnAndAuthTests(EcosystemMockCase):
    def test_chat_completions_auth_and_bearer_checks(self) -> None:
        payload = json.dumps({
            "model": "mock-arcane-llm",
            "messages": [{"role": "user", "content": "Say hello"}],
            "stream": False,
        }).encode("utf-8")
        ctype = {"Content-Type": "application/json"}

        status, hdrs, raw = http_request(self.gw_base_url, "POST", "/v1/chat/completions", body=payload,
                                         headers={**ctype, "Origin": SSN_ORIGIN})
        self.assertEqual(status, 401)
        self.assertEqual(hdrs.get("www-authenticate"), "Bearer")
        self.assertIn("error", json.loads(raw))

        status, _, _ = http_request(self.gw_base_url, "POST", "/v1/chat/completions", body=payload,
                                    headers={**ctype, "Origin": SSN_ORIGIN, "Authorization": "Bearer wrong"})
        self.assertEqual(status, 401)

        # Pre-authorized OPTIONS preflight must not require a token.
        status, _, _ = http_request(self.gw_base_url, "OPTIONS", "/v1/chat/completions",
                                    headers={"Origin": SSN_ORIGIN})
        self.assertEqual(status, 204)

        # Authorization: Bearer <token> and X-Arcane-Pair-Token both pass (residency.verify_request contract).
        for auth_hdr in ({"Authorization": f"Bearer {TOKEN}"}, {"X-Arcane-Pair-Token": TOKEN}):
            status, hdrs, raw = http_request(
                self.gw_base_url, "POST", "/v1/chat/completions", body=payload,
                headers={**ctype, "Origin": SSN_ORIGIN, **auth_hdr})
            self.assertEqual(status, 200, raw)
            self.assertEqual(hdrs.get("access-control-allow-origin"), SSN_ORIGIN)
            self.assertIn("choices", json.loads(raw))

    def test_ssn_bot_html_non_streaming_payload_shape(self) -> None:
        # bot.html consumes non-streaming OpenAI chat completion JSON (choices[0].message.content).
        status, hdrs, raw = http_request(
            self.gw_base_url, "POST", "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "Welcome chat to the stream"}],
                             "stream": False, "model": "mock-arcane-llm"}).encode("utf-8"),
            headers=self.gw_headers(SSN_ORIGIN, {"Content-Type": "application/json"}))
        self.assertEqual(status, 200)
        self.assertTrue(hdrs["content-type"].startswith("application/json"))
        self.assertEqual(hdrs.get("access-control-allow-origin"), SSN_ORIGIN)
        doc = json.loads(raw)
        self.assertEqual(doc["object"], "chat.completion")
        self.assertIsInstance(doc["id"], str)
        choice = doc["choices"][0]
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertIsInstance(choice["message"]["content"], str)
        self.assertTrue(choice["message"]["content"])
        self.assertEqual(choice["finish_reason"], "stop")
        # bot.html's downstream chat message JSON payload carries the assistant content under "message".
        bot_message = {"id": doc["id"], "message": choice["message"]["content"], "username": "Arcane Co-host"}
        self.assertTrue(bot_message["message"])
        self.assertIn("Welcome chat to the stream", bot_message["message"])

    def test_ssn_cohost_overlay_sse_payload_shape(self) -> None:
        # cohost-overlay.html incrementally consumes chat.completion.chunk SSE deltas + [DONE].
        status, hdrs, raw = http_request(
            self.gw_base_url, "POST", "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "Overlay update"}],
                             "stream": True, "model": "mock-arcane-llm"}).encode("utf-8"),
            headers=self.gw_headers(SSN_ORIGIN, {"Content-Type": "application/json"}))
        self.assertEqual(status, 200)
        self.assertTrue(hdrs["content-type"].startswith("text/event-stream"))
        self.assertEqual(hdrs.get("access-control-allow-origin"), SSN_ORIGIN)
        self.assertIn("no-cache", hdrs.get("cache-control", ""))
        events, saw_done, _ = parse_sse(raw)
        self.assertTrue(saw_done, "SSE stream must end with data: [DONE]")
        self.assertTrue(events)
        pieces = []
        finish_reasons = []
        for ev in events:
            self.assertEqual(ev["object"], "chat.completion.chunk")
            delta = ev["choices"][0]["delta"]
            if "content" in delta:
                self.assertIsInstance(delta["content"], str)
                pieces.append(delta["content"])
            if ev["choices"][0].get("finish_reason"):
                finish_reasons.append(ev["choices"][0]["finish_reason"])
        full_text = "".join(pieces)
        self.assertTrue(full_text)
        self.assertEqual(finish_reasons[-1], "stop")
        self.assertIn("Overlay update", full_text)


# Tests: caption.ninja ----------------------------------------------------------------------------------------

class CaptionNinjaTests(EcosystemMockCase):
    def test_stt_stream_vad_partial_stable_final_and_chunk_size(self) -> None:
        client = self.track_ws(ws.ws_connect(
            ws_base(self.gw_base_url) + "/v1/audio/transcriptions/stream",
            headers={"Origin": CAPTION_ORIGIN, "Authorization": f"Bearer {TOKEN}"},
            timeout=5.0))
        ready = json.loads(client.recv(WS_WAIT_S))
        self.assertEqual(ready["type"], "ready")
        self.assertEqual(ready["sample_rate"], 16000)
        self.assertEqual(ready["encoding"], "pcm_s16le")

        client.send(json.dumps({"type": "config", "vad": "silero", "sample_rate": 16000,
                                "encoding": "pcm_s16le"}))

        speech_100ms = synth_pcm("caption audio phrase", "af_heart", rate=16000)[:3200]
        speech_100ms = speech_100ms.ljust(3200, b"\x00")
        silence_100ms = b"\x00" * 3200

        # Build: 2 speech frames, one exact 64 KiB boundary speech frame, more speech, then silence.
        big_speech = (synth_pcm("a long speech block for sixty four kibibyte frame", "af_heart", rate=16000)
                      * 8)[:65536]
        self.assertEqual(len(big_speech), 65536)
        chunks = [speech_100ms, speech_100ms, big_speech, speech_100ms, speech_100ms,
                  silence_100ms, silence_100ms, silence_100ms]
        for ch in chunks:
            self.assertLessEqual(len(ch), MAX_CLIENT_AUDIO_CHUNK)
            client.send(ch)

        events: list[dict[str, Any]] = []
        deadline = time.monotonic() + WS_WAIT_S
        while time.monotonic() < deadline:
            ev = json.loads(client.recv(max(0.05, deadline - time.monotonic())))
            self.assertNotEqual(ev["type"], "error", ev)
            events.append(ev)
            if ev["type"] == "final":
                break
        types = {e["type"] for e in events}
        for required in ("vad", "partial", "stable", "final"):
            self.assertIn(required, types, f"missing {required} in {sorted(types)}")
        vad_states = [e["state"] for e in events if e["type"] == "vad"]
        self.assertIn("speech_start", vad_states)
        self.assertIn("speech_end", vad_states)
        for e in events:
            if e["type"] in ("partial", "stable", "final"):
                self.assertIsInstance(e["text"], str)
                self.assertTrue(e["text"])
                self.assertIsInstance(e["t1_ms"], int)
                self.assertIsInstance(e["rev"], int)
        revs = [e["rev"] for e in events if "rev" in e]
        self.assertEqual(revs, sorted(revs))
        self.assertLessEqual(self.voice_owner.max_binary_frame_seen, MAX_CLIENT_AUDIO_CHUNK)
        client.close()

    def test_stt_stream_ordered_reset_ack_seq(self) -> None:
        client = self.track_ws(ws.ws_connect(
            ws_base(self.gw_base_url) + "/v1/audio/transcriptions/stream",
            protocols=(f"arcane-token.{TOKEN}",),
            headers={"Origin": CAPTION_ORIGIN}, timeout=5.0))
        ready = json.loads(client.recv(WS_WAIT_S))
        self.assertEqual(ready["type"], "ready")

        for seq in (101, 102, 103, 104):
            client.send(json.dumps({"type": "reset", "seq": seq}))
        acks = [json.loads(client.recv(WS_WAIT_S)) for _ in range(4)]
        self.assertEqual([a["type"] for a in acks], ["reset_ack"] * 4)
        self.assertEqual([a["seq"] for a in acks], [101, 102, 103, 104])

        # Stream time and VAD still work after reset.
        client.send(json.dumps({"type": "config", "vad": "silero", "sample_rate": 16000}))
        speech = synth_pcm("post reset speech", "af_heart", rate=16000)[:3200].ljust(3200, b"\x00")
        client.send(speech)
        client.send(b"\x00" * 3200 * 4)
        deadline = time.monotonic() + WS_WAIT_S
        got_final = False
        while time.monotonic() < deadline and not got_final:
            ev = json.loads(client.recv(max(0.05, deadline - time.monotonic())))
            if ev["type"] == "final":
                got_final = True
        self.assertTrue(got_final)
        client.close()

    def test_stt_stream_manual_vad_off_limit_exceeded(self) -> None:
        client = self.track_ws(ws.ws_connect(
            ws_base(self.gw_base_url) + "/v1/audio/transcriptions/stream",
            headers={"Origin": CAPTION_ORIGIN, "Authorization": f"Bearer {TOKEN}"}, timeout=5.0))
        self.assertEqual(json.loads(client.recv(WS_WAIT_S))["type"], "ready")
        client.send(json.dumps({"type": "config", "vad": "off", "sample_rate": 16000, "encoding": "pcm_s16le"}))

        # 29 chunks * 16384 samples = 475,136 samples (29.696 s < 30 s); 30th crosses 480,000 samples (30 s).
        chunk = b"\x01\x00" * 16384  # 32 KiB, well under the 64 KiB client chunk budget
        self.assertLessEqual(len(chunk), MAX_CLIENT_AUDIO_CHUNK)
        for _ in range(29):
            client.send(chunk)
        # Commit at <= 30 s produces a manual final with reason="commit".
        client.send(json.dumps({"type": "commit"}))
        ev = json.loads(client.recv(WS_WAIT_S))
        self.assertEqual(ev["type"], "final", ev)
        self.assertEqual(ev.get("reason"), "commit")
        self.assertTrue(ev.get("text"))
        self.assertLessEqual(ev["t1_ms"], 30000)

        # Reset clears the manual buffer; sending > 30 s now triggers audio_limit_exceeded.
        client.send(json.dumps({"type": "reset", "seq": 77}))
        self.assertEqual(json.loads(client.recv(WS_WAIT_S)), {"type": "reset_ack", "seq": 77})
        for _ in range(30):
            client.send(chunk)
        err = json.loads(client.recv(WS_WAIT_S))
        self.assertEqual(err["type"], "error", err)
        self.assertEqual(err.get("code"), "audio_limit_exceeded", err)
        client.close()

    def test_translate_live_8lang_sse_and_context_continuity(self) -> None:
        prev_lines = ["Hello everyone, welcome to caption dot ninja.", "Thanks for joining us tonight."]
        payload = {
            "source_text": "Our live translation bridge is running smoothly today.",
            "target_langs": TARGET_LANGS_8,
            "prev_lines": prev_lines,
            "context": 1,  # caption.ninja-style 1-line continuity hint alongside explicit prev_lines
            "model": "translator",
            "stream": True,
            "max_tokens": 64,
        }
        status, hdrs, raw = http_request(
            self.gw_base_url, "POST", "/v1/translate/live",
            body=json.dumps(payload).encode("utf-8"),
            headers=self.gw_headers(CAPTION_ORIGIN, {"Content-Type": "application/json"}))
        self.assertEqual(status, 200, raw)
        self.assertTrue(hdrs["content-type"].startswith("text/event-stream"))
        self.assertEqual(hdrs.get("access-control-allow-origin"), CAPTION_ORIGIN)

        events, saw_done, _ = parse_sse(raw)
        all_done = {e["lang"] for e in events if e.get("done") is True}
        self.assertTrue(saw_done or all_done == set(TARGET_LANGS_8), (saw_done, all_done))
        assembled = {lang: "" for lang in TARGET_LANGS_8}
        for ev in events:
            lang = ev.get("lang")
            self.assertIn(lang, assembled)
            assembled[lang] += ev.get("delta") or ""
            if ev.get("done"):
                self.assertEqual(ev.get("finish_reason"), "stop")
        self.assertTrue(all(assembled.values()))
        self.assertEqual(len(set(assembled.values())), 8, assembled)

        # Non-streaming parity + explicit prev_lines validation (context=1 continuity contract).
        payload2 = {**payload, "stream": False}
        status, _, raw2 = http_request(
            self.gw_base_url, "POST", "/v1/translate/live",
            body=json.dumps(payload2).encode("utf-8"),
            headers=self.gw_headers(CAPTION_ORIGIN, {"Content-Type": "application/json"}))
        self.assertEqual(status, 200, raw2)
        doc = json.loads(raw2)
        self.assertEqual(doc.get("model"), "translator")
        self.assertEqual(set(doc["translations"].keys()), set(TARGET_LANGS_8))
        for lang in TARGET_LANGS_8:
            self.assertTrue(doc["translations"][lang]["text"])
            self.assertEqual(doc["translations"][lang]["finish_reason"], "stop")
        self.assertIn(doc.get("mode"), ("fork_kv", "fallback"))

        # Bad target_langs or prev_lines rejected with 400 before generation.
        bad = {**payload, "target_langs": ["French", "French"]}
        status, _, _ = http_request(self.gw_base_url, "POST", "/v1/translate/live",
                                    body=json.dumps(bad).encode("utf-8"),
                                    headers=self.gw_headers(CAPTION_ORIGIN, {"Content-Type": "application/json"}))
        self.assertEqual(status, 400)
        bad_model = {**payload, "model": 123}
        status, _, _ = http_request(self.gw_base_url, "POST", "/v1/translate/live",
                                    body=json.dumps(bad_model).encode("utf-8"),
                                    headers=self.gw_headers(CAPTION_ORIGIN, {"Content-Type": "application/json"}))
        self.assertEqual(status, 400)


# Tests: tts.rocks --------------------------------------------------------------------------------------------

class TtsRocksTests(EcosystemMockCase):
    def test_voices_schema(self) -> None:
        status, hdrs, raw = http_request(self.gw_base_url, "GET", "/v1/audio/voices",
                                         headers=self.gw_headers(TTS_ORIGIN))
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("access-control-allow-origin"), TTS_ORIGIN)
        doc = json.loads(raw)
        self.assertIsInstance(doc.get("backend"), str)
        self.assertTrue(doc["backend"])
        self.assertIsInstance(doc.get("model"), str)
        self.assertTrue(doc["model"])
        self.assertIn(doc.get("default_voice"), {v["id"] for v in doc["voices"]})
        self.assertIsInstance(doc.get("aliases"), dict)
        self.assertTrue(doc["aliases"])
        self.assertIsInstance(doc.get("voices"), list)
        self.assertTrue(doc["voices"])
        ids = set()
        for v in doc["voices"]:
            self.assertIsInstance(v.get("id"), str)
            self.assertIsInstance(v.get("name"), str)
            self.assertTrue(v["name"])
            self.assertIsInstance(v.get("language"), str)
            self.assertTrue(v["language"])
            ids.add(v["id"])
        for required in ("af_heart", "af_bella", "am_adam"):
            self.assertIn(required, ids)

    def test_speech_buffered_wav(self) -> None:
        status, hdrs, raw = http_request(
            self.gw_base_url, "POST", "/v1/audio/speech",
            body=json.dumps({"input": "Buffered WAV for tts rocks.", "voice": "af_heart",
                             "response_format": "wav", "stream": False}).encode("utf-8"),
            headers=self.gw_headers(TTS_ORIGIN, {"Content-Type": "application/json"}))
        self.assertEqual(status, 200)
        self.assertIn("audio/wav", hdrs.get("content-type", ""))
        self.assertEqual(hdrs.get("access-control-allow-origin"), TTS_ORIGIN)
        pcm, rate, channels = read_wav(raw)
        self.assertEqual(rate, 24000)
        self.assertEqual(channels, 1)
        self.assertGreater(len(pcm), 1000)
        self.assertEqual(len(pcm) % 2, 0)

    def test_speech_chunked_raw_pcm_and_expose_headers(self) -> None:
        parts = urlsplit(self.gw_base_url)
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=HTTP_TIMEOUT_S)
        try:
            body = json.dumps({"input": "First sentence streams out. Second sentence follows in chunks.",
                               "voice": "af_heart", "response_format": "pcm", "stream": True})
            conn.request("POST", "/v1/audio/speech", body=body, headers=self.gw_headers(
                TTS_ORIGIN, {"Content-Type": "application/json"}))
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("X-Arcane-Audio-Sample-Rate"), "24000")
            self.assertEqual(resp.getheader("X-Arcane-Audio-Channels"), "1")
            self.assertEqual(resp.getheader("X-Arcane-Audio-Sample-Format").lower(), "s16le")
            exposed = (resp.getheader("Access-Control-Expose-Headers") or "").lower()
            for h in AUDIO_FORMAT_HEADERS:
                self.assertIn(h.lower(), exposed)
            self.assertEqual(resp.getheader("Access-Control-Allow-Origin"), TTS_ORIGIN)
            pieces, chunks = bytearray(), 0
            while True:
                piece = resp.read1(4096)
                if not piece:
                    break
                pieces.extend(piece)
                chunks += 1
            self.assertGreater(len(pieces), 1000)
            self.assertEqual(len(pieces) % 2, 0)
            self.assertGreaterEqual(chunks, 1)
        finally:
            conn.close()

    def test_speech_concurrent_multivoice_requests(self) -> None:
        def one(voice: str, stream: bool) -> tuple[str, int, str, bytes, dict[str, str]]:
            fmt = "pcm" if stream else "wav"
            status, hdrs, raw = http_request(
                self.gw_base_url, "POST", "/v1/audio/speech",
                body=json.dumps({"input": f"Multi voice synthesis check for {voice}.", "voice": voice,
                                 "response_format": fmt, "stream": stream}).encode("utf-8"),
                headers=self.gw_headers(TTS_ORIGIN, {"Content-Type": "application/json"}))
            audio = raw if fmt == "pcm" else read_wav(raw)[0]
            return voice, status, hdrs.get("x-arcane-audio-voice", voice), audio, hdrs

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(one, "af_heart", False),
                pool.submit(one, "af_bella", True),
                pool.submit(one, "am_adam", True),
            ]
            results = [f.result(timeout=HTTP_TIMEOUT_S) for f in futs]

        for voice, status, hdr_voice, audio, hdrs in results:
            self.assertEqual(status, 200, voice)
            self.assertEqual(hdr_voice, voice)
            self.assertGreater(len(audio), 1000)
            self.assertEqual(hdrs.get("access-control-allow-origin"), TTS_ORIGIN)
        self.assertEqual(len({audio for _, _, _, audio, _ in results}), 3, "voices produced distinct waveforms")
        self.assertTrue(self.voice_owner.wait_tts_idle(timeout=5.0))

    def test_speech_barge_in_shut_rdwr_releases_slot(self) -> None:
        long_input = " ".join(f"Sentence number {i} is intentionally long for barge in." for i in range(40))
        body = json.dumps({"input": long_input, "voice": "af_heart",
                           "response_format": "pcm", "stream": True}).encode("utf-8")
        raw_sock = socket.create_connection(("127.0.0.1", self.gw_httpd.server_address[1]), timeout=10.0)
        req_lines = [
            f"POST /v1/audio/speech HTTP/1.1", f"Host: {self.gw_hostport}",
            f"Origin: {TTS_ORIGIN}", f"Authorization: Bearer {TOKEN}",
            "Content-Type: application/json", f"Content-Length: {len(body)}", "Connection: close", "", "",
        ]
        raw_sock.sendall("\r\n".join(req_lines).encode("latin-1") + body)
        received = b""
        deadline = time.monotonic() + 5.0
        while b"\r\n\r\n" not in received and time.monotonic() < deadline:
            received += raw_sock.recv(4096)
        self.assertIn(b" 200 ", received.split(b"\r\n", 1)[0])
        head, _, rest = received.partition(b"\r\n\r\n")
        self.assertIn(b"X-Arcane-Audio-Sample-Rate: 24000", head)
        # Read until we have some streamed PCM bytes past the headers.
        while len(rest) < 100 and time.monotonic() < deadline:
            more = raw_sock.recv(4096)
            self.assertTrue(more, "connection closed before first PCM bytes arrived")
            rest += more
        self.assertGreater(len(rest), 0, "received first streamed PCM chunk before aborting")
        raw_sock.shutdown(socket.SHUT_RDWR)
        raw_sock.close()

        self.assertTrue(self.voice_owner.barge_in_event.wait(5.0), "voice backend saw barge-in disconnect")
        self.assertTrue(self.voice_owner.wait_tts_idle(timeout=5.0), "TTS slot released after SHUT_RDWR")
        self.assertTrue(self.gw_owner.wait_proxy_tts_idle(timeout=5.0), "Gateway TTS proxy slot released")

        # Slot is usable immediately by a fresh request (no leaked lease / stuck semaphore).
        status, _, raw = http_request(
            self.gw_base_url, "POST", "/v1/audio/speech",
            body=json.dumps({"input": "Back online after barge in.", "voice": "af_bella",
                             "response_format": "wav", "stream": False}).encode("utf-8"),
            headers=self.gw_headers(TTS_ORIGIN, {"Content-Type": "application/json"}))
        self.assertEqual(status, 200)
        self.assertGreater(len(read_wav(raw)[0]), 1000)


# Tests: Full-duplex /v1/realtime -------------------------------------------------------------------------------

class RealtimeBridgeTests(EcosystemMockCase):
    def test_protocol_auth_and_token_not_echoed_in_101(self) -> None:
        # 1) ws_stdlib.ws_connect path: subprotocol token is consumed for auth, never selected/echoed.
        client = self.track_ws(ws.ws_connect(
            ws_base(self.gw_base_url) + "/v1/realtime",
            protocols=("realtime", f"arcane-token.{TOKEN}"),
            headers={"Origin": SSN_ORIGIN}, timeout=5.0))
        self.assertEqual(client.protocol, "realtime")
        self.assertNotIn(TOKEN, client.protocol or "")
        self.assertNotIn("arcane-token", client.protocol or "")
        created = json.loads(client.recv(WS_WAIT_S))
        self.assertEqual(created["type"], "session.created")
        self.assertIn("session", created)
        self.assertIn("id", created["session"])
        client.close()

        # 2) Raw 101 header inspection: token absent from every 101 response header byte.
        raw_sock, head = raw_ws_upgrade_head(
            "127.0.0.1", self.gw_httpd.server_address[1], "/v1/realtime",
            origin=SSN_ORIGIN, protocols=("realtime", f"arcane-token.{TOKEN}"))
        try:
            head_text = head.decode("latin-1")
            status_line = head_text.split("\r\n", 1)[0]
            self.assertTrue(status_line.startswith("HTTP/1.1 101"), status_line)
            self.assertIn("sec-websocket-protocol: realtime", head_text.lower())
            self.assertNotIn(TOKEN, head_text)
            self.assertNotIn("arcane-token", head_text.lower())
        finally:
            raw_sock.close()

        # 3) Wrong token -> 401, missing token -> 401.
        for protos in (("realtime", "arcane-token.wrong-token"), ("realtime",)):
            with self.assertRaises(ws.HandshakeError) as caught:
                ws.ws_connect(ws_base(self.gw_base_url) + "/v1/realtime", protocols=protos,
                              headers={"Origin": SSN_ORIGIN}, timeout=5.0)
            self.assertEqual(caught.exception.status, 401)

    def test_full_duplex_manual_turn_cancel_and_spoken_truncate(self) -> None:
        client = self.track_ws(ws.ws_connect(
            ws_base(self.gw_base_url) + "/v1/realtime",
            protocols=("realtime", f"arcane-token.{TOKEN}"),
            headers={"Origin": SSN_ORIGIN}, timeout=5.0))

        # 1) session.created
        created, _ = recv_json_until(client, "session.created", timeout=WS_WAIT_S)
        self.assertEqual(created["session"]["input_audio_format"], "pcm16")

        # 2) session.update -> session.updated (manual turn_detection=None, voice af_heart, 16 kHz input PCM)
        client.send(json.dumps({"type": "session.update",
                                "session": {"turn_detection": None, "voice": "af_heart",
                                            "input_audio_sample_rate": 16000}}))
        updated, _ = recv_json_until(client, "session.updated", timeout=WS_WAIT_S)
        self.assertIsNone(updated["session"]["turn_detection"])
        self.assertEqual(updated["session"]["voice"], "af_heart")
        self.assertEqual(updated["session"]["input_audio_sample_rate"], 16000)

        # 3) input_audio_buffer.append (pcm16 base64) -> input_audio_buffer.commit
        pcm16 = synth_pcm("Tell me a story about bridges", "af_heart", rate=16000)
        for pos in range(0, len(pcm16), 16384):
            client.send(json.dumps({"type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(pcm16[pos:pos + 16384]).decode("ascii")}))
        client.send(json.dumps({"type": "input_audio_buffer.commit"}))
        committed, _ = recv_json_until(client, "input_audio_buffer.committed", timeout=WS_WAIT_S)
        user_item_id = committed["item_id"]
        self.assertTrue(user_item_id)

        # 4) transcription.completed (OpenAI conversation.item.input_audio_transcription.completed)
        client.send(json.dumps({"type": "response.create"}))
        transcript_ev, seen = recv_json_until(client, "transcription.completed", timeout=WS_WAIT_S)
        self.assertEqual(transcript_ev["type"], "conversation.item.input_audio_transcription.completed")
        self.assertTrue(transcript_ev["transcript"])
        self.assertEqual(transcript_ev["item_id"], committed["item_id"])
        self.assertNotIn("error", [e.get("type") for e in seen])

        # 5) response.audio.delta
        audio_ev, _ = recv_json_until(client, "response.audio.delta", timeout=WS_WAIT_S)
        self.assertIn("delta", audio_ev)
        first_pcm = base64.b64decode(audio_ev["delta"])
        self.assertGreater(len(first_pcm), 0)
        self.assertEqual(len(first_pcm) % 2, 0)
        response_id = audio_ev["response_id"]
        item_id = audio_ev["item_id"]
        delivered_bytes = len(first_pcm)
        pre_cancel_events: list[dict[str, Any]] = []
        # Read one more immediately queued frame if available without dropping non-audio events.
        with contextlib.suppress(TimeoutError, ws.WsClosed):
            nxt = json.loads(client.recv(0.05))
            if nxt.get("type") == "response.audio.delta" and nxt.get("response_id") == response_id:
                delivered_bytes += len(base64.b64decode(nxt["delta"]))
            else:
                pre_cancel_events.append(nxt)
        self.assertNotIn("error", [e.get("type") for e in pre_cancel_events], pre_cancel_events)

        # 6) response.cancel barge-in -> response.done(status="cancelled")
        client.send(json.dumps({"type": "response.cancel", "response_id": response_id}))
        done_ev, before_done = recv_json_until(client, "response.done", timeout=WS_WAIT_S)
        self.assertEqual(done_ev["response"]["status"], "cancelled")
        details = done_ev["response"].get("status_details") or {}
        self.assertEqual(details.get("type"), "cancelled")
        self.assertEqual(done_ev["response"]["id"], response_id)
        # Events in before_done[:-1] arrived BEFORE response.done: in-flight audio deltas of this turn are
        # legitimate and accepted (not counted as user-played audio for the subsequent truncate offset).
        for ev in before_done[:-1]:
            self.assertNotEqual(ev.get("type"), "error", ev)
            if ev.get("type") == "response.audio.delta" and ev.get("response_id") == response_id:
                inflight_pcm = base64.b64decode(ev["delta"])
                self.assertGreater(len(inflight_pcm), 0)
                self.assertEqual(len(inflight_pcm) % 2, 0)

        # Drain queued events AFTER response.done and inspect them rather than discarding them.
        post_done_events: list[dict[str, Any]] = []
        post_done_deadline = time.monotonic() + 0.05
        while time.monotonic() < post_done_deadline:
            try:
                post_ev = json.loads(client.recv(max(0.01, post_done_deadline - time.monotonic())))
            except (TimeoutError, ws.WsClosed):
                break
            post_done_events.append(post_ev)
        self.assertNotIn("error", [e.get("type") for e in post_done_events], post_done_events)
        for ev in post_done_events:
            if ev.get("type") == "response.audio.delta":
                self.assertNotEqual(ev.get("response_id"), response_id, "audio delta after response.done")

        # 7) spoken-only conversation.item.truncate -> conversation.item.truncated
        # Derive expected spoken history independently from the known mock reply text, mock PCM clause
        # durations, and the truncate ms offset -- never read the mutated session item back.
        delivered_ms = int((delivered_bytes // 2) * 1000 // 24000)
        end_ms = max(0, delivered_ms)
        known_reply_chunks = (
            "First clause spoken aloud to the listener. ",
            "Second clause that should never be fully spoken. ",
            "Third clause tail only present in unplayed text. ",
        )
        splitter = rt.ClauseSplitter()
        clause_texts: list[str] = []
        for chunk in known_reply_chunks:
            clause_texts.extend(splitter.push(chunk))
        expected_clauses: list[rt.Clause] = []
        cursor_samples = 0
        for clause_text in clause_texts:
            n_samples = len(synth_pcm(clause_text.strip(), "af_heart", rate=rt.TTS_RATE)) // 2
            expected_clauses.append(rt.Clause(
                clause_text, cursor_samples * 1000 // rt.TTS_RATE,
                (cursor_samples + n_samples) * 1000 // rt.TTS_RATE, n_samples))
            cursor_samples += n_samples
        expected_assistant = "".join(
            c.text for c in rt.truncate_clauses(expected_clauses, end_ms))
        self.assertTrue(expected_assistant)
        self.assertTrue("".join(known_reply_chunks).startswith(expected_assistant))

        try:
            client.send(json.dumps({"type": "conversation.item.truncate", "item_id": item_id,
                                    "content_index": 0, "audio_end_ms": end_ms}))
            trunc_ev, during_trunc = recv_json_until(client, "conversation.item.truncated", timeout=WS_WAIT_S)
            for ev in during_trunc:
                self.assertNotEqual(ev.get("type"), "error", ev)
                if ev.get("type") == "response.audio.delta":
                    self.assertNotEqual(ev.get("response_id"), response_id,
                                        "audio delta during truncate after cancel")
            self.assertEqual(trunc_ev["item_id"], item_id)
            self.assertEqual(trunc_ev["content_index"], 0)
            self.assertEqual(trunc_ev["audio_end_ms"], end_ms)

            # Spoken-only history: run a second turn to completion and verify the unspoken tail is excluded.
            pcm2 = synth_pcm("Another short utterance", "af_heart", rate=16000)[:6400]
            client.send(json.dumps({"type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(pcm2).decode("ascii")}))
            client.send(json.dumps({"type": "input_audio_buffer.commit"}))
            recv_json_until(client, "input_audio_buffer.committed", timeout=WS_WAIT_S)
            client.send(json.dumps({"type": "response.create"}))
            recv_json_until(client, "response.done", timeout=WS_WAIT_S)
        finally:
            client.close()

        self.assertGreaterEqual(len(self.llm_for_realtime.turns), 2)
        second_messages = self.llm_for_realtime.turns[1]
        assistant_contents = [m.get("content") for m in second_messages if m.get("role") == "assistant"]
        self.assertEqual(assistant_contents, [expected_assistant],
                         f"assistant history missing or not exact spoken-only text: {assistant_contents!r}")
        self.assertNotIn("unplayed text", assistant_contents[0])

    def test_realtime_rt_prompt_tts_503_fails_live_and_soak(self) -> None:
        orig_proxy = _MockGatewayHandler._speech_proxy

        def proxy_503_for_rt_prompt(handler_self: Any, owner: Any) -> None:
            raw_body = handler_self._read_body()
            req = json.loads(raw_body.decode("utf-8"))
            if req.get("input") == RT_PROMPT_TEXT:
                handler_self._send_json(503, {"error": {"message": "injected rt_prompt TTS outage"}})
                return
            handler_self.rfile = io.BytesIO(raw_body)
            orig_proxy(handler_self, owner)

        _MockGatewayHandler._speech_proxy = proxy_503_for_rt_prompt
        try:
            summary = run_live(self.gw_base_url, token=TOKEN, soak_s=0.2)
        finally:
            _MockGatewayHandler._speech_proxy = orig_proxy

        rt_ws = summary["checks"]["realtime_ws"]
        self.assertFalse(rt_ws["pass"], rt_ws)
        self.assertFalse(rt_ws["ok"], rt_ws)
        self.assertEqual(rt_ws["status"], 503, rt_ws)
        self.assertEqual(rt_ws["stage"], "rt_prompt_tts", rt_ws)

        soak = summary["checks"]["soak"]
        self.assertFalse(soak["pass"], soak)
        self.assertFalse(soak["ok"], soak)
        self.assertIn("rt_pcm24", soak.get("error", ""), soak)

        self.assertFalse(summary["pass"])
        self.assertIn("realtime_ws", summary["failed_checks"])
        self.assertIn("soak", summary["failed_checks"])

    def test_ga_realtime_tts_rocks_wav_collector(self) -> None:
        client = self.track_ws(ws.ws_connect(
            ws_base(self.gw_base_url) + "/v1/realtime",
            protocols=("realtime", f"arcane-token.{TOKEN}"),
            headers={"Origin": TTS_ORIGIN}, timeout=5.0))
        try:
            recv_json_until(client, "session.created", timeout=WS_WAIT_S)
            client.send(json.dumps({
                "type": "session.update",
                "session": {
                    "type": "realtime",
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {"turn_detection": None},
                        "output": {
                            "voice": "af_bella",
                            "speed": 1.15,
                            "format": {"type": "audio/pcm", "rate": 24000},
                        },
                    },
                },
            }))
            updated, _ = recv_json_until(client, "session.updated", timeout=WS_WAIT_S)
            out_cfg = (updated["session"].get("audio") or {}).get("output") or {}
            self.assertEqual(out_cfg.get("voice"), "af_bella")
            self.assertAlmostEqual(float(out_cfg.get("speed", 0.0)), 1.15, places=2)

            client.send(json.dumps({
                "type": "response.create",
                "response": {
                    "conversation": "none",
                    "output_modalities": ["audio"],
                    "audio": {"output": {"voice": "af_bella", "speed": 1.15}},
                    "input": [{
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Read a greeting for tts rocks."}],
                    }],
                },
            }))
            done_ev, events = recv_json_until(client, "response.done", timeout=WS_WAIT_S)
        finally:
            client.close()

        types = [e.get("type") for e in events]
        self.assertIn("response.output_audio.delta", types)
        self.assertIn("response.output_audio.done", types)
        self.assertIn("response.output_audio_transcript.delta", types)
        self.assertIn("response.output_audio_transcript.done", types)
        self.assertEqual(done_ev["response"]["status"], "completed")
        output_items = done_ev["response"].get("output") or []
        self.assertTrue(output_items)
        self.assertEqual(output_items[0]["content"][0]["type"], "output_audio")

        pcm_chunks = [base64.b64decode(e["delta"]) for e in events if e.get("type") == "response.output_audio.delta"]
        pcm = b"".join(pcm_chunks)
        self.assertGreater(len(pcm), 100)
        self.assertEqual(len(pcm) % 2, 0)
        wav_bytes = make_wav(pcm, sample_rate=24000, channels=1)
        decoded_pcm, rate, channels = read_wav(wav_bytes)
        self.assertEqual((rate, channels, len(decoded_pcm)), (24000, 1, len(pcm)))
        self.assertTrue(any(decoded_pcm))
        self.assertTrue(any(
            r.get("voice") == "af_bella" and abs(float(r.get("speed", 0.0)) - 1.15) < 1e-6
            for r in self.voice_owner.speech_requests
        ), self.voice_owner.speech_requests)


# Static hygiene ----------------------------------------------------------------------------------------------

class StaticHygieneTests(unittest.TestCase):
    def test_stdlib_only_imports_and_zero_time_sleep(self) -> None:
        src_path = Path(__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        local_modules = {"ws_stdlib", "realtime_bridge", "residency"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertTrue(root in sys.stdlib_module_names or root in local_modules or root == "arcane",
                                    f"non-stdlib import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    root = node.module.split(".")[0]
                    self.assertTrue(root in sys.stdlib_module_names or root in local_modules or root == "arcane",
                                    f"non-stdlib from-import: {node.module}")
            elif isinstance(node, ast.Assert):
                self.fail(f"forbidden bare assert at line {node.lineno}")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "sleep":
                    self.fail(f"forbidden sleep call at line {node.lineno}")
        for mod in (ws, rt, res):
            mtree = ast.parse(Path(mod.__file__).resolve().read_text(encoding="utf-8"))
            for n in ast.walk(mtree):
                if isinstance(n, ast.Import):
                    for a in n.names:
                        self.assertIn(a.name.split(".")[0], sys.stdlib_module_names)
                elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                    self.assertIn(n.module.split(".")[0], sys.stdlib_module_names | local_modules)


# Live E2E checks (--live) -------------------------------------------------------------------------------------

def _sanitize_base_url(base_url: str) -> str:
    """Strip userinfo, query, and fragment from a base URL (keeps scheme, host, port, path)."""
    parts = urlsplit(base_url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _redact_text(text: str, token: str) -> str:
    return text.replace(token, "<redacted>") if token else text


def _redact_value(value: Any, token: str) -> Any:
    if isinstance(value, str):
        return _redact_text(value, token)
    if isinstance(value, dict):
        return {k: _redact_value(v, token) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(v, token) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(v, token) for v in value)
    return value


def _health_mem_metrics(h: dict[str, Any]) -> dict[str, Any]:
    """Capture flat RSS/VRAM/memory metrics plus studio mem_available_mib and models.<id>.vram_mib."""
    out = {k: v for k, v in h.items()
           if any(s in k.lower() for s in ("rss", "vram", "memory", "mem_used"))}
    if "mem_available_mib" in h:
        out["mem_available_mib"] = h["mem_available_mib"]
    models = h.get("models")
    if isinstance(models, dict):
        out["models"] = {mid: m["vram_mib"] for mid, m in models.items()
                         if isinstance(m, dict) and "vram_mib" in m}
    return out


class LiveHelperUnitTests(unittest.TestCase):
    def test_live_client_can_measure_its_resident_memory(self) -> None:
        self.assertGreater(_rss_kib(), 0)

    def test_sanitize_base_url_strips_userinfo_query_fragment(self) -> None:
        self.assertEqual(_sanitize_base_url("http://user:pw@127.0.0.1:8001/base/?token=secret#frag"),
                         "http://127.0.0.1:8001/base/")
        self.assertEqual(_sanitize_base_url("http://u:p@[::1]:9000?token=abc"),
                         "http://[::1]:9000")
        self.assertEqual(_sanitize_base_url("http://127.0.0.1:8001"),
                         "http://127.0.0.1:8001")

    def test_redact_value_removes_token_from_nested_fields(self) -> None:
        secret = "super-secret-token-xyz"
        payload = {"error": f"401 unauthorized Bearer {secret}",
                   "nested": [{"msg": f"ws://h/ws?token={secret}"}, 42], "ok": True}
        cleaned = _redact_value(payload, secret)
        self.assertNotIn(secret, json.dumps(cleaned))
        self.assertIn("<redacted>", cleaned["error"])
        self.assertEqual(cleaned["nested"][1], 42)
        self.assertEqual(_redact_value(payload, ""), payload)

    def test_health_mem_metrics_captures_studio_fields(self) -> None:
        health = {
            "status": "ready", "rss_mib": 512, "memory_used_mib": 700, "unrelated": "ignore",
            "mem_available_mib": 24000,
            "models": {
                "muse-gsq-iq3xxs": {"vram_mib": 14336, "state": "resident"},
                "qwen3-4b-q4km": {"vram_mib": 8192},
                "unloaded": {"state": "cold"},
            },
        }
        metrics = _health_mem_metrics(health)
        self.assertEqual(metrics["rss_mib"], 512)
        self.assertEqual(metrics["memory_used_mib"], 700)
        self.assertEqual(metrics["mem_available_mib"], 24000)
        self.assertEqual(metrics["models"], {"muse-gsq-iq3xxs": 14336, "qwen3-4b-q4km": 8192})
        self.assertNotIn("unrelated", metrics)

    def test_chunked_barge_in_decoding_counts_only_pcm_payload(self) -> None:
        empty_payload, complete = decode_http_chunked(b"0\r\n\r\n")
        self.assertEqual(empty_payload, b"")
        self.assertEqual(len(empty_payload), 0)
        self.assertTrue(complete)

        framed, complete = decode_http_chunked(b"5;ext=1\r\nhello\r\n0\r\n\r\n")
        self.assertEqual(framed, b"hello")
        self.assertTrue(complete)
        partial, complete = decode_http_chunked(b"2\r\nhe\r\n3\r\nll")
        self.assertEqual(partial, b"hell")
        self.assertFalse(complete)

        for body_chunk, expected_bytes, expected_complete, expected_ok in (
            (b"0\r\n\r\n", 0, True, False),
            (b"5\r\nhello\r\n0\r\n\r\n", 5, True, False),  # completed before abort: NOT a barge-in
            (b"40\r\n" + b"a" * 64 + b"\r\n", 64, False, True),  # PCM arrived, no 0-chunk: interrupted
        ):
            with self.subTest(body_chunk=body_chunk):
                lst = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                lst.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                lst.bind(("127.0.0.1", 0))
                lst.listen(1)
                port = lst.getsockname()[1]
                done = threading.Event()

                def serve_one() -> None:
                    try:
                        conn, _ = lst.accept()
                        with conn:
                            conn.settimeout(5.0)
                            req = b""
                            while b"\r\n\r\n" not in req:
                                piece = conn.recv(4096)
                                if not piece:
                                    break
                                req += piece
                            hdrs = (b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
                                    b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
                            conn.sendall(hdrs + body_chunk)
                            if not expected_complete:
                                done.wait(2.0)
                    except OSError:
                        pass
                    finally:
                        done.set()

                srv_thread = threading.Thread(target=serve_one)
                srv_thread.start()
                try:
                    res = _live_speech_stream(
                        f"http://127.0.0.1:{port}", "", {"input": "chunk test"},
                        abort_after_first=True)
                    self.assertEqual(res["pcm_bytes"], expected_bytes)
                    self.assertIs(res["complete"], expected_complete)
                    self.assertIs(res["ok"], expected_ok)
                    if expected_bytes == 0:
                        self.assertIsNone(res["ttfa_ms"])
                finally:
                    done.set()
                    srv_thread.join(timeout=5.0)
                    lst.close()
                self.assertFalse(srv_thread.is_alive(), "chunk test server thread leaked")


def _live_auth_headers(token: str, origin: str | None = None,
                       extra: dict[str, str] | None = None) -> dict[str, str]:
    hdrs: dict[str, str] = {}
    if origin:
        hdrs["Origin"] = origin
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    hdrs.update(extra or {})
    return hdrs


def _live_speech_stream(base_url: str, token: str, body: dict[str, Any],
                        abort_after_first: bool = False) -> dict[str, Any]:
    if abort_after_first:
        # Raw socket so barge-in issues a real SHUT_RDWR on the live HTTP connection.
        parts = urlsplit(base_url)
        raw_sock = socket.create_connection((parts.hostname, parts.port), timeout=HTTP_TIMEOUT_S)
        t0 = time.perf_counter()
        try:
            payload = json.dumps(body).encode("utf-8")
            hdrs = _live_auth_headers(token, TTS_ORIGIN, {"Content-Type": "application/json",
                                                          "Content-Length": str(len(payload)),
                                                          "Connection": "close"})
            lines = [f"POST /v1/audio/speech HTTP/1.1", f"Host: {parts.netloc}",
                     *(f"{k}: {v}" for k, v in hdrs.items()), "", ""]
            raw_sock.sendall("\r\n".join(lines).encode("latin-1") + payload)
            received = b""
            deadline = time.monotonic() + HTTP_TIMEOUT_S
            while b"\r\n\r\n" not in received and time.monotonic() < deadline:
                chunk = raw_sock.recv(16384)
                if not chunk:
                    break
                received += chunk
            head, _, rest = received.partition(b"\r\n\r\n")
            header_lines = head.decode("latin-1", "replace").split("\r\n")[1:]
            is_chunked = any(
                line.lower().startswith("transfer-encoding:") and "chunked" in line.lower()
                for line in header_lines
            )
            status_line = head.split(b"\r\n", 1)[0].decode("latin-1", "replace")
            status = int(status_line.split(" ")[1]) if len(status_line.split(" ")) > 1 else 0
            if is_chunked:
                pcm, complete = decode_http_chunked(rest)
                while len(pcm) < 32 and not complete and time.monotonic() < deadline:
                    chunk = raw_sock.recv(16384)
                    if not chunk:
                        break
                    rest += chunk
                    pcm, complete = decode_http_chunked(rest)
            else:
                pcm = rest
                complete = False
                while len(pcm) < 32 and time.monotonic() < deadline:
                    chunk = raw_sock.recv(16384)
                    if not chunk:
                        complete = True
                        break
                    pcm += chunk
            pcm_bytes = len(pcm)
            ttfa_ms = (time.perf_counter() - t0) * 1000.0 if pcm_bytes > 0 else None
            with contextlib.suppress(OSError):
                raw_sock.shutdown(socket.SHUT_RDWR)
            return {"ok": status == 200 and pcm_bytes > 0 and complete is False,
                    "status": status, "ttfa_ms": ttfa_ms,
                    "total_ms": (time.perf_counter() - t0) * 1000.0, "pcm_bytes": pcm_bytes,
                    "complete": complete, "aborted": True}
        finally:
            raw_sock.close()

    parts = urlsplit(base_url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=HTTP_TIMEOUT_S)
    try:
        t0 = time.perf_counter()
        conn.request("POST", "/v1/audio/speech", body=json.dumps(body).encode("utf-8"),
                     headers=_live_auth_headers(token, TTS_ORIGIN, {"Content-Type": "application/json"}))
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read(512)
            return {"ok": False, "status": resp.status, "error": err.decode("utf-8", "replace")}
        headers = {k.lower(): v for k, v in resp.getheaders()}
        t_headers = time.perf_counter()
        chunks: list[bytes] = []
        first_chunk_ms = None
        while True:
            piece = resp.read1(16384)
            if not piece:
                break
            if first_chunk_ms is None:
                first_chunk_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(piece)
        total_ms = (time.perf_counter() - t0) * 1000.0
        pcm = b"".join(chunks)
        return {
            "ok": True, "status": 200, "headers_ms": (t_headers - t0) * 1000.0,
            "ttfa_ms": first_chunk_ms, "total_ms": total_ms, "pcm_bytes": len(pcm),
            "pcm": pcm, "headers": headers, "chunks": len(chunks), "aborted": False,
            "even_aligned": len(pcm) % 2 == 0,
        }
    finally:
        conn.close()


def run_live(base_url: str, token: str = "", soak_s: float = 0.0,
             translate_model: str = "translator") -> dict[str, Any]:
    """Run the Phase-3B E2E bridge suite against a live universal_server.py + arcane-voice --serve."""
    base_url = _sanitize_base_url(base_url.rstrip("/"))
    t_suite = time.perf_counter()
    checks: dict[str, Any] = {}
    artifacts: dict[str, Any] = {}
    rt_prompt = RT_PROMPT_TEXT

    def record(name: str, fn: Callable[[], dict[str, Any]]) -> None:
        t0 = time.perf_counter()
        try:
            detail = fn()
            ok = bool(detail.get("ok", True))
            checks[name] = {"pass": ok, "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2), **detail}
        except Exception as exc:
            checks[name] = {"pass": False, "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "error": _redact_text(f"{type(exc).__name__}: {exc}", token)}

    # 1) /health -----------------------------------------------------------------------------------------------
    def check_health() -> dict[str, Any]:
        status, _, raw = http_request(base_url, "GET", "/health",
                                      headers=_live_auth_headers(token, SSN_ORIGIN), token=token)
        health = json.loads(raw)
        artifacts["health"] = health
        caps = health.get("capabilities")
        caps = caps if isinstance(caps, dict) else {}
        rt_flag = caps.get("realtime")
        stt_flag = caps.get("stt_stream_ws")
        stt_ok = stt_flag is True or stt_flag == "/v1/audio/transcriptions/stream"
        return {"ok": status == 200 and rt_flag is True and stt_ok,
                "status": status, "realtime": rt_flag, "stt_stream_ws": stt_flag}

    # 2) CORS / PNA + foreign reject ---------------------------------------------------------------------------
    def check_cors_pna() -> dict[str, Any]:
        preflights = {}
        all_ok = True
        for origin in ALLOWED_ORIGINS:
            status, hdrs, _ = http_request(base_url, "OPTIONS", "/v1/audio/speech", headers={
                "Origin": origin, "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
                "Access-Control-Request-Private-Network": "true",
            }, token=token)
            acao = hdrs.get("access-control-allow-origin")
            acapn = hdrs.get("access-control-allow-private-network")
            vary = hdrs.get("vary", "")
            ok = (status == 204 and acao == origin and (acapn or "").lower() == "true"
                  and "origin" in vary.lower())
            all_ok = all_ok and ok
            preflights[origin] = {"status": status, "acao": acao, "acapn": acapn, "vary": vary, "ok": ok}
        f_status, f_hdrs, _ = http_request(base_url, "OPTIONS", "/v1/chat/completions", headers={
            "Origin": EVIL_ORIGIN, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Private-Network": "true",
        }, token=token)
        f_acao = f_hdrs.get("access-control-allow-origin")
        foreign_http_ok = f_status in (204, 403) and f_acao not in (EVIL_ORIGIN, "*")
        all_ok = all_ok and foreign_http_ok

        ws_rejects = {}
        wsb = ws_base(base_url)
        for path in ("/v1/audio/transcriptions/stream", "/v1/realtime"):
            try:
                ws_protos = ("realtime", f"arcane-token.{token}") if token else ("realtime",)
                c = ws.ws_connect(wsb + path, protocols=ws_protos,
                                  headers=_live_auth_headers(token, EVIL_ORIGIN), timeout=5.0)
                c.close(timeout=0.5)
                ws_rejects[path] = {"rejected": False, "status": 101}
                all_ok = False
            except ws.HandshakeError as exc:
                rejected = exc.status in (403, 401)
                ws_rejects[path] = {"rejected": rejected, "status": exc.status}
                all_ok = all_ok and rejected
            except Exception as exc:
                ws_rejects[path] = {"rejected": False, "error": str(exc)}
                all_ok = False
        return {"ok": all_ok, "preflights": preflights, "foreign_http_acao": f_acao,
                "foreign_http_ok": foreign_http_ok, "ws_foreign_rejects": ws_rejects}

    # 3) /v1/audio/voices --------------------------------------------------------------------------------------
    def check_voices() -> dict[str, Any]:
        status, _, raw = http_request(base_url, "GET", "/v1/audio/voices",
                                      headers=_live_auth_headers(token, TTS_ORIGIN), token=token)
        doc = json.loads(raw)
        voices = doc.get("voices")
        keys_ok = all(k in doc for k in ("backend", "model", "default_voice", "aliases", "voices"))
        items_ok = isinstance(voices, list) and bool(voices) and all(
            isinstance(v, dict) and all(k in v for k in ("id", "name", "language")) for v in (voices or []))
        ids = [v.get("id") for v in voices] if isinstance(voices, list) else []
        wanted_ok = all(v in ids for v in ("af_heart", "af_bella", "am_adam"))
        return {"ok": status == 200 and keys_ok and items_ok and wanted_ok, "status": status,
                "voice_count": len(ids), "default_voice": doc.get("default_voice"),
                "has_target_voices": wanted_ok}

    # 4) /v1/audio/speech + voices + WAV->STT WER ---------------------------------------------------------------
    def check_tts() -> dict[str, Any]:
        wav_resp = _live_speech_stream(base_url, token, {
            "input": "Hello world. This is the Arcane voice bridge test.",
            "voice": "af_heart", "response_format": "wav", "stream": False})
        wav_info: dict[str, Any] = {"ok": wav_resp.get("ok", False), "status": wav_resp.get("status")}
        pcm24 = b""
        if wav_resp.get("ok"):
            raw_wav = wav_resp["pcm"]  # buffered response body bytes
            # _live_speech_stream stores body in "pcm" regardless of format; decode WAV properly.
            pcm24, rate, channels = read_wav(raw_wav)
            exposed = (wav_resp["headers"].get("access-control-expose-headers") or "").lower()
            wav_info.update({
                "wav_sample_rate": rate, "wav_channels": channels, "pcm_bytes": len(pcm24),
                "total_ms": round(wav_resp["total_ms"], 2),
                "expose_has_audio_headers": all(h.lower() in exposed for h in AUDIO_FORMAT_HEADERS),
            })
            artifacts["tts_pcm24"] = pcm24
            # WAV -> STT round-trip WER via POST /v1/audio/transcriptions (multipart/form-data).
            t_stt = time.perf_counter()
            multipart_body, ctype = build_multipart_wav(raw_wav)
            t_status, _, t_raw = http_request(
                base_url, "POST", "/v1/audio/transcriptions", body=multipart_body,
                headers=_live_auth_headers(token, TTS_ORIGIN, {"Content-Type": ctype}), token=token)
            stt_ms = (time.perf_counter() - t_stt) * 1000.0
            stt_doc = json.loads(t_raw) if t_status == 200 else {}
            hypothesis = stt_doc.get("text", "") if isinstance(stt_doc, dict) else ""
            ref_words = "hello world this is the arcane voice bridge test"
            round_wer = wer(ref_words, hypothesis)
            wav_info["stt_roundtrip"] = {
                "status": t_status, "stt_ms": round(stt_ms, 2), "reference": ref_words,
                "hypothesis": hypothesis, "wer": round(round_wer, 4),
            }
            wav_info["ok"] = (wav_info["ok"] and rate == 24000 and channels == 1 and len(pcm24) > 100
                              and t_status == 200 and bool(hypothesis.strip()) and round_wer <= 0.5)

        pcm_stream = _live_speech_stream(base_url, token, {
            "input": "Streaming PCM on tts rocks has multiple sentences. Here is the second one.",
            "voice": "af_heart", "response_format": "pcm", "stream": True})
        hdrs = pcm_stream.get("headers", {})
        exposed = (hdrs.get("access-control-expose-headers") or "").lower()
        sr_hdr = hdrs.get("x-arcane-audio-sample-rate")
        ch_hdr = hdrs.get("x-arcane-audio-channels")
        fmt_hdr = hdrs.get("x-arcane-audio-sample-format")
        te_hdr = hdrs.get("transfer-encoding")
        pcm_info = {
            "status": pcm_stream.get("status"),
            "ttfa_ms": round(pcm_stream["ttfa_ms"], 2) if pcm_stream.get("ttfa_ms") is not None else None,
            "total_ms": round(pcm_stream.get("total_ms", 0.0), 2),
            "pcm_bytes": pcm_stream.get("pcm_bytes", 0),
            "sample_rate_hdr": sr_hdr,
            "channels_hdr": ch_hdr,
            "format_hdr": fmt_hdr,
            "transfer_encoding": te_hdr,
            "expose_ok": all(h.lower() in exposed for h in AUDIO_FORMAT_HEADERS),
        }
        pcm_ok = bool(pcm_stream.get("ok") and pcm_info["ttfa_ms"] is not None
                      and pcm_info["pcm_bytes"] > 100 and pcm_stream.get("even_aligned")
                      and pcm_info["expose_ok"]
                      and isinstance(te_hdr, str) and "chunked" in te_hdr.lower()
                      and isinstance(sr_hdr, str) and sr_hdr.strip() == "24000"
                      and isinstance(ch_hdr, str) and ch_hdr.strip() == "1"
                      and isinstance(fmt_hdr, str) and fmt_hdr.lower() == "s16le")

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = {v: pool.submit(_live_speech_stream, base_url, token,
                                   {"input": f"Testing voice {v} on tts rocks.",
                                    "voice": v, "response_format": "pcm", "stream": True})
                    for v in ("af_heart", "af_bella", "am_adam")}
            mv_results = {v: f.result(timeout=HTTP_TIMEOUT_S) for v, f in futs.items()}
        mv_summary = {v: {"status": r.get("status"), "pcm_bytes": r.get("pcm_bytes", 0),
                          "total_ms": round(r.get("total_ms", 0.0), 2)}
                      for v, r in mv_results.items()}
        mv_ok = all(r.get("ok") and r.get("pcm_bytes", 0) > 100 and r.get("even_aligned")
                    for r in mv_results.values())

        # TTS barge-in SHUT_RDWR releases slot (subsequent request still 200).
        barg = _live_speech_stream(base_url, token, {
            "input": "Barge in test sentence for streaming. " * 30,
            "voice": "af_heart", "response_format": "pcm", "stream": True}, abort_after_first=True)
        follow = _live_speech_stream(base_url, token, {
            "input": "Follow up after barge in.", "voice": "am_adam",
            "response_format": "pcm", "stream": True})
        barg_ok = bool(barg.get("ok") and barg.get("complete") is False and barg.get("pcm_bytes", 0) > 0
                       and follow.get("ok") and follow.get("pcm_bytes", 0) > 100)

        return {"ok": bool(wav_info.get("ok")) and pcm_ok and mv_ok and barg_ok,
                "wav": wav_info, "pcm_stream": pcm_info, "multi_voice": mv_summary,
                "barge_in_complete": barg.get("complete"),
                "barge_in_slot_released": barg_ok}

    # 5) /v1/translate/live ------------------------------------------------------------------------------------
    def check_translate_live() -> dict[str, Any]:
        payload = {
            "source_text": "Good morning everyone, thank you for joining our live stream today.",
            "target_langs": TARGET_LANGS_8,
            "prev_lines": ["Welcome back to the live show."],
            "context": 1,
            "stream": True,
            "max_tokens": 96,
        }
        if translate_model:
            payload["model"] = translate_model
        body = json.dumps(payload).encode("utf-8")
        parts = urlsplit(base_url)
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=60.0)
        ttft_ms = None
        buf = b""
        events: list[dict[str, Any]] = []
        saw_done = False
        t0 = time.perf_counter()
        try:
            conn.request("POST", "/v1/translate/live", body=body, headers=_live_auth_headers(
                token, CAPTION_ORIGIN, {"Content-Type": "application/json"}))
            resp = conn.getresponse()
            if resp.status != 200:
                raw_err = resp.read(512)
                return {"ok": False, "status": resp.status, "error": raw_err.decode("utf-8", "replace")}
            ctype = resp.getheader("Content-Type") or ""
            while True:
                piece = resp.read1(4096)
                if not piece:
                    break
                buf += piece
                while b"\n\n" in buf.replace(b"\r\n", b"\n"):
                    norm = buf.replace(b"\r\n", b"\n")
                    block, buf = norm.split(b"\n\n", 1)
                    text = block.decode("utf-8", "replace")
                    for line in text.split("\n"):
                        if line.startswith("data:"):
                            payload_s = line[5:].strip()
                            if payload_s == "[DONE]":
                                saw_done = True
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                                continue
                            with contextlib.suppress(ValueError):
                                ev = json.loads(payload_s)
                                if isinstance(ev, dict):
                                    events.append(ev)
                                    if ttft_ms is None and (ev.get("delta") or ev.get("done")):
                                        ttft_ms = (time.perf_counter() - t0) * 1000.0
            total_ms = (time.perf_counter() - t0) * 1000.0
            if buf.strip():
                evs, sd, _ = parse_sse(buf)
                events.extend(evs)
                saw_done = saw_done or sd
        finally:
            conn.close()

        assembled = {lang: "" for lang in TARGET_LANGS_8}
        done_langs = set()
        for ev in events:
            lang = ev.get("lang")
            if lang in assembled:
                assembled[lang] += ev.get("delta") or ""
                if ev.get("done"):
                    done_langs.add(lang)
        non_empty = sum(1 for v in assembled.values() if v.strip())
        distinct = len({v.strip() for v in assembled.values() if v.strip()})

        # Non-streaming mode + fork_kv parity check if available.
        ns_body = json.dumps({**payload, "stream": False}).encode("utf-8")
        ns_status, ns_hdrs, ns_raw = http_request(
            base_url, "POST", "/v1/translate/live", body=ns_body,
            headers=_live_auth_headers(token, CAPTION_ORIGIN, {"Content-Type": "application/json"}),
            token=token, timeout=60.0)
        mode = None
        parity = None
        expected_langs = set(TARGET_LANGS_8)
        if ns_status == 200:
            ns_doc = json.loads(ns_raw)
            if not isinstance(ns_doc, dict):
                return {"ok": False, "status": resp.status, "error": "non-object translate JSON response"}
            mode = ns_doc.get("mode") or ns_hdrs.get("x-arcane-translate-mode")
            ns_trans = ns_doc.get("translations") or {}
            ns_texts: dict[str, str] = {}
            if isinstance(ns_trans, dict):
                for lang, entry in ns_trans.items():
                    if isinstance(lang, str) and isinstance(entry, dict):
                        ns_texts[lang] = str(entry.get("text") or "")
            returned_langs = set(ns_texts)
            exact_matches = sum(1 for l in expected_langs
                                if l in ns_texts and ns_texts[l]
                                and ns_texts[l] == assembled[l])
            parity = {
                "same_langs": returned_langs == expected_langs,
                "all_non_empty": returned_langs == expected_langs
                and all(bool(ns_texts[l].strip()) for l in expected_langs),
                "exact_text_match_count": exact_matches,
            }
        fork_kv_available = mode == "fork_kv"
        parity_ok = (parity is not None and parity["same_langs"] and parity["all_non_empty"]
                     and parity["exact_text_match_count"] == len(expected_langs))
        ok = (resp.status == 200 and "text/event-stream" in ctype and non_empty == len(expected_langs)
              and (saw_done or done_langs == expected_langs) and ttft_ms is not None
              and ns_status == 200 and parity_ok)
        return {"ok": ok, "status": resp.status, "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                "total_ms": round(total_ms, 2), "distinct_outputs": distinct,
                "non_empty_langs": non_empty, "saw_done": saw_done, "done_langs": len(done_langs),
                "mode": mode, "fork_kv_available": fork_kv_available,
                "fork_kv_parity": parity if (fork_kv_available or parity is not None) else "unavailable",
                "translations_sample": {k: v[:80] for k, v in assembled.items() if v}}

    # 6) WS /v1/audio/transcriptions/stream --------------------------------------------------------------------
    def check_stt_stream_ws() -> dict[str, Any]:
        wsb = ws_base(base_url)
        c = ws.ws_connect(
            wsb + "/v1/audio/transcriptions/stream",
            protocols=("realtime", f"arcane-token.{token}") if token else ("realtime",),
            headers=_live_auth_headers(token, CAPTION_ORIGIN), timeout=10.0)
        try:
            initial_event = json.loads(c.recv(10.0))
            events: list[dict[str, Any]] = [initial_event]
            ready_ok = isinstance(initial_event, dict) and initial_event.get("type") == "ready"
            if not ready_ok:
                return {"ok": False, "stage": "ready", "ready_ok": False,
                        "initial_event": initial_event, "events_seen": 1}

            c.send(json.dumps({"type": "config", "vad": "silero", "sample_rate": 16000,
                               "encoding": "pcm_s16le"}))
            # Synthesized speech PCM -> 16 kHz mono, streamed in <=64 KiB (100 ms = 3200 B) chunks.
            speech_src = artifacts.get("tts_pcm24")
            if speech_src:
                speech16 = resample_s16le(speech_src, 24000, 16000)
            else:
                speech16 = synth_pcm("Hello from the streaming speech test.", "af_heart", rate=16000)
            t_start = time.perf_counter()
            last_speech_t = t_start
            frames = [speech16[i:i + 3200] for i in range(0, len(speech16), 3200)]
            for f in frames:
                if len(f) % 2:
                    f = f + b"\x00"
                last_speech_t = time.perf_counter()
                c.send(f)
            t_last_speech = last_speech_t
            for _ in range(8):  # silence tail for VAD speech_end
                c.send(b"\x00" * 3200)

            vad_start_ms = first_partial_ms = final_after_end_ms = None
            speech_start_seen = False
            partial_seen = False
            stable_count = 0
            final_seen = False
            final_text = ""
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and not final_seen:
                ev = json.loads(c.recv(max(0.1, deadline - time.monotonic())))
                now = (time.perf_counter() - t_start) * 1000.0
                kind = ev.get("type")
                events.append(ev)
                if kind == "vad":
                    # voice_server.hpp emits {"type":"vad","state":"speech_start"} for VAD onset.
                    if ev.get("state") == "speech_start":
                        speech_start_seen = True
                        if vad_start_ms is None:
                            vad_start_ms = now
                elif kind == "partial":
                    partial_seen = True
                    if first_partial_ms is None:
                        first_partial_ms = now
                elif kind == "stable":
                    stable_count += 1
                elif kind == "final":
                    final_seen = True
                    final_text = str(ev.get("text") or "")
                    final_after_end_ms = (time.perf_counter() - t_last_speech) * 1000.0
                elif kind == "error":
                    return {"ok": False, "error": ev, "events_seen": len(events)}

            partial_or_stable_seen = partial_seen or stable_count > 0
            # Ordered reset / reset_ack round-trip.
            t_r0 = time.perf_counter()
            for seq in (501, 502):
                c.send(json.dumps({"type": "reset", "seq": seq}))
            ack_seqs = []
            rdead = time.monotonic() + 10.0
            while len(ack_seqs) < 2 and time.monotonic() < rdead:
                ev = json.loads(c.recv(max(0.1, rdead - time.monotonic())))
                if ev.get("type") == "reset_ack":
                    ack_seqs.append(ev.get("seq"))
            reset_rtt_ms = (time.perf_counter() - t_r0) * 1000.0

            ok = (ready_ok and speech_start_seen and partial_or_stable_seen and final_seen
                  and bool(final_text.strip()) and ack_seqs == [501, 502])
            return {"ok": ok, "ready_ok": ready_ok, "speech_start_seen": speech_start_seen,
                    "vad_seen": speech_start_seen, "partial_seen": partial_seen,
                    "partial_or_stable_seen": partial_or_stable_seen, "stable_events": stable_count,
                    "final_seen": final_seen, "final_text": final_text,
                    "vad_start_latency_ms": round(vad_start_ms, 2) if vad_start_ms is not None else None,
                    "first_partial_latency_ms": round(first_partial_ms, 2) if first_partial_ms is not None else None,
                    "final_after_speech_end_ms": round(final_after_end_ms, 2) if final_after_end_ms is not None else None,
                    "reset_ack_seqs": ack_seqs, "reset_rtt_ms": round(reset_rtt_ms, 2)}
        finally:
            c.close(timeout=1.0)

    # 7) WS /v1/realtime ---------------------------------------------------------------------------------------
    def check_realtime_ws() -> dict[str, Any]:
        wsb = ws_base(base_url)
        protos = ("realtime", f"arcane-token.{token}") if token else ("realtime",)
        c = ws.ws_connect(wsb + "/v1/realtime", protocols=protos,
                          headers=_live_auth_headers(token, SSN_ORIGIN), timeout=10.0)
        try:
            _, _ = recv_json_until(c, "session.created", timeout=15.0, reject_error=False)
            c.send(json.dumps({"type": "session.update",
                               "session": {"turn_detection": None, "voice": "af_heart",
                                           "input_audio_sample_rate": 16000}}))
            updated, _ = recv_json_until(c, "session.updated", timeout=10.0, reject_error=False)
            if (updated.get("session") or {}).get("input_audio_sample_rate") != 16000:
                return {"ok": False, "stage": "session.update",
                        "error": "input_audio_sample_rate=16000 was not applied"}

            # Multi-sentence speech prompt -> longer multi-clause answer so cancel arrives mid-response.
            # Always synthesize rt_prompt itself (never reuse the short check_tts greeting) and cache it separately.
            s = _live_speech_stream(base_url, token, {
                "input": rt_prompt, "voice": "af_heart",
                "response_format": "pcm", "stream": True})
            speech24 = (s.get("pcm") or b"") if s.get("ok") and s.get("status") == 200 else b""
            if not speech24:
                return {"ok": False, "stage": "rt_prompt_tts", "status": s.get("status"),
                        "pcm_bytes": s.get("pcm_bytes", 0),
                        "error": s.get("error") or "rt_prompt TTS failed or produced empty PCM"}
            artifacts["rt_pcm24"] = speech24
            pcm16 = resample_s16le(speech24, 24000, 16000)
            # Pad a brief silence tail so STT endpoint/commit has clean audio.
            pcm16 += b"\x00\x00" * 1600 * 2
            for pos in range(0, len(pcm16), 16384):
                c.send(json.dumps({"type": "input_audio_buffer.append",
                                   "audio": base64.b64encode(pcm16[pos:pos + 16384]).decode("ascii")}))
            t_commit = time.perf_counter()
            c.send(json.dumps({"type": "input_audio_buffer.commit"}))
            c.send(json.dumps({"type": "response.create"}))

            transcript = ""
            transcript_ms = None
            first_delta_ms = None
            item_id = None
            response_id = None
            delivered_bytes = 0
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline and first_delta_ms is None:
                ev = json.loads(c.recv(max(0.1, deadline - time.monotonic())))
                now_ms = (time.perf_counter() - t_commit) * 1000.0
                kind = ev.get("type")
                if kind == "conversation.item.input_audio_transcription.completed":
                    transcript = str(ev.get("transcript") or "")
                    transcript_ms = now_ms
                elif kind == "response.audio.delta":
                    first_delta_ms = now_ms
                    item_id = ev.get("item_id")
                    response_id = ev.get("response_id")
                    delivered_bytes += len(base64.b64decode(ev["delta"]))
                    break
                elif kind == "error":
                    return {"ok": False, "stage": "pre_first_delta", "error": ev,
                            "transcript": transcript, "transcript_ms": transcript_ms}
            if first_delta_ms is None:
                return {"ok": False, "error": "timed out waiting for response.audio.delta",
                        "transcript": transcript, "transcript_ms": transcript_ms}

            # Real barge-in stop latency: t_cancel -> response.done(cancelled).
            t_cancel = time.perf_counter()
            c.send(json.dumps({"type": "response.cancel", "response_id": response_id}))
            cancel_done_ms = None
            done_status = None
            post_cancel_audio_for_turn = 0
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and done_status is None:
                ev = json.loads(c.recv(max(0.1, deadline - time.monotonic())))
                if ev.get("type") == "response.done":
                    r = ev.get("response") or {}
                    if response_id is not None and r.get("id") != response_id:
                        continue
                    done_status = r.get("status")
                    # Only a cancelled response.done measures cancelled barge-in latency.
                    if done_status == "cancelled":
                        cancel_done_ms = (time.perf_counter() - t_cancel) * 1000.0
                elif ev.get("type") == "error":
                    return {"ok": False, "stage": "cancel", "error": ev, "transcript": transcript}

            truncate_ok = False
            if item_id is not None:
                delivered_ms = int((delivered_bytes // 2) * 1000 // 24000)
                c.send(json.dumps({"type": "conversation.item.truncate", "item_id": item_id,
                                   "content_index": 0, "audio_end_ms": max(0, delivered_ms)}))
                t_end = time.monotonic() + 5.0
                while time.monotonic() < t_end:
                    try:
                        ev = json.loads(c.recv(max(0.1, t_end - time.monotonic())))
                    except (TimeoutError, ws.WsClosed):
                        break
                    if ev.get("type") == "response.audio.delta" and ev.get("response_id") == response_id:
                        post_cancel_audio_for_turn += 1
                    if ev.get("type") == "conversation.item.truncated" and ev.get("item_id") == item_id:
                        truncate_ok = ev.get("audio_end_ms") == max(0, delivered_ms)
                        break

            functional_ok = (done_status == "cancelled" and cancel_done_ms is not None
                             and truncate_ok and post_cancel_audio_for_turn == 0)
            return {
                "ok": functional_ok,
                "commit_to_first_audio_delta_ms": round(first_delta_ms, 2),
                "turn_latency_target_ms": 450,
                "turn_latency_target_met": first_delta_ms <= 450.0,
                "t_cancel_to_response_done_cancelled_ms": round(cancel_done_ms, 2) if cancel_done_ms is not None else None,
                "barge_in_target_ms": 60,
                "barge_in_target_met": (done_status == "cancelled"
                                        and cancel_done_ms is not None and cancel_done_ms <= 60.0),
                "transcription_completed_ms": round(transcript_ms, 2) if transcript_ms is not None else None,
                "transcript": transcript, "done_status": done_status,
                "spoken_only_truncate": truncate_ok,
                "post_cancel_audio_deltas": post_cancel_audio_for_turn,
            }
        finally:
            c.close(timeout=1.0)

    # 7b) GA /v1/realtime WAV collector (tts.rocks contract, #759) ---------------------------------------------
    def check_ga_realtime_wav_collector() -> dict[str, Any]:
        wsb = ws_base(base_url)
        protos = ("realtime", f"arcane-token.{token}") if token else ("realtime",)
        c = ws.ws_connect(wsb + "/v1/realtime", protocols=protos,
                          headers=_live_auth_headers(token, TTS_ORIGIN), timeout=10.0)
        try:
            recv_json_until(c, "session.created", timeout=15.0, reject_error=False)
            c.send(json.dumps({
                "type": "session.update",
                "session": {
                    "type": "realtime",
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {"turn_detection": None},
                        "output": {
                            "voice": "af_bella",
                            "speed": 1.15,
                            "format": {"type": "audio/pcm", "rate": 24000},
                        },
                    },
                },
            }))
            updated, _ = recv_json_until(c, "session.updated", timeout=10.0, reject_error=False)
            out_cfg = ((updated.get("session") or {}).get("audio") or {}).get("output") or {}
            if out_cfg.get("voice") != "af_bella" or abs(float(out_cfg.get("speed", 0.0)) - 1.15) > 1e-3:
                return {"ok": False, "stage": "session.update", "output_cfg": out_cfg}

            t_req = time.perf_counter()
            c.send(json.dumps({
                "type": "response.create",
                "response": {
                    "conversation": "none",
                    "output_modalities": ["audio"],
                    "audio": {"output": {"voice": "af_bella", "speed": 1.15}},
                    "max_output_tokens": 64,
                    "input": [{
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Say a short greeting for tts rocks."}],
                    }],
                },
            }))
            pcm_parts: list[bytes] = []
            transcript_parts: list[str] = []
            first_audio_ms = None
            saw_audio_done = False
            saw_transcript_done = False
            done_resp: dict[str, Any] | None = None
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline and done_resp is None:
                ev = json.loads(c.recv(max(0.1, deadline - time.monotonic())))
                kind = ev.get("type")
                if kind == "response.output_audio.delta":
                    if first_audio_ms is None:
                        first_audio_ms = (time.perf_counter() - t_req) * 1000.0
                    pcm_parts.append(base64.b64decode(ev["delta"]))
                elif kind == "response.output_audio_transcript.delta":
                    transcript_parts.append(str(ev.get("delta") or ""))
                elif kind == "response.output_audio.done":
                    saw_audio_done = True
                elif kind == "response.output_audio_transcript.done":
                    saw_transcript_done = True
                elif kind == "response.done":
                    done_resp = ev.get("response") or {}
                elif kind == "error":
                    return {"ok": False, "stage": "response.create", "error": ev}
            total_ms = (time.perf_counter() - t_req) * 1000.0
            pcm = b"".join(pcm_parts)
            wav_ok = False
            wav_bytes = b""
            if len(pcm) > 100 and len(pcm) % 2 == 0 and any(pcm):
                wav_bytes = make_wav(pcm, sample_rate=24000, channels=1)
                dec_pcm, rate, ch = read_wav(wav_bytes)
                wav_ok = (rate == 24000 and ch == 1 and len(dec_pcm) == len(pcm))
            output_items = (done_resp or {}).get("output") or []
            content_type = (output_items[0].get("content") or [{}])[0].get("type") if output_items else None
            ok = bool(
                done_resp is not None
                and done_resp.get("status") == "completed"
                and content_type == "output_audio"
                and saw_audio_done
                and saw_transcript_done
                and wav_ok
            )
            return {
                "ok": ok,
                "first_output_audio_ms": round(first_audio_ms, 2) if first_audio_ms is not None else None,
                "total_ms": round(total_ms, 2),
                "pcm_bytes": len(pcm),
                "wav_bytes": len(wav_bytes),
                "audio_duration_ms": round(len(pcm) / 48.0, 2),
                "saw_output_audio_done": saw_audio_done,
                "saw_output_audio_transcript_done": saw_transcript_done,
                "content_type": content_type,
                "transcript": "".join(transcript_parts),
            }
        finally:
            c.close(timeout=1.0)

    # 8) Optional soak -----------------------------------------------------------------------------------------
    def check_soak() -> dict[str, Any]:
        if soak_s <= 0:
            return {"ok": True, "skipped": True, "soak_s": soak_s}
        if not artifacts.get("rt_pcm24"):
            return {"ok": False, "skipped": False, "soak_s": soak_s,
                    "error": "rt_pcm24 missing or empty: rt_prompt TTS synthesis did not succeed"}
        rss_before = _rss_kib()
        health_before = artifacts.get("health") or {}
        deadline = time.monotonic() + soak_s
        errors: list[str] = []
        counts = {"tts": 0, "chat": 0, "realtime_barge_in": 0, "frames": 0}
        lock = threading.Lock()

        def worker_tts() -> None:
            while time.monotonic() < deadline:
                v = ("af_heart", "af_bella", "am_adam")[int(time.monotonic() * 1000) % 3]
                r = _live_speech_stream(base_url, token, {
                    "input": "Soak synthesis line.", "voice": v, "response_format": "pcm", "stream": True})
                if not r.get("ok") or not r.get("pcm_bytes") or not r.get("even_aligned"):
                    raise AssertionError(f"TTS soak error/dropped bytes: {r.get('status')} {r.get('pcm_bytes')}")
                with lock:
                    counts["tts"] += 1
                    counts["frames"] += r.get("chunks", 1)

        def worker_chat() -> None:
            body = json.dumps({"messages": [{"role": "user", "content": "Reply with one short sentence."}],
                               "stream": True, "max_tokens": 64,
                               "chat_template_kwargs": {"enable_thinking": False}}).encode("utf-8")
            while time.monotonic() < deadline:
                st, _, raw = http_request(base_url, "POST", "/v1/chat/completions", body=body, headers=_live_auth_headers(
                    token, SSN_ORIGIN, {"Content-Type": "application/json"}), token=token, timeout=60.0)
                evs, sd, _ = parse_sse(raw)
                text = "".join(e["choices"][0].get("delta", {}).get("content") or "" for e in evs
                               if e.get("choices"))
                if st != 200 or not sd or not text.strip():
                    raise AssertionError(f"chat soak failed: status={st} done={sd} text_len={len(text)}")
                with lock:
                    counts["chat"] += 1

        def worker_realtime() -> None:
            wsb = ws_base(base_url)
            protos = ("realtime", f"arcane-token.{token}") if token else ("realtime",)
            rt_pcm24 = artifacts.get("rt_pcm24")
            if not rt_pcm24:
                raise AssertionError("rt_pcm24 missing or empty for realtime soak")
            pcm16 = resample_s16le(rt_pcm24, 24000, 16000)
            while time.monotonic() < deadline:
                c = ws.ws_connect(wsb + "/v1/realtime", protocols=protos,
                                  headers=_live_auth_headers(token, SSN_ORIGIN), timeout=10.0)
                try:
                    recv_json_until(c, "session.created", timeout=15.0, reject_error=False)
                    c.send(json.dumps({"type": "session.update",
                                       "session": {"turn_detection": None, "voice": "af_heart",
                                                   "input_audio_sample_rate": 16000}}))
                    recv_json_until(c, "session.updated", timeout=10.0, reject_error=False)
                    # Stream the full rt_pcm24 clip (no 16000-byte / 0.5 s truncation).
                    for pos in range(0, len(pcm16), 16384):
                        c.send(json.dumps({
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(pcm16[pos:pos + 16384]).decode("ascii"),
                        }))
                    c.send(json.dumps({"type": "input_audio_buffer.commit"}))
                    c.send(json.dumps({"type": "response.create"}))
                    deadline_turn = time.monotonic() + 30.0
                    got_delta = False
                    response_id = None
                    while time.monotonic() < deadline_turn and not got_delta:
                        ev = json.loads(c.recv(max(0.1, deadline_turn - time.monotonic())))
                        if ev.get("type") == "response.audio.delta":
                            response_id = ev.get("response_id")
                            got_delta = True
                        elif ev.get("type") == "error":
                            raise AssertionError(f"realtime soak error event: {ev}")
                    if not got_delta or not response_id:
                        raise AssertionError("realtime soak timed out waiting for audio delta/response_id")
                    t_cancel = time.perf_counter()
                    c.send(json.dumps({"type": "response.cancel", "response_id": response_id}))
                    done_deadline = time.monotonic() + 10.0
                    cancelled_done = False
                    while time.monotonic() < done_deadline and not cancelled_done:
                        ev = json.loads(c.recv(max(0.1, done_deadline - time.monotonic())))
                        if ev.get("type") == "error":
                            raise AssertionError(f"realtime soak cancel error event: {ev}")
                        if ev.get("type") != "response.done":
                            continue
                        r = ev.get("response") or {}
                        if r.get("id") != response_id:
                            continue
                        if r.get("status") != "cancelled":
                            raise AssertionError(f"realtime soak cancel returned status={r.get('status')}")
                        cancelled_done = True
                    if not cancelled_done:
                        raise AssertionError("realtime soak timed out waiting for matching cancelled response.done")
                    stop_ms = (time.perf_counter() - t_cancel) * 1000.0
                    if stop_ms > 5000.0:
                        raise AssertionError(f"barge-in stop too slow in soak: {stop_ms:.1f} ms")
                    with lock:
                        counts["realtime_barge_in"] += 1
                finally:
                    c.close(timeout=1.0)

        threads = []
        for target in (worker_tts, worker_tts, worker_chat, worker_chat, worker_realtime, worker_realtime):
            t = threading.Thread(target=lambda fn=target: _soak_catch(fn, errors, lock), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=soak_s + 70.0)
        alive = [t.name for t in threads if t.is_alive()]
        rss_after = _rss_kib()
        health_after_status, _, hraw = http_request(base_url, "GET", "/health",
                                                    headers=_live_auth_headers(token, None), token=token)
        health_after = json.loads(hraw) if health_after_status == 200 else {}

        mem_metrics = _health_mem_metrics

        active_workloads_ok = all(counts[k] > 0 for k in ("tts", "chat", "realtime_barge_in"))
        return {
            "ok": (not errors and not alive and active_workloads_ok
                   and health_after_status == 200 and soak_s > 0),
            "skipped": False, "soak_s": soak_s, "counts": counts, "errors": errors[:10],
            "unfinished_workers": alive, "active_workloads_ok": active_workloads_ok,
            "health_after_status": health_after_status,
            "client_rss_kib_start": rss_before, "client_rss_kib_end": rss_after,
            "client_rss_delta_kib": rss_after - rss_before,
            "health_mem_start": mem_metrics(health_before),
            "health_mem_end": mem_metrics(health_after),
        }

    record("health", check_health)
    record("cors_pna", check_cors_pna)
    record("voices", check_voices)
    record("tts_speech_and_stt_roundtrip", check_tts)
    record("translate_live_8lang", check_translate_live)
    record("stt_stream_ws", check_stt_stream_ws)
    record("realtime_ws", check_realtime_ws)
    record("ga_realtime_wav_collector", check_ga_realtime_wav_collector)
    record("soak", check_soak)

    failed = [name for name, c in checks.items() if not c.get("pass")]
    summary = {
        "suite": "Phase-3B Ecosystem Bridge Suite",
        "mode": "live",
        "url": _sanitize_base_url(base_url),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pass": not failed,
        "failed_checks": failed,
        "duration_s": round(time.perf_counter() - t_suite, 3),
        "checks": checks,
    }
    return _redact_value(summary, token)


def _rss_kib() -> int:
    if os.name == "nt":
        # Get the current client working set, like /proc/self/status VmRSS.
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("page_faults", ctypes.c_uint32),
                        ("peak", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                        ("other", ctypes.c_size_t * 6)]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.working_set // 1024

    import resource
    with contextlib.suppress(OSError):
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _soak_catch(fn: Callable[[], None], errors: list[str], lock: threading.Lock) -> None:
    try:
        fn()
    except Exception as exc:
        with lock:
            errors.append(f"{type(exc).__name__}: {exc}")


# CLI ---------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="test_ecosystem_bridges",
        description="Phase-3B Ecosystem Bridge Suite (Social Stream Ninja, caption.ninja, tts.rocks, /v1/realtime). "
                    "Default mode runs pure-stdlib loopback mock unittest tests; --live runs end-to-end HTTP/WS checks.")
    parser.add_argument("--live", action="store_true",
                        help="run live end-to-end checks against a running universal_server.py + arcane-voice")
    parser.add_argument("--url", default="http://127.0.0.1:8001",
                        help="live server base URL, e.g. http://127.0.0.1:8001 (default: %(default)s)")
    parser.add_argument("--token", default=os.environ.get("ARCANE_STUDIO_TOKEN", ""),
                        help="pairing bearer token (default: ARCANE_STUDIO_TOKEN env or empty)")
    parser.add_argument("--translate-model", default="translator",
                        help="model id or role for /v1/translate/live (default: %(default)s)")
    parser.add_argument("--soak-s", type=float, default=0.0,
                        help="optional soak duration in seconds (default: 0 = skip soak)")
    parser.add_argument("--out", default="", help="also write the JSON live receipt to this path")
    args = parser.parse_args(argv)

    if args.live:
        summary = run_live(args.url, token=args.token, soak_s=max(0.0, args.soak_s),
                           translate_model=args.translate_model)
        text = json.dumps(summary, indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
        return 0 if summary["pass"] else 1

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
