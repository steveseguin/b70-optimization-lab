#!/usr/bin/env python3
"""Standalone stdlib-only benchmark for Linux /v1/realtime voice latency and multilingual Whisper STT.

Clock A (commit_to_first_audio_delta_ms): manual input_audio_buffer.commit + response.create over a multi-turn
session (turn 1 cold, turns 2..N warm KP) against a live /v1/realtime endpoint. When the server is started with
B70_REALTIME_LATENCY_EVENTS=1, per-stage `arcane.latency` breakdowns are captured alongside client wall times.
Barge-in measures response.cancel -> response.done(status="cancelled") and post-cancel audio deltas (target 0).

Clock B (speech_end_to_first_audio_delta_ms): real-time paced PCM streaming with server VAD enabled
(silence_duration_ms=384 by default, with the bridge's speculative_silence_ms derived from it). `speech_end` is
measured at client receipt of `input_audio_buffer.speech_stopped`; Clock A and Clock B are never conflated.

Multilingual + noise/silence STT suite: POST /v1/audio/transcriptions with multipart WAV uploads:
  - pure digital silence and low-level fan / white / pink hiss (hallucination check: empty transcript expected);
  - clean and additive noise at +10 / +5 / 0 dB SNR for clips supplied via --audio-dir;
  - language parameter sweep (auto, en, fr, es, de, ja, ko, pt, it, nl) reporting HTTP acceptance, detected language
    (when the server returns it), latency in ms and transcript.

--audio-dir layout: .wav files anywhere below the directory; language is taken from the parent directory name when
it is a 2-letter code (e.g. fr/clip.wav) or from a `<lang>_` filename prefix (e.g. fr_01.wav). An optional sidecar
`.txt` with the same stem provides the reference transcript for WER/CER. Clips shorter than 30 s are used for
realtime turns when available.

All sockets and HTTP calls use explicit timeouts and check EOF. --self-test runs entirely offline (no server/GPU).
"""
from __future__ import annotations

import argparse
import array
import base64
import datetime as _datetime
import email.parser
import email.policy
import hashlib
import http.client
import io
import json
import math
import os
import queue
import random
import re
import select
import socket
import ssl
import struct
import sys
import threading
import time
import uuid
import wave
from pathlib import Path
from urllib.parse import urlencode, urlsplit

LANGUAGES_DEFAULT = "auto,en,fr,es,de,ja,ko,pt,it,nl"
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
WORD_RE = re.compile(r"\w+(?:'\w+)*", re.UNICODE)
MAX_FRAME_BYTES = 64 * 1024 * 1024


# -----------------------------------------------------------------------------------------------------------
# PCM / WAV / synthetic audio helpers


def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def read_wav_pcm(raw: bytes) -> tuple[bytes, int]:
    """Decode a WAV byte string to (mono s16le bytes, sample_rate)."""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        channels, width, rate, frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        data = wf.readframes(frames)
    if width == 2:
        samples = list(array.array("h", data))
    elif width == 1:
        samples = [(b - 128) << 8 for b in data]
    elif width == 4:
        raw32 = array.array("i", data)
        samples = [int(x >> 16) for x in raw32]
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    if channels > 1:
        mono = []
        for i in range(0, len(samples) - channels + 1, channels):
            mono.append(max(-32768, min(32767, sum(samples[i:i + channels]) // channels)))
        samples = mono
    out = array.array("h", samples)
    return out.tobytes(), rate


def resample_linear(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    if src_rate == dst_rate or not pcm:
        return pcm
    src = array.array("h")
    src.frombytes(pcm[:len(pcm) // 2 * 2])
    n_out = max(1, int(round(len(src) * dst_rate / src_rate)))
    out = array.array("h", [0]) * n_out
    scale = src_rate / dst_rate
    for i in range(n_out):
        pos = i * scale
        j = int(pos)
        if j >= len(src) - 1:
            out[i] = src[-1]
        else:
            frac = pos - j
            out[i] = int(src[j] * (1.0 - frac) + src[j + 1] * frac)
    return out.tobytes()


def rms_s16(pcm: bytes) -> float:
    samples = array.array("h")
    samples.frombytes(pcm[:len(pcm) // 2 * 2])
    if not samples:
        return 0.0
    return math.sqrt(sum(float(s) * s for s in samples) / len(samples)) / 32768.0


def _normalize_rms(values: list[float], target_rms: float) -> bytes:
    rms = math.sqrt(sum(v * v for v in values) / max(1, len(values)))
    if rms <= 1e-12:
        return b"\x00\x00" * len(values)
    k = (target_rms * 32768.0) / rms
    out = array.array("h", (max(-32768, min(32767, int(round(v * k)))) for v in values))
    return out.tobytes()


def silence_pcm(duration_s: float, rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(round(duration_s * rate))


def noise_pcm(duration_s: float, rate: int, kind: str = "white", target_rms: float = 0.002, seed: int = 0) -> bytes:
    rng = random.Random(seed)
    n = int(round(duration_s * rate))
    vals: list[float] = []
    if kind == "white":
        vals = [rng.gauss(0.0, 1.0) for _ in range(n)]
    elif kind == "pink":
        b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
        for _ in range(n):
            w = rng.gauss(0.0, 1.0)
            b0 = 0.99886 * b0 + w * 0.0555179
            b1 = 0.99332 * b1 + w * 0.0750759
            b2 = 0.96900 * b2 + w * 0.1538520
            b3 = 0.86650 * b3 + w * 0.3104856
            b4 = 0.55000 * b4 + w * 0.5329522
            b5 = -0.7616 * b5 - w * 0.0168980
            vals.append((b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.11)
            b6 = w * 0.115926
    elif kind == "fan":
        lp = 0.0
        for i in range(n):
            t = i / rate
            hum = 0.35 * math.sin(2 * math.pi * 120.0 * t) + 0.2 * math.sin(2 * math.pi * 240.0 * t)
            lp = 0.94 * lp + 0.06 * rng.gauss(0.0, 1.0)
            vals.append(hum + 3.0 * lp)
    else:
        raise ValueError(f"unknown noise kind {kind!r}")
    return _normalize_rms(vals, target_rms)


def synth_speechlike_pcm(duration_s: float = 2.0, rate: int = 24000, seed: int = 7) -> bytes:
    """Deterministic syllabically modulated harmonic signal (offline test signal, not speech)."""
    rng = random.Random(seed)
    n = int(round(duration_s * rate))
    f0 = 120.0 + rng.random() * 40.0
    vals = []
    for i in range(n):
        t = i / rate
        env = 0.5 + 0.5 * math.sin(2 * math.pi * 4.0 * t)
        sig = (math.sin(2 * math.pi * f0 * t) + 0.5 * math.sin(2 * math.pi * 2 * f0 * t)
               + 0.3 * math.sin(2 * math.pi * 3.5 * f0 * t))
        vals.append(env * sig)
    return _normalize_rms(vals, 0.05)


def mix_snr(clean_pcm: bytes, snr_db: float, *, noise_kind: str = "white", seed: int = 0) -> bytes:
    """Add synthetic noise scaled so clean/noise RMS ratio equals snr_db exactly (pre-clipping)."""
    clean = array.array("h")
    clean.frombytes(clean_pcm[:len(clean_pcm) // 2 * 2])
    if not clean:
        return b""
    rng = random.Random(seed)
    n = len(clean)
    if noise_kind == "white":
        noise_vals = [rng.gauss(0.0, 1.0) for _ in range(n)]
    else:
        unit = array.array("h")
        dur = max(1.0, n / 16000.0)
        unit.frombytes(noise_pcm(dur, 16000, kind=noise_kind, target_rms=0.05, seed=seed))
        noise_vals = [float(unit[i % len(unit)]) for i in range(n)]
    n_rms = math.sqrt(sum(v * v for v in noise_vals) / n)
    c_rms = math.sqrt(sum(float(s) * s for s in clean) / n)
    if c_rms <= 1e-9 or n_rms <= 1e-9:
        return clean.tobytes()
    scale = (c_rms / (10.0 ** (snr_db / 20.0))) / n_rms
    out = array.array("h", (max(-32768, min(32767, int(round(c + v * scale)))) for c, v in zip(clean, noise_vals)))
    return out.tobytes()


def measure_snr_db(clean_pcm: bytes, mixed_pcm: bytes) -> float:
    c = array.array("h")
    m = array.array("h")
    n = min(len(clean_pcm), len(mixed_pcm)) // 2
    c.frombytes(clean_pcm[:n * 2])
    m.frombytes(mixed_pcm[:n * 2])
    c_pow = sum(float(s) * s for s in c) / max(1, n)
    diff_pow = sum(float(a - b) * (a - b) for a, b in zip(c, m)) / max(1, n)
    if diff_pow <= 1e-12:
        return float("inf")
    return round(10.0 * math.log10(max(c_pow, 1e-12) / diff_pow), 4)


# -----------------------------------------------------------------------------------------------------------
# Error rates and language helpers


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _levenshtein(a: list, b: list) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    r, h = _words(reference), _words(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    return round(_levenshtein(r, h) / len(r), 4)


def char_error_rate(reference: str, hypothesis: str) -> float:
    r = [ch for ch in reference if ch.isalnum()]
    h = [ch for ch in hypothesis if ch.isalnum()]
    if not r:
        return 0.0 if not h else 1.0
    return round(_levenshtein(r, h) / len(r), 4)


def error_metric(reference: str, hypothesis: str, language: str = "") -> tuple[str, float | None]:
    if not reference.strip():
        return "wer", None
    is_cjk = language in ("ja", "ko", "zh") or bool(CJK_RE.search(reference))
    if is_cjk:
        return "cer", char_error_rate(reference, hypothesis)
    return "wer", word_error_rate(reference, hypothesis)


def expected_speculative_ms(overhang_ms: int) -> int:
    """Mirror realtime_bridge._stt_config's d4c31881e9 speculative silence derivation."""
    if overhang_ms >= 288:
        return max(32, min(128, overhang_ms - 256))
    if overhang_ms >= 192:
        return max(32, overhang_ms // 2)
    return 0


# -----------------------------------------------------------------------------------------------------------
# HTTP helpers (stdlib http.client, explicit timeouts)


def http_request(base_url: str, method: str, path: str, body: bytes | None = None,
                 headers: dict[str, str] | None = None, timeout: float = 30.0, token: str = "") -> tuple[int, bytes, dict, float]:
    parts = urlsplit(base_url)
    conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    port = parts.port or (443 if parts.scheme == "https" else 80)
    conn = conn_cls(parts.hostname or "127.0.0.1", port, timeout=timeout)
    hdrs = {"Accept": "*/*", **(headers or {})}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    t0 = time.perf_counter()
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hdr_map = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, raw, hdr_map, elapsed_ms
    except socket.timeout as exc:
        raise TimeoutError(f"HTTP {method} {path} timed out after {timeout}s") from exc
    finally:
        conn.close()


def build_multipart(fields: dict[str, str], filename: str, content: bytes, content_type: str = "audio/wav") -> tuple[bytes, str]:
    boundary = "----ArcaneBench" + uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n"
                f"Content-Type: text/plain; charset=utf-8\r\n\r\n{value}\r\n").encode("utf-8")
    safe_name = filename.replace('"', "")
    out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{safe_name}\"\r\n"
            f"Content-Type: {content_type}\r\n\r\n").encode("utf-8")
    out += content
    out += f"\r\n--{boundary}--\r\n".encode("ascii")
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def post_transcription(base_url: str, wav_bytes: bytes, language: str | None, timeout_s: float, token: str = "") -> dict:
    fields = {"response_format": "verbose_json"}
    if language is not None and language != "":
        fields["language"] = language
    body, ctype = build_multipart(fields, "clip.wav", wav_bytes)
    path = "/v1/audio/transcriptions"
    t0 = time.perf_counter()
    try:
        status, raw, hdrs, _ = http_request(base_url, "POST", path, body, {"Content-Type": ctype}, timeout=timeout_s, token=token)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = raw.decode("utf-8", errors="replace")
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            obj = None
        if status != 200:
            return {"ok": False, "http_status": status, "accepted": False, "latency_ms": wall_ms,
                    "error": obj.get("error", obj) if isinstance(obj, dict) else (text[:300] or f"HTTP {status}"),
                    "transcript": "", "detected_language": None, "no_speech_prob": None}
        if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
            return {"ok": False, "http_status": status, "accepted": False, "latency_ms": wall_ms,
                    "error": f"invalid transcription response (expected JSON object with string 'text'): {text[:200]}",
                    "transcript": "", "detected_language": None, "no_speech_prob": None}
        return {"ok": True, "http_status": status, "accepted": True, "latency_ms": wall_ms,
                "transcript": obj["text"], "detected_language": obj.get("language"),
                "no_speech_prob": obj.get("no_speech_prob")}
    except Exception as exc:
        return {"ok": False, "http_status": None, "accepted": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": f"{type(exc).__name__}: {exc}", "transcript": "", "detected_language": None}


# -----------------------------------------------------------------------------------------------------------
# Minimal RFC 6455 client (stdlib only, explicit deadlines)


def encode_frame(opcode: int, payload: bytes, mask: bytes | None = None) -> bytes:
    b0 = 0x80 | (opcode & 0x0F)
    n = len(payload)
    mbit = 0x80 if mask is not None else 0
    if n < 126:
        hdr = bytes([b0, mbit | n])
    elif n <= 0xFFFF:
        hdr = bytes([b0, mbit | 126]) + struct.pack("!H", n)
    else:
        hdr = bytes([b0, mbit | 127]) + struct.pack("!Q", n)
    if mask is None:
        return hdr + payload
    reps = (mask * (n // 4 + 1))[:n]
    masked = (int.from_bytes(payload, "big") ^ int.from_bytes(reps, "big")).to_bytes(n, "big") if n else b""
    return hdr + mask + masked


def parse_frame(buf: bytearray) -> tuple[int, bool, bytes] | None:
    if len(buf) < 2:
        return None
    b0, b1 = buf[0], buf[1]
    fin = bool(b0 & 0x80)
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    n = b1 & 0x7F
    pos = 2
    if n == 126:
        if len(buf) < pos + 2:
            return None
        n = struct.unpack("!H", bytes(buf[pos:pos + 2]))[0]
        pos += 2
    elif n == 127:
        if len(buf) < pos + 8:
            return None
        n = struct.unpack("!Q", bytes(buf[pos:pos + 8]))[0]
        pos += 8
    if n > MAX_FRAME_BYTES:
        raise ValueError(f"frame too large ({n} bytes)")
    need = pos + (4 if masked else 0) + n
    if len(buf) < need:
        return None
    if masked:
        mask = bytes(buf[pos:pos + 4])
        pos += 4
        raw = bytes(buf[pos:pos + n])
        reps = (mask * (n // 4 + 1))[:n]
        payload = (int.from_bytes(raw, "big") ^ int.from_bytes(reps, "big")).to_bytes(n, "big") if n else b""
    else:
        payload = bytes(buf[pos:pos + n])
    del buf[:need]
    return opcode, fin, payload


def format_host_header(hostname: str, port: int) -> str:
    """RFC 3986 Host header authority: bracket IPv6 literals."""
    host = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    return f"{host}:{port}"


class WsClient:
    """Small RFC 6455 text client. One reader at a time; send() may be called from any thread.

    The socket keeps one fixed timeout from connect() for the whole session. Reads bound their wait with
    select() instead of sock.settimeout() so a concurrent sender never clobbers the reader's timeout.
    """

    def __init__(self, sock: socket.socket, leftover: bytes = b""):
        self.sock = sock
        self.buf = bytearray(leftover)
        self._send_lock = threading.Lock()
        self._frag_opcode: int | None = None
        self._frag = bytearray()
        self.closed = False

    @classmethod
    def connect(cls, url: str, *, timeout: float = 10.0, token: str = "", origin: str = "") -> WsClient:
        parts = urlsplit(url)
        if parts.scheme not in ("ws", "wss") or not parts.hostname:
            raise ValueError(f"invalid WebSocket URL {url!r}")
        port = parts.port or (443 if parts.scheme == "wss" else 80)
        raw = socket.create_connection((parts.hostname, port), timeout=timeout)
        try:
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if parts.scheme == "wss":
                raw = ssl.create_default_context().wrap_socket(raw, server_hostname=parts.hostname)
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            protos = ["realtime"]
            if token:
                protos.append("arcane-token." + token)
            lines = [
                f"GET {(parts.path or '/') + ('?' + parts.query if parts.query else '')} HTTP/1.1",
                f"Host: {format_host_header(parts.hostname, port)}", "Upgrade: websocket", "Connection: Upgrade",
                f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13",
                "Sec-WebSocket-Protocol: " + ", ".join(protos),
            ]
            if origin:
                lines.append("Origin: " + origin)
            if token:
                lines.append("Authorization: Bearer " + token)
            raw.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
            head = bytearray()
            deadline = time.monotonic() + timeout
            while b"\r\n\r\n" not in head:
                if time.monotonic() >= deadline:
                    raise TimeoutError("WebSocket handshake timed out")
                raw.settimeout(max(0.05, deadline - time.monotonic()))
                chunk = raw.recv(4096)
                if not chunk:
                    raise ConnectionError("EOF during WebSocket handshake")
                head.extend(chunk)
                if len(head) > 65536:
                    raise ValueError("oversized WebSocket handshake response")
            head_b, rest = bytes(head).split(b"\r\n\r\n", 1)
            status_line, *hdr_lines = head_b.decode("latin-1").split("\r\n")
            if " 101 " not in f" {status_line} ":
                raise ConnectionError(f"WebSocket upgrade refused: {status_line}")
            hdrs = {}
            for line in hdr_lines:
                if ":" in line:
                    k, v = line.split(":", 1)
                    hdrs[k.strip().lower()] = v.strip()
            want_accept = base64.b64encode(
                hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()).decode("ascii")
            if hdrs.get("sec-websocket-accept") != want_accept:
                raise ConnectionError("invalid Sec-WebSocket-Accept")
            raw.settimeout(timeout)
            return cls(raw, rest)
        except BaseException:
            raw.close()
            raise

    def _send_raw(self, opcode: int, payload: bytes) -> None:
        frame = encode_frame(opcode, payload, os.urandom(4))
        with self._send_lock:
            if self.closed:
                raise ConnectionError("WebSocket client is closed")
            self.sock.sendall(frame)

    def send_text(self, text: str) -> None:
        self._send_raw(0x1, text.encode("utf-8"))

    def send_json(self, obj: dict) -> None:
        self.send_text(json.dumps(obj, ensure_ascii=False))

    def _next_message(self, deadline: float) -> str:
        while True:
            parsed = parse_frame(self.buf)
            if parsed is not None:
                opcode, fin, payload = parsed
                if opcode == 0x8:
                    code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 1005
                    try:
                        self._send_raw(0x8, payload[:2])
                    except OSError:
                        pass
                    raise ConnectionError(f"WebSocket close {code}")
                if opcode == 0x9:
                    self._send_raw(0xA, payload)
                    continue
                if opcode == 0xA:
                    continue
                if opcode in (0x1, 0x2):
                    if self._frag_opcode is not None:
                        raise ValueError("interleaved fragmented frames")
                    if fin:
                        return payload.decode("utf-8")
                    self._frag_opcode, self._frag = opcode, bytearray(payload)
                    continue
                if opcode == 0x0 and self._frag_opcode is not None:
                    self._frag.extend(payload)
                    if fin:
                        data = bytes(self._frag)
                        self._frag_opcode, self._frag = None, bytearray()
                        return data.decode("utf-8")
                    continue
                raise ValueError(f"unexpected WebSocket opcode {opcode}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("WebSocket receive deadline exceeded")
            pending = getattr(self.sock, "pending", None)
            if not (callable(pending) and pending() > 0):
                ready, _, _ = select.select([self.sock], [], [], min(remaining, 5.0))
                if not ready:
                    continue
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                raise ConnectionError("unexpected WebSocket EOF")
            self.buf.extend(chunk)

    def recv_json(self, timeout_s: float) -> dict:
        deadline = time.monotonic() + timeout_s
        while True:
            obj = json.loads(self._next_message(deadline))
            if isinstance(obj, dict):
                return obj

    def close(self) -> None:
        with self._send_lock:
            if self.closed:
                return
            self.closed = True
            try:
                self.sock.sendall(encode_frame(0x8, struct.pack("!H", 1000), os.urandom(4)))
            except Exception:
                pass
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass


class RtConn:
    """Background reader thread pushing (monotonic receipt time, event) pairs onto a bounded-timeout queue."""

    def __init__(self, url: str, *, timeout_s: float = 30.0, token: str = "", origin: str = ""):
        self.ws = WsClient.connect(url, timeout=min(timeout_s, 15.0), token=token, origin=origin)
        self.q: queue.Queue = queue.Queue(maxsize=4096)
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._reader, name="bench-rt-reader", daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        try:
            while True:
                ev = self.ws.recv_json(3600.0)
                self.q.put((time.perf_counter(), ev))
        except BaseException as exc:
            self.error = exc
            try:
                self.q.put_nowait((time.perf_counter(), None))
            except queue.Full:
                pass

    def send(self, kind: str, **fields) -> None:
        self.ws.send_json({"type": kind, **fields})

    def next_event(self, timeout_s: float) -> tuple[float, dict]:
        try:
            t, ev = self.q.get(timeout=max(0.001, timeout_s))
        except queue.Empty as exc:
            raise TimeoutError(f"no realtime event within {timeout_s}s") from exc
        if ev is None:
            raise ConnectionError(f"realtime stream ended: {self.error}")
        return t, ev

    def close(self) -> None:
        self.ws.close()
        self._thread.join(3.0)


# -----------------------------------------------------------------------------------------------------------
# Audio clip discovery and prompt acquisition


def discover_clips(audio_dir: str | None, max_per_lang: int = 2) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    if not audio_dir:
        return out
    root = Path(audio_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"--audio-dir does not exist: {audio_dir}")
    for path in sorted(root.rglob("*.wav")):
        parent = path.parent.name.lower()
        prefix = path.name.split("_")[0].split("-")[0].lower()
        if re.fullmatch(r"[a-z]{2}", parent):
            lang = parent
        elif re.fullmatch(r"[a-z]{2}", prefix):
            lang = prefix
        else:
            lang = "unknown"
        bucket = out.setdefault(lang, [])
        if len(bucket) >= max_per_lang:
            continue
        try:
            pcm, rate = read_wav_pcm(path.read_bytes())
        except Exception:
            continue
        if not pcm:
            continue
        txt = path.with_suffix(".txt")
        ref = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
        bucket.append({"path": str(path), "lang": lang, "pcm": pcm, "rate": rate, "ref": ref})
    return out


def obtain_prompt_pcm(voice_url: str, token: str, timeout_s: float, text: str, voice: str,
                      clips: list[dict], rate: int) -> tuple[bytes, str, str]:
    if clips:
        c = clips[0]
        return resample_linear(c["pcm"][:30 * c["rate"] * 2], c["rate"], rate), "audio-dir:" + c["path"], c["ref"]
    body = json.dumps({"voice": voice, "input": text, "response_format": "wav", "stream": False}).encode("utf-8")
    try:
        status, raw, _, _ = http_request(voice_url, "POST", "/v1/audio/speech", body,
                                         {"Content-Type": "application/json"}, timeout=timeout_s, token=token)
        if status == 200 and raw[:4] == b"RIFF":
            pcm, sr = read_wav_pcm(raw)
            if pcm:
                return resample_linear(pcm, sr, rate), "tts", text
    except Exception:
        pass
    return synth_speechlike_pcm(2.0, rate), "synthetic_speechlike_fallback", ""


# -----------------------------------------------------------------------------------------------------------
# Clock A, barge-in and Clock B against a live /v1/realtime


AUDIO_DELTA_TYPES = frozenset({"response.audio.delta", "response.output_audio.delta"})


def _ws_url(base_url: str, protocol: str, model: str) -> str:
    parts = urlsplit(base_url)
    scheme = "wss" if parts.scheme == "https" else "ws"
    q = {}
    if protocol and protocol != "p3a":
        q["protocol"] = protocol
    if model:
        q["model"] = model
    query = ("?" + urlencode(q)) if q else ""
    return f"{scheme}://{parts.netloc}/v1/realtime{query}"


def _base_session_update(rate: int, instructions: str, voice: str, language: str, vad: dict | None,
                         protocol: str = "p3a") -> dict:
    sess = {
        "voice": voice, "turn_detection": vad, "input_audio_sample_rate": rate,
        "temperature": 0, "max_response_output_tokens": 128, "instructions": instructions,
    }
    if language:
        if protocol == "ga":
            sess["audio"] = {"input": {"transcription": {"language": language}}}
        else:
            sess["input_audio_transcription"] = {"language": language}
    return sess


def run_clock_a(args, clips: list[dict], language: str) -> dict:
    rate = 24000
    pcm = b""
    source = ""
    ref = ""
    ws_url = args.ws_url or _ws_url(args.base_url, args.protocol, args.model)
    conn = RtConn(ws_url, timeout_s=args.timeout_s, token=args.token, origin=args.origin)
    turns_out: list[dict] = []
    audio_types_seen: set[str] = set()
    try:
        conn.next_event(args.timeout_s)  # session.created
        conn.send("session.update", session=_base_session_update(
            rate, args.instructions, args.voice, language, None, protocol=getattr(args, "protocol", "p3a")))
        while True:
            _, ev = conn.next_event(args.timeout_s)
            if ev.get("type") == "error":
                raise RuntimeError(f"session.update error: {ev.get('error')}")
            if ev.get("type") == "session.updated":
                break
        pcm, source, ref = obtain_prompt_pcm(args.voice_url, args.token, args.timeout_s,
                                             "How does a bicycle work?", args.voice, clips, rate)
        for turn_idx in range(args.turns):
            chunk_bytes = int(rate * 0.1) * 2
            for pos in range(0, len(pcm), chunk_bytes):
                conn.send("input_audio_buffer.append",
                          audio=base64.b64encode(pcm[pos:pos + chunk_bytes]).decode("ascii"))
            t0 = time.perf_counter()
            conn.send("input_audio_buffer.commit")
            conn.send("response.create")
            deadline = time.monotonic() + args.turn_timeout_s
            first_audio_ms = transcript_ms = None
            transcript = ""
            breakdown = None
            audio_type = None
            done_status = None
            done_ms = None
            err_ev = None
            while time.monotonic() < deadline and done_status is None:
                rem = deadline - time.monotonic()
                t_ev, ev = conn.next_event(rem)
                kind = ev.get("type")
                now_ms = (t_ev - t0) * 1000.0
                if kind == "conversation.item.input_audio_transcription.completed":
                    transcript = str(ev.get("transcript") or "")
                    if transcript_ms is None:
                        transcript_ms = round(now_ms, 2)
                elif kind in AUDIO_DELTA_TYPES:
                    audio_types_seen.add(kind)
                    if first_audio_ms is None:
                        first_audio_ms = round(now_ms, 2)
                        audio_type = kind
                elif kind == "arcane.latency":
                    breakdown = ev.get("latency") if isinstance(ev.get("latency"), dict) else {
                        k: v for k, v in ev.items() if k not in ("type", "event_id", "response_id")}
                elif kind == "response.done":
                    done_status = (ev.get("response") or {}).get("status")
                    done_ms = round(now_ms, 2)
                elif kind == "error":
                    err_ev = ev.get("error")
                    if first_audio_ms is None:
                        break
            turns_out.append({
                "turn": turn_idx + 1, "kind": "cold" if turn_idx == 0 else "warm",
                "commit_to_first_audio_delta_ms": first_audio_ms,
                "transcript": transcript, "transcript_ms": transcript_ms,
                "audio_delta_type": audio_type, "done_status": done_status, "turn_total_ms": done_ms,
                "latency_breakdown": breakdown, "error": err_ev,
                "ok": first_audio_ms is not None and done_status == "completed",
            })
            if done_status is None:
                break
    finally:
        conn.close()

    completed = [t for t in turns_out if t.get("ok") and t.get("done_status") == "completed"
                 and t.get("commit_to_first_audio_delta_ms") is not None]
    measured = [t["commit_to_first_audio_delta_ms"] for t in completed]
    cold_ms = (turns_out[0]["commit_to_first_audio_delta_ms"]
               if turns_out and turns_out[0] in completed else None)
    warm_ms = [t["commit_to_first_audio_delta_ms"] for t in completed if t["kind"] == "warm"]
    warm_mean = round(sum(warm_ms) / len(warm_ms), 2) if warm_ms else None
    barge = run_barge_in(args, pcm, rate, language, ws_url)
    return {
        "clock": "A",
        "metric": "commit_to_first_audio_delta_ms",
        "commit_to_first_audio_delta_ms": measured,
        "cold_ms": cold_ms, "warm_ms": warm_ms, "warm_mean_ms": warm_mean,
        "target_ms": args.target_ms,
        "cold_target_met": (cold_ms is not None and cold_ms < args.target_ms),
        "warm_target_met": (warm_mean is not None and warm_mean < args.target_ms),
        "warm_requested": args.turns > 1,
        "input_source": source, "input_rate": rate, "reference": ref,
        "audio_delta_types": sorted(audio_types_seen), "turns": turns_out, "barge_in": barge,
        "latency_events_captured": any(t["latency_breakdown"] for t in turns_out),
    }


def run_barge_in(args, pcm: bytes, rate: int, language: str, ws_url: str) -> dict:
    conn = RtConn(ws_url, timeout_s=args.timeout_s, token=args.token, origin=args.origin)
    try:
        conn.next_event(args.timeout_s)
        conn.send("session.update", session=_base_session_update(
            rate, args.instructions, args.voice, language, None, protocol=getattr(args, "protocol", "p3a")))
        while True:
            _, ev = conn.next_event(args.timeout_s)
            if ev.get("type") == "session.updated":
                break
            if ev.get("type") == "error":
                raise RuntimeError(f"session.update error: {ev.get('error')}")
        chunk_bytes = int(rate * 0.1) * 2
        for pos in range(0, len(pcm), chunk_bytes):
            conn.send("input_audio_buffer.append", audio=base64.b64encode(pcm[pos:pos + chunk_bytes]).decode("ascii"))
        t0 = time.perf_counter()
        conn.send("input_audio_buffer.commit")
        conn.send("response.create")
        deadline = time.monotonic() + args.turn_timeout_s
        response_id = item_id = None
        delivered_bytes = 0
        first_audio_ms = None
        while time.monotonic() < deadline:
            t_ev, ev = conn.next_event(max(0.05, deadline - time.monotonic()))
            if ev.get("type") in AUDIO_DELTA_TYPES:
                first_audio_ms = round((t_ev - t0) * 1000.0, 2)
                response_id, item_id = ev.get("response_id"), ev.get("item_id")
                delivered_bytes += len(base64.b64decode(ev["delta"]))
                break
            if ev.get("type") == "response.done":
                return {"ok": False, "error": "response.done arrived before any audio delta",
                        "done_status": (ev.get("response") or {}).get("status"),
                        "commit_to_first_audio_ms": None}
            if ev.get("type") == "error":
                return {"ok": False, "error": ev.get("error"), "commit_to_first_audio_ms": None}
        if response_id is None:
            raise TimeoutError("barge-in turn never produced audio to interrupt")

        t_cancel = time.perf_counter()
        conn.send("response.cancel", response_id=response_id)
        cancel_sent_ts = time.perf_counter()
        cancel_ms = None
        done_status = None
        post_cancel_deltas = 0
        post_done_deltas = 0
        d_after_cancel = time.monotonic() + args.timeout_s
        while time.monotonic() < d_after_cancel and done_status is None:
            t_ev, ev = conn.next_event(max(0.05, d_after_cancel - time.monotonic()))
            if (ev.get("type") in AUDIO_DELTA_TYPES and ev.get("response_id") == response_id
                    and t_ev >= cancel_sent_ts):
                post_cancel_deltas += 1
            elif ev.get("type") == "response.done" and (ev.get("response") or {}).get("id") == response_id:
                done_status = (ev.get("response") or {}).get("status")
                if done_status == "cancelled":
                    cancel_ms = round((t_ev - t_cancel) * 1000.0, 2)
        # Guard window after response.done(cancelled): no audio of that response may ever arrive.
        guard_end = time.monotonic() + 0.3
        while time.monotonic() < guard_end:
            try:
                _, ev = conn.next_event(guard_end - time.monotonic())
            except TimeoutError:
                break
            if (ev.get("type") in AUDIO_DELTA_TYPES and ev.get("response_id") == response_id
                    and t_ev >= cancel_sent_ts):
                post_cancel_deltas += 1
                post_done_deltas += 1
        delivered_ms = int((delivered_bytes // 2) * 1000 // rate)
        return {
            "ok": done_status == "cancelled" and cancel_ms is not None and post_cancel_deltas == 0,
            "cancel_to_response_done_cancelled_ms": cancel_ms,
            "done_status": done_status,
            "post_cancel_audio_deltas": post_cancel_deltas,
            "post_cancel_audio_deltas_after_done": post_done_deltas,
            "audio_bytes_delivered_before_cancel": delivered_bytes,
            "commit_to_first_audio_ms": first_audio_ms,
            "delivered_ms_hint": delivered_ms, "item_id": item_id,
        }
    except Exception as exc:
        return {"ok": False, "commit_to_first_audio_ms": None, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        conn.close()


def run_clock_b_once(args, pcm: bytes, rate: int, language: str, run_index: int) -> dict:
    ws_url = args.ws_url or _ws_url(args.base_url, args.protocol, args.model)
    silence_ms = args.silence_duration_ms
    vad = {"type": "server_vad", "create_response": True, "interrupt_response": True,
           "silence_duration_ms": silence_ms}
    conn = RtConn(ws_url, timeout_s=args.timeout_s, token=args.token, origin=args.origin)
    try:
        conn.next_event(args.timeout_s)
        conn.send("session.update", session=_base_session_update(
            rate, args.instructions, args.voice, language, vad, protocol=getattr(args, "protocol", "p3a")))
        while True:
            _, ev = conn.next_event(args.timeout_s)
            if ev.get("type") == "error":
                raise RuntimeError(f"VAD session.update error: {ev.get('error')}")
            if ev.get("type") == "session.updated":
                break

        tail_s = max(1.2, silence_ms * 2.5 / 1000.0)
        stream = pcm + silence_pcm(tail_s, rate)
        frame_bytes = int(rate * 0.02) * 2  # 20 ms frames, real-time paced
        t_start = time.perf_counter()
        t_speech_end_wall = t_start + len(pcm) / (rate * 2.0)
        # Drain VAD/queue events concurrently in small slices while pacing frames out on schedule.
        pending_events: list[tuple[float, dict]] = []

        def drain_nonblocking() -> None:
            while True:
                try:
                    item = conn.q.get_nowait()
                except queue.Empty:
                    return
                if item[1] is None:
                    raise ConnectionError(f"realtime stream ended: {conn.error}")
                pending_events.append(item)

        pos = 0
        while pos < len(stream):
            target = t_start + pos / (rate * 2.0)
            now = time.perf_counter()
            if now < target:
                time.sleep(min(0.02, target - now))
                continue
            conn.send("input_audio_buffer.append", audio=base64.b64encode(stream[pos:pos + frame_bytes]).decode("ascii"))
            pos += frame_bytes
            drain_nonblocking()

        # Continue until first audio delta and response.done (or deadline).
        deadline = time.monotonic() + args.turn_timeout_s
        t_speech_stopped = t_first_audio = t_transcript = None
        transcript = ""
        breakdown = None
        done_status = None
        done_response_id = None
        response_id = None
        all_events = pending_events
        idx = 0
        while time.monotonic() < deadline and done_status is None:
            while idx < len(all_events):
                t_ev, ev = all_events[idx]
                idx += 1
                kind = ev.get("type")
                if kind == "input_audio_buffer.speech_stopped" and t_speech_stopped is None:
                    t_speech_stopped = t_ev
                elif kind == "conversation.item.input_audio_transcription.completed":
                    transcript = str(ev.get("transcript") or "")
                    t_transcript = t_ev
                elif kind in AUDIO_DELTA_TYPES and t_first_audio is None:
                    t_first_audio = t_ev
                    response_id = ev.get("response_id")
                elif kind == "arcane.latency":
                    breakdown = ev.get("latency")
                elif kind == "response.done":
                    r = ev.get("response") or {}
                    rid = r.get("id") if isinstance(r, dict) else None
                    if response_id is not None and rid is not None and rid == response_id:
                        done_status = r.get("status")
                        done_response_id = rid
                elif kind == "error" and t_first_audio is None:
                    raise RuntimeError(f"Clock B error event: {ev.get('error')}")
            if done_status is not None:
                break
            # Pull more events directly with a bounded wait, keeping the reader thread's receipt timestamp.
            t_ev, ev = conn.next_event(max(0.05, deadline - time.monotonic()))
            all_events.append((t_ev, ev))

        speech_end_ms = ((t_first_audio - t_speech_stopped) * 1000.0) if (t_first_audio is not None and t_speech_stopped is not None) else None
        audio_end_to_stopped_ms = ((t_speech_stopped - t_speech_end_wall) * 1000.0) if t_speech_stopped is not None else None
        audio_end_to_audio_ms = ((t_first_audio - t_speech_end_wall) * 1000.0) if t_first_audio is not None else None
        completed_ok = (speech_end_ms is not None and done_status == "completed"
                        and response_id is not None and done_response_id == response_id)
        return {
            "run": run_index + 1, "ok": completed_ok,
            "speech_end_to_first_audio_delta_ms": round(speech_end_ms, 2) if speech_end_ms is not None else None,
            "audio_end_sent_to_speech_stopped_ms": round(audio_end_to_stopped_ms, 2) if audio_end_to_stopped_ms is not None else None,
            "audio_end_sent_to_first_audio_delta_ms": round(audio_end_to_audio_ms, 2) if audio_end_to_audio_ms is not None else None,
            "transcript": transcript, "done_status": done_status, "latency_breakdown": breakdown,
        }
    finally:
        conn.close()


def run_clock_b(args, clips: list[dict], language: str) -> dict:
    rate = 24000
    pcm, source, _ = obtain_prompt_pcm(args.voice_url, args.token, args.timeout_s,
                                      "Explain why bicycles need brakes.", args.voice, clips, rate)
    runs = []
    for i in range(max(1, args.clock_b_runs)):
        runs.append(run_clock_b_once(args, pcm, rate, language, i))
    # Only completed runs with a matched response.done contribute to timing aggregates.
    vals = [r["speech_end_to_first_audio_delta_ms"] for r in runs
            if r.get("ok") and r.get("done_status") == "completed"
            and r.get("speech_end_to_first_audio_delta_ms") is not None]
    mean_ms = round(sum(vals) / len(vals), 2) if vals else None
    return {
        "clock": "B", "metric": "speech_end_to_first_audio_delta_ms",
        "speech_end_reference": "client receipt of input_audio_buffer.speech_stopped",
        "silence_duration_ms": args.silence_duration_ms,
        "speculative_silence_ms": expected_speculative_ms(args.silence_duration_ms),
        "speech_end_to_first_audio_delta_ms": vals,
        "mean_ms": mean_ms,
        "target_ms": args.target_ms,
        "target_met": mean_ms is not None and mean_ms < args.target_ms,
        "input_source": source, "runs": runs,
    }


# -----------------------------------------------------------------------------------------------------------
# Multilingual + noise/silence HTTP STT suite


def run_stt_suite(args) -> dict:
    rate = 16000
    silence_cases = [
        ("pure_silence", silence_pcm(2.0, rate)),
        ("fan_hiss_low", noise_pcm(2.0, rate, "fan", target_rms=args.hiss_rms, seed=101)),
        ("white_hiss_low", noise_pcm(2.0, rate, "white", target_rms=args.hiss_rms, seed=102)),
        ("pink_hiss_low", noise_pcm(2.0, rate, "pink", target_rms=args.hiss_rms, seed=103)),
    ]
    silence_langs = [s for s in args.silence_languages.split(",") if s.strip()] if args.silence_languages else ["auto", "en"]
    silence_noise = []
    for name, pcm in silence_cases:
        wav = pcm_to_wav(pcm, rate)
        for lang in silence_langs:
            res = post_transcription(args.voice_url, wav, lang.strip(), args.stt_timeout_s, args.token)
            res.update({"case": name, "language": lang.strip(), "rms_dbfs": round(20 * math.log10(max(rms_s16(pcm), 1e-9)), 2),
                        "hallucination_free": bool(res["ok"] and isinstance(res.get("transcript"), str)
                                                   and not res["transcript"].strip())})
            silence_noise.append(res)

    clips_by_lang = discover_clips(args.audio_dir)
    all_clips = [c for lst in clips_by_lang.values() for c in lst]
    snr_rows = []
    for clip in all_clips:
        pcm = clip["pcm"]  # score the full clip against its full reference transcript
        base_rate = clip["rate"]
        lang_param = clip["lang"] if clip["lang"] != "unknown" else "auto"
        for label, snr in (("clean", None), ("snr_10", 10.0), ("snr_5", 5.0), ("snr_0", 0.0)):
            use_pcm = pcm if snr is None else mix_snr(pcm, snr, seed=500 + int(snr))
            res = post_transcription(args.voice_url, pcm_to_wav(use_pcm, base_rate), lang_param, args.stt_timeout_s, args.token)
            metric, err = error_metric(clip["ref"], res["transcript"], clip["lang"])
            res.update({"path": clip["path"], "condition": label, "snr_db": snr, "language": lang_param,
                        "reference": clip["ref"], metric: err})
            snr_rows.append(res)

    sweep_langs = [s.strip() for s in args.language_sweep.split(",") if s.strip()]
    language_sweep = []
    fallback_clip = all_clips[0] if all_clips else None
    for lang in sweep_langs:
        if lang != "auto" and lang in clips_by_lang and clips_by_lang[lang]:
            chosen, src = clips_by_lang[lang][0], "audio-dir"
        elif fallback_clip is not None:
            chosen, src = fallback_clip, "fallback-shared-clip"
        else:
            chosen = None
        if chosen is not None:
            pcm = chosen["pcm"]
            wav, actual_rate, ref = pcm_to_wav(pcm, chosen["rate"]), chosen["rate"], chosen["ref"]
            audio_label = chosen["path"]
        else:
            # No clip for this language: synthesize via TTS if available, else synthetic signal. Still tests server language handling.
            synth_pcm, src_kind, _ = obtain_prompt_pcm(args.voice_url, args.token, args.stt_timeout_s,
                                                       "Bonjour, comment allez-vous aujourd'hui ?", args.voice, [], 16000)
            actual_rate = 16000
            wav, ref = pcm_to_wav(synth_pcm, actual_rate), ""
            audio_label = src_kind
            src = src_kind
        res = post_transcription(args.voice_url, wav, lang, args.stt_timeout_s, args.token)
        metric, err = error_metric(ref, res["transcript"], lang if lang != "auto" else "")
        res.update({"language": lang, "clip_source": src, "clip": audio_label,
                    "sample_rate": actual_rate, "reference": ref, metric: err})
        language_sweep.append(res)

    accepted = [r["language"] for r in language_sweep if r["accepted"]]
    halluc_free_all, _ = summarize_silence_noise(silence_noise)
    return {
        "voice_url": args.voice_url, "audio_dir": args.audio_dir,
        "clips_loaded": len(all_clips), "clip_languages": sorted(clips_by_lang.keys()),
        "silence_noise": silence_noise, "snr": snr_rows, "language_sweep": language_sweep,
        "accepted_languages": accepted,
        "hallucination_free_all": halluc_free_all,
        "note": "400 rejections in language_sweep indicate the active STT model rejects non-English or the language is unsupported.",
    }


def summarize_silence_noise(rows: list[dict]) -> tuple[bool, list[str]]:
    """All-failed (or empty) runs are never hallucination-free; failed HTTP requests also yield error lines."""
    halluc_free_all = bool(rows) and all(r.get("ok") and r.get("hallucination_free") for r in rows)
    errors = [
        f"silence/noise request failed: case={r.get('case')} language={r.get('language')} "
        f"status={r.get('http_status')} error={r.get('error')}"
        for r in rows if not r.get("ok")
    ]
    return bool(halluc_free_all), errors


def latency_targets_met(clock_a: dict, clock_b: dict, target_ms: float, only: str = "all") -> bool:
    """Whether configured latency targets pass (used by --strict)."""
    if only in ("all", "clock-a"):
        cold_met = clock_a.get("cold_target_met")
        if cold_met is None:
            cold_ms = clock_a.get("cold_ms")
            cold_met = cold_ms is not None and cold_ms < target_ms
        warm_met = clock_a.get("warm_target_met")
        if warm_met is None:
            warm_mean = clock_a.get("warm_mean_ms")
            warm_met = warm_mean is not None and warm_mean < target_ms
        warm_requested = clock_a.get("warm_requested")
        if warm_requested is None:
            turns_list = clock_a.get("turns")
            if turns_list is not None:
                warm_requested = len(turns_list) > 1 or any(t.get("kind") == "warm" for t in turns_list)
            else:
                warm_requested = clock_a.get("warm_mean_ms") is not None or bool(clock_a.get("warm_ms"))
        if not cold_met or (warm_requested and not warm_met):
            return False
    if only in ("all", "clock-b"):
        cb_met = clock_b.get("target_met")
        if cb_met is None:
            mean_ms = clock_b.get("mean_ms")
            cb_met = mean_ms is not None and mean_ms < target_ms
        if not cb_met:
            return False
    return True


# -----------------------------------------------------------------------------------------------------------
# Receipt schema and self-test


STAGE_LATENCY_KEYS = (
    "commit_to_stt_ms", "stt_to_llm_first_tok_ms", "llm_first_tok_to_clause_ms",
    "clause_to_tts_ms", "tts_to_wire_ms", "total_first_audio_ms",
)


def validate_receipt(r: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(r, dict):
        return ["receipt must be a dict"]
    if r.get("kind") != "arcane.realtime_multilingual_bench":
        errs.append("kind mismatch")
    if r.get("mode") not in ("live", "self-test"):
        errs.append("mode must be live or self-test")
    for key in ("schema_version", "ok", "config", "clock_a", "clock_b", "stt_suite"):
        if key not in r:
            errs.append(f"missing key {key}")
    ca, cb, stt = r.get("clock_a"), r.get("clock_b"), r.get("stt_suite")
    if isinstance(ca, dict):
        if "commit_to_first_audio_delta_ms" not in ca or not isinstance(ca["commit_to_first_audio_delta_ms"], list):
            errs.append("clock_a.commit_to_first_audio_delta_ms must be a list")
        if "speech_end_to_first_audio_delta_ms" in ca:
            errs.append("Clock B key leaked into clock_a")
    if isinstance(cb, dict):
        if "speech_end_to_first_audio_delta_ms" not in cb or not isinstance(cb["speech_end_to_first_audio_delta_ms"], list):
            errs.append("clock_b.speech_end_to_first_audio_delta_ms must be a list")
        if "commit_to_first_audio_delta_ms" in cb:
            errs.append("Clock A key leaked into clock_b")
    if isinstance(stt, dict):
        for key in ("silence_noise", "snr", "language_sweep"):
            if not isinstance(stt.get(key), list):
                errs.append(f"stt_suite.{key} must be a list")
    return errs


def finalize_receipt_ok(receipt: dict, preliminary_ok: bool) -> list[str]:
    """Populate preliminary ok BEFORE schema validation, then merge schema errors into final ok."""
    receipt["ok"] = bool(preliminary_ok)
    schema_errs = validate_receipt(receipt)
    receipt["schema_errors"] = schema_errs
    receipt["ok"] = bool(preliminary_ok) and not schema_errs
    return schema_errs


def run_self_test() -> dict:
    checks: list[dict] = []

    def check(name: str, cond: bool, detail=None) -> None:
        checks.append({"name": name, "ok": bool(cond), "detail": detail})
        if not cond:
            raise AssertionError(f"self-test failed: {name} ({detail})")

    # WAV generation & roundtrip
    pcm = synth_speechlike_pcm(1.0, 16000)
    wav = pcm_to_wav(pcm, 16000)
    check("wav_riff_header", wav[:4] == b"RIFF" and wav[8:12] == b"WAVE")
    back_pcm, back_rate = read_wav_pcm(wav)
    check("wav_roundtrip_exact", back_pcm == pcm and back_rate == 16000)
    check("synth_rms_positive", 0.02 < rms_s16(pcm) < 0.08, rms_s16(pcm))
    rs = resample_linear(pcm, 16000, 24000)
    check("resample_ratio", abs(len(rs) / 2 - 24000) <= 2 and rms_s16(rs) > 0.01)

    # SNR mixing exactness and silence behavior
    for snr in (10.0, 5.0, 0.0):
        mixed = mix_snr(pcm, snr, seed=42)
        measured = measure_snr_db(pcm, mixed)
        check(f"snr_exact_{int(snr)}", abs(measured - snr) < 0.05, measured)
        check(f"snr_deterministic_{int(snr)}", mixed == mix_snr(pcm, snr, seed=42))
    check("mix_snr_empty_silence", mix_snr(silence_pcm(0.2), 10.0) == silence_pcm(0.2))

    # Noise and silence properties
    sil = silence_pcm(2.0, 16000)
    check("pure_silence_is_zero", rms_s16(sil) == 0.0 and len(sil) == 64000)
    for kind in ("white", "pink", "fan"):
        nz = noise_pcm(1.5, 16000, kind, target_rms=0.002, seed=9)
        check(f"noise_rms_{kind}", abs(rms_s16(nz) - 0.002) < 0.0002, rms_s16(nz))

    # WER / CER helpers
    check("wer_exact", word_error_rate("Hello world, 123!", "hello world 123") == 0.0)
    check("wer_sub", word_error_rate("a b c d", "a x c") == 0.5, word_error_rate("a b c d", "a x c"))
    check("wer_empty", word_error_rate("", "") == 0.0 and word_error_rate("", "x") == 1.0)
    check("cer_cjk_exact", char_error_rate("こんにちは。", "こんにちは") == 0.0)
    check("cer_cjk_sub", char_error_rate("こんにちは", "こんばんは") == 0.4)
    name, val = error_metric("こんにちは", "こんにちは", "ja")
    check("metric_dispatch_cjk", name == "cer" and val == 0.0)

    # Multipart binary fidelity and field encoding
    body, ctype = build_multipart({"language": "fr", "response_format": "verbose_json"}, "clip.wav", wav)
    parser = email.parser.BytesParser(policy=email.policy.default)
    msg = parser.parsebytes((f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n").encode("ascii") + body)
    parts = list(msg.iter_parts())
    by_name = {p.get_param("name", header="content-disposition"): p for p in parts}
    check("multipart_file_exact", by_name["file"].get_payload(decode=True) == wav)
    check("multipart_lang", by_name["language"].get_content().strip() == "fr")

    # WebSocket frame encode/parse roundtrip incl. 16-bit/64-bit lengths and partial buffers
    for n in (0, 1, 125, 126, 4096, 65535, 70000):
        payload = bytes((i * 7 + 3) & 0xFF for i in range(n))
        wire = encode_frame(0x1, payload, b"\x01\x23\x45\x67")
        buf = bytearray()
        check(f"ws_partial_frame_{n}", parse_frame(buf) is None or n == 0)
        buf.extend(wire[:3])
        if n != 0:
            check(f"ws_incomplete_len_{n}", parse_frame(bytearray(wire[:3])) is None)
        buf.extend(wire[3:])
        parsed = parse_frame(buf)
        check(f"ws_roundtrip_{n}", parsed == (0x1, True, payload) and len(buf) == 0)

    check("speculative_formula", expected_speculative_ms(384) == 128 and expected_speculative_ms(352) == 96)

    # JSON receipt schema and Clock A/B separation
    sample_receipt = {
        "schema_version": 1, "kind": "arcane.realtime_multilingual_bench", "mode": "live", "ok": True,
        "config": {},
        "clock_a": {"commit_to_first_audio_delta_ms": [420.0, 390.0]},
        "clock_b": {"speech_end_to_first_audio_delta_ms": [410.0]},
        "stt_suite": {"silence_noise": [], "snr": [], "language_sweep": []},
    }
    check("receipt_schema_valid", validate_receipt(sample_receipt) == [], validate_receipt(sample_receipt))
    bad = json.loads(json.dumps(sample_receipt))
    bad["clock_b"]["commit_to_first_audio_delta_ms"] = [1.0]
    check("receipt_clocks_separated", bool(validate_receipt(bad)))

    # Stage breakdown keys contract
    check("stage_keys_defined", len(STAGE_LATENCY_KEYS) == 6 and STAGE_LATENCY_KEYS[-1] == "total_first_audio_ms")

    # Preliminary ok must be populated before validate_receipt on a live-shaped receipt, then merged.
    live_receipt = {
        "schema_version": 1, "kind": "arcane.realtime_multilingual_bench", "mode": "live", "ok": False,
        "config": {"target_ms": 500.0},
        "clock_a": {"commit_to_first_audio_delta_ms": [450.0, 410.0], "cold_ms": 450.0, "warm_mean_ms": 410.0,
                    "target_ms": 500.0, "cold_target_met": True, "warm_target_met": True},
        "clock_b": {"speech_end_to_first_audio_delta_ms": [430.0], "mean_ms": 430.0,
                    "target_ms": 500.0, "target_met": True},
        "stt_suite": {"silence_noise": [{"ok": True, "hallucination_free": True}],
                      "snr": [], "language_sweep": [], "hallucination_free_all": True},
    }
    finalize_receipt_ok(live_receipt, True)
    check("live_receipt_preliminary_ok_validated",
          live_receipt["ok"] is True and live_receipt["schema_errors"] == [], live_receipt.get("schema_errors"))
    broken_live = json.loads(json.dumps(live_receipt))
    broken_live["kind"] = "wrong.kind"
    finalize_receipt_ok(broken_live, True)
    check("live_receipt_schema_errors_merge_into_final_ok",
          broken_live["ok"] is False and bool(broken_live["schema_errors"]), broken_live["schema_errors"])

    # All-failed silence/noise HTTP rows are never hallucination-free and surface request errors.
    failed_silence = [
        {"ok": False, "hallucination_free": False, "case": "pure_silence", "language": "auto",
         "http_status": 500, "error": "server error"},
        {"ok": False, "hallucination_free": False, "case": "white_hiss_low", "language": "en",
         "http_status": None, "error": "TimeoutError"},
    ]
    hfa_failed, silence_errs = summarize_silence_noise(failed_silence)
    check("all_failed_silence_not_halluc_free_and_errors", hfa_failed is False and len(silence_errs) == 2,
          silence_errs)
    check("empty_silence_not_halluc_free", summarize_silence_noise([])[0] is False)
    hfa_mixed, mixed_errs = summarize_silence_noise([
        {"ok": True, "hallucination_free": True}, {"ok": True, "hallucination_free": False}])
    check("hallucinating_silence_blocks_all_free", hfa_mixed is False and mixed_errs == [])
    hfa_ok, ok_errs = summarize_silence_noise([{"ok": True, "hallucination_free": True}])
    check("clean_silence_is_halluc_free", hfa_ok is True and ok_errs == [])

    # IPv6 Host header bracketing (and ordinary IPv4/hostname unchanged).
    check("ipv6_host_header_bracketed", format_host_header("::1", 8080) == "[::1]:8080")
    check("ipv4_host_header_plain", format_host_header("127.0.0.1", 8080) == "127.0.0.1:8080")
    check("ipv6_host_header_already_bracketed", format_host_header("[::1]", 8080) == "[::1]:8080")

    # target_ms strict enforcement (Clock A cold/warm flags and Clock B mean/target).
    check("targets_met_strict_pass", latency_targets_met(live_receipt["clock_a"], live_receipt["clock_b"], 500.0))
    cold_slow = {**live_receipt["clock_a"], "cold_target_met": False}
    check("targets_strict_fail_slow_cold", not latency_targets_met(cold_slow, live_receipt["clock_b"], 500.0))
    warm_slow = {**live_receipt["clock_a"], "warm_target_met": False}
    check("targets_strict_fail_slow_warm", not latency_targets_met(warm_slow, live_receipt["clock_b"], 500.0))
    cb_slow = {**live_receipt["clock_b"], "target_met": False}
    check("targets_strict_fail_slow_clock_b", not latency_targets_met(live_receipt["clock_a"], cb_slow, 500.0))

    # GA vs P3A base session.update shapes for input transcription.
    ga_update = _base_session_update(24000, "Be brief.", "af_heart", "fr", None, protocol="ga")
    check("ga_base_session_update_nested_transcription",
          ga_update.get("audio", {}).get("input", {}).get("transcription") == {"language": "fr"}
          and "input_audio_transcription" not in ga_update, ga_update)
    p3a_update = _base_session_update(24000, "Be brief.", "af_heart", "fr", None, protocol="p3a")
    check("p3a_base_session_update_flat_transcription",
          p3a_update.get("input_audio_transcription") == {"language": "fr"} and "audio" not in p3a_update, p3a_update)

    # --- Benchmark P2 regressions (all offline via fakes/mocks) ---
    import contextlib
    import types
    import unittest.mock

    # 1. Barge-in: pre-cancel queued deltas are not post-cancel audio, and commit timer covers commit send.
    def _barge_conn_cls(extra_post_delta: bool):
        audio_ev = {
            "type": "response.audio.delta", "response_id": "r_b", "item_id": "i_b",
            "delta": base64.b64encode(b"\x00\x01" * 120).decode("ascii"),
        }

        class FakeRtConn:
            def __init__(self, url, *, timeout_s, token, origin):
                self._pending: list[tuple[float, dict]] = []
                self._step = 0

            def send(self, kind: str, **fields) -> None:
                if kind == "input_audio_buffer.commit":
                    time.sleep(0.02)  # commit/response.create send cost must fall inside commit timer
                elif kind == "response.cancel":
                    now = time.perf_counter()
                    # Received by reader thread 50 ms BEFORE cancel was sent, consumed from queue after.
                    self._pending.append((now - 0.05, dict(audio_ev)))
                    if extra_post_delta:
                        self._pending.append((now + 0.05, dict(audio_ev)))
                    self._pending.append((now + (0.06 if extra_post_delta else 0.0),
                                          {"type": "response.done", "response": {"id": "r_b", "status": "cancelled"}}))

            def next_event(self, timeout_s: float):
                if self._pending:
                    return self._pending.pop(0)
                now = time.perf_counter()
                if self._step == 0:
                    self._step += 1
                    return now, {"type": "session.created"}
                if self._step == 1:
                    self._step += 1
                    return now, {"type": "session.updated"}
                if self._step == 2:
                    self._step += 1
                    return now, dict(audio_ev)
                raise TimeoutError("fake guard window exhausted")

            def close(self) -> None:
                pass

        return FakeRtConn

    barge_args = types.SimpleNamespace(timeout_s=1.0, turn_timeout_s=2.0, instructions="brief",
                                       voice="af_heart", protocol="p3a", token="", origin="")
    for extra, expected_ok, expected_deltas in ((False, True, 0), (True, False, 1)):
        with unittest.mock.patch.dict(globals(), {"RtConn": _barge_conn_cls(extra)}):
            b_res = run_barge_in(barge_args, b"\x01\x00" * 480, 24000, "", "ws://127.0.0.1:9/v1/realtime")
        check(f"barge_in_pre_cancel_queued_audio_extra_{extra}",
              b_res["ok"] is expected_ok and b_res["post_cancel_audio_deltas"] == expected_deltas
              and b_res["post_cancel_audio_deltas_after_done"] == 0, b_res)
        check(f"barge_in_commit_timer_before_commit_{extra}",
              b_res["commit_to_first_audio_ms"] is not None and b_res["commit_to_first_audio_ms"] >= 12,
              b_res["commit_to_first_audio_ms"])

    # 2. --strict --only clock-a --turns 1 must not require a warm turn.
    one_turn_clock_a = {
        "commit_to_first_audio_delta_ms": [300.0], "cold_ms": 300.0, "warm_ms": [], "warm_mean_ms": None,
        "target_ms": 500.0, "cold_target_met": True, "warm_target_met": False, "warm_requested": False,
        "turns": [{"turn": 1, "kind": "cold", "ok": True, "commit_to_first_audio_delta_ms": 300.0}],
        "barge_in": {"ok": True},
    }
    check("clock_a_single_turn_strict_targets_met",
          latency_targets_met(one_turn_clock_a, {}, 500.0, "clock-a") is True)
    three_turn_slow_warm = {
        **one_turn_clock_a, "warm_requested": True, "warm_mean_ms": 600.0,
        "turns": [*one_turn_clock_a["turns"], {"turn": 2, "kind": "warm", "ok": True}],
    }
    check("clock_a_multi_turn_strict_requires_warm",
          latency_targets_met(three_turn_slow_warm, {}, 500.0, "clock-a") is False)
    for cli_turns, ca_fixture, expected_rc in ((1, one_turn_clock_a, 0), (3, three_turn_slow_warm, 1)):
        with unittest.mock.patch.dict(globals(), {"run_clock_a": lambda a, c, l, _f=ca_fixture: _f}), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = main(["--strict", "--only", "clock-a", "--turns", str(cli_turns), "--target-ms", "500"])
        check(f"strict_only_clock_a_turns_{cli_turns}_rc", rc == expected_rc, rc)

    # 3. Clock B response.done(status=completed) requires matching response.id.
    cb_args = types.SimpleNamespace(ws_url="ws://127.0.0.1:9/v1/realtime", silence_duration_ms=384,
                                   timeout_s=1.0, token="", origin="", turn_timeout_s=1.0,
                                   instructions="brief", voice="af_heart", protocol="p3a")

    def _cb_conn_cls(done_ev: dict):
        class FakeRtConn:
            def __init__(self, url, *, timeout_s, token, origin):
                self.q: queue.Queue = queue.Queue()
                now = time.perf_counter()
                for t_ev, ev in (
                    (now, {"type": "session.created"}),
                    (now, {"type": "session.updated"}),
                    (now, {"type": "input_audio_buffer.speech_stopped"}),
                    (now + 0.4, {"type": "response.audio.delta", "response_id": "resp_ok"}),
                    (now + 0.5, done_ev),
                ):
                    self.q.put((t_ev, ev))

            def send(self, kind: str, **fields) -> None:
                pass

            def next_event(self, timeout_s: float):
                try:
                    return self.q.get_nowait()
                except queue.Empty:
                    raise TimeoutError("Clock B did not accept response.done")

            def close(self) -> None:
                pass

        return FakeRtConn

    fake_now = [1000.0]
    with unittest.mock.patch.object(time, "perf_counter", lambda: fake_now[0]), \
            unittest.mock.patch.object(time, "sleep", lambda d: fake_now.__setitem__(0, fake_now[0] + max(d, 0.0))):
        for done_ev, should_pass in (
            ({"type": "response.done", "response": {"id": "resp_ok", "status": "completed"}}, True),
            ({"type": "response.done", "response": {"status": "completed"}}, False),
            ({"type": "response.done", "response": {"id": "resp_other", "status": "completed"}}, False),
        ):
            with unittest.mock.patch.dict(globals(), {"RtConn": _cb_conn_cls(done_ev)}):
                try:
                    cb_run = run_clock_b_once(cb_args, b"\x01\x00" * 1600, 16000, "", 0)
                    cb_accepted = bool(cb_run["ok"] and cb_run["done_status"] == "completed")
                except TimeoutError:
                    cb_accepted = False
            check(f"clock_b_done_id_check_{done_ev['response'].get('id', 'missing')}", cb_accepted is should_pass)

    # 4. Silence gate strict JSON object with string 'text'.
    for status, raw, exp_ok in (
        (200, b"", False),
        (200, b"{}", False),
        (200, b'{"error": "failed"}', False),
        (200, b'{"text": null}', False),
        (200, b"plain text", False),
        (200, b'{"text": ""}', True),
        (500, b'{"error": "boom"}', False),
    ):
        with unittest.mock.patch.dict(globals(), {"http_request": lambda *a, _s=status, _r=raw, **k: (_s, _r, {}, 1.0)}):
            t_res = post_transcription("http://127.0.0.1:9", wav, "auto", 1.0)
        check(f"post_transcription_strict_json_{status}_{raw[:16]!r}",
              t_res["ok"] is exp_ok and (not exp_ok or isinstance(t_res["transcript"], str)), t_res)

    silence_args = types.SimpleNamespace(
        silence_languages="auto", hiss_rms=0.002, voice_url="http://127.0.0.1:9", token="", stt_timeout_s=1.0,
        audio_dir="", language_sweep="", voice="af_heart")
    for bad_raw in (b"", b"{}", b'{"error": "failed"}'):
        with unittest.mock.patch.dict(globals(), {"http_request": lambda *a, _r=bad_raw, **k: (200, _r, {}, 1.0)}):
            stt_bad = run_stt_suite(silence_args)
            hfa_bad, errs_bad = summarize_silence_noise(stt_bad["silence_noise"])
            with contextlib.redirect_stdout(io.StringIO()):
                rc_stt = main(["--only", "stt", "--silence-languages", "auto", "--language-sweep", ""])
        check(f"silence_bad_json_rows_fail_{bad_raw!r}",
              hfa_bad is False and stt_bad["hallucination_free_all"] is False and len(errs_bad) == 4
              and all(r["ok"] is False and r["hallucination_free"] is False for r in stt_bad["silence_noise"]),
              (stt_bad["silence_noise"], errs_bad))
        check(f"silence_bad_json_main_errors_rc_{bad_raw!r}", rc_stt != 0 and hfa_bad is False, rc_stt)

    return {
        "mode": "self-test", "passed": len(checks), "failed": 0, "checks": checks,
    }


# -----------------------------------------------------------------------------------------------------------
# Entry point


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true", help="run offline self-tests (no server/GPU needed) and exit")
    p.add_argument("--out", help="write JSON receipt to this path (also printed summary on stdout)")
    p.add_argument("--base-url", default="http://127.0.0.1:8080", help="HTTP base URL of universal_server (or arcane-voice)")
    p.add_argument("--voice-url", default="", help="HTTP base URL for STT/TTS HTTP endpoints (defaults to --base-url)")
    p.add_argument("--ws-url", default="", help="explicit ws://.../v1/realtime URL (overrides --base-url)")
    p.add_argument("--model", default="", help="optional ?model= query for /v1/realtime")
    p.add_argument("--protocol", choices=["p3a", "ga"], default="p3a", help="Realtime wire dialect (default p3a)")
    p.add_argument("--token", default=os.environ.get("ARCANE_STUDIO_TOKEN", ""), help="Bearer token (or ARCANE_STUDIO_TOKEN)")
    p.add_argument("--origin", default="", help="optional Origin header for WS handshake")
    p.add_argument("--voice", default="af_heart")
    p.add_argument("--realtime-language", default="", help="session input_audio_transcription.language (empty = omit)")
    p.add_argument("--instructions", default="Answer briefly in one short sentence, in the language of the user.")
    p.add_argument("--turns", type=int, default=3, help="Clock A turns: turn 1 cold + turns 2..N warm KP (default 3)")
    p.add_argument("--clock-b-runs", type=int, default=2, help="Clock B VAD runs (default 2)")
    p.add_argument("--silence-duration-ms", type=int, default=384, help="VAD silence_duration_ms for Clock B (default 384)")
    p.add_argument("--audio-dir", default="", help="directory of .wav clips (optional; enables clean/SNR STT rows)")
    p.add_argument("--language-sweep", default=LANGUAGES_DEFAULT)
    p.add_argument("--silence-languages", default="auto,en")
    p.add_argument("--hiss-rms", type=float, default=0.002, help="RMS (full-scale fraction) of low hiss tests")
    p.add_argument("--timeout-s", type=float, default=30.0, help="session/handshake/event timeout seconds")
    p.add_argument("--turn-timeout-s", type=float, default=120.0, help="per-turn total deadline seconds")
    p.add_argument("--stt-timeout-s", type=float, default=60.0, help="HTTP transcription timeout seconds")
    p.add_argument("--target-ms", type=float, default=500.0, help="latency target in ms (reported, not enforced unless --strict)")
    p.add_argument("--only", choices=["all", "clock-a", "clock-b", "stt"], default="all")
    p.add_argument("--strict", action="store_true", help="exit non-zero if targets, barge-in or hallucination checks fail")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.voice_url = args.voice_url or args.base_url
    if args.turns < 1:
        raise SystemExit("--turns must be >= 1")

    if args.self_test:
        receipt = {
            "schema_version": 1, "kind": "arcane.realtime_multilingual_bench", "mode": "self-test",
            "started_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(), "config": {},
            "clock_a": {"commit_to_first_audio_delta_ms": []},
            "clock_b": {"speech_end_to_first_audio_delta_ms": []},
            "stt_suite": {"silence_noise": [], "snr": [], "language_sweep": []},
        }
        try:
            receipt["self_test"] = run_self_test()
            preliminary_ok = True
        except Exception as exc:
            receipt["self_test"] = {"error": f"{type(exc).__name__}: {exc}"}
            preliminary_ok = False
        finalize_receipt_ok(receipt, preliminary_ok)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {"mode": "self-test", "ok": receipt["ok"],
                   "passed": receipt.get("self_test", {}).get("passed", 0)}
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if receipt["ok"] else 1

    started = time.perf_counter()
    receipt = {
        "schema_version": 1, "kind": "arcane.realtime_multilingual_bench", "mode": "live",
        "started_utc": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
        "config": {"base_url": args.base_url, "voice_url": args.voice_url, "protocol": args.protocol,
                   "turns": args.turns, "silence_duration_ms": args.silence_duration_ms,
                   "speculative_silence_ms_expected": expected_speculative_ms(args.silence_duration_ms),
                   "realtime_language": args.realtime_language, "target_ms": args.target_ms},
        "clock_a": {"commit_to_first_audio_delta_ms": []},
        "clock_b": {"speech_end_to_first_audio_delta_ms": []},
        "stt_suite": {"silence_noise": [], "snr": [], "language_sweep": []},
    }
    errors: list[str] = []
    try:
        clips_for_rt = []
        if args.audio_dir:
            discovered = discover_clips(args.audio_dir, max_per_lang=1)
            clips_for_rt = [c for lst in discovered.values() for c in lst]
        if args.only in ("all", "clock-a"):
            try:
                receipt["clock_a"] = run_clock_a(args, clips_for_rt, args.realtime_language)
            except Exception as exc:
                receipt["clock_a"] = {"commit_to_first_audio_delta_ms": [], "error": f"{type(exc).__name__}: {exc}"}
                errors.append(f"clock_a: {type(exc).__name__}: {exc}")
        if args.only in ("all", "clock-b"):
            try:
                receipt["clock_b"] = run_clock_b(args, clips_for_rt, args.realtime_language)
            except Exception as exc:
                receipt["clock_b"] = {"speech_end_to_first_audio_delta_ms": [], "error": f"{type(exc).__name__}: {exc}"}
                errors.append(f"clock_b: {type(exc).__name__}: {exc}")
        if args.only in ("all", "stt"):
            try:
                receipt["stt_suite"] = run_stt_suite(args)
            except Exception as exc:
                receipt["stt_suite"] = {"silence_noise": [], "snr": [], "language_sweep": [],
                                        "error": f"{type(exc).__name__}: {exc}"}
                errors.append(f"stt_suite: {type(exc).__name__}: {exc}")
    finally:
        receipt["elapsed_s"] = round(time.perf_counter() - started, 3)
        ca = receipt.get("clock_a") or {}
        cb = receipt.get("clock_b") or {}
        stt = receipt.get("stt_suite") or {}
        # Failed silence/noise HTTP requests fail the run, not just the rate of empty transcripts.
        _, silence_req_errors = summarize_silence_noise(stt.get("silence_noise") or [])
        for err in silence_req_errors:
            if err not in errors:
                errors.append(err)
        receipt["errors"] = errors
        quality_ok = True
        if args.only in ("all", "clock-a"):
            quality_ok = quality_ok and bool(ca.get("turns")) and all(t.get("ok") for t in ca.get("turns", []))
            quality_ok = quality_ok and bool((ca.get("barge_in") or {}).get("ok"))
        if args.only in ("all", "clock-b"):
            quality_ok = quality_ok and bool(cb.get("runs")) and all(r.get("ok") for r in cb.get("runs", []))
        if args.only in ("all", "stt") and "hallucination_free_all" in stt:
            quality_ok = quality_ok and bool(stt.get("hallucination_free_all"))
        preliminary_ok = quality_ok and not errors
        if args.strict:
            preliminary_ok = preliminary_ok and latency_targets_met(ca, cb, args.target_ms, args.only)
        finalize_receipt_ok(receipt, preliminary_ok)
        receipt["functional_ok"] = bool(quality_ok and not errors and not receipt["schema_errors"])
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "ok": receipt["ok"], "functional_ok": receipt["functional_ok"], "elapsed_s": receipt["elapsed_s"],
        "clock_a_commit_to_first_audio_delta_ms": ca.get("commit_to_first_audio_delta_ms"),
        "clock_a_cold_ms": ca.get("cold_ms"), "clock_a_warm_mean_ms": ca.get("warm_mean_ms"),
        "barge_in": {k: (ca.get("barge_in") or {}).get(k) for k in
                     ("cancel_to_response_done_cancelled_ms", "post_cancel_audio_deltas", "done_status")},
        "clock_b_speech_end_to_first_audio_delta_ms": cb.get("speech_end_to_first_audio_delta_ms"),
        "stt_hallucination_free_all": stt.get("hallucination_free_all"),
        "accepted_languages": stt.get("accepted_languages"),
        "errors": errors, "out": args.out,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.strict and not receipt["ok"]:
        return 1
    # Harness/HTTP request failures exit non-zero; unmet latency targets exit non-zero only under --strict.
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
