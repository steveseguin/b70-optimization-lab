#!/usr/bin/env python3
"""Arcane speech-to-text helper: an OpenAI-compatible ``/v1/audio/transcriptions`` micro-server for XPU/CPU.

Zero extra dependencies beyond the Hugging Face stack it serves: ``torch``/``transformers`` (and ``numpy``)
are imported lazily, so ``--help`` and ``--self-test`` run under a plain system ``python3``. The managed
``--audio-helper asr[:<model>]`` mode of ``universal_server.py`` spawns this script on a loopback port and
waits for ``GET /health`` to report ``"ready"``.

Audio arrives as ``multipart/form-data`` (``file``, optional ``language`` and ``response_format``). A 16 kHz
mono PCM16 WAV is decoded with the stdlib ``wave`` module; anything else goes through
``ffmpeg -f s16le`` (no shell, pipe-only protocols, 120 s timeout). Clips longer than 30 s are split into
at most-30 s windows whose cut points snap to the quietest 20 ms frame near each boundary, so long voice
notes transcribe completely instead of being truncated at Whisper's 30 s input. Model forwards are
serialized behind one lock; decoding runs concurrently.

Supported model families: Whisper (``openai/whisper-*``) and Qwen3-ASR (``Qwen/Qwen3-ASR-*``).
"""
from __future__ import annotations

import argparse
import array
import email.message
import email.utils
import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as _ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 30 * SAMPLE_RATE          # Whisper's fixed 30 s receptive field
SNAP_SAMPLES = 3 * SAMPLE_RATE // 2         # look +-1.5 s around each nominal cut for a quiet frame
FRAME_SAMPLES = SAMPLE_RATE // 50           # 20 ms energy frames
MAX_BODY_BYTES = 32 * 1024 * 1024 + 65536   # 32 MiB audio + multipart framing headroom
DEFAULT_MAX_AUDIO_SECONDS = 2 * 3600        # decoded-PCM cap (host-memory guard for long compressed clips)
FFMPEG_TIMEOUT = 120
_FFMPEG_STDERR_LIMIT = 64 * 1024
_FFMPEG_AUDIO_FORMAT_WHITELIST = "wav,mp3,ogg,flac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac"
_ACTIVE_FFMPEG_LOCK = threading.Lock()
_ACTIVE_FFMPEG: set[subprocess.Popen[bytes]] = set()
RESPONSE_FORMATS = ("json", "text", "verbose_json")
TRANSCRIPTION_PATHS = ("/v1/audio/transcriptions", "/audio/transcriptions")
DEFAULT_MODEL = "openai/whisper-tiny.en"
MODEL_ALIASES = {
    "whisper-tiny.en": "openai/whisper-tiny.en",
    "whisper-base.en": "openai/whisper-base.en",
    "whisper-small": "openai/whisper-small",
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
}
DTYPES = ("auto", "fp16", "bf16", "fp32")


class AudioError(ValueError):
    """A client-side problem with the request; reported as an HTTP error (400 unless ``status`` says otherwise)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def resolve_model(spec: str) -> str:
    """Short alias -> Hugging Face ID; an existing local directory -> its absolute path; else unchanged."""
    spec = (spec or "").strip() or DEFAULT_MODEL
    alias = MODEL_ALIASES.get(spec.lower())
    if alias:
        return alias
    path = Path(spec).expanduser()
    if path.is_dir():
        return str(path.resolve())
    return spec


def _numpy() -> Any:
    try:
        import numpy  # type: ignore
    except ImportError:
        return None
    return numpy


# -- audio decoding ---------------------------------------------------------------------------------------
def pcm16_to_float32(raw: bytes) -> Sequence[float]:
    """Little-endian signed 16-bit PCM -> float32 samples in [-1, 1) (numpy array, or array('f') without numpy)."""
    raw = raw[: len(raw) // 2 * 2]
    np = _numpy()
    if np is not None:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return array.array("f", [s / 32768.0 for s in samples])


def _wav_16k_mono_pcm16(data: bytes, max_seconds: float = DEFAULT_MAX_AUDIO_SECONDS) -> bytes | None:
    """Raw PCM16 frames of a 16 kHz mono PCM16 WAV, or None when ffmpeg must resample/convert it."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(data)) as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != \
                    (SAMPLE_RATE, 1, 2, "NONE"):
                return None
            nframes = wav.getnframes()
            if nframes > max_seconds * SAMPLE_RATE:
                raise AudioError(f"Audio is longer than {max_seconds:g} s", status=413)
            return wav.readframes(nframes)
    except AudioError:
        raise
    except (wave.Error, EOFError, ValueError, OSError):
        return None


def _reap_all_ffmpeg() -> None:
    with _ACTIVE_FFMPEG_LOCK:
        procs = list(_ACTIVE_FFMPEG)
    for proc in procs:
        try:
            proc.kill()
        except OSError:
            pass


def ffmpeg_pcm16(data: bytes, ffmpeg: str | None = None,
                 max_seconds: float = DEFAULT_MAX_AUDIO_SECONDS) -> bytes:
    """Any container/codec ffmpeg understands -> bounded 16 kHz mono s16le via pipes only."""
    ffmpeg = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioError("Audio is not 16 kHz mono PCM16 WAV and ffmpeg is not on PATH to convert it")
    max_bytes = max(2, int(max_seconds * SAMPLE_RATE) * 2)
    try:
        proc = subprocess.Popen(
            [ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
             "-format_whitelist", _FFMPEG_AUDIO_FORMAT_WHITELIST,
             "-i", "pipe:0", "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "s16le", "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False,
        )
    except OSError as exc:
        raise AudioError(f"ffmpeg could not be run: {exc}", status=500) from exc
    with _ACTIVE_FFMPEG_LOCK:
        _ACTIVE_FFMPEG.add(proc)
    stderr_tail = bytearray()

    def _feed_stdin() -> None:
        assert proc.stdin is not None
        try:
            mv = memoryview(data)
            off = 0
            while off < len(mv):
                proc.stdin.write(mv[off: off + 65536])
                off += 65536
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            # Keep reading through EOF even after the diagnostic buffer fills.
            with proc.stderr:
                while chunk := proc.stderr.read(_FFMPEG_STDERR_LIMIT):
                    stderr_tail.extend(chunk)
                    del stderr_tail[:-_FFMPEG_STDERR_LIMIT]
        except OSError:
            pass

    t_in = threading.Thread(target=_feed_stdin, daemon=True)
    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_in.start()
    t_err.start()
    chunks: list[bytes] = []
    total = 0
    over_cap = False
    timed_out = False
    timer = threading.Timer(FFMPEG_TIMEOUT, lambda: (setattr(proc, "_arcane_timed_out", True), proc.kill()))
    timer.daemon = True
    timer.start()
    try:
        assert proc.stdout is not None
        while True:
            piece = proc.stdout.read(65536)
            if not piece:
                break
            total += len(piece)
            if total > max_bytes:
                over_cap = True
                proc.kill()
                break
            chunks.append(piece)
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        proc.wait(timeout=5)
    finally:
        timer.cancel()
        with _ACTIVE_FFMPEG_LOCK:
            _ACTIVE_FFMPEG.discard(proc)
        if proc.stdout is not None:
            proc.stdout.close()
        t_in.join(timeout=2)
        t_err.join(timeout=2)
    if timed_out or getattr(proc, "_arcane_timed_out", False):
        raise AudioError(f"ffmpeg timed out after {FFMPEG_TIMEOUT}s decoding the audio")
    if over_cap:
        raise AudioError(f"Audio is longer than {max_seconds:g} s", status=413)
    out = b"".join(chunks)
    if proc.returncode != 0 or not out:
        detail = stderr_tail.decode("utf-8", errors="replace").strip().splitlines()
        raise AudioError("Unsupported or unreadable audio" + (f": {detail[-1][:200]}" if detail else ""))
    return out


def decode_audio(data: bytes, max_seconds: float = DEFAULT_MAX_AUDIO_SECONDS) -> Sequence[float]:
    """Uploaded bytes -> 16 kHz mono float32 samples (stdlib WAV fast path, ffmpeg otherwise)."""
    if not data:
        raise AudioError("The uploaded audio file is empty")
    raw = _wav_16k_mono_pcm16(data, max_seconds=max_seconds)
    if raw is None:
        raw = ffmpeg_pcm16(data, max_seconds=max_seconds)
    if len(raw) // 2 > max_seconds * SAMPLE_RATE:
        raise AudioError(f"Audio is longer than {max_seconds:g} s", status=413)
    return pcm16_to_float32(raw)


# -- >30 s windowing ----------------------------------------------------------------------------------------
def _quietest_cut(samples: Sequence[float], lo: int, hi: int, nominal: int, frame: int) -> int:
    """Centre of the lowest-energy frame in [lo, hi) (ties -> nearest the nominal cut)."""
    count = (hi - lo) // frame
    if count <= 0:
        return min(max(nominal, lo), hi)
    np = _numpy()
    segment = samples[lo: lo + count * frame]
    if np is not None and hasattr(segment, "reshape"):
        energies = (np.asarray(segment, dtype=np.float64).reshape(count, frame) ** 2).sum(axis=1).tolist()
    else:
        energies = [sum(x * x for x in segment[k * frame:(k + 1) * frame]) for k in range(count)]
    best = min(range(count), key=lambda k: (energies[k], abs(lo + k * frame + frame // 2 - nominal)))
    return lo + best * frame + frame // 2


def window_bounds(samples: Sequence[float], window: int = WINDOW_SAMPLES, snap: int = SNAP_SAMPLES,
                  frame: int = FRAME_SAMPLES) -> list[tuple[int, int]]:
    """Split into ceil(n / window) near-equal windows, each <= ``window`` samples, covering every sample.

    Each cut starts at the equal-split point and moves to the quietest ``frame`` within +-``snap`` samples,
    clamped so that no window exceeds ``window`` and the remainder still fits the remaining windows.
    """
    total = len(samples)
    if total <= window:
        return [(0, total)]
    count = -(-total // window)
    bounds, start = [], 0
    for i in range(1, count):
        nominal = (i * total + count // 2) // count
        lo = max(start + 1, nominal - snap, total - (count - i) * window)
        hi = min(start + window, nominal + snap)
        cut = _quietest_cut(samples, lo, hi, nominal, frame) if hi > lo else nominal
        cut = min(max(cut, lo), start + window)
        bounds.append((start, cut))
        start = cut
    bounds.append((start, total))
    return bounds


# -- multipart/form-data --------------------------------------------------------------------------------------
def _header_params(header: str, value: str) -> email.message.Message:
    message = email.message.Message()
    message[header] = value
    return message


def parse_multipart(body: bytes, content_type: str) -> dict[str, tuple[bytes, str | None]]:
    """``multipart/form-data`` -> {field name: (raw bytes, filename or None)}; binary-safe, no cgi/email body parsing."""
    ctype = _header_params("Content-Type", content_type or "")
    boundary = ctype.get_param("boundary")
    if ctype.get_content_type() != "multipart/form-data" or not isinstance(boundary, str) or not boundary:
        raise AudioError("Expected multipart/form-data with a boundary")
    delimiter = b"\r\n--" + boundary.encode("latin-1")
    pieces = (b"\r\n" + body).split(delimiter)
    fields: dict[str, tuple[bytes, str | None]] = {}
    closed = False
    for piece in pieces[1:]:
        if piece.startswith(b"--"):
            closed = True
            break
        piece = piece.lstrip(b" \t")
        if not piece.startswith(b"\r\n"):
            raise AudioError("Malformed multipart body")
        head, sep, content = piece[2:].partition(b"\r\n\r\n")
        if not sep:
            raise AudioError("Malformed multipart part headers")
        name = filename = None
        for line in head.split(b"\r\n"):
            key, _, value = line.decode("latin-1").partition(":")
            if key.strip().lower() == "content-disposition":
                disposition = _header_params("Content-Disposition", value.strip())
                raw_name = disposition.get_param("name", header="content-disposition")
                name = email.utils.collapse_rfc2231_value(raw_name) if raw_name else None
                filename = disposition.get_filename()
        if name and name not in fields:
            fields[name] = (content, filename)
    if not closed:
        raise AudioError("Malformed multipart body (no closing boundary)")
    return fields


# -- transcription backends -----------------------------------------------------------------------------------
class DummyTranscriber:
    """Offline backend for --self-test and unit tests: one deterministic string per window."""

    name, device = "dummy", "cpu"

    def __init__(self) -> None:
        self.calls: list[tuple[list[int], str | None]] = []

    def transcribe(self, chunks: list[Sequence[float]], language: str | None = None) -> list[str]:
        self.calls.append(([len(c) for c in chunks], language))
        return [f"w{len(self.calls)}.{i}:{len(c)}" for i, c in enumerate(chunks)]


def resolve_device(device: str, card: int, torch: Any) -> str:
    xpu = getattr(torch, "xpu", None)
    if device == "auto":
        if xpu is not None and xpu.is_available():
            device = "xpu"
        elif torch.cuda.is_available():
            return "cuda:0"
        else:
            return "cpu"
    if device == "xpu":
        if xpu is None or not xpu.is_available():
            raise RuntimeError("--device xpu requested but torch.xpu is not available")
        if card < 0 or card >= xpu.device_count():
            raise RuntimeError(f"XPU card {card} is not visible (torch.xpu.device_count() = {xpu.device_count()}); "
                               "set --card or ARCANE_AUDIO_HELPER_CARD")
        return f"xpu:{card}"
    return device


class HFTranscriber:
    """Whisper / Qwen3-ASR through ``transformers`` on one torch device; callers serialize ``transcribe``."""

    def __init__(self, model: str, device: str = "auto", card: int = 0, dtype: str = "auto",
                 batch: int = 8) -> None:
        import torch  # noqa: PLC0415  (lazy: --help/--self-test never import torch)
        import transformers  # noqa: PLC0415

        self.torch, self.name = torch, model
        self.device = resolve_device(device, card, torch)
        if dtype == "auto":
            dtype = "fp32" if self.device == "cpu" else "fp16"
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self.batch = max(1, batch)
        config = transformers.AutoConfig.from_pretrained(model)
        self.kind = getattr(config, "model_type", "")
        classes = {"whisper": "WhisperForConditionalGeneration", "qwen3_asr": "Qwen3ASRForConditionalGeneration"}
        if self.kind not in classes:
            raise RuntimeError(f"Unsupported ASR model type {self.kind!r} for {model} "
                               f"(supported: {', '.join(sorted(classes))})")
        self.processor = transformers.AutoProcessor.from_pretrained(model)
        model_cls = getattr(transformers, classes[self.kind])
        self.model = model_cls.from_pretrained(model, dtype=self.dtype).to(self.device).eval()
        generation = getattr(self.model, "generation_config", None)
        self.multilingual = bool(getattr(generation, "is_multilingual", False))

    def warmup(self) -> None:
        """One second of near-silence so the first real request does not pay kernel JIT / allocator setup."""
        np = _numpy()
        self.transcribe([np.full(SAMPLE_RATE, 1e-4, dtype=np.float32)])

    def transcribe(self, chunks: list[Sequence[float]], language: str | None = None) -> list[str]:
        np = _numpy()
        arrays = [np.asarray(chunk, dtype=np.float32) for chunk in chunks]
        if self.kind == "whisper":
            out: list[str] = []
            for i in range(0, len(arrays), self.batch):
                out.extend(self._whisper(arrays[i:i + self.batch], language))
            return out
        # Decoder-only prompts differ in length per clip; one clip per generate() avoids padding questions.
        return [self._qwen3_asr(a, language) for a in arrays]

    def _whisper(self, arrays: list[Any], language: str | None) -> list[str]:
        torch = self.torch
        features = self.processor(arrays, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        kwargs: dict[str, Any] = {}
        if self.multilingual:
            kwargs["task"] = "transcribe"
            if language:
                kwargs["language"] = language
        with torch.inference_mode():
            ids = self.model.generate(input_features=features.to(self.device, self.dtype), **kwargs)
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]

    def _qwen3_asr(self, audio: Any, language: str | None) -> str:
        torch = self.torch
        inputs = self.processor.apply_transcription_request(audio=[audio], language=language or None)
        inputs = inputs.to(self.device)
        for key, value in list(inputs.items()):
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                inputs[key] = value.to(self.dtype)
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
        generated = ids[0, inputs["input_ids"].shape[1]:]
        return str(self.processor.decode(generated, return_format="transcription_only")).strip()


def _has_signal(chunk: Sequence[float]) -> bool:
    any_method = getattr(chunk, "any", None)
    return bool(any_method()) if callable(any_method) else any(chunk)


# -- HTTP server ------------------------------------------------------------------------------------------------
class HelperState:
    def __init__(self, model: str, device: str, transcriber: Any = None,
                 max_audio_seconds: float = DEFAULT_MAX_AUDIO_SECONDS) -> None:
        self.model, self.device, self.transcriber = model, device, transcriber
        self.max_audio_seconds = max_audio_seconds
        self.ready = threading.Event()
        self.error: str | None = None
        self.infer_lock = threading.Lock()
        self.count_lock = threading.Lock()
        self.requests = 0
        if transcriber is not None:
            self.ready.set()

    def transcribe(self, samples: Sequence[float], language: str | None) -> tuple[str, list[dict]]:
        bounds = window_bounds(samples)
        chunks = [samples[a:b] for a, b in bounds]
        # Exact digital silence never reaches the model (Whisper hallucinates short phrases on it).
        live = [i for i, chunk in enumerate(chunks) if _has_signal(chunk)]
        texts = [""] * len(chunks)
        if live:
            with self.infer_lock:
                results = self.transcriber.transcribe([chunks[i] for i in live], language)
            for i, text in zip(live, results):
                texts[i] = str(text).strip()
        segments = [{"id": i, "start": round(a / SAMPLE_RATE, 3), "end": round(b / SAMPLE_RATE, 3), "text": t}
                    for i, ((a, b), t) in enumerate(zip(bounds, texts))]
        with self.count_lock:
            self.requests += 1
        return " ".join(t for t in texts if t), segments


class Handler(BaseHTTPRequestHandler):
    server_version = "ArcaneAudioHelper/1.0"
    protocol_version = "HTTP/1.1"
    timeout = 60.0
    state: HelperState
    quiet = False

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002  (base-class signature)
        if not self.quiet:
            sys.stderr.write(f"[audio-helper] {self.address_string()} {format % args}\n")

    def _send(self, status: int, body: bytes, ctype: str, close: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict, close: bool = False) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json", close)

    def _error(self, status: int, message: str, close: bool = False) -> None:
        kind = "invalid_request_error" if status < 500 else "server_error"
        self._json(status, {"error": {"message": message, "type": kind}}, close)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        state = self.state
        if path in ("/health", "/v1/health"):
            status = "ready" if state.ready.is_set() else ("error" if state.error else "loading")
            payload = {"status": status, "model": state.model, "device": state.device, "requests": state.requests}
            if state.error:
                payload["error"] = state.error
            self._json(200 if status == "ready" else 503, payload)
        elif path in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [{"id": state.model, "object": "model",
                                                         "owned_by": "arcane-audio-helper"}]})
        else:
            self._error(404, f"Unknown path {path}")

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in TRANSCRIPTION_PATHS:
            self._error(404, f"Unknown path {path}", close=True)
            return
        if self.headers.get("Transfer-Encoding") is not None:
            self._error(501, "Transfer-Encoding is not supported; send Content-Length", close=True)
            return
        cl_headers = self.headers.get_all("Content-Length") or []
        if not cl_headers:
            self._error(411, "Content-Length is required", close=True)
            return
        if len(cl_headers) > 1:
            self._error(400, "Duplicate Content-Length header", close=True)
            return
        raw_cl = cl_headers[0].strip()
        if not raw_cl or not raw_cl.isascii() or not raw_cl.isdigit():
            self._error(411, "Content-Length must be a non-negative integer", close=True)
            return
        if len(raw_cl) > 12:
            self._error(413, "Request body exceeds 32 MiB", close=True)
            return
        length = int(raw_cl)
        if length > MAX_BODY_BYTES:
            self._error(413, "Request body exceeds 32 MiB", close=True)
            return
        try:
            body = self.rfile.read(length)
        except (TimeoutError, OSError):
            self._error(408, "Timed out reading request body", close=True)
            return
        if len(body) != length:
            self._error(400, "Request body was truncated", close=True)
            return
        state = self.state
        if not state.ready.is_set():
            self._error(503, "Model is still loading" if not state.error else f"Model failed to load: {state.error}")
            return
        try:
            fields = parse_multipart(body, self.headers.get("Content-Type", ""))
            if "file" not in fields:
                raise AudioError("Missing multipart field 'file'")
            fmt = fields.get("response_format", (b"json", None))[0].decode("utf-8", "replace").strip() or "json"
            if fmt not in RESPONSE_FORMATS:
                raise AudioError("response_format must be one of " + ", ".join(RESPONSE_FORMATS))
            language = fields.get("language", (b"", None))[0].decode("utf-8", "replace").strip() or None
            samples = decode_audio(fields["file"][0], state.max_audio_seconds)
            started = time.perf_counter()
            text, segments = state.transcribe(samples, language)
            elapsed = time.perf_counter() - started
        except AudioError as exc:
            self._error(exc.status, str(exc))
            return
        except Exception as exc:  # noqa: BLE001  (a model/runtime failure is a 500, never a dropped socket)
            self._error(500, f"Transcription failed: {type(exc).__name__}: {exc}")
            return
        if fmt == "text":
            self._send(200, (text + "\n").encode("utf-8"), "text/plain; charset=utf-8")
        elif fmt == "verbose_json":
            self._json(200, {"task": "transcribe", "language": language or "", "text": text,
                             "duration": round(len(samples) / SAMPLE_RATE, 3), "segments": segments,
                             "x_arcane": {"model": state.model, "device": state.device,
                                          "windows": len(segments), "transcribe_s": round(elapsed, 4)}})
        else:
            self._json(200, {"text": text})


class ThreadingHTTPServer(_ThreadingHTTPServer):
    request_queue_size = 256


def make_server(host: str, port: int, state: HelperState, quiet: bool = False) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"state": state, "quiet": quiet})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


# -- self-test --------------------------------------------------------------------------------------------------
def _wav(samples: Sequence[int], rate: int = SAMPLE_RATE, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        pcm = array.array("h", samples)
        if sys.byteorder != "little":
            pcm.byteswap()
        out.writeframes(pcm.tobytes())
    return buf.getvalue()


def _multipart(fields: dict[str, str], data: bytes, boundary: str = "arcane-selftest") -> tuple[bytes, str]:
    body = io.BytesIO()
    for name, value in fields.items():
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
    body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
               "Content-Type: audio/wav\r\n\r\n".encode())
    body.write(data + f"\r\n--{boundary}--\r\n".encode())
    return body.getvalue(), f"multipart/form-data; boundary={boundary}"


def self_test() -> int:
    import http.client

    checks = 0

    def check(condition: bool, label: str) -> None:
        nonlocal checks
        if not condition:
            raise AssertionError(f"self-test failed: {label}")
        checks += 1

    # 1. Aliases and multipart parsing (binary payload containing CRLFs and a near-boundary).
    check(resolve_model("whisper-tiny.en") == "openai/whisper-tiny.en", "alias whisper-tiny.en")
    check(resolve_model("QWEN3-ASR-0.6B") == "Qwen/Qwen3-ASR-0.6B", "alias qwen3-asr-0.6b")
    check(resolve_model("org/custom-asr") == "org/custom-asr", "hub id passthrough")
    payload = b"\x00\r\n--arcane-selftes\r\n\r\nRIFF\xff"
    body, ctype = _multipart({"language": "en", "response_format": "text"}, payload)
    fields = parse_multipart(body, ctype)
    check(fields["file"] == (payload, "clip.wav"), "multipart binary file field")
    check(fields["language"][0] == b"en" and fields["response_format"][0] == b"text", "multipart text fields")
    for bad in ((body, "application/json"), (body[:-12], ctype)):
        try:
            parse_multipart(*bad)
        except AudioError:
            checks += 1
        else:
            raise AssertionError("self-test failed: malformed multipart accepted")

    # 2. 16 kHz mono PCM16 WAV -> float32 via stdlib wave.
    decoded = decode_audio(_wav([0, 16384, -32768, 32767]))
    check([round(float(x), 5) for x in decoded] == [0.0, 0.5, -1.0, round(32767 / 32768, 5)], "pcm16 -> float32")

    # 3. ffmpeg fallback: 8 kHz stereo WAV -> 16 kHz mono s16le.
    if shutil.which("ffmpeg"):
        tone = [int(8000 * math.sin(2 * math.pi * 440 * n / 8000)) for n in range(8000) for _ in range(2)]
        resampled = decode_audio(_wav(tone, rate=8000, channels=2))
        check(abs(len(resampled) - SAMPLE_RATE) <= 64, f"ffmpeg resample length {len(resampled)}")
        try:
            decode_audio(b"definitely not audio")
        except AudioError:
            checks += 1
        else:
            raise AssertionError("self-test failed: garbage audio accepted")
    else:
        print("SKIPPED ffmpeg decode check (ffmpeg not on PATH)", flush=True)

    # 4. >30 s windowing: complete coverage, every window <= 30 s, cuts snap to silence.
    loud = array.array("f", [0.5, -0.5]) * (SAMPLE_RATE * 65 // 2)
    bounds = window_bounds(loud)
    check(len(bounds) == 3 and bounds[0][0] == 0 and bounds[-1][1] == len(loud), "65 s -> 3 windows, full coverage")
    check(all(b - a <= WINDOW_SAMPLES and a < b for a, b in bounds), "windows <= 30 s")
    check(all(bounds[i][1] == bounds[i + 1][0] for i in range(len(bounds) - 1)), "windows contiguous")
    def fifty_seconds(silence_at: float) -> Any:
        clip = array.array("f", [0.5, -0.5]) * (SAMPLE_RATE * 50 // 2)
        first = int(silence_at * SAMPLE_RATE)
        for k in range(first, first + SAMPLE_RATE // 10):
            clip[k] = 0.0
        return clip

    cut = window_bounds(fifty_seconds(24.0))[0][1]   # 100 ms pause 1 s before the 25 s equal split
    check(24 * SAMPLE_RATE <= cut < 24 * SAMPLE_RATE + SAMPLE_RATE // 10, f"cut snaps into the pause (cut={cut})")
    cut = window_bounds(fifty_seconds(27.0))[0][1]   # pause outside the +-1.5 s search: stay at the split
    check(abs(cut - 25 * SAMPLE_RATE) <= FRAME_SAMPLES, f"cut stays at the equal split (cut={cut})")
    np = _numpy()
    if np is not None:
        check(window_bounds(np.asarray(fifty_seconds(24.0), dtype=np.float32)) == window_bounds(fifty_seconds(24.0)),
              "numpy and pure-python windowing agree")
    check(len(window_bounds(array.array("f", [0.1]) * (WINDOW_SAMPLES + 1))) == 2, "30 s + 1 sample -> 2 windows")
    check(window_bounds(array.array("f", [0.1]) * WINDOW_SAMPLES) == [(0, WINDOW_SAMPLES)], "exactly 30 s is one window")

    # 5. HTTP: /health, /v1/audio/transcriptions (json/text/verbose_json), errors, with a dummy backend.
    backend = DummyTranscriber()
    state = HelperState("dummy-asr", "cpu", backend)
    server = make_server("127.0.0.1", 0, state, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    def request(method: str, path: str, body: bytes = b"", headers: dict | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request(method, path, body=body or None, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    try:
        status, raw = request("GET", "/health")
        health = json.loads(raw)
        check(status == 200 and health["status"] == "ready" and health["model"] == "dummy-asr", "GET /health ready")
        clip = _wav(([3000, -3000] * (SAMPLE_RATE * 35 // 2)))
        body, ctype = _multipart({"model": "whisper-1", "response_format": "json"}, clip)
        status, raw = request("POST", "/v1/audio/transcriptions", body, {"Content-Type": ctype})
        text = json.loads(raw).get("text", "")
        check(status == 200 and text.count(":") == 2, f"json transcription over 2 windows: {text!r}")
        check(sum(backend.calls[-1][0]) == SAMPLE_RATE * 35, "windows cover the clip")
        body, ctype = _multipart({"response_format": "text", "language": "en"}, _wav([1000] * 1600))
        status, raw = request("POST", "/audio/transcriptions", body, {"Content-Type": ctype})
        check(status == 200 and raw.decode().strip() == "w2.0:1600" and backend.calls[-1][1] == "en",
              "text format + language")
        body, ctype = _multipart({"response_format": "verbose_json"}, _wav([1000] * 1600))
        status, raw = request("POST", "/v1/audio/transcriptions", body, {"Content-Type": ctype})
        verbose = json.loads(raw)
        check(status == 200 and verbose["duration"] == 0.1 and len(verbose["segments"]) == 1, "verbose_json")
        calls = len(backend.calls)
        body, ctype = _multipart({}, _wav([0] * 1600))
        status, raw = request("POST", "/v1/audio/transcriptions", body, {"Content-Type": ctype})
        check(status == 200 and json.loads(raw)["text"] == "" and len(backend.calls) == calls, "digital silence")
        body, ctype = _multipart({"response_format": "srt"}, _wav([1000] * 16))
        status, _ = request("POST", "/v1/audio/transcriptions", body, {"Content-Type": ctype})
        check(status == 400, "unsupported response_format -> 400")
        status, _ = request("POST", "/v1/chat/completions", b"{}", {"Content-Type": "application/json"})
        check(status == 404, "unknown path -> 404")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.putrequest("POST", "/v1/audio/transcriptions")
            conn.putheader("Content-Type", ctype)
            conn.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
            conn.endheaders()
            check(conn.getresponse().status == 413, "oversized body -> 413 before reading")
        finally:
            conn.close()
        state.ready.clear()
        status, raw = request("GET", "/health")
        check(status == 503 and json.loads(raw)["status"] == "loading", "health while loading -> 503")
        state.ready.set()
        check(state.requests == 4, f"request counter {state.requests}")
    finally:
        server.shutdown()
        server.server_close()
    numpy_note = "numpy" if _numpy() is not None else "pure-python (no numpy)"
    print(f"audio_helper_server self-test OK: {checks} checks ({numpy_note})", flush=True)
    return 0


# -- main --------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="OpenAI-compatible /v1/audio/transcriptions helper (Whisper / "
                                             "Qwen3-ASR on Intel XPU, CUDA or CPU)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8179)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="Hugging Face ID, local directory, or alias: " + ", ".join(sorted(MODEL_ALIASES)))
    ap.add_argument("--device", default="auto", help="auto (xpu:<card> > cuda:0 > cpu), xpu, cpu, cuda:N, xpu:N")
    # A string default goes through type=int, so a malformed $ARCANE_AUDIO_HELPER_CARD is a clean usage error.
    ap.add_argument("--card", type=int, default=os.environ.get("ARCANE_AUDIO_HELPER_CARD", "") or "0",
                    help="XPU card for --device auto/xpu (default: $ARCANE_AUDIO_HELPER_CARD or 0)")
    ap.add_argument("--dtype", choices=DTYPES, default="auto", help="auto: fp16 on xpu/cuda, fp32 on cpu")
    ap.add_argument("--batch", type=int, default=8, help="Whisper windows per generate() call")
    ap.add_argument("--max-audio-seconds", type=float, default=DEFAULT_MAX_AUDIO_SECONDS,
                    help="Reject decoded audio longer than this (413)")
    ap.add_argument("--no-warmup", action="store_true", help="Skip the 1 s warm-up transcription before ready")
    ap.add_argument("--self-test", action="store_true",
                    help="Offline check of multipart, WAV/ffmpeg decode, windowing and HTTP with a dummy backend")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if "HF_HOME" not in os.environ and Path("/mnt/fast-ai/hf-cache/hub").is_dir():
        os.environ["HF_HOME"] = "/mnt/fast-ai/hf-cache"
    model = resolve_model(args.model)
    state = HelperState(model, args.device, max_audio_seconds=args.max_audio_seconds)
    server = make_server(args.host, args.port, state)
    stopping = threading.Event()

    def stop(_signum: int, _frame: Any) -> None:
        if stopping.is_set():
            return
        stopping.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def load() -> None:
        try:
            started = time.perf_counter()
            transcriber = HFTranscriber(model, args.device, args.card, args.dtype, args.batch)
            state.device = transcriber.device
            if not args.no_warmup:
                with state.infer_lock:
                    transcriber.warmup()
            state.transcriber = transcriber
            state.ready.set()
            print(f"[audio-helper] ready: {model} on {transcriber.device} ({transcriber.kind}) in "
                  f"{time.perf_counter() - started:.1f}s at http://{args.host}:{server.server_address[1]}",
                  file=sys.stderr, flush=True)
        except BaseException as exc:  # noqa: BLE001
            state.error = f"{type(exc).__name__}: {exc}"
            print(f"[audio-helper] model load failed: {state.error}", file=sys.stderr, flush=True)
            server.shutdown()

    print(f"[audio-helper] loading {model} (device={args.device}, card={args.card}, dtype={args.dtype}) "
          f"on http://{args.host}:{server.server_address[1]}", file=sys.stderr, flush=True)
    threading.Thread(target=load, name="asr-load", daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _reap_all_ffmpeg()
        # Let an in-flight forward finish before the interpreter (and the device context) goes away.
        if state.infer_lock.acquire(timeout=30):
            state.infer_lock.release()
    return 1 if state.error else 0


if __name__ == "__main__":
    sys.exit(main())
