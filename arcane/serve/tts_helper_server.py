#!/usr/bin/env python3
"""Arcane text-to-speech helper: an OpenAI-compatible ``/v1/audio/speech`` micro-server for XPU/CUDA/CPU (#406).

Zero ML dependencies at import time: ``torch``/``transformers``/``numpy``/``kokoro``/``piper`` are imported
lazily inside the backend loaders, so ``--help`` and ``--self-test`` run under a plain system ``python3``.

Backends (``--model``):

* ``kokoro`` (``hexgrad/Kokoro-82M``, 24 kHz): ``kokoro.KModel`` + ``KPipeline`` per language, 13 voices
  plus OpenAI voice aliases. Needs ``pip install kokoro`` (misaki G2P; spaCy's ``en_core_web_sm`` is
  downloaded by misaki on first load unless already installed).
* ``mms`` / ``vits`` (``facebook/mms-tts-eng`` or any ``facebook/mms-tts-*`` / local VITS dir, 16 kHz):
  ``transformers.VitsModel``; OpenAI voice presets via speaking rate + a mild resampling pitch/formant shift.
* ``speecht5`` (``microsoft/speecht5_tts`` + ``microsoft/speecht5_hifigan``, 16 kHz): deterministic
  synthetic 512-d speaker embeddings keyed by preset voice.
* ``piper[:<model.onnx>]`` (22.05 kHz typical): ``piper-tts`` ONNX on CPU (or ``$ARCANE_TTS_PIPER_MODEL``).
* ``system``: Windows SAPI via PowerShell (text on UTF-8 stdin, constant script) or ``espeak-ng --stdin``.
* ``tone`` (16 kHz): deterministic envelope-tone synthesizer for ``--self-test``/CI; never chosen by ``auto``.
* ``auto``: kokoro -> mms -> piper -> system; 503 if none is usable (never falls back to ``tone``).

The listener starts immediately; weights load lazily on the first ``/v1/audio/speech`` call (or at start
with ``--preload``), run one warm-up utterance and stay resident. Every backend forward runs under one
model lock, one text segment at a time, so concurrent requests serialize on the device while socket I/O
stays concurrent. Text is cleaned (``<think>`` blocks, markdown) and split so the first segment is short
(35-85 chars: tiny time-to-first-audio) and later ones are 120-240 chars. ``stream: true`` with
``response_format: "pcm"`` returns chunked s16le that is flushed per chunk through a bounded queue; a client
disconnect cancels the remaining segments.
"""
from __future__ import annotations

import argparse
import array
import base64
import collections
import hashlib
import importlib.util
import ipaddress
import json
import math
import os
import queue
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as _ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlsplit

DEFAULT_PORT = 8010
MAX_BODY_BYTES = 256 * 1024                 # JSON request cap (413 above)
MAX_INPUT_CHARS = 32768                     # raw ``input`` cap, before cleaning
MAX_CHUNK_BYTES = 16384                     # one HTTP chunk of streamed PCM
MAX_CACHE_ENTRY_BYTES = 256 * 1024          # bigger encoded bodies are never cached
FADE_MS = 8.0                               # raised-cosine edge fade per segment (click-free stitching)
PEAK_LIMIT = 0.99                           # soft tanh clip above this peak
SUBPROCESS_TIMEOUT = 120
SPEED_RANGE = (0.25, 4.0)
SPEECH_PATHS = ("/v1/audio/speech", "/audio/speech")
VOICE_PATHS = ("/v1/audio/voices", "/audio/voices")
BASE_FORMATS = ("wav", "pcm")
FFMPEG_FORMATS: dict[str, tuple[list[str], str]] = {
    "mp3": (["-f", "mp3", "-c:a", "libmp3lame", "-b:a", "128k"], "audio/mpeg"),
    "opus": (["-f", "ogg", "-c:a", "libopus", "-b:a", "64k"], "audio/ogg; codecs=opus"),
    "flac": (["-f", "flac"], "audio/flac"),
    "aac": (["-f", "adts", "-c:a", "aac", "-b:a", "128k"], "audio/aac"),
}
OPENAI_MODEL_NAMES = frozenset({"tts", "tts-1", "tts-1-hd", "gpt-4o-mini-tts", "default", "auto"})
DTYPES = ("auto", "fp32", "bf16", "fp16")
KOKORO_REPO = "hexgrad/Kokoro-82M"
MMS_DEFAULT = "facebook/mms-tts-eng"
SPEECHT5_DEFAULT = "microsoft/speecht5_tts"
SPEECHT5_VOCODER = "microsoft/speecht5_hifigan"
PIPER_ENV = "ARCANE_TTS_PIPER_MODEL"
_LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen[bytes]] = set()


class TtsError(ValueError):
    """A request or backend problem reported as an HTTP error (400 unless ``status`` says otherwise)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _numpy() -> Any:
    try:
        import numpy  # type: ignore  # noqa: PLC0415  (lazy)
    except ImportError:
        return None
    return numpy


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _log(message: str) -> None:
    print(f"[tts-helper] {message}", file=sys.stderr, flush=True)


# -- text cleaning and segmentation ---------------------------------------------------------------------------
_THINK_BLOCK = re.compile(r"<think(?:ing)?\b[^>]*>.*?</think(?:ing)?\s*>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think(?:ing)?\b[^>]*>", re.I)
_THINK_CLOSE = re.compile(r"</think(?:ing)?\s*>", re.I)
_MARKDOWN_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^[ \t]*(?:```|~~~)[^\n]*$", re.M), ""),                         # code fence lines
    (re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", re.M), ""),               # horizontal rules
    (re.compile(r"^[ \t]*\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*:?-*:?[ \t]*$", re.M), ""),  # table rules
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),                                 # images -> alt text
    (re.compile(r"\[([^\]]+)\]\([^)\s]*(?:\s+\"[^\"]*\")?\)"), r"\1"),              # links -> label
    (re.compile(r"<(https?://[^>\s]+)>"), r"\1"),                                   # autolinks
    (re.compile(r"^[ \t]*(?:#{1,6}[ \t]+|(?:>[ \t]?)+|[-*+•][ \t]+|\d{1,3}[.)][ \t]+)", re.M), ""),
    (re.compile(r"(\*\*|__|~~)(?=\S)(.+?)(?<=\S)\1"), r"\2"),                       # bold / strike
    (re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])"), r"\1"),         # *italic*
    (re.compile(r"(?<![\w_])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w_])"), r"\1"),           # _italic_
    (re.compile(r"[`|]"), " "),                                                     # inline code, table pipes
)


def normalize_tts_text(text: Any, strip_thinking: bool = True) -> str:
    """Reasoning blocks, markdown and redundant whitespace out; one line per paragraph line.

    ``<think>...</think>`` blocks are dropped, as is everything before an orphan ``</think>`` (template put the
    opening tag in the prompt) and after an unterminated ``<think>`` (stream cut mid-thought).
    """
    if not isinstance(text, str):
        raise TtsError("'input' must be a string")
    if len(text) > MAX_INPUT_CHARS:
        raise TtsError(f"'input' exceeds {MAX_INPUT_CHARS} characters ({len(text)})")
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_thinking:
        out = _THINK_BLOCK.sub(" ", out)
        close = _THINK_CLOSE.search(out)
        if close:
            out = out[close.end():]
        opened = _THINK_OPEN.search(out)
        if opened:
            out = out[:opened.start()]
    for pattern, replacement in _MARKDOWN_RULES:
        out = pattern.sub(replacement, out)
    lines = (re.sub(r"[ \t\f\v ]+", " ", line).strip() for line in out.split("\n"))
    out = "\n".join(line for line in lines if line)
    if not out:
        raise TtsError("'input' is empty after removing reasoning blocks and markup")
    return out


_SENTENCE_END = ".!?…\n"
_CLAUSE_END = ",;:—"
_CLOSERS = "\"')]}”’»"
_ABBREVIATIONS = frozenset("mr mrs ms dr st vs jr sr prof mt approx e.g i.e".split())
_TRAILING_WORD = re.compile(r"([\w.]+)$")


def _cut_candidates(text: str, start: int, hi: int) -> list[tuple[int, int]]:
    """``(cut, strength)`` for boundaries whose segment ``text[start:cut]`` is at most ``hi`` chars.

    Strength 2 = sentence end (``. ! ? …`` or newline), 1 = clause (``, ; : —``). Closing quotes and
    brackets stay with the boundary; ``3.14``, ``1,000``, ``10:30``, ``Dr.`` and initials are not boundaries.
    """
    out: list[tuple[int, int]] = []
    n = len(text)
    for i in range(start, min(n, start + hi)):
        ch = text[i]
        strength = 2 if ch in _SENTENCE_END else 1 if ch in _CLAUSE_END else 0
        if not strength:
            continue
        cut = i + 1
        while cut < n and text[cut] in _CLOSERS:
            cut += 1
        if cut - start > hi:
            continue
        if ch not in "\n—" and cut < n and not text[cut].isspace():
            continue
        if ch == ".":
            word = _TRAILING_WORD.search(text[max(start, i - 12):i])
            token = word.group(1).lower() if word else ""
            if token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
                continue
        out.append((cut, strength))
    return out


def split_tts_segments(text: str, first_min: int = 35, first_max: int = 85,
                       min_len: int = 120, max_len: int = 240) -> list[str]:
    """Cleaned text -> speakable segments: a short first one (TTFA), then longer ones (throughput/RTF).

    The first segment ends at the earliest sentence/clause boundary between ``first_min`` and ``first_max``
    chars, else at the last whitespace before ``first_max``. Later segments prefer the last sentence end in
    ``[min_len, max_len]``, then the last clause, then any earlier sentence end, then whitespace, then a hard
    cut. Whitespace (including newlines) inside a segment collapses to single spaces.
    """
    text = text.strip()
    n = len(text)
    segments: list[str] = []
    start = 0
    while start < n:
        first = not segments
        lo, hi = (first_min, first_max) if first else (min_len, max_len)
        if n - start <= hi:
            cut = n
        else:
            cands = _cut_candidates(text, start, hi)
            long_enough = [(c, s) for c, s in cands if c - start >= lo]
            if first:
                picks = [c for c, _ in long_enough[:1]]
            else:
                picks = ([c for c, s in long_enough if s == 2] or [c for c, _ in long_enough]
                         or [c for c, s in cands if s == 2 and c - start >= lo // 2])
            if picks:
                cut = picks[-1]
            else:
                window = text[start + 1:start + hi + 1]
                spaces = [m.start() for m in re.finditer(r"\s", window)]
                cut = start + 1 + spaces[-1] if spaces else start + hi
        segment = " ".join(text[start:cut].split())
        if segment:
            segments.append(segment)
        start = cut
        while start < n and text[start].isspace():
            start += 1
    return segments


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_SCALES = ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"))


def _int_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _int_words(n % 100))
    for div, word in _SCALES:
        if n >= div:
            return _int_words(n // div) + " " + word + ("" if n % div == 0 else " " + _int_words(n % div))
    return str(n)


def spell_numbers(text: str) -> str:
    """Digits -> English words (for character-level VITS vocabularies that would silently drop them)."""
    def words(match: re.Match[str]) -> str:
        raw = match.group(0).replace(",", "")
        whole, _, frac = raw.partition(".")
        spoken = (" ".join(_ONES[int(d)] for d in whole) if len(whole) > 15 else _int_words(int(whole)))
        if frac:
            spoken += " point " + " ".join(_ONES[int(d)] for d in frac)
        return f" {spoken} "
    text = text.replace("%", " percent").replace("&", " and ")
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", words, text)


# -- PCM / WAV ---------------------------------------------------------------------------------------------------
def pcm16_bytes(wave: Sequence[float], crossfade: bool = True, sample_rate: int = 24000,
                fade_ms: float = FADE_MS) -> bytes:
    """float32 mono in [-1, 1] -> little-endian s16 mono bytes (always even length).

    NaN -> 0; if the peak exceeds 0.99 the whole segment goes through ``0.99 * tanh(x / 0.99)`` (soft clip,
    untouched otherwise). ``crossfade`` applies an ``fade_ms`` raised-cosine fade-in/out so independently
    synthesized segments butt-join without clicks.
    """
    n = len(wave)
    if n == 0:
        return b""
    fade = min(int(sample_rate * fade_ms / 1000.0), n // 2) if crossfade else 0
    np = _numpy()
    if np is not None:
        x = np.nan_to_num(np.array(wave, dtype=np.float32).reshape(-1), nan=0.0, posinf=1e9, neginf=-1e9)
        if float(np.max(np.abs(x))) > PEAK_LIMIT:
            x = (PEAK_LIMIT * np.tanh(x / PEAK_LIMIT)).astype(np.float32)
        if fade:
            ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)).astype(np.float32)
            x[:fade] *= ramp
            x[n - fade:] *= ramp[::-1]
        return np.clip(np.rint(x * 32767.0), -32768, 32767).astype("<i2").tobytes()
    xs = [0.0 if v != v else min(1e9, max(-1e9, float(v))) for v in wave]
    if max(abs(v) for v in xs) > PEAK_LIMIT:
        xs = [PEAK_LIMIT * math.tanh(v / PEAK_LIMIT) for v in xs]
    for k in range(fade):
        gain = 0.5 - 0.5 * math.cos(math.pi * k / fade)
        xs[k] *= gain
        xs[n - 1 - k] *= gain
    pcm = array.array("h", [max(-32768, min(32767, int(round(v * 32767.0)))) for v in xs])
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes()


def pcm16_to_float(raw: bytes) -> Sequence[float]:
    """s16le bytes -> float samples in [-1, 1) (numpy array, or array('f') without numpy)."""
    raw = raw[: len(raw) // 2 * 2]
    np = _numpy()
    if np is not None:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return array.array("f", [s / 32768.0 for s in samples])


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    """Complete canonical 44-byte-header RIFF/WAVE (PCM, mono, 16-bit) around s16le ``pcm``."""
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, 1,
                         sample_rate, sample_rate * 2, 2, 16, b"data", len(pcm))
    return header + pcm


def parse_wav_pcm16(data: bytes) -> tuple[int, int, bytes]:
    """RIFF/WAVE PCM16 -> (sample_rate, channels, frames). Tolerates streamed headers with bogus sizes."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise TtsError("Backend did not return a RIFF/WAVE stream", 500)
    pos, rate, channels, bits = 12, 0, 0, 0
    while pos + 8 <= len(data):
        tag, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = pos + 8
        if tag == b"fmt ":
            fmt, channels, rate, _, _, bits = struct.unpack("<HHIIHH", data[body:body + 16])
            if fmt not in (1, 0xFFFE) or bits != 16:
                raise TtsError(f"Backend WAV is not PCM16 (format {fmt}, {bits} bits)", 500)
        elif tag == b"data":
            frames = data[body:] if size in (0, 0xFFFFFFFF, 0x7FFFFFFF) or body + size > len(data) \
                else data[body:body + size]
            if not rate:
                raise TtsError("Backend WAV has no fmt chunk before data", 500)
            return rate, channels, frames[: len(frames) // 2 * 2]
        pos = body + size + (size & 1)
    raise TtsError("Backend WAV has no data chunk", 500)


def _resample_linear(samples: Sequence[float], src: int, dst: int) -> Sequence[float]:
    if src == dst or not len(samples):
        return samples
    count = max(1, int(round(len(samples) * dst / src)))
    np = _numpy()
    if np is not None:
        x = np.asarray(samples, dtype=np.float32)
        return np.interp(np.arange(count) * (src / dst), np.arange(len(x)), x).astype(np.float32)
    last = len(samples) - 1
    out = array.array("f")
    for k in range(count):
        pos = min(k * src / dst, last)
        i = int(pos)
        j = min(i + 1, last)
        out.append(samples[i] + (samples[j] - samples[i]) * (pos - i))
    return out


def _time_stretch(x: Any, rate: float, sample_rate: int) -> Any:
    """Pitch-preserving WSOLA tempo change (numpy); ``rate`` > 1 speaks faster."""
    np = _numpy()
    if abs(rate - 1.0) < 1e-3 or len(x) < sample_rate // 10:
        return x
    x = np.asarray(x, dtype=np.float32)
    win = max(64, int(0.04 * sample_rate)) // 2 * 2
    hop, tol = win // 2, win // 4
    n_out = int(len(x) / rate)
    window = np.hanning(win).astype(np.float32)
    out = np.zeros(n_out + win, dtype=np.float32)
    norm = np.zeros(n_out + win, dtype=np.float32)
    padded = np.concatenate([x, np.zeros(2 * win, dtype=np.float32)])
    prev = 0
    for pos_out in range(0, n_out, hop):
        target = int(pos_out * rate)
        if pos_out == 0:
            start = 0
        else:
            natural = padded[prev + hop: prev + hop + win]
            lo, hi = max(0, target - tol), min(len(x), target + tol)
            if hi > lo:
                corr = np.correlate(padded[lo: hi + win], natural, mode="valid")
                start = lo + int(np.argmax(corr))
            else:
                start = min(target, len(x))
        out[pos_out: pos_out + win] += padded[start: start + win] * window
        norm[pos_out: pos_out + win] += window
        prev = start
    return out[:n_out] / np.maximum(norm[:n_out], 1e-3)


# -- subprocesses (ffmpeg, espeak-ng, PowerShell): argv only, data on stdin, bounded time ----------------------
def _run_pipe(argv: list[str], data: bytes, timeout: float = SUBPROCESS_TIMEOUT,
              env: dict[str, str] | None = None, what: str = "subprocess") -> bytes:
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                shell=False, env=env)
    except OSError as exc:
        raise TtsError(f"{what} could not be run: {exc}", 500) from exc
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)
    try:
        out, err = proc.communicate(input=data, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.communicate()
        raise TtsError(f"{what} timed out after {timeout:g}s", 500) from exc
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)
    if proc.returncode != 0:
        detail = err.decode("utf-8", errors="replace").strip().splitlines()
        raise TtsError(f"{what} failed (exit {proc.returncode})" + (f": {detail[-1][:200]}" if detail else ""), 500)
    return out


def _reap_procs() -> None:
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        try:
            proc.kill()
        except OSError:
            pass


def available_formats() -> tuple[str, ...]:
    return BASE_FORMATS + (tuple(FFMPEG_FORMATS) if shutil.which("ffmpeg") else ())


def encode_audio(pcm: bytes, sample_rate: int, fmt: str) -> tuple[bytes, str]:
    """s16le mono -> (body, Content-Type) for ``wav``/``pcm`` (stdlib) or an ffmpeg format (pipes, no shell)."""
    if fmt == "pcm":
        return pcm, pcm_content_type(sample_rate)
    if fmt == "wav":
        return wav_bytes(pcm, sample_rate), "audio/wav"
    ffmpeg = shutil.which("ffmpeg")
    if fmt not in FFMPEG_FORMATS or not ffmpeg:
        raise TtsError(f"response_format must be one of {', '.join(available_formats())}")
    codec_args, ctype = FFMPEG_FORMATS[fmt]
    out_rate = ["-ar", "24000"] if fmt == "opus" and sample_rate not in (8000, 12000, 16000, 24000, 48000) else []
    argv = [ffmpeg, "-nostdin", "-v", "error", "-protocol_whitelist", "pipe", "-f", "s16le",
            "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0", *out_rate, *codec_args, "pipe:1"]
    return _run_pipe(argv, pcm, what=f"ffmpeg ({fmt})"), ctype


def pcm_content_type(sample_rate: int) -> str:
    return f"audio/pcm; rate={sample_rate}; encoding=signed-int; bits=16; channels=1"


# -- devices -------------------------------------------------------------------------------------------------------
_DEVICE_RE = re.compile(r"^(?:auto|cpu|xpu|cuda|xpu:\d+|cuda:\d+)$")


def parse_device(spec: str) -> str:
    """argparse type: auto | cpu | xpu | xpu:N | cuda | cuda:N | N (bare N = xpu:N)."""
    value = str(spec).strip().lower()
    if value.isdigit():
        return f"xpu:{int(value)}"
    if not _DEVICE_RE.match(value):
        raise argparse.ArgumentTypeError(f"invalid device {spec!r} (auto, cpu, xpu, xpu:N, cuda, cuda:N, N)")
    return value


def resolve_torch_device(spec: str, torch: Any) -> str:
    """auto -> xpu:0 > cuda:0 > cpu; xpu/cuda -> index 0; explicit indices are checked against device_count()."""
    xpu = getattr(torch, "xpu", None)
    has_xpu = bool(xpu is not None and xpu.is_available())
    if spec == "auto":
        return "xpu:0" if has_xpu else "cuda:0" if torch.cuda.is_available() else "cpu"
    if spec == "cpu":
        return "cpu"
    kind, _, index = spec.partition(":")
    idx = int(index or 0)
    if kind == "xpu":
        if not has_xpu:
            raise TtsError(f"--device {spec} requested but torch.xpu is not available", 503)
        count = int(xpu.device_count())  # type: ignore[union-attr]
    else:
        if not torch.cuda.is_available():
            raise TtsError(f"--device {spec} requested but torch.cuda is not available", 503)
        count = torch.cuda.device_count()
    if idx >= count:
        raise TtsError(f"{kind.upper()} card {idx} is not visible ({kind} device_count() = {count})", 503)
    return f"{kind}:{idx}"


# -- voices ----------------------------------------------------------------------------------------------------------
# Preset voices for single-speaker engines: (speaking-rate multiplier, pitch/formant shift in semitones, gender).
VOICE_PRESETS: dict[str, tuple[float, float, str]] = {
    "alloy": (1.00, 0.0, "neutral"),
    "nova": (1.05, 2.0, "female"),
    "shimmer": (0.97, 3.0, "female"),
    "echo": (1.00, -2.0, "male"),
    "onyx": (0.94, -3.5, "male"),
    "fable": (1.03, -1.0, "male"),
}
PRESET_ALIASES = {"default": "alloy"}
KOKORO_VOICE_IDS = ("af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "am_adam", "am_fenrir",
                    "am_michael", "am_puck", "bf_emma", "bf_isabella", "bm_george", "bm_lewis")
KOKORO_ALIASES = {"default": "af_heart", "alloy": "af_heart", "nova": "af_bella", "shimmer": "af_sarah",
                  "echo": "am_adam", "onyx": "am_fenrir", "fable": "bm_george"}


def _kokoro_voice_info(voice: str) -> tuple[str, str, str]:
    return (voice[3:].title(), "female" if voice[1] == "f" else "male", "en-GB" if voice[0] == "b" else "en-US")


def _stable_seed(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()[:4], "little")


# -- backends --------------------------------------------------------------------------------------------------------
class TtsBackend:
    """One speech engine. ``load`` does every heavy import; ``synthesize`` is called under the model lock."""

    kind = "base"
    sample_rate = 16000
    REQUIRES: tuple[str, ...] = ()
    MODEL_NAMES: tuple[str, ...] = ()
    VOICES: dict[str, tuple[str, str, str]] = {name: (name.title(), meta[2], "en")
                                               for name, meta in VOICE_PRESETS.items()}
    ALIASES: dict[str, str] = PRESET_ALIASES
    DEFAULT_VOICE = "alloy"

    def __init__(self, model: str, device: str = "auto", dtype: str = "auto") -> None:
        self.model, self.device_spec, self.dtype_name = model, device, dtype
        self.device = "cpu"

    @classmethod
    def available(cls, model: str) -> bool:
        return all(_has_module(name) for name in cls.REQUIRES)

    def missing_message(self) -> str:
        return f"{self.kind} backend needs: pip install {' '.join(self.REQUIRES)}"

    def accepts_model_name(self, name: str) -> bool:
        low = name.strip().lower()
        model = self.model.lower()
        return (low in OPENAI_MODEL_NAMES or low == self.kind or low in self.MODEL_NAMES or low == model
                or (bool(model) and low == model.rstrip("/").rsplit("/", 1)[-1]))

    def resolve_voice(self, voice: Any) -> str:
        if voice is None or voice == "":
            return self.DEFAULT_VOICE
        if not isinstance(voice, str):
            raise TtsError("'voice' must be a string")
        key = voice.strip().lower()
        key = self.ALIASES.get(key, key)
        if key not in self.VOICES:
            allowed = sorted(set(self.VOICES) | set(self.ALIASES))
            raise TtsError(f"Unknown voice {voice!r} for the {self.kind} backend; allowed: {', '.join(allowed)}")
        return key

    def voice_list(self) -> list[dict[str, str]]:
        return [{"id": vid, "name": name, "gender": gender, "language": lang}
                for vid, (name, gender, lang) in self.VOICES.items()]

    def load(self) -> None:
        if not self.available(self.model):
            raise TtsError(self.missing_message(), 503)
        self._load()
        self.synthesize("Warm up.", self.DEFAULT_VOICE, 1.0)

    def _load(self) -> None:
        pass

    def synthesize(self, text: str, voice: str, speed: float) -> Sequence[float]:
        raise NotImplementedError

    def memory_bytes(self) -> int | None:
        return None


class ToneBackend(TtsBackend):
    """Deterministic multi-clause envelope tones (one per word, pauses at punctuation); no ML, no numpy."""

    kind = "tone"
    MODEL_NAMES = ("tone",)

    def __init__(self, model: str = "tone", device: str = "auto", dtype: str = "auto") -> None:
        super().__init__(model, device, dtype)
        self.segment_delay = 0.0          # self-test hook: simulated per-segment compute latency
        self._stats_lock = threading.Lock()
        self.calls = self.active = self.max_active = 0

    def synthesize(self, text: str, voice: str, speed: float) -> Sequence[float]:
        with self._stats_lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.segment_delay:
                time.sleep(self.segment_delay)
            rate_mult, semitones, _ = VOICE_PRESETS[voice]
            tempo = speed * rate_mult
            base = 170.0 * 2.0 ** (semitones / 12.0)
            sr = self.sample_rate
            out = array.array("f")
            for token in re.findall(r"\w+|[^\w\s]", text):
                if token in ",;:—":
                    out.extend([0.0] * int(sr * 0.12 / tempo))
                    continue
                if token in ".!?…":
                    out.extend([0.0] * int(sr * 0.25 / tempo))
                    continue
                if not token[0].isalnum():
                    continue
                count = int(sr * (0.05 * min(len(token), 12) + 0.06) / tempo)
                freq = base * (1.0 + (zlib.crc32(token.lower().encode("utf-8")) % 12) / 24.0)
                step = 2.0 * math.pi * freq / sr
                out.extend(0.32 * math.sin(math.pi * k / count) * (math.sin(step * k) + 0.25 * math.sin(2 * step * k))
                           for k in range(count))
                out.extend([0.0] * int(sr * 0.02 / tempo))
            return out
        finally:
            with self._stats_lock:
                self.active -= 1


class TorchBackend(TtsBackend):
    """Shared torch plumbing: device resolution, autocast dtype, auto-device CPU fallback, memory report."""

    REQUIRES = ("torch",)
    PREFER_CPU_ON_AUTO = False

    def __init__(self, model: str, device: str = "auto", dtype: str = "auto") -> None:
        super().__init__(model, device, dtype)
        self.torch: Any = None

    def _warmup(self) -> None:
        self.synthesize("Warm up.", self.DEFAULT_VOICE, 1.0)
        if not self.device.startswith("cpu"):
            # Warm a multi-word clause shape during load so oneDNN/SYCL JIT doesn't hit the first user call.
            self.synthesize("Warm up sentence for fast first audio response.", self.DEFAULT_VOICE, 1.0)
            sync = getattr(getattr(self.torch, self.device.split(":")[0], None), "synchronize", None)
            if callable(sync):
                sync()

    def load(self) -> None:
        if not self.available(self.model):
            raise TtsError(self.missing_message(), 503)
        if self.device_spec != "cpu":
            # Unsupported XPU ops fall back to CPU per-op instead of failing the whole model (override with =0).
            os.environ.setdefault("PYTORCH_ENABLE_XPU_FALLBACK", "1")
        import torch  # noqa: PLC0415  (lazy: --help/--self-test never import torch)

        self.torch = torch
        eff_spec = "cpu" if (self.device_spec == "auto" and self.PREFER_CPU_ON_AUTO) else self.device_spec
        self.device = resolve_torch_device(eff_spec, torch)
        try:
            self._load_on(self.device)
            self._warmup()
        except TtsError:
            raise
        except Exception as exc:  # noqa: BLE001
            if self.device_spec != "auto" or self.device == "cpu":
                raise
            _log(f"{self.kind} failed on {self.device} ({type(exc).__name__}: {exc}); --device auto -> cpu")
            self._release()
            self.device = "cpu"
            self._load_on("cpu")
            self._warmup()

    def _load_on(self, device: str) -> None:
        raise NotImplementedError

    def _release(self) -> None:
        for name in list(vars(self)):
            if name.startswith("_m_"):
                setattr(self, name, None)
        empty = getattr(getattr(self.torch, self.device.split(":")[0], None), "empty_cache", None)
        if callable(empty):
            empty()

    def _autocast(self) -> Any:
        import contextlib  # noqa: PLC0415

        name = self.dtype_name
        if name in ("auto", "fp32"):
            return contextlib.nullcontext()
        dtype = {"bf16": self.torch.bfloat16, "fp16": self.torch.float16}[name]
        return self.torch.autocast(device_type=self.device.split(":")[0], dtype=dtype)

    def synthesize(self, text: str, voice: str, speed: float) -> Sequence[float]:
        torch = self.torch
        with torch.inference_mode(), self._autocast():
            wave = self._synthesize(text, voice, speed)
        if hasattr(wave, "detach"):
            wave = wave.detach().float().reshape(-1).cpu().numpy()
        return wave

    def _synthesize(self, text: str, voice: str, speed: float) -> Any:
        raise NotImplementedError

    def memory_bytes(self) -> int | None:
        kind, _, index = self.device.partition(":")
        mod = getattr(self.torch, kind, None) if kind in ("xpu", "cuda") else None
        try:
            return int(mod.memory_allocated(int(index or 0))) if mod is not None else None
        except Exception:  # noqa: BLE001
            return None


def _pin_lstms_to_host(torch: Any, model: Any) -> int:
    """Run every ``nn.LSTM`` of ``model`` on the CPU; inputs/outputs hop to the host and back.

    torch 2.14+xpu ``nn.LSTM`` returns wrong values on B70 (a random 1-layer LSTM differs from CPU by ~3.2
    max-abs; Kokoro's duration predictor then emits ~10x durations). Kokoro's LSTMs are tiny (<= 640 wide,
    one row per phoneme), so the host round trip costs well under a millisecond per segment.
    """
    class HostLstm(torch.nn.Module):
        def __init__(self, lstm: Any) -> None:
            super().__init__()
            self.inner = [lstm.cpu()]          # a plain list keeps a later .to(device) from moving it back

        def flatten_parameters(self) -> None:
            self.inner[0].flatten_parameters()

        def forward(self, x: Any, hx: Any = None) -> Any:
            device = x.data.device
            dtype = x.data.dtype
            if hx is not None:
                hx = tuple(h.to(device="cpu", dtype=torch.float32) for h in hx)
            with torch.autocast(device_type=device.type, enabled=False), torch.autocast(device_type="cpu", enabled=False):
                out, (h, c) = self.inner[0](x.to(device="cpu", dtype=torch.float32), hx)
            return out.to(device=device, dtype=dtype), (h.to(device=device, dtype=dtype), c.to(device=device, dtype=dtype))

    targets = [(parent, name, child) for parent in model.modules()
               for name, child in parent.named_children() if isinstance(child, torch.nn.LSTM)]
    for parent, name, child in targets:
        setattr(parent, name, HostLstm(child))
    return len(targets)


class KokoroBackend(TorchBackend):
    kind = "kokoro"
    sample_rate = 24000
    REQUIRES = ("torch", "kokoro")
    MODEL_NAMES = ("kokoro", "kokoro-82m", "hexgrad/kokoro-82m")
    VOICES = {vid: _kokoro_voice_info(vid) for vid in KOKORO_VOICE_IDS}
    ALIASES = KOKORO_ALIASES
    DEFAULT_VOICE = "af_heart"

    def missing_message(self) -> str:
        return ("kokoro backend needs: pip install kokoro torch (misaki G2P downloads spaCy en_core_web_sm on "
                "first load unless it is installed)")

    def _load_on(self, device: str) -> None:
        try:
            import kokoro  # noqa: PLC0415
        except ImportError as exc:
            raise TtsError(f"{self.missing_message()} ({exc})", 503) from exc
        if not _has_module("en_core_web_sm"):
            _log("spaCy en_core_web_sm is not installed; misaki will download it once (~13 MB)")
        local = Path(self.model)
        kwargs: dict[str, Any] = {"repo_id": KOKORO_REPO}
        if local.is_dir():
            weights = sorted(local.glob("*.pth"))
            if not (local / "config.json").is_file() or not weights:
                raise TtsError(f"{local} has no Kokoro config.json + *.pth", 503)
            kwargs.update(config=str(local / "config.json"), model=str(weights[0]))
        self._kokoro = kokoro
        self._m_model = kokoro.KModel(**kwargs).to(device).eval()
        if device.startswith("xpu"):
            _pin_lstms_to_host(self.torch, self._m_model)
        self._m_pipes: dict[str, Any] = {}

    def _pipeline(self, lang: str) -> Any:
        pipe = self._m_pipes.get(lang)
        if pipe is None:
            pipe = self._kokoro.KPipeline(lang_code=lang, repo_id=KOKORO_REPO, model=self._m_model)
            self._m_pipes[lang] = pipe
        return pipe

    def _synthesize(self, text: str, voice: str, speed: float) -> Any:
        local_voice = Path(self.model) / "voices" / f"{voice}.pt"
        ref = str(local_voice) if local_voice.is_file() else voice
        parts = []
        for result in self._pipeline(voice[0])(text, voice=ref, speed=speed, split_pattern=None):
            audio = result[2] if isinstance(result, tuple) else getattr(result, "audio", None)
            if audio is not None and audio.numel():
                parts.append(audio.reshape(-1).float())
        return self.torch.cat(parts) if parts else []


class MmsBackend(TorchBackend):
    kind = "mms"
    sample_rate = 16000
    REQUIRES = ("torch", "transformers")
    PREFER_CPU_ON_AUTO = True
    MODEL_NAMES = ("mms", "vits", "mms-tts-eng", "facebook/mms-tts-eng")

    def _load_on(self, device: str) -> None:
        import transformers  # noqa: PLC0415

        self._m_tokenizer = transformers.AutoTokenizer.from_pretrained(self.model)
        self._m_model = transformers.VitsModel.from_pretrained(self.model).to(device).eval()
        self.sample_rate = int(self._m_model.config.sampling_rate)

    def _synthesize(self, text: str, voice: str, speed: float) -> Any:
        torch = self.torch
        rate_mult, semitones, _ = VOICE_PRESETS[voice]
        ratio = 2.0 ** (semitones / 12.0)
        enc = self._m_tokenizer(spell_numbers(text), return_tensors="pt")
        ids = enc["input_ids"].to(self.device, dtype=torch.long)
        if ids.shape[-1] == 0:
            return []
        # Generate 'ratio' longer, then resample 'ratio' shorter: pitch/formants shift, tempo stays speed*rate.
        self._m_model.speaking_rate = speed * rate_mult / ratio
        torch.manual_seed(_stable_seed(self.model, voice, text))   # VITS noise -> repeatable output
        wave = self._m_model(input_ids=ids, attention_mask=enc["attention_mask"].to(self.device)).waveform[0]
        wave = wave.float()
        if abs(ratio - 1.0) > 1e-6:
            size = max(1, int(round(wave.shape[-1] / ratio)))
            wave = torch.nn.functional.interpolate(wave[None, None], size=size, mode="linear",
                                                   align_corners=False)[0, 0]
        return wave


class SpeechT5Backend(TorchBackend):
    kind = "speecht5"
    sample_rate = 16000
    REQUIRES = ("torch", "transformers", "numpy")
    MODEL_NAMES = ("speecht5", "speecht5_tts", "speecht5-tts", "microsoft/speecht5_tts")

    def _load_on(self, device: str) -> None:
        import transformers  # noqa: PLC0415

        self._m_processor = transformers.SpeechT5Processor.from_pretrained(self.model)
        self._m_model = transformers.SpeechT5ForTextToSpeech.from_pretrained(self.model).to(device).eval()
        self._m_vocoder = transformers.SpeechT5HifiGan.from_pretrained(SPEECHT5_VOCODER).to(device).eval()
        self._m_speakers: dict[str, Any] = {}

    def _speaker(self, voice: str) -> Any:
        """Deterministic unit-norm 512-d x-vector stand-in per preset (real x-vectors are L2-normalized)."""
        emb = self._m_speakers.get(voice)
        if emb is None:
            gen = self.torch.Generator().manual_seed(_stable_seed("arcane-speecht5-voice", voice))
            vec = self.torch.randn(512, generator=gen)
            emb = (vec / vec.norm()).unsqueeze(0).to(self.device)
            self._m_speakers[voice] = emb
        return emb

    def _synthesize(self, text: str, voice: str, speed: float) -> Any:
        torch = self.torch
        ids = self._m_processor(text=text, return_tensors="pt")["input_ids"].to(self.device)
        if ids.shape[-1] == 0:
            return []
        torch.manual_seed(_stable_seed(self.model, voice, text))   # prenet dropout is always on in SpeechT5
        wave = self._m_model.generate_speech(ids, self._speaker(voice), vocoder=self._m_vocoder)
        tempo = speed * VOICE_PRESETS[voice][0]
        wave = wave.detach().float().cpu().numpy()
        return _time_stretch(wave, tempo, self.sample_rate)


class PiperBackend(TtsBackend):
    kind = "piper"
    sample_rate = 22050
    REQUIRES = ("piper",)
    MODEL_NAMES = ("piper",)

    def __init__(self, model: str, device: str = "auto", dtype: str = "auto") -> None:
        super().__init__(model or os.environ.get(PIPER_ENV, ""), device, dtype)
        config = Path(self.model + ".json") if self.model else None
        if config is not None and config.is_file():
            try:
                self.sample_rate = int(json.loads(config.read_text("utf-8"))["audio"]["sample_rate"])
            except (OSError, ValueError, KeyError, TypeError):
                pass
        self._voice: Any = None
        self._speakers = 1

    @classmethod
    def available(cls, model: str) -> bool:
        path = model or os.environ.get(PIPER_ENV, "")
        return super().available(model) and bool(path) and Path(path).is_file()

    def missing_message(self) -> str:
        return (f"piper backend needs: pip install piper-tts, and a voice model via --model piper:<voice.onnx> "
                f"or ${PIPER_ENV}")

    def _load(self) -> None:
        from piper import PiperVoice  # noqa: PLC0415

        self._voice = PiperVoice.load(self.model)
        self.sample_rate = int(self._voice.config.sample_rate)
        self._speakers = max(1, int(getattr(self._voice.config, "num_speakers", 1) or 1))

    def synthesize(self, text: str, voice: str, speed: float) -> Sequence[float]:
        rate_mult = VOICE_PRESETS[voice][0]
        speaker = list(VOICE_PRESETS).index(voice) % self._speakers if self._speakers > 1 else None
        length_scale = 1.0 / (speed * rate_mult)
        if hasattr(self._voice, "synthesize_stream_raw"):            # piper-tts 1.2
            raw = b"".join(self._voice.synthesize_stream_raw(text, speaker_id=speaker, length_scale=length_scale))
            return pcm16_to_float(raw)
        from piper import SynthesisConfig  # noqa: PLC0415          # piper-tts >= 1.3

        config = SynthesisConfig(speaker_id=speaker, length_scale=length_scale)
        raw = b"".join(chunk.audio_int16_bytes for chunk in self._voice.synthesize(text, syn_config=config))
        return pcm16_to_float(raw)


_SAPI_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$reader = New-Object System.IO.StreamReader([Console]::OpenStandardInput(), (New-Object System.Text.UTF8Encoding($false)))
$text = $reader.ReadToEnd()
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = [int]$env:ARCANE_TTS_RATE
if ($env:ARCANE_TTS_GENDER -eq 'female') { $synth.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female) }
elseif ($env:ARCANE_TTS_GENDER -eq 'male') { $synth.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Male) }
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$buffer = New-Object System.IO.MemoryStream
$synth.SetOutputToAudioStream($buffer, $format)
$synth.Speak($text)
$synth.Dispose()
$bytes = $buffer.ToArray()
$stdout = [Console]::OpenStandardOutput()
$stdout.Write($bytes, 0, $bytes.Length)
$stdout.Flush()
"""
_ESPEAK_VOICES = {"alloy": "en-us", "nova": "en-us+f3", "shimmer": "en-us+f4", "echo": "en-us+m3",
                  "onyx": "en-us+m1", "fable": "en-gb+m3"}


class SystemBackend(TtsBackend):
    """OS speech: Windows SAPI through PowerShell, else espeak-ng/espeak. User text only ever goes to stdin."""

    kind = "system"
    MODEL_NAMES = ("system", "sapi", "espeak", "espeak-ng")

    def __init__(self, model: str = "system", device: str = "auto", dtype: str = "auto") -> None:
        super().__init__(model, device, dtype)
        self.windows = os.name == "nt"
        self.sample_rate = 16000 if self.windows else 22050

    @staticmethod
    def _executable() -> str | None:
        if os.name == "nt":
            return shutil.which("powershell") or shutil.which("pwsh")
        return shutil.which("espeak-ng") or shutil.which("espeak")

    @classmethod
    def available(cls, model: str) -> bool:
        return cls._executable() is not None

    def missing_message(self) -> str:
        return "system backend needs PowerShell + System.Speech (Windows) or espeak-ng on PATH"

    def synthesize(self, text: str, voice: str, speed: float) -> Sequence[float]:
        exe = self._executable()
        if exe is None:
            raise TtsError(self.missing_message(), 503)
        rate_mult, semitones, gender = VOICE_PRESETS[voice]
        tempo = speed * rate_mult
        data = text.encode("utf-8")
        if self.windows:
            env = dict(os.environ, ARCANE_TTS_RATE=str(max(-10, min(10, round(10 * math.log(tempo, 3))))),
                       ARCANE_TTS_GENDER=gender)
            script = base64.b64encode(_SAPI_SCRIPT.encode("utf-16-le")).decode("ascii")
            raw = _run_pipe([exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                             "-EncodedCommand", script], data, env=env, what="PowerShell SAPI")
            return pcm16_to_float(raw)
        argv = [exe, "-b", "1", "-v", _ESPEAK_VOICES[voice], "-s", str(int(max(80, min(450, 175 * tempo)))),
                "-p", str(int(max(0, min(99, 50 + 4 * semitones)))), "--stdin", "--stdout"]
        rate, channels, frames = parse_wav_pcm16(_run_pipe(argv, data, what="espeak-ng"))
        samples = pcm16_to_float(frames)
        if channels > 1:
            samples = samples[::channels]
        return _resample_linear(samples, rate, self.sample_rate)


BACKENDS: dict[str, type[TtsBackend]] = {
    "kokoro": KokoroBackend, "mms": MmsBackend, "speecht5": SpeechT5Backend, "piper": PiperBackend,
    "system": SystemBackend, "tone": ToneBackend,
}
DEFAULT_MODELS = {"kokoro": KOKORO_REPO, "mms": MMS_DEFAULT, "speecht5": SPEECHT5_DEFAULT, "piper": "",
                  "system": "system", "tone": "tone"}
AUTO_ORDER = ("kokoro", "mms", "piper", "system")
_SPEC_ALIASES = {
    "kokoro": "kokoro", "kokoro-82m": "kokoro", "hexgrad/kokoro-82m": "kokoro",
    "mms": "mms", "vits": "mms", "mms-tts-eng": "mms", "facebook/mms-tts-eng": "mms",
    "speecht5": "speecht5", "speecht5_tts": "speecht5", "speecht5-tts": "speecht5",
    "microsoft/speecht5_tts": "speecht5",
    "piper": "piper", "system": "system", "sapi": "system", "espeak": "system", "espeak-ng": "system",
    "tone": "tone",
}
_PREFIX_KINDS = {"kokoro": "kokoro", "mms": "mms", "vits": "mms", "speecht5": "speecht5", "piper": "piper"}


def resolve_model_spec(spec: str) -> list[tuple[str, str]]:
    """``--model`` -> ordered (backend kind, model id) candidates (one, except for ``auto``)."""
    raw = (spec or "auto").strip()
    low = raw.lower()
    if low == "auto":
        return auto_candidates()
    if low in _SPEC_ALIASES:
        kind = _SPEC_ALIASES[low]
        return [(kind, DEFAULT_MODELS[kind])]
    prefix, sep, rest = raw.partition(":")
    if sep and rest and prefix.lower() in _PREFIX_KINDS:
        kind = _PREFIX_KINDS[prefix.lower()]
        path = Path(rest).expanduser()
        return [(kind, str(path.resolve()) if path.exists() else rest)]
    if low.startswith("facebook/mms-tts-"):
        return [("mms", raw)]
    path = Path(raw).expanduser()
    if path.is_file() and path.suffix == ".onnx":
        return [("piper", str(path.resolve()))]
    if path.is_dir():
        config = path / "config.json"
        try:
            model_type = json.loads(config.read_text("utf-8")).get("model_type", "") if config.is_file() else ""
        except (OSError, ValueError, AttributeError):
            model_type = ""
        kind = {"vits": "mms", "speecht5": "speecht5"}.get(model_type)
        if kind is None and config.is_file() and any(path.glob("*.pth")):
            kind = "kokoro"
        if kind:
            return [(kind, str(path.resolve()))]
    raise TtsError(f"Unsupported --model {spec!r}: use auto, kokoro, mms[:<id|dir>], facebook/mms-tts-*, "
                   "speecht5[:<id>], piper[:<voice.onnx>], system, tone, or a local VITS/SpeechT5/Kokoro dir")


def auto_candidates(probe: Callable[[str, str], bool] | None = None) -> list[tuple[str, str]]:
    probe = probe or (lambda kind, model: BACKENDS[kind].available(model))
    found = [(kind, DEFAULT_MODELS[kind]) for kind in AUTO_ORDER if probe(kind, DEFAULT_MODELS[kind])]
    if not found:
        raise TtsError("No speech backend is available for --model auto: pip install kokoro (best), or torch + "
                       f"transformers (facebook/mms-tts-eng), or piper-tts with ${PIPER_ENV}, or install "
                       "espeak-ng / use Windows SAPI. The 'tone' test synthesizer is never auto-selected.", 503)
    return found


def make_backend(kind: str, model: str, device: str = "auto", dtype: str = "auto") -> TtsBackend:
    return BACKENDS[kind](model, device, dtype)


# -- server state ----------------------------------------------------------------------------------------------------
class TtsState:
    def __init__(self, candidates: list[tuple[str, str]], device: str = "auto", dtype: str = "auto",
                 max_queue_chunks: int = 4, cache_size: int = 64, strip_thinking: bool = True,
                 backend: TtsBackend | None = None, cors_origins: Sequence[str] | None = None) -> None:
        self.candidates, self.device_spec, self.dtype = list(candidates), device, dtype
        self.candidate_index = 0
        self.backend = backend or make_backend(*self.candidates[0], device, dtype)
        self.max_queue_chunks = max(1, int(max_queue_chunks))
        self.cache_size = max(0, int(cache_size))
        self.strip_thinking = strip_thinking
        self.cors_origins = tuple(cors_origins or ())
        self.model_lock = threading.Lock()     # every load/forward; one segment at a time on the device
        self.loaded = False
        self.error: str | None = None
        self.load_ms: float | None = None
        self.vram_bytes: int | None = None
        self.cache: collections.OrderedDict[str, tuple[bytes, str, str]] = collections.OrderedDict()
        self.cache_lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.requests = self.cache_hits = 0
        self.last_stream: dict[str, Any] = {}
        self.stream_finished = threading.Event()

    # -- loading -------------------------------------------------------------------------------------
    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self.model_lock:
            if self.loaded:
                return
            if self.error:
                raise TtsError(f"Speech model failed to load: {self.error}", 503)
            errors: list[str] = []
            while True:
                backend = self.backend
                started = time.perf_counter()
                try:
                    backend.load()
                except Exception as exc:  # noqa: BLE001  (fall through to the next auto candidate)
                    errors.append(f"{backend.kind}: {exc}" if isinstance(exc, TtsError)
                                  else f"{backend.kind}: {type(exc).__name__}: {exc}")
                    _log(f"load failed: {errors[-1]}")
                    if self.candidate_index + 1 < len(self.candidates):
                        self.candidate_index += 1
                        self.backend = make_backend(*self.candidates[self.candidate_index], self.device_spec,
                                                    self.dtype)
                        continue
                    self.error = "; ".join(errors)
                    raise TtsError(f"Speech model failed to load: {self.error}", 503) from exc
                self.load_ms = round((time.perf_counter() - started) * 1000.0, 1)
                self.vram_bytes = backend.memory_bytes()
                self.loaded = True
                _log(f"loaded {backend.kind} ({backend.model}) on {backend.device} in {self.load_ms:.0f} ms; "
                     f"device_memory_bytes={self.vram_bytes}")
                return

    # -- synthesis -----------------------------------------------------------------------------------
    def iter_pcm(self, segments: list[str], voice: str, speed: float, cancel: threading.Event,
                 stats: dict[str, Any] | None = None) -> Iterator[bytes]:
        """Per segment: synthesize under the model lock, then convert to faded s16le outside it."""
        backend = self.backend
        for segment in segments:
            if cancel.is_set():
                return
            with self.model_lock:
                if cancel.is_set():
                    return
                wave = backend.synthesize(segment, voice, speed)
            if stats is not None:
                stats["segments_done"] = stats.get("segments_done", 0) + 1
            pcm = pcm16_bytes(wave, True, backend.sample_rate)
            if pcm:
                yield pcm

    # -- cache -----------------------------------------------------------------------------------------
    def cache_get(self, key: str) -> tuple[bytes, str, str] | None:
        if not self.cache_size:
            return None
        with self.cache_lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache.move_to_end(key)
            return hit

    def cache_put(self, key: str, value: tuple[bytes, str, str]) -> None:
        if not self.cache_size or len(value[0]) > MAX_CACHE_ENTRY_BYTES:
            return
        with self.cache_lock:
            self.cache[key] = value
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

    def health(self) -> dict[str, Any]:
        b = self.backend
        return {"status": "error" if self.error else "ready", "loaded": self.loaded, "backend": b.kind,
                "model": b.model, "device": b.device if self.loaded else self.device_spec,
                "sample_rate": b.sample_rate, "channels": 1, "sample_format": "s16le",
                "default_voice": b.DEFAULT_VOICE, "voices": list(b.VOICES), "voice_aliases": dict(b.ALIASES),
                "formats": list(available_formats()), "streaming": True, "load_ms": self.load_ms,
                "vram_bytes": self.vram_bytes, "device_memory_bytes": self.vram_bytes,
                "requests": self.requests, "cache_hits": self.cache_hits, "cache_entries": len(self.cache),
                **({"error": self.error} if self.error else {})}


def parse_speech_request(payload: Any, state: TtsState) -> dict[str, Any]:
    """Validated request fields (400 on any bad field) — runs before any model load."""
    if not isinstance(payload, dict):
        raise TtsError("Request body must be a JSON object")
    backend = state.backend
    model = payload.get("model")
    if model not in (None, "") and (not isinstance(model, str) or not backend.accepts_model_name(model)):
        raise TtsError(f"Unknown model {model!r}; this helper serves {backend.kind} ({backend.model}); use "
                       "tts-1, tts-1-hd, tts, default or the backend/model name")
    speed = payload.get("speed", 1.0)
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) \
            or not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
        raise TtsError(f"'speed' must be a number in [{SPEED_RANGE[0]}, {SPEED_RANGE[1]}]")
    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise TtsError("'stream' must be a boolean")
    strip_thinking = payload.get("strip_thinking", state.strip_thinking)
    if not isinstance(strip_thinking, bool):
        raise TtsError("'strip_thinking' must be a boolean")
    formats = available_formats()
    fmt = payload.get("response_format")
    if fmt in (None, ""):
        fmt = "pcm" if stream else ("mp3" if "mp3" in formats else "wav")
    if not isinstance(fmt, str) or fmt.lower() not in formats:
        raise TtsError(f"response_format must be one of {', '.join(formats)}")
    fmt = fmt.lower()
    if stream and fmt != "pcm":
        raise TtsError("stream=true requires response_format \"pcm\"")
    if payload.get("stream_format") not in (None, "audio"):
        raise TtsError("Only stream_format \"audio\" is supported")
    text = normalize_tts_text(payload.get("input"), strip_thinking)
    return {"text": text, "segments": split_tts_segments(text), "voice": backend.resolve_voice(payload.get("voice")),
            "raw_voice": payload.get("voice"), "speed": float(speed), "format": fmt, "stream": stream}


# -- HTTP ------------------------------------------------------------------------------------------------------------
def _loopback_host(name: str) -> bool:
    name = name.strip("[]").lower()
    if name in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


class Handler(BaseHTTPRequestHandler):
    server_version = "ArcaneTtsHelper/1.0"
    protocol_version = "HTTP/1.1"
    timeout = 60.0
    state: TtsState
    quiet = False
    loopback_only = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002  (base-class signature)
        if not self.quiet:
            sys.stderr.write(f"[tts-helper] {self.address_string()} {format % args}\n")

    # -- origin / host hygiene -------------------------------------------------------------------------
    def _origin_allowed(self, origin: str) -> bool:
        allowed = self.state.cors_origins
        if "*" in allowed or origin in allowed:
            return True
        if allowed:
            return False
        if origin == "null":               # file:// pages such as examples/tts_browser_demo.html
            return True
        try:
            parts = urlsplit(origin)
            return parts.scheme in ("http", "https") and _loopback_host(parts.hostname or "")
        except ValueError:
            return False

    def _host_allowed(self) -> bool:
        """DNS-rebinding guard while bound to loopback: the Host header must name a loopback address."""
        host = self.headers.get("Host")
        if not self.loopback_only or not host:
            return True
        name = host.rsplit(":", 1)[0] if not host.endswith("]") and host.count(":") == 1 else host
        if name.startswith("[") and "]" in name:
            name = name[1:name.index("]")]
        return _loopback_host(name)

    def _cors_headers(self) -> None:
        origin = self.headers.get("Origin")
        if origin and self._origin_allowed(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Expose-Headers",
                             "X-Arcane-Audio-Sample-Rate, X-Arcane-Audio-Channels, X-Arcane-Audio-Sample-Format, "
                             "X-Arcane-Audio-Voice, X-Arcane-Audio-Backend, X-Arcane-TTFA-Ms, X-Arcane-Cache")

    def _guard(self) -> bool:
        if not self._host_allowed():
            self._error(403, "Host header is not a loopback address")
            return False
        origin = self.headers.get("Origin")
        if origin and not self._origin_allowed(origin):
            self._error(403, f"Origin {origin!r} is not allowed (start with --cors-origin to allow it)")
            return False
        return True

    # -- responses -------------------------------------------------------------------------------------------
    def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self._cors_headers()
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")

    def _error(self, status: int, message: str) -> None:
        kind = "invalid_request_error" if status < 500 else "server_error"
        self._json(status, {"error": {"message": message, "type": kind}})

    def _audio_headers(self, voice: str) -> dict[str, str]:
        backend = self.state.backend
        return {"X-Arcane-Audio-Sample-Rate": str(backend.sample_rate), "X-Arcane-Audio-Channels": "1",
                "X-Arcane-Audio-Sample-Format": "s16le", "X-Arcane-Audio-Voice": voice,
                "X-Arcane-Audio-Backend": backend.kind}

    def _peer_closed(self) -> bool:
        """True once the client has hung up (EOF/RST readable on the socket); never blocks."""
        sock = self.connection
        try:
            readable, _, _ = select.select([sock], [], [], 0)
            if not readable:
                return False
            return sock.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    # -- methods ---------------------------------------------------------------------------------------------
    def do_OPTIONS(self) -> None:  # noqa: N802
        if not self._guard():
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Max-Age", "600")
        if self.headers.get("Access-Control-Request-Private-Network") == "true" and self.headers.get("Origin"):
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Length", "0")
        self._cors_headers()
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if not self._guard():
            return
        path = self.path.split("?", 1)[0]
        state = self.state
        if path in ("/health", "/v1/health"):
            health = state.health()
            self._json(503 if state.error else 200, health)
        elif path in VOICE_PATHS:
            b = state.backend
            self._json(200, {"backend": b.kind, "model": b.model, "default_voice": b.DEFAULT_VOICE,
                             "voices": b.voice_list(), "aliases": dict(b.ALIASES)})
        elif path in ("/v1/models", "/models"):
            self._json(200, {"object": "list", "data": [{"id": state.backend.model or state.backend.kind,
                                                         "object": "model", "owned_by": "arcane-tts-helper"}]})
        else:
            self._error(404, f"Unknown path {path}")

    def _read_json_body(self) -> Any:
        if self.headers.get("Transfer-Encoding") is not None:
            raise TtsError("Transfer-Encoding is not supported; send Content-Length", 501)
        lengths = self.headers.get_all("Content-Length") or []
        if not lengths:
            raise TtsError("Content-Length is required", 411)
        if len(lengths) > 1:
            raise TtsError("Duplicate Content-Length header")
        raw = lengths[0].strip()
        if not raw or not raw.isascii() or not raw.isdigit():
            raise TtsError("Content-Length must be a non-negative integer", 411)
        if len(raw) > 9 or int(raw) > MAX_BODY_BYTES:
            raise TtsError(f"Request body exceeds {MAX_BODY_BYTES} bytes", 413)
        length = int(raw)
        try:
            body = self.rfile.read(length)
        except (TimeoutError, OSError) as exc:
            raise TtsError("Timed out reading request body", 408) from exc
        if len(body) != length:
            raise TtsError("Request body was truncated")
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise TtsError(f"Request body is not valid JSON: {exc}") from exc

    def do_POST(self) -> None:  # noqa: N802
        self.close_connection = True
        if not self._guard():
            return
        path = self.path.split("?", 1)[0]
        if path not in SPEECH_PATHS:
            self._error(404, f"Unknown path {path}")
            return
        state = self.state
        started = time.perf_counter()
        try:
            request = parse_speech_request(self._read_json_body(), state)
            with state.stats_lock:
                state.requests += 1
            if request["stream"]:
                self._ensure_loaded_and_revalidate(request)
                self._stream(request, started)
                return
            key = hashlib.sha256(json.dumps(
                [state.backend.kind, state.backend.model, request["format"], request["voice"], request["speed"],
                 request["text"]], ensure_ascii=False).encode("utf-8")).hexdigest()
            hit = state.cache_get(key)
            if hit is not None:
                with state.stats_lock:
                    state.cache_hits += 1
                body, ctype, voice = hit
                self._send(200, body, ctype, {**self._audio_headers(voice), "X-Arcane-Cache": "hit"})
                return
            self._ensure_loaded_and_revalidate(request)
            cancel = threading.Event()
            parts = []
            for pcm in state.iter_pcm(request["segments"], request["voice"], request["speed"], cancel):
                parts.append(pcm)
                if self._peer_closed():
                    cancel.set()
                    self.log_message("client disconnected; cancelled remaining segments")
                    return
            body, ctype = encode_audio(b"".join(parts), state.backend.sample_rate, request["format"])
        except TtsError as exc:
            self._error(exc.status, str(exc))
            return
        except Exception as exc:  # noqa: BLE001  (a model/runtime failure is a 500, never a dropped socket)
            self._error(500, f"Speech synthesis failed: {type(exc).__name__}: {exc}")
            return
        state.cache_put(key, (body, ctype, request["voice"]))
        synth_ms = (time.perf_counter() - started) * 1000.0
        self._send(200, body, ctype, {**self._audio_headers(request["voice"]), "X-Arcane-Cache": "miss",
                                      "X-Arcane-Synth-Ms": f"{synth_ms:.1f}"})

    def _ensure_loaded_and_revalidate(self, request: dict[str, Any]) -> None:
        state = self.state
        before = state.backend
        state.ensure_loaded()
        if state.backend is not before:                 # auto fell through to another engine
            request["voice"] = state.backend.resolve_voice(request["raw_voice"])

    # -- streaming -------------------------------------------------------------------------------------------
    def _stream(self, request: dict[str, Any], started: float) -> None:
        state = self.state
        cancel = threading.Event()
        chunks: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=state.max_queue_chunks)
        stats: dict[str, Any] = {"segments_total": len(request["segments"]), "segments_done": 0, "chunks": 0,
                                 "bytes": 0, "cancelled": False, "completed": False, "ttfa_ms": None}
        state.stream_finished.clear()
        state.last_stream = stats

        def put(item: tuple[str, Any]) -> bool:
            while not cancel.is_set():
                try:
                    chunks.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def produce() -> None:
            try:
                for pcm in state.iter_pcm(request["segments"], request["voice"], request["speed"], cancel, stats):
                    for offset in range(0, len(pcm), MAX_CHUNK_BYTES):
                        if not put(("pcm", pcm[offset:offset + MAX_CHUNK_BYTES])):
                            return
                put(("done", None))
            except BaseException as exc:  # noqa: BLE001  (surface to the writer, never die silently)
                put(("error", exc))

        worker = threading.Thread(target=produce, name="tts-stream", daemon=True)
        worker.start()
        headers_sent = False
        try:
            while True:
                try:
                    kind, payload = chunks.get(timeout=0.05)
                except queue.Empty:
                    if self._peer_closed():
                        raise ConnectionResetError("client disconnected")
                    if not worker.is_alive() and chunks.empty():
                        raise RuntimeError("stream producer exited without a result")
                    continue
                if kind == "error":
                    exc = payload
                    if not headers_sent:
                        status = exc.status if isinstance(exc, TtsError) else 500
                        detail = str(exc) if isinstance(exc, TtsError) else f"{type(exc).__name__}: {exc}"
                        self._error(status, f"Speech synthesis failed: {detail}")
                    else:                                   # no terminating chunk: the client sees truncation
                        self.log_message("stream aborted mid-response: %s: %s", type(exc).__name__, exc)
                    return
                if not headers_sent:
                    stats["ttfa_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
                    self.send_response(200)
                    self.send_header("Content-Type", pcm_content_type(state.backend.sample_rate))
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Accel-Buffering", "no")
                    for key, value in {**self._audio_headers(request["voice"]),
                                       "X-Arcane-TTFA-Ms": f"{stats['ttfa_ms']:.1f}"}.items():
                        self.send_header(key, value)
                    self._cors_headers()
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True
                if kind == "done":
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    stats["completed"] = True
                    return
                self.wfile.write(b"%x\r\n%s\r\n" % (len(payload), payload))
                self.wfile.flush()
                stats["chunks"] += 1
                stats["bytes"] += len(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError) as exc:
            stats["cancelled"] = True
            self.log_message("stream cancelled (%s) after %d chunks", type(exc).__name__, stats["chunks"])
        except RuntimeError as exc:
            self.log_message("stream failed: %s", exc)
        finally:
            if not stats["completed"]:
                cancel.set()
            while True:                                     # unblock a producer waiting on a full queue
                try:
                    chunks.get_nowait()
                except queue.Empty:
                    break
            worker.join(timeout=300)
            if worker.is_alive():
                _log("stream producer still running after 300 s; leaving it to finish its segment")
            state.stream_finished.set()


class ThreadingHTTPServer(_ThreadingHTTPServer):
    request_queue_size = 256


def make_server(host: str, port: int, state: TtsState, quiet: bool = False) -> ThreadingHTTPServer:
    try:
        loopback_only = _loopback_host(host)
    except ValueError:
        loopback_only = False
    handler = type("BoundTtsHandler", (Handler,), {"state": state, "quiet": quiet, "loopback_only": loopback_only})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


# -- self-test ---------------------------------------------------------------------------------------------------
def self_test() -> int:
    import http.client  # noqa: PLC0415
    import io  # noqa: PLC0415
    import wave as wave_mod  # noqa: PLC0415

    checks = 0

    def check(condition: bool, label: str) -> None:
        nonlocal checks
        if not condition:
            raise AssertionError(f"self-test failed: {label}")
        checks += 1

    def raises(fn: Callable[[], Any], status: int, label: str) -> None:
        try:
            fn()
        except TtsError as exc:
            check(exc.status == status, f"{label}: status {exc.status} != {status}")
        else:
            raise AssertionError(f"self-test failed: {label}: no TtsError")

    # 1. Zero ML imports so far (this runs under plain python3).
    check(not any(m in sys.modules for m in ("torch", "transformers", "kokoro")), "no ML module imported")

    # 2. Text cleaning.
    check(normalize_tts_text("<think>plan\nsteps</think>Hello  there.") == "Hello there.", "strip <think> block")
    check(normalize_tts_text("reasoning only</think> Answer.") == "Answer.", "orphan </think>")
    check(normalize_tts_text("Answer. <think>cut mid-thought") == "Answer.", "unterminated <think>")
    check(normalize_tts_text("<think>x</think>Hi", strip_thinking=False).startswith("<think>"), "keep thinking")
    md = "# Title\n\n- **Bold** item with [a link](https://x.y/z)\n```python\nprint(1)\n```\n> quoted `code`"
    check(normalize_tts_text(md) == "Title\nBold item with a link\nprint(1)\nquoted code", "markdown cleanup")
    raises(lambda: normalize_tts_text("<think>only thoughts</think>  \n "), 400, "empty after cleaning")
    raises(lambda: normalize_tts_text("x" * (MAX_INPUT_CHARS + 1)), 400, "over-long input")
    raises(lambda: normalize_tts_text(42), 400, "non-string input")
    check(spell_numbers("3 viewers, 1,250 likes, 2.5%").split() ==
          "three viewers, one thousand two hundred fifty likes, two point five percent".split(), "spell numbers")

    # 3. Segmentation: short first segment, 120-240 later, nothing lost, no false boundaries.
    sentence = ("Dr. Smith measured 3.14 units at 10:30, then the stream moved on to the next topic quickly. ")
    long_text = normalize_tts_text(sentence * 12)
    segments = split_tts_segments(long_text)
    check(35 <= len(segments[0]) <= 85, f"first segment length {len(segments[0])}")
    check(all(len(s) <= 240 for s in segments), "segments <= 240 chars")
    check(all(len(s) >= 120 for s in segments[1:-1]), "middle segments >= 120 chars")
    check(" ".join(segments).split() == long_text.split(), "segments preserve every word in order")
    check(not any(s.endswith(("Dr.", "3.", "10:")) for s in segments), "no cut at Dr. / 3.14 / 10:30")
    check(split_tts_segments("Short reply.") == ["Short reply."], "short text is one segment")
    words = split_tts_segments(" ".join(["word"] * 120))
    check(len(words[0]) <= 85 and all(len(s) <= 240 for s in words) and
          sum(s.count("word") for s in words) == 120, "no-punctuation text splits on whitespace")
    hard = split_tts_segments("x" * 500)
    check(len(hard[0]) == 85 and "".join(hard) == "x" * 500, "hard cut without whitespace")
    check(split_tts_segments("Line one of a list that is long enough\nline two of the same list goes on and on, "
                             "and on until it is well past the first segment limit")[0]
          == "Line one of a list that is long enough", "newline is a boundary")

    # 4. PCM16 conversion: even length, soft clip, fades, NaN.
    sr = 16000
    pcm = pcm16_bytes([0.5] * 1000, True, sr)
    check(len(pcm) == 2000 and len(pcm) % 2 == 0, "pcm16 even length")
    vals = array.array("h")
    vals.frombytes(pcm)
    if sys.byteorder != "little":
        vals.byteswap()
    fade = int(sr * FADE_MS / 1000)
    check(vals[0] == 0 and vals[-1] == 0 and vals[500] == round(0.5 * 32767), "8 ms raised-cosine fade")
    check(all(abs(vals[k]) <= abs(vals[k + 1]) for k in range(fade - 1)), "fade-in monotonic")
    clip = array.array("h")
    clip.frombytes(pcm16_bytes([3.0, -3.0, float("nan"), 0.5], False, sr))
    check(clip[0] == round(PEAK_LIMIT * math.tanh(3 / PEAK_LIMIT) * 32767) and clip[1] == -clip[0] and clip[2] == 0,
          "tanh soft clip + NaN guard")
    check(pcm16_bytes([], True, sr) == b"" and len(pcm16_bytes([0.1] * 3, True, sr)) == 6, "tiny segments")

    # 5. WAV container + duration math.
    one_second = pcm16_bytes([0.25] * sr, True, sr)
    wav = wav_bytes(one_second, sr)
    check(wav[:4] == b"RIFF" and wav[8:16] == b"WAVEfmt " and struct.unpack("<I", wav[4:8])[0] == len(wav) - 8,
          "RIFF header sizes")
    with wave_mod.open(io.BytesIO(wav)) as parsed:
        check((parsed.getnchannels(), parsed.getsampwidth(), parsed.getframerate(), parsed.getnframes())
              == (1, 2, sr, sr), "stdlib wave parses header")
        check(parsed.getnframes() / parsed.getframerate() == 1.0, "duration = frames / rate")
    check(parse_wav_pcm16(wav) == (sr, 1, one_second), "parse_wav_pcm16 round trip")
    streamed = wav[:4] + b"\xff\xff\xff\xff" + wav[8:40] + b"\xff\xff\xff\xff" + wav[44:]
    check(parse_wav_pcm16(streamed)[2] == one_second, "streamed WAV with unknown sizes")
    check(len(_resample_linear(array.array("f", [0.0] * 22050), 22050, 16000)) == 16000, "linear resample length")

    # 6. Model specs, auto resolution, devices.
    check(resolve_model_spec("Kokoro-82M") == [("kokoro", KOKORO_REPO)], "kokoro alias")
    check(resolve_model_spec("vits") == [("mms", MMS_DEFAULT)], "vits alias")
    check(resolve_model_spec("facebook/mms-tts-fra") == [("mms", "facebook/mms-tts-fra")], "mms-tts-* id")
    check(resolve_model_spec("speecht5") == [("speecht5", SPEECHT5_DEFAULT)], "speecht5 alias")
    check(resolve_model_spec("piper:/nope/voice.onnx") == [("piper", "/nope/voice.onnx")], "piper:path")
    check(resolve_model_spec("sapi") == [("system", "system")], "system alias")
    raises(lambda: resolve_model_spec("gpt2"), 400, "unknown --model")
    raises(lambda: auto_candidates(lambda kind, model: False), 503, "auto with nothing installed")
    check(auto_candidates(lambda kind, model: kind == "system") == [("system", "system")], "auto skips missing")
    check(all(kind != "tone" for kind, _ in auto_candidates(lambda kind, model: True)), "auto never picks tone")
    check([parse_device(d) for d in ("5", "XPU:5", "cuda", "cpu", "auto")] == ["xpu:5", "xpu:5", "cuda", "cpu", "auto"],
          "device spec parsing")
    try:
        parse_device("gpu0")
    except argparse.ArgumentTypeError:
        checks += 1
    else:
        raise AssertionError("self-test failed: bad device accepted")
    fake_torch = type("T", (), {"xpu": type("X", (), {"is_available": staticmethod(lambda: True),
                                                      "device_count": staticmethod(lambda: 6)}),
                                "cuda": type("C", (), {"is_available": staticmethod(lambda: False)})})
    check(resolve_torch_device("auto", fake_torch) == "xpu:0" and resolve_torch_device("xpu:5", fake_torch) == "xpu:5",
          "torch device resolution")
    raises(lambda: resolve_torch_device("xpu:6", fake_torch), 503, "invisible card")
    raises(lambda: resolve_torch_device("cuda:0", fake_torch), 503, "missing cuda")
    kokoro = KokoroBackend(KOKORO_REPO)
    check(kokoro.resolve_voice("onyx") == "am_fenrir" and kokoro.resolve_voice(None) == "af_heart" and
          len(kokoro.VOICES) == 13, "kokoro voices + OpenAI aliases")
    check(kokoro.voice_list()[-1] == {"id": "bm_lewis", "name": "Lewis", "gender": "male", "language": "en-GB"},
          "kokoro voice metadata")

    # 7. HTTP with the tone backend.
    backend = ToneBackend()
    state = TtsState([("tone", "tone")], backend=backend, max_queue_chunks=2, cache_size=8)
    server = make_server("127.0.0.1", 0, state, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    def request(method: str, path: str, payload: Any = None, headers: dict | None = None,
                raw: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
        body = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request(method, path, body=body, headers={"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
        finally:
            conn.close()

    def open_stream(payload: dict) -> tuple[socket.socket, Any, int, dict[str, str]]:
        body = json.dumps(payload).encode()
        sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        sock.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n%s" % (port, len(body), body))
        reader = sock.makefile("rb")
        status = int(reader.readline().split()[1])
        headers = {}
        while (line := reader.readline().decode("latin-1").strip()):
            key, _, value = line.partition(":")
            headers[key.strip().lower()] = value.strip()
        return sock, reader, status, headers

    def read_chunk(reader: Any) -> bytes | None:
        size = int(reader.readline().strip(), 16)
        if size == 0:
            check(reader.readline() == b"\r\n", "chunked terminator CRLF")
            return None
        data = reader.read(size)
        check(reader.read(2) == b"\r\n", "chunk CRLF")
        return data

    try:
        status, _, raw = request("GET", "/health")
        health = json.loads(raw)
        check(status == 200 and health["status"] == "ready" and health["loaded"] is False and
              health["backend"] == "tone" and health["sample_rate"] == sr and health["streaming"] is True and
              health["sample_format"] == "s16le" and "alloy" in health["voices"], "GET /health before load")
        status, _, raw = request("GET", "/v1/audio/voices")
        voices = json.loads(raw)
        check(status == 200 and voices["default_voice"] == "alloy" and
              {"id", "name", "gender", "language"} <= set(voices["voices"][0]), "GET /v1/audio/voices")

        text = "Hello from the Arcane cohost, this is a short test. It has a second sentence for the splitter."
        status, headers, wav = request("POST", "/v1/audio/speech",
                                       {"model": "tts-1", "input": text, "voice": "echo", "response_format": "wav"})
        check(status == 200 and headers["content-type"] == "audio/wav" and wav[:4] == b"RIFF" and
              int(headers["content-length"]) == len(wav), "POST wav -> complete RIFF with exact Content-Length")
        check(headers["x-arcane-audio-sample-rate"] == str(sr) and headers["x-arcane-audio-voice"] == "echo" and
              headers["x-arcane-audio-backend"] == "tone" and headers["x-arcane-audio-channels"] == "1" and
              headers["x-arcane-audio-sample-format"] == "s16le" and headers["x-arcane-cache"] == "miss",
              "audio metadata headers")
        with wave_mod.open(io.BytesIO(wav)) as parsed:
            check(parsed.getframerate() == sr and parsed.getnframes() * 2 == len(wav) - 44, "served WAV frames")
        health = json.loads(request("GET", "/health")[2])
        check(health["loaded"] is True and isinstance(health["load_ms"], float) and health["vram_bytes"] is None,
              "lazy load flips loaded + load_ms")
        calls = backend.calls
        status, headers, again = request("POST", "/audio/speech", {"model": "tone", "input": text, "voice": "echo",
                                                                     "response_format": "wav"})
        check(status == 200 and again == wav and headers["x-arcane-cache"] == "hit" and backend.calls == calls,
              "LRU cache hit skips synthesis")
        status, headers, pcm_body = request("POST", "/v1/audio/speech",
                                            {"input": text, "voice": "default", "response_format": "pcm"})
        check(status == 200 and headers["content-type"].startswith("audio/pcm; rate=16000") and
              len(pcm_body) % 2 == 0, "non-streaming pcm")

        for payload, label in (
                ({"input": text, "voice": "darth"}, "unknown voice"),
                ({"input": text, "model": "whisper-1"}, "unrelated model"),
                ({"input": text, "speed": 5}, "speed out of range"),
                ({"input": text, "speed": True}, "boolean speed"),
                ({"input": text, "stream": True, "response_format": "wav"}, "stream needs pcm"),
                ({"input": text, "response_format": "ogg"}, "unknown format"),
                ({"input": "<think>nothing to say</think>"}, "empty after think strip"),
                ({"voice": "alloy"}, "missing input"),
                ([1, 2], "non-object body")):
            status, _, raw = request("POST", "/v1/audio/speech", payload)
            check(status == 400 and "error" in json.loads(raw), f"{label} -> 400")
        status, _, raw = request("POST", "/v1/audio/speech", {"input": text, "voice": "darth"})
        check("allowed:" in json.loads(raw)["error"]["message"] and "nova" in raw.decode(), "allowed voices listed")
        status, _, _ = request("POST", "/v1/audio/speech", raw=b"{not json")
        check(status == 400, "bad JSON -> 400")
        status, _, _ = request("POST", "/v1/audio/speech", raw=b" " * (MAX_BODY_BYTES + 1))
        check(status == 413, "oversized body -> 413")
        status, _, _ = request("POST", "/v1/chat/completions", {})
        check(status == 404, "unknown path -> 404")

        # CORS + host hygiene.
        status, headers, _ = request("OPTIONS", "/v1/audio/speech", headers={
            "Origin": "null", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"})
        check(status == 204 and headers.get("access-control-allow-origin") == "null" and
              "POST" in headers.get("access-control-allow-methods", ""), "OPTIONS preflight from file://")
        status, headers, _ = request("GET", "/health", headers={"Origin": "http://localhost:5173"})
        check(status == 200 and headers.get("access-control-allow-origin") == "http://localhost:5173" and
              "X-Arcane-Audio-Sample-Rate" in headers.get("access-control-expose-headers", ""), "loopback origin")
        status, headers, _ = request("POST", "/v1/audio/speech", {"input": text},
                                     headers={"Origin": "https://evil.example"})
        check(status == 403 and "access-control-allow-origin" not in headers, "foreign origin -> 403")
        status, _, _ = request("GET", "/health", headers={"Host": "rebind.example:8010"})
        check(status == 403, "non-loopback Host -> 403 (DNS rebinding)")

        # ffmpeg formats.
        if shutil.which("ffmpeg"):
            status, headers, mp3 = request("POST", "/v1/audio/speech", {"input": "Encoded reply here.",
                                                                        "response_format": "mp3"})
            check(status == 200 and headers["content-type"] == "audio/mpeg" and
                  (mp3[:3] == b"ID3" or mp3[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")), "mp3 via ffmpeg")
            status, headers, flac = request("POST", "/v1/audio/speech", {"input": "Encoded reply here.",
                                                                         "response_format": "flac"})
            check(status == 200 and flac[:4] == b"fLaC", "flac via ffmpeg")
        else:
            print("SKIPPED ffmpeg mp3/flac encode checks (ffmpeg not on PATH)", flush=True)

        # Streaming: chunk framing, order and parity with the non-streaming body.
        stream_text = normalize_tts_text(sentence * 4)
        status, _, reference = request("POST", "/v1/audio/speech", {"input": stream_text, "voice": "nova",
                                                                     "response_format": "pcm"})
        sock, reader, status, headers = open_stream({"input": stream_text, "voice": "nova", "stream": True,
                                                     "response_format": "pcm"})
        try:
            check(status == 200 and headers.get("transfer-encoding") == "chunked" and
                  headers.get("content-type") == pcm_content_type(sr) and "x-arcane-ttfa-ms" in headers and
                  headers.get("x-arcane-audio-voice") == "nova", "stream headers")
            pieces = []
            while (piece := read_chunk(reader)) is not None:
                pieces.append(piece)
        finally:
            reader.close()
            sock.close()
        check(all(0 < len(p) <= MAX_CHUNK_BYTES and len(p) % 2 == 0 for p in pieces), "chunks even, <= 16 KiB")
        check(b"".join(pieces) == reference, "streamed PCM == non-streamed PCM (chunk order)")
        first_segment = split_tts_segments(stream_text)[0]
        first_len = len(pcm16_bytes(backend.synthesize(first_segment, "nova", 1.0), True, sr))
        check(len(pieces[0]) == min(first_len, MAX_CHUNK_BYTES), "first chunk is the short first segment")
        check(state.stream_finished.wait(10) and state.last_stream["completed"], "stream completed")

        # Cancellation: read one chunk, hang up; remaining segments must not be synthesized.
        backend.segment_delay = 0.05
        cancel_text = normalize_tts_text(sentence * 40)
        total_segments = len(split_tts_segments(cancel_text))
        calls_before = backend.calls
        sock, reader, status, _ = open_stream({"input": cancel_text, "stream": True, "response_format": "pcm"})
        check(status == 200 and bool(read_chunk(reader)), "first streamed chunk before cancel")
        sock.shutdown(socket.SHUT_RDWR)
        reader.close()
        sock.close()
        check(state.stream_finished.wait(10), "cancelled stream unwound")
        done = state.last_stream["segments_done"]
        check(not state.last_stream["completed"] and done < total_segments and
              backend.calls - calls_before < total_segments,
              f"cancel stopped synthesis ({done}/{total_segments} segments)")
        time.sleep(0.2)
        check(backend.calls - calls_before == done, "no synthesis after cancellation")
        backend.segment_delay = 0.0
        status, _, raw = request("POST", "/v1/audio/speech", {"input": "Next request works.",
                                                             "response_format": "wav"})
        check(status == 200 and raw[:4] == b"RIFF", "next request after cancel")

        # Concurrency: parallel requests serialize on the model lock.
        backend.segment_delay = 0.02
        backend.max_active = 0
        results: list[int] = []
        workers = [threading.Thread(target=lambda i=i: results.append(request(
            "POST", "/v1/audio/speech", {"input": f"Parallel request number {i}, with a clause. And more.",
                                         "response_format": "pcm"})[0])) for i in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(30)
        check(results == [200] * 4 and backend.max_active == 1, "concurrent requests serialize on the model lock")
        backend.segment_delay = 0.0
        check(not any(m in sys.modules for m in ("torch", "transformers", "kokoro")), "still no ML module imported")
    finally:
        server.shutdown()
        server.server_close()
    numpy_note = "numpy" if _numpy() is not None else "pure-python (no numpy)"
    print(f"tts_helper_server self-test OK: {checks} checks ({numpy_note})", flush=True)
    return 0


# -- main --------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="OpenAI-compatible /v1/audio/speech helper (Kokoro / MMS-VITS / "
                                             "SpeechT5 on Intel XPU, CUDA or CPU; Piper; system speech)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--model", default="auto",
                    help="auto (kokoro > mms > piper > system), kokoro, mms[:<id|dir>], facebook/mms-tts-*, "
                         "speecht5[:<id>], piper[:<voice.onnx>], system, tone")
    ap.add_argument("--device", type=parse_device, default="auto",
                    help="auto (xpu:0 > cuda:0 > cpu), cpu, xpu, xpu:N, cuda, cuda:N, or N (= xpu:N)")
    env_card = os.environ.get("ARCANE_TTS_HELPER_CARD", "")
    ap.add_argument("--card", type=int, default=int(env_card) if env_card.isdigit() else None,
                    help="XPU card alias: --card N == --device xpu:N (default: $ARCANE_TTS_HELPER_CARD)")
    ap.add_argument("--dtype", choices=DTYPES, default="auto",
                    help="auto/fp32: full-precision weights; bf16/fp16: autocast compute (opt-in)")
    ap.add_argument("--max-queue-chunks", type=int, default=4, help="Streaming backpressure queue depth (16 KiB chunks)")
    ap.add_argument("--cache-size", type=int, default=64, help="Short-utterance LRU entries (0 disables)")
    ap.add_argument("--cors-origin", action="append", default=[],
                    help="Allowed browser Origin (repeatable, '*' for any). Default: loopback origins and file://")
    ap.add_argument("--keep-thinking", action="store_true", help="Speak <think> blocks instead of stripping them")
    ap.add_argument("--preload", action="store_true", help="Load + warm the model at startup instead of lazily")
    ap.add_argument("--self-test", action="store_true",
                    help="Offline check of text cleanup, splitting, PCM/WAV, HTTP, streaming and cancellation (tone)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    device = args.device
    if args.card is not None:
        if device not in ("auto", "xpu", f"xpu:{args.card}"):
            ap.error(f"--card {args.card} conflicts with --device {device}")
        device = f"xpu:{args.card}"
    if "HF_HOME" not in os.environ and Path("/mnt/fast-ai/hf-cache/hub").is_dir():
        os.environ["HF_HOME"] = "/mnt/fast-ai/hf-cache"
    try:
        candidates = resolve_model_spec(args.model)
        state = TtsState(candidates, device, args.dtype, args.max_queue_chunks, args.cache_size,
                         strip_thinking=not args.keep_thinking, cors_origins=args.cors_origin)
        if not state.backend.available(state.backend.model):
            raise TtsError(state.backend.missing_message(), 503)
    except TtsError as exc:
        print(f"[tts-helper] {exc}", file=sys.stderr, flush=True)
        return 2
    server = make_server(args.host, args.port, state)
    stopping = threading.Event()

    def stop(_signum: int, _frame: Any) -> None:
        if stopping.is_set():
            return
        stopping.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    _log(f"listening on http://{args.host}:{server.server_address[1]} (backend={state.backend.kind}, "
         f"model={state.backend.model}, device={device}, dtype={args.dtype}; weights load "
         f"{'now' if args.preload else 'on first request'})")
    if args.preload:
        def preload() -> None:
            try:
                state.ensure_loaded()
            except TtsError as exc:
                _log(str(exc))
        threading.Thread(target=preload, name="tts-preload", daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _reap_procs()
        # Let an in-flight forward finish before the interpreter (and the device context) goes away.
        if state.model_lock.acquire(timeout=30):
            state.model_lock.release()
    return 1 if state.error else 0


if __name__ == "__main__":
    sys.exit(main())
