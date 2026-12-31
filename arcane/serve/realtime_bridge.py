"""Full-duplex voice sessions: the OpenAI Realtime JSON event subset over a cascaded STT -> LLM -> TTS pipeline.

Python stdlib only. The engines are injected; the defaults speak to `arcane-voice --serve` over loopback:

  stt_factory(on_event) -> object with configure(**cfg), append(pcm), commit(), reset(seq), cancel(), close()
      on_event gets {"type": "vad", "state": "speech_start" | "speech_end", "t_ms"}, partial / stable / final with
      "text" and "t1_ms", error, and {"type": "closed"} when the stream is lost. A window that fills up in the middle
      of an utterance gives a final with a t1_ms before the t_ms of speech_end; the last final has at least that.
      reset(seq) restarts the stream time at 0 and must be answered, in order, by {"type": "reset_ack", "seq": seq}:
      results that arrive before it are of dropped audio and ignored. A recognizer that never answers is lost.
      Without VAD every commit is answered by one final, or by one error if it could not be transcribed.
  llm.run_turn(messages, on_text=, on_tx_id=, cancel_event=, sampling=, max_tokens=)
      Holds an engine lease only while it runs, and returns once the engine is drained. Calls
      on_tx_id(tx_id, cancel) when the engine transaction starts; cancel(tx_id) sends the out-of-band X for it.
  tts.open(text, voice=, speed=) -> call with read() -> s16le mono 24 kHz bytes, and abort() from another thread.

Wire dialects (P3A default vs OpenAI GA):
  - P3A (default): flat session.* fields (voice, turn_detection, input_audio_sample_rate, modalities,
    max_response_output_tokens); emits response.audio.delta, response.audio_transcript.delta, response.audio.done,
    response.audio_transcript.done, and response.done (output content type "audio").
  - OpenAI GA: activated explicitly via ?protocol=ga / ?wire=ga on /v1/realtime (or wire_protocol="ga"),
    session.type="realtime", nested session.audio / session.output_modalities / session.max_output_tokens, or
    response.audio / response.input / response.output_modalities / response.max_output_tokens. Supports nested
    session.audio.{input.{format,turn_detection},output.{voice,speed,format}}, per-response
    response.audio.output.{voice,speed,format}, response.conversation ("auto"|"none"), inline response.input text
    messages, and conversation.item.create text messages; emits response.output_audio.delta,
    response.output_audio_transcript.delta, response.output_audio.done, response.output_audio_transcript.done, and
    response.done (output content type "output_audio") with matching response_id, item_id, output_index, content_index.
  - Unsupported options (tools, semantic_vad, non-PCM16 or non-24kHz output audio formats, speed outside [0.25, 4.0],
    text-only modalities, non-text response.input items, unknown keys) fail with a structured `error` event rather than
    being silently accepted.

Threads per session: the caller's (client events), STT reader, LLM worker (one run at a time, so a cancelled run is
drained before the next KP), TTS worker, socket writers, and a timer per utterance. close() joins them all.
"""
from __future__ import annotations

import base64
import binascii
import http.client
import importlib
import json
import math
import os
import queue
import socket
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, urlsplit

if __package__:
    from .ws_stdlib import (
        MAX_FRAME_BYTES,
        MAX_MESSAGE_BYTES,
        VIDEO_MAX_FRAME_BYTES,
        VIDEO_MAX_MESSAGE_BYTES,
        StopEvent,
        WebSocket,
        WsClosed,
        ws_connect,
        ws_upgrade,
    )
else:
    from ws_stdlib import (
        MAX_FRAME_BYTES,
        MAX_MESSAGE_BYTES,
        VIDEO_MAX_FRAME_BYTES,
        VIDEO_MAX_MESSAGE_BYTES,
        StopEvent,
        WebSocket,
        WsClosed,
        ws_connect,
        ws_upgrade,
    )

TTS_RATE = 24000
AUDIO_CHUNK_BYTES = 12 * 1024  # 256 ms of PCM; 16 KiB once base64-encoded
_MAX_TTS_BYTES = 64 * 1024 * 1024
_EVENT_RESERVE = 64            # queue room for JSON events beyond the bounded audio
_MAX_ITEMS = 256
_CONNECT_S = 2.0               # for all addresses: abort() cannot interrupt a connect, which may outlive its turn
_MAX_OUTPUT_TOKENS = 4096      # what max_response_output_tokens "inf" means: engines need a finite limit
_MANUAL_WINDOW_S = 30          # arcane-voice buffers one Whisper window (480000 samples at 16 kHz) without VAD
_MIN_THRESHOLD = 0.15          # Silero's hysteresis: speech ends below threshold - 0.15, which must stay above 0
_MIN_OFFSET_PROB = 0.05
_VAD_FRAME_MS = 32
# Use a shorter silence hold for conversations. Send every setting on reset: STT retains omitted values.
_VAD_DEFAULTS = {"type": "server_vad", "create_response": True, "interrupt_response": True,
                 "threshold": 0.5, "prefix_padding_ms": 224, "silence_duration_ms": 352}
_STT_SESSION_KEYS = ("turn_detection", "input_audio_transcription")
_SPEED_RANGE = (0.25, 4.0)
_SESSION_KEYS = frozenset({
    "type", "model", "instructions", "voice", "modalities", "output_modalities",
    "input_audio_format", "output_audio_format", "input_audio_sample_rate",
    "temperature", "max_response_output_tokens", "max_output_tokens",
    "turn_detection", "audio", "input_audio_transcription",
})
_RESPONSE_KEYS = frozenset({
    "instructions", "voice", "modalities", "output_modalities",
    "temperature", "max_response_output_tokens", "max_output_tokens",
    "conversation", "audio", "input",
})
_VAD_KEYS = frozenset({"type", "create_response", "interrupt_response",
                       "threshold", "prefix_padding_ms", "silence_duration_ms"})


class RealtimeError(ValueError):
    """A client event that cannot be honoured. Reported as an `error` event; the session goes on."""

    def __init__(self, message: str, code: str = "invalid_value", param: str | None = None) -> None:
        super().__init__(message)
        self.code, self.param = code, param


# Text --------------------------------------------------------------------------------------------------------

class ThinkStripper:
    """Removes <think>...</think>, which may be nested, from streamed text, wherever the stream is split."""

    _OPEN, _CLOSE = "<think>", "</think>"

    def __init__(self, in_think: bool = False) -> None:
        self._depth, self._trim, self._buf = int(in_think), False, ""
        self._implied = in_think  # opened by the prompt; a model that starts with the tag again opens nothing new

    def push(self, text: str) -> str:
        self._buf += text
        out = []
        while True:
            found = [(i, tag) for tag in (self._OPEN, self._CLOSE) if (i := self._buf.find(tag)) >= 0]
            if not found:
                break
            i, tag = min(found)
            out.append(self._answer(self._buf[:i]))
            self._buf = self._buf[i + len(tag):]
            if tag == self._CLOSE:
                self._depth = max(0, self._depth - 1)
            elif not self._implied:
                self._depth += 1
            self._implied, self._trim = False, True
        # Hold back a tail that may be the start of a tag.
        keep = next((n for n in range(min(len(self._buf), len(self._CLOSE) - 1), 0, -1)
                     if self._OPEN.startswith(self._buf[-n:]) or self._CLOSE.startswith(self._buf[-n:])), 0)
        cut = len(self._buf) - keep
        out.append(self._answer(self._buf[:cut]))
        self._buf = self._buf[cut:]
        return "".join(out)

    def flush(self) -> str:
        text, self._buf = self._answer(self._buf), ""
        return text

    def _answer(self, text: str) -> str:
        self._implied = self._implied and not text.strip()
        if self._depth:
            return ""
        if self._trim:
            text = text.lstrip()
            self._trim = not text
        return text


class ClauseSplitter:
    """Cuts streamed text into clauses to synthesize: a short first one for latency, longer ones for prosody.

    Joined clauses give the input back exactly, except that text without a letter or digit cannot be spoken: a
    clause of only that is dropped.
    """

    FIRST, LATER = (1, 60), (80, 200)
    _LINK = frozenset("and are but can for from has have into its not our that the their this was when which will with you your".split())
    _WIDE = "。！？；，、"
    _STRONG, _SOFT = ".!?…。！？", ",;:—；，、"
    _ABBREVIATIONS = frozenset("mr mrs ms dr prof st vs etc e.g i.e no".split())

    def __init__(self) -> None:
        self._buf, self._first = "", True

    def push(self, text: str) -> list[str]:
        self._buf += text
        clauses = []
        while cut := self._cut():
            clause, self._buf = self._buf[:cut], self._buf[cut:]
            if self._speakable(clause):
                clauses.append(clause)
                self._first = False
        return clauses

    def flush(self) -> list[str]:
        text, self._buf = self._buf, ""
        return [text] if self._speakable(text) else []

    @staticmethod
    def _speakable(text: str) -> bool:
        return any(c.isalnum() for c in text)

    def _cut(self) -> int:
        buf, (low, high) = self._buf, self.FIRST if self._first else self.LATER
        soft = 0
        # Only the opening phrase is latency-sensitive. Look at the prefix up
        # to each completed word so token boundaries cannot change the cuts.
        for end in range(low, min(high, len(buf)) + 1):
            kind = self._boundary(buf, end)
            if kind == "strong":
                return end
            if self._first:
                if kind == "soft" and (buf[end-1] in self._WIDE or len(buf[:end].split()) >= 2):
                    return end
                if end >= 15 and buf[end-1].isspace():
                    words = buf[:end].split()
                    if 3 <= len(words) <= 6 and words[-1].isalpha():
                        # Don't strand articles, auxiliaries or prepositions at
                        # the pause. Numbers and abbreviated titles wait too.
                        last = words[-1].casefold()
                        if (len(last) >= 4 and last not in self._LINK
                                and (len(words) > 4 or (len(words) == 4 and end >= 20)
                                     or (len(words) == 3 and len(last) >= 5 and end >= 15))):
                            return end
            soft = end if kind else soft
        if len(buf) <= high:
            return 0
        return soft or next((i for i in range(high, 0, -1) if buf[i - 1].isspace() and buf[:i].strip()), high)

    def _boundary(self, buf: str, end: int) -> str:
        """Whether a clause can end before index end: after a wide mark, or after one space or newline."""
        last = buf[end - 1]
        if last == "\n":
            return "strong"
        if last not in self._WIDE:
            if not last.isspace():
                return ""  # "3.14" and "1,000" are not boundaries
            words = buf[max(0, end - 24):end - 1].rstrip("\"')]”’*").split()
            word = words[-1] if words else ""
            last = word[-1:]
            if last == "." and word[:-1].lower().lstrip("(\"'") in self._ABBREVIATIONS:
                return ""
        return "strong" if last and last in self._STRONG else "soft" if last and last in self._SOFT else ""


@dataclass(frozen=True)
class Clause:
    text: str
    start_ms: int
    end_ms: int
    n_samples: int


def truncate_clauses(clauses: list[Clause], end_ms: float) -> list[Clause]:
    """What was heard by end_ms: whole clauses, and the straddling one cut in proportion at a word boundary."""
    kept = []
    for clause in clauses:
        if clause.start_ms >= end_ms:
            break
        if clause.end_ms > end_ms:
            share = (end_ms - clause.start_ms) / (clause.end_ms - clause.start_ms)
            text, n = clause.text, int(len(clause.text) * share)
            # Scripts from Thai on, CJK included, may have no spaces: without one inside, cut between characters.
            if any(c.isspace() for c in text.strip()) or all(c < "\u0e00" for c in text):
                while n and not text[n].isspace():
                    n -= 1
            text = text[:n].rstrip()
            if text:
                kept.append(replace(clause, text=text, end_ms=end_ms, n_samples=int(clause.n_samples * share)))
            break
        kept.append(clause)
    return kept


# Default engines ---------------------------------------------------------------------------------------------

class WsStt:
    """STT over the arcane-voice stream: binary s16le mono up, JSON events down."""

    _MAX_FRAME = 64 * 1024  # arcane-voice takes at most 128 KiB of audio per frame
    _KEEPALIVE_S = 5.0      # and drops a stream after 15 s without a frame

    def __init__(self, url: str, on_event: Callable[[dict], None], **ws_options: Any) -> None:
        self._ws = ws_connect(url, max_queue=64, **ws_options)
        self._on_event, self._closing = on_event, False
        self._thread = threading.Thread(target=self._read, name="realtime-stt", daemon=True)
        self._thread.start()

    def _control(self, kind: str, **fields: Any) -> None:
        self._ws.send(json.dumps({"type": kind, **fields}))

    def configure(self, **config: Any) -> None:
        self._control("config", **config)

    def append(self, pcm: bytes) -> None:
        for pos in range(0, len(pcm), self._MAX_FRAME):
            self._ws.send(pcm[pos:pos + self._MAX_FRAME])

    def commit(self) -> None:
        self._control("commit")

    def reset(self, seq: int) -> None:
        self._control("reset", seq=seq)

    def cancel(self) -> None:
        self._control("cancel")

    def close(self) -> None:
        self._closing = True
        self._ws.close()
        self._thread.join()

    def _read(self) -> None:
        try:
            while True:
                try:
                    event = json.loads(self._ws.recv(self._KEEPALIVE_S))
                except TimeoutError:
                    self._ws.ping()
                    continue
                except (ValueError, RecursionError):
                    event = None
                if isinstance(event, dict):
                    self._on_event(event)
        except WsClosed as exc:
            if not self._closing:
                self._on_event({"type": "closed", "message": str(exc)})


class _HttpCall:
    """One HTTP POST whose socket another thread can shut down at any point."""

    def __init__(self, url: str, body: dict, timeout: float, headers: dict[str, str] | None = None) -> None:
        parts = urlsplit(url)
        client = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self._conn, self._timeout = client(parts.hostname, parts.port, timeout=min(timeout, _CONNECT_S)), timeout
        self._path, self._body = parts.path or "/", json.dumps(body).encode("utf-8")
        self._headers = {"Content-Type": "application/json", **(headers or {})}
        self._lock, self._sock, self._aborted = threading.Lock(), None, False
        self._conn._create_connection = self._dial  # http.client's applies the timeout to each address anew

    def _dial(self, address: tuple[str, int], timeout: float, *_: Any) -> socket.socket:
        deadline, error = time.monotonic() + timeout, None
        for family, kind, proto, _name, target in socket.getaddrinfo(*address, type=socket.SOCK_STREAM):
            if self._aborted:
                raise ConnectionAbortedError("request aborted")
            if (remaining := deadline - time.monotonic()) <= 0:
                break
            try:
                sock = socket.socket(family, kind, proto)
            except OSError as exc:  # this host may lack the address family
                error = exc
                continue
            try:
                sock.settimeout(remaining)
                sock.connect(target)
                return sock
            except OSError as exc:
                error = exc
                sock.close()
        raise error or TimeoutError(f"no connection to {address[0]} in {timeout} s")

    def abort(self) -> None:
        with self._lock:
            self._aborted, sock = True, self._sock
        if sock is not None:
            with suppress(OSError):
                sock.shutdown(2)  # SHUT_RDWR; also ends a blocked read in the owner thread

    @contextmanager
    def response(self) -> Iterator[http.client.HTTPResponse]:
        try:
            if not self._aborted:
                self._conn.connect()
            with self._lock:
                self._sock = self._conn.sock
                if self._aborted:
                    raise ConnectionAbortedError("request aborted")
            self._sock.settimeout(self._timeout)
            self._conn.request("POST", self._path, self._body, self._headers)
            with self._conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"{self._path} returned HTTP {response.status}: {response.read(300)!r}")
                yield response
        finally:
            self._conn.close()


class _TtsCall(_HttpCall):
    def _check_headers(self, headers: Any) -> None:
        for given, expected in ((headers.get_param("rate"), str(TTS_RATE)),
                                (headers.get("X-Arcane-Audio-Sample-Rate"), str(TTS_RATE)),
                                (headers.get("X-Arcane-Audio-Channels"), "1"),
                                (headers.get("X-Arcane-Audio-Sample-Format"), "s16le")):
            if given is not None and str(given).strip().lower() != expected:
                raise RuntimeError(f"speech must be s16le mono at {TTS_RATE} Hz: got {given}, not {expected}")

    def iter_chunks(self) -> Iterator[bytes]:
        with self.response() as response:
            self._check_headers(response.headers)
            total, pending = 0, b""
            while chunk := response.read1(AUDIO_CHUNK_BYTES):
                total += len(chunk)
                if total > _MAX_TTS_BYTES:
                    raise RuntimeError("speech response is truncated or too long")
                if pending:
                    chunk, pending = pending + chunk, b""
                if len(chunk) % 2:
                    chunk, pending = chunk[:-1], chunk[-1:]
                if chunk:
                    yield chunk
            if response.length:
                raise RuntimeError("speech response is truncated or too long")
            if pending:
                raise RuntimeError("speech is not whole 16-bit samples")

    def read(self) -> bytes:
        return b"".join(self.iter_chunks())


class HttpTts:
    def __init__(self, base_url: str, *, timeout: float = 60.0, headers: dict[str, str] | None = None,
                 **body: Any) -> None:
        self._url, self._timeout, self._body = base_url.rstrip("/") + "/v1/audio/speech", timeout, body
        self._headers = headers

    def open(self, text: str, voice: str, *, speed: float | None = None) -> _TtsCall:
        stripped = text.strip()
        # Stream chunked PCM when the clause contains multiple sentences so the first streams before later ones
        # synthesize; single-sentence clauses synthesize in one Kokoro call and keep exact duration for truncate().
        stream = any(c in stripped[:-1] for c in ".!?\n") if len(stripped) > 1 else False
        payload = {**self._body, "input": text, "voice": voice, "response_format": "pcm", "stream": stream}
        if speed is not None:
            payload["speed"] = speed
        return _TtsCall(self._url, payload, self._timeout, self._headers)


class LeasedLlm:
    """In-process engine. lease(cancel_event) is a context manager that yields the engine, held for one turn only.

    generate(engine, messages, on_text=, on_tx_id=, cancel_event=, sampling=, max_tokens=) must return after the
    engine is drained, and call on_tx_id(tx_id) once its transaction is active.
    """

    def __init__(self, lease: Callable[[threading.Event], Any], generate: Callable[..., Any]) -> None:
        self._lease, self._generate = lease, generate
        self.last_prompt_video_telemetry: dict[str, Any] | None = None

    def run_turn(self, messages: list[dict], *, on_tx_id: Callable, cancel_event: threading.Event, **options) -> Any:
        with self._lease(cancel_event) as engine:
            # Transaction ids count per engine, so a late cancel must go to the engine that issued the id.
            def cancel(tx_id: int) -> Any:
                return engine.send_cancel(timeout=0.25, tx_id=tx_id)
            try:
                return self._generate(engine, messages, cancel_event=cancel_event,
                                      on_tx_id=lambda tx_id: on_tx_id(tx_id, cancel), **options)
            finally:
                vpt = getattr(engine, "last_prompt_video_telemetry", None)
                self.last_prompt_video_telemetry = dict(vpt) if isinstance(vpt, dict) else None


class HttpLlm:
    """/v1/chat/completions over SSE. The server leases a slot per request; a closed socket makes it send X."""

    def __init__(self, base_url: str, model: str | None = None, *, timeout: float = 300.0,
                 headers: dict[str, str] | None = None, **body: Any) -> None:
        self._url, self._timeout = base_url.rstrip("/") + "/v1/chat/completions", timeout
        self._body = {**({"model": model} if model else {}), **body}
        self._serial, self._headers = 0, headers

    def run_turn(self, messages: list[dict], *, on_text: Callable[[str], None], on_tx_id: Callable,
                 cancel_event: threading.Event, sampling: dict | None, max_tokens: int) -> Any:
        # Greedy has to be explicit: with no temperature the server may apply the checkpoint's sampling defaults.
        call = _HttpCall(self._url, {**self._body, "messages": messages, "max_tokens": max_tokens, "stream": True,
                                     **(sampling or {"temperature": 0})}, self._timeout, self._headers)
        self._serial += 1
        on_tx_id(self._serial, lambda _tx_id: call.abort())
        reason = None
        with call.response() as response:
            while not cancel_event.is_set() and (line := response.readline(1 << 20)):
                data = line.removeprefix(b"data:").strip()
                if data == b"[DONE]":
                    return reason
                if not line.startswith(b"data:") or not data:
                    continue
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(f"generation failed: {event['error']}")
                for choice in event.get("choices") or ():
                    reason = choice.get("finish_reason") or reason
                    if text := (choice.get("delta") or {}).get("content"):
                        on_text(text)
        if reason is None and not cancel_event.is_set():
            raise RuntimeError("generation stream ended early")
        return reason


# Session -----------------------------------------------------------------------------------------------------

@dataclass
class _Item:
    id: str
    role: str
    text: str = ""
    played_clauses: list[Clause] = field(default_factory=list)
    clauses: list[Clause] = field(default_factory=list)  # as synthesized, so that every cut has the real timing
    heard_ms: float = float("inf")
    t_commit: float | None = None       # set only on accepted audio-transcript items
    t_stt_done: float | None = None
    vad_hold_ms: float | None = None
    detected_language: str = ""

    def cut(self, end_ms: float) -> None:
        """Keep what was heard by end_ms. What an earlier cut removed does not come back."""
        self.heard_ms = min(self.heard_ms, end_ms)
        self.played_clauses = truncate_clauses(self.clauses, self.heard_ms)
        self.text = "".join(c.text for c in self.played_clauses)


@dataclass(frozen=True)
class _ResponseSpec:
    instructions: str | None = None
    voice: str | None = None
    speed: float | None = None
    temperature: float | None = None
    has_temperature: bool = False
    max_tokens: int | str | None = None
    input_messages: tuple[dict[str, str], ...] | None = None
    conversation: str = "auto"


@dataclass(eq=False)
class _Utterance:
    """Committed input without a transcript yet. Times are STT stream times, and unknown without VAD."""
    id: str
    start_ms: int | None
    last_ms: int | None  # a final up to here or later is the last one; None also while the end is still unknown
    timer: threading.Timer | None = None
    respond: bool = False  # a response.create waits for this transcript
    respond_spec: _ResponseSpec | None = None
    expired: bool = False  # reported as failed; stays in the queue to absorb the answer that STT still owes
    t_commit: float = 0.0            # time.monotonic() at manual commit or VAD speech_end
    t_stt_done: float | None = None  # time.monotonic() when its final transcript was produced
    vad_hold_ms: float | None = None
    configured_language: str = ""    # session language at commit time (not a later session's)
    detected_language: str = ""      # language reported for this utterance's own final(s)


@dataclass(eq=False)
class _Turn:
    epoch: int
    response_id: str
    item: _Item           # in the conversation from the start of the turn, without text until its end
    messages: list[dict]  # the conversation when the turn was created
    ga: bool = False
    voice: str = "af_heart"
    speed: float | None = None
    temperature: float | None = None
    max_tokens: int | str = 512
    store_in_conversation: bool = True
    halted: bool = False  # by us. llm_cancel_ev does not tell: the engine sets that one itself when it finishes
    llm_cancel_ev: threading.Event = field(default_factory=threading.Event)
    tx: tuple[int, Callable] | None = None  # the running engine transaction, until its X has been sent
    tts_call: Any = None
    llm_running: bool = False
    samples: int = 0    # synthesized
    delivered: int = 0  # taken by the socket writer
    t_commit: float = 0.0
    t_stt_done: float | None = None
    t_llm_first_tok: float | None = None
    t_first_clause: float | None = None
    t_tts_first_done: float | None = None
    t_first_audio_delta: float | None = None
    vad_hold_ms: float | None = None
    language: str = ""
    status: str = "in_progress"
    spec: _ResponseSpec = field(default_factory=_ResponseSpec)
    source_items: tuple[_Item, ...] = ()
    committed_text: list[Clause] = field(default_factory=list)
    text_sealed: bool = False
    text_lock: threading.Lock = field(default_factory=threading.Lock)
    video_prompt_telemetry: dict[str, Any] | None = None

    @property
    def clauses(self) -> list[Clause]:
        return self.item.clauses

    @property
    def tag(self) -> str:
        return f"audio:{self.epoch}"

    @property
    def ref(self) -> dict:
        return {"response_id": self.response_id, "item_id": self.item.id, "output_index": 0, "content_index": 0}


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def _omni_vision_module() -> Any:
    """Lazy stdlib-only loader for omni_vision_policy (keeps AST imports strictly stdlib + ws_stdlib)."""
    if __package__:
        return importlib.import_module(".omni_vision_policy", __package__)
    return importlib.import_module("omni_vision_policy")


def _resolve_video_callbacks(
    ov: Any,
    session_id: str,
    *,
    video_pipeline_factory: Callable[[str], Any] | None = None,
    video_encoder_fn: Callable[..., Any] | None = None,
    video_prefill_fn: Callable[..., Any] | None = None,
) -> Any:
    """Resolve and validate session-bound native encoder + prefill callbacks (#796).

    Returns an ``OmniVideoCallbacks`` instance only when BOTH real encoder and prefill callbacks are
    explicitly wired for ``session_id``; returns ``None`` (fail-closed) otherwise.
    """
    if callable(video_pipeline_factory):
        bound = video_pipeline_factory(session_id)
        if bound is None:
            return None
        if isinstance(bound, ov.OmniVideoCallbacks):
            return bound if bound.is_valid(session_id) else None
        if isinstance(bound, dict):
            enc = bound.get("encode_slices") or bound.get("encoder_fn")
            pre = bound.get("prefill_chunk") or bound.get("prefill_fn")
            enc_f = bound.get("encode_frame")
            pre_f = bound.get("prefill_frame")
            sid = bound.get("session_id", session_id)
            has_slice_pair = callable(enc) and callable(pre)
            has_frame_pair = callable(enc_f) and callable(pre_f)
            if (has_slice_pair or has_frame_pair) and (not sid or sid == session_id):
                return ov.OmniVideoCallbacks(
                    encode_slices=enc if has_slice_pair else None,
                    prefill_chunk=pre if has_slice_pair else None,
                    encode_frame=enc_f if has_frame_pair else None,
                    prefill_frame=pre_f if has_frame_pair else None,
                    session_id=session_id,
                    on_reset=bound.get("on_reset") if callable(bound.get("on_reset")) else None,
                    on_close=bound.get("on_close") if callable(bound.get("on_close")) else None,
                )
            return None
        if isinstance(bound, (tuple, list)) and len(bound) == 2 and callable(bound[0]) and callable(bound[1]):
            return ov.OmniVideoCallbacks(encode_slices=bound[0], prefill_chunk=bound[1], session_id=session_id)
        return None
    if callable(video_encoder_fn) and callable(video_prefill_fn):
        return ov.OmniVideoCallbacks(
            encode_slices=video_encoder_fn,
            prefill_chunk=video_prefill_fn,
            session_id=session_id,
        )
    return None


class RealtimeSession:
    """One voice conversation. run() blocks until the client leaves or the socket's stop event is set."""

    def __init__(self, ws: WebSocket, *, stt_factory: Callable[[Callable[[dict], None]], Any] | None, llm: Any,
                 tts: Any = None,
                 model: str = "arcane", instructions: str = "", voice: str = "af_heart", max_tokens: int = 512,
                 starts_in_think: bool = False, final_timeout_s: float = 5.0, idle_s: float = 30.0,
                 join_timeout_s: float = 10.0, reset_timeout_s: float = 10.0,
                 wire_protocol: str = "p3a", supports_video: bool = False, video_policy: str = "full",
                 video_session_config: dict[str, Any] | None = None,
                 video_frame_handler: Callable[[Any, Any], Any] | None = None,
                 video_pipeline_factory: Callable[[str], Any] | None = None,
                 video_encoder_fn: Callable[..., Any] | None = None,
                 video_prefill_fn: Callable[..., Any] | None = None) -> None:
        proto = wire_protocol.strip().lower() if isinstance(wire_protocol, str) else ""
        if proto not in ("p3a", "beta", "ga"):
            raise ValueError(f"wire_protocol must be 'p3a', 'beta', or 'ga', got {wire_protocol!r}")
        self.ws, self._stt_factory, self._llm, self._tts = ws, stt_factory, llm, tts
        self._starts_in_think, self._final_timeout, self._idle = starts_in_think, final_timeout_s, idle_s
        self._join_timeout, self._reset_timeout = join_timeout_s, reset_timeout_s
        self._ga = proto == "ga"
        self._speed: float | None = None
        self.config: dict[str, Any] = {
            "id": _id("sess"), "object": "realtime.session", "model": model,
            "modalities": ["audio", "text"] if tts is not None else ["text"],
            "instructions": instructions, "voice": voice, "input_audio_format": "pcm16",
            "output_audio_format": "pcm16", "input_audio_sample_rate": TTS_RATE, "temperature": None,
            "max_response_output_tokens": max_tokens,
            "turn_detection": dict(_VAD_DEFAULTS) if stt_factory is not None else None}
        # Issue #796: fail closed unless BOTH real session-bound encoder + prefill callbacks are wired.
        self._supports_video = False
        self._video_session: Any = None
        self._video_frame_handler = video_frame_handler
        if bool(supports_video):
            ov = _omni_vision_module()
            callbacks = _resolve_video_callbacks(
                ov,
                self.config["id"],
                video_pipeline_factory=video_pipeline_factory,
                video_encoder_fn=video_encoder_fn,
                video_prefill_fn=video_prefill_fn,
            )
            if callbacks is not None:
                raw_video_cfg = dict(video_session_config) if video_session_config is not None else {}
                raw_video_cfg.setdefault("policy", video_policy)
                vcfg = ov.OmniVideoPolicyConfig.from_dict(raw_video_cfg, param_prefix="video_session_config")
                self._video_session = ov.OmniVideoStreamSession(self.config["id"], vcfg, callbacks=callbacks)
                self._supports_video = True
        self._lock = threading.RLock()  # guards all state below; held only for non-blocking work
        self._depth, self._post = 0, []
        self.turn_epoch = 0
        self.items: list[_Item] = []
        self._turn: _Turn | None = None
        self._draining: _Turn | None = None  # cancelled, but the engine has not let go yet
        self._listening = False              # the user is speaking, or has appended audio in manual mode
        self._item_id: str | None = None     # of the utterance being spoken
        self._start_ms: int | None = None    # and its start in STT stream time
        self._awaiting: deque[_Utterance] = deque()
        self._parts: list[str] = []          # finals of an utterance that is longer than one STT window
        self._parts_language = ""            # detected language of those partial-window finals
        self._parts_ms: int | None = None    # t1_ms of the latest of them
        # _respond: the transcript a response.create waited for is there, but later commits are still transcribed.
        self._respond = self._unanswered = False
        self._respond_spec: _ResponseSpec | None = None
        self._closed = False
        self._input_ms = 0.0
        self._manual_samples = 0             # buffered by STT, in manual mode
        self._stt: Any = None
        self._stt_base_ms = 0                # session time at which the STT stream time was last reset to 0
        self._reset_seq = 0
        self._reset_pending: int | None = None  # STT results are stale until this reset is acknowledged
        self._timers: list[threading.Timer] = []
        self._reset_timers: list[threading.Timer] = []
        self._stt_language_sent = False
        self._stt_multilingual: bool | None = None
        # Pending STT config transactions awaiting reset ack or rollback, FIFO by reset seq:
        # (seq, prev_stt_keys, new_stt_keys, prev_lang_sent, new_lang_sent)
        self._pending_stt_configs: deque[tuple[int, dict[str, Any], dict[str, Any], bool, bool]] = deque()
        self._pending_audio_items: list[_Item] = []
        self.last_turn_latency: dict[str, Any] | None = None
        self._llm_q: queue.SimpleQueue = queue.SimpleQueue()
        self._tts_q: queue.SimpleQueue = queue.SimpleQueue()
        self._threads = [threading.Thread(target=loop, name=f"realtime-{name}", daemon=True)
                         for name, loop in (("llm", self._llm_loop), ("tts", self._tts_loop))]
        if self._supports_video:
            self._threads.append(threading.Thread(target=self._video_loop, name="realtime-video", daemon=True))

    def supports_video(self) -> bool:
        return bool(self._supports_video)

    @property
    def video_session(self) -> Any:
        return self._video_session

    @property
    def state(self) -> str:
        with self._lock:
            if self._closed:
                return "CLOSED"
            if self._turn is not None:
                return "SPEAKING" if self._turn.clauses else "THINKING"
            if self._draining is not None:
                return "CANCELLING"
            return "LISTENING" if self._listening else "TRANSCRIBING" if self._live else "IDLE"

    @property
    def _live(self) -> list[_Utterance]:
        return [u for u in self._awaiting if not u.expired]

    @contextmanager
    def _section(self) -> Iterator[None]:
        """The state lock. What must not run under it (socket shutdown, engine X, STT sends) goes to _post."""
        post: list[Callable[[], Any]] = []
        with self._lock:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if not self._depth:
                    post, self._post = self._post, []
        for action in post:
            with suppress(Exception):
                action()

    def _emit(self, kind: str, **fields: Any) -> None:
        """Queue one event without blocking. Under the state lock, so events keep the order of state changes."""
        with suppress(WsClosed):
            self.ws.send(json.dumps({"type": kind, "event_id": _id("event"), **fields}, ensure_ascii=False),
                         reserve=_EVENT_RESERVE, timeout=0)

    def _error(self, message: str, code: str, param: str | None = None, event_id: Any = None,
               kind: str = "invalid_request_error") -> None:
        self._emit("error", error={"type": kind, "code": code, "message": message, "param": param,
                                   "event_id": event_id if isinstance(event_id, str) else None})

    # Lifecycle

    def run(self) -> None:
        with self._lock:
            if self._closed:
                return
            for thread in self._threads:
                thread.start()
        code, reason = 1000, ""
        try:
            if self.ws.closing:
                return
            if self._stt_factory is not None:
                try:
                    stt = self._stt_factory(self._on_stt_event)
                    with self._lock:
                        if not self._closed:
                            self._stt, stt = stt, None  # from here on close() closes it
                    if stt is not None:
                        stt.close()
                        return
                    initial_stt_config = self._stt_config(self.config)
                    self._stt.configure(**initial_stt_config)
                    if initial_stt_config.get("language"):
                        with self._section():
                            self._stt_language_sent = True
                except Exception as exc:
                    self._error(f"speech recognition is unavailable: {exc}", "stt_unavailable", kind="server_error")
                    code, reason = 1011, "speech recognition unavailable"
                    return
            self._emit("session.created", session=self._session_payload())
            while True:
                try:
                    message = self.ws.recv(self._idle)
                except TimeoutError:
                    if time.monotonic() - self.ws.last_rx > 2.5 * self._idle:
                        code, reason = 1001, "client is gone"  # two Pings unanswered
                        return
                    self.ws.ping()
                    continue
                self._on_client_message(message)
        except WsClosed as exc:
            code, reason = exc.code, exc.reason
        finally:
            self.close(code, reason)

    def close(self, code: int = 1000, reason: str = "") -> None:
        """Cancel the turn, close both sockets and join every thread. Idempotent."""
        with self._section():
            if self._closed:
                return
            self._closed = True
            if self._turn is not None:
                self._halt(self._turn)
                self._turn = None
            for timer in (*self._timers, *self._reset_timers):
                timer.cancel()
        self.ws.start_close(code, reason)
        self._llm_q.put(None)
        self._tts_q.put(None)
        if self._video_session is not None:
            with suppress(Exception):
                self._video_session.audio_gate.set_audio_busy(False)
            with suppress(Exception):
                self._video_session.close()
        if self._stt is not None:
            with suppress(Exception):
                self._stt.cancel()
            with suppress(Exception):
                self._stt.close()
        self.ws.close(code, reason)
        for thread in (*self._threads, *self._timers, *self._reset_timers):
            if thread.ident is not None:
                thread.join(self._join_timeout)

    def _start_timer(self, timers: list[threading.Timer], delay: float, fn: Callable,
                     arg: Any) -> threading.Timer | None:
        if self._closed:
            return None
        timer = threading.Timer(delay, fn, (arg,))
        timer.daemon = True
        timers[:] = [t for t in timers if t.is_alive()] + [timer]
        timer.start()
        return timer

    # Client events

    def _on_client_message(self, message: str | bytes) -> None:
        event_id = None
        try:
            try:
                event = json.loads(message) if isinstance(message, str) else None
            except (ValueError, RecursionError):
                event = None
            if not isinstance(event, dict):
                raise RealtimeError("Expected a JSON object in a text message", "invalid_json")
            event_id = event.get("event_id")
            kind = event.get("type")
            handler = self._HANDLERS.get(kind) if isinstance(kind, str) else None
            if handler is None:
                raise RealtimeError(f"Unknown event type {str(kind)[:100]!r}", "unknown_event", "type")
            handler(self, event)
        except RealtimeError as exc:
            self._error(str(exc), exc.code, exc.param, event_id)
        except WsClosed as exc:  # of the STT stream; our own socket never raises here
            self._lose_stt(str(exc))
        except Exception as exc:
            self._error(f"{type(exc).__name__}: {exc}", "server_error", None, event_id, "server_error")

    def _session_payload(self) -> dict[str, Any]:
        lang = (self.config.get("input_audio_transcription") or {}).get("language") or ""
        if not self._ga:
            payload = dict(self.config)
            if not lang:
                payload.pop("input_audio_transcription", None)
            if self._supports_video and self._video_session is not None:
                payload["video"] = self._video_session.public_config()
            return payload
        input_payload: dict[str, Any] = {
            "format": {"type": "audio/pcm", "rate": self.config["input_audio_sample_rate"]},
            "turn_detection": self.config["turn_detection"],
        }
        if lang:
            input_payload["transcription"] = {"language": lang}
        payload = {
            "id": self.config["id"],
            "object": "realtime.session",
            "type": "realtime",
            "model": self.config["model"],
            "instructions": self.config["instructions"],
            "output_modalities": list(self.config["modalities"]),
            "temperature": self.config["temperature"],
            "max_output_tokens": self.config["max_response_output_tokens"],
            "audio": {
                "input": input_payload,
                "output": {
                    "format": {"type": "audio/pcm", "rate": TTS_RATE},
                    "voice": self.config["voice"],
                    "speed": 1.0 if self._speed is None else self._speed,
                },
            },
        }
        if self._supports_video and self._video_session is not None:
            payload["video"] = self._video_session.public_config()
        return payload

    def stats(self) -> dict[str, Any]:
        with self._section():
            out = {"state": self.state, "turn_epoch": self.turn_epoch,
                   "last_turn_latency": self.last_turn_latency}
            if self._supports_video and self._video_session is not None:
                out["video"] = self._video_session.stats()
            return out

    @staticmethod
    def _is_number(value: Any, low: float, high: float) -> bool:
        return type(value) in (int, float) and low <= value <= high

    def _validate_modalities(self, value: Any, param: str) -> list[str]:
        if (not isinstance(value, list) or not value
                or any(not isinstance(m, str) for m in value)
                or len(set(value)) != len(value)):
            raise RealtimeError(f"{param} must be a non-empty list of unique modality names", param=param)
        unknown = [m for m in value if m not in ("audio", "text")]
        if unknown:
            raise RealtimeError(f"{param} contains unsupported modality {unknown[0]!r}", "unsupported_value", param)
        if self._tts is None:
            if "audio" in value:
                raise RealtimeError(
                    'Audio output over /v1/realtime requires --voice-server http://HOST:PORT '
                    '(use modalities=["text"] for native omni text/video sessions)',
                    "voice_server_required", param)
            return list(value)
        if "audio" not in value:
            raise RealtimeError(f'{param} must include "audio" (text-only output is not supported)',
                                "unsupported_value", param)
        return list(value)

    @staticmethod
    def _validate_audio_format(value: Any, param: str, *, allowed_rates: tuple[int, ...]) -> int | None:
        if value == "pcm16":
            return None
        if not isinstance(value, dict):
            raise RealtimeError(f'{param} must be "pcm16" or {{"type": "audio/pcm", "rate": ...}}',
                                "unsupported_value", param)
        if value.get("type") != "audio/pcm":
            raise RealtimeError(f'{param}.type must be "audio/pcm"', "unsupported_value", f"{param}.type")
        extra = set(value) - {"type", "rate"}
        if extra:
            bad = sorted(extra)[0]
            raise RealtimeError(f"Unsupported audio format option {bad!r}", "unsupported_value", f"{param}.{bad}")
        if "rate" in value:
            rate = value["rate"]
            if type(rate) is not int or rate not in allowed_rates:
                rates = " or ".join(str(r) for r in allowed_rates)
                raise RealtimeError(f"{param}.rate must be the integer {rates}", "unsupported_value", f"{param}.rate")
            return rate
        return None

    @classmethod
    def _validate_audio_output(cls, value: Any, param: str) -> tuple[str | None, float | None]:
        if not isinstance(value, dict):
            raise RealtimeError(f"{param} must be an object", param=param)
        extra = set(value) - {"voice", "speed", "format"}
        if extra:
            bad = sorted(extra)[0]
            raise RealtimeError(f"Unsupported audio output option {bad!r}", "unsupported_value", f"{param}.{bad}")
        voice = None
        if "voice" in value:
            if not isinstance(value["voice"], str) or not value["voice"]:
                raise RealtimeError(f"{param}.voice must be a voice name", param=f"{param}.voice")
            voice = value["voice"]
        speed = None
        if "speed" in value:
            raw_speed = value["speed"]
            if not cls._is_number(raw_speed, *_SPEED_RANGE):
                raise RealtimeError(
                    f"{param}.speed must be a number from {_SPEED_RANGE[0]} to {_SPEED_RANGE[1]}",
                    param=f"{param}.speed")
            speed = float(raw_speed)
        if "format" in value:
            cls._validate_audio_format(value["format"], f"{param}.format", allowed_rates=(TTS_RATE,))
        return voice, speed

    @staticmethod
    def _validate_language(value: Any, param: str) -> str:
        """'' or None clears; otherwise ISO-639-1, 'haw'/'yue', 'english' or 'auto' (case-insensitive)."""
        if value is None:
            return ""
        if not isinstance(value, str):
            raise RealtimeError(f"{param} must be a string or null", param=param)
        if (not value.isascii() or value != value.strip()
                or any(ord(c) < 32 or ord(c) == 127 for c in value)):
            raise RealtimeError(f"{param} must be an ISO-639-1 code or 'auto' without whitespace or control characters",
                                param=param)
        lang = value.lower()
        if lang in ("", "auto", "english", "haw", "yue") or (len(lang) == 2 and lang.isalpha()):
            return lang
        raise RealtimeError(
            f"{param} must be a two-letter ISO-639-1 code (e.g. 'en', 'fr'), 'haw', 'yue' or 'auto'", param=param)

    @classmethod
    def _validate_transcription(cls, value: Any, param: str) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise RealtimeError(f"{param} must be an object or null", param=param)
        extra = set(value) - {"language"}
        if extra:
            bad = sorted(extra)[0]
            raise RealtimeError(f"Unsupported {param} option {bad!r}", "unsupported_value", f"{param}.{bad}")
        lang = cls._validate_language(value["language"], f"{param}.language") if "language" in value else ""
        return {"language": lang} if lang else {}

    @classmethod
    def _validate_turn_detection(cls, current: dict | None, vad: Any, param: str) -> dict | None:
        if vad is None:
            return None
        if not isinstance(vad, dict) or vad.get("type", "server_vad") != "server_vad":
            raise RealtimeError(f'{param} must be null or {{"type": "server_vad"}}', param=param)
        extra = set(vad) - _VAD_KEYS
        if extra:
            bad = sorted(extra)[0]
            raise RealtimeError(f"Unsupported turn_detection option {bad!r}", "unsupported_value", f"{param}.{bad}")
        merged = {**(current or _VAD_DEFAULTS), **vad}
        for name in ("create_response", "interrupt_response"):
            if not isinstance(merged[name], bool):
                raise RealtimeError(f"turn_detection.{name} must be a boolean", param=f"{param}.{name}")
        for name, high in (("threshold", 1), ("prefix_padding_ms", 10000), ("silence_duration_ms", 10000)):
            low = _VAD_FRAME_MS if name == "silence_duration_ms" else 0
            if not cls._is_number(merged[name], low, high):
                raise RealtimeError(f"turn_detection.{name} must be a number from {low} to {high}",
                                    param=f"{param}.{name}")
        if merged["threshold"] <= _MIN_THRESHOLD:
            raise RealtimeError(f"turn_detection.threshold must be above {_MIN_THRESHOLD}: speech ends "
                                f"{_MIN_THRESHOLD} below it, so it would never end",
                                param=f"{param}.threshold")
        return merged

    @staticmethod
    def _parse_message_item(raw: Any, param: str) -> tuple[str | None, str, str]:
        if not isinstance(raw, dict):
            raise RealtimeError(f"{param} must be an object", param=param)
        if raw.get("type") != "message":
            raise RealtimeError(f'{param}.type must be "message"', "unsupported_value", f"{param}.type")
        extra = set(raw) - {"type", "role", "content", "id", "status"}
        if extra:
            bad = sorted(extra)[0]
            raise RealtimeError(f"Unsupported message item field {bad!r}", "unsupported_value", f"{param}.{bad}")
        role = raw.get("role")
        if role not in ("user", "assistant", "system"):
            raise RealtimeError(f'{param}.role must be "user", "assistant", or "system"', param=f"{param}.role")
        item_id = raw.get("id")
        if item_id is not None and (not isinstance(item_id, str) or not item_id):
            raise RealtimeError(f"{param}.id must be a non-empty string", param=f"{param}.id")
        if "status" in raw and not isinstance(raw["status"], str):
            raise RealtimeError(f"{param}.status must be a string", param=f"{param}.status")
        content = raw.get("content")
        if not isinstance(content, list) or not content:
            raise RealtimeError(f"{param}.content must be a non-empty list", param=f"{param}.content")
        allowed_part_types = ("output_text", "text") if role == "assistant" else ("input_text", "text")
        parts: list[str] = []
        for idx, part in enumerate(content):
            p_param = f"{param}.content[{idx}]"
            if not isinstance(part, dict):
                raise RealtimeError(f"{p_param} must be an object", param=p_param)
            if part.get("type") not in allowed_part_types:
                expected = " or ".join(f'"{t}"' for t in allowed_part_types)
                raise RealtimeError(f"{p_param}.type must be {expected}", "unsupported_value", f"{p_param}.type")
            p_extra = set(part) - {"type", "text"}
            if p_extra:
                bad = sorted(p_extra)[0]
                raise RealtimeError(f"Unsupported content part field {bad!r}", "unsupported_value",
                                    f"{p_param}.{bad}")
            text = part.get("text")
            if not isinstance(text, str):
                raise RealtimeError(f"{p_param}.text must be a string", param=f"{p_param}.text")
            parts.append(text)
        return item_id, role, "".join(parts)

    def _on_session_update(self, event: dict) -> None:
        update, new = event.get("session"), {}

        def take(name: str, valid: Callable[[Any], bool], expected: str) -> None:
            if name in update:
                if not valid(update[name]):
                    raise RealtimeError(f"session.{name} must be {expected}", param=f"session.{name}")
                new[name] = update[name]

        if not isinstance(update, dict):
            raise RealtimeError("session must be an object", param="session")
        allowed_keys = _SESSION_KEYS | {"video"} if self._supports_video else _SESSION_KEYS
        extra = set(update) - allowed_keys
        if extra:
            bad = sorted(extra)[0]
            raise RealtimeError(f"Unsupported session option {bad!r}", "unsupported_value", f"session.{bad}")
        next_video_cfg: Any = None
        if "video" in update:
            ov = _omni_vision_module()
            try:
                next_video_cfg = ov.OmniVideoPolicyConfig.from_dict(
                    update["video"], base=self._video_session.config, param_prefix="session.video")
            except ov.OmniVideoError as exc:
                raise RealtimeError(str(exc), exc.code, exc.param or "session.video") from None
        ga_hint = False
        if "type" in update:
            if update["type"] != "realtime":
                raise RealtimeError('session.type must be "realtime"', "unsupported_value", "session.type")
            ga_hint = True
        if "model" in update and update["model"] != self.config["model"]:
            raise RealtimeError("session.model cannot be changed on an active session",
                                "unsupported_value", "session.model")
        take("instructions", lambda v: isinstance(v, str), "a string")
        take("voice", lambda v: isinstance(v, str) and bool(v), "a voice name")
        for name in ("input_audio_format", "output_audio_format"):
            take(name, lambda v: v == "pcm16", '"pcm16"')
        take("input_audio_sample_rate", lambda v: type(v) is int and v in (16000, 24000),
             "the integer 16000 or 24000")
        take("temperature", lambda v: v is None or self._is_number(v, 0, 2), "a number from 0 to 2, or null")
        take("max_response_output_tokens", lambda v: v == "inf" or (type(v) is int and 1 <= v <= 1 << 20),
             'a positive integer or "inf"')
        if "max_output_tokens" in update:
            ga_hint = True
            val = update["max_output_tokens"]
            if not (val == "inf" or (type(val) is int and 1 <= val <= 1 << 20)):
                raise RealtimeError('session.max_output_tokens must be a positive integer or "inf"',
                                    param="session.max_output_tokens")
            if "max_response_output_tokens" in new and new["max_response_output_tokens"] != val:
                raise RealtimeError("session.max_output_tokens conflicts with session.max_response_output_tokens",
                                    param="session.max_output_tokens")
            new["max_response_output_tokens"] = val
        if "modalities" in update:
            new["modalities"] = self._validate_modalities(update["modalities"], "session.modalities")
        if "output_modalities" in update:
            ga_hint = True
            mods = self._validate_modalities(update["output_modalities"], "session.output_modalities")
            if "modalities" in new and set(new["modalities"]) != set(mods):
                raise RealtimeError("session.output_modalities conflicts with session.modalities",
                                    param="session.output_modalities")
            new["modalities"] = mods
        if "turn_detection" in update:
            new["turn_detection"] = self._validate_turn_detection(
                self.config["turn_detection"], update["turn_detection"], "session.turn_detection")
        new_tr: dict[str, str] | None = None
        tr_lang_param = "session.input_audio_transcription.language"
        if "input_audio_transcription" in update:
            new_tr = self._validate_transcription(update["input_audio_transcription"],
                                                 "session.input_audio_transcription")
        new_speed: float | None = None
        if "audio" in update:
            ga_hint = True
            audio = update["audio"]
            if not isinstance(audio, dict):
                raise RealtimeError("session.audio must be an object", param="session.audio")
            audio_extra = set(audio) - {"input", "output"}
            if audio_extra:
                bad = sorted(audio_extra)[0]
                raise RealtimeError(f"Unsupported session.audio option {bad!r}",
                                    "unsupported_value", f"session.audio.{bad}")
            if "input" in audio:
                ain = audio["input"]
                if not isinstance(ain, dict):
                    raise RealtimeError("session.audio.input must be an object", param="session.audio.input")
                ain_extra = set(ain) - {"format", "turn_detection", "transcription"}
                if ain_extra:
                    bad = sorted(ain_extra)[0]
                    raise RealtimeError(f"Unsupported session.audio.input option {bad!r}",
                                        "unsupported_value", f"session.audio.input.{bad}")
                if "format" in ain:
                    rate = self._validate_audio_format(
                        ain["format"], "session.audio.input.format", allowed_rates=(16000, 24000))
                    if rate is not None:
                        if "input_audio_sample_rate" in new and new["input_audio_sample_rate"] != rate:
                            raise RealtimeError(
                                "session.audio.input.format.rate conflicts with session.input_audio_sample_rate",
                                param="session.audio.input.format.rate")
                        new["input_audio_sample_rate"] = rate
                if "turn_detection" in ain:
                    vad = self._validate_turn_detection(
                        self.config["turn_detection"], ain["turn_detection"], "session.audio.input.turn_detection")
                    if "turn_detection" in new and new["turn_detection"] != vad:
                        raise RealtimeError(
                            "session.audio.input.turn_detection conflicts with session.turn_detection",
                            param="session.audio.input.turn_detection")
                    new["turn_detection"] = vad
                if "transcription" in ain:
                    ga_tr = self._validate_transcription(ain["transcription"],
                                                        "session.audio.input.transcription")
                    if new_tr is not None and new_tr != ga_tr:
                        raise RealtimeError(
                            "session.audio.input.transcription conflicts with session.input_audio_transcription",
                            param="session.audio.input.transcription")
                    new_tr = ga_tr
                    tr_lang_param = "session.audio.input.transcription.language"
            if "output" in audio:
                voice, speed = self._validate_audio_output(audio["output"], "session.audio.output")
                if voice is not None:
                    if "voice" in new and new["voice"] != voice:
                        raise RealtimeError("session.audio.output.voice conflicts with session.voice",
                                            param="session.audio.output.voice")
                    new["voice"] = voice
                if speed is not None:
                    new_speed = speed
        if new_tr is not None:
            new["input_audio_transcription"] = new_tr
        req_lang = (new_tr or {}).get("language", "")
        if req_lang and self._stt_multilingual is False and req_lang not in ("en", "english"):
            raise RealtimeError(
                f"speech recognition model is English-only and does not support language {req_lang!r}",
                param=tr_lang_param)
        seq, prev_stt_keys = None, None
        with self._section():
            prev_config = self.config
            prev_lang_sent = self._stt_language_sent
            next_config = {**prev_config, **new}
            old_stt = self._stt_config(prev_config)
            stt_config = self._stt_config(next_config)
            new_lang_sent = prev_lang_sent or bool(stt_config.get("language"))
            old_lang = (prev_config.get("input_audio_transcription") or {}).get("language") or ""
            new_lang = (next_config.get("input_audio_transcription") or {}).get("language") or ""
            self.config = next_config
            if next_video_cfg is not None and self._video_session is not None:
                self._video_session.update_config(next_video_cfg)
            if ga_hint:
                self._ga = True
            if new_speed is not None:
                self._speed = new_speed
            if old_lang != new_lang:
                self._pending_audio_items.clear()
            if self._stt is not None and stt_config != old_stt:
                prev_stt_keys = self._snapshot_stt_keys(prev_config)
                new_stt_keys = self._snapshot_stt_keys(next_config)
                seq = self._reset_input()  # a new config drops the audio STT has buffered
                self._pending_stt_configs.append(
                    (seq, prev_stt_keys, new_stt_keys, prev_lang_sent, new_lang_sent))
        if seq is not None:
            try:
                self._stt.configure(**stt_config)
                with self._section():
                    still_pending = any(entry[0] == seq for entry in self._pending_stt_configs)
                    if still_pending and stt_config.get("language"):
                        self._stt_language_sent = True
                self._stt.reset(seq)
                if not still_pending:
                    # Rejected inline during configure(): error and rollback are already emitted.
                    return
            except Exception as exc:  # its state is unknown now, so the update is not acknowledged
                with self._section():
                    self._pending_stt_configs = deque(
                        entry for entry in self._pending_stt_configs if entry[0] != seq)
                    if prev_stt_keys is not None and not any(
                            entry[0] > seq for entry in self._pending_stt_configs):
                        self._restore_stt_keys(prev_stt_keys)
                        self._stt_language_sent = prev_lang_sent
                self._lose_stt(str(exc))
                return
        with self._section():
            self._emit("session.updated", session=self._session_payload())

    @staticmethod
    def _snapshot_stt_keys(config: dict[str, Any]) -> dict[str, Any]:
        return {k: (dict(config[k]) if isinstance(config[k], dict) else config[k])
                for k in _STT_SESSION_KEYS if k in config}

    def _restore_stt_keys(self, snapshot: dict[str, Any]) -> None:
        for k in _STT_SESSION_KEYS:
            if k in snapshot:
                v = snapshot[k]
                self.config[k] = dict(v) if isinstance(v, dict) else v
            else:
                self.config.pop(k, None)

    def _stt_config(self, config: dict, send_empty_language: bool = False) -> dict:
        vad, tuning = config["turn_detection"], {}
        if vad is not None:
            overhang_ms = int(vad["silence_duration_ms"])
            # Leave ~256 ms before speech_end so Whisper finishes before overhang expires.
            speculative_ms = (max(32, min(128, overhang_ms - 256)) if overhang_ms >= 288
                              else max(32, overhang_ms // 2) if overhang_ms >= 192 else 0)
            tuning = {"partial_interval_ms": 0, "emit_empty_final": True,
                      "speculative_silence_ms": speculative_ms,
                      "pre_roll_ms": int(vad["prefix_padding_ms"]), "overhang_ms": overhang_ms,
                      "onset_prob": vad["threshold"],
                      "offset_prob": max(_MIN_OFFSET_PROB, round(vad["threshold"] - _MIN_THRESHOLD, 4))}
        out = {"vad": "off" if vad is None else "silero", "encoding": "pcm_s16le",
               "sample_rate": config["input_audio_sample_rate"], **tuning}
        tr = config.get("input_audio_transcription")
        lang = tr.get("language") if isinstance(tr, dict) else None
        if lang:
            out["language"] = lang
        elif send_empty_language or self._stt_language_sent:
            out["language"] = ""
        return out

    def _reset_input(self) -> int:
        """Forget all input without a transcript. Returns the seq to reset STT with."""
        while self._awaiting:
            utterance = self._take_awaiting()
            if not utterance.expired:
                self._fail(utterance, "The audio was discarded before it was transcribed", "input_audio_discarded",
                           "invalid_request_error")
        if self._respond:
            self._error("The audio to respond to was discarded", "input_audio_discarded")
        self._listening = self._respond = False
        self._respond_spec = self._item_id = self._start_ms = self._parts_ms = None
        self._manual_samples = 0
        self._parts.clear()
        self._parts_language = ""
        self._pending_audio_items.clear()
        for timer in self._reset_timers:
            timer.cancel()
        self._stt_base_ms = int(self._input_ms)
        self._reset_seq += 1
        self._reset_pending = self._reset_seq
        self._start_timer(self._reset_timers, self._reset_timeout, self._on_reset_timeout, self._reset_seq)
        return self._reset_seq

    def _on_append(self, event: dict) -> None:
        if self._stt is None:
            raise RealtimeError("Audio input streaming over /v1/realtime requires --voice-server http://HOST:PORT",
                                "voice_server_required", "audio")
        try:
            pcm = base64.b64decode(event.get("audio"), validate=True)
        except (TypeError, ValueError, binascii.Error):
            pcm = b"\0"
        if len(pcm) % 2:
            raise RealtimeError("audio must be base64 of whole 16-bit samples", "invalid_audio", "audio")
        samples, rate = len(pcm) // 2, self.config["input_audio_sample_rate"]
        with self._section():
            if self.config["turn_detection"] is None and pcm:
                if self._manual_samples + samples > _MANUAL_WINDOW_S * rate:
                    raise RealtimeError(f"Without turn detection the input audio buffer holds {_MANUAL_WINDOW_S} s. "
                                        "This audio was not added: commit or clear the buffer first",
                                        "audio_limit_exceeded", "audio")
                self._manual_samples += samples
                self._listening = True
            self._input_ms += samples * 1000 / rate
        if pcm:
            self._stt.append(pcm)

    def _on_commit(self, event: dict) -> None:
        if self._stt is None:
            raise RealtimeError("Audio input streaming over /v1/realtime requires --voice-server http://HOST:PORT",
                                "voice_server_required")
        with self._section():
            # With VAD on, only speech is buffered: outside of it STT has nothing to commit and would send no final.
            if not self._listening:
                raise RealtimeError("The input audio buffer is empty", "input_audio_buffer_commit_empty")
            self._commit_input(None, via_vad=False)
        self._stt.commit()

    def _on_clear(self, event: dict) -> None:
        if self._stt is None:
            with self._section():
                self._reset_input()
                self._emit("input_audio_buffer.cleared")
            return
        with self._section():
            seq = self._reset_input()
        try:
            self._stt.reset(seq)
        except Exception as exc:  # it may still have the audio, so the clear is not acknowledged
            self._lose_stt(str(exc))
            return
        with self._section():
            self._emit("input_audio_buffer.cleared")

    def _on_response_create(self, event: dict) -> None:
        options = event.get("response", {})
        if not isinstance(options, dict):
            raise RealtimeError("response must be an object", param="response")
        extra = set(options) - _RESPONSE_KEYS
        if extra:
            bad = sorted(extra)[0]
            raise RealtimeError(f"Unsupported response option {bad!r}", "unsupported_value", f"response.{bad}")
        ga_hint = False
        instructions = options.get("instructions")
        if instructions is not None and not isinstance(instructions, str):
            raise RealtimeError("response.instructions must be a string", param="response.instructions")
        voice: str | None = None
        if "voice" in options:
            if not isinstance(options["voice"], str) or not options["voice"]:
                raise RealtimeError("response.voice must be a voice name", param="response.voice")
            voice = options["voice"]
        if "modalities" in options:
            mods = self._validate_modalities(options["modalities"], "response.modalities")
        else:
            mods = None
        if "output_modalities" in options:
            ga_hint = True
            omods = self._validate_modalities(options["output_modalities"], "response.output_modalities")
            if mods is not None and set(mods) != set(omods):
                raise RealtimeError("response.output_modalities conflicts with response.modalities",
                                    param="response.output_modalities")
        has_temperature, temperature = False, None
        if "temperature" in options:
            has_temperature, temperature = True, options["temperature"]
            if temperature is not None and not self._is_number(temperature, 0, 2):
                raise RealtimeError("response.temperature must be a number from 0 to 2, or null",
                                    param="response.temperature")
        max_tokens: int | str | None = None
        if "max_response_output_tokens" in options:
            val = options["max_response_output_tokens"]
            if not (val == "inf" or (type(val) is int and 1 <= val <= 1 << 20)):
                raise RealtimeError('response.max_response_output_tokens must be a positive integer or "inf"',
                                    param="response.max_response_output_tokens")
            max_tokens = val
        if "max_output_tokens" in options:
            ga_hint = True
            val = options["max_output_tokens"]
            if not (val == "inf" or (type(val) is int and 1 <= val <= 1 << 20)):
                raise RealtimeError('response.max_output_tokens must be a positive integer or "inf"',
                                    param="response.max_output_tokens")
            if max_tokens is not None and max_tokens != val:
                raise RealtimeError("response.max_output_tokens conflicts with response.max_response_output_tokens",
                                    param="response.max_output_tokens")
            max_tokens = val
        conversation = options.get("conversation", "auto")
        if conversation not in ("auto", "none"):
            raise RealtimeError('response.conversation must be "auto" or "none"', param="response.conversation")
        speed: float | None = None
        if "audio" in options:
            ga_hint = True
            audio = options["audio"]
            if not isinstance(audio, dict):
                raise RealtimeError("response.audio must be an object", param="response.audio")
            audio_extra = set(audio) - {"output"}
            if audio_extra:
                bad = sorted(audio_extra)[0]
                raise RealtimeError(f"Unsupported response.audio option {bad!r}",
                                    "unsupported_value", f"response.audio.{bad}")
            if "output" in audio:
                out_voice, out_speed = self._validate_audio_output(audio["output"], "response.audio.output")
                if out_voice is not None:
                    if voice is not None and voice != out_voice:
                        raise RealtimeError("response.audio.output.voice conflicts with response.voice",
                                            param="response.audio.output.voice")
                    voice = out_voice
                if out_speed is not None:
                    speed = out_speed
        input_messages: tuple[dict[str, str], ...] | None = None
        if "input" in options:
            ga_hint = True
            raw_input = options["input"]
            if not isinstance(raw_input, list):
                raise RealtimeError("response.input must be a list", param="response.input")
            parsed: list[dict[str, str]] = []
            for idx, raw_item in enumerate(raw_input):
                _iid, role, text = self._parse_message_item(raw_item, f"response.input[{idx}]")
                parsed.append({"role": role, "content": text})
            input_messages = tuple(parsed)
        spec = _ResponseSpec(
            instructions=instructions, voice=voice, speed=speed,
            temperature=temperature, has_temperature=has_temperature, max_tokens=max_tokens,
            input_messages=input_messages, conversation=conversation)
        with self._section():
            if self._turn is not None or self._respond or any(u.respond for u in self._live):
                raise RealtimeError("A response is already in progress", "conversation_already_has_active_response")
            if spec.input_messages is not None or spec.conversation == "none":
                if not self._messages(spec.instructions, spec.input_messages, spec.conversation):
                    raise RealtimeError("The conversation is empty", "conversation_empty")
                if ga_hint:
                    self._ga = True
                self._start_turn(spec)
            elif live := self._live:
                if ga_hint:
                    self._ga = True
                live[-1].respond, live[-1].respond_spec = True, spec  # once it is transcribed
            elif not self._messages(spec.instructions):
                raise RealtimeError("The conversation is empty", "conversation_empty")
            else:
                if ga_hint:
                    self._ga = True
                self._start_turn(spec)

    def _on_item_create(self, event: dict) -> None:
        if event.get("previous_item_id") is not None:
            raise RealtimeError("conversation.item.create does not support previous_item_id insertion",
                                "unsupported_value", "previous_item_id")
        item_id, role, text = self._parse_message_item(event.get("item"), "item")
        if role == "system":
            raise RealtimeError('conversation.item.create item.role must be "user" or "assistant"',
                                param="item.role")
        with self._section():
            item = _Item(item_id or _id("item"), role, text)
            self._add_item(item)
            self._pending_audio_items.clear()
            content_type = "output_text" if role == "assistant" else "input_text"
            payload = {"id": item.id, "object": "realtime.item", "type": "message", "role": role,
                       "status": "completed", "content": [{"type": content_type, "text": text}]}
            self._emit("conversation.item.added" if self._ga else "conversation.item.created", item=payload)

    def _on_response_cancel(self, event: dict) -> None:
        with self._section():
            turn = self._turn
            if turn is None or event.get("response_id") not in (None, turn.response_id):
                raise RealtimeError("There is no such active response", "response_cancel_not_active", "response_id")
            self._end_turn(turn, "cancelled")

    def _on_truncate(self, event: dict) -> None:
        item_id, end_ms, index = event.get("item_id"), event.get("audio_end_ms"), event.get("content_index", 0)
        if type(index) is not int or index != 0:
            raise RealtimeError("content_index must be 0", param="content_index")
        if type(end_ms) is not int or end_ms < 0:
            raise RealtimeError("audio_end_ms must be a nonnegative integer", param="audio_end_ms")
        with self._section():
            if self._turn is not None and self._turn.item.id == item_id:
                self._end_turn(self._turn, "cancelled", truncate_ms=end_ms)  # the client has stopped playing it
                return
            item = next((i for i in self.items if i.id == item_id and i.role == "assistant"), None)
            if item is None:
                raise RealtimeError("No such assistant item", "item_not_found", "item_id")
            old_text = item.text
            item.cut(end_ms)
            self._emit("conversation.item.truncated", item_id=item_id, content_index=0, audio_end_ms=end_ms)
            # Issue #784: late truncate vs VAD auto-response race. If the next turn already snapshotted this
            # assistant item before the client's receiver-playout cutoff arrived and has not spoken yet,
            # refresh its queued prompt in-place (before LLM start) or supersede the silent pre-audio turn.
            active = self._turn
            if active is not None and item.text != old_text and item in active.source_items and not active.clauses:
                if not active.llm_running:
                    active.messages = self._messages(
                        active.spec.instructions, active.spec.input_messages,
                        active.spec.conversation, items=active.source_items)
                else:
                    self._respond, self._respond_spec = True, active.spec
                    self._end_turn(active, "cancelled", reason="item_truncated")

    def _on_video_append(self, event: dict) -> None:
        if not self._supports_video or self._video_session is None:
            raise RealtimeError("Video input is not enabled for this session", "unsupported_value", "type")
        ov = _omni_vision_module()
        raw_b64 = event.get("rgb_base64") if "rgb_base64" in event else event.get("frame")
        if not isinstance(raw_b64, str):
            raise RealtimeError("rgb_base64 must be a base64 string", "invalid_video_frame", "rgb_base64")
        try:
            rgb_bytes = base64.b64decode(raw_b64, validate=True)
        except (TypeError, ValueError, binascii.Error):
            raise RealtimeError("rgb_base64 must be valid base64", "invalid_video_frame", "rgb_base64") from None
        width = event.get("width")
        height = event.get("height")
        timestamp_ms = event.get("timestamp_ms")
        request_hd = event.get("request_hd", False)
        if not isinstance(request_hd, bool):
            raise RealtimeError("request_hd must be a boolean", "invalid_video_frame", "request_hd")
        hd_reason = event.get("hd_reason", "")
        if not isinstance(hd_reason, str):
            raise RealtimeError("hd_reason must be a string", "invalid_video_frame", "hd_reason")
        metadata = event.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise RealtimeError("metadata must be an object or null", "invalid_video_frame", "metadata")
        with self._section():
            try:
                receipt = self._video_session.append_frame(
                    width, height, rgb_bytes,
                    timestamp_ms=timestamp_ms,
                    force_hd=request_hd,
                    hd_reason=hd_reason,
                    metadata=metadata,
                )
            except ov.OmniVideoError as exc:
                raise RealtimeError(str(exc), exc.code, exc.param) from None
            self._emit(
                "input_video_buffer.appended",
                frame_seq=receipt.frame_seq,
                timestamp_ms=receipt.timestamp_ms,
                status=receipt.status,
                pipeline_stages=list(receipt.pipeline_stages),
                policy=receipt.decision.policy,
                scope_label=receipt.decision.scope_label,
                max_slice_nums=receipt.decision.max_slice_nums,
                dropped_stale=receipt.dropped_stale,
                pending_frames=receipt.pending_frames,
                is_fresh_full_detail=receipt.decision.is_fresh_full_detail,
                is_hd_frame=receipt.decision.is_hd_frame,
                hd_reason=receipt.decision.hd_reason,
            )

    def _on_video_request_hd(self, event: dict) -> None:
        if not self._supports_video or self._video_session is None:
            raise RealtimeError("Video input is not enabled for this session", "unsupported_value", "type")
        ov = _omni_vision_module()
        reason = event.get("reason", "on_demand")
        with self._section():
            try:
                info = self._video_session.request_hd(reason=reason)
            except ov.OmniVideoError as exc:
                raise RealtimeError(str(exc), exc.code, exc.param) from None
            self._emit("input_video_buffer.hd_requested", **info)

    def _on_video_clear(self, event: dict) -> None:
        if not self._supports_video or self._video_session is None:
            raise RealtimeError("Video input is not enabled for this session", "unsupported_value", "type")
        with self._section():
            epoch = self._video_session.cancel(reason="client_cleared")
            self._emit("input_video_buffer.cleared", cancel_epoch=epoch)

    def _on_video_reset(self, event: dict) -> None:
        if not self._supports_video or self._video_session is None:
            raise RealtimeError("Video input is not enabled for this session", "unsupported_value", "type")
        with self._section():
            epoch = self._video_session.reset(reason="client_reset")
            self._emit("input_video_buffer.reset", cancel_epoch=epoch)

    _HANDLERS: dict[str, Callable[[RealtimeSession, dict], None]] = {
        "session.update": _on_session_update,
        "input_audio_buffer.append": _on_append,
        "input_audio_buffer.commit": _on_commit,
        "input_audio_buffer.clear": _on_clear,
        "input_video_buffer.append": _on_video_append,
        "input_video_buffer.request_hd": _on_video_request_hd,
        "input_video_buffer.clear": _on_video_clear,
        "input_video_buffer.reset": _on_video_reset,
        "response.create": _on_response_create,
        "response.cancel": _on_response_cancel,
        "conversation.item.create": _on_item_create,
        "conversation.item.truncate": _on_truncate,
    }

    # Speech recognition

    def _on_stt_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "ready":
            with self._section():
                multilingual = event.get("multilingual")
                self._stt_multilingual = multilingual if isinstance(multilingual, bool) else None
        elif kind == "reset_ack":
            with self._section():
                if type(event.get("seq")) is int:
                    seq = event["seq"]
                    while self._pending_stt_configs and self._pending_stt_configs[0][0] <= seq:
                        self._pending_stt_configs.popleft()
                    if seq == self._reset_pending:
                        self._reset_pending = None
                        for timer in self._reset_timers:
                            timer.cancel()
                        for utterance in self._awaiting:  # committed since the reset
                            self._expect_final(utterance)
        elif kind in ("vad", "final"):  # partial and stable are not used
            with self._section():
                if self._reset_pending is not None:
                    return  # of audio from before the reset
                if kind == "vad":
                    self._on_vad(event)
                else:
                    lang = event.get("language")
                    detected = lang if isinstance(lang, str) and lang else ""
                    self._on_final(str(event.get("text") or "").strip(), self._ms(event, "t1_ms"), detected)
        elif kind == "error":
            raw_msg = str(event.get("message") or event.get("error") or "")
            code, message = event.get("code"), f"speech recognition: {raw_msg}"
            is_commit_err = code in ("commit_failed", "transcribe_failed") or raw_msg.startswith(
                ("commit failed", "transcribe failed")
            )
            is_config_err = (
                not is_commit_err
                and code not in ("audio_limit_exceeded", "stream_backpressure")
                and (
                    code in ("invalid_config", "config_rejected", "invalid_language")
                    or raw_msg.startswith((
                        "config rejected:", "language must be", "unknown language:", "task must be", "task '",
                        "sample_rate must be", "encoding must be", "vad must be",
                        "invalid vad/streaming config values",
                    ))
                )
            )
            with self._section():
                if is_config_err and self._pending_stt_configs:
                    # Native handle_config is atomic: a rejected config left STT on the prior config.
                    # Pop the oldest transaction; revert STT keys only if no newer pending update superseded it.
                    popped = self._pending_stt_configs.popleft()
                    if not any(entry[0] > popped[0] for entry in self._pending_stt_configs):
                        self._restore_stt_keys(popped[1])
                        self._stt_language_sent = popped[3]
                    self._pending_audio_items.clear()
                    self._error(message, code if isinstance(code, str) and code else "stt_error", kind="server_error")
                # Consume the oldest awaiting commit only on commit/transcribe errors (not append/audio errors).
                elif is_commit_err and self._awaiting and self._reset_pending is None:
                    utterance = self._take_awaiting()
                    if utterance.expired:
                        return  # late error for an already timed-out manual commit tombstone
                    self._error(message, code if isinstance(code, str) and code else "stt_error", kind="server_error")
                    self._fail(utterance, message, "transcription_failed", "server_error")
                    self._maybe_respond()
                else:
                    self._error(message, code if isinstance(code, str) and code else "stt_error", kind="server_error")
        elif kind == "closed":
            self._lose_stt(str(event.get("message")))

    @staticmethod
    def _ms(event: dict, *names: str) -> int | None:
        return next((int(event[n]) for n in names if type(event.get(n)) is int
                     or (type(event.get(n)) is float and math.isfinite(event[n]))), None)

    def _lose_stt(self, message: str) -> None:
        self._error(f"speech recognition was lost: {message}", "stt_unavailable", kind="server_error")
        self.ws.stop(1011, "speech recognition lost")

    def _on_reset_timeout(self, seq: int) -> None:
        with self._section():
            if self._reset_pending == seq and not self._closed:
                self._lose_stt("it did not acknowledge a reset")

    def _on_vad(self, event: dict) -> None:
        at = self._ms(event, "t_ms", "ms", "audio_ms", "t1_ms", "t0_ms")
        with self._section():
            vad = self.config["turn_detection"]
            if vad is None or self._closed:
                return
            shown = int(self._input_ms) if at is None else self._stt_base_ms + at
            if event.get("state") == "speech_start" and not self._listening:
                self._listening, self._item_id, self._start_ms = True, _id("item"), at
                turn = self._turn if vad["interrupt_response"] else None
                if turn is not None:
                    self._halt(turn)  # flushes the queued audio first, so that these events are next on the wire
                self._emit("input_audio_buffer.speech_started", audio_start_ms=shown, item_id=self._item_id)
                if turn is not None:
                    self._end_turn(turn, "cancelled", reason="turn_detected")
                    # The user went on before hearing anything: answer both parts, or this one if it was a noise.
                    self._unanswered = self._unanswered or not turn.item.text
            elif event.get("state") == "speech_end" and self._listening:
                self._emit("input_audio_buffer.speech_stopped", audio_end_ms=shown, item_id=self._item_id)
                # It ended with this much silence. After a final from within that there is nothing left to transcribe.
                silence = (int(vad["silence_duration_ms"]) + _VAD_FRAME_MS // 2) // _VAD_FRAME_MS * _VAD_FRAME_MS
                self._commit_input(None if at is None else at - silence, via_vad=True)
                self._close_if_transcribed()
            elif event.get("state") == "speech_end" and self._awaiting and self._awaiting[-1].last_ms is None:
                self._awaiting[-1].last_ms = at  # the end of speech that the client committed
                self._close_if_transcribed()

    def _commit_input(self, last_ms: int | None, *, via_vad: bool = False) -> None:
        now = time.monotonic()
        vad = self.config["turn_detection"]
        vad_hold_ms = float(vad["silence_duration_ms"]) if via_vad and vad is not None else None
        tr = self.config.get("input_audio_transcription") or {}
        utterance = _Utterance(self._item_id or _id("item"), self._start_ms, last_ms,
                              t_commit=now, vad_hold_ms=vad_hold_ms,
                              configured_language=tr.get("language", "") or "")
        # An answer that is not audible yet has not been announced to the client.
        live = self._live
        previous = (live[-1].id if live else
                    next((item.id for item in reversed(self.items) if item.role == "user" or item.clauses), None))
        self._listening, self._item_id, self._start_ms, self._manual_samples = False, None, None, 0
        self._awaiting.append(utterance)
        self._emit("input_audio_buffer.committed", item_id=utterance.id, previous_item_id=previous)
        if self._reset_pending is None:  # else from the acknowledgement on: until then STT is busy with older audio
            self._expect_final(utterance)

    def _expect_final(self, utterance: _Utterance) -> None:
        # With VAD the recognizer sends no final for an utterance without words, so do not wait for one forever.
        utterance.timer = self._start_timer(self._timers, self._final_timeout, self._on_final_timeout, utterance)

    def _on_final_timeout(self, utterance: _Utterance) -> None:
        with self._section():
            if self._closed or utterance.expired or utterance not in self._awaiting:
                return
            if self.config["turn_detection"] is not None:
                while self._complete("") is not utterance:
                    pass
            else:
                # Every manual commit is answered, in order. The late answer must not be taken for the next commit's.
                for late in self._live:
                    late.expired = True
                    if late.timer is not None:
                        late.timer.cancel()
                    self._fail(late, "speech recognition did not answer in time", "transcription_failed",
                               "server_error")
                    if late is utterance:
                        break
            self._maybe_respond()

    def _close_if_transcribed(self) -> None:
        """Do not wait for another final if the one of a full window was the last."""
        last_ms = self._awaiting[0].last_ms
        if self._parts_ms is not None and last_ms is not None and self._parts_ms >= last_ms:
            self._complete("")
            self._maybe_respond()

    def _on_final(self, text: str, t1_ms: int | None, language: str = "") -> None:
        with self._section():
            if self._closed:
                return
            if self._awaiting:
                start_ms = self._awaiting[0].start_ms
                if self._awaiting[0].expired:
                    self._take_awaiting()  # this is its late answer
                    return
                if t1_ms is not None and start_ms is not None and t1_ms < start_ms:
                    return  # late too: of an utterance before, which has been completed without it
            vad, part = self.config["turn_detection"] is not None, False
            # Only speech that started before the end of the final can be in it. The utterances before had no words.
            starts = [u.start_ms for u in self._awaiting][1:] + ([self._start_ms] if self._listening else [])
            for start_ms in starts:
                cur_last = self._awaiting[0].last_ms if self._awaiting else None
                if (
                    t1_ms is None
                    or start_ms is None
                    or t1_ms < start_ms
                    or (cur_last is not None and t1_ms <= cur_last)
                    or not self._awaiting
                ):
                    break
                self._complete("")
                if self._respond:
                    self._maybe_respond()
            if self._awaiting:
                # Speech ends before its last final, so with VAD a final without a known end is of a full window too.
                last_ms = self._awaiting[0].last_ms
                part = vad and t1_ms is not None and (last_ms is None or t1_ms < last_ms)
                if not part:
                    self._complete(text, language)
            elif self._listening and vad:
                # One STT window is full, and the user still speaks. If it ends before that, it is late.
                part = t1_ms is None or self._start_ms is None or t1_ms >= self._start_ms
            # else it is late too: its utterance has been completed without it, and nothing else was committed
            if part:
                self._parts.append(text)
                self._parts_ms = t1_ms
                if language:
                    self._parts_language = language
            self._maybe_respond()

    def _take_awaiting(self) -> _Utterance:
        utterance = self._awaiting.popleft()
        self._parts.clear()
        self._parts_language = ""
        self._parts_ms = None
        if utterance.timer is not None:
            utterance.timer.cancel()
        return utterance

    def _complete(self, text: str, language: str = "") -> _Utterance:
        """Finish the oldest utterance without a transcript, with its last final."""
        text = " ".join(part for part in (*self._parts, text) if part)
        parts_language = self._parts_language
        utterance = self._take_awaiting()
        if text:
            utterance.t_stt_done = time.monotonic()
            utterance.detected_language = (language or parts_language or utterance.detected_language
                                          or utterance.configured_language)
        self._emit("conversation.item.input_audio_transcription.completed", item_id=utterance.id, content_index=0,
                   transcript=text)
        if text:
            item = _Item(utterance.id, "user", text, t_commit=utterance.t_commit,
                         t_stt_done=utterance.t_stt_done, vad_hold_ms=utterance.vad_hold_ms,
                         detected_language=utterance.detected_language)
            self._add_item(item)
            self._pending_audio_items.append(item)
            if len(self._pending_audio_items) > _MAX_ITEMS:
                del self._pending_audio_items[:len(self._pending_audio_items) - _MAX_ITEMS]
            self._unanswered = True
        else:
            # An empty/suppressed final never lends its timing or language to a later response.
            self._pending_audio_items.clear()
        if utterance.respond:
            self._respond, self._respond_spec = True, utterance.respond_spec
        return utterance

    def _fail(self, utterance: _Utterance, message: str, code: str, kind: str) -> None:
        """Report that there will be no transcript, and so no answer to a response.create that waits for it."""
        self._pending_audio_items.clear()
        self._emit("conversation.item.input_audio_transcription.failed", item_id=utterance.id,
                   content_index=0, error={"type": kind, "code": code, "param": None, "message": message})
        if utterance.respond:
            utterance.respond, utterance.respond_spec = False, None
            self._error(f"There is no transcript to respond to: {message}", code, kind=kind)

    def _add_item(self, item: _Item) -> None:
        self.items.append(item)
        if len(self.items) > _MAX_ITEMS:  # half at once: every cut costs the engine its cached prefix
            del self.items[:_MAX_ITEMS // 2]
            live_ids = {i.id for i in self.items}
            self._pending_audio_items[:] = [i for i in self._pending_audio_items if i.id in live_ids]

    # Responses

    def _maybe_respond(self) -> None:
        vad = self.config["turn_detection"]
        auto = self._unanswered and not self._listening and not self._live and vad is not None and vad["create_response"]
        if self._closed or not (auto or self._respond):
            return
        if self._turn is None:
            spec = self._respond_spec or _ResponseSpec()
            if self._messages(spec.instructions, spec.input_messages, spec.conversation):
                self._start_turn(spec)
            else:
                self._respond = self._unanswered = False
                self._respond_spec = None
                self._error("No speech was recognized, so there is nothing to respond to", "conversation_empty")
        elif vad is not None and vad["interrupt_response"]:
            # Starts the new turn; otherwise it starts after this one.
            self._end_turn(self._turn, "cancelled", reason="turn_detected")

    def _start_turn(self, spec: _ResponseSpec | None = None) -> None:
        spec = spec or _ResponseSpec()
        self.turn_epoch += 1
        self._respond = self._unanswered = False
        self._respond_spec = None
        item = _Item(_id("item"), "assistant")
        store = spec.conversation != "none"
        now = time.monotonic()
        src = (self._pending_audio_items[-1]
               if self._pending_audio_items and spec.input_messages is None and store else None)
        self._pending_audio_items.clear()
        if src is not None and src.t_commit is not None:
            t_commit, t_stt_done = src.t_commit, src.t_stt_done
            vad_hold_ms, language = src.vad_hold_ms, src.detected_language
        else:
            t_commit, t_stt_done = now, None
            vad_hold_ms, language = None, ""
        source_items = () if (spec.input_messages is not None or not store) else tuple(self.items)
        turn = self._turn = _Turn(
            self.turn_epoch, _id("resp"), item,
            self._messages(spec.instructions, spec.input_messages, spec.conversation, items=source_items),
            ga=self._ga,
            voice=spec.voice if spec.voice is not None else self.config["voice"],
            speed=spec.speed if spec.speed is not None else self._speed,
            temperature=spec.temperature if spec.has_temperature else self.config["temperature"],
            max_tokens=spec.max_tokens if spec.max_tokens is not None else self.config["max_response_output_tokens"],
            store_in_conversation=store,
            t_commit=t_commit, t_stt_done=t_stt_done, vad_hold_ms=vad_hold_ms, language=language,
            spec=spec, source_items=source_items,
        )
        if store:
            self._add_item(item)  # now, so that what the user says during the turn comes after it
        if self._video_session is not None:
            self._video_session.audio_gate.set_audio_busy(True)
        self._emit("response.created", response=self._response(turn, "in_progress", []))
        self._llm_q.put(turn)

    @staticmethod
    def _response(turn: _Turn, status: str, output: list, details: dict | None = None) -> dict:
        return {"id": turn.response_id, "object": "realtime.response", "status": status, "status_details": details,
                "output": output}

    def _halt(self, turn: _Turn) -> None:
        """Stop everything the turn still does, once. From here on none of its events can be queued."""
        if turn.halted:
            return
        turn.halted = True
        self.turn_epoch += 1
        turn.llm_cancel_ev.set()
        self.ws.drop_queued(turn.tag)
        # Total order with ws._writer's on_dequeue() under ws._cond: every delta popped before
        # drop_queued() is already in turn.committed_text; sealing here prevents any late append (#803).
        with turn.text_lock:
            turn.text_sealed = True
        call, tx, turn.tx = turn.tts_call, turn.tx, None
        if call is not None:
            self._post.append(call.abort)
        if tx is not None:
            self._post.append(lambda: tx[1](tx[0]))
        if turn.llm_running:
            self._draining = turn

    def _end_turn(self, turn: _Turn, status: str, error: Exception | None = None,
                  reason: str = "client_cancelled", truncate_ms: int | None = None) -> None:
        """Commit what was spoken and report the end, without waiting for the engine. Once per turn.

        truncate_ms is what the client says was heard. The next turn starts in here, so it must be applied in here.
        """
        if self._turn is not turn:
            return
        if status != "completed":
            self._halt(turn)
        self._turn = None
        if self._video_session is not None:
            self._video_session.audio_gate.set_audio_busy(False)
        turn.status = status
        if self._tts is None:
            with turn.text_lock:
                turn.text_sealed = True
                turn.clauses[:] = list(turn.committed_text)
            heard_ms = float("inf")
        else:
            heard_ms = float("inf") if status == "completed" else turn.delivered * 1000 // TTS_RATE
        turn.item.cut(heard_ms if truncate_ms is None else min(heard_ms, truncate_ms))
        if not turn.clauses and turn.store_in_conversation:  # the client has never heard of this item
            self.items = [item for item in self.items if item is not turn.item]
        text, output = turn.item.text, []
        if turn.clauses:
            if self._tts is None:
                text_done = "response.output_text.done" if turn.ga else "response.text.done"
                content_type = "output_text" if turn.ga else "text"
                self._emit(text_done, text=text, **turn.ref)
                output.append({"id": turn.item.id, "object": "realtime.item", "type": "message", "role": "assistant",
                               "status": "completed" if status == "completed" else "incomplete",
                               "content": [{"type": content_type, "text": text}]})
            else:
                transcript_done = "response.output_audio_transcript.done" if turn.ga else "response.audio_transcript.done"
                audio_done = "response.output_audio.done" if turn.ga else "response.audio.done"
                content_type = "output_audio" if turn.ga else "audio"
                self._emit(transcript_done, transcript=text, **turn.ref)
                self._emit(audio_done, **turn.ref)
                output.append({"id": turn.item.id, "object": "realtime.item", "type": "message", "role": "assistant",
                               "status": "completed" if status == "completed" else "incomplete",
                               "content": [{"type": content_type, "transcript": text}]})
        details = None
        if status == "cancelled":
            details = {"type": "cancelled", "reason": reason}
        elif error is not None:
            details = {"type": "failed", "error": {"type": "server_error", "message": f"{error}"}}
            self._error(f"The response failed: {error}", "response_failed", kind="server_error")
        self.last_turn_latency = self._turn_latency(turn)
        if os.environ.get("B70_REALTIME_LATENCY_EVENTS") == "1":
            self._emit("arcane.latency", response_id=turn.response_id, latency=self.last_turn_latency)
        if self._supports_video and self._video_session is not None and isinstance(turn.video_prompt_telemetry, dict):
            self._emit("arcane.video_prompt", response_id=turn.response_id, video_prompt=turn.video_prompt_telemetry)
        self._emit("response.done", response=self._response(turn, status, output, details))
        if truncate_ms is not None:
            self._emit("conversation.item.truncated", item_id=turn.item.id, content_index=0, audio_end_ms=truncate_ms)
        self._maybe_respond()

    @staticmethod
    def _turn_latency(turn: _Turn) -> dict[str, Any]:
        def span_ms(end: float | None, start: float | None) -> float | None:
            if end is None or start is None:
                return None
            return round(max(0.0, end - start) * 1000, 3)

        t0, t1, t2 = turn.t_commit or None, turn.t_stt_done, turn.t_llm_first_tok
        t3, t4, t5 = turn.t_first_clause, turn.t_tts_first_done, turn.t_first_audio_delta
        out: dict[str, Any] = {
            "status": turn.status,
            "commit_to_stt_ms": span_ms(t1, t0),
            "stt_to_llm_first_tok_ms": span_ms(t2, t1),
            "llm_first_tok_to_clause_ms": span_ms(t3, t2),
            "clause_to_tts_ms": span_ms(t4, t3),
            "tts_to_wire_ms": span_ms(t5, t4),
            "total_first_audio_ms": span_ms(t5, t0),
            "language": turn.language,
        }
        if turn.vad_hold_ms is not None:
            out["vad_hold_ms"] = round(float(turn.vad_hold_ms), 3)
        return out

    def _messages(self, instructions: str | None,
                  inline_messages: tuple[dict[str, str], ...] | None = None,
                  conversation: str = "auto",
                  items: tuple[_Item, ...] | None = None) -> list[dict]:
        instructions = self.config["instructions"] if instructions is None else instructions
        messages = [{"role": "system", "content": instructions}] if instructions else []
        if self._supports_video and self._video_session is not None and conversation != "none":
            video_ctx = self._video_session.format_turn_context()
            if video_ctx is not None:
                ctx_text, ctx_frames = video_ctx
                if messages and messages[0]["role"] == "system":
                    messages[0]["content"] = (messages[0]["content"] + "\n" + ctx_text).strip()
                    messages[0]["video_frames"] = ctx_frames
                else:
                    messages.insert(0, {"role": "system", "content": ctx_text, "video_frames": ctx_frames})
        if inline_messages is not None:
            source = inline_messages
        elif conversation == "none":
            source = ()
        else:
            pool = self.items if items is None else items
            source = ({"role": item.role, "content": item.text} for item in pool if item.text)
        for msg in source:
            text = msg["content"]
            if not text:
                continue
            if messages and messages[-1]["role"] == msg["role"]:  # chat templates want alternating roles
                messages[-1]["content"] += " " + text
            else:
                messages.append({"role": msg["role"], "content": text})
        return messages

    def _on_tx_id(self, turn: _Turn, tx_id: int, cancel: Callable[[int], Any]) -> None:
        with self._section():
            if turn.halted:
                self._post.append(lambda: cancel(tx_id))  # cancelled before its transaction began
            else:
                turn.tx = (tx_id, cancel)

    def _llm_loop(self) -> None:
        for turn in iter(self._llm_q.get, None):
            with self._section():
                if self._turn is not turn:
                    continue
                turn.llm_running = True
                messages, temperature, limit = list(turn.messages), turn.temperature, turn.max_tokens
            think, split = ThinkStripper(self._starts_in_think), ClauseSplitter()

            def on_text(text: str, turn: _Turn = turn, think: ThinkStripper = think,
                        split: ClauseSplitter = split) -> None:
                clauses = split.push(think.push(text))
                if not (text.strip() or clauses):
                    return
                with self._section():
                    if turn.halted or self._turn is not turn:
                        return
                    now = time.monotonic()
                    if text.strip() and turn.t_llm_first_tok is None:
                        turn.t_llm_first_tok = now
                    if clauses and turn.t_first_clause is None:
                        turn.t_first_clause = now
                    for clause in clauses:
                        self._tts_q.put((turn, clause))
            error = None
            try:
                # sampling=None is greedy, and the only mode in which KP keeps the live prefix (restore_ms=0.0).
                self._llm.run_turn(messages, on_text=on_text, cancel_event=turn.llm_cancel_ev,
                                   on_tx_id=lambda tx_id, cancel, turn=turn: self._on_tx_id(turn, tx_id, cancel),
                                   sampling={"temperature": temperature} if temperature else None,
                                   max_tokens=_MAX_OUTPUT_TOKENS if limit == "inf" else limit)
            except Exception as exc:
                error = exc
            with self._section():
                turn.llm_running, turn.tx = False, None
                vpt = getattr(self._llm, "last_prompt_video_telemetry", None)
                if isinstance(vpt, dict):
                    turn.video_prompt_telemetry = dict(vpt)
                if self._draining is turn:
                    self._draining = None
                if error is not None:
                    self._end_turn(turn, "failed", error)  # does nothing if the error is our own cancellation
                    continue
            tail = [*split.push(think.flush()), *split.flush()]
            with self._section():
                if turn.halted or self._turn is not turn:
                    continue
                if tail:
                    now = time.monotonic()
                    if turn.t_llm_first_tok is None:
                        turn.t_llm_first_tok = now
                    if turn.t_first_clause is None:
                        turn.t_first_clause = now
                    for clause in tail:
                        self._tts_q.put((turn, clause))
                self._tts_q.put((turn, None))

    def _tts_loop(self) -> None:
        for turn, text in iter(self._tts_q.get, None):
            if text is None:
                # Not completed while audio is queued: a cancel would still take that back. _halt() ends the wait.
                if self.ws.drain(turn.tag, lambda turn=turn: self.turn_epoch == turn.epoch):
                    with self._section():
                        self._end_turn(turn, "completed")
                continue
            with self._section():
                if self._turn is not turn:
                    continue
                voice, speed = turn.voice, turn.speed
            if self._tts is None:
                self._emit_text(turn, text)
                continue
            try:
                call = (self._tts.open(text.strip(), voice=voice) if speed is None
                        else self._tts.open(text.strip(), voice=voice, speed=speed))
                with self._section():
                    if self._turn is not turn:
                        self._post.append(call.abort)  # cancelled during open()
                        continue
                    turn.tts_call = call  # from here on a cancel aborts it, even before read() connects
                try:
                    audio_scope = (self._video_session.audio_gate.audio_priority_scope()
                                   if self._video_session is not None else nullcontext())
                    with audio_scope:
                        chunks = call.iter_chunks() if hasattr(call, "iter_chunks") else (call.read(),)
                        first = True
                        for pcm in chunks:
                            if not pcm:
                                continue  # not spoken, so not part of the history either
                            if len(pcm) % 2:
                                raise RuntimeError("speech is not whole 16-bit samples")
                            with self._section():
                                if turn.halted or self._turn is not turn:
                                    break
                                if turn.t_tts_first_done is None:
                                    turn.t_tts_first_done = time.monotonic()
                            if not self._speak(turn, text, pcm, first=first):
                                break
                            first = False
                finally:
                    with self._section():
                        turn.tts_call = None
            except Exception as exc:
                with self._section():
                    self._end_turn(turn, "failed", exc)

    def _emit_text(self, turn: _Turn, text: str) -> bool:
        """Emit text-only streaming delta when running /v1/realtime without external --voice-server TTS.

        Commits the text clause at the WebSocket writer dequeue boundary (via ``on_dequeue``) rather
        than before queueing, so a cancelled turn never resurrects a dropped delta into ``response.*.done``
        or subsequent conversation history (#803). Uses leaf lock ``turn.text_lock`` (never acquires
        ``self._lock``) to preserve strict ``ws._cond -> turn.text_lock`` lock ordering.
        """
        text_delta = "response.output_text.delta" if turn.ga else "response.text.delta"
        with self._section():
            if turn.halted or self._turn is not turn:
                return False
            message = json.dumps({"type": text_delta, "event_id": _id("event"), **turn.ref, "delta": text})

        def on_dequeue(t: _Turn = turn, txt: str = text) -> None:
            # Writer-wins boundary (#803): once ws._writer pops an already-queued frame under
            # ws._cond, sending it on the wire is irreversible even if _halt() has just set
            # turn.halted=True before acquiring ws._cond inside drop_queued(). Gate only on
            # turn.text_sealed (which _halt() sets strictly AFTER drop_queued() returns), while
            # send()'s guard=not turn.halted blocks any new enqueues.
            with t.text_lock:
                if not t.text_sealed:
                    t.committed_text.append(Clause(txt, 0, 0, 0))

        return self.ws.send(
            message,
            tag=turn.tag,
            guard=lambda: self.turn_epoch == turn.epoch and not turn.halted,
            on_dequeue=on_dequeue,
        )

    def _speak(self, turn: _Turn, text: str, pcm: bytes, *, first: bool = True) -> bool:
        ref = turn.ref
        transcript_delta = "response.output_audio_transcript.delta" if turn.ga else "response.audio_transcript.delta"
        audio_delta = "response.output_audio.delta" if turn.ga else "response.audio.delta"
        with self._section():
            if turn.halted or self._turn is not turn:
                return False
            n_samples = len(pcm) // 2
            start, turn.samples = turn.samples, turn.samples + n_samples
            if first:
                turn.clauses.append(Clause(text, start * 1000 // TTS_RATE, turn.samples * 1000 // TTS_RATE, n_samples))
                self._emit(transcript_delta, delta=text, **ref)
            else:
                prev = turn.clauses[-1]
                turn.clauses[-1] = replace(prev, end_ms=turn.samples * 1000 // TTS_RATE,
                                           n_samples=prev.n_samples + n_samples)
        for pos in range(0, len(pcm), AUDIO_CHUNK_BYTES):
            chunk = pcm[pos:pos + AUDIO_CHUNK_BYTES]

            def on_dequeue(n: int = len(chunk) // 2) -> None:
                turn.delivered += n
                # Runs on the writer thread when the message is taken off _out; cancelled/dropped
                # queue entries never run it, so they never report a first-audio latency.
                with self._section():
                    if not turn.halted and turn.t_first_audio_delta is None:
                        turn.t_first_audio_delta = time.monotonic()
            message = json.dumps({"type": audio_delta, "event_id": _id("event"), **ref,
                                  "delta": base64.b64encode(chunk).decode("ascii")})
            # Blocks while the client is behind. A cancel empties the queue, and the guard then stops this turn.
            if not self.ws.send(message, tag=turn.tag,
                                guard=lambda: self.turn_epoch == turn.epoch and not turn.halted,
                                on_dequeue=on_dequeue):
                return False
            with self._section():
                halted = turn.halted
            if halted:
                return False
        return True

    def _video_loop(self) -> None:
        session = self._video_session
        if session is None:
            return
        while True:
            with self._lock:
                if self._closed:
                    return
            frame = session.drain_next_frame(timeout_s=0.2)
            if frame is None:
                if session.closed:
                    return
                continue
            try:
                processed = session.process_frame(frame)
                if not processed.committed or processed.cancelled or processed.commit_receipt is None:
                    continue
                if self._video_frame_handler is not None:
                    override = self._video_frame_handler(frame, processed)
                    if (override is not None and hasattr(override, "decision")
                            and hasattr(override, "committed") and hasattr(override, "commit_receipt")):
                        processed = override
                if processed.committed and not processed.cancelled and processed.commit_receipt is not None:
                    receipt_dict = processed.commit_receipt.to_dict()
                    rcpt_meta = processed.commit_receipt.metadata or {}
                    payload = {
                        "frame_seq": processed.frame_seq,
                        "frame_id": processed.commit_receipt.frame_id,
                        "image_id": processed.commit_receipt.image_id,
                        "session_id": processed.commit_receipt.session_id,
                        "timestamp_ms": processed.timestamp_ms,
                        "status": processed.status,
                        "pipeline_stages": list(processed.pipeline_stages),
                        "committed": True,
                        "committed_tokens": processed.committed_tokens,
                        "commit_receipt": receipt_dict,
                        "policy": processed.decision.policy,
                        "scope_label": processed.decision.scope_label,
                        "max_slice_nums": processed.decision.max_slice_nums,
                        "is_fresh_full_detail": processed.decision.is_fresh_full_detail,
                        "is_hd_frame": processed.decision.is_hd_frame,
                        "hd_reason": processed.decision.hd_reason,
                        "cached_slices": processed.cached_slices,
                        "total_slices": processed.total_slices,
                        "engine_slice_cache_supported": rcpt_meta.get("engine_slice_cache_supported"),
                        "engine_slice_hits": rcpt_meta.get("slice_hits"),
                        "engine_slice_misses": rcpt_meta.get("slice_misses"),
                        "engine_slice_cache_ms": rcpt_meta.get("slice_cache_ms"),
                        "vit_batch_yields": processed.vit_batch_yields,
                        "prefill_chunk_yields": processed.prefill_chunk_yields,
                    }
                    with self._section():
                        if (
                            not self._closed
                            and session.cancel_epoch == processed.commit_receipt.cancel_epoch
                            and session.session_reset_epoch == processed.commit_receipt.session_reset_epoch
                            and session.is_receipt_current(processed.commit_receipt)
                        ):
                            self._emit("input_video_buffer.committed", **payload)
                            self._emit("input_video_buffer.processed", **payload)
            except Exception as exc:
                err_code = exc.code if isinstance(getattr(exc, "code", None), str) else "video_processing_failed"
                with self._section():
                    if not self._closed and session.cancel_epoch == frame.cancel_epoch:
                        self._error(f"video frame processing failed: {exc}", err_code, kind="server_error")


def serve_realtime(handler: Any, *, llm: Any, voice_url: str | None = None, voice_token: str | None = None,
                   authorize: Callable[[str | None], bool] | None = None,
                   allow_origin: Callable[[str], bool] | None = None, stop_event: StopEvent | None = None,
                   max_frame_bytes: int | None = None, max_message_bytes: int | None = None,
                   **session_options: Any) -> None:
    """Serve GET /v1/realtime on an http.server handler, with optional STT/TTS from `arcane-voice --serve`."""
    query = parse_qs(urlsplit(getattr(handler, "path", "") or "").query)
    if "wire_protocol" not in session_options:
        raw_protocol = (query.get("protocol") or [""])[0].strip().lower()
        raw_wire = (query.get("wire") or [""])[0].strip().lower()
        if raw_protocol and raw_wire and raw_protocol != raw_wire:
            body = b"Conflicting protocol and wire query parameters"
            handler.close_connection = True
            handler.wfile.write((f"HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n"
                                 f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode("ascii") + body)
            return
        raw_proto = raw_protocol or raw_wire
        if raw_proto:
            if raw_proto not in ("p3a", "beta", "ga"):
                body = f"Unsupported realtime wire protocol {raw_proto!r}; expected 'ga' or 'p3a'".encode("utf-8")
                handler.close_connection = True
                handler.wfile.write((f"HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n"
                                     f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode("ascii")
                                    + body)
                return
            session_options["wire_protocol"] = raw_proto
    video_enabled = bool(session_options.get("supports_video", False))
    if video_enabled and "video_policy" not in session_options:
        raw_vp = (query.get("video_policy") or [""])[0].strip().lower()
        if raw_vp:
            ov = _omni_vision_module()
            try:
                ov.OmniVideoPolicyConfig(policy=raw_vp)
            except ov.OmniVideoError as exc:
                body = str(exc).encode("utf-8")
                handler.close_connection = True
                handler.wfile.write((f"HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n"
                                     f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode("ascii")
                                    + body)
                return
            session_options["video_policy"] = raw_vp
    ws_max_frame = (
        (VIDEO_MAX_FRAME_BYTES if video_enabled else MAX_FRAME_BYTES)
        if max_frame_bytes is None else max_frame_bytes
    )
    ws_max_message = (
        (VIDEO_MAX_MESSAGE_BYTES if video_enabled else MAX_MESSAGE_BYTES)
        if max_message_bytes is None else max_message_bytes
    )
    ws = ws_upgrade(handler, protocols=("realtime",), authorize=authorize, allow_origin=allow_origin,
                    stop_event=stop_event, max_frame_bytes=ws_max_frame, max_message_bytes=ws_max_message)
    if ws is None:
        return
    clean_voice_url = (voice_url or "").strip()
    if clean_voice_url:
        stt_url = "ws://" + urlsplit(clean_voice_url).netloc + "/v1/audio/transcriptions/stream"
        headers = {"Authorization": f"Bearer {voice_token}"} if voice_token else {}
        stt_factory: Callable[[Callable[[dict], None]], Any] | None = (
            lambda on_event: WsStt(stt_url, on_event, headers=headers)
        )
        tts: Any = HttpTts(clean_voice_url, headers=headers)
    else:
        stt_factory = None
        tts = None
    RealtimeSession(ws, stt_factory=stt_factory, llm=llm, tts=tts, **session_options).run()
