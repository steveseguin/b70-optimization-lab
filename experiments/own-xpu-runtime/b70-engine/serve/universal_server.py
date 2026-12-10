#!/usr/bin/env python3
"""universal_server.py — Zero-dependency (Python 3 stdlib only!) OpenAI-compatible HTTP server
wrapping b70_engine --serve (with native built-in GGUF BPE tokenizer — zero llama.cpp/tokhelper required!)
for qwen4exp / qwen35 / qwen35moe / gemma4 / llama / qwen2 / qwen3 / phi3 GGUF models on Intel Arc Pro B70.

Supports:
  - Single-slot ultra-low-latency MTP fast path (--slots 1, --mtp 0..7, --mtp-adaptive, --mtp-tau, --mtp-tau-cum)
  - Continuous wide batching with W prompt steps and verified multi-token WM decode on capable engines
  - Multi-Replica Data-Parallel Proxy (--replicas N / --replica-cards "0;1;2;3;4;5" or "0,1;2,3;4,5")
    with least-in-flight routing behind a single OpenAI-compatible HTTP endpoint
"""
from __future__ import annotations

import argparse
import codecs
import collections
import concurrent.futures
from contextlib import ExitStack
import json
import json.encoder
import operator
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable


class Utf8StreamDecoder:
    """Incremental UTF-8 byte-stream decoder (cleanly buffers split multi-byte chars across tokens)."""

    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self._clean = True

    def is_clean(self) -> bool:
        return self._clean

    def push(self, raw: bytes) -> str:
        if not raw:
            return ""
        out = self._dec.decode(raw, final=False)
        self._clean = not self._dec.getstate()[0]
        return out

    def flush(self) -> str:
        self._clean = True
        return self._dec.decode(b"", final=True)


class _StopStrings:
    """Hold a possible stop prefix until the following token resolves it."""

    def __init__(self, stops: list[str]) -> None:
        self.stops = [s.encode("utf-8") for s in stops]
        self.pending = b""
        self.matched = False

    def push(self, piece: bytes) -> bytes:
        data = self.pending + piece
        keep_from = len(data)
        for stop in self.stops:
            pos = data.find(stop)
            if pos >= 0:
                keep_from = min(keep_from, pos)
                self.matched = True
        if self.matched:
            self.pending = b""
            return data[:keep_from]

        for stop in self.stops:
            # Only a proper prefix at the end can complete in a later token.
            start = max(0, len(data) - len(stop) + 1)
            pos = data.find(stop[:1], start, keep_from)
            while pos >= 0:
                if stop.startswith(data[pos:]):
                    keep_from = pos
                    break
                pos = data.find(stop[:1], pos + 1, keep_from)
        self.pending = data[keep_from:]
        return data[:keep_from]


class ThinkStreamSplitter:
    """Splits streaming assistant output around </think> into (reasoning_content, content) deltas."""

    def __init__(self, in_think: bool) -> None:
        self.in_think = in_think
        self._buf = ""
        self._end_tag = "</think>"
        self._trim_answer_start = False

    def can_emit_plain_piece(self) -> bool:
        return not self.in_think and not self._trim_answer_start

    def _answer(self, text: str) -> str:
        if self._trim_answer_start:
            text = text.lstrip("\n")
            if text:
                self._trim_answer_start = False
        return text

    def push(self, chunk: str) -> tuple[str, str]:
        if not chunk:
            return "", ""
        if not self.in_think:
            return "", self._answer(chunk)
        self._buf += chunk
        idx = self._buf.find(self._end_tag)
        if idx != -1:
            rc = self._buf[:idx]
            rest = self._buf[idx + len(self._end_tag):]
            self._buf = ""
            self.in_think = False
            # Match the non-streaming split even when the separator spans tokens.
            self._trim_answer_start = True
            return rc, self._answer(rest)
        # Keep up to len("</think>") - 1 trailing chars in case the tag spans two tokens
        keep = len(self._end_tag) - 1
        if len(self._buf) > keep:
            emit = self._buf[:-keep]
            self._buf = self._buf[-keep:]
            return emit, ""
        return "", ""

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        return (rem, "") if self.in_think else ("", rem)


INKLING_MARKERS = (
    "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>",
    "<|content_model_end_sampling|>",
)


class InklingStreamSplitter:
    """Routes Inkling-2-Mini output by its structural markers, like the pre-M9 server.py Parts parser:
    <|message_model|>[name]<|content_thinking|>...<|end_message|> -> reasoning_content and
    <|content_text|>...<|end_message|> -> content. No <|...|> marker ever reaches either field; the role head
    (optional name after <|message_model|>) and text between parts are dropped; text written before the first marker
    is kept as content so no output is lost. Markers are matched in the decoded text (the handler maps the marker
    token ids to their marker strings) and may span pieces."""

    _MARKER_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>")
    _PARTIAL_RE = re.compile(r"<(\|[A-Za-z0-9_]*\|?)?$")

    def __init__(self) -> None:
        self.kind: str | None = "lead"  # "lead" (before any marker), None (between parts), "head", "think", "text", "other"
        self._buf = ""

    def can_emit_plain_piece(self) -> bool:
        return False  # every piece goes through marker routing

    def _route(self, text: str) -> tuple[str, str]:
        if self.kind == "think":
            return text, ""
        if self.kind in ("text", "other", "lead"):
            return "", text
        return "", ""

    def _marker(self, m: str) -> None:
        if m == "<|message_model|>":
            self.kind = "head"
        elif m == "<|content_thinking|>":
            self.kind = "think"
        elif m == "<|content_text|>":
            self.kind = "text"
        elif m in ("<|end_message|>", "<|content_model_end_sampling|>") or m.startswith("<|message_"):
            self.kind = None
        elif m.startswith("<|content_"):
            # Other parts (e.g. tool calls) are not parsed here yet: keep their text visible, never the marker.
            self.kind = "other"
        # Any other <|...|> special token is dropped without changing state.

    def push(self, chunk: str) -> tuple[str, str]:
        if not chunk:
            return "", ""
        self._buf += chunk
        rc, txt = [], []
        pos = 0
        for m in self._MARKER_RE.finditer(self._buf):
            r, t = self._route(self._buf[pos:m.start()])
            rc.append(r)
            txt.append(t)
            self._marker(m.group(0))
            pos = m.end()
        rest = self._buf[pos:]
        pm = self._PARTIAL_RE.search(rest)
        keep = rest[pm.start():] if pm else ""
        r, t = self._route(rest[:len(rest) - len(keep)])
        rc.append(r)
        txt.append(t)
        self._buf = keep
        return "".join(rc), "".join(txt)

    def flush(self) -> tuple[str, str]:
        rem, self._buf = self._buf, ""
        return self._route(rem)


def inkling_marker_ids(tok: Any, worker: Any = None) -> dict[int, str]:
    """Token id -> marker string for the Inkling structural markers that encode to one special token."""
    out: dict[int, str] = {}
    for mk in INKLING_MARKERS:
        try:
            if isinstance(tok, NativeEngineTokenizer):
                ids = tok.encode(mk, parse_special=True, worker=worker)
            else:
                ids = tok.encode(mk, parse_special=True)
        except Exception:
            continue
        if len(ids) == 1:
            out[ids[0]] = mk
    return out


def split_inkling_output(text: str) -> tuple[str, str]:
    """Non-streaming Inkling split: (reasoning_content, content) with every marker removed."""
    sp = InklingStreamSplitter()
    r1, t1 = sp.push(text)
    r2, t2 = sp.flush()
    return r1 + r2, t1 + t2


class TokHelper:
    """Optional legacy tokenizer subprocess wrapper (only used when explicitly requested)."""

    def __init__(self, tok_bin: str, gguf_path: str):
        self.p = subprocess.Popen(
            [tok_bin, gguf_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.lock = threading.Lock()
        try:
            assert self.p.stdin and self.p.stdout
            self.p.stdin.write(b"V\n")
            self.p.stdin.flush()
            hdr = self.p.stdout.readline().split()
            if len(hdr) < 2 or hdr[0] not in (b"N", b"V"):
                raise RuntimeError(f"tokhelper failed to initialize vocabulary (got {hdr!r})")
            n = int(hdr[1])
            self.pieces = []
            for tid in range(n):
                line = self.p.stdout.readline()
                if not line:
                    raise RuntimeError(f"tokhelper vocabulary ended before piece {tid} of {n}")
                self.pieces.append(bytes.fromhex(line.strip().decode()))
        except BaseException:
            # A caller may fall back to native tokenization. The helper is
            # not yet available to that caller's shutdown code.
            try:
                self.close()
            except Exception:
                pass  # Keep the original startup failure.
            raise

    def encode(self, text: str, parse_special: bool = True, worker: Any = None) -> list[int]:
        del parse_special, worker
        command = b"T " + text.encode("utf-8").hex().encode("ascii") + b"\n"
        # This lock only owns the helper's pipes, independent of every decode worker.
        with self.lock:
            assert self.p.stdin and self.p.stdout
            self.p.stdin.write(command)
            self.p.stdin.flush()
            reply = self.p.stdout.readline()
        r = reply.split()
        if not r or r[0] != b"I":
            raise RuntimeError("tokhelper encode failed")
        return [int(x) for x in r[1:]]

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid] if 0 <= tid < len(self.pieces) else b""

    def close(self) -> None:
        try:
            if self.p.poll() is None:
                self.p.terminate()
                try:
                    self.p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.p.kill()
                    self.p.wait()
        finally:
            for pipe in (self.p.stdin, self.p.stdout):
                if pipe is not None:
                    pipe.close()


class NativeEngineTokenizer:
    """Zero-dependency tokenizer backed directly by b70_engine --serve (V / E / E0 commands)."""

    def __init__(self, worker: "EngineWorker"):
        self.worker = worker
        self.pieces: list[bytes] = worker.load_vocab_pieces()
        self._short_cache: dict[tuple[str, bool], tuple[int, ...]] = {}
        self._short_cache_lock = threading.Lock()
        # Pre-encode standalone UTF-8 pieces as JSON strings once at startup (zero per-token json.dumps!).
        _enc_str = json.encoder.encode_basestring
        json_pieces: list[bytes | None] = [None] * len(self.pieces)
        for tid, raw in enumerate(self.pieces):
            if not raw:
                continue
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if s:
                json_pieces[tid] = _enc_str(s).encode("utf-8")
        self.piece_json_bytes: list[bytes | None] = json_pieces

    def encode(
        self,
        text: str,
        parse_special: bool = True,
        worker: "EngineWorker | None" = None,
    ) -> list[int]:
        if not text:
            return []
        if len(text) <= 64:
            key = (text, parse_special)
            cached = self._short_cache.get(key)
            if cached is not None:
                return list(cached)
            target = worker if worker is not None else self.worker
            ids = target.encode_text(text, parse_special=parse_special)
            with self._short_cache_lock:
                if len(self._short_cache) < 4096:
                    self._short_cache[key] = tuple(ids)
            return ids
        target = worker if worker is not None else self.worker
        return target.encode_text(text, parse_special=parse_special)

    def piece_bytes(self, tid: int) -> bytes:
        return self.pieces[tid] if 0 <= tid < len(self.pieces) else b""

    def close(self) -> None:
        pass


def parse_replica_card_groups(
    card: int = 0,
    cards: str = "",
    replicas: int = 1,
    replica_cards: str = "",
) -> list[str]:
    """Resolve replica card assignments into disjoint comma-separated card specs.

    Examples:
      - replica_cards="0;1;2;3;4;5" -> ["0", "1", "2", "3", "4", "5"]
      - replica_cards="0,1;2,3;4,5" -> ["0,1", "2,3", "4,5"]
      - cards="0,1,2,3,4,5", replicas=3 -> ["0,1", "2,3", "4,5"]
      - card=0, replicas=2 -> ["0", "1"]
      - card=0, cards="", replicas=1 -> ["0"]
    """
    if replicas < 1:
        raise ValueError(f"--replicas must be >= 1 (got {replicas})")

    rc_clean = replica_cards.strip()
    if rc_clean:
        groups: list[str] = []
        for raw_grp in rc_clean.split(";"):
            parts = [c.strip() for c in raw_grp.split(",") if c.strip()]
            if parts:
                groups.append(",".join(parts))
        if not groups:
            raise ValueError(f"Empty --replica-cards specification: {replica_cards!r}")
        if replicas > 1 and len(groups) != replicas:
            raise ValueError(
                f"--replicas ({replicas}) does not match --replica-cards group count ({len(groups)})"
            )
    elif replicas > 1:
        card_list = [c.strip() for c in cards.split(",") if c.strip()]
        if card_list:
            if len(card_list) < replicas:
                raise ValueError(
                    f"--replicas {replicas} requires at least {replicas} cards in --cards (got {card_list}); "
                    "or pass explicit --replica-cards"
                )
            if len(card_list) % replicas != 0:
                raise ValueError(
                    f"--cards count ({len(card_list)}) must be divisible by --replicas ({replicas}); "
                    "or pass explicit --replica-cards"
                )
            tp = len(card_list) // replicas
            groups = [",".join(card_list[i * tp : (i + 1) * tp]) for i in range(replicas)]
        else:
            groups = [str(card + i) for i in range(replicas)]
    else:
        spec = cards.strip() if cards.strip() else str(card)
        parts = [c.strip() for c in spec.split(",") if c.strip()]
        groups = [",".join(parts) if parts else str(card)]

    # Verify disjoint card indices across groups
    seen: set[str] = set()
    for g in groups:
        for c in g.split(","):
            if c in seen:
                raise ValueError(
                    f"Duplicate card '{c}' across replica groups {groups}; each replica must use disjoint cards"
                )
            seen.add(c)
    return groups


def _resolve_thinking(arch: str, req: dict[str, Any], model_name: str) -> bool:
    """Determine whether the optional thinking template should be active."""
    native = arch in ("lfm3", "minicpm5")
    if not native and arch not in ("qwen4exp", "qwen35", "qwen35moe"):
        return False
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "enable_thinking" in ctk:
        value = ctk["enable_thinking"]
        return _parse_strict_bool(value, "enable_thinking") if native else bool(value)
    if "enable_thinking" in req:
        value = req["enable_thinking"]
        return _parse_strict_bool(value, "enable_thinking") if native else bool(value)
    effort = str(req.get("reasoning_effort") or "").strip().lower()
    if effort in ("none", "off", "disabled", "false", "0"):
        return False
    if effort in ("low", "medium", "high", "on", "true", "1"):
        return True
    req_model = str(req.get("model") or model_name).lower()
    if req_model.endswith("-chat"):
        return False
    return False


class ChatRequestError(ValueError):
    """A malformed chat request (unknown reasoning effort or message role): answered with HTTP 400."""


def _non_greedy_params(req: dict[str, Any]) -> list[str]:
    requested = []
    for name, compare, neutral in (
        ("temperature", operator.gt, 0), ("top_p", operator.lt, 1),
        ("top_k", operator.gt, 0), ("min_p", operator.gt, 0),
        ("repetition_penalty", operator.ne, 1), ("presence_penalty", operator.ne, 0),
        ("frequency_penalty", operator.ne, 0),
    ):
        value = req.get(name)
        if value is None:
            continue
        if type(value) not in (int, float):
            raise ChatRequestError(f"{name} must be a number")
        if compare(value, neutral):
            requested.append(name)
    if requested and req.get("seed") is not None:
        requested.append("seed")
    return requested


# Qwen4 official reasoning efforts (chat_template.jinja: off | low | high | xhigh) and accepted aliases.
QWEN4_EFFORTS = ("off", "low", "high", "xhigh")
_QWEN4_EFFORT_ALIASES = {
    "none": "off", "off": "off", "disabled": "off", "false": "off", "0": "off", "no": "off",
    "minimal": "low", "low": "low",
    "medium": "high", "high": "high", "on": "high", "true": "high", "1": "high", "yes": "high", "enabled": "high",
    "xhigh": "xhigh", "max": "xhigh", "ultra": "xhigh",
}


def normalize_reasoning_effort(value: Any) -> str | None:
    """Map an OpenAI/HF reasoning_effort value onto off|low|high|xhigh (None = unset, ValueError = unknown)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "high" if value else "off"
    s = str(value).strip().lower()
    if not s:
        return None
    eff = _QWEN4_EFFORT_ALIASES.get(s)
    if eff is None:
        raise ChatRequestError(
            f"Unsupported reasoning_effort {value!r}; expected one of off, low, high, xhigh "
            "(aliases: none/disabled, minimal, medium, max/ultra)"
        )
    return eff


def _parse_strict_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "on", "yes"):
            return True
        if low in ("false", "0", "off", "no"):
            return False
    raise ChatRequestError(f"Unsupported boolean value for {field!r}: {value!r}")


def _resolve_reasoning_effort(req: dict[str, Any]) -> str:
    """Wave-8G Qwen4 (qwen4exp) effort: off | low | high | xhigh, rendered as the official system turn.

    enable_thinking=False -> off; enable_thinking=True -> the explicit effort if it is not off, else high;
    reasoning_effort (chat_template_kwargs, top level, or OpenAI `reasoning.effort`) otherwise.
    Unspecified -> off, the same default as _resolve_thinking (never silently raised).
    """
    ctk = req.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    raw_effort: Any = None
    for src in (ctk.get("reasoning_effort"), req.get("reasoning_effort")):
        if src is not None and str(src).strip():
            raw_effort = src
            break
    if raw_effort is None:
        reasoning = req.get("reasoning")
        if isinstance(reasoning, dict) and reasoning.get("effort") is not None:
            raw_effort = reasoning.get("effort")
    effort = normalize_reasoning_effort(raw_effort)

    thinking: Any = None
    if "enable_thinking" in ctk:
        thinking = ctk["enable_thinking"]
    elif "enable_thinking" in req:
        thinking = req["enable_thinking"]
    if thinking is not None:
        # An explicit enable_thinking wins on conflict (as _resolve_thinking always let it).
        if not _parse_strict_bool(thinking, "enable_thinking"):
            return "off"
        return effort if effort not in (None, "off") else "high"
    if effort is not None:
        return effort
    return "off"


def _resolve_preserve_thinking(req: dict[str, Any]) -> bool:
    ctk = req.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("preserve_thinking") is not None:
        return _parse_strict_bool(ctk["preserve_thinking"], "preserve_thinking")
    return True


def _render_reasoning(value: Any) -> str:
    """chat_template.jinja render_reasoning: string, list of strings/{type: text} parts, else JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in (None, "text"):
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "".join(parts)
    return json.dumps(value, ensure_ascii=False)


def _format_qwen4_segments(
    messages: list[dict[str, Any]],
    effort: str,
    preserve_thinking: bool,
    msg_text: Any,
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """Official Qwen4 chat_template.jinja (text-only subset) as (segment_text, allow_special) pairs.

    <|im_start|>system\\nReasoning effort is set to {effort}.<|im_end|>\\n, then system/developer/user turns
    verbatim, assistant turns as <think>{reasoning}</think>{content} (both trimmed), tool turns with the
    template's trailing newline, and the generation prompt <|im_start|>assistant\\n<think> (+ </think> when
    effort is off). Role header + body share one allow_special=False segment so the ids equal the
    tokenization of the flat template string.
    """
    if effort not in QWEN4_EFFORTS:
        raise ChatRequestError(f"Unsupported Qwen4 reasoning effort {effort!r}")
    segs: list[tuple[str, bool]] = []

    def turn(body: str) -> None:
        segs.append(("<|im_start|>", True))
        segs.append((body, False))
        segs.append(("<|im_end|>", True))
        segs.append(("\n", False))

    turn(f"system\nReasoning effort is set to {effort}.")
    for m in messages:
        if not isinstance(m, dict):
            raise ChatRequestError("Each message must be a JSON object")
        raw_role = m.get("role")
        if not isinstance(raw_role, str) or not raw_role.strip():
            raise ChatRequestError(f"Unsupported or missing message role {raw_role!r}")
    last_user = -1
    if not preserve_thinking:
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                last_user = i
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "developer":
            role = "system"
        if role in ("system", "user"):
            turn(f"{role}\n{msg_text(m)}")
        elif role == "assistant":
            if not preserve_thinking and i < last_user:
                reasoning = ""
            elif "reasoning_content" in m:
                reasoning = _render_reasoning(m.get("reasoning_content")).strip()
            elif "reasoning" in m:
                reasoning = _render_reasoning(m.get("reasoning")).strip()
            else:
                reasoning = ""
            content = msg_text(m).strip()
            segs.append(("<|im_start|>", True))
            segs.append(("assistant\n", False))
            segs.append(("<think>", True))
            if reasoning:
                segs.append((reasoning, False))
            segs.append(("</think>", True))
            if content:
                segs.append((content, False))
            segs.append(("<|im_end|>", True))
            segs.append(("\n", False))
        elif role == "tool":
            turn(f"tool\n{msg_text(m)}\n")
        else:
            raise ChatRequestError(
                f"Unexpected message role {role!r}; supported roles are system, developer, user, assistant and tool"
            )
    segs.append(("<|im_start|>", True))
    segs.append(("assistant\n", False))
    segs.append(("<think>", True))
    started_in_think = effort != "off"
    if not started_in_think:
        segs.append(("</think>", True))
    return segs, ["<|im_end|>", "<|endoftext|>"], started_in_think


INKLING2_ARCHS = ("inkling2", "inkling2_loop")
# Inkling-2-Mini chat_template.jinja effort_map (the GGUF's tokenizer.chat_template); unset -> 0.9.
_INKLING_EFFORT_MAP = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
_INKLING_EFFORT_ALIASES = {"off": "none", "disabled": "none", "false": "none", "no": "none", "0": "none"}
_INKLING_ROLE_TOKEN = {"user": "<|message_user|>", "assistant": "<|message_model|>",
                       "system": "<|message_system|>", "tool": "<|message_tool|>"}


def _resolve_inkling_effort(req: dict[str, Any]) -> float:
    """Inkling-2 thinking effort in [0, 0.99], with the pre-M9 server.py precedence: thinking switched off
    (enable_thinking/thinking false, thinking.type=disabled) or a "<model>-chat" name -> none; else reasoning_effort
    (named or numeric; chat_template_kwargs, top level, or reasoning.effort); else the template default 0.9."""
    ctk = req.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    thinking = req.get("thinking")
    off = False
    for val, name in ((req.get("enable_thinking"), "enable_thinking"), (ctk.get("enable_thinking"), "enable_thinking"),
                      (thinking if not isinstance(thinking, dict) else None, "thinking")):
        if val is not None and not _parse_strict_bool(val, name):
            off = True
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        off = True
    if off or str(req.get("model") or "").endswith("-chat"):
        return 0.0
    raw: Any = ctk.get("reasoning_effort", req.get("reasoning_effort"))
    if isinstance(req.get("reasoning"), dict) and req["reasoning"].get("effort") is not None:
        raw = req["reasoning"]["effort"]
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 0.9
    if isinstance(raw, bool):
        raise ChatRequestError(f"Unsupported reasoning_effort {raw!r} for Inkling-2")
    if isinstance(raw, (int, float)):
        num = float(raw)
    else:
        key = str(raw).strip().lower()
        key = _INKLING_EFFORT_ALIASES.get(key, key)
        if key not in _INKLING_EFFORT_MAP:
            raise ChatRequestError(
                f"Unknown reasoning_effort {raw!r}; expected one of {', '.join(_INKLING_EFFORT_MAP)} or a number in [0, 0.99]"
            )
        num = _INKLING_EFFORT_MAP[key]
    if not (0.0 <= num <= 0.99):
        raise ChatRequestError("reasoning_effort must be in [0.0, 0.99]")
    return num


def _format_inkling2_segments(
    messages: list[dict[str, Any]], effort: float, tools: Any = None,
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """Text turns of the Inkling-2-Mini chat_template.jinja (no generation prompt: the model writes its own
    <|message_model|> head). Tools, tool calls and image parts are refused rather than rendered approximately."""
    if tools:
        raise ChatRequestError("tools are not yet supported by universal_server for Inkling-2")
    segs: list[tuple[str, bool]] = []
    eff_txt = "0" if effort == 0.0 else repr(float(effort))

    def emit_effort() -> None:
        segs.append(("<|message_system|><|content_text|>", True))
        segs.append((f"Thinking effort level: {eff_txt}", False))
        segs.append(("<|end_message|>", True))

    effort_emitted = False
    for m in messages:
        role = str(m.get("role") or "")
        if role not in _INKLING_ROLE_TOKEN:
            raise ChatRequestError(f"Unknown message role: {role}")
        if not effort_emitted and role != "system":
            emit_effort()
            effort_emitted = True
        if role == "assistant" and m.get("tool_calls"):
            raise ChatRequestError("assistant tool_calls are not yet supported by universal_server for Inkling-2")
        name = str(m.get("name") or "") if role in ("tool", "assistant") else ""
        if role == "tool" and not name and m.get("tool_call_id"):
            raise ChatRequestError("tool messages need a name for Inkling-2 in universal_server")

        def head(kind: str) -> None:
            segs.append((_INKLING_ROLE_TOKEN[role], True))
            if name:
                segs.append((name, False))
            segs.append((kind, True))

        rc = m.get("reasoning_content") if role == "assistant" else None
        if rc:
            head("<|content_thinking|>")
            segs.append((str(rc), False))
            segs.append(("<|end_message|>", True))
        content = m.get("content")
        if content is None:
            pass  # The template renders no text part for a missing/null content.
        elif isinstance(content, str):
            text = content
            if text or not (role == "assistant" and rc):
                head("<|content_text|>")
                segs.append((text, False))
                segs.append(("<|end_message|>", True))
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    text = part
                elif isinstance(part, dict) and part.get("type", "text") in ("text", "input_text"):
                    text = part.get("text") if isinstance(part.get("text"), str) else ""
                elif isinstance(part, dict) and part.get("type") in ("image", "input_image", "image_url"):
                    raise ChatRequestError("image input is not yet supported by universal_server for Inkling-2")
                else:
                    ptype = part.get("type") if isinstance(part, dict) else type(part).__name__
                    raise ChatRequestError(f"Unsupported content part type: {ptype}")
                head("<|content_text|>")
                segs.append((text, False))
                segs.append(("<|end_message|>", True))
        else:
            raise ChatRequestError("message content must be a string or a list of parts")
        if role == "assistant":
            segs.append(("<|content_model_end_sampling|>", True))
    if not effort_emitted:
        emit_effort()
    return segs, ["<|content_model_end_sampling|>"], False


def format_chat_segments(
    arch: str,
    messages: list[dict[str, Any]],
    model_name: str = "",
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = True,
) -> tuple[list[tuple[str, bool]], list[str], bool]:
    """Build architecture-accurate (segment_text, allow_special) pairs + stop strings + started_in_think.

    Keeping structural markers (allow_special=True) separate from message bodies (allow_special=False)
    prevents prompt injection via control tokens inside user content.
    qwen4exp follows the official Qwen4 chat_template.jinja; reasoning_effort (off|low|high|xhigh) wins over
    enable_thinking (True -> high, False -> off) there. The other architectures ignore both new arguments.
    """
    low = f"{arch} {model_name}".lower()
    segs: list[tuple[str, bool]] = []

    def _msg_text(m: dict[str, Any]) -> str:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
            return "".join(parts)
        return str(c or "")

    if arch == "qwen4exp" and "deepseek" not in low:
        effort = normalize_reasoning_effort(reasoning_effort)
        if effort is None:
            effort = "high" if enable_thinking else "off"
        return _format_qwen4_segments(messages, effort, preserve_thinking, _msg_text)

    if arch in INKLING2_ARCHS:
        if reasoning_effort is None:
            num = 0.9 if enable_thinking else 0.0
        else:
            num = _resolve_inkling_effort({"reasoning_effort": reasoning_effort})
        return _format_inkling2_segments(messages, num)

    if arch == "phi3":
        for m in messages:
            role = str(m.get("role") or "user")
            segs.append((f"<|{role}|>", True))
            segs.append((_msg_text(m), False))
            segs.append(("<|end|>", True))
        segs.append(("<|assistant|>", True))
        return segs, ["<|end|>", "<|endoftext|>"], False

    if arch == "gemma4":
        segs.append(("<bos>", True))
        sys_txt = ""
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                sys_txt += content + "\n\n"
            elif role == "user":
                segs.append(("<|turn>", True))
                segs.append((f"user\n{sys_txt}{content}", False))
                segs.append(("<turn|>", True))
                segs.append(("\n", False))
                sys_txt = ""
            elif role == "assistant":
                segs.append(("<|turn>", True))
                segs.append((f"model\n{content}", False))
                segs.append(("<turn|>", True))
                segs.append(("\n", False))
        segs.append(("<|turn>", True))
        segs.append(("model\n", False))
        return segs, ["<turn|>", "<eos>"], False

    if arch in ("qwen2", "qwen3", "qwen3moe", "qwen35", "qwen35moe") and "deepseek" not in low:
        for m in messages:
            role = str(m.get("role") or "user")
            if role == "developer":
                role = "system"
            content = _msg_text(m)
            segs.append(("<|im_start|>", True))
            segs.append((f"{role}\n", False))
            segs.append((content, False))
            segs.append(("<|im_end|>", True))
            segs.append(("\n", False))
        segs.append(("<|im_start|>", True))
        segs.append(("assistant\n", False))
        started_in_think = False
        if arch in ("qwen35", "qwen35moe"):
            if enable_thinking:
                segs.append(("<think>", True))
                segs.append(("\n", False))
                started_in_think = True
            else:
                segs.append(("<think>", True))
                segs.append(("\n\n", False))
                segs.append(("</think>", True))
                segs.append(("\n\n", False))
        return segs, ["<|im_end|>", "<|endoftext|>"], started_in_think

    if "deepseek" in low:
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                segs.append((content + "\n", False))
            elif role == "user":
                segs.append(("<｜User｜>", True))
                segs.append((content, False))
            elif role == "assistant":
                segs.append(("<｜Assistant｜>", True))
                segs.append((content, False))
                segs.append(("<｜end▁of▁sentence｜>", True))
        segs.append(("<｜Assistant｜>", True))
        return segs, ["<｜end▁of▁sentence｜>"], False

    if "mistral" in low:
        sys_txt = ""
        for m in messages:
            role = str(m.get("role") or "user")
            content = _msg_text(m)
            if role in ("system", "developer"):
                sys_txt = f"[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]"
            elif role == "user":
                if sys_txt:
                    segs.append((sys_txt, True))
                    sys_txt = ""
                segs.append(("[INST]", True))
                segs.append((content, False))
                segs.append(("[/INST]", True))
            elif role == "assistant":
                segs.append((content, False))
                segs.append(("</s>", True))
        return segs, ["</s>"], False

    # Default Llama-3 style
    segs.append(("<|begin_of_text|>", True))
    for m in messages:
        role = str(m.get("role") or "user")
        content = _msg_text(m)
        segs.append(("<|start_header_id|>", True))
        segs.append((role, False))
        segs.append(("<|end_header_id|>", True))
        segs.append((f"\n\n{content}", False))
        segs.append(("<|eot_id|>", True))
    segs.append(("<|start_header_id|>", True))
    segs.append(("assistant", False))
    segs.append(("<|end_header_id|>", True))
    segs.append(("\n\n", False))
    return segs, ["<|eot_id|>", "<|end_of_text|>"], False


def format_chat_prompt(
    arch: str,
    messages: list[dict[str, Any]],
    model_name: str = "",
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    preserve_thinking: bool = True,
) -> tuple[str, list[str]]:
    """Clean, architecture-accurate flat chat prompt formatter (zero jinja2 dependency)."""
    segs, stops, _ = format_chat_segments(arch, messages, model_name, enable_thinking=enable_thinking,
                                          reasoning_effort=reasoning_effort, preserve_thinking=preserve_thinking)
    return "".join(t for t, _ in segs), stops


def encode_chat_segments(tok: Any, segs: list[tuple[str, bool]], worker: Any = None) -> list[int]:
    ids: list[int] = []
    for text, allow_special in segs:
        if text:
            if worker is not None and isinstance(tok, NativeEngineTokenizer):
                ids.extend(tok.encode(text, parse_special=allow_special, worker=worker))
            else:
                ids.extend(tok.encode(text, parse_special=allow_special))
    return ids


def validate_decode_wire(decode_wire: str | None, mode: str) -> None:
    """Wave-8G TP decode wire: auto|f32|bf16; bf16 rounds the TP partial sums, so it never runs lossless."""
    if decode_wire is None:
        return
    if decode_wire not in ("auto", "f32", "bf16"):
        raise ValueError(f"Invalid --decode-wire {decode_wire!r}; expected auto, f32, or bf16")
    if decode_wire == "bf16" and mode == "lossless":
        raise ValueError("--decode-wire bf16 is lossy and cannot run --mode lossless; use --mode balanced or speed")


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    """Mirror b70::env_flag's atoi-style prefix for ordinary integer values."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    # Nonempty whitespace or a non-numeric prefix converts to zero.
    # Unlike int(), atoi accepts a numeric prefix and only ASCII digits.
    match = re.match(r"[ \t\n\r\v\f]*[+-]?([0-9]+)", raw)
    return bool(match and match[1].lstrip("0"))


def validate_p2p_mode(p2p: str | None) -> None:
    """Direct GPU P2P toggle: auto|off (None = defer to B70_TP_P2P / engine default auto)."""
    if p2p is None:
        return
    if p2p not in ("auto", "off"):
        raise ValueError(f"Invalid --p2p {p2p!r}; expected auto or off")


def validate_dflash_args(dflash: str, dflash_spec: int, mtp: int, slots: int, mtp_weights: str | None = None) -> None:
    """Qwen4 DFlash-2 supports up to eight slots and one to seven drafts per slot."""
    if mtp_weights is not None and (not mtp_weights or mtp_weights.startswith("-")):
        raise ValueError("--mtp-weights needs a path that does not start with '-'")
    if not dflash:
        return
    if mtp_weights or os.environ.get("B70_MTP_WEIGHTS"):
        raise ValueError("--mtp-weights and --dflash are mutually exclusive")
    if not 1 <= slots <= 8:
        raise ValueError(f"--dflash requires --slots 1..8 (got {slots})")
    if mtp > 0:
        raise ValueError(f"--dflash and --mtp {mtp} are mutually exclusive (DFlash-2 replaces blk.40 MTP)")
    if dflash_spec < 1 or dflash_spec > 7:
        raise ValueError(f"Invalid --dflash-spec {dflash_spec}; expected 1..7")


def validate_inkling_args(draft: str, vision: str, dflash: str, spec: int, mtp: int, slots: int) -> None:
    """M9 native Inkling-2-Mini: --draft <dflash2.gguf> [--spec 1..7] and --vision <mmproj.gguf>, one sequence only."""
    if draft:
        if dflash:
            raise ValueError("--draft (Inkling-2 DFlash-2 GGUF) and --dflash (Qwen4 DFlash-2 directory) are mutually exclusive")
        if slots != 1:
            raise ValueError(f"--draft requires --slots 1 (got {slots}); native Inkling-2 wide decoding has no drafter")
        if mtp > 0:
            raise ValueError(f"--draft and --mtp {mtp} are mutually exclusive (Inkling-2 has no MTP head)")
        if spec < 1 or spec > 7:
            raise ValueError(f"Invalid --spec {spec}; expected 1..7 with --draft")
    if vision and slots > 1:
        raise ValueError(f"--vision requires --slots 1 (got {slots}); native Inkling-2 wide decoding has no vision encoder")


def validate_vision_arg(vision: str) -> None:
    """HTTP image input is not routed to the engine yet: fail closed rather than load an unusable projector."""
    if vision:
        raise ValueError(
            "--vision is not supported yet: universal_server.py does not route HTTP image input to the engine, "
            "so loading the mmproj would only waste VRAM. Serve Inkling-2 text-only (omit --vision)."
        )


def validate_draft_arch(draft: str, arch: str) -> None:
    """--draft is the Inkling-2 DFlash-2 drafter: refuse it for any other loaded architecture."""
    if draft and arch not in INKLING2_ARCHS:
        raise ValueError(
            f"--draft (Inkling-2 DFlash-2 drafter) requires an Inkling-2 model, but the engine loaded arch={arch!r}"
            " (use --dflash for Qwen4)"
        )


def fed_cached_tokens(fed: str, submitted_tokens: int) -> int | None:
    """Old workers do not reuse prefixes. New workers report restored and evaluated rows."""
    words = fed.split()
    if len(words) < 4 or words[0] != "@@FED":
        return None
    counts: dict[str, int] = {}
    for field in words[4:]:
        name, sep, value = field.partition("=")
        if name not in ("restored", "eval"):
            continue
        if not sep or name in counts or not value.isascii() or not value.isdecimal():
            return None
        # Counts cannot exceed the number of submitted tokens. Check length
        # before int() so even an invalid oversized count leaves the pipe usable.
        if len(value) > len(str(submitted_tokens)):
            return None
        counts[name] = int(value)
    if not counts:
        return None if any(x.partition("=")[0] == "restore_ms" for x in words[4:]) else 0
    if (words[1] != str(submitted_tokens) or counts.keys() != {"restored", "eval"}
            or counts["restored"] + counts["eval"] != submitted_tokens):
        return None
    return counts["restored"]


class WideMtpUnavailable(RuntimeError):
    """The engine rejected WM before advancing any slot."""


_BOOLEAN_CAPABILITIES = ("g2", "sampling", "vision", "host_cache")


def _health_capabilities(caps: dict[str, str]) -> dict[str, str | bool]:
    return {**caps, **{name: caps.get(name) == "1" for name in _BOOLEAN_CAPABILITIES}}


def _exchange_line(worker: "EngineWorker", command: bytes) -> bytes:
    """Own the shared engine pipes from the first command byte through its one-line reply."""
    with worker.lock:
        worker._write_all(command)
        return worker._readline_bytes()


class EngineWorker:
    has_g2 = False

    def __init__(
        self,
        engine_bin: str,
        on_card: str | None,
        card: int,
        cards: str,
        gguf: str,
        ctx: int,
        kv: str,
        mtp: int = -1,
        slots: int = 1,
        ple: str = "",
        mtp_adaptive: bool = False,
        mtp_tau: float | None = None,
        mtp_tau_cum: float | None = None,
        dflash: str = "",
        dflash_spec: int = 7,
        mode: str = "lossless",
        speed_topk: int | None = None,
        speed_delta: float | None = None,
        decode_wire: str | None = None,
        p2p: str | None = None,
        draft: str = "",
        vision: str = "",
        mtp_weights: str | None = None,
    ):
        if mtp < -1 or mtp > 7:
            raise ValueError(f"Invalid --mtp {mtp}; expected -1 (auto) or 0..7")
        if slots < 1 or slots > 64:
            raise ValueError(f"Invalid --slots {slots}; expected 1..64")
        if mode not in ("lossless", "balanced", "speed"):
            raise ValueError(f"Invalid --mode {mode!r}; expected lossless, balanced, or speed")
        validate_decode_wire(decode_wire, mode)
        validate_p2p_mode(p2p)
        validate_dflash_args(dflash, dflash_spec, mtp, slots, mtp_weights)
        validate_inkling_args(draft, vision, dflash, dflash_spec, mtp, slots)

        card_spec = cards.strip() if cards.strip() else str(card)
        card_list = [c.strip() for c in card_spec.split(",") if c.strip()]
        is_multi = len(card_list) > 1
        extra: list[str] = []
        if ple:
            extra.extend(["--ple", ple])
        if mtp_weights:
            extra.extend(["--mtp-weights", mtp_weights])
        extra.extend(["--mode", mode])
        if speed_topk is not None:
            extra.extend(["--speed-topk", str(speed_topk)])
        if speed_delta is not None:
            extra.extend(["--speed-delta", str(speed_delta)])
        if decode_wire is not None:
            extra.extend(["--decode-wire", decode_wire])
        if p2p is not None:
            extra.extend(["--p2p", p2p])
        if mtp >= 0:
            extra.extend(["--mtp", str(mtp)])
        if mtp_adaptive:
            extra.append("--mtp-adaptive")
        if mtp_tau is not None:
            extra.extend(["--mtp-tau", str(mtp_tau)])
        if mtp_tau_cum is not None:
            extra.extend(["--mtp-tau-cum", str(mtp_tau_cum)])
        if slots > 1:
            extra.extend(["--slots", str(slots)])
        if dflash:
            extra.extend(["--dflash", dflash, "--spec", str(dflash_spec)])
        if draft:
            extra.extend(["--draft", draft, "--spec", str(dflash_spec)])
        if vision:
            extra.extend(["--vision", vision])

        if on_card and Path(on_card).is_file():
            if is_multi:
                # on-card.sh sets ONEAPI_DEVICE_SELECTOR="level_zero:c0;level_zero:c1;...", exposing 0..k-1 inside
                local_cards = ",".join(str(i) for i in range(len(card_list)))
                cmd = [on_card, card_spec, engine_bin, "--model", gguf, "--cards", local_cards, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
            else:
                # on-card.sh isolates ONEAPI_DEVICE_SELECTOR=level_zero:<card>, so device index inside is 0
                cmd = [on_card, card_spec, engine_bin, "--model", gguf, "--card", "0", "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
        else:
            if is_multi:
                cmd = [engine_bin, "--model", gguf, "--cards", card_spec, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]
            else:
                cmd = [engine_bin, "--model", gguf, "--card", card_spec, "--ctx", str(ctx), "--kv", kv, *extra, "--serve"]

        proc_env = dict(os.environ)
        # Forward adaptive MTP hints via env too for graceful compatibility with Wave-4A builds
        if mtp_adaptive:
            proc_env.setdefault("B70_MTP_ADAPTIVE", "1")
        if mtp_tau is not None:
            proc_env.setdefault("B70_MTP_TAU", str(mtp_tau))
        if mtp_tau_cum is not None:
            proc_env.setdefault("B70_MTP_TAU_CUM", str(mtp_tau_cum))
        if p2p is not None:
            proc_env["B70_TP_P2P"] = "0" if p2p == "off" else "1"

        self.cmd = cmd
        self.card_spec = card_spec
        self._rx_buf = bytearray()
        self.lock = threading.Lock()
        self.arch = "llama"
        self.ctx = ctx
        self.has_native_ctx = False
        self.native_text_chat = ""
        self.kv = kv
        self.mode = mode
        self.wire = "f32"
        self.p2p = p2p
        self.eos_id = -1
        self.mtp = max(0, mtp)
        self.wide_mtp = False
        self.wide_df2_prefill_window = 0
        self.mtp_adaptive = bool(mtp_adaptive)
        self.mtp_tau = mtp_tau
        self.mtp_tau_cum = mtp_tau_cum
        self.slots = max(1, slots)
        self.tp = len(card_list) or 1
        self.dflash = dflash
        self.draft = draft
        self.vision = vision
        self.dflash_spec = dflash_spec if (dflash or draft) else 0
        self.spec_kind = "dflash2" if (dflash or draft) else ("mtp" if mtp > 0 else "none")
        # Compatibility fields can fall back to requested settings. Keep native evidence separate.
        self.observed_spec_kind: str | None = None
        self.observed_spec_depth: int | None = None
        self.has_native_tok = False
        self.ready = False
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            env=proc_env,
            text=False,
            bufsize=0,
        )
        try:
            assert self.proc.stdin and self.proc.stdout
            self._in_fd = self.proc.stdin.fileno()
            self._out_fd = self.proc.stdout.fileno()
            self._wait_until_ready()
        except BaseException:
            # The replica pool cannot close a worker whose constructor failed.
            try:
                self.close()
            except Exception as exc:
                print(f"[universal_server] engine startup cleanup failed: {exc}", file=sys.stderr, flush=True)
            raise

    def _wait_until_ready(self) -> None:
        self.capabilities: dict[str, str] = {}
        while True:
            raw_line = self._readline_bytes()
            if not raw_line:
                raise RuntimeError(f"b70_engine exited before @@READY (rc={self.proc.poll()})")
            line = raw_line.decode("utf-8", errors="replace").strip()
            fields = line.split()
            if fields and fields[0] == "@@CAP":
                for field in fields[1:]:
                    key, sep, value = field.partition("=")
                    if key and sep:
                        self.capabilities[key] = value
                continue
            if line.startswith("@@READY"):
                self.supports_g2 = self.has_g2 = self.capabilities.get("g2") == "1"
                self.supports_sampling = self.capabilities.get("sampling") == "1"
                self.supports_vision = self.capabilities.get("vision") == "1"
                self.supports_host_cache = self.capabilities.get("host_cache") == "1"
                reported_wide_mtp = None
                for tok in fields[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        if k == "arch":
                            self.arch = v
                        elif k == "ctx":
                            self.ctx = int(v)
                            self.has_native_ctx = self.ctx > 0
                        elif k == "kv":
                            self.kv = v
                        elif k == "mode":
                            self.mode = v
                        elif k == "wire":
                            self.wire = v
                        elif k == "eos":
                            self.eos_id = int(v)
                        elif k == "mtp":
                            self.mtp = int(v)
                            # @@READY uses mtp= for the effective depth of either draft method.
                            self.observed_spec_depth = self.mtp
                        elif k == "mtp_adaptive":
                            self.mtp_adaptive = v in ("1", "true", "True")
                        elif k == "native_text_chat" and v in ("lfm3", "minicpm5"):
                            self.native_text_chat = v
                        elif k == "wide_mtp":
                            reported_wide_mtp = v in ("1", "true", "True")
                        elif k == "wide_df2_prefill_window":
                            self.wide_df2_prefill_window = int(v)
                        elif k == "slots":
                            self.slots = int(v)
                        elif k == "tp":
                            self.tp = int(v)
                        elif k == "tok":
                            self.has_native_tok = (v == "1")
                        elif k == "spec":
                            self.spec_kind = v
                            self.observed_spec_kind = v or None
                # Wave-9D advertised the effective Qwen4 MTP depth before it had a
                # separate WM capability field. An explicit capability takes precedence.
                if reported_wide_mtp is None:
                    reported_wide_mtp = (self.arch == "qwen4exp" and self.slots <= 8
                                         and self.observed_spec_kind in (None, "mtp")
                                         and 0 < (self.observed_spec_depth or 0) <= 3)
                self.wide_mtp = self.slots > 1 and (self.mtp > 0 or bool(self.dflash)) and reported_wide_mtp
                self.ready = True
                break

    def _write_all(self, data: bytes) -> None:
        mv = memoryview(data)
        total = 0
        n = len(mv)
        while total < n:
            written = os.write(self._in_fd, mv[total:])
            if written <= 0:
                raise BrokenPipeError("b70_engine stdin closed")
            total += written

    def _readline_bytes(self) -> bytes:
        buf = self._rx_buf
        # Long native tokenizer replies put every ID on one line. Do not
        # rescan the prefix we already know has no newline after each read.
        scanned = 0
        while True:
            nl = buf.find(b"\n", scanned)
            if nl != -1:
                line = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return line
            chunk = os.read(self._out_fd, 65536)
            if not chunk:
                if buf:
                    line = bytes(buf)
                    buf.clear()
                    return line
                return b""
            scanned = len(buf)
            buf.extend(chunk)

    def _read_lines_batch(self) -> list[bytes]:
        """Read at least one newline-terminated line, draining all lines currently in the OS pipe."""
        buf = self._rx_buf
        scanned = 0
        while True:
            nl = buf.rfind(b"\n", scanned)
            if nl != -1:
                block = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return block.splitlines()
            chunk = os.read(self._out_fd, 4096)
            if not chunk:
                if buf:
                    rem = bytes(buf)
                    buf.clear()
                    return rem.splitlines()
                return []
            scanned = len(buf)
            buf.extend(chunk)

    def load_vocab_pieces(self) -> list[bytes]:
        with self.lock:
            self._write_all(b"V\n")
            hdr = self._readline_bytes().decode("ascii", errors="replace").strip().split()
            if not hdr or hdr[0] != "@@VOCAB":
                raise RuntimeError(f"b70_engine native vocab dump failed: {hdr!r}")
            n = int(hdr[1])
            return [bytes.fromhex(self._readline_bytes().strip().decode("ascii")) for _ in range(n)]

    def encode_text(self, text: str, parse_special: bool = True) -> list[int]:
        hx = text.encode("utf-8").hex()
        cmd = "E" if parse_special else "E0"
        command = f"{cmd} {hx}\n".encode("ascii")
        # Native tokenization shares R/F/G and W/WM stdin/stdout. Keep each
        # command and reply atomic, but prepare the wire and unpack IDs off-lock.
        reply = _exchange_line(self, command)
        parts = reply.split()
        if not parts or parts[0] != b"@@IDS":
            raise RuntimeError(f"b70_engine native encode failed: {reply!r}")
        return [int(x) for x in parts[1:]]

    def encode_native_text_chat(self, messages: list[dict[str, Any]], thinking: bool) -> tuple[list[int], list[int]]:
        fields = ["TC", str(int(thinking))]
        roles = ("system", "user", "assistant", "developer") if self.native_text_chat == "minicpm5" else ("system", "user", "assistant")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in roles:
                raise ChatRequestError("Native chat received an unsupported text turn role")
            role = message["role"]
            if message.get("tool_calls") or message.get("function_call") or message.get("tool_call_id"):
                raise ChatRequestError("Structured tool call history is not supported by the native text-only chat endpoint")
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        parts.append(part["text"])
                    else:
                        raise ChatRequestError("Native chat only supports text content")
                content = "".join(parts)
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise ChatRequestError("Native chat only supports text content")
            reasoning = message.get("reasoning_content")
            if role == "assistant" and reasoning:
                if not isinstance(reasoning, str):
                    raise ChatRequestError("reasoning_content must be text")
                if not content.startswith("<think>"):
                    content = "<think>" + reasoning + "</think>" + content
            fields.append(role + ":" + content.encode("utf-8").hex())
        command = (" ".join(fields) + "\n").encode("ascii")
        reply = _exchange_line(self, command)
        parts = reply.split()
        if len(parts) < 3 or parts[0] != b"@@CHAT":
            raise RuntimeError(f"b70_engine native text chat encode failed: {reply!r}")
        stops = [] if parts[1] == b"-" else [int(t) for t in parts[1].split(b",")]
        return [int(t) for t in parts[2:]], stops

    def reset(self) -> None:
        """R: clear every sequence, and the engine's needs-reset state after a failed step."""
        line = _exchange_line(self, b"R\n").decode("ascii", errors="replace").strip()
        if line != "@@OK":
            raise RuntimeError(f"b70_engine reset failed: {line!r}")

    def _drain_request(self, f_pending: bool) -> None:
        """After a failed R or F of a pipelined R/F/G request, read the replies the engine still sends for it (F's one
        line, then G's lines up to @@DONE or @@ERR), so the next request reads its own replies."""
        if f_pending and not self._readline_bytes():
            raise RuntimeError("Engine terminated during a failed request")
        while True:
            raw = self._readline_bytes()
            if not raw:
                raise RuntimeError("Engine terminated during a failed request")
            if raw.startswith(b"@@DONE") or raw.startswith(b"@@ERR"):
                return

    def hint_wide_prefill_end(self, slot: int, end: int) -> None:
        """Let the DFlash-2 graph skip prompt taps older than its attention window."""
        reply = _exchange_line(self, f"O wide_prefill_end_{slot} {end}\n".encode("ascii")).strip()
        if reply != b"@@OK":
            raise RuntimeError(f"Unexpected wide prefill hint reply: {reply!r}")

    def wide_step(self, slot_pos_toks: list[tuple[int, int, int]]) -> list[int]:
        if not slot_pos_toks:
            return []
        tup_s = " ".join(f"{s}:{p}:{t}" for s, p, t in slot_pos_toks)
        reply = _exchange_line(self, f"W {len(slot_pos_toks)} {tup_s}\n".encode("ascii"))
        line = reply.decode("ascii", errors="replace").strip()
        if not line.startswith("@@WTOK"):
            raise RuntimeError(f"Unexpected wide-batch reply: {line!r}")
        parts = line.split()[1:]
        if len(parts) < len(slot_pos_toks):
            raise RuntimeError(f"Truncated wide-batch reply (expected {len(slot_pos_toks)} toks): {line!r}")
        # Trailing field is elapsed ms
        return [int(x) for x in parts[: len(slot_pos_toks)]]

    def wide_mtp_step(self, entries: list[tuple[int, int, int, int]]) -> list[list[int]]:
        if not entries:
            return []
        args = " ".join(f"{slot}:{pos}:{tok}:{cap}" for slot, pos, tok, cap in entries)
        reply = _exchange_line(self, f"WM {len(entries)} {args}\n".encode("ascii"))
        line = reply.decode("ascii", errors="replace").strip()
        if line in ("@@ERR no_wide_mtp", "@@ERR unknown_cmd"):
            self.wide_mtp = False
            raise WideMtpUnavailable(line)
        fields = line.split()
        if len(fields) != len(entries) + 2 or fields[0] != "@@WMTOK":
            raise RuntimeError(f"Unexpected wide MTP reply: {line!r}")
        try:
            float(fields[-1])  # elapsed milliseconds
            rows = [[int(t) for t in field.split(",")] for field in fields[1:-1]]
        except ValueError as exc:
            raise RuntimeError(f"Malformed wide MTP reply: {line!r}") from exc
        if any(len(row) > cap or min(row) < 0 for row, (_, _, _, cap) in zip(rows, entries)):
            raise RuntimeError(f"Invalid wide MTP token row: {line!r}")
        return rows

    def generate_with_reason(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Callable[[int], None],
        on_flush: Callable[[], None] | None = None,
        on_prefill: Callable[[int | None], None] | None = None,
    ) -> tuple[int, str]:
        if max_tokens <= 0:
            return 0, "length"
        if not prompt_ids:
            prompt_ids = [0]
        stop_s = " ".join(str(s) for s in stop_ids)
        # Pipeline R + F + G in ONE single pipe write (zero intermediate IPC round-trips before TTFT!).
        req_wire = (
            "R\nF "
            + " ".join(str(t) for t in prompt_ids)
            + f"\n{'G2' if self.has_g2 else 'G'} {max_tokens}"
            + (f" {stop_s}" if stop_s else "")
            + "\n"
        ).encode("ascii")
        # The engine has one untagged reply stream. Keep this entire R/F/G
        # transaction together through DONE so another request's E or TC
        # cannot consume its replies.
        with self.lock:
            self._write_all(req_wire)
            ok = self._readline_bytes().decode("ascii", errors="replace").strip()
            if ok != "@@OK":
                self._drain_request(f_pending=True)
                raise RuntimeError(f"b70_engine reset failed: {ok!r}")
            fed = self._readline_bytes().decode("ascii", errors="replace").strip()
            if not fed.startswith("@@FED"):
                self._drain_request(f_pending=False)
                raise RuntimeError(f"Unexpected prefill reply: {fed}")

            if on_prefill is not None:
                on_prefill(fed_cached_tokens(fed, len(prompt_ids)))

            gen_n = 0
            saw_eos = False
            context_limit = False
            done = False
            client_err: Exception | None = None
            while not done:
                lines = self._read_lines_batch()
                if not lines:
                    raise RuntimeError("Engine terminated during generation")
                batch_emitted = False
                for raw in lines:
                    if raw.startswith(b"@@TOK "):
                        tid = int(raw[6:])
                        gen_n += 1
                        if client_err is None:
                            try:
                                on_token(tid)
                                batch_emitted = True
                            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                                client_err = exc
                    elif raw.startswith(b"@@EOS"):
                        saw_eos = True
                    elif raw.startswith(b"@@DONE"):
                        if self.has_g2:
                            context_limit = raw.split()[3:] == [b"reason=context"]
                        done = True
                        break
                    elif raw.startswith(b"@@ERR"):
                        raise RuntimeError(raw.decode("utf-8", errors="replace"))
                if batch_emitted and on_flush is not None and client_err is None:
                    try:
                        on_flush()
                    except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                        client_err = exc
            if client_err is not None:
                raise client_err
            finish_reason = "length" if not saw_eos and (context_limit or gen_n >= max_tokens) else "stop"
            return gen_n, finish_reason

    def generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Callable[[int], None],
    ) -> int:
        gen_n, _ = self.generate_with_reason(prompt_ids, max_tokens, stop_ids, on_token)
        return gen_n

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self._write_all(b"Q\n")
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3)
        finally:
            for pipe in (self.proc.stdin, self.proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass


@dataclass(eq=False)
class _BatchRequest:
    prompt_ids: list[int]
    max_tokens: int
    stop_ids: set[int]
    out_queue: "queue.Queue[tuple[str, Any]]" = field(default_factory=queue.Queue)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    slot: int = -1
    pos: int = 0
    prompt_idx: int = 0
    cur_tok: int = -1
    gen_count: int = 0
    phase: str = "prefill"


class ContinuousBatchScheduler:
    """Advance prompt and single-token rows with W and eligible speculative decode rows with WM."""

    _MAX_ADMISSION_BYPASSES = 7
    _SHORT_PROMPT = 128
    _LONG_PROMPT = 256

    def __init__(self, worker: EngineWorker) -> None:
        self.worker = worker
        self.max_slots = max(1, worker.slots)
        self._cond = threading.Condition()
        self._waiting: collections.deque[_BatchRequest] = collections.deque()
        self._admission_bypasses = 0
        self._contended_prefill_ticks = 0
        self._free_slots: collections.deque[int] = collections.deque(range(self.max_slots))
        # Experimental: avoid touching cold high-ID KV slots during sparse traffic.
        self._pack_slots = (getattr(worker, "arch", None) == "qwen4exp"
                            and os.environ.get("B70_WIDE_PACK_SLOTS") == "1")
        self._active: dict[int, _BatchRequest] = {}
        self._stopped = False

        # Live telemetry (updated by scheduler thread, read under _cond)
        self.total_wide_steps = 0
        self.total_wide_tokens = 0
        self.total_wide_prefill_positions = 0
        self.total_wide_output_tokens = 0
        self.total_wide_mtp_steps = 0
        self.total_wide_mtp_rows = 0
        self.total_wide_mtp_tokens = 0
        self.max_batch_seen = 0
        self.max_wide_slot_id_seen = -1
        self.active_count = 0
        self.waiting_count = 0

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"wide-sched-{worker.card_spec}",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        cancel_event: threading.Event | None = None,
    ) -> _BatchRequest:
        req = _BatchRequest(
            prompt_ids=list(prompt_ids) if prompt_ids else [0],
            max_tokens=max(0, int(max_tokens)),
            stop_ids=set(stop_ids),
            cancel_event=cancel_event if cancel_event is not None else threading.Event(),
        )
        if req.max_tokens <= 0:
            req.out_queue.put(("done", ("length", 0)))
            return req
        with self._cond:
            if self._stopped:
                req.out_queue.put(("err", RuntimeError("Continuous batch scheduler is stopped")))
                return req
            self._waiting.append(req)
            self.waiting_count = len(self._waiting)
            self._cond.notify()
        return req

    def generate_with_reason(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Callable[[int], None],
        cancel_event: threading.Event | None = None,
    ) -> tuple[int, str]:
        cancel = cancel_event if cancel_event is not None else threading.Event()
        req = self.submit(prompt_ids, max_tokens, stop_ids, cancel_event=cancel)
        gen_n = 0
        try:
            while True:
                if cancel.is_set():
                    raise concurrent.futures.CancelledError()
                try:
                    # An external event can fire while the scheduler is inside a native step.
                    kind, payload = req.out_queue.get(timeout=0.1 if cancel_event is not None else None)
                except queue.Empty:
                    continue
                if kind == "tok":
                    if cancel.is_set():
                        raise concurrent.futures.CancelledError()
                    gen_n += 1
                    on_token(int(payload))
                elif kind == "done":
                    finish_reason, _ = payload
                    return gen_n, finish_reason
                elif kind == "err":
                    raise payload
        except BaseException:
            cancel.set()
            with self._cond:
                self._cond.notify()
            raise
        finally:
            cancel.set()

    def _release_slot(self, slot: int) -> None:
        self._active.pop(slot, None)
        self._free_slots.append(slot)

    @staticmethod
    def _notify_cancelled(req: _BatchRequest) -> None:
        req.out_queue.put(("err", concurrent.futures.CancelledError()))

    def _cancel_active(self, slot: int) -> None:
        req = self._active[slot]
        self._release_slot(slot)
        self._notify_cancelled(req)

    def _next_waiting(self) -> _BatchRequest:
        # Preserve FIFO when everyone fits. Under contention the oldest request
        # can lose at most seven admissions, even if short requests keep arriving.
        if (len(self._waiting) > len(self._free_slots)
                and self._admission_bypasses < self._MAX_ADMISSION_BYPASSES):
            shortest = min(self._waiting, key=lambda req: len(req.prompt_ids))
            if shortest is not self._waiting[0]:
                self._waiting.remove(shortest)
                self._admission_bypasses += 1
                return shortest
        self._admission_bypasses = 0
        return self._waiting.popleft()

    def _prioritize_plain(self, plain: list[_BatchRequest]) -> list[_BatchRequest]:
        # Each W row advances just one position. Let latency-sensitive slots run
        # narrower batches, then include every long prefill on the shared tick.
        priority = [req for req in plain if req.phase == "decode" or len(req.prompt_ids) <= self._LONG_PROMPT]
        interval = 1
        if priority and len(priority) < len(plain):
            if any(req.phase == "prefill" and len(req.prompt_ids) <= self._SHORT_PROMPT for req in priority):
                interval = 4
            elif any(req.phase == "decode" for req in priority):
                interval = 2
        if interval == 1:
            self._contended_prefill_ticks = 0
            return plain
        self._contended_prefill_ticks += 1
        return priority if self._contended_prefill_ticks % interval else plain

    def _run_loop(self) -> None:
        while True:
            # 1. Reap any cancelled active slots before building the batch
            for s in list(self._active.keys()):
                if self._active[s].cancel_event.is_set():
                    self._cancel_active(s)

            # 2. Wait for work when idle and admit waiting requests into any free slots
            with self._cond:
                while not self._active and not self._waiting and not self._stopped:
                    self.active_count = 0
                    self.waiting_count = 0
                    self._cond.wait(timeout=0.5)
                if self._stopped:
                    # Fail any remaining requests cleanly
                    while self._waiting:
                        w = self._waiting.popleft()
                        w.out_queue.put(("err", RuntimeError("Server shutting down")))
                    for req in self._active.values():
                        req.out_queue.put(("err", RuntimeError("Server shutting down")))
                    self._active.clear()
                    self.active_count = 0
                    self.waiting_count = 0
                    return

                while self._free_slots and self._waiting:
                    req = self._next_waiting()
                    if req.cancel_event.is_set():
                        self._notify_cancelled(req)
                        continue
                    if self._pack_slots:
                        slot = min(self._free_slots)
                        self._free_slots.remove(slot)
                    else:
                        slot = self._free_slots.popleft()
                    req.slot = slot
                    req.pos = 0
                    req.prompt_idx = 0
                    req.cur_tok = -1
                    req.gen_count = 0
                    req.phase = "prefill"
                    self._active[slot] = req

                self.active_count = len(self._active)
                self.waiting_count = len(self._waiting)

            if not self._active:
                continue

            plain: list[_BatchRequest] = []
            speculative: list[_BatchRequest] = []
            for slot in sorted(self._active.keys()):
                req = self._active[slot]
                if req.cancel_event.is_set():
                    self._cancel_active(slot)
                    continue
                if req.pos >= self.worker.ctx:
                    req.out_queue.put(("done", ("length", req.gen_count)))
                    self._release_slot(slot)
                    continue
                if (getattr(self.worker, "wide_mtp", False) and req.phase == "decode"
                        and min(req.max_tokens - req.gen_count, self.worker.ctx - req.pos) > 1):
                    speculative.append(req)
                else:
                    plain.append(req)

            try:
                # All eligible decoders share one WM, followed by at most one W
                # before the next admission and decode round.
                for requests, use_mtp in ((speculative, True), (self._prioritize_plain(plain), False)):
                    batch = [req for req in requests if not req.cancel_event.is_set()]
                    if batch:
                        self._step(batch, use_mtp)
            except Exception as exc:
                # All slots share one engine reset, including a cohort that did not run yet.
                for slot, req in list(self._active.items()):
                    req.out_queue.put(("err", exc))
                    self._release_slot(slot)
                try:
                    self.worker.reset()
                except Exception as reset_exc:
                    print(f"[universal_server] wide reset after a failed step failed: {reset_exc}",
                          file=sys.stderr, flush=True)

    def _step(self, batch: list[_BatchRequest], use_mtp: bool) -> None:
        args = [(req.slot, req.pos, req.prompt_ids[req.prompt_idx] if req.phase == "prefill" else req.cur_tok)
                for req in batch]
        if use_mtp:
            draft_k = self.worker.dflash_spec if getattr(self.worker, "dflash", "") else self.worker.mtp
            entries = [(*arg, min(draft_k + 1, req.max_tokens - req.gen_count, self.worker.ctx - req.pos))
                       for arg, req in zip(args, batch)]
            try:
                rows = self.worker.wide_mtp_step(entries)
            except WideMtpUnavailable:
                # These replies explicitly guarantee that WM never advanced the engine.
                use_mtp = False
        if not use_mtp:
            window = getattr(self.worker, "wide_df2_prefill_window", 0)
            if window > 0:
                for req in batch:
                    end = min(len(req.prompt_ids), self.worker.ctx)
                    if req.pos == 0 and end > window:
                        self.worker.hint_wide_prefill_end(req.slot, end)
            rows = [[token] for token in self.worker.wide_step(args)]

        prefill_positions = sum(req.phase == "prefill" for req in batch)
        positions = sum(len(row) for row in rows)
        output_tokens = 0
        max_slot_id = -1
        for req, row in zip(batch, rows):
            max_slot_id = max(max_slot_id, req.slot)
            for next_tok in row:
                if req.cancel_event.is_set():
                    self._cancel_active(req.slot)
                    break
                req.pos += 1
                if req.phase == "prefill":
                    req.prompt_idx += 1
                    if req.prompt_idx < len(req.prompt_ids):
                        if req.pos >= self.worker.ctx:
                            req.out_queue.put(("done", ("length", req.gen_count)))
                            self._release_slot(req.slot)
                        break
                    req.phase = "decode"
                if next_tok in req.stop_ids:
                    req.out_queue.put(("done", ("stop", req.gen_count)))
                    self._release_slot(req.slot)
                    break
                req.cur_tok = next_tok
                req.gen_count += 1
                req.out_queue.put(("tok", next_tok))
                output_tokens += 1
                if req.gen_count >= req.max_tokens or req.pos >= self.worker.ctx:
                    req.out_queue.put(("done", ("length", req.gen_count)))
                    self._release_slot(req.slot)
                    break

        # Engine positions include verified suffixes discarded at a stop or disconnect.
        with self._cond:
            self.total_wide_steps += 1
            self.total_wide_tokens += positions
            self.total_wide_prefill_positions += prefill_positions
            self.total_wide_output_tokens += output_tokens
            self.max_batch_seen = max(self.max_batch_seen, len(batch))
            self.max_wide_slot_id_seen = max(self.max_wide_slot_id_seen, max_slot_id)
            if use_mtp:
                self.total_wide_mtp_steps += 1
                self.total_wide_mtp_rows += len(batch)
                self.total_wide_mtp_tokens += positions

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "active_slots": self.active_count,
                "waiting_requests": self.waiting_count,
                "wide_steps": self.total_wide_steps,
                # Legacy name: successful engine input positions, not completions.
                "wide_tokens": self.total_wide_tokens,
                "wide_prefill_positions": self.total_wide_prefill_positions,
                "wide_decode_positions": self.total_wide_tokens - self.total_wide_prefill_positions,
                "wide_output_tokens": self.total_wide_output_tokens,
                "wide_mtp": getattr(self.worker, "wide_mtp", False),
                "wide_mtp_steps": self.total_wide_mtp_steps,
                "wide_mtp_rows": self.total_wide_mtp_rows,
                "wide_mtp_tokens": self.total_wide_mtp_tokens,
                "max_batch_seen": self.max_batch_seen,
                "wide_slot_packing": self._pack_slots,
                "max_wide_slot_id_seen": self.max_wide_slot_id_seen,
            }

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=5.0)


@dataclass
class ReplicaWorker:
    index: int
    card_spec: str
    engine: EngineWorker
    scheduler: ContinuousBatchScheduler | None
    in_flight: int = 0
    requests_total: int = 0
    tokens_generated: int = 0

    def generate_with_reason(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: list[int],
        on_token: Callable[[int], None],
        cancel_event: threading.Event | None = None,
        on_flush: Callable[[], None] | None = None,
        on_prefill: Callable[[int | None], None] | None = None,
    ) -> tuple[int, str]:
        if self.scheduler is not None:
            # Wide slots do not restore native single-slot snapshots.
            if on_prefill is not None:
                on_prefill(0)

            def _tok_and_flush(tid: int) -> None:
                on_token(tid)
                if on_flush is not None:
                    on_flush()
            return self.scheduler.generate_with_reason(
                prompt_ids, max_tokens, stop_ids, _tok_and_flush, cancel_event=cancel_event
            )
        # Single-slot ultra-low-latency MTP fast path (batched pipe read + batched socket flush!)
        return self.engine.generate_with_reason(
            prompt_ids, max_tokens, stop_ids, on_token, on_flush=on_flush, on_prefill=on_prefill
        )

    def close(self) -> None:
        if self.scheduler is not None:
            self.scheduler.close()
        self.engine.close()


class ReplicaPool:
    """Manages 1..N independent b70_engine replicas with least-in-flight request routing."""

    def __init__(self, replicas: list[ReplicaWorker]) -> None:
        if not replicas:
            raise ValueError("ReplicaPool requires at least one replica")
        self.replicas = replicas
        self.lock = threading.Lock()

    @property
    def primary(self) -> ReplicaWorker:
        return self.replicas[0]

    def acquire(self) -> ReplicaWorker:
        """Select the least-in-flight replica (tie-broken by total requests, then index)."""
        with self.lock:
            chosen = min(
                self.replicas,
                key=lambda r: (r.in_flight, r.requests_total, r.index),
            )
            chosen.in_flight += 1
            chosen.requests_total += 1
            return chosen

    def release(self, replica: ReplicaWorker, gen_tokens: int = 0) -> None:
        with self.lock:
            replica.in_flight = max(0, replica.in_flight - 1)
            replica.tokens_generated += max(0, gen_tokens)

    def health_summary(self) -> dict[str, Any]:
        # A routed request can land on any replica. Advertise shared values
        # here and retain each worker's full advertisement in replica_status.
        raw_caps = [getattr(r.engine, "capabilities", {}) for r in self.replicas]
        common_caps = {k: v for k, v in raw_caps[0].items()
                       if all(caps.get(k) == v for caps in raw_caps[1:])}
        with self.lock:
            rep_status = []
            total_in_flight = 0
            total_slots = 0
            for r, caps in zip(self.replicas, raw_caps):
                total_in_flight += r.in_flight
                total_slots += r.engine.slots
                st: dict[str, Any] = {
                    "index": r.index,
                    "cards": r.card_spec,
                    "ready": r.engine.ready,
                    "capabilities": _health_capabilities(caps),
                    "slots": r.engine.slots,
                    "in_flight": r.in_flight,
                    "requests_total": r.requests_total,
                    "tokens_generated": r.tokens_generated,
                    "continuous_batching": r.scheduler is not None,
                }
                if r.scheduler is not None:
                    st.update(r.scheduler.stats())
                rep_status.append(st)
        return {
            "capabilities": _health_capabilities(common_caps),
            "replicas": len(self.replicas),
            "total_slots": total_slots,
            "in_flight": total_in_flight,
            "continuous_batching": any(r.scheduler is not None for r in self.replicas),
            "wide_mtp": any(st.get("wide_mtp", False) for st in rep_status),
            "wide_mtp_steps": sum(st.get("wide_mtp_steps", 0) for st in rep_status),
            "wide_mtp_rows": sum(st.get("wide_mtp_rows", 0) for st in rep_status),
            "wide_mtp_tokens": sum(st.get("wide_mtp_tokens", 0) for st in rep_status),
            "replica_status": rep_status,
        }

    def close(self) -> None:
        for r in self.replicas:
            r.close()


def _spawn_replicas(
    *,
    engine_bin: str,
    on_card: str | None,
    card_groups: list[str],
    gguf: str,
    ctx: int,
    kv: str,
    mtp: int,
    slots: int,
    ple: str,
    mtp_adaptive: bool,
    mtp_tau: float | None,
    mtp_tau_cum: float | None,
    dflash: str = "",
    dflash_spec: int = 7,
    mode: str = "lossless",
    speed_topk: int | None = None,
    speed_delta: float | None = None,
    decode_wire: str | None = None,
    p2p: str | None = None,
    draft: str = "",
    vision: str = "",
    mtp_weights: str | None = None,
) -> ReplicaPool:
    def _build_one(idx: int, cspec: str) -> ReplicaWorker:
        first_card = int(cspec.split(",")[0]) if cspec.split(",")[0].isdigit() else 0
        eng = EngineWorker(
            engine_bin,
            on_card,
            first_card,
            cspec,
            gguf,
            ctx,
            kv,
            mtp=mtp,
            slots=slots,
            ple=ple,
            mtp_weights=mtp_weights,
            mtp_adaptive=mtp_adaptive,
            mtp_tau=mtp_tau,
            mtp_tau_cum=mtp_tau_cum,
            dflash=dflash,
            dflash_spec=dflash_spec,
            mode=mode,
            speed_topk=speed_topk,
            speed_delta=speed_delta,
            decode_wire=decode_wire,
            p2p=p2p,
            draft=draft,
            vision=vision,
        )
        try:
            sched = ContinuousBatchScheduler(eng) if eng.slots > 1 else None
        except Exception:
            # A worker that never returned cannot be recovered from its future.
            try:
                eng.close()
            except Exception as exc:
                print(f"[universal_server] replica cleanup failed: {exc}", file=sys.stderr, flush=True)
            raise
        return ReplicaWorker(index=idx, card_spec=cspec, engine=eng, scheduler=sched)

    if len(card_groups) == 1:
        return ReplicaPool([_build_one(0, card_groups[0])])

    replicas: list[ReplicaWorker | None] = [None] * len(card_groups)
    futs: dict[concurrent.futures.Future[ReplicaWorker], int] = {}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(card_groups)) as ex:
            for idx, group in enumerate(card_groups):
                futs[ex.submit(_build_one, idx, group)] = idx
            for fut in concurrent.futures.as_completed(futs):
                replicas[futs[fut]] = fut.result()
    except Exception:
        # The executor has joined its threads. Some successful workers may
        # have completed after as_completed() stopped at the first failure.
        for fut in futs:
            if fut.cancelled() or fut.exception() is not None:
                continue
            try:
                fut.result().close()
            except Exception as exc:
                print(f"[universal_server] replica cleanup failed: {exc}", file=sys.stderr, flush=True)
        raise
    return ReplicaPool([r for r in replicas if r is not None])


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pure-stdlib OpenAI server for b70_engine (native GGUF tokenizer)")
    ap.add_argument("--engine-bin", required=True)
    ap.add_argument("--tokhelper", default="", help="Optional legacy tokhelper path; omit or pass 'native' for built-in GGUF tokenizer")
    ap.add_argument("--on-card", default="")
    ap.add_argument("--model", required=True, help="Path to GGUF file")
    ap.add_argument("--ple", default="", help="Optional secondary shard / PLE GGUF path")
    ap.add_argument("--mtp-weights", help="Qwen4 layer 40 drafter override (GGUF, safetensors file, or shard directory; defaults to B70_MTP_WEIGHTS)")
    ap.add_argument("--model-name", default="b70-model")
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--cards", default="", help="Comma-separated card indices for Tensor Parallelism (e.g. 4,5)")
    ap.add_argument("--replicas", type=int, default=1, help="Number of independent data-parallel b70_engine replicas")
    ap.add_argument(
        "--replica-cards",
        default="",
        help="Semicolon-separated disjoint card groups per replica (e.g. '0;1;2;3;4;5' or '0,1;2,3;4,5')",
    )
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv", choices=("f16", "q8", "q8_0"), default=None, help="KV cache precision (default: f16 for lossless, q8_0 for balanced/speed)")
    ap.add_argument("--mode", "--quality", dest="mode", choices=("lossless", "balanced", "speed"), default=None,
                    help="Quality/speed mode: lossless (FP16 KV, bit-exact), balanced (Q8_0 KV, near-lossless), speed (Q8_0 KV + MoE top-k + relaxed spec)")
    ap.add_argument("--speed-topk", type=int, default=None, help="Active MoE experts in speed mode (e.g. 6)")
    ap.add_argument("--speed-delta", type=float, default=None, help="Relaxed speculative logit margin in speed mode (e.g. 0.35)")
    ap.add_argument("--decode-wire", choices=("auto", "f32", "bf16"), default=None,
                    help="TP>1 decode allreduce wire (default auto: f32 in lossless, bf16 in balanced/speed; bf16 is lossy)")
    ap.add_argument("--p2p", choices=("auto", "off"), default=None,
                    help="Direct GPU P2P on TP>1: auto (default, with host fallback) or off (host-staging AllReduce)")
    ap.add_argument("--no-p2p", dest="p2p", action="store_const", const="off",
                    help="Disable direct GPU P2P on TP>1 (alias for --p2p off)")
    ap.add_argument("--mtp", type=int, default=-1,
                    help="MTP speculative draft depth 0..7 (-1 = auto); Qwen4 wide MTP uses depths 1..3 with 2..8 slots")
    ap.add_argument("--mtp-adaptive", action="store_true", help="Enable adaptive MTP draft depth (Wave-4A)")
    ap.add_argument("--mtp-tau", type=float, default=None, help="Adaptive MTP per-step confidence threshold tau")
    ap.add_argument("--mtp-tau-cum", type=float, default=None, help="Adaptive MTP cumulative confidence threshold tau_cum")
    ap.add_argument("--slots", type=int, default=1, help="Wide-batch slot count 1..64 (>1 enables continuous wide-batching)")
    ap.add_argument("--dflash", default="", help="Native Qwen4 DFlash-2 drafter directory (qwen4exp; --slots 1..8, no --mtp > 0)")
    ap.add_argument("--dflash-spec", "--spec", dest="dflash_spec", type=int, default=7,
                    help="DFlash-2 maximum drafts per step 1..7 for --dflash (Qwen4) or --draft (Inkling-2) (default 7)")
    ap.add_argument("--draft", default="", help="Inkling-2-Mini DFlash-2 drafter GGUF (--slots 1; not with --dflash)")
    ap.add_argument("--vision", default="", help="Inkling-2-Mini vision mmproj GGUF (--slots 1)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--strict-params", action="store_true",
                    help="Reject non-greedy sampling parameters when the engine lacks sampling support")
    ap.add_argument("--port", type=int, default=8001)
    return ap


def make_http_handler(
    pool: ReplicaPool,
    tok: Any,
    tok_mode: str,
    model_name: str,
    card_groups: list[str],
    default_card: int,
    strict_params: bool = False,
) -> type[BaseHTTPRequestHandler]:
    primary_eng = pool.primary.engine

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *a):
            pass

        def _json(self, code: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
            raw = (json.dumps(obj) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                phealth = pool.health_summary()
                cards_display = ";".join(card_groups) if len(card_groups) > 1 else card_groups[0]
                self._json(200, {
                    "status": "ready" if all(r.engine.ready for r in pool.replicas) else "loading",
                    "model": model_name,
                    "arch": primary_eng.arch,
                    "mode": primary_eng.mode,
                    "kv": primary_eng.kv,
                    "max_context": primary_eng.ctx,
                    "card": default_card,
                    "cards": cards_display,
                    "tp": primary_eng.tp,
                    "p2p": getattr(primary_eng, "p2p", None) or ("auto" if _env_flag_enabled("B70_TP_P2P", True) else "off"),
                    "mtp": primary_eng.mtp,
                    "mtp_adaptive": primary_eng.mtp_adaptive,
                    "mtp_tau": primary_eng.mtp_tau,
                    "mtp_tau_cum": primary_eng.mtp_tau_cum,
                    "spec": primary_eng.spec_kind,
                    "dflash_spec": primary_eng.dflash_spec,
                    "draft": Path(primary_eng.draft).name if getattr(primary_eng, "draft", "") else None,
                    "vision": Path(primary_eng.vision).name if getattr(primary_eng, "vision", "") else None,
                    "observed_spec_kind": primary_eng.observed_spec_kind,
                    "observed_spec_depth": primary_eng.observed_spec_depth,
                    "slots": primary_eng.slots,
                    "tokenizer": tok_mode,
                    **phealth,
                })
                return
            if self.path == "/v1/models":
                self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": f"b70_engine:{primary_eng.arch}",
                    }],
                })
                return
            self._json(404, {"error": {"message": "Not found"}})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._json(404, {"error": {"message": "Unsupported endpoint"}})
                return
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            max_tokens = int(512 if req.get("max_tokens") is None else req["max_tokens"])
            stream = bool(req.get("stream", False))
            stream_opts = req.get("stream_options")
            include_usage = isinstance(stream_opts, dict) and bool(stream_opts.get("include_usage", False))
            req_id = self.headers.get("X-Request-Id")
            extra_hdrs = {"X-Request-Id": req_id} if req_id else {}

            # acquire() only accounts for routing. Template formatting and
            # helper encoding can proceed while this replica is generating.
            replica = pool.acquire()
            eng = replica.engine
            gen_n = 0
            try:
                if not getattr(eng, "supports_sampling", False):
                    unsupported = _non_greedy_params(req)
                    if unsupported:
                        names = ", ".join(unsupported)
                        if strict_params:
                            raise ChatRequestError(
                                f"This engine build does not support non-greedy sampling (sampling=0): {names}"
                            )
                        extra_hdrs["X-Arcane-Warning"] = (
                            f"non-greedy sampling parameters ignored (engine sampling=0): {names}"
                        )
                is_chat = (self.path == "/v1/chat/completions")
                inkling_chat = is_chat and eng.arch in INKLING2_ARCHS
                started_in_think = False
                native_stops: list[int] = []
                native_chat = getattr(eng, "native_text_chat", "")
                # Reject malformed stops before a native tokenizer would have
                # to wait for the shared engine pipe.
                text_stops = req.get("stop")
                if text_stops is None:
                    text_stops = []
                elif isinstance(text_stops, str):
                    text_stops = [text_stops]
                if not isinstance(text_stops, list) or any(not isinstance(s, str) or not s for s in text_stops):
                    raise ChatRequestError("stop must be a nonempty string or a list of nonempty strings")
                extra_ids = req.get("stop_token_ids", [])
                if not isinstance(extra_ids, list) or any(type(t) is not int or t < 0 for t in extra_ids):
                    raise ChatRequestError("stop_token_ids must be a list of nonnegative token IDs")
                if is_chat:
                    messages = req.get("messages", [])
                    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
                        raise ChatRequestError("messages must be a list of message objects")
                    if eng.arch == "lfm3" and not native_chat:
                        raise ChatRequestError("LFM3 chat requires an Arcane bundle with native LFM3 chat encoding")
                    if native_chat:
                        if (req.get("tools") or req.get("functions")
                                or req.get("tool_choice") not in (None, "none")
                                or req.get("function_call") not in (None, "none")):
                            raise ChatRequestError("Structured tool calling is not supported by LFM3 native chat")
                        started_in_think = _resolve_thinking(native_chat, req, model_name)
                        prompt_ids, native_stops = eng.encode_native_text_chat(messages, started_in_think)
                        stop_strs = []
                    elif eng.arch in INKLING2_ARCHS:
                        segs, stop_strs, started_in_think = _format_inkling2_segments(
                            messages, _resolve_inkling_effort(req), tools=req.get("tools"),
                        )
                    elif eng.arch == "qwen4exp":
                        effort = _resolve_reasoning_effort(req)
                        segs, stop_strs, started_in_think = format_chat_segments(
                            eng.arch, messages, model_name, enable_thinking=(effort != "off"),
                            reasoning_effort=effort, preserve_thinking=_resolve_preserve_thinking(req),
                        )
                    else:
                        enable_thinking = _resolve_thinking(eng.arch, req, model_name)
                        segs, stop_strs, started_in_think = format_chat_segments(
                            eng.arch, messages, model_name, enable_thinking=enable_thinking
                        )
                    if not native_chat:
                        prompt_ids = encode_chat_segments(tok, segs, worker=eng)
                else:
                    prompt_str = str(req.get("prompt") or "")
                    if isinstance(tok, NativeEngineTokenizer):
                        prompt_ids = tok.encode(prompt_str, parse_special=True, worker=eng)
                    else:
                        prompt_ids = tok.encode(prompt_str, parse_special=True)
                    stop_strs = ["<|im_end|>", "<|endoftext|>"] if eng.arch.startswith("qwen") else []

                # Refuse a prompt that cannot fit before committing a success/SSE response.
                # Legacy single-slot workers may lack a native ctx field; do not
                # enforce the requested launch value as an observed capacity.
                known_context = replica.scheduler is not None or getattr(eng, "has_native_ctx", False)
                if known_context and len(prompt_ids) > eng.ctx:
                    raise ChatRequestError(
                        f"Encoded prompt has {len(prompt_ids)} tokens, exceeding this replica's "
                        f"effective context of {eng.ctx} tokens."
                    )

                stop_ids = [*extra_ids, *native_stops]
                if eng.eos_id >= 0:
                    stop_ids.append(eng.eos_id)
                for ss in stop_strs:
                    if isinstance(tok, NativeEngineTokenizer):
                        enc = tok.encode(ss, parse_special=True, worker=eng)
                    else:
                        enc = tok.encode(ss, parse_special=True)
                    if len(enc) == 1 and enc[0] not in stop_ids:
                        stop_ids.append(enc[0])
                    elif len(enc) > 1:
                        text_stops.append(ss)

                marker_ids = inkling_marker_ids(tok, worker=eng) if inkling_chat else {}
                cid = f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                cached_tokens: int | None = 0

                def note_prefill(restored: int | None) -> None:
                    nonlocal cached_tokens
                    cached_tokens = restored if restored is None or restored <= len(prompt_ids) else None

                cancel_ev = threading.Event()

                def token_piece(tid: int) -> bytes:
                    marker = marker_ids.get(tid)
                    return marker.encode("utf-8") if marker is not None else tok.piece_bytes(tid)

                def generate(on_token: Callable[[int], None], emit_bytes: Callable[[bytes], None],
                             on_flush: Callable[[], None] | None = None) -> tuple[int, str]:
                    # Match decoded pieces so a stop can begin inside one token and end in a later WM reply.
                    matcher = _StopStrings(text_stops)
                    consumed = 0

                    def filter_token(tid: int) -> None:
                        nonlocal consumed
                        if matcher.matched:
                            return
                        consumed += 1
                        visible = matcher.push(token_piece(tid))
                        if visible:
                            emit_bytes(visible)
                        if matcher.matched:
                            cancel_ev.set()

                    try:
                        count, reason = replica.generate_with_reason(
                            prompt_ids, max_tokens, stop_ids, filter_token if text_stops else on_token,
                            cancel_event=cancel_ev, on_flush=on_flush, on_prefill=note_prefill,
                        )
                    except concurrent.futures.CancelledError:
                        if matcher.matched:
                            return consumed, "stop"
                        raise
                    if matcher.matched:
                        return consumed, "stop"
                    if matcher.pending:
                        emit_bytes(matcher.pending)
                    return count, reason

                def usage_for(completed: int) -> dict[str, Any]:
                    usage: dict[str, Any] = {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": completed,
                        "total_tokens": len(prompt_ids) + completed,
                    }
                    if cached_tokens is not None:
                        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
                    return usage

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    for name, value in extra_hdrs.items():
                        self.send_header(name, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    utf8_dec = Utf8StreamDecoder()
                    think_split: Any = (
                        InklingStreamSplitter() if inkling_chat else ThinkStreamSplitter(started_in_think)
                    )
                    frame_buf: list[bytes] = []
                    piece_json_tbl = getattr(tok, "piece_json_bytes", None)
                    piece_json_len = len(piece_json_tbl) if piece_json_tbl is not None else 0
                    _enc_str = json.encoder.encode_basestring
                    cid_j = _enc_str(cid)
                    model_j = _enc_str(model_name)
                    if is_chat:
                        sse_pre_c = (
                            f'data: {{"id":{cid_j},"object":"chat.completion.chunk","created":{created},'
                            f'"model":{model_j},"choices":[{{"index":0,"delta":{{"content":'
                        ).encode("utf-8")
                        sse_pre_rc = (
                            f'data: {{"id":{cid_j},"object":"chat.completion.chunk","created":{created},'
                            f'"model":{model_j},"choices":[{{"index":0,"delta":{{"reasoning_content":'
                        ).encode("utf-8")
                        sse_suf = b'},"finish_reason":null}]}\n\n'
                    else:
                        sse_pre_c = (
                            f'data: {{"id":{cid_j},"object":"text_completion","created":{created},'
                            f'"model":{model_j},"choices":[{{"index":0,"text":'
                        ).encode("utf-8")
                        sse_pre_rc = sse_pre_c
                        sse_suf = b',"finish_reason":null}]}\n\n'

                    def _flush_frames() -> None:
                        if frame_buf:
                            self.wfile.write(b"".join(frame_buf))
                            self.wfile.flush()
                            frame_buf.clear()

                    def _emit(rc: str, txt: str) -> None:
                        if rc and txt and is_chat:
                            frame_buf.append(
                                sse_pre_rc
                                + _enc_str(rc).encode("utf-8")
                                + b',"content":'
                                + _enc_str(txt).encode("utf-8")
                                + sse_suf
                            )
                        elif txt:
                            frame_buf.append(sse_pre_c + _enc_str(txt).encode("utf-8") + sse_suf)
                        elif rc:
                            frame_buf.append(sse_pre_rc + _enc_str(rc).encode("utf-8") + sse_suf)

                    def emit_bytes(raw: bytes) -> None:
                        piece = utf8_dec.push(raw)
                        if piece:
                            _emit(*think_split.push(piece))

                    def on_tok(tid: int) -> None:
                        if inkling_chat:
                            mk = marker_ids.get(tid)
                            piece = utf8_dec.flush() + mk if mk is not None else utf8_dec.push(tok.piece_bytes(tid))
                            if piece:
                                rc, txt = think_split.push(piece)
                                _emit(rc, txt)
                            return
                        if (
                            think_split.can_emit_plain_piece()
                            and utf8_dec.is_clean()
                            and piece_json_tbl is not None
                            and 0 <= tid < piece_json_len
                        ):
                            jb = piece_json_tbl[tid]
                            if jb is not None:
                                frame_buf.append(sse_pre_c + jb + sse_suf)
                                return
                        emit_bytes(tok.piece_bytes(tid))

                    try:
                        gen_n, finish_reason = generate(on_tok, emit_bytes, _flush_frames)
                        tail = utf8_dec.flush()
                        if tail:
                            rc, txt = think_split.push(tail)
                            _emit(rc, txt)
                        rc, txt = think_split.flush()
                        _emit(rc, txt)
                        _flush_frames()
                        usage_obj = usage_for(gen_n)
                        if is_chat:
                            end_ev: dict[str, Any] = {
                                "id": cid, "object": "chat.completion.chunk", "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            }
                        else:
                            end_ev = {
                                "id": cid, "object": "text_completion", "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                            }
                        if include_usage:
                            end_ev["usage"] = usage_obj
                        self.wfile.write(f"data: {json.dumps(end_ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        cancel_ev.set()
                else:
                    out_bytes = bytearray()

                    def collect(tid: int) -> None:
                        out_bytes.extend(token_piece(tid))

                    gen_n, finish_reason = generate(collect, out_bytes.extend)
                    full_text = out_bytes.decode("utf-8", errors="replace")
                    usage_obj = usage_for(gen_n)
                    if is_chat:
                        msg: dict[str, Any] = {"role": "assistant", "content": full_text}
                        if inkling_chat:
                            reasoning, content = split_inkling_output(full_text)
                            msg["content"] = content
                            if reasoning:
                                msg["reasoning_content"] = reasoning
                        elif started_in_think:
                            idx = full_text.find("</think>")
                            if idx != -1:
                                msg["reasoning_content"] = full_text[:idx]
                                msg["content"] = full_text[idx + len("</think>"):].lstrip("\n")
                            else:
                                msg["reasoning_content"] = full_text
                                msg["content"] = ""
                        self._json(200, {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "message": msg,
                                "finish_reason": finish_reason,
                            }],
                            "usage": usage_obj,
                        }, extra_headers=extra_hdrs)
                    else:
                        self._json(200, {
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "text": full_text,
                                "finish_reason": finish_reason,
                            }],
                            "usage": usage_obj,
                        }, extra_headers=extra_hdrs)
            except ChatRequestError as exc:
                try:
                    self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception:
                    pass
            except Exception as exc:
                try:
                    self._json(500, {"error": {"message": str(exc)}})
                except Exception:
                    pass
            finally:
                pool.release(replica, gen_tokens=gen_n)

    return Handler


def _register_close(stack: ExitStack, label: str, close: Callable[[], None]) -> None:
    def cleanup(_exc_type, error, _traceback) -> None:
        try:
            close()
        except Exception as exc:
            if error is None:
                raise
            print(f"[universal_server] {label} cleanup failed: {exc}", file=sys.stderr, flush=True)

    stack.push(cleanup)


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.mtp < -1 or args.mtp > 7:
        ap.error(f"--mtp must be -1 (auto) or 0..7 (got {args.mtp})")
    if args.slots < 1 or args.slots > 64:
        ap.error(f"--slots must be 1..64 (got {args.slots})")
    try:
        validate_dflash_args(args.dflash, args.dflash_spec, args.mtp, args.slots, args.mtp_weights)
        validate_inkling_args(args.draft, args.vision, args.dflash, args.dflash_spec, args.mtp, args.slots)
        validate_vision_arg(args.vision)
    except ValueError as exc:
        ap.error(str(exc))

    card_groups = parse_replica_card_groups(
        card=args.card,
        cards=args.cards,
        replicas=args.replicas,
        replica_cards=args.replica_cards,
    )

    eff_mode = args.mode
    eff_kv = args.kv
    if eff_kv == "q8_0":
        eff_kv = "q8"
    if eff_mode is None:
        eff_mode = "balanced" if eff_kv == "q8" else "lossless"
    if eff_kv is None:
        eff_kv = "f16" if eff_mode == "lossless" else "q8"
    try:
        validate_decode_wire(args.decode_wire, eff_mode)
        validate_p2p_mode(args.p2p)
    except ValueError as exc:
        ap.error(str(exc))

    pool = _spawn_replicas(
        engine_bin=args.engine_bin,
        on_card=args.on_card or None,
        card_groups=card_groups,
        gguf=args.model,
        ctx=args.ctx,
        kv=eff_kv,
        mtp=args.mtp,
        slots=args.slots,
        ple=args.ple,
        mtp_weights=args.mtp_weights,
        mtp_adaptive=args.mtp_adaptive,
        mtp_tau=args.mtp_tau,
        mtp_tau_cum=args.mtp_tau_cum,
        dflash=args.dflash,
        dflash_spec=args.dflash_spec,
        mode=eff_mode,
        speed_topk=args.speed_topk,
        speed_delta=args.speed_delta,
        decode_wire=args.decode_wire,
        p2p=args.p2p,
        draft=args.draft,
        vision=args.vision,
    )

    with ExitStack() as resources:
        _register_close(resources, "replica pool", pool.close)
        eng = pool.primary.engine
        try:
            validate_draft_arch(args.draft, eng.arch)
        except ValueError as exc:
            print(f"[universal_server] error: {exc}", file=sys.stderr, flush=True)
            return 2
        tok_mode = "native"
        tok: Any = None
        want_legacy = bool(args.tokhelper and args.tokhelper.lower() != "native" and Path(args.tokhelper).is_file())
        if eng.has_native_tok and (not want_legacy or eng.arch == "qwen4exp" or eng.native_text_chat):
            tok = NativeEngineTokenizer(eng)
        elif want_legacy:
            try:
                tok = TokHelper(args.tokhelper, args.model)
                tok_mode = "tokhelper"
            except Exception as exc:
                if eng.has_native_tok:
                    print(f"[universal_server] tokhelper failed ({exc}); using native b70_engine GGUF tokenizer", file=sys.stderr, flush=True)
                    tok = NativeEngineTokenizer(eng)
                else:
                    raise
        elif eng.has_native_tok:
            tok = NativeEngineTokenizer(eng)
        else:
            raise RuntimeError("Neither native b70_engine tokenizer nor --tokhelper is available")

        _register_close(resources, "tokenizer", tok.close)
        handler_cls = make_http_handler(
            pool=pool,
            tok=tok,
            tok_mode=tok_mode,
            model_name=args.model_name,
            card_groups=card_groups,
            default_card=args.card,
            strict_params=args.strict_params,
        )
        srv = ThreadingHTTPServer((args.host, args.port), handler_cls)
        _register_close(resources, "HTTP listener", srv.server_close)
        srv.daemon_threads = True

        def _sig(*_a):
            threading.Thread(target=srv.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)
        cb_lbl = "continuous-wide" if any(r.scheduler is not None for r in pool.replicas) else "single-slot"
        mtp_lbl = f"{eng.mtp}{'+adaptive' if eng.mtp_adaptive else ''}"
        if eng.spec_kind == "dflash2":
            mtp_lbl = f"dflash2(k={eng.dflash_spec})"
        print(
            f"[universal_server] Ready: {args.model_name} "
            f"({eng.arch}, mode={eng.mode}, kv={eng.kv}, wire={eng.wire}, mtp={mtp_lbl}, slots={eng.slots} [{cb_lbl}], "
            f"replicas={len(pool.replicas)} [{';'.join(card_groups)}], tok={tok_mode}) "
            f"on http://{args.host}:{args.port}",
            file=sys.stderr,
            flush=True,
        )
        srv.serve_forever(poll_interval=0.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
