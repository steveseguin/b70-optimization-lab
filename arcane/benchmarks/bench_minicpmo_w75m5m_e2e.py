#!/usr/bin/env python3
"""Wave DH (W75M5M-E2E): Turnkey MiniCPM-o 5.5 Wave 3-7 + #795/#796/#797 Qualification Harness.

Reuses existing Arcane benchmark and serving primitives without duplicating wire parsers,
fixtures, SHM ring framing, or WebSocket adapters:
  - arcane/benchmarks/vision_fixtures.py (ocr_ui, photo_synthetic, screen_share_video)
  - arcane/benchmarks/bench_vision.py (EnginePipeClient, score_ocr, _InMemoryShmRing)
  - arcane/serve/vision_shm_ring.py (VisionShmRing, SR/IS/SR_CLOSE helpers)
  - arcane/serve/omni_vision_policy.py (OmniVideoStreamSession, ExactTemporalSliceCache,
    AudioPriorityGate, validate_no_scope_conflation)
  - arcane/serve/universal_server.py (MiniCpmOEngineVideoAdapter, ReplicaPool, HTTP & /v1/realtime)
  - arcane/serve/realtime_bridge.py & ws_stdlib.py (real WebSocket /v1/realtime client/server)

Suites:
  - Suite A (#797 complete live protocol gate):
      Legacy pipe I + SHM SR/IS forward 9->1 collision rejection, reverse 1->9 collision
      rejection, distinct cap keys (cap=1/4/9 -> exact 66/246/578 rows on 1080p), and
      multi-turn KV continuation per cap.
  - Suite B (#795 comparable per-cap I / IS / HTTP + content score gate):
      1920x1080 ocr_ui & photo_synthetic at cap=1, 4, 9 across pipe-I, pipe-IS (SHM),
      and HTTP /v1/chat/completions; records BOTH strict exact-string AND ws+CI OCR scores
      plus strictly separated #790/#795 timing cohorts (vit_only_fps, raw_frame_e2e_fed_fps,
      ttft_ms, committed_turn_done_fps — never mixed).
  - Suite C (Wave 7 W75M5M 8-frame 1080p screen_share_video 3-policy matrix):
      full (cap=9 default), exact_slice_cache (opt-in lossless bit-exact slice reuse with
      hit/miss counts + memcmp parity), and adaptive_overview (opt-in, explicitly labeled)
      as 3 strictly non-mixed cohorts with full per-frame records.
  - Suite D (#796 / Wave 7 live /v1/realtime WebSocket MiniCpmOEngineVideoAdapter gate):
      Real WebSocket /v1/realtime connection verifying ordered timestamped frames & real
      adapter registration/prefill (zero placeholder embeddings), drop-stale-frame
      backpressure, audio/TTS priority yield, session_reset_epoch isolation, and same-worker
      LRU eviction recovery.

Usage:
  python3 -B arcane/benchmarks/bench_minicpmo_w75m5m_e2e.py --self-test
  python3 -B arcane/benchmarks/bench_minicpmo_w75m5m_e2e.py --mode live \\
      --engine arcane/build/arcane --model /path/to/MiniCPM-o-5_5-Q4_K_M.gguf \\
      --vision /path/to/MiniCPM-o-5_5-vision-F16.gguf --cards 0 \\
      --server-url http://127.0.0.1:8000 --out-json results/w75m5m.json --out-md results/w75m5m.md
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict, deque
import datetime as dt
import hashlib
import http.client
import http.server
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
from typing import Any
from urllib.parse import urlsplit
import wave

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = REPO_ROOT / "arcane" / "serve"
BENCH_DIR = REPO_ROOT / "arcane" / "benchmarks"
for _p in (str(REPO_ROOT), str(SERVE_DIR), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arcane.benchmarks import bench_vision as bv  # noqa: E402
from arcane.benchmarks import vision_fixtures as vf  # noqa: E402
from arcane.serve import omni_vision_policy as ovp  # noqa: E402
from arcane.serve import realtime_bridge as rt  # noqa: E402
from arcane.serve import universal_server as us  # noqa: E402
from arcane.serve import vision_shm_ring as vshm  # noqa: E402
from arcane.serve import ws_stdlib as ws  # noqa: E402

SCHEMA_VERSION = "arcane-minicpmo-w75m5m-e2e/v1"
EXPECTED_1080P_CAP_ROWS: dict[int, int] = {1: 66, 4: 246, 9: 578}
EXPECTED_1080P_CAP_CHUNKS: dict[int, list[int]] = {
    1: [66],
    4: [66, 60, 60, 60],
    9: [66, 64, 64, 64, 64, 64, 64, 64, 64],
}
VALID_COHORT_SCOPES: frozenset[str] = frozenset({
    "fresh_full_detail",
    "cached",
    "reduced_slice",
    "adaptive",
    "overview",
})

_MCO_ID_IM_START = 151644
_MCO_ID_IM_END = 151645
_MCO_ID_IMAGE = 151655
_MCO_ID_IM_ID_START = 151656
_MCO_ID_IM_ID_END = 151657
_MCO_ID_SLICE_START = 151658
_MCO_ID_SLICE_END = 151659

# ---------------------------------------------------------------------------
# Hygiene: Strict JSON & Path Sanitization (zero user/mount/tmp leaks)
# ---------------------------------------------------------------------------

_PATH_LEAK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+\\[^\s\"']*"), "<sanitized_path>"),
    (re.compile(r"[A-Za-z]:/Users/[^/\s\"']+/[^\s\"']*"), "<sanitized_path>"),
    (re.compile(r"/mnt/[a-z]/Users/[^/\s\"']+/[^\s\"']*"), "<sanitized_path>"),
    (re.compile(r"/home/[^/\s\"']+/[^\s\"']*"), "<sanitized_path>"),
    (re.compile(r"/Users/[^/\s\"']+/[^\s\"']*"), "<sanitized_path>"),
    (re.compile(r"/tmp/[^\s\"']+"), "<temp_path>"),
    (re.compile(r"(?i)AppData\\[^\s\"']*"), "<appdata_path>"),
)


def sanitize_text(text: str) -> str:
    """Scrub absolute user/home/mount/temp paths from any emitted string."""
    out = text
    for pat, repl in _PATH_LEAK_PATTERNS:
        out = pat.sub(repl, out)
    return out


def sanitize_obj(obj: Any) -> Any:
    """Recursively sanitize strings and verify finite numbers (no NaN/Inf)."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, bool) or obj is None or isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in qualification output: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {sanitize_text(str(k)): sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_obj(v) for v in obj]
    return sanitize_text(str(obj))


def dumps_strict_json(data: Any) -> str:
    """Serialize sanitized object as strict RFC 8259 JSON (allow_nan=False)."""
    cleaned = sanitize_obj(data)
    return json.dumps(cleaned, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _is_exact_797_collision_error(
    err_text: str,
    *,
    cached_cap: int,
    requested_cap: int,
) -> bool:
    """Require exact native #797 image-id-collision error (reject arbitrary RuntimeErrors)."""
    low = (err_text or "").lower()
    if "image-id-collision" not in low:
        return False
    # Native qwen35_graph.hpp:3973-3975 includes "(cached <C> vs requested <R>)".
    if "max_slice_nums" in low:
        if f"cached {cached_cap}" not in low or f"requested {requested_cap}" not in low:
            return False
    return True


def _fps_from_ms(ms: float) -> float:
    if not math.isfinite(ms) or ms <= 0.0:
        raise ValueError(f"Positive finite duration required for FPS, got {ms!r}")
    return round(1000.0 / ms, 4)


def _opt_fps_from_ms(ms: float | None) -> float | None:
    if ms is None:
        return None
    return _fps_from_ms(ms)


def _finite_pos_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


_MAX_ENGINE_PICTURE_KEY = (1 << 30) - 2  # locked b70_engine.cpp int key contract [0, 2^30-2]


def _derive_cap_key(frame_sha256: str, cap: int, salt: int = 0) -> int:
    """Deterministic positive 30-bit key in [1, 2^30-2] uniquely scoped to (frame, cap, salt)."""
    digest = hashlib.sha256(f"{frame_sha256}:cap={cap}:salt={salt}".encode("ascii")).digest()
    val = int.from_bytes(digest[:8], "little") % _MAX_ENGINE_PICTURE_KEY
    return 1 + val


# ---------------------------------------------------------------------------
# Dual OCR Scorer (#795): Strict Exact-String AND Whitespace+Case-Insensitive
# ---------------------------------------------------------------------------


def _norm_ws_ci(text: str) -> str:
    return " ".join(text.lower().split())


def score_ocr_dual(
    prediction: str,
    expected_tokens: list[str],
    reference_text: str | None = None,
) -> dict[str, Any]:
    """Compute BOTH strict exact-string AND ws+CI OCR recall alongside bench_vision.score_ocr."""
    base = bv.score_ocr(prediction, expected_tokens, reference_text=reference_text)
    strict_matched: list[str] = []
    strict_missing: list[str] = []
    ws_ci_matched: list[str] = []
    ws_ci_missing: list[str] = []
    pred_ci = _norm_ws_ci(prediction)
    for tok in expected_tokens:
        if tok in prediction:
            strict_matched.append(tok)
        else:
            strict_missing.append(tok)
        if _norm_ws_ci(tok) in pred_ci:
            ws_ci_matched.append(tok)
        else:
            ws_ci_missing.append(tok)
    n_tok = len(expected_tokens)
    strict_recall = (len(strict_matched) / n_tok) if n_tok else 1.0
    ws_ci_recall = (len(ws_ci_matched) / n_tok) if n_tok else 1.0
    return {
        "strict_exact_recall": round(strict_recall, 4),
        "strict_exact_match": len(strict_missing) == 0,
        "strict_matched_count": len(strict_matched),
        "strict_missing_tokens": strict_missing,
        "ws_ci_recall": round(ws_ci_recall, 4),
        "ws_ci_exact_match": len(ws_ci_missing) == 0,
        "ws_ci_matched_count": len(ws_ci_matched),
        "ws_ci_missing_tokens": ws_ci_missing,
        "expected_token_count": n_tok,
        "bench_vision_ocr_recall": base["ocr_recall"],
        "bench_vision_cer": base["cer"],
    }


# ---------------------------------------------------------------------------
# #790 / #795 Cohort Separation Guard
# ---------------------------------------------------------------------------


def verify_cohort_separation(cohorts: list[dict[str, Any]]) -> dict[str, Any]:
    """Fail closed if any cohort mixes transports, caps, policies, or #790 scopes."""
    seen_ids: set[str] = set()
    scopes_by_cohort: dict[str, str] = {}
    for cohort in cohorts:
        cid = cohort.get("cohort_id")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("Cohort missing non-empty cohort_id")
        if cid in seen_ids:
            raise ValueError(f"Duplicate cohort_id {cid!r}")
        seen_ids.add(cid)
        scope = cohort.get("scope")
        if scope not in VALID_COHORT_SCOPES:
            raise ValueError(f"Cohort {cid!r} has invalid scope {scope!r}")
        records = cohort.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError(f"Cohort {cid!r} has no raw records")
        ref_transport = cohort.get("transport")
        ref_cap = cohort.get("cap")
        ref_policy = cohort.get("policy")
        for idx, rec in enumerate(records):
            if rec.get("scope") != scope:
                raise ValueError(
                    f"Scope conflation in cohort {cid!r} record[{idx}]: "
                    f"expected {scope!r}, got {rec.get('scope')!r}"
                )
            if ref_transport is not None and rec.get("transport") != ref_transport:
                raise ValueError(
                    f"Transport conflation in cohort {cid!r} record[{idx}]: "
                    f"expected {ref_transport!r}, got {rec.get('transport')!r}"
                )
            if ref_cap is not None and rec.get("cap") != ref_cap:
                raise ValueError(
                    f"Cap conflation in cohort {cid!r} record[{idx}]: "
                    f"expected {ref_cap!r}, got {rec.get('cap')!r}"
                )
            if ref_policy is not None and rec.get("policy") != ref_policy:
                raise ValueError(
                    f"Policy conflation in cohort {cid!r} record[{idx}]: "
                    f"expected {ref_policy!r}, got {rec.get('policy')!r}"
                )
        scopes_by_cohort[cid] = scope
    return {
        "ok": True,
        "cohort_count": len(seen_ids),
        "scopes_by_cohort": scopes_by_cohort,
    }


# ---------------------------------------------------------------------------
# Offline Protocol-Faithful MiniCPM-o 5.5 Stub (for --self-test & unit tests)
# ---------------------------------------------------------------------------


class _OfflineMiniCpmOTokenizer:
    """Deterministic word/ASCII tokenizer with MiniCPM-o 5.5 special token IDs."""

    def __init__(self) -> None:
        self._special = {
            "<|im_start|>": _MCO_ID_IM_START,
            "<|im_end|>": _MCO_ID_IM_END,
            "<image>": _MCO_ID_IMAGE,
            "<image_id>": _MCO_ID_IM_ID_START,
            "</image_id>": _MCO_ID_IM_ID_END,
            "<slice>": _MCO_ID_SLICE_START,
            "</slice>": _MCO_ID_SLICE_END,
            "<think>": 151667,
            "</think>": 151668,
        }
        self._rev_special = {v: k for k, v in self._special.items()}
        self._vocab: dict[str, int] = {}
        self._rev: dict[int, str] = {}
        self._next_id = 100

    def _intern(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = self._next_id
            self._next_id += 1
            self._vocab[piece] = tid
            self._rev[tid] = piece
        return tid

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if parse_special and text in self._special:
            return [self._special[text]]
        ids: list[int] = []
        pos = 0
        while pos < len(text):
            matched = False
            if parse_special:
                for tok, tid in self._special.items():
                    if text.startswith(tok, pos):
                        ids.append(tid)
                        pos += len(tok)
                        matched = True
                        break
            if matched:
                continue
            nxt = pos + 1
            while nxt < len(text) and not text[nxt].isspace() and text[nxt] != "<":
                nxt += 1
            if nxt < len(text) and text[nxt].isspace():
                nxt += 1
            ids.append(self._intern(text[pos:nxt]))
            pos = nxt
        return ids or [self._intern(" ")]

    def decode(self, ids: list[int]) -> str:
        out: list[str] = []
        for tid in ids:
            if tid in self._rev_special:
                continue
            out.append(self._rev.get(tid, f"t{tid}"))
        return "".join(out)

    def decode_piece(self, tid: int) -> str:
        if tid in self._rev_special:
            return ""
        return self._rev.get(tid, "")

    def piece_bytes(self, tid: int) -> bytes:
        return self.decode_piece(tid).encode("utf-8")

    def token_id(self, piece: str) -> int | None:
        return self._special.get(piece, self._vocab.get(piece))


class _OfflineMiniCpmOPipeTransport:
    """Protocol-faithful in-memory MiniCPM-o 5.5 `--serve` worker stub.

    Implements:
      - `@@CAP vision=1 vision_chunks=1 vision_framing=minicpmo5 max_slice_nums=1 shm_ring=1 ...`
      - Exact #797 host-row cache collision detection (both forward 9->1 and reverse 1->9)
        returning `@@ERR image-id-collision` on both `I` and `IS`!
      - Exact 1080p MiniCPM-o 5.5 chunk layouts:
          cap=1 -> 66 ([66])
          cap=4 -> 246 ([66, 60, 60, 60])
          cap=9 -> 578 ([66, 64, 64, 64, 64, 64, 64, 64, 64])
      - Real `VisionShmRing` consumer attach (`SR`/`IS`/`SR_CLOSE`) when `use_real_shm=True`
        or in-memory ring map when `ring_registry` is supplied.
      - Multi-turn KV retention across `F`/`G` until `R`.
    """

    def __init__(
        self,
        *,
        tok: _OfflineMiniCpmOTokenizer | None = None,
        ring_registry: dict[str, Any] | None = None,
        token_hint_by_cap: dict[int, str] | None = None,
        shm_max_bytes: int = 16 * 1024 * 1024,
        enable_exact_slice_cache: bool = False,
    ) -> None:
        self.tok = tok or _OfflineMiniCpmOTokenizer()
        self.ring_registry = ring_registry
        self.token_hint_by_cap = dict(token_hint_by_cap or {})
        self.shm_max_bytes = shm_max_bytes
        self.enable_exact_slice_cache = bool(enable_exact_slice_cache)
        self.stderr_lines: list[str] = []
        sc_cap = " exact_slice_cache=1" if self.enable_exact_slice_cache else ""
        self._out_q: deque[bytes] = deque([
            (
                f"@@CAP vision=1 vision_chunks=1 vision_framing=minicpmo5 "
                f"max_slice_nums=1 shm_ring=1 shm_ring_slots=4 "
                f"shm_ring_max_bytes={shm_max_bytes}{sc_cap} g2=1\n"
            ).encode("ascii"),
            f"@@READY arch=qwen35moe ctx=8192 eos={_MCO_ID_IM_END} tok=1 vision_framing=minicpmo5\n".encode("ascii"),
        ])
        self._cache: dict[int, dict[str, Any]] = {}
        self._slice_hash_cache: set[tuple[int, int, int, str]] = set()
        self._first_id = 300000
        self._kv_tokens: list[int] = []
        self._last_pic_cap: int = 9
        self._attached_shm_name: str | None = None
        self._attached_ring: Any = None
        self.commands: list[str] = []
        self.turn_count = 0

    def stderr_text(self) -> str:
        return "\n".join(self.stderr_lines)

    def _chunks_for(self, width: int, height: int, cap: int) -> list[int]:
        if width == 1920 and height == 1080 and cap in EXPECTED_1080P_CAP_CHUNKS:
            return list(EXPECTED_1080P_CAP_CHUNKS[cap])
        if cap == 1:
            return [66]
        n_slices = min(cap, max(1, (width * height) // (448 * 448)))
        return [66] + [64] * n_slices

    def _register_pic(
        self,
        key: int,
        width: int,
        height: int,
        cap: int,
        transport_tag: str,
        *,
        slice_cache: bool = False,
        rgb_bytes: bytes | None = None,
    ) -> bytes:
        existing = self._cache.get(key)
        if existing is not None:
            if existing["cap"] != cap:
                # Exact #797 fail-closed collision refusal matching qwen35_graph.hpp:3973-3975!
                return (
                    f"@@ERR image-id-collision: key {key} holds another max_slice_nums "
                    f"(cached {existing['cap']} vs requested {cap})\n"
                ).encode("ascii")
            chunks_str = ",".join(str(c) for c in existing["chunks"])
            sc_tail = ""
            if self.enable_exact_slice_cache and slice_cache:
                n_sl = len(existing["chunks"])
                sc_tail = f" slice_hits={n_sl} slice_misses=0 slice_total={n_sl} slice_cache_ms=0.0500"
            return (
                f"@@IMG {key} {existing['rows']} {existing['first_id']} "
                f"0.000100 cached chunks={chunks_str}{sc_tail}\n"
            ).encode("ascii")

        chunks = self._chunks_for(width, height, cap)
        rows = sum(chunks)
        first_id = self._first_id
        self._first_id += rows
        # Physically consistent sub-millisecond encode duration for zero-sleep in-memory stub
        enc_s = {1: 0.000004, 4: 0.000008, 9: 0.000012}.get(cap, 0.000005)
        if transport_tag == "IS":
            enc_s *= 0.95
        sc_tail = ""
        if self.enable_exact_slice_cache and slice_cache and rgb_bytes is not None:
            slices = ovp.slice_rgb_frame(width, height, rgb_bytes, max_slice_nums=cap)
            s_hits = 0
            s_misses = 0
            for sl in slices:
                skey = (sl.slice_index, sl.width, sl.height, sl.pixel_sha256)
                if skey in self._slice_hash_cache:
                    s_hits += 1
                else:
                    self._slice_hash_cache.add(skey)
                    s_misses += 1
            s_total = len(slices)
            sc_ms = round(0.02 * s_total, 4)
            sc_tail = f" slice_hits={s_hits} slice_misses={s_misses} slice_total={s_total} slice_cache_ms={sc_ms:.4f}"
        self._cache[key] = {
            "key": key,
            "cap": cap,
            "rows": rows,
            "first_id": first_id,
            "chunks": chunks,
            "width": width,
            "height": height,
        }
        chunks_str = ",".join(str(c) for c in chunks)
        return (
            f"@@IMG {key} {rows} {first_id} {enc_s:.6f} chunks={chunks_str}{sc_tail}\n"
        ).encode("ascii")

    def write(self, data: bytes) -> None:
        for raw in data.decode("utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            self.commands.append(line)
            parts = line.split()
            op = parts[0]
            if op == "Q":
                self._close_attached()
                self._out_q.append(b"@@BYE\n")
            elif op == "R":
                self._kv_tokens.clear()
                self.turn_count = 0
                self._out_q.append(b"@@OK\n")
            elif op == "SR":
                if len(parts) != 4:
                    self._out_q.append(b"@@ERR bad-sr\n")
                    continue
                name, slots, slot_bytes = parts[1], int(parts[2]), int(parts[3])
                if slot_bytes > self.shm_max_bytes:
                    self._out_q.append(b"@@ERR shm-too-large\n")
                    continue
                self._close_attached()
                self._attached_shm_name = name
                if self.ring_registry is not None and name in self.ring_registry:
                    self._attached_ring = self.ring_registry[name]
                else:
                    self._attached_ring = vshm.VisionShmRing.attach(name)
                self._out_q.append(f"@@SHM_OK {name} {slots} {slot_bytes}\n".encode("ascii"))
            elif op == "SR_CLOSE":
                self._close_attached()
            elif op == "I":
                key = int(parts[1])
                if key < 0 or key > _MAX_ENGINE_PICTURE_KEY:
                    self._out_q.append(b"@@ERR bad_request I: key out of range [0, 2^30-2]\n")
                    continue
                w, h = int(parts[2]), int(parts[3])
                rgb_path = Path(parts[4]) if len(parts) > 4 else None
                cap = 9
                want_sc = False
                for tok_p in parts[5:]:
                    if tok_p.startswith("max_slices="):
                        cap = int(tok_p.split("=", 1)[1])
                    elif tok_p == "slice_cache=1":
                        want_sc = True
                raw_rgb = rgb_path.read_bytes() if (want_sc and self.enable_exact_slice_cache and rgb_path and rgb_path.is_file()) else None
                if want_sc and self.enable_exact_slice_cache:
                    self._out_q.append(self._register_pic(key, w, h, cap, "I", slice_cache=True, rgb_bytes=raw_rgb))
                else:
                    self._out_q.append(self._register_pic(key, w, h, cap, "I"))
            elif op == "IS":
                if self._attached_ring is None:
                    self._out_q.append(b"@@ERR shm-not-attached\n")
                    continue
                key = int(parts[1])
                if key < 0 or key > _MAX_ENGINE_PICTURE_KEY:
                    self._out_q.append(b"@@ERR bad_request IS: key out of range [0, 2^30-2]\n")
                    continue
                slot_idx = int(parts[2])
                seq = int(parts[3])
                w, h = int(parts[4]), int(parts[5])
                byte_len = int(parts[6])
                cap = 9
                want_sc = False
                for tok_p in parts[7:]:
                    if tok_p.startswith("max_slices="):
                        cap = int(tok_p.split("=", 1)[1])
                    elif tok_p == "slice_cache=1":
                        want_sc = True
                raw_rgb = None
                if hasattr(self._attached_ring, "consume_slot"):
                    meta, payload = self._attached_ring.consume_slot(slot_idx, seq)
                    if len(payload) != byte_len or meta.width != w or meta.height != h:
                        self._out_q.append(b"@@ERR shm-meta-mismatch\n")
                        continue
                    raw_rgb = bytes(payload)
                    self._attached_ring.ack_slot(slot_idx, seq)
                if want_sc and self.enable_exact_slice_cache:
                    self._out_q.append(self._register_pic(key, w, h, cap, "IS", slice_cache=True, rgb_bytes=raw_rgb))
                else:
                    self._out_q.append(self._register_pic(key, w, h, cap, "IS"))
            elif op in ("E", "E0"):
                txt = bytes.fromhex(parts[1]).decode("utf-8") if len(parts) > 1 else ""
                ids = self.tok.encode(txt, parse_special=(op == "E"))
                self._out_q.append(("@@IDS " + " ".join(str(x) for x in ids) + "\n").encode("ascii"))
            elif op == "D":
                ids = [int(x) for x in parts[1:]]
                txt = self.tok.decode(ids)
                self._out_q.append(f"@@HEX {txt.encode('utf-8').hex()}\n".encode("ascii"))
            elif op == "F":
                pids = [int(x) for x in parts[1:]]
                for tid in pids:
                    if tid >= 300000:
                        for entry in self._cache.values():
                            if entry["first_id"] <= tid < entry["first_id"] + entry["rows"]:
                                self._last_pic_cap = entry["cap"]
                                break
                self._kv_tokens.extend(pids)
                self.turn_count += 1
                self._out_q.append(f"@@FED {len(pids)} 0 0.005\n".encode("ascii"))
            elif op in ("G", "G2"):
                hint = self.token_hint_by_cap.get(
                    self._last_pic_cap,
                    f"cap={self._last_pic_cap} turn={self.turn_count} kv={len(self._kv_tokens)} ok",
                )
                reply_text = f"{hint} [turn={self.turn_count} kv={len(self._kv_tokens)}]"
                out_ids = self.tok.encode(reply_text, parse_special=False)
                for tid in out_ids:
                    self._out_q.append(f"@@TOK {tid}\n".encode("ascii"))
                self._out_q.append(f"@@DONE {len(out_ids)} 0.008\n".encode("ascii"))
            else:
                self._out_q.append(f"@@ERR unknown-op:{op}\n".encode("ascii"))

    def _close_attached(self) -> None:
        ring = self._attached_ring
        self._attached_ring = None
        self._attached_shm_name = None
        if ring is not None and self.ring_registry is None:
            try:
                ring.close()
            except Exception:
                pass

    def close(self) -> None:
        self._close_attached()

    def readline_bytes(self, timeout_s: float | None = None) -> bytes:
        _ = timeout_s
        if not self._out_q:
            return b""
        return self._out_q.popleft()


# ---------------------------------------------------------------------------
# Minimal Offline HTTP + Realtime Server Wrapper (for --self-test)
# ---------------------------------------------------------------------------


class _MockVoiceStub:
    """Minimal pure-stdlib loopback voice server (STT WS + PCM TTS HTTP) for /v1/realtime."""

    def __init__(self) -> None:
        class _H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                path_only = self.path.split("?", 1)[0]
                if path_only == "/v1/audio/transcriptions/stream":
                    conn = ws.ws_upgrade(self, protocols=())
                    if conn is None:
                        return
                    try:
                        with conn:
                            conn.send(json.dumps({
                                "type": "ready",
                                "sample_rate": 24000,
                                "encoding": "pcm_s16le",
                                "vad": "silero",
                            }))
                            while not conn.closing:
                                try:
                                    msg = conn.recv(5.0)
                                except TimeoutError:
                                    continue
                                except ws.WsClosed:
                                    break
                                if isinstance(msg, str):
                                    ctl = json.loads(msg)
                                    if ctl.get("type") == "reset":
                                        conn.send(json.dumps({"type": "reset_ack", "seq": ctl.get("seq", 0)}))
                    finally:
                        conn.close(timeout=0.5)
                    return
                if path_only == "/health":
                    body = json.dumps({"ok": True, "stt": True, "tts": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                if n > 0:
                    self.rfile.read(n)
                pcm = b"\x02\x00" * 240
                self.send_response(200)
                self.send_header("Content-Type", "audio/pcm; rate=24000")
                self.send_header("X-Arcane-Audio-Sample-Rate", "24000")
                self.send_header("X-Arcane-Audio-Channels", "1")
                self.send_header("X-Arcane-Audio-Sample-Format", "s16le")
                self.send_header("Content-Length", str(len(pcm)))
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                self.wfile.write(pcm)
                self.wfile.flush()

        self.httpd = us.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.thread.join(timeout=3.0)
        self.httpd.server_close()


class _OfflinePoolEngine:
    """In-process EngineWorker-compatible stub for Suite B HTTP & Suite D /v1/realtime."""

    def __init__(
        self,
        *,
        worker_id: str = "mco-w75m5m-offline-0",
        pid: int = 9101,
        tok: _OfflineMiniCpmOTokenizer | None = None,
        token_hint_by_cap: dict[int, str] | None = None,
        max_cache_pictures: int = 8,
        shm_ring: bool = False,
    ) -> None:
        self.tok = tok or _OfflineMiniCpmOTokenizer()
        self.token_hint_by_cap = dict(token_hint_by_cap or {})
        self.lock = threading.Lock()
        self.worker_id = worker_id
        self.worker_generation = 0
        self.proc = types.SimpleNamespace(pid=pid, poll=lambda: None)
        self.arch = "qwen35moe"
        self.mode = "balanced"
        self.kv = "f16"
        self.tp = 1
        self.mtp = 0
        self.ctx = 8192
        self.slots = 1
        self.eos_id = _MCO_ID_IM_END
        self.vision = "mmproj-minicpmo55.gguf"
        self.model_path = "MiniCPM-o-5_5-Q4_K_M.gguf"
        self.vision_framing = "minicpmo5"
        self.capabilities = {
            "vision": "1",
            "vision_chunks": "1",
            "vision_framing": "minicpmo5",
            "max_slice_nums": "1",
            "shm_ring": "1" if shm_ring else "0",
            "shm_ring_slots": "4",
            "shm_ring_max_bytes": str(16 * 1024 * 1024),
        }
        self.supports_vision = True
        self.supports_max_slice_nums = True
        self.supports_shm_ring = shm_ring
        self.supports_cancel = False
        self.supports_sampling = False
        self.supports_json_schema = False
        self.supports_prefix_ckpt = False
        self._vision_shm_ring = None
        self._vision_shm_ring_failed = False
        self.broken = False
        self.ready = True
        self.picture_row_bytes = 1024
        self.picture_host_cache_bytes = max_cache_pictures * 150 * 1024
        self._max_cache_pictures = max_cache_pictures
        self._host_cache: OrderedDict[int, tuple[int, int, int, list[int], int]] = OrderedDict()
        self._host_cache_bytes = 0
        self._resident_ids: set[int] = set()
        self._evicted_ids: set[int] = set()
        self._next_row = 300000
        self.fed_prompts: list[list[int]] = []
        self.evicted_violations: list[int] = []
        self.commands: list[str] = []
        self._replies: deque[bytes] = deque()
        self._last_cap = 9

    def _chunks_for(self, width: int, height: int, cap: int) -> list[int]:
        if width == 1920 and height == 1080 and cap in EXPECTED_1080P_CAP_CHUNKS:
            return list(EXPECTED_1080P_CAP_CHUNKS[cap])
        return [66] if cap == 1 else [66, 64]

    def _write_all(self, data: bytes) -> None:
        for raw in data.decode("utf-8", errors="replace").splitlines():
            ln = raw.strip()
            if not ln:
                continue
            if ln.startswith("SR_CLOSE"):
                self.commands.append(ln)
                continue
            self._replies.append(self.exchange((ln + "\n").encode("utf-8")))

    def _readline_bytes(self) -> bytes:
        return self._replies.popleft() if self._replies else b""

    def exchange(self, cmd_bytes: bytes) -> bytes:
        line = cmd_bytes.decode("utf-8", errors="replace").strip()
        self.commands.append(line)
        parts = line.split()
        op = parts[0]
        if op == "I":
            key = int(parts[1])
            if key < 0 or key > _MAX_ENGINE_PICTURE_KEY:
                return b"@@ERR bad_request I: key out of range [0, 2^30-2]\n"
            w, h = int(parts[2]), int(parts[3])
            cap = 9
            for t in parts[5:]:
                if t.startswith("max_slices="):
                    cap = int(t.split("=", 1)[1])
            existing = self._host_cache.get(key)
            if existing is not None:
                fid, rows, ecap, chunks, _eb = existing
                if ecap != cap:
                    return (
                        f"@@ERR image-id-collision: key {key} holds another max_slice_nums "
                        f"(cached {ecap} vs requested {cap})\n"
                    ).encode("ascii")
                self._host_cache.move_to_end(key)
                self._last_cap = ecap
                return f"@@IMG {key} {rows} {fid} 0.000100 cached chunks={','.join(map(str, chunks))}\n".encode("ascii")
            chunks = self._chunks_for(w, h, cap)
            rows = sum(chunks)
            fid = self._next_row
            self._next_row += rows
            eb = rows * self.picture_row_bytes
            self._host_cache[key] = (fid, rows, cap, chunks, eb)
            self._host_cache_bytes += eb
            for rid in range(fid, fid + rows):
                self._resident_ids.add(rid)
                self._evicted_ids.discard(rid)
            while self._host_cache_bytes > self.picture_host_cache_bytes and len(self._host_cache) > 1:
                _, (ef, er, _, _, ebytes) = self._host_cache.popitem(last=False)
                self._host_cache_bytes = max(0, self._host_cache_bytes - ebytes)
                for rid in range(ef, ef + er):
                    self._resident_ids.discard(rid)
                    self._evicted_ids.add(rid)
            self._last_cap = cap
            enc_s = {1: 0.000004, 4: 0.000008, 9: 0.000012}.get(cap, 0.000005)
            return f"@@IMG {key} {rows} {fid} {enc_s:.6f} chunks={','.join(map(str, chunks))}\n".encode("ascii")
        if op == "R":
            return b"@@OK\n"
        return b"@@ERR unsupported\n"

    def validate_prompt_ids(self, prompt_ids: list[int]) -> None:
        for tid in prompt_ids:
            if tid in self._evicted_ids or (tid >= 300000 and tid not in self._resident_ids):
                self.evicted_violations.append(tid)
                raise AssertionError(f"Evicted/non-resident picture row ID {tid} fed to engine!")

    def generate_with_reason(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: Any,
        on_token: Any,
        cancel_event: Any = None,
        sampling: Any = None,
        on_tx_id: Any = None,
        prepare_prompt_locked: Any = None,
        **_extra: Any,
    ) -> tuple[int, str]:
        _ = (max_tokens, stop_ids, cancel_event, sampling)
        with self.lock:
            if prepare_prompt_locked is not None:
                prompt_ids = prepare_prompt_locked(prompt_ids)
            self.validate_prompt_ids(prompt_ids)
            self.fed_prompts.append(list(prompt_ids))
            cap_used = self._last_cap
            for tid in prompt_ids:
                if tid >= 300000:
                    for fid, rows, ecap, _, _ in self._host_cache.values():
                        if fid <= tid < fid + rows:
                            cap_used = ecap
                            break
        if callable(on_tx_id):
            on_tx_id(1)
        on_prefill = _extra.get("on_prefill")
        if callable(on_prefill):
            on_prefill(0)
        # Cooperative, zero-sleep one-shot cancellation probe for live WS Suite D testing.
        if cancel_event is not None and not getattr(self, "_cancel_probe_fired", False):
            decoded_prompt = self.tok.decode(prompt_ids)
            if "__CANCEL_PROBE__" in decoded_prompt:
                self._cancel_probe_fired = True
                cancel_event.wait(timeout=5.0)
                if cancel_event.is_set():
                    return 0, "cancelled"
        reply = self.token_hint_by_cap.get(cap_used, f"Ok cap={cap_used}")
        ids = self.tok.encode(reply, parse_special=False)
        for tid in ids:
            if cancel_event is not None and cancel_event.is_set():
                return 0, "cancelled"
            on_token(tid)
        return len(ids), "stop"


def _start_offline_universal_server(
    engine: _OfflinePoolEngine,
    *,
    omni_video_pipeline_factory: Any = None,
) -> tuple[Any, threading.Thread, str, _MockVoiceStub, us.ReplicaPool]:
    voice = _MockVoiceStub()
    rep = us.ReplicaWorker(index=0, card_spec="0", engine=engine, scheduler=None)
    pool = us.ReplicaPool([rep])
    handler_cls = us.make_http_handler(
        pool=pool,
        tok=engine.tok,
        tok_mode="hf",
        model_name="MiniCPM-o-5.5",
        card_groups=["0"],
        default_card=0,
        voice_server=voice.url,
        omni_video_pipeline_factory=omni_video_pipeline_factory,
    )
    httpd = us.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    httpd.daemon_threads = True
    th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    th.start()
    addr = f"127.0.0.1:{httpd.server_address[1]}"
    return httpd, th, addr, voice, pool


def _ws_recv_until(client: ws.WebSocket, stop_types: set[str], max_msgs: int = 50) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []
    for _ in range(max_msgs):
        ev = json.loads(client.recv(5.0))
        seen.append(ev)
        if ev.get("type") in stop_types:
            return ev, seen
    raise AssertionError(f"Did not receive {stop_types}; saw {[e.get('type') for e in seen]}")


def _encode_minimal_ppm_data_url(width: int, height: int, rgb_bytes: bytes) -> str:
    """Encode raw RGB24 bytes as an inline data URL (PNG if Pillow installed, else PPM)."""
    try:
        from PIL import Image  # noqa: PLC0415
        img = Image.frombytes("RGB", (width, height), rgb_bytes)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        header = f"P6\n{width} {height}\n255\n".encode("ascii")
        return "data:image/x-portable-pixmap;base64," + base64.b64encode(header + rgb_bytes).decode("ascii")


def _wrap_minicpmo_prompt_ids(
    client: bv.EnginePipeClient,
    img_info: dict[str, Any],
    prompt: str,
    *,
    disable_thinking: bool = False,
) -> list[int]:
    """Build MiniCPM-o 5.5 framed prompt token IDs using client.encode_text()."""
    chunks = img_info.get("effective_chunks") or img_info.get("chunk_counts") or [img_info["rows"]]
    ids: list[int] = []
    ids.extend(client.encode_text("<|im_start|>user\n", parse_special=True))
    first_id = int(img_info["first_id"])
    cursor = first_id
    for c_idx, c_len in enumerate(chunks):
        if c_idx == 0:
            ids.extend(client.encode_text("<image>", parse_special=True))
            ids.extend(range(cursor, cursor + c_len))
            ids.extend(client.encode_text("</image>", parse_special=True))
        else:
            ids.extend(client.encode_text("<slice>", parse_special=True))
            ids.extend(range(cursor, cursor + c_len))
            ids.extend(client.encode_text("</slice>", parse_special=True))
        cursor += c_len
    ids.extend(client.encode_text("\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n", parse_special=True))
    if disable_thinking:
        # Match universal_server.py QWEN35_ARCHS enable_thinking=False framing so OCR turns
        # do not burn max_tokens inside <think> before emitting visible strings.
        ids.extend(client.encode_text("<think>", parse_special=True))
        ids.extend(client.encode_text("\n\n", parse_special=False))
        ids.extend(client.encode_text("</think>", parse_special=True))
        ids.extend(client.encode_text("\n\n", parse_special=False))
    return ids


def _pipe_fed_and_gen(
    client: bv.EnginePipeClient,
    prompt_ids: list[int],
    *,
    max_tokens: int = 32,
    reset_first: bool = True,
) -> dict[str, Any]:
    """Execute R (optional) + F + G over EnginePipeClient and decode output text."""
    if reset_first:
        client._write_all(b"R\n")
        ok = client._readline_str()
        if ok != "@@OK":
            raise RuntimeError(f"Expected @@OK on R, got {ok!r}")
    t_f0 = time.perf_counter()
    client._write_all(("F " + " ".join(str(x) for x in prompt_ids) + "\n").encode("ascii"))
    fed_line = client._readline_str()
    prefill_ms = (time.perf_counter() - t_f0) * 1000.0
    if not fed_line.startswith("@@FED"):
        raise RuntimeError(f"Expected @@FED, got {fed_line!r}")
    fed_parts = fed_line.split()
    fed_tokens = int(fed_parts[1]) if len(fed_parts) >= 2 and fed_parts[1].isdigit() else -1

    t_g0 = time.perf_counter()
    client._write_all(f"G {max_tokens}\n".encode("ascii"))
    tok_ids: list[int] = []
    first_tok_ms: float | None = None
    eos_token_id: int | None = None
    while True:
        ln = client._readline_str()
        if ln.startswith("@@TOK "):
            if first_tok_ms is None:
                first_tok_ms = (time.perf_counter() - t_g0) * 1000.0
            tok_ids.append(int(ln.split()[1]))
        elif ln == "@@EOS" or ln.startswith("@@EOS "):
            if first_tok_ms is None:
                first_tok_ms = (time.perf_counter() - t_g0) * 1000.0
            parts = ln.split()
            if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
                eos_token_id = int(parts[1])
        elif ln.startswith("@@DONE"):
            break
        else:
            raise RuntimeError(f"Unexpected G line: {ln!r}")
    gen_ms = (time.perf_counter() - t_g0) * 1000.0
    if first_tok_ms is None:
        first_tok_ms = gen_ms
    text = ""
    if tok_ids and client.has_tok:
        client._write_all(("D " + " ".join(str(x) for x in tok_ids) + "\n").encode("ascii"))
        dline = client._readline_str()
        if dline.startswith("@@HEX ") or dline.startswith("@@TXT "):
            text = bytes.fromhex(dline.split(" ", 1)[1]).decode("utf-8", errors="replace")
    return {
        "prefill_ms": round(prefill_ms, 4),
        "first_token_ms": round(first_tok_ms, 4),
        "gen_ms": round(gen_ms, 4),
        "fed_tokens": fed_tokens,
        "prompt_len": len(prompt_ids),
        "reset_first": reset_first,
        "token_ids": tok_ids,
        "eos_token_id": eos_token_id,
        "text": text,
    }


# ---------------------------------------------------------------------------
# Suite A: #797 Complete Live Protocol Gate (pipe I + SHM SR/IS)
# ---------------------------------------------------------------------------


def _client_uses_synthetic_mock(client: bv.EnginePipeClient | None) -> bool:
    """Return True iff `client` is backed by an offline in-memory stub transport (False for live engine)."""
    if client is None:
        return False
    return getattr(client, "_transport", None) is not None


def run_suite_a_797_protocol(
    client: bv.EnginePipeClient,
    *,
    frame: vf.FixtureFrame | None = None,
    ring_factory: Any = None,
    max_tokens: int = 24,
    require_shm: bool = True,
    expected_continuation_by_cap: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Verify #797 forward 9->1, reverse 1->9, distinct cap keys (66/246/578), and multi-turn.

    Full native qualification requires BOTH pipe_I and pipe_IS (SHM) (`require_shm=True` default).
    Pass `require_shm=False` only for explicit pipe-only smoke; SHM/IS/SR is then honestly reported
    as unqualified (`qualification_level='pipe_only'`, `shm_is_sr_status='unqualified_missing_shm'`).
    """
    fx = frame or vf.generate_ocr_ui_frame(1920, 1080, seed=797)
    results_by_transport: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        rgb_path = Path(tmpdir) / "frame_1080p.rgb"
        rgb_path.write_bytes(fx.rgb_bytes)

        transports: list[str] = ["pipe_I"]
        if client.supports_shm_ring:
            client.open_shm_ring(
                slot_payload_bytes=len(fx.rgb_bytes),
                slot_count=3,
                ring_factory=ring_factory,
            )
            transports.append("pipe_IS")

        try:
            for t_idx, tr in enumerate(transports):
                def _reg(key: int, cap: int) -> dict[str, Any]:
                    if tr == "pipe_I":
                        return client.register_image(key, fx.width, fx.height, rgb_path, max_slice_nums=cap)
                    return client.register_shm_rgb(key, fx.width, fx.height, fx.rgb_bytes, max_slice_nums=cap)

                # 1. Forward 9 -> 1 exact #797 collision rejection (never accept arbitrary RuntimeError)
                k_fwd = _derive_cap_key(fx.sha256, 9, salt=100 + t_idx)
                r_fwd_9 = _reg(k_fwd, 9)
                fwd_rejected = False
                fwd_exact_err = False
                fwd_err = ""
                try:
                    _reg(k_fwd, 1)
                except RuntimeError as exc:
                    fwd_err = str(exc)
                    fwd_exact_err = _is_exact_797_collision_error(fwd_err, cached_cap=9, requested_cap=1)
                    fwd_rejected = fwd_exact_err

                # 2. Reverse 1 -> 9 exact #797 collision rejection (never accept arbitrary RuntimeError)
                k_rev = _derive_cap_key(fx.sha256, 1, salt=200 + t_idx)
                r_rev_1 = _reg(k_rev, 1)
                rev_rejected = False
                rev_exact_err = False
                rev_err = ""
                try:
                    r_rev_9 = _reg(k_rev, 9)
                    if r_rev_9["rows"] != EXPECTED_1080P_CAP_ROWS[9]:
                        rev_err = f"silent-row-mismatch:{r_rev_9['rows']}"
                except RuntimeError as exc:
                    rev_err = str(exc)
                    rev_exact_err = _is_exact_797_collision_error(rev_err, cached_cap=1, requested_cap=9)
                    rev_rejected = rev_exact_err

                # 3. Distinct cap keys (cap=1/4/9 -> exact 66/246/578 rows & chunks) + cached repeat + multi-turn
                cap_checks: dict[str, Any] = {}
                for cap in (1, 4, 9):
                    k_cap = _derive_cap_key(fx.sha256, cap, salt=300 + t_idx * 10 + cap)
                    cold = _reg(k_cap, cap)
                    warm = _reg(k_cap, cap)
                    exp_rows = EXPECTED_1080P_CAP_ROWS[cap]
                    exp_chunks = EXPECTED_1080P_CAP_CHUNKS[cap]
                    rows_exact = (cold["rows"] == exp_rows) and (warm["rows"] == exp_rows)
                    chunks_exact = (
                        list(cold.get("chunk_counts") or []) == exp_chunks
                        and list(warm.get("chunk_counts") or []) == exp_chunks
                    )
                    cached_hit_ok = (
                        (not bool(cold.get("cached")))
                        and bool(warm.get("cached"))
                        and (warm["first_id"] == cold["first_id"])
                    )

                    # Multi-turn continuation: Turn 1 (R+F+G with picture rows) then Turn 2 (no R, continuation F+G)
                    t1_ids = _wrap_minicpmo_prompt_ids(client, cold, f"Describe key tokens at cap={cap}.")
                    t1 = _pipe_fed_and_gen(client, t1_ids, max_tokens=max_tokens, reset_first=True)
                    t2_ids = client.encode_text(
                        f"<|im_end|>\n<|im_start|>user\nContinue turn 2 at cap={cap}.<|im_end|>\n<|im_start|>assistant\n",
                        parse_special=True,
                    )
                    t2 = _pipe_fed_and_gen(client, t2_ids, max_tokens=max_tokens, reset_first=False)

                    t1_fed_ok = (t1["fed_tokens"] == len(t1_ids)) and (t1["fed_tokens"] >= exp_rows)
                    t2_fed_ok = (t2["fed_tokens"] == len(t2_ids)) and (t2["fed_tokens"] > 0)
                    t1_nonempty = bool(t1["token_ids"]) and (bool(t1["text"].strip()) if client.has_tok else True)
                    t2_nonempty = bool(t2["token_ids"]) and (bool(t2["text"].strip()) if client.has_tok else True)
                    distinct_continuation = (t2["token_ids"] != t1["token_ids"]) or (t2["text"] != t1["text"])
                    expected_cont = (expected_continuation_by_cap or {}).get(cap)
                    continuation_cap_matched = (
                        (expected_cont.lower() in t2["text"].lower())
                        if isinstance(expected_cont, str) and expected_cont
                        else True
                    )
                    multiturn_ok = (
                        t1_fed_ok
                        and t2_fed_ok
                        and t1_nonempty
                        and t2_nonempty
                        and distinct_continuation
                        and continuation_cap_matched
                    )

                    cap_checks[f"cap{cap}"] = {
                        "cap": cap,
                        "key": k_cap,
                        "expected_rows": exp_rows,
                        "observed_rows": cold["rows"],
                        "expected_chunks": exp_chunks,
                        "observed_chunks": cold["chunk_counts"],
                        "rows_exact": rows_exact,
                        "chunks_exact": chunks_exact,
                        "same_cap_cached_hit": cached_hit_ok,
                        "turn1_fed_tokens": t1["fed_tokens"],
                        "turn2_fed_tokens": t2["fed_tokens"],
                        "turn1_tokens": len(t1["token_ids"]),
                        "turn2_tokens": len(t2["token_ids"]),
                        "turn1_text": t1["text"],
                        "turn2_text": t2["text"],
                        "distinct_continuation": distinct_continuation,
                        "continuation_cap_matched": continuation_cap_matched,
                        "multiturn_continuation_ok": multiturn_ok,
                    }

                tr_ok = (
                    (r_fwd_9["rows"] == EXPECTED_1080P_CAP_ROWS[9])
                    and fwd_rejected
                    and fwd_exact_err
                    and (r_rev_1["rows"] == EXPECTED_1080P_CAP_ROWS[1])
                    and rev_rejected
                    and rev_exact_err
                    and all(
                        c["rows_exact"]
                        and c["chunks_exact"]
                        and c["same_cap_cached_hit"]
                        and c["multiturn_continuation_ok"]
                        for c in cap_checks.values()
                    )
                )
                results_by_transport[tr] = {
                    "ok": tr_ok,
                    "forward_9_to_1": {
                        "initial_rows": r_fwd_9["rows"],
                        "rejected": fwd_rejected,
                        "exact_collision_error": fwd_exact_err,
                        "error": fwd_err,
                    },
                    "reverse_1_to_9": {
                        "initial_rows": r_rev_1["rows"],
                        "rejected": rev_rejected,
                        "exact_collision_error": rev_exact_err,
                        "error": rev_err,
                    },
                    "distinct_caps": cap_checks,
                }
        finally:
            if client.supports_shm_ring:
                client.close_shm_ring()

    pipe_qualified = bool("pipe_I" in results_by_transport and results_by_transport["pipe_I"]["ok"])
    shm_qualified = bool("pipe_IS" in results_by_transport and results_by_transport["pipe_IS"]["ok"])
    if pipe_qualified and shm_qualified:
        qualification_level = "full_pipe_and_shm"
        shm_is_sr_status = "qualified"
    elif pipe_qualified and "pipe_IS" not in results_by_transport:
        qualification_level = "pipe_only"
        shm_is_sr_status = "unqualified_missing_shm"
    else:
        qualification_level = "failed"
        shm_is_sr_status = "failed" if "pipe_IS" in results_by_transport else "unqualified_missing_shm"

    suite_ok = (
        pipe_qualified
        and ("pipe_IS" in results_by_transport if (client.supports_shm_ring or require_shm) else True)
        and (shm_qualified if require_shm else True)
        and all(v["ok"] for v in results_by_transport.values())
    )
    return {
        "suite": "A_797_protocol_gate",
        "uses_synthetic_mock": _client_uses_synthetic_mock(client),
        "ok": suite_ok,
        "qualification_level": qualification_level,
        "pipe_qualified": pipe_qualified,
        "shm_is_sr_status": shm_is_sr_status,
        "resolution": f"{fx.width}x{fx.height}",
        "shm_ring_supported": client.supports_shm_ring,
        "shm_qualified": shm_qualified,
        "require_shm": require_shm,
        "transports": results_by_transport,
    }


# ---------------------------------------------------------------------------
# Suite B: #795 Comparable Per-Cap I / IS / HTTP + Content Score Gate
# ---------------------------------------------------------------------------


def _parse_optional_int_list(val: Any) -> list[int] | None:
    if isinstance(val, list) and val and all(isinstance(x, int) and not isinstance(x, bool) for x in val):
        return [int(x) for x in val]
    if isinstance(val, str) and val.strip():
        parts = [p.strip() for p in val.split(",") if p.strip()]
        if parts and all(p.isdigit() for p in parts):
            return [int(p) for p in parts]
    return None


def _http_chat_vision_request(
    server_url: str,
    *,
    image_data_url: str,
    prompt: str,
    max_slice_nums: int,
    max_tokens: int = 128,
    stream: bool = True,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Send one OpenAI /v1/chat/completions vision request preserving all actual telemetry/metadata."""
    parsed = urlsplit(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    payload: dict[str, Any] = {
        "model": "MiniCPM-o-5.5",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "max_slice_nums": max_slice_nums,
        "stream": bool(stream),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    if disable_thinking:
        payload["enable_thinking"] = False
    if stream:
        payload["stream_options"] = {"include_usage": True}

    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=60.0)
    measured_ttft_ms: float | None = None
    doc: dict[str, Any] = {}
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    vision_meta: dict[str, Any] = {}
    resp_headers: dict[str, str] = {}
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        ctype = resp_headers.get("content-type", "").lower()
        if resp.status != 200:
            raw_err = resp.read()
            raise RuntimeError(
                f"HTTP /v1/chat/completions failed ({resp.status}): {raw_err.decode('utf-8', 'replace')[:240]}"
            )
        if "text/event-stream" in ctype:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                ev = json.loads(data_str)
                if isinstance(ev, dict):
                    if isinstance(ev.get("usage"), dict):
                        usage.update(ev["usage"])
                    if isinstance(ev.get("timings"), dict):
                        timings.update(ev["timings"])
                    for vk in ("vision", "vision_meta", "arcane_vision"):
                        if isinstance(ev.get(vk), dict):
                            vision_meta.update(ev[vk])
                    choices = ev.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            if measured_ttft_ms is None:
                                measured_ttft_ms = (time.perf_counter() - t0) * 1000.0
                            text_parts.append(piece)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            text = "".join(text_parts)
        else:
            raw = resp.read()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            doc = json.loads(raw.decode("utf-8"))
            choice = (doc.get("choices") or [{}])[0]
            text = str(((choice.get("message") or {}).get("content")) or "")
            if isinstance(doc.get("usage"), dict):
                usage.update(doc["usage"])
            if isinstance(doc.get("timings"), dict):
                timings.update(doc["timings"])
            for vk in ("vision", "vision_meta", "arcane_vision"):
                if isinstance(doc.get(vk), dict):
                    vision_meta.update(doc[vk])
            for tk in ("effective_max_slice_nums", "max_slice_nums", "rows", "chunks", "cached"):
                if tk in doc and tk not in vision_meta:
                    vision_meta[tk] = doc[tk]
    finally:
        conn.close()

    # Preserve any vision metadata exposed inside timings or X-Arcane-* headers without dropping it.
    for tk in ("effective_max_slice_nums", "max_slice_nums", "rows", "chunks", "cached"):
        if tk in timings and tk not in vision_meta:
            vision_meta[tk] = timings[tk]
    if "x-arcane-max-slice-nums" in resp_headers and "effective_max_slice_nums" not in vision_meta:
        if resp_headers["x-arcane-max-slice-nums"].isdigit():
            vision_meta["effective_max_slice_nums"] = int(resp_headers["x-arcane-max-slice-nums"])
    if "x-arcane-vision-rows" in resp_headers and "rows" not in vision_meta:
        if resp_headers["x-arcane-vision-rows"].isdigit():
            vision_meta["rows"] = int(resp_headers["x-arcane-vision-rows"])
    if "x-arcane-vision-chunks" in resp_headers and "chunks" not in vision_meta:
        vision_meta["chunks"] = _parse_optional_int_list(resp_headers["x-arcane-vision-chunks"])
    if "x-arcane-vision-cached" in resp_headers and "cached" not in vision_meta:
        vision_meta["cached"] = resp_headers["x-arcane-vision-cached"].lower() in ("1", "true", "yes")
    if "x-arcane-vision-encode-ms" in resp_headers and "vision_encode_ms" not in vision_meta:
        enc_hdr = _finite_pos_float(resp_headers["x-arcane-vision-encode-ms"])
        if enc_hdr is not None:
            vision_meta["vision_encode_ms"] = enc_hdr
    if "x-arcane-vision-vit-ms" in resp_headers and "vit_gpu_ms" not in vision_meta:
        vit_hdr = _finite_pos_float(resp_headers["x-arcane-vision-vit-ms"])
        if vit_hdr is not None:
            vision_meta["vit_gpu_ms"] = vit_hdr

    # Only accept explicit finite TTFT from SSE or server timings (never invent from wall_ms!).
    explicit_ttft = _finite_pos_float(timings.get("ttft_ms"))
    if measured_ttft_ms is None and explicit_ttft is not None:
        measured_ttft_ms = explicit_ttft

    return {
        "status": resp.status,
        "text": text,
        "wall_ms": round(wall_ms, 4),
        "measured_ttft_ms": round(measured_ttft_ms, 4) if measured_ttft_ms is not None else None,
        "timings": timings,
        "usage": usage,
        "vision_meta": vision_meta,
        "headers": resp_headers,
    }


def _check_stage_timing_monotonicity(
    *,
    vit_gpu_ms: float | None,
    engine_encode_ms: float | None,
    arrival_to_fed_ms: float | None,
    ttft_ms: float | None,
    arrival_to_done_ms: float | None,
) -> tuple[bool, list[str]]:
    """Verify measured stage durations are finite, positive, and monotonically non-inverted."""
    errs: list[str] = []
    if arrival_to_done_ms is None or not math.isfinite(arrival_to_done_ms) or arrival_to_done_ms <= 0.0:
        errs.append(f"invalid_arrival_to_done_ms:{arrival_to_done_ms!r}")
        return False, errs
    for name, val in (
        ("vit_gpu_ms", vit_gpu_ms),
        ("engine_encode_ms", engine_encode_ms),
        ("arrival_to_fed_ms", arrival_to_fed_ms),
        ("ttft_ms", ttft_ms),
    ):
        if val is not None and (not math.isfinite(val) or val <= 0.0):
            errs.append(f"invalid_{name}:{val!r}")
    if errs:
        return False, errs
    if vit_gpu_ms is not None and engine_encode_ms is not None and vit_gpu_ms > engine_encode_ms * 1.05 + 0.5:
        errs.append(f"vit_gt_encode:{vit_gpu_ms}>{engine_encode_ms}")
    if engine_encode_ms is not None and arrival_to_fed_ms is not None and engine_encode_ms > arrival_to_fed_ms * 1.05 + 0.5:
        errs.append(f"encode_gt_fed:{engine_encode_ms}>{arrival_to_fed_ms}")
    if arrival_to_fed_ms is not None and arrival_to_fed_ms > arrival_to_done_ms * 1.05 + 0.5:
        errs.append(f"fed_gt_done:{arrival_to_fed_ms}>{arrival_to_done_ms}")
    if ttft_ms is not None and ttft_ms > arrival_to_done_ms * 1.05 + 0.5:
        errs.append(f"ttft_gt_done:{ttft_ms}>{arrival_to_done_ms}")
    return len(errs) == 0, errs


def run_suite_b_795_per_cap(
    client: bv.EnginePipeClient | None = None,
    *,
    server_url: str | None = None,
    caps: tuple[int, ...] = (1, 4, 9),
    ring_factory: Any = None,
    max_tokens: int = 128,
    require_http_stage_telemetry: bool = True,
    stream_http: bool = True,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Run 1920x1080 ocr_ui & photo_synthetic at cap=1/4/9 across pipe-I, pipe-IS, and/or HTTP.

    Supports sequential execution on 32 GiB single-card hosts by running pipe-only
    (`server_url=None`) while `client` is open, closing `client`, then running HTTP-only
    (`client=None, server_url=...`) and merging via `combine_suite_b_results()`.

    Strict #795 / #790 rules:
      - ZERO fabricated timings (no wall_ms*0.4 / wall_ms*0.7 guesses).
      - ZERO substituted expected rows/chunks when HTTP omits vision metadata.
      - Strictly separate vit_only_fps (true ViT GPU stage timer only, else null) vs
        engine_encode_fps vs raw_frame_e2e_fed_fps vs committed_turn_done_fps.
      - Infer cohort scope from actual observed cache-hit telemetry (fail closed on
        unexpected cache hit, wrong cap/rows/chunks, missing required telemetry, or
        zero/empty OCR quality).
    """
    if client is None and not server_url:
        raise ValueError("run_suite_b_795_per_cap requires at least one of client or server_url")
    fixtures = {
        "ocr_ui": vf.generate_ocr_ui_frame(1920, 1080, seed=7951),
        "photo_synthetic": vf.generate_photo_synthetic_frame(1920, 1080, seed=7952),
    }
    data_urls = (
        {
            name: _encode_minimal_ppm_data_url(fx.width, fx.height, fx.rgb_bytes)
            for name, fx in fixtures.items()
        }
        if server_url
        else {}
    )
    cohorts: list[dict[str, Any]] = []
    http_prompt_tokens_by_fixture: dict[str, dict[int, int]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_paths: dict[str, Path] = {}
        if client is not None:
            for name, fx in fixtures.items():
                p = Path(tmpdir) / f"{name}_1080p.rgb"
                p.write_bytes(fx.rgb_bytes)
                tmp_paths[name] = p

        shm_opened = False
        if client is not None and client.supports_shm_ring:
            max_bytes = max(len(fx.rgb_bytes) for fx in fixtures.values())
            client.open_shm_ring(slot_payload_bytes=max_bytes, slot_count=3, ring_factory=ring_factory)
            shm_opened = True

        try:
            transports: list[str] = []
            if client is not None:
                transports.append("pipe_I")
                if shm_opened:
                    transports.append("pipe_IS")
            if server_url:
                transports.append("http")
            salt_counter = 1000
            for tr in transports:
                for cap in caps:
                    expected_scope = "fresh_full_detail" if cap == 9 else "reduced_slice"
                    for fname, fx in fixtures.items():
                        salt_counter += 1
                        prompt = f"Extract all exact visible strings from {fname} at 1080p."
                        vit_gpu_ms: float | None = None
                        enc_ms: float | None = None
                        arrival_to_fed_ms: float | None = None
                        ttft_ms: float | None = None
                        arrival_to_done_ms: float | None = None
                        shm_pub_ms: float | None = None
                        rows_obs: int | None = None
                        chunks_obs: list[int] | None = None
                        obs_cached: bool | None = None
                        obs_cap: int | None = None
                        prompt_tokens_obs: int | None = None

                        if tr in ("pipe_I", "pipe_IS"):
                            assert client is not None
                            key = _derive_cap_key(fx.sha256, cap, salt=salt_counter)
                            t_arr = time.perf_counter()
                            if tr == "pipe_I":
                                img_info = client.register_image(
                                    key, fx.width, fx.height, tmp_paths[fname], max_slice_nums=cap
                                )
                                shm_pub_ms = None
                            else:
                                img_info = client.register_shm_rgb(
                                    key, fx.width, fx.height, fx.rgb_bytes, max_slice_nums=cap
                                )
                                shm_pub_ms = _finite_pos_float(img_info.get("shm_publish_ms"))
                            prompt_ids = _wrap_minicpmo_prompt_ids(
                                client, img_info, prompt, disable_thinking=disable_thinking
                            )
                            gen = _pipe_fed_and_gen(client, prompt_ids, max_tokens=max_tokens, reset_first=True)
                            arrival_to_done_ms = round((time.perf_counter() - t_arr) * 1000.0, 4)
                            vit_gpu_ms = _finite_pos_float(img_info.get("vit_gpu_ms"))
                            enc_ms = _finite_pos_float(img_info.get("engine_encode_ms"))
                            wall_enc_ms = _finite_pos_float(img_info.get("wall_encode_ms"))
                            prefill_ms = _finite_pos_float(gen.get("prefill_ms"))
                            if wall_enc_ms is not None and prefill_ms is not None:
                                arrival_to_fed_ms = round(wall_enc_ms + prefill_ms, 4)
                            first_tok_ms = _finite_pos_float(gen.get("first_token_ms"))
                            if arrival_to_fed_ms is not None and first_tok_ms is not None:
                                ttft_ms = round(arrival_to_fed_ms + first_tok_ms, 4)
                            pred_text = gen["text"]
                            rows_obs = int(img_info["rows"]) if isinstance(img_info.get("rows"), int) else None
                            chunks_obs = _parse_optional_int_list(img_info.get("chunk_counts"))
                            obs_cached = bool(img_info.get("cached", False))
                            obs_cap = cap
                            prompt_tokens_obs = len(prompt_ids)
                        else:
                            assert server_url is not None
                            http_res = _http_chat_vision_request(
                                server_url,
                                image_data_url=data_urls[fname],
                                prompt=prompt,
                                max_slice_nums=cap,
                                max_tokens=max_tokens,
                                stream=stream_http,
                                disable_thinking=disable_thinking,
                            )
                            pred_text = http_res["text"]
                            arrival_to_done_ms = _finite_pos_float(http_res.get("wall_ms"))
                            timings = http_res.get("timings") or {}
                            usage = http_res.get("usage") or {}
                            vmeta = http_res.get("vision_meta") or {}
                            # NEVER invent timings from wall_ms fractions or substitute expected rows/chunks!
                            # Also NEVER conflate generic `prompt_ms` with true arrival-to-FED wall clock.
                            vit_gpu_ms = _finite_pos_float(timings.get("vit_gpu_ms") or vmeta.get("vit_gpu_ms"))
                            enc_ms = _finite_pos_float(
                                timings.get("vision_encode_ms")
                                or timings.get("engine_encode_ms")
                                or vmeta.get("vision_encode_ms")
                                or vmeta.get("engine_encode_ms")
                            )
                            arrival_to_fed_ms = _finite_pos_float(
                                timings.get("arrival_to_fed_ms") or vmeta.get("arrival_to_fed_ms")
                            )
                            ttft_ms = _finite_pos_float(
                                http_res.get("measured_ttft_ms") or timings.get("ttft_ms")
                            )
                            raw_rows = vmeta.get("rows")
                            rows_obs = int(raw_rows) if isinstance(raw_rows, int) and not isinstance(raw_rows, bool) else None
                            chunks_obs = _parse_optional_int_list(vmeta.get("chunks"))
                            raw_cached = vmeta.get("cached")
                            obs_cached = bool(raw_cached) if isinstance(raw_cached, bool) else None
                            raw_cap = vmeta.get("effective_max_slice_nums", vmeta.get("max_slice_nums"))
                            obs_cap = int(raw_cap) if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) else None
                            raw_pt = usage.get("prompt_tokens")
                            if isinstance(raw_pt, int) and not isinstance(raw_pt, bool) and raw_pt > 0:
                                prompt_tokens_obs = int(raw_pt)
                                http_prompt_tokens_by_fixture.setdefault(fname, {})[cap] = prompt_tokens_obs

                        # Infer cohort scope from ACTUAL cache evidence (never requested cap alone!).
                        if obs_cached is True:
                            observed_scope = "cached"
                        elif obs_cap is not None and obs_cap != cap:
                            observed_scope = "fresh_full_detail" if obs_cap == 9 else "reduced_slice"
                        else:
                            observed_scope = expected_scope

                        # Separate explicit #795 gates (no unknown/null silent pass under full qualification!)
                        exp_rows = EXPECTED_1080P_CAP_ROWS.get(cap)
                        exp_chunks = EXPECTED_1080P_CAP_CHUNKS.get(cap)
                        if tr in ("pipe_I", "pipe_IS"):
                            cache_match_ok = obs_cached is False
                        else:
                            # Full HTTP qualification requires explicit cold boolean (cached=False);
                            # unknown cached (None) is never permitted in full qualification.
                            cache_match_ok = (obs_cached is False) if require_http_stage_telemetry else (obs_cached is not True)

                        cap_match_ok = True
                        if obs_cap is not None and obs_cap != cap:
                            cap_match_ok = False
                        if rows_obs is not None and exp_rows is not None and rows_obs != exp_rows:
                            cap_match_ok = False
                        if chunks_obs is not None and exp_chunks is not None and chunks_obs != exp_chunks:
                            cap_match_ok = False
                        if tr in ("pipe_I", "pipe_IS"):
                            if rows_obs is None or chunks_obs is None:
                                cap_match_ok = False
                        elif require_http_stage_telemetry:
                            if obs_cap is None or rows_obs is None or chunks_obs is None:
                                cap_match_ok = False

                        timing_ok, timing_errs = _check_stage_timing_monotonicity(
                            vit_gpu_ms=vit_gpu_ms,
                            engine_encode_ms=enc_ms,
                            arrival_to_fed_ms=arrival_to_fed_ms,
                            ttft_ms=ttft_ms,
                            arrival_to_done_ms=arrival_to_done_ms,
                        )

                        if tr in ("pipe_I", "pipe_IS"):
                            telemetry_ok = (
                                enc_ms is not None
                                and arrival_to_fed_ms is not None
                                and ttft_ms is not None
                                and arrival_to_done_ms is not None
                                and rows_obs is not None
                                and chunks_obs is not None
                                and prompt_tokens_obs is not None
                            )
                            has_full_http_stages = True
                        else:
                            has_basic_http_obs = (
                                arrival_to_done_ms is not None
                                and (prompt_tokens_obs is not None or bool(timings) or rows_obs is not None)
                            )
                            has_full_http_stages = (
                                arrival_to_done_ms is not None
                                and enc_ms is not None
                                and arrival_to_fed_ms is not None
                                and obs_cap is not None
                                and rows_obs is not None
                                and chunks_obs is not None
                                and (obs_cached is False)
                                and (prompt_tokens_obs is not None and prompt_tokens_obs > 0)
                            )
                            telemetry_ok = has_full_http_stages if require_http_stage_telemetry else has_basic_http_obs

                        scores = score_ocr_dual(pred_text, fx.expected_tokens)
                        # Fixture-aware quality gate (#795):
                        # - `photo_synthetic` renders pure gradients/shapes with zero embedded text, so
                        #   honest replies report no visible strings (ws_ci_recall=0) -> gate on non-empty text.
                        # - `ocr_ui` renders crisp text: require ws_ci_recall > 0 at full detail (cap == 9),
                        #   while intentionally lossy caps (cap < 9) gate on non-empty text and retain exact
                        #   measured strict/ws+CI recall so full-detail vs lossy degradation is cleanly quantified.
                        if fname == "ocr_ui" and cap == 9:
                            quality_ok = bool(pred_text.strip()) and (scores["ws_ci_recall"] > 0.0)
                        else:
                            quality_ok = bool(pred_text.strip())
                        record_ok = (
                            timing_ok
                            and telemetry_ok
                            and cap_match_ok
                            and cache_match_ok
                            and quality_ok
                            and (observed_scope == expected_scope)
                        )
                        cohort_id = f"{tr}:cap{cap}:{fname}:{observed_scope}"
                        record = {
                            "cohort_id": cohort_id,
                            "transport": tr,
                            "cap": cap,
                            "observed_effective_cap": obs_cap,
                            "fixture": fname,
                            "resolution": f"{fx.width}x{fx.height}",
                            "frame_sha256": fx.sha256,
                            "scope": observed_scope,
                            "expected_scope": expected_scope,
                            "cached": obs_cached,
                            "rows": rows_obs,
                            "chunks": chunks_obs,
                            "prompt_tokens": prompt_tokens_obs,
                            "shm_publish_ms": round(shm_pub_ms, 4) if shm_pub_ms is not None else None,
                            "vit_gpu_ms": round(vit_gpu_ms, 4) if vit_gpu_ms is not None else None,
                            "engine_encode_ms": round(enc_ms, 4) if enc_ms is not None else None,
                            "arrival_to_fed_ms": round(arrival_to_fed_ms, 4) if arrival_to_fed_ms is not None else None,
                            "ttft_ms": round(ttft_ms, 4) if ttft_ms is not None else None,
                            "arrival_to_done_ms": round(arrival_to_done_ms, 4) if arrival_to_done_ms is not None else None,
                            "vit_only_fps": _opt_fps_from_ms(vit_gpu_ms),
                            "engine_encode_fps": _opt_fps_from_ms(enc_ms),
                            "raw_frame_e2e_fed_fps": _opt_fps_from_ms(arrival_to_fed_ms),
                            "committed_turn_done_fps": _opt_fps_from_ms(arrival_to_done_ms),
                            "content_scores": scores,
                            "gates": {
                                "timing_ok": timing_ok,
                                "timing_errors": timing_errs,
                                "telemetry_ok": telemetry_ok,
                                "full_http_stages_observed": has_full_http_stages if tr == "http" else None,
                                "cap_match_ok": cap_match_ok,
                                "cache_match_ok": cache_match_ok,
                                "quality_ok": quality_ok,
                                "record_ok": record_ok,
                            },
                            "prediction_excerpt": pred_text[:240],
                        }
                        cohorts.append({
                            "cohort_id": cohort_id,
                            "transport": tr,
                            "cap": cap,
                            "fixture": fname,
                            "scope": observed_scope,
                            "summary": {
                                "vit_only_fps": record["vit_only_fps"],
                                "engine_encode_fps": record["engine_encode_fps"],
                                "raw_frame_e2e_fed_fps": record["raw_frame_e2e_fed_fps"],
                                "ttft_ms": record["ttft_ms"],
                                "committed_turn_done_fps": record["committed_turn_done_fps"],
                                "strict_exact_recall": scores["strict_exact_recall"],
                                "ws_ci_recall": scores["ws_ci_recall"],
                                "record_ok": record_ok,
                            },
                            "records": [record],
                        })
        finally:
            if shm_opened and client is not None:
                client.close_shm_ring()

    # On HTTP with multiple caps, verify prompt_tokens strictly grows with cap (proving caps reached worker).
    # Missing prompt_tokens for any cap MUST fail closed (never silently pass as True!).
    has_http = "http" in transports
    http_cap_scaling_ok: bool = True
    sorted_caps = sorted(set(caps))
    if has_http and len(sorted_caps) >= 2:
        for fname in fixtures:
            pt_map = http_prompt_tokens_by_fixture.get(fname, {})
            if len(pt_map) != len(sorted_caps):
                http_cap_scaling_ok = False
            else:
                vals = [pt_map[c] for c in sorted_caps]
                if not all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
                    http_cap_scaling_ok = False

    sep_check = verify_cohort_separation(cohorts)
    all_records_ok = all(c["summary"]["record_ok"] for c in cohorts)
    http_records = [c["records"][0] for c in cohorts if c["transport"] == "http"]
    http_stage_telemetry_qualified = bool(http_records) and all(
        bool(r["gates"].get("full_http_stages_observed")) and bool(r["gates"].get("record_ok"))
        for r in http_records
    )
    suite_ok = (
        bool(sep_check["ok"])
        and all_records_ok
        and (http_cap_scaling_ok if has_http else True)
        and len(cohorts) == len(transports) * len(caps) * len(fixtures)
    )
    if not has_http:
        qual_level = "pipe_phase_only" if suite_ok else "failed"
    elif suite_ok and http_stage_telemetry_qualified:
        qual_level = "full"
    elif suite_ok and not require_http_stage_telemetry:
        qual_level = "smoke_unqualified_http_telemetry"
    else:
        qual_level = "failed"
    return {
        "suite": "B_795_per_cap_and_content",
        "uses_synthetic_mock": _client_uses_synthetic_mock(client),
        "ok": suite_ok,
        "qualification_level": qual_level,
        "require_http_stage_telemetry": require_http_stage_telemetry,
        "http_stage_telemetry_qualified": http_stage_telemetry_qualified,
        "all_records_ok": all_records_ok,
        "http_cap_scaling_ok": http_cap_scaling_ok,
        "cohort_separation": sep_check,
        "cohorts": cohorts,
    }


def combine_suite_b_results(
    pipe_res: dict[str, Any],
    http_res: dict[str, Any],
    *,
    require_http_stage_telemetry: bool = True,
) -> dict[str, Any]:
    """Merge sequential pipe-phase and HTTP-phase Suite B runs into one canonical #795 report."""
    cohorts = list(pipe_res.get("cohorts") or []) + list(http_res.get("cohorts") or [])
    sep_check = verify_cohort_separation(cohorts)
    all_records_ok = bool(cohorts) and all(bool((c.get("summary") or {}).get("record_ok")) for c in cohorts)
    http_stage_telemetry_qualified = bool(http_res.get("http_stage_telemetry_qualified", False))
    http_cap_scaling_ok = bool(http_res.get("http_cap_scaling_ok", False))
    suite_ok = (
        bool(pipe_res.get("ok"))
        and bool(http_res.get("ok"))
        and bool(sep_check["ok"])
        and all_records_ok
        and http_cap_scaling_ok
    )
    if suite_ok and http_stage_telemetry_qualified:
        qual_level = "full"
    elif suite_ok and not require_http_stage_telemetry:
        qual_level = "smoke_unqualified_http_telemetry"
    else:
        qual_level = "failed"
    return {
        "suite": "B_795_per_cap_and_content",
        "uses_synthetic_mock": bool(
            pipe_res.get("uses_synthetic_mock", False) or http_res.get("uses_synthetic_mock", False)
        ),
        "ok": suite_ok,
        "qualification_level": qual_level,
        "require_http_stage_telemetry": require_http_stage_telemetry,
        "http_stage_telemetry_qualified": http_stage_telemetry_qualified,
        "all_records_ok": all_records_ok,
        "http_cap_scaling_ok": http_cap_scaling_ok,
        "sequential_vram_phases": True,
        "cohort_separation": sep_check,
        "cohorts": cohorts,
    }


# ---------------------------------------------------------------------------
# Suite C: Wave 7 W75M5M 8-Frame 1080p screen_share_video 3-Policy Matrix
# ---------------------------------------------------------------------------


def _run_suite_c_live_engine(
    client: bv.EnginePipeClient,
    *,
    n_frames: int = 8,
    width: int = 1920,
    height: int = 1080,
    max_tokens: int = 16,
) -> dict[str, Any]:
    """Live Suite C: execute real 3-policy engine matrix (NEVER synthetic SHA embeddings).

    Runs all three cohorts against the real engine:
      1. `full` (cap=9, fresh keys -> cold encode)
      2. `exact_slice_cache` (cap=9, matched frame keys -> MUST observe real cache hits > 0
         and exact rows/chunks/token parity vs `full` on matched inputs!)
      3. `adaptive_overview` (cap=4, fresh keys -> reduced-slice adaptive cohort)

    A worker advertising `exact_slice_cache=1` without producing measured cache hits > 0 and
    matched-input parity FAILS CLOSED (`ok=False`).
    """
    seq = vf.generate_screen_share_sequence(width, height, n_frames=n_frames, seed=755)
    has_native_slice_cache = (
        client.capabilities.get("exact_slice_cache") == "1"
        or client.capabilities.get("video_slice_cache") == "1"
    )
    cohorts: list[dict[str, Any]] = []
    full_records: list[dict[str, Any]] = []
    exact_cache_records: list[dict[str, Any]] = []
    adaptive_records: list[dict[str, Any]] = []
    full_ref_by_frame: dict[int, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for f_idx, fx in enumerate(seq.frames):
            rgb_path = Path(tmpdir) / f"screen_f{f_idx}.rgb"
            rgb_path.write_bytes(fx.rgb_bytes)

            # 1. `full` cohort (cap=9, cold)
            full_key = _derive_cap_key(fx.sha256, 9, salt=7000 + f_idx * 20 + 9)
            t0 = time.perf_counter()
            img_full = client.register_image(full_key, fx.width, fx.height, rgb_path, max_slice_nums=9)
            prompt_full = _wrap_minicpmo_prompt_ids(client, img_full, f"Describe frame {f_idx} changes.")
            gen_full = _pipe_fed_and_gen(client, prompt_full, max_tokens=max_tokens, reset_first=True)
            wall_full = round((time.perf_counter() - t0) * 1000.0, 4)
            full_rec = {
                "frame_index": f_idx,
                "frame_seq": f_idx + 1,
                "width": fx.width,
                "height": fx.height,
                "frame_sha256": fx.sha256,
                "policy": "full",
                "scope": "fresh_full_detail",
                "opt_in_non_default": False,
                "lossless_full_detail": True,
                "max_slice_nums": 9,
                "cached": bool(img_full.get("cached", False)),
                "rows": img_full["rows"],
                "chunks": img_full["chunk_counts"],
                "engine_encode_ms": round(float(img_full["engine_encode_ms"]), 4),
                "wall_ms": wall_full,
                "committed_tokens": len(gen_full["token_ids"]),
                "token_ids": gen_full["token_ids"],
                "prediction_excerpt": gen_full["text"][:160],
            }
            full_records.append(full_rec)
            full_ref_by_frame[f_idx] = full_rec

            # 2. `exact_slice_cache` cohort (cap=9, opt-in Wave 7 lossless temporal slice cache)
            # Probe per-slice counters on frame 0 with a distinct key when engine advertises exact_slice_cache=1;
            # if the worker emits per-slice `slice_hits=`, run ALL frames on distinct keys to prove true per-slice
            # temporal reuse (zero whole-image shortcut!). Otherwise fall back honestly to matched-key repeat.
            t1 = time.perf_counter()
            if has_native_slice_cache:
                sc_probe_key = _derive_cap_key(fx.sha256, 9, salt=8000 + f_idx * 20 + 9)
                if f_idx == 0:
                    img_probe = client.register_image(
                        sc_probe_key, fx.width, fx.height, rgb_path, max_slice_nums=9, slice_cache=True
                    )
                    if isinstance(img_probe.get("slice_hits"), int):
                        use_per_slice_keys = True
                        img_cached = img_probe
                    else:
                        use_per_slice_keys = False
                        img_cached = client.register_image(
                            full_key, fx.width, fx.height, rgb_path, max_slice_nums=9, slice_cache=True
                        )
                elif use_per_slice_keys:
                    img_cached = client.register_image(
                        sc_probe_key, fx.width, fx.height, rgb_path, max_slice_nums=9, slice_cache=True
                    )
                else:
                    img_cached = client.register_image(
                        full_key, fx.width, fx.height, rgb_path, max_slice_nums=9, slice_cache=True
                    )
            else:
                use_per_slice_keys = False
                img_cached = client.register_image(full_key, fx.width, fx.height, rgb_path, max_slice_nums=9)
            prompt_cached = _wrap_minicpmo_prompt_ids(client, img_cached, f"Describe frame {f_idx} changes.")
            gen_cached = _pipe_fed_and_gen(client, prompt_cached, max_tokens=max_tokens, reset_first=True)
            wall_cached = round((time.perf_counter() - t1) * 1000.0, 4)
            is_hit = bool(img_cached.get("cached", False))
            rec_slice_hits = img_cached.get("slice_hits") if isinstance(img_cached.get("slice_hits"), int) else None
            rec_slice_misses = img_cached.get("slice_misses") if isinstance(img_cached.get("slice_misses"), int) else None
            rec_slice_cache_ms = img_cached.get("slice_cache_ms")
            parity_match = (
                img_cached["rows"] == img_full["rows"]
                and list(img_cached.get("chunk_counts") or []) == list(img_full.get("chunk_counts") or [])
                and gen_cached["token_ids"] == gen_full["token_ids"]
            )
            exact_cache_records.append({
                "frame_index": f_idx,
                "frame_seq": f_idx + 1,
                "width": fx.width,
                "height": fx.height,
                "frame_sha256": fx.sha256,
                "policy": "exact_slice_cache",
                "scope": "cached",
                "opt_in_non_default": True,
                "lossless_full_detail": True,
                "max_slice_nums": 9,
                "cached": is_hit,
                "slice_hits": rec_slice_hits,
                "slice_misses": rec_slice_misses,
                "slice_cache_ms": rec_slice_cache_ms,
                "rows": img_cached["rows"],
                "chunks": img_cached["chunk_counts"],
                "parity_vs_full": parity_match,
                "engine_encode_ms": round(float(img_cached["engine_encode_ms"]), 4),
                "wall_ms": wall_cached,
                "committed_tokens": len(gen_cached["token_ids"]),
                "prediction_excerpt": gen_cached["text"][:160],
            })

            # 3. `adaptive_overview` cohort (opt-in: max_slice_nums=1 overview + periodic cap=9 keyframes + on-demand HD)
            is_periodic_kf = (f_idx % 4 == 0)
            is_ondemand_hd = (n_frames >= 3 and f_idx == min(6, n_frames - 1) and not is_periodic_kf)
            adap_cap = 9 if (is_periodic_kf or is_ondemand_hd) else 1
            adap_hd_reason = "periodic_keyframe" if is_periodic_kf else ("on_demand_hd" if is_ondemand_hd else "")
            adap_key = _derive_cap_key(fx.sha256, adap_cap, salt=7000 + f_idx * 20 + adap_cap)
            t2 = time.perf_counter()
            img_adap = client.register_image(adap_key, fx.width, fx.height, rgb_path, max_slice_nums=adap_cap)
            prompt_adap = _wrap_minicpmo_prompt_ids(client, img_adap, f"Describe frame {f_idx} changes.")
            gen_adap = _pipe_fed_and_gen(client, prompt_adap, max_tokens=max_tokens, reset_first=True)
            wall_adap = round((time.perf_counter() - t2) * 1000.0, 4)
            adaptive_records.append({
                "frame_index": f_idx,
                "frame_seq": f_idx + 1,
                "width": fx.width,
                "height": fx.height,
                "frame_sha256": fx.sha256,
                "policy": "adaptive_overview",
                "scope": "adaptive",
                "opt_in_non_default": True,
                "lossless_full_detail": False,
                "max_slice_nums": adap_cap,
                "is_hd_frame": bool(adap_cap == 9),
                "hd_reason": adap_hd_reason,
                "cached": bool(img_adap.get("cached", False)),
                "rows": img_adap["rows"],
                "chunks": img_adap["chunk_counts"],
                "engine_encode_ms": round(float(img_adap["engine_encode_ms"]), 4),
                "wall_ms": wall_adap,
                "committed_tokens": len(gen_adap["token_ids"]),
                "prediction_excerpt": gen_adap["text"][:160],
            })

    full_hits = sum(1 for r in full_records if r["cached"])
    per_slice_counters_seen = bool(exact_cache_records) and all(
        isinstance(r.get("slice_hits"), int) for r in exact_cache_records
    )
    if per_slice_counters_seen:
        exact_hits = sum(int(r["slice_hits"]) for r in exact_cache_records)
        exact_misses = sum(
            int(r["slice_misses"]) if isinstance(r.get("slice_misses"), int) else 0
            for r in exact_cache_records
        )
        cache_granularity = "per_slice_temporal"
    else:
        exact_hits = sum(1 for r in exact_cache_records if r["cached"])
        exact_misses = len(exact_cache_records) - exact_hits
        cache_granularity = "whole_image_key_repeat"
    exact_parity_all = bool(exact_cache_records) and all(r["parity_vs_full"] for r in exact_cache_records)
    adap_hits = sum(1 for r in adaptive_records if r["cached"])

    cohorts.append({
        "cohort_id": "video_1080p_8f:full:fresh_full_detail",
        "policy": "full",
        "scope": "fresh_full_detail",
        "opt_in_non_default": False,
        "lossless_full_detail": True,
        "summary": {
            "n_frames": len(full_records),
            "total_cache_hits": full_hits,
            "total_cache_misses": len(full_records) - full_hits,
            "steady_state_hit_rate": round(full_hits / max(1, len(full_records)), 4),
            "memcmp_parity_vs_full_all_frames": True,
            "mean_frame_ms": round(statistics.mean(r["wall_ms"] for r in full_records), 4),
        },
        "records": full_records,
    })
    cohorts.append({
        "cohort_id": "video_1080p_8f:exact_slice_cache:cached",
        "policy": "exact_slice_cache",
        "scope": "cached",
        "opt_in_non_default": True,
        "lossless_full_detail": True,
        "cache_granularity": cache_granularity,
        "parity_basis": "rows_chunks_token_ids",
        "summary": {
            "n_frames": len(exact_cache_records),
            "total_cache_hits": exact_hits,
            "total_cache_misses": exact_misses,
            "steady_state_hit_rate": round(exact_hits / max(1, exact_hits + exact_misses), 4),
            "memcmp_parity_vs_full_all_frames": None,
            "rows_chunks_token_parity_vs_full": exact_parity_all if exact_hits > 0 else False,
            "mean_frame_ms": round(statistics.mean(r["wall_ms"] for r in exact_cache_records), 4),
        },
        "records": exact_cache_records,
    })
    cohorts.append({
        "cohort_id": "video_1080p_8f:adaptive_overview:adaptive",
        "policy": "adaptive_overview",
        "scope": "adaptive",
        "opt_in_non_default": True,
        "lossless_full_detail": False,
        "summary": {
            "n_frames": len(adaptive_records),
            "overview_frames": sum(1 for r in adaptive_records if r["max_slice_nums"] == 1),
            "hd_keyframe_frames": sum(1 for r in adaptive_records if r["max_slice_nums"] == 9),
            "total_cache_hits": adap_hits,
            "total_cache_misses": len(adaptive_records) - adap_hits,
            "steady_state_hit_rate": round(adap_hits / max(1, len(adaptive_records)), 4),
            "memcmp_parity_vs_full_all_frames": None,
            "mean_frame_ms": round(statistics.mean(r["wall_ms"] for r in adaptive_records), 4),
        },
        "records": adaptive_records,
    })

    sep_check = verify_cohort_separation(cohorts)
    native_slice_cache_verified = bool(
        has_native_slice_cache
        and exact_hits > 0
        and exact_parity_all
        and full_hits == 0
    )
    per_slice_cache_verified = bool(native_slice_cache_verified and per_slice_counters_seen)
    unsupported_reason = None
    if not has_native_slice_cache:
        unsupported_reason = (
            "live engine lacks native exact_slice_cache/video_slice_cache capability; "
            "refusing to substitute synthetic SHA embeddings in live mode"
        )
    elif exact_hits == 0:
        unsupported_reason = (
            "live engine advertised exact_slice_cache/video_slice_cache capability marker "
            "but produced 0 measured cache hits on matched exact-cache inputs"
        )
    elif not exact_parity_all:
        unsupported_reason = (
            "live exact_slice_cache cohort failed rows/chunks/output parity against full cohort"
        )
    elif full_hits > 0:
        unsupported_reason = (
            f"live full cohort observed unexpected cache hits ({full_hits}) on fresh keys"
        )
    return {
        "suite": "C_w75m5m_video_3policy_matrix",
        "mode": "live_engine",
        "uses_synthetic_mock": False,
        "cache_granularity": cache_granularity,
        "parity_basis": "rows_chunks_token_ids",
        "per_slice_cache_verified": per_slice_cache_verified,
        "native_slice_cache_supported": has_native_slice_cache,
        "native_slice_cache_verified": native_slice_cache_verified,
        "exact_cache_measured_hits": exact_hits,
        "exact_cache_measured_misses": exact_misses,
        "exact_cache_parity_ok": exact_parity_all,
        "unsupported_reason": unsupported_reason,
        "ok": bool(sep_check["ok"] and len(cohorts) == 3 and native_slice_cache_verified),
        "resolution": f"{width}x{height}",
        "n_frames": n_frames,
        "mixed_scope_conflation_rejected": True,
        "cohort_separation": sep_check,
        "cohorts": cohorts,
    }


def run_suite_c_w75m5m_video_matrix(
    *,
    n_frames: int = 8,
    width: int = 1920,
    height: int = 1080,
    client: bv.EnginePipeClient | None = None,
    allow_synthetic_mock: bool = True,
    max_tokens: int = 16,
) -> dict[str, Any]:
    """Run 8-frame 1080p screen_share_video across 3 strictly non-mixed policy cohorts.

    When `client` is provided (live mode), executes real engine calls and NEVER computes
    synthetic SHA embeddings. When `client` is None, requires `allow_synthetic_mock=True`
    (offline policy-contract verification only) and labels `uses_synthetic_mock=True`.
    """
    if client is not None:
        return _run_suite_c_live_engine(
            client, n_frames=n_frames, width=width, height=height, max_tokens=max_tokens
        )
    if not allow_synthetic_mock:
        raise ValueError(
            "Live Suite C requires a real EnginePipeClient; synthetic SHA policy mock is forbidden in live mode"
        )

    seq = vf.generate_screen_share_sequence(width, height, n_frames=n_frames, seed=755)
    policy_specs: tuple[tuple[str, ovp.VideoPolicy, str, bool, bool, int], ...] = (
        ("full", ovp.VideoPolicy.FULL, "fresh_full_detail", False, True, 9),
        ("exact_slice_cache", ovp.VideoPolicy.EXACT_SLICE_CACHE, "cached", True, True, 9),
        ("adaptive_overview", ovp.VideoPolicy.ADAPTIVE, "adaptive", True, False, 4),
    )

    cohorts: list[dict[str, Any]] = []
    full_slice_digests_by_frame: dict[int, list[str]] = {}

    for label, policy_enum, scope_label, opt_in, lossless_full, max_slices in policy_specs:
        cfg = ovp.OmniVideoPolicyConfig(
            policy=policy_enum,
            full_max_slice_nums=max_slices,
            overview_max_slice_nums=1,
            max_pending_frames=n_frames,
            cache_max_entries=128,
            cache_max_bytes=64 * 1024 * 1024,
        )
        sid = f"w75m5m_suite_c_{label}"

        def _make_callbacks(session_id: str) -> tuple[ovp.OmniVideoCallbacks, dict[int, list[str]]]:
            slice_digests: dict[int, list[str]] = {}

            def _encode_slices(
                batch_slices: list[ovp.VideoSlice],
                decision: ovp.FrameScheduleDecision,
            ) -> list[dict[str, Any]]:
                out = []
                for sl in batch_slices:
                    # Deterministic lossless embedding fingerprint bound to exact slice RGB bytes
                    emb_digest = hashlib.sha256(b"vit_exact_v1:" + bytes(sl.rgb_bytes)).hexdigest()
                    out.append({
                        "session_id": session_id,
                        "slice_id": f"{session_id}:f{decision.frame_seq}:s{sl.slice_index}",
                        "slice_index": sl.slice_index,
                        "pixel_sha256": sl.pixel_sha256,
                        "embedding_sha256": emb_digest,
                        "width": sl.width,
                        "height": sl.height,
                    })
                return out

            def _prefill_chunk(
                chunk_idx: int,
                chunk_tokens: int,
                embeddings: list[Any],
                decision: ovp.FrameScheduleDecision,
            ) -> dict[str, Any]:
                digests = [str(e["embedding_sha256"]) for e in embeddings if isinstance(e, dict) and "embedding_sha256" in e]
                slice_digests.setdefault(decision.frame_seq, []).extend(digests)
                return {
                    "session_id": session_id,
                    "frame_id": f"{session_id}_f{decision.frame_seq}",
                    "image_id": f"img_{session_id}_{decision.frame_seq}",
                    "committed_tokens": chunk_tokens,
                    "slice_ids": [str(e["slice_id"]) for e in embeddings if isinstance(e, dict) and "slice_id" in e],
                    "metadata": {"chunk_idx": chunk_idx, "policy": decision.policy},
                }

            return (
                ovp.OmniVideoCallbacks(
                    encode_slices=_encode_slices,
                    prefill_chunk=_prefill_chunk,
                    session_id=session_id,
                ),
                slice_digests,
            )

        cbs, digests_by_frame = _make_callbacks(sid)
        sess = ovp.OmniVideoStreamSession(sid, config=cfg, callbacks=cbs)
        decisions: list[ovp.FrameScheduleDecision] = []
        frame_records: list[dict[str, Any]] = []
        total_hits = 0
        total_misses = 0
        steady_hits = 0
        steady_misses = 0
        memcmp_parity_all = True

        try:
            for f_idx, fx in enumerate(seq.frames):
                t0 = time.perf_counter()
                sess.append_frame(fx.width, fx.height, fx.rgb_bytes, timestamp_ms=100 * (f_idx + 1))
                frame_obj = sess.drain_next_frame(timeout_s=1.0)
                assert frame_obj is not None
                proc = sess.process_frame(frame_obj)
                wall_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
                dec = proc.decision
                decisions.append(dec)
                hits = int(proc.cached_slices)
                misses = int(proc.encoded_slices)
                total_hits += hits
                total_misses += misses
                if f_idx >= 1:
                    steady_hits += hits
                    steady_misses += misses

                # Extract ordered embedding hashes across all slices of this frame
                embs = digests_by_frame.get(dec.frame_seq, [])
                if label == "full":
                    full_slice_digests_by_frame[f_idx] = list(embs)
                    parity_ok: bool | None = True
                elif label == "exact_slice_cache":
                    ref_embs = full_slice_digests_by_frame.get(f_idx, [])
                    parity_ok = (len(embs) == len(ref_embs)) and (embs == ref_embs)
                    if not parity_ok:
                        memcmp_parity_all = False
                else:
                    parity_ok = None

                frame_records.append({
                    "frame_index": f_idx,
                    "frame_seq": dec.frame_seq,
                    "width": fx.width,
                    "height": fx.height,
                    "frame_sha256": fx.sha256,
                    "policy": label,
                    "scope": scope_label,
                    "decision_scope": dec.scope_label,
                    "opt_in_non_default": opt_in,
                    "lossless_full_detail": lossless_full,
                    "max_slice_nums": dec.max_slice_nums,
                    "slice_count": len(embs),
                    "cache_hits": hits,
                    "cache_misses": misses,
                    "wall_ms": round(wall_ms, 4),
                    "memcmp_parity_vs_full": parity_ok,
                    "committed_tokens": proc.committed_tokens,
                })
        finally:
            sess.close()

        # Verify omni_vision_policy native scope-conflation guard accepts this single cohort
        ovp.validate_no_scope_conflation(decisions)
        steady_denom = steady_hits + steady_misses
        cohorts.append({
            "cohort_id": f"video_1080p_8f:{label}:{scope_label}",
            "policy": label,
            "scope": scope_label,
            "opt_in_non_default": opt_in,
            "lossless_full_detail": lossless_full,
            "summary": {
                "n_frames": len(frame_records),
                "total_cache_hits": total_hits,
                "total_cache_misses": total_misses,
                "steady_state_hit_rate": round(steady_hits / steady_denom, 4) if steady_denom else 0.0,
                "memcmp_parity_vs_full_all_frames": memcmp_parity_all if lossless_full else None,
                "mean_frame_ms": round(statistics.mean(r["wall_ms"] for r in frame_records), 4),
            },
            "records": frame_records,
            "_decisions": decisions,
        })

    # Verify BOTH #790 guards fail closed:
    # (1) ovp.validate_no_scope_conflation rejects a cached decision mislabeled fresh_full_detail
    # (2) verify_cohort_separation rejects merging full + exact_slice_cache or full + adaptive_overview
    mislabeled_rejected = False
    try:
        bad_dec = dict(cohorts[1]["_decisions"][-1].to_dict(), is_fresh_full_detail=True)
        ovp.validate_no_scope_conflation([bad_dec])
    except (ValueError, ovp.OmniVideoError):
        mislabeled_rejected = True
    mixed_cache_rejected = False
    try:
        verify_cohort_separation([
            {
                "cohort_id": "illegal_mixed_cache",
                "policy": "full",
                "scope": "fresh_full_detail",
                "records": cohorts[0]["records"][:1] + cohorts[1]["records"][:1],
            }
        ])
    except ValueError:
        mixed_cache_rejected = True
    mixed_adaptive_rejected = False
    try:
        verify_cohort_separation([
            {
                "cohort_id": "illegal_mixed_adaptive",
                "policy": "full",
                "scope": "fresh_full_detail",
                "records": cohorts[0]["records"][:1] + cohorts[2]["records"][:1],
            }
        ])
    except ValueError:
        mixed_adaptive_rejected = True
    mixed_rejected = mislabeled_rejected and mixed_cache_rejected and mixed_adaptive_rejected

    for c in cohorts:
        c.pop("_decisions", None)

    sep_check = verify_cohort_separation(cohorts)
    cache_sum = cohorts[1]["summary"]
    suite_ok = (
        sep_check["ok"]
        and mixed_rejected
        and cache_sum["total_cache_hits"] > 0
        and cache_sum["memcmp_parity_vs_full_all_frames"] is True
        and cohorts[2]["opt_in_non_default"] is True
        and cohorts[2]["lossless_full_detail"] is False
    )
    return {
        "suite": "C_w75m5m_video_3policy_matrix",
        "mode": "offline_policy_mock",
        "uses_synthetic_mock": True,
        "ok": suite_ok,
        "resolution": f"{width}x{height}",
        "n_frames": n_frames,
        "mixed_scope_conflation_rejected": mixed_rejected,
        "cohort_separation": sep_check,
        "cohorts": cohorts,
    }


# ---------------------------------------------------------------------------
# Suite D: #796 / Wave 7 Live /v1/realtime WebSocket MiniCpmOEngineVideoAdapter Gate
# ---------------------------------------------------------------------------


def _extract_ws_response_text(events: list[dict[str, Any]], done_event: dict[str, Any]) -> str:
    parts: list[str] = []
    for ev in events:
        if ev.get("type") in ("response.text.delta", "response.output_text.delta") and isinstance(ev.get("delta"), str):
            parts.append(ev["delta"])
    if parts:
        return "".join(parts)
    resp = done_event.get("response") or {}
    for item in resp.get("output") or []:
        for content in item.get("content") or []:
            txt = content.get("text") or content.get("transcript")
            if isinstance(txt, str) and txt:
                parts.append(txt)
    return "".join(parts)


def _extract_video_prompt_telemetry(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Extract the server-emitted `arcane.video_prompt` telemetry dict preceding `response.done`, if any."""
    for ev in reversed(events):
        if ev.get("type") == "arcane.video_prompt" and isinstance(ev.get("video_prompt"), dict):
            return dict(ev["video_prompt"])
    return None


def run_suite_d_796_realtime_ws(
    *,
    server_url: str | None = None,
    allow_offline_stub: bool = True,
    engine_inspector: Any = None,
) -> dict[str, Any]:
    """Verify real /v1/realtime WebSocket MiniCpmOEngineVideoAdapter behavior (#796 / Wave 7).

    In live mode (`server_url` supplied), executes a full multi-frame /v1/realtime protocol
    qualification (never a 1-frame smoke):
      1. Ordered multi-frame timestamps + real adapter IDs + committed multi-turn continuity
      2. Stale-frame / multi-frame burst ordering without protocol errors
      3. Response cancellation + post-cancel recovery
      4. session_reset_epoch isolation (`input_video_buffer.clear` -> clean text-only turn)
      5. Audio interleave + multi-frame cache turnover (fresh distinct frames + PCM16 audio)

    In offline mode (`server_url=None`, strictly allowed only when `allow_offline_stub=True`),
    runs the in-process universal_server.py + AudioPriorityGate verification and marks
    `uses_synthetic_mock=True`.
    """
    if server_url is None and not allow_offline_stub:
        raise ValueError(
            "--server-url is required for live Suite D /v1/realtime qualification (offline stub forbidden in live mode)"
        )

    if server_url is not None:
        parsed = urlsplit(server_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_url = f"{ws_scheme}://{parsed.netloc}/v1/realtime"
        frames = [vf.generate_ocr_ui_frame(448, 448, seed=7960 + i) for i in range(8)]
        b64s = [base64.b64encode(f.rgb_bytes).decode("ascii") for f in frames]
        live_checks: dict[str, Any] = {}
        with ws.ws_connect(ws_url, protocols=("realtime",), timeout=20.0) as cli:
            created_ev, _ = _ws_recv_until(cli, {"session.created"})
            session_modalities = list((created_ev.get("session") or {}).get("modalities") or [])
            has_audio_stt = "audio" in session_modalities

            # Check 1: Ordered multi-frame timestamps + real adapter IDs + 2 committed turns
            cli.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": frames[0].width, "height": frames[0].height,
                "timestamp_ms": 100, "rgb_base64": b64s[0],
            }))
            proc1, _ = _ws_recv_until(cli, {"input_video_buffer.processed"})
            rcpt1 = proc1.get("commit_receipt") or {}
            meta1 = rcpt1.get("metadata") or {}

            cli.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": frames[1].width, "height": frames[1].height,
                "timestamp_ms": 200, "rgb_base64": b64s[1],
            }))
            proc2, _ = _ws_recv_until(cli, {"input_video_buffer.processed"})
            rcpt2 = proc2.get("commit_receipt") or {}
            meta2 = rcpt2.get("metadata") or {}

            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Summarize frame 2."}]},
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            done1, evs1 = _ws_recv_until(cli, {"response.done"})
            status1 = (done1.get("response") or {}).get("status")
            text1 = _extract_ws_response_text(evs1, done1)

            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Follow-up turn on frame 2."}]},
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            done2, evs2 = _ws_recv_until(cli, {"response.done"})
            status2 = (done2.get("response") or {}).get("status")
            text2 = _extract_ws_response_text(evs2, done2)

            ids_real = (
                isinstance(meta1.get("first_id"), int)
                and int(meta1.get("total_rows") or 0) > 0
                and isinstance(meta2.get("first_id"), int)
                and int(meta2.get("total_rows") or 0) > 0
                and meta2["first_id"] != meta1["first_id"]
                and bool(rcpt1.get("frame_id"))
                and bool(rcpt2.get("frame_id"))
                and bool(rcpt1.get("image_id"))
                and bool(rcpt2.get("image_id"))
            )
            seq_ordered = (
                isinstance(rcpt1.get("frame_seq"), int)
                and isinstance(rcpt2.get("frame_seq"), int)
                and rcpt1["frame_seq"] < rcpt2["frame_seq"]
            )
            consumed_registered_ids_ok: bool | None = None
            vpt1 = _extract_video_prompt_telemetry(evs1)
            vpt2 = _extract_video_prompt_telemetry(evs2)
            f2_id = meta2.get("first_id")
            if engine_inspector is not None and hasattr(engine_inspector, "fed_prompts"):
                fed_recent = list(engine_inspector.fed_prompts[-2:])
                consumed_registered_ids_ok = bool(fed_recent) and any(
                    isinstance(f2_id, int) and f2_id in prompt for prompt in fed_recent
                )
            elif vpt1 is not None or vpt2 is not None:
                vpts = [v for v in (vpt1, vpt2) if isinstance(v, dict)]
                consumed_registered_ids_ok = bool(vpts) and any(
                    isinstance(f2_id, int)
                    and isinstance(v.get("registered_first_ids"), list)
                    and f2_id in v["registered_first_ids"]
                    and isinstance(v.get("active_vision_row_count"), int)
                    and v["active_vision_row_count"] > 0
                    for v in vpts
                )
            live_checks["ordered_frames_and_real_adapter_prefill"] = {
                "ok": (
                    ids_real
                    and seq_ordered
                    and (consumed_registered_ids_ok is not False)
                    and status1 == "completed"
                    and status2 == "completed"
                    and bool(text1.strip())
                    and bool(text2.strip())
                ),
                "frame1_seq": rcpt1.get("frame_seq"),
                "frame2_seq": rcpt2.get("frame_seq"),
                "frame1_first_id": meta1.get("first_id"),
                "frame2_first_id": meta2.get("first_id"),
                "frame2_total_rows": meta2.get("total_rows"),
                "consumed_registered_ids_ok": consumed_registered_ids_ok,
                "video_prompt_telemetry_turn1": vpt1,
                "video_prompt_telemetry_turn2": vpt2,
                "turn1_status": status1,
                "turn2_status": status2,
            }

            # Check 2: Multi-frame burst ordering / stale-frame backpressure over live wire
            burst_seqs: list[int] = []
            burst_errors: list[str] = []
            for idx, ts_ms in ((2, 300), (3, 400), (4, 500)):
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": frames[idx].width, "height": frames[idx].height,
                    "timestamp_ms": ts_ms, "rgb_base64": b64s[idx],
                }))
            # Drain until we receive processed confirmation for the final burst timestamp or 3 processed events
            processed_count = 0
            while processed_count < 3:
                ev, seen_ev = _ws_recv_until(cli, {"input_video_buffer.processed", "error"})
                for s_ev in seen_ev:
                    if s_ev.get("type") == "error":
                        burst_errors.append(str(s_ev))
                if ev.get("type") == "error":
                    break
                rc = ev.get("commit_receipt") or {}
                if isinstance(rc.get("frame_seq"), int):
                    burst_seqs.append(rc["frame_seq"])
                processed_count += 1
                if (ev.get("dropped_stale") or 0) > 0 and processed_count >= 1:
                    break
            live_checks["drop_stale_frame_backpressure"] = {
                "ok": (
                    len(burst_errors) == 0
                    and len(burst_seqs) >= 1
                    and burst_seqs == sorted(burst_seqs)
                    and burst_seqs[-1] > int(rcpt2.get("frame_seq") or 0)
                ),
                "burst_frame_seqs": burst_seqs,
                "error_count": len(burst_errors),
            }

            # Check 3: Response cancellation + post-cancel recovery
            # STRICT #796 rule: NEVER accept `status == 'completed'` as proof of cancellation!
            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{
                        "type": "input_text",
                        "text": "Write a detailed 20-item numbered list (__CANCEL_PROBE__) of every visible panel.",
                    }],
                },
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            _ws_recv_until(cli, {"response.created"})
            cli.send(json.dumps({"type": "response.cancel"}))
            done_cancel, _ = _ws_recv_until(cli, {"response.done"})
            cancel_resp = done_cancel.get("response") or {}
            cancel_status = cancel_resp.get("status")
            cancel_details = cancel_resp.get("status_details") or {}
            cancel_verified = (
                cancel_status == "cancelled"
                and (not cancel_details or cancel_details.get("type") == "cancelled")
            )

            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Confirm post-cancel recovery."}]},
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            done_after_cancel, _ = _ws_recv_until(cli, {"response.done"})
            after_cancel_status = (done_after_cancel.get("response") or {}).get("status")
            live_checks["response_cancellation_and_recovery"] = {
                "ok": bool(cancel_verified and after_cancel_status == "completed"),
                "cancel_verified": cancel_verified,
                "cancel_turn_status": cancel_status,
                "cancel_status_details": cancel_details,
                "recovery_turn_status": after_cancel_status,
            }

            # Check 4: True session_reset_epoch isolation (`input_video_buffer.reset` -> clean text-only turn,
            # verifying zero pre-reset picture row leakage into the post-reset prompt!)
            fed_before_reset = (
                len(engine_inspector.fed_prompts)
                if engine_inspector is not None and hasattr(engine_inspector, "fed_prompts")
                else 0
            )
            cli.send(json.dumps({"type": "input_video_buffer.reset"}))
            reset_ev, _ = _ws_recv_until(cli, {"input_video_buffer.reset"})
            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Text-only turn after full video reset."}]},
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            done_reset, evs_reset = _ws_recv_until(cli, {"response.done"})
            reset_status = (done_reset.get("response") or {}).get("status")
            vpt_reset = _extract_video_prompt_telemetry(evs_reset)
            negative_leakage_ok: bool | None = None
            if engine_inspector is not None and hasattr(engine_inspector, "fed_prompts"):
                post_reset_prompts = list(engine_inspector.fed_prompts[fed_before_reset:])
                negative_leakage_ok = bool(post_reset_prompts) and all(
                    all(tid < 300000 for tid in prompt) for prompt in post_reset_prompts
                )
            elif vpt_reset is not None:
                negative_leakage_ok = (
                    vpt_reset.get("has_any_vision_row_ids") is False
                    and vpt_reset.get("seen_vision_row_count") == 0
                    and vpt_reset.get("active_vision_row_count") == 0
                    and vpt_reset.get("registered_first_ids") == []
                    and isinstance(vpt_reset.get("prompt_len"), int)
                    and vpt_reset["prompt_len"] > 0
                )
            reset_isolation_verified = bool(
                reset_ev.get("type") == "input_video_buffer.reset"
                and isinstance(reset_ev.get("cancel_epoch"), int)
                and reset_status == "completed"
                and (negative_leakage_ok is not False)
            )
            live_checks["session_reset_epoch_isolation"] = {
                "ok": reset_isolation_verified,
                "reset_event_received": reset_ev.get("type") == "input_video_buffer.reset",
                "reset_cancel_epoch": reset_ev.get("cancel_epoch"),
                "post_reset_response_status": reset_status,
                "negative_leakage_ok": negative_leakage_ok,
                "video_prompt_telemetry_post_reset": vpt_reset,
            }

            # Check 5: Multi-frame cache turnover + audio buffer interleave (when --voice-server audio is active)
            pcm_b64 = base64.b64encode(b"\x00\x00" * 480).decode("ascii")
            turnover_ids: list[int] = []
            for idx, ts_ms in ((5, 600), (6, 700), (7, 800)):
                if has_audio_stt:
                    cli.send(json.dumps({"type": "input_audio_buffer.append", "audio": pcm_b64}))
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": frames[idx].width, "height": frames[idx].height,
                    "timestamp_ms": ts_ms, "rgb_base64": b64s[idx],
                }))
                p_ev, _ = _ws_recv_until(cli, {"input_video_buffer.processed"})
                pm = (p_ev.get("commit_receipt") or {}).get("metadata") or {}
                if isinstance(pm.get("first_id"), int):
                    turnover_ids.append(pm["first_id"])
            if has_audio_stt:
                cli.send(json.dumps({"type": "input_audio_buffer.clear"}))
            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Summarize latest frame after turnover."}]},
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            done_turn, _ = _ws_recv_until(cli, {"response.done"})
            turn_status = (done_turn.get("response") or {}).get("status")
            live_checks["audio_interleave_and_cache_turnover"] = {
                "ok": (
                    len(turnover_ids) == 3
                    and len(set(turnover_ids)) == 3
                    and turn_status == "completed"
                ),
                "audio_interleave_active": has_audio_stt,
                "turnover_first_ids": turnover_ids,
                "post_turnover_status": turn_status,
            }

        prompt_id_proof_verified = bool(
            live_checks["ordered_frames_and_real_adapter_prefill"]["consumed_registered_ids_ok"] is True
            and live_checks["session_reset_epoch_isolation"]["negative_leakage_ok"] is True
        )
        return {
            "suite": "D_796_realtime_ws_adapter",
            "mode": "live_remote",
            "uses_synthetic_mock": False,
            "cancel_verified": bool(live_checks["response_cancellation_and_recovery"]["ok"]),
            "reset_isolation_verified": bool(live_checks["session_reset_epoch_isolation"]["ok"]),
            "prompt_id_proof_verified": prompt_id_proof_verified,
            "ok": all(v["ok"] for v in live_checks.values()),
            "checks": live_checks,
        }

    checks: dict[str, Any] = {}
    rgb_a = vf.generate_ocr_ui_frame(64, 64, seed=11).rgb_bytes
    rgb_b = vf.generate_ocr_ui_frame(64, 64, seed=22).rgb_bytes
    rgb_c = vf.generate_ocr_ui_frame(64, 64, seed=33).rgb_bytes
    b64_a = base64.b64encode(rgb_a).decode("ascii")
    b64_b = base64.b64encode(rgb_b).decode("ascii")
    b64_c = base64.b64encode(rgb_c).decode("ascii")

    # --- Check 1, 4, 5: Real /v1/realtime WebSocket ordered frames + epoch reset + worker eviction recovery ---
    tok = _OfflineMiniCpmOTokenizer()
    eng = _OfflinePoolEngine(
        worker_id="mco-w75m5m-rt-0",
        pid=9201,
        tok=tok,
        max_cache_pictures=2,  # 300 KiB byte budget: holds 2x 130 KiB frames, evicted by external I(C)+I(D)
    )
    created_adapters: list[us.MiniCpmOEngineVideoAdapter] = []

    def _adapter_factory(sid: str) -> ovp.OmniVideoCallbacks:
        ad = us.MiniCpmOEngineVideoAdapter(session_id=sid, engine=eng, tok=tok)
        created_adapters.append(ad)
        return ad.as_callbacks()

    httpd, th, addr, voice, _pool = _start_offline_universal_server(
        eng, omni_video_pipeline_factory=_adapter_factory
    )
    try:
        with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
            _ws_recv_until(cli, {"session.created"})

            # Check 1: Ordered timestamped frames -> real non-placeholder adapter registration & prefill
            cli.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 64, "height": 64, "timestamp_ms": 100, "rgb_base64": b64_a,
            }))
            proc1, _ = _ws_recv_until(cli, {"input_video_buffer.processed"})
            rcpt1 = proc1["commit_receipt"]
            meta1 = rcpt1["metadata"]

            cli.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 64, "height": 64, "timestamp_ms": 200, "rgb_base64": b64_b,
            }))
            proc2, _ = _ws_recv_until(cli, {"input_video_buffer.processed"})
            rcpt2 = proc2["commit_receipt"]
            meta2 = rcpt2["metadata"]

            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Inspect frame 2"}]},
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            done1, _ = _ws_recv_until(cli, {"response.done"})

            zero_placeholders = (
                isinstance(meta1.get("first_id"), int)
                and meta1["first_id"] >= 300000
                and int(meta1.get("total_rows") or 0) > 0
                and isinstance(meta2.get("first_id"), int)
                and meta2["first_id"] > meta1["first_id"]
                and bool(rcpt2.get("worker_id") == "mco-w75m5m-rt-0")
            )
            checks["ordered_frames_and_real_adapter_prefill"] = {
                "ok": (
                    zero_placeholders
                    and rcpt1["frame_seq"] < rcpt2["frame_seq"]
                    and done1["response"]["status"] == "completed"
                    and len(eng.fed_prompts) == 1
                    and eng.evicted_violations == []
                ),
                "frame1_seq": rcpt1["frame_seq"],
                "frame2_seq": rcpt2["frame_seq"],
                "frame1_first_id": meta1["first_id"],
                "frame2_first_id": meta2["first_id"],
                "zero_placeholder_embeddings": zero_placeholders,
                "response_status": done1["response"]["status"],
            }

            # Check 5: Worker LRU eviction recovery (evict frame1 & frame2 via external I(C)+I(D), then run turn!)
            old_fid = meta2["first_id"]
            rgb_d = vf.generate_ocr_ui_frame(64, 64, seed=44).rgb_bytes
            us._register_image(eng, (64, 64, rgb_c))
            us._register_image(eng, (64, 64, rgb_d))
            evicted_before_turn = old_fid in eng._evicted_ids
            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "After LRU eviction"}]},
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            done_evict, _ = _ws_recv_until(cli, {"response.done"})
            last_prompt = eng.fed_prompts[-1] if eng.fed_prompts else []
            fresh_ids = [tid for tid in last_prompt if tid >= 300000]
            recovered_fresh = bool(fresh_ids) and (old_fid not in fresh_ids) and all(
                tid in eng._resident_ids for tid in fresh_ids
            )
            checks["worker_eviction_recovery"] = {
                "ok": (
                    evicted_before_turn
                    and done_evict["response"]["status"] == "completed"
                    and recovered_fresh
                    and eng.evicted_violations == []
                ),
                "evicted_first_id": old_fid,
                "recovered_first_id": fresh_ids[0] if fresh_ids else None,
                "evicted_row_id_violations": len(eng.evicted_violations),
                "response_status": done_evict["response"]["status"],
            }

            # Check 4: session_reset_epoch isolation (clear video buffer -> monotonic epoch bump)
            pre_epoch = created_adapters[-1]._reset_epoch if created_adapters else 0
            cli.send(json.dumps({"type": "input_video_buffer.clear"}))
            _ws_recv_until(cli, {"input_video_buffer.cleared"})
            post_epoch = created_adapters[-1]._reset_epoch if created_adapters else 0
            cli.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Text-only after clear"}]},
            }))
            _ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
            cli.send(json.dumps({"type": "response.create"}))
            done_post_clear, _ = _ws_recv_until(cli, {"response.done"})
            post_clear_prompt = eng.fed_prompts[-1] if eng.fed_prompts else []
            leaked_vision_ids = [tid for tid in post_clear_prompt if tid >= 300000]
            checks["session_reset_epoch_isolation"] = {
                "ok": (
                    post_epoch > pre_epoch
                    and done_post_clear["response"]["status"] == "completed"
                    and len(leaked_vision_ids) == 0
                ),
                "pre_reset_epoch": pre_epoch,
                "post_reset_epoch": post_epoch,
                "leaked_vision_row_ids_after_clear": len(leaked_vision_ids),
            }
    finally:
        httpd.shutdown()
        th.join(timeout=3.0)
        httpd.server_close()
        voice.close()

    # --- Check 2 & 3: Drop-stale-frame backpressure + Audio/TTS priority yield (deterministic Event barriers) ---
    encode_started = threading.Event()
    encode_release = threading.Event()
    gate = ovp.AudioPriorityGate()
    processed_seqs: list[int] = []

    def _gated_encode(slices: list[ovp.VideoSlice], dec: ovp.FrameScheduleDecision) -> list[dict[str, Any]]:
        if dec.frame_seq == 1:
            encode_started.set()
            encode_release.wait(timeout=3.0)
        return [
            {
                "session_id": "w75m5m_bp_audio",
                "slice_id": f"s_{dec.frame_seq}_{sl.slice_index}",
                "pixel_sha256": sl.pixel_sha256,
            }
            for sl in slices
        ]

    def _gated_prefill(c_idx: int, c_tok: int, embs: list[Any], dec: ovp.FrameScheduleDecision) -> dict[str, Any]:
        processed_seqs.append(dec.frame_seq)
        return {
            "session_id": "w75m5m_bp_audio",
            "frame_id": f"f_{dec.frame_seq}",
            "image_id": f"i_{dec.frame_seq}",
            "committed_tokens": c_tok,
            "slice_ids": [e["slice_id"] for e in embs],
            "metadata": {"chunk_idx": c_idx},
        }

    bp_sess = ovp.OmniVideoStreamSession(
        "w75m5m_bp_audio",
        config=ovp.OmniVideoPolicyConfig(policy=ovp.VideoPolicy.FULL, max_pending_frames=1),
        callbacks=ovp.OmniVideoCallbacks(
            encode_slices=_gated_encode,
            prefill_chunk=_gated_prefill,
            session_id="w75m5m_bp_audio",
        ),
        audio_gate=gate,
    )
    try:
        # Frame 1 starts encoding and pauses on encode_release
        bp_sess.append_frame(64, 64, rgb_a, timestamp_ms=10)
        f1 = bp_sess.drain_next_frame(timeout_s=1.0)
        assert f1 is not None
        worker_t = threading.Thread(target=bp_sess.process_frame, args=(f1,), daemon=True)
        worker_t.start()
        assert encode_started.wait(timeout=3.0)

        # Enqueue frame 2 (fills max_pending_frames=1) then frame 3 -> frame 2 MUST be dropped stale!
        r2 = bp_sess.append_frame(64, 64, rgb_b, timestamp_ms=20)
        r3 = bp_sess.append_frame(64, 64, rgb_c, timestamp_ms=30)
        encode_release.set()
        worker_t.join(timeout=3.0)
        f_latest = bp_sess.drain_next_frame(timeout_s=1.0)
        assert f_latest is not None
        bp_sess.process_frame(f_latest)
        snap_bp = bp_sess.stats()
        checks["drop_stale_frame_backpressure"] = {
            "ok": (
                r2.dropped_stale == 0
                and r3.dropped_stale == 1
                and f_latest.frame_seq == 3
                and snap_bp["dropped_stale_frames"] >= 1
            ),
            "dropped_stale_on_frame3": r3.dropped_stale,
            "surviving_latest_seq": f_latest.frame_seq,
            "dropped_stale_frames": snap_bp["dropped_stale_frames"],
        }

        # Check 3: Hold AudioPriorityGate active (TTS playback) -> video frame MUST yield!
        audio_started = threading.Event()
        resumed = threading.Event()
        audio_result: dict[str, Any] = {}
        with gate.audio_priority_scope():
            bp_sess.append_frame(64, 64, rgb_a, timestamp_ms=40)
            f4 = bp_sess.drain_next_frame(timeout_s=1.0)
            assert f4 is not None

            def _run_while_audio() -> None:
                audio_started.set()
                proc4 = bp_sess.process_frame(f4)
                audio_result["vit_yields"] = proc4.vit_batch_yields
                audio_result["prefill_yields"] = proc4.prefill_chunk_yields
                audio_result["status"] = proc4.status
                resumed.set()

            th_a = threading.Thread(target=_run_while_audio, daemon=True)
            th_a.start()
            assert audio_started.wait(timeout=2.0)
            # Deterministically wait until video thread enters AudioPriorityGate.yield_for_audio
            deadline = time.monotonic() + 2.0
            while gate.total_yields == 0 and time.monotonic() < deadline:
                pass
            yields_observed = gate.total_yields
        # Releasing `with gate.audio_priority_scope()` immediately unblocks video processing!
        assert resumed.wait(timeout=3.0)
        th_a.join(timeout=3.0)
        checks["audio_tts_priority_yield"] = {
            "ok": (
                yields_observed >= 1
                and (audio_result.get("vit_yields", 0) + audio_result.get("prefill_yields", 0)) >= 1
                and audio_result.get("status") == ovp.VideoFrameStatus.COMMITTED.value
            ),
            "gate_total_yields": gate.total_yields,
            "vit_batch_yields": audio_result.get("vit_yields", 0),
            "prefill_chunk_yields": audio_result.get("prefill_yields", 0),
            "post_release_status": audio_result.get("status"),
        }
    finally:
        encode_release.set()
        bp_sess.close()

    return {
        "suite": "D_796_realtime_ws_adapter",
        "mode": "in_process_ws_realtime",
        "uses_synthetic_mock": True,
        "ok": all(v["ok"] for v in checks.values()),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Markdown Report Formatter
# ---------------------------------------------------------------------------


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a clean, cohort-separated, auditor-ready Markdown qualification report."""
    lines: list[str] = [
        "# MiniCPM-o 5.5 Wave 7 (`W75M5M`) + `#795`/`#796`/`#797` E2E Qualification Report",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **Mode:** `{report['mode']}`",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Overall Verdict:** **{'PASS' if report['ok'] else 'FAIL'}**",
        "",
    ]

    suites = report.get("suites") or {}
    if "A" in suites:
        sa = suites["A"]
        lines.extend([
            "## Suite A — `#797` Live Protocol Gate (`pipe_I` & `pipe_IS` SHM)",
            "",
            "| Transport | `9->1` Rejected | `1->9` Rejected | `cap=1` Rows | `cap=4` Rows | `cap=9` Rows | Multi-Turn OK | Verdict |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for tr, row in (sa.get("transports") or {}).items():
            dc = row["distinct_caps"]
            mt_ok = all(dc[k]["multiturn_continuation_ok"] for k in ("cap1", "cap4", "cap9"))
            lines.append(
                f"| `{tr}` | `{row['forward_9_to_1']['rejected']}` | `{row['reverse_1_to_9']['rejected']}` "
                f"| `{dc['cap1']['observed_rows']}` | `{dc['cap4']['observed_rows']}` | `{dc['cap9']['observed_rows']}` "
                f"| `{mt_ok}` | **{'PASS' if row['ok'] else 'FAIL'}** |"
            )
        lines.append("")

    if "B" in suites:
        sb = suites["B"]
        lines.extend([
            "## Suite B — `#795` Comparable Per-Cap `I` / `IS` / HTTP + Content Score Gate (`#790` Non-Mixed Cohorts)",
            "",
            "| Cohort ID | Scope | `vit_only_fps` | `engine_encode_fps` | `raw_frame_e2e_fed_fps` | `ttft_ms` | `committed_turn_done_fps` | Strict Recall | ws+CI Recall |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for c in sb.get("cohorts") or []:
            s = c["summary"]
            lines.append(
                f"| `{c['cohort_id']}` | `{c['scope']}` | `{s['vit_only_fps']}` | `{s.get('engine_encode_fps')}` "
                f"| `{s['raw_frame_e2e_fed_fps']}` | `{s['ttft_ms']}` | `{s['committed_turn_done_fps']}` "
                f"| `{s['strict_exact_recall']}` | `{s['ws_ci_recall']}` |"
            )
        lines.append("")

    if "C" in suites:
        sc = suites["C"]
        lines.extend([
            "## Suite C — Wave 7 `W75M5M` 8-Frame 1080p `screen_share_video` 3-Policy Matrix",
            "",
            f"- Mixed-scope conflation guard rejected mixed cohorts: `{sc['mixed_scope_conflation_rejected']}`",
            "",
            "| Policy Cohort | Scope | Opt-In | Lossless Full | Frames | Cache Hits / Misses | Steady Hit Rate | `memcmp` Parity vs Full |",
            "|---|---|---|---|---:|---|---:|---|",
        ])
        for c in sc.get("cohorts") or []:
            s = c["summary"]
            lines.append(
                f"| `{c['cohort_id']}` | `{c['scope']}` | `{c['opt_in_non_default']}` | `{c['lossless_full_detail']}` "
                f"| `{s['n_frames']}` | `{s['total_cache_hits']} / {s['total_cache_misses']}` "
                f"| `{s['steady_state_hit_rate']}` | `{s['memcmp_parity_vs_full_all_frames']}` |"
            )
        lines.append("")

    if "D" in suites:
        sd = suites["D"]
        lines.extend([
            "## Suite D — `#796` / Wave 7 `/v1/realtime` WebSocket `MiniCpmOEngineVideoAdapter` Gate",
            "",
            "| Check | Verdict | Key Details |",
            "|---|---|---|",
        ])
        for cname, crow in (sd.get("checks") or {}).items():
            detail = ", ".join(f"{k}={v}" for k, v in crow.items() if k != "ok")
            lines.append(f"| `{cname}` | **{'PASS' if crow['ok'] else 'FAIL'}** | `{detail}` |")
        lines.append("")

    return sanitize_text("\n".join(lines)) + "\n"


# ---------------------------------------------------------------------------
# Offline --self-test Driver
# ---------------------------------------------------------------------------


def run_self_test() -> dict[str, Any]:
    """Run Suites A, B, C, D 100% offline with protocol-faithful stub + real in-process HTTP/WS."""
    ocr_fx = vf.generate_ocr_ui_frame(1920, 1080, seed=7951)
    photo_fx = vf.generate_photo_synthetic_frame(1920, 1080, seed=7952)
    ocr_toks = ocr_fx.expected_tokens
    photo_toks = photo_fx.expected_tokens
    token_hints = {
        9: " ".join(ocr_toks + photo_toks),
        4: " ".join(
            ocr_toks[: max(1, (3 * len(ocr_toks)) // 4)]
            + photo_toks[: max(1, (3 * len(photo_toks)) // 4)]
        ).lower(),
        1: " ".join(
            ocr_toks[: max(1, len(ocr_toks) // 2)]
            + photo_toks[: max(1, len(photo_toks) // 2)]
        ).lower(),
    }

    ring_reg: dict[str, Any] = {}

    def _inmem_ring_factory(*, slot_count: int, slot_payload_bytes: int) -> bv._InMemoryShmRing:
        r = bv._InMemoryShmRing(slot_count=slot_count, slot_payload_bytes=slot_payload_bytes)
        ring_reg[r.name] = r
        return r

    tok = _OfflineMiniCpmOTokenizer()
    pipe_transport = _OfflineMiniCpmOPipeTransport(
        tok=tok,
        ring_registry=ring_reg,
        token_hint_by_cap=token_hints,
    )
    client = bv.EnginePipeClient(["stub"], transport=pipe_transport, vision_framing="minicpmo5")

    http_eng = _OfflinePoolEngine(
        worker_id="mco-w75m5m-http-0",
        pid=9102,
        tok=tok,
        token_hint_by_cap=token_hints,
        max_cache_pictures=16,
    )
    httpd, th, addr, voice, _pool = _start_offline_universal_server(http_eng)
    try:
        suite_a = run_suite_a_797_protocol(client, frame=ocr_fx, ring_factory=_inmem_ring_factory)
        suite_b = run_suite_b_795_per_cap(
            client,
            server_url=f"http://{addr}",
            caps=(1, 4, 9),
            ring_factory=_inmem_ring_factory,
        )
    finally:
        client.close()
        httpd.shutdown()
        th.join(timeout=3.0)
        httpd.server_close()
        voice.close()

    suite_c = run_suite_c_w75m5m_video_matrix(n_frames=8, width=1920, height=1080)
    suite_d = run_suite_d_796_realtime_ws(server_url=None)

    report = {
        "schema": SCHEMA_VERSION,
        "mode": "self_test_offline",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ok": all(s["ok"] for s in (suite_a, suite_b, suite_c, suite_d)),
        "suites": {
            "A": suite_a,
            "B": suite_b,
            "C": suite_c,
            "D": suite_d,
        },
    }
    # Verify strict JSON roundtrip + zero path leaks
    _ = dumps_strict_json(report)
    _ = format_markdown_report(report)
    if not report["ok"]:
        raise AssertionError(f"Self-test failed: { {k: v['ok'] for k, v in report['suites'].items()} }")
    return report


# ---------------------------------------------------------------------------
# Live Qualification CLI Driver
# ---------------------------------------------------------------------------


def _build_engine_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        str(args.engine),
        "--serve",
        "--model", str(args.model),
        "--vision", str(args.vision),
        "--cards", str(args.cards),
        "--ctx", str(args.ctx),
        "--mode", str(args.mode_quality),
    ]
    return cmd


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_managed_server_cmd(args: argparse.Namespace, port: int) -> list[str]:
    cmd = [
        sys.executable,
        "-B",
        str(SERVE_DIR / "universal_server.py"),
        "--engine-bin", str(args.engine),
        "--model", str(args.model),
        "--vision", str(args.vision),
        "--cards", str(args.cards),
        "--ctx", str(args.ctx),
        "--mode", str(args.mode_quality),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if getattr(args, "voice_server", None):
        cmd.extend(["--voice-server", str(args.voice_server)])
    return cmd


def _wait_for_managed_server_ready(
    proc: subprocess.Popen[bytes],
    host: str,
    port: int,
    *,
    timeout_s: float = 180.0,
) -> None:
    """Wait until managed universal_server.py responds healthy on /health (or fail fast on exit)."""
    deadline = time.monotonic() + max(5.0, float(timeout_s))
    last_err = "not started"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"Managed universal_server.py exited early with code {rc} (last_err={last_err})")
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                doc = json.loads(body.decode("utf-8", errors="replace"))
                if isinstance(doc, dict) and doc.get("status") in ("ok", "ready", None) and doc.get("ready", True):
                    return
                last_err = f"health not ready: {doc!r}"
            else:
                last_err = f"HTTP {resp.status}"
        except Exception as exc:
            last_err = str(exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        threading.Event().wait(0.25)
    raise TimeoutError(f"Managed universal_server.py did not become ready on {host}:{port} within {timeout_s}s ({last_err})")


def _stop_managed_server(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run full offline Suites A/B/C/D self-test (no GPU)")
    ap.add_argument("--suites", default="A,B,C,D", help="Comma-separated suites to run (subset of A,B,C,D)")
    ap.add_argument("--engine", type=Path, default=REPO_ROOT / "arcane" / "build" / "arcane")
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--vision", type=Path, default=None)
    ap.add_argument("--cards", default="0")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--mode-quality", default="balanced", choices=("lossless", "balanced", "speed"))
    ap.add_argument("--server-url", default=None, help="Live universal_server.py URL for Suite B HTTP & Suite D WS")
    ap.add_argument(
        "--manage-server",
        action="store_true",
        help="Spawn and tear down universal_server.py AFTER Phase 1 pipe suites close (prevents 32 GiB VRAM OOM on 1x B70)",
    )
    ap.add_argument("--voice-server", default=None, help="Optional --voice-server URL passed to managed universal_server.py")
    ap.add_argument("--server-startup-timeout", type=float, default=180.0, help="Seconds to wait for managed server /health")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument(
        "--allow-thinking",
        action="store_true",
        help="Leave model thinking enabled on Suite B OCR requests (default disables thinking so OCR does not burn max_tokens)",
    )
    ap.add_argument(
        "--allow-pipe-only",
        action="store_true",
        help="Allow Suite A pipe-only smoke without SHM IS/SR (marks full_qualification_complete=False)",
    )
    ap.add_argument(
        "--allow-unqualified-http-smoke",
        action="store_true",
        help="Allow Suite B HTTP smoke without full stage telemetry (marks full_qualification_complete=False)",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.self_test:
        report = run_self_test()
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(dumps_strict_json(report), encoding="utf-8", newline="\n")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(format_markdown_report(report), encoding="utf-8", newline="\n")
        print(
            "SELF-TEST OK: "
            f"A={report['suites']['A']['ok']} "
            f"B={report['suites']['B']['ok']} ({len(report['suites']['B']['cohorts'])} cohorts) "
            f"C={report['suites']['C']['ok']} (hits={report['suites']['C']['cohorts'][1]['summary']['total_cache_hits']}) "
            f"D={report['suites']['D']['ok']} ({len(report['suites']['D']['checks'])} checks)"
        )
        return 0

    want = {s.strip().upper() for s in args.suites.split(",") if s.strip()}
    if not want:
        raise ValueError("Empty --suites is forbidden; specify a non-empty subset of A,B,C,D")
    unknown = want - {"A", "B", "C", "D"}
    if unknown:
        raise ValueError(f"Unknown suites requested: {sorted(unknown)}")

    need_pipe = bool(want & {"A", "B", "C"})
    need_server = bool(want & {"B", "D"})
    if need_pipe and (args.model is None or args.vision is None):
        raise ValueError("--model and --vision are required for live Suites A/B/C")
    if need_server:
        if args.manage_server:
            if args.model is None or args.vision is None:
                raise ValueError("--model and --vision are required with --manage-server")
        elif not args.server_url:
            raise ValueError("--server-url or --manage-server is required for live Suites B/D")

    disable_thinking = not bool(args.allow_thinking)
    suites_out: dict[str, Any] = {}
    suite_b_pipe: dict[str, Any] | None = None

    # Phase 1 (Single GPU process, ~21.4 GiB): direct pipe Suites A, B-pipe, C -> close BEFORE Phase 2!
    if need_pipe:
        client = bv.EnginePipeClient(_build_engine_cmd(args), vision_framing="minicpmo5")
        try:
            if "A" in want:
                suites_out["A"] = run_suite_a_797_protocol(
                    client,
                    max_tokens=args.max_tokens,
                    require_shm=not args.allow_pipe_only,
                )
            if "B" in want:
                suite_b_pipe = run_suite_b_795_per_cap(
                    client,
                    server_url=None,
                    max_tokens=args.max_tokens,
                    require_http_stage_telemetry=not args.allow_unqualified_http_smoke,
                    disable_thinking=disable_thinking,
                )
            if "C" in want:
                suites_out["C"] = run_suite_c_w75m5m_video_matrix(
                    n_frames=8,
                    width=1920,
                    height=1080,
                    client=client,
                    allow_synthetic_mock=False,
                    max_tokens=args.max_tokens,
                )
        finally:
            client.close()

    # Phase 2 (Single GPU process, ~21.4 GiB): HTTP Suite B + /v1/realtime WS Suite D strictly after Phase 1 exit.
    if need_server:
        managed_proc: subprocess.Popen[bytes] | None = None
        server_url = args.server_url
        try:
            if args.manage_server:
                port = _pick_free_loopback_port()
                srv_cmd = _build_managed_server_cmd(args, port)
                managed_proc = subprocess.Popen(srv_cmd)
                _wait_for_managed_server_ready(
                    managed_proc,
                    "127.0.0.1",
                    port,
                    timeout_s=float(args.server_startup_timeout),
                )
                server_url = f"http://127.0.0.1:{port}"
            assert server_url is not None
            if "B" in want:
                suite_b_http = run_suite_b_795_per_cap(
                    None,
                    server_url=server_url,
                    max_tokens=args.max_tokens,
                    require_http_stage_telemetry=not args.allow_unqualified_http_smoke,
                    disable_thinking=disable_thinking,
                )
                assert suite_b_pipe is not None
                suites_out["B"] = combine_suite_b_results(
                    suite_b_pipe,
                    suite_b_http,
                    require_http_stage_telemetry=not args.allow_unqualified_http_smoke,
                )
            if "D" in want:
                suites_out["D"] = run_suite_d_796_realtime_ws(
                    server_url=server_url,
                    allow_offline_stub=False,
                )
        finally:
            _stop_managed_server(managed_proc)

    all_passed = bool(suites_out) and all(s["ok"] for s in suites_out.values())
    evidence_classes = {
        "suite_a_pipe_and_shm": bool(suites_out.get("A", {}).get("shm_qualified", False)),
        "suite_b_http_stage_telemetry": bool(
            suites_out.get("B", {}).get("http_stage_telemetry_qualified", False)
            and suites_out.get("B", {}).get("http_cap_scaling_ok", False)
        ),
        "suite_c_native_exact_cache": bool(
            suites_out.get("C", {}).get("native_slice_cache_verified", False)
            and suites_out.get("C", {}).get("per_slice_cache_verified", False)
        ),
        "suite_d_realtime_cancel_and_reset": bool(
            suites_out.get("D", {}).get("cancel_verified", False)
            and suites_out.get("D", {}).get("reset_isolation_verified", False)
            and suites_out.get("D", {}).get("prompt_id_proof_verified", False)
        ),
    }
    full_live_complete = (
        want == {"A", "B", "C", "D"}
        and all_passed
        and all(not s.get("uses_synthetic_mock", False) for s in suites_out.values())
        and all(evidence_classes.values())
    )
    report = {
        "schema": SCHEMA_VERSION,
        "mode": "live",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "requested_suites": sorted(want),
        "evidence_classes": evidence_classes,
        "full_qualification_complete": full_live_complete,
        "ok": all_passed,
        "suites": suites_out,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(dumps_strict_json(report), encoding="utf-8", newline="\n")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(format_markdown_report(report), encoding="utf-8", newline="\n")
    print(f"W75M5M E2E {'PASS' if report['ok'] else 'FAIL'}: " + ", ".join(f"{k}={v['ok']}" for k, v in sorted(suites_out.items())))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
