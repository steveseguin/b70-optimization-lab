#!/usr/bin/env python3
"""Wave-67 Track C: Card-4 ABBA benchmark & parity harness for LiquidAI 328M DSpark on LFM2.5-24B-A2B Q8_0 (Issue #716).

Design notes:
- Speaks the real Arcane `b70_engine --serve` protocol (arcane/tools/b70_engine.cpp):
    startup : `@@CAP ... pci_bdfs=...` then `@@READY arch=... ctx=... kv=... mtp=... spec=...`
    per job : `R` -> `@@OK`, `S temp=0` -> `@@OK`,
              `F <id0> <id1> ...` -> `@@FED <n> <first> <ms> restored=<r> eval=<e> restore_ms=<m>`,
              `G2 <count>` -> zero or more `@@TOK <id>` / `@@EOS <id>` lines, then `@@DONE <n> <ms> [reason=...]`
    shutdown: `Q` -> `@@BYE`, then process exit.
  `G2` is used instead of legacy `G` because b70_engine.cpp only emits `reason=context` for `G2` on max_ctx stops.
  `@@EOS <id>` carries the committed EOS token id: `gen_ids` includes it (`n + (1 if eos else 0) == len(gen_ids)`),
  so Lossless parity compares the FULL committed token-ID stream (including EOS and post-reject continuation).
- Fresh OS process per arm, ABBA order: target_only (no --draft, no --spec) -> candidate -> candidate -> target_only.
  DSpark candidates: `--draft <draft.gguf> --spec <k>` (specs default 3,5,7). Optional `--lookup 5` runs its own ABBA
  block with `--lookup 5` and NO `--draft` (b70_engine rejects `--lookup > 0` combined with `--draft`).
  All arms pin `--kv f16`, `--temp 0`, `--slots 1`, `B70_HOST_CACHE=0`, `B70_PROMPT_LOOKUP=0` (except explicit
  `--lookup 5`), `B70_DSPARK_STATS=1`, and verify `restored=0, eval=<n_prompt>` on every `@@FED` (uncached prefill).
  `--pmin` accepts one float or a comma list in [0,1] swept via `B70_LFM3_DSPARK_PMIN`: every (mode, prompt_len, p_min, k)
  combination runs as its own matched ABBA block, and Markdown tables report `p_min`, `prefill_tok_s`, decode `tok/s`,
  `speedup`, `AL`, `parity`, and `VRAM` together.
- Quality classes (Issue #716):
    lossless : every candidate arm's full committed token IDs must equal target_only's (A0 and A1), SHA-256 included.
    balanced : records exact parity, common-prefix agreement and SHA-256, but NEVER gates on or claims bit-exactness.
- Safety: bounded nonblocking stdout reads and stdin writes with deadlines (`--timeout`), clean `@@ERR`/EOF handling,
  graceful `Q` shutdown (leader SIGTERM then SIGKILL only after grace timeouts, never killpg), single campaign baseline
  on `journalctl -k` (fallback `dmesg`) plus stderr fault regex delta -> `TOTAL_NEW_GPU_FAULTS`, fail closed on abort.
- License: target and DSpark GGUF weights are LiquidAI `lfm1.0` (personal research / evaluation only, NOT unrestricted
  OSS). Every JSON and Markdown receipt prints this explicitly.

Offline verification (no GPU, no journalctl, no engine subprocess):
  python3 -B arcane/tests/bench_lfm25_dspark_abba.py --self-test
"""
from __future__ import annotations

import argparse
import atexit
from collections import Counter
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent

DEFAULT_ENGINE = "arcane/build/b70_engine"
DEFAULT_MODEL = "/mnt/fast-ai/llm-models/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-Q8_0.gguf"
DEFAULT_DRAFT = "/mnt/fast-ai/llm-models/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-DSpark-F16.gguf"
DEFAULT_CARD = 4
DEFAULT_BDF = "0000:a3:00.0"
DEFAULT_CTX = 20480
DEFAULT_PROMPT_LEN = "2048"
DEFAULT_GEN = 192
DEFAULT_SPECS = "3,5,7"
DEFAULT_TIMEOUT = 180.0
LOOKUP_K = 5

ALL_PROMPTS = ("code", "math", "prose", "tool", "long_edit")
CTX_SUPPORTED_NOTE = (2048, 16384, 20480, 32768)
PROMPT_LEN_CHOICES = ("2048", "16384", "both")
ABBA_LABELS = ("A0", "B0", "B1", "A1")
ABBA_ROLES = ("target", "cand", "cand", "target")

ISSUE = "#716"
WAVE = "Wave-67 Track C"
LICENSE_ID = "lfm1.0"
LICENSE_NOTE = (
    "LiquidAI lfm1.0 license (LFM Open License v1.0): personal research and evaluation use only; "
    "this is NOT an unrestricted or OSI-approved open-source software license. Both "
    "LFM2.5-24B-A2B-Q8_0.gguf and LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF (DSpark-F16) are distributed under lfm1.0. "
    "Weights are never redistributed by this harness."
)
BALANCED_PARITY_NOTE = (
    "Balanced mode is recorded for exact-match count, common-prefix agreement and SHA-256 only; "
    "rounding differences mean bit-exactness is NOT required and is never claimed."
)

RE_XE_FAULT = re.compile(
    r"Fault response|CAT error|engine reset|job timed out|Timedout job|GPU HANG|GPU coredump|"
    r"coredump|xe.*fault|GuC.*reset|catastrophic error|Engine error|DEVICE_LOST|"
    r"XE_EXEC_QUEUE|DRM_IOCTL|\bpage fault\b",
    re.IGNORECASE,
)
# Filter benign phrases that would otherwise match `xe.*fault` or `coredump` on ordinary log text.
RE_FAULT_EXCLUDE = re.compile(r"fault[_ -]injection\s*=\s*0\b|\bfaults?[:=]\s*0\b|\bno\s+(?:new\s+)?faults\b", re.IGNORECASE)
RE_VRAM_GIB = re.compile(r"\b(?:peak_)?vram(?:_gib|_used)?\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\s*(GiB|GB|MiB|MB)\b", re.I)
RE_VRAM_BYTES = re.compile(r"\bvram(?:_used)?_bytes\s*[=:]\s*(\d+)", re.I)
RE_BDF = re.compile(r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b")
RE_PROF_HDR = re.compile(r"^\[B70_PROF:([^\]]+)\]\s+steps=(\d+)\s+tokens=(\d+)(.*)$")
RE_PROF_ANY = re.compile(r"^\[B70_PROF:([^\]]+)\]")
RE_PROF_ROW = re.compile(
    r"^\[B70_PROF:([^\]]+)\]\s+(\S+)\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)%\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s*$"
)
RE_KV_NUM = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?![\w.])")


class GpuFaultError(RuntimeError):
    """New GPU fault observed (kernel journal/dmesg or stderr): stop launching, clean up, report."""

    def __init__(self, msg: str, total_new_gpu_faults: int = -1) -> None:
        super().__init__(msg)
        self.total_new_gpu_faults = total_new_gpu_faults


class JournalCheckError(RuntimeError):
    """Kernel log could not be read (fail closed in live campaigns)."""


class CampaignAbortError(RuntimeError):
    """Hard failure or per-run timeout: finish current cleanup, abort remaining arms, write partial receipt."""

    def __init__(self, msg: str, total_new_gpu_faults: int = 0) -> None:
        super().__init__(msg)
        self.total_new_gpu_faults = total_new_gpu_faults


class ServeError(RuntimeError):
    """Base class for --serve worker failures."""


class ServeEOFError(ServeError):
    """Worker closed stdout / exited before expected protocol reply."""


class ServeProtocolError(ServeError):
    """Worker emitted @@ERR or a malformed/unexpected protocol line."""


class ServeTimeoutError(ServeError):
    """Worker did not reply within the deadline."""


# ---------------------------------------------------------------------------
# Pure helpers: hashing, percentiles, line framing, serve line parsing
# ---------------------------------------------------------------------------


def sha_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(x)) for x in ids).encode("utf-8")).hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile for q in [0, 100]; None when values is empty."""
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] + (vals[hi] - vals[lo]) * frac


def mean_or_none(values: Sequence[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return (sum(vals) / len(vals)) if vals else None


class LineSplitter:
    """Incremental byte-to-line splitter handling fragmented reads and CRLF without unbounded buffering."""

    def __init__(self, max_line_bytes: int = 8 * 1024 * 1024) -> None:
        self.buf = bytearray()
        self.max_line_bytes = int(max_line_bytes)

    def feed(self, data: bytes) -> list[str]:
        if data:
            self.buf.extend(data)
        out: list[str] = []
        while True:
            nl = self.buf.find(b"\n")
            if nl < 0:
                break
            raw = bytes(self.buf[:nl]).rstrip(b"\r")
            del self.buf[: nl + 1]
            out.append(raw.decode("utf-8", "replace"))
        if len(self.buf) > self.max_line_bytes:
            raise ServeProtocolError(f"Protocol line exceeded {self.max_line_bytes} bytes without newline")
        return out


def parse_kv_tokens(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in (line or "").split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def parse_fed_line(line: str) -> dict[str, Any]:
    parts = (line or "").split()
    if len(parts) < 4 or parts[0] != "@@FED":
        raise ServeProtocolError(f"Malformed @@FED line: {line!r}")
    try:
        n, first, ms = int(parts[1]), int(parts[2]), float(parts[3])
    except ValueError as exc:
        raise ServeProtocolError(f"Non-numeric @@FED fields: {line!r}") from exc
    kv = parse_kv_tokens(line)
    try:
        restored = int(kv["restored"])
        ev = int(kv["eval"])
        restore_ms = float(kv.get("restore_ms", "0") or 0.0)
    except (KeyError, ValueError) as exc:
        raise ServeProtocolError(f"Missing/invalid @@FED restored/eval fields: {line!r}") from exc
    if not (math.isfinite(ms) and ms > 0.0 and n >= 1 and first >= 0):
        raise ServeProtocolError(f"Invalid @@FED timing or token fields: {line!r}")
    return {"n": n, "first": first, "ms": ms, "restored": restored, "eval": ev, "restore_ms": restore_ms}


def parse_done_line(line: str) -> dict[str, Any]:
    parts = (line or "").split()
    if len(parts) < 3 or parts[0] != "@@DONE":
        raise ServeProtocolError(f"Malformed @@DONE line: {line!r}")
    try:
        n, ms = int(parts[1]), float(parts[2])
    except ValueError as exc:
        raise ServeProtocolError(f"Non-numeric @@DONE fields: {line!r}") from exc
    if n < 0 or not (math.isfinite(ms) and ms >= 0.0):
        raise ServeProtocolError(f"Invalid @@DONE count or ms: {line!r}")
    kv = parse_kv_tokens(line)
    return {"n": n, "ms": ms, "reason": kv.get("reason")}


def parse_ready_line(line: str) -> dict[str, str]:
    if not (line or "").startswith("@@READY"):
        raise ServeProtocolError(f"Expected @@READY line, got {line!r}")
    return parse_kv_tokens(line)


def _to_int_or_none(s: str | None) -> int | None:
    try:
        return int(str(s)) if s is not None else None
    except ValueError:
        return None


def validate_ready(ready_line: str, expected_ctx: int, kind: str, spec_k: int = 0, lookup_k: int = 0) -> list[str]:
    """Validate @@READY config against pinned harness requirements; returns list of error strings."""
    errs: list[str] = []
    try:
        f = parse_ready_line(ready_line)
    except ServeProtocolError as exc:
        return [str(exc)]
    if f.get("kv") != "f16":
        errs.append(f"@@READY kv expected f16, got {f.get('kv')!r}")
    if _to_int_or_none(f.get("slots")) != 1:
        errs.append(f"@@READY slots expected 1, got {f.get('slots')!r}")
    if _to_int_or_none(f.get("ctx")) != int(expected_ctx):
        errs.append(f"@@READY ctx expected {expected_ctx}, got {f.get('ctx')!r}")
    mtp = _to_int_or_none(f.get("mtp"))
    spec_field = f.get("spec", "")
    if kind == "dspark" and spec_k > 0:
        mtp_matches = (mtp == spec_k)
        k_tag_matches = (f"k={spec_k}" in ready_line)
        spec_dspark = "dspark" in spec_field.lower()
        if not ((mtp_matches and spec_dspark) or k_tag_matches or (mtp_matches and mtp and mtp > 0 and spec_field == "")):
            errs.append(
                f"@@READY DSpark depth mismatch for spec={spec_k}: mtp={f.get('mtp')!r} spec={spec_field!r}"
            )
        if mtp == 0 and not k_tag_matches:
            errs.append(f"@@READY reports mtp=0 on DSpark spec={spec_k} arm: {ready_line}")
    elif kind == "lookup":
        lk = int(lookup_k or 0)
        spec_lookup = spec_field.lower().startswith("lookup")
        if mtp is not None and mtp != 0 and (lk <= 0 or mtp != lk):
            errs.append(f"@@READY lookup expected mtp=0 or mtp={lk}, got mtp={f.get('mtp')!r}")
        if lk > 0:
            if not (spec_lookup or (mtp == lk and spec_field in ("", "none"))):
                errs.append(
                    f"@@READY lookup config mismatch for lookup={lk}: mtp={f.get('mtp')!r} spec={spec_field!r}"
                )
        elif not (spec_lookup or (mtp is not None and mtp > 0)):
            errs.append(f"@@READY expected lookup config, got mtp={f.get('mtp')!r} spec={spec_field!r}")
    elif kind == "target_only":
        if mtp is not None and mtp != 0 and "lookup" not in spec_field:
            errs.append(f"@@READY target_only expected mtp=0, got {f.get('mtp')!r}")
    return errs


def extract_bdfs(cap_line: str, stderr_text: str) -> list[str]:
    bdfs: list[str] = []
    if cap_line:
        m = re.search(r"(?:^|\s)pci_bdfs=([^\s]+)", cap_line)
        if m:
            for item in m.group(1).split(","):
                if item and item != "?" and RE_BDF.fullmatch(item):
                    bdfs.append(item.lower())
    if not bdfs and stderr_text:
        for m in RE_BDF.finditer(stderr_text):
            b = m.group(0).lower()
            if b not in bdfs:
                bdfs.append(b)
    return bdfs


def bdf_verification(cap_line: str, stderr_text: str, expected_bdf: str) -> tuple[bool, list[str]]:
    found = extract_bdfs(cap_line, stderr_text)
    if not found:
        return False, []
    return (expected_bdf.lower() in found), found


# ---------------------------------------------------------------------------
# Pure fault checker helpers
# ---------------------------------------------------------------------------


def count_fault_lines(text: str) -> list[str]:
    out: list[str] = []
    for ln in (text or "").splitlines():
        if RE_XE_FAULT.search(ln) and not RE_FAULT_EXCLUDE.search(ln):
            out.append(ln)
    return out


def diff_fault_lines(baseline: Sequence[str], current: Sequence[str]) -> list[str]:
    """Multiset delta: repeated identical fault lines with higher multiplicity are counted as new."""
    delta = Counter(current) - Counter(baseline)
    return list(delta.elements())


def combine_fault_totals(journal_faults: int, stderr_faults: int, journal_ok: bool = True) -> tuple[int, bool]:
    """Total new GPU faults and clean-fault bool; fail closed (-1, False) when journal check failed."""
    if not journal_ok or journal_faults < 0:
        return -1, False
    total = int(journal_faults) + max(0, int(stderr_faults))
    return total, total == 0


# ---------------------------------------------------------------------------
# Pure stats, profiler, VRAM parsers
# ---------------------------------------------------------------------------


def _first_num(kv: dict[str, str], keys: Sequence[str], integer: bool = False) -> float | None:
    for k in keys:
        if k in kv:
            try:
                v = float(kv[k])
            except ValueError:
                continue
            if math.isfinite(v):
                return float(int(v)) if integer else v
    return None


RE_DSPARK_PROSE = re.compile(
    r"(\d+)\s+verify\s+steps?,\s*(\d+)\s+drafted,\s*(\d+)\s+accepted"
    r"(?:\s*\([^)]*\))?(?:\s*,\s*([-+]?\d+(?:\.\d+)?)\s*tokens/step)?",
    re.IGNORECASE,
)
RE_DSPARK_PM_BANNER = re.compile(r"^\[LFM3\].*\bDSpark\b", re.IGNORECASE)


def _is_nondecreasing_triplets(trips: Sequence[Sequence[int]]) -> bool:
    return all(
        all(trips[i][j] >= trips[i - 1][j] for j in range(3))
        for i in range(1, len(trips))
    )


def parse_dspark_stats(stderr_text: str, prior_cum: dict[str, dict[str, int]] | None = None) -> dict[str, Any]:
    """Flexible parser for B70_DSPARK_STATS=1 stderr lines.

    Supported formats:
      - key=value tokens (case-insensitive `al`/`AL`, `avg_conf`/`conf`):
          [DSPARK_STATS] steps=100 drafted=500 accepted=350 al=4.50 early_stops=12 avg_conf=0.82
          [DSpark] drafted=100 accepted=60 steps=40 AL=2.5 mean_conf=0.77 verify_ms=50.2
      - repo prose summary (b70_engine / deepseek41 session counters):
          [DeepSeek41] spec dspark(k=5): N verify steps, M drafted, K accepted (P%), T tokens/step, ...

    Per-request vs cumulative records:
      - Default records are per-request deltas and are summed across lines.
      - Records explicitly marked `cumulative`/`session` (or `cumulative=1`), the repo `spec dspark(k=...)` prose
        summary (whose `spec_steps`/`spec_drafted`/`spec_accepted` members are session-lifetime counters), or
        records sharing an explicit `counter=` id whose values never decrease are cumulative snapshots.
        Cumulative snapshots are converted to consecutive deltas (relative to `prior_cum` when supplied) so
        overlapping cumulative totals are never double-summed, both within a chunk and across job slices.
      - Unknown extra `key=value` fields on stats lines are ignored safely. `p_min=` (on stats records or on the
        `[LFM3] DSpark drafter ... p_min=...` banner) is reported separately as `p_min` and never affects `present`.
    AL is always `(accepted + steps) / steps` from the effective (delta) counters whenever `steps > 0`;
    reported `AL` is kept only as `al_reported_mean` for diagnostics and never preferred as an unweighted mean.
    """
    records: list[dict[str, Any]] = []
    banner_pmins: list[float] = []
    last_line = ""
    for raw_ln in (stderr_text or "").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("[B70_PROF:"):
            continue
        low = ln.lower()
        prose_m = RE_DSPARK_PROSE.search(ln)
        if (
            "dspark" not in low and "drafted=" not in low and "proposed=" not in low
            and "drafted," not in low and prose_m is None
        ):
            continue
        kv = dict(RE_KV_NUM.findall(ln))
        pm_inline = _first_num(kv, ("p_min", "pmin"))
        drafted = _first_num(kv, ("drafted", "proposed", "draft_tokens"), integer=True)
        accepted = _first_num(kv, ("accepted", "accept_tokens"), integer=True)
        steps = _first_num(kv, ("steps", "n_steps", "verify_steps"), integer=True)
        if prose_m is not None:
            if steps is None:
                steps = float(prose_m.group(1))
            if drafted is None:
                drafted = float(prose_m.group(2))
            if accepted is None:
                accepted = float(prose_m.group(3))
        if drafted is None and accepted is None and steps is None:
            if pm_inline is not None and RE_DSPARK_PM_BANNER.search(ln):
                banner_pmins.append(pm_inline)
            continue
        al_val = _first_num(kv, ("AL", "al", "avg_accept_len", "tok_per_step"))
        if al_val is None and prose_m is not None and prose_m.group(4) is not None:
            al_val = float(prose_m.group(4))
        es_val = _first_num(kv, ("early_stops", "early_stop"), integer=True)
        conf_val = _first_num(kv, ("conf", "mean_conf", "avg_conf"))
        ms_val = _first_num(kv, ("ms", "decode_ms", "verify_ms", "total_ms"))
        cum_flag = kv.get("cumulative", "").lower()
        explicit_cum = cum_flag in ("1", "true", "yes") or (
            "cumulative" not in kv and ("cumulative" in low or "session" in low)
        )
        # DeepSeek41 `spec dspark(k=...)` summary prints graph-lifetime counters that are never reset per request.
        prose_session_cum = prose_m is not None and "spec dspark(" in low
        tag_m = re.match(r"^\[([^\]]+)\]", ln)
        tag = tag_m.group(1) if tag_m else "default"
        counter_key = f"counter={kv['counter']}" if "counter" in kv else (
            f"{tag}:prose_spec" if prose_session_cum else f"{tag}:kv"
        )
        rec = {
            "drafted": int(drafted) if drafted is not None else None,
            "accepted": int(accepted) if accepted is not None else None,
            "steps": int(steps) if steps is not None else None,
            "al": al_val,
            "early_stops": int(es_val) if es_val is not None else None,
            "conf": conf_val,
            "ms": ms_val,
            "p_min": pm_inline,
            "counter_key": counter_key,
            "cumulative": bool(explicit_cum or prose_session_cum),
            "_explicit_counter": "counter" in kv,
        }
        records.append(rec)
        last_line = ln

    # Convert cumulative counter groups into per-interval deltas so sums never double-count snapshots.
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(rec["counter_key"], []).append(rec)

    cum_last: dict[str, dict[str, int]] = {}
    for ckey, grp in groups.items():
        trips = [[int(r["drafted"] or 0), int(r["accepted"] or 0), int(r["steps"] or 0)] for r in grp]
        is_cum = any(r["cumulative"] for r in grp) or (
            len(grp) >= 2
            and all(r["_explicit_counter"] for r in grp)
            and _is_nondecreasing_triplets(trips)
        )
        if not is_cum:
            continue
        for r in grp:
            r["cumulative"] = True
        prev: list[int] | None = None
        prior_entry = (prior_cum or {}).get(ckey)
        if prior_entry is not None:
            prev = [
                int(prior_entry.get("drafted") or 0),
                int(prior_entry.get("accepted") or 0),
                int(prior_entry.get("steps") or 0),
            ]
        prev_es = (
            int(prior_entry["early_stops"])
            if (prior_entry is not None and prior_entry.get("early_stops") is not None)
            else None
        )
        last_es_raw: int | None = None
        for r, raw_trip in zip(grp, trips):
            if prev is None or any(raw_trip[j] < prev[j] for j in range(3)):
                # First snapshot of a counter segment (or a counter reset): baseline is zero.
                delta = list(raw_trip)
            else:
                delta = [raw_trip[j] - prev[j] for j in range(3)]
            r["drafted"] = delta[0] if r["drafted"] is not None else None
            r["accepted"] = delta[1] if r["accepted"] is not None else None
            r["steps"] = delta[2] if r["steps"] is not None else None
            if r["early_stops"] is not None:
                es_raw = int(r["early_stops"])
                r["early_stops"] = (es_raw - prev_es) if (prev_es is not None and es_raw >= prev_es) else es_raw
                prev_es = es_raw
                last_es_raw = es_raw
            r["ms"] = None  # snapshot lines' wall fields are not summed as per-interval ms
            prev = raw_trip
        last_raw = trips[-1]
        cum_last[ckey] = {
            "drafted": last_raw[0], "accepted": last_raw[1], "steps": last_raw[2],
        }
        if last_es_raw is not None:
            cum_last[ckey]["early_stops"] = last_es_raw

    for rec in records:
        rec.pop("_explicit_counter", None)

    def _sum(field: str) -> int:
        return sum(int(r[field]) for r in records if r[field] is not None)

    tot_drafted = _sum("drafted")
    tot_accepted = _sum("accepted")
    tot_steps = _sum("steps")
    tot_es = _sum("early_stops")
    al_reported = mean_or_none([r["al"] for r in records if r["al"] is not None])
    al_computed = ((tot_accepted + tot_steps) / float(tot_steps)) if tot_steps > 0 else None
    al = al_computed if al_computed is not None else al_reported
    pm_vals = [float(r["p_min"]) for r in records if r.get("p_min") is not None]
    if not pm_vals and banner_pmins:
        pm_vals = banner_pmins
    pm_eff = (sum(pm_vals) / len(pm_vals)) if pm_vals else None
    return {
        "present": bool(records),
        "n_records": len(records),
        "drafted": tot_drafted,
        "accepted": tot_accepted,
        "steps": tot_steps,
        "early_stops": tot_es,
        "al": round(al, 6) if al is not None else None,
        "p_min": round(pm_eff, 6) if pm_eff is not None else None,
        "al_reported_mean": round(al_reported, 6) if al_reported is not None else None,
        "al_computed": round(al_computed, 6) if al_computed is not None else None,
        "conf_mean": round(float(mean_or_none([r["conf"] for r in records if r["conf"] is not None])), 6)
        if any(r["conf"] is not None for r in records) else None,
        "ms_sum": round(sum(float(r["ms"]) for r in records if r["ms"] is not None), 4),
        "accept_rate": round(tot_accepted / tot_drafted, 6) if tot_drafted > 0 else None,
        "last_line": last_line,
        "cum_last": cum_last,
        "records": records,
    }


def parse_prof_sections(text: str) -> dict[str, Any]:
    """Parse B70_PROF=1 `[B70_PROF:<tag>]` blocks into per-tag steps/tokens/wall and bucket ms/step breakdowns."""
    sections: dict[str, dict[str, Any]] = {}

    def _sec(tag: str) -> dict[str, Any]:
        if tag not in sections:
            sections[tag] = {
                "present": True,
                "blocks": 0,
                "steps_total": 0,
                "tokens_total": 0,
                "_wall_weighted": 0.0,
                "buckets": {},
                "kv_metrics": {},
            }
        return sections[tag]

    for ln in (text or "").splitlines():
        hdr = RE_PROF_HDR.match(ln.strip())
        if hdr:
            tag = hdr.group(1)
            steps = int(hdr.group(2))
            toks = int(hdr.group(3))
            sec = _sec(tag)
            sec["blocks"] += 1
            sec["steps_total"] += steps
            sec["tokens_total"] += toks
            wm = re.search(r"\bwall=([0-9.]+)\s*ms/step", hdr.group(4))
            if wm and steps > 0:
                sec["_wall_weighted"] += float(wm.group(1)) * steps
            continue
        any_m = RE_PROF_ANY.match(ln.strip())
        if not any_m:
            continue
        tag = any_m.group(1)
        sec = _sec(tag)
        row = RE_PROF_ROW.match(ln.strip())
        if row and row.group(1) == tag:
            name = row.group(2)
            b = sec["buckets"].setdefault(name, {"_ms_sum": 0.0, "_pct_sum": 0.0, "count": 0})
            b["_ms_sum"] += float(row.group(3))
            b["_pct_sum"] += float(row.group(5))
            b["count"] += 1
        else:
            tail = ln.strip()[any_m.end():]
            for k, v in RE_KV_NUM.findall(tail):
                if k in ("steps", "tokens"):
                    continue
                sec["kv_metrics"][k] = float(v)

    for tag, sec in sections.items():
        st = sec["steps_total"]
        sec["wall_ms_per_step"] = round(sec["_wall_weighted"] / st, 4) if st > 0 else None
        del sec["_wall_weighted"]
        buckets_out = []
        for name, b in sec["buckets"].items():
            c = max(1, int(b["count"]))
            buckets_out.append({
                "bucket": name,
                "ms_per_step": round(b["_ms_sum"] / c, 4),
                "pct": round(b["_pct_sum"] / c, 3),
                "count": int(b["count"]),
            })
        buckets_out.sort(key=lambda r: r["ms_per_step"], reverse=True)
        sec["buckets"] = buckets_out
        sec["top_buckets"] = buckets_out[:12]
    return sections


def parse_vram_gib(text: str) -> float | None:
    """Max VRAM figure (GiB) found in stderr/READY/sysman-style text, normalized across GiB/GB/MiB/MB/bytes."""
    vals: list[float] = []
    for m in RE_VRAM_GIB.finditer(text or ""):
        v = float(m.group(1))
        unit = m.group(2).lower()
        vals.append(v / 1024.0 if unit in ("mib", "mb") else v)
    for m in RE_VRAM_BYTES.finditer(text or ""):
        vals.append(int(m.group(1)) / float(1 << 30))
    return max(vals) if vals else None


# ---------------------------------------------------------------------------
# Pure parity & ABBA math
# ---------------------------------------------------------------------------


def compare_token_sequences(ref_ids: Sequence[int], cand_ids: Sequence[int], mode: str) -> dict[str, Any]:
    a = [int(x) for x in ref_ids]
    b = [int(x) for x in cand_ids]
    la, lb = len(a), len(b)
    common = 0
    limit = min(la, lb)
    while common < limit and a[common] == b[common]:
        common += 1
    first_mismatch: int | None
    if common < limit or la != lb:
        first_mismatch = common
    else:
        first_mismatch = None
    exact = (la == lb and common == la)
    sha_a = sha_ids(a)
    sha_b = sha_ids(b)
    max_len = max(la, lb)
    prefix_agr = (common / float(max_len)) if max_len > 0 else 1.0
    pos_agr = (sum(1 for i in range(limit) if a[i] == b[i]) / float(max_len)) if max_len > 0 else 1.0
    if mode == "lossless":
        passed = bool(exact and la > 0)
    elif mode == "balanced":
        passed = bool(lb > 0)
    else:
        raise ValueError(f"Unknown mode {mode!r}")
    return {
        "mode": mode,
        "ref_len": la,
        "cand_len": lb,
        "exact_match": exact,
        "sha256_ref": sha_a,
        "sha256_cand": sha_b,
        "sha256_match": sha_a == sha_b and la == lb,
        "common_prefix": common,
        "prefix_match_len": common,
        "prefix_agreement": round(prefix_agr, 6),
        "pos_agreement": round(pos_agr, 6),
        "first_mismatch": first_mismatch,
        "bit_exact_claimed": mode == "lossless",
        "pass": passed,
    }


def _arm_mean_field(jobs: dict[str, dict[str, Any]], prompt_names: Sequence[str], field: str) -> float | None:
    vals = [(jobs.get(p) or {}).get(field) for p in prompt_names]
    return mean_or_none(vals)


def arm_aggregate(arm: dict[str, Any], prompt_names: Sequence[str]) -> dict[str, Any]:
    jobs = arm.get("jobs") or {}
    completed = sum(int((jobs[p] or {}).get("committed_tokens", 0) or 0) for p in prompt_names)
    decode_wall = sum(float((jobs[p] or {}).get("gen_wall_s", 0.0) or 0.0) for p in prompt_names)
    req_wall = sum(float((jobs[p] or {}).get("job_wall_s", 0.0) or 0.0) for p in prompt_names)
    all_itls: list[float] = []
    for p in prompt_names:
        all_itls.extend((jobs[p] or {}).get("itl_ms") or [])
    stats = arm.get("dspark_stats") or {}
    pmin_val = arm.get("p_min")
    if pmin_val is None:
        pmin_val = (arm.get("arm_spec") or {}).get("pmin")
    return {
        "p_min": float(pmin_val) if pmin_val is not None else None,
        "decode_tok_s": mean_or_none([_job_field(jobs, p, "decode_tok_s") for p in prompt_names]),
        "prefill_tok_s": mean_or_none([_job_field(jobs, p, "prefill_tok_s") for p in prompt_names]),
        "completed_tok_s": (completed / decode_wall) if decode_wall > 0 and completed > 0 else None,
        "e2e_completed_tok_s": (completed / req_wall) if req_wall > 0 and completed > 0 else None,
        "ttft_ms": mean_or_none([_job_field(jobs, p, "ttft_ms") for p in prompt_names]),
        "itl_p50_ms": (round(percentile(all_itls, 50), 4) if all_itls else mean_or_none([_job_field(jobs, p, "itl_p50_ms") for p in prompt_names])),
        "itl_p95_ms": (round(percentile(all_itls, 95), 4) if all_itls else mean_or_none([_job_field(jobs, p, "itl_p95_ms") for p in prompt_names])),
        "completed_tokens": completed,
        "vram_peak_gib": arm.get("vram_peak_gib"),
        "al": stats.get("al"),
        "drafted": stats.get("drafted"),
        "accepted": stats.get("accepted"),
        "steps": stats.get("steps"),
        "early_stops": stats.get("early_stops"),
        "accept_rate": stats.get("accept_rate"),
    }


def _job_field(jobs: dict[str, dict[str, Any]], p: str, field: str) -> float | None:
    v = (jobs.get(p) or {}).get(field)
    return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None


def abba_summary(values_abba_order: Sequence[float]) -> dict[str, Any]:
    """Input [A0, B0, B1, A1] floats; control=A mean, candidate=B mean, speedup = mean_B / mean_A."""
    if len(values_abba_order) != 4:
        raise ValueError(f"abba_summary requires 4 values [A0,B0,B1,A1], got {len(values_abba_order)}")
    a0, b0, b1, a1 = (float(x) for x in values_abba_order)
    mean_a = (a0 + a1) / 2.0
    mean_b = (b0 + b1) / 2.0
    ratio = (mean_b / mean_a) if mean_a != 0.0 else None
    return {
        "a0": round(a0, 6),
        "b0": round(b0, 6),
        "b1": round(b1, 6),
        "a1": round(a1, 6),
        "control_mean": round(mean_a, 6),
        "candidate_mean": round(mean_b, 6),
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "speedup": round(ratio, 6) if ratio is not None else None,
        "ratio": round(ratio, 6) if ratio is not None else None,
        "delta_pct": round(100.0 * (ratio - 1.0), 4) if ratio is not None else None,
    }


def _metric_abba(jobs_by_label: dict[str, dict[str, dict[str, Any]]], prompt_names: Sequence[str],
                 field: str) -> dict[str, Any] | None:
    vals = [_arm_mean_field(jobs_by_label[lbl], prompt_names, field) for lbl in ABBA_LABELS]
    if any(v is None for v in vals):
        return None
    return abba_summary([float(v) for v in vals if v is not None])


def evaluate_abba_parity(jobs_by_label: dict[str, dict[str, dict[str, Any]]],
                         prompt_names: Sequence[str], mode: str) -> dict[str, Any]:
    """Compare every candidate arm (B0, B1) against target_only (A0 and A1) on full committed token IDs.

    Also records control repeat parity (A0 vs A1) and candidate repeat parity (B0 vs B1). In balanced mode
    exact_match/prefix/sha256 are recorded only and parity_ok never depends on bit-exactness.
    """
    cross: dict[str, Any] = {}
    mismatches: list[dict[str, Any]] = []
    exact_flags: list[bool] = []
    sha_flags: list[bool] = []
    prefix_agrs: list[float] = []

    for b_lbl in ("B0", "B1"):
        for a_lbl in ("A0", "A1"):
            pair_key = f"{b_lbl}_vs_{a_lbl}"
            per_p: dict[str, Any] = {}
            for p in prompt_names:
                ref_ids = ((jobs_by_label.get(a_lbl) or {}).get(p) or {}).get("gen_ids")
                cand_ids = ((jobs_by_label.get(b_lbl) or {}).get(p) or {}).get("gen_ids")
                if ref_ids is None or cand_ids is None:
                    per_p[p] = {"pass": False, "exact_match": False, "error": "missing gen_ids"}
                    exact_flags.append(False)
                    sha_flags.append(False)
                    mismatches.append({"pair": pair_key, "prompt": p, "error": "missing gen_ids"})
                    continue
                cmp_res = compare_token_sequences(ref_ids, cand_ids, mode)
                per_p[p] = cmp_res
                exact_flags.append(bool(cmp_res["exact_match"]))
                sha_flags.append(bool(cmp_res["sha256_match"]))
                prefix_agrs.append(float(cmp_res["prefix_agreement"]))
                if not cmp_res["exact_match"]:
                    mismatches.append({
                        "pair": pair_key,
                        "prompt": p,
                        "first_mismatch": cmp_res["first_mismatch"],
                        "ref_len": cmp_res["ref_len"],
                        "cand_len": cmp_res["cand_len"],
                        "sha256_match": cmp_res["sha256_match"],
                    })
            cross[pair_key] = per_p

    def _repeat_pair(l1: str, l2: str) -> dict[str, Any]:
        out = {}
        for p in prompt_names:
            g1 = ((jobs_by_label.get(l1) or {}).get(p) or {}).get("gen_ids")
            g2 = ((jobs_by_label.get(l2) or {}).get(p) or {}).get("gen_ids")
            out[p] = (g1 is not None and g2 is not None and list(g1) == list(g2))
        return out

    a_rep = _repeat_pair("A0", "A1")
    b_rep = _repeat_pair("B0", "B1")
    control_repeat_exact = all(a_rep.values())
    cand_repeat_exact = all(b_rep.values())
    exact_all = bool(exact_flags) and all(exact_flags)
    sha_all = bool(sha_flags) and all(sha_flags)
    parity_ok = (exact_all and control_repeat_exact) if mode == "lossless" else True
    return {
        "mode": mode,
        "gate": "exact_full_token_id_parity" if mode == "lossless" else "recorded_only_no_bit_exact_claim",
        "parity_ok": bool(parity_ok),
        "exact_all": bool(exact_all),
        "sha256_match_all": bool(sha_all),
        "control_repeat_exact": bool(control_repeat_exact),
        "cand_repeat_exact": bool(cand_repeat_exact),
        "mean_prefix_agreement": round(sum(prefix_agrs) / len(prefix_agrs), 6) if prefix_agrs else None,
        "bit_exact_claimed": mode == "lossless",
        "note": "" if mode == "lossless" else BALANCED_PARITY_NOTE,
        "cross_comparisons": cross,
        "repeat_exact": {"A1_vs_A0": a_rep, "B1_vs_B0": b_rep},
        "mismatches": mismatches[:50],
    }


# ---------------------------------------------------------------------------
# Prompts and command / env construction (pure)
# ---------------------------------------------------------------------------

# (prefix, deterministic filler block repeated to target length, closing suffix)
PROMPT_PARTS: dict[str, tuple[str, str, str]] = {
    "code": (
        "You are an expert Python and C++ systems engineer. Review the reference implementations and notes below, "
        "then solve the final programming task carefully with complete, runnable code and tests.\n\n",
        "Reference note: a hash map with open addressing resizes at load factor 0.7, probing linearly with "
        "stride 1; cache lines are 64 bytes, so keys and values are laid out in separate arrays to reduce "
        "false sharing under concurrent readers. Benchmarks pin threads and warm the allocator before timing.\n\n",
        "\n\nFinal task: write a Python function top_k_frequent_words(words, k) that returns the k most frequent "
        "words sorted by descending frequency and then lexicographically ascending for ties, handles ties with "
        "k larger than the vocabulary, and rejects k < 0 with ValueError. Provide three assert-based examples.\n",
    ),
    "math": (
        "Solve the mathematics problem at the end using clear step-by-step reasoning. First study the worked "
        "examples and notation conventions provided in the reference booklet.\n\n",
        "Worked example: for an arithmetic progression with first term a_1 and common difference d, the sum of "
        "the first n terms equals n*(2*a_1 + (n-1)*d)/2. When n is large, check parity and factor common terms "
        "before simplifying fractions; verify boundary cases n=1 and n=2 explicitly by hand.\n\n",
        "\n\nFinal problem: a fair six-sided die is rolled until the running sum is at least 7. Let X be the "
        "final sum and N the number of rolls. Compute P(X = 7), E[X] and E[N] exactly as fractions, showing all "
        "derivation steps and double-checking boundary probabilities.\n",
    ),
    "prose": (
        "Read the background essays below and write a clear, well-structured analytical essay answering the final "
        "question in plain English with concrete historical examples.\n\n",
        "Urban water systems evolved from Roman gravity aqueducts and medieval cisterns to nineteenth-century "
        "pressurized pipe networks. Chlorination and slow sand filtration sharply reduced waterborne disease, "
        "while metering shifted household consumption patterns. Later drought planning paired reservoir storage "
        "with watershed restoration and leak detection in aging cast-iron mains.\n\n",
        "\n\nFinal essay question: how should growing cities balance reservoir expansion, demand pricing and "
        "watershed conservation under climate uncertainty? Write four paragraphs with two historical analogies.\n",
    ),
    "tool": (
        "You are a function-calling assistant. Available tools are described below as JSON schemas. Study the tool "
        "definitions and prior examples, then answer the final user request with ONLY valid JSON tool calls.\n\n",
        '{"tools": [{"name": "inventory_lookup", "parameters": {"sku": "string", "warehouse": "string"}}, '
        '{"name": "price_quote", "parameters": {"sku": "string", "qty": "integer", "currency": "USD|EUR"}}, '
        '{"name": "shipping_eta", "parameters": {"sku": "string", "postal_code": "string"}}], '
        '"rules": {"parallel_calls_allowed": true, "never_invent_skus": true}}\n',
        "\n\nFinal user request: customer needs 40 units of SKU 'BRG-6204' and 12 units of SKU 'SEAL-55' in "
        "warehouse 'NORTH-2', shipped to postal code '04101', priced in EUR. Return the required JSON tool calls "
        "in parallel where independent, and do not wrap the JSON in markdown fences.\n",
    ),
    "long_edit": (
        "Below is a large source file and its design comments. After reading it, apply the requested targeted "
        "refactor at the end while preserving existing public behavior and adding regression checks.\n\n",
        "def process_batch(records, *, limit=100, strict=False):\n"
        "    # Validate records and normalize numeric fields before aggregation.\n"
        "    out = []\n"
        "    for idx, rec in enumerate(records[:limit]):\n"
        "        if rec is None:\n"
        "            if strict:\n"
        "                raise ValueError(f'missing record at {idx}')\n"
        "            continue\n"
        "        value = rec.get('value', 0)\n"
        "        out.append((rec['key'], float(value)))\n"
        "    return out\n\n",
        "\n\nEdit request: refactor process_batch so that (1) duplicate keys are summed instead of emitted twice, "
        "(2) non-finite float values are rejected with ValueError in strict mode and skipped otherwise, and "
        "(3) limit=None processes all records. Return the complete updated function and unit tests.\n",
    ),
}


def build_prompt_ids_from_parts(parts: tuple[str, str, str], prompt_len: int,
                               tokenize_fn: Callable[[str], list[int]]) -> list[int]:
    """Assemble prefix + exact-length deterministic filler + suffix token IDs (total == prompt_len)."""
    if prompt_len <= 0:
        raise ValueError("prompt_len must be positive")
    pre_ids = list(tokenize_fn(parts[0]))
    suf_ids = list(tokenize_fn(parts[2]))
    fill_ids = list(tokenize_fn(parts[1]))
    if not fill_ids:
        raise ValueError("filler block tokenized to zero tokens")
    mid_budget = prompt_len - len(pre_ids) - len(suf_ids)
    if mid_budget < 0:
        raise ValueError(f"prompt_len {prompt_len} smaller than prefix+suffix ({len(pre_ids) + len(suf_ids)} tokens)")
    filler: list[int] = []
    reps = (mid_budget // len(fill_ids)) + 1
    filler = (fill_ids * reps)[:mid_budget]
    out = pre_ids + filler + suf_ids
    if len(out) != prompt_len:
        raise AssertionError(f"assembled prompt length {len(out)} != {prompt_len}")
    return out


def resolve_engine_path(engine: str) -> str:
    p = Path(engine)
    if p.is_absolute():
        return str(p)
    cwd_cand = Path.cwd() / p
    if cwd_cand.exists():
        return str(cwd_cand.resolve())
    return str((REPO_ROOT / p).resolve())


def make_arm_spec(kind: str, spec_k: int = 0, lookup_k: int = 0, pmin: float | None = None) -> dict[str, Any]:
    if kind == "target_only":
        return {"kind": "target_only", "spec": 0, "lookup": 0, "pmin": None}
    if kind == "dspark":
        if spec_k < 1:
            raise ValueError(f"dspark spec_k must be >= 1, got {spec_k}")
        return {"kind": "dspark", "spec": int(spec_k), "lookup": 0, "pmin": pmin}
    if kind == "lookup":
        if lookup_k < 1:
            raise ValueError(f"lookup_k must be >= 1, got {lookup_k}")
        return {"kind": "lookup", "spec": 0, "lookup": int(lookup_k), "pmin": None}
    raise ValueError(f"Unknown arm kind {kind!r}")


def arm_display_name(arm_spec: dict[str, Any]) -> str:
    kind = arm_spec["kind"]
    if kind == "target_only":
        return "target_only"
    if kind == "lookup":
        return f"lookup_{arm_spec['lookup']}"
    name = f"dspark_s{arm_spec['spec']}"
    if arm_spec.get("pmin") is not None:
        name += f"_pmin{arm_spec['pmin']:g}"
    return name


def build_engine_argv(engine: str, model: str, draft: str, ctx: int, card: int, mode: str,
                      arm_spec: dict[str, Any], prof: bool = False) -> list[str]:
    cmd = [
        engine, "--model", model,
        "--ctx", str(int(ctx)),
        "--kv", "f16",
        "--mode", mode,
        "--card", str(int(card)),
        "--slots", "1",
        "--temp", "0",
        "--seed", "0",
        "--serve",
    ]
    kind = arm_spec["kind"]
    if kind == "target_only":
        # Omit --spec entirely: b70_engine may reject --spec without --draft.
        pass
    elif kind == "dspark":
        cmd += ["--draft", draft, "--spec", str(int(arm_spec["spec"]))]
    elif kind == "lookup":
        cmd += ["--lookup", str(int(arm_spec["lookup"]))]
    else:
        raise ValueError(f"Unknown arm kind {kind!r}")
    return cmd


def make_arm_env(arm_spec: dict[str, Any], prof: bool = False,
                 base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    for k in (
        "B70_DSPARK_STATS", "B70_PROF", "B70_LFM3_DSPARK_PMIN", "B70_PROMPT_LOOKUP",
        "B70_HOST_CACHE", "B70_PROMPT_CACHE", "ZE_AFFINITY_MASK", "B70_MODE", "B70_MODE_LOSSLESS",
        "B70_DSV41_DSPARK_PMIN", "B70_DSV41_DSPARK_LOSSLESS_PMIN", "B70_DSV41_DSPARK_SPEED_PMIN",
        "ONEAPI_DEVICE_SELECTOR",
    ):
        env.pop(k, None)
    env["B70_DSPARK_STATS"] = "1"
    env["B70_PROF"] = "1" if prof else "0"
    env["B70_HOST_CACHE"] = "0"
    env["B70_PROMPT_LOOKUP"] = str(arm_spec["lookup"]) if arm_spec["kind"] == "lookup" else "0"
    if arm_spec.get("pmin") is not None and arm_spec["kind"] == "dspark":
        env["B70_LFM3_DSPARK_PMIN"] = f"{float(arm_spec['pmin']):g}"
    return env


# ---------------------------------------------------------------------------
# Pure/nonblocking transport primitives (fd-based so self-test can use os.pipe)
# ---------------------------------------------------------------------------


def write_all_deadline(fd: int, data: bytes, deadline: float,
                       clock: Callable[[], float] = time.monotonic) -> None:
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        now = clock()
        if now >= deadline:
            raise ServeTimeoutError(f"Timed out writing {len(view)} bytes to worker stdin ({sent} written)")
        try:
            _, wlist, _ = select.select([], [fd], [], min(0.5, max(0.0, deadline - now)))
        except OSError as exc:
            raise ServeEOFError(f"select on worker stdin failed: {exc}") from exc
        if not wlist:
            continue
        try:
            n = os.write(fd, view[sent:])
        except BlockingIOError:
            continue
        except BrokenPipeError as exc:
            raise ServeEOFError("Broken pipe writing to worker stdin") from exc
        if n <= 0:
            raise ServeEOFError("Short write (0 bytes) to worker stdin")
        sent += n


def read_protocol_line(fd: int, splitter: LineSplitter, pending: list[str], deadline: float,
                       is_alive: Callable[[], bool],
                       on_poll: Callable[[], None] | None = None,
                       clock: Callable[[], float] = time.monotonic,
                       poll_interval: float = 2.0) -> str:
    """Read one line from nonblocking fd with deadline, EOF detection and periodic fault checks.

    Returns the raw decoded line (including @@ERR); caller decides protocol semantics. Never blocks past deadline.
    """
    last_poll = clock()
    while True:
        if pending:
            return pending.pop(0)
        for ln in splitter.feed(b""):
            pending.append(ln)
        if pending:
            continue
        now = clock()
        if now >= deadline:
            raise ServeTimeoutError(f"Timed out after deadline waiting for worker stdout line")
        if on_poll is not None and (now - last_poll) >= poll_interval:
            on_poll()
            last_poll = now
        wait_s = min(0.5, max(0.0, deadline - now))
        if on_poll is not None:
            wait_s = min(wait_s, max(0.01, poll_interval - (now - last_poll)))
        try:
            rlist, _, _ = select.select([fd], [], [], wait_s)
        except OSError as exc:
            raise ServeEOFError(f"select on worker stdout failed: {exc}") from exc
        if rlist:
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                continue
            except OSError as exc:
                raise ServeEOFError(f"read on worker stdout failed: {exc}") from exc
            if not chunk:
                partial = bytes(splitter.buf[:200]).decode("utf-8", "replace")
                raise ServeEOFError(
                    f"Worker stdout EOF (alive={is_alive()}, partial={partial!r})"
                )
            for ln in splitter.feed(chunk):
                pending.append(ln)
        elif not is_alive():
            # Process exited: one final nonblocking drain attempt to consume already-buffered pipe bytes.
            try:
                chunk = os.read(fd, 65536)
            except (BlockingIOError, OSError):
                chunk = b""
            if chunk:
                for ln in splitter.feed(chunk):
                    pending.append(ln)
            elif pending:
                continue
            else:
                raise ServeEOFError("Worker process exited before protocol reply (stdout drained)")


# ---------------------------------------------------------------------------
# ServeClient: real Arcane --serve protocol with deadline-bounded IO
# ---------------------------------------------------------------------------


_ACTIVE_CLIENTS: set["ServeClient"] = set()
_STOP_FLAG = {"stop": False, "sig": None}


def _signal_handler(signum: int, _frame: Any) -> None:
    _STOP_FLAG["stop"] = True
    _STOP_FLAG["sig"] = signum


def check_stop_requested() -> None:
    if _STOP_FLAG["stop"]:
        raise KeyboardInterrupt(f"Interrupted by signal {_STOP_FLAG['sig']}")


def _cleanup_active_clients() -> None:
    for c in list(_ACTIVE_CLIENTS):
        try:
            c.close()
        except Exception:
            pass


atexit.register(_cleanup_active_clients)


class ServeClient:
    """Single-slot b70_engine --serve client. Instantiate with full command including `--serve`."""

    def __init__(self, cmd: Sequence[str], env: dict[str, str], stderr_path: Path,
                 timeout_s: float = DEFAULT_TIMEOUT, bdf: str = DEFAULT_BDF, ctx: int = DEFAULT_CTX,
                 arm_spec: dict[str, Any] | None = None,
                 fault_cb: Callable[[], None] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cmd = [str(x) for x in cmd]
        self.env = dict(env)
        self.stderr_path = Path(stderr_path)
        self.timeout_s = float(timeout_s)
        self.bdf = bdf
        self.ctx = int(ctx)
        self.arm_spec = arm_spec or {"kind": "target_only", "spec": 0, "lookup": 0, "pmin": None}
        self.fault_cb = fault_cb
        self._clock = clock
        self.proc: subprocess.Popen[bytes] | None = None
        self._err_file: Any = None
        self.splitter = LineSplitter()
        self._pending: list[str] = []
        self.cap = ""
        self.ready = ""
        self.stray_lines: list[str] = []
        self.load_s = 0.0

    def __enter__(self) -> "ServeClient":
        self.stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self._err_file = self.stderr_path.open("wb")
        t0 = self._clock()
        try:
            self.proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err_file,
                bufsize=0, env=self.env,
            )
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            _ACTIVE_CLIENTS.add(self)
            deadline = t0 + self.timeout_s
            while True:
                line = self._recv_protocol(deadline)
                if line.startswith("@@CAP"):
                    self.cap = line
                elif line.startswith("@@READY"):
                    self.ready = line
                    break
            self.load_s = round(self._clock() - t0, 3)
            errs = validate_ready(
                self.ready, self.ctx, self.arm_spec["kind"], int(self.arm_spec.get("spec", 0) or 0),
                lookup_k=int(self.arm_spec.get("lookup", 0) or 0),
            )
            if errs:
                raise ServeProtocolError("READY validation failed: " + "; ".join(errs))
            return self
        except BaseException:
            self.close()
            raise

    def _is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _stderr_tail(self, n: int = 1500) -> str:
        try:
            txt = self.stderr_path.read_text(encoding="utf-8", errors="replace")
            return txt[-n:]
        except OSError:
            return ""

    def _poll_hook(self) -> None:
        check_stop_requested()
        if self.fault_cb is not None:
            self.fault_cb()

    def _recv_protocol(self, deadline: float) -> str:
        while True:
            if self.proc is None or self.proc.stdout is None:
                raise ServeEOFError("Worker stdout pipe unavailable")
            line = read_protocol_line(
                self.proc.stdout.fileno(), self.splitter, self._pending, deadline,
                self._is_alive, self._poll_hook, self._clock,
            ).strip()
            if not line:
                continue
            if not line.startswith("@@"):
                if len(self.stray_lines) < 50:
                    self.stray_lines.append(line)
                continue
            if line.startswith("@@ERR"):
                raise ServeProtocolError(f"Engine error: {line} (stderr tail: {self._stderr_tail(600)!r})")
            return line

    def _send_line(self, s: str, timeout_s: float | None = None) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise ServeEOFError("Worker stdin pipe unavailable")
        t = self.timeout_s if timeout_s is None else float(timeout_s)
        write_all_deadline(
            self.proc.stdin.fileno(), (s + "\n").encode("utf-8"),
            self._clock() + t, self._clock,
        )

    def _cmd_expect(self, cmd: str, prefix: str, timeout_s: float) -> str:
        self._send_line(cmd, timeout_s)
        line = self._recv_protocol(self._clock() + timeout_s)
        if not line.startswith(prefix):
            raise ServeProtocolError(f"Command {cmd[:24]!r} expected {prefix!r}, got {line!r}")
        return line

    def generate(self, prompt_ids: Sequence[int], count: int, timeout_s: float,
                 after_reset_ack: Callable[[], None] | None = None) -> dict[str, Any]:
        """Run R -> S temp=0 -> F <ids> -> G2 <count> and compute TTFT, ITL p50/p95, tok/s and token IDs."""
        ids = [int(x) for x in prompt_ids]
        if not ids:
            raise ValueError("prompt_ids must be non-empty")
        count = int(count)
        if count < 1:
            raise ValueError("count must be >= 1")
        t = float(timeout_s)
        self._cmd_expect("R", "@@OK", min(t, 60.0))
        self._cmd_expect("S temp=0", "@@OK", min(t, 60.0))
        if after_reset_ack is not None:
            after_reset_ack()

        t_req0 = self._clock()
        self._send_line("F " + " ".join(str(x) for x in ids), t)
        fed_line = self._recv_protocol(t_req0 + t)
        fed = parse_fed_line(fed_line)
        if fed["n"] != len(ids) or fed["restored"] != 0 or fed["eval"] != len(ids):
            raise ServeProtocolError(
                f"Cached or mismatched prefill: expected n={len(ids)} restored=0 eval={len(ids)}, got {fed_line}"
            )

        t_g0 = self._clock()
        # G2 (unlike legacy G) emits `reason=context` on @@DONE when max_ctx is reached before count/EOS.
        self._send_line(f"G2 {count}", t)
        gen_ids: list[int] = []
        tok_times: list[float] = []
        eos = False
        done: dict[str, Any] | None = None
        while True:
            line = self._recv_protocol(t_g0 + t)
            t_now = self._clock()
            if line.startswith("@@TOK ") or line.startswith("@@EOS "):
                parts = line.split()
                if len(parts) != 2:
                    raise ServeProtocolError(f"Malformed token line: {line!r}")
                if eos:
                    raise ServeProtocolError(f"Token line arrived after @@EOS: {line!r}")
                try:
                    tid = int(parts[1])
                except ValueError as exc:
                    raise ServeProtocolError(f"Non-integer token id in {line!r}") from exc
                if tid < 0:
                    raise ServeProtocolError(f"Negative token id in {line!r}")
                gen_ids.append(tid)
                tok_times.append(t_now)
                if line.startswith("@@EOS "):
                    eos = True
            elif line.startswith("@@DONE "):
                done = parse_done_line(line)
                t_done = t_now
                break
            else:
                raise ServeProtocolError(f"Unexpected line during G: {line!r}")

        assert done is not None
        n, ms = int(done["n"]), float(done["ms"])
        if not (
            n + (1 if eos else 0) == len(gen_ids)
            and (n == count or eos or done.get("reason") == "context")
            and len(gen_ids) >= 1
            and gen_ids[0] == fed["first"]
            and (n > 0 or (eos and len(gen_ids) == 1))
        ):
            raise ServeProtocolError(
                f"Invalid generation count/timing: n={n} eos={eos} len={len(gen_ids)} "
                f"count={count} first_fed={fed['first']} first_gen={gen_ids[0] if gen_ids else None}"
            )

        itl_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
        gen_wall_s = max(1e-9, t_done - t_g0)
        job_wall_s = max(1e-9, t_done - t_req0)
        prefill_ms = float(fed["ms"])
        first_t = tok_times[0] if tok_times else t_done
        p50 = percentile(itl_ms, 50)
        p95 = percentile(itl_ms, 95)
        return {
            "prompt_tokens": len(ids),
            "prompt_sha256": sha_ids(ids),
            "gen_limit": count,
            "done_n": n,
            "committed_tokens": len(gen_ids),
            "gen_tokens": n,
            "eos": eos,
            "stop_reason": done.get("reason") or ("eos" if eos else "length"),
            "prefill_ms": round(prefill_ms, 3),
            "prefill_tok_s": round(1000.0 * len(ids) / prefill_ms, 4),
            "ttft_ms": round((first_t - t_req0) * 1000.0, 3),
            "decode_ms": round(ms, 3),
            "decode_tok_s": round(1000.0 * n / ms, 4) if n > 0 else 0.0,
            "gen_wall_s": round(gen_wall_s, 6),
            "job_wall_s": round(job_wall_s, 6),
            "completed_tok_s": round(len(gen_ids) / gen_wall_s, 4),
            "itl_p50_ms": round(p50, 4) if p50 is not None else None,
            "itl_p95_ms": round(p95, 4) if p95 is not None else None,
            "itl_ms": [round(x, 4) for x in itl_ms],
            "sha256": sha_ids(gen_ids),
            "gen_ids": gen_ids,
        }

    def close(self) -> int | None:
        proc = self.proc
        if proc is None:
            return None
        rc: int | None = None
        try:
            if proc.poll() is None:
                try:
                    self._send_line("Q", 5.0)
                    # Drain until @@BYE or EOF up to 5s (stderr stats flushed by Q/finish_request paths).
                    bye_deadline = self._clock() + 5.0
                    while True:
                        try:
                            line = read_protocol_line(
                                proc.stdout.fileno(), self.splitter, self._pending, bye_deadline,
                                self._is_alive, None, self._clock, poll_interval=60.0,
                            )
                        except ServeError:
                            break
                        if line.strip().startswith("@@BYE"):
                            break
                except ServeError:
                    pass
                try:
                    rc = proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    # Graceful SIGTERM to the worker leader only (never killpg / cgroup kill).
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    try:
                        rc = proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        try:
                            rc = proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            rc = proc.poll()
            else:
                rc = proc.returncode
        finally:
            _ACTIVE_CLIENTS.discard(self)
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if self._err_file is not None:
                try:
                    self._err_file.flush()
                    self._err_file.close()
                except OSError:
                    pass
                self._err_file = None
            self.proc = None
        return rc

    def __exit__(self, exc_type: Any, exc_value: Any, tb: Any) -> None:
        rc = self.close()
        if exc_type is None and rc not in (0, None):
            raise ServeProtocolError(f"Worker exited rc={rc}, see {self.stderr_path}")


# ---------------------------------------------------------------------------
# Kernel journal / dmesg fault reader and VRAM sampling (live mode only)
# ---------------------------------------------------------------------------


def read_kernel_log_lines() -> tuple[list[str], str]:
    errors: list[str] = []
    for cmd, label in (
        (["journalctl", "-k", "-b", "--no-pager"], "journalctl -k -b"),
        (["dmesg"], "dmesg"),
    ):
        try:
            res = subprocess.run(cmd, text=True, capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"{label}: {exc}")
            continue
        if res.returncode != 0:
            errors.append(f"{label}: rc={res.returncode} {(res.stderr or '')[-300:]}")
            continue
        lines = res.stdout.splitlines() if res.stdout else []
        if lines and any(ln.strip() and not ln.startswith("-- ") for ln in lines):
            return lines, label
        errors.append(f"{label}: empty kernel log output (fail closed)")
    raise JournalCheckError("Could not read kernel fault log: " + " | ".join(errors))


def kernel_fault_lines() -> tuple[list[str], str]:
    lines, source = read_kernel_log_lines()
    return count_fault_lines("\n".join(lines)), source


def check_no_competing_engine() -> None:
    for child in Path("/proc").iterdir():
        if not child.name.isdigit():
            continue
        try:
            comm = (child / "comm").read_text().strip()
        except OSError:
            continue
        if comm in ("b70_engine", "llama-server"):
            raise RuntimeError(f"Competing inference worker running: {comm} pid={child.name}; refusing to share GPU")


def sample_external_vram_gib(card: int, bdf: str) -> float | None:
    """Best-effort instantaneous VRAM (GiB) from Intel sysfs, optional nvidia-smi, or sysman-style files."""
    vals: list[float] = []
    sys_root = Path("/sys/bus/pci/devices") / bdf.lower()
    if sys_root.is_dir():
        for pattern in ("**/mem_info_vram_used", "**/*vram_used_bytes"):
            for f in list(sys_root.glob(pattern))[:4]:
                try:
                    raw = f.read_text().strip()
                    if raw.isdigit():
                        vals.append(int(raw) / float(1 << 30))
                except OSError:
                    pass
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            r = subprocess.run(
                [smi, f"--id={int(card)}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, capture_output=True, timeout=3, check=False,
            )
            if r.returncode == 0:
                m = re.search(r"(\d+(?:\.\d+)?)", r.stdout or "")
                if m:
                    vals.append(float(m.group(1)) / 1024.0)
        except (OSError, subprocess.SubprocessError):
            pass
    return max(vals) if vals else None


# ---------------------------------------------------------------------------
# Live CPU-only tokenization (b70_engine --tokenize-only never initializes SYCL)
# ---------------------------------------------------------------------------


def make_tokenize_fn(binary: str, model: str, timeout: float = 120.0) -> Callable[[str], list[int]]:
    cache: dict[str, list[int]] = {}
    env = os.environ.copy()
    env.pop("ZE_AFFINITY_MASK", None)
    env["B70_DSPARK_STATS"] = "0"
    env["B70_PROF"] = "0"
    env["B70_HOST_CACHE"] = "0"

    def _tok(text: str) -> list[int]:
        key = sha_text(text)
        if key in cache:
            return list(cache[key])
        res = subprocess.run(
            [binary, "--model", model, "--tokenize-only", "--prompt", text],
            text=True, capture_output=True, env=env, timeout=min(timeout, 120.0), check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"--tokenize-only failed rc={res.returncode}: {(res.stderr or '')[-600:]}")
        m = re.search(r"^TOKENS\s+([0-9,]+)\s*$", res.stdout or "", re.M)
        if not m:
            raise RuntimeError(f"No TOKENS line from --tokenize-only: {(res.stdout or '')[-300:]}")
        ids = [int(x) for x in m.group(1).split(",") if x != ""]
        if not ids:
            raise RuntimeError("Tokenized text produced 0 token IDs")
        cache[key] = ids
        return list(ids)

    return _tok


# ---------------------------------------------------------------------------
# Live arm and ABBA block runners
# ---------------------------------------------------------------------------


def _read_stderr_range(path: Path, start: int) -> tuple[str, int]:
    try:
        size = path.stat().st_size
    except OSError:
        return "", start
    if size <= start:
        return "", size
    try:
        with path.open("rb") as f:
            f.seek(start)
            data = f.read(size - start)
        return data.decode("utf-8", "replace"), size
    except OSError:
        return "", start


def run_arm(arm_spec: dict[str, Any], mode: str, prompt_ids_map: dict[str, list[int]],
            prompt_names: Sequence[str], gen: int, args: argparse.Namespace,
            state: dict[str, Any], log_dir: Path, tag: str) -> dict[str, Any]:
    """Run ONE fresh b70_engine process, check faults before/during/after, return full arm receipt."""
    engine = resolve_engine_path(args.engine)
    ctx = int(args.ctx)
    card = int(args.card)
    timeout_s = float(args.timeout)
    arm_name = arm_display_name(arm_spec)

    # Pre-arm check against the single continuous campaign baseline.
    try:
        pre_faults, source = kernel_fault_lines()
    except JournalCheckError:
        state["TOTAL_NEW_GPU_FAULTS"] = -1
        raise
    state["journal_source"] = source
    state["journal_baseline_count"] = len(state["journal_baseline"])
    pre_new = diff_fault_lines(state["journal_baseline"], pre_faults)
    state["journal_new_count"] = max(state.get("journal_new_count", 0), len(pre_new))
    pre_total, pre_ok = combine_fault_totals(len(pre_new), state["stderr_fault_count"], True)
    state["TOTAL_NEW_GPU_FAULTS"] = pre_total
    if pre_new:
        raise GpuFaultError(
            f"New kernel GPU fault(s) detected before {tag} ({arm_name}): {pre_new[:3]}", pre_total
        )
    if not pre_ok:
        raise GpuFaultError(f"Pre-arm fault gate failed for {tag}", pre_total)

    stderr_path = log_dir / f"{tag}_{arm_name}.stderr.log"
    cmd = build_engine_argv(
        engine, args.model, args.draft, ctx, card, mode, arm_spec, prof=bool(args.prof)
    )
    env = make_arm_env(arm_spec, prof=bool(args.prof))
    last_fault_check = [0.0]

    def _mid_fault_check() -> None:
        now = time.monotonic()
        if now - last_fault_check[0] < 4.0:
            return
        last_fault_check[0] = now
        try:
            cur_faults, _ = kernel_fault_lines()
        except JournalCheckError:
            state["TOTAL_NEW_GPU_FAULTS"] = -1
            raise
        new_lines = diff_fault_lines(state["journal_baseline"], cur_faults)
        if new_lines:
            state["journal_new_count"] = max(state.get("journal_new_count", 0), len(new_lines))
            state["TOTAL_NEW_GPU_FAULTS"] = combine_fault_totals(
                len(new_lines), state["stderr_fault_count"], True
            )[0]
            raise GpuFaultError(
                f"GPU fault during {tag} ({arm_name}): {new_lines[:3]}", state["TOTAL_NEW_GPU_FAULTS"]
            )

    jobs_out: dict[str, dict[str, Any]] = {}
    ready_line = ""
    cap_line = ""
    load_s = 0.0
    stderr_offset = 0
    pending_job_name: str | None = None
    cum_state: dict[str, dict[str, int]] = {}

    t_arm0 = time.monotonic()
    try:
        client = ServeClient(
            cmd, env, stderr_path, timeout_s=timeout_s, bdf=args.bdf, ctx=ctx,
            arm_spec=arm_spec, fault_cb=_mid_fault_check,
        )
        with client:
            ready_line = client.ready
            cap_line = client.cap
            load_s = client.load_s

            def _flush_prev_stats() -> None:
                nonlocal stderr_offset, pending_job_name
                chunk, stderr_offset = _read_stderr_range(stderr_path, stderr_offset)
                if pending_job_name is not None and chunk:
                    prev = jobs_out[pending_job_name]
                    # Per-request lines are summed; cumulative snapshot counters take deltas vs prior slice.
                    sub = parse_dspark_stats(chunk, prior_cum=cum_state)
                    cum_state.update(sub.get("cum_last") or {})
                    prev.setdefault("dspark_stats_slices", []).append(
                        {k: v for k, v in sub.items() if k not in ("records", "cum_last")}
                    )
                    prev["dspark_stats"] = _merge_job_stats(prev.get("dspark_stats"), sub)

            for pname in prompt_names:
                out = client.generate(
                    prompt_ids_map[pname], gen, timeout_s, after_reset_ack=_flush_prev_stats
                )
                jobs_out[pname] = out
                pending_job_name = pname
                vram_now = sample_external_vram_gib(card, args.bdf)
                if vram_now is not None:
                    state.setdefault("_arm_vram_samples", {})[arm_name] = max(
                        vram_now, state.get("_arm_vram_samples", {}).get(arm_name, 0.0)
                    )

        # Process exited cleanly after Q; drain remaining stderr bytes for last job stats.
        tail_chunk, stderr_offset = _read_stderr_range(stderr_path, stderr_offset)
        if pending_job_name is not None and tail_chunk:
            prev = jobs_out[pending_job_name]
            sub = parse_dspark_stats(tail_chunk, prior_cum=cum_state)
            cum_state.update(sub.get("cum_last") or {})
            prev.setdefault("dspark_stats_slices", []).append(
                {k: v for k, v in sub.items() if k not in ("records", "cum_last")}
            )
            prev["dspark_stats"] = _merge_job_stats(prev.get("dspark_stats"), sub)
    except GpuFaultError:
        raise
    except (ServeError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        # Record stderr faults BEFORE _mid_fault_check() so mid/post fault totals include them and survive a journal error.
        s_txt = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
        s_faults = count_fault_lines(s_txt)
        state["stderr_fault_count"] += len(s_faults)
        if isinstance(exc, JournalCheckError):
            state["TOTAL_NEW_GPU_FAULTS"] = -1
            raise
        try:
            _mid_fault_check()
            post_faults, _ = kernel_fault_lines()
        except JournalCheckError:
            state["TOTAL_NEW_GPU_FAULTS"] = -1
            raise
        post_new = diff_fault_lines(state["journal_baseline"], post_faults)
        state["journal_new_count"] = max(state.get("journal_new_count", 0), len(post_new))
        tot, ok = combine_fault_totals(state["journal_new_count"], state["stderr_fault_count"], True)
        state["TOTAL_NEW_GPU_FAULTS"] = tot
        if not ok or post_new or s_faults:
            raise GpuFaultError(
                f"GPU fault detected after arm failure ({tag} {arm_name}): journal={len(post_new)} "
                f"stderr={len(s_faults)}; original error={exc}", tot,
            ) from exc
        raise CampaignAbortError(
            f"Arm {tag} ({arm_name}) failed: {type(exc).__name__}: {exc} (log={stderr_path})", tot
        ) from exc

    # Exit code check (graceful Q should exit 0).
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
    s_faults = count_fault_lines(stderr_text)
    state["stderr_fault_count"] += len(s_faults)
    try:
        post_faults, source = kernel_fault_lines()
    except JournalCheckError:
        state["TOTAL_NEW_GPU_FAULTS"] = -1
        raise
    state["journal_source"] = source
    post_new = diff_fault_lines(state["journal_baseline"], post_faults)
    state["journal_new_count"] = max(state.get("journal_new_count", 0), len(post_new))
    tot_faults, faults_ok = combine_fault_totals(state["journal_new_count"], state["stderr_fault_count"], True)
    state["TOTAL_NEW_GPU_FAULTS"] = tot_faults

    bdf_ok, bdfs_found = bdf_verification(cap_line, stderr_text, args.bdf)
    bdf_unknown = not bdfs_found
    vram_cands = [parse_vram_gib(stderr_text), parse_vram_gib(ready_line)]
    ext_v = sample_external_vram_gib(card, args.bdf)
    vram_cands.append(ext_v)
    vram_gib = max([float(v) for v in vram_cands if isinstance(v, (int, float))], default=None)

    dspark_stats = parse_dspark_stats(stderr_text)
    prof = parse_prof_sections(stderr_text)
    agg_jobs_stub = {"jobs": jobs_out}
    agg = arm_aggregate(agg_jobs_stub, prompt_names)
    # Prefer full-process stats for AL (some engines print summary stats at exit/Q).
    if dspark_stats.get("al") is not None:
        agg["al"] = dspark_stats["al"]
    for k in ("drafted", "accepted", "steps", "early_stops", "accept_rate"):
        if dspark_stats.get(k) is not None:
            agg[k] = dspark_stats[k]
    requested_pmin = arm_spec.get("pmin") if arm_spec.get("kind") == "dspark" else None
    if dspark_stats.get("p_min") is not None:
        eff_pmin: float | None = float(dspark_stats["p_min"])
    elif requested_pmin is not None:
        eff_pmin = float(requested_pmin)
    elif arm_spec.get("kind") == "dspark":
        eff_pmin = 0.0  # lfm3_graph.hpp default when B70_LFM3_DSPARK_PMIN is unset
    else:
        eff_pmin = None
    agg["p_min"] = eff_pmin

    if not bdf_ok:
        raise CampaignAbortError(
            f"BDF verification failed on {tag} ({arm_name}): expected {args.bdf.lower()}, found {bdfs_found} "
            f"(cap={cap_line!r}) — refusing to continue on an unexpected GPU",
            tot_faults,
        )
    ok = (
        all(p in jobs_out and jobs_out[p].get("committed_tokens", 0) > 0 for p in prompt_names)
        and bdf_ok
        and faults_ok
    )
    return {
        "ok": bool(ok),
        "arm_name": arm_name,
        "arm_spec": arm_spec,
        "p_min": eff_pmin,
        "requested_pmin": requested_pmin,
        "mode": mode,
        "cmd": cmd,
        "env_overrides": {
            k: env[k] for k in ("B70_DSPARK_STATS", "B70_PROF", "B70_LFM3_DSPARK_PMIN", "B70_PROMPT_LOOKUP", "B70_HOST_CACHE")
            if k in env
        },
        "ready": ready_line,
        "cap": cap_line,
        "bdf_expected": args.bdf.lower(),
        "bdf_found": bdfs_found,
        "bdf_ok": bdf_ok,
        "bdf_unknown": bdf_unknown,
        "load_s": load_s,
        "elapsed_s": round(time.monotonic() - t_arm0, 3),
        "kv": "f16",
        "vram_peak_gib": vram_gib,
        "stderr_faults": len(s_faults),
        "journal_new_cumulative": len(post_new),
        "TOTAL_NEW_GPU_FAULTS": tot_faults,
        "dspark_stats": dspark_stats,
        "prof": prof,
        "aggregate": agg,
        "jobs": jobs_out,
        "stderr_log": str(stderr_path),
    }


def _merge_job_stats(prev: dict[str, Any] | None, sub: dict[str, Any]) -> dict[str, Any]:
    if not sub.get("present"):
        return prev or {}
    if not prev:
        return {k: v for k, v in sub.items() if k not in ("records", "cum_last")}
    out = dict(prev)
    for k in ("drafted", "accepted", "steps", "early_stops", "ms_sum"):
        out[k] = (prev.get(k) or 0) + (sub.get(k) or 0)
    out["n_records"] = (prev.get("n_records") or 0) + (sub.get("n_records") or 0)
    out["present"] = True
    st = out.get("steps") or 0
    acc = out.get("accepted") or 0
    dr = out.get("drafted") or 0
    out["al_computed"] = round((acc + st) / st, 6) if st > 0 else None
    out["al"] = (
        out["al_computed"] if out["al_computed"] is not None
        else (prev.get("al") if prev.get("al") is not None else sub.get("al"))
    )
    out["accept_rate"] = round(acc / dr, 6) if dr > 0 else None
    if sub.get("p_min") is not None:
        out["p_min"] = sub["p_min"]
    return out


def run_abba_block(mode: str, requested_prompt_len: int, prompt_names: Sequence[str],
                   base_prompt_ids: dict[str, list[int]], cand_spec: dict[str, Any],
                   args: argparse.Namespace, state: dict[str, Any], log_dir: Path,
                   block_idx: int) -> dict[str, Any]:
    """Run A0(target) -> B0(cand) -> B1(cand) -> A1(target) with fresh process per arm."""
    ctx = int(args.ctx)
    gen = int(args.gen)
    # Explicit context-budget clamp (recorded transparently) so e.g. --ctx 2048 or P16384/ctx16384 still runs.
    eff_prompt_len = min(requested_prompt_len, ctx - gen)
    if eff_prompt_len < 64:
        raise CampaignAbortError(
            f"--ctx {ctx} too small for --gen {gen} (need ctx-gen >= 64, got {ctx - gen})",
            state.get("TOTAL_NEW_GPU_FAULTS", 0),
        )
    prompt_ids_map: dict[str, list[int]] = {}
    for p in prompt_names:
        base = base_prompt_ids[p]
        if len(base) < requested_prompt_len:
            raise RuntimeError(f"Base prompt {p} has {len(base)} tokens < {requested_prompt_len}")
        prompt_ids_map[p] = base[:eff_prompt_len]

    block_id = (
        f"b{block_idx:03d}_{mode}_P{eff_prompt_len}_{arm_display_name(cand_spec)}"
    )
    print(
        f"[ABBA] {block_id}: A(target no --draft/--spec) -> B({arm_display_name(cand_spec)}) -> B -> A, "
        f"prompt_tokens={eff_prompt_len} gen={gen}",
        flush=True,
    )
    arms: dict[str, Any] = {}
    aborted_error: str | None = None
    for label, role in zip(ABBA_LABELS, ABBA_ROLES):
        spec = make_arm_spec("target_only") if role == "target" else cand_spec
        tag = f"{block_id}_{label}"
        arm = run_arm(spec, mode, prompt_ids_map, prompt_names, gen, args, state, log_dir, tag)
        arms[label] = arm
        print(
            f"  {label} {arm['arm_name']}: decode={arm['aggregate']['decode_tok_s']} tok/s "
            f"prefill={arm['aggregate']['prefill_tok_s']} tok/s "
            f"comp_tok_s={round(arm['aggregate']['completed_tok_s'] or 0, 3)} "
            f"p_min={arm['aggregate'].get('p_min')} AL={arm['aggregate']['al']} "
            f"vram={arm['vram_peak_gib']} faults_cum={arm['TOTAL_NEW_GPU_FAULTS']}",
            flush=True,
        )
        if not arm["ok"]:
            aborted_error = f"{label} arm {arm['arm_name']} failed its validity gates (ok=False)"
            break

    jobs_by_label = {lbl: (arms.get(lbl) or {}).get("jobs") or {} for lbl in ABBA_LABELS}
    parity: dict[str, Any] | None = None
    summaries: dict[str, Any] = {}
    per_prompt_speedup: dict[str, Any] = {}
    if len(arms) == 4:
        parity = evaluate_abba_parity(jobs_by_label, prompt_names, mode)
        for metric in ("decode_tok_s", "completed_tok_s", "prefill_tok_s", "ttft_ms", "itl_p50_ms", "itl_p95_ms"):
            summaries[metric] = _metric_abba(jobs_by_label, prompt_names, metric)
        for p in prompt_names:
            vals = [(jobs_by_label[lbl][p] or {}).get("decode_tok_s") for lbl in ABBA_LABELS]
            if all(isinstance(v, (int, float)) for v in vals):
                per_prompt_speedup[p] = abba_summary([float(v) for v in vals])

    b_aggs = [arms[lbl]["aggregate"] for lbl in ("B0", "B1") if lbl in arms]
    cand_al = mean_or_none([a.get("al") for a in b_aggs])
    b_pmins = [a.get("p_min") for a in b_aggs if a.get("p_min") is not None]
    if b_pmins:
        cand_pmin: float | None = mean_or_none(b_pmins)
    elif cand_spec.get("pmin") is not None:
        cand_pmin = float(cand_spec["pmin"])
    elif cand_spec["kind"] == "dspark":
        cand_pmin = 0.0
    else:
        cand_pmin = None
    b_vrams = [
        (arms[lbl]["aggregate"].get("vram_peak_gib") or arms[lbl].get("vram_peak_gib"))
        for lbl in ("B0", "B1")
        if lbl in arms and (arms[lbl]["aggregate"].get("vram_peak_gib") or arms[lbl].get("vram_peak_gib")) is not None
    ]
    cand_vram_max = max(float(v) for v in b_vrams) if b_vrams else None
    al_ok = bool(cand_al is not None and cand_al > 1.0) if cand_spec["kind"] == "dspark" else None
    prompt_sha_ok = True
    for lbl, arm in arms.items():
        for p in prompt_names:
            if (arm.get("jobs", {}).get(p) or {}).get("prompt_sha256") != sha_ids(prompt_ids_map[p]):
                prompt_sha_ok = False

    faults_now = state.get("TOTAL_NEW_GPU_FAULTS", 0)
    faults_ok = (faults_now == 0)
    passed = bool(
        len(arms) == 4
        and all(a["ok"] for a in arms.values())
        and prompt_sha_ok
        and faults_ok
        and parity is not None
        and parity["parity_ok"]
        and (not args.smoke or cand_spec["kind"] != "dspark" or al_ok)
    )
    block = {
        "block_id": block_id,
        "mode": mode,
        "kv": "f16",
        "temperature": 0.0,
        "requested_prompt_len": requested_prompt_len,
        "effective_prompt_len": eff_prompt_len,
        "prompt_ctx_clamped": eff_prompt_len != requested_prompt_len,
        "gen": gen,
        "ctx": ctx,
        "candidate": arm_display_name(cand_spec),
        "candidate_spec": cand_spec,
        "p_min": round(cand_pmin, 6) if cand_pmin is not None else None,
        "requested_pmin": cand_spec.get("pmin"),
        "vram_cand_max_gib": cand_vram_max,
        "abba_order": list(ABBA_LABELS),
        "prompt_names": list(prompt_names),
        "prompt_sha256": {p: sha_ids(prompt_ids_map[p]) for p in prompt_names},
        "prompt_token_identity_ok": prompt_sha_ok,
        "pass": bool(passed),
        "aborted_error": aborted_error,
        "parity": parity,
        "speedups": summaries,
        "per_prompt_decode_speedup": per_prompt_speedup,
        "candidate_al": round(cand_al, 6) if cand_al is not None else None,
        "candidate_al_ok": al_ok,
        "TOTAL_NEW_GPU_FAULTS": faults_now,
        "arms": arms,
    }
    return block




# ---------------------------------------------------------------------------
# Receipt writers (JSON + Markdown with explicit lfm1.0 license note)
# ---------------------------------------------------------------------------


def build_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "harness": "arcane/tests/bench_lfm25_dspark_abba.py",
        "issue": ISSUE,
        "wave": WAVE,
        "license": LICENSE_ID,
        "license_note": LICENSE_NOTE,
        "model_license": LICENSE_ID,
        "draft_license": LICENSE_ID,
        "model": args.model,
        "draft": args.draft,
        "engine": args.engine,
        "card": int(args.card),
        "bdf": args.bdf,
        "kv": "f16",
        "sampling": "greedy temp=0 (CLI --temp 0 and S temp=0 after every R), seed=0",
        "cache_policy": "fresh process per arm, R before every F, B70_HOST_CACHE=0, @@FED restored=0 and eval=n_prompt verified",
        "quality_policy": {
            "lossless": "exact full committed token-ID parity (including EOS and post-reject continuation) vs target_only A0 and A1",
            "balanced": BALANCED_PARITY_NOTE,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def write_outputs(result: dict[str, Any], out_json: Path | str | None,
                  out_md: Path | str | None) -> None:
    if out_json is not None:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if out_md is not None:
        p = Path(out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_markdown(result), encoding="utf-8")


def render_markdown(r: dict[str, Any]) -> str:
    meta = r.get("metadata") or {}
    lines: list[str] = [
        f"# {meta.get('wave', WAVE)} — LFM2.5-24B-A2B DSpark ABBA & Parity Receipt (Issue #716)",
        "",
        f"**Overall result:** `{'PASS' if r.get('pass') else 'FAIL'}`  |  "
        f"**TOTAL_NEW_GPU_FAULTS:** `{r.get('TOTAL_NEW_GPU_FAULTS', -1)}`  |  "
        f"**Smoke:** `{bool(r.get('smoke'))}`",
        "",
        f"- **License (`lfm1.0`):** {meta.get('license_note', LICENSE_NOTE)}",
        f"- **Model:** `{meta.get('model', '')}`",
        f"- **Draft:** `{meta.get('draft', '')}`",
        f"- **Engine:** `{meta.get('engine', '')}` | Card `{meta.get('card', '')}` (`{meta.get('bdf', '')}`)",
        f"- **KV / sampling:** `{meta.get('kv', 'f16')}` / {meta.get('sampling', 'greedy temp=0')}",
        f"- **Cache policy:** {meta.get('cache_policy', '')}",
        f"- **Journal source:** `{r.get('journal_source', 'n/a')}` (baseline hits={r.get('journal_baseline_count', 0)}, "
        f"cumulative new journal={r.get('journal_new_count', 0)}, stderr fault lines={r.get('stderr_fault_count', 0)})",
        f"- **ABBA order:** `target_only (no --draft, no --spec) -> candidate -> candidate -> target_only` (fresh process per arm, `--kv f16`, greedy `temp=0`)",
        "",
        "## ABBA Blocks",
        "",
        "A = `target_only` mean (A0/A1), B = candidate mean (B0/B1). `prefill_tok_s` and decode `tok/s` are in tokens/s; "
        "`p_min` is the effective DSpark cutoff (`n/a` for non-DSpark candidates); `parity` is the mode parity gate "
        "(`lossless` = full committed token-ID match incl. EOS vs A0/A1; `balanced` = non-bit-exact allowed, see note below); "
        "`VRAM GiB` is the max across B0/B1.",
        "",
        "| Block | Mode | Eff P | Candidate | p_min | prefill_tok_s A | prefill_tok_s B | Prefill speedup | Decode tok/s A | Decode tok/s B | tok/s speedup | Comp ratio | AL | parity | Lossless exact | VRAM GiB | Pass |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for b in r.get("blocks") or []:
        speedups = b.get("speedups") or {}
        sp_dec = speedups.get("decode_tok_s") or {}
        sp_pre = speedups.get("prefill_tok_s") or {}
        sp_cmp = speedups.get("completed_tok_s") or {}
        par = b.get("parity")
        arms_map = b.get("arms") or {}
        b_vrams = [
            (arms_map[l].get("vram_peak_gib") if arms_map[l].get("vram_peak_gib") is not None
             else (arms_map[l].get("aggregate") or {}).get("vram_peak_gib"))
            for l in ("B0", "B1")
            if isinstance(arms_map.get(l), dict)
        ]
        b_vrams = [float(v) for v in b_vrams if isinstance(v, (int, float))]
        vram_val = max(b_vrams) if b_vrams else b.get("vram_cand_max_gib")
        pmin_val = b.get("p_min")
        if pmin_val is None and b.get("candidate_spec") is not None:
            pmin_val = (b.get("candidate_spec") or {}).get("pmin")
        lines.append(
            f"| `{b.get('block_id')}` | {b.get('mode')} | {b.get('effective_prompt_len')} | "
            f"`{b.get('candidate')}` | {_fmt(pmin_val)} | "
            f"{_fmt(sp_pre.get('control_mean'))} | {_fmt(sp_pre.get('candidate_mean'))} | {_fmt_ratio(sp_pre.get('ratio'))} | "
            f"{_fmt(sp_dec.get('control_mean'))} | {_fmt(sp_dec.get('candidate_mean'))} | "
            f"{_fmt_ratio(sp_dec.get('ratio'))} | {_fmt_ratio(sp_cmp.get('ratio'))} | {_fmt(b.get('candidate_al'))} | "
            f"{par.get('parity_ok') if par else 'n/a'} | {par.get('exact_all') if par else 'n/a'} | "
            f"{_fmt(vram_val)} | {'PASS' if b.get('pass') else 'FAIL'} |"
        )
    lines.append("")
    if r.get("smoke"):
        s = r.get("smoke_result") or {}
        lines += [
            "## Smoke Result (`lossless`, target-only vs DSpark spec=7)",
            "",
            f"- `parity_ok`: **{s.get('parity_ok')}** (full committed token IDs including EOS and post-reject continuation)",
            f"- `candidate_al`: **{s.get('candidate_al')}** (`al_ok={s.get('al_ok')}`, AL = average accepted length per verify step)",
            f"- `pass`: **{s.get('pass')}**",
            "",
        ]
    lossless_notes: list[str] = []
    for b in r.get("blocks") or []:
        if b.get("mode") != "lossless":
            continue
        par = b.get("parity") or {}
        if par and not par.get("parity_ok"):
            lossless_notes.append(
                f"- `{b['block_id']}` mismatches (first 10): `{json.dumps((par.get('mismatches') or [])[:10], ensure_ascii=False)}`"
            )
        if b.get("aborted_error"):
            lossless_notes.append(f"- `{b['block_id']}` aborted: {b['aborted_error']}")
    if lossless_notes:
        lines += ["## Lossless Parity Failures / Aborts", ""] + lossless_notes + [""]
    if r.get("abort_reason"):
        lines += ["## Campaign Abort", "", f"`{r['abort_reason']}`", ""]
    lines += [
        "## Balanced Quality Note",
        "",
        BALANCED_PARITY_NOTE,
        "",
    ]
    return "\n".join(lines)


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _fmt_ratio(v: Any) -> str:
    return f"{float(v):.4f}x" if isinstance(v, (int, float)) else "n/a"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_csv_prompts(raw: str) -> list[str]:
    parts = [p.strip() for p in (raw or "").split(",") if p.strip()]
    if not parts:
        raise ValueError("--prompts cannot be empty")
    bad = [p for p in parts if p not in ALL_PROMPTS]
    if bad:
        raise ValueError(f"Unknown --prompts {bad}; allowed: {', '.join(ALL_PROMPTS)}")
    seen: list[str] = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return seen


def parse_csv_ints(raw: str, min_v: int, max_v: int, label: str) -> list[int]:
    out: list[int] = []
    for tok in (raw or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = int(tok)
        except ValueError as exc:
            raise ValueError(f"{label}: non-integer {tok!r}") from exc
        if v < min_v or v > max_v:
            raise ValueError(f"{label}: {v} outside [{min_v}, {max_v}]")
        if v not in out:
            out.append(v)
    if not out:
        raise ValueError(f"{label}: empty list")
    return out


def parse_pmin_values(raw: str | None) -> list[float | None]:
    if raw is None or not str(raw).strip():
        return [None]
    out: list[float | None] = []
    for tok in str(raw).split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = float(tok)
        except ValueError as exc:
            raise ValueError(f"--pmin: invalid float {tok!r}") from exc
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"--pmin: {v} outside [0, 1]")
        if v not in out:
            out.append(v)
    return out or [None]


def selected_prompt_lens(prompt_len_arg: str) -> list[int]:
    if prompt_len_arg == "2048":
        return [2048]
    if prompt_len_arg == "16384":
        return [16384]
    if prompt_len_arg == "both":
        return [2048, 16384]
    raise ValueError(f"Invalid --prompt-len {prompt_len_arg!r}")


def selected_modes(mode_arg: str) -> list[str]:
    if mode_arg in ("lossless", "balanced"):
        return [mode_arg]
    if mode_arg == "both":
        return ["lossless", "balanced"]
    raise ValueError(f"Invalid --mode {mode_arg!r}")


def build_parser() -> argparse.ArgumentParser:
    epilog = """Wave-67 examples (Card 4 default, fresh process per arm, --kv f16, G2 full-ID parity):
  # p_min sweep at specs 5,7 in balanced mode on P2048 (default ctx 20480):
  python3 -B arcane/tests/bench_lfm25_dspark_abba.py --pmin 0.0,0.25,0.35,0.45 --specs 5,7 --mode balanced --prompt-len 2048 --out-json /tmp/w67_sweep_bal.json --out-md /tmp/w67_sweep_bal.md
  # Same p_min sweep in lossless mode (strict full committed token-ID parity gate):
  python3 -B arcane/tests/bench_lfm25_dspark_abba.py --pmin 0.0,0.25,0.35,0.45 --specs 5,7 --mode lossless --prompt-len 2048 --out-json /tmp/w67_sweep_loss.json --out-md /tmp/w67_sweep_loss.md
  # Full P2048 + P16384 ABBA across lossless and balanced:
  python3 -B arcane/tests/bench_lfm25_dspark_abba.py --pmin 0.35 --specs 5,7 --mode both --prompt-len both --out-json /tmp/w67_abba_full.json --out-md /tmp/w67_abba_full.md
"""
    ap = argparse.ArgumentParser(
        description=__doc__, epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--engine", default=DEFAULT_ENGINE, help="b70_engine binary path (default: %(default)s)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Target GGUF (default: %(default)s)")
    ap.add_argument("--draft", default=DEFAULT_DRAFT, help="LiquidAI 328M DSpark GGUF (default: %(default)s)")
    ap.add_argument("--card", type=int, default=DEFAULT_CARD, help="Card index passed via --card (default: %(default)s)")
    ap.add_argument("--bdf", default=DEFAULT_BDF, help="Expected PCI BDF verified via @@CAP pci_bdfs= and stderr (default: %(default)s)")
    ap.add_argument("--mode", choices=("lossless", "balanced", "both"), default="both", help="Quality mode: lossless (exact full token-ID gate), balanced (records parity, no bit-exact gate), or both (default: %(default)s)")
    ap.add_argument("--prompts", default=",".join(ALL_PROMPTS), help=f"Comma list from {','.join(ALL_PROMPTS)} (default: all 5)")
    ap.add_argument("--ctx", type=int, default=DEFAULT_CTX, help="Context size (default: %(default)s, fits P16384 + --gen 192; also supports 2048, 32768)")
    ap.add_argument("--prompt-len", choices=PROMPT_LEN_CHOICES, default=DEFAULT_PROMPT_LEN, help="Prompt length: 2048 | 16384 | both (default: %(default)s)")
    ap.add_argument("--gen", type=int, default=DEFAULT_GEN, help="Max tokens to generate per prompt (default: %(default)s)")
    ap.add_argument("--specs", default=DEFAULT_SPECS, help="Comma list of LFM DSpark draft depths k in 1..7 (default: %(default)s; e.g. 5,7)")
    ap.add_argument("--include-lookup", action="store_true", help="Also compare prompt lookup via --lookup 5 (separate ABBA blocks)")
    ap.add_argument("--pmin", default=None, help="Single float or comma list in [0,1] for B70_LFM3_DSPARK_PMIN sweep, e.g. 0.0,0.25,0.35,0.45 (default: unset = engine default 0.0; every p_min pairs with each --specs depth and --mode in its own ABBA block)")
    ap.add_argument("--prof", action="store_true", help="Set B70_PROF=1 on arms and parse [B70_PROF:...] section breakdowns")
    ap.add_argument("--out-json", default=None, help="Output JSON receipt path")
    ap.add_argument("--out-md", default=None, help="Output Markdown report path")
    ap.add_argument("--log-dir", default=None, help="Directory for per-arm stderr logs (default: <out dir>/logs or /tmp/lfm25_dspark_abba/...)")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Per-run timeout in seconds (default: %(default)s)")
    ap.add_argument("--self-test", action="store_true", help="Pure offline Python unit tests (no GPU, no journalctl, no engine runs)")
    ap.add_argument("--smoke", action="store_true", help="Quick 1-prompt Lossless parity + AL check: target-only vs DSpark spec=7")
    return ap


def validate_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.ctx <= 0:
        ap.error("--ctx must be a positive integer")
    if args.card < 0:
        ap.error("--card must be >= 0")
    if not RE_BDF.fullmatch(args.bdf):
        ap.error(f"--bdf must look like 0000:a3:00.0, got {args.bdf!r}")
    if args.gen < 1:
        ap.error("--gen must be >= 1")
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        ap.error("--timeout must be a finite positive number of seconds")
    try:
        args.prompt_list = ["code"] if args.smoke else parse_csv_prompts(args.prompts)
        args.spec_list = [7] if args.smoke else parse_csv_ints(args.specs, 1, 7, "--specs")
        args.pmin_list = [None] if args.smoke else parse_pmin_values(args.pmin)
    except ValueError as exc:
        ap.error(str(exc))
    args.mode_list = ["lossless"] if args.smoke else selected_modes(args.mode)
    args.prompt_len_list = [2048] if args.smoke else selected_prompt_lens(args.prompt_len)
    if args.ctx - args.gen < 64:
        ap.error(f"--ctx {args.ctx} leaves only {args.ctx - args.gen} positions after --gen {args.gen} (need >= 64)")


# ---------------------------------------------------------------------------
# Live campaign entry point
# ---------------------------------------------------------------------------


def _default_out_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if args.out_json:
        j = Path(args.out_json).resolve()
        m = Path(args.out_md).resolve() if args.out_md else j.with_suffix(".md")
        log_dir = Path(args.log_dir).resolve() if args.log_dir else j.parent / f"logs_{stamp}"
        return j, m, log_dir
    base = Path(args.log_dir).resolve().parent if args.log_dir else Path("/tmp/lfm25_dspark_abba") / f"run_{stamp}"
    j = base / "receipt.json"
    m = Path(args.out_md).resolve() if args.out_md else (base / "summary.md")
    log_dir = Path(args.log_dir).resolve() if args.log_dir else (base / "logs")
    return j, m, log_dir


def run_live(args: argparse.Namespace) -> int:
    if args.card != 4 or args.bdf.lower() != DEFAULT_BDF:
        print(f"NOTE: running with card={args.card} bdf={args.bdf} (Wave-66 default is card 4 / {DEFAULT_BDF})", flush=True)
    engine = resolve_engine_path(args.engine)
    args.engine = engine
    for label, p in (("engine", engine), ("model", args.model)):
        if not Path(p).is_file():
            raise SystemExit(f"Preflight error: {label} not found: {p}")
    if not Path(args.draft).is_file():
        raise SystemExit(f"Preflight error: DSpark draft GGUF not found: {args.draft}")
    if args.ctx - args.gen < 64:
        raise SystemExit(f"Preflight error: --ctx {args.ctx} - --gen {args.gen} < 64 leaves no decode room")

    out_json, out_md, log_dir = _default_out_paths(args)
    log_dir.mkdir(parents=True, exist_ok=True)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    state: dict[str, Any] = {
        "journal_baseline": [],
        "journal_baseline_count": 0,
        "journal_new_count": 0,
        "stderr_fault_count": 0,
        "journal_source": None,
        "TOTAL_NEW_GPU_FAULTS": 0,
    }

    result: dict[str, Any] = {
        "metadata": build_metadata(args),
        "pass": False,
        "overall_ok": False,
        "smoke": bool(args.smoke),
        "mode_arg": args.mode,
        "prompts": args.prompt_list,
        "specs": args.spec_list,
        "pmin": args.pmin_list,
        "include_lookup": bool(args.include_lookup),
        "ctx": args.ctx,
        "gen": args.gen,
        "timeout_s": args.timeout,
        "prof": bool(args.prof),
        "TOTAL_NEW_GPU_FAULTS": 0,
        "blocks": [],
        "abort_reason": None,
        "aborted": False,
    }

    try:
        check_no_competing_engine()
        baseline_faults, source = kernel_fault_lines()
        state["journal_baseline"] = baseline_faults
        state["journal_baseline_count"] = len(baseline_faults)
        state["journal_source"] = source
        print(f"Journal source={source}, baseline fault lines={len(baseline_faults)}", flush=True)

        tok_fn = make_tokenize_fn(engine, args.model, timeout=max(120.0, float(args.timeout)))
        max_req_pl = max(args.prompt_len_list)
        base_prompt_ids = {
            p: build_prompt_ids_from_parts(PROMPT_PARTS[p], max_req_pl, tok_fn)
            for p in args.prompt_list
        }
        print(f"Tokenized {len(base_prompt_ids)} prompt kinds to {max_req_pl} base IDs (CPU --tokenize-only)", flush=True)

        idx = 0
        for mode in args.mode_list:
            for req_pl in args.prompt_len_list:
                # DSpark candidates per pmin sweep value, each in its own matched ABBA block.
                for pmin in args.pmin_list:
                    for k in args.spec_list:
                        idx += 1
                        cand = make_arm_spec("dspark", spec_k=k, pmin=pmin)
                        blk = run_abba_block(
                            mode, req_pl, args.prompt_list, base_prompt_ids, cand, args, state, log_dir, idx
                        )
                        result["blocks"].append(blk)
                        result["TOTAL_NEW_GPU_FAULTS"] = state["TOTAL_NEW_GPU_FAULTS"]
                        write_outputs(result, out_json, out_md)  # checkpoint after every block
                        if not blk["pass"]:
                            # Lossless parity failure or non-clean arm is a campaign gate failure (not an infra abort).
                            print(f"[ABBA] Block {blk['block_id']} PASS=False (continuing remaining preregistered blocks)", flush=True)
                if args.include_lookup and not args.smoke:
                    idx += 1
                    cand_lu = make_arm_spec("lookup", lookup_k=LOOKUP_K)
                    blk = run_abba_block(
                        mode, req_pl, args.prompt_list, base_prompt_ids, cand_lu, args, state, log_dir, idx
                    )
                    result["blocks"].append(blk)
                    result["TOTAL_NEW_GPU_FAULTS"] = state["TOTAL_NEW_GPU_FAULTS"]
                    write_outputs(result, out_json, out_md)

        result["pass"] = bool(
            result["blocks"] and all(b["pass"] for b in result["blocks"]) and state["TOTAL_NEW_GPU_FAULTS"] == 0
        )
        if args.smoke and result["blocks"]:
            b0 = result["blocks"][0]
            par = b0.get("parity") or {}
            result["smoke_result"] = {
                "parity_ok": bool(par.get("parity_ok")),
                "exact_match": bool(par.get("exact_all")),
                "candidate_al": b0.get("candidate_al"),
                "al_ok": b0.get("candidate_al_ok"),
                "pass": bool(b0.get("pass")),
            }
            # Markdown renders top-level `smoke` details from smoke_result if present.
            result["smoke_detail"] = result["smoke_result"]
    except JournalCheckError as exc:
        # Fail closed: a journal read failure must never leave TOTAL_NEW_GPU_FAULTS at 0 in the final receipt.
        state["TOTAL_NEW_GPU_FAULTS"] = -1
        result["TOTAL_NEW_GPU_FAULTS"] = -1
        result["aborted"] = True
        result["abort_reason"] = f"JournalCheckError: {exc}"
        result["pass"] = False
    except (GpuFaultError, CampaignAbortError) as exc:
        result["aborted"] = True
        result["abort_reason"] = f"{type(exc).__name__}: {exc}"
        result["pass"] = False
    except KeyboardInterrupt as exc:
        result["aborted"] = True
        result["abort_reason"] = f"KeyboardInterrupt: {exc}"
        result["pass"] = False
    finally:
        result["TOTAL_NEW_GPU_FAULTS"] = state.get("TOTAL_NEW_GPU_FAULTS", -1)
        result["journal_source"] = state.get("journal_source")
        result["journal_baseline_count"] = state.get("journal_baseline_count", 0)
        result["journal_new_count"] = state.get("journal_new_count", 0)
        result["stderr_fault_count"] = state.get("stderr_fault_count", 0)
        result["overall_ok"] = bool(result["pass"])
        # Unregister signal handlers back to defaults is unnecessary for short-lived process exit.
        write_outputs(result, out_json, out_md)
        print(render_markdown(result), flush=True)
        print(
            f"TOTAL_NEW_GPU_FAULTS={result['TOTAL_NEW_GPU_FAULTS']} "
            f"pass={result['pass']} out_json={out_json} out_md={out_md}",
            flush=True,
        )
    return 0 if result["pass"] else 1


# ---------------------------------------------------------------------------
# Pure offline self-test (never touches GPU, journalctl/dmesg, or engine binaries)
# ---------------------------------------------------------------------------


class _FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _ScriptedServeClient(ServeClient):
    """Offline ServeClient driving the exact R/S/F/G state machine from a scripted reply queue."""

    def __init__(self, script: list[Any], clock: _FakeClock) -> None:
        super().__init__(["fake_engine", "--serve"], {}, Path("/tmp/unused"), 30.0, clock=clock)
        self.script = list(script)
        self.sent: list[str] = []
        self.clock = clock

    def _send_line(self, s: str, timeout_s: float | None = None) -> None:
        self.sent.append(s)

    def _recv_protocol(self, deadline: float) -> str:
        if not self.script:
            raise ServeEOFError("Script exhausted (simulated EOF)")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        dt = getattr(item, "dt", 0.0)
        if isinstance(item, tuple):
            val, dt = item
            self.clock.advance(float(dt))
            item = val
        self.clock.advance(0.002)
        if isinstance(item, str) and item.startswith("@@ERR"):
            raise ServeProtocolError(f"Engine error: {item}")
        if item == "EOF":
            raise ServeEOFError("Simulated EOF from worker")
        return str(item)


def run_self_test() -> int:
    checks = 0
    failures = 0

    def ck(cond: bool, label: str) -> None:
        nonlocal checks, failures
        checks += 1
        if not cond:
            failures += 1
            print(f"SELF_TEST FAIL: {label}")

    # 1. Line framing & serve line parsing ---------------------------------
    sp = LineSplitter()
    ck(sp.feed(b"@@READY arch=lfm3 ctx=20480 kv=f") == [], "splitter partial 1 yields nothing")
    ck(sp.feed(b"16 slots=1\r\n@@TOK 12\n@@E") == ["@@READY arch=lfm3 ctx=20480 kv=f16 slots=1", "@@TOK 12"], "splitter CRLF + multi-line")
    ck(sp.feed(b"OS 7\n") == ["@@EOS 7"], "splitter fragment completion")

    fed = parse_fed_line("@@FED 2048 123 456.78 restored=0 eval=2048 restore_ms=0.00")
    ck(fed["n"] == 2048 and fed["first"] == 123 and abs(fed["ms"] - 456.78) < 1e-6, "parse_fed_line basic")
    ck(fed["restored"] == 0 and fed["eval"] == 2048, "parse_fed_line restored/eval")
    done = parse_done_line("@@DONE 192 1234.56")
    ck(done["n"] == 192 and abs(done["ms"] - 1234.56) < 1e-6 and done["reason"] is None, "parse_done_line basic")
    done2 = parse_done_line("@@DONE 40 222.0 reason=context")
    ck(done2["reason"] == "context", "parse_done_line reason=context")
    done_eos0 = parse_done_line("@@DONE 0 0.00")
    ck(done_eos0["n"] == 0 and done_eos0["ms"] == 0.0 and done_eos0["reason"] is None, "parse_done_line accepts immediate-EOS @@DONE 0 0.00 (ms >= 0)")

    for bad_line, fn in (
        ("@@FED x y z", parse_fed_line),
        ("@@FED 10 5 12.0", parse_fed_line),  # missing restored/eval
        ("@@FED 10 5 -1 restored=0 eval=10", parse_fed_line),
        ("@@DONE", parse_done_line),
        ("@@DONE 10 nan", parse_done_line),
        ("@@DONE 0 -0.01", parse_done_line),
        ("@@DONE -1 5.0", parse_done_line),
    ):
        try:
            fn(bad_line)
            ck(False, f"{fn.__name__} should reject {bad_line!r}")
        except ServeProtocolError:
            ck(True, f"{fn.__name__} rejects {bad_line!r}")

    ready_ok = "@@READY arch=lfm3 ctx=20480 kv=f16 vocab=65536 eos=7 tp=1 slots=1 mtp=7 mtp_adaptive=0 tok=1 spec=dspark wide_mtp=0"
    ck(validate_ready(ready_ok, 20480, "dspark", 7) == [], "validate_ready dspark ok")
    ck(validate_ready(ready_ok.replace("kv=f16", "kv=q8_0"), 20480, "dspark", 7) != [], "validate_ready rejects q8_0 KV")
    ck(validate_ready(ready_ok, 8192, "dspark", 7) != [], "validate_ready rejects wrong ctx")
    ready_t = "@@READY arch=lfm3 ctx=2048 kv=f16 vocab=65536 eos=7 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0"
    ck(validate_ready(ready_t, 2048, "target_only", 0) == [], "validate_ready target_only ok")
    ck(validate_ready(ready_t, 2048, "dspark", 7) != [], "validate_ready rejects mtp=0 on dspark spec=7")

    ready_lu = "@@READY arch=lfm3 ctx=2048 kv=f16 vocab=65536 eos=7 tp=1 slots=1 mtp=5 mtp_adaptive=0 tok=1 spec=lookup wide_mtp=0"
    ready_lu_mtp0 = ready_lu.replace("mtp=5", "mtp=0")
    ready_lu_wrong_k = ready_lu.replace("mtp=5", "mtp=3")
    ready_lu_dspark = ready_lu.replace("spec=lookup", "spec=dspark")
    ck(validate_ready(ready_lu, 2048, "lookup", 0, lookup_k=5) == [], "validate_ready lookup ok with mtp=5 spec=lookup")
    ck(validate_ready(ready_lu_mtp0, 2048, "lookup", 0, lookup_k=5) == [], "validate_ready lookup ok with mtp=0 spec=lookup")
    ck(validate_ready(ready_lu_wrong_k, 2048, "lookup", 0, lookup_k=5) != [], "validate_ready lookup rejects wrong mtp depth (mtp=3 for lookup 5)")
    ck(validate_ready(ready_lu_dspark, 2048, "lookup", 0, lookup_k=5) != [], "validate_ready lookup rejects spec=dspark")
    ck(validate_ready(ready_t, 2048, "lookup", 0, lookup_k=5) != [], "validate_ready lookup rejects target_only ready line")

    cap = "@@CAP g2=1 sampling=0 host_cache=0 lookup=1 pci_bdfs=0000:a3:00.0"
    ck(extract_bdfs(cap, "") == ["0000:a3:00.0"], "extract_bdfs from @@CAP pci_bdfs")
    ck(bdf_verification(cap, "", "0000:a3:00.0")[0] is True, "bdf_verification match")
    ck(bdf_verification(cap, "", "0000:43:00.0")[0] is False, "bdf_verification mismatch")
    ck(bdf_verification("", "Loaded on card 0 (0000:43:00.0)", "0000:43:00.0")[0] is True, "bdf_verification fallback stderr")

    # Real OS pipe tests for nonblocking read + deadline + EOF (no subprocess, no GPU).
    rfd, wfd = os.pipe()
    try:
        os.set_blocking(rfd, False)
        os.write(wfd, b"@@TOK 11\n@@TOK 22\n")
        sp2, pend2 = LineSplitter(), []
        ck(read_protocol_line(rfd, sp2, pend2, time.monotonic() + 1.0, lambda: True) == "@@TOK 11", "pipe read line 1")
        ck(read_protocol_line(rfd, sp2, pend2, time.monotonic() + 1.0, lambda: True) == "@@TOK 22", "pipe read buffered line 2")
        t_start = time.monotonic()
        try:
            read_protocol_line(rfd, sp2, pend2, time.monotonic() + 0.05, lambda: True)
            ck(False, "pipe read must time out on idle pipe")
        except ServeTimeoutError:
            ck(time.monotonic() - t_start < 1.0, "pipe timeout bounded without hang")
        os.close(wfd)
        wfd = -1
        try:
            read_protocol_line(rfd, sp2, pend2, time.monotonic() + 1.0, lambda: False)
            ck(False, "pipe read must raise EOF on closed writer")
        except ServeEOFError:
            ck(True, "pipe read raises ServeEOFError on EOF without hang")
    finally:
        os.close(rfd)
        if wfd >= 0:
            os.close(wfd)

    # write_all_deadline on real pipe with small capacity/reader drain
    r2, w2 = os.pipe()
    try:
        os.set_blocking(w2, False)
        write_all_deadline(w2, b"x" * 4096, time.monotonic() + 1.0)
        ck(len(os.read(r2, 8192)) == 4096, "write_all_deadline writes complete payload")
    finally:
        os.close(r2)
        os.close(w2)

    # Scripted generate: EOS accounting, ITL, TTFT, prefill tok/s.
    fc = _FakeClock()
    script_normal: list[Any] = [
        "@@OK", "@@OK",                      # R, S temp=0
        ("@@FED 3 101 30.0 restored=0 eval=3 restore_ms=0.00", 0.030),
        ("@@TOK 101", 0.010), ("@@TOK 202", 0.020), ("@@TOK 303", 0.020), ("@@EOS 7", 0.010),
        "@@DONE 3 45.0",
    ]
    c_norm = _ScriptedServeClient(script_normal, fc)
    g = c_norm.generate([10, 20, 30], 10, 5.0)
    ck("G2 10" in c_norm.sent and "G 10" not in c_norm.sent, "generate sends G2 (not legacy G) so engine emits reason=context")
    ck(g["gen_ids"] == [101, 202, 303, 7], "generate includes EOS token id in committed gen_ids")
    ck(g["eos"] is True and g["done_n"] == 3 and g["committed_tokens"] == 4, "generate done_n vs committed_tokens with EOS")
    ck(abs(g["prefill_tok_s"] - 100.0) < 1e-6, "generate prefill tok/s = 3 / 30ms * 1000")
    ck(g["ttft_ms"] is not None and 30.0 < g["ttft_ms"] < 60.0, "generate TTFT measured from F start to first token")
    ck(g["itl_p50_ms"] is not None and g["itl_p95_ms"] is not None and g["itl_p95_ms"] >= g["itl_p50_ms"], "generate ITL p50/p95")
    ck(g["sha256"] == sha_ids([101, 202, 303, 7]), "generate sha256 matches sha_ids")

    # Post-reject continuation (multiple tokens emitted from one verify step then target continuation).
    fc2 = _FakeClock()
    script_rej = [
        "@@OK", "@@OK", "@@FED 2 50 10.0 restored=0 eval=2",
        "@@TOK 50", "@@TOK 51", "@@TOK 99", "@@TOK 100", "@@TOK 101", "@@DONE 5 30.0",
    ]
    g_rej = _ScriptedServeClient(script_rej, fc2).generate([1, 2], 5, 5.0)
    ck(g_rej["gen_ids"] == [50, 51, 99, 100, 101] and g_rej["eos"] is False, "generate captures full post-reject continuation")

    # @@ERR after partial @@TOK must raise ServeProtocolError immediately, never wait for @@DONE.
    fc3 = _FakeClock()
    script_err_mid = ["@@OK", "@@OK", "@@FED 2 50 10.0 restored=0 eval=2", "@@TOK 50", "@@ERR failed G: boom"]
    try:
        _ScriptedServeClient(script_err_mid, fc3).generate([1, 2], 10, 5.0)
        ck(False, "@@ERR mid-G must raise ServeProtocolError")
    except ServeProtocolError as exc:
        ck("boom" in str(exc), "@@ERR mid-G message preserved without hang")

    # EOF after partial @@TOK raises ServeEOFError cleanly.
    fc4 = _FakeClock()
    script_eof_mid = ["@@OK", "@@OK", "@@FED 2 50 10.0 restored=0 eval=2", "@@TOK 50", "EOF"]
    try:
        _ScriptedServeClient(script_eof_mid, fc4).generate([1, 2], 10, 5.0)
        ck(False, "EOF mid-G must raise ServeEOFError")
    except ServeEOFError:
        ck(True, "EOF mid-G raises ServeEOFError without hang")

    # Cached prefill must be refused (restored != 0 or eval != n).
    for fed_bad in ("@@FED 2 50 5.0 restored=2 eval=0", "@@FED 2 50 5.0 restored=0 eval=1"):
        try:
            _ScriptedServeClient(["@@OK", "@@OK", fed_bad], _FakeClock()).generate([1, 2], 4, 5.0)
            ck(False, f"cached prefill must be rejected: {fed_bad}")
        except ServeProtocolError:
            ck(True, f"cached prefill rejected: {fed_bad}")

    # Count mismatch (silent truncation without EOS or reason=context) rejected.
    try:
        _ScriptedServeClient(
            ["@@OK", "@@OK", "@@FED 2 50 5.0 restored=0 eval=2", "@@TOK 50", "@@DONE 1 5.0"], _FakeClock()
        ).generate([1, 2], 10, 5.0)
        ck(False, "early non-EOS truncation without reason=context must fail")
    except ServeProtocolError:
        ck(True, "early non-EOS truncation rejected")

    # max_ctx stop via G2 reason=context without EOS and n < count must pass cleanly (no false ServeProtocolError).
    fc_ctx = _FakeClock()
    script_ctx = [
        "@@OK", "@@OK", "@@FED 1990 50 10.0 restored=0 eval=1990",
        "@@TOK 50", "@@TOK 51", "@@TOK 52", "@@TOK 53", "@@TOK 54",
        "@@DONE 5 20.0 reason=context",
    ]
    c_ctx = _ScriptedServeClient(script_ctx, fc_ctx)
    g_ctx = c_ctx.generate([9] * 1990, 64, 5.0)
    ck(g_ctx["done_n"] == 5 and g_ctx["eos"] is False and g_ctx["stop_reason"] == "context", "G2 max_ctx stop reason=context accepted without false error")

    # Immediate EOS on pending prediction: @@EOS then @@DONE 0 0.00.
    script_imm_eos = [
        "@@OK", "@@OK", "@@FED 2 7 5.0 restored=0 eval=2", "@@EOS 7", "@@DONE 0 0.00",
    ]
    g_imm = _ScriptedServeClient(script_imm_eos, _FakeClock()).generate([1, 2], 16, 5.0)
    ck(g_imm["eos"] is True and g_imm["done_n"] == 0 and g_imm["committed_tokens"] == 1 and g_imm["decode_tok_s"] == 0.0, "immediate EOS with @@DONE 0 0.00 handled cleanly")

    # 2. ABBA math ----------------------------------------------------------
    s = abba_summary([100.0, 150.0, 130.0, 110.0])
    ck(abs(s["control_mean"] - 105.0) < 1e-9, "abba control mean = (A0+A1)/2")
    ck(abs(s["candidate_mean"] - 140.0) < 1e-9, "abba candidate mean = (B0+B1)/2")
    ck(abs(s["speedup"] - 140.0 / 105.0) < 1e-5, "abba speedup = mean_B / mean_A")
    ck(abs(s["delta_pct"] - (100.0 * (140.0 / 105.0 - 1.0))) < 1e-3, "abba delta_pct consistent with ratio")
    try:
        abba_summary([1.0, 2.0, 3.0])
        ck(False, "abba_summary wrong length must raise")
    except ValueError:
        ck(True, "abba_summary rejects non-4 length")
    ck(ABBA_LABELS == ("A0", "B0", "B1", "A1") and ABBA_ROLES == ("target", "cand", "cand", "target"), "ABBA order labels/roles")

    # 3. Parity checker -----------------------------------------------------
    ref = [10, 11, 12, 13, 7]  # includes EOS=7 at end
    same = compare_token_sequences(ref, list(ref), "lossless")
    ck(same["pass"] and same["exact_match"] and same["sha256_match"] and same["common_prefix"] == 5, "lossless exact incl EOS passes")

    # Post-reject continuation mismatch at index 2: prefix matches [10, 11] then diverges.
    cand_bad = [10, 11, 99, 13, 7]
    bad_cmp = compare_token_sequences(ref, cand_bad, "lossless")
    ck(not bad_cmp["pass"] and bad_cmp["first_mismatch"] == 2 and bad_cmp["common_prefix"] == 2, "lossless catches post-reject divergence at index 2")
    ck(abs(bad_cmp["prefix_agreement"] - 2.0 / 5.0) < 1e-5, "prefix agreement fraction exact")

    # Dropped EOS fails lossless.
    no_eos = compare_token_sequences(ref, ref[:-1], "lossless")
    ck(not no_eos["pass"] and no_eos["first_mismatch"] == 4 and not no_eos["sha256_match"], "missing EOS fails lossless parity")

    # Balanced rounding difference: exact_match False, sha256 False, parity NOT failed and bit_exact_claimed False.
    bal = compare_token_sequences(ref, [10, 11, 77, 78, 79], "balanced")
    ck(not bal["exact_match"] and not bal["sha256_match"] and bal["pass"] is True, "balanced records divergence without failing exactness")
    ck(bal["bit_exact_claimed"] is False and bal["common_prefix"] == 2, "balanced never claims bit-exactness")

    # Full ABBA parity aggregation.
    prompts = ("code", "math")
    j_ok = {lbl: {p: {"gen_ids": list(ref), "sha256": sha_ids(ref)} for p in prompts} for lbl in ABBA_LABELS}
    p_ok = evaluate_abba_parity(j_ok, prompts, "lossless")
    ck(p_ok["parity_ok"] and p_ok["exact_all"] and p_ok["control_repeat_exact"], "ABBA parity all exact passes")

    j_b1_diff = {lbl: {p: {"gen_ids": list(ref), "sha256": sha_ids(ref)} for p in prompts} for lbl in ABBA_LABELS}
    j_b1_diff["B1"]["math"] = {"gen_ids": [10, 11, 77, 13, 7], "sha256": sha_ids([10, 11, 77, 13, 7])}
    p_bad = evaluate_abba_parity(j_b1_diff, prompts, "lossless")
    ck(not p_bad["parity_ok"] and not p_bad["exact_all"] and len(p_bad["mismatches"]) == 2, "lossless fails when either B1 differs from A0/A1")

    j_bal = {lbl: {p: {"gen_ids": list(ref) + ([1] if lbl.startswith("B") else []), "sha256": sha_ids(ref)} for p in prompts} for lbl in ABBA_LABELS}
    for lbl in ("B0", "B1"):
        for p in prompts:
            j_bal[lbl][p]["gen_ids"] = [10, 11, 42, 13, 7]
            j_bal[lbl][p]["sha256"] = sha_ids(j_bal[lbl][p]["gen_ids"])
    pb = evaluate_abba_parity(j_bal, prompts, "balanced")
    ck(pb["parity_ok"] and not pb["exact_all"] and not pb["bit_exact_claimed"] and pb["mean_prefix_agreement"] is not None, "balanced ABBA records parity without claiming exactness")

    # 4. Fault checker ------------------------------------------------------
    sample_journal = "\n".join([
        "Dec 29 00:00:01 host kernel: xe 0000:a3:00.0: [drm] Fault response on engine 0",
        "Dec 29 00:00:02 host kernel: xe 0000:a3:00.0: GT0: CAT error",
        "Dec 29 00:00:03 host kernel: xe 0000:a3:00.0: Engine reset",
        "Dec 29 00:00:04 host kernel: GPU HANG: ecode",
        "Dec 29 00:00:05 host kernel: page fault at 0xdeadbeef",
        "Dec 29 00:00:06 host kernel: ZE_RESULT_ERROR_DEVICE_LOST",
        "Dec 29 00:00:07 host kernel: GPU coredump created",
        "INFO normal message gpu faults=0",
        "INFO driver initialized without errors",
    ])
    hits = count_fault_lines(sample_journal)
    ck(len(hits) == 7, f"fault regex counts 7 real faults and ignores benign lines (got {len(hits)})")
    added = diff_fault_lines(hits[:3], hits[:3] + ["Dec 29 00:00:08 new Fault response"])
    ck(added == ["Dec 29 00:00:08 new Fault response"], "diff_fault_lines adds only new lines and leaves baseline untouched")
    dup_base = ["same Fault response", "same Fault response"]
    dup_after = ["same Fault response", "same Fault response", "same Fault response"]
    ck(len(diff_fault_lines(dup_base, dup_after)) == 1, "diff_fault_lines multiset catches repeated identical fault lines")
    ck(diff_fault_lines(hits, hits[:-1]) == [], "diff_fault_lines never negative when count decreases")
    ck(combine_fault_totals(0, 0, True) == (0, True), "combine_fault_totals clean")
    ck(combine_fault_totals(2, 0, True) == (2, False), "combine_fault_totals journal fault fails clean gate")
    ck(combine_fault_totals(0, 1, True) == (1, False), "combine_fault_totals stderr fault fails clean gate")
    ck(combine_fault_totals(0, 0, False) == (-1, False), "combine_fault_totals fails closed on unreadable journal")

    # 5. DSpark stats / PROF / VRAM parsers ---------------------------------
    st1 = parse_dspark_stats(
        "[LFM3] DSpark stats: steps=100 drafted=500 accepted=350 AL=4.50 early_stops=12 conf=0.82 ms=1500.25\n"
        "[LFM3] DSpark stats: steps=50 drafted=200 accepted=120 AL=3.4 early_stops=3 conf=0.78 ms=600.25\n"
        "[b70_engine] loaded ok\n"
    )
    ck(st1["present"] and st1["n_records"] == 2, "dspark stats detects 2 records")
    ck(st1["drafted"] == 700 and st1["accepted"] == 470 and st1["steps"] == 150, "dspark stats sums drafted/accepted/steps")
    ck(st1["early_stops"] == 15, "dspark stats sums early_stops")
    ck(abs(st1["al"] - (620.0 / 150.0)) < 1e-5 and abs(st1["al_computed"] - (620.0 / 150.0)) < 1e-5, "dspark stats AL prefers computed (accepted+steps)/steps over reported AL")
    ck(abs(st1["al_reported_mean"] - 3.95) < 1e-5, "dspark stats keeps al_reported_mean for diagnostics only")
    ck(abs(st1["accept_rate"] - 470.0 / 700.0) < 1e-5, "dspark stats accept_rate = accepted/drafted")
    ck(abs(st1["ms_sum"] - 2100.5) < 1e-6 and abs(st1["conf_mean"] - 0.80) < 1e-6, "dspark stats ms_sum and conf_mean")

    st2 = parse_dspark_stats(
        "DSpark request: proposed=100 accepted=60 steps=40 verify_ms=50.25 mean_conf=0.77 early_stop=2\n"
        "[DeepSeek41] DSpark conf_stats: drafts=40 observations=200 mean_conf=0.5,0.6,0.7 accepted_by_pos=1,2\n"
    )
    ck(st2["drafted"] == 100 and st2["accepted"] == 60 and st2["steps"] == 40 and st2["early_stops"] == 2, "dspark stats alternate proposed/early_stop keys")
    ck(st2["al_reported_mean"] is None and st2["al"] is not None and abs(st2["al"] - (100.0 / 40.0)) < 1e-4, "dspark stats computes AL=(accepted+steps)/steps when AL absent")
    ck(st2["ms_sum"] == 50.25 and st2["conf_mean"] == 0.77, "dspark stats avoids parsing comma-vector mean_conf and verify_ms alias")
    st3 = parse_dspark_stats("[b70_engine] spec=dspark(k=5) draft=/x.gguf\n")
    ck(not st3["present"] and st3["al"] is None, "dspark stats ignores banner-only dspark lines")

    # Real lfm3 key=value format ([DSPARK_STATS] ... al=... avg_conf=...).
    st_lfm = parse_dspark_stats(
        "[DSPARK_STATS] steps=20 drafted=100 accepted=80 al=5.0000 early_stops=3 avg_conf=0.8125\n"
        "[DSPARK_STATS] steps=10 drafted=40 accepted=10 al=2.0000 early_stops=1 avg_conf=nan\n"
    )
    ck(st_lfm["present"] and st_lfm["steps"] == 30 and st_lfm["drafted"] == 140 and st_lfm["accepted"] == 90, "lfm3 DSPARK_STATS lowercase al/avg_conf parsed")
    ck(st_lfm["early_stops"] == 4 and abs(st_lfm["al"] - (120.0 / 30.0)) < 1e-5, "lfm3 DSPARK_STATS al uses computed AL and skips nan avg_conf")
    ck(st_lfm["conf_mean"] is not None and abs(st_lfm["conf_mean"] - 0.8125) < 1e-6, "lfm3 avg_conf parsed and nan ignored")

    # Unweighted reported AL must never win over weighted computed AL.
    st_w = parse_dspark_stats(
        "[LFM3] DSpark stats: steps=100 drafted=500 accepted=450 AL=5.50 early_stops=0\n"
        "[LFM3] DSpark stats: steps=10 drafted=10 accepted=1 AL=1.20 early_stops=0\n"
    )
    ck(st_w["al_reported_mean"] is not None and abs(st_w["al_reported_mean"] - 3.35) < 1e-5 and abs(st_w["al"] - 5.1) < 1e-5, "dspark stats weighted al_computed (5.1) beats unweighted reported mean (3.35)")

    # Repo prose format: spec dspark(k=5): N verify steps, M drafted, K accepted (P%), T tokens/step, ...
    prose1 = "[DeepSeek41] spec dspark(k=5): 40 verify steps, 100 drafted, 60 accepted (60.0%), 4.00 tokens/step, 2 empty drafts (1 reject) | draft 0.100 s, verify 0.200 s, inject 100 rows 0.010 s\n"
    st_prose1 = parse_dspark_stats(prose1)
    ck(st_prose1["present"] and st_prose1["steps"] == 40 and st_prose1["drafted"] == 100 and st_prose1["accepted"] == 60, "prose dspark(k=5) verify steps/drafted/accepted parsed (k=5 not confused)")
    ck(abs(st_prose1["al"] - 2.5) < 1e-6 and st_prose1["al_computed"] == 2.5, "prose dspark AL computed as (accepted+steps)/steps")

    # Cumulative snapshots in a single chunk: deltas, never raw sum.
    st_cum = parse_dspark_stats(
        prose1
        + "[DeepSeek41] spec dspark(k=5): 100 verify steps, 250 drafted, 150 accepted (60.0%), 2.50 tokens/step, 5 empty drafts | draft 0.2 s\n"
    )
    ck(st_cum["steps"] == 100 and st_cum["drafted"] == 250 and st_cum["accepted"] == 150, "cumulative prose snapshots in one chunk not double-summed")
    ck(abs(st_cum["al"] - 2.5) < 1e-6, "cumulative prose AL computed from delta counters")

    # Cross-job slices with after_reset_ack flush: job 2 gets S2-S1, merge of jobs equals full-process total.
    prose2 = "[DeepSeek41] spec dspark(k=5): 100 verify steps, 250 drafted, 150 accepted (60.0%), 2.50 tokens/step, 5 empty drafts | draft 0.2 s\n"
    prior_cum: dict[str, dict[str, int]] = {}
    sub1 = parse_dspark_stats(prose1, prior_cum=prior_cum)
    prior_cum.update(sub1["cum_last"])
    sub2 = parse_dspark_stats(prose2, prior_cum=prior_cum)
    prior_cum.update(sub2["cum_last"])
    ck(sub2["steps"] == 60 and sub2["drafted"] == 150 and sub2["accepted"] == 90, "job 2 cumulative slice uses delta against prior job snapshot (S2-S1)")
    merged_j = _merge_job_stats(_merge_job_stats(None, sub1), sub2)
    full_p = parse_dspark_stats(prose1 + prose2)
    ck(merged_j["steps"] == full_p["steps"] == 100 and merged_j["drafted"] == full_p["drafted"] == 250 and merged_j["accepted"] == full_p["accepted"] == 150, "sum of per-job deltas equals full-process cumulative total")

    # Explicit cumulative key=value marker and monotonic counter= id.
    st_explicit_cum = parse_dspark_stats(
        "[DSpark] steps=10 drafted=30 accepted=20 cumulative=1\n"
        "[DSpark] steps=25 drafted=80 accepted=50 cumulative=1\n"
    )
    ck(st_explicit_cum["steps"] == 25 and st_explicit_cum["drafted"] == 80 and st_explicit_cum["accepted"] == 50, "explicit cumulative=1 records delta-aggregated not double-summed")
    st_mon_c = parse_dspark_stats(
        "DSpark counter=0 steps=10 drafted=30 accepted=20\n"
        "DSpark counter=0 steps=25 drafted=70 accepted=45\n"
    )
    ck(st_mon_c["steps"] == 25 and st_mon_c["drafted"] == 70, "monotonic non-decreasing counter= snapshots delta-aggregated")
    st_per_req_inc = parse_dspark_stats(
        "[DSPARK_STATS] steps=10 drafted=30 accepted=20 al=3.0\n"
        "[DSPARK_STATS] steps=20 drafted=60 accepted=40 al=3.0\n"
    )
    ck(st_per_req_inc["steps"] == 30 and st_per_req_inc["drafted"] == 90, "per-request [DSPARK_STATS] records still summed even when sizes increase")
    # _merge_job_stats prefers al_computed over unweighted slice ALs.
    m_al = _merge_job_stats({"present": True, "drafted": 500, "accepted": 450, "steps": 100, "early_stops": 0, "ms_sum": 0.0, "n_records": 1, "al": 5.5}, st2)
    ck(m_al["al"] is not None and m_al["al_computed"] is not None and abs(m_al["al"] - m_al["al_computed"]) < 1e-9, "_merge_job_stats prefers al_computed")

    # Wave-67: B70_DSPARK_STATS=1 with extra/new key=value fields and p_min reporting.
    banner_pm = "[LFM3] DSpark drafter /d.gguf on card 4: k=5 p_min=0.350 draft_mib=700.0 target_kv=f16 host_cache=off\n"
    st_extra = parse_dspark_stats(
        banner_pm
        + "[DSPARK_STATS] steps=20 drafted=100 accepted=80 al=5.0000 early_stops=3 avg_conf=0.8125 p_min=0.35 tree_nodes=12 accept_hist=1,2,3 mode=lossless\n"
        + "[DSPARK_STATS] steps=10 drafted=40 accepted=10 al=2.0000 early_stops=1 avg_conf=0.70 new_metric=99.5\n"
    )
    ck(st_extra["present"] and st_extra["steps"] == 30 and st_extra["drafted"] == 140 and st_extra["accepted"] == 90, "dspark stats ignores unknown extra fields without corrupting counters")
    ck(st_extra["p_min"] is not None and abs(st_extra["p_min"] - 0.35) < 1e-9, "dspark stats extracts p_min from stats records")
    st_banner_only = parse_dspark_stats(banner_pm)
    ck(not st_banner_only["present"] and st_banner_only["steps"] == 0 and st_banner_only["p_min"] == 0.35, "drafter banner p_min parsed without counting banner as a stats record")
    st_banner_fallback = parse_dspark_stats(
        banner_pm + "[DSPARK_STATS] steps=10 drafted=50 accepted=40 al=5.0 early_stops=0 avg_conf=0.8\n"
    )
    ck(st_banner_fallback["p_min"] == 0.35 and st_banner_fallback["steps"] == 10, "dspark stats falls back to banner p_min when stats line omits p_min")
    st_pm2 = parse_dspark_stats("[DSPARK_STATS] steps=10 drafted=40 accepted=20 al=3.0 p_min=0.5\n")
    m_pm = _merge_job_stats(_merge_job_stats(None, st_extra), st_pm2)
    ck(_merge_job_stats(None, st_extra)["p_min"] == 0.35 and _merge_job_stats(_merge_job_stats(None, st_extra), st_banner_only)["p_min"] == 0.35 and m_pm["p_min"] == 0.5, "_merge_job_stats preserves and updates p_min across job slices")

    prof_txt = (
        "[B70_PROF:lfm3_decode] steps=10 tokens=50 wall=12.500 ms/step gpu_busy=11.0 ms/step gpu_span=11.5 ms/step\n"
        "[B70_PROF:lfm3_decode] gemm_decode     6.0000   60.0000  48.00%  12.0   0.1  500.0\n"
        "[B70_PROF:lfm3_decode] attention       4.0000   40.0000  32.00%   4.0   0.05 300.0\n"
        "[B70_PROF:lfm3_decode] extra note kv_metric=2.5\n"
        "[B70_PROF:lfm3_decode] steps=10 tokens=60 wall=10.000 ms/step\n"
        "[B70_PROF:lfm3_decode] gemm_decode     4.0000   40.0000  40.00%  12.0   0.1  500.0\n"
    )
    pr = parse_prof_sections(prof_txt)
    ck("lfm3_decode" in pr and pr["lfm3_decode"]["steps_total"] == 20 and pr["lfm3_decode"]["tokens_total"] == 110, "prof header steps/tokens aggregated")
    ck(abs(pr["lfm3_decode"]["wall_ms_per_step"] - 11.25) < 1e-4, "prof wall ms/step weighted by steps")
    ck(pr["lfm3_decode"]["buckets"][0]["bucket"] == "gemm_decode" and abs(pr["lfm3_decode"]["buckets"][0]["ms_per_step"] - 5.0) < 1e-6, "prof top bucket ms/step averaged")
    ck(pr["lfm3_decode"]["kv_metrics"].get("kv_metric") == 2.5, "prof key=value tail parsed")

    ck(parse_vram_gib("loaded ... | VRAM=23.50 GiB | 12.3s") == 23.5, "VRAM parse stderr VRAM= GiB")
    ck(parse_vram_gib("@@READY kv=f16 vram_used=24064 MiB") == 24064 / 1024.0, "VRAM parse READY MiB normalized to GiB")
    ck(parse_vram_gib("memory vram_used_bytes=25769803776") == 24.0, "VRAM parse raw bytes")
    ck(parse_vram_gib("no vram here") is None, "VRAM parse absent returns None")

    # 6. Prompt builder & arm command / env builders ------------------------
    def fake_tok(txt: str) -> list[int]:
        # Deterministic tiny tokenizer: token id = stable char code offset mod 5000 + 1 (non-empty for non-empty text).
        return [(ord(ch) % 5000) + 1 for ch in txt if not ch.isspace()]

    for kind in ALL_PROMPTS:
        ids = build_prompt_ids_from_parts(PROMPT_PARTS[kind], 2048, fake_tok)
        ck(len(ids) == 2048 and all(isinstance(x, int) for x in ids), f"build_prompt_ids exact length for {kind}")
    ids2 = build_prompt_ids_from_parts(PROMPT_PARTS["long_edit"], 2048, fake_tok)
    ck(ids2 == build_prompt_ids_from_parts(PROMPT_PARTS["long_edit"], 2048, fake_tok), "prompt assembly deterministic")
    suf_toks = fake_tok(PROMPT_PARTS["long_edit"][2])
    ck(ids2[-len(suf_toks):] == suf_toks, "prompt builder preserves closing edit instruction tokens at end")

    a_t = make_arm_spec("target_only")
    a_d = make_arm_spec("dspark", spec_k=7, pmin=0.35)
    a_l = make_arm_spec("lookup", lookup_k=5)
    argv_t = build_engine_argv("/bin/e", "/m.gguf", "/d.gguf", 20480, 4, "lossless", a_t)
    ck("--card" in argv_t and argv_t[argv_t.index("--card") + 1] == "4", "argv passes --card 4")
    ck("--kv" in argv_t and argv_t[argv_t.index("--kv") + 1] == "f16", "argv pins --kv f16")
    ck("--temp" in argv_t and argv_t[argv_t.index("--temp") + 1] == "0", "argv pins --temp 0")
    ck("--mode" in argv_t and argv_t[argv_t.index("--mode") + 1] == "lossless", "argv passes --mode lossless")
    ck("--serve" in argv_t and argv_t.count("--serve") == 1, "argv has exactly one --serve")
    ck("--spec" not in argv_t and "--draft" not in argv_t and "--lookup" not in argv_t, "target_only omits --spec and --draft entirely (works when --spec without --draft is rejected)")

    argv_d = build_engine_argv("/bin/e", "/m.gguf", "/d.gguf", 20480, 4, "balanced", a_d)
    ck(argv_d[argv_d.index("--draft") + 1] == "/d.gguf" and argv_d[argv_d.index("--spec") + 1] == "7", "dspark argv uses --draft and --spec 7")

    argv_l = build_engine_argv("/bin/e", "/m.gguf", "/d.gguf", 20480, 4, "balanced", a_l)
    ck(argv_l[argv_l.index("--lookup") + 1] == "5" and "--draft" not in argv_l and "--spec" not in argv_l, "lookup 5 argv never combines with --draft")

    env_d = make_arm_env(a_d, prof=True, base_env={"B70_PROMPT_LOOKUP": "7", "B70_LFM3_DSPARK_PMIN": "0.9", "ZE_AFFINITY_MASK": "0", "ONEAPI_DEVICE_SELECTOR": "level_zero:0"})
    ck(env_d["B70_DSPARK_STATS"] == "1" and env_d["B70_PROF"] == "1", "env enables B70_DSPARK_STATS=1 and optional B70_PROF=1")
    ck(env_d["B70_LFM3_DSPARK_PMIN"] == "0.35", "env overrides B70_LFM3_DSPARK_PMIN with requested pmin")
    ck(env_d["B70_PROMPT_LOOKUP"] == "0" and env_d["B70_HOST_CACHE"] == "0" and "ZE_AFFINITY_MASK" not in env_d, "env pins lookup off (except lookup arm), host cache off, no ZE_AFFINITY_MASK")
    ck("ONEAPI_DEVICE_SELECTOR" not in env_d, "env strips ONEAPI_DEVICE_SELECTOR so card selection is not overridden")
    env_l = make_arm_env(a_l, base_env={})
    ck(env_l["B70_PROMPT_LOOKUP"] == "5" and "B70_LFM3_DSPARK_PMIN" not in env_l, "lookup env consistent with --lookup 5")
    env_t = make_arm_env(a_t, base_env={"B70_DSPARK_STATS": "0", "B70_PROF": "1"})
    ck(env_t["B70_DSPARK_STATS"] == "1" and env_t["B70_PROF"] == "0" and "B70_LFM3_DSPARK_PMIN" not in env_t, "target_only env strips pmin and forces stats on/prof off by default")

    # CLI parsers (pure)
    ck(parse_csv_prompts("code,tool,long_edit") == ["code", "tool", "long_edit"], "parse_csv_prompts valid")
    try:
        parse_csv_prompts("code,bogus")
        ck(False, "parse_csv_prompts invalid must raise")
    except ValueError:
        ck(True, "parse_csv_prompts rejects unknown prompt name")
    ck(parse_csv_ints("3,5,7", 1, 32, "--specs") == [3, 5, 7], "parse_csv_ints specs")
    ck(parse_pmin_values(None) == [None] and parse_pmin_values("0.2, 0.5") == [0.2, 0.5], "parse_pmin_values optional list")
    try:
        parse_pmin_values("1.5")
        ck(False, "pmin > 1 must be rejected")
    except ValueError:
        ck(True, "pmin outside [0,1] rejected")
    ck(selected_prompt_lens("both") == [2048, 16384] and selected_modes("both") == ["lossless", "balanced"], "both selectors")

    ap = build_parser()
    ns = ap.parse_args([])
    validate_args(ap, ns)
    ck(ns.engine == DEFAULT_ENGINE and ns.model == DEFAULT_MODEL and ns.draft == DEFAULT_DRAFT, "CLI default paths match spec")
    ck(ns.card == 4 and ns.bdf == DEFAULT_BDF and ns.ctx == 20480 and ns.gen == 192 and ns.timeout == 180.0, "CLI default card/bdf/ctx/gen/timeout match spec")
    ck(ns.mode == "both" and ns.prompts == "code,math,prose,tool,long_edit" and ns.specs == "3,5,7" and ns.prompt_len == "2048", "CLI default mode/prompts/specs/prompt-len match spec")

    # Wave-67 CLI combinations: --pmin sweep x --specs 5,7 x --mode lossless|balanced x --prompt-len 2048|16384|both.
    ck(parse_pmin_values("0.0,0.25,0.35,0.45") == [0.0, 0.25, 0.35, 0.45], "parse_pmin_values parses 4-point p_min sweep including 0.0")
    ck(parse_pmin_values("0.35") == [0.35] and parse_pmin_values("0.25, 0.25") == [0.25] and parse_pmin_values("") == [None], "parse_pmin_values handles single float, dedupe, and empty")
    for bad_pm in ("nan", "inf", "-0.01", "1.0001", "abc"):
        try:
            parse_pmin_values(bad_pm)
            ck(False, f"parse_pmin_values must reject {bad_pm!r}")
        except ValueError:
            ck(True, f"parse_pmin_values rejects {bad_pm!r}")
    for m_name in ("lossless", "balanced"):
        ap_w = build_parser()
        ns_w = ap_w.parse_args(["--pmin", "0.0,0.25,0.35,0.45", "--specs", "5,7", "--mode", m_name, "--prompt-len", "both"])
        with contextlib.redirect_stderr(io.StringIO()):
            validate_args(ap_w, ns_w)
        ck(ns_w.pmin_list == [0.0, 0.25, 0.35, 0.45] and ns_w.spec_list == [5, 7] and ns_w.mode_list == [m_name] and ns_w.prompt_len_list == [2048, 16384], f"Wave-67 CLI validates --pmin sweep --specs 5,7 --mode {m_name} --prompt-len both")
    for pl_arg, pl_exp in (("2048", [2048]), ("16384", [16384]), ("both", [2048, 16384])):
        ap_w = build_parser()
        ns_w = ap_w.parse_args(["--pmin", "0.35", "--specs", "5,7", "--mode", "both", "--prompt-len", pl_arg])
        with contextlib.redirect_stderr(io.StringIO()):
            validate_args(ap_w, ns_w)
        ck(ns_w.prompt_len_list == pl_exp and ns_w.mode_list == ["lossless", "balanced"] and ns_w.pmin_list == [0.35], f"--prompt-len {pl_arg} and --mode both select expected sweep axes")
    for bad_cli in (["--specs", "8"], ["--specs", "0"], ["--pmin", "1.5"], ["--pmin", "nan"]):
        ap_w = build_parser()
        ns_w = ap_w.parse_args(bad_cli)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                validate_args(ap_w, ns_w)
            ck(False, f"validate_args must reject {bad_cli}")
        except SystemExit:
            ck(True, f"validate_args rejects out-of-range {bad_cli}")
    a_pm = make_arm_spec("dspark", spec_k=5, pmin=0.25)
    ck(arm_display_name(a_pm) == "dspark_s5_pmin0.25" and make_arm_env(a_pm, base_env={})["B70_LFM3_DSPARK_PMIN"] == "0.25", "pmin arm name and env B70_LFM3_DSPARK_PMIN consistent for k=5 pmin=0.25")
    ck(make_arm_spec("dspark", spec_k=5)["pmin"] is None and "B70_LFM3_DSPARK_PMIN" not in make_arm_env(make_arm_spec("dspark", spec_k=5), base_env={}), "unset pmin omits B70_LFM3_DSPARK_PMIN so engine default applies")

    # 6b. JournalCheckError fail-closed + stderr-before-mid-check ordering (offline, monkeypatched) ------
    mod_j = sys.modules[__name__]
    real_kf = mod_j.kernel_fault_lines
    real_sc = mod_j.ServeClient
    real_sv = mod_j.sample_external_vram_gib
    real_cnc = mod_j.check_no_competing_engine
    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        with tempfile.TemporaryDirectory(prefix="lfm25_jcl_selftest_") as td_j:
            tdp = Path(td_j)
            dummy_e, dummy_m, dummy_d = tdp / "engine", tdp / "model.gguf", tdp / "draft.gguf"
            for p in (dummy_e, dummy_m, dummy_d):
                p.write_text("dummy", encoding="utf-8")
            ap_j = build_parser()
            ns_j = ap_j.parse_args([
                "--engine", str(dummy_e), "--model", str(dummy_m), "--draft", str(dummy_d),
                "--out-json", str(tdp / "j.json"), "--out-md", str(tdp / "j.md"), "--log-dir", str(tdp / "logs"),
                "--card", "4", "--bdf", "0000:a3:00.0", "--ctx", "4096",
            ])
            validate_args(ap_j, ns_j)
            mod_j.check_no_competing_engine = lambda: None
            mod_j.sample_external_vram_gib = lambda *a, **k: None

            # (a) run_live catches JournalCheckError -> finally writes TOTAL_NEW_GPU_FAULTS=-1, never 0.
            def kf_raise_all(*a, **k):
                raise JournalCheckError("simulated unreadable journal")
            mod_j.kernel_fault_lines = kf_raise_all
            with contextlib.redirect_stdout(io.StringIO()):
                rc_j = run_live(ns_j)
            j_rec = json.loads((tdp / "j.json").read_text(encoding="utf-8"))
            ck(rc_j == 1 and j_rec["TOTAL_NEW_GPU_FAULTS"] == -1 and j_rec["pass"] is False and j_rec["aborted"] is True, "run_live JournalCheckError fails closed: receipt TOTAL_NEW_GPU_FAULTS=-1 and rc=1")
            ck("JournalCheckError" in (j_rec["abort_reason"] or ""), "run_live JournalCheckError recorded in abort_reason")

            # (b) run_arm pre-arm JournalCheckError sets state TOTAL_NEW_GPU_FAULTS=-1 before re-raising.
            st_pre = {"journal_baseline": [], "stderr_fault_count": 0, "journal_new_count": 0, "TOTAL_NEW_GPU_FAULTS": 0}
            try:
                run_arm(make_arm_spec("target_only"), "lossless", {"code": [1, 2]}, ["code"], 8, ns_j, st_pre, tdp, "t_pre")
                ck(False, "run_arm pre-arm JournalCheckError must raise")
            except JournalCheckError:
                ck(st_pre["TOTAL_NEW_GPU_FAULTS"] == -1, "run_arm pre-arm JournalCheckError sets state TOTAL_NEW_GPU_FAULTS=-1")

            # (c) Arm failure writes stderr fault line; journal dies inside _mid_fault_check: stderr counted BEFORE mid check.
            class _FailWriteClient:
                def __init__(self, cmd, env, stderr_path, **kw):
                    Path(stderr_path).write_text("xe 0000:a3:00.0: [drm] Fault response on engine 0\n", encoding="utf-8")
                    raise ServeProtocolError("boom before launch")
            mod_j.ServeClient = _FailWriteClient
            kf_calls = {"n": 0}
            def kf_second_dies(*a, **k):
                kf_calls["n"] += 1
                if kf_calls["n"] == 1:
                    return ([], "fake")
                raise JournalCheckError("journal died during mid-fault check")
            mod_j.kernel_fault_lines = kf_second_dies
            st_mid = {"journal_baseline": [], "stderr_fault_count": 0, "journal_new_count": 0, "TOTAL_NEW_GPU_FAULTS": 0}
            try:
                run_arm(make_arm_spec("target_only"), "lossless", {"code": [1, 2]}, ["code"], 8, ns_j, st_mid, tdp, "t_mid")
                ck(False, "run_arm with journal failure in mid-fault check must raise JournalCheckError")
            except JournalCheckError:
                ck(st_mid["stderr_fault_count"] == 1 and st_mid["TOTAL_NEW_GPU_FAULTS"] == -1, "stderr_fault_count recorded BEFORE _mid_fault_check and state=-1 on journal error")

            # (d) Arm failure with stderr fault and readable journal -> GpuFaultError with stderr fault included.
            mod_j.kernel_fault_lines = lambda *a, **k: ([], "fake")
            st_sf = {"journal_baseline": [], "stderr_fault_count": 0, "journal_new_count": 0, "TOTAL_NEW_GPU_FAULTS": 0}
            try:
                run_arm(make_arm_spec("target_only"), "lossless", {"code": [1, 2]}, ["code"], 8, ns_j, st_sf, tdp, "t_sf")
                ck(False, "arm stderr GPU fault must raise GpuFaultError")
            except GpuFaultError as exc:
                ck(st_sf["stderr_fault_count"] == 1 and st_sf["TOTAL_NEW_GPU_FAULTS"] == 1 and exc.total_new_gpu_faults == 1, "arm failure totals include stderr fault (total=1, not 0)")

            # (e) run_arm per-slice cumulative deltas across after_reset_ack flushes (no cross-job double count).
            class _CumServeClient:
                def __init__(self, cmd, env, stderr_path, **kw):
                    self.stderr_path = Path(stderr_path)
                    self.ready = "@@READY arch=lfm3 ctx=4096 kv=f16 slots=1 mtp=7 spec=dspark"
                    self.cap = "@@CAP g2=1 pci_bdfs=0000:a3:00.0"
                    self.load_s = 0.05
                    self.n_gen = 0
                def __enter__(self):
                    return self
                def __exit__(self, exc_type, exc, tb):
                    return None
                def generate(self, prompt_ids, count, timeout_s, after_reset_ack=None):
                    if self.n_gen == 0:
                        self.stderr_path.write_text(prose1, encoding="utf-8")
                    else:
                        if after_reset_ack is not None:
                            after_reset_ack()
                        with self.stderr_path.open("a", encoding="utf-8") as fh:
                            fh.write(prose2)
                    self.n_gen += 1
                    return {
                        "committed_tokens": 10, "gen_ids": [1] * 10, "decode_tok_s": 100.0,
                        "prefill_tok_s": 1000.0, "ttft_ms": 5.0, "gen_wall_s": 0.1, "job_wall_s": 0.2,
                    }
            mod_j.ServeClient = _CumServeClient
            st_c = {"journal_baseline": [], "stderr_fault_count": 0, "journal_new_count": 0, "TOTAL_NEW_GPU_FAULTS": 0}
            arm_c = run_arm(
                make_arm_spec("dspark", 5), "lossless", {"code": [1, 2], "math": [3, 4]}, ["code", "math"],
                8, ns_j, st_c, tdp, "t_cum",
            )
            ck(arm_c["jobs"]["code"]["dspark_stats"]["steps"] == 40 and arm_c["jobs"]["code"]["dspark_stats"]["drafted"] == 100, "job 1 slice captures first cumulative snapshot delta from process start")
            ck(arm_c["jobs"]["math"]["dspark_stats"]["steps"] == 60 and arm_c["jobs"]["math"]["dspark_stats"]["drafted"] == 150, "job 2 tail slice captures only S2-S1 delta (not cumulative S2)")
            ck(arm_c["dspark_stats"]["steps"] == 100 and arm_c["dspark_stats"]["drafted"] == 250 and arm_c["aggregate"]["steps"] == 100, "arm full-process stats and aggregate never double-sum cumulative snapshots")

            # (f) Wave-67: run_arm reports effective p_min from stderr banner and prefill_tok_s in aggregate.
            class _PminServeClient(_CumServeClient):
                def generate(self, prompt_ids, count, timeout_s, after_reset_ack=None):
                    self.n_gen += 1
                    pm_str = f"{arm_pm_val:.3f}"
                    with self.stderr_path.open("a", encoding="utf-8") as fh:
                        fh.write(f"[LFM3] DSpark drafter /d.gguf on card 4: k=7 p_min={pm_str} draft_mib=700.0 target_kv=f16 host_cache=off\n")
                        fh.write("[DSPARK_STATS] steps=10 drafted=70 accepted=55 al=6.5 early_stops=1 avg_conf=0.91 p_min=" + pm_str + " new_knob=42\n")
                    return {
                        "committed_tokens": 10, "gen_ids": [1] * 10, "decode_tok_s": 140.0,
                        "prefill_tok_s": 1200.0, "ttft_ms": 8.0, "gen_wall_s": 0.07, "job_wall_s": 0.2,
                    }
            arm_pm_val = 0.35
            mod_j.ServeClient = _PminServeClient
            mod_j.kernel_fault_lines = lambda *a, **k: ([], "fake")
            ap_pm = build_parser()
            ns_pm = ap_pm.parse_args([
                "--engine", str(dummy_e), "--model", str(dummy_m), "--draft", str(dummy_d),
                "--ctx", "4096", "--pmin", "0.35", "--specs", "7", "--mode", "lossless",
            ])
            with contextlib.redirect_stderr(io.StringIO()):
                validate_args(ap_pm, ns_pm)
            st_pm_arm = {"journal_baseline": [], "stderr_fault_count": 0, "journal_new_count": 0, "TOTAL_NEW_GPU_FAULTS": 0}
            arm_pm_r = run_arm(
                make_arm_spec("dspark", spec_k=7, pmin=0.35), "lossless", {"code": [1, 2]}, ["code"],
                8, ns_pm, st_pm_arm, tdp, "t_pmin",
            )
            ck(arm_pm_r["ok"] and arm_pm_r["p_min"] == 0.35 and arm_pm_r["aggregate"]["p_min"] == 0.35, "run_arm reports effective p_min on arm and aggregate")
            ck(arm_pm_r["aggregate"]["prefill_tok_s"] == 1200.0 and arm_pm_r["dspark_stats"]["steps"] == 10, "run_arm aggregate exposes prefill_tok_s and parses new-field DSPARK_STATS")
            ck(arm_pm_r["env_overrides"].get("B70_LFM3_DSPARK_PMIN") == "0.35", "run_arm env_overrides records B70_LFM3_DSPARK_PMIN")

            # (g) Wave-67: run_live expands (mode, prompt_len, pmin, spec) sweep into matched ABBA blocks offline.
            real_rab = mod_j.run_abba_block
            real_mtf = mod_j.make_tokenize_fn
            grid_calls: list[tuple] = []
            def fake_rab(mode, req_pl, prompt_names, base_ids, cand_spec, args_ns, state_d, log_dir_p, block_idx):
                grid_calls.append((mode, req_pl, cand_spec.get("pmin"), int(cand_spec.get("spec") or 0)))
                return {
                    "block_id": f"b{block_idx:03d}_{mode}_P{req_pl}_{arm_display_name(cand_spec)}",
                    "mode": mode, "requested_prompt_len": req_pl, "effective_prompt_len": req_pl,
                    "candidate": arm_display_name(cand_spec), "candidate_spec": cand_spec,
                    "p_min": cand_spec.get("pmin"), "pass": True, "candidate_al": 4.3,
                    "speedups": {
                        "decode_tok_s": {"control_mean": 80.0, "candidate_mean": 130.0, "ratio": 1.625},
                        "prefill_tok_s": {"control_mean": 1000.0, "candidate_mean": 1100.0, "ratio": 1.1},
                        "completed_tok_s": {"ratio": 1.4},
                    },
                    "parity": {"parity_ok": True, "exact_all": True, "mean_prefix_agreement": 1.0},
                    "vram_cand_max_gib": 24.6,
                }
            try:
                mod_j.run_abba_block = fake_rab
                mod_j.make_tokenize_fn = lambda *a, **k: (lambda s: [(ord(ch) % 200) + 1 for ch in s if not ch.isspace()])
                mod_j.check_no_competing_engine = lambda: None
                ap_g = build_parser()
                ns_g = ap_g.parse_args([
                    "--engine", str(dummy_e), "--model", str(dummy_m), "--draft", str(dummy_d),
                    "--out-json", str(tdp / "grid.json"), "--out-md", str(tdp / "grid.md"), "--log-dir", str(tdp / "grid_logs"),
                    "--pmin", "0.0,0.35", "--specs", "5,7", "--mode", "both", "--prompt-len", "both", "--prompts", "code",
                ])
                with contextlib.redirect_stderr(io.StringIO()):
                    validate_args(ap_g, ns_g)
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_g = run_live(ns_g)
                exp_grid = {
                    (m, pl, pm, k)
                    for m in ("lossless", "balanced") for pl in (2048, 16384)
                    for pm in (0.0, 0.35) for k in (5, 7)
                }
                ck(rc_g == 0 and len(grid_calls) == 16 and set(grid_calls) == exp_grid, "run_live expands 2 modes x 2 prompt_lens x 2 pmin x specs(5,7) into 16 matched ABBA blocks")
                grid_md = (tdp / "grid.md").read_text(encoding="utf-8")
                ck("p_min" in grid_md and "prefill_tok_s" in grid_md and "lossless" in grid_md and "balanced" in grid_md, "run_live sweep Markdown summary renders both modes, p_min and prefill_tok_s")

                grid_calls.clear()
                ns_g2 = ap_g.parse_args([
                    "--engine", str(dummy_e), "--model", str(dummy_m), "--draft", str(dummy_d),
                    "--out-json", str(tdp / "grid2.json"), "--out-md", str(tdp / "grid2.md"), "--log-dir", str(tdp / "grid2_logs"),
                    "--pmin", "0.25", "--specs", "5,7", "--mode", "lossless", "--prompt-len", "16384", "--prompts", "code",
                ])
                with contextlib.redirect_stderr(io.StringIO()):
                    validate_args(ap_g, ns_g2)
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_g2 = run_live(ns_g2)
                ck(rc_g2 == 0 and grid_calls == [("lossless", 16384, 0.25, 5), ("lossless", 16384, 0.25, 7)], "single pmin sweep at P16384 lossless runs specs 5 and 7 in order")
            finally:
                mod_j.run_abba_block = real_rab
                mod_j.make_tokenize_fn = real_mtf
    finally:
        mod_j.kernel_fault_lines = real_kf
        mod_j.ServeClient = real_sc
        mod_j.sample_external_vram_gib = real_sv
        mod_j.check_no_competing_engine = real_cnc
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)

    # 7. JSON/MD writer with license metadata & TOTAL_NEW_GPU_FAULTS --------
    lic_meta = {
        "license": LICENSE_ID,
        "license_note": LICENSE_NOTE,
        "model": DEFAULT_MODEL,
        "draft": DEFAULT_DRAFT,
        "engine": DEFAULT_ENGINE,
        "card": 4,
        "bdf": DEFAULT_BDF,
        "kv": "f16",
        "sampling": "greedy temp=0",
        "cache_policy": "fresh process per arm",
    }
    fake_result = {
        "metadata": lic_meta,
        "pass": True,
        "smoke": False,
        "TOTAL_NEW_GPU_FAULTS": 0,
        "journal_source": "journalctl -k -b",
        "journal_baseline_count": 0,
        "journal_new_count": 0,
        "stderr_fault_count": 0,
        "blocks": [{
            "block_id": "b001_lossless_P2048_dspark_s7",
            "mode": "lossless",
            "requested_prompt_len": 2048,
            "effective_prompt_len": 2048,
            "candidate": "dspark_s7",
            "pass": True,
            "candidate_al": 4.2,
            "speedups": {"decode_tok_s": {"control_mean": 80.0, "candidate_mean": 140.0, "ratio": 1.75}, "completed_tok_s": {"ratio": 1.7}},
            "parity": p_ok,
        }],
    }
    with tempfile.TemporaryDirectory(prefix="lfm25_dspark_selftest_") as td:
        jp = Path(td) / "receipt.json"
        mp = Path(td) / "summary.md"
        write_outputs(fake_result, jp, mp)
        loaded = json.loads(jp.read_text(encoding="utf-8"))
        md_txt = mp.read_text(encoding="utf-8")
        ck(loaded["TOTAL_NEW_GPU_FAULTS"] == 0 and loaded["metadata"]["license"] == "lfm1.0", "JSON round-trip preserves TOTAL_NEW_GPU_FAULTS and lfm1.0")
        ck("lfm1.0" in loaded["metadata"]["license_note"] and "personal research and evaluation" in loaded["metadata"]["license_note"], "JSON license note explicit on lfm1.0 personal research/eval")
        ck("lfm1.0" in md_txt and "personal research and evaluation" in md_txt and "NOT an unrestricted" in md_txt, "Markdown includes explicit lfm1.0 non-OSS license note")
        ck("TOTAL_NEW_GPU_FAULTS" in md_txt and "1.7500x" in md_txt, "Markdown reports TOTAL_NEW_GPU_FAULTS and ABBA speedup ratio")
        smoke_fake = dict(fake_result)
        smoke_fake["smoke"] = True
        smoke_fake["smoke_result"] = {"parity_ok": True, "candidate_al": 4.2, "al_ok": True, "pass": True}
        smoke_md = render_markdown(smoke_fake)
        ck("## Smoke Result" in smoke_md and "4.2" in smoke_md and "lfm1.0" in smoke_md, "smoke Markdown renders smoke_result and license cleanly")

    # run_abba_block end-to-end on synthetic arms via monkeypatched run_arm (pure Python, zero GPU/subprocess).
    mod = sys.modules[__name__]
    real_run_arm = mod.run_arm

    def fake_run_arm(arm_spec, mode, prompt_ids_map, prompt_names, gen, args_ns, state_d, log_dir_p, tag):
        is_cand = arm_spec["kind"] != "target_only"
        out_jobs = {}
        for p in prompt_names:
            base_ids = [101, 102, 7] if (not is_cand or mode == "lossless") else [101, 199, 7]
            out_jobs[p] = {
                "gen_ids": list(base_ids), "sha256": sha_ids(base_ids),
                "committed_tokens": len(base_ids), "decode_tok_s": 150.0 if is_cand else 100.0,
                "prefill_tok_s": 1000.0, "ttft_ms": 20.0, "itl_p50_ms": 5.0, "itl_p95_ms": 10.0,
                "gen_wall_s": 0.03, "job_wall_s": 0.05,
                "prompt_sha256": sha_ids(prompt_ids_map[p]), "prompt_tokens": len(prompt_ids_map[p]),
            }
        return {
            "ok": True, "arm_name": arm_display_name(arm_spec), "arm_spec": arm_spec,
            "jobs": out_jobs, "vram_peak_gib": 24.0, "TOTAL_NEW_GPU_FAULTS": state_d.get("TOTAL_NEW_GPU_FAULTS", 0),
            "dspark_stats": {"al": 4.0 if is_cand else None, "present": is_cand},
            "aggregate": {
                "decode_tok_s": 150.0 if is_cand else 100.0, "prefill_tok_s": 1000.0,
                "completed_tok_s": 130.0 if is_cand else 90.0, "al": 4.0 if is_cand else None,
            },
        }

    try:
        mod.run_arm = fake_run_arm
        with contextlib.redirect_stdout(io.StringIO()):
            ns_blk = argparse.Namespace(ctx=4096, gen=16, smoke=False, timeout=10.0)
            st_blk = {"TOTAL_NEW_GPU_FAULTS": 0}
            base_map = {p: [42] * 256 for p in ("code",)}
            b_loss = run_abba_block("lossless", 256, ["code"], base_map, make_arm_spec("dspark", 7), ns_blk, st_blk, Path("/tmp"), 1)
            b_clamp = run_abba_block(
                "lossless", 2100, ["code"], {"code": [42] * 2200},
                make_arm_spec("dspark", 7), argparse.Namespace(ctx=2048, gen=16, smoke=False, timeout=10.0), st_blk, Path("/tmp"), 2,
            )
            b_bal = run_abba_block("balanced", 256, ["code"], base_map, make_arm_spec("dspark", 5), ns_blk, st_blk, Path("/tmp"), 3)
            ns_sm = argparse.Namespace(ctx=4096, gen=16, smoke=True, timeout=10.0)
            b_sm = run_abba_block("lossless", 256, ["code"], base_map, make_arm_spec("dspark", 7), ns_sm, st_blk, Path("/tmp"), 4)
            # Lossless divergence must fail parity gate offline.
            def fake_run_arm_div(arm_spec, mode, prompt_ids_map, prompt_names, gen, args_ns, state_d, log_dir_p, tag):
                r = fake_run_arm(arm_spec, mode, prompt_ids_map, prompt_names, gen, args_ns, state_d, log_dir_p, tag)
                if arm_spec["kind"] != "target_only":
                    r["jobs"]["code"]["gen_ids"] = [101, 999, 7]
                return r
            mod.run_arm = fake_run_arm_div
            b_div = run_abba_block("lossless", 256, ["code"], base_map, make_arm_spec("dspark", 7), ns_blk, st_blk, Path("/tmp"), 6)

        ck(b_loss["pass"] and b_loss["parity"]["parity_ok"] and b_loss["candidate_al"] == 4.0, "run_abba_block offline lossless exact pass")
        ck(abs(b_loss["speedups"]["decode_tok_s"]["ratio"] - 1.5) < 1e-6, "run_abba_block speedup mean candidate / mean control = 1.5")
        ck(b_loss["effective_prompt_len"] == 256 and b_loss["requested_prompt_len"] == 256, "run_abba_block uses exact prompt tokens")
        ck(b_clamp["effective_prompt_len"] == 2032 and b_clamp["prompt_ctx_clamped"] is True and b_clamp["pass"], "run_abba_block transparent ctx clamp passes with exact P recorded")
        ck(b_bal["pass"] and not b_bal["parity"]["exact_all"] and b_bal["parity"]["bit_exact_claimed"] is False, "run_abba_block balanced divergent output passes without bit-exact claim")
        ck(b_sm["pass"] and b_sm["candidate_al_ok"] is True, "run_abba_block smoke gates on parity + AL > 1.0")
        ck(not b_div["pass"] and not b_div["parity"]["parity_ok"], "run_abba_block fails lossless block when candidate diverges post-reject")

        # Wave-67: Markdown summary tables expose p_min, prefill_tok_s, tok/s, speedup, AL, parity, VRAM with clean columns.
        def fake_run_arm_pre(arm_spec, mode, prompt_ids_map, prompt_names, gen, args_ns, state_d, log_dir_p, tag):
            r = fake_run_arm(arm_spec, mode, prompt_ids_map, prompt_names, gen, args_ns, state_d, log_dir_p, tag)
            is_c = arm_spec["kind"] != "target_only"
            pm = (float(arm_spec["pmin"]) if arm_spec.get("pmin") is not None else 0.0) if arm_spec["kind"] == "dspark" else None
            r["p_min"] = pm
            r["aggregate"]["p_min"] = pm
            for job in r["jobs"].values():
                job["prefill_tok_s"] = 1250.0 if is_c else 1000.0
            r["aggregate"]["prefill_tok_s"] = 1250.0 if is_c else 1000.0
            return r
        mod.run_arm = fake_run_arm_pre
        ns_p16k = argparse.Namespace(ctx=20480, gen=64, smoke=False, timeout=10.0)
        with contextlib.redirect_stdout(io.StringIO()):
            blk_p1 = run_abba_block("lossless", 2048, ["code"], {"code": [42] * 2048}, make_arm_spec("dspark", 5, pmin=0.35), ns_p16k, {"TOTAL_NEW_GPU_FAULTS": 0}, Path("/tmp"), 20)
            blk_p2 = run_abba_block("balanced", 16384, ["code"], {"code": [42] * 16384}, make_arm_spec("dspark", 7, pmin=0.45), ns_p16k, {"TOTAL_NEW_GPU_FAULTS": 0}, Path("/tmp"), 21)
            blk_lu = run_abba_block("balanced", 2048, ["code"], {"code": [42] * 2048}, make_arm_spec("lookup", lookup_k=5), ns_p16k, {"TOTAL_NEW_GPU_FAULTS": 0}, Path("/tmp"), 22)
        mod.run_arm = fake_run_arm
        ck(blk_p1["pass"] and blk_p1["p_min"] == 0.35 and abs(blk_p1["speedups"]["prefill_tok_s"]["ratio"] - 1.25) < 1e-6, "run_abba_block carries p_min=0.35 and prefill_tok_s ABBA ratio 1.25")
        ck(blk_p2["pass"] and blk_p2["p_min"] == 0.45 and blk_p2["effective_prompt_len"] == 16384, "P16384 balanced block carries p_min=0.45 without ctx clamp at default ctx 20480")
        ck(blk_lu["p_min"] is None, "lookup candidate block has p_min None")

        w67_md = render_markdown({
            "metadata": dict(lic_meta, wave=WAVE), "pass": True, "smoke": False,
            "TOTAL_NEW_GPU_FAULTS": 0, "blocks": [blk_p1, blk_p2, blk_lu],
        })
        md_lines = w67_md.splitlines()
        hdr_idx = next(i for i, ln in enumerate(md_lines) if ln.startswith("| Block |"))
        hdr_cells = [c.strip() for c in md_lines[hdr_idx].strip().strip("|").split("|")]
        for req_col in ("p_min", "prefill_tok_s", "tok/s", "speedup", "AL", "parity", "VRAM"):
            ck(any(req_col in c for c in hdr_cells), f"Markdown ABBA header includes {req_col!r} column")
        pipe_lines = [ln for ln in md_lines if ln.startswith("|")]
        ck(len(pipe_lines) == 2 + 3 and all(ln.count("|") == pipe_lines[0].count("|") for ln in pipe_lines), "Markdown ABBA table header, separator, and all rows have identical pipe-column count")
        pm_col = hdr_cells.index("p_min")
        data_rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in md_lines[hdr_idx + 2:hdr_idx + 5]]
        ck(data_rows[0][pm_col] == "0.3500" and data_rows[1][pm_col] == "0.4500" and data_rows[2][pm_col] == "n/a", "Markdown p_min column renders candidate cutoffs and n/a for lookup")
        ck("1.2500x" in w67_md and "1.5000x" in w67_md and "1250.0000" in w67_md and "24.0000" in w67_md, "Markdown renders prefill speedup, decode speedup, prefill_tok_s and VRAM values")
        ck("lfm1.0" in w67_md and "Wave-67" in w67_md, "Wave-67 Markdown keeps lfm1.0 license and wave tag")

        def fake_run_arm_fault(*a, **kw):
            a[6]["TOTAL_NEW_GPU_FAULTS"] = 1
            raise GpuFaultError("Fault response injected", 1)
        mod.run_arm = fake_run_arm_fault
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run_abba_block("lossless", 256, ["code"], base_map, make_arm_spec("dspark", 7), ns_blk, {"TOTAL_NEW_GPU_FAULTS": 0}, Path("/tmp"), 5)
            ck(False, "run_abba_block must propagate GpuFaultError")
        except GpuFaultError as exc:
            ck(exc.total_new_gpu_faults == 1, "run_abba_block propagates GpuFaultError with TOTAL_NEW_GPU_FAULTS=1")
    finally:
        mod.run_arm = real_run_arm

    print(f"SELF_TEST checks={checks} failures={failures}")
    return 0 if (failures == 0 and checks > 0) else 1


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    validate_args(ap, args)
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
