#!/usr/bin/env python3
"""Wave-LFM1 (lfm3_tu.o) fresh-server ABBA speed/parity/coherence/prof harness on Card 0.

Sections (--section {abba_lossless,abba_balanced,coherence,prof,sanity_26b,all} or comma list):
  abba_lossless  LFM2.5-24B-A2B-Q8_0, --ctx 8192 --kv f16 --mode lossless, P2048 + D64, 0->1->1->0 fresh processes.
                 Verifies banner (q8p_moe off/on, dpas=off ALWAYS in lossless, q8p_emb=off on both), exact TOKENS
                 SHA-256 equality (token_sha_equal, gen-token count validated; NOT floating-point 0-ULP), prefill/decode
                 tok/s means & ratios, NEW_FAULTS=0. flag=0 rollback oracle pins B70_MOE_XMX=0.
  abba_balanced  LFM2.5-24B-A2B-Q8_0, --ctx 8192 --kv f16 --mode balanced, P2048 + D64, 0->1->1->0 fresh processes.
                 Verifies banner (all off on flag=0; q8p_moe=on dpas=on q8p_emb=off on flag=1), tok/s means & ratios,
                 NEW_FAULTS=0.
  coherence      LFM2.5-24B-A2B-Q8_0, --mode balanced --kv f16 --gen 96, real natural-text and code prompts via
                 --prompt; compares flag=0 vs flag=1 output text, checks coherent non-degenerate text and reports both.
  prof           LFM2.5-24B-A2B-Q8_0, --mode balanced --kv f16, B70_PROF=1, P2048 + D64; parses and aggregates top
                 lfm3_prefill / lfm3_decode buckets into JSON + MD.
  sanity_26b     LFM2.5-2.6B-Q8_0, lossless & balanced, P2048 + D64, flag=0 vs flag=1 (0->1->1->0): verifies lossless
                 token SHA equality, banners, and no regression beyond --max-regression-pct drift tolerance.

Journal safety (fail-closed): journalctl -k -b --no-pager is checked before and after EVERY run (against ONE continuous
campaign baseline, never re-baselined mid-run) for case-insensitive GPU HANG|page fault|Engine reset|xe.*fault|CAT error|
Timedout|Fault response|coredump. Empty/inaccessible journal output raises JournalCheckError. NEW_FAULTS != 0 aborts the
campaign immediately. SIGINT/SIGTERM only set a lock-free flag; cleanup runs outside signal context and signals the
process leader only (proc.terminate() first; never os.killpg).
"""

from __future__ import annotations

import argparse
import atexit
from collections import Counter
from datetime import datetime, timezone
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = str(REPO_ROOT / "arcane" / "build" / "b70_engine")
DEFAULT_MODEL_24B = (
    "/mnt/raid-models/models/nvme-offload-20261108/lfm25-24b-a2b-q8-gguf/LFM2.5-24B-A2B-Q8_0.gguf"
)
DEFAULT_MODEL_26B = "/mnt/raid-models/models/nvme-offload-20261108/lfm2.5-2.6b-q8/LFM2.5-2.6B-Q8_0.gguf"

SECTION_CHOICES = (
    "abba_lossless",
    "abba_balanced",
    "coherence",
    "prof",
    "sanity_26b",
)
ABBA_FLAGS = (0, 1, 1, 0)

JOURNAL_FAULT_RE = re.compile(
    r"GPU HANG|page fault|Engine reset|xe.*fault|CAT error|Timedout|Fault response|coredump",
    re.IGNORECASE,
)

RE_PREFILL = re.compile(
    r"^PREFILL\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", re.M
)
RE_DECODE = re.compile(
    r"^DECODE\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", re.M
)
RE_TOKENS = re.compile(r"^TOKENS\s+([0-9,]+)\s*$", re.M)
RE_VRAM = re.compile(r"VRAM\s*=\s*([0-9.]+)\s*GiB")
RE_BANNER = re.compile(
    r"\[LFM3\]\s+q8p_moe=(on|off)\s+dpas=(on|off)\s+q8p_emb=(on|off)([^\n]*)"
)
RE_KV = re.compile(r"\bkv=([A-Za-z0-9_]+)\b")

RE_PROF_HDR = re.compile(
    r"^\[B70_PROF:(lfm3_(?:prefill|decode))\]\s+steps=(\d+)\s+tokens=(\d+)(.*)$"
)
RE_PROF_ANY = re.compile(r"^\[B70_PROF:([^\]]+)\]\s+")
RE_PROF_ROW = re.compile(
    r"^\[B70_PROF:(lfm3_(?:prefill|decode))\]\s+(.+?)\s+"
    r"(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)%\s+"
    r"(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s*$"
)

ARM_ENV: dict[int, dict[str, str]] = {
    0: {
        "B70_LFM3_Q8P_MOE": "0",
        "B70_LFM3_Q8P_MOE_DPAS": "0",
        "B70_LFM3_Q8P_EMB": "0",
    },
    1: {
        "B70_LFM3_Q8P_MOE": "1",
        "B70_LFM3_Q8P_MOE_DPAS": "1",
        "B70_LFM3_Q8P_EMB": "0",
    },
}

PROSE_PROMPT = (
    "Public libraries have changed repeatedly as new technologies reshaped how people read, learn, and share "
    "information. In three or four clear paragraphs, explain how libraries adapted to printed books, radio and "
    "television, and the internet, and describe what those lessons suggest for libraries in the age of artificial "
    "intelligence. Use concrete examples and plain language."
)

CODE_PROMPT = (
    "Write a Python function merge_intervals(intervals) that merges overlapping closed intervals, handles an empty "
    "input, rejects non-finite bounds with ValueError, and returns a new list sorted by start value. Explain the time "
    "complexity briefly and give three assert-based examples including touching endpoints."
)

COHERENCE_CASES: dict[str, str] = {"prose": PROSE_PROMPT, "code": CODE_PROMPT}

PROMPT_SEED_TEXT = (
    "The city council met on Tuesday to review the annual budget for public transit, housing, and parks. "
    "Residents spoke about bus reliability, safe bicycle lanes, tree cover along crowded streets, and the cost of "
    "renting a small apartment near the river. Engineers presented measurements showing that better maintenance "
    "schedules and clearer signage reduced delays more effectively than adding new concrete lanes. Historians at "
    "the university compared these debates with similar arguments from the nineteenth century, when horse-drawn "
    "trams first connected industrial districts to the older neighborhoods on the hill. Their report noted that "
    "careful record keeping, patient negotiation, and open public meetings helped communities adapt to change "
    "without losing the character of their streets."
)

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()
_STOP_SIGNAL = 0
_CAMPAIGN_STATE: dict[str, Any] = {
    "total_new_gpu_faults": 0,
    "interrupted": None,
    "journal_baseline_hits": None,
    "journal_baseline_count": 0,
}


class GpuFaultError(RuntimeError):
    """New kernel-journal GPU fault detected; campaign must abort immediately."""


class JournalCheckError(RuntimeError):
    """Kernel journal could not be read (fail closed)."""


class CampaignAbortError(RuntimeError):
    """Hard correctness/safety gate failure requiring immediate stop."""


class InterruptedSignal(BaseException):
    def __init__(self, signum: int) -> None:
        super().__init__(f"Received signal {signum}")
        self.signum = signum


def _register_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.add(proc)


def _unregister_proc(proc: subprocess.Popen[Any] | None) -> None:
    with _ACTIVE_LOCK:
        if proc is not None:
            _ACTIVE_PROCS.discard(proc)


def terminate_leader_graceful(proc: subprocess.Popen[Any] | None, grace_s: float = 20.0) -> None:
    """Leader-only graceful stop: proc.terminate() first, never os.killpg(SIGTERM)."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                proc.terminate()
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    pass
        else:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
    finally:
        _unregister_proc(proc)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass


def cleanup_all_procs() -> None:
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        terminate_leader_graceful(proc, grace_s=15.0)


atexit.register(cleanup_all_procs)


def _handle_signal(signum: int, _frame: Any) -> None:
    # Signal context is async-signal-unsafe for Python locks/subprocess waits: set a flag only.
    global _STOP_SIGNAL
    _STOP_SIGNAL = _STOP_SIGNAL or signum


def check_stop_signal() -> None:
    """Run leader-only cleanup outside signal context once _handle_signal has set _STOP_SIGNAL."""
    if _STOP_SIGNAL:
        cleanup_all_procs()
        raise InterruptedSignal(_STOP_SIGNAL)


def make_env(flag: int, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "B70_LFM3_Q8P_MOE",
        "B70_LFM3_Q8P_MOE_DPAS",
        "B70_LFM3_Q8P_EMB",
        "B70_PROF",
        "B70_PREFILL_CHUNK",
        "B70_Q8_PLANAR",
        "B70_MOE_XMX",
        "B70_XMX_PREFILL",
        "B70_PROMPT_LOOKUP",
        "B70_HOST_CACHE",
    ):
        env.pop(key, None)
    env.update(
        {
            "B70_PROF": "0",
            "B70_Q8_PLANAR": "1",
            "B70_MOE_XMX": "1",
            "B70_XMX_PREFILL": "1",
            "B70_PROMPT_LOOKUP": "0",
            "B70_HOST_CACHE": "0",
        }
    )
    env.update(ARM_ENV[flag])
    if extra:
        env.update(extra)
    # Hard pins regardless of inherited environment or extra overrides.
    env["B70_Q8_PLANAR"] = "1"
    env["B70_XMX_PREFILL"] = "1"
    env["B70_LFM3_Q8P_EMB"] = "0"
    env["B70_PROMPT_LOOKUP"] = "0"
    env["B70_HOST_CACHE"] = "0"
    env.pop("B70_PREFILL_CHUNK", None)
    return env


def read_kernel_journal() -> list[str]:
    try:
        res = subprocess.run(
            ["journalctl", "-k", "-b", "--no-pager"],
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise JournalCheckError(f"journalctl invocation failed: {exc}") from exc
    if res.returncode != 0:
        raise JournalCheckError(
            f"journalctl -k -b --no-pager failed rc={res.returncode}: {(res.stderr or '')[-400:]}"
        )
    lines = res.stdout.splitlines() if res.stdout else []
    # journalctl can emit only its own "-- No entries --" marker; that is not a valid kernel log read.
    if not lines or not any(ln.strip() and not ln.startswith("-- ") for ln in lines):
        raise JournalCheckError("journalctl returned empty/inaccessible kernel log output (fail closed)")
    return lines


def journal_fault_hits() -> list[str]:
    return [ln for ln in read_kernel_journal() if JOURNAL_FAULT_RE.search(ln)]


def get_campaign_journal_baseline() -> list[str]:
    """Return the single campaign-wide journal fault baseline, captured once and never re-baselined."""
    if _CAMPAIGN_STATE["journal_baseline_hits"] is None:
        hits = journal_fault_hits()
        _CAMPAIGN_STATE["journal_baseline_hits"] = list(hits)
        _CAMPAIGN_STATE["journal_baseline_count"] = len(hits)
    return _CAMPAIGN_STATE["journal_baseline_hits"]


def diff_fault_hits(before: list[str], after: list[str]) -> list[str]:
    delta = Counter(after) - Counter(before)
    return list(delta.elements())


def sha256_tokens(tokens: list[int]) -> str:
    return hashlib.sha256(
        ",".join(str(t) for t in tokens).encode("utf-8")
    ).hexdigest()


def parse_banner(stdout: str, stderr: str) -> dict[str, Any]:
    text = stdout + "\n" + stderr
    kv_matches = [m.group(1) for m in RE_KV.finditer(text)]
    kv_val = kv_matches[-1] if kv_matches else None
    kv_fields = {
        "kv": kv_val,
        "kv_consistent": bool(kv_matches) and all(k == kv_val for k in kv_matches),
    }
    matches = list(RE_BANNER.finditer(text))
    if not matches:
        return {"present": False, "q8p_moe": None, "dpas": None, "q8p_emb": None, "extra": "", **kv_fields}
    last = matches[-1]
    return {
        "present": True,
        "q8p_moe": last.group(1),
        "dpas": last.group(2),
        "q8p_emb": last.group(3),
        "extra": last.group(4).strip(),
        "count": len(matches),
        "consistent": all(
            (m.group(1), m.group(2), m.group(3))
            == (last.group(1), last.group(2), last.group(3))
            for m in matches
        ),
        **kv_fields,
    }


def parse_engine_output(stdout: str, stderr: str) -> dict[str, Any]:
    pref_matches = list(RE_PREFILL.finditer(stdout))
    dec_matches = list(RE_DECODE.finditer(stdout))
    tok_matches = list(RE_TOKENS.finditer(stdout))
    vram_matches = [float(m.group(1)) for m in RE_VRAM.finditer(stdout + "\n" + stderr)]

    prefill = None
    if pref_matches:
        m = pref_matches[-1]
        prefill = {"n": int(m.group(1)), "ms": float(m.group(2)), "tok_s": float(m.group(3))}
    decode = None
    if dec_matches:
        m = dec_matches[-1]
        decode = {"n": int(m.group(1)), "ms": float(m.group(2)), "tok_s": float(m.group(3))}

    tokens: list[int] | None = None
    tokens_sha = None
    if tok_matches:
        tokens = [int(x) for x in tok_matches[-1].group(1).split(",") if x != ""]
        tokens_sha = sha256_tokens(tokens)

    text = None
    tm = re.search(r"(?:^|\n)TEXT ", stdout)
    if tm is not None:
        text = stdout[tm.end():].rstrip("\r\n")

    return {
        "prefill": prefill,
        "decode": decode,
        "tokens": tokens,
        "tokens_count": len(tokens) if tokens is not None else None,
        "tokens_sha256": tokens_sha,
        "vram_gib": max(vram_matches) if vram_matches else None,
        "banner": parse_banner(stdout, stderr),
        "text": text,
    }


def check_banner_expectation(
    banner: dict[str, Any],
    flag: int,
    mode: str,
    *,
    has_moe: bool,
    expected_kv: str = "f16",
) -> list[str]:
    errs: list[str] = []
    kv_val = banner.get("kv")
    if kv_val != expected_kv or banner.get("kv_consistent") is False:
        errs.append(
            f"effective KV expected kv={expected_kv}, got kv={kv_val} "
            f"(kv_consistent={banner.get('kv_consistent')})"
        )
    if not banner.get("present"):
        errs.append("missing [LFM3] q8p_moe=... dpas=... q8p_emb=... banner")
        return errs
    if banner.get("consistent") is False:
        errs.append(f"inconsistent banner lines across process (count={banner.get('count')})")
    dpas = banner.get("dpas")
    q8p_moe = banner.get("q8p_moe")
    q8p_emb = banner.get("q8p_emb")
    if mode == "lossless" and dpas != "off":
        errs.append(f"lossless requires dpas=off, got dpas={dpas}")
    if has_moe:
        exp_moe = "off" if flag == 0 else "on"
        exp_dpas = "off" if (flag == 0 or mode == "lossless") else "on"
        # B70_LFM3_Q8P_EMB is pinned to 0 on default runs for both flag=0 and flag=1.
        exp_emb = "off"
        if q8p_moe != exp_moe:
            errs.append(f"q8p_moe expected {exp_moe}, got {q8p_moe}")
        if dpas != exp_dpas:
            errs.append(f"dpas expected {exp_dpas}, got {dpas}")
        if q8p_emb != exp_emb:
            errs.append(f"q8p_emb expected {exp_emb}, got {q8p_emb}")
    else:
        # Dense 2.6B model has no MoE expert banks; MoE/DPAS/embedding banners must all be off.
        for name, got in (("q8p_moe", q8p_moe), ("dpas", dpas), ("q8p_emb", q8p_emb)):
            if got != "off":
                errs.append(f"{name} expected off for has_moe=False, got {got}")
    return errs


def parse_prof_buckets(
    text: str, tags: tuple[str, ...] = ("lfm3_prefill", "lfm3_decode"), top_n: int = 25
) -> dict[str, Any]:
    """Aggregate one or more ProfAccum report blocks per tag into top buckets by ms/step."""
    out: dict[str, Any] = {}
    for tag in tags:
        out[tag] = {
            "present": False,
            "blocks": 0,
            "steps_total": 0,
            "tokens_total": 0,
            "wall_ms_per_step_avg": 0.0,
            "gpu_busy_ms_per_step_avg": 0.0,
            "gpu_span_ms_per_step_avg": 0.0,
            "n_buckets_total": 0,
            "timing_valid": True,
            "top_buckets": [],
        }
    agg: dict[str, dict[str, Any]] = {
        t: {"buckets": {}, "wall_ms_sum": 0.0, "busy_ms_sum": 0.0, "span_ms_sum": 0.0}
        for t in tags
    }

    cur_tag: str | None = None
    cur_steps = 0
    for line in text.splitlines():
        hdr = RE_PROF_HDR.match(line)
        if hdr:
            t = hdr.group(1)
            cur_tag = t if t in agg else None
            if cur_tag is not None:
                steps = int(hdr.group(2))
                toks = int(hdr.group(3))
                tail = hdr.group(4)
                cur_steps = steps
                wall_m = re.search(r"wall=(\S+)\s+ms/step", tail)
                busy_m = re.search(r"gpu_busy=(\S+)\s+ms/step", tail)
                span_m = re.search(r"gpu_span=(\S+)\s+ms/step", tail)
                try:
                    wall = float(wall_m.group(1)) if wall_m else float("nan")
                    busy = float(busy_m.group(1)) if busy_m else float("nan")
                    span = float(span_m.group(1)) if span_m else float("nan")
                except ValueError:
                    wall = busy = span = float("nan")
                timing_ok = all(math.isfinite(v) and v >= 0.0 for v in (wall, busy, span)) and steps > 0
                st = out[cur_tag]
                if not timing_ok:
                    st["timing_valid"] = False
                    cur_steps = 0
                st["present"] = True
                st["blocks"] += 1
                st["steps_total"] += steps
                st["tokens_total"] += toks
                agg[cur_tag]["wall_ms_sum"] += wall * steps
                agg[cur_tag]["busy_ms_sum"] += busy * steps
                agg[cur_tag]["span_ms_sum"] += span * steps
            continue

        any_m = RE_PROF_ANY.match(line)
        if any_m and any_m.group(1) not in agg:
            cur_tag = None
            continue
        if cur_tag is None or cur_steps <= 0:
            continue
        row = RE_PROF_ROW.match(line)
        if not row or row.group(1) != cur_tag:
            continue
        label = row.group(2).strip()
        ms_s = float(row.group(3))
        lnch_s = float(row.group(6))
        gbps = float(row.group(8))
        b = agg[cur_tag]["buckets"].setdefault(
            label, {"ms_total": 0.0, "lnch_total": 0.0, "gbps_ms_weighted": 0.0}
        )
        ms_block = ms_s * cur_steps
        b["ms_total"] += ms_block
        b["lnch_total"] += lnch_s * cur_steps
        b["gbps_ms_weighted"] += gbps * ms_block

    for tag in tags:
        st = out[tag]
        steps_total = st["steps_total"]
        toks_total = st["tokens_total"]
        wall_sum = agg[tag]["wall_ms_sum"]
        if steps_total > 0:
            st["wall_ms_per_step_avg"] = round(wall_sum / steps_total, 4)
            st["gpu_busy_ms_per_step_avg"] = round(agg[tag]["busy_ms_sum"] / steps_total, 4)
            st["gpu_span_ms_per_step_avg"] = round(agg[tag]["span_ms_sum"] / steps_total, 4)
        rows_out: list[dict[str, Any]] = []
        for label, b in agg[tag]["buckets"].items():
            ms_total = b["ms_total"]
            lnch_total = b["lnch_total"]
            rows_out.append(
                {
                    "bucket": label,
                    "ms_per_step": round(ms_total / steps_total, 4) if steps_total else 0.0,
                    "ms_per_tok": round(ms_total / toks_total, 5) if toks_total else 0.0,
                    "pct_wall": round(100.0 * ms_total / wall_sum, 2) if wall_sum > 0 else 0.0,
                    "lnch_per_step": round(lnch_total / steps_total, 2) if steps_total else 0.0,
                    "us_per_lnch": round(1e3 * ms_total / lnch_total, 2) if lnch_total > 0 else 0.0,
                    "gbps": round(b["gbps_ms_weighted"] / ms_total, 1) if ms_total > 0 else 0.0,
                }
            )
        rows_out.sort(key=lambda r: r["ms_per_step"], reverse=True)
        st["n_buckets_total"] = len(rows_out)
        st["top_buckets"] = rows_out[:top_n]
    return out


def check_prof_report(prof: dict[str, Any]) -> list[str]:
    """Fail closed on missing tags, zero steps, empty buckets, or non-finite timing fields."""
    errs: list[str] = []
    scalar_fields = ("wall_ms_per_step_avg", "gpu_busy_ms_per_step_avg", "gpu_span_ms_per_step_avg")
    bucket_fields = ("ms_per_step", "ms_per_tok", "pct_wall", "lnch_per_step", "us_per_lnch", "gbps")

    def finite_nonneg(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0.0

    for tag in ("lfm3_prefill", "lfm3_decode"):
        st = prof.get(tag)
        if not isinstance(st, dict) or not st.get("present"):
            errs.append(f"no [B70_PROF:{tag}] report found (Track A profiler hook missing?)")
            continue
        if st.get("steps_total", 0) <= 0 or st.get("blocks", 0) <= 0:
            errs.append(f"{tag} has non-positive steps/blocks (steps={st.get('steps_total')}, blocks={st.get('blocks')})")
        if not st.get("timing_valid", False):
            errs.append(f"{tag} has missing, non-finite, or invalid header timing fields")
        for field in scalar_fields:
            if not finite_nonneg(st.get(field)):
                errs.append(f"{tag} non-finite/invalid {field}={st.get(field)}")
        rows = st.get("top_buckets") or []
        if st.get("n_buckets_total", 0) <= 0 or not rows:
            errs.append(f"{tag} has no parsed bucket rows")
        for row in rows:
            for field in bucket_fields:
                if not finite_nonneg(row.get(field)):
                    errs.append(f"{tag} bucket {row.get('bucket')} has non-finite/invalid {field}={row.get(field)}")
    return errs


def tokenize_prompt_ids(binary: str, model: str, cache: dict[str, list[int]]) -> list[int]:
    if model in cache:
        return cache[model]
    env = make_env(0)
    res = subprocess.run(
        [binary, "--model", model, "--tokenize-only", "--prompt", PROMPT_SEED_TEXT],
        text=True,
        capture_output=True,
        env=env,
        timeout=120,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"--tokenize-only failed for {model} rc={res.returncode}: {res.stderr[-800:]}"
        )
    m = re.search(r"^TOKENS\s+([0-9,]+)\s*$", res.stdout, re.M)
    if not m:
        raise RuntimeError(f"Could not parse tokenize-only TOKENS line for {model}: {res.stdout[-300:]}")
    ids = [int(x) for x in m.group(1).split(",") if x != ""]
    if not ids:
        raise RuntimeError(f"Tokenized seed produced 0 tokens for {model}")
    cache[model] = ids
    return ids


def make_fixed_prompt(ids_base: list[int], n_tokens: int) -> list[int]:
    return [ids_base[i % len(ids_base)] for i in range(n_tokens)]


def run_fresh_process(
    *,
    cmd: list[str],
    env: dict[str, str],
    tag: str,
    log_dir: Path,
    timeout_s: float,
    fault_poll_s: float,
) -> dict[str, Any]:
    """Run one fresh b70_engine process with fail-closed journal checks before and after."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{tag}.stdout.log"
    stderr_path = log_dir / f"{tag}.stderr.log"

    check_stop_signal()
    # One continuous campaign baseline: faults from earlier runs are never absorbed into a new baseline.
    baseline_hits = list(get_campaign_journal_baseline())
    baseline_count = len(baseline_hits)
    before_hits = journal_fault_hits()
    before_count = len(before_hits)
    pre_run_new = diff_fault_hits(baseline_hits, before_hits)
    if pre_run_new:
        _CAMPAIGN_STATE["total_new_gpu_faults"] += len(pre_run_new)
        raise GpuFaultError(f"new GPU faults detected since campaign baseline before {tag}: {pre_run_new[:3]}")

    t0 = time.monotonic()
    last_poll = t0
    timed_out = False
    mid_faults: list[str] = []
    proc: subprocess.Popen[bytes] | None = None
    rc: int | None = None

    out_f = stdout_path.open("wb")
    err_f = stderr_path.open("wb")
    after_hits: list[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f, env=env
        )
        _register_proc(proc)
        deadline = t0 + timeout_s
        while True:
            check_stop_signal()
            rc = proc.poll()
            if rc is not None:
                break
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                terminate_leader_graceful(proc, grace_s=20.0)
                break
            if now - last_poll >= fault_poll_s:
                cur_hits = journal_fault_hits()
                new_mid = diff_fault_hits(baseline_hits, cur_hits)
                if new_mid:
                    mid_faults = new_mid
                    terminate_leader_graceful(proc, grace_s=15.0)
                    break
                last_poll = now
            time.sleep(min(0.5, max(0.05, min(2.0, fault_poll_s / 4.0))))
    finally:
        if proc is not None and proc.poll() is None:
            terminate_leader_graceful(proc, grace_s=15.0)
        _unregister_proc(proc)
        out_f.close()
        err_f.close()
        # Always run the post-run journal check even on signal/exception (fail-closed).
        after_hits = journal_fault_hits()

    after_count = len(after_hits)
    new_fault_lines = diff_fault_hits(baseline_hits, after_hits)
    for ln in mid_faults:
        if ln not in new_fault_lines:
            new_fault_lines.append(ln)
    new_faults = max(len(new_fault_lines), max(0, after_count - baseline_count))
    if new_faults > 0 and not new_fault_lines:
        new_fault_lines = after_hits[-new_faults:]

    wall_s = round(time.monotonic() - t0, 3)
    if proc is not None and rc is None:
        rc = proc.returncode
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_engine_output(stdout, stderr)

    _CAMPAIGN_STATE["total_new_gpu_faults"] += new_faults
    print(
        f"[{tag}] rc={rc} wall={wall_s}s NEW_FAULTS={new_faults} "
        f"TOTAL_NEW_GPU_FAULTS={_CAMPAIGN_STATE['total_new_gpu_faults']}",
        flush=True,
    )

    rec: dict[str, Any] = {
        "tag": tag,
        "cmd": cmd,
        "arm_env": {k: env.get(k) for k in ARM_ENV[0]},
        "B70_PROF": env.get("B70_PROF"),
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "journal_baseline_faults": baseline_count,
        "journal_faults_before": before_count,
        "journal_faults_after": after_count,
        "NEW_FAULTS": new_faults,
        "B70_MOE_XMX": env.get("B70_MOE_XMX"),
        "new_fault_lines": new_fault_lines[:20],
    }
    rec.update(parsed)

    if new_faults != 0:
        raise GpuFaultError(
            f"NEW_FAULTS={new_faults} during {tag}: {new_fault_lines[:3]}"
        )
    if timed_out:
        raise CampaignAbortError(
            f"TIMEOUT after {timeout_s}s during {tag}; aborting before next GPU arm"
        )
    return rec


def summarize_abba(runs: list[dict[str, Any]], gen_tokens: int | None = None) -> dict[str, Any]:
    f0 = [r for r in runs if r.get("flag") == 0]
    f1 = [r for r in runs if r.get("flag") == 1]

    def stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        pt = [r["prefill"]["tok_s"] for r in rs if r.get("prefill")]
        dt = [r["decode"]["tok_s"] for r in rs if r.get("decode")]
        pm = round(statistics.mean(pt), 3) if pt else None
        dm = round(statistics.mean(dt), 3) if dt else None
        return {
            "n_runs": len(rs),
            "n_prefill_samples": len(pt),
            "n_decode_samples": len(dt),
            "prefill_tps_list": pt,
            "decode_tps_list": dt,
            "prefill_tps_mean": pm,
            "decode_tps_mean": dm,
            "prefill_tps_pstdev": round(statistics.pstdev(pt), 3) if len(pt) > 1 else 0.0,
            "decode_tps_pstdev": round(statistics.pstdev(dt), 3) if len(dt) > 1 else 0.0,
            "tokens_sha256": [r.get("tokens_sha256") for r in rs],
        }

    s0 = stats(f0)
    s1 = stats(f1)
    p_ratio = (
        s1["prefill_tps_mean"] / s0["prefill_tps_mean"]
        if s0["prefill_tps_mean"] and s1["prefill_tps_mean"]
        else None
    )
    d_ratio = (
        s1["decode_tps_mean"] / s0["decode_tps_mean"]
        if s0["decode_tps_mean"] and s1["decode_tps_mean"]
        else None
    )
    hashes = s0["tokens_sha256"] + s1["tokens_sha256"]
    parity_errors: list[str] = []
    if len(runs) != 4 or len(s0["tokens_sha256"]) != 2 or len(s1["tokens_sha256"]) != 2:
        parity_errors.append(
            f"expected complete 0->1->1->0 streams (2 per flag, 4 total), got {len(runs)} runs "
            f"(flag0={len(s0['tokens_sha256'])}, flag1={len(s1['tokens_sha256'])})"
        )
    if any(not isinstance(h, str) or not h for h in hashes):
        parity_errors.append("missing/None tokens_sha256 in at least one of the 4 runs")

    for r in runs:
        label = str(r.get("tag", f"flag{r.get('flag')}"))
        toks = r.get("tokens")
        tc = r.get("tokens_count")
        if tc is None and isinstance(toks, list):
            tc = len(toks)
        dec = r.get("decode")
        dn = dec.get("n") if isinstance(dec, dict) else None
        tgt = gen_tokens if gen_tokens is not None else r.get("gen_target")
        if tc is not None or dn is not None or tgt is not None:
            if not isinstance(tc, int) or isinstance(tc, bool) or tc <= 0:
                parity_errors.append(f"{label} invalid tokens_count={tc}")
            else:
                if dn != tc:
                    parity_errors.append(f"{label} decode token count {dn} != tokens_count {tc}")
                if tgt is not None and tc != tgt:
                    parity_errors.append(f"{label} token count {tc} != requested gen_tokens {tgt}")
                if isinstance(toks, list) and len(toks) != tc:
                    parity_errors.append(f"{label} len(TOKENS)={len(toks)} != tokens_count {tc}")

    valid_hashes = [h for h in hashes if isinstance(h, str) and h]
    all_sha = set(valid_hashes)
    token_sha_equal = not parity_errors and len(all_sha) == 1 and len(valid_hashes) == 4

    return {
        "flag0": s0,
        "flag1": s1,
        "prefill_tps_ratio_1_over_0": round(p_ratio, 4) if p_ratio is not None else None,
        "decode_tps_ratio_1_over_0": round(d_ratio, 4) if d_ratio is not None else None,
        # Token-ID sequence SHA equality only: says nothing about floating-point bitwise 0-ULP parity.
        "token_sha_equal": token_sha_equal,
        "parity_errors": parity_errors,
        "all_tokens_sha256_equal": sorted(all_sha) if all_sha else [],
    }


def run_abba_cell(
    *,
    section: str,
    label: str,
    binary: str,
    model: str,
    card: int,
    ctx: int,
    kv: str,
    mode: str,
    prefill_tokens: int,
    gen: int,
    timeout_s: float,
    fault_poll_s: float,
    log_dir: Path,
    prompt_cache: dict[str, list[int]],
    has_moe: bool,
) -> dict[str, Any]:
    base_ids = tokenize_prompt_ids(binary, model, prompt_cache)
    prompt_ids = make_fixed_prompt(base_ids, prefill_tokens)

    runs: list[dict[str, Any]] = []
    for idx, flag in enumerate(ABBA_FLAGS):
        tag = f"{label}_pos{idx}_flag{flag}"
        cmd = [
            binary,
            "--model",
            model,
            "--card",
            str(card),
            "--ctx",
            str(ctx),
            "--kv",
            kv,
            "--mode",
            mode,
            "--tokens",
            ",".join(str(t) for t in prompt_ids),
            "--gen",
            str(gen),
        ]
        # Lossless rollback oracle: avoid inherited Q8-XMX FP16 rounding at M=256 on flag=0.
        extra_env = {"B70_MOE_XMX": "0", "B70_LFM3_Q8P_EMB": "0"} if (mode == "lossless" and flag == 0) else None
        rec = run_fresh_process(
            cmd=cmd,
            env=make_env(flag, extra_env),
            tag=tag,
            log_dir=log_dir / section,
            timeout_s=timeout_s,
            fault_poll_s=fault_poll_s,
        )
        rec["flag"] = flag
        rec["kv"] = kv
        rec["gen_target"] = gen
        rec["arm_position"] = idx
        rec["banner_errors"] = check_banner_expectation(
            rec["banner"], flag, mode, has_moe=has_moe, expected_kv=kv
        )
        print(
            f"  [{label}] arm_pos={idx} flag={flag} "
            f"prefill={rec['prefill']} decode={rec['decode']} "
            f"banner={rec['banner']['q8p_moe']}/{rec['banner']['dpas']}/{rec['banner']['q8p_emb']} "
            f"sha={(rec['tokens_sha256'] or '')[:16]} banner_errs={rec['banner_errors']}",
            flush=True,
        )
        runs.append(rec)

    summary = summarize_abba(runs, gen_tokens=gen)
    gate_errors: list[str] = []
    for r in runs:
        if r["returncode"] != 0 or r["timed_out"]:
            gate_errors.append(f"{r['tag']} failed rc={r['returncode']} timed_out={r['timed_out']}")
        if r["NEW_FAULTS"] != 0:
            gate_errors.append(f"{r['tag']} NEW_FAULTS={r['NEW_FAULTS']}")
        for be in r["banner_errors"]:
            gate_errors.append(f"{r['tag']}: {be}")
        if r["prefill"] is None or r["decode"] is None:
            gate_errors.append(f"{r['tag']} missing PREFILL/DECODE line")
        else:
            if r["prefill"]["n"] != prefill_tokens:
                gate_errors.append(
                    f"{r['tag']} PREFILL n={r['prefill']['n']} != {prefill_tokens}"
                )
            if r["decode"]["n"] != gen:
                gate_errors.append(f"{r['tag']} DECODE n={r['decode']['n']} != gen_tokens={gen}")
        if not r.get("tokens_sha256") or r.get("tokens_count") != gen:
            gate_errors.append(
                f"{r['tag']} incomplete TOKENS stream: tokens_count={r.get('tokens_count')} "
                f"sha_present={bool(r.get('tokens_sha256'))} expected={gen}"
            )
    if mode == "lossless" and not summary["token_sha_equal"]:
        gate_errors.append("lossless token_sha_equal=False: " + "; ".join(summary["parity_errors"]))
    return {
        "section": section,
        "label": label,
        "model": model,
        "mode": mode,
        "kv": kv,
        "ctx": ctx,
        "prefill_tokens_target": prefill_tokens,
        "gen_target": gen,
        "abba_order": list(ABBA_FLAGS),
        "runs": runs,
        "summary": summary,
        "gate_errors": gate_errors,
        "pass": not gate_errors,
    }


def check_coherence_text(text: str | None) -> dict[str, Any]:
    if not text or not text.strip():
        return {"pass": False, "reason": "empty TEXT output", "n_chars": len(text or "")}
    s = text.strip()
    n_chars = len(s)
    words = re.findall(r"[A-Za-z][A-Za-z0-9'_-]*", s.lower())
    n_words = len(words)
    distinct = len(set(words))
    distinct_ratio = distinct / n_words if n_words else 0.0
    printable_ratio = (
        sum(1 for c in s if c.isprintable() or c in "\n\r\t") / n_chars if n_chars else 0.0
    )
    alpha_ratio = sum(1 for c in s if c.isalpha()) / n_chars if n_chars else 0.0
    grams = [tuple(words[i:i + 4]) for i in range(max(0, len(words) - 3))]
    top_gram_frac = (Counter(grams).most_common(1)[0][1] / len(grams)) if grams else 0.0

    reasons: list[str] = []
    if n_chars < 80:
        reasons.append(f"too short ({n_chars} chars < 80)")
    if n_words < 15:
        reasons.append(f"too few words ({n_words} < 15)")
    if distinct_ratio < 0.25:
        reasons.append(f"low distinct-word ratio ({distinct_ratio:.3f} < 0.25)")
    if top_gram_frac > 0.25 and len(grams) >= 16:
        reasons.append(f"repetitive 4-gram loop (top frac={top_gram_frac:.3f} > 0.25)")
    if printable_ratio < 0.95:
        reasons.append(f"low printable ratio ({printable_ratio:.3f})")
    if alpha_ratio < 0.30:
        reasons.append(f"low alphabetic ratio ({alpha_ratio:.3f})")
    return {
        "pass": not reasons,
        "reason": "ok" if not reasons else "; ".join(reasons),
        "n_chars": n_chars,
        "n_words": n_words,
        "distinct_word_ratio": round(distinct_ratio, 3),
        "top_4gram_frac": round(top_gram_frac, 3),
        "printable_ratio": round(printable_ratio, 3),
        "alpha_ratio": round(alpha_ratio, 3),
    }


def run_coherence_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    case_names = [c.strip() for c in args.coherence_cases.split(",") if c.strip()]
    if not case_names:
        raise ValueError("--coherence-cases must be non-empty")
    cases_out: list[dict[str, Any]] = []
    errors: list[str] = []
    for name in case_names:
        if name not in COHERENCE_CASES:
            raise ValueError(f"Unknown coherence case {name!r}; choose from {sorted(COHERENCE_CASES)}")
        prompt = args.coherence_prompt if args.coherence_prompt else COHERENCE_CASES[name]
        runs: dict[str, Any] = {}
        for flag in (0, 1):
            tag = f"coherence_{name}_flag{flag}"
            cmd = [
                args.binary,
                "--model",
                args.model_24b,
                "--card",
                str(args.card),
                "--ctx",
                str(args.ctx),
                "--kv",
                args.kv,
                "--mode",
                "balanced",
                "--prompt",
                prompt,
                "--gen",
                str(args.coherence_gen),
            ]
            rec = run_fresh_process(
                cmd=cmd,
                env=make_env(flag),
                tag=tag,
                log_dir=log_dir / "coherence",
                timeout_s=args.timeout_s,
                fault_poll_s=args.fault_poll_s,
            )
            rec["flag"] = flag
            rec["kv"] = args.kv
            rec["banner_errors"] = check_banner_expectation(
                rec["banner"], flag, "balanced", has_moe=True, expected_kv=args.kv
            )
            rec["coherence_check"] = check_coherence_text(rec.get("text"))
            runs[f"flag{flag}"] = rec
            if rec["returncode"] != 0 or rec["timed_out"]:
                errors.append(f"{tag} rc={rec['returncode']} timed_out={rec['timed_out']}")
            for be in rec["banner_errors"]:
                errors.append(f"{tag}: {be}")
            if not rec["coherence_check"]["pass"]:
                errors.append(f"{tag} degenerate text: {rec['coherence_check']['reason']}")

        t0_txt = runs["flag0"].get("text") or ""
        t1_txt = runs["flag1"].get("text") or ""
        sim = difflib.SequenceMatcher(None, t0_txt, t1_txt, autojunk=False).ratio() if (t0_txt or t1_txt) else 0.0
        s0_sha = runs["flag0"].get("tokens_sha256")
        s1_sha = runs["flag1"].get("tokens_sha256")
        same_sha = s0_sha is not None and s0_sha == s1_sha
        cases_out.append(
            {
                "case": name,
                "prompt": prompt,
                "gen": args.coherence_gen,
                "mode": "balanced",
                "kv": args.kv,
                "flag0": runs["flag0"],
                "flag1": runs["flag1"],
                "text_similarity_ratio": round(sim, 4),
                "tokens_exact_match": same_sha,
            }
        )
        print(
            f"  [coherence:{name}] flag0_ok={runs['flag0']['coherence_check']['pass']} "
            f"flag1_ok={runs['flag1']['coherence_check']['pass']} sim={sim:.3f} exact={same_sha}",
            flush=True,
        )
    return {"cases": cases_out, "errors": errors, "pass": not errors}


def run_prof_section(args: argparse.Namespace, log_dir: Path, prompt_cache: dict[str, list[int]]) -> dict[str, Any]:
    arms = [int(a.strip()) for a in args.prof_arms.split(",") if a.strip()]
    if not arms:
        raise ValueError("--prof-arms must be non-empty")
    for a in arms:
        if a not in (0, 1):
            raise ValueError(f"Invalid --prof-arms entry {a}; expected 0 or 1")
    base_ids = tokenize_prompt_ids(args.binary, args.model_24b, prompt_cache)
    prompt_ids = make_fixed_prompt(base_ids, args.prefill_tokens)
    runs: list[dict[str, Any]] = []
    errors: list[str] = []
    for flag in arms:
        tag = f"prof_balanced_flag{flag}"
        cmd = [
            args.binary,
            "--model",
            args.model_24b,
            "--card",
            str(args.card),
            "--ctx",
            str(args.ctx),
            "--kv",
            args.kv,
            "--mode",
            "balanced",
            "--tokens",
            ",".join(str(t) for t in prompt_ids),
            "--gen",
            str(args.gen),
        ]
        rec = run_fresh_process(
            cmd=cmd,
            env=make_env(flag, {"B70_PROF": "1"}),
            tag=tag,
            log_dir=log_dir / "prof",
            timeout_s=args.timeout_s,
            fault_poll_s=args.fault_poll_s,
        )
        rec["flag"] = flag
        rec["kv"] = args.kv
        combined_log = Path(rec["stdout_log"]).read_text(encoding="utf-8", errors="replace") + "\n" + Path(
            rec["stderr_log"]
        ).read_text(encoding="utf-8", errors="replace")
        rec["prof"] = parse_prof_buckets(combined_log, top_n=args.prof_top_n)
        rec["banner_errors"] = check_banner_expectation(
            rec["banner"], flag, "balanced", has_moe=True, expected_kv=args.kv
        )
        if rec["B70_PROF"] != "1":
            errors.append(f"{tag} expected B70_PROF=1, got {rec['B70_PROF']}")
        for pe in check_prof_report(rec["prof"]):
            errors.append(f"{tag}: {pe}")
        if rec["returncode"] != 0 or rec["timed_out"]:
            errors.append(f"{tag} rc={rec['returncode']} timed_out={rec['timed_out']}")
        if rec.get("NEW_FAULTS", 0) != 0:
            errors.append(f"{tag} NEW_FAULTS={rec.get('NEW_FAULTS')}")
        for be in rec["banner_errors"]:
            errors.append(f"{tag}: {be}")
        runs.append(rec)
    return {"runs": runs, "top_n": args.prof_top_n, "errors": errors, "pass": not errors}


def run_sanity_26b(args: argparse.Namespace, log_dir: Path, prompt_cache: dict[str, list[int]]) -> dict[str, Any]:
    modes_out: dict[str, Any] = {}
    errors: list[str] = []
    tol = 1.0 - args.max_regression_pct / 100.0
    for mode in ("lossless", "balanced"):
        cell = run_abba_cell(
            section="sanity_26b",
            label=f"sanity_26b_{mode}",
            binary=args.binary,
            model=args.model_26b,
            card=args.card,
            ctx=args.ctx,
            kv=args.kv,
            mode=mode,
            prefill_tokens=args.prefill_tokens,
            gen=args.gen,
            timeout_s=args.timeout_s,
            fault_poll_s=args.fault_poll_s,
            log_dir=log_dir,
            prompt_cache=prompt_cache,
            has_moe=False,
        )
        p_ratio = cell["summary"]["prefill_tps_ratio_1_over_0"]
        d_ratio = cell["summary"]["decode_tps_ratio_1_over_0"]
        reg_errs: list[str] = []
        if p_ratio is None or p_ratio < tol:
            reg_errs.append(f"prefill regression beyond {args.max_regression_pct}%: ratio={p_ratio}")
        if d_ratio is None or d_ratio < tol:
            reg_errs.append(f"decode regression beyond {args.max_regression_pct}%: ratio={d_ratio}")
        if mode == "lossless" and not cell["summary"]["token_sha_equal"]:
            reg_errs.append("lossless TOKENS token_sha_equal=False (token stream mismatch or incomplete stream)")
        cell["regression_errors"] = reg_errs
        cell["max_regression_pct"] = args.max_regression_pct
        cell["pass"] = bool(cell["pass"]) and not cell["gate_errors"] and not reg_errs
        # Propagate every cell gate error into section errors so a failed cell can never pass sanity_26b.
        for e in cell["gate_errors"]:
            errors.append(f"{mode}: {e}")
        for e in reg_errs:
            errors.append(f"{mode}: {e}")
        modes_out[mode] = cell
    return {"modes": modes_out, "errors": errors, "pass": not errors}


def fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def render_md(result: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = result["meta"]
    lines.append("# Wave-LFM1 (`lfm3_tu.o`) Q8_0_P MoE / Embed Benchmark & Test Report")
    lines.append("")
    lines.append(f"- Generated: `{meta['generated_utc']}`")
    lines.append(f"- Status: **{result['status']}** · Overall pass: `{result['pass']}`")
    lines.append(
        f"- GPU journal faults: **`TOTAL_NEW_GPU_FAULTS={result['TOTAL_NEW_GPU_FAULTS']}`** "
        "(fail-closed `journalctl -k -b --no-pager` before & after every run)"
    )
    if meta.get("interrupted"):
        lines.append(f"- Interrupted by signal: `{meta['interrupted']}`")
    if result.get("fatal_error"):
        lines.append(f"- Fatal error: `{result['fatal_error']}`")
    lines.append(f"- Binary: `{meta['binary']}` · Card: `{meta['card']}` · Git: `{meta.get('git_head', 'unknown')}`")
    lines.append(f"- 24B model: `{meta['model_24b']}`")
    lines.append(f"- 2.6B model: `{meta['model_26b']}`")
    lines.append(f"- Sections run: `{', '.join(meta['sections'])}`")
    lines.append("")

    secs = result.get("sections", {})

    def render_cell(title: str, cell: dict[str, Any]) -> None:
        s = cell["summary"]
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            f"- Mode `{cell['mode']}`, KV `{cell['kv']}`, ctx `{cell['ctx']}`, "
            f"prompt `{cell['prefill_tokens_target']}` tok, gen `{cell['gen_target']}` · "
            f"ABBA order `{cell['abba_order']}` · pass=`{cell['pass']}`"
        )
        lines.append(f"- `TOKENS` token_sha_equal (token-ID SHA-256 equality, not floating-point 0-ULP): **`{s['token_sha_equal']}`** ({', '.join(h[:16] + '…' for h in s['all_tokens_sha256_equal'])})")
        lines.append("")
        lines.append("| Flag | Fresh procs | Prefill tok/s (mean) | Decode tok/s (mean) | Prefill samples | Decode samples |")
        lines.append("|---|---:|---:|---:|---|---|")
        lines.append(
            f"| 0 (baseline) | {s['flag0']['n_runs']} | {fmt(s['flag0']['prefill_tps_mean'])} | "
            f"{fmt(s['flag0']['decode_tps_mean'])} | {s['flag0']['prefill_tps_list']} | {s['flag0']['decode_tps_list']} |"
        )
        lines.append(
            f"| 1 (candidate) | {s['flag1']['n_runs']} | {fmt(s['flag1']['prefill_tps_mean'])} | "
            f"{fmt(s['flag1']['decode_tps_mean'])} | {s['flag1']['prefill_tps_list']} | {s['flag1']['decode_tps_list']} |"
        )
        lines.append(
            f"| **Ratio (1 / 0)** | - | **{fmt(s['prefill_tps_ratio_1_over_0'], 4)}x** | "
            f"**{fmt(s['decode_tps_ratio_1_over_0'], 4)}x** | - | - |"
        )
        lines.append("")
        lines.append("| Pos | Flag | `q8p_moe` | `dpas` | `q8p_emb` | VRAM GiB | NEW_FAULTS | Banner / RC |")
        lines.append("|---:|---:|---|---|---|---:|---:|---|")
        for r in cell["runs"]:
            b = r["banner"]
            ok = r["returncode"] == 0 and not r["banner_errors"] and r["NEW_FAULTS"] == 0
            lines.append(
                f"| {r['arm_position']} | {r['flag']} | {b.get('q8p_moe')} | {b.get('dpas')} | {b.get('q8p_emb')} | "
                f"{fmt(r.get('vram_gib'))} | {r['NEW_FAULTS']} | {'OK' if ok else 'FAIL: ' + '; '.join(r['banner_errors'])} |"
            )
        if cell.get("gate_errors"):
            lines.append("")
            lines.append("Gate errors: `" + "`; `".join(cell["gate_errors"]) + "`")
        if cell.get("regression_errors"):
            lines.append(f"- Regression check errors: `{'; '.join(cell['regression_errors'])}`")
        lines.append("")

    if "abba_lossless" in secs:
        c = secs["abba_lossless"]
        lines.append("## 1. `abba_lossless` — Token SHA-256 Parity ABBA")
        lines.append("")
        render_cell("LFM2.5-24B-A2B `--mode lossless --kv f16`", c)

    if "abba_balanced" in secs:
        c = secs["abba_balanced"]
        lines.append("## 2. `abba_balanced` — DPAS + Q8_0_P Speed ABBA")
        lines.append("")
        render_cell("LFM2.5-24B-A2B `--mode balanced --kv f16`", c)

    if "coherence" in secs:
        coh = secs["coherence"]
        lines.append("## 3. `coherence` — Balanced Mode Natural Text & Code (`--gen 96`)")
        lines.append("")
        lines.append(f"Section pass: **`{coh['pass']}`**")
        if coh.get("errors"):
            lines.append(f"- Errors: `{'; '.join(coh['errors'])}`")
        lines.append("")
        for case in coh["cases"]:
            lines.append(f"### Case `{case['case']}` (`--mode {case['mode']} --kv {case['kv']}`)")
            lines.append("")
            lines.append(f"Prompt: > {case['prompt']}")
            lines.append("")
            lines.append(
                f"- Text similarity (SequenceMatcher ratio): `{case['text_similarity_ratio']}` · "
                f"exact `TOKENS` match: `{case['tokens_exact_match']}`"
            )
            for fk in ("flag0", "flag1"):
                r = case[fk]
                cc = r["coherence_check"]
                b = r["banner"]
                lines.append("")
                lines.append(
                    f"#### `flag={1 if fk == 'flag1' else 0}` — coherent=`{cc['pass']}` "
                    f"({cc['reason']}), `q8p_moe={b.get('q8p_moe')} dpas={b.get('dpas')} q8p_emb={b.get('q8p_emb')}`, "
                    f"NEW_FAULTS={r['NEW_FAULTS']}"
                )
                lines.append("")
                lines.append("```text")
                lines.append(r.get("text") or "<no TEXT output>")
                lines.append("```")
            lines.append("")

    if "prof" in secs:
        pr = secs["prof"]
        lines.append("## 4. `prof` — `B70_PROF=1` Top `lfm3_prefill` / `lfm3_decode` Buckets")
        lines.append("")
        lines.append(f"Section pass: **`{pr['pass']}`** (top N = `{pr['top_n']}`)")
        if pr.get("errors"):
            lines.append(f"- Errors: `{'; '.join(pr['errors'])}`")
        for r in pr["runs"]:
            lines.append("")
            lines.append(
                f"### `flag={r['flag']}` (`--mode balanced --kv {r.get('kv', 'f16')}`, NEW_FAULTS={r['NEW_FAULTS']}, "
                f"banner `q8p_moe={r['banner'].get('q8p_moe')} dpas={r['banner'].get('dpas')} q8p_emb={r['banner'].get('q8p_emb')}`)"
            )
            for tname in ("lfm3_prefill", "lfm3_decode"):
                tinfo = r["prof"][tname]
                lines.append("")
                lines.append(
                    f"#### `{tname}` — blocks={tinfo['blocks']}, steps={tinfo['steps_total']}, "
                    f"wall={tinfo['wall_ms_per_step_avg']} ms/step, gpu_busy={tinfo['gpu_busy_ms_per_step_avg']} ms/step, "
                    f"buckets_total={tinfo['n_buckets_total']}"
                )
                lines.append("")
                lines.append("| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch | GB/s |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|")
                for b in tinfo["top_buckets"]:
                    lines.append(
                        f"| `{b['bucket']}` | {b['ms_per_step']:.3f} | {b['ms_per_tok']:.4f} | "
                        f"{b['pct_wall']:.2f}% | {b['lnch_per_step']:.1f} | {b['us_per_lnch']:.2f} | {b['gbps']:.1f} |"
                    )
        lines.append("")

    if "sanity_26b" in secs:
        s26 = secs["sanity_26b"]
        lines.append("## 5. `sanity_26b` — `LFM2.5-2.6B-Q8_0` Lossless & Balanced")
        lines.append("")
        lines.append(f"Section pass: **`{s26['pass']}`** (regression tolerance `{s26['modes']['lossless']['max_regression_pct']}%`)")
        lines.append("")
        for mode in ("lossless", "balanced"):
            render_cell(f"LFM2.5-2.6B `--mode {mode}`", s26["modes"][mode])

    return "\n".join(lines) + "\n"


def write_outputs(result: dict[str, Any], out_json: Path, out_md: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp_md = out_md.with_suffix(out_md.suffix + ".tmp")
    tmp_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_json.replace(out_json)
    tmp_md.write_text(render_md(result), encoding="utf-8")
    tmp_md.replace(out_md)


def parse_sections(raw: str) -> list[str]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --section")
    if "all" in parts:
        return list(SECTION_CHOICES)
    unknown = [p for p in parts if p not in SECTION_CHOICES]
    if unknown:
        raise ValueError(
            f"Unknown --section entries {unknown}; allowed: {', '.join((*SECTION_CHOICES, 'all'))}"
        )
    # Preserve canonical execution order, deduplicated.
    return [s for s in SECTION_CHOICES if s in parts]


def git_head() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    global _STOP_SIGNAL
    _STOP_SIGNAL = 0
    _CAMPAIGN_STATE["total_new_gpu_faults"] = 0
    _CAMPAIGN_STATE["interrupted"] = None
    _CAMPAIGN_STATE["journal_baseline_hits"] = None
    _CAMPAIGN_STATE["journal_baseline_count"] = 0

    parser = argparse.ArgumentParser(
        description="Wave-LFM1 (lfm3_tu.o) fresh-server ABBA bench & parity harness (Card 0).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--section",
        default="all",
        help=(
            "Section to run: {abba_lossless,abba_balanced,coherence,prof,sanity_26b,all} "
            "(comma-separated list also accepted)"
        ),
    )
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--model-24b", default=DEFAULT_MODEL_24B)
    parser.add_argument("--model-26b", default=DEFAULT_MODEL_26B)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--kv", default="f16", choices=("f16",))
    parser.add_argument("--gen", type=int, default=64)
    parser.add_argument("--prefill-tokens", type=int, default=2048)
    parser.add_argument("--out-json", default=str(REPO_ROOT / "data" / "lfm3-wave1-bench.json"))
    parser.add_argument("--out-md", default=str(REPO_ROOT / "data" / "lfm3-wave1-bench.md"))
    parser.add_argument("--log-dir", default="/tmp/lfm3-wave1-logs")
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument("--fault-poll-s", type=float, default=15.0)
    parser.add_argument("--max-regression-pct", type=float, default=5.0)
    parser.add_argument("--coherence-gen", type=int, default=96)
    parser.add_argument("--coherence-cases", default="prose,code")
    parser.add_argument("--coherence-prompt", default="")
    parser.add_argument("--prof-arms", default="1", help="Comma-separated flags to profile (default 1)")
    parser.add_argument("--prof-top-n", type=int, default=25)
    args = parser.parse_args(argv)

    try:
        sections = parse_sections(args.section)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    log_dir = Path(args.log_dir)
    prompt_cache: dict[str, list[int]] = {}

    result: dict[str, Any] = {
        "title": "Wave-LFM1 (lfm3_tu.o) Q8_0_P MoE benchmark",
        "status": "RUNNING",
        "pass": False,
        "TOTAL_NEW_GPU_FAULTS": 0,
        "fatal_error": None,
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "binary": args.binary,
            "card": args.card,
            "model_24b": args.model_24b,
            "model_26b": args.model_26b,
            "sections": sections,
            "arm_env": ARM_ENV,
            "flags": {
                "ctx": args.ctx,
                "kv": args.kv,
                "mode_kv_note": "Explicit --kv f16 on every run (full 16-bit KV, never compressed)",
                "prefill_tokens": args.prefill_tokens,
                "gen": args.gen,
            },
            "git_head": git_head(),
        },
        "sections": {},
    }

    exit_code = 0
    try:
        if not Path(args.binary).is_file():
            raise RuntimeError(f"Binary not found: {args.binary}")
        for mp in (args.model_24b, args.model_26b):
            if not Path(mp).is_file():
                raise RuntimeError(f"Model not found: {mp}")

        # Fail-closed single continuous baseline journal probe before touching GPU; never re-baselined mid-run.
        base_hits = get_campaign_journal_baseline()
        print(f"[preflight] campaign journal fault baseline count this boot: {len(base_hits)}", flush=True)

        for sec in sections:
            check_stop_signal()
            print(f"[section] starting {sec}", flush=True)
            if sec == "abba_lossless":
                cell = run_abba_cell(
                    section=sec,
                    label="abba_lossless",
                    binary=args.binary,
                    model=args.model_24b,
                    card=args.card,
                    ctx=args.ctx,
                    kv=args.kv,
                    mode="lossless",
                    prefill_tokens=args.prefill_tokens,
                    gen=args.gen,
                    timeout_s=args.timeout_s,
                    fault_poll_s=args.fault_poll_s,
                    log_dir=log_dir,
                    prompt_cache=prompt_cache,
                    has_moe=True,
                )
                result["sections"][sec] = cell
                if not cell["pass"]:
                    exit_code = 1
            elif sec == "abba_balanced":
                cell = run_abba_cell(
                    section=sec,
                    label="abba_balanced",
                    binary=args.binary,
                    model=args.model_24b,
                    card=args.card,
                    ctx=args.ctx,
                    kv=args.kv,
                    mode="balanced",
                    prefill_tokens=args.prefill_tokens,
                    gen=args.gen,
                    timeout_s=args.timeout_s,
                    fault_poll_s=args.fault_poll_s,
                    log_dir=log_dir,
                    prompt_cache=prompt_cache,
                    has_moe=True,
                )
                result["sections"][sec] = cell
                if not cell["pass"]:
                    exit_code = 1
            elif sec == "coherence":
                coh = run_coherence_section(args, log_dir)
                result["sections"][sec] = coh
                if not coh["pass"]:
                    exit_code = 1
            elif sec == "prof":
                pr = run_prof_section(args, log_dir, prompt_cache)
                result["sections"][sec] = pr
                if not pr["pass"]:
                    exit_code = 1
            elif sec == "sanity_26b":
                s26 = run_sanity_26b(args, log_dir, prompt_cache)
                result["sections"][sec] = s26
                if not s26["pass"]:
                    exit_code = 1
            print(f"[section] finished {sec}: pass={result['sections'][sec]['pass']}", flush=True)
            # Persist after each section so partial progress is never lost.
            result["TOTAL_NEW_GPU_FAULTS"] = _CAMPAIGN_STATE["total_new_gpu_faults"]
            result["status"] = "PARTIAL_RUNNING" if sec != sections[-1] else "COMPLETE"
            result["pass"] = exit_code == 0 and result["TOTAL_NEW_GPU_FAULTS"] == 0
            write_outputs(result, out_json, out_md)

        check_stop_signal()
        result["status"] = "PASS" if exit_code == 0 else "FAIL"
        result["pass"] = exit_code == 0 and result["TOTAL_NEW_GPU_FAULTS"] == 0
    except InterruptedSignal as exc:
        _CAMPAIGN_STATE["interrupted"] = exc.signum
        result["meta"]["interrupted"] = exc.signum
        result["status"] = "INTERRUPTED"
        result["pass"] = False
        exit_code = 128 + exc.signum
        cleanup_all_procs()
    except GpuFaultError as exc:
        result["fatal_error"] = f"GPU FAULT ABORT: {exc}"
        result["status"] = "ABORTED_GPU_FAULT"
        result["pass"] = False
        exit_code = 2
        cleanup_all_procs()
        print(f"FATAL: {result['fatal_error']}", flush=True)
    except Exception as exc:
        result["fatal_error"] = f"{type(exc).__name__}: {exc}"
        result["status"] = "ERROR"
        result["pass"] = False
        exit_code = 1
        cleanup_all_procs()
        print(f"ERROR: {result['fatal_error']}", flush=True)
    finally:
        cleanup_all_procs()
        result["TOTAL_NEW_GPU_FAULTS"] = _CAMPAIGN_STATE["total_new_gpu_faults"]
        result["meta"]["total_new_gpu_faults"] = result["TOTAL_NEW_GPU_FAULTS"]
        write_outputs(result, out_json, out_md)

    print(f"TOTAL_NEW_GPU_FAULTS={result['TOTAL_NEW_GPU_FAULTS']}", flush=True)
    print(f"STATUS={result['status']} PASS={result['pass']} OUT_JSON={out_json} OUT_MD={out_md}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
