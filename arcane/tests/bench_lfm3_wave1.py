#!/usr/bin/env python3
"""Wave-LFM1 (lfm3_tu.o) fresh-server ABBA speed/parity/coherence/prof harness on Card 0.

Sections (--section {abba_lossless,abba_balanced,coherence,lossless_chat,prof,sanity_26b,all} or comma list):
  abba_lossless  LFM2.5-24B-A2B-Q8_0, --ctx 8192 --kv f16 --mode lossless, P2048 + D64, 0->1->1->0 fresh processes.
                 Verifies banner (q8p_moe off/on, dpas=off ALWAYS in lossless, q8p_emb=off on both), exact TOKENS
                 SHA-256 equality (token_sha_equal, gen-token count validated; NOT floating-point 0-ULP), prefill/decode
                 tok/s means & ratios, NEW_FAULTS=0. flag=0 strict rollback oracle is labeled oracle_strict_xmx0 and
                 always pins B70_MOE_XMX=0 (so 1/0 speed ratio is NOT attributable to planar layout alone).
  abba_balanced  LFM2.5-24B-A2B-Q8_0, --ctx 8192 --kv f16 --mode balanced, P2048 + D64, 0->1->1->0 fresh processes.
                 Matched B70_MOE_XMX=1 on both arms; verifies shipped Balanced default by default
                 (q8p_moe off/on, dpas=off/off for --dpas 0, q8p_emb=off/off). --dpas 1 preserves historical DPAS-on arm.
  coherence      LFM2.5-24B-A2B-Q8_0, --mode balanced --kv f16 --gen 96, representative prose and code prompts via
                 --chat by default (--prompt with --no-chat); compares flag=0 vs flag=1 text coherence.
  lossless_chat  Chat-templated prose & code prompts in Lossless mode (--chat) comparing strict raw oracle
                 (flag=0, B70_MOE_XMX=0, dpas=0, emb=0) vs shipped planar (flag=1, dpas=0, emb=0) with exact token-ID
                 list + full SHA-256 + gen-count parity (exact_ids_match).
  prof           LFM2.5-24B-A2B-Q8_0, --mode balanced --kv f16, B70_PROF=1, P2048 + D64; parses top buckets and gates
                 prefill/decode/token counts, full 64-char hash and (when abba_balanced ran) control hash parity.
  sanity_26b     LFM2.5-2.6B-Q8_0, lossless & balanced, P2048 + D64, flag=0 vs flag=1 (0->1->1->0): verifies lossless
                 token SHA equality, banners, and no regression beyond --max-regression-pct drift tolerance.

CPU-only checks: --self-test (no GPU, no subprocesses, no journalctl).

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
import contextlib
from datetime import datetime, timezone
import difflib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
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
    "lossless_chat",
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
        "B70_LFM3_Q8P_MOE_DPAS": "0",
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


def make_env(
    flag: int,
    extra_env: dict[str, str] | None = None,
    *,
    dpas: int = 0,
) -> dict[str, str]:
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
    if extra_env:
        env.update(extra_env)
    # Hard pins regardless of inherited environment or extra overrides.
    env["B70_Q8_PLANAR"] = "1"
    env["B70_XMX_PREFILL"] = "1"
    env["B70_LFM3_Q8P_MOE"] = str(flag)
    env["B70_LFM3_Q8P_EMB"] = "0"
    env["B70_LFM3_Q8P_MOE_DPAS"] = "1" if (flag == 1 and int(dpas) == 1) else "0"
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


def _strip_generated_text(stdout: str) -> str:
    """Return stdout strictly before the first `TEXT ` line so generated text cannot forge metrics."""
    tm = re.search(r"(?:^|\n)TEXT ", stdout)
    return stdout[:tm.start()] if tm is not None else stdout


def parse_token_ids(stdout: str) -> list[int] | None:
    """Return exact generated token IDs from the last `TOKENS 1,2,3,...` line before `TEXT `."""
    header = _strip_generated_text(stdout)
    tok_matches = list(RE_TOKENS.finditer(header))
    if not tok_matches:
        return None
    return [int(x) for x in tok_matches[-1].group(1).split(",") if x != ""]


def _is_full_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def parse_engine_output(stdout: str, stderr: str) -> dict[str, Any]:
    header = _strip_generated_text(stdout)
    pref_matches = list(RE_PREFILL.finditer(header))
    dec_matches = list(RE_DECODE.finditer(header))
    vram_matches = [float(m.group(1)) for m in RE_VRAM.finditer(header + "\n" + stderr)]

    prefill = None
    if pref_matches:
        m = pref_matches[-1]
        prefill = {"n": int(m.group(1)), "ms": float(m.group(2)), "tok_s": float(m.group(3))}

    decode = None
    if dec_matches:
        m = dec_matches[-1]
        decode = {"n": int(m.group(1)), "ms": float(m.group(2)), "tok_s": float(m.group(3))}

    tokens = parse_token_ids(stdout)
    tokens_sha = sha256_tokens(tokens) if tokens is not None else None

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
    has_moe: bool = True,
    expected_kv: str = "f16",
    dpas: int = 0,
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
    banner_dpas = banner.get("dpas")
    q8p_moe = banner.get("q8p_moe")
    q8p_emb = banner.get("q8p_emb")
    if mode == "lossless" and banner_dpas != "off":
        errs.append(f"lossless requires dpas=off, got dpas={banner_dpas}")
    if has_moe:
        exp_moe = "off" if flag == 0 else "on"
        exp_dpas = "on" if (flag == 1 and mode != "lossless" and int(dpas) == 1) else "off"
        # B70_LFM3_Q8P_EMB is pinned to 0 on default runs for both flag=0 and flag=1.
        exp_emb = "off"
        if q8p_moe != exp_moe:
            errs.append(f"q8p_moe expected {exp_moe}, got {q8p_moe}")
        if banner_dpas != exp_dpas:
            errs.append(f"dpas expected {exp_dpas}, got {banner_dpas}")
        if q8p_emb != exp_emb:
            errs.append(f"q8p_emb expected {exp_emb}, got {q8p_emb}")
    else:
        # Dense 2.6B model has no MoE expert banks; MoE/DPAS/embedding banners must all be off.
        for name, got in (("q8p_moe", q8p_moe), ("dpas", banner_dpas), ("q8p_emb", q8p_emb)):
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
                st["present"] = True
                st["blocks"] += 1
                st["steps_total"] += steps
                st["tokens_total"] += toks
                if not timing_ok:
                    st["timing_valid"] = False
                    cur_steps = 0
                    continue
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
        us_lnch = float(row.group(7))
        gbps = float(row.group(8))
        b = agg[cur_tag]["buckets"].setdefault(
            label,
            {"ms_total": 0.0, "lnch_total": 0.0, "est_lnch_total": 0.0, "gbps_ms_weighted": 0.0},
        )
        ms_block = ms_s * cur_steps
        b["ms_total"] += ms_block
        b["lnch_total"] += lnch_s * cur_steps
        # Use engine-reported us/lnch (not rounded lnch/step) so rare buckets like lm_head match exactly.
        b["est_lnch_total"] += (ms_block * 1e3 / us_lnch) if us_lnch > 0.0 else (lnch_s * cur_steps)
        b["gbps_ms_weighted"] += gbps * ms_block

    for tag in tags:
        st = out[tag]
        steps_total = st["steps_total"]
        toks_total = st["tokens_total"]
        wall_sum = agg[tag]["wall_ms_sum"]
        if steps_total > 0 and st["timing_valid"]:
            st["wall_ms_per_step_avg"] = round(wall_sum / steps_total, 4)
            st["gpu_busy_ms_per_step_avg"] = round(agg[tag]["busy_ms_sum"] / steps_total, 4)
            st["gpu_span_ms_per_step_avg"] = round(agg[tag]["span_ms_sum"] / steps_total, 4)
        rows_out: list[dict[str, Any]] = []
        for label, b in agg[tag]["buckets"].items():
            ms_total = b["ms_total"]
            lnch_total = b["lnch_total"]
            est_lnch_total = b["est_lnch_total"]
            rows_out.append(
                {
                    "bucket": label,
                    "ms_per_step": round(ms_total / steps_total, 4) if steps_total else 0.0,
                    "ms_per_tok": round(ms_total / toks_total, 5) if toks_total else 0.0,
                    "pct_wall": round(100.0 * ms_total / wall_sum, 2) if wall_sum > 0 else 0.0,
                    "lnch_per_step": round(lnch_total / steps_total, 2) if steps_total else 0.0,
                    "us_per_lnch": round(1e3 * ms_total / est_lnch_total, 2) if est_lnch_total > 0 else 0.0,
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
    if any(not _is_full_sha256(h) for h in hashes):
        parity_errors.append("missing/non-64-char tokens_sha256 in at least one of the 4 runs")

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

    valid_hashes = [h for h in hashes if _is_full_sha256(h)]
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


def _abba_arm_label(mode: str, flag: int, dpas: int) -> str:
    if mode == "lossless":
        return "oracle_strict_xmx0" if flag == 0 else "planar_q8p_dpas0_xmx1"
    if flag == 0:
        return "raw_moe_xmx1_dpas0"
    return f"planar_q8p_xmx1_dpas{int(dpas)}"


LOSSLESS_ORACLE_ATTRIBUTION_NOTE = (
    "Lossless flag=0 is oracle_strict_xmx0 (B70_MOE_XMX=0, raw MoE, dpas=0, emb=0); flag=1 uses "
    "B70_MOE_XMX=1 planar weights. The Lossless 1/0 speed ratio mixes MoE XMX arithmetic (B70_MOE_XMX=0 vs 1) "
    "with planar weight layout and must NEVER be attributed to planar layout alone. The matched-XMX "
    "weight-layout comparison is abba_balanced (B70_MOE_XMX=1 vs 1 on both arms)."
)
BALANCED_ATTRIBUTION_NOTE = (
    "Both Balanced arms request B70_MOE_XMX=1; however, raw MoE (flag=0) can dispatch XMX matrix kernels "
    "while shipped planar Q8_0_P at --dpas 0 (flag=1, emb=0) forces exact non-DPAS arithmetic (--dpas 1 is "
    "the historical DPAS-on arm). Thus --dpas 0 measures the shipped Balanced implementation change "
    "(planar layout + DPAS-off kernel arithmetic vs raw B70_MOE_XMX=1), not pure weight-layout isolation."
)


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
    dpas: int = 0,
) -> dict[str, Any]:
    base_ids = tokenize_prompt_ids(binary, model, prompt_cache)
    prompt_ids = make_fixed_prompt(base_ids, prefill_tokens)
    eff_dpas = 0 if mode == "lossless" else int(dpas)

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
        extra_env: dict[str, str] = {}
        if mode == "lossless":
            # Strict raw rollback oracle on flag=0 always keeps XMX=0; DPAS is off on BOTH arms.
            extra_env = {
                "B70_MOE_XMX": "0" if flag == 0 else "1",
                "B70_LFM3_Q8P_MOE_DPAS": "0",
                "B70_LFM3_Q8P_EMB": "0",
            }
        env = make_env(flag, extra_env or None, dpas=eff_dpas)
        if mode == "lossless":
            env["B70_LFM3_Q8P_MOE_DPAS"] = "0"
        rec = run_fresh_process(
            cmd=cmd,
            env=env,
            tag=tag,
            log_dir=log_dir / section,
            timeout_s=timeout_s,
            fault_poll_s=fault_poll_s,
        )
        rec["flag"] = flag
        rec["kv"] = kv
        rec["gen_target"] = gen
        rec["arm_position"] = idx
        rec["dpas_requested"] = int(dpas)
        rec["arm_label"] = _abba_arm_label(mode, flag, eff_dpas)
        if mode == "lossless" and flag == 0:
            rec["oracle_strict_xmx0"] = True
        rec["banner_errors"] = check_banner_expectation(
            rec["banner"], flag, mode, has_moe=has_moe, expected_kv=kv, dpas=eff_dpas
        )
        print(
            f"  [{label}] arm_pos={idx} flag={flag} ({rec['arm_label']}) "
            f"prefill={rec['prefill']} decode={rec['decode']} "
            f"banner={rec['banner']['q8p_moe']}/{rec['banner']['dpas']}/{rec['banner']['q8p_emb']} "
            f"sha={(rec['tokens_sha256'] or '')[:16]} banner_errs={rec['banner_errors']}",
            flush=True,
        )
        runs.append(rec)

    summary = summarize_abba(runs, gen_tokens=gen)
    summary["dpas_requested"] = int(dpas)
    summary["flag0_arm_label"] = _abba_arm_label(mode, 0, eff_dpas)
    summary["flag1_arm_label"] = _abba_arm_label(mode, 1, eff_dpas)
    summary["attribution_note"] = (
        LOSSLESS_ORACLE_ATTRIBUTION_NOTE if mode == "lossless" else BALANCED_ATTRIBUTION_NOTE
    )
    if mode == "lossless":
        summary["oracle_label"] = "oracle_strict_xmx0"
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
        "dpas_requested": int(dpas),
        "dpas_effective": eff_dpas,
        "oracle_label": "oracle_strict_xmx0" if mode == "lossless" else None,
        "attribution_note": summary["attribution_note"],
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
    use_chat = bool(getattr(args, "use_chat", True))
    dpas = int(getattr(args, "dpas", 0))
    prompt_flag = "--chat" if use_chat else "--prompt"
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
                prompt_flag,
                prompt,
                "--gen",
                str(args.coherence_gen),
            ]
            rec = run_fresh_process(
                cmd=cmd,
                env=make_env(flag, dpas=dpas),
                tag=tag,
                log_dir=log_dir / "coherence",
                timeout_s=args.timeout_s,
                fault_poll_s=args.fault_poll_s,
            )
            rec["flag"] = flag
            rec["kv"] = args.kv
            rec["dpas_requested"] = dpas
            rec["prompt_flag"] = prompt_flag
            rec["banner_errors"] = check_banner_expectation(
                rec["banner"], flag, "balanced", has_moe=True, expected_kv=args.kv, dpas=dpas
            )
            rec["coherence_check"] = check_coherence_text(rec.get("text"))
            runs[f"flag{flag}"] = rec
            if rec["returncode"] != 0 or rec["timed_out"]:
                errors.append(f"{tag} rc={rec['returncode']} timed_out={rec['timed_out']}")
            for be in rec["banner_errors"]:
                errors.append(f"{tag}: {be}")
            if rec.get("prefill") is None or rec.get("decode") is None:
                errors.append(f"{tag} missing PREFILL or DECODE line")
            if rec.get("tokens_count") != args.coherence_gen:
                errors.append(f"{tag} tokens_count={rec.get('tokens_count')} != coherence_gen={args.coherence_gen}")
            if not rec["coherence_check"]["pass"]:
                errors.append(f"{tag} degenerate text: {rec['coherence_check']['reason']}")

        t0_txt = runs["flag0"].get("text") or ""
        t1_txt = runs["flag1"].get("text") or ""
        sim = difflib.SequenceMatcher(None, t0_txt, t1_txt, autojunk=False).ratio() if (t0_txt or t1_txt) else 0.0
        s0_sha = runs["flag0"].get("tokens_sha256")
        s1_sha = runs["flag1"].get("tokens_sha256")
        same_sha = _is_full_sha256(s0_sha) and s0_sha == s1_sha
        cases_out.append(
            {
                "case": name,
                "prompt": prompt,
                "prompt_flag": prompt_flag,
                "use_chat": use_chat,
                "gen": args.coherence_gen,
                "mode": "balanced",
                "kv": args.kv,
                "dpas_requested": dpas,
                "flag0": runs["flag0"],
                "flag1": runs["flag1"],
                "text_similarity_ratio": round(sim, 4),
                "tokens_exact_match": same_sha,
                "tokens_sha256_flag0": s0_sha,
                "tokens_sha256_flag1": s1_sha,
            }
        )
        print(
            f"  [coherence:{name}] flag0_ok={runs['flag0']['coherence_check']['pass']} "
            f"flag1_ok={runs['flag1']['coherence_check']['pass']} sim={sim:.3f} exact={same_sha}",
            flush=True,
        )
    return {
        "use_chat": use_chat,
        "prompt_flag": prompt_flag,
        "dpas_requested": dpas,
        "cases": cases_out,
        "errors": errors,
        "pass": not errors,
    }


def check_exact_ids_parity(
    oracle: dict[str, Any], candidate: dict[str, Any], gen: int
) -> dict[str, Any]:
    """Strict generated-ID parity: identical ID lists, identical full 64-char SHA, matching gen counts."""
    t0 = oracle.get("tokens")
    t1 = candidate.get("tokens")
    s0 = oracle.get("tokens_sha256")
    s1 = candidate.get("tokens_sha256")
    ids0_valid = (
        isinstance(t0, list)
        and len(t0) == gen
        and all(isinstance(t, int) and not isinstance(t, bool) for t in t0)
    )
    ids1_valid = (
        isinstance(t1, list)
        and len(t1) == gen
        and all(isinstance(t, int) and not isinstance(t, bool) for t in t1)
    )
    ids_equal = ids0_valid and ids1_valid and t0 == t1
    sha_valid = _is_full_sha256(s0) and _is_full_sha256(s1)
    sha_equal = sha_valid and s0 == s1
    tc0 = oracle.get("tokens_count")
    tc1 = candidate.get("tokens_count")
    dec0 = oracle.get("decode") if isinstance(oracle.get("decode"), dict) else {}
    dec1 = candidate.get("decode") if isinstance(candidate.get("decode"), dict) else {}
    counts_match = (
        tc0 == gen and tc1 == gen and dec0.get("n") == gen and dec1.get("n") == gen
    )
    exact = bool(ids_equal and sha_equal and counts_match)
    errors: list[str] = []
    if not ids_equal:
        errors.append(
            f"exact token ID lists differ or invalid (oracle len={len(t0) if isinstance(t0, list) else None}, "
            f"candidate len={len(t1) if isinstance(t1, list) else None}, expected gen={gen})"
        )
    if not sha_equal:
        errors.append(f"tokens_sha256 mismatch or not 64-char hex (oracle={s0}, candidate={s1})")
    if not counts_match:
        errors.append(
            f"token/decode counts != gen={gen} (tokens_count={tc0}/{tc1}, decode_n={dec0.get('n')}/{dec1.get('n')})"
        )
    return {
        "exact_ids_match": exact,
        "ids_equal": ids_equal,
        "sha_equal": sha_equal,
        "counts_match": counts_match,
        "oracle_tokens_sha256": s0,
        "candidate_tokens_sha256": s1,
        "errors": errors,
    }


def run_lossless_chat_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    """Lossless-mode chat-templated prose/code exact token-ID parity vs oracle_strict_xmx0."""
    raw_cases = getattr(args, "coherence_cases", "prose,code") or "prose,code"
    case_names = [c.strip() for c in raw_cases.split(",") if c.strip()] or ["prose", "code"]
    for name in case_names:
        if name not in COHERENCE_CASES:
            raise ValueError(f"Unknown lossless_chat case {name!r}; choose from {sorted(COHERENCE_CASES)}")
    raw_lc_gen = getattr(args, "lossless_chat_gen", None)
    gen = int(64 if raw_lc_gen is None else raw_lc_gen)
    if gen <= 0:
        raise ValueError(f"--lossless-chat-gen must be > 0, got {gen}")
    kv = args.kv
    cases_out: list[dict[str, Any]] = []
    errors: list[str] = []
    for name in case_names:
        prompt = COHERENCE_CASES[name]
        recs: dict[int, dict[str, Any]] = {}
        for flag in (0, 1):
            tag = f"lossless_chat_{name}_flag{flag}"
            cmd = [
                args.binary,
                "--model",
                args.model_24b,
                "--card",
                str(args.card),
                "--ctx",
                str(args.ctx),
                "--kv",
                kv,
                "--mode",
                "lossless",
                "--chat",
                prompt,
                "--gen",
                str(gen),
            ]
            # flag=0: strict oracle_strict_xmx0; flag=1: shipped planar (dpas=0, emb=0). Both Lossless DPAS=0.
            extra_env = {
                "B70_MOE_XMX": "0" if flag == 0 else "1",
                "B70_LFM3_Q8P_MOE_DPAS": "0",
                "B70_LFM3_Q8P_EMB": "0",
            }
            env = make_env(flag, extra_env, dpas=0)
            env["B70_LFM3_Q8P_MOE_DPAS"] = "0"
            rec = run_fresh_process(
                cmd=cmd,
                env=env,
                tag=tag,
                log_dir=log_dir / "lossless_chat",
                timeout_s=args.timeout_s,
                fault_poll_s=args.fault_poll_s,
            )
            rec["flag"] = flag
            rec["kv"] = kv
            rec["mode"] = "lossless"
            rec["use_chat"] = True
            rec["prompt_flag"] = "--chat"
            rec["dpas_requested"] = 0
            rec["gen_target"] = gen
            rec["arm_label"] = _abba_arm_label("lossless", flag, 0)
            if flag == 0:
                rec["oracle_strict_xmx0"] = True
            rec["banner_errors"] = check_banner_expectation(
                rec["banner"], flag, "lossless", has_moe=True, expected_kv=kv, dpas=0
            )
            if rec["returncode"] != 0 or rec["timed_out"]:
                errors.append(f"{tag} rc={rec['returncode']} timed_out={rec['timed_out']}")
            if rec.get("NEW_FAULTS", 0) != 0:
                errors.append(f"{tag} NEW_FAULTS={rec.get('NEW_FAULTS')}")
            for be in rec["banner_errors"]:
                errors.append(f"{tag}: {be}")
            if rec.get("prefill") is None or rec.get("decode") is None:
                errors.append(f"{tag} missing PREFILL or DECODE line")
            recs[flag] = rec

        parity = check_exact_ids_parity(recs[0], recs[1], gen)
        case_errors = list(parity["errors"])
        for flag in (0, 1):
            r = recs[flag]
            if r["returncode"] != 0 or r["timed_out"]:
                case_errors.append(f"{r['tag']} rc={r['returncode']} timed_out={r['timed_out']}")
            for be in r["banner_errors"]:
                case_errors.append(f"{r['tag']}: {be}")
            if r.get("prefill") is None or r.get("decode") is None:
                case_errors.append(f"{r['tag']} missing PREFILL or DECODE line")
        case_pass = bool(parity["exact_ids_match"] and not case_errors)
        errors.extend(f"case {name}: {e}" for e in case_errors)
        cases_out.append(
            {
                "case": name,
                "prompt": prompt,
                "prompt_flag": "--chat",
                "use_chat": True,
                "mode": "lossless",
                "kv": kv,
                "gen": gen,
                "oracle_label": "oracle_strict_xmx0",
                "runs": [recs[0], recs[1]],
                "flag0": recs[0],
                "flag1": recs[1],
                "exact_ids_match": parity["exact_ids_match"],
                "parity": parity,
                "errors": case_errors,
                "pass": case_pass,
            }
        )
        print(
            f"  [lossless_chat:{name}] exact_ids_match={parity['exact_ids_match']} pass={case_pass}",
            flush=True,
        )
    return {
        "mode": "lossless",
        "use_chat": True,
        "gen": gen,
        "oracle_label": "oracle_strict_xmx0",
        "attribution_note": LOSSLESS_ORACLE_ATTRIBUTION_NOTE,
        "cases": cases_out,
        "errors": errors,
        "pass": not errors,
    }


def _control_shas_for_flag(ctrl: Any) -> list[str]:
    """Extract candidate control SHA strings from a run dict, summary dict, or list of runs."""
    if isinstance(ctrl, list):
        out: list[str] = []
        for item in ctrl:
            out.extend(_control_shas_for_flag(item))
        return sorted(set(out))
    if isinstance(ctrl, dict):
        val = ctrl.get("tokens_sha256")
        if isinstance(val, str) and val:
            return [val]
        if isinstance(val, list):
            return sorted({v for v in val if isinstance(v, str) and v})
        if isinstance(ctrl.get("runs"), list):
            return _control_shas_for_flag(ctrl["runs"])
    return []


def build_prof_control_by_flag(cell: dict[str, Any] | None) -> dict[int, dict[str, Any]] | None:
    """Build {flag: control dict} from abba_balanced runs (None if abba_balanced did not run)."""
    if not cell:
        return None
    by_flag: dict[int, dict[str, Any]] = {}
    for r in cell.get("runs", []):
        flag = r.get("flag")
        if flag not in (0, 1):
            continue
        entry = by_flag.setdefault(
            flag,
            {
                "tokens_sha256": None,
                "_shas": [],
                "n_control_runs": 0,
                "n_missing_sha": 0,
                "prefill_ns": [],
                "decode_ns": [],
                "tokens_counts": [],
            },
        )
        entry["n_control_runs"] += 1
        sha = r.get("tokens_sha256")
        if _is_full_sha256(sha):
            entry["_shas"].append(sha.lower())
        else:
            entry["n_missing_sha"] += 1
        p = r.get("prefill") if isinstance(r.get("prefill"), dict) else {}
        d = r.get("decode") if isinstance(r.get("decode"), dict) else {}
        entry["prefill_ns"].append(p.get("n"))
        entry["decode_ns"].append(d.get("n"))
        entry["tokens_counts"].append(r.get("tokens_count"))
    for flag, entry in by_flag.items():
        shas = sorted(set(entry.pop("_shas")))
        entry["unique_shas"] = shas
        entry["all_tokens_sha256_equal"] = shas
        entry["tokens_sha256"] = (
            shas[0] if (entry["n_missing_sha"] == 0 and len(shas) == 1) else None
        )
    return by_flag


def check_prof_run_parity(
    rec: dict[str, Any],
    flag: int,
    prefill_tokens: int,
    gen: int,
    control_by_flag: dict[int, dict[str, Any]] | None,
) -> dict[str, Any]:
    p = rec.get("prefill") if isinstance(rec.get("prefill"), dict) else {}
    d = rec.get("decode") if isinstance(rec.get("decode"), dict) else {}
    pref_n = p.get("n")
    dec_n = d.get("n")
    tc = rec.get("tokens_count")
    toks = rec.get("tokens")
    sha = rec.get("tokens_sha256")
    p_ok = pref_n == prefill_tokens
    d_ok = dec_n == gen
    tc_ok = tc == gen
    tok_len_ok = isinstance(toks, list) and len(toks) == tc
    sha_ok = _is_full_sha256(sha)

    ctrl_expected = control_by_flag is not None
    ctrl_shas: list[str] = []
    control_sha: str | None = None
    sha_matches: bool | None = None
    errs: list[str] = []
    if not p_ok:
        errs.append(f"PREFILL n={pref_n} != prefill_tokens={prefill_tokens}")
    if not d_ok:
        errs.append(f"DECODE n={dec_n} != gen={gen}")
    if not tc_ok:
        errs.append(f"tokens_count={tc} != gen={gen}")
    if not tok_len_ok:
        got_len = len(toks) if isinstance(toks, list) else None
        errs.append(f"len(TOKENS)={got_len} != tokens_count={tc}")
    if not sha_ok:
        errs.append(f"tokens_sha256 missing or not 64-char hex: {sha}")

    if ctrl_expected:
        ctrl = control_by_flag.get(flag)
        ctrl_errs: list[str] = []
        if not isinstance(ctrl, dict):
            ctrl_errs.append(f"missing unprofiled abba_balanced control entry for flag={flag}")
        else:
            if "n_missing_sha" in ctrl:
                if int(ctrl.get("n_missing_sha") or 0) > 0:
                    ctrl_errs.append(
                        f"abba_balanced control for flag={flag} has {ctrl['n_missing_sha']} missing/invalid SHA(s) "
                        f"out of {ctrl.get('n_control_runs', '?')} runs"
                    )
                if int(ctrl.get("n_control_runs") or 0) <= 0:
                    ctrl_errs.append(f"abba_balanced control for flag={flag} has 0 runs")
            if "unique_shas" in ctrl:
                ctrl_shas = list(ctrl.get("unique_shas") or [])
                if len(ctrl_shas) > 1:
                    ctrl_errs.append(
                        f"conflicting abba_balanced control SHAs for flag={flag}: {ctrl_shas}"
                    )
            else:
                ctrl_shas = _control_shas_for_flag(ctrl)
                if len(ctrl_shas) > 1:
                    ctrl_errs.append(
                        f"conflicting abba_balanced control SHAs for flag={flag}: {ctrl_shas}"
                    )
            if "prefill_ns" in ctrl and any(n != prefill_tokens for n in ctrl["prefill_ns"]):
                ctrl_errs.append(
                    f"abba_balanced control PREFILL n={ctrl['prefill_ns']} != prefill_tokens={prefill_tokens}"
                )
            if "decode_ns" in ctrl and any(n != gen for n in ctrl["decode_ns"]):
                ctrl_errs.append(
                    f"abba_balanced control DECODE n={ctrl['decode_ns']} != gen={gen}"
                )
            if "tokens_counts" in ctrl and any(n != gen for n in ctrl["tokens_counts"]):
                ctrl_errs.append(
                    f"abba_balanced control tokens_count={ctrl['tokens_counts']} != gen={gen}"
                )
            if not ctrl_errs and len(ctrl_shas) == 1 and _is_full_sha256(ctrl_shas[0]):
                control_sha = ctrl_shas[0].lower()
            elif not ctrl_errs and len(ctrl_shas) == 0:
                ctrl_errs.append(
                    f"missing unprofiled abba_balanced control SHA for flag={flag} (control={ctrl_shas})"
                )
            elif not ctrl_errs:
                ctrl_errs.append(
                    f"invalid unprofiled abba_balanced control SHA for flag={flag} (control={ctrl_shas})"
                )
        sha_matches = bool(
            not ctrl_errs and control_sha is not None and isinstance(sha, str) and sha.lower() == control_sha
        )
        errs.extend(ctrl_errs)
        if not ctrl_errs and not sha_matches:
            errs.append(f"profile tokens_sha256 {sha} != control {control_sha}")

    return {
        "pass": not errs,
        "prefill_n": pref_n,
        "prefill_target": prefill_tokens,
        "prefill_match": p_ok,
        "decode_n": dec_n,
        "gen_target": gen,
        "decode_match": d_ok,
        "tokens_count": tc,
        "tokens_count_match": tc_ok,
        "tokens_len_match": tok_len_ok,
        "tokens_sha256": sha,
        "tokens_sha256_valid": sha_ok,
        "control_checked": ctrl_expected,
        "control_tokens_sha256": control_sha,
        "tokens_sha_matches_control": sha_matches,
        "errors": errs,
    }


def run_prof_section(
    args: argparse.Namespace,
    log_dir: Path,
    prompt_cache: dict[str, list[int]],
    control_by_flag: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    arms = [int(a.strip()) for a in args.prof_arms.split(",") if a.strip()]
    if not arms:
        raise ValueError("--prof-arms must be non-empty")
    for a in arms:
        if a not in (0, 1):
            raise ValueError(f"Invalid --prof-arms entry {a}; expected 0 or 1")
    dpas = int(getattr(args, "dpas", 0))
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
            env=make_env(flag, {"B70_PROF": "1"}, dpas=dpas),
            tag=tag,
            log_dir=log_dir / "prof",
            timeout_s=args.timeout_s,
            fault_poll_s=args.fault_poll_s,
        )
        rec["flag"] = flag
        rec["kv"] = args.kv
        rec["dpas_requested"] = dpas
        rec["arm_label"] = _abba_arm_label("balanced", flag, dpas)
        combined_log = Path(rec["stdout_log"]).read_text(encoding="utf-8", errors="replace") + "\n" + Path(
            rec["stderr_log"]
        ).read_text(encoding="utf-8", errors="replace")
        rec["prof"] = parse_prof_buckets(combined_log, top_n=args.prof_top_n)
        rec["banner_errors"] = check_banner_expectation(
            rec["banner"], flag, "balanced", has_moe=True, expected_kv=args.kv, dpas=dpas
        )
        parity = check_prof_run_parity(rec, flag, args.prefill_tokens, args.gen, control_by_flag)
        rec["parity_vs_control"] = parity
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
        for pe in parity["errors"]:
            errors.append(f"{tag} parity_vs_control: {pe}")
        runs.append(rec)
    return {
        "runs": runs,
        "top_n": args.prof_top_n,
        "dpas_requested": dpas,
        "control_by_flag_supplied": control_by_flag is not None,
        "attribution_note": (
            "B70_PROF=1 Amdahl attention bounds are computed from instrumented time and differ from "
            "uninstrumented decode wall time; use uninstrumented ABBA wall time for end-to-end A/B decisions."
        ),
        "errors": errors,
        "pass": not errors,
    }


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
            dpas=int(getattr(args, "dpas", 0)),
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


def display_path(p: Any) -> str:
    if p is None:
        return "-"
    s = str(p)
    home = str(Path.home()).rstrip("/")
    if home and (s == home or s.startswith(home + "/")):
        return "$HOME" + s[len(home):]
    m = re.match(r"^/home/[^/]+(/.*)?$", s)
    if m:
        return "$HOME" + (m.group(1) or "")
    return s


def render_md(result: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = result["meta"]
    dpas_req = meta.get("dpas_requested", result.get("dpas_requested", 0))
    model_sha = result.get("model_24b_sha256", meta.get("model_24b_sha256"))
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
    lines.append(
        f"- Binary: `{display_path(meta['binary'])}` · Card: `{meta['card']}` · "
        f"Git: `{meta.get('git_head', 'unknown')}`"
    )
    lines.append(f"- 24B model: `{display_path(meta['model_24b'])}`")
    lines.append(
        f"- 24B model SHA-256 (`model_24b_sha256`): `{model_sha if model_sha else 'None'}` "
        + (
            "(supplied via `--model-sha256`; not re-hashed by harness)"
            if model_sha
            else "(not auto-computed on 24 GiB artifact; pass `--model-sha256` with externally verified digest)"
        )
    )
    lines.append(f"- 2.6B model: `{display_path(meta['model_26b'])}`")
    lines.append(
        f"- `dpas_requested`: `{dpas_req}` (Lossless always forces `B70_LFM3_Q8P_MOE_DPAS=0` / `dpas=off`)"
    )
    lines.append(f"- Sections run: `{', '.join(meta['sections'])}`")
    secs = result.get("sections", {})
    if "abba_balanced" in secs:
        bsum = secs["abba_balanced"].get("summary") or {}
        bp = bsum.get("prefill_tps_ratio_1_over_0")
        bd = bsum.get("decode_tps_ratio_1_over_0")
        if isinstance(bp, (int, float)) and 0.0 < bp < 1.0:
            dec_note = (
                f", decode `{fmt(bd, 4)}x` ({(bd - 1.0) * 100.0:+.2f}%)"
                if isinstance(bd, (int, float))
                else ""
            )
            lines.append(
                f"- **Performance note (`abba_balanced`):** candidate prefill is **`{fmt(bp, 4)}x` "
                f"(`{1.0 / bp:.2f}x` slower)** than raw `B70_MOE_XMX=1`{dec_note}."
            )
    lines.append("")

    def render_cell(title: str, cell: dict[str, Any]) -> None:
        s = cell["summary"]
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            f"- Mode `{cell['mode']}`, KV `{cell['kv']}`, ctx `{cell['ctx']}`, "
            f"prompt `{cell['prefill_tokens_target']}` tok, gen `{cell['gen_target']}` · "
            f"ABBA order `{cell['abba_order']}` · pass=`{cell['pass']}`"
        )
        lines.append(
            f"- `dpas_requested`: `{cell.get('dpas_requested', s.get('dpas_requested', dpas_req))}` · "
            f"arm labels: flag0=`{s.get('flag0_arm_label', _abba_arm_label(cell['mode'], 0, 0))}`, "
            f"flag1=`{s.get('flag1_arm_label', '')}`"
        )
        if cell.get("attribution_note") or s.get("attribution_note"):
            lines.append(f"- Attribution note: {cell.get('attribution_note') or s.get('attribution_note')}")
        full_hashes = s.get("all_tokens_sha256_equal") or []
        lines.append(
            f"- `TOKENS` token_sha_equal (token-ID SHA-256 equality, not floating-point 0-ULP): "
            f"**`{s['token_sha_equal']}`** · full `tokens_sha256`: "
            + (", ".join(f"`{h}`" for h in full_hashes) if full_hashes else "`None`")
        )
        lines.append("")
        lines.append("| Flag | Arm label | Fresh procs | Prefill tok/s (mean) | Decode tok/s (mean) | Prefill samples | Decode samples |")
        lines.append("|---|---|---:|---:|---:|---|---|")
        lines.append(
            f"| 0 (baseline) | `{s.get('flag0_arm_label', '')}` | {s['flag0']['n_runs']} | "
            f"{fmt(s['flag0']['prefill_tps_mean'])} | "
            f"{fmt(s['flag0']['decode_tps_mean'])} | {s['flag0']['prefill_tps_list']} | {s['flag0']['decode_tps_list']} |"
        )
        lines.append(
            f"| 1 (candidate) | `{s.get('flag1_arm_label', '')}` | {s['flag1']['n_runs']} | "
            f"{fmt(s['flag1']['prefill_tps_mean'])} | "
            f"{fmt(s['flag1']['decode_tps_mean'])} | {s['flag1']['prefill_tps_list']} | {s['flag1']['decode_tps_list']} |"
        )
        p_rat = s["prefill_tps_ratio_1_over_0"]
        d_rat = s["decode_tps_ratio_1_over_0"]
        p_note = f" ({1.0 / p_rat:.2f}x slower)" if (isinstance(p_rat, (int, float)) and 0.0 < p_rat < 0.99) else ""
        d_note = f" ({1.0 / d_rat:.2f}x slower)" if (isinstance(d_rat, (int, float)) and 0.0 < d_rat < 0.99) else ""
        lines.append(
            f"| **Ratio (1 / 0)** | - | - | **{fmt(p_rat, 4)}x**{p_note} | "
            f"**{fmt(d_rat, 4)}x**{d_note} | - | - |"
        )
        lines.append("")
        lines.append(
            "| Pos | Flag | `B70_MOE_XMX` | `q8p_moe` | `dpas` | `q8p_emb` | VRAM GiB | P tok | D tok | tokens_count | "
            "`tokens_sha256` (full 64-char) | NEW_FAULTS | Banner / RC |"
        )
        lines.append("|---:|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---|")
        for r in cell["runs"]:
            b = r["banner"]
            ok = r["returncode"] == 0 and not r["banner_errors"] and r["NEW_FAULTS"] == 0
            pn = r["prefill"]["n"] if r.get("prefill") else None
            dn = r["decode"]["n"] if r.get("decode") else None
            lines.append(
                f"| {r['arm_position']} | {r['flag']} | {r.get('B70_MOE_XMX', '-')} | "
                f"{b.get('q8p_moe')} | {b.get('dpas')} | {b.get('q8p_emb')} | "
                f"{fmt(r.get('vram_gib'))} | {pn} | {dn} | {r.get('tokens_count')} | "
                f"`{r.get('tokens_sha256') or 'None'}` | {r['NEW_FAULTS']} | "
                f"{'OK' if ok else 'FAIL: ' + '; '.join(r['banner_errors'])} |"
            )
        if cell.get("gate_errors"):
            lines.append("")
            lines.append("Gate errors: `" + "`; `".join(cell["gate_errors"]) + "`")
        if cell.get("regression_errors"):
            lines.append(f"- Regression check errors: `{'; '.join(cell['regression_errors'])}`")
        lines.append("")

    if "abba_lossless" in secs:
        c = secs["abba_lossless"]
        lines.append("## 1. `abba_lossless` — Token SHA-256 Parity ABBA (strict `oracle_strict_xmx0`)")
        lines.append("")
        lines.append(
            "Strict oracle `oracle_strict_xmx0` (`B70_MOE_XMX=0` vs `1` on flag 0 vs 1) is kept unmodified; "
            "see `abba_balanced` below for the matched-XMX (`B70_MOE_XMX=1` vs `1`) layout comparison."
        )
        lines.append("")
        render_cell("LFM2.5-24B-A2B `--mode lossless --kv f16`", c)

    if "abba_balanced" in secs:
        c = secs["abba_balanced"]
        bal_dpas = c.get("dpas_requested", dpas_req)
        bal_title = (
            "Shipped Balanced Q8_0_P Planar (`dpas=0`) Speed ABBA"
            if int(bal_dpas) == 0
            else "Historical Balanced Q8_0_P Planar (`dpas=1`) Speed ABBA"
        )
        lines.append(f"## 2. `abba_balanced` — {bal_title} (`B70_MOE_XMX=1` requested)")
        lines.append("")
        render_cell("LFM2.5-24B-A2B `--mode balanced --kv f16` (`B70_MOE_XMX=1` requested)", c)

    if "coherence" in secs:
        coh = secs["coherence"]
        prompt_flag = coh.get("prompt_flag", "--chat" if coh.get("use_chat", True) else "--prompt")
        lines.append(f"## 3. `coherence` — Balanced Mode Prose & Code (`{prompt_flag}`, `dpas_requested={coh.get('dpas_requested', dpas_req)}`)")
        lines.append("")
        lines.append(f"Section pass: **`{coh['pass']}`**")
        lines.append(
            "- Caveat: Heuristic coherence checks non-degenerate matching output and does not verify "
            "final task completion when short `--gen` budgets truncate during reasoning preamble."
        )
        if coh.get("reasoning_preamble_caveat"):
            lines.append(f"- Preamble note: {coh['reasoning_preamble_caveat']}")
        if coh.get("errors"):
            lines.append(f"- Errors: `{'; '.join(coh['errors'])}`")
        lines.append("")
        for case in coh["cases"]:
            lines.append(
                f"### Case `{case['case']}` (`--mode {case['mode']} --kv {case['kv']}`, `{case.get('prompt_flag', prompt_flag)}`)"
            )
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
                lines.append(
                    f"- tokens_count=`{r.get('tokens_count')}` · `tokens_sha256`: `{r.get('tokens_sha256') or 'None'}`"
                )
                lines.append("")
                lines.append("```text")
                lines.append(r.get("text") or "<no TEXT output>")
                lines.append("```")
            lines.append("")

    if "lossless_chat" in secs:
        lc = secs["lossless_chat"]
        lines.append("## 4. `lossless_chat` — Lossless Chat-Templated Exact Token-ID Parity (`--chat`)")
        lines.append("")
        lines.append(f"Section pass: **`{lc['pass']}`** · mode=`{lc.get('mode', 'lossless')}` · gen=`{lc.get('gen')}`")
        lines.append("")
        lines.append(f"- Attribution: {lc.get('attribution_note', LOSSLESS_ORACLE_ATTRIBUTION_NOTE)}")
        lines.append(
            "- Caveat: Exact generated token-ID parity checks identical token streams and does not verify "
            "final task completion when short `--gen` budgets truncate during reasoning preamble."
        )
        if lc.get("reasoning_preamble_caveat"):
            lines.append(f"- Preamble note: {lc['reasoning_preamble_caveat']}")
        if lc.get("errors"):
            lines.append(f"- Errors: `{'; '.join(lc['errors'])}`")
        for case in lc["cases"]:
            lines.append("")
            lines.append(
                f"### Case `{case['case']}` — `exact_ids_match` = **`{case['exact_ids_match']}`** · pass=`{case['pass']}`"
            )
            lines.append("")
            for r in case.get("runs") or [case["flag0"], case["flag1"]]:
                pn = r["prefill"]["n"] if r.get("prefill") else None
                dn = r["decode"]["n"] if r.get("decode") else None
                lines.append(
                    f"- `flag={r['flag']}` (`{r.get('arm_label', '')}`): tokens_count=`{r.get('tokens_count')}`, "
                    f"prefill_n=`{pn}`, decode_n=`{dn}`, `tokens_sha256`=`{r.get('tokens_sha256') or 'None'}`"
                )
            if case.get("errors"):
                lines.append(f"  - Parity errors: `{'; '.join(case['errors'])}`")
        lines.append("")

    if "prof" in secs:
        pr = secs["prof"]
        lines.append("## 5. `prof` — `B70_PROF=1` Top `lfm3_prefill` / `lfm3_decode` Buckets")
        lines.append("")
        lines.append(f"Section pass: **`{pr['pass']}`** (top N = `{pr['top_n']}`, `dpas_requested`=`{pr.get('dpas_requested', dpas_req)}`)")
        lines.append("")
        lines.append(
            "> Note: `B70_PROF=1` Amdahl attention bounds are computed from instrumented time and differ from "
            "uninstrumented decode wall time. Use uninstrumented ABBA wall-time A/B results for end-to-end claims."
        )
        lines.append("")
        if pr.get("errors"):
            lines.append(f"- Errors: `{'; '.join(pr['errors'])}`")
        for r in pr["runs"]:
            pv = r.get("parity_vs_control") or {}
            lines.append("")
            lines.append(
                f"### `flag={r['flag']}` (`--mode balanced --kv {r.get('kv', 'f16')}`, NEW_FAULTS={r['NEW_FAULTS']}, "
                f"banner `q8p_moe={r['banner'].get('q8p_moe')} dpas={r['banner'].get('dpas')} q8p_emb={r['banner'].get('q8p_emb')}`)"
            )
            lines.append("")
            lines.append(
                f"- `parity_vs_control`: **`{pv.get('pass')}`** — P n=`{pv.get('prefill_n')}`/"
                f"`{pv.get('prefill_target')}`, D n=`{pv.get('decode_n')}`/`{pv.get('gen_target')}`, "
                f"tokens_count=`{pv.get('tokens_count')}`/`{pv.get('gen_target')}`, "
                f"control checked=`{pv.get('control_checked')}`"
            )
            lines.append(f"  - Profile `tokens_sha256`: `{pv.get('tokens_sha256') or r.get('tokens_sha256') or 'None'}`")
            lines.append(f"  - Control `tokens_sha256`: `{pv.get('control_tokens_sha256') or 'None'}`")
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
        lines.append("## 6. `sanity_26b` — `LFM2.5-2.6B-Q8_0` Lossless & Balanced")
        lines.append("")
        lines.append(f"Section pass: **`{s26['pass']}`** (regression tolerance `{s26['modes']['lossless']['max_regression_pct']}%`)")
        lines.append("")
        for mode in ("lossless", "balanced"):
            render_cell(f"LFM2.5-2.6B `--mode {mode}`", s26["modes"][mode])

    text = "\n".join(lines) + "\n"
    # Defense in depth: never emit personal /home/<user> paths in the Markdown report.
    return re.sub(r"/home/[^/\s`'\")]+", "$HOME", text)


_HOME_PATH_RE = re.compile(r"/home/[^/\s`'\")]+")


def _sanitize_home_paths(obj: Any) -> Any:
    if isinstance(obj, str):
        return _HOME_PATH_RE.sub("$HOME", obj)
    if isinstance(obj, list):
        return [_sanitize_home_paths(x) for x in obj]
    if isinstance(obj, tuple):
        return [_sanitize_home_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_home_paths(v) for k, v in obj.items()}
    return obj


def write_outputs(result: dict[str, Any], out_json: Path, out_md: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_home_paths(result)
    tmp_json = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp_md = out_md.with_suffix(out_md.suffix + ".tmp")
    tmp_json.write_text(
        json.dumps(sanitized, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp_json.replace(out_json)
    tmp_md.write_text(render_md(sanitized), encoding="utf-8")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave-LFM1 (lfm3_tu.o) fresh-server ABBA bench & parity harness (Card 0).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--section",
        default="all",
        help=(
            "Section to run: {abba_lossless,abba_balanced,coherence,lossless_chat,prof,sanity_26b,all} "
            "(comma-separated list also accepted)"
        ),
    )
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--model-24b", default=DEFAULT_MODEL_24B)
    parser.add_argument("--model-26b", default=DEFAULT_MODEL_26B)
    parser.add_argument(
        "--model-sha256",
        default=None,
        help="Externally verified SHA-256 of the 24B model artifact (recorded verbatim; never auto-hashed)",
    )
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--kv", default="f16", choices=("f16",))
    parser.add_argument(
        "--dpas",
        type=int,
        choices=(0, 1),
        default=0,
        help="Balanced candidate DPAS setting (0 = shipped default; 1 = historical DPAS-on arm; Lossless always 0)",
    )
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
    parser.add_argument("--lossless-chat-gen", type=int, default=64)
    chat_group = parser.add_mutually_exclusive_group()
    chat_group.add_argument("--use-chat", dest="use_chat", action="store_true", default=True)
    chat_group.add_argument("--no-chat", dest="use_chat", action="store_false")
    parser.add_argument("--prof-arms", default="1", help="Comma-separated flags to profile (default 1)")
    parser.add_argument("--prof-top-n", type=int, default=25)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU-only self-tests (no GPU, no subprocesses, no journalctl) and exit",
    )
    return parser


def run_self_test() -> int:
    """CPU-only self-test: mocks run_fresh_process and tokenize_prompt_ids; never touches journal/GPU."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    def banner_dict(moe: str, dpas_s: str, emb: str = "off") -> dict[str, Any]:
        return {
            "present": True,
            "q8p_moe": moe,
            "dpas": dpas_s,
            "q8p_emb": emb,
            "consistent": True,
            "count": 1,
            "kv": "f16",
            "kv_consistent": True,
        }

    def make_ns(**over: Any) -> argparse.Namespace:
        d: dict[str, Any] = {
            "binary": "/fake/bin/b70_engine",
            "model_24b": "/fake/models/24b.gguf",
            "model_26b": "/fake/models/26b.gguf",
            "card": 0,
            "ctx": 8192,
            "kv": "f16",
            "gen": 8,
            "prefill_tokens": 16,
            "dpas": 0,
            "use_chat": True,
            "coherence_gen": 8,
            "coherence_cases": "prose",
            "coherence_prompt": "",
            "lossless_chat_gen": 8,
            "prof_arms": "1",
            "prof_top_n": 5,
            "timeout_s": 10.0,
            "fault_poll_s": 5.0,
        }
        d.update(over)
        return argparse.Namespace(**d)

    fake_state: dict[str, Any] = {"hook": None}

    def fake_run_fresh_process(
        *,
        cmd: list[str],
        env: dict[str, str],
        tag: str,
        log_dir: Path,
        timeout_s: float,
        fault_poll_s: float,
    ) -> dict[str, Any]:
        log_dir.mkdir(parents=True, exist_ok=True)
        out_p = log_dir / f"{tag}.stdout.log"
        err_p = log_dir / f"{tag}.stderr.log"
        err_p.write_text("", encoding="utf-8")
        p_toks = (
            len(cmd[cmd.index("--tokens") + 1].split(","))
            if "--tokens" in cmd
            else 32
        )
        gen_n = int(cmd[cmd.index("--gen") + 1]) if "--gen" in cmd else 8
        toks = [100 + (i % 50) for i in range(gen_n)]
        rec: dict[str, Any] = {
            "tag": tag,
            "cmd": list(cmd),
            "arm_env": {
                k: env.get(k)
                for k in ("B70_LFM3_Q8P_MOE", "B70_LFM3_Q8P_MOE_DPAS", "B70_LFM3_Q8P_EMB")
            },
            "B70_PROF": env.get("B70_PROF"),
            "B70_MOE_XMX": env.get("B70_MOE_XMX"),
            "returncode": 0,
            "timed_out": False,
            "wall_s": 0.01,
            "NEW_FAULTS": 0,
            "stdout_log": str(out_p),
            "stderr_log": str(err_p),
            "prefill": {"n": p_toks, "ms": 10.0, "tok_s": 100.0},
            "decode": {"n": gen_n, "ms": 10.0, "tok_s": 50.0},
            "tokens": list(toks),
            "tokens_count": len(toks),
            "tokens_sha256": sha256_tokens(toks),
            "vram_gib": 20.0,
            "banner": banner_dict(
                "on" if env.get("B70_LFM3_Q8P_MOE") == "1" else "off",
                "on" if env.get("B70_LFM3_Q8P_MOE_DPAS") == "1" else "off",
                "on" if env.get("B70_LFM3_Q8P_EMB") == "1" else "off",
            ),
            "text": (
                "Public libraries adapt over time by teaching practical skills, preserving shared records, "
                "and offering calm spaces where curious neighbors can learn together. "
            )
            * 3,
        }
        prof_text = (
            f"[B70_PROF:lfm3_prefill] steps={p_toks} tokens={p_toks} wall=10.0 ms/step gpu_busy=9.0 ms/step gpu_span=9.5 ms/step\n"
            "[B70_PROF:lfm3_prefill] q8_gemm 5.0000 4.0000 50.00% 0.5000 0.2000 120.0\n"
            f"[B70_PROF:lfm3_decode] steps={gen_n} tokens={gen_n} wall=10.0 ms/step gpu_busy=9.0 ms/step gpu_span=9.5 ms/step\n"
            "[B70_PROF:lfm3_decode] q8_gemm 5.0000 4.0000 50.00% 0.5000 0.2000 120.0\n"
        )
        out_p.write_text(prof_text + "\nTEXT " + rec["text"] + "\n", encoding="utf-8")
        hook = fake_state.get("hook")
        if hook is not None:
            hook(rec, cmd, env)
        return rec

    def fake_tokenize(binary: str, model: str, cache: dict[str, list[int]]) -> list[int]:
        return [11, 12, 13, 14, 15]

    orig_run = globals()["run_fresh_process"]
    orig_tok = globals()["tokenize_prompt_ids"]
    globals()["run_fresh_process"] = fake_run_fresh_process
    globals()["tokenize_prompt_ids"] = fake_tokenize
    try:
        # (a) Shipped default --dpas 0 env and banner expectations.
        e1 = make_env(1)
        e0 = make_env(0)
        check(
            "a_default_dp0_env_flag1",
            e1["B70_LFM3_Q8P_MOE"] == "1"
            and e1["B70_LFM3_Q8P_MOE_DPAS"] == "0"
            and e1["B70_LFM3_Q8P_EMB"] == "0"
            and e1["B70_MOE_XMX"] == "1",
        )
        check(
            "a_default_dp0_env_flag0",
            e0["B70_LFM3_Q8P_MOE"] == "0"
            and e0["B70_LFM3_Q8P_MOE_DPAS"] == "0"
            and e0["B70_LFM3_Q8P_EMB"] == "0"
            and e0["B70_MOE_XMX"] == "1",
        )
        check(
            "a_banner_dp0_balanced_expects_dpas_off",
            check_banner_expectation(banner_dict("on", "off"), 1, "balanced", dpas=0) == []
            and check_banner_expectation(banner_dict("on", "on"), 1, "balanced", dpas=0) != [],
        )
        check(
            "a_all_sections_includes_lossless_chat",
            "lossless_chat" in parse_sections("all")
            and parse_sections("lossless_chat") == ["lossless_chat"],
        )
        p_defaults = build_parser().parse_args([])
        p_cli = build_parser().parse_args(["--dpas", "1", "--no-chat"])
        p_cli_chat = build_parser().parse_args(["--use-chat"])
        check(
            "a_cli_parser_defaults",
            p_defaults.dpas == 0
            and p_defaults.use_chat is True
            and p_defaults.model_sha256 is None
            and p_defaults.self_test is False,
        )
        check(
            "a_cli_parser_no_chat_and_dpas1",
            p_cli.dpas == 1 and p_cli.use_chat is False and p_cli_chat.use_chat is True,
        )

        # (b) --dpas 1 env & banner (on in Balanced, off in Lossless).
        e1_d1 = make_env(1, dpas=1)
        check("b_dpas1_env_flag1", e1_d1["B70_LFM3_Q8P_MOE_DPAS"] == "1")
        check(
            "b_dpas1_banner_balanced_on",
            check_banner_expectation(banner_dict("on", "on"), 1, "balanced", dpas=1) == []
            and check_banner_expectation(banner_dict("on", "off"), 1, "balanced", dpas=1) != [],
        )
        check(
            "b_dpas1_banner_lossless_always_off",
            check_banner_expectation(banner_dict("on", "off"), 1, "lossless", dpas=1) == []
            and check_banner_expectation(banner_dict("on", "on"), 1, "lossless", dpas=1) != [],
        )

        # (c) run_prof_section parity checks with mocked run_fresh_process.
        with tempfile.TemporaryDirectory(prefix="lfm3-bench-selftest-") as td:
            tdir = Path(td)
            base_sha = sha256_tokens([100 + (i % 50) for i in range(8)])
            ctrl = {1: {"tokens_sha256": base_sha}}
            fake_state["hook"] = None
            pr_ok = run_prof_section(make_ns(), tdir / "prof_ok", {}, control_by_flag=ctrl)
            check(
                "c_prof_pass_matching",
                pr_ok["pass"] is True
                and pr_ok["runs"][0]["parity_vs_control"]["pass"] is True
                and _is_full_sha256(pr_ok["runs"][0]["tokens_sha256"]),
            )

            def run_prof_with_hook(name: str, hook: Any, controls: Any = ctrl) -> tuple[dict[str, Any], bool]:
                fake_state["hook"] = hook
                try:
                    res = run_prof_section(make_ns(), tdir / name, {}, control_by_flag=controls)
                    pr = res["runs"][0]["parity_vs_control"]
                    ok = (not res["pass"]) and (not pr["pass"])
                finally:
                    fake_state["hook"] = None
                return res, ok

            _, ok_p = run_prof_with_hook(
                "prof_bad_p", lambda r, c, e: r["prefill"].update(n=r["prefill"]["n"] + 1)
            )
            check("c_prof_fail_prefill_n", ok_p)
            _, ok_d = run_prof_with_hook(
                "prof_bad_d", lambda r, c, e: r["decode"].update(n=r["decode"]["n"] + 1)
            )
            check("c_prof_fail_decode_gen_n", ok_d)
            _, ok_tc = run_prof_with_hook(
                "prof_bad_tc", lambda r, c, e: r.update(tokens_count=r["tokens_count"] - 1)
            )
            check("c_prof_fail_tokens_count", ok_tc)
            _, ok_shamis = run_prof_with_hook(
                "prof_bad_sha_mismatch",
                lambda r, c, e: r.update(tokens_sha256="b" * 64),
            )
            check("c_prof_fail_sha_mismatch_vs_control", ok_shamis)
            _, ok_empty_sha = run_prof_with_hook(
                "prof_empty_sha", lambda r, c, e: r.update(tokens_sha256="")
            )
            check("c_prof_fail_empty_sha", ok_empty_sha)
            _, ok_none_sha = run_prof_with_hook(
                "prof_none_sha", lambda r, c, e: r.update(tokens_sha256=None)
            )
            check("c_prof_fail_missing_sha", ok_none_sha)
            _, ok_missing_ctrl = run_prof_with_hook(
                "prof_missing_ctrl", None, controls={}
            )
            check("c_prof_fail_missing_control_dict_entry", ok_missing_ctrl)
            # Also standalone (control_by_flag=None) checks counts/full SHA without control comparison.
            fake_state["hook"] = None
            pr_standalone = run_prof_section(make_ns(), tdir / "prof_standalone", {})
            check(
                "c_prof_standalone_no_control_still_checks_counts_and_sha",
                pr_standalone["pass"] is True
                and pr_standalone["runs"][0]["parity_vs_control"]["control_checked"] is False,
            )

            # (d) abba_lossless strict oracle labeling (and Balanced matched XMX=1 default).
            fake_state["hook"] = None
            ll_cell = run_abba_cell(
                section="abba_lossless",
                label="abba_lossless",
                binary="/fake/bin/b70_engine",
                model="/fake/models/24b.gguf",
                card=0,
                ctx=8192,
                kv="f16",
                mode="lossless",
                prefill_tokens=16,
                gen=8,
                timeout_s=10.0,
                fault_poll_s=5.0,
                log_dir=tdir,
                prompt_cache={},
                has_moe=True,
                dpas=1,  # Must still force DPAS=0 in Lossless env.
            )
            f0_runs = [r for r in ll_cell["runs"] if r["flag"] == 0]
            check(
                "d_lossless_oracle_strict_xmx0_labels_and_env",
                ll_cell["pass"] is True
                and len(f0_runs) == 2
                and all(
                    r.get("arm_label") == "oracle_strict_xmx0"
                    and r.get("oracle_strict_xmx0") is True
                    and r.get("B70_MOE_XMX") == "0"
                    for r in f0_runs
                )
                and ll_cell["summary"].get("oracle_label") == "oracle_strict_xmx0"
                and ll_cell["summary"].get("flag0_arm_label") == "oracle_strict_xmx0",
            )
            check(
                "d_lossless_dpas_forced_zero_and_xmx1_on_flag1",
                all(r["arm_env"]["B70_LFM3_Q8P_MOE_DPAS"] == "0" for r in ll_cell["runs"])
                and all(r["banner"]["dpas"] == "off" for r in ll_cell["runs"])
                and all(r["B70_MOE_XMX"] == "1" for r in ll_cell["runs"] if r["flag"] == 1)
                and "oracle_strict_xmx0" in ll_cell["summary"]["attribution_note"],
            )
            bal_cell = run_abba_cell(
                section="abba_balanced",
                label="abba_balanced",
                binary="/fake/bin/b70_engine",
                model="/fake/models/24b.gguf",
                card=0,
                ctx=8192,
                kv="f16",
                mode="balanced",
                prefill_tokens=16,
                gen=8,
                timeout_s=10.0,
                fault_poll_s=5.0,
                log_dir=tdir,
                prompt_cache={},
                has_moe=True,
                dpas=0,
            )
            check(
                "d_balanced_shipped_default_matched_xmx",
                bal_cell["pass"] is True
                and bal_cell["dpas_requested"] == 0
                and all(r["B70_MOE_XMX"] == "1" for r in bal_cell["runs"])
                and all(r["banner"]["dpas"] == "off" for r in bal_cell["runs"]),
            )
            # Prof control built from abba_balanced also passes.
            ctrl_built = build_prof_control_by_flag(bal_cell)
            pr_from_ctrl = run_prof_section(
                make_ns(), tdir / "prof_from_ctrl", {}, control_by_flag=ctrl_built
            )
            check("c_prof_control_built_from_abba_balanced", pr_from_ctrl["pass"] is True)

            # (e) --use-chat vs --no-chat command construction.
            fake_state["hook"] = None
            coh_chat = run_coherence_section(
                make_ns(use_chat=True, coherence_cases="prose"), tdir / "coh_chat"
            )
            coh_plain = run_coherence_section(
                make_ns(use_chat=False, coherence_cases="prose"), tdir / "coh_plain"
            )
            chat_cmds = [coh_chat["cases"][0]["flag0"]["cmd"], coh_chat["cases"][0]["flag1"]["cmd"]]
            plain_cmds = [coh_plain["cases"][0]["flag0"]["cmd"], coh_plain["cases"][0]["flag1"]["cmd"]]
            check(
                "e_use_chat_builds_chat_flag",
                all("--chat" in c and "--prompt" not in c for c in chat_cmds)
                and all(c[c.index("--chat") + 1] == COHERENCE_CASES["prose"] for c in chat_cmds),
            )
            check(
                "e_no_chat_preserves_prompt_flag",
                all("--prompt" in c and "--chat" not in c for c in plain_cmds)
                and all(c[c.index("--prompt") + 1] == COHERENCE_CASES["prose"] for c in plain_cmds),
            )

            # (f) lossless_chat exact-ID parity.
            lc_ok = run_lossless_chat_section(
                make_ns(coherence_cases="prose,code"), tdir / "lc_ok"
            )
            check(
                "f_lossless_chat_pass_identical_ids",
                lc_ok["pass"] is True
                and len(lc_ok["cases"]) == 2
                and all(c["exact_ids_match"] for c in lc_ok["cases"])
                and all(c["prompt_flag"] == "--chat" for c in lc_ok["cases"])
                and all(isinstance(t, int) for t in lc_ok["cases"][0]["flag0"]["tokens"])
                and lc_ok["cases"][0]["flag0"]["arm_label"] == "oracle_strict_xmx0"
                and lc_ok["cases"][0]["flag0"]["B70_MOE_XMX"] == "0"
                and lc_ok["cases"][0]["flag1"]["arm_env"]["B70_LFM3_Q8P_MOE_DPAS"] == "0",
            )

            def diverge_one_id(r: dict[str, Any], c: list[str], e: dict[str, str]) -> None:
                if e.get("B70_LFM3_Q8P_MOE") == "1" and r["tokens"]:
                    t = list(r["tokens"])
                    t[0] += 1
                    r["tokens"] = t  # Deliberately keep SHA unchanged to test ID-list gate itself.

            fake_state["hook"] = diverge_one_id
            lc_div = run_lossless_chat_section(make_ns(), tdir / "lc_div")
            fake_state["hook"] = None
            check(
                "f_lossless_chat_fail_one_token_divergence",
                lc_div["pass"] is False
                and lc_div["cases"][0]["exact_ids_match"] is False
                and lc_div["cases"][0]["flag0"]["tokens"] != lc_div["cases"][0]["flag1"]["tokens"],
            )

            def shorten_toks(r: dict[str, Any], c: list[str], e: dict[str, str]) -> None:
                if e.get("B70_LFM3_Q8P_MOE") == "1":
                    r["tokens"] = r["tokens"][:-1]
                    r["tokens_count"] = len(r["tokens"])
                    r["tokens_sha256"] = sha256_tokens(r["tokens"])
                    r["decode"]["n"] = len(r["tokens"])

            fake_state["hook"] = shorten_toks
            lc_short = run_lossless_chat_section(make_ns(), tdir / "lc_short")
            fake_state["hook"] = None
            check(
                "f_lossless_chat_fail_short_tokens",
                lc_short["pass"] is False and lc_short["cases"][0]["exact_ids_match"] is False,
            )

            def drop_toks(r: dict[str, Any], c: list[str], e: dict[str, str]) -> None:
                if e.get("B70_LFM3_Q8P_MOE") == "1":
                    r["tokens"] = None
                    r["tokens_count"] = None
                    r["tokens_sha256"] = None

            fake_state["hook"] = drop_toks
            lc_missing = run_lossless_chat_section(make_ns(), tdir / "lc_missing")
            fake_state["hook"] = None
            check(
                "f_lossless_chat_fail_missing_tokens",
                lc_missing["pass"] is False and lc_missing["cases"][0]["exact_ids_match"] is False,
            )

            # parse_engine_output / parse_token_ids exact token ID parsing.
            sample = (
                "PREFILL 12 tok in 5 ms (2400.0 tok/s)\n"
                "DECODE 4 tok in 20 ms (200.0 tok/s)\n"
                "TOKENS 5,6,7,8\nTEXT hello world\n"
            )
            parsed = parse_engine_output(sample, "")
            check(
                "f_parse_token_ids_exact_list",
                parse_token_ids(sample) == [5, 6, 7, 8]
                and parsed["tokens"] == [5, 6, 7, 8]
                and parsed["tokens_count"] == 4
                and parsed["tokens_sha256"] == sha256_tokens([5, 6, 7, 8])
                and parse_token_ids("TEXT no tokens here\n") is None,
            )

            # Markdown rendering: full hashes, oracle label, dpas_requested, no /home/ personal paths.
            md_result = {
                "status": "PASS",
                "pass": True,
                "TOTAL_NEW_GPU_FAULTS": 0,
                "model_24b_sha256": None,
                "dpas_requested": 0,
                "meta": {
                    "generated_utc": "2026-12-30T00:00:00+00:00",
                    "binary": "/home/someuser/repo/arcane/build/b70_engine",
                    "card": 0,
                    "model_24b": "/home/someuser/models/LFM2.5-24B-A2B-Q8_0.gguf",
                    "model_26b": "/fake/models/26b.gguf",
                    "sections": ["abba_lossless", "abba_balanced", "lossless_chat", "prof"],
                    "dpas_requested": 0,
                    "model_24b_sha256": None,
                },
                "sections": {
                    "abba_lossless": ll_cell,
                    "abba_balanced": bal_cell,
                    "lossless_chat": lc_ok,
                    "prof": pr_from_ctrl,
                },
            }
            md = render_md(md_result)
            check(
                "md_full_hashes_labels_no_home_paths",
                "/home/" not in md
                and "$HOME" in md
                and base_sha in md
                and "oracle_strict_xmx0" in md
                and "dpas_requested" in md
                and "model_24b_sha256" in md
                and "exact_ids_match" in md
                and "instrumented time" in md
                and "uninstrumented decode wall time" in md,
            )

            # 1) Generated TEXT containing a fake TOKENS line must not corrupt parsing.
            spoof_stdout = (
                "PREFILL 8 tok in 4.0 ms (2000.0 tok/s)\n"
                "DECODE 4 tok in 2.0 ms (1500.0 tok/s)\n"
                "TOKENS 1,2,3,4\n"
                "TEXT hello\n"
                "PREFILL 999 tok in 1.0 ms (999.0 tok/s)\n"
                "DECODE 999 tok in 1.0 ms (999.0 tok/s)\n"
                "TOKENS 9,9,9,9,9\n"
            )
            spoof_parsed = parse_engine_output(spoof_stdout, "")
            check(
                "text_spoof_ignored_by_parser",
                parse_token_ids(spoof_stdout) == [1, 2, 3, 4]
                and spoof_parsed["tokens"] == [1, 2, 3, 4]
                and spoof_parsed["prefill"] is not None
                and spoof_parsed["prefill"]["n"] == 8
                and spoof_parsed["decode"] is not None
                and spoof_parsed["decode"]["n"] == 4,
                str(spoof_parsed),
            )

            # 2) parse_prof_buckets uses engine us/lnch (494.90 on lm_head 0.1 lnch/step) and emits no NaN on invalid timing.
            prof_sample = (
                "[B70_PROF:lfm3_prefill] steps=8 tokens=2048 (256.00 tok/step) | wall=354.447 ms/step | "
                "gpu_span=347.962 ms/step | gpu_busy=347.524 ms/step\n"
                "[B70_PROF:lfm3_prefill] lm_head 0.062 0.000 0.02% 0.1 494.90 0.0\n"
                "[B70_PROF:lfm3_decode] steps=63 tokens=63 (1.00 tok/step) | wall=18.694 ms/step | "
                "gpu_span=18.406 ms/step | gpu_busy=16.041 ms/step\n"
                "[B70_PROF:lfm3_decode] lm_head 0.518 0.518 2.77% 1.0 517.66 0.0\n"
            )
            prof_ok_p = parse_prof_buckets(prof_sample)
            lm_us = prof_ok_p["lfm3_prefill"]["top_buckets"][0]["us_per_lnch"]
            prof_nan_p = parse_prof_buckets(
                "[B70_PROF:lfm3_prefill] steps=8 tokens=2048 | wall=nan ms/step | gpu_span=1.0 ms/step | gpu_busy=1.0 ms/step\n"
            )
            nan_json_ok = False
            try:
                json.dumps(prof_nan_p, allow_nan=False)
                nan_json_ok = True
            except ValueError:
                nan_json_ok = False
            check(
                "prof_us_per_lnch_exact_and_no_nan",
                abs(lm_us - 494.90) < 1e-2
                and check_prof_report(prof_ok_p) == []
                and nan_json_ok
                and bool(check_prof_report(prof_nan_p)),
                f"lm_us={lm_us} nan_json_ok={nan_json_ok}",
            )

            # 3) write_outputs redacts /home/<user> in BOTH JSON and Markdown.
            tmp_out_json = Path(td) / "sanitized.json"
            tmp_out_md = Path(td) / "sanitized.md"
            write_outputs(md_result, tmp_out_json, tmp_out_md)
            raw_j = tmp_out_json.read_text(encoding="utf-8")
            raw_m = tmp_out_md.read_text(encoding="utf-8")
            check(
                "write_outputs_sanitizes_home_in_json_and_md",
                "/home/" not in raw_j and "$HOME" in raw_j and "/home/" not in raw_m and "$HOME" in raw_m,
            )

            # 4) build_prof_control_by_flag + check_prof_run_parity strict checks.
            valid_sha_a = sha256_tokens([1, 2, 3, 4])
            valid_sha_b = sha256_tokens([1, 2, 3, 5])
            prof_rec_ok = {
                "prefill": {"n": 8},
                "decode": {"n": 4},
                "tokens": [1, 2, 3, 4],
                "tokens_count": 4,
                "tokens_sha256": valid_sha_a,
            }
            ctrl_missing = build_prof_control_by_flag(
                {
                    "runs": [
                        {"flag": 1, "tokens_sha256": valid_sha_a, "prefill": {"n": 8}, "decode": {"n": 4}, "tokens_count": 4},
                        {"flag": 1, "tokens_sha256": None, "prefill": {"n": 8}, "decode": {"n": 4}, "tokens_count": 4},
                    ]
                }
            )
            ctrl_conflict = build_prof_control_by_flag(
                {
                    "runs": [
                        {"flag": 1, "tokens_sha256": valid_sha_a, "prefill": {"n": 8}, "decode": {"n": 4}, "tokens_count": 4},
                        {"flag": 1, "tokens_sha256": valid_sha_b, "prefill": {"n": 8}, "decode": {"n": 4}, "tokens_count": 4},
                    ]
                }
            )
            ctrl_bad_cnt = build_prof_control_by_flag(
                {
                    "runs": [
                        {"flag": 1, "tokens_sha256": valid_sha_a, "prefill": {"n": 7}, "decode": {"n": 4}, "tokens_count": 4},
                    ]
                }
            )
            p_miss = check_prof_run_parity(prof_rec_ok, 1, 8, 4, ctrl_missing)
            p_conf = check_prof_run_parity(prof_rec_ok, 1, 8, 4, ctrl_conflict)
            p_cnt = check_prof_run_parity(prof_rec_ok, 1, 8, 4, ctrl_bad_cnt)
            p_tlen = check_prof_run_parity({**prof_rec_ok, "tokens": [1, 2, 3]}, 1, 8, 4, None)
            check(
                "prof_control_strict_missing_conflict_counts_toklen",
                not p_miss["pass"]
                and not p_conf["pass"]
                and any("conflicting" in e for e in p_conf["errors"])
                and not p_cnt["pass"]
                and any("PREFILL" in e for e in p_cnt["errors"])
                and not p_tlen["pass"]
                and any("len(TOKENS)" in e for e in p_tlen["errors"]),
                f"miss={p_miss['errors']} conf={p_conf['errors']} cnt={p_cnt['errors']} tlen={p_tlen['errors']}",
            )

            # 5) CLI validation rejects bad --model-sha256 and non-finite --timeout-s.
            bad_sha_rc = bad_to_rc = 0
            for extra_argv, tag_key in (
                (["--model-sha256", "xyz"], "sha"),
                (["--timeout-s", "nan"], "to"),
            ):
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        main(["--section", "prof", *extra_argv])
                except SystemExit as syse:
                    if tag_key == "sha":
                        bad_sha_rc = int(syse.code or 0)
                    else:
                        bad_to_rc = int(syse.code or 0)
            check(
                "cli_rejects_bad_sha_and_nan_timeout",
                bad_sha_rc != 0 and bad_to_rc != 0,
                f"bad_sha_rc={bad_sha_rc} bad_to_rc={bad_to_rc}",
            )

            # 6) lossless_chat sets case["pass"] == False when PREFILL is missing.
            def _fake_lc_no_prefill(cmd: list[str], env: dict[str, str], tag: str, log_dir: Path, timeout_s: float, fault_poll_s: float) -> dict[str, Any]:
                is_f1 = env.get("B70_LFM3_Q8P_MOE") == "1"
                return {
                    "tag": tag,
                    "cmd": cmd,
                    "returncode": 0,
                    "timed_out": False,
                    "NEW_FAULTS": 0,
                    "prefill": None,
                    "decode": {"n": 4, "ms": 10.0, "tok_s": 300.0},
                    "tokens": [1, 2, 3, 4],
                    "tokens_count": 4,
                    "tokens_sha256": valid_sha_a,
                    "banner": {
                        "present": True,
                        "consistent": True,
                        "q8p_moe": "on" if is_f1 else "off",
                        "dpas": "off",
                        "q8p_emb": "off",
                        "kv": "f16",
                        "kv_consistent": True,
                    },
                }

            globals()["run_fresh_process"] = _fake_lc_no_prefill
            lc_no_p = run_lossless_chat_section(
                argparse.Namespace(
                    binary="/fake/b70_engine",
                    model_24b="/fake/24b.gguf",
                    card=0,
                    ctx=8192,
                    kv="f16",
                    coherence_cases="prose",
                    lossless_chat_gen=4,
                    timeout_s=60.0,
                    fault_poll_s=15.0,
                ),
                Path(td),
            )
            check(
                "lossless_chat_fails_case_when_prefill_missing",
                not lc_no_p["pass"] and not lc_no_p["cases"][0]["pass"],
                str(lc_no_p["cases"][0]["errors"]),
            )
            globals()["run_fresh_process"] = fake_run_fresh_process
    except Exception as exc:
        import traceback

        check("self_test_unhandled_exception", False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    finally:
        globals()["run_fresh_process"] = orig_run
        globals()["tokenize_prompt_ids"] = orig_tok

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    if passed == total:
        print(f"SELF-TEST PASS: {passed}/{total} checks passed", flush=True)
        return 0
    for name, ok, detail in checks:
        if not ok:
            print(f"SELF-TEST FAILED CHECK: {name} {detail}", flush=True)
    print(f"SELF-TEST FAIL: {passed}/{total} checks passed", flush=True)
    return 1


def main(argv: list[str] | None = None) -> int:
    global _STOP_SIGNAL
    _STOP_SIGNAL = 0
    _CAMPAIGN_STATE["total_new_gpu_faults"] = 0
    _CAMPAIGN_STATE["interrupted"] = None
    _CAMPAIGN_STATE["journal_baseline_hits"] = None
    _CAMPAIGN_STATE["journal_baseline_count"] = 0

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    try:
        sections = parse_sections(args.section)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    if args.model_sha256 is not None:
        if not _is_full_sha256(args.model_sha256):
            parser.error(f"--model-sha256 must be a 64-character hex SHA-256, got {args.model_sha256!r}")
        args.model_sha256 = args.model_sha256.lower()
    for fname, val in (("timeout-s", args.timeout_s), ("fault-poll-s", args.fault_poll_s)):
        if not (math.isfinite(val) and val > 0.0):
            parser.error(f"--{fname} must be finite and > 0, got {val!r}")
    if not (math.isfinite(args.max_regression_pct) and args.max_regression_pct >= 0.0):
        parser.error(f"--max-regression-pct must be finite and >= 0, got {args.max_regression_pct!r}")
    for fname, val in (
        ("gen", args.gen),
        ("prefill-tokens", args.prefill_tokens),
        ("coherence-gen", args.coherence_gen),
        ("lossless-chat-gen", args.lossless_chat_gen),
    ):
        if int(val) <= 0:
            parser.error(f"--{fname} must be > 0, got {val!r}")

    effective_arm_env = {
        0: dict(ARM_ENV[0]),
        1: {**ARM_ENV[1], "B70_LFM3_Q8P_MOE_DPAS": str(args.dpas)},
    }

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
        "dpas_requested": args.dpas,
        "model_24b_sha256": args.model_sha256,
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "binary": args.binary,
            "card": args.card,
            "model_24b": args.model_24b,
            "model_26b": args.model_26b,
            "model_24b_sha256": args.model_sha256,
            "model_sha256_note": (
                "provided via --model-sha256 (verified externally); harness does not auto-hash 24 GiB"
                if args.model_sha256
                else "None: not computed by harness (pass --model-sha256 with externally verified SHA-256)"
            ),
            "dpas_requested": args.dpas,
            "use_chat": args.use_chat,
            "sections": sections,
            "arm_env": effective_arm_env,
            "arm_env_note": "Balanced flag=1 uses --dpas value above; Lossless always forces B70_LFM3_Q8P_MOE_DPAS=0.",
            "attribution_note": LOSSLESS_ORACLE_ATTRIBUTION_NOTE,
            "flags": {
                "ctx": args.ctx,
                "kv": args.kv,
                "dpas": args.dpas,
                "use_chat": args.use_chat,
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
        needs_24b = any(s != "sanity_26b" for s in sections)
        needs_26b = "sanity_26b" in sections
        if needs_24b and not Path(args.model_24b).is_file():
            raise RuntimeError(f"Model not found: {args.model_24b}")
        if needs_26b and not Path(args.model_26b).is_file():
            raise RuntimeError(f"Model not found: {args.model_26b}")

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
                    dpas=args.dpas,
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
                    dpas=args.dpas,
                )
                result["sections"][sec] = cell
                if not cell["pass"]:
                    exit_code = 1
            elif sec == "coherence":
                coh = run_coherence_section(args, log_dir)
                result["sections"][sec] = coh
                if not coh["pass"]:
                    exit_code = 1
            elif sec == "lossless_chat":
                lc = run_lossless_chat_section(args, log_dir)
                result["sections"][sec] = lc
                if not lc["pass"]:
                    exit_code = 1
            elif sec == "prof":
                controls = build_prof_control_by_flag(result["sections"].get("abba_balanced"))
                pr = run_prof_section(args, log_dir, prompt_cache, control_by_flag=controls)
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
