#!/usr/bin/env python3
"""LFM2.5 Balanced Q8P-MoE DPAS prefill-fix fresh-process ABBA bench & receipt generator (B70).

Dedicated, self-contained harness following arcane/tests/bench_lfm3_wave1.py conventions:
  - Fresh b70_engine subprocess per run; ABBA slot order [0, 1, 1, 0].
  - Strips inherited benchmark switches before applying per-arm env. The `default` arm leaves
    B70_LFM3_Q8P_MOE and B70_LFM3_Q8P_MOE_DPAS UNSET so the TRUE shipped binary default is tested.
  - Pins clean baseline switches (attention HD64/FA2/split-K/FA-XMX=1, ONEAPI_DEVICE_SELECTOR=level_zero:<card>)
    and --kv f16 (full 16-bit KV).
  - Fail-closed `journalctl -k -b --no-pager` audit before & after EVERY run against ONE continuous campaign
    baseline (plus mid-run polling); new GPU faults or unreadable journal abort the campaign immediately.
  - Graceful leader-only process termination (proc.terminate() first; never os.killpg).
  - Prompt is the exact 2048-token list from results/lfm25-715-shipped-planar-steve-b70s.json
    (`sections.abba_balanced.runs[0].cmd` after `--tokens`) for apples-to-apples comparison with pre-fix
    `ede9cfe6ed` (planar dpas=0: 726.65 / 130.86 tok/s; raw: 2939.15 / 121.41 tok/s).

Sections (--sections {bal_vs_raw,bal_vs_rollback,lossless_parity,coherence,prof,sanity_26b,all} or comma list):
  bal_vs_raw       Balanced 24B: raw (Q8P_MOE=0, MOE_XMX=1) vs default (UNSET; banner on/on/off).
  bal_vs_rollback  Balanced 24B: rollback (Q8P_MOE_DPAS=0; banner on/off/off) vs default (UNSET; on/on/off).
                   Reports prefill recovery ratio (target ~4x; gated by --min-recovery-ratio).
  lossless_parity  Lossless 24B: strict raw oracle (Q8P_MOE=0, MOE_XMX=0) vs default (UNSET; banner on/off/off).
                   Requires exact golden token SHA-256 on all 4 runs.
  coherence        Balanced 24B `--chat` prose & code (--gen 96): rollback (dpas=0) vs default (UNSET, dpas=1),
                   ABBA per case; non-degenerate text gate + text similarity / token_sha_equal reported.
  prof             B70_PROF=1 Balanced 24B default (UNSET) and raw, top lfm3_prefill/lfm3_decode buckets
                   (including moe_ffn ms/step and %wall), token SHA checked against unprofiled arms.
  sanity_26b       LFM2.5-2.6B-Q8_0 (dense) Lossless & Balanced with default UNSET, exact 2048-token prompt from
                   results/lfm25-1x-wave1.json (if available, else explicit SKIPPED note), golden SHA prefix gate.

CPU-only self-test: `python3 arcane/tests/bench_lfm25_715_prefill_fix.py --self-test`
(0 GPU, 0 subprocesses, 0 model files; subprocess.run/Popen are guarded to raise if touched).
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
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BIN = "arcane/build/b70_engine"
DEFAULT_MODEL_24B = (
    "/mnt/raid-models/models/nvme-offload-20261108/lfm25-24b-a2b-q8-gguf/LFM2.5-24B-A2B-Q8_0.gguf"
)
DEFAULT_MODEL_26B = "/mnt/raid-models/models/nvme-offload-20261108/lfm2.5-2.6b-q8/LFM2.5-2.6B-Q8_0.gguf"
DEFAULT_PROMPT_SOURCE = "results/lfm25-715-shipped-planar-steve-b70s.json"
DEFAULT_WAVE1_SOURCE = "results/lfm25-1x-wave1.json"
DEFAULT_OUT_JSON = "results/lfm25-715-prefill-dpas-fix-steve-b70s.json"
DEFAULT_OUT_MD = "results/lfm25-715-prefill-dpas-fix-steve-b70s.md"
DEFAULT_LOG_DIR = "/tmp/lfm25-715-prefill-fix-logs"

SECTION_CHOICES = (
    "bal_vs_raw",
    "bal_vs_rollback",
    "lossless_parity",
    "coherence",
    "prof",
    "sanity_26b",
)
ABBA_FLAGS = (0, 1, 1, 0)
DEFAULT_TIMEOUT_S = 180.0
DEFAULT_PREFILL_TOKENS = 2048
DEFAULT_MIN_RECOVERY_RATIO = 2.0  # Target is ~4x (2939.15 / 726.65 = 4.046x pre-fix).

GOLDEN_24B_LOSSLESS_SHA256 = "445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671"
GOLDEN_26B_SHA_PREFIX = "c476d95570196636"

PRIOR_EDE9CFE6ED: dict[str, Any] = {
    "commit": "ede9cfe6ed",
    "prompt_source": DEFAULT_PROMPT_SOURCE,
    "planar_dpas0": {"label": "planar q8p dpas=0 (pre-fix default)", "prefill_tok_s": 726.65, "decode_tok_s": 130.86},
    "raw_moe_xmx1": {"label": "raw B70_MOE_XMX=1", "prefill_tok_s": 2939.15, "decode_tok_s": 121.41},
}

STRIP_ENV_KEYS: tuple[str, ...] = (
    "B70_LFM3_Q8P_MOE",
    "B70_LFM3_Q8P_MOE_DPAS",
    "B70_LFM3_Q8P_EMB",
    "B70_MOE_XMX",
    "B70_XMX_PREFILL",
    "B70_PROF",
    "B70_LFM3_ATTN_HD64",
    "B70_LFM3_ATTN_HD64_FA2",
    "B70_LFM3_ATTN_HD64_SPLITS",
    "B70_GQA_SPLITK",
    "B70_FA_XMX",
    "B70_Q8_PLANAR",
    "B70_PREFILL_CHUNK",
    "B70_PROMPT_LOOKUP",
    "B70_HOST_CACHE",
)

BASELINE_PIN_KEYS: tuple[str, ...] = (
    "B70_LFM3_ATTN_HD64",
    "B70_LFM3_ATTN_HD64_FA2",
    "B70_GQA_SPLITK",
    "B70_FA_XMX",
    "ONEAPI_DEVICE_SELECTOR",
)

AUDIT_ENV_KEYS: tuple[str, ...] = (
    "B70_LFM3_Q8P_MOE",
    "B70_LFM3_Q8P_MOE_DPAS",
    "B70_LFM3_Q8P_EMB",
    "B70_MOE_XMX",
    "B70_XMX_PREFILL",
    "B70_PROF",
    "B70_LFM3_ATTN_HD64",
    "B70_LFM3_ATTN_HD64_FA2",
    "B70_GQA_SPLITK",
    "B70_FA_XMX",
    "ONEAPI_DEVICE_SELECTOR",
)

JOURNAL_FAULT_RE = re.compile(
    r"GPU HANG|page fault|Engine reset|\bxe\b[^\n]*\bfault\b|CAT error|Timedout|Fault response|coredump",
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

_HOME_PATH_RE = re.compile(r"/home/[^/\s`'\")]+")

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

DENSE_BANNER = {"q8p_moe": "off", "dpas": "off", "q8p_emb": "off"}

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
    """Hard correctness/safety gate failure requiring immediate campaign stop."""


class PromptSourceError(RuntimeError):
    """Reference prompt JSON missing or malformed."""


class InterruptedSignal(BaseException):
    def __init__(self, signum: int) -> None:
        super().__init__(f"Received signal {signum}")
        self.signum = signum


# ---------------------------------------------------------------------------
# Paths, hashing, env
# ---------------------------------------------------------------------------


def resolve_repo_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (REPO_ROOT / path)


def display_path(p: Any) -> str:
    """Repo-relative path for files inside the repo; $HOME (never /home/<user>) elsewhere."""
    if p is None:
        return "-"
    s = str(p)
    if not s:
        return s
    repo_str = str(REPO_ROOT)
    if s == repo_str:
        return "."
    if s.startswith(repo_str + "/"):
        s = s[len(repo_str) + 1 :]
    else:
        try:
            path = Path(s)
            if path.is_absolute():
                s = path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except (ValueError, OSError):
            pass
    s = _HOME_PATH_RE.sub("$HOME", s)
    return s


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def baseline_pins(card: int) -> dict[str, str]:
    return {
        "B70_LFM3_ATTN_HD64": "1",
        "B70_LFM3_ATTN_HD64_FA2": "1",
        "B70_GQA_SPLITK": "1",
        "B70_FA_XMX": "1",
        "ONEAPI_DEVICE_SELECTOR": f"level_zero:{card}",
    }


def make_env(
    arm_env: dict[str, str] | None = None,
    *,
    card: int = 0,
    prof: bool = False,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Child env: copy os.environ, strip benchmark keys, apply arm env, pin clean baseline switches.

    For the `default` arm pass arm_env={} (or None): B70_LFM3_Q8P_MOE and B70_LFM3_Q8P_MOE_DPAS stay UNSET.
    Never mutates os.environ.
    """
    env = os.environ.copy()
    for key in STRIP_ENV_KEYS:
        env.pop(key, None)
    if arm_env:
        for k, v in arm_env.items():
            if v is not None:
                env[str(k)] = str(v)
    if extra_env:
        for k, v in extra_env.items():
            if v is not None:
                env[str(k)] = str(v)
    env.update(baseline_pins(card))
    if prof:
        env["B70_PROF"] = "1"
    else:
        env.pop("B70_PROF", None)
    return env


def make_arm(
    name: str,
    env: dict[str, str],
    q8p_moe: str,
    dpas: str,
    q8p_emb: str = "off",
) -> dict[str, Any]:
    return {
        "name": name,
        "env": dict(env),
        "expect_banner": {"q8p_moe": q8p_moe, "dpas": dpas, "q8p_emb": q8p_emb},
    }


def arm_map_for_pair(arm0: dict[str, Any], arm1: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {0: dict(arm0), 1: dict(arm1)}


def balanced_arms(section: str) -> dict[int, dict[str, Any]]:
    default = make_arm("default", {}, "on", "on")
    raw = make_arm("raw", {"B70_LFM3_Q8P_MOE": "0", "B70_MOE_XMX": "1"}, "off", "off")
    rollback = make_arm("rollback", {"B70_LFM3_Q8P_MOE_DPAS": "0"}, "on", "off")
    if section == "bal_vs_raw":
        return arm_map_for_pair(raw, default)
    if section in ("bal_vs_rollback", "coherence"):
        return arm_map_for_pair(rollback, default)
    if section == "prof":
        return arm_map_for_pair(raw, default)
    raise ValueError(f"No balanced arm map for section {section!r}")


def lossless_parity_arms() -> dict[int, dict[str, Any]]:
    oracle = make_arm(
        "strict_raw_oracle",
        {"B70_LFM3_Q8P_MOE": "0", "B70_MOE_XMX": "0"},
        "off",
        "off",
    )
    default = make_arm("default", {}, "on", "off")
    return arm_map_for_pair(oracle, default)


def dense_default_arms() -> dict[int, dict[str, Any]]:
    d = make_arm("default", {}, "off", "off")
    return {0: dict(d), 1: dict(d)}


# ---------------------------------------------------------------------------
# Graceful leader-only process management & signal handling
# ---------------------------------------------------------------------------


def _register_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.add(proc)


def _unregister_proc(proc: subprocess.Popen[Any] | None) -> None:
    with _ACTIVE_LOCK:
        if proc is not None:
            _ACTIVE_PROCS.discard(proc)


def terminate_leader_graceful(proc: Any, grace_s: float = 20.0) -> None:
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
        for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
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
    # Async-signal-safe: set a flag only; cleanup runs outside signal context in check_stop_signal().
    global _STOP_SIGNAL
    _STOP_SIGNAL = _STOP_SIGNAL or signum


def check_stop_signal() -> None:
    if _STOP_SIGNAL:
        cleanup_all_procs()
        raise InterruptedSignal(_STOP_SIGNAL)


# ---------------------------------------------------------------------------
# Kernel journal fault audit (fail-closed)
# ---------------------------------------------------------------------------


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
    if not lines or not any(ln.strip() and not ln.startswith("-- ") for ln in lines):
        raise JournalCheckError("journalctl returned empty/inaccessible kernel log output (fail closed)")
    return lines


def journal_fault_hits() -> list[str]:
    return [ln for ln in read_kernel_journal() if JOURNAL_FAULT_RE.search(ln)]


def get_campaign_journal_baseline() -> list[str]:
    """Single campaign-wide journal fault baseline, captured once and never re-baselined."""
    if _CAMPAIGN_STATE["journal_baseline_hits"] is None:
        hits = journal_fault_hits()
        _CAMPAIGN_STATE["journal_baseline_hits"] = list(hits)
        _CAMPAIGN_STATE["journal_baseline_count"] = len(hits)
    return _CAMPAIGN_STATE["journal_baseline_hits"]


def diff_fault_hits(before: list[str], after: list[str]) -> list[str]:
    delta = Counter(after) - Counter(before)
    return list(delta.elements())


# ---------------------------------------------------------------------------
# Engine output, banner, token SHA, and profiler parsing (wave1 regexes)
# ---------------------------------------------------------------------------


def sha256_tokens(tokens: list[int]) -> str:
    return hashlib.sha256(",".join(str(t) for t in tokens).encode("utf-8")).hexdigest()


def _is_full_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _strip_generated_text(stdout: str) -> str:
    """Return stdout strictly before the first `TEXT ` line so generated text cannot forge metrics."""
    tm = re.search(r"(?:^|\n)TEXT ", stdout)
    return stdout[:tm.start()] if tm is not None else stdout


def parse_banner(stdout: str, stderr: str) -> dict[str, Any]:
    # Search stderr plus pre-TEXT stdout only: generated model text after `TEXT ` must not forge a banner.
    text = stderr + "\n" + _strip_generated_text(stdout)
    kv_matches = [m.group(1) for m in RE_KV.finditer(text)]
    kv_val = kv_matches[-1] if kv_matches else None
    kv_fields = {
        "kv": kv_val,
        "kv_consistent": bool(kv_matches) and all(k == kv_val for k in kv_matches),
    }
    matches = list(RE_BANNER.finditer(text))
    if not matches:
        return {
            "present": False,
            "q8p_moe": None,
            "dpas": None,
            "q8p_emb": None,
            "extra": "",
            "count": 0,
            "consistent": False,
            **kv_fields,
        }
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


def parse_token_ids(stdout: str) -> list[int] | None:
    header = _strip_generated_text(stdout)
    tok_matches = list(RE_TOKENS.finditer(header))
    if not tok_matches:
        return None
    return [int(x) for x in tok_matches[-1].group(1).split(",") if x != ""]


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
    expected: dict[str, str],
    *,
    has_moe: bool = True,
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
    exp = dict(expected)
    if not has_moe:
        exp = dict(DENSE_BANNER)
    for field in ("q8p_moe", "dpas", "q8p_emb"):
        got = banner.get(field)
        want = exp.get(field)
        if got != want:
            errs.append(f"{field} expected {want}, got {got}")
    return errs


def parse_prof_buckets(
    text: str, tags: tuple[str, ...] = ("lfm3_prefill", "lfm3_decode"), top_n: int = 25
) -> dict[str, Any]:
    """Aggregate one or more ProfAccum report blocks per tag into top buckets by ms/step.

    Also exposes `moe_ffn` explicitly (even if outside top_n) for every tag.
    """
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
            "moe_ffn": None,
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
        st["moe_ffn"] = next((r for r in rows_out if r["bucket"] == "moe_ffn"), None)
        st["top_buckets"] = rows_out[:top_n]
    return out


def check_prof_report(prof: dict[str, Any], require_moe_ffn: bool = True) -> list[str]:
    errs: list[str] = []
    scalar_fields = ("wall_ms_per_step_avg", "gpu_busy_ms_per_step_avg", "gpu_span_ms_per_step_avg")
    bucket_fields = ("ms_per_step", "ms_per_tok", "pct_wall", "lnch_per_step", "us_per_lnch", "gbps")

    def finite_nonneg(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0.0

    for tag in ("lfm3_prefill", "lfm3_decode"):
        st = prof.get(tag)
        if not isinstance(st, dict) or not st.get("present"):
            errs.append(f"no [B70_PROF:{tag}] report found")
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
        if require_moe_ffn:
            moe = st.get("moe_ffn")
            if not isinstance(moe, dict):
                errs.append(f"{tag} missing moe_ffn bucket")
            elif not (finite_nonneg(moe.get("ms_per_step")) and finite_nonneg(moe.get("pct_wall"))):
                errs.append(f"{tag} moe_ffn has invalid ms_per_step/pct_wall")
    return errs


# ---------------------------------------------------------------------------
# Reference prompt loading (exact token lists from prior receipts)
# ---------------------------------------------------------------------------


def extract_tokens_from_cmd(cmd: Any) -> list[int]:
    if not isinstance(cmd, list):
        raise PromptSourceError("cmd is not a list")
    indices = [i for i, tok in enumerate(cmd) if tok == "--tokens"]
    if not indices:
        raise PromptSourceError("cmd has no '--tokens' flag")
    i = indices[0]
    if i + 1 >= len(cmd) or not isinstance(cmd[i + 1], str):
        raise PromptSourceError("'--tokens' has no token-list argument after it")
    raw = cmd[i + 1].strip()
    if not raw:
        raise PromptSourceError("'--tokens' argument is empty")
    try:
        ids = [int(part) for part in raw.split(",")]
    except ValueError as exc:
        raise PromptSourceError(f"malformed CSV token list after '--tokens': {exc}") from exc
    if any(t < 0 for t in ids):
        raise PromptSourceError("token IDs must be non-negative")
    return ids


def load_reference_prompt(
    json_path: str | Path,
    *,
    section: str = "abba_balanced",
    expected_n: int = DEFAULT_PREFILL_TOKENS,
) -> list[int]:
    path = resolve_repo_path(json_path)
    if not path.is_file():
        raise PromptSourceError(f"Prompt reference JSON not found: {display_path(path)}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromptSourceError(f"Could not read JSON from {display_path(path)}: {exc}") from exc
    try:
        cmd = data["sections"][section]["runs"][0]["cmd"]
    except (KeyError, IndexError, TypeError) as exc:
        raise PromptSourceError(
            f"Missing sections.{section}.runs[0].cmd in {display_path(path)}"
        ) from exc
    ids = extract_tokens_from_cmd(cmd)
    if len(ids) != expected_n:
        raise PromptSourceError(
            f"Expected exact {expected_n} tokens in sections.{section}.runs[0].cmd, got {len(ids)} "
            f"from {display_path(path)}"
        )
    return ids


def load_26b_reference_prompt(
    json_path: str | Path, expected_n: int = DEFAULT_PREFILL_TOKENS
) -> tuple[list[int] | None, str | None]:
    """Return (exact token ids, None) or (None, human-readable skip reason)."""
    path = resolve_repo_path(json_path)
    if not path.is_file():
        return None, f"reference JSON {display_path(path)} is not available"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"could not read {display_path(path)}: {exc}"

    candidates: list[Any] = []
    try:
        candidates.append(
            data["live_bench_all"]["sections"]["sanity_26b"]["modes"]["lossless"]["runs"][0]["cmd"]
        )
    except (KeyError, IndexError, TypeError):
        pass
    try:
        candidates.append(
            data["sections"]["sanity_26b"]["modes"]["lossless"]["runs"][0]["cmd"]
        )
    except (KeyError, IndexError, TypeError):
        pass

    for cmd in candidates:
        try:
            ids = extract_tokens_from_cmd(cmd)
        except PromptSourceError:
            continue
        if len(ids) >= expected_n:
            return ids[:expected_n], None
        return None, (
            f"2.6B reference prompt in {display_path(path)} has {len(ids)} tokens (< {expected_n})"
        )
    return None, f"no usable sanity_26b lossless run cmd --tokens found in {display_path(path)}"


# ---------------------------------------------------------------------------
# Fresh-process runner with before/mid/after journal checks
# ---------------------------------------------------------------------------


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
        # Always run the post-run journal check, even on signal/timeout/exception (fail closed).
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
        "cmd": list(cmd),
        "arm_env": {k: env.get(k) for k in AUDIT_ENV_KEYS},
        "arm_env_unset_keys": [k for k in AUDIT_ENV_KEYS if k not in env],
        "baseline_pins": {k: env.get(k) for k in BASELINE_PIN_KEYS},
        "B70_PROF": env.get("B70_PROF"),
        "B70_MOE_XMX": env.get("B70_MOE_XMX"),
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "stdout_log": display_path(stdout_path),
        "stderr_log": display_path(stderr_path),
        "journal_baseline_faults": baseline_count,
        "journal_faults_before": before_count,
        "journal_faults_after": after_count,
        "NEW_FAULTS": new_faults,
        "new_fault_lines": new_fault_lines[:20],
    }
    rec.update(parsed)
    # Store absolute paths privately only if files live outside display repo; callers read via log_path().
    rec["_stdout_path"] = str(stdout_path)
    rec["_stderr_path"] = str(stderr_path)

    if new_faults != 0:
        raise GpuFaultError(
            f"NEW_FAULTS={new_faults} during {tag}: {new_fault_lines[:3]}"
        )
    if timed_out:
        raise CampaignAbortError(
            f"TIMEOUT after {timeout_s}s during {tag}; aborting before next GPU arm"
        )
    return rec


# ---------------------------------------------------------------------------
# ABBA summaries and gates
# ---------------------------------------------------------------------------


def summarize_abba(runs: list[dict[str, Any]], gen_tokens: int | None = None) -> dict[str, Any]:
    f0 = [r for r in runs if r.get("flag") == 0]
    f1 = [r for r in runs if r.get("flag") == 1]

    def stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        pt = [r["prefill"]["tok_s"] for r in rs if r.get("prefill")]
        dt = [r["decode"]["tok_s"] for r in rs if r.get("decode")]
        pm = round(statistics.mean(pt), 3) if pt else None
        dm = round(statistics.mean(dt), 3) if dt else None
        shas = [r.get("tokens_sha256") for r in rs]
        valid_shas = {h for h in shas if _is_full_sha256(h)}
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
            "tokens_sha256": shas,
            "unique_tokens_sha256": sorted(valid_shas),
            "within_arm_sha_stable": (
                len(rs) == 2
                and len(shas) == 2
                and all(_is_full_sha256(h) for h in shas)
                and len(valid_shas) == 1
            ),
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
        "token_sha_equal": token_sha_equal,
        "within_flag_sha_stable": bool(s0["within_arm_sha_stable"] and s1["within_arm_sha_stable"]),
        "parity_errors": parity_errors,
        "all_tokens_sha256": sorted(all_sha),
    }


def check_lossless_sha_parity(
    runs: list[dict[str, Any]],
    gen: int,
    golden_sha: str = GOLDEN_24B_LOSSLESS_SHA256,
) -> dict[str, Any]:
    """Strict gate: every run has exact token count == gen and tokens_sha256 == golden_sha."""
    errs: list[str] = []
    golden_sha = golden_sha.lower()
    if not _is_full_sha256(golden_sha):
        errs.append(f"golden_sha is not a 64-char hex digest: {golden_sha!r}")
    if len(runs) != 4:
        errs.append(f"expected 4 ABBA runs for lossless parity, got {len(runs)}")
    shas: list[Any] = []
    for idx, r in enumerate(runs):
        sha = r.get("tokens_sha256")
        shas.append(sha)
        toks = r.get("tokens")
        tc = r.get("tokens_count")
        tag = str(r.get("tag", f"run{idx}"))
        if tc != gen:
            errs.append(f"{tag} tokens_count={tc} != gen={gen}")
        if not isinstance(toks, list) or len(toks) != gen:
            errs.append(f"{tag} token ID list length != gen={gen}")
        if sha != golden_sha:
            errs.append(f"{tag} tokens_sha256={sha} != golden {golden_sha}")
    return {
        "pass": not errs,
        "golden_sha256": golden_sha,
        "all_match_golden": not errs,
        "unique_shas": sorted({s for s in shas if isinstance(s, str)}),
        "errors": errs,
    }


def check_rollback_gate(
    summary: dict[str, Any], min_recovery_ratio: float = DEFAULT_MIN_RECOVERY_RATIO
) -> dict[str, Any]:
    s0 = summary.get("flag0") if isinstance(summary.get("flag0"), dict) else None
    s1 = summary.get("flag1") if isinstance(summary.get("flag1"), dict) else None
    f0_p = (s0 or {}).get("prefill_tok_s_mean")
    f1_p = (s1 or {}).get("prefill_tok_s_mean")
    raw_ratio = (f1_p / f0_p) if (isinstance(f0_p, (int, float)) and isinstance(f1_p, (int, float)) and f0_p > 0) else None
    ratio = raw_ratio if raw_ratio is not None else summary.get("prefill_tps_ratio_1_over_0")
    ok = isinstance(ratio, (int, float)) and not isinstance(ratio, bool) and math.isfinite(ratio) and ratio >= min_recovery_ratio
    errs: list[str] = []
    if not ok:
        errs.append(
            f"prefill recovery ratio (default / rollback) = {ratio} is below required minimum "
            f"{min_recovery_ratio} (target ~4x)"
        )
    return {
        "pass": ok,
        "measured_prefill_recovery_ratio": ratio,
        "min_recovery_ratio": min_recovery_ratio,
        "target_reference_ratio": round(
            PRIOR_EDE9CFE6ED["raw_moe_xmx1"]["prefill_tok_s"]
            / PRIOR_EDE9CFE6ED["planar_dpas0"]["prefill_tok_s"],
            4,
        ),
        "errors": errs,
    }


def _ratio_or_none(num: float | None, den: float | None) -> float | None:
    if isinstance(num, (int, float)) and isinstance(den, (int, float)) and den > 0:
        return round(num / den, 4)
    return None


def _prior_pair_comparison(
    label: str, p_tps: float | None, d_tps: float | None, prior: dict[str, Any]
) -> dict[str, Any]:
    pr_p = prior["prefill_tok_s"]
    pr_d = prior["decode_tok_s"]
    pr_rat = _ratio_or_none(p_tps, pr_p)
    dr_rat = _ratio_or_none(d_tps, pr_d)
    return {
        "label": label,
        "measured_prefill_tok_s": p_tps,
        "measured_decode_tok_s": d_tps,
        "prior_prefill_tok_s": pr_p,
        "prior_decode_tok_s": pr_d,
        "prefill_speedup_vs_prior": pr_rat,
        "prefill_pct_change_vs_prior": round((pr_rat - 1.0) * 100.0, 2) if pr_rat is not None else None,
        "decode_ratio_vs_prior": dr_rat,
        "decode_pct_change_vs_prior": round((dr_rat - 1.0) * 100.0, 2) if dr_rat is not None else None,
    }


def build_prior_comparison(section: str, cell: dict[str, Any]) -> dict[str, Any]:
    s = cell.get("summary") or {}
    s0 = s.get("flag0") or {}
    s1 = s.get("flag1") or {}
    prior_planar = PRIOR_EDE9CFE6ED["planar_dpas0"]
    prior_raw = PRIOR_EDE9CFE6ED["raw_moe_xmx1"]
    out: dict[str, Any] = {
        "prior_commit": PRIOR_EDE9CFE6ED["commit"],
        "prior_reference": PRIOR_EDE9CFE6ED,
        "measured_prefill_ratio_1_over_0": s.get("prefill_tps_ratio_1_over_0"),
        "prior_prefill_ratio_planar_over_raw": round(prior_planar["prefill_tok_s"] / prior_raw["prefill_tok_s"], 4),
    }
    if section == "bal_vs_raw":
        out["default_vs_prior_planar_dpas0"] = _prior_pair_comparison(
            "default (arm 1) vs pre-fix planar dpas=0",
            s1.get("prefill_tps_mean"),
            s1.get("decode_tps_mean"),
            prior_planar,
        )
        out["raw_vs_prior_raw"] = _prior_pair_comparison(
            "raw (arm 0) vs prior raw",
            s0.get("prefill_tps_mean"),
            s0.get("decode_tps_mean"),
            prior_raw,
        )
    elif section == "bal_vs_rollback":
        out["default_vs_prior_planar_dpas0"] = _prior_pair_comparison(
            "default dpas=on (arm 1) vs pre-fix planar dpas=0",
            s1.get("prefill_tps_mean"),
            s1.get("decode_tps_mean"),
            prior_planar,
        )
        out["rollback_vs_prior_planar_dpas0"] = _prior_pair_comparison(
            "rollback dpas=0 (arm 0) vs pre-fix planar dpas=0",
            s0.get("prefill_tps_mean"),
            s0.get("decode_tps_mean"),
            prior_planar,
        )
        out["prefill_recovery_ratio_target_note"] = (
            "arm1/arm0 is the prefill recovery ratio of default DPAS-on vs rollback DPAS-off (target ~4x; "
            f"reference raw/planar = {PRIOR_EDE9CFE6ED['raw_moe_xmx1']['prefill_tok_s'] / PRIOR_EDE9CFE6ED['planar_dpas0']['prefill_tok_s']:.3f}x)"
        )
    return out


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
    prompt_ids: list[int],
    gen: int,
    timeout_s: float,
    fault_poll_s: float,
    log_dir: Path,
    arms: dict[int, dict[str, Any]],
    has_moe: bool = True,
    prof: bool = False,
    require_token_sha_equal: bool = False,
    golden_sha: str | None = None,
    golden_prefix: str | None = None,
    min_recovery_ratio: float | None = None,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    prompt_csv = ",".join(str(t) for t in prompt_ids)
    prompt_n = len(prompt_ids)

    for idx, flag in enumerate(ABBA_FLAGS):
        spec = arms[flag]
        tag = f"{label}_pos{idx}_flag{flag}_{spec['name']}"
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
            prompt_csv,
            "--gen",
            str(gen),
        ]
        env = make_env(spec["env"], card=card, prof=prof)
        rec = run_fresh_process(
            cmd=cmd,
            env=env,
            tag=tag,
            log_dir=log_dir / section,
            timeout_s=timeout_s,
            fault_poll_s=fault_poll_s,
        )
        rec["flag"] = flag
        rec["arm_position"] = idx
        rec["arm_name"] = spec["name"]
        rec["requested_arm_env"] = dict(spec["env"])
        rec["kv"] = kv
        rec["mode"] = mode
        rec["gen_target"] = gen
        rec["banner_errors"] = check_banner_expectation(
            rec["banner"],
            spec["expect_banner"],
            has_moe=has_moe,
            expected_kv=kv,
        )
        # Clean internal private paths out of the serializable run dict.
        rec.pop("_stdout_path", None)
        rec.pop("_stderr_path", None)
        print(
            f"  [{label}] pos={idx} flag={flag} ({spec['name']}) "
            f"prefill={rec['prefill']['tok_s'] if rec.get('prefill') else None} tok/s "
            f"decode={rec['decode']['tok_s'] if rec.get('decode') else None} tok/s "
            f"banner={rec['banner'].get('q8p_moe')}/{rec['banner'].get('dpas')}/{rec['banner'].get('q8p_emb')} "
            f"sha={(rec['tokens_sha256'] or '')[:16]} banner_errs={rec['banner_errors']}",
            flush=True,
        )
        runs.append(rec)

    summary = summarize_abba(runs, gen_tokens=gen)
    summary["arm0_name"] = arms[0]["name"]
    summary["arm1_name"] = arms[1]["name"]
    if section == "bal_vs_rollback":
        summary["prefill_recovery_ratio"] = summary["prefill_tps_ratio_1_over_0"]

    gate_errors: list[str] = []
    for r in runs:
        if r["returncode"] != 0 or r["timed_out"]:
            gate_errors.append(f"{r['tag']} failed rc={r['returncode']} timed_out={r['timed_out']}")
        if r.get("NEW_FAULTS", 0) != 0:
            gate_errors.append(f"{r['tag']} NEW_FAULTS={r['NEW_FAULTS']}")
        for be in r["banner_errors"]:
            gate_errors.append(f"{r['tag']}: {be}")
        if r.get("prefill") is None or r.get("decode") is None:
            gate_errors.append(f"{r['tag']} missing PREFILL/DECODE line")
        else:
            if r["prefill"]["n"] != prompt_n:
                gate_errors.append(f"{r['tag']} PREFILL n={r['prefill']['n']} != {prompt_n}")
            if r["decode"]["n"] != gen:
                gate_errors.append(f"{r['tag']} DECODE n={r['decode']['n']} != gen={gen}")
        if r.get("tokens_count") != gen or not _is_full_sha256(r.get("tokens_sha256")):
            gate_errors.append(
                f"{r['tag']} incomplete/invalid TOKENS stream: tokens_count={r.get('tokens_count')} "
                f"sha={r.get('tokens_sha256')} expected_gen={gen}"
            )

    if not summary["within_flag_sha_stable"]:
        gate_errors.append("within-arm token SHA-256 is not stable across the 2 repeats of each flag")
    if require_token_sha_equal and not summary["token_sha_equal"]:
        gate_errors.append("token_sha_equal=False across all 4 ABBA runs: " + "; ".join(summary["parity_errors"]))

    golden_check: dict[str, Any] | None = None
    if golden_sha is not None:
        golden_check = check_lossless_sha_parity(runs, gen, golden_sha)
        gate_errors.extend(golden_check["errors"])
    prefix_check: dict[str, Any] | None = None
    if golden_prefix is not None:
        bad = [
            f"{r['tag']} sha={r.get('tokens_sha256')} lacks prefix {golden_prefix}"
            for r in runs
            if not isinstance(r.get("tokens_sha256"), str) or not r["tokens_sha256"].startswith(golden_prefix)
        ]
        prefix_check = {
            "golden_sha_prefix": golden_prefix,
            "all_match_prefix": not bad,
            "errors": bad,
        }
        gate_errors.extend(bad)

    rollback_gate = None
    if min_recovery_ratio is not None:
        rollback_gate = check_rollback_gate(summary, min_recovery_ratio)
        gate_errors.extend(rollback_gate["errors"])

    prior_comparison = build_prior_comparison(section, {"summary": summary}) if section in ("bal_vs_raw", "bal_vs_rollback") else None

    return {
        "section": section,
        "label": label,
        "model": model,
        "mode": mode,
        "kv": kv,
        "ctx": ctx,
        "prefill_tokens_target": prompt_n,
        "prompt_csv_sha256": hashlib.sha256(prompt_csv.encode("utf-8")).hexdigest(),
        "gen_target": gen,
        "abba_order": list(ABBA_FLAGS),
        "arms": {str(k): v for k, v in arms.items()},
        "runs": runs,
        "summary": summary,
        "golden_check": golden_check,
        "golden_prefix_check": prefix_check,
        "rollback_gate": rollback_gate,
        "prior_comparison": prior_comparison,
        "gate_errors": gate_errors,
        "pass": not gate_errors,
    }


# ---------------------------------------------------------------------------
# Section 4: Coherence (Balanced rollback vs default on prose & code --chat)
# ---------------------------------------------------------------------------


def check_coherence_text(text: str | None) -> dict[str, Any]:
    if not text or not text.strip():
        return {"pass": False, "reason": "empty TEXT output", "n_chars": len(text or "")}
    s = text.strip()
    n_chars = len(s)
    words = re.findall(r"[A-Za-z][A-Za-z0-9'_-]*", s.lower())
    n_words = len(words)
    distinct = len(set(words))
    distinct_ratio = distinct / n_words if n_words else 0.0
    printable_ratio = sum(1 for c in s if c.isprintable() or c in "\n\r\t") / n_chars if n_chars else 0.0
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
    arms = balanced_arms("coherence")
    binary = str(resolve_repo_path(args.bin))
    cases_out: list[dict[str, Any]] = []
    errors: list[str] = []

    for name in case_names:
        if name not in COHERENCE_CASES:
            raise ValueError(f"Unknown coherence case {name!r}; choose from {sorted(COHERENCE_CASES)}")
        prompt = COHERENCE_CASES[name]
        gen = int(args.coherence_gen)
        case_tag = f"coherence_{name}"
        case_dir = log_dir / "coherence"
        runs: list[dict[str, Any]] = []
        for idx, flag in enumerate(ABBA_FLAGS):
            spec = arms[flag]
            tag = f"{case_tag}_pos{idx}_flag{flag}_{spec['name']}"
            cmd = [
                binary,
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
                "--chat",
                prompt,
                "--gen",
                str(gen),
            ]
            rec = run_fresh_process(
                cmd=cmd,
                env=make_env(spec["env"], card=args.card),
                tag=tag,
                log_dir=case_dir,
                timeout_s=args.timeout_s,
                fault_poll_s=args.fault_poll_s,
            )
            rec["flag"] = flag
            rec["arm_position"] = idx
            rec["arm_name"] = spec["name"]
            rec["requested_arm_env"] = dict(spec["env"])
            rec["gen_target"] = gen
            rec["mode"] = "balanced"
            rec["banner_errors"] = check_banner_expectation(
                rec["banner"], spec["expect_banner"], has_moe=True, expected_kv=args.kv
            )
            rec["coherence_check"] = check_coherence_text(rec.get("text"))
            rec.pop("_stdout_path", None)
            rec.pop("_stderr_path", None)
            runs.append(rec)

        s = summarize_abba(runs, gen_tokens=gen)
        s["arm0_name"] = arms[0]["name"]
        s["arm1_name"] = arms[1]["name"]
        f0_texts = [(r.get("text") or "") for r in runs if r.get("flag") == 0]
        f1_texts = [(r.get("text") or "") for r in runs if r.get("flag") == 1]
        sims = [
            difflib.SequenceMatcher(None, t0, t1, autojunk=False).ratio()
            for t0 in f0_texts
            for t1 in f1_texts
            if t0 or t1
        ]
        sim_mean = round(statistics.mean(sims), 4) if sims else 0.0
        sim_min = round(min(sims), 4) if sims else 0.0

        case_errors: list[str] = []
        for r in runs:
            tag = r["tag"]
            if r["returncode"] != 0 or r["timed_out"]:
                case_errors.append(f"{tag} rc={r['returncode']} timed_out={r['timed_out']}")
            if r.get("NEW_FAULTS", 0) != 0:
                case_errors.append(f"{tag} NEW_FAULTS={r['NEW_FAULTS']}")
            for be in r["banner_errors"]:
                case_errors.append(f"{tag}: {be}")
            if r.get("prefill") is None or r.get("decode") is None:
                case_errors.append(f"{tag} missing PREFILL/DECODE line")
            if r.get("tokens_count") != gen:
                case_errors.append(f"{tag} tokens_count={r.get('tokens_count')} != coherence_gen={gen}")
            if not r["coherence_check"]["pass"]:
                case_errors.append(f"{tag} degenerate text: {r['coherence_check']['reason']}")

        cases_out.append(
            {
                "case": name,
                "prompt": prompt,
                "prompt_flag": "--chat",
                "use_chat": True,
                "mode": "balanced",
                "gen": gen,
                "abba_order": list(ABBA_FLAGS),
                "runs": runs,
                "summary": s,
                "text_similarity_ratio": sim_mean,
                "text_similarity_min_pair": sim_min,
                "tokens_exact_match": s["token_sha_equal"],
                "errors": case_errors,
                "pass": not case_errors,
            }
        )
        errors.extend(f"case {name}: {e}" for e in case_errors)
        print(
            f"  [coherence:{name}] all_coherent={all(r['coherence_check']['pass'] for r in runs)} "
            f"sim_mean={sim_mean:.3f} token_sha_equal={s['token_sha_equal']} pass={not case_errors}",
            flush=True,
        )

    return {
        "use_chat": True,
        "prompt_flag": "--chat",
        "gen": int(args.coherence_gen),
        "abba_order": list(ABBA_FLAGS),
        "arms": {str(k): v for k, v in arms.items()},
        "cases": cases_out,
        "errors": errors,
        "pass": not errors,
    }


# ---------------------------------------------------------------------------
# Section 5: B70_PROF=1 top buckets + token SHA parity vs unprofiled arms
# ---------------------------------------------------------------------------


def build_prof_control_by_flag(section_or_runs: Any) -> dict[int, dict[str, Any]] | None:
    runs = section_or_runs.get("runs") if isinstance(section_or_runs, dict) else section_or_runs
    if not isinstance(runs, list) or not runs:
        return None
    by_flag: dict[int, dict[str, Any]] = {}
    for r in runs:
        flag = r.get("flag")
        if flag not in (0, 1):
            continue
        entry = by_flag.setdefault(
            flag,
            {"_shas": [], "n_control_runs": 0, "n_missing_sha": 0, "prefill_ns": [], "decode_ns": []},
        )
        entry["n_control_runs"] += 1
        sha = r.get("tokens_sha256")
        if _is_full_sha256(sha):
            entry["_shas"].append(sha.lower())
        else:
            entry["n_missing_sha"] += 1
        entry["prefill_ns"].append((r.get("prefill") or {}).get("n"))
        entry["decode_ns"].append((r.get("decode") or {}).get("n"))
    for flag, entry in by_flag.items():
        shas = sorted(set(entry.pop("_shas")))
        entry["unique_shas"] = shas
        entry["tokens_sha256"] = shas[0] if (entry["n_missing_sha"] == 0 and len(shas) == 1) else None
    if set(by_flag) != {0, 1}:
        return None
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

    errs: list[str] = []
    if not p_ok:
        errs.append(f"PREFILL n={pref_n} != prefill_tokens={prefill_tokens}")
    if not d_ok:
        errs.append(f"DECODE n={dec_n} != gen={gen}")
    if not tc_ok:
        errs.append(f"tokens_count={tc} != gen={gen}")
    if not tok_len_ok:
        errs.append(f"len(TOKENS) != tokens_count={tc}")
    if not sha_ok:
        errs.append(f"tokens_sha256 missing or not 64-char hex: {sha}")

    ctrl_expected = control_by_flag is not None
    control_sha: str | None = None
    sha_matches: bool | None = None
    if not ctrl_expected:
        errs.append("unprofiled control map is required for token SHA check")
    else:
        ctrl = control_by_flag.get(flag)
        if not isinstance(ctrl, dict):
            errs.append(f"missing unprofiled control entry for flag={flag}")
        else:
            control_sha = ctrl.get("tokens_sha256")
            if not _is_full_sha256(control_sha) or ctrl.get("n_missing_sha", 0) != 0:
                errs.append(f"unprofiled control for flag={flag} lacks one consistent full SHA: {ctrl}")
            if any(n != prefill_tokens for n in ctrl.get("prefill_ns", [])):
                errs.append(f"unprofiled control PREFILL n mismatch: {ctrl.get('prefill_ns')}")
            if any(n != gen for n in ctrl.get("decode_ns", [])):
                errs.append(f"unprofiled control DECODE n mismatch: {ctrl.get('decode_ns')}")
            sha_matches = bool(
                _is_full_sha256(control_sha) and isinstance(sha, str) and sha.lower() == control_sha.lower()
            )
            if _is_full_sha256(control_sha) and not sha_matches:
                errs.append(f"profile tokens_sha256 {sha} != unprofiled control {control_sha}")

    return {
        "pass": not errs,
        "prefill_n": pref_n,
        "prefill_target": prefill_tokens,
        "decode_n": dec_n,
        "gen_target": gen,
        "tokens_count": tc,
        "tokens_sha256": sha,
        "control_tokens_sha256": control_sha,
        "tokens_sha_matches_control": sha_matches,
        "errors": errs,
    }


def run_prof_section(
    args: argparse.Namespace,
    log_dir: Path,
    prompt_ids: list[int],
    control_by_flag: dict[int, dict[str, Any]] | None = None,
    unprofiled_source_section: dict[str, Any] | None = None,
) -> dict[str, Any]:
    arms = balanced_arms("prof")
    binary = str(resolve_repo_path(args.bin))
    prompt_csv = ",".join(str(t) for t in prompt_ids)
    prompt_n = len(prompt_ids)
    gen = int(args.gen)
    errors: list[str] = []

    controls = control_by_flag
    if controls is None and unprofiled_source_section is not None:
        controls = build_prof_control_by_flag(unprofiled_source_section)

    unprofiled_controls: list[dict[str, Any]] = []
    controls_source = "unprofiled control map supplied"
    if controls is None:
        # Standalone `--sections prof` rerun: measure fresh unprofiled controls on the exact prompt/arms.
        controls_source = "fresh unprofiled runs (prof section standalone)"
        ctrl_runs_by_flag: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
        for flag in (0, 1):
            spec = arms[flag]
            tag = f"prof_unprofiled_ctrl_flag{flag}_{spec['name']}"
            cmd = [
                binary, "--model", args.model_24b, "--card", str(args.card),
                "--ctx", str(args.ctx), "--kv", args.kv, "--mode", "balanced",
                "--tokens", prompt_csv, "--gen", str(gen),
            ]
            rec = run_fresh_process(
                cmd=cmd,
                env=make_env(spec["env"], card=args.card, prof=False),
                tag=tag,
                log_dir=log_dir / "prof",
                timeout_s=args.timeout_s,
                fault_poll_s=args.fault_poll_s,
            )
            rec["flag"] = flag
            rec["arm_name"] = spec["name"]
            rec["banner_errors"] = check_banner_expectation(
                rec["banner"], spec["expect_banner"], has_moe=True, expected_kv=args.kv
            )
            rec.pop("_stdout_path", None)
            rec.pop("_stderr_path", None)
            for be in rec["banner_errors"]:
                errors.append(f"{tag}: {be}")
            if rec["returncode"] != 0 or rec.get("NEW_FAULTS", 0) != 0:
                errors.append(f"{tag} failed rc={rec['returncode']} NEW_FAULTS={rec.get('NEW_FAULTS')}")
            unprofiled_controls.append(rec)
            ctrl_runs_by_flag[flag].append(rec)
        controls = build_prof_control_by_flag(unprofiled_controls)

    runs: list[dict[str, Any]] = []
    for idx, flag in enumerate(ABBA_FLAGS):
        spec = arms[flag]
        tag = f"prof_pos{idx}_flag{flag}_{spec['name']}"
        cmd = [
            binary,
            "--model", args.model_24b, "--card", str(args.card),
            "--ctx", str(args.ctx), "--kv", args.kv, "--mode", "balanced",
            "--tokens", prompt_csv, "--gen", str(gen),
        ]
        env = make_env(spec["env"], card=args.card, prof=True)
        rec = run_fresh_process(
            cmd=cmd,
            env=env,
            tag=tag,
            log_dir=log_dir / "prof",
            timeout_s=args.timeout_s,
            fault_poll_s=args.fault_poll_s,
        )
        rec["flag"] = flag
        rec["arm_position"] = idx
        rec["arm_name"] = spec["name"]
        rec["requested_arm_env"] = dict(spec["env"])
        rec["gen_target"] = gen
        out_p = Path(rec.get("_stdout_path") or (log_dir / "prof" / f"{tag}.stdout.log"))
        err_p = Path(rec.get("_stderr_path") or (log_dir / "prof" / f"{tag}.stderr.log"))
        combined_log = out_p.read_text(encoding="utf-8", errors="replace") + "\n" + err_p.read_text(encoding="utf-8", errors="replace")
        rec["prof"] = parse_prof_buckets(combined_log, top_n=args.prof_top_n)
        rec["banner_errors"] = check_banner_expectation(
            rec["banner"], spec["expect_banner"], has_moe=True, expected_kv=args.kv
        )
        rec["parity_vs_unprofiled"] = check_prof_run_parity(rec, flag, prompt_n, gen, controls)
        rec.pop("_stdout_path", None)
        rec.pop("_stderr_path", None)

        if rec["B70_PROF"] != "1" or env.get("B70_PROF") != "1":
            errors.append(f"{tag} expected B70_PROF=1 in child env")
        for pe in check_prof_report(rec["prof"]):
            errors.append(f"{tag}: {pe}")
        if rec["returncode"] != 0 or rec["timed_out"]:
            errors.append(f"{tag} rc={rec['returncode']} timed_out={rec['timed_out']}")
        if rec.get("NEW_FAULTS", 0) != 0:
            errors.append(f"{tag} NEW_FAULTS={rec.get('NEW_FAULTS')}")
        for be in rec["banner_errors"]:
            errors.append(f"{tag}: {be}")
        for pe in rec["parity_vs_unprofiled"]["errors"]:
            errors.append(f"{tag} parity_vs_unprofiled: {pe}")

        pre_moe = (rec["prof"]["lfm3_prefill"].get("moe_ffn") or {})
        dec_moe = (rec["prof"]["lfm3_decode"].get("moe_ffn") or {})
        print(
            f"  [prof] pos={idx} ({spec['name']}) moe_ffn prefill={pre_moe.get('ms_per_step')} ms/step "
            f"({pre_moe.get('pct_wall')}%) decode={dec_moe.get('ms_per_step')} ms/step "
            f"sha_match_unprofiled={rec['parity_vs_unprofiled']['tokens_sha_matches_control']}",
            flush=True,
        )
        runs.append(rec)

    # Summary of moe_ffn buckets by arm (flag 0 = raw, flag 1 = default).
    moe_summary: dict[str, Any] = {}
    for flag, fname in ((0, "raw"), (1, "default")):
        rs = [r for r in runs if r["flag"] == flag]
        for tag in ("lfm3_prefill", "lfm3_decode"):
            vals = [(r["prof"][tag].get("moe_ffn") or {}).get("ms_per_step") for r in rs]
            pcts = [(r["prof"][tag].get("moe_ffn") or {}).get("pct_wall") for r in rs]
            vals_f = [v for v in vals if isinstance(v, (int, float))]
            pcts_f = [v for v in pcts if isinstance(v, (int, float))]
            moe_summary.setdefault(tag, {})[fname] = {
                "ms_per_step_mean": round(statistics.mean(vals_f), 4) if vals_f else None,
                "pct_wall_mean": round(statistics.mean(pcts_f), 2) if pcts_f else None,
            }
    moe_speedup: dict[str, Any] = {}
    for tag in ("lfm3_prefill", "lfm3_decode"):
        raw_ms = moe_summary[tag]["raw"]["ms_per_step_mean"]
        def_ms = moe_summary[tag]["default"]["ms_per_step_mean"]
        moe_speedup[tag] = _ratio_or_none(raw_ms, def_ms)

    return {
        "runs": runs,
        "unprofiled_controls": unprofiled_controls,
        "controls_source": controls_source,
        "top_n": args.prof_top_n,
        "moe_ffn_summary": moe_summary,
        "moe_ffn_ms_speedup_raw_over_default": moe_speedup,
        "prof_speed_note": "B70_PROF=1 timings are instrumented; use unprofiled bal_vs_raw / bal_vs_rollback for headline speed.",
        "errors": errors,
        "pass": not errors,
    }


# ---------------------------------------------------------------------------
# Section 6: sanity_26b
# ---------------------------------------------------------------------------


def run_sanity_26b(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    ids, reason = load_26b_reference_prompt(args.wave1_source, int(args.prefill_tokens))
    if ids is None:
        msg = f"{reason}; skipping exact-prefix 2.6B check (no substituted prompt is used against a fixed golden SHA)"
        print(f"SKIPPED sanity_26b: {msg}", flush=True)
        return {
            "pass": True,
            "skipped": True,
            "skip_reason": msg,
            "modes": {},
            "errors": [],
        }

    if not Path(args.model_26b).is_file():
        return {
            "pass": False,
            "skipped": False,
            "modes": {},
            "errors": [f"LFM2.5-2.6B model file not found: {display_path(args.model_26b)}"],
        }

    binary = str(resolve_repo_path(args.bin))
    modes_out: dict[str, Any] = {}
    errors: list[str] = []
    for mode in ("lossless", "balanced"):
        cell = run_abba_cell(
            section="sanity_26b",
            label=f"sanity_26b_{mode}",
            binary=binary,
            model=args.model_26b,
            card=args.card,
            ctx=args.ctx,
            kv=args.kv,
            mode=mode,
            prompt_ids=ids,
            gen=int(args.gen),
            timeout_s=args.timeout_s,
            fault_poll_s=args.fault_poll_s,
            log_dir=log_dir,
            arms=dense_default_arms(),
            has_moe=False,
            require_token_sha_equal=True,
            golden_prefix=GOLDEN_26B_SHA_PREFIX,
        )
        modes_out[mode] = cell
        for e in cell["gate_errors"]:
            errors.append(f"{mode}: {e}")

    return {
        "pass": not errors,
        "skipped": False,
        "golden_sha_prefix": GOLDEN_26B_SHA_PREFIX,
        "source_json": display_path(resolve_repo_path(args.wave1_source)),
        "prefill_tokens": len(ids),
        "prompt_csv_sha256": hashlib.sha256(",".join(str(t) for t in ids).encode("utf-8")).hexdigest(),
        "modes": modes_out,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Receipt formatting and output (never emit /home/... in Markdown)
# ---------------------------------------------------------------------------


def fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _md_escape(s: Any) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def _render_arm_summary_table(lines: list[str], summary: dict[str, Any]) -> None:
    lines.append("| Arm | Label | Runs | Prefill tok/s mean (samples) | Decode tok/s mean (samples) | Token SHA-256 stable |")
    lines.append("|---|---|---:|---|---|---|")
    for fk, label in (("flag0", f"0 (`{summary.get('arm0_name', 'arm0')}`)"), ("flag1", f"1 (`{summary.get('arm1_name', 'arm1')}`)")):
        st = summary[fk]
        lines.append(
            f"| {fk} | {label} | {st['n_runs']} | {fmt(st['prefill_tps_mean'])} `{st['prefill_tps_list']}` | "
            f"{fmt(st['decode_tps_mean'])} `{st['decode_tps_list']}` | `{st.get('within_arm_sha_stable')}` |"
        )
    lines.append(
        f"| **Ratio (1 / 0)** | - | - | **{fmt(summary.get('prefill_tps_ratio_1_over_0'), 4)}x** | "
        f"**{fmt(summary.get('decode_tps_ratio_1_over_0'), 4)}x** | cross-arm token_sha_equal=`{summary.get('token_sha_equal')}` |"
    )


def _render_runs_table(lines: list[str], runs: list[dict[str, Any]], kv: str = "f16") -> None:
    lines.append(
        "| Pos | Flag | Arm | Env `Q8P_MOE` | Env `Q8P_MOE_DPAS` | Banner (`moe/dpas/emb`) | "
        "Prefill tok/s | Decode tok/s | Tokens n | `tokens_sha256` | NEW_FAULTS | Status |"
    )
    lines.append("|---:|---:|---|---|---|---|---:|---:|---:|---|---:|---|")
    for r in runs:
        ae = r.get("arm_env") or {}
        b = r.get("banner") or {}
        p_tps = (r.get("prefill") or {}).get("tok_s")
        d_tps = (r.get("decode") or {}).get("tok_s")
        errs = list(r.get("banner_errors") or [])
        if r.get("returncode") != 0 or r.get("timed_out"):
            errs.append(f"rc={r.get('returncode')} timed_out={r.get('timed_out')}")
        status = "OK" if not errs and r.get("NEW_FAULTS", 0) == 0 else ("FAIL: " + "; ".join(errs) if errs else f"FAULTS={r.get('NEW_FAULTS')}")
        moe_env = ae.get("B70_LFM3_Q8P_MOE")
        dpas_env = ae.get("B70_LFM3_Q8P_MOE_DPAS")
        lines.append(
            f"| {r.get('arm_position', '-')} | {r.get('flag')} | `{r.get('arm_name', '')}` | "
            f"`{'UNSET' if moe_env is None else moe_env}` | `{'UNSET' if dpas_env is None else dpas_env}` | "
            f"`{b.get('q8p_moe')}/{b.get('dpas')}/{b.get('q8p_emb')}` | {fmt(p_tps)} | {fmt(d_tps)} | "
            f"{r.get('tokens_count')} | `{r.get('tokens_sha256') or 'None'}` | {r.get('NEW_FAULTS')} | {_md_escape(status)} |"
        )


def _render_abba_section_md(lines: list[str], title: str, cell: dict[str, Any]) -> None:
    s = cell["summary"]
    lines.append(f"## {title}")
    lines.append("")
    lines.append(
        f"- Mode `{cell['mode']}`, KV `{cell['kv']}`, ctx `{cell['ctx']}`, prompt `{cell['prefill_tokens_target']}` tok, "
        f"gen `{cell['gen_target']}` · ABBA `{cell['abba_order']}` · **pass=`{cell['pass']}`**"
    )
    lines.append(f"- Prompt CSV SHA-256: `{cell.get('prompt_csv_sha256')}`")
    if cell.get("golden_check"):
        gc = cell["golden_check"]
        lines.append(f"- Golden full SHA-256 gate (`{gc['golden_sha256']}`): **`{gc['pass']}`**")
    if cell.get("rollback_gate"):
        rg = cell["rollback_gate"]
        lines.append(
            f"- Prefill recovery gate: **`{rg['pass']}`** — measured `{rg['measured_prefill_recovery_ratio']}x`, "
            f"minimum `{rg['min_recovery_ratio']}x`, reference target ~4x (`{rg['target_reference_ratio']}x` raw/planar pre-fix)"
        )
    lines.append("")
    _render_arm_summary_table(lines, s)
    lines.append("")
    _render_runs_table(lines, cell["runs"])
    if cell.get("gate_errors"):
        lines.append("")
        lines.append("Gate errors: `" + "`; `".join(cell["gate_errors"]) + "`")
    lines.append("")


def _render_prof_run_md(lines: list[str], r: dict[str, Any], top_n: int) -> None:
    pv = r.get("parity_vs_unprofiled") or {}
    b = r.get("banner") or {}
    lines.append(
        f"#### Pos {r.get('arm_position')} flag={r.get('flag')} `{r.get('arm_name')}` — "
        f"banner `{b.get('q8p_moe')}/{b.get('dpas')}/{b.get('q8p_emb')}`, "
        f"SHA matches unprofiled: **`{pv.get('tokens_sha_matches_control')}`**"
    )
    lines.append("")
    lines.append(
        f"- Profile `tokens_sha256`: `{pv.get('tokens_sha256') or r.get('tokens_sha256')}` · "
        f"unprofiled control: `{pv.get('control_tokens_sha256')}` · NEW_FAULTS={r.get('NEW_FAULTS')}"
    )
    for tname in ("lfm3_prefill", "lfm3_decode"):
        tinfo = (r.get("prof") or {}).get(tname) or {}
        moe = tinfo.get("moe_ffn") or {}
        lines.append("")
        lines.append(
            f"`{tname}`: steps={tinfo.get('steps_total')}, wall={tinfo.get('wall_ms_per_step_avg')} ms/step, "
            f"**moe_ffn={moe.get('ms_per_step')} ms/step ({moe.get('pct_wall')}% wall)**"
        )
        lines.append("")
        lines.append("| Bucket | ms/step | ms/tok | %wall | lnch/step | us/lnch |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for bk in (tinfo.get("top_buckets") or [])[:top_n]:
            lines.append(
                f"| `{bk['bucket']}` | {bk['ms_per_step']:.3f} | {bk['ms_per_tok']:.4f} | "
                f"{bk['pct_wall']:.2f}% | {bk['lnch_per_step']:.1f} | {bk['us_per_lnch']:.2f} |"
            )


def render_md(result: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = result.get("meta", {})
    overall_ok = bool(result.get("overall_ok", result.get("pass", False)))
    lines.append("# LFM2.5-24B Q8P-MoE DPAS Prefill Fix — Live ABBA Benchmark Receipt")
    lines.append("")
    lines.append(f"- Status: **`{result.get('status')}`** · `overall_ok`: **`{overall_ok}`**")
    if result.get("merged_note"):
        lines.append(
            f"- GPU kernel-journal audit: **`TOTAL_NEW_GPU_FAULTS={result.get('TOTAL_NEW_GPU_FAULTS')}`** "
            "(`journalctl -k -b --no-pager` checked fail-closed before & after every run across two separate invocations; see `Merge note` below)"
        )
        lines.append(f"- **Merge note:** {_md_escape(result['merged_note'])}")
    else:
        lines.append(
            f"- GPU kernel-journal audit: **`TOTAL_NEW_GPU_FAULTS={result.get('TOTAL_NEW_GPU_FAULTS')}`** "
            "(`journalctl -k -b --no-pager` checked fail-closed before & after every run against one campaign baseline)"
        )
    lines.append(f"- Generated UTC: `{meta.get('generated_utc', result.get('generated_utc', '-'))}` · Git: `{meta.get('git_head', 'unknown')}`")
    lines.append(
        f"- Binary: `{display_path(meta.get('bin', meta.get('binary')))}` · SHA-256: `{result.get('binary_sha256') or meta.get('binary_sha256')}`"
    )
    lines.append(
        f"- Card: `{meta.get('card')}` · `ONEAPI_DEVICE_SELECTOR={meta.get('oneapi_device_selector')}` · "
        f"ctx `{meta.get('ctx')}` · KV `{meta.get('kv')}` (full 16-bit) · gen `{meta.get('gen')}`"
    )
    lines.append(
        f"- 24B prompt: exact `{meta.get('prefill_tokens', meta.get('prompt_tokens'))}` tokens from `{display_path(meta.get('prompt_source'))}` "
        f"(`sections.abba_balanced.runs[0].cmd` after `--tokens`); CSV SHA-256 `{meta.get('prompt_csv_sha256')}`"
    )
    lines.append(
        f"- Clean child-env policy: all {len(STRIP_ENV_KEYS)} benchmark env keys stripped from `os.environ` before per-arm env; "
        "`B70_LFM3_ATTN_HD64=B70_LFM3_ATTN_HD64_FA2=B70_GQA_SPLITK=B70_FA_XMX=1` pinned; "
        "default arm leaves `B70_LFM3_Q8P_MOE` and `B70_LFM3_Q8P_MOE_DPAS` **UNSET**."
    )
    lines.append(f"- Sections run: `{', '.join(meta.get('sections', []))}` · full suite: `{meta.get('full_suite')}`")
    if result.get("fatal_error"):
        lines.append(f"- Fatal error: `{_md_escape(result['fatal_error'])}`")
    lines.append("")

    prior = PRIOR_EDE9CFE6ED
    lines.append("## Comparison vs pre-fix `ede9cfe6ed` (same 2048-token prompt, Balanced `--kv f16`)")
    lines.append("")
    lines.append("| Configuration | Source | Prefill tok/s | Decode tok/s | Prefill vs prior planar dpas=0 |")
    lines.append("|---|---|---:|---:|---:|")
    p_plan = prior["planar_dpas0"]
    p_raw = prior["raw_moe_xmx1"]
    lines.append(f"| Planar Q8P `dpas=0` (pre-fix shipped default) | `ede9cfe6ed` | {p_plan['prefill_tok_s']:.2f} | {p_plan['decode_tok_s']:.2f} | 1.0000x |")
    lines.append(f"| Raw MoE `B70_MOE_XMX=1` | `ede9cfe6ed` | {p_raw['prefill_tok_s']:.2f} | {p_raw['decode_tok_s']:.2f} | {p_raw['prefill_tok_s'] / p_plan['prefill_tok_s']:.4f}x |")
    for row in result.get("comparison_vs_prior_rows", []):
        pct = row.get("prefill_vs_prior_planar_pct")
        pct_s = f"{pct:+.2f}%" if isinstance(pct, (int, float)) else f"{fmt(pct, 2)}%"
        lines.append(
            f"| {_md_escape(row['label'])} | `{row['source']}` | {fmt(row['prefill_tok_s'])} | {fmt(row['decode_tok_s'])} | "
            f"{fmt(row.get('prefill_vs_prior_planar_ratio'), 4)}x ({pct_s}) |"
        )
    lines.append("")

    secs = result.get("sections", {})
    if "bal_vs_raw" in secs:
        c = secs["bal_vs_raw"]
        _render_abba_section_md(lines, "1. `bal_vs_raw` — Balanced 24B raw (`Q8P_MOE=0`, `MOE_XMX=1`) vs shipped default (UNSET)", c)
        s = c["summary"]
        lines.append(f"Token SHA-256 stability/equality: within-arm stable=`{s['within_flag_sha_stable']}`, cross-arm equal=`{s['token_sha_equal']}` (`{', '.join(s.get('all_tokens_sha256') or [])}`).")
        lines.append("")

    if "bal_vs_rollback" in secs:
        c = secs["bal_vs_rollback"]
        _render_abba_section_md(lines, "2. `bal_vs_rollback` — Balanced 24B rollback (`Q8P_MOE_DPAS=0`) vs default (UNSET, DPAS-on)", c)

    if "lossless_parity" in secs:
        c = secs["lossless_parity"]
        _render_abba_section_md(lines, "3. `lossless_parity` — Lossless 24B strict raw oracle (`MOE=0, XMX=0`) vs default (UNSET)", c)

    if "coherence" in secs:
        coh = secs["coherence"]
        lines.append(f"## 4. `coherence` — Balanced 24B `--chat` non-degeneration smoke check (rollback `dpas=0` vs default UNSET, `gen={coh.get('gen')}` per run)")
        lines.append("")
        lines.append(f"Section pass: **`{coh['pass']}`** · ABBA `{coh.get('abba_order')}` · each case compares rollback (flag 0) vs default (flag 1). Note: short `--gen` budgets stop during thinking-model preamble and verify non-degeneration only, not task completion.")
        lines.append("")
        lines.append("| Case | Runs per arm | Text similarity (mean / min pair) | `token_sha_equal` | Rollback coherent | Default coherent | Pass |")
        lines.append("|---|---:|---|---|---|---|---|")
        for case in coh["cases"]:
            r0_ok = all(r["coherence_check"]["pass"] for r in case["runs"] if r["flag"] == 0)
            r1_ok = all(r["coherence_check"]["pass"] for r in case["runs"] if r["flag"] == 1)
            lines.append(
                f"| `{case['case']}` | 2 / 2 | {case['text_similarity_ratio']:.4f} / {case['text_similarity_min_pair']:.4f} | "
                f"`{case['tokens_exact_match']}` | `{r0_ok}` | `{r1_ok}` | **`{case['pass']}`** |"
            )
        lines.append("")
        for case in coh["cases"]:
            lines.append(f"### `{case['case']}` runs")
            lines.append("")
            _render_runs_table(lines, case["runs"])
            for r in case["runs"]:
                txt = (r.get("text") or "<no TEXT>").strip().replace("\n", " ")
                if len(txt) > 320:
                    txt = txt[:320] + "..."
                lines.append(f"- `{r['tag']}` text (`{r['coherence_check']['reason']}`): {_md_escape(txt)}")
            lines.append("")
        if coh.get("errors"):
            lines.append(f"Errors: `{'; '.join(coh['errors'])}`")
            lines.append("")

    if "prof" in secs:
        pr = secs["prof"]
        lines.append("## 5. `prof` — `B70_PROF=1` top `lfm3_prefill` / `lfm3_decode` buckets (`moe_ffn` focus)")
        lines.append("")
        lines.append(
            f"Section pass: **`{pr['pass']}`** · unprofiled SHA controls: `{pr.get('controls_source')}` · {pr.get('prof_speed_note')}"
        )
        msum = pr.get("moe_ffn_summary") or {}
        msp = pr.get("moe_ffn_ms_speedup_raw_over_default") or {}
        for tname in ("lfm3_prefill", "lfm3_decode"):
            if tname in msum:
                lines.append(
                    f"- `{tname}` `moe_ffn`: raw `{msum[tname]['raw']['ms_per_step_mean']} ms/step` "
                    f"({msum[tname]['raw']['pct_wall_mean']}% wall) vs default `{msum[tname]['default']['ms_per_step_mean']} ms/step` "
                    f"({msum[tname]['default']['pct_wall_mean']}% wall) · raw/default ratio `{msp.get(tname)}x`"
                )
        lines.append("")
        for r in pr.get("unprofiled_controls", []):
            lines.append(f"- Fresh unprofiled control `{r['tag']}`: prefill `{fmt((r.get('prefill') or {}).get('tok_s'))}` tok/s, SHA `{r.get('tokens_sha256')}`")
        if pr.get("unprofiled_controls"):
            lines.append("")
        for r in pr.get("runs", []):
            _render_prof_run_md(lines, r, int(pr.get("top_n", 20)))
            lines.append("")
        if pr.get("errors"):
            lines.append("Errors: `" + "`; `".join(pr["errors"]) + "`")
            lines.append("")

    if "sanity_26b" in secs:
        s26 = secs["sanity_26b"]
        lines.append("## 6. `sanity_26b` — `LFM2.5-2.6B-Q8_0` Lossless & Balanced default (UNSET)")
        lines.append("")
        if s26.get("skipped"):
            lines.append(f"- **SKIPPED**: {_md_escape(s26.get('skip_reason'))}")
            lines.append("")
        else:
            lines.append(f"- Section pass: **`{s26['pass']}`** · golden SHA-256 prefix `{s26.get('golden_sha_prefix')}` · prompt `{s26.get('prefill_tokens')}` tok")
            lines.append("")
            for mode in ("lossless", "balanced"):
                cell = s26.get("modes", {}).get(mode)
                if cell:
                    _render_abba_section_md(lines, f"`sanity_26b` `{mode}` (dense banners all `off`)", cell)
        if s26.get("errors"):
            lines.append(f"Errors: `{'; '.join(s26['errors'])}`")
            lines.append("")

    text = "\n".join(lines) + "\n"
    # Defense in depth: never emit /home/<user> paths in Markdown receipts.
    text = _HOME_PATH_RE.sub("$HOME", text)
    return text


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


# ---------------------------------------------------------------------------
# CLI & orchestration
# ---------------------------------------------------------------------------


def parse_sections(raw: str) -> list[str]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --sections")
    if "all" in parts:
        return list(SECTION_CHOICES)
    unknown = [p for p in parts if p not in SECTION_CHOICES]
    if unknown:
        raise ValueError(
            f"Unknown --sections entries {unknown}; allowed: {', '.join((*SECTION_CHOICES, 'all'))}"
        )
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
        description="LFM2.5 Balanced Q8P-MoE DPAS prefill-fix live ABBA benchmark & receipt generator (Card 0 default).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sections",
        "--section",
        dest="sections",
        default="all",
        help=f"Comma-separated sections to run ({', '.join(SECTION_CHOICES)}, all)",
    )
    parser.add_argument("--bin", "--binary", dest="bin", default=DEFAULT_BIN, help="Path to b70_engine")
    parser.add_argument("--model-24b", default=DEFAULT_MODEL_24B)
    parser.add_argument("--model-26b", default=DEFAULT_MODEL_26B)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--kv", default="f16", choices=("f16",))
    parser.add_argument("--gen", type=int, default=64)
    parser.add_argument("--prefill-tokens", type=int, default=DEFAULT_PREFILL_TOKENS)
    parser.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", default=DEFAULT_OUT_MD)
    parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--prompt-source", default=DEFAULT_PROMPT_SOURCE)
    parser.add_argument("--wave1-source", default=DEFAULT_WAVE1_SOURCE)
    parser.add_argument("--timeout-s", "--timeout", dest="timeout_s", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--fault-poll-s", type=float, default=15.0)
    parser.add_argument("--coherence-gen", type=int, default=96)
    parser.add_argument("--coherence-cases", default="prose,code")
    parser.add_argument("--prof-top-n", type=int, default=20)
    parser.add_argument(
        "--min-recovery-ratio",
        type=float,
        default=DEFAULT_MIN_RECOVERY_RATIO,
        help="Minimum bal_vs_rollback prefill recovery ratio default/rollback (target ~4x)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU self-tests (0 GPU, 0 subprocess, 0 model files) and exit",
    )
    return parser


def build_prior_rows(secs: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    prior_planar_p = PRIOR_EDE9CFE6ED["planar_dpas0"]["prefill_tok_s"]
    for sec, a0, a1 in (
        ("bal_vs_raw", (0, "raw (arm 0)"), (1, "default UNSET (arm 1)")),
        ("bal_vs_rollback", (0, "rollback dpas=0 (arm 0)"), (1, "default UNSET dpas=on (arm 1)")),
    ):
        cell = secs.get(sec)
        if not cell:
            continue
        s = cell.get("summary") or {}
        for flag, label in (a0, a1):
            st = s.get(f"flag{flag}") or {}
            p_tps = st.get("prefill_tps_mean")
            rows.append(
                {
                    "label": label,
                    "source": sec,
                    "prefill_tok_s": p_tps,
                    "decode_tok_s": st.get("decode_tps_mean"),
                    "prefill_vs_prior_planar_ratio": _ratio_or_none(p_tps, prior_planar_p),
                    "prefill_vs_prior_planar_pct": (
                        round((_ratio_or_none(p_tps, prior_planar_p) - 1.0) * 100.0, 2)
                        if _ratio_or_none(p_tps, prior_planar_p) is not None
                        else None
                    ),
                }
            )
    return rows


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
        sections = parse_sections(args.sections)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    for fname, val in (("timeout-s", args.timeout_s), ("fault-poll-s", args.fault_poll_s)):
        if not (math.isfinite(val) and val > 0.0):
            parser.error(f"--{fname} must be finite and > 0, got {val!r}")
    for fname, val in (("gen", args.gen), ("prefill-tokens", args.prefill_tokens), ("coherence-gen", args.coherence_gen)):
        if int(val) <= 0:
            parser.error(f"--{fname} must be > 0, got {val!r}")
    if args.prefill_tokens > DEFAULT_PREFILL_TOKENS:
        parser.error(f"--prefill-tokens must be <= {DEFAULT_PREFILL_TOKENS} (exact reference prompt length)")
    if not (math.isfinite(args.min_recovery_ratio) and args.min_recovery_ratio > 0.0):
        parser.error("--min-recovery-ratio must be finite and > 0")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    out_json = resolve_repo_path(args.out_json)
    out_md = resolve_repo_path(args.out_md)
    log_dir = resolve_repo_path(args.log_dir) if not Path(args.log_dir).is_absolute() else Path(args.log_dir)
    prompt_path = resolve_repo_path(args.prompt_source)
    binary_path = resolve_repo_path(args.bin)

    needs_24b = any(s in sections for s in ("bal_vs_raw", "bal_vs_rollback", "lossless_parity", "coherence", "prof"))
    prompt_ids_full: list[int] = []
    binary_sha256 = ""

    result: dict[str, Any] = {
        "title": "LFM2.5 Balanced Q8P-MoE DPAS prefill-fix live ABBA benchmark",
        "status": "RUNNING",
        "overall_ok": False,
        "pass": False,
        "TOTAL_NEW_GPU_FAULTS": 0,
        "fatal_error": None,
        "binary_sha256": None,
        "comparison_vs_prior_rows": [],
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "bin": display_path(binary_path),
            "binary": display_path(binary_path),
            "binary_sha256": None,
            "card": args.card,
            "oneapi_device_selector": f"level_zero:{args.card}",
            "ctx": args.ctx,
            "kv": args.kv,
            "gen": args.gen,
            "prefill_tokens": args.prefill_tokens,
            "model_24b": args.model_24b,
            "model_26b": args.model_26b,
            "prompt_source": display_path(prompt_path),
            "wave1_source": display_path(resolve_repo_path(args.wave1_source)),
            "sections": sections,
            "full_suite": sections == list(SECTION_CHOICES),
            "env_strip_keys": list(STRIP_ENV_KEYS),
            "baseline_pins": baseline_pins(args.card),
            "default_arm_unset_keys": ["B70_LFM3_Q8P_MOE", "B70_LFM3_Q8P_MOE_DPAS", "B70_LFM3_Q8P_EMB", "B70_MOE_XMX"],
            "git_head": git_head(),
        },
        "sections": {},
    }

    exit_code = 0
    try:
        if not binary_path.is_file():
            raise RuntimeError(f"Binary not found: {display_path(binary_path)}")
        binary_sha256 = sha256_file(binary_path)
        result["binary_sha256"] = binary_sha256
        result["meta"]["binary_sha256"] = binary_sha256

        if needs_24b and not Path(args.model_24b).is_file():
            raise RuntimeError(f"Model 24B not found: {args.model_24b}")

        # Load and validate the exact reference prompt BEFORE touching the GPU.
        prompt_ids_full = load_reference_prompt(
            prompt_path, section="abba_balanced", expected_n=DEFAULT_PREFILL_TOKENS
        )
        prompt_ids = prompt_ids_full[: args.prefill_tokens]
        result["meta"]["prompt_csv_sha256"] = hashlib.sha256(
            ",".join(str(t) for t in prompt_ids_full).encode("utf-8")
        ).hexdigest()

        # Fail-closed single continuous baseline journal probe before touching GPU; never re-baselined mid-run.
        base_hits = get_campaign_journal_baseline()
        print(f"[preflight] campaign journal fault baseline count this boot: {len(base_hits)}", flush=True)

        for sec in sections:
            check_stop_signal()
            print(f"[section] starting {sec}", flush=True)
            if sec in ("bal_vs_raw", "bal_vs_rollback"):
                cell = run_abba_cell(
                    section=sec,
                    label=sec,
                    binary=str(binary_path),
                    model=args.model_24b,
                    card=args.card,
                    ctx=args.ctx,
                    kv=args.kv,
                    mode="balanced",
                    prompt_ids=prompt_ids,
                    gen=args.gen,
                    timeout_s=args.timeout_s,
                    fault_poll_s=args.fault_poll_s,
                    log_dir=log_dir,
                    arms=balanced_arms(sec),
                    has_moe=True,
                    require_token_sha_equal=False,
                    min_recovery_ratio=args.min_recovery_ratio if sec == "bal_vs_rollback" else None,
                )
                result["sections"][sec] = cell
            elif sec == "lossless_parity":
                cell = run_abba_cell(
                    section=sec,
                    label=sec,
                    binary=str(binary_path),
                    model=args.model_24b,
                    card=args.card,
                    ctx=args.ctx,
                    kv=args.kv,
                    mode="lossless",
                    prompt_ids=prompt_ids,
                    gen=args.gen,
                    timeout_s=args.timeout_s,
                    fault_poll_s=args.fault_poll_s,
                    log_dir=log_dir,
                    arms=lossless_parity_arms(),
                    has_moe=True,
                    require_token_sha_equal=True,
                    golden_sha=GOLDEN_24B_LOSSLESS_SHA256,
                )
                result["sections"][sec] = cell
            elif sec == "coherence":
                result["sections"][sec] = run_coherence_section(args, log_dir)
            elif sec == "prof":
                result["sections"][sec] = run_prof_section(
                    args,
                    log_dir,
                    prompt_ids,
                    control_by_flag=build_prof_control_by_flag(result["sections"].get("bal_vs_raw")),
                    unprofiled_source_section=result["sections"].get("bal_vs_raw"),
                )
            elif sec == "sanity_26b":
                result["sections"][sec] = run_sanity_26b(args, log_dir)

            sec_obj = result["sections"][sec]
            if not sec_obj.get("pass"):
                exit_code = 1
            result["comparison_vs_prior_rows"] = build_prior_rows(result["sections"])
            result["TOTAL_NEW_GPU_FAULTS"] = _CAMPAIGN_STATE["total_new_gpu_faults"]
            result["status"] = "PARTIAL_RUNNING" if sec != sections[-1] else "COMPLETE"
            result["overall_ok"] = False if result["status"] == "PARTIAL_RUNNING" else (
                exit_code == 0 and result["TOTAL_NEW_GPU_FAULTS"] == 0
            )
            result["pass"] = result["overall_ok"]
            print(f"[section] finished {sec}: pass={sec_obj.get('pass')}", flush=True)
            write_outputs(result, out_json, out_md)

        check_stop_signal()
        result["overall_ok"] = bool(
            exit_code == 0
            and result["TOTAL_NEW_GPU_FAULTS"] == 0
            and all(bool(s.get("pass")) for s in result["sections"].values())
        )
        result["pass"] = result["overall_ok"]
        result["status"] = "PASS" if result["overall_ok"] else "FAIL"
    except InterruptedSignal as exc:
        _CAMPAIGN_STATE["interrupted"] = exc.signum
        result["meta"]["interrupted"] = exc.signum
        result["status"] = "INTERRUPTED"
        result["overall_ok"] = False
        result["pass"] = False
        exit_code = 128 + exc.signum
        cleanup_all_procs()
    except (GpuFaultError, JournalCheckError) as exc:
        is_fault = isinstance(exc, GpuFaultError)
        result["fatal_error"] = f"{'GPU FAULT' if is_fault else 'JOURNAL'} ABORT: {exc}"
        result["status"] = "ABORTED_GPU_FAULT" if is_fault else "ABORTED_JOURNAL_ERROR"
        result["overall_ok"] = False
        result["pass"] = False
        exit_code = 2
        cleanup_all_procs()
        print(f"FATAL: {result['fatal_error']}", flush=True)
    except Exception as exc:
        result["fatal_error"] = f"{type(exc).__name__}: {exc}"
        result["status"] = "ERROR"
        result["overall_ok"] = False
        result["pass"] = False
        exit_code = 1
        cleanup_all_procs()
        print(f"ERROR: {result['fatal_error']}", flush=True)
    finally:
        cleanup_all_procs()
        result["comparison_vs_prior_rows"] = build_prior_rows(result["sections"])
        result["TOTAL_NEW_GPU_FAULTS"] = _CAMPAIGN_STATE["total_new_gpu_faults"]
        result["meta"]["total_new_gpu_faults"] = result["TOTAL_NEW_GPU_FAULTS"]
        if result["status"] in ("RUNNING", "COMPLETE", "PARTIAL_RUNNING"):
            result["overall_ok"] = bool(
                exit_code == 0
                and result["fatal_error"] is None
                and result["sections"]
                and all(bool(s.get("pass")) for s in result["sections"].values())
                and result["TOTAL_NEW_GPU_FAULTS"] == 0
            )
            result["pass"] = result["overall_ok"]
            result["status"] = "PASS" if result["overall_ok"] else "FAIL"
        write_outputs(result, out_json, out_md)

    print(f"TOTAL_NEW_GPU_FAULTS={result['TOTAL_NEW_GPU_FAULTS']}", flush=True)
    print(
        f"STATUS={result['status']} OVERALL_OK={result['overall_ok']} OUT_JSON={display_path(out_json)} OUT_MD={display_path(out_md)}",
        flush=True,
    )
    return exit_code


# ---------------------------------------------------------------------------
# Pure-CPU self-test: 0 GPU, 0 subprocess, 0 model files
# ---------------------------------------------------------------------------


class _FakeEngineProc:
    """In-memory stand-in for subprocess.Popen used only inside run_self_test."""

    instances: list["_FakeEngineProc"] = []

    def __init__(
        self,
        cmd: list[str],
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        env: dict[str, str] | None = None,
        *,
        out_text: str = "",
        err_text: str = "",
        exit_after_polls: int = 1,
        stubborn: bool = False,
    ) -> None:
        self.cmd = list(cmd)
        self.stdin = None
        self.stdout = None
        self.stderr = None
        self.env = dict(env or {})
        self.pid = 9000 + len(_FakeEngineProc.instances)
        self.returncode: int | None = None
        self._polls = 0
        self._exit_after = exit_after_polls
        self._stubborn = stubborn
        self.terminated = False
        self.killed = False
        self._wait_calls = 0
        if stdout is not None:
            stdout.write(out_text.encode("utf-8"))
            stdout.flush()
        if stderr is not None:
            stderr.write(err_text.encode("utf-8"))
            stderr.flush()
        _FakeEngineProc.instances.append(self)

    def poll(self) -> int | None:
        self._polls += 1
        if self.terminated or self.killed or self._polls >= self._exit_after:
            if self.returncode is None:
                self.returncode = 0
            return self.returncode
        return None

    def terminate(self) -> None:
        self.terminated = True
        if not self._stubborn:
            self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self._wait_calls += 1
        if self._stubborn and not self.killed and self._wait_calls == 1:
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        if self.returncode is None:
            self.returncode = -15 if self.terminated else 0
        return self.returncode


class _FakeClock:
    def __init__(self, start: float = 1000.0, step: float = 1.0) -> None:
        self.t = start
        self.step = step

    def __call__(self) -> float:
        v = self.t
        self.t += self.step
        return v


def _selftest_engine_text(
    *,
    moe: str = "on",
    dpas: str = "on",
    emb: str = "off",
    kv: str = "f16",
    p_n: int = 2048,
    p_tps: float = 2900.0,
    d_n: int = 64,
    d_tps: float = 130.0,
    tokens: list[int] | None = None,
    text: str = "Public libraries share practical knowledge and adapt calmly to new reading tools across generations of curious readers.",
    extra_stdout_after_text: str = "",
    with_banner: bool = True,
) -> tuple[str, str]:
    toks = tokens if tokens is not None else [100 + (i % 47) for i in range(d_n)]
    tok_csv = ",".join(str(t) for t in toks)
    p_ms = round(p_n * 1000.0 / p_tps, 2) if p_tps > 0 else 0.0
    d_ms = round(d_n * 1000.0 / d_tps, 2) if d_tps > 0 else 0.0
    stdout = (
        f"VRAM = 23.80 GiB\n"
        f"PREFILL {p_n} tok in {p_ms:.2f} ms ({p_tps:.2f} tok/s)\n"
        f"DECODE {d_n} tok in {d_ms:.2f} ms ({d_tps:.2f} tok/s)\n"
        f"TOKENS {tok_csv}\n"
        f"TEXT {text}\n{extra_stdout_after_text}"
    )
    stderr = (
        f"[LFM3] effective config kv={kv} ctx=8192\n"
        + (
            f"[LFM3] q8p_moe={moe} dpas={dpas} q8p_emb={emb} repacked_experts=192 tied_emb_q8p=0 scratch=12345\n"
            if with_banner
            else ""
        )
    )
    return stdout, stderr


def _selftest_prof_text(moe_pref_ms: float = 300.0, wall_pref_ms: float = 350.0, include_moe: bool = True) -> str:
    pct = round(100.0 * moe_pref_ms / wall_pref_ms, 2)
    moe_line = f"[B70_PROF:lfm3_prefill] moe_ffn {moe_pref_ms:.4f} 1.4650 {pct:.2f}% 38.0000 7894.74 0.0\n" if include_moe else ""
    return (
        f"[B70_PROF:lfm3_prefill] steps=2048 tokens=2048 wall={wall_pref_ms:.2f} ms/step gpu_busy={wall_pref_ms - 10:.2f} ms/step gpu_span={wall_pref_ms - 5:.2f} ms/step\n"
        + moe_line
        + "[B70_PROF:lfm3_prefill] attention 4.2000 0.0021 1.20% 10.0000 420.00 0.0\n"
        + "[B70_PROF:lfm3_decode] steps=64 tokens=64 wall=18.50 ms/step gpu_busy=17.00 ms/step gpu_span=17.50 ms/step\n"
        + ("[B70_PROF:lfm3_decode] moe_ffn 3.6000 3.6000 19.46% 38.0000 94.74 0.0\n" if include_moe else "")
        + "[B70_PROF:lfm3_decode] shortconv 4.5000 4.5000 24.32% 30.0000 150.00 0.0\n"
    )


def run_self_test() -> int:
    """CPU-only self-test: guards subprocess.run/Popen/os.killpg and never touches GPU or model files."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: Any, detail: str = "") -> None:
        checks.append((name, bool(cond), str(detail)))

    saved_state = dict(_CAMPAIGN_STATE)
    saved_stop = globals()["_STOP_SIGNAL"]
    saved_run_fresh = globals()["run_fresh_process"]

    outer_guards = [
        mock.patch.object(subprocess, "run", side_effect=AssertionError("subprocess.run forbidden in self-test")),
        mock.patch.object(subprocess, "Popen", side_effect=AssertionError("subprocess.Popen forbidden in self-test")),
        mock.patch.object(os, "killpg", side_effect=AssertionError("os.killpg forbidden in self-test")),
    ]
    for g in outer_guards:
        g.start()

    try:
        with tempfile.TemporaryDirectory(prefix="lfm25-715-cpu-selftest-") as td_s:
            td = Path(td_s)

            # ---- 1. Env stripping, default-unset semantics, clean baseline pins ----
            dirty_env = {k: f"dirty_{i}" for i, k in enumerate(STRIP_ENV_KEYS)}
            dirty_env["ONEAPI_DEVICE_SELECTOR"] = "opencl:99"
            with mock.patch.dict(os.environ, dirty_env, clear=False):
                os_before = dict(os.environ)
                edef = make_env({}, card=0)
                check(
                    "env_default_q8p_moe_unset",
                    "B70_LFM3_Q8P_MOE" not in edef and "B70_LFM3_Q8P_MOE_DPAS" not in edef,
                    edef.get("B70_LFM3_Q8P_MOE"),
                )
                check(
                    "env_default_q8p_emb_and_moe_xmx_unset",
                    all(k not in edef for k in ("B70_LFM3_Q8P_EMB", "B70_MOE_XMX", "B70_XMX_PREFILL")),
                )
                check("env_prof_stripped_by_default", "B70_PROF" not in edef)
                check(
                    "env_clean_baseline_attn_pins",
                    all(edef[k] == "1" for k in ("B70_LFM3_ATTN_HD64", "B70_LFM3_ATTN_HD64_FA2", "B70_GQA_SPLITK", "B70_FA_XMX")),
                )
                check("env_oneapi_selector_card0", edef["ONEAPI_DEVICE_SELECTOR"] == "level_zero:0")
                check("env_os_environ_not_mutated", dict(os.environ) == os_before)

                ecard3 = make_env({}, card=3, prof=True)
                check("env_card3_selector_and_prof", ecard3["ONEAPI_DEVICE_SELECTOR"] == "level_zero:3" and ecard3["B70_PROF"] == "1")
                check(
                    "env_prof_true_still_leaves_default_q8p_unset",
                    "B70_LFM3_Q8P_MOE" not in ecard3 and "B70_LFM3_Q8P_MOE_DPAS" not in ecard3,
                )
                epin = make_env({}, extra_env={"B70_LFM3_ATTN_HD64": "0", "B70_FA_XMX": "0"})
                check("env_baseline_pins_win_over_extra", epin["B70_LFM3_ATTN_HD64"] == "1" and epin["B70_FA_XMX"] == "1")

            eraw = make_env(balanced_arms("bal_vs_raw")[0]["env"], card=0)
            check("env_raw_arm_exact", eraw.get("B70_LFM3_Q8P_MOE") == "0" and eraw.get("B70_MOE_XMX") == "1" and "B70_LFM3_Q8P_MOE_DPAS" not in eraw)
            eroll = make_env(balanced_arms("bal_vs_rollback")[0]["env"], card=0)
            check("env_rollback_arm_exact", eroll.get("B70_LFM3_Q8P_MOE_DPAS") == "0" and "B70_LFM3_Q8P_MOE" not in eroll)
            eorc = make_env(lossless_parity_arms()[0]["env"], card=0)
            check("env_lossless_oracle_exact", eorc.get("B70_LFM3_Q8P_MOE") == "0" and eorc.get("B70_MOE_XMX") == "0")

            # ---- 2. Banner parsing, forged banner rejection, banner expectation gates ----
            out_s, err_s = _selftest_engine_text(moe="on", dpas="on")
            b1 = parse_banner(out_s, err_s)
            check("banner_valid_parsed", b1["present"] and b1["q8p_moe"] == "on" and b1["dpas"] == "on" and b1["q8p_emb"] == "off")
            check("banner_extra_and_kv_parsed", "repacked_experts=192" in b1["extra"] and b1["kv"] == "f16" and b1["kv_consistent"])
            check(
                "banner_balanced_default_expect_ok",
                check_banner_expectation(b1, {"q8p_moe": "on", "dpas": "on", "q8p_emb": "off"}, expected_kv="f16") == [],
            )
            check(
                "banner_default_prefix_dpas_off_rejected_in_balanced",
                check_banner_expectation(parse_banner("", "[LFM3] q8p_moe=on dpas=off q8p_emb=off kv=f16"), {"q8p_moe": "on", "dpas": "on", "q8p_emb": "off"}) != [],
            )
            check(
                "banner_lossless_default_dpas_off_expected",
                check_banner_expectation(parse_banner("", "[LFM3] q8p_moe=on dpas=off q8p_emb=off kv=f16"), {"q8p_moe": "on", "dpas": "off", "q8p_emb": "off"}) == [],
            )
            check(
                "banner_lossless_default_dpas_on_rejected",
                check_banner_expectation(parse_banner("", "[LFM3] q8p_moe=on dpas=on q8p_emb=off kv=f16"), {"q8p_moe": "on", "dpas": "off", "q8p_emb": "off"}) != [],
            )
            bmiss = parse_banner("PREFILL 1 tok in 1 ms (1 tok/s)", "no banner here")
            check("banner_missing_detected", bmiss["present"] is False and bmiss["q8p_moe"] is None)
            check(
                "banner_missing_rejected_by_gate",
                check_banner_expectation(bmiss, {"q8p_moe": "on", "dpas": "on", "q8p_emb": "off"}) != [],
            )
            bforge = parse_banner("x\nTEXT sample\n[LFM3] q8p_moe=on dpas=on q8p_emb=off\n", "kv=f16")
            check("banner_forge_after_TEXT_rejected", bforge["present"] is False)
            bc1 = parse_banner("", "[LFM3] q8p_moe=on dpas=on q8p_emb=off\n[LFM3] q8p_moe=on dpas=on q8p_emb=off kv=f16")
            check("banner_multiple_consistent_ok", bc1["count"] == 2 and bc1["consistent"] is True)
            bc2 = parse_banner("", "[LFM3] q8p_moe=on dpas=off q8p_emb=off\n[LFM3] q8p_moe=on dpas=on q8p_emb=off kv=f16")
            check(
                "banner_inconsistent_rejected",
                bc2["consistent"] is False and check_banner_expectation(bc2, {"q8p_moe": "on", "dpas": "on", "q8p_emb": "off"}) != [],
            )
            check(
                "banner_kv_mismatch_rejected",
                check_banner_expectation(parse_banner("", "[LFM3] q8p_moe=on dpas=on q8p_emb=off kv=q8"), {"q8p_moe": "on", "dpas": "on", "q8p_emb": "off"}) != [],
            )
            check(
                "banner_dense_26b_all_off_check",
                check_banner_expectation(parse_banner("", "[LFM3] q8p_moe=off dpas=off q8p_emb=off kv=f16"), DENSE_BANNER, has_moe=False) == []
                and check_banner_expectation(parse_banner("", "[LFM3] q8p_moe=on dpas=off q8p_emb=off kv=f16"), DENSE_BANNER, has_moe=False) != [],
            )

            # ---- 3. Engine output parsing & metric forgery protection ----
            p = parse_engine_output(out_s + "PREFILL 999 tok in 1.0 ms (99999.0 tok/s)\n", err_s)
            check("parse_prefill_decode_exact", p["prefill"]["n"] == 2048 and p["decode"]["n"] == 64 and p["prefill"]["tok_s"] == 2900.0)
            check("parse_tokens_count_and_sha", p["tokens_count"] == 64 and p["tokens_sha256"] == sha256_tokens(p["tokens"]) and _is_full_sha256(p["tokens_sha256"]))
            check("parse_vram_and_text", p["vram_gib"] == 23.8 and isinstance(p["text"], str) and "Public libraries" in p["text"])
            check("sha256_tokens_matches_hashlib", sha256_tokens([1, 2, 3]) == hashlib.sha256(b"1,2,3").hexdigest())

            # ---- 4. Journal fault regex, Counter delta, fail-closed journal reader ----
            fault_samples = [
                "xe 0000:43:00.0 GPU HANG in ring",
                "kernel page fault at addr",
                "Engine reset requested",
                "xe 0000:43:00.0: gt fault occurred",
                "Engine memory CAT error [18]",
                "job Timedout after 10s",
                "Fault response: Unsuccessful -EFAULT",
                "coredump created for device",
            ]
            check("journal_fault_re_all_signatures", all(JOURNAL_FAULT_RE.search(s) for s in fault_samples))
            check("journal_fault_re_case_insensitive", bool(JOURNAL_FAULT_RE.search("fault response: unsuccessful")) and bool(JOURNAL_FAULT_RE.search("gpu hang")))
            check(
                "journal_fault_re_no_benign_false_positive",
                not any(JOURNAL_FAULT_RE.search(s) for s in ("xe 0000:43:00.0: drm registered cleanly", "usb device hung up audio stream", "prefill complete")),
            )
            check(
                "journal_diff_multiset_counter",
                diff_fault_hits(["F", "F"], ["F", "F", "F"]) == ["F"] and diff_fault_hits(["A"], ["A"]) == [],
            )

            def fake_completed(rc: int, out: str, err: str = "") -> Any:
                return argparse.Namespace(returncode=rc, stdout=out, stderr=err)

            for name, ret_or_exc in (
                ("journal_fail_nonzero_rc", fake_completed(1, "line\n", "denied")),
                ("journal_fail_empty_stdout", fake_completed(0, "", "")),
                ("journal_fail_only_marker", fake_completed(0, "-- No entries --\n", "")),
                ("journal_fail_oserror", OSError("journalctl missing")),
                ("journal_fail_timeout", subprocess.TimeoutExpired("journalctl", 60)),
            ):
                run_patch = (
                    {"side_effect": ret_or_exc}
                    if isinstance(ret_or_exc, BaseException)
                    else {"return_value": ret_or_exc}
                )
                with mock.patch.object(subprocess, "run", **run_patch):
                    raised = False
                    try:
                        read_kernel_journal()
                    except JournalCheckError:
                        raised = True
                    check(name, raised)

            with mock.patch.object(subprocess, "run", return_value=fake_completed(0, "normal boot line\nxe page fault line\n")):
                check("journal_reader_valid_output_returns_lines", len(read_kernel_journal()) == 2 and len(journal_fault_hits()) == 1)

            # ---- 5. run_fresh_process before/after fault checks, timeout, graceful termination ----
            _CAMPAIGN_STATE["journal_baseline_hits"] = ["BASE_FAULT"]
            _CAMPAIGN_STATE["journal_baseline_count"] = 1
            _CAMPAIGN_STATE["total_new_gpu_faults"] = 0

            good_stdout, good_stderr = _selftest_engine_text()

            class _ProcFactory:
                def __init__(self, out_text: str, err_text: str, **kw: Any) -> None:
                    self.out_text = out_text
                    self.err_text = err_text
                    self.kw = kw
                    self.made: list[_FakeEngineProc] = []

                def __call__(self, cmd: list[str], **popen_kw: Any) -> _FakeEngineProc:
                    p = _FakeEngineProc(cmd, stdout=popen_kw.get("stdout"), stderr=popen_kw.get("stderr"), env=popen_kw.get("env"), out_text=self.out_text, err_text=self.err_text, **self.kw)
                    self.made.append(p)
                    return p

            with mock.patch.object(subprocess, "Popen", side_effect=AssertionError("must not spawn on pre-run fault")):
                with mock.patch.object(sys.modules[__name__], "journal_fault_hits", return_value=["BASE_FAULT", "NEW_PRE_FAULT"]):
                    pre_aborted = False
                    try:
                        run_fresh_process(cmd=["fake"], env=make_env(), tag="pre_fault", log_dir=td / "j1", timeout_s=180.0, fault_poll_s=15.0)
                    except GpuFaultError:
                        pre_aborted = True
                    check("fresh_process_pre_run_fault_aborts_before_spawn", pre_aborted and _CAMPAIGN_STATE["total_new_gpu_faults"] == 1)

            seq = [["BASE_FAULT"], ["BASE_FAULT", "Fault response: boom"]]
            jcalls = {"n": 0}

            def jf_seq() -> list[str]:
                i = min(jcalls["n"], len(seq) - 1)
                jcalls["n"] += 1
                return list(seq[i])

            pf = _ProcFactory(good_stdout, good_stderr)
            with mock.patch.object(subprocess, "Popen", pf), mock.patch.object(sys.modules[__name__], "journal_fault_hits", jf_seq):
                post_aborted = False
                try:
                    run_fresh_process(cmd=["fake"], env=make_env(), tag="post_fault", log_dir=td / "j2", timeout_s=180.0, fault_poll_s=15.0)
                except GpuFaultError:
                    post_aborted = True
                check("fresh_process_post_run_new_fault_aborts", post_aborted and jcalls["n"] >= 2 and len(pf.made) == 1)

            jf_calls2 = {"n": 0}

            def jf_unreadable_after() -> list[str]:
                jf_calls2["n"] += 1
                if jf_calls2["n"] == 1:
                    return ["BASE_FAULT"]
                raise JournalCheckError("journal became unreadable after run")

            pf2 = _ProcFactory(good_stdout, good_stderr)
            with mock.patch.object(subprocess, "Popen", pf2), mock.patch.object(sys.modules[__name__], "journal_fault_hits", jf_unreadable_after):
                unreadable_raised = False
                try:
                    run_fresh_process(cmd=["fake"], env=make_env(), tag="j_after_unreadable", log_dir=td / "j3", timeout_s=180.0, fault_poll_s=15.0)
                except JournalCheckError:
                    unreadable_raised = True
                check("fresh_process_after_journal_unreadable_fail_closed", unreadable_raised and jf_calls2["n"] == 2)

            # Normal clean run parses output and records UNSET keys for default arm.
            jf_clean = {"n": 0}

            def jf_ok() -> list[str]:
                jf_clean["n"] += 1
                return ["BASE_FAULT"]

            pf3 = _ProcFactory(good_stdout, good_stderr)
            with mock.patch.object(subprocess, "Popen", pf3), mock.patch.object(sys.modules[__name__], "journal_fault_hits", jf_ok):
                clean_rec = run_fresh_process(cmd=["fake"], env=make_env({}, card=2), tag="clean", log_dir=td / "j4", timeout_s=180.0, fault_poll_s=15.0)
                check("fresh_process_clean_run_parses_and_zero_faults", clean_rec["NEW_FAULTS"] == 0 and clean_rec["tokens_count"] == 64 and clean_rec["returncode"] == 0)
                check("fresh_process_records_unset_default_keys", "B70_LFM3_Q8P_MOE" in clean_rec["arm_env_unset_keys"] and clean_rec["arm_env"]["B70_LFM3_Q8P_MOE"] is None)
                check("fresh_process_records_card2_selector", clean_rec["baseline_pins"]["ONEAPI_DEVICE_SELECTOR"] == "level_zero:2")

            # Timeout path: fake child never exits, graceful terminate called, post-run journal checked, CampaignAbortError raised.
            jf_t_calls = {"n": 0}

            def jf_t_ok() -> list[str]:
                jf_t_calls["n"] += 1
                return ["BASE_FAULT"]

            pf_timeout = _ProcFactory(good_stdout, good_stderr, exit_after_polls=10**9)
            with mock.patch.object(subprocess, "Popen", pf_timeout), mock.patch.object(sys.modules[__name__], "journal_fault_hits", jf_t_ok), mock.patch("time.monotonic", _FakeClock(100.0, 5.0)), mock.patch("time.sleep", lambda _s: None):
                timeout_raised = False
                try:
                    run_fresh_process(cmd=["fake"], env=make_env(), tag="timeout_case", log_dir=td / "j5", timeout_s=10.0, fault_poll_s=1000.0)
                except CampaignAbortError as exc:
                    timeout_raised = "TIMEOUT" in str(exc)
                check("fresh_process_timeout_aborts_and_terminates_gracefully", timeout_raised and pf_timeout.made[0].terminated and not pf_timeout.made[0].killed)
                check("fresh_process_timeout_still_ran_post_journal_check", jf_t_calls["n"] >= 2)

            # Direct leader-only graceful termination tests (no os.killpg; outer guard proves it).
            coop = _FakeEngineProc(["x"], out_text="", err_text="", exit_after_polls=10**9)
            terminate_leader_graceful(coop, grace_s=5.0)
            check("graceful_leader_terminate_calls_term_not_kill", coop.terminated and not coop.killed and coop.poll() is not None)
            stubborn = _FakeEngineProc(["x"], out_text="", err_text="", exit_after_polls=10**9, stubborn=True)
            terminate_leader_graceful(stubborn, grace_s=0.01)
            check("graceful_leader_escalates_to_kill_only_after_timeout", stubborn.terminated and stubborn.killed)

            # Signal flag handling only (no cleanup inside signal context when no procs active).
            globals()["_STOP_SIGNAL"] = 0
            _handle_signal(signal.SIGTERM, None)
            sig_flag_set = globals()["_STOP_SIGNAL"] == signal.SIGTERM
            sig_raised = False
            try:
                check_stop_signal()
            except InterruptedSignal as exc:
                sig_raised = exc.signum == signal.SIGTERM
            globals()["_STOP_SIGNAL"] = 0
            check("signal_handler_sets_flag_and_check_stop_raises_outside", sig_flag_set and sig_raised)

            # ---- 6. ABBA ordering, ratio math, summarize_abba edge cases ----
            check("abba_flags_exact_0_1_1_0", tuple(ABBA_FLAGS) == (0, 1, 1, 0))

            def synth_run(flag: int, pt: float, dt: float, sha: str, n: int = 4, tag: str | None = None) -> dict[str, Any]:
                toks = [1, 2, 3, 4]
                return {
                    "tag": tag or f"f{flag}_{pt}",
                    "flag": flag,
                    "prefill": {"n": 2048, "tok_s": pt, "ms": 10.0},
                    "decode": {"n": n, "tok_s": dt, "ms": 10.0},
                    "tokens": toks[:n] if n <= 4 else [1] * n,
                    "tokens_count": n,
                    "tokens_sha256": sha,
                }

            sh_a = "a" * 64
            sh_b = "b" * 64
            r_synth = [
                synth_run(0, 100.0, 20.0, sh_a),
                synth_run(1, 200.0, 40.0, sh_a),
                synth_run(1, 220.0, 44.0, sh_a),
                synth_run(0, 110.0, 22.0, sh_a),
            ]
            ss = summarize_abba(r_synth, gen_tokens=4)
            check("ratio_math_means_exact", ss["flag0"]["prefill_tps_mean"] == 105.0 and ss["flag1"]["prefill_tps_mean"] == 210.0)
            check("ratio_math_prefill_ratio_exact", ss["prefill_tps_ratio_1_over_0"] == 2.0)
            check("ratio_math_decode_ratio_exact", ss["decode_tps_ratio_1_over_0"] == 2.0)
            check("ratio_math_token_sha_equal_true", ss["token_sha_equal"] is True and ss["within_flag_sha_stable"] is True)
            r_bad_sha = [dict(r) for r in r_synth]
            r_bad_sha[3] = dict(r_bad_sha[3], tokens_sha256=sh_b)
            ss_bad = summarize_abba(r_bad_sha, gen_tokens=4)
            check("summarize_detects_cross_arm_sha_diff", ss_bad["token_sha_equal"] is False)
            ss_incomplete = summarize_abba(r_synth[:3], gen_tokens=4)
            check("summarize_rejects_missing_4th_run", ss_incomplete["token_sha_equal"] is False and ss_incomplete["parity_errors"] != [])
            ss_bad_n = summarize_abba([synth_run(0, 100.0, 20.0, sh_a, n=3), synth_run(1, 200.0, 40.0, sh_a, n=4)], gen_tokens=4)
            check("summarize_flags_token_count_ne_gen_and_decode_n", any("tokens_count" in e or "token count" in e for e in ss_bad_n["parity_errors"]))
            ss_zero = summarize_abba([synth_run(0, 0.0, 0.0, sh_a), synth_run(1, 100.0, 10.0, sh_a)], gen_tokens=4)
            check("summarize_zero_denominator_returns_none_ratio", ss_zero["prefill_tps_ratio_1_over_0"] is None and ss_zero["decode_tps_ratio_1_over_0"] is None)

            # ---- 7. Sections filter & CLI defaults ----
            check("sections_all_order", parse_sections("all") == list(SECTION_CHOICES) and len(SECTION_CHOICES) == 6)
            check("sections_comma_dedup_canonical_order", parse_sections("prof,bal_vs_raw,prof") == ["bal_vs_raw", "prof"])
            for bad_s in ("", "nope_section"):
                try:
                    parse_sections(bad_s)
                    raised_v = False
                except ValueError:
                    raised_v = True
                check(f"sections_invalid_rejected_{bad_s or 'empty'}", raised_v)
            pd = build_parser().parse_args([])
            check(
                "cli_defaults_exact",
                pd.bin == "arcane/build/b70_engine"
                and pd.model_24b == DEFAULT_MODEL_24B
                and pd.model_26b == DEFAULT_MODEL_26B
                and pd.card == 0 and pd.ctx == 8192 and pd.kv == "f16" and pd.gen == 64
                and pd.out_json == "results/lfm25-715-prefill-dpas-fix-steve-b70s.json"
                and pd.out_md == "results/lfm25-715-prefill-dpas-fix-steve-b70s.md"
                and pd.timeout_s == 180.0 and pd.sections == "all",
            )
            pd2 = build_parser().parse_args(["--sections", "bal_vs_rollback", "--bin", "x", "--card", "1"])
            check("cli_sections_and_bin_override", pd2.sections == "bal_vs_rollback" and pd2.bin == "x" and pd2.card == 1)

            # ---- 8. Reference prompt extraction from cmd & JSON files ----
            ids2048 = [597 + (i % 100) for i in range(2048)]
            csv2048 = ",".join(str(t) for t in ids2048)
            check("extract_tokens_from_cmd_after_flag", extract_tokens_from_cmd(["b", "--mode", "balanced", "--tokens", csv2048, "--gen", "64"]) == ids2048)
            for bad_cmd in (["b", "--tokens"], ["b", "--tokens", "1,x,3"], ["b", "--gen", "64"]):
                try:
                    extract_tokens_from_cmd(bad_cmd)
                    ok_e = False
                except PromptSourceError:
                    ok_e = True
                check(f"extract_tokens_rejects_malformed_{len(bad_cmd)}_{bad_cmd[-1][:6]}", ok_e)

            ref_json = td / "ref_prompt.json"
            ref_json.write_text(json.dumps({"sections": {"abba_balanced": {"runs": [{"cmd": ["b", "--tokens", csv2048, "--gen", "64"]}]}}}), encoding="utf-8")
            check("load_reference_prompt_exact_2048", load_reference_prompt(ref_json) == ids2048)
            bad_ref = td / "bad_ref.json"
            bad_ref.write_text(json.dumps({"sections": {"abba_balanced": {"runs": [{"cmd": ["b", "--tokens", "1,2,3"]}]}}}), encoding="utf-8")
            try:
                load_reference_prompt(bad_ref)
                ref_bad_raised = False
            except PromptSourceError:
                ref_bad_raised = True
            check("load_reference_prompt_rejects_wrong_length", ref_bad_raised)

            w1_json = td / "wave1.json"
            w1_json.write_text(json.dumps({"live_bench_all": {"sections": {"sanity_26b": {"modes": {"lossless": {"runs": [{"cmd": ["b", "--tokens", csv2048]}]}}}}}}), encoding="utf-8")
            got26, why26 = load_26b_reference_prompt(w1_json)
            check("load_26b_reference_from_wave1_nested_path", got26 == ids2048 and why26 is None)
            miss26, why_miss26 = load_26b_reference_prompt(td / "does_not_exist.json")
            check("load_26b_reference_missing_gives_reason", miss26 is None and isinstance(why_miss26, str) and why_miss26)

            # ---- 9. Section-level CPU tests with fake run_fresh_process (env + banner + parity + rollback gates) ----
            fake_state: dict[str, Any] = {
                "calls": [],
                "speeds": {"raw": (2930.0, 121.4), "default": (2910.0, 130.8), "rollback": (726.65, 130.86), "oracle": (246.7, 80.0)},
                "banner_override": None,  # optional fn(kind, mode, text, env) -> (moe, dpas, emb)
                "sha_fn": None,  # optional fn(tag, kind, idx_or_call, default_sha) -> sha
                "tokens_fn": None,
                "text_fn": None,
                "include_moe_in_prof": True,
                "prof_tamper_sha_for_kind": None,
            }

            def fake_run_fresh_process(*, cmd: list[str], env: dict[str, str], tag: str, log_dir: Path, timeout_s: float, fault_poll_s: float) -> dict[str, Any]:
                assert timeout_s == 180.0 or timeout_s > 0
                log_dir.mkdir(parents=True, exist_ok=True)
                out_p = log_dir / f"{tag}.stdout.log"
                err_p = log_dir / f"{tag}.stderr.log"
                moe_e = env.get("B70_LFM3_Q8P_MOE")
                dpas_e = env.get("B70_LFM3_Q8P_MOE_DPAS")
                xmx_e = env.get("B70_MOE_XMX")
                is_dense = "2.6b" in cmd[cmd.index("--model") + 1].lower() or "26b" in tag
                is_lossless = "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "lossless"
                if moe_e == "0" and xmx_e == "0":
                    kind = "oracle"
                elif moe_e == "0":
                    kind = "raw"
                elif dpas_e == "0" and moe_e is None:
                    kind = "rollback"
                else:
                    kind = "default"

                if is_dense:
                    moe_b, dpas_b, emb_b = "off", "off", "off"
                elif is_lossless:
                    moe_b = "off" if kind == "oracle" else "on"
                    dpas_b, emb_b = "off", "off"
                elif kind == "raw":
                    moe_b, dpas_b, emb_b = "off", "off", "off"
                elif kind == "rollback":
                    moe_b, dpas_b, emb_b = "on", "off", "off"
                else:
                    moe_b, dpas_b, emb_b = "on", "on", "off"
                if fake_state["banner_override"] is not None:
                    moe_b, dpas_b, emb_b = fake_state["banner_override"](kind, is_lossless, env, (moe_b, dpas_b, emb_b))

                if "--tokens" in cmd:
                    p_n = len(cmd[cmd.index("--tokens") + 1].split(","))
                else:
                    p_n = 96
                gen_n = int(cmd[cmd.index("--gen") + 1])
                key = "rollback" if kind == "rollback" else ("raw" if kind in ("raw", "oracle") and kind != "oracle" else kind)
                sp = fake_state["speeds"].get(key, (2900.0, 130.0))
                pt, dt = (sp[0], sp[1]) if isinstance(sp, tuple) else (sp, 130.0)

                toks = [200 + (i % 53) for i in range(gen_n)]
                text = (
                    "Public libraries connect neighbors with shared stories, practical classes, and calm reading rooms. "
                    "Librarians curate trustworthy records and teach digital skills so every community can adapt with confidence. "
                    "New tools change how people search, yet careful librarians still help readers ask better questions every day."
                )
                if fake_state["text_fn"] is not None:
                    text = fake_state["text_fn"](kind, tag)
                if fake_state["tokens_fn"] is not None:
                    toks = fake_state["tokens_fn"](kind, tag, gen_n)
                out_s, err_s = _selftest_engine_text(moe=moe_b, dpas=dpas_b, emb=emb_b, p_n=p_n, p_tps=pt, d_n=gen_n, d_tps=dt, tokens=toks, text=text)
                if env.get("B70_PROF") == "1":
                    out_s = _selftest_prof_text(include_moe=fake_state["include_moe_in_prof"]) + "\n" + out_s
                out_p.write_text(out_s, encoding="utf-8")
                err_p.write_text(err_s, encoding="utf-8")
                rec: dict[str, Any] = {
                    "tag": tag,
                    "cmd": list(cmd),
                    "arm_env": {k: env.get(k) for k in AUDIT_ENV_KEYS},
                    "arm_env_unset_keys": [k for k in AUDIT_ENV_KEYS if k not in env],
                    "baseline_pins": {k: env.get(k) for k in BASELINE_PIN_KEYS},
                    "B70_PROF": env.get("B70_PROF"),
                    "B70_MOE_XMX": env.get("B70_MOE_XMX"),
                    "returncode": 0,
                    "timed_out": False,
                    "wall_s": 1.0,
                    "stdout_log": str(out_p),
                    "stderr_log": str(err_p),
                    "_stdout_path": str(out_p),
                    "_stderr_path": str(err_p),
                    "NEW_FAULTS": 0,
                }
                rec.update(parse_engine_output(out_s, err_s))
                if fake_state["sha_fn"] is not None:
                    rec["tokens_sha256"] = fake_state["sha_fn"](tag, kind, len(fake_state["calls"]), rec["tokens_sha256"])
                fake_state["calls"].append({"tag": tag, "kind": kind, "flag_env_moe": moe_e, "flag_env_dpas": dpas_e, "env": dict(env), "cmd": list(cmd)})
                return rec

            def reset_fake() -> None:
                fake_state["calls"] = []
                fake_state["speeds"] = {"raw": (2930.0, 121.4), "default": (2910.0, 130.8), "rollback": (726.65, 130.86), "oracle": (246.7, 80.0)}
                fake_state["banner_override"] = None
                fake_state["sha_fn"] = None
                fake_state["tokens_fn"] = None
                fake_state["text_fn"] = None
                fake_state["include_moe_in_prof"] = True

            globals()["run_fresh_process"] = fake_run_fresh_process
            base_bin = "/fake/repo/arcane/build/b70_engine"
            m24 = "/fake/model24.gguf"
            m26 = "/fake/model2.6b.gguf"

            # 9a. bal_vs_raw
            reset_fake()
            c_raw = run_abba_cell(
                section="bal_vs_raw", label="bal_vs_raw", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="balanced",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "c_raw", arms=balanced_arms("bal_vs_raw"), has_moe=True,
            )
            check("bal_vs_raw_abba_flag_order", [r["flag"] for r in c_raw["runs"]] == [0, 1, 1, 0])
            check("bal_vs_raw_arm_kind_sequence", [c["kind"] for c in fake_state["calls"]] == ["raw", "default", "default", "raw"])
            check("bal_vs_raw_pass_clean", c_raw["pass"] is True and c_raw["gate_errors"] == [])
            check(
                "bal_vs_raw_default_env_unset_in_every_run",
                all(c["flag_env_moe"] is None and c["flag_env_dpas"] is None for c in fake_state["calls"] if c["kind"] == "default"),
            )
            check("bal_vs_raw_ratios_reported", abs(c_raw["summary"]["prefill_tps_ratio_1_over_0"] - (2910.0 / 2930.0)) < 1e-3 and c_raw["summary"]["decode_tps_ratio_1_over_0"] is not None)
            check("bal_vs_raw_prior_comparison_uses_726_65", c_raw["prior_comparison"]["default_vs_prior_planar_dpas0"]["prior_prefill_tok_s"] == 726.65)

            reset_fake()
            def pre_fix_default_banner(kind: str, ll: bool, env: dict[str, str], default_b: tuple[str, str, str]) -> tuple[str, str, str]:
                return ("on", "off", "off") if kind == "default" and not ll else default_b

            fake_state["banner_override"] = pre_fix_default_banner
            c_prefix = run_abba_cell(
                section="bal_vs_raw", label="bal_vs_raw_prefix", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="balanced",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "c_prefix", arms=balanced_arms("bal_vs_raw"), has_moe=True,
            )
            check("bal_vs_raw_rejects_prefix_binary_default_dpas_off", c_prefix["pass"] is False and c_prefix["summary"]["arm1_name"] == "default" and any("dpas expected on" in e for e in c_prefix["gate_errors"]))

            # 9b. bal_vs_rollback + rollback gate
            reset_fake()
            fake_state["speeds"]["rollback"] = (726.65, 130.86)
            fake_state["speeds"]["default"] = (2939.15, 121.41)
            c_rb = run_abba_cell(
                section="bal_vs_rollback", label="bal_vs_rollback", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="balanced",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "c_rb", arms=balanced_arms("bal_vs_rollback"),
                has_moe=True, min_recovery_ratio=DEFAULT_MIN_RECOVERY_RATIO,
            )
            check("rollback_section_passes_4x_recovery", c_rb["pass"] is True and c_rb["rollback_gate"]["pass"] is True)
            check("rollback_prefill_recovery_ratio_math", abs(c_rb["summary"]["prefill_recovery_ratio"] - round(2939.15 / 726.65, 4)) < 1e-3)
            check("rollback_default_env_unset", all(c["flag_env_dpas"] is None for c in fake_state["calls"] if c["kind"] == "default"))
            check("rollback_vs_prior_planar_ratio_near_one", abs(c_rb["prior_comparison"]["rollback_vs_prior_planar_dpas0"]["prefill_speedup_vs_prior"] - 1.0) < 1e-3)

            reset_fake()
            fake_state["speeds"]["rollback"] = (726.65, 130.86)
            fake_state["speeds"]["default"] = (740.0, 130.9)
            c_rb_slow = run_abba_cell(
                section="bal_vs_rollback", label="bal_vs_rollback_slow", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="balanced",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "c_rb_slow", arms=balanced_arms("bal_vs_rollback"),
                has_moe=True, min_recovery_ratio=DEFAULT_MIN_RECOVERY_RATIO,
            )
            check("rollback_gate_fails_on_low_recovery_ratio", c_rb_slow["pass"] is False and c_rb_slow["rollback_gate"]["pass"] is False and c_rb_slow["rollback_gate"]["errors"])

            reset_fake()
            def bad_rollback_banner(kind: str, ll: bool, env: dict[str, str], default_b: tuple[str, str, str]) -> tuple[str, str, str]:
                return ("on", "on", "off") if kind == "rollback" else default_b

            fake_state["banner_override"] = bad_rollback_banner
            fake_state["speeds"]["rollback"] = (726.65, 130.86)
            fake_state["speeds"]["default"] = (2939.15, 121.41)
            c_rb_ban = run_abba_cell(
                section="bal_vs_rollback", label="bal_vs_rollback_badbanner", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="balanced",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "c_rb_ban", arms=balanced_arms("bal_vs_rollback"),
                has_moe=True, min_recovery_ratio=DEFAULT_MIN_RECOVERY_RATIO,
            )
            check("rollback_gate_fails_on_rollback_banner_dpas_on", c_rb_ban["pass"] is False and any("dpas expected off" in e for e in c_rb_ban["gate_errors"]))

            check_rollback_pure = check_rollback_gate({"prefill_tps_ratio_1_over_0": 3.9}, 2.0)
            check("check_rollback_gate_pure_pass", check_rollback_pure["pass"] is True and abs(check_rollback_pure["target_reference_ratio"] - round(2939.15 / 726.65, 4)) < 1e-6)

            # 9c. lossless_parity golden gate
            reset_fake()
            fake_state["sha_fn"] = lambda tag, kind, ncalls, _sha: GOLDEN_24B_LOSSLESS_SHA256
            c_ll = run_abba_cell(
                section="lossless_parity", label="lossless_parity", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="lossless",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "c_ll", arms=lossless_parity_arms(),
                has_moe=True, require_token_sha_equal=True, golden_sha=GOLDEN_24B_LOSSLESS_SHA256,
            )
            check("lossless_parity_passes_exact_golden_all4", c_ll["pass"] is True and c_ll["golden_check"]["all_match_golden"] is True)
            check("lossless_parity_default_banner_on_off_and_oracle_off_off", c_ll["runs"][0]["banner"]["q8p_moe"] == "off" and c_ll["runs"][1]["banner"]["q8p_moe"] == "on" and c_ll["runs"][1]["banner"]["dpas"] == "off")
            check("lossless_parity_default_env_q8p_unset", all(c["flag_env_moe"] is None and c["flag_env_dpas"] is None for c in fake_state["calls"] if c["kind"] == "default"))

            reset_fake()
            def one_bad_sha(tag: str, kind: str, ncalls: int, default_sha: str) -> str:
                return "0" * 64 if ncalls == 3 else GOLDEN_24B_LOSSLESS_SHA256

            fake_state["sha_fn"] = one_bad_sha
            c_ll_bad = run_abba_cell(
                section="lossless_parity", label="lossless_parity_bad", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="lossless",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "c_ll_bad", arms=lossless_parity_arms(),
                has_moe=True, require_token_sha_equal=True, golden_sha=GOLDEN_24B_LOSSLESS_SHA256,
            )
            check("lossless_parity_fails_if_one_of_4_shas_differs", c_ll_bad["pass"] is False and len(c_ll_bad["golden_check"]["errors"]) >= 1)

            reset_fake()
            def wrong_default_ll_banner(kind: str, ll: bool, env: dict[str, str], default_b: tuple[str, str, str]) -> tuple[str, str, str]:
                return ("on", "on", "off") if kind == "default" else default_b

            fake_state["banner_override"] = wrong_default_ll_banner
            fake_state["sha_fn"] = lambda tag, kind, ncalls, _sha: GOLDEN_24B_LOSSLESS_SHA256
            c_ll_dpason = run_abba_cell(
                section="lossless_parity", label="lossless_parity_dpason", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="lossless",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "c_ll_dpason", arms=lossless_parity_arms(),
                has_moe=True, require_token_sha_equal=True, golden_sha=GOLDEN_24B_LOSSLESS_SHA256,
            )
            check("lossless_default_banner_dpas_on_rejected_even_with_sha_match", c_ll_dpason["pass"] is False and any("dpas expected off" in e for e in c_ll_dpason["gate_errors"]))

            ll_short = check_lossless_sha_parity([c_ll["runs"][0]] * 3, 64, GOLDEN_24B_LOSSLESS_SHA256)
            check("check_lossless_sha_parity_rejects_non4_runs", ll_short["pass"] is False)
            bad_tok_runs = [dict(r) for r in c_ll["runs"]]
            bad_tok_runs[1] = dict(bad_tok_runs[1], tokens=bad_tok_runs[1]["tokens"][:10], tokens_count=10)
            check("check_lossless_sha_parity_rejects_bad_token_count", check_lossless_sha_parity(bad_tok_runs, 64)["pass"] is False)

            # 9d. Coherence section (ABBA per case, non-degenerate gate, similarity & SHA reported)
            reset_fake()
            coh_args = argparse.Namespace(
                bin="arcane/build/b70_engine", model_24b=m24, card=0, ctx=8192, kv="f16",
                coherence_gen=96, coherence_cases="prose,code", timeout_s=180.0, fault_poll_s=15.0,
            )
            coh_ok = run_coherence_section(coh_args, td / "coh_ok")
            check("coherence_passes_prose_and_code", coh_ok["pass"] is True and len(coh_ok["cases"]) == 2)
            check("coherence_uses_chat_gen96_and_abba", all(c["runs"][i]["cmd"][c["runs"][i]["cmd"].index("--gen") + 1] == "96" for c in coh_ok["cases"] for i in range(4)) and all("--chat" in r["cmd"] for c in coh_ok["cases"] for r in c["runs"]) and [r["flag"] for r in coh_ok["cases"][0]["runs"]] == [0, 1, 1, 0])

            reset_fake()
            fake_state["tokens_fn"] = lambda kind, tag, gn: [500 + (i % 41) for i in range(gn)] if kind == "default" else [200 + (i % 53) for i in range(gn)]
            fake_state["text_fn"] = lambda kind, tag: (
                ("Software merges overlapping intervals by sorting start bounds and extending the current interval when the next begins before the current end. Careful validation rejects invalid bounds and keeps complexity linearithmic for clean code.") if kind == "default"
                else COHERENCE_CASES["prose"]
            )
            coh_diff = run_coherence_section(coh_args, td / "coh_diff")
            check("coherence_reports_token_sha_and_similarity_without_requiring_equality", coh_diff["pass"] is True and coh_diff["cases"][0]["tokens_exact_match"] is False and 0.0 < coh_diff["cases"][0]["text_similarity_ratio"] < 1.0)

            reset_fake()
            fake_state["text_fn"] = lambda kind, tag: "alpha beta gamma " * 40
            coh_deg = run_coherence_section(argparse.Namespace(**{**vars(coh_args), "coherence_cases": "prose"}), td / "coh_deg")
            check("coherence_rejects_degenerate_repetitive_output", coh_deg["pass"] is False and any("degenerate" in e for e in coh_deg["errors"]))

            # 9e. Prof section: moe_ffn parsing, parity vs unprofiled control (paired and standalone)
            reset_fake()
            bal_ctrl_cell = run_abba_cell(
                section="bal_vs_raw", label="bal_vs_raw", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="balanced",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "ctrl_raw", arms=balanced_arms("bal_vs_raw"), has_moe=True,
            )
            ctrl_map = build_prof_control_by_flag(bal_ctrl_cell)
            prof_args = argparse.Namespace(
                bin="arcane/build/b70_engine", model_24b=m24, card=0, ctx=8192, kv="f16", gen=64,
                timeout_s=180.0, fault_poll_s=15.0, prof_top_n=10,
            )
            fake_state["calls"] = []
            prof_ok = run_prof_section(prof_args, td / "prof_ok", ids2048, control_by_flag=ctrl_map, unprofiled_source_section=bal_ctrl_cell)
            check("prof_section_passes_with_matching_unprofiled_sha", prof_ok["pass"] is True and len(prof_ok["runs"]) == 4)
            check(
                "prof_all_runs_have_B70_PROF_1_and_default_q8p_unset",
                all(r["B70_PROF"] == "1" for r in prof_ok["runs"])
                and all(
                    r["arm_env"]["B70_LFM3_Q8P_MOE"] is None and r["arm_env"]["B70_LFM3_Q8P_MOE_DPAS"] is None
                    for r in prof_ok["runs"]
                    if r["arm_name"] == "default"
                )
                and all(r["arm_env"]["B70_LFM3_Q8P_MOE"] == "0" for r in prof_ok["runs"] if r["arm_name"] == "raw"),
            )
            pf0_moe = prof_ok["runs"][0]["prof"]["lfm3_prefill"]["moe_ffn"]
            check("prof_moe_ffn_ms_and_pct_wall_parsed", pf0_moe is not None and abs(pf0_moe["ms_per_step"] - 300.0) < 1e-3 and abs(pf0_moe["pct_wall"] - 85.71) < 0.05)
            check("prof_decode_moe_ffn_parsed_and_sha_matches_control", prof_ok["runs"][0]["prof"]["lfm3_decode"]["moe_ffn"]["ms_per_step"] == 3.6 and prof_ok["runs"][0]["parity_vs_unprofiled"]["tokens_sha_matches_control"] is True)
            check("prof_reuses_bal_vs_raw_controls_without_extra_unprofiled_runs", len(prof_ok["unprofiled_controls"]) == 0 and prof_ok["controls_source"] == "unprofiled control map supplied")

            reset_fake()
            prof_solo = run_prof_section(prof_args, td / "prof_solo", ids2048, control_by_flag=None, unprofiled_source_section=None)
            check("prof_standalone_runs_fresh_unprofiled_controls_and_passes", prof_solo["pass"] is True and len(prof_solo["unprofiled_controls"]) == 2 and "standalone" in prof_solo["controls_source"])

            reset_fake()
            def prof_only_bad_sha(tag: str, kind: str, ncalls: int, default_sha: str) -> str:
                return ("c" * 64) if (tag.startswith("prof_pos") and kind == "default") else default_sha

            fake_state["sha_fn"] = prof_only_bad_sha
            prof_bad = run_prof_section(prof_args, td / "prof_bad", ids2048, control_by_flag=ctrl_map)
            check("prof_fails_when_profiled_sha_differs_from_unprofiled_arm", prof_bad["pass"] is False and any("!= unprofiled control" in e for e in prof_bad["errors"]))

            reset_fake()
            fake_state["include_moe_in_prof"] = False
            prof_nomoe = run_prof_section(prof_args, td / "prof_nomoe", ids2048, control_by_flag=ctrl_map)
            check("prof_fails_when_moe_ffn_bucket_missing", prof_nomoe["pass"] is False and any("moe_ffn" in e for e in prof_nomoe["errors"]))
            check("check_prof_report_rejects_missing_tags", check_prof_report({}) != [])

            # 9f. sanity_26b default UNSET + prefix gate + explicit skip path
            reset_fake()
            fake_state["sha_fn"] = lambda tag, kind, ncalls, _sha: "c476d95570196636" + "e" * 48
            # Patch 26B model existence check by using the repo's real python file? Never touch model files:
            # patch Path.is_file only for our fake model path.
            orig_is_file = Path.is_file

            def fake_is_file(p: Path) -> bool:
                if str(p) == m26:
                    return True
                return orig_is_file(p)

            s26_args = argparse.Namespace(
                bin="arcane/build/b70_engine", model_26b=m26, wave1_source=str(w1_json), prefill_tokens=2048,
                gen=64, card=0, ctx=8192, kv="f16", timeout_s=180.0, fault_poll_s=15.0,
            )
            with mock.patch.object(Path, "is_file", fake_is_file):
                s26_ok = run_sanity_26b(s26_args, td / "s26_ok")
            check("sanity_26b_passes_prefix_and_default_unset", s26_ok["pass"] is True and not s26_ok["skipped"] and all(r["arm_env"]["B70_LFM3_Q8P_MOE"] is None and r["arm_env"]["B70_LFM3_Q8P_MOE_DPAS"] is None for m in s26_ok["modes"].values() for r in m["runs"]))

            reset_fake()
            fake_state["sha_fn"] = lambda tag, kind, ncalls, _sha: "deadbeef" + "0" * 56
            with mock.patch.object(Path, "is_file", fake_is_file):
                s26_bad = run_sanity_26b(s26_args, td / "s26_bad")
            check("sanity_26b_fails_wrong_sha_prefix", s26_bad["pass"] is False and any("prefix" in e for e in s26_bad["errors"]))

            reset_fake()
            s26_miss_args = argparse.Namespace(**{**vars(s26_args), "wave1_source": str(td / "missing_wave1.json")})
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s26_skip = run_sanity_26b(s26_miss_args, td / "s26_skip")
            check("sanity_26b_missing_wave1_skips_with_reason_and_no_runs", s26_skip["skipped"] is True and s26_skip["pass"] is True and "SKIPPED sanity_26b" in buf.getvalue() and fake_state["calls"] == [])

            # ---- 10. Markdown + JSON receipt generation ----
            reset_fake()
            md_cell = run_abba_cell(
                section="bal_vs_rollback", label="bal_vs_rollback", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="balanced",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "md_cell", arms=balanced_arms("bal_vs_rollback"),
                has_moe=True, min_recovery_ratio=DEFAULT_MIN_RECOVERY_RATIO,
            )
            md_result: dict[str, Any] = {
                "status": "PASS",
                "overall_ok": True,
                "pass": True,
                "TOTAL_NEW_GPU_FAULTS": 0,
                "fatal_error": None,
                "binary_sha256": "f" * 64,
                "meta": {
                    "generated_utc": "2026-12-30T00:00:00+00:00",
                    "bin": "/home/steve/llm-optimizations/arcane/build/b70_engine",
                    "binary": "/home/someone/else/b70_engine",
                    "card": 0,
                    "oneapi_device_selector": "level_zero:0",
                    "ctx": 8192,
                    "kv": "f16",
                    "gen": 64,
                    "sections": ["bal_vs_rollback", "sanity_26b"],
                    "full_suite": False,
                    "prompt_tokens": 2048,
                    "prompt_source": str(REPO_ROOT / DEFAULT_PROMPT_SOURCE),
                    "prompt_csv_sha256": "abc",
                    "git_head": "deadbee",
                    "interrupted_by_path_note": "/home/steve/private/path",
                },
                "sections": {"bal_vs_rollback": md_cell, "sanity_26b": s26_skip},
                "comparison_vs_prior_rows": build_prior_rows({"bal_vs_rollback": md_cell}),
            }
            md_text = render_md(md_result)
            check("markdown_has_no_home_paths", "/home/" not in md_text and "arcane/build/b70_engine" in md_text)
            check("markdown_has_overall_ok_faults_binary_sha", "`overall_ok`: **`True`**" in md_text and "TOTAL_NEW_GPU_FAULTS=0" in md_text and "f" * 64 in md_text)
            check("markdown_has_prior_ede9cfe6ed_reference_numbers", all(s in md_text for s in ("ede9cfe6ed", "726.65", "130.86", "2939.15", "121.41")))
            check("markdown_shows_default_env_UNSET_and_repo_relative_paths", "`UNSET`" in md_text and DEFAULT_PROMPT_SOURCE in md_text)
            check("markdown_shows_rollback_recovery_and_skipped_note", "Prefill recovery gate" in md_text and "SKIPPED" in md_text)
            check("display_path_converts_repo_absolute_to_relative", display_path(REPO_ROOT / DEFAULT_OUT_MD) == DEFAULT_OUT_MD)
            check("display_path_sanitizes_home_outside_repo", "/home/" not in display_path("/home/anotheruser/secret/file"))

            out_j = td / "receipt.json"
            out_m = td / "receipt.md"
            write_outputs(md_result, out_j, out_m)
            loaded_j = json.loads(out_j.read_text(encoding="utf-8"))
            md_on_disk = out_m.read_text(encoding="utf-8")
            check("write_outputs_json_roundtrip_and_overall_ok", loaded_j["overall_ok"] is True and loaded_j["pass"] is True and loaded_j["TOTAL_NEW_GPU_FAULTS"] == 0)
            check("write_outputs_json_also_sanitized_home", "/home/" not in json.dumps(loaded_j) and "/home/" not in md_on_disk)
            check("write_outputs_no_leftover_tmp_files", not (td / "receipt.json.tmp").exists() and not (td / "receipt.md.tmp").exists())

            # Verify sections default to False/abort rather than pass when a run returns rc != 0 or missing banner.
            def missing_banner_fake(*, cmd: list[str], env: dict[str, str], tag: str, log_dir: Path, timeout_s: float, fault_poll_s: float) -> dict[str, Any]:
                rec = fake_run_fresh_process(cmd=cmd, env=env, tag=tag, log_dir=log_dir, timeout_s=timeout_s, fault_poll_s=fault_poll_s)
                rec["banner"] = parse_banner("", "kv=f16")
                rec["tokens_sha256"] = None
                return rec

            globals()["run_fresh_process"] = missing_banner_fake
            c_miss_banner = run_abba_cell(
                section="bal_vs_raw", label="miss_banner", binary=base_bin, model=m24, card=0, ctx=8192, kv="f16", mode="balanced",
                prompt_ids=ids2048, gen=64, timeout_s=180.0, fault_poll_s=15.0, log_dir=td / "miss_banner", arms=balanced_arms("bal_vs_raw"),
            )
            check("section_gate_fails_closed_on_missing_banner_and_missing_sha", c_miss_banner["pass"] is False and any("missing [LFM3]" in e for e in c_miss_banner["gate_errors"]))
            globals()["run_fresh_process"] = fake_run_fresh_process

    finally:
        globals()["run_fresh_process"] = saved_run_fresh
        globals()["_STOP_SIGNAL"] = saved_stop
        _CAMPAIGN_STATE.clear()
        _CAMPAIGN_STATE.update(saved_state)
        for g in reversed(outer_guards):
            g.stop()

    n_checks = len(checks)
    failed = [(name, detail) for name, ok, detail in checks if not ok]
    for name, ok, detail in checks:
        if not ok:
            print(f"SELF-TEST FAIL: {name} {detail}", flush=True)
    print(f"SELF_TEST_CHECKS={n_checks} PASSED={n_checks - len(failed)} FAILED={len(failed)} GPU=0 SUBPROCESS=0 MODEL_FILES=0", flush=True)
    if failed or n_checks < 40:
        return 1
    print("SELF_TEST_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
