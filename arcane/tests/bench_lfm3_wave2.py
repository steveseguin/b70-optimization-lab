#!/usr/bin/env python3
"""Wave-LFM2 (lfm3_attn_hd64.hpp, HD=64 attention) fresh-server ABBA speed/parity/prof/coherence harness on Card 0.

Campaigns (--section {abba_lossless_24b,abba_balanced_24b,abba_26b,muse_smoke,all} or comma list):
  abba_lossless_24b  LFM2.5-24B-A2B-Q8_0, --ctx 8192 --kv f16 --mode lossless, P2048 + D64, fresh-server 0->1->1->0 on
                     B70_LFM3_ATTN_HD64 (0 vs 1, all other env identical). Asserts 4-stream token_sha_equal == True and
                     golden SHA prefix 445c2d1307adce77 (token-ID SHA-256 equality; ExactHd64 kernel 0-ULP gated separately).
  abba_balanced_24b  24B-A2B --mode balanced --kv f16: B70_LFM3_ATTN_HD64 0->1->1->0 on P2048/D64, long-context P8192/D64
                     (--ctx >= --long-ctx, default 16384), B70_PROF=1 breakdown (0,1,1,0 with `attention` bucket focus),
                     and natural prose (--prompt) + chat-templated code (--chat) coherence (0,1,1,0).
  abba_26b           LFM2.5-2.6B-Q8_0: Lossless P2048/D64 ABBA with token_sha_equal=True and golden SHA prefix
                     c476d95570196636, plus Balanced P2048/D64 fresh-server 0->1->1->0.
  muse_smoke         Quick Muse UD-Q5_K_XL lossless --kv f16 sanity smoke (0 new GPU faults, non-empty decode output).

Every run uses --kv f16 (full 16-bit KV, never compressed) and pins B70_LFM3_ATTN_HD64_FA2=1, B70_GQA_SPLITK=1,
B70_FA_XMX=1 cleanly. [LFM3] attn_hd64=... stderr lines are captured and recorded on every run.

Journal safety (fail-closed): journalctl -k -b --no-pager checked before, during (fault_poll_s), and after EVERY run
against ONE continuous campaign baseline, never re-baselined mid-campaign, for case-insensitive GPU HANG|page fault|
Engine reset|xe.*fault|CAT error|Timedout|Fault response|coredump. Empty/inaccessible journal output raises
JournalCheckError. NEW_FAULTS != 0 raises GpuFaultError and aborts the campaign immediately; process timeout raises
CampaignAbortError. SIGINT/SIGTERM only set a lock-free flag; cleanup runs outside signal context and signals the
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
# Muse UD-Q5_K_XL used by Wave-LFM1's muse_q5_smoke (path family from bench_muse_2ao_longctx.py / Muse suite).
DEFAULT_MODEL_MUSE = (
    "/home/steve/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"
)
MUSE_Q5_FALLBACKS = (
    DEFAULT_MODEL_MUSE,
    "/mnt/usb-models/llm-models/muse-glimmer-30b-gguf/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf",
)

GOLDEN_24B_LOSSLESS_PREFIX = "445c2d1307adce77"
GOLDEN_26B_LOSSLESS_PREFIX = "c476d95570196636"
GOLDEN_24B_LOSSLESS_FULL = "445c2d1307adce779cecfc4d4f7eecf7f637c10868de3d720e71318003d03671"
GOLDEN_26B_LOSSLESS_FULL = "c476d955701966368ec16210c0eaa80e3ccdadf58a6341a82fcdc7f8ab9357da"

SECTION_CHOICES = ("abba_lossless_24b", "abba_balanced_24b", "abba_26b", "muse_smoke")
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
RE_HD64_BANNER = re.compile(r"\[LFM3\]\s+attn_hd64=([^\s]+)([^\n]*)")
RE_KV = re.compile(r"\bkv=([A-Za-z0-9_]+)\b")
RE_MODE_KV = re.compile(r"\bmode=([A-Za-z0-9_]+)\b")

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
    0: {"B70_LFM3_ATTN_HD64": "0"},
    1: {"B70_LFM3_ATTN_HD64": "1"},
}
HD64_ENV_KEYS = (
    "B70_LFM3_ATTN_HD64",
    "B70_LFM3_ATTN_HD64_FA2",
    "B70_LFM3_ATTN_HD64_SPLITS",
    "B70_FA_XMX",
    "B70_GQA_SPLITK",
)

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

MUSE_SEED_TEXT = (
    "The city council met on Tuesday to review the annual budget for public transit, housing, and parks. "
    "Residents spoke about bus reliability, safe bicycle lanes, and tree cover along crowded streets."
)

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
    *,
    mode: str = "balanced",
    has_moe: bool = True,
    extra: dict[str, str] | None = None,
    prof: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        *HD64_ENV_KEYS,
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
    if mode == "lossless":
        q8p_moe = "0"
        q8p_dpas = "0"
    else:
        q8p_moe = "1" if has_moe else "0"
        q8p_dpas = "0"  # shipped balanced default on BOTH arms so only B70_LFM3_ATTN_HD64 varies
    env.update(
        {
            "B70_PROF": "1" if prof else "0",
            "B70_Q8_PLANAR": "1",
            "B70_MOE_XMX": "1",
            "B70_XMX_PREFILL": "1",
            "B70_PROMPT_LOOKUP": "0",
            "B70_HOST_CACHE": "0",
            "B70_LFM3_Q8P_MOE": q8p_moe,
            "B70_LFM3_Q8P_MOE_DPAS": q8p_dpas,
            "B70_LFM3_Q8P_EMB": "0",
            **ARM_ENV[flag],
        }
    )
    if extra:
        env.update(extra)
    # Clean hard pins regardless of inherited environment or extra overrides.
    env["B70_LFM3_ATTN_HD64"] = str(flag)
    env["B70_LFM3_ATTN_HD64_FA2"] = "1"
    env["B70_GQA_SPLITK"] = "1"
    env["B70_FA_XMX"] = "1"
    env.pop("B70_LFM3_ATTN_HD64_SPLITS", None)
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


def _before_text(s: str) -> str:
    """Return only header/log text before any generated `TEXT ` payload."""
    if s.startswith("TEXT "):
        return ""
    idx = s.find("\nTEXT ")
    return s[:idx] if idx != -1 else s


def _hd64_extra_field(extra: str, key: str) -> str | None:
    m = re.search(rf"\b{key}=([^\s()]+)", extra)
    return m.group(1) if m else None


def parse_banner(stdout: str, stderr: str) -> dict[str, Any]:
    header_stdout = _before_text(stdout)
    header_stderr = _before_text(stderr)
    text = header_stdout + "\n" + header_stderr
    kv_matches = [m.group(1) for m in RE_KV.finditer(text)]
    kv_val = kv_matches[-1] if kv_matches else None
    kv_fields = {
        "kv": kv_val,
        "kv_consistent": bool(kv_matches) and all(k == kv_val for k in kv_matches),
    }

    dec_modes: list[str] = []
    for ln in header_stdout.splitlines():
        if ln.startswith("DECODE"):
            mm = RE_MODE_KV.search(ln)
            if mm:
                dec_modes.append(mm.group(1))
    mode_vals = dec_modes or [m.group(1) for m in RE_MODE_KV.finditer(text)]
    eff_mode = mode_vals[-1] if mode_vals else None
    mode_fields = {
        "effective_mode": eff_mode,
        "mode_values": mode_vals,
        "mode_consistent": bool(mode_vals) and all(v == eff_mode for v in mode_vals),
    }

    hd64_matches = list(RE_HD64_BANNER.finditer(header_stderr))
    hd64_lines = [
        ln.strip() for ln in header_stderr.splitlines() if RE_HD64_BANNER.search(ln)
    ]
    last_hd64_extra = hd64_matches[-1].group(2).strip() if hd64_matches else ""
    hd64_val = hd64_matches[-1].group(1) if hd64_matches else None
    hd64_info: dict[str, Any] = {
        "present": bool(hd64_matches),
        "value": hd64_val,
        "attn_hd64": hd64_val,
        "fa2": _hd64_extra_field(last_hd64_extra, "fa2") if hd64_matches else None,
        "splitk": _hd64_extra_field(last_hd64_extra, "splitk") if hd64_matches else None,
        "splits": _hd64_extra_field(last_hd64_extra, "splits") if hd64_matches else None,
        "extra": last_hd64_extra,
        "count": len(hd64_matches),
        "consistent": bool(hd64_matches)
        and all(
            (m.group(1), m.group(2).strip()) == (hd64_matches[-1].group(1), hd64_matches[-1].group(2).strip())
            for m in hd64_matches
        ),
        "stderr_lines": hd64_lines[:8],
    }
    matches = list(RE_BANNER.finditer(text))
    if not matches:
        return {
            "present": False,
            "q8p_moe": None,
            "dpas": None,
            "q8p_emb": None,
            "extra": "",
            "attn_hd64": hd64_info,
            **kv_fields,
            **mode_fields,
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
        "attn_hd64": hd64_info,
        **kv_fields,
        **mode_fields,
    }


def positive_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0.0


def check_timing_metrics(label: str, prefill: Any, decode: Any) -> list[str]:
    """Reject missing, non-finite, or non-positive PREFILL/DECODE timings and throughput rates."""
    errs: list[str] = []
    for name, blk in (("PREFILL", prefill), ("DECODE", decode)):
        if not isinstance(blk, dict):
            errs.append(f"{label} missing {name} metrics")
            continue
        for field in ("ms", "tok_s"):
            if not positive_finite(blk.get(field)):
                errs.append(f"{label} {name} {field} invalid (non-finite or <=0): {blk.get(field)}")
        n = blk.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            errs.append(f"{label} {name} n invalid (non-positive): {n}")
    return errs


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
        "hd64_stderr_lines": [ln.strip() for ln in stderr.splitlines() if RE_HD64_BANNER.search(ln)][:8],
        "text": text,
    }


def check_banner_expectation(
    banner: dict[str, Any],
    mode: str,
    *,
    has_moe: bool,
    flag: int | None = None,
    expected_kv: str = "f16",
    require_lfm3: bool = True,
    effective_mode: str | None = None,
) -> list[str]:
    errs: list[str] = []
    kv_val = banner.get("kv")
    if kv_val is not None and (kv_val != expected_kv or banner.get("kv_consistent") is not True):
        errs.append(
            f"effective KV expected kv={expected_kv}, got kv={kv_val} "
            f"(kv_consistent={banner.get('kv_consistent')})"
        )
    elif kv_val != expected_kv:
        errs.append(f"missing effective KV banner kv={expected_kv}")

    eff_mode = effective_mode if effective_mode is not None else (banner.get("effective_mode") or banner.get("mode"))
    if eff_mode != mode:
        errs.append(f"effective DECODE/log mode expected mode={mode}, got mode={eff_mode}")
    if banner.get("mode_consistent") is False:
        errs.append(f"inconsistent effective mode= lines across run: {banner.get('mode_values')}")

    hd64_b = banner.get("attn_hd64") or {}
    if require_lfm3:
        if hd64_b.get("present") is not True or hd64_b.get("consistent") is not True:
            errs.append(
                "missing or inconsistent [LFM3] attn_hd64=... banner "
                f"(present={hd64_b.get('present')}, consistent={hd64_b.get('consistent')})"
            )
        if flag not in (0, 1):
            errs.append(f"invalid expected flag={flag} for [LFM3] attn_hd64 banner gate")
        else:
            exp_state = "on" if flag == 1 else "off"
            got_attn = hd64_b.get("attn_hd64", hd64_b.get("value"))
            if got_attn != exp_state:
                errs.append(f"attn_hd64 expected {exp_state}, got {got_attn}")
            if hd64_b.get("fa2") != exp_state:
                errs.append(f"fa2 expected {exp_state}, got {hd64_b.get('fa2')}")
            if hd64_b.get("splitk") != exp_state:
                errs.append(f"splitk expected {exp_state}, got {hd64_b.get('splitk')}")
            if flag == 1 and hd64_b.get("splits") != "auto":
                errs.append(f"splits expected auto for flag=1, got {hd64_b.get('splits')}")

    if not require_lfm3:
        return errs

    if not banner.get("present"):
        errs.append("missing [LFM3] q8p_moe=... dpas=... q8p_emb=... banner")
        return errs
    if banner.get("consistent") is False:
        errs.append(f"inconsistent q8p banner lines across process (count={banner.get('count')})")
    dpas = banner.get("dpas")
    q8p_moe = banner.get("q8p_moe")
    q8p_emb = banner.get("q8p_emb")
    exp_emb = "off"
    if mode == "lossless" or not has_moe:
        exp_moe = "off"
        exp_dpas = "off"
    else:
        exp_moe = "on" if has_moe else "off"
        exp_dpas = "off"  # make_env pins B70_LFM3_Q8P_MOE_DPAS=0 on balanced arms
    if q8p_moe != exp_moe:
        errs.append(f"q8p_moe expected {exp_moe}, got {q8p_moe}")
    if dpas != exp_dpas:
        errs.append(f"dpas expected {exp_dpas}, got {dpas}")
    if q8p_emb != exp_emb:
        errs.append(f"q8p_emb expected {exp_emb}, got {q8p_emb}")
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
            "buckets": [],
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
        st["buckets"] = rows_out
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
            errs.append(f"no [B70_PROF:{tag}] report found")
            continue
        if st.get("steps_total", 0) <= 0 or st.get("blocks", 0) <= 0:
            errs.append(f"{tag} has non-positive steps/blocks (steps={st.get('steps_total')}, blocks={st.get('blocks')})")
        if not st.get("timing_valid", False):
            errs.append(f"{tag} has missing, non-finite, or invalid header timing fields")
        for field in scalar_fields:
            if not finite_nonneg(st.get(field)):
                errs.append(f"{tag} non-finite/invalid {field}={st.get(field)}")
        all_rows = st.get("buckets") or st.get("top_buckets") or []
        rows = st.get("top_buckets") or []
        if st.get("n_buckets_total", 0) <= 0 or not rows or not all_rows:
            errs.append(f"{tag} has no parsed bucket rows")
        for row in all_rows:
            for field in bucket_fields:
                if not finite_nonneg(row.get(field)):
                    errs.append(f"{tag} bucket {row.get('bucket')} has non-finite/invalid {field}={row.get(field)}")
    return errs


def tokenize_prompt_ids(
    binary: str,
    model: str,
    cache: dict[str, list[int]],
    seed_text: str = PROMPT_SEED_TEXT,
) -> list[int]:
    key = f"{model}::{hashlib.sha256(seed_text.encode('utf-8')).hexdigest()[:12]}"
    if key in cache:
        return cache[key]
    check_stop_signal()
    env = make_env(0, mode="lossless")
    res = subprocess.run(
        [binary, "--model", model, "--tokenize-only", "--prompt", seed_text],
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
    cache[key] = ids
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
    """Run one fresh b70_engine process with fail-closed journal checks before, during and after."""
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
    after_hits: list[str] = []
    after_count = before_count
    new_fault_lines: list[str] = []
    new_faults = 0
    try:
        check_stop_signal()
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
        try:
            if proc is not None and proc.poll() is None:
                terminate_leader_graceful(proc, grace_s=15.0)
        finally:
            _unregister_proc(proc)
            out_f.close()
            err_f.close()
            after_hits = journal_fault_hits()
            after_count = len(after_hits)
            new_fault_lines = diff_fault_hits(baseline_hits, after_hits)
            for ln in mid_faults:
                if ln not in new_fault_lines:
                    new_fault_lines.append(ln)
            new_faults = max(len(new_fault_lines), max(0, after_count - baseline_count))
            if new_faults > 0 and not new_fault_lines:
                new_fault_lines = after_hits[-new_faults:]
            _CAMPAIGN_STATE["total_new_gpu_faults"] += new_faults

    wall_s = round(time.monotonic() - t0, 3)
    if proc is not None and rc is None:
        rc = proc.returncode
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_engine_output(stdout, stderr)

    hd64_val = (parsed["banner"].get("attn_hd64") or {}).get("value")
    print(
        f"[{tag}] rc={rc} wall={wall_s}s NEW_FAULTS={new_faults} "
        f"TOTAL_NEW_GPU_FAULTS={_CAMPAIGN_STATE['total_new_gpu_faults']} attn_hd64={hd64_val}",
        flush=True,
    )

    rec: dict[str, Any] = {
        "tag": tag,
        "cmd": cmd,
        "hd64_env": {k: env.get(k) for k in HD64_ENV_KEYS if env.get(k) is not None},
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
        pt = [r["prefill"]["tok_s"] for r in rs if r.get("prefill") and positive_finite(r["prefill"].get("tok_s"))]
        dt = [r["decode"]["tok_s"] for r in rs if r.get("decode") and positive_finite(r["decode"].get("tok_s"))]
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
    within_flag_sha_stable = (
        not parity_errors
        and len(s0["tokens_sha256"]) == 2
        and len(s1["tokens_sha256"]) == 2
        and s0["tokens_sha256"][0] is not None
        and s0["tokens_sha256"][0] == s0["tokens_sha256"][1]
        and s1["tokens_sha256"][0] is not None
        and s1["tokens_sha256"][0] == s1["tokens_sha256"][1]
    )

    return {
        "flag0": s0,
        "flag1": s1,
        "prefill_tps_ratio_1_over_0": round(p_ratio, 4) if p_ratio is not None else None,
        "decode_tps_ratio_1_over_0": round(d_ratio, 4) if d_ratio is not None else None,
        # Token-ID sequence SHA equality only: says nothing about floating-point bitwise 0-ULP parity.
        "token_sha_equal": token_sha_equal,
        "within_flag_sha_stable": within_flag_sha_stable,
        "parity_errors": parity_errors,
        "all_tokens_sha256_equal": sorted(all_sha) if all_sha else [],
        "attn_hd64_values": {
            "flag0": [(r["banner"].get("attn_hd64") or {}).get("value") for r in f0],
            "flag1": [(r["banner"].get("attn_hd64") or {}).get("value") for r in f1],
        },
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
    require_token_sha_equal: bool = False,
    expected_golden_prefix: str | None = None,
) -> dict[str, Any]:
    base_ids = tokenize_prompt_ids(binary, model, prompt_cache)
    prompt_ids = make_fixed_prompt(base_ids, prefill_tokens)
    if prefill_tokens + gen > ctx:
        raise ValueError(f"{label}: prefill_tokens({prefill_tokens}) + gen({gen}) > ctx({ctx})")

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
        rec = run_fresh_process(
            cmd=cmd,
            env=make_env(flag, mode=mode, has_moe=has_moe),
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
            rec["banner"], mode, has_moe=has_moe, flag=flag, expected_kv=kv, require_lfm3=True
        )
        hd64_v = (rec["banner"].get("attn_hd64") or {}).get("value")
        print(
            f"  [{label}] arm_pos={idx} flag={flag} "
            f"prefill={rec['prefill']} decode={rec['decode']} "
            f"banner={rec['banner']['q8p_moe']}/{rec['banner']['dpas']}/{rec['banner']['q8p_emb']} "
            f"attn_hd64={hd64_v} sha={(rec['tokens_sha256'] or '')[:16]} banner_errs={rec['banner_errors']}",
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
        gate_errors.extend(check_timing_metrics(r["tag"], r.get("prefill"), r.get("decode")))
        if r["prefill"] is not None and r["decode"] is not None:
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

    need_sha = bool(require_token_sha_equal or mode == "lossless")
    if need_sha and summary["token_sha_equal"] is not True:
        gate_errors.append("lossless/parity token_sha_equal!=True: " + "; ".join(summary["parity_errors"]))
    if not summary["within_flag_sha_stable"]:
        gate_errors.append("within-flag fresh-server SHA instability across repeated ABBA arms")
    expected_full: str | None = None
    if expected_golden_prefix == GOLDEN_24B_LOSSLESS_PREFIX:
        expected_full = GOLDEN_24B_LOSSLESS_FULL
    elif expected_golden_prefix == GOLDEN_26B_LOSSLESS_PREFIX:
        expected_full = GOLDEN_26B_LOSSLESS_FULL
    elif expected_golden_prefix:
        expected_full = None
    if expected_golden_prefix:
        bad_golden = [
            (r.get("tokens_sha256") or "")[:16] for r in runs
            if not (r.get("tokens_sha256") or "").startswith(expected_golden_prefix)
        ]
        if bad_golden or len(runs) != 4:
            gate_errors.append(
                f"golden SHA prefix {expected_golden_prefix} mismatch on runs: {bad_golden}"
            )
    if mode == "lossless" and expected_full is not None:
        bad_full = [
            (r.get("tokens_sha256") or "")[:16] for r in runs
            if r.get("tokens_sha256") != expected_full
        ]
        if bad_full or len(runs) != 4:
            gate_errors.append(
                f"canonical Lossless full golden SHA {expected_full} mismatch on runs: {bad_full}"
            )
        if summary["token_sha_equal"] is not True:
            gate_errors.append("canonical Lossless requires token_sha_equal == True across all 4 streams")
    summary["golden_prefix_expected"] = expected_golden_prefix
    summary["golden_prefix_match"] = (
        len(runs) == 4 and all((r.get("tokens_sha256") or "").startswith(expected_golden_prefix) for r in runs)
        if expected_golden_prefix else None
    )
    summary["golden_sha_full_expected"] = expected_full if mode == "lossless" else None
    summary["golden_matches_wave1_full_sha"] = (
        len(runs) == 4 and all(r.get("tokens_sha256") == expected_full for r in runs)
        if (mode == "lossless" and expected_full is not None) else None
    )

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


def run_coherence_cases(
    args: argparse.Namespace,
    log_dir: Path,
) -> dict[str, Any]:
    """Balanced 24B prose (--prompt) and chat-templated code (--chat), each on fresh-server 0->1->1->0."""
    cases_out: list[dict[str, Any]] = []
    errors: list[str] = []
    specs = [
        ("prose", "--prompt", PROSE_PROMPT),
        ("code_chat_templated", "--chat", CODE_PROMPT),
    ]
    for name, prompt_flag, prompt in specs:
        runs: list[dict[str, Any]] = []
        for idx, flag in enumerate(ABBA_FLAGS):
            tag = f"coh24b_{name}_pos{idx}_flag{flag}"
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
                env=make_env(flag, mode="balanced", has_moe=True),
                tag=tag,
                log_dir=log_dir / "abba_balanced_24b" / "coherence",
                timeout_s=args.timeout_s,
                fault_poll_s=args.fault_poll_s,
            )
            rec["flag"] = flag
            rec["arm_position"] = idx
            rec["banner_errors"] = check_banner_expectation(
                rec["banner"], "balanced", has_moe=True, flag=flag, expected_kv=args.kv, require_lfm3=True
            )
            rec["coherence_check"] = check_coherence_text(rec.get("text"))
            rec["code_marker_present"] = ("def " in (rec.get("text") or "")) if name.startswith("code") else None
            if rec["returncode"] != 0 or rec["timed_out"]:
                errors.append(f"{tag} rc={rec['returncode']} timed_out={rec['timed_out']}")
            for be in rec["banner_errors"]:
                errors.append(f"{tag}: {be}")
            errors.extend(check_timing_metrics(tag, rec.get("prefill"), rec.get("decode")))
            if not rec["coherence_check"]["pass"]:
                errors.append(f"{tag} degenerate text: {rec['coherence_check']['reason']}")
            if rec["code_marker_present"] is False:
                errors.append(f"{tag} code coherence output missing 'def ' marker")
            runs.append(rec)

        hashes = [r.get("tokens_sha256") for r in runs]
        valid_hashes = [h for h in hashes if isinstance(h, str) and h]
        token_sha_equal = len(valid_hashes) == 4 and len(set(valid_hashes)) == 1
        within_stable = (
            len(runs) == 4
            and hashes[0] is not None
            and hashes[0] == hashes[3]
            and hashes[1] is not None
            and hashes[1] == hashes[2]
        )
        if not within_stable:
            errors.append(f"coherence case {name}: within-flag SHA unstable across 0->1->1->0")
        t0_txt = runs[0].get("text") or ""
        t1_txt = runs[1].get("text") or ""
        sim = difflib.SequenceMatcher(None, t0_txt, t1_txt, autojunk=False).ratio() if (t0_txt or t1_txt) else 0.0
        cases_out.append(
            {
                "case": name,
                "prompt_flag": prompt_flag,
                "chat_templated": prompt_flag == "--chat",
                "prompt": prompt,
                "gen": args.coherence_gen,
                "mode": "balanced",
                "kv": args.kv,
                "runs": runs,
                "flag0": runs[0],
                "flag1": runs[1],
                "token_sha_equal": token_sha_equal,
                "within_flag_sha_stable": within_stable,
                "text_similarity_ratio": round(sim, 4),
            }
        )
        print(
            f"  [coherence24b:{name}] checks={[r['coherence_check']['pass'] for r in runs]} "
            f"sim={sim:.3f} token_sha_equal={token_sha_equal} within_stable={within_stable}",
            flush=True,
        )
    case_pass = (
        len(cases_out) == len(specs)
        and all(len(c["runs"]) == 4 for c in cases_out)
        and all(
            not r["banner_errors"]
            and r["coherence_check"]["pass"]
            and r.get("code_marker_present") is not False
            and r["returncode"] == 0
            and not r["timed_out"]
            and not check_timing_metrics(r.get("tag", ""), r.get("prefill"), r.get("decode"))
            for c in cases_out for r in c["runs"]
        )
    )
    return {"cases": cases_out, "errors": errors, "pass": case_pass and not errors}


def run_prof_balanced(
    args: argparse.Namespace,
    log_dir: Path,
    prompt_cache: dict[str, list[int]],
) -> dict[str, Any]:
    """B70_PROF=1 fresh-server 0->1->1->0 on 24B balanced P2048/D64; aggregates top buckets & attention."""
    base_ids = tokenize_prompt_ids(args.binary, args.model_24b, prompt_cache)
    prompt_ids = make_fixed_prompt(base_ids, args.prefill_tokens)
    runs: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, flag in enumerate(ABBA_FLAGS):
        tag = f"prof24b_balanced_pos{idx}_flag{flag}"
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
            env=make_env(flag, mode="balanced", has_moe=True, prof=True),
            tag=tag,
            log_dir=log_dir / "abba_balanced_24b" / "prof",
            timeout_s=args.timeout_s,
            fault_poll_s=args.fault_poll_s,
        )
        rec["flag"] = flag
        rec["arm_position"] = idx
        combined_log = Path(rec["stdout_log"]).read_text(encoding="utf-8", errors="replace") + "\n" + Path(
            rec["stderr_log"]
        ).read_text(encoding="utf-8", errors="replace")
        rec["prof"] = parse_prof_buckets(combined_log, top_n=args.prof_top_n)
        rec["banner_errors"] = check_banner_expectation(
            rec["banner"], "balanced", has_moe=True, flag=flag, expected_kv=args.kv, require_lfm3=True
        )
        if rec["B70_PROF"] != "1":
            errors.append(f"{tag} expected B70_PROF=1, got {rec['B70_PROF']}")
        for pe in check_prof_report(rec["prof"]):
            errors.append(f"{tag}: {pe}")
        if rec["returncode"] != 0 or rec["timed_out"]:
            errors.append(f"{tag} rc={rec['returncode']} timed_out={rec['timed_out']}")
        for be in rec["banner_errors"]:
            errors.append(f"{tag}: {be}")
        errors.extend(check_timing_metrics(tag, rec.get("prefill"), rec.get("decode")))
        toks = rec.get("tokens")
        if (
            not isinstance(toks, list)
            or len(toks) != args.gen
            or rec.get("tokens_count") != args.gen
            or not rec.get("tokens_sha256")
            or not isinstance(rec.get("decode"), dict)
            or rec["decode"].get("n") != args.gen
            or not isinstance(rec.get("prefill"), dict)
            or rec["prefill"].get("n") != args.prefill_tokens
        ):
            errors.append(
                f"{tag} incomplete profile token stream/metrics: tokens_count={rec.get('tokens_count')} "
                f"expected={args.gen} decode={rec.get('decode')} prefill={rec.get('prefill')}"
            )
        for ptag in ("lfm3_prefill", "lfm3_decode"):
            st = rec["prof"][ptag]
            rows = st.get("buckets") or st.get("top_buckets") or []
            if not any(b.get("bucket") == "attention" for b in rows):
                errors.append(f"{tag}: `attention` bucket missing in {ptag} (checked pre-truncation buckets)")
        runs.append(rec)

    def bucket_of(r: dict[str, Any], tag: str, name: str) -> dict[str, Any] | None:
        rows = r["prof"][tag].get("buckets") or r["prof"][tag].get("top_buckets") or []
        for b in rows:
            if b["bucket"] == name:
                return b
        return None

    summary_by_flag: dict[str, Any] = {}
    for flag in (0, 1):
        rs = [r for r in runs if r["flag"] == flag]
        attn_p = [bucket_of(r, "lfm3_prefill", "attention") for r in rs]
        attn_d = [bucket_of(r, "lfm3_decode", "attention") for r in rs]
        ap_vals = [b["ms_per_step"] for b in attn_p if b]
        ad_vals = [b["ms_per_step"] for b in attn_d if b]
        summary_by_flag[f"flag{flag}"] = {
            "prefill_wall_ms_per_step": round(statistics.mean(r["prof"]["lfm3_prefill"]["wall_ms_per_step_avg"] for r in rs), 4),
            "decode_wall_ms_per_step": round(statistics.mean(r["prof"]["lfm3_decode"]["wall_ms_per_step_avg"] for r in rs), 4),
            "attention_prefill_ms_per_step_mean": round(statistics.mean(ap_vals), 4) if ap_vals else None,
            "attention_decode_ms_per_step_mean": round(statistics.mean(ad_vals), 4) if ad_vals else None,
            "attention_prefill_pct_wall": [b["pct_wall"] for b in attn_p if b],
            "attention_decode_pct_wall": [b["pct_wall"] for b in attn_d if b],
            "attention_bucket_present": (
                len(rs) == 2 and all(b is not None for b in attn_p) and all(b is not None for b in attn_d)
            ),
            "e2e_prefill_tps_mean": round(statistics.mean(r["prefill"]["tok_s"] for r in rs if r.get("prefill")), 3) if any(r.get("prefill") for r in rs) else None,
            "e2e_decode_tps_mean": round(statistics.mean(r["decode"]["tok_s"] for r in rs if r.get("decode")), 3) if any(r.get("decode") for r in rs) else None,
        }
    for fk in ("flag0", "flag1"):
        if not summary_by_flag[fk]["attention_bucket_present"]:
            errors.append(f"{fk}: `attention` bucket missing from B70_PROF report")

    f0s = summary_by_flag["flag0"]
    f1s = summary_by_flag["flag1"]
    att_ratio_p = (
        f1s["attention_prefill_ms_per_step_mean"] / f0s["attention_prefill_ms_per_step_mean"]
        if f0s["attention_prefill_ms_per_step_mean"] and f1s["attention_prefill_ms_per_step_mean"]
        else None
    )
    att_ratio_d = (
        f1s["attention_decode_ms_per_step_mean"] / f0s["attention_decode_ms_per_step_mean"]
        if f0s["attention_decode_ms_per_step_mean"] and f1s["attention_decode_ms_per_step_mean"]
        else None
    )
    comparison = {
        "attention_prefill_ms_ratio_0_over_1_speedup": round(1.0 / att_ratio_p, 4) if att_ratio_p else None,
        "attention_decode_ms_ratio_0_over_1_speedup": round(1.0 / att_ratio_d, 4) if att_ratio_d else None,
        "e2e_prefill_tps_ratio_1_over_0": (
            round(f1s["e2e_prefill_tps_mean"] / f0s["e2e_prefill_tps_mean"], 4)
            if f0s["e2e_prefill_tps_mean"] and f1s["e2e_prefill_tps_mean"] else None
        ),
        "e2e_decode_tps_ratio_1_over_0": (
            round(f1s["e2e_decode_tps_mean"] / f0s["e2e_decode_tps_mean"], 4)
            if f0s["e2e_decode_tps_mean"] and f1s["e2e_decode_tps_mean"] else None
        ),
    }
    return {
        "runs": runs,
        "per_flag": summary_by_flag,
        "comparison": comparison,
        "errors": errors,
        "pass": not errors,
    }


def run_24b_lossless_cell(args: argparse.Namespace, log_dir: Path, prompt_cache: dict[str, list[int]]) -> dict[str, Any]:
    return run_abba_cell(
        section="abba_lossless_24b",
        label="abba_lossless_24b",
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
        require_token_sha_equal=True,
        expected_golden_prefix=GOLDEN_24B_LOSSLESS_PREFIX,
    )


def run_balanced_24b_section(args: argparse.Namespace, log_dir: Path, prompt_cache: dict[str, list[int]]) -> dict[str, Any]:
    p2048 = run_abba_cell(
        section="abba_balanced_24b",
        label="abba_balanced_24b_P2048",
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
    long_ctx = max(args.ctx, args.long_ctx, args.long_prefill_tokens + args.gen + 64)
    p8192 = run_abba_cell(
        section="abba_balanced_24b",
        label="abba_balanced_24b_P8192",
        binary=args.binary,
        model=args.model_24b,
        card=args.card,
        ctx=long_ctx,
        kv=args.kv,
        mode="balanced",
        prefill_tokens=args.long_prefill_tokens,
        gen=args.gen,
        timeout_s=args.timeout_s,
        fault_poll_s=args.fault_poll_s,
        log_dir=log_dir,
        prompt_cache=prompt_cache,
        has_moe=True,
    )
    prof = run_prof_balanced(args, log_dir, prompt_cache)
    coh = run_coherence_cases(args, log_dir)

    errors: list[str] = []
    for name, sub in (("p2048", p2048), ("p8192", p8192)):
        if not sub["pass"]:
            errors.extend(f"{name}: {e}" for e in sub["gate_errors"])
    if not prof["pass"]:
        errors.extend(f"prof: {e}" for e in prof["errors"])
    if not coh["pass"]:
        errors.extend(f"coherence: {e}" for e in coh["errors"])
    return {
        "p2048": p2048,
        "p8192": p8192,
        "prof": prof,
        "coherence": coh,
        "errors": errors,
        "pass": not errors,
    }


def run_26b_section(args: argparse.Namespace, log_dir: Path, prompt_cache: dict[str, list[int]]) -> dict[str, Any]:
    modes_out: dict[str, Any] = {}
    errors: list[str] = []
    for mode in ("lossless", "balanced"):
        cell = run_abba_cell(
            section="abba_26b",
            label=f"abba_26b_{mode}",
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
            require_token_sha_equal=(mode == "lossless"),
            expected_golden_prefix=(GOLDEN_26B_LOSSLESS_PREFIX if mode == "lossless" else None),
        )
        if not cell["pass"]:
            errors.extend(f"{mode}: {e}" for e in cell["gate_errors"])
        modes_out[mode] = cell
    return {"modes": modes_out, "errors": errors, "pass": not errors}


def resolve_muse_model(preferred: str) -> str:
    if Path(preferred).is_file():
        return preferred
    for cand in MUSE_Q5_FALLBACKS:
        if Path(cand).is_file():
            return cand
    return preferred


def run_muse_smoke_section(args: argparse.Namespace, log_dir: Path, prompt_cache: dict[str, list[int]]) -> dict[str, Any]:
    model = resolve_muse_model(args.model_muse)
    if not Path(model).is_file():
        raise RuntimeError(f"Muse UD-Q5_K_XL model not found: {model} (use --skip-muse to omit)")
    base_ids = tokenize_prompt_ids(args.binary, model, prompt_cache, seed_text=MUSE_SEED_TEXT)
    prompt_ids = make_fixed_prompt(base_ids, min(len(base_ids), 64))
    cmd = [
        args.binary,
        "--model",
        model,
        "--card",
        str(args.card),
        "--ctx",
        "8192",
        "--kv",
        args.kv,
        "--mode",
        "lossless",
        "--tokens",
        ",".join(str(t) for t in prompt_ids),
        "--gen",
        str(args.muse_gen),
    ]
    rec = run_fresh_process(
        cmd=cmd,
        env=make_env(1, mode="lossless", has_moe=False),
        tag="muse_ud_q5_smoke",
        log_dir=log_dir / "muse_smoke",
        timeout_s=args.timeout_s,
        fault_poll_s=args.fault_poll_s,
    )
    errors: list[str] = []
    if rec["returncode"] != 0 or rec["timed_out"]:
        errors.append(f"muse_smoke failed rc={rec['returncode']} timed_out={rec['timed_out']}")
    if rec["NEW_FAULTS"] != 0:
        errors.append(f"muse_smoke NEW_FAULTS={rec['NEW_FAULTS']}")
    if rec["prefill"] is None or rec["decode"] is None or rec["decode"]["n"] <= 0:
        errors.append("muse_smoke missing/non-positive PREFILL or DECODE line")
    if not rec.get("tokens_count") or rec["tokens_count"] <= 0:
        errors.append("muse_smoke empty TOKENS stream")
    berr = check_banner_expectation(
        rec["banner"], "lossless", has_moe=False, flag=1, expected_kv=args.kv, require_lfm3=False
    )
    errors.extend(f"muse_smoke: {e}" for e in berr)
    errors.extend(check_timing_metrics("muse_smoke", rec.get("prefill"), rec.get("decode")))
    summary = {
        "decode_tok_s": rec["decode"]["tok_s"] if rec["decode"] else None,
        "prefill_tok_s": rec["prefill"]["tok_s"] if rec["prefill"] else None,
        "tokens_count": rec.get("tokens_count"),
        "tokens_sha256": rec.get("tokens_sha256"),
        "vram_gib": rec.get("vram_gib"),
        "new_gpu_faults": rec["NEW_FAULTS"],
    }
    print(f"  [muse_smoke] model={model} summary={summary} errors={errors}", flush=True)
    return {"model": model, "run": rec, "summary": summary, "errors": errors, "pass": not errors}


def fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def render_cell_md(lines: list[str], title: str, cell: dict[str, Any]) -> None:
    s = cell["summary"]
    lines.append(f"### {title}")
    lines.append("")
    lines.append(
        f"- Mode `{cell['mode']}`, KV `{cell['kv']}`, ctx `{cell['ctx']}`, "
        f"prompt `{cell['prefill_tokens_target']}` tok, gen `{cell['gen_target']}` · "
        f"ABBA order `{cell['abba_order']}` · pass=`{cell['pass']}`"
    )
    lines.append(
        f"- `TOKENS` `token_sha_equal` (4-stream token-ID SHA-256 equality, not kernel 0-ULP): "
        f"**`{s['token_sha_equal']}`** · `within_flag_sha_stable`=`{s['within_flag_sha_stable']}` · "
        f"golden prefix `{s.get('golden_prefix_expected')}` match=`{s.get('golden_prefix_match')}`"
    )
    lines.append(f"- SHA-256 prefixes: `{', '.join(h[:16] + '…' for h in s['all_tokens_sha256_equal'])}`")
    lines.append("")
    lines.append("| Flag | Fresh procs | Prefill tok/s (mean) | Decode tok/s (mean) | Prefill samples | Decode samples |")
    lines.append("|---|---:|---:|---:|---|---|")
    lines.append(
        f"| 0 (`B70_LFM3_ATTN_HD64=0`) | {s['flag0']['n_runs']} | {fmt(s['flag0']['prefill_tps_mean'])} | "
        f"{fmt(s['flag0']['decode_tps_mean'])} | {s['flag0']['prefill_tps_list']} | {s['flag0']['decode_tps_list']} |"
    )
    lines.append(
        f"| 1 (`B70_LFM3_ATTN_HD64=1`) | {s['flag1']['n_runs']} | {fmt(s['flag1']['prefill_tps_mean'])} | "
        f"{fmt(s['flag1']['decode_tps_mean'])} | {s['flag1']['prefill_tps_list']} | {s['flag1']['decode_tps_list']} |"
    )
    lines.append(
        f"| **Ratio (1 / 0)** | - | **{fmt(s['prefill_tps_ratio_1_over_0'], 4)}x** | "
        f"**{fmt(s['decode_tps_ratio_1_over_0'], 4)}x** | - | - |"
    )
    lines.append("")
    lines.append("| Pos | Flag | `[LFM3] attn_hd64=` | `q8p_moe`/`dpas`/`emb` | VRAM GiB | NEW_FAULTS | Status |")
    lines.append("|---:|---:|---|---|---:|---:|---|")
    for r in cell["runs"]:
        b = r["banner"]
        hv = (b.get("attn_hd64") or {}).get("value")
        ok = r["returncode"] == 0 and not r["banner_errors"] and r["NEW_FAULTS"] == 0
        lines.append(
            f"| {r['arm_position']} | {r['flag']} | {fmt(hv)} | "
            f"{b.get('q8p_moe')}/{b.get('dpas')}/{b.get('q8p_emb')} | "
            f"{fmt(r.get('vram_gib'))} | {r['NEW_FAULTS']} | {'OK' if ok else 'FAIL: ' + '; '.join(r['banner_errors'])} |"
        )
    if cell.get("gate_errors"):
        lines.append("")
        lines.append("Gate errors: `" + "`; `".join(cell["gate_errors"]) + "`")
    lines.append("")


def render_md(result: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = result["meta"]
    lines.append("# Wave-LFM2 (`lfm3_attn_hd64.hpp`, HD=64 Attention) Benchmark & Parity Report")
    lines.append("")
    lines.append(f"- Generated: `{meta['generated_utc']}`")
    lines.append(f"- Status: **{result['status']}** · Overall pass: `{result['pass']}`")
    lines.append(
        f"- GPU journal faults: **`TOTAL_NEW_GPU_FAULTS={result['TOTAL_NEW_GPU_FAULTS']}`** "
        "(fail-closed `journalctl -k -b --no-pager` before, during & after every run)"
    )
    lines.append(
        f"- Clean pins on every run: `B70_LFM3_ATTN_HD64_FA2=1`, `B70_GQA_SPLITK=1`, `B70_FA_XMX=1`, `--kv f16`"
    )
    if result.get("skipped"):
        lines.append(f"- Explicitly skipped stages: `{', '.join(result['skipped'])}`")
    if meta.get("interrupted"):
        lines.append(f"- Interrupted by signal: `{meta['interrupted']}`")
    if result.get("fatal_error"):
        lines.append(f"- Fatal error: `{result['fatal_error']}`")
    lines.append(f"- Binary: `{meta['binary']}` · Card: `{meta['card']}` · Git: `{meta.get('git_head', 'unknown')}`")
    lines.append(f"- Sections: `{', '.join(meta['sections'])}`")
    lines.append("")

    secs = result.get("sections", {})
    if "abba_lossless_24b" in secs:
        lines.append("## 1. `abba_lossless_24b` — Lossless 24B Exact Rollback & Golden SHA")
        lines.append("")
        render_cell_md(lines, "LFM2.5-24B-A2B `--mode lossless --kv f16` P2048/D64", secs["abba_lossless_24b"])

    if "abba_balanced_24b" in secs:
        b = secs["abba_balanced_24b"]
        lines.append("## 2. `abba_balanced_24b` — Balanced 24B P2048, P8192 Long-Context, `B70_PROF=1` & Coherence")
        lines.append("")
        render_cell_md(lines, "`--mode balanced` P2048/D64", b["p2048"])
        render_cell_md(lines, f"`--mode balanced` P{b['p8192']['prefill_tokens_target']}/D{b['p8192']['gen_target']} (ctx={b['p8192']['ctx']})", b["p8192"])
        pr = b["prof"]
        lines.append("### `B70_PROF=1` breakdown (`0,1,1,0` fresh processes)")
        lines.append("")
        lines.append(f"- Section pass: `{pr['pass']}`")
        for tag in ("lfm3_prefill", "lfm3_decode"):
            lines.append("")
            lines.append(f"#### `{tag}` top buckets (first flag=0 and flag=1 run)")
            lines.append("")
            lines.append("| Bucket | flag=0 ms/step | flag=1 ms/step | flag=0 %wall | flag=1 %wall |")
            lines.append("|---|---:|---:|---:|---:|")
            r0 = next((r for r in pr["runs"] if r["flag"] == 0), None)
            r1 = next((r for r in pr["runs"] if r["flag"] == 1), None)
            if r0 and r1:
                b0 = {x["bucket"]: x for x in r0["prof"][tag]["top_buckets"]}
                b1 = {x["bucket"]: x for x in r1["prof"][tag]["top_buckets"]}
                for name in list(b0.keys())[:10] + [k for k in b1.keys() if k not in b0][:5]:
                    x0 = b0.get(name, {})
                    x1 = b1.get(name, {})
                    lines.append(
                        f"| `{name}` | {fmt(x0.get('ms_per_step'), 3)} | {fmt(x1.get('ms_per_step'), 3)} | "
                        f"{fmt(x0.get('pct_wall'))} | {fmt(x1.get('pct_wall'))} |"
                    )
        lines.append("")
        lines.append(f"- Attention speedup & E2E ratios (1 vs 0): `{json.dumps(pr['comparison'])}`")
        lines.append("")
        coh = b["coherence"]
        lines.append(f"### Coherence (prose `--prompt`, code `--chat` chat-templated) — pass=`{coh['pass']}`")
        lines.append("")
        for c in coh["cases"]:
            lines.append(
                f"#### `{c['case']}` (`{c['prompt_flag']}`) — `token_sha_equal`={c['token_sha_equal']}, "
                f"sim={c['text_similarity_ratio']}"
            )
            for fk in ("flag0", "flag1"):
                r = c[fk]
                cc = r["coherence_check"]
                lines.append("")
                lines.append(
                    f"`{fk}` coherent=`{cc['pass']}` ({cc.get('reason')}, distinct={cc.get('distinct_word_ratio')}, "
                    f"words={cc.get('n_words')}), sha16=`{(r.get('tokens_sha256') or '')[:16]}`:"
                )
                lines.append("")
                lines.append("```text")
                lines.append((r.get("text") or "<no TEXT>")[:1200])
                lines.append("```")
            lines.append("")

    if "abba_26b" in secs:
        s26 = secs["abba_26b"]
        lines.append("## 3. `abba_26b` — `LFM2.5-2.6B-Q8_0` Lossless & Balanced")
        lines.append("")
        lines.append(f"Section pass: **`{s26['pass']}`**")
        lines.append("")
        render_cell_md(lines, "`LFM2.5-2.6B` `--mode lossless --kv f16` (golden `c476d95570196636`)", s26["modes"]["lossless"])
        render_cell_md(lines, "`LFM2.5-2.6B` `--mode balanced --kv f16`", s26["modes"]["balanced"])

    if "muse_smoke" in secs:
        ms = secs["muse_smoke"]
        lines.append("## 4. `muse_smoke` — Muse `UD-Q5_K_XL` Sanity Smoke")
        lines.append("")
        lines.append(f"- Model: `{ms['model']}` · pass: `{ms['pass']}`")
        lines.append(f"- Summary: `{json.dumps(ms['summary'])}`")
        lines.append("")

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
        description="Wave-LFM2 (lfm3_attn_hd64.hpp) fresh-server ABBA bench/parity/prof harness (Card 0).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--section",
        default="all",
        help=f"Section(s) to run: {{{','.join(SECTION_CHOICES)},all}} (comma-separated also accepted)",
    )
    parser.add_argument("--skip-muse", action="store_true", help="Skip muse_smoke (prints explicit SKIPPED line)")
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--model-24b", default=DEFAULT_MODEL_24B)
    parser.add_argument("--model-26b", default=DEFAULT_MODEL_26B)
    parser.add_argument("--model-muse", default=DEFAULT_MODEL_MUSE)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--long-ctx", type=int, default=16384, help="Minimum ctx for the P8192/D64 long-context check")
    parser.add_argument("--long-prefill-tokens", type=int, default=8192)
    parser.add_argument("--kv", default="f16", choices=("f16",))
    parser.add_argument("--gen", type=int, default=64)
    parser.add_argument("--prefill-tokens", type=int, default=2048)
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "lfm25-1x-wave2.json"), help="Output JSON receipt path")
    parser.add_argument("--out-json", default=None, help="Alias overriding --out if supplied")
    parser.add_argument("--out-md", default=None, help="Markdown report path (default: sibling .md of --out)")
    parser.add_argument("--log-dir", default="/tmp/lfm3-wave2-logs")
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument("--fault-poll-s", type=float, default=15.0)
    parser.add_argument("--coherence-gen", type=int, default=160)
    parser.add_argument("--muse-gen", type=int, default=32)
    parser.add_argument("--prof-top-n", type=int, default=25)
    args = parser.parse_args(argv)

    for opt_name, val in (("--timeout-s", args.timeout_s), ("--fault-poll-s", args.fault_poll_s)):
        if not math.isfinite(val) or val <= 0.0:
            parser.error(f"{opt_name} must be finite and strictly positive, got {val}")

    try:
        sections = parse_sections(args.section)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    skipped: list[str] = []
    if args.skip_muse and "muse_smoke" in sections:
        sections = [s for s in sections if s != "muse_smoke"]
        skipped.append("muse_smoke")
        print("SKIPPED: muse_smoke (--skip-muse)", flush=True)
    if not sections:
        parser.error("Empty --section set (no sections left to run)")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    out_json = Path(args.out_json if args.out_json else args.out)
    out_md = Path(args.out_md) if args.out_md else out_json.with_suffix(".md")
    log_dir = Path(args.log_dir)
    prompt_cache: dict[str, list[int]] = {}

    result: dict[str, Any] = {
        "title": "Wave-LFM2 HD=64 attention (lfm3_attn_hd64.hpp) ABBA benchmark",
        "status": "RUNNING",
        "pass": False,
        "TOTAL_NEW_GPU_FAULTS": 0,
        "skipped": skipped,
        "fatal_error": None,
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "binary": args.binary,
            "card": args.card,
            "model_24b": args.model_24b,
            "model_26b": args.model_26b,
            "model_muse": args.model_muse,
            "sections": sections,
            "arm_env": ARM_ENV,
            "clean_pins": {
                "B70_LFM3_ATTN_HD64_FA2": "1",
                "B70_GQA_SPLITK": "1",
                "B70_FA_XMX": "1",
                "kv": "f16",
            },
            "golden_sha_prefixes": {
                "24B-A2B_lossless": GOLDEN_24B_LOSSLESS_PREFIX,
                "2.6B_lossless": GOLDEN_26B_LOSSLESS_PREFIX,
            },
            "git_head": git_head(),
        },
        "sections": {},
    }

    exit_code = 0
    try:
        if not Path(args.binary).is_file():
            raise RuntimeError(f"Binary not found: {args.binary}")
        if ("abba_lossless_24b" in sections or "abba_balanced_24b" in sections) and not Path(args.model_24b).is_file():
            raise RuntimeError(f"Model not found: {args.model_24b}")
        if "abba_26b" in sections and not Path(args.model_26b).is_file():
            raise RuntimeError(f"Model not found: {args.model_26b}")

        # Fail-closed single continuous baseline journal probe before touching GPU; never re-baselined mid-run.
        base_hits = get_campaign_journal_baseline()
        print(f"[preflight] campaign journal fault baseline count this boot: {len(base_hits)}", flush=True)

        for sec in sections:
            check_stop_signal()
            print(f"[section] starting {sec}", flush=True)
            if sec == "abba_lossless_24b":
                sec_res = run_24b_lossless_cell(args, log_dir, prompt_cache)
            elif sec == "abba_balanced_24b":
                sec_res = run_balanced_24b_section(args, log_dir, prompt_cache)
            elif sec == "abba_26b":
                sec_res = run_26b_section(args, log_dir, prompt_cache)
            elif sec == "muse_smoke":
                sec_res = run_muse_smoke_section(args, log_dir, prompt_cache)
            else:
                raise RuntimeError(f"Unhandled section {sec}")
            result["sections"][sec] = sec_res
            if sec_res.get("pass") is not True:
                exit_code = 1
            print(f"[section] finished {sec}: pass={sec_res['pass']}", flush=True)
            result["TOTAL_NEW_GPU_FAULTS"] = _CAMPAIGN_STATE["total_new_gpu_faults"]
            result["status"] = "PARTIAL_RUNNING"
            result["pass"] = False
            write_outputs(result, out_json, out_md)

        check_stop_signal()
        result["TOTAL_NEW_GPU_FAULTS"] = _CAMPAIGN_STATE["total_new_gpu_faults"]
        all_completed = (
            bool(sections)
            and all(
                sec in result["sections"] and result["sections"][sec].get("pass") is True
                for sec in sections
            )
        )
        ok = all_completed and exit_code == 0 and result["TOTAL_NEW_GPU_FAULTS"] == 0
        result["status"] = "PASS" if ok else "FAIL"
        result["pass"] = ok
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
    except CampaignAbortError as exc:
        result["fatal_error"] = f"CAMPAIGN ABORT: {exc}"
        result["status"] = "ABORTED"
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
        if (
            result.get("status") != "PASS"
            or result["TOTAL_NEW_GPU_FAULTS"] != 0
            or not sections
            or not all(result.get("sections", {}).get(sec, {}).get("pass") is True for sec in sections)
        ):
            result["pass"] = False
            if result.get("status") == "PASS":
                result["status"] = "FAIL"
                exit_code = exit_code or 1
        write_outputs(result, out_json, out_md)

    print(f"TOTAL_NEW_GPU_FAULTS={result['TOTAL_NEW_GPU_FAULTS']}", flush=True)
    print(f"STATUS={result['status']} PASS={result['pass']} OUT_JSON={out_json} OUT_MD={out_md}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
