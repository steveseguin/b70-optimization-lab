#!/usr/bin/env python3
"""Wave-NC7 Track B live OOD + golden ABBA benchmark runner for NemoChonk-Nano-95B-A7B MTP (blk.40 draft).

Compares Wave-NC7 defaults (arm1) against the Wave-NC6 baseline (arm0) on apples-to-apples MTP runs (both arms pass
--draft <mtp.gguf> --spec K on the command line). Preserves all Astra-hardened P1-4 / P2-11 fail-closed invariants:
  - Strips and records all ambient NC5/NC6/NC7 env keys plus B70_NEMOCHONK_MTP_SPEC and B70_VERIFY_CHUNK so ambient values
    cannot silently alter arms or disable M=5/6 single-pass coverage.
  - Both arms keep NC5 and NC6 fast paths ON (q8_fast=1, shadow=shadow_mode, gdp_fuse=1; q8_fuse, hc_fuse, fast_route etc.
    on). Both arms pin B70_NEMOCHONK_RAM_INTERLEAVE=0 and B70_NEMOCHONK_DOWN_RETILE=0 (banner ram_interleave=0, down_retile=0).
  - arm0 (NC6 baseline) additionally pins B70_NEMOCHONK_Q8_V2=0, B70_NEMOCHONK_GDP_V2=0, B70_NEMOCHONK_HC_V2=0
    (effective banner q8_v2=0, gdp_v2=0, hc_v2=0). arm1 (NC7 defaults) leaves Q8_V2/GDP_V2/HC_V2 unset (default 1 ->
    banner q8_v2=1 gdp_v2=1 hc_v2=1 while parent gates hold).
  - Effective banner predicates: q8_v2 = (q8_fast && Q8_V2_env!=0), gdp_v2 = (gdp_fuse && GDP_V2_env!=0),
    hc_v2 = (hc_fuse && HC_V2_env!=0). All 11 NC6+NC7 tokens parsed strictly from '[nemochonk] card <N>:' lines ONLY
    (exact one complete name=(0|1) token per card line; no non-card fallback, no suffixes, no duplicates/conflicts).
    banner mtp and hnorm_post must agree; MTP=0 rollback requires hnorm_post=0 and absent or all-zero integer counters.
  - Non-quick rollback matrix (both regimes, 8 levers): MTP=0, Q8_V2=0, GDP_V2=0, HC_V2=0, L0_H2D=0, Q8_FAST=0, GDP_FUSE=0,
    HC_FUSE=0. Every rollback runs on arm1 and checks env, effective banner, exact golden SHA and 0 new GPU faults.
  - warm_os_cache and prewarm_ram are never mixed in means/tables (MemAvailable >= 60 GiB required for prewarm_ram).
    Independent ood_warmup_runs (arm0) are revalidated with full PREWARM/env/banner/MTP/ctx/fault/VRAM checks.
  - Supports --stage-mb (8..4096) and --spec 1..5 (K>3 keeps CLI --spec 3 and sets B70_NEMOCHONK_MTP_SPEC=K). Pre-candidate
    A/A calibration (arm_ref=0, NC6 baseline) is persisted and re-read from disk before candidates.
  - Writes results/nemochonk-1x-wave7.json by default and prints WAVE_NC7_PASS=1/0 and TOTAL_NEW_GPU_FAULTS=....

Usage:
  python3 -B scripts/bench_nemochonk_nc7.py --regime warm_os_cache --draft /path/draft.gguf --spec 3
  python3 -B scripts/bench_nemochonk_nc7.py --regime both --quick --out /tmp/nc7_quick.json
  python3 -B scripts/bench_nemochonk_nc7.py --self-test
"""

from __future__ import annotations

import argparse
import atexit
from collections import Counter
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = str(REPO_ROOT / "arcane" / "build" / "b70_engine")
FALLBACK_BIN = str(Path.home() / ".local" / "bin" / "b70_engine")
DEFAULT_MODEL = (
    "/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
    "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
)
DEFAULT_DRAFT = (
    "/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
    "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
)
DEFAULT_OUT = str(REPO_ROOT / "results" / "nemochonk-1x-wave7.json")
EXPECTED_SHA256 = "c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73"
DEFAULT_PROMPT = "The capital of France is"
GOLDEN_PROMPT_ID = "golden_france"
GOLDEN_GEN = 32
OOD_GEN = 128
OOD_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "prompt_id": "ood_code",
        "kind": "code",
        "gen": OOD_GEN,
        "prompt": (
            "Write a Python function that computes the Levenshtein edit distance between two strings "
            "using two rows of memory, and explain each loop invariant."
        ),
    },
    {
        "prompt_id": "ood_math",
        "kind": "math",
        "gen": OOD_GEN,
        "prompt": (
            "Theorem (Chinese Remainder Theorem): Find the smallest positive integer N such that "
            "N mod 7 = 3, N mod 11 = 4, and N mod 13 = 9. Proof: First, since N = 3 (mod 7), "
            "we write N = 7k + 3"
        ),
    },
    {
        "prompt_id": "ood_prose",
        "kind": "prose",
        "gen": OOD_GEN,
        "prompt": (
            "Write a quiet, atmospheric opening scene about a night-train conductor crossing a salt desert "
            "who notices a lighthouse blinking on the horizon."
        ),
    },
)

REGIMES = ("warm_os_cache", "prewarm_ram")
REGIME_PREWARM = {"warm_os_cache": "0", "prewarm_ram": "ram"}
MIN_PREWARM_RAM_GIB = 60.0
MAX_VRAM_GIB = 30.1
DEFAULT_EXPECTED_HNORM_POST = 1

NC2_KEYS = (
    "B70_NEMOCHONK_XETILE16",
    "B70_NEMOCHONK_VRAM_EXPERTS_MIB",
    "B70_NEMOCHONK_PREFETCH",
    "B70_NEMOCHONK_DIRECT_DMA",
)
MTP_ENV_KEY = "B70_NEMOCHONK_MTP"
MTP_ROLLBACK_LEVER = "B70_NEMOCHONK_MTP=0"
Q8_FAST_ENV_KEY = "B70_NEMOCHONK_Q8_FAST"
SHADOW_ENV_KEY = "B70_NEMOCHONK_MTP_SHADOW_HEAD"
GDP_FUSE_ENV_KEY = "B70_NEMOCHONK_GDP_FUSE"
Q8_FAST_ROLLBACK_LEVER = "B70_NEMOCHONK_Q8_FAST=0"
SHADOW_ROLLBACK_LEVER = "B70_NEMOCHONK_MTP_SHADOW_HEAD=0"
GDP_FUSE_ROLLBACK_LEVER = "B70_NEMOCHONK_GDP_FUSE=0"
NC6_ENV_TO_BANNER = {
    "B70_NEMOCHONK_RAM_INTERLEAVE": "ram_interleave",
    "B70_NEMOCHONK_ASYNC_H2D": "async_h2d",
    "B70_NEMOCHONK_L0_H2D": "l0_h2d",
    "B70_NEMOCHONK_Q8_FUSE": "q8_fuse",
    "B70_NEMOCHONK_BATCHED_ARGMAX": "batched_argmax",
    "B70_NEMOCHONK_DOWN_RETILE": "down_retile",
    "B70_NEMOCHONK_HC_FUSE": "hc_fuse",
    "B70_NEMOCHONK_FAST_ROUTE": "fast_route",
}
NC6_ENV_KEYS = tuple(NC6_ENV_TO_BANNER.keys())
NC6_BANNER_NAMES = tuple(NC6_ENV_TO_BANNER.values())
Q8_V2_ENV_KEY = "B70_NEMOCHONK_Q8_V2"
GDP_V2_ENV_KEY = "B70_NEMOCHONK_GDP_V2"
HC_V2_ENV_KEY = "B70_NEMOCHONK_HC_V2"
NC7_ENV_TO_BANNER = {
    Q8_V2_ENV_KEY: "q8_v2",
    GDP_V2_ENV_KEY: "gdp_v2",
    HC_V2_ENV_KEY: "hc_v2",
}
NC7_ENV_KEYS = tuple(NC7_ENV_TO_BANNER.keys())
NC7_BANNER_NAMES = tuple(NC7_ENV_TO_BANNER.values())
Q8_V2_ROLLBACK_LEVER = "B70_NEMOCHONK_Q8_V2=0"
GDP_V2_ROLLBACK_LEVER = "B70_NEMOCHONK_GDP_V2=0"
HC_V2_ROLLBACK_LEVER = "B70_NEMOCHONK_HC_V2=0"
L0_H2D_ROLLBACK_LEVER = "B70_NEMOCHONK_L0_H2D=0"
HC_FUSE_ROLLBACK_LEVER = "B70_NEMOCHONK_HC_FUSE=0"
MTP_SPEC_ENV_KEY = "B70_NEMOCHONK_MTP_SPEC"
RAM_INTERLEAVE_ENV_KEY = "B70_NEMOCHONK_RAM_INTERLEAVE"
DOWN_RETILE_ENV_KEY = "B70_NEMOCHONK_DOWN_RETILE"
RAM_INTERLEAVE_ROLLBACK_LEVER = "B70_NEMOCHONK_RAM_INTERLEAVE=0"
VERIFY_CHUNK_ENV_KEY = "B70_VERIFY_CHUNK"
NC6_ROLLBACK_LEVERS = tuple(f"{k}=0" for k in NC6_ENV_KEYS)
NC7_ROLLBACK_LEVERS = tuple(f"{k}=0" for k in NC7_ENV_KEYS)
# Exact 8-lever NC7 rollback matrix (regime-independent: ram_interleave and down_retile are 0 on arm1 in all regimes).
REQUIRED_NC7_ROLLBACK_LEVERS = (
    MTP_ROLLBACK_LEVER,
    Q8_V2_ROLLBACK_LEVER,
    GDP_V2_ROLLBACK_LEVER,
    HC_V2_ROLLBACK_LEVER,
    L0_H2D_ROLLBACK_LEVER,
    Q8_FAST_ROLLBACK_LEVER,
    GDP_FUSE_ROLLBACK_LEVER,
    HC_FUSE_ROLLBACK_LEVER,
)
ROLLBACK_LEVERS = REQUIRED_NC7_ROLLBACK_LEVERS
NC5_ENV_KEYS = (Q8_FAST_ENV_KEY, SHADOW_ENV_KEY, GDP_FUSE_ENV_KEY)
INHERITED_OVERRIDE_KEYS = (
    "B70_NEMOCHONK_ADVISE",
    "B70_NEMOCHONK_PREWARM",
    "B70_NEMOCHONK_STAGE_MB",
    "B70_NEMOCHONK_MTP_HNORM_POST",
    "B70_VRAM_CAP_MIB",
    Q8_FAST_ENV_KEY,
    SHADOW_ENV_KEY,
    GDP_FUSE_ENV_KEY,
    *NC6_ENV_KEYS,
    *NC7_ENV_KEYS,
    MTP_SPEC_ENV_KEY,
    VERIFY_CHUNK_ENV_KEY,
)
NC6_BANNER_STR_1 = " ".join(f"{n}=1" for n in NC6_BANNER_NAMES)
NC6_BANNER_STR_0 = " ".join(f"{n}=0" for n in NC6_BANNER_NAMES)
NC6_ARM1_BANNER_STR = "ram_interleave=0 async_h2d=1 l0_h2d=1 q8_fuse=1 batched_argmax=1 down_retile=0 hc_fuse=1 fast_route=1"
NC7_BANNER_STR_1 = "q8_v2=1 gdp_v2=1 hc_v2=1"
NC7_BANNER_STR_0 = "q8_v2=0 gdp_v2=0 hc_v2=0"

RE_PREFILL = re.compile(r"^PREFILL[ \t]+(\d+)[ \t]+tok[ \t]+in[ \t]+([\d.]+)[ \t]+ms[ \t]+\(([\d.]+)[ \t]+tok/s\)", re.M)
RE_DECODE = re.compile(r"^DECODE[ \t]+(\d+)[ \t]+tok[ \t]+in[ \t]+([\d.]+)[ \t]+ms[ \t]+\(([\d.]+)[ \t]+tok/s\)", re.M)
RE_TOKENS = re.compile(r"^TOKENS[ \t]+([0-9,]+)[ \t]*$", re.M)
RE_VRAM = re.compile(r"VRAM[ \t]*=[ \t]*([0-9.]+)[ \t]*GiB")
RE_NC_VRAM = re.compile(r"\[nemochonk\][ \t]+card[ \t]+\d+:[ \t]+([0-9.]+)[ \t]+GiB[ \t]+on[ \t]+the[ \t]+card")
RE_LOAD_S = re.compile(r"\|[ \t]*([0-9.]+)s[ \t]*$", re.M)
RE_NC_CARD_LINE = re.compile(r"^\[nemochonk\][ \t]+card[ \t]+\d+:")
RE_NC_MTP_BANNER_LINE = re.compile(r"^\[nemochonk\][ \t]+mtp=")
RE_NC_XETILE = re.compile(r"(?:^|\s)xetile16=(0|1)(?=\s|$)")
RE_NC_XETILE_RAW = re.compile(r"(?:^|\s)xetile16=")
RE_NC_PREFETCH = re.compile(r"(?:^|\s)prefetch=(0|1)(?=\s|$)")
RE_NC_PREFETCH_RAW = re.compile(r"(?:^|\s)prefetch=")
RE_NC_DMA = re.compile(r"(?:^|\s)direct_dma=(0|1)(?=\s|$)")
RE_NC_DMA_RAW = re.compile(r"(?:^|\s)direct_dma=")
RE_NC_SLOTS = re.compile(r"(?:^|\s)cache_slots=(\d+)(?=\s|$)")
RE_NC_SLOTS_RAW = re.compile(r"(?:^|\s)cache_slots=")
RE_NC_PREWARM = re.compile(r"(?:^|\s)prewarm=(0|mmap|ram)(?=\s|$)")
RE_NC_PREWARM_RAW = re.compile(r"(?:^|\s)prewarm=")
RE_NC_EXPERT_CACHE_LINE = re.compile(r"^\[nemochonk\][ \t]+expert cache:")
RE_NC_BANNER_MTP = re.compile(r"(?:^|\s)mtp=(\d+)(?=\s|$)")
RE_NC_BANNER_MTP_RAW = re.compile(r"(?:^|\s)mtp=")
RE_NC_BANNER_HNORM = re.compile(r"(?:^|\s)hnorm_post=(0|1)(?=\s|$)")
RE_NC_BANNER_HNORM_RAW = re.compile(r"(?:^|\s)hnorm_post=")
RE_NC_Q8_FAST = re.compile(r"(?:^|\s)q8_fast=(0|1)(?=\s|$)")
RE_NC_Q8_FAST_RAW = re.compile(r"(?:^|\s)q8_fast=")
RE_NC_SHADOW = re.compile(r"(?:^|\s)shadow=(0|1|2)(?=\s|$)")
RE_NC_SHADOW_RAW = re.compile(r"(?:^|\s)shadow=")
RE_NC_GDP_FUSE = re.compile(r"(?:^|\s)gdp_fuse=(0|1)(?=\s|$)")
RE_NC_GDP_FUSE_RAW = re.compile(r"(?:^|\s)gdp_fuse=")
RE_NC_DECODE_MTP = re.compile(r"(?:^|[\s,\[])(?:nemochonk-)?mtp=(\d+)(?=[\s,\]]|$)")
RE_NC_DECODE_MTP_RAW = re.compile(r"(?:^|[\s,\[])(?:nemochonk-)?mtp=")
NC6_RES = {name: re.compile(r"(?:^|\s)" + re.escape(name) + r"=(0|1)(?=\s|$)") for name in NC6_BANNER_NAMES}
NC6_RAW_RES = {name: re.compile(r"(?:^|\s)" + re.escape(name) + r"=") for name in NC6_BANNER_NAMES}
NC7_RES = {name: re.compile(r"(?:^|\s)" + re.escape(name) + r"=(0|1)(?=\s|$)") for name in NC7_BANNER_NAMES}
NC7_RAW_RES = {name: re.compile(r"(?:^|\s)" + re.escape(name) + r"=") for name in NC7_BANNER_NAMES}
CORE_CARD_RES = (
    ("xetile16", RE_NC_XETILE, RE_NC_XETILE_RAW),
    ("prefetch", RE_NC_PREFETCH, RE_NC_PREFETCH_RAW),
    ("direct_dma", RE_NC_DMA, RE_NC_DMA_RAW),
    ("cache_slots", RE_NC_SLOTS, RE_NC_SLOTS_RAW),
    ("q8_fast", RE_NC_Q8_FAST, RE_NC_Q8_FAST_RAW),
    ("shadow", RE_NC_SHADOW, RE_NC_SHADOW_RAW),
    ("gdp_fuse", RE_NC_GDP_FUSE, RE_NC_GDP_FUSE_RAW),
)
RE_LOADED_LINE = re.compile(r"^\[b70_engine\][ \t]+Loaded\b[^\n]*$", re.M)
RE_LOADED_CTX_TOKEN = re.compile(r"\bctx=(\d+)\b")
RE_DECODE_ONLY_LINE = re.compile(r"^DECODE[ \t]+[^\n]*$", re.M)

RE_MTP_LINE = re.compile(
    r"(\bmtp\b|\[mtp\]|\bmtp[_-][A-Za-z_]+|\bdraft(?:ing|ed|s)?\b|"
    r"accept(?:ance|ed)?[^\n]{0,30}(?:tok|ratio|rate|%|per)|tok(?:ens)?/step|avg[^\n]{0,24}accepted)",
    re.I,
)
# avg accepted drafts/step ONLY (never bare tok/step, which is emitted tokens/step = (accepted+steps)/steps).
RE_MTP_AVG_PATTERNS = (
    re.compile(r"avg[_\s]+accepted(?:[_\s]+tok(?:ens)?)?(?:[_\s]*(?:/|per)[_\s]*step)?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.I),
    re.compile(r"(?:accepted[_\s]+per[_\s]+step)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.I),
    re.compile(r"\b(?:avg_accept(?:ed)?|mean_accept(?:ed)?|accept_len)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.I),
)
# Matches 'accept=17/39 (43.6%)' AND 'accepted=19 (52.78%)' AND 'acceptance: 70.0%'.
RE_MTP_ACC_PCT = re.compile(
    r"(?:acceptance|accept[_\s]*rate|accepted|accept)\b[^%\n]{0,40}?([0-9]+(?:\.[0-9]+)?)\s*%", re.I
)
RE_MTP_ACC_RATIO = re.compile(r"(?:acceptance[_\s]*ratio|acceptance|accept[_\s]*rate|accept[_\s]*ratio)\s*[:=]\s*([0-9]*\.?[0-9]+)", re.I)
RE_MTP_DECODE_STEPS = re.compile(r"(?:^|[\s,\[])steps=(\d+)(?=[\s,\]]|$)")
RE_MTP_DECODE_STEPS_RAW = re.compile(r"(?:^|[\s,\[])steps=")
RE_MTP_DECODE_ACCEPT = re.compile(r"(?:^|[\s,\[])accept=(\d+)/(\d+)(?=[\s,\]]|$)")
RE_MTP_DECODE_ACCEPT_RAW = re.compile(r"(?:^|[\s,\[])accept=")
RE_MTP_TOK_PER_STEP = re.compile(r"(?:^|[\s,\[])tok/step=([0-9]+(?:\.[0-9]+)?)(?=[\s,\]]|$)")
RE_MTP_TOK_PER_STEP_RAW = re.compile(r"(?:^|[\s,\[])tok/step=")

JOURNAL_FAULT_RE = re.compile(
    r"GPU HANG|page fault|Engine reset|xe.*fault|CAT error|Timedout|Fault response|coredump",
    re.IGNORECASE,
)

_ACTIVE_PROCS: set[subprocess.Popen[bytes]] = set()
_STOP_SIGNAL = 0


def _register_proc(p: subprocess.Popen[bytes]) -> None:
    _ACTIVE_PROCS.add(p)


def _unregister_proc(p: subprocess.Popen[bytes] | None) -> None:
    if p is not None:
        _ACTIVE_PROCS.discard(p)


def terminate_leader_graceful(proc: subprocess.Popen[Any] | None, grace_s: float = 20.0) -> None:
    """Graceful stop of the process leader only (never killpg; never leave a server behind)."""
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
    finally:
        _unregister_proc(proc)
        for s in (proc.stdout, proc.stderr):
            try:
                if s is not None and not s.closed:
                    s.close()
            except OSError:
                pass


def cleanup_all_procs() -> None:
    for p in list(_ACTIVE_PROCS):
        terminate_leader_graceful(p, grace_s=15.0)


atexit.register(cleanup_all_procs)


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_SIGNAL
    _STOP_SIGNAL = _STOP_SIGNAL or signum


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_tokens(tokens: list[int]) -> str:
    csv_str = ",".join(str(t) for t in tokens)
    return hashlib.sha256(("TOKENS " + csv_str).encode("utf-8")).hexdigest()


def read_mem_available_gib(meminfo_path: str = "/proc/meminfo") -> float | None:
    try:
        with open(meminfo_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    kb = float(parts[1])
                    return kb / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


def parse_nc2_banner(stderr: str) -> dict[str, Any] | None:
    # prewarm= comes ONLY from '[nemochonk] expert cache:' lines (note: b70_engine prints a config line with
    # prewarm= and a separate end-of-run stats line without prewarm=). Any expert cache line carrying a raw
    # 'prewarm=' must carry strictly one well-formed token, and strictly one such line may be present across
    # all expert cache lines; unrelated '[nemochonk]' diagnostic lines never set or override prewarm.
    prewarm: str | None = None
    prewarm_vals: list[str] = []
    prewarm_bad = False
    for ln in stderr.splitlines():
        if not RE_NC_EXPERT_CACHE_LINE.match(ln):
            continue
        mpw = list(RE_NC_PREWARM.finditer(ln))
        rpw = list(RE_NC_PREWARM_RAW.finditer(ln))
        if len(rpw) == 0:
            continue
        if len(mpw) != 1 or len(rpw) != 1:
            prewarm_bad = True
            break
        prewarm_vals.append(mpw[0].group(1))
    if prewarm_bad or len(prewarm_vals) != 1:
        prewarm = None
    else:
        prewarm = prewarm_vals[0]
    # All effective banner tokens come ONLY from '[nemochonk] card <N>:' lines: each card line must carry
    # strictly one complete whitespace-delimited key=<val> token and one 'key=' occurrence (rejects missing,
    # malformed suffixes like q8_fast=0x, duplicates, and conflicts like q8_fast=0 q8_fast=1).
    card_lines = [ln for ln in stderr.splitlines() if RE_NC_CARD_LINE.match(ln)]
    if not card_lines:
        return None
    parsed_core: dict[str, list[int]] = {}
    core_bad: set[str] = set()
    for name, rx, raw_rx in CORE_CARD_RES:
        vals: list[int] = []
        bad = False
        for ln in card_lines:
            ms = list(rx.finditer(ln))
            raw_ms = list(raw_rx.finditer(ln))
            if len(ms) != 1 or len(raw_ms) != 1:
                bad = True
                break
            vals.append(int(ms[0].group(1)))
        if bad or not vals:
            core_bad.add(name)
            parsed_core[name] = []
        else:
            parsed_core[name] = vals
    # If any core/NC5 field fails strict parsing on any card line, invalidate whole banner.
    if core_bad:
        return None
    last: dict[str, Any] = {
        "xetile16": parsed_core["xetile16"][-1],
        "prefetch": parsed_core["prefetch"][-1],
        "direct_dma": parsed_core["direct_dma"][-1],
        "cache_slots": parsed_core["cache_slots"][-1],
        "prewarm": prewarm,
    }
    for name in ("xetile16", "prefetch", "direct_dma", "cache_slots", "q8_fast", "shadow", "gdp_fuse"):
        if name in core_bad:
            last[name] = None
            last[f"{name}_values"] = []
        else:
            last[name] = parsed_core[name][-1]
            last[f"{name}_values"] = parsed_core[name]
    for res_map, raw_map in ((NC6_RES, NC6_RAW_RES), (NC7_RES, NC7_RAW_RES)):
        for name, rx in res_map.items():
            raw_rx = raw_map[name]
            vals = []
            bad = False
            for ln in card_lines:
                ms = list(rx.finditer(ln))
                if len(ms) != 1 or len(list(raw_rx.finditer(ln))) != 1:
                    bad = True
                    break
                vals.append(int(ms[0].group(1)))
            last[name] = (vals[-1] if vals else None) if not bad else None
            last[f"{name}_values"] = vals if not bad else []
    return last


def expected_nc5_env_flags(arm: int, override_lever: str | None, shadow_mode: int = 2) -> dict[str, str | None]:
    """Exact expected values of the 3 NC5 env keys in the child env (None = unset). NC5 fast paths ON in both NC7 arms."""
    if type(arm) is not int or arm not in (0, 1):
        raise ValueError(f"arm must be 0 or 1, got {arm!r}")
    if type(shadow_mode) is not int or shadow_mode not in (1, 2):
        raise ValueError(f"shadow_mode must be int 1 or 2, got {shadow_mode!r}")
    out: dict[str, str | None] = {
        Q8_FAST_ENV_KEY: "0" if override_lever == Q8_FAST_ROLLBACK_LEVER else None,
        SHADOW_ENV_KEY: ("0" if override_lever == SHADOW_ROLLBACK_LEVER
                         else ("1" if shadow_mode == 1 else None)),
        GDP_FUSE_ENV_KEY: "0" if override_lever == GDP_FUSE_ROLLBACK_LEVER else None,
    }
    return out


def expected_nc6_env_flags(arm: int, override_lever: str | None, spec_k: int = 3) -> dict[str, str | None]:
    """Expected child-env values for the 8 NC6 env keys plus B70_NEMOCHONK_MTP_SPEC (spec_k 1..5).

    NC6 fast paths ON in both arms; ram_interleave and down_retile explicitly pinned =0 in both arms (R6 baseline).
    """
    if type(arm) is not int or arm not in (0, 1):
        raise ValueError(f"arm must be 0 or 1, got {arm!r}")
    if type(spec_k) is not int or spec_k not in (1, 2, 3, 4, 5):
        raise ValueError(f"spec_k must be int 1..5, got {spec_k!r}")
    out: dict[str, str | None] = {}
    for k in NC6_ENV_KEYS:
        if k in (RAM_INTERLEAVE_ENV_KEY, DOWN_RETILE_ENV_KEY):
            out[k] = "0" if override_lever != f"{k}=1" else "1"
        else:
            out[k] = "0" if override_lever == f"{k}=0" else None
    out[MTP_SPEC_ENV_KEY] = str(spec_k) if spec_k > 3 else None
    return out


def expected_nc7_env_flags(arm: int, override_lever: str | None) -> dict[str, str | None]:
    """Expected child-env values for the 3 NC7 env keys (arm0 forces all =0; arm1 leaves unset unless rollback)."""
    if type(arm) is not int or arm not in (0, 1):
        raise ValueError(f"arm must be 0 or 1, got {arm!r}")
    out: dict[str, str | None] = {k: ("0" if arm == 0 else None) for k in NC7_ENV_KEYS}
    for k in NC7_ENV_KEYS:
        if override_lever == f"{k}=0":
            out[k] = "0"
    return out


def expected_nc2_settings(arm: int, override_lever: str | None, regime: str = "warm_os_cache",
                          shadow_mode: int = 2) -> dict[str, Any]:
    """Expected effective card banner for NC5+NC6+NC7 given arm, override lever, regime and shadow_mode."""
    if regime not in REGIME_PREWARM:
        raise ValueError(f"unknown regime {regime}")
    flags = expected_nc5_env_flags(arm, override_lever, shadow_mode)
    exp: dict[str, Any] = {
        "xetile16": 1,
        "prefetch": 1,
        "direct_dma": 1 if regime == "prewarm_ram" else 0,
        "prewarm": REGIME_PREWARM[regime],
        "q8_fast": 0 if flags[Q8_FAST_ENV_KEY] == "0" else 1,
        "shadow": int(flags[SHADOW_ENV_KEY]) if flags[SHADOW_ENV_KEY] is not None else shadow_mode,
        "gdp_fuse": 0 if flags[GDP_FUSE_ENV_KEY] == "0" else 1,
    }
    cache_zero = False
    if override_lever == MTP_ROLLBACK_LEVER:
        # B70_NEMOCHONK_MTP=0 detaches the drafter entirely: mtp=nullptr -> shadow banner is Shadow::off = 0.
        exp["shadow"] = 0
    elif override_lever == "B70_NEMOCHONK_XETILE16":
        exp["xetile16"] = 0
    elif override_lever == "B70_NEMOCHONK_PREFETCH":
        exp["prefetch"] = 0
    elif override_lever == "B70_NEMOCHONK_PREFETCH=1":
        exp["prefetch"] = 1
    elif override_lever == "B70_NEMOCHONK_DIRECT_DMA":
        exp["direct_dma"] = 0
    elif override_lever == "B70_NEMOCHONK_VRAM_EXPERTS_MIB":
        cache_zero = True
    elif override_lever == "B70_NEMOCHONK_PREWARM=0":
        exp["prewarm"] = "0"
        exp["direct_dma"] = 0
    elif override_lever in (None, Q8_FAST_ROLLBACK_LEVER, SHADOW_ROLLBACK_LEVER, GDP_FUSE_ROLLBACK_LEVER,
                            *NC6_ROLLBACK_LEVERS, *NC7_ROLLBACK_LEVERS):
        pass
    else:
        raise ValueError(f"unknown override lever {override_lever}")
    exp["cache_zero"] = cache_zero
    nc6_env = expected_nc6_env_flags(arm, override_lever)
    for env_k, bname in NC6_ENV_TO_BANNER.items():
        on = nc6_env[env_k] != "0"
        if bname == "ram_interleave":
            exp[bname] = 1 if (exp["prewarm"] == "ram" and on) else 0
        elif bname in ("async_h2d", "l0_h2d"):
            exp[bname] = 1 if (exp["prefetch"] == 1 and on) else 0
        elif bname == "q8_fuse":
            exp[bname] = 1 if (exp["q8_fast"] == 1 and on) else 0
        else:
            exp[bname] = 1 if on else 0
    # NC7 effective banner predicates (parent-gated, matching nemochonk_graph.hpp q8_v2_active/gdp_v2_active/hc_v2_active):
    #   q8_v2  = (q8_fast && env!=0)   [q8_fast banner = !q8_planar.empty()]
    #   gdp_v2 = (gdp_fuse && env!=0)
    #   hc_v2  = (hc_fuse && env!=0)
    nc7_env = expected_nc7_env_flags(arm, override_lever)
    exp["q8_v2"] = 1 if (exp["q8_fast"] == 1 and nc7_env[Q8_V2_ENV_KEY] != "0") else 0
    exp["gdp_v2"] = 1 if (exp["gdp_fuse"] == 1 and nc7_env[GDP_V2_ENV_KEY] != "0") else 0
    exp["hc_v2"] = 1 if (exp["hc_fuse"] == 1 and nc7_env[HC_V2_ENV_KEY] != "0") else 0
    return exp


def verify_nc2_banner(telemetry: dict[str, Any] | None, expected: dict[str, Any]) -> tuple[bool, list[str]]:
    if not isinstance(telemetry, dict):
        return False, ["missing [nemochonk] card stderr banner with xetile16/prefetch/direct_dma/cache_slots/q8/shadow/gdp"]
    errs: list[str] = []
    for k in ("xetile16", "prefetch", "direct_dma"):
        if type(telemetry.get(k)) is not int or telemetry.get(k) != expected[k]:
            errs.append(f"{k}={telemetry.get(k)} != expected {expected[k]}")
        vals = telemetry.get(f"{k}_values")
        if not isinstance(vals, list) or not vals or any(type(x) is not int or x != expected[k] for x in vals):
            errs.append(f"{k}_values={vals!r} missing or not all strict int == {expected[k]}")
    for k in ("q8_fast", "shadow", "gdp_fuse"):
        v = telemetry.get(k)
        if type(v) is not int or v != expected[k]:
            errs.append(f"{k}={v!r} != expected {expected[k]} (strict int on [nemochonk] card line)")
        vals = telemetry.get(f"{k}_values")
        if not isinstance(vals, list) or not vals or any(type(x) is not int or x != expected[k] for x in vals):
            errs.append(f"{k}_values={vals!r} missing or not all strict int == {expected[k]}")
    for k in (*NC6_BANNER_NAMES, *NC7_BANNER_NAMES):
        v = telemetry.get(k)
        if type(v) is not int or v != expected[k]:
            errs.append(f"{k}={v!r} != expected {expected[k]} (strict int 0|1 banner token)")
        vals = telemetry.get(f"{k}_values")
        if not isinstance(vals, list) or not vals or any(type(x) is not int or x != expected[k] for x in vals):
            errs.append(f"{k}_values={vals!r} missing or not all strict int == {expected[k]}")
    def _slots_bad(v: Any) -> bool:
        if type(v) is not int:
            return True
        return v != 0 if expected["cache_zero"] else v <= 0

    if _slots_bad(telemetry.get("cache_slots")):
        if expected["cache_zero"]:
            errs.append(f"cache_slots={telemetry.get('cache_slots')} != expected 0 (cache disabled)")
        else:
            errs.append(f"cache_slots={telemetry.get('cache_slots')} not > 0 (cache should be enabled)")
    slots_vals = telemetry.get("cache_slots_values")
    if not isinstance(slots_vals, list) or not slots_vals or any(_slots_bad(v) for v in slots_vals):
        errs.append(f"cache_slots_values={slots_vals!r} missing or invalid across card lines")
    pw = telemetry.get("prewarm")
    if pw not in ("0", "mmap", "ram"):
        errs.append(f"prewarm={pw} not one of 0|mmap|ram")
    elif pw != expected["prewarm"]:
        errs.append(f"prewarm={pw} != expected {expected['prewarm']}")
    return (not errs), errs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pre_text_stdout(stdout: str) -> str:
    """Engine stdout before the TEXT marker (never model-generated text lines)."""
    m = re.search(r"^TEXT\s", stdout, re.M)
    return stdout[:m.start()] if m else stdout


def _valid_stage_mb(v: Any) -> bool:
    return type(v) is int and 8 <= v <= 4096


def _stripped_env_overrides(base_env: dict[str, str]) -> dict[str, str]:
    keys = (*NC2_KEYS, *INHERITED_OVERRIDE_KEYS, MTP_ENV_KEY, *NC5_ENV_KEYS, *NC6_ENV_KEYS, *NC7_ENV_KEYS)
    return {k: base_env[k] for k in keys if k in base_env}


def parse_mtp_telemetry(stdout: str, stderr: str) -> dict[str, Any]:
    """Extract banner mtp/hnorm_post and exact DECODE counters; derive emitted and accepted per step separately.

    Counter provenance is strict: steps, accept=A/D, tok/step and DECODE mtp= depth are read ONLY from the
    engine's '^DECODE ...' stdout lines (before TEXT), never from stderr or generated text.
    """
    pre_text = _pre_text_stdout(stdout)
    all_lines = (stdout + "\n" + stderr).splitlines()
    lines = [ln.strip() for ln in all_lines if RE_MTP_LINE.search(ln)]
    dec_lines = RE_DECODE_ONLY_LINE.findall(pre_text)
    last_dec = dec_lines[-1] if dec_lines else None

    # Strict provenance for banner mtp/hnorm_post:
    # - Require '[nemochonk] card <N>:' line(s), each with strictly 1 valid whitespace-delimited mtp= and hnorm_post=.
    # - Also validate genuine drafter banner line '^\[nemochonk\]\s+mtp=' if present, ignoring unrelated diagnostics.
    stderr_lines = stderr.splitlines()
    card_lines = [ln for ln in stderr_lines if RE_NC_CARD_LINE.match(ln)]
    drafter_lines = [ln for ln in stderr_lines if RE_NC_MTP_BANNER_LINE.match(ln)]
    banner_mtp_vals: list[int] = []
    hnorm_vals: list[int] = []
    mtp_bad = not bool(card_lines)
    hnorm_bad = not bool(card_lines)
    for ln in card_lines + drafter_lines:
        ms_m = list(RE_NC_BANNER_MTP.finditer(ln))
        rm_m = list(RE_NC_BANNER_MTP_RAW.finditer(ln))
        if len(ms_m) != 1 or len(rm_m) != 1:
            mtp_bad = True
        else:
            banner_mtp_vals.append(int(ms_m[0].group(1)))
        ms_h = list(RE_NC_BANNER_HNORM.finditer(ln))
        rm_h = list(RE_NC_BANNER_HNORM_RAW.finditer(ln))
        if len(ms_h) != 1 or len(rm_h) != 1:
            hnorm_bad = True
        else:
            hnorm_vals.append(int(ms_h[0].group(1)))
    if mtp_bad:
        banner_mtp_vals = []
    if hnorm_bad:
        hnorm_vals = []

    decode_mtp_vals: list[int] = []
    decode_mtp_bad = False

    steps: int | None = None
    accepted: int | None = None
    drafted: int | None = None
    avg_drafts: float | None = None
    emitted: float | None = None
    acc_ratio: float | None = None
    decode_counters_malformed = False
    decode_counters_errors: list[str] = []
    decode_tok_per_step_printed: float | None = None

    # Exactly one DECODE line is expected from b70_engine; extra DECODE lines could otherwise mask positive
    # rollback counters or supply conflicting depth/counters to active MTP. Fail closed on != 1.
    if len(dec_lines) != 1:
        decode_counters_malformed = True
        decode_mtp_bad = True
        decode_counters_errors.append(
            f"expected exactly 1 DECODE line in pre-TEXT stdout, found {len(dec_lines)} "
            "(extra/conflicting DECODE lines forbidden)"
        )

    # Check every DECODE line for malformed or duplicate depth/steps/accept/tok/step tokens.
    for ln in dec_lines:
        rm = list(RE_NC_DECODE_MTP_RAW.finditer(ln))
        vm = list(RE_NC_DECODE_MTP.finditer(ln))
        if len(rm) > 1 or len(rm) != len(vm):
            decode_mtp_bad = True
            decode_counters_malformed = True
            decode_counters_errors.append(f"malformed or duplicate DECODE mtp= token (raw={len(rm)}, valid={len(vm)})")
        elif len(vm) == 1:
            decode_mtp_vals.append(int(vm[0].group(1)))
        rt = list(RE_MTP_TOK_PER_STEP_RAW.finditer(ln))
        vt = list(RE_MTP_TOK_PER_STEP.finditer(ln))
        if len(rt) > 1 or len(rt) != len(vt):
            decode_counters_malformed = True
            decode_counters_errors.append(f"malformed or duplicate DECODE tok/step= token (raw={len(rt)}, valid={len(vt)})")
        elif len(vt) == 1:
            try:
                _tv = float(vt[0].group(1))
                if not math.isfinite(_tv):
                    decode_counters_malformed = True
                    decode_counters_errors.append("non-finite DECODE tok/step= token")
            except ValueError:
                decode_counters_malformed = True
                decode_counters_errors.append("non-finite DECODE tok/step= token")
        rs = list(RE_MTP_DECODE_STEPS_RAW.finditer(ln))
        vs = list(RE_MTP_DECODE_STEPS.finditer(ln))
        if len(rs) > 1 or len(rs) != len(vs):
            decode_counters_malformed = True
            decode_counters_errors.append(f"malformed or duplicate steps= token (raw={len(rs)}, valid={len(vs)})")
        ra = list(RE_MTP_DECODE_ACCEPT_RAW.finditer(ln))
        va = list(RE_MTP_DECODE_ACCEPT.finditer(ln))
        if len(ra) > 1 or len(ra) != len(va):
            decode_counters_malformed = True
            decode_counters_errors.append(f"malformed or duplicate accept= token (raw={len(ra)}, valid={len(va)})")
    if decode_mtp_bad:
        decode_mtp_vals = []

    # Real b70_engine DECODE line: 'DECODE  32 tok ... [kv=f16, ..., nemochonk-mtp=3, steps=14, tok/step=2.21, accept=17/39 ...]'
    if last_dec is not None and not decode_counters_malformed:
        vs = list(RE_MTP_DECODE_STEPS.finditer(last_dec))
        va = list(RE_MTP_DECODE_ACCEPT.finditer(last_dec))
        if len(vs) == 1:
            steps = int(vs[0].group(1))
        if len(va) == 1:
            accepted = int(va[0].group(1))
            drafted = int(va[0].group(2))
        if steps is not None and accepted is not None and steps > 0:
            avg_drafts = accepted / steps
            emitted = (accepted + steps) / steps
        if accepted is not None and drafted is not None and drafted > 0:
            acc_ratio = accepted / drafted
        mtps = RE_MTP_TOK_PER_STEP.search(last_dec)
        if mtps:
            try:
                v = float(mtps.group(1))
                if math.isfinite(v):
                    decode_tok_per_step_printed = v
                    if emitted is None:
                        emitted = v
                else:
                    decode_counters_malformed = True
                    decode_counters_errors.append("non-finite DECODE tok/step= token")
            except ValueError:
                decode_counters_malformed = True
                decode_counters_errors.append("non-finite DECODE tok/step= token")

    if avg_drafts is None:
        for ln in all_lines:
            for pat in RE_MTP_AVG_PATTERNS:
                m = pat.search(ln)
                if m:
                    try:
                        v = float(m.group(1))
                        if math.isfinite(v):
                            avg_drafts = v
                    except ValueError:
                        pass
                    break
            if avg_drafts is not None:
                break

    if acc_ratio is None:
        for ln in all_lines:
            mp = RE_MTP_ACC_PCT.search(ln)
            if mp:
                try:
                    v = float(mp.group(1)) / 100.0
                    if math.isfinite(v):
                        acc_ratio = v
                        break
                except ValueError:
                    pass
    if acc_ratio is None:
        for ln in all_lines:
            mr = RE_MTP_ACC_RATIO.search(ln)
            if mr:
                try:
                    v = float(mr.group(1))
                    if math.isfinite(v):
                        acc_ratio = v / 100.0 if v > 1.0 else v
                        break
                except ValueError:
                    pass

    return {
        "line_count": len(lines),
        "lines": lines[:120],
        "steps": steps,
        "accepted": accepted,
        "drafted": drafted,
        "avg_accepted_drafts_per_step": avg_drafts,
        "emitted_tok_per_step": emitted,
        "decode_tok_per_step_printed": decode_tok_per_step_printed,
        "avg_accepted_tok_per_step": avg_drafts,
        "acceptance_ratio": acc_ratio,
        "banner_mtp": banner_mtp_vals[-1] if banner_mtp_vals else None,
        "banner_mtp_values": banner_mtp_vals,
        "decode_mtp": decode_mtp_vals[-1] if decode_mtp_vals else None,
        "decode_mtp_values": decode_mtp_vals,
        "hnorm_post": hnorm_vals[-1] if hnorm_vals else None,
        "hnorm_post_values": hnorm_vals,
        "decode_counters_malformed": decode_counters_malformed,
        "decode_counters_errors": decode_counters_errors,
    }


def parse_engine_output(stdout: str, stderr: str, expected_sha: str | None = EXPECTED_SHA256) -> dict[str, Any]:
    pre_text = _pre_text_stdout(stdout)
    banner_stream = pre_text + "\n" + stderr
    pm = list(RE_PREFILL.finditer(pre_text))
    dm = list(RE_DECODE.finditer(pre_text))
    tm = list(RE_TOKENS.finditer(pre_text))
    vram_vals = [float(m.group(1)) for m in RE_VRAM.finditer(banner_stream)]
    vram_vals.extend(float(m.group(1)) for m in RE_NC_VRAM.finditer(stderr))
    load_vals = [float(m.group(1)) for m in RE_LOAD_S.finditer(banner_stream)]

    prefill = {"n": int(pm[-1].group(1)), "ms": float(pm[-1].group(2)), "tok_s": float(pm[-1].group(3))} if pm else None
    decode = {"n": int(dm[-1].group(1)), "ms": float(dm[-1].group(2)), "tok_s": float(dm[-1].group(3))} if dm else None
    tokens = [int(x) for x in tm[-1].group(1).split(",") if x != ""] if tm else None
    tok_sha = sha256_tokens(tokens) if tokens is not None else None
    if expected_sha is not None:
        sha_ok = tok_sha is not None and tok_sha == expected_sha
    else:
        sha_ok = tok_sha is not None

    text = None
    tpos = re.search(r"(?:^|\n)TEXT ", stdout)
    if tpos is not None:
        text = stdout[tpos.end():].rstrip("\r\n")

    prof_lines = [ln.strip() for ln in banner_stream.splitlines() if ln.startswith("[B70_PROF")]
    ctx_vals = [
        int(cm.group(1))
        for lm in RE_LOADED_LINE.finditer(banner_stream)
        for cm in RE_LOADED_CTX_TOKEN.finditer(lm.group(0))
    ]
    mtp_tel = parse_mtp_telemetry(stdout, stderr)

    return {
        "prefill": prefill,
        "decode": decode,
        "tokens_count": len(tokens) if tokens is not None else None,
        "tokens_sha256": tok_sha,
        "expected_sha256": expected_sha,
        "sha256_match": sha_ok,
        "vram_gib": max(vram_vals) if vram_vals else None,
        "loaded_ctx": ctx_vals[-1] if ctx_vals else None,
        "loaded_ctx_values": ctx_vals,
        "hnorm_post": mtp_tel["hnorm_post"],
        "load_s": load_vals[-1] if load_vals else None,
        "text": text,
        "prof_line_count": len(prof_lines),
        "prof_lines_sample": prof_lines[:80],
        "mtp_telemetry": mtp_tel,
    }


def find_sudo_password_file() -> Path | None:
    for p in (Path("/home/steve/SUDOPASSWORD.txt"), Path("/home/steve/SUDO_PASSWORD.txt")):
        if p.is_file() and os.access(p, os.R_OK):
            return p
    return None


def read_kernel_journal() -> tuple[list[str] | None, str | None]:
    attempts: list[str] = []
    try:
        res = subprocess.run(
            ["journalctl", "-k", "-b", "--no-pager"],
            text=True, capture_output=True, timeout=60, check=False,
        )
        lines = (res.stdout or "").splitlines()
        if res.returncode == 0 and any(ln.strip() and not ln.startswith("-- ") for ln in lines):
            return lines, None
        attempts.append(f"plain journalctl rc={res.returncode} lines={len(lines)} stderr={(res.stderr or '')[-200:]}")
    except (OSError, subprocess.SubprocessError) as exc:
        attempts.append(f"plain journalctl exception: {exc}")

    pw_file = find_sudo_password_file()
    if pw_file is not None:
        try:
            pw = pw_file.read_text(encoding="utf-8").strip()
            res = subprocess.run(
                ["sudo", "-S", "-p", "", "journalctl", "-k", "-b", "--no-pager"],
                input=pw + "\n", text=True, capture_output=True, timeout=60, check=False,
            )
            lines = (res.stdout or "").splitlines()
            if res.returncode == 0 and any(ln.strip() and not ln.startswith("-- ") for ln in lines):
                return lines, None
            attempts.append(f"sudo journalctl rc={res.returncode} stderr={(res.stderr or '')[-200:]}")
        except (OSError, subprocess.SubprocessError) as exc:
            attempts.append(f"sudo journalctl exception: {exc}")
    else:
        attempts.append("no readable sudo password file found for fallback")

    return None, "kernel journal unavailable (fails qualification); details: " + " | ".join(attempts)


def fault_counter(lines: list[str] | None) -> Counter[str] | None:
    if lines is None:
        return None
    return Counter(ln for ln in lines if JOURNAL_FAULT_RE.search(ln))


def journal_fault_count(c: Counter[str] | None) -> int | None:
    return sum(c.values()) if c is not None else None


def counter_delta_count(base: Counter[str] | None, cur: Counter[str] | None) -> int | None:
    if base is None or cur is None:
        return None
    delta = cur - base
    return sum(delta.values())


def source_oneapi_env(setvars: str | None, no_source: bool) -> tuple[dict[str, str], str]:
    env = os.environ.copy()
    if no_source:
        return env, "oneAPI sourcing skipped by --no-source-oneapi (caller environment used)"
    sv = setvars or os.environ.get("ONEAPI_SETVARS") or "/opt/intel/oneapi/setvars.sh"
    if not Path(sv).is_file():
        return env, f"oneAPI setvars {sv} not found; using caller environment"
    try:
        res = subprocess.run(
            ["bash", "-c", 'source "$1" >/dev/null 2>&1 && env -0', "bash", sv],
            capture_output=True, timeout=90, check=False,
        )
        if res.returncode == 0 and res.stdout:
            out: dict[str, str] = {}
            for item in res.stdout.decode("utf-8", errors="replace").split("\x00"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    out[k] = v
            if out:
                return out, f"sourced oneAPI from {sv}"
            return env, f"sourcing {sv} produced empty env; using caller environment"
        return env, f"sourcing {sv} failed rc={res.returncode}; using caller environment"
    except (OSError, subprocess.SubprocessError) as exc:
        return env, f"sourcing {sv} raised {exc}; using caller environment"


def arm_env(base_env: dict[str, str], arm: int, *, prof: bool = False,
            override_lever: str | None = None, card: int = 0, regime: str = "warm_os_cache",
            stage_mb: int | None = None, shadow_mode: int = 2, spec_k: int = 3) -> dict[str, str]:
    if type(spec_k) is not int or spec_k not in (1, 2, 3, 4, 5):
        raise ValueError(f"spec_k must be int 1..5, got {spec_k!r}")
    if regime not in REGIME_PREWARM:
        raise ValueError(f"unknown regime {regime}")
    if type(arm) is not int or arm not in (0, 1):
        raise ValueError(f"arm must be 0 or 1, got {arm}")
    if type(shadow_mode) is not int or shadow_mode not in (1, 2):
        raise ValueError(f"shadow_mode must be int 1 or 2, got {shadow_mode!r}")
    if stage_mb is not None and not _valid_stage_mb(stage_mb):
        raise ValueError(f"stage_mb {stage_mb!r} not int in 8..4096")
    env = dict(base_env)
    for k in (*NC2_KEYS, *INHERITED_OVERRIDE_KEYS, "B70_NEMOCHONK_PREWARM", "B70_PROF", MTP_ENV_KEY,
              *NC5_ENV_KEYS, *NC6_ENV_KEYS, *NC7_ENV_KEYS, MTP_SPEC_ENV_KEY, VERIFY_CHUNK_ENV_KEY):
        env.pop(k, None)
    if stage_mb is not None:
        env["B70_NEMOCHONK_STAGE_MB"] = str(stage_mb)
    env["B70_PROF"] = "1" if prof else "0"
    env["B70_NEMOCHONK_PREWARM"] = REGIME_PREWARM[regime]
    env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{card}"
    # Both arms leave NC2_KEYS and B70_NEMOCHONK_MTP unset -> MTP active via --draft, xetile/prefetch/dma defaults on.
    for k, v in expected_nc5_env_flags(arm, override_lever, shadow_mode).items():
        if v is not None:
            env[k] = v
    if override_lever is not None:
        if override_lever in (Q8_FAST_ROLLBACK_LEVER, SHADOW_ROLLBACK_LEVER, GDP_FUSE_ROLLBACK_LEVER):
            k, v = override_lever.split("=", 1)
            env[k] = v
        elif override_lever == "B70_NEMOCHONK_PREFETCH=1":
            env["B70_NEMOCHONK_PREFETCH"] = "1"
        elif override_lever in NC2_KEYS:
            env[override_lever] = "0"
        elif override_lever == "B70_NEMOCHONK_PREWARM=0":
            env["B70_NEMOCHONK_PREWARM"] = "0"
        elif override_lever == MTP_ROLLBACK_LEVER:
            env[MTP_ENV_KEY] = "0"
        elif override_lever in (*NC6_ROLLBACK_LEVERS, *NC7_ROLLBACK_LEVERS):
            k, v = override_lever.split("=", 1)
            env[k] = v
        else:
            raise ValueError(f"unknown rollback lever {override_lever}")
    for k, v in expected_nc6_env_flags(arm, override_lever, spec_k).items():
        if v is not None:
            env[k] = v
    for k, v in expected_nc7_env_flags(arm, override_lever).items():
        if v is not None:
            env[k] = v
    return env


def summarize_env(env: dict[str, str]) -> dict[str, Any]:
    return {
        k: env.get(k)
        for k in (*NC2_KEYS, "B70_NEMOCHONK_PREWARM", "B70_PROF", "ONEAPI_DEVICE_SELECTOR", MTP_ENV_KEY,
                  "B70_NEMOCHONK_STAGE_MB", "B70_NEMOCHONK_MTP_HNORM_POST", *NC5_ENV_KEYS,
                  *NC6_ENV_KEYS, *NC7_ENV_KEYS, MTP_SPEC_ENV_KEY, VERIFY_CHUNK_ENV_KEY)
    }


def build_engine_cmd(bin_path: str, model_path: str, draft_path: str, spec_k: int, *, arm: int,
                     prompt_text: str, gen: int, ctx: int, override_lever: str | None = None) -> list[str]:
    if type(arm) is not int or arm not in (0, 1):
        raise ValueError(f"arm must be 0 or 1, got {arm}")
    cmd = [
        str(bin_path),
        "--model", str(model_path),
        "--card", "0",
        "--ctx", str(ctx),
        "--kv", "f16",
        "--mode", "lossless",
        "--gen", str(gen),
        "--prompt", prompt_text,
    ]
    # Apples-to-apples Wave-NC5 vs Wave-NC4 MTP: BOTH arms carry --draft/--spec; rollback levers are env-only.
    if type(spec_k) is not int or spec_k not in (1, 2, 3, 4, 5):
        raise ValueError(f"spec_k must be int 1..5, got {spec_k!r}")
    # b70_engine CLI hands off B70_NEMOCHONK_MTP_K (1..3); for K=4/5 Track A's B70_NEMOCHONK_MTP_SPEC overrides it.
    cmd += ["--draft", str(draft_path), "--spec", str(min(int(spec_k), 3))]
    return cmd


def abba_order_for(quick: bool) -> list[int]:
    return [0, 1] if quick else [0, 1, 1, 0]


def rollback_levers_for(regime: str, quick: bool) -> list[str]:
    """NC7 rollback levers (each toggles a real 1->0 feature/banner on arm1 in that regime)."""
    if regime not in REGIME_PREWARM:
        raise ValueError(f"unknown regime {regime}")
    if quick:
        return [MTP_ROLLBACK_LEVER]
    # ram_interleave and down_retile are already 0 on arm1 in BOTH regimes; never schedule their =0 rollbacks.
    return list(REQUIRED_NC7_ROLLBACK_LEVERS)


def compute_expected_run_count(args: argparse.Namespace, regimes: list[str]) -> int:
    skip_rollback = bool(getattr(args, "skip_rollback", False))
    skip_prof = bool(getattr(args, "skip_prof", False))
    skip_long_ctx = bool(getattr(args, "skip_long_ctx", False))
    skip_ood = bool(getattr(args, "skip_ood", False))
    quick = bool(args.quick)
    aa_runs = 2 * int(args.aa_pairs)
    order_len = len(abba_order_for(quick))
    total = 0
    for r in regimes:
        n = 1 + aa_runs               # untimed warmup + A/A arm_ref runs
        n += order_len                # golden ABBA
        if not skip_ood:
            n += len(OOD_PROMPTS) * order_len
        if not skip_prof:
            n += 1 if quick else 2
        if not skip_rollback:
            n += len(rollback_levers_for(r, quick))
        if not skip_long_ctx and not quick:
            n += 1
        total += n
    return total


def _valid_floor(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and 0.0 < float(val) <= 1.0


def _valid_pos_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) > 0.0


def _collect_regime_aa_thresholds(receipt: dict[str, Any]) -> tuple[dict[str, tuple[Any, Any]], list[str]]:
    errs: list[str] = []
    out: dict[str, tuple[Any, Any]] = {}
    regimes_block = receipt.get("regimes")
    if isinstance(regimes_block, dict) and regimes_block:
        for rname, rdata in regimes_block.items():
            if not isinstance(rdata, dict):
                errs.append(f"regimes[{rname}] not an object")
                continue
            out[rname] = (rdata.get("aa_calibration"), rdata.get("preregistered_thresholds"))
        return out, errs
    aa = receipt.get("aa_calibration")
    th = receipt.get("preregistered_thresholds")
    if isinstance(aa, dict) and isinstance(aa.get("per_regime"), dict):
        per_aa = aa["per_regime"]
        per_th = (th or {}).get("per_regime", {}) if isinstance(th, dict) else {}
        for rname, aval in per_aa.items():
            out[rname] = (aval, per_th.get(rname) if isinstance(per_th, dict) else None)
        return out, errs
    regime_name = receipt.get("single_regime") or receipt.get("regime") or "warm_os_cache"
    out[str(regime_name)] = (aa, th)
    return out, errs


def _num_close(val: Any, target: float, tol: float = 1e-9) -> bool:
    return (
        isinstance(val, (int, float)) and not isinstance(val, bool)
        and math.isfinite(val) and abs(float(val) - float(target)) <= tol
    )


def _list_close(val: Any, target: list[float], tol: float = 1e-12) -> bool:
    return (
        isinstance(val, list) and len(val) == len(target)
        and all(_num_close(v, t, tol) for v, t in zip(val, target))
    )


def _flag_int_values(cmd: Any, flag: str) -> list[int] | None:
    if not isinstance(cmd, list):
        return None
    out: list[int] = []
    i = 0
    while i < len(cmd):
        if cmd[i] == flag:
            if i + 1 >= len(cmd) or not isinstance(cmd[i + 1], str) or not re.fullmatch(r"-?\d+", cmd[i + 1]):
                return None
            out.append(int(cmd[i + 1]))
            i += 2
        else:
            i += 1
    return out


def ctx_agreement_errors(rec: dict[str, Any], expected_ctx: int) -> list[str]:
    """Cross-check requested ctx field, argv --ctx and engine-reported loaded ctx (all must equal expected_ctx)."""
    errs: list[str] = []
    rec_ctx = rec.get("ctx")
    if type(rec_ctx) is not int or rec_ctx != expected_ctx:
        errs.append(f"recorded ctx {rec_ctx!r} != expected ctx {expected_ctx}")
    argv_ctx = _flag_int_values(rec.get("cmd"), "--ctx")
    if not argv_ctx or any(v != expected_ctx for v in argv_ctx):
        errs.append(f"argv --ctx {argv_ctx} != expected ctx {expected_ctx} (or missing/malformed)")
    loaded_ctx = rec.get("loaded_ctx")
    loaded_vals = rec.get("loaded_ctx_values")
    if type(loaded_ctx) is not int or loaded_ctx != expected_ctx:
        errs.append(f"engine loaded ctx {loaded_ctx!r} != expected ctx {expected_ctx}")
    if (
        not isinstance(loaded_vals, list) or not loaded_vals
        or any(type(v) is not int or v != expected_ctx for v in loaded_vals)
    ):
        errs.append(f"engine reported ctx values {loaded_vals!r} do not all equal {expected_ctx}")
    return errs


def _opt_zero_int(v: Any) -> bool:
    return v is None or (type(v) is int and v == 0)


def mtp_agreement_errors(rec: dict[str, Any], requested_depth: int,
                         expected_hnorm_post: int = DEFAULT_EXPECTED_HNORM_POST) -> list[str]:
    """Observed MTP agreement across cmd, env, banner mtp/hnorm_post and DECODE counters (both NC5 arms run MTP)."""
    errs: list[str] = []
    if type(requested_depth) is not int or requested_depth not in (1, 2, 3, 4, 5):
        return [f"invalid requested_depth {requested_depth!r}"]
    if type(expected_hnorm_post) is not int or expected_hnorm_post not in (0, 1):
        return [f"invalid expected_hnorm_post {expected_hnorm_post!r}"]
    cmd = rec.get("cmd") if isinstance(rec.get("cmd"), list) else []
    env = rec.get("env") if isinstance(rec.get("env"), dict) else {}
    arm = rec.get("arm")
    lever = rec.get("override_lever")
    mt = rec.get("mtp_telemetry") if isinstance(rec.get("mtp_telemetry"), dict) else {}
    banner_mtp = mt.get("banner_mtp")
    banner_vals = mt.get("banner_mtp_values")
    hnorm = mt.get("hnorm_post")
    hnorm_vals = mt.get("hnorm_post_values")
    decode_mtp = mt.get("decode_mtp")
    decode_vals = mt.get("decode_mtp_values")
    steps = mt.get("steps")
    accepted = mt.get("accepted")
    drafted = mt.get("drafted")
    spec_vals = _flag_int_values(cmd, "--spec")
    has_draft_flag = "--draft" in cmd
    draft_flag_valid = bool(has_draft_flag) and all(
        i + 1 < len(cmd) and isinstance(cmd[i + 1], str) and cmd[i + 1] != "" and not cmd[i + 1].startswith("--")
        for i, x in enumerate(cmd) if x == "--draft"
    )
    env_mtp = env.get(MTP_ENV_KEY)

    if type(arm) is not int or arm not in (0, 1):
        return [f"arm {arm!r} not int 0 or 1 for MTP agreement"]
    if bool(rec.get("draft_cli")) != has_draft_flag:
        errs.append(f"draft_cli={rec.get('draft_cli')!r} disagrees with --draft presence {has_draft_flag}")
    if env.get("B70_NEMOCHONK_MTP_HNORM_POST") is not None:
        errs.append(f"record env carries forbidden B70_NEMOCHONK_MTP_HNORM_POST override {env.get('B70_NEMOCHONK_MTP_HNORM_POST')!r}")
    exp_mspec = str(requested_depth) if requested_depth > 3 else None
    if env.get(MTP_SPEC_ENV_KEY) != exp_mspec:
        errs.append(f"env {MTP_SPEC_ENV_KEY}={env.get(MTP_SPEC_ENV_KEY)!r} != expected {exp_mspec!r}")
    if decode_mtp is not None and banner_mtp is not None and decode_mtp != banner_mtp:
        errs.append(f"DECODE mtp={decode_mtp!r} disagrees with banner mtp={banner_mtp!r}")
    if decode_vals is not None and isinstance(decode_vals, list) and decode_vals:
        if decode_mtp is None or any(type(v) is not int or v != decode_mtp for v in decode_vals):
            errs.append(f"conflicting DECODE mtp values {decode_vals}")
    if hnorm_vals is not None and isinstance(hnorm_vals, list) and hnorm_vals:
        if hnorm is None or any(type(v) is not int or v != hnorm for v in hnorm_vals):
            errs.append(f"conflicting banner hnorm_post values {hnorm_vals}")
    if mt.get("decode_counters_malformed") is True:
        dc_errs = mt.get("decode_counters_errors") or ["malformed or duplicate DECODE counter token"]
        errs.append("DECODE counter token malformed/duplicate: " + "; ".join(str(x) for x in dc_errs))

    if lever == MTP_ROLLBACK_LEVER:
        if rec.get("draft_cli") is not True or not draft_flag_valid or spec_vals != [min(3, requested_depth)]:
            errs.append("rollback draft_cli/--draft/--spec K disagreement")
        if env_mtp != "0":
            errs.append(f"rollback env {MTP_ENV_KEY}={env_mtp!r} != '0'")
        if (
            type(banner_mtp) is not int or banner_mtp != 0
            or not banner_vals or any(type(v) is not int or v != 0 for v in banner_vals)
        ):
            errs.append(f"rollback banner mtp {banner_mtp!r} != 0")
        cnts = (steps, accepted, drafted)
        if not (all(c is None for c in cnts) or all(type(c) is int and c == 0 for c in cnts)):
            errs.append(
                f"rollback has positive drafting telemetry or incomplete counters: "
                f"steps={steps} accepted={accepted} drafted={drafted} (all must be absent or exact int 0)"
            )
        if not _opt_zero_int(decode_mtp):
            errs.append(f"rollback DECODE mtp {decode_mtp!r} not 0/None")
        if rec.get("fallback") is not True or rec.get("mtp_expected_active") is not False:
            errs.append("rollback fallback/mtp_expected_active flags wrong")
        if rec.get("sha256_match") is not True or rec.get("tokens_sha256") != EXPECTED_SHA256:
            errs.append("rollback golden SHA match missing")
        if type(hnorm) is not int or hnorm != 0 or not isinstance(hnorm_vals, list) or not hnorm_vals \
                or any(type(v) is not int or v != 0 for v in hnorm_vals):
            errs.append(f"rollback banner hnorm_post {hnorm!r} values {hnorm_vals!r} must all be strict int 0")
    else:  # active MTP: BOTH arm0 (NC4 MTP baseline) and arm1 (NC5 candidate), plus non-MTP rollback levers
        if rec.get("draft_cli") is not True or not draft_flag_valid or spec_vals != [min(3, requested_depth)]:
            errs.append(f"active arm{arm} missing --draft or --spec {requested_depth} / draft_cli mismatch")
        if env_mtp is not None:
            errs.append(f"non-MTP-rollback env carries {MTP_ENV_KEY}={env_mtp!r} (must be unset)")
        if (
            type(banner_mtp) is not int or banner_mtp != requested_depth
            or not banner_vals or any(type(v) is not int or v != requested_depth for v in banner_vals)
        ):
            if arm == 0:
                errs.append(f"arm0 banner mtp {banner_mtp!r} != requested_depth {requested_depth}")
            else:
                errs.append(f"active banner mtp {banner_mtp!r} != requested_depth {requested_depth}")
        if type(hnorm) is not int or hnorm not in (0, 1):
            errs.append(f"active banner hnorm_post {hnorm!r} not int 0|1")
        elif hnorm != expected_hnorm_post:
            errs.append(f"active banner hnorm_post {hnorm} != expected_hnorm_post {expected_hnorm_post}")
        if (
            not isinstance(hnorm_vals, list) or not hnorm_vals
            or any(type(v) is not int or v != expected_hnorm_post for v in hnorm_vals)
        ):
            errs.append(f"active banner hnorm_post values {hnorm_vals!r} missing or not all == {expected_hnorm_post}")
        if (
            type(decode_mtp) is not int or decode_mtp != requested_depth or decode_mtp == 0
            or not decode_vals or any(type(v) is not int or v != requested_depth for v in decode_vals)
        ):
            errs.append(f"active DECODE mtp {decode_mtp!r} != requested_depth {requested_depth} (or missing)")
        if not all(type(v) is int for v in (steps, accepted, drafted)):
            errs.append(f"active MTP telemetry missing integer counters steps={steps} accepted={accepted} drafted={drafted}")
        elif not (steps > 0 and drafted > 0 and 0 <= accepted <= drafted <= requested_depth * steps):
            errs.append(
                f"active counters out of range steps={steps} accepted={accepted} drafted={drafted} K={requested_depth}"
            )
        else:
            gen_toks = rec.get("tokens_count")
            dec_n = rec.get("decode").get("n") if isinstance(rec.get("decode"), dict) else None
            rec_gen = rec.get("gen")
            if type(gen_toks) is not int or accepted + steps != gen_toks - 1:
                errs.append(f"active accepted+steps ({accepted}+{steps}) != generated_tokens-1 ({gen_toks!r}-1)")
            if (type(rec_gen) is int and type(gen_toks) is int and gen_toks != rec_gen) or (
                type(dec_n) is int and type(gen_toks) is int and dec_n != gen_toks
            ):
                errs.append(f"tokens_count {gen_toks} disagrees with gen {rec_gen} / decode.n {dec_n}")
            if not _num_close(mt.get("avg_accepted_drafts_per_step"), accepted / steps):
                errs.append("avg_accepted_drafts_per_step inconsistent with accepted/steps")
            if not _num_close(mt.get("emitted_tok_per_step"), (accepted + steps) / steps):
                errs.append("emitted_tok_per_step inconsistent with (accepted+steps)/steps")
            printed_tps = mt.get("decode_tok_per_step_printed")
            if printed_tps is not None and (
                not isinstance(printed_tps, (int, float)) or isinstance(printed_tps, bool)
                or not math.isfinite(printed_tps)
                or abs(float(printed_tps) - (accepted + steps) / steps) > 0.015
            ):
                errs.append(
                    f"DECODE printed tok/step={printed_tps} inconsistent with (accepted+steps)/steps "
                    f"({(accepted + steps) / steps:.4f}, tolerance 0.015)"
                )
            if not _num_close(mt.get("acceptance_ratio"), accepted / drafted):
                errs.append("acceptance_ratio inconsistent with accepted/drafted")
        if rec.get("mtp_expected_active") is not True:
            errs.append(f"active arm{arm} mtp_expected_active != True")
        if rec.get("fallback") is True:
            errs.append(f"active arm{arm} fallback flag True without MTP=0 rollback lever")
    return errs


def _is_strict_zero_int(val: Any) -> bool:
    return type(val) is int and val == 0


def _parse_iso_utc(val: Any) -> datetime | None:
    if not isinstance(val, str) or not val:
        return None
    try:
        dt = datetime.fromisoformat(val)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt


def evaluate_fail_closed(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Independent fail-closed verdict on a receipt dict. Never trusts stored ratios, flags or summaries alone."""
    errs: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt is not a dict"]

    # 1. Journal: strict integer faults, permanent journal_failed False, no abort.
    if receipt.get("journal_available") is not True:
        errs.append("journal unavailable or journal_available != True (fail-closed)")
    if receipt.get("journal_failed") is not False:
        errs.append(f"journal_failed={receipt.get('journal_failed')!r} != False (permanent outage fails qualification)")
    if not _is_strict_zero_int(receipt.get("TOTAL_NEW_GPU_FAULTS")):
        errs.append(f"TOTAL_NEW_GPU_FAULTS={receipt.get('TOTAL_NEW_GPU_FAULTS')!r} != int 0 (bool/missing/nonzero rejected)")
    if receipt.get("journal_qualification_ok") is not True:
        errs.append(f"journal_qualification_ok={receipt.get('journal_qualification_ok')!r} != True")
    if receipt.get("aborted_reason") is not None:
        errs.append(f"aborted_reason set: {receipt.get('aborted_reason')}")

    # 2. A/A calibration, formula-exact preregistered floor, and per-regime timestamps.
    if receipt.get("preregistered_thresholds_written_before_candidates") is not True:
        errs.append("preregistered_thresholds_written_before_candidates != True")
    if _parse_iso_utc(receipt.get("candidate_arms_started_utc")) is None:
        errs.append("candidate_arms_started_utc missing or invalid ISO-8601 timestamp")

    pairs, map_errs = _collect_regime_aa_thresholds(receipt)
    errs.extend(map_errs)
    if not pairs:
        errs.append("no regime A/A calibration entries found")
    regimes_block = receipt.get("regimes") if isinstance(receipt.get("regimes"), dict) else {}
    skip_flags = receipt.get("skip_flags") if isinstance(receipt.get("skip_flags"), dict) else None
    if skip_flags is None:
        errs.append("skip_flags missing or not an object")
    skip_flags = skip_flags or {}
    for sk in ("skip_rollback", "skip_prof", "skip_long_ctx", "skip_ood"):
        if type(skip_flags.get(sk)) is not bool:
            errs.append(f"skip_flags[{sk!r}]={skip_flags.get(sk)!r} not strict bool")
    quick = bool(receipt.get("quick"))
    requested_spec = receipt.get("spec")
    if type(requested_spec) is not int or requested_spec not in (1, 2, 3, 4, 5):
        errs.append(f"receipt spec={requested_spec!r} invalid (must be int 1..5)")
        requested_spec = 3
    if receipt.get("abba_ctx", 4096) != 4096 or receipt.get("long_ctx", 32768) != 32768:
        errs.append(f"receipt abba_ctx/long_ctx {receipt.get('abba_ctx')}/{receipt.get('long_ctx')} != 4096/32768")
    stored_vram_cap = receipt.get("vram_cap_gib", MAX_VRAM_GIB)
    if (
        not isinstance(stored_vram_cap, (int, float)) or isinstance(stored_vram_cap, bool)
        or not math.isfinite(stored_vram_cap) or stored_vram_cap <= 0 or stored_vram_cap > MAX_VRAM_GIB
    ):
        errs.append(f"invalid vram_cap_gib {stored_vram_cap!r} (must be in (0, {MAX_VRAM_GIB}] GiB)")
    vram_cap = MAX_VRAM_GIB   # absolute hard-coded ceiling; never relaxable by receipt metadata

    expected_hnorm_post = receipt.get("expected_hnorm_post")
    if type(expected_hnorm_post) is not int or expected_hnorm_post not in (0, 1):
        errs.append(f"expected_hnorm_post {expected_hnorm_post!r} missing or not int 0|1")
        expected_hnorm_post = DEFAULT_EXPECTED_HNORM_POST

    shadow_mode = receipt.get("shadow_mode")
    if type(shadow_mode) is not int or shadow_mode not in (1, 2):
        errs.append(f"shadow_mode {shadow_mode!r} missing or not int 1|2")
        shadow_mode = 2

    stage_mb = receipt.get("stage_mb")
    if stage_mb is not None and not _valid_stage_mb(stage_mb):
        errs.append(f"receipt stage_mb {stage_mb!r} invalid (must be int 8..4096 or None)")
        stage_mb = None

    floor_by_regime: dict[str, float] = {}
    arm_ref_by_regime: dict[str, int] = {}
    for rname, (aa, th) in pairs.items():
        if rname not in REGIMES:
            errs.append(f"unknown regime in pairs: {rname}")
        if not isinstance(aa, dict) or not aa:
            errs.append(f"regime {rname}: aa_calibration missing or null")
            continue
        if not isinstance(th, dict) or not th:
            errs.append(f"regime {rname}: preregistered_thresholds missing or null")
            continue
        n_aa = th.get("n_aa", aa.get("n_aa"))
        if type(aa.get("n_aa")) is not int or aa.get("n_aa") != n_aa:
            errs.append(f"regime {rname}: aa_calibration n_aa {aa.get('n_aa')!r} != threshold n_aa {n_aa!r}")
        sigma = th.get("sigma_aa_log", aa.get("sigma_aa_log"))
        if "sigma_aa_log" in aa and "sigma_aa_log" in th:
            sa_v, st_v = aa.get("sigma_aa_log"), th.get("sigma_aa_log")
            sa_ok = isinstance(sa_v, (int, float)) and not isinstance(sa_v, bool) and math.isfinite(sa_v)
            st_ok = isinstance(st_v, (int, float)) and not isinstance(st_v, bool) and math.isfinite(st_v)
            if not sa_ok or not st_ok or abs(float(sa_v) - float(st_v)) > 1e-12:
                errs.append(f"regime {rname}: aa sigma_aa_log != threshold sigma_aa_log")
        floor = th.get("gross_regression_ratio_floor")
        if type(n_aa) is not int or n_aa < 1:
            errs.append(f"regime {rname}: invalid n_aa {n_aa}")
        if not isinstance(sigma, (int, float)) or isinstance(sigma, bool) or not math.isfinite(sigma) or sigma < 0.0:
            errs.append(f"regime {rname}: invalid sigma_aa_log {sigma}")
        if not _valid_floor(floor):
            errs.append(f"regime {rname}: invalid gross_regression_ratio_floor {floor}")
        else:
            if isinstance(sigma, (int, float)) and not isinstance(sigma, bool) and math.isfinite(sigma):
                expected_floor = math.exp(-max(0.05, 4.0 * float(sigma)))
                if abs(float(floor) - expected_floor) > 1e-12:
                    errs.append(f"regime {rname}: gross_regression_ratio_floor does not match formula")
            floor_by_regime[rname] = float(floor)
        if not _valid_pos_num(aa.get("ref_decode_tok_s_mean")):
            errs.append(f"regime {rname}: aa_calibration ref_decode_tok_s_mean invalid")
        arm_ref = aa.get("arm_ref", 0)
        if type(arm_ref) is not int or arm_ref != 0:
            errs.append(f"regime {rname}: arm_ref must be int 0, got {arm_ref!r}")
            arm_ref = 0
        arm_ref_by_regime[rname] = arm_ref

        r_block = regimes_block.get(rname) if isinstance(regimes_block.get(rname), dict) else {}
        raw_r_cand_ts = r_block.get("candidate_arms_started_utc")
        r_cand_dt = _parse_iso_utc(raw_r_cand_ts)
        if raw_r_cand_ts is None:
            errs.append(f"regime {rname}: missing per-regime candidate_arms_started_utc")
        elif r_cand_dt is None:
            errs.append(f"regime {rname}: invalid per-regime candidate_arms_started_utc ({raw_r_cand_ts!r})")
        aa_ts = _parse_iso_utc(aa.get("computed_before_candidates_utc"))
        if aa_ts is None:
            errs.append(f"regime {rname}: computed_before_candidates_utc missing or invalid ISO-8601 timestamp")
        elif r_cand_dt is not None and aa_ts > r_cand_dt:
            errs.append(
                f"regime {rname}: computed_before_candidates_utc ({aa.get('computed_before_candidates_utc')}) "
                f"> candidate_arms_started_utc ({raw_r_cand_ts})"
            )

    raw_records = receipt.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        errs.append("no run records present")
    records: list[dict[str, Any]] = [r for r in raw_records if isinstance(r, dict)] if isinstance(raw_records, list) else []
    if isinstance(raw_records, list) and len(records) != len(raw_records):
        errs.append("non-dict record in records")

    req_regimes = receipt.get("regimes_requested")
    if isinstance(req_regimes, list) and req_regimes and set(req_regimes) != set(pairs.keys()):
        errs.append(f"regimes_requested {req_regimes} != A/A regimes {sorted(pairs.keys())}")

    # Reconstruct A/A statistics directly from actual aa_calibration records; never trust stored summaries alone.
    top_aa = receipt.get("aa_calibration")
    top_th = receipt.get("preregistered_thresholds")
    for rname, (aa, th) in pairs.items():
        if rname not in REGIMES or not isinstance(aa, dict) or not isinstance(th, dict):
            continue
        if isinstance(top_aa, dict) and isinstance(top_th, dict):
            m_aa = top_aa.get("per_regime", {}).get(rname) if isinstance(top_aa.get("per_regime"), dict) else top_aa
            m_th = top_th.get("per_regime", {}).get(rname) if isinstance(top_th.get("per_regime"), dict) else top_th
            if not isinstance(m_aa, dict) or not isinstance(m_th, dict):
                errs.append(f"regime {rname}: top-level aa_calibration/preregistered_thresholds mirror missing")
            else:
                def _same_stored(a: Any, b: Any) -> bool:
                    if isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b):
                        return _num_close(a, float(b), 1e-12)
                    return False
                if (
                    not _same_stored(m_th.get("sigma_aa_log"), th.get("sigma_aa_log"))
                    or not _same_stored(m_aa.get("sigma_aa_log"), aa.get("sigma_aa_log"))
                    or m_th.get("n_aa") != th.get("n_aa")
                    or m_aa.get("ratios") != aa.get("ratios")
                    or m_aa.get("log_ratios") != aa.get("log_ratios")
                    or not _same_stored(m_th.get("gross_regression_ratio_floor"), th.get("gross_regression_ratio_floor"))
                ):
                    errs.append(f"regime {rname}: top-level A/A mirror disagrees with per-regime A/A")

        rname_aa_recs = [
            r for r in records if r.get("regime") == rname and r.get("section") == "aa_calibration"
        ]
        n_pairs_th = th.get("n_aa")
        n_pairs_exp = n_pairs_th if type(n_pairs_th) is int and n_pairs_th >= 1 else max(1, len(rname_aa_recs) // 2)
        tok_s_list = [
            float(r["decode"]["tok_s"]) for r in rname_aa_recs
            if isinstance(r.get("decode"), dict) and _valid_pos_num(r["decode"].get("tok_s"))
        ]
        if len(rname_aa_recs) != 2 * n_pairs_exp or len(tok_s_list) != len(rname_aa_recs):
            errs.append(
                f"regime {rname}: aa_calibration records ({len(rname_aa_recs)}) or valid tok_s ({len(tok_s_list)}) "
                f"!= expected {2 * n_pairs_exp}"
            )
        else:
            ratios = [tok_s_list[2 * j] / tok_s_list[2 * j + 1] for j in range(n_pairs_exp)]
            log_ratios = [math.log(x) for x in ratios]
            sigma_re = statistics.stdev(log_ratios) if len(log_ratios) >= 2 else abs(log_ratios[0])
            floor_re = math.exp(-max(0.05, 4.0 * sigma_re))
            ref_mean_re = statistics.mean(tok_s_list)
            floor_by_regime[rname] = floor_re   # candidate checks always use reconstructed floor
            if (
                not _list_close(aa.get("ratios"), ratios)
                or not _list_close(aa.get("log_ratios"), log_ratios)
                or not _num_close(aa.get("sigma_aa_log"), sigma_re, 1e-12)
                or not _num_close(th.get("sigma_aa_log"), sigma_re, 1e-12)
                or not _num_close(th.get("gross_regression_ratio_floor"), floor_re, 1e-12)
                or not _num_close(aa.get("ref_decode_tok_s_mean"), ref_mean_re, 1e-9)
                or not _list_close(aa.get("tok_s"), tok_s_list, 1e-9)
                or aa.get("n_runs") != len(rname_aa_recs)
                or aa.get("tags") != [r.get("tag") for r in rname_aa_recs]
            ):
                errs.append(
                    f"regime {rname}: stored A/A calibration stats (ratios/log_ratios/sigma_aa_log/floor/ref mean/tags) "
                    f"do not match reconstruction from actual aa_calibration records"
                )
        for ar in rname_aa_recs:
            if type(ar.get("arm")) is not int or ar.get("arm") != 0 or ar.get("override_lever") is not None:
                errs.append(f"record {ar.get('tag')}: A/A calibration record not arm0 without override_lever")

    # Build matching per-(regime, prompt_id) arm0 decode tok_s lists for ABBA/ood_abba ratio verification.
    arm0_tok_s_by_key: dict[tuple[str, str], list[float]] = {}
    for r in records:
        if (r.get("section") in ("abba", "ood_abba") and r.get("arm") == 0
                and r.get("override_lever") is None and r.get("regime") in pairs):
            dec = r.get("decode")
            tok_s = dec.get("tok_s") if isinstance(dec, dict) else None
            if _valid_pos_num(tok_s):
                key = (str(r.get("regime")), str(r.get("prompt_id")))
                arm0_tok_s_by_key.setdefault(key, []).append(float(tok_s))
    arm0_means = {k: statistics.mean(v) for k, v in arm0_tok_s_by_key.items() if v}

    golden_ok_sections = ("warmup", "aa_calibration", "abba", "prof_diagnostic", "rollback", "ctx32768_smoke")

    # 3. Per-record strict checks.
    candidate_seen = 0
    for rec in records:
        tag = rec.get("tag")
        rname = str(rec.get("regime", receipt.get("single_regime", "warm_os_cache")))
        section = rec.get("section")
        arm = rec.get("arm")
        override_lever = rec.get("override_lever")
        env_d = rec.get("env") if isinstance(rec.get("env"), dict) else {}

        if rname not in REGIMES or rname not in pairs:
            errs.append(f"record {tag}: unexpected/unregistered regime {rname!r}")
        if not _is_strict_zero_int(rec.get("TOTAL_NEW_GPU_FAULTS")):
            errs.append(f"record {tag}: TOTAL_NEW_GPU_FAULTS={rec.get('TOTAL_NEW_GPU_FAULTS')!r} != int 0")
        if not _is_strict_zero_int(rec.get("journal_new_faults_this_run")):
            errs.append(f"record {tag}: journal_new_faults_this_run={rec.get('journal_new_faults_this_run')!r} != int 0")
        if rec.get("journal_run_ok") is not True:
            errs.append(f"record {tag}: journal_run_ok != True")
        if rec.get("returncode") != 0 or type(rec.get("returncode")) is not int:
            errs.append(f"record {tag}: returncode={rec.get('returncode')!r} != int 0")
        if rec.get("timed_out"):
            errs.append(f"record {tag}: timed_out is true")
        if rec.get("ok") is not True:
            errs.append(f"record {tag}: ok != True")
        if rec.get("nc2_banner_ok") is not True:
            errs.append(f"record {tag}: nc2 banner check failed")
        try:
            exp_b = expected_nc2_settings(arm, override_lever, rname, shadow_mode=shadow_mode)
            b_ok, b_errs = verify_nc2_banner(rec.get("nc2_telemetry"), exp_b)
            if not b_ok:
                errs.append(f"record {tag}: banner telemetry mismatch on recheck ({'; '.join(b_errs)})")
            exp_nc5_flags = expected_nc5_env_flags(arm, override_lever, shadow_mode)
            for nk, nv in exp_nc5_flags.items():
                if env_d.get(nk) != nv:
                    errs.append(
                        f"record {tag}: env {nk}={env_d.get(nk)!r} != expected {nv!r} for arm {arm}/lever {override_lever}"
                    )
            for nk, nv in expected_nc6_env_flags(arm, override_lever, requested_spec).items():
                if env_d.get(nk) != nv:
                    errs.append(
                        f"record {tag}: env {nk}={env_d.get(nk)!r} != expected {nv!r} for arm {arm}/lever {override_lever}"
                    )
            for nk, nv in expected_nc7_env_flags(arm, override_lever).items():
                if env_d.get(nk) != nv:
                    errs.append(
                        f"record {tag}: env {nk}={env_d.get(nk)!r} != expected {nv!r} for arm {arm}/lever {override_lever}"
                    )
        except (ValueError, TypeError) as exc:
            errs.append(f"record {tag}: cannot verify banner expectation ({exc})")

        if section in golden_ok_sections:
            if rec.get("sha256_match") is not True or rec.get("tokens_sha256") != EXPECTED_SHA256:
                errs.append(f"record {tag}: golden SHA mismatch or missing")

        if section in ("abba", "ood_abba"):
            if type(arm) is not int or arm not in (0, 1):
                errs.append(f"record {tag}: non-int/invalid arm {arm!r} in {section}")
            if override_lever is not None:
                errs.append(f"record {tag}: override_lever={override_lever!r} prohibited on timed {section}")
            if rec.get("prof") or env_d.get("B70_PROF") != "0":
                errs.append(f"record {tag}: B70_PROF != 0 mixed into {section}")
            if arm != arm_ref_by_regime.get(rname, 0):
                candidate_seen += 1
                floor = floor_by_regime.get(rname)
                base_m0 = arm0_means.get((rname, str(rec.get("prompt_id"))))
                dec = rec.get("decode")
                tok_s = dec.get("tok_s") if isinstance(dec, dict) else None
                rec_ratio = rec.get("candidate_ratio")
                stored_ok = isinstance(rec_ratio, (int, float)) and not isinstance(rec_ratio, bool) \
                    and math.isfinite(rec_ratio)
                if floor is None or base_m0 is None or not _valid_pos_num(tok_s):
                    errs.append(f"record {tag}: missing regime floor, matching arm0 baseline or decode tok_s")
                else:
                    recomputed_ratio = float(tok_s) / base_m0
                    if recomputed_ratio < floor:
                        errs.append(
                            f"candidate arm ratio below floor: {tag} recomputed={recomputed_ratio:.6f} "
                            f"floor={floor:.6f} (vs matching {rec.get('prompt_id')} arm0)"
                        )
                    if not stored_ok or float(rec_ratio) < floor:
                        errs.append(f"record {tag}: stored candidate_ratio below floor or invalid: {rec_ratio}")
                    elif abs(float(rec_ratio) - recomputed_ratio) > 1e-6:
                        errs.append(
                            f"record {tag}: candidate_ratio mismatch stored={rec_ratio} "
                            f"!= recomputed={recomputed_ratio:.6f} (abs diff > 1e-6)"
                        )

        if section == "rollback" and override_lever == MTP_ROLLBACK_LEVER:
            cmd_list = rec.get("cmd") if isinstance(rec.get("cmd"), list) else []
            if env_d.get(MTP_ENV_KEY) != "0":
                errs.append(f"record {tag}: MTP=0 rollback env {MTP_ENV_KEY} != '0'")
            if "--draft" not in cmd_list:
                errs.append(f"record {tag}: MTP=0 rollback must still pass --draft on the command line")
            if rec.get("fallback") is not True or rec.get("mtp_expected_active") is not False:
                errs.append(f"record {tag}: MTP=0 rollback must report fallback=True and mtp_expected_active=False")

        expected_rec_ctx = 32768 if section == "ctx32768_smoke" else 4096
        for ce in ctx_agreement_errors(rec, expected_rec_ctx):
            errs.append(f"record {tag}: {ce}")
        v = rec.get("vram_gib")
        if not _valid_pos_num(v) or float(v) > float(vram_cap):
            errs.append(f"record {tag}: VRAM {v} exceeds cap {vram_cap} or non-finite/missing (enforced at ALL ctx)")
        if rec.get("vram_within_cap") is not True:
            errs.append(f"record {tag}: vram_within_cap is not True ({rec.get('vram_within_cap')!r})")
        if env_d.get("B70_NEMOCHONK_MTP_HNORM_POST") is not None:
            errs.append(f"record {tag}: inherited B70_NEMOCHONK_MTP_HNORM_POST override present in env")
        if env_d.get(VERIFY_CHUNK_ENV_KEY) is not None:
            errs.append(f"record {tag}: inherited B70_VERIFY_CHUNK override present in env")
        exp_env_stage = str(stage_mb) if stage_mb is not None else None
        if env_d.get("B70_NEMOCHONK_STAGE_MB") != exp_env_stage:
            errs.append(
                f"record {tag}: env B70_NEMOCHONK_STAGE_MB={env_d.get('B70_NEMOCHONK_STAGE_MB')!r} != {exp_env_stage!r}"
            )
        for me in mtp_agreement_errors(rec, requested_spec, expected_hnorm_post):
            errs.append(f"record {tag}: MTP agreement failed: {me}")
        if rec.get("mtp_ok") is not True:
            errs.append(f"record {tag}: stored mtp_ok is not True")
        if section != "prof_diagnostic" and (rec.get("prof") or env_d.get("B70_PROF") != "0"):
            errs.append(f"record {tag}: B70_PROF != 0 or prof=True outside prof_diagnostic section")

    if candidate_seen == 0:
        errs.append("no candidate arm records found to check against A/A floor")

    # 4. Warmup ok is True and returncode == 0 per regime; golden ABBA order, B70_PROF and SHA parity.
    expected_order = abba_order_for(quick)
    for rname in pairs:
        wrecs = [r for r in records if r.get("regime") == rname and r.get("section") == "warmup"]
        if not wrecs:
            errs.append(f"regime {rname}: missing warmup runs")
        for w in wrecs:
            if w.get("ok") is not True or type(w.get("returncode")) is not int or w.get("returncode") != 0:
                errs.append(f"regime {rname}: warmup record ok/returncode gate failed")

        golden_abba = [r for r in records if r.get("regime") == rname and r.get("section") == "abba"]
        arms = [r.get("arm") for r in golden_abba]
        if arms != expected_order or not all(type(a) is int for a in arms):
            errs.append(f"regime {rname}: golden ABBA arm order {arms} != {expected_order}")
        if any(r.get("prof") or (r.get("env") or {}).get("B70_PROF") != "0" for r in golden_abba):
            errs.append(f"regime {rname}: B70_PROF != 0 mixed into golden ABBA")
        # P1.5: every golden ABBA record (and specifically every arm0 baseline slot) must belong to
        # GOLDEN_PROMPT_ID and supply valid positive decode tok_s to the golden baseline mean.
        if len(golden_abba) == len(expected_order):
            a0_slots = [i for i, a in enumerate(expected_order) if a == 0]
            for slot in a0_slots:
                r0 = golden_abba[slot]
                dec0 = r0.get("decode") if isinstance(r0.get("decode"), dict) else {}
                exp_tag = f"{rname}_abba_{slot}_arm0"
                if (
                    r0.get("prompt_id") != GOLDEN_PROMPT_ID
                    or r0.get("tag") != exp_tag
                    or not _valid_pos_num(dec0.get("tok_s"))
                ):
                    errs.append(
                        f"regime {rname}: golden ABBA baseline slot {exp_tag} renamed/missing "
                        f"(prompt_id={r0.get('prompt_id')!r}, tag={r0.get('tag')!r}) "
                        f"or non-positive decode tok_s {dec0.get('tok_s')!r}"
                    )
        if any(r.get("prompt_id") != GOLDEN_PROMPT_ID for r in golden_abba):
            errs.append(f"regime {rname}: golden ABBA contains records with prompt_id != {GOLDEN_PROMPT_ID!r}")
        a0 = {r.get("tokens_sha256") for r in golden_abba if r.get("arm") == 0}
        a1 = {r.get("tokens_sha256") for r in golden_abba if r.get("arm") == 1}
        if len(a0) != 1 or len(a1) != 1 or None in a0 or a0 != a1 or a0 != {EXPECTED_SHA256}:
            errs.append(f"regime {rname}: golden ABBA arm0 != arm1 exact SHA parity failed ({a0} vs {a1})")

    # 5. OOD parity, arm order, section/B70_PROF/gen and matching-arm0 floor (honors skip_flags['skip_ood']).
    skip_ood = bool(skip_flags.get("skip_ood"))
    ood_prompt_ids = {spec["prompt_id"] for spec in OOD_PROMPTS}
    if not skip_ood:
        for rname in pairs:
            floor = floor_by_regime.get(rname)
            for spec in OOD_PROMPTS:
                pid = spec["prompt_id"]
                orecs = [
                    r for r in records
                    if r.get("regime") == rname and r.get("prompt_id") == pid
                ]
                if not orecs:
                    errs.append(f"regime {rname} OOD prompt {pid}: no runs found")
                    continue
                ood_arms = [r.get("arm") for r in orecs]
                if ood_arms != expected_order or not all(type(a) is int for a in ood_arms):
                    errs.append(f"regime {rname} OOD prompt {pid}: arm order {ood_arms} != {expected_order}")
                for r in orecs:
                    if r.get("section") != "ood_abba":
                        errs.append(f"record {r.get('tag')}: OOD prompt {pid} has section={r.get('section')!r} != 'ood_abba'")
                    if r.get("prof") or (r.get("env") or {}).get("B70_PROF") != "0":
                        errs.append(f"record {r.get('tag')}: B70_PROF != 0 mixed into OOD ABBA")
                    if r.get("tokens_count") != OOD_GEN or r.get("gen") != OOD_GEN:
                        errs.append(f"record {r.get('tag')}: OOD gen/token count != {OOD_GEN}")
                a0_recs = [r for r in orecs if r.get("arm") == 0]
                a1_recs = [r for r in orecs if r.get("arm") == 1]
                a0 = {r.get("tokens_sha256") for r in a0_recs}
                a1 = {r.get("tokens_sha256") for r in a1_recs}
                if len(a0) != 1 or len(a1) != 1 or None in a0 or a0 != a1:
                    errs.append(f"regime {rname} OOD prompt {pid}: arm0 != arm1 SHA parity failed ({a0} vs {a1})")
                if floor is not None and a0_recs and a1_recs:
                    d0 = [float(r["decode"]["tok_s"]) for r in a0_recs
                          if isinstance(r.get("decode"), dict) and _valid_pos_num(r["decode"].get("tok_s"))]
                    d1 = [float(r["decode"]["tok_s"]) for r in a1_recs
                          if isinstance(r.get("decode"), dict) and _valid_pos_num(r["decode"].get("tok_s"))]
                    if len(d0) != len(a0_recs) or len(d1) != len(a1_recs) or not d0 or not d1:
                        errs.append(f"regime {rname} OOD prompt {pid}: missing valid decode tok_s for ratio")
                    else:
                        speedup = statistics.mean(d1) / statistics.mean(d0)
                        if speedup < floor:
                            errs.append(
                                f"regime {rname} OOD prompt {pid}: matching arm1/arm0 mean ratio "
                                f"{speedup:.6f} < gross_regression_ratio_floor {floor:.6f}"
                            )
    else:
        for r in records:
            if r.get("prompt_id") in ood_prompt_ids:
                if r.get("section") != "ood_abba":
                    errs.append(f"record {r.get('tag')}: OOD prompt has section={r.get('section')!r} != 'ood_abba'")
                if r.get("prof") or (r.get("env") or {}).get("B70_PROF") != "0":
                    errs.append(f"record {r.get('tag')}: B70_PROF != 0 mixed into OOD ABBA")

    # 6. Rollback completeness: required regime-specific rollback levers present per regime unless explicitly skipped.
    if not bool(skip_flags.get("skip_rollback")):
        for rname in pairs:
            if rname not in REGIMES:
                continue
            for lev in rollback_levers_for(rname, quick):
                found_rb = [
                    r for r in records
                    if r.get("regime") == rname and r.get("section") == "rollback"
                    and r.get("override_lever") == lev and r.get("ok") is True
                ]
                if not found_rb:
                    errs.append(f"regime {rname}: missing {lev} rollback run")

    # 7. Regime separation: no record mixes a regime's env prewarm with another regime's label.
    for rec in records:
        rname = rec.get("regime")
        if rname in REGIME_PREWARM:
            got_pw = (rec.get("env") or {}).get("B70_NEMOCHONK_PREWARM")
            exp_pw = "0" if rname == "warm_os_cache" else "ram"
            if rec.get("override_lever") == "B70_NEMOCHONK_PREWARM=0":
                exp_pw = "0"
            if got_pw != exp_pw:
                errs.append(f"record {rec.get('tag')}: prewarm env {got_pw} != regime {rname} expected {exp_pw}")

    # 8. Preregistered run completeness, exact per-regime stage manifest/order and exact 1 ctx=32768 smoke per regime.
    exp_n = receipt.get("expected_run_count")
    if type(exp_n) is not int or exp_n <= 0 or len(records) != exp_n:
        errs.append(f"run count {len(records)} != preregistered expected_run_count {exp_n}")
    skip_long_ctx = bool(skip_flags.get("skip_long_ctx"))
    skip_prof_flag = bool(skip_flags.get("skip_prof"))
    skip_rollback_flag = bool(skip_flags.get("skip_rollback"))
    skip_ood_flag = bool(skip_flags.get("skip_ood"))
    smokes = [r for r in records if r.get("section") == "ctx32768_smoke"]
    if not quick and not skip_long_ctx:
        if len(smokes) != len(pairs):
            errs.append(f"ctx32768_smoke total count {len(smokes)} != {len(pairs)}")
    elif smokes:
        errs.append(f"unexpected ctx32768_smoke runs present despite quick/skip_long_ctx ({len(smokes)})")
    for s in smokes:
        v = s.get("vram_gib")
        if s.get("arm") != 1 or s.get("sha256_match") is not True:
            errs.append(f"ctx32768_smoke {s.get('tag')}: must run arm1 with golden SHA match")
        if s.get("override_lever") is not None:
            errs.append(f"ctx32768_smoke {s.get('tag')}: override_lever must be None")
        if not _valid_pos_num(v) or float(v) > float(vram_cap):
            errs.append(f"ctx32768_smoke VRAM {v} exceeds cap")

    order = abba_order_for(quick)
    ow_runs_raw = receipt.get("ood_warmup_runs", [])
    if not isinstance(ow_runs_raw, list) or any(not isinstance(w, dict) for w in ow_runs_raw):
        errs.append("ood_warmup_runs must be a list of objects")
        ow_runs_raw = []
    ow_runs: list[dict[str, Any]] = [w for w in ow_runs_raw if isinstance(w, dict)]
    exp_env_stage_ow = str(stage_mb) if stage_mb is not None else None
    for w in ow_runs:
        w_tag = w.get("tag")
        w_env = w.get("env")
        w_v = w.get("vram_gib")
        if (
            w.get("section") != "ood_warmup"
            or w.get("arm") != 0 or type(w.get("arm")) is not int
            or w.get("returncode") != 0 or type(w.get("returncode")) is not int
            or w.get("ok") is not True
            or w.get("timed_out") is True or type(w.get("timed_out")) is not bool
            or w.get("journal_run_ok") is not True
            or not _is_strict_zero_int(w.get("journal_new_faults_this_run"))
            or not _is_strict_zero_int(w.get("TOTAL_NEW_GPU_FAULTS"))
        ):
            errs.append(f"OOD warmup {w_tag}: rc/ok/timeout/journal/new_faults gate failed")
        if not _valid_pos_num(w_v) or float(w_v) > MAX_VRAM_GIB or float(w_v) > float(vram_cap):
            errs.append(f"OOD warmup {w_tag}: VRAM {w_v} exceeds cap {vram_cap} (max {MAX_VRAM_GIB}) or invalid")
        if not isinstance(w_env, dict):
            errs.append(f"OOD warmup {w_tag}: env must be an object")
        else:
            if w_env.get("B70_NEMOCHONK_STAGE_MB") != exp_env_stage_ow:
                errs.append(
                    f"OOD warmup {w_tag}: env B70_NEMOCHONK_STAGE_MB={w_env.get('B70_NEMOCHONK_STAGE_MB')!r} != {exp_env_stage_ow!r}"
                )
            if w_env.get("B70_NEMOCHONK_MTP_HNORM_POST") is not None:
                errs.append(f"OOD warmup {w_tag}: inherited B70_NEMOCHONK_MTP_HNORM_POST override present in env")
            for nk, nv in expected_nc5_env_flags(0, None, shadow_mode).items():
                if w_env.get(nk) != nv:
                    errs.append(f"OOD warmup {w_tag}: env {nk}={w_env.get(nk)!r} != expected {nv!r}")
            for nk, nv in expected_nc6_env_flags(0, None, requested_spec).items():
                if w_env.get(nk) != nv:
                    errs.append(f"OOD warmup {w_tag}: env {nk}={w_env.get(nk)!r} != expected {nv!r}")
            for nk, nv in expected_nc7_env_flags(0, None).items():
                if w_env.get(nk) != nv:
                    errs.append(f"OOD warmup {w_tag}: env {nk}={w_env.get(nk)!r} != expected {nv!r}")
            if w_env.get(VERIFY_CHUNK_ENV_KEY) is not None:
                errs.append(f"OOD warmup {w_tag}: inherited B70_VERIFY_CHUNK override present in env")
            if w_env.get("B70_PROF") != "0":
                errs.append(f"OOD warmup {w_tag}: B70_PROF != 0 in env")
        w_rname = w.get("regime")
        if w_rname not in REGIMES:
            errs.append(f"OOD warmup {w_tag}: invalid regime {w_rname!r}")
        else:
            if isinstance(w_env, dict) and w_env.get("B70_NEMOCHONK_PREWARM") != REGIME_PREWARM[w_rname]:
                errs.append(
                    f"OOD warmup {w_tag}: env prewarm {w_env.get('B70_NEMOCHONK_PREWARM')!r} "
                    f"!= regime {w_rname} expected {REGIME_PREWARM[w_rname]!r}"
                )
            exp_ow_b = expected_nc2_settings(0, None, w_rname, shadow_mode=shadow_mode)
            ow_b_ok, ow_b_errs = verify_nc2_banner(w.get("nc2_telemetry"), exp_ow_b)
            if w.get("nc2_banner_ok") is not True or not ow_b_ok:
                errs.append(
                    f"OOD warmup {w_tag}: banner check failed ({'; '.join(ow_b_errs) or 'stored nc2_banner_ok != True'})"
                )
        if w.get("prof"):
            errs.append(f"OOD warmup {w_tag}: prof=True prohibited on OOD warmup")
        if w.get("vram_within_cap") is not True:
            errs.append(f"OOD warmup {w_tag}: vram_within_cap is not True")
        if w.get("tokens_count") != OOD_GEN or w.get("gen") != OOD_GEN:
            errs.append(f"OOD warmup {w_tag}: gen/token count != {OOD_GEN}")
        for ce in ctx_agreement_errors(w, 4096):
            errs.append(f"OOD warmup {w_tag}: {ce}")
        for me in mtp_agreement_errors(w, requested_spec, expected_hnorm_post):
            errs.append(f"OOD warmup {w_tag}: MTP agreement failed: {me}")
        if w.get("mtp_ok") is not True:
            errs.append(f"OOD warmup {w_tag}: stored mtp_ok is not True")
    no_ood_warmup_flag = receipt.get("no_ood_warmup", False)
    if type(no_ood_warmup_flag) is not bool:
        errs.append(f"no_ood_warmup flag {no_ood_warmup_flag!r} not strict bool")
        no_ood_warmup_flag = False
    for rname in REGIMES:
        got_ow_pids = [w.get("prompt_id") for w in ow_runs if w.get("regime") == rname]
        exp_ow_pids = (
            [spec["prompt_id"] for spec in OOD_PROMPTS]
            if (rname == "warm_os_cache" and rname in pairs and not skip_ood_flag and not no_ood_warmup_flag)
            else []
        )
        if got_ow_pids != exp_ow_pids:
            errs.append(f"regime {rname}: OOD warmup prompt sequence {got_ow_pids} != expected {exp_ow_pids}")

    for rname in pairs:
        if rname not in REGIMES:
            continue
        th_pair = pairs[rname][1]
        th_r = th_pair if isinstance(th_pair, dict) else {}
        n_pairs_stage = th_r.get("n_aa") if type(th_r.get("n_aa")) is int and th_r.get("n_aa") >= 1 else 1
        rrecs = [r for r in records if r.get("regime") == rname]
        actual_sections = [r.get("section") for r in rrecs]
        expected_sections = (
            ["warmup"]
            + ["aa_calibration"] * (2 * n_pairs_stage)
            + ["abba"] * len(order)
            + ([] if skip_ood_flag else ["ood_abba"] * (len(OOD_PROMPTS) * len(order)))
            + ([] if skip_prof_flag else ["prof_diagnostic"] * (1 if quick else 2))
            + ([] if skip_rollback_flag else ["rollback"] * len(rollback_levers_for(rname, quick)))
            + ([] if (quick or skip_long_ctx) else ["ctx32768_smoke"])
        )
        if actual_sections != expected_sections:
            errs.append(
                f"regime {rname}: exact stage section order mismatch: got {actual_sections} != {expected_sections}"
            )
        w_arms = [r.get("arm") for r in rrecs if r.get("section") == "warmup"]
        if w_arms != [1]:
            errs.append(f"regime {rname}: warmup arm sequence {w_arms} != [1]")
        prof_recs = [r for r in rrecs if r.get("section") == "prof_diagnostic"]
        exp_prof_arms = [] if skip_prof_flag else ([1] if quick else [0, 1])
        if [r.get("arm") for r in prof_recs] != exp_prof_arms or any(
            r.get("prof") is not True or (r.get("env") or {}).get("B70_PROF") != "1" for r in prof_recs
        ):
            errs.append(f"regime {rname}: prof_diagnostic arm/prof sequence mismatch")
        rb_recs = [r for r in rrecs if r.get("section") == "rollback"]
        exp_rb_levers = [] if skip_rollback_flag else rollback_levers_for(rname, quick)
        if [r.get("override_lever") for r in rb_recs] != exp_rb_levers or any(
            type(r.get("arm")) is not int or r.get("arm") != 1 for r in rb_recs
        ):
            errs.append(f"regime {rname}: rollback lever/arm sequence mismatch")
        if not skip_ood_flag:
            ood_recs = [r for r in rrecs if r.get("section") == "ood_abba"]
            exp_ood_seq = [(spec["prompt_id"], a) for spec in OOD_PROMPTS for a in order]
            if [(r.get("prompt_id"), r.get("arm")) for r in ood_recs] != exp_ood_seq:
                errs.append(f"regime {rname}: ood_abba prompt/arm sequence mismatch")
        r_smokes = [r for r in rrecs if r.get("section") == "ctx32768_smoke"]
        if not quick and not skip_long_ctx:
            if len(r_smokes) != 1 or r_smokes[0].get("ctx") != 32768:
                errs.append(f"regime {rname}: expected exact 1 valid ctx=32768 smoke, got {len(r_smokes)}")

    return (not errs), errs


class Campaign:
    def __init__(self, args: argparse.Namespace, base_env: dict[str, str], oneapi_note: str,
                 *, skip_journal_read: bool = False) -> None:
        self.args = args
        self.base_env = base_env
        self.oneapi_note = oneapi_note
        self.out_path = Path(args.out)
        self.log_dir = self.out_path.parent / (self.out_path.stem + "_logs")
        self.baseline_faults: Counter[str] | None = None
        self.last_fault_counter: Counter[str] | None = None
        self.journal_note: str | None = None
        self.journal_failed: bool = False
        self.total_new_gpu_faults: int | None = 0
        self.aborted_reason: str | None = None
        self.records: list[dict[str, Any]] = []
        self.regimes_requested = list(REGIMES) if args.regime == "both" else [str(args.regime)]
        self.regime_aa: dict[str, dict[str, Any]] = {}
        self.regime_thresholds: dict[str, dict[str, Any]] = {}
        self.regime_candidate_started_utc: dict[str, str] = {}
        self.mem_available_at_start_gib = read_mem_available_gib()
        self.vram_cap_gib = min(float(args.vram_cap_gib), MAX_VRAM_GIB)
        self.stage_mb = getattr(args, "stage_mb", None)
        self.shadow_mode = int(getattr(args, "shadow_mode", 2))
        if self.shadow_mode not in (1, 2):
            raise ValueError(f"shadow_mode must be 1 or 2, got {self.shadow_mode}")
        self.expected_hnorm_post = int(getattr(args, "expected_hnorm_post", DEFAULT_EXPECTED_HNORM_POST))
        self.no_ood_warmup = bool(getattr(args, "no_ood_warmup", False))
        self.ood_warmup_runs: list[dict[str, Any]] = []

        self.receipt: dict[str, Any] = {
            "schema": "nemochonk-1x-wave7-mtp-abba-receipt-v1",
            "generated_utc_start": utc_now(),
            "host": socket.gethostname(),
            "quick": bool(args.quick),
            "regime": str(args.regime),
            "regimes_requested": self.regimes_requested,
            "model": str(args.model),
            "draft": str(args.draft),
            "spec": int(args.spec),
            "binary": str(args.bin),
            "card": int(args.card),
            "expected_sha256": EXPECTED_SHA256,
            "golden_prompt": DEFAULT_PROMPT,
            "golden_prompt_id": GOLDEN_PROMPT_ID,
            "golden_gen": GOLDEN_GEN,
            "ood_gen": OOD_GEN,
            "ood_prompts": [dict(p) for p in OOD_PROMPTS],
            "kv": "f16",
            "mode": "lossless",
            "abba_ctx": 4096,
            "long_ctx": 32768,
            "vram_cap_gib": self.vram_cap_gib,
            "max_vram_gib_absolute": MAX_VRAM_GIB,
            "stage_mb": self.stage_mb,
            "expected_hnorm_post": self.expected_hnorm_post,
            "shadow_mode": self.shadow_mode,
            "no_ood_warmup": self.no_ood_warmup,
            "ood_warmup_runs": self.ood_warmup_runs,
            "env_overrides_recorded": _stripped_env_overrides(base_env),
            "oneapi_env_note": oneapi_note,
            "arm_definitions": {
                "arm_ref": 0,
                "0": ("NC6 baseline (NC7 off): Q8_V2=0, GDP_V2=0, HC_V2=0 (banner q8_v2=0 gdp_v2=0 hc_v2=0); NC5 and NC6 "
                      f"fast paths ON (banner q8_fast=1 shadow={self.shadow_mode} gdp_fuse=1 and NC6 fast paths on); "
                      "RAM_INTERLEAVE=0 and DOWN_RETILE=0 pinned in both regimes; MTP active, B70_PROF=0"),
                "1": (f"NC7 defaults: Q8_V2/GDP_V2/HC_V2 unset (banner q8_v2=1 gdp_v2=1 hc_v2=1 when parent gates hold); "
                      f"NC5 defaults on (banner q8_fast=1 shadow={self.shadow_mode} gdp_fuse=1; shadow_mode=1 explicitly "
                      "passes B70_NEMOCHONK_MTP_SHADOW_HEAD=1) and NC6 fast paths on, with RAM_INTERLEAVE=0 and "
                      "DOWN_RETILE=0 pinned in both regimes; B70_PROF=0"),
                "rollback_levers_by_regime": {r: list(rollback_levers_for(r, bool(args.quick))) for r in REGIMES},
            },
            "rollback_levers_by_regime": {r: list(rollback_levers_for(r, bool(args.quick))) for r in REGIMES},
            "regime_definitions": {
                r: {
                    "B70_NEMOCHONK_PREWARM": REGIME_PREWARM[r],
                    "expected_banner_prewarm": REGIME_PREWARM[r],
                    "expected_arm1_nc6_banner": {
                        n: expected_nc2_settings(1, None, r)[n] for n in NC6_BANNER_NAMES
                    },
                    "expected_arm1_nc7_banner": {
                        n: expected_nc2_settings(1, None, r)[n] for n in NC7_BANNER_NAMES
                    },
                    "expected_arm1_direct_dma": expected_nc2_settings(1, None, r)["direct_dma"],
                    "rollback_levers": list(rollback_levers_for(r, bool(args.quick))),
                    **({"min_mem_available_gib": MIN_PREWARM_RAM_GIB} if r == "prewarm_ram" else {}),
                }
                for r in REGIMES
            },
            "mem_available_gib_start": self.mem_available_at_start_gib,
            "journal_available": True,
            "journal_failed": False,
            "journal_note": None,
            "journal_fault_count_baseline": 0,
            "TOTAL_NEW_GPU_FAULTS": 0,
            "journal_qualification_ok": True,
            "aa_calibration": None,
            "preregistered_thresholds": None,
            "expected_run_count": compute_expected_run_count(args, self.regimes_requested),
            "candidate_arms_started_utc": None,
            "preregistered_thresholds_written_before_candidates": False,
            "records": self.records,
            "regimes": {},
            "gross_regression_failures": [],
            "skip_flags": {
                "skip_rollback": bool(getattr(args, "skip_rollback", False)),
                "skip_prof": bool(getattr(args, "skip_prof", False)),
                "skip_long_ctx": bool(getattr(args, "skip_long_ctx", False)),
                "skip_ood": bool(getattr(args, "skip_ood", False)),
            },
        }

        if skip_journal_read:
            self.baseline_faults = Counter()
            self.last_fault_counter = Counter()
            self.receipt["journal_fault_count_baseline"] = 0
            return

        j_lines, note = read_kernel_journal()
        if j_lines is None:
            self.journal_note = note or "kernel journal unavailable (fails qualification)"
            self.baseline_faults = None
            self.journal_failed = True
            self.total_new_gpu_faults = None
            self.receipt["journal_available"] = False
            self.receipt["journal_failed"] = True
            self.receipt["journal_qualification_ok"] = False
            self.receipt["journal_note"] = self.journal_note
            self.receipt["journal_fault_count_baseline"] = None
            self.receipt["TOTAL_NEW_GPU_FAULTS"] = None
        else:
            self.baseline_faults = fault_counter(j_lines)
            self.last_fault_counter = self.baseline_faults
            self.journal_failed = self.baseline_faults is None
            if self.journal_failed:
                self.total_new_gpu_faults = None
                self.receipt["journal_available"] = False
                self.receipt["journal_failed"] = True
                self.receipt["journal_qualification_ok"] = False
                self.receipt["TOTAL_NEW_GPU_FAULTS"] = None
            else:
                self.receipt["journal_fault_count_baseline"] = journal_fault_count(self.baseline_faults)

    def _fail_journal(self, reason: str) -> None:
        """Permanent for the whole campaign: never cleared by a later clean journal snapshot."""
        self.journal_failed = True
        self.total_new_gpu_faults = None
        self.receipt["journal_failed"] = True
        self.receipt["journal_qualification_ok"] = False
        self.receipt["TOTAL_NEW_GPU_FAULTS"] = None
        if self.aborted_reason is None:
            self.aborted_reason = reason

    def sync_receipt_summaries(self) -> None:
        """Rebuild per-regime tables and recompute candidate ratios and final ok from recorded gates."""
        self.receipt["records"] = self.records
        ood_prompt_ids = {o["prompt_id"] for o in OOD_PROMPTS}
        gross_failures: list[dict[str, Any]] = []
        regimes_out: dict[str, Any] = {}
        expected_order = abba_order_for(bool(self.receipt.get("quick")))

        for rname in self.regimes_requested:
            rrecs = [r for r in self.records if r.get("regime") == rname]
            th = self.regime_thresholds.get(rname) or {}
            floor_val = th.get("gross_regression_ratio_floor")
            floor_f = float(floor_val) if _valid_floor(floor_val) else None
            tables: dict[str, Any] = {}
            all_prompt_specs = [
                {"prompt_id": GOLDEN_PROMPT_ID, "kind": "golden", "prompt": DEFAULT_PROMPT, "gen": GOLDEN_GEN}
            ] + list(OOD_PROMPTS)
            ood_list: list[dict[str, Any]] = []

            for spec in all_prompt_specs:
                pid = spec["prompt_id"]
                sec_want = "abba" if spec["kind"] == "golden" else "ood_abba"
                prec = [r for r in rrecs if r.get("prompt_id") == pid and r.get("section") == sec_want]
                a0 = [r for r in prec if r.get("arm") == 0]
                a1 = [r for r in prec if r.get("arm") == 1]
                d0 = [r["decode"]["tok_s"] for r in a0 if r.get("decode") and _valid_pos_num(r["decode"].get("tok_s"))]
                d1 = [r["decode"]["tok_s"] for r in a1 if r.get("decode") and _valid_pos_num(r["decode"].get("tok_s"))]
                p0 = [r["prefill"]["tok_s"] for r in a0 if r.get("prefill") and _valid_pos_num(r["prefill"].get("tok_s"))]
                p1 = [r["prefill"]["tok_s"] for r in a1 if r.get("prefill") and _valid_pos_num(r["prefill"].get("tok_s"))]
                m0 = statistics.mean(d0) if len(d0) == len(a0) and d0 else None
                m1 = statistics.mean(d1) if len(d1) == len(a1) and d1 else None
                pm0 = statistics.mean(p0) if p0 else None
                pm1 = statistics.mean(p1) if p1 else None
                speedup = (m1 / m0 if m0 and m1 and m0 > 0 else None)
                s0 = {r.get("tokens_sha256") for r in a0}
                s1 = {r.get("tokens_sha256") for r in a1}
                parity_ok = (
                    bool(a0) and bool(a1) and len(s0) == 1 and len(s1) == 1 and None not in s0 and s0 == s1
                )

                # Final per-(regime, prompt_id) arm0-mean ratio + ok recomputation for EVERY non-override arm1 run.
                for r in a1:
                    if r.get("override_lever") is not None:
                        continue
                    dec = r.get("decode")
                    tok_s = dec.get("tok_s") if isinstance(dec, dict) else None
                    dec_ok_r = (
                        isinstance(dec, dict)
                        and dec.get("n") == r.get("gen")
                        and _valid_pos_num(dec.get("ms"))
                        and _valid_pos_num(tok_s)
                        and r.get("tokens_count") == r.get("gen")
                    )
                    if m0 is not None and m0 > 0.0 and _valid_pos_num(tok_s):
                        r["candidate_ratio"] = float(tok_s) / m0
                        r["candidate_ratio_baseline"] = f"{rname}:{pid}:arm0"
                    else:
                        r["candidate_ratio"] = None
                        r["ratio_floor_ok"] = False
                    r["gross_regression_ratio_floor"] = floor_f
                    if r.get("candidate_ratio") is not None and floor_f is not None:
                        r["ratio_floor_ok"] = bool(float(r["candidate_ratio"]) >= floor_f)
                    else:
                        r["ratio_floor_ok"] = False
                    r["ok"] = bool(
                        type(r.get("returncode")) is int and r.get("returncode") == 0
                        and not r.get("timed_out")
                        and r.get("sha256_match") is True
                        and r.get("nc2_banner_ok") is True
                        and dec_ok_r
                        and r.get("journal_run_ok") is True
                        and r.get("vram_within_cap") is True
                        and r.get("ctx_ok") is True
                        and r.get("mtp_ok") is True
                        and r["ratio_floor_ok"] is True
                    )
                    if not r["ratio_floor_ok"]:
                        gross_failures.append({
                            "tag": r.get("tag"),
                            "candidate_ratio": r.get("candidate_ratio"),
                            "floor": floor_f,
                            "baseline": f"{rname}:{pid}:arm0",
                        })

                ratio_mean_ok = (speedup >= floor_f) if (speedup is not None and floor_f is not None) else None
                tables[pid] = {
                    "regime": rname,
                    "prompt_id": pid,
                    "kind": spec["kind"],
                    "gen": spec["gen"],
                    "prof": 0,
                    "arm_order": [r.get("arm") for r in prec],
                    "complete_abba_order": [r.get("arm") for r in prec] == expected_order,
                    "complete_0_1_1_0": [r.get("arm") for r in prec] == [0, 1, 1, 0],
                    "arm0_decode_tok_s": d0,
                    "arm1_decode_tok_s": d1,
                    "arm0_decode_tok_s_mean": m0,
                    "arm1_decode_tok_s_mean": m1,
                    "decode_tok_s_speedup_arm1_over_arm0": speedup,
                    "decode_ratio_floor_ok": ratio_mean_ok,
                    "gross_regression_ratio_floor": floor_f,
                    "arm0_prefill_tok_s_mean": pm0,
                    "arm1_prefill_tok_s_mean": pm1,
                    "prefill_tok_s_speedup_arm1_over_arm0": (pm1 / pm0 if pm0 and pm1 and pm0 > 0 else None),
                }
                if spec["kind"] != "golden":
                    ood_list.append({
                        "prompt_id": pid,
                        "kind": spec["kind"],
                        "prompt": spec["prompt"],
                        "gen": spec["gen"],
                        "arm0_sha256": next(iter(s0)) if len(s0) == 1 else None,
                        "arm1_sha256": next(iter(s1)) if len(s1) == 1 else None,
                        "arm0_all_sha256": sorted(x for x in s0 if x is not None),
                        "arm1_all_sha256": sorted(x for x in s1 if x is not None),
                        "parity_ok": parity_ok,
                        "n_arm0": len(a0),
                        "n_arm1": len(a1),
                        "decode_tok_s_speedup_arm1_over_arm0": speedup,
                        "decode_ratio_floor_ok": ratio_mean_ok,
                    })

            # Aggregate ONLY timed candidate arm1 telemetry (never warmup/prof/rollback/smoke or override arms).
            def _timed_arm1_num(key: str) -> list[float]:
                vals: list[float] = []
                for r in rrecs:
                    if not (
                        r.get("section") in ("abba", "ood_abba")
                        and r.get("arm") == 1 and type(r.get("arm")) is int
                        and r.get("override_lever") is None
                        and isinstance(r.get("mtp_telemetry"), dict)
                    ):
                        continue
                    v = r["mtp_telemetry"].get(key)
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                        vals.append(float(v))
                return vals
            mtp_arm1_avgs = _timed_arm1_num("avg_accepted_drafts_per_step")
            mtp_arm1_emitted = _timed_arm1_num("emitted_tok_per_step")
            hnorm_seen = sorted({
                r["mtp_telemetry"]["hnorm_post"] for r in rrecs
                if isinstance(r.get("mtp_telemetry"), dict)
                and type(r["mtp_telemetry"].get("hnorm_post")) is int
                and r["mtp_telemetry"]["hnorm_post"] in (0, 1)
            })
            regimes_out[rname] = {
                "regime": rname,
                "mem_available_gib": read_mem_available_gib() if rname == "prewarm_ram" else None,
                "aa_calibration": self.regime_aa.get(rname),
                "preregistered_thresholds": self.regime_thresholds.get(rname),
                "candidate_arms_started_utc": self.regime_candidate_started_utc.get(rname),
                "tables": tables,
                "ood_prompts": ood_list,
                "ood_parity_all_ok": all(o["parity_ok"] for o in ood_list) and len(ood_list) == len(OOD_PROMPTS),
                "warmup_runs": [r for r in rrecs if r.get("section") == "warmup"],
                "abba_runs": [r for r in rrecs if r.get("section") == "abba"],
                "ood_abba_runs": [r for r in rrecs if r.get("section") == "ood_abba"],
                "prof_diagnostic": [r for r in rrecs if r.get("section") == "prof_diagnostic"],
                "rollback_matrix": [r for r in rrecs if r.get("section") == "rollback"],
                "ctx32768_smoke": [r for r in rrecs if r.get("section") == "ctx32768_smoke"],
                "mtp_avg_accepted_drafts_per_step_mean": (statistics.mean(mtp_arm1_avgs) if mtp_arm1_avgs else None),
                "mtp_emitted_tok_per_step_mean": (statistics.mean(mtp_arm1_emitted) if mtp_arm1_emitted else None),
                "mtp_avg_accepted_tok_per_step_mean": (statistics.mean(mtp_arm1_avgs) if mtp_arm1_avgs else None),
                "hnorm_post_values_seen": hnorm_seen,
            }
        self.receipt["regimes"] = regimes_out
        self.receipt["gross_regression_failures"] = gross_failures

        if len(self.regimes_requested) == 1:
            only = self.regimes_requested[0]
            self.receipt["single_regime"] = only
            self.receipt["aa_calibration"] = self.regime_aa.get(only)
            self.receipt["preregistered_thresholds"] = self.regime_thresholds.get(only)
        else:
            self.receipt.pop("single_regime", None)
            self.receipt["aa_calibration"] = {"per_regime": dict(self.regime_aa)}
            self.receipt["preregistered_thresholds"] = {
                "per_regime": dict(self.regime_thresholds),
            }

        for r in self.records:
            if r.get("prompt_id") in ood_prompt_ids:
                rm = regimes_out.get(r.get("regime"), {})
                for o in rm.get("ood_prompts", []):
                    if o["prompt_id"] == r["prompt_id"]:
                        r["ood_parity_ok"] = o["parity_ok"]
                        break
        skip_ood = bool((self.receipt.get("skip_flags") or {}).get("skip_ood"))
        self.receipt["ood_parity_all_ok"] = (
            True if skip_ood else (bool(regimes_out) and all(rv["ood_parity_all_ok"] for rv in regimes_out.values()))
        )
        sha_bad = [
            {"tag": r.get("tag"), "got": r.get("tokens_sha256"), "rc": r.get("returncode")}
            for r in self.records
            if r.get("prompt_id") == GOLDEN_PROMPT_ID and not r.get("sha256_match")
        ]
        self.receipt["all_golden_sha_match"] = not sha_bad and any(
            r.get("prompt_id") == GOLDEN_PROMPT_ID for r in self.records
        )
        self.receipt["golden_sha_mismatches"] = sha_bad
        self.receipt["aborted_reason"] = self.aborted_reason
        self.receipt["total_runs"] = len(self.records)
        self.receipt["journal_failed"] = self.journal_failed
        if self.journal_failed:
            self.total_new_gpu_faults = None
            self.receipt["journal_qualification_ok"] = False
        self.receipt["TOTAL_NEW_GPU_FAULTS"] = self.total_new_gpu_faults
        self.receipt["journal_fault_count_after"] = journal_fault_count(self.last_fault_counter)
        self.receipt["regimes_never_mixed_in_means"] = True
        self.receipt["prof_diagnostic_excluded_from_warm_abba"] = True

    def write_receipt(self, pass_value: bool | None = None) -> None:
        self.sync_receipt_summaries()
        self.receipt["generated_utc_updated"] = utc_now()
        if pass_value is not None:
            self.receipt["pass"] = pass_value
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.with_suffix(self.out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.out_path)

    def persist_and_verify_thresholds(self, regime: str) -> bool:
        self.receipt["preregistered_thresholds_written_before_candidates"] = True
        self.write_receipt(None)
        try:
            on_disk = json.loads(self.out_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.aborted_reason = f"failed to re-read persisted A/A thresholds from {self.out_path}: {exc}"
            return False
        rblock = on_disk.get("regimes", {}).get(regime, {})
        aa = rblock.get("aa_calibration")
        th = rblock.get("preregistered_thresholds")
        ok = (
            isinstance(aa, dict)
            and _parse_iso_utc(aa.get("computed_before_candidates_utc")) is not None
            and isinstance(th, dict)
            and type(th.get("n_aa")) is int
            and th["n_aa"] >= 1
            and isinstance(th.get("sigma_aa_log"), (int, float))
            and not isinstance(th.get("sigma_aa_log"), bool)
            and _valid_floor(th.get("gross_regression_ratio_floor"))
        )
        if not ok:
            self.aborted_reason = f"persisted A/A calibration or preregistered_thresholds missing for regime {regime}"
        return ok

    def check_mem_for_regime(self, regime: str, tag: str) -> bool:
        if regime != "prewarm_ram":
            return True
        avail = read_mem_available_gib()
        if avail is None or avail < MIN_PREWARM_RAM_GIB:
            msg = (
                f"MemAvailable {avail if avail is not None else 'unknown'} GiB < {MIN_PREWARM_RAM_GIB:.1f} GiB "
                f"before prewarm_ram ({tag}); refusing to run prewarm_ram (fail-closed)"
            )
            print("SKIPPED/FAIL_CLOSED " + msg, flush=True)
            self.aborted_reason = msg
            return False
        return True

    def run_aa_calibration(self, regime: str, timeout_s: float) -> bool:
        arm_ref = 0
        n_pairs = max(1, int(self.args.aa_pairs))
        aa_records: list[dict[str, Any]] = []
        for i in range(2 * n_pairs):
            if self.aborted_reason or _STOP_SIGNAL:
                break
            rec = self.run_one(
                f"{regime}_aa_{i}_arm{arm_ref}", "aa_calibration",
                arm=arm_ref, regime=regime, prompt_id=GOLDEN_PROMPT_ID, prompt_text=DEFAULT_PROMPT,
                gen=GOLDEN_GEN, expected_sha=EXPECTED_SHA256, ctx=4096, prof=False, timeout_s=timeout_s,
            )
            if rec is None:
                break
            aa_records.append(rec)
            if self.aborted_reason:
                break

        tok_s = [
            r["decode"]["tok_s"] for r in aa_records
            if r.get("decode") and r.get("ok") and not r.get("timed_out")
        ]
        if len(tok_s) != 2 * n_pairs or any(t <= 0.0 for t in tok_s):
            self.aborted_reason = self.aborted_reason or (
                f"A/A calibration incomplete or failed for regime {regime}: "
                f"got {len(tok_s)}/{2 * n_pairs} valid arm_ref decode runs"
            )
            self.receipt["aa_calibration"] = None
            self.write_receipt(False)
            return False

        ratios = [tok_s[2 * j] / tok_s[2 * j + 1] for j in range(n_pairs)]
        log_ratios = [math.log(r) for r in ratios if r > 0.0]
        if len(log_ratios) != n_pairs or not log_ratios:
            self.aborted_reason = f"A/A log ratios invalid for regime {regime}"
            self.write_receipt(False)
            return False
        sigma_aa_log = statistics.stdev(log_ratios) if len(log_ratios) >= 2 else abs(log_ratios[0])
        floor = math.exp(-max(0.05, 4.0 * sigma_aa_log))
        ref_mean = statistics.mean(tok_s)

        self.regime_aa[regime] = {
            "arm_ref": arm_ref,
            "n_aa": n_pairs,
            "n_runs": len(tok_s),
            "ratios": ratios,
            "log_ratios": log_ratios,
            "sigma_aa_log": sigma_aa_log,
            "tok_s": tok_s,
            "ref_decode_tok_s_mean": ref_mean,
            "tags": [r["tag"] for r in aa_records],
            "computed_before_candidates_utc": utc_now(),
            "regime": regime,
        }
        self.regime_thresholds[regime] = {
            "n_aa": n_pairs,
            "sigma_aa_log": sigma_aa_log,
            "gross_regression_ratio_floor": floor,
            "formula": "exp(-max(0.05, 4.0 * sigma_aa_log))",
        }
        if not self.persist_and_verify_thresholds(regime):
            self.write_receipt(False)
            return False
        print(
            f"[{regime}] A/A calibration done: n_aa={n_pairs} sigma_aa_log={sigma_aa_log:.6f} "
            f"gross_regression_ratio_floor={floor:.6f} (persisted before candidates)",
            flush=True,
        )
        return True

    def take_final_journal_snapshot(self) -> bool:
        if self.journal_failed or self.baseline_faults is None:
            self.total_new_gpu_faults = None
            self.receipt["journal_failed"] = True
            self.receipt["journal_qualification_ok"] = False
            self.receipt["TOTAL_NEW_GPU_FAULTS"] = None
            return False
        lines, note = read_kernel_journal()
        if lines is None:
            self.receipt["final_journal_note"] = note or "final kernel journal snapshot failed"
            self._fail_journal(note or "final kernel journal snapshot failed")
            return False
        fc = fault_counter(lines)
        if fc is None:
            self._fail_journal("final kernel journal fault counter unavailable")
            return False
        self.last_fault_counter = fc
        self.receipt["journal_fault_count_after"] = journal_fault_count(fc)
        self.total_new_gpu_faults = counter_delta_count(self.baseline_faults, fc)
        ok = type(self.total_new_gpu_faults) is int and self.total_new_gpu_faults == 0
        if not ok:
            self._fail_journal(f"final journal snapshot reports {self.total_new_gpu_faults} new GPU faults")
            return False
        self.receipt["journal_qualification_ok"] = True
        return True

    def run_one(self, tag: str, section: str, *, arm: int, regime: str, prompt_id: str,
                prompt_text: str, gen: int, expected_sha: str | None, ctx: int, prof: bool = False,
                override_lever: str | None = None, timeout_s: float,
                record_timeline: bool = True) -> dict[str, Any] | None:
        if self.aborted_reason is not None:
            return None
        if section in ("abba", "ood_abba") and override_lever is not None:
            self.aborted_reason = f"override_lever={override_lever} is prohibited on timed {section} ({tag})"
            return None
        if _STOP_SIGNAL:
            self.aborted_reason = f"signal {_STOP_SIGNAL} received before {tag}"
            return None
        if not self.check_mem_for_regime(regime, tag):
            return None

        is_candidate_abba = section in ("abba", "ood_abba") and arm != 0 and override_lever is None
        if is_candidate_abba:
            aa = self.regime_aa.get(regime)
            th = self.regime_thresholds.get(regime)
            if (
                not isinstance(aa, dict)
                or not isinstance(th, dict)
                or not _valid_floor(th.get("gross_regression_ratio_floor"))
            ):
                self.aborted_reason = f"missing A/A calibration before candidate arm {tag} (regime {regime})"
                return None
        if self.journal_failed or self.baseline_faults is None:
            self._fail_journal(f"kernel journal unavailable before {tag}: {self.journal_note}")
            return None

        env = arm_env(self.base_env, arm, prof=prof, override_lever=override_lever,
                      card=self.args.card, regime=regime, stage_mb=self.stage_mb, shadow_mode=self.shadow_mode,
                      spec_k=int(self.args.spec))
        cmd = build_engine_cmd(self.args.bin, self.args.model, self.args.draft, self.args.spec,
                               arm=arm, prompt_text=prompt_text, gen=gen, ctx=ctx,
                               override_lever=override_lever)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)
        stdout_path = self.log_dir / f"{safe_tag}.stdout.log"
        stderr_path = self.log_dir / f"{safe_tag}.stderr.log"

        before_lines, before_note = read_kernel_journal()
        before_counter = fault_counter(before_lines)
        before_count = journal_fault_count(before_counter)
        if self.journal_failed or self.baseline_faults is None or before_counter is None:
            self._fail_journal(f"kernel journal unavailable before {tag}: {before_note or self.journal_note}")
            return None
        pre_new = counter_delta_count(self.baseline_faults, before_counter)
        if pre_new is None or pre_new > 0:
            self.aborted_reason = f"{pre_new} pre-existing new GPU faults detected before {tag}"
            return None

        t0 = time.monotonic()
        timed_out = False
        last_poll = t0
        new_faults_during: int | None = 0
        proc: subprocess.Popen[bytes] | None = None
        out_f = stdout_path.open("wb")
        err_f = stderr_path.open("wb")
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f, env=env)
            _register_proc(proc)
            deadline = t0 + timeout_s
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if _STOP_SIGNAL:
                    self.aborted_reason = f"signal {_STOP_SIGNAL} during {tag}"
                    terminate_leader_graceful(proc, grace_s=20.0)
                    break
                now = time.monotonic()
                if now >= deadline:
                    timed_out = True
                    terminate_leader_graceful(proc, grace_s=20.0)
                    if self.aborted_reason is None:
                        self.aborted_reason = (
                            f"subprocess timeout ({timeout_s:.0f}s) during {tag}; "
                            "campaign aborted after possible GPU hang/timeout"
                        )
                    break
                if now - last_poll >= 20.0:
                    cur_lines, cur_note = read_kernel_journal()
                    cur_c = fault_counter(cur_lines)
                    if self.journal_failed or self.baseline_faults is None or cur_c is None:
                        self._fail_journal(
                            f"kernel journal unavailable during {tag}; failing closed"
                            + (f" ({cur_note})" if cur_note else "")
                        )
                        terminate_leader_graceful(proc, grace_s=15.0)
                        break
                    mid_new = counter_delta_count(self.baseline_faults, cur_c)
                    if mid_new is None or mid_new > 0:
                        self.aborted_reason = f"{mid_new} new GPU faults during {tag}; stopping new launches"
                        terminate_leader_graceful(proc, grace_s=15.0)
                        break
                    last_poll = now
                time.sleep(0.5)
        finally:
            if proc is not None and proc.poll() is None:
                terminate_leader_graceful(proc, grace_s=15.0)
            rc_done = proc.returncode if proc is not None else -1
            _unregister_proc(proc)
            out_f.close()
            err_f.close()

        wall_s = round(time.monotonic() - t0, 3)
        after_lines, after_note = read_kernel_journal()
        after_counter = fault_counter(after_lines)
        after_count = journal_fault_count(after_counter)
        campaign_new: int | None = None
        if self.baseline_faults is not None:
            if after_counter is not None and not self.journal_failed:
                self.last_fault_counter = after_counter
                campaign_new = counter_delta_count(self.baseline_faults, after_counter)
                self.total_new_gpu_faults = campaign_new
                new_faults_during = counter_delta_count(before_counter, after_counter)
                if campaign_new is not None and campaign_new > 0 and self.aborted_reason is None:
                    self.aborted_reason = f"{campaign_new} new GPU faults after {tag}; stopping new launches"
            else:
                self.receipt.setdefault("journal_transient_failures", []).append(tag)
                self._fail_journal(
                    f"kernel journal unavailable after {tag}; failing closed"
                    + (f" ({after_note})" if after_note else "")
                )

        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_engine_output(stdout, stderr, expected_sha=expected_sha)

        rc = proc.returncode if proc is not None and proc.returncode is not None else rc_done
        dec_ok = (
            parsed["decode"] is not None
            and parsed["decode"]["n"] == gen
            and parsed["decode"]["ms"] > 0.0
            and parsed["decode"]["tok_s"] > 0.0
            and parsed["tokens_count"] == gen
        )
        telemetry = parse_nc2_banner(stderr)
        banner_ok, banner_errs = verify_nc2_banner(
            telemetry, expected_nc2_settings(arm, override_lever, regime, shadow_mode=self.shadow_mode)
        )
        journal_run_ok = (
            not self.journal_failed
            and self.baseline_faults is not None
            and before_counter is not None
            and after_counter is not None
            and campaign_new == 0
            and new_faults_during == 0
        )

        candidate_ratio: float | None = None
        candidate_ratio_baseline: str | None = None
        ratio_floor_ok: bool | None = None
        floor_val: float | None = None
        if is_candidate_abba:
            floor_val = float(self.regime_thresholds[regime]["gross_regression_ratio_floor"])
            if parsed["decode"] is not None and parsed["decode"]["tok_s"] > 0:
                d0 = [
                    float(r["decode"]["tok_s"])
                    for r in self.records
                    if r.get("regime") == regime
                    and r.get("prompt_id") == prompt_id
                    and r.get("section") == section
                    and r.get("arm") == 0
                    and r.get("override_lever") is None
                    and r.get("decode")
                    and _valid_pos_num(r["decode"].get("tok_s"))
                ]
                if d0:
                    candidate_ratio = float(parsed["decode"]["tok_s"]) / statistics.mean(d0)
                    candidate_ratio_baseline = f"{regime}:{prompt_id}:arm0"
                    ratio_floor_ok = bool(candidate_ratio >= floor_val)

        vram_val = parsed["vram_gib"]
        vram_ok = bool(vram_val is not None and math.isfinite(vram_val) and vram_val <= MAX_VRAM_GIB and vram_val <= self.vram_cap_gib)
        ctx_errs = ctx_agreement_errors({"ctx": ctx, "cmd": cmd, **parsed}, ctx)
        ctx_ok = not ctx_errs

        mtp_active_expected = bool(env.get(MTP_ENV_KEY) != "0")
        rec: dict[str, Any] = {
            "tag": tag,
            "section": section,
            "regime": regime,
            "prompt_id": prompt_id,
            "prompt": prompt_text,
            "is_ood": expected_sha is None,
            "arm": arm,
            "prof": bool(prof),
            "override_lever": override_lever,
            "stage_mb": self.stage_mb,
            "ctx": ctx,
            "gen": gen,
            "draft": str(self.args.draft) if "--draft" in cmd else None,
            "spec": int(self.args.spec) if "--spec" in cmd else None,
            "draft_cli": "--draft" in cmd,
            "fallback": bool(override_lever == MTP_ROLLBACK_LEVER),
            "mtp_expected_active": mtp_active_expected,
            "physical_card": int(self.args.card),
            "device_card_index": 0,
            "cmd": cmd,
            "env": summarize_env(env),
            "env_overrides_recorded": _stripped_env_overrides(self.base_env),
            "unrecorded_warmup": not record_timeline,
            "mem_available_gib": read_mem_available_gib() if regime == "prewarm_ram" else None,
            "nc2_telemetry": telemetry,
            "nc2_banner_ok": banner_ok,
            "nc2_banner_errors": banner_errs,
            "banner_prewarm": (telemetry or {}).get("prewarm"),
            "returncode": rc,
            "timed_out": timed_out,
            "wall_s": wall_s,
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "journal_faults_before": before_count,
            "journal_faults_after": after_count,
            "journal_new_faults_this_run": new_faults_during,
            "journal_run_ok": journal_run_ok,
            "TOTAL_NEW_GPU_FAULTS": campaign_new,
            "candidate_ratio": candidate_ratio,
            "candidate_ratio_baseline": candidate_ratio_baseline,
            "ratio_floor_ok": ratio_floor_ok,
            "gross_regression_ratio_floor": floor_val if candidate_ratio is not None else None,
            "vram_within_cap": vram_ok,
            "ctx_ok": ctx_ok,
            "ctx_errors": ctx_errs,
            "excluded_from_abba_means": section not in ("abba", "ood_abba"),
            **parsed,
            "mtp_ok": False,
            "mtp_errors": [],
            "ok": False,
        }
        mtp_errs = mtp_agreement_errors(rec, int(self.args.spec), expected_hnorm_post=self.expected_hnorm_post)
        mtp_ok = not mtp_errs
        rec["mtp_ok"] = mtp_ok
        rec["mtp_errors"] = mtp_errs
        ok = (
            type(rc) is int and rc == 0
            and not timed_out
            and parsed["sha256_match"] is True
            and banner_ok
            and dec_ok
            and journal_run_ok
            and vram_ok
            and ctx_ok
            and mtp_ok
        )
        if is_candidate_abba and ratio_floor_ok is not True:
            ok = False
        rec["ok"] = ok
        if record_timeline:
            self.records.append(rec)
        else:
            self.ood_warmup_runs.append(rec)

        print(
            f"[{tag}] rc={rc} wall={wall_s}s decode_tok_s={(parsed['decode'] or {}).get('tok_s')} "
            f"vram_gib={parsed['vram_gib']} sha_ok={parsed['sha256_match']} banner_ok={banner_ok} "
            f"mtp_active={mtp_active_expected} mtp_ok={mtp_ok} "
            f"avg_acc_drafts={rec['mtp_telemetry']['avg_accepted_drafts_per_step']} "
            f"pw={rec['banner_prewarm']} cand_ratio={candidate_ratio} new_faults={campaign_new} ok={ok}",
            flush=True,
        )
        self.write_receipt(None)
        return rec


def _run_ood_warmup(camp: Campaign, regime: str, spec: dict[str, Any], timeout_s: float) -> bool:
    """One untimed, non-timeline arm0 warmup for an OOD prompt (warms cold OS-cache pages before timed ABBA)."""
    warm = camp.run_one(
        f"{regime}_{spec['prompt_id']}_ood_warmup_arm0", "ood_warmup",
        arm=0, regime=regime, prompt_id=spec["prompt_id"], prompt_text=spec["prompt"],
        gen=OOD_GEN, expected_sha=None, ctx=4096, prof=False, timeout_s=timeout_s,
        record_timeline=False,
    )
    ok = (
        warm is not None
        and warm.get("ok") is True
        and type(warm.get("returncode")) is int and warm.get("returncode") == 0
        and _is_strict_zero_int(warm.get("journal_new_faults_this_run"))
        and _is_strict_zero_int(warm.get("TOTAL_NEW_GPU_FAULTS"))
    )
    if not ok:
        w = warm or {}
        camp.aborted_reason = camp.aborted_reason or (
            f"OOD warmup failed for {spec['prompt_id']} in {regime}: "
            f"ok={w.get('ok')!r} rc={w.get('returncode')!r} "
            f"new_faults={w.get('journal_new_faults_this_run')!r} total_new={w.get('TOTAL_NEW_GPU_FAULTS')!r}"
        )
        return False
    return True


def run_ood_stage(camp: Campaign, regime: str) -> None:
    """Run OOD prompts in one regime, warming OS cache per OOD prompt in warm_os_cache unless opted out."""
    if bool(getattr(camp.args, "skip_ood", False)):
        return
    order = abba_order_for(bool(camp.args.quick))
    no_ood_warmup = bool(getattr(camp.args, "no_ood_warmup", False))
    timeout_s = float(camp.args.timeout_s)
    for spec in OOD_PROMPTS:
        if camp.aborted_reason:
            break
        if regime == "warm_os_cache" and not no_ood_warmup:
            if not _run_ood_warmup(camp, regime, spec, timeout_s):
                break
        for idx, arm in enumerate(order):
            if camp.aborted_reason:
                break
            camp.run_one(
                f"{regime}_{spec['prompt_id']}_{idx}_arm{arm}", "ood_abba",
                arm=arm, regime=regime, prompt_id=spec["prompt_id"], prompt_text=spec["prompt"],
                gen=OOD_GEN, expected_sha=None, ctx=4096, prof=False, timeout_s=timeout_s,
            )
        camp.write_receipt(None)


def _warmup_ok_or_abort(camp: Campaign, warm: dict[str, Any] | None, regime: str) -> bool:
    if warm is None or camp.aborted_reason:
        return False
    if warm.get("ok") is not True or type(warm.get("returncode")) is not int or warm.get("returncode") != 0:
        camp.aborted_reason = (
            f"warmup failed for regime {regime}: ok={warm.get('ok')!r} returncode={warm.get('returncode')!r}"
        )
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_bin = DEFAULT_BIN if Path(DEFAULT_BIN).exists() else FALLBACK_BIN
    p.add_argument("--bin", default=default_bin, help=f"b70_engine binary path (default {default_bin})")
    p.add_argument("--model", default=DEFAULT_MODEL, help="UD-Q4_K_XL shard-1 GGUF path")
    p.add_argument("--draft", default=DEFAULT_DRAFT, help=f"MTP draft GGUF path (default {DEFAULT_DRAFT})")
    p.add_argument("--spec", type=int, choices=(1, 2, 3, 4, 5), default=3,
                   help="MTP draft spec depth K (1..5; >3 passed via B70_NEMOCHONK_MTP_SPEC, default 3)")
    p.add_argument("--shadow-mode", type=int, choices=(1, 2), default=2,
                   help="arm1 shadow head mode: 2 (default, NC5 default unset -> banner shadow=2) or 1 "
                        "(explicitly passes B70_NEMOCHONK_MTP_SHADOW_HEAD=1 -> banner shadow=1)")
    p.add_argument("--card", type=int, default=0, help="GPU card index (default 0)")
    p.add_argument("--out", default=DEFAULT_OUT, help="Output JSON receipt path")
    p.add_argument("--regime", choices=("warm_os_cache", "prewarm_ram", "both"), default="warm_os_cache",
                   help="Cache regime (never mixes regimes in one mean/table)")
    p.add_argument("--aa-pairs", type=int, default=2,
                   help="Number of live arm_ref->arm_ref A/A pairs run BEFORE candidate arms (>=1, default 2)")
    p.add_argument("--quick", action="store_true",
                   help="Fast verification: [0,1] per prompt (parity still enforced), prof on arm1 only, "
                        "MTP=0 rollback only, skips ctx=32768 and extra levers")
    p.add_argument("--timeout-s", type=float, default=900.0, help="Per-process timeout in seconds")
    p.add_argument("--vram-cap-gib", type=float, default=MAX_VRAM_GIB,
                   help="VRAM ceiling in GiB (default and absolute maximum 30.1)")
    p.add_argument("--stage-mb", type=int, default=None,
                   help="Explicit B70_NEMOCHONK_STAGE_MB in MiB (range 8..4096; default None = engine default)")
    p.add_argument("--no-ood-warmup", action="store_true",
                   help="Skip per-prompt untimed arm0 OOD OS-cache warmup in warm_os_cache regime")
    p.add_argument("--oneapi-setvars", default=None, help="Path to oneAPI setvars.sh")
    p.add_argument("--no-source-oneapi", action="store_true", help="Do not source oneAPI; use caller environment")
    p.add_argument("--skip-rollback", action="store_true", help="Skip rollback matrix")
    p.add_argument("--skip-prof", action="store_true", help="Skip B70_PROF=1 diagnostic pass")
    p.add_argument("--skip-long-ctx", action="store_true", help="Skip ctx=32768 smoke")
    p.add_argument("--skip-ood", action="store_true", help="Skip OOD gen=128 prompts (explicit opt-out)")
    p.add_argument("--self-test", action="store_true", help="Run offline synthetic fail-closed unit tests and exit")
    args = p.parse_args(argv)

    if args.self_test:
        return run_self_tests()

    if args.aa_pairs < 1:
        print("ERROR: --aa-pairs must be >= 1", file=sys.stderr)
        return 2
    if args.stage_mb is not None and not _valid_stage_mb(args.stage_mb):
        print("ERROR: --stage-mb must be an integer in 8..4096", file=sys.stderr)
        return 2
    if not (isinstance(args.vram_cap_gib, (int, float)) and math.isfinite(args.vram_cap_gib)
            and 0 < args.vram_cap_gib <= MAX_VRAM_GIB):
        print(f"ERROR: --vram-cap-gib must be in (0, {MAX_VRAM_GIB}]", file=sys.stderr)
        return 2

    bin_path = Path(args.bin)
    if not bin_path.is_file():
        print(f"ERROR: binary not found: {bin_path}", file=sys.stderr)
        return 2
    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"ERROR: model GGUF not found: {model_path}", file=sys.stderr)
        return 2
    draft_path = Path(args.draft)
    if not draft_path.is_file():
        print(f"ERROR: MTP draft GGUF not found: {draft_path}", file=sys.stderr)
        return 2

    base_env, oneapi_note = source_oneapi_env(args.oneapi_setvars, args.no_source_oneapi)
    camp = Campaign(args, base_env, oneapi_note)
    camp.receipt["git_head"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip() or None
    camp.receipt["binary_sha256"] = sha256_file(bin_path)
    camp.receipt["binary_bytes"] = bin_path.stat().st_size
    camp.receipt["model_shard1_bytes"] = model_path.stat().st_size
    camp.receipt["draft_bytes"] = draft_path.stat().st_size
    camp.receipt["draft_sha256"] = sha256_file(draft_path)

    if camp.baseline_faults is None or camp.journal_failed:
        camp.aborted_reason = f"kernel journal unavailable at campaign start: {camp.journal_note}"
        camp.write_receipt(False)
        print(f"RESULT_JSON {camp.out_path}")
        print(f"WAVE_NC7_PASS=0 FAIL_CLOSED missing_journal TOTAL_NEW_GPU_FAULTS={camp.total_new_gpu_faults}")
        return 1

    for regime in camp.regimes_requested:
        if camp.aborted_reason or _STOP_SIGNAL:
            break
        if not camp.check_mem_for_regime(regime, f"{regime} start"):
            camp.write_receipt(False)
            break

        warm = camp.run_one(
            f"{regime}_warmup_arm1", "warmup", arm=1, regime=regime, prompt_id=GOLDEN_PROMPT_ID,
            prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN, expected_sha=EXPECTED_SHA256, ctx=4096,
            prof=False, timeout_s=args.timeout_s,
        )
        if not _warmup_ok_or_abort(camp, warm, regime):
            camp.write_receipt(False)
            break

        if not camp.run_aa_calibration(regime, args.timeout_s):
            camp.aborted_reason = camp.aborted_reason or f"A/A calibration failed for regime {regime}"
            camp.write_receipt(False)
            break

        if not camp.receipt["preregistered_thresholds_written_before_candidates"]:
            camp.aborted_reason = f"A/A thresholds were not persisted before candidates in {regime}"
            camp.write_receipt(False)
            break
        now_cand_ts = utc_now()
        camp.regime_candidate_started_utc.setdefault(regime, now_cand_ts)
        if camp.receipt["candidate_arms_started_utc"] is None:
            camp.receipt["candidate_arms_started_utc"] = now_cand_ts

        golden_order = abba_order_for(args.quick)
        for idx, arm in enumerate(golden_order):
            if camp.aborted_reason:
                break
            camp.run_one(
                f"{regime}_abba_{idx}_arm{arm}", "abba", arm=arm, regime=regime, prompt_id=GOLDEN_PROMPT_ID,
                prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN, expected_sha=EXPECTED_SHA256, ctx=4096,
                prof=False, timeout_s=args.timeout_s,
            )
        camp.write_receipt(None)

        run_ood_stage(camp, regime)

        if not args.skip_prof and not camp.aborted_reason:
            prof_arms = [1] if args.quick else [0, 1]
            for arm in prof_arms:
                if camp.aborted_reason:
                    break
                camp.run_one(
                    f"{regime}_prof_arm{arm}", "prof_diagnostic", arm=arm, regime=regime,
                    prompt_id=GOLDEN_PROMPT_ID, prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN,
                    expected_sha=EXPECTED_SHA256, ctx=4096, prof=True, timeout_s=args.timeout_s,
                )

        if not args.skip_rollback and not camp.aborted_reason:
            for lever in rollback_levers_for(regime, args.quick):
                if camp.aborted_reason:
                    break
                safe = re.sub(r"[^a-z0-9]+", "", lever.removeprefix("B70_NEMOCHONK_").lower())
                camp.run_one(
                    f"{regime}_rollback_{safe}", "rollback", arm=1, regime=regime,
                    prompt_id=GOLDEN_PROMPT_ID, prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN,
                    expected_sha=EXPECTED_SHA256, ctx=4096, prof=False, override_lever=lever,
                    timeout_s=args.timeout_s,
                )

        if not args.quick and not args.skip_long_ctx and not camp.aborted_reason:
            camp.run_one(
                f"{regime}_ctx32768_smoke", "ctx32768_smoke", arm=1, regime=regime,
                prompt_id=GOLDEN_PROMPT_ID, prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN,
                expected_sha=EXPECTED_SHA256, ctx=32768, prof=False, timeout_s=args.timeout_s,
            )
        camp.write_receipt(None)

    camp.receipt["expected_run_count"] = compute_expected_run_count(args, camp.regimes_requested)
    final_snapshot_ok = camp.take_final_journal_snapshot()
    faults_ok = bool(
        camp.baseline_faults is not None
        and not camp.journal_failed
        and final_snapshot_ok
        and _is_strict_zero_int(camp.total_new_gpu_faults)
    )
    camp.receipt["journal_qualification_ok"] = faults_ok
    camp.receipt["quick_skipped"] = (
        ["rollback levers other than B70_NEMOCHONK_MTP=0", "ctx32768_smoke", "B70_PROF=1 arm 0",
         "second arm1->arm0 pair in ABBA (quick [0,1] order)"]
        if args.quick else []
    )
    if args.skip_ood:
        camp.receipt["quick_skipped"].append("OOD gen=128 prompts (explicit --skip-ood)")
    if args.skip_long_ctx:
        camp.receipt["quick_skipped"].append("ctx32768_smoke (explicit --skip-long-ctx)")
    if args.skip_rollback:
        camp.receipt["quick_skipped"].append("rollback matrix (explicit --skip-rollback)")
    if args.skip_prof:
        camp.receipt["quick_skipped"].append("B70_PROF=1 diagnostic (explicit --skip-prof)")
    if args.no_ood_warmup:
        camp.receipt["quick_skipped"].append("warm_os_cache per-OOD arm0 cache warmups (explicit --no-ood-warmup)")

    camp.sync_receipt_summaries()
    fc_ok, fc_errs = evaluate_fail_closed(camp.receipt)
    camp.receipt["fail_closed_errors"] = [] if fc_ok else fc_errs
    final_pass = bool(fc_ok and faults_ok and camp.aborted_reason is None and not camp.journal_failed)
    camp.receipt["pass"] = final_pass
    camp.receipt["generated_utc_end"] = utc_now()
    camp.write_receipt(final_pass)

    print(f"RESULT_JSON {camp.out_path}")
    for rname, rdata in camp.receipt.get("regimes", {}).items():
        t = rdata.get("tables", {}).get(GOLDEN_PROMPT_ID, {})
        print(
            f"SUMMARY regime={rname} golden_decode_speedup={t.get('decode_tok_s_speedup_arm1_over_arm0')} "
            f"ood_parity_all_ok={rdata.get('ood_parity_all_ok')}",
            flush=True,
        )
    print(
        f"WAVE_NC7_PASS={int(final_pass)} TOTAL_NEW_GPU_FAULTS={camp.total_new_gpu_faults} "
        f"runs={len(camp.records)}/{camp.receipt['expected_run_count']} aborted={camp.aborted_reason}"
    )
    cleanup_all_procs()
    return 0 if final_pass else 1


# ---- Offline self-test ------------------------------------------------------------------------------------------


def _synth_timestamp(offset_s: float) -> str:
    base = datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc)
    return (base + timedelta(seconds=offset_s)).isoformat()


def _make_synth_campaign(regimes: tuple[str, ...] = ("warm_os_cache",), *, quick: bool = False,
                         skip_ood: bool = False, skip_rollback: bool = False, skip_long_ctx: bool = False,
                         skip_prof: bool = False, spec_k: int = 3, sigma: float = 0.005,
                         golden_tok_s: list[float] | None = None,
                         ood_tok_s: dict[str, list[float]] | None = None,
                         base_tok_s: float = 10.0, stage_mb: int | None = None,
                         no_ood_warmup: bool = False, shadow_mode: int = 2,
                         expected_hnorm_post: int = DEFAULT_EXPECTED_HNORM_POST) -> Campaign:
    regime_arg = "both" if len(regimes) > 1 else regimes[0]
    args = argparse.Namespace(
        regime=regime_arg, quick=quick, aa_pairs=2, skip_ood=skip_ood, skip_rollback=skip_rollback,
        skip_long_ctx=skip_long_ctx, skip_prof=skip_prof, card=0, spec=spec_k, draft=DEFAULT_DRAFT,
        model=DEFAULT_MODEL, bin="/synthetic/b70_engine", out="/tmp/nc5_synthetic_unused.json",
        vram_cap_gib=30.1, stage_mb=stage_mb, no_ood_warmup=no_ood_warmup, shadow_mode=shadow_mode,
        expected_hnorm_post=expected_hnorm_post,
    )
    args.spec = spec_k
    camp = Campaign(args, {"PATH": "/usr/bin"}, "synthetic oneAPI env (no source)", skip_journal_read=True)
    camp.out_path = Path("/tmp/nc5_synthetic_unused.json")
    floor = math.exp(-max(0.05, 4.0 * sigma))
    order = abba_order_for(quick)

    def add_rec(tag: str, section: str, arm: int, regime: str, pid: str, prompt_text: str,
                gen: int, tok_s: float, *, expected_sha: str | None, ctx: int = 4096,
                prof: bool = False, override_lever: str | None = None, vram: float = 26.5,
                ood_sha: str | None = None) -> dict[str, Any]:
        env = arm_env(camp.base_env, arm, prof=prof, override_lever=override_lever,
                      card=0, regime=regime, stage_mb=stage_mb, shadow_mode=shadow_mode, spec_k=spec_k)
        exp_b = expected_nc2_settings(arm, override_lever, regime, shadow_mode=shadow_mode)
        telemetry = {
            "xetile16": exp_b["xetile16"], "prefetch": exp_b["prefetch"],
            "direct_dma": exp_b["direct_dma"],
            "cache_slots": 0 if exp_b["cache_zero"] else 64,
            "prewarm": exp_b["prewarm"],
            "q8_fast": exp_b["q8_fast"], "shadow": exp_b["shadow"], "gdp_fuse": exp_b["gdp_fuse"],
            "q8_fast_values": [exp_b["q8_fast"]], "shadow_values": [exp_b["shadow"]],
            "gdp_fuse_values": [exp_b["gdp_fuse"]],
            "xetile16_values": [exp_b["xetile16"]], "prefetch_values": [exp_b["prefetch"]],
            "direct_dma_values": [exp_b["direct_dma"]],
            "cache_slots_values": [0 if exp_b["cache_zero"] else 64],
        }
        for bname in (*NC6_BANNER_NAMES, *NC7_BANNER_NAMES):
            telemetry[bname] = exp_b[bname]
            telemetry[f"{bname}_values"] = [exp_b[bname]]
        nc6_bstr = " ".join(f"{n}={exp_b[n]}" for n in NC6_BANNER_NAMES)
        nc7_bstr = " ".join(f"{n}={exp_b[n]}" for n in NC7_BANNER_NAMES)
        banner_ok, banner_errs = verify_nc2_banner(telemetry, exp_b)
        cmd = build_engine_cmd(camp.args.bin, camp.args.model, camp.args.draft, camp.args.spec,
                               arm=arm, prompt_text=prompt_text, gen=gen, ctx=ctx,
                               override_lever=override_lever)
        tok_sha = EXPECTED_SHA256 if expected_sha is not None else (ood_sha or sha256_tokens([len(prompt_text), gen, 7]))
        sha_ok = (tok_sha == expected_sha) if expected_sha is not None else (tok_sha is not None)
        vram_ok = bool(vram is not None and math.isfinite(vram) and vram <= camp.vram_cap_gib)
        mtp_off = (override_lever == MTP_ROLLBACK_LEVER)
        banner_mtp_val = 0 if mtp_off else int(camp.args.spec)
        banner_hnorm = 0 if mtp_off else expected_hnorm_post
        stderr_text = (
            f"[nemochonk] card 0: 28.00 GiB on the card, 45.00 GiB of MXFP4 experts in host RAM, staging 2 x 128 "
            f"experts (1024 MiB), kv=f16 xetile16={telemetry['xetile16']} prefetch={telemetry['prefetch']} "
            f"direct_dma={telemetry['direct_dma']} cache_slots={telemetry['cache_slots']} mtp={banner_mtp_val} "
            f"hnorm_post={banner_hnorm} q8_fast={telemetry['q8_fast']} shadow={telemetry['shadow']} "
            f"gdp_fuse={telemetry['gdp_fuse']} {nc6_bstr} {nc7_bstr}\n"
            f"[nemochonk] expert cache: 20000 MiB, 10.0% of the experts, advise=1 prewarm={telemetry['prewarm']}\n"
        )
        if not mtp_off:
            k_d = int(camp.args.spec)
            steps_s = max(1, (gen - 1 + k_d) // (k_d + 1))
            accepted_s = (gen - 1) - steps_s
            drafted_s = min(k_d * steps_s, accepted_s + steps_s // 2)
            em_t = (accepted_s + steps_s) / steps_s
            acc_pct = 100.0 * accepted_s / max(drafted_s, 1)
            stderr_text += (
                f"[nemochonk] mtp={k_d} spec=nemochonk-mtp(k={k_d}) hnorm_post={expected_hnorm_post} draft=/synthetic.gguf: 1800.0 MiB\n"
            )
            stdout_text = (
                f"DISPATCH backend=b70-universal ctx={ctx} slots=1\n"
                f"[b70_engine] Loaded NemoChonk on card(s) 0 | ctx={ctx} slots=1 kv=f16 mtp={k_d} | VRAM={vram:.2f} GiB | 4.00s\n"
                f"DECODE  {gen} tok in {1000.0 * gen / tok_s:.2f} ms ({tok_s:.2f} tok/s) "
                f"[kv=f16, tp=1, slots=1, nemochonk-mtp={k_d}, steps={steps_s}, tok/step={em_t:.2f}, "
                f"accept={accepted_s}/{drafted_s} ({acc_pct:.1f}%), mode=lossless]\n"
                f"TOKENS 1,2,3\n"
            )
        else:
            stdout_text = (
                f"DISPATCH backend=b70-universal ctx={ctx} slots=1\n"
                f"[b70_engine] Loaded NemoChonk on card(s) 0 | ctx={ctx} slots=1 kv=f16 mtp=0 | VRAM={vram:.2f} GiB | 4.00s\n"
                f"DECODE  {gen} tok in {1000.0 * gen / tok_s:.2f} ms ({tok_s:.2f} tok/s) "
                f"[kv=f16, tp=1, slots=1, mtp=0, mode=lossless]\n"
                f"TOKENS 1,2,3\n"
            )
        mtp_tel = parse_mtp_telemetry(stdout_text, stderr_text)
        cand_ratio = None
        cand_base = None
        ratio_floor_ok = None
        if section in ("abba", "ood_abba") and arm != 0 and override_lever is None:
            d0 = [
                float(r["decode"]["tok_s"]) for r in camp.records
                if r.get("regime") == regime and r.get("prompt_id") == pid and r.get("section") == section
                and r.get("arm") == 0 and r.get("decode") and _valid_pos_num(r["decode"].get("tok_s"))
            ]
            if d0:
                cand_ratio = float(tok_s) / statistics.mean(d0)
                cand_base = f"{regime}:{pid}:arm0"
                ratio_floor_ok = bool(cand_ratio >= floor)
        rec: dict[str, Any] = {
            "tag": tag, "section": section, "regime": regime, "prompt_id": pid, "prompt": prompt_text,
            "is_ood": expected_sha is None, "arm": arm, "prof": bool(prof),
            "override_lever": override_lever, "stage_mb": stage_mb, "ctx": ctx, "gen": gen,
            "env_overrides_recorded": {},
            "draft": str(camp.args.draft) if "--draft" in cmd else None,
            "spec": int(camp.args.spec) if "--spec" in cmd else None,
            "draft_cli": "--draft" in cmd,
            "fallback": bool(override_lever == MTP_ROLLBACK_LEVER),
            "mtp_expected_active": bool(env.get(MTP_ENV_KEY) != "0"),
            "physical_card": 0, "device_card_index": 0, "cmd": cmd,
            "env": summarize_env(env), "mem_available_gib": 70.0 if regime == "prewarm_ram" else None,
            "nc2_telemetry": telemetry, "nc2_banner_ok": banner_ok, "nc2_banner_errors": banner_errs,
            "banner_prewarm": exp_b["prewarm"], "returncode": 0, "timed_out": False, "wall_s": 5.0,
            "stdout_log": "/dev/null", "stderr_log": "/dev/null",
            "journal_faults_before": 0, "journal_faults_after": 0,
            "journal_new_faults_this_run": 0, "journal_run_ok": True, "TOTAL_NEW_GPU_FAULTS": 0,
            "candidate_ratio": cand_ratio, "candidate_ratio_baseline": cand_base,
            "ratio_floor_ok": ratio_floor_ok,
            "gross_regression_ratio_floor": floor if cand_ratio is not None else None,
            "vram_within_cap": vram_ok,
            "excluded_from_abba_means": section not in ("abba", "ood_abba"),
            "prefill": {"n": 32, "ms": 50.0, "tok_s": 640.0},
            "decode": {"n": gen, "ms": 1000.0 * gen / tok_s, "tok_s": tok_s},
            "tokens_count": gen, "tokens_sha256": tok_sha, "expected_sha256": expected_sha,
            "sha256_match": sha_ok, "vram_gib": vram,
            "loaded_ctx": ctx, "loaded_ctx_values": [ctx],
            "hnorm_post": mtp_tel["hnorm_post"], "load_s": 4.0, "text": "synthetic",
            "prof_line_count": 0, "prof_lines_sample": [],
            "mtp_telemetry": mtp_tel,
            "mtp_ok": False, "mtp_errors": [], "ctx_ok": False, "ctx_errors": [],
            "ok": False,
        }
        ctx_errs_s = ctx_agreement_errors(rec, ctx)
        rec["ctx_ok"] = not ctx_errs_s
        rec["ctx_errors"] = ctx_errs_s
        mtp_errs_s = mtp_agreement_errors(rec, int(camp.args.spec), expected_hnorm_post=expected_hnorm_post)
        rec["mtp_ok"] = not mtp_errs_s
        rec["mtp_errors"] = mtp_errs_s
        ok = (
            type(tok_s) is float and tok_s > 0.0 and sha_ok and banner_ok and vram_ok
            and rec["ctx_ok"] and rec["mtp_ok"]
            and (not (section in ("abba", "ood_abba") and arm != 0 and override_lever is None)
                 or ratio_floor_ok is True)
        )
        rec["ok"] = ok
        camp.records.append(rec)
        return rec

    # Match the live runner's exact per-regime order: warmup -> A/A -> ABBA -> OOD -> prof -> rollback -> smoke.
    for r_idx, rname in enumerate(regimes):
        add_rec(f"{rname}_warmup_arm1", "warmup", 1, rname, GOLDEN_PROMPT_ID, DEFAULT_PROMPT,
                GOLDEN_GEN, 10.5, expected_sha=EXPECTED_SHA256)

        aa_records = []
        # Choose A/A pair ratios so stdev(log_ratios) == sigma (for 2 pairs: +/- sigma/sqrt(2)).
        log_targets = [-sigma / math.sqrt(2.0), +sigma / math.sqrt(2.0)]
        pair_targets = [math.exp(x) for x in log_targets]
        for j in range(2):
            sq = math.sqrt(pair_targets[j])
            for half, mult in ((0, sq), (1, 1.0 / sq)):
                i = 2 * j + half
                rec_aa = add_rec(f"{rname}_aa_{i}", "aa_calibration", 0, rname, GOLDEN_PROMPT_ID,
                                 DEFAULT_PROMPT, GOLDEN_GEN, base_tok_s * mult, expected_sha=EXPECTED_SHA256)
                aa_records.append(rec_aa)
        tok_s_list = [float(r["decode"]["tok_s"]) for r in aa_records]
        ratios = [tok_s_list[0] / tok_s_list[1], tok_s_list[2] / tok_s_list[3]]
        log_ratios = [math.log(x) for x in ratios]
        sigma_actual = statistics.stdev(log_ratios)
        floor = math.exp(-max(0.05, 4.0 * sigma_actual))
        aa_ts = _synth_timestamp(r_idx * 1000 + 10)
        camp.regime_aa[rname] = {
            "arm_ref": 0, "n_aa": 2, "n_runs": 4, "ratios": ratios, "log_ratios": log_ratios,
            "sigma_aa_log": sigma_actual, "tok_s": tok_s_list, "ref_decode_tok_s_mean": statistics.mean(tok_s_list),
            "tags": [r["tag"] for r in aa_records],
            "computed_before_candidates_utc": aa_ts, "regime": rname,
        }
        camp.regime_thresholds[rname] = {
            "n_aa": 2, "sigma_aa_log": sigma_actual, "gross_regression_ratio_floor": floor,
            "formula": "exp(-max(0.05, 4.0 * sigma_aa_log))",
        }
        camp.receipt["preregistered_thresholds_written_before_candidates"] = True
        cand_ts = _synth_timestamp(r_idx * 1000 + 20)
        camp.regime_candidate_started_utc[rname] = cand_ts
        if camp.receipt["candidate_arms_started_utc"] is None:
            camp.receipt["candidate_arms_started_utc"] = cand_ts

        g_vals = golden_tok_s or [10.0 if a == 0 else 11.0 for a in order]
        if len(g_vals) != len(order):
            raise ValueError("golden_tok_s length must match abba order length")
        for idx, arm in enumerate(order):
            add_rec(f"{rname}_abba_{idx}_arm{arm}", "abba", arm, rname, GOLDEN_PROMPT_ID, DEFAULT_PROMPT,
                    GOLDEN_GEN, g_vals[idx], expected_sha=EXPECTED_SHA256)

        if rname == "warm_os_cache" and not skip_ood and not no_ood_warmup:
            for spec in OOD_PROMPTS:
                osha_w = sha256_tokens([len(spec["prompt"]), OOD_GEN, 7])
                ow_rec = add_rec(f"{rname}_{spec['prompt_id']}_ood_warmup_arm0", "ood_warmup", 0, rname,
                                 spec["prompt_id"], spec["prompt"], OOD_GEN, 10.0,
                                 expected_sha=None, vram=29.0, ood_sha=osha_w)
                camp.records.remove(ow_rec)
                ow_rec["excluded_from_abba_means"] = True
                ow_rec["unrecorded_warmup"] = True
                camp.ood_warmup_runs.append(ow_rec)

        if not skip_ood:
            for spec in OOD_PROMPTS:
                pid = spec["prompt_id"]
                custom = (ood_tok_s or {}).get(pid)
                vals = custom if custom is not None else [10.0 if a == 0 else 11.0 for a in order]
                osha = sha256_tokens([len(spec["prompt"]), OOD_GEN, 7])
                for idx, arm in enumerate(order):
                    add_rec(f"{rname}_{pid}_{idx}_arm{arm}", "ood_abba", arm, rname, pid, spec["prompt"],
                            OOD_GEN, vals[idx], expected_sha=None, ood_sha=osha)

        if not skip_prof:
            for arm in ([1] if quick else [0, 1]):
                add_rec(f"{rname}_prof_arm{arm}", "prof_diagnostic", arm, rname, GOLDEN_PROMPT_ID,
                        DEFAULT_PROMPT, GOLDEN_GEN, 10.5, expected_sha=EXPECTED_SHA256, prof=True)

        if not skip_rollback:
            for lever in rollback_levers_for(rname, quick):
                add_rec(f"{rname}_rollback_{lever}", "rollback", 1, rname, GOLDEN_PROMPT_ID, DEFAULT_PROMPT,
                        GOLDEN_GEN, 10.5, expected_sha=EXPECTED_SHA256, override_lever=lever)

        if not quick and not skip_long_ctx:
            add_rec(f"{rname}_ctx32768_smoke", "ctx32768_smoke", 1, rname, GOLDEN_PROMPT_ID, DEFAULT_PROMPT,
                    GOLDEN_GEN, 10.5, expected_sha=EXPECTED_SHA256, ctx=32768, vram=27.0)

    camp.receipt["expected_run_count"] = compute_expected_run_count(args, camp.regimes_requested)
    camp.sync_receipt_summaries()
    return camp


def run_self_tests() -> int:
    tests_run = 0
    failures: list[str] = []

    def check(cond: bool, name: str) -> None:
        nonlocal tests_run
        tests_run += 1
        if not cond:
            failures.append(name)
            print(f"SELF_TEST_FAIL {name}", flush=True)

    def expect_receipt_fail(mutate, name: str, base: Campaign | None = None, needle: str | None = None) -> None:
        camp = base if base is not None else _make_synth_campaign()
        receipt = copy.deepcopy(camp.receipt)
        mutate(receipt)
        ok, errs = evaluate_fail_closed(receipt)
        joined = "\n".join(errs)
        check(not ok and len(errs) > 0 and (needle is None or needle in joined), name)

    # A. Valid baselines pass.
    c1 = _make_synth_campaign()
    ok1, err1 = evaluate_fail_closed(c1.receipt)
    check(ok1, f"valid warm_os_cache baseline passes {err1[:2]}")
    c_quick = _make_synth_campaign(quick=True)
    okq, errq = evaluate_fail_closed(c_quick.receipt)
    check(okq, f"valid --quick [0,1] baseline passes {errq[:2]}")
    c_both = _make_synth_campaign(("warm_os_cache", "prewarm_ram"))
    okb, errb = evaluate_fail_closed(c_both.receipt)
    check(okb, f"valid dual-regime baseline passes {errb[:2]}")

    # B. Dual-regime timestamp & A/A persistence invariants.
    def tamper_aa_ts(r: dict[str, Any]) -> None:
        r["regimes"]["prewarm_ram"]["candidate_arms_started_utc"] = _synth_timestamp(1010)
        r["regimes"]["prewarm_ram"]["aa_calibration"]["computed_before_candidates_utc"] = _synth_timestamp(1011)
    expect_receipt_fail(tamper_aa_ts, "dual-regime aa_ts > per-regime candidate ts fails",
                        _make_synth_campaign(("warm_os_cache", "prewarm_ram")))
    expect_receipt_fail(
        lambda r: r["regimes"]["prewarm_ram"].pop("candidate_arms_started_utc"),
        "multi-regime missing per-regime candidate_arms_started_utc fails",
        _make_synth_campaign(("warm_os_cache", "prewarm_ram")),
    )
    expect_receipt_fail(
        lambda r: r["regimes"]["warm_os_cache"]["preregistered_thresholds"].__setitem__(
            "gross_regression_ratio_floor", 0.80
        ),
        "non-formula preregistered floor fails",
    )
    expect_receipt_fail(
        lambda r: r.__setitem__("preregistered_thresholds_written_before_candidates", False),
        "thresholds not persisted before candidates fails",
    )

    # C. OOD arm order, B70_PROF, section and parity.
    def bad_ood_order(r: dict[str, Any]) -> None:
        recs = [x for x in r["records"] if x.get("prompt_id") == "ood_math"]
        # Swap second arm1 run with trailing arm0 run: arm sequence becomes [0, 0, 1, 1].
        recs[1], recs[3] = recs[3], recs[1]
        idxs = [i for i, x in enumerate(r["records"]) if x.get("prompt_id") == "ood_math"]
        for i, rec in zip(idxs, recs):
            r["records"][i] = rec
    expect_receipt_fail(bad_ood_order, "OOD arm order != [0,1,1,0] fails")

    def bad_quick_ood_order(r: dict[str, Any]) -> None:
        recs = [x for x in r["records"] if x.get("prompt_id") == "ood_code"]
        idxs = [i for i, x in enumerate(r["records"]) if x.get("prompt_id") == "ood_code"]
        for i, rec in zip(idxs, list(reversed(recs))):
            rec["arm"] = 0 if rec["arm"] == 1 else 1
            r["records"][i] = rec
    expect_receipt_fail(bad_quick_ood_order, "quick OOD arm order not [0,1] fails",
                        _make_synth_campaign(quick=True))
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("prompt_id") == "ood_prose"][0]["env"].__setitem__("B70_PROF", "1"),
        "B70_PROF=1 in OOD env fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("prompt_id") == "ood_prose"][0].__setitem__("prof", True),
        "prof=True flag in OOD record fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("prompt_id") == "ood_prose"][0].__setitem__("section", "abba"),
        "OOD prompt outside ood_abba section fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("prompt_id") == "ood_math" and x.get("arm") == 1][0].__setitem__(
            "tokens_sha256", sha256_tokens([999, 888])
        ),
        "OOD arm0 != arm1 token SHA fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("section") == "abba" and x.get("arm") == 1][0].__setitem__(
            "tokens_sha256", sha256_tokens([123])
        ),
        "golden arm1 SHA != arm0 SHA fails",
    )
    def bad_golden_order(r: dict[str, Any]) -> None:
        ab = [x for x in r["records"] if x.get("section") == "abba"]
        idxs = [i for i, x in enumerate(r["records"]) if x.get("section") == "abba"]
        ab[1], ab[3] = ab[3], ab[1]               # order becomes [0, 0, 1, 1]
        for i, rec in zip(idxs, ab):
            r["records"][i] = rec
    expect_receipt_fail(bad_golden_order, "golden ABBA order != [0,1,1,0] fails")

    def bool_arm(r: dict[str, Any]) -> None:
        for rec in r["records"]:
            if rec.get("section") == "abba" and rec.get("arm") == 1:
                rec["arm"] = True
                break
    expect_receipt_fail(bool_arm, "bool True arm in ABBA rejected by strict int type check")

    # D. [10,9,9,8] provisional-miss ok recomputation + per-(regime, prompt_id) OOD matching arm0 mean.
    c_1098 = _make_synth_campaign(
        golden_tok_s=[10.0, 9.0, 9.0, 8.0],
        ood_tok_s={"ood_code": [10.0, 9.0, 9.0, 8.0], "ood_math": [40.0, 41.0, 41.0, 38.0]},
    )
    # Simulate live provisional early-arm1 ratio computed against the first (fast) arm0 run only.
    for rec in c_1098.records:
        if rec.get("section") in ("abba", "ood_abba") and rec.get("arm") == 1 and rec.get("override_lever") is None:
            if rec.get("candidate_ratio") is None or float(rec["candidate_ratio"]) < 1.0:
                rec["ratio_floor_ok"] = False
                rec["ok"] = False
    # Also explicitly mark early OOD/math arms to prove per-prompt baseline is used after sync.
    for rec in c_1098.records:
        if rec.get("prompt_id") == "ood_math" and rec.get("arm") == 1:
            rec["candidate_ratio"] = float(rec["decode"]["tok_s"]) / 40.0
            rec["ok"] = False
            rec["ratio_floor_ok"] = False
    c_1098.sync_receipt_summaries()
    ab1 = [r for r in c_1098.records if r.get("section") == "abba" and r.get("arm") == 1]
    check(all(abs(r["candidate_ratio"] - 1.0) < 1e-12 and r["ok"] is True and r["ratio_floor_ok"] is True for r in ab1),
          "[10,9,9,8] golden provisional ok recomputed to True with final arm0 mean")
    om1 = [r for r in c_1098.records if r.get("prompt_id") == "ood_math" and r.get("arm") == 1]
    check(all(r["ok"] is True and abs(r["candidate_ratio"] - 41.0 / 39.0) < 1e-12 for r in om1),
          "[10,9,9,8]-style OOD candidate_ratio uses matching prompt arm0 mean only")
    check(c_1098.receipt["gross_regression_failures"] == [], "recomputed ok clears gross_regression_failures")
    ok98, err98 = evaluate_fail_closed(c_1098.receipt)
    check(ok98, f"[10,9,9,8] recomputed receipt passes evaluate_fail_closed {err98[:2]}")

    # OOD ratio recomputed against a DIFFERENT prompt's arm0 mean must be rejected as fabricated.
    def cross_prompt_ratio(r: dict[str, Any]) -> None:
        for rec in r["records"]:
            if rec.get("prompt_id") == "ood_math" and rec.get("arm") == 1:
                rec["candidate_ratio"] = float(rec["decode"]["tok_s"]) / 20.0   # wrong prompt baseline (20 vs 10)
    expect_receipt_fail(cross_prompt_ratio, "OOD candidate_ratio computed against wrong prompt arm0 fails")

    # E. Fabricated / tampered candidate ratios (within and outside 1e-6 tolerance).
    def fabricate_high(r: dict[str, Any]) -> None:
        rec = [x for x in r["records"] if x.get("section") == "abba" and x.get("arm") == 1][0]
        rec["candidate_ratio"] = 1.9
    expect_receipt_fail(fabricate_high, "fabricated high candidate_ratio fails")

    def fabricate_cover_regression(r: dict[str, Any]) -> None:
        rec = [x for x in r["records"] if x.get("section") == "abba" and x.get("arm") == 1][0]
        rec["decode"]["tok_s"] = 1.0   # real ratio = 0.1 << floor
        rec["candidate_ratio"] = 1.1   # fabricated stored value above floor
    expect_receipt_fail(fabricate_cover_regression, "stored ratio cannot mask regressed decode tok_s")

    def small_mismatch(r: dict[str, Any]) -> None:
        rec = [x for x in r["records"] if x.get("section") == "abba" and x.get("arm") == 1][0]
        rec["candidate_ratio"] = float(rec["candidate_ratio"]) + 5e-6
    expect_receipt_fail(small_mismatch, "abs(stored-recomputed) > 1e-6 fails")

    def tiny_mismatch_within_tol(r: dict[str, Any]) -> None:
        rec = [x for x in r["records"] if x.get("section") == "abba" and x.get("arm") == 1][0]
        rec["candidate_ratio"] = float(rec["candidate_ratio"]) + 5e-7
    c_tiny = _make_synth_campaign()
    rt = copy.deepcopy(c_tiny.receipt)
    tiny_mismatch_within_tol(rt)
    okt, _ = evaluate_fail_closed(rt)
    check(okt, "abs(stored-recomputed) <= 1e-6 tolerance accepted")

    # F. Warmup gates.
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("section") == "warmup"][0].__setitem__("ok", False),
        "warmup ok=False fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("section") == "warmup"][0].__setitem__("returncode", 1),
        "warmup returncode != 0 fails even with ok=True",
    )
    def drop_warmup(r: dict[str, Any]) -> None:
        r["records"] = [x for x in r["records"] if x.get("section") != "warmup"]
        r["expected_run_count"] = len(r["records"])
    expect_receipt_fail(drop_warmup, "missing warmup fails")

    # G. Strict integer (non-bool) faults on every record and top-level.
    for field, bad_val, label in (
        ("TOTAL_NEW_GPU_FAULTS", False, "top-level bool False TOTAL_NEW_GPU_FAULTS"),
        ("TOTAL_NEW_GPU_FAULTS", True, "top-level bool True TOTAL_NEW_GPU_FAULTS"),
        ("TOTAL_NEW_GPU_FAULTS", 1, "top-level nonzero TOTAL_NEW_GPU_FAULTS"),
    ):
        expect_receipt_fail(lambda r, f=field, v=bad_val: r.__setitem__(f, v), f"{label} fails")
    for field, bad_val, label in (
        ("TOTAL_NEW_GPU_FAULTS", False, "record bool TOTAL_NEW_GPU_FAULTS"),
        ("journal_new_faults_this_run", False, "record bool journal_new_faults_this_run"),
        ("journal_new_faults_this_run", 1, "record nonzero journal_new_faults_this_run"),
    ):
        expect_receipt_fail(
            lambda r, f=field, v=bad_val: r["records"][3].__setitem__(f, v), f"{label} fails"
        )

    # H. Permanent journal outage even when final snapshot recovers clean.
    camp_j = _make_synth_campaign()
    camp_j._fail_journal("simulated mid-run journal outage")
    orig_read_journal = read_kernel_journal
    try:
        globals()["read_kernel_journal"] = lambda: (["kernel boot clean line"], None)
        snap_ok = camp_j.take_final_journal_snapshot()
    finally:
        globals()["read_kernel_journal"] = orig_read_journal
    camp_j.sync_receipt_summaries()
    check(not snap_ok and camp_j.journal_failed is True and camp_j.receipt["journal_failed"] is True
          and camp_j.receipt["journal_qualification_ok"] is False
          and camp_j.receipt["TOTAL_NEW_GPU_FAULTS"] is None,
          "permanent journal_failed stays True after clean final snapshot")
    ok_j, _ = evaluate_fail_closed(camp_j.receipt)
    check(not ok_j, "receipt with permanent journal outage fails evaluate_fail_closed")
    expect_receipt_fail(lambda r: r.__setitem__("journal_available", False), "journal_available=False fails")
    expect_receipt_fail(lambda r: r.__setitem__("journal_failed", None), "journal_failed None fails")

    # I. skip_ood honoring.
    c_skip = _make_synth_campaign(skip_ood=True, skip_rollback=True, skip_prof=True)
    ok_s, err_s = evaluate_fail_closed(c_skip.receipt)
    check(ok_s, f"valid --skip-ood campaign passes {err_s[:2]}")
    expect_receipt_fail(
        lambda r: r["skip_flags"].__setitem__("skip_ood", False),
        "skip_flags['skip_ood'] flipped to False fails when OOD runs absent",
        _make_synth_campaign(skip_ood=True),
    )

    # J. Matching OOD floor checks.
    c_bad_ood = _make_synth_campaign(ood_tok_s={"ood_prose": [10.0, 9.0, 9.0, 10.0]})
    # arm0 mean = 10.0, arm1 mean = 9.0 -> ratio 0.9 < floor 0.9512.
    ok_bo, _ = evaluate_fail_closed(c_bad_ood.receipt)
    check(not ok_bo and len(c_bad_ood.receipt["gross_regression_failures"]) > 0,
          "matching OOD mean below gross_regression_ratio_floor fails")

    # Positive matching isolation: ood_prose ratio 0.98 passes vs its own arm0=10, even though arm1=9.8 vs
    # another prompt's arm0=11.0 would be 0.89 < floor.
    c_iso = _make_synth_campaign(
        ood_tok_s={"ood_code": [11.0, 11.0, 12.0, 12.0], "ood_prose": [10.0, 9.8, 9.8, 10.0]}
    )
    ok_iso, err_iso = evaluate_fail_closed(c_iso.receipt)
    check(ok_iso, f"OOD ratio evaluated vs matching prompt arm0 baseline (not global/other) {err_iso[:2]}")

    # K. Draft / rollback env and cmd construction + banner expectations.
    base_dirty = {"B70_NEMOCHONK_MTP": "1", "B70_NEMOCHONK_XETILE16": "0", "B70_NEMOCHONK_PREFETCH": "0",
                  "B70_NEMOCHONK_DIRECT_DMA": "0", "B70_PROF": "1",
                  "B70_NEMOCHONK_Q8_FAST": "1", "B70_NEMOCHONK_MTP_SHADOW_HEAD": "1", "B70_NEMOCHONK_GDP_FUSE": "1"}
    e0_warm = arm_env(base_dirty, 0, card=0, regime="warm_os_cache")
    e1_warm = arm_env(base_dirty, 1, card=0, regime="warm_os_cache")
    e1_ram = arm_env(base_dirty, 1, card=2, regime="prewarm_ram")
    e_rb = arm_env(base_dirty, 1, override_lever=MTP_ROLLBACK_LEVER, card=0, regime="warm_os_cache")
    check(MTP_ENV_KEY not in e0_warm and all(k not in e0_warm for k in NC2_KEYS)
          and all(e0_warm.get(k) is None for k in NC5_ENV_KEYS)
          and all(e0_warm.get(k) == "0" for k in NC7_ENV_KEYS)
          and e0_warm[RAM_INTERLEAVE_ENV_KEY] == "0" and e0_warm[DOWN_RETILE_ENV_KEY] == "0"
          and e0_warm["B70_PROF"] == "0" and e0_warm["B70_NEMOCHONK_PREWARM"] == "0",
          "arm0 env (NC6 baseline) leaves NC5 unset (defaults on), forces NC7 =0 and RAM_INTERLEAVE/DOWN_RETILE=0")
    check(MTP_ENV_KEY not in e1_warm and all(k not in e1_warm for k in (*NC2_KEYS, *NC5_ENV_KEYS, *NC7_ENV_KEYS))
          and e1_warm[RAM_INTERLEAVE_ENV_KEY] == "0" and e1_warm[DOWN_RETILE_ENV_KEY] == "0",
          "arm1 default env leaves B70_NEMOCHONK_MTP, NC5, NC7 and NC2 keys unset (NC5/NC7 defaults on) and pins RI/DR=0")
    check(e1_ram["ONEAPI_DEVICE_SELECTOR"] == "level_zero:2" and e1_ram["B70_NEMOCHONK_PREWARM"] == "ram",
          "arm1 prewarm_ram env sets prewarm=ram and card selector")
    check(e_rb[MTP_ENV_KEY] == "0" and e_rb["B70_NEMOCHONK_PREWARM"] == "0",
          "MTP rollback env forces B70_NEMOCHONK_MTP=0 even over base MTP=1")

    for k in (1, 2, 3):
        cmd0 = build_engine_cmd("/b", "/m.gguf", "/d.gguf", k, arm=0, prompt_text="hi", gen=32, ctx=4096)
        cmd1 = build_engine_cmd("/b", "/m.gguf", "/d.gguf", k, arm=1, prompt_text="hi", gen=32, ctx=4096)
        cmd_rb = build_engine_cmd("/b", "/m.gguf", "/d.gguf", k, arm=1, prompt_text="hi", gen=32, ctx=4096,
                                  override_lever=MTP_ROLLBACK_LEVER)
        check(cmd0[-4:] == ["--draft", "/d.gguf", "--spec", str(k)],
              f"arm0 NC4 MTP baseline cmd also carries --draft PATH --spec K (K={k})")
        check(cmd1[-4:] == ["--draft", "/d.gguf", "--spec", str(k)]
              and cmd_rb[-4:] == ["--draft", "/d.gguf", "--spec", str(k)],
              f"arm1 and MTP rollback cmd carry --draft PATH --spec K (K={k})")

    exp0_w = expected_nc2_settings(0, None, "warm_os_cache")
    exp1_w = expected_nc2_settings(1, None, "warm_os_cache")
    exp1_r = expected_nc2_settings(1, None, "prewarm_ram")
    check(exp0_w["q8_fast"] == exp1_w["q8_fast"] == 1 and exp0_w["shadow"] == exp1_w["shadow"] == 2
          and exp0_w["gdp_fuse"] == exp1_w["gdp_fuse"] == 1
          and (exp0_w["q8_v2"], exp0_w["gdp_v2"], exp0_w["hc_v2"]) == (0, 0, 0)
          and (exp1_w["q8_v2"], exp1_w["gdp_v2"], exp1_w["hc_v2"]) == (1, 1, 1)
          and exp0_w["ram_interleave"] == exp1_w["ram_interleave"] == 0
          and exp0_w["down_retile"] == exp1_w["down_retile"] == 0
          and exp0_w["xetile16"] == exp1_w["xetile16"] == 1 and exp0_w["prefetch"] == exp1_w["prefetch"] == 1
          and exp0_w["direct_dma"] == exp1_w["direct_dma"] == 0 and exp1_r["direct_dma"] == 1,
          "expected_nc2_settings separates arm0 NC6 baseline (NC7=0/0/0) and arm1 NC7 defaults (1/1/1) on shared NC5/NC6 base")
    bad_banner = {
        "xetile16": 0, "prefetch": 1, "direct_dma": 0, "cache_slots": 32, "prewarm": "0",
        "q8_fast": 0, "shadow": 0, "gdp_fuse": 0, "q8_fast_values": [0], "shadow_values": [0], "gdp_fuse_values": [0],
    }
    bok, _ = verify_nc2_banner(bad_banner, exp0_w)
    check(not bok, "arm0 banner with xetile16=0 rejected by verify_nc2_banner")

    # Rollback record presence and integrity in receipt.
    c_rb = _make_synth_campaign()
    rb_recs = [r for r in c_rb.receipt["records"] if r.get("override_lever") == MTP_ROLLBACK_LEVER]
    check(len(rb_recs) == 1 and rb_recs[0]["fallback"] is True and rb_recs[0]["sha256_match"] is True,
          "synthetic MTP=0 rollback record reports fallback and golden SHA match")
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("override_lever") == MTP_ROLLBACK_LEVER][0]["env"].__setitem__(
            MTP_ENV_KEY, "1"
        ),
        "rollback record with B70_NEMOCHONK_MTP != 0 in env fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("override_lever") == MTP_ROLLBACK_LEVER][0].__setitem__(
            "cmd", ["/b", "--model", "/m"]
        ),
        "rollback record missing --draft on CLI fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("override_lever") == MTP_ROLLBACK_LEVER][0].__setitem__(
            "fallback", False
        ),
        "rollback record with fallback=False fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("override_lever") == MTP_ROLLBACK_LEVER][0].__setitem__(
            "sha256_match", False
        ),
        "rollback record failing golden SHA fails",
    )
    def drop_mtp_rb(r: dict[str, Any]) -> None:
        r["records"] = [x for x in r["records"] if x.get("override_lever") != MTP_ROLLBACK_LEVER]
        r["expected_run_count"] = len(r["records"])
    expect_receipt_fail(drop_mtp_rb, "missing MTP=0 rollback run fails (when rollback not skipped)")

    # L. Regime separation, run completeness, ctx=32768 VRAM/SHA gates.
    expect_receipt_fail(
        lambda r: r["records"][0]["env"].__setitem__("B70_NEMOCHONK_PREWARM", "ram"),
        "prewarm=ram env inside warm_os_cache regime fails",
    )
    expect_receipt_fail(
        lambda r: r.__setitem__("expected_run_count", r["expected_run_count"] + 1),
        "expected_run_count mismatch fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("section") == "ctx32768_smoke"][0].__setitem__("vram_gib", 30.2),
        "ctx32768 VRAM > 30.1 GiB fails",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("section") == "ctx32768_smoke"][0].__setitem__("arm", 0),
        "ctx32768 smoke not on arm1 fails",
    )

    # M. Live-path gates that do not spawn GPU processes.
    orig_mem = read_mem_available_gib
    try:
        globals()["read_mem_available_gib"] = lambda *a, **kw: 59.99
        cm1 = _make_synth_campaign(("prewarm_ram",))
        r_low = cm1.check_mem_for_regime("prewarm_ram", "self-test")
        ab_low = cm1.aborted_reason
        r_warm_low = cm1.check_mem_for_regime("warm_os_cache", "self-test")
        globals()["read_mem_available_gib"] = lambda *a, **kw: 60.0
        cm2 = _make_synth_campaign(("prewarm_ram",))
        r_exact = cm2.check_mem_for_regime("prewarm_ram", "self-test")
    finally:
        globals()["read_mem_available_gib"] = orig_mem
    check(not r_low and ab_low is not None and r_warm_low and r_exact,
          "MemAvailable < 60 GiB fails closed for prewarm_ram only; >= 60.0 passes")

    # Pre-candidate A/A guard in run_one refuses before journal/subprocess.
    args_nc = argparse.Namespace(
        regime="warm_os_cache", quick=False, aa_pairs=2, skip_ood=False, skip_rollback=False,
        skip_long_ctx=False, skip_prof=False, card=0, spec=3, draft=DEFAULT_DRAFT,
        model=DEFAULT_MODEL, bin="/synthetic/b70_engine", out="/tmp/nc5_precand_guard.json",
        vram_cap_gib=30.1, shadow_mode=2,
    )
    camp_pre = Campaign(args_nc, {"PATH": "/usr/bin"}, "synthetic", skip_journal_read=True)
    r_pre = camp_pre.run_one(
        "pre_cand_guard", "abba", arm=1, regime="warm_os_cache", prompt_id=GOLDEN_PROMPT_ID,
        prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN, expected_sha=EXPECTED_SHA256, ctx=4096,
        prof=False, timeout_s=1.0,
    )
    check(r_pre is None and camp_pre.aborted_reason is not None
          and "A/A calibration" in camp_pre.aborted_reason and camp_pre.records == [],
          "run_one refuses candidate arm before A/A calibration without launching a process")

    # Warmup abort helper in main loop.
    camp_w = _make_synth_campaign()
    w_bad = next(r for r in camp_w.records if r.get("section") == "warmup")
    w_bad["ok"] = False
    camp_w.aborted_reason = None
    check(not _warmup_ok_or_abort(camp_w, w_bad, "warm_os_cache") and camp_w.aborted_reason is not None,
          "warmup ok=False aborts regime before A/A and candidates")

    # Persist and re-read A/A thresholds from real disk in a temp dir.
    with tempfile.TemporaryDirectory(prefix="nc4_selftest_") as td:
        c_p = _make_synth_campaign()
        c_p.out_path = Path(td) / "receipt.json"
        ok_p = c_p.persist_and_verify_thresholds("warm_os_cache")
        on_disk = json.loads(c_p.out_path.read_text(encoding="utf-8")) if c_p.out_path.exists() else {}
        rb_disk = on_disk.get("regimes", {}).get("warm_os_cache", {})
        check(ok_p and isinstance(rb_disk.get("aa_calibration"), dict)
              and _valid_floor(rb_disk.get("preregistered_thresholds", {}).get("gross_regression_ratio_floor")),
              "persist_and_verify_thresholds writes and re-reads A/A thresholds before candidates")
        c_missing = _make_synth_campaign()
        c_missing.out_path = Path(td) / "missing.json"
        c_missing.regime_thresholds.clear()
        ok_m = c_missing.persist_and_verify_thresholds("warm_os_cache")
        check(not ok_m and c_missing.aborted_reason is not None,
              "persist_and_verify_thresholds fails closed when thresholds absent")

    # MTP telemetry parser graceful across formats.
    mtp_p = parse_mtp_telemetry(
        "[mtp] verify accepted=28 drafted=40 acceptance: 70.0%\nMTP avg accepted tok/step: 2.71\n",
        "[nemochonk] mtp draft blocks=10, tok/step=2.40\n",
    )
    mtp_empty = parse_mtp_telemetry("DECODE 32 tok in 500 ms (64 tok/s)", "no telemetry at all")
    check(mtp_p["line_count"] >= 2 and mtp_p["avg_accepted_tok_per_step"] is not None
          and mtp_p["acceptance_ratio"] is not None and mtp_empty["avg_accepted_tok_per_step"] is None,
          "parse_mtp_telemetry extracts metrics gracefully and tolerates missing fields")

    # N. Astra P1-3/P1-4/P1-5/P2-1 false-pass reproductions (all must FAIL CLOSED on specific gates).
    def pick_rec(r: dict[str, Any], **kw: Any) -> dict[str, Any]:
        for rec in r["records"]:
            if all(rec.get(k) == v for k, v in kw.items()):
                return rec
        raise AssertionError(f"record not found {kw}")

    # N1. Missing MTP telemetry on active arm=1 (whole struct empty, or just missing DECODE integer counters).
    def mut_missing_mtp_all(r: dict[str, Any]) -> None:
        pick_rec(r, section="abba", arm=1)["mtp_telemetry"] = parse_mtp_telemetry("", "")
    expect_receipt_fail(mut_missing_mtp_all, "Astra-1: active arm1 missing all MTP telemetry fails",
                        needle="MTP agreement failed")

    def mut_missing_mtp_counters(r: dict[str, Any]) -> None:
        mt = pick_rec(r, section="abba", arm=1)["mtp_telemetry"]
        mt["steps"] = None
        mt["accepted"] = None
        mt["drafted"] = None
    expect_receipt_fail(mut_missing_mtp_counters, "Astra-1b: active arm1 missing DECODE counters fails",
                        needle="missing integer counters")

    # N2. Active arm=1 stripped of --draft/--spec (with mtp=0, or with cmd stripped only).
    def _strip_draft_spec_cmd(cmd: list[str]) -> list[str]:
        out: list[str] = []
        skip_next = False
        for x in cmd:
            if skip_next:
                skip_next = False
                continue
            if x in ("--draft", "--spec"):
                skip_next = True
                continue
            out.append(x)
        return out

    def mut_arm1_stripped_mtp0(r: dict[str, Any]) -> None:
        rec = pick_rec(r, section="abba", arm=1)
        rec["cmd"] = _strip_draft_spec_cmd(rec["cmd"])
        rec["draft_cli"] = False
        rec["env"][MTP_ENV_KEY] = "0"
        rec["mtp_telemetry"] = parse_mtp_telemetry(
            f"DECODE  {rec['gen']} tok in 3200.0 ms (10.0 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]",
            "[nemochonk] card 0: 26.0 GiB on the card mtp=0\n",
        )
    expect_receipt_fail(mut_arm1_stripped_mtp0, "Astra-2: arm1 stripped of --draft/--spec and mtp=0 fails",
                        needle="active arm1 missing --draft")

    def mut_arm1_stripped_cmd_only(r: dict[str, Any]) -> None:
        rec = pick_rec(r, section="ood_abba", arm=1)
        rec["cmd"] = _strip_draft_spec_cmd(rec["cmd"])
        rec["draft_cli"] = False
    expect_receipt_fail(mut_arm1_stripped_cmd_only, "Astra-2b: arm1 stripped --draft/--spec only (telemetry on) fails",
                        needle="active arm1 missing --draft")

    # N3. Rollback with positive drafting telemetry (banner forced mtp=0 so only drafting counters betray it).
    def mut_rb_positive_drafting(r: dict[str, Any]) -> None:
        rb = pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)
        act = pick_rec(r, section="abba", arm=1)
        rb["mtp_telemetry"] = copy.deepcopy(act["mtp_telemetry"])
        rb["mtp_telemetry"]["banner_mtp"] = 0
        rb["mtp_telemetry"]["banner_mtp_values"] = [0]
    expect_receipt_fail(mut_rb_positive_drafting, "Astra-3: rollback with positive drafting telemetry fails",
                        needle="rollback has positive drafting telemetry")

    # Also rollback whose banner falsely claims mtp=K must fail.
    expect_receipt_fail(
        lambda r: pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)["mtp_telemetry"].__setitem__("banner_mtp", 3),
        "rollback banner mtp=3 (while banner_mtp_values still [0]) fails",
        needle="rollback banner mtp",
    )

    # N4. VRAM cap enforced on ctx=4096 (and non-finite VRAM rejected) regardless of vram_within_cap flag.
    def mut_vram_4096_over(r: dict[str, Any]) -> None:
        rec = pick_rec(r, section="abba", arm=1)
        rec["vram_gib"] = 31.2
        rec["vram_within_cap"] = True
        rec["ok"] = True
    expect_receipt_fail(mut_vram_4096_over, "Astra-4: 31.2 GiB VRAM at ctx=4096 fails despite flag True",
                        needle="exceeds cap")
    expect_receipt_fail(
        lambda r: pick_rec(r, section="warmup").__setitem__("vram_gib", float("nan")),
        "non-finite NaN VRAM on warmup fails",
        needle="exceeds cap",
    )

    # N5. ctx32768_smoke configured for ctx=4096, or argv/loaded ctx cross-check mismatch.
    def _set_argv_ctx(rec: dict[str, Any], val: str) -> None:
        c = list(rec["cmd"])
        for i, x in enumerate(c):
            if x == "--ctx" and i + 1 < len(c):
                c[i + 1] = val
        rec["cmd"] = c

    def mut_smoke_ctx4096_all(r: dict[str, Any]) -> None:
        s = pick_rec(r, section="ctx32768_smoke")
        s["ctx"] = 4096
        _set_argv_ctx(s, "4096")
        s["loaded_ctx"] = 4096
        s["loaded_ctx_values"] = [4096]
    expect_receipt_fail(mut_smoke_ctx4096_all, "Astra-5: ctx32768_smoke configured for ctx=4096 fails",
                        needle="expected ctx 32768")

    def mut_smoke_argv_only_4096(r: dict[str, Any]) -> None:
        s = pick_rec(r, section="ctx32768_smoke")
        _set_argv_ctx(s, "4096")
    expect_receipt_fail(mut_smoke_argv_only_4096, "ctx32768_smoke argv --ctx=4096 (ctx field 32768) fails",
                        needle="argv --ctx")

    def mut_smoke_loaded_only_4096(r: dict[str, Any]) -> None:
        s = pick_rec(r, section="ctx32768_smoke")
        s["loaded_ctx"] = 4096
        s["loaded_ctx_values"] = [4096, 32768]
    expect_receipt_fail(mut_smoke_loaded_only_4096, "ctx32768_smoke engine loaded ctx=4096 fails",
                        needle="engine loaded ctx")

    # N6. Reclassified A/A records / tampered sigma_aa_log (even with formula-consistent floor & mirrors).
    def mut_reclassify_aa(r: dict[str, Any]) -> None:
        for rec in r["records"]:
            if rec.get("section") == "aa_calibration":
                rec["section"] = "abba"
    expect_receipt_fail(mut_reclassify_aa, "Astra-6: A/A records reclassified to abba fails",
                        needle="aa_calibration records")

    def mut_aa_tok_s_without_meta(r: dict[str, Any]) -> None:
        pick_rec(r, section="aa_calibration")["decode"]["tok_s"] = 9.5
    expect_receipt_fail(mut_aa_tok_s_without_meta, "A/A record decode tok_s altered without calibration update fails",
                        needle="do not match reconstruction")

    def mut_aa_sigma_both_with_formula_floor(r: dict[str, Any]) -> None:
        rblock = r["regimes"]["warm_os_cache"]
        aa, th = rblock["aa_calibration"], rblock["preregistered_thresholds"]
        aa["sigma_aa_log"] = 0.2
        th["sigma_aa_log"] = 0.2
        th["gross_regression_ratio_floor"] = math.exp(-max(0.05, 4.0 * 0.2))
        r["aa_calibration"]["sigma_aa_log"] = 0.2
        r["preregistered_thresholds"]["sigma_aa_log"] = 0.2
        r["preregistered_thresholds"]["gross_regression_ratio_floor"] = math.exp(-max(0.05, 4.0 * 0.2))
    expect_receipt_fail(mut_aa_sigma_both_with_formula_floor,
                        "Astra-6b: tampered sigma_aa_log in aa+th+mirrors with matching floor fails",
                        needle="do not match reconstruction")

    # N7. 0.001 tok/s hidden behind override_lever on timed abba and ood_abba.
    def mut_abba_override_slow(r: dict[str, Any], section: str) -> None:
        rec = pick_rec(r, section=section, arm=1)
        rec["override_lever"] = "B70_NEMOCHONK_XETILE16"
        rec["decode"]["tok_s"] = 0.001
        rec["candidate_ratio"] = 1.0
        rec["ratio_floor_ok"] = True
        rec["ok"] = True
    expect_receipt_fail(lambda r: mut_abba_override_slow(r, "abba"),
                        "Astra-7: 0.001 tok/s behind override_lever on abba fails",
                        needle="prohibited on timed abba")
    expect_receipt_fail(lambda r: mut_abba_override_slow(r, "ood_abba"),
                        "Astra-7b: 0.001 tok/s behind override_lever on ood_abba fails",
                        needle="prohibited on timed ood_abba")

    # Exact stage order: warmup must come before A/A; smoke must follow rollback.
    def mut_warmup_after_aa(r: dict[str, Any]) -> None:
        recs = r["records"]
        w = next(x for x in recs if x.get("section") == "warmup")
        recs.remove(w)
        first_aa_idx = next(i for i, x in enumerate(recs) if x.get("section") == "aa_calibration")
        recs.insert(first_aa_idx + 4, w)   # right after the 4 A/A records -> A/A before warmup
    expect_receipt_fail(mut_warmup_after_aa, "stage order warmup AFTER A/A fails",
                        needle="exact stage section order mismatch")

    def mut_duplicate_smoke_misplaced(r: dict[str, Any]) -> None:
        s = copy.deepcopy(pick_rec(r, section="ctx32768_smoke"))
        r["records"].insert(0, s)
    expect_receipt_fail(mut_duplicate_smoke_misplaced, "extra smoke at front fails stage manifest & run count",
                        needle="exact stage section order mismatch")

    # Active MTP counter invariants: impossible drafted/accepted and token identity mismatch.
    def mut_bad_active_bounds(r: dict[str, Any]) -> None:
        mt = pick_rec(r, section="abba", arm=1)["mtp_telemetry"]
        mt["drafted"] = 3 * mt["steps"] + 1   # drafted > K * steps
        mt["acceptance_ratio"] = mt["accepted"] / mt["drafted"]
    expect_receipt_fail(mut_bad_active_bounds, "active drafted > K*steps fails",
                        needle="active counters out of range")

    def mut_bad_active_token_id(r: dict[str, Any]) -> None:
        mt = pick_rec(r, section="abba", arm=1)["mtp_telemetry"]
        mt["accepted"] = mt["accepted"] - 1   # accepted + steps != tokens_count - 1
        mt["avg_accepted_drafts_per_step"] = mt["accepted"] / mt["steps"]
        mt["emitted_tok_per_step"] = (mt["accepted"] + mt["steps"]) / mt["steps"]
    expect_receipt_fail(mut_bad_active_token_id, "active accepted+steps != generated_tokens-1 fails",
                        needle="generated_tokens-1")

    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=0)["mtp_telemetry"].__setitem__("banner_mtp", 2),
        "active arm0 (NC4 MTP baseline) banner mtp != requested K fails",
        needle="arm0 banner mtp",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1)["mtp_telemetry"].__setitem__("hnorm_post", 2),
        "active arm1 banner hnorm_post=2 fails",
        needle="hnorm_post",
    )

    # Exact parser tests requested by Astra P2-1 (items 8 and 9).
    dec_sample = (
        "DECODE  32 tok in 14453.00 ms (2.14 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, "
        "steps=14, tok/step=2.21, accept=17/39 (43.6%), mode=lossless]\n"
    )
    tp_full = parse_mtp_telemetry(
        dec_sample,
        "[nemochonk] mtp=3 spec=nemochonk-mtp(k=3) hnorm_post=1 draft=/d.gguf\n"
        "[nemochonk] card 0: 28.90 GiB on the card, kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=1200 mtp=3 hnorm_post=1\n",
    )
    tp_no_card = parse_mtp_telemetry(dec_sample, "[nemochonk] mtp=3 spec=nemochonk-mtp(k=3) hnorm_post=1 draft=/d.gguf\n")
    tp_bare = parse_mtp_telemetry("steps=14, tok/step=2.21, accept=17/39 (43.6%)", "")
    check(
        tp_full["steps"] == 14 and tp_full["accepted"] == 17 and tp_full["drafted"] == 39
        and abs(tp_full["avg_accepted_drafts_per_step"] - 17.0 / 14.0) < 1e-12
        and abs(tp_full["emitted_tok_per_step"] - (17.0 + 14.0) / 14.0) < 1e-12
        and abs(tp_full["acceptance_ratio"] - 17.0 / 39.0) < 1e-12
        and abs(tp_full["avg_accepted_drafts_per_step"] - 1.2142857142857142) < 1e-12
        and abs(tp_full["emitted_tok_per_step"] - 2.2142857142857144) < 1e-12
        and abs(tp_full["acceptance_ratio"] - 0.4358974358974359) < 1e-12
        and tp_bare["steps"] is None and tp_bare["accepted"] is None and tp_bare["drafted"] is None
        and tp_full["banner_mtp"] == 3 and tp_full["hnorm_post"] == 1 and tp_full["decode_mtp"] == 3
        and tp_no_card["banner_mtp"] is None and tp_no_card["hnorm_post"] is None,
        "parser #8: steps=14 accept=17/39 -> avg_drafts=1.2143 emitted=2.2143 ratio=0.4359",
    )
    po = parse_engine_output(
        dec_sample,
        "[nemochonk] mtp=3 hnorm_post=0 draft=/d\n"
        "[nemochonk] card 0: 28.90 GiB on the card, kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=1200 mtp=3 hnorm_post=0\n",
        expected_sha=None,
    )
    check(po["mtp_telemetry"]["avg_accepted_drafts_per_step"] == 17.0 / 14.0 and po["hnorm_post"] == 0,
          "parse_engine_output carries exact MTP drafts/step and hnorm_post into record")

    p19_bare = parse_mtp_telemetry("accepted=19 (52.78%)", "")
    p19_req = parse_mtp_telemetry(
        "", "[nemochonk] mtp=3 request: steps=36 drafted=57 accepted=19 (52.78%) tok/step=2.030\n"
    )
    check(p19_bare["acceptance_ratio"] is not None and abs(p19_bare["acceptance_ratio"] - 0.5278) < 1e-12
          and p19_req["acceptance_ratio"] is not None and abs(p19_req["acceptance_ratio"] - 0.5278) < 1e-12
          and p19_req["steps"] is None,
          "parser #9: accepted=19 (52.78%) -> acceptance_ratio=0.5278 without fake DECODE steps")

    # Timed mtp_arm1_avgs excludes warmup/prof/rollback/smoke (mutate non-timed arm1 avgs, sync, check unchanged).
    c_agg = _make_synth_campaign()
    m_before = c_agg.receipt["regimes"]["warm_os_cache"]["mtp_avg_accepted_drafts_per_step_mean"]
    timed_expected = statistics.mean([
        r["mtp_telemetry"]["avg_accepted_drafts_per_step"] for r in c_agg.records
        if r.get("section") in ("abba", "ood_abba") and r.get("arm") == 1 and r.get("override_lever") is None
    ])
    for r in c_agg.records:
        if r.get("section") not in ("abba", "ood_abba") and isinstance(r.get("mtp_telemetry"), dict):
            if r["mtp_telemetry"].get("avg_accepted_drafts_per_step") is not None:
                r["mtp_telemetry"]["avg_accepted_drafts_per_step"] = 99.0
    c_agg.sync_receipt_summaries()
    m_after = c_agg.receipt["regimes"]["warm_os_cache"]["mtp_avg_accepted_drafts_per_step_mean"]
    check(abs(timed_expected - m_before) < 1e-12 and abs(m_after - timed_expected) < 1e-12,
          "mtp_arm1_avgs aggregates ONLY abba/ood_abba arm1 (excludes warmup/prof/rollback/smoke)")

    # Live run_one guard refuses override_lever on timed abba/ood_abba before spawning any process.
    camp_ov = _make_synth_campaign()
    r_ov = camp_ov.run_one(
        "override_on_abba_guard", "abba", arm=1, regime="warm_os_cache", prompt_id=GOLDEN_PROMPT_ID,
        prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN, expected_sha=EXPECTED_SHA256, ctx=4096,
        prof=False, override_lever="B70_NEMOCHONK_XETILE16", timeout_s=1.0,
    )
    check(r_ov is None and camp_ov.aborted_reason is not None and "prohibited" in camp_ov.aborted_reason,
          "run_one refuses override_lever on timed abba without launching a process")

    # O. Final Astra P1.3 / P1.4 / P1.5 bypass reproductions + operational polish.
    import contextlib
    import io

    # O1. P1.3: DECODE line depth mtp=1 vs banner depth mtp=3 (K=1-consistent counters so depth is isolated).
    def mut_decode_mtp1_banner_mtp3(r: dict[str, Any]) -> None:
        rec = pick_rec(r, section="abba", arm=1)
        dec_k1 = (
            "DECODE  32 tok in 14400.00 ms (2.22 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=1, "
            "steps=16, tok/step=1.94, accept=15/16 (93.8%), mode=lossless]\nTOKENS 1,2,3\n"
        )
        mt = parse_mtp_telemetry(dec_k1, "[nemochonk] mtp=3 spec=nemochonk-mtp(k=3) hnorm_post=1 draft=/d.gguf\n")
        assert mt["decode_mtp"] == 1 and mt["steps"] == 16 and mt["accepted"] == 15 and mt["drafted"] == 16
        rec["mtp_telemetry"] = mt
    expect_receipt_fail(mut_decode_mtp1_banner_mtp3, "P1.3: DECODE mtp=1 vs banner mtp=3 depth mismatch fails",
                        needle="DECODE mtp")

    # O2. P1.3: DECODE mtp=0 with steps/accept/tok-step counters only in generated TEXT or non-DECODE lines.
    mtp0_stdout = (
        "[b70_engine] Loaded NemoChonk on card(s) 0 | ctx=4096 slots=1 kv=f16 mtp=3 | VRAM=26.50 GiB | 4.00s\n"
        "DECODE  32 tok in 3200.00 ms (10.00 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]\n"
        "TOKENS 1,2,3\n"
        "TEXT 32\n"
        "generated text steps=14, tok/step=2.21, accept=17/39 (43.6%) mtp=3\n"
        "INFO steps=14 accept=17/39 tok/step=2.21 mtp=3\n"
    )
    mt_mtp0 = parse_mtp_telemetry(mtp0_stdout, "[nemochonk] mtp=3 hnorm_post=1 draft=/d\n")
    check(
        mt_mtp0["decode_mtp"] == 0 and mt_mtp0["steps"] is None
        and mt_mtp0["accepted"] is None and mt_mtp0["drafted"] is None,
        "P1.3 parser: counters in TEXT/non-DECODE lines ignored; DECODE mtp=0 bound to DECODE line",
    )
    def mut_decode_mtp0_text_counters(r: dict[str, Any]) -> None:
        pick_rec(r, section="abba", arm=1)["mtp_telemetry"] = copy.deepcopy(mt_mtp0)
    expect_receipt_fail(mut_decode_mtp0_text_counters,
                        "P1.3: DECODE mtp=0 with counters only in TEXT fails on active arm1",
                        needle="MTP agreement failed")

    # O3. P1.3: inherited B70_NEMOCHONK_MTP_HNORM_POST stripping, recording and hnorm_post mode enforcement.
    hnorm_dirty = {"B70_NEMOCHONK_MTP_HNORM_POST": "0", "B70_NEMOCHONK_STAGE_MB": "256"}
    env_h_clean = arm_env(hnorm_dirty, 1, regime="warm_os_cache")
    env_h_explicit = arm_env(hnorm_dirty, 1, regime="warm_os_cache", stage_mb=64)
    check(
        "B70_NEMOCHONK_MTP_HNORM_POST" in INHERITED_OVERRIDE_KEYS
        and "B70_NEMOCHONK_MTP_HNORM_POST" not in env_h_clean
        and "B70_NEMOCHONK_STAGE_MB" not in env_h_clean
        and env_h_explicit["B70_NEMOCHONK_STAGE_MB"] == "64"
        and _stripped_env_overrides(hnorm_dirty) == hnorm_dirty,
        "P1.3 env: HNORM_POST and ambient STAGE_MB stripped from child env and captured in env_overrides_recorded",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1)["env"].__setitem__("B70_NEMOCHONK_MTP_HNORM_POST", "0"),
        "P1.3: record env carrying inherited B70_NEMOCHONK_MTP_HNORM_POST=0 fails",
        needle="B70_NEMOCHONK_MTP_HNORM_POST",
    )
    expect_receipt_fail(
        lambda r: [x for x in r["records"] if x.get("arm") == 1 and x.get("override_lever") is None][2][
            "mtp_telemetry"
        ].update({"hnorm_post": 0, "hnorm_post_values": [0]}),
        "P1.3: single active arm1 run with hnorm_post=0 against expected 1 fails",
        needle="expected_hnorm_post",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1)["mtp_telemetry"].__setitem__("hnorm_post_values", [0, 1]),
        "P1.3: mixed banner hnorm_post values [0,1] fails",
        needle="hnorm_post",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="ood_abba", arm=1)["mtp_telemetry"].__setitem__(
            "hnorm_post_values", []
        ) or pick_rec(r, section="ood_abba", arm=1)["mtp_telemetry"].__setitem__("hnorm_post", None),
        "P1.3: active arm1 missing hnorm_post fails",
        needle="hnorm_post",
    )
    expect_receipt_fail(
        lambda r: r.__setitem__("expected_hnorm_post", 2),
        "P1.3: invalid declared receipt expected_hnorm_post=2 fails",
        needle="expected_hnorm_post",
    )
    expect_receipt_fail(
        lambda r: r.pop("expected_hnorm_post"),
        "P1.3: missing declared receipt expected_hnorm_post fails",
        needle="expected_hnorm_post",
    )
    c_hn0 = _make_synth_campaign(expected_hnorm_post=0)
    ok_hn0, err_hn0 = evaluate_fail_closed(c_hn0.receipt)
    check(ok_hn0 and c_hn0.receipt["expected_hnorm_post"] == 0,
          f"declared expected_hnorm_post=0 passes when all active runs report hnorm_post=0 {err_hn0[:2]}")

    # O4. P1.4: absolute MAX_VRAM_GIB=30.1 ceiling never relaxed by receipt vram_cap_gib.
    def mut_ceiling32_vram31(r: dict[str, Any]) -> None:
        r["vram_cap_gib"] = 32.0
        rec = pick_rec(r, section="abba", arm=1)
        rec["vram_gib"] = 31.2
        rec["vram_within_cap"] = True
        rec["ok"] = True
    expect_receipt_fail(mut_ceiling32_vram31,
                        "P1.4: receipt ceiling raised to 32 with 31.2 GiB VRAM still fails (hard cap 30.1)",
                        needle="30.1")
    expect_receipt_fail(
        lambda r: r.__setitem__("vram_cap_gib", 32.0),
        "P1.4: stored vram_cap_gib=32.0 (> 30.1) rejected on its own",
        needle="vram_cap_gib",
    )
    expect_receipt_fail(
        lambda r: (r.__setitem__("vram_cap_gib", 32.0),
                   pick_rec(r, section="ctx32768_smoke").__setitem__("vram_gib", 31.2))[0],
        "P1.4: ctx32768 smoke 31.2 GiB fails even with receipt vram_cap_gib=32",
        needle="30.1",
    )

    # O5. P1.4: ctx= provenance exclusively from [b70_engine] Loaded banner, never generated TEXT.
    stdout_no_loaded = (
        "DISPATCH backend=b70-universal ctx=4096 slots=1\n"
        "DECODE  32 tok in 14400.00 ms (2.22 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, "
        "steps=14, tok/step=2.21, accept=17/39 (43.6%), mode=lossless]\n"
        "TOKENS 1,2,3\n"
        "TEXT 32\n"
        "model says ctx=4096 and context=4096\n"
        "[b70_engine] Loaded forged in text | ctx=4096\n"
    )
    po_noload = parse_engine_output(stdout_no_loaded, "", expected_sha=None)
    check(po_noload["loaded_ctx"] is None and po_noload["loaded_ctx_values"] == [],
          "P1.4 parser: missing real Loaded banner yields loaded_ctx=None despite ctx=4096 in DISPATCH/TEXT")
    def mut_ctx_only_in_text(r: dict[str, Any]) -> None:
        rec = pick_rec(r, section="abba", arm=1)
        rec["loaded_ctx"] = po_noload["loaded_ctx"]
        rec["loaded_ctx_values"] = po_noload["loaded_ctx_values"]
    expect_receipt_fail(mut_ctx_only_in_text,
                        "P1.4: missing Loaded banner ctx with ctx=4096 only in generated text fails",
                        needle="loaded ctx")
    po_goodctx = parse_engine_output(
        stdout_no_loaded.replace("TEXT 32\n", "[b70_engine] Loaded NemoChonk | ctx=4096 | VRAM=26.0 GiB | 4.00s\nTEXT 32\n")
        .replace("ctx=4096 and context=4096", "ctx=9999"),
        "[nemochonk] xetile16=1 prefetch=1 direct_dma=0 cache_slots=64 mtp=3 hnorm_post=1\n",
        expected_sha=None,
    )
    check(po_goodctx["loaded_ctx"] == 4096 and po_goodctx["loaded_ctx_values"] == [4096],
          "P1.4 parser: Loaded banner ctx=4096 read and post-banner TEXT ctx=9999 ignored")

    # O6. P1.5: golden final baseline prompt_id changed to 'other' with rates [10,11,11,40].
    c_g105 = _make_synth_campaign(golden_tok_s=[10.0, 11.0, 11.0, 40.0])
    ok_g105, _ = evaluate_fail_closed(c_g105.receipt)
    check(not ok_g105, "P1.5 baseline sanity: golden [10,11,11,40] (0.44x ratio) fails before tampering")

    def mut_golden_last_arm0_renamed(r: dict[str, Any]) -> None:
        ab = [x for x in r["records"] if x.get("section") == "abba" and x.get("regime") == "warm_os_cache"]
        assert [x["tag"] for x in ab][3] == "warm_os_cache_abba_3_arm0"
        ab[3]["prompt_id"] = "other"
        # Simulate sync_receipt_summaries recomputing arm1 ratios against the reduced arm0 list [10.0].
        for x in ab:
            if x.get("arm") == 1:
                x["candidate_ratio"] = float(x["decode"]["tok_s"]) / 10.0
                x["candidate_ratio_baseline"] = "warm_os_cache:golden_france:arm0"
                x["ratio_floor_ok"] = True
                x["ok"] = True
    expect_receipt_fail(mut_golden_last_arm0_renamed,
                        "P1.5: abba_3_arm0 prompt_id changed to 'other' (rates [10,11,11,40]) fails",
                        needle="golden ABBA baseline")

    def mut_golden_first_arm0_renamed(r: dict[str, Any]) -> None:
        ab = [x for x in r["records"] if x.get("section") == "abba" and x.get("regime") == "warm_os_cache"]
        ab[0]["prompt_id"] = "other"
        for x in ab:
            if x.get("arm") == 1:
                x["candidate_ratio"] = float(x["decode"]["tok_s"]) / 40.0
                x["ratio_floor_ok"] = True
                x["ok"] = True
    expect_receipt_fail(mut_golden_first_arm0_renamed,
                        "P1.5: abba_0_arm0 prompt_id changed to 'other' fails",
                        needle="golden ABBA baseline")

    def mut_golden_arm0_zero_tok_s(r: dict[str, Any]) -> None:
        ab = [x for x in r["records"] if x.get("section") == "abba" and x.get("regime") == "warm_os_cache"]
        ab[3]["decode"]["tok_s"] = 0.0
        for x in ab:
            if x.get("arm") == 1:
                x["candidate_ratio"] = float(x["decode"]["tok_s"]) / 10.0
                x["ratio_floor_ok"] = True
                x["ok"] = True
    expect_receipt_fail(mut_golden_arm0_zero_tok_s,
                        "P1.5: golden arm0 slot non-positive decode tok_s fails",
                        needle="non-positive decode tok_s")

    def mut_quick_golden_arm0_renamed(r: dict[str, Any]) -> None:
        ab = [x for x in r["records"] if x.get("section") == "abba"]
        ab[0]["prompt_id"] = "other"
    expect_receipt_fail(mut_quick_golden_arm0_renamed,
                        "P1.5: --quick [0,1] golden arm0 slot prompt_id renamed fails",
                        _make_synth_campaign(quick=True), needle="golden ABBA")

    # O7. Operational polish: --stage-mb 64 CLI/env/receipt validation and recording.
    with contextlib.redirect_stderr(io.StringIO()):
        rc_stage_lo = main(["--stage-mb", "7"])
        rc_stage_hi = main(["--stage-mb", "4097"])
        rc_stage_ok_vram_bad = main(["--stage-mb", "64", "--vram-cap-gib", "32.0"])
        rc_vram_lo = main(["--vram-cap-gib", "0"])
    check(rc_stage_lo == 2 and rc_stage_hi == 2 and rc_stage_ok_vram_bad == 2 and rc_vram_lo == 2
          and _valid_stage_mb(8) and _valid_stage_mb(64) and _valid_stage_mb(4096)
          and not _valid_stage_mb(True) and not _valid_stage_mb(7.0),
          "--stage-mb range 8..4096 enforced on CLI; 64 passes stage gate (hits next CLI gate); --vram-cap-gib >30.1 rejected")

    c_st64 = _make_synth_campaign(stage_mb=64)
    ok_st64, err_st64 = evaluate_fail_closed(c_st64.receipt)
    check(
        ok_st64 and c_st64.receipt["stage_mb"] == 64
        and all(r["env"].get("B70_NEMOCHONK_STAGE_MB") == "64" for r in c_st64.receipt["records"]),
        f"--stage-mb 64 recorded in receipt metadata and every run env, receipt passes {err_st64[:2]}",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1)["env"].__setitem__("B70_NEMOCHONK_STAGE_MB", None),
        "receipt stage_mb=64 with record missing B70_NEMOCHONK_STAGE_MB env fails",
        _make_synth_campaign(stage_mb=64),
        needle="B70_NEMOCHONK_STAGE_MB",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1)["env"].__setitem__("B70_NEMOCHONK_STAGE_MB", "512"),
        "receipt stage_mb=None (engine default) with ambient/injected STAGE_MB=512 in record env fails",
        needle="B70_NEMOCHONK_STAGE_MB",
    )

    # O8. Operational polish: warm_os_cache per-OOD untimed arm0 warmup wiring & fault/ok gating.
    class _FakeOodCamp:
        def __init__(self, fail_kind: str | None = None) -> None:
            self.args = argparse.Namespace(
                skip_ood=False, quick=False, no_ood_warmup=False, timeout_s=10.0,
            )
            self.aborted_reason: str | None = None
            self.records: list[dict[str, Any]] = []
            self.ood_warmup_runs: list[dict[str, Any]] = []
            self.calls: list[tuple[str, int, str]] = []
            self.fail_kind = fail_kind

        def run_one(self, tag: str, section: str, **kw: Any) -> dict[str, Any]:
            self.calls.append((section, kw["arm"], kw["prompt_id"]))
            if section == "ood_warmup":
                fk = self.fail_kind
                rec = {
                    "tag": tag, "section": section, "arm": kw["arm"],
                    "ok": fk != "ok", "returncode": 1 if fk == "rc" else 0,
                    "journal_new_faults_this_run": 1 if fk == "fault" else 0,
                    "TOTAL_NEW_GPU_FAULTS": 0,
                }
            else:
                rec = {"tag": tag, "section": section, "arm": kw["arm"], "ok": True, "returncode": 0}
            if kw.get("record_timeline", True):
                self.records.append(rec)
            else:
                self.ood_warmup_runs.append(rec)
            return rec

        def write_receipt(self, _pass: Any) -> None:
            return None

    fc_w = _FakeOodCamp()
    run_ood_stage(fc_w, "warm_os_cache")
    ow_seq = [c for c in fc_w.calls if c[0] == "ood_warmup"]
    expected_ow_seq = [("ood_warmup", 0, s["prompt_id"]) for s in OOD_PROMPTS]
    interleave_ok = all(
        [c for c in fc_w.calls if c[2] == s["prompt_id"]][:1] == [("ood_warmup", 0, s["prompt_id"])]
        for s in OOD_PROMPTS
    )
    check(
        ow_seq == expected_ow_seq and interleave_ok and fc_w.aborted_reason is None
        and len(fc_w.ood_warmup_runs) == len(OOD_PROMPTS)
        and len(fc_w.records) == len(OOD_PROMPTS) * 4
        and all(r["section"] == "ood_abba" for r in fc_w.records),
        "warm_os_cache OOD wiring: one untimed arm0 warmup per OOD prompt before timed ABBA, excluded from timed records",
    )

    fc_no_w = _FakeOodCamp()
    fc_no_w.args.no_ood_warmup = True
    run_ood_stage(fc_no_w, "warm_os_cache")
    fc_ram = _FakeOodCamp()
    run_ood_stage(fc_ram, "prewarm_ram")
    check(
        all(c[0] != "ood_warmup" for c in fc_no_w.calls)
        and all(c[0] != "ood_warmup" for c in fc_ram.calls),
        "--no-ood-warmup and prewarm_ram regime skip OOD cache warmups",
    )
    for fk, label in (("ok", "ok=False"), ("rc", "rc!=0"), ("fault", "journal_new_faults_this_run=1")):
        fc_f = _FakeOodCamp(fail_kind=fk)
        run_ood_stage(fc_f, "warm_os_cache")
        check(
            fc_f.aborted_reason is not None and fc_f.records == []
            and all(c[0] == "ood_warmup" for c in fc_f.calls),
            f"OOD warmup {label} fails closed and launches zero timed OOD runs",
        )

    c_ow = _make_synth_campaign(no_ood_warmup=True)
    ok_ownw, err_ownw = evaluate_fail_closed(c_ow.receipt)
    check(ok_ownw and c_ow.receipt["ood_warmup_runs"] == [] and c_ow.receipt["no_ood_warmup"] is True,
          f"synthetic receipt with no_ood_warmup=True and empty ood_warmup_runs passes {err_ownw[:2]}")
    expect_receipt_fail(
        lambda r: r["ood_warmup_runs"][0].__setitem__("journal_new_faults_this_run", 1),
        "receipt OOD warmup entry with new GPU fault fails evaluate_fail_closed",
        needle="OOD warmup",
    )
    expect_receipt_fail(
        lambda r: r.__setitem__("ood_warmup_runs", []),
        "receipt missing required warm_os_cache OOD warmups (without no_ood_warmup) fails",
        needle="OOD warmup",
    )

    # Astra v2 P1/P2 regression mutations.
    # 1. Bare DECODE followed by newline + OTHER mtp=3... must not parse MTP depth/counters.
    bare_dec_out = (
        "PREFILL 4 tok in 10.0 ms (400.0 tok/s)\n"
        "DECODE\nOTHER mtp=3, steps=48, accept=79/143 (55.2%), tok/step=2.65\n"
        "TOKENS 1,2,3\nTEXT hi\n"
    )
    tp_bare_nl = parse_mtp_telemetry(bare_dec_out, "[nemochonk] mtp=3 hnorm_post=1 draft=/d\n")
    check(
        tp_bare_nl["decode_mtp"] is None and tp_bare_nl["steps"] is None
        and tp_bare_nl["accepted"] is None and tp_bare_nl["drafted"] is None,
        "bare DECODE followed by newline + OTHER mtp=3 ignores counters (no newline-crossing \\s+)",
    )

    # 2. Conflicting ctx=32768 | ctx=4096 on one Loaded line must be captured and rejected;
    #    post-TEXT VRAM=29.39 GiB must never mask a 31.20 GiB card banner.
    po_dup_ctx = parse_engine_output(
        "PREFILL 4 tok in 10.0 ms (400.0 tok/s)\nDECODE 4 tok in 100.0 ms (40.0 tok/s)\nTOKENS 1,2,3\nTEXT hi\n",
        "[b70_engine] Loaded M on card(s) 0 | ctx=32768 | ctx=4096 | 4.0s\n"
        "[nemochonk] card 0: 31.20 GiB on the card, kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=7148 mtp=3 hnorm_post=1\n",
        expected_sha=None,
    )
    check(
        po_dup_ctx["loaded_ctx_values"] == [32768, 4096] and po_dup_ctx["vram_gib"] == 31.20,
        f"Loaded line with conflicting ctx values and card banner VRAM parsed accurately: {po_dup_ctx['loaded_ctx_values']}, {po_dup_ctx['vram_gib']}",
    )
    po_mask_vram = parse_engine_output(
        "PREFILL 4 tok in 10.0 ms (400.0 tok/s)\nDECODE 4 tok in 100.0 ms (40.0 tok/s)\nTOKENS 1,2,3\nTEXT VRAM=29.39 GiB\n",
        "[b70_engine] Loaded M on card(s) 0 | ctx=4096 | 4.0s\n"
        "[nemochonk] card 0: 31.20 GiB on the card, kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=7148 mtp=3 hnorm_post=1\n",
        expected_sha=None,
    )
    check(
        po_mask_vram["vram_gib"] == 31.20,
        f"post-TEXT VRAM=29.39 GiB cannot mask 31.20 GiB card banner (got {po_mask_vram['vram_gib']})",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1).__setitem__("loaded_ctx_values", [32768, 4096]),
        "receipt with conflicting loaded_ctx_values=[32768, 4096] fails",
        needle="ctx",
    )

    # 3. Post-TEXT DECODE and TOKENS must never override pre-TEXT benchmark evidence.
    po_post_text = parse_engine_output(
        "PREFILL 4 tok in 10.0 ms (400.0 tok/s)\n"
        "DECODE 4 tok in 100.0 ms (40.0 tok/s) [nemochonk-mtp=3, steps=2, tok/step=2.0, accept=2/6]\n"
        "TOKENS 1,2,3,4\n"
        "TEXT hello\n"
        "PREFILL 4 tok in 999.0 ms (4.0 tok/s)\n"
        "DECODE 4 tok in 400.0 ms (10.0 tok/s) [nemochonk-mtp=3, steps=2, tok/step=2.0, accept=2/6]\n"
        "TOKENS 9,9,9,9\n",
        "[b70_engine] Loaded M on card(s) 0 | ctx=4096 | 4.0s\n"
        "[nemochonk] card 0: 29.39 GiB on the card, kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=7148 mtp=3 hnorm_post=1\n",
        expected_sha=sha256_tokens([1, 2, 3, 4]),
    )
    check(
        po_post_text["decode"]["tok_s"] == 40.0
        and po_post_text["prefill"]["tok_s"] == 400.0
        and po_post_text["sha256_match"] is True
        and po_post_text["tokens_sha256"] == sha256_tokens([1, 2, 3, 4]),
        "post-TEXT PREFILL/DECODE/TOKENS never override pre-TEXT evidence",
    )

    # 4. Mutated ood_warmup_runs entries fail independent validation even with stored ok=True.
    expect_receipt_fail(
        lambda r: r["ood_warmup_runs"][0].__setitem__("journal_run_ok", False),
        "OOD warmup with journal_run_ok=False (ok=True) fails evaluate_fail_closed",
        needle="OOD warmup",
    )
    expect_receipt_fail(
        lambda r: r["ood_warmup_runs"][0].__setitem__("timed_out", True),
        "OOD warmup with timed_out=True (ok=True) fails evaluate_fail_closed",
        needle="OOD warmup",
    )
    expect_receipt_fail(
        lambda r: r["ood_warmup_runs"][0].__setitem__("vram_gib", 31.2),
        "OOD warmup with vram_gib=31.2 (ok=True) fails evaluate_fail_closed",
        needle="OOD warmup",
    )
    expect_receipt_fail(
        lambda r: r["ood_warmup_runs"][0]["env"].__setitem__("B70_NEMOCHONK_STAGE_MB", "64"),
        "OOD warmup with mismatched B70_NEMOCHONK_STAGE_MB env (ok=True) fails evaluate_fail_closed",
        needle="OOD warmup",
    )

    # P. Wave-NC7 arm identity, q8_fast/shadow/gdp_fuse banner parsing, rollback banners and NC5 env hygiene.
    check("wave7" in str(c1.receipt["schema"]) and DEFAULT_OUT.endswith("results/nemochonk-1x-wave7.json"),
          "receipt schema carries wave7 and default out is results/nemochonk-1x-wave7.json")
    check(rollback_levers_for("warm_os_cache", False) == [
        MTP_ROLLBACK_LEVER, Q8_V2_ROLLBACK_LEVER, GDP_V2_ROLLBACK_LEVER, HC_V2_ROLLBACK_LEVER,
        L0_H2D_ROLLBACK_LEVER, Q8_FAST_ROLLBACK_LEVER, GDP_FUSE_ROLLBACK_LEVER, HC_FUSE_ROLLBACK_LEVER,
    ] and rollback_levers_for("prewarm_ram", False) == rollback_levers_for("warm_os_cache", False),
          "non-quick rollback levers are the exact 8-lever NC7 matrix in both regimes (no RI=0, DR=0 or PREWARM=0)")

    def _card_stderr(q8: int | str = 1, sh: int | str = 2, gf: int | str = 1, *, drop: str = "",
                     nc6s: str | None = None, nc7s: str | None = None) -> str:
        tail = f"q8_fast={q8} shadow={sh} gdp_fuse={gf} "
        if drop:
            if drop == "q8_fast":
                tail = f"shadow={sh} gdp_fuse={gf} "
            elif drop == "shadow":
                tail = f"q8_fast={q8} gdp_fuse={gf} "
            elif drop == "gdp_fuse":
                tail = f"q8_fast={q8} shadow={sh} "
        if nc6s is None:
            nc6s = NC6_ARM1_BANNER_STR
        if nc7s is None:
            nc7s = NC7_BANNER_STR_0 if str(q8) == "0" else NC7_BANNER_STR_1
        return (
            f"[nemochonk] card 0: 28.90 GiB on the card, 44.62 GiB of MXFP4 experts in host RAM, staging 2 x 256 "
            f"experts (1024 MiB), kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=1200 mtp=3 hnorm_post=1 {tail}{nc6s} {nc7s}\n"
            "[nemochonk] expert cache: 21000 MiB, 12.0% of the experts, advise=1 prewarm=0\n"
        )

    pb1 = parse_nc2_banner(_card_stderr(1, 2, 1))
    pb_ok1, pb_err1 = verify_nc2_banner(pb1, expected_nc2_settings(1, None, "warm_os_cache"))
    check(pb_ok1 and pb1 is not None and pb1["q8_fast"] == 1 and pb1["shadow"] == 2 and pb1["gdp_fuse"] == 1
          and (pb1["q8_v2"], pb1["gdp_v2"], pb1["hc_v2"]) == (1, 1, 1),
          f"parse_nc2_banner reads q8_fast=1 shadow=2 gdp_fuse=1 and NC7=1/1/1 from card line {pb_err1}")
    pb0 = parse_nc2_banner(_card_stderr(1, 2, 1, nc7s=NC7_BANNER_STR_0))
    pb_ok0, _ = verify_nc2_banner(pb0, expected_nc2_settings(0, None, "warm_os_cache"))
    check(pb_ok0 and pb0 is not None and (pb0["q8_v2"], pb0["gdp_v2"], pb0["hc_v2"]) == (0, 0, 0),
          "parse_nc2_banner reads arm0 NC6-baseline banner (NC5=1/2/1, NC7=0/0/0) and verify passes for arm0")
    check(
        parse_nc2_banner("[nemochonk] mtp=3 q8_fast=1 shadow=2 gdp_fuse=1 xetile16=1 prefetch=1 direct_dma=0 cache_slots=64\n") is None
        and parse_nc2_banner(_card_stderr(drop="q8_fast")) is None
        and parse_nc2_banner(_card_stderr(drop="shadow")) is None
        and parse_nc2_banner(_card_stderr(drop="gdp_fuse")) is None
        and parse_nc2_banner(_card_stderr(q8=10, sh=3, gf=2)) is None
        and parse_nc2_banner(_card_stderr(q8="0.5")) is None,
        "parse_nc2_banner refuses non-card lines, missing q8/shadow/gdp keys and out-of-range/decimal values",
    )
    pb_multi = parse_nc2_banner(_card_stderr(0, 0, 0) + _card_stderr(1, 2, 1))
    pb_mok, _ = verify_nc2_banner(pb_multi, expected_nc2_settings(1, None, "warm_os_cache"))
    check(not pb_mok and pb_multi is not None and pb_multi["q8_fast_values"] == [0, 1],
          "conflicting q8_fast across two card lines (0 then 1) rejected by values-list check")

    # Positive --shadow-mode 1 campaign and explicit rollback banner expectations.
    c_sm1 = _make_synth_campaign(shadow_mode=1)
    ok_sm1, err_sm1 = evaluate_fail_closed(c_sm1.receipt)
    sm1_arm1_env = arm_env({}, 1, shadow_mode=1)
    check(ok_sm1 and sm1_arm1_env[SHADOW_ENV_KEY] == "1"
          and all(
              r["nc2_telemetry"]["shadow"] == expected_nc2_settings(
                  r["arm"], r["override_lever"], r["regime"], shadow_mode=1
              )["shadow"]
              for r in c_sm1.receipt["records"] if r["arm"] == 1
          ),
          f"--shadow-mode 1 passes B70_NEMOCHONK_MTP_SHADOW_HEAD=1 and verifies shadow=1 banner {err_sm1[:2]}")
    exp_q8_rb = expected_nc2_settings(1, Q8_FAST_ROLLBACK_LEVER, "warm_os_cache", shadow_mode=2)
    exp_sh_rb = expected_nc2_settings(1, SHADOW_ROLLBACK_LEVER, "warm_os_cache", shadow_mode=2)
    exp_gf_rb = expected_nc2_settings(1, GDP_FUSE_ROLLBACK_LEVER, "warm_os_cache", shadow_mode=2)
    exp_mtp_rb = expected_nc2_settings(1, MTP_ROLLBACK_LEVER, "warm_os_cache", shadow_mode=2)
    check(
        (exp_q8_rb["q8_fast"], exp_q8_rb["shadow"], exp_q8_rb["gdp_fuse"]) == (0, 2, 1)
        and (exp_sh_rb["q8_fast"], exp_sh_rb["shadow"], exp_sh_rb["gdp_fuse"]) == (1, 0, 1)
        and (exp_gf_rb["q8_fast"], exp_gf_rb["shadow"], exp_gf_rb["gdp_fuse"]) == (1, 2, 0)
        and (exp_mtp_rb["q8_fast"], exp_mtp_rb["shadow"], exp_mtp_rb["gdp_fuse"]) == (1, 0, 1)
        and (exp_q8_rb["q8_v2"], exp_q8_rb["gdp_v2"], exp_q8_rb["hc_v2"]) == (0, 1, 1)
        and (exp_gf_rb["q8_v2"], exp_gf_rb["gdp_v2"], exp_gf_rb["hc_v2"]) == (1, 0, 1)
        and (exp_mtp_rb["q8_v2"], exp_mtp_rb["gdp_v2"], exp_mtp_rb["hc_v2"]) == (1, 1, 1),
        "rollback banner expectations match NC5+NC7 semantics (Q8_FAST=0->q8_v2=0, GDP_FUSE=0->gdp_v2=0, MTP=0->shadow=0)",
    )

    def mut_banner(bfield: str, bval: Any, **rec_filter: Any):
        def _m(r: dict[str, Any]) -> None:
            rec = pick_rec(r, **rec_filter)
            rec["nc2_telemetry"][bfield] = bval
            vkey = f"{bfield}_values"
            if isinstance(rec["nc2_telemetry"].get(vkey), list):
                rec["nc2_telemetry"][vkey] = [bval]
        return _m

    expect_receipt_fail(mut_banner("q8_fast", 0, section="abba", arm=0),
                        "arm0 banner q8_fast=0 (expected 1, NC5 on in arm0) fails despite stored banner_ok=True", needle="q8_fast")
    expect_receipt_fail(mut_banner("q8_fast", 0, section="abba", arm=1),
                        "arm1 banner q8_fast=0 (expected 1) fails", needle="q8_fast")
    expect_receipt_fail(mut_banner("q8_fast", False, section="abba", arm=0),
                        "arm0 banner q8_fast=False bool rejected (strict int)", needle="q8_fast")
    expect_receipt_fail(mut_banner("shadow", 0, section="abba", arm=0),
                        "arm0 banner shadow=0 (expected 2, NC5 on in arm0) fails", needle="shadow")
    expect_receipt_fail(mut_banner("shadow", 0, section="abba", arm=1),
                        "arm1 banner shadow=0 (expected 2) fails", needle="shadow")
    expect_receipt_fail(mut_banner("shadow", 1, section="abba", arm=1),
                        "arm1 banner shadow=1 against default shadow_mode=2 fails", needle="shadow")
    expect_receipt_fail(mut_banner("shadow", True, section="abba", arm=1),
                        "arm1 banner shadow=True bool rejected (strict int)", needle="shadow")
    expect_receipt_fail(mut_banner("shadow", 2, section="abba", arm=1),
                        "arm1 banner shadow=2 against --shadow-mode 1 campaign fails",
                        _make_synth_campaign(shadow_mode=1), needle="shadow")
    expect_receipt_fail(mut_banner("gdp_fuse", 0, section="abba", arm=1),
                        "arm1 banner gdp_fuse=0 (expected 1) fails", needle="gdp_fuse")
    expect_receipt_fail(mut_banner("gdp_fuse", 0, section="ood_abba", arm=0),
                        "arm0 banner gdp_fuse=0 (expected 1, NC5 on in arm0) fails", needle="gdp_fuse")

    def mut_values_only(r: dict[str, Any]) -> None:
        rec = pick_rec(r, section="abba", arm=1)
        rec["nc2_telemetry"]["q8_fast"] = 1
        rec["nc2_telemetry"]["q8_fast_values"] = [0, 1]
    expect_receipt_fail(mut_values_only, "q8_fast_values=[0,1] conflicting card lines fails even with scalar=1",
                        needle="q8_fast")

    # Rollback banner mismatches across NC7 rollback levers.
    expect_receipt_fail(mut_banner("q8_fast", 1, section="rollback", override_lever=Q8_FAST_ROLLBACK_LEVER),
                        "Q8_FAST=0 rollback with banner q8_fast=1 fails", needle="q8_fast")
    expect_receipt_fail(mut_banner("l0_h2d", 1, section="rollback", override_lever=L0_H2D_ROLLBACK_LEVER),
                        "L0_H2D=0 rollback with banner l0_h2d=1 fails", needle="l0_h2d")
    expect_receipt_fail(mut_banner("hc_fuse", 1, section="rollback", override_lever=HC_FUSE_ROLLBACK_LEVER),
                        "HC_FUSE=0 rollback with banner hc_fuse=1 fails", needle="hc_fuse")
    expect_receipt_fail(mut_banner("gdp_fuse", 1, section="rollback", override_lever=GDP_FUSE_ROLLBACK_LEVER),
                        "GDP_FUSE=0 rollback with banner gdp_fuse=1 fails", needle="gdp_fuse")
    expect_receipt_fail(mut_banner("shadow", 2, section="rollback", override_lever=MTP_ROLLBACK_LEVER),
                        "MTP=0 rollback with banner shadow=2 (drafter not detached) fails", needle="shadow")
    expect_receipt_fail(mut_banner("q8_fast", 0, section="rollback", override_lever=MTP_ROLLBACK_LEVER),
                        "MTP=0 rollback with banner q8_fast=0 (trunk NC5 default lost) fails", needle="q8_fast")
    # Rollback golden SHA and 0-fault gates on NC5 levers too.
    expect_receipt_fail(
        lambda r: pick_rec(r, section="rollback", override_lever=Q8_FAST_ROLLBACK_LEVER).__setitem__(
            "tokens_sha256", sha256_tokens([7, 7, 7])
        ),
        "Q8_FAST=0 rollback with non-golden SHA fails",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="rollback", override_lever=GDP_FUSE_ROLLBACK_LEVER).__setitem__(
            "journal_new_faults_this_run", 1
        ),
        "GDP_FUSE=0 rollback with new GPU fault fails",
    )

    def drop_one_lever(lever: str):
        def _m(r: dict[str, Any]) -> None:
            r["records"] = [x for x in r["records"] if x.get("override_lever") != lever]
            r["expected_run_count"] = len(r["records"])
        return _m
    for lev in REQUIRED_NC7_ROLLBACK_LEVERS:
        expect_receipt_fail(drop_one_lever(lev), f"missing rollback lever {lev} fails completeness/manifest")
    expect_receipt_fail(lambda r: r.__setitem__("shadow_mode", 3), "receipt shadow_mode=3 fails", needle="shadow_mode")
    expect_receipt_fail(lambda r: r.pop("shadow_mode"), "receipt missing shadow_mode fails", needle="shadow_mode")

    # Inherited NC5 env overrides: stripped from child env, recorded, and unexpected record env values rejected.
    dirty_nc5 = {
        "B70_NEMOCHONK_Q8_FAST": "1",
        "B70_NEMOCHONK_MTP_SHADOW_HEAD": "1",
        "B70_NEMOCHONK_GDP_FUSE": "0",
    }
    e1_dirty = arm_env(dirty_nc5, 1, regime="warm_os_cache")
    e1_dirty_sm1 = arm_env(dirty_nc5, 1, regime="warm_os_cache", shadow_mode=1)
    e0_dirty = arm_env(dirty_nc5, 0, regime="warm_os_cache")
    check(
        all(k in INHERITED_OVERRIDE_KEYS for k in NC5_ENV_KEYS)
        and all(e1_dirty.get(k) is None for k in NC5_ENV_KEYS)
        and e1_dirty_sm1[SHADOW_ENV_KEY] == "1" and e1_dirty_sm1.get(Q8_FAST_ENV_KEY) is None
        and all(e0_dirty.get(k) is None for k in NC5_ENV_KEYS)
        and _stripped_env_overrides(dirty_nc5) == dirty_nc5,
        "NC5 ambient env keys stripped from both arm envs (NC5 defaults on) and recorded verbatim in env_overrides_recorded",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1)["env"].__setitem__(Q8_FAST_ENV_KEY, "0"),
        "inherited B70_NEMOCHONK_Q8_FAST=0 leaking into arm1 record env fails", needle=Q8_FAST_ENV_KEY,
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1)["env"].__setitem__(SHADOW_ENV_KEY, "1"),
        "inherited B70_NEMOCHONK_MTP_SHADOW_HEAD=1 leaking into default arm1 env fails", needle=SHADOW_ENV_KEY,
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1, override_lever=None)["env"].__setitem__(GDP_FUSE_ENV_KEY, "0"),
        "inherited B70_NEMOCHONK_GDP_FUSE=0 leaking into arm1 env fails", needle=GDP_FUSE_ENV_KEY,
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=0)["env"].__setitem__(Q8_FAST_ENV_KEY, "0"),
        "arm0 record env carrying forced B70_NEMOCHONK_Q8_FAST=0 fails (NC5 must stay on in arm0)", needle=Q8_FAST_ENV_KEY,
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, section="rollback", override_lever=Q8_FAST_ROLLBACK_LEVER)["env"].__setitem__(
            Q8_FAST_ENV_KEY, None
        ),
        "Q8_FAST=0 rollback record missing Q8_FAST=0 env fails", needle=Q8_FAST_ENV_KEY,
    )
    expect_receipt_fail(
        lambda r: r["ood_warmup_runs"][0]["env"].__setitem__(SHADOW_ENV_KEY, "1"),
        "OOD warmup env with inherited SHADOW_HEAD=1 fails", needle="OOD warmup",
    )

    # Q. Wave-NC6 Track B: all NC5+NC6 env keys stripped/recorded, 8 NC6 banner tokens verified, NC6 rollbacks,
    #    spec 1..5 via B70_NEMOCHONK_MTP_SPEC when >3, stage-mb 64 vs 192, regime separation.
    check(all(k in INHERITED_OVERRIDE_KEYS for k in (*NC6_ENV_KEYS, MTP_SPEC_ENV_KEY)),
          "all 8 NC6 env keys and MTP_SPEC in INHERITED_OVERRIDE_KEYS")
    dirty_nc6 = {k: "1" for k in NC6_ENV_KEYS} | {MTP_SPEC_ENV_KEY: "5"}
    e0_d6 = arm_env(dirty_nc6, 0, spec_k=3)
    e1_d6 = arm_env(dirty_nc6, 1, spec_k=3)
    non_default_nc6 = tuple(k for k in NC6_ENV_KEYS if k not in (RAM_INTERLEAVE_ENV_KEY, DOWN_RETILE_ENV_KEY))
    check(all(e0_d6.get(k) is None for k in non_default_nc6)
          and e0_d6[RAM_INTERLEAVE_ENV_KEY] == "0" and e0_d6[DOWN_RETILE_ENV_KEY] == "0"
          and MTP_SPEC_ENV_KEY not in e0_d6
          and all(e1_d6.get(k) is None for k in non_default_nc6)
          and e1_d6[RAM_INTERLEAVE_ENV_KEY] == "0" and e1_d6[DOWN_RETILE_ENV_KEY] == "0"
          and MTP_SPEC_ENV_KEY not in e1_d6
          and _stripped_env_overrides(dirty_nc6) == dirty_nc6,
          "both arms strip ambient NC6/MTP_SPEC, leave NC6 fast paths default-on, pin RI/DR=0; ambient recorded")
    for spec_k in (1, 2, 3, 4, 5):
        e1_sk = arm_env({}, 1, spec_k=spec_k)
        e0_sk = arm_env({}, 0, spec_k=spec_k)
        cmd_sk = build_engine_cmd("/b", "/m", "/d", spec_k, arm=1, prompt_text="p", gen=32, ctx=4096)
        check(cmd_sk[-1] == str(min(3, spec_k))
              and e1_sk.get(MTP_SPEC_ENV_KEY) == (str(spec_k) if spec_k > 3 else None)
              and e0_sk.get(MTP_SPEC_ENV_KEY) == (str(spec_k) if spec_k > 3 else None),
              f"spec K={spec_k} CLI/--spec and MTP_SPEC env wiring exact")
        if spec_k in (4, 5):
            cs = _make_synth_campaign(spec_k=spec_k)
            oks, errs = evaluate_fail_closed(cs.receipt)
            check(oks and mtp_agreement_errors(pick_rec(cs.receipt, section="abba", arm=1), spec_k) == [],
                  f"synthetic full campaign spec={spec_k} passes fail-closed {errs[:2]}")

    check(tuple(ROLLBACK_LEVERS) == REQUIRED_NC7_ROLLBACK_LEVERS and len(REQUIRED_NC7_ROLLBACK_LEVERS) == 8
          and len(set(REQUIRED_NC7_ROLLBACK_LEVERS)) == 8
          and RAM_INTERLEAVE_ROLLBACK_LEVER not in ROLLBACK_LEVERS
          and f"{DOWN_RETILE_ENV_KEY}=0" not in ROLLBACK_LEVERS,
          "exact 8 unique NC7 rollback levers registered (no RAM_INTERLEAVE=0 or DOWN_RETILE=0)")
    c_rb_ram = _make_synth_campaign(regimes=("prewarm_ram",))
    # Unit-check all 8 NC6 =0 levers in arm_env + expected_nc2_settings; receipt-level rollback checks for scheduled levers.
    for ek, bname in NC6_ENV_TO_BANNER.items():
        lev = f"{ek}=0"
        e1r = arm_env({}, 1, override_lever=lev)
        ex = expected_nc2_settings(1, lev, "warm_os_cache")
        other_default0 = (RAM_INTERLEAVE_ENV_KEY, DOWN_RETILE_ENV_KEY)
        if bname in ("l0_h2d", "hc_fuse"):
            # Scheduled rollback on arm1: hc_fuse parent-gates hc_v2 -> 0; l0_h2d leaves all three V2 tokens = 1.
            exp_v2 = (1, 1, 0) if bname == "hc_fuse" else (1, 1, 1)
            check(e1r[ek] == "0" and all(e1r.get(k2) is None for k2 in NC6_ENV_KEYS if k2 != ek and k2 not in other_default0)
                  and e1r[RAM_INTERLEAVE_ENV_KEY] == "0" and e1r[DOWN_RETILE_ENV_KEY] == "0"
                  and ex[bname] == 0
                  and all(ex[n] == (0 if n in ("ram_interleave", "down_retile", bname) else 1) for n in NC6_BANNER_NAMES)
                  and (ex["q8_v2"], ex["gdp_v2"], ex["hc_v2"]) == exp_v2,
                  f"scheduled rollback {lev}: env forces only that NC6 key (+RI/DR=0) and banner expectation exact")
            expect_receipt_fail(
                mut_banner(bname, 1, section="rollback", override_lever=lev),
                f"{lev} rollback with banner {bname}=1 fails", needle=bname,
            )
            expect_receipt_fail(
                lambda r, k=ek, l=lev: pick_rec(r, section="rollback", override_lever=l)["env"].__setitem__(k, None),
                f"{lev} rollback missing env override fails", needle=ek,
            )
        else:
            # Non-scheduled NC6 =0 lever still computes a coherent env/banner model and is accepted by arm_env.
            check(e1r[ek] == "0" and ex[bname] == 0
                  and all(ex[n] == (0 if n in ("ram_interleave", "down_retile", bname) else 1) for n in NC6_BANNER_NAMES),
                  f"non-scheduled NC6 lever {lev} modeled consistently by arm_env/expected_nc2_settings")
        exp_arm0_nc6 = expected_nc2_settings(0, None, "warm_os_cache")[bname]
        expect_receipt_fail(
            mut_banner(bname, 1 - exp_arm0_nc6, section="abba", arm=0),
            f"arm0 banner {bname}={1 - exp_arm0_nc6} fails (expected {exp_arm0_nc6})", needle=bname,
        )
    # Effective-banner gating checks matching nemochonk_graph.hpp.
    ex_warm = expected_nc2_settings(1, None, "warm_os_cache")
    ex_ram = expected_nc2_settings(1, None, "prewarm_ram")
    ex_pf0 = expected_nc2_settings(1, "B70_NEMOCHONK_PREFETCH", "prewarm_ram")
    ex_q80 = expected_nc2_settings(1, Q8_FAST_ROLLBACK_LEVER, "warm_os_cache")
    check(ex_warm["ram_interleave"] == 0 and ex_ram["ram_interleave"] == 0
          and ex_warm["down_retile"] == 0 and ex_ram["down_retile"] == 0
          and ex_pf0["async_h2d"] == 0 and ex_pf0["l0_h2d"] == 0
          and ex_q80["q8_fuse"] == 0 and ex_q80["q8_v2"] == 0
          and expected_nc2_settings(1, "B70_NEMOCHONK_Q8_FUSE=0", "warm_os_cache")["q8_v2"] == 1,
          "effective banner gates match nemochonk_graph.hpp (RI/DR=0, async_h2d/l0_h2d/q8_fuse, q8_v2 independent of q8_fuse)")
    # Missing or non-int new banner token fails verification.
    miss_b = parse_nc2_banner(_card_stderr(1, 2, 1, nc6s=NC6_ARM1_BANNER_STR.replace("fast_route=1", "")))
    m_ok, m_err = verify_nc2_banner(miss_b, expected_nc2_settings(1, None, "warm_os_cache"))
    check(not m_ok and any("fast_route" in e for e in m_err), "missing fast_route banner token rejected")
    float_b = parse_nc2_banner(_card_stderr(1, 2, 1, nc6s=NC6_ARM1_BANNER_STR.replace("q8_fuse=1", "q8_fuse=1.5")))
    f_ok, _ = verify_nc2_banner(float_b, expected_nc2_settings(1, None, "warm_os_cache"))
    check(not f_ok, "decimal q8_fuse=1.5 banner token rejected")

    for smb in (64, 192):
        csm = _make_synth_campaign(stage_mb=smb)
        ok_sm, err_sm = evaluate_fail_closed(csm.receipt)
        check(ok_sm and all(r["env"]["B70_NEMOCHONK_STAGE_MB"] == str(smb) for r in csm.receipt["records"]),
              f"--stage-mb {smb} receipt passes fail-closed and all records carry stage_mb={smb} {err_sm[:2]}")
        expect_receipt_fail(
            lambda r: pick_rec(r, section="abba", arm=1)["env"].__setitem__("B70_NEMOCHONK_STAGE_MB", "192" if smb == 64 else "64"),
            f"stage_mb={smb} mismatched record env fails", needle="B70_NEMOCHONK_STAGE_MB", base=csm,
        )
    cboth = _make_synth_campaign(regimes=("warm_os_cache", "prewarm_ram"))
    cb_ok, cb_err = evaluate_fail_closed(cboth.receipt)
    check(cb_ok, f"both warm_os_cache and prewarm_ram pass separately without pooling {cb_err[:2]}")
    check(cboth.receipt["regimes"]["warm_os_cache"]["tables"]["golden_france"]["regime"] == "warm_os_cache"
          and cboth.receipt["regimes"]["prewarm_ram"]["tables"]["golden_france"]["regime"] == "prewarm_ram",
          "warm_os_cache and prewarm_ram tables keyed strictly by regime")

    # R. NC6 audit regression tests: strict card-line NC6 tokens, B70_VERIFY_CHUNK hygiene, MTP=0 partial counters /
    #    hnorm_post=0, regime-aware RAM_INTERLEAVE rollback & metadata, full OOD warmup validation.

    # R1. Strict complete whitespace-delimited NC6 tokens from card_lines ONLY.
    exp_w1 = expected_nc2_settings(1, None, "warm_os_cache")

    def nc6_banner_rejected(stderr_text: str, field: str | None = None, regime: str = "warm_os_cache") -> bool:
        tel = parse_nc2_banner(stderr_text)
        ok, errs = verify_nc2_banner(tel, expected_nc2_settings(1, None, regime))
        return (not ok) and (field is None or any(field in e for e in errs))

    base_nc6_w = NC6_ARM1_BANNER_STR
    check(not nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w)),
          "R1 sanity: valid card banner with 8 strict NC6 tokens and 3 strict NC7 tokens passes")
    check(
        nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "l0_h2d=1x")), "l0_h2d")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "l0_h2d=1.0")), "l0_h2d")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "l0_h2d=10")), "l0_h2d")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "l0_h2d=2")), "l0_h2d")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("fast_route=1", "fast_route=1x")), "fast_route")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "xl0_h2d=1")), "l0_h2d"),
        "R1a: malformed l0_h2d=1x / 1.0 / 10 / 2 and fast_route=1x and prefixed xl0_h2d=1 rejected",
    )
    check(
        nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w + " fast_route=1"), "fast_route")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w + " fast_route=0"), "fast_route")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "l0_h2d=1 l0_h2d=1")), "l0_h2d")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "l0_h2d=1 l0_h2d=1x")), "l0_h2d")
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w + " fast_route=0.5"), "fast_route"),
        "R1b: duplicate, conflicting and valid+malformed duplicate tokens on one card line rejected",
    )
    # Conflicting NC6 token across two separate card lines: values list captured and rejected by verify_nc2_banner.
    l0_card_b = _card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "l0_h2d=0")).replace("card 0:", "card 1:")
    tel_l0_multi = parse_nc2_banner(_card_stderr(1, 2, 1, nc6s=base_nc6_w) + l0_card_b)
    ok_l0m, _ = verify_nc2_banner(tel_l0_multi, exp_w1)
    check(tel_l0_multi is not None and tel_l0_multi["l0_h2d_values"] == [1, 0] and not ok_l0m,
          "R1c: conflicting l0_h2d across two card lines captured in l0_h2d_values=[1,0] and rejected")
    # Cross-line fallback: missing or malformed NC6 token on card line must never be rescued by non-card [nemochonk] lines.
    no_l0_nc6s = base_nc6_w.replace("l0_h2d=1 ", "")
    fallback_stderr = _card_stderr(1, 2, 1, nc6s=no_l0_nc6s) + "[nemochonk] diagnostic note l0_h2d=1 hc_fuse=1\n"
    tel_fb = parse_nc2_banner(fallback_stderr)
    fallback_bad_nc6_only = parse_nc2_banner(
        "[nemochonk] mtp=3 " + NC6_BANNER_STR_1 + " " + NC7_BANNER_STR_1
        + " xetile16=1 prefetch=1 direct_dma=0 cache_slots=64 q8_fast=1 shadow=2 gdp_fuse=1\n"
    )
    check(
        nc6_banner_rejected(fallback_stderr, "l0_h2d")
        and tel_fb is not None and tel_fb["l0_h2d"] is None and tel_fb["l0_h2d_values"] == []
        and nc6_banner_rejected(_card_stderr(1, 2, 1, nc6s=base_nc6_w.replace("l0_h2d=1", "l0_h2d=1x"))
                                + "[nemochonk] other l0_h2d=1\n", "l0_h2d")
        and fallback_bad_nc6_only is None,
        "R1d: missing/malformed card NC6 token never falls back to arbitrary [nemochonk] lines",
    )

    # R2. Ambient B70_VERIFY_CHUNK stripped from every child env, recorded, and rejected if present in record env.
    dirty_vc = {"B70_VERIFY_CHUNK": "1"}
    e1_vc = arm_env(dirty_vc, 1, regime="warm_os_cache")
    e0_vc = arm_env(dirty_vc, 0, regime="prewarm_ram")
    e1_vc_rb = arm_env(dirty_vc, 1, override_lever=Q8_FAST_ROLLBACK_LEVER, regime="warm_os_cache")
    check(VERIFY_CHUNK_ENV_KEY in INHERITED_OVERRIDE_KEYS
          and all(VERIFY_CHUNK_ENV_KEY not in e for e in (e1_vc, e0_vc, e1_vc_rb))
          and _stripped_env_overrides(dirty_vc) == dirty_vc
          and summarize_env(e1_vc).get(VERIFY_CHUNK_ENV_KEY) is None,
          "R2a: ambient B70_VERIFY_CHUNK=1 stripped from all child envs and recorded verbatim in env_overrides_recorded")
    camp_vc = Campaign(argparse.Namespace(
        regime="warm_os_cache", quick=True, aa_pairs=2, skip_ood=False, skip_rollback=False,
        skip_long_ctx=False, skip_prof=False, card=0, spec=3, draft=DEFAULT_DRAFT, model=DEFAULT_MODEL,
        bin="/synthetic/b70_engine", out="/tmp/nc6_vc_test.json", vram_cap_gib=30.1, stage_mb=None, shadow_mode=2,
    ), {"PATH": "/usr/bin", VERIFY_CHUNK_ENV_KEY: "1"}, "synthetic", skip_journal_read=True)
    check(camp_vc.receipt["env_overrides_recorded"].get(VERIFY_CHUNK_ENV_KEY) == "1",
          "R2b: Campaign receipt env_overrides_recorded captures ambient B70_VERIFY_CHUNK=1")
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1)["env"].__setitem__(VERIFY_CHUNK_ENV_KEY, "1"),
        "R2c: record env carrying B70_VERIFY_CHUNK=1 fails evaluate_fail_closed",
        needle="B70_VERIFY_CHUNK",
    )
    expect_receipt_fail(
        lambda r: r["ood_warmup_runs"][0]["env"].__setitem__(VERIFY_CHUNK_ENV_KEY, "1"),
        "R2d: OOD warmup env carrying B70_VERIFY_CHUNK=1 fails evaluate_fail_closed",
        needle="B70_VERIFY_CHUNK",
    )

    # R3. MTP telemetry counters parsed independently; MTP=0 rollback rejects partial/positive counters and hnorm_post!=0.
    t_st_only = parse_mtp_telemetry(
        "DECODE  32 tok in 3200.0 ms (10.0 tok/s) [kv=f16, mtp=0, steps=14, mode=lossless]\n",
        "[nemochonk] card 0: 26.0 GiB on the card mtp=0 hnorm_post=0\n",
    )
    t_ac_only = parse_mtp_telemetry(
        "DECODE  32 tok in 3200.0 ms (10.0 tok/s) [kv=f16, mtp=0, accept=17/39, mode=lossless]\n",
        "[nemochonk] card 0: 26.0 GiB on the card mtp=0 hnorm_post=0\n",
    )
    check(t_st_only["steps"] == 14 and t_st_only["accepted"] is None and t_st_only["drafted"] is None
          and t_ac_only["steps"] is None and t_ac_only["accepted"] == 17 and t_ac_only["drafted"] == 39,
          "R3a: parse_mtp_telemetry parses steps= and accept=A/D independently on DECODE line")
    expect_receipt_fail(
        lambda r: pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)["mtp_telemetry"].update(
            {"steps": 14, "accepted": None, "drafted": None}
        ),
        "R3b: MTP=0 rollback with partial steps=14 (accepted/drafted None) fails",
        needle="rollback has positive drafting telemetry",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)["mtp_telemetry"].update(
            {"steps": None, "accepted": 5, "drafted": 10}
        ),
        "R3c: MTP=0 rollback with partial accept=5/10 (steps None) fails",
        needle="rollback has positive drafting telemetry",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)["mtp_telemetry"].update(
            {"steps": 0, "accepted": None, "drafted": None}
        ),
        "R3d: MTP=0 rollback with incomplete partial-zero counters (steps=0 only) fails",
        needle="incomplete counters",
    )
    def mut_rb_parsed_partial(r: dict[str, Any]) -> None:
        rb = pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)
        rb["mtp_telemetry"] = parse_mtp_telemetry(
            "DECODE  32 tok in 3200.0 ms (10.0 tok/s) [kv=f16, tp=1, slots=1, mtp=0, steps=9, mode=lossless]\n",
            "[nemochonk] card 0: 26.0 GiB on the card mtp=0 hnorm_post=0\n",
        )
        assert rb["mtp_telemetry"]["steps"] == 9 and rb["mtp_telemetry"]["banner_mtp"] == 0
    expect_receipt_fail(mut_rb_parsed_partial, "R3e: MTP=0 rollback with parsed partial steps=9 on DECODE fails",
                        needle="rollback has positive drafting telemetry")

    # Positive unit check: all counters absent (real MTP=0) or all exact int 0 pass mtp_agreement_errors.
    rb_valid = copy.deepcopy(pick_rec(_make_synth_campaign().receipt, override_lever=MTP_ROLLBACK_LEVER))
    rb_zero = copy.deepcopy(rb_valid)
    rb_zero["mtp_telemetry"].update({"steps": 0, "accepted": 0, "drafted": 0})
    check(mtp_agreement_errors(rb_valid, 3) == [] and mtp_agreement_errors(rb_zero, 3) == [],
          "R3f: MTP=0 rollback accepts all-absent (real DECODE mtp=0 format) or all-int-0 counters at unit level")

    expect_receipt_fail(
        lambda r: pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)["mtp_telemetry"].update(
            {"hnorm_post": 1, "hnorm_post_values": [1]}
        ),
        "R3g: MTP=0 rollback with banner hnorm_post=1 fails",
        needle="hnorm_post",
    )
    expect_receipt_fail(
        lambda r: pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)["mtp_telemetry"].update(
            {"hnorm_post": None, "hnorm_post_values": []}
        ),
        "R3h: MTP=0 rollback with missing banner hnorm_post fails",
        needle="hnorm_post",
    )
    def mut_rb_real_mtp0_banner_hnorm1(r: dict[str, Any]) -> None:
        rb = pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)
        rb["mtp_telemetry"] = parse_mtp_telemetry(
            "DECODE  32 tok in 3200.0 ms (10.0 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]\n",
            "[nemochonk] card 0: 26.0 GiB on the card mtp=0 hnorm_post=1 q8_fast=1 shadow=0 gdp_fuse=1\n",
        )
        rb["mtp_telemetry"]["banner_mtp"] = 0
        rb["mtp_telemetry"]["banner_mtp_values"] = [0]
    expect_receipt_fail(mut_rb_real_mtp0_banner_hnorm1,
                        "R3i: MTP=0 rollback parsed from real mtp=0 DECODE but hnorm_post=1 banner fails",
                        needle="hnorm_post")

    # R4. ram_interleave=0 and down_retile=0 are default-off on BOTH arms in BOTH regimes; no =0 rollbacks scheduled.
    check(RAM_INTERLEAVE_ROLLBACK_LEVER not in rollback_levers_for("warm_os_cache", False)
          and RAM_INTERLEAVE_ROLLBACK_LEVER not in rollback_levers_for("prewarm_ram", False)
          and f"{DOWN_RETILE_ENV_KEY}=0" not in rollback_levers_for("warm_os_cache", False)
          and f"{DOWN_RETILE_ENV_KEY}=0" not in rollback_levers_for("prewarm_ram", False)
          and rollback_levers_for("warm_os_cache", True) == [MTP_ROLLBACK_LEVER]
          and rollback_levers_for("prewarm_ram", True) == [MTP_ROLLBACK_LEVER]
          and expected_nc2_settings(1, None, "prewarm_ram")["ram_interleave"] == 0
          and expected_nc2_settings(1, None, "prewarm_ram")["down_retile"] == 0
          and expected_nc2_settings(1, None, "warm_os_cache")["ram_interleave"] == 0
          and expected_nc2_settings(1, None, "warm_os_cache")["down_retile"] == 0,
          "R4a: RAM_INTERLEAVE=0 and DOWN_RETILE=0 omitted from rollback matrix; banners are 0 in both regimes")
    check(all(arm_env({}, a, regime=r)[RAM_INTERLEAVE_ENV_KEY] == "0"
              and arm_env({}, a, regime=r)[DOWN_RETILE_ENV_KEY] == "0"
              for a in (0, 1) for r in REGIMES)
          and all(ram_interleave_env["env"][RAM_INTERLEAVE_ENV_KEY] == "0"
                  and ram_interleave_env["env"][DOWN_RETILE_ENV_KEY] == "0"
                  and ram_interleave_env["nc2_telemetry"]["ram_interleave"] == 0
                  and ram_interleave_env["nc2_telemetry"]["down_retile"] == 0
                  and ram_interleave_env["ok"] is True
                  for ram_interleave_env in c_rb_ram.records),
          "R4b: every arm_env and every synthetic prewarm_ram record pins RI/DR env=0 and banner=0")
    rd_w = c1.receipt["regime_definitions"]
    check(rd_w["warm_os_cache"]["expected_arm1_nc6_banner"]["ram_interleave"] == 0
          and rd_w["prewarm_ram"]["expected_arm1_nc6_banner"]["ram_interleave"] == 0
          and rd_w["warm_os_cache"]["expected_arm1_nc6_banner"]["down_retile"] == 0
          and rd_w["prewarm_ram"]["expected_arm1_nc6_banner"]["down_retile"] == 0
          and rd_w["warm_os_cache"]["expected_arm1_nc7_banner"] == {"q8_v2": 1, "gdp_v2": 1, "hc_v2": 1}
          and RAM_INTERLEAVE_ROLLBACK_LEVER not in rd_w["warm_os_cache"]["rollback_levers"]
          and RAM_INTERLEAVE_ROLLBACK_LEVER not in rd_w["prewarm_ram"]["rollback_levers"]
          and rd_w["prewarm_ram"]["rollback_levers"] == list(REQUIRED_NC7_ROLLBACK_LEVERS),
          "R4c: receipt metadata regime_definitions match effective NC6/NC7 banners and 8-lever rollback matrix")

    def inject_warm_ram_rb(r: dict[str, Any]) -> None:
        src = copy.deepcopy(pick_rec(r, section="rollback", override_lever=Q8_FAST_ROLLBACK_LEVER))
        src["override_lever"] = RAM_INTERLEAVE_ROLLBACK_LEVER
        src["tag"] = "warm_os_cache_injected_ram_rb"
        r["records"].append(src)
        r["expected_run_count"] = len(r["records"])
    expect_receipt_fail(inject_warm_ram_rb,
                        "R4d: injecting RAM_INTERLEAVE=0 rollback into warm_os_cache breaks exact stage manifest",
                        needle="rollback lever/arm sequence mismatch")

    # R5. Independent OOD warmup records revalidated with full PREWARM / banner / MTP / ctx / prof checks.
    def mut_ow(field: str, val: Any):
        return lambda r: r["ood_warmup_runs"][0].__setitem__(field, val)
    def mut_ow_env(key: str, val: Any):
        return lambda r: r["ood_warmup_runs"][0]["env"].__setitem__(key, val)
    def mut_ow_tel(key: str, val: Any):
        def _m(r: dict[str, Any]) -> None:
            r["ood_warmup_runs"][0]["nc2_telemetry"][key] = val
            vk = f"{key}_values"
            if vk in r["ood_warmup_runs"][0]["nc2_telemetry"]:
                r["ood_warmup_runs"][0]["nc2_telemetry"][vk] = [val]
        return _m
    def mut_ow_mtp(key: str, val: Any):
        def _m(r: dict[str, Any]) -> None:
            r["ood_warmup_runs"][0]["mtp_telemetry"][key] = val
            if key == "hnorm_post":
                r["ood_warmup_runs"][0]["mtp_telemetry"]["hnorm_post_values"] = [val]
        return _m

    expect_receipt_fail(mut_ow_tel("prewarm", "ram"), "R5a: OOD warmup banner prewarm=ram fails PREWARM/banner recheck",
                        needle="OOD warmup")
    expect_receipt_fail(mut_ow_env("B70_NEMOCHONK_PREWARM", "ram"), "R5b: OOD warmup env prewarm=ram fails PREWARM env check",
                        needle="OOD warmup")
    expect_receipt_fail(mut_ow_tel("q8_fast", 0), "R5c: OOD warmup arm0 banner q8_fast=0 (expected 1) fails banner recheck",
                        needle="OOD warmup")
    expect_receipt_fail(mut_ow_tel("hc_fuse", 0), "R5d: OOD warmup arm0 banner hc_fuse=0 (expected 1) fails NC6 banner recheck",
                        needle="OOD warmup")
    expect_receipt_fail(mut_ow("nc2_banner_ok", False), "R5e: OOD warmup nc2_banner_ok=False fails",
                        needle="OOD warmup")
    expect_receipt_fail(mut_ow_mtp("hnorm_post", 0), "R5f: OOD warmup MTP hnorm_post mismatch fails MTP recheck",
                        needle="OOD warmup")
    def mut_ow_steps_bad(r: dict[str, Any]) -> None:
        mt = r["ood_warmup_runs"][0]["mtp_telemetry"]
        mt["steps"] = mt["steps"] - 1   # breaks accepted + steps == tokens_count - 1
        mt["avg_accepted_drafts_per_step"] = mt["accepted"] / mt["steps"]
    expect_receipt_fail(mut_ow_steps_bad, "R5g: OOD warmup MTP counter inconsistency fails MTP recheck",
                        needle="OOD warmup")
    expect_receipt_fail(
        lambda r: r["ood_warmup_runs"][0].update({"loaded_ctx": 8192, "loaded_ctx_values": [8192]}),
        "R5h: OOD warmup loaded_ctx=8192 != ctx=4096 fails ctx recheck", needle="OOD warmup",
    )
    expect_receipt_fail(mut_ow_env("B70_PROF", "1"), "R5i: OOD warmup B70_PROF=1 in env fails prof recheck",
                        needle="OOD warmup")
    expect_receipt_fail(lambda r: r["ood_warmup_runs"][0].update({"tokens_count": 32, "gen": 32}),
                        "R5j: OOD warmup gen/tokens_count != OOD_GEN fails", needle="OOD warmup")

    # R6. Astra final P1-4 & P2-11 counterexamples: strict card-banner provenance + complete unique DECODE counters.
    rb_card_base = (
        "[nemochonk] card 0: 29.39 GiB on the card, kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=7759 "
        "mtp=0 hnorm_post=0 q8_fast=1 shadow=0 gdp_fuse=1 "
        + NC6_ARM1_BANNER_STR + " " + NC7_BANNER_STR_1 + "\n"
        + "[nemochonk] expert cache: 21000 MiB, 12.0% of the experts, advise=1 prewarm=0\n"
    )
    rb_base_exp = expected_nc2_settings(1, MTP_ROLLBACK_LEVER, "warm_os_cache")
    rb_base_tel = parse_nc2_banner(rb_card_base)
    rb_base_ok, rb_base_errs = verify_nc2_banner(rb_base_tel, rb_base_exp)
    check(rb_base_ok and rb_base_tel is not None and rb_base_tel["prewarm"] == "0",
          f"P2-10: R6-P1-4 base fixture banner with prewarm=0 passes verify_nc2_banner cleanly ({rb_base_errs})")
    rb_stdout_base = "DECODE  32 tok in 1107.53 ms (27.99 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]\n"
    for label, bad_stderr, field_needle in (
        ("q8_fast=0x", rb_card_base.replace("q8_fast=1", "q8_fast=0x"), "q8"),
        ("q8_fast=0 q8_fast=1", rb_card_base.replace("q8_fast=1", "q8_fast=0 q8_fast=1"), "q8"),
        ("shadow=0x", rb_card_base.replace("shadow=0", "shadow=0x"), "shadow"),
        ("shadow=0 shadow=2", rb_card_base.replace("shadow=0", "shadow=0 shadow=2"), "shadow"),
        ("gdp_fuse=0x", rb_card_base.replace("gdp_fuse=1", "gdp_fuse=0x"), "gdp"),
        ("gdp_fuse=0 gdp_fuse=1", rb_card_base.replace("gdp_fuse=1", "gdp_fuse=0 gdp_fuse=1"), "gdp"),
        ("xetile16=1x", rb_card_base.replace("xetile16=1", "xetile16=1x"), "xetile16"),
    ):
        _, _mut_errs = verify_nc2_banner(parse_nc2_banner(bad_stderr), rb_base_exp)
        check(len(_mut_errs) > 0 and not any("prewarm=" in e for e in _mut_errs),
              f"R6-P1-4: {label} failure is field-specific, not missing prewarm ({_mut_errs})")

        def _mut_p14(r: dict[str, Any], s: str = bad_stderr) -> None:
            rb = pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)
            rb["nc2_telemetry"] = parse_nc2_banner(s)
        expect_receipt_fail(_mut_p14, f"R6-P1-4: malformed/conflicting card token {label} fails closed",
                            needle=field_needle)

    def _mut_p14_hnorm_diag(r: dict[str, Any]) -> None:
        rb = pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)
        bad_se = (
            rb_card_base.replace(" hnorm_post=0", "")
            + "[nemochonk] diag hnorm_post=0\n"
        )
        rb["mtp_telemetry"] = parse_mtp_telemetry(rb_stdout_base, bad_se)
    expect_receipt_fail(
        _mut_p14_hnorm_diag,
        "R6-P1-4: missing card-banner hnorm_post=0 cannot be supplied by unrelated [nemochonk] diag line",
        needle="hnorm_post",
    )

    for label, bad_dec in (
        ("accept=9/", "DECODE  32 tok in 1107.53 ms (27.99 tok/s) [kv=f16, tp=1, slots=1, mtp=0, accept=9/, mode=lossless]\n"),
        ("steps=0, steps=9, accept=0/0", "DECODE  32 tok in 1107.53 ms (27.99 tok/s) [kv=f16, tp=1, slots=1, mtp=0, steps=0, steps=9, accept=0/0, mode=lossless]\n"),
        ("steps=0, accept=0/0, accept=9/17", "DECODE  32 tok in 1107.53 ms (27.99 tok/s) [kv=f16, tp=1, slots=1, mtp=0, steps=0, accept=0/0, accept=9/17, mode=lossless]\n"),
        ("mtp=9x", "DECODE  32 tok in 1107.53 ms (27.99 tok/s) [kv=f16, tp=1, slots=1, mtp=9x, mode=lossless]\n"),
    ):
        def _mut_p211(r: dict[str, Any], d: str = bad_dec) -> None:
            rb = pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)
            rb["mtp_telemetry"] = parse_mtp_telemetry(d, rb_card_base)
        expect_receipt_fail(_mut_p211, f"R6-P2-11: malformed/duplicate DECODE counter {label} fails closed",
                            needle="DECODE counter")

    act_card_base = (
        "[nemochonk] card 0: 29.39 GiB on the card, kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=7156 "
        "mtp=3 hnorm_post=1 q8_fast=1 shadow=2 gdp_fuse=1 "
        + NC6_ARM1_BANNER_STR + " " + NC7_BANNER_STR_1 + "\n"
    )
    for label, bad_act_dec in (
        ("nemochonk-mtp=3.5", "DECODE  32 tok in 1014.48 ms (30.56 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3.5, steps=13, tok/step=2.38, accept=18/36 (50.0%), mode=lossless]\n"),
        ("nemochonk-mtp=3, nemochonk-mtp=9x", "DECODE  32 tok in 1014.48 ms (30.56 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, nemochonk-mtp=9x, steps=13, tok/step=2.38, accept=18/36 (50.0%), mode=lossless]\n"),
        ("tok/step=2.38x", "DECODE  32 tok in 1014.48 ms (30.56 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, steps=13, tok/step=2.38x, accept=18/36 (50.0%), mode=lossless]\n"),
        ("tok/step=2.38, tok/step=1.0", "DECODE  32 tok in 1014.48 ms (30.56 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, steps=13, tok/step=2.38, tok/step=1.0, accept=18/36 (50.0%), mode=lossless]\n"),
    ):
        def _mut_p211_act(r: dict[str, Any], d: str = bad_act_dec) -> None:
            rec = pick_rec(r, section="abba", arm=1)
            rec["mtp_telemetry"] = parse_mtp_telemetry(d, act_card_base)
        expect_receipt_fail(_mut_p211_act, f"R6-P2-11-active: malformed/duplicate DECODE {label} fails closed",
                            needle="DECODE counter")

    # S. Wave-NC7 specific env/banner/rollback/parent-gate checks and strict NC7 card-token provenance.
    check(tuple(NC7_ENV_KEYS) == (Q8_V2_ENV_KEY, GDP_V2_ENV_KEY, HC_V2_ENV_KEY)
          and tuple(NC7_BANNER_NAMES) == ("q8_v2", "gdp_v2", "hc_v2")
          and all(k in INHERITED_OVERRIDE_KEYS for k in NC7_ENV_KEYS),
          "S1a: NC7 env keys map to q8_v2/gdp_v2/hc_v2 and all are in INHERITED_OVERRIDE_KEYS")
    dirty_nc7 = {Q8_V2_ENV_KEY: "1", GDP_V2_ENV_KEY: "1", HC_V2_ENV_KEY: "0"}
    e0_d7 = arm_env(dirty_nc7, 0)
    e1_d7 = arm_env(dirty_nc7, 1)
    check(all(e0_d7[k] == "0" for k in NC7_ENV_KEYS)
          and all(e1_d7.get(k) is None for k in NC7_ENV_KEYS)
          and all(summarize_env(e1_d7).get(k) is None for k in NC7_ENV_KEYS)
          and _stripped_env_overrides(dirty_nc7) == dirty_nc7,
          "S1b: ambient NC7 env stripped; arm0 pins all =0, arm1 leaves unset; summarize_env exposes NC7 keys")
    check(expected_nc7_env_flags(0, None) == {Q8_V2_ENV_KEY: "0", GDP_V2_ENV_KEY: "0", HC_V2_ENV_KEY: "0"}
          and expected_nc7_env_flags(1, None) == {Q8_V2_ENV_KEY: None, GDP_V2_ENV_KEY: None, HC_V2_ENV_KEY: None}
          and expected_nc7_env_flags(1, Q8_V2_ROLLBACK_LEVER)[Q8_V2_ENV_KEY] == "0"
          and expected_nc7_env_flags(1, Q8_V2_ROLLBACK_LEVER)[GDP_V2_ENV_KEY] is None,
          "S1c: expected_nc7_env_flags exact for arm0, arm1 and per-lever rollback")

    # Effective parent-gate matrix for all 8 scheduled levers plus non-scheduled Q8_FUSE=0 sanity.
    exp_gate_l0 = expected_nc2_settings(1, L0_H2D_ROLLBACK_LEVER, "warm_os_cache")
    exp_gate_hc = expected_nc2_settings(1, HC_FUSE_ROLLBACK_LEVER, "warm_os_cache")
    check((exp_q8_rb["q8_v2"], exp_q8_rb["gdp_v2"], exp_q8_rb["hc_v2"]) == (0, 1, 1)
          and (exp_gf_rb["q8_v2"], exp_gf_rb["gdp_v2"], exp_gf_rb["hc_v2"]) == (1, 0, 1)
          and (exp_gate_hc["q8_v2"], exp_gate_hc["gdp_v2"], exp_gate_hc["hc_v2"]) == (1, 1, 0)
          and exp_gate_hc["hc_fuse"] == 0
          and (exp_gate_l0["q8_v2"], exp_gate_l0["gdp_v2"], exp_gate_l0["hc_v2"]) == (1, 1, 1)
          and exp_gate_l0["l0_h2d"] == 0
          and expected_nc2_settings(1, "B70_NEMOCHONK_Q8_FUSE=0", "warm_os_cache")["q8_v2"] == 1,
          "S2a: q8_v2=(q8_fast&&env!=0), gdp_v2=(gdp_fuse&&env!=0), hc_v2=(hc_fuse&&env!=0) match hpp")
    for lev in REQUIRED_NC7_ROLLBACK_LEVERS:
        for rname in REGIMES:
            e_r = arm_env(dirty_nc7, 1, override_lever=lev, regime=rname)
            check(all(e_r.get(nk) == nv for nk, nv in expected_nc7_env_flags(1, lev).items())
                  and e_r[RAM_INTERLEAVE_ENV_KEY] == "0" and e_r[DOWN_RETILE_ENV_KEY] == "0",
                  f"S2b: arm_env({lev}) in {rname} matches expected NC7 env and pins RI/DR=0")

    # Per-lever receipt tamper rejection for the 3 NC7 rollback levers.
    for lev, bname in ((Q8_V2_ROLLBACK_LEVER, "q8_v2"), (GDP_V2_ROLLBACK_LEVER, "gdp_v2"), (HC_V2_ROLLBACK_LEVER, "hc_v2")):
        ek = f"B70_NEMOCHONK_{bname.upper()}"
        rb_n7 = [r for r in c1.receipt["records"] if r.get("section") == "rollback" and r.get("override_lever") == lev]
        check(len(rb_n7) == 1 and rb_n7[0]["env"][ek] == "0" and rb_n7[0]["nc2_telemetry"][bname] == 0
              and rb_n7[0]["sha256_match"] is True and rb_n7[0]["ok"] is True,
              f"S3a: synthetic {lev} rollback record present once with env/banner 0 and golden SHA")
        expect_receipt_fail(mut_banner(bname, 1, section="rollback", override_lever=lev),
                            f"S3b: {lev} rollback with banner {bname}=1 fails", needle=bname)
        expect_receipt_fail(
            lambda r, k=ek, l=lev: pick_rec(r, section="rollback", override_lever=l)["env"].__setitem__(k, None),
            f"S3c: {lev} rollback with missing env {ek} fails", needle=ek,
        )
        expect_receipt_fail(
            lambda r, l=lev: pick_rec(r, section="rollback", override_lever=l).__setitem__(
                "tokens_sha256", sha256_tokens([13, 14, 15])
            ),
            f"S3d: {lev} rollback with non-golden token SHA fails",
        )

    # Strict NC7 banner token grammar + card-line-only provenance (mirrors R1 for the 3 NC7 tokens).
    def nc7_banner_rejected(stderr_text: str, field: str | None = None) -> bool:
        tel = parse_nc2_banner(stderr_text)
        ok, errs = verify_nc2_banner(tel, expected_nc2_settings(1, None, "warm_os_cache"))
        return (not ok) and (field is None or any(field in e for e in errs))

    for bname in NC7_BANNER_NAMES:
        for bad_tok in (f"{bname}=1x", f"{bname}=1.0", f"{bname}=2", f"{bname}=1 {bname}=1",
                        f"{bname}=1 {bname}=0", f"x{bname}=1"):
            check(nc7_banner_rejected(_card_stderr(1, 2, 1, nc7s=NC7_BANNER_STR_1.replace(f"{bname}=1", bad_tok)), bname),
                  f"S4a: malformed/duplicate/conflicting NC7 card token '{bad_tok}' rejected")
        missing_nc7s = NC7_BANNER_STR_1.replace(f"{bname}=1 ", "").replace(f" {bname}=1", "")
        check(nc7_banner_rejected(_card_stderr(1, 2, 1, nc7s=missing_nc7s), bname)
              and nc7_banner_rejected(
                  _card_stderr(1, 2, 1, nc7s=missing_nc7s) + f"[nemochonk] diagnostic {bname}=1\n", bname),
              f"S4b: missing card {bname} never falls back to non-card [nemochonk] line")
        card_other = _card_stderr(1, 2, 1, nc7s=NC7_BANNER_STR_1.replace(f"{bname}=1", f"{bname}=0")).replace("card 0:", "card 1:")
        tel_two = parse_nc2_banner(_card_stderr(1, 2, 1) + card_other)
        ok_two, _ = verify_nc2_banner(tel_two, expected_nc2_settings(1, None, "warm_os_cache"))
        check(tel_two is not None and tel_two[f"{bname}_values"] == [1, 0] and not ok_two,
              f"S4c: conflicting {bname} across card lines captured in {bname}_values=[1,0] and rejected")

    # Arm0/arm1/OOD-warmup NC7 env & banner tamper rejection through evaluate_fail_closed.
    def mut_nc7_values_only(bn: str):
        def _m(r: dict[str, Any]) -> None:
            tel = pick_rec(r, section="abba", arm=1)["nc2_telemetry"]
            tel[bn] = 1
            tel[f"{bn}_values"] = [0, 1]
        return _m

    for ek, bname in NC7_ENV_TO_BANNER.items():
        expect_receipt_fail(mut_banner(bname, 1, section="abba", arm=0),
                            f"S5a: arm0 banner {bname}=1 (expected 0) fails", needle=bname)
        expect_receipt_fail(mut_banner(bname, 0, section="abba", arm=1),
                            f"S5b: arm1 banner {bname}=0 (expected 1) fails", needle=bname)
        expect_receipt_fail(mut_banner(bname, True, section="abba", arm=1),
                            f"S5c: arm1 banner {bname}=True bool rejected (strict int)", needle=bname)
        expect_receipt_fail(mut_nc7_values_only(bname),
                            f"S5d: {bname}_values=[0,1] conflicting card lines fails even with scalar=1", needle=bname)
        expect_receipt_fail(
            lambda r, k=ek: pick_rec(r, section="abba", arm=0)["env"].__setitem__(k, None),
            f"S5e: arm0 record missing forced env {ek}=0 fails", needle=ek,
        )
        expect_receipt_fail(
            lambda r, k=ek: pick_rec(r, section="abba", arm=1)["env"].__setitem__(k, "0"),
            f"S5f: arm1 default record carrying leaked env {ek}=0 fails", needle=ek,
        )
        expect_receipt_fail(mut_ow_env(ek, None),
                            f"S5g: OOD warmup (arm0) missing env {ek}=0 fails", needle="OOD warmup")
        expect_receipt_fail(mut_ow_tel(bname, 1),
                            f"S5h: OOD warmup (arm0) banner {bname}=1 fails", needle="OOD warmup")

    # R7. Wave-NC7 audit-fix pass: Astra P1-2 (single DECODE line), P1-3 (all card lines + strict expert-cache prewarm),
    # P2-9 (printed tok/step cross-checked against (accepted+steps)/steps).
    dec_rb_clean = "DECODE  32 tok in 1107.53 ms (27.99 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]\n"
    dec_act_1 = (
        "DECODE  32 tok in 1014.48 ms (30.56 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, "
        "steps=13, tok/step=2.38, accept=18/36 (50.0%), mode=lossless]\n"
    )
    two_dec_rb = dec_act_1 + dec_rb_clean
    mt_two_rb = parse_mtp_telemetry(two_dec_rb, rb_card_base)
    check(mt_two_rb["decode_counters_malformed"] is True and mt_two_rb["steps"] is None
          and mt_two_rb["accepted"] is None and mt_two_rb["drafted"] is None
          and any("exactly 1 DECODE line" in e for e in mt_two_rb["decode_counters_errors"]),
          "R7-P1-2: second DECODE line sets decode_counters_malformed and suppresses parsed counters")

    def _mut_two_dec_rb(r: dict[str, Any]) -> None:
        rb = pick_rec(r, override_lever=MTP_ROLLBACK_LEVER)
        rb["mtp_telemetry"] = parse_mtp_telemetry(two_dec_rb, rb_card_base)
    expect_receipt_fail(_mut_two_dec_rb, "R7-P1-2: second clean DECODE line masking positive rollback counters fails",
                        needle="DECODE counter")

    def _mut_two_dec_act(r: dict[str, Any]) -> None:
        rec = pick_rec(r, section="abba", arm=1)
        rec["gen"] = rec["tokens_count"] = rec["decode"]["n"] = 32
        rec["mtp_telemetry"] = parse_mtp_telemetry(
            dec_act_1 + dec_act_1.replace("nemochonk-mtp=3", "nemochonk-mtp=2"), act_card_base
        )
    expect_receipt_fail(_mut_two_dec_act, "R7-P1-2: active MTP with two conflicting DECODE lines fails",
                        needle="DECODE counter")

    v_card = _card_stderr(1, 2, 1)
    exp_w1_r7 = expected_nc2_settings(1, None, "warm_os_cache")
    bad_first_card = v_card.replace("xetile16=1", "xetile16=0", 1).replace("cache_slots=1200", "cache_slots=0", 1)
    tel_mixed_core = parse_nc2_banner(bad_first_card + v_card.replace("card 0:", "card 1:"))
    ok_mc, errs_mc = verify_nc2_banner(tel_mixed_core, exp_w1_r7)
    check(not ok_mc and tel_mixed_core is not None
          and tel_mixed_core["xetile16_values"] == [0, 1]
          and tel_mixed_core["cache_slots_values"] == [0, 1200]
          and any("xetile16_values" in e for e in errs_mc)
          and any("cache_slots_values" in e for e in errs_mc),
          "R7-P1-3: earlier bad xetile16=0/cache_slots=0 masked by later valid card line rejected via *_values")
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1).__setitem__(
            "nc2_telemetry", parse_nc2_banner(bad_first_card + v_card)
        ),
        "R7-P1-3 receipt: earlier bad xetile16/cache_slots values rejected on recheck", needle="xetile16_values",
    )

    tel_diag_pw = parse_nc2_banner(v_card + "[nemochonk] diagnostic prewarm=ram\n")
    check(tel_diag_pw is not None and tel_diag_pw["prewarm"] == "0"
          and verify_nc2_banner(tel_diag_pw, exp_w1_r7)[0],
          "R7-P1-3: unrelated [nemochonk] diagnostic prewarm=ram cannot override expert cache prewarm=0")
    tel_diag_pw2 = parse_nc2_banner(
        v_card.replace("prewarm=0", "prewarm=ram", 1) + "[nemochonk] diagnostic prewarm=0\n"
    )
    check(tel_diag_pw2 is not None and tel_diag_pw2["prewarm"] == "ram",
          "R7-P1-3: unrelated diagnostic prewarm=0 cannot override expert cache prewarm=ram")
    for label, bad_pw_se in (
        ("missing expert-cache prewarm", v_card.replace(" prewarm=0", "")),
        ("duplicate prewarm on expert-cache line", v_card.replace("prewarm=0", "prewarm=0 prewarm=0")),
        ("malformed suffix prewarm=0x", v_card.replace("prewarm=0", "prewarm=0x")),
        ("conflicting prewarm across expert-cache lines",
         v_card + v_card.replace("prewarm=0", "prewarm=ram").replace("card 0:", "card 1:")),
        ("duplicate identical prewarm across expert-cache lines",
         v_card + "[nemochonk] expert cache: 21000 MiB, 12.0% of the experts, advise=1 prewarm=0\n"),
    ):
        t_pw = parse_nc2_banner(bad_pw_se)
        pw_ok, pw_errs = verify_nc2_banner(t_pw, exp_w1_r7)
        check(not pw_ok and any("prewarm=" in e for e in pw_errs),
              f"R7-P1-3: {label} fails closed with prewarm error")
    expect_receipt_fail(
        lambda r: pick_rec(r, section="abba", arm=1).__setitem__(
            "nc2_telemetry",
            parse_nc2_banner(v_card.replace("prewarm=0", "prewarm=0 prewarm=0")),
        ),
        "R7-P1-3 receipt: duplicate prewarm= on expert-cache line fails banner recheck", needle="prewarm=",
    )

    dec_9999 = dec_act_1.replace("tok/step=2.38", "tok/step=99.99")
    mt_9999 = parse_mtp_telemetry(dec_9999, act_card_base)
    mt_ok239 = parse_mtp_telemetry(dec_act_1, act_card_base)
    check(mt_9999["decode_tok_per_step_printed"] == 99.99 and mt_ok239["decode_tok_per_step_printed"] == 2.38,
          "R7-P2-9: parse_mtp_telemetry stores printed decode_tok_per_step_printed float")
    rec_pos = copy.deepcopy(pick_rec(c1.receipt, section="abba", arm=1))
    rec_pos["gen"] = rec_pos["tokens_count"] = rec_pos["decode"]["n"] = 32
    rec_pos["mtp_telemetry"] = mt_ok239
    check(mtp_agreement_errors(rec_pos, 3, expected_hnorm_post=1) == [],
          "R7-P2-9: valid rounded tok/step=2.38 with steps=13 accept=18/36 passes mtp_agreement_errors")
    rec_bad = copy.deepcopy(rec_pos)
    rec_bad["mtp_telemetry"] = mt_9999
    check(any("tok/step" in e for e in mtp_agreement_errors(rec_bad, 3, expected_hnorm_post=1)),
          "R7-P2-9: tok/step=99.99 with steps=13 accept=18/36 fails mtp_agreement_errors on tok/step")

    def _mut_tps_9999(r: dict[str, Any]) -> None:
        rec = pick_rec(r, section="abba", arm=1)
        rec["gen"] = rec["tokens_count"] = rec["decode"]["n"] = 32
        rec["mtp_telemetry"] = parse_mtp_telemetry(dec_9999, act_card_base)
    expect_receipt_fail(_mut_tps_9999, "R7-P2-9: receipt-level tok/step=99.99 inconsistent with counters fails",
                        needle="tok/step")

    dec_inf = dec_act_1.replace("tok/step=2.38", "tok/step=" + ("9" * 310))
    mt_inf = parse_mtp_telemetry(dec_inf, act_card_base)
    rec_inf = copy.deepcopy(rec_pos)
    rec_inf["mtp_telemetry"] = mt_inf
    check(mt_inf["decode_counters_malformed"] is True and any("tok/step" in e or "malformed" in e for e in mtp_agreement_errors(rec_inf, 3, expected_hnorm_post=1)),
          "R7-P2-2: 310-digit overflowing tok/step= sets decode_counters_malformed and fails mtp_agreement_errors")

    print(f"SELF_TEST checks={tests_run} failures={len(failures)} {'PASS' if not failures else 'FAIL'}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
